"""Answer for the tests of a study's page: two variants with two runs each.

Prints the answers to the page as JSON: ``whole`` with all four runs, and ``part`` while
the second run of each variant is still being computed. In both, another run stands
beside the study. ``cases`` has the distribution over the cases, with the failed
elements of one kind of failure.
"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from netlab import ModelJob, read_run, readings, run_jobs
from netlab._screen_study import ScreenStudy, study_view
from netlab.views import screen_report, screen_summary, table_view, variants_view

REPORT = {
    "metrics": ["bac", "delivered", "draw_losses", "alpha_star", "cost_power"],
    "placement": "placed",
    "failure_study": "cut",
    "max_scale": "growth",
    "axis": "design",
    "baseline": "thin",
    "bw_levels": [0.5, 0.9],
    "reliable_bw_level": 0.9,
}


def model(rate, capacity):
    optic, demands = {"component": "optic"}, ["gold", "bulk"]
    ends = ["A", "Z"]
    return {
        "units": {"rate": "Gb/s", "resolution": 1},
        "components": {
            "box": {"capex": rate, "power": 2, "power_max": 3},
            "optic": {"capex": 3, "power": 1, "power_max": 1},
        },
        "network": {
            "nodes": {name: {"hardware": {"component": "box"}} for name in ends},
            "links": {
                "x": {"ends": ends, "capacity": capacity, "hardware": optic},
                "y": {"ends": ends, "capacity": 4, "hardware": optic},
            },
        },
        "domains": {
            "net": {
                "nodes": "**",
                "forwarding": {"routing": "centralized_te", "admission": "controlled"},
            }
        },
        "demands": {
            name: {
                "source": "A",
                "destination": "Z",
                "rate": rate // 2,
                "priority": priority,
            }
            for priority, name in enumerate(demands)
        },
        "failures": {
            "cut": {
                "modes": [
                    {"weight": 2, "failures": []},
                    {"weight": 1, "failures": [{"links": "x"}]},
                    {"weight": 1, "failures": [{"links": "y"}]},
                ]
            }
        },
        "questions": {
            "placed": {
                "type": "placement",
                "demands": demands,
                "failures": "cut",
                "iterations": 40,
                "seed": rate,
                "max_loss_ratio": [{"demands": "gold", "limit": 0.1}],
            },
            "growth": {"type": "max_scale", "demands": demands, "resolution": 0.01},
        },
    }


def main(folder):
    jobs = [
        ModelJob(
            f"{design}-{rate}",
            model(rate, capacity),
            folder / f"{design}-{rate}.run.json",
            coordinates={"load": rate, "design": design},
            workers=1,
            **readings(REPORT),
        )
        for rate in (10, 12)
        for design, capacity in (("thin", 6), ("wide", 10))
    ]
    plan = run_jobs(jobs, report=REPORT).study
    report = screen_report(
        plan.report, coordinates={row.row: dict(row.coordinates) for row in plan.rows}
    )
    summaries = [screen_summary(read_run(job.output), report=report) for job in jobs]
    answers = {}
    for name, ready in (("part", summaries[:2]), ("whole", summaries)):
        study = ScreenStudy.from_summaries(
            json.loads(json.dumps(ready)),
            expected=[job.row for job in jobs],
            report=report,
            running=name == "part",
        )
        selection = {"question": "placed", "study": "cut"}
        cases = study_view(study, selection=selection)
        kind = next(one for one in cases["failure_kinds"] if one["kinds"])
        focus = {key: kind[key] for key in ("variant", "weight_kind", "kinds")}
        answers[name] = {
            "variants": variants_view(study, other=study, cost_normalization="total"),
            "cases": study_view(study, selection=selection, focus=focus),
            "tables": {
                table: table_view(
                    study,
                    table=table,
                    selection={**selection, "variant_keys": ['"thin"']},
                )
                for table in ("case_summary", "demand_summary")
            },
        }
    print(json.dumps(answers))


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        main(Path(folder).resolve())
