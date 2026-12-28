"""Answer for the tests of a study's page: two variants with two runs each.

Prints the answers to the page as JSON: ``whole`` with all four runs, and ``part`` while
the second run of each variant is still being computed. In both, another run stands
beside the study. ``cases`` has the distribution over the cases, with the failed
elements of one kind of failure. ``timed`` has two studies of one time question without
metrics side by side, the second one without its route changes, and ``quantities`` the
readings of each type of question. ``no_offered`` has a draw loss with no traffic offered.
"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from netlab import (
    ModelJob,
    TimeSelection,
    answer_readings,
    read_run,
    readings,
    run_jobs,
)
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


def over_time(folder):
    """Compare a question over time that names no metric with a run that kept less."""
    asked = model(10, 6)
    asked["domains"]["net"]["forwarding"] = {
        "routing": "shortest_paths",
        "admission": "none",
    }
    for node in asked["network"]["nodes"].values():
        node |= {"detection_time": 0, "fib_update_time": 1, "local_repair": False}
    asked["domains"]["net"]["spf_delay"] = 0
    asked["failures"]["second"] = {"links": "y"}
    asked["questions"] = {
        "timed": {
            "type": "loss_over_time",
            "demands": "**",
            "failures": "cut",
            "horizon": 8,
            "outages": [{"failures": "second", "start": 4, "end": 6}],
        },
        "flow": {"type": "max_flow", "source": "A", "destination": "Z"},
    }
    studies, quantities = [], []
    for recovery in (True, False):
        kept = TimeSelection(delivery=True, recovery=recovery)
        path = folder / f"timed-{recovery}.run.json"
        run_jobs([ModelJob("one", asked, path, workers=1, time_outputs=kept)])
        run = read_run(path)
        studies.append(ScreenStudy.from_runs([run]))
        quantities += [one for name in run for one in answer_readings(run[name])]
    pairs = {
        name: variants_view(
            studies[0], answer_question="timed", other=other, other_question="timed"
        )
        for name, other in zip(("same", "missing"), studies, strict=False)
    }
    return {"timed": pairs, "quantities": quantities}


def no_offered(folder):
    model_path = Path(__file__).resolve().parents[3] / "tests/data/models/failover.yaml"
    if not model_path.is_file():
        raise FileNotFoundError(f"Missing test model: {model_path}")
    path = folder / "failover.run.json"
    run_jobs(
        [ModelJob("failover", model_path, path, names=("reference_lost",), workers=1)]
    )
    study = ScreenStudy.from_runs([read_run(path)])
    return variants_view(
        study, question="reference_lost", failures="always", use_study_question=True
    )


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
    print(json.dumps(answers | over_time(folder) | {"no_offered": no_offered(folder)}))


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        main(Path(folder).resolve())
