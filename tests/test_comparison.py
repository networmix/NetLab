"""The variants of a comparison side by side, against medians and effects by hand."""

from __future__ import annotations

import json
from fractions import Fraction
from math import inf

import pytest

from netlab import ModelJob, compare, measure, read_run, readings, run_jobs
from netlab._comparison import compared_metrics
from netlab._screen_study import ScreenStudy, study_view
from netlab.metrics.catalog import catalog
from netlab.metrics.distributions import weighted_median
from netlab.study import _REQUIRED, _comparison_grid, _scalar_metrics
from netlab.views import summary_view
from tests.test_study import _stretch_diamond, _stretch_report, _stretch_row

F = Fraction


def _compared(rows, baseline, significance=None, claims=()):
    """Compare healthy deliveries given as (coordinates, amount or reason)."""
    jobs = [
        ModelJob(f"r{i}", {}, f"r{i}.json", coordinates=coordinates)
        for i, (coordinates, _) in enumerate(rows)
    ]
    found = {
        job.row: {
            "delivered": {"status": "not established", "reason": amount}
            if isinstance(amount, str)
            else {"value": {"amount": F(amount), "rate_unit": "Gb/s"}}
        }
        for job, (_, amount) in zip(jobs, rows, strict=True)
    }
    report = {"metrics": ["delivered"], "axis": "design", "baseline": baseline}
    plan, keys, pairs, _ = _comparison_grid(jobs, report)
    (metric,) = compared_metrics(
        plan,
        keys,
        pairs,
        found,
        ("delivered",),
        {},
        (type(baseline), baseline),
        significance,
        {("delivered", (type(v), v)): ("claim", how) for v, how in claims},
        formal=True,
    )
    return metric


def test_the_effect_is_the_mean_of_the_pairs_and_not_of_the_medians():
    # The medians are 1 and 2. The pairs differ by -1, -1 and 5, so by 1 on average.
    rows = [
        ({"design": name, "seed": seed}, amount)
        for name, amounts in (("a", (1, 1, 7)), ("b", (2, 2, 2)))
        for seed, amount in enumerate(amounts)
    ]
    metric = _compared(rows, "b", 0.05, [("a", "difference")])
    assert (metric["units"], metric["better"]) == (("Gb/s",), "higher")
    base, other = metric["variants"]
    assert (base["variant"], base["baseline"], base["median"]) == ("b", True, 2)
    assert (other["median"], other["effect"]["exact_estimate"]) == (1, 1)
    assert (other["effect"]["claim"], other["effect"]["post_hoc"]) == ("claim", False)
    assert other["effect"]["ci_low"] < 1 < other["effect"]["ci_high"]
    assert "effect" not in base
    # Without a claim the metric's own normalization holds, chosen after the run.
    effect = _compared(rows, "b")["variants"][1]["effect"]
    assert (effect["normalization"], effect["post_hoc"]) == ("log_ratio", True)
    assert effect["estimate"] == pytest.approx(float(F(1 * 1 * 7, 8)) ** (1 / 3))
    assert effect["ci_low"] is None


def test_a_point_that_one_variant_lacks_leaves_the_others_out_of_the_median():
    # Two variables and two seeds. The row of b at load 2 and seed 1 has no answer.
    amounts = {"a": (10, 20, 30, 40), "b": (12, 30, 33, "refused")}
    rows = [
        ({"design": name, "load": load, "seed": seed}, amount)
        for name, values in amounts.items()
        for (load, seed), amount in zip(
            ((1, 0), (1, 1), (2, 0), (2, 1)), values, strict=True
        )
    ]
    metric = _compared(rows, "a", 0.05)
    assert metric["common_points"] == 3
    base, other = metric["variants"]
    assert (base["median"], other["median"]) == (20, 30)
    left_out = base["points"][-1]
    assert (left_out["value"], left_out["included"]) == (40, False)
    assert left_out["coordinates"] == {"design": "a", "load": 2, "seed": 1}
    refused = other["points"][-1]
    assert (refused["value"], refused["included"]) == (None, False)
    assert refused["reason"].endswith("refused")
    effect = other["effect"]
    assert effect["pairs"] == {"usable": 3, "planned": 4}
    assert effect["estimate"] == pytest.approx((1.2 * 1.5 * 1.1) ** (1 / 3))
    # Three of four planned pairs prove nothing.
    assert (effect["ci_low"], effect["ci_high"], effect["p"]) == (None, None, None)
    assert [item["variant"] for item in effect["unusable"]] == ["r7"]


def test_variants_that_python_or_json_would_merge_stay_apart():
    rows = [({"design": v}, amount) for v, amount in ((1, 10), ("1", 20), (True, 30))]
    metric = _compared(rows, 1)
    assert [(v["variant"], v["median"]) for v in metric["variants"]] == [
        (1, 10),
        ("1", 20),
        (True, 30),
    ]
    assert [type(v["variant"]) for v in metric["variants"]] == [int, str, bool]


def test_another_baseline_after_the_run_is_descriptive(tmp_path):
    def job(capacity):
        document = {
            "units": {"rate": "Gb/s", "resolution": 1},
            "network": {
                "nodes": {"A": {}, "B": {}},
                "links": {"ab": {"ends": ["A", "B"], "capacity": capacity}},
            },
            "domains": {
                "net": {"nodes": "**", "forwarding": {"routing": "shortest_paths"}}
            },
            "demands": {"d": {"source": "A", "destination": "B", "rate": 100}},
            "questions": {"fit": {"type": "placement", "demands": "d"}},
        }
        return ModelJob(
            f"c{capacity}",
            document,
            tmp_path / f"{capacity}.run.json",
            coordinates={"capacity": capacity},
            workers=1,
            **readings(report),
        )

    report = {
        "metrics": ["delivered"],
        "placement": "fit",
        "axis": "capacity",
        "baseline": 20,
        "claims": {
            "more": {
                "variant": 40,
                "metric": "delivered",
                "normalization": "difference",
            }
        },
        "family": ["more"],
        "significance": 0.05,
    }
    jobs = [job(capacity) for capacity in (20, 40, 80)]
    batch = run_jobs(jobs, report=report)
    paths = [row.output for row in jobs]
    (metric,) = compare(batch.study, paths)["metrics"]
    effects = {v["variant"]: v.get("effect") for v in metric["variants"]}
    assert effects[20] is None
    assert (effects[40]["exact_estimate"], effects[40]["claim"]) == (20, "more")
    assert [effects[v]["post_hoc"] for v in (40, 80)] == [False, True]

    other = {**batch.study.report, "baseline": 80, "claims": {}, "family": ()}
    for records in (paths, dict(batch)):
        result = compare(batch.study, records, report=other)
        (metric,) = result["metrics"]
        assert [v["variant"] for v in metric["variants"]] == [80, 20, 40]
        assert all(v["effect"]["post_hoc"] for v in metric["variants"][1:])
        assert metric["variants"][1]["effect"]["estimate"] == pytest.approx(0.25)
    view = summary_view(result, rows=batch.study.rows, report=other)
    json.dumps(view)
    (cell,) = [
        c for c in view["metrics"][0]["variants"] if c["variant"]["value"] == "20"
    ]
    assert cell["points"][0]["coordinates"] == [
        {"name": "capacity", "type": "int", "value": "20"}
    ]
    assert (cell["effect"]["interval"], cell["effect"]["post_hoc"]) == (None, True)

    late = compare(
        batch.study, paths, report={**batch.study.report, "significance": 0.1}
    )
    assert late["claims"]["more"]["post_hoc"] is True


def test_only_an_effect_declared_before_the_run_is_tested():
    # A plan declares b against a. The pairs of c vary as little, so it would pass too.
    rows = [
        ({"design": name, "seed": seed}, amount)
        for name, amounts in (("a", (10, 20)), ("b", (12, 25)), ("c", (13, 27)))
        for seed, amount in enumerate(amounts)
    ]
    metric = _compared(rows, "a", 0.05, [("b", "log_ratio")])
    _, declared, chosen = (item.get("effect") for item in metric["variants"])
    assert (declared["post_hoc"], chosen["post_hoc"]) == (False, True)
    assert None not in (declared["ci_low"], declared["ci_high"], declared["p"])
    assert (chosen["ci_low"], chosen["ci_high"], chosen["p"]) == (None, None, None)
    assert chosen["estimate"] == pytest.approx((1.3 * 1.35) ** 0.5)


@pytest.mark.parametrize(
    ("drawn", "note"), [(False, "median by probability"), (True, "median by draws")]
)
def test_the_p99_of_study_says_how_the_cases_count(tmp_path, drawn, note):
    modes = [{"weight": 1, "failures": [{"links": link}]} for link in ("bd", "ac")]
    question = {"type": "placement", "demands": "**", "failures": ["trial"]}
    if drawn:
        question |= {"iterations": 8, "seed": 1}
    document = _stretch_diamond(
        failures={"trial": {"modes": modes}}, questions={"placed": question}
    )
    job = _stretch_row(tmp_path, _stretch_report(failure_study="trial"), document)
    run_jobs([job])
    view = study_view(ScreenStudy.from_runs([read_run(job.output)]), selection={})
    (metric,) = [item for item in view["metrics"] if item["key"] == "p99"]
    assert metric["note"] == note
    # Beside another kind of weight a column has the same words.
    assert list(metric["notes_by_weight_kind"].values()) == [note]


def test_study_and_compare_have_one_p99(tmp_path):
    # Chances 1/4 healthy with a p99 of 3/2, 1/2 with 3/2 and 1/4 with 1. The median
    # is 3/2, and the mean would be 11/8.
    document = _stretch_diamond(
        failures={
            "trial": {
                "modes": [
                    {"weight": 1, "failures": []},
                    {"weight": 2, "failures": [{"links": "bd"}]},
                    {"weight": 1, "failures": [{"links": "ac"}]},
                ]
            }
        },
        questions={
            "placed": {"type": "placement", "demands": "**", "failures": ["trial"]}
        },
    )
    report = _stretch_report(failure_study="trial")
    job = _stretch_row(tmp_path, report, document)
    run_jobs([job])
    record = read_run(job.output)
    value = measure(record, report=report)["latency_stretch"]["value"]
    assert value["failure_p99"] == 1.5
    view = study_view(
        ScreenStudy.from_runs([record]),
        selection={"question": "placed", "study": "trial", "state": []},
    )
    (variant,) = view["variants"]
    assert F(variant["values"]["p99"]["value"]["exact"]) == F(3, 2)


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([(1, 1), (7, 1)], 4),
        ([(1, 1), (7, 2)], 7),
        ([(F(1), F(1, 2)), (F(3), F(1, 4)), (F(5), F(1, 4))], 2),
        ([(3, 5)], 3),
        ([(1.0, 1), (inf, 1)], inf),
    ],
)
def test_a_weighted_median_counts_each_value_by_its_weight(values, expected):
    assert weighted_median(values) == expected


def test_the_catalog_has_every_scalar_reading_once():
    names = [item.name for item in catalog(bw_levels=[0.9, 0.999])]
    levels = {"bw_at_90": 0.9, "bw_at_99_9": 0.999}
    assert tuple(names) == _scalar_metrics(tuple(_REQUIRED), levels)
    facts = {item.name: item for item in catalog(bw_levels=[0.999])}
    share = facts["bac.bw_at_99_9"]
    assert (share.label, share.better, share.normalization, share.question) == (
        "BW@99.9",
        "higher",
        "difference",
        "placement",
    )
    assert facts["cost_power.cost_per_healthy_delivery"].normalization == "log_ratio"
    assert facts["draw_losses.loss_probability"].better == "lower"
    with pytest.raises(ValueError, match="Unknown study metric 'nope'"):
        catalog(["nope"])
