"""Compare and Timeline views state pair values, usability, gaps and size."""

import json
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from netlab import ModelJob, compare, read_run, readings, run_jobs, views
from netlab.metrics.paired import Unavailable, paired_effect, unusable_seed_value
from netlab.results import TimeRun
from netlab.views import comparison_view, timeline_view

MODELS = Path(__file__).parent / "data/models"


def exact(text, approx, unit=None):
    return {"exact": text, "approx": approx, "unit": unit}


def gbps(text):
    return exact(text, float(Fraction(text)), "Gb/s")


def _offered(rate, unit="Gb/s", scale=1):
    model = yaml.safe_load((MODELS / "placement_diamond.yaml").read_text())
    model["units"]["rate"] = unit
    model["demands"]["d"]["rate"] = rate * scale
    for link in model["network"]["links"].values():
        link["capacity"] *= scale
    return model


def _offer_jobs(tmp_path, report, offers, groups, refused=()):
    jobs = []
    for group in groups:
        for offered in offers:
            row = f"{group}{offered}"
            jobs.append(
                ModelJob(
                    row,
                    _offered(offered),
                    tmp_path / f"{row}.run.json",
                    coordinates={"offer": offered, "group": group},
                    workers=0 if row in refused else 1,
                    **readings(report),
                )
            )
    return jobs


REPORT = {
    "metrics": ["delivered"],
    "placement": "cut",
    "axis": "offer",
    "baseline": 10,
    "claims": {
        "up": {"variant": 12, "metric": "delivered", "normalization": "difference"},
        "up_ratio": {"variant": 12, "metric": "delivered", "normalization": "ratio"},
        "down": {"variant": 9, "metric": "delivered", "normalization": "difference"},
    },
    "family": "per_metric",
    "significance": 0.05,
}


@pytest.fixture(scope="module")
def offers(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("offers")
    jobs = _offer_jobs(tmp_path, REPORT, (10, 12, 9), ("a", "b"), refused={"b9"})
    batch = run_jobs(jobs, report=REPORT)
    return tmp_path, batch


def test_comparison_pairs_state_values_raw_delta_and_usability(offers):
    _, batch = offers
    plan = batch.study
    view = comparison_view(compare(plan, batch), plan=plan)
    pairs = {(pair["baseline"], pair["variant"]): pair for pair in view["pairs"]}
    assert list(pairs) == [("a10", "a12"), ("a10", "a9"), ("b10", "b12"), ("b10", "b9")]

    # Two independent variants of one baseline: +2 and -1 Gb/s in the metric unit.
    up = pairs["a10", "a12"]
    assert up["metrics"] == {
        "delivered": {
            "baseline": {"status": "observed", "value": gbps("10/1")},
            "variant": {"status": "observed", "value": gbps("12/1")},
            "delta": gbps("2/1"),
            "usable": True,
            "reason": None,
            "message": None,
        }
    }
    assert pairs["a10", "a9"]["metrics"]["delivered"]["delta"] == gbps("-1/1")
    # Each pair names only the claims of its own variant.
    assert set(up["claims"]) == {"up", "up_ratio"}
    assert set(pairs["a10", "a9"]["claims"]) == {"down"}
    usable = {"usable": True, "reason": None, "message": None}
    assert up["claims"]["up_ratio"] == usable

    # A row without a reading keeps its pair, value-less and unusable, with why.
    lost = pairs["b10", "b9"]["metrics"]["delivered"]
    assert lost["baseline"] == {"status": "observed", "value": gbps("10/1")}
    assert lost["variant"]["status"] == "unavailable"
    assert "row 'b9'" in lost["variant"]["reason"]
    assert (lost["delta"], lost["usable"], lost["reason"]) == (
        None,
        False,
        "unavailable",
    )
    assert lost["message"] == f"b9 has no value ({lost['variant']['reason']})"
    claim = pairs["b10", "b9"]["claims"]["down"]
    assert claim == {key: lost[key] for key in ("usable", "reason", "message")}

    # Each estimate counts its planned pairs and the usable ones beside n.
    claims = view["claims"]
    assert {
        name: (claim["planned"], claim["usable"], claim["n"])
        for name, claim in claims.items()
    } == {"up": (2, 2, 2), "up_ratio": (2, 2, 2), "down": (2, 1, 2)}
    assert claims["up"]["exact_estimate"] == gbps("2/1")
    assert claims["up"]["effect_unit"] == "Gb/s"
    # The normalized estimate stays with its claim, apart from the raw deltas.
    assert claims["up_ratio"]["normalization"] == "ratio"
    assert claims["up_ratio"]["exact_estimate"] == exact("6/5", 1.2)
    assert claims["down"]["estimate"] is None
    assert "b9" in claims["down"]["unusable_seeds"]
    assert json.loads(json.dumps(view, allow_nan=False)) == view


def test_disjoint_pairs_explain_why_the_table_has_no_medians(tmp_path):
    jobs = _offer_jobs(tmp_path, REPORT, (10, 12, 9), ("a", "b"), refused={"a12", "b9"})
    batch = run_jobs(jobs, report=REPORT)
    report = views.comparison_report(compare(batch.study, batch), plan=batch.study)
    (metric,) = report["summary"]["metrics"]
    assert metric["common_points"] == 0
    assert sum(pair["metrics"]["delivered"]["usable"] for pair in report["pairs"]) == 2
    text = views.summary_text(report["summary"])
    assert "0 common points" in text and text.count("none") == 3
    assert "see the pairs in --json" in metric["reason"].lower()
    assert metric["reason"] in text.split("0 common points", 1)[1]


def test_foreign_record_receipt_still_refuses_the_whole_comparison(offers):
    tmp_path, batch = offers
    plan = batch.study
    (job,) = (job for job in plan.rows if job.row == "a12")
    foreign = replace(
        job,
        model=_offered(11),
        output=tmp_path / "foreign" / "a12.run.json",
    )
    run_jobs([foreign])
    records = {**batch, "a12": read_run(foreign.output)}
    with pytest.raises(
        ValueError, match="'a12' does not match its planned publication receipt"
    ):
        compare(plan, records)


def _units_report(**extra):
    return {
        "metrics": ["delivered"],
        "placement": "cut",
        "axis": "design",
        "baseline": "base",
        **extra,
    }


@pytest.mark.parametrize(
    "report",
    [
        _units_report(),
        _units_report(
            claims={
                "gain": {
                    "variant": "next",
                    "metric": "delivered",
                    "normalization": "ratio",
                }
            },
            family=["gain"],
            significance=0.05,
        ),
    ],
    ids=["without-claims", "with-claim-on-another-variant"],
)
def test_every_pair_states_each_scalar_in_the_units_of_its_rows(tmp_path, report):
    jobs = []
    for trial, rates in enumerate([(10, 12, 10), (10, 9, 10)]):
        for design, rate in zip(("base", "next", "other"), rates, strict=True):
            mega = design == "other" and trial == 1
            model = _offered(rate, "Mb/s", 1000) if mega else _offered(rate)
            row = f"{design}-{trial}"
            jobs.append(
                ModelJob(
                    row,
                    model,
                    tmp_path / f"{row}.run.json",
                    coordinates={"design": design, "trial": trial},
                    workers=1,
                    **readings(report),
                )
            )
    batch = run_jobs(jobs, report=report)
    plan = batch.study
    view = comparison_view(compare(plan, batch), plan=plan)
    pairs = {pair["variant"]: pair for pair in view["pairs"]}
    assert [pair["variant"] for pair in view["pairs"]] == [
        "next-0",
        "other-0",
        "next-1",
        "other-1",
    ]
    # A pair without a claim still states its values and their difference.
    same = pairs["other-0"]
    assert same["claims"] == {}
    assert same["metrics"]["delivered"] == {
        "baseline": {"status": "observed", "value": gbps("10/1")},
        "variant": {"status": "observed", "value": gbps("10/1")},
        "delta": gbps("0/1"),
        "usable": True,
        "reason": None,
        "message": None,
    }
    # Values in different units keep their own units and are not subtracted.
    mixed = pairs["other-1"]["metrics"]["delivered"]
    assert mixed["baseline"] == {"status": "observed", "value": gbps("10/1")}
    assert mixed["variant"] == {
        "status": "observed",
        "value": exact("10000/1", 10000.0, "Mb/s"),
    }
    assert (mixed["delta"], mixed["usable"], mixed["reason"]) == (
        None,
        False,
        "unit_mismatch",
    )
    assert mixed["message"] == (
        "base-1 states Gb/s and other-1 states Mb/s; "
        "values in different units are not subtracted"
    )
    assert pairs["next-1"]["metrics"]["delivered"]["delta"] == gbps("-1/1")
    assert json.loads(json.dumps(view, allow_nan=False)) == view


def test_scalar_readings_follow_the_report_order_and_state_their_units():
    from netlab.results import Quantity
    from netlab.study import _scalar_metrics, _scalar_unit

    assert _scalar_metrics(
        ["delivered", "bac", "cost_power", "time_metrics"], {"bw_at_99_9": 0.999}
    ) == (
        "delivered",
        "bac.area",
        "bac.bw_at_99_9",
        "cost_power.cost_per_healthy_delivery",
        "cost_power.power_per_healthy_delivery",
        "cost_power.cost_per_reliable_delivery",
        "cost_power.power_per_reliable_delivery",
        "time_metrics.worst_loss",
        "time_metrics.weighted_loss",
        "time_metrics.largest_convergence",
    )
    row = {
        "delivered": {"value": {"amount": Fraction(1), "rate_unit": "Gb/s"}},
        "cost_power": {
            "value": {"rate_unit": "Gb/s", "power_per_healthy_delivery": 2.5}
        },
        "time_metrics": {
            "value": {
                "worst_loss": Quantity(Fraction(4), ("Gb/s", "s")),
                "largest_convergence": None,
            }
        },
        "alpha_star": {"value": Fraction(3, 2)},
        "bac": {"status": "not established", "reason": "deadline"},
    }
    assert [
        _scalar_unit(row, metric)
        for metric in (
            "delivered",
            "cost_power.power_per_healthy_delivery",
            "cost_power.cost_per_healthy_delivery",
            "time_metrics.worst_loss",
            "time_metrics.largest_convergence",
            "alpha_star",
            "bac.area",
        )
    ] == ["Gb/s", "W/(Gb/s)", None, ("Gb/s", "s"), None, None, None]


def test_paired_effect_names_the_kind_of_each_unusable_value():
    assert paired_effect(Fraction(12), Fraction(10), "difference") == (Fraction(2), ())
    assert paired_effect(9.0, 10.0, "difference") == (-1.0, ())
    effect, (reason,) = paired_effect(Fraction(3), Fraction(0), "ratio")
    assert effect is None
    assert reason.kind == "zero_denominator"
    # The raw difference of the same pair is usable.
    assert paired_effect(Fraction(3), Fraction(0), "difference") == (Fraction(3), ())
    _, reasons = paired_effect(
        Unavailable("deadline"), -1.0, "log_ratio", design_label="v", baseline_label="b"
    )
    assert [(r.kind, r.message) for r in reasons] == [
        ("unavailable", "v has no value (deadline)"),
        ("nonpositive", "b has a nonpositive value"),
    ]
    _, (overflow,) = paired_effect(1e308, -1e308, "difference")
    assert overflow.kind == "out_of_range"
    # The claim's text keeps its wording.
    assert (
        unusable_seed_value(
            4,
            Unavailable("deadline"),
            -1.0,
            "log_ratio",
            design_label="v",
            baseline_label="b",
        )
        == "seed 4: v has no value (deadline), b has a nonpositive value"
    )
    assert unusable_seed_value(4, 1e308, -1e308, "difference") == (
        "seed 4: normalized effect is outside the floating-point range"
    )


@pytest.fixture(scope="module")
def timed(tmp_path_factory):
    pytest.importorskip("netlab_sim")
    from netlab import TimeSelection

    job = ModelJob(
        "timed",
        MODELS / "timed_outage.yaml",
        tmp_path_factory.mktemp("timed") / "timed.run.json",
        names="timed",
        workers=1,
        time_outputs=TimeSelection(delivery=True),
    )
    run_jobs([job])
    return read_run(job.output)["timed"]


def _with_run(outcome, change):
    (study,) = outcome.time_studies
    row = deepcopy(study.runs[0]._row)
    change(row)
    return SimpleNamespace(
        name=outcome.name,
        time_studies=(
            replace(study, runs=(TimeRun(row, study.runs[0]._owner_model),)),
        ),
    )


def _seconds(start, end):
    return [exact(f"{start}/1", float(start), "s"), exact(f"{end}/1", float(end), "s")]


def test_timeline_tells_a_zero_delivery_from_a_gap(timed):
    view = timeline_view(timed, 0, 0)
    delivery = view["delivery"]
    assert [
        (row["interval"], row["delivered"]["exact"]) for row in delivery["value"]
    ] == [(_seconds(0, 1), "2/1"), (_seconds(1, 3), "0/1"), (_seconds(3, 4), "2/1")]
    # A recorded zero is an observation, not a gap.
    assert delivery["gaps"] == []


@pytest.mark.parametrize(
    ("dropped", "gaps"),
    [((1,), [(1, 3)]), ((0, 2), [(0, 1), (3, 4)]), ((0, 1, 2), [(0, 4)])],
)
def test_timeline_marks_each_gap_inside_coverage(timed, dropped, gaps):
    # NetLab-Model refuses overlapping rows and rows outside coverage, not gaps
    # or a registered leaf without rows.
    def drop(row):
        row["delivery"] = [
            item for index, item in enumerate(row["delivery"]) if index not in dropped
        ]

    delivery = timeline_view(_with_run(timed, drop), 0, 0)["delivery"]
    assert delivery["gaps"] == [
        {"demand": "gold", "expansion": 0, "interval": _seconds(start, end)}
        for start, end in gaps
    ]


def test_timeline_gives_a_registered_leaf_without_rows_its_whole_coverage(timed):
    def second_leaf(row):
        (loss,) = row["loss"]
        silver = {**loss, "leaf": {"demand": "silver", "expansion": 0}}
        # A leaf may have loss rows for several periods; it is still one leaf.
        row["loss"] = [
            loss,
            {**loss, "period": [0, 2]},
            silver,
            silver | {"period": [1, 3]},
        ]

    run = _with_run(timed, second_leaf)
    assert run.time_studies[0].runs[0].leaves == (("gold", 0), ("silver", 0))
    delivery = timeline_view(run, 0, 0)["delivery"]
    assert len(delivery["value"]) == 3
    assert delivery["gaps"] == [
        {"demand": "silver", "expansion": 0, "interval": _seconds(0, 4)}
    ]

    def unrequested(row):
        second_leaf(row)
        del row["delivery"]

    assert timeline_view(_with_run(timed, unrequested), 0, 0)["delivery"] == {
        "status": "not_requested",
        "value": None,
    }


def test_timeline_states_stability_only_by_its_start(timed):
    view = timeline_view(timed, 0, 0)
    assert view["stable_from"] == exact("3/1", 3.0, "s")

    # Delivery recovers at 3 s, but without a certified start nothing says stable.
    def uncertified(row):
        row["convergence"] = {}
        row["run"]["status"] = "deadline_exceeded"

    view = timeline_view(_with_run(timed, uncertified), 0, 0)
    assert (
        view["delivery"]["value"][-1]["delivered"]
        == view["delivery"]["value"][0]["delivered"]
    )
    assert view["stable_from"] is None
    assert [key for key in view if "stab" in key or "recover" in key] == ["stable_from"]


def test_timeline_view_refuses_evidence_beyond_its_size_limit(timed):
    view = timeline_view(timed, 0, 0)
    assert views._encoded_size(view, views._TIMELINE_BYTES) is not None
    assert views._TIMELINE_BYTES == 3 * 1024**2 + 768 * 1024

    def flood(row):
        (first, *_) = row["delivery"]
        row["delivery"] = [
            {**first, "interval": [f"{index}/5000", f"{index + 1}/5000"]}
            for index in range(20_000)
        ]

    with pytest.raises(
        ValueError,
        match=r"more evidence than a time view returns \(3932160 encoded bytes\)",
    ):
        timeline_view(_with_run(timed, flood), 0, 0)
