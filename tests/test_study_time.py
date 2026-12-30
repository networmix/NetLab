"""Study measurements from live, published and reopened time answers."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import fields, replace
from fractions import Fraction
from pathlib import Path

import netlab_model as nm
import pytest
import yaml

import netlab
from netlab import ModelJob, read_run, run_jobs
from netlab._diff_text import diff_text
from netlab._failure_list import Followed
from netlab._run_course import NEEDS_RECOVERY
from netlab._screen_run import time_run_view
from netlab._screen_study import ScreenStudy
from netlab._screen_variants import variants_view
from netlab.jobs import _publish, _run_job
from netlab.results import Quantity, TimeSelection
from netlab.views import timeline_view

MODEL = Path(__file__).parent / "data/models/timed_outage.yaml"
REPORT = {"metrics": ["time_metrics"], "loss_over_time": "/timed"}


def test_time_reading_is_a_compatible_subset_with_exact_capture_instants(tmp_path):
    pytest.importorskip("netlab_sim.frontend")
    job = ModelJob(
        "time",
        MODEL,
        tmp_path / "time.json",
        names=("timed",),
        workers=1,
        **netlab.readings(
            {
                **REPORT,
                "time_outputs": TimeSelection(
                    delivery=True, tables_at=(0, Fraction(1, 2))
                ),
            }
        ),
    )
    undeclared = replace(
        job, row="undeclared", output=tmp_path / "other.json", metrics={}
    )
    records = run_jobs([job, undeclared])
    preview = netlab.run(nm.read_model(MODEL), names=("timed",), workers=1)
    expected = {
        "time_metrics": {
            "status": "established",
            "value": {
                "worst_loss": Quantity(Fraction(4), ("Gb/s", "s")),
                "weighted_loss": Quantity(Fraction(4), ("Gb/s", "s")),
                "largest_convergence": None,
            },
            "reasons": {"largest_convergence": NEEDS_RECOVERY},
            "horizon": Quantity(Fraction(4), "s"),
        }
    }
    assert netlab.measure(preview, report=REPORT) == expected
    assert netlab.measure(records[job.row], report=REPORT) == expected
    reopened = read_run(job.output)
    subset = {**REPORT, "time_outputs": TimeSelection(tables_at=(0.5,))}
    assert netlab.measure(reopened, report=subset) == expected
    absent = {**REPORT, "time_outputs": TimeSelection(tables_at=(Fraction(3, 4),))}
    with pytest.raises(ValueError, match="report's readings"):
        netlab.measure(reopened, report=absent)
    # The answer holds the same times whether or not they were asked for before.
    late = netlab.measure(records[undeclared.row], report=REPORT)
    assert late == {"time_metrics": {**expected["time_metrics"], "post_hoc": True}}
    netlab.check_row(job, reopened)
    altered = replace(
        job, time_outputs=TimeSelection(delivery=True, tables_at=(0, 0.5))
    )
    with pytest.raises(ValueError, match="other settings"):
        netlab.check_row(altered, reopened)


def test_a_report_names_every_time_output_that_the_record_lacks(tmp_path):
    pytest.importorskip("netlab_sim.frontend")
    wanted = {
        "delivery": True,
        "tables_at": (1,),
        "loads": True,
        "recovery": True,
        "fullest": True,
    }
    assert wanted.keys() == {one.name for one in fields(TimeSelection)}
    bare, full = (
        ModelJob(row, MODEL, tmp_path / f"{row}.json", workers=1, time_outputs=outputs)
        for row, outputs in (
            ("bare", TimeSelection()),
            ("full", TimeSelection(**wanted)),
        )
    )
    records = run_jobs([bare, full])
    for name, value in wanted.items():
        report = {**REPORT, "time_outputs": TimeSelection(**{name: value})}
        reading = netlab.measure(records["full"], report=report)["time_metrics"]
        assert reading["status"] == "established"
        lacks = "forwarding table at 1" if name == "tables_at" else name
        with pytest.raises(ValueError, match=f"'bare' was not run with .*{lacks}"):
            netlab.measure(records["bare"], report=report)


def test_time_reading_explains_missing_convergence_and_keeps_full_loss():
    pytest.importorskip("netlab_sim.frontend")
    authored = yaml.safe_load(MODEL.read_text())
    authored["questions"]["timed"]["quiet_time"] = 2
    preview = netlab.run(nm.build_model(authored), names=("timed",), workers=1)
    # The outage ends at 3 s. The full window closes at 4 s, just one second
    # later, so the two-second quiet interval is not certified.
    reading = netlab.measure(preview, report=REPORT)["time_metrics"]
    loss = Quantity(Fraction(4), ("Gb/s", "s"))
    assert reading == {
        "status": "established",
        "value": {
            "worst_loss": loss,
            "weighted_loss": loss,
            "largest_convergence": None,
        },
        "reasons": {
            "largest_convergence": "Case 0 did not converge: "
            "routes still changed at the end of the run"
        },
        "horizon": Quantity(Fraction(4), "s"),
    }


@pytest.mark.parametrize("recovery", [True, False])
def test_convergence_counts_from_the_event_or_says_what_it_needs(tmp_path, recovery):
    pytest.importorskip("netlab_sim.frontend")
    authored = yaml.safe_load(MODEL.read_text())
    for node in authored["network"]["nodes"].values():
        node["fib_update_time"] = 1
    # Routes change until 2 s and 4 s, each time for 1 s.
    authored["questions"]["timed"]["horizon"] = 8
    report = {**REPORT, "time_outputs": TimeSelection(recovery=recovery)}
    job = ModelJob(
        "time",
        authored,
        tmp_path / "time.run.json",
        workers=1,
        **netlab.readings(report),
    )
    run_jobs([job])
    record = read_run(job.output)
    (study,) = record["timed"].time_studies
    (run,) = study.runs
    assert run.stable_from == Quantity(Fraction(4), "s")
    reading = netlab.measure(record, report=report)["time_metrics"]
    view = variants_view(ScreenStudy.from_runs([record]), use_study_question=True)
    shown = view["timed_overview"][0]["metrics"]["convergence"]
    if recovery:
        lasted = Quantity(Fraction(1), "s")
        assert run.convergence.value == study.largest_convergence == lasted
        assert reading["value"]["largest_convergence"] == lasted
        assert "reasons" not in reading
        assert (shown["value"]["exact"], shown["reasons"]) == ("1/1", {})
    else:
        assert run.convergence.gap.kind == "not_recorded"
        assert study.largest_convergence is None
        assert reading["reasons"] == {"largest_convergence": NEEDS_RECOVERY}
        assert (shown["value"], shown["needs"]) == (None, NEEDS_RECOVERY)
        assert run.convergence.gap.reason == NEEDS_RECOVERY
        timed = record["timed"]
        for told in (timeline_view(timed, 0, 0), *netlab.answer_readings(timed)):
            assert told["convergence_reason"] == NEEDS_RECOVERY
        (gap,) = time_run_view(record, question="timed")["convergence_reading"]["gaps"]
        assert (gap["kind"], gap["reason"]) == ("not_recorded", NEEDS_RECOVERY)
        report = netlab.diff(job.output, job.output)
        ((pair,),) = (group["pairs"] for group in report["groups"])
        (answer,) = [one for one in pair["answers"] if one["question"] == "timed"]
        compared = answer["metrics"]["largest.convergence"]
        assert compared == dict(
            before=None,
            after=None,
            delta=None,
            reason=NEEDS_RECOVERY,
            incomplete={"before": NEEDS_RECOVERY, "after": NEEDS_RECOVERY},
        )
        assert NEEDS_RECOVERY in diff_text(report)


def test_routes_that_change_without_delay_took_no_time(tmp_path):
    pytest.importorskip("netlab_sim.frontend")
    authored = yaml.safe_load(MODEL.read_text())
    authored["questions"]["timed"]["outages"] = [{"failures": "cut", "start": 0}]
    authored["questions"]["calm"] = {
        name: value
        for name, value in authored["questions"]["timed"].items()
        if name != "outages"
    }
    source = tmp_path / "model.yaml"
    source.write_text(yaml.safe_dump(authored))
    for recovery in (True, False):
        kept = TimeSelection(delivery=True, recovery=recovery)
        record = netlab.run(
            nm.read_model(source),
            names=("timed", "calm"),
            workers=1,
            time_outputs=kept,
        )
        found = {}
        for name in ("timed", "calm"):
            (run,) = record[name].time_studies[0].runs
            followed = Followed(name, 0, 0, run)
            found[name] = str(run.convergence.gap), str(followed.loss_during.gap)
        assert found == {
            "timed": ("no time elapsed",) * 2,
            "calm": ("no route changed",) * 2,
        }


@pytest.mark.timeout(120)
def test_time_claim_checks_units_horizon_and_incomplete_operands(tmp_path, monkeypatch):
    sim = pytest.importorskip("netlab_sim.frontend")
    report = {
        **REPORT,
        "axis": "design",
        "baseline": "base",
        "claims": {
            "loss": {
                "variant": "candidate",
                "metric": "time_metrics.weighted_loss",
                "normalization": "difference",
            },
        },
        "family": ["loss"],
        "significance": 0.05,
    }
    original = yaml.safe_load(MODEL.read_text())
    base = ModelJob(
        "base",
        original,
        tmp_path / "base.json",
        coordinates={"design": "base"},
        workers=1,
        **netlab.readings(report),
    )
    candidate = replace(
        base,
        row="candidate",
        output=tmp_path / "candidate.json",
        coordinates={"design": "candidate"},
    )
    variants = []
    for kind in ("rate", "time", "horizon", "offered"):
        model = deepcopy(original)
        if kind == "rate":
            model["units"]["rate"] = "Mb/s"
        elif kind == "time":
            model["units"]["time"] = "ms"
        elif kind == "horizon":
            model["questions"]["timed"]["horizon"] = 5
        else:
            model["demands"]["gold"]["rate"] = 3
        variants.append(replace(candidate, model=model))

    saved = _publish(base, _run_job(base))
    errors = ("rate units", "time units", "horizons", None)
    for job, error in zip(variants, errors, strict=True):
        other = _publish(job, _run_job(job))
        assert other.status == "completed", other.reason
        records = {"base": saved, "candidate": other}
        if error is not None:
            with pytest.raises(ValueError, match=error):
                netlab.compare([base, job], records, report=report)
            if error == "horizons":
                convergence = deepcopy(report)
                convergence["claims"]["loss"]["metric"] = (
                    "time_metrics.largest_convergence"
                )
                with pytest.raises(ValueError, match="horizons"):
                    netlab.compare([base, job], records, report=convergence)
        else:
            claim = netlab.compare([base, job], records, report=report)["claims"][
                "loss"
            ]
            # The same two-second outage loses 4 and 6 (Gb/s) × s.
            assert (
                claim["estimate"],
                claim["p"],
                claim["p_adj"],
                claim["conclusion"],
            ) == (
                2,
                None,
                None,
                "not established",
            )
            assert claim["effect_unit"] == ("Gb/s", "s")
            assert "one matched pair" in claim["reason"]

    original_run = sim.run

    def short(request, **options):
        return original_run(request, event_budget=7, **options)

    monkeypatch.setattr(sim, "run", short)
    other = _publish(candidate, _run_job(candidate))
    (study,) = other["timed"].time_studies
    assert study.runs[0].lost == Quantity(Fraction(4), ("Gb/s", "s"))
    result = netlab.compare(
        [base, candidate], {"base": saved, "candidate": other}, report=report
    )
    reading = result["rows"]["candidate"]["time_metrics"]
    assert reading["status"] == "not established" and "window" in reading["reason"]
    claim = result["claims"]["loss"]
    assert claim["estimate"] is None and "candidate" in claim["unusable_seeds"]
