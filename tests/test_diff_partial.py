"""A comparison says what runs that stopped early leave unknown."""

from pathlib import Path

import pytest
import yaml

import netlab
from netlab import ModelJob, TimeSelection
from netlab._diff_text import diff_text
from netlab._run_course import NEEDS_RECOVERY
from netlab.jobs import _publish, _run_job

pytest.importorskip("netlab_sim")
MODEL = Path(__file__).parent / "data/models/timed_loads.yaml"
EVERY = {"links": "**", "any": "all"}


def publish(
    folder,
    name,
    monkeypatch,
    *,
    budget=None,
    horizon=100,
    rate=10,
    delivery=True,
    outages=(),
    recovery=False,
):
    """Run one failure that is over at once and one that takes longer."""
    from netlab_sim import frontend

    document = yaml.safe_load(MODEL.read_text())
    document["failures"] = {"all": EVERY, "node": {"nodes": "B"}}
    # The failure of a node without links takes fewer events than that of node B.
    document["network"]["nodes"]["E"] = {}
    document["failures"]["each"] = {"nodes": ["B", "E"], "any": 1}
    document["demands"]["d"]["rate"] = rate
    document["questions"]["timed"].update(
        failures=["all", "node", "each"], horizon=horizon
    )
    if outages:
        document["questions"]["timed"]["outages"] = [*outages]
    source = folder / f"{name}.yaml"
    source.write_text(yaml.safe_dump(document))
    job = ModelJob(
        name,
        source,
        folder / f"{name}.run.json",
        workers=1,
        time_outputs=TimeSelection(delivery=delivery, recovery=recovery),
    )
    with monkeypatch.context() as patch:
        if budget is not None:
            solve = frontend.run
            patch.setattr(
                frontend,
                "run",
                lambda *a, **options: solve(*a, event_budget=budget, **options),
            )
        _publish(job, _run_job(job))
    return job.output


def compared(before, after):
    report = netlab.diff(before, after)
    ((pair,),) = (group["pairs"] for group in report["groups"])
    answers = {
        one["study"]: one for one in pair["answers"] if one["question"] == "timed"
    }
    return answers, diff_text(report)


def test_a_stopped_run_leaves_a_lower_bound(tmp_path, monkeypatch):
    whole = publish(tmp_path, "whole", monkeypatch)
    # The run of all links is complete after nine events, that of node B is not.
    stopped = publish(tmp_path, "stopped", monkeypatch, budget=9)
    answers, text = compared(whole, stopped)
    metrics = answers["node"]["metrics"]
    for name, exact in (("worst.loss", "250/1"), ("largest.during.lost_share", "1/2")):
        reading = metrics[name]
        assert "bound" not in reading["before"]
        assert (reading["after"]["exact"], reading["after"]["bound"]) == (
            exact,
            "at_least",
        )
        assert reading["delta"] is None
    # Nothing is lost after the convergence that the stopped run did not reach.
    assert metrics["largest.end.lost_share"]["after"] is None
    assert metrics["largest.convergence"]["after"] is None
    (case,) = answers["node"]["cases"]
    assert case["metrics"]["during.lost_share"]["after"]["bound"] == "at_least"
    assert "bound" not in str(answers["all"]["metrics"])
    assert "250 Mb → at least 250 Mb" in text
    assert "1 runs: 1 stopped at 50 of 100 ms (budget_exceeded)" in text


def test_a_run_that_did_not_settle_leaves_the_end_unknown(tmp_path, monkeypatch):
    whole = publish(tmp_path, "whole", monkeypatch)
    short = publish(tmp_path, "short", monkeypatch, horizon=40)
    answers, _ = compared(short, short)
    metrics = answers["node"]["metrics"]
    # The volume is that of the horizon asked for. The convergence was not over.
    assert metrics["worst.loss"]["delta"]["exact"] == "0/1"
    during = metrics["largest.during.lost_share"]
    assert during["before"]["bound"] == "at_least" and during["delta"] is None
    assert during["reason"] == "a lower bound has no difference"
    assert "largest.end.lost_share" not in metrics
    answers, _ = compared(whole, whole)
    assert "bound" not in str(answers)


def test_no_traffic_has_no_share_of_loss(tmp_path, monkeypatch):
    empty = publish(tmp_path, "empty", monkeypatch, rate=0)
    answers, _ = compared(empty, empty)
    metrics = answers["node"]["metrics"]
    assert not any(name.endswith("lost_share") for name in metrics)
    assert metrics["worst.loss"]["after"]["exact"] == "0/1"


def test_a_stopped_run_does_not_hide_the_others(tmp_path, monkeypatch):
    whole = publish(tmp_path, "whole", monkeypatch)
    stopped = publish(tmp_path, "stopped", monkeypatch, budget=9)
    study = netlab.read_run(stopped)["timed"].time_studies[2]
    done = [run.complete for run in study.runs if run.weight]
    assert sorted(done) == [False, True]
    answers, text = compared(whole, stopped)
    answer = answers["each"]
    assert answer["reason"] == "incomplete time window"
    assert all(one["delta"] is None for one in answer["metrics"].values())
    known = [case["metrics"]["end.lost"] for case in answer["cases"]]
    assert [one["delta"] is not None for one in known] == done
    assert {one["reason"] for one in known} == {None, "incomplete time window"}
    assert answer["compared_cases"] == {"known": 1, "total": 2}
    assert "1 of 2 cases compared: incomplete time window" in text
    # Nothing is left to compare where the only run stopped.
    assert "No comparison: incomplete time window" in text


def test_a_case_without_a_difference_is_not_counted(tmp_path, monkeypatch):
    # Without delivery and before the routes settle no reading is left but the weight.
    short = publish(tmp_path, "short", monkeypatch, horizon=40, delivery=False)
    answers, _ = compared(short, short)
    given = {
        study: [
            any(
                one["delta"] is not None
                for name, one in case["metrics"].items()
                if name != "weight"
            )
            for case in answer["cases"]
        ]
        for study, answer in answers.items()
    }
    assert not any(map(any, given.values()))
    for study, answer in answers.items():
        counts = {"known": 0, "total": len(given[study])}
        assert answer["compared_cases"] == counts
    # A difference of 0 is one.
    whole = publish(tmp_path, "whole", monkeypatch)
    answers, _ = compared(whole, whole)
    assert answers["each"]["compared_cases"] == {"known": 2, "total": 2}


def test_the_schedule_is_the_declared_one(tmp_path, monkeypatch):
    outages = [{"failures": "node", "start": 60, "end": 80}]
    # The run of all links stops before the outage starts.
    whole = publish(tmp_path, "whole", monkeypatch, outages=outages)
    stopped = publish(tmp_path, "stopped", monkeypatch, budget=6, outages=outages)
    other = [{"failures": "node", "start": 61, "end": 80}]
    moved = publish(tmp_path, "moved", monkeypatch, outages=other)
    answers, _ = compared(whole, stopped)
    assert not netlab.read_run(stopped)["timed"].time_studies[0].runs[-1].complete
    for answer in answers.values():
        assert answer["before"]["outages"] == answer["after"]["outages"] != []
        assert answer["reason"] == "incomplete time window"
    answers, _ = compared(whole, moved)
    reasons = {answer["reason"] for answer in answers.values()}
    assert reasons == {"different outage schedules"}


def test_convergence_counts_from_the_event(tmp_path, monkeypatch):
    # Routes change after 0, 200 and 400 ms, and come to rest 50 ms later each time.
    outages = [{"failures": "node", "start": 200, "end": 400}]
    run = publish(
        tmp_path, "run", monkeypatch, horizon=600, outages=outages, recovery=True
    )
    # The runs stop after the first change, so a later one can take longer.
    stopped = publish(
        tmp_path,
        "stopped",
        monkeypatch,
        budget=9,
        horizon=600,
        outages=outages,
        recovery=True,
    )
    (_, last) = netlab.read_run(run)["timed"].time_studies[0].runs
    assert last.stable_from.amount > 50
    answers, text = compared(run, stopped)
    reading = answers["all"]["metrics"]["largest.convergence"]
    assert (reading["before"]["exact"], reading["before"].get("bound")) == (
        "50/1",
        None,
    )
    assert (reading["after"]["exact"], reading["after"]["bound"]) == (
        "50/1",
        "at_least",
    )
    assert "largest.convergence  50 ms → at least 50 ms" in text


def test_a_failure_that_changes_no_route_has_no_convergence(tmp_path, monkeypatch):
    run = publish(tmp_path, "run", monkeypatch)
    answers, _ = compared(run, run)
    found = {
        str(case["causes"]): case["metrics"].get("convergence")
        for case in answers["each"]["cases"]
    }
    (with_routes,) = [one for key, one in found.items() if "'B'" in key]
    (without,) = [one for key, one in found.items() if "'E'" in key]
    assert with_routes["delta"]["exact"] == "0/1" and without is None


def test_a_bound_of_convergence_says_why_it_is_only_a_bound(tmp_path, monkeypatch):
    outages = [{"failures": "node", "start": 200, "end": 400}]
    missing, late, short = (
        publish(tmp_path, name, monkeypatch, outages=outages, **kept)
        for name, kept in {
            "missing": dict(horizon=600),
            "late": dict(horizon=600, recovery=True),
            # Routes change until 450 ms, 50 ms after the end of the outage.
            "short": dict(horizon=430, recovery=True),
        }.items()
    )
    bound = {"exact": "50/1", "approx": 50.0, "unit": "ms", "bound": "at_least"}
    no_delta = "a lower bound has no difference"
    unsettled = "routes still changed at the end of the run"
    for run, why in ((missing, NEEDS_RECOVERY), (short, unsettled)):
        answers, text = compared(run, run)
        assert answers["each"]["metrics"]["largest.convergence"] == dict(
            before=bound,
            after=bound,
            delta=None,
            reason=no_delta,
            incomplete={"before": why, "after": why},
        )
        line = f"at least 50 ms → at least 50 ms (no delta, {no_delta}; both: {why})"
        assert line in text
    # No run of this failure knows its time, so there is no bound either.
    answers, text = compared(missing, missing)
    assert answers["all"]["metrics"]["largest.convergence"] == dict(
        before=None,
        after=None,
        delta=None,
        reason=NEEDS_RECOVERY,
        incomplete={"before": NEEDS_RECOVERY, "after": NEEDS_RECOVERY},
    )
    assert f"unavailable → unavailable (no delta, {NEEDS_RECOVERY})" in text
    answers, text = compared(late, missing)
    reading = answers["each"]["metrics"]["largest.convergence"]
    assert reading["incomplete"] == {"after": NEEDS_RECOVERY}
    assert (
        f"50 ms → at least 50 ms (no delta, {no_delta}; after: {NEEDS_RECOVERY})"
        in (text)
    )
