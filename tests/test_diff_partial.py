"""A comparison says what runs that stopped early leave unknown."""

from pathlib import Path

import pytest
import yaml

import netlab
from netlab import ModelJob, TimeSelection
from netlab._diff_text import diff_text
from netlab.jobs import _publish, _run_job

pytest.importorskip("netlab_sim")
MODEL = Path(__file__).parent / "data/models/timed_loads.yaml"
EVERY = {"links": "**", "any": "all"}


def publish(folder, name, monkeypatch, *, budget=None, horizon=100, rate=10):
    """Run one failure that is over at once and one that takes longer."""
    from netlab_sim import frontend

    document = yaml.safe_load(MODEL.read_text())
    document["failures"] = {"all": EVERY, "node": {"nodes": "B"}}
    document["demands"]["d"]["rate"] = rate
    document["questions"]["timed"].update(failures=["all", "node"], horizon=horizon)
    source = folder / f"{name}.yaml"
    source.write_text(yaml.safe_dump(document))
    job = ModelJob(
        name,
        source,
        folder / f"{name}.run.json",
        workers=1,
        time_outputs=TimeSelection(delivery=True),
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
