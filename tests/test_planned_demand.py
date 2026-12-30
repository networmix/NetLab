"""What a question offers: demand that is drawn, changes with time, or is replayed."""

from fractions import Fraction
from math import ceil

import netlab_model as nm
import pytest
import yaml

import netlab
from netlab import ModelJob, diff, read_run, run_jobs
from netlab.views import summary_text, summary_view
from tests.test_healthy_state import RELEASE
from tests.test_jobs import DIAMOND, _snap

FLAT = {"mean": 1, "distribution": "lognormal", "sigma": 0.3}
DAY_AND_NIGHT = {"values": [1, 0.5], "every": 5}
"""100 Gb/s for the first five seconds of each ten, and 50 for the others."""


def _document(scale, **questions):
    """One link of 100 and a demand of 100 at scale 1."""
    node = {"detection_time": 0, "fib_update_time": 0}
    return {
        "units": {"time": "s", "rate": "Gb/s", "resolution": 1},
        "network": {
            "nodes": {"A": dict(node), "B": dict(node)},
            "links": {"ab": {"ends": ["A", "B"], "capacity": 100}},
        },
        "domains": {
            "net": {
                "nodes": "**",
                "spf_delay": 0,
                "forwarding": {"routing": "shortest_paths", "admission": "none"},
            }
        },
        "demands": {
            "d": {"source": "A", "destination": "B", "rate": 100, "scale": scale}
        },
        "questions": {
            name: {"demands": "d", **question} for name, question in questions.items()
        },
    }


def _record(directory, document, results=()):
    directory.mkdir()
    path = directory / "row.run.json"
    job = ModelJob("row", document, path, workers=1, results=results)
    assert run_jobs([job])["row"].status == "completed"
    return read_run(path)


def _difference(tmp_path, before, after, results=((), ())):
    """The metrics of the only question of two documents, compared by ``diff``."""
    for name, document, given in zip("ab", (before, after), results, strict=True):
        _record(tmp_path / name, document, given)
    found = diff(tmp_path / "a", tmp_path / "b")
    (answer,) = (
        x for group in found["groups"] for y in group["pairs"] for x in y["answers"]
    )
    return answer["metrics"]


@pytest.mark.parametrize(("hour", "scale", "needed"), [(1, 1, 110), (6, 2, 105)])
def test_a_bottleneck_counts_the_demand_of_its_hour(hour, scale, needed):
    # The next step of 0.1 asks 100 x 1.1 by day and 50 x 2.1 by night of a link of 100.
    most = {"type": "max_scale", "resolution": 0.1, "at": hour}
    run = netlab.run(nm.build_model(_document(DAY_AND_NIGHT, most=most)))
    text = summary_text(summary_view(run))
    assert f"scale {scale} · bottleneck proof: A, out" in text
    assert f"100 Gb/s of capacity, {needed} needed at" in text


@pytest.mark.parametrize(("hour", "same"), [(3, True), (6, False)])
def test_draws_at_another_hour_offer_other_demand(tmp_path, hour, same):
    scale = {**FLAT, "mean": DAY_AND_NIGHT}
    before, after = (
        _document(scale, q={"type": "placement", "iterations": 3, "seed": 1, "at": at})
        for at in (2, hour)
    )
    metrics = _difference(tmp_path, before, after)
    delivered = metrics["mean.delivered"]
    if same:
        assert Fraction(delivered["delta"]["exact"]) == 0
    else:
        assert delivered["delta"] is None
        assert delivered["reason"] == "different demand in 3 of 3 draws"


REDRAWN = {**FLAT, "redraw": {"every": 4, "correlation": 0.5}}


@pytest.mark.parametrize(
    ("before", "after", "reason"),
    [
        (FLAT, FLAT, None),
        (REDRAWN, REDRAWN, None),
        (FLAT, {**FLAT, "sigma": 0.6}, "different demand in 3 of 3 draws"),
        # The start of these runs is the same. A later step or draw is not.
        (
            {**FLAT, "mean": DAY_AND_NIGHT},
            {**FLAT, "mean": {"values": [1, 0.8], "every": 5}},
            "different demand in 3 of 3 draws",
        ),
        (
            REDRAWN,
            {**FLAT, "redraw": {"every": 4, "correlation": 0.9}},
            "different demand in 3 of 3 draws",
        ),
        (FLAT, 1, "drawn demand on one side only"),
    ],
    ids=["same", "same-redrawn", "sigma", "later-mean", "later-draw", "constant"],
)
def test_time_runs_are_subtracted_only_for_one_demand(tmp_path, before, after, reason):
    timed = {"type": "loss_over_time", "horizon": 10, "iterations": 3, "seed": 1}
    documents = [_document(scale, q=dict(timed)) for scale in (before, after)]
    if after == 1:  # Nothing is drawn, so the question takes no draws.
        del documents[1]["questions"]["q"]["iterations"]
        del documents[1]["questions"]["q"]["seed"]
    metrics = _difference(tmp_path, *documents)
    loss = metrics["mean.loss"]
    assert loss["reason"] == reason
    assert (loss["delta"] is None) == (reason is not None)


def _release(sigma):
    """A release that is undone, under a demand of 8 at scale 1."""
    document = yaml.safe_load(RELEASE)
    document["demands"]["d"]["scale"] = {**FLAT, "sigma": sigma}
    document["questions"]["timed"] |= {"iterations": 4, "seed": 1}
    return document


def test_a_campaign_meets_the_demand_of_each_draw(tmp_path):
    run = _record(tmp_path / "row", _release(0.3))
    losses = set()
    for row in run["timed"].time_studies[0].runs:
        offered = ceil(8 * Fraction(row._row["demand_factors"]["d"]))
        # R1 fails from 4 to 7 and leaves a path of 10. Then both are down for 3 s.
        assert row.lost.amount == 3 * max(0, offered - 10) + 3 * offered
        assert [course.campaign for course in row.campaigns] == ["release"]
        losses.add(row.lost.amount)
    assert len(losses) > 1


def test_campaigns_under_other_demand_have_no_difference(tmp_path):
    metrics = _difference(tmp_path, _release(0.3), _release(0.6))
    assert any(name.startswith("campaign release.") for name in metrics)
    for reading in metrics.values():
        assert reading["delta"] is None
        assert reading["reason"] == "different demand in 4 of 4 draws"


def test_peak_work_is_a_unitless_count_in_a_diff(tmp_path):
    metrics = _difference(tmp_path, _release(0.3), _release(0.3))
    count = metrics["plan install.max_concurrent"]
    assert count["reason"] is None
    assert count["delta"] == {"exact": "0/1", "approx": 0, "unit": None}
    assert count["before"]["unit"] is count["after"]["unit"] is None


def _replay(hour):
    """Tables that send a demand of 10 over B, tried with a cut of each link."""
    document = yaml.safe_load(DIAMOND.read_text(encoding="utf-8"))
    question = {"type": "placement", "demands": "d", "forwarding": {"table": "snap"}}
    question |= {"failures": ["cut"], "iterations": 3, "seed": 1}
    if hour is not None:
        document["units"]["time"] = "s"
        document["demands"]["d"]["scale"] = DAY_AND_NIGHT
        question["at"] = hour
    document["failures"] = {"cut": {"links": "**", "any": 1}}
    document["questions"] = {"plan": question}
    return document, (_snap(nm.build_model(document)),)


@pytest.mark.parametrize(
    ("hours", "worst"), [((None, None), (10, 10)), ((1, 6), (10, 5))]
)
def test_replays_of_a_table_under_failures_are_compared(tmp_path, hours, worst):
    documents, results = zip(*(_replay(hour) for hour in hours), strict=True)
    metrics = _difference(tmp_path, *documents, results=results)
    # A cut of the way over B loses all that is offered at that hour.
    lost = metrics["worst.lost"]
    assert [Fraction(lost[side]["exact"]) for side in ("before", "after")] == [*worst]
    assert Fraction(lost["delta"]["exact"]) == worst[1] - worst[0]
