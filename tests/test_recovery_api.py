"""A border between reconvergence periods and ownership of replayed cases."""

from fractions import Fraction
from pathlib import Path
from typing import get_args, get_type_hints

import pytest
import yaml

import netlab

MODEL = Path(__file__).parent / "data/models/timed_loads.yaml"


def timed_document(second):
    doc = yaml.safe_load(MODEL.read_text())
    doc["failures"]["other"] = {"links": "C-D"}
    doc["questions"]["timed"] = {
        "type": "loss_over_time",
        "demands": "d",
        "horizon": 500,
        "outages": [
            {"failures": "cut", "start": 100, "end": 300},
            {"failures": "other", "start": second, "end": 400},
        ],
    }
    return doc


def ms(amount):
    return netlab.Quantity(Fraction(amount), "ms")


def volume(amount):
    return netlab.Quantity(Fraction(amount), ("Gb/s", "ms"))


def run_recovery(doc, tmp_path):
    job = netlab.ModelJob(
        "recovery",
        doc,
        tmp_path / "recovery.run.json",
        names=("timed",),
        workers=1,
        time_outputs=netlab.TimeSelection(delivery=True, loads=True, recovery=True),
    )
    netlab.run_jobs((job,))
    (study,) = netlab.read_run(job.output)["timed"].time_studies
    return next(row for row in study.runs if row.events)


def test_second_failure_at_first_fib_install(tmp_path):
    row = run_recovery(timed_document(150), tmp_path)
    recovery = row.recovery
    assert recovery is not None
    assert [hop.link for hop in recovery.table("A", ms(149))["D"].next_hops] == [
        "A-B",
        "A-C",
    ]
    assert "D" not in recovery.table("A", ms(150))
    changes = [change for change in recovery.changes if change.instant == ms(150)]
    assert changes and all(change.event == 0 for change in changes)
    with pytest.raises(ValueError, match="within|must lie"):
        recovery.table("A", ms(500))

    periods = row.convergence_periods
    assert periods is not None
    _, first, second, *_ = periods
    assert (first.start, first.settled, first.end, first.events) == (
        ms(100),
        ms(150),
        ms(150),
        (0,),
    )
    assert (first.lost_before, first.lost_after, first.excused) == (
        volume(250),
        volume(0),
        volume(0),
    )
    assert (second.start, second.settled, second.end, second.events) == (
        ms(150),
        ms(150),
        ms(300),
        (1,),
    )
    assert (second.lost_before, second.lost_after) == (volume(0), volume(1500))
    repair = periods[3]
    assert (repair.lost_before, repair.lost_after) == (volume(500), volume(0))
    assert row.lost == volume(2250)
    assert first.peak is not None
    assert first.peak.utilization == Fraction(5, 11)
    assert (
        sum(p.lost_before.amount + p.lost_after.amount for p in periods)
        == row.lost.amount
    )


def test_an_instant_is_a_number_in_the_time_unit_or_a_quantity(tmp_path):
    row = run_recovery(timed_document(150), tmp_path)
    recovery = row.recovery
    (leaf,) = row.leaves
    before, after = recovery.table("A", ms(149)), recovery.table("A", ms(150))
    assert before != after
    for at in (149, 149.0, Fraction(149)):
        assert recovery.table("A", at) == before
        assert recovery.walk(leaf, at) == recovery.walk(leaf, ms(149))
    assert recovery.table("A", 150) == after
    assert recovery.walk(leaf, 150) == recovery.walk(leaf, ms(150))
    assert recovery.walk(leaf, 150) != recovery.walk(leaf, 149)
    for read in (type(recovery).table, type(recovery).walk):
        assert int in get_args(get_type_hints(read)["at"])
    seconds = netlab.Quantity(Fraction(0), "s")
    for read in (
        lambda at: recovery.table("A", at),
        lambda at: recovery.walk(leaf, at),
    ):
        for at in (-1, 500, ms(500), seconds):
            with pytest.raises(ValueError, match="at must lie in"):
                read(at)
        for at in (float("nan"), float("inf"), "1", True):
            with pytest.raises(ValueError, match="at: expected a finite number"):
                read(at)


def test_separate_same_instant_events_are_both_in_the_period(tmp_path):
    row = run_recovery(timed_document(100), tmp_path)
    _, first, *_ = row.convergence_periods
    assert (first.start, first.events) == (ms(100), (0, 1))
    assert first.lost_before == volume(500)


def test_loads_replayed_only_for_a_case_belonging_to_the_run(tmp_path):
    first = yaml.safe_load(MODEL.read_text())
    second = yaml.safe_load(MODEL.read_text())
    for doc in (first, second):
        doc["questions"]["static"]["failures"] = ["cut"]
    second["demands"]["d"]["rate"] = 5
    jobs = tuple(
        netlab.ModelJob(
            name,
            doc,
            tmp_path / f"{name}.run.json",
            names=("static",),
            workers=1,
            outputs=netlab.StaticSelection(loads=False),
        )
        for name, doc in (("first", first), ("second", second))
    )
    netlab.run_jobs(jobs)
    a, b = (netlab.read_run(job.output) for job in jobs)
    reference, own = a["static"].cases
    _, foreign = b["static"].cases
    assert a.loads_of(reference) == reference.loads
    assert not own.has_loads
    with pytest.raises(ValueError, match="another run"):
        a.loads_of(foreign)
    (directions,) = a.loads_of(own).values()
    assert directions["A-B", "A", None] == netlab.Quantity(Fraction(0), "Gb/s")
    assert directions["A-C", "A", None] == netlab.Quantity(Fraction(10), "Gb/s")
