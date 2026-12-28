"""A combined reading says what its value leaves out."""

from fractions import Fraction
from pathlib import Path

import pytest

from netlab import (
    ModelJob,
    PartReading,
    Quantity,
    ReadingGap,
    TimeSelection,
    combine_readings,
)
from netlab.jobs import _publish, _run_job

MODEL = Path(__file__).parent / "data/models/timed_loads.yaml"


def ms(amount):
    return Quantity(Fraction(amount), "ms")


STOPPED = ReadingGap("stopped", "budget_exceeded", (ms(0), ms(50)), ms(200))
UNKNOWN = [STOPPED, *map(ReadingGap, ("not_reached", "not_recorded", "not_run"))]
NOTHING = [ReadingGap(kind) for kind in ("no_traffic", "no_change", "no_time")]


def known(*amounts):
    return [PartReading(Fraction(amount)) for amount in amounts]


@pytest.mark.parametrize(
    ("how", "value"),
    [("largest", 3), ("sum", 4), ("count", 2), ("mean", Fraction(4, 3))],
)
def test_all_readings_known(how, value):
    found = combine_readings(how, known(1, 3, 0))
    assert (found.value, found.bound, found.known, found.total) == (
        value,
        "exact",
        3,
        3,
    )
    assert found.complete and found.gaps == () and found.reason is None
    assert found.position == (1 if how == "largest" else None)


@pytest.mark.parametrize("gap", UNKNOWN)
@pytest.mark.parametrize(("how", "value"), [("largest", 3), ("sum", 4), ("count", 2)])
def test_an_unknown_reading_leaves_a_lower_bound(how, value, gap):
    found = combine_readings(how, [*known(1, 3, 0), PartReading(None, gap)])
    assert (found.value, found.bound, found.known, found.total) == (
        value,
        "at_least",
        3,
        4,
    )
    assert not found.complete and found.gaps == ((gap, 1),)


@pytest.mark.parametrize("how", ["largest", "sum", "count"])
@pytest.mark.parametrize("measured", [None, Fraction(0)])
def test_a_bound_of_zero_is_no_value(how, measured):
    found = combine_readings(how, [*known(0), PartReading(measured, STOPPED)])
    assert (found.value, found.bound, found.position) == (None, None, None)
    assert (found.known, found.total) == (1, 2)


@pytest.mark.parametrize(("how", "value"), [("largest", 5), ("sum", 6), ("count", 2)])
def test_what_a_stopped_run_measured_counts_for_the_bound(how, value):
    found = combine_readings(how, [*known(1), PartReading(Fraction(5), STOPPED)])
    assert (found.value, found.bound, found.known, found.total) == (
        value,
        "at_least",
        1,
        2,
    )
    assert found.position == (1 if how == "largest" else None)


def test_a_mean_stands_on_the_complete_readings():
    found = combine_readings("mean", [*known(2, 0), PartReading(Fraction(9), STOPPED)])
    assert (found.value, found.bound, found.known, found.total) == (1, None, 2, 3)
    assert combine_readings("mean", [PartReading(Fraction(9), STOPPED)]).value is None


@pytest.mark.parametrize("gap", NOTHING)
@pytest.mark.parametrize("how", ["largest", "sum", "count", "mean"])
def test_nothing_to_measure_is_neither_zero_nor_unknown(how, gap):
    alone = combine_readings(how, [PartReading(None, gap)])
    assert (alone.value, alone.bound, alone.known, alone.total) == (None, None, 0, 0)
    assert alone.complete and alone.gaps == ((gap, 1),)
    beside = combine_readings(how, [PartReading(None, gap), *known(2)])
    assert (beside.bound, beside.known, beside.total) == ("exact", 1, 1)
    assert beside.position == (1 if how == "largest" else None)


def test_units_stay_with_the_value():
    volume = Quantity(Fraction(1, 3), ("Gb/s", "ms"))
    found = combine_readings("sum", [PartReading(volume), PartReading(volume, STOPPED)])
    assert found.value == Quantity(Fraction(2, 3), ("Gb/s", "ms"))
    assert combine_readings("count", [PartReading(volume)]).value == 1
    with pytest.raises(ValueError, match="different units"):
        combine_readings("sum", [PartReading(volume), PartReading(ms(1))])


def test_the_view_and_the_line_name_each_gap_once():
    found = combine_readings(
        "largest",
        [
            *known(Fraction(1, 4)),
            PartReading(None, STOPPED),
            PartReading(None, STOPPED),
            PartReading(None, ReadingGap("not_run", "Record not found")),
        ],
    )
    assert found.reason == (
        "2 stopped at 50 of 200 ms (budget_exceeded); 1 not run (Record not found)"
    )
    view = found.view()
    assert view["value"] == {"exact": "1/4", "approx": 0.25, "unit": None}
    assert (view["bound"], view["known"], view["total"]) == ("at_least", 1, 4)
    assert view["complete"] is False and view["position"] == 0
    assert [(gap["kind"], gap["count"]) for gap in view["gaps"]] == [
        ("stopped", 2),
        ("not_run", 1),
    ]
    assert view["gaps"][0]["end"]["approx"] == 50
    assert view["gaps"][1]["horizon"] is None
    assert [(gap["state"], gap["message"]) for gap in view["gaps"]] == [
        ("Not reached", "Not reached before the end of the run: budget exceeded."),
        ("Not simulated", "Record not found."),
    ]


def test_wrong_readings_are_refused():
    with pytest.raises(ValueError, match="needs its gap"):
        PartReading(None)
    with pytest.raises(ValueError, match="cannot have a value"):
        PartReading(Fraction(0), ReadingGap("no_traffic"))
    from netlab._screen_data import Reading

    with pytest.raises(ValueError, match="Unknown screen reason"):
        Reading(None, reason="unrecognized").view()
    with pytest.raises(ValueError, match="Unknown kind"):
        ReadingGap("lost")
    with pytest.raises(ValueError, match="Unknown way"):
        combine_readings("median", known(1))
    with pytest.raises(ValueError, match="negative"):
        combine_readings("sum", known(-1))


@pytest.mark.parametrize("budget", [None, 6])
def test_a_run_says_why_it_stopped(tmp_path, monkeypatch, budget):
    from netlab_sim import frontend

    if budget is not None:
        solve = frontend.run
        monkeypatch.setattr(
            frontend,
            "run",
            lambda *args, **options: solve(*args, event_budget=budget, **options),
        )
    job = ModelJob(
        "timed",
        MODEL,
        tmp_path / "timed.run.json",
        workers=1,
        time_outputs=TimeSelection(delivery=True),
    )
    run = _publish(job, _run_job(job))
    (study,) = run["timed"].time_studies
    gaps = [one.gap for one in study.runs]
    assert [gap is None for gap in gaps] == [one.complete for one in study.runs]
    if budget is None:
        assert gaps == [None] * len(gaps)
        return
    one = next(one for one in study.runs if one.gap)
    assert one.gap == ReadingGap("stopped", "budget_exceeded", one.covered, one.horizon)
