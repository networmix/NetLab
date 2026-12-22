"""Where a time run lost traffic, in Python and from `netlab run --loads`."""

from dataclasses import replace

import pytest

from netlab import TimeSelection
from netlab.cli import _loss_places
from netlab.results import TimeRun
from tests.test_loss_line import answered, frontend


def last_run(name, changes):
    result = answered(name, changes, time_outputs=TimeSelection(loads=True))
    return result["timed"].time_studies[-1].runs[-1]


# Six priorities from A to B lose their rate for the 2 s outage.
PRIORITIES = {
    "demands": {
        f"d{rate}": {"source": "A", "destination": "B", "rate": rate, "priority": rate}
        for rate in (1, 2, 3, 4, 5, 6, 7)
    },
    "network/links/wire/capacity": 28,
    "questions/static": None,
    "questions/timed/demands": "**",
}
# B returns traffic for D to A at 50 ms. Until 200 ms A sends half of it back.
LOOP = {
    "units/resolution": 0.5,
    "demands/d": {"source": "B", "destination": "D", "rate": 9},
    "rules": [
        {"nodes": "**", "set": {"detection_time": 0, "local_repair": False}},
        {"nodes": "A", "set": {"fib_update_time": 200}},
        {"nodes": ["B", "C", "D"], "set": {"fib_update_time": 50}},
    ],
    "questions/timed/horizon": 300,
}


@pytest.mark.parametrize(
    ("name", "changes", "expected"),
    [
        (
            "timed_outage",
            PRIORITIES,
            [f"at A: {2 * n} Gb/s·s, no_route, priority {n}" for n in (7, 6, 5, 4, 3)]
            + ["2 more not shown: 6 Gb/s·s"],
        ),
        # 4.5 Gb/s loops for 150 ms, after 9 Gb/s met the failed link for 50 ms.
        (
            "timed_loads",
            LOOP,
            [
                "in A-B from A to B: 675 Gb/s·ms, loop, priority 0",
                "out B-D from B to D: 450 Gb/s·ms, down, priority 0",
            ],
        ),
        ("gated_upgrade", {}, []),
    ],
)
def test_places_are_ordered_by_volume(name, changes, expected):
    assert list(_loss_places(last_run(name, changes))) == expected


def test_unknown_places_are_not_zero():
    timed = last_run("timed_loads", {})
    (row,) = timed.loads.loss
    assert (row.side, row.place, row.volume) == ("out", ("B-D", "B", "D"), 250)
    (loads,) = timed._row["loads"]
    short = loads | {"loss": [loads["loss"][0] | {"intervals": [[0, 48, 5]]}]}
    # Answers of version 3 have no loss key.
    older = {key: value for key, value in loads.items() if key != "loss"}
    for changed, text in (
        (older, "places unknown: the answer does not give them"),
        (short, "places unknown: they add up to 240 Gb/s·ms"),
    ):
        run = TimeRun(timed._row | {"loads": [changed]}, timed._loads)
        assert list(_loss_places(run)) == [text]
        assert (run.loads.loss is None) == (changed is older)
    assert replace(timed, _loads=TimeRun(timed._row)._loads).loads.loss is None


def test_exceeded_size_limit_is_named(monkeypatch):
    monkeypatch.setattr(frontend, "_LOAD_SIZE_LIMIT", 460)
    timed = last_run("timed_loads", {})
    assert timed.loads.loss is None
    assert list(_loss_places(timed)) == [
        "places unknown: load series exceeded 460 bytes and were not recorded"
    ]
