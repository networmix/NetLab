"""Where a time run lost traffic, in Python and from `netlab run --loads`."""

from dataclasses import replace

import pytest
import yaml

from netlab import TimeSelection, read_plan, read_run
from netlab._view_summary import loss_places
from netlab.cli import main
from netlab.results import TimeRun
from netlab.views import _loads_view, _loss_periods, _loss_view
from tests.test_loss_line import MODELS, answered, frontend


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
            [f"at A: {2 * n} Gb, no_route, priority {n}" for n in (7, 6, 5, 4, 3)]
            + ["2 more not shown: 6 Gb"],
        ),
        # 4.5 Gb/s loops for 150 ms, after 9 Gb/s met the failed link for 50 ms.
        (
            "timed_loads",
            LOOP,
            [
                "in A-B from A to B: 675 Mb, loop, priority 0",
                "out B-D from B to D: 450 Mb, down, priority 0",
            ],
        ),
        ("gated_upgrade", {}, []),
    ],
)
def test_places_are_ordered_by_volume(name, changes, expected):
    assert list(loss_places(last_run(name, changes))) == expected


def test_the_view_lists_the_rest_on_request():
    timed = last_run("timed_outage", PRIORITIES)
    first, every = _loss_view(timed), _loss_view(timed, every=True)
    assert first["rest"] == {"count": 2, "volume": "6 Gb"}
    assert [row["priority"] for row in every["value"]] == [7, 6, 5, 4, 3, 2, 1]
    assert first == every | {"value": every["value"][:5]}


def test_losses_of_one_direction_add_up_in_each_period():
    timed = last_run("timed_loads", {})
    (loads,) = timed._row["loads"]
    out = loads["loss"][0]["out"]
    rows = [
        {"out": out, "cause": "down", "priority": 0, "intervals": [[0, 40, 2]]},
        {"out": out, "cause": "down", "priority": 1, "intervals": [[60, 70, 1]]},
        {"in": out, "cause": "loop", "priority": 0, "intervals": [[30, 50, "1/3"]]},
    ]
    run = TimeRun(
        timed._row | {"loads": [loads | {"loss": rows}]},
        timed._owner_model,
        timed._loads,
    )
    periods = _loss_periods(run, ("B-D", "B", "D"))
    assert periods is not None
    found = [
        ([edge["approx"] for edge in row["interval"]], row["value"]["exact"])
        for row in periods
    ]
    assert found == [
        ([0, 30], "2/1"),
        ([30, 40], "7/3"),
        ([40, 50], "1/3"),
        ([60, 70], "1/1"),
    ]
    assert periods[1]["causes"] == ["out down", "in loop"]
    assert _loss_periods(run, ("B-D", "D", "B")) == []


def test_unknown_places_are_not_zero():
    timed = last_run("timed_loads", {})
    (row,) = timed.loads.loss
    assert (row.side, row.place, row.volume) == ("out", ("B-D", "B", "D"), 250)
    (loads,) = timed._row["loads"]
    short = loads | {"loss": [loads["loss"][0] | {"intervals": [[0, 48, 5]]}]}
    unrecorded = loads | {"loss": None}
    for changed, text in (
        (unrecorded, "places unknown: the answer does not give them"),
        (short, "places unknown: they add up to 240 Mb"),
    ):
        run = TimeRun(
            timed._row | {"loads": [changed]}, timed._owner_model, timed._loads
        )
        assert list(loss_places(run)) == [text]
        assert (run.loads.loss is None) == (changed is not short)
        status = "observed" if changed is short else "unknown"
        view = _loads_view(run, ("B-D", "B", "D"), False)
        assert view["loss"] == _loss_view(run) and view["loss"]["status"] == status
        # The traffic of the direction was recorded either way.
        assert view["series"]["status"] == "observed" and view["series"]["value"]
        assert (view["series"]["loss"] is None) == (changed is not short)
        assert run.lost == timed.lost
    assert (
        replace(timed, _loads=TimeRun(timed._row, timed._owner_model)._loads).loads.loss
        is None
    )


def test_a_measured_zero_is_not_unknown():
    result = answered("timed_loads", {}, time_outputs=TimeSelection(loads=True))
    healthy = result["timed"].time_studies[-1].runs[0]
    assert healthy._row["loads"][0]["loss"] == []
    assert healthy.lost is not None and healthy.lost.amount == 0
    assert healthy.loads.loss == ()
    view = _loads_view(healthy, ("B-D", "B", "D"), False)
    assert view["loss"]["status"] == "observed" and view["loss"]["value"] == []
    assert view["loss"]["complete"] and view["series"]["loss"] == []


def test_exceeded_size_limit_is_named(monkeypatch):
    monkeypatch.setattr(frontend, "_LOAD_SIZE_LIMIT", 460)
    timed = last_run("timed_loads", {})
    assert timed.loads.loss is None
    assert list(loss_places(timed)) == [
        "places unknown: load series exceeded 460 bytes and were not recorded"
    ]


@pytest.mark.parametrize(
    "stated",
    [None, {"tables_at": [50], "recovery": True, "fullest": True}, {"recovery": False}],
)
@pytest.mark.parametrize("recipe", [False, True])
def test_the_command_records_loads_for_a_study_with_metrics(
    tmp_path, capsys, stated, recipe
):
    # Half of the 10 or 4 Gb/s meets the failed link for 50 ms. The author's own
    # readings stay.
    model = yaml.safe_load((MODELS / "timed_loads.yaml").read_text())
    model["vars"] = {"rate": 10}
    model["demands"]["d"]["rate"] = "$rate"
    model["study"] = {
        "vars": {"rate": [10, 4]},
        "metrics": ["time_metrics"],
        "loss_over_time": "timed",
        "baseline": {"rate": 10},
        **({"time_outputs": stated} if stated else {}),
    }
    if recipe:
        model["recipe"] = [
            {"add": {key: model.pop(key) for key in ("demands", "questions")}}
        ]
        model["study"]["shared_through"] = "start"
    path = tmp_path / "rates.yaml"
    path.write_text(yaml.safe_dump(model))
    main(["run", str(path), "--loads", "--output-dir", str(tmp_path / "out")])
    text = capsys.readouterr().out
    assert "out B-D from B to D: 250 Mb, down, priority 0" in text
    assert "out B-D from B to D: 100 Mb, down, priority 0" in text
    expected = TimeSelection(delivery=True, loads=True, **(stated or {}))
    plan = read_plan(tmp_path / "out" / "rates.plan.json")
    assert plan.report["time_outputs"] == expected
    for row in plan.rows:
        assert row.time_outputs == read_run(tmp_path / "out" / row.output).time_outputs
        assert row.time_outputs == expected
