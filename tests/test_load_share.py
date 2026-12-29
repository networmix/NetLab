"""The share of a link that a load fills is the one that max_utilization is judged by.

Two circuits carry link m of 41 Gb/s. A cut takes one of them: 20.5 is left,
which holds 20 whole units of 1 Gb/s, so a load of 20 fills it.
"""

import json
from csv import DictReader
from fractions import Fraction
from io import StringIO

import pytest
from netlab_model import build_model

from netlab import ModelJob, StaticSelection, TimeSelection, read_run, run, run_jobs
from netlab._screen_case import record_case_view
from netlab.cli import main
from netlab.views import RunExplorer, ScreenStudy, case_view, facts, table_view

_LOADS = StaticSelection(loads=True)
_CARRIERS = {"d1": 1, "d2": 1}


def _model(**links):
    links = links or {"m": {"capacity": 41, "via": _CARRIERS}}
    return {
        "units": {"resolution": 1, "rate": "Gb/s", "time": "s"},
        "physical": {
            "A": {},
            "B": {},
            "d1": {"ends": ["A", "B"], "length": 10},
            "d2": {"ends": ["A", "B"], "length": 10},
        },
        "network": {
            "nodes": {"a": {"location": "A"}, "b": {"location": "B"}},
            "links": {
                name: {"ends": ["a", "b"], **link} for name, link in links.items()
            },
        },
        "failures": {"cut": {"physical": "d2"}},
        "domains": {
            "net": {"nodes": "**", "forwarding": {"routing": "shortest_paths"}}
        },
        "demands": {"d": {"source": "a", "destination": "b", "rate": 20}},
        "questions": {
            "fit": {
                "type": "placement",
                "demands": "**",
                "failures": "cut",
                "max_utilization": 0.9,
            }
        },
    }


def _publish(folder, model, outputs=_LOADS, **options):
    path = folder / "share.run.json"
    job = ModelJob("share", model, path, workers=1, outputs=outputs, **options)
    result = run_jobs([job])[job.row]
    assert result.status == "completed", result.issues
    return read_run(path)


def _screen(record, question="fit", *, loads=False, **place):
    ref = {
        "record_revision": record.content_sha256,
        "question": question,
        "study_index": 0,
        **place,
    }
    return record_case_view(
        record,
        RunExplorer(record),
        ref=ref,
        snapshot="s",
        title="t",
        variant="v",
        map=True,
        loads=loads,
    )


def _rate(value):
    value = Fraction(value)
    return {
        "exact": f"{value.numerator}/{value.denominator}",
        "approx": float(value),
        "unit": "Gb/s",
    }


def _share(row):
    return row["utilization"]["value"]["exact"]


def test_every_view_gives_the_share_that_broke_the_bound(tmp_path, capsys):
    record = _publish(tmp_path, _model())
    fit = record["fit"]
    # Healthy: 20 of 41 is within 0.9. After the cut: 20 of 20 is not.
    assert fit.verdict == "violated"
    (broken,) = fit.violations
    assert (broken["case"], broken["value"]) == (1, 1)

    assert fit.cases[0].open_capacities["m", "a", None].amount == 41
    assert fit.cases[1].open_capacities["m", "a", None].amount == 20
    live = run(build_model(_model()), workers=1, outputs=_LOADS)["fit"]
    assert [case.open_capacities for case in live.cases] == [
        case.open_capacities for case in fit.cases
    ]

    scope = {"kind": "domain", "address": "net"}
    expected = {
        "direction": ["m", "a", "b"],
        "wire": ["m", "a", "b"],
        "amount": _rate(20),
        "capacity": _rate(20),
        "configured": _rate(41),
        "utilization": {
            "status": "observed",
            "value": {"exact": "1/1", "approx": 1.0, "unit": None},
            "basis": "in_force",
            "scope": scope,
        },
    }
    rows = [
        case_view(fit, 1)["loads"]["value"][0],
        case_view(fit, 1, include_topology=True)["loads"]["value"][0],
        facts(fit, 1, section="load_directions")["items"][0],
    ]
    capsys.readouterr()
    path = str(tmp_path / "share.run.json")
    main(["--json", "inspect", path, "--question", "fit", "--case", "1"])
    answer = json.loads(capsys.readouterr().out)
    rows.append(answer["data"]["case"]["loads"]["value"][0])
    assert rows == [expected] * 4
    assert _share(case_view(fit, 0)["loads"]["value"][0]) == "20/41"

    shown = _screen(record, case_index=1)
    assert shown["loads"]["lines"] == [
        {
            "load": _rate(20),
            "capacity": _rate(20),
            "physical": _rate(20),
            "configured": _rate(41),
            "utilization": {"exact": "1/1", "approx": 1.0, "unit": None},
            "step": 4,
            "direction": ["m", "a", "b"],
        }
    ]
    healthy = _screen(record, case_index=0)["loads"]["lines"][0]
    assert (healthy["utilization"]["exact"], healthy["step"]) == ("20/41", 1)
    assert healthy["capacity"] == healthy["configured"] == _rate(41)


@pytest.mark.parametrize("change", ["limit", "capacity", "omit"])
def test_opening_a_run_checks_the_utilization_witness_against_the_model(
    tmp_path, change
):
    from netlab.artifacts import fingerprint
    from netlab.run_record import _content_digest

    original = _publish(tmp_path, _model())
    assert original["fit"].verdict == "violated"
    path = tmp_path / "share.run.json"
    record = json.loads(path.read_text())
    (question,) = record["questions"]
    document = question["observation"]["document"]
    (answer,) = document["answers"]
    result = answer["result"]
    cases = result["studies"][0]["cases"]
    assert cases[1]["readings"]["case.fullest"]["values"][0]["capacity_units"] == 20
    if change == "limit":
        result["max_utilization"] = 1
    elif change == "capacity":
        cases[1]["readings"]["case.fullest"] = "control"
    else:
        del result["max_utilization"]
        for case in cases:
            case["readings"]["case.fullest"] = {"unavailable": "not_recorded"}
    answer.update(verdict="held", violations=[])
    # Both digests match the changed record. Only the model contradicts it.
    question["expected"]["answer_sha256"] = fingerprint(document)
    record["content_sha256"] = _content_digest(record)
    path.write_text(json.dumps(record))
    message = (
        "/fullest: .*41 units of capacity.*20"
        if change == "capacity"
        else "/max_utilization: max_utilization"
    )
    with pytest.raises(ValueError, match=message):
        read_run(path)


@pytest.mark.parametrize("fullest", [True, False])
@pytest.mark.parametrize("outputs", [_LOADS, StaticSelection()])
def test_opening_a_run_compares_every_kept_load_with_the_capacity(
    tmp_path, outputs, fullest
):
    from netlab.artifacts import fingerprint
    from netlab.run_record import _content_digest

    model = _model()
    del model["questions"]["fit"]["max_utilization"]
    _publish(tmp_path, model, outputs)
    path = tmp_path / "share.run.json"
    record = json.loads(path.read_text())
    (question,) = record["questions"]
    document = question["observation"]["document"]
    case = document["answers"][0]["result"]["studies"][0]["cases"][0]
    # Without a request for them, the loads of the first cases stand apart.
    (scope,) = (
        case["scopes"]
        if outputs is _LOADS
        else case["readings"]["case.selected_loads"]["values"][0]
    )
    if outputs is _LOADS:
        assert scope["loads"]["m"]["b"] == 0
    else:
        assert "b" not in scope["loads"]["m"]
    for load, message in ((41, None if not fullest else "fullest"), (42, "load of 42")):
        scope["loads"]["m"]["b"] = load
        if outputs is not _LOADS:
            scope["nonzero_directions"] = sum(
                len(directions) for directions in scope["loads"].values()
            )
        if not fullest:
            case["readings"]["case.fullest"] = {"unavailable": "not_recorded"}
            for other in document["answers"][0]["result"]["studies"][0]["cases"][1:]:
                if other["readings"]["case.fullest"] == "control":
                    other["readings"]["case.fullest"] = {"unavailable": "not_recorded"}
        question["expected"]["answer_sha256"] = fingerprint(document)
        record["content_sha256"] = _content_digest(record)
        path.write_text(json.dumps(record))
        if message is None:
            assert read_run(path)["fit"].cases[0].loads
            continue
        with pytest.raises(ValueError, match=message):
            read_run(path)


def test_a_record_without_loads_recomputes_the_same_share(tmp_path):
    record = _publish(tmp_path, _model(), StaticSelection())
    line = _screen(record, case_index=1, loads=True)["loads"]["lines"][0]
    assert (line["capacity"], line["step"]) == (_rate(20), 4)


def test_the_share_follows_the_direction_and_the_fullest_link(tmp_path):
    """Capacities 41 and 21 leave 20 and 10. A pair on d1 loses no circuit."""
    model = _model(
        m={"capacity": {"a": 41, "b": 21}, "via": _CARRIERS},
        pair={"count": 2, "capacity": 10, "via": "d1", "metric": 5},
    )
    model["demands"]["back"] = {"source": "b", "destination": "a", "rate": 5}
    fit = _publish(tmp_path, model)["fit"]
    rows = {tuple(row["direction"]): row for row in case_view(fit, 1)["loads"]["value"]}
    assert _share(rows["m", "a", "b"]) == "1/1"
    assert _share(rows["m", "b", "a"]) == "1/2"
    assert rows["pair[1]", "a", "b"]["capacity"] == _rate(10)
    record = read_run(tmp_path / "share.run.json")
    # The line holds all three links; m out of a is the fullest, 20 of 20.
    (line,) = _screen(record, case_index=1)["loads"]["lines"]
    assert line["direction"] == ["m", "a", "b"] and line["step"] == 4


def test_a_link_without_capacity_left_has_no_share(tmp_path):
    model = _model(
        gone={"capacity": 50, "via": "d2"},
        left={"capacity": 40, "via": "d1", "metric": 5},
    )
    model["physical"]["C"] = {}
    model["physical"]["d3"] = {"ends": ["B", "C"], "length": 10}
    model["network"]["nodes"]["c"] = {"location": "C"}
    model["network"]["links"]["far"] = {
        "ends": ["b", "c"],
        "capacity": 8,
        "via": "d3",
    }
    model["failures"]["cut"] = {"physical": ["d2", "d3"], "any": 2}
    record = _publish(tmp_path, model)
    rows = {
        row["direction"][0]: row
        for row in case_view(record["fit"], 1)["loads"]["value"]
        if row["direction"][1] < row["direction"][2]
    }
    for name, configured in (("gone", 50), ("far", 8)):
        assert rows[name]["capacity"] == _rate(0)
        assert rows[name]["configured"] == _rate(configured)
        assert rows[name]["utilization"]["status"] == "unavailable"
        assert rows[name]["utilization"]["reason"] == "zero_capacity"
    assert _share(rows["left"]) == "1/2"
    shown = _screen(record, case_index=1)
    states = [line["state"] for line in shown["map"]["lines"]]
    assert sorted(states) == ["down", "reduced"]
    for state, load in zip(states, shown["loads"]["lines"], strict=True):
        if state == "down":
            assert load["utilization"] is None and load["step"] is None
            assert load["reason"] == "zero_capacity"
        else:
            assert load["utilization"]["exact"] == "1/2"


def test_a_link_of_two_domains_shows_its_whole_load(tmp_path):
    """The bound reads the whole placement: meshes of 12 and 8 fill 20 of 41."""
    model = _model()
    model["domains"]["net"]["forwarding"] = {
        "routing": "centralized_te",
        "admission": "controlled",
    }
    model["demands"] = {
        name: {"source": "a", "destination": "b", "rate": rate}
        for name, rate in (("gold", 12), ("bronze", 8))
    }
    model["domains"]["net"]["meshes"] = {
        name: {"demands": name, "count": 1, "routing": "centralized_te"}
        for name in ("gold", "bronze")
    }
    record = _publish(tmp_path, model)
    fit = record["fit"]
    assert len(fit.cases[1].loads) == 2
    assert [row["value"] for row in fit.violations] == [1]
    (line,) = _screen(record, case_index=1)["loads"]["lines"]
    assert (line["load"], line["utilization"]["exact"]) == (_rate(20), "1/1")

    rows = table_view(
        ScreenStudy.from_runs([record]),
        table="link_loads",
        selection={"question": "fit"},
        load=lambda _: record,
        filters=[
            {"key": "case", "op": "eq", "value": 1},
            {"key": "from", "op": "eq", "value": "a"},
        ],
    )["rows"]
    (direction,) = rows
    assert (direction["load"], direction["capacity"]) == (_rate(20), _rate(20))


def test_tables_keep_the_case_and_direction_of_peak_utilization(tmp_path):
    record = _publish(tmp_path, _model())
    request = dict(
        selection={"question": "fit"},
        load=lambda _: record,
        table="link_loads",
        include_axes=True,
    )
    study = ScreenStudy.from_runs([record])
    grouped = table_view(study, **request, group_by=["link"])
    (line,) = grouped["rows"]
    assert line["capacity"]["exact"] == "41/1"
    assert line["load"]["exact"] == "20/1"
    assert line["utilization"]["exact"] == "1/1"
    assert line["utilization"]["evidence"] == "Case 1 · m · a → b · 20 of 20 Gb/s"

    model = _model(m={"capacity": 41, "via": "d2"})
    closed_folder = tmp_path / "closed"
    closed_folder.mkdir()
    closed = _publish(closed_folder, model)
    closed_study = ScreenStudy.from_runs([closed])
    closed_request = {
        **request,
        "load": lambda _: closed,
        "filters": [{"key": "case", "op": "eq", "value": 1}],
        "group_by": ["link"],
    }
    closed_table = table_view(closed_study, **closed_request)
    (line,) = closed_table["rows"]
    assert line["capacity"]["exact"] == "0/1"
    assert line["utilization"]["reason"] == "closed-link"
    exported = table_view(closed_study, **closed_request, format="csv")
    (row,) = DictReader(StringIO(exported))
    assert row["utilization"] == ""
    assert row["utilization complete"] == "false"
    assert row["utilization statistic"] == "maximum"
    assert (
        row["utilization reason"] == "Utilization is undefined at zero open capacity."
    )


def test_a_run_in_time_shows_the_same_share(tmp_path):
    pytest.importorskip("netlab_sim")
    model = _model()
    for node in model["network"]["nodes"].values():
        node.update(detection_time=0, fib_update_time=0)
    model["domains"]["net"].update(spf_delay=0)
    model["domains"]["net"]["forwarding"]["admission"] = "none"
    model["questions"]["timed"] = {
        "type": "loss_over_time",
        "demands": "d",
        "horizon": 4,
        "outages": [{"failures": "cut", "start": 1, "end": 3}],
    }
    record = _publish(
        tmp_path, model, time_outputs=TimeSelection(delivery=True, loads=True)
    )
    static = [_screen(record, case_index=i)["loads"]["lines"][0] for i in (0, 1)]
    shown = _screen(record, "timed", run_index=0)
    count = len(shown["timeline"]["intervals"])
    lines = {}
    for interval in range(count):
        view = _screen(record, "timed", run_index=0, interval=interval)
        start = Fraction(view["timeline"]["intervals"][interval]["start"]["exact"])
        lines[start] = view["loads"]["lines"][0]
    assert lines[Fraction(0)] == static[0]
    assert lines[Fraction(1)] == static[1]
    assert lines[Fraction(3)] == static[0]


def _timed(model, outages, **question):
    for node in model["network"]["nodes"].values():
        node.update(detection_time=0, fib_update_time=0)
    model["domains"]["net"].update(spf_delay=0)
    model["domains"]["net"]["forwarding"]["admission"] = "none"
    model["questions"]["timed"] = {
        "type": "loss_over_time",
        "demands": "d",
        "horizon": 6,
        "outages": outages,
        **question,
    }
    return model


def _moments(record):
    count = len(_screen(record, "timed", run_index=0)["timeline"]["intervals"])
    found = {}
    for interval in range(count):
        view = _screen(record, "timed", run_index=0, interval=interval)
        start = Fraction(view["timeline"]["intervals"][interval]["start"]["exact"])
        found[start] = view["loads"]["lines"][0]
    return found


def test_a_hard_drain_closes_a_link_in_time_as_in_a_placement(tmp_path):
    """The drain holds on [0, 3) and the cut on [1, 4): 17 fits in 20 from 3 s."""
    pytest.importorskip("netlab_sim")
    drained = {"maintenance": {"work": {"any": 1}}}
    model = _timed(_model(), [{"failures": "cut", "start": 1, "end": 4}], **drained)
    model["demands"]["d"]["rate"] = 17
    model["domains"]["net"]["drain"] = {"hard": "exclude", "soft": "last_resort"}
    model["maintenance"] = {
        "work": {"select": {"links": "m"}, "phases": [{"drain": "hard"}], "duration": 3}
    }
    model["questions"]["fit"].update(drained)
    record = _publish(
        tmp_path, model, time_outputs=TimeSelection(delivery=True, loads=True)
    )
    fit = record["fit"]
    (index, case), *_ = (
        (i, case)
        for i, case in enumerate(fit.cases)
        if case.circuits and case.drained["hard"]["links"]
    )
    study = next(
        i for i, item in enumerate(fit.static_studies) if case in item.judged_cases
    )
    static = _screen(record, study_index=study, case_index=index - study * 2)
    (closed,) = static["loads"]["lines"]
    assert closed["utilization"] is closed["step"] is None
    assert (closed["capacity"], closed["physical"]) == (_rate(0), _rate(20))
    lines = _moments(record)
    assert lines[Fraction(1)] == closed
    assert lines[Fraction(0)]["utilization"] is None
    assert lines[Fraction(0)]["physical"] == _rate(41)
    assert lines[Fraction(3)]["utilization"]["exact"] == "17/20"
    assert lines[Fraction(4)]["utilization"]["exact"] == "17/41"


def test_a_drop_closes_a_direction_in_time_as_in_a_placement(tmp_path):
    pytest.importorskip("netlab_sim")
    model = _model()
    model["failures"]["cut"] = {"links": "m", "effect": "drop"}
    model = _timed(model, [{"failures": "cut", "start": 1, "end": 4}])
    record = _publish(
        tmp_path, model, time_outputs=TimeSelection(delivery=True, loads=True)
    )
    (static,) = _screen(record, case_index=1)["loads"]["lines"]
    assert (static["capacity"], static["physical"]) == (_rate(0), _rate(41))
    lines = _moments(record)
    assert lines[Fraction(1)] == static
    assert lines[Fraction(4)]["utilization"]["exact"] == "20/41"


def test_a_share_just_below_one_is_not_full(tmp_path):
    """Half of 2**55 is 2**54, one unit more than the load."""
    model = _model(m={"capacity": 2**55, "via": _CARRIERS})
    model["demands"]["d"]["rate"] = 2**54 - 1
    record = _publish(tmp_path, model)
    (line,) = _screen(record, case_index=1)["loads"]["lines"]
    assert line["utilization"] == {
        "exact": f"{2**54 - 1}/{2**54}",
        "approx": 1.0,
        "unit": None,
    }
    assert line["step"] == 3
