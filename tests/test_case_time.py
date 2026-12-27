"""Checked focus uses the saved model, outage schedule and delivery evidence."""

import json
import pickle
from copy import copy, deepcopy
from dataclasses import asdict, replace
from fractions import Fraction
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from netlab import ModelJob, TimeSelection, read_run, run_jobs
from netlab._screen_case import _period_text, record_case_view
from netlab._screen_time import _forecasts, _profile, _row
from netlab.artifacts import fingerprint
from netlab.run_record import _content_digest
from netlab.views import RunExplorer, outcome_view, timeline_view


def _model(unit="s", rate=2):
    # One wire supplies the full demand whenever it is up.
    source = Path(__file__).parent / "data/models/timed_outage.yaml"
    model = yaml.safe_load(source.read_text())
    model["units"]["time"] = unit
    model["demands"]["gold"]["rate"] = rate
    model["questions"]["static"]["failures"] = "cut"
    return model


def _publish(tmp_path, model, *, delivery=True):
    path = tmp_path / "reading.run.json"
    job = ModelJob(
        "reading",
        model,
        path,
        workers=1,
        time_outputs=TimeSelection(delivery=delivery)
        if "timed" in model["questions"]
        else None,
    )
    result = run_jobs((job,), overwrite=True)[job.row]
    assert result.status == "completed", result.issues
    return path, read_run(path)


def _selection(run, offset=1):
    return {
        "row": run.row,
        "content_sha256": run.content_sha256,
        "case_question": "static",
        "case": {"study": "cut", "state": [], "index": offset, "offset": offset},
    }


def _restore(run):
    return {
        **_selection(run),
        "object": {"kind": "wire", "id": ["wire", "A", "B"]},
        "view": {"layer": "logical", "projection": "plan"},
    }


def test_focus_static_validates_the_whole_block(tmp_path):
    model = _model()
    del model["questions"]["timed"]
    _, run = _publish(tmp_path, model)
    explorer = RunExplorer(run)
    base = _restore(run)
    accepted = explorer.focus_context(base)
    assert accepted == {
        "content_sha256": run.content_sha256,
        "status": "accepted",
        "selection": base,
    }
    with_flow = {**base, "flow": {"demand": "gold", "expansion": 0}}
    assert explorer.focus_context(with_flow)["flow_reading"] == {
        "demand": "gold",
        "offered": {"exact": "2/1", "approx": 2, "unit": "Gb/s"},
        "delivered": {"exact": "0/1", "approx": 0, "unit": "Gb/s"},
        "excused": {"exact": "0/1", "approx": 0, "unit": "Gb/s"},
        "leaf": {
            "expansion": 0,
            "sources": ["A"],
            "destinations": ["B"],
            "delivered": {"exact": "0/1", "approx": 0, "unit": "Gb/s"},
        },
    }
    assert run["/static"].name == "static"
    for patch, field in (
        ({"row": "elsewhere"}, "row"),
        ({"content_sha256": "0" * 64}, "content_sha256"),
        ({"case_question": "/static"}, "case_question"),
        ({"case_question": ""}, "case_question"),
        ({"case_question": False}, "case_question"),
        ({"case": {**base["case"], "offset": True}}, "case.offset"),
        ({"case": {**base["case"], "index": 1.0}}, "case.index"),
        ({"case": {**base["case"], "offset": 2**53}}, "case.offset"),
        ({"case": {**base["case"], "state": None}}, "case.state"),
        ({"case": {**base["case"], "study": None}}, "case.study"),
        ({"object": {"kind": "wire", "id": "wire"}}, "object"),
        ({"object": {"kind": "wire", "id": ["wire", "B", "A"]}}, "object"),
        ({"view": {**base["view"], "projection": "other"}}, "view.projection"),
        ({"flow": {"demand": "gold", "expansion": 1}}, "flow.expansion"),
        ({"view": {**base["view"], "extra": False}}, "view.extra"),
        ({"time_question": "timed"}, "time"),
    ):
        reply = explorer.focus_context({**base, **patch})
        assert (reply["status"], reply["field"], bool(reply["reason"])) == (
            "rejected",
            field,
            True,
        )
    assert explorer.focus_context(base) == accepted
    assert explorer.focus_context(_selection(run), find_time=True)["code"] == "no_time"


@pytest.mark.parametrize("unit", ["s", "ms"])
def test_focus_exact_time_units_and_independent_questions(tmp_path, unit):
    pytest.importorskip("netlab_sim")
    model = _model(unit)
    model["questions"]["also-timed"] = deepcopy(model["questions"]["timed"])
    _, run = _publish(tmp_path, model)
    explorer = RunExplorer(run)
    search = {**_selection(run), "instant": f"1.0 {unit}"}
    assert [
        item["time_question"]
        for item in explorer.focus_context(search, find_time=True)["candidates"]
    ] == [
        "also-timed",
        "timed",
    ]
    chosen = {
        **search,
        "time_question": "timed",
        "time_run": {"study_index": 0, "run_index": 0},
    }
    result = explorer.focus_context(chosen, find_time=True)
    assert result == explorer.focus_context(chosen, find_time=True)
    assert result["selection"]["time"]["instant"] == f"1/1 {unit}"
    comparison = result["comparison"]
    amount = {"exact": "4/1", "approx": 4, "unit": ["Gb/s", unit]}
    assert comparison["loss"]["window"]["amount"] == amount
    assert comparison["loss"]["regime"]["amount"] == amount
    assert comparison["loss"]["flow_window"]["amount"] == amount
    assert comparison["loss"]["after"]["amount"]["exact"] == "0/1"
    assert [at["exact"] for at in comparison["sample"]] == ["1/1", "3/1"]
    assert comparison["recovery"]["interval"][0]["exact"] == "3/1"
    assert comparison["recovery"]["delivered"]["exact"] == "2/1"
    for moment in ("99999999999999999/100000000000000000", "3", "4"):
        reply = explorer.focus_context(
            {**chosen, "instant": f"{moment} {unit}"}, find_time=True
        )
        assert reply["status"] == "unavailable"
    timed = {
        **_restore(run),
        **{key: result["selection"][key] for key in ("flow", "time", "time_question")},
    }
    assert explorer.focus_context(timed)["comparison"] == comparison
    without_flow = {key: value for key, value in timed.items() if key != "flow"}
    assert explorer.focus_context(without_flow)["field"] == "flow"
    for instant in (
        f"1/0 {unit}",
        f"1/1 {'ms' if unit == 's' else 's'}",
        f"1.0 {unit}",
    ):
        assert (
            explorer.focus_context(
                {**timed, "time": {**timed["time"], "instant": instant}}
            )["field"]
            == "time.instant"
        )


@pytest.mark.parametrize("rate", [0, 2])
def test_focus_refuses_a_gap_even_when_saved_window_loss_still_agrees(tmp_path, rate):
    pytest.importorskip("netlab_sim")
    path, run = _publish(tmp_path, _model(rate=rate))
    explorer = RunExplorer(run)
    assert (
        explorer.focus_context({**_selection(run), "instant": "2/1 s"}, find_time=True)[
            "status"
        ]
        == "accepted"
    )

    damaged = json.loads(path.read_text())
    timed = next(
        question for question in damaged["questions"] if question["name"] == "timed"
    )
    document = timed["observation"]["document"]
    recorded = document["answers"][0]["result"]["studies"][0]["runs"][0]
    # Remove the healthy first interval, or the only interval for a zero-rate stream.
    removed = recorded["delivery"].pop(0)
    assert removed["loss"] == {}
    timed["expected"]["answer_sha256"] = fingerprint(document)
    damaged["content_sha256"] = _content_digest(damaged)
    copy = tmp_path / "damaged.run.json"
    copy.write_text(json.dumps(damaged))
    checked = read_run(copy)
    assert (
        checked["timed"].time_studies[0].runs[0].lost
        == run["timed"].time_studies[0].runs[0].lost
    )
    assert timeline_view(checked["timed"], 0, 0)["complete"]
    reply = RunExplorer(checked).focus_context(
        {**_selection(checked), "instant": "2/1 s"}, find_time=True
    )
    assert reply["status"] == "unavailable"
    assert reply["code"] in ("incomplete_delivery", "different_flows")


@pytest.mark.parametrize("end", [3, 4])
def test_focus_counts_zero_time_outages_once_and_has_no_end_at_horizon(tmp_path, end):
    pytest.importorskip("netlab_sim")
    model = _model()
    model["questions"]["timed"]["outages"] = [
        {"failures": "cut", "start": 0, "end": end}
    ]
    _, run = _publish(tmp_path, model)
    reply = RunExplorer(run).focus_context(
        {**_selection(run), "instant": "0/1 s"}, find_time=True
    )
    assert reply["status"] == "accepted"
    assert reply["comparison"]["loss"]["regime"]["amount"]["exact"] == f"{2 * end}/1"
    if end == 4:
        assert reply["comparison"]["loss"]["after"] is None


def test_focus_keeps_both_overlapping_occurrences(tmp_path):
    pytest.importorskip("netlab_sim")
    model = _model()
    model["questions"]["timed"]["outages"] = [
        {"failures": "cut", "start": 0, "end": 2},
        {"failures": "cut", "start": 0, "end": 3},
    ]
    _, run = _publish(tmp_path, model)
    explorer = RunExplorer(run)
    query = _selection(run)
    assert (
        explorer.focus_context({**query, "instant": "1/1 s"}, find_time=True)["status"]
        == "unavailable"
    )
    later = explorer.focus_context({**query, "instant": "2/1 s"}, find_time=True)
    assert later["status"] == "accepted"
    assert [at["exact"] for at in later["comparison"]["regime"]] == ["2/1", "3/1"]
    assert later["comparison"]["loss"]["window"]["amount"]["exact"] == "6/1"


def test_focus_distinguishes_unrequested_delivery_from_measured_zero(tmp_path):
    pytest.importorskip("netlab_sim")
    _, run = _publish(tmp_path, _model(), delivery=False)
    assert timeline_view(run["timed"], 0, 0)["delivery"] == {
        "status": "not_requested",
        "value": None,
    }
    result = RunExplorer(run).focus_context(
        {**_selection(run), "instant": "2/1 s"}, find_time=True
    )
    assert (result["status"], result["code"]) == (
        "unavailable",
        "delivery_not_requested",
    )


def test_focus_budgets_events_before_materializing_them(tmp_path, monkeypatch):
    pytest.importorskip("netlab_sim")
    from netlab import _case_time
    from netlab.results import TimeRun

    _, run = _publish(tmp_path, _model())
    explorer = RunExplorer(run)
    query = {**_selection(run), "instant": "0/1 s"}
    monkeypatch.setattr(_case_time, "_PERIOD_LIMIT", 2)
    assert explorer.focus_context(query, find_time=True)["code"] == "no_observation"

    def unexpectedly_read_events(self):
        pytest.fail("An over-budget event property was materialized")

    monkeypatch.setattr(_case_time, "_PERIOD_LIMIT", 1)
    monkeypatch.setattr(TimeRun, "events", property(unexpectedly_read_events))
    result = explorer.focus_context(query, find_time=True)
    assert result["code"] == "search_budget"
    assert "1 time events" in result["reason"]


@pytest.mark.parametrize("unit", ["s", "ms"])
def test_focus_requires_reusable_exact_instant(tmp_path, unit):
    pytest.importorskip("netlab_sim")
    model = _model(unit)
    model["questions"]["also-timed"] = deepcopy(model["questions"]["timed"])
    _, run = _publish(tmp_path, model)
    explorer = RunExplorer(run)
    selection = _selection(run)
    decimal = "1." + "1" * 61
    expected = f"{Fraction(decimal)} {unit}"
    assert len(expected) == (128 if unit == "ms" else 127)
    found = explorer.focus_context(
        {**selection, "instant": f"{decimal} {unit}"}, find_time=True
    )
    assert found["status"] == "candidates"
    padding = "0" * (128 - len(f"{decimal} {unit}"))
    assert (
        explorer.focus_context(
            {**selection, "instant": f"{decimal}{padding} {unit}"}, find_time=True
        )
        == found
    )
    too_long = explorer.focus_context(
        {**selection, "instant": f"{decimal}{padding}0 {unit}"}, find_time=True
    )
    assert (too_long["status"], too_long["field"]) == ("rejected", "instant")
    assert "128 characters" in too_long["reason"]
    assert [item["time_question"] for item in found["candidates"]] == [
        "also-timed",
        "timed",
    ]
    for choice in found["candidates"]:
        time = choice["time"]
        assert time["instant"] == expected
        exact = {
            "flow": choice["flow"],
            "time_question": choice["time_question"],
        }
        repeated = explorer.focus_context(
            {
                **selection,
                **exact,
                "instant": expected,
                "time_run": {key: time[key] for key in ("study_index", "run_index")},
            },
            find_time=True,
        )
        restored = explorer.focus_context({**_restore(run), **exact, "time": time})
        assert repeated["status"] == restored["status"] == "accepted"
        assert restored["selection"]["time"] == repeated["selection"]["time"] == time
        assert restored["comparison"] == repeated["comparison"]

    over = decimal + "1"
    assert len(f"{over} {unit}") < 128 < len(f"{Fraction(over)} {unit}")
    reply = explorer.focus_context(
        {**selection, "instant": f"{over} {unit}"}, find_time=True
    )
    assert (reply["status"], reply["field"]) == ("rejected", "instant")
    assert "128 characters" in reply["reason"]
    restore = {
        **_restore(run),
        "flow": {"demand": "gold", "expansion": 0},
        "time_question": "timed",
        "time": {
            "study_index": 0,
            "run_index": 0,
            "instant": f"{Fraction(over)} {unit}",
        },
    }
    reply = explorer.focus_context(restore)
    assert (reply["status"], reply["field"]) == ("rejected", "time.instant")
    assert "128 characters" in reply["reason"]


def test_focus_budgets_instant_from_the_recorded_sample(tmp_path):
    pytest.importorskip("netlab_sim")
    path, _ = _publish(tmp_path, _model())
    record = json.loads(path.read_text())
    timed = next(item for item in record["questions"] if item["name"] == "timed")
    document = timed["observation"]["document"]
    rows = document["answers"][0]["result"]["studies"][0]["runs"][0]["delivery"]
    # Split a constant sample at a valid exact boundary. Coverage and loss stay the same.
    split = str(Fraction("1." + "1" * 62))
    sample = rows[1]
    assert sample["interval"] == [1, 3]
    rows[1:2] = [
        {**sample, "interval": [1, split]},
        {**sample, "interval": [split, 3]},
    ]
    timed["expected"]["answer_sha256"] = fingerprint(document)
    record["content_sha256"] = _content_digest(record)
    path.write_text(json.dumps(record))
    run = read_run(path)
    explorer = RunExplorer(run)
    search = _selection(run)
    result = explorer.focus_context(search, find_time=True)
    assert (result["status"], result["code"]) == ("unavailable", "instant_budget")
    assert "128 characters" in result["reason"]
    # A shorter instant in the second sample still refers to that exact observation.
    narrowed = explorer.focus_context({**search, "instant": "2/1 s"}, find_time=True)
    assert narrowed["status"] == "accepted"
    assert narrowed["comparison"]["sample"][0]["exact"] == split
    assert [point["exact"] for point in narrowed["comparison"]["level"]] == [
        "1/1",
        "3/1",
    ]


@pytest.mark.parametrize(
    ("outages", "instant", "regime", "window_loss", "tail"),
    [
        ([(1, 3, "cut"), (2, 4, "other")], "3/2 s", ("1/1", "2/1"), 15, None),
        ([(1, 3, "cut"), (3, 5, "other")], "3/2 s", ("1/1", "3/1"), 20, None),
        ([(1, 2, "other"), (3, 4, "cut")], "7/2 s", ("3/1", "4/1"), 10, ("4/1", "6/1")),
    ],
)
def test_focus_separates_loss_scopes_and_does_not_cross_an_active_outage(
    tmp_path, outages, instant, regime, window_loss, tail
):
    pytest.importorskip("netlab_sim")
    model = _model()
    model["demands"]["silver"] = {"source": "B", "destination": "A", "rate": 3}
    model["failures"]["other"] = {"links": "wire"}
    model["questions"]["static"]["demands"] = "**"
    model["questions"]["timed"].update(
        horizon=6,
        demands="**",
        outages=[
            {"failures": label, "start": start, "end": end}
            for start, end, label in outages
        ],
    )
    _, run = _publish(tmp_path, model)
    explorer = RunExplorer(run)
    for demand, rate in (("gold", 2), ("silver", 3)):
        query = {**_selection(run), "flow": {"demand": demand}, "instant": instant}
        answer = explorer.focus_context(query, find_time=True)
        assert answer["status"] == "accepted"
        comparison = answer["comparison"]
        assert tuple(at["exact"] for at in comparison["regime"]) == regime
        loss = comparison["loss"]
        assert loss["window"]["amount"]["exact"] == f"{window_loss}/1"
        assert loss["flow_window"]["amount"]["exact"] == f"{window_loss // 5 * rate}/1"
        if tail is None:
            assert loss["after"] is comparison["recovery"] is None
        else:
            assert tuple(at["exact"] for at in loss["after"]["interval"]) == tail
            assert loss["after"]["amount"]["exact"] == "0/1"
            assert comparison["recovery"]["interval"][0]["exact"] == tail[0]


def test_focus_checks_excused_rates_for_the_other_flow(tmp_path):
    pytest.importorskip("netlab_sim")
    model = _model()
    model["demands"]["other"] = {"source": "A", "destination": "B", "rate": 3}
    model["failures"]["cut"] = {"nodes": "B"}
    for question in model["questions"].values():
        question["demands"] = "**"
    path, run = _publish(tmp_path, model)
    query = {"flow": {"demand": "gold"}, "instant": "3/2 s"}
    valid = RunExplorer(run).focus_context({**_selection(run), **query}, find_time=True)
    assert valid["comparison"]["observed"]["excused"]["exact"] == "2/1"

    record = json.loads(path.read_text())
    question = next(item for item in record["questions"] if item["name"] == "timed")
    document = question["observation"]["document"]
    rows = document["answers"][0]["result"]["studies"][0]["runs"][0]["delivery"]
    (row,) = (
        item
        for item in rows
        if item["leaf"]["demand"] == "other" and item["interval"][0] == 1
    )
    assert (row["offered"], row["delivered"], row["excused"], row["loss"]) == (
        0,
        0,
        3,
        {},
    )
    row["excused"] = 0
    question["expected"]["answer_sha256"] = fingerprint(document)
    record["content_sha256"] = _content_digest(record)
    changed = tmp_path / "other-excused.run.json"
    changed.write_text(json.dumps(record))
    run = read_run(changed)
    reply = RunExplorer(run).focus_context({**_selection(run), **query}, find_time=True)
    assert (reply["status"], reply["code"]) == ("unavailable", "different_offers")


@pytest.mark.parametrize(
    ("settings", "expected"),
    [("forwarding", "unsupported_case"), ("timed_initial", "unsupported_conditions")],
)
def test_focus_refuses_unsupported_effective_settings(tmp_path, settings, expected):
    pytest.importorskip("netlab_sim")
    model = _model()
    _, run = _publish(tmp_path, model)
    moment = {"instant": "3/2 s"}
    assert (
        RunExplorer(run).focus_context({**_selection(run), **moment}, find_time=True)[
            "status"
        ]
        == "accepted"
    )
    if settings == "forwarding":
        model["questions"]["previous"] = {"type": "placement", "demands": "gold"}
        model["questions"]["static"]["forwarding"] = {"from": "previous"}
    else:
        model["failures"]["unused"] = {"links": "wire", "probability": 0}
        model["questions"]["timed"]["failures"] = "unused"
    _, run = _publish(tmp_path, model)
    assert run["static"].status == run["timed"].status == "answered"
    explorer = RunExplorer(run)
    reply = explorer.focus_context({**_selection(run), **moment}, find_time=True)
    assert (reply["status"], reply["code"]) == ("unavailable", expected)
    restore = explorer.focus_context(
        {
            **_restore(run),
            "time_question": "timed",
            "flow": {"demand": "gold", "expansion": 0},
            "time": {"study_index": 0, "run_index": 0, **moment},
        }
    )
    assert (restore["status"], restore["code"]) == ("rejected", expected)


def test_focus_caps_combined_delivery_separately_from_events(tmp_path, monkeypatch):
    pytest.importorskip("netlab_sim")
    from netlab import _case_time
    from netlab.results import TimeRun

    model = _model()
    model["questions"]["also-timed"] = deepcopy(model["questions"]["timed"])
    _, run = _publish(tmp_path, model)
    explorer = RunExplorer(run)
    query = {**_selection(run), "instant": "3/2 s"}
    monkeypatch.setattr(_case_time, "_PERIOD_LIMIT", 6)
    assert len(explorer.focus_context(query, find_time=True)["candidates"]) == 2
    materialized = []
    delivery = TimeRun.delivery.fget

    def observe(self):
        materialized.append(self)
        return delivery(self)

    monkeypatch.setattr(TimeRun, "delivery", property(observe))
    monkeypatch.setattr(_case_time, "_PERIOD_LIMIT", 5)
    reply = explorer.focus_context(query, find_time=True)
    assert (reply["status"], reply["code"]) == ("unavailable", "search_budget")
    assert "delivery intervals" in reply["reason"]
    assert len(materialized) == 1


@pytest.mark.timeout(120)
def test_focus_returns_a_complete_candidate_page_or_refuses(tmp_path):
    pytest.importorskip("netlab_sim")
    model = _model()
    timed = model["questions"]["timed"]
    for index in range(63):
        model["questions"][f"clock-{index:02}"] = deepcopy(timed)
    _, run = _publish(tmp_path, model)
    query = {"instant": "3/2 s"}
    answer = RunExplorer(run).focus_context(
        {**_selection(run), **query}, find_time=True
    )
    assert answer["status"] == "candidates"
    assert {item["time_question"] for item in answer["candidates"]} == (
        set(model["questions"]) - {"static"}
    )
    assert len(answer["candidates"]) == 64
    model["questions"]["clock-63"] = deepcopy(timed)
    _, run = _publish(tmp_path, model)
    answer = RunExplorer(run).focus_context(
        {**_selection(run), **query}, find_time=True
    )
    assert (answer["status"], answer["code"]) == ("unavailable", "candidate_budget")
    assert "candidates" not in answer


def test_focus_needs_a_recorded_healthy_state_after_the_cause_ends(tmp_path):
    pytest.importorskip("netlab_sim")
    path, _ = _publish(tmp_path, _model())
    record = json.loads(path.read_text())
    question = next(item for item in record["questions"] if item["name"] == "timed")
    document = question["observation"]["document"]
    events = document["answers"][0]["result"]["studies"][0]["runs"][0]["events"]
    start, end = events
    assert (start["kind"], end["kind"]) == ("outage_start", "outage_end")
    end["change"]["down"] = start["change"]["down"]
    question["expected"]["answer_sha256"] = fingerprint(document)
    record["content_sha256"] = _content_digest(record)
    changed = tmp_path / "still-down.run.json"
    changed.write_text(json.dumps(record))
    run = read_run(changed)
    reply = RunExplorer(run).focus_context(
        {**_selection(run), "instant": "2/1 s"}, find_time=True
    )
    assert reply["status"] == "accepted"
    assert (
        reply["comparison"]["loss"]["after"] is reply["comparison"]["recovery"] is None
    )


def _shown(run, **interval):
    ref = {
        "record_revision": run.content_sha256,
        "question": "timed",
        "study_index": 0,
        "run_index": 0,
        **interval,
    }
    return record_case_view(
        run, RunExplorer(run), ref=ref, snapshot="s", title="t", variant=None, map=False
    )["timeline"]


def test_a_run_reads_its_long_rows_once_and_gives_them_read_only(tmp_path):
    _, run = _publish(tmp_path, _model())
    timed = run["timed"].time_studies[0].runs[0]
    for name in ("delivery", "traffic", "recovery"):
        assert getattr(timed, name) is getattr(timed, name)
    rows = (*timed.delivery, *timed.traffic)
    assert any(row.loss for row in rows)
    for row in rows:
        plain = dict(row.loss)
        for write in (
            lambda loss: loss.__setitem__("drop", None),
            lambda loss: loss.update(drop=None),
            lambda loss: loss.setdefault("drop", None),
            lambda loss: loss.clear(),
            lambda loss: loss.__ior__({"drop": None}),
        ):
            with pytest.raises(TypeError):
                write(row.loss)
        assert row.loss == plain
        assert row == deepcopy(row) == copy(row) == pickle.loads(pickle.dumps(row))
        amounts = {
            name: {"amount": loss.amount, "unit": loss.unit}
            for name, loss in plain.items()
        }
        assert asdict(row)["loss"] == amounts
    assert replace(timed).delivery == timed.delivery
    assert replace(timed).delivery is not timed.delivery


def test_time_readers_with_split_and_coalesced_delivery(tmp_path):
    model = _model()
    model["network"]["nodes"]["C"] = dict(model["network"]["nodes"]["B"])
    model["network"]["links"]["other"] = {"ends": ["A", "C"], "capacity": 10}
    model["demands"]["silver"] = {"source": "A", "destination": "C", "rate": 3}
    for question in model["questions"].values():
        question["demands"] = "**"
    path, coalesced = _publish(tmp_path, model)
    record = json.loads(path.read_text())
    question = next(item for item in record["questions"] if item["name"] == "timed")
    document = question["observation"]["document"]
    timed = document["answers"][0]["result"]["studies"][0]["runs"][0]
    steady = [row for row in timed["delivery"] if row["leaf"]["demand"] == "silver"]
    assert [row["interval"] for row in steady] == [[0, 4]]
    bounds = (0, 1, 2, 3, 4)
    timed["delivery"] = [
        {**row, "interval": [start, end]}
        for start, end in pairwise(bounds)
        for row in timed["delivery"]
        if row["interval"][0] <= start < end <= row["interval"][1]
    ]
    question["expected"]["answer_sha256"] = fingerprint(document)
    record["content_sha256"] = _content_digest(record)
    path.write_text(json.dumps(record))
    split = read_run(path)

    compact_outcome, split_outcome = (run["timed"] for run in (coalesced, split))
    assert outcome_view(compact_outcome, detail=True) == outcome_view(
        split_outcome, detail=True
    )
    views = [
        timeline_view(outcome, 0, 0) for outcome in (compact_outcome, split_outcome)
    ]
    raw_delivery = [view.pop("delivery") for view in views]
    assert views[0] == views[1]
    assert all(not view["gaps"] for view in raw_delivery)
    screens = [_shown(run) for run in (coalesced, split)]
    assert screens[0]["static"]["ref"]["case_index"] == 1
    assert screens[1]["static"]["ref"]["case_index"] == 1
    explorers = [RunExplorer(run) for run in (coalesced, split)]
    assert explorers[0].case_rows("static") == explorers[1].case_rows("static")
    for start, end in pairwise(bounds):
        instant = Fraction(start + end, 2)
        rates = []
        for view in raw_delivery:
            rates.append(
                {
                    row["demand"]: (
                        row["offered"]["exact"],
                        row["delivered"]["exact"],
                        row["excused"]["exact"],
                        row["loss"],
                    )
                    for row in view["value"]
                    if Fraction(row["interval"][0]["exact"])
                    <= instant
                    < Fraction(row["interval"][1]["exact"])
                }
            )
        assert rates[0] == rates[1]
        assert rates[0]["silver"][:3] == ("3/1", "3/1", "0/1")
        for screen in screens:
            interval = next(
                row
                for row in screen["intervals"]
                if Fraction(row["start"]["exact"])
                <= instant
                < Fraction(row["stop"]["exact"])
            )
            lost = 2 if 1 <= instant < 3 else 0
            assert [
                Fraction(interval[key]["exact"])
                for key in ("offered", "delivered", "lost")
            ] == [5, 5 - lost, lost]
        assert explorers[0].sites_at("timed", 0, 0, instant) == explorers[1].sites_at(
            "timed", 0, 0, instant
        )

    comparisons = []
    for run, explorer in zip((coalesced, split), explorers, strict=True):
        reply = explorer.focus_context(
            {
                **_selection(run),
                "flow": {"demand": "gold", "expansion": 0},
                "instant": "5/2 s",
            },
            find_time=True,
        )
        assert reply["status"] == "accepted"
        comparisons.append(
            {
                key: value
                for key, value in reply["comparison"].items()
                if key != "sample"
            }
        )
    assert comparisons[0] == comparisons[1]
    assert comparisons[0]["loss"]["window"]["amount"]["exact"] == "4/1"


def test_an_interval_names_the_static_case_with_its_failure(tmp_path):
    pytest.importorskip("netlab_sim")
    _, run = _publish(tmp_path, _model())
    timeline = _shown(run)
    periods = [item["period"] for item in timeline["intervals"]]
    assert periods == ["[0, 1) s", "[1, 3) s", "[3, 4) s"]
    assert timeline["interval"] == 1
    assert timeline["static"] == {
        "label": "static · Case 1",
        "text": "2 of 2 Gb/s lost (100%), with the same failure as on [1, 3) s",
        "ref": {
            "record_revision": run.content_sha256,
            "question": "static",
            "study_index": 0,
            "case_index": 1,
        },
    }
    assert _shown(run, interval=0)["static"] is None
    assert _shown(run, interval=2)["static"] is None


def test_the_static_case_of_a_failure_of_one_of_two_parallel_links(tmp_path):
    # The two links have one address, so a cause names the ends of the one that fails.
    pytest.importorskip("netlab_sim")
    model = _model()
    model["network"]["nodes"]["B"]["count"] = 2
    model["demands"]["gold"]["destination"] = "B[1]"
    model["failures"]["cut"] = {"links": "**", "match": {"ends": ["A", "B[1]"]}}
    _, run = _publish(tmp_path, model)
    timeline = _shown(run)
    assert timeline["interval"] == 1
    assert timeline["static"]["ref"]["case_index"] == 1
    assert timeline["static"]["text"] == (
        "2 of 2 Gb/s lost (100%), with the same failure as on [1, 3) s"
    )


def test_an_interval_has_no_static_case_if_the_record_has_none(tmp_path):
    pytest.importorskip("netlab_sim")
    model = _model()
    del model["questions"]["static"]["failures"]
    _, run = _publish(tmp_path, model)
    assert _shown(run)["static"] is None


def test_an_interval_shows_its_bounds_with_the_digits_of_the_axis():
    assert _period_text(Fraction(0), Fraction(11, 10), "s") == "[0, 1.1) s"
    assert _period_text(Fraction(1, 3), Fraction(2), "ms") == "[0.3333, 2) ms"


def test_a_forecast_past_its_limit_reads_past_it():
    # 1/3 is more than 0.33332, and 0.3333 would be less.
    witness = dict(bound="max_loss_ratio", value="1/3", limit="8333/25000")
    check = dict(question="safe/capacity", at="3", violations=[witness])
    run = SimpleNamespace(rate_unit="Gb/s", time_unit="s")
    assert list(_forecasts(dict(kind="gate", checks=[check]), run)) == [
        "gate safe/capacity, forecast lost share 0.33333 at 3 s, limit 0.33332"
    ]


def _wait(start, stop, limit, reading):
    return dict(
        kind="wait",
        start=dict(exact=f"{start}/1", unit="s"),
        stop=dict(exact=f"{stop}/1", unit="s"),
        member="A",
        reason=("limits", limit, f"{limit}, {reading}"),
    )


def test_the_sum_of_waits_starts_anew_when_the_limit_changes():
    bars = [
        _wait(0, 2, "nodes of west", "1 of 2 used"),
        _wait(2, 4, "nodes of west", "2 of 2 used"),
        _wait(4, 8, "nodes of east", "1 of 1 used"),
    ]
    _, waits = _profile(bars, "s")
    # Another reading of one limit is the same reason.
    assert [(item["period"], item["text"]) for item in waits] == [
        ("[0, 4) s", "A waits: nodes of west"),
        ("[4, 8) s", "A waits: nodes of east, 1 of 1 used"),
    ]


@pytest.mark.parametrize(
    ("horizon", "drawn"), [("2.1", [None, None]), ("2.2", [None, "1/10"])]
)
def test_only_time_past_a_twentieth_of_the_rest_is_drawn_shorter(
    tmp_path, horizon, drawn
):
    model = _model()
    model["maintenance"] = {
        "swap": {
            "select": {"links": "**"},
            "duration": 2,
            "phases": [{"effect": "down"}],
        }
    }
    question = model["questions"]["timed"]
    question.pop("outages", None)
    question.update(maintenance=["swap"], horizon=float(horizon))
    _, run = _publish(tmp_path, model)
    segments = _shown(run)["tracks"]["segments"]
    # 2 s of work are drawn to scale, and a twentieth of them is 0.1 s.
    assert [item["drawn"] and item["drawn"]["exact"] for item in segments] == drawn


def test_waits_for_one_limit_that_follow_each_other_share_a_label():
    bars = [
        _wait(0, 2, "nodes of west", "1 of 2 used"),
        _wait(2, 4, "nodes of west", "2 of 2 used"),
        _wait(4, 6, "nodes of east", "1 of 1 used"),
        _wait(6, 8, "nodes of east", "1 of 1 used"),
        # The element worked from 8 to 9.
        _wait(9, 10, "nodes of east", "1 of 1 used"),
    ]
    row = _row("A", "push", bars)
    labels = [
        (item["start"]["exact"], item["stop"]["exact"], item["text"])
        for item in row["labels"]
    ]
    assert labels == [
        ("0/1", "4/1", "nodes of west"),
        ("4/1", "8/1", "nodes of east, 1 of 1 used"),
        ("9/1", "10/1", "nodes of east, 1 of 1 used"),
    ]
    # Each wait keeps its own reading.
    assert row["bars"] == bars
