"""The campaigns of a time run, read from recorded rows and counted by hand.

Version 41 goes to A and B at once, an hour of work each. It breaks A when it is
installed. After an hour of that the campaign is closed, and an hour of work puts
40 back.

- The work takes [0, 3600), the sickness [3600, 7200), the way back [7200, 10800).
- Both nodes have 41 on [3600, 10800), which is 7200 s, and 40 for the other
  3600 + 1200 s of the 12000 s. They never differ.
"""

import json
from dataclasses import replace
from fractions import Fraction
from importlib.resources import files
from pathlib import Path

import netlab_model as nm
import pytest
import yaml

import netlab
from netlab._screen_time import (
    EVENT_KINDS,
    _period_text,
    number_text,
    phase_reader,
    time_tracks,
    timeline_facts,
)
from netlab._view_work import campaigns_view, work_lines, work_timeline, work_view
from netlab.results import Quantity, TimeRun
from netlab.views import event_view, summary_view

OLD, NEW = {"value": 40}, {"value": 41}


def _seconds(amount):
    return Quantity(Fraction(amount), "s")


def _events(*events):
    return [
        {
            "instant": instant,
            "position": position,
            "element": {"campaign": element}
            if isinstance(element, str)
            else {"group" if kind.startswith("health") else "task": list(element)},
            "kind": kind,
            **more,
        }
        for position, (instant, element, kind, more) in enumerate(events, 1)
    ]


def _run(end, stages=0, targets=0, plans=(), **rows):
    run = {
        "status": "deadline_exceeded",
        "covered": [0, end],
        "horizon": end,
        "time_unit": "s",
        "rate_unit": "Gb/s",
    }
    stated = {"campaign": "sw", "stages": stages, "targets": targets, "plans": plans}
    case = {"down": [], "drop": [], "causes": []}
    row = {"run": run, "case": case, "convergence": {}, **rows}
    return TimeRun(row, None, _campaigns=(stated,))


def _nodes(*names):
    return [["nodes", name] for name in names]


def _affected(*steps):
    """The events that name new affected targets: the time, the count and the names."""
    return _events(
        *(
            (at, "sw", "campaign_affected", {"affected": count, "targets": _nodes(*n)})
            for at, count, n in steps
        )
    )


@pytest.fixture
def closed():
    def job(plan, start, form):
        change = {"set": {"attrs.version": form}, "change": {}}
        return [
            (instant, (plan, "nodes", node), kind, change)
            for instant, kind in ((start, "task_start"), (start + 3600, "task_end"))
            for node in "AB"
        ]

    broken = [{"bound": "min_passing", "index": 0, "value": 0, "limit": 1}]
    return _run(
        12000,
        1,
        2,
        ("reload", "urgent"),
        events=_events(
            (0, "sw", "campaign_stage", {"stage": 0}),
            *job("reload", 0, NEW),
            (3600, ("ok", "nodes", "A"), "health_broken", {"breaches": broken}),
            (3600, "sw", "campaign_affected", {"affected": 1, "targets": _nodes("A")}),
            (3600, "sw", "campaign_sick", {"ill": 1, "of": 2, "targets": _nodes("A")}),
            (7200, "sw", "campaign_closed", {"stage": 0}),
            *job("urgent", 7200, OLD),
            (10800, ("ok", "nodes", "A"), "health_restored", {}),
        ),
        health=[
            {"group": ["ok", "nodes", "A"], "broken": [[3600, 10800]], "drained": []}
        ],
        campaigns=[
            {
                "campaign": "sw",
                "stages": [{"stage": 0, "start": 0}],
                "sick": [[3600, 7200, 1, 2]],
                "affected": [[3600, 1]],
                "displaced": [],
                "finished": None,
                "outcome": "closed",
                "end": 7200,
            }
        ],
        values=[
            {
                "field": "attrs.version",
                "steps": [
                    {"start": 0, "stop": 3600, "counts": [{**OLD, "count": 2}]},
                    {"start": 3600, "stop": 10800, "counts": [{**NEW, "count": 2}]},
                    {"start": 10800, "stop": 12000, "counts": [{**OLD, "count": 2}]},
                ],
                "most": 1,
                "most_time": 12000,
            }
        ],
        tasks=[
            {
                "plan": plan,
                "done": 2,
                "not_started": 0,
                "not_finished": 0,
                "end": end,
            }
            for plan, end in (("reload", 3600), ("urgent", 10800))
        ],
    )


def test_a_closed_campaign_gives_its_stages_sickness_and_values(closed):
    (course,) = closed.campaigns
    assert (course.outcome, course.end) == ("closed", _seconds(7200))
    assert (course.stage_count, course.finished, course.displaced) == (1, None, ())
    assert [(item.stage, item.start) for item in course.stages] == [(0, _seconds(0))]
    (sick,) = course.sick
    assert sick.interval == (_seconds(3600), _seconds(7200))
    assert (sick.ill, sick.of) == (1, 2)
    assert (course.affected, course.target_count) == (((_seconds(3600), 1),), 2)
    assert course.affected_targets == (("nodes", "A"),)

    (field,) = closed.values
    assert (field.field, field.most, field.most_time) == (
        "attrs.version",
        1,
        _seconds(12000),
    )
    assert [
        (step.interval[0].amount, [(c.value, c.count) for c in step.counts])
        for step in field.steps
    ] == [(0, [(40, 2)]), (3600, [(41, 2)]), (10800, [(40, 2)])]


def test_the_text_and_the_fields_of_a_closed_campaign_agree(closed):
    view = campaigns_view(closed)
    lines = list(work_lines(closed, work_view(closed), None, view))
    assert lines == [
        "sw: closed at 2 h, 1 of 1 stages began (0 s), sick 1 h (at most 1 of 2 targets, from 1 h), "
        "1 of 2 targets affected: A",
        "attrs.version: at most 1 value at once, 3 h 20 min; "
        "40 on at most 2 of 2, 1 h 20 min; 41 on at most 2 of 2, 2 h",
        "reload: 2 done, ended at 1 h",
        "urgent: 2 done, ended at 3 h",
        "  work    on    from  to   sets",
        "  reload  A, B  0 s   1 h  attrs.version=41",
        "  urgent  A, B  2 h   3 h  attrs.version=40",
    ]
    (course,), (field,) = view["campaigns"], view["values"]
    assert (course["outcome"], course["end"]["exact"]) == ("closed", "7200/1")
    assert (course["sick"]["exact"], course["most_ill"]["ill"]) == ("3600/1", 1)
    assert [(v["value"], v["most"], v["time"]["exact"]) for v in field["values"]] == [
        (40, 2, "4800/1"),
        (41, 2, "7200/1"),
    ]
    timeline = work_timeline(closed)
    assert timeline["values"][0]["steps"][1]["counts"] == [{"value": 41, "count": 2}]
    assert timeline["campaigns"][0]["sick"][0]["ill"] == 1
    json.dumps([view, timeline], allow_nan=False)


def test_work_that_a_failure_interrupts_starts_again():
    # B fails at 20, half way through its work, and takes the next 40 s from 60.
    # A is done at 40, so A and B differ on [40, 100). The coverage ends at 90.
    task, setting = ("os", "nodes", "B"), {"set": {"attrs.v": NEW}, "change": {}}
    run = _run(
        90,
        3,
        8,
        events=_events(
            (0, "sw", "campaign_stage", {"stage": 0}),
            (0, task, "task_start", setting),
            (20, task, "task_interrupt", {"change": {}}),
            (20, "sw", "campaign_affected", {"affected": 1, "targets": _nodes("A")}),
            (30, "sw", "campaign_affected", {"affected": 3, "targets": _nodes(*"CB")}),
            (20, task, "task_wait", {"reason": {"kind": "campaign", "campaign": "sw"}}),
            (60, task, "task_start", setting),
            (90, task, "task_still_running", {}),
        ),
        campaigns=[
            {
                "campaign": "sw",
                "stages": [{"stage": 0, "start": 0}, {"stage": 1, "start": 60}],
                "sick": [[20, 30, 1, 4], [30, 50, 2, 4]],
                "affected": [[20, 1], [30, 3]],
                "displaced": [[50, 55]],
                "finished": None,
                "outcome": "running",
                "end": None,
            }
        ],
        values=[
            {
                "field": "attrs.v",
                "steps": [
                    {"start": 0, "stop": 40, "counts": [{"absent": True, "count": 2}]},
                    {
                        "start": 40,
                        "stop": 90,
                        "counts": [
                            {"absent": True, "count": 1},
                            {"number": "41/10", "count": 1},
                        ],
                    },
                ],
                "most": 2,
                "most_time": 50,
            }
        ],
        tasks=[
            {
                "plan": "os",
                "done": 1,
                "not_started": 0,
                "not_finished": 1,
                "end": None,
            }
        ],
    )
    (work,) = run.tasks
    assert work.status == "not_finished"
    assert work.interrupted == (_seconds(20),)
    assert [tuple(e.amount for e in p.interval) for p in work.phases] == [
        (0, 20),
        (60, 90),
    ]
    assert [c.value for c in run.values[0].steps[1].counts] == [None, Fraction(41, 10)]
    assert list(work_lines(run, work_view(run), None, campaigns_view(run))) == [
        "sw: running, 2 of 3 stages began (0 s, 60 s), sick 30 s (at most 2 of 4 targets, from 30 s), "
        "3 of 8 targets affected: A, C, B, displaced 5 s",
        "attrs.v: at most 2 values at once, 50 s; "
        "not written on at most 2 of 2, 90 s; 4.1 on at most 1 of 2, 50 s",
        "os: 1 done, 1 not finished, 1 interrupted",
        "  work  on  from  to                              sets        waited for",
        "  os    B   0 s   20 s  interrupted by a failure  attrs.v=41",
        "  os    B   60 s  90 s  not finished              attrs.v=41  campaign sw 40 s",
        "os waited for campaign sw: 40 s in 1 task",
    ]


@pytest.mark.parametrize(
    ("reason", "text"),
    [
        ({"kind": "parallel", "plan": "os", "limit": 3}, "max_parallel of os 3"),
        (
            {"kind": "require", "bound": "min_up", "index": 0, "value": 1, "limit": 2},
            "require min_up 1 of 2",
        ),
        ({"kind": "busy"}, "busy"),
        ({"kind": "campaign", "campaign": "sw"}, "campaign sw"),
    ],
)
def test_a_wait_of_campaign_work_names_what_holds_it(reason, text):
    task = ("os", "nodes", "A")
    run = _run(
        10,
        events=_events(
            (0, task, "task_wait", {"reason": reason}),
            (10, task, "task_never_started", {"reason": reason}),
        ),
        tasks=[],
    )
    (row,) = work_timeline(run)["tasks"]
    assert [wait["text"] for wait in row["waits"]] == [text]
    assert row["status"] == "not_started"


@pytest.mark.parametrize(
    ("form", "text"),
    [
        ({"value": 41}, "41"),
        ({"value": "41"}, '"41"'),
        ({"value": "7.2.1"}, "7.2.1"),
        ({"value": True}, "true"),
        ({"value": [{"value": "a"}, {"value": 1}]}, '["a", 1]'),
        ({"number": "41/10"}, "4.1"),
        ({"absent": True}, "not written"),
    ],
)
def test_different_values_read_differently(form, text):
    step = {"start": 0, "stop": 10, "counts": [{**form, "count": 1}]}
    course = {
        "campaign": "sw",
        "stages": [],
        "sick": [],
        "affected": [],
        "displaced": [],
        "finished": None,
        "outcome": "not_started",
        "end": None,
    }
    values = [{"field": "f", "steps": [step], "most": 1, "most_time": 10}]
    run = _run(10, 1, campaigns=[course], values=values, events=[])
    view = campaigns_view(run)
    assert view["campaigns"][0]["text"] == "sw: not started, 0 of 1 stages began"
    (value,) = view["values"][0]["values"]
    assert value["text"] == f"{text} on at most 1 of 1, 10 s"
    assert {name: value[name] for name in form} == form


def test_a_run_without_campaigns_has_none():
    run = _run(10, events=[])
    assert (run.campaigns, run.values, campaigns_view(run)) == (None, None, None)


def _track(run, losing=()):
    return time_tracks(run, lambda section, name, phase: "drain: hard", losing)


def test_the_time_axis_shows_the_campaign_the_values_and_the_work_of_each_plan(closed):
    tracks = _track(closed)
    (campaign,) = tracks["campaigns"]
    assert campaign["name"] == "sw"
    assert campaign["notes"] == ["closed at 2 h", "1 of 2 targets affected"]
    # The campaign affected A alone. Its line joins the work of both plans on it.
    (ill,) = campaign["rows"]
    assert ill["name"] == "A"
    assert [(b["kind"], b["period"], b["text"]) for b in ill["bars"]] == [
        (
            "unhealthy",
            "[1 h, 3 h)",
            "ok on A, unhealthy: min_passing 0 of 1",
        ),
        ("work", "[0 s, 1 h)", "reload on A, attrs.version 41, drain: hard"),
        ("work", "[2 h, 3 h)", "urgent on A, attrs.version 40, drain: hard"),
    ]
    assert [b.get("draining", False) for b in ill["bars"]] == [False, True, True]
    assert [(b["kind"], b["period"], b["text"]) for b in campaign["bars"]] == [
        ("stage", "[0 s, 2 h)", "sw, stage 1 of 1"),
        ("unhealthy", "[1 h, 2 h)", "sw, 1 of 2 targets unhealthy"),
    ]
    (field,) = tracks["values"]
    assert (field["values"], field["targets"]) == (["40", "41"], 2)
    assert field["note"] == "max 1 at once, 3 h 20 min"
    assert [
        [(part["colour"], part["count"], part["text"]) for part in step["parts"]]
        for step in field["steps"]
    ] == [
        [(0, 2, "attrs.version 40 on 2 of 2")],
        [(1, 2, "attrs.version 41 on 2 of 2")],
        [(0, 2, "attrs.version 40 on 2 of 2")],
    ]
    # Both plans work on A and B, so each has a line of its own for them.
    assert [(row["group"], row["name"]) for row in tracks["rows"]] == [
        ("reload", "A"),
        ("reload", "B"),
        ("urgent", "A"),
        ("urgent", "B"),
    ]
    assert [bar["period"] for bar in tracks["rows"][3]["bars"]] == ["[2 h, 3 h)"]
    # The sickness is not quiet although no work runs in it.
    assert [(item["period"], item["quiet"]) for item in tracks["segments"]] == [
        ("[0 s, 3 h)", False),
        ("[3 h, 3 h 20 min)", True),
    ]


def test_the_time_axis_shows_when_each_element_failed(closed):
    down = {"change": {"down": {"nodes": ["A"], "links": [], "edges": []}}}
    drop = {"change": {"drop": {"nodes": ["B"], "links": [], "edges": []}}}
    defect = {"kind": "value", "failure": "defect"}
    cut = {"failure": "cut", "effect": "drop", "element": {"node": "B"}}
    outage_start = "34001/3"
    outage = {"cause": cut, "interval": [outage_start, 12000]}
    last_position = closed._row["events"][-1]["position"]
    closed._row["events"] += [
        {
            "instant": at,
            "position": position,
            "element": {"node": name},
            "kind": kind,
            "cause": cause,
            **more,
        }
        for position, (at, name, kind, cause, more) in enumerate(
            (
                (3600, "A", "failed", defect, down),
                (10800, "A", "repaired", defect, {}),
                (outage_start, "B", "outage_start", outage, drop),
            ),
            start=last_position + 1,
        )
    ]
    tracks = _track(closed)
    assert [
        (row["name"], [(bar["period"], bar["text"]) for bar in row["bars"]])
        for row in tracks["failures"]["rows"]
    ] == [
        ("node A", [("[1 h, 3 h)", "node A down, defect")]),
        # 34001/3 s is 3 h 8 min 160/3 s, and its seconds have the digits of the axis.
        ("node B", [("[3 h 8 min 53.67 s, 3 h 20 min)", "node B drop, cut")]),
    ]
    assert [step["counts"]["failed"] for step in tracks["failures"]["steps"]] == [1, 1]
    # Nothing works or is unhealthy after 10800, but B fails there.
    assert [(item["period"], item["quiet"]) for item in tracks["segments"]][-1] == (
        "[3 h 8 min 53.67 s, 3 h 20 min)",
        False,
    )


def test_a_run_without_failures_has_no_line_for_them(closed):
    assert _track(closed)["failures"] is None


@pytest.mark.parametrize(
    ("value", "digits", "text"),
    [
        (Fraction(17967249935181727, 562949953421312), 4, "31.92"),
        (Fraction(7083752692430001, 10**15), 4, "7.084"),
        (Fraction(1, 3), 4, "0.3333"),
        (Fraction(1209600), 4, "1209600"),
        (Fraction(3628801, 3), 4, "1209600"),
        (Fraction(2, 3), 6, "0.666667"),
        # What a person can have written stays as it is.
        (Fraction(140625, 10**4), 4, "14.0625"),
    ],
)
def test_the_screen_rounds_a_long_number_as_its_axis_does(value, digits, text):
    assert number_text(value, digits) == text


def test_a_short_interval_keeps_the_digits_that_tell_its_ends_apart():
    start = Fraction(100, 3)
    assert _period_text(start, start + Fraction(1, 1000), "s") == "[33.333, 33.334) s"


@pytest.mark.parametrize(
    ("start", "stop", "unit", "text"),
    [
        (0, 59, "s", "[0, 59) s"),
        (0, 60, "s", "[0 s, 1 min)"),
        (0, 599, "s", "[0 s, 9 min 59 s)"),
        (0, 600, "s", "[0 s, 10 min)"),
        (270000, Fraction(2700003, 10), "s", "[3 d 3 h, 3 d 3 h 0.3 s)"),
        (5400000, 5400250, "ms", "[1 h 30 min, 1 h 30 min 0.25 s)"),
        # 1/3 and 0.3333366... need five digits to differ.
        (
            3600 + Fraction(1, 3),
            3600 + Fraction(100001, 300000),
            "s",
            "[1 h 0.33333 s, 1 h 0.33334 s)",
        ),
        # 0.33332 is written exactly, so 1/3 needs a fifth digit to read as later.
        (Fraction(33332, 100000), Fraction(1, 3), "s", "[0.33332, 0.33333) s"),
        # 59.99999 s round to a minute, which is where the interval ends.
        (
            3600 + Fraction(5999999, 100000) + Fraction(1, 3 * 10**9),
            3660,
            "s",
            "[1 h 59.99999 s, 1 h 1 min)",
        ),
    ],
)
def test_a_long_interval_is_written_in_days_hours_and_minutes(start, stop, unit, text):
    assert _period_text(Fraction(start), Fraction(stop), unit) == text


@pytest.mark.parametrize(
    ("end", "until"), [({"end": 9}, "to 9 s"), ({}, "to the end of the run")]
)
def test_an_announced_outage_says_when_it_starts_and_ends(closed, end, until):
    cause = {"failure": "cut", "effect": "down", "element": {"node": "A"}}
    closed._row["run"]["reason"] = None
    closed._row["events"] = [
        {
            "instant": 2,
            "element": {"node": "A"},
            "kind": "outage_notice",
            "cause": cause,
            "start": 5,
            **end,
        }
    ]
    model = nm.build_model(yaml.safe_load(RELEASE.read_text()))
    run = replace(closed, _owner_model=model)
    ((event,), _) = timeline_facts(run, lambda *_: "")
    assert event["text"] == f"Outage announced for A: from 5 s {until}"


def test_the_events_of_a_campaign_read_as_sentences(closed):
    closed._row["run"]["reason"] = None
    events, _ = timeline_facts(closed, lambda *_: "")
    texts = [event["text"] for event in events]
    assert texts[:2] == [
        "Campaign sw: stage 1 begins",
        "Maintenance started for reload on A: attrs.version 41",
    ]
    assert "Campaign sw: 1 of 2 targets unhealthy: A" in texts
    assert "Campaign sw: 1 different targets unhealthy so far, new: A" in texts
    assert "Campaign sw: closed in stage 1" in texts


def test_a_field_with_many_values_keeps_the_first_three_colours():
    counts = [{"value": f"v{i}", "count": i + 1} for i in range(5)]
    course = {
        "campaign": "sw",
        "stages": [{"stage": 0, "start": 0}],
        "sick": [],
        "affected": [],
        "displaced": [[2, 4]],
        "finished": 1,
        "outcome": "displaced",
        "end": 2,
    }
    step = {"start": 0, "stop": 10, "counts": counts}
    values = [{"field": "f", "steps": [step], "most": 5, "most_time": 10}]
    run = _run(10, 1, campaigns=[course], values=values, events=[])
    tracks = _track(run)
    (field,) = tracks["values"]
    assert (field["values"], field["values_omitted"]) == (["v0", "v1", "v2"], 2)
    # The parts stack: 1, 2, 3, 4 and 5 of the 15 targets.
    assert [
        (p["colour"], p["below"], p["count"]) for p in field["steps"][0]["parts"]
    ] == [
        (0, 0, 1),
        (1, 1, 2),
        (2, 3, 3),
        (None, 6, 4),
        (None, 10, 5),
    ]
    (campaign,) = tracks["campaigns"]
    assert [(b["kind"], b["period"]) for b in campaign["bars"]] == [
        ("stage", "[0, 2) s"),
        ("displaced", "[2, 4) s"),
    ]


def test_a_wait_ends_when_the_work_is_no_longer_needed():
    # The campaign is closed at 40 while B still waits, so nothing holds B after it.
    task = ("os", "nodes", "B")
    run = _run(
        100,
        events=_events(
            (10, task, "task_wait", {"reason": {"kind": "busy"}}),
            (40, task, "task_withdrawn", {}),
        ),
        tasks=[],
    )
    (work,) = run.tasks
    assert (work.status, work.phases) == ("withdrawn", ())
    ((start, stop),) = [wait.interval for wait in work.waits]
    assert (start, stop) == (_seconds(10), _seconds(40))


def _course(**more):
    return {
        "campaign": "sw",
        "stages": [{"stage": 0, "start": 0}],
        "sick": [],
        "affected": [],
        "displaced": [],
        "finished": None,
        "outcome": "running",
        "end": None,
        **more,
    }


def test_a_campaign_that_has_not_started_has_a_line_without_bars():
    step = {"start": 0, "stop": 10, "counts": [{**OLD, "count": 1}]}
    values = [{"field": "attrs.v", "steps": [step], "most": 1, "most_time": 10}]
    course = _course(stages=[], outcome="not_started")
    run = _run(10, 1, 1, campaigns=[course], values=values, events=[])
    (track,) = _track(run)["campaigns"]
    assert (track["notes"], track["bars"]) == (["not started"], [])


def test_the_most_unhealthy_targets_come_with_their_own_total():
    # One of one is ill for 10 s in the first stage, then two of two for 50 s.
    course = _course(
        stages=[{"stage": 0, "start": 0}, {"stage": 1, "start": 30}],
        sick=[[10, 20, 1, 1], [50, 100, 2, 2]],
        affected=[[10, 1], [50, 2]],
    )
    events = _affected((10, 1, "A"), (50, 2, "B"))
    run = _run(100, 2, 2, campaigns=[course], events=events)
    (row,) = campaigns_view(run)["campaigns"]
    assert row["text"] == (
        "sw: running, 2 of 2 stages began (0 s, 30 s), "
        "sick 60 s (at most 2 of 2 targets, from 50 s), "
        "2 of 2 targets affected: A, B"
    )
    assert {**row["most_ill"], "start": row["most_ill"]["start"]["exact"]} == {
        "ill": 2,
        "of": 2,
        "start": "50/1",
    }


def test_targets_that_were_unhealthy_in_turn_are_all_counted():
    # Never more than one at a time, and two different ones in all.
    course = _course(sick=[[10, 30, 1, 2]], affected=[[10, 1], [20, 2]])
    events = _affected((10, 1, "B"), (20, 2, "A"))
    run = _run(100, 1, 2, campaigns=[course], events=events)
    (row,) = campaigns_view(run)["campaigns"]
    assert (row["most_ill"]["ill"], row["affected"]) == (1, 2)
    (timeline,) = work_timeline(run)["campaigns"]
    assert [
        (item["instant"]["exact"], item["affected"]) for item in timeline["affected"]
    ] == [("10/1", 1), ("20/1", 2)]
    assert timeline["affected_targets"] == _nodes("B", "A")


def test_a_campaign_lists_the_targets_it_affected_and_no_others():
    # C failed before it had the new value. E had the value, so it needed no work.
    broken = [{"bound": "min_passing", "index": 0, "value": 0, "limit": 1}]
    change = {"set": {"attrs.version": NEW}, "change": {}}
    events = _events(
        (0, ("reload", "nodes", "C"), "task_start", change),
        (2, ("ok", "nodes", "C"), "health_broken", {"breaches": broken}),
        (5, ("reload", "nodes", "C"), "task_interrupt", {"change": {}}),
        (6, ("ok", "nodes", "E"), "health_broken", {"breaches": broken}),
        (6, "sw", "campaign_affected", {"affected": 1, "targets": _nodes("E")}),
    )
    health = [
        {"group": ["ok", "nodes", name], "broken": [[start, 10]], "drained": []}
        for name, start in (("C", 2), ("E", 6))
    ]
    course = _course(sick=[[6, 10, 1, 2]], affected=[[6, 1]])
    run = _run(
        10,
        1,
        2,
        ("reload",),
        campaigns=[course],
        values=[],
        events=events,
        health=health,
    )
    (track,) = _track(run)["campaigns"]
    assert [
        (row["name"], [(b["kind"], b["period"]) for b in row["bars"]])
        for row in track["rows"]
    ] == [("E", [("unhealthy", "[6, 10) s")])]


def test_the_line_of_a_campaign_leaves_out_the_work_of_another():
    # E had the value of the campaign. Another plan took it down after it failed.
    broken = [{"bound": "min_passing", "index": 0, "value": 0, "limit": 1}]
    other = {"set": {"attrs.v": NEW}, "change": {}}
    events = _events(
        (1, "sw", "campaign_affected", {"affected": 1, "targets": _nodes("E")}),
        (1, ("ok", "nodes", "E"), "health_broken", {"breaches": broken}),
        (3, ("other", "nodes", "E"), "task_start", other),
        (5, ("other", "nodes", "E"), "task_end", other),
    )
    health = [{"group": ["ok", "nodes", "E"], "broken": [[1, 10]], "drained": []}]
    done = {"plan": "other", "done": 1, "not_started": 0, "not_finished": 0, "end": 5}
    course = _course(sick=[[1, 10, 1, 1]], affected=[[1, 1]])
    run = _run(
        10,
        1,
        1,
        ("reload",),
        campaigns=[course],
        values=[],
        events=events,
        health=health,
        tasks=[done],
    )
    (track,) = _track(run)["campaigns"]
    assert [
        (row["name"], [(b["kind"], b["period"]) for b in row["bars"]])
        for row in track["rows"]
    ] == [("E", [("unhealthy", "[1, 10) s")])]


def test_a_campaign_names_three_targets_and_counts_the_others():
    course = _course(sick=[[1, 10, 5, 9]], affected=[[1, 5]])
    run = _run(10, 1, 9, campaigns=[course], events=_affected((1, 5, "EABCD")))
    (row,) = campaigns_view(run)["campaigns"]
    assert row["text"].endswith("5 of 9 targets affected: E, A, B and 2 more")


@pytest.mark.parametrize(
    ("forms", "labels"),
    [
        (
            ({"absent": True}, {"value": "not written"}),
            ["not written", '"not written"'],
        ),
        (({"number": "1/3"}, {"value": "1/3"}), ["1/3", '"1/3"']),
        (({"number": "1/3"}, {"number": "33333/100000"}), ["1/3", "0.33333"]),
        (
            (
                {"value": {"tag": {"number": "1/2"}, "on": {"value": True}}},
                {"value": [{"value": 41}, {"value": "1/2"}]},
            ),
            ['{"tag": 0.5, "on": true}', '[41, "1/2"]'],
        ),
    ],
)
def test_two_values_never_share_a_colour_or_a_label(forms, labels):
    counts = [{**form, "count": 1} for form in forms]
    step = {"start": 0, "stop": 10, "counts": counts}
    values = [{"field": "attrs.v", "steps": [step], "most": 2, "most_time": 10}]
    run = _run(10, 1, 2, campaigns=[_course()], values=values, events=[])
    (track,) = _track(run)["values"]
    assert track["values"] == labels
    assert [part["colour"] for part in track["steps"][0]["parts"]] == [0, 1]
    assert track["note"] == "max 2 at once, 10 s"


def _event_schemas():
    schema = json.loads(files("netlab_model").joinpath("ANSWERS.json").read_text())
    for form in schema["$defs"]["TimeEvent"]["anyOf"]:
        for kind in form["properties"]["kind"]["enum"]:
            yield kind, form


def test_the_screen_has_words_for_every_kind_of_event_that_a_model_records():
    # A stop is told by the details of the run and has no line of its own.
    assert {kind for kind, _ in _event_schemas()} == EVENT_KINDS | {"stop"}


@pytest.mark.parametrize(
    ("kind", "form"),
    [item for item in _event_schemas() if item[0].startswith("campaign_")],
)
def test_the_facts_of_a_campaign_event_reach_the_screen_and_python(kind, form):
    # Each number has a value of its own, so a lost one shows.
    shared = {"instant", "position", "element", "kind"}
    facts = {
        name: 11 + i for i, name in enumerate(sorted({*form["required"]} - shared))
    }
    if named := "targets" in facts:
        facts["targets"] = _nodes("S[1]", "S[2]")
    event = {"instant": 5, "position": 1, "element": {"campaign": "sw"}, "kind": kind}
    run = _run(10, 1, events=[{**event, **facts}])
    ((shown,), _) = timeline_facts(run, lambda *_: "")
    assert shown["text"].startswith("Campaign sw: ")
    assert ("S[1], S[2]" in shown["text"]) == named
    for name, value in facts.items():
        if name == "targets":
            continue
        # Stages count from zero in an answer and from one on the screen.
        assert str(value + (name == "stage")) in shown["text"]
    row = event_view(run.events[0], run)
    assert {name: row[name] for name in facts} == facts


def test_an_event_that_the_screen_does_not_know_keeps_its_name():
    event = {
        "instant": 5,
        "position": 1,
        "element": {"campaign": "sw"},
        "kind": "campaign_new",
    }
    ((shown,), _) = timeline_facts(_run(10, 1, events=[event]), lambda *_: "")
    assert shown["text"] == "campaign_new for campaign sw"


RELEASE = Path(__file__).parent / "data/models/release.yaml"


def _release(questions=None, **plans):
    doc = yaml.safe_load(RELEASE.read_text())
    doc["questions"].update(questions or {})
    for name, change in plans.items():
        doc["maintenance"][name].update(change)
    model = nm.build_model(doc)
    result = netlab.run(model, names="timed", workers=1)
    (run,) = result["timed"].time_studies[0].runs
    return model, result, run


def test_the_documented_release_reads_as_written():
    # The document shows `netlab run`, which keeps delivery and recovery.
    result = netlab.run(
        nm.read_model(RELEASE),
        names="timed",
        workers=1,
        time_outputs=netlab.TimeSelection(delivery=True, recovery=True),
    )
    text = (RELEASE.parents[3] / "docs/time_runs.md").read_text()
    lines = summary_view(result)["questions"][0]["text"]
    assert len(lines) == 14
    assert all(f"  {line}\n" in text for line in lines)


def test_a_way_back_one_by_one_starts_beside_the_broken_router():
    # R[1] is down on [140, 150) while R[2] is broken, and R[2] on [150, 160).
    _, _, run = _release(undo={"max_parallel": 1})
    assert (run.lost.amount, run.plans[1].end) == (40, _seconds(160))


def test_a_value_with_items_reads_as_it_was_written():
    doc = yaml.safe_load(RELEASE.read_text())
    build = {"tag": 41, "share": 0.5, "on": [True, "0.5"]}
    doc["campaigns"]["release"]["set"] = {"attrs.build": build}
    doc["questions"]["timed"].pop("outages")
    del doc["failures"]
    result = netlab.run(nm.build_model(doc), names="timed", workers=1)
    (run,) = result["timed"].time_studies[0].runs
    whole = {"tag": 41, "share": Fraction(1, 2), "on": (True, "0.5")}
    (field,) = run.values
    assert {json.dumps(item.value, default=str) for item in field.steps[-1].counts} == {
        json.dumps(whole, default=str)
    }
    assert run.tasks[0].phases[0].values == {"attrs.build": whole}
    text = "\n".join(summary_view(result)["questions"][0]["text"])
    assert '{"tag": 41, "share": 0.5, "on": [true, "0.5"]} on at most 4 of 4' in text
    (view,) = campaigns_view(run)["values"]
    form = {
        "tag": {"value": 41},
        "share": {"number": "1/2"},
        "on": {"value": [{"value": True}, {"value": "0.5"}]},
    }
    assert form in [item.get("value") for item in view["values"]]


def test_a_campaign_over_links_names_them_by_their_ends():
    # The first link gets the release at 20 s and fails. The other three carry all.
    doc = yaml.safe_load(RELEASE.read_text())
    doc["network"]["links"]["up"]["attrs"] = {"version": 40}
    doc["campaigns"]["release"]["select"] = {"links": "up"}
    doc["health"]["watch"] = {
        "links": "up",
        "require": {"min_up": "100%"},
        "counts": ["failures"],
    }
    doc["failures"]["defect"] = {
        "links": "up",
        "match": {"attrs.version": 41},
        "any": "all",
    }
    model = nm.build_model(doc)
    result = netlab.run(model, names="timed", workers=1)
    (run,) = result["timed"].time_studies[0].runs
    text = summary_view(result)["questions"][0]["text"]
    assert text[1].endswith("1 of 4 targets affected: up between A and R[1]")
    assert "watch on up between A and R[1]: unhealthy 50 s (min_up 0 of 1)" in text
    assert [(task.plan, task.target["ends"], task.status) for task in run.tasks][
        :1
    ] == [("install", ("A", "R[1]"), "done")]
    (row,) = time_tracks(run, phase_reader(model), ())["campaigns"][0]["rows"]
    assert row["name"] == "up between A and R[1]"
    assert [(bar["kind"], bar["period"]) for bar in row["bars"]] == [
        ("unhealthy", "[20 s, 1 min 10 s)"),
        ("down", "[0, 20) s"),
        ("down", "[1 min, 1 min 10 s)"),
    ]
    facts = campaigns_view(run)["campaigns"][0]
    assert json.loads(json.dumps(facts)) == facts


def test_a_gate_lets_work_without_phases_start_at_once():
    # The work takes nothing out of service, so the gate changes no time.
    fits = {"type": "placement", "demands": "d", "max_loss": 0}
    _, _, free = _release(install={"phases": []})
    _, result, gated = _release(
        {"safe": {"questions": {"fits": fits}}},
        install={"phases": [], "gate": ["safe"]},
    )
    assert result["timed"].status == "answered"
    assert [plan.end for plan in gated.plans] == [plan.end for plan in free.plans]
    assert gated.lost == free.lost


def test_work_without_phases_is_shown_in_service():
    # Here installing the release changes no forwarding. The way back does.
    model, _, run = _release(install={"phases": []})
    tracks = time_tracks(run, phase_reader(model), ())
    (affected,) = tracks["campaigns"][0]["rows"]
    assert affected["name"] == "R[2]"
    assert [
        (bar["kind"], bar["period"], bar["text"])
        for bar in affected["bars"]
        if bar["kind"] != "unhealthy"
    ] == [
        (
            "service",
            "[1 min 20 s, 1 min 40 s)",
            "install on R[2], attrs.version 41, no phases",
        ),
        (
            "down",
            "[2 min 20 s, 2 min 30 s)",
            "undo on R[2], attrs.version 40, effect: down",
        ),
    ]
    install, undo = tracks["groups"]
    assert install["steps"][0]["counts"]["service"] == 1
    assert undo["steps"][-1]["counts"]["down"] == 2
