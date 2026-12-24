"""The campaigns of a time run, read from recorded rows and counted by hand.

Version 41 goes to A and B at once, an hour of work each. It breaks A when it is
installed. After an hour of that the campaign is closed, and an hour of work puts
40 back.

- The work takes [0, 3600), the sickness [3600, 7200), the way back [7200, 10800).
- Both nodes have 41 on [3600, 10800), which is 7200 s, and 40 for the other
  3600 + 1200 s of the 12000 s. They never differ.
"""

import json
from fractions import Fraction

import pytest

from netlab._screen_time import time_tracks, timeline_facts
from netlab._view_work import campaigns_view, work_lines, work_timeline, work_view
from netlab.results import Quantity, TimeRun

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
            else {"task": list(element)},
            "kind": kind,
            **more,
        }
        for position, (instant, element, kind, more) in enumerate(events, 1)
    ]


def _run(end, stage_counts, **rows):
    run = {
        "status": "deadline_exceeded",
        "covered": [0, end],
        "horizon": end,
        "time_unit": "s",
        "rate_unit": "Gb/s",
    }
    return TimeRun({"run": run, **rows}, _stage_counts=stage_counts)


@pytest.fixture
def closed():
    def job(plan, start, form):
        change = {"set": {"attrs.version": form}, "change": {}}
        return [
            (instant, (plan, "nodes", node), kind, change)
            for instant, kind in ((start, "task_start"), (start + 3600, "task_end"))
            for node in "AB"
        ]

    return _run(
        12000,
        {"sw": 1},
        events=_events(
            (0, "sw", "campaign_stage", {"stage": 0}),
            *job("reload", 0, NEW),
            (3600, "sw", "campaign_sick", {"ill": 1, "of": 2}),
            (7200, "sw", "campaign_closed", {"stage": 0}),
            *job("urgent", 7200, OLD),
        ),
        campaigns=[
            {
                "campaign": "sw",
                "stages": [{"stage": 0, "start": 0}],
                "sick": [[3600, 7200, 1, 2]],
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
        "sw: closed at 7200 s, 1 of 1 stages began, sick 3600 s (at most 1 of 2 targets)",
        "attrs.version: at most 1 value at once, 12000 s; "
        "40 on at most 2 of 2, 4800 s; 41 on at most 2 of 2, 7200 s",
        "reload: 2 done, ended at 3600 s",
        "urgent: 2 done, ended at 10800 s",
    ]
    (course,), (field,) = view["campaigns"], view["values"]
    assert (course["outcome"], course["end"]["exact"]) == ("closed", "7200/1")
    assert (course["sick"]["exact"], course["most_ill"]) == ("3600/1", 1)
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
        {"sw": 3},
        events=_events(
            (0, "sw", "campaign_stage", {"stage": 0}),
            (0, task, "task_start", setting),
            (20, task, "task_interrupt", {"change": {}}),
            (20, task, "task_wait", {"reason": {"kind": "campaign", "campaign": "sw"}}),
            (60, task, "task_start", setting),
            (90, task, "task_still_running", {}),
        ),
        campaigns=[
            {
                "campaign": "sw",
                "stages": [{"stage": 0, "start": 0}, {"stage": 1, "start": 60}],
                "sick": [[20, 30, 1, 4], [30, 50, 2, 4]],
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
        "sw: running, 2 of 3 stages began, sick 30 s (at most 2 of 4 targets), "
        "displaced 5 s",
        "attrs.v: at most 2 values at once, 50 s; "
        "not written on at most 2 of 2, 90 s; 4.1 on at most 1 of 2, 50 s",
        "os: 1 done, 1 not finished, 1 interrupted",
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
        {},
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
        ({"value": ["a", 1]}, '["a", 1]'),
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
        "displaced": [],
        "finished": None,
        "outcome": "not_started",
        "end": None,
    }
    values = [{"field": "f", "steps": [step], "most": 1, "most_time": 10}]
    run = _run(10, {"sw": 1}, campaigns=[course], values=values, events=[])
    view = campaigns_view(run)
    assert view["campaigns"][0]["text"] == "sw: not started, 0 of 1 stages began"
    (value,) = view["values"][0]["values"]
    assert value["text"] == f"{text} on at most 1 of 1, 10 s"
    assert {name: value[name] for name in form} == form


def test_a_run_without_campaigns_has_none():
    run = _run(10, {}, events=[])
    assert (run.campaigns, run.values, campaigns_view(run)) == (None, None, None)


def _track(run, losing=()):
    return time_tracks(run, lambda section, name, phase: "drain: hard", losing)


def test_the_time_axis_shows_the_campaign_the_values_and_the_work_of_each_plan(closed):
    tracks = _track(closed)
    (campaign,) = tracks["campaigns"]
    assert (campaign["name"], campaign["state"]) == ("sw", "closed at 7200 s")
    assert [(b["kind"], b["period"], b["text"]) for b in campaign["bars"]] == [
        ("stage", "[0, 7200) s", "sw, stage 1 of 1"),
        ("unhealthy", "[3600, 7200) s", "sw, 1 of 2 targets unhealthy"),
    ]
    (field,) = tracks["values"]
    assert (field["values"], field["targets"], field["most"]) == (["40", "41"], 2, 1)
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
    assert [bar["period"] for bar in tracks["rows"][2]["bars"]] == ["[7200, 10800) s"]
    # The sickness is not quiet although no work runs in it.
    assert [(item["period"], item["quiet"]) for item in tracks["segments"]] == [
        ("[0, 10800) s", False),
        ("[10800, 12000) s", True),
    ]


def test_the_events_of_a_campaign_read_as_sentences(closed):
    closed._row["run"]["reason"] = None
    closed._row["convergence"] = {}
    events, _ = timeline_facts(closed, lambda *_: "")
    texts = [event["text"] for event in events]
    assert texts[:2] == [
        "Campaign sw: stage 1 begins",
        "Maintenance starts for reload on A: attrs.version 41",
    ]
    assert "Campaign sw: 1 of 2 targets unhealthy" in texts
    assert "Campaign sw: closed in stage 1" in texts


def test_a_field_with_many_values_keeps_the_first_three_colours():
    counts = [{"value": f"v{i}", "count": i + 1} for i in range(5)]
    course = {
        "campaign": "sw",
        "stages": [{"stage": 0, "start": 0}],
        "sick": [],
        "displaced": [[2, 4]],
        "finished": 1,
        "outcome": "displaced",
        "end": 2,
    }
    step = {"start": 0, "stop": 10, "counts": counts}
    values = [{"field": "f", "steps": [step], "most": 5, "most_time": 10}]
    run = _run(10, {"sw": 1}, campaigns=[course], values=values, events=[])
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
        {},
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
