"""Maintenance, health policies and waits of a time run, counted by hand.

Four spines carry 18 of the 20 that any two of them have. Work takes 1200 s on a
spine, one at a time, in a window of 4800 s each night, so a night without
failures holds all four. S[3] drops traffic silently on [1800, 5400).

- S[1] works on [0, 1200) and S[2] on [1200, 2400), down from 1500 to 2280.
- Automation wants to drain S[3] at 1800 + 60 = 1860. S[2] holds the one place,
  so S[3] drains at 2400. It is healthy at 5400 and returns 600 s later.
- S[3] drops a third of 18 on [1800, 2400). The loss is 6 * 600 = 3600.
- S[3] already holds the place, so its own work fits on [2400, 3600).
- S[4] can start until 3600, when S[3] still holds the place. It works on the
  next night, on [86400, 87600).
"""

import json
from fractions import Fraction
from pathlib import Path

import netlab_model as nm
import pytest
import yaml

import netlab
from netlab import ModelJob, read_run, run_jobs
from netlab._screen_study import ScreenStudy
from netlab._screen_time import phase_reader, timeline_facts, wait_fields
from netlab._view_summary import _question
from netlab.views import RunExplorer, case_screen_view, timeline_view

pytest.importorskip("netlab_sim")

ROLLOUT = Path(__file__).parent / "data/models/rollout.yaml"


def test_parallel_wait_labels_the_limit():
    assert wait_fields({"kind": "parallel", "plan": "os", "limit": 3}) == [
        "max_parallel of os",
        "limit 3",
    ]


def _run(model, name):
    outcome = netlab.run(nm.build_model(model), names=name, workers=1)[name]
    assert outcome.status == "answered", outcome.issues
    return outcome


@pytest.fixture(scope="module")
def nights():
    return _run(yaml.safe_load(ROLLOUT.read_text()), "nights")


def _spans(items):
    return [tuple(int(end.amount) for end in item.interval) for item in items]


def _waits(item):
    return [
        (*span, wait.reason["kind"])
        for span, wait in zip(_spans(item.waits), item.waits, strict=True)
    ]


def test_each_task_shows_its_phases_and_its_waits(nights):
    (run,) = nights.time_studies[0].runs
    assert run.lost.amount == 3600
    (plan,) = run.plans
    assert (plan.plan, plan.done, plan.not_started, plan.not_finished) == (
        "os",
        4,
        0,
        0,
    )
    assert plan.end == netlab.Quantity(Fraction(87600), "s")
    first, second, third, fourth = run.tasks
    assert [(t.plan, t.kind, t.target, t.status) for t in run.tasks] == [
        ("os", "nodes", f"S[{k}]", "done") for k in (1, 2, 3, 4)
    ]
    assert [span.phase for span in second.phases] == [0, 1, 2]
    for task, start in ((first, 0), (second, 1200), (third, 2400), (fourth, 86400)):
        assert _spans(task.phases) == [
            (start, start + 300),
            (start + 300, start + 1080),
            (start + 1080, start + 1200),
        ]
    assert _waits(first) == []
    assert _waits(second) == [(0, 1200, "limits")]
    assert _waits(third) == [(0, 2400, "limits")]
    # The run reads the closed window at its next change, the repair at 5400.
    assert _waits(fourth) == [(0, 5400, "limits"), (5400, 86400, "windows")]
    reason = dict(second.waits[0].reason)
    assert reason == {
        "kind": "limits",
        "domain": "spines",
        "of": "nodes",
        "limit": 1,
        "usage": 1,
    }


def test_a_group_shows_the_broken_bound_its_drain_and_its_wait(nights):
    (run,) = nights.time_studies[0].runs
    assert [(g.policy, g.kind, g.target) for g in run.health] == [
        ("silent", "nodes", f"S[{k}]") for k in (1, 2, 3, 4)
    ]
    third = run.health[2]
    ((unhealthy,), (drain,)) = third.unhealthy, third.drains
    assert _spans([unhealthy]) == [(1800, 5400)]
    (breach,) = unhealthy.breaches
    assert (breach.bound, breach.index, breach.value, breach.limit) == (
        "min_passing",
        0,
        0,
        1,
    )
    assert (_spans([drain]), drain.phase) == ([(2400, 6000)], 0)
    assert _waits(third) == [(1860, 2400, "limits")]
    assert all(
        (g.unhealthy, g.drains, g.waits) == ((), (), ())
        for g in run.health
        if g.target != "S[3]"
    )


def test_summary_and_timeline_say_the_same(nights):
    # Waits for the limit: 1200 + 2400 + 5400. S[4] waits for the window from 5400.
    question = _question(nights, {})
    assert question["text"] == [
        "lost 3600 Gb, stable from 1 d 20 min",
        "lost for 10 min",
        "os: 4 done, ended at 1 d 20 min",
        "  work  on    from    to          waited for",
        "  os    S[1]  0 s     20 min",
        "  os    S[2]  20 min  40 min      max_unavailable nodes of spines 20 min",
        "  os    S[3]  40 min  1 h         max_unavailable nodes of spines 40 min",
        "  os    S[4]  1 d     1 d 20 min  windows 22 h 30 min, "
        "max_unavailable nodes of spines 1 h 30 min",
        "os waited for windows: 22 h 30 min in 1 task",
        "os waited for max_unavailable nodes of spines: 2 h 30 min in 3 tasks",
        "silent on S[3]: unhealthy 1 h (min_passing 0 of 1), drained 1 h, waited 540 s",
    ]
    assert question["health"]["unhealthy"]["exact"] == "3600/1"
    assert question["health"]["group_count"] == 4
    timeline = timeline_view(nights, 0, 0)
    fourth = timeline["tasks"][3]
    assert (fourth["task"], fourth["status"]) == (["os", "nodes", "S[4]"], "done")
    assert [wait["text"] for wait in fourth["waits"]] == [
        "max_unavailable nodes of spines 1 of 1",
        "windows",
    ]
    (drain,) = timeline["health"][2]["drains"]
    assert [end["exact"] for end in drain["interval"]] == ["2400/1", "6000/1"]
    json.dumps(timeline, allow_nan=False)


def test_two_equal_starts_name_the_members_in_dispute():
    # Without an order nothing decides which spine takes the one place at 0.
    model = yaml.safe_load(ROLLOUT.read_text())
    del model["maintenance"]["os"]["order"]
    outcome = _run(model, "nights")
    (run,) = outcome.time_studies[0].runs
    assert (run.status, run.covered[1].amount) == ("disputed", 0)
    assert (
        "disputed at 0 s: order of os on S[1] and os on S[2]"
        in (_question(outcome, {})["text"])
    )


def test_work_sent_back_before_its_shutdown_counts_as_not_started():
    # S[3] drops traffic from 100 on. One more failure then leaves 10 for 18 beside
    # a drained S[1], so S[1] returns before it goes down at 300. S[3] may start:
    # Sim asks no gate about a target that has failed already. Its drain takes the
    # traffic off the spine that drops it. Lost: 6 of 18 on [100, 300).
    model = yaml.safe_load(ROLLOUT.read_text())
    del model["health"]
    model["questions"]["nights"].update(
        horizon=1500, outages=[{"failures": "dark", "start": 100, "end": 1500}]
    )
    (run,) = _run(model, "nights").time_studies[0].runs
    assert run.health is None
    assert run.lost.amount == 6 * 200
    first, _, third, _ = run.tasks
    assert (first.status, _spans(first.phases)) == ("not_started", [(0, 300)])
    # The gate at 300, and then the limit of one spine at a time.
    assert [wait[::2] for wait in _waits(first)] == [(300, "gate"), (600, "limits")]
    events, _ = timeline_facts(run, phase_reader(run._owner_model))
    (returned,) = [event for event in events if event["kind"] == "task_return"]
    assert returned["text"].startswith(
        "Maintenance returns to the queue for os on S[1]: gate operating/n-1"
    )
    assert returned["display"]["name"] == "Maintenance returns to the queue"
    assert returned["display"]["subject"] == "os on S[1]"
    assert returned["display"]["forecast"]["gate"] == "operating/n-1"
    assert _spans(third.phases) == [(300, 600), (600, 1380), (1380, 1500)]
    (plan,) = run.plans
    assert (plan.done, plan.not_started, plan.not_finished, plan.end) == (1, 3, 0, None)


def test_work_that_ends_with_the_coverage_is_done():
    model = yaml.safe_load(ROLLOUT.read_text())
    model["maintenance"]["os"]["select"] = {"nodes": "S[1]"}
    model["questions"]["nights"].update(horizon=1200, outages=[])
    (run,) = _run(model, "nights").time_studies[0].runs
    (task,) = run.tasks
    assert (_spans(task.phases)[-1], task.status) == ((1080, 1200), "done")
    assert run.plans[0].end.amount == 1200


def test_run_screen_uses_exact_loss_and_expands_a_selection_to_periods(tmp_path):
    job = ModelJob(
        "rollout",
        ROLLOUT,
        tmp_path / "rollout.run.json",
        names="nights",
        workers=1,
        time_outputs=netlab.TimeSelection(delivery=True, recovery=True),
    )
    run_jobs((job,))
    explorer = RunExplorer(read_run(job.output))
    expected = explorer.time_screen(limit=100)
    assert expected["chart"]["volume"]["exact"] == expected["lost"]["exact"] == "3600/1"
    assert (
        sum(Fraction(row["lost"]["exact"]) for row in expected["events"]["rows"])
        == 3600
    )
    assert expected["work"]["max_concurrent"] == 1
    task = next(one for one in expected["work"]["tasks"] if one["element"] == "S[2]")
    assert (task["lost"]["exact"], task["alone"]["exact"]) == ("3600/1", "0/1")
    export = explorer.time_screen(by="operation", limit=1, format="csv")
    header = (
        "Work,Action,Target,Campaigns,Row,Lost volume (Gb),Sole cause (Gb),"
        "Question,Time study,Run,Reducer,Scope,From (s),To (s),Horizon (s),"
        "Run status,complete,reason"
    )
    work_row = "os,work,node S[2],,participant,2880,0,nights,0,0,sum,run,0,172800,172800,complete,true,"
    assert export["csv"].splitlines() == [
        header,
        work_row,
        "os,drain,node S[2],,participant,720,0,nights,0,0,sum,run,0,172800,172800,complete,true,",
    ]
    work = explorer.time_screen(by="operation")["breakdown"]["rows"][0]["key"]
    participant = json.dumps(work)
    (shown,) = explorer.time_screen(by="operation", participant=participant)[
        "breakdown"
    ]["rows"]
    assert shown["key"] == work
    assert (shown["lost"]["exact"], shown["alone"]["exact"]) == ("2880/1", "0/1")
    export = explorer.time_screen(by="operation", participant=participant, format="csv")
    assert export["csv"].splitlines() == [header, work_row]
    assert expected["events"]["convergence"]
    assert [row["start"]["exact"] for row in expected["events"]["rows"]] == sorted(
        (row["start"]["exact"] for row in expected["events"]["rows"]), key=Fraction
    )
    # The active intervals are [0, 6000) and [86400, 87600). Each quiet
    # interval takes a twentieth of the total active width on the drawing.
    first_active = 6000
    active_width = first_active + (87600 - 86400)
    quiet_width = Fraction(active_width, 20)
    axis_width = active_width + 2 * quiet_width
    assert [
        tuple(Fraction(bound["exact"]) for bound in gap)
        for gap in expected["chart"]["quiet"]
    ] == [
        (first_active / axis_width, (first_active + quiet_width) / axis_width),
        ((axis_width - quiet_width) / axis_width, 1),
    ]
    focused = explorer.time_screen(at="1800", limit=1)
    assert focused["instant"]["at"]["exact"] == "1800/1"
    assert Fraction(focused["instant"]["position"]["exact"]) == 1800 / axis_width
    assert focused["instant"]["period"] == focused["events"]["offset"] > 0
    assert "1800/1" in {
        event["at"]["exact"] for event in focused["events"]["rows"][0]["events"]
    }
    assert focused["chart"] == expected["chart"]
    assert explorer.time_screen(at="1800", offset=0, limit=1)["events"]["offset"] == 0
    between = explorer.time_screen(at="3601/2", limit=1)
    assert between["instant"]["at"]["exact"] == "3601/2"
    assert (
        Fraction(between["instant"]["position"]["exact"])
        == Fraction(3601, 2) / axis_width
    )
    assert between["instant"]["period"] == focused["instant"]["period"]
    assert explorer.time_screen(at="1800", start="0", end="1")["instant"] is None
    with pytest.raises(ValueError, match="time covered by the run"):
        explorer.time_screen(at="-1")
    selected = explorer.time_screen(
        start="1801", end="1850", revision=expected["revision"]
    )
    assert (
        Fraction(selected["start"]["exact"])
        <= 1801
        < 1850
        <= Fraction(selected["end"]["exact"])
    )
    assert sum(
        Fraction(row["lost"]["exact"]) for row in selected["events"]["rows"]
    ) == Fraction(selected["chart"]["volume"]["exact"])


def test_case_screen_puts_health_and_work_on_the_axis_of_the_losses(tmp_path):
    # Nothing is lost, unhealthy, drained or under work on [6000, 86400) and after
    # 87600, so a drawing may shorten those two segments.
    job = ModelJob(
        "rollout",
        ROLLOUT,
        tmp_path / "rollout.run.json",
        names="nights",
        workers=1,
        time_outputs=netlab.TimeSelection(delivery=True),
    )
    run_jobs((job,))
    run = read_run(job.output)
    study = ScreenStudy.from_runs([run])
    (observation,) = study.rows[0].observations
    case = case_screen_view(
        study, ref=observation.ref.view(), load=lambda _: run, map=False
    )
    tracks = case["timeline"]["tracks"]
    assert [(item["period"], item["quiet"]) for item in tracks["segments"]] == [
        ("[0 s, 1 h 40 min)", False),
        ("[1 h 40 min, 1 d)", True),
        ("[1 d, 1 d 20 min)", False),
        ("[1 d 20 min, 2 d)", True),
    ]
    # 7200 s are drawn to scale, and each of the others as a twentieth of that.
    drawn = [item["drawn"] and item["drawn"]["exact"] for item in tracks["segments"]]
    assert drawn == [None, "360/1", None, "360/1"]
    assert [row["name"] for row in tracks["rows"]] == ["S[1]", "S[2]", "S[3]", "S[4]"]
    assert [(bar["kind"], bar["period"]) for bar in tracks["rows"][2]["bars"]] == [
        ("unhealthy", "[30 min, 1 h 30 min)"),
        ("held", "[31 min, 40 min)"),
        ("drained", "[40 min, 1 h 40 min)"),
        ("wait", "[0 s, 40 min)"),
        ("work", "[40 min, 45 min)"),
        ("down", "[45 min, 58 min)"),
        ("work", "[58 min, 1 h)"),
    ]
    assert tracks["rows"][2]["bars"][0]["text"] == (
        "silent on S[3], unhealthy: min_passing 0 of 1"
    )
    # S[2] waits until 1200, S[3] until 2400 and S[4] until 5400 for the place.
    (group,) = tracks["groups"]
    assert (group["name"], group["members"]) == ("os", 4)
    assert [(item["period"], item["text"]) for item in group["waits"]] == [
        (
            "[0 s, 1 h 30 min)",
            "1 to 3 wait: max_unavailable nodes of spines, 1 of 1 used",
        ),
        ("[1 h 30 min, 1 d)", "S[4] waits: windows"),
    ]
    # S[2] is down from 1500 to 2280, and S[3] is unhealthy from 1800.
    steps = {
        item["period"]: {kind: n for kind, n in item["counts"].items() if n}
        for item in group["steps"]
    }
    assert steps["[0 s, 5 min)"] == {"work": 1}
    assert steps["[25 min, 30 min)"] == {"down": 1}
    assert steps["[30 min, 38 min)"] == {"down": 1, "unhealthy": 1}
    assert steps["[40 min, 45 min)"] == {"work": 1, "unhealthy": 1, "drained": 1}
