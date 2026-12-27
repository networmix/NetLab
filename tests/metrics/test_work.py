"""Readings of a plan and of a policy over the draws of a study, counted by hand.

Three draws are calm. Both tasks of ``swap`` run, on A over [0, 20) and on B, which
waits for A, over [20, 40). No group is unhealthy.

One draw is hard. A failure interrupts the work on A at 10. It waits for the rest
of the window, as B does from the start. Group A is unhealthy on [10, 50) and B on
[30, 60). Automation drains A on [20, 50).
"""

from dataclasses import replace
from fractions import Fraction

import pytest

from netlab._view_work import finish_view
from netlab.metrics.work import finish_metrics, health_metrics, maintenance_metrics
from netlab.results import Quantity, TimeRun, TimeStudy

LIMIT = {"reason": {"kind": "limits"}}


def _events(*steps, plan="swap"):
    return [
        {
            "instant": at,
            "position": position,
            "element": {"task": [plan, "nodes", node]},
            "kind": f"task_{kind}",
            **(LIMIT if kind == "wait" else {}),
        }
        for position, (at, node, kind) in enumerate(steps, 1)
    ]


def _plan(done, left, end, plan="swap"):
    counts = {"done": done, "not_started": left, "not_finished": 0}
    return {"plan": plan, **counts, "end": end}


def _groups(a=(), b=(), drained=(), policy="up"):
    return [
        {"group": [policy, "nodes", "A"], "broken": a, "drained": drained},
        {"group": [policy, "nodes", "B"], "broken": b, "drained": []},
    ]


def _broken(node, at, policy="up"):
    breach = {"bound": "min_up", "index": 0, "value": 0, "limit": 1}
    return {
        "instant": at,
        "position": 9,
        "element": {"group": [policy, "nodes", node]},
        "kind": "health_broken",
        "breaches": [breach],
    }


CALM = {
    "events": _events(
        (0, "A", "start"),
        (0, "B", "wait"),
        (20, "A", "end"),
        (20, "B", "start"),
        (40, "B", "end"),
    ),
    "tasks": [_plan(2, 0, 40)],
    "health": _groups(),
}
HARD = {
    "events": [
        *_events(
            (0, "A", "start"),
            (0, "B", "wait"),
            (10, "A", "interrupt"),
            (10, "A", "wait"),
            (100, "A", "never_started"),
            (100, "B", "never_started"),
        ),
        _broken("A", 10),
        _broken("B", 30),
    ],
    "tasks": [_plan(0, 2, None)],
    "health": _groups([[10, 50]], [[30, 60]], [[20, 50, 0]]),
}


def _study(*draws, covered=100, finish_by=None):
    run = {"status": "deadline_exceeded", "covered": [0, covered], "horizon": 100}
    run |= {"time_unit": "s", "rate_unit": "Gb/s"}
    runs = tuple(
        TimeRun(
            {"context": {"case": i}, "case": {"count": count}, "run": run, **row},
            None,
            _finish_by=finish_by,
        )
        for i, (count, row) in enumerate(draws)
    )
    return TimeStudy(1, 4, runs, None, None, None)


def _s(amount):
    return Quantity(Fraction(amount), "s")


def test_the_work_of_a_plan_weighs_every_draw():
    # A case without weight, such as the baseline, does not count.
    found = maintenance_metrics(_study((3, CALM), (1, HARD), (0, HARD)))
    assert (found.mean_done, found.mean_left) == (Fraction(3, 2), Fraction(1, 2))
    assert found.mean_interrupted == Fraction(1, 4)
    # B waits 20 s in three draws. In the last, A waits 90 s and B 100 s.
    assert found.mean_waited == _s(Fraction(3 * 20 + 190, 4))
    # The mean of only the draws that ended would favour the worse plan.
    assert found.mean_end is None
    assert found.reasons == {"mean_end": "Case 1 left 2 tasks of swap"}


def test_peak_work_counts_overlap_with_half_open_visits():
    overlap = {
        **CALM,
        "events": _events(
            (0, "A", "start"),
            (10, "B", "start"),
            (20, "A", "end"),
            (40, "B", "end"),
        ),
    }
    assert maintenance_metrics(_study((3, CALM), (1, HARD))).max_concurrent == 1
    assert maintenance_metrics(_study((3, CALM), (1, overlap))).max_concurrent == 2


def test_the_mean_end_needs_work_that_ended_in_every_draw():
    late = {**CALM, "tasks": [_plan(2, 0, 60)]}
    found = maintenance_metrics(_study((3, CALM), (1, late)))
    assert (found.mean_end, found.reasons) == (_s(45), {})
    # A plan of a campaign may get no work, for example when nothing goes back.
    idle = {**CALM, "events": [], "tasks": [_plan(0, 0, None)]}
    found = maintenance_metrics(_study((3, CALM), (1, idle)))
    assert found.mean_end is None
    assert found.reasons == {"mean_end": "Case 1 had no work of swap"}


def test_a_deadline_is_judged_over_every_draw():
    # The work ends at 40 in three draws and at 60 in one.
    late = {**CALM, "tasks": [_plan(2, 0, 60)]}
    found = finish_metrics(_study((3, CALM), (1, late), finish_by=50))
    assert (found.in_time, found.left) == (Fraction(3, 4), 0)
    assert (found.mean_late, found.most_late) == (_s(Fraction(10, 4)), _s(10))
    # Work that is left has no time, so the mean would favour the worse plan.
    found = finish_metrics(_study((3, CALM), (1, HARD), finish_by=30))
    assert (found.in_time, found.left) == (0, Fraction(1, 4))
    assert (found.mean_late, found.most_late) == (None, None)
    assert set(found.reasons.values()) == {"Case 1 left work"}


def test_the_line_of_a_deadline_counts_the_runs():
    late = {**CALM, "tasks": [_plan(2, 0, 60)]}
    view = finish_view(_study((2, CALM), (2, late), finish_by=50))
    assert view["text"] == "finish_by 50 s: met in 50.0% of runs, at most 10 s late"
    assert view["most_late"]["exact"] == "10/1"
    # At 100 work is left, 50 after the deadline, so 10 is not the most.
    view = finish_view(_study((2, CALM), (1, late), (1, HARD), finish_by=50))
    assert view["text"] == (
        "finish_by 50 s: met in 50.0% of runs, late in 1 of 3, "
        "the work was not over at the end in 1 of 3"
    )
    assert view["most_late"] is None


@pytest.mark.parametrize(
    ("met", "late", "stopped", "bounds", "text"),
    [
        (0, 0, 4, (0, 4), "not known"),
        (3, 0, 1, (3, 4), "met in at least 75.0% of runs"),
        (0, 3, 1, (0, 1), "met in at most 25.0% of runs, late in 1 of 2"),
        (1, 2, 1, (1, 2), "met in 25.0% to 50.0% of runs, late in 1 of 3"),
    ],
)
def test_a_run_that_stopped_before_the_deadline_bounds_the_share(
    met, late, stopped, bounds, text
):
    # Weights out of 4. The run that stops has work left at 20, before 50.
    tardy = {**CALM, "tasks": [_plan(2, 0, 60)]}
    draws = [(met, CALM), (late, tardy)]
    whole = _study(*(draw for draw in draws if draw[0]), finish_by=50)
    short = _study((stopped, HARD), covered=20, finish_by=50)
    study = replace(whole, runs=whole.runs + short.runs)
    low, high = (Fraction(part, 4) for part in bounds)
    assert study.in_time_bounds == (low, high)
    assert study.in_time is None
    view = finish_view(study)
    assert view["in_time"] is None
    share, _, _ = view["text"].removeprefix("finish_by 50 s: ").partition(", the run")
    if len(study.runs) > 1:
        assert share == text
        assert view["text"].endswith(
            f"the run stopped before it in 1 of {len(study.runs)}"
        )
    else:
        assert view["text"] == "finish_by 50 s: not known, the run stopped before it"


def test_a_finished_campaign_can_still_close_after_an_early_stop():
    course = {"campaign": "sw", "outcome": "finished", "finished": 40}
    row = {**CALM, "campaigns": [course]}
    (run,) = _study((1, row), covered=45, finish_by=50).runs
    assert run.finish.status == "stopped"
    (run,) = _study((1, row), covered=50, finish_by=50).runs
    assert run.finish.status == "in_time"
    closed = {**row, "campaigns": [{**course, "outcome": "closed"}]}
    (run,) = _study((1, closed), covered=45, finish_by=50).runs
    assert run.finish.status == "closed"


def test_time_in_which_groups_overlap_counts_once():
    found = health_metrics(_study((3, CALM), (1, HARD)))
    assert found.mean_broken == Fraction(1, 2)
    # [10, 50) and [30, 60) cover 50 s.
    assert found.mean_unhealthy == _s(Fraction(50, 4))
    assert found.mean_drained == _s(Fraction(30, 4))


def test_several_plans_or_policies_need_a_name():
    row = {
        "events": [
            *HARD["events"],
            *_events((0, "A", "start"), (5, "A", "end"), plan="fix"),
            _broken("A", 0, policy="fast"),
        ],
        "tasks": [*HARD["tasks"], _plan(1, 0, 5, plan="fix")],
        "health": [*HARD["health"], *_groups([[0, 5]], policy="fast")],
    }
    study = _study((1, row))
    with pytest.raises(ValueError, match="Name one maintenance plan .*: swap, fix"):
        maintenance_metrics(study)
    with pytest.raises(ValueError, match="no health policy 'x', only up, fast"):
        health_metrics(study, "x")
    assert maintenance_metrics(study, "fix").mean_end == _s(5)
    assert maintenance_metrics(study, "fix").mean_interrupted == 0
    assert health_metrics(study, "fast").mean_unhealthy == _s(5)
    assert health_metrics(study, "up").mean_unhealthy == _s(50)


@pytest.mark.parametrize("read", [maintenance_metrics, health_metrics])
def test_a_study_that_cannot_be_judged_says_why(read):
    with pytest.raises(ValueError, match="covers only part"):
        read(_study((1, CALM), covered=90))
    with pytest.raises(ValueError, match="no positive case weight"):
        read(_study((0, CALM)))
    with pytest.raises(ValueError, match="The question has no (maint|health)"):
        read(_study((1, {"events": []})))
