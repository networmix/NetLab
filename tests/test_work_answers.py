"""What a time answer says about its deadline, its schedule and the time of its loss.

The rollout works on S[1] over [0, 1200), on S[2] over [1200, 2400), on S[3] over
[2400, 3600) and on S[4] the next night, over [86400, 87600). It loses 6 Gb/s on
[1800, 2400). The release installs 41 on R[1] over [0, 20) and on R[2] over
[80, 100), closes at 140 and takes both back over [140, 150).
"""

from fractions import Fraction
from pathlib import Path

import netlab_model as nm
import pytest
import yaml

import netlab
from netlab._screen_time import phase_reader, timeline_facts
from netlab._view_summary import (
    _question,
    _write_times,
    loss_time,
    time_run_lines,
)
from netlab._view_work import schedule_lines, schedule_view, work_view
from netlab.metrics.work import finish_metrics
from netlab.results import Quantity, TimeRun
from netlab.views import _exact, _time_text

pytest.importorskip("netlab_sim")

MODELS = Path(__file__).parent / "data/models"


def _answer(name, question, **changes):
    model = yaml.safe_load((MODELS / f"{name}.yaml").read_text())
    model["questions"][question].update(changes)
    outcome = netlab.run(nm.build_model(model), names=question, workers=1)[question]
    assert outcome.status == "answered", outcome.issues
    return outcome


@pytest.mark.parametrize(
    ("amount", "unit", "text"),
    [
        (0, "s", "0 s"),
        (540, "s", "540 s"),
        (600, "s", "10 min"),
        (87600, "s", "1 d 20 min"),
        (270000, "s", "3 d 3 h"),
        (Fraction(2700003, 10), "s", "3 d 3 h 0.3 s"),
        (3600 + Fraction(1, 3), "s", "about 1 h 0.333333333333 s"),
        (31050, "ms", "31050 ms"),
        (5400500, "ms", "1 h 30 min 0.5 s"),
    ],
)
def test_a_long_time_reads_in_days_hours_and_minutes(amount, unit, text):
    assert _time_text(Fraction(amount), unit) == text


@pytest.mark.parametrize(
    ("finish_by", "status", "late", "text"),
    [
        (87600, "in_time", 0, "finish_by 1 d 20 min: met, work ended just then"),
        (90000, "in_time", 0, "finish_by 1 d 1 h: met, work ended 40 min before"),
        (87000, "late", 600, "finish_by 1 d 10 min: missed, work ended 10 min late"),
    ],
)
def test_a_deadline_has_an_answer(finish_by, status, late, text):
    outcome = _answer("rollout", "nights", finish_by=finish_by)
    (study,) = outcome.time_studies
    (run,) = study.runs
    assert (run.finish.status, run.finish.late.amount) == (status, late)
    assert run.finish.end == Quantity(Fraction(87600), "s")
    (stated,) = outcome.answer.maintenance_finish()
    assert study.in_time == stated.in_time == (status == "in_time")
    question = _question(outcome, {})
    assert text in question["text"]
    (view,) = question["finish"]
    assert view["runs"][status] == 1
    assert "  " + text in time_run_lines(outcome, 0, 0)
    # The Case screen has it among the facts of the run.
    _, details = timeline_facts(run, phase_reader(outcome.answer.request.model))
    assert text in details
    assert finish_metrics(study).most_late == Quantity(Fraction(late), "s")


def test_work_that_does_not_fit_the_window_misses_the_deadline():
    # S[4] would begin at 86400.
    outcome = _answer("rollout", "nights", finish_by=80000, horizon=86400)
    assert outcome.time_studies[0].in_time == 0
    assert (
        "finish_by 22 h 13 min 20 s: missed, the work was not over when the run ended"
        in _question(outcome, {})["text"]
    )


def test_a_run_that_stopped_early_does_not_answer_for_its_deadline():
    # Without an order nothing decides which spine works first, and the run stops at 0.
    model = yaml.safe_load((MODELS / "rollout.yaml").read_text())
    del model["maintenance"]["os"]["order"]
    model["questions"]["nights"]["finish_by"] = 90000
    result = netlab.run(nm.build_model(model), names="nights", workers=1)
    text = _question(result["nights"], {})["text"]
    assert "finish_by 1 d 1 h: not known, the run stopped before it" in text


def test_a_closed_campaign_does_not_meet_the_deadline():
    # All its tasks are over at 150, but it did not do what it was for.
    outcome = _answer("release", "timed", finish_by=200)
    (study,) = outcome.time_studies
    (stated,) = outcome.answer.maintenance_finish()
    assert study.in_time == stated.in_time == 0
    assert (
        "finish_by 200 s: missed, a campaign was closed"
        in _question(outcome, {})["text"]
    )


def test_a_question_without_a_deadline_says_nothing_about_one():
    outcome = _answer("rollout", "nights")
    (study,) = outcome.time_studies
    assert study.in_time is None and study.runs[0].finish is None
    question = _question(outcome, {})
    assert question["finish"] == []
    assert not any("finish_by" in line for line in question["text"])
    with pytest.raises(ValueError, match="no finish_by"):
        finish_metrics(study)


def test_a_schedule_has_the_work_of_a_campaign_and_the_way_back():
    (run,) = _answer("release", "timed").time_studies[0].runs
    rows = [
        (
            row["plan"],
            [name for _, name in row["targets"]],
            row["start"] and row["start"]["exact"],
            row["end"] and row["end"]["exact"],
            row["cells"][5],
        )
        for row in schedule_view(run)
        if row["outcome"] == "done"
    ]
    assert rows == [
        ("install", ["R[1]"], "0/1", "20/1", "attrs.version=41"),
        ("install", ["R[2]"], "80/1", "100/1", "attrs.version=41"),
        ("undo", ["R[1]", "R[2]"], "140/1", "150/1", "attrs.version=40"),
    ]


def _event(at, node, kind, **more):
    element = {"task": ["swap", "nodes", node]}
    return {"instant": at, "element": element, "kind": f"task_{kind}", **more}


def _work(end, *events, status="deadline_exceeded"):
    run = {"status": status, "covered": [0, end], "horizon": end}
    run |= {"time_unit": "s", "rate_unit": "Gb/s"}
    counts = {"done": 0, "not_started": 0, "not_finished": 0, "end": None}
    row = {"run": run, "events": events, "tasks": [{"plan": "swap", **counts}]}
    return TimeRun(row | {"convergence": {}}, None)


LIMIT = {"reason": {"kind": "windows"}}


def test_each_start_of_the_same_work_has_a_row():
    # A is interrupted at 10 and starts again at 30. B goes back at 20 and never
    # starts again. The work on A ends together with the coverage.
    run = _work(
        50,
        _event(0, "A", "start"),
        _event(10, "A", "interrupt"),
        _event(10, "A", "wait", **LIMIT),
        _event(30, "A", "start"),
        _event(5, "B", "start"),
        _event(20, "B", "return", **LIMIT),
        _event(50, "B", "never_started", **LIMIT),
    )
    assert list(schedule_lines(schedule_view(run))) == [
        "  work  on  from  to                              waited for",
        "  swap  A   0 s   10 s  interrupted by a failure",
        "  swap  B   5 s   20 s  sent back to wait",
        "  swap  A   30 s  50 s                            windows 20 s",
        "  swap  B               not started               windows 30 s",
    ]


def test_targets_with_other_values_have_rows_of_their_own():
    # One tag of A reads like the tag and the version of B. C has the text 41.
    tag = "prod, attrs.version=2a"
    sets = {
        "A": {"attrs.tag": {"value": tag}},
        "B": {"attrs.tag": {"value": "prod"}, "attrs.version": {"value": "2a"}},
        "C": {"attrs.version": {"value": "41"}},
        "D": {"attrs.version": {"number": "41/1"}},
    }
    run = _work(
        10,
        *(_event(0, node, "start", set=values) for node, values in sets.items()),
        *(_event(10, node, "end") for node in sets),
    )
    rows = schedule_view(run)
    assert [(row["cells"][1], row["cells"][5]) for row in rows] == [
        ("A", 'attrs.tag="prod, attrs.version=2a"'),
        ("B", "attrs.tag=prod, attrs.version=2a"),
        ("C", 'attrs.version="41"'),
        ("D", "attrs.version=41"),
    ]
    assert [row["set"] for row in rows] == list(sets.values())


def test_the_median_of_a_time_is_not_rounded_to_the_deadline():
    # The work ends 0.2 s after a deadline of 270000 s.
    def item(*amounts):
        cells = [
            {"median": _exact(Fraction(amount), "s"), "text": f"{float(amount):.4g}"}
            for amount in amounts
        ]
        return {"metric": "maintenance.mean_end", "label": "l, s", "variants": cells}

    late = item(Fraction(1350001, 5), 183600)
    _write_times(late, "mean end of the work")
    assert [cell["text"] for cell in late["variants"]] == ["3 d 3 h 0.2 s", "2 d 3 h"]
    assert late["label"] == "mean end of the work"
    short = item(Fraction(1002, 10) + Fraction(1, 100))
    _write_times(short, "mean end of the work")
    assert short["variants"][0]["text"] == "100.21 s"
    whole = item(40)
    _write_times(whole, "mean end of the work")
    assert (whole["variants"][0]["text"], whole["label"]) == ("40", "l, s")


def _long(count):
    return _work(
        1000 * count,
        *(
            _event(1000 * (i + shift), f"R{i}", kind)
            for i in range(count)
            for shift, kind in enumerate(("start", "end"))
        ),
    )


def test_a_long_schedule_keeps_its_ends_and_counts_the_rest():
    # Each of 20 tasks takes 1000 s. The first eight and the last four are shown.
    rows = schedule_view(_long(20))
    lines = list(schedule_lines(rows))
    shown = [line.split()[1] for line in lines if " swap " in line]
    assert shown == [f"R{i}" for i in (*range(8), *range(16, 20))]
    assert lines[9] == "  8 more rows not shown, with 8 tasks"
    whole = list(schedule_lines(rows, whole=True))
    assert len(whole) == 21 and not any("not shown" in line for line in whole)
    assert not any("not shown" in line for line in schedule_lines(rows[:12]))
    assert len(work_view(_long(20))["schedule"]) == 20


def test_targets_that_worked_together_share_a_row():
    run = _work(
        10,
        *(
            _event(at, node, kind)
            for node in "ABCDE"
            for at, kind in ((0, "start"), (10, "end"))
        ),
    )
    (row,) = schedule_view(run)
    assert [name for _, name in row["targets"]] == list("ABCDE")
    assert "2 more" in row["cells"][1]


def _losing(downtime, delivery=None):
    run = {"status": "converged", "covered": [0, 100], "horizon": 100}
    run |= {"time_unit": "s", "rate_unit": "Gb/s"}
    row = {
        "run": run,
        "convergence": {"stable_from": 40},
        "loss": [
            {"period": [0, 100], "leaf": {"demand": d, "expansion": 0}, "volume": 30}
            for d in downtime
        ],
        "downtime": [
            {"period": [0, 100], "demand": demand, "duration": time}
            for demand, time in downtime.items()
        ],
    }
    if delivery is not None:
        row["delivery"] = [
            {
                "leaf": {"demand": demand, "expansion": 0},
                "interval": [start, stop],
                "offered": 5,
                "delivered": 5 - lost,
                "excused": 0,
                "loss": {"capacity": lost},
            }
            for demand, start, stop, lost in delivery
        ]
    return TimeRun(row, None)


@pytest.mark.parametrize(
    ("run", "text"),
    [
        (_losing({"a": 10}), "lost for 10 s"),
        (
            _losing({"a": 10, "b": 15}),
            "2 demands lost traffic, b the longest: 15 s",
        ),
        # a loses 3 on [10, 20) and b loses 2 on [15, 30): 5 on [15, 20).
        (
            _losing(
                {"a": 10, "b": 15},
                [("a", 0, 10, 0), ("a", 10, 20, 3), ("b", 15, 30, 2)],
            ),
            "lost for 20 s, at most 5 Gb/s",
        ),
        # The two losses do not touch, so the pause between them does not count.
        (
            _losing({"a": 10, "b": 15}, [("a", 10, 20, 3), ("b", 40, 55, 2)]),
            "lost for 25 s, at most 3 Gb/s",
        ),
    ],
)
def test_a_loss_says_how_long_it_took(run, text):
    assert loss_time(run)["text"] == text


def test_no_loss_has_no_time():
    assert loss_time(_losing({})) is None
