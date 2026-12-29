"""The line `netlab run` prints for an answered loss_over_time question."""

from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import netlab_model as nm
import pytest
import yaml

from netlab import TimeSelection, answer_readings, run
from netlab._screen_run import time_run_view
from netlab._view_summary import loss_text, time_run_lines, timed_excused
from netlab.results import TimeRun
from netlab.views import _number, outcome_view, summary_view
from tests.record_samples import answer_text

frontend = pytest.importorskip("netlab_sim.frontend")

MODELS = Path(__file__).parent / "data/models"
ASKED = "questions/timed"
EVERY = {"links": "**", "any": "all"}


def answered(name, changes, **options):
    """Answer `timed` in a fixture after replacing the values at some paths."""
    document = yaml.safe_load((MODELS / f"{name}.yaml").read_text())
    for path, value in changes.items():
        *parents, key = path.split("/")
        place = document
        for parent in parents:
            place = place[parent]
        place[key] = value
        if value is None:
            del place[key]
    result = run(nm.build_model(document), names="timed", workers=1, **options)
    assert result["timed"].status == "answered", result["timed"].issues
    return result


def line(name, changes):
    text, *work = answer_text(answered(name, changes), "timed")
    work = [row for row in work if not row.startswith("lost for ")]
    # Only this model has maintenance, which the lines below the loss describe.
    assert bool(work) == (name == "gated_upgrade")
    return text.partition(" [draw seeds: ")[0]


def always(mean):
    return {"mean": mean, "distribution": "constant"}


# ab is down from 1 s to 2 s and from 3 s to the horizon. bc carries nothing.
FAULTS = {
    "failures": None,
    f"{ASKED}/failures": None,
    f"{ASKED}/random_failures": {"links": "**"},
    "rules": [
        {
            "links": "**",
            "set": {"time_to_failure": always(1), "time_to_repair": always(1)},
        }
    ],
}
MISSING = {"questions/operating/questions/one-more/forwarding": {"table": "missing"}}
# One node is drained at a time while every link is down from 10 s to 20 s.
ONE_TASK = {
    "maintenance/upgrade/gate": None,
    "failures/every": EVERY,
    f"{ASKED}/maintenance": {"upgrade": {"any": 1}},
    f"{ASKED}/outages": [{"failures": "every", "start": 10, "end": 20}],
}
DROPS = {
    "failures/all": EVERY | {"effect": "drop"},
    f"{ASKED}/failures": ["cut", "all"],
}
TWO_FAILURES = {
    "failures/all": EVERY,
    "failures/node": {"nodes": "B"},
    f"{ASKED}/failures": ["all", "node"],
}


@pytest.mark.parametrize(
    ("name", "changes", "expected"),
    [
        # 2 Gb/s is lost from 1 s to 3 s.
        ("timed_outage", {}, "lost 4 Gb, stable from 3 s"),
        # Half of 10 Gb/s is lost until the new route at 50 ms.
        ("timed_loads", {}, "lost 250 Mb, stable from 50 ms"),
        (
            "timed_loads",
            {f"{ASKED}/horizon": 40},
            "lost 200 Mb by 40 ms, no stable interval",
        ),
        # Every link drops 10 Gb/s for 100 ms. Without mitigation_time nobody reacts.
        (
            "timed_loads",
            DROPS,
            "lost 1000 Mb, stable from 0 ms (worst: case 1 under all, "
            "link A-B drop, link A-C drop, link B-D drop and 1 more)",
        ),
        # Traffic is excused, not lost, when its source is down.
        ("timed_loads", {"failures/cut": {"nodes": "A"}}, "no loss"),
        # Each draw cuts ab or bc. Only ab carries the 2 Gb/s.
        (
            "drawn_time",
            {},
            "lost 8 Gb, stable from 0 s (worst: case 1, link ab down)",
        ),
        ("drawn_time", {f"{ASKED}/iterations": 0}, "no answer: 0 draws"),
        (
            "drawn_time",
            FAULTS,
            "lost 4 Gb, stable from 3 s "
            "(worst: case 0 draw 0, link ab down, link bc down)",
        ),
        ("gated_upgrade", {}, "no loss"),
        ("gated_upgrade", MISSING, "no answer: nothing covered, gate_refused"),
        # 8 Gb/s has no path for 10 s, whichever node is drained.
        (
            "gated_upgrade",
            ONE_TASK,
            "lost 80 Gb, stable from 60 s (worst: case 0 during upgrade of B, "
            "link A-B down, link A-C down, link A-E down and 3 more)",
        ),
    ],
)
def test_loss_line(name, changes, expected):
    assert line(name, changes) == expected


@pytest.mark.parametrize(
    ("name", "changes", "text"),
    [
        # One demand loses all of its rate, or half in timed_loads, so the time is
        # the volume above over 2, 5, 5, 10, 2, 2 and 8 Gb/s.
        ("timed_outage", {}, "lost for 2 s"),
        ("timed_loads", {}, "lost for 50 ms"),
        ("timed_loads", {f"{ASKED}/horizon": 40}, "lost for 40 ms"),
        ("timed_loads", DROPS, "lost for 100 ms"),
        ("drawn_time", {}, "lost for 4 s"),
        ("drawn_time", FAULTS, "lost for 2 s"),
        ("gated_upgrade", ONE_TASK, "lost for 10 s"),
    ],
)
def test_the_time_of_a_loss_stands_below_it(name, changes, text):
    assert answer_text(answered(name, changes), "timed")[1] == text


def test_a_time_run_does_not_deny_its_planned_maintenance():
    # Three nodes are drained in turn, and no failure set applies.
    upgrade = answered("gated_upgrade", {})["timed"]
    assert time_run_lines(upgrade, 0, 0)[0] == "timed case 0"
    one = answered("gated_upgrade", ONE_TASK)["timed"]
    assert time_run_lines(one, 0, 0)[0] == "timed case 0 during upgrade of B"


@pytest.mark.parametrize(
    ("budget", "changes", "where", "known"),
    [
        (6, {}, "", []),
        # The larger loss of all links is complete after nine events.
        (
            9,
            TWO_FAILURES,
            " (1 of 2 runs incomplete, first: case 1 under node, node B down)",
            [
                "the worst run lost at least 1000 Mb (case 1 under all, "
                "link A-B down, link A-C down, link B-D down and 1 more)"
            ],
        ),
    ],
)
def test_an_incomplete_run_leaves_no_answer(monkeypatch, budget, changes, where, known):
    solve = frontend.run
    monkeypatch.setattr(
        frontend, "run", lambda *a, **options: solve(*a, event_budget=budget, **options)
    )
    text = "no answer: lost 250 Mb by 50 of 100 ms, then budget_exceeded"
    result = answered("timed_loads", changes)
    lines = [text + where, "lost for 50 ms until then", *known]
    assert answer_text(result, "timed") == lines
    (question,) = summary_view(result)["questions"]
    largest = question["largest_loss"]
    assert largest["bound"] == "at_least" and not largest["complete"]
    assert largest["known"] == len(known) and largest["total"] == len(known) + 1
    assert largest["value"]["approx"] == (1000 if known else 250)
    assert largest["reason"] == "1 stopped at 50 of 100 ms (budget_exceeded)"
    view = outcome_view(result["timed"], detail=True)
    study, run = view["shown_run"].values()
    assert not view["time_studies"][study]["runs"][run]["complete"]


@pytest.mark.parametrize(
    ("name", "changes", "shown", "by_study"),
    [
        # Run 0 of a failure study is its control run.
        ("timed_loads", {}, (0, 1), [1]),
        ("timed_loads", DROPS, (1, 1), [1, 1]),
        ("drawn_time", {}, (0, 1), [1]),
        # Without draws only the control run is left to open.
        ("drawn_time", {f"{ASKED}/iterations": 0}, (0, 0), [0]),
        ("gated_upgrade", ONE_TASK, (0, 0), [0, 0, 0]),
    ],
)
def test_the_workspace_opens_the_run_of_the_loss_line(name, changes, shown, by_study):
    result = answered(name, changes)
    view = outcome_view(result["timed"], detail=True)
    (question,) = summary_view(result)["questions"]
    if question["shown"] is not None:
        ref = question["shown"]["ref"]
        assert (ref["study_index"], ref["run_index"]) == shown
    assert tuple(view["shown_run"].values()) == shown
    assert [study["shown_run"] for study in view["time_studies"]] == [
        {"study_index": study, "run_index": run} for study, run in enumerate(by_study)
    ]


@pytest.mark.parametrize(
    ("status", "end", "volume", "expected"),
    [
        ("incomplete_baseline", 0, 0, "nothing covered, incomplete_baseline"),
        ("gate_refused", 60, 0, "no loss by 60 of 200 s, then gate_refused"),
    ],
)
def test_a_stopped_run_says_what_it_covered(status, end, volume, expected):
    run = {"status": status, "horizon": 200, "covered": [0, end]}
    row = {"run": run | {"rate_unit": "Gb/s", "time_unit": "s"}, "convergence": {}}
    loss = [{"period": [0, end], "volume": volume}]
    assert loss_text(TimeRun(row | {"loss": loss}, None)) == expected


def test_rounding_is_visible():
    for value, text in (
        (Fraction(0), "0"),
        (Fraction(3640), "3640"),
        (Fraction(183, 2), "91.5"),
        (Fraction(123456789012), "123456789012"),
        (Fraction(1234567890123), "about 1.23456789012e+12"),
        (Fraction(1, 3), "about 0.333333333333"),
        (Fraction(2 * 10**308), "2e+308"),
        (Fraction(1, 10**400), "1e-400"),
    ):
        assert _number(value) == text


@pytest.mark.parametrize(
    ("name", "changes", "covers", "loses", "stable", "complete", "words"),
    [
        ("timed_loads", {}, True, True, True, True, ", stable from"),
        (
            "timed_loads",
            {f"{ASKED}/horizon": 40},
            True,
            True,
            False,
            True,
            "no stable interval",
        ),
        (
            "timed_loads",
            {f"{ASKED}/failures": None},
            True,
            False,
            True,
            True,
            "no loss",
        ),
    ],
)
def test_each_statement_of_the_line_has_a_field(
    name, changes, covers, loses, stable, complete, words
):
    (question,) = summary_view(answered(name, changes))["questions"]
    shown = question["shown"]
    assert (shown["covers_time"], shown["loses_traffic"]) == (covers, loses)
    assert (shown["stable"], shown["complete"]) == (stable, complete)
    assert words in question["text"][0]


def test_the_line_of_several_runs_states_its_role_and_causes():
    (question,) = summary_view(answered("timed_loads", TWO_FAILURES))["questions"]
    shown, text = question["shown"], question["text"][0]
    assert shown["role"] == "worst" and "(worst: case " in text
    assert ", ".join(shown["causes"]) in text
    refused = answered("gated_upgrade", MISSING)
    (question,) = summary_view(refused)["questions"]
    shown = question["shown"]
    assert (shown["covers_time"], shown["complete"]) == (False, False)
    assert shown["role"] == "first_incomplete"
    assert question["text"][0].startswith("no answer: nothing covered")
    (question,) = summary_view(answered("gated_upgrade", ONE_TASK))["questions"]
    shown, text = question["shown"], question["text"][0]
    assert (len(shown["causes"]), shown["causes_omitted"]) == (3, 3)
    assert f"{', '.join(shown['causes'])} and 3 more)" in text


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"demands/d/rate": 0}, "no traffic offered"),
        ({"failures/cut": {"nodes": "A"}}, "no loss · 1000 Mb excused (all traffic)"),
        ({f"{ASKED}/failures": None}, "no loss"),
        # Only one of the two runs has all of its traffic excused.
        (
            {
                "network/links/A-C/metric": 5,
                "failures/a": {"nodes": "A"},
                "failures/spare": {"links": "A-C"},
                f"{ASKED}/failures": ["a", "spare"],
            },
            "no loss · most excused 1000 Mb (case 1 under a, node A down)",
        ),
        (
            {
                "failures/a": {"nodes": "A"},
                "failures/b": {"nodes": "D"},
                f"{ASKED}/failures": ["a", "b"],
            },
            "no loss · most excused 1000 Mb (all traffic, case 1 under a, node A down)",
        ),
    ],
)
def test_no_loss_says_whether_traffic_was_offered(changes, expected):
    result = answered("timed_loads", changes, time_outputs=TimeSelection(delivery=True))
    assert answer_text(result, "timed") == [expected]


def test_an_incomplete_run_can_excuse_all_traffic_without_repeating_the_reading(
    monkeypatch,
):
    solve = frontend.run
    monkeypatch.setattr(
        frontend, "run", lambda *a, **options: solve(*a, event_budget=9, **options)
    )
    result = answered(
        "timed_loads",
        {"failures/a": {"nodes": "A"}, f"{ASKED}/failures": ["a", "cut"]},
        time_outputs=TimeSelection(delivery=True),
    )
    text = answer_text(result, "timed")[0]
    assert text.startswith("no answer: no loss by 50 of 100 ms, then budget_exceeded")
    assert (
        "most excused at least 500 Mb (all traffic, case 1 under a, node A down)"
        in text
    )
    assert text.count("excused") == 1


def test_time_excused_volume_comes_from_a_different_run_than_the_largest_loss():
    result = answered(
        "timed_loads",
        {"failures/source": {"nodes": "A"}, f"{ASKED}/failures": ["cut", "source"]},
        time_outputs=TimeSelection(delivery=True),
    )
    (question,) = summary_view(result)["questions"]
    excused = question["largest_excused"]
    assert question["largest_loss"]["ref"]["study"] == "cut"
    assert excused["ref"]["study"] == "source"
    assert excused["bound"] == "exact"
    assert excused["value"]["exact"] == "1000/1"
    assert excused["value"]["unit"] == ["Gb/s", "ms"]
    worst, reading = answer_readings(result["timed"])
    assert worst["study"] == "cut"
    assert (reading["basis"], reading["study"]) == ("most_excused", "source")
    assert reading["values"]["excused_volume"] == {**excused["value"], "bound": "exact"}
    assert "lost 250 Mb" in question["text"][0]
    assert (
        "most excused 1000 Mb (case 1 under source, node A down)" in question["text"][0]
    )


def test_recorded_excused_volume_uses_time_and_ignores_control_runs():
    run = {
        "status": "gate_refused",
        "horizon": 100,
        "covered": [0, 60],
        "rate_unit": "Gb/s",
        "time_unit": "ms",
    }
    delivery = [
        {"interval": [0, 10], "excused": "5/2"},
        {"interval": [10, 60], "excused": "3/2"},
    ]
    measured = TimeRun({"run": run, "case": {"count": 1}, "delivery": delivery}, None)
    control = TimeRun(
        {
            "run": run,
            "case": {"count": 0},
            "delivery": [{"interval": [0, 60], "excused": 100}],
        },
        None,
    )
    missing = TimeRun({"run": run, "case": {"count": 1}}, None)
    (chosen, volume, bound) = timed_excused([control, missing, measured])
    assert chosen is measured
    assert (volume.amount, volume.unit, bound) == (100, ("Gb/s", "ms"), "at_least")
    assert missing.excused_volume is None


def as_record(result):
    """The run as the Run page reads it, which asks for the revision of its file."""
    return replace(result, _record={"content_sha256": "0" * 64})


def test_the_page_of_a_run_reads_the_excused_volume_of_its_interval():
    source = {"failures/source": {"nodes": "A"}, f"{ASKED}/failures": "source"}
    result = as_record(
        answered("timed_loads", source, time_outputs=TimeSelection(delivery=True))
    )

    def excused(run=1, **chosen):
        view = time_run_view(result, question="timed", run=run, **chosen)
        return view["excused_reading"]

    whole = excused()
    assert (whole["value"]["exact"], whole["complete"]) == ("1000/1", True)
    begin, end = (at.amount for at in result["timed"].time_studies[0].runs[1].covered)
    middle = (begin + end) / 2
    first = excused(start=nm.fraction_text(begin), end=nm.fraction_text(middle))
    second = excused(start=nm.fraction_text(middle), end=nm.fraction_text(end))
    assert first["value"]["exact"] == second["value"]["exact"] == "500/1"
    # No figure for a run that excuses nothing, for the losses of one demand alone, and
    # for a run without recorded delivery.
    assert excused(run=0) is None
    assert excused(by="demand", participant='"d"') is None
    result = as_record(answered("timed_loads", source))
    assert excused() is None


def test_the_page_of_a_stopped_run_gives_the_excused_volume_as_a_lower_bound(
    monkeypatch,
):
    solve = frontend.run
    monkeypatch.setattr(
        frontend, "run", lambda *a, **options: solve(*a, event_budget=9, **options)
    )
    result = answered(
        "timed_loads",
        {"failures/a": {"nodes": "A"}, f"{ASKED}/failures": "a"},
        time_outputs=TimeSelection(delivery=True),
    )
    view = time_run_view(as_record(result), question="timed", run=1)
    reading = view["excused_reading"]
    assert not view["complete"]
    assert (reading["value"]["exact"], reading["bound"]) == ("500/1", "at_least")
