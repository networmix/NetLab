"""What a failure and a list of failures say when a run stopped or recorded less."""

from fractions import Fraction

import pytest
import yaml

from netlab import ModelJob, TimeSelection
from netlab._failure_compare import compared_failures
from netlab._failure_list import gather, reading_view
from netlab.jobs import _publish, _run_job
from netlab.views import RunExplorer

frontend = pytest.importorskip("netlab_sim.frontend")

# A sends 6 to C and B sends 5 to D. Routes follow a failure after 50 ms, and at 150 ms
# the link B – C fails in every run.
_MODEL = """
units: {rate: Gb/s, time: ms, resolution: 0.0009765625}
network:
  nodes: {A: {}, B: {}, C: {}, D: {}}
  links:
    ab: {ends: [A, B], capacity: 10}
    bc: {ends: [B, C], capacity: 10}
    cd: {ends: [C, D], capacity: 10}
    da: {ends: [D, A], capacity: 6}
    ac: {ends: [A, C], capacity: 4, metric: 3}
domains:
  net: {nodes: "**", forwarding: {routing: shortest_paths, admission: none}, spf_delay: 20}
rules:
  - {nodes: "**", set: {detection_time: 10, fib_update_time: 20, local_repair: false}}
demands:
  gold: {source: A, destination: C, rate: 6}
  silver: {source: B, destination: D, rate: 5}
failures:
  cut: {links: "**", any: 1}
  hub: {links: bc}
  one: {links: ab}
  two: {links: cd}
questions:
  timed:
    type: loss_over_time
    demands: "**"
    failures: cut
    horizon: 300
    outages: [{failures: hub, start: 150}]
"""
_KEPT = TimeSelection(delivery=True, recovery=True)


@pytest.fixture
def solve(tmp_path, monkeypatch):
    """Publish a model, with runs that stop after ``budget`` events."""

    def solved(
        budget=None, kept=_KEPT, quiet=False, demands=None, works=None, **questions
    ):
        model = yaml.safe_load(_MODEL) | ({"maintenance": works} if works else {})
        model["demands"] |= demands or {}
        model["questions"] = questions or model["questions"]
        if quiet:
            for demand in model["demands"].values():
                demand["rate"] = 0
        if budget is not None:
            whole = frontend.run
            monkeypatch.setattr(
                frontend,
                "run",
                lambda *args, **more: whole(*args, event_budget=budget, **more),
            )
        path = tmp_path / f"{budget}.run.json"
        job = ModelJob("late", model, path, workers=1, time_outputs=kept)
        run = _publish(job, _run_job(job))
        monkeypatch.undo()
        return run

    return solved


def _timed(horizon=200):
    return {
        "type": "loss_over_time",
        "demands": "**",
        "failures": "cut",
        "horizon": horizon,
    }


def _parts(run, name):
    (listed,) = gather(run)
    return {
        " ".join(cause["element"]["link"] for cause in one.causes): reading_view(part)
        for one in listed.rows
        if (part := one.part(name)) is not None
    }


def _said(view):
    gap = view["gap"]
    value = view["value"] and view["value"]["approx"]
    return value, view["bound"], gap and gap["kind"]


def test_a_run_to_the_end_measures_each_time_from_its_event(solve):
    run = solve()
    times = {one["value"]["approx"] for one in _parts(run, "convergence").values()}
    # The last routes come to rest at 200 ms, which is 50 ms after the second event.
    assert times == {50}
    assert {_said(one)[1:] for one in _parts(run, "peak").values()} == {("exact", None)}


def test_a_stopped_run_bounds_its_readings_from_below(solve):
    run = solve(14)
    (listed,) = gather(run)
    assert {one.timed.end for one in listed.rows} == {150}
    during, after = _parts(run, "during"), _parts(run, "after")
    assert set(map(_said, after.values())) == {(None, None, "stopped")}
    # One of the runs lost nothing until then, and that is no loss of 0.
    assert sorted(map(str, map(_said, during.values()))) == [
        "(0.5, 'at_least', 'stopped')"
    ] * 4 + ["(None, None, 'stopped')"]
    # Routes changed last at 50 ms, not at the end of the run.
    times = [_said(one) for one in _parts(run, "convergence").values()]
    assert max(value or 0 for value, *_ in times) == 50
    explorer = RunExplorer(run)
    position = next(
        one.position for one in listed.rows if one.timed.convergence.value is not None
    )
    screen = explorer.time_screen(question="timed", run=position)
    latest = screen["events"]["rows"][-1]
    at = latest["start"]["exact"].removesuffix("/1")
    case = explorer.failure("timed", run=position, at=at)["row"]["readings"]
    reading = latest["duration_reading"]
    assert case["convergence"]["value"] == reading["value"]
    assert reading["value"]["approx"] == 50
    assert case["convergence"]["bound"] == reading["bound"] == "at_least"
    assert case["convergence"]["gap"]["kind"] == reading["gaps"][0]["kind"] == "stopped"


def test_a_run_whose_window_is_too_short_says_so(solve):
    run = solve(timed=_timed(horizon=40))
    lost = {_said(one) for one in _parts(run, "during").values()}
    assert (0.5, "at_least", "not_reached") in lost
    assert {_said(one) for one in _parts(run, "after").values()} >= {
        (None, None, "not_reached")
    }


def test_a_loss_that_nobody_recorded_and_no_traffic_are_not_zero(solve):
    static = {"type": "placement", "demands": "**", "failures": "cut"}
    bare = solve(kept=TimeSelection(recovery=True), timed=_timed())
    for name in ("after", "during"):
        assert set(map(_said, _parts(bare, name).values())) == {
            (None, None, "not_recorded")
        }
    quiet = solve(quiet=True, static=static, timed=_timed())
    for name in ("after", "simulated", "peak"):
        assert set(map(_said, _parts(quiet, name).values())) == {
            (None, None, "no_traffic")
        }
    moved = {_said(one)[2] for one in _parts(quiet, "during").values()}
    assert moved == {"no_traffic", "no_change"}


def test_a_failure_without_a_run_leaves_only_the_readings_over_time_open(solve):
    static = {"type": "placement", "demands": "**", "failures": "cut"}
    run = solve(static=static, timed=_timed() | {"failures": "hub"})
    (listed,) = gather(run)
    assert listed.time_questions == ["timed"]
    kinds = {
        name: sorted(str(_said(one)[2]) for one in _parts(run, name).values())
        for name in ("after", "during", "convergence")
    }
    assert kinds["after"] == ["None"] * 5
    assert kinds["during"] == kinds["convergence"] == ["None"] + ["not_run"] * 4
    assert {type(one.part("after").value) for one in listed.rows} == {Fraction}


def test_a_list_of_which_a_part_was_followed_has_bounds_and_counts(solve):
    view = RunExplorer(solve(12, timed=_timed())).failures()
    summary = view["lists"][0]["summary"]
    after, during = summary["after"], summary["during"]
    # Nothing is lost in the only run that went to its end, and four stopped.
    assert (after["value"], after["bound"]) == (None, None)
    assert (after["known"], after["total"], after["losing"]) == (1, 5, 0)
    assert (during["value"]["approx"], during["bound"]) == (0.5, "at_least")
    assert (during["known"], during["total"], during["losing"]) == (0, 4, 4)
    assert summary["convergence"]["value"] is None
    rows = {row["case"]: row["readings"] for row in view["list"]["rows"]}
    assert {str(_said(one["after"])) for one in rows.values()} == {
        "(0.0, 'exact', None)",
        "(None, None, 'stopped')",
    }


def test_the_rows_that_are_not_shown_say_what_is_unknown_of_them(solve):
    bare = solve(kept=TimeSelection(recovery=True), timed=_timed())
    rest = RunExplorer(bare).failures(limit=2)["list"]["rest"]
    assert (rest["value"], rest["known"], rest["total"]) == (None, 0, 3)
    assert [gap["kind"] for gap in rest["gaps"]] == ["not_recorded"]


def test_an_unknown_loss_stands_before_none_and_after_those_that_are_known(solve):
    run = solve(12, timed=_timed())
    rows = RunExplorer(run).failures()["list"]["rows"]
    after = [_said(row["readings"]["after"])[2] for row in rows]
    assert after == ["stopped"] * 4 + [None]
    assert rows[-1]["readings"]["after"]["value"]["approx"] == 0


def test_the_lost_volume_of_a_stopped_run_is_a_bound(solve):
    view = RunExplorer(solve(18)).failures()
    runs = view["course_runs"]
    said = {
        row["run"]: (row["lost"]["approx"], _said(row["reading"])[1:])
        for row in runs["rows"]
    }
    assert said[3] == (1525, ("exact", None))
    assert said[5] == (375, ("at_least", "stopped"))
    # The greatest of them went to its end, and still others can have lost more.
    assert (runs["lost"]["bound"], runs["lost"]["known"]) == ("at_least", 1)
    whole = RunExplorer(solve()).failures()["course_runs"]
    assert (whole["lost"]["bound"], whole["rows"][0]["run"]) == ("exact", 5)


def test_a_comparison_says_what_the_second_run_knows_and_whose_window_is_short(solve):
    whole, short = solve(timed=_timed()), solve(12, timed=_timed())
    (listed,) = compared_failures(whole, short)["lists"]
    assert listed["reason"] == "incomplete time window"
    assert listed["stopped"] == {"before": 0, "after": 4}
    theirs = listed["theirs"]
    assert (theirs["after"]["value"], theirs["after"]["known"]) == (None, 1)
    assert theirs["during"]["bound"] == "at_least"
    kinds = {_said(row["their_after"])[2] for row in listed["rows"] if row["case"]}
    assert kinds == {None, "stopped"}


def _outages(*events, horizon=400):
    return {
        "type": "loss_over_time",
        "demands": "**",
        "horizon": horizon,
        "outages": [{"failures": name, "start": at} for name, at in events],
    }


def test_a_case_is_compared_with_the_same_moment_without_its_failure(solve):
    run = solve()
    explorer = RunExplorer(run)
    listed = explorer.failures(question="timed")["list"]
    assert listed["healthy"]["held"] == "outages"
    case = listed["rows"][0]["case"]
    # The outage at 150 ms is no part of this failure, and nothing is lost before it.
    first = explorer.failure("timed", run=case, at="0")
    assert (first["reference"]["kind"], first["reference"]["loss"]["share"]) == (
        "control",
        0,
    )
    assert first["reference"]["course"] == [{"start": 0, "end": 150, "share": 0}]
    # The run without failures has that outage too, and is read at the same times.
    second = explorer.failure("timed", run=case, at="150")["reference"]
    assert (second["kind"], second["until"]) == ("outages", None)
    exact = Fraction(second["reading"]["value"]["exact"])
    assert float(exact) == second["loss"]["share"] > 0
    control = next(one for one in run["timed"].time_studies[0].runs if one.control)
    said = {
        row.start.amount: float(
            sum(one.amount for one in row.loss.values()) / row.offered.amount
        )
        for row in control.traffic
        if row.start.amount >= 150
    }
    assert {one["start"]: one["share"] for one in second["course"]} == said
    moment = explorer.failure_moment("timed", run=case, at="after", event="150")
    assert moment["reference"] == "outages"


def test_the_state_before_an_event_holds_until_something_else_changes(solve):
    def swap(name, first):
        left, right = (0.75, 0.25) if first else (0.25, 0.75)
        ends = {"source": "A", "destination": "B"} if first else {}
        return {
            "source": "C",
            "destination": "D",
            **ends,
            "rate": 4,
            "scale": {"values": [left, right], "every": 200},
        }

    def reference(at, *outages, **more):
        explorer = RunExplorer(solve(edge=_outages(*outages), **more))
        return explorer, explorer.failure("edge", run=0, at=str(at))["reference"]

    # The total of the traffic stays the same at 200 ms, but not what each demand offers.
    traffic = {"left": swap("left", True), "right": swap("right", False)}
    explorer, found = reference(100, ("one", 100), demands=traffic)
    assert (found["kind"], found["loss"]) == ("before", None)
    assert found["until"] == {"at": 200, "kind": "changed"}
    assert found["course"] == [{"start": 100, "end": 200, "share": 0}]
    for at, known in (("199", True), ("200", False)):
        moment = explorer.failure_moment("edge", run=0, at=at, leaf=["left", 0])
        assert (moment["demands"]["chosen"]["healthy"] is not None) == known
    # Another link fails while the routes still follow the first.
    explorer, found = reference(100, ("one", 100), ("two", 130))
    assert found["loss"] is None  # At the end of this part nobody knows it.
    after = explorer.failure_moment(
        "edge", run=0, at="after", event="100", leaf=["gold", 0]
    )
    assert after["demands"]["chosen"]["healthy"] is None
    assert found["until"] == {"at": 130, "kind": "changed"}
    assert [one["end"] for one in found["course"]] == [130]
    _, found = reference(150, ("one", 100), ("two", 150))
    assert (found["until"]["kind"], found["course"]) == ("not_at_rest", [])


def test_a_moment_reads_the_run_without_the_failure_at_the_same_time(solve):
    # The outage begins at 5 ms, and its routes are at rest at 55 ms.
    early = _timed(120) | {"outages": [{"failures": "hub", "start": 5}]}
    run = solve(timed=early)
    explorer = RunExplorer(run)
    control = next(one for one in run["timed"].time_studies[0].runs if one.control)
    case = explorer.failures(question="timed")["list"]["rows"][0]["case"]
    seen = set()
    for at in (4, 5, 54, 55, 70):
        for row in control.delivery:
            start, end = (one.amount for one in row.interval)
            if not start <= at < end:
                continue
            leaf = [row.demand, row.expansion]
            moment = explorer.failure_moment("timed", run=case, at=str(at), leaf=leaf)
            assert moment["demands"]["chosen"]["healthy"] == row.delivered.amount
            seen.add((row.demand, row.delivered.amount))
    # The outage and then its new routes changed what the demands receive.
    assert len(seen) > len({demand for demand, _ in seen})


def test_the_loss_of_a_list_without_failures_is_that_at_the_time_of_each_row(solve):
    run = solve()
    summary = RunExplorer(run).failures(question="timed")["lists"][0]["summary"]
    control = next(one for one in run["timed"].time_studies[0].runs if one.control)
    last = control.traffic[-1]
    share = float(sum(one.amount for one in last.loss.values()) / last.offered.amount)
    assert summary["after"]["base"]["approx"] == pytest.approx(share) and share > 0
    # The greatest losses of the rows come at different times, so no one number holds.
    assert summary["during"]["base"] is None


def test_recovery_counts_from_the_event_that_took_the_route(solve):
    run = solve(
        demands={"bronze": {"source": "C", "destination": "D", "rate": 1}},
        crowd=_outages(("one", 100), ("two", 130)),
    )
    time = RunExplorer(run).failure("crowd", run=0, at="100")["time"]
    recovery = {one["leaf"][0]: one["recovery_time"] for one in time["flows"]["rows"]}
    assert (recovery["bronze"], recovery["gold"]) == (50, 80)


def test_an_event_right_after_convergence_leaves_no_time_after_it(solve):
    explorer = RunExplorer(solve(edge=_outages(("one", 100), ("two", 150))))
    first = explorer.failure("edge", run=0, at="100")
    readings, time = first["row"]["readings"], first["time"]
    assert readings["convergence"]["value"]["approx"] == first["row"]["settled"] == 50
    assert readings["after"]["gap"]["kind"] == "no_time"
    assert (time["after_at"], time["after"]) == (None, None)
    # A demand without its route is told by what ended the wait for it.
    assert [one["unknown"] for one in time["flows"]["rows"]] == [
        dict(
            reason="interrupted",
            state="Interrupted",
            message="Interrupted by the next event.",
        )
    ] * len(time["flows"]["rows"])
    with pytest.raises(ValueError, match="next event"):
        explorer.failure_moment("edge", run=0, at="after", event="100")
    # The run says the same of that period, and an interval that cuts it says so.
    whole = explorer.time_screen(question="edge", run=0, event_order="time")
    rows = {row["start"]["exact"]: row for row in whole["events"]["rows"]}
    row = rows["100/1"]
    assert (row["peak_after_reading"]["gaps"][0]["kind"], row["peak_after"]) == (
        "no_time",
        None,
    )
    assert row["duration"]["approx"] == 50
    part = explorer.time_screen(question="edge", run=0, start="250", end="300")
    (row,) = part["events"]["rows"]
    assert row["peak_during_reading"]["gaps"][0]["kind"] == "not_in_interval"
    assert row["peak_after_reading"]["complete"]


def test_the_network_after_convergence_begins_where_its_loss_stays(solve):
    # Without an outage of its own, the link that fails later is a second event.
    run = solve(edge=_outages(("one", 100), ("two", 250)))
    time = RunExplorer(run).failure("edge", run=0, at="100")["time"]
    assert time["settled"] == time["after"] == 150
    assert float(Fraction(time["after_at"])) <= time["after"]


def test_a_failure_that_changes_no_route_has_no_convergence_time(solve):
    # A – C carries nothing. The other runs stop before any route has changed.
    explorer = RunExplorer(solve(14, timed=_timed(horizon=45)))
    view = explorer.failures(question="timed")
    (summary,) = (one["summary"] for one in explorer.failures()["lists"])
    found = summary["convergence"]
    assert (found["value"], found["bound"], found["known"]) == (None, None, 0)
    kinds = {}
    for row in view["list"]["rows"]:
        case = explorer.failure("timed", run=row["case"])["row"]["readings"]
        gap = case["convergence"]["gap"]["kind"]
        kinds[gap] = kinds.get(gap, 0) + 1
        screen = explorer.time_screen(question="timed", run=row["case"])
        assert screen["convergence_time"] is None
        assert screen["convergence_reading"]["gaps"][0]["kind"] == gap
    assert kinds == {"no_change": 1, "not_reached": 4}


def _plain(reading):
    """A reading of one or of several runs as its value, its bound and its gap."""
    value = reading["value"] and reading["value"]["approx"]
    gaps = reading.get("gaps", [reading.get("gap")])
    kinds = frozenset(gap["kind"] for gap in gaps if gap)
    return value, reading["bound"], None if value is not None else kinds


def _said_everywhere(run, index):
    """The convergence of a run, on the page Run, and on Case at each of its events."""
    explorer = RunExplorer(run)
    chosen = run["timed"].time_studies[0].runs[index]
    known = chosen.convergence
    screen = explorer.time_screen(question="timed", run=index)
    instants = {Fraction(0), *(event["instant"].amount for event in chosen.events)}
    cases = {}
    for at in sorted(instants):
        if at < chosen.covered[1].amount:
            case = explorer.failure("timed", run=index, at=str(at))
            cases[at] = _plain(case["row"]["readings"]["convergence"])
    return _plain(reading_view(known)), _plain(screen["convergence_reading"]), cases


def _case(run, index, at=None):
    """The part of a run that Case shows at a time, and each number beside it."""
    case = RunExplorer(run).failure("timed", run=index, at=at)
    readings, time = case["row"]["readings"], case["time"]
    numbers = [_plain(readings[name]) for name in ("during", "after")]
    return (time["start"], time["end"]), [*numbers, _plain(time["volume"])], case


def test_each_moment_of_a_run_without_recovery_has_its_own_losses(solve):
    question = _outages(("one", 60), horizon=300)
    kept = solve(timed=question)
    bare = solve(kept=TimeSelection(delivery=True), timed=question)
    for at, part in (("0", (0, 60)), ("60", (60, 300)), ("200", (60, 300))):
        assert _case(bare, 0, at)[:2] == _case(kept, 0, at)[:2]
        assert _case(bare, 0, at)[0] == part
    # Nothing was lost before the failure, and the map opens at that time.
    _, (during, after, volume), case = _case(bare, 0, "0")
    assert during == _STILL and after == volume == (0, "exact", None)
    assert case["time"]["instants"] == [{"exact": "0", "at": 0}]
    assert case["time"]["has_parts"] is False
    # An address without a time is of the whole run.
    span, (during, _, volume), case = _case(bare, 0)
    assert span == (0, 300) and case["time"]["has_parts"] is True
    assert during == (0.5, "exact", None) and volume[0] > 0


def test_losses_of_a_part_that_is_not_proven_are_not_recorded(solve):
    # Without the route changes nobody knows whether the second failure comes before
    # the routes are at rest after the first, and both would then share one part.
    question = _outages(("one", 60), ("hub", 80), horizon=300)
    bare = solve(kept=TimeSelection(delivery=True), timed=question)
    unknown = (None, None, frozenset({"not_recorded"}))
    for at in ("60", "80"):
        _, numbers, case = _case(bare, 0, at)
        assert numbers == [unknown] * 3
        assert "recovery" in case["row"]["readings"]["during"]["gap"]["reason"]
        assert case["reference"] is None or case["reference"]["loss"] is None
    assert _case(bare, 0, "0")[1][1:] == [(0, "exact", None)] * 2


def test_a_run_that_stops_at_once_says_so_without_recovery(solve):
    question = {"type": "loss_over_time", "demands": "**", "horizon": 300}
    for kept in (_KEPT, TimeSelection(delivery=True)):
        run = solve(kept=kept, budget=1, timed=question | {"failures": "one"})
        assert _runs(run)[1].covered[1].amount == 0
        screen = RunExplorer(run).time_screen(question="timed", run=1)
        reading = _plain(screen["convergence_reading"])
        assert reading == (None, None, frozenset({"stopped"}))


_WORK_DOWN = {
    "select": {"links": "ab"},
    "duration": 60,
    "phases": [{"effect": "down"}],
    "windows": [{"start": 100, "end": 200, "period": 1000}],
}
_FIFTY = (50, "exact", None)
_STILL = (None, None, frozenset({"no_change"}))


@pytest.mark.parametrize(
    ("question", "more", "whole", "cases"),
    [
        ({"failures": "one"}, {}, _FIFTY, {0: _FIFTY}),
        (_outages(("one", 60)), {}, _FIFTY, {0: _STILL, 60: _FIFTY}),
        (
            _outages(("one", 60), ("hub", 60)),
            {},
            _FIFTY,
            {0: _STILL, 60: _FIFTY},
        ),
        # The same link fails again, or work takes it down.
        (
            {"failures": "one", **_outages(("one", 150))},
            {},
            _FIFTY,
            {0: _FIFTY, 150: _FIFTY},
        ),
        (
            {"failures": "one", "maintenance": ["swap"]},
            {"works": {"swap": _WORK_DOWN}},
            _FIFTY,
            {0: _FIFTY, 100: _FIFTY, 160: _FIFTY},
        ),
        # No route can follow the demand, which changes at 30 ms.
        (
            {"failures": "one"},
            {
                "demands": {
                    "bronze": {
                        "source": "A",
                        "destination": "B",
                        "rate": 1,
                        "scale": {"values": [1, 0.5] * 5, "every": 30},
                    }
                }
            },
            _FIFTY,
            None,
        ),
        (
            {"failures": "one", **_outages(("hub", 150))},
            {"budget": 14},
            (50, "at_least", None),
            {0: (50, "at_least", None)},
        ),
    ],
    ids=["start", "late", "together", "again", "work", "demand", "stopped"],
)
def test_a_time_that_the_record_proves_is_the_same_without_recovery(
    solve, question, more, whole, cases
):
    question = {"type": "loss_over_time", "demands": "**", "horizon": 300} | question
    for kept in (_KEPT, TimeSelection(delivery=True)):
        run = solve(kept=kept, timed=question, **more)
        known, screen, told = _said_everywhere(run, -1 + len(_runs(run)))
        assert known == screen == whole
        if cases is None:
            assert set(told.values()) == {whole}
        else:
            assert told == cases


def _runs(run):
    return run["timed"].time_studies[0].runs


@pytest.mark.parametrize("second", [25, 150])
def test_events_that_overlap_have_a_time_each(solve, second):
    # Each route changes 50 ms after its own event, also if both share a period.
    question = _timed(300) | {"outages": [{"failures": "hub", "start": second}]}
    run = solve(timed=question)
    for index in range(len(_runs(run))):
        known, screen, cases = _said_everywhere(run, index)
        assert known == screen == _FIFTY
        assert set(cases.values()) <= {_FIFTY, _STILL}
    # A – B fails and then B – C, and at 25 ms both times lie in one period.
    links = [[cause["element"]["link"] for cause in one.causes] for one in _runs(run)]
    chosen = _runs(run)[links.index(["ab"])]
    starts = [part.start.amount for part in chosen.convergence_periods]
    assert starts == ([0] if second == 25 else [0, 150])
    bare = solve(kept=TimeSelection(delivery=True), timed=question)
    for index in range(len(_runs(bare))):
        known, screen, cases = _said_everywhere(bare, index)
        unknown = (None, None, frozenset({"not_recorded"}))
        # The run without the first failure has one cause, and so has the link that
        # fails twice.
        alone = links[index] in ([], ["bc"])
        assert known == screen == (_FIFTY if alone else unknown)
        assert set(cases.values()) <= {_FIFTY, _STILL, unknown}


def test_a_failure_of_what_is_down_neither_ends_nor_begins_a_period(solve):
    twice = _timed(300) | {"outages": [{"failures": "hub", "start": 30, "end": 200}]}
    run = solve(timed=twice)
    (listed,) = gather(run)
    starts = {
        " ".join(cause["element"]["link"] for cause in one.causes): [
            (period.start.amount, period.settled.amount, period.events)
            for period in one.timed.run.convergence_periods
        ]
        for one in listed.rows
    }
    # The link has its rows at 30 and 200 ms, but it has been down since 0.
    assert starts["bc"] == [(0, 50, (0,))]
    # In another run the same outage begins within the first period, and its end is new.
    assert [start for start, *_ in starts["ab"]] == [0, 200]
    index = next(
        index
        for index, one in enumerate(run["timed"].time_studies[0].runs)
        if len(one.convergence_periods) == 1
    )
    row = RunExplorer(run).failure("timed", run=index)["row"]["readings"]
    # Both demands go over D – A, which takes 6 of their 11.
    assert row["convergence"]["value"]["approx"] == 50
    assert row["after"]["value"]["exact"] == "5/11"


def test_work_that_changes_no_route_does_not_lengthen_the_convergence(solve):
    swap = {
        "select": {"links": "ab"},
        "duration": 60,
        "phases": [{"effect": "down"}],
        "windows": [{"start": 100, "end": 200, "period": 1000}],
    }
    question = _timed(400) | {"maintenance": ["swap"]}
    run = solve(works={"swap": swap}, timed=question)
    trials = run["timed"].time_studies[0].runs
    index, trial = next(
        (index, one)
        for index, one in enumerate(trials)
        if [cause["element"].get("link") for cause in one.causes] == ["ab"]
    )
    # The run is quiet from the end of the work, but its last route changed at 50 ms.
    assert trial.stable_from.amount == 160
    explorer = RunExplorer(run)
    case = explorer.failure("timed", run=index)
    assert case["row"]["readings"]["convergence"]["value"]["approx"] == 50
    assert case["time"]["settled"] == 50
    screen = explorer.time_screen(question="timed", run=index)
    assert screen["convergence_time"]["approx"] == 50


def test_run_and_case_have_one_convergence_time(solve):
    # With an outage at 150 ms each time counts from its own event.
    late = _timed(300) | {"outages": [{"failures": "hub", "start": 150}]}
    for question in (late, _timed(300), _timed(45)):
        explorer = RunExplorer(solve(timed=question))
        for row in explorer.failures(question="timed")["list"]["rows"]:
            said = explorer.time_screen(question="timed", run=row["case"])
            times = []
            for event in said["events"]["rows"]:
                at = event["start"]["exact"].removesuffix("/1")
                case = explorer.failure("timed", run=row["case"], at=at)["row"]
                found, lasted = case["readings"]["convergence"], event["duration"]
                assert found["value"] == lasted
                assert found["bound"] == event["duration_reading"]["bound"]
                times.append(found["value"]["approx"] if found["value"] else 0)
            longest = said["convergence_time"]
            assert max(times) == (0 if longest is None else longest["approx"])
            assert question is not late or max(times) == 50
