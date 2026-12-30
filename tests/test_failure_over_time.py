"""One fixed time failure has the same settled delivery as its static case."""

import json
from dataclasses import asdict, replace
from fractions import Fraction
from itertools import pairwise
from pathlib import Path

import pytest
from netlab_model import Refused, ask, build_model, model_document

from netlab import (
    ModelJob,
    TimeSelection,
    check_failure_over_time,
    failure_over_time,
    run,
    run_jobs,
)
from netlab.results import _refusal_issues
from netlab.views import RunExplorer
from tests.test_run_integrity import example_model


def _network(kind):
    links = {
        "ab": {"ends": ["A", "B"], "capacity": 10, "delay": 1},
        "ax": {"ends": ["A", "X"], "capacity": 8, "delay": 1},
        "xb": {"ends": ["X", "B"], "capacity": 8, "delay": 1},
    }
    failures = {
        "link": {"links": "ab"},
        "two": {"links": ["ab", "ax"], "any": "all"},
        "node": {"nodes": "X"},
        "drop": {"links": "ab", "from": "A", "effect": "drop"},
        "physical": {"physical": "duct"},
        "partial": {"physical": "duct"},
    }
    if kind == "node":
        links["ab"]["metric"] = 9
    elif kind == "physical":
        links["ab"]["via"] = "duct"
    elif kind == "partial":
        links["ab"]["via"] = {"duct": 1, "spare": 1}
    return {
        "units": {"resolution": 1, "time": "ms"},
        "network": {
            "nodes": {"A": {"location": "a"}, "B": {"location": "b"}, "X": {}},
            "links": links,
        },
        "physical": {
            "a": {},
            "b": {},
            "duct": {"ends": ["a", "b"]},
            "spare": {"ends": ["a", "b"]},
        },
        "rules": [{"nodes": "**", "set": {"detection_time": 5, "fib_update_time": 7}}],
        "domains": {
            "net": {
                "nodes": "**",
                "spf_delay": 10,
                "forwarding": {"routing": "shortest_paths", "admission": "none"},
            }
        },
        "demands": {
            "d": {"source": "A", "destination": "B", "rate": 6},
            "untouched": {"source": "B", "destination": "A", "rate": 2},
        },
        "failures": {"cut": failures[kind]},
        "questions": {"fit": {"type": "placement", "demands": "d", "failures": "cut"}},
    }


def _apply(model, proposed):
    document: dict = model_document(model)
    for edit, path in zip(proposed.changes, proposed.paths, strict=True):
        assert path[0] == edit.kind
        *records, last = path
        table = document
        for key in records:
            table = table.setdefault(key, {})
        table[last] = edit.after
    return build_model(document)


def _recorded(tmp_path, document, name="r"):
    """The published answers of a model, with the delivery over time if it has any."""
    kinds = {asked["type"] for asked in document["questions"].values()}
    job = ModelJob(
        name,
        document,
        tmp_path / f"{name}.run.json",
        time_outputs=TimeSelection(delivery=True)
        if "loss_over_time" in kinds
        else None,
        workers=1,
    )
    return RunExplorer(run_jobs([job])[name])


@pytest.mark.parametrize("kind", ["link", "two", "node", "drop", "physical", "partial"])
def test_time_question_matches_static_delivery_after_settling(kind):
    model = build_model(_network(kind))
    static = run(model, names="fit")["fit"]
    case = next(row for row in static.cases if row.causes)
    proposal = failure_over_time(model, "fit", case.causes)
    assert not proposal.exists and len(proposal.changes) == 2
    assert all(fact.unit == "ms" for fact in proposal.times)
    expected_times = {"detection_time": 5, "fib_update_time": 7, "spf_delay": 10}
    for name, value in expected_times.items():
        assert {fact.value for fact in proposal.times if fact.field == name} == {value}
    assert proposal.times[-1].value == 1000
    assert proposal.convergence == 5 + 10 + 7
    changed = _apply(model, proposal)
    repeated = failure_over_time(changed, "fit", case.causes)
    assert (
        repeated.exists
        and repeated.question == proposal.question
        and repeated.changes == ()
    )

    request = ask(changed, proposal.question)
    (fault,) = [
        row.initial
        for study in request.studies
        for row in study.time_runs
        if not row.control
    ]
    assert fault.start == 0
    assert len(fault.causes) == len(case.causes)
    compared = run(
        changed, names=proposal.question, time_outputs=TimeSelection(delivery=True)
    )[proposal.question]
    assert compared.reason is None, compared.issues
    (observed,) = [
        row for study in compared.time_studies for row in study.runs if not row.control
    ]
    assert observed.status == "converged"
    assert observed.delivery and observed.stable_from
    assert observed.stable_from.amount <= proposal.convergence
    if kind in ("link", "node", "physical"):
        assert observed.stable_from.amount == proposal.convergence
    settled = [
        entry
        for entry in observed.delivery
        if entry.interval[0].amount >= observed.stable_from.amount
    ]
    assert settled and {row.demand for row in settled} == {"d"}
    assert {row.delivered.amount for row in settled} == {case.delivered["d"].amount}
    if kind == "partial":
        assert case.circuits
        assert set(
            cap.amount for key, cap in case.open_capacities.items() if key[0] == "ab"
        ) == {Fraction(5)}


@pytest.mark.parametrize("times", [(1.000004, 10, 7), (0.1, 0.1, 0.4)])
def test_a_forecast_is_the_decimal_sum_of_its_times(times):
    document = _network("link")
    document["units"]["resolution"] = 2**-20
    detection, spf, fib = times
    document["rules"][0]["set"] = {"detection_time": detection, "fib_update_time": fib}
    document["domains"]["net"]["spf_delay"] = spf
    model = build_model(document)
    case = next(row for row in run(model, names="fit")["fit"].cases if row.causes)
    proposal = failure_over_time(model, "fit", case.causes)
    changed, delivery = _apply(model, proposal), TimeSelection(delivery=True)
    compared = run(changed, names=proposal.question, time_outputs=delivery)[
        proposal.question
    ]
    assert compared.reason is None, compared.issues
    (observed,) = [
        row for study in compared.time_studies for row in study.runs if not row.control
    ]
    assert observed.stable_from is not None
    assert observed.stable_from.amount == Fraction(repr(proposal.convergence))
    assert observed.stable_from.amount == sum(Fraction(repr(one)) for one in times)


def test_a_forecast_bounds_different_router_times():
    document = _network("link")
    document["rules"] = [
        {"nodes": "A", "set": {"detection_time": 4, "fib_update_time": 0}},
        {"nodes": ["B", "X"], "set": {"detection_time": 1, "fib_update_time": 1}},
    ]
    model = build_model(document)
    proposal = failure_over_time(model, "fit")
    assert proposal.convergence == 15
    prepared = _apply(model, proposal)
    assert failure_over_time(prepared, "fit").convergence == 15
    (fault,) = [
        row
        for study in run(prepared, names=proposal.question)[
            proposal.question
        ].time_studies
        for row in study.runs
        if not row.control
    ]
    assert fault.stable_from is not None and fault.stable_from.amount <= 15

    del document["rules"][0]["set"]["fib_update_time"]
    assert failure_over_time(build_model(document), "fit").convergence is None


def test_an_address_of_a_run_opens_that_run_and_a_case_says_which_it_took(tmp_path):
    document = _network("physical")
    document["failures"] = {
        "one": {"links": "**", "any": 1},
        "duct": {"physical": "duct"},
        "cut": {"links": "ab"},
    }
    timed = {"type": "loss_over_time", "demands": "d", "horizon": 1000}
    document["questions"] = {
        # It ends before the routers have noticed the failure.
        "aaa": timed | {"failures": "cut", "horizon": 1},
        "both": timed | {"failures": ["cut", "one", "duct"]},
        "fit": {"type": "placement", "demands": "d", "failures": ["one", "duct"]},
    }
    job = ModelJob(
        "r",
        document,
        tmp_path / "r.run.json",
        time_outputs=TimeSelection(delivery=True),
        workers=1,
    )
    result = run_jobs([job])["r"]
    explorer = RunExplorer(result)
    addresses = [
        (question, study, position)
        for question in ("aaa", "both")
        for study, found in enumerate(result[question].time_studies)
        for position in range(len(found.runs))
    ]
    assert len(addresses) == 10
    for question, study, position in addresses:
        asked = {"question": question, "study": study, "run": position}
        found = explorer.failure(**asked)
        end = 1 if question == "aaa" else 1000
        assert {name: found["time"][name] for name in asked} == asked
        assert ({name: found[name] for name in asked}, found["case"]) == (asked, None)
        assert found["time"]["end"] == end
        moment = explorer.failure_moment(**asked, at="0")
        assert moment["at"] == "0"
        if question == "both" and found["row"]["causes"]:
            assert found["time"]["settled"] is not None
            settled = found["time"]["after_at"]
            assert explorer.failure_moment(**asked, at=settled)["at"] == settled
        for place in (found["previous"], found["next"]):
            assert place is None or (place["question"], place["study"]) in (
                (question, study),
                ("fit", 0),
                ("fit", 1),
            )

    # A question without a run opens its own first run.
    assert explorer.failure("both", 1)["time"]["question"] == "both"
    # A static case takes the run that reached its end, of its own policy if it can.
    for study, policy in enumerate(("one", "duct")):
        rows = explorer.failures(question="fit", study=study)["list"]["rows"]
        for row in rows:
            time = explorer.failure("fit", study, case=row["case"])["time"]
            assert time["question"] == "both" and time["settled"] is not None
            assert result["both"].time_studies[time["study"]].name == policy
            assert row["settled"] == time["settled"]


@pytest.mark.parametrize("drawn", [{}, {"iterations": 30, "seed": 4}])
def test_every_failure_of_a_question_gets_its_own_run(tmp_path, drawn):
    document = _network("link")
    document["failures"] = {
        "one": {"links": "**", "any": 1},
        "pairs": {"links": "**", "any": 2},
    }
    document["questions"]["fit"] |= {"failures": ["one", "pairs"], **drawn}
    model = build_model(document)
    proposal = failure_over_time(model, "fit")
    assert (proposal.exists, proposal.runs) == (False, 6)
    (added,) = proposal.changes
    assert (added.kind, added.address) == ("questions", "fit-over-time")
    assert added.after == {
        "type": "loss_over_time",
        "demands": "d",
        "failures": ["one", "pairs"],
        **drawn,
        "horizon": 1000,
    }
    check_failure_over_time(model, proposal)

    changed = _apply(model, proposal)
    repeated = failure_over_time(changed, "fit")
    assert (repeated.question, repeated.exists) == (proposal.question, True)
    assert (repeated.runs, repeated.changes) == (6, ())
    # One failure of the set is another question.
    one = ({"effect": "down", "element": {"link": "ab"}},)
    assert not failure_over_time(changed, "fit", one).exists
    assert failure_over_time(changed, "fit", one).runs == 1

    before = _recorded(tmp_path, model_document(model), "before")
    after = _recorded(tmp_path, model_document(changed))
    # Until the runs exist, each list offers to follow its question.
    lists = before.failures()["lists"]
    assert [one["ask"] for one in lists] == [{"question": "fit"}] * 2
    assert [one["ask_runs"] for one in lists] == [proposal.runs] * 2
    lists = after.failures()["lists"]
    assert [(one["question"], one["ask"]) for one in lists] == [("fit", None)] * 2
    assert [one["time_questions"] for one in lists] == [[proposal.question]] * 2
    timed = after._run[proposal.question].time_studies
    for study in (0, 1):
        rows = after.failures(question="fit", study=study)["list"]["rows"]
        assert len(rows) == 3 and all(row["timed"] and row["during"] for row in rows)
        for row in rows:
            time = after.failure("fit", study, case=row["case"])["time"]
            assert (time["question"], time["study"]) == (proposal.question, study)
            down = timed[study].runs[time["run"]].causes
            assert sorted(cause["element"]["link"] for cause in down) == sorted(
                cause["address"] for cause in row["causes"]
            )


def test_a_question_with_the_same_failures_under_other_policies_is_another():
    # Both seeds fail {ab}, {ax} and pairs, but another policy draws each of them.
    document = _network("link")
    document["failures"] = {
        "one": {"links": "**", "any": 1, "weight_by": "capacity"},
        "two": {"links": "**", "probability": 0.32},
    }
    asked = {"demands": "d", "failures": ["one", "two"], "iterations": 2}
    timed = {"type": "loss_over_time", "horizon": 1000}
    document["questions"] = {
        "fit": {"type": "placement", **asked, "seed": 12},
        "old": {**timed, **asked, "seed": 6},
    }
    model = build_model(document)

    def laws(question):
        return [
            {
                frozenset(target for _, (_, _, target) in case)
                for case in study.cases.causes
            }
            for study in ask(model, question).studies
        ]

    assert laws("fit") != laws("old")
    assert set().union(*laws("fit")) == set().union(*laws("old"))
    proposal = failure_over_time(model, "fit")
    assert (proposal.exists, proposal.question) == (False, "fit-over-time")


def test_an_element_that_two_records_fail_at_once_is_one_failure(tmp_path):
    document = _network("link")
    both = {"links": ["ab", "ax"], "any": "all"}
    document["failures"] = {
        "mix": {"modes": [{"weight": 1, "failures": [{"links": "ab"}, both]}]},
        "other": both,
    }
    document["questions"]["fit"]["failures"] = "mix"
    document["questions"]["old"] = {
        "type": "loss_over_time",
        "demands": "d",
        "failures": "other",
        "horizon": 1000,
    }
    proposal = failure_over_time(build_model(document), "fit")
    assert (proposal.question, proposal.exists) == ("old", True)
    result = _recorded(tmp_path, document)
    (listed,) = result.failures()["lists"]
    assert (listed["time_questions"], listed["ask"]) == (["old"], None)


def test_a_case_is_simulated_when_each_of_its_sets_of_causes_is(tmp_path):
    # The cut of the link and that of its cable leave the same network.
    document = _network("physical")
    link, cable = {"links": "ab"}, {"physical": "duct"}
    modes = [{"weight": 2, "failures": [link]}, {"weight": 1, "failures": [cable]}]
    document["failures"] = {"mix": {"modes": modes}, "part": link}
    document["questions"]["fit"]["failures"] = "mix"
    timed = {"type": "loss_over_time", "demands": "d", "horizon": 1000}
    document["questions"]["aaa"] = timed | {"failures": "part"}

    explorer = _recorded(tmp_path, document)
    (row,) = explorer.failures()["list"]["rows"]
    assert (row["timed"], row["timed_sets"]) == (False, {"timed": 1, "total": 2})
    (listed,) = explorer.failures()["lists"]
    assert (listed["ask"], listed["ask_runs"]) == ({"question": "fit"}, 2)
    assert (listed["failures"], listed["runs"]) == (1, {"timed": 1, "total": 2})
    found = explorer.failure("fit", case=row["case"])
    assert found["time"]["question"] == "aaa"
    # What is left to simulate is the cable, though the link fails more often.
    (cause,) = found["ask"]["causes"]
    assert cause["element"] == {"physical": "duct"}
    assert found["asked_set"] in row["cause_sets"]

    proposal = failure_over_time(build_model(document), "fit")
    assert (proposal.exists, proposal.runs) == (False, listed["ask_runs"])
    (added,) = proposal.changes
    document["questions"][added.address] = added.after
    explorer = _recorded(tmp_path, document, "whole")
    (row,) = explorer.failures()["list"]["rows"]
    assert (row["timed"], row["timed_sets"]) == (True, {"timed": 2, "total": 2})
    (listed,) = explorer.failures()["lists"]
    assert (listed["ask"], listed["ask_runs"]) == (None, None)
    assert listed["runs"] == {"timed": 2, "total": 2}
    assert explorer.failure("fit", case=row["case"])["ask"] is None


def test_a_question_that_nothing_follows_over_time_is_refused_whole():
    document = _network("link")
    document["failures"]["cut"] = {"domains": "net", "effect": "drop"}
    with pytest.raises(Refused) as refused:
        failure_over_time(build_model(document), "fit")
    assert refused.value.refusals[0].rule == "no-time-question"

    document = _network("link")
    del document["questions"]["fit"]["failures"]
    with pytest.raises(
        Refused, match="fit has no failures. Set failures on 'fit'"
    ):
        failure_over_time(build_model(document), "fit")


def test_distinct_failure_gets_a_distinct_question_and_existing_names_are_kept():
    model = build_model(_network("link"))
    one = ({"effect": "down", "element": {"link": "ab"}},)
    another = ({"effect": "down", "element": {"link": "ax"}},)
    first = failure_over_time(model, "fit", one, horizon=30)
    updated = _apply(model, first)
    second = failure_over_time(updated, "fit", another, horizon=30)
    assert second.question != first.question
    document: dict = model_document(_apply(updated, second))
    assert document["questions"][first.question] == first.changes[-1].after


def test_short_horizon_reports_unsettled_forwarding():
    model = build_model(_network("link"))
    causes = ({"effect": "down", "element": {"link": "ab"}},)
    proposal = failure_over_time(model, "fit", causes, horizon=1)
    assert proposal.times[-1].value == 1 and proposal.times[-1].stated
    edited = _apply(model, proposal)
    repeated = failure_over_time(edited, "fit", causes)
    assert repeated.exists and repeated.changes == ()
    assert repeated.times[-1].value == 1
    result = run(edited, names=proposal.question)[proposal.question]
    (fault,) = [
        row for study in result.time_studies for row in study.runs if not row.control
    ]
    assert fault.status == "deadline_exceeded"
    assert fault.stable_from is None


@pytest.mark.parametrize("horizon", [0.3, Fraction(3, 10)])
def test_existing_question_matches_the_same_decimal_horizon(horizon):
    model = build_model(_network("link"))
    causes = ({"effect": "down", "element": {"link": "ab"}},)
    proposal = failure_over_time(model, "fit", causes, horizon=horizon)
    edited = _apply(model, proposal)
    repeated = failure_over_time(edited, "fit", causes, horizon=horizon)
    assert repeated.exists and repeated.question == proposal.question
    assert repeated.times[-1].value == 0.3
    assert not failure_over_time(
        edited, "fit", causes, horizon=0.30000000000000004
    ).exists


def test_optional_delays_do_not_prevent_a_shortest_paths_question():
    raw = _network("link")
    for spec in raw["network"]["links"].values():
        del spec["delay"]
    model = build_model(raw)
    causes = ({"effect": "down", "element": {"link": "ab"}},)
    assert failure_over_time(model, "fit", causes).times[-1].value == 1000


def test_open_r_timers_distinguish_written_values_from_defaults():
    raw = _network("link")
    domain = raw["domains"]["net"]
    domain["forwarding"]["routing"] = "open_r"
    domain["hello_time"] = 25_000
    model = build_model(raw)
    causes = ({"effect": "down", "element": {"link": "ab"}},)
    proposal = failure_over_time(model, "fit", causes)
    times = {time.field: time for time in proposal.times if time.target == "net"}
    assert times["hold_time"].value == 30_000 and not times["hold_time"].stated
    assert times["hello_time"].value == 25_000 and times["hello_time"].stated
    assert proposal.times[-1].value == 1000
    result = run(_apply(model, proposal), names=proposal.question)[proposal.question]
    (fault,) = [
        row for study in result.time_studies for row in study.runs if not row.control
    ]
    assert fault.status == "converged"


def test_invalid_open_r_timers_are_refused_in_the_check():
    raw = _network("link")
    domain = raw["domains"]["net"]
    domain["forwarding"]["routing"] = "open_r"
    domain.update(hello_time=1, link_down_delay=2)
    model = build_model(raw)
    causes = ({"effect": "down", "element": {"link": "ab"}},)
    proposal = failure_over_time(model, "fit", causes)
    assert any(
        fact.field == "hello_time" and fact.value == 1 for fact in proposal.times
    )
    with pytest.raises(Refused, match="fastinit_hello_time"):
        check_failure_over_time(model, proposal)


@pytest.mark.parametrize("limit", [0, 1, 5])
def test_bgp_horizon_lasts_until_the_longest_accepted_path_is_gone(limit):
    """Two AS numbers alternate on a chain. After the cut, news of T goes to and fro."""
    routers = "SABCDT"
    raw = _network("link")
    raw["network"]["nodes"] = {
        node: {"asn": 65000 + i % 2, "allowas_in": limit, "local_repair": False}
        for i, node in enumerate(routers)
    }
    raw["network"]["links"] = {
        a + b: {"ends": [a, b], "delay": 1, "capacity": 10}
        for a, b in pairwise(routers)
    }
    raw["rules"][0]["set"] = {"detection_time": 20, "fib_update_time": 50}
    domain = raw["domains"]["net"]
    domain["spf_delay"], domain["decision_delay"] = 0, 500
    domain["forwarding"].update(routing="bgp", igp="shortest_paths", multipath=False)
    raw["demands"] = {"d": {"source": "S", "destination": "T", "rate": 6}}
    raw["failures"]["cut"]["links"] = "DT"
    raw.pop("physical")
    model = build_model(raw)
    causes = ({"effect": "down", "element": {"link": "DT"}},)
    proposal = failure_over_time(model, "fit", causes)
    result = run(_apply(model, proposal), names=proposal.question)[proposal.question]
    (fault,) = [
        row for study in result.time_studies for row in study.runs if not row.control
    ]
    assert fault.status == "converged"


def test_bgp_horizon_allows_decisions_at_successive_as_hops():
    routers = [f"R{i}" for i in range(9)]
    raw = _network("link")
    raw["units"]["time"] = "s"
    raw["network"]["nodes"] = {
        node: {"asn": 65000 + i, "local_repair": False}
        for i, node in enumerate(routers)
    }
    raw["network"]["links"] = {
        f"l{i}": {"ends": [a, b], "delay": 1, "capacity": 10}
        for i, (a, b) in enumerate(
            zip(routers, [*routers[1:], routers[0]], strict=True)
        )
    }
    raw["rules"][0]["set"] = {"detection_time": 1, "fib_update_time": 0}
    domain = raw["domains"]["net"]
    domain["spf_delay"] = 0
    domain["decision_delay"] = 30
    domain["forwarding"].update(routing="bgp", igp="shortest_paths", multipath=False)
    raw["demands"] = {"d": {"source": "R1", "destination": "R8", "rate": 6}}
    raw["failures"]["cut"]["links"] = "l8"
    raw.pop("physical")
    model = build_model(raw)
    causes = ({"effect": "down", "element": {"link": "l8"}},)
    proposal = failure_over_time(model, "fit", causes)
    horizon = proposal.times[-1].value
    assert horizon is not None and horizon > 8 * 30
    result = run(_apply(model, proposal), names=proposal.question)[proposal.question]
    (fault,) = [
        row for study in result.time_studies for row in study.runs if not row.control
    ]
    assert fault.status == "converged"
    assert fault.stable_from is not None and fault.stable_from.amount > 78

    # The placement needs no timer. Over time the missing one is refused by name.
    del domain["decision_delay"]
    with pytest.raises(Refused, match="decision_delay") as refused:
        failure_over_time(build_model(raw), "fit", causes)
    assert [one.rule for one in refused.value.refusals] == ["missing-fact"]


def test_refuses_a_placement_scale_and_unresolved_effects():
    raw = _network("link")
    raw["questions"]["fit"]["scale"] = 2
    model = build_model(raw)
    causes = ({"effect": "down", "element": {"link": "ab"}},)
    with pytest.raises(Refused, match="has no scale"):
        failure_over_time(model, "fit", causes)
    del raw["questions"]["fit"]["scale"]
    model = build_model(raw)
    with pytest.raises(Refused, match="No link"):
        failure_over_time(
            model, "fit", ({"effect": "down", "element": {"link": "missing"}},)
        )
    directional = failure_over_time(
        model, "fit", ({"effect": "down", "element": {"link": "ab", "from": "A"}},)
    )
    with pytest.raises(Refused, match="directional down"):
        check_failure_over_time(model, directional)


@pytest.mark.parametrize("selector", [["d", "untouched"], "**"])
def test_grouped_question_preserves_selection_and_deduplicates_simultaneous_causes(
    selector,
):
    raw = _network("link")
    original = raw["questions"]["fit"]
    raw["questions"] = {"g": {"questions": {"fit": {**original, "demands": selector}}}}
    raw["failures"]["cut"] = {
        "modes": [
            {
                "weight": 1,
                "failures": [{"links": "ab"}, {"links": ["ab", "ax"], "any": "all"}],
            }
        ]
    }
    model = build_model(raw)
    case = next(row for row in run(model, names="g/fit")["g/fit"].cases if row.causes)
    assert len(case.causes) == 3
    proposal = failure_over_time(model, "g/fit", case.causes)
    edited = _apply(model, proposal)
    document: dict = model_document(edited)
    assert document["questions"][proposal.question]["demands"] == selector
    request = ask(edited, proposal.question)
    (fault,) = [
        one.initial
        for study in request.studies
        for one in study.time_runs
        if not one.control
    ]
    assert len(fault.causes) == 2
    assert failure_over_time(edited, "/g/fit", case.causes).exists


def test_proposes_missing_spf_and_uses_plain_document_values(monkeypatch):
    observed = []

    def collect(request, *, controller, repeatable_controller):
        assert controller is None
        observed.append(
            request.time.spf_delay(request.model, request.model.domains.row("net"))
        )

    monkeypatch.setattr("netlab_sim.frontend.check_request", collect)
    raw = _network("link")
    del raw["domains"]["net"]["spf_delay"]
    model = build_model(raw)
    causes = ({"effect": "down", "element": {"link": "ab"}},)
    proposal = failure_over_time(model, "fit", causes, horizon=Fraction(3, 2))
    (spf,) = [fact for fact in proposal.times if fact.field == "spf_delay"]
    assert spf.value is None and not spf.stated and spf.required
    assert proposal.changes[-1].field == "spf_delay"
    assert proposal.changes[-1].after is None
    json.dumps(asdict(proposal))
    assert observed == []
    check_failure_over_time(model, proposal)
    assert observed == [0]
    document: dict = model_document(model)
    assert "spf_delay" not in document["domains"]["net"]
    raw["domains"]["net"]["spf_delay"] = 50
    filled = build_model(raw)
    proposal = failure_over_time(filled, "fit", causes, horizon=Fraction(3, 2))
    (spf,) = [fact for fact in proposal.times if fact.field == "spf_delay"]
    assert spf.value == 50 and spf.stated and not spf.required
    check_failure_over_time(filled, proposal)
    edited = _apply(filled, proposal)
    repeated = failure_over_time(edited, "fit", causes)
    assert repeated.exists and repeated.changes == ()
    assert repeated.times[-1].value == 1.5
    check_failure_over_time(edited, repeated)
    assert observed == [0, 50, 50]


@pytest.mark.parametrize("routing", ["shortest_paths", "open_r"])
def test_existing_question_reports_a_required_missing_spf(routing):
    raw = _network("link")
    domain = raw["domains"]["net"]
    domain["forwarding"]["routing"] = routing
    del domain["spf_delay"]
    raw["questions"]["timed"] = {
        "type": "loss_over_time",
        "demands": "d",
        "failures": "cut",
        "horizon": 500,
    }
    model = build_model(raw)
    causes = ({"effect": "down", "element": {"link": "ab"}},)
    proposal = failure_over_time(model, "fit", causes)
    assert proposal.exists and proposal.question == "timed" and proposal.changes == ()
    (spf,) = [fact for fact in proposal.times if fact.field == "spf_delay"]
    assert spf.value is None and not spf.stated and spf.required
    with pytest.raises(Refused, match="Write spf_delay on 'net'"):
        check_failure_over_time(model, proposal)


def test_copies_the_demand_selection_written_in_a_rule():
    raw = _network("link")
    del raw["questions"]["fit"]["demands"]
    selector = {"match": {"source": "A"}}
    raw["rules"].append({"questions": "fit", "set": {"demands": selector}})
    model = build_model(raw)
    causes = ({"effect": "down", "element": {"link": "ab"}},)
    proposal = failure_over_time(model, "fit", causes)
    document: dict = model_document(_apply(model, proposal))
    assert document["questions"][proposal.question]["demands"] == selector


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("capacity", "capacity"),
        ("combine", "mode: pairwise"),
        ("controlled", "admission: controlled"),
        ("repair", "local_repair"),
    ],
)
def test_simulators_refusal_is_returned_by_the_separate_check(defect, message):
    raw = _network("link")
    if defect == "capacity":
        raw["network"]["links"]["ax"]["capacity"] = {"A": 8, "X": 4}
    elif defect == "combine":
        raw["demands"]["d"].update(source=["A", "X"], mode="combine")
    elif defect == "controlled":
        raw["demands"]["d"]["rate"] = 9
        raw["domains"]["net"]["forwarding"]["admission"] = "controlled"
    else:
        raw["network"]["links"]["ab"]["metric"] = 2
    model = build_model(raw)
    causes = ({"effect": "down", "element": {"link": "ab"}},)
    proposal = failure_over_time(model, "fit", causes)
    with pytest.raises(Refused, match=message):
        check_failure_over_time(model, proposal)
    # The same question in the file is not ready to run either.
    edited = _apply(model, proposal)
    repeated = failure_over_time(edited, "fit", causes)
    assert repeated.exists
    with pytest.raises(Refused, match=message):
        check_failure_over_time(edited, repeated)


def test_a_check_counts_its_failures_and_a_refusal_names_its_own(tmp_path, monkeypatch):
    monkeypatch.setattr("netlab._failure_over_time._CHECKED_TOGETHER", 2)
    document = _network("link")
    document["failures"] = {"one": {"links": "**", "any": 1}}
    document["questions"]["fit"]["failures"] = "one"

    def checked():
        model, seen = build_model(document), []
        proposal = failure_over_time(model, "fit")
        try:
            check_failure_over_time(model, proposal, progress=lambda *n: seen.append(n))
        except Refused as error:
            return seen, proposal, error
        return seen, proposal, None

    seen, proposal, refused = checked()
    assert (proposal.runs, refused) == (3, None)
    assert seen == [(0, 3), (1, 3), (3, 3)]

    # The path through X carries 8, so only the cut of ab leaves too little.
    document["demands"]["d"]["rate"] = 9
    document["domains"]["net"]["forwarding"]["admission"] = "controlled"
    seen, proposal, refused = checked()
    cause = {"failure": "one", "effect": "down", "element": {"link": "ab"}}
    assert (seen, refused.causes) == ([(0, 3)], (cause,))
    message = refused.refusals[0].message
    assert message.startswith("With 'ab' failed: ")

    (added,) = proposal.changes
    document["questions"][added.address] = added.after
    explorer = _recorded(tmp_path, document)
    (issue,) = explorer._run[proposal.question].issues
    assert (issue["message"], issue["causes"]) == (message, [cause])
    # Only what the failure led to has it, and not a fact that the model lacks.
    both = [refused.refusals[0], replace(refused.refusals[0], rule="missing-fact")]
    issues = _refusal_issues(type(refused)(both, refused.causes))
    assert [one.get("causes") for one in issues] == [[cause], None]
    assert explorer._run["fit"].status == "answered"


def test_separate_check_still_checks_the_healthy_control():
    raw = _network("link")
    raw["rules"][0]["set"] = {
        "detection_time": 0,
        "fib_update_time": 0,
        "local_repair": False,
    }
    domain = raw["domains"]["net"]
    domain["spf_delay"] = 0
    domain["forwarding"].update(
        allocation="weighted",
        edge_weights="v",
        weights={"v": {"entries": [{"router": "A", "link": "ax", "value": 1}]}},
    )
    model = build_model(raw)
    causes = ({"effect": "down", "element": {"link": "ab"}},)
    proposal = failure_over_time(model, "fit", causes)
    with pytest.raises(
        Refused, match="has weights but none for its next hop 'ab' at 0 ms"
    ):
        check_failure_over_time(model, proposal)


_SPF = {"nodes": "**", "forwarding": {"routing": "shortest_paths", "admission": "none"}}


_TIMES = [{"nodes": "**", "set": {"detection_time": 5, "fib_update_time": 7}}]


def _planes(domains, **sections):
    """Two equal planes, with a demand and a cut in each."""
    links = {
        name: {
            name: {"count": 2},
            f"{name}[$p]": {
                "ends": [f"plane[$p]/{end}" for end in ends],
                "capacity": 10,
                "delay": 1,
            },
        }
        for name, ends in {"ab": "AB", "ax": "AX", "xb": "XB"}.items()
    }
    return {
        "units": {"resolution": 1, "time": "ms"},
        "network": {
            "nodes": {"plane": {"count": 2, "nodes": {"A": {}, "B": {}, "X": {}}}},
            "links": {key: one for pair in links.values() for key, one in pair.items()},
        },
        "rules": _TIMES,
        "domains": domains,
        "demands": {
            "d": {"count": 2},
            "d[$p]": {"source": "plane[$p]/A", "destination": "plane[$p]/B", "rate": 6},
        },
        "failures": {"cut": {"links": "ab", "any": 1}},
        "questions": {"fit": {"type": "placement", "demands": "**", "failures": "cut"}},
        **sections,
    }


_PLANE = _SPF | {"nodes": "plane[$p]"}


@pytest.mark.parametrize(
    ("domains", "sections", "written"),
    [
        ({"c": {"count": 2}, "c[$p]": _PLANE}, {}, [("c[$p]",)]),
        (
            {"g": {"domains": {"c": {"count": 2}, "c[$p]": _PLANE}}},
            {},
            [("g", "c[$p]")],
        ),
        (
            {"g": {"count": 2}, "g[$p]": {"domains": {"c": _PLANE}}},
            {},
            [("g[$p]", "c")],
        ),
        # What one member has for itself stays, and the other gets a record of its own.
        (
            {"c": {"count": 2}, "c[$p]": _PLANE, "c[1]": {"spf_delay": 11}},
            {},
            [("c[2]",)],
        ),
        (
            {"c": {"count": 2}, "c[$p]": _PLANE},
            {"rules": [*_TIMES, {"domains": "c[1]", "set": {"spf_delay": 11}}]},
            [("c[2]",)],
        ),
        (
            {"one": {"blueprint": "one"}, "two": {"blueprint": "two"}},
            {
                "blueprints": {
                    "one": _SPF | {"nodes": "plane[1]"},
                    "two": {"domains": {"c": _SPF | {"nodes": "plane[2]"}}},
                }
            },
            [("one",), ("two", "c")],
        ),
    ],
)
def test_a_missing_time_goes_into_the_record_as_the_file_writes_it(
    domains, sections, written
):
    model = build_model(_planes(domains, **sections))
    proposal = failure_over_time(model, "fit")
    table = model.domains
    routed = [
        name
        for row, name in enumerate(table.addresses)
        if table.effective_at("forwarding", row) is not None
    ]
    before = {name: table.value("spf_delay", table.row(name)) for name in routed}
    spf = [
        (change.address, path)
        for change, path in zip(proposal.changes, proposal.paths, strict=True)
        if change.field == "spf_delay"
    ]
    assert spf == [
        (
            "/".join(names),
            (*(key for n in names for key in ("domains", n)), "spf_delay"),
        )
        for names in written
    ]
    # The proposal names every domain that gets the time.
    needed = {fact.target for fact in proposal.times if fact.required}
    assert needed == {name for name, value in before.items() if value is None}
    filled = replace(
        proposal,
        changes=tuple(
            replace(one, after=9) if one.field else one for one in proposal.changes
        ),
    )
    edited = _apply(model, filled).domains
    assert {name: edited.value("spf_delay", edited.row(name)) for name in routed} == {
        name: value or 9 for name, value in before.items()
    }


_PLACED = {"type": "placement", "demands": "d[$p]", "failures": "cut"}
_CUTS = {"failures": {"drawn": {"links": "ab", "probability": 0.5}}}
_UNSEEDED = {
    "type": "placement",
    "demands": "**",
    "failures": "drawn",
    "iterations": 20,
}
_DRAWN = _UNSEEDED | {"seed": 13}


@pytest.mark.parametrize(
    ("questions", "sections", "name", "copied"),
    [
        (
            {"q": {"count": 2}, "q[$p]": _PLACED},
            {},
            "q[2]",
            {"demands": "d[2]", "failures": "cut"},
        ),
        (
            {"g": {"count": 2}, "g[$p]": {"questions": {"q": _PLACED}}},
            {},
            "g[1]/q",
            {"demands": "d[1]", "failures": "cut"},
        ),
        # A family and its member state parts of one question.
        (
            {
                "q": {"count": 2, "type": "placement", "failures": "drawn"},
                "q[$p]": {"demands": "d[$p]"},
                "q[2]": {"iterations": 20, "seed": 3},
                "q[1]": {"iterations": 10, "seed": 3},
            },
            {"failures": {"drawn": {"links": "ab", "probability": 0.5}}},
            "q[2]",
            {"demands": "d[2]", "failures": "drawn", "iterations": 20, "seed": 3},
        ),
        (
            {"q": {"count": 2}, "q[$p]": _PLACED | {"failures": "cuts[$p]"}},
            {"failures": {"cuts": {"count": 2}, "cuts[$p]": {"links": "ab[$p]"}}},
            "q[2]",
            {"demands": "d[2]", "failures": "cuts[2]"},
        ),
        (
            {"q": {"blueprint": "q"}},
            {
                "vars": {"all": ["d[1]", "d[2]"]},
                "blueprints": {"q": _PLACED | {"demands": "$all"}},
            },
            "q",
            {"demands": "$all", "failures": "cut"},
        ),
        # A name can be that of a field, and a parameter or a rule can give a value.
        ({"seed": {"questions": {"fit": _DRAWN}}}, _CUTS, "seed/fit", _DRAWN),
        (
            {"iterations": {"questions": {"fit": _DRAWN}}},
            _CUTS,
            "iterations/fit",
            _DRAWN,
        ),
        ({"area": {"questions": {"fit": _DRAWN}}}, _CUTS, "area/fit", _DRAWN),
        ({"seed": _DRAWN}, _CUTS, "seed", _DRAWN),
        (
            {"q": {"blueprint": "seed"}},
            _CUTS | {"blueprints": {"seed": {"questions": {"iterations": _DRAWN}}}},
            "q/iterations",
            _DRAWN,
        ),
        (
            {"q": {"blueprint": "b", "params": {"fit.seed": 13}}},
            _CUTS
            | {
                "blueprints": {
                    "b": {"params": {"fit.seed": 4}, "questions": {"fit": _UNSEEDED}}
                }
            },
            "q/fit",
            _DRAWN,
        ),
        (
            {"seed": _UNSEEDED},
            _CUTS
            | {
                "rules": [
                    *_TIMES,
                    {
                        "questions": "seed",
                        "set": {"seed": "$s"},
                        "expand": {"vars": [{"s": [13]}]},
                    },
                ]
            },
            "seed",
            _DRAWN,
        ),
    ],
)
def test_a_question_of_a_family_or_a_blueprint_is_followed(
    questions, sections, name, copied
):
    domains = {"c": _SPF | {"spf_delay": 10}}
    model = build_model(_planes(domains, questions=questions, **sections))
    proposal = failure_over_time(model, name)
    (added,) = proposal.changes
    plain = name.replace("[", "-").replace("]", "").replace("/", "-")
    assert added.address == f"{plain}-over-time"
    assert {key: added.after[key] for key in copied if key != "type"} == {
        key: value for key, value in copied.items() if key != "type"
    }
    check_failure_over_time(model, proposal)
    edited = _apply(model, proposal)
    assert failure_over_time(edited, name).exists
    causes = ({"effect": "down", "element": {"link": "ab[1]"}},)
    case = failure_over_time(model, name, causes)
    assert [change.address for change in case.changes] == [
        f"{plain}-case",
        f"{plain}-over-time",
    ]
    assert failure_over_time(_apply(model, case), name, causes).exists


_MODELS = sorted(
    path
    for folder in ("tests/data/models", "netlab_ui/examples", "docs/examples/study")
    for path in (Path(__file__).parents[1] / folder).glob("*.yaml")
    if not path.name.endswith(".recipe.yaml")
)


@pytest.mark.parametrize("path", _MODELS, ids=lambda path: path.stem)
def test_each_example_is_followed_or_refused_in_words(path, tmp_path):
    """Prepare, check and simulate all failures of each placement, and the first alone."""
    model = _with_times(example_model(path, tmp_path))
    table = model.questions
    for row, name in enumerate(table.addresses):
        if table.value("type", row) != "placement":
            continue
        for causes in (None, *_first_cause(model, name)):
            try:
                proposal = failure_over_time(model, name, causes)
                check_failure_over_time(model, proposal)
            except Refused as error:
                assert error.refusals and all(one.message for one in error.refusals)
                continue
            if any(fact.required for fact in proposal.times):
                continue
            edited = _apply(model, proposal)
            assert failure_over_time(edited, name, causes).exists
            if proposal.runs <= 4:
                answer = run(edited, names=proposal.question)[proposal.question]
                assert answer.status == "answered"


def _with_times(model):
    """The model with a time to notice and to install a route at each router."""
    document: dict = model_document(model)
    nodes = model.nodes
    document.setdefault("units", {}).setdefault("resolution", 1)
    for field in ("detection_time", "fib_update_time"):
        without = [
            name
            for row, name in enumerate(nodes.addresses)
            if nodes.value("is_leaf", row) and nodes.effective_at(field, row) is None
        ]
        if without:
            rule = {"nodes": without, "set": {field: 0.01}}
            document["rules"] = [*document.get("rules", ()), rule]
    return build_model(document)


def _first_cause(model, question):
    """The causes of the first failure of a placement that has one."""
    try:
        cases = run(model, names=question)[question].cases
    except Refused:
        return []
    return [case.cause_weights[0][0] for case in cases if case.cause_weights][:1]
