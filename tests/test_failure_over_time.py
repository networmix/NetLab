"""One fixed time failure has the same settled delivery as its static case."""

from fractions import Fraction

import pytest
from netlab_model import Refused, ask, build_model, model_document

from netlab import TimeSelection, failure_over_time, run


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
    document = model_document(model)
    for edit in proposed.changes:
        assert edit.status == "added"
        document.setdefault(edit.kind, {})[edit.address] = edit.after
    return build_model(document)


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
    assert observed.delivery and observed.convergence
    settled = [
        entry
        for entry in observed.delivery
        if entry.interval[0].amount >= observed.convergence.amount
    ]
    assert settled and {row.demand for row in settled} == {"d"}
    assert {row.delivered.amount for row in settled} == {case.delivered["d"].amount}
    if kind == "partial":
        assert case.circuits
        assert set(
            cap.amount for key, cap in case.open_capacities.items() if key[0] == "ab"
        ) == {Fraction(5)}


def test_distinct_failure_gets_a_distinct_question_and_existing_names_are_kept():
    model = build_model(_network("link"))
    one = ({"effect": "down", "element": {"link": "ab"}},)
    another = ({"effect": "down", "element": {"link": "ax"}},)
    first = failure_over_time(model, "fit", one, horizon=30)
    updated = _apply(model, first)
    second = failure_over_time(updated, "fit", another, horizon=30)
    assert second.question != first.question
    assert (
        model_document(_apply(updated, second))["questions"][first.question]
        == first.changes[-1].after
    )


def test_short_horizon_reports_unsettled_forwarding():
    model = build_model(_network("link"))
    causes = ({"effect": "down", "element": {"link": "ab"}},)
    proposal = failure_over_time(model, "fit", causes, horizon=1)
    assert proposal.times[-1].value == 1 and proposal.times[-1].stated
    result = run(_apply(model, proposal), names=proposal.question)[proposal.question]
    (fault,) = [
        row for study in result.time_studies for row in study.runs if not row.control
    ]
    assert fault.status == "deadline_exceeded"
    assert fault.convergence is None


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
    assert proposal.times[-1].value > times["hold_time"].value
    result = run(_apply(model, proposal), names=proposal.question)[proposal.question]
    (fault,) = [
        row for study in result.time_studies for row in study.runs if not row.control
    ]
    assert fault.status == "converged"


def test_refuses_a_placement_scale_and_unresolved_effects():
    raw = _network("link")
    raw["questions"]["fit"]["scale"] = 2
    model = build_model(raw)
    causes = ({"effect": "down", "element": {"link": "ab"}},)
    with pytest.raises(Refused, match="placement scale"):
        failure_over_time(model, "fit", causes)
    del raw["questions"]["fit"]["scale"]
    model = build_model(raw)
    with pytest.raises(Refused, match="No link"):
        failure_over_time(
            model, "fit", ({"effect": "down", "element": {"link": "missing"}},)
        )
    with pytest.raises(Refused, match="directional down"):
        failure_over_time(
            model, "fit", ({"effect": "down", "element": {"link": "ab", "from": "A"}},)
        )
