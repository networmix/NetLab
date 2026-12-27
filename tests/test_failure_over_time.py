"""One fixed time failure has the same settled delivery as its static case."""

import json
from dataclasses import asdict
from fractions import Fraction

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
from netlab.views import RunExplorer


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
    for edit in proposed.changes:
        table = document.setdefault(edit.kind, {})
        *groups, name = edit.address.split("/")
        for group in groups:
            table = table[group][edit.kind]
        if edit.field is None:
            table[name] = edit.after
        else:
            table[name][edit.field] = edit.after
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
            settled = found["time"]["settled_at"]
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

    found = {}
    for name, asked in (("before", model), ("after", changed)):
        job = ModelJob(
            name,
            model_document(asked),
            tmp_path / f"{name}.run.json",
            time_outputs=TimeSelection(delivery=True) if name == "after" else None,
            workers=1,
        )
        found[name] = RunExplorer(run_jobs([job])[name])
    # Until the runs exist, each list offers to follow its question.
    lists = found["before"].failures()["lists"]
    assert [one["ask"] for one in lists] == [{"question": "fit"}] * 2
    lists = found["after"].failures()["lists"]
    assert [(one["question"], one["ask"]) for one in lists] == [("fit", None)] * 2
    for study in (0, 1):
        listed = found["after"].failures(question="fit", study=study)["list"]
        assert len(listed["rows"]) == 3
        assert all(row["timed"] and row["during"] for row in listed["rows"])


def test_a_question_that_nothing_follows_over_time_is_refused_whole():
    document = _network("link")
    document["failures"]["cut"] = {"domains": "net", "effect": "drop"}
    with pytest.raises(Refused) as refused:
        failure_over_time(build_model(document), "fit")
    assert refused.value.refusals[0].rule == "no-time-question"

    document = _network("link")
    del document["questions"]["fit"]["failures"]
    with pytest.raises(Refused, match="no failures"):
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
    assert fault.convergence is None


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
    assert fault.convergence is not None and fault.convergence.amount > 78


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
