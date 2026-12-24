"""Hand-derived observations from real in-process model runs."""

from __future__ import annotations

import math
from fractions import Fraction
from pathlib import Path

import netlab_model as nm
import ngraph.frontend as frontend
import pytest
import yaml

import netlab.simulation as simulation
from netlab import ModelJob, read_run, run, run_jobs
from netlab.results import Quantity

DIAMOND = Path(__file__).parent / "data/models/placement_diamond.yaml"


@pytest.fixture
def diamond():
    return yaml.safe_load(DIAMOND.read_text(encoding="utf-8"))


def _study(question):
    assert question.answer is not None
    (study,) = question.answer.studies
    return study


def test_python_api_does_not_invoke_executables(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Model execution attempted an external command")

    monkeypatch.setattr("subprocess.Popen", forbidden)
    healthy = run(nm.read_model(DIAMOND), names="healthy")["healthy"]
    assert _study(healthy).leaf_value("delivered", 0) == [10]


def test_diamond_computed_and_kept_forwarding():
    # Equal branches carry 5 each. A new route can send all 10 via C
    # after B–D fails, but the kept route still sends 5 towards B.
    record = run(nm.read_model(DIAMOND))
    cut, healthy, stale = record["cut"], record["healthy"], record["stale"]
    assert tuple(record) == ("cut", "healthy", "stale")
    assert _study(healthy).leaf_value("delivered", 0) == [10]
    for question, delivered, lost_path in ((cut, 10, 0), (stale, 5, 5)):
        study = _study(question)
        assert tuple(
            nm.cause_labels(record.model, picked) for picked in study.cases.causes
        ) == ((), (("cut-bd", "bd"),))
        assert study.leaf_value("delivered", 0) == [10]
        assert study.leaf_value("delivered", 1) == [delivered]
        assert study.leaf_value("lost_path", 1) == [lost_path]


def test_cost_diamond_only_keeps_requested_distribution(diamond):
    from netlab import StaticSelection

    links = diamond["network"]["links"]
    links["bd"]["capacity"] = 5
    links["ac"]["metric"] = links["cd"]["metric"] = 2
    diamond["demands"]["d"]["rate"] = 20
    diamond["domains"]["net"]["forwarding"] = {
        "routing": "centralized_te",
        "admission": "controlled",
        "source_allocation": "optimized",
    }
    model = nm.build_model(diamond)
    for outputs in (None, StaticSelection(cost_distribution=True)):
        record = run(model, names="healthy", outputs=outputs)
        assert record.outputs == (
            {} if outputs is None else {"cost_distribution": True}
        )
        question = record["healthy"]
        study = _study(question)
        # The paths have bottlenecks of 5 and 11. Both saturate out of 20.
        assert study.leaf_value("offered", 0) == [20]
        assert study.leaf_value("delivered", 0) == [16]
        rows = study.output("cost_distribution", 0)
        if outputs is None:
            assert rows is None
        else:
            (row,) = rows
            # Metrics add along each path: 1+1 via B, 2+2 via C.
            assert row.value.kind == "delivered_by_path_cost"
            assert [
                (b.physical_path_cost, b.delivered_units) for b in row.value.bins
            ] == [(2, 5), (4, 11)]


def test_capacity_question(diamond):
    diamond["questions"]["capacity"] = {
        "type": "max_flow",
        "source": "A",
        "destination": "D",
        "failures": ["cut-bd"],
    }
    capacity = run(nm.build_model(diamond), names="capacity")["capacity"]
    study = _study(capacity)
    # Each disjoint path carries 11 before B–D fails. Only one survives the cut.
    assert study.value("flow", 0) == [22]
    assert study.value("flow", 1) == [11]


@pytest.mark.parametrize(
    ("filename", "variable", "capacity", "expected"),
    [
        ("square_mesh.yaml", "thin", 1, 1),
        ("square_mesh.yaml", "thin", 3, 2),
        ("mini_dcbb.yaml", "path_b", 50, 3),
        ("mini_dcbb.yaml", "path_b", 100, 4),
    ],
)
def test_authored_variants_keep_their_scale(filename, variable, capacity, expected):
    # In the mesh, each pair offers one unit directly. The smallest link
    # capacity sets the scale. In the backbone, each direction offers 100
    # across two planes with a capacity of 100 + path_b each.
    model = nm.read_model(DIAMOND.with_name(filename)).with_vars({variable: capacity})
    outcome = run(model)["scale"]
    assert outcome.status == "answered"
    (case,) = outcome.cases
    assert case.scale == expected


def test_exclude_limits_demand_and_capacity_paths(diamond):
    # A->D has two disjoint paths. Excluding B removes the 11-unit path
    # and leaves only the 3-unit path through C for each request type.
    links = diamond["network"]["links"]
    links["cd"]["capacity"] = 3
    diamond["demands"]["d"].update(rate=10, exclude="B")
    diamond["questions"]["flow"] = {
        "type": "max_flow",
        "source": "A",
        "destination": "D",
        "exclude": "B",
    }

    def readings():
        result = run(nm.build_model(diamond), names=("flow", "healthy"), workers=1)
        return (
            _study(result["flow"]).value("flow", 0),
            _study(result["healthy"]).leaf_value("delivered", 0),
        )

    assert readings() == ([3], [3])
    del diamond["demands"]["d"]["exclude"], diamond["questions"]["flow"]["exclude"]
    # The 10-unit offer is split 5/5, and only 3 of 5 survive on C–D.
    assert readings() == ([14], [8])


def test_positive_capacity_below_one_quantum_is_refused(diamond):
    links = diamond["network"]["links"]
    del links["ac"], links["cd"]
    diamond["demands"]["d"]["rate"] = 2.5

    def placement(capacity):
        links["ab"]["capacity"] = capacity
        return run(nm.build_model(diamond), names="healthy", workers=1)["healthy"]

    too_small = placement(0.9)
    assert too_small.status == "refused" and too_small.answer is None
    (issue,) = too_small.issues
    assert issue["rule"] == "engine-refused"
    assert issue["message"] == (
        "capacity 0.9 on 'ab' is below one unit of the quantum 1 (units.resolution); "
        "write resolution: 0.5 (1/2) or finer, or use auto; "
        "at resolution 0.5 this capacity reads as 0.5"
    )
    assert [place["key_path"] for place in issue["places"]] == [
        ["network", "links", "ab", "capacity"]
    ]
    for capacity, delivered, lost_capacity, lost_path in ((0, 0, 0, 3), (1, 1, 2, 0)):
        study = _study(placement(capacity))
        assert study.leaf_value("offered", 0) == [3]
        assert study.leaf_value("delivered", 0) == [delivered]
        assert study.leaf_value("lost_capacity", 0) == [lost_capacity]
        assert study.leaf_value("lost_path", 0) == [lost_path]


@pytest.mark.parametrize(
    ("limit", "within", "verdict"), [(1, 0, "violated"), (2, 10, "held")]
)
def test_model_answers_delay_bounds(tmp_path, limit, within, verdict):
    source = tmp_path / "delay.yaml"
    source.write_text(
        DIAMOND.read_text()
        .replace("resolution: 1", "rate: Gb/s, time: ms, resolution: 0.5")
        .replace("capacity: 11", "capacity: 11, delay: 1")
        .replace(
            "questions:\n",
            f"questions:\n  delay: {{type: placement, demands: d, max_delay: {limit}}}\n",
        )
    )
    model = nm.read_model(source)
    result = run(model, names=("delay", "healthy"), workers=1)
    delayed, healthy = result["delay"], result["healthy"]
    assert delayed.status == "answered" and delayed.answer is not None
    assert delayed.answer.verdict == verdict
    # Both paths have two one-unit hops. All ten units meet a limit of
    # two, including equality, and none meet a limit of one.
    (counts,) = _study(delayed).delay_within(0)
    assert counts == nm.DelayWithin(
        key=None, limit=limit, within=2 * within, delivered=20, offered=20
    )
    (reading,) = delayed.cases[0].delay_within
    assert reading.limit == Quantity(Fraction(limit), "ms")
    assert reading.within == Quantity(Fraction(within), "Gb/s")
    assert reading.delivered == reading.offered == Quantity(Fraction(10), "Gb/s")
    assert reading.share == Fraction(within, 10)
    assert _study(healthy).leaf_value("delivered", 0) == [10]
    job = ModelJob("delay", source, tmp_path / "delay.json", names="delay", workers=1)
    batch = run_jobs((job,))
    for published in (batch["delay"], read_run(job.output)):
        assert published["delay"].verdict == verdict
        assert published["delay"].cases[0].delay_within == (reading,)


def test_unanswered_scale_does_not_stop_later_questions(diamond):
    diamond["questions"].update(
        most={"type": "max_scale", "resolution": 0.01},
        scaled={"type": "placement", "demands": "d", "scale": "most"},
    )
    model = nm.build_model(diamond)
    record = run(model, names=("stale", "scaled"))
    most, scaled, stale = record["most"], record["scaled"], record["stale"]
    assert [(name, record[name].status) for name in record] == [
        ("most", "refused"),
        ("scaled", "not_answered"),
        ("stale", "answered"),
    ]
    assert most.answer is None and most.missing_inputs == ()
    (issue,) = most.issues
    assert issue["rule"] == "presence"
    assert (
        issue["message"]
        == "question 'most' must state demands. Write demands: '**' to select every demand"
    )
    assert issue["elements"] == ["most"]
    assert [place["key_path"] for place in issue["places"]] == [["questions", "most"]]
    assert scaled.answer is None and scaled.issues == ()
    assert scaled.missing_inputs == ("most",)
    assert scaled.reason == "Missing inputs: most"
    assert scaled.cases == scaled.time_studies == ()
    # The independent kept split still delivers its five units through C.
    assert _study(stale).leaf_value("delivered", 1) == [5]


def test_question_refused_by_ask_beside_an_answer(diamond, monkeypatch):
    diamond["questions"]["bad"] = {"type": "placement"}
    model = nm.build_model(diamond)
    clock = iter((100, 103, 105, 110, 113, 120))
    monkeypatch.setattr(simulation, "perf_counter", clock.__next__)
    record = run(model, names=("healthy", "bad"))
    refused, answered = record["bad"], record["healthy"]
    assert (refused.duration, answered.duration, record.duration) == (2, 3, 20)
    assert (refused.name, refused.status) == ("bad", "refused")
    assert refused.answer is None and refused.missing_inputs == ()
    (issue,) = refused.issues
    assert issue["rule"] == "presence"
    assert (
        issue["message"]
        == "question 'bad' must state demands. Write demands: '**' to select every demand"
    )
    assert issue["elements"] == ["bad"]
    assert [place["key_path"] for place in issue["places"]] == [["questions", "bad"]]
    assert (answered.name, answered.status) == ("healthy", "answered")
    assert _study(answered).leaf_value("delivered", 0) == [10]


def test_external_tables_are_passed_to_the_module(diamond, tmp_path):
    diamond["questions"]["replayed"] = {
        "type": "placement",
        "demands": "d",
        "failures": ["cut-bd"],
        "forwarding": {"table": "snap"},
    }
    model = nm.build_model(diamond)
    tables_document = {
        "results": {
            "snap": {
                "model": {"digest": nm.view_digest(model), "producer": "hand"},
                "forwarding": [
                    {
                        "node": "A",
                        "domain": "net",
                        "destination": "D",
                        "next_hops": [{"link": "ab"}],
                    },
                    {
                        "node": "B",
                        "domain": "net",
                        "destination": "D",
                        "next_hops": [{"link": "bd"}],
                    },
                    {
                        "node": "D",
                        "domain": "net",
                        "destination": "D",
                        "action": "receive",
                    },
                ],
            }
        }
    }
    table = nm.build_results(tables_document)
    without_table = run(model, names="replayed")
    assert without_table["replayed"].answer is None
    assert without_table["replayed"].status != "answered"
    for tables in (table, [table]):
        record = run(model, names="replayed", results=tables)
        assert record.results == (table if tables is table else (table,))
        replay = record["replayed"]
        study = _study(replay)
        # This table sends all 10 through B. It keeps zero after B–D fails.
        assert study.leaf_value("delivered", 0) == [10]
        assert study.leaf_value("delivered", 1) == [0]
        assert [case.table for case in replay.cases] == ["snap", "snap"]
        assert [case.delivered["d"] for case in replay.cases] == [
            Quantity(Fraction(10), replay.rate_unit),
            Quantity(Fraction(0), replay.rate_unit),
        ]
    job = ModelJob(
        "replay",
        diamond,
        tmp_path / "replay.json",
        names="replayed",
        workers=1,
        results=(tables_document,),
    )
    batch = run_jobs((job,))
    for published in (batch["replay"], read_run(job.output)):
        replay = published["replayed"]
        assert replay.answer is None
        assert [case.table for case in replay.cases] == ["snap", "snap"]
        for case, expected in zip(replay.cases, (10, 0), strict=True):
            assert case.offered == {"d": Quantity(Fraction(10), replay.rate_unit)}
            (leaf,) = case.leaves
            assert leaf.demand == "d" and leaf.expansion == 0
            assert (
                leaf.delivered
                == case.delivered["d"]
                == Quantity(Fraction(expected), replay.rate_unit)
            )


def test_run_preserves_settings_and_attached_outcomes(monkeypatch):
    from netlab import StaticSelection

    calls = []
    known_at_ask = []
    attached = []
    real_run = frontend.run
    real_ask = nm.ask
    real_attach = nm.attach

    def observe(request, *, workers, outputs, evidence=False):
        calls.append((request.question, workers, outputs, evidence))
        return real_run(request, workers=workers, outputs=outputs, evidence=evidence)

    def observe_ask(model, name, *, answers, results):
        known_at_ask.append((name, dict(answers)))
        return real_ask(model, name, answers=answers, results=results)

    def observe_attach(model, request, result):
        answer = real_attach(model, request, result)
        attached.append(answer)
        return answer

    monkeypatch.setattr(frontend, "run", observe)
    monkeypatch.setattr(nm, "ask", observe_ask)
    monkeypatch.setattr(nm, "attach", observe_attach)
    model = nm.read_model(DIAMOND)
    outputs = StaticSelection(edge_reservations=True)
    record = run(model, names=iter(("stale", "healthy")), workers=2, outputs=outputs)
    assert record.model is model
    assert record.names == ("stale", "healthy")
    assert record.results is None
    assert record.workers == 2 and record.outputs == {"edge_reservations": True}
    # In memory NetGraph answers in its ordinary mode, without publication evidence.
    from ngraph import Outputs

    native = Outputs(edge_reservations=True)
    assert calls == [("healthy", 2, native, False), ("stale", 2, native, False)]
    assert [name for name, _ in known_at_ask] == ["healthy", "stale"]
    assert known_at_ask[0][1] == {}
    assert tuple(known_at_ask[1][1]) == ("healthy",)
    assert known_at_ask[1][1]["healthy"] is attached[0]
    assert record["healthy"].answer is attached[0]
    assert math.isfinite(record.duration) and record.duration >= 0
    for question, case, expected in zip(record.values(), (0, 1), (10, 5), strict=True):
        assert question.status == "answered"
        assert question.issues == question.missing_inputs == ()
        assert math.isfinite(question.duration)
        assert 0 <= question.duration <= record.duration
        answer = question.answer
        assert isinstance(answer, nm.Answer)
        assert answer.question == question.name and answer.q == 1
        assert _study(question).leaf_value("delivered", case) == [expected]


def test_engine_output_options_do_not_cross_the_sdk_boundary(tmp_path):
    from ngraph import Outputs

    options = Outputs(loads=True)
    with pytest.raises(ValueError, match="expected StaticSelection"):
        run(nm.read_model(DIAMOND), outputs=options)
    job = ModelJob("bad", DIAMOND, tmp_path / "bad.json", outputs=options)
    result = run_jobs([job])[job.row]
    assert result.status == "refused"
    assert "expected StaticSelection" in result.issues[0]["message"]


def test_run_keeps_netgraphs_ordinary_answer():
    from netlab import StaticSelection

    # NetGraph's forwarding is an in-memory reading, and a cost no one asked
    # for is not computed: the answer is NetGraph's, as asked.
    model = nm.read_model(DIAMOND)
    healthy = run(
        model, names="healthy", workers=1, outputs=StaticSelection(forwarding=True)
    )["healthy"]
    assert healthy.status == "answered", healthy.issues
    readings = healthy.answer.native.outputs
    assert readings.forwarding and readings.cost is None
    assert _study(healthy).leaf_value("delivered", 0) == [10]


def test_replay_refuses_final_path_costs():
    from netlab import StaticSelection

    model = nm.read_model(DIAMOND)
    record = run(
        model,
        names=("healthy", "stale"),
        outputs=StaticSelection(cost_distribution=True),
    )
    healthy, stale = record["healthy"], record["stale"]
    assert healthy.status == "answered"
    assert stale.status == "refused" and stale.answer is None
    (refusal,) = stale.issues
    assert refusal["rule"] == "engine-refused"
    assert refusal["message"] == (
        "installed forwarding replay does not expose final path attribution, got True"
    )
    assert [place["key_path"] for place in refusal["places"]] == [
        ["questions", "stale"]
    ]


def test_empty_selection_on_model_without_questions(diamond):
    diamond.pop("questions")
    record = run(nm.build_model(diamond))
    assert record.status == "completed" and record.names == tuple(record) == ()
    assert record.results is record.workers is None


def test_unexpected_error_is_not_a_question_refusal(monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("unexpected failure")

    monkeypatch.setattr(frontend, "run", fail)
    with pytest.raises(RuntimeError, match="^unexpected failure$"):
        run(nm.read_model(DIAMOND), names="healthy")
