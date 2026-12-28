"""Names, units and case coordinates across native and published runs."""

from __future__ import annotations

import json
import subprocess
import sys
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

import netlab_model as nm
import pytest
import yaml

from netlab import ModelJob, StaticSelection, read_run, run, run_jobs
from netlab.artifacts import fingerprint
from netlab.jobs import _publish
from netlab.results import Batch, Leaf, Pair, Quantity
from netlab.views import RunExplorer, ScreenStudy, case_screen_view, table_view
from tests.record_samples import cases_of, units, viewed_cases_of
from tests.test_run_model import DIAMOND

_DATA = Path(__file__).parent / "data/models"


def _rate(value, unit):
    return Quantity(Fraction(value), unit)


@pytest.mark.parametrize(
    ("unit", "resolution", "branch"),
    [("Gb/s", 0.5, Fraction(3)), ("Mb/s", 0.125, Fraction(27, 8))],
)
def test_fractional_delivery_and_refused_dependency_through_a_fresh_file(
    tmp_path, unit, resolution, branch
):
    doc = {
        "units": {"rate": unit, "resolution": resolution},
        "network": {
            "nodes": {"A": {}, "B": {}, "C": {}},
            "links": {
                "ab": {"ends": ["A", "B"], "capacity": 11},
                "ac": {"ends": ["A", "C"], "capacity": 3.375},
            },
        },
        "domains": {
            "net": {"nodes": "**", "forwarding": {"routing": "shortest_paths"}}
        },
        "demands": {
            "return": {"source": "B", "destination": "A", "rate": 2.5},
            "branches": {
                "source": "A",
                "destination": ["B", "C"],
                "rate": 10,
                "mode": "pairwise",
            },
        },
        "failures": {"cut": {"links": "ab"}},
        "questions": {
            "most": {"type": "max_scale", "resolution": 0.1},
            "scaled": {"type": "placement", "demands": "return", "scale": "most"},
            "delivery": {
                "type": "placement",
                "demands": "**",
                "failures": ["cut"],
                "max_loss": [{"demands": "branches", "limit": 0}],
            },
        },
    }
    source = tmp_path / "source.yaml"
    source.write_text(yaml.safe_dump(doc, sort_keys=False))
    job = ModelJob(
        "west",
        source,
        tmp_path / "west.json",
        workers=1,
        outputs=StaticSelection(loads=True),
    )
    doc["demands"] = dict(reversed(tuple(doc["demands"].items())))
    local = run(nm.build_model(doc), workers=1, outputs=job.outputs)
    solved = run_jobs((job,))[job.row]
    reopened = read_run(job.output)
    for result in (local, solved, reopened):
        assert result.status == "completed", result.issues
        assert tuple(result) == ("delivery", "most", "scaled")
        delivery = result["/delivery"]
        assert delivery.type == "placement" and delivery.verdict == "violated"
        assert delivery.rate_unit == unit and delivery.q == Fraction(resolution)
        assert delivery.violations[0]["case"] == 0
        assert delivery.violations[0]["value"] == 5 - branch
        healthy, cut = delivery.cases
        assert delivery.cases[1] is cut
        assert cut.model is result.model and cut.question == "delivery"
        assert cut.kind == "placement" and cut.rate_unit == unit
        assert cut.has_loads and not cut.has_delay_bounds
        assert not cut.has_delay_reading
        assert (
            healthy.offered
            == cut.offered
            == {
                "branches": _rate(10, unit),
                "return": _rate("5/2", unit),
            }
        )
        assert (
            healthy.excused
            == cut.excused
            == {
                "branches": _rate(0, unit),
                "return": _rate(0, unit),
            }
        )
        assert healthy.delivered == {
            "branches": _rate(5 + branch, unit),
            "return": _rate("5/2", unit),
        }
        assert cut.delivered == {
            "branches": _rate(branch, unit),
            "return": _rate(0, unit),
        }
        assert healthy.leaves == (
            Leaf("branches", 0, ("A",), ("B",), _rate(5, unit), _rate(5, unit)),
            Leaf("branches", 1, ("A",), ("C",), _rate(branch, unit), _rate(5, unit)),
            Leaf("return", 0, ("B",), ("A",), _rate("5/2", unit), _rate("5/2", unit)),
        )
        assert cut.leaves[0].delivered == _rate(0, unit)
        assert cut.causes == (
            {"failure": "cut", "effect": "down", "element": {"link": "ab"}},
        )
        assert healthy.loads[("domain", "net")][("ab", "A", None)] == _rate(5, unit)
        assert healthy.loads[("domain", "net")][("ab", "B", None)] == _rate("5/2", unit)
        assert (
            result["most"].status == "refused"
            and result["most"].issues[0]["rule"] == "presence"
        )
        assert result["scaled"].status == "not_answered"
        assert result["scaled"].missing_inputs == ("most",)
        assert result["scaled"].q is None and not result["scaled"].cases
        with pytest.raises(KeyError, match="missing"):
            _ = cut.delivered["missing"]
        with pytest.raises(ValueError, match="case 1.*pairs.*inapplicable"):
            _ = cut.pairs
    assert solved["delivery"].answer is reopened["delivery"].answer is None
    expected_input = {
        "kind": "model",
        "path": str(source),
        "sha256": "sha256:" + sha256(source.read_bytes()).hexdigest(),
    }
    assert local.input_files == ()
    assert local.provenance is None and local.content_sha256 is None
    for result in (solved, reopened):
        assert result.input_files == (expected_input,)
        result.input_files[0]["path"] = "elsewhere"
        assert result.input_files == (expected_input,)
    wire = json.loads(job.output.read_text())
    assert solved.content_sha256 == reopened.content_sha256 == wire["content_sha256"]
    assert reopened.provenance["input_files"] == (expected_input,)
    assert "document" not in reopened.provenance["model"]
    with pytest.raises(TypeError):
        reopened.provenance["input_files"][0]["path"] = "elsewhere"
    assert reopened.model is not solved.model
    _, cut_wire = viewed_cases_of(wire, "delivery")
    assert units(cut_wire) == [int(branch / Fraction(resolution)), 0]

    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            """
from fractions import Fraction
from importlib import import_module
from pathlib import Path
import sys

root, record, amount, unit = sys.argv[1:]
sys.path.insert(0, root)
import netlab
import netlab_model
assert Path(netlab.__file__).resolve().parent == Path(root) / "netlab"
project = netlab.topology
assert callable(project)
assert import_module("netlab.topology").topology is project
assert netlab.topology is project
assert dict(netlab.StaticSelection(loads=True)) == {"loads": True}
assert netlab.TimeSelection(tables_at=(Fraction(1, 10),)).tables_at == (Fraction(1, 10),)
def forbidden(*args, **kwargs):
    raise AssertionError("an answer was requested while reopening")
netlab_model.ask = forbidden
netlab_model.attach = forbidden
reopened = netlab.read_run(record)
reading = reopened["delivery"].cases[1].delivered["branches"]
assert reading.amount == Fraction(amount) and reading.unit == unit
assert reopened["scaled"].missing_inputs == ("most",)
assert not {
    "ngraph", "netlab_sim", "netlab_topogen", "networkx", "cairosvg", "pebble",
}.intersection(sys.modules)
""",
            str(root),
            str(job.output),
            str(branch),
            unit,
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("metadata_first", [False, True])
def test_live_case_facts_are_projected_on_demand(monkeypatch, metadata_first):
    projected = []
    project_study = nm.project_study

    def observe(study):
        projected.append(study.name)
        return project_study(study)

    monkeypatch.setattr(nm, "project_study", observe)
    outcome = run(nm.read_model(DIAMOND), names="stale", workers=1)["stale"]
    healthy, cut = outcome.cases
    assert not projected
    if metadata_first:
        assert cut.causes == (
            {"failure": "cut-bd", "effect": "down", "element": {"link": "bd"}},
        )
        assert projected == ["cut-bd"]
    assert (healthy.index, cut.index) == (0, 1)
    assert [case.delivered["d"] for case in (healthy, cut)] == [
        _rate(10, "Gb/s"),
        _rate(5, "Gb/s"),
    ]
    assert projected == (["cut-bd"] if metadata_first else [])
    with pytest.raises(
        ValueError, match=r"Study 'cut-bd', case 1 in state \(\).*pairs"
    ):
        _ = cut.pairs
    cause = cut.causes[0]
    cause["element"]["link"] = "elsewhere"
    assert cut.causes[0]["element"]["link"] == "bd"
    assert healthy.causes == () and healthy.state == cut.state == ()
    assert outcome.cases == (healthy, cut) and outcome.cases[1].causes == cut.causes
    assert projected == ["cut-bd"]


def test_repeated_study_and_case_index_keep_distinct_states(tmp_path):
    doc = yaml.safe_load(DIAMOND.read_text())
    doc["domains"]["net"]["drain"] = {"hard": "exclude"}
    doc["network"]["links"]["cd"]["capacity"] = 5
    doc["maintenance"] = {
        "service": {"select": {"nodes": ["B", "C"]}, "phases": [{"drain": "hard"}]}
    }
    doc["questions"]["maintained"] = {
        "type": "placement",
        "demands": "d",
        "failures": ["cut-bd"],
        "maintenance": {"service": {"any": 1}},
    }
    job = ModelJob(
        "states", doc, tmp_path / "states.json", names="maintained", workers=1
    )
    local = run(nm.build_model(doc), names=job.names, workers=1)
    for result in (local, run_jobs((job,))[job.row], read_run(job.output)):
        cases = result["maintained"].cases
        assert [(case.study, case.state, case.index) for case in cases] == [
            ("cut-bd", (("service", "nodes", node),), index)
            for node in ("B", "C")
            for index in (0, 1)
        ]
        for node, expected in (("B", 5), ("C", 0)):
            (cut,) = [
                case
                for case in cases
                if case.study == "cut-bd"
                and case.state == (("service", "nodes", node),)
                and case.index == 1
            ]
            assert cut.delivered["d"].amount == expected
            assert cut.drained["hard"]["nodes"] == (node,)
            exported = cut.drained
            exported["hard"]["nodes"] = ("bad",)
            assert cut.drained["hard"]["nodes"] == (node,)
    from netlab.metrics.model import placement_bandwidth

    with pytest.raises(ValueError, match="cut-bd"):
        placement_bandwidth(
            read_run(job.output), "maintained", study="cut-bd", probabilities=()
        )


@pytest.mark.parametrize(
    ("drain", "select"),
    [("hard", {"links": "fan"}), ("soft", {"links": "fan", "from": "B"})],
)
def test_violations_keep_expanded_maintenance_targets(tmp_path, drain, select):
    doc = yaml.safe_load(DIAMOND.read_text())
    links = doc["network"]["links"]
    links["ab"]["capacity"] = 8
    links["fan"] = {"ends": ["B", ["C", "D"]], "capacity": 11}
    doc["domains"]["net"]["drain"] = {"hard": "exclude", "soft": {"metric": 100}}
    doc["maintenance"] = {"upgrade": {"select": select, "phases": [{"drain": drain}]}}
    doc["questions"] = {
        "fit": {
            "type": "placement",
            "demands": "d",
            "maintenance": {"upgrade": {"any": 1}},
            "max_utilization": 0.1,
        }
    }
    job = ModelJob(drain, doc, tmp_path / f"{drain}.json", workers=1)
    local = run(nm.build_model(doc), workers=1)["fit"]
    published = run_jobs((job,))[drain]["fit"]
    reopened = read_run(job.output)["fit"]

    # Either fan wire can be drained. The two original routes still split
    # 10 equally, so the 8-unit A–B link carries 5 and has the largest utilization.
    expected = []
    for peer in ("C", "D"):
        target = (
            {"link": "fan", "ends": ("B", peer)}
            if drain == "hard"
            else {"link": "fan", "from": "B", "to": peer}
        )
        expected.append(
            {
                "state": (("upgrade", "links", target),),
                "study": None,
                "case": 0,
                "bound": "max_utilization",
                "value": Fraction(5, 8),
                "limit": Fraction(1, 10),
                "edge": {"link": "ab", "from": "A"},
            }
        )

    for outcome in (published, reopened, local):
        assert outcome.verdict == "violated"
        assert outcome.violations == tuple(expected)
        assert [case.state for case in outcome.cases] == [
            witness["state"] for witness in expected
        ]
        exported = outcome.violations
        exported[0]["state"][0][2]["link"] = "elsewhere"
        exported[0]["edge"]["from"] = "elsewhere"
        assert outcome.violations == tuple(expected)
        assert outcome.cases[0].state == expected[0]["state"]


def test_named_lookup_checks_the_target_and_settings_before_solving(
    monkeypatch, tmp_path
):
    source = _DATA / "question_group.yaml"
    model = nm.read_model(source)

    def forbidden(*args, **kwargs):
        pytest.fail("invalid options or selection started an ask")

    with monkeypatch.context() as patch:
        patch.setattr(nm, "ask", forbidden)
        for settings, match in [
            ({"workers": True, "outputs": {}}, "workers:"),
            ({"outputs": {"loads": True}}, "outputs:"),
            ({"names": {"healthy": None}}, "names:"),
            ({"names": {"healthy"}}, "names:"),
            ({"names": 3}, "names:"),
            ({"names": ["healthy", 3]}, r"names\[1\]"),
            ({"results": [object()]}, r"results\[0\]"),
        ]:
            with pytest.raises(ValueError, match=match):
                run(model, **settings)
        with pytest.raises(ValueError, match="model:"):
            run({})
        refused = run(model, names="night/*")
    assert refused.status == "refused" and not refused
    assert "must name one row" in refused.reason
    valid = ModelJob(
        "grow", source, tmp_path / "grow.json", names="/night/grow", workers=1
    )
    invalid = ModelJob(
        "ambiguous", source, tmp_path / "ambiguous.json", names="night/*", workers=1
    )
    batch = run_jobs((valid, invalid))
    for rejected in (batch["ambiguous"], read_run(invalid.output)):
        assert rejected.status == "refused" and not rejected
        assert "must name one row" in rejected.reason
    for result in (
        run(model, names=(name for name in ("**/grow",)), workers=1),
        batch["grow"],
        read_run(valid.output),
    ):
        assert tuple(result) == ("night/grow",)
        assert result["/night/grow"] is result["**/grow"] is result["night/grow"]
        missing = object()
        for selector in ("night/*", "night", "missing", 3, []):
            with pytest.raises(nm.Refused):
                _ = result[selector]
            assert result.get(selector, missing) is missing and selector not in result
        with pytest.raises(KeyError, match="healthy"):
            _ = result["healthy"]
        assert result.get("healthy", missing) is missing and "healthy" not in result
        assert result["night/grow"].cases[0].scale == 2
        assert isinstance(result.outputs, StaticSelection) and result.outputs == {}
        repeated = run(model, names="**/grow", workers=1, outputs=result.outputs)
        assert repeated["night/grow"].cases[0].scale == 2


def test_optional_lookup_does_not_hide_unrelated_lookup_errors(monkeypatch):
    source = _DATA / "question_group.yaml"
    result = run(nm.read_model(source), names="healthy", workers=1)

    def broken(*args, **kwargs):
        raise KeyError("inside Model")

    monkeypatch.setattr(nm, "question_order", broken)
    with pytest.raises(KeyError, match="inside Model"):
        result.get("/healthy")


def test_scale_diagnostics_and_batch_order(tmp_path):
    doc = yaml.safe_load(DIAMOND.read_text())
    doc["questions"].update(
        most={"type": "max_scale", "demands": "d", "resolution": 0.1},
        placed={"type": "placement", "demands": "d", "scale": "most"},
        capped={"type": "max_scale", "demands": "d", "resolution": 0.1, "up_to": 1},
    )
    model = nm.build_model(doc)
    local = run(
        model,
        names=("placed", "capped", "healthy"),
        outputs=StaticSelection(loads=True),
        workers=1,
    )
    most = local["most"]
    (case,) = most.cases
    assert case.scale == Fraction(11, 5) and case.stop_reason == "resolution"
    # The next grid point offers 23 units, beyond the two paths' 22.
    assert case.bound == Fraction(23, 10) and case.best_probe is not None
    assert most.evidence is None
    load = most.answer.native[0].best.outputs.loads
    assert sorted(value for value in load.flat if value) == [11, 11, 11, 11]
    cap = local["capped"].cases[0]
    assert cap.scale == 1 and cap.stop_reason == "up_to" and cap.bound is None

    jobs = tuple(
        ModelJob(
            name,
            doc,
            tmp_path / f"{name}.json",
            workers=1,
            names=("placed", "healthy"),
            outputs=outputs,
        )
        for name, outputs in (
            ("loads", StaticSelection(loads=True)),
            ("flows", StaticSelection(edge_flows=True)),
        )
    )
    batch = run_jobs(jobs, processes=2)
    assert tuple(batch) == ("loads", "flows")
    reversed_runs = {"flows": batch["flows"], "loads": batch["loads"]}
    assert tuple(Batch(reversed_runs, batch.plan)) == tuple(batch)
    with pytest.raises(ValueError, match="match the plan"):
        Batch({**reversed_runs, "extra": batch["flows"]}, batch.plan)
    with pytest.raises(ValueError, match="match the plan"):
        Batch({"loads": batch["flows"], "flows": batch["loads"]}, batch.plan)
    plan = batch.plan
    plan[0].model["demands"]["d"]["rate"] = 1
    assert batch.plan[0].model["demands"]["d"]["rate"] == 10

    loads = read_run(jobs[0].output)
    assert loads["most"].cases[0].scale == Fraction(11, 5)
    (answer,) = loads["most"].evidence["document"]["answers"]
    (case,) = answer["result"]["studies"][0]["cases"]
    (reading,) = case["scopes"]
    assert reading["loads"]["ab"] == {"A": 11, "B": 0}
    assert loads["placed"].status == "answered"
    assert loads["healthy"].cases[0].delivered["d"].amount == 10

    for result in (batch["flows"], read_run(jobs[1].output)):
        most = result["most"]
        assert most.cases[0].scale == Fraction(11, 5)
        evidence = most.evidence
        (answer,) = evidence["document"]["answers"]
        (study,) = answer["result"]["studies"]
        (case,) = study["cases"]
        (row,) = case["rows"]
        directions = row["edge_flows"]["links"]
        assert directions == {
            "ab": {"A": 11, "B": 0},
            "ac": {"A": 11, "C": 0},
            "bd": {"B": 11, "D": 0},
            "cd": {"C": 11, "D": 0},
        }
        reuse_key = result.reuse_key
        directions["ab"]["A"] = 99
        assert most.evidence != evidence and most.cases[0].scale == Fraction(11, 5)
        assert result.reuse_key == reuse_key


def test_capacity_pairs_keep_diagonal_and_group_identity(tmp_path):
    doc = yaml.safe_load(DIAMOND.read_text())
    doc["units"].update(rate="Mb/s", resolution=0.5)
    doc["questions"] = {
        "pairs": {
            "type": "max_flow",
            "source": ["A", "B"],
            "destination": "A",
            "mode": "pairwise",
        },
        "group": {
            "type": "max_flow",
            "source": ["B", "C"],
            "destination": "D",
            "mode": "combine",
        },
    }
    job = ModelJob("pairs", doc, tmp_path / "pairs.json", workers=1)
    local = run(nm.build_model(doc), workers=1)
    for result in (local, run_jobs((job,))[job.row], read_run(job.output)):
        (case,) = result["pairs"].cases
        assert case.pairs == (
            Pair(("A",), ("A",), _rate(0, "Mb/s")),
            Pair(("B",), ("A",), _rate(22, "Mb/s")),
        )
        (group,) = result["group"].cases
        assert group.pairs == (Pair(("B", "C"), ("D",), _rate(22, "Mb/s")),)


def test_recorded_failure_is_distinct_from_a_measured_zero(tmp_path):
    source = _DATA / "timed_outage.yaml"
    model = yaml.safe_load(source.read_text())
    model["questions"]["static"]["failures"] = ["cut"]
    job = ModelJob(
        "failed-case", model, tmp_path / "failed-case.json", names="static", workers=1
    )
    solved = run_jobs((job,))[job.row]
    zero = solved["static"].cases[1]
    assert zero.failure is None and zero.delivered["gold"].amount == 0

    record = json.loads(job.output.read_text())
    (question,) = record["questions"]
    wire = cases_of(record, "static")
    # A worker can report this typed solver failure in place of its measurements.
    # Begin with a real record and keep the case and population facts unchanged.
    keep = ("index", "down", "drop", "circuits", "causes", "cause_weights", "chance")
    failed_readings = dict.fromkeys(wire[1]["readings"], {"unavailable": "failed"})
    wire[1] = {field: wire[1][field] for field in keep}
    wire[1]["readings"] = failed_readings
    wire[1]["failed"] = {
        "kind": "reaction",
        "message": "No stable forwarding",
        "in_source": True,
    }
    question["expected"]["answer_sha256"] = fingerprint(
        question["observation"]["document"]
    )
    published = _publish(job, record)
    for result in (published, read_run(job.output)):
        healthy, failed = result["static"].cases
        assert healthy.delivered["gold"].amount == 2
        assert failed.index == 1 and failed.causes == zero.causes
        assert failed.failure == nm.ForwardingFailure(
            "reaction", "No stable forwarding", True
        )
        with pytest.raises(ValueError, match="case 1.*No stable forwarding"):
            _ = failed.delivered
        with pytest.raises(ValueError, match="case 1.*No stable forwarding"):
            _ = failed.leaves
        no_loads = "Link loads are not available: this case has no result."
        with pytest.raises(ValueError, match=f"case 1.*{no_loads}"):
            result.loads_of(failed)
        study = ScreenStudy.from_runs([result])
        rows = table_view(study, selection={"question": "static"})["rows"]
        ref = next(row["case_ref"] for row in rows if row["case"] == 1)
        screen = case_screen_view(study, ref=ref, load=lambda _, run=result: run)
        assert screen["loads"]["message"] == no_loads
        assert result._why_no_loads(failed) == {
            "reason": "case-has-no-result",
            "state": "Not calculated",
            "message": no_loads,
        }


def test_failed_solver_case_keeps_its_reason_and_network(tmp_path):
    source = _DATA / "crossing_tunnels.yaml"
    job = ModelJob(
        "crossing",
        yaml.safe_load(source.read_text()),
        tmp_path / "crossing.json",
        workers=1,
    )
    run_jobs((job,))
    result = read_run(job.output)
    healthy, first, second = result["fit"].cases
    assert healthy.delivered["d"].amount == 2
    assert first.failure is not None and second.failure is not None
    assert first.failure.kind == second.failure.kind == "loss_iteration"
    explorer = RunExplorer(result)
    results = explorer.failures(question="fit")
    first_row, second_row = results["list"]["rows"]
    for row in (first_row, second_row):
        assert row["after"] is None
        assert row["readings"]["after"]["value"] is None
    losses = results["lists"][0]["summary"]["after"]
    assert losses["known"] == 0 and losses["total"] == 2 and losses["value"] is None

    page = explorer.failure("fit", case=first_row["case"])
    moment = explorer.failure_moment(
        "fit", case=first_row["case"], at="after", loads=True
    )
    assert moment["failure"] == first.failure.message == page["row"]["failure"]
    assert first_row["readings"]["after"]["gap"]["reason"] == first.failure.message
    assert moment["down"]["physical"] == ["first"]
    assert all(moment[name] is None for name in ("loads", "demands", "nodes", "places"))
    assert not moment["can_compute_loads"]
    assert explorer.failure_demands("fit", case=first_row["case"], query="d") == {
        "rows": [],
        "found": 0,
    }
    assert page["next"]["case"] == second_row["case"]
    assert (
        explorer.failure_moment("fit", case=page["next"]["case"], at="after")["failure"]
        == second.failure.message
    )


def test_drawn_static_trace_keeps_zero_weight_reference(tmp_path):
    source = _DATA / "failover.yaml"
    job = ModelJob(
        "drawn", source, tmp_path / "drawn.json", names="reference_lost", workers=1
    )
    local = run(nm.read_model(source), names=job.names, workers=1)
    batch = run_jobs((job,))
    for result in (local, batch["drawn"], read_run(job.output)):
        outcome = result["reference_lost"]
        reference, sampled = outcome.cases
        # All four draws remove M3. The 104-unit offer loses 4 only in
        # the reference, which carries no weight but still has its own verdict.
        assert outcome.verdict == "violated"
        assert {witness["case"] for witness in outcome.violations} == {0}
        assert [(case.index, case.seed, case.iterations) for case in outcome.cases] == [
            (0, 7, 4),
            (1, 7, 4),
        ]
        assert reference.weight_kind == sampled.weight_kind == "occurrences"
        assert (reference.weight, sampled.weight) == (0, 4)
        assert reference.trace is None
        assert reference.delivered["heavy"].amount == 100
        assert sampled.delivered["heavy"].amount == 0
        assert sampled.excused["heavy"].amount == 104
        assert sampled.trace["draw"] == sampled.trace["mode"] == 0
        assert sampled.trace["causes"] == sampled.causes
