"""Checked result views keep units, identity, and availability."""

import json
from fractions import Fraction
from pathlib import Path

import pytest
from netlab_model import build_model, read_document

from netlab import ModelJob, preview, read_run, run_jobs, topology, views
from netlab.results import Quantity
from netlab.views import (
    case_view,
    comparison_view,
    decode_coordinate,
    decode_coordinates,
    decode_settings,
    json_value,
    plan_view,
    preview_topology_view,
    run_view,
    timeline_view,
    topology_view,
)

MODELS = Path(__file__).parent / "data/models"


def exact(text, approx, unit=None):
    return {"exact": text, "approx": approx, "unit": unit}


def test_preview_topology_view_of_a_prepared_model(tmp_path):
    job = ModelJob(
        "draft",
        {"network": {"nodes": {"A": {}, "B": {}}}},
        tmp_path / "draft.run.json",
    )
    model = preview(job)
    view = preview_topology_view(model)
    counts = {"physical": 0, "nodes": 2, "wires": 0, "demands": 0}
    assert view["navigation"] == {
        "mode": "full",
        "focus": None,
        "focus_details": {},
        "counts": counts,
        "omitted": {"physical": 0, "nodes": 0, "wires": 0, "demands": 0},
        "effects": None,
        "attributes": {
            "role": {"available": 0, "total": 2},
            "tier": {"available": 0, "total": 2},
            "geo_location": {"available": 0, "total": 0},
            "rejected": [],
        },
        "delay_deferred": False,
    }
    assert [node["address"] for node in view["topology"]["nodes"]] == ["A", "B"]
    full = topology_view(topology(model))
    assert view["topology"] == {
        **full,
        "nodes": [
            {
                **node,
                "group": None,
                "role": None,
                "tier": None,
                "geo_location": None,
                "between": [],
            }
            for node in full["nodes"]
        ],
    }
    assert view["locations"] == [
        {
            "ref": {"kind": "node", "id": name},
            "sites": [{"kind": "node", "id": name}],
            "declaration": {"status": "unknown", "places": []},
            "fields": {},
        }
        for name in ("A", "B")
    ]
    assert not job.output.exists()


def test_preview_topology_view_distinguishes_direct_and_shared_declarations():
    name = "nested.yaml"
    model = build_model(
        read_document(
            """\
network:
  nodes:
    outer: {nodes: {inner: {}}}
    peer: {count: 2}
  links:
    group: {ends: [outer/inner, peer], capacity: 10}
rules:
  - links: '**'
    set: {metric: 2}
""",
            name=name,
        )
    )
    view = preview_topology_view(model)
    places = {
        tuple(loc["ref"]["id"])
        if loc["ref"]["kind"] == "wire"
        else loc["ref"]["id"]: loc
        for loc in view["locations"]
    }
    assert places["outer/inner"]["declaration"] == {
        "status": "exact",
        "places": [
            {
                "source": name,
                "line": 3,
                "column": 28,
                "key_path": ["network", "nodes", "outer", "nodes", "inner"],
            }
        ],
    }
    assert places["peer[1]"]["declaration"]["status"] == "shared"
    for peer in ("peer[1]", "peer[2]"):
        wire = places["group", "outer/inner", peer]
        assert wire["declaration"]["status"] == "shared"
        assert wire["fields"]["capacity"]["status"] == "shared"
        assert wire["fields"]["metric"] == {
            "status": "shared",
            "places": [
                {
                    "source": name,
                    "line": 9,
                    "column": 19,
                    "key_path": ["rules", {"position": 0}, "set", "metric"],
                }
            ],
        }
        assert wire["fields"]["via"] == {"status": "unknown", "places": []}


def test_preview_topology_view_keeps_hidden_route_tails_out_of_the_slice(monkeypatch):
    prefix = [f"s{i}" for i in range(33)]
    physical = {f"P{i}": {} for i in range(35)}
    physical.update({f"s{i}": {"ends": [f"P{i}", f"P{i + 1}"]} for i in range(34)})
    physical["spare"] = {"ends": ["P33", "P34"]}
    nodes = {"a": {"location": "P0"}, "b": {"location": "P34"}}
    links = {
        "ab": {
            "ends": ["a", "b"],
            "capacity": 100,
            "metric": 1,
            "delay": 0.25,
            "via": "A-route",
        }
    }
    fields = views._fields
    wire_view = views._wire_view

    def projected(source, *names):
        address = getattr(source, "address", "")
        assert not address.startswith("stack[") and address not in {"s33", "spare"}
        return fields(source, *names)

    def projected_wire(wire, delays, focused_carrier, **frame):
        assert wire.identity == ("ab", "a", "b") and delays is False
        return wire_view(wire, delays, focused_carrier, **frame)

    fragments = []
    for tail in ("s33", "spare"):
        physical["A-route"] = {"ends": ["P0", "P34"], "segments": [*prefix, tail]}
        model = build_model(
            {"physical": physical, "network": {"nodes": nodes, "links": links}}
        )
        full = preview_topology_view(model)
        route = next(
            p for p in full["topology"]["physical"] if p["address"] == "A-route"
        )
        assert full["navigation"]["mode"] == "full"
        assert route["segments"] == [*prefix, tail]
        assert [
            d["delay"]["exact"] for d in full["topology"]["wires"][0]["directions"]
        ] == ["1/4", "1/4"]

        model = build_model(
            {
                "physical": physical,
                "network": {
                    "nodes": {**nodes, "stack": {"count": 1024}},
                    "links": {
                        **links,
                        "fiber": {"ends": ["a", "stack"], "capacity": 100},
                    },
                },
            }
        )
        with monkeypatch.context() as guard:
            guard.setattr(views, "_fields", projected)
            guard.setattr(views, "_wire_view", projected_wire)
            fragment = preview_topology_view(model)
        assert fragment["navigation"]["counts"] == {
            "physical": 71,
            "nodes": 1026,
            "wires": 1025,
            "demands": 0,
        }
        assert fragment["navigation"]["omitted"] == {
            "physical": 54,
            "nodes": 1024,
            "wires": 1024,
            "demands": 0,
        }
        assert fragment["navigation"]["mode"] == "neighborhood"
        route = next(
            p for p in fragment["topology"]["physical"] if p["address"] == "A-route"
        )
        assert route["segments"] == prefix[:7]
        assert route["omitted"] == {"segments": 27}
        fragments.append(fragment)
    assert fragments[0] == fragments[1]


@pytest.fixture(scope="module")
def published(tmp_path_factory):
    from netlab import StaticSelection

    output = tmp_path_factory.mktemp("views")
    sources = output / "failover.yaml"
    sources.write_bytes((MODELS / "failover.yaml").read_bytes())
    selection = ("under_cut", "under_m3", "flow_cut", "margin_m3")
    choices = {"names": selection, "workers": 1}
    jobs = [
        ModelJob("plain", sources, output / "plain.run.json", **choices),
        ModelJob(
            "captured",
            sources,
            output / "loads.run.json",
            coordinates={"bool": True, "int": 2**64, "float": 1.0, "text": "1"},
            outputs=StaticSelection(loads=True),
            names=("under_cut",),
            workers=1,
        ),
    ]
    run_jobs(jobs)
    sources.unlink()
    return tuple(read_run(job.output) for job in jobs)


def test_run_and_case_views_of_a_checked_record(published):
    record, loaded = published
    summary = run_view(record)
    assert (summary["row"], summary["status"]) == ("plain", "completed")
    assert [q["name"] for q in summary["questions"]] == list(record)
    assert all("cases" not in q for q in summary["questions"])
    assert all(q["time_complete"] is None for q in summary["questions"])
    assert summary["provenance"]["input_files"][0]["path"].endswith("/failover.yaml")
    detailed = run_view(record, detail=True)
    assert detailed["content_sha256"] == record.content_sha256
    assert "model" in detailed["provenance"]
    assert "document" not in detailed["provenance"]["model"]
    (under_cut,) = [q for q in detailed["questions"] if q["name"] == "under_cut"]
    ref = {
        "question": "under_cut",
        "study": "cut",
        "state": [],
        "index": 1,
        "offset": 1,
    }
    assert under_cut["cases"][1]["ref"] == ref

    cut = case_view(record["under_cut"], 1)
    assert cut["ref"] == ref
    assert cut["down"] == [{"kind": "link", "address": "m2"}]
    (m2,) = [row for row in cut["demands"]["value"] if row["demand"] == "tm/m2"]
    assert m2["offered"] == exact("30/1", 30.0, "Gb/s")
    assert m2["delivered"] == m2["excused"] == exact("0/1", 0.0, "Gb/s")
    (witness,) = cut["violations"]
    assert witness["bound"] == "max_loss"
    assert witness["value"] == exact("30/1", 30.0, "Gb/s")
    assert witness["limit"] == exact("0/1", 0.0, "Gb/s")
    load_view = case_view(loaded["under_cut"], 1)["loads"]
    assert cut["loads"] == load_view
    assert load_view["status"] == "observed"
    assert load_view["scope"] == {"kind": "domain", "address": "net"}
    (zero,) = [
        row for row in load_view["value"] if row["direction"][:2] == ["m2", "M2/r"]
    ]
    assert zero["amount"] == exact("0/1", 0.0, "Gb/s")
    assert run_view(loaded)["coordinates"] == {
        "bool": {"type": "bool", "value": True},
        "int": {"type": "int", "value": "18446744073709551616"},
        "float": {"type": "float", "value": 1.0},
        "text": {"type": "str", "value": "1"},
    }
    assert json.loads(json.dumps(cut, allow_nan=False)) == cut
    cut["ref"]["offset"] = 0
    assert case_view(record["under_cut"], 1)["ref"] == ref


def test_case_views_keep_pair_scale_and_selection_boundaries(published):
    record, _ = published
    scale = case_view(record["margin_m3"], 1)
    assert scale["kind"] == "max_scale"
    assert scale["down"] == [
        {"kind": "node", "address": "M3"},
        {"kind": "node", "address": "M3/r"},
        {"kind": "link", "address": "m3"},
    ]
    assert scale["scale"]["value"]["factor"] == exact("11/10", 1.1)
    assert scale["scale"]["value"]["stop_reason"] == "resolution"
    assert scale["pairs"]["status"] == "inapplicable"

    flow = case_view(record["flow_cut"], 1)
    pairs = flow["pairs"]["value"]
    assert [(pair["sources"], pair["flow"]["exact"]) for pair in pairs] == [
        (["M1/r"], "66/1"),
        (["M2/r"], "0/1"),
        (["M3/r"], "100/1"),
    ]
    for bad in (-1, 2, True, 1.0):
        with pytest.raises(ValueError, match="offset"):
            case_view(record["under_cut"], bad)


def test_timeline_view_preserves_exact_intervals_and_capture_instants(tmp_path):
    pytest.importorskip("netlab_sim")
    from netlab import TimeSelection

    job = ModelJob(
        "timed",
        MODELS / "timed_outage.yaml",
        tmp_path / "timed.run.json",
        names="timed",
        workers=1,
        time_outputs=TimeSelection(delivery=True, tables_at=(Fraction(1, 2), 3)),
    )
    run_jobs([job])
    record = read_run(job.output)
    timed = record["timed"]
    assert run_view(record)["questions"][0]["time_complete"] is True
    detail = timeline_view(timed, 0, 0)
    assert detail["complete"] is True
    assert detail["ref"] == {
        "question": "timed",
        "study": None,
        "task": None,
        "index": 0,
        "occurrence": None,
        "control": False,
        "study_index": 0,
        "run_index": 0,
    }
    assert detail["covered"] == [exact("0/1", 0.0, "s"), exact("4/1", 4.0, "s")]
    assert detail["lost"] == exact("4/1", 4.0, ["Gb/s", "s"])
    assert detail["convergence"] == exact("3/1", 3.0, "s")
    assert [
        (
            row["interval"][0]["exact"],
            row["interval"][1]["exact"],
            row["delivered"]["exact"],
        )
        for row in detail["delivery"]["value"]
    ] == [("0/1", "1/1", "2/1"), ("1/1", "3/1", "0/1"), ("3/1", "4/1", "2/1")]
    assert [
        (item["instant"]["exact"], item["status"])
        for item in detail["tables_at"]["value"]
    ] == [("1/2", "recorded"), ("3/1", "recorded")]
    assert [event["kind"] for event in detail["events"]] == [
        "outage_start",
        "outage_end",
    ]
    assert json.loads(json.dumps(detail, allow_nan=False)) == detail


def test_summary_distinguishes_an_incomplete_time_window(tmp_path):
    import yaml

    pytest.importorskip("netlab_sim")
    model = yaml.safe_load((MODELS / "gated_upgrade.yaml").read_text())
    model["maintenance"]["upgrade"]["windows"] = [{"start": 20, "end": 200}]
    gate = model["questions"]["operating"]["questions"]["one-more"]
    gate["forwarding"] = {"table": "last-night"}
    job = ModelJob(
        "partial", model, tmp_path / "partial.run.json", names="timed", workers=1
    )
    run_jobs([job])

    record = read_run(job.output)
    summary = run_view(record)
    assert summary["status"] == "completed"
    (question,) = summary["questions"]
    assert question["status"] == "answered"
    assert question["time_complete"] is False
    detail = timeline_view(record["timed"], 0, 0)
    assert detail["covered"] == [exact("0/1", 0.0, "s"), exact("20/1", 20.0, "s")]
    assert detail["horizon"] == exact("200/1", 200.0, "s")


def test_topology_view_joins_carrier_to_the_actual_cut():
    from netlab_model import read_model

    from netlab import run
    from netlab.topology import topology

    model = read_model(MODELS / "delay_bound.yaml")
    bare = topology_view(topology(model))
    (carrier,) = [item for item in bare["physical"] if item["address"] == "NYC-CLE"]
    (wire,) = [item for item in bare["wires"] if item["identity"][0] == "ny-cle"]
    assert carrier["length"] == exact("800/1", 800.0, "km")
    assert carrier["wires"] == [wire["identity"]]
    (direction,) = [
        item
        for item in wire["directions"]
        if item["identity"] == ["ny-cle", "ny", "cle"]
    ]
    assert direction["delay"] == exact("4/1", 4.0, "ms")
    assert "load_key" not in direction
    assert bare["effects"] is None

    outcome = run(model, names="two_sets", workers=1)["two_sets"]
    detail = case_view(outcome, 1, include_topology=True)
    assert detail["ref"]["study"] == "cle-once"
    assert detail["causes"] == [
        {
            "failure": "cle-once",
            "effect": "down",
            "element": {"kind": "physical", "address": "NYC-CLE"},
            "ref": {"kind": "physical", "id": "NYC-CLE"},
            "direction": None,
        },
    ]
    assert detail["topology"]["effects"]["down"]["wires"] == [wire["identity"]]
    assert detail["topology"]["effects"]["drop"]["wires"] == []
    other = case_view(outcome, 3)
    assert (other["ref"]["study"], other["ref"]["index"], other["ref"]["offset"]) == (
        "pit-once",
        1,
        3,
    )


def test_case_view_distinguishes_delay_presence_from_a_declared_bound(monkeypatch):
    import yaml
    from netlab_model import build_model

    from netlab import run
    from netlab.results import Case

    model = yaml.safe_load((MODELS / "delay_bound.yaml").read_text())
    questions = model["questions"]
    questions["default_delay"] = dict(questions["ny-chi-10ms"])
    del questions["default_delay"]["delay_percentile"]
    result = run(
        build_model(model),
        names=("ny-chi-10ms", "loss_only", "default_delay"),
        workers=1,
    )
    loss_only = case_view(result["loss_only"], 0)
    assert loss_only["delay_within"] == {
        "status": "inapplicable",
        "value": None,
        "reason": "No delay bound was declared",
    }
    assert loss_only["targets"]["delay_percentile"] is None
    default = case_view(result["default_delay"], 0)
    assert default["targets"]["delay_percentile"] == exact("100/1", 100.0, "%")

    outcome = result["ny-chi-10ms"]
    # All three routes are cut in case 3. Its reported rate within the bound is zero.
    detail = case_view(outcome, 3)
    assert detail["targets"] == {
        "max_loss": None,
        "max_loss_ratio": None,
        "max_excused": None,
        "max_utilization": None,
        "max_delay": [
            {"key": 0, "demands": "ny-chi", "limit": exact("10/1", 10.0, "ms")}
        ],
        "delay_percentile": exact("95/1", 95.0, "%"),
    }
    measured = detail["delay_within"]
    assert measured["status"] == "observed"
    (group,) = measured["value"]
    assert group["limit"] == exact("10/1", 10.0, "ms")
    assert group["within"] == exact("0/1", 0.0, "Gb/s")
    assert outcome.cases[3].has_delay_bounds

    # Exercise the same projection when the public case reports no delay groups.
    def missing_delay(case):
        raise AssertionError("A case without delay evidence must not be read")

    monkeypatch.setattr(Case, "has_delay_reading", False)
    monkeypatch.setattr(Case, "delay_within", property(missing_delay))
    assert case_view(outcome, 3)["delay_within"] == {
        "status": "unavailable",
        "value": None,
        "reason": "The declared delay bound has no reading for this case",
    }


def test_saved_case_view_exposes_passing_targets(tmp_path):
    import yaml
    from netlab_model import build_model

    from tests.test_jobs import _snap

    model = yaml.safe_load((MODELS / "placement_diamond.yaml").read_text())
    questions = model["questions"]
    questions.update(
        strict={**questions["cut"], "max_loss": 0, "max_utilization": 0.95},
        tolerant={**questions["cut"], "max_loss": 12},
        scoped={**questions["cut"], "max_loss": [{"demands": "d", "limit": 12}]},
        replayed={
            **questions["cut"],
            "forwarding": {"table": "snap"},
            "max_loss": [{"demands": "d", "limit": 12}],
        },
    )
    job = ModelJob(
        "targets",
        model,
        tmp_path / "targets.run.json",
        names=("strict", "tolerant", "scoped", "replayed"),
        results=(_snap(build_model(model)),),
        workers=1,
    )
    run_jobs([job])
    record = read_run(job.output)
    for question, selector, loss, utilization in (
        ("strict", None, 0, exact("19/20", 0.95)),
        ("tolerant", None, 12, None),
        ("scoped", "d", 12, None),
        ("replayed", "d", 12, None),
    ):
        outcome = record[question]
        assert outcome.verdict == "held"
        detail = case_view(outcome, 1)
        assert detail["kind"] == ("replay" if question == "replayed" else "placement")
        assert detail["violations"] == []
        assert detail["targets"] == {
            "max_loss": [
                {
                    "key": None if selector is None else 0,
                    "demands": selector,
                    "limit": exact(f"{loss}/1", loss, "Gb/s"),
                }
            ],
            "max_loss_ratio": None,
            "max_excused": None,
            "max_utilization": utilization,
            "max_delay": None,
            "delay_percentile": None,
        }


def test_comparison_view_of_an_independently_reopened_plan(tmp_path):
    from netlab import compare, read_plan, readings, write_plan

    report = {
        "metrics": ["delivered"],
        "placement": "cut",
        "axis": "offer",
        "baseline": 10,
        "claims": {
            "delivery": {
                "variant": 15,
                "metric": "delivered",
                "normalization": "ratio",
            },
            "delivery_change": {
                "variant": 15,
                "metric": "delivered",
                "normalization": "difference",
            },
        },
        "family": ["delivery", "delivery_change"],
        "significance": 0.05,
    }
    authored = (MODELS / "placement_diamond.yaml").read_text()
    files = [tmp_path / f"offer{i}.yaml" for i in (10, 15)]
    jobs = []
    for offered, source in zip((10, 15), files, strict=True):
        source.write_text(authored.replace("rate: 10", f"rate: {offered}"))
        row = f"offer{offered}"
        jobs.append(
            ModelJob(
                row,
                source,
                tmp_path / f"{row}.run.json",
                coordinates={"offer": offered},
                workers=1,
                **readings(report),
            )
        )
    batch = run_jobs(jobs, report=report)
    path = tmp_path / "plan.json"
    pin = write_plan(path, batch.study)
    reopened = {job.row: read_run(job.output) for job in reversed(jobs)}
    with pytest.raises(ValueError, match=r"(?i)trust|pin|digest|sha256"):
        compare(read_plan(path, inputs=files), reopened)
    assert case_view(reopened["offer15"]["cut"], 0)["demands"]["status"] == "observed"
    plan = read_plan(path, inputs=files, expected_sha256=pin)
    checked = compare(plan, reopened)
    view = comparison_view(checked, plan=plan)
    assert view["axis"] == "offer"
    assert view["baseline"] == {"type": "int", "value": "10"}
    assert [(pair["baseline"], pair["variant"]) for pair in view["pairs"]] == [
        ("offer10", "offer15")
    ]
    assert [row["readings"]["delivered"]["value"] for row in view["rows"]] == [
        exact("10/1", 10.0, "Gb/s"),
        exact("15/1", 15.0, "Gb/s"),
    ]
    claim = view["claims"]["delivery"]
    assert (claim["status"], claim["estimate"], claim["p"], claim["p_adj"]) == (
        "not established",
        1.5,
        None,
        None,
    )
    assert claim["exact_estimate"] == exact("3/2", 1.5)
    assert claim["effect_unit"] is None
    assert claim["n"] == 1
    assert "one matched pair" in claim["reason"]
    assert claim["reason"] == checked["claims"]["delivery"]["reason"]

    difference = view["claims"]["delivery_change"]
    assert difference["estimate"] == 5.0
    assert difference["effect_unit"] == "Gb/s"
    assert difference["exact_estimate"] == exact("5/1", 5.0, "Gb/s")
    del checked["claims"]["delivery_change"]["exact_estimate"]
    approximate = comparison_view(checked, plan=plan)["claims"]["delivery_change"]
    assert approximate["estimate"] == 5.0
    assert approximate["effect_unit"] == "Gb/s"
    assert "exact_estimate" not in approximate
    assert json.loads(json.dumps(view, allow_nan=False)) == view
    for source in files:
        source.unlink()
    ungranted = read_plan(path)
    assert plan_view(ungranted) == {
        "axis": "offer",
        "baseline": {"type": "int", "value": "10"},
        "rows": ["offer10", "offer15"],
        "coordinates": {
            f"offer{i}": {"offer": {"type": "int", "value": str(i)}} for i in (10, 15)
        },
        "readings": {"placement": report["placement"]},
        "metrics": ["delivered"],
    }
    with pytest.raises(ValueError, match=r"(?i)trust|pin|digest|sha256"):
        compare(ungranted, reopened)


def test_comparison_view_keeps_exact_bw_at_100_and_its_ratio(tmp_path):
    from netlab import compare, readings

    n = 2**28
    shares = (Fraction(n, 2 * n + 1), Fraction(n + 1, 2 * n + 3))
    report = {
        "metrics": ["bac"],
        "placement": "placed",
        "failure_study": "cut",
        "bw_levels": [1],
        "axis": "choice",
        "baseline": "base",
        "claims": {
            "share": {
                "variant": "variant",
                "metric": "bac.bw_at_100",
                "normalization": "ratio",
            },
        },
        "family": ["share"],
        "significance": 0.05,
    }
    jobs = []
    for row, share in zip(("base", "variant"), shares, strict=True):
        remaining, offer = share.as_integer_ratio()
        model = {
            "units": {"resolution": 1},
            "network": {
                "nodes": {"A": {}, "B": {}},
                "links": {
                    "keep": {"ends": ["A", "B"], "capacity": remaining},
                    "cut-me": {"ends": ["A", "B"], "capacity": offer - remaining},
                },
            },
            "domains": {
                "net": {
                    "nodes": "**",
                    "forwarding": {
                        "routing": "centralized_te",
                        "admission": "controlled",
                        "source_allocation": "optimized",
                    },
                },
            },
            "demands": {"d": {"source": "A", "destination": "B", "rate": offer}},
            "failures": {"cut": {"links": "cut-me", "any": 1}},
            "questions": {
                "placed": {"type": "placement", "demands": "d", "failures": "cut"},
            },
        }
        jobs.append(
            ModelJob(
                row,
                model,
                tmp_path / f"{row}.run.json",
                coordinates={"choice": row},
                workers=1,
                **readings(report),
            )
        )
    batch = run_jobs(jobs, report=report)
    plan = batch.study
    view = comparison_view(compare(plan, batch), plan=plan)
    levels = [
        row["readings"]["bac"]["value"]["bandwidth_shares"] for row in view["rows"]
    ]
    assert float(shares[0]) == float(shares[1])
    assert levels == [
        [{"probability": 1, "share": exact(str(share), float(share))}]
        for share in shares
    ]
    denominator = n * (2 * n + 3)
    claim = view["claims"]["share"]
    assert claim["estimate"] == 1.0
    assert claim["exact_estimate"] == exact(f"{denominator + 1}/{denominator}", 1.0)
    assert claim["effect_unit"] is None
    assert "one matched pair" in claim["reason"]
    assert json.loads(json.dumps(view, allow_nan=False)) == view


def test_comparison_view_counts_only_sampled_draws(tmp_path):
    import yaml

    from netlab import compare, readings

    report = {
        "metrics": ["bac"],
        "placement": "cut",
        "failure_study": "cut-bd",
        "bw_levels": [1],
        "axis": "study",
        "baseline": "exact",
    }
    authored = (MODELS / "placement_diamond.yaml").read_text()
    jobs = []
    for row in ("exact", "sampled"):
        model = yaml.safe_load(authored)
        model["failures"]["cut-bd"]["probability"] = 0.001
        if row == "sampled":
            model["questions"]["cut"].update(iterations=4, seed=7)
        jobs.append(
            ModelJob(
                row,
                model,
                tmp_path / f"{row}.run.json",
                names=("cut",),
                coordinates={"study": row},
                workers=1,
                **readings(report),
            )
        )
    batch = run_jobs(jobs, report=report)
    plan = batch.study
    result = compare(plan, batch)
    assert [case.weight for case in batch["exact"]["cut"].cases] == [
        Fraction(999, 1000),
        Fraction(1, 1000),
    ]
    assert sum(case.weight for case in batch["sampled"]["cut"].cases) == 4
    view = comparison_view(result, plan=plan)
    assert {
        row["row"]: row["readings"]["bac"]["value"]["curve"]["draw_count"]
        for row in view["rows"]
    } == {"exact": None, "sampled": "4"}


def test_timeline_view_reads_gate_context_and_violation_units():
    pytest.importorskip("netlab_sim")
    from netlab_model import read_model

    from netlab import run

    outcome = run(read_model(MODELS / "gated_upgrade.yaml"), names="timed", workers=1)[
        "timed"
    ]
    timeline = timeline_view(outcome, 0, 0)
    events = timeline["events"]
    assert [
        (event["element"]["task"][2], event["instant"]["exact"])
        for event in events
        if event["kind"] == "task_start"
    ] == [("B", "0/1"), ("C", "60/1"), ("E", "120/1")]
    wait = next(
        event
        for event in events
        if event["kind"] == "task_wait" and event["element"]["task"][2] == "C"
    )
    (check,) = wait["reason"]["checks"]
    assert check["question"] == "operating/one-more"
    assert [violation["case"] for violation in check["violations"]] == [3, 6]
    for violation in check["violations"]:
        assert violation["state"] == [
            ["upgrade", "nodes", "B"],
            ["upgrade", "nodes", "C"],
        ]
        assert violation["value"] == exact("8/1", 8.0, "Gb/s")
        assert violation["limit"] == exact("0/1", 0.0, "Gb/s")
    assert timeline["lost"] == exact("0/1", 0.0, ["Gb/s", "s"])


def test_typed_launch_values_share_the_sdk_settings_types():
    tags = {
        "integer": {"type": "int", "value": "18446744073709551616"},
        "float": {"type": "float", "value": 1},
        "sign": {"type": "float", "value": "-0.0"},
        "boolean": {"type": "bool", "value": True},
        "missing": {"type": "null", "value": None},
    }
    values = decode_coordinates(tags)
    assert values["integer"] == 2**64 and type(values["integer"]) is int
    assert values["float"] == 1.0 and type(values["float"]) is float
    assert values["sign"].hex() == "-0x0.0p+0"
    assert values["boolean"] is True and values["missing"] is None
    offset_tags = [
        {"type": "fraction", "value": "1/10"},
        {"type": "float", "value": 0.1},
        {"type": "int", "value": "1"},
    ]
    settings = decode_settings(
        {
            "outputs": {"loads": True},
            "time_outputs": {"delivery": True, "tables_at": offset_tags},
            "time_seed": "18446744073709551616",
        }
    )
    assert dict(settings["outputs"]) == {"loads": True}
    assert settings["time_outputs"].delivery is True
    offsets = settings["time_outputs"].tables_at
    assert offsets == (Fraction(1, 10), 0.1, 1)
    assert list(map(type, offsets)) == [Fraction, float, int]
    assert settings["time_seed"] == 2**64
    for invalid in (
        {"type": "int", "value": True},
        {"type": "float", "value": "nan"},
        {"type": "str", "value": 1},
    ):
        with pytest.raises(ValueError):
            decode_coordinate(invalid)
    with pytest.raises(ValueError, match="denominator"):
        decode_settings(
            {
                "time_outputs": {
                    "delivery": False,
                    "tables_at": [{"type": "fraction", "value": "1/0"}],
                }
            }
        )


def test_exact_values_and_strict_json():
    bag = [
        Quantity(Fraction(159, 2), "Gb/s"),
        Fraction(1, 10**400),
        Fraction(10**400),
        0.0,
    ]
    assert json_value(bag) == [
        exact("159/2", 79.5, "Gb/s"),
        exact(f"1/{10**400}", None),
        exact(f"{10**400}/1", None),
        0.0,
    ]
    for invalid in (float("inf"), float("nan"), {1: "not a JSON object field"}):
        with pytest.raises(ValueError):
            json_value({"nested": invalid})
    assert json_value(2**64) == "18446744073709551616"


def test_volume_and_long_time_units():
    assert views._unit_text(("Gb/s", "ms")) == "Mb"
    for unit, threshold in (("s", 600), ("ms", 600_000)):
        assert (
            views._time_text(Fraction(threshold - 1), unit) == f"{threshold - 1} {unit}"
        )
        assert views._time_text(Fraction(threshold), unit) == "10 min"
