"""Public checked navigation preserves exact case and topology identities."""

from dataclasses import replace
from importlib import import_module
from types import MappingProxyType

import pytest

from netlab import ModelJob, read_run, run_jobs, views
from netlab.views import RunExplorer, case_view


def _fabric(leaves, spines, cut):
    return {
        "units": {"rate": "Gb/s", "resolution": 1},
        "network": {
            "nodes": {"leaf": {"count": leaves}, "spine": {"count": spines}},
            "links": {
                "fabric": {"ends": ["leaf", "spine"], "capacity": 100, "metric": 1}
            },
        },
        "domains": {
            "fabric": {
                "nodes": "**",
                "forwarding": {"routing": "shortest_paths", "admission": "none"},
            },
        },
        "demands": {
            "replication": {
                "source": "leaf[1]",
                "destination": f"leaf[{leaves}]",
                "rate": 80,
            },
        },
        "failures": {"spine-cut": cut},
        "questions": {
            "replication": {
                "type": "placement",
                "demands": "replication",
                "failures": "spine-cut",
                "max_loss": 0,
            },
        },
    }


@pytest.fixture(scope="module")
def records(tmp_path_factory):
    folder = tmp_path_factory.mktemp("explorer")
    one_cut = {"nodes": "spine[1]"}
    models = {
        "tiny": _fabric(2, 8, one_cut),
        "many": _fabric(2, 13, {"nodes": "spine", "any": 2}),
        "dense": _fabric(80, 16, one_cut),
        "fabric": _fabric(64, 8, one_cut),
    }
    jobs = [
        ModelJob(name, model, folder / f"{name}.run.json", workers=1)
        for name, model in models.items()
    ]
    run_jobs(jobs)
    return {job.row: read_run(job.output) for job in jobs}


def test_case_pages_keep_global_positions_and_small_payloads(records):
    tiny = records["tiny"]
    assert RunExplorer(tiny).case("replication", 1) == case_view(
        tiny["replication"], 1, include_topology=True
    )

    explorer = RunExplorer(records["many"])
    (question,) = explorer.row()["questions"]
    # C(13, 2) two-spine cuts plus the control.
    assert question["case_count"] == 79
    assert question["cases_paged"] is True
    assert len(question["cases"]) == 32
    last = explorer.case_rows("replication", order="case", offset=78)
    assert (last["offset"], last["total"]) == (78, 79)
    (item,) = last["items"]
    assert item["ref"]["offset"] == 78
    assert {cause["element"]["address"] for cause in item["causes"]} == {
        "spine[12]",
        "spine[13]",
    }
    assert explorer.case("replication", 78)["ref"] == item["ref"]
    for options in ({"offset": True}, {"offset": -1}, {"offset": 79}, {"limit": 65}):
        with pytest.raises(ValueError):
            explorer.case_rows("replication", order="case", **options)


def test_dense_graph_focus_search_and_related_pages(records):
    explorer = RunExplorer(records["dense"])
    focus = {"kind": "node", "id": "spine[1]"}
    detail = explorer.case("replication", 1, focus=focus)
    assert detail["navigation"]["focus"] == focus
    assert detail["navigation"]["counts"]["wires"] == 80 * 16
    assert detail["navigation"]["omitted"]["wires"] > 0
    down = detail["navigation"]["effects"]["down"]
    shown = [w for w in detail["topology"]["wires"] if w["state"] == "down"]
    assert down == {"total": 80, "shown": len(shown), "outside": 80 - len(shown)}
    nodes = {item["address"] for item in detail["topology"]["nodes"]}
    assert "spine[1]" in nodes
    assert all(
        set(wire["identity"][1:]) <= nodes for wire in detail["topology"]["wires"]
    )

    related = explorer.objects("replication", 1, kind="wire", focus=focus, offset=64)
    assert related["total"] == 80
    assert len(related["items"]) == 16
    assert len({tuple(item["ref"]["id"]) for item in related["items"]}) == 16
    result = explorer.objects("replication", 1, kind="wire", query="LEAF[64]")
    assert result["total"] == 16
    selected = result["items"][0]["ref"]
    wire = explorer.case("replication", 1, focus=selected)
    assert wire["navigation"]["delay_deferred"] is True
    wire = explorer.case("replication", 1, focus=selected, resolve_delay=True)
    assert wire["navigation"]["delay_deferred"] is False
    assert selected["id"] in [item["identity"] for item in wire["topology"]["wires"]]
    assert explorer.objects("replication", 1, kind="wire", focus=focus, offset=80) == {
        "offset": 80,
        "total": 80,
        "items": [],
    }


def test_default_cut_keeps_both_failed_spines_and_links(records, monkeypatch):
    monkeypatch.setattr(views.Graph, "_small", lambda graph: False)
    explorer = RunExplorer(records["many"])
    case = explorer.case("replication", 78)
    assert case["ref"]["offset"] == 78
    topology = case["topology"]
    assert {node["address"] for node in topology["nodes"]} >= {
        "leaf[1]",
        "leaf[2]",
        "spine[12]",
        "spine[13]",
    }
    assert {tuple(wire) for wire in topology["effects"]["down"]["wires"]} == {
        ("fabric", leaf, spine)
        for leaf in ("leaf[1]", "leaf[2]")
        for spine in ("spine[12]", "spine[13]")
    }
    assert case["navigation"]["effects"]["down"] == {
        "total": 4,
        "shown": 4,
        "outside": 0,
    }
    reading = case["demands"]["value"][0]
    assert reading["offered"]["exact"] == reading["delivered"]["exact"] == "80/1"


def test_cause_byte_budget_keeps_selection_and_facts_continuation(records, monkeypatch):
    # One cause fits with or without the object it names, two do not.
    monkeypatch.setattr(views, "_CAUSE_PREVIEW_BYTES", 160)
    explorer = RunExplorer(records["many"])
    (item,) = explorer.case_rows("replication", order="case", offset=78)["items"]
    assert item["ref"]["offset"] == 78
    assert item["causes_omitted"] == 1
    detail = explorer.case("replication", 78)
    assert detail["ref"] == item["ref"]
    assert detail["navigation"]["omitted"]["causes"] == 1
    remaining = explorer.facts("replication", 78, section="causes", offset=1)
    assert remaining["offset"] == 1 and remaining["total"] == 2
    assert {
        cause["element"]["address"] for cause in (*item["causes"], *remaining["items"])
    } == {
        "spine[12]",
        "spine[13]",
    }


def test_shipped_small_fabric_does_not_change_presentation_on_cut(records):
    run = records["fabric"]
    explorer = RunExplorer(run)
    for index in (0, 1):
        case = explorer.case("replication", index)
        assert case == case_view(run["replication"], index, include_topology=True)
        navigation = case["navigation"]
        assert (navigation["mode"], navigation["focus"]) == ("full", None)
        assert navigation["omitted"] == dict.fromkeys(navigation["counts"], 0)
        assert len(case["topology"]["wires"]) == 512
        assert len(case["down"]) == (65 if index else 0)


def test_focused_route_details_follow_original_order_and_circuits(
    tmp_path, monkeypatch
):
    sites = [f"site-{i:02}" for i in range(21)]
    segments = [f"segment-{i:02}" for i in reversed(range(20))]
    route = "primary-" + "northwest-metro-" * 8 + "trunk"
    carriers = {f"carrier-{i:02}": i + 1 for i in range(17)}
    physical = {name: {} for name in sites}
    physical.update(
        {
            name: {"ends": [a, b], "delay": 1}
            for name, a, b in zip(segments, sites[:-1], sites[1:], strict=True)
        }
    )
    physical.update(
        {name: {"ends": [sites[0], sites[-1]], "delay": 20} for name in carriers}
    )
    physical[route] = {"segments": segments}
    model = {
        "units": {"rate": "Gb/s", "time": "ms", "resolution": 1},
        "physical": physical,
        "network": {
            "nodes": {"A": {"location": sites[0]}, "B": {"location": sites[-1]}},
            "links": {
                "wan": {
                    "ends": ["A", "B"],
                    "capacity": 100,
                    "via": {**carriers, route: 3},
                },
                "spare": {"ends": ["A", "B"], "capacity": 100, "via": route},
            },
        },
        "domains": {
            "net": {"nodes": "**", "forwarding": {"routing": "shortest_paths"}}
        },
        "demands": {"traffic": {"source": "A", "destination": "B", "rate": 80}},
        "failures": {"one-carrier": {"physical": "carrier-16"}},
        "questions": {
            "service": {
                "type": "placement",
                "demands": "traffic",
                "failures": "one-carrier",
            },
        },
    }
    job = ModelJob("service", model, tmp_path / "route.run.json", workers=1)
    run_jobs([job])
    run = read_run(job.output)
    explorer = RunExplorer(run)
    physical_ref = {"kind": "physical", "id": route}
    wire_ref = {"kind": "wire", "id": ["wan", "A", "B"]}
    route_view = explorer.case("service", 0, focus=physical_ref)
    assert route_view["navigation"]["focus_details"] == {"segments": 20}
    route_page = explorer.facts("service", 0, section="segments", focus=physical_ref)
    assert route_page["items"] == [{"address": name} for name in segments]
    assert explorer.case("service", 1, focus=wire_ref)["navigation"][
        "focus_details"
    ] == {"carriers": 18}
    assert explorer.facts(
        "service", 1, section="carriers", focus=wire_ref, offset=16
    ) == {
        "offset": 16,
        "total": 18,
        "items": [
            {"address": "carrier-16", "circuits": 17},
            {"address": route, "circuits": 3},
        ],
    }
    assert explorer.facts(
        "service",
        1,
        section="carriers",
        focus={"kind": "wire", "id": ["spare", "A", "B"]},
    )["items"] == [{"address": route, "circuits": None}]
    assert explorer.facts("service", 1, section="circuits")["items"] == [
        {"link": {"link": "wan"}, "carrier": "carrier-16", "down": 17}
    ]
    partial = explorer.case(
        "service", 1, focus={"kind": "physical", "id": "carrier-16"}
    )
    (focused_wire,) = partial["topology"]["wires"]
    assert len(focused_wire["carriers"]) == 16
    assert {"address": "carrier-16", "circuits": 17} in focused_wire["carriers"]
    assert partial["topology"]["effects"]["physical_down"] == ["carrier-16"]
    for section, focus in (
        ("carriers", None),
        ("segments", wire_ref),
        ("down", physical_ref),
    ):
        with pytest.raises(ValueError, match="focus"):
            explorer.facts("service", 0, section=section, focus=focus)

    topology_module = import_module("netlab.topology")
    make_topology = topology_module.topology

    def repeated_segment(model):
        base = make_topology(model)
        item = base.physical[route]
        physical = {
            **base.physical,
            route: replace(item, segments=(segments[0], *item.segments)),
        }
        return replace(base, physical=MappingProxyType(physical))

    monkeypatch.setattr(topology_module, "topology", repeated_segment)
    repeated = RunExplorer(run)
    assert repeated.facts(
        "service", 0, section="segments", focus=physical_ref, limit=2
    ) == {
        "offset": 0,
        "total": 21,
        "items": [{"address": segments[0]}, {"address": segments[0]}],
    }
