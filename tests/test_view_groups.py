"""Groups and parallel wires on one frame, and object rows read from the same input."""

import json
from collections import Counter

import pytest
from netlab_model import build_model

from netlab import ModelJob, StaticSelection, read_run, run, run_jobs, topology, views
from netlab.views import (
    RunExplorer,
    case_view,
    objects,
    preview_topology_view,
    topology_view,
)

_FORWARDING = {"net": {"nodes": "**", "forwarding": {"routing": "shortest_paths"}}}
_POD = {
    "nodes": {"leaf": {"count": 2}, "spine": {"count": 2}},
    "links": {"fabric": {"ends": ["leaf", "spine"], "capacity": 200}},
}
_UPLINKS = {
    "uplink-1": {"ends": ["pod/spine[1]", "spine-plane[1]/super"], "capacity": 400},
    "uplink-2": {"ends": ["pod/spine[2]", "spine-plane[2]/super"], "capacity": 400},
}


def _placement(model, failure, demand):
    source, destination = demand
    return {
        **model,
        "units": {"rate": "Gb/s", "resolution": 1},
        "domains": _FORWARDING,
        "demands": {"d": {"source": source, "destination": destination, "rate": 1}},
        "failures": {"cut": failure},
        "questions": {
            "probe": {"type": "placement", "demands": "d", "failures": "cut"}
        },
    }


def _clos(blueprint):
    """A small three-stage plane, written with blueprints or inline."""
    if blueprint:
        forms = {
            "blueprints": {
                "Pod": _POD,
                "SpinePlane": {"nodes": {"super": {"count": 2}}},
                "Plane": {
                    "nodes": {
                        "pod": {"count": 2, "blueprint": "Pod"},
                        "spine-plane": {"count": 2, "blueprint": "SpinePlane"},
                    },
                    "links": _UPLINKS,
                },
            }
        }
        plane = {"blueprint": "Plane"}
    else:
        forms = {}
        plane = {
            "nodes": {
                "pod": {"count": 2, **_POD},
                "spine-plane": {"count": 2, "nodes": {"super": {"count": 2}}},
            },
            "links": _UPLINKS,
        }
    uplinks = [
        {
            "links": "plane/uplink-1",
            "match": {"ends": [f"plane/pod[{pod}]", "plane/spine-plane[1]"]},
            "set": {"via": f"/trunk-{pod}"},
        }
        for pod in (1, 2)
    ]
    model = {
        **forms,
        "physical": {
            "row": {"count": 2},
            "core": {},
            "trunk-1": {"ends": ["row[1]", "core"]},
            "trunk-2": {"ends": ["row[2]", "core"]},
        },
        "network": {"nodes": {"plane": plane}},
        "rules": [
            {"nodes": "plane/spine-plane", "set": {"location": "/core"}},
            {"nodes": "plane/pod[1]", "set": {"location": "/row[1]"}},
            {"nodes": "plane/pod[2]", "set": {"location": "/row[2]"}},
            *uplinks,
        ],
    }
    return _placement(
        model,
        {"physical": "trunk-1"},
        ("plane/pod[1]/leaf[1]", "plane/pod[2]/leaf[1]"),
    )


_A, _B, _C = "left[1]/A", "right[1]/B", "right[1]/C"


def _use1():
    """USE 1: p and q join A and B in opposite orders; r joins A and C."""
    return _placement(
        {
            "network": {
                "nodes": {
                    "left": {"count": 1, "nodes": {"A": {}}},
                    "right": {"count": 1, "nodes": {"B": {}, "C": {}}},
                },
                "links": {
                    "p": {"ends": [_A, _B], "capacity": {_A: 10, _B: 4}},
                    "q": {"ends": [_B, _A], "capacity": {_A: 2, _B: 7}},
                    "r": {"ends": [_A, _C], "capacity": 5},
                },
            }
        },
        {"links": "p", "from": _B},
        (_A, _B),
    )


def _carriers():
    """Two wires over two carriers between one pair of places."""
    return _placement(
        {
            "physical": {
                "west": {},
                "east": {},
                "path-1": {"ends": ["west", "east"], "length": 18},
                "path-2": {"ends": ["east", "west"], "length": 26},
            },
            "network": {
                "nodes": {"a": {"location": "west"}, "b": {"location": "east"}},
                "links": {
                    "one": {"ends": ["a", "b"], "capacity": 100, "via": "path-1"},
                    "two": {"ends": ["a", "b"], "capacity": 100, "via": "path-2"},
                },
            },
        },
        {"physical": "path-1"},
        ("a", "b"),
    )


def _shared_segment():
    """Two lines over one cut segment; the second can leave the frame."""
    return _placement(
        {
            "physical": {
                "W": {},
                "E": {},
                "X": {},
                "Y": {},
                "west": {"ends": ["W", "X"]},
                "shared": {"ends": ["X", "Y"]},
                "east": {"ends": ["Y", "E"]},
                "r1": {"segments": ["west", "shared", "east"]},
                "r2": {"segments": ["shared"]},
            },
            "network": {
                "nodes": {
                    "A": {"location": "W"},
                    "B": {"location": "E"},
                    "C": {"location": "X"},
                    "D": {"location": "Y"},
                },
                "links": {
                    "first": {"ends": ["A", "B"], "capacity": 10, "via": "r1"},
                    "second": {"ends": ["C", "D"], "capacity": 10, "via": "r2"},
                },
            },
        },
        {"physical": "shared"},
        ("A", "B"),
    )


def _publish(tmp_path, name, model):
    job = ModelJob(name, model, tmp_path / f"{name}.run.json", workers=1)
    run_jobs([job])
    return read_run(job.output)


def _key(holder, family=None, site=None):
    return {"holder": holder, "family": family, "site": site}


def _groups(view):
    return {tuple(group["key"].values()): group for group in view["groups"]}


def _ids(page):
    return [
        tuple(item["ref"]["id"]) if item["ref"]["kind"] == "wire" else item["ref"]["id"]
        for item in page["items"]
    ]


def _check_counts(summary):
    """A summary's case counts are within its shown wires; down and partial are affected."""
    if summary["down"] is not None:
        assert summary["down"] + summary["partial"] <= summary["affected"]
    for name in ("affected", "causes", "loaded"):
        assert summary[name] is None or 0 <= summary[name] <= summary["wires"]


def _check_frame(view, model=None):
    """Conditions 13 and 14: shown counts within totals; a full frame within its estimate.

    Each group's wires to another group or node equal the node entries towards it.
    """
    for group in view["groups"]:
        assert 0 < group["members"]["shown"] <= group["members"]["total"]
        assert 1 <= group["components"] <= group["members"]["shown"]
    nodes = {node["address"]: node["group"] for node in view["topology"]["nodes"]}
    assert sum(group["members"]["shown"] for group in view["groups"]) == sum(
        key is not None for key in nodes.values()
    )
    towards, links = Counter(), Counter()
    for group in view["groups"]:
        _check_counts(group["inside"])
        for item in group["between"]:
            _check_counts(item)
            towards[json.dumps(group["key"]), json.dumps(item["key"])] += item["wires"]
    for node in view["topology"]["nodes"]:
        own = node["group"] or {"kind": "node", "id": node["address"]}
        for item in node["between"]:
            _check_counts(item)
            assert item["key"] != node["group"]
            links[json.dumps(item["key"]), json.dumps(own)] += item["wires"]
    assert links == towards
    for parallel in view["parallels"]:
        counted = parallel["wires"]
        assert 0 < counted["shown"] <= counted["total"] and counted["total"] > 1
    if model is not None:
        graph = views.Graph(topology(model))
        assert graph.small and view["navigation"]["mode"] == "full"
        drawn = [view["topology"], view["groups"], view["parallels"]]
        size = views._encoded_size(drawn, 2**40)
        assert size is not None and size <= graph._estimated_encoded_size()


@pytest.fixture(scope="module")
def clos(tmp_path_factory):
    folder = tmp_path_factory.mktemp("clos")
    return [_publish(folder, f"clos-{form}", _clos(form)) for form in (True, False)]


def test_both_forms_give_the_same_groups_and_frame(clos):
    """Conditions 1 and 2 in part: four branch groups and the cut pod pair."""
    drawn = ("topology", "groups", "parallels", "navigation")
    reopened = [RunExplorer(published).case("probe", 1) for published in clos]
    assert [{name: view[name] for name in drawn} for view in reopened[1:]] == [
        {name: reopened[0][name] for name in drawn}
    ]
    previews = [
        preview_topology_view(published["probe"].cases[1].model) for published in clos
    ]
    for kind in ("physical", "nodes", "wires"):
        first, second = (view["topology"][kind] for view in previews)
        assert [
            {name: value for name, value in row.items() if name != "fields"}
            for row in first
        ] == [
            {name: value for name, value in row.items() if name != "fields"}
            for row in second
        ]
    for name in ("demands", "domains", "effects", "units", "omitted"):
        assert previews[0]["topology"][name] == previews[1]["topology"][name]
    for name in ("groups", "parallels", "navigation"):
        assert previews[0][name] == previews[1][name]

    view = reopened[0]
    assert view["navigation"]["mode"] == "full"
    groups = _groups(view)
    pod = ("plane/pod[1]", None, "row[1]")
    plane = ("plane/spine-plane[1]", None, "core")
    assert set(groups) == {
        pod,
        ("plane/pod[2]", None, "row[2]"),
        plane,
        ("plane/spine-plane[2]", None, "core"),
    }
    assert groups[pod]["label"] == "plane/pod[1]"
    assert groups[pod]["members"] == {"total": 4, "shown": 4, "down": 0, "causes": 0}
    assert groups[pod]["components"] == 1
    # The record has no loads, and a physical cause names no wire.
    assert groups[pod]["inside"] == {
        "wires": 4,
        "down": 0,
        "partial": 0,
        "affected": 0,
        "causes": 0,
        "loaded": None,
    }
    between = {tuple(item["key"].values()): item for item in groups[pod]["between"]}
    assert between[plane] == {
        "key": _key(*plane),
        "wires": 2,
        "down": 2,
        "partial": 0,
        "affected": 2,
        "causes": 0,
        "loaded": None,
    }
    assert groups[plane]["inside"]["wires"] == 0
    assert view["navigation"]["effects"]["down"] == {
        "total": 2,
        "shown": 2,
        "outside": 0,
    }
    assert view["parallels"] == []
    nodes = {node["address"]: node["group"] for node in view["topology"]["nodes"]}
    assert nodes["plane/pod[1]/spine[1]"] == _key(*pod)
    assert nodes["plane/pod[1]"] is None and nodes["plane"] is None
    live = case_view(
        run(build_model(_clos(True)), workers=1)["probe"], 1, include_topology=True
    )
    assert {name: live[name] for name in drawn} == {name: view[name] for name in drawn}
    _check_frame(view, clos[0]["probe"].cases[1].model)

    preview = previews[0]
    case_counts = ("down", "partial", "affected", "causes", "loaded")
    for group in preview["groups"]:
        assert (group["members"]["down"], group["members"]["causes"]) == (None, None)
        assert group["components"] == 1
        assert {group["inside"][name] for name in case_counts} == {None}
        assert {item[name] for item in group["between"] for name in case_counts} == {
            None
        }
    _check_frame(preview, clos[0]["probe"].cases[1].model)


def test_group_rows_and_pair_expansion_keep_the_frame(clos, monkeypatch):
    """Conditions 11 and 12: rows in model order, both end orders, frame unchanged."""
    published = clos[0]
    explorer = RunExplorer(published)
    pod, plane = (
        _key("plane/pod[1]", site="row[1]"),
        _key("plane/spine-plane[1]", site="core"),
    )
    before = explorer.case("probe", 1)

    members = explorer.objects("probe", 1, group=pod)
    assert _ids(members) == [
        "plane/pod[1]/leaf[1]",
        "plane/pod[1]/leaf[2]",
        "plane/pod[1]/spine[1]",
        "plane/pod[1]/spine[2]",
    ]
    pair = explorer.objects("probe", 1, ends=[pod, plane])
    assert pair == explorer.objects("probe", 1, ends=[plane, pod])
    assert pair["total"] == 2
    for item in pair["items"]:
        fields = {"ref", "label", "ends", "state", "effects", "text", "in_frame"}
        assert set(item) == fields
        assert item["text"] == ["down"]
        assert item["effects"] == [["down"], ["down"]]
        assert (item["state"], item["in_frame"]) == ("down", True)
        assert item["ends"] == item["ref"]["id"][1:]
    spine = {"kind": "node", "id": "plane/pod[1]/spine[1]"}
    assert _ids(explorer.objects("probe", 1, ends=[spine, plane])) == _ids(pair)
    assert _ids(explorer.objects("probe", 1, ends=[plane, spine])) == _ids(pair)
    # Filters combine: a group's members are nodes, not wires.
    assert explorer.objects("probe", 1, kind="wire", group=pod)["total"] == 0
    assert explorer.objects("probe", 1, group=pod, query="spine")["total"] == 2
    down = explorer.objects("probe", 1, down=True)
    assert _ids(down) == _ids(pair)
    assert down["total"] == before["navigation"]["effects"]["down"]["total"]
    assert explorer.case("probe", 1) == before

    # In a neighborhood, members outside the frame are still listed.
    monkeypatch.setattr(views.Graph, "_small", lambda graph: False)
    explorer = RunExplorer(published)
    leaf = {"kind": "node", "id": "plane/pod[2]/leaf[1]"}
    framed = explorer.case("probe", 1, focus=leaf)
    shown = {node["address"] for node in framed["topology"]["nodes"]}
    page = explorer.objects("probe", 1, group=pod, frame_focus=leaf)
    assert page["total"] == 4
    assert [item["in_frame"] for item in page["items"]] == [
        item["ref"]["id"] in shown for item in page["items"]
    ]
    assert not all(item["in_frame"] for item in page["items"])
    initial = explorer.objects("probe", 1, group=pod)
    first = explorer.case("probe", 1)
    assert [item["in_frame"] for item in initial["items"]] == [
        item["ref"]["id"] in {node["address"] for node in first["topology"]["nodes"]}
        for item in initial["items"]
    ]
    assert explorer.case("probe", 1, focus=leaf) == framed


def test_parallel_wires_sum_capacity_by_sender_and_mark_incompleteness(monkeypatch):
    """Condition 4: USE 1 in the full frame and with q outside the frame."""
    model = build_model(_use1())
    outcome = run(model, workers=1)["probe"]
    view = case_view(outcome, 1, include_topology=True)
    (parallel,) = view["parallels"]
    assert parallel == {
        "layer": "logical",
        "ends": [_A, _B],
        "wires": {"total": 2, "shown": 2},
        "down": 0,
        "partial": 1,
        "capacity": {
            "complete": True,
            "senders": [
                {
                    "sender": _A,
                    "amount": {"exact": "12/1", "approx": 12.0, "unit": "Gb/s"},
                },
                {
                    "sender": _B,
                    "amount": {"exact": "11/1", "approx": 11.0, "unit": "Gb/s"},
                },
            ],
        },
    }
    wires = {tuple(wire["identity"]): wire for wire in view["topology"]["wires"]}
    assert [d["effects"] for d in wires["p", _A, _B]["directions"]] == [[], ["down"]]
    groups = _groups(view)
    (between,) = groups["left[1]", None, None]["between"]
    # The cut direction B to A names p; the record has no loads.
    assert between == {
        "key": _key("right[1]"),
        "wires": 3,
        "down": 0,
        "partial": 1,
        "affected": 1,
        "causes": 1,
        "loaded": None,
    }
    assert groups["right[1]", None, None]["members"] == {
        "total": 2,
        "shown": 2,
        "down": 0,
        "causes": 0,
    }
    _check_frame(view, outcome.cases[1].model)

    monkeypatch.setattr(views.Graph, "_small", lambda graph: False)
    p = {"kind": "wire", "id": ["p", _A, _B]}
    near = case_view(outcome, 1, include_topology=True, focus=p)
    assert {tuple(wire["identity"]) for wire in near["topology"]["wires"]} == {
        ("p", _A, _B)
    }
    (parallel,) = near["parallels"]
    assert parallel["wires"] == {"total": 2, "shown": 1}
    assert (parallel["down"], parallel["partial"]) == (0, 1)
    assert parallel["capacity"]["complete"] is False
    assert [s["amount"]["exact"] for s in parallel["capacity"]["senders"]] == [
        "10/1",
        "4/1",
    ]
    found = objects(outcome, 1, query="q", frame_focus=p)
    assert found["items"] == [
        {
            # The model orders the ends of q, written from B to A.
            "ref": {"kind": "wire", "id": ["q", _A, _B]},
            "label": f"q ({_A} ↔ {_B})",
            "ends": [_A, _B],
            "state": "up",
            "effects": [[], []],
            "text": [],
            "in_frame": False,
        }
    ]
    assert objects(outcome, 1, query="p", frame_focus=p)["items"][0]["in_frame"]
    assert case_view(outcome, 1, include_topology=True, focus=p) == near
    _check_frame(near)


def test_physical_parallels_count_carriers_without_lengths(tmp_path):
    """A carrier pair has no state or sum, even when one carrier is cut."""
    published = _publish(tmp_path, "carriers", _carriers())
    explorer = RunExplorer(published)
    view = explorer.case("probe", 1)
    logical, physical = view["parallels"]
    assert physical == {
        "layer": "physical",
        "ends": ["west", "east"],
        "wires": {"total": 2, "shown": 2},
        "down": None,
        "partial": None,
    }
    assert (logical["wires"], logical["down"], logical["partial"]) == (
        {"total": 2, "shown": 2},
        1,
        0,
    )
    west, east = ({"kind": "physical", "id": name} for name in ("west", "east"))
    carriers = explorer.objects("probe", 1, ends=[west, east])
    assert carriers == explorer.objects("probe", 1, ends=[east, west])
    assert [
        (item["ref"]["id"], item["ends"], item["state"]) for item in carriers["items"]
    ] == [
        ("path-1", ["west", "east"], None),
        ("path-2", ["east", "west"], None),
    ]
    a, b = ({"kind": "node", "id": name} for name in ("a", "b"))
    assert _ids(explorer.objects("probe", 1, ends=[b, a])) == [
        ("one", "a", "b"),
        ("two", "a", "b"),
    ]
    with pytest.raises(ValueError, match="Both ends"):
        explorer.objects("probe", 1, ends=[a, west])
    _check_frame(view, published["probe"].cases[1].model)


def test_keys_follow_declared_families_and_sites():
    """Condition 10 in part: sites split a family; equal names are not a family."""
    model = build_model(
        {
            "physical": {"X": {}, "Y": {}},
            "network": {
                "nodes": {
                    "plane": {
                        "nodes": {
                            "leaf": {"count": 4},
                            "pod": {
                                "count": 1,
                                "nodes": {"rack": {"count": 2, "nodes": {"tor": {}}}},
                            },
                        }
                    },
                    "east": {"nodes": {"hub": {}}},
                    "west": {"nodes": {"hub": {}}},
                    "solo": {"count": 1},
                },
                "links": {
                    "mesh": {"ends": ["plane/leaf[1]", "plane/leaf[3]"], "capacity": 1},
                    "hubs": {"ends": ["east/hub", "plane/leaf[2]"], "capacity": 1},
                },
            },
            "rules": [
                {"nodes": f"plane/leaf[{index}]", "set": {"location": site}}
                for index, site in ((1, "/X"), (2, "/X"), (3, "/Y"), (4, "/Y"))
            ],
        }
    )
    view = preview_topology_view(model)
    nodes = {node["address"]: node["group"] for node in view["topology"]["nodes"]}
    x, y = _key("plane", "plane/leaf", "X"), _key("plane", "plane/leaf", "Y")
    assert [nodes[f"plane/leaf[{index}]"] for index in range(1, 5)] == [x, x, y, y]
    # The nearest holder that is a family member forms the branch.
    assert nodes["plane/pod[1]/rack[2]/tor"] == _key("plane/pod[1]/rack[2]")
    for single in ("east/hub", "west/hub", "solo[1]", "plane", "plane/pod[1]"):
        assert nodes[single] is None
    groups = _groups(view)
    assert groups["plane", "plane/leaf", "X"]["label"] == "plane/leaf"
    assert groups["plane", "plane/leaf", "X"]["members"] == {
        "total": 2,
        "shown": 2,
        "down": None,
        "causes": None,
    }
    # Entries follow the model order of their first wire.
    assert groups["plane", "plane/leaf", "X"]["between"] == [
        {
            "key": {"kind": "node", "id": "east/hub"},
            "wires": 1,
            "down": None,
            "partial": None,
            "affected": None,
            "causes": None,
            "loaded": None,
        },
        {
            "key": y,
            "wires": 1,
            "down": None,
            "partial": None,
            "affected": None,
            "causes": None,
            "loaded": None,
        },
    ]
    hub = {"kind": "node", "id": "east/hub"}
    assert _ids(objects(model, ends=[hub, x])) == [
        ("hubs", "east/hub", "plane/leaf[2]")
    ]
    assert _ids(objects(model, ends=[x, hub])) == [
        ("hubs", "east/hub", "plane/leaf[2]")
    ]
    assert _ids(objects(model, query="hub", kind="node")) == ["east/hub", "west/hub"]
    _check_frame(view, model)


def test_model_rows_match_the_preview_frame(monkeypatch):
    model = build_model({"network": _use1()["network"]})
    page = objects(model, kind="wire")
    assert [(item["state"], item["in_frame"]) for item in page["items"]] == [
        (None, True)
    ] * 3
    with pytest.raises(ValueError, match="need a case"):
        objects(model, affected=True)
    with pytest.raises(ValueError, match="need a case"):
        objects(model, down=True)
    with pytest.raises(ValueError, match="case_index"):
        objects(model, 0)
    with pytest.raises(TypeError, match="source"):
        objects({"network": {}})

    monkeypatch.setattr(views.Graph, "_small", lambda graph: False)
    r = {"kind": "wire", "id": ["r", _A, _C]}
    near = preview_topology_view(model, focus=r)
    shown = {tuple(wire["identity"]) for wire in near["topology"]["wires"]}
    rows = objects(model, kind="wire", frame_focus=r)
    assert [item["in_frame"] for item in rows["items"]] == [
        tuple(item["ref"]["id"]) in shown for item in rows["items"]
    ]
    # A parallel needs a shown wire: p and q are outside this frame.
    assert shown == {("r", _A, _C)} and near["parallels"] == []


def _summaries():
    """Groups a, b and c and an ungrouped hub; c[2] has no wire.

    a[1] and a[2] meet only through b[1]. One case takes both directions of ab1
    down, cuts red under hb, drops hub to c[1] and takes c[2] down.
    """
    return _placement(
        {
            "physical": {
                "West": {},
                "East": {},
                "red": {"ends": ["West", "East"]},
                "blue": {"ends": ["West", "East"]},
            },
            "network": {
                "nodes": {
                    "a": {"count": 2, "location": "West"},
                    "b": {"count": 2, "location": "East"},
                    "c": {"count": 2},
                    "hub": {"location": "West"},
                },
                "links": {
                    "ab1": {"ends": ["a[1]", "b[1]"], "capacity": 10},
                    "ab2": {"ends": ["b[1]", "a[2]"], "capacity": 10},
                    "bb": {"ends": ["b[1]", "b[2]"], "capacity": 10},
                    "hb": {
                        "ends": ["hub", "b[2]"],
                        "capacity": 9,
                        "via": {"red": 2, "blue": 1},
                    },
                    "hc": {"ends": ["hub", "c[1]"], "capacity": 10},
                },
            },
        },
        {
            "modes": [
                {
                    "weight": 1,
                    "failures": [
                        {"links": "ab1", "from": "a[1]"},
                        {"links": "ab1", "from": "b[1]"},
                        {"physical": "red"},
                        {"links": "hc", "from": "hub", "effect": "drop"},
                        {"nodes": "c[2]"},
                    ],
                }
            ]
        },
        ("hub", "a[2]"),
    )


def _counts(wires, *, down=0, affected=0, causes=0, loaded=0):
    return {
        "wires": wires,
        "down": down,
        "partial": 0,
        "affected": affected,
        "causes": causes,
        "loaded": loaded,
    }


def test_summaries_count_shown_wires_by_causes_effects_and_loads(tmp_path, monkeypatch):
    """С7: every count reads the shown wires, the full causes and the chosen scope."""
    document = _summaries()
    loads = StaticSelection(loads=True)
    outcome = run(build_model(document), workers=1, outputs=loads)["probe"]
    view = case_view(outcome, 1, include_topology=True)
    assert view["navigation"]["mode"] == "full"
    assert view["loads"]["scope"] == {"kind": "domain", "address": "net"}
    assert [
        (row["wire"], row["direction"])
        for row in view["loads"]["value"]
        if row["amount"]["exact"] != "0/1"
    ] == [
        (["ab2", "a[2]", "b[1]"], ["ab2", "b[1]", "a[2]"]),
        (["bb", "b[1]", "b[2]"], ["bb", "b[2]", "b[1]"]),
        (["hb", "b[2]", "hub"], ["hb", "hub", "b[2]"]),
    ]
    ab1 = {"kind": "wire", "id": ["ab1", "a[1]", "b[1]"]}
    assert [cause["ref"] for cause in view["causes"]] == [
        ab1,
        ab1,
        {"kind": "physical", "id": "red"},
        # The model orders the ends of hc in node order.
        {"kind": "wire", "id": ["hc", "c[1]", "hub"]},
        {"kind": "node", "id": "c[2]"},
    ]
    a, b, c = _key(None, "a", "West"), _key(None, "b", "East"), _key(None, "c")
    hub = {"kind": "node", "id": "hub"}
    # Both cut directions of ab1 name one wire. The red cut leaves hb up with
    # lost circuits and names no wire; the drop on hc is neither down nor partial.
    # The only route from hub to a[2] loads ab2, bb and hb from their second ends.
    assert view["groups"] == [
        {
            "key": a,
            "label": "a",
            "members": {"total": 2, "shown": 2, "down": 0, "causes": 0},
            "components": 1,
            "inside": _counts(0),
            "between": [
                {"key": b, **_counts(2, down=1, affected=1, causes=1, loaded=1)}
            ],
        },
        {
            "key": b,
            "label": "b",
            "members": {"total": 2, "shown": 2, "down": 0, "causes": 0},
            "components": 1,
            "inside": _counts(1, loaded=1),
            "between": [
                {"key": a, **_counts(2, down=1, affected=1, causes=1, loaded=1)},
                {"key": hub, **_counts(1, affected=1, loaded=1)},
            ],
        },
        {
            "key": c,
            "label": "c",
            "members": {"total": 2, "shown": 2, "down": 1, "causes": 1},
            "components": 2,
            "inside": _counts(0),
            "between": [{"key": hub, **_counts(1, affected=1, causes=1)}],
        },
    ]
    assert {node["address"]: node["between"] for node in view["topology"]["nodes"]} == {
        "a[1]": [{"key": b, **_counts(1, down=1, affected=1, causes=1)}],
        "a[2]": [{"key": b, **_counts(1, loaded=1)}],
        "b[1]": [{"key": a, **_counts(2, down=1, affected=1, causes=1, loaded=1)}],
        "b[2]": [],
        "c[1]": [],
        "c[2]": [],
        "hub": [
            {"key": b, **_counts(1, affected=1, loaded=1)},
            {"key": c, **_counts(1, affected=1, causes=1)},
        ],
    }
    model = outcome.cases[1].model
    _check_frame(view, model)
    assert "between" not in topology_view(topology(model))["nodes"][0]

    job = ModelJob("summaries", document, tmp_path / "s.run.json", outputs=loads)
    run_jobs([job])
    reopened = RunExplorer(read_run(job.output)).case("probe", 1)
    drawn = ("topology", "groups", "parallels", "navigation", "loads")
    assert {name: reopened[name] for name in drawn} == {
        name: view[name] for name in drawn
    }

    # A preview has no case: structure only, case counts null.
    preview = preview_topology_view(model)
    members = {"total": 2, "shown": 2, "down": None, "causes": None}
    nulls = dict.fromkeys(("down", "partial", "affected", "causes", "loaded"))
    assert [
        (group["components"], group["members"], group["inside"])
        for group in preview["groups"]
    ] == [
        (1, members, {"wires": 0, **nulls}),
        (1, members, {"wires": 1, **nulls}),
        (2, members, {"wires": 0, **nulls}),
    ]
    _check_frame(preview, model)

    # A window without b[1] splits a; its counts keep to the window's wires.
    monkeypatch.setattr(views.Graph, "_small", lambda graph: False)
    west = case_view(
        outcome, 1, include_topology=True, focus={"kind": "physical", "id": "West"}
    )
    assert west["navigation"]["mode"] == "neighborhood"
    shown = {node["address"] for node in west["topology"]["nodes"]}
    assert {"a[1]", "a[2]", "hub"} <= shown and "b[1]" not in shown
    group = _groups(west)[None, "a", "West"]
    assert (group["members"]["shown"], group["components"]) == (2, 2)
    assert group["between"] == []
    _check_frame(west)


def test_summaries_count_every_cause_beyond_the_preview():
    """Nine causes: the case lists eight, and the summaries count all nine."""
    links = {f"w{i}": {"ends": [f"g[{i}]", "hub"], "capacity": 1} for i in range(1, 10)}
    document = _placement(
        {"network": {"nodes": {"g": {"count": 9}, "hub": {}}, "links": links}},
        {"modes": [{"weight": 1, "failures": [{"links": name} for name in links]}]},
        ("g[1]", "hub"),
    )
    outcome = run(build_model(document), workers=1)["probe"]
    view = case_view(outcome, 1, include_topology=True)
    assert (len(view["causes"]), view["navigation"]["omitted"]["causes"]) == (8, 1)
    hub = {"kind": "node", "id": "hub"}
    (group,) = view["groups"]
    nine = {**_counts(9, down=9, affected=9, causes=9), "loaded": None}
    assert group["between"] == [{"key": hub, **nine}]
    nodes = {node["address"]: node["between"] for node in view["topology"]["nodes"]}
    assert nodes["hub"] == [{"key": group["key"], **nine}]
    assert group["components"] == 1
    _check_frame(view, outcome.cases[1].model)


def test_down_and_affected_rows_match_frame_counts(tmp_path, monkeypatch):
    """Condition 11 in part: down rows equal the down count, in and out of frame."""
    published = _publish(tmp_path, "shared", _shared_segment())
    monkeypatch.setattr(views.Graph, "_small", lambda graph: False)
    explorer = RunExplorer(published)
    a = {"kind": "node", "id": "A"}
    view = explorer.case("probe", 1, focus=a)
    effects = view["navigation"]["effects"]["down"]
    assert effects == {"total": 2, "shown": 1, "outside": 1}
    down = explorer.objects("probe", 1, kind="wire", down=True, frame_focus=a)
    assert down["total"] == effects["total"]
    assert [
        (item["ref"]["id"][0], item["state"], item["in_frame"])
        for item in down["items"]
    ] == [
        ("first", "down", True),
        ("second", "down", False),
    ]
    assert sum(item["in_frame"] for item in down["items"]) == effects["shown"]
    outcome = published["probe"]
    assert objects(outcome, 1, kind="wire", down=True, frame_focus=a) == down
    assert explorer.case("probe", 1, focus=a) == view


def test_circuit_loss_is_affected_but_not_down(tmp_path):
    """Condition 9 in part: a partial carrier cut leaves the wire up."""
    model = _placement(
        {
            "physical": {
                "West": {},
                "East": {},
                "red": {"ends": ["West", "East"]},
                "blue": {"ends": ["West", "East"]},
            },
            "network": {
                "nodes": {"A": {"location": "West"}, "B": {"location": "East"}},
                "links": {
                    "wire": {
                        "ends": ["A", "B"],
                        "capacity": 9,
                        "via": {"red": 2, "blue": 1},
                    }
                },
            },
        },
        {"physical": "red"},
        ("A", "B"),
    )
    explorer = RunExplorer(_publish(tmp_path, "circuits", model))
    assert _ids(explorer.objects("probe", 1, kind="wire", affected=True)) == [
        ("wire", "A", "B")
    ]
    assert explorer.objects("probe", 1, down=True)["total"] == 0
    assert explorer.case("probe", 1)["navigation"]["effects"]["down"]["total"] == 0


def test_object_arguments_are_checked(clos):
    explorer = RunExplorer(clos[0])
    pod = _key("plane/pod[1]", site="row[1]")
    total = explorer.objects("probe", 1)["total"]
    assert explorer.objects("probe", 1, offset=total) == {
        "offset": total,
        "total": total,
        "items": [],
    }
    page = explorer.objects("probe", 1, offset=total - 3, limit=64)
    assert page["offset"] + len(page["items"]) <= page["total"]
    for options, message in (
        ({"offset": total + 1}, "beyond"),
        ({"limit": 0}, "limit"),
        ({"limit": 65}, "limit"),
        ({"down": 1}, "down"),
        ({"affected": "yes"}, "affected"),
        ({"kind": "group"}, "kind"),
        ({"group": {**pod, "extra": None}}, "group key"),
        ({"group": {**pod, "site": 1}}, "text or null"),
        ({"group": {**pod, "site": "core"}}, "absent"),
        ({"ends": [pod]}, "two ends"),
        ({"ends": "plane"}, "two ends"),
        ({"ends": [pod, {"kind": "wire", "id": ["x", "a", "b"]}]}, "absent"),
        ({"ends": [pod, {"kind": "demand", "id": "d"}]}, "An end"),
        ({"focus": pod}, "kind and id"),
        ({"frame_focus": pod}, "kind and id"),
    ):
        with pytest.raises(ValueError, match=message):
            explorer.objects("probe", 1, **options)


def test_a_group_key_is_never_a_focus(clos):
    """Condition 12 in part: case views and portable selections refuse a group key."""
    published = clos[0]
    explorer = RunExplorer(published)
    pod = _key("plane/pod[1]", site="row[1]")
    with pytest.raises(ValueError, match="kind and id"):
        explorer.case("probe", 1, focus=pod)
    with pytest.raises(ValueError, match="kind and id"):
        case_view(published["probe"], 1, include_topology=True, focus=pod)
    with pytest.raises(ValueError, match="kind and id"):
        preview_topology_view(published["probe"].cases[1].model, focus=pod)
    case = explorer.case("probe", 1)["ref"]
    selection = {
        "row": published.row,
        "content_sha256": published.content_sha256,
        "case_question": "probe",
        "case": {name: case[name] for name in ("study", "state", "index", "offset")},
        "view": {"layer": "logical", "projection": "plan"},
    }
    with pytest.raises(ValueError, match="group key"):
        explorer.focus_context({**selection, "object": pod})
    # Other invalid objects keep the portable refusal.
    for invalid, field in (
        ({"kind": "node", "id": "plane/absent"}, "object"),
        ({"holder": "plane/pod[1]", "site": "row[1]"}, "object.id"),
    ):
        reply = explorer.focus_context({**selection, "object": invalid})
        assert (reply["status"], reply["field"]) == ("rejected", field)
    node = {"kind": "node", "id": "plane/pod[1]/leaf[1]"}
    assert explorer.focus_context({**selection, "object": node})["status"] == (
        "accepted"
    )


def _page_size(page):
    return views._encoded_size(page, 2**40)


def test_object_pages_fit_the_whole_response_limit(monkeypatch):
    """Condition 13: the whole page, not only its rows, fits in exactly 768 KiB."""
    assert views._PAGE_BYTES == 768 * 1024
    # A page grows by two bytes at a time and has an odd size, so it can fill
    # exactly an odd limit.
    limit = views._PAGE_BYTES - 1
    monkeypatch.setattr(views, "_PAGE_BYTES", limit)

    def single(length):
        return objects(build_model({"network": {"nodes": {"x" * length: {}}}}))

    # Each name character appears twice: in the reference and in the label.
    fixed = _page_size(single(1)) - 2
    largest = (limit - fixed) // 2
    page = single(largest)
    assert _page_size(page) == limit and len(page["items"]) == 1
    with pytest.raises(ValueError, match="response size limit"):
        single(largest + 1)

    # Ten nodes could need a two-digit total; one match still fills the page.
    def among_ten(length):
        # The long name comes first in model order and focuses the frame.
        nodes = {"a" * length: {}, **{f"n{index}": {} for index in range(9)}}
        return objects(build_model({"network": {"nodes": nodes}}), query="a")

    # A name over 128 characters keeps both pages in the same neighborhood.
    fixed = _page_size(among_ten(200)) - 400
    page = among_ten((limit - fixed) // 2)
    assert _page_size(page) == limit and page["total"] == 1
    assert page["items"][0]["in_frame"] is True

    # A second row that does not fit continues on the next page.
    names = ("a" * 200_000, "b" * 200_000)
    model = build_model({"network": {"nodes": dict.fromkeys(names, {})}})
    first = objects(model, kind="node")
    assert (first["total"], _ids(first)) == (2, [names[0]])
    assert _page_size(first) <= limit
    second = objects(model, kind="node", offset=1)
    assert (second["total"], _ids(second)) == (2, [names[1]])


def test_focus_rows_keep_model_order(tmp_path):
    """Rows related to a focus follow the model's table order, not the relation."""
    published = _publish(tmp_path, "shared", _shared_segment())
    explorer = RunExplorer(published)
    order = _ids(explorer.objects("probe", 1, limit=64))
    for focus in (
        {"kind": "wire", "id": ["first", "A", "B"]},
        {"kind": "physical", "id": "r1"},
        {"kind": "physical", "id": "shared"},
        {"kind": "node", "id": "A"},
    ):
        rows = _ids(explorer.objects("probe", 1, focus=focus, limit=64))
        assert rows == [ref for ref in order if ref in rows]
        assert len(rows) > 1
    # A wire's carriers precede its end nodes, as in the model's tables.
    wire = _ids(
        explorer.objects("probe", 1, focus={"kind": "wire", "id": ["first", "A", "B"]})
    )
    assert wire.index("r1") < wire.index("A")
