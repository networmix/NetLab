"""NetLab's attrs convention: role, tier, geographic location and their coverage."""

import math

import pytest
from netlab_model import build_model

from netlab import ModelJob, read_run, run, run_jobs, topology, views
from netlab.views import (
    RunExplorer,
    case_view,
    preview_topology_view,
    topology_view,
)

_FORWARDING = {"net": {"nodes": "**", "forwarding": {"routing": "shortest_paths"}}}


def _reject(kind, address, field, reason):
    return {"ref": {"kind": kind, "id": address}, "field": field, "reason": reason}


def _geo(latitude, longitude, inherited_from=None):
    return {
        "latitude": latitude,
        "longitude": longitude,
        "inherited_from": inherited_from,
    }


def _node_geo(latitude, longitude, inherited_from=None):
    return {
        **_geo(latitude, longitude, inherited_from),
        "source": "own" if inherited_from is None else "place",
    }


def _declarations():
    """Places and nodes with valid, boundary, zero and invalid declarations."""
    return {
        "physical": {
            "metro": {
                "attrs": {"lat": 39.5, "lon": -105.25},
                "physical": {
                    "pop": {"physical": {"hall": {}}},
                    "rack": {"attrs": {"lat": 40, "lon": -104}},
                    "bad": {
                        "attrs": {"lat": "39.7", "lon": -105},
                        "physical": {"room": {}},
                    },
                },
            },
            "zero": {"attrs": {"lat": 0, "lon": 0}},
            "north": {"attrs": {"lat": 90, "lon": 180}},
            "south": {"attrs": {"lat": -90.0, "lon": -180}},
            "beyond": {"attrs": {"lat": 90.5, "lon": 0}},
            "west": {"attrs": {"lat": 0, "lon": -180.5}},
            "flag": {"attrs": {"lat": True, "lon": 0}},
            "half": {"attrs": {"lat": 10}, "physical": {"inner": {}}},
            "plain": {"attrs": {"kind": "metro"}},
        },
        "network": {
            "nodes": {
                # The names mislead: the declared role and tier decide.
                "leaf": {
                    "location": "metro/pop/hall",
                    "attrs": {"role": "spine", "tier": 1},
                },
                "spine": {
                    "location": "metro/rack",
                    "attrs": {"role": "spine", "tier": 2},
                },
                "own": {"location": "metro/pop/hall", "attrs": {"lat": 1, "lon": 2}},
                "partial": {"location": "metro", "attrs": {"lon": 5}},
                "inside-bad": {"location": "metro/bad/room"},
                "core": {"attrs": {"role": 3, "tier": "core"}},
                "text": {"attrs": {"tier": "1"}},
                "fraction": {"attrs": {"tier": 1.5}},
                "boolean": {"attrs": {"role": True, "tier": True}},
                "zero-tier": {"attrs": {"tier": 0}},
                "bare": {"location": "plain"},
            }
        },
    }


# Refusals follow the fields, then the model's address order.
_REJECTED = [
    _reject("node", "boolean", "attrs.role", "must be a string"),
    _reject("node", "core", "attrs.role", "must be a string"),
    _reject("node", "boolean", "attrs.tier", "must be an integer of at least 1"),
    _reject("node", "core", "attrs.tier", "must be an integer of at least 1"),
    _reject("node", "fraction", "attrs.tier", "must be an integer of at least 1"),
    _reject("node", "text", "attrs.tier", "must be an integer of at least 1"),
    _reject("node", "zero-tier", "attrs.tier", "must be an integer of at least 1"),
    _reject("node", "partial", "attrs.lat", "is required with attrs.lon"),
    _reject("physical", "beyond", "attrs.lat", "must be a number from -90 to 90"),
    _reject("physical", "flag", "attrs.lat", "must be a number from -90 to 90"),
    _reject("physical", "metro/bad", "attrs.lat", "must be a number from -90 to 90"),
    _reject("physical", "west", "attrs.lon", "must be a number from -180 to 180"),
    _reject("physical", "half", "attrs.lon", "is required with attrs.lat"),
]


def _by_address(view, kind):
    return {item["address"]: item for item in view["topology"][kind]}


def test_declared_role_tier_and_location_in_the_full_frame():
    view = preview_topology_view(build_model(_declarations()))
    assert view["navigation"]["mode"] == "full"
    nodes = _by_address(view, "nodes")
    assert {name: (node["role"], node["tier"]) for name, node in nodes.items()} == {
        "leaf": ("spine", 1),
        "spine": ("spine", 2),
        "own": (None, None),
        "partial": (None, None),
        "inside-bad": (None, None),
        "core": (None, None),
        "text": (None, None),
        "fraction": (None, None),
        "boolean": (None, None),
        "zero-tier": (None, None),
        "bare": (None, None),
    }
    assert {name: node["geo_location"] for name, node in nodes.items()} == {
        # Two levels up from the node's site.
        "leaf": _node_geo(39.5, -105.25, "metro"),
        # A nested place's own pair takes precedence over its holder's.
        "spine": _node_geo(40, -104, "metro/rack"),
        "own": _node_geo(1, 2),
        # An incomplete own pair is refused, not replaced by the site's pair.
        "partial": None,
        # A refused place gives its contents no location.
        "inside-bad": None,
        "core": None,
        "text": None,
        "fraction": None,
        "boolean": None,
        "zero-tier": None,
        "bare": None,
    }
    places = {
        name: item["geo_location"]
        for name, item in _by_address(view, "physical").items()
    }
    assert places == {
        "metro": _geo(39.5, -105.25),
        "metro/pop": _geo(39.5, -105.25, "metro"),
        "metro/pop/hall": _geo(39.5, -105.25, "metro"),
        "metro/rack": _geo(40, -104),
        "metro/bad": None,
        "metro/bad/room": None,
        "zero": _geo(0, 0),
        "north": _geo(90, 180),
        "south": _geo(-90.0, -180),
        "beyond": None,
        "west": None,
        "flag": None,
        "half": None,
        "half/inner": None,
        "plain": None,
    }
    assert view["navigation"]["attributes"] == {
        "role": {"available": 2, "total": 11},
        "tier": {"available": 2, "total": 11},
        "geo_location": {"available": 7, "total": 15},
        # Each refusal is reported once at its source, not for its contents.
        "rejected": _REJECTED,
    }


def test_coverage_and_refusals_cover_the_model_in_a_neighborhood(monkeypatch):
    model = build_model(_declarations())
    full = preview_topology_view(model)["navigation"]["attributes"]
    monkeypatch.setattr(views.Graph, "_small", lambda graph: False)
    near = preview_topology_view(model, focus={"kind": "node", "id": "leaf"})
    assert near["navigation"]["mode"] == "neighborhood"
    assert near["navigation"]["attributes"] == full
    shown = _by_address(near, "physical")
    nodes = _by_address(near, "nodes")
    # The source of an inherited pair is named even when it is outside the frame.
    assert "metro" not in shown and "beyond" not in shown
    assert nodes["leaf"]["geo_location"] == _node_geo(39.5, -105.25, "metro")
    assert shown["metro/pop/hall"]["geo_location"] == _geo(39.5, -105.25, "metro")
    # A response can be changed without changing a later one.
    near["navigation"]["attributes"]["rejected"][0]["ref"]["id"] = "changed"
    again = preview_topology_view(model, focus={"kind": "node", "id": "leaf"})
    assert again["navigation"]["attributes"] == full


def test_a_model_without_attributes_has_zero_coverage():
    view = preview_topology_view(
        build_model({"physical": {"hall": {}}, "network": {"nodes": {"A": {}}}})
    )
    assert view["navigation"]["attributes"] == {
        "role": {"available": 0, "total": 1},
        "tier": {"available": 0, "total": 1},
        "geo_location": {"available": 0, "total": 1},
        "rejected": [],
    }


def _pod(form):
    """The same pod written through a blueprint and as a flat declaration."""
    leaf = {"attrs": {"role": "leaf", "tier": 2}}
    spine = {"attrs": {"role": "spine", "tier": 1}}
    fabric = {"fabric": {"ends": ["leaf", "spine"], "capacity": 1}}
    physical = {
        "metro": {
            "attrs": {"lat": 39.5, "lon": -105.25},
            "physical": {"hall": {}},
        }
    }
    if form == "blueprint":
        return {
            "physical": physical,
            "blueprints": {
                "Leaf": leaf,
                "Pod": {
                    "nodes": {
                        "leaf": {"count": 2, "blueprint": "Leaf"},
                        "spine": spine,
                    },
                    "links": fabric,
                },
            },
            "network": {
                "nodes": {"pod": {"location": "metro/hall", "blueprint": "Pod"}}
            },
        }
    return {
        "physical": physical,
        "network": {
            "nodes": {
                "pod": {
                    "location": "metro/hall",
                    "nodes": {"leaf": {"count": 2, **leaf}, "spine": spine},
                    "links": fabric,
                }
            }
        },
    }


def test_both_written_forms_give_the_same_nonzero_coverage():
    views_by_form = [
        preview_topology_view(build_model(_pod(form))) for form in ("blueprint", "flat")
    ]
    blueprint, flat = views_by_form

    def effective_nodes(view):
        return [
            {name: value for name, value in node.items() if name != "fields"}
            for node in view["topology"]["nodes"]
        ]

    assert effective_nodes(blueprint) == effective_nodes(flat)
    assert (
        blueprint["topology"]["nodes"][1]["fields"]
        != flat["topology"]["nodes"][1]["fields"]
    )
    assert blueprint["topology"]["physical"] == flat["topology"]["physical"]
    assert blueprint["navigation"]["attributes"] == flat["navigation"]["attributes"]
    assert blueprint["navigation"]["attributes"] == {
        "role": {"available": 3, "total": 4},
        "tier": {"available": 3, "total": 4},
        "geo_location": {"available": 2, "total": 2},
        "rejected": [],
    }
    nodes = _by_address(blueprint, "nodes")
    assert {name: (n["role"], n["tier"]) for name, n in nodes.items()} == {
        "pod": (None, None),
        "pod/leaf[1]": ("leaf", 2),
        "pod/leaf[2]": ("leaf", 2),
        "pod/spine": ("spine", 1),
    }
    assert nodes["pod/leaf[1]"]["geo_location"] == _node_geo(39.5, -105.25, "metro")


def _placement(demand):
    source, destination = demand
    return {
        "units": {"rate": "Gb/s", "resolution": 1},
        "physical": {
            "west": {"attrs": {"lat": 47.6, "lon": -122.3}},
            "east": {"attrs": {"lat": 40.7}},
            "trunk": {"ends": ["west", "east"]},
        },
        "network": {
            "nodes": {
                "edge": {"location": "west", "attrs": {"role": "leaf", "tier": 3}},
                "core": {
                    "count": 2,
                    "location": "east",
                    "attrs": {"role": "spine", "tier": 1},
                },
            },
            "links": {
                "uplink": {"ends": ["edge", "core"], "capacity": 10, "via": "trunk"}
            },
        },
        "domains": _FORWARDING,
        "demands": {"d": {"source": source, "destination": destination, "rate": 1}},
        "failures": {"cut": {"physical": "trunk"}},
        "questions": {
            "probe": {"type": "placement", "demands": "d", "failures": "cut"}
        },
    }


def _readings(view):
    return {
        "nodes": {
            node["address"]: (node["role"], node["tier"], node["geo_location"])
            for node in view["topology"]["nodes"]
        },
        "physical": {
            item["address"]: item["geo_location"]
            for item in view["topology"]["physical"]
        },
        "attributes": view["navigation"]["attributes"],
    }


_CASE_READINGS = {
    "nodes": {
        "edge": ("leaf", 3, _node_geo(47.6, -122.3, "west")),
        "core[1]": ("spine", 1, None),
        "core[2]": ("spine", 1, None),
    },
    "physical": {"west": _geo(47.6, -122.3), "east": None, "trunk": None},
    "attributes": {
        "role": {"available": 3, "total": 3},
        "tier": {"available": 3, "total": 3},
        "geo_location": {"available": 1, "total": 3},
        "rejected": [
            _reject("physical", "east", "attrs.lon", "is required with attrs.lat")
        ],
    },
}


def test_cases_with_and_without_effects_carry_the_same_attributes(tmp_path):
    model = _placement(("edge", "core[1]"))
    job = ModelJob("probe", model, tmp_path / "probe.run.json", workers=1)
    run_jobs([job])
    published = read_run(job.output)
    explorer = RunExplorer(published)
    live = run(build_model(model), workers=1)["probe"]
    control, cut = explorer.case("probe", 0), explorer.case("probe", 1)
    assert control["navigation"]["effects"]["down"]["total"] == 0
    assert cut["navigation"]["effects"]["down"]["total"] == 2
    preview = preview_topology_view(build_model(model))
    for view in (
        preview,
        control,
        cut,
        case_view(published["probe"], 1, include_topology=True),
        case_view(live, 0, include_topology=True),
        case_view(live, 1, include_topology=True),
    ):
        assert _readings(view) == _CASE_READINGS


def test_tier_does_not_follow_demands():
    """Condition 3: moving demand ends keeps each declared tier and role."""
    readings = [
        _readings(preview_topology_view(build_model(_placement(demand))))["nodes"]
        for demand in (("edge", "core[1]"), ("core[1]", "core[2]"))
    ]
    assert readings[0] == readings[1] == _CASE_READINGS["nodes"]


def test_a_drawing_names_each_source_of_the_map_once(tmp_path):
    model = _placement(("edge", "core[1]"))
    places = model["physical"]
    places["north"] = {"attrs": {"data_source": "Example Survey, Road Atlas"}}
    places["south"] = {"attrs": {"data_source": "Example Survey, Road Atlas"}}
    places["trunk"]["attrs.data_source"] = "Cable Office, Routes"
    places["blank"] = {"attrs": {"data_source": " "}}
    places["number"] = {"attrs": {"data_source": 7}}
    named = ["Cable Office, Routes", "Example Survey, Road Atlas"]
    built = build_model(model)
    assert topology_view(built)["data_sources"] == named
    near = topology_view(built, focus={"kind": "node", "id": "edge"})
    assert near["data_sources"] == named
    preview = preview_topology_view(built)
    assert preview["topology"]["data_sources"] == named
    assert preview["navigation"]["attributes"]["rejected"][-2:] == [
        _reject("physical", name, "attrs.data_source", "must be a nonempty string")
        for name in ("blank", "number")
    ]
    job = ModelJob("probe", model, tmp_path / "probe.run.json", workers=1)
    run_jobs([job])
    assert RunExplorer(read_run(job.output)).record_map()["data_sources"] == named
    assert topology_view(build_model(_declarations()))["data_sources"] == []


def test_the_explicit_full_form_keeps_its_contract():
    model = build_model(_declarations())
    full = topology_view(topology(model))
    assert set(full) == {
        "physical",
        "nodes",
        "wires",
        "demands",
        "domains",
        "effects",
        "units",
        "omitted",
        "map_group_chord",
        "data_sources",
    }
    assert full["map_group_chord"] == pytest.approx(2 * math.sin(1 / (2 * 6371.0088)))
    for node in full["nodes"]:
        assert set(node) == {
            "address",
            "site",
            "holder",
            "is_leaf",
            "wires",
            "demands",
            "label",
            "asn",
            "role",
            "family",
            "geo_location",
            "fields",
        }
    for item in full["physical"]:
        assert {"geo_location", "fields"} <= item.keys()


@pytest.mark.parametrize(
    ("attrs", "role", "tier"),
    [
        ({"role": "", "tier": 1}, "", 1),
        ({"role": "spine", "tier": 2**60}, "spine", str(2**60)),
        ({"role": "spine", "tier": -1}, "spine", None),
    ],
)
def test_role_is_any_string_and_tier_any_integer_from_one(attrs, role, tier):
    view = preview_topology_view(
        build_model({"network": {"nodes": {"A": {"attrs": attrs}}}})
    )
    (node,) = view["topology"]["nodes"]
    assert (node["role"], node["tier"]) == (role, tier)


def test_full_frame_estimate_covers_declared_attributes():
    """A full frame stays within the estimate that admitted it."""
    role = "r" * 4096
    model = build_model(
        {
            "physical": {
                "metro": {
                    "attrs": {"lat": -12.345678901234567, "lon": 123.45678901234567},
                    "physical": {"hall": {}},
                }
            },
            "network": {
                "nodes": {
                    "n": {
                        "count": 8,
                        "location": "metro/hall",
                        "attrs": {"role": role, "tier": 2**60},
                    }
                }
            },
        }
    )
    graph = views.Graph(topology(model))
    view = preview_topology_view(model)
    assert graph.small and view["navigation"]["mode"] == "full"
    assert {node["role"] for node in view["topology"]["nodes"]} == {role}
    size = views._encoded_size(view["topology"], 2**40)
    assert size is not None and size <= graph._estimated_encoded_size()


@pytest.mark.parametrize("own", [False, True])
@pytest.mark.parametrize("site", ["same", "same/hall"])
def test_origin_does_not_follow_shared_names(site, own):
    """A node named like its site, or like the site's holder, keeps its origin."""
    pair = {"lat": 1, "lon": 2}
    node = {"location": site, "attrs": {"lat": 3, "lon": 4} if own else {}}
    view = preview_topology_view(
        build_model(
            {
                "physical": {"same": {"attrs": pair, "physical": {"hall": {}}}},
                "network": {"nodes": {"same": node}},
            }
        )
    )
    (located,) = view["topology"]["nodes"]
    assert located["geo_location"] == (
        _node_geo(3, 4) if own else _node_geo(1, 2, "same")
    )
    places = _by_address(view, "physical")
    assert places["same"]["geo_location"] == _geo(1, 2)
    assert places["same/hall"]["geo_location"] == _geo(1, 2, "same")
