"""The counts of what selections take, and the attributes they can choose by."""

import json

import pytest
from netlab_model import build_model, failure_policy, failure_pool, read_document

from netlab.views import attribute_value_counts, selection_counts

NETWORK = """
physical:
  W: {attrs.kind: metro}
  E: {attrs.kind: metro}
  way: {ends: [W, E], length: 5, attrs.kind: fibre}
network:
  nodes:
    W: {nodes: {r: {count: 2, attrs: {role: leaf, edge: true, slots: 4}}}}
    e: {}
  links:
    a: {ends: ["W/r[1]", e], capacity: 1}
    b: {ends: ["W/r[2]", e], capacity: 1}
domains: {net: {nodes: "**", forwarding: {routing: shortest_paths}}}
demands: {all: {source: "**", destination: e, rate: 1, mode: pairwise}}
failures:
  leaf: {nodes: "**", match: {attrs.role: leaf}, any: 1}
  site: {nodes: W}
  mix:
    modes:
      - {weight: 1, failures: [{links: "**", any: 1}]}
      - {weight: 1, failures: [leaf, {physical: "**", any: 1}]}
      - {weight: 1, failures: []}
questions: {q: {type: placement, demands: "**", failures: leaf}}
"""


def model(text=NETWORK):
    return build_model(read_document(text, name="network.yaml"))


def test_selections_have_the_number_of_their_elements():
    assert selection_counts(model()) == {
        "domains": {"net": {"nodes": 3}},
        "demands": {"all": {"source": 3, "destination": 1}},
        "failures": {
            "leaf": {"nodes": 2},
            "site": {"nodes": 1},
            "mix": {"modes": [[2], [2, 3], []]},
        },
        "questions": {"q": {"demands": 1}},
        "health": {},
    }


def test_attributes_that_sort_elements_have_their_values_and_counts():
    assert attribute_value_counts(model()) == {
        "nodes": {"role": [["leaf", 2]], "edge": [[True, 2]]},
        "links": {},
        "physical": {"kind": [["metro", 2], ["fibre", 1]]},
    }
    many = {"n%d" % i: {"attrs.name": "name %d" % i} for i in range(41)}
    named = model(str({"network": {"nodes": many}}))
    assert attribute_value_counts(named) == {"nodes": {}, "links": {}, "physical": {}}


# A holder with an attribute of its own, six wires under one name, and a flag beside a text.
NESTED = {
    "network": {
        "nodes": {
            "A": {
                "attrs.role": "site",
                "nodes": {
                    "leaf": {"count": 3, "attrs.role": "leaf", "attrs.new": True},
                    "spine": {"count": 2, "attrs.role": "spine", "attrs.new": "true"},
                },
            },
            "B": {"attrs.role": "site", "attrs.slots": 12},
        },
        "links": {
            "fabric": {
                "ends": ["A/leaf", "A/spine"],
                "capacity": 1,
                "attrs.kind": "in",
            },
            "out": {"ends": ["A/spine[1]", "B"], "capacity": 1, "attrs.kind": "out"},
        },
    },
}


@pytest.mark.parametrize(
    ("selection", "size"),
    [
        ({"links": "**"}, 7),
        ({"links": "fabric"}, 6),
        ({"links": "**", "match": {"attrs.kind": "in"}}, 6),
        ({"nodes": "**"}, 6),
        ({"nodes": "*"}, 2),
        ({"nodes": "A"}, 1),
        ({"nodes": ["A", "A/leaf[1]"]}, 2),
        ({"nodes": "A/**"}, 5),
        ({"nodes": "*", "match": {"attrs.role": "site"}}, 2),
        ({"nodes": "**", "match": {"attrs.new": True}}, 3),
        ({"nodes": "**", "match": {"attrs.new": "true"}}, 2),
    ],
)
def test_a_failure_has_the_size_of_its_pool_in_the_model(selection, size):
    one = {**selection, "any": 1}
    modes = [
        {"weight": 1, "failures": ["alone"]},
        {"weight": 1, "failures": [one, one]},
    ]
    built = model(
        json.dumps({**NESTED, "failures": {"alone": one, "mix": {"modes": modes}}})
    )
    (kind,) = selection.keys() - {"match"}
    assert selection_counts(built)["failures"] == {
        "alone": {kind: size},
        "mix": {"modes": [[size], [size, size]]},
    }
    assert len(failure_pool(built, selection).rows) == size
    assert {
        len(sets.members.rows)
        for mode in failure_policy(built, "mix")
        for sets in mode.failures
    } == {size}


def test_an_attribute_value_has_the_count_that_a_match_over_everything_finds():
    built = model(json.dumps(NESTED))
    counts = attribute_value_counts(built)
    assert counts == {
        "nodes": {
            "role": [["leaf", 3], ["spine", 2], ["site", 1]],
            "new": [[True, 3], ["true", 2]],
        },
        "links": {"kind": [["in", 6], ["out", 1]]},
        "physical": {},
    }
    for kind, names in counts.items():
        for name, values in names.items():
            for value, count in values:
                pool = failure_pool(
                    built, {kind: "**", "match": {f"attrs.{name}": value}}
                )
                assert len(pool.rows) == count


@pytest.mark.parametrize(
    ("domain", "counted"),
    [
        ({"nodes": "**"}, {"nodes": 6}),
        ({"nodes": "*"}, {"nodes": 6}),
        ({"nodes": "A"}, {"nodes": 5}),
        ({"nodes": ["A", "A/leaf[1]"]}, {"nodes": 5}),
        ({"nodes": "B", "links": "fabric"}, None),
    ],
)
def test_the_nodes_of_a_routing_domain_are_its_routers(domain, counted):
    routed = {"forwarding": {"routing": "shortest_paths"}, **domain}
    built = model(json.dumps({**NESTED, "domains": {"net": routed}}))
    assert selection_counts(built)["domains"].get("net") == counted


def test_a_model_without_selections_has_empty_sections():
    empty = model("network: {nodes: {a: {}}}")
    assert selection_counts(empty) == {
        "domains": {},
        "demands": {},
        "failures": {},
        "questions": {},
        "health": {},
    }
    assert attribute_value_counts(empty) == {"nodes": {}, "links": {}, "physical": {}}
