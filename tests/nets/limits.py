"""Small random networks with a largest scale and a largest flow.

A network is a tree with some more lines, often several between the same two nodes.
Half of the networks have two nodes in some places, since a boundary is between places.
Capacities are small, or near a large number where one unit is lost in a float. Only
rates are large: no number here sets how much there is to do.
"""

from __future__ import annotations

import random
from copy import deepcopy
from typing import Any

Object = dict[str, Any]
LIMITS = {"nodes": 8, "links": 12, "demands": 3}
_LARGE = (5 * 10**15, 2**52, 2**53, 10**16)


def _amounts(rng: random.Random) -> Any:
    """How a network writes its capacities and its rates."""
    if rng.random() < 0.6:
        sizes = rng.choice([[1, 1, 2, 5, 11, 20], [1, 1.5, 2.5, 4], [3, 4, 5]])
        return lambda: rng.choice(sizes)
    unit = rng.choice(_LARGE)
    return lambda: rng.choice([1, 1, 2, 3]) * unit + rng.choice([-1, 0, 0, 0, 1])


def _links(rng: random.Random, nodes: list[str], amount: Any) -> Object:
    ends = [(rng.choice(nodes[:i]), nodes[i]) for i in range(1, len(nodes))]
    for _ in range(rng.randint(0, LIMITS["links"] - len(ends))):
        ends.append(
            rng.choice(ends) if rng.random() < 0.4 else tuple(rng.sample(nodes, 2))
        )
    found: Object = {}
    for i, (a, b) in enumerate(ends):
        capacity = {a: amount(), b: amount()} if rng.random() < 0.2 else amount()
        found[f"l{i}"] = {"ends": [a, b], "capacity": capacity}
        if rng.random() < 0.2:
            found[f"l{i}"]["metric"] = rng.choice([1, 2, 3])
    return found


def _ends(rng: random.Random, nodes: list[str]) -> Object:
    some = rng.sample(nodes, rng.randint(2, min(4, len(nodes))))
    cut = rng.randint(1, len(some) - 1)
    found: Object = {"source": some[:cut], "destination": some[cut:]}
    if len(some) > 2:
        found["mode"] = "combine"
    return found


def _demand(rng: random.Random, nodes: list[str], amount: Any, first: bool) -> Object:
    found = _ends(rng, nodes) | {"rate": amount()}
    if not first and rng.random() < 0.3:
        # A part of a unit rounds up, so the needs of two cuts grow in other steps. The
        # first demand stays large, or the search would have too many steps to try.
        found["rate"] = rng.choice([0.1, 0.3, 0.7, 1.1])
    if "mode" in found and rng.random() < 0.4:
        found["mode"] = "pairwise"
    if rng.random() < 0.2:
        found["scale"] = rng.choice([0.5, 1.5, 2])
    return found | {"priority": rng.choice([0, 0, 1])}


def renamed(document: Object) -> Object:
    """The same network with the names of its nodes in the opposite order.

    Lines and demands keep their names, so the queue of the demands stays.
    """
    names = sorted(document["network"]["nodes"])
    other = dict(zip(names, reversed(names), strict=True))

    def ends(record: Object) -> Object:
        for end in ("source", "destination"):
            if end in record:
                record[end] = [other[name] for name in record[end]]
        return record

    found = deepcopy(document)
    network = found["network"]
    network["nodes"] = {other[name]: x for name, x in network["nodes"].items()}
    for link in network["links"].values():
        link["ends"] = [other[name] for name in link["ends"]]
        if isinstance(link["capacity"], dict):
            link["capacity"] = {other[n]: x for n, x in link["capacity"].items()}
    for record in (*found["demands"].values(), *found["questions"].values()):
        ends(record)
    return found


def limits(rng: random.Random) -> Object:
    """A network with its two questions, and the same network with other names."""
    nodes = [f"n{i}" for i in range(rng.randint(2, LIMITS["nodes"]))]
    rng.shuffle(nodes)
    amount = _amounts(rng)
    places = {}
    if rng.random() < 0.5:
        count = rng.randint(1, len(nodes))
        places = {name: f"p{rng.randrange(count)}" for name in nodes}
    forwarding: Object = {"routing": "shortest_paths"}
    if rng.random() < 0.7:
        forwarding = {
            **{"routing": "centralized_te", "admission": "controlled"},
            "source_allocation": "optimized",
        }
    step = rng.choice([0.1, 0.25, 0.5, 1])
    most: Object = {"type": "max_scale", "demands": "**", "resolution": step}
    if rng.random() < 0.2:
        most["up_to"] = rng.choice([1, 2, 5])
    count = rng.randint(1, LIMITS["demands"])
    document = {
        "units": {"rate": "Gb/s", "resolution": rng.choice([1, 1, 0.5])},
        "physical": {name: {} for name in sorted(set(places.values()))},
        "network": {
            "nodes": {n: {"location": places[n]} if places else {} for n in nodes},
            "links": _links(rng, nodes, amount),
        },
        "domains": {"net": {"nodes": "**", "forwarding": forwarding}},
        "demands": {f"d{i}": _demand(rng, nodes, amount, i == 0) for i in range(count)},
        "questions": {"most": most, "flow": {"type": "max_flow", **_ends(rng, nodes)}},
    }
    return {"document": document, "renamed": renamed(document)}
