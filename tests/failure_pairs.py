"""Pairs of small random networks whose failures can spread in different ways.

Every line is a fixed part of the design, so the lines that a failure takes down show
which physical elements it reached. The sizes are bounded: two conduits with at most
three carriers each, two chains, two domains and two modes with two sets.
"""

from __future__ import annotations

import random
from copy import deepcopy
from typing import Any

Object = dict[str, Any]
_PLACES = ("/west/x", "/west/y")


def _move(carrier: Object, place: str) -> None:
    """End a carrier in this place, and its fibres in the same corners of it."""
    carrier["ends"] = [place, "/east"]
    for fibre in carrier.get("physical", {}).values():
        corner = fibre["ends"][0].rpartition("/")[2]
        fibre["ends"] = [f"{place}/{corner}", "/east"]


def _conduit(rng: random.Random) -> Object:
    carriers: Object = {}
    for i in range(1, rng.randint(1, 3) + 1):
        carrier: Object = {}
        if rng.random() < 0.4:
            corners = rng.choice([["1"], ["1", "2"], ["1", "2"], ["2", "2"]])
            carrier["physical"] = {
                f"f{j}": {"ends": [corner]} for j, corner in enumerate(corners, 1)
            }
        _move(carrier, rng.choice(_PLACES))
        carriers[f"s{i}"] = carrier
    return {"ends": ["west", "east"], "physical": carriers}


def addresses(physical: Object) -> list[str]:
    """All carriers in the conduits and in other carriers."""
    return [
        address
        for name in ("road", "rail")
        for carrier, body in physical[name]["physical"].items()
        for address in (
            f"{name}/{carrier}",
            *(f"{name}/{carrier}/{fibre}" for fibre in body.get("physical", ())),
        )
    ]


def beside(rng: random.Random, physical: Object) -> list[str]:
    """The carriers of one conduit."""
    name = rng.choice(["road", "rail"])
    return [item for item in addresses(physical) if item.startswith(name + "/")]


def _domain(rng: random.Random, physical: Object, inner: bool = True) -> Object:
    pool = [*addresses(physical), "road", "west/x", "west/y", "duct"]
    found: Object = {"physical": rng.sample(pool, rng.randint(1, 2))}
    if rng.random() < 0.5:
        found["links"] = ["free"]
    if rng.random() < 0.5:
        found["failure"] = {}
    if inner and rng.random() < 0.4:
        found["domains"] = {"inner": _domain(rng, physical, False)}
    return found


def _set(rng: random.Random, physical: Object) -> Object:
    if rng.random() < 0.15:
        return {"domains": "group", "any": 1}
    pool = [*addresses(physical), "road", "west/x", "west/y", "west/x", "west/y"]
    kind = rng.random()
    if kind < 0.3:  # Carriers beside each other can fail what holds them.
        pool = beside(rng, physical)
    elif kind < 0.5:  # So can the corners where their fibres end.
        pool = ["west/x/1", "west/x/2", "west/y/1", "west/y/2"]
    picked = sorted(set(rng.sample(pool, rng.randint(1, min(3, len(pool))))))
    count = rng.choice([1, 1, 2, 3, "all"])
    return {
        "physical": picked,
        "any": count if count == "all" else min(count, len(picked)),
    }


def network(rng: random.Random) -> Object:
    """The varying parts of one network and its failure law."""
    physical: Object = {
        "west": {
            "physical": {name: {"physical": {"1": {}, "2": {}}} for name in ("x", "y")}
        },
        "east": {},
        "road": _conduit(rng),
        "rail": _conduit(rng),
    }
    for chain in ("duct", "loop"):
        pool = rng.choice([["road", "rail"], addresses(physical)])
        physical[chain] = {"segments": [rng.choice(pool)]}
    sets = {name: _set(rng, physical) for name in ("one", "two")}
    modes = rng.choice(
        [
            [(1, ["one"])],
            [(1, ["one", "two"])],
            [(3, ["one"]), (1, ["two"])],
            [(1, ["one", "two"]), (2, [])],
        ]
    )
    return {
        "physical": physical,
        "domains": {"group": _domain(rng, physical), "other": _domain(rng, physical)},
        "sets": sets,
        "modes": [{"weight": weight, "failures": names} for weight, names in modes],
        "expand": rng.random() < 0.4,
        "new line": False,
    }


def edited(rng: random.Random, base: Object) -> tuple[list[str], Object]:
    """The network after one or two edits, each of one kind that people make."""
    found = deepcopy(base)
    physical = found["physical"]
    kinds = []
    for _ in range(rng.choice([1, 1, 2])):
        kind = rng.choice(
            ["ends", "ends", "carrier", "chain", "domain", "sets", "line", "place"]
        )
        kinds.append(kind)
        conduit = physical[rng.choice(["road", "rail"])]["physical"]
        if kind == "ends":  # Two carriers of a conduit change places.
            pair = rng.sample(sorted(conduit), min(2, len(conduit)))
            places = [conduit[name]["ends"][0] for name in pair]
            for name, value in zip(pair, reversed(places), strict=True):
                _move(conduit[name], value)
        elif kind == "place":  # One carrier ends in another place.
            _move(conduit[rng.choice(sorted(conduit))], rng.choice(_PLACES))
        elif kind == "carrier":
            name = f"s{len(conduit) + 1}"
            conduit[name] = {"ends": [rng.choice(_PLACES), "/east"]}
        elif kind == "chain":
            pool = rng.choice([["road", "rail"], addresses(physical)])
            physical[rng.choice(["duct", "loop"])]["segments"] = [rng.choice(pool)]
        elif kind == "domain":
            name = rng.choice(["group", "other"])
            found["domains"][name] = _domain(rng, physical)
        elif kind == "sets":
            sets = found["sets"]
            sets["one"], sets["two"] = sets["two"], sets["one"]
        else:
            found["new line"] = True
    return kinds, found


def document(parts: Object, base: Object) -> Object:
    """The model of a network. ``base`` has the lines that both networks carry."""
    line = {"ends": ["a", "b"], "capacity": 10}
    held = addresses(base["physical"])
    leaves = [a for a in held if not any(b.startswith(a + "/") for b in held)]
    links: Object = {"free": line, "over-duct": line | {"via": "duct"}}
    links["over-loop"] = line | {"via": "loop"}
    for name in leaves:
        links["over-" + name.replace("/", "-")] = line | {"via": name}
    if parts["new line"]:
        links["new"] = line | {"via": "duct"}
    net = {"nodes": "**", "forwarding": {"routing": "shortest_paths"}}
    modes, expand = parts["modes"], parts["expand"]
    return deepcopy(
        {
            "units": {"rate": "Gb/s", "resolution": 1},
            "network": {
                "nodes": {"a": {"location": "west"}, "b": {"location": "east"}},
                "links": links,
            },
            "physical": parts["physical"],
            "domains": {"net": net, **parts["domains"]},
            "demands": {"d": {"source": "a", "destination": "b", "rate": 16}},
            "failures": {
                **parts["sets"],
                "cut": {"modes": modes, "expand_groups": expand},
            },
            "questions": {
                "placed": {"type": "placement", "demands": "**", "failures": "cut"}
            },
        }
    )
