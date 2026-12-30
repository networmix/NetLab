"""Small random networks with failures, and edits of them that people make.

All traffic goes from a to b. Direct lines run over the parts of two conduits, and one
path over m is used when all of them are gone. Every line is a fixed part of the
design, so the lines that a failure takes down show which physical elements it reached.

The sizes are bounded by ``LIMITS``. A number that sets a size, such as ``any``,
``iterations`` or a time, never comes from a wide range.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from copy import deepcopy
from typing import Any

from . import limits
from .reference import Network, Unread

Object = dict[str, Any]
LIMITS = {"nodes": 8, "links": 12, "physical": 40, "outcomes": 64, "horizon": 20}
LIMITS |= {"iterations": 4}
_EFFECTS = ("down", "drop")
_PLACES = ("/west/x", "/west/y")
# Every number of equal lines up to the limit divides this rate, so no share is rounded.
RATE = 360360


def _move(carrier: Object, place: str) -> None:
    """End a carrier in this place, and its fibres in the same corners of it."""
    carrier["ends"] = [place, "/east"]
    for fibre in carrier.get("physical", {}).values():
        corner = fibre["ends"][0].rpartition("/")[2]
        fibre["ends"] = [f"{place}/{corner}", "/east"]


def _conduit(rng: random.Random, most: int, nested: bool) -> Object:
    carriers: Object = {}
    for i in range(1, rng.randint(1, most) + 1):
        carrier: Object = {}
        if nested and rng.random() < 0.4:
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


def _beside(rng: random.Random, physical: Object) -> list[str]:
    """The carriers of one conduit, mostly the first, so that two causes meet there."""
    name = rng.choice(["road", "road", "road", "rail"])
    return [item for item in addresses(physical) if item.startswith(name + "/")]


def _leaves(physical: Object) -> list[str]:
    held = addresses(physical)
    return [a for a in held if not any(b.startswith(a + "/") for b in held)]


def _line(carrier: str) -> str:
    return "over-" + carrier.replace("/", "-")


def _lines(physical: Object) -> list[str]:
    """The direct lines of a network, which its edits keep."""
    return ["over-duct", "over-loop", *map(_line, _leaves(physical))]


def _domain(
    rng: random.Random, physical: Object, lines: list[str], name: str
) -> Object:
    """A group, at times around others: held ones two levels deep, or ``other``."""
    pool = [*addresses(physical), "road", "west/x", "west/y", "duct"]
    found: Object = {"physical": rng.sample(pool, rng.randint(1, 2))}
    if rng.random() < 0.4:
        found["links"] = [rng.choice(lines)]
    if rng.random() < 0.2:
        found["nodes"] = ["m"]
    if rng.random() < 0.5:
        found["failure"] = {}
    if name == "group" and rng.random() < 0.2:
        found["domains"] = ["other"]
    elif name != "deep" and rng.random() < 0.4:
        inside = "deep" if name == "inner" else "inner"
        found["domains"] = {inside: _domain(rng, physical, lines, inside)}
    return found


def _pick(rng: random.Random, size: int, weighted: bool) -> Object:
    """How many of a pool fail."""
    kind = rng.random()
    if kind < 0.15:
        return {"probability": rng.choice([0, 0.25, 0.5, 1])}
    if kind < 0.3:
        return {"any": "all"}
    if size == 1 and kind < 0.5:
        return {}
    found: Object = {"any": min(rng.choice([1, 1, 2, 3]), size)}
    if weighted and rng.random() < 0.4:
        found["weight_by"] = "attrs.risk"
    return found


def _set(rng: random.Random, physical: Object, lines: list[str]) -> Object:
    kind = rng.random()
    effect: Object = {}
    if rng.random() < 0.25:
        effect["effect"] = rng.choice(["down", "drop", "drop"])
    if kind < 0.1:
        return {"domains": ["group"], **_pick(rng, 1, False), **effect}
    if kind < 0.15:
        return {"nodes": ["m"], **_pick(rng, 1, False), **effect}
    if kind < 0.35:
        picked = sorted(rng.sample(lines, rng.randint(1, min(3, len(lines)))))
        if rng.random() < 0.4:
            effect |= {"from": rng.choice("ab")}
        elif rng.random() < 0.2:
            return {"links": "**", "any": 1, **effect}
        return {"links": picked, **_pick(rng, len(picked), True), **effect}
    pool = [*addresses(physical), "road", "west/x", "west/y", "west/x", "west/y"]
    weighted = False
    if kind < 0.6:  # Carriers beside each other can fail what holds them.
        pool, weighted = _beside(rng, physical), True
    elif kind < 0.7:  # So can the corners where their fibres end.
        pool = ["west/x/1", "west/x/2", "west/y/1", "west/y/2"]
    picked = sorted(set(rng.sample(pool, rng.randint(1, min(3, len(pool))))))
    if weighted and rng.random() < 0.15:
        return {"physical": picked, "match": {"attrs.risk": 1}, "any": "all", **effect}
    return {"physical": picked, **_pick(rng, len(picked), weighted), **effect}


def _fixed(rng: random.Random, physical: Object, lines: list[str]) -> Object:
    """A set with one outcome, as an outage needs."""
    if rng.random() < 0.4:  # It can meet another cause in the same conduit.
        return {"physical": [rng.choice(_beside(rng, physical))]}
    found = _set(rng, physical, lines)
    for key in ("probability", "weight_by", "match"):
        found.pop(key, None)
    # A time question refuses a dropped domain and one direction that is down.
    if "domains" in found:
        found.pop("effect", None)
    if "from" in found:
        found["effect"] = "drop"
    if found.get("links") == "**":
        found["links"] = [rng.choice(lines)]
    return found | {"any": "all"}


def _clock(rng: random.Random) -> Object:
    """Constant times, so that the faults of a run are known from the document."""
    return {
        "time_to_failure": {"mean": rng.randint(2, 7), "distribution": "constant"},
        "time_to_repair": {"mean": rng.randint(0, 4), "distribution": "constant"},
    }


def _outage(rng: random.Random, horizon: int) -> Object:
    start = rng.randrange(horizon - 1)
    found = {"failures": rng.choice(["three", "four"]), "start": start}
    if rng.random() < 0.8:
        found["end"] = rng.randint(start + 1, horizon)
    return found


def _drawn(rng: random.Random, physical: Object, lines: list[str]) -> Object:
    kind = rng.random()
    if kind < 0.1:
        return {"nodes": ["m"]}
    if kind < 0.35:
        return {"links": sorted(rng.sample(lines, rng.randint(1, 2)))}
    pool = rng.choice(
        [_beside(rng, physical), addresses(physical), ["west/x/1", "duct"]]
    )
    found = {"physical": sorted(rng.sample(pool, rng.randint(1, min(3, len(pool)))))}
    return found | ({"match": {"attrs.risk": 1}} if rng.random() < 0.15 else {})


def _time(rng: random.Random, physical: Object, lines: list[str]) -> Object:
    horizon = rng.randint(6, 12)
    found: Object = {"horizon": horizon}
    if rng.random() < 0.7:
        found["failures"] = "cut"
    if rng.random() < 0.7:
        found["outages"] = [_outage(rng, horizon) for _ in range(rng.choice([1, 1, 2]))]
    if rng.random() < 0.4 or len(found) == 1:
        found["random_failures"] = _drawn(rng, physical, lines)
        found |= {"iterations": rng.randint(1, 3), "seed": rng.randrange(100)}
    return found


def _network(rng: random.Random) -> Object:
    physical: Object = {
        "west": {
            "physical": {name: {"physical": {"1": {}, "2": {}}} for name in ("x", "y")}
        },
        "east": {},
        "road": _conduit(rng, 3, True),
        "rail": _conduit(rng, 2, False),
    }
    for chain in ("duct", "loop"):
        pool = rng.choice([["road", "rail"], addresses(physical)])
        physical[chain] = {"segments": [rng.choice(pool)]}
    lines = _lines(physical)
    sets = {name: _set(rng, physical, lines) for name in ("one", "two")}
    sets |= {name: _fixed(rng, physical, lines) for name in ("three", "four")}
    modes = rng.choice(
        [
            [(1, ["one"])],
            [(1, ["one", "two"])],
            [(3, ["one"]), (1, ["two"])],
            [(1, ["one", "two"]), (2, [])],
            [(0, ["one"]), (2, ["two"])],
        ]
    )
    effects = [rng.choice([{}] * 8 + [{"effect": e} for e in _EFFECTS]) for _ in modes]
    edit_other_domains = rng.random() < 0.4
    domains = {n: _domain(rng, physical, lines, n) for n in ("group", "other")}
    parts = {
        "place of m": rng.choice(["west", "west/x", "west/y", "west/y/1"]),
        "physical": physical,
        "domains": domains,
        "sets": sets,
        "modes": [
            {"weight": weight, "failures": names, **effect}
            for (weight, names), effect in zip(modes, effects, strict=True)
        ],
        "edit other domains": edit_other_domains,
        "inline": rng.random() < 0.2,
        "new line": False,
        "capacity": rng.choice([RATE // 8, RATE // 4, RATE]),
        "risks": {name: rng.choice([1, 1, 2, 3, 0]) for name in ("s1", "s2")},
        "clocks": {name: _clock(rng) for name in ("s1", "s2", "other")},
        "time": _time(rng, physical, lines),
    }
    _settle(parts)
    return parts


def _settle(parts: Object) -> None:
    """Ask in time only about a law that a time question accepts."""
    time = parts["time"]
    for mode in parts["modes"]:
        for item in (parts["sets"][name] for name in mode["failures"]):
            effect = item.get("effect", mode.get("effect"))
            refused = effect == "drop" if "domains" in item else "from" in item
            refused &= "domains" in item or effect != "drop"
            if refused and "failures" in time:
                del time["failures"]
                if "outages" not in time and "random_failures" not in time:
                    time["outages"] = [{"failures": "three", "start": 1}]


def _overlap(parts: Object) -> None:
    """Let the failure of a run hold what an outage from the start holds as well."""
    time = parts["time"]
    if "failures" in time and "outages" in time:
        parts["modes"][-1]["failures"].append("three")
        time["outages"][0] |= {"failures": "three", "start": 0}
        _settle(parts)


def _edits(parts: Object) -> list[str]:
    """The kinds of edits, more often those that touch what the questions read."""
    found = ["ends", "ends", "carrier", "carrier", "place", "chain", "line"]
    found += ["capacity", "sets", "set", "mode"]
    law = [parts["sets"][n] for mode in parts["modes"] for n in mode["failures"]]
    # Also edit domains absent from the law to check that membership alone
    # does not change the failure of one link or one node.
    if parts["edit other domains"] or any("domains" in item for item in law):
        found += ["domain"] * 3
    if any("weight_by" in item for item in law):
        found += ["risk"] * 4
    if "outages" in parts["time"]:
        found += ["outage", "carrier", "ends"]
    if "random_failures" in parts["time"]:
        found += ["drawn", "clock", "clock", "carrier"]
    return found


def _usable(parts: Object, base: Object) -> bool:
    """Whether the law picks something, and all is small enough to count."""
    # An edit can add one line to the direct ones and the two over m.
    if len(_lines(base["physical"])) + 3 > LIMITS["links"]:
        return False
    try:
        outcomes = Network(document(parts, base)).law("cut")
        for name in parts["sets"]:
            Network(document(parts, base)).law(name)
        Network(document(parts, base)).processes(parts["time"])
    except Unread:
        return False
    return len(outcomes) <= LIMITS["outcomes"]


def network(rng: random.Random) -> Object:
    """The varying parts of one network, its failure law and its time question."""
    while not _usable(parts := _network(rng), parts):
        pass
    return parts


def edited(rng: random.Random, base: Object) -> tuple[list[str], Object]:
    """The network after one or two edits, each of one kind that people make."""
    while not _usable((found := _edited(rng, base))[1], base):
        pass
    return found


def _edited(rng: random.Random, base: Object) -> tuple[list[str], Object]:
    found = deepcopy(base)
    physical, time = found["physical"], found["time"]
    lines, kinds = _lines(base["physical"]), []
    choices = _edits(found)
    for _ in range(rng.choice([1, 1, 2])):
        kind = rng.choice(choices)
        conduit = physical[rng.choice(["road", "rail"])]["physical"]
        kinds.append(kind)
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
            if rng.random() < 0.5:  # Only the lines in it.
                found["domains"][name]["links"] = [rng.choice(lines)]
            else:
                found["domains"][name] = _domain(rng, physical, lines, name)
        elif kind == "sets":
            sets = found["sets"]
            sets["one"], sets["two"] = sets["two"], sets["one"]
        elif kind == "set":
            name = rng.choice(["one", "two", "three", "four"])
            change = _set if name in ("one", "two") else _fixed
            found["sets"][name] = change(rng, physical, lines)
        elif kind == "mode":
            if rng.random() < 0.4:
                found["modes"].reverse()
            else:
                rng.choice(found["modes"])["weight"] = rng.choice([1, 2, 5])
        elif kind == "outage":
            new = _outage(rng, time["horizon"])
            if len(time["outages"]) == 1 and rng.random() < 0.4:
                time["outages"].append(new)
            else:
                time["outages"][rng.randrange(len(time["outages"]))] = new
        elif kind == "drawn":
            time["random_failures"] = _drawn(rng, physical, lines)
        elif kind == "clock":
            found["clocks"][rng.choice(["s1", "s2", "other"])] = _clock(rng)
        elif kind == "risk":
            found["risks"][rng.choice(["s1", "s2"])] = rng.choice([1, 2, 5])
        elif kind == "capacity":
            found["capacity"] = rng.choice([RATE // 6, RATE // 3])
        else:
            found["new line"] = True
    _settle(found)
    return kinds, found


def document(parts: Object, base: Object) -> Object:
    """The model of a network. ``base`` has the lines that both networks carry."""
    clocks, risks = parts["clocks"], parts["risks"]

    def facts(name: str) -> Object:
        part = next((p for p in ("s1", "s2") if p in name.split("/")), "other")
        return {"attrs.risk": risks.get(part, 1), **clocks[part]}

    line = {"ends": ["a", "b"], "capacity": parts["capacity"]}
    links: Object = {
        "in": {"ends": ["a", "m"], "capacity": RATE // 2, "metric": 5},
        "out": {"ends": ["m", "b"], "capacity": RATE // 2, "metric": 5},
    }
    for name, carrier in (
        ("over-duct", "duct"),
        ("over-loop", "loop"),
        *((_line(name), name) for name in _leaves(base["physical"])),
        *([("new", "duct")] if parts["new line"] else []),
    ):
        links[name] = line | {"via": carrier}
    for name in links:
        links[name] |= facts(name.replace("-", "/"))
    physical = deepcopy(parts["physical"])
    physical["duct"] |= facts("duct")
    physical["west"]["physical"]["x"]["physical"]["1"] |= facts("west/x/1")
    for conduit in ("road", "rail"):
        for name, body in physical[conduit]["physical"].items():
            body |= facts(name)
            for fibre, held in body.get("physical", {}).items():
                held |= facts(f"{name}/{fibre}")
    modes = deepcopy(parts["modes"])
    for mode in modes if parts["inline"] else ():
        mode["failures"] = [parts["sets"][name] for name in mode["failures"]]
    still = {"detection_time": 0, "fib_update_time": 0}
    still |= {"local_repair": False, "switchover": False}
    forwarding = {"routing": "shortest_paths", "admission": "none"}
    asked = {"demands": "**"}
    return deepcopy(
        {
            "units": {"rate": "Gb/s", "resolution": 1, "time": "s"},
            "network": {
                "nodes": {
                    "a": {"location": "west", **still},
                    "m": {"location": parts["place of m"], **still, **facts("m")},
                    "b": {"location": "east", **still},
                },
                "links": links,
            },
            "physical": physical,
            "domains": {
                "net": {"nodes": "**", "spf_delay": 0, "forwarding": forwarding},
                **parts["domains"],
            },
            "demands": {"d": {"source": "a", "destination": "b", "rate": RATE}},
            "failures": {
                **parts["sets"],
                "cut": {"modes": modes},
            },
            "questions": {
                "placed": {"type": "placement", "failures": "cut", **asked},
                "timed": {"type": "loss_over_time", **asked, **parts["time"]},
            },
        }
    )


def rewritten(rng: random.Random, document: Object) -> Object:
    """The same network, written in another order and with some facts in rules."""

    def shuffled(value: Any, key: str = "") -> Any:
        if isinstance(value, dict):
            items = [(name, shuffled(item, name)) for name, item in value.items()]
            rng.shuffle(items)
            return dict(items)
        # The order of modes and of the sets in a mode is a part of a drawn law.
        if isinstance(value, list) and key not in ("modes", "failures"):
            return rng.sample(value, len(value))
        return value

    found = shuffled(deepcopy(document))
    moved: dict[int, list[str]] = {}
    for name, link in found["network"]["links"].items():
        if rng.random() < 0.5:
            moved.setdefault(link.pop("capacity"), []).append(name)
    found["rules"] = [
        {"links": names, "set": {"capacity": value}} for value, names in moved.items()
    ]
    return found


def failures(rng: random.Random) -> Object:
    """A network, an edit of it, and the same network in other words."""
    parts = network(rng)
    kinds, edit = edited(rng, parts)
    writing = rng.randrange(1 << 30)
    if rng.random() < 0.5:
        _overlap(parts)
        _overlap(edit)
    case = {
        "document": document(parts, parts),
        "edited": document(edit, parts),
        "rewritten": {},
        "writing": writing,
        "kinds": kinds,
    }
    follow(case)
    return case


def follow(case: Object) -> None:
    """Write what follows from the document of a case again after a change of it."""
    if "rewritten" in case:
        rng = random.Random(case["writing"])
        case["rewritten"] = rewritten(rng, case["document"])
    if "renamed" in case:
        case["renamed"] = limits.renamed(case["document"])


PARTS: dict[str, Callable[[random.Random], Object]] = {
    "failures": failures,
    "limits": limits.limits,
}
