"""The estimated places against a working of the same rule that shares no code."""

import json
from collections import Counter
from itertools import pairwise
from random import Random

import pytest

from netlab._view_graph import Graph
from netlab._view_map import Geography
from netlab.topology import topology
from tests.place_rule import Rule, kilometers


class _Network:
    """A random physical network: chains up to four levels deep, forks, dead ends."""

    def __init__(self, seed):
        self.random = random = Random(seed)
        self.physical, self.leaves, self.depth = {}, {}, 0
        self.known, self.free = [], []
        self.unit = random.choice(["km", "km", "m"])
        lat, lon = random.uniform(-70, 70), random.uniform(-170, 170)
        for number in range(random.randint(2, 4)):
            name = f"k{number}"
            at = lat + random.uniform(-9, 9), lon + random.uniform(-9, 9)
            if number == 1 and random.random() < 0.25:
                at = -lat, lon - 180 if lon > 0 else lon + 180
            elif number == 2 and random.random() < 0.1:
                at = lat, lon
            elif number == 0:
                at = lat, lon
            self.physical[name] = {"attrs": {"lat": at[0], "lon": at[1]}}
            self.known.append(name)
        for _ in range(random.randint(1, 3)):
            a, b = random.sample([*self.known, *self.free], 2)
            self.course(a, b, random.randint(0, 4))
        for _ in range(random.randint(0, 3)):
            # A fork, a way around, or a dead end.
            a = random.choice([*self.known, *self.free])
            b = random.choice([*self.known, *self.free, self.place()])
            if a != b:
                self.course(a, b, random.randint(0, 2))

    def place(self):
        name = f"p{len(self.free)}"
        self.physical[name] = {}
        self.free.append(name)
        return name

    def end(self, name, chain):
        """The place itself, or a deeper one that stands in it.

        All elements of a chain meet at one, and the chain can name either.
        """
        if name not in self.names:
            self.names[name] = name
            if self.random.random() < 0.2:
                self.physical[name].setdefault("physical", {})["room"] = {}
                self.names[name] = f"{name}/room"
        return name if chain and self.random.random() < 0.5 else self.names[name]

    def course(self, a, b, levels):
        # A chain visits a place once, at any level.
        self.visited, self.names = {a, b}, {}
        self.element(a, b, levels)

    def element(self, a, b, levels):
        """Add an element, and return its true length and a name that leads through it."""
        random = self.random
        # The model lists elements by name, so a chain can come before its parts.
        name = f"{random.choice('acez')}{len(self.physical)}"
        body = self.physical[name] = {"ends": [self.end(at, levels) for at in (a, b)]}
        if levels:
            self.depth = max(self.depth, levels)
            stops = [a]
            for _ in range(random.randint(1, 3)):
                others = sorted({*self.free, *self.known} - self.visited)
                fresh = random.random() < 0.8 or not others
                stop = self.place() if fresh else random.choice(others)
                self.visited.add(stop)
                stops.append(stop)
            stops.append(b)
            parts = [
                self.element(p, q, random.randint(0, levels - 1))
                for p, q in zip(stops, stops[1:], strict=False)
            ]
            length = sum(part for part, _ in parts)
            segments = [f"/{at}" for _, at in parts]
            if len(parts) > 1 and random.random() < 0.4:
                self.overlap(stops, parts)
            if random.random() < 0.3:
                segments.reverse()
            inside = random.random()
            if inside < 0.2:
                body["physical"] = {"way": {"segments": segments}}
            else:
                body["segments"] = segments
        else:
            length = float(random.randint(50, 900))
        self.measure(body, length, 0.35 if levels else 0.6)
        if random.random() < 0.3:
            held = body.setdefault("physical", {}).setdefault("f", {})
            self.measure(held, length, 0.4)
        if "way" in body.get("physical", {}):
            self.measure(body["physical"]["way"], length, 0.3)
        held = list(body.get("physical", {}))
        through = f"{name}/{random.choice(held)}" if held else name
        return length, through if random.random() < 0.7 else name

    def overlap(self, stops, parts):
        """Add a chain over some of the parts of another one."""
        random = self.random
        first = random.randint(0, len(parts) - 1)
        last = random.randint(first + 1, len(parts))
        body = self.physical[f"{random.choice('acez')}{len(self.physical)}"] = {
            "ends": [self.end(at, True) for at in (stops[first], stops[last])],
            "segments": [f"/{at}" for _, at in parts[first:last]],
        }
        self.measure(body, sum(length for length, _ in parts[first:last]), 0.7)

    def unstate(self, address):
        """Leave out what an element says of its length."""
        body, *inside = address.split("/")
        body = self.physical[body]
        for name in inside:
            body = body["physical"][name]
        for key in ("length", "delay", "delay_per_length"):
            body.pop(key, None)

    def measure(self, body, length, chance):
        """State a length: true, or shorter or longer than what is inside."""
        length *= self.random.choice([1, 1, 1, 0.6, 1.5])
        if self.random.random() < chance:
            body["length"] = length
        elif self.random.random() < 0.2:
            body |= {"delay": length / 8, "delay_per_length": 0.125}


def _geography(physical, unit):
    from netlab_model import build_model, read_document

    document = {
        "units": {"rate": "Gb/s", "length": unit, "time": "ms"},
        "physical": physical,
        "network": {"nodes": {"n": {"location": "/k0"}}},
    }
    model = build_model(read_document(json.dumps(document), name="places.yaml"))
    return Geography(Graph(topology(model)))


def _differences(network, geography, sources):
    """Compare the places of one network, and count what they rest on."""
    rule = Rule(network.physical, network.unit)
    for name in rule.elements:
        steps = geography.course(name)
        for (first, _, left), (second, entered, _) in pairwise(steps):
            if rule.point(left) != rule.point(entered):
                yield name, first, second
    for name in sorted(rule.ends_used):
        source, at = rule.place(name)
        found = geography.place(name)
        kind = found and {"stated": "known", "inherited": "known"}.get(
            found.source, found.source
        )
        sources[source] += 1
        if kind is None:
            # Nothing with coordinates leads to this place.
            if rule.point(name) in rule.at:
                yield name, kind, source
        elif kind != source:
            yield name, kind, source
        elif at is not None and kilometers(found.point, at) > 0.01:
            yield name, found.point, at


def _valid(seeds):
    from netlab_model import Refused

    for seed in seeds:
        network = _Network(seed)
        for _ in range(4):
            try:
                geography = _geography(network.physical, network.unit)
            except Refused as error:
                # A chain can be shorter than its parts, or repeat their sum.
                refusals = [
                    item for item in error.refusals if item.rule == "rule-refused"
                ]
                if len(refusals) < len(error.refusals):
                    break
                for item in refusals:
                    for name in item.elements:
                        network.unstate(name)
            else:
                yield seed, network, geography
                break


def _renamed(network):
    """The same network with its elements under other names, so in another order."""
    elements = [name for name, body in network.physical.items() if "ends" in body]
    names = dict(
        zip(elements, network.random.sample(elements, len(elements)), strict=True)
    )

    def renamed(value, key=None):
        if isinstance(value, dict):
            return {at: renamed(inside, at) for at, inside in value.items()}
        if key != "segments":
            return value
        parts = (at.lstrip("/").split("/", 1) for at in value)
        return ["/" + "/".join([names[first], *rest]) for first, *rest in parts]

    return {
        names.get(name, name): renamed(body) for name, body in network.physical.items()
    }


@pytest.mark.parametrize("first_seed", range(1000, 1200, 50))
def test_the_names_of_elements_do_not_matter(first_seed):
    for seed, network, first in _valid(range(first_seed, first_seed + 50)):
        second = _geography(_renamed(network), network.unit)
        for name in Rule(network.physical, network.unit).ends_used:
            place, other = first.place(name), second.place(name)
            assert (place and place.source) == (other and other.source), seed
            if place and place.source == "estimated":
                assert kilometers(place.point, other.point) < 0.01, seed


@pytest.mark.parametrize(
    ("first_seed", "at_each_depth"), [(0, 3), (100, 3), (200, 2), (300, 3)]
)
def test_random_networks_follow_the_rule(first_seed, at_each_depth):
    sources, depths = Counter(), Counter()
    for seed, network, geography in _valid(range(first_seed, first_seed + 100)):
        assert not list(_differences(network, geography, sources)), f"seed {seed}"
        depths[network.depth] += 1
    # Together the batches require at least 11 of each depth and 104 of each kind.
    assert min(depths[level] for level in range(5)) >= at_each_depth
    assert min(sources[kind] for kind in ("known", "estimated", "unplaced")) >= 26
