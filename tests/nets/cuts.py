"""What must cross each cut of a network, counted from the document alone.

This reads the plain document by the language description of NetLab-Model and tries
every group of nodes, so it serves only networks that are small. Traffic whose sources
are all in a group and whose destinations are all outside it leaves the group whatever
the routing. A form that it does not know stops it with ``Unread``.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations, product
from math import ceil, floor

from .reference import Object, Unread, _known, _names, _number

Side = frozenset[str]


@dataclass(frozen=True)
class Demand:
    rate: Fraction
    pairs: tuple[tuple[Side, Side], ...]


class Cuts:
    def __init__(self, document: Object) -> None:
        _known(
            document,
            *("units", "physical", "network", "domains", "demands", "questions"),
        )
        network = document["network"]
        self.quantum = _number(document["units"]["resolution"])
        self.nodes = frozenset(network["nodes"])
        self.place = {
            name: _known(node, "location").get("location", name)
            for name, node in network["nodes"].items()
        }
        self.places = frozenset(self.place.values())
        # Each line carries whole units in each direction.
        self.lines: list[tuple[str, str, int]] = []
        self.metrics: list[int] = []
        for link in network["links"].values():
            _known(link, "ends", "capacity", "metric")
            a, b = link["ends"]
            rate, metric = link["capacity"], link.get("metric", 1)
            if type(metric) is not int:
                raise Unread("a metric for each direction")
            for start, end in ((a, b), (b, a)):
                value = rate[start] if isinstance(rate, dict) else rate
                self.lines.append((start, end, floor(_number(value) / self.quantum)))
                self.metrics.append(metric)
        self.demands = [self._demand(x) for x in document["demands"].values()]

    def _demand(self, record: Object) -> Demand:
        _known(record, "source", "destination", "rate", "scale", "mode", "priority")
        sources, targets = (_names(record[end]) for end in ("source", "destination"))
        if set(sources) & set(targets):
            raise Unread("a demand from a node to itself")
        rate = _number(record["rate"]) * _number(record.get("scale", 1))
        if len(sources) == len(targets) == 1 or record["mode"] == "combine":
            return Demand(rate, ((frozenset(sources), frozenset(targets)),))
        pairs = product(sorted(sources), sorted(targets))
        return Demand(rate, tuple((frozenset([s]), frozenset([t])) for s, t in pairs))

    def offers(self, scale: Fraction) -> Iterator[tuple[Side, Side, int]]:
        """The whole units of each flow. A demand is rounded up once and then shared."""
        for demand in self.demands:
            units = ceil(demand.rate * scale / self.quantum)
            each, left = divmod(units, len(demand.pairs))
            for i, (sources, targets) in enumerate(demand.pairs):
                yield sources, targets, each + (i < left)

    def sides(self, places: bool) -> Iterator[Side]:
        """Every group of nodes, or every group of whole places, but none and all."""
        items = sorted(self.places if places else self.nodes)
        for size in range(1, len(items)):
            for some in combinations(items, size):
                yield self.within(some) if places else frozenset(some)

    def within(self, places: Iterable[str]) -> Side:
        held = set(places)
        return frozenset(node for node, place in self.place.items() if place in held)

    def room(self, side: Side) -> int:
        """What the lines out of a side carry."""
        return sum(u for a, b, u in self.lines if a in side and b not in side)

    def needed(self, side: Side, scale: Fraction) -> int:
        return sum(
            units
            for sources, targets, units in self.offers(scale)
            if sources <= side and not targets & side
        )

    def crossed(self, side: Side) -> bool:
        """Whether any flow has to leave a side, however few units it has."""
        pairs = (pair for demand in self.demands for pair in demand.pairs)
        return any(a <= side and not b & side for a, b in pairs)

    def last(self, side: Side, step: Fraction) -> int | None:
        """The most steps at which a side has room, or None without a limit."""
        if not self.crossed(side):
            return None
        room, fits, over = self.room(side), 0, 1
        while self.needed(side, over * step) <= room:
            fits, over = over, 2 * over
        while over - fits > 1:
            middle = (fits + over) // 2
            if self.needed(side, middle * step) <= room:
                fits = middle
            else:
                over = middle
        return fits

    # Shortest paths

    def _paths(self, start: str) -> tuple[dict[str, int], dict[str, int]]:
        """The distance to each node, and how many shortest paths lead there."""
        steps = list(zip(self.lines, self.metrics, strict=True))
        distance = {start: 0}
        for _ in self.nodes:
            for (a, b, _), metric in steps:
                if a in distance:
                    distance[b] = min(
                        distance.get(b, distance[a] + metric), distance[a] + metric
                    )
        count = dict.fromkeys(distance, 0) | {start: 1}
        for node in sorted(distance, key=distance.__getitem__):
            for (a, b, _), metric in steps:
                if a == node and distance[a] + metric == distance[b]:
                    count[b] += count[a]
        return distance, count

    def shortest(self, scale: Fraction) -> tuple[list[int], bool]:
        """What the lines carry at least, and whether that is all of it.

        A line on every shortest path of a flow carries the whole flow. Flows between
        groups of nodes are left out, since their parts follow other rules.
        """
        carried, whole = [0] * len(self.lines), True
        paths = {node: self._paths(node) for node in self.nodes}
        for sources, targets, units in self.offers(scale):
            if len(sources) > 1 or len(targets) > 1:
                whole = False
                continue
            (source,), (target,) = sources, targets
            distance, count = paths[source]
            if target not in distance:
                whole = False
                continue
            whole = whole and count[target] == 1
            for i, ((a, b, _), metric) in enumerate(
                zip(self.lines, self.metrics, strict=True)
            ):
                if a not in distance or target not in paths[b][0]:
                    continue
                if distance[a] + metric + paths[b][0][target] == distance[target]:
                    if count[a] * paths[b][1][target] == count[target]:
                        carried[i] += units
        return carried, whole

    def fits(self, carried: Iterable[int]) -> bool:
        pairs = zip(carried, self.lines, strict=True)
        return all(units <= room for units, (_, _, room) in pairs)

    def largest_flow(self, sources: Iterable[str], targets: Iterable[str]) -> int:
        """The smallest cut between two groups, which is the largest flow."""
        inside, outside = set(sources), set(targets)
        return min(
            self.room(side)
            for side in self.sides(places=False)
            if inside <= side and not outside & side
        )
