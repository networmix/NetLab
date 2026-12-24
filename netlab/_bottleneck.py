"""The boundary between places that holds a healthy network at its greatest scale.

Traffic whose sources all stand on one side of a boundary and whose
destinations all stand on the other crosses it whatever the routing. When that
traffic needs more units of ``q`` than the links over the boundary carry, no
routing delivers it. This is proof for the boundary it names, at this ``q``. The
search for boundaries is a heuristic, so finding none proves nothing.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from hashlib import sha256
from math import ceil, floor, inf
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from netlab_model import DemandTree, Model, ReferenceColumn, ValueColumn

    from ._view_map import Position
    from ._view_sites import Site
    from .results import Case, Outcome, Quantity

_MAX_NAMED = 64
"""The most places and corridors that one answer lists."""

_ROUNDS = 8
"""How often the search routes the demands to find where they crowd."""

_CROWDED = 6.0
"""How strongly a round avoids what is full: e to this power for the fullest."""


# Places


def _position(model: Model, row: int, pair: Sequence[ValueColumn]) -> Position | None:
    """The coordinates of a physical object: its own, or of the nearest around it."""
    from ._view_attributes import LATITUDE, LONGITUDE, checked
    from ._view_map import Position

    table, at = model.physical, row
    holder = cast("ReferenceColumn", table.column("holder")).targets
    while at >= 0:
        codes = [int(column.codes[at]) for column in pair]
        if max(codes) >= 0:
            values = [
                column.pool[code] if code >= 0 else None
                for column, code in zip(pair, codes, strict=True)
            ]
            if not all(map(checked, (LATITUDE, LONGITUDE), values)):
                return None
            point = cast("tuple[float, float]", tuple(values))
            if at == row:
                return Position(point, "stated")
            return Position(point, "inherited", table.addresses[at])
        at = int(holder[at])
    return None


def _positions(model: Model, sites: Mapping[Site, int]) -> dict[Site, Position | None]:
    """Where the map puts each site, without reading the whole geography if it can."""
    from ._view_attributes import LATITUDE, LONGITUDE

    pair, own = (
        [cast("ValueColumn", table.column(field)) for field in (LATITUDE, LONGITUDE)]
        for table in (model.physical, model.nodes)
    )
    if not any(len(column.pool) for column in (*pair, *own)):
        return dict.fromkeys(sites)
    found = {
        site: _position(model, row, pair) if site[0] == "physical" else None
        for site, row in sites.items()
    }
    if None not in found.values():
        return found
    # The map can estimate the rest from lengths, or read it from the nodes.
    from ._view_graph import Graph
    from ._view_map import Geography
    from .topology import topology

    geography = Geography(Graph(topology(model)))
    return {
        site: geography.place(site[1])
        if site[0] == "physical"
        else geography.node(site[1])
        for site in sites
    }


def _names(sites: Sequence[Site], cities: int) -> list[str]:
    """Name each place: the first ones as the map names its cities, each differently.

    A name that two places share gives way to the address, with the kind of the
    place where a node and a physical place have one address.
    """
    from ._map import labels

    addresses = [address for _, address in sites]
    names = [*labels(addresses[:cities]), *addresses[cities:]]
    for full in (addresses, [f"{address} ({kind})" for kind, address in sites]):
        used = Counter(names)
        names = [
            other if used[name] > 1 else name
            for name, other in zip(names, full, strict=True)
        ]
    return names


def _places(model: Model) -> tuple[dict[int, int], list[Site], list[str]]:
    """The place of each node, by its row, and the site and the name of each place.

    Places are those of the map: cities, and sites that stand in none.
    """
    from netlab_model import State

    from ._view_sites import city_groups, city_site

    nodes = model.nodes
    leaves = cast("Any", nodes.column("is_leaf")).values
    location = cast("ReferenceColumn", nodes.effective("location").value)
    holder = cast("ReferenceColumn", nodes.column("holder"))
    names, places = nodes.addresses, model.physical.addresses
    sites: dict[Site, int] = {}
    members: dict[Site, list[int]] = defaultdict(list)
    for row in map(int, leaves.nonzero()[0]):
        if location.state[row] == State.STATED:
            at = int(location.targets[row])
            site = "physical", places[at]
        else:
            at = -1
            site = (
                "node",
                names[int(holder.targets[row])]
                if holder.state[row] == State.STATED
                else names[row],
            )
        sites.setdefault(site, at)
        members[site].append(row)
    positions = _positions(model, sites)
    cities = city_groups(positions)
    grouped = {site for group in cities for site in group}
    groups = [*cities, *([site] for site in sites if site not in grouped)]
    standing = [
        city_site(group, positions) if index < len(cities) else group[0]
        for index, group in enumerate(groups)
    ]
    rows = {
        row: index
        for index, group in enumerate(groups)
        for site in group
        for row in members[site]
    }
    return rows, standing, _names(standing, len(cities))


# Traffic


@dataclass(frozen=True, slots=True)
class _Demand:
    """One demand: its rate and how its units divide over its flows."""

    rate: Fraction
    tree: DemandTree


def _demands(case: Case) -> list[_Demand]:
    """Every demand of a scale search with its split into flows."""
    from netlab_model import DemandFlow, ask

    model = case.model
    table = model.demands
    rates, scales = table.column("rate"), table.effective("scale").value

    def rate(row: int) -> Fraction:
        value = Fraction(1)
        for column in (rates, scales) if len(cast("Any", scales).exact) else (rates,):
            number = cast("Any", column).value_at(row)
            value *= Fraction(repr(number) if isinstance(number, float) else number)
        return value

    recorded = case._case.get("rows")
    if recorded and max(Counter(row["demand"] for row in recorded).values()) == 1:
        # One flow takes a demand whole, so the record alone gives the split.
        ends = {name: index for index, name in enumerate(model.nodes.addresses)}
        rows = table.rows([row["demand"] for row in recorded])
        return [
            _Demand(
                rate(int(row)),
                DemandFlow(
                    tuple(ends[name] for name in flow["sources"]),
                    tuple(ends[name] for name in flow["destinations"]),
                ),
            )
            for row, flow in zip(rows, recorded, strict=True)
        ]
    request = ask(model, case.question) if case._live is None else case._live.request
    return [
        _Demand(rate(int(row)), tree)
        for row, tree in zip(request.demands.rows, request.demand_trees, strict=True)
    ]


@dataclass(frozen=True, slots=True)
class _Crossing:
    """Amounts that leave some places for others."""

    sources: tuple[int, ...]
    targets: tuple[int, ...]
    amounts: tuple[Any, ...]


def _flows(
    demands: Iterable[_Demand],
    places: Mapping[int, int],
    down: frozenset[int],
    scales: Sequence[Fraction],
    q: Fraction,
) -> list[_Crossing]:
    """What each flow asks at each scale, in whole units, unless the case excuses it.

    As in a placement, the offer of a demand rounds up once and then divides over
    its flows, with the remainder going to the first ones. So a multiple of the
    units at one scale is not what the flow asks at another.
    """
    from netlab_model import DemandFlow, DemandSplit

    def walk(tree: DemandTree, units: Sequence[int]) -> Iterator[_Crossing]:
        if isinstance(tree, DemandFlow):
            if not (down.issuperset(tree.sources) or down.issuperset(tree.targets)):
                yield _Crossing(
                    tuple({places[row]: None for row in tree.sources}),
                    tuple({places[row]: None for row in tree.targets}),
                    tuple(units),
                )
        elif isinstance(tree, DemandSplit):
            count = len(tree.children)
            for index, child in enumerate(tree.children):
                shares = [each // count + (index < each % count) for each in units]
                yield from walk(child, shares)

    return [
        flow
        for demand in demands
        if demand.rate > 0
        for flow in walk(
            demand.tree, [ceil(demand.rate * scale / q) for scale in scales]
        )
    ]


# Boundaries


class _Groups:
    """Places joined one link after another; every joint group is a side to check."""

    def __init__(self, places: int, pairs: Iterable[tuple[int, int]]) -> None:
        self._parent = list(range(places))
        self._joined = [cast(float, inf)] * places
        self._name = list(range(places))
        size = [1] * places
        self.count = places
        self.children: list[tuple[int, int]] = []
        self._places = places
        for pair in pairs:
            a, b = map(self._root, pair)
            if a == b:
                continue
            if size[a] < size[b]:
                a, b = b, a
            self.children.append((self._name[a], self._name[b]))
            self._parent[b], self._joined[b] = a, self.count
            self._name[a] = self.count
            size[a] += size[b]
            self.count += 1

    def _root(self, place: int) -> int:
        while self._parent[place] != place:
            place = self._parent[place]
        return place

    def _meet(self, a: int, b: int) -> float:
        """The first group that holds both places."""
        met: float = -1
        while a != b:
            # The place that joined another group sooner is the one to follow.
            if self._joined[a] > self._joined[b]:
                a, b = b, a
            if self._joined[a] == inf:
                return inf
            met, a = self._joined[a], self._parent[a]
        return met

    def leaving(self, crossings: Iterable[_Crossing], size: int) -> list[list[Any]]:
        """What must leave each group: from places all inside to places all outside."""
        totals: list[list[Any]] = [[0] * size for _ in range(self.count)]
        for item in crossings:
            first, *rest = item.sources
            within = max((self._meet(first, place) for place in rest), default=first)
            until = min(
                first if place == first else self._meet(first, place)
                for place in item.targets
            )
            if within >= until:
                continue
            for group, sign in ((within, 1), (until, -1)):
                if group != inf:
                    total = totals[int(group)]
                    for index, amount in enumerate(item.amounts):
                        total[index] += sign * amount
        for index, (a, b) in enumerate(self.children, self._places):
            totals[index] = [
                sum(parts)
                for parts in zip(totals[index], totals[a], totals[b], strict=True)
            ]
        return totals

    def members(self, group: int) -> set[int]:
        pending, found = [group], set()
        while pending:
            at = pending.pop()
            if at < self._places:
                found.add(at)
            else:
                pending.extend(self.children[at - self._places])
        return found


def _reversed(crossings: Iterable[_Crossing]) -> list[_Crossing]:
    return [_Crossing(item.targets, item.sources, item.amounts) for item in crossings]


def _crowding(
    places: int, links: Sequence[_Crossing], flows: Iterable[_Crossing]
) -> dict[tuple[int, int], float]:
    """How full the demands make each direction between places, by a rough routing.

    Every round sends each flow whole over its shortest path. A direction is
    longer the fuller the rounds before have made it, so together they spread the
    traffic, and what they still fill is where it has the least choice. This uses
    nothing but the capacities and the demands, so a live answer and its record
    give one result. A flow between groups takes the closest pair of places.
    """
    import numpy as np
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra

    carried = {(link.sources[0], link.targets[0]): link.amounts[0] for link in links}
    found = dict.fromkeys(carried, inf)
    open_pairs = sorted(pair for pair, units in carried.items() if units > 0)
    single: dict[tuple[int, int], int] = defaultdict(int)
    grouped = []
    for flow in flows:
        if len(flow.sources) == len(flow.targets) == 1:
            single[flow.sources[0], flow.targets[0]] += flow.amounts[-1]
        else:
            grouped.append(flow)
    starts = sorted(
        {start for start, _ in single}.union(*(flow.sources for flow in grouped))
    )
    if not open_pairs or not starts:
        return found
    at = {start: row for row, start in enumerate(starts)}
    asked = np.zeros((len(starts), places))
    for (start, end), units in single.items():
        asked[at[start], end] += units
    choices = [
        (np.array([at[place] for place in flow.sources]), flow) for flow in grouped
    ]
    tails, heads = np.array(open_pairs).T
    capacity = np.array([float(carried[pair]) for pair in open_pairs])
    length, total = capacity.min() / capacity, np.zeros((places, places))
    rows, full = np.arange(len(starts)), np.zeros(len(open_pairs))
    for _ in range(_ROUNDS):
        graph = csr_matrix((length, (tails, heads)), shape=(places, places))
        distance, before = dijkstra(graph, indices=starts, return_predecessors=True)
        units = asked.copy()
        for sources, flow in choices:
            near = distance[np.ix_(sources, flow.targets)]
            row, column = np.unravel_index(near.argmin(), near.shape)
            units[sources[row], flow.targets[column]] += flow.amounts[-1]
        # From the farthest place back: what a place gets, the one before it carries.
        order = np.argsort(np.where(np.isfinite(distance), -distance, inf), axis=1)
        for ends in order.T:
            previous = before[rows, ends]
            reached = previous >= 0
            row, end, start = rows[reached], ends[reached], previous[reached]
            moved = units[row, end]
            units[row, start] += moved
            np.add.at(total, (start, end), moved)
        full = total[tails, heads] / capacity
        if not full.max():
            break
        length = np.exp(_CROWDED * full / full.max()) / capacity
        length /= length.max()
    return found | dict(zip(open_pairs, np.round(full, 9).tolist(), strict=True))


@dataclass(frozen=True, slots=True)
class _Boundary:
    """One direction over the boundary of a group, with what its links carry."""

    group: int
    direction: str
    capacity: int
    load: Fraction


class _Boundaries:
    """Both directions of every group that joining by the least crowded links gives.

    ``links`` hold their capacity in units and their load, both by direction. The
    load is only reported: the choice of groups must not depend on it.
    """

    def __init__(
        self, places: int, links: Sequence[_Crossing], flows: Iterable[_Crossing]
    ) -> None:
        full = _crowding(places, links, flows)
        pairs = sorted(
            {(min(pair), max(pair)) for pair in full},
            key=lambda pair: (max(full[pair], full[pair[1], pair[0]]), pair),
        )
        self._places = places
        self._groups = groups = _Groups(places, pairs)
        self._sides = [
            _Boundary(group, direction, *amounts)
            for direction, crossing in (("out", links), ("in", _reversed(links)))
            for group, amounts in enumerate(groups.leaving(crossing, 2))
        ]

    def needed(self, flows: Sequence[_Crossing], size: int) -> list[list[int]]:
        """What must cross each side at each scale, in the order of the sides."""
        groups = self._groups
        return [
            *groups.leaving(flows, size),
            *groups.leaving(_reversed(flows), size),
        ]

    def exceeded(self, needed: Sequence[int]) -> tuple[int, _Boundary] | None:
        """The side with the greatest need for its capacity, among those over it."""
        found = [
            (index, side)
            for index, (side, units) in enumerate(zip(self._sides, needed, strict=True))
            if units > side.capacity
        ]

        def order(item: tuple[int, _Boundary]) -> tuple:
            index, side = item
            places, direction = self.smaller(side)
            share = Fraction(side.capacity, needed[index])
            return share, len(places), direction == "in", min(places)

        return min(found, key=order, default=None)

    def smaller(self, side: _Boundary) -> tuple[set[int], str]:
        """Name a boundary by its smaller side: out of one is into the other.

        Of two equal sides it is the one that the traffic leaves, so a boundary
        has one name whichever side the search joined.
        """
        places = self._groups.members(side.group)
        if 2 * len(places) + (side.direction == "in") <= self._places:
            return places, side.direction
        return (
            set(range(self._places)) - places,
            "in" if side.direction == "out" else "out",
        )


# The answer


def _links(
    case: Case, places: Mapping[int, int], q: Fraction
) -> tuple[list[_Crossing], bool]:
    """What the links between two places carry together, and if their load is known.

    There is one crossing for each direction, with its capacity and its load.
    """
    from netlab_model import resolved_network

    loads = case.loads if case.has_loads else {}
    # Scopes are never added together, so only a single one gives what crosses.
    carried = next(iter(loads.values())) if len(loads) == 1 else None
    known = carried is not None
    model = case.model
    network = resolved_network(model)
    links, node = model.links.addresses, cache(model.nodes.addresses.__getitem__)
    corridors: dict[tuple[int, int], list] = defaultdict(lambda: [0, Fraction(0)])
    for index, row in enumerate(map(int, network.link_rows)):
        a, b = int(network.a[index]), int(network.b[index])
        left, right = places[a], places[b]
        if left == right:
            continue
        found: tuple[Quantity | None, ...] = (None, None)
        if carried is not None:
            link, one, other = links[row], node(a), node(b)
            found = tuple(
                carried.get((link, start, None)) or carried.get((link, start, end))
                for start, end in ((one, other), (other, one))
            )
            known = known and None not in found
        for column, start, end, reading in (
            (network.capacity.from_a, left, right, found[0]),
            (network.capacity.from_b, right, left, found[1]),
        ):
            corridor = corridors[start, end]
            corridor[0] += floor(Fraction(column.value_at(index)) / q)
            if reading is not None:
                corridor[1] += reading.amount / q
    return [
        _Crossing((start,), (end,), tuple(amounts))
        for (start, end), amounts in corridors.items()
    ], known


def _next_scale(case: Case, scale: Fraction) -> Fraction:
    """The first step of the search above the scale that fits; it does not fit."""
    if case._live is not None:
        step = case._live.request.scale_resolution
        assert step is not None
        return scale + Fraction(step)
    return min(
        probe
        for item in case._case["history"]
        if item["outcome"] == "infeasible"
        and (probe := Fraction(item["scale"])) > scale
    )


def _identity(places: Iterable[Site], direction: str) -> str:
    """One text for one boundary, whichever record names it and whatever the names."""
    sides = sorted(f"{kind} {address}" for kind, address in places)
    return sha256("\n".join([direction, *sides]).encode()).hexdigest()[:16]


def healthy_bottleneck(outcome: Outcome) -> tuple[Case, dict[str, Any]] | None:
    """The bottleneck of the case that takes nothing down, with no maintenance."""
    case = next(
        (case for case in outcome.cases if case.index == 0 and not case.state), None
    )
    view = None if case is None else bottleneck(case)
    return None if case is None or view is None else (case, view)


def bottleneck(case: Case) -> dict[str, Any] | None:
    """Name the boundary that keeps a healthy case from the next scale.

    None means that the search did not end at a scale that does not fit. An
    answer that is not established gives the closest boundary found, if any.
    """
    from netlab_model import MissingInput, Refused

    from ._view_graph import ref_json
    from .views import _exact

    if case.failure is not None or case.stop_reason != "resolution":
        return None
    q, unit = case._rate(1).amount, case.rate_unit
    scale = case.scale or Fraction(0)
    following = _next_scale(case, scale)
    model = case.model
    view: dict[str, Any] = {
        "status": "not_established",
        "reason": None,
        "scale": None if case.scale is None else _exact(scale),
        "next_scale": _exact(following),
        "quantum": _exact(q, unit),
        "boundary": None,
    }
    places, sites, names = _places(model)
    if len(names) < 2:
        return {**view, "reason": "one-place"}
    addresses, down = model.nodes.addresses, set(case.down["nodes"])
    failed = frozenset(row for row in places if addresses[row] in down)
    try:
        demands = _demands(case)
    except (MissingInput, Refused):
        return {**view, "reason": "demands-unavailable"}
    links, known = _links(case, places, q)
    flows = _flows(demands, places, failed, (scale, following), q)
    boundaries = _Boundaries(len(names), links, flows)

    def needed(at: Fraction) -> list[int]:
        flows = _flows(demands, places, failed, (at,), q)
        return [units for (units,) in boundaries.needed(flows, 1)]

    asked = boundaries.needed(flows, 2)
    if not any(at_next for _, at_next in asked):
        return {**view, "reason": "no-boundary-found"}
    over = boundaries.exceeded([at_next for _, at_next in asked])
    established, limit = over is not None, scale
    if over is None:
        # Units only grow with the scale: find the first step that some side stops.
        step = following - scale
        fits, stops = round(following / step), round(following / step)
        while over is None:
            fits, stops = stops, 2 * stops
            over = boundaries.exceeded(needed(stops * step))
        while stops - fits > 1:
            middle = (fits + stops) // 2
            found = boundaries.exceeded(needed(middle * step))
            if found is None:
                fits = middle
            else:
                stops, over = middle, found
        limit = fits * step
    index, side = over
    inside, direction = boundaries.smaller(side)

    corridors: dict[tuple[int, int], tuple[int, Fraction]] = {}
    for link in links:
        start, end = link.sources[0], link.targets[0]
        if direction == "in":
            start, end = end, start
        if start in inside and end not in inside:
            corridors[start, end] = cast("tuple[int, Fraction]", link.amounts)
    weight: Counter[int] = Counter()
    for (start, _), (units, _) in corridors.items():
        weight[start] += units
    ordered = sorted(
        corridors.items(),
        key=lambda item: (-item[1][0], names[item[0][0]], names[item[0][1]]),
    )
    first = sorted(inside, key=lambda place: (-weight[place], names[place]))
    at_scale, at_next = asked[index]
    return {
        **view,
        "status": "established" if established else "not_established",
        "boundary": {
            "id": _identity([sites[place] for place in inside], direction),
            "places": [names[place] for place in first[:_MAX_NAMED]],
            "refs": [ref_json(sites[place]) for place in first[:_MAX_NAMED]],
            "place_count": len(first),
            "direction": direction,
            "capacity": _exact(side.capacity * q, unit),
            "limit": _exact(limit),
            "needed": None if case.scale is None else _exact(at_scale * q, unit),
            "needed_next": _exact(at_next * q, unit),
            "load": _exact(side.load * q, unit) if known else None,
            "corridors": [
                {
                    "ends": [names[start], names[end]],
                    "refs": [ref_json(sites[start]), ref_json(sites[end])],
                    "capacity": _exact(units * q, unit),
                    "load": _exact(load * q, unit) if known else None,
                }
                for (start, end), (units, load) in ordered[:_MAX_NAMED]
            ],
            "corridor_count": len(ordered),
        },
    }
