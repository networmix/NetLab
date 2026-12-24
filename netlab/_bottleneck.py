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

_STARTS = 128
"""The most sides that the search improves."""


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


def _groups(places: int, pairs: Iterable[tuple[int, int]]) -> list[frozenset[int]]:
    """Every group that appears while places join one pair after another."""
    joined = [frozenset([place]) for place in range(places)]
    groups = list(joined)
    for a, b in pairs:
        if joined[a] is not joined[b]:
            groups.append(joined[a] | joined[b])
            for place in groups[-1]:
                joined[place] = groups[-1]
    return groups


def _leaving(
    crossings: Iterable[_Crossing], side: frozenset[int], size: int
) -> list[Any]:
    """What must leave a side: from places all inside it to places all outside."""
    totals: list[Any] = [0] * size
    for item in crossings:
        if side.issuperset(item.sources) and side.isdisjoint(item.targets):
            for index, amount in enumerate(item.amounts):
                totals[index] += amount
    return totals


class _Lack:
    """What the links lack for the traffic that must leave each side, at one scale.

    Sides are rows of a matrix with 1 for each place inside. The sums are floats,
    which serve to compare sides and not to prove anything.
    """

    def __init__(self, capacity: Any, flows: Iterable[_Crossing]) -> None:
        import numpy as np

        self._pairs = -capacity
        groups: dict[tuple[frozenset[int], frozenset[int]], int] = defaultdict(int)
        for flow in flows:
            ends, to = frozenset(flow.sources), frozenset(flow.targets)
            if ends & to:
                continue
            if len(ends) == len(to) == 1:
                self._pairs[flow.sources[0], flow.targets[0]] += flow.amounts[0]
            else:
                groups[ends, to] += flow.amounts[0]
        self._units = np.array(list(groups.values()), dtype=float)
        if groups:
            self._sources = self._marks([ends for ends, _ in groups])
            self._targets = self._marks([to for _, to in groups])
            self._sizes = np.array([float(len(ends)) for ends, _ in groups])

    def _marks(self, sets: Sequence[frozenset[int]]) -> Any:
        import numpy as np
        from scipy.sparse import csr_matrix

        rows = [row for row, places in enumerate(sets) for _ in places]
        columns = [place for places in sets for place in places]
        shape = len(sets), len(self._pairs)
        return csr_matrix((np.ones(len(rows)), (rows, columns)), shape)

    def measure(self, sides: Any) -> tuple[Any, Any]:
        """What each side lacks, and what moving each place over would add to it."""
        import numpy as np

        inside = sides > 0
        out, back = sides @ self._pairs, (1 - sides) @ self._pairs.T
        total = (out * ~inside).sum(axis=1)
        change = np.where(inside, out - back, back - out)
        if len(self._units):
            # A flow counts when no source is missing inside and no target is there.
            missing = self._sizes - (self._sources @ sides.T).T
            reached = (self._targets @ sides.T).T

            def units(sources_missing: int, targets_reached: int, ends: Any) -> Any:
                """By place, the units of the flows that are in this state."""
                state = (missing == sources_missing) & (reached == targets_reached)
                return (ends.T @ (state * self._units).T).T

            total += ((missing == 0) & (reached == 0)) @ self._units
            change += np.where(
                inside,
                units(0, 1, self._targets) - units(0, 0, self._sources),
                units(1, 0, self._sources) - units(0, 0, self._targets),
            )
        # A side has at least one place, and leaves at least one outside.
        count = inside.sum(axis=1, keepdims=True)
        change[inside & (count == 1)] = -inf
        change[~inside & (count == sides.shape[1] - 1)] = -inf
        return total, change


class _Search:
    """Looks for a side of a boundary that more traffic must leave than can.

    A side is the set of places that the traffic leaves. The search starts from
    the groups that joining over the widest links gives, from the places outside
    them, and from the sources and the targets of flows between groups. It then
    moves one place at a time into or out of each side, for as long as that adds to
    what the links lack. This uses only the capacities and the demands, so a live
    answer and its record, which alone has loads, give one result.
    """

    def __init__(
        self, places: int, links: Sequence[_Crossing], flows: Sequence[_Crossing]
    ) -> None:
        import numpy as np

        self._places, self._links = places, links
        self._capacity = capacity = np.zeros((places, places))
        for link in links:
            capacity[link.sources[0], link.targets[0]] = link.amounts[0]
        width = np.minimum(capacity, capacity.T)
        ends = [(link.sources[0], link.targets[0]) for link in links]
        pairs = {(min(pair), max(pair)) for pair in ends}
        every = frozenset(range(places))
        sides = []
        for group in _groups(places, sorted(pairs, key=lambda at: (-width[at], at))):
            sides += [group, every - group]
        grouped = [flow for flow in flows if len(flow.sources) + len(flow.targets) > 2]
        # The order of the flows can differ between a live answer and its record.
        grouped.sort(
            key=lambda flow: (
                -flow.amounts[-1],
                sorted(flow.sources),
                sorted(flow.targets),
            )
        )
        for flow in grouped[:_STARTS]:
            sides += [frozenset(flow.sources), every.difference(flow.targets)]
        self._starts = np.array(
            [
                [place in side for place in range(places)]
                for side in dict.fromkeys(sides)
                if 0 < len(side) < places
            ],
            dtype=float,
        )

    def exceeded(self, flows: Sequence[_Crossing]) -> frozenset[int] | None:
        """The side found with the greatest need for its capacity, if over it."""
        import numpy as np

        lack = _Lack(self._capacity, flows)
        sides = self._starts
        if len(sides) > _STARTS:
            sides = sides[np.argsort(-lack.measure(sides)[0], kind="stable")[:_STARTS]]
        seen = [sides]
        for _ in range(2 * self._places):
            change = lack.measure(sides)[1]
            place = change.argmax(axis=1)
            better = change[np.arange(len(sides)), place] > 0
            sides, place = sides[better], place[better]
            if not len(sides):
                break
            moved = np.arange(len(sides)), place
            sides[moved] = 1 - sides[moved]
            seen.append(sides)

        # The side that lacks the most units is not always the one with the least
        # capacity for its need, so all that the search has passed count.
        sides = np.concatenate(seen)
        lacking = lack.measure(sides)[0]
        sides, lacking = sides[lacking > 0], lacking[lacking > 0]
        capacity = ((sides @ self._capacity) * (1 - sides)).sum(axis=1)
        share = capacity / (capacity + lacking)
        found = []
        for row in sides[share <= share.min(initial=1) * (1 + 1e-9)]:
            side = frozenset(row.nonzero()[0].tolist())
            capacity, _ = _leaving(self._links, side, 2)
            (needed,) = _leaving(flows, side, 1)
            if needed > capacity:
                places, direction = self.smaller(side)
                key = len(places), direction == "in", sorted(places)
                found.append((Fraction(capacity, needed), *key, side))
        return min(found, default=(None,))[-1]

    def smaller(self, side: frozenset[int]) -> tuple[frozenset[int], str]:
        """Name a boundary by its smaller side: out of one is into the other.

        Of two equal sides it is the one that the traffic leaves.
        """
        if 2 * len(side) <= self._places:
            return side, "out"
        return frozenset(range(self._places)) - side, "in"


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
    step = following - scale
    now, stops = round(scale / step), round(following / step)

    def asked(*steps: int) -> list[_Crossing]:
        return _flows(demands, places, failed, [at * step for at in steps], q)

    flows = asked(now, stops)
    if all(set(flow.sources) & set(flow.targets) for flow in flows):
        return {**view, "reason": "no-boundary-found"}
    search = _Search(len(names), links, flows)
    found = search.exceeded(asked(stops))
    while found is None:
        stops *= 2
        found = search.exceeded(asked(stops))
    while True:
        nearest = found
        capacity, load = _leaving(links, nearest, 2)
        # Units only grow with the scale: find the last step that this side allows.
        fits, over = now, stops
        while over - fits > 1:
            middle = (fits + over) // 2
            if _leaving(asked(middle), nearest, 1)[0] > capacity:
                over = middle
            else:
                fits = middle
        if fits == now:
            break
        # Another side can stop the network sooner, or lack more at the same step.
        found = search.exceeded(asked(fits))
        if found is not None:
            stops = fits
        elif stops > over:
            stops, found = over, search.exceeded(asked(over)) or nearest
        else:
            break
    at_scale, at_next = _leaving(flows, nearest, 2)
    inside, direction = search.smaller(nearest)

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
    return {
        **view,
        "status": "established" if fits == now else "not_established",
        "boundary": {
            "id": _identity([sites[place] for place in inside], direction),
            "places": [names[place] for place in first[:_MAX_NAMED]],
            "refs": [ref_json(sites[place]) for place in first[:_MAX_NAMED]],
            "place_count": len(first),
            "direction": direction,
            "capacity": _exact(capacity * q, unit),
            "limit": _exact(fits * step),
            "needed": None if case.scale is None else _exact(at_scale * q, unit),
            "needed_next": _exact(at_next * q, unit),
            "load": _exact(load * q, unit) if known else None,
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
