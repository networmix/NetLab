"""The boundary between places that holds a healthy network at its greatest scale.

Traffic whose sources all stand on one side of a boundary and whose
destinations all stand on the other crosses it whatever the routing. When that
traffic needs more units of ``q`` than the links over the boundary carry, no
routing delivers it. This is proof for the boundary it names, at this ``q``. A
quick search looks for one first. If it finds none, an exact search finds one or
rules out all of them, unless the network is too large for it.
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

from netlab_model import read_fraction

from ._demand_columns import demand_rows
from ._planned import planned_rates

if TYPE_CHECKING:
    from netlab_model import DemandTree, Model, ReferenceColumn, ValueColumn

    from ._view_map import Position
    from ._view_sites import Site
    from .results import Case, Outcome

_MAX_NAMED = 64
"""The most places and corridors that one answer lists."""

_SIDES = 128
"""The most sides that the quick search improves, and that it checks at the end."""

_MOST_PAIRS, _MOST_NODES = 1500, 200
"""The most demands and branches of the exact search. A limit in seconds could give
one network different answers."""

_FLOAT_ERROR = 1e-5
"""The part of all traffic within which the solver of the exact search can be wrong."""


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
    rate = planned_rates(case)
    recorded = case._case.get("rows")
    if recorded and max(Counter(row["demand"] for row in recorded).values()) == 1:
        # One flow takes a demand whole, so the record alone gives the split.
        ends = {name: index for index, name in enumerate(model.nodes.addresses)}
        rows = demand_rows(model, (row["demand"] for row in recorded))
        return [
            _Demand(
                rate(row),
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
    from netlab_model import DemandFlow, DemandSplit, flow_excused

    def walk(tree: DemandTree, units: Sequence[int]) -> Iterator[_Crossing]:
        if isinstance(tree, DemandFlow):
            if not flow_excused(tree.sources, tree.targets, down):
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


class _Need:
    """What must leave a side at one scale, for many sides at once.

    Sides are rows of a matrix with 1 for each place inside.
    """

    def __init__(self, places: int, flows: Sequence[_Crossing]) -> None:
        import numpy as np

        kind = _kind(sum(flow.amounts[0] for flow in flows))
        self._single = np.zeros((places, places), kind)
        groups: dict[tuple[frozenset[int], frozenset[int]], int] = defaultdict(int)
        for flow in flows:
            if len(flow.sources) == len(flow.targets) == 1:
                self._single[flow.sources[0], flow.targets[0]] += flow.amounts[0]
            else:
                groups[frozenset(flow.sources), frozenset(flow.targets)] += (
                    flow.amounts[0]
                )
        np.fill_diagonal(self._single, 0)
        # The order of the flows can differ between a live answer and its record.
        self.groups = sorted(
            (item for item in groups.items() if item[0][0].isdisjoint(item[0][1])),
            key=lambda item: (-item[1], *map(sorted, item[0])),
        )
        self.spread = self._single.astype(float)
        """The same, rounded and with each flow between groups in equal parts between their places."""
        for (sources, targets), units in self.groups:
            at = np.ix_(list(sources), list(targets))
            self.spread[at] += units / len(sources) / len(targets)

    def __call__(self, sides: Any) -> Any:
        import numpy as np

        total = _crossing(sides, self._single)
        if self.groups:
            flat, starts = [], []
            for end in (0, 1):
                sets = [ends[end] for ends, _ in self.groups]
                flat.append([place for places in sets for place in places])
                starts.append(np.cumsum([0, *map(len, sets)])[:-1])
            inside = sides > 0
            leaves = np.logical_and.reduceat(inside[:, flat[0]], starts[0], axis=1)
            leaves &= ~np.logical_or.reduceat(inside[:, flat[1]], starts[1], axis=1)
            total += leaves @ np.array(
                [units for _, units in self.groups], self._single.dtype
            )
        return total


def _kind(total: int) -> Any:
    """The fastest numbers that add up to a total of units without rounding."""
    import numpy as np

    return float if total < 2**53 else np.int64 if total < 2**63 else object


def _crossing(sides: Any, amounts: Any) -> Any:
    """What goes from inside each side to outside it, given amounts by two places."""
    # Python takes a float times a whole number as a float, but not True times it.
    sides = (sides > 0).astype(amounts.dtype)
    return ((sides @ amounts) * (1 - sides)).sum(axis=1)


class _Search:
    """Looks for a side of a boundary that more traffic must leave than can.

    A side is the set of places that the traffic leaves. This uses only the
    capacities and the demands, so a live answer and its record, which alone has
    loads, give one result. What it finds is always checked in whole units.
    """

    def __init__(self, places: int, links: Sequence[_Crossing]) -> None:
        import numpy as np

        self._places, self._links = places, links
        kind = _kind(sum(link.amounts[0] for link in links))
        self._capacity = capacity = np.zeros((places, places), kind)
        for link in links:
            capacity[link.sources[0], link.targets[0]] = link.amounts[0]
        width = np.minimum(capacity, capacity.T)
        ends = [(link.sources[0], link.targets[0]) for link in links]
        pairs = {(min(pair), max(pair)) for pair in ends}
        groups = _groups(places, sorted(pairs, key=lambda at: (-width[at], at)))
        inside = self._rows(group for group in groups if len(group) < places)
        self._starts = np.concatenate([inside, 1 - inside])
        self._known: dict[frozenset[int], None] = {}
        """The sides found so far. Every later search compares them too."""
        self._open = False
        """Whether the exact search could not decide."""

    def _rows(self, sides: Iterable[frozenset[int]]) -> Any:
        import numpy as np

        listed = list(sides)
        rows = np.zeros((len(listed), self._places))
        for row, side in enumerate(listed):
            rows[row, list(side)] = 1
        return rows

    def find(self, flows: Sequence[_Crossing]) -> tuple[frozenset[int] | None, bool]:
        """A side that is short, if any is found, and whether none can be."""
        side = self.quick(flows)
        if side is not None or self._open:
            return side, False
        most, none = self.exact(flows)
        if most is not None:
            self._known[most] = None
            side = None if none else self.quick(flows)
        if side is None:
            # Start from what the demands ask to separate too.
            every = frozenset(range(self._places))
            for (sources, targets), _ in _Need(self._places, flows).groups[:_SIDES]:
                self._known |= {sources: None, every - targets: None}
            if not none:
                self._open = True
                side = self.quick(flows)
        return side, none

    def quick(self, flows: Sequence[_Crossing]) -> frozenset[int] | None:
        """The side with the least capacity for its need among those found, if short.

        The search starts from the groups that joining over the widest links gives,
        from the places outside them and from the sides that it knows. It moves one
        place at a time into or out of each side for as long as that adds to what
        the links lack.
        """
        import numpy as np

        need = _Need(self._places, flows)
        lack = need.spread - self._capacity.astype(float)

        def share(capacity: Any, needed: Any) -> Any:
            """The capacity for the need, and no limit where nothing has to cross."""
            shares, needed = np.full(len(needed), inf), needed.astype(float)
            return np.divide(
                capacity.astype(float), needed, out=shares, where=needed > 0
            )

        shares = share(
            _crossing(self._starts, self._capacity),
            _crossing(self._starts, need.spread),
        )
        first = self._starts[np.argsort(shares, kind="stable")[:_SIDES]]
        sides = np.concatenate([self._rows(self._known), first])
        seen = [sides]
        for _ in range(2 * self._places):
            # What moving each place over would add. No side may take or lose all.
            change = (sides @ lack - (1 - sides) @ lack.T) * (2 * sides - 1)
            count = sides.sum(axis=1, keepdims=True)
            change[(count == 1) & (sides > 0)] = -inf
            change[(count == self._places - 1) & (sides == 0)] = -inf
            place = change.argmax(axis=1)
            better = change[np.arange(len(sides)), place] > 0
            sides, place = sides[better], place[better]
            if not len(sides):
                break
            moved = np.arange(len(sides)), place
            sides[moved] = 1 - sides[moved]
            seen.append(sides)
        sides = np.concatenate(seen)
        capacity = _crossing(sides, self._capacity)
        needed = np.concatenate([need(part) for part in seen])
        shares = share(capacity, needed)
        order = [
            row
            for row in np.argsort(shares, kind="stable")
            if needed[row] > capacity[row]
        ]
        if not order:
            return None
        found = {}
        for place, row in enumerate(order):
            # Only sides that are as short as the best can be the answer.
            if place >= _SIDES and shares[row] > shares[order[0]] * (1 + 1e-9):
                break
            side = frozenset(sides[row].nonzero()[0].tolist())
            found[side] = Fraction(int(capacity[row]), int(needed[row]))
        self._known |= dict.fromkeys(list(found)[:_SIDES])

        def rank(side: frozenset[int]) -> tuple[Any, ...]:
            places, direction = self.smaller(side)
            return found[side], len(places), direction == "in", sorted(places)

        best = min(found, key=rank)
        self._known[best] = None
        room, _ = _leaving(self._links, best, 2)
        return best if _leaving(flows, best, 1)[0] > room else None

    def exact(self, flows: Sequence[_Crossing]) -> tuple[frozenset[int] | None, bool]:
        """The side that lacks the most, and whether no side at all can be short.

        This is an integer program. A place is inside or not. Capacity counts from
        a place inside to one outside, and a flow counts when all its sources are
        inside and all its targets outside. The side can have room to spare. There
        is none if the network is too large or if no side has to be tried.
        """
        import numpy as np
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import csr_matrix

        joined, room, asked = self._joined(flows)
        if not asked or len(asked) > _MOST_PAIRS:
            return None, not asked
        links = sorted(room.items())
        wanted = sorted(asked.items(), key=lambda item: [*map(sorted, item[0])])
        n = max(joined) + 1
        first = n + len(links)
        rows: list[tuple[dict[int, int], int]] = []
        for at, ((start, end), _) in enumerate(links, n):
            rows.append(({start: 1, end: -1, at: -1}, 0))
        for at, ((sources, targets), _) in enumerate(wanted, first):
            rows += [({at: 1, place: -1}, 0) for place in sources]
            rows += [({at: 1, place: 1}, 1) for place in targets]
        width = first + len(wanted)
        rows.append((dict.fromkeys(range(first, width), -1), -1))
        entries = [
            (factor, row, column)
            for row, (factors, _) in enumerate(rows)
            for column, factor in factors.items()
        ]
        factors, *at = zip(*entries, strict=True)
        total = sum(asked.values())
        answer = milp(
            np.array(
                [0] * n
                + [units / total for _, units in links]
                + [-units / total for _, units in wanted]
            ),
            constraints=LinearConstraint(
                csr_matrix((factors, at), (len(rows), width)),
                ub=cast("Any", [bound for _, bound in rows]),
            ),
            integrality=np.arange(width) < n,
            bounds=Bounds(0, 1),
            options={"node_limit": _MOST_NODES, "mip_rel_gap": 0},
        )
        if answer.x is None:
            return None, False
        side = frozenset(
            place for place, group in enumerate(joined) if answer.x[group] > 0.5
        )
        if answer.status != 0:
            return side, False
        most = -answer.mip_dual_bound * total
        return side, bool(most < 1 - _FLOAT_ERROR * total)

    def _joined(
        self, flows: Iterable[_Crossing]
    ) -> tuple[
        list[int],
        dict[tuple[int, int], int],
        dict[tuple[frozenset[int], frozenset[int]], int],
    ]:
        """Join the places that no side which is short can separate.

        Links with room for all traffic are never short, so their start is not
        inside without their end. Places that such links join both ways stay
        together. This gives the group of each place, and the capacity and the
        traffic between groups.
        """
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import connected_components

        joined = list(range(self._places))
        room: dict[tuple[int, int], int] = defaultdict(int)
        for link in self._links:
            room[link.sources[0], link.targets[0]] += link.amounts[0]
        asked: dict[tuple[frozenset[int], frozenset[int]], int] = defaultdict(int)
        for flow in flows:
            asked[frozenset(flow.sources), frozenset(flow.targets)] += flow.amounts[0]
        count, groups = self._places, list(joined)
        while True:
            joined = [groups[group] for group in joined]
            links, room = room, defaultdict(int)
            for (start, end), units in links.items():
                if units and groups[start] != groups[end]:
                    room[groups[start], groups[end]] += units
            flows_before, asked = asked, defaultdict(int)
            for ends, units in flows_before.items():
                sources, targets = (frozenset(groups[at] for at in end) for end in ends)
                if units and sources.isdisjoint(targets):
                    asked[sources, targets] += units
            total = sum(asked.values())
            wide = [ends for ends, units in room.items() if units >= total]
            if not wide:
                return joined, room, asked
            graph = csr_matrix(
                ([1] * len(wide), tuple(zip(*wide, strict=True))), (count,) * 2
            )
            left, labels = connected_components(graph, connection="strong")
            if left == count:
                return joined, room, asked
            count, groups = left, labels.tolist()

    def smaller(self, side: frozenset[int]) -> tuple[frozenset[int], str]:
        """Name a boundary by its smaller side: out of one is into the other.

        Of two equal sides it is the one that the traffic leaves.
        """
        if 2 * len(side) <= self._places:
            return side, "out"
        return frozenset(range(self._places)) - side, "in"


# The answer


def _wire_directions(
    case: Case, places: Mapping[int, int], q: Fraction
) -> Iterator[tuple[str, str, str, int, int, int, Fraction | None]]:
    """The capacity in units of q, and the measured load, of each direction."""
    from netlab_model import resolved_network

    loads = case.loads if case.has_loads else {}
    # Scopes are never added together, so only a single one gives what crosses.
    carried = next(iter(loads.values())) if len(loads) == 1 else {}
    model = case.model
    network = resolved_network(model)
    links, node = model.links.addresses, cache(model.nodes.addresses.__getitem__)
    for index, row in enumerate(map(int, network.link_rows)):
        a, b = int(network.a[index]), int(network.b[index])
        left, right = places[a], places[b]
        if left == right:
            continue
        link, one, other = links[row], node(a), node(b)
        for column, start, end, origin, destination in (
            (network.capacity.from_a, one, other, left, right),
            (network.capacity.from_b, other, one, right, left),
        ):
            reading = carried.get((link, start, None)) or carried.get(
                (link, start, end)
            )
            yield (
                link,
                start,
                end,
                origin,
                destination,
                floor(Fraction(column.value_at(index)) / q),
                None if reading is None else reading.amount,
            )


def _links(
    case: Case, places: Mapping[int, int], q: Fraction
) -> tuple[list[_Crossing], bool]:
    """What the links between two places carry together, and if their load is known."""
    known = case.has_loads and len(case.loads) == 1
    corridors: dict[tuple[int, int], list] = defaultdict(lambda: [0, Fraction(0)])
    for _, _, _, start, end, units, reading in _wire_directions(case, places, q):
        corridor = corridors[start, end]
        corridor[0] += units
        if reading is None:
            known = False
        else:
            corridor[1] += reading / q
    return [
        _Crossing((start,), (end,), tuple(amounts))
        for (start, end), amounts in corridors.items()
    ], known


def corridor_wires(
    case: Case, boundary: Mapping[str, Any], wires: Iterable[tuple[str, str, str]]
) -> list[dict[str, Any]]:
    """The corridors of a boundary, and the wires and readings of each direction."""
    from ._view_graph import ref_json
    from .views import _exact

    model = case.model
    places, sites, _ = _places(model)
    at = {name: row for row, name in enumerate(model.nodes.addresses)}
    held: dict[frozenset[int], list[list[str]]] = defaultdict(list)
    for link, a, b in wires:
        pair = frozenset((places[at[a]], places[at[b]]))
        held[pair].append([link, a, b])
    known = [ref_json(site) for site in sites]
    q, unit = case._rate(1).amount, case.rate_unit
    found: dict[tuple[int, int], dict[str, Any]] = {}
    for corridor in boundary["corridors"]:
        start, end = corridor["ends"]
        a, b = map(known.index, corridor["refs"])
        if boundary["direction"] == "in":
            start, end, a, b = end, start, b, a
        found[a, b] = {
            **corridor,
            "from": start,
            "to": end,
            "wires": held[frozenset((a, b))],
            "links": [],
        }
    for wire, start, end, a, b, units, load in _wire_directions(case, places, q):
        if (corridor := found.get((a, b))) is not None:
            corridor["links"].append(
                {
                    "wire": wire,
                    "from": start,
                    "to": end,
                    "capacity": _exact(units * q, unit),
                    "load": None if load is None else _exact(load, unit),
                }
            )
    return list(found.values())


def _next_scale(case: Case, scale: Fraction) -> Fraction:
    """The first step of the search above the scale that fits; it does not fit."""
    if case._live is not None:
        step = case._live.request.scale_resolution
        assert step is not None
        return scale + Fraction(step)
    refused = refused_scale(case._case["history"], scale)
    assert refused is not None
    return refused


def refused_scale(history: Iterable[Mapping], scale: Fraction) -> Fraction | None:
    """The least probe above a scale that did not fit, if the search made one."""
    probes = (
        read_fraction(one["scale"]) for one in history if one["outcome"] == "infeasible"
    )
    return min((probe for probe in probes if probe > scale), default=None)


def case_scale_digits(case: Case) -> int:
    """The digits that the scale of a case is written with."""
    from ._view_summary import scale_digits

    assert case.scale is not None
    refused = case.stop_reason == "resolution"
    return scale_digits(case.scale, _next_scale(case, case.scale) if refused else None)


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


def bottleneck(
    case: Case, wires: Iterable[tuple[str, str, str]] | None = None
) -> dict[str, Any] | None:
    """Name the boundary that keeps a healthy case from the next scale.

    None means that the search did not end at a scale that does not fit. An
    answer that is not established gives the closest boundary found, if any.
    With the ``wires`` of the network the boundary also has all that a drawing
    marks: the ``nodes`` of the named side and the ``wires`` across.
    """
    from netlab_model import MissingInput, Refused

    from ._view_graph import ref_json
    from ._view_summary import scale_digits, scale_quantity
    from .views import _exact

    if case.failure is not None or case.stop_reason != "resolution":
        return None
    q, unit = case._rate(1).amount, case.rate_unit
    scale = case.scale or Fraction(0)
    following = _next_scale(case, scale)
    digits = scale_digits(scale, following)
    model = case.model
    view: dict[str, Any] = {
        "status": "not_established",
        "reason": None,
        "scale": None if case.scale is None else scale_quantity(scale, digits),
        "next_scale": scale_quantity(following, digits),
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
    search = _Search(len(names), links)
    found, certain = search.find(asked(stops))
    while found is None:
        stops *= 2
        found = search.quick(asked(stops))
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
        sooner, _ = search.find(asked(fits))
        if sooner is not None:
            stops, found = fits, sooner
        elif stops > over:
            stops, found = over, search.quick(asked(over)) or nearest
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
    marked: dict[str, Any] = {}
    if wires is not None:
        at = {addresses[row]: place for row, place in places.items()}
        across = set(map(frozenset, corridors))
        marked = {
            "nodes": [name for name, place in at.items() if place in inside],
            "wires": [[link, a, b] for link, a, b in wires if {at[a], at[b]} in across],
        }
    return {
        **view,
        "status": "established" if fits == now else "not_established",
        "reason": "boundaries-ruled-out" if certain else None,
        "boundary": {
            "id": _identity([sites[place] for place in inside], direction),
            "places": [names[place] for place in first[:_MAX_NAMED]],
            "refs": [ref_json(sites[place]) for place in first[:_MAX_NAMED]],
            "place_count": len(first),
            "direction": direction,
            "capacity": _exact(capacity * q, unit),
            "limit": scale_quantity(
                fits * step, scale_digits(fits * step, (fits + 1) * step)
            ),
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
            **marked,
        },
    }
