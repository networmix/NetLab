"""Find alternative paths over the laid cables of a model."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from fractions import Fraction
from heapq import heappop, heappush
from itertools import count
from typing import TYPE_CHECKING

from ._geography import Point, distance_km
from ._view_attributes import Attributes, Location
from .results import Quantity
from .topology import Topology, topology

if TYPE_CHECKING:
    from collections.abc import Mapping

    from netlab_model import Model


@dataclass(frozen=True, slots=True)
class CableRoute:
    """A path and its length evidence, all in source-to-destination order.

    `shared[i]` lists cables also used by route i, with an empty entry for
    this route itself. `length` is None if any cable has unknown length.
    """

    cables: tuple[str, ...]
    through: tuple[str, ...]
    length: Quantity | None
    estimated: tuple[str, ...]
    unknown: tuple[str, ...]
    shared: tuple[tuple[str, ...], ...] = ()


_Cost = tuple[int, int, Fraction]
_Edge = tuple[str, str, _Cost]
_Stop = tuple[str, str]
_Arrival = tuple[_Stop, str, _Cost]


def _meets(a: str, b: str) -> bool:
    return a == b or a.startswith(b + "/") or b.startswith(a + "/")


def _shortest(
    graph: dict[str, list[_Edge]],
    starts: tuple[str, ...],
    ends: set[str],
    unit: str,
    blocked: str | None = None,
) -> tuple[_Cost, CableRoute] | None:
    order = count()
    zero = (0, 0, Fraction(0))
    # A vertex cannot finish a route that started there. Two origins are
    # enough at every vertex because a destination can exclude only itself.
    origins_needed = 1 if ends.isdisjoint(starts) else 2
    arrived: dict[str, set[str]] = defaultdict(set)
    previous: dict[_Stop, _Arrival] = {}
    queue: list[tuple[_Cost, int, _Stop, _Arrival | None]] = [
        (zero, next(order), (start, start), None) for start in starts
    ]
    while queue:
        cost, _, stop, arrival = heappop(queue)
        at, origin = stop
        settled = arrived[at]
        if origin in settled or len(settled) == origins_needed:
            continue
        settled.add(origin)
        if arrival is not None:
            previous[stop] = arrival
        if at in ends and at != origin:
            cables, through, estimated, unknown = [], [], [], []
            while stop in previous:
                stop, cable, evidence = previous[stop]
                cables.append(cable)
                through.append(stop[0])
                if evidence[0]:
                    unknown.append(cable)
                if evidence[1]:
                    estimated.append(cable)
            return cost, CableRoute(
                tuple(reversed(cables)),
                tuple(reversed(through[:-1])),
                None if unknown else Quantity(cost[2], unit),
                tuple(reversed(estimated)),
                tuple(reversed(unknown)),
            )
        for destination, cable, evidence in graph[at]:
            reached = arrived[destination]
            if cable == blocked or origin in reached or len(reached) == origins_needed:
                continue
            candidate = (
                cost[0] + evidence[0],
                cost[1] + evidence[1],
                cost[2] + evidence[2],
            )
            heappush(
                queue,
                (
                    candidate,
                    next(order),
                    (destination, origin),
                    (stop, cable, evidence),
                ),
            )
    return None


def cable_routes(
    model: Model, source: str, destination: str, *, limit: int = 4
) -> tuple[CableRoute, ...]:
    """Find routes between two physical place addresses in an effective model.

    Search the laid cables in both directions. At either end a cable may meet the
    place itself, a container, or a contained place. Paths are ranked by the
    number of unknown cable lengths, then the number estimated from coordinates,
    then the sum of known and estimated lengths in the model's length unit.
    Find the best path first, then the best alternative avoiding each of its
    cables in turn. Return up to `limit` distinct paths in rank order.

    Return an empty tuple if the places coincide or no cable route connects them.
    Unknown addresses raise KeyError and carrier addresses raise ValueError.
    """
    if type(limit) is not int or limit < 1:
        raise ValueError("limit must be a positive integer")
    return _routes(
        topology(model), source, destination, model.units.effective_length, limit
    )


def route_reading(
    model: Model, source: str, destination: str
) -> tuple[tuple[CableRoute, ...], Quantity | None]:
    from netlab_model import read_fraction

    base = topology(model)
    unit = model.units.effective_length
    attributes = Attributes(base)
    routes = _routes(base, source, destination, unit, 4, attributes.places)
    points = attributes.map_points(base)
    length = _straight_length(points.get(source), points.get(destination), unit)
    suggested = (
        None
        if length is None
        else Quantity(read_fraction(format(float(length), ".4g")), unit)
    )
    return routes, suggested


def _straight_length(
    first: Point | None, last: Point | None, unit: str
) -> Fraction | None:
    from netlab_model import read_fraction

    if first is None or last is None:
        return None
    km = distance_km(first, last)
    return read_fraction(str(km)) * (1000 if unit == "m" else 1)


def _routes(
    base: Topology,
    source: str,
    destination: str,
    unit: str,
    limit: int,
    locations: Mapping[str, Location | None] | None = None,
) -> tuple[CableRoute, ...]:
    for name in (source, destination):
        place = base.physical[name]
        if place.ends is not None or place.segments:
            raise ValueError(f"{name!r} is a carrier, not a physical place")
    if source == destination:
        return ()

    graph: dict[str, list[_Edge]] = defaultdict(list)
    for cable in base.physical.values():
        if cable.ends is None or cable.segments:
            continue
        a, b = cable.ends
        if cable.length is not None:
            cost = (0, 0, cable.length.amount)
        else:
            if locations is None:
                locations = Attributes(base).places
            first, last = locations.get(a), locations.get(b)
            length = _straight_length(
                None if first is None else (first[0], first[1]),
                None if last is None else (last[0], last[1]),
                unit,
            )
            cost = (1, 0, Fraction()) if length is None else (0, 1, length)
        graph[a].append((b, cable.address, cost))
        graph[b].append((a, cable.address, cost))

    starts = tuple(end for end in graph if _meets(end, source))
    ends = {end for end in graph if _meets(end, destination)}
    first_route = _shortest(graph, starts, ends, unit)
    if first_route is None:
        return ()
    found = [first_route]
    seen = {first_route[1].cables, first_route[1].cables[::-1]}
    if limit > 1:
        for cable in first_route[1].cables:
            other = _shortest(graph, starts, ends, unit, blocked=cable)
            if other is not None and other[1].cables not in seen:
                found.append(other)
                seen.update((other[1].cables, other[1].cables[::-1]))
    routes = [route for _, route in sorted(found, key=lambda one: one[0])[:limit]]
    used = [set(route.cables) for route in routes]
    return tuple(
        replace(
            route,
            shared=tuple(
                ()
                if i == j
                else tuple(cable for cable in route.cables if cable in other)
                for j, other in enumerate(used)
            ),
        )
        for i, route in enumerate(routes)
    )
