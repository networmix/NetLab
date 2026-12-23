"""Where a network stands: its places, its routes and the outline under them."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from functools import cached_property
from heapq import heapify, heappop, heappush
from typing import TYPE_CHECKING, Any, cast

from ._geography import Point, distance_km, estimate, vector
from ._map import Plane, bend, outline, simplified
from ._view_graph import ref_json

if TYPE_CHECKING:
    import numpy as np

    from ._view_graph import Graph
    from .topology import WireID, _WireTable

MAX_ROUTES = 4000
_MAX_CONFLICTS = 32
# The finest detail of a line and of the outline, as a share of the frame.
_LINE_DETAIL, _LAND_DETAIL = 1 / 4000, 1 / 1500
# A frame below this width shows no outline: its detail is some kilometers.
_OUTLINE_KM = 150
_FRAME_KM = 10
# A round Earth and rounded numbers make up about 1%; a wrong unit is far more.
_TOLERANCE = 1.02
# Ends closer than this, a meter, are at one place.
_CLOSE_KM = 0.001


@dataclass(frozen=True, slots=True)
class Position:
    """A place on the map and what it rests on.

    An ``unplaced`` point has no known direction and stands at the known point
    that leads to it.
    """

    point: Point
    source: str
    inherited_from: str | None = None


@dataclass(slots=True)
class Route:
    """What the same wires follow: one line or several, each through its places."""

    lines: list[list[str | Point]] = field(default_factory=list)
    wires: dict[WireID, Fraction] = field(default_factory=dict)


def _leads(ends: np.ndarray) -> bool:
    """Whether both ends have a place and these differ."""
    return len(ends) == 2 and bool((abs(ends[0] - ends[1]) > 1e-9).any())


class Geography:
    """The places of one model, stated, inherited or estimated from lengths."""

    def __init__(self, graph: Graph) -> None:
        self._base, self._attributes = graph.base, graph.attributes
        self._physical = graph.base.physical
        self._estimates = estimate({}, ())
        self.assumed = 0
        self.conflicts: list[dict] = []
        self._ends: set[str] = set()
        self._unfolded: dict[str, list[str]] = {}
        self._inner: dict[str, str] = {}
        if self._attributes.located:
            self._read_elements()

    # Lengths

    def _around(self, address: str) -> str:
        """The nearest chain among an element and those that hold it, or the outermost."""
        while not self._physical[address].segments:
            holder = self._physical[address].holder
            if holder is None or self._physical[holder].ends is None:
                break
            address = holder
        return address

    def carrier(self, address: str) -> str:
        """The element whose course an element follows.

        What an element holds lies inside it, so both follow one course: that
        of the nearest chain around, or of the first chain inside.
        """
        address = self._around(address)
        return self._inner.get(address, address)

    def _read_inner(self) -> None:
        """Find the chain inside each element that has none of its own around it."""
        for address, item in self._physical.items():
            holder = item.holder
            if not item.segments or holder is None:
                continue
            if self._physical[holder].ends is None:
                continue
            outer = self._around(holder)
            if self._physical[outer].segments or outer in self._inner:
                continue
            # A chain that leads through the element itself does not unfold it.
            pending, passed = [address], {address}
            while pending:
                for segment in self._physical[pending.pop()].segments or ():
                    follows = self.carrier(segment)
                    if follows not in passed:
                        passed.add(follows)
                        pending.append(follows)
            if outer not in passed:
                self._inner[outer] = address

    def _pieces(self, address: str) -> list[str]:
        """Unfold a course into the elements without segments, end to end."""
        unfolded, pending = self._unfolded, [address]
        while pending:
            current = pending[-1]
            segments = self._physical[current].segments or ()
            parts = [self.carrier(segment) for segment in segments]
            missing = [
                part
                for part in parts
                if part not in unfolded and self._physical[part].segments
            ]
            if missing:
                pending += missing
                continue
            pending.pop()
            within = [unfolded.get(part) or [part] for part in parts]
            unfolded[current] = self._end_to_end(within) if parts else [current]
        return unfolded[address]

    def _end_to_end(self, parts: Sequence[list[str]]) -> list[str]:
        """Join parts of a course. One can list its elements from its other end."""
        found: list[str] = []
        for index, part in enumerate(parts):
            if len(part) > 1 and len(parts) > 1:
                after = index + 1 < len(parts)
                near = parts[index + 1] if after else parts[index - 1]
                last = any(self._meet(part[-1], near[at]) for at in (0, -1))
                if last != after:
                    part = part[::-1]
            found += part
        return found

    def _meet(self, first: str, second: str) -> bool:
        """Whether two elements share an end, or one end holds the other."""
        a, b = (
            cast("tuple[str, str]", self._physical[at].ends) for at in (first, second)
        )
        return any(self._joins(end, b) for end in a)

    def _stated_lengths(self, elements: Iterable[str]) -> dict[str, float]:
        """Read the length of each element that states one itself.

        Others have that of their holder or the sum of their segments. A chain
        states a length only if one of its segments has none.
        """
        physical = self._physical
        found = {}
        for address in elements:
            item = physical[address]
            if item.length is None:
                continue
            if item.segments:
                stated = any(physical[at].length is None for at in item.segments)
            else:
                stated = (
                    item.holder is None or physical[item.holder].length != item.length
                )
            if stated:
                found[address] = float(item.length.amount)
        return found

    def _delayed(self, elements: Iterable[str]) -> dict[str, float]:
        """Read lengths from stated delays where the medium has a coefficient."""
        from netlab_model import State

        table = cast("_WireTable", self._base.wires).model.physical
        delays, rates = table.column("delay"), table.column("delay_per_length")
        found = {}
        for address in elements:
            (row,) = table.rows((address,))
            if delays.state[row] != State.STATED:
                continue
            at: str | None = address
            while at is not None:
                (source,) = table.rows((at,))
                if rates.state[source] == State.STATED:
                    rate = float(cast(Any, rates.value_at(source)))
                    if rate:
                        found[address] = float(cast(Any, delays.value_at(row))) / rate
                    break
                at = self._physical[at].holder
        return found

    def _course_lengths(self, *known: Mapping[str, float]) -> dict[str, float]:
        """Read the length of each course from what its elements state.

        The outermost element says it, or else the shortest length stated
        inside. Later mappings count where the earlier ones say nothing.
        """
        found: dict[str, float] = {}
        for lengths in known:
            outer: dict[str, float] = {}
            inside: dict[str, float] = {}
            for address, length in lengths.items():
                around = self._around(address)
                course = self._inner.get(around, around)
                if address == around:
                    outer[course] = length
                else:
                    inside[course] = min(length, inside.get(course, length))
            found = inside | outer | found
        return found

    def _share_rest(
        self,
        chains: Sequence[str],
        totals: Mapping[str, float],
        lengths: dict[str, float | None],
    ) -> None:
        """Give what the chains leave over to their pieces without a length.

        The chain with the fewest such pieces goes first, so what follows from
        the lengths comes before what is shared.
        """
        within: dict[str, list[int]] = {}
        left = {}
        for index, address in enumerate(chains):
            open_ = [at for at in self._pieces(address) if lengths[at] is None]
            if open_:
                left[index] = len(open_)
                for piece in open_:
                    within.setdefault(piece, []).append(index)

        def order(index: int) -> tuple[int, int, int]:
            return left[index], len(self._pieces(chains[index])), index

        def solve(basis: Mapping[str, float] | None) -> None:
            queue = [order(i) for i in left if basis is None or chains[i] in basis]
            heapify(queue)
            while queue:
                entry = heappop(queue)
                index = entry[-1]
                if index not in left:
                    continue
                if entry != order(index):
                    heappush(queue, order(index))
                    continue
                pieces = self._pieces(chains[index])
                known = [at for piece in pieces if (at := lengths[piece]) is not None]
                if basis is None:
                    if not known:
                        continue
                    share = sum(known) / len(known)
                else:
                    share = (basis[chains[index]] - sum(known)) / left[index]
                    # A course is longer than the straight way, which can leave nothing.
                    if share <= 0 and basis is not totals:
                        continue
                for piece in pieces:
                    if lengths[piece] is None:
                        lengths[piece] = max(share, 0.0)
                        for other in within[piece]:
                            left[other] -= 1
                            if not left[other]:
                                del left[other]

        solve(totals)
        solve({at: way for at in chains if (way := self._straight(at)) is not None})
        solve(None)

    def _read_elements(self) -> None:
        physical, places = self._physical, self._attributes.places
        units = cast("_WireTable", self._base.wires).model.units
        self._unit_km = 0.001 if getattr(units.length, "value", "km") == "m" else 1.0
        self._read_inner()
        elements = [at for at, item in physical.items() if item.ends is not None]
        stated = self._stated_lengths(elements)
        delayed = self._delayed(at for at in elements if physical[at].length is None)
        totals = self._course_lengths(stated, delayed)
        courses = [at for at in elements if self.carrier(at) == at]
        chains = [at for at in courses if physical[at].segments]
        lengths = {at: totals.get(at) for at in courses if not physical[at].segments}
        own = stated | delayed
        for address in chains:
            pieces = [lengths[piece] for piece in self._pieces(address)]
            if address not in own and None not in pieces:
                own[address] = sum(cast("list[float]", pieces))
        self._find_conflicts(own)

        for address, length in lengths.items():
            self._ends.update(cast("tuple[str, str]", physical[address].ends))
            if length is None:
                self.assumed += 1
                lengths[address] = self._straight(address)
        self._share_rest(chains, totals, lengths)
        known = [length for length in lengths.values() if length is not None]
        usual = sum(known) / len(known) if known else 1.0
        located, edges = {}, []
        for address, length in lengths.items():
            a, b = cast("tuple[str, str]", physical[address].ends)
            if places[a] is not None and places[b] is not None:
                continue
            joints = []
            for end in (a, b):
                if (location := places[end]) is not None:
                    located[end] = location[:2]
                joints.append(end if location is not None else self._point(end))
            edges.append((*joints, usual if length is None else length))
        self._estimates = estimate(located, edges)

    def _straight(self, address: str) -> float | None:
        """The straight way between the ends of an element, if both have coordinates."""
        ends = cast("tuple[str, str]", self._physical[address].ends)
        a, b = (self._attributes.places[end] for end in ends)
        if a is None or b is None:
            return None
        return distance_km(a[:2], b[:2]) / self._unit_km

    def _find_conflicts(self, lengths: Mapping[str, float]) -> None:
        """List elements shorter than the distance between their known ends."""
        for address, amount in lengths.items():
            holder = self._physical[address].holder
            if holder is not None and lengths.get(holder) == amount:
                continue
            way = self._straight(address)
            length, straight = amount * self._unit_km, (way or 0) * self._unit_km
            if straight > length * _TOLERANCE + _CLOSE_KM:
                self.conflicts.append(
                    {
                        "ref": ref_json(("physical", address)),
                        "name": address,
                        "length_km": length,
                        "distance_km": straight,
                        "text": f"{address}: length {length:.6g} km, but its ends "
                        f"are {straight:.6g} km apart",
                    }
                )
        self.conflicts.sort(key=lambda row: row["length_km"] - row["distance_km"])

    # Places

    def _point(self, address: str) -> str | None:
        """The point of the estimate that a place without coordinates is at.

        A place stands with the outermost end of an element around it.
        """
        found, at = None, address
        while at is not None and self._attributes.places[at] is None:
            if at in self._ends:
                found = at
            at = self._physical[at].holder
        return found

    def place(self, address: str) -> Position | None:
        """Find a physical place, through the places that it stands in."""
        location = self._attributes.places[address]
        if location is not None:
            latitude, longitude, source = location
            kind = "stated" if source is None else "inherited"
            return Position((latitude, longitude), kind, source)
        at = self._point(address)
        found = None if at is None else self._estimates.get(at)
        if found is None:
            return None
        return Position(found.point, "estimated" if found.fixed else "unplaced")

    def node(self, address: str) -> Position | None:
        node = self._base.nodes.get(address)
        location = self._attributes.nodes.get(address)
        if location is not None and location[2] is None:
            return Position((location[0], location[1]), "stated")
        return None if node is None or node.site is None else self.place(node.site)

    def counts(self, sites: Iterable[tuple[str, str]]) -> dict[str, int]:
        """Count the ends of elements and the sites by what their place rests on."""
        counts = {"stated": 0, "inherited": 0, "estimated": 0, "unplaced": 0}
        places, named = self._attributes.places, set(self._ends)
        for kind, address in sites:
            if kind == "physical":
                named.add(address)
            else:
                stands = self.node(address)
                counts["unplaced" if stands is None else stands.source] += 1
        for address in named:
            location = places[address]
            if location is not None:
                source = "stated" if location[2] is None else "inherited"
            else:
                at = self._point(address)
                fixed = at is not None and self._estimates.fixed(at)
                source = "estimated" if fixed else "unplaced"
            counts[source] += 1
        return counts

    # Routes

    def source(self, lines: Iterable[Iterable[str | Point]]) -> str:
        """Say what the course of lines rests on, by its least certain place."""
        estimated = False
        for item in (place for line in lines for place in line):
            if not isinstance(item, str):
                return "straight"
            if self._attributes.places[item] is None:
                at = self._point(item)
                if at is None or not self._estimates.fixed(at):
                    return "unplaced"
                estimated = True
        return "estimated" if estimated else "stated"

    def course(self, address: str) -> list[tuple[str, str, str]]:
        """Follow a carrier: each element with the places it leads from and to."""
        pieces = self._pieces(self.carrier(address))
        ends = [cast("tuple[str, str]", self._physical[at].ends) for at in pieces]
        steps = []
        for index, (a, b) in enumerate(ends):
            if index + 1 < len(ends):
                turned = not self._joins(b, ends[index + 1])
            else:
                turned = index > 0 and self._joins(b, ends[index - 1])
            steps.append((pieces[index], b, a) if turned else (pieces[index], a, b))
        return steps

    def _joins(self, place: str, ends: tuple[str, str]) -> bool:
        """Whether an element with these ends leads on from a place."""
        return any(self._holds(place, end) or self._holds(end, place) for end in ends)

    def _holds(self, outer: str, place: str) -> bool:
        at: str | None = place
        while at is not None and at != outer:
            at = self._physical[at].holder
        return at is not None

    def line(self, places: Iterable[str | Point]) -> np.ndarray:
        """Turn places into unit vectors; those without a place are passed over."""
        import numpy as np

        known, estimates = self._attributes.places, self._estimates
        rows = []
        for item in places:
            location = known[item] if isinstance(item, str) else item
            if location is not None:
                rows.append(vector((location[0], location[1])))
                continue
            at = self._point(cast(str, item))
            if at is not None and (number := estimates.number(at)) is not None:
                rows.append(estimates.vectors[number])
        return np.array(rows).reshape(-1, 3)


class NetworkMap:
    """The routes of all wires between cities, on one plane."""

    def __init__(
        self,
        geography: Geography,
        wires: Mapping[WireID, tuple[Point, Point]],
        cities: np.ndarray,
        sites: Iterable[tuple[str, str]],
        graph: Graph,
    ) -> None:
        self.geography = geography
        self.plane = Plane(cities)
        self._counts = geography.counts(sites)
        self._base = graph.base
        self.routes = self._share_routes(wires)
        self.over: dict[WireID, list[int]] = {}
        for index, route in enumerate(self.routes):
            for key in route.wires:
                self.over.setdefault(key, []).append(index)
        import numpy as np

        self._lines = [
            [self.plane.project(bend(geography.line(line))) for line in route.lines]
            for route in self.routes
        ]
        drawn = np.concatenate(
            [
                self.plane.project(cities),
                *(line for lines in self._lines for line in lines),
            ]
        )
        low, high = drawn.min(axis=0), drawn.max(axis=0)
        room = np.maximum((high - low) * 0.08, _FRAME_KM)
        self._extent = [*(low - room).tolist(), *(high + room).tolist()]
        self.width = float(max(high - low + 2 * room))

    def _share_routes(self, wires: Mapping[WireID, tuple[Point, Point]]) -> list[Route]:
        """Split the courses of wires where they part, and draw a shared part once."""
        followers: dict[object, dict[WireID, Fraction]] = {}
        courses: dict[object, list[tuple[object, str | Point, str | Point]]] = {}
        for key, (a, b) in wires.items():
            carriers = self._base.wire_summary(key).carriers
            circuits = [carrier.circuits for carrier in carriers]
            total = sum(count or 0 for count in circuits)
            shares: dict[object, Fraction] = {}
            for carrier, count in zip(carriers, circuits, strict=True):
                share = (
                    Fraction(count or 0, total) if total else Fraction(1, len(carriers))
                )
                name = self.geography.carrier(carrier.address)
                if name not in courses:
                    ends = self._base.physical[name].ends
                    leads = _leads(self.geography.line(ends or ()))
                    courses[name] = [*self.geography.course(name)] if leads else []
                if courses[name]:
                    shares[name] = shares.get(name, Fraction(0)) + share
            if not shares:
                # Nothing says how the wire runs, so it is drawn straight.
                name = (a, b) if a <= b else (b, a)
                courses.setdefault(name, [(name, *name)])
                shares[name] = Fraction(1)
            for name, share in shares.items():
                followers.setdefault(name, {})[key] = share

        # Most pieces follow one another under the same names, so each list of
        # names is made once and stands for all its pieces.
        over: dict[object, tuple] = {}
        longer: dict[tuple[tuple, object], tuple] = {}
        for name in followers:
            for piece, _, _ in courses[name]:
                names = over.get(piece, ())
                found = longer.get((names, name))
                if found is None:
                    found = longer[names, name] = (*names, name)
                over[piece] = found
        routes: dict[tuple, Route] = {}
        for name in followers:
            before, line = None, []
            for piece, start, end in courses[name]:
                # A drawn piece leaves the table, so it is not drawn again.
                shared = over.pop(piece, None)
                if shared is not before:
                    before = shared
                    if shared is not None:
                        line = [start]
                        routes.setdefault(shared, Route()).lines.append(line)
                if shared is not None:
                    line.append(end)
        for shared_by, route in routes.items():
            for name in shared_by:
                for key, share in followers[name].items():
                    route.wires[key] = route.wires.get(key, Fraction(0)) + share
        return list(routes.values())

    def _flat(self, line: np.ndarray) -> list[float]:
        """Write a line as x, y, x, y in km, to the detail that a screen shows."""
        digits = 1 if self.width > 1000 else 3
        return (
            simplified(line, self.width * _LINE_DETAIL).round(digits).ravel().tolist()
        )

    def capacity(self, wires: Mapping[WireID, Fraction]) -> Fraction:
        """Add up what the wires carry each way; of two directions, the larger."""
        total = Fraction(0)
        for key, share in wires.items():
            sides = self._base.wire_summary(key).directions
            total += share * max(side.capacity.amount for side in sides)
        return total

    def physical_paths(self, address: str) -> list[list[float]]:
        """The line of an element, or the point where a place stands."""
        if self._base.physical[address].ends is None:
            places = [address]
        else:
            steps = self.geography.course(address)
            places = [steps[0][1], *(step[2] for step in steps)]
        line = self.geography.line(places)
        return [self._flat(self.plane.project(bend(line)))] if len(line) else []

    def wire_paths(self, key: WireID) -> list[list[float]]:
        """The whole course of a wire between cities."""
        return [
            self._flat(line)
            for index in self.over.get(key, ())
            for line in self._lines[index]
        ]

    @cached_property
    def _outline(self) -> dict[str, list] | None:
        if self.width < _OUTLINE_KM:
            return None
        west, north, east, south = self._extent
        across, down = east - west, south - north
        side = max(across, down)
        # Room to move the map, whatever the shape of the window.
        frame = west - side, north - side, east + side, south + side
        found = outline(self.plane, frame, self.width * _LAND_DETAIL)
        return {
            layer: [line.round(0).astype(int).ravel().tolist() for line in lines]
            for layer, lines in found.items()
        }

    def view(self) -> dict[str, Any]:
        routes = self.routes[:MAX_ROUTES]
        latitude, longitude = self.plane.center
        conflicts = self.geography.conflicts
        return {
            "projection": {
                "name": "Lambert azimuthal equal-area",
                "latitude": latitude,
                "longitude": longitude,
                "unit": "km",
            },
            "extent": self._extent,
            "outline": self._outline,
            "routes": [
                {
                    "paths": [self._flat(line) for line in lines],
                    "links": len(route.wires),
                    "capacity": float(self.capacity(route.wires)),
                    "source": self.geography.source(route.lines),
                }
                for route, lines in zip(routes, self._lines, strict=False)
            ],
            "routes_omitted": len(self.routes) - len(routes),
            "points": self._counts,
            "assumed_lengths": self.geography.assumed,
            "conflicts": {"total": len(conflicts), "items": conflicts[:_MAX_CONFLICTS]},
            "text": self._text(),
        }

    def _text(self) -> list[str]:
        counts = self._counts
        words = {
            "stated": "with coordinates",
            "inherited": "at the coordinates of the place around them",
            "estimated": "estimated from lengths",
            "unplaced": "without a place",
        }
        parts = [
            f"{counts[name]} {text}" for name, text in words.items() if counts[name]
        ]
        text = [f"Points: {', '.join(parts)}"]
        if self.geography.assumed:
            text.append(
                f"{self.geography.assumed} elements state no length and share what is left"
            )
        if conflicts := self.geography.conflicts:
            text.append(
                f"{len(conflicts)} elements are shorter than the distance between "
                "their ends; check the units of length and delay"
            )
        return text
