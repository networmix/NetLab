"""Where a network stands: its places, its routes and the outline under them."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from functools import cached_property
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, cast

from ._geography import EARTH_KM, Point, distance_km, estimate, leading, vector
from ._lengths import Chain, Known, lengths
from ._map import Plane, outline, significance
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
        if self._attributes.located:
            self._read_elements()

    # Lengths

    @cached_property
    def _around(self) -> dict[str, str]:
        """The nearest chain among each element and its holders, or the outermost."""
        found: dict[str, str] = {}
        for address, item in self._physical.items():
            passed = []
            while item.ends is not None and address not in found:
                passed.append(address)
                holder = item.holder
                if item.segments or holder is None:
                    break
                if self._physical[holder].ends is None:
                    break
                address, item = holder, self._physical[holder]
            if passed:
                found.update(dict.fromkeys(passed, found.get(address, address)))
        return found

    @cached_property
    def _courses(self) -> dict[str, str]:
        """The element whose course each element follows.

        What an element holds lies inside it, so both follow one course: that
        of the nearest chain around, or of the only chain inside.
        """
        physical, around = self._physical, self._around
        held: dict[str, list[str]] = {}
        for address, item in physical.items():
            if item.segments and item.holder in around:
                outer = around[item.holder]
                if not physical[outer].segments:
                    held.setdefault(outer, []).append(address)
        inner = {outer: chains[0] for outer, chains in held.items() if len(chains) == 1}

        def returns(outer: str) -> bool:
            """Whether the chain in an element leads through the element itself."""
            pending, passed = [inner[outer]], {inner[outer]}
            while pending:
                for segment in physical[pending.pop()].segments or ():
                    follows = around[segment]
                    follows = inner.get(follows, follows)
                    if follows not in passed:
                        passed.add(follows)
                        pending.append(follows)
                    if around[segment] == outer:
                        return True
            return False

        turning = {outer for outer in inner if returns(outer)}
        return {
            address: outer if outer in turning else inner.get(outer, outer)
            for address, outer in around.items()
        }

    def carrier(self, address: str) -> str:
        """The element whose course an element follows."""
        return self._courses[address]

    def _pieces(self, address: str) -> list[str]:
        """Unfold a course into the elements without segments, end to end."""
        physical, courses = self._physical, self._courses
        unfolded, pending = self._unfolded, [address]
        while pending:
            current = pending[-1]
            segments = physical[current].segments or ()
            parts = [courses[segment] for segment in segments]
            chains = [part for part in parts if physical[part].segments]
            missing = [part for part in chains if part not in unfolded]
            if missing:
                pending += missing
                continue
            pending.pop()
            if chains:
                within = [unfolded.get(part) or [part] for part in parts]
                parts = self._end_to_end(within)
            unfolded[current] = parts or [current]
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

    def _stated_lengths(self, elements: Iterable[str]) -> dict[str, Fraction]:
        """Read the length of each element that states one itself.

        Others have that of their holder or the sum of their segments. A chain
        states a length only if one of its segments has none.
        """
        from netlab_model import State

        table = cast("_WireTable", self._base.wires).model.physical
        states = table.column("length").state
        physical = self._physical
        found = {}
        for address in elements:
            item = physical[address]
            if item.length is None:
                continue
            if item.segments:
                stated = any(physical[at].length is None for at in item.segments)
            elif item.holder is None or physical[item.holder].length != item.length:
                stated = True
            elif physical[item.holder].segments:
                row = table.row(address)
                stated = states[row] == State.STATED
            else:
                stated = False
            if stated:
                found[address] = item.length.amount
        return found

    def _delayed(self, elements: Iterable[str]) -> dict[str, Fraction]:
        """Read lengths from stated delays where the medium has a coefficient."""
        from netlab_model import State

        table = cast("_WireTable", self._base.wires).model.physical
        delays, rates = table.column("delay"), table.column("delay_per_length")
        found: dict[str, Fraction] = {}
        if not any(state == State.STATED for state in set(delays.state)):
            return found
        for address in elements:
            row = table.row(address)
            if delays.state[row] != State.STATED:
                continue
            at: str | None = address
            while at is not None:
                source = table.row(at)
                if rates.state[source] == State.STATED:
                    rate = Fraction(cast(Any, rates.value_at(source)))
                    if rate:
                        delay = Fraction(cast(Any, delays.value_at(row)))
                        found[address] = delay / rate
                    break
                at = self._physical[at].holder
        return found

    @cached_property
    def _held(self) -> dict[str, str]:
        """The element around each element that lies in another one."""
        physical = self._physical
        return {
            address: item.holder
            for address, item in physical.items()
            if item.ends is not None
            and item.holder is not None
            and physical[item.holder].ends is not None
        }

    def _holders(self, address: str) -> Iterator[str]:
        """The elements that hold an element, from the inside."""
        while (holder := self._held.get(address)) is not None:
            yield holder
            address = holder

    def _measured(
        self, courses: Iterable[str], *ranks: Mapping[str, Fraction]
    ) -> dict[str, Known]:
        """Read the length of each course from the first rank that has one.

        The outermost element says it, or else the shortest length stated
        inside by an element that no other one holds which states a length.
        """
        found: dict[str, Known] = {}
        held = self._held
        for rank, stated in enumerate(ranks):
            inside: dict[str, Fraction] = {}
            for address, length in stated.items():
                if address in held and any(
                    at in stated for at in self._holders(address)
                ):
                    continue
                course = self._courses[address]
                inside[course] = min(length, inside.get(course, length))
            for course in courses if stated else ():
                if course in found:
                    continue
                length = stated.get(course)
                if course in held:
                    for holder in self._holders(course):
                        length = stated.get(holder, length)
                if length is None:
                    length = inside.get(course)
                if length is not None:
                    found[course] = Known(length, rank)
        return found

    def _read_elements(self) -> None:
        physical, places = self._physical, self._attributes.places
        units = cast("_WireTable", self._base.wires).model.units
        self._unit_km = 0.001 if units.effective_length == "m" else 1.0
        elements = [at for at, item in physical.items() if item.ends is not None]
        stated = self._stated_lengths(elements)
        delayed = self._delayed(elements)
        courses = [at for at in elements if self._courses[at] == at]
        measured = self._measured(courses, stated, delayed)
        lines = {at: measured.get(at) for at in courses if not physical[at].segments}
        chains = [
            Chain(self._pieces(at), measured.get(at), self._straight(at))
            for at in courses
            if physical[at].segments
        ]
        own = stated | delayed
        for address in courses:
            if physical[address].segments and address not in own:
                known = [lines[piece] for piece in self._pieces(address)]
                if None not in known:
                    own[address] = sum(
                        (cast(Known, piece).length for piece in known), Fraction(0)
                    )
        self._find_conflicts(own)

        located: dict[str, Point] = {}
        joints: dict[str, tuple[str, str]] = {}
        ends = {at: cast("tuple[str, str]", physical[at].ends) for at in lines}
        self._ends = {end for pair in ends.values() for end in pair}
        for address, length in lines.items():
            if length is None:
                self.assumed += 1
                if (straight := self._straight(address)) is not None:
                    lines[address] = Known(straight, 2)
            pair = []
            for end in ends[address]:
                if (location := places[end]) is None:
                    pair.append(cast(str, self._point(end)))
                else:
                    located[end] = location[:2]
                    pair.append(end)
            joints[address] = pair[0], pair[1]

        def usual(
            found: Mapping[str, float], met: Sequence[tuple[Fraction, Chain]]
        ) -> float:
            """The mean length on the ways between known places."""
            marks = leading(located, joints.values())
            aside = {at for at, mark in zip(joints, marks, strict=True) if not mark}
            known = [length for at, length in found.items() if at not in aside]
            if known:
                return sum(known) / len(known)
            totals = [
                (float(length), len(chain.elements))
                for length, chain in met
                if chain.known and not aside.issuperset(chain.elements)
            ]
            count = sum(count for _, count in totals)
            return sum(length for length, _ in totals) / count if count else 1.0

        found = lengths(lines, chains, usual)
        edges = [
            (a, b, found[address])
            for address, (a, b) in joints.items()
            if places[a] is None or places[b] is None
        ]
        self._estimates = estimate(located, edges)

    def _straight(self, address: str) -> Fraction | None:
        """The straight way between the ends of an element, if both have coordinates."""
        ends = cast("tuple[str, str]", self._physical[address].ends)
        a, b = (self._attributes.places[end] for end in ends)
        if a is None or b is None:
            return None
        return Fraction(distance_km(a[:2], b[:2]) / self._unit_km)

    def _find_conflicts(self, lengths: Mapping[str, Fraction]) -> None:
        """List elements shorter than the distance between their known ends."""
        for address, amount in lengths.items():
            holder = self._physical[address].holder
            if holder is not None and lengths.get(holder) == amount:
                continue
            way = self._straight(address)
            length = float(amount) * self._unit_km
            straight = float(way or 0) * self._unit_km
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
        pieces, physical = self._pieces(self.carrier(address)), self._physical
        ends = cast("list[tuple[str, str]]", [physical[at].ends for at in pieces])
        steps = []
        for index, (a, b) in enumerate(ends):
            if index + 1 < len(ends):
                after = ends[index + 1]
                turned = b not in after and not self._joins(b, after)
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
        self._under: dict[object, int] = {}
        self.routes = self._share_routes(wires)
        self.over: dict[WireID, list[int]] = {}
        for index, route in enumerate(self.routes):
            for key in route.wires:
                self.over.setdefault(key, []).append(index)
        import numpy as np

        self._lines = [
            [
                part
                for line in route.lines
                for part in self.plane.lines(geography.line(line))
            ]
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
        position: dict[tuple, int] = {}
        for name in followers:
            before, line = None, []
            for piece, start, end in courses[name]:
                # A drawn piece leaves the table, so it is not drawn again.
                shared = over.pop(piece, None)
                if shared is not before:
                    before = shared
                    if shared is not None:
                        line = [start]
                        position.setdefault(shared, len(position))
                        routes.setdefault(shared, Route()).lines.append(line)
                if shared is not None:
                    line.append(end)
                    self._under[piece] = position[shared]
        for shared_by, route in routes.items():
            for name in shared_by:
                for key, share in followers[name].items():
                    route.wires[key] = route.wires.get(key, Fraction(0)) + share
        return list(routes.values())

    def _flat(self, line: np.ndarray) -> list[float]:
        """Write a line as x, y, x, y in km, to the detail that a screen shows."""
        digits = 1 if self.width > 1000 else 3
        detail = self.width * _LINE_DETAIL
        kept = significance(line, detail) >= detail
        height = line[:, 1]
        kept[[height.argmin(), height.argmax()]] = True
        return line[kept].round(digits).ravel().tolist()

    def capacity(
        self,
        wires: Mapping[WireID, Fraction],
        given: Mapping[WireID, Fraction] = MappingProxyType({}),
    ) -> Fraction:
        """Add up what the wires carry each way; of two directions, the larger.

        ``given`` has the capacity of links that is not the one in the model.
        """
        total = Fraction(0)
        for key, share in wires.items():
            if (amount := given.get(key)) is None:
                sides = self._base.wire_summary(key).directions
                amount = max(side.capacity.amount for side in sides)
            total += share * amount
        return total

    def routes_over(self, address: str) -> set[int]:
        """The routes that an element lies on, by their position."""
        if self._base.physical[address].ends is None:
            return set()
        pieces = (piece for piece, _, _ in self.geography.course(address))
        return {self._under[piece] for piece in pieces if piece in self._under}

    def physical_paths(self, address: str) -> list[list[float]]:
        """The line of an element, or the point where a place stands."""
        if self._base.physical[address].ends is None:
            places = [address]
        else:
            steps = self.geography.course(address)
            places = [steps[0][1], *(step[2] for step in steps)]
        line = self.geography.line(places)
        if not len(line):
            return []
        return [self._flat(part) for part in self.plane.lines(line)]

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
                "name": "Mercator",
                "latitude": latitude,
                "longitude": longitude,
                "unit": "km",
                "radius_km": EARTH_KM,
                "equator_y": self.plane.equator_y,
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
