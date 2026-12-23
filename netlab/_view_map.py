"""Where a network stands: its places, its routes and the outline under them."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from functools import cached_property
from typing import TYPE_CHECKING, Any, cast

from ._geography import Point, distance_km, estimate, vector
from ._map import Plane, bend, outline, simplified
from ._view_graph import ref_json

if TYPE_CHECKING:
    import numpy as np

    from ._view_graph import Graph
    from .topology import Physical, WireID, _WireTable

MAX_ROUTES = 4000
_MAX_CONFLICTS = 32
# The finest detail of a line and of the outline, as a share of the frame.
_LINE_DETAIL, _LAND_DETAIL = 1 / 4000, 1 / 1500
# A frame below this width shows no outline: its detail is some kilometers.
_OUTLINE_KM = 150
_FRAME_KM = 10
# A round Earth and rounded numbers make up about 1%; a wrong unit is far more.
_TOLERANCE = 1.02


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


def _length_km(value: float, unit: str) -> float:
    return value / 1000 if unit == "m" else value


class Geography:
    """The places of one model, stated, inherited or estimated from lengths."""

    def __init__(self, graph: Graph) -> None:
        self._base, self._attributes = graph.base, graph.attributes
        self._physical = graph.base.physical
        self._estimates = estimate({}, ())
        self.assumed = 0
        self.conflicts: list[dict] = []
        self._ends: set[str] = set()
        self._chains: dict[str, list[str]] = {}
        if self._attributes.located:
            self._read_elements()

    # Lengths

    def carrier(self, address: str) -> str:
        """The element whose course an element follows: the outermost that holds it."""
        holder = self._physical[address].holder
        while holder is not None and self._physical[holder].ends is not None:
            address, holder = holder, self._physical[holder].holder
        return address

    def _pieces(self, address: str) -> list[str]:
        """Unfold a chain into the elements that it consists of."""
        if address in self._chains:
            return self._chains[address]
        pieces, pending = [], [address]
        while pending:
            current = pending.pop()
            segments = self._physical[current].segments
            if segments:
                pending.extend(reversed(segments))
            else:
                pieces.append(current)
        self._chains[address] = pieces
        return pieces

    def _measured(self, missing: Iterable[str]) -> dict[str, float]:
        """Read lengths from stated delays where the medium has a coefficient."""
        from netlab_model import State

        table = cast("_WireTable", self._base.wires).model.physical
        delays, rates = table.column("delay"), table.column("delay_per_length")
        found = {}
        for address in missing:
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

    def _read_elements(self) -> None:
        physical, places = self._physical, self._attributes.places
        chains: list[tuple[str, Physical]] = []
        lengths: dict[str, float | None] = {}
        unit = "km"
        for address, item in physical.items():
            if item.ends is None or (
                item.holder is not None and self.carrier(address) != address
            ):
                continue
            if item.length is not None:
                unit = str(item.length.unit)
            if item.segments:
                chains.append((address, item))
            else:
                length = item.length
                lengths[address] = None if length is None else float(length.amount)
        lengths.update(
            self._measured(a for a, value in lengths.items() if value is None)
        )

        for address, item in chains:
            pieces = self._pieces(address)
            open_ = [piece for piece in pieces if lengths[piece] is None]
            if not open_:
                continue
            measured = [
                length for piece in pieces if (length := lengths[piece]) is not None
            ]
            ends = [places[end] for end in cast("tuple[str, str]", item.ends)]
            total = 0.0
            if item.length is not None:
                total = float(item.length.amount)
            elif ends[0] is not None and ends[1] is not None:
                straight = distance_km(ends[0][:2], ends[1][:2])
                total = straight * (1000 if unit == "m" else 1)
            rest = (total - sum(measured)) / len(open_)
            if rest <= 0:
                rest = sum(measured) / len(measured) if measured else 1.0
            lengths.update(dict.fromkeys(open_, rest))
            self.assumed += len(open_)
        known = [length for length in lengths.values() if length is not None]
        usual = sum(known) / len(known) if known else 1.0
        edges = []
        for address, length in lengths.items():
            self.assumed += length is None
            a, b = cast("tuple[str, str]", physical[address].ends)
            self._ends.update((a, b))
            if places[a] is None or places[b] is None:
                edges.append((a, b, usual if length is None else length))
        located = {
            end: (location[0], location[1])
            for a, b, _ in edges
            for end in (a, b)
            if (location := places[end]) is not None
        }
        self._estimates = estimate(located, edges)
        self._find_conflicts(
            [(address, physical[address]) for address in lengths] + chains
        )

    def _find_conflicts(self, elements: Iterable[tuple[str, Physical]]) -> None:
        """List elements shorter than the distance between their known ends."""
        places = self._attributes.places
        for address, item in elements:
            a, b = (places[end] for end in cast("tuple[str, str]", item.ends))
            if a is None or b is None or a[:2] == b[:2] or item.length is None:
                continue
            length = _length_km(float(item.length.amount), str(item.length.unit))
            straight = distance_km(a[:2], b[:2])
            if straight > length * _TOLERANCE:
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

    def _estimated(self, address: str) -> str | None:
        """The nearest place around an address, or itself, that has an estimate."""
        at: str | None = address
        while at is not None and self._estimates.number(at) is None:
            at = self._physical[at].holder
        return at

    def place(self, address: str) -> Position | None:
        """Find a physical place, through the places that it stands in."""
        location = self._attributes.places[address]
        if location is not None:
            latitude, longitude, source = location
            kind = "stated" if source is None else "inherited"
            return Position((latitude, longitude), kind, source)
        at = self._estimated(address)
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

    def counts(self, sites: Iterable[str]) -> dict[str, int]:
        """Count the ends of elements and the sites by what their place rests on."""
        counts = {"stated": 0, "inherited": 0, "estimated": 0, "unplaced": 0}
        places = self._attributes.places
        for address in self._ends.union(sites):
            location = places[address]
            if location is not None:
                source = "stated" if location[2] is None else "inherited"
            else:
                at = self._estimated(address)
                fixed = at is not None and self._estimates.fixed(at)
                source = "estimated" if fixed else "unplaced"
            counts[source] += 1
        return counts

    # Routes

    def course(self, address: str) -> list[tuple[str, str, str]]:
        """Follow a carrier: each element with the places it leads from and to."""
        address = self.carrier(address)
        at = cast("tuple[str, str]", self._physical[address].ends)[0]
        steps = []
        for piece in self._pieces(address):
            a, b = cast("tuple[str, str]", self._physical[piece].ends)
            start, end = (a, b) if a == at else (b, a)
            steps.append((piece, start, end))
            at = end
        return steps

    def line(self, places: Iterable[str | Point]) -> np.ndarray:
        """Turn places into unit vectors; those without a place are passed over."""
        import numpy as np

        known, estimates = self._attributes.places, self._estimates
        rows = []
        for item in places:
            location = known[item] if isinstance(item, str) else item
            if location is not None:
                rows.append(vector((location[0], location[1])))
            elif (number := estimates.number(cast(str, item))) is not None:
                rows.append(estimates.vectors[number])
        return np.array(rows).reshape(-1, 3)


class NetworkMap:
    """The routes of all wires between cities, on one plane."""

    def __init__(
        self,
        geography: Geography,
        wires: Mapping[WireID, tuple[Point, Point]],
        cities: np.ndarray,
        sites: Iterable[str],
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
                "their ends; check the unit of length"
            )
        return text
