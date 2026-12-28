"""NetLab's convention for role, tier and geographic location in model ``attrs``."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, cast

from ._geography import Point, map_group_point

if TYPE_CHECKING:
    from netlab_model import Table, ValueColumn

    from .topology import Topology, _WireTable

# Latitude, longitude and the place that declares them, or None for an own pair.
Location = tuple[Any, Any, str | None]
LATITUDE, LONGITUDE = "attrs.lat", "attrs.lon"
DATA_SOURCE = "attrs.data_source"
_ROLE = "must be a string"
_TIER = "must be an integer of at least 1"
_DATA_SOURCE = "must be a nonempty string"
_LATITUDE = "must be a number from -90 to 90"
_LONGITUDE = "must be a number from -180 to 180"


def _role(value: object) -> bool:
    return isinstance(value, str)


def _tier(value: object) -> bool:
    return type(value) is int and value >= 1


def _data_source(value: object) -> bool:
    return isinstance(value, str) and value.strip() != ""


def _degrees(limit: int) -> Callable[[object], bool]:
    def check(value: object) -> bool:
        # Comparisons also refuse NaN and infinities.
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and -limit <= value <= limit
        )

    return check


def _inherited(location: Location | None, place: str) -> Location | None:
    """Name the declaring place for an object that takes the place's location."""
    if location is None or location[2] is not None:
        return location
    return location[0], location[1], place


_FIELDS = {
    "attrs.role": (_role, _ROLE),
    "attrs.tier": (_tier, _TIER),
    LATITUDE: (_degrees(90), _LATITUDE),
    LONGITUDE: (_degrees(180), _LONGITUDE),
    DATA_SOURCE: (_data_source, _DATA_SOURCE),
}


def checked(field: str, value: object) -> bool:
    """Whether a value fits its field of the convention."""
    return _FIELDS[field][0](value)


class Attributes:
    """Role, tier, location and data source of the objects of a model, read once."""

    def __init__(self, base: Topology) -> None:
        model = cast("_WireTable", base.wires).model
        self.rejected: list[dict] = []
        nodes, physical = model.nodes, model.physical
        node_names, place_names = tuple(base.nodes), tuple(base.physical)
        self.role = cast(
            "dict[str, str]", self._valid(nodes, "node", node_names, "attrs.role")
        )
        self.tier = cast(
            "dict[str, int]", self._valid(nodes, "node", node_names, "attrs.tier")
        )
        node_pairs = self._pairs(nodes, "node", node_names)
        place_pairs = self._pairs(physical, "physical", place_names)
        named = self._valid(physical, "physical", place_names, DATA_SOURCE)
        self.data_sources = sorted(cast("set[str]", set(named.values())))

        # A place without its own pair takes its nearest enclosing declaration.
        # An invalid declaration ends the search with no location.
        self.places: dict[str, Location | None] = {}
        for address in place_names:
            path = []
            current: str | None = address
            while current is not None and current not in self.places:
                if current in place_pairs:
                    self.places[current] = place_pairs[current]
                    break
                path.append(current)
                current = base.physical[current].holder
            found = (
                None if current is None else _inherited(self.places[current], current)
            )
            self.places.update(dict.fromkeys(path, found))
        self.nodes: dict[str, Location | None] = {}
        for address, node in base.nodes.items():
            if address in node_pairs:
                self.nodes[address] = node_pairs[address]
            elif node.site is not None:
                self.nodes[address] = _inherited(self.places[node.site], node.site)
        self.located = sum(location is not None for location in self.places.values())
        self.totals = {"node": len(node_names), "physical": len(place_names)}

    def _column(
        self, table: Table, kind: str, names: tuple[str, ...], field: str
    ) -> dict[str, tuple[bool, object]]:
        """Check each distinct value once and report each invalid row at its source."""
        check, reason = _FIELDS[field]
        column = cast("ValueColumn", table.column(field))
        valid = [check(value) for value in column.pool]
        read = {}
        for address, code in zip(names, column.codes.tolist(), strict=True):
            if code >= 0:
                read[address] = valid[code], column.pool[code]
                if not valid[code]:
                    self._reject(kind, address, field, reason)
        return read

    def _reject(self, kind: str, address: str, field: str, reason: str) -> None:
        self.rejected.append(
            {"ref": {"kind": kind, "id": address}, "field": field, "reason": reason}
        )

    def _valid(
        self, table: Table, kind: str, names: tuple[str, ...], field: str
    ) -> dict[str, object]:
        read = self._column(table, kind, names, field)
        return {address: value for address, (ok, value) in read.items() if ok}

    def _pairs(
        self, table: Table, kind: str, names: tuple[str, ...]
    ) -> dict[str, Location | None]:
        """Read each declared pair; an incomplete or invalid one gives None."""
        latitudes = self._column(table, kind, names, "attrs.lat")
        longitudes = self._column(table, kind, names, "attrs.lon")
        pairs: dict[str, Location | None] = {}
        for address in names:
            latitude = latitudes.get(address)
            longitude = longitudes.get(address)
            if latitude is None and longitude is None:
                continue
            if latitude is None or longitude is None:
                given, missing = (
                    ("attrs.lat", "attrs.lon")
                    if longitude is None
                    else ("attrs.lon", "attrs.lat")
                )
                self._reject(kind, address, missing, f"is required with {given}")
            pairs[address] = (
                (latitude[1], longitude[1], None)
                if latitude is not None
                and longitude is not None
                and latitude[0]
                and longitude[0]
                else None
            )
        return pairs

    def coverage(self) -> dict:
        """Count objects with each attribute in the whole model, with refusals."""
        nodes, places = self.totals["node"], self.totals["physical"]
        return {
            "role": {"available": len(self.role), "total": nodes},
            "tier": {"available": len(self.tier), "total": nodes},
            "geo_location": {"available": self.located, "total": places},
            "rejected": [{**item, "ref": dict(item["ref"])} for item in self.rejected],
        }

    def map_points(self, base: Topology) -> dict[str, Point | None]:
        """Find the point that the map uses for each physical place.

        A place states its own point. Otherwise it uses the spherical center of
        its leaf nodes and empty subplaces if every pair is less than 1 km apart.
        Nodes use their own point, then the nearest declared place, then a
        logical holder. An unlocated member prevents the group having a point.
        """
        places = {
            name: item.holder
            for name, item in base.physical.items()
            if item.ends is None and not item.segments
        }
        own = {
            name: (value[0], value[1])
            for name in places
            if (value := self.places[name]) is not None and value[2] is None
        }
        node_points = {
            name: (value[0], value[1])
            for name, value in self.nodes.items()
            if value is not None and value[2] is None
        }

        def place_point(name: str | None) -> Point | None:
            while name is not None and name not in own:
                name = places.get(name)
            return own.get(name) if name is not None else None

        groups: defaultdict[str, list[Point | None]] = defaultdict(list)
        used: set[str] = set()

        def add(name: str | None, point: Point | None) -> None:
            while name is not None and name in places:
                if name not in own:
                    groups[name].append(point)
                name = places[name]

        for node in base.nodes.values():
            if not node.is_leaf or node.site is None:
                continue
            name = node.site
            while name is not None and name in places and name not in used:
                used.add(name)
                name = places[name]
            point = node_points.get(node.address) or place_point(node.site)
            holder = node.holder
            while point is None and holder is not None:
                point = node_points.get(holder)
                holder = base.nodes[holder].holder
            add(node.site, point)
        holding = set(places.values())
        for name in places:
            if name not in used and name not in holding:
                add(name, place_point(name))
        return {
            name: own[name] if name in own else map_group_point(groups.get(name, []))
            for name in places
        }


def geo_location(
    locations: Mapping[str, Location | None], address: str, *, node: bool = False
) -> Any:
    location = locations.get(address)
    if location is None:
        return None
    latitude, longitude, source = location
    result = {"latitude": latitude, "longitude": longitude, "inherited_from": source}
    if node:
        result["source"] = "own" if source is None else "place"
    return result
