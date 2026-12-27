"""Provenance and geographic extent of the public drawing view."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from itertools import islice
from typing import TYPE_CHECKING, cast

import numpy as np
from netlab_model import Index, State

from ._geography import MAP_GROUP_CHORD
from ._link_label import link_label
from ._view_attributes import Attributes, geo_location
from ._view_graph import Frame, Graph
from .topology import _WireTable
from .views import _coordinate

if TYPE_CHECKING:
    from netlab_model import Place, Table

    from .results import Quantity
    from .topology import Topology

_LIMITS = {"node": 3000, "wire": 9000, "physical": 9000, "demand": 9000, "domain": 3000}


def _wire_delays(wires: _WireTable) -> bool:
    links = wires.model.links
    return bool(
        (links.column("delay").state == State.STATED).any()
        or links.relation("runs_over").offsets[-1]
    )


def record_drawing(topology: Topology, attributes: Attributes) -> dict:
    """The read-only map's points, endpoints and colors, with names interned once."""
    from .views import json_value

    wires = cast("_WireTable", topology.wires)
    model = wires.model
    indices: dict[str, int] = {}

    def name(address: str) -> int:
        return indices.setdefault(address, len(indices))

    def own_point(locations: Mapping, address: str) -> tuple | None:
        location = locations.get(address)
        return location[:2] if location is not None and location[2] is None else None

    def both(left: Quantity | None, right: Quantity | None):
        if left is None or right is None:
            return None
        first = json_value(left)["approx"]
        return (
            first
            if left.amount == right.amount
            else [first, json_value(right)["approx"]]
        )

    wire_rows = []
    delays = _wire_delays(wires)
    for key in wires:
        left, right = wires.summary(key).directions
        delay = None
        if delays:
            forward, backward = wires[key].directions
            delay = both(forward.delay, backward.delay)
        label, a, b = key
        wire_rows.append(
            (name(label), name(a), name(b), both(left.capacity, right.capacity), delay)
        )

    node_rows = []
    table = model.nodes
    effective = table.get_effective("asn")
    asn = effective.value if effective else table.get_column("asn")
    for row, item in enumerate(topology.nodes.values()):
        node_rows.append(
            (
                name(item.address),
                None if item.site is None else name(item.site),
                own_point(attributes.nodes, item.address),
                asn.value_at(row)
                if asn is not None and asn.state[row] == State.STATED
                else None,
                item.is_leaf,
            )
        )

    points = attributes.map_points(topology)
    titles = place_titles(topology)
    places = []
    cables = []
    for item in topology.physical.values():
        address = name(item.address)
        if item.ends is not None or item.segments:
            cables.append(
                (
                    address,
                    tuple(map(name, item.ends or ())),
                    tuple(map(name, item.segments)),
                )
            )
        else:
            places.append(
                (
                    address,
                    own_point(attributes.places, item.address),
                    points.get(item.address),
                    titles.get(item.address),
                )
            )
    return {
        "names": list(indices),
        "nodes": node_rows,
        "wires": wire_rows,
        "places": places,
        "cables": cables,
        "map_group_chord": MAP_GROUP_CHORD,
        "units": {
            "rate": model.units.effective_rate,
            "time": model.units.effective_time,
            "length": model.units.effective_length,
        },
    }


def place_titles(topology: Topology) -> dict[str, str]:
    """The names that places have in ``attrs.name``, by their addresses."""
    physical = cast("_WireTable", topology.wires).model.physical
    titles = {}
    for row, address in enumerate(topology.physical):
        title = physical.effective_at("attrs.name", row)
        if title and isinstance(title[0], str):
            titles[address] = title[0]
    return titles


def searched(address: str, titles: Mapping[str, str]) -> str:
    """The text in which a search looks for a node: its address and its name.

    The name begins with that of the nearest place in the address, as on a screen,
    where two hyphens are a dash.
    """
    steps = address.split("/")
    for count in range(len(steps), 0, -1):
        if title := titles.get("/".join(steps[:count])):
            rest = "/".join(steps[count:])
            name = f"{title}: {rest}" if rest else title
            return f"{address} {name} {name.replace('--', '–')}".casefold()
    return address.casefold()


def record_links(
    topology: Topology, titles: Mapping[str, str], query: str, offset: int
) -> dict:
    from .views import json_value

    wires = cast("_WireTable", topology.wires)
    limit = 100
    words = query.casefold().split()
    rows = []
    matched = 0
    for key in wires:
        show = offset <= matched < offset + limit
        label = link_label(key[0], key[1:]) if words or show else key[0]
        if words:
            ends = (searched(end, titles) for end in key[1:])
            text = " ".join((key[0].casefold(), label.casefold(), *ends))
            if not all(word in text for word in words):
                continue
        if show:
            directions = wires.summary(key).directions
            rows.append(
                (
                    *key,
                    *(json_value(one.capacity)["approx"] for one in directions),
                    label,
                )
            )
        matched += 1
    return {
        "rows": rows,
        "total": len(wires),
        "unit": wires.model.units.effective_rate,
        "matched": matched,
        "previous": max(0, offset - limit) if offset else None,
        "next": offset + limit if offset + limit < matched else None,
    }


def _scope(
    topology: Topology, attributes: Attributes, within: Sequence[float] | None
) -> Frame | None:
    collections = {
        "node": topology.nodes,
        "wire": topology.wires,
        "physical": topology.physical,
        "demand": topology.demands,
    }
    if within is None:
        if all(len(table) <= _LIMITS[kind] for kind, table in collections.items()):
            return None
    else:
        west, south, east, north = within
        if not (
            -180 <= west <= 180 and -180 <= east <= 180 and -90 <= south <= north <= 90
        ):
            raise ValueError("Invalid geographic bounds")

        def includes(location):
            if location is None:
                return False
            lat, lon, _ = location
            longitude = (
                west <= lon <= east if west <= east else lon >= west or lon <= east
            )
            return south <= lat <= north and longitude

        nodes = {
            key: None for key in topology.nodes if includes(attributes.nodes.get(key))
        }
        physical = {
            key: None
            for key in topology.physical
            if includes(attributes.places.get(key))
        }
        collections = {
            "node": nodes,
            "wire": {
                key: None
                for key in topology.wires
                if key[1] in nodes or key[2] in nodes
            },
            "physical": physical,
            "demand": {
                key: None
                for key, demand in topology.demands.items()
                if any(
                    node in nodes for node in (*demand.sources, *demand.destinations)
                )
            },
        }
    return Frame(
        None,
        {
            kind: dict.fromkeys(islice(table, _LIMITS[kind]))
            for kind, table in collections.items()
        },
    )


def _source_place(place: Place) -> dict:
    path = [
        key
        if type(key) is str
        else {"position": key.position}
        if isinstance(key, Index)
        else _coordinate(key)
        for key in place.key_path
    ]
    return {
        "source": place.source,
        "line": place.line,
        "column": place.column,
        "key_path": path,
    }


def _field_sources(
    sites: dict,
    readings: Mapping[int, tuple[int, ...]],
    values: dict,
    value_users: dict,
):
    if not readings:
        return {}
    counts = Counter(mark for marks in readings.values() for mark in marks)
    shared = {}
    if any(len(marks) > 1 for marks in readings.values()):
        for row, marks in readings.items():
            for mark in marks:
                shared.setdefault(mark, set()).add(row)
    by_marks = {}
    result = {}
    for row, marks in readings.items():
        if marks not in by_marks:
            others = (
                counts[marks[0]] - 1
                if len(marks) == 1
                else len({user for mark in marks for user in shared[mark]}) - 1
                if marks
                else 0
            )
            by_marks[marks] = {
                "places": [sites[mark] for mark in marks],
                "other_objects": others,
            }
        source = by_marks[marks]
        if values and (
            definitions := tuple(
                dict.fromkeys(place for mark in marks for place in values.get(mark, ()))
            )
        ):
            change = set().union(*(value_users[place] for place in definitions))
            source = {
                **source,
                "values_from": {
                    "places": [_source_place(place) for place in definitions],
                    "other_objects": len(change) - 1,
                },
            }
        result[row] = source
    return result


def _provenance(fields: dict, row: int) -> dict:
    return {
        name: sources[row] if row in sources else {"places": [], "other_objects": 0}
        for name, sources in fields.items()
    }


def _marks(table: Table, name: str) -> dict[int, tuple[int, ...]]:
    effective = table.get_effective(name)
    if effective is not None:
        places = effective.places
        return {
            row: places.pool[code]
            for row, code in enumerate(places.places.tolist())
            if code >= 0
        }
    if name.startswith("attrs.") and table.get_column("attrs") is not None:
        column = table.column(name)
    else:
        column = table.get_column(name)
    if column is None:
        return {}
    return {row: (code,) for row, code in enumerate(column.place.tolist()) if code >= 0}


def drawing(
    topology: Topology, within: Sequence[float] | None, focus: dict | None
) -> dict:
    from .views import _topology_view

    wires = cast("_WireTable", topology.wires)
    graph = (
        Graph(topology)
        if focus is not None
        or within is not None
        or any(
            len(table) > _LIMITS[kind]
            for kind, table in (
                ("node", topology.nodes),
                ("wire", wires),
                ("physical", topology.physical),
                ("demand", topology.demands),
            )
        )
        else None
    )
    attributes = graph.attributes if graph else Attributes(topology)
    frame = (
        graph.frame(graph.focus(focus), full=False, state=graph.state(topology))
        if focus is not None and graph
        else _scope(topology, attributes, within)
    )
    view = _topology_view(
        topology,
        graph=graph,
        frame=frame,
        all_delays=True,
        without_delays=not _wire_delays(wires),
    )
    return describe_drawing(view, topology, attributes)


def describe_drawing(view: dict, topology: Topology, attributes: Attributes) -> dict:
    """Attach the same model readings to a drawing or to a preview frame."""
    wires = cast("_WireTable", topology.wires)
    model = wires.model
    view["map_group_chord"] = MAP_GROUP_CHORD
    view["omitted"] = {
        kind: len(table) - len(view[kind])
        for kind, table in (
            ("nodes", topology.nodes),
            ("wires", wires),
            ("physical", topology.physical),
            ("demands", topology.demands),
        )
    }
    view["units"] = {
        kind: {
            "effective": getattr(model.units, "effective_" + kind),
            "stated": getattr(getattr(model.units, kind), "value", None),
        }
        for kind in ("rate", "time", "length")
    }
    nodes, links = model.nodes, model.links
    node_rows = {name: row for row, name in enumerate(nodes.addresses)}
    shown_nodes = {node_rows[item["address"]] for item in view["nodes"]}
    domains = model.domains
    members = domains.relation("contains_nodes")
    view["domains"] = []
    for row, name in enumerate(islice(domains.addresses, _LIMITS["domain"])):
        selected = members.targets_at(row)
        visible = nodes.address(
            [member for member in map(int, selected) if member in shown_nodes]
        )
        view["domains"].append(
            {"address": name, "nodes": visible, "omitted": len(selected) - len(visible)}
        )
    view["omitted"]["domains"] = len(domains) - len(view["domains"])
    wire_rows = dict(zip(wires, map(int, wires._network.link_rows), strict=True))
    delay_columns = wires._delay
    delay_marks = (
        {}
        if delay_columns is None
        else {
            link_row: (code,)
            for link_row, code in zip(
                wire_rows.values(), delay_columns.from_a.place.tolist(), strict=True
            )
            if code >= 0
        }
    )

    physical = model.physical
    readings = {
        "node": {
            name: _marks(nodes, name)
            for name in (
                "address",
                "location",
                "asn",
                "attrs.role",
                "attrs.lat",
                "attrs.lon",
            )
        },
        "wire": {
            name: _marks(links, name)
            for name in ("address", "capacity", "via", "metric")
        },
        "physical": {
            name: _marks(physical, name)
            for name in ("address", "length", "delay", "attrs.lat", "attrs.lon")
        },
    }
    readings["wire"]["delay"] = delay_marks
    marks = tuple(
        dict.fromkeys(
            mark
            for fields in readings.values()
            for field in fields.values()
            for row in field.values()
            for mark in row
        )
    )
    places = dict(
        zip(marks, model.places_at(np.asarray(marks, dtype=np.int64)), strict=True)
    )
    sites = {mark: _source_place(place) for mark, place in places.items()}
    uses = defaultdict(set)
    for use, definition in model.named_value_places():
        uses[use].add(definition)
        if use.line:
            uses[use.source, use.line, use.column].add(definition)
    values = {}
    value_users = defaultdict(set)
    if uses:
        for mark, place in places.items():
            definitions = uses.get(place)
            if definitions is None and place.line:
                definitions = uses.get((place.source, place.line, place.column))
            if definitions:
                values[mark] = sorted(
                    definitions,
                    key=lambda p: (p.source, p.line, p.column, repr(p.key_path)),
                )
        for kind, fields in readings.items():
            for field in fields.values():
                for row, row_marks in field.items():
                    for mark in row_marks:
                        for definition in values.get(mark, ()):
                            value_users[definition].add((kind, row))
    facts = {
        kind: {
            name: _field_sources(sites, rows, values, value_users)
            for name, rows in fields.items()
        }
        for kind, fields in readings.items()
    }
    node_families = tuple(family.pattern for family in nodes.families)
    node_family_ids = nodes.coordinates.family.tolist()
    link_families = tuple(family.pattern for family in links.families)
    link_family_ids = links.coordinates.family.tolist()
    effective_asn = nodes.get_effective("asn")
    asn = effective_asn.value if effective_asn else nodes.get_column("asn")
    physical_rows = {name: row for row, name in enumerate(physical.addresses)}
    map_points = attributes.map_points(topology)
    for item in view["physical"]:
        address = item["address"]
        item["geo_location"] = geo_location(attributes.places, address)
        item["map_point"] = map_points.get(address)
        item["fields"] = _provenance(facts["physical"], physical_rows[address])
    for item in view["nodes"]:
        name = item["address"]
        row = node_rows[name]
        item.update(
            label=name,
            asn=asn.value_at(row)
            if asn is not None and asn.state[row] == State.STATED
            else None,
            role=attributes.role.get(name),
            family=node_families[node_family_ids[row]],
            geo_location=geo_location(attributes.nodes, name, node=True),
            fields=_provenance(facts["node"], row),
        )

    capacities = links.column("capacity").state.tolist()
    delay_states = links.column("delay").state.tolist()
    for item in view["wires"]:
        key = tuple(item["identity"])
        row = wire_rows[key]
        item.update(
            label=key[0],
            family=link_families[link_family_ids[row]],
            fields=_provenance(facts["wire"], row),
        )
        for side in item["directions"]:
            side["capacity_status"] = (
                "stated" if capacities[row] == State.STATED else "default"
            )
            if side.get("delay_status") != "deferred":
                side["delay_status"] = (
                    "unknown"
                    if side["delay"] is None
                    else ("stated" if delay_states[row] == State.STATED else "default")
                )
    return view
