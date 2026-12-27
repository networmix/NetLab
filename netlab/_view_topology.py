"""Provenance and geographic extent of the public drawing view."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import islice
from typing import TYPE_CHECKING, cast

from ._view_attributes import Attributes, geo_location
from ._view_graph import Frame, Graph
from .topology import _WireTable

if TYPE_CHECKING:
    from netlab_model import Model, Table

    from .topology import Topology

_LIMITS = {"node": 3000, "wire": 9000, "physical": 9000, "demand": 9000}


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


def _places(
    model: Model,
    sites: dict,
    readings: Mapping[int, tuple[int, ...]],
    row: int,
    counts: Mapping[int, set[int]],
):
    from netlab_model import Index

    from .views import _place_view

    marks = readings.get(row, ())
    for mark in marks:
        if mark not in sites:
            place = model.place(mark)
            sites[mark] = _place_view(
                {
                    "source": place.source,
                    "line": place.line,
                    "column": place.column,
                    "key_path": [
                        {"position": key.position} if isinstance(key, Index) else key
                        for key in place.key_path
                    ],
                }
            )
    if len(marks) == 1:
        others = len(counts[marks[0]]) - 1
    else:
        owners = {owner for mark in marks for owner in counts[mark]}
        owners.discard(row)
        others = len(owners)
    return {"places": [sites[mark] for mark in marks], "other_objects": others}


def _marks(table: Table, name: str) -> dict[int, tuple[int, ...]]:
    effective = table.get_effective(name)
    if effective is not None:
        places = effective.places
        return {
            row: places.pool[code]
            for row, code in enumerate(places.places.tolist())
            if code >= 0
        }
    column = table.get_column(name)
    if column is None:
        return {}
    return {row: (code,) for row, code in enumerate(column.place.tolist()) if code >= 0}


def drawing(
    topology: Topology, within: Sequence[float] | None, focus: dict | None
) -> dict:
    from netlab_model import State

    from .views import _topology_view

    wires = cast("_WireTable", topology.wires)
    model = wires.model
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
    delays = model.links.column("delay")
    no_delays = (
        not bool((delays.state == State.STATED).any())
        and not model.links.relation("runs_over").offsets[-1]
    )
    view = _topology_view(
        topology,
        graph=graph,
        frame=frame,
        all_delays=True,
        without_delays=no_delays,
    )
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

    def sources(table: Table, names: tuple[str, ...], extra: dict | None = None):
        readings = {name: _marks(table, name) for name in names}
        if extra:
            readings.update(extra)
        counts = {}
        for name, sources in readings.items():
            users: dict[int, set[int]] = {}
            for row, marks in sources.items():
                for mark in marks:
                    users.setdefault(mark, set()).add(row)
            counts[name] = users
        return readings, counts

    node_facts, node_users = sources(
        nodes, ("address", "location", "asn", "attrs.role", "attrs.lat", "attrs.lon")
    )
    link_facts, link_users = sources(
        links, ("address", "capacity", "via", "metric"), {"delay": delay_marks}
    )
    sites: dict = {}
    for item in view["physical"]:
        item["geo_location"] = geo_location(attributes.places, item["address"])
    for item in view["nodes"]:
        name = item["address"]
        row = node_rows[name]
        location = geo_location(attributes.nodes, name)
        if location is not None:
            location["source"] = (
                "place" if location["inherited_from"] is not None else "own"
            )
        item.update(
            label=name,
            asn=nodes.value("asn", row),
            role=attributes.role.get(name),
            family=nodes.families[int(nodes.coordinates.family[row])].pattern,
            geo_location=location,
            fields={
                field: _places(model, sites, reading, row, node_users[field])
                for field, reading in node_facts.items()
            },
        )

    capacities = links.column("capacity")
    for item in view["wires"]:
        key = tuple(item["identity"])
        row = wire_rows[key]
        item.update(
            label=key[0],
            family=links.families[int(links.coordinates.family[row])].pattern,
            fields={
                field: _places(model, sites, reading, row, link_users[field])
                for field, reading in link_facts.items()
            },
        )
        for side in item["directions"]:
            side["capacity_status"] = (
                "stated" if capacities.state[row] == State.STATED else "default"
            )
            side["delay_status"] = (
                "unknown"
                if side["delay"] is None
                else ("stated" if delays.state[row] == State.STATED else "default")
            )
    return view
