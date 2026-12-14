"""Read the effective physical and logical topology of a network model."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, cast

from .results import Case, Quantity

if TYPE_CHECKING:
    from netlab_model import (
        Column,
        Model,
        NumericColumn,
        ReferenceColumn,
        RequestNetwork,
        State,
    )

WireID = tuple[str, str, str]
DirectionID = tuple[str, str, str]
LoadKey = tuple[str, str, str | None]


@dataclass(frozen=True, slots=True)
class Physical:
    """A site or carrier, with its immediate containment and route relations."""

    address: str
    ends: tuple[str, str] | None
    holder: str | None
    children: tuple[str, ...]
    segments: tuple[str, ...]
    segment_of: tuple[str, ...]
    nodes: tuple[str, ...]
    length: Quantity | None


@dataclass(frozen=True, slots=True)
class Node:
    """A logical node and the records that refer to it."""

    address: str
    site: str | None
    holder: str | None
    is_leaf: bool
    wires: tuple[WireID, ...]
    demands: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Carrier:
    """A wire's resolved carrier, with a circuit count when the model gives one."""

    address: str
    circuits: int | None


@dataclass(frozen=True, slots=True)
class Direction:
    """Resolved values for one sender, keyed by (link, sender, receiver)."""

    identity: DirectionID
    load_key: LoadKey
    metric: Fraction
    capacity: Quantity
    delay: Quantity | None


@dataclass(frozen=True, slots=True)
class Wire:
    """A forwarding wire, keyed by (link, end_a, end_b) in model order."""

    identity: WireID
    carriers: tuple[Carrier, ...]
    directions: tuple[Direction, Direction]


@dataclass(frozen=True, slots=True)
class Demand:
    """The resolved source and destination nodes of a model demand."""

    address: str
    holder: str | None
    sources: tuple[str, ...]
    destinations: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Targets:
    """The node, wire and direction targets of one case effect."""

    nodes: tuple[str, ...] = ()
    wires: tuple[WireID, ...] = ()
    directions: tuple[DirectionID, ...] = ()


@dataclass(frozen=True, slots=True)
class CircuitLoss:
    """The reported count of failed circuits on a wire's carrier."""

    wire: WireID
    carrier: str
    down: int


@dataclass(frozen=True, slots=True)
class CaseEffects:
    """Combined consequences of the selected static case."""

    down: Targets = Targets()
    drop: Targets = Targets()
    hard_drain: Targets = Targets()
    soft_drain: Targets = Targets()
    circuit_losses: tuple[CircuitLoss, ...] = ()


@dataclass(frozen=True, slots=True)
class Topology:
    """Read-only topology tables in model order, with an optional static case."""

    physical: Mapping[str, Physical]
    nodes: Mapping[str, Node]
    wires: Mapping[WireID, Wire]
    demands: Mapping[str, Demand]
    case: Case | None
    effects: CaseEffects | None
    _wire_order: tuple[WireID, ...] = field(repr=False, compare=False)
    _carrier_rows: Mapping[str, tuple[int, ...]] = field(repr=False, compare=False)

    def wires_over(self, address: str) -> tuple[WireID, ...]:
        """Find wires routed over an element, its contents or routes using them.

        The result is in model order, with each wire appearing once.
        An unknown physical address raises KeyError.
        """
        pending = [address]
        seen = {address}
        wires: set[int] = set()
        while pending:
            current = pending.pop()
            physical = self.physical[current]
            for related in (*physical.children, *physical.segment_of):
                if related not in seen:
                    seen.add(related)
                    pending.append(related)
            wires.update(self._carrier_rows.get(current, ()))
        return tuple(self._wire_order[row] for row in sorted(wires))


def _reference(column: Column, row: int, stated: State) -> str | None:
    if column.state[row] == stated:
        return cast("ReferenceColumn", column).value_at(row)
    return None


def _length(
    column: NumericColumn, row: int, unit: str, stated: State
) -> Quantity | None:
    if column.state[row] != stated:
        return None
    value = column.value_at(row)
    return Quantity(Fraction(str(value) if isinstance(value, float) else value), unit)


def _physical(
    model: Model, nodes_by_site: Mapping[str, list[str]]
) -> dict[str, Physical]:
    from netlab_model import State, Stated

    stated = State.STATED
    table = model.physical
    addresses = table.addresses
    ends = table.get_effective("ends")
    length = cast("NumericColumn", table.effective("length").value)
    stated_unit = model.units.length
    unit = str(stated_unit.value) if isinstance(stated_unit, Stated) else "km"
    holder_column = table.column("holder")
    segment_relation = table.relation("segments")
    holders = [_reference(holder_column, row, stated) for row in range(len(table))]
    segments = [
        tuple(table.address(segment_relation.targets_at(row)))
        for row in range(len(table))
    ]

    children: dict[str, list[str]] = defaultdict(list)
    segment_of: dict[str, list[str]] = defaultdict(list)
    for address, holder, route in zip(addresses, holders, segments, strict=True):
        if holder is not None:
            children[holder].append(address)
        for segment in dict.fromkeys(route):
            segment_of[segment].append(address)

    return {
        address: Physical(
            address,
            cast(tuple[str, str], ends.value.value_at(row))
            if ends is not None and ends.value.state[row] == stated
            else None,
            holders[row],
            tuple(children.get(address, ())),
            segments[row],
            tuple(segment_of.get(address, ())),
            tuple(nodes_by_site.get(address, ())),
            _length(length, row, unit, stated),
        )
        for row, address in enumerate(addresses)
    }


def _wires(model: Model, network: RequestNetwork) -> dict[WireID, Wire]:
    from netlab_model import State

    links = model.links
    nodes = model.nodes.addresses
    names = links.addresses
    multiplicity = Counter(names)
    carriers = links.relation("runs_over")
    delay = network.delay
    forward = (network.metric.from_a, network.capacity.from_a, delay.from_a)
    reverse = (network.metric.from_b, network.capacity.from_b, delay.from_b)
    wires: dict[WireID, Wire] = {}
    for position, row in enumerate(map(int, network.link_rows)):
        link = names[row]
        a, b = nodes[int(network.a[position])], nodes[int(network.b[position])]
        key = (link, a, b)
        circuits = {
            carrier.named: carrier.count for carrier in links.circuit_carriers(row)
        }
        mapped = tuple(
            Carrier(model.physical.addresses[part], circuits.get(part))
            for part in map(int, carriers.targets_at(row))
        )
        directions: list[Direction] = []
        for source, target, (metric, capacity, propagation) in (
            (a, b, forward),
            (b, a, reverse),
        ):
            directions.append(
                Direction(
                    (link, source, target),
                    (link, source, target if multiplicity[link] > 1 else None),
                    Fraction(metric.value_at(position)),
                    Quantity(Fraction(capacity.value_at(position)), network.units.rate),
                    Quantity(
                        Fraction(propagation.value_at(position)), network.units.time
                    )
                    if propagation.state[position] == State.STATED
                    else None,
                )
            )
        from_a, from_b = directions
        wires[key] = Wire(key, mapped, (from_a, from_b))
    return wires


def _case_effects(case: Case, wires: Mapping[WireID, Wire]) -> CaseEffects:
    short_wires = {
        key[0]: key
        for key, wire in wires.items()
        if wire.directions[0].load_key[2] is None
    }
    directions = {
        direction.load_key: direction.identity
        for wire in wires.values()
        for direction in wire.directions
    }

    def wire_key(reference: Mapping[str, Any]) -> WireID:
        link = reference["link"]
        if "ends" in reference:
            a, b = reference["ends"]
            return wires[(link, a, b)].identity
        return short_wires[link]

    def targets(record: Mapping[str, Any]) -> Targets:
        return Targets(
            nodes=tuple(record["nodes"]),
            wires=tuple(wire_key(link) for link in record["links"]),
            directions=tuple(
                directions[(edge["link"], edge["from"], edge.get("to"))]
                for edge in record["edges"]
            ),
        )

    drained = case.drained
    return CaseEffects(
        down=targets(case.down),
        drop=targets(case.drop),
        hard_drain=targets(drained["hard"]),
        soft_drain=targets(drained["soft"]),
        circuit_losses=tuple(
            CircuitLoss(wire_key(row["link"]), row["carrier"], row["down"])
            for row in case.circuits
        ),
    )


def topology(model: Model, *, case: Case | None = None) -> Topology:
    """Project the effective model's sites, nodes, forwarding wires and demands.

    Quantities use the model's length, rate and time units. Physical incidence
    and propagation delay describe the model itself. A selected case must
    come from this same model object. Its combined consequences are available
    as effects, and its original measurements remain available on the case.
    """
    from netlab_model import Model, State, resolved_network

    if not isinstance(model, Model):
        raise TypeError("topology: model must be a netlab_model.Model")
    if case is not None:
        if not isinstance(case, Case):
            raise TypeError("topology: case must be a netlab.Case or None")
        if case.model is not model:
            raise ValueError("topology: case belongs to a different model")

    network = resolved_network(model)
    stated = State.STATED
    wires = _wires(model, network)
    wires_by_node: dict[str, list[WireID]] = defaultdict(list)
    carrier_rows: dict[str, list[int]] = defaultdict(list)
    for row, (key, wire) in enumerate(wires.items()):
        for node in dict.fromkeys(key[1:]):
            wires_by_node[node].append(key)
        for carrier in wire.carriers:
            carrier_rows[carrier.address].append(row)

    node_table = model.nodes
    demand_table = model.demands
    source = demand_table.relation("source")
    destination = demand_table.relation("destination")
    demand_holder = demand_table.column("holder")
    demands: dict[str, Demand] = {}
    demands_by_node: dict[str, list[str]] = defaultdict(list)
    for row, address in enumerate(demand_table.addresses):
        sources = tuple(node_table.address(source.targets_at(row)))
        destinations = tuple(node_table.address(destination.targets_at(row)))
        demands[address] = Demand(
            address, _reference(demand_holder, row, stated), sources, destinations
        )
        for node in dict.fromkeys((*sources, *destinations)):
            demands_by_node[node].append(address)

    location = node_table.effective("location").value
    node_holder = node_table.column("holder")
    leaves = node_table.column("is_leaf")
    nodes: dict[str, Node] = {}
    nodes_by_site: dict[str, list[str]] = defaultdict(list)
    for row, address in enumerate(node_table.addresses):
        site = _reference(location, row, stated)
        if site is not None:
            nodes_by_site[site].append(address)
        nodes[address] = Node(
            address,
            site,
            _reference(node_holder, row, stated),
            bool(leaves.value_at(row)),
            tuple(wires_by_node.get(address, ())),
            tuple(demands_by_node.get(address, ())),
        )

    return Topology(
        MappingProxyType(_physical(model, nodes_by_site)),
        MappingProxyType(nodes),
        MappingProxyType(wires),
        MappingProxyType(demands),
        case,
        _case_effects(case, wires) if case is not None else None,
        tuple(wires),
        MappingProxyType(
            {address: tuple(rows) for address, rows in carrier_rows.items()}
        ),
    )
