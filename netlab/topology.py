"""Read the effective physical and logical topology of a network model."""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, replace
from fractions import Fraction
from itertools import chain, pairwise
from threading import Lock
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Protocol, cast

from ._link_label import LinkLabels
from .results import Case, Quantity

if TYPE_CHECKING:
    import numpy as np
    from netlab_model import (
        Column,
        DirectionalColumns,
        Model,
        NumericColumn,
        ReferenceColumn,
        RequestNetwork,
        State,
    )
    from numpy.typing import NDArray

    class _PhysicalEnds(Protocol):
        """The ends column: a row of each end, -1 where the end is absent."""

        state: NDArray[np.uint8]
        first: NDArray[np.int64]
        second: NDArray[np.int64]

        def value_at(self, row: int) -> object: ...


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
class DirectionSummary:
    """A sender's identity, metric and rated capacity."""

    identity: DirectionID
    load_key: LoadKey
    metric: Fraction
    capacity: Quantity


@dataclass(frozen=True, slots=True)
class Direction(DirectionSummary):
    """Resolved values for one sender, keyed by (link, sender, receiver)."""

    delay: Quantity | None


@dataclass(frozen=True, slots=True)
class WireSummary:
    """A forwarding wire and its directions, without their propagation delay."""

    identity: WireID
    carriers: tuple[Carrier, ...]
    directions: tuple[DirectionSummary, DirectionSummary]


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


class _WireTable(Mapping[WireID, Wire]):
    def __init__(
        self,
        model: Model,
        network: RequestNetwork,
        summaries: Mapping[WireID, WireSummary],
    ):
        self.model = model
        self._network = network
        self._rows = {
            key: (row, summary) for row, (key, summary) in enumerate(summaries.items())
        }
        self._short_wires = {
            key[0]: key
            for key, summary in summaries.items()
            if summary.directions[0].load_key[2] is None
        }
        self._directions = {
            direction.load_key: direction.identity
            for summary in summaries.values()
            for direction in summary.directions
        }
        self._exact: dict[WireID, Wire] = {}
        self._delay: DirectionalColumns | None = None
        self._labels: LinkLabels | None = None
        self._lock = Lock()

    def __iter__(self) -> Iterator[WireID]:
        return iter(self._rows)

    def __len__(self) -> int:
        return len(self._rows)

    def __contains__(self, key: object) -> bool:
        return key in self._rows

    def __getitem__(self, key: WireID) -> Wire:
        from netlab_model import State

        row, summary = self._rows[key]
        with self._lock:
            if key in self._exact:
                return self._exact[key]
            if self._delay is None:
                self._delay = self._network.delay
            columns = (self._delay.from_a, self._delay.from_b)
            directions = [
                Direction(
                    sender.identity,
                    sender.load_key,
                    sender.metric,
                    sender.capacity,
                    Quantity(Fraction(column.value_at(row)), self._network.units.time)
                    if column.state[row] == State.STATED
                    else None,
                )
                for sender, column in zip(summary.directions, columns, strict=True)
            ]
            from_a, from_b = directions
            result = Wire(summary.identity, summary.carriers, (from_a, from_b))
            self._exact[key] = result
            return result

    @property
    def labels(self) -> LinkLabels:
        with self._lock:
            if self._labels is None:
                self._labels = LinkLabels(self.model)
            return self._labels

    def summary(self, key: WireID) -> WireSummary:
        return self._rows[key][1]

    def wire_id(self, reference: Mapping[str, Any]) -> WireID:
        link = reference["link"]
        if "ends" in reference:
            a, b = reference["ends"]
            return self.summary((link, a, b)).identity
        return self._short_wires[link]

    def forwarding_target(self, reference: Mapping[str, Any]) -> WireID | None:
        try:
            return self.wire_id(reference)
        except KeyError:
            links = self.model.links
            address = reference["link"]
            rows = (
                links.link_rows([(address, *reference["ends"])])
                if "ends" in reference
                else links.rows(address)
            )
            # Model publishes a failed holder alongside its forwarding members.
            if len(rows) == 1 and not links.column("forwards").value_at(int(rows[0])):
                return None
            raise

    def direction_id(self, reference: Mapping[str, Any]) -> DirectionID:
        return self._directions[
            (reference["link"], reference["from"], reference.get("to"))
        ]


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

    def with_case(self, case: Case | None) -> Topology:
        """Select a case on the same Model, sharing tables and delay readings."""
        wires = cast("_WireTable", self.wires)
        _check_case(wires.model, case)
        effects = _case_effects(case, wires) if case is not None else None
        return replace(self, case=case, effects=effects)

    @property
    def _link_labels(self) -> LinkLabels:
        return cast("_WireTable", self.wires).labels

    def wire_summary(self, wire_id: WireID) -> WireSummary:
        """Read a wire's structural and rated values without resolving delay."""
        return cast("_WireTable", self.wires).summary(wire_id)

    def physical_for(self, wire_id: WireID) -> tuple[str, ...]:
        """Find a wire's carriers, then their holders and segments breadth first.

        For each reached element, enqueue its holder before its ordered segments.
        Each address appears once.
        An unknown wire ID raises KeyError.
        """
        addresses = dict.fromkeys(
            carrier.address for carrier in self.wire_summary(wire_id).carriers
        )
        pending = deque(addresses)
        while pending:
            physical = self.physical[pending.popleft()]
            holders = () if physical.holder is None else (physical.holder,)
            for address in chain(holders, physical.segments):
                if address not in addresses:
                    addresses[address] = None
                    pending.append(address)
        return tuple(addresses)

    def wires_on(self, address: str) -> tuple[WireID, ...]:
        """Find the wires that name an element as their carrier."""
        rows = self._carrier_rows.get(address, ())
        return tuple(self._wire_order[row] for row in rows)

    def wires_over(self, address: str) -> tuple[WireID, ...]:
        """Find wires routed over an element, its contents or routes using them.

        The result is in model order, with each wire appearing once.
        An unknown physical address raises KeyError.
        """
        return self._wires_over(address)[1]

    def wires_partly_over(self, address: str) -> tuple[WireID, ...]:
        """Select from `wires_over` the wires with circuits that bypass the element."""
        covered, wires = self._wires_over(address)
        return tuple(
            wire
            for wire in wires
            if any(
                carrier.address not in covered
                for carrier in self.wire_summary(wire).carriers
            )
        )

    def _wires_over(self, address: str) -> tuple[set[str], tuple[WireID, ...]]:
        """Return the carrier addresses and the wires using one of them."""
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
        return seen, tuple(self._wire_order[row] for row in sorted(wires))

    def carried_capacity(self, address: str) -> Quantity | None:
        """Sum the symmetric ratings of wires wholly carried by this element.

        A partial path, asymmetric rating or empty set has no single capacity.
        """
        return self._carried_capacity(*self._wires_over(address))

    def _carried_capacity(
        self, carriers: set[str], wires: tuple[WireID, ...]
    ) -> Quantity | None:
        total = Fraction()
        unit = None
        for wire in wires:
            summary = self.wire_summary(wire)
            a, b = summary.directions
            if a.capacity != b.capacity or any(
                carrier.address not in carriers for carrier in summary.carriers
            ):
                return None
            total += a.capacity.amount
            unit = a.capacity.unit
        return Quantity(total, unit) if unit is not None else None


def _reference(column: Column, row: int, stated: State) -> str | None:
    if column.state[row] == stated:
        return cast("ReferenceColumn", column).value_at(row)
    return None


def _length(column: NumericColumn, row: int, unit: str) -> Quantity:
    from netlab_model import read_fraction

    value = column.value_at(row)
    return Quantity(
        read_fraction(str(value) if isinstance(value, float) else value), unit
    )


def _physical(
    model: Model, nodes_by_site: Mapping[str, list[str]]
) -> dict[str, Physical]:
    from netlab_model import State

    stated = State.STATED
    table = model.physical
    # Each read of a column makes a view of it, so whole columns are read once.
    addresses = tuple(table.addresses)
    found_ends = table.get_effective("ends")
    ends: list[tuple[str, str] | None] = [None] * len(addresses)
    if found_ends is not None:
        column = cast("_PhysicalEnds", found_ends.value)
        first, second = column.first.tolist(), column.second.tolist()
        for row in (column.state == stated).nonzero()[0].tolist():
            a, b = first[row], second[row]
            ends[row] = (
                (addresses[a], addresses[b])
                if a >= 0 and b >= 0
                else cast(tuple[str, str], column.value_at(row))
            )
    length = cast("NumericColumn", table.effective("length").value)
    measured = (length.state == stated).tolist()
    unit = model.units.effective_length
    holder_column = cast("ReferenceColumn", table.column("holder"))
    holders: list[str | None] = [None] * len(addresses)
    for row in (holder_column.state == stated).nonzero()[0].tolist():
        holders[row] = holder_column.value_at(row)
    relation = table.relation("segments")
    offsets, targets = relation.offsets.tolist(), relation.targets.tolist()
    segments = [
        tuple([addresses[target] for target in targets[start:end]])
        for start, end in pairwise(offsets)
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
            ends[row],
            holders[row],
            tuple(children.get(address, ())),
            segments[row],
            tuple(segment_of.get(address, ())),
            tuple(nodes_by_site.get(address, ())),
            _length(length, row, unit) if measured[row] else None,
        )
        for row, address in enumerate(addresses)
    }


def _wire_summaries(model: Model, network: RequestNetwork) -> dict[WireID, WireSummary]:
    links = model.links
    nodes = model.nodes.addresses
    names = links.addresses
    carriers = links.relation("runs_over")
    forward = (network.metric.from_a, network.capacity.from_a)
    reverse = (network.metric.from_b, network.capacity.from_b)
    wires: dict[WireID, WireSummary] = {}
    for position, row in enumerate(map(int, network.link_rows)):
        link = names[row]
        multiple = "ends" in links.reference(row)
        a, b = nodes[int(network.a[position])], nodes[int(network.b[position])]
        key = (link, a, b)
        circuits = {
            carrier.named: carrier.count for carrier in links.circuit_carriers(row)
        }
        mapped = tuple(
            Carrier(model.physical.addresses[part], circuits.get(part))
            for part in map(int, carriers.targets_at(row))
        )
        directions: list[DirectionSummary] = []
        for source, target, (metric, capacity) in (
            (a, b, forward),
            (b, a, reverse),
        ):
            directions.append(
                DirectionSummary(
                    (link, source, target),
                    (link, source, target if multiple else None),
                    Fraction(metric.value_at(position)),
                    Quantity(Fraction(capacity.value_at(position)), network.units.rate),
                )
            )
        from_a, from_b = directions
        wires[key] = WireSummary(key, mapped, (from_a, from_b))
    return wires


def _case_effects(case: Case, wires: _WireTable) -> CaseEffects:
    def targets(record: Mapping[str, Any]) -> Targets:
        return Targets(
            nodes=tuple(record["nodes"]),
            wires=tuple(
                wire
                for link in record["links"]
                if (wire := wires.forwarding_target(link)) is not None
            ),
            directions=tuple(wires.direction_id(edge) for edge in record["edges"]),
        )

    drained = case.drained
    return CaseEffects(
        down=targets(case.down),
        drop=targets(case.drop),
        hard_drain=targets(drained["hard"]),
        soft_drain=targets(drained["soft"]),
        circuit_losses=tuple(
            CircuitLoss(wires.wire_id(row["link"]), row["carrier"], row["down"])
            for row in case.circuits
        ),
    )


def _check_case(model: Model, case: Case | None) -> None:
    if case is not None:
        if not isinstance(case, Case):
            raise TypeError("topology: case must be a netlab.Case or None")
        if case.model is not model:
            raise ValueError("topology: case belongs to a different model")


def topology(model: Model, *, case: Case | None = None) -> Topology:
    """Project the effective model's sites, nodes, forwarding wires and demands.

    Quantities use the model's length, rate and time units. Physical incidence
    and propagation delay describe the model itself. Delay is resolved when
    an exact wire is requested. A selected case must come from this same
    model object. Its combined consequences are available as effects, and
    its original measurements remain available on the case.
    """
    from netlab_model import Model, State, resolved_network

    if not isinstance(model, Model):
        raise TypeError("topology: model must be a netlab_model.Model")
    _check_case(model, case)

    network = resolved_network(model)
    stated = State.STATED
    summaries = _wire_summaries(model, network)
    wires = _WireTable(model, network, summaries)
    wires_by_node: dict[str, list[WireID]] = defaultdict(list)
    carrier_rows: dict[str, list[int]] = defaultdict(list)
    for row, (key, wire) in enumerate(summaries.items()):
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
        wires,
        MappingProxyType(demands),
        case,
        _case_effects(case, wires) if case is not None else None,
        tuple(wires),
        MappingProxyType(
            {address: tuple(rows) for address, rows in carrier_rows.items()}
        ),
    )
