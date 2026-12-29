"""Diagnostics that NetLab-Model does not give: of TopoGen's platforms and of BGP routes."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, ClassVar

if TYPE_CHECKING:
    from netlab_model import Model, Place, QuantityWarning


@dataclass(frozen=True, slots=True)
class RefusedRouteWarning:
    """A node that traffic comes to has no route, as the AS paths it hears have its own AS number."""

    code: ClassVar[str] = "own-as-refused"
    place: Place
    record: str
    neighbour: str
    destination: str
    as_path: tuple[int, ...]
    asn: int
    occurrences: int
    allowas_in: int
    others: int
    during: str | None = None
    """The planned work that goes on, if any."""

    @property
    def message(self) -> str:
        lead = f"During {self.during}, node" if self.during else "Node"
        times = "once" if self.occurrences == 1 else f"{self.occurrences} times"
        more = (
            f". The same leaves {self.others} more pair{'s' * (self.others > 1)} of a "
            "node and a destination without a route"
            if self.others
            else ""
        )
        return (
            f"{lead} {self.record!r} has no route to {self.destination!r}. The AS path "
            f"from {self.neighbour!r}, {' '.join(map(str, self.as_path))}, has the AS "
            f"number of {self.record!r} {times}, and its allowas_in is {self.allowas_in}"
            f"{more}"
        )

    def __str__(self) -> str:
        return f"{self.place}: {self.message}"


def route_warnings(model: Model) -> Iterator[RefusedRouteWarning]:
    """The routes over BGP that nodes refuse although a demand needs them, without a failure."""
    from netlab_model import State

    domains = model.domains
    if not any(
        domains.value("forwarding.routing", row) == "bgp" for row in range(len(domains))
    ):
        return
    from ngraph.frontend import refused_routes

    from ._view_summary import state_text

    nodes = model.nodes
    rows = {name: row for row, name in enumerate(nodes.addresses)}
    for route in refused_routes(model):
        row = rows[route.node]
        column = nodes.get_column("allowas_in")
        if column is None or column.state[row] != State.STATED:
            column = nodes.column("asn")
        yield RefusedRouteWarning(
            model.place(int(column.place[row])),
            route.node,
            route.neighbour,
            route.destination,
            route.as_path,
            route.asn,
            route.occurrences,
            route.allowas_in,
            route.others,
            state_text(route.state.tasks) or None,
        )


def platform_warnings(model: Model) -> Iterator[QuantityWarning]:
    from netlab_model import (
        QuantityWarning,
        installed_equipment,
        model_number,
        resolved_network,
    )

    capacities = model.components.column("attrs.capacity")
    limits = {}
    for component in range(len(model.components)):
        value = model.components.value("attrs.capacity", component)
        if (
            isinstance(value, (int, float, Fraction))
            and not isinstance(value, bool)
            and value >= 0
        ):
            limits[component] = model_number(value)
    if not limits:
        return
    platforms = {
        use.node: (use.component, limits[use.component] * use.count)
        for use in installed_equipment(model)
        if use.link is None and use.component in limits and use.count > 0
    }
    if not platforms:
        return
    network = resolved_network(model)
    wires: dict[int, Fraction] = defaultdict(Fraction)
    for row, (left, right) in enumerate(zip(network.a, network.b, strict=True)):
        amount = max(
            network.capacity.from_a.value_at(row), network.capacity.from_b.value_at(row)
        )
        for end in {int(left), int(right)} & platforms.keys():
            wires[end] += model_number(amount)
    for node, (component, limit) in platforms.items():
        if wires[node] > limit:
            yield QuantityWarning(
                "platform-too-small",
                model.place(int(capacities.place[component])),
                model.nodes.addresses[node],
                wires[node],
                limit,
                network.units.rate,
            )
