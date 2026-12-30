"""Diagnostics about platform capacity, physical routes and BGP."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, ClassVar, cast

if TYPE_CHECKING:
    from netlab_model import Model, Place, QuantityWarning, ReferenceColumn


@dataclass(frozen=True, slots=True)
class UnroutedLinkWarning:
    code: ClassVar[str] = "unrouted-inter-site-link"
    place: Place
    record: str
    count: int = 1
    examples: tuple[str, ...] = ()

    @property
    def message(self) -> str:
        if self.count > 1:
            names = ", ".join(map(repr, self.examples))
            return (
                f"{self.count} links between the ends of cut carriers have no physical "
                f"route, including {names}. For each link that uses a carrier, write it in via"
            )
        return (
            f"Inter-site link {self.record!r} has no physical route for a carrier cut to disable. "
            "If it uses a carrier, write it in via"
        )

    def __str__(self) -> str:
        return f"{self.place}: {self.message}"


def _carrier_cuts(model: Model) -> set[int]:
    """Carriers selected by declared failure sets and positive policy modes."""
    from netlab_model import failure_policy

    failures = model.failures
    selected = failures.relation("physical")
    carriers = cast("ReferenceColumn", model.physical.column("end_a")).targets >= 0
    result: set[int] = set()
    for row, name in enumerate(failures.addresses):
        role = failures.value("failure_kind", row)
        if role == "set":
            if failures.value("any", row) == 0 or failures.value("probability", row) == 0:
                continue
            pool = selected.targets_at(row)
            result.update(pool[carriers[pool]].tolist())
        elif role == "policy":
            for mode in failure_policy(model, name):
                if mode.weight <= 0:
                    continue
                for item in mode.failures:
                    if item.members.kind == "physical" and item.amount != 0:
                        pool = item.members.rows
                        result.update(pool[carriers[pool]].tolist())
    return result


def unrouted_link_warnings(model: Model) -> Iterator[UnroutedLinkWarning]:
    """Find unbound links that join the opposite ends of cut carriers."""
    from functools import cache

    from netlab_model import FailureEffects

    if not len(model.physical) or not len(model.failures):
        return
    cuts = _carrier_cuts(model)
    if not cuts:
        return
    physical = model.physical
    parents = cast("ReferenceColumn", physical.column("holder")).targets
    carrier_a = cast("ReferenceColumn", physical.column("end_a")).targets
    carrier_b = cast("ReferenceColumn", physical.column("end_b")).targets
    affected = FailureEffects(model).shared(
        (("physical", row) for row in cuts), expand_groups=False
    ).physical
    opposite: dict[int, set[int]] = defaultdict(set)
    for row in affected:
        a, b = int(carrier_a[row]), int(carrier_b[row])
        if a >= 0 and b >= 0:
            opposite[a].add(b)
            opposite[b].add(a)

    @cache
    def holders(place: int) -> frozenset[int]:
        found = set()
        while place >= 0:
            found.add(place)
            place = int(parents[place])
        return frozenset(found)

    @cache
    def across(left: int, right: int) -> bool:
        one, other = holders(left), holders(right)
        # A carrier with a common holder as an end does not distinguish the sides.
        far = other - one
        return any(not far.isdisjoint(opposite.get(place, ())) for place in one - other)

    links = model.links
    forwards = links.column("forwards")
    runs = links.relation("runs_over")
    locations = cast("ReferenceColumn", model.nodes.effective("location").value).targets
    first = cast("ReferenceColumn", links.column("end_a")).targets
    second = cast("ReferenceColumn", links.column("end_b")).targets
    addresses = links.column("address")
    count = 0
    examples = []
    for row in range(len(links)):
        if not forwards.value_at(row) or len(runs.targets_at(row)):
            continue
        left, right = int(locations[first[row]]), int(locations[second[row]])
        if left >= 0 and right >= 0 and across(min(left, right), max(left, right)):
            count += 1
            if count <= 3:
                examples.append(row)
    if examples:
        first_row = examples[0]
        yield UnroutedLinkWarning(
            model.place(int(addresses.place[first_row])),
            links.addresses[first_row],
            count,
            tuple(links.addresses[row] for row in examples),
        )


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
