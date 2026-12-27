"""Typed forwarding evidence from a checked time run."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

from .results import Quantity

if TYPE_CHECKING:
    from .results import TimeRun


@dataclass(frozen=True, slots=True)
class NextHop:
    link: str
    weight: Fraction
    to: str | None


@dataclass(frozen=True, slots=True)
class RouteTunnel:
    tail: str
    links: tuple[str, ...]
    lsps: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class Route:
    protocol: str | None
    next_hops: tuple[NextHop, ...]
    tunnels: tuple[RouteTunnel, ...] = ()


@dataclass(frozen=True, slots=True)
class RoutingChange:
    instant: Quantity
    node: str
    routes: Mapping[str, Route]
    mesh_routes: Mapping[tuple[str, str], Route]
    step: int | None
    event: int | None
    cause: Literal["unknown"] | None


@dataclass(frozen=True, slots=True)
class RecoveryStep:
    kind: str
    node: str | None
    to: str | None
    link: str | None
    start: Quantity
    end: Quantity
    after: int | None
    joined: tuple[int, ...]
    event: int | None
    cause: Literal["unknown"] | None


@dataclass(frozen=True, slots=True)
class Recovery:
    """Forwarding at the start of coverage and the changes recorded afterward."""

    initial: Mapping[str, Mapping[str, Route]]
    initial_mesh: Mapping[str, Mapping[tuple[str, str], Route]]
    changes: tuple[RoutingChange, ...]
    steps: tuple[RecoveryStep, ...]
    covered: tuple[Quantity, Quantity]

    def chain(self, step: int | None) -> tuple[RecoveryStep, ...]:
        """Follow the preceding step of the same cause, earliest first."""
        found = []
        while step is not None:
            current = self.steps[step]
            found.append(current)
            step = current.after
        return tuple(reversed(found))

    def table(
        self, node: str, at: Quantity | None = None, *, mesh: str | None = None
    ) -> dict[str, Route]:
        """Return the routes of a node after applying changes through `at`.

        Without `at` this returns the initial table. Supply the run's time
        unit and an instant in its covered half-open interval for a later table.
        """
        start, end = self.covered
        if at is not None and (
            at.unit != start.unit or not start.amount <= at.amount < end.amount
        ):
            raise ValueError(
                f"at must lie in [{start.amount}, {end.amount}) {start.unit}"
            )
        plain = dict(self.initial.get(node, {}))
        meshed = dict(self.initial_mesh.get(node, {}))
        if at is not None:
            for change in self.changes:
                if change.instant.amount > at.amount:
                    break
                if change.node == node:
                    if mesh is None:
                        plain.update(change.routes)
                    else:
                        meshed.update(change.mesh_routes)
        routes = (
            plain
            if mesh is None
            else {
                destination: route
                for (name, destination), route in meshed.items()
                if name == mesh
            }
        )
        return {
            destination: route
            for destination, route in routes.items()
            if route.next_hops or route.tunnels
        }


def _routes(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[Mapping[str, Route], Mapping[tuple[str, str], Route]]:
    plain: dict[str, Route] = {}
    meshed: dict[tuple[str, str], Route] = {}
    for row in rows:
        route = Route(
            row.get("protocol"),
            tuple(
                NextHop(hop["link"], Fraction(hop["weight"]), hop.get("to"))
                for hop in row["next_hops"]
            ),
            tuple(
                RouteTunnel(
                    tunnel["tail"],
                    tuple(link["link"] for link in tunnel["links"]),
                    tuple(tunnel["lsps"]),
                )
                for tunnel in row.get("tunnels", ())
            ),
        )
        destination = row["destination"]
        if "mesh" in row:
            meshed[row["mesh"], destination] = route
        else:
            plain[destination] = route
    return MappingProxyType(plain), MappingProxyType(meshed)


def recovery(run: TimeRun) -> Recovery | None:
    raw = run._row.get("recovery")
    if raw is None:
        return None

    def time(value: int | float | str) -> Quantity:
        return Quantity(Fraction(value), run.time_unit)

    initial: defaultdict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in raw["initial"]:
        initial[row["node"]].extend(row["routes"])
    plain, meshed = {}, {}
    for node, rows in initial.items():
        plain[node], meshed[node] = _routes(rows)
    return Recovery(
        MappingProxyType(plain),
        MappingProxyType(meshed),
        tuple(
            RoutingChange(
                time(row["instant"]),
                row["node"],
                *_routes(row["routes"]),
                row.get("step"),
                row.get("event"),
                row.get("cause"),
            )
            for row in raw["changes"]
        ),
        tuple(
            RecoveryStep(
                row["kind"],
                row.get("node"),
                row.get("to"),
                row.get("link"),
                time(row["start"]),
                time(row["end"]),
                row.get("after"),
                tuple(row.get("joined", ())),
                row.get("event"),
                row.get("cause"),
            )
            for row in raw["steps"]
        ),
        run.covered,
    )
