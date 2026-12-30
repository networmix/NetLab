"""Typed forwarding evidence from a checked time run."""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

from .results import Quantity, _Offset, _read_offset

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
    endpoints: tuple[tuple[str, ...], ...] = ()
    weight: Fraction | None = None
    continuations: tuple[tuple[int, int], ...] = ()
    """Pairs of links already crossed and the continuation ID required there."""


@dataclass(frozen=True, slots=True)
class Route:
    """A forwarding route, a local delivery route, or a withdrawal."""

    protocol: str | None
    next_hops: tuple[NextHop, ...]
    tunnels: tuple[RouteTunnel, ...] = ()
    decapsulates: bool = False
    no_route_weight: Fraction = Fraction(0)
    tunnel_egress: tuple[tuple[str, tuple[str, ...]], ...] = ()
    tunnel_continuations: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class ControllerInstallation:
    """The controller cycle that supplied an installed tunnel change."""

    cycle: int
    read: Quantity
    ready: Quantity
    events: tuple[Quantity, Quantity] | None = None
    """The times of the first and last network events observed, if any."""


@dataclass(frozen=True, slots=True)
class RoutingChange:
    instant: Quantity
    node: str
    routes: Mapping[str, Route]
    mesh_routes: Mapping[tuple[str, str], Route]
    step: int | None
    event: int | None
    cause: Literal["unknown"] | None
    controller: ControllerInstallation | None = None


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
class RecoveryPath:
    nodes: tuple[str, ...]
    links: tuple[str, ...]
    share: Fraction
    outcome: Literal["delivered", "no_route", "blackhole", "loop"]


@dataclass(frozen=True, slots=True)
class Recovery:
    """Forwarding at the start of coverage and the changes recorded afterward."""

    initial: Mapping[str, Mapping[str, Route]]
    initial_mesh: Mapping[str, Mapping[tuple[str, str], Route]]
    changes: tuple[RoutingChange, ...]
    steps: tuple[RecoveryStep, ...]
    covered: tuple[Quantity, Quantity]
    _run: TimeRun | None = field(default=None, repr=False, compare=False)

    def chain(self, step: int | None) -> tuple[RecoveryStep, ...]:
        """Follow the preceding step of the same cause, earliest first."""
        found = []
        while step is not None:
            current = self.steps[step]
            found.append(current)
            step = current.after
        return tuple(reversed(found))

    def table(
        self,
        node: str,
        at: Quantity | _Offset | None = None,
        *,
        mesh: str | None = None,
    ) -> dict[str, Route]:
        """Return the routes of a node after applying changes through `at`.

        Without `at` this returns the initial table. For a later one give an
        instant of the covered half-open interval, as a number in the run's time
        unit or as a `Quantity` in that unit.
        """
        instant = None if at is None else self._instant(at)
        plain = dict(self.initial.get(node, {}))
        meshed = dict(self.initial_mesh.get(node, {}))
        if instant is not None:
            for change in self.changes:
                if change.instant.amount > instant:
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
            if route.protocol == "local"
            or route.next_hops
            or route.tunnels
            or route.decapsulates
            or route.no_route_weight
            or route.tunnel_egress
            or route.tunnel_continuations
        }

    def _instant(self, at: Quantity | _Offset) -> Fraction:
        """Read a covered instant as an amount of the run's time unit."""
        from netlab_model import fraction_text

        start, end = self.covered
        if not isinstance(at, Quantity):
            at = Quantity(_read_offset(at, "at"), start.unit)
        if at.unit != start.unit or not start.amount <= at.amount < end.amount:
            raise ValueError(
                f"at must lie in [{fraction_text(start.amount)}, "
                f"{fraction_text(end.amount)}) {start.unit}"
            )
        return at.amount

    def walk(
        self, leaf: tuple[str, int], at: Quantity | _Offset
    ) -> tuple[RecoveryPath, ...]:
        """Walk the installed routes for a time leaf using exact forwarding shares.

        Give the instant as in `table`.

        Shares describe the recorded split. Actual rates can also depend on
        whole traffic units, congestion and other traffic sharing these routes.
        """
        return _Walks(self, at).walk(leaf)


class _Walks:
    """Walk many leaves at one instant, optionally retaining a router's old table."""

    def __init__(self, recovery: Recovery, at: Quantity | _Offset) -> None:
        from netlab_model import ask

        from ._view_moment import steps
        from .results import _without_capacity

        instant = recovery._instant(at)
        run = recovery._run
        if run is None or run._rate_quantum is None:
            raise ValueError("Walking routes needs the recorded run and its quantum")
        model = run._owner_model
        request = ask(model, run._row["context"]["question"])
        nodes, demands = model.nodes.addresses, model.demands.addresses
        meshes: dict[int, str | None] = {}
        for index, row in enumerate(request.demands.rows):
            policy = request.forwarding_models[request.demands.forwarding[index]]
            mesh = None
            if policy.mesh is not None:
                assert request.controller is not None
                mesh = f"{model.domains.addresses[request.controller.domain]}/{policy.mesh}"
            meshes[int(row)] = mesh

        pairs = request.pairs
        self._pairs: dict[tuple[str, int], tuple[str, str, str | None]] = {}
        for i in pairs.leaf_order:
            demand = int(pairs.demand[i])
            leaf = demands[demand], int(pairs.expansion[i])
            self._pairs.setdefault(
                leaf,
                (
                    nodes[int(pairs.source[i])],
                    nodes[int(pairs.target[i])],
                    meshes[demand],
                ),
            )

        state = steps(run)
        held = state[bisect_right(state, instant, key=lambda step: step.start) - 1]
        self._closed = _without_capacity(
            model, held.consequences, run._rate_quantum, held.capacities
        )
        self._down = set(held.consequences["down"]["nodes"]) | set(
            held.consequences["drop"]["nodes"]
        )
        adjacent: defaultdict[tuple[str, str], list[str]] = defaultdict(list)
        network = request.network
        for link, a, b in zip(network.link_rows, network.a, network.b, strict=True):
            name, left, right = (
                model.links.addresses[int(link)],
                nodes[int(a)],
                nodes[int(b)],
            )
            adjacent[name, left].append(right)
            adjacent[name, right].append(left)

        self._adjacent = adjacent
        self._recovery = recovery
        # Index only the changes. The initial tables are already indexed.
        self._before: dict[tuple[str, str | None, str], Route] = {}
        self._now: dict[tuple[str, str | None, str], tuple[Route, RoutingChange]] = {}
        for change in recovery.changes:
            if change.instant.amount > instant:
                break
            now = change.instant.amount == instant
            for target, route in change.routes.items():
                key = change.node, None, target
                if now:
                    self._now[key] = route, change
                else:
                    self._before[key] = route
            for (mesh, target), route in change.mesh_routes.items():
                key = change.node, mesh, target
                if now:
                    self._now[key] = route, change
                else:
                    self._before[key] = route

        self.nodes = frozenset(node for node, _, _ in self._now)

    def walk(
        self,
        leaf: tuple[str, int],
        *,
        without: frozenset[str] = frozenset(),
        used: dict[str, RoutingChange] | None = None,
    ) -> tuple[RecoveryPath, ...]:
        if leaf not in self._pairs:
            raise ValueError(f"No forwarding pair for leaf {leaf!r}")
        source, destination, mesh = self._pairs[leaf]

        def installed(node: str, domain: str | None, target: str) -> Route | None:
            key = node, domain, target
            if key in self._now:
                route, change = self._now[key]
                if used is not None:
                    used[node] = change
                if node not in without:
                    return route
            if key in self._before:
                return self._before[key]
            if domain is None:
                return self._recovery.initial.get(node, {}).get(target)
            return self._recovery.initial_mesh.get(node, {}).get((domain, target))

        def cross(node: str, link: str, receiver: str | None) -> str:
            neighbors = self._adjacent.get((link, node), ())
            if receiver is None and len(neighbors) == 1:
                return neighbors[0]
            if receiver is None or receiver not in neighbors:
                raise ValueError(f"Recovery route cannot cross {link!r} from {node!r}")
            return receiver

        found: list[RecoveryPath] = []
        pending: list[
            tuple[tuple[str, ...], tuple[str, ...], frozenset[str], Fraction]
        ] = [((source,), (), frozenset(), Fraction(1))]
        while pending:
            path, links, visited, share = pending.pop()
            node = path[-1]
            route = installed(node, mesh, destination)
            if node in self._down:
                found.append(RecoveryPath(path, links, share, "blackhole"))
            elif route is not None and route.protocol == "local":
                found.append(RecoveryPath(path, links, share, "delivered"))
            elif node in visited:
                found.append(RecoveryPath(path, links, share, "loop"))
            elif route is None or not (route.next_hops or route.tunnels):
                found.append(RecoveryPath(path, links, share, "no_route"))
            else:
                branches = [
                    (
                        ((hop.link, () if hop.to is None else (hop.to,)),),
                        hop.weight,
                        None,
                        (),
                    )
                    for hop in route.next_hops
                ] + [
                    (
                        tuple(
                            zip(
                                tunnel.links,
                                tunnel.endpoints or ((),) * len(tunnel.links),
                                strict=True,
                            )
                        ),
                        tunnel.weight
                        if tunnel.weight is not None
                        else Fraction(len(tunnel.lsps)),
                        tunnel.tail,
                        tunnel.continuations,
                    )
                    for tunnel in route.tunnels
                ]
                total = (
                    sum(weight for _, weight, _, _ in branches) + route.no_route_weight
                )
                if not total:
                    found.append(RecoveryPath(path, links, share, "no_route"))
                    continue
                if route.no_route_weight:
                    found.append(
                        RecoveryPath(
                            path,
                            links,
                            share * route.no_route_weight / total,
                            "no_route",
                        )
                    )
                for hops, weight, tail, continuations in reversed(branches):
                    if not weight:
                        continue
                    branch, wires = path, links
                    portion = share * weight / total
                    requirements = iter(continuations)
                    required = next(requirements, None)
                    for crossed, (link, target) in enumerate(hops):
                        sender = branch[-1]
                        egress = None
                        if required is not None and required[0] == crossed:
                            egress = installed(sender, None, sender)
                            if (
                                egress is None
                                or required[1] not in egress.tunnel_continuations
                            ):
                                found.append(
                                    RecoveryPath(branch, wires, portion, "no_route")
                                )
                                break
                            required = next(requirements, None)
                        receiver = cross(
                            sender,
                            link,
                            next((end for end in target if end != sender), None),
                        )
                        if (link, sender, receiver) in self._closed:
                            found.append(
                                RecoveryPath(
                                    branch, wires + (link,), portion, "blackhole"
                                )
                            )
                            break
                        if tail is not None and (
                            (egress := egress or installed(sender, None, sender))
                            is None
                            or (link, target) not in egress.tunnel_egress
                        ):
                            found.append(
                                RecoveryPath(branch, wires, portion, "no_route")
                            )
                            break
                        wires += (link,)
                        branch += (receiver,)
                    else:
                        if tail is not None and branch[-1] != tail:
                            raise ValueError(f"Recovery tunnel did not reach {tail!r}")
                        if tail is not None:
                            terminal = installed(tail, mesh, tail)
                            if terminal is None or not terminal.decapsulates:
                                found.append(
                                    RecoveryPath(branch, wires, portion, "no_route")
                                )
                                continue
                        pending.append((branch, wires, visited | {node}, portion))
        return tuple(found)


def _routes(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[Mapping[str, Route], Mapping[tuple[str, str], Route]]:
    from netlab_model import read_fraction

    plain: dict[str, Route] = {}
    meshed: dict[tuple[str, str], Route] = {}
    for row in rows:
        weights = row.get("tunnel_weights")
        tunnels: Sequence[Mapping[str, Any]] = (
            row["tunnels"] if "tunnels" in row else ()
        )
        route = Route(
            row.get("protocol"),
            tuple(
                NextHop(hop["link"], read_fraction(hop["weight"]), hop.get("to"))
                for hop in row["next_hops"]
            ),
            tuple(
                RouteTunnel(
                    tunnel["tail"],
                    tuple(link["link"] for link in tunnel["links"]),
                    tuple(tunnel["lsps"]),
                    tuple(
                        tuple(link["ends"]) if "ends" in link else ()
                        for link in tunnel["links"]
                    ),
                    None if weights is None else read_fraction(weights[index]),
                    tuple(
                        (part["after_links"], part["id"])
                        for part in tunnel.get("continuations", ())
                    ),
                )
                for index, tunnel in enumerate(tunnels)
            ),
            row.get("decapsulates", False),
            read_fraction(row.get("no_route_weight", 0)),
            tuple(
                (link["link"], tuple(link["ends"]) if "ends" in link else ())
                for link in row.get("tunnel_egress", ())
            ),
            tuple(row.get("tunnel_continuations", ())),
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
        from netlab_model import read_fraction

        return Quantity(read_fraction(value), run.time_unit)

    def installation(row: Mapping[str, Any]) -> ControllerInstallation | None:
        controller = row.get("controller")
        if controller is None:
            return None
        events = controller["events"]
        return ControllerInstallation(
            controller["cycle"],
            time(controller["read"]),
            time(controller["ready"]),
            (time(events["first"]), time(events["last"])) if events else None,
        )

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
                installation(row),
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
        run,
    )
