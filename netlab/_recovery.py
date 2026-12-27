"""Typed forwarding evidence from a checked time run."""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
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
    endpoints: tuple[tuple[str, ...], ...] = ()
    weight: Fraction | None = None


@dataclass(frozen=True, slots=True)
class Route:
    """A forwarding route, a local delivery route, or a withdrawal."""

    protocol: str | None
    next_hops: tuple[NextHop, ...]
    tunnels: tuple[RouteTunnel, ...] = ()
    decapsulates: bool = False
    no_route_weight: Fraction = Fraction(0)
    tunnel_egress: tuple[tuple[str, tuple[str, ...]], ...] = ()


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
        self, node: str, at: Quantity | None = None, *, mesh: str | None = None
    ) -> dict[str, Route]:
        """Return the routes of a node after applying changes through `at`.

        Without `at` this returns the initial table. Supply the run's time
        unit and an instant in its covered half-open interval for a later table.
        """
        if at is not None:
            self._check_instant(at)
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
            if route.protocol == "local"
            or route.next_hops
            or route.tunnels
            or route.decapsulates
            or route.no_route_weight
            or route.tunnel_egress
        }

    def _check_instant(self, at: Quantity) -> None:
        from netlab_model import fraction_text

        start, end = self.covered
        if at.unit != start.unit or not start.amount <= at.amount < end.amount:
            raise ValueError(
                f"at must lie in [{fraction_text(start.amount)}, "
                f"{fraction_text(end.amount)}) {start.unit}"
            )

    def walk(self, leaf: tuple[str, int], at: Quantity) -> tuple[RecoveryPath, ...]:
        """Walk the installed routes for a time leaf using exact forwarding shares.

        Shares describe the recorded split. Actual rates can also depend on
        whole traffic units, congestion and other traffic sharing these routes.
        """
        from netlab_model import ask

        from ._view_moment import steps
        from .results import _without_capacity

        self._check_instant(at)
        run = self._run
        if run is None or run._rate_quantum is None:
            raise ValueError("Walking routes needs the recorded run and its quantum")
        model = run._owner_model
        request = ask(model, run._row["context"]["question"])
        nodes, demands = model.nodes.addresses, model.demands.addresses
        pairs = request.pairs
        for i in pairs.leaf_order:
            demand = int(pairs.demand[i])
            if (demands[demand], int(pairs.expansion[i])) == leaf:
                source, destination = (
                    nodes[int(pairs.source[i])],
                    nodes[int(pairs.target[i])],
                )
                break
        else:
            raise ValueError(f"No forwarding pair for leaf {leaf!r}")

        demand_index = tuple(map(int, request.demands.rows)).index(demand)
        policy = request.forwarding_models[request.demands.forwarding[demand_index]]
        mesh = None
        if policy.mesh is not None:
            assert request.controller is not None
            mesh = f"{model.domains.addresses[request.controller.domain]}/{policy.mesh}"

        state = steps(run)
        held = state[bisect_right(state, at.amount, key=lambda step: step.start) - 1]
        closed = _without_capacity(
            model, held.consequences, run._rate_quantum, held.capacities
        )
        down = set(held.consequences["down"]["nodes"]) | set(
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

        def cross(node: str, link: str, receiver: str | None) -> str:
            neighbors = adjacent.get((link, node), ())
            if receiver is None and len(neighbors) == 1:
                return neighbors[0]
            if receiver is None or receiver not in neighbors:
                raise ValueError(f"Recovery route cannot cross {link!r} from {node!r}")
            return receiver

        routes = (
            {node: table.get(destination) for node, table in self.initial.items()}
            if mesh is None
            else {
                node: table.get((mesh, destination))
                for node, table in self.initial_mesh.items()
            }
        )
        terminals = (
            {node: table.get((mesh, node)) for node, table in self.initial_mesh.items()}
            if mesh is not None
            else {}
        )
        egress = (
            {
                node: set(route.tunnel_egress)
                for node, table in self.initial.items()
                if (route := table.get(node)) is not None
            }
            if mesh is not None
            else {}
        )
        for change in self.changes:
            if change.instant.amount > at.amount:
                break
            if mesh is None and destination in change.routes:
                routes[change.node] = change.routes[destination]
            if mesh is not None and (mesh, destination) in change.mesh_routes:
                routes[change.node] = change.mesh_routes[mesh, destination]
            if mesh is not None and (mesh, change.node) in change.mesh_routes:
                terminals[change.node] = change.mesh_routes[mesh, change.node]
            if mesh is not None and change.node in change.routes:
                egress[change.node] = set(change.routes[change.node].tunnel_egress)

        found: list[RecoveryPath] = []
        pending: list[
            tuple[tuple[str, ...], tuple[str, ...], frozenset[str], Fraction]
        ] = [((source,), (), frozenset(), Fraction(1))]
        while pending:
            path, links, visited, share = pending.pop()
            node = path[-1]
            route = routes.get(node)
            if node in down:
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
                    )
                    for tunnel in route.tunnels
                ]
                total = sum(weight for _, weight, _ in branches) + route.no_route_weight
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
                for hops, weight, tail in reversed(branches):
                    if not weight:
                        continue
                    branch, wires = path, links
                    portion = share * weight / total
                    for link, target in hops:
                        sender = branch[-1]
                        receiver = cross(
                            sender,
                            link,
                            next((end for end in target if end != sender), None),
                        )
                        if (link, sender, receiver) in closed:
                            found.append(
                                RecoveryPath(
                                    branch, wires + (link,), portion, "blackhole"
                                )
                            )
                            break
                        if tail is not None and (link, target) not in egress.get(
                            sender, ()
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
                            terminal = terminals.get(tail)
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
                )
                for index, tunnel in enumerate(tunnels)
            ),
            row.get("decapsulates", False),
            read_fraction(row.get("no_route_weight", 0)),
            tuple(
                (link["link"], tuple(link["ends"]) if "ends" in link else ())
                for link in row.get("tunnel_egress", ())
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
        from netlab_model import read_fraction

        return Quantity(read_fraction(value), run.time_unit)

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
        run,
    )
