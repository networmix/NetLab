"""One failure before, during and after convergence: its loss, loads, paths and FIBs."""

from __future__ import annotations

import json
import re
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cached_property, partial
from itertools import pairwise, zip_longest
from math import ceil, floor
from typing import TYPE_CHECKING, Any, NamedTuple, cast

from netlab_model import Index, State, fraction_text, model_number, read_fraction

from ._case_limits import limits_view
from ._case_time import static_case
from ._combined import PartReading, ReadingGap, combine_readings
from ._draws import cause_key
from ._failure_list import (
    STRETCH_SHARE,
    Failure,
    FailureList,
    Followed,
    Loss,
    case_fullest,
    cause_view,
    combined,
    direction_view,
    following,
    fullest_view,
    gather,
    has_loss,
    instant,
    kind_of,
    largest_scale,
    largest_scales,
    messages,
    name_key,
    order,
    parallel_pairs,
    reading_view,
    utilization,
)
from ._losses import _identity, losses
from ._place_names import PlaceNames, demand_labels
from ._question_traffic import stated, traffic_of, traffic_share
from ._recovery import _Walks
from ._run_course import (
    NEEDS_DELIVERY,
    NEEDS_FULLEST,
    ConvergencePeriod,
    ConvergenceSpan,
)
from ._scale_stop import scale_stop, scale_stop_text
from ._screen_data import ScreenReason, _gap_reason, _reading_reason
from ._screen_groups import FailureGroups, caption
from ._screen_time import _FAILURE_EVENTS, operation_label, phase_reader, timeline_facts
from ._time_losses import operation_events
from ._view_moment import Moments
from ._view_summary import (
    _causes_text,
    _fit,
    _scale_text,
    _state_names,
    _study_label,
    _time_causes,
    answer_text,
    bottleneck_facts,
    boundary_name,
    broken_limits,
    calm_label,
    scale_quantity,
)
from ._view_work import member_text
from .results import Fullest, Quantity, _cause_weights

if TYPE_CHECKING:
    from netlab_model import Model

    from ._recovery import Recovery, RecoveryPath, RecoveryStep, Route, RoutingChange
    from .results import Case, Leaf, Outcome, Run, TimeRun
    from .topology import Topology

# The kinds of failures in the order of the lists. All others come after them.
# The fields of a question that change what a failure loses, and their names.
_ASKED = {
    "at": "At",
    "scale": "Scale",
    "forwarding": "Forwarding",
    "exclude": "Exclude",
    "iterations": "Iterations",
    "seed": "Seed",
}

# A full link drops traffic that still has its route. Every other loss is one of the
# route: an element that is down, a loop, or no route at all.
_FULL = "capacity"
_FLOWS = 1000
_LOSING = 100
_EVENTS = 200
_ROUTES = 500
_UPDATES = 300
_PATHS = 64
_FACTORS = 100
_SIGNS = ":–+(),"
_DRAW = re.compile(r"\bdraw\s+(\d+)\b", re.IGNORECASE)
_FACTOR_DIGITS = 3

_Leaf = tuple[str, int]
_Reader = Callable[[Iterable[tuple]], dict]


def _ends(
    run: Run, question: str
) -> dict[_Leaf, tuple[tuple[str, ...], tuple[str, ...]]]:
    from netlab_model import ask

    model = run.model
    assert model is not None
    request, nodes = ask(model, question), model.nodes.addresses
    names = [model.demands.addresses[int(row)] for row in request.demands.rows]
    return {
        (names[leaf.demand], leaf.expansion): (
            tuple(nodes[node] for node in leaf.source),
            tuple(nodes[node] for node in leaf.destination),
        )
        for leaf in request.leaves
    }


_RUN_COLUMNS = 240
"""The equal parts of a run whose greatest losses give the shape of its course."""


def _exact(at: str) -> Fraction:
    try:
        return read_fraction(at)
    except (ValueError, ZeroDivisionError) as error:
        raise ValueError(
            f"Write before, after or an exact time such as 12 or 1/3, not {at!r}"
        ) from error


def _check_page(query: object, limit: object) -> None:
    if type(limit) is not int or not 1 <= limit <= _FLOWS:
        raise ValueError(f"limit must be a whole number from 1 to {_FLOWS}")
    if not isinstance(query, str):
        raise ValueError("query must be text")


def _named_by(query: str, leaf: Sequence, called: PlaceNames) -> bool:
    """Whether the name and the ends of a demand together have all the words."""
    if not query:
        return True
    ends = map(called.searched, (*leaf[2], *leaf[3]))
    said = " ".join((leaf[0].casefold(), *ends))
    return all(word in said for word in query.casefold().split())


def _number(amount: Fraction | int) -> float:
    return float(amount)


def _loss_at(run: TimeRun, at: Fraction) -> Loss | None:
    rows = run.traffic or ()
    place = bisect_right(rows, at, key=lambda row: row.start.amount) - 1
    if place < 0 or at >= rows[place].end.amount:
        return None
    row = rows[place]
    lost = sum((one.amount for one in row.loss.values()), Fraction(0))
    return Loss(row.offered.amount, lost, row.excused.amount)


def _loss_before(run: TimeRun, end: Fraction) -> Loss | None:
    """What a run loses in the last moment before a time."""
    rows = run.traffic or ()
    place = bisect_left(rows, end, key=lambda row: row.start.amount) - 1
    return None if place < 0 else _loss_at(run, rows[place].start.amount)


def _held(run: TimeRun, end: Fraction) -> str | None:
    """What a run without failures still has before a time: outages, works or both."""
    found = {
        "outages" if event["kind"] in _FAILURE_EVENTS else "works"
        for event in run.events
        if event["instant"].amount < end
        and (event["kind"] in _FAILURE_EVENTS or "task" in event["element"])
    }
    return "_".join(sorted(found)) or None


class _Part(NamedTuple):
    """One part of a run between its events."""

    start: Fraction
    settled: Fraction | None
    events: tuple[int, ...]
    of: ConvergencePeriod | ConvergenceSpan

    def followed(self, whole: Followed) -> Followed:
        if isinstance(self.of, ConvergenceSpan):
            return replace(whole, span=self.of)
        return replace(whole, period=self.of)


def _parts(followed: Followed) -> list[_Part]:
    """The parts of a run between its events, in the order of time."""
    if followed.spans:
        return [
            _Part(one.start, one.settled, one.events, one) for one in followed.spans
        ]
    return [
        _Part(
            one.start.amount,
            None if one.settled is None else one.settled.amount,
            one.events,
            one,
        )
        for one in followed.run.convergence_periods or ()
    ]


def _changed(run: TimeRun) -> set[Fraction]:
    """Every instant at which a recorded rate changes.

    Demands or links can change while the traffic of the whole network stays the same.
    """
    from netlab_model import read_fraction

    found = {
        bound.amount
        for row in (*(run.delivery or ()), *(run.fullest or ()))
        for bound in row.interval
    }
    loads = run.loads
    if loads.status != "observed":
        return found
    # Many directions share their few instants, so each is read once.
    written = {
        bound
        for place in loads._source.positions.values()
        for start, end, *_ in loads._series(place)
        for bound in (start, end)
    }
    found |= {read_fraction(bound) for bound in written}
    for row in loads.loss or ():
        found |= {bound.amount for interval, _ in row.intervals for bound in interval}
    return found


class Course:
    """A followed run, or its part around one event, kept while a person looks at it."""

    def __init__(
        self,
        run: Run,
        followed: Followed,
        topology: Topology,
        *,
        found_at_rest: bool = True,
    ) -> None:
        self.run, self.followed, self.topology = run, followed, topology
        # Whether the event of this part came some time after the routes were at rest.
        self.found_at_rest = found_at_rest
        self.timed = followed.run
        self.unit = self.timed.time_unit
        self.recovery: Recovery | None = self.timed.recovery
        self.moments = Moments(run, followed.question, self.timed)
        self.ends = _ends(run, followed.question)
        self.start, self.end = followed.start, followed.end
        self.changes = () if self.recovery is None else self.recovery.changes
        first, last = (bound.amount for bound in self.timed.covered)
        found = _changed(self.timed)
        found |= {step.start for step in followed.steps}
        found |= {change.instant.amount for change in self.changes}
        # An event can change nothing, as the end of an outage of what failed for good.
        found |= {first, self.start}
        whole = sorted(at for at in found if first <= at < last)
        self.instants = [at for at in whole if self.start <= at < self.end]
        # The state in which the event found the network, unless the run begins with it.
        self.before = next((at for at in reversed(whole) if at < self.start), None)
        self._far = {(link, a): b for link, a, b in topology.wires} | {
            (link, b): a for link, a, b in topology.wires
        }

    @cached_property
    def labels(self) -> dict[_Leaf, str]:
        """What tells demands with the same ends apart."""
        return demand_labels(self.ends)

    @property
    def has_after(self) -> bool:
        """Whether any time is left after convergence."""
        return self.followed.has_after and bool(self.instants)

    def _to(self, link: str, node: str, stated: str | None) -> str:
        return self._far[link, node] if stated is None else stated

    def state(self, at: Fraction) -> Fraction:
        """The last instant at which anything changed, up to this one."""
        place = bisect_right(self.instants, at) - 1
        if place < 0 or at >= self.end:
            raise ValueError(
                f"Choose a time from {fraction_text(self.start)} to "
                f"{fraction_text(self.end)} {self.unit}"
            )
        return self.instants[place]

    # Flows ------------------------------------------------------------------------

    def loss(self, at: Fraction) -> Loss | None:
        """What the whole network loses at one instant of the run, if it was recorded."""
        return _loss_at(self.timed, at)

    def _cause_of(self, start: Fraction) -> Fraction:
        """The event of this part that began a loss at ``start``."""
        events = self.timed.events
        at = [event["instant"].amount for event in events]
        if start not in at:
            # A loss can also begin when a route changes, long after its event.
            begun = [
                at[change.event]
                for change in self.changes
                if change.instant.amount == start and change.event is not None
            ]
            if begun:
                return max(self.start, min(begun))
        return max(
            (one for one in at if self.start <= one <= start), default=self.start
        )

    def _losses(self) -> dict[_Leaf, tuple[Fraction, Fraction, Fraction]]:
        """Each leaf that lost traffic.

        That is the end of its last loss of the route, all it lost, and the longest time
        that it had no route, each time from the event that took the route.
        """
        lost_route: defaultdict[_Leaf, list[list[Fraction]]] = defaultdict(list)
        found: dict[_Leaf, tuple[Fraction, Fraction]] = {}
        for row in self.timed.delivery or ():
            start, end = (bound.amount for bound in row.interval)
            start, end = max(start, self.start), min(end, self.end)
            lost = sum((one.amount for one in row.loss.values()), Fraction(0))
            if not lost or start >= end:
                continue
            leaf = row.demand, row.expansion
            last, volume = found.get(leaf, (self.start, Fraction(0)))
            if any(one.amount for why, one in row.loss.items() if why != _FULL):
                last = max(last, end)
                lost_route[leaf].append([start, end])
            found[leaf] = last, volume + lost * (end - start)
        longest: dict[_Leaf, Fraction] = {}
        for leaf, spans in lost_route.items():
            joined: list[list[Fraction]] = []
            for start, end in sorted(spans):
                if joined and start <= joined[-1][1]:
                    joined[-1][1] = max(joined[-1][1], end)
                else:
                    joined.append([start, end])
            longest[leaf] = max(end - self._cause_of(start) for start, end in joined)
        return {
            leaf: (last, volume, longest.get(leaf, Fraction(0)))
            for leaf, (last, volume) in found.items()
        }

    def flows(self) -> dict | None:
        """When each demand had its route again. None if the run did not keep it."""
        if self.timed.delivery is None:
            return None
        losses = self._losses()
        leaves = self.ends if len(self.ends) <= _FLOWS else losses
        rows = sorted(leaves, key=lambda leaf: self._flow_order(losses, leaf))[:_FLOWS]
        after = self.has_after
        gap = self.followed.unsettled
        view = []
        for leaf in rows:
            last, volume, longest = losses.get(
                leaf, (self.start, Fraction(0), Fraction(0))
            )
            sources, destinations = self.ends[leaf]
            view.append(
                {
                    "leaf": list(leaf),
                    "from": list(sources),
                    "to": list(destinations),
                    "label": self.labels.get(leaf),
                    "recovered": instant(last)
                    if self.start < last < self.end
                    else None,
                    "recovery_time": _number(longest)
                    if self.start < last < self.end
                    else None,
                    # The part can end before anybody knows how long the loss lasts.
                    "lasting": last == self.end and after,
                    "unknown": None
                    if last != self.end or after
                    else _reading_reason("interrupted")
                    if gap is None
                    else _gap_reason(gap.kind, gap.reason),
                    "volume": _number(volume),
                }
            )
        return {"rows": view, "total": len(self.ends), "losing": len(losses)}

    def _flow_order(
        self, losses: Mapping[_Leaf, tuple[Fraction, Fraction, Fraction]], leaf: _Leaf
    ) -> tuple[bool, Fraction, Fraction]:
        last, volume, longest = losses.get(leaf, (self.start, Fraction(), Fraction()))
        return last != self.end, -longest, -volume

    def events(self) -> dict:
        """Everything that happened in the whole run, in the order of time."""
        model = self.run.model
        assert model is not None
        found, _ = timeline_facts(self.timed, phase_reader(model))
        return {
            "rows": [
                {
                    "at": instant(read_fraction(one["instant"]["exact"])),
                    "text": one["text"],
                    **({"display": one["display"]} if "display" in one else {}),
                }
                for one in found[:_EVENTS]
            ],
            "total": len(found),
        }

    @staticmethod
    def _needed(walks: _Walks, leaf: _Leaf) -> list[RoutingChange]:
        """Restore one whole router at a time, keeping the physical state fixed."""
        used: dict[str, RoutingChange] = {}
        paths = walks.walk(leaf, used=used)
        if not used or any(path.outcome != "delivered" for path in paths):
            return []
        # A table not consulted on the new paths cannot affect their delivery.
        needed = [
            change
            for node, change in used.items()
            if any(
                path.outcome != "delivered"
                for path in walks.walk(leaf, without=frozenset({node}))
            )
        ]
        if needed or len(walks.nodes) == 1:
            return needed

        # Several changes may substitute for each other. Check the old paths
        # first: a repaired link alone can also have ended the loss.
        old: dict[str, RoutingChange] = {}
        before = walks.walk(leaf, without=walks.nodes, used=old)
        if all(path.outcome == "delivered" for path in before):
            return []
        # Prefer the first router whose update alone restores every branch.
        candidates: dict[str, RoutingChange] = {}
        for ways, changes in ((before, old), (paths, used)):
            for layer in zip_longest(*(path.nodes for path in ways)):
                for node in layer:
                    if node is None or node not in changes or node in candidates:
                        continue
                    candidates[node] = changes[node]
                    alone = walks.walk(leaf, without=walks.nodes - {node})
                    if all(path.outcome == "delivered" for path in alone):
                        return [changes[node]]
        return list(candidates.values())[:1]

    def last_updates(self) -> tuple[list[dict], bool]:
        """Last updates by router and time, and whether their demand counts overlap."""
        if self.recovery is None:
            return [], False
        times = {change.instant.amount for change in self.changes}
        ending: defaultdict[Fraction, list[_Leaf]] = defaultdict(list)
        for leaf, (last, _, _) in self._losses().items():
            sources, destinations = self.ends[leaf]
            if (
                self.start < last < self.recovery.covered[1].amount
                and last in times
                and len(sources) == len(destinations) == 1
            ):
                ending[last].append(leaf)

        groups: defaultdict[tuple[Fraction, str], list[_Leaf]] = defaultdict(list)
        caused = {}
        overlap = False
        for last, leaves in ending.items():
            walks = _Walks(self.recovery, Quantity(last, self.unit))
            for leaf in leaves:
                needed = self._needed(walks, leaf)
                overlap |= len(needed) > 1
                for change in needed:
                    key = last, change.node
                    groups[key].append(leaf)
                    caused.setdefault(key, change)
        ordered = sorted(groups, key=lambda key: (-key[0], -len(groups[key]), key[1]))
        return [
            {
                "at": instant(key[0]),
                "node": key[1],
                "flows": len(groups[key]),
                "leaf": list(groups[key][0]),
                "steps": self.steps(caused[key]),
            }
            for key in ordered
        ], overlap

    def last_change(self) -> dict | None:
        """The FIB update that ended the convergence, the first by name of several.

        ``to`` is its destination, or None if it wrote several routes, and ``others``
        counts the other nodes that ended at the same time. The record has only the
        routes to nodes with traffic. It is None if a route to another came last.
        """
        settled = self.followed.settled
        ending = sorted(
            (one for one in self.changes if one.instant.amount == settled),
            key=lambda one: one.node,
        )
        if not ending or settled == self.start:
            return None
        last = [one for one in ending if one.node == ending[0].node]
        to = {
            to
            for one in last
            for to in (*one.routes, *(to for _, to in dict(one.mesh_routes)))
        }
        return {
            "at": instant(last[0].instant.amount),
            "node": last[0].node,
            "to": next(iter(to)) if len(to) == 1 else None,
            "others": len({one.node for one in ending}) - 1,
        }

    def steps(self, change: RoutingChange) -> list[dict]:
        assert self.recovery is not None
        if change.controller is not None:
            return self._controller_steps(change)
        return [self._step(one) for one in self.recovery.chain(change.step)]

    def _controller_steps(self, change: RoutingChange) -> list[dict]:
        controller = change.controller
        assert controller is not None
        read, ready = controller.read.amount, controller.ready.amount
        stages: list[tuple[str, str | None, Fraction, Fraction]] = []
        if controller.events is not None:
            stages.append(("controller_read", None, controller.events[1].amount, read))
        stages.extend(
            (
                ("controller", None, read, ready),
                ("tunnel_installation", change.node, ready, change.instant.amount),
            )
        )

        return [
            {
                "kind": kind,
                "node": node,
                "to": None,
                "link": None,
                "start": _number(start),
                "end": _number(end),
                "duration": _number(end - start),
            }
            for kind, node, begin, finish in stages
            if (start := max(self.start, begin)) < (end := min(self.end, finish))
        ]

    @staticmethod
    def _step(step: RecoveryStep) -> dict:
        return {
            "kind": step.kind,
            "node": step.node,
            "to": step.to,
            "link": step.link,
            "start": _number(step.start.amount),
            "end": _number(step.end.amount),
            "duration": _number(step.end.amount - step.start.amount),
        }

    # Routes -----------------------------------------------------------------------

    def paths(self, leaf: _Leaf, at: Fraction) -> tuple[RecoveryPath, ...]:
        assert self.recovery is not None
        return self.recovery.walk(leaf, Quantity(at, self.unit))

    def path_view(
        self, leaf: _Leaf, at: Fraction, old: Iterable[RecoveryPath] = ()
    ) -> dict:
        """The ways of one leaf at an instant, and the links of its old ways."""
        found = self.paths(leaf, at)
        kinds: dict[tuple[str, str, str], str] = {}
        rank = {"now": 0, "loop": 1, "blackhole": 2}

        def add(link: str, a: str, b: str, kind: str) -> None:
            key = link, a, b
            if key not in kinds or rank[kind] > rank[kinds[key]]:
                kinds[key] = kind

        for path in found:
            last = path.nodes[-1]
            turn = path.nodes.index(last) if path.outcome == "loop" else len(path.links)
            for i, (link, a) in enumerate(zip(path.links, path.nodes, strict=False)):
                whole = i + 1 < len(path.nodes)
                to = path.nodes[i + 1] if whole else self._to(link, a, None)
                add(link, a, to, "loop" if i >= turn else "now")
            if path.outcome == "blackhole" and path.links:
                a = last if len(path.links) == len(path.nodes) else path.nodes[-2]
                add(path.links[-1], a, self._to(path.links[-1], a, None), "blackhole")
        steps = [self._crossing(*key, kind) for key, kind in kinds.items()]
        steps += [
            self._crossing(link, a, b, "old")
            for link, a, b in dict.fromkeys(
                way
                for path in old
                for way in zip(path.links, path.nodes, path.nodes[1:], strict=False)
            )
            if (link, a, b) not in kinds
        ]
        ordered = sorted(found, key=lambda path: (-path.share, path.nodes))
        return {
            "leaf": list(leaf),
            "from": self.ends[leaf][0][0],
            "to": self.ends[leaf][1][0],
            "label": self.labels.get(leaf),
            "steps": steps,
            "ways": [
                {
                    "nodes": list(path.nodes),
                    "links": list(path.links),
                    "share": _number(path.share),
                    "outcome": path.outcome,
                }
                for path in ordered[:_PATHS]
            ],
            "ways_total": len(found),
        }

    def _crossing(self, link: str, a: str, b: str, kind: str) -> dict:
        wire = link, a, b
        if wire not in self.topology.wires:
            wire = link, b, a
        return {"wire": list(wire), "from": a, "to": b, "kind": kind}

    @cached_property
    def _continuation_changes(self) -> set[Fraction]:
        assert self.recovery is not None
        installed = {
            node: table[node].tunnel_continuations
            for node, table in self.recovery.initial.items()
            if node in table and table[node].tunnel_continuations
        }
        found = set()
        for change in self.changes:
            local = change.routes.get(change.node)
            if local is not None and local.tunnel_continuations != installed.get(
                change.node, ()
            ):
                installed[change.node] = local.tunnel_continuations
                if self.start <= change.instant.amount < self.end:
                    found.add(change.instant.amount)
        return found

    def path_changes(self, leaf: _Leaf) -> list[dict]:
        """The instants at which the ways of one leaf change, each with the first way."""
        assert self.recovery is not None
        _, (destination, *_) = self.ends[leaf]
        times = (
            {self.start}
            | self._continuation_changes
            | {
                change.instant.amount
                for change in self.changes
                if self.start <= change.instant.amount < self.end
                and (
                    destination in change.routes
                    or any(to == destination for _, to in change.mesh_routes)
                )
            }
        )
        told: list[dict] = []
        last = None
        for at in sorted(times)[:_UPDATES]:
            found = sorted(
                self.paths(leaf, at), key=lambda one: (-one.share, one.nodes)
            )
            said = [(one.nodes, one.links, one.share, one.outcome) for one in found]
            if said == last:
                continue
            last = said
            told.append(
                {
                    "at": instant(at),
                    "nodes": list(found[0].nodes),
                    "outcome": found[0].outcome,
                    "ways": len(found),
                }
            )
        return told

    def _hops(self, node: str, route: Route | None) -> dict:
        if route is None:
            return {"local": False, "hops": [], "tunnels": []}
        return {
            "local": route.protocol == "local",
            "hops": [
                {"to": self._to(hop.link, node, hop.to), "link": hop.link}
                for hop in route.next_hops
            ],
            "tunnels": [
                {"to": one.tail, "links": list(one.links), "lsps": len(one.lsps)}
                for one in route.tunnels
            ],
        }

    def fib(self, node: str, at: Fraction) -> dict:
        """The routes of a node at an instant, each with what it was and its next change.

        What a route was is that before the event, and at the start of the run if the
        run begins with it. ``total`` and ``changed`` count the routes, also that of the
        node to itself. It needs no tunnel there, so its meshes have none.
        """
        assert self.recovery is not None
        known = self.recovery
        first: dict[tuple[str | None, str], Route] = {
            (None, to): route for to, route in known.initial.get(node, {}).items()
        }
        first |= dict(known.initial_mesh.get(node, {}))
        held, following = dict(first), {}
        since = self.start if self.before is None else self.before
        for change in known.changes:
            if change.node != node:
                continue
            routes = {(None, to): one for to, one in change.routes.items()}
            for key, route in (routes | dict(change.mesh_routes)).items():
                if change.instant.amount <= at:
                    held[key] = route
                    if self.before is not None and change.instant.amount <= since:
                        first[key] = route
                elif change.instant.amount < self.end:
                    following.setdefault(key, change.instant.amount)
        rows = []
        for mesh, to in sorted(
            {*held, *following}, key=lambda key: (key[1], key[0] or "")
        ):
            if mesh is not None and to == node:
                continue
            key = mesh, to
            now, was = held.get(key), first.get(key)
            shown, old = self._hops(node, now), self._hops(node, was)
            rows.append(
                {
                    "to": to,
                    "mesh": mesh,
                    "protocol": None if now is None else now.protocol,
                    **shown,
                    "was": old if old != shown else None,
                    "next": instant(following[key]) if key in following else None,
                }
            )
        visible = rows[:_ROUTES]
        destinations = {row["to"] for row in visible}
        demands: dict[str, dict] = {}
        for leaf, (sources, ends) in self.ends.items():
            if sources != (node,) or len(ends) != 1 or ends[0] not in destinations:
                continue
            choices = demands.setdefault(ends[0], {"leaves": [], "total": 0})
            choices["total"] += 1
            if len(choices["leaves"]) < _LOSING:
                choices["leaves"].append(list(leaf))
        return {
            "node": node,
            "asn": self._asn(node),
            "rows": visible,
            "total": len(rows),
            "changed": sum(row["was"] is not None for row in rows),
            "demands": demands,
        }

    def _asn(self, node: str) -> int | None:
        """The AS of a node, or None if the model does not state it."""
        model = self.run.model
        assert model is not None
        table = model.nodes
        effective = table.get_effective("asn")
        asn = effective.value if effective else table.get_column("asn")
        if asn is None:
            return None
        row = table.addresses.index(node)
        return cast(int, asn.value_at(row)) if asn.state[row] == State.STATED else None

    def updates(self, node: str | None = None) -> dict:
        """The FIB updates of one node, or of all, in the order of time.

        The destinations of an update that change from the same next hops to the same
        next hops stand together.
        """
        assert self.recovery is not None
        known = self.recovery
        total = sum(
            node in (None, change.node)
            and self.start <= change.instant.amount < self.end
            for change in known.changes
        )
        rows: list[dict] = []
        held: dict[str, dict[tuple[str | None, str], Route]] = {}
        for change in known.changes:
            if len(rows) == min(total, _UPDATES):
                break
            here = change.node
            if node not in (None, here):
                continue
            if here not in held:
                first = known.initial.get(here, {})
                held[here] = {(None, to): route for to, route in first.items()}
                held[here] |= dict(known.initial_mesh.get(here, {}))
            routes = {(None, to): route for to, route in change.routes.items()}
            routes |= dict(change.mesh_routes)
            if change.instant.amount >= self.start:
                hops: dict[str, dict] = {}
                for key, route in routes.items():
                    was, now = (
                        self._hops(here, held[here].get(key)),
                        self._hops(here, route),
                    )
                    row = hops.setdefault(
                        repr((was, now)),
                        {"was": was, "now": now, "to": [], "routes": 0},
                    )
                    row["routes"] += 1
                    if len(row["to"]) < 8:
                        row["to"].append(key[1])
                rows.append(
                    {
                        "at": instant(change.instant.amount),
                        "node": here,
                        "routes": len(routes),
                        "changes": list(hops.values()),
                    }
                )
            held[here] |= routes
        return {"rows": rows, "total": total}

    # Loads ------------------------------------------------------------------------

    def loads(self, at: Fraction) -> dict[tuple[str, str, str], tuple] | None:
        loads = self.timed.loads
        if loads.status != "observed":
            return None
        return {
            key: (reading.value.amount, reading.capacity.amount)
            for key in loads._source.positions
            if (reading := loads.at(*key, at)).value is not None
            and reading.capacity is not None
        }

    def fullest_at(self, at: Fraction) -> tuple[Fullest | None, PartReading | None]:
        """The fullest link direction at an instant, and the share it has in use.

        The share is None if no link has any capacity then. A run that recorded only the
        loads of all directions has it in them.
        """
        if self.timed.fullest is not None:
            # The end of the run belongs to its last interval.
            found = next(
                row.fullest
                for row in reversed(self.timed.fullest)
                if row.interval[0].amount <= at
            )
        else:
            loads = self.loads(at)
            if loads is None or not self._far.keys() <= {key[:2] for key in loads}:
                return None, PartReading(
                    None, ReadingGap("not_recorded", NEEDS_FULLEST)
                )
            found = self._fullest_of(loads)
        return found, None if found is None else PartReading(found.share)

    def _fullest_of(
        self, loads: Mapping[tuple[str, str, str], tuple]
    ) -> Fullest | None:
        from netlab_model import address_order

        shares = {
            key: Fraction(load) / capacity
            for key, (load, capacity) in loads.items()
            if capacity
        }
        if not shares:
            return None
        most = max(shares.values())
        tied = [key for key, share in shares.items() if share == most]
        first = min(tied, key=lambda key: tuple(map(address_order, key)))
        load, capacity = (Quantity(one, self.timed.rate_unit) for one in loads[first])
        return Fullest(first, load, capacity, most, len(tied) - 1)

    def fullest_after(self) -> tuple[Fullest | None, PartReading | None]:
        """The same at the end, after routes have stopped changing."""
        if self.has_after:
            return self.fullest_at(self.instants[-1])
        gap = self.followed.unsettled or ReadingGap("no_time")
        return None, PartReading(None, gap)

    def places(self, at: Fraction) -> list[dict] | None:
        """Where traffic is lost at an instant, and why, the greatest loss first."""
        rows = self.timed.loads.loss
        if rows is None:
            return None
        totals: defaultdict[tuple, Fraction] = defaultdict(Fraction)
        for row in rows:
            for (start, end), rate in row.intervals:
                if start.amount <= at < end.amount:
                    totals[row.side, row.place, row.cause] += rate.amount
        return [
            {
                **(
                    {"node": place}
                    if isinstance(place, str)
                    else direction_view(place, self.topology)
                ),
                "side": side,
                "cause": cause,
                "lost": _number(rate),
            }
            for (side, place, cause), rate in sorted(
                totals.items(), key=lambda one: (-one[1], str(one[0]))
            )[:_LOSING]
            if rate
        ]


@dataclass(frozen=True)
class Reference:
    """What a case is compared with: the same network at the same moment without it.

    It is the run without failures (``control``), which has the outages and works of the
    question too, the state that an event found (``before``), or a placement (``static``).
    """

    kind: str
    course: Course | None = None
    calm: Course | None = None
    healthy: Failure | None = None
    works: bool = False
    """Whether planned work holds in the placement without failures."""

    @property
    def name(self) -> str:
        """The kind, or what else happens in the run without failures by then."""
        if self.calm is None:
            return "works" if self.works else self.kind
        assert self.course is not None
        return _held(self.calm.timed, self.course.end) or self.kind

    @property
    def last(self) -> Fraction | None:
        """The last time of this part at which either network changed.

        If the reference is not known up to the end, that is where it stops being known.
        """
        if self.course is None:
            return None
        known, why = self.until
        if why is not None:
            return known
        found = [*self.course.instants, *(self.calm.instants if self.calm else ())]
        return max(at for at in found if at < self.course.end)

    @cached_property
    def until(self) -> tuple[Fraction, str | None]:
        """Up to when it is known, and why not up to the end of this part.

        The state that an event found stands for the network without the event only as
        long as nothing else changes, neither the network nor what the demands offer.
        """
        assert self.course is not None
        start, end = self.course.start, self.course.end
        if self.calm is not None:
            if self.calm.timed.traffic is None:
                return start, "not_recorded"
            covered = self.calm.timed.covered[1].amount
            return (end, None) if covered >= end else (covered, "not_reached")
        if not self.course.found_at_rest:
            return start, "not_at_rest"
        events = self.course.timed.events
        others = [
            events[place]["instant"].amount for place in self.course.followed.events
        ]
        changes = [at for at in others if at > start]
        changes += [
            at
            for event in events
            if event["kind"] == "demand_change"
            and start <= (at := event["instant"].amount) < end
        ]
        return (min(changes), "changed") if changes else (end, None)

    def loss(self, at: Fraction | None) -> Loss | None:
        if self.healthy is not None:
            return self.healthy.static
        assert self.course is not None and at is not None
        if at >= self.until[0]:
            return None
        if self.calm is not None:
            return self.calm.loss(at)
        assert self.course.before is not None
        return self.course.loss(self.course.before)

    def leaves(self, at: Fraction | None) -> dict[_Leaf, Fraction]:
        """What each leaf delivers at that moment."""
        if self.healthy is not None:
            if self.healthy.case is None or self.healthy.refusal is not None:
                return {}
            return {
                (leaf.demand, leaf.expansion): leaf.delivered.amount
                for leaf in self.healthy.leaves
            }
        assert self.course is not None and at is not None
        if at >= self.until[0]:
            return {}
        moments, when = self.course.moments, self.course.before
        if self.calm is not None:
            moments, when = self.calm.moments, at
        assert when is not None
        return {
            (row.demand, row.expansion): row.delivered.amount
            for row in moments.at(when).rows
        }

    def view(self) -> dict:
        until = None
        if self.course is None:
            loss, course = self.loss(None), []
        else:
            unproven = self.course.followed.unproven is not None
            loss = None if unproven else self.loss(self.last)
            known, why = self.until
            if why is not None:
                until = {"at": _number(known), "kind": why}
            cuts = {self.course.start, *self.course.instants, known}
            if self.calm is not None:
                cuts |= set(self.calm.instants)
            inside = sorted(
                at for at in cuts if self.course.start <= at < self.course.end
            )
            course = []
            for start, end in pairwise([*inside, self.course.end]):
                if (one := self.loss(start)) is None:
                    continue
                share = _number(one.share)
                if (
                    course
                    and course[-1]["share"] == share
                    and course[-1]["end"] == _number(start)
                ):
                    course[-1]["end"] = _number(end)
                else:
                    course.append(
                        {"start": _number(start), "end": _number(end), "share": share}
                    )
        return {
            "kind": self.name,
            "loss": None if loss is None else loss.view(),
            "reading": None if loss is None else reading_view(loss.reading),
            "course": course,
            "until": until,
        }


def record_source(run: Run) -> dict:
    """The file and the row of a study that a record answers."""
    files = run.input_files
    return {"path": files[0]["path"] if files else None, "row": run.row}


class Failures:
    """All failures of one record, read once and answered in parts of limited size."""

    def __init__(self, run: Run, topology: Topology) -> None:
        self.run, self.topology = run, topology
        self.lists = gather(run)
        self._ordered: dict[FailureList, dict] = {}
        self._steady: dict[str, bool] = {}
        """Whether no demand of a question over time changes with time."""
        self._courses: dict[tuple, Course] = {}
        self._loads: tuple[Case, dict] | None = None
        self._answers: dict[str, dict] = {}
        self._largest: dict[tuple[str, int, bool], FailureList | None] = {}
        self._shares: dict[str, Callable[[Mapping], Fraction] | None] = {}
        self._groups: FailureGroups | None = None
        self._asks: dict[str, bool] = {}

    @cached_property
    def called(self) -> PlaceNames:
        """The names of nodes and places, by which a search finds them too."""
        return PlaceNames(self.topology)

    def _list(self, question: object, study: object) -> FailureList:
        for listed in self.lists:
            if listed.question == question and listed.study == study:
                return listed
        raise self._missing(question)

    def _missing(self, question: object) -> ValueError:
        """Why there is no list: the question has no failures, or not at this address."""
        listed = any(
            question == one.question
            or any(
                question == each.question
                for failure in one.failures
                for each in failure.runs
            )
            for one in self.lists
        )
        if listed or not isinstance(question, str) or question not in tuple(self.run):
            return ValueError("Unknown list of failures")
        said = messages(self.run[question])
        return ValueError("\n".join(said) or f"{question} has no failures")

    def _find(
        self, question: object, study: object, case: object, run: object
    ) -> tuple[FailureList, Failure]:
        """A failure by its static case, or by the run that followed it.

        Without either, the first failure of the question, or why it has none. Of a
        ``max_scale`` question it is the network without failures at the largest scale.
        """
        if case is not None and run is not None:
            raise ValueError("Name either a case or a run")
        if run is None:
            if isinstance(question, str) and type(study) is int:
                addressed = case is not None
                key = question, study, addressed
                if key not in self._largest:
                    self._largest[key] = largest_scale(
                        self.run, question, study, addressed=addressed
                    )
                if (listed := self._largest[key]) is not None:
                    if case is not None:
                        return listed, listed.at(cast(int, case))
                    assert listed.healthy is not None
                    return listed, listed.healthy
            if case is not None:
                listed = self._list(question, study)
                return listed, listed.at(cast(int, case))
            return self._first(question, study)
        if (match := self._run_match(question, study, run)) is not None:
            listed, one, each = match
            return listed, one.answered_by(each)
        raise ValueError(f"{question}: study {study} has no run {run}")

    def _run_match(
        self, question: object, study: object, run: object
    ) -> tuple[FailureList, Failure, Followed] | None:
        for listed in following(self.lists, question, study):
            for one in listed.failures:
                for each in one.runs:
                    if (each.question, each.study, each.position) == (
                        question,
                        study,
                        run,
                    ):
                        return listed, one, each
        return None

    def run_list(self, question: str, study: int, run: int) -> dict | None:
        """The address of the list that opens this run as a Case, if listed."""
        if (match := self._run_match(question, study, run)) is None:
            return None
        listed, _, _ = match
        return {"question": listed.question, "study": listed.study}

    def _first(self, question: object, study: object) -> tuple[FailureList, Failure]:
        for listed in following(self.lists, question, study):
            self._named(listed)
            for one in listed.rows:
                if (listed.question, listed.study) == (question, study):
                    return listed, one
                if (found := self._in_question(one, question, study)) is not None:
                    return listed, found
        raise self._missing(question)

    @staticmethod
    def _in_question(one: Failure, question: object, study: object) -> Failure | None:
        """A failure as the first run of a question over time has it."""
        for each in one.runs:
            if (each.question, each.study) == (question, study):
                return one.answered_by(each)
        return None

    def _beside(self, one: Failure, other: Failure) -> Failure:
        """Another failure of the list, by its run of the same question if one was named."""
        if not one.by_run or one.timed is None:
            return other
        named = one.timed.question, one.timed.study
        return self._in_question(other, *named) or other

    def _course(
        self, failure: Failure | None, at: str | None = None, *, whole: bool = False
    ) -> Course | None:
        """The run of a failure. Of a run with several events, the part around a time.

        Without its route changes, a run is one whole until a time is named.
        """
        if failure is None or failure.timed is None:
            return None
        followed = failure.timed
        if failure.case is not None and followed.start == followed.end:
            # The run stopped before it covered any time, and the placement answers.
            return None
        named = None if at in (None, "before", "after") else _exact(at)
        parts = _parts(followed)
        place = None
        if len(parts) > 1 and not whole and (named is not None or not followed.spans):
            when = named
            if when is None:
                when = next((one for one in parts if one.events), parts[0]).start
            place = max(
                (i for i, one in enumerate(parts) if one.start <= when), default=0
            )
        key = followed.question, followed.study, followed.position, place
        if key not in self._courses:
            while len(self._courses) >= 4:
                self._courses.pop(next(iter(self._courses)))
            part, at_rest = followed, True
            if place is not None:
                part = parts[place].followed(followed)
                if place:
                    settled = parts[place - 1].settled
                    at_rest = settled is not None and settled < part.start
            self._courses[key] = Course(
                self.run, part, self.topology, found_at_rest=at_rest
            )
        return self._courses[key]

    @cached_property
    def _parallel(self) -> frozenset[frozenset[str]]:
        return parallel_pairs(self.topology)

    def _filled_over(self, listed: FailureList) -> tuple[float | None, set[int]]:
        """The question's ``max_utilization``, and the cases that break it."""
        outcome = self.run[listed.question]
        limit = outcome._limits.get(("max_utilization", None))
        cases = {
            (case.study, case.state, case.index): one.position
            for one in listed.failures
            if (case := one.case) is not None
        }
        over = {
            cases.get((row["study"], row["state"], row["case"]))
            for row in (outcome.violations if limit is not None else ())
            if row["bound"] == "max_utilization"
        }
        return (
            None if limit is None else _number(Fraction(limit.limit)),
            {place for place in over if place is not None},
        )

    def _named(self, listed: FailureList) -> dict:
        """Name and order the rows once. The order gives a failure its rank."""
        if listed not in self._ordered:
            causes = {
                one.position: [
                    cause_view(cause, self.topology, self._parallel)
                    for cause in one.causes
                ]
                for one in listed.failures
            }
            names = {position: name_key(found) for position, found in causes.items()}
            losing = any(
                loss is not None and loss.lost
                for one in listed.rows
                for loss in (one.after, one.during, one.simulated)
            )
            limit, over = self._filled_over(listed)
            fullest = (
                {}
                if losing
                else {
                    one.position: found
                    and found
                    | {"over_limit": None if limit is None else one.position in over}
                    for one in listed.rows
                    for found in [fullest_view(case_fullest(one.case), self.topology)]
                }
            )

            def share(one: Failure) -> float:
                found = fullest.get(one.position)
                return -1 if found is None else found["share"]

            order(listed.rows, names, share if fullest else None)
            self._ordered[listed] = {
                "causes": causes,
                "fullest": fullest if any(fullest.values()) else None,
                "utilization_limit": limit,
                "has_losses": losing,
                "kind": kind_of([causes[one.position] for one in listed.rows])
                if listed.varies == "failure"
                else listed.varies,
            }
        return self._ordered[listed]

    # The list ---------------------------------------------------------------------

    def _answer(self, outcome: Outcome) -> dict:
        """The answer in words, those of each study apart. A search asks for it again."""
        if outcome.status != "answered":
            return {"text": [], "studies": []}
        if outcome.name not in self._answers:
            self._answers[outcome.name] = answer_text(outcome, {})
        return self._answers[outcome.name]

    def _question(self, name: str) -> dict:
        from ._bottleneck import case_scale_digits

        outcome = self.run[name]
        return {
            "name": name,
            "type": outcome.type,
            "status": outcome.status,
            "messages": messages(outcome),
            **self._answer(outcome),
            "broken": broken_limits(outcome) if outcome.status == "answered" else [],
            # The page of a case shows these without failures, by question and study.
            "scales": [
                {
                    "study": study.study,
                    "name": _study_label(study.name, ()).strip()
                    if study.name
                    else None,
                    "standing": calm_label(study.state) if study.state else None,
                    "factor": scale_quantity(scale, case_scale_digits(case)),
                    "fit": _fit(case),
                }
                for study, case, scale in largest_scales(name, outcome)
            ],
        }

    def _draw(self, listed: FailureList, one: Failure) -> dict | None:
        """The draw of the demand that a case is, and its traffic in means."""
        if one.demand_factors is None:
            return None
        if listed.question not in self._shares:
            self._shares[listed.question] = traffic_share(self._model, listed.question)
        share = self._shares[listed.question]
        return {
            "number": one.draw,
            "with_failures": listed.varies != "demand",
            "traffic": scale_quantity(share(one.demand_factors), _FACTOR_DIGITS)
            if one.draw is not None and share is not None
            else None,
        }

    @staticmethod
    def _factors(one: Failure) -> dict | None:
        """What each drawn demand offers in means, those furthest from it first."""
        if one.draw is None or one.demand_factors is None:
            return None
        factors = [(name, Fraction(said)) for name, said in one.demand_factors.items()]
        factors.sort(key=lambda row: -abs(row[1] - 1))
        return {
            "total": len(factors),
            "rows": [
                {"address": name, "factor": scale_quantity(factor, _FACTOR_DIGITS)}
                for name, factor in factors[:_FACTORS]
            ],
        }

    @staticmethod
    def _standing(listed: FailureList, one: Failure) -> str | None:
        """The maintenance or, as in a replayed table, what is down without a cause."""
        # A failure of what carries nothing merges with the case without failures.
        if listed.state and (one.healthy or not one.causes):
            return calm_label(listed.state)
        if one.causes:
            return None
        if one.healthy:
            return None
        if one.case is not None:
            names = _state_names(one.case)
        elif one.timed is not None and one.timed.one_state:
            names = _time_causes(one.timed.run)
        else:
            return None
        return _causes_text(names[:3], len(names[3:])) if names else None

    def _words(self, listed: FailureList, one: Failure, named: dict) -> str:
        """The words that find a case in its list, those of its title among them."""
        draw = "" if one.draw is None else f"draw {one.draw} "
        found = name_key(named["causes"][one.position]) or self._standing(listed, one)
        sets = self._sets(one)
        more = f" or {len(sets) - 1} more" if sets else ""
        return f"{draw}{found or 'no failure'}{more}".casefold()

    def _offers_as_placed(
        self, one: Failure, when: Fraction | None = None
    ) -> bool | None:
        """Whether the run of a failure offers what its placement does, at its end or then.

        A placement has the traffic of the moment at which the failure begins. None if
        only one of them answers, or if the run did not record what the demands offer.
        """
        if one.case is None or one.timed is None:
            return None
        question = one.timed.question
        if question not in self._steady:
            assert self.run.model is not None
            found = traffic_of(self.run.model, question)
            self._steady[question] = found is not None and found.at is None
        return self._steady[question] or one.timed.offers_as_first(when)

    def _case_name(
        self, listed: FailureList, one: Failure, named: dict | None = None
    ) -> dict:
        causes = (
            [cause_view(cause, self.topology, self._parallel) for cause in one.causes]
            if named is None
            else named["causes"][one.position]
        )
        return {
            "case": one.position,
            "causes": causes,
            "cause_sets": self._sets(one),
            "draw": self._draw(listed, one),
            "standing": self._standing(listed, one),
        }

    def _largest_with_case(
        self, listed: FailureList, rows: list[Failure], named: dict, name: str
    ) -> dict:
        """The greatest measured reading, with the first of the cases that supplied it."""
        found = combined(rows, [name])
        tied = (
            [
                one
                for one in rows
                if (part := one.part(name)) is not None and part.value == found.value
            ]
            if found.value
            else []
        )
        return {
            **found.view(),
            "at_case": (
                self._case_name(listed, tied[0], named) | {"tied": len(tied) - 1}
                if tied
                else None
            ),
        }

    def _row(self, listed: FailureList, one: Failure, named: dict) -> dict:
        from .views import json_value

        after, during, simulated = one.after, one.during, one.simulated
        timed, alike = one.timed, self._offers_as_placed(one)
        fullest = named["fullest"]
        names = ["after", "during", "simulated", "peak"]
        if fullest is not None:
            names.append("utilization")
        return {
            **self._case_name(listed, one, named),
            "failure": one.refusal,
            "after": None if after is None else after.view(),
            "during": None if during is None else during.view(),
            "simulated": None if simulated is None else simulated.view(),
            "readings": {
                name: reading_view(part)
                for name in names
                if (part := one.part(name)) is not None
            },
            # What is lost at the time of its last loss without the failure.
            "base": json_value(self._base(listed, one, "after")),
            "held": self._held_without(listed, one) if one.healthy else None,
            "loss_recorded": one.loss_recorded,
            # Whether the loss of a placement stands beside a run that ends with other
            # traffic. None if the run did not record what the demands offer.
            "traffic_changes": None
            if alike is None and one.case is not None and timed is not None
            else alike is False,
            "stretch": None if one.stretch is None else _number(one.stretch),
            # Each of its `cause_sets` is a run of its own, and all have to be there.
            "timed": one.simulated_whole,
            "timed_sets": {"timed": sum(one.sets.values()), "total": len(one.sets)}
            if len(one.sets) > 1
            else None,
            "settled": None
            if timed is None or timed.settled is None
            else _number(timed.settled),
            "fullest": None if fullest is None else fullest.get(one.position),
        }

    def _base(self, listed: FailureList, one: Failure, name: str) -> Fraction:
        """The share lost without the failure at the moment of one of its losses."""
        healthy, loss = listed.healthy, getattr(one, name)
        if healthy is None or loss is None:
            return Fraction(0)
        found = healthy.after
        if loss.start is not None and one.timed is not None:
            calm = self._in_question(healthy, one.timed.question, one.timed.study)
            if calm is not None and calm.timed is not None:
                run = calm.timed.run
                # The loss that stays is the one at the end of its interval.
                found = (
                    _loss_at(run, loss.start)
                    if name == "during"
                    else _loss_before(run, loss.end)
                )
        return Fraction(0) if found is None else found.share

    @staticmethod
    def _held_without(listed: FailureList, healthy: Failure) -> str | None:
        """The outages and works that a loss without failures comes from."""
        if healthy.static is not None or healthy.timed is None:
            return "works" if listed.state else None
        return _held(healthy.timed.run, healthy.timed.end)

    def _summary(self, listed: FailureList, named: dict) -> dict:
        from ._view_summary import placement_excused, timed_excused
        from .views import json_value

        view: dict[str, Any] = {}
        for name in ("after", "during", "simulated"):
            shares = [
                (cast(Fraction, part.value), self._base(listed, one, name), part.gap)
                for one in listed.rows
                if (part := one.part(name)) is not None and part.value is not None
            ]
            bases = {base for _, base, _ in shares}
            view[name] = {
                **self._largest_with_case(listed, listed.rows, named, name),
                "losing": sum(share > 0 for share, _, _ in shares),
                # What is lost without the failure, if that is the same for every row.
                "base": json_value(bases.pop()) if len(bases) == 1 else None,
                "higher": sum(share > base for share, base, _ in shares),
                # What a run lost until it stopped can still grow.
                "lower": sum(share < base for share, base, gap in shares if not gap),
            }
        view["simulated"]["differs"] = sum(
            one.simulated is not None
            and one.after is not None
            and one.simulated.share != one.after.share
            for one in listed.rows
        )
        timed = [one.timed for one in listed.rows if one.timed is not None]
        lasted = {one.convergence.value for one in timed}
        excused = None
        excused_amount = Fraction(0)
        excused_bound = "exact"
        excused_volume = None
        if listed.type in {"placement", "replay"}:
            study = self.run[listed.question].static_studies[listed.study]
            if (found := placement_excused(study)) is not None:
                case, excused_amount = found
                excused = listed.at(case.index)
                if any(one.weight > 0 and one.failure for one in study.judged_cases):
                    excused_bound = "at_least"
        elif listed.type == "loss_over_time":
            runs = self.run[listed.question].time_studies[listed.study].runs
            if (found_volume := timed_excused(runs)) is not None:
                run, volume, bound = found_volume
                excused_volume = {
                    "value": json_value(volume),
                    "bound": bound,
                    "at_case": self._case_name(
                        listed, listed.at(runs.index(run)), named
                    ),
                }
            best = (Fraction(0), 0)
            partial = False
            for one in listed.rows:
                if one.timed is None or one.timed.run.weight <= 0:
                    continue
                after = one.after
                partial |= after is None or not one.timed.run.complete
                if (
                    after is not None
                    and (rank := (after.excused, -one.position)) > best
                ):
                    best, excused = rank, one
            excused_amount = best[0]
            if excused is not None and partial:
                excused_bound = "at_least"
        # In the order of the rows, so that the first of equal shares is the page's first.
        filled = named["fullest"] or {}
        fullest = [found for one in listed.rows if (found := filled.get(one.position))]
        # The rows of a list are answers to one question, which kept the same for all.
        recorded = {one.recorded for one in timed}
        longest = max(
            (one for one in listed.rows if one.stretch is not None),
            key=lambda one: cast(Fraction, one.stretch),
            default=None,
        )
        return {
            **view,
            "peak": self._largest_with_case(listed, listed.rows, named, "peak"),
            "loss_recorded": all(recorded) if recorded else None,
            "stretch": None
            if longest is None
            else {
                "share": STRETCH_SHARE,
                "most": _number(cast(Fraction, longest.stretch)),
                **self._case_name(listed, longest, named),
            },
            "convergence": {
                **self._largest_with_case(listed, listed.rows, named, "convergence"),
                "same": len(lasted) == 1,
            }
            if timed
            else None,
            "excused": _number(excused_amount),
            "excused_bound": excused_bound,
            "excused_volume": excused_volume,
            "excused_case": self._case_name(listed, excused, named)
            if excused
            else None,
            "fullest": max(fullest, key=lambda one: one["share"], default=None),
            "utilization_limit": named["utilization_limit"],
            "utilization": None
            if named["has_losses"]
            else self._largest_with_case(listed, listed.rows, named, "utilization"),
        }

    def _apart(self, lists: Sequence[FailureList]) -> dict[tuple[str, int], list[dict]]:
        """What tells a list from the others about the same kind of failure.

        That is what their questions ask differently, or else the name of the question.
        """
        found: dict[tuple[str, int], list[dict]] = {}
        groups = defaultdict(list)
        for one in lists:
            kind = self._named(one)["kind"] if one.rows else "healthy"
            groups[kind, one.several_events].append(one)
        for group in groups.values():
            asked = [self._asked(one) if len(group) > 1 else {} for one in group]
            differ = [
                name
                for name in dict.fromkeys(name for one in asked for name in one)
                if len({(name in one, one.get(name)) for one in asked}) > 1
            ]
            said = [
                [{"label": name, "value": one[name]} for name in differ if name in one]
                for one in asked
            ]
            if len({str(one) for one in said}) < len(group):
                said = [
                    [
                        {"label": None, "value": one.question},
                        *([{"label": None, "value": one.name}] if one.name else []),
                    ]
                    for one in group
                ]
            for one, words in zip(group, said, strict=True):
                found[one.question, one.study] = words
        return found

    @cached_property
    def _document(self) -> dict:
        from netlab_model import model_document

        return model_document(self._model)

    @cached_property
    def _written(self) -> tuple[str, ...]:
        """The questions of the record in the order in which the file has them."""
        from ._question_choice import written_questions

        return written_questions(self.run)

    def _asked(self, listed: FailureList) -> dict[str, str | None]:
        """What shapes the loss of a list, in words: the fields of its question."""
        from .jobs import _plain

        def words(value: object) -> str:
            if isinstance(value, (int, float, Fraction)):
                return fraction_text(model_number(value))
            return value if isinstance(value, str) else json.dumps(_plain(value))

        found: dict[str, str | None] = {}
        if self.run.model is not None:
            table = self._model.questions
            row = table.row(listed.question)
            for name, label in _ASKED.items():
                if (value := stated(self._model, listed.question, name)) is not None:
                    unit = (
                        f" {self._model.units.effective_time}" if name == "at" else ""
                    )
                    found[label] = f"{words(value)}{unit}"
            selection = table.relation("demands")
            if (place := int(selection.places[row])) >= 0:
                written: Any = [self._document] * len(selection.pool[place])
                for i, one in enumerate(selection.pool[place]):
                    for key in self._model.place(one).key_path:
                        at = key.position if isinstance(key, Index) else key
                        written[i] = written[i][at]
                found["Demands"] = ", ".join(map(words, written))
        if listed.type == "loss_over_time":
            found["Over time"] = None
        if listed.name is not None:
            found["Failures"] = listed.name
        if listed.state:
            found["Maintenance"] = _study_label(None, listed.state).strip()
        return found

    @staticmethod
    def _time_course(listed: FailureList) -> dict | None:
        """A study whose results lead to a time axis."""
        timed = [one.timed for one in listed.rows if one.timed is not None]
        if (
            not timed
            and listed.healthy is not None
            and listed.healthy.timed is not None
        ):
            timed = [listed.healthy.timed]
        if listed.type != "loss_over_time" or not any(
            not one.one_state
            or one.run.tasks
            or one.run.health
            or one.run.campaigns
            or one.run.finish
            for one in timed
        ):
            return None
        return {
            "question": listed.question,
            "study": listed.study,
            "count": len(timed),
            "run": timed[0].position,
            "schedule": any(
                one.run.tasks
                or one.run.health
                or one.run.campaigns
                or one.run.finish
                or one.run.convergence_periods is None
                for one in timed
            ),
        }

    def _course_rows(self, listed: FailureList, limit: int, schedule: bool) -> dict:
        from ._screen_run import _period_readings, _periods
        from ._view_work import finish_view
        from .views import json_value

        followed = [one for one in listed.rows if one.timed is not None]
        if not followed and listed.healthy is not None and listed.healthy.timed:
            followed = [listed.healthy]
        measured = [
            (one, one.timed.run.lost) for one in followed if one.timed is not None
        ]
        measured.sort(
            key=lambda item: -item[1].amount if item[1] is not None else float("inf")
        )
        largest = measured[0][1]
        following = [
            quantity.amount for _, quantity in measured[1:6] if quantity is not None
        ]
        # A very large loss gets a broken bar, with room left for the rest.
        broken = bool(
            largest is not None
            and following
            and largest.amount > 5 * max(following) > 0
        )
        scale = (
            max(following) * 2
            if broken
            else largest.amount
            if largest is not None
            else 0
        )
        curves: dict[str, dict[int, PartReading]] = {"during": {}, "after": {}}
        if schedule and len(measured) > 1:
            for one, _ in measured:
                assert one.timed is not None
                run = one.timed.run
                traffic = run.traffic or ()
                recorded, periods = _periods(run, traffic)
                if recorded and traffic:
                    _period_readings(periods, traffic, traffic, run, run.gap)
                for phase, curve in curves.items():
                    shares = [
                        value
                        for period in periods
                        if (value := period.get(f"peak_{phase}")) is not None
                    ]
                    curve[one.position] = one.timed.over_periods(
                        shares, recorded, "no_time" if phase == "after" else "no_change"
                    )
        volumes = {
            one.position: PartReading(quantity, one.timed.run.gap)
            if quantity is not None
            else PartReading(None, ReadingGap("not_recorded", NEEDS_DELIVERY))
            for one, quantity in measured
            if one.timed is not None
        }
        return json_value(
            {
                "rows": [
                    {
                        "run": one.position,
                        "draw": self._draw(listed, one),
                        "lost": quantity,
                        "reading": reading_view(volumes[one.position]),
                        "readings": {
                            phase: reading_view(curve[one.position])
                            for phase, curve in curves.items()
                            if curve
                        },
                        "bar": min(Fraction(1), quantity.amount / scale)
                        if quantity is not None and scale
                        else Fraction(),
                        "broken": broken and index == 0,
                    }
                    for index, (one, quantity) in enumerate(measured[:limit])
                ],
                "lost": combine_readings("largest", volumes.values()).view(),
                "remaining": max(0, len(measured) - limit),
                "finish": finish_view(
                    self.run[listed.question].time_studies[listed.study]
                )
                if schedule
                else None,
                "curves": {
                    phase: {
                        **combine_readings("largest", curve.values()).view(),
                        "points": sorted(
                            (
                                {
                                    "run": run,
                                    "share": part.value,
                                    "reading": reading_view(part),
                                }
                                for run, part in curve.items()
                                if part.value is not None
                            ),
                            key=lambda point: cast(Fraction, point["share"]),
                            reverse=True,
                        ),
                    }
                    for phase, curve in curves.items()
                },
            }
        )

    def _chosen(self, question: str | None, study: int) -> FailureList | None:
        """The list asked for, or the first that lost traffic or has failures."""
        from ._question_choice import first_question

        if question is not None:
            return self._list(question, study)
        return first_question(
            [one for _, one in self._tabs() if one is not None],
            loses=lambda one: has_loss(one.failures),
            has_failures_or_works=lambda one: bool(one.rows),
        )

    def only_run(self, question: str | None = None, study: int = 0) -> dict | None:
        """The run that is all of a list, if the record has nothing to tell before it."""
        if self.run.warnings or self.run.issues:
            return None
        for name in self._written:
            outcome = self.run[name]
            if outcome.status != "answered" or broken_limits(outcome):
                return None
        listed = self._chosen(question, study)
        course = None if listed is None else self._time_course(listed)
        if course is None or course["count"] != 1:
            return None
        return {name: course[name] for name in ("question", "study", "run")}

    def results(
        self,
        *,
        question: str | None = None,
        study: int = 0,
        query: str = "",
        limit: int = 50,
        loss_orders: Mapping[tuple[str, int], Mapping[int, int]] | None = None,
    ) -> dict:
        """Every question of the record, and the failures of one list, worst first."""
        _check_page(query, limit)
        tabs = self._tabs()
        lists = [one for _, one in tabs if one is not None]
        listed = self._chosen(question, study)
        apart = self._apart(lists)
        view: dict[str, Any] = {
            "source": record_source(self.run),
            "warnings": [one["message"] for one in self.run.warnings],
            "issues": [
                issue.get("message") or issue["rule"] for issue in self.run.issues
            ],
            "questions": [self._question(name) for name in self._written],
            "tabs": [
                {"question": name, "study": None if one is None else one.study}
                for name, one in tabs
            ],
            "lists": [
                {
                    "question": one.question,
                    "study": one.study,
                    "name": one.name,
                    "type": one.type,
                    "kind": self._named(one)["kind"],
                    "failures": len(one.rows),
                    "runs": self._runs(one),
                    "time_questions": one.time_questions,
                    "several_events": one.several_events,
                    "units": {"rate": one.rate_unit, "time": one.time_unit},
                    "healthy": None
                    if one.healthy is None
                    else self._row(one, one.healthy, self._named(one)),
                    "summary": self._summary(one, self._named(one)),
                    "apart": apart[one.question, one.study],
                    "ask": {"question": one.question}
                    if self._all_to_follow(one)
                    else None,
                    "ask_runs": sum(
                        len(each.sets)
                        for other in lists
                        if other.question == one.question
                        for each in other.rows
                        if each.causes
                    )
                    if self._all_to_follow(one)
                    else None,
                }
                for one in lists
            ],
            "list": None,
        }
        if listed is None:
            return view
        if (course := self._time_course(listed)) is not None:
            view["course"] = course
            view["course_runs"] = self._course_rows(listed, limit, course["schedule"])
        order = (
            None
            if loss_orders is None
            else loss_orders.get((listed.question, listed.study))
        )
        view["list"] = self._page(listed, query, limit, order)
        return view

    def _page(
        self,
        listed: FailureList,
        query: str,
        limit: int,
        loss_order: Mapping[int, int] | None = None,
    ) -> dict:
        _check_page(query, limit)
        named = self._named(listed)
        # The number of a draw is whole, so that 1 does not also find 10.
        numbers = {int(found) for found in _DRAW.findall(query)}
        # A title joins its names with signs of its own, such as "Draw 2: B – D".
        words = [
            word
            for said in _DRAW.sub(" ", query).casefold().split()
            if (word := said.strip(_SIGNS))
        ]
        found = [
            one
            for one in listed.rows
            if (not numbers or {one.draw} == numbers)
            and all(word in self._words(listed, one, named) for word in words)
        ]
        if loss_order is not None:
            found.sort(key=lambda one: loss_order.get(one.position, len(loss_order)))
        return {
            "question": listed.question,
            "study": listed.study,
            "kind": named["kind"],
            "units": {"rate": listed.rate_unit, "time": listed.time_unit},
            "healthy": None
            if listed.healthy is None
            else self._row(listed, listed.healthy, named),
            "rows": [self._row(listed, one, named) for one in found[:limit]],
            "found": len(found),
            "rest": self._largest_with_case(listed, found[limit:], named, "peak")
            if len(found) > limit
            else None,
        }

    # One failure ------------------------------------------------------------------

    def failure(
        self,
        question: str,
        study: int = 0,
        *,
        case: int | None = None,
        run: int | None = None,
        at: str | None = None,
        failure_group: str | None = None,
        late: bool = False,
    ) -> dict:
        """One failure with its place in the list and what happened over time.

        Of a run with several events, ``at`` chooses the event. ``late`` solves a case
        again to find the demands that miss a limit of the delay.
        """
        listed, one = self._find(question, study, case, run)
        named = self._named(listed)
        rank = next(
            (i for i, row in enumerate(listed.rows) if row.position == one.position),
            None,
        )
        places = {
            "previous": None if not rank else rank - 1,
            "next": 0 if rank is None else rank + 1,
        }
        row = self._row(listed, one, named)
        followed = (
            None
            if one.case is None or one.simulated_whole
            else self._to_follow(listed, one)
        )
        course = self._course(one, at)
        # The fullest link of a case, of its placement or else after convergence.
        if one.case is not None:
            filled = self._filled(case_fullest(one.case), utilization(one.case))
        elif course is not None:
            filled = self._filled(*course.fullest_after())
        else:
            filled = self._filled(None, None)
        view = {
            **self._address(listed, one),
            "list": {"question": listed.question, "study": listed.study},
            "kind": named["kind"],
            "units": {"rate": listed.rate_unit, "time": listed.time_unit},
            "stretch_share": STRETCH_SHARE,
            "source": record_source(self.run),
            "ask": None
            if followed is None
            else {"question": listed.question, "causes": followed[1]},
            # Which of the `cause_sets` that is, if the case has several.
            "asked_set": None if followed is None else followed[0],
            "row": row | filled,
            "healthy": None
            if listed.healthy is None
            else self._row(listed, listed.healthy, named),
            "is_healthy": one.healthy,
            "limits": None
            if one.case is None or listed.type != "placement"
            else limits_view(
                self.run, self.run[listed.question], listed.study, one.case, late
            ),
            "scale": self._scale_of(listed, one),
            "rank": rank,
            "failures": len(listed.rows),
            "demand_factors": self._factors(one),
            "weight": self._weight(listed, one),
            "same_loss": self._same_loss(listed, one),
            "group": None
            if failure_group is None
            else self._group(listed, one, failure_group),
            **{
                name: self._address(listed, self._beside(one, listed.rows[place]))
                if place is not None and place < len(listed.rows)
                else None
                for name, place in places.items()
            },
            "time": None,
        }
        reference = self._reference(listed, one, course)
        view["reference"] = None if reference is None else reference.view()
        view["has_before"] = listed.type != "max_scale" and (
            listed.healthy is not None
            or (course is not None and course.before is not None)
        )
        # Without an earlier state, a draw has only the network at the mean demand beside it.
        view["before_mean_demand"] = (
            one.draw is not None
            and listed.healthy is not None
            and (course is None or course.before is None)
        )
        if course is not None:
            view["time"] = self._time_view(course, at) | {
                "static": self._static_twin(one, course)
            }
            part = course.followed
            if part.is_part:
                known = part.unproven is None
                after, during = (part.after, part.during) if known else (None, None)
                settled_reading = "simulated" if one.refusal is not None else "after"
                view["row"] |= {
                    settled_reading: None if after is None else after.view(),
                    "during": None if during is None else during.view(),
                    "settled": None
                    if part.settled is None
                    else _number(part.settled - part.start),
                    "causes": [
                        cause_view(cause, self.topology, self._parallel)
                        for cause in course.moments.at(course.start).causes
                    ],
                    "readings": {
                        **view["row"]["readings"],
                        settled_reading: reading_view(part.loss_after),
                        "during": reading_view(part.loss_during),
                    },
                }
            view["row"]["readings"]["convergence"] = reading_view(part.convergence)
        return view

    def _filled(self, found: Fullest | None, part: PartReading | None) -> dict:
        """The fullest link, and the share of its capacity in use or why it has none."""
        return {
            "fullest": fullest_view(found, self.topology),
            "utilization": None if part is None else reading_view(part),
        }

    @property
    def _model(self) -> Model:
        """The model of the record. A record that answers a question has one."""
        assert self.run.model is not None
        return self.run.model

    def _tabs(self) -> list[tuple[str, FailureList | None]]:
        """The lists, and the answered questions without one, in the order of the file.

        A list that joins several questions stands where the first of them is written.
        """
        order = {name: i for i, name in enumerate(self._written)}
        placed: list[tuple[tuple[int, int], str, FailureList | None]] = []
        listed = set()
        for one in self.lists:
            names = one.question, *one.time_questions
            listed.update(names)
            place = min(order[name] for name in names), order[one.question]
            placed.append((place, one.question, one))
        placed.extend(
            ((i, i), name, None)
            for name, i in order.items()
            if name not in listed and self.run[name].status == "answered"
        )
        return [(name, one) for _, name, one in sorted(placed, key=lambda one: one[0])]

    @staticmethod
    def _runs(listed: FailureList) -> dict[str, int]:
        """How many runs over time the failures of a list need, and how many there are.

        A case that several sets of causes lead to needs a run for each of them.
        """
        return {
            "timed": sum(
                sum(one.sets.values()) if one.sets else one.timed is not None
                for one in listed.rows
            ),
            "total": sum(len(one.sets) or 1 for one in listed.rows),
        }

    def _all_to_follow(self, listed: FailureList) -> bool:
        """Whether one question over time can follow all failures of a placement.

        Not if the list has the runs already.
        """
        from netlab_model import Refused

        from ._failure_over_time import check_placement

        if listed.type != "placement" or all(
            one.simulated_whole or not one.causes for one in listed.rows
        ):
            return False
        question = listed.question
        if question not in self._asks:
            causes = [
                cause
                for each in self.lists
                if each.question == question
                for one in each.failures
                for cause in one.causes
            ]
            try:
                check_placement(self._model, question, causes)
            except Refused:
                self._asks[question] = False
            else:
                self._asks[question] = True
        return self._asks[question]

    def _to_follow(
        self, listed: FailureList, one: Failure
    ) -> tuple[list[int] | None, tuple] | None:
        """What a question over time can follow: the likeliest set of causes without a run.

        The first part is the set by its places, or None if the failure has only one.
        ``failure_over_time`` makes the same check first. What else it refuses, such as
        a missing time, the person can put right, and it says so when it is asked.
        """
        from netlab_model import Refused

        from ._failure_over_time import check_placement, failure_members

        if one.healthy or not one.causes:
            return None
        try:
            check_placement(self._model, listed.question, ())
        except Refused:
            return None
        for places in self._sets(one) or [None]:
            causes = one.causes if places is None else [one.causes[i] for i in places]
            if one.sets.get((one.draw, cause_key(causes))):
                continue
            try:
                failure_members(self._model, causes)
                check_placement(self._model, listed.question, causes)
            except Refused:
                continue
            return places, tuple(causes)
        return None

    def _scale_of(self, listed: FailureList, one: Failure) -> dict | None:
        """The largest scale that fits, and the links that hold it."""
        if listed.type != "max_scale":
            return None
        from ._bottleneck import (
            bottleneck,
            case_scale_digits,
            corridor_wires,
        )

        case = one.case
        assert case is not None
        if case.failure is not None:
            return None
        if case.scale is None:
            return dict(
                factor=None,
                fit=_fit(case),
                text=scale_stop_text(case),
                stop=_reading_reason(scale_stop(case)),
                bottleneck=None,
            )
        held = None if case.state else bottleneck(case, self.topology.wires)
        boundary = None if held is None else held["boundary"]
        if boundary is not None:
            boundary = {
                **boundary,
                "corridors": corridor_wires(case, boundary, self.topology.wires),
            }
        return {
            "factor": scale_quantity(case.scale, case_scale_digits(case)),
            "fit": _fit(case),
            "text": _scale_text(case),
            "stop": None,
            "bottleneck": held
            and {
                **held,
                "boundary": boundary,
                "name": None if boundary is None else boundary_name(boundary),
                "facts": bottleneck_facts(held),
            },
        }

    @staticmethod
    def _sets(one: Failure) -> list[list[int]] | None:
        """The causes that failed together, the likeliest first, by their place.

        Several sets can leave the same network. Each of them is this failure alone.
        """
        if one.case is None:
            return None
        weights = [found for found in _cause_weights(one.case._case) if found[0]]
        if len(weights) < 2:
            return None
        return [list(found) for found, _ in sorted(weights, key=lambda one: -one[1])]

    @staticmethod
    def _weight(listed: FailureList, one: Failure) -> dict | None:
        """How much the failure counts among all of its ``study``: draws or a chance."""

        def basis(failure: Failure) -> Case | TimeRun | None:
            if failure.case is not None or failure.timed is None:
                return failure.case
            run = failure.timed.run
            return None if run.control else run

        own = basis(one)
        if own is None or listed.type == "max_scale":
            return None
        kind = own.weight_kind
        total = sum(
            Fraction(other.weight)
            for failure in listed.failures
            if (other := basis(failure)) is not None and other.weight_kind == kind
        )
        if not total:
            return None
        return {
            "kind": kind,
            "amount": _number(Fraction(own.weight)),
            "total": _number(total),
            "share": _number(own.weight / total),
            "study": _study_label(listed.name, listed.state).strip()
            if listed.name or listed.state
            else None,
        }

    def _same_loss(self, listed: FailureList, one: Failure) -> dict | None:
        """The other failures that lose as much after convergence, and the next one."""
        if one.healthy or listed.several_events or not (one.after and one.after.lost):
            return None
        same = [
            place
            for place, row in enumerate(listed.rows)
            if row.position == one.position
            or (row.after is not None and row.after.lost == one.after.lost)
        ]
        at = next(
            i
            for i, place in enumerate(same)
            if listed.rows[place].position == one.position
        )
        following = listed.rows[same[(at + 1) % len(same)]]
        return {
            "failures": len(same) - 1,
            "next": None
            if following.position == one.position
            else self._address(listed, self._beside(one, following)),
        }

    def _static_twin(self, one: Failure, course: Course) -> dict | None:
        """The placement with what this part of a run takes down, and what it loses."""
        part = course.followed
        if one.case is not None or not part.is_part:
            return None
        found = static_case(
            self.run,
            part.question,
            part.study,
            part.position,
            course.start,
            course.end,
        )
        if found is None:
            return None
        question, offset, _ = found
        for listed in self.lists:
            if listed.question != question:
                continue
            count = sum(1 for _ in listed.failures)
            if offset < count:
                twin = listed.at(offset)
                return {
                    **self._address(listed, twin),
                    "after": None if twin.static is None else twin.static.view(),
                }
            offset -= count
        return None

    def _group(self, listed: FailureList, one: Failure, key: str) -> dict:
        """The elements that fail like one of a failure, by the key of their group."""
        if self._groups is None:
            self._groups = FailureGroups(self.run.model)
        groups = self._groups
        if key not in [groups.add(dict(cause)) for cause in one.causes]:
            raise ValueError("This failure group has no element of this failure")
        group = groups.groups[key]
        members = groups.complete(
            key, group, listed.question, listed.name, group["members"]
        )
        return {
            "key": key,
            "label": caption({**group, "members": members}),
            "members": len(members),
            "nodes": group["nodes"],
            "wires": group["wires"],
        }

    @staticmethod
    def _address(listed: FailureList, one: Failure) -> dict:
        """What names a failure: the run that was asked for, or else its static case."""
        if listed.type == "max_scale" and one.healthy:
            return {
                "question": listed.question,
                "study": listed.study,
                "case": None,
                "run": None,
            }
        if one.timed is None or (one.case is not None and not one.by_run):
            return {
                "question": listed.question,
                "study": listed.study,
                "case": one.position,
                "run": None,
            }
        timed = one.timed
        return {
            "question": timed.question,
            "study": timed.study,
            "case": None,
            "run": timed.position,
        }

    def _time_view(self, course: Course, at: str | None) -> dict:
        part = course.followed
        updates, overlap = course.last_updates()
        volume = sum(
            ((end - start) * loss.lost for start, end, loss, _ in part.traffic),
            Fraction(0),
        )
        worst = max(
            (
                row
                for row in part.traffic
                if part.settled is None or row[0] < part.settled
            ),
            key=lambda row: row[2].share,
            default=None,
        )
        worst_at = None
        if worst is not None and course.instants:
            i = max(0, bisect_right(course.instants, worst[0]) - 1)
            worst_at = instant(course.instants[i])
        return {
            "question": part.question,
            "study": part.study,
            "run": part.position,
            "part": part.is_part,
            "has_parts": not part.is_part and len(part.spans) > 1,
            "whole_run": self._whole_run(part),
            "several_events": not part.one_state,
            "events": self._events(part),
            **self._works(part, at, volume),
            "history": course.events(),
            "loss_recorded": part.recorded,
            "no_delivery_reason": self._no_delivery_reason(course),
            "start": _number(course.start),
            "end": _number(course.end),
            "duration": _number(course.end - course.start),
            "has_convergence": part.settled is None or part.settled > course.start,
            "complete": course.timed.complete,
            "horizon": _number(course.timed.horizon.amount),
            "volume": reading_view(part.volume),
            "worst_at": worst_at,
            "course": [
                {
                    "start": _number(start),
                    "end": _number(end),
                    "offered": _number(loss.offered),
                    "loss": {why: _number(rate) for why, rate in by.items()},
                    "share": _number(loss.share),
                    "loss_shares": {
                        why: _number(rate / loss.offered) if loss.offered else 0
                        for why, rate in by.items()
                    },
                }
                for start, end, loss, by in part.traffic
            ],
            "instants": [
                {"exact": instant(at), "at": _number(at)} for at in course.instants
            ],
            "settled": None if part.settled is None else _number(part.settled),
            # The network after convergence is the last one, which can begin later.
            "after_at": instant(course.instants[-1]) if course.has_after else None,
            "after": _number(max(cast(Fraction, part.settled), course.instants[-1]))
            if course.has_after
            else None,
            "routes": course.recovery is not None,
            "flows": course.flows(),
            "last_updates": updates,
            "last_updates_overlap": overlap,
            "last_change": course.last_change(),
        }

    @staticmethod
    def _whole_run(part: Followed) -> dict | None:
        """The run around one of its convergence periods."""
        if not part.is_part:
            return None
        parts = _parts(part)
        begun = [one.start for one in parts if one.events]
        later = bisect_right(begun, part.start)
        here = later - 1 if later and begun[later - 1] == part.start else None
        earlier = (later if here is None else here) - 1
        start, end = (bound.amount for bound in part.run.covered)
        peaks: list[Loss | None] = [None] * _RUN_COLUMNS
        for row in part.run.traffic or ():
            lost = sum((one.amount for one in row.loss.values()), Fraction(0))
            loss = Loss(row.offered.amount, lost, row.excused.amount)
            if not lost:
                continue
            first, last = (
                (at.amount - start) * _RUN_COLUMNS / (end - start)
                for at in (row.start, row.end)
            )
            for i in range(floor(first), max(floor(first) + 1, ceil(last))):
                peak = peaks[i]
                if peak is None or loss.share > peak.share:
                    peaks[i] = loss
        return {
            "start": _number(start),
            "end": _number(end),
            "position": here,
            "total": len(begun),
            "events": sum(len(one.events) for one in parts),
            "previous": instant(begun[earlier]) if earlier >= 0 else None,
            "next": instant(begun[later]) if later < len(begun) else None,
            "peaks": [0 if one is None else _number(one.share) for one in peaks]
            if part.recorded
            else None,
        }

    def _events(self, part: Followed) -> list[dict]:
        """The elements that change in the part of a run with several events."""
        found = []
        for place in part.events:
            event = part.run.events[place]
            if "element" in event:
                element = cause_view(
                    {**event, "effect": "down"}, self.topology, self._parallel
                )
                if isinstance(element["address"], tuple):  # A task or a group.
                    element["address"] = member_text(element["address"])
                found.append(
                    {
                        "at": instant(event["instant"].amount),
                        "event": event["kind"],
                        **{
                            name: element[name]
                            for name in ("kind", "address", "ends", "parallel")
                        },
                    }
                )
        return found

    @staticmethod
    def _works(part: Followed, at: str | None, volume: Fraction) -> dict:
        """Read works with events or attributed loss, and loss without known participants."""
        from .views import json_value

        run = part.run
        events = run._row["events"]
        start, end = part.start, part.end
        if not part.is_part:
            if at in (None, "before", "after"):
                return {"works": [], "work_unknown": None}
            start = _exact(at)
            end = min(
                (
                    following
                    for event in events
                    if (following := read_fraction(event["instant"])) > start
                ),
                default=end,
            )
        in_period: dict[str, list[dict]] = defaultdict(list)
        keys = {}
        for index, key in operation_events(run).items():
            event = events[index]
            moment = read_fraction(event["instant"])
            if start <= moment < end:
                name = _identity(key)
                keys[name] = key
                in_period[name].append({"at": instant(moment), "kind": event["kind"]})
        result = (
            losses(run, by="operation", within=(start, end))
            if (volume or keys) and start < end and "delivery" in run._row
            else None
        )
        rows = {_identity(row.key): row for row in result.rows} if result else {}
        keys.update({name: row.key for name, row in rows.items()})
        zero = (
            Quantity(Fraction(), (run.rate_unit, run.time_unit))
            if result is not None and not result.unanswered
            else None
        )
        return json_value(
            {
                "works": [
                    {
                        "key": key,
                        "label": operation_label(key),
                        "events": in_period.get(name, []),
                        "lost": rows[name].lost if name in rows else zero,
                        "alone": rows[name].alone if name in rows else zero,
                    }
                    for name, key in keys.items()
                ],
                "work_unknown": result.unknown if result else None,
            }
        )

    def _static_traffic(self, one: Failure, demands: _Reader) -> dict:
        case = one.case
        assert case is not None
        if (refusal := case.failure) is not None:
            failed = _reading_reason("solver-refused", message=refusal.message)
            return {
                "failure": refusal.message,
                "nodes": None,
                "demands": None,
                "no_delivery_reason": failed,
                "places": None,
                "no_places_reason": failed,
                "reasons": None,
            }
        leaves = one.leaves
        reasons = self._reasons(case)
        losing = Counter(
            leaf.demand for leaf in leaves if leaf.offered != leaf.delivered
        )

        def why(leaf: Leaf) -> dict[str, Fraction | None]:
            """The record splits the loss by reason for a whole demand only."""
            found = reasons.get(leaf.demand, {})
            if len(found) == 1:
                return dict.fromkeys(found, leaf.offered.amount - leaf.delivered.amount)
            return dict(found if losing[leaf.demand] == 1 else dict.fromkeys(found))

        return {
            "nodes": self._nodes(
                (leaf.destinations, leaf.offered.amount, leaf.delivered.amount)
                for leaf in leaves
            ),
            "demands": demands(
                (
                    leaf.demand,
                    leaf.expansion,
                    leaf.sources,
                    leaf.destinations,
                    leaf.offered.amount,
                    leaf.delivered.amount,
                    why(leaf),
                )
                for leaf in leaves
            ),
            "no_delivery_reason": None,
            "places": None,
            "no_places_reason": _reading_reason("loss-places-of-placement"),
            "reasons": {
                name: _number(sum(found.get(name, 0) for found in reasons.values()))
                for name in sorted(
                    {name for found in reasons.values() for name in found}
                )
            },
        }

    def _static(self, one: Failure, recompute: bool, demands: _Reader) -> dict:
        case = one.case
        assert case is not None
        refusal = self.run._why_no_loads(case)
        recompute = recompute and refusal is None
        loads = self._case_loads(case) if case.has_loads or recompute else None
        return self._static_traffic(one, demands) | {
            **self._filled(case_fullest(case), utilization(case)),
            "loads": loads,
            "loads_recorded": case.has_loads,
            "can_compute_loads": loads is None and refusal is None,
            "no_loads_reason": refusal,
            "placement_loads": None,
            "down": self._down(
                self.topology.with_case(case), case.causes, self._sets(one)
            ),
        }

    @staticmethod
    def _reasons(case: Case) -> dict[str, dict[str, Fraction]]:
        """What each demand of a placement loses for want of a path and of capacity."""
        if case.kind != "placement":
            return {}
        found: defaultdict[str, dict[str, Fraction]] = defaultdict(dict)
        for name in ("lost_path", "lost_capacity"):
            for demand, rate in getattr(case, name).items():
                if rate.amount:
                    found[demand][name] = rate.amount
        return found

    def _case_loads(self, case: Case) -> list[dict] | None:
        """The loads of a placement, computed again if the record has none."""
        if self._loads is None or self._loads[0] is not case:
            self._loads = case, self.run.loads_of(case)
        total: defaultdict[tuple, Fraction] = defaultdict(Fraction)
        for scope in self._loads[1].values():
            for direction, amount in scope.items():
                total[self._key(direction)] += amount.amount
        return self._loads_view(
            {
                self._key(direction): (total[self._key(direction)], amount.amount)
                for direction, amount in case.open_capacities.items()
            }
        )

    def _key(self, direction: tuple) -> tuple[str, str, str]:
        found = direction_view(direction, self.topology)
        return found["link"], found["from"], found["to"]

    def _loads_view(self, loads: Mapping[tuple, tuple] | None) -> list[dict] | None:
        if loads is None:
            return None
        shares = {
            key: load / capacity
            for key, (load, capacity) in loads.items()
            if capacity > 0
        }
        order = {
            share: rank
            for rank, share in enumerate(sorted(set(shares.values()), reverse=True), 1)
        }
        rows = []
        for link, a, b in self.topology.wires:
            directions = ((link, a, b), (link, b, a))
            pair = [loads.get(key) for key in directions]
            if any(one is not None for one in pair):
                label = self.topology._link_labels.label(link, (a, b))
                rows.append(
                    {
                        "wire": [link, a, b],
                        **({"label": label} if label != link else {}),
                        "directions": [
                            None if one is None else [_number(part) for part in one]
                            for one in pair
                        ],
                        "utilization": [
                            {"share": _number(shares[key]), "rank": order[shares[key]]}
                            if key in shares
                            else {"share": None, "rank": 0}
                            for key in directions
                        ],
                    }
                )
        return rows

    @staticmethod
    def _nodes(leaves: Iterable[tuple], unit: str | None = None) -> list[dict]:
        """What each node receives of the traffic that is for it alone."""
        from .views import json_value

        found: dict[str, list[Fraction]] = {}
        for destinations, offered, delivered in leaves:
            if len(destinations) == 1:
                row = found.setdefault(destinations[0], [Fraction(0), Fraction(0)])
                row[0] += offered
                row[1] += delivered
        order = {
            lost: rank
            for rank, lost in enumerate(
                sorted(
                    {offered - delivered for offered, delivered in found.values()},
                    reverse=True,
                )
            )
        }
        return [
            {
                "node": node,
                "offered": _number(offered),
                "delivered": _number(delivered),
                "loss_share": _number((offered - delivered) / offered)
                if offered
                else None,
                "loss_rank": order[offered - delivered],
                **(
                    {
                        "offered_rate": json_value(Quantity(offered, unit)),
                        "delivered_rate": json_value(Quantity(delivered, unit)),
                    }
                    if unit is not None
                    else {}
                ),
            }
            for node, (offered, delivered) in found.items()
        ]

    def _control(self, listed: FailureList, one: Failure) -> Course | None:
        """The whole run without failures of the question that this failure's run answers."""
        if listed.healthy is None or one.timed is None:
            return None
        calm = self._in_question(listed.healthy, one.timed.question, one.timed.study)
        return None if calm is None else self._course(calm, whole=True)

    def _reference(
        self, listed: FailureList, one: Failure, course: Course | None
    ) -> Reference | None:
        """The same network at the same moment without what failed here."""
        healthy = listed.healthy
        # A separate scale search can place a different amount of traffic.
        if one.healthy or listed.type == "max_scale":
            return None
        if course is None or not course.instants:
            return (
                None
                if healthy is None
                else Reference("static", healthy=healthy, works=bool(listed.state))
            )
        calm = self._control(listed, one)
        if calm is not None:
            return Reference("control", course, calm)
        if course.before is not None:
            return Reference("before", course)
        if healthy is None or healthy.case is None:
            return None
        return Reference("static", healthy=healthy, works=bool(listed.state))

    def _demands(
        self,
        leaves: Iterable[tuple],
        healthy: Mapping[_Leaf, Fraction],
        query: str,
        limit: int,
        chosen: Iterable | None,
        demand: str | None,
    ) -> dict:
        """The demands that lose traffic, the greatest loss first, and the chosen one."""
        leaves = list(leaves)
        labels = demand_labels({one[:2]: one[2:4] for one in leaves})
        losing = [one for one in leaves if one[4] > one[5]]
        losing.sort(key=lambda one: (one[5] - one[4], one[0], one[1]))
        found = [one for one in losing if _named_by(query, one, self.called)]

        def row(one: tuple) -> dict:
            demand, expansion, sources, destinations, offered, delivered, loss = one
            whole = healthy.get((demand, expansion))
            return {
                "leaf": [demand, expansion],
                "from": list(sources),
                "to": list(destinations),
                "label": labels.get((demand, expansion)),
                "offered": _number(offered),
                "delivered": _number(delivered),
                "lost": _number(offered - delivered),
                "healthy": None if whole is None else _number(whole),
                "loss": {
                    why: None if rate is None else _number(rate)
                    for why, rate in loss.items()
                },
            }

        asked = None
        if chosen is not None:
            asked = next((one for one in leaves if list(one[:2]) == list(chosen)), None)
            if asked is None:
                raise ValueError("Unknown demand")
        view = {
            "rows": [row(one) for one in found[:limit]],
            "found": len(found),
            "total": len(losing),
            "chosen": None if asked is None else row(asked),
        }
        if demand is not None:
            parts = [one for one in leaves if one[0] == demand]
            if not parts:
                raise ValueError("Unknown demand")
            offered = sum(one[4] for one in parts)
            delivered = sum(one[5] for one in parts)
            view["whole"] = {
                "name": demand,
                "count": len(parts),
                "offered": _number(offered),
                "delivered": _number(delivered),
                "lost": _number(offered - delivered),
            }
        return view

    def demands(
        self,
        question: str,
        study: int = 0,
        *,
        case: int | None = None,
        run: int | None = None,
        query: str = "",
        limit: int = _LOSING,
    ) -> dict:
        """The demands of a failure with all the words, whether they lose or not."""
        _check_page(query, limit)
        _, one = self._find(question, study, case, run)
        if one.case is not None and one.case.failure is None:
            leaves: list[tuple] = [
                (leaf.demand, leaf.expansion, leaf.sources, leaf.destinations)
                for leaf in one.leaves
            ]
        else:
            course = self._course(one)
            leaves = (
                []
                if course is None
                else [(*key, *ends) for key, ends in course.ends.items()]
            )
        labels = demand_labels({row[:2]: row[2:4] for row in leaves})
        found = [row for row in leaves if _named_by(query, row, self.called)]
        return {
            "rows": [
                {
                    "leaf": [demand, expansion],
                    "from": list(sources),
                    "to": list(destinations),
                    "label": labels.get((demand, expansion)),
                }
                for demand, expansion, sources, destinations in found[:limit]
            ],
            "found": len(found),
        }

    @staticmethod
    def _down(
        state: Topology,
        causes: Sequence[Mapping],
        sets: Sequence[Sequence[int]] | None = None,
    ) -> dict:
        """What is out of service, with the wires that failed elements take down.

        Only one of several ``sets`` of causes is down. What all of them have is in
        ``physical``, and ``either`` has the rest of each.
        """
        failed = [
            {
                causes[place]["element"]["physical"]: None
                for place in found
                if "physical" in causes[place]["element"]
            }
            for found in sets or [range(len(causes))]
        ]
        always = [name for name in failed[0] if all(name in one for one in failed)]
        effects = state.effects
        assert effects is not None
        held = effects.down, effects.drop
        # A drain takes a node or link out of service although it still works.
        drains = effects.hard_drain, effects.soft_drain
        drained = {
            "nodes": sorted({node for one in drains for node in one.nodes}),
            "wires": [list(key) for one in drains for key in sorted(one.wires)],
        }
        return {
            "nodes": sorted({node for one in held for node in one.nodes}),
            "wires": [list(key) for one in held for key in sorted(one.wires)],
            **({"drained": drained} if any(drained.values()) else {}),
            "physical": always,
            "either": [[name for name in one if name not in always] for one in failed]
            if sets
            else [],
        }

    def moment(
        self,
        question: str,
        study: int = 0,
        *,
        case: int | None = None,
        run: int | None = None,
        at: str,
        event: str | None = None,
        loads: bool = False,
        leaf: list | None = None,
        demand: str | None = None,
        node: str | None = None,
        query: str = "",
        limit: int = _LOSING,
    ) -> dict:
        """The network at one time: ``before``, ``after`` convergence or an instant.

        ``event`` is any time of the event that ``before`` and ``after`` mean, in a run
        with several. ``loads`` recomputes the loads that a static case did not record.
        After the convergence of a run without loads it gives those of the placement.
        ``query`` keeps the losing demands with all its words, and ``limit`` cuts them.
        """
        _check_page(query, limit)
        if leaf is not None and (not isinstance(leaf, (list, tuple)) or len(leaf) != 2):
            raise ValueError("leaf must be a demand and its number")
        if demand is not None and (
            not isinstance(demand, str) or not demand or leaf is not None
        ):
            raise ValueError("Choose a whole demand by name or a single expansion.")
        listed, one = self._find(question, study, case, run)
        if listed.type == "max_scale" and at == "before" and not one.healthy:
            at = "after"
        chosen = at not in ("before", "after")
        requested = _exact(at) if chosen else None
        course = self._course(one, at if chosen else event)
        healthy = listed.healthy
        reference = self._reference(listed, one, course)
        calm = self._control(listed, one)
        if calm is None and healthy is not None:
            calm = self._course(self._beside(one, healthy), whole=True)
        shown, when, static = course, None, one
        if requested is not None:
            if course is None:
                raise ValueError("This failure has no answer over time")
            when = course.state(requested)
        elif at == "after":
            if course is not None:
                if (gap := course.followed.unsettled) is not None:
                    if gap.kind == "interrupted":
                        raise ValueError(
                            "Routes were still changing when the next event began"
                        )
                    raise ValueError("Routes were still changing when the run ended")
                if not course.has_after:
                    raise ValueError(
                        "The next event came as soon as routes were at rest"
                    )
                when = course.instants[-1]
        elif course is not None and course.before is not None:
            when = course.before
        elif listed.healthy is None:
            raise ValueError("The record has no answer before this failure")
        else:
            shown, static = calm, listed.healthy
            if static.case is None and calm is not None:
                # The failure begins at the start of its run, and so does this.
                when = calm.state(calm.start if course is None else course.start)
        without: Mapping[_Leaf, Fraction] = {}
        if reference is not None and at != "before":
            # What stays after convergence stands against the end of this part.
            # At a given time each run has its own state.
            without = reference.leaves(reference.last if at == "after" else requested)
        demands = partial(
            self._demands,
            healthy=without,
            query=query,
            limit=limit,
            chosen=leaf,
            demand=demand,
        )
        phase = at if requested is None else "during"
        if when is not None:
            assert shown is not None
            view = self._followed(shown, when, demands)
            settled = shown.followed.settled
            if requested is not None and settled is not None and requested >= settled:
                phase = "after"
            if (
                shown is course
                and settled is not None
                and phase == "after"
                and one.refusal is None
                and self._offers_as_placed(one, when)
            ):
                # The same network by another answer, which the view names.
                assert one.case is not None
                share = shown.fullest_at(when)[1]
                if share is not None and share.gap is not None:
                    view |= self._filled(case_fullest(one.case), utilization(one.case))
                if view["loads"] is None:
                    refusal = self.run._why_no_loads(one.case)
                    view["placement_loads"] = {
                        "question": listed.question,
                        "loads": self._case_loads(one.case)
                        if loads and refusal is None
                        else None,
                        "no_loads_reason": refusal,
                    }
        else:
            view = self._static(static, loads, demands)
        view |= {
            "at": at,
            "phase": phase,
            "reference": None if reference is None else reference.name,
            "path": None,
            "paths": None,
            "fib": None,
            "updates": None,
            "no_routes_reason": None,
        }
        if shown is None or shown.recovery is None:
            why = "routes-not-simulated" if shown is None else "routes-not-recorded"
            view["no_routes_reason"] = _reading_reason(why)
            return view
        # The routes of a static answer are those of its run.
        time = shown.instants[-1] if when is None else when
        key = None if leaf is None else self._leaf(shown, leaf)
        if key is not None:
            old: Iterable[RecoveryPath] = ()
            if course is not None and at != "before":
                if course.before is not None:
                    old = course.paths(key, course.before)
                elif calm is not None and calm.recovery is not None:
                    old = calm.paths(key, calm.start)
            view["path"] = shown.path_view(key, time, old)
            if course is not None and course.recovery is not None:
                view["paths"] = course.path_changes(key)
        if node is not None:
            view["fib"] = shown.fib(node, time)
        if course is not None and course.recovery is not None:
            view["updates"] = course.updates(node)
        return view

    def _followed(self, course: Course, when: Fraction, demands: _Reader) -> dict:
        moment = course.moments.at(when)
        rows = [
            (
                row.demand,
                row.expansion,
                *course.ends[row.demand, row.expansion],
                row.offered.amount,
                row.delivered.amount,
                {why: rate.amount for why, rate in row.loss.items()},
            )
            for row in moment.rows
        ]
        loads, places = self._loads_view(course.loads(when)), course.places(when)
        # Without its delivery a run does not say what was lost, nor that nothing was.
        recorded = course.timed.delivery is not None
        return {
            "nodes": self._nodes(
                ((row[3], row[4], row[5]) for row in rows),
                course.followed.run.rate_unit,
            )
            if recorded
            else None,
            "demands": demands(rows) if recorded else None,
            "no_delivery_reason": self._no_delivery_reason(course),
            "places": places,
            "no_places_reason": _reading_reason("loss-places-not-recorded")
            if places is None
            else None,
            "reasons": None,
            **self._filled(*course.fullest_at(when)),
            "loads": loads,
            "loads_recorded": loads is not None,
            "can_compute_loads": False,
            "no_loads_reason": _reading_reason(course.timed.loads.status, scope="loads")
            if loads is None
            else None,
            "placement_loads": None,
            "down": self._down(moment.overlay(self.topology), moment.causes),
        }

    @staticmethod
    def _no_delivery_reason(course: Course) -> ScreenReason | None:
        """Why a run does not say what each demand received."""
        if course.timed.delivery is not None:
            return None
        return _reading_reason("delivery-not-recorded")

    @staticmethod
    def _leaf(course: Course, leaf: Sequence) -> _Leaf | None:
        """The demand whose path the run follows. It has one node at each end."""
        key = leaf[0], leaf[1]
        if key not in course.ends:
            raise ValueError("Unknown demand")
        return None if any(len(side) != 1 for side in course.ends[key]) else key
