"""Failure identities and spans recorded in a time run."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from json import dumps
from typing import TYPE_CHECKING, Any

from ._time_work import element_name

if TYPE_CHECKING:
    from netlab_model import Model

Object = dict[str, Any]
_Changes = dict[tuple[str, int], Object]


def _changes(events: Sequence[Object]) -> _Changes:
    return {
        (event["instant"], event["position"]): event["change"]
        for event in events
        if "change" in event
    }


def batch_change(event: Object, changes: _Changes) -> Object:
    """The recorded network change shared by this event's batch."""
    return changes.get((event["instant"], event.get("batch", event["position"])), {})


def _drops(event: Object, changes: _Changes) -> bool:
    """Whether a failure leaves its element up and drops the traffic there.

    The change of the state has all that is down and all that drops after it. Events
    of one instant can share it, and then one of them has it for the others.
    """
    element, change = event["element"], event.get("change")
    if change is None:
        change = changes[event["instant"], event["batch"]]
    dropped = change.get("drop", {})
    if "node" in element:
        return element["node"] in dropped.get("nodes", ())
    if "link" in element:
        return element in (*dropped.get("links", ()), *dropped.get("edges", ()))
    # A place or a domain fails its members, and all of them the same way.
    return any(dropped.values()) and "down" not in change


def _failure(event: Object, changes: _Changes) -> Object | None:
    """The cause that a failure event gives."""
    name, element = event.get("cause"), event["element"]
    if isinstance(name, Mapping):
        name = name.get("cause", name)
        return dict(name) if {"failure", "effect", "element"} <= name.keys() else None
    if not isinstance(name, str):
        return None
    if name == element_name(element)[1]:
        name = "random_failures"
    effect = "drop" if _drops(event, changes) else "down"
    return {"failure": name, "effect": effect, "element": element}


@dataclass(frozen=True, slots=True)
class FailureSpan:
    """The time a cause was in force and which boundaries changed the network."""

    cause: Object | None
    start: Fraction
    start_changed: bool
    stop: Fraction | None = None
    stop_changed: bool = False


def failure_spans(row: Object) -> list[FailureSpan]:
    """Each outage and failure of a run with its start and end, or None if it lasts."""
    from netlab_model import read_fraction

    found: list[FailureSpan] = []
    active: dict[str, int] = {}
    events = row["events"]
    changes = _changes(events)
    for event in events:
        kind = event["kind"]
        if kind not in ("outage_start", "outage_end", "failed", "repaired"):
            continue
        key = dumps([event["element"], event.get("cause")], sort_keys=True)
        at = read_fraction(event["instant"])
        changed = bool(batch_change(event, changes))
        if kind in ("outage_end", "repaired"):
            if (place := active.pop(key, None)) is not None:
                found[place] = replace(found[place], stop=at, stop_changed=changed)
        elif kind == "failed" or "cause" in event:
            cause = (
                _failure(event, changes)
                if kind == "failed"
                else event["cause"]["cause"]
            )
            active[key] = len(found)
            found.append(FailureSpan(cause, at, changed))
    return found


# A missing carrier means the whole direction of a link without circuit carriers.
_Device = tuple[str, int]
_Direction = tuple[str, int, int, int | None]
_Thing = tuple[_Device | _Direction, str]
Holder = tuple[str, str]
_Target = frozenset[_Thing]


class FailureTargets:
    """Resolve causes to things individually held out of service."""

    def __init__(self, model: Model) -> None:
        from netlab_model import FailureEffects

        self.model = model
        self.effects = FailureEffects(model)
        self.targets: dict[str, _Target | None] = {}

    def get(self, cause: Mapping[str, object], *, work: bool = False) -> _Target | None:
        study = str(cause["failure"])
        expand = not work and self.effects.expands(study)
        key = dumps((cause["effect"], cause["element"], expand), sort_keys=True)
        if key in self.targets:
            return self.targets[key]
        choice = self.effects.resolve(cause, expand_groups=expand)
        if choice is None or not choice.action.resolved:
            self.targets[key] = None
            return None
        action = choice.action
        things: set[_Device | _Direction] = {("node", row) for row in action.node_rows}
        physical: set[int] | None = None
        for row, left, right in action.wire_rows:
            groups = self.model.links.circuit_carriers(row)
            if any(0 < share < 1 for share in (left, right)) and physical is None:
                # The action carries a fraction, which cannot distinguish equally sized carriers.
                shared = self.effects.shared(
                    ((choice.section, choice.row),), expand_groups=expand
                )
                physical = set(shared.physical) | shared.partial.keys()
            for side, share in enumerate((left, right)):
                if not share:
                    continue
                if not groups:
                    things.add(("link", row, side, None))
                    continue
                things.update(
                    ("link", row, side, group.named)
                    for group in groups
                    if share == 1 or physical is not None and group.named in physical
                )
        # Down holds the forwarding resource out of the topology as well as preventing traffic.
        layers = ("traffic", "routing") if action.effect == "down" else ("traffic",)
        target = frozenset((thing, layer) for thing in things for layer in layers)
        self.targets[key] = target
        return target


@dataclass(frozen=True, slots=True)
class Hold:
    holder: Holder
    target: _Target
    start: Fraction
    stop: Fraction | None
    element: str


@dataclass(frozen=True, slots=True)
class _HoldingChange:
    thing: _Thing
    before: frozenset[Holder]
    after: frozenset[Holder]


def _next_holders(indexes: set[int], spans: Sequence[Hold]) -> set[int]:
    """Select wider targets first, or the earliest interval of each equal target."""
    by_target: dict[_Target, tuple[Fraction, set[int]]] = {}
    for index in indexes:
        hold = spans[index]
        start, first = by_target.get(hold.target, (hold.start, set()))
        if hold.start <= start:
            selected = first if hold.start == start else set()
            selected.add(index)
            by_target[hold.target] = hold.start, selected
    return {
        index
        for target, (_, first) in by_target.items()
        if not any(target < other for other in by_target)
        for index in first
    }


class HoldingChanges:
    """Track changed things and their current holders within a convergence period."""

    def __init__(self, spans: Sequence[Hold], changed: set[Fraction]) -> None:
        starts: dict[Fraction, list[int]] = defaultdict(list)
        stops: dict[Fraction, list[int]] = defaultdict(list)
        for index, hold in enumerate(spans):
            if hold.stop is None or hold.start < hold.stop:
                starts[hold.start].append(index)
                if hold.stop is not None:
                    stops[hold.stop].append(index)
        active: dict[_Thing, set[int]] = defaultdict(set)
        owners: dict[_Thing, set[int]] = {}
        self.changes: dict[Fraction, list[_HoldingChange]] = defaultdict(list)
        self.entries: dict[Fraction, set[Holder]] = defaultdict(set)
        for at in sorted(starts.keys() | stops.keys()):
            touched: set[_Thing] = set()
            for index in stops.get(at, ()):
                for thing in spans[index].target:
                    active[thing].remove(index)
                    touched.add(thing)
            for index in starts.get(at, ()):
                for thing in spans[index].target:
                    active[thing].add(index)
                    touched.add(thing)
            for thing in touched:
                previous = owners.get(thing, set())
                incumbent = {spans[index].target for index in previous}
                surviving = {
                    index for index in active[thing] if spans[index].target in incumbent
                }
                # Keep active holders and first hand off to another outage of the same element.
                current = previous & active[thing]
                for index in previous - active[thing]:
                    same = {
                        other
                        for other in surviving
                        if spans[other].holder[0] == spans[index].holder[0]
                        and spans[other].element == spans[index].element
                    }
                    current |= _next_holders(same, spans)
                current = current or _next_holders(surviving or active[thing], spans)
                if previous != current:
                    before = frozenset(spans[index].holder for index in previous)
                    after = frozenset(spans[index].holder for index in current)
                    if before != after:
                        if (before and after) or at in changed:
                            self.changes[at].append(
                                _HoldingChange(thing, before, after)
                            )
                            if not before or not after:
                                self.entries[at].update(before | after)
                if current:
                    owners[thing] = current
                else:
                    owners.pop(thing, None)
                    del active[thing]
        self._holding: dict[_Thing, frozenset[Holder]] = {}
        self._joined: Counter[Holder] = Counter()
        self._repairs: set[Holder] = set()

    def advance(self, instant: Fraction, *, new_period: bool) -> None:
        if new_period:
            self._holding.clear()
            self._joined.clear()
            self._repairs.clear()
        for change in self.changes.get(instant, ()):
            previous = self._holding.pop(change.thing, ())
            for holder in previous:
                self._joined[holder] -= 1
                if not self._joined[holder]:
                    del self._joined[holder]
            if not change.after:
                self._repairs.update(change.before)
            elif not change.before or previous:
                self._holding[change.thing] = change.after
                self._joined.update(change.after)

    def participants(self) -> tuple[set[str], set[str]]:
        failures: set[str] = set()
        operations: set[str] = set()
        for kind, key in self._joined.keys() | self._repairs:
            (failures if kind == "failure" else operations).add(key)
        return failures, operations


def time_causes(row: Object) -> tuple[Object, ...]:
    """Every cause of this run: at its start, and each outage or failure after it.

    A failure event has the name of its failure set, such as a defect of the version
    that a campaign installs. A random failure of ``random_failures`` has the address
    of its element there.
    """
    from netlab_model import read_fraction

    causes = list(row["case"]["causes"])
    known = [(cause["failure"], cause["element"]) for cause in causes]
    events = row["events"]
    changes = _changes(events)
    for event in events:
        if event["kind"] == "outage_start" and "cause" in event:
            causes.append(event["cause"]["cause"])
        elif event["kind"] == "failed":
            # The causes at the start of the run also have an event, at time 0.
            if not read_fraction(event["instant"]) and (
                (event.get("cause"), event["element"]) in known
            ):
                continue
            if (cause := _failure(event, changes)) is not None:
                causes.append(cause)
    return tuple({dumps(cause, sort_keys=True): cause for cause in causes}.values())
