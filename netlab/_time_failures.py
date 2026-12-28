"""Failure identities and spans recorded in a time run."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import groupby
from json import dumps
from operator import itemgetter
from typing import TYPE_CHECKING, Any

from netlab_model import FailureEffects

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


@dataclass(frozen=True, slots=True)
class UnmaskedStart:
    at: Fraction | None
    same_element: bool = False


def _restored(
    cause: Object | None,
    element: Object,
    before: Object,
    change: Object,
    effects: FailureEffects | None,
    model: Model | None,
) -> bool:
    """Whether the failure's own target took part in the batch's change."""
    if not change:
        return False
    targets: list[tuple[str, object]] = []
    wires: list[object] = []
    if "node" in element:
        targets.append(("nodes", element["node"]))
    elif "link" in element:
        section = "edges" if "from" in element else "links"
        targets.append((section, element))
        if section == "links":
            wires.append(element)
    elif (
        {"domain", "physical"} & element.keys()
        and model is not None
        and effects is not None
        and cause
    ):
        choice = effects.resolve(cause, expand_groups=effects.expands(cause["failure"]))
        if choice is not None:
            targets.extend(("nodes", node) for node in choice.action.nodes)
            for row, _, _ in choice.action.wire_rows:
                wire = model.links.reference(row)
                wires.append(wire)
                targets.append(("links", wire))
                targets.extend(
                    ("edges", model.links.reference(row, node))
                    for node in effects.ends(row)
                )
    if "circuits" in change and (wires or "physical" in element):
        wire_keys = {dumps(wire, sort_keys=True) for wire in wires}

        def circuits(state: Object) -> list[Object]:
            return [
                row
                for row in state.get("circuits", ())
                if dumps(row["link"], sort_keys=True) in wire_keys
                or row["carrier"] == element.get("physical")
            ]

        if circuits(before) != circuits(change):
            return True
    for section, target in targets:
        key = dumps(target, sort_keys=True)
        for field in ("down", "drop"):
            if field not in change:
                continue
            old = any(
                dumps(value, sort_keys=True) == key for value in before[field][section]
            )
            new = any(
                dumps(value, sort_keys=True) == key for value in change[field][section]
            )
            if old != new:
                return True
    return False


def failure_spans(row: Object, model: Model | None = None) -> list[FailureSpan]:
    """Each outage and failure of a run with its start and end, or None if it lasts."""
    from netlab_model import read_fraction

    found: list[FailureSpan] = []
    active: dict[str, int] = {}
    events = row["events"]
    changes = _changes(events)
    case = row["case"]
    state = {
        "down": case["down"],
        "drop": case["drop"],
        "circuits": case.get("circuits", ()),
    }
    before: dict[tuple[str, int], Object] = {}
    effects: FailureEffects | None = None
    for event in events:
        if "change" in event:
            before[event["instant"], event["position"]] = state
            state = state | event["change"]
        kind = event["kind"]
        if kind not in ("outage_start", "outage_end", "failed", "repaired"):
            continue
        key = dumps([event["element"], event.get("cause")], sort_keys=True)
        at = read_fraction(event["instant"])
        change = batch_change(event, changes)
        if kind in ("outage_end", "repaired"):
            if (place := active.pop(key, None)) is not None:
                span = found[place]
                if (
                    model is not None
                    and effects is None
                    and {"domain", "physical"} & event["element"].keys()
                ):
                    effects = FailureEffects(model)
                previous = before.get(
                    (event["instant"], event.get("batch", event["position"])), state
                )
                restored = _restored(
                    span.cause, event["element"], previous, change, effects, model
                )
                found[place] = replace(span, stop=at, stop_changed=restored)
        elif kind == "failed" or "cause" in event:
            cause = (
                _failure(event, changes)
                if kind == "failed"
                else event["cause"]["cause"]
            )
            active[key] = len(found)
            found.append(FailureSpan(cause, at, bool(change)))
    return found


def _same_element_starts(
    spans: Sequence[FailureSpan],
    work_down: Sequence[tuple[Mapping[str, object], Fraction, Fraction]],
    covered: Fraction,
) -> tuple[dict[int, UnmaskedStart], dict[int, Fraction]]:
    """Find the release and the origin of each uninterrupted outage."""
    intervals: list[tuple[Fraction, Fraction, str, str, int | None]] = [
        (start, stop, dumps(element, sort_keys=True), "down", None)
        for element, start, stop in work_down
        if start < stop
    ]
    intervals.extend(
        (
            span.start,
            covered if span.stop is None else span.stop,
            dumps(span.cause["element"], sort_keys=True),
            span.cause["effect"],
            index,
        )
        for index, span in enumerate(spans)
        if span.cause is not None
    )
    intervals.sort(key=itemgetter(0))
    ongoing: dict[tuple[str, str], tuple[Fraction, Fraction]] = {}
    starts: dict[int, UnmaskedStart] = {}
    origins: dict[int, Fraction] = {}
    for at, batch in groupby(intervals, key=itemgetter(0)):
        simultaneous = list(batch)
        for _, stop, element, effect, index in simultaneous:
            if index is None:
                continue
            previous = ongoing.get((element, effect))
            _, release = ongoing.get((element, "down"), (at, at))
            if previous is not None and previous[1] >= at:
                origin, same_stop = previous
                origins[index] = origin
                release = max(same_stop, release)
            if index in origins or release > at:
                starts[index] = UnmaskedStart(
                    release if release < stop else None, same_element=True
                )
        for _, stop, element, effect, _ in simultaneous:
            key = element, effect
            origin, prior_stop = ongoing.get(key, (at, at))
            ongoing[key] = (
                (at, stop) if prior_stop < at else (origin, max(prior_stop, stop))
            )
    return starts, origins


def unmasked_starts(
    row: Object,
    model: Model,
    spans: Sequence[FailureSpan],
    work_down: Sequence[tuple[Mapping[str, object], Fraction, Fraction]],
    covered: Fraction,
) -> dict[int, UnmaskedStart]:
    """Find when a failure starts acting after an element or endpoint is released."""
    from netlab_model import read_fraction

    starts, origins = _same_element_starts(spans, work_down, covered)
    if not any(span.cause and "link" in span.cause["element"] for span in spans):
        return starts
    down, drop = row["case"]["down"], row["case"]["drop"]
    states = {Fraction(0): (down, drop)}
    for event in row["events"]:
        change = event.get("change", {})
        if "down" in change or "drop" in change:
            down, drop = change.get("down", down), change.get("drop", drop)
            states[read_fraction(event["instant"])] = down, drop
    instants = sorted(states)
    nodes = [set(states[at][0]["nodes"]) for at in instants]
    if not any(nodes):
        return starts

    links = model.links
    visibility: dict[tuple[str, str, Fraction], tuple[int, Fraction | None]] = {}
    for index, span in enumerate(spans):
        if span.cause is None or "link" not in (element := span.cause["element"]):
            continue
        unmasked = starts.get(index)
        start = span.start if unmasked is None else unmasked.at
        if start is None:
            continue
        origin = origins.get(index, start)
        # A node lost in the same batch already covers the new link failure.
        at_origin = bisect_right(instants, origin) - 1
        if not nodes[at_origin]:
            continue
        ends = element.get("ends")
        if "to" in element:
            ends = element["from"], element["to"]
        name = element["link"]
        link = (
            links.row(name)
            if ends is None
            else int(links.link_rows([(name, *ends)])[0])
        )
        endpoints = {links.column(end).value_at(link) for end in ("end_a", "end_b")}
        if not endpoints & nodes[at_origin] or not links.column("forwards").value_at(
            link
        ):
            continue
        effect = span.cause["effect"]
        key = dumps(element, sort_keys=True), effect, origin
        targets = "edges" if "from" in element else "links"
        side = 0 if effect == "down" else 1
        # The first visible moment belongs to the whole outage across handoffs.
        examined, effective = visibility.get(key, (at_origin + 1, None))
        if effective is None:
            stop = (
                len(instants) if span.stop is None else bisect_left(instants, span.stop)
            )
            effective = next(
                (
                    instants[later]
                    for later in range(examined, stop)
                    if not endpoints & nodes[later]
                    and element in states[instants[later]][side][targets]
                ),
                None,
            )
            visibility[key] = max(examined, stop), effective
        if effective is None or (span.stop is not None and effective >= span.stop):
            starts[index] = UnmaskedStart(None)
        elif effective >= start:
            starts[index] = UnmaskedStart(effective)
    return starts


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
