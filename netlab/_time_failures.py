"""Failure identities and spans recorded in a time run."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from json import dumps
from typing import Any

from ._time_work import element_name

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
