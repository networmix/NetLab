"""What maintenance and automation did in one time run, read from its record.

The run's tables give each group's intervals and each plan's counts. Its events
give what one element did and what it waited for.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Literal

from .results import Quantity, _facts, _period

Interval = tuple[Quantity, Quantity]
_Member = tuple[str, str, Any]


@dataclass(frozen=True, slots=True)
class PhaseSpan:
    """The time an element spent in one phase, counted from zero."""

    interval: Interval
    phase: int


@dataclass(frozen=True, slots=True)
class WorkWait:
    """The time that work or automation waited for one recorded reason.

    ``reason`` has a ``kind``: ``windows``, ``limits``, ``health``, ``gate``,
    ``horizon`` or ``order``. A run records a new reason when it reads a change.
    """

    interval: Interval
    reason: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class PlanWork:
    """How many tasks of a plan a run finished, and when the last one ended.

    ``end`` is None unless every task finished.
    """

    plan: str
    done: int
    not_started: int
    not_finished: int
    end: Quantity | None


@dataclass(frozen=True, slots=True)
class TaskWork:
    """The phases and the waits of a plan's work on one element."""

    plan: str
    kind: str
    target: Any
    status: Literal["done", "not_started", "not_finished"]
    phases: tuple[PhaseSpan, ...]
    waits: tuple[WorkWait, ...]


@dataclass(frozen=True, slots=True)
class Breach:
    """One bound of a health policy that a group did not meet.

    ``bound`` names the field of ``require`` and ``index`` the place in its list.
    ``value`` elements were left of the ``limit`` that it needs.
    """

    bound: str
    index: int
    value: int
    limit: int


@dataclass(frozen=True, slots=True)
class UnhealthySpan:
    """The time a group broke its policy, with the bounds broken at its start."""

    interval: Interval
    breaches: tuple[Breach, ...]


@dataclass(frozen=True, slots=True)
class GroupHealth:
    """When a group broke a health policy, and when automation drained it."""

    policy: str
    kind: str
    target: Any
    unhealthy: tuple[UnhealthySpan, ...]
    drains: tuple[PhaseSpan, ...]
    waits: tuple[WorkWait, ...]


def total(spans: Iterable[Any], unit: str) -> Quantity:
    """Add up the lengths of intervals that do not overlap."""
    lengths = (span.interval[1].amount - span.interval[0].amount for span in spans)
    return Quantity(sum(lengths, Fraction(0)), unit)


def covered_time(intervals: Iterable[tuple[Fraction, Fraction]]) -> Fraction:
    """Measure the time that at least one of the intervals covers."""
    result, reached = Fraction(0), Fraction(0)
    for start, end in sorted(intervals):
        result += max(Fraction(0), end - max(start, reached))
        reached = max(reached, end)
    return result


_WAITS = ("task_wait", "task_return", "health_wait")
_PHASES = ("task_start", "task_phase", "health_phase")


def _steps(row: Mapping, kind: str) -> dict[_Member, list[Mapping]]:
    """The events of each task, or of each group, in the order of the run."""
    found: dict[_Member, list[Mapping]] = {}
    for event in row["events"]:
        if event["kind"].startswith(("task_", "health_")) and kind in event["element"]:
            found.setdefault(_facts(event["element"][kind]), []).append(event)
    return found


def _spans(
    row: Mapping, events: Iterable[Mapping]
) -> tuple[tuple[PhaseSpan, ...], tuple[WorkWait, ...]]:
    """Close each phase and each wait at the element's next change."""
    unit = row["run"]["time_unit"]
    phases: list[PhaseSpan] = []
    waits: list[WorkWait] = []
    opened: tuple[Mapping, Fraction] | None = None

    def close(end: Fraction) -> None:
        if opened is None or opened[1] == end:
            return
        event, start = opened
        interval = _period((start, end), unit)
        if event["kind"] in _WAITS:
            waits.append(WorkWait(interval, _facts(event["reason"])))
        else:
            phases.append(PhaseSpan(interval, event.get("phase", 0)))

    for event in events:
        if event["kind"] == "health_broken" or (
            # Health returns before the drain ends, and stops only a wait.
            event["kind"] == "health_restored"
            and (opened is None or opened[0]["kind"] in _PHASES)
        ):
            continue
        at = Fraction(event["instant"])
        close(at)
        opened = (event, at) if event["kind"] in (*_WAITS, *_PHASES) else None
    close(Fraction(row["run"]["covered"][1]))
    return tuple(phases), tuple(waits)


def plan_work(row: Mapping) -> tuple[PlanWork, ...] | None:
    if "tasks" not in row:
        return None
    unit = row["run"]["time_unit"]
    return tuple(
        PlanWork(
            entry["plan"],
            entry["done"],
            entry["not_started"],
            entry["not_finished"],
            None
            if entry.get("end") is None
            else Quantity(Fraction(entry["end"]), unit),
        )
        for entry in row["tasks"]
    )


_LAST = {"task_never_started": "not_started", "task_still_running": "not_finished"}


def task_work(row: Mapping) -> tuple[TaskWork, ...] | None:
    if "tasks" not in row:
        return None
    result = []
    for (plan, kind, target), events in _steps(row, "task").items():
        # Work can end together with the coverage, which then has no event for it.
        status: Any = _LAST.get(events[-1]["kind"], "done")
        result.append(TaskWork(plan, kind, target, status, *_spans(row, events)))
    return tuple(result)


def group_health(row: Mapping) -> tuple[GroupHealth, ...] | None:
    if "health" not in row:
        return None
    unit = row["run"]["time_unit"]
    steps = _steps(row, "group")
    result = []
    for entry in row["health"]:
        policy, kind, target = member = _facts(entry["group"])
        events = steps.get(member, [])
        found = {
            Fraction(event["instant"]): tuple(
                Breach(item["bound"], item["index"], item["value"], item["limit"])
                for item in event["breaches"]
            )
            for event in events
            if event["kind"] == "health_broken"
        }
        result.append(
            GroupHealth(
                policy,
                kind,
                target,
                tuple(
                    UnhealthySpan(_period(period, unit), found[Fraction(period[0])])
                    for period in entry["broken"]
                ),
                tuple(
                    PhaseSpan(_period((start, end), unit), phase)
                    for start, end, phase in entry["drained"]
                ),
                _spans(row, events)[1],
            )
        )
    return tuple(result)
