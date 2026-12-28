"""What maintenance and automation did in one time run, read from its record.

The run's tables give each group's intervals and each plan's counts. Its events
give what one element did and what it waited for.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Any, Literal

from ._limits import named_gate
from .results import Quantity, _facts, _period

if TYPE_CHECKING:
    from netlab_model import Model

Interval = tuple[Quantity, Quantity]


@dataclass(frozen=True, slots=True)
class PhaseSpan:
    """The time an element spent in one phase, counted from zero.

    ``values`` are those that work of a campaign installs, by field.
    """

    interval: Interval
    phase: int
    values: Mapping[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class WorkWait:
    """The time that work or automation waited for one recorded reason.

    ``reason`` has a ``kind``: ``windows``, ``limits``, ``health``, ``gate``,
    ``horizon`` or ``order``. Work of a campaign can also wait for ``parallel``,
    ``require``, ``busy`` or ``campaign``. A run records a new reason when it
    reads a change.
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
class TaskVisit:
    """One time that work was under way on an element, and what it waited for.

    ``outcome`` says how it ended. ``returned`` work went back to waiting before
    anything was down, and ``not_finished`` work was under way when the coverage
    ended. A visit without an ``interval`` never began: the element still waited
    (``not_started``) or no longer needed the work (``withdrawn``). ``values`` are
    those that work of a campaign installs, by field.
    """

    interval: Interval | None
    outcome: Literal[
        "done", "interrupted", "returned", "not_finished", "not_started", "withdrawn"
    ]
    waits: tuple[WorkWait, ...]
    values: Mapping[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class TaskWork:
    """The phases and the waits of a plan's work on one element.

    A campaign can work on an element several times. ``phases`` then has every
    time, ``interrupted`` the instants at which a failure ended the work, and
    ``status`` is that of the last time. It is ``withdrawn`` if the element stopped
    waiting because the campaign no longer needed the work. ``visits`` has each
    time of its own, with the waits before it.
    """

    plan: str
    kind: str
    target: Any
    status: Literal["done", "not_started", "not_finished", "interrupted", "withdrawn"]
    phases: tuple[PhaseSpan, ...]
    waits: tuple[WorkWait, ...]
    interrupted: tuple[Quantity, ...] = ()
    visits: tuple[TaskVisit, ...] = ()


def work_concurrency(tasks: Iterable[TaskWork]) -> int:
    """The greatest number of visits under way in the same half-open interval."""
    changes: Counter[Fraction] = Counter()
    for task in tasks:
        for visit in task.visits:
            if visit.interval is not None:
                start, end = visit.interval
                changes[start.amount] += 1
                changes[end.amount] -= 1
    active = highest = 0
    for instant in sorted(changes):
        active += changes[instant]
        highest = max(highest, active)
    return highest


@dataclass(frozen=True, slots=True)
class RunFinish:
    """Whether a run met the ``finish_by`` of its question.

    Every task must be over by then, and every campaign finished or displaced.
    ``end`` is when that was so, or None if the run left work ``unfinished`` or a
    campaign ``closed``. A run that ``stopped`` before ``finish_by`` does not say
    whether work that was left, or a campaign that can still close, would meet it.
    """

    status: Literal["in_time", "late", "unfinished", "closed", "stopped"]
    finish_by: Quantity
    end: Quantity | None

    @property
    def late(self) -> Quantity | None:
        """How long after ``finish_by`` the work was over, or zero."""
        if self.end is None:
            return None
        after = self.end.amount - self.finish_by.amount
        return Quantity(max(after, Fraction(0)), self.end.unit)

    @property
    def slack(self) -> Quantity | None:
        """Time left before the deadline when the work finished in time."""
        if self.status != "in_time" or self.end is None:
            return None
        return Quantity(self.finish_by.amount - self.end.amount, self.end.unit)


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


@dataclass(frozen=True, slots=True)
class CampaignStage:
    """When a stage of a campaign began. Stages count from zero."""

    stage: int
    start: Quantity


@dataclass(frozen=True, slots=True)
class SickSpan:
    """The time in which a campaign was sick: ``ill`` of ``of`` targets unhealthy.

    ``of`` counts the targets of the stages that began and that it still controls.
    """

    interval: Interval
    ill: int
    of: int


@dataclass(frozen=True, slots=True)
class CampaignCourse:
    """The stages of one campaign, when it was sick, and how it stood at the end.

    ``stage_count`` counts all its stages, and ``stages`` holds those that began.
    ``target_count`` counts all its targets. ``affected`` says how many different
    ones had been unhealthy with its values, at each time that the number grew,
    and ``affected_targets`` names them in that order, each by kind and address.
    ``finished`` is when it first finished. It can be displaced or closed later,
    so ``outcome`` is how it stood at the end of the covered time and ``end`` is
    when that began. ``end`` is None for ``not_started`` and ``running``.
    """

    campaign: str
    stage_count: int
    target_count: int
    stages: tuple[CampaignStage, ...]
    sick: tuple[SickSpan, ...]
    affected: tuple[tuple[Quantity, int], ...]
    affected_targets: tuple[tuple[str, Any], ...]
    displaced: tuple[Interval, ...]
    finished: Quantity | None
    outcome: Literal["not_started", "running", "finished", "displaced", "closed"]
    end: Quantity | None


@dataclass(frozen=True, slots=True)
class ValueCount:
    """How many targets have one value of a field. None is a field not written."""

    value: Any
    count: int


@dataclass(frozen=True, slots=True)
class ValueStep:
    """The values of a field on its targets, unchanged in this interval."""

    interval: Interval
    counts: tuple[ValueCount, ...]


@dataclass(frozen=True, slots=True)
class FieldValues:
    """The values that campaigns gave a field over time.

    ``most`` is the largest number of different values at once, and ``most_time``
    is how long there were so many.
    """

    field: str
    steps: tuple[ValueStep, ...]
    most: int
    most_time: Quantity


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


def unhealthy_time(groups: Iterable[GroupHealth]) -> Fraction:
    """The time in which at least one group broke its policy."""
    return covered_time(
        (span.interval[0].amount, span.interval[1].amount)
        for group in groups
        for span in group.unhealthy
    )


_WAITS = ("task_wait", "task_return", "health_wait")
_PHASES = ("task_start", "task_phase", "health_phase")


def element_name(element: Mapping[str, Any]) -> tuple[str, Any]:
    """The kind and the name of an element, whose fields can have any order."""
    ((kind, name),) = (
        item for item in element.items() if item[0] not in ("from", "to", "ends")
    )
    return kind, name


def member_key(member: Any) -> str:
    """The key of a task or a group. The address of a link can be a mapping."""
    return json.dumps(member, sort_keys=True)


def _steps(row: Mapping, kind: str) -> dict[str, list[Mapping]]:
    """The events of each task, or of each group, in the order of the run."""
    found: dict[str, list[Mapping]] = {}
    for event in row["events"]:
        if event["kind"].startswith(("task_", "health_")) and kind in event["element"]:
            found.setdefault(member_key(event["element"][kind]), []).append(event)
    return found


def _spans(
    row: Mapping, events: Iterable[Mapping], model: Model
) -> tuple[tuple[PhaseSpan, ...], tuple[WorkWait, ...]]:
    """Close each phase and each wait at the element's next change."""
    from netlab_model import read_fraction

    unit = row["run"]["time_unit"]
    phases: list[PhaseSpan] = []
    waits: list[WorkWait] = []
    opened: tuple[Mapping, Fraction] | None = None
    values: Mapping[str, Any] | None = None

    def close(end: Fraction) -> None:
        if opened is None or opened[1] == end:
            return
        event, start = opened
        interval = _period((start, end), unit)
        if event["kind"] in _WAITS:
            waits.append(WorkWait(interval, named_gate(_facts(event["reason"]), model)))
        else:
            phases.append(PhaseSpan(interval, event.get("phase", 0), values))

    for event in events:
        if event["kind"] == "health_broken" or (
            # Health returns before the drain ends, and stops only a wait.
            event["kind"] == "health_restored"
            and (opened is None or opened[0]["kind"] in _PHASES)
        ):
            continue
        at = read_fraction(event["instant"])
        close(at)
        if event["kind"] == "task_start" and "set" in event:
            values = {name: field_value(form) for name, form in event["set"].items()}
        opened = (event, at) if event["kind"] in (*_WAITS, *_PHASES) else None
    close(read_fraction(row["run"]["covered"][1]))
    return tuple(phases), tuple(waits)


def plan_work(row: Mapping) -> tuple[PlanWork, ...] | None:
    from netlab_model import read_fraction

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
            else Quantity(read_fraction(entry["end"]), unit),
        )
        for entry in row["tasks"]
    )


_LAST = {
    "task_never_started": "not_started",
    "task_still_running": "not_finished",
    "task_interrupt": "interrupted",
    "task_withdrawn": "withdrawn",
}


_ENDS: Mapping[str, Any] = {
    "task_end": "done",
    "task_interrupt": "interrupted",
    "task_return": "returned",
    "task_still_running": "not_finished",
}


def _visits(
    row: Mapping, events: Iterable[Mapping], waits: Iterable[WorkWait]
) -> tuple[TaskVisit, ...]:
    """Split the course of one task into the times it was under way."""
    unit = row["run"]["time_unit"]
    waiting = list(waits)
    visits: list[TaskVisit] = []
    started: tuple[Any, Mapping[str, Any] | None] | None = None

    def add(at: Any, outcome: Any) -> None:
        from netlab_model import read_fraction

        nonlocal started
        held = [wait for wait in waiting if wait.interval[0].amount < read_fraction(at)]
        del waiting[: len(held)]
        interval = None if started is None else _period((started[0], at), unit)
        values = None if started is None else started[1]
        visits.append(TaskVisit(interval, outcome, tuple(held), values))
        started = None

    end = row["run"]["covered"][1]
    for event in events:
        kind = event["kind"]
        if kind == "task_start":
            form = event.get("set")
            values = form and {name: field_value(value) for name, value in form.items()}
            started = event["instant"], values
        elif started is not None and kind in _ENDS:
            add(event["instant"], _ENDS[kind])
        elif kind == "task_never_started":
            add(end, "not_started")
        elif kind == "task_withdrawn":
            add(event["instant"], "withdrawn")
    if started is not None:
        # Work that ends together with the coverage has no event for it.
        add(end, "done")
    elif waiting:
        # The run stopped early and reports nothing about work that waits.
        add(end, "not_started")
    return tuple(visits)


def run_finish(row: Mapping, finish_by: Any) -> RunFinish | None:
    """Judge one run by the deadline of its question, or None without a deadline."""
    from netlab_model import read_fraction

    if finish_by is None:
        return None
    unit = row["run"]["time_unit"]
    deadline = Quantity(read_fraction(finish_by), unit)
    ends = [entry.get("end") for entry in row.get("tasks", ())]
    courses = row.get("campaigns", ())
    if any(course["outcome"] == "closed" for course in courses):
        return RunFinish("closed", deadline, None)
    left = (
        not ends
        or None in ends
        or any(course["outcome"] in ("not_started", "running") for course in courses)
    )
    if (left or courses) and read_fraction(row["run"]["covered"][1]) < deadline.amount:
        return RunFinish("stopped", deadline, None)
    if left:
        return RunFinish("unfinished", deadline, None)
    ends += [c["finished"] for c in courses if c["outcome"] == "finished"]
    end = max(map(read_fraction, ends))
    status: Any = "in_time" if end <= deadline.amount else "late"
    return RunFinish(status, deadline, Quantity(end, unit))


def task_work(row: Mapping, model: Model) -> tuple[TaskWork, ...] | None:
    from netlab_model import read_fraction

    if "tasks" not in row:
        return None
    result = []
    for events in _steps(row, "task").values():
        plan, kind, target = _facts(events[0]["element"]["task"])
        # Work can end together with the coverage, which then has no event for it.
        status: Any = _LAST.get(events[-1]["kind"], "done")
        interrupted = tuple(
            Quantity(read_fraction(event["instant"]), row["run"]["time_unit"])
            for event in events
            if event["kind"] == "task_interrupt"
        )
        phases, waits = _spans(row, events, model)
        visits = _visits(row, events, waits)
        result.append(
            TaskWork(plan, kind, target, status, phases, waits, interrupted, visits)
        )
    return tuple(result)


def group_health(row: Mapping, model: Model) -> tuple[GroupHealth, ...] | None:
    from netlab_model import read_fraction

    if "health" not in row:
        return None
    unit = row["run"]["time_unit"]
    steps = _steps(row, "group")
    result = []
    for entry in row["health"]:
        policy, kind, target = _facts(entry["group"])
        events = steps.get(member_key(entry["group"]), [])
        found = {
            read_fraction(event["instant"]): tuple(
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
                    UnhealthySpan(
                        _period(period, unit), found[read_fraction(period[0])]
                    )
                    for period in entry["broken"]
                ),
                tuple(
                    PhaseSpan(_period((start, end), unit), phase)
                    for start, end, phase in entry["drained"]
                ),
                _spans(row, events, model)[1],
            )
        )
    return tuple(result)


def campaign_courses(
    row: Mapping, stated: Iterable[Mapping]
) -> tuple[CampaignCourse, ...] | None:
    from netlab_model import read_fraction

    if "campaigns" not in row:
        return None
    unit = row["run"]["time_unit"]
    whole = {item["campaign"]: item for item in stated}
    named: dict[str, list[tuple[str, Any]]] = {}
    for event in row["events"]:
        if event["kind"] == "campaign_affected":
            names = named.setdefault(event["element"]["campaign"], [])
            names += _facts(event["targets"])

    def moment(value: Any) -> Quantity | None:
        from netlab_model import read_fraction

        return None if value is None else Quantity(read_fraction(value), unit)

    return tuple(
        CampaignCourse(
            entry["campaign"],
            whole[entry["campaign"]]["stages"],
            whole[entry["campaign"]]["targets"],
            tuple(
                CampaignStage(
                    item["stage"], Quantity(read_fraction(item["start"]), unit)
                )
                for item in entry["stages"]
            ),
            tuple(
                SickSpan(_period((start, stop), unit), ill, of)
                for start, stop, ill, of in entry["sick"]
            ),
            tuple(
                (Quantity(read_fraction(at), unit), count)
                for at, count in entry["affected"]
            ),
            tuple(named.get(entry["campaign"], ())),
            tuple(_period(period, unit) for period in entry["displaced"]),
            moment(entry["finished"]),
            entry["outcome"],
            moment(entry["end"]),
        )
        for entry in row["campaigns"]
    )


def field_value(form: Mapping) -> Any:
    """Read a recorded value. An answer has no null, so None is free for absence.

    The items of a list or a map have forms of their own.
    """
    from netlab_model import read_fraction

    if "number" in form:
        return read_fraction(form["number"])
    value = form.get("value")
    if isinstance(value, Mapping):
        return {key: field_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return tuple(map(field_value, value))
    return value


def field_values(row: Mapping) -> tuple[FieldValues, ...] | None:
    from netlab_model import read_fraction

    if "values" not in row:
        return None
    unit = row["run"]["time_unit"]
    return tuple(
        FieldValues(
            entry["field"],
            tuple(
                ValueStep(
                    _period((step["start"], step["stop"]), unit),
                    tuple(
                        ValueCount(field_value(item), item["count"])
                        for item in step["counts"]
                    ),
                )
                for step in entry["steps"]
            ),
            entry["most"],
            Quantity(read_fraction(entry["most_time"]), unit),
        )
        for entry in row["values"]
    )
