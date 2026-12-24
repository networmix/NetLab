"""Work, health and waits of a time run as view fields and as lines of text."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from fractions import Fraction
from typing import TYPE_CHECKING, Any

from ._time_work import covered_time, total
from .views import _exact, _fields, _number, _time_reason, json_value

if TYPE_CHECKING:
    from ._time_work import GroupHealth, PhaseSpan, TaskWork, WorkWait
    from .results import Quantity, TimeRun

_ROWS = 5
"""The most groups and wait reasons of a summary."""


def target_text(target: Any) -> str:
    """Name the element of a task or a group, such as ``S[1]`` or ``ab from A``."""
    if not isinstance(target, Mapping):
        return str(target)
    (_, name), *details = target.items()
    return " ".join([str(name), *(f"{key} {value}" for key, value in details)])


def member_text(member: Sequence[Any]) -> str:
    """Name a task by its plan and element, or a group by its policy and element."""
    name, _, target = member
    return f"{name} on {target_text(target)}"


def subject_text(reason: Mapping[str, Any]) -> str:
    """Name the domain, group, questions or members that a wait was for."""
    kind = reason["kind"]
    if kind == "limits":
        return reason["domain"]
    if kind == "health":
        return f"{reason['policy']} on {target_text(reason['group'][2])}"
    if kind == "gate":
        return ", ".join(check["question"] for check in reason["checks"])
    if kind == "order":
        return " and ".join(map(member_text, reason["members"]))
    return kind


def reason_text(reason: Mapping[str, Any]) -> str:
    """Name what a wait was for, by the fields of its recorded reason."""
    kind, subject = reason["kind"], subject_text(reason)
    if kind == "limits":
        return f"max_unavailable {reason['of']} of {subject}"
    if kind in ("health", "gate"):
        return f"{kind} {subject}"
    return f"order of {subject}" if kind == "order" else kind


def reading_text(reason: Mapping[str, Any]) -> str:
    """The values that a reason compares, or an empty text."""
    if reason["kind"] == "limits":
        return f"{reason['usage']} of {reason['limit']}"
    if reason["kind"] == "health":
        return f"{reason['bound']} {reason['value']} of {reason['limit']}"
    return ""


def _duration(amount: Quantity) -> str:
    return f"{_number(amount.amount)} {amount.unit}"


def _phases(spans: Iterable[PhaseSpan]) -> list[dict]:
    return [_fields(span, "interval", "phase") for span in spans]


def _waits(waits: Iterable[WorkWait], run: TimeRun) -> list[dict]:
    return [
        {
            "interval": json_value(wait.interval),
            "reason": _time_reason(wait.reason, run.rate_unit, run.time_unit),
            "text": " ".join(
                filter(None, (reason_text(wait.reason), reading_text(wait.reason)))
            ),
        }
        for wait in waits
    ]


def work_timeline(run: TimeRun) -> dict:
    """Every interval of each task and of each group, for one selected run."""
    return {
        "tasks": None
        if run.tasks is None
        else [
            {
                "task": json_value((task.plan, task.kind, task.target)),
                "status": task.status,
                "phases": _phases(task.phases),
                "waits": _waits(task.waits, run),
            }
            for task in run.tasks
        ],
        "health": None
        if run.health is None
        else [
            {
                "group": json_value((group.policy, group.kind, group.target)),
                "unhealthy": [
                    {
                        "interval": json_value(span.interval),
                        "breaches": [
                            _fields(breach, "bound", "index", "value", "limit")
                            for breach in span.breaches
                        ],
                    }
                    for span in group.unhealthy
                ],
                "drains": _phases(group.drains),
                "waits": _waits(group.waits, run),
            }
            for group in run.health
        ],
    }


def unhealthy_time(groups: Iterable[GroupHealth]) -> Fraction:
    """The time in which at least one group broke its policy."""
    return covered_time(
        (span.interval[0].amount, span.interval[1].amount)
        for group in groups
        for span in group.unhealthy
    )


def _held(tasks: Iterable[TaskWork], unit: str) -> list[dict]:
    """The time that tasks of each plan waited for one reason, longest first."""
    times: dict[tuple[str, str], Fraction] = {}
    members: dict[tuple[str, str], int] = {}
    for task in tasks:
        parts: dict[str, list[WorkWait]] = {}
        for wait in task.waits:
            parts.setdefault(reason_text(wait.reason), []).append(wait)
        for reason, waits in parts.items():
            key = task.plan, reason
            times[key] = times.get(key, Fraction(0)) + total(waits, unit).amount
            members[key] = members.get(key, 0) + 1
    rows = sorted(times.items(), key=lambda item: -item[1])
    return [
        {
            "plan": plan,
            "reason": reason,
            "time": _exact(time, unit),
            "tasks": members[plan, reason],
            "text": f"{plan} waited for {reason}: {_number(time)} {unit} "
            f"in {members[plan, reason]} task{'s'[: members[plan, reason] != 1]}",
        }
        for (plan, reason), time in rows
    ]


def work_view(run: TimeRun) -> dict | None:
    """What each plan finished and what held it, or None without maintenance."""
    if not run.plans:
        return None
    plans = []
    for plan in run.plans:
        left = (
            f", {count} {name.replace('_', ' ')}"
            for name in ("not_started", "not_finished")
            if (count := getattr(plan, name))
        )
        end = "" if plan.end is None else f", ended at {_duration(plan.end)}"
        plans.append(
            {
                **_fields(plan, "plan", "done", "not_started", "not_finished", "end"),
                "text": f"{plan.plan}: {plan.done} done{''.join(left)}{end}",
            }
        )
    waits = _held(run.tasks or (), run.time_unit)
    return {"plans": plans, "waits": waits[:_ROWS], "waits_omitted": len(waits[_ROWS:])}


def health_view(run: TimeRun) -> dict | None:
    """The groups that broke a policy, longest first, or None without policies."""
    if not run.health:
        return None
    unit = run.time_unit
    rows = []
    for group in run.health:
        if not (group.unhealthy or group.drains):
            continue
        unhealthy, drained = total(group.unhealthy, unit), total(group.drains, unit)
        waited = total(group.waits, unit)
        # The first interval shows which bound broke. The timeline has them all.
        breaches = group.unhealthy[0].breaches if group.unhealthy else ()
        bounds = ", ".join(f"{b.bound} {b.value} of {b.limit}" for b in breaches)
        parts = [
            f"unhealthy {_duration(unhealthy)}" + (f" ({bounds})" if bounds else ""),
            f"drained {_duration(drained)}" if group.drains else "",
            f"waited {_duration(waited)}" if group.waits else "",
        ]
        member = (group.policy, group.kind, group.target)
        rows.append(
            {
                "group": json_value(member),
                "unhealthy": json_value(unhealthy),
                "drained": json_value(drained),
                "waited": json_value(waited),
                "breaches": [
                    _fields(breach, "bound", "index", "value", "limit")
                    for breach in breaches
                ],
                "text": f"{member_text(member)}: {', '.join(filter(None, parts))}",
                "order": -unhealthy.amount,
            }
        )
    rows.sort(key=lambda row: row.pop("order"))
    return {
        "unhealthy": _exact(unhealthy_time(run.health), unit),
        "groups": rows[:_ROWS],
        "groups_omitted": len(rows[_ROWS:]),
        "group_count": len(run.health),
    }


def dispute_text(run: TimeRun) -> str | None:
    """Name the instant and the members whose order nothing decides."""
    reason = run.reason
    if run.status != "disputed" or not isinstance(reason, Mapping):
        return None
    instant = f"{_number(Fraction(reason['instant']))} {run.time_unit}"
    return f"disputed at {instant}: {reason_text(reason)}"


def work_lines(run: TimeRun, work: dict | None, health: dict | None) -> Iterator[str]:
    """Write the work and health fields of a summary."""
    if (dispute := dispute_text(run)) is not None:
        yield dispute
    for view, rows, omitted in (
        (work, "plans", None),
        (work, "waits", "waits_omitted"),
        (health, "groups", "groups_omitted"),
    ):
        if view is None:
            continue
        yield from (row["text"] for row in view[rows])
        if omitted is not None and view[omitted]:
            yield f"{view[omitted]} more {rows} not shown"
