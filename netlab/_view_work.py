"""Work, health and waits of a time run as view fields and as lines of text."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from fractions import Fraction
from typing import TYPE_CHECKING, Any

from ._time_work import covered_time, total, unhealthy_time
from .views import _exact, _fields, _time_reason, _time_text, json_value

if TYPE_CHECKING:
    from ._time_work import (
        CampaignCourse,
        FieldValues,
        PhaseSpan,
        RunFinish,
        TaskWork,
        WorkWait,
    )
    from .results import Quantity, TimeRun, TimeStudy

_ROWS = 5
_FIRST, _LAST = 8, 4
"""The rows of a schedule that a summary keeps at each end."""
"""The most groups and wait reasons of a summary."""


def target_text(target: Any) -> str:
    """Name an element, such as ``S[1]``, ``ab from A`` or ``ab between A and B``."""
    if not isinstance(target, Mapping):
        return str(target)
    parts = [str(target["link"])]
    if "from" in target:
        parts.append(f"from {target['from']}")
    if "ends" in target:
        parts.append(f"between {' and '.join(target['ends'])}")
    return " ".join(parts)


def names_text(names: Sequence[str]) -> str:
    """Give the first three names and count the others."""
    more = f" and {len(names) - 3} more" if names[3:] else ""
    return f"{', '.join(names[:3])}{more}"


def targets_text(targets: Iterable[Sequence[Any]]) -> str:
    return names_text([target_text(name) for _, name in targets])


def member_text(member: Sequence[Any]) -> str:
    """Name a task by its plan and element, or a group by its policy and element."""
    name, _, target = member
    return f"{name} on {target_text(target)}"


_NOT_WRITTEN = "not written"
_SUBJECTS = {"require": "bound", "campaign": "campaign"}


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
    if kind == "parallel":
        return "max_parallel"
    return str(reason[_SUBJECTS[kind]]) if kind in _SUBJECTS else kind


def reason_text(reason: Mapping[str, Any]) -> str:
    """Name what a wait was for, by the fields of its recorded reason."""
    kind, subject = reason["kind"], subject_text(reason)
    if kind == "limits":
        return f"max_unavailable {reason['of']} of {subject}"
    if kind == "parallel":
        return f"{subject} of {reason['plan']}"
    if kind in ("health", "gate", "require", "campaign"):
        return f"{kind} {subject}"
    return f"order of {subject}" if kind == "order" else kind


def reading_text(reason: Mapping[str, Any]) -> str:
    """The values that a reason compares, or an empty text."""
    if reason["kind"] == "limits":
        return f"{reason['usage']} of {reason['limit']}"
    if reason["kind"] == "parallel":
        return str(reason["limit"])
    if reason["kind"] == "require":
        return f"{reason['value']} of {reason['limit']}"
    if reason["kind"] == "health":
        return f"{reason['bound']} {reason['value']} of {reason['limit']}"
    return ""


def _duration(amount: Quantity) -> str:
    return _time_text(amount.amount, str(amount.unit))


def _phases(spans: Iterable[PhaseSpan]) -> list[dict]:
    return [
        {
            **_fields(span, "interval", "phase"),
            **(
                {}
                if span.values is None
                else {"set": {k: _value_form(v) for k, v in span.values.items()}}
            ),
        }
        for span in spans
    ]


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
                "interrupted": json_value(task.interrupted),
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
        "campaigns": None
        if run.campaigns is None
        else [
            {
                **_fields(
                    course,
                    "campaign",
                    "stage_count",
                    "target_count",
                    "displaced",
                    "finished",
                    "outcome",
                    "end",
                ),
                "stages": [_fields(item, "stage", "start") for item in course.stages],
                "sick": [
                    _fields(span, "interval", "ill", "of") for span in course.sick
                ],
                "affected": [
                    {"instant": json_value(at), "affected": count}
                    for at, count in course.affected
                ],
                "affected_targets": json_value(course.affected_targets),
            }
            for course in run.campaigns
        ],
        "values": None
        if run.values is None
        else [
            {
                **_fields(field, "field", "most", "most_time"),
                "steps": [
                    {
                        "interval": json_value(step.interval),
                        "counts": [
                            {**_value_form(item.value), "count": item.count}
                            for item in step.counts
                        ],
                    }
                    for step in field.steps
                ],
            }
            for field in run.values
        ],
    }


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
            "text": f"{plan} waited for {reason}: {_time_text(time, unit)} "
            f"in {members[plan, reason]} task{'s'[: members[plan, reason] != 1]}",
        }
        for (plan, reason), time in rows
    ]


_OUTCOMES = {
    "interrupted": "interrupted by a failure",
    "returned": "sent back to wait",
    "not_finished": "not finished",
    "not_started": "not started",
    "withdrawn": "no longer needed",
}


def _held_text(waits: Iterable[WorkWait], unit: str) -> str:
    """What one piece of work waited for, longest first."""
    times: dict[str, Fraction] = {}
    for wait in waits:
        start, stop = (end.amount for end in wait.interval)
        reason = reason_text(wait.reason)
        times[reason] = times.get(reason, Fraction(0)) + stop - start
    return ", ".join(
        f"{reason} {_time_text(time, unit)}"
        for reason, time in sorted(times.items(), key=lambda item: -item[1])
    )


def schedule_view(run: TimeRun) -> list[dict]:
    """Each time that work was under way, in the order of its start.

    The targets of one plan that worked over the same interval, with the same
    values and the same waits, share a row. Work that never began comes last.
    """
    found: dict[tuple, dict] = {}
    for task in run.tasks or ():
        for visit in task.visits:
            start, stop = visit.interval or (None, None)
            values = visit.values or {}
            sets = ", ".join(f"{k}={value_text(v)}" for k, v in values.items())
            waits = _waits(visit.waits, run)
            # Only the same values and waits are one row, not those that read alike.
            same = json.dumps(
                [[(k, _value_form(v)) for k, v in values.items()], waits],
                sort_keys=True,
            )
            key = task.plan, start, stop, visit.outcome, same
            row = found.setdefault(
                key,
                {
                    "plan": task.plan,
                    "targets": [],
                    "start": json_value(start),
                    "end": json_value(stop),
                    "outcome": visit.outcome,
                    "set": {k: _value_form(v) for k, v in values.items()},
                    "waits": waits,
                    "cells": [
                        task.plan,
                        "",
                        "" if start is None else _duration(start),
                        "" if stop is None else _duration(stop),
                        _OUTCOMES.get(visit.outcome, ""),
                        sets,
                        _held_text(visit.waits, run.time_unit),
                    ],
                },
            )
            row["targets"].append((task.kind, task.target))
    rows = sorted(
        found.items(),
        key=lambda item: (item[0][1] is None, item[0][1].amount if item[0][1] else 0),
    )
    for _, row in rows:
        row["cells"][1] = targets_text(row["targets"])
        row["targets"] = json_value(row["targets"])
    return [row for _, row in rows]


_COLUMNS = ("work", "on", "from", "to", "", "sets", "waited for")


def schedule_lines(rows: Sequence[Mapping], *, whole: bool = False) -> Iterator[str]:
    """Write the rows of a schedule as a table, or its two ends if it is long."""
    from ._view_summary import _table

    if all(row["start"] is None for row in rows):
        return  # The counts of the plan and the waits say as much.
    cut = 0 if whole else len(rows) - _FIRST - _LAST
    shown = [*rows[:_FIRST], *rows[-_LAST:]] if cut > 0 else rows
    table = [list(_COLUMNS), *(row["cells"] for row in shown)]
    kept = [i for i in range(len(_COLUMNS)) if any(row[i] for row in table[1:])]
    lines = _table([[row[i] for i in kept] for row in table])
    for index, line in enumerate(lines):
        if cut > 0 and index == _FIRST + 1:
            hidden = rows[_FIRST:-_LAST]
            tasks = sum(len(row["targets"]) for row in hidden)
            yield (
                f"  {cut} more row{'s'[: cut != 1]} not shown, "
                f"with {tasks} task{'s'[: tasks != 1]}"
            )
        yield line


def finish_text(finish: RunFinish) -> str:
    """Say whether one run met its deadline, and by how much."""
    if finish.status == "stopped":
        return "not known, the run stopped before it"
    if finish.status == "closed":
        return "missed, a campaign was closed"
    if finish.end is None:
        return "missed, the work was not over when the run ended"
    unit = str(finish.end.unit)
    apart = finish.finish_by.amount - finish.end.amount
    if finish.status == "late":
        return f"missed, work ended {_time_text(-apart, unit)} late"
    if not apart:
        return "met, work ended just then"
    return f"met, work ended {_time_text(apart, unit)} before"


def finish_line(finish: RunFinish) -> str:
    """The deadline of one run and how it stood against it."""
    return f"finish_by {_duration(finish.finish_by)}: {finish_text(finish)}"


_FINISHED = {
    "in_time": "Met",
    "late": "Late",
    "unfinished": "Not finished",
    "closed": "Closed",
    "stopped": "Not reached",
}


def _finish_facts(
    found: Sequence[RunFinish],
    bounds: Sequence[Fraction],
    counts: Mapping[str, int],
    latest: Quantity | None,
) -> list[dict]:
    """The deadline, and how the runs stood against it."""
    from ._view_summary import _count, _fact, _written

    def lasted(amount: Fraction, unit: str) -> dict:
        return _written(amount, _time_text(amount, unit), unit)

    due = found[0].finish_by
    facts = [_fact("finish_by", lasted(due.amount, str(due.unit)))]
    if len(found) == 1:
        (finish,) = found
        facts.append(_fact(None, _FINISHED[finish.status]))
        if finish.end is not None and finish.status in ("late", "in_time"):
            apart = finish.finish_by.amount - finish.end.amount
            label = "Late by" if apart < 0 else "Time left"
            facts.append(_fact(label, lasted(abs(apart), str(finish.end.unit))))
        return facts
    low, high = bounds
    runs = _count(None, len(found), "runs")
    if counts["stopped"] != len(found):
        if low == high:
            met = _fact("Met", _exact(low), bound="exact", count=runs)
        elif not low:
            met = _fact("Met", _exact(high), bound="at_most", count=runs)
        elif high == 1:
            met = _fact("Met", _exact(low), bound="at_least", count=runs)
        else:
            span = {"low": _exact(low), "high": _exact(high), "level": None}
            met = _fact("Met", interval=span, count=runs)
        facts.append(met)
    facts += [
        _fact(_FINISHED[name], count=_count(counts[name], len(found), "runs"))
        for name in ("late", "unfinished", "closed", "stopped")
        if counts[name]
    ]
    if latest is not None and counts["late"]:
        late = lasted(latest.amount, str(latest.unit))
        facts.append(_fact("Late by", late, bound="at_most"))
    return facts


def finish_parts(study: TimeStudy) -> tuple[dict, list[dict]] | None:
    """In what share of its runs a study met ``finish_by``, or None without one.

    The view comes with the same as facts for a page. ``most_late`` needs the end of
    the work in every run, since one without an end can be later than all the others.
    """
    from ._view_summary import _percents

    runs = [run for run in study.runs if run.weight]
    found = [finish for run in runs if (finish := run.finish) is not None]
    if not found or (bounds := study.in_time_bounds) is None:
        return None
    counts = {
        name: sum(finish.status == name for finish in found)
        for name in ("in_time", "late", "unfinished", "closed", "stopped")
    }
    latest = max(
        (f.late for f in found if f.late is not None),
        key=lambda late: late.amount,
        default=None,
    )
    if any(f.late is None for f in found):
        latest = None
    if len(found) == 1:
        text = finish_text(found[0])
    else:
        low, high = _percents(bounds)
        if bounds[0] == bounds[1]:
            text = f"met in {low} of runs"
        elif counts["stopped"] == len(found):
            text = "not known"
        elif not bounds[0]:
            text = f"met in at most {high} of runs"
        elif bounds[1] == 1:
            text = f"met in at least {low} of runs"
        else:
            text = f"met in {low} to {high} of runs"
        if counts["late"]:
            text += (
                f", late in {counts['late']} of {len(found)}"
                if latest is None
                else f", at most {_duration(latest)} late"
            )
        for name, what in (
            ("unfinished", "the work was not over at the end"),
            ("closed", "a campaign was closed"),
            ("stopped", "the run stopped before it"),
        ):
            if counts[name]:
                text += f", {what} in {counts[name]} of {len(found)}"
    view = {
        "finish_by": json_value(found[0].finish_by),
        "in_time": None if study.in_time is None else _exact(study.in_time),
        "in_time_bounds": [_exact(share) for share in bounds],
        "runs": counts,
        "most_late": json_value(latest),
        "slack": json_value(found[0].slack) if len(found) == 1 else None,
        "text": f"finish_by {_duration(found[0].finish_by)}: {text}",
    }
    return view, _finish_facts(found, bounds, counts, latest)


def finish_view(study: TimeStudy) -> dict | None:
    """In what share of its runs a study met ``finish_by``, or None without one."""
    found = finish_parts(study)
    return None if found is None else found[0]


def work_view(run: TimeRun) -> dict | None:
    """What each plan finished and what held it, or None without maintenance."""
    if not run.plans:
        return None
    plans = []
    stopped: dict[str, int] = {}
    for task in run.tasks or ():
        stopped[task.plan] = stopped.get(task.plan, 0) + len(task.interrupted)
    for plan in run.plans:
        interrupted = stopped.get(plan.plan, 0)
        left = (
            f", {count} {name.replace('_', ' ')}"
            for name in ("not_started", "not_finished")
            if (count := getattr(plan, name))
        )
        end = "" if plan.end is None else f", ended at {_duration(plan.end)}"
        plans.append(
            {
                **_fields(plan, "plan", "done", "not_started", "not_finished", "end"),
                "interrupted": interrupted,
                "text": f"{plan.plan}: {plan.done} done{''.join(left)}"
                + (f", {interrupted} interrupted" if interrupted else "")
                + end,
            }
        )
    waits = _held(run.tasks or (), run.time_unit)
    return {
        "plans": plans,
        "schedule": schedule_view(run),
        "waits": waits[:_ROWS],
        "waits_omitted": len(waits[_ROWS:]),
    }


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


def _value_form(value: Any) -> dict:
    """Write a value as answers do, so that 4.1, its text and absence differ."""
    from netlab_model import fraction_text

    if value is None:
        return {"absent": True}
    if isinstance(value, Fraction):
        return {"number": fraction_text(value, ratio=True)}
    if isinstance(value, Mapping):
        return {"value": {key: _value_form(item) for key, item in value.items()}}
    if isinstance(value, tuple):
        return {"value": [_value_form(item) for item in value]}
    return {"value": value}


def value_key(value: Any) -> str:
    """A key that only the same value of the same type has."""
    return json.dumps(_value_form(value), sort_keys=True)


def value_text(value: Any) -> str:
    """Write a value, in quotes where a text would read as another value."""
    from netlab_model import fraction_text, number_display

    if value is None:
        return _NOT_WRITTEN
    if isinstance(value, Fraction):
        reading = number_display(value)
        return reading.text if reading.exact else fraction_text(value)
    if (
        isinstance(value, str)
        and value != _NOT_WRITTEN
        and value == value.strip()
        and not set(value) & set(',;="')
    ):
        for read in (json.loads, Fraction):
            try:
                read(value)
            except (ValueError, ZeroDivisionError):
                continue
            break
        else:
            return value
    return _item_text(value)


def _item_text(value: Any) -> str:
    """Write a value as JSON, with its exact numbers as they read alone."""
    if isinstance(value, Mapping):
        items = (f"{_item_text(key)}: {_item_text(v)}" for key, v in value.items())
        return f"{{{', '.join(items)}}}"
    if isinstance(value, tuple):
        return f"[{', '.join(map(_item_text, value))}]"
    if isinstance(value, Fraction):
        return value_text(value)
    return json.dumps(value, ensure_ascii=False)


def _value_spread(field: FieldValues, unit: str) -> list[dict]:
    """The most targets that had each value, and for how long any had it."""
    found: dict[str, dict] = {}
    for step in field.steps:
        start, stop = (end.amount for end in step.interval)
        targets = sum(item.count for item in step.counts)
        for item in step.counts:
            entry = found.setdefault(
                value_key(item.value),
                {
                    **_value_form(item.value),
                    "most": 0,
                    "targets": targets,
                    "time": Fraction(0),
                    "text": value_text(item.value),
                },
            )
            entry["most"] = max(entry["most"], item.count)
            entry["time"] += stop - start
    return [
        {
            **entry,
            "time": _exact(entry["time"], unit),
            "text": f"{entry['text']} on at most {entry['most']} of "
            f"{entry['targets']}, {_time_text(entry['time'], unit)}",
        }
        for entry in found.values()
    ]


def affected_count(course: CampaignCourse) -> int:
    """How many different targets were unhealthy with the values of the campaign."""
    return course.affected[-1][1] if course.affected else 0


def _stages_text(course: CampaignCourse) -> str:
    """How many stages began, and when the last few of them did."""
    text = f"{len(course.stages)} of {course.stage_count} stages began"
    times = [_duration(stage.start) for stage in course.stages]
    if not times:
        return text
    return f"{text} ({', '.join(['…'] * (len(times) > 3) + times[-3:])})"


def campaigns_view(run: TimeRun) -> dict | None:
    """How each campaign ended and the values it left, or None without campaigns."""
    if not run.campaigns:
        return None
    unit = run.time_unit
    courses = []
    for course in run.campaigns:
        sick = total(course.sick, unit)
        peak = max(course.sick, key=lambda span: span.ill, default=None)
        displaced = covered_time((a.amount, b.amount) for a, b in course.displaced)
        first = course.finished
        affected = affected_count(course)
        parts = [
            course.outcome.replace("_", " ")
            + ("" if course.end is None else f" at {_duration(course.end)}"),
            _stages_text(course),
            f"first finished at {_duration(first)}"
            if first is not None and first != course.end
            else "",
            f"sick {_duration(sick)} (at most {peak.ill} of {peak.of} targets, "
            f"from {_duration(peak.interval[0])})"
            if peak
            else "",
            f"{affected} of {course.target_count} targets affected: "
            f"{targets_text(course.affected_targets)}"
            if affected
            else "",
            f"displaced {_time_text(displaced, unit)}" if displaced else "",
        ]
        courses.append(
            {
                **_fields(
                    course, "campaign", "stage_count", "finished", "outcome", "end"
                ),
                "stages_begun": len(course.stages),
                "sick": json_value(sick),
                "most_ill": None
                if peak is None
                else {
                    **_fields(peak, "ill", "of"),
                    "start": json_value(peak.interval[0]),
                },
                "target_count": course.target_count,
                "affected": affected,
                "displaced": _exact(displaced, unit),
                "text": f"{course.campaign}: {', '.join(filter(None, parts))}",
            }
        )
    values = []
    for field in run.values or ():
        spread = _value_spread(field, unit)
        shown, rest = spread[:_ROWS], len(spread[_ROWS:])
        texts = [entry["text"] for entry in shown]
        if rest:
            texts.append(f"{rest} more values")
        many = f"{field.most} value{'s'[: field.most != 1]}"
        values.append(
            {
                **_fields(field, "field", "most", "most_time"),
                "values": shown,
                "values_omitted": rest,
                "text": f"{field.field}: at most {many} at once, "
                f"{_duration(field.most_time)}; {'; '.join(texts)}",
            }
        )
    return {"campaigns": courses, "values": values}


def dispute_text(run: TimeRun) -> str | None:
    """Name the instant and the members whose order nothing decides."""
    from netlab_model import read_fraction

    reason = run.reason
    if run.status != "disputed" or not isinstance(reason, Mapping):
        return None
    instant = _time_text(read_fraction(reason["instant"]), run.time_unit)
    return f"disputed at {instant}: {reason_text(reason)}"


def work_lines(
    run: TimeRun,
    work: dict | None,
    health: dict | None,
    campaigns: dict | None,
    *,
    whole: bool = False,
) -> Iterator[str]:
    """Write the campaign, work and health fields of a summary.

    With ``whole`` the schedule has all its rows.
    """
    if (dispute := dispute_text(run)) is not None:
        yield dispute
    for view, rows, omitted in (
        (campaigns, "campaigns", None),
        (campaigns, "values", None),
        (work, "plans", None),
        (work, "waits", "waits_omitted"),
        (health, "groups", "groups_omitted"),
    ):
        if view is None:
            continue
        yield from (row["text"] for row in view[rows])
        if rows == "plans":
            yield from schedule_lines(view["schedule"], whole=whole)
        if omitted is not None and view[omitted]:
            yield f"{view[omitted]} more {rows} not shown"
