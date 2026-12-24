"""Time evidence shown in Case, using the checked run's events and observations."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from decimal import Context, Decimal
from fractions import Fraction
from itertools import pairwise
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import unquote

from ._screen_data import Object, failure_spans
from ._screen_study import _quantity
from ._time_work import field_value, member_key
from ._view_summary import _element_text, tunnel_texts
from ._view_work import (
    affected_count,
    dispute_text,
    finish_line,
    member_text,
    names_text,
    reading_text,
    reason_text,
    subject_text,
    target_text,
    targets_text,
    value_key,
    value_text,
)
from .results import Quantity, TimeRun
from .views import _number, _time_reason, _unit_text, json_value

if TYPE_CHECKING:
    from netlab_model import Model

    from ._time_work import CampaignCourse, FieldValues, GroupHealth, TaskWork

_Phase = Callable[[str, str, int], str]
"""The action of a phase, by its section, the name of its record and its number."""

_COLOURS = 3
"""The most values of a field with a colour of their own."""
_ROWS = 200
"""The most elements with a track of their own."""
_TASK_EVENTS = {
    "task_start": "Maintenance starts",
    "task_phase": "Maintenance phase",
    "task_wait": "Maintenance waits",
    "task_return": "Maintenance returns to the queue",
    "task_end": "Maintenance ends",
    "task_interrupt": "A failure interrupts maintenance",
    "task_withdrawn": "Maintenance is no longer needed",
    "task_never_started": "Maintenance did not start",
    "task_still_running": "Maintenance still running",
}
_HEALTH_EVENTS = {
    "health_broken": "Health breaks",
    "health_restored": "Health returns",
    "health_wait": "Drain waits",
    "health_phase": "Drain phase",
    "health_end": "Drain ends",
}
_FAILURE_EVENTS = {
    "outage_notice": "Outage announced",
    "outage_start": "Outage starts",
    "outage_end": "Outage ends",
    "failed": "Failure starts",
    "repaired": "Failure ends",
}
_CAMPAIGN_EVENTS = {
    "campaign_stage": "stage {stage} begins",
    "campaign_sick": "{ill} of {of} targets unhealthy: {names}",
    "campaign_affected": "{affected} different targets unhealthy so far, new: {names}",
    "campaign_well": "healthy again",
    "campaign_displaced": "displaced by later campaigns",
    "campaign_restored": "restored",
    "campaign_closed": "closed in stage {stage}",
    "campaign_finished": "finished in stage {stage}",
}
EVENT_KINDS = {
    *_TASK_EVENTS,
    *_HEALTH_EVENTS,
    *_FAILURE_EVENTS,
    *_CAMPAIGN_EVENTS,
    "demand_change",
    "tunnel_down",
    "tunnels_installed",
}
"""The kinds of events that have a sentence of their own."""
_BOUNDS = {
    "max_loss": "loss",
    "max_loss_ratio": "lost share",
    "max_utilization": "utilization",
    "max_delay": "delay",
}


def _gate_details(
    reason: Any, rate_unit: str, time_unit: str, decision: str, task: str = ""
) -> list[str]:
    if not isinstance(reason, Mapping) or reason.get("kind") != "gate":
        return []
    details = []
    for check in _time_reason(reason, rate_unit, time_unit)["checks"]:
        target = f" for {task}" if task else ""
        lead = f"Maintenance gate {check['question']} {decision}{target}"
        if check.get("message"):
            details.append(f"{lead}. {check['message']}")
        for witness in check.get("violations", ()):
            observed, limit = witness["value"], witness["limit"]
            unit = f" {_unit_text(observed['unit'])}" if observed["unit"] else ""
            bound = _BOUNDS[witness["bound"]]
            subject = witness.get("demands")
            at = f" for {subject}" if subject else ""
            details.append(
                f"{lead}. Observed {bound}{at} {number_text(Fraction(observed['exact']))}{unit}, "
                f"limit {number_text(Fraction(limit['exact']))}{unit}."
            )
    return list(dict.fromkeys(details))


def phase_reader(model: Model) -> _Phase:
    """Read what each phase of a plan or a policy does, as its author wrote it."""

    def action(section: str, name: str, phase: int) -> str:
        table = getattr(model, section)
        phases = table.effective_at("phases", int(table.rows((name,))[0]))[0]
        if not phases:
            return "no phases"
        written = phases[phase]
        return next(
            f"{key}: {written[key]}" for key in ("effect", "drain") if key in written
        )

    return action


def _reason_text(reason: Mapping[str, Any]) -> str:
    return " ".join(filter(None, (reason_text(reason), reading_text(reason))))


def _work_text(event: Mapping[str, Any], action: _Phase) -> str:
    kind = event["kind"]
    is_task = kind in _TASK_EVENTS
    member = event["element"]["task" if is_task else "group"]
    text = f"{(_TASK_EVENTS | _HEALTH_EVENTS)[kind]} for {member_text(member)}"
    if "reason" in event:
        return f"{text}: {_reason_text(event['reason'])}"
    if "set" in event:
        return f"{text}: {_set_text(event['set'])}"
    if "phase" in event:
        section = "maintenance" if is_task else "health"
        return f"{text}: {action(section, member[0], event['phase'])}"
    if "breaches" in event and kind == "health_broken":
        return f"{text}: {_breaches_text(event['breaches'])}"
    return text


def _set_text(values: Mapping[str, Mapping[str, Any]]) -> str:
    return ", ".join(
        f"{name} {value_text(field_value(form))}" for name, form in values.items()
    )


def _campaign_text(event: Mapping[str, Any]) -> str:
    # Stages count from zero in an answer and from one for a reader.
    facts = {
        **event,
        "stage": event.get("stage", 0) + 1,
        "names": targets_text(event.get("targets", ())),
    }
    text = _CAMPAIGN_EVENTS[event["kind"]].format_map(facts)
    return f"Campaign {event['element']['campaign']}: {text}"


def _breaches_text(breaches: Iterable[Mapping[str, Any]]) -> str:
    return ", ".join("{bound} {value} of {limit}".format_map(row) for row in breaches)


def _notice_text(event: Mapping[str, Any]) -> str:
    """When an announced outage starts and ends, if it ends within the run."""
    unit = event["instant"].unit
    start, end = (
        None if at is None else Quantity(Fraction(at), unit)
        for at in (event["start"], event.get("end"))
    )
    until = "to the end of the run" if end is None else f"to {instant_text(end)}"
    return f"from {instant_text(cast(Quantity, start))} {until}"


def _event_text(event: Mapping[str, Any], action: _Phase) -> str | None:
    kind = event["kind"]
    if kind in _TASK_EVENTS or kind in _HEALTH_EVENTS:
        return _work_text(event, action)
    if kind in _CAMPAIGN_EVENTS:
        return _campaign_text(event)
    if kind in _FAILURE_EVENTS:
        cause = (
            event.get("cause", {}).get("cause", {})
            if kind.startswith("outage_")
            else {}
        )
        target = cause.get("element", event["element"])
        text = f"{_FAILURE_EVENTS[kind]} for {_element_text(target)}"
        return f"{text}: {_notice_text(event)}" if kind == "outage_notice" else text
    if kind == "tunnel_down":
        tunnel = tunnel_texts(event)["text"]["tunnel"]
        return f"Tunnel breaks on {_element_text(event['cause'])}. {tunnel}"
    if kind == "tunnels_installed":
        domain = event["element"]["domain"]
        return (
            f"Controller cycle {event['cycle']} installed in {domain}. "
            f"Read at {instant_text(event['read'])}, "
            f"{len(event['removed'])} tunnels removed and {len(event['added'])} added"
        )
    if kind == "stop":
        return None  # The details of the run say why it stopped.
    return f"{kind} for {_element_text(event['element'])}"


def number_text(value: Fraction, digits: int = 4) -> str:
    """Write a number exactly if 12 digits allow it, or rounded as the axis does."""
    if not (text := _number(value)).startswith("about "):
        return text
    context = Context(prec=max(digits, len(str(int(abs(value))))))
    top, bottom = Decimal(value.numerator), Decimal(value.denominator)
    number = context.divide(top, bottom).normalize(context)
    return f"{number:{'f' if -5 < number.adjusted() < 12 else 'e'}}"


def instant_text(at: Quantity) -> str:
    return f"{number_text(at.amount)} {at.unit}"


def _period_text(start: Fraction, stop: Fraction, unit: str) -> str:
    """Write the bounds of an interval, with the digits that tell them apart."""
    digits, first, last = 4, number_text(start), number_text(stop)
    while first == last and start != stop:
        digits += 1
        first, last = number_text(start, digits), number_text(stop, digits)
    return f"[{first}, {last}) {unit}"


def _bar(
    kind: str, interval: tuple[Quantity, Quantity], text: str, **more: object
) -> Object:
    start, stop = interval
    return dict(
        kind=kind,
        start=_quantity(start.amount, str(start.unit)),
        stop=_quantity(stop.amount, str(stop.unit)),
        period=_period_text(start.amount, stop.amount, str(start.unit)),
        text=text,
        **more,
    )


def _task_bars(task: TaskWork, action: _Phase) -> list[Object]:
    member = member_text((task.plan, task.kind, task.target))
    bars = [
        _bar(
            "wait",
            wait.interval,
            f"{member} waits: {_reason_text(wait.reason)}",
            reason=(
                wait.reason["kind"],
                reason_text(wait.reason),
                subject_text(wait.reason),
            ),
        )
        for wait in task.waits
    ]
    for span in task.phases:
        text = action("maintenance", task.plan, span.phase)
        sets = "".join(
            f"{name} {value_text(value)}, "
            for name, value in (span.values or {}).items()
        )
        kind = {"effect: down": "down", "no phases": "service"}.get(text, "work")
        cut = span.interval[1] in task.interrupted
        ending = ", interrupted by a failure" if cut else ""
        bars.append(
            _bar(
                kind, span.interval, f"{member}, {sets}{text}{ending}", interrupted=cut
            )
        )
    return bars


def _group_bars(group: GroupHealth, action: _Phase) -> list[Object]:
    name = member_text((group.policy, group.kind, group.target))
    return [
        *(
            _bar(
                "unhealthy",
                span.interval,
                f"{name}, unhealthy: "
                + ", ".join(f"{b.bound} {b.value} of {b.limit}" for b in span.breaches),
            )
            for span in group.unhealthy
        ),
        *(
            _bar("held", wait.interval, f"{name} waits: {_reason_text(wait.reason)}")
            for wait in group.waits
        ),
        *(
            _bar(
                "drained",
                span.interval,
                f"{name}, {action('health', group.policy, span.phase)}",
            )
            for span in group.drains
        ),
    ]


def _bounds(bar: Object) -> tuple[Fraction, Fraction]:
    return Fraction(bar["start"]["exact"]), Fraction(bar["stop"]["exact"])


def _profile(bars: list[Object], unit: str) -> tuple[list[Object], list[Object]]:
    """Count what the elements of a group do together, and what most of them wait for."""
    changes: dict[Fraction, Counter[tuple[str, tuple[str, str, str]]]] = {}
    for bar in bars:
        key = bar["kind"], bar.get("reason", ("", "", ""))
        for at, sign in zip(_bounds(bar), (1, -1), strict=True):
            changes.setdefault(at, Counter())[key] += sign
    steps: list[Object] = []
    waits: list[Object] = []
    now: Counter[tuple[str, tuple[str, str, str]]] = Counter()
    for start, stop in pairwise(sorted(changes)):
        now.update(changes[start])
        counts = {
            kind: sum(count for (name, _), count in now.items() if name == kind)
            for kind in ("failed", "unhealthy", "drained", "work", "down", "service")
        }
        if any(counts.values()):
            if steps and (steps[-1]["counts"], steps[-1]["stop"]) == (counts, start):
                steps[-1]["stop"] = stop
            else:
                steps.append(dict(start=start, stop=stop, counts=counts))
        # The limits of several domains are one answer to "what holds them".
        held: Counter[str] = Counter()
        for (kind, reason), n in now.items():
            if kind == "wait":
                held[reason[0]] += n
        if held and (count := max(held.values())):
            most = min(name for name, n in held.items() if n == count)
            reasons = {
                reason
                for (kind, reason), n in now.items()
                if (kind, reason[0]) == ("wait", most) and n
            }
            if waits and (waits[-1]["reason"], waits[-1]["stop"]) == (most, start):
                waits[-1]["stop"] = stop
                waits[-1]["counts"].add(count)
                waits[-1]["reasons"] |= reasons
            else:
                waits.append(
                    dict(
                        start=start,
                        stop=stop,
                        reason=most,
                        counts={count},
                        reasons=reasons,
                    )
                )
    for wait in waits:
        counts, reasons = wait.pop("counts"), sorted(wait.pop("reasons"))
        low, high = min(counts), max(counts)
        many = str(high) if low == high else f"{low} to {high}"
        more = f" and {len(reasons) - 1} more" if reasons[1:] else ""
        _, text, subject = reasons[0]
        wait["label"] = f"{many} wait: {subject}{more}"
        wait["text"] = f"{many} wait: {text}{more}"
    for item in (*steps, *waits):
        start, stop = item["start"], item["stop"]
        item["period"] = _period_text(start, stop, unit)
        item["start"], item["stop"] = _quantity(start, unit), _quantity(stop, unit)
    return steps, waits


def _groups(rows: list[Object], unit: str) -> list[Object]:
    """Sum up the rows of each plan, and of each policy without a plan."""
    found: dict[str, list[Object]] = {}
    for row in rows:
        found.setdefault(row["group"], []).append(row)
    result = []
    for name, members in found.items():
        steps, waits = _profile([bar for row in members for bar in row["bars"]], unit)
        result.append(dict(name=name, members=len(members), steps=steps, waits=waits))
    return result


def _failures(run: TimeRun) -> tuple[Object | None, list[Object]]:
    """Sum up when each element was failed. A later line has every one of them."""
    covered, unit = run.covered[1], run.time_unit
    found: dict[str, list[Object]] = {}
    for cause, start, stop in failure_spans(run._row):
        name = _element_text(cause["element"])
        interval = (
            Quantity(start, unit),
            covered if stop is None else Quantity(stop, unit),
        )
        text = f"{name} {cause['effect']}, {unquote(cause['failure'])}"
        found.setdefault(name, []).append(_bar("failed", interval, text))
    rows = [
        dict(name=name, group="failures", bars=bars) for name, bars in found.items()
    ]
    if not rows:
        return None, rows
    (group,) = _groups(rows, unit)
    omitted = len(rows[_ROWS:])
    return {**group, "rows": rows[:_ROWS], "rows_omitted": omitted}, rows


def _campaign_track(
    course: CampaignCourse, covered: Quantity, rows: list[Object], omitted: int
) -> Object:
    """Draw the stages of a campaign, and when it was unhealthy or displaced.

    ``rows`` are the targets that were unhealthy with its values at some time.
    """
    name, count = course.campaign, course.stage_count
    starts = [item.start for item in course.stages]
    # The last stage lasts until the campaign ends in some way.
    stops = [*starts[1:], course.end or covered] if starts else []
    bars = [
        _bar(
            "stage",
            (start, stop),
            f"{name}, stage {item.stage + 1} of {count}",
            label=f"stage {item.stage + 1}",
        )
        for item, start, stop in zip(course.stages, starts, stops, strict=True)
        if start.amount < stop.amount
    ]
    bars += [
        _bar("displaced", interval, f"{name}, displaced by later campaigns")
        for interval in course.displaced
    ]
    bars += [
        _bar("unhealthy", s.interval, f"{name}, {s.ill} of {s.of} targets unhealthy")
        for s in course.sick
    ]
    ending = "" if course.end is None else f" at {instant_text(course.end)}"
    affected = affected_count(course)
    notes = [f"{course.outcome.replace('_', ' ')}{ending}"]
    if affected:
        notes.append(f"{affected} of {course.target_count} targets affected")
    return dict(name=name, notes=notes, bars=bars, rows=rows, rows_omitted=omitted)


def _affected_rows(
    run: TimeRun, course: CampaignCourse, rows: dict[tuple[str, str, str], list[Object]]
) -> tuple[list[Object], int]:
    """Give each target that the campaign affected one line with its health and work.

    The work is that of the campaign's plans. A target may have needed none. Then
    its line has only its health, and not the work of another campaign.
    """
    (plans,) = (
        item["plans"] for item in run._campaigns if item["campaign"] == course.campaign
    )
    joined = []
    for kind, target in course.affected_targets[:_ROWS]:
        name, item = target_text(target), (kind, member_key(target))
        lines = {key[0]: bars for key, bars in rows.items() if key[1:] == item}
        bars = {
            (b["kind"], *_bounds(b), b["text"]): b
            for plan, line in lines.items()
            for b in line
            if plan in plans or b["kind"] in ("unhealthy", "drained", "held")
        }
        joined.append(dict(name=name, group=course.campaign, bars=list(bars.values())))
    return joined, len(course.affected_targets[_ROWS:])


def _value_track(field: FieldValues) -> Object:
    """Stack the targets at each value of a field, in the order values occur."""
    order: dict[str, int] = {}
    labels = []
    steps = []
    targets = sum(item.count for item in field.steps[0].counts) if field.steps else 0
    for step in field.steps:
        parts = []
        below = 0
        found = []
        for item in step.counts:
            key = value_key(item.value)
            if key not in order:
                order[key] = len(order)
                labels.append(value_text(item.value))
            found.append((order[key], item))
        for place, item in sorted(found, key=lambda pair: pair[0]):
            text = (
                f"{field.field} {value_text(item.value)} on {item.count} of {targets}"
            )
            parts.append(
                dict(
                    colour=place if place < _COLOURS else None,
                    text=text,
                    count=item.count,
                    below=below,
                )
            )
            below += item.count
        steps.append({**_bar("value", step.interval, ""), "parts": parts})
    return dict(
        name=field.field,
        targets=targets,
        note=f"max {field.most} at once, {instant_text(field.most_time)}",
        values=labels[:_COLOURS],
        values_omitted=len(labels[_COLOURS:]),
        steps=steps,
    )


def time_tracks(
    run: TimeRun, action: _Phase, losing: Iterable[tuple[Fraction, Fraction]]
) -> Object | None:
    """Put each element's health, drains and work on one axis with the losses.

    ``segments`` splits the covered time. In a ``quiet`` one no traffic is lost,
    nothing fails, is unhealthy or drained and no work runs, so a drawing may
    shorten it. A failure that lasts the whole run has no event and no line.
    """
    health: dict[tuple[str, str], list[Object]] = {}
    policies: dict[tuple[str, str], str] = {}
    for group in run.health or ():
        if bars := _group_bars(group, action):
            key = group.kind, member_key(group.target)
            health.setdefault(key, []).extend(bars)
            policies.setdefault(key, group.policy)
    # An element that several plans work on has a line under each of them.
    rows: dict[tuple[str, str, str], list[Object]] = {}
    worked = set()
    for task in run.tasks or ():
        if bars := _task_bars(task, action):
            key = task.kind, member_key(task.target)
            rows[task.plan, key[0], key[1]] = [*health.get(key, ()), *bars]
            worked.add(key)
    for key, bars in health.items():
        if key not in worked:
            rows[policies[key], key[0], key[1]] = bars
    courses = run.campaigns or ()
    if not rows and not courses:
        return None

    def first(bars: list[Object]) -> Fraction:
        # An element that only waited goes last.
        busy = [_bounds(bar)[0] for bar in bars if bar["kind"] not in ("wait", "held")]
        return min(busy, default=run.horizon.amount)

    failures, failed = _failures(run)
    ordered = sorted(rows.items(), key=lambda row: first(row[1]))
    active = sorted(
        [
            *losing,
            *(
                (span.interval[0].amount, span.interval[1].amount)
                for course in courses
                for span in course.sick
            ),
            *(
                _bounds(bar)
                for bars in (*rows.values(), *(row["bars"] for row in failed))
                for bar in bars
                if bar["kind"] != "wait"
            ),
        ]
    )
    segments: list[tuple[Fraction, Fraction, bool]] = []
    reached, end = (at.amount for at in run.covered)
    for start, stop in active:
        if start > reached:
            segments.append((reached, start, True))
            reached = start
        if stop > reached:
            if segments and not segments[-1][2]:
                segments[-1] = (segments[-1][0], stop, False)
            else:
                segments.append((reached, stop, False))
            reached = stop
    if end > reached:
        segments.append((reached, end, True))
    unit = run.time_unit
    named = [
        dict(name=target_text(json.loads(target)), group=group, bars=bars)
        for (group, _, target), bars in ordered
    ]
    return dict(
        campaigns=[
            _campaign_track(course, run.covered[1], *_affected_rows(run, course, rows))
            for course in courses
        ],
        failures=failures,
        values=[_value_track(field) for field in run.values or ()],
        groups=_groups(named, unit),
        segments=[
            dict(
                start=_quantity(start, unit),
                stop=_quantity(stop, unit),
                period=_period_text(start, stop, unit),
                quiet=quiet,
            )
            for start, stop, quiet in segments
        ],
        rows=named[:_ROWS],
        rows_omitted=len(named[_ROWS:]),
    )


def timeline_facts(run: TimeRun, action: _Phase) -> tuple[list[Object], list[str]]:
    """Project dated events and the run-level explanations from recorded facts."""
    details = _gate_details(run.reason, run.rate_unit, run.time_unit, "refused")
    if (dispute := dispute_text(run)) is not None:
        details.append(dispute)
    events = []
    stepped: dict[Quantity, list[str]] = {}
    for event in run.events:
        if event["kind"] == "demand_change":
            stepped.setdefault(event["instant"], []).append(event["element"]["demand"])
    for event in run.events:
        if event["kind"] == "demand_change":
            # The demands that step at one instant share a line.
            names = stepped.pop(event["instant"], None)
            text = names and f"Next step of demand {names_text(names)}"
        else:
            text = _event_text(event, action)
        if text is None:
            continue
        if event["kind"] == "task_wait":
            gate = _gate_details(
                event.get("reason"),
                run.rate_unit,
                run.time_unit,
                "held",
                member_text(event["element"]["task"]),
            )
            details.extend(gate)
        events.append(
            dict(kind=event["kind"], instant=json_value(event["instant"]), text=text)
        )
    if (finish := run.finish) is not None:
        details.append(finish_line(finish))
    if (stable := run.convergence) is not None:
        details.append(f"Certified stable from {instant_text(stable)}")
    if not run.complete:
        start, stop = run.covered
        status = run.status.replace("_", " ")
        details.append(
            f"Incomplete window. Covered [{number_text(start.amount)}, {number_text(stop.amount)}) "
            f"{run.time_unit} of {instant_text(run.horizon)} ({status})."
        )
    return events, list(dict.fromkeys(details))
