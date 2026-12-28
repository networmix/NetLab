"""What Case shows of a time run: its events, its chart and its explanations."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping
from decimal import Context, Decimal
from fractions import Fraction
from itertools import pairwise
from typing import TYPE_CHECKING, Any, cast

from netlab_model import fraction_text, number_display, read_fraction

from ._screen_data import Object
from ._screen_study import _quantity
from ._time_failures import failure_spans
from ._time_work import field_value, member_key
from ._view_cases import link_ends
from ._view_summary import _element_text, _in_order, tunnel_texts
from ._view_work import (
    affected_count,
    dispute_text,
    finish_line,
    member_text,
    names_text,
    reading_text,
    reason_text,
    target_text,
    targets_text,
    value_key,
    value_text,
)
from .results import Quantity, TimeRun
from .views import (
    _time_reason,
    _time_text,
    _unit_text,
    json_value,
)

if TYPE_CHECKING:
    from netlab_model import Model

    from ._time_work import CampaignCourse, FieldValues, GroupHealth, TaskWork

_Phase = Callable[[str, str, int], str]
"""The action of a phase, by its section, the name of its record and its number."""

_COLOURS = 3
"""The most values of a field with a colour of their own."""
_SECONDS = {"d": 86400, "h": 3600, "min": 60, "s": 1, "ms": Fraction(1, 1000)}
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
_WORK_LABELS = {
    **_TASK_EVENTS,
    **_HEALTH_EVENTS,
    "task_start": "Maintenance started",
    "task_end": "Maintenance ended",
    "health_end": "Drain ended",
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
    "max_excused": "excused traffic",
    "max_loss_ratio": "lost share",
    "max_utilization": "utilization",
    "max_delay": "delay",
}


def _gate_forecasts(
    reason: Mapping[str, Any], run: TimeRun
) -> Iterator[tuple[str, Object]]:
    """A gate's forecasts and refusals, with the readings that their lines describe."""
    for check in _time_reason(reason, run.rate_unit, run.time_unit)["checks"]:
        name = check["question"]
        common = {"gate": name, "at": check["at"]}
        lead = f"gate {name}"
        if message := check.get("message"):
            yield f"{lead} refused: {message}", {**common, "message": message}
        at = instant_text(Quantity(read_fraction(check["at"]["exact"]), run.time_unit))
        for witness in check.get("violations", ()):
            pair = witness["value"], witness["limit"]
            amounts = [read_fraction(item["exact"]) for item in pair]
            value, limit = (
                text + (f" {_unit_text(item['unit'])}" if item["unit"] else "")
                for text, item in zip(
                    _in_order(amounts, 4, number_text), pair, strict=True
                )
            )
            subject = f" for {one}" if (one := witness.get("demands")) else ""
            case = f" in a case of {one}" if (one := witness.get("study")) else ""
            metric = _BOUNDS[witness["bound"]]
            yield (
                f"{lead}, forecast {metric}{subject} {value} at {at}{case}, limit {limit}",
                {
                    **common,
                    "metric": metric,
                    "demands": witness.get("demands"),
                    "study": witness.get("study"),
                    "value": pair[0],
                    "limit": pair[1],
                },
            )


def _forecasts(reason: Mapping[str, Any], run: TimeRun) -> Iterator[str]:
    """What a gate foresaw with the work, which the run itself need not show."""
    return (text for text, _ in _gate_forecasts(reason, run))


def gate_wait(reason: Mapping[str, Any], run: TimeRun) -> tuple[str, Object] | None:
    """The first distinct forecast of a gate and the number of others."""
    if reason["kind"] != "gate":
        return None
    found = dict(_gate_forecasts(reason, run))
    if not found:
        return None
    first, *more = found
    return first, {"forecast": found[first], "more": len(more)}


def phase_reader(model: Model) -> _Phase:
    """Read what each phase of a plan or a policy does, as its author wrote it."""

    def action(section: str, name: str, phase: int) -> str:
        table = getattr(model, section)
        phases = table.value("phases", table.row(name))
        if not phases:
            return "no phases"
        written = phases[phase]
        return next(
            f"{key}: {written[key]}" for key in ("effect", "drain") if key in written
        )

    return action


def _reason_text(reason: Mapping[str, Any], run: TimeRun) -> str:
    """What a wait was for and how much of it was taken, or what a gate foresaw."""
    if reason["kind"] == "gate":
        first, *more = dict.fromkeys(_forecasts(reason, run)) or [reason_text(reason)]
        return f"{first} and {len(more)} more" if more else first
    return ", ".join(wait_fields(reason))


def wait_fields(reason: Mapping[str, Any]) -> list[str]:
    """The limit or blocker of a wait, and any reading of it."""
    reading = reading_text(reason)
    if not reading:
        return [reason_text(reason)]
    form = {"limits": "{} used", "parallel": "limit {}"}.get(reason["kind"], "{}")
    return [reason_text(reason), form.format(reading)]


def _work_text(event: Mapping[str, Any], action: _Phase, run: TimeRun) -> str:
    kind = event["kind"]
    is_task = kind in _TASK_EVENTS
    member = event["element"]["task" if is_task else "group"]
    text = f"{(_TASK_EVENTS | _HEALTH_EVENTS)[kind]} for {member_text(member)}"
    if "reason" in event:
        return f"{text}: {_reason_text(event['reason'], run)}"
    if "set" in event:
        return f"{text}: {_set_text(event['set'])}"
    if "phase" in event:
        section = "maintenance" if is_task else "health"
        return f"{text}: {action(section, member[0], event['phase'])}"
    if "breaches" in event and kind == "health_broken":
        return f"{text}: {_breaches_text(event['breaches'])}"
    return text


def event_display(event: Mapping[str, Any], action: _Phase, run: TimeRun) -> Object:
    """Short event names and their fields for Run and Case."""
    kind = event["kind"]
    if kind in _WORK_LABELS:
        task = kind in _TASK_EVENTS
        member = event["element"]["task" if task else "group"]
        name, fields, forecast = _WORK_LABELS[kind], [], {}
        if reason := event.get("reason"):
            if gate := gate_wait(reason, run):
                forecast = gate[1]
            else:
                fields = wait_fields(reason)
        elif "set" in event:
            fields = [_set_text(event["set"])]
        elif "phase" in event:
            phase = action(
                "maintenance" if task else "health", member[0], event["phase"]
            )
            fields = [phase.replace(": ", " ", 1)]
        elif kind == "health_broken" and "breaches" in event:
            fields = [_breaches_text(event["breaches"])]
        return {
            "display": {
                "subject": member_text(member),
                "name": name,
                "fields": fields,
                **forecast,
            }
        }
    if kind == "tunnels_installed":
        read = event["read"]
        if str(read.unit) == "ms" and read.amount >= 1000:
            read = Quantity(read.amount / 1000, "s")
        return {
            "display": {
                "name": f"Controller cycle {event['cycle']}",
                "fields": [
                    event["element"]["domain"],
                    f"Read {instant_text(read)}",
                    f"Tunnels −{len(event['removed'])} +{len(event['added'])}",
                ],
            }
        }
    if kind == "tunnel_down":
        tunnel = event["element"]["tunnel"]
        return {
            "display": {
                "name": "Tunnel break",
                "fields": [
                    _element_text(event["cause"]),
                    tunnel["mesh"],
                    f"{tunnel['head']} → {tunnel['tail']}",
                ],
            }
        }
    return {}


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
        None if at is None else Quantity(read_fraction(at), unit)
        for at in (event["start"], event.get("end"))
    )
    until = "to the end of the run" if end is None else f"to {instant_text(end)}"
    return f"from {instant_text(cast(Quantity, start))} {until}"


def element_labels(model: Model) -> Callable[[object], str | None]:
    """Names of the endpoints, with the link address if there are parallel links."""
    ends = link_ends(model)
    parallel = Counter(tuple(sorted(pair)) for pairs in ends.values() for pair in pairs)

    def label(key: object) -> str | None:
        if isinstance(key, (list, tuple)) and len(key) == 2:
            return f"{key[0]} → {key[1]}"
        if isinstance(key, Mapping) and "node" in key:
            return str(key["node"])
        if not isinstance(key, Mapping) or "link" not in key:
            return None
        pairs = ends.get(key["link"], ())
        pair = key.get("ends") or (pairs[0] if len(pairs) == 1 else None)
        if pair is None:
            return None
        names = tuple(sorted(pair))
        name = " – ".join(names)
        return f"{name} · {key['link']}" if parallel[names] > 1 else name

    return label


def operation_label(key: Mapping[str, Any]) -> str:
    target = key["target"]
    subject = f"{key['name']} on {target.get('node') or _element_text(target)}"
    kind = {"drain": "Drain", "undrain": "Undrain", "health": "Health"}.get(key["kind"])
    campaigns = key.get("campaigns", (key["campaign"],) if "campaign" in key else ())
    return " · ".join(filter(None, (subject, kind, ", ".join(campaigns))))


def _event_text(
    event: Mapping[str, Any],
    action: _Phase,
    run: TimeRun,
    label: Callable[[object], str | None] | None = None,
) -> str | None:
    kind = event["kind"]
    if kind in _TASK_EVENTS or kind in _HEALTH_EVENTS:
        return _work_text(event, action, run)
    if kind in _CAMPAIGN_EVENTS:
        return _campaign_text(event)
    if kind in _FAILURE_EVENTS:
        cause = (
            event.get("cause", {}).get("cause", {})
            if kind.startswith("outage_")
            else {}
        )
        target = cause.get("element", event["element"])
        name = label(target) if label else None
        if name is not None and kind != "outage_notice":
            return f"{name} {'down' if kind in ('failed', 'outage_start') else 'up'}"
        text = f"{_FAILURE_EVENTS[kind]} for {name or _element_text(target)}"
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
    reading = number_display(value)
    if reading.exact:
        return reading.text
    context = Context(prec=max(digits, len(fraction_text(int(abs(value))))))
    top, bottom = Decimal(value.numerator), Decimal(value.denominator)
    number = context.divide(top, bottom).normalize(context)
    return f"{number:{'f' if -5 < number.adjusted() < 12 else 'e'}}"


def instant_text(at: Quantity, digits: int = 4) -> str:
    """Write a time in days, hours and minutes if it is long, as a report does."""
    return _time_text(at.amount, str(at.unit), lambda rest: number_text(rest, digits))


def _read_time(text: str) -> Fraction:
    """The seconds that a time in one or several units stands for."""
    words = text.split()
    return sum(
        (
            read_fraction(count) * _SECONDS[unit]
            for count, unit in zip(words[::2], words[1::2], strict=True)
        ),
        Fraction(0),
    )


def _period_text(start: Fraction, stop: Fraction, unit: str) -> str:
    """Write the bounds of an interval, with the digits that tell them apart."""
    if stop * _SECONDS[unit] < 60:
        first, last = _in_order([start, stop], 4, number_text)
        return f"[{first}, {last}) {unit}"
    first, last = _in_order(
        [start, stop],
        4,
        lambda at, digits: _time_text(
            at, unit, lambda rest: number_text(rest, digits), composite=True
        ),
        _read_time,
    )
    return f"[{first}, {last})"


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


def _task_bars(task: TaskWork, action: _Phase, run: TimeRun) -> list[Object]:
    member = member_text((task.plan, task.kind, task.target))
    bars = []
    for wait in task.waits:
        full = _reason_text(wait.reason, run)
        bars.append(
            _bar(
                "wait",
                wait.interval,
                f"{member} waits: {full}",
                member=target_text(task.target),
                reason=(wait.reason["kind"], reason_text(wait.reason), full),
            )
        )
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
                kind,
                span.interval,
                f"{member}, {sets}{text}{ending}",
                interrupted=cut,
                **({"draining": True} if text.startswith("drain: ") else {}),
            )
        )
    return bars


def _group_bars(group: GroupHealth, action: _Phase, run: TimeRun) -> list[Object]:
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
            _bar(
                "held", wait.interval, f"{name} waits: {_reason_text(wait.reason, run)}"
            )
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
    return read_fraction(bar["start"]["exact"]), read_fraction(bar["stop"]["exact"])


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
            limits = {limit for _, limit, _ in reasons}
            if (
                waits
                and (waits[-1]["limits"], waits[-1]["stop"]) == (limits, start)
                and waits[-1]["reason"] == most
            ):
                waits[-1]["stop"] = stop
                waits[-1]["counts"].add(count)
                waits[-1]["reasons"] |= reasons
            else:
                waits.append(
                    dict(
                        start=start,
                        stop=stop,
                        reason=most,
                        limits=limits,
                        counts={count},
                        reasons=reasons,
                    )
                )
    for wait in waits:
        counts, reasons = wait.pop("counts"), wait.pop("reasons")
        low, high = min(counts), max(counts)
        who = str(high) if low == high else f"{low} to {high}"
        if high == 1:
            names = {
                bar["member"]
                for bar in bars
                if bar["kind"] == "wait"
                and bar["reason"][0] == wait["reason"]
                and _bounds(bar)[0] < wait["stop"]
                and wait["start"] < _bounds(bar)[1]
            }
            who = names.pop() if len(names) == 1 else "1"
        # Several readings of one limit are one reason. A single reading is told.
        limits = sorted(wait.pop("limits"))
        what = next(iter(reasons))[2] if len(reasons) == 1 else limits[0]
        more = f" and {len(limits) - 1} more" if limits[1:] else ""
        wait["text"] = f"{who} wait{'s'[: high == 1]}: {what}{more}"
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
    for span in failure_spans(run._row):
        cause, start, stop = span.cause, span.start, span.stop
        if cause is None:
            continue
        name = _element_text(cause["element"])
        interval = (
            Quantity(start, unit),
            covered if stop is None else Quantity(stop, unit),
        )
        text = f"{name} {cause['effect']}, {cause['failure']}"
        found.setdefault(name, []).append(_bar("failed", interval, text))
    rows = [_row(name, "failures", bars) for name, bars in found.items()]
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


def _row(name: str, group: str, bars: list[Object]) -> Object:
    """One element with its bars, and a label over the waits for one limit.

    A gate or a limit is often read again, and each reading is a wait of its own.
    """
    chains: list[list[Object]] = []
    waits = sorted((bar for bar in bars if bar["kind"] == "wait"), key=_bounds)
    for bar in waits:
        last = chains[-1][-1] if chains else None
        if (
            last
            and last["reason"][1] == bar["reason"][1]
            and (_bounds(last)[1] == _bounds(bar)[0])
        ):
            chains[-1].append(bar)
        else:
            chains.append([bar])
    labels = []
    for chain in chains:
        _, limit, full = chain[0]["reason"]
        same = all(bar["reason"][2] == full for bar in chain)
        labels.append(
            dict(
                start=chain[0]["start"],
                stop=chain[-1]["stop"],
                text=full if same else limit,
            )
        )
    return dict(name=name, group=group, bars=bars, labels=labels)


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
        joined.append(_row(name, course.campaign, list(bars.values())))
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
    run: TimeRun,
    action: _Phase,
    losing: Iterable[tuple[Fraction, Fraction]],
    *,
    include_failures: bool = False,
) -> Object | None:
    """Put each element's health, drains and work on one axis with the losses.

    ``segments`` splits the covered time. In a ``quiet`` one no traffic is lost,
    nothing fails, is unhealthy or drained and no work runs, as far as the record
    says. It is ``drawn`` no longer than a twentieth of all the others, or to scale
    if that is none. A failure that lasts the whole run has no event and no line.
    """
    health: dict[tuple[str, str], list[Object]] = {}
    policies: dict[tuple[str, str], str] = {}
    for group in run.health or ():
        if bars := _group_bars(group, action, run):
            key = group.kind, member_key(group.target)
            health.setdefault(key, []).extend(bars)
            policies.setdefault(key, group.policy)
    # An element that several plans work on has a line under each of them.
    rows: dict[tuple[str, str, str], list[Object]] = {}
    worked = set()
    for task in run.tasks or ():
        if bars := _task_bars(task, action, run):
            key = task.kind, member_key(task.target)
            rows[task.plan, key[0], key[1]] = [*health.get(key, ()), *bars]
            worked.add(key)
    for key, bars in health.items():
        if key not in worked:
            rows[policies[key], key[0], key[1]] = bars
    courses = run.campaigns or ()
    if not rows and not courses and not include_failures:
        return None

    def first(bars: list[Object]) -> Fraction:
        # An element that only waited goes last.
        busy = [_bounds(bar)[0] for bar in bars if bar["kind"] not in ("wait", "held")]
        return min(busy, default=run.horizon.amount)

    failures, failed = _failures(run)
    if not rows and not courses and not failed:
        return None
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
    busy = sum(
        (stop - start for start, stop, quiet in segments if not quiet), Fraction()
    )
    named = [
        _row(target_text(json.loads(target)), group, bars)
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
                drawn=_quantity(busy / 20, unit)
                if quiet and 0 < busy / 20 < stop - start
                else None,
            )
            for start, stop, quiet in segments
        ],
        rows=named[:_ROWS],
        rows_omitted=len(named[_ROWS:]),
    )


def incomplete_window(run: TimeRun) -> str:
    """The extent of a window that ended early, with the run's status."""
    start, stop = run.covered
    status = run.status.replace("_", " ")
    return (
        "Incomplete window. Covered "
        f"{_period_text(start.amount, stop.amount, run.time_unit)} "
        f"of {instant_text(run.horizon)} ({status})."
    )


def timeline_facts(run: TimeRun, action: _Phase) -> tuple[list[Object], list[str]]:
    """The events of a run with their times, and what explains the run as a whole."""
    details = []
    if isinstance(run.reason, Mapping) and run.reason.get("kind") == "gate":
        found = dict.fromkeys(_forecasts(run.reason, run))
        details += [f"Maintenance stopped: {text}" for text in found]
    if (dispute := dispute_text(run)) is not None:
        details.append(dispute)
    events = []
    actual = run.events
    label = (
        element_labels(run._owner_model)
        if any(one["kind"] in _FAILURE_EVENTS for one in actual)
        else None
    )
    stepped: dict[Quantity, list[str]] = {}
    for event in actual:
        if event["kind"] == "demand_change":
            stepped.setdefault(event["instant"], []).append(event["element"]["demand"])
    for event in actual:
        if event["kind"] == "demand_change":
            # The demands that step at one instant share a line.
            names = stepped.pop(event["instant"], None)
            text = names and f"Next step of demand {names_text(names)}"
        else:
            text = _event_text(event, action, run, label)
        if text is None:
            continue
        events.append(
            dict(
                kind=event["kind"],
                instant=json_value(event["instant"]),
                text=text,
                **event_display(event, action, run),
            )
        )
    if (finish := run.finish) is not None:
        details.append(finish_line(finish))
    if (stable := run.stable_from) is not None:
        details.append(f"Certified stable from {instant_text(stable)}")
    if not run.complete:
        details.append(incomplete_window(run))
    return events, list(dict.fromkeys(details))
