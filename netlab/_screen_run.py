"""The checked view of one long run and its maintenance."""

from bisect import bisect_right
from collections import defaultdict
from collections.abc import Mapping, Sequence
from fractions import Fraction
from itertools import pairwise
from json import JSONDecodeError, loads
from math import ceil, floor
from re import fullmatch
from typing import cast

from netlab_model import Model, Number, fraction_text, read_fraction

from ._failure_list import messages
from ._losses import LossKey, losses
from ._run_course import TrafficPeriod, _loss_integral
from ._screen_data import Object
from ._screen_study import ScreenConflict
from ._screen_time import _event_text, _Phase, _reason_text, phase_reader
from ._time_losses import time_losses
from ._time_work import work_concurrency
from .results import Quantity, Run, TimeRun
from .views import json_value, topology_view

_BREAKDOWNS: tuple[LossKey, ...] = ("element", "as", "node", "demand")


def _index(value: int | None, size: int, name: str) -> int:
    if value is None:
        return 0
    if type(value) is not int or not 0 <= value < size:
        raise ValueError(f"Unknown {name}")
    return value


def _offset(value: int) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("An offset must be a nonnegative integer")
    return value


def _window(
    run: TimeRun, start: str | None, end: str | None
) -> tuple[Fraction, Fraction]:
    first, last = (bound.amount for bound in run.covered)
    if start is None and end is None:
        return first, last
    try:
        begin = first if start is None else read_fraction(start)
        stop = last if end is None else read_fraction(end)
    except (ValueError, ZeroDivisionError) as error:
        raise ValueError("Enter times as numbers or exact fractions") from error
    if not first <= begin < stop <= last:
        raise ValueError("Choose a nonempty interval in the time covered by the run")
    return begin, stop


def _instant(
    run: TimeRun, at: str, left: Fraction, right: Fraction, periods: Sequence[Object]
) -> Object | None:
    try:
        if not fullmatch(r"[+-]?(?:[0-9]+(?:/[0-9]+|\.[0-9]*)?|\.[0-9]+)", at):
            raise ValueError
        moment = read_fraction(at)
    except (ValueError, ZeroDivisionError) as error:
        raise ValueError("Enter an instant as a number or exact fraction") from error
    begin, finish = (bound.amount for bound in run.covered)
    if not begin <= moment <= finish:
        raise ValueError("Choose an instant in the time covered by the run")
    if left == right or not (left <= moment < right or moment == right == finish):
        return None
    period = bisect_right(periods, moment, key=lambda row: row["start"].amount) - 1
    ending = periods[period]["end"].amount if period >= 0 else None
    return {
        "at": Quantity(moment, run.time_unit),
        "position": (moment - left) / (right - left),
        "period": period
        if ending is not None and (moment < ending or moment == ending == finish)
        else None,
    }


def _chart(
    traffic: tuple[TrafficPeriod, ...],
    start: Fraction,
    end: Fraction,
    pixels: int,
    run: TimeRun,
) -> Object:
    """Keep the most loss in every bucket and its measured mix of causes."""
    peaks = [Fraction()] * pixels
    sources: list[TrafficPeriod | None] = [None] * pixels
    totals: defaultdict[str, Fraction] = defaultdict(Fraction)
    offered = time_with_loss = Fraction()
    for row in traffic:
        left, right = max(row.start.amount, start), min(row.end.amount, end)
        if left >= right:
            continue
        duration = right - left
        offered += duration * row.offered.amount
        for reason, rate in row.loss.items():
            totals[reason] += duration * rate.amount
        total = sum((rate.amount for rate in row.loss.values()), Fraction())
        if total:
            time_with_loss += duration
        first = floor((left - start) * pixels / (end - start))
        stop = ceil((right - start) * pixels / (end - start))
        for index in range(first, stop):
            if total > peaks[index]:
                peaks[index], sources[index] = total, row
    unit = run.rate_unit, run.time_unit
    volume = sum(totals.values(), Fraction())
    return {
        "peak": Quantity(max(peaks), run.rate_unit),
        "volume": Quantity(volume, unit),
        "has_loss": bool(volume),
        "share": volume / offered if offered else None,
        "time_with_loss": Quantity(time_with_loss, run.time_unit),
        "cuts": [
            fraction_text(start + (end - start) * index / pixels)
            for index in range(pixels + 1)
        ],
        "samples": [
            None
            if row is None
            else {key: rate.amount for key, rate in row.loss.items()}
            for row in sources
        ],
        "causes": [
            {"cause": cause, "volume": Quantity(amount, unit)}
            for cause, amount in sorted(totals.items())
        ],
    }


def _periods(
    run: TimeRun, traffic: tuple[TrafficPeriod, ...]
) -> tuple[bool, list[Object]]:
    """Use recorded convergence periods, or the boundaries of observed events."""
    begin, finish = (bound.amount for bound in run.covered)
    periods = run.convergence_periods
    if periods is not None:
        starts = [part.start.amount for part in periods]
        events: defaultdict[int, list[int]] = defaultdict(list)
        for index, event in enumerate(run.events):
            at = event["instant"].amount
            if begin <= at < finish:
                events[bisect_right(starts, at) - 1].append(index)
        return True, [
            {
                "start": part.start,
                "settled": part.settled,
                "end": part.end,
                "events": events[index],
                "during": part.lost_before,
                "after": part.lost_after,
                "lost": None
                if part.lost_before is None or part.lost_after is None
                else Quantity(
                    part.lost_before.amount + part.lost_after.amount,
                    part.lost_before.unit,
                ),
            }
            for index, part in enumerate(periods)
        ]
    times: dict[Fraction, list[int]] = {begin: [], finish: []}
    for index, event in enumerate(run.events):
        at = event["instant"].amount
        if begin <= at < finish:
            times.setdefault(at, []).append(index)
    cumulative = _loss_integral(traffic) if traffic else None
    unit = run.rate_unit, run.time_unit
    return False, [
        {
            "start": Quantity(left, run.time_unit),
            "end": Quantity(right, run.time_unit),
            "events": times[left],
            "lost": Quantity(cumulative(right)[0] - cumulative(left)[0], unit)
            if cumulative
            else None,
        }
        for left, right in pairwise(sorted(times))
    ]


def _selected_traffic(
    run: TimeRun, by: LossKey, participant: object, start: Fraction, end: Fraction
) -> tuple[TrafficPeriod, ...]:
    traffic: list[TrafficPeriod] = []

    def collect(
        left: Fraction,
        right: Fraction,
        offered: Fraction,
        reasons: Mapping[str, Fraction],
    ) -> None:
        unit = run.rate_unit
        traffic.append(
            TrafficPeriod(
                Quantity(left, run.time_unit),
                Quantity(right, run.time_unit),
                Quantity(offered, unit),
                Quantity(offered - sum(reasons.values(), Fraction()), unit),
                Quantity(Fraction(0), unit),
                {name: Quantity(value, unit) for name, value in reasons.items()},
            )
        )

    time_losses(
        run, "reason", {by: participant}, Fraction(0), (start, end), reading=collect
    )
    return tuple(traffic)


def _scoped_periods(
    periods: list[Object], traffic: tuple[TrafficPeriod, ...], run: TimeRun
) -> None:
    total = _loss_integral(traffic)
    unit = run.rate_unit, run.time_unit
    for row in periods:
        before, after = total(row["start"].amount)[0], total(row["end"].amount)[0]
        row["lost"] = Quantity(after - before, unit)
        if row.get("settled") is not None:
            settled = total(row["settled"].amount)[0]
            row["during"] = Quantity(settled - before, unit)
            row["after"] = Quantity(after - settled, unit)


def _breakdown(
    run: TimeRun,
    model: Model,
    by: LossKey,
    where: Mapping[str, object],
    selected_loss: bool,
    start: Fraction,
    end: Fraction,
    offset: int,
    limit: int,
) -> Object:
    table = model.tables()["nodes"]
    asns = {table.value("asn", index) for index in range(len(table))} - {None}
    options = [key for key in _BREAKDOWNS if key != "as" or len(asns) > 1]
    if by not in options:
        raise ValueError("Choose a loss breakdown available in this run")
    result = (
        losses(run, by=by, where=where, within=(start, end))
        if not where or selected_loss
        else None
    )
    rows = result.rows if result is not None else ()
    return {
        "options": options,
        "by": by,
        **({"participant": where[by]} if by in where else {}),
        "unknown": result.unknown if result is not None and by == "element" else None,
        "no_failure": result.no_failure
        if result is not None and by == "element"
        else None,
        "total": len(rows),
        "previous": max(0, offset - limit) if offset else None,
        "next": offset + limit if offset + limit < len(rows) else None,
        "rows": [
            {
                "key": row.key,
                "lost": row.lost,
                "alone": row.alone,
                "worst": row.worst,
                "worst_lost": row.worst_lost,
            }
            for row in rows[offset : offset + limit]
        ],
    }


def _map_losses(
    run: TimeRun, start: Fraction, end: Fraction, where: Mapping[str, object]
) -> Object:
    return {
        dimension: [
            {"key": row.key, "volume": row.lost}
            for row in losses(run, by=dimension, where=where, within=(start, end)).rows
        ]
        for dimension in ("element", "node")
    }


def _work(
    run: TimeRun, offset: int, limit: int, model: Model, action: _Phase
) -> Object:
    tasks = run.tasks or ()
    finish = run.finish
    campaigns = []
    for item in run.campaigns or ():
        starts = {stage.stage: stage.start for stage in item.stages}
        table = model.campaigns
        row = table.row(item.campaign)
        written = cast(Sequence[Mapping[str, str | Number]], table.value("stages", row))
        usual_done = table.value("done", row) or "100%"
        usual_hold = cast(Number, table.value("hold", row) or 0)
        rollback = cast(Mapping[str, object] | None, table.value("rollback", row))
        stages = []
        for index in range(item.stage_count):
            gate = written[index - 1] if index else None
            stages.append(
                {
                    "index": index + 1,
                    "start": starts.get(index),
                    "scheduled": None
                    if index
                    else Quantity(
                        Fraction(cast(Number, table.value("start", row))), run.time_unit
                    ),
                    "gate": None
                    if gate is None
                    else {
                        "done": gate.get("done", usual_done),
                        "hold": Quantity(
                            Fraction(gate.get("hold", usual_hold)), run.time_unit
                        ),
                    },
                }
            )
        campaigns.append(
            {
                "campaign": item.campaign,
                "outcome": item.outcome,
                "end": item.end,
                "rollback": rollback.get("via", ())
                if item.outcome == "closed" and rollback
                else (),
                "stages": stages,
            }
        )
    return {
        "total": len(tasks),
        "offset": offset,
        "previous": max(0, offset - limit) if offset else None,
        "next": offset + limit if offset + limit < len(tasks) else None,
        "max_concurrent": work_concurrency(tasks),
        "finish": None
        if finish is None
        else {
            "status": finish.status,
            "deadline": finish.finish_by,
            "end": finish.end,
            "late": finish.late,
        },
        "campaigns": campaigns,
        "tasks": [
            {
                "plan": task.plan,
                "element": task.target,
                "kind": task.kind,
                "status": task.status,
                "end": task.visits[-1].interval[1]
                if task.status == "done" and task.visits and task.visits[-1].interval
                else None,
                "phases": [
                    {
                        "phase": phase.phase + 1,
                        "start": phase.interval[0],
                        "end": phase.interval[1],
                        "label": action("maintenance", task.plan, phase.phase),
                    }
                    for phase in task.phases
                ],
                "waits": [
                    {
                        "start": wait.interval[0],
                        "end": wait.interval[1],
                        "label": _reason_text(wait.reason, run),
                    }
                    for wait in task.waits
                ],
            }
            for task in tasks[offset : offset + limit]
        ],
    }


def _run_order(runs: Sequence[TimeRun], index: int) -> tuple[bool, Fraction]:
    run = runs[index]
    lost = run.lost
    return bool(run.weight), lost.amount if lost is not None else Fraction(-1)


def time_run_view(
    record: Run,
    *,
    question: str | None = None,
    study: int | None = None,
    run: int | None = None,
    revision: str | None = None,
    start: str | None = None,
    end: str | None = None,
    at: str | None = None,
    offset: int | None = None,
    work_offset: int = 0,
    breakdown_offset: int = 0,
    by: LossKey = "element",
    participant: str | None = None,
    network_revision: str | None = None,
    map_losses_only: bool = False,
    limit: int = 50,
    pixels: int = 360,
) -> Object:
    """Return peaks, exact loss volumes, and a page of events and works of a checked run."""
    if record.content_sha256 is None:
        raise ValueError("A checked run record is required")
    if revision is not None and revision != record.content_sha256:
        raise ScreenConflict("The run record changed. Reopen it before inspecting it.")
    if (
        type(limit) is not int
        or not 1 <= limit <= 100
        or type(pixels) is not int
        or not 1 <= pixels <= 1200
    ):
        raise ValueError("Choose a bounded page and a bounded chart width")
    if offset is not None:
        _offset(offset)
    work_offset, breakdown_offset = map(_offset, (work_offset, breakdown_offset))
    if by not in _BREAKDOWNS:
        raise ValueError("Choose a loss breakdown available in this run")
    try:
        selected = loads(participant) if participant is not None else None
    except JSONDecodeError as error:
        raise ValueError(
            "Choose an exact participant from the loss breakdown"
        ) from error
    if question is None:
        timed = [
            answer for answer in record.values() if answer.type == "loss_over_time"
        ]
        if timed and all(answer.status != "answered" for answer in timed):
            question = timed[0].name
    if question is not None and (answer := record.get(question)) is not None:
        if answer.status in {"refused", "not_answered"}:
            return {
                "questions": [],
                "revision": record.content_sha256,
                "question_notice": {
                    "name": question,
                    "status": answer.status,
                    "messages": messages(answer),
                },
            }
    questions = [
        key
        for key, answer in record.items()
        if any(item.runs for item in answer.time_studies)
    ]
    if not questions:
        return {"questions": [], "revision": record.content_sha256}
    question = questions[0] if question is None else question
    if question not in questions:
        raise ValueError("Unknown checked time question")
    studies = record[question].time_studies
    study = (
        next(i for i, item in enumerate(studies) if item.runs)
        if study is None
        else _index(study, len(studies), "time study")
    )
    runs = studies[study].runs
    if not runs:
        raise ValueError("This time study has no checked runs")
    ranked = sorted(
        range(len(runs)), key=lambda index: _run_order(runs, index), reverse=True
    )
    run = ranked[0] if run is None else _index(run, len(runs), "run")
    chosen = runs[run]
    left, right = _window(chosen, start, end)
    begin, finish = (bound.amount for bound in chosen.covered)
    whole_coverage = begin == left < right == finish
    measurement = chosen.traffic
    traffic = measurement or ()
    converged, periods = _periods(chosen, traffic)
    actual_events = chosen.events
    assert record.model is not None
    action = phase_reader(record.model)
    window = [
        item
        for item in periods
        if item["start"].amount < right and left < item["end"].amount
    ]
    if window:
        left, right = window[0]["start"].amount, window[-1]["end"].amount
    instant = None if at is None else _instant(chosen, at, left, right, window)
    if offset is None:
        period = cast(int | None, instant["period"]) if instant is not None else None
        offset = 0 if period is None else period // limit * limit
    where = {} if participant is None else {by: selected}
    traffic_saved = measurement is not None and left < right
    if traffic_saved and where:
        traffic = _selected_traffic(chosen, by, selected, left, right)
        _scoped_periods(window, traffic, chosen)
    chart = _chart(traffic, left, right, pixels, chosen)
    volume = cast(Quantity, chart["volume"])
    if map_losses_only:
        return json_value(
            {
                "revision": record.content_sha256,
                "map_losses": _map_losses(chosen, left, right, where)
                if volume.amount > 0
                else None,
            }
        )
    breakdown = (
        _breakdown(
            chosen,
            record.model,
            by,
            where,
            volume.amount > 0,
            left,
            right,
            breakdown_offset,
            limit,
        )
        if traffic_saved
        else None
    )
    network = None
    map_losses = None
    if network_revision is not None:
        if network_revision != record.content_sha256:
            network = topology_view(record.model)
        if volume.amount > 0:
            map_losses = _map_losses(chosen, left, right, where)

    def event_row(event: Mapping[str, object]) -> Object:
        return {
            "at": event["instant"],
            "label": _event_text(event, action, chosen)
            or str(event["kind"]).replace("_", " "),
        }

    def drawn(one: TimeRun) -> Object:
        """The draw of the demand of a run, which its place among the runs does not tell."""
        if "demand_factors" not in one._row:
            return {"draw": None}
        return {"draw": {"number": one.occurrence}}

    ended = (
        [
            event_row(event)
            for event in actual_events
            if event["kind"] in {"task_never_started", "task_still_running"}
            and event["instant"].amount == finish
        ]
        if right == finish
        else []
    )
    page = window[offset : offset + limit]
    for period in page:
        period["events"] = [
            event_row(actual_events[index]) for index in period["events"]
        ]
    return json_value(
        {
            "revision": record.content_sha256,
            "questions": questions,
            "question": question,
            "study": study,
            "run": run,
            "studies": [
                {"index": index, "name": item.name}
                for index, item in enumerate(studies)
                if item.runs
            ],
            "runs": [{"index": index, **drawn(runs[index])} for index in ranked],
            **drawn(chosen),
            "complete": chosen.complete,
            "covered": chosen.covered,
            "lost": volume
            if traffic_saved
            else chosen.lost
            if not where and whole_coverage
            else None,
            "stable": chosen.convergence,
            "start": Quantity(left, chosen.time_unit),
            "end": Quantity(right, chosen.time_unit),
            "instant": instant,
            "traffic_saved": traffic_saved,
            "chart": chart,
            "breakdown": breakdown,
            "network": network,
            "map_losses": map_losses,
            "events": {
                "count": sum(len(item["events"]) for item in window) + len(ended),
                "convergence": converged,
                "rows": page,
                "ended": ended if offset <= len(window) <= offset + limit else [],
                "total": len(window),
                "offset": offset,
                "previous": max(0, offset - limit) if offset else None,
                "next": offset + limit if offset + limit < len(window) else None,
            },
            "work": _work(chosen, work_offset, limit, record.model, action),
        }
    )
