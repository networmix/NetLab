"""The checked view of one long run and its maintenance."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from csv import writer
from fractions import Fraction
from io import StringIO
from itertools import chain, islice, pairwise
from json import JSONDecodeError, loads
from math import ceil, floor
from re import fullmatch
from typing import Literal, cast

from netlab_model import Model, Number, fraction_text, read_fraction

from ._combined import PartReading, ReadingGap, combine_readings
from ._failure_list import messages
from ._losses import LossKey, _identity, losses
from ._run_course import (
    TrafficPeriod,
    _loss_integral,
    explained,
    spans_without_recovery,
)
from ._screen_data import Object, _gap_reason, _reading_reason
from ._screen_study import ScreenConflict
from ._screen_table import _csv_number
from ._screen_time import (
    _event_text,
    _Phase,
    _reason_text,
    element_labels,
    event_display,
    gate_wait,
    incomplete_window,
    operation_label,
    phase_reader,
    time_tracks,
    wait_fields,
)
from ._time_failures import failure_spans
from ._time_losses import (
    has_operations,
    operation_events,
    operation_target,
    time_losses,
)
from ._time_work import TaskWork, WorkWait, work_concurrency
from ._view_summary import _element_text, calm_name
from .results import Quantity, Run, TimeRun
from .views import _unit_text, json_value, topology_view

_BREAKDOWNS: tuple[LossKey, ...] = ("element", "as", "node", "pair")
_SELECTORS: tuple[LossKey, ...] = (*_BREAKDOWNS, "demand", "operation")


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
    tracks: Object | None,
    *,
    network_traffic: tuple[TrafficPeriod, ...] | None = None,
) -> Object:
    """Keep the most loss in every bucket and its measured mix of causes."""
    peaks = [Fraction()] * pixels
    sources: list[TrafficPeriod | None] = [None] * pixels
    totals: defaultdict[str, Fraction] = defaultdict(Fraction)
    offered = time_with_loss = peak_share = Fraction()
    # Quiet stretches of a work schedule have less width. Use the same axis
    # for the peaks, work bars and the instants chosen on the chart.
    segments: list[tuple[Fraction, Fraction, Fraction]] = []
    for part in tracks["segments"] if tracks is not None else ():
        begin = max(start, read_fraction(part["start"]["exact"]))
        finish = min(end, read_fraction(part["stop"]["exact"]))
        if begin >= finish:
            continue
        scale = Fraction(1)
        if part["drawn"] is not None:
            scale = read_fraction(part["drawn"]["exact"]) / (
                read_fraction(part["stop"]["exact"])
                - read_fraction(part["start"]["exact"])
            )
        segments.append((begin, finish, scale))
    if not segments:
        segments = [(start, end, Fraction(1))]
    places = [Fraction()]
    for begin, finish, scale in segments:
        places.append(places[-1] + (finish - begin) * scale)
    starts = [part[0] for part in segments]

    def project(at: Fraction) -> Fraction:
        index = bisect_right(starts, at) - 1
        begin, _, scale = segments[index]
        return (
            (places[index] + (at - begin) * scale) / places[-1]
            if places[-1]
            else Fraction()
        )

    def unproject(place: Fraction) -> Fraction:
        index = min(len(segments) - 1, bisect_right(places, place) - 1)
        begin, _, scale = segments[index]
        return begin + (place - places[index]) / scale

    def marks() -> list[Object]:
        quiet = [
            (places[index], places[index + 1])
            for index, (_, _, scale) in enumerate(segments)
            if scale < 1
        ]
        ticks = []
        for index in range(7):
            position = Fraction(index, 6)
            at = places[-1] * position
            if not any(first < at < last for first, last in quiet):
                ticks.append(
                    {"at": Quantity(unproject(at), run.time_unit), "position": position}
                )
        return ticks

    for row in traffic:
        left, right = max(row.start.amount, start), min(row.end.amount, end)
        if left >= right:
            continue
        duration = right - left
        offered += duration * row.offered.amount
        for reason, rate in row.loss.items():
            totals[reason] += duration * rate.amount
        total = sum((rate.amount for rate in row.loss.values()), Fraction())
        share = total / row.offered.amount if row.offered.amount else Fraction()
        peak_share = max(peak_share, share)
        if total:
            time_with_loss += duration
        first = floor(project(left) * pixels)
        stop = ceil(project(right) * pixels)
        for index in range(first, stop):
            if share > peaks[index]:
                peaks[index], sources[index] = share, row
    if network_traffic is not None:
        offered = sum(
            (
                (min(row.end.amount, end) - max(row.start.amount, start))
                * row.offered.amount
                for row in network_traffic
                if row.start.amount < end and start < row.end.amount
            ),
            Fraction(),
        )
    unit = run.rate_unit, run.time_unit
    volume = sum(totals.values(), Fraction())
    return {
        "peak": Quantity(
            max(
                (
                    sum((rate.amount for rate in row.loss.values()), Fraction())
                    for row in traffic
                    if row.start.amount < end and start < row.end.amount
                ),
                default=Fraction(),
            ),
            run.rate_unit,
        ),
        "peak_share": peak_share,
        "volume": Quantity(volume, unit),
        "has_loss": bool(volume),
        "share": volume / offered if offered else None,
        "share_reason": None if offered else _gap_reason("no_traffic", None),
        "time_with_loss": Quantity(time_with_loss, run.time_unit),
        "cuts": [
            fraction_text(unproject(places[-1] * index / pixels))
            for index in range(pixels + 1)
        ],
        "ticks": marks(),
        "axis_breaks": [
            {"at": Quantity(at, run.time_unit), "position": project(at)}
            for at in starts[1:]
        ],
        "quiet": [
            (project(begin), project(finish))
            for begin, finish, scale in segments
            if scale < 1
        ],
        "position": project,
        "samples": [
            None
            if row is None
            else {key: rate.amount for key, rate in row.loss.items()}
            for row in sources
        ],
        "sample_shares": [
            None
            if row is None
            else {
                key: rate.amount / row.offered.amount for key, rate in row.loss.items()
            }
            for row in sources
        ],
        "causes": [
            {"cause": cause, "volume": Quantity(amount, unit)}
            for cause, amount in sorted(totals.items())
        ],
    }


def _failure_bands(
    run: TimeRun, start: Fraction, end: Fraction
) -> dict[str, tuple[object, list[tuple[Fraction, Fraction]]]]:
    bands: dict[str, tuple[object, list[tuple[Fraction, Fraction]]]] = {}
    for span in failure_spans(run._row):
        cause, began, stopped = span.cause, span.start, span.stop
        if cause is not None and began < end and (stopped is None or stopped > start):
            element = cause["element"]
            _, spans = bands.setdefault(_identity(element), (element, []))
            spans.append(
                (max(began, start), min(stopped, end) if stopped is not None else end)
            )
    return bands


def _down_time(bands: list[tuple[Fraction, Fraction]]) -> Fraction:
    last = elapsed = Fraction()
    for begin, end in sorted(bands):
        elapsed += max(Fraction(), end - max(begin, last))
        last = max(end, last)
    return elapsed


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
                "_convergence": part.convergence(run),
                "unfinished": part.settled is None,
                "end": part.end,
                "events": events[index],
                "during": part.lost_before,
                "after": part.lost_after,
                "lost": None
                if part.lost_before is None
                else Quantity(
                    part.lost_before.amount
                    + (part.lost_after.amount if part.lost_after is not None else 0),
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
    run: TimeRun,
    where: Mapping[str, object],
    start: Fraction,
    end: Fraction,
    network_traffic: tuple[TrafficPeriod, ...],
) -> tuple[TrafficPeriod, ...]:
    traffic: list[TrafficPeriod] = []
    starts = [row.start.amount for row in network_traffic]

    def collect(
        left: Fraction,
        right: Fraction,
        _offered: Fraction,
        reasons: Mapping[str, Fraction],
    ) -> None:
        if not reasons:
            return
        loss = {name: Quantity(value, run.rate_unit) for name, value in reasons.items()}
        lost = sum(reasons.values(), Fraction())
        first = max(0, bisect_right(starts, left) - 1)
        last = bisect_right(starts, right)
        for row in network_traffic[first:last]:
            begin, stop = max(left, row.start.amount), min(right, row.end.amount)
            if begin >= stop:
                continue
            traffic.append(
                TrafficPeriod(
                    Quantity(begin, run.time_unit),
                    Quantity(stop, run.time_unit),
                    row.offered,
                    Quantity(row.offered.amount - lost, run.rate_unit),
                    Quantity(Fraction(), run.rate_unit),
                    loss,
                )
            )

    time_losses(run, "reason", where, Fraction(), (start, end), reading=collect)
    return tuple(traffic)


def _scoped_periods(
    periods: list[Object], traffic: tuple[TrafficPeriod, ...], run: TimeRun
) -> None:
    total = _loss_integral(traffic)
    unit = run.rate_unit, run.time_unit
    for row in periods:
        before, after = total(row["start"].amount)[0], total(row["end"].amount)[0]
        row["lost"] = Quantity(after - before, unit)
        if row.get("unfinished"):
            row["during"] = row["lost"]
        elif row.get("settled") is not None:
            settled = total(row["settled"].amount)[0]
            row["during"] = Quantity(settled - before, unit)
            row["after"] = Quantity(after - settled, unit)


def _span_traffic(
    rows: tuple[TrafficPeriod, ...], start: Fraction, end: Fraction
) -> tuple[TrafficPeriod, ...]:
    first = max(0, bisect_right(rows, start, key=lambda row: row.start.amount) - 1)
    if first < len(rows) and rows[first].end.amount <= start:
        first += 1
    last = bisect_left(rows, end, key=lambda row: row.start.amount)
    return rows[first:last]


def _span_loss(
    traffic: tuple[TrafficPeriod, ...],
    measured: tuple[TrafficPeriod, ...] | None,
    start: Fraction,
    end: Fraction,
    run: TimeRun,
) -> Object:
    """Measure an event interval with the offered volume of the whole network."""
    if measured is None:
        return {"status": "not_recorded", "reason": _gap_reason("not_recorded", None)}
    measured = _span_traffic(measured, start, end)
    offered = sum(
        (
            (min(end, row.end.amount) - max(start, row.start.amount))
            * row.offered.amount
            for row in measured
        ),
        Fraction(),
    )
    lost, peak = Fraction(), Fraction()
    moment = next(
        (max(start, row.start.amount) for row in measured if row.offered.amount), start
    )
    for row in _span_traffic(traffic, start, end):
        begin, finish = max(start, row.start.amount), min(end, row.end.amount)
        if begin >= finish:
            continue
        rate = sum((value.amount for value in row.loss.values()), Fraction())
        lost += (finish - begin) * rate
        if row.offered.amount and (share := rate / row.offered.amount) > peak:
            peak, moment = share, begin
    return {
        "status": None if offered else "no_traffic",
        "reason": None if offered else _gap_reason("no_traffic", None),
        "lost": Quantity(lost, (run.rate_unit, run.time_unit)),
        "offered": Quantity(offered, (run.rate_unit, run.time_unit)),
        "share": lost / offered if offered else None,
        "peak_share": peak if offered else None,
        "peak_at": Quantity(moment, run.time_unit) if offered else None,
    }


def _period_window(
    periods: list[Object],
    events: Sequence[Object],
    left: Fraction,
    right: Fraction,
    unit: str,
) -> tuple[Fraction, Fraction, list[Object]]:
    """Keep the requested interval whole when an edge falls inside convergence."""
    for row in periods:
        if "settled" not in row:
            break
        start, stop = row["start"].amount, (row["settled"] or row["end"]).amount
        if start < left < stop:
            left = start
        if start < right < stop:
            right = stop

    def clipped(row: Object) -> Object:
        start, end = max(left, row["start"].amount), min(right, row["end"].amount)
        found = dict(
            row,
            start=Quantity(start, unit),
            end=Quantity(end, unit),
            events=[
                i for i in row["events"] if left <= events[i]["instant"].amount < right
            ],
        )
        if (settled := row.get("settled")) is not None:
            found["settled"] = Quantity(max(start, min(end, settled.amount)), unit)
            found["during_outside"] = row["start"].amount < settled.amount <= start
            found["after_outside"] = end <= settled.amount < row["end"].amount
            found["no_change"] = (
                row["start"].amount == settled.amount and start == settled.amount
            )
        return found

    return (
        left,
        right,
        [
            clipped(row)
            for row in periods
            if row["start"].amount < right and left < row["end"].amount
        ],
    )


def _period_readings(
    periods: list[Object],
    traffic: tuple[TrafficPeriod, ...],
    measurement: tuple[TrafficPeriod, ...] | None,
    run: TimeRun,
    gap: ReadingGap | None,
) -> None:
    covered_end = run.covered[1].amount
    for period in periods:
        if "settled" not in period:
            continue
        settled = period["settled"]
        duration = _convergence_part(period)
        unfinished = duration.gap if period["unfinished"] else None
        still = "no_change"
        if duration.gap is not None and duration.gap.kind == "no_delay":
            still = "no_delay"
        start, middle, end = (
            period["start"].amount,
            (settled or period["end"]).amount,
            period["end"].amount,
        )
        when = (
            (
                "during",
                start,
                middle,
                still if period.get("no_change") else "no_time",
            ),
            ("after", middle, end, "no_time"),
        )
        for phase, left, right, empty in when:
            outside = period.get(f"{phase}_outside", False)
            reading: Object = (
                _span_loss(traffic, measurement, left, right, run)
                if left < right
                else {"status": "not_in_interval" if outside else empty}
            )
            missing = reading["status"]
            stopped = gap if right == covered_end else None
            phase_gap = ReadingGap(missing) if missing else None
            if not outside:
                if phase == "after":
                    if unfinished is not None:
                        phase_gap, missing = unfinished, unfinished.kind
                    elif stopped and missing != "no_time":
                        phase_gap = stopped
                elif not missing and unfinished and unfinished.kind != "interrupted":
                    phase_gap = unfinished
            period[f"peak_{phase}"] = reading.get("peak_share")
            period[f"peak_{phase}_status"] = missing
            period[f"peak_{phase}_reading"] = combine_readings(
                "largest", [PartReading(reading.get("peak_share"), phase_gap)]
            ).view()
        period["duration"] = duration.value
        period["duration_reading"] = combine_readings("largest", [duration]).view()


def _convergence_part(period: Object) -> PartReading:
    if period.get("during_outside"):
        return PartReading(None, ReadingGap("not_in_interval"))
    return period["_convergence"]


def _convergence_without_recovery(
    run: TimeRun, left: Fraction, right: Fraction, selected: bool
) -> PartReading:
    """The convergence time of a run, or of an interval that has all of one."""
    unknown = PartReading(None, ReadingGap("not_recorded"))
    begin, finish = (bound.amount for bound in run.covered)
    if begin == finish:
        # The run stopped at once, and its route changes would not say more.
        return PartReading(None, run.gap or ReadingGap("not_reached"))
    if selected or left == right:
        return unknown
    spans, longest = spans_without_recovery(run)
    if (left, right) == (begin, finish):
        return longest
    found = [one for one in spans if one.start < right and left < one.end]
    if len(found) != 1:
        return unknown
    (span,) = found
    if span.settled is None or not span.start <= left < right:
        return unknown
    if span.start < span.settled <= left:
        return PartReading(None, ReadingGap("not_in_interval"))
    whole = span.start == left and span.settled <= right
    return span.reading if whole or span.settled == span.start else unknown


def _event_in_selection(
    event: Mapping[str, object],
    where: Mapping[str, object],
    operation: Mapping[str, object] | None,
) -> bool:
    """Retain the selected participant's events even when they lose nothing."""
    if "operation" in where:
        return operation is not None and _identity(operation) == _identity(
            where["operation"]
        )
    element = event.get("element")
    if not isinstance(element, Mapping):
        return False
    if "element" in where and _identity(element) == _identity(where["element"]):
        return True
    return "node" in element and "node" in where and element["node"] == where["node"]


def _breakdown(
    run: TimeRun,
    model: Model,
    by: LossKey,
    where: Mapping[str, object],
    selected_loss: bool,
    measured: bool,
    start: Fraction,
    end: Fraction,
    offset: int,
    limit: int,
    project: Callable[[Fraction], Fraction],
    label: Callable[[object], str | None],
    *,
    export: tuple[Literal["run", "interval"], str, int, int] | None = None,
) -> Object:
    table = model.tables()["nodes"]
    asns = {table.value("asn", index) for index in range(len(table))} - {None}
    options = [key for key in _BREAKDOWNS if key != "as" or len(asns) > 1]
    operated = has_operations(run)
    if operated:
        options.append("operation")
    if by not in (*options, "demand"):
        raise ValueError("Choose a loss breakdown available in this run")
    result = (
        losses(run, by=by, where=where, within=(start, end))
        if measured and (not where or selected_loss)
        else None
    )
    rows = result.rows if result is not None else ()
    unknown = (
        result.unknown
        if result is not None and by in {"element", "operation"}
        else None
    )
    no_failure = result.no_failure if result is not None and by == "element" else None
    bands = _failure_bands(run, start, end) if by == "element" else {}
    missing = bands.keys() - {_identity(row.key) for row in rows}
    if "element" in where:
        missing &= {_identity(where["element"])}
    zero = Quantity(Fraction(), (run.rate_unit, run.time_unit)) if measured else None

    def amount_row(
        key: object,
        lost: Quantity | None,
        alone: Quantity | None,
        worst: object,
        worst_lost: Quantity | None,
    ) -> Object:
        return {
            "key": key,
            "lost": lost,
            "alone": alone,
            "worst": worst,
            "worst_lost": worst_lost,
            "label": label(key),
            **(spans(key) if by == "element" else {}),
        }

    def spans(key: object) -> Object:
        found = bands.get(_identity(key), (None, []))[1]
        return {
            "failures": len(found),
            "down_time": Quantity(_down_time(found), run.time_unit),
            "bands": [
                {
                    "start": Quantity(begin, run.time_unit),
                    "end": Quantity(end, run.time_unit),
                    "left": project(begin),
                    "right": project(end),
                }
                for begin, end in found
            ],
        }

    empty = sorted(missing, key=lambda key: (-_down_time(bands[key][1]), key))
    sources = chain(
        ((row.key, row.lost, row.alone, row.worst, row.worst_lost) for row in rows),
        ((bands[key][0], zero, zero, None, None) for key in empty),
    )
    if export:
        scope, question, study, run_index = export
        name = "works" if by == "operation" else by
        file = StringIO(newline="")
        csv = writer(file)
        unit = _unit_text((run.rate_unit, run.time_unit))
        columns = (
            ("Work", "Action", "Target", "Campaigns")
            if by == "operation"
            else ({"element": "Failure", "as": "AS", "node": "Node"}.get(by, "Demand"),)
        )
        csv.writerow(
            (
                *columns,
                "Row",
                f"Lost volume ({unit})",
                f"Sole cause ({unit})",
                "Question",
                "Time study",
                "Run",
                "Reducer",
                "Scope",
                f"From ({run.time_unit})",
                f"To ({run.time_unit})",
                f"Horizon ({run.time_unit})",
                "Run status",
                "complete",
                "reason",
            )
        )
        gap = run.gap
        scope_gap = gap if scope == "run" else None
        interval = (
            question,
            study,
            run_index,
            "sum",
            scope,
            _csv_number(start),
            _csv_number(end),
            _csv_number(run.horizon.amount),
            str(gap) if gap else "complete",
        )

        def loss_reading(amount: Quantity | None):
            missing = scope_gap or (
                ReadingGap("not_recorded") if amount is None else None
            )
            return combine_readings("sum", [PartReading(amount, missing)])

        def loss_value(value: Quantity | Fraction | None) -> str | None:
            return _csv_number(value.amount if isinstance(value, Quantity) else value)

        def append(identity, kind, lost, alone, complete, reason):
            csv.writerow(
                (
                    *identity,
                    kind,
                    loss_value(lost),
                    loss_value(alone),
                    *interval,
                    str(complete).lower(),
                    reason,
                )
            )

        written = False
        for key, lost, alone, _, _ in sources:
            if by == "operation" and isinstance(key, Mapping):
                names = key.get(
                    "campaigns", (key["campaign"],) if "campaign" in key else ()
                )
                identity = (
                    key["name"],
                    key["kind"],
                    _element_text(key["target"]),
                    ", ".join(names),
                )
            else:
                identity = (
                    label(key)
                    or (_element_text(key) if isinstance(key, Mapping) else str(key)),
                )
            lost_reading, alone_reading = loss_reading(lost), loss_reading(alone)
            append(
                identity,
                "participant",
                lost_reading.value,
                alone_reading.value,
                lost_reading.complete and alone_reading.complete,
                lost_reading.reason or alone_reading.reason,
            )
            written = True
        unnamed = ("",) * len(columns)
        if unknown is not None and unknown.amount:
            append(
                unnamed,
                "unknown_participants",
                unknown,
                None,
                False,
                "unknown participants"
                if scope_gap is None
                else f"unknown participants; {scope_gap}",
            )
            written = True
        if no_failure is not None and no_failure.amount:
            reading = loss_reading(no_failure)
            append(
                unnamed,
                "no_failed_participant",
                reading.value,
                None,
                reading.complete,
                reading.reason,
            )
            written = True
        if not written:
            reading = loss_reading(zero)
            append(
                unnamed,
                "interval",
                reading.value,
                None,
                reading.complete,
                reading.reason,
            )
        suffix = ("-interval" if scope == "interval" else "") + (
            "-stopped" if gap else ""
        )
        filename = f"run-{name}{suffix}"
        return {"csv": file.getvalue(), "filename": f"{filename}.csv"}

    total = len(rows) + len(empty)
    selection = next(iter(where.items()), None)
    return {
        "options": options,
        "by": by,
        "recovery_saved": "recovery" in run._row,
        "unknown_bgp": result.unknown_bgp
        if result is not None and by in {"element", "operation"}
        else None,
        **(
            {
                "participant_by": selection[0],
                "participant": selection[1],
                "participant_label": label(selection[1]),
            }
            if selection is not None
            else {}
        ),
        "unknown": unknown,
        "no_failure": no_failure,
        **(
            {"operation": result.operation if result is not None else None}
            if operated
            else {}
        ),
        "total": total,
        "previous": max(0, offset - limit) if offset else None,
        "next": offset + limit if offset + limit < total else None,
        "rows": [amount_row(*row) for row in islice(sources, offset, offset + limit)],
    }


def _map_losses(
    run: TimeRun, start: Fraction, end: Fraction, where: Mapping[str, object]
) -> Object:
    links = time_losses(
        run, "element", where, Fraction(0), (start, end), only_down=True
    )
    nodes = losses(run, by="node", where=where, within=(start, end))
    return {
        "element": [{"key": row.key, "volume": row.lost} for row in links.rows],
        "node": [{"key": row.key, "volume": row.lost} for row in nodes.rows],
    }


def _work(
    run: TimeRun,
    offset: int,
    limit: int,
    model: Model,
    action: _Phase,
    *,
    read_losses: bool,
) -> Object:
    tasks = run.tasks or ()
    page = tasks[offset : offset + limit]
    zero = None
    by_task = {}
    start, end = run.covered
    if read_losses and page and start.amount < end.amount and "delivery" in run._row:
        bounds = start.amount, end.amount
        result = time_losses(
            run, "operation", {}, Fraction(), bounds, merge_work_phases=True
        )
        if not result.unanswered:
            zero = Quantity(Fraction(), (run.rate_unit, run.time_unit))
        by_task = {
            _identity((row.key["name"], row.key["target"])): row
            for row in result.rows
            if row.key["kind"] == "work"
        }

    def task_losses(task: TaskWork) -> Object:
        found = by_task.get(
            _identity((task.plan, operation_target(task.kind, task.target)))
        )
        return (
            {"lost": zero, "alone": zero}
            if found is None
            else {
                "lost": found.lost,
                "alone": found.alone,
            }
        )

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

    def wait_row(wait: WorkWait) -> Object:
        row = {"start": wait.interval[0], "end": wait.interval[1]}
        if gate := gate_wait(wait.reason, run):
            return {**row, "label": gate[0], **gate[1]}
        return {
            **row,
            "label": _reason_text(wait.reason, run),
            "fields": wait_fields(wait.reason),
        }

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
            "slack": finish.slack,
        },
        "campaigns": campaigns,
        "tasks": [
            {
                "plan": task.plan,
                "element": task.target,
                "kind": task.kind,
                "status": task.status,
                **task_losses(task),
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
                "waits": [wait_row(wait) for wait in task.waits],
            }
            for task in page
        ],
    }


def _run_order(runs: Sequence[TimeRun], index: int) -> tuple[bool, bool, Fraction]:
    run = runs[index]
    lost = run.lost
    return (
        bool(run.weight),
        run.complete,
        lost.amount if lost is not None else Fraction(-1),
    )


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
    event_order: Literal["loss", "time", "during", "after", "convergence"] = "time",
    by: LossKey = "element",
    participant: str | None = None,
    participant_by: LossKey | None = None,
    network_revision: str | None = None,
    map_losses_only: bool = False,
    work_losses: bool = True,
    format: Literal["json", "csv"] = "json",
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
    if by not in _SELECTORS or participant_by not in (None, *_SELECTORS):
        raise ValueError("Choose a loss breakdown available in this run")
    if format not in ("json", "csv"):
        raise ValueError("Choose JSON or CSV for the run")
    if event_order not in ("loss", "time", "during", "after", "convergence"):
        raise ValueError("Choose the order of the events")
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
    if by == "operation" and not has_operations(chosen):
        raise ValueError("Choose a loss breakdown available in this run")
    left, right = _window(chosen, start, end)
    begin, finish = (bound.amount for bound in chosen.covered)
    measurement = chosen.traffic
    traffic = measurement or ()
    converged, periods = _periods(chosen, traffic)
    actual_events = chosen.events
    assert record.model is not None
    action = phase_reader(record.model)
    left, right, window = _period_window(
        periods, actual_events, left, right, chosen.time_unit
    )
    whole_coverage = begin == left < right == finish
    requested_gap = chosen.gap if start is None and end is None else None
    where = {} if participant is None else {participant_by or by: selected}
    traffic_saved = measurement is not None and left < right
    if traffic_saved and where:
        assert measurement is not None
        traffic = _selected_traffic(chosen, where, left, right, measurement)
    if traffic_saved and (where or not whole_coverage):
        _scoped_periods(window, traffic, chosen)
    operations = (
        operation_events(chosen)
        if format == "json" and "operation" in where and not map_losses_only
        else {}
    )
    if where:
        window = [
            row
            for row in window
            if (row["lost"] is not None and traffic_saved and row["lost"].amount)
            or any(
                _event_in_selection(actual_events[index], where, operations.get(index))
                for index in row["events"]
            )
        ]
    if map_losses_only:
        return json_value(
            {
                "revision": record.content_sha256,
                "map_losses": _map_losses(chosen, left, right, where)
                if any(
                    row.loss and row.start.amount < right and left < row.end.amount
                    for row in traffic
                )
                else None,
            }
        )
    scheduled = bool(chosen.tasks or chosen.health or chosen.campaigns or chosen.finish)
    schedule_view = scheduled or not converged
    axis_events = [
        event["instant"]
        for event in actual_events
        if not schedule_view or event["kind"] not in {"task_wait", "health_wait"}
    ]
    tracks = (
        time_tracks(
            chosen,
            action,
            ((row.start.amount, row.end.amount) for row in traffic if row.loss),
            include_failures=True,
        )
        if schedule_view
        else None
    )
    chart = _chart(
        traffic,
        left,
        right,
        pixels,
        chosen,
        tracks,
        network_traffic=measurement if where else None,
    )
    if not traffic_saved:
        chart["share_reason"] = (
            _reading_reason("not_reached", message=incomplete_window(chosen))
            if left == right and not chosen.complete
            else _reading_reason(
                "not_recorded", message="Traffic over time was not saved."
            )
        )
    project = chart.pop("position")
    if at is None and schedule_view:
        losing = [
            row
            for row in traffic
            if row.loss
            and row.offered.amount
            and row.start.amount < right
            and left < row.end.amount
        ]
        most = max(
            losing,
            key=lambda row: sum(rate.amount for rate in row.loss.values())
            / row.offered.amount,
            default=None,
        )
        at = fraction_text(left if most is None else max(left, most.start.amount))
    instant = None if at is None else _instant(chosen, at, left, right, window)
    if instant is not None:
        instant["position"] = project(instant["at"].amount)
        moment = instant["at"].amount
        rows = [row for row in traffic if row.start.amount <= moment < row.end.amount]
        if rows and (offered := rows[0].offered.amount):
            instant["share"] = (
                sum(rate.amount for rate in rows[0].loss.values()) / offered
            )
        elif where and traffic_saved:
            instant["share"] = Fraction()
        bounds = sorted(
            {
                left,
                right,
                *(
                    instant.amount
                    for instant in axis_events
                    if left < instant.amount < right
                ),
            }
        )
        index = min(len(bounds) - 2, bisect_right(bounds, moment) - 1)
        if schedule_view and index >= 0:
            interval = bounds[index], bounds[index + 1]
            instant["span"] = [Quantity(bound, chosen.time_unit) for bound in interval]
            instant["span_positions"] = [project(bound) for bound in interval]
            instant["span_loss"] = _span_loss(traffic, measurement, *interval, chosen)
    volume = cast(Quantity, chart["volume"])
    element_label = element_labels(record.model)

    def label(key: object) -> str | None:
        if isinstance(key, Mapping) and {"kind", "name", "target"} <= key.keys():
            return operation_label(key)
        return element_label(key)

    if format == "csv" and not traffic_saved:
        raise ValueError("Traffic over time was not saved")

    breakdown = (
        _breakdown(
            chosen,
            record.model,
            by,
            where,
            volume.amount > 0,
            traffic_saved,
            left,
            right,
            breakdown_offset,
            limit,
            project,
            label,
            export=(
                "interval" if start is not None or end is not None else "run",
                question,
                study,
                run,
            )
            if format == "csv"
            else None,
        )
        if traffic_saved or converged and by == "element" and left < right
        else None
    )
    if format == "csv":
        assert breakdown is not None
        return breakdown
    network = None
    map_losses = None
    if network_revision is not None:
        if network_revision != record.content_sha256:
            network = topology_view(record.model)
        if volume.amount > 0:
            map_losses = _map_losses(chosen, left, right, where)

    def event_row(event: Mapping[str, object]) -> Object:
        kind = event["kind"]
        original = _event_text(event, action, chosen) or str(kind).replace("_", " ")
        return {
            "at": event["instant"],
            "label": _event_text(event, action, chosen, label) or original,
            "description": original,
            **event_display(event, action, chosen),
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
        if right == finish and not where
        else []
    )
    ordered = [
        (index, row)
        for index, row in enumerate(window)
        if row["events"]
        or row["start"].amount != begin
        or row["lost"] is None
        or row["lost"].amount != 0
    ]
    by_peak = converged and event_order in ("during", "after")
    if event_order != "time" and converged:
        ordered = [
            item
            for item in ordered
            if item[1]["events"] or item[1]["lost"] and item[1]["lost"].amount
        ]
        if by_peak:
            _period_readings(
                [row for _, row in ordered], traffic, measurement, chosen, requested_gap
            )

        def rank(item: tuple[int, Object]) -> tuple[bool, Fraction | float]:
            _, row = item
            if event_order == "convergence":
                reading = _convergence_part(row)
                return False, -reading.value.amount if isinstance(
                    reading.value, Quantity
                ) else float("inf")
            if event_order == "loss":
                incomplete = requested_gap is not None and row["end"].amount == finish
                return incomplete, -row["lost"].amount if row[
                    "lost"
                ] is not None else float("inf")
            peak = row.get(f"peak_{event_order}")
            return not row[f"peak_{event_order}_reading"][
                "complete"
            ], -peak if peak is not None else float("inf")

        ordered.sort(key=rank)
    if offset is None:
        period = instant["period"] if instant is not None else None
        position = next(
            (index for index, (key, _) in enumerate(ordered) if key == period), 0
        )
        offset = position // limit * limit
    page = [
        dict(period, index=index) for index, period in ordered[offset : offset + limit]
    ]
    if not by_peak:
        _period_readings(page, traffic, measurement, chosen, requested_gap)
    for row in page:
        row["initial_loss"] = (
            not row["events"]
            and row["start"].amount == begin
            and row["lost"] is not None
            and row["lost"].amount > 0
        )
        if (part := row.pop("_convergence", None)) is not None:
            row["lasted"] = part.value
        gap = requested_gap if row["end"].amount == finish else None
        if row["lost"] is None:
            gap = gap or ReadingGap("not_recorded")
        row["lost_reading"] = combine_readings(
            "sum", [PartReading(row["lost"], gap)]
        ).view()
    if converged:
        parts = [_convergence_part(row) for row in window]
        if requested_gap and not any(part.gap == requested_gap for part in parts):
            parts.append(PartReading(None, requested_gap))
    else:
        parts = [_convergence_without_recovery(chosen, left, right, bool(where))]
    convergence = combine_readings(
        "largest",
        [explained(part, chosen) for part in parts]
        or [PartReading(None, ReadingGap("no_time"))],
    )
    duration = convergence.value
    lost = (
        volume
        if traffic_saved
        else chosen.lost
        if not where and whole_coverage
        else None
    )
    loss_reading = combine_readings(
        "sum",
        [
            PartReading(
                lost,
                requested_gap or (ReadingGap("not_recorded") if lost is None else None),
            )
        ],
    )
    # Excused traffic belongs to no participant of the losses.
    excused = None if where else chosen._excused_between(left, right)
    track_rows = []
    if tracks is not None:
        by_member: dict[str, list[Object]] = {}
        for row in (*tracks["rows"], *(tracks["failures"] or {}).get("rows", ())):
            name = row["name"].removeprefix("node ")
            by_member.setdefault(name, []).extend(row["bars"])
        for name, bars in by_member.items():
            failed = [
                (
                    read_fraction(bar["start"]["exact"]),
                    read_fraction(bar["stop"]["exact"]),
                )
                for bar in bars
                if bar["kind"] == "failed"
            ]
            clipped = []
            for bar in bars:
                first = max(left, read_fraction(bar["start"]["exact"]))
                last = min(right, read_fraction(bar["stop"]["exact"]))
                if bar["kind"] == "unhealthy" and any(
                    start <= first < last <= stop for start, stop in failed
                ):
                    continue
                if first < last:
                    clipped.append(
                        {**bar, "left": project(first), "right": project(last)}
                    )
            if clipped:
                track_rows.append({"name": name, "bars": clipped})
        track_rows.sort(
            key=lambda row: not any(bar["kind"] == "failed" for bar in row["bars"])
        )
    finish_at = chosen.finish.finish_by if chosen.finish is not None else None
    if finish_at is not None and left <= finish_at.amount <= right:
        chart["deadline"] = project(finish_at.amount)
    chart["positions"] = [
        {"at": at, "position": project(at.amount)}
        for at in dict.fromkeys(
            [Quantity(left, chosen.time_unit)]
            + [at for at in axis_events if left < at.amount < right]
        )
    ][:500]
    if schedule_view:
        # The browser decides which labels fit without covering their neighbours.
        times = {left, right}
        times.update(
            event_at.amount
            for event in actual_events
            if left < (event_at := cast(Quantity, event["instant"])).amount < right
        )
        chart["ticks"] = [
            {"at": Quantity(at, chosen.time_unit), "position": project(at)}
            for at in sorted(times)
        ]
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
            "record_questions": [
                {"name": name, "timed": name in questions} for name in record
            ],
            "studies": [
                {"index": index, "name": item.name}
                for index, item in enumerate(studies)
                if item.runs
            ],
            "runs": [
                {
                    "index": index,
                    "control": runs[index].control,
                    # A network under planned work is called by the work.
                    **(
                        {"name": calm_name((task,))}
                        if runs[index].control and (task := runs[index].task)
                        else {}
                    ),
                    **drawn(runs[index]),
                }
                for index in ranked
            ],
            **drawn(chosen),
            "complete": chosen.complete,
            "covered": chosen.covered,
            "horizon": chosen.horizon,
            "incomplete_window": None if chosen.complete else incomplete_window(chosen),
            "lost": lost,
            "lost_reading": loss_reading.view(),
            "excused_reading": combine_readings(
                "sum", [PartReading(excused, requested_gap)]
            ).view()
            if excused is not None and excused.amount
            else None,
            "stable_from": chosen.stable_from,
            "stable_reason": _gap_reason("not_reached", None)
            if chosen.stable_from is None
            else None,
            "convergence_time": duration,
            "convergence_reading": convergence.view(),
            "convergence_at_least": any(
                gap.kind in {"stopped", "not_reached"} for gap, _ in convergence.gaps
            ),
            "variant": "schedule" if schedule_view else "recovery",
            "scheduled": scheduled,
            "tracks": track_rows,
            "tracks_omitted": 0
            if tracks is None
            else tracks["rows_omitted"]
            + (tracks["failures"] or {}).get("rows_omitted", 0),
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
                "convergence_periods": sum(bool(item["events"]) for item in window)
                if converged
                else None,
                "rows": page,
                "ended": ended if offset <= len(ordered) <= offset + limit else [],
                "total": len(ordered),
                "offset": offset,
                "previous": max(0, offset - limit) if offset else None,
                "next": offset + limit if offset + limit < len(ordered) else None,
            },
            "work": _work(
                chosen,
                work_offset,
                limit,
                record.model,
                action,
                read_losses=work_losses,
            ),
        }
    )
