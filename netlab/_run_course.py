"""The whole network's traffic over a run, and the run cut where its routing settles."""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from itertools import pairwise
from typing import TYPE_CHECKING

from ._combined import PartReading, ReadingGap
from .results import Quantity, _LossByReason

if TYPE_CHECKING:
    from ._recovery import Recovery
    from .results import TimeRun


@dataclass(frozen=True, slots=True)
class TrafficPeriod:
    """Rates of all demands together, constant from the start to the end."""

    start: Quantity
    end: Quantity
    offered: Quantity
    delivered: Quantity
    excused: Quantity
    loss: Mapping[str, Quantity]
    """The lost rate for each reason that loses traffic."""


@dataclass(frozen=True, slots=True)
class ConvergencePeriod:
    """The time from one event of a run, or several that overlap, to the next one."""

    start: Quantity
    settled: Quantity | None
    """The last route change (the start if none changed), or None if interrupted."""
    end: Quantity
    events: tuple[int, ...]
    """Places in ``TimeRun.events`` of the events that changed the network."""
    lost_before: Quantity | None
    lost_after: Quantity | None
    excused: Quantity | None
    peak: DirectionPeak | None
    last_change: Quantity | None = None
    """The last observed routing change, even if the run did not confirm settlement."""

    def convergence(self, run: TimeRun) -> PartReading:
        """The time from the start to the last route change, as `convergence_reading`."""
        return explained(self._lasted(run), run, self.start.amount, self.end.amount)

    def _lasted(self, run: TimeRun) -> PartReading:
        gap = convergence_gap(run, self.end.amount) if self.settled is None else None
        if gap is not None and gap.kind == "interrupted":
            return PartReading(None, gap)
        last = self.settled or self.last_change
        if last is None:
            return convergence_reading(None, gap)
        lasted = Quantity(last.amount - self.start.amount, last.unit)
        return convergence_reading(lasted, gap)


def convergence_gap(run: TimeRun, end: Fraction) -> ReadingGap:
    """Why routes were still changing when a period ended."""
    if end < run.covered[1].amount:
        return ReadingGap("interrupted")
    return run.gap or ReadingGap("not_reached")


def convergence_reading(lasted: Quantity | None, gap: ReadingGap | None) -> PartReading:
    """The convergence time, which every page takes from here.

    ``lasted`` is the time from an event to the last change of a route that it caused.
    ``gap`` says why the run does not know that the routes were at rest then. The time
    is then a lower bound. Without any change there is no convergence to measure.
    """
    if lasted is not None and lasted.amount:
        return PartReading(lasted, gap)
    return PartReading(None, gap or ReadingGap("no_change"))


NEEDS_RECOVERY = (
    "Routing changes are not recorded: set recovery: true under study.time_outputs"
)
"""Why a convergence time is not known, and how to have it. Every page and text says it."""


def without_time(run: TimeRun, start: Fraction, end: Fraction) -> ReadingGap:
    """Why no time passed until routes were at rest: none changed, or all at once."""
    from netlab_model import read_fraction

    recorded = () if run.recovery is None else run.recovery.changes
    changes = [change.instant.amount for change in recorded]
    # A run without its route changes, or without traffic, still has the last table.
    if (table := run._row["convergence"].get("last_fib_update")) is not None:
        changes.append(read_fraction(table))
    moved = any(start <= at < end for at in changes)
    return ReadingGap("no_delay" if moved else "no_change")


def explained(
    part: PartReading, run: TimeRun, start: Fraction, end: Fraction
) -> PartReading:
    """A convergence time whose gap says what the run shows or what it had to record."""
    if part.gap is None:
        return part
    if part.gap.kind == "no_change":
        return PartReading(None, without_time(run, start, end))
    if part.gap.kind == "not_recorded" and run.recovery is None:
        return PartReading(None, ReadingGap("not_recorded", NEEDS_RECOVERY))
    return part


def convergence_reason(gaps: Iterable[ReadingGap]) -> str | None:
    """Why convergence times are unknown or only bounds, in one line, if they are."""
    found = tuple(gaps)
    if any(gap.reason == NEEDS_RECOVERY for gap in found):
        return NEEDS_RECOVERY
    return "; ".join(map(str, found)) or None


@dataclass(frozen=True, slots=True)
class DirectionPeak:
    """The highest measured utilization of a selected link direction."""

    direction: tuple[str, str, str]
    instant: Quantity
    load: Quantity
    capacity: Quantity
    scope: tuple[str, str]

    @property
    def utilization(self) -> Fraction:
        return self.load.amount / self.capacity.amount


def traffic(run: TimeRun) -> tuple[TrafficPeriod, ...] | None:
    from netlab_model import read_fraction

    rows = run._row.get("delivery")
    if rows is None:
        return None
    # What starts and stops at each instant. The running sums stay exact.
    changes: defaultdict[Fraction, defaultdict[str, Fraction]] = defaultdict(
        lambda: defaultdict(Fraction)
    )
    for row in rows:
        start, end = map(read_fraction, row["interval"])
        rates = {name: row[name] for name in ("offered", "delivered", "excused")}
        rates |= {f"loss {reason}": rate for reason, rate in row["loss"].items()}
        for name, rate in rates.items():
            if rate:
                changes[start][name] += read_fraction(rate)
                changes[end][name] -= read_fraction(rate)
    covered = [bound.amount for bound in run.covered]
    held: defaultdict[str, Fraction] = defaultdict(Fraction)
    found: list[tuple[Fraction, dict[str, Fraction]]] = []
    for at in sorted({covered[0], *changes}):
        for name, change in changes.get(at, {}).items():
            held[name] += change
        now = {name: rate for name, rate in held.items() if rate}
        if at < covered[1] and (not found or found[-1][1] != now):
            found.append((at, now))
    ends = [at for at, _ in found[1:]] + ([covered[1]] if found else [])

    def quantity(value: Fraction) -> Quantity:
        return Quantity(value, run.rate_unit)

    return tuple(
        TrafficPeriod(
            Quantity(at, run.time_unit),
            Quantity(end, run.time_unit),
            quantity(now.get("offered", Fraction(0))),
            quantity(now.get("delivered", Fraction(0))),
            quantity(now.get("excused", Fraction(0))),
            _LossByReason(
                (name.removeprefix("loss "), quantity(value))
                for name, value in sorted(now.items())
                if name.startswith("loss ")
            ),
        )
        for (at, now), end in zip(found, ends, strict=True)
    )


def _loss_integral(
    rows: tuple[TrafficPeriod, ...],
) -> Callable[[Fraction], tuple[Fraction, Fraction]]:
    """Look up exact accumulated loss and excused volume within coverage."""
    starts = [row.start.amount for row in rows]
    lost, excused = [Fraction(0)], [Fraction(0)]
    rates = [
        sum((value.amount for value in row.loss.values()), Fraction(0)) for row in rows
    ]
    for row, rate in zip(rows, rates, strict=True):
        duration = row.end.amount - row.start.amount
        lost.append(lost[-1] + duration * rate)
        excused.append(excused[-1] + duration * row.excused.amount)

    def integral(at: Fraction) -> tuple[Fraction, Fraction]:
        index = bisect_right(starts, at) - 1
        if index < 0:
            return Fraction(0), Fraction(0)
        duration = min(at, rows[index].end.amount) - starts[index]
        return lost[index] + duration * rates[index], excused[index] + duration * rows[
            index
        ].excused.amount

    return integral


def _peaks(run: TimeRun, cuts: list[Fraction]) -> dict[int, DirectionPeak]:
    """Visit each measured direction and the periods it intersects."""
    loads = run.loads
    scope = loads.scope
    if scope is None:
        return {}
    peaks: dict[int, DirectionPeak] = {}
    for direction, readings in loads.directions.items():
        for reading in readings:
            if reading.capacity.amount <= 0:
                continue
            start, end = (bound.amount for bound in reading.interval)
            index = max(0, bisect_right(cuts, start) - 1)
            while index + 1 < len(cuts) and cuts[index] < end:
                instant = Quantity(max(start, cuts[index]), run.time_unit)
                peak = DirectionPeak(
                    direction, instant, reading.value, reading.capacity, scope
                )
                old = peaks.get(index)
                if old is None or (
                    -peak.utilization,
                    peak.instant.amount,
                    peak.direction,
                ) < (-old.utilization, old.instant.amount, old.direction):
                    peaks[index] = peak
                index += 1
    return peaks


def _changes_network(event: Mapping[str, object]) -> bool:
    # Redundant actions can change the network together without an individual effect.
    settings = event.get("set")
    return (
        ("change" in event or "batch" in event)
        and (event.get("work_effect") != "none" or bool(event.get("change")))
        or event["kind"] == "task_end"
        and isinstance(settings, Mapping)
        and "capacity" in settings
    )


def routing_periods(
    run: TimeRun,
    recovery: Recovery | None,
) -> tuple[tuple[Fraction, Fraction | None, Fraction, tuple[int, ...]], ...] | None:
    """Cuts and settling instants without reading traffic or loads."""
    from netlab_model import read_fraction

    if recovery is None:
        return None
    begin, finish = (bound.amount for bound in run.covered)
    if begin == finish:
        return ()
    raw_events = run._row["events"]
    instants = [read_fraction(event["instant"]) for event in raw_events]
    triggers = [
        index
        for index, event in enumerate(raw_events)
        if instants[index] < finish and _changes_network(event)
    ]

    # Use the cause of each change to assign it to a period. A change at the
    # right boundary may finish the preceding period if it was caused there.
    origins: list[Fraction] = []
    windows: dict[Fraction, Fraction] = {}
    for step in recovery.steps:
        origin = (
            instants[step.event]
            if step.event is not None
            else step.start.amount
            if step.after is None
            else origins[step.after]
        )
        origins.append(origin)
        windows[origin] = max(windows.get(origin, origin), step.end.amount)
    changes: list[tuple[Fraction, Fraction]] = []
    observed: set[tuple[Fraction, Fraction]] = set()
    for change in recovery.changes:
        at = change.instant.amount
        if (controller := change.controller) is not None:
            origin = at
            if controller.events is not None:
                first, last = controller.events
                origin = last.amount
                observed.add((first.amount, origin))
        elif change.event is not None:
            origin = instants[change.event]
        else:
            origin = at if change.step is None else origins[change.step]
        changes.append((origin, at))
        windows[origin] = max(windows.get(origin, origin), at)

    busy: list[tuple[Fraction, Fraction]] = []
    for start, end in sorted(windows.items()):
        if start == end:
            continue
        if busy and start < busy[-1][1]:
            busy[-1] = busy[-1][0], max(end, busy[-1][1])
        else:
            busy.append((start, end))
    busy_starts = [start for start, _ in busy]

    cuts = [begin]
    for at in sorted({instants[index] for index in triggers}):
        if not begin < at < finish:
            continue
        # A new cause at the exact end of a busy window starts a new period.
        prior = bisect_right(busy_starts, at) - 1
        if prior < 0 or busy_starts[prior] == at or busy[prior][1] <= at:
            cuts.append(at)
    cuts.append(finish)

    event_groups: defaultdict[int, list[int]] = defaultdict(list[int])
    for index in triggers:
        event_groups[bisect_right(cuts, instants[index]) - 1].append(index)
    latest: dict[int, Fraction] = {}
    for origin, at in changes:
        index = bisect_right(cuts, origin) - 1
        latest[index] = max(latest.get(index, at), at)
    if run.stable_from is not None:
        # Only the routes to destinations with traffic are recorded. The run knows when
        # the last of all routes changed.
        last = len(cuts) - 2
        rest = max(cuts[last], run.stable_from.amount)
        latest[last] = max(latest.get(last, rest), rest)

    # Earlier periods the answer still accounts for ended before its last cause.
    interrupted: set[int] = set()
    for first, last in observed:
        interrupted.update(
            range(bisect_right(cuts, first) - 1, bisect_right(cuts, last) - 1)
        )

    return tuple(
        (
            start,
            None if index in interrupted else min(end, latest.get(index, start)),
            end,
            tuple(event_groups[index]),
        )
        for index, (start, end) in enumerate(pairwise(cuts))
    )


def convergence_periods(run: TimeRun) -> tuple[ConvergencePeriod, ...] | None:
    windows = routing_periods(run, run.recovery)
    if windows is None:
        return None
    if not windows:
        return ()
    cuts = [window[0] for window in windows] + [windows[-1][2]]
    traffic_rows = run.traffic
    integral = None if traffic_rows is None else _loss_integral(traffic_rows)
    peaks = _peaks(run, cuts)
    unit = run.rate_unit, run.time_unit
    found = []
    for index, (start, changed, end, events) in enumerate(windows):
        settled = changed
        if index == len(windows) - 1 and run.stable_from is None:
            settled = None
        lost_before = lost_after = excused = None
        if integral is not None:
            left, excused_left = integral(start)
            right, excused_right = integral(end)
            if settled is not None:
                middle, _ = integral(settled)
                lost_before = Quantity(middle - left, unit)
                lost_after = Quantity(right - middle, unit)
            else:
                lost_before = Quantity(right - left, unit)
            excused = Quantity(excused_right - excused_left, unit)
        found.append(
            ConvergencePeriod(
                Quantity(start, run.time_unit),
                None if settled is None else Quantity(settled, run.time_unit),
                Quantity(end, run.time_unit),
                events,
                lost_before,
                lost_after,
                excused,
                peaks.get(index),
                None if changed is None else Quantity(changed, run.time_unit),
            )
        )
    return tuple(found)
