"""The whole network's traffic over a run, and the run cut where its routing settles."""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import pairwise
from typing import TYPE_CHECKING, NamedTuple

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
    lasted: Quantity | None = None
    """The longest time from an event to the last route change that it caused.

    None if no route changed. A lower bound if the run did not confirm settlement.
    """

    def convergence(self, run: TimeRun) -> PartReading:
        """The longest time from an event to its last route change.

        Events that overlap share a period, but each has its own time.
        """
        return explained(self._lasted(run), run)

    def _lasted(self, run: TimeRun) -> PartReading:
        gap = convergence_gap(run, self.end.amount) if self.settled is None else None
        if gap is not None and gap.kind == "interrupted":
            return PartReading(None, gap)
        return convergence_reading(self.lasted, gap)


def convergence_gap(run: TimeRun, end: Fraction) -> ReadingGap:
    """Why routes were still changing when a period ended."""
    if end < run.covered[1].amount:
        return ReadingGap("interrupted")
    return run.gap or ReadingGap("not_reached")


def convergence_reading(lasted: Quantity | None, gap: ReadingGap | None) -> PartReading:
    """The convergence time, which every page takes from here.

    ``lasted`` is the time from an event to the last change of a route that it caused.
    ``gap`` says why the run does not know that the routes were at rest then. The time
    is then a lower bound. Without any change there is no convergence to measure, and
    changes that took no time leave none either.
    """
    if lasted is not None and lasted.amount:
        return PartReading(lasted, gap)
    return PartReading(
        None, gap or ReadingGap("no_change" if lasted is None else "no_delay")
    )


NEEDS_RECOVERY = (
    "Routing changes are not recorded: set recovery: true under study.time_outputs"
)
"""Why a convergence time is not known, and how to have it. Every page and text says it."""
NEEDS_DELIVERY = (
    "Delivery over time is not recorded: set delivery: true under study.time_outputs"
)
"""The same for a loss over time."""
NEEDS_FULLEST = (
    "The highest link utilization over time is not recorded: "
    "set fullest: true under study.time_outputs"
)
"""The same for the fullest link. A run keeps it also without the loads of the links."""


def explained(part: PartReading, run: TimeRun) -> PartReading:
    """A convergence time whose gap says what an unknown one had to record."""
    if part.gap is None or part.gap.kind != "not_recorded" or run.recovery is not None:
        return part
    return PartReading(None, ReadingGap("not_recorded", NEEDS_RECOVERY))


def convergence_reason(gaps: Iterable[ReadingGap]) -> str | None:
    """Why convergence times are unknown or only bounds, in one line, if they are."""
    said = {
        NEEDS_RECOVERY
        if gap.reason == NEEDS_RECOVERY
        else "routes still changed at the end of the run"
        if gap.kind == "not_reached"
        else str(gap): None
        for gap in gaps
    }
    return "; ".join(said) or None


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


def _instants(run: TimeRun, without: tuple[str, ...]) -> set[Fraction]:
    from netlab_model import read_fraction

    return {
        read_fraction(event["instant"])
        for event in run._row["events"]
        if event["kind"] not in without
    }


_TUNNELS = "tunnel_down", "tunnels_installed"
"""Events that change paths themselves, as a consequence of others."""


def last_change(run: TimeRun) -> Fraction | None:
    """When the last route of a run changed, or None if its quiet time does not say.

    ``run.stable_from`` begins the final quiet time. An event begins it anew even if it
    changes no route, so only a start without an event is the change of a route.
    """
    if run.stable_from is None:
        return None
    quiet = run.stable_from.amount
    # The simulator does not count these two as the end of a quiet time.
    events = _instants(run, ("demand_change", "outage_notice", *_TUNNELS))
    # A run in which nothing changed is quiet from its start.
    return None if quiet in events or quiet == run.covered[0].amount else quiet


def last_table_change(run: TimeRun) -> Fraction | None:
    """When the last table changed until the run stopped, or None if none did."""
    from netlab_model import read_fraction

    at = run._row["convergence"].get("last_fib_update")
    return None if at is None else read_fraction(at)


def _network_changes(events: Sequence[Mapping[str, object]]) -> list[bool]:
    """Whether each event changed the network, also one that took effect with others.

    A failure of what is already down changes nothing, and neither does its end. It has
    its row in the record all the same, so it neither ends nor begins a period.
    """
    changes = {
        (str(event["instant"]), event["position"]): bool(event["change"])
        for event in events
        if "change" in event
    }
    found = []
    for event in events:
        settings = event.get("set")
        # Work ends with a capacity of its own.
        settles = isinstance(settings, Mapping) and "capacity" in settings
        if "change" not in event and "batch" not in event:
            acts = False
        elif "work_effect" in event:
            # Redundant actions can change the network together without an own effect.
            acts = event["work_effect"] != "none" or bool(event.get("change"))
        else:
            head = str(event["instant"]), event.get("batch", event["position"])
            acts = changes[head]
        found.append(acts or settles and event["kind"] == "task_end")
    return found


@dataclass(frozen=True, slots=True)
class ConvergenceSpan:
    """The convergence time from one cause to the next in a run without recovery."""

    start: Fraction
    end: Fraction
    settled: Fraction | None
    """The last route change (the start if none changed), or None if it is unknown."""
    reading: PartReading
    events: tuple[int, ...]
    """Places in ``TimeRun.events`` of the events at the start that changed the network."""
    proven: bool
    """Whether the run with its route changes would have the same part."""


def spans_without_recovery(
    run: TimeRun,
) -> tuple[tuple[ConvergenceSpan, ...], PartReading]:
    """What a run tells of its convergence without its route changes.

    It has the last change of a table and the start of its final quiet time. They
    belong to a cause only if no other one was there until then. Everything else is
    ``not_recorded``, and no value differs from that of the same run with recovery.
    Returns the spans between the causes and the longest time of the whole run.
    """
    from netlab_model import read_fraction

    begin, finish = (bound.amount for bound in run.covered)
    raw = run._row["events"]
    instants = [read_fraction(event["instant"]) for event in raw]
    acting = [
        index
        for index, acts in enumerate(_network_changes(raw))
        if acts and instants[index] < finish
    ]
    causes = sorted({instants[index] for index in acting})
    quiet, table = last_change(run), last_table_change(run)
    changed = table if quiet is None else quiet
    gap = None if run.stable_from is not None else convergence_gap(run, finish)
    controlled = run.controller is not None
    # A controller can move tunnels after a change of the demand. A member of a bundle
    # can fail without a new table.
    proven = not any("circuits" in raw[index].get("change", ()) for index in acting)
    if controlled and changed is not None:
        proven = (
            proven
            and quiet is not None
            and not any(
                event["kind"] == "demand_change" and at <= changed
                for event, at in zip(raw, instants, strict=True)
            )
        )
    # The end of a failure can hide a change that no table shows.
    several = (
        proven
        and len(causes) > 1
        and not controlled
        and (changed is None or causes[0] <= changed < causes[1])
        and all(
            raw[index]["kind"] in ("failed", "outage_start", "task_start")
            for index in acting
        )
    )
    unknown = PartReading(None, ReadingGap("not_recorded", NEEDS_RECOVERY))
    unfinished = unknown if gap is None else PartReading(None, gap)

    def since(
        start: Fraction, end: Fraction
    ) -> tuple[Fraction | None, PartReading, bool]:
        last = end == finish
        if start not in causes and (causes or changed is None):
            if changed is not None and controlled and not proven:
                return None, unfinished if last else unknown, False
            why = gap if last and gap is not None else ReadingGap("no_change")
            return None if last and gap else start, PartReading(None, why), True
        alone = (
            proven
            and len(causes) < 2
            # Without an event the controller moved the tunnels by itself.
            and (bool(causes) or not controlled)
            and (changed is None or changed >= start)
        )
        first = several and start == causes[0] and gap is None
        if alone or first or several and changed is None and gap is None:
            rest = start if changed is None else changed
            lasted = None if changed is None else Quantity(rest - start, run.time_unit)
            return None if gap else rest, convergence_reading(lasted, gap), True
        return None, unfinished if last else unknown, False

    cuts = [begin, *(at for at in causes if at > begin), finish]
    spans = []
    for start, end in pairwise(cuts):
        settled, reading, proven_part = since(start, end)
        events = tuple(index for index in acting if instants[index] == start)
        spans.append(ConvergenceSpan(start, end, settled, reading, events, proven_part))
    if len(causes) < 2:
        return tuple(spans), spans[-1].reading
    if not several:
        return tuple(spans), unfinished
    if changed is None:
        return tuple(spans), convergence_reading(None, gap)
    lasted = Quantity(changed - causes[0], run.time_unit)
    return tuple(spans), convergence_reading(lasted, gap)


class RoutingPeriod(NamedTuple):
    start: Fraction
    settled: Fraction | None
    """The last change (the start if there was none), or None if interrupted."""
    end: Fraction
    events: tuple[int, ...]
    lasted: Fraction | None
    """The longest time from a cause to its last change, or None without a change."""


def _latest_causes(
    recovery: Recovery, instants: Sequence[Fraction]
) -> list[Fraction | None]:
    """The event behind each step. Where several joined it, the latest one."""
    found: list[Fraction | None] = []
    for step in recovery.steps:
        if step.event is not None:
            found.append(instants[step.event])
            continue
        before = (*(() if step.after is None else (step.after,)), *step.joined)
        found.append(
            max((at for i in before if (at := found[i]) is not None), default=None)
        )
    return found


def routing_periods(
    run: TimeRun,
    recovery: Recovery | None,
) -> tuple[RoutingPeriod, ...] | None:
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
        for index, changed in enumerate(_network_changes(raw_events))
        if changed and instants[index] < finish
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
    # The periods join causes that overlap. The time of convergence is that of each cause.
    causes = sorted({begin, *(instants[index] for index in triggers)})
    behind = _latest_causes(recovery, instants)

    def lasted(cause: Fraction | None, at: Fraction) -> Fraction:
        last = at if cause is None else min(cause, at)
        return at - causes[max(0, bisect_right(causes, last) - 1)]

    changes: list[tuple[Fraction, Fraction, Fraction]] = []
    observed: set[tuple[Fraction, Fraction]] = set()
    for change in recovery.changes:
        at = change.instant.amount
        if (controller := change.controller) is not None:
            origin, delay = at, Fraction(0)
            if controller.events is not None:
                first, last = controller.events
                origin = last.amount
                observed.add((first.amount, origin))
                delay = lasted(origin, at)
        elif change.event is not None:
            origin = instants[change.event]
            delay = lasted(origin, at)
        else:
            origin = at if change.step is None else origins[change.step]
            delay = lasted(None if change.step is None else behind[change.step], at)
        changes.append((origin, at, delay))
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
    delays: dict[int, Fraction] = {}
    for origin, at, delay in changes:
        index = bisect_right(cuts, origin) - 1
        latest[index] = max(latest.get(index, at), at)
        delays[index] = max(delays.get(index, delay), delay)
    recorded = {at for _, at, _ in changes}
    # Only the routes to destinations with traffic are recorded. The run knows when the
    # last of all routes changed, or at least the last table.
    quiet, table = last_change(run), last_table_change(run)
    for known in (quiet, table):
        if known is None or known in recorded:
            continue
        index = bisect_right(cuts, known) - 1
        delay = lasted(None, known)
        latest[index] = max(latest.get(index, known), known)
        delays[index] = max(delays.get(index, delay), delay)

    # Earlier periods the answer still accounts for ended before its last cause.
    interrupted: set[int] = set()
    for first, last in observed:
        interrupted.update(
            range(bisect_right(cuts, first) - 1, bisect_right(cuts, last) - 1)
        )

    return tuple(
        RoutingPeriod(
            start,
            None if index in interrupted else min(end, latest.get(index, start)),
            end,
            tuple(event_groups[index]),
            delays.get(index),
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
    for index, (start, changed, end, events, lasted) in enumerate(windows):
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
                None if lasted is None else Quantity(lasted, run.time_unit),
            )
        )
    return tuple(found)
