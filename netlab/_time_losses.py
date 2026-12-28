"""Time-weighted loss using recorded delivery and convergence boundaries."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import pairwise
from typing import TYPE_CHECKING, cast

from netlab_model import fraction_text, read_fraction

from ._losses import (
    _CAUSES,
    LossBreakdown,
    LossKey,
    LossRow,
    Participation,
    TimeWindow,
    WeightedLoss,
    _identity,
    _Part,
    _Rows,
    _Traffic,
)
from ._run_course import RoutingPeriod, routing_periods
from ._time_failures import _changes, batch_change, failure_spans, unmasked_starts
from .results import Quantity, _facts

if TYPE_CHECKING:
    from ._recovery import Recovery
    from .results import TimeRun

_Offset = Quantity | str | int | float | Fraction
_Window = tuple[Fraction, Fraction]
_Leaf = tuple[str, int]
_TimeReading = Callable[[Fraction, Fraction, Fraction, Mapping[str, Fraction]], None]
_STARTS = {"task_start", "task_phase", "health_phase"}
_ENDS = {"task_end", "task_return", "task_interrupt", "health_end"}


def _bounds(window: object, unit: str, argument: str) -> _Window:
    def offset(value: object) -> Fraction:
        if isinstance(value, Quantity):
            if value.unit != unit:
                raise ValueError(f"{argument}: expected {unit}, got {value.unit}")
            return value.amount
        if type(value) not in (int, float, str, Fraction):
            raise ValueError(f"{argument}: expected an exact offset in {unit}")
        return read_fraction(
            str(value) if type(value) is float else cast("int | str | Fraction", value)
        )

    try:
        if (
            not isinstance(window, Sequence)
            or isinstance(window, (str, bytes))
            or len(window) != 2
        ):
            raise ValueError
        left, right = map(offset, window)
        if not 0 <= left < right:
            raise ValueError
    except (TypeError, ValueError, ZeroDivisionError, OverflowError) as error:
        raise ValueError(
            f"{argument}: expected two increasing offsets in {unit}"
        ) from error
    return left, right


def _window_key(start: Fraction, end: Fraction) -> tuple[str, str]:
    return fraction_text(start), fraction_text(end)


def _leaf_ends(run: TimeRun) -> dict[_Leaf, tuple[tuple[str, ...], tuple[str, ...]]]:
    from netlab_model import ask

    model = run._owner_model
    pairs = ask(model, run._row["context"]["question"]).pairs
    demands, nodes = model.demands.addresses, model.nodes.addresses
    return {
        (demands[int(pairs.demand[i])], int(pairs.expansion[i])): (
            (nodes[int(pairs.source[i])],),
            (nodes[int(pairs.target[i])],),
        )
        for i in pairs.leaf_order
    }


@dataclass(frozen=True, slots=True)
class _Slice:
    network_loss: Fraction
    offered: Fraction
    lost: Fraction
    groups: tuple[tuple[tuple[str, ...], Fraction, Fraction], ...]


class _Rates:
    """The rates of all currently covered leaves and the selected participant groups."""

    def __init__(self) -> None:
        self.covered = 0
        self.network_loss = self.offered = self.lost = Fraction(0)
        self.offers: dict[str, Fraction] = defaultdict(Fraction)
        self.losses = Participation()

    def change(self, row: _Slice, sign: int) -> None:
        self.covered += sign
        self.network_loss += sign * row.network_loss
        self.offered += sign * row.offered
        self.lost += sign * row.lost
        for keys, offered, lost in row.groups:
            for key in keys:
                if offered:
                    self._add(self.offers, key, sign * offered)
                if lost:
                    self._add(self.losses.whole, key, sign * lost)
                    if len(keys) == 1:
                        self._add(self.losses.alone, key, sign * lost)

    @staticmethod
    def _add(rows: dict[str, Fraction], key: str, amount: Fraction) -> None:
        rows[key] += amount
        if not rows[key]:
            del rows[key]


def _delivery_changes(
    run: TimeRun, traffic: _Traffic, rows: _Rows, by: LossKey
) -> dict[Fraction, list[tuple[_Slice, int]]]:
    ends = _leaf_ends(run) if traffic.by_leaf else {}
    names: dict[_Leaf, tuple[str, ...] | None] = {}
    changes: dict[Fraction, list[tuple[_Slice, int]]] = defaultdict(list)
    for row in run._row.get("delivery", ()):
        leaf = row["leaf"]["demand"], row["leaf"]["expansion"]
        if leaf not in names:
            sources, destinations = ends[leaf] if traffic.by_leaf else ((), ())
            part = _Part(leaf[0], sources, destinations, 0, 0, {})
            if not traffic.keeps(part):
                names[leaf] = None
            elif by in (*_CAUSES, "reason", "period"):
                names[leaf] = ()
            else:
                names[leaf] = tuple(dict.fromkeys(rows.names(traffic.names(by, part))))
        selected = names[leaf]
        by_reason = {
            reason: read_fraction(rate) for reason, rate in row["loss"].items()
        }
        network_loss = sum(by_reason.values(), Fraction(0))
        offered = lost = Fraction(0)
        groups = ()
        if selected is not None:
            offered = read_fraction(row["offered"])
            if traffic.reason is None:
                lost = network_loss
            else:
                lost = by_reason.get(traffic.reason, Fraction(0))
                by_reason = {traffic.reason: lost}
            if by == "reason":
                groups = tuple(
                    (rows.names((reason,)), Fraction(0), amount)
                    for reason, amount in by_reason.items()
                )
            elif selected:
                groups = ((selected, offered, lost),)
        reading = _Slice(network_loss, offered, lost, groups)
        start, stop = map(read_fraction, row["interval"])
        changes[start].append((reading, 1))
        changes[stop].append((reading, -1))
    return changes


class _Participants:
    """Track what remains in force and what entered this convergence period."""

    def __init__(self) -> None:
        self.changes: dict[Fraction, list[tuple[str, int]]] = defaultdict(list)
        self.entries: dict[Fraction, set[str]] = defaultdict(set)
        self.active: Counter[str] = Counter()
        self.joined: set[str] = set()

    def advance(self, instant: Fraction, *, new_period: bool) -> None:
        if new_period:
            self.joined.clear()
        for key, sign in self.changes.get(instant, ()):
            self.active[key] += sign
            if not self.active[key]:
                del self.active[key]
        self.joined.update(self.entries.get(instant, ()))

    def participants(
        self, *, rebuilding: bool, lost_before: bool | None, unknown_period: bool
    ) -> tuple[set[str], bool]:
        if unknown_period:
            return set(), True
        keys = set(self.active)
        unknown = rebuilding and lost_before is None and bool(keys - self.joined)
        if rebuilding:
            keys = keys | self.joined if lost_before else self.joined
        return keys, unknown


class _Failures(_Participants):
    """Physical causes at an instant and causes that enter the current period."""

    def __init__(
        self, run: TimeRun, operations: _Operations, covered: Fraction
    ) -> None:
        super().__init__()
        self._operations = operations
        spans = failure_spans(run._row, run._owner_model)
        unmasked = unmasked_starts(
            run._row, run._owner_model, spans, operations.down, covered
        )
        self.values: dict[str, Mapping[str, object] | None] = {}
        self.mask_changes: dict[Fraction, list[tuple[str, int]]] = defaultdict(list)
        self.releases: dict[Fraction, set[str]] = defaultdict(set)
        self.masked: Counter[str] = Counter()
        starts_at_zero = {_identity(span.cause) for span in spans if span.start == 0}
        for cause in run._row["case"]["causes"]:
            key = _identity(cause)
            if key not in starts_at_zero:
                self.values[key] = cause
                self.active[key] = 1
        for index, span in enumerate(spans):
            key = _identity(span.cause)
            self.values[key] = span.cause
            released = unmasked.get(index)
            start = span.start if released is None else released.at
            if start != span.start:
                self.mask_changes[span.start].append((key, 1))
                until = start if start is not None else span.stop
                if until is not None:
                    self.mask_changes[until].append((key, -1))
            if start is None:
                continue
            self.changes[start].append((key, 1))
            if released is not None and released.same_element:
                self.releases[start].add(key)
            elif released is not None or span.start_changed:
                self.entries[start].add(key)
            if span.stop is not None:
                self.changes[span.stop].append((key, -1))
                if span.stop_changed:
                    self.entries[span.stop].add(key)

    def advance(self, instant: Fraction, *, new_period: bool) -> None:
        super().advance(instant, new_period=new_period)
        for key, sign in self.mask_changes.get(instant, ()):
            self.masked[key] += sign
            if not self.masked[key]:
                del self.masked[key]
        if released := self.releases.get(instant):
            # A same-element handoff can continue this period's cause without
            # changing the network. It cannot join an unrelated convergence.
            operations = self._operations
            earlier = {
                (_identity(cause["element"]), cause["effect"])
                for key in self.joined
                if (cause := self.values[key]) is not None
            }
            earlier.update(
                (_identity(work["target"]), "down")
                for key in operations.joined
                if (work := operations.values[key])["kind"] == "work"
            )
            for key in released:
                cause = self.values[key]
                assert cause is not None
                element = _identity(cause["element"])
                if (element, "down") in earlier or (
                    element,
                    cause["effect"],
                ) in earlier:
                    self.joined.add(key)
        # An active successor now carries the participation of the ended cause.
        ended = {
            key
            for key, sign in self.changes.get(instant, ())
            if sign < 0 and key in self.joined and key not in self.active
        }
        if ended:
            remaining = {
                _identity((cause["element"], cause["effect"]))
                for key in self.active
                if (cause := self.values[key]) is not None
            }
            self.joined.difference_update(
                key
                for key in ended
                if (cause := self.values[key]) is not None
                and _identity((cause["element"], cause["effect"])) in remaining
            )

    def down_elements(self) -> tuple[object, ...]:
        """Physical outages, even during a period attributed to other events."""
        return tuple(
            cause["element"]
            for key in dict.fromkeys((*self.active, *self.masked))
            if (cause := self.values[key]) is not None and cause["effect"] == "down"
        )


def has_operations(run: TimeRun) -> bool:
    return any(event["kind"] in _STARTS for event in run._row["events"])


def operation_target(section: str, address: object) -> Mapping[str, object]:
    return (
        address
        if isinstance(address, Mapping)
        else {section.removesuffix("s"): address}
    )


def operation_events(run: TimeRun) -> dict[int, Mapping[str, object]]:
    """The attribution key of each work event with a recorded phase or effect."""
    events: dict[int, Mapping[str, object]] = {}
    if has_operations(run):
        _Operations(run, run.recovery, events=events)
    return events


class _Operations(_Participants):
    """The effective phases and their traced effects after a phase ends."""

    def __init__(
        self,
        run: TimeRun,
        recovery: Recovery | None,
        *,
        events: dict[int, Mapping[str, object]] | None = None,
    ) -> None:
        super().__init__()
        self.values: dict[str, Mapping[str, object]] = {}
        self.down: list[tuple[Mapping[str, object], Fraction, Fraction]] = []
        if not has_operations(run):
            return

        traced: dict[int, Fraction] = defaultdict(Fraction)
        if recovery is not None:
            for change in recovery.changes:
                if change.event is not None:
                    traced[change.event] = max(
                        traced[change.event], change.instant.amount
                    )

        running: dict[str, str] = {}
        working_down: dict[str, tuple[Mapping[str, object], Fraction]] = {}
        campaigns: dict[str, tuple[str, ...]] = {}
        maintenance = run._owner_model.maintenance
        phases: dict[str, Sequence[Mapping[str, object]]] = {}
        recorded = run._row["events"]
        snapshots = _changes(recorded)
        run_campaigns = tuple(row["campaign"] for row in run._row.get("campaigns", ()))
        for index, event in enumerate(recorded):
            kind = event["kind"]
            if kind not in _STARTS and kind not in _ENDS:
                continue
            health = kind.startswith("health_")
            name, section, address = event["element"]["group" if health else "task"]
            subject = _identity((health, name, section, address))
            at = read_fraction(event["instant"])
            previous = running.get(subject)
            target = operation_target(section, address)
            if (down := working_down.pop(subject, None)) is not None:
                self.down.append((*down, at))
            if kind == "task_start" and event.get("set"):
                campaigns[subject] = tuple(
                    event.get(
                        "campaigns", run_campaigns if len(run_campaigns) == 1 else ()
                    )
                )
            if health:
                action = "health"
            elif kind in _STARTS:
                if name not in phases:
                    phases[name] = cast(
                        Sequence[Mapping[str, object]],
                        maintenance.value("phases", maintenance.row(name)) or (),
                    )
                program = phases[name]
                phase = program[event.get("phase", 0)] if program else {}
                action = "drain" if "drain" in phase else "work"
                if phase.get("effect") == "down":
                    working_down[subject] = target, at
            else:
                action = (
                    "undrain"
                    if previous is not None and self.values[previous]["kind"] == "drain"
                    else "work"
                )
            # A phase can be masked at its start and still affect delivery
            # later. work_effect describes the event's immediate trace effect.
            has_phase = (
                health
                or previous is not None
                or (kind in _STARTS and bool(phases[name]))
            )
            effect = event.get("work_effect")
            participates = (
                has_phase
                or effect not in (None, "none")
                or (
                    effect is None
                    and (
                        traced[index]
                        or (kind == "task_end" and "capacity" in event.get("set", {}))
                    )
                )
            )
            if previous is not None:
                self.changes[at].append((running.pop(subject), -1))
            names = (
                campaigns.pop(subject, ())
                if kind in _ENDS
                else campaigns.get(subject, ())
            )
            if not participates:
                continue
            key: dict[str, object] = {
                "kind": action,
                "name": name,
                "target": target,
            }
            if len(names) == 1:
                key["campaign"] = names[0]
            elif names:
                key["campaigns"] = names
            identity = _identity(key)
            self.values[identity] = key
            if events is not None:
                events[index] = key
            if (
                effect not in (None, "none")
                or batch_change(event, snapshots)
                or traced[index]
            ):
                self.entries[at].add(identity)
            if kind in _STARTS:
                running[subject] = identity
                self.changes[at].append((identity, 1))
            elif traced[index] > at:
                self.changes[at].append((identity, 1))
                self.changes[traced[index]].append((identity, -1))
        if working_down:
            covered = run.covered[1].amount
            self.down.extend((*down, covered) for down in working_down.values())


def _unknown_bgp(recovery: Recovery | None) -> dict[Fraction, int]:
    """The starts and stops of unknown BGP waits that led to route changes."""
    marks: dict[Fraction, int] = defaultdict(int)
    if recovery is None:
        return marks
    pending = [change.step for change in recovery.changes if change.cause == "unknown"]
    seen = set()
    while pending:
        index = pending.pop()
        if index is None or index in seen:
            continue
        seen.add(index)
        step = recovery.steps[index]
        if step.kind == "bgp_decision" and step.cause == "unknown":
            marks[step.start.amount] += 1
            marks[step.end.amount] -= 1
        pending.append(step.after)
        pending.extend(step.joined)
    return marks


def _unknown_operation_routes(
    recovery: Recovery | None, starts: Sequence[Fraction], operations: _Operations
) -> dict[Fraction, int]:
    """Mark unresolved route changes in a convergence that an operation entered."""
    marks: dict[Fraction, int] = defaultdict(int)
    if recovery is None or not starts or not operations.entries:
        return marks
    entries = sorted(operations.entries)
    origins: list[Fraction] = []
    for step in recovery.steps:
        origin = step.start.amount if step.after is None else origins[step.after]
        origins.append(min((origin, *(origins[i] for i in step.joined))))
    for change in recovery.changes:
        if change.cause != "unknown":
            continue
        end = change.instant.amount
        origin = end if change.step is None else origins[change.step]
        start = starts[max(0, bisect_right(starts, origin) - 1)]
        index = bisect_left(entries, start)
        if index < len(entries) and entries[index] < end:
            marks[entries[index]] += 1
            marks[end] -= 1
    return marks


def time_losses(
    run: TimeRun,
    by: LossKey,
    kept: Mapping[str, object],
    threshold: Fraction,
    within: Sequence[_Offset] | None,
    *,
    reading: _TimeReading | None = None,
    only_down: bool = False,
    merge_work_phases: bool = False,
) -> LossBreakdown:
    if reading is not None and by != "reason":
        raise ValueError("Time readings must be grouped by reason")
    unit = run.time_unit
    first, last = (
        (Fraction(0), run.horizon.amount)
        if within is None
        else _bounds(within, unit, "within")
    )
    if last > run.horizon.amount:
        raise ValueError("within: the window extends beyond the run horizon")
    _, covered = (bound.amount for bound in run.covered)
    stop = min(covered, last)
    unanswered = last - max(first, stop)
    if stop > first and "delivery" not in run._row:
        raise ValueError("Time losses need a run recorded with delivery=True")

    period_filter = None
    if "period" in kept:
        period_filter = _window_key(*_bounds(kept["period"], unit, "where: period"))
    recovery = run.recovery
    periods = routing_periods(run, recovery)
    unknown_bgp = _unknown_bgp(recovery)
    if periods is None and (by == "period" or period_filter is not None):
        raise ValueError("Losses by period need a run recorded with recovery=True")

    traffic = _Traffic(run._owner_model, "time", by, kept)
    rows, totals = _Rows(), WeightedLoss()
    delivery = _delivery_changes(run, traffic, rows, by) if stop > first else {}
    leaves = len(run.leaves)
    rates = _Rates()
    operations = _Operations(run, recovery)
    failures = _Failures(run, operations, covered)
    operation_names = operations.values
    if merge_work_phases:
        # A Maintenance row is one task even if it includes several actions.
        operation_names = {
            name: key
            if key["kind"] == "health"
            else {
                "kind": "work",
                "name": key["name"],
                "target": key["target"],
            }
            for name, key in operation_names.items()
        }
    failed_with = {axis: _identity(kept[axis]) for axis in _CAUSES if axis in kept}
    operated_with = _identity(kept["operation"]) if "operation" in kept else None
    # Without a trace, use the measured final convergence for changes of either kind.
    uncertain_since = min(
        (*failures.entries, *failures.releases, *operations.entries), default=covered
    )
    certain_again = run.stable_from.amount if run.stable_from is not None else covered
    windows = periods or (RoutingPeriod(Fraction(0), Fraction(0), covered, (), None),)
    if (
        period_filter is not None
        and periods
        and any(
            _window_key(start, end) == period_filter for start, _, end, *_ in periods
        )
    ):
        traffic.found.add("period")
    unknown_routes = _unknown_operation_routes(
        recovery, tuple(window[0] for window in windows), operations
    )
    starts = {window[0]: window for window in windows}
    boundaries = {
        first,
        stop,
        certain_again,
        *delivery,
        *failures.changes,
        *failures.mask_changes,
        *operations.changes,
        *starts,
        *unknown_bgp,
        *unknown_routes,
        *operations.entries,
    }
    boundaries.update(settled for _, settled, *_ in windows if settled is not None)
    no_failure = operation = unknown = bgp_unknown = Fraction(0)
    causes_known = True
    prior_loss: bool | None = False
    lost_before: bool | None = False
    pending_bgp = pending_routes = 0
    start, settled, end, *_ = windows[0]
    for instant, next_ in pairwise(sorted(at for at in boundaries if 0 <= at <= stop)):
        pending_bgp += unknown_bgp.get(instant, 0)
        pending_routes += unknown_routes.get(instant, 0)
        new_period = instant in starts
        if new_period:
            start, settled, end, *_ = starts[instant]
            lost_before = prior_loss
        operations.advance(instant, new_period=new_period)
        failures.advance(instant, new_period=new_period)
        for change, sign in delivery.get(instant, ()):
            rates.change(change, sign)
        observed = rates.covered == leaves
        prior_loss = (
            bool(rates.network_loss) if observed or rates.network_loss else None
        )
        if instant < first:
            continue
        duration = next_ - instant
        if not observed:
            unanswered += duration
            continue
        period = _window_key(start, end)
        if period_filter is not None and period != period_filter:
            continue
        rebuilding = settled is None or instant < settled
        unknown_period = periods is None and uncertain_since <= instant < certain_again
        failed, unresolved = failures.participants(
            rebuilding=rebuilding,
            lost_before=lost_before,
            unknown_period=unknown_period,
        )
        operated, unresolved_work = operations.participants(
            rebuilding=rebuilding,
            lost_before=lost_before,
            unknown_period=unknown_period,
        )
        named = tuple(failures.values[key] for key in sorted(failed))
        causes = tuple(cause for cause in named if cause is not None)
        unresolved = (
            unresolved
            or unresolved_work
            or None in named
            or pending_bgp > 0
            or pending_routes > 0
        )
        found = {
            axis
            for axis, value in failed_with.items()
            if any(_identity(cause[axis]) == value for cause in causes)
        }
        traffic.found.update(found)
        if operated_with in operated:
            traffic.found.add("operation")
        losing = rates.lost > threshold * rates.offered
        lost = rates.lost if losing else Fraction(0)
        if unresolved:
            causes_known = False
            unknown += duration * lost
            if pending_bgp > 0:
                bgp_unknown += duration * lost
        elif not causes and not operated:
            no_failure += duration * lost
        if len(found) != len(failed_with) or (
            operated_with is not None and operated_with not in operated
        ):
            continue
        if operated:
            operation += duration * lost
        if reading is not None:
            reading(
                instant,
                next_,
                rates.offered,
                {str(rows.keys[key]): rate for key, rate in rates.losses.whole.items()}
                if losing
                else {},
            )
        totals.add(duration, rates.offered, lost)
        case: TimeWindow = (
            Quantity(max(start, first), unit),
            Quantity(min(end, stop), unit),
        )
        if by in _CAUSES:
            keys = (
                failures.down_elements()
                if only_down
                else tuple(cause[by] for cause in causes)
            )
            rows.add_causes(
                case,
                [(keys, duration)],
                rates.offered,
                lost,
                alone_known=not unresolved and not operated,
            )
        elif by == "operation":
            rows.add_causes(
                case,
                [(tuple(operation_names[key] for key in sorted(operated)), duration)],
                rates.offered,
                lost,
                alone_known=not unresolved and not causes,
            )
        elif by == "period":
            rows.add_causes(case, [((period,), duration)], rates.offered, lost)
        else:
            rows.add_traffic_totals(
                case, duration, rates.offers, rates.losses, include_loss=losing
            )

    for name in kept:
        if (
            reading is None
            and name != "reason"
            and name not in traffic.found
            and unanswered < last - first
        ):
            raise ValueError(f"where: no interval has the {name} {kept[name]!r}")
    rows.finish_window()

    def volume(number: Fraction | int) -> Quantity:
        return Quantity(read_fraction(number), (run.rate_unit, unit))

    def key(name: str) -> object:
        value = rows.keys[name]
        if by == "period":
            start, end = _bounds(value, unit, "period")
            return Quantity(start, unit), Quantity(end, unit)
        return _facts(value)

    return LossBreakdown(
        by,
        "time",
        last - first,
        unanswered,
        volume(totals.offered),
        volume(totals.lost),
        totals.losing,
        volume(no_failure),
        volume(operation),
        volume(unknown),
        tuple(
            LossRow(
                key(name),
                volume(amount),
                volume(rows.lost.alone.get(name, 0)),
                None if by == "reason" else volume(rows.offered.whole[name]),
                rows.weight.whole[name],
                rows.weight.alone.get(name, 0),
                rows.present.whole[name]
                if by != "reason"
                and (by not in (*_CAUSES, "operation") or causes_known)
                else None,
                rows.worst[name][1],
                volume(rows.worst[name][0]),
            )
            for name, amount in sorted(
                rows.lost.whole.items(), key=lambda item: (-item[1], item[0])
            )
        ),
        attribution="whole_network",
        unknown_bgp=volume(bgp_unknown) if bgp_unknown else None,
    )
