"""Time-weighted loss using recorded delivery and convergence boundaries."""

from __future__ import annotations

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
from ._run_course import routing_periods
from ._time_failures import failure_spans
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


class _Failures:
    """Physical causes at an instant and causes that have entered the current period."""

    def __init__(self, run: TimeRun) -> None:
        spans = failure_spans(run._row)
        self.values: dict[str, Mapping[str, object] | None] = {}
        self.changes: dict[Fraction, list[tuple[str, int]]] = defaultdict(list)
        self.active: Counter[str] = Counter()
        self.joined: set[str] = set()
        starts_at_zero = {_identity(cause) for cause, start, _ in spans if start == 0}
        for cause in run._row["case"]["causes"]:
            key = _identity(cause)
            if key not in starts_at_zero:
                self.values[key] = cause
                self.active[key] = 1
        for cause, start, stop in spans:
            key = _identity(cause)
            self.values[key] = cause
            self.changes[start].append((key, 1))
            if stop is not None:
                self.changes[stop].append((key, -1))

    def advance(self, instant: Fraction, *, new_period: bool) -> None:
        if new_period:
            self.joined.clear()
        for key, sign in self.changes.get(instant, ()):
            self.active[key] += sign
            if not self.active[key]:
                del self.active[key]
            self.joined.add(key)

    def down_elements(self) -> tuple[object, ...]:
        """Physical outages, even during a period attributed to other events."""
        return tuple(
            cause["element"]
            for key in self.active
            if (cause := self.values[key]) is not None and cause["effect"] == "down"
        )

    def participants(
        self, *, rebuilding: bool, lost_before: bool | None, unknown_period: bool
    ) -> tuple[tuple[Mapping[str, object], ...], bool]:
        if unknown_period:
            return (), True
        keys = set(self.active)
        unknown = rebuilding and lost_before is None and bool(keys - self.joined)
        if rebuilding:
            keys = keys | self.joined if lost_before else self.joined
        found = tuple(self.values[key] for key in sorted(keys))
        return tuple(
            cause for cause in found if cause is not None
        ), unknown or None in found


def has_operations(run: TimeRun) -> bool:
    return any(event["kind"] in _STARTS for event in run._row["events"])


class _Operations:
    """The active phases and their traced effects after a phase ends."""

    def __init__(self, run: TimeRun, recovery: Recovery | None) -> None:
        self.changes: dict[Fraction, list[tuple[str, int]]] = defaultdict(list)
        self.keys: dict[str, Mapping[str, object]] = {}
        self.active: Counter[str] = Counter()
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
        maintenance = run._owner_model.maintenance
        phases: dict[str, Sequence[Mapping[str, object]]] = {}
        for index, event in enumerate(run._row["events"]):
            kind = event["kind"]
            if kind not in _STARTS and kind not in _ENDS:
                continue
            health = kind.startswith("health_")
            name, section, address = event["element"]["group" if health else "task"]
            subject = _identity((health, name, section, address))
            at = read_fraction(event["instant"])
            previous = running.pop(subject, None)
            if previous is not None:
                self.changes[at].append((previous, -1))
            if health:
                action = "health"
            elif kind in _STARTS:
                if name not in phases:
                    phases[name] = cast(
                        Sequence[Mapping[str, object]],
                        maintenance.value("phases", maintenance.row(name)) or (),
                    )
                program = phases[name]
                action = (
                    "drain"
                    if program and "drain" in program[event.get("phase", 0)]
                    else "work"
                )
            else:
                action = (
                    "undrain"
                    if previous is not None and self.keys[previous]["kind"] == "drain"
                    else "work"
                )
            target = (
                address
                if isinstance(address, Mapping)
                else {section.removesuffix("s"): address}
            )
            key = {"kind": action, "name": name, "target": target}
            identity = _identity(key)
            self.keys[identity] = key
            if kind in _STARTS:
                running[subject] = identity
                self.changes[at].append((identity, 1))
            if traced[index] > at:
                self.changes[at].append((identity, 1))
                self.changes[traced[index]].append((identity, -1))

    def advance(self, instant: Fraction) -> None:
        for key, sign in self.changes.get(instant, ()):
            self.active[key] += sign
            if not self.active[key]:
                del self.active[key]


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


def time_losses(
    run: TimeRun,
    by: LossKey,
    kept: Mapping[str, object],
    threshold: Fraction,
    within: Sequence[_Offset] | None,
    *,
    reading: _TimeReading | None = None,
    only_down: bool = False,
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
    failures = _Failures(run)
    operations = _Operations(run, recovery)
    failed_with = {axis: _identity(kept[axis]) for axis in _CAUSES if axis in kept}
    operated_with = _identity(kept["operation"]) if "operation" in kept else None
    # Without a trace, a physical change may leave the run rebuilding until
    # the recorded final convergence. The losses remain measured there.
    uncertain_since = min(failures.changes, default=covered)
    certain_again = run.convergence.amount if run.convergence is not None else covered
    windows = periods or ((Fraction(0), Fraction(0), covered, ()),)
    if (
        period_filter is not None
        and periods
        and any(
            _window_key(start, end) == period_filter for start, _, end, _ in periods
        )
    ):
        traffic.found.add("period")
    starts = {window[0]: window for window in windows}
    boundaries = {
        first,
        stop,
        certain_again,
        *delivery,
        *failures.changes,
        *operations.changes,
        *starts,
        *unknown_bgp,
    }
    boundaries.update(window[1] for window in windows)
    no_failure = operation = unknown = bgp_unknown = Fraction(0)
    causes_known = True
    prior_loss: bool | None = False
    lost_before: bool | None = False
    undecided = 0
    start, settled, end, _ = windows[0]
    for instant, next_ in pairwise(sorted(at for at in boundaries if 0 <= at <= stop)):
        undecided += unknown_bgp.get(instant, 0)
        new_period = instant in starts
        if new_period:
            start, settled, end, _ = starts[instant]
            lost_before = prior_loss
        failures.advance(instant, new_period=new_period)
        operations.advance(instant)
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
        causes, unresolved = failures.participants(
            rebuilding=instant < settled,
            lost_before=lost_before,
            unknown_period=periods is None
            and uncertain_since <= instant < certain_again,
        )
        unresolved = unresolved or undecided > 0
        found = {
            axis
            for axis, value in failed_with.items()
            if any(_identity(cause[axis]) == value for cause in causes)
        }
        traffic.found.update(found)
        if operated_with in operations.active:
            traffic.found.add("operation")
        losing = rates.lost > threshold * rates.offered
        lost = rates.lost if losing else Fraction(0)
        if unresolved:
            causes_known = False
            unknown += duration * lost
            if undecided > 0:
                bgp_unknown += duration * lost
        elif not causes and not operations.active:
            no_failure += duration * lost
        if len(found) != len(failed_with) or (
            operated_with is not None and operated_with not in operations.active
        ):
            continue
        if operations.active:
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
                alone_known=not unresolved and not operations.active,
            )
        elif by == "operation":
            rows.add_causes(
                case,
                [(tuple(operations.keys[key] for key in operations.active), duration)],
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
