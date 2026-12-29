"""Divide the loss of a study among the failures and the traffic that take part."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import (
    Callable,
    Collection,
    Hashable,
    Iterable,
    Mapping,
    Sequence,
)
from dataclasses import dataclass, field
from fractions import Fraction
from json import dumps
from typing import TYPE_CHECKING, Any, Literal

from ._demand_columns import demand_reader, leaf_reader

if TYPE_CHECKING:
    from netlab_model import Model

    from ._demand_columns import DemandName
    from .metrics.model import StaticStudy
    from .results import Case, Quantity, TimeRun

TimeWindow = tuple["Quantity", "Quantity"]
_Amount = Fraction | int

LossKey = Literal[
    "element",
    "failure",
    "operation",
    "demand",
    "priority",
    "reason",
    "source",
    "destination",
    "node",
    "as",
    "pair",
    "period",
]
_CAUSES = ("element", "failure")
_ENDS = ("source", "destination", "node", "as")
_REASONS = ("capacity", "path")
_TIME_REASONS = ("capacity", "down", "drop", "hard_drain", "loop", "no_route")
_KEYS = (*_CAUSES, "demand", "priority", "reason", *_ENDS)


@dataclass(slots=True)
class WeightedLoss:
    """The offer and the loss of cases, each counted by its weight."""

    offered: Fraction | int = 0
    lost: Fraction | int = 0
    losing: Fraction | int = 0

    def add(
        self, weight: Fraction | int, offered: Fraction | int, lost: Fraction | int
    ) -> None:
        self.offered += weight * offered
        self.lost += weight * lost
        if lost:
            self.losing += weight


@dataclass(slots=True)
class Participation:
    """Amounts counted in full for every participant, and apart for a lone one.

    The rows of participants overlap, so their sum can exceed what was added.
    """

    whole: dict[Any, Fraction] = field(default_factory=lambda: defaultdict(Fraction))
    alone: dict[Any, Fraction] = field(default_factory=lambda: defaultdict(Fraction))

    def add(
        self,
        participants: Collection[Hashable],
        amount: _Amount,
        *,
        alone_known: bool = True,
    ) -> None:
        distinct = set(participants)
        for key in distinct:
            self.whole[key] += amount
            if alone_known and len(distinct) == 1:
                self.alone[key] += amount


@dataclass(frozen=True, slots=True)
class LossRow:
    """What one participant has to do with the loss.

    ``lost`` is all the loss in which it takes part, and ``alone`` the part in
    which no other takes part. ``offered`` is the traffic of which ``lost`` is a
    share: what a demand or a node offers, or what the network is offered while an
    element is involved. These are mean rates over a static study and volumes
    over a time run.

    ``loss_weight`` counts the cases in which it takes part in a loss,
    ``alone_weight`` those in which it is alone in some loss, and ``present_weight``
    all cases in which it takes part. They read as ``Case.weight`` does.
    ``present_weight`` is None for a failure if the cause of some case is not
    recorded, and ``offered`` and ``present_weight`` are None for a reason, which
    exists only with a loss.

    For a time run the weights are durations in its time unit. ``worst`` is the
    first case or convergence period with the greatest loss of the row,
    ``worst_lost``. The period is clipped to the requested window.
    """

    key: Any
    lost: Quantity
    alone: Quantity
    offered: Quantity | None
    loss_weight: Fraction | int
    alone_weight: Fraction | int
    present_weight: Fraction | int | None
    worst: Case | TimeWindow
    worst_lost: Quantity

    def __repr__(self) -> str:
        return (
            f"LossRow(key={self.key!r}, lost={self.lost!r}, alone={self.alone!r}, "
            f"offered={self.offered!r}, loss_weight={_weight_repr(self.loss_weight)}, "
            f"alone_weight={_weight_repr(self.alone_weight)}, "
            f"present_weight={_weight_repr(self.present_weight)}, "
            f"worst={self.worst!r}, worst_lost={self.worst_lost!r})"
        )


@dataclass(frozen=True, slots=True)
class LossBreakdown:
    """The loss of one study by participants, the greatest first.

    Rows overlap: a loss with two failed elements is in the rows of both. ``lost``
    has it once. ``no_failure`` is loss with nothing failed in a static case,
    or at a time when no failure or operation participates. ``operation`` is
    all loss with at least one operation, including loss shared with failures.
    ``unknown`` is loss whose cause is not recorded.
    ``loss_weight`` counts the cases with a loss.

    ``basis`` says whether weights are chances of ``cases``, counts of ``draws``
    or durations in the run's unit of ``time``. ``unanswered`` covers cases
    without an answer or intervals without delivery evidence. The time
    attribution named by ``attribution`` reads the whole network before applying
    traffic filters. ``unknown_bgp`` counts the part of ``unknown`` that
    overlaps a BGP decision wait without a recorded cause.
    """

    by: LossKey
    basis: Literal["cases", "draws", "time"]
    total_weight: Fraction | int
    unanswered: Fraction | int
    offered: Quantity
    lost: Quantity
    loss_weight: Fraction | int
    no_failure: Quantity
    operation: Quantity
    unknown: Quantity
    rows: tuple[LossRow, ...]
    attribution: Literal["whole_network"] | None = None
    unknown_bgp: Quantity | None = None

    def __repr__(self) -> str:
        return (
            f"LossBreakdown(by={self.by!r}, basis={self.basis!r}, "
            f"total_weight={_weight_repr(self.total_weight)}, "
            f"unanswered={_weight_repr(self.unanswered)}, offered={self.offered!r}, "
            f"lost={self.lost!r}, loss_weight={_weight_repr(self.loss_weight)}, "
            f"no_failure={self.no_failure!r}, operation={self.operation!r}, unknown={self.unknown!r}, "
            f"rows={self.rows!r}, attribution={self.attribution!r})"
        )


def _weight_repr(weight: Fraction | int | None) -> str:
    from netlab_model import display_number

    if weight is None:
        return repr(weight)
    try:
        return repr(weight)
    except ValueError:
        return display_number(weight)


def _identity(value: object) -> str:
    # In Python 1 equals True. In a name 1 and "1" differ as well.
    if isinstance(value, Mapping):
        value = dict(value)
    return dumps(value, sort_keys=True, default=dict)


@dataclass(slots=True)
class _Part:
    """The traffic of one demand, or of one leaf if its ends are needed, in units."""

    demand: str
    sources: tuple[str, ...]
    destinations: tuple[str, ...]
    offered: _Amount
    lost: _Amount
    by_reason: Mapping[str, _Amount]


@dataclass(eq=False, slots=True)
class _Parts:
    """The parts kept of the traffic of a case, or of all cases that share it."""

    rows: list[_Part]
    offered: _Amount
    lost: _Amount
    # The first case that has them, and the weight of the cases after it.
    case: Case | None = None
    again: Fraction = Fraction(0)


class _Traffic:
    """Read the parts of the traffic of a case that a filter keeps."""

    def __init__(
        self, model: Model, kind: str, by: str, where: Mapping[str, object]
    ) -> None:
        axes = {by, *where}
        self.model = model
        self.by_leaf = "pair" in axes or not axes.isdisjoint(_ENDS)
        self.by_reason = "reason" in axes
        self.where = {
            axis: _identity(value)
            for axis, value in where.items()
            if axis not in (*_CAUSES, "reason", "period", "operation")
        }
        self.reason = None
        if "reason" in where:
            reasons = _TIME_REASONS if kind == "time" else _REASONS
            if where["reason"] not in reasons:
                raise ValueError(f"where: reason must be one of {', '.join(reasons)}")
            self.reason = str(where["reason"])
        self.found: set[str] = set()
        self._facts: dict[tuple[str, str], object] = {}
        if self.by_reason and kind not in {"placement", "time"}:
            raise ValueError("reason: a replay does not say why traffic is lost")
        if self.by_reason and self.by_leaf and kind != "time":
            raise ValueError("reason: it is known by demand, not by the ends")

    def _fact(self, section: str, address: str, name: str) -> object:
        if (section, address) not in self._facts:
            table = self.model.tables()[section]
            (row,) = table.rows([address])
            self._facts[section, address] = table.value(name, int(row))
        return self._facts[section, address]

    def names(self, axis: str, part: _Part) -> tuple[object, ...]:
        match axis:
            case "demand":
                return (part.demand,)
            case "priority":
                return (self._fact("demands", part.demand, "priority"),)
            case "source":
                return part.sources
            case "destination":
                return part.destinations
            case "pair":
                return ((part.sources[0], part.destinations[0]),)
        ends = (*part.sources, *part.destinations)
        if axis == "as":
            return tuple(self._fact("nodes", end, "asn") for end in ends)
        return ends

    def keeps(self, part: _Part) -> bool:
        having = {
            axis
            for axis, value in self.where.items()
            if value in map(_identity, self.names(axis, part))
        }
        self.found |= having
        return len(having) == len(self.where)

    def _kept(self, parts: Iterable[_Part]) -> _Parts:
        rows = [part for part in parts if self.keeps(part)]
        return _Parts(
            rows, sum(part.offered for part in rows), sum(part.lost for part in rows)
        )

    def _by_demand(self, quantum: Fraction) -> Callable[[Case], _Parts]:
        reasons: Sequence[str] = _REASONS if self.by_reason else ()
        lost_by: tuple[DemandName, ...] = (
            ("lost_capacity", "lost_path") if self.by_reason else ()
        )

        def read(
            unit: Fraction, names: Sequence[str], *columns: Sequence[_Amount]
        ) -> _Parts:
            if unit != quantum:
                scale = unit / quantum
                columns = tuple([int(a * scale) for a in column] for column in columns)
            parts = []
            for name, offered, delivered, *amounts in zip(names, *columns, strict=True):
                lost = offered - delivered
                by_reason: dict[str, _Amount] = dict(zip(reasons, amounts, strict=True))
                if self.reason is not None:
                    lost = by_reason[self.reason]
                    by_reason = {self.reason: lost}
                parts.append(_Part(name, (), (), offered, lost, by_reason))
            return self._kept(parts)

        return demand_reader(read, "offered", "delivered", *lost_by)

    def _by_leaf(self, quantum: Fraction) -> Callable[[Case], _Parts]:
        def read(
            leaves: Sequence[Mapping[str, Any]],
            offered: Sequence[int],
            delivered: Sequence[int],
        ) -> _Parts:
            return self._kept(
                _Part(
                    leaf["demand"],
                    tuple(leaf["sources"]),
                    tuple(leaf["destinations"]),
                    offer,
                    offer - delivery,
                    {},
                )
                for leaf, offer, delivery in zip(
                    leaves, offered, delivered, strict=True
                )
            )

        recorded: dict[int, Callable[[dict[str, Any]], _Parts]] = {}

        def parts(case: Case) -> _Parts:
            study = case._study
            if case._live is None and "registry" in study:
                if id(study) not in recorded:
                    recorded[id(study)] = leaf_reader(study, read)
                return recorded[id(study)](case._case)
            return self._kept(
                _Part(
                    leaf.demand,
                    leaf.sources,
                    leaf.destinations,
                    int(leaf.offered.amount / quantum),
                    int((leaf.offered.amount - leaf.delivered.amount) / quantum),
                    {},
                )
                for leaf in case.leaves
            )

        return parts

    def reader(self, quantum: Fraction) -> Callable[[Case], _Parts]:
        """Read the parts of static cases, in units of ``quantum``."""
        return self._by_leaf(quantum) if self.by_leaf else self._by_demand(quantum)


class _Rows:
    """Add up what each participant has to do with the losses of the cases."""

    def __init__(self) -> None:
        self.keys: dict[str, object] = {}
        self.offered, self.lost = Participation(), Participation()
        self.present, self.weight = Participation(), Participation()
        self.worst: dict[str, tuple[_Amount, Case | TimeWindow]] = {}
        self._window: TimeWindow | None = None
        self._window_loss: dict[str, Fraction] = defaultdict(Fraction)

    def names(self, values: Sequence[object]) -> tuple[str, ...]:
        names = tuple(map(_identity, values))
        self.keys.update(zip(names, values, strict=True))
        return names

    def _compare(self, name: str, lost: _Amount, case: Case | TimeWindow) -> None:
        if name not in self.worst or lost > self.worst[name][0]:
            self.worst[name] = lost, case

    def _record(
        self, name: str, lost: _Amount, case: Case | TimeWindow, weight: Fraction
    ) -> None:
        if isinstance(case, tuple):
            if case != self._window:
                self.finish_window()
                self._window = case
            self._window_loss[name] += weight * lost
        else:
            self._compare(name, lost, case)

    def finish_window(self) -> None:
        if self._window is not None:
            for name, lost in self._window_loss.items():
                self._compare(name, lost, self._window)
            self._window_loss.clear()

    def add_causes(
        self,
        case: Case | TimeWindow,
        combinations: Sequence[tuple[Sequence[object], Fraction]],
        offered: _Amount,
        lost: _Amount,
        *,
        alone_known: bool = True,
    ) -> None:
        for values, weight in combinations:
            names = self.names(values)
            self.present.add(names, weight)
            self.offered.add(names, weight * offered)
            if lost:
                self.weight.add(names, weight, alone_known=alone_known)
                self.lost.add(names, weight * lost, alone_known=alone_known)
                for name in set(names):
                    self._record(name, lost, case, weight)

    def add_traffic(
        self,
        case: Case,
        weight: Fraction,
        parts: Sequence[tuple[Sequence[object], _Amount, _Amount]],
    ) -> None:
        own, offers = Participation(), Participation()
        for values, offered, lost in parts:
            names = self.names(values)
            offers.add(names, offered)
            own.add(names, lost)
        self.add_traffic_totals(case, weight, offers.whole, own, include_loss=True)

    def add_traffic_totals(
        self,
        case: Case | TimeWindow,
        weight: Fraction,
        offers: Mapping[str, Fraction],
        own: Participation,
        *,
        include_loss: bool,
    ) -> None:
        for name, offered in offers.items():
            self.offered.whole[name] += weight * offered
            if offered:
                self.present.whole[name] += weight
        if not include_loss:
            return
        for name, lost in own.whole.items():
            if not lost:
                continue
            self.lost.whole[name] += weight * lost
            self.weight.whole[name] += weight
            self._record(name, lost, case, weight)
            if alone := own.alone.get(name):
                self.lost.alone[name] += weight * alone
                self.weight.alone[name] += weight


def losses(
    source: StaticStudy | TimeRun,
    *,
    by: LossKey,
    where: Mapping[str, object] | None = None,
    beyond: float | Fraction = 0,
    within: Sequence[Quantity | str | int | float | Fraction] | None = None,
) -> LossBreakdown:
    """Divide the loss of a static study or time run among those that take part.

    ``by`` names the participants: the failed ``element`` or the ``failure`` rule
    that took it down; the ``demand``, its ``priority``, or the ``reason`` of the
    loss, ``capacity`` or ``path``; the ``source`` or ``destination`` node of the
    traffic, either of them as ``node``, or the AS number of either, ``as``.

    ``where`` keeps the traffic and the failures with the given value of each of
    these names. ``beyond`` keeps the losses of cases that lose more than this
    share of the traffic kept. Each participant has the whole loss, so the rows
    overlap. To take part in a loss is not to have caused it.

    A time run also accepts ``by="pair"`` for directed ``(source, destination)``
    pairs, ``by="operation"`` (kind, name and target of work, drain, undrain or
    a health-policy action, with the campaign when recorded), ``by="period"``
    and a half-open ``within`` window in its time unit. Time loss reasons are
    ``capacity``, ``down``, ``drop``, ``hard_drain``, ``loop`` and ``no_route``.
    The rule for failures and operations reads loss across the network just
    before each convergence period, before applying ``where``.
    If that instant was loss-free, only participants whose event or batch
    changed the network in that period count until routes settle. After
    settling, all participants in force count. An earlier loss-free drain
    that diverted traffic onto the path of a later failure can therefore
    count toward settled loss while being absent from the convergence
    breakdown. Unresolved attribution
    counts toward ``unknown``. A run without recovery cannot group by period.
    """
    from netlab_model import model_number

    from .results import TimeRun

    timed = isinstance(source, TimeRun)
    keys = (*_KEYS, "pair", "period", "operation") if timed else _KEYS
    kept = dict(where or {})
    for name in (by, *kept):
        if name not in keys:
            raise ValueError(f"{name!r} is not one of {', '.join(keys)}")
    if type(beyond) not in (int, float, Fraction) or not 0 <= beyond < 1:
        raise ValueError("beyond: expected a share of at least 0 and below 1")
    threshold = Fraction(model_number(beyond))
    if timed:
        from ._time_losses import time_losses

        return time_losses(source, by, kept, threshold, within)
    if within is not None:
        raise ValueError("within is only available for time runs")
    return _static_losses(source, by, kept, threshold)


def _static_losses(
    study: StaticStudy, by: LossKey, kept: Mapping[str, object], threshold: Fraction
) -> LossBreakdown:
    from .results import Quantity, _cause_weights, _facts

    first = study.judged_cases[0]
    if first.kind not in ("placement", "replay"):
        raise ValueError(f"A {first.kind} question has no loss")

    unit = first._rate(1).amount
    traffic = _Traffic(first.model, first.kind, by, kept)
    parts_of = traffic.reader(unit)
    repeated: list[_Parts] = []
    failed_with = {axis: _identity(kept[axis]) for axis in _CAUSES if axis in kept}
    found = traffic.found
    rows, total = _Rows(), WeightedLoss()
    total_weight = unanswered = no_failure = unknown = Fraction(0)
    causes_known = True

    def involves(causes: Sequence[Mapping[str, object]]) -> bool:
        having = {
            axis
            for axis, value in failed_with.items()
            if value in (_identity(cause[axis]) for cause in causes)
        }
        found.update(having)
        return len(having) == len(failed_with)

    def add_traffic(case: Case, weight: Fraction, parts: _Parts) -> None:
        losing = parts.lost > threshold * parts.offered
        rows.add_traffic(
            case,
            weight,
            [
                ((reason,), 0, amount if losing else 0)
                for part in parts.rows
                for reason, amount in part.by_reason.items()
            ]
            if by == "reason"
            else [
                (traffic.names(by, part), part.offered, part.lost if losing else 0)
                for part in parts.rows
            ],
        )

    for case in study.judged_cases:
        weight = Fraction(case.weight)
        total_weight += weight
        if not weight:
            continue
        if case.failure is not None:
            unanswered += weight
            continue
        parts = parts_of(case)
        offered, lost = parts.offered, parts.lost
        if lost <= threshold * offered:
            lost = 0
        combinations = [([], weight)]
        if case.causes_known:
            causes = case._case["causes"]
            combinations = [
                ([causes[i] for i in indices], chance)
                for indices, chance in _cause_weights(case._case)
            ]
            no_failure += lost * sum(
                (chance for failed, chance in combinations if not failed), Fraction(0)
            )
        else:
            causes_known = False
            unknown += lost * weight
        combinations = [row for row in combinations if involves(row[0])]
        weight = sum((chance for _, chance in combinations), Fraction(0))
        if not weight:
            continue
        total.add(weight, offered, lost)
        if by in _CAUSES:
            named = [
                ([cause[by] for cause in failed], chance)
                for failed, chance in combinations
            ]
            rows.add_causes(case, named, offered, lost)
        elif parts.case is None:
            parts.case = case
            add_traffic(case, weight, parts)
        else:
            if not parts.again:
                repeated.append(parts)
            parts.again += weight
    for parts in repeated:
        assert parts.case is not None
        add_traffic(parts.case, parts.again, parts)

    absent = [name for name in kept if name not in found and name != "reason"]
    if absent and unanswered < total_weight:
        name = absent[0]
        raise ValueError(f"where: no case has the {name} {kept[name]!r}")

    drawn = first.weight_kind == "occurrences"

    def count(weight: Fraction | int) -> Fraction | int:
        return int(weight) if drawn else Fraction(weight)

    def rate(units: Fraction | int) -> Quantity:
        return Quantity(units * unit, first.rate_unit)

    def mean(units: Fraction | int) -> Quantity:
        return rate(Fraction(units) / total_weight)

    counted = by != "reason" and (causes_known or by not in _CAUSES)
    return LossBreakdown(
        by,
        "draws" if drawn else "cases",
        count(total_weight),
        count(unanswered),
        mean(total.offered),
        mean(total.lost),
        count(total.losing),
        mean(no_failure),
        mean(0),
        mean(unknown),
        tuple(
            LossRow(
                _facts(rows.keys[name]),
                mean(amount),
                mean(rows.lost.alone.get(name, 0)),
                None if by == "reason" else mean(rows.offered.whole[name]),
                count(rows.weight.whole[name]),
                count(rows.weight.alone.get(name, 0)),
                count(rows.present.whole[name]) if counted else None,
                rows.worst[name][1],
                rate(rows.worst[name][0]),
            )
            for name, amount in sorted(
                rows.lost.whole.items(), key=lambda item: (-item[1], item[0])
            )
        ),
    )
