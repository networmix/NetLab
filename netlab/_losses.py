"""Divide the loss of a study among the failures and the traffic that take part."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from json import dumps
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from .metrics.model import StaticStudy
    from .results import Case, Quantity

LossKey = Literal[
    "element",
    "failure",
    "demand",
    "priority",
    "reason",
    "source",
    "destination",
    "node",
    "as",
]
_CAUSES = ("element", "failure")
_ENDS = ("source", "destination", "node", "as")
_REASONS = ("capacity", "path")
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

    def add(self, participants: Collection[Hashable], amount: Fraction | int) -> None:
        distinct = set(participants)
        for key in distinct:
            self.whole[key] += amount
            if len(distinct) == 1:
                self.alone[key] += amount


@dataclass(frozen=True, slots=True)
class LossRow:
    """What one participant has to do with the loss.

    ``lost`` is all the loss in which it takes part, and ``alone`` the part in
    which no other takes part. ``offered`` is the traffic of which ``lost`` is a
    share: what a demand or a node offers, or what the network is offered while an
    element is down. All three are mean rates over the study.

    ``loss_weight`` counts the cases in which it takes part in a loss,
    ``alone_weight`` those in which it is alone in some loss, and ``present_weight``
    all cases in which it takes part. They read as ``Case.weight`` does.
    ``present_weight`` is None for a failure if the cause of some case is not
    recorded, and ``offered`` and ``present_weight`` are None for a reason, which
    exists only with a loss.

    ``worst`` is the first case with the greatest loss of the row, ``worst_lost``.
    """

    key: Any
    lost: Quantity
    alone: Quantity
    offered: Quantity | None
    loss_weight: Fraction | int
    alone_weight: Fraction | int
    present_weight: Fraction | int | None
    worst: Case
    worst_lost: Quantity


@dataclass(frozen=True, slots=True)
class LossBreakdown:
    """The loss of one study by participants, the greatest first.

    Rows overlap: a loss with two failed elements is in the rows of both. ``lost``
    has it once. ``no_failure`` is the loss of cases in which nothing failed, and
    ``unknown`` that of cases whose cause is not recorded. Neither has a row by
    element or failure, and a filter by one of these leaves both out of ``lost``.
    ``loss_weight`` counts the cases with a loss.

    ``basis`` says whether the weights are chances of ``cases`` or counts of
    ``draws``, which add up to ``total_weight``. ``unanswered`` is the weight of the
    cases without an answer. If it is not zero, every loss here is a lower bound.
    """

    by: LossKey
    basis: Literal["cases", "draws"]
    total_weight: Fraction | int
    unanswered: Fraction | int
    offered: Quantity
    lost: Quantity
    loss_weight: Fraction | int
    no_failure: Quantity
    unknown: Quantity
    rows: tuple[LossRow, ...]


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
    offered: int
    lost: int
    by_reason: Mapping[str, int]


class _Traffic:
    """Read the parts of the traffic of a case that a filter keeps."""

    def __init__(self, case: Case, by: str, where: Mapping[str, object]) -> None:
        axes = {by, *where}
        self.model = case.model
        self.by_leaf = not axes.isdisjoint(_ENDS)
        self.by_reason = "reason" in axes
        self.where = {
            axis: _identity(value)
            for axis, value in where.items()
            if axis not in (*_CAUSES, "reason")
        }
        self.reason = None
        if "reason" in where:
            if where["reason"] not in _REASONS:
                raise ValueError(f"where: reason must be one of {', '.join(_REASONS)}")
            self.reason = str(where["reason"])
        self.found: set[str] = set()
        self._facts: dict[tuple[str, str], object] = {}
        if self.by_reason and case.kind != "placement":
            raise ValueError("reason: a replay does not say why traffic is lost")
        if self.by_reason and self.by_leaf:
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
        ends = (*part.sources, *part.destinations)
        if axis == "as":
            return tuple(self._fact("nodes", end, "asn") for end in ends)
        return ends

    def _keeps(self, part: _Part) -> bool:
        having = {
            axis
            for axis, value in self.where.items()
            if value in map(_identity, self.names(axis, part))
        }
        self.found |= having
        return len(having) == len(self.where)

    def parts(self, case: Case) -> list[_Part]:
        kept = []
        for demand, sources, targets, units in case._traffic_units(self.by_leaf):
            by_reason = (
                {reason: units[f"lost_{reason}"] for reason in _REASONS}
                if self.by_reason
                else {}
            )
            lost = units["offered"] - units["delivered"]
            if self.reason is not None:
                lost = by_reason[self.reason]
                by_reason = {self.reason: lost}
            part = _Part(demand, sources, targets, units["offered"], lost, by_reason)
            if self._keeps(part):
                kept.append(part)
        return kept


class _Rows:
    """Add up what each participant has to do with the losses of the cases."""

    def __init__(self) -> None:
        self.keys: dict[str, object] = {}
        self.offered, self.lost = Participation(), Participation()
        self.present, self.weight = Participation(), Participation()
        self.worst: dict[str, tuple[int, Case]] = {}

    def _name(self, values: Sequence[object]) -> tuple[str, ...]:
        names = tuple(map(_identity, values))
        self.keys.update(zip(names, values, strict=True))
        return names

    def _compare(self, name: str, lost: int, case: Case) -> None:
        if name not in self.worst or lost > self.worst[name][0]:
            self.worst[name] = lost, case

    def add_causes(
        self,
        case: Case,
        combinations: Sequence[tuple[Sequence[object], Fraction]],
        offered: int,
        lost: int,
    ) -> None:
        for values, weight in combinations:
            names = self._name(values)
            self.present.add(names, weight)
            self.offered.add(names, weight * offered)
            if lost:
                self.weight.add(names, weight)
                self.lost.add(names, weight * lost)
                for name in names:
                    self._compare(name, lost, case)

    def add_traffic(
        self,
        case: Case,
        weight: Fraction,
        parts: Sequence[tuple[Sequence[object], int, int]],
    ) -> None:
        own, offers = Participation(), Participation()
        for values, offered, lost in parts:
            names = self._name(values)
            offers.add(names, offered)
            own.add(names, lost)
        for name, offered in offers.whole.items():
            self.offered.whole[name] += weight * offered
            if offered:
                self.present.whole[name] += weight
        for name, lost in own.whole.items():
            if not lost:
                continue
            self.lost.whole[name] += weight * lost
            self.weight.whole[name] += weight
            self._compare(name, int(lost), case)
            if alone := own.alone.get(name):
                self.lost.alone[name] += weight * alone
                self.weight.alone[name] += weight


def losses(
    study: StaticStudy,
    *,
    by: LossKey,
    where: Mapping[str, object] | None = None,
    beyond: float | Fraction = 0,
) -> LossBreakdown:
    """Divide the loss of a placement or replay study among those that take part.

    ``by`` names the participants: the failed ``element`` or the ``failure`` rule
    that took it down; the ``demand``, its ``priority``, or the ``reason`` of the
    loss, ``capacity`` or ``path``; the ``source`` or ``destination`` node of the
    traffic, either of them as ``node``, or the AS number of either, ``as``.

    ``where`` keeps the traffic and the failures with the given value of each of
    these names. ``beyond`` keeps the losses of cases that lose more than this
    share of the traffic kept. Each participant has the whole loss, so the rows
    overlap. To take part in a loss is not to have caused it.
    """
    from .results import Quantity, _cause_weights, _facts

    kept = dict(where or {})
    for name in (by, *kept):
        if name not in _KEYS:
            raise ValueError(f"{name!r} is not one of {', '.join(_KEYS)}")
    if type(beyond) not in (int, float, Fraction) or not 0 <= beyond < 1:
        raise ValueError("beyond: expected a share of at least 0 and below 1")
    threshold = Fraction(str(beyond))
    first = study.judged_cases[0]
    if first.kind not in ("placement", "replay"):
        raise ValueError(f"A {first.kind} question has no loss")

    traffic = _Traffic(first, by, kept)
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

    for case in study.judged_cases:
        weight = Fraction(case.weight)
        total_weight += weight
        if not weight:
            continue
        if case.failure is not None:
            unanswered += weight
            continue
        parts = traffic.parts(case)
        offered = sum(part.offered for part in parts)
        lost = sum(part.lost for part in parts)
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
        elif by == "reason":
            named = [
                ((reason,), 0, amount if lost else 0)
                for part in parts
                for reason, amount in part.by_reason.items()
            ]
            rows.add_traffic(case, weight, named)
        else:
            named = [
                (traffic.names(by, part), part.offered, part.lost if lost else 0)
                for part in parts
            ]
            rows.add_traffic(case, weight, named)

    absent = [name for name in kept if name not in found and name != "reason"]
    if absent and unanswered < total_weight:
        name = absent[0]
        raise ValueError(f"where: no case has the {name} {kept[name]!r}")

    drawn = first.weight_kind == "occurrences"
    unit = first._rate(1).amount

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
