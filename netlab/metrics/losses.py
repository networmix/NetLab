"""How often the cases or draws of a placement lose traffic, and how much."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from math import lcm
from typing import TYPE_CHECKING, Literal, cast

from .._demand_columns import demand_reader
from .._limits import delay_percentile, limit_unit
from .._losses import WeightedLoss
from .bandwidth import Availability, _availability
from .model import (
    _outcome,
    _placement_availability,
    _study_index,
    _UnavailableReading,
)

if TYPE_CHECKING:
    from netlab_model import Model, QuestionLimit

    from ..results import Case, Outcome, Run
    from .model import StaticStudy

DRAW_LOSSES_VERSION = "2"


def check_significance(value: object) -> float:
    if type(value) not in (int, float) or not 0 < value < 1:  # type: ignore[operator]
        raise ValueError("significance must be between zero and one")
    return value  # type: ignore[return-value]


@dataclass(frozen=True, slots=True)
class DrawShare:
    """The draws that show an event, out of all independent draws of a study.

    ``interval`` is the exact binomial (Clopper-Pearson) interval of the event's
    probability at confidence 1 - significance, or None without a significance.
    """

    count: int
    draws: int
    interval: tuple[float, float] | None = None

    @property
    def share(self) -> Fraction:
        return Fraction(self.count, self.draws)


@dataclass(frozen=True, slots=True)
class CaseShare:
    """The exact chance of the listed cases that show an event. Nothing was sampled."""

    share: Fraction


EventShare = DrawShare | CaseShare
"""How often an event happens: counted in draws, or by the chances of the cases."""


def draw_share(count: int, draws: int, significance: float | None = None) -> DrawShare:
    if significance is None:
        return DrawShare(count, draws)
    from scipy.special import betaincinv

    tail = significance / 2
    low = betaincinv(count, draws - count + 1, tail) if count else 0.0
    high = betaincinv(count + 1, draws - count, 1 - tail) if count < draws else 1.0
    return DrawShare(count, draws, (float(low), float(high)))


@dataclass(frozen=True, slots=True)
class ClassLosses:
    """The losses of the demands of one ``priority``, or of all demands: None.

    ``lost_volume_ratio`` is the volume lost over all draws divided by the volume
    offered, after exclusions. ``satisfied_demand`` gives for each case with draws
    the delivered share of its offer, or None where the class offers nothing.
    ``bandwidth`` is the availability against the healthy case, as in
    ``placement_bandwidth``, or None if that case delivers nothing of the class.
    """

    priority: int | None
    demands: tuple[str, ...]
    loss_probability: EventShare
    lost_volume_ratio: Fraction | None
    satisfied_demand: Mapping[int, Fraction | None]
    area: Fraction | None
    bandwidth: Availability | None
    _satisfied: Availability | None = field(repr=False)

    def satisfied_at(self, probability: float | Fraction) -> Fraction | None:
        """The share of its offer that at least this share of the draws delivers.

        Draws in which the class offers nothing do not count.
        """
        if self._satisfied is None:
            return None
        return Fraction(self._satisfied._bw_at(probability))

    @property
    def worst_lost_ratio(self) -> Fraction | None:
        """The greatest share of its offer that the class loses in one case or draw."""
        known = [share for share in self.satisfied_demand.values() if share is not None]
        return 1 - min(known) if known else None


@dataclass(frozen=True, slots=True)
class LimitLosses:
    """How often the cases or draws break one limit, and the demands that it covers.

    ``unit`` is the unit of the question limit. ``demands`` is None for a limit of
    the utilization, which belongs to links.
    """

    limit: QuestionLimit
    unit: str | None
    demands: tuple[str, ...] | None
    violation_rate: EventShare


@dataclass(frozen=True, slots=True)
class PlacementLosses:
    """The cases or draws of one failure study.

    ``basis`` says which. If the study lists its cases with exact chances, ``draws`` is
    None and each share is a ``CaseShare``. Otherwise it is a ``DrawShare``. The healthy reference counts only by a weight of its own.

    ``classes`` starts with all demands. If they have several priorities, each
    of them follows in order. ``violation_rate`` counts the draws that break any
    limit, and is None for a question without limits. ``delay_percentile`` is the
    percent of the offered traffic that has to arrive within a limit of the delay.
    """

    basis: Literal["cases", "draws"]
    draws: int | None
    significance: float | None
    classes: tuple[ClassLosses, ...]
    limits: tuple[LimitLosses, ...]
    violation_rate: EventShare | None
    delay_percentile: Fraction


def demand_classes(model: Model, names: Sequence[str]) -> dict[int, tuple[str, ...]]:
    """Group demands by their effective priority, in order. One group is no split."""
    table = model.demands
    groups: dict[int, list[str]] = defaultdict(list)
    for name, row in zip(names, table.rows(names), strict=True):
        fact = table.value("priority", int(row))
        if fact is None:
            return {}
        groups[cast(int, fact)].append(name)
    if len(groups) < 2:
        return {}
    return {priority: tuple(groups[priority]) for priority in sorted(groups)}


def _class_losses(
    study: Sequence[Case],
    amounts: Sequence[tuple[Case, Fraction, Fraction]],
    priority: int | None,
    names: tuple[str, ...],
    rate: Callable[[Fraction | int], EventShare],
) -> ClassLosses:
    total = WeightedLoss()
    # The curve ranks whole counts, so chances need a common denominator.
    multiplier = lcm(*(Fraction(case.weight).denominator for case, *_ in amounts))
    satisfied: dict[int, Fraction | None] = {}
    weights: list[tuple[Fraction, int]] = []
    for case, offer, delivery in amounts:
        weight = case.weight
        total.add(weight, offer, offer - delivery)
        share = delivery / offer if offer else None
        satisfied[case.index] = share
        if share is not None:
            weights.append((share, int(weight * multiplier)))
    try:
        curve, _, area, _ = _placement_availability(study, curve=True, demands=names)
    except _UnavailableReading:
        curve = area = None
    return ClassLosses(
        priority,
        names,
        rate(total.losing),
        Fraction(total.lost) / total.offered if total.offered else None,
        satisfied,
        area,
        curve,
        _availability(weights) if weights else None,
    )


def study_losses(
    outcome: Outcome, study: StaticStudy, significance: float | None = None
) -> PlacementLosses | None:
    """Read the cases or draws of one study, or None if none of them has a weight.

    A case or draw without an answer leaves every share unknown and is refused.
    """
    drawn = [case for case in study.judged_cases if case.weight > 0]
    asked = study.name is not None or study.iterations
    if outcome.type != "placement" or not asked or not drawn:
        return None
    if significance is not None:
        check_significance(significance)
    for case in drawn:
        if case.failure is not None:
            raise _UnavailableReading(
                f"Case {case.index} failed: {case.failure.message}"
            )
    draws = study.iterations

    def rate(weight: Fraction | int) -> EventShare:
        if draws:
            return draw_share(int(weight), draws, significance)
        return CaseShare(Fraction(weight))

    first = drawn[0]
    names = tuple(first.offered)
    classes = [(None, names), *demand_classes(first.model, names).items()]

    def volumes(
        unit: Fraction, names: Sequence[str], *columns: Sequence[int | Fraction]
    ) -> list[tuple[Fraction, Fraction]]:
        """What each class offers in a case, and what arrives."""
        offers, deliveries = (dict(zip(names, one, strict=True)) for one in columns)
        return [
            (
                unit * sum(offers[name] for name in members),
                unit * sum(deliveries[name] for name in members),
            )
            for _, members in classes
        ]

    read = demand_reader(volumes, "offered", "delivered")
    amounts = [(case, read(case)) for case in drawn]

    weights = {case.index: case.weight for case in drawn}
    broken: dict[tuple[str, int | None], set[int]] = defaultdict(set)
    for row in study._violations:
        broken[row["bound"], row.get("key")].add(row["case"])

    def broke(cases: set[int]) -> EventShare:
        return rate(sum(weights.get(index, 0) for index in cases))

    from netlab_model import question_limits

    limits = question_limits(first.model, outcome.name)
    return PlacementLosses(
        "draws" if draws else "cases",
        draws or None,
        significance,
        tuple(
            _class_losses(
                study.judged_cases,
                [(case, *classes_of[place]) for case, classes_of in amounts],
                priority,
                members,
                rate,
            )
            for place, (priority, members) in enumerate(classes)
        ),
        tuple(
            LimitLosses(
                limit,
                limit_unit(limit.bound, first.rate_unit, first.time_unit),
                None
                if limit.rows is None
                else tuple(first.model.demands.addresses[i] for i in limit.rows),
                broke(broken[limit.bound, limit.key]),
            )
            for limit in limits
        ),
        broke(set().union(*broken.values())) if limits else None,
        delay_percentile(first.model, outcome.name),
    )


def placement_losses(
    record: Run,
    question: str,
    *,
    study: str | None = None,
    significance: float | None = None,
) -> PlacementLosses | None:
    """Read how often and how much the cases or draws of a placement question lose.

    ``study`` names the failure study; without it, the question must have one
    study. ``significance`` adds to each share of draws its interval at
    confidence 1 - significance. There is no default. ``None`` means the row or
    the question has no answer, or it has neither failures nor draws with a weight.
    """
    if significance is not None:
        check_significance(significance)
    if record.status != "completed":
        return None
    outcome = _outcome(record, question, "placement")
    if outcome.status != "answered":
        return None
    studies = outcome.static_studies
    index = _study_index(outcome.name, [item.name for item in studies], study)
    return study_losses(outcome, studies[index], significance)
