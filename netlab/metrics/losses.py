"""How often the draws of a placement lose traffic or break a limit, and how much."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import TYPE_CHECKING, cast

from .._limits import Limit, question_limits
from .bandwidth import Availability, _availability
from .model import (
    _outcome,
    _placement_availability,
    _study_index,
    _UnavailableReading,
)

if TYPE_CHECKING:
    from netlab_model import Model

    from ..results import Case, Outcome, Run
    from .model import StaticStudy

DRAW_LOSSES_VERSION = "1"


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
    loss_probability: DrawShare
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


@dataclass(frozen=True, slots=True)
class LimitLosses:
    """How often the draws break one limit, and the demands that it covers.

    ``unit`` is the unit of ``limit.value``. ``demands`` is None for a limit of
    the utilization, which belongs to links.
    """

    limit: Limit
    unit: str | None
    demands: tuple[str, ...] | None
    violation_rate: DrawShare


@dataclass(frozen=True, slots=True)
class PlacementLosses:
    """The draws of one failure study. The healthy reference is not one of them.

    ``classes`` starts with all demands. If they have several priorities, each
    of them follows in order. ``violation_rate`` counts the draws that break any
    limit, and is None for a question without limits.
    """

    draws: int
    significance: float | None
    classes: tuple[ClassLosses, ...]
    limits: tuple[LimitLosses, ...]
    violation_rate: DrawShare | None


def demand_classes(model: Model, names: Sequence[str]) -> dict[int, tuple[str, ...]]:
    """Group demands by their effective priority, in order. One group is no split."""
    table = model.demands
    groups: dict[int, list[str]] = defaultdict(list)
    for name, row in zip(names, table.rows(names), strict=True):
        fact = table.effective_at("priority", int(row))
        if fact is None:
            return {}
        groups[cast(int, fact[0])].append(name)
    if len(groups) < 2:
        return {}
    return {priority: tuple(groups[priority]) for priority in sorted(groups)}


def _class_losses(
    study: Sequence[Case],
    amounts: Sequence[tuple[Case, Mapping[str, Fraction], Mapping[str, Fraction]]],
    priority: int | None,
    names: tuple[str, ...],
    draws: int,
    significance: float | None,
) -> ClassLosses:
    offered = lost = Fraction(0)
    losing = 0
    satisfied: dict[int, Fraction | None] = {}
    weights: list[tuple[Fraction, int]] = []
    for case, offers, deliveries in amounts:
        weight = int(case.weight)
        offer = sum((offers[name] for name in names), Fraction(0))
        delivery = sum((deliveries[name] for name in names), Fraction(0))
        offered += weight * offer
        lost += weight * (offer - delivery)
        losing += weight * (delivery < offer)
        share = delivery / offer if offer else None
        satisfied[case.index] = share
        if share is not None:
            weights.append((share, weight))
    try:
        curve, _, area, _ = _placement_availability(study, curve=True, demands=names)
    except _UnavailableReading:
        curve = area = None
    return ClassLosses(
        priority,
        names,
        draw_share(losing, draws, significance),
        lost / offered if offered else None,
        satisfied,
        area,
        curve,
        _availability(weights) if weights else None,
    )


def _covered(outcome: Outcome, limit: Limit) -> tuple[str, ...] | None:
    """The demands that a limit covers, as the answer states them."""
    if limit.bound == "max_utilization":
        return None
    if outcome._inner is None:
        assert outcome.answer is not None and outcome.answer.request is not None
        request = outcome.answer.request
        names = request.model.demands.address(request.demands.rows)
        bounds = (
            request.delay_bounds
            if limit.bound == "max_delay"
            else getattr(request, limit.bound)
        )
        (bound,) = (bound for bound in bounds if bound.key == limit.key)
        return tuple(names[position] for position in bound.positions)
    result = outcome._inner["result"]
    rows = (
        [{**row, "bound": "max_delay"} for row in result.get("delay_bounds", ())]
        if limit.bound == "max_delay"
        else result.get("loss_bounds", ())
    )
    for row in rows:
        if (row["bound"], row["key"]) == (limit.bound, limit.key):
            return tuple(row["demands"])
    # The answer leaves out only a single number, which covers every demand.
    return tuple(outcome.cases[0].offered)


def study_losses(
    outcome: Outcome, study: StaticStudy, significance: float | None = None
) -> PlacementLosses | None:
    """Read the draws of one study, or None for a study without draws.

    A draw without an answer leaves every share unknown and is refused.
    """
    drawn = [case for case in study.judged_cases if case.weight > 0]
    if not study.iterations or outcome.type != "placement":
        return None
    if significance is not None:
        check_significance(significance)
    for case in drawn:
        if case.failure is not None:
            raise _UnavailableReading(
                f"Case {case.index} failed: {case.failure.message}"
            )
    draws = study.iterations
    amounts = [
        (
            case,
            {name: rate.amount for name, rate in case.offered.items()},
            {name: rate.amount for name, rate in case.delivered.items()},
        )
        for case in drawn
    ]
    first = drawn[0]
    names = tuple(amounts[0][1])
    classes = [(None, names), *demand_classes(first.model, names).items()]

    weights = {case.index: int(case.weight) for case in drawn}
    broken: dict[tuple[str, int | str | None], set[int]] = defaultdict(set)
    for row in study._violations:
        broken[row["bound"], row.get("key")].add(row["case"])

    def rate(cases: set[int]) -> DrawShare:
        count = sum(weights.get(index, 0) for index in cases)
        return draw_share(count, draws, significance)

    limits = question_limits(first.model, outcome.name)
    units = {"max_loss": first.rate_unit, "max_delay": first.time_unit}
    return PlacementLosses(
        draws,
        significance,
        tuple(
            _class_losses(
                study.judged_cases, amounts, priority, members, draws, significance
            )
            for priority, members in classes
        ),
        tuple(
            LimitLosses(
                limit,
                units.get(limit.bound),
                _covered(outcome, limit),
                rate(broken[limit.bound, limit.key]),
            )
            for limit in limits
        ),
        rate(set().union(*broken.values())) if limits else None,
    )


def placement_losses(
    record: Run,
    question: str,
    *,
    study: str | None = None,
    significance: float | None = None,
) -> PlacementLosses | None:
    """Read how often and how much the draws of a placement question lose.

    ``study`` names the failure study; without it, the question must have one
    study. ``significance`` adds to each share of draws its interval at
    confidence 1 - significance. There is no default. ``None`` means the row or
    the question has no answer, or its study has no draws.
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
