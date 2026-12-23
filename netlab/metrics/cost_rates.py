"""Cost and power per unit of each seed's own delivered rate."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import inf

from .bandwidth import nonnegative

COST_POWER_RATES_VERSION = "2"


@dataclass(frozen=True)
class CostPowerObservation:
    """One seed's totals, its healthy delivery and the share of it that is reliable.

    ``reliable_share`` is the fraction of the healthy delivery available at
    the reliability level the caller chose.
    """

    cost: float | None
    power: float | None
    healthy_delivery: float | None
    reliable_share: float | None


@dataclass(frozen=True)
class CostPowerRates:
    """Rates per unit of healthy delivery and per unit of reliable delivery.

    A rate is ``None`` when an input is missing or the healthy delivery is
    zero. With healthy delivery but none of it reliable, the reliable rates
    are unbounded (``inf``), which keeps their order in a median.
    """

    cost_per_healthy_delivery: float | None
    power_per_healthy_delivery: float | None
    cost_per_reliable_delivery: float | None
    power_per_reliable_delivery: float | None


def middle_value(values: Sequence[Fraction | float]) -> Fraction | float:
    """The median. An unbounded value keeps its order and the mean cannot overflow."""
    ordered = sorted(values)
    low, high = ordered[(len(ordered) - 1) // 2], ordered[len(ordered) // 2]
    if low == high or high == inf:
        return high
    mean = (Fraction(low) + Fraction(high)) / 2
    return float(mean) if isinstance(low, float) or isinstance(high, float) else mean


def cost_power_rates(seeds: Iterable[CostPowerObservation]) -> CostPowerRates:
    """Median rates, using each seed's own healthy and reliable delivery."""

    def ratio(value: float | None, delivery: float | None) -> float | None:
        return value / delivery if value is not None and delivery else None

    def reliable_rate(value: float | None, delivery: float | None) -> float | None:
        if value is not None and delivery == 0:
            return inf
        return ratio(value, delivery)

    per_seed = []
    for seed in seeds:
        cost = nonnegative(seed.cost, "cost")
        power = nonnegative(seed.power, "power")
        healthy = nonnegative(seed.healthy_delivery, "healthy delivery")
        share = nonnegative(seed.reliable_share, "reliable share")
        if share is not None and share > 1:
            raise ValueError("reliable share must be at most one")
        reliable = None if share is None or not healthy else share * healthy
        per_seed.append(
            (
                ratio(cost, healthy),
                ratio(power, healthy),
                reliable_rate(cost, reliable),
                reliable_rate(power, reliable),
            )
        )

    def middle(values: tuple[float | None, ...]) -> float | None:
        present = [v for v in values if v is not None]
        if not present or len(present) < len(values):
            return None
        return float(middle_value(present))

    return (
        CostPowerRates(*(middle(column) for column in zip(*per_seed, strict=True)))
        if per_seed
        else CostPowerRates(None, None, None, None)
    )
