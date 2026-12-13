"""Availability and delivered-bandwidth reports built from plain observations."""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from math import fsum, isfinite
from numbers import Integral

from .distributions import survival_rank


def nonnegative(value: float | None, name: str) -> float | None:
    if value is not None and (
        isinstance(value, bool) or not isfinite(value) or value < 0
    ):
        raise ValueError(f"{name} must be finite and nonnegative")
    return value


def draw_count(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError("occurrences must be a nonnegative integer")
    return int(value)


def normalized_delivery(delivered: float, healthy: float) -> float:
    return 1.0 if delivered >= healthy else delivered / healthy


@dataclass(frozen=True)
class DeliveryObservation:
    delivered: float | None
    occurrences: int | None = 1


def _normalized(
    draws: Iterable[DeliveryObservation], healthy: float | None
) -> list[tuple[float, int]] | None:
    reference = nonnegative(healthy, "healthy delivery")
    observations = []
    missing = not reference
    for draw in draws:
        if draw.occurrences is None:
            missing = True
            continue
        count = draw_count(draw.occurrences)
        if count == 0:
            continue
        volume = nonnegative(draw.delivered, "delivered volume")
        if volume is None or not reference:
            missing = True
        else:
            observations.append((normalized_delivery(volume, reference), count))
    return None if missing or not observations else observations


@dataclass(frozen=True)
class Availability:
    """An event survival curve: the share of draws delivering at least each fraction."""

    event_area: float
    thresholds: tuple[float, ...]
    event_shares: tuple[float, ...]
    _cumulative_counts: tuple[int, ...]

    @property
    def draw_count(self) -> int:
        return self._cumulative_counts[-1]

    def bw_at(self, probability: float | Fraction) -> float:
        """Largest fraction met by at least this share of draws, not time."""
        rank = survival_rank(self.draw_count, probability)
        return self.thresholds[bisect_left(self._cumulative_counts, rank + 1)]


def bandwidth_availability(
    draws: Iterable[DeliveryObservation], healthy: float | None
) -> Availability | None:
    """Normalize once using the reference, with no synthetic draws."""
    observations = _normalized(draws, healthy)
    if observations is None:
        return None
    counts: dict[float, int] = defaultdict(int)
    for share, count in observations:
        counts[share] += count
    total = sum(counts.values())
    thresholds = tuple(sorted(counts))
    cumulative = []
    events = []
    seen = 0
    for share in thresholds:
        events.append((total - seen) / total)
        seen += counts[share]
        cumulative.append(seen)
    area = fsum(share * (counts[share] / total) for share in thresholds)
    return Availability(area, thresholds, tuple(events), tuple(cumulative))
