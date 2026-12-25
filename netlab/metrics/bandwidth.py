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
    """For each delivered fraction, the share of draws that deliver at least so much."""

    event_area: float
    thresholds: tuple[float, ...]
    event_shares: tuple[float, ...]
    _cumulative_counts: tuple[int, ...]
    _rank_thresholds: tuple[float | Fraction, ...]

    @property
    def draw_count(self) -> int:
        return self._cumulative_counts[-1]

    def bw_at(self, probability: float | Fraction) -> float:
        """The largest fraction that at least this share of the draws delivers.

        The share counts draws and says nothing about time.
        """
        return float(self._bw_at(probability))

    def _bw_at(self, probability: float | Fraction) -> float | Fraction:
        rank = survival_rank(self.draw_count, probability)
        return self._rank_thresholds[bisect_left(self._cumulative_counts, rank + 1)]


def bandwidth_availability(
    draws: Iterable[DeliveryObservation], healthy: float | None
) -> Availability | None:
    """Read the curve of draws relative to the healthy delivery, which is no draw itself.

    The answer is None without draws, or if a delivery is unknown or the healthy
    one is zero or unknown.
    """
    observations = _normalized(draws, healthy)
    return None if observations is None else _availability(observations)


def _availability(observations: Iterable[tuple[float | Fraction, int]]) -> Availability:
    """Index normalized shares in their original precision and project a float curve."""
    counts: dict[float | Fraction, int] = defaultdict(int)
    for share, count in observations:
        counts[share] += count
    total = sum(counts.values())
    rank_thresholds = tuple(sorted(counts))
    thresholds = []
    cumulative = []
    events = []
    seen = 0
    for share in rank_thresholds:
        threshold = float(share)
        if not thresholds or threshold != thresholds[-1]:
            thresholds.append(threshold)
            events.append((total - seen) / total)
        seen += counts[share]
        cumulative.append(seen)
    area = fsum(float(share) * (counts[share] / total) for share in rank_thresholds)
    return Availability(
        area, tuple(thresholds), tuple(events), tuple(cumulative), rank_thresholds
    )
