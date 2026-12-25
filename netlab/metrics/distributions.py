"""Ranks and medians of empirical distributions."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from fractions import Fraction
from math import ceil, inf
from typing import TypeVar


def survival_rank(count: int, probability: float | Fraction) -> int:
    """The position, in ascending order, of the value that this share reaches or exceeds."""
    if not 0 < probability <= 1:
        raise ValueError("probability must be in (0, 1]")
    return count - ceil(count * Fraction(str(probability)))


_Point = TypeVar("_Point")


def common_points(groups: Iterable[Iterable[_Point]]) -> set[_Point]:
    """The points that all variants measured, apart from variants without any reading."""
    shared = None
    for group in groups:
        points = set(group)
        if points:
            shared = points if shared is None else shared & points
    return shared or set()


def middle_value(values: Sequence[Fraction | float]) -> Fraction | float:
    """The median, also of values some of which are unbounded or very large."""
    ordered = sorted(values)
    low, high = ordered[(len(ordered) - 1) // 2], ordered[len(ordered) // 2]
    if low == high or high == inf:
        return high
    mean = (Fraction(low) + Fraction(high)) / 2
    return float(mean) if isinstance(low, float) or isinstance(high, float) else mean
