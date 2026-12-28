"""Ranks and medians of empirical distributions."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from fractions import Fraction
from math import ceil, inf, nextafter
from typing import TypeVar


def survival_rank(count: int, probability: float | Fraction) -> int:
    """The position, in ascending order, of the value that this share reaches or exceeds."""
    from netlab_model import read_fraction

    if not 0 < probability <= 1:
        raise ValueError("probability must be in (0, 1]")
    return count - ceil(count * read_fraction(str(probability)))


def reached_level(count: int, total: int) -> float:
    """The highest level that ``count`` of ``total`` reach, as `survival_rank` reads one.

    A level is the decimal that a float is written with. So a level is at most this
    float exactly if the share reaches it, however close the two are.
    """
    from netlab_model import read_fraction

    share = count / total
    level = read_fraction(str(share))
    reached = level.numerator * total <= level.denominator * count
    return share if reached else nextafter(share, 0)


def curve_edge(levels: Iterable[float] = ()) -> float:
    """The share of the cases at which a drawn curve ends.

    The scale gives each nine the same room, so it cannot show all cases.
    """
    return max([0.999, *(level for level in levels if level < 1)])


_Point = TypeVar("_Point")
_Number = TypeVar("_Number", float, Fraction)


def common_points(groups: Iterable[Iterable[_Point]]) -> set[_Point]:
    """The points that all variants measured, apart from variants without any reading."""
    shared = None
    for group in groups:
        points = set(group)
        if points:
            shared = points if shared is None else shared & points
    return shared or set()


def weighted_median(values: Iterable[tuple[_Number, Fraction | int]]) -> _Number:
    """The median of values that count by their positive weights.

    It is the mean of the two middle values if exactly half the weight lies below.
    """
    ordered = sorted(values)
    half = Fraction(sum(weight for _, weight in ordered)) / 2
    seen: Fraction | int = 0
    low = None
    for value, weight in ordered:
        seen += weight
        if low is None and seen >= half:
            low = value
        if seen > half:
            assert low is not None
            return low if low == value else low / 2 + value / 2  # type: ignore[return-value]
    raise ValueError("a median needs a value with a positive weight")


def middle_value(values: Sequence[Fraction | float]) -> Fraction | float:
    """The median, also of values some of which are unbounded or very large."""
    ordered = sorted(values)
    low, high = ordered[(len(ordered) - 1) // 2], ordered[len(ordered) // 2]
    if low == high or high == inf:
        return high
    mean = (Fraction(low) + Fraction(high)) / 2
    return float(mean) if isinstance(low, float) or isinstance(high, float) else mean
