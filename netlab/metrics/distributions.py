"""Exact rank of an empirical survival threshold."""

from __future__ import annotations

from fractions import Fraction
from math import ceil


def survival_rank(count: int, probability: float | Fraction) -> int:
    """Zero-based ascending rank of the inclusive survival threshold."""
    if not 0 < probability <= 1:
        raise ValueError("probability must be in (0, 1]")
    return count - ceil(count * Fraction(str(probability)))
