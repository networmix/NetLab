"""Latency stretch over delivered paths against each pair's least healthy path cost."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Hashable, Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from numbers import Integral
from operator import itemgetter
from typing import Any

from .bandwidth import draw_count, nonnegative
from .distributions import weighted_median

# The one reference of a stretch: each pair's least path cost in the healthy
# network under the placement's transit rules, whatever path carried traffic.
STRETCH_REFERENCE = "least_healthy_path_cost"


@dataclass(frozen=True)
class PathObservation:
    pair: Hashable
    cost: float | None
    delivered: float | None


@dataclass(frozen=True)
class PathDraw:
    paths: Iterable[PathObservation] | None
    occurrences: int | None = 1


@dataclass(frozen=True)
class PathStretch:
    healthy: dict[str, float] | None
    draws: tuple[tuple[dict[str, float] | None, int], ...]
    failures: dict[str, float] | None


def _positive(paths: Iterable[PathObservation] | None) -> list[PathObservation] | None:
    if paths is None:
        return None
    positive = []
    for path in paths:
        volume = nonnegative(path.delivered, "delivered volume")
        if volume is None:
            return None
        if not volume:
            continue
        if path.cost is None:
            return None
        nonnegative(path.cost, "path cost")
        positive.append(path)
    return positive


def _ratio(value: float) -> tuple[int, int]:
    """A caller's number as an exact ratio of Python integers.

    NumPy integers become ``int``: ``Fraction`` would keep their fixed width
    and overflow in later sums. Other reals give their exact integer ratio,
    whose parts may themselves be NumPy integers (a Fraction built from one).
    """
    if isinstance(value, Integral):
        return int(value), 1
    n, d = value.as_integer_ratio()
    return int(n), int(d)


@lru_cache(maxsize=1 << 14)
def _stretch(cost: tuple[int, int], reference: tuple[int, int]) -> tuple[int, Fraction]:
    """The exact stretch of a path, after an integer that sorts it.

    The draws of a study repeat the same paths. The integer never puts two stretches
    in the wrong order, so a sort compares only the fractions that share one.
    """
    stretch = Fraction(*cost) / Fraction(*reference)
    return (stretch.numerator << 64) // stretch.denominator, stretch


def _portions(
    paths: list[PathObservation], references: Mapping[Hashable, float]
) -> list[tuple[Fraction, Fraction | int]] | None:
    """The delivered volume at each stretch, from the least stretch."""
    from netlab_model import read_fraction

    # Exact ratios: a path at the reference cost has stretch exactly 1.
    volumes: dict[tuple[int, Fraction], Fraction | int] = {}
    for path in paths:
        denominator = nonnegative(references.get(path.pair), "path reference")
        if not denominator or path.cost is None:
            return None
        volume = path.delivered
        assert volume is not None
        key = _stretch(_ratio(path.cost), _ratio(denominator))
        volumes[key] = volumes.get(key, 0) + (
            int(volume) if isinstance(volume, Integral) else read_fraction(str(volume))
        )
    return [(stretch, volume) for (_, stretch), volume in sorted(volumes.items())]


def _quantiles(
    portions: list[tuple[Fraction, Fraction | int]],
    targets: Iterable[tuple[str, Fraction]],
) -> dict[str, Fraction]:
    remaining = iter(targets)
    target = next(remaining, None)
    out = {}
    seen = Fraction()
    for stretch, weight in portions:
        seen += weight
        while target is not None and seen >= target[1]:
            out[target[0]] = stretch
            target = next(remaining, None)
        if target is None:
            break
    return out


def case_p99(
    paths: Iterable[PathObservation], references: Mapping[Hashable, float]
) -> Fraction | None:
    """Return one case's exact 99th percentile over delivered volume."""
    positive = _positive(paths)
    portions = _portions(positive, references) if positive else None
    if not portions:
        return None
    total = Fraction(sum(weight for _, weight in portions))
    return _quantiles(portions, (("p99", total * 99 / 100),))["p99"]


def _tails(
    paths: list[PathObservation], references: Mapping[Hashable, float]
) -> dict[str, float] | None:
    portions = _portions(paths, references)
    if not portions:
        return None
    total = Fraction(sum(weight for _, weight in portions))
    targets = (("p50", total / 2), ("p95", total * 95 / 100), ("p99", total * 99 / 100))
    out = {key: float(value) for key, value in _quantiles(portions, targets).items()}

    def up_to(bound: Fraction | int) -> list[tuple[Fraction, Fraction | int]]:
        return portions[: bisect_right(portions, bound, key=itemgetter(0))]

    for name, bound in (("SLO_1_2", Fraction(6, 5)), ("SLO_1_5", Fraction(3, 2))):
        out[name] = float(sum(weight for _, weight in up_to(bound)) / total)
    least = up_to(1)
    out["best_path_share"] = float(
        sum(weight for stretch, weight in least if stretch == 1) / total
    )
    longer = portions[len(least) :]
    excess = sum(weight * stretch for stretch, weight in longer)
    out["WES"] = float((excess - sum(weight for _, weight in longer)) / total)
    out["reference_coverage"] = 1.0
    return out


def latency_stretch(
    healthy: Iterable[PathObservation] | None,
    draws: Iterable[PathDraw],
    *,
    shortest: Mapping[Any, float],
) -> PathStretch:
    """Summarize volume-weighted paths, then weight each draw by its occurrence count.

    ``shortest`` gives each pair's least healthy path cost, the one reference
    (``STRETCH_REFERENCE``); a pair without one has no stretch.
    """
    healthy_paths = _positive(healthy)
    references: Mapping[Hashable, float] = shortest

    healthy_stats = _tails(healthy_paths, references) if healthy_paths else None
    draw_stats = []
    paths_unknown = False
    for draw in draws:
        if draw.occurrences is None:
            paths_unknown = True
            continue
        count = draw_count(draw.occurrences)
        if not count:
            continue
        paths = _positive(draw.paths)
        stats = _tails(paths, references) if paths else None
        paths_unknown |= paths is None or bool(paths and stats is None)
        draw_stats.append((stats, count))

    measured = [(stats, count) for stats, count in draw_stats if stats is not None]
    failures = None
    if healthy_stats is not None and not paths_unknown and measured:
        failures = {
            key: weighted_median((stats[key], count) for stats, count in measured)
            for key in healthy_stats
        }
    return PathStretch(healthy_stats, tuple(draw_stats), failures)
