"""One reading for several runs, cases or periods, of which some can lack theirs."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

from .results import Quantity

_NOTHING_TO_MEASURE = (
    "no_traffic",
    "no_change",
    "no_delay",
    "no_time",
    "not_in_interval",
    "interrupted",
)
_WORDS = {
    "stopped": "stopped",
    "not_reached": "not reached",
    "not_recorded": "not recorded",
    "not_run": "not run",
    "calculation_failed": "calculation gave no result",
    "no_traffic": "no traffic offered",
    "no_change": "no route changed",
    "no_delay": "no time elapsed",
    "no_time": "no time to measure",
    "not_in_interval": "not in this interval",
    "interrupted": "interrupted by the next event",
}


@dataclass(frozen=True, slots=True)
class ReadingGap:
    """Why one run, case or period has no complete reading.

    No traffic, no change, a change without delay, zero duration, interrupted periods and phases outside
    the interval leave nothing to measure. The other kinds describe an unknown value.
    """

    kind: Literal[
        "stopped",
        "not_reached",
        "not_recorded",
        "not_run",
        "calculation_failed",
        "no_traffic",
        "no_change",
        "no_delay",
        "no_time",
        "not_in_interval",
        "interrupted",
    ]
    reason: str | None = None
    """What the record states, such as ``budget_exceeded`` for a stopped run."""
    covered: tuple[Quantity, Quantity] | None = None
    """The time that a stopped run measured."""
    horizon: Quantity | None = None
    """The time that the question asked for."""

    def __post_init__(self) -> None:
        if self.kind not in _WORDS:
            raise ValueError(f"Unknown kind of gap: {self.kind!r}")

    def __str__(self) -> str:
        from netlab_model import display_number

        text = _WORDS[self.kind]
        if self.covered is not None:
            start, end = self.covered
            text += f" at {display_number(end.amount)}"
            if self.horizon is not None:
                text += f" of {display_number(self.horizon.amount)}"
            text += f" {end.unit}"
            if start.amount:
                text += f", covered from {display_number(start.amount)} {start.unit}"
        return text if self.reason is None else f"{text} ({self.reason})"

    def view(self) -> dict:
        """The gap as JSON."""
        from ._screen_data import _gap_reason
        from .views import json_value

        display = _gap_reason(self.kind, self.reason)
        start, end = self.covered or (None, None)
        return json_value(
            {
                "kind": self.kind,
                "reason": self.reason,
                "state": display["state"],
                "message": display["message"],
                "start": start,
                "end": end,
                "horizon": self.horizon,
            }
        )


@dataclass(frozen=True, slots=True)
class PartReading:
    """The reading of one run, case, failure or period.

    A reading with a value and a gap was measured until the run stopped. Its complete
    value can only be larger.
    """

    value: Quantity | Fraction | int | None
    gap: ReadingGap | None = None

    def __post_init__(self) -> None:
        if self.value is None and self.gap is None:
            raise ValueError("A reading without a value needs its gap")
        if self.value is not None and self.gap and self.gap.kind in _NOTHING_TO_MEASURE:
            raise ValueError(f"A reading with {self.gap.kind!r} cannot have a value")


@dataclass(frozen=True, slots=True)
class CombinedReading:
    """What several readings say together, and how many of them it rests on.

    If some are unknown, a largest value, a sum and a count can only be larger, so
    ``bound`` is ``at_least``. A bound of 0 says nothing, and ``value`` is then None. A
    mean stands on the ``known`` readings alone and is no bound for all of them.
    """

    value: Quantity | Fraction | None
    bound: Literal["exact", "at_least"] | None
    known: int
    """How many readings are complete."""
    total: int
    """How many have something to measure."""
    gaps: tuple[tuple[ReadingGap, int], ...]
    """Each different gap with the number of readings that have it."""
    position: int | None = None
    """The place of the largest measured value among the readings."""

    @property
    def complete(self) -> bool:
        return self.known == self.total

    @property
    def reason(self) -> str | None:
        """All gaps in one line, or None if there are none."""
        return "; ".join(f"{count} {gap}" for gap, count in self.gaps) or None

    def view(self) -> dict:
        """The reading as JSON."""
        from .views import json_value

        return {
            "value": json_value(self.value),
            "bound": self.bound,
            "known": self.known,
            "total": self.total,
            "complete": self.complete,
            "position": self.position,
            "reason": self.reason,
            "gaps": [{**gap.view(), "count": count} for gap, count in self.gaps],
        }


def combine_readings(
    how: Literal["largest", "sum", "count", "mean"], parts: Iterable[PartReading]
) -> CombinedReading:
    """Combine readings of one unit into one, and keep what is unknown.

    ``count`` is the number of readings above 0. Values cannot be negative, because an
    unknown reading could then also make the result smaller.
    """
    if how not in ("largest", "sum", "count", "mean"):
        raise ValueError(f"Unknown way to combine readings: {how!r}")
    parts = tuple(parts)
    gaps = Counter(part.gap for part in parts if part.gap is not None)
    nothing = sum(n for gap, n in gaps.items() if gap.kind in _NOTHING_TO_MEASURE)
    total, known = len(parts) - nothing, sum(part.gap is None for part in parts)
    complete = known == total

    measured = [
        (i, *_amount(part.value))
        for i, part in enumerate(parts)
        if part.value is not None
    ]
    units = {unit for _, _, unit in measured}
    if len(units) > 1:
        raise ValueError("Readings with different units cannot be combined")
    if any(amount < 0 for _, amount, _ in measured):
        raise ValueError("A combined reading cannot have negative values")
    # What a stopped run had measured bounds a largest value and a sum, but no mean.
    used = [
        (i, amount)
        for i, amount, _ in measured
        if how != "mean" or parts[i].gap is None
    ]
    amount = position = bound = None
    if used:
        amounts = [amount for _, amount in used]
        if how == "largest":
            position, amount = max(used, key=lambda one: one[1])
        elif how == "sum":
            amount = sum(amounts, Fraction())
        elif how == "count":
            amount = Fraction(sum(one > 0 for one in amounts))
        else:
            amount = sum(amounts, Fraction()) / len(amounts)
        if complete:
            bound = "exact"
        elif how != "mean":
            bound = "at_least" if amount else None
            if not amount:
                amount = position = None
    unit = next(iter(units), None)
    value = (
        amount
        if amount is None or unit is None or how == "count"
        else Quantity(amount, unit)
    )
    return CombinedReading(value, bound, known, total, tuple(gaps.items()), position)


def answered_cases(
    cases: Iterable[tuple[Fraction | int, PartReading]],
) -> tuple[int, int]:
    """How many cases have an answer, and of how many.

    Each case comes as its weight and its reading. One without a weight, as the healthy
    reference of a study of failures, does not count, nor one with nothing to measure.
    """
    found = combine_readings("largest", [part for weight, part in cases if weight > 0])
    return found.known, found.total


def _amount(
    value: Quantity | Fraction | int,
) -> tuple[Fraction, str | tuple[str, str] | None]:
    if isinstance(value, Quantity):
        return value.amount, value.unit
    return Fraction(value), None
