"""Whether compared rows offer one load.

Reliability is a share of the healthy traffic, so the shares of two variants
answer one question only if both carry one load. Loads are compared pair by
pair, at the same coordinates: equal medians can hide pairs that differ.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from fractions import Fraction
from typing import Any, TypedDict

from .results import Quantity
from .views import json_value

_EXAMPLES = 20
"""The most differing pairs that one comparison lists."""


class Load(TypedDict):
    """What one case offers and delivers."""

    offered: Quantity
    delivered: Quantity


Offer = tuple[Any, Quantity | None]
"""A variant and what its healthy case offers, if the record gives it."""


def load_ranges(loads: Sequence[Load]) -> dict[str, Any]:
    """The least and the greatest offer and delivery of several rows.

    Equal ranges can hide a row that loses traffic, so ``delivered_in_full``
    says whether every row delivers all that it offers.
    """

    def span(amounts: Sequence[Quantity]) -> dict[str, Any] | None:
        if len({amount.unit for amount in amounts}) != 1:
            return None
        ordered = sorted(amounts, key=lambda amount: amount.amount)
        return {"low": json_value(ordered[0]), "high": json_value(ordered[-1])}

    return {
        **{name: span([load[name] for load in loads]) for name in Load.__annotations__},
        "delivered_in_full": all(load["offered"] == load["delivered"] for load in loads)
        if loads
        else None,
    }


def differing(offers: Iterable[Quantity | None]) -> dict[str, set[Fraction]]:
    """The amounts that differ, by unit: only one unit's amounts can be compared."""
    amounts: dict[Any, set[Fraction]] = defaultdict(set)
    for offer in offers:
        if offer is not None:
            amounts[offer.unit].add(offer.amount)
    return {unit: values for unit, values in amounts.items() if len(values) > 1}


def compare_offers(
    pairs: Iterable[tuple[dict[str, Any], Sequence[Offer]]],
) -> dict[str, Any] | None:
    """Compare the offers inside each pair; None if there is nothing to compare."""
    from ._view_summary import load_comparison_text

    total = different = unknown = 0
    examples = []
    for coordinates, offers in pairs:
        if len(offers) < 2:
            continue
        total += 1
        amounts = [offer for _, offer in offers]
        # A row that cannot be compared does not hide the others that differ.
        unknown += None in amounts or len({item.unit for item in amounts if item}) > 1
        if not (units := differing(amounts)):
            continue
        different += 1
        if len(examples) < _EXAMPLES:
            examples.append(
                {
                    "coordinates": coordinates,
                    "offered": [
                        {"variant": variant, "value": json_value(offer)}
                        for variant, offer in offers
                        if offer is not None and offer.unit in units
                    ],
                }
            )
    if not total:
        return None
    view = {
        "status": "different" if different else "unknown" if unknown else "same_total",
        "pairs": {"total": total, "different": different, "unknown": unknown},
        "examples": examples,
    }
    return {**view, "text": load_comparison_text(view)}
