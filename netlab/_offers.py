"""Whether compared rows offer one load.

Reliability is a share of the healthy traffic, so the shares of two variants
answer one question only if both carry one load. Loads are compared pair by
pair, at the same coordinates: equal medians can hide pairs that differ.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

from .results import Quantity
from .views import json_value

_EXAMPLES = 20
"""The most differing pairs that one comparison lists."""

Offer = tuple[Any, Quantity | None]
"""A variant and what its healthy case offers, if the record gives it."""


def load_range(loads: Sequence[Quantity]) -> dict[str, Any] | None:
    """The least and the greatest of several loads; None if their units differ."""
    if len({load.unit for load in loads}) != 1:
        return None
    ordered = sorted(loads, key=lambda load: load.amount)
    return {"low": json_value(ordered[0]), "high": json_value(ordered[-1])}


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
        known = [offer for _, offer in offers if offer is not None]
        one_unit = len({offer.unit for offer in known}) == 1
        if one_unit and len({offer.amount for offer in known}) > 1:
            different += 1
            if len(examples) < _EXAMPLES:
                examples.append(
                    {
                        "coordinates": coordinates,
                        "offered": [
                            {
                                "variant": variant,
                                "value": None if offer is None else json_value(offer),
                            }
                            for variant, offer in offers
                        ],
                    }
                )
        elif not one_unit or len(known) < len(offers):
            unknown += 1
    if not total:
        return None
    view = {
        "status": "different" if different else "unknown" if unknown else "same_total",
        "pairs": {"total": total, "different": different, "unknown": unknown},
        "examples": examples,
    }
    return {**view, "text": load_comparison_text(view)}
