"""What the extra capacity of one variant over another buys, in Study."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import permutations
from typing import TYPE_CHECKING, Any

from netlab_model import read_fraction

from ._added_capacity import added_capacity, says_something, summarize_pairs
from ._screen_data import Object, Reading, ScreenRow
from ._view_summary import (
    ADDED_LABELS,
    NO_PRICES,
    PLAIN_STATUSES,
    PRICED_ONLY,
    added_rate,
    boundary_name,
    left_out,
    unpriced,
)

if TYPE_CHECKING:
    from ._screen_study import ScreenStudy


def _side(row: ScreenRow | None) -> Object:
    """The scale that a row reaches and the boundary that holds it there."""
    if row is None or row.capacity is None:
        return {"scale": None, "held": None, "reason": "no answer"}
    limit = row.capacity["limit"]
    if "value" not in limit:
        return {"scale": None, "held": None, "reason": limit["reason"]}
    held = None
    for found in row.bottlenecks:
        if found["question"] == limit["question"]:
            named = found["status"] == "established"
            held = boundary_name(found["boundary"]) if named else "not established"
    return {"scale": Reading(read_fraction(limit["value"])).view(), "held": held}


def _fields(summary: Mapping[str, Any], planned: int) -> list[Object]:
    """Each field with its median, or the words that stand in its place."""
    rate = added_rate([summary])
    loads = summary["added_mean_delivery"].get("offered", [])
    fields = []
    for key, label in ADDED_LABELS.items():
        entry = summary[key]
        median, excluded = entry["median"], entry["excluded"]
        if (
            not entry["count"]
            and "not asked" in excluded
            and excluded.keys() <= {"not asked", "no answer"}
        ):
            continue
        text, notes = None, []
        if key == "added_capex":
            notes.append(NO_PRICES if unpriced(entry) else PRICED_ONLY)
            if median is not None and read_fraction(median["exact"]) < 0:
                notes.append("the later network costs less")
        if median is None:
            text = next(iter(excluded)) if len(excluded) == 1 else "none"
        elif key == "reconnected_lines":
            text = " to ".join(dict.fromkeys(map(str, entry["range"])))
        elif entry["planned"] > 1:
            notes.append(f"median of {entry['count']} of {entry['planned']} pairs")
        if len(excluded) > 1 or (excluded and entry["count"]):
            notes.append(f"left out: {left_out(entry)}")
        # A gain can stand with a reason why it has no price.
        if excluded.keys() - PLAIN_STATUSES or not excluded:
            notes.extend(entry["reasons"])
        field = {
            "key": key,
            "label": f"{label[0].upper()}{label[1:]}".format(rate=rate),
            "value": median,
            "text": text,
            "notes": notes,
            # Pairs with a run still being computed are planned too.
            "pairs": {"usable": entry["count"], "planned": planned},
        }
        if key.endswith("mean_delivery"):
            # The least and the greatest planned load of the pairs, if they are known.
            field["planned"] = loads
        fields.append(field)
    return fields


def capacity_view(
    study: ScreenStudy,
    selection: Mapping[str, Any],
    axis: str | None,
    pair: Mapping[str, Any] | None,
    *,
    all_variants: bool = False,
) -> Object | None:
    """Compare two variants, or the baseline and the first other one.

    Rows pair by the coordinates that they share. A pair with a row still being
    computed is not compared yet.
    """
    from ._screen_study import _key
    from .views import json_value

    variants: dict[str, Any] = {}
    points: dict[str, tuple[Object, dict[str, list[tuple[str, ScreenRow | None]]]]] = {}
    for name, row, coordinates, variant, _ in study.selected_rows(
        selection, axis, baseline=True
    ):
        shared = study.shared(coordinates, axis)
        variants.setdefault(_key(variant), variant)
        point = points.setdefault(_key(shared), (shared, {}))[1]
        point.setdefault(_key(variant), []).append((name, row))
    if len(variants) < 2 or not any(
        row is not None
        and row.capacity is not None
        and any("value" in row.capacity[k] for k in ("capex", "limit", "delivery"))
        for _, point in points.values()
        for rows in point.values()
        for _, row in rows
    ):
        return None

    def compare(before: str, after: str) -> tuple[list[Object], list[Object]]:
        rows, found = [], []
        for shared, point in points.values():
            if before not in point or after not in point:
                continue
            sides = [point[key] for key in (before, after)]
            if study.running and any(row is None for side in sides for _, row in side):
                continue
            # Two rows at one point answer different questions, so neither is the one.
            first, second = (side[0][1] if len(side) == 1 else None for side in sides)
            found.append(
                added_capacity(
                    *(None if row is None else row.capacity for row in (first, second))
                )
            )
            rows.append(
                {"coordinates": shared, "before": _side(first), "after": _side(second)}
            )
        return rows, found

    def answered(rows: Sequence[Object], found: Sequence[Object]) -> bool:
        return any(
            row[side]["scale"] for row in rows for side in ("before", "after")
        ) or (bool(found) and says_something([summarize_pairs(found)]))

    before, after = _choose(study, variants, pair, _key)
    rows, found = compare(before, after)
    # Another pair can have the answer, and the section is where to choose it.
    if (
        not study.running
        and not answered(rows, found)
        and not any(answered(*compare(*other)) for other in permutations(variants, 2))
    ):
        return None

    def fields(first: str, second: str, values: Sequence[Object]) -> list[Object]:
        return (
            _fields(
                json_value(summarize_pairs(values)),
                sum(first in point and second in point for _, point in points.values()),
            )
            if values
            else []
        )

    selected = fields(before, after, found)
    view: Object = {
        "label": "What does the extra capacity buy?",
        "before": variants[before],
        "after": variants[after],
        "before_key": before,
        "after_key": after,
        "fields": selected,
        "rows": rows,
    }
    if all_variants:
        base, _ = _choose(study, variants, None, _key)
        view["comparisons"] = {
            key: selected
            if (base, key) == (before, after)
            else fields(base, key, compare(base, key)[1])
            for key in variants
            if key != base
        }
    return view


def _choose(
    study: ScreenStudy,
    variants: Mapping[str, Any],
    pair: Mapping[str, Any] | None,
    key: Any,
) -> Sequence[str]:
    """The asked pair, if the selection still has both of its variants."""
    if pair is not None:
        asked = [key(pair[side]) for side in ("before", "after")]
        if asked[0] != asked[1] and all(item in variants for item in asked):
            return asked
    first = next(
        (item for item in variants if study.is_baseline(variants[item])),
        next(iter(variants)),
    )
    return first, next(item for item in variants if item != first)
