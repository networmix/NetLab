"""What each variant offers in the healthy case, and whether a comparison shares it.

Reliability is a share of the offered traffic, so the shares of two variants
answer one question only if both carry one load. Loads are compared pair by
pair, at the same coordinates: equal medians can hide pairs that differ.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from fractions import Fraction
from typing import TYPE_CHECKING, Any

from ._screen_data import Object, Observation, Reading, ScreenRow
from ._view_summary import load_comparison_text, load_text

if TYPE_CHECKING:
    from ._screen_study import ScreenStudy

_EXAMPLES = 20
"""The most differing pairs that one comparison lists."""

Member = tuple[Any, Observation | None]
"""A variant and its healthy case, if the record has one with a measured offer."""


def _healthy(row: ScreenRow | None, choice: Mapping[str, Any]) -> Observation | None:
    """The one case of a placement that takes nothing down, even with no weight."""
    found = [
        entry
        for entry in (() if row is None else row.observations)
        if entry.healthy
        and not entry.ref.timed
        and entry.ref.question == choice["question"]
        and all(
            getattr(entry, key) == choice[key]
            for key in ("study", "state")
            if key in choice
        )
        and "offered_rate" in entry.readings
    ]
    return found[0] if len(found) == 1 else None


def _planned(report: Mapping[str, Any]) -> Object | None:
    """The placement whose availability the plan reads."""
    if "placement" not in report:
        return None
    choice = {"question": report["placement"]}
    if "failure_study" in report:
        choice["study"] = report["failure_study"]
    return choice


def _range(readings: Sequence[Reading]) -> Object | None:
    """The least and the greatest of readings in one unit."""
    values = [item.value for item in readings if item.value is not None]
    units = {item.unit for item in readings}
    if len(units) != 1 or len(values) != len(readings):
        return None
    (unit,) = units
    return {
        "low": Reading(min(values), unit).view(),
        "high": Reading(max(values), unit).view(),
    }


def _compare(pairs: Iterable[tuple[Object, Sequence[Member]]]) -> Object | None:
    """Compare the offers inside each pair; None if there is nothing to compare."""
    total = different = unknown = 0
    examples = []
    for coordinates, members in pairs:
        if len(members) < 2:
            continue
        total += 1
        offers = [
            None if entry is None else entry.readings["offered_rate"]
            for _, entry in members
        ]
        known = [item for item in offers if item is not None]
        if len({(item.value, item.unit) for item in known}) > 1 and (
            len({item.unit for item in known}) == 1
        ):
            different += 1
            if len(examples) < _EXAMPLES:
                examples.append(
                    {
                        "coordinates": coordinates,
                        "offered": [
                            {
                                "variant": variant,
                                "value": None if item is None else item.view(),
                            }
                            for (variant, _), item in zip(members, offers, strict=True)
                        ],
                    }
                )
        elif len(known) < len(offers) or len({item.unit for item in known}) > 1:
            unknown += 1
    if not total:
        return None
    view: Object = {
        "status": "different" if different else "unknown" if unknown else "same_total",
        "pairs": {"total": total, "different": different, "unknown": unknown},
        "examples": examples,
    }
    return {**view, "text": load_comparison_text(view)}


def apply_offers(
    study: ScreenStudy,
    variants: Mapping[str, Object],
    selection: Object,
    axis: str | None,
    claims: Iterable[Object],
) -> Object | None:
    """Put the healthy load beside each variant and claim, and compare them all.

    The load belongs to the selected placement, or to the plan's placement if the
    selected question places no fixed offer. A claim always reads the plan's.
    """
    from ._screen_claims import _eligible, planned_rows
    from ._screen_study import _key

    planned = _planned(study.report)
    chosen = {
        key: selection[key]
        for key in ("question", "study", "state")
        if key in selection
    }
    if "question" not in chosen or not any(_healthy(row, chosen) for row in study.rows):
        chosen = planned
    rows = {row.row: row for row in study.rows}

    def member(name: str, variant: Any, choice: Mapping[str, Any]) -> Member | None:
        """A row still being computed is not compared yet."""
        if name not in rows and study.running:
            return None
        return variant, _healthy(rows.get(name), choice)

    summary = None
    if chosen is not None:
        pairs: dict[str, tuple[Object, list[Member]]] = {}
        loads: dict[str, list[Observation]] = defaultdict(list)
        for name, _, coordinates, variant, _ in study.selected_rows(
            selection, axis, baseline=True
        ):
            entry = member(name, variant, chosen)
            if entry is None:
                continue
            shared = {
                key: value
                for key, value in coordinates.items()
                if (key == "seed" if axis is None else key != axis)
            }
            pairs.setdefault(_key(shared), (shared, []))[1].append(entry)
            if entry[1] is not None:
                loads[_key(variant)].append(entry[1])
        for key, entries in loads.items():
            view: Object = {
                "rows": len(entries),
                "question": entries[0].ref.question,
                "study": entries[0].study,
                "state": entries[0].state,
                **{
                    name: _range([entry.readings[f"{name}_rate"] for entry in entries])
                    for name in ("offered", "delivered")
                },
            }
            variants[key]["healthy_load"] = {**view, "text": load_text(view)}
        summary = _compare(pairs.values())
        baseline = next(
            (item["key"] for item in variants.values() if item["baseline"]), None
        )
        for key, variant in variants.items() if baseline is not None else ():
            if variant["baseline"]:
                continue
            compared = _compare(
                (
                    shared,
                    [
                        item
                        for item in members
                        if _key(item[0]) in (key, _key(baseline))
                    ],
                )
                for shared, members in pairs.values()
            )
            if compared is not None:
                variant["load_comparison"] = compared

    if planned is not None:
        names = planned_rows(study, axis)
        coordinates = study.report.get(
            "coordinates", {row.row: row.coordinates for row in study.rows}
        )
        for claim in claims:
            if not claim["metric"].startswith("bac."):
                continue
            before = names[_key(study.report["baseline"])]
            design = names[_key(claim["variant"])]
            compared = _compare(
                (
                    {
                        key: value
                        for key, value in coordinates[design[pair]].items()
                        if key != axis
                    },
                    [
                        entry
                        for name, variant in (
                            (design[pair], claim["variant"]),
                            (before[pair], study.report["baseline"]),
                        )
                        if (entry := member(name, variant, planned)) is not None
                    ],
                )
                for pair in sorted(before.keys() & design.keys())
                if _eligible(coordinates[design[pair]], selection, axis=axis)
            )
            if compared is None:
                continue
            claim["load_comparison"] = compared
            if compared["status"] != "same_total":
                text = compared["text"]
                claim["text"] += f" {text[0].upper()}{text[1:]}."
    return summary


# The bottleneck


def bottleneck_view(
    study: ScreenStudy, selection: Mapping[str, Any], axis: str | None
) -> Object | None:
    """Put the rows that one boundary holds together, by scale question."""
    from ._view_summary import bottleneck_lines, boundary_name, held_rows_text

    groups: dict[tuple[str, str], Object] = {}
    unnamed = []
    for name, row, coordinates, variant, _ in study.selected_rows(
        selection, axis, baseline=True
    ):
        for found in () if row is None else row.bottlenecks:
            boundary = found["boundary"]
            entry = {
                "row": name,
                "variant": variant,
                "coordinates": coordinates,
                **found,
                "text": bottleneck_lines(found),
            }
            if boundary is None:
                unnamed.append(entry)
                continue
            group = groups.setdefault(
                (found["question"], boundary["id"]),
                {
                    "question": found["question"],
                    "name": boundary_name(boundary),
                    **{
                        key: boundary[key]
                        for key in ("id", "places", "place_count", "direction")
                    },
                    "rows": [],
                },
            )
            group["rows"].append(entry)
    if not groups and not unnamed:
        return None
    for group in groups.values():
        limits = sorted(
            Fraction(entry["boundary"]["limit"]["exact"]) for entry in group["rows"]
        )
        group["limit"] = {
            "low": Reading(limits[0]).view(),
            "high": Reading(limits[-1]).view(),
        }
        group["established"] = sum(
            entry["status"] == "established" for entry in group["rows"]
        )
        group["text"] = held_rows_text(group)
    return {
        "label": "Bottleneck",
        "boundaries": sorted(
            groups.values(),
            key=lambda group: (-group["established"], -len(group["rows"])),
        ),
        "unnamed": unnamed,
    }
