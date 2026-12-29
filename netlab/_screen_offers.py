"""The healthy load of each variant in Study, and the rows one boundary holds."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from netlab_model import read_fraction

from ._offers import Load, compare_offers, load_ranges
from ._screen_data import Object, Observation, Reading, ScreenRow, runs_view
from ._view_summary import load_text
from .results import Quantity

if TYPE_CHECKING:
    from ._screen_study import ScreenStudy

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


def _load(entry: Observation) -> Load:
    def rate(name: str) -> Quantity:
        reading = entry.readings[name]
        assert reading.value is not None and reading.unit is not None
        return Quantity(reading.value, reading.unit)

    return {"offered": rate("offered_rate"), "delivered": rate("delivered_rate")}


def _compare(pairs: Iterable[tuple[Object, Sequence[Member]]]) -> Object | None:
    return compare_offers(
        (
            coordinates,
            [
                (variant, None if entry is None else _load(entry)["offered"])
                for variant, entry in members
            ],
        )
        for coordinates, members in pairs
    )


def apply_offers(
    study: ScreenStudy,
    variants: Mapping[str, Object],
    selection: Object,
    axis: str | None,
    claims: Iterable[Object],
    *,
    fallback_to_plan: bool = True,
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
        chosen = planned if fallback_to_plan else None
    rows = {row.row: row for row in study.rows}

    def member(
        names: Sequence[str], variant: Any, choice: Mapping[str, Any]
    ) -> Member | None:
        """The healthy case of a point, whose rows can answer different questions.

        A point with a row still being computed is not compared yet.
        """
        found = [
            entry
            for name in names
            if (entry := _healthy(rows.get(name), choice)) is not None
        ]
        if not found and study.running and any(name not in rows for name in names):
            return None
        same = found and all(_load(entry) == _load(found[0]) for entry in found)
        return variant, found[0] if same else None

    summary = None
    if chosen is not None:
        pairs: dict[str, tuple[Object, list[Member]]] = {}
        loads: dict[str, list[Observation]] = defaultdict(list)
        points: dict[tuple[str, str], tuple[Object, Any, list[str]]] = {}
        for name, _, coordinates, variant, _ in study.selected_rows(
            selection, axis, baseline=True
        ):
            shared = study.shared(coordinates, axis)
            point = points.setdefault(
                (_key(shared), _key(variant)), (shared, variant, [])
            )
            point[2].append(name)
        for (pair, _), (shared, variant, names) in points.items():
            entry = member(names, variant, chosen)
            if entry is None:
                continue
            pairs.setdefault(pair, (shared, []))[1].append(entry)
            if entry[1] is not None:
                loads[_key(variant)].append(entry[1])
        planned_runs = study.planned_runs(selection, axis)
        for key, entries in loads.items():
            view: Object = {
                "rows": len(entries),
                "question": entries[0].ref.question,
                "study": entries[0].study,
                "state": entries[0].state,
                **load_ranges([_load(entry) for entry in entries]),
            }
            variants[key]["healthy_load"] = {
                **view,
                "text": load_text(view, [entry.state for entry in entries]),
                "runs": runs_view(len(entries), planned_runs[key]),
            }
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
                        for key, value in coordinates[design[pair][0]].items()
                        if key != axis
                    },
                    [
                        entry
                        for point, variant in (
                            (design[pair], claim["variant"]),
                            (before[pair], study.report["baseline"]),
                        )
                        if (entry := member(point, variant, planned)) is not None
                    ],
                )
                for pair in sorted(before.keys() & design.keys())
                if _eligible(coordinates[design[pair][0]], selection, axis=axis)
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
    study: ScreenStudy,
    selection: Mapping[str, Any],
    axis: str | None,
    *,
    question: str | None = None,
) -> Object | None:
    """Put the rows that one boundary holds together, by scale question."""
    from ._screen_study import _key
    from ._view_summary import bottleneck_lines, boundary_name, held_rows_text

    groups: dict[tuple[str, str], Object] = {}
    unnamed = []
    for name, row, coordinates, variant, _ in study.selected_rows(
        selection, axis, baseline=True
    ):
        for found in () if row is None else row.bottlenecks:
            if question is not None and found["question"] != question:
                continue
            boundary = found["boundary"]
            entry = {
                "row": name,
                "variant": variant,
                "variant_key": _key(variant),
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
            read_fraction(entry["boundary"]["limit"]["exact"])
            for entry in group["rows"]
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
