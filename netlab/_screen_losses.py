"""How often and how much the draws of each variant lose, for the Study screen.

``loss_facts`` reads one record into plain JSON data. ``losses_block`` counts the
draws of a variant's seeds as one sample and writes the cells of the table with the
words of the command line.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import TYPE_CHECKING, Any

from ._draws import Draws, cause_key, compare_draws, demand_draws, summarize_draws
from .metrics.cost_rates import middle_value
from .metrics.losses import draw_share, study_losses

if TYPE_CHECKING:
    from ._screen_data import ScreenRow
    from ._screen_study import ScreenStudy
    from .metrics.losses import DrawShare
    from .results import Run

Object = dict[str, Any]

_COLUMNS = {
    "losing": ("Draws losing traffic", "share of all draws"),
    "volume": ("Volume lost", "share of the offered volume"),
    "bandwidth": ("BW@90", "share of the healthy delivery"),
    "area": ("BAC", "share of the healthy delivery"),
}


# One record


def loss_facts(run: Run, report: Mapping[str, Any]) -> list[Object]:
    """What the draws of each placement study lose, and a digest of their demand."""
    from ._view_summary import _LEVEL, limit_text, limit_view

    levels = report.get("bw_levels") or (_LEVEL,)

    def text(value: Fraction | None) -> str | None:
        return None if value is None else str(value)

    found = []
    for outcome in run.values():
        if outcome.type != "placement" or outcome.status != "answered":
            continue
        for study in outcome.static_studies:
            if not study.iterations:
                continue
            facts: Object = {
                "question": outcome.name,
                "study": study.name,
                "state": list(study.judged_cases[0]._study["state"]),
                "draws": study.iterations,
                "seed": study.seed,
                "uncertain": [
                    {
                        "address": scale["address"],
                        "distribution": scale["distribution"],
                        "sigma": str(scale["sigma"]),
                    }
                    for scale in outcome.drawn_scales
                ],
                "demand": demand_draws(outcome, study.judged_cases),
            }
            found.append(facts)
            try:
                losses = study_losses(outcome, study)
            except ValueError as error:
                facts["unavailable"] = str(error)
                continue
            assert losses is not None
            facts["classes"] = [
                {
                    "priority": item.priority,
                    "losing": item.loss_probability.count,
                    "volume": text(item.lost_volume_ratio),
                    "satisfied": {
                        str(level): text(item.satisfied_at(level)) for level in levels
                    },
                    "bandwidth": None
                    if item.bandwidth is None
                    else text(Fraction(item.bandwidth.bw_at(_LEVEL))),
                    "area": text(item.area),
                }
                for item in losses.classes
            ]
            facts["limits"] = [
                {
                    "text": limit_text(limit_view(item)),
                    "broken": item.violation_rate.count,
                    # A limit of the utilization belongs to the links of all traffic.
                    "priorities": [
                        chosen.priority
                        for chosen in losses.classes
                        if item.demands is None
                        or not set(item.demands).isdisjoint(chosen.demands)
                    ],
                }
                for item in losses.limits
            ]
    return found


# Several records


def _chosen(row: ScreenRow | None, selection: Mapping[str, Any]) -> Object | None:
    found = [
        facts
        for facts in (() if row is None else row.draw_losses)
        if all(
            facts[key] == selection[key]
            for key in ("question", "study", "state")
            if key in selection
        )
    ]
    return found[0] if len(found) == 1 else None


def _draws(row: ScreenRow, facts: Object) -> Draws:
    drawn = [
        entry
        for entry in row.observations
        if entry.weight
        and (entry.ref.question, entry.study, entry.state)
        == (facts["question"], facts["study"], facts["state"])
    ]
    return Draws(
        facts["draws"],
        facts["demand"],
        tuple(
            key
            for entry in drawn
            for key in [cause_key(entry.causes)] * int(entry.weight)
        ),
    )


def _share_cell(share: DrawShare, significance: float | None) -> Object:
    from ._view_summary import share_parts, share_view

    value = share_view(share)
    text, interval = share_parts(value, significance)
    return {"value": value, "text": text, "note": interval}


def _median_cell(values: Sequence[str | None], *, percent: bool) -> Object:
    from ._view_summary import _percents, _shares
    from .views import _exact

    known = [Fraction(value) for value in values if value is not None]
    if not known:
        return {"value": None, "text": "none", "note": "nothing offered"}
    middle = Fraction(middle_value(known))
    (text,) = _percents([middle]) if percent else _shares([middle])
    note = None if len(known) == len(values) else f"{len(known)} of {len(values)} seeds"
    return {"value": _exact(middle), "text": text, "note": note}


def _cells(found: Sequence[Object], at: int, significance: float | None) -> Object:
    rows = [facts["classes"][at] for facts in found]
    losing = draw_share(
        sum(row["losing"] for row in rows),
        sum(facts["draws"] for facts in found),
        significance,
    )
    cells = {
        "losing": _share_cell(losing, significance),
        "volume": _median_cell([row["volume"] for row in rows], percent=True),
    }
    for level in rows[0]["satisfied"]:
        cells[f"satisfied:{level}"] = _median_cell(
            [row["satisfied"].get(level) for row in rows], percent=True
        )
    # The other columns of the screen give these two for all demands.
    if rows[0]["priority"] is not None:
        for name in ("bandwidth", "area"):
            values = [row[name] for row in rows]
            if any(value is not None for value in values):
                cells[name] = _median_cell(values, percent=False)
    return cells


def _unpooled(found: Sequence[Object], points: Sequence[Object]) -> str | None:
    """Why the draws of these rows are not one sample, if they are not."""
    if reason := next((f["unavailable"] for f in found if "unavailable" in f), None):
        return reason
    for name in {key for point in points for key in point}:
        if len({str(point.get(name)) for point in points}) > 1:
            return f"choose one value of {name}"
    if len({facts["seed"] for facts in found}) < len(found):
        return "several rows repeat one seed"
    if len({str([c["priority"] for c in f["classes"]]) for f in found}) > 1:
        return "the rows have different priorities"
    return None


def losses_block(
    study: ScreenStudy, selection: Mapping[str, Any], axis: str | None
) -> Object | None:
    """The shares of draws of each variant, or None if the question has no draws."""
    from ._screen_study import _key, variant_label
    from ._view_summary import level_text

    significance = study.report.get("significance")
    variants: dict[str, Any] = {}
    rows: dict[str, list[tuple[Object, ScreenRow, Object]]] = defaultdict(list)
    for _, row, coordinates, variant, _ in study.selected_rows(
        selection, axis, baseline=True
    ):
        if (facts := _chosen(row, selection)) is None:
            continue
        assert row is not None
        variants.setdefault(_key(variant), variant)
        other = {
            key: value
            for key, value in coordinates.items()
            if axis is not None and key != axis
        }
        rows[_key(variant)].append((other, row, facts))
    if not rows:
        return None

    lines, priorities = [], {}
    limits: dict[str, list[int | None]] = {}
    levels: dict[str, None] = {}
    for key, entries in rows.items():
        found = [facts for _, _, facts in entries]
        line: Object = {"variant": variants[key], "label": variant_label(variants[key])}
        lines.append(line)
        points = [
            {name: value for name, value in other.items() if name != "seed"}
            for other, _, _ in entries
        ]
        if reason := _unpooled(found, points):
            line["reason"] = reason
            continue
        line["draws"] = sum(facts["draws"] for facts in found)
        line["classes"] = []
        for at, item in enumerate(found[0]["classes"]):
            priorities.setdefault(_key(item["priority"]), item["priority"])
            levels.update(dict.fromkeys(item["satisfied"]))
            line["classes"].append(
                {
                    "priority": item["priority"],
                    "cells": _cells(found, at, significance),
                }
            )
        line["limits"] = {}
        for at, item in enumerate(found[0]["limits"]):
            touched = limits.setdefault(item["text"], [])
            touched.extend(p for p in item["priorities"] if p not in touched)
            line["limits"][item["text"]] = _share_cell(
                draw_share(
                    sum(facts["limits"][at]["broken"] for facts in found),
                    line["draws"],
                    significance,
                ),
                significance,
            )
    columns = {
        **{key: _COLUMNS[key] for key in ("losing", "volume")},
        **{
            f"satisfied:{level}": (
                "Demand satisfied",
                f"at least, in {level_text(float(level))} of draws with positive demand",
            )
            for level in levels
        },
        **{key: _COLUMNS[key] for key in ("bandwidth", "area")},
    }
    return {
        "label": "How often and how much does the network lose?",
        "notes": _notes(study, axis, variants, rows, lines, significance),
        "priorities": list(priorities.values()),
        "columns": [
            {"key": key, "label": label, "note": note}
            for key, (label, note) in columns.items()
        ],
        "limits": [
            {"text": text, "priorities": touched} for text, touched in limits.items()
        ],
        "rows": lines,
    }


def _uncertain(rows: Sequence[Sequence[Object]]) -> str | None:
    """Which demand the rows draw. Rows that differ only in sigma are named once."""
    from ._view_summary import _number, drawn_text

    alike = {
        tuple((s["address"], s["distribution"]) for s in scales) for scales in rows
    }
    if len(alike) > 1:
        texts = (
            drawn_text([{**s, "sigma": Fraction(s["sigma"])} for s in scales])
            for scales in rows
        )
        return " or ".join(dict.fromkeys(text or "none" for text in texts))
    # The records with the same values of sigma form one part.
    kinds: dict[tuple, list[str]] = defaultdict(list)
    for scales in zip(*rows, strict=True):
        sigmas = sorted({Fraction(scale["sigma"]) for scale in scales})
        kinds[scales[0]["distribution"], *sigmas].append(scales[0]["address"])
    return (
        "; ".join(
            f"{', '.join(names) if len(names) <= 3 else f'{len(names)} records'} "
            f"{distribution}, sigma {', '.join(map(_number, sigmas))}"
            for (distribution, *sigmas), names in kinds.items()
        )
        or None
    )


def draws_vary(study: ScreenStudy, selection: Mapping[str, Any], axis: str | None):
    """Whether the selected cases draw demand, and whether they draw failures too."""
    found = [
        facts
        for _, row, *_ in study.selected_rows(selection, axis, baseline=True)
        if (facts := _chosen(row, selection)) is not None and facts["uncertain"]
    ]
    return bool(found), any(facts["study"] is not None for facts in found)


def _notes(
    study: ScreenStudy,
    axis: str | None,
    variants: Mapping[str, Any],
    rows: Mapping[str, Sequence[tuple[Object, ScreenRow, Object]]],
    lines: Sequence[Object],
    significance: float | None,
) -> list[str]:
    from ._draws import DrawDifference
    from ._screen_study import _key
    from ._view_summary import confidence_text

    notes = []
    if text := _uncertain(
        [facts["uncertain"] for r in rows.values() for *_, facts in r]
    ):
        notes.append(f"Uncertain demand: {text}")
    counts = {line["draws"] for line in lines if "draws" in line}
    if len(counts) == 1:
        notes.append(f"{counts.pop()} draws")
    if significance is not None:
        notes.append(f"{confidence_text(significance)} intervals")
    base = next((key for key in rows if study.is_baseline(variants[key])), None)
    if base is None:
        return notes
    pairs: list[tuple[Object, list[Any], DrawDifference | None]] = []
    for key, entries in rows.items():
        for other, row, facts in entries if key != base else ():
            same = [
                (first, before)
                for point, first, before in rows[base]
                if _key(point) == _key(other)
            ]
            if len(same) == 1:
                difference = compare_draws(_draws(*same[0]), _draws(row, facts))
                pairs.append((other, [variants[base], variants[key]], difference))
    compared = summarize_draws(pairs)
    if compared is not None and compared["examples"]:
        notes.append(compared["text"][0].upper() + compared["text"][1:])
    return notes
