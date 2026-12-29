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

from netlab_model import fraction_text, read_fraction

from ._draws import Draws, compare_draws, demand_draws, failure_draws, summarize_draws
from ._planned import _UnavailableDemand
from ._screen_data import ScreenReason, runs_view
from .metrics.distributions import common_points, middle_value
from .metrics.losses import DrawShare, draw_share, study_losses

if TYPE_CHECKING:
    from ._screen_data import ScreenRow
    from ._screen_study import ScreenStudy, StudyPoints
    from .metrics.losses import EventShare
    from .results import Run

Object = dict[str, Any]

_COLUMNS = {
    "losing": ("Draws losing traffic", "share of all draws"),
    "volume": ("Volume lost", "share of the offered volume"),
    "bandwidth": (
        "BW@90",
        "of the delivery without failures at least, in 90% of draws",
    ),
    "area": ("BAC", "mean share of the delivery without failures over the draws"),
}


# One record


def _count(share: EventShare) -> int:
    assert isinstance(share, DrawShare)
    return share.count


def _limit_key(view: Object) -> str:
    """A limit by its field, its exact thresholds and what it selects."""
    from ._screen_study import _key

    return _key(
        [view[name] for name in ("bound", "limit", "demands", "delay_percentile")]
    )


def loss_facts(run: Run, report: Mapping[str, Any]) -> list[Object]:
    """What the draws of each placement study lose, and a digest of their demand."""
    from ._view_summary import _LEVEL, limit_text, limit_view

    levels = report.get("bw_levels") or (_LEVEL,)

    def text(value: Fraction | None) -> str | None:
        return None if value is None else fraction_text(value)

    found = []
    for outcome in run.values():
        if outcome.type != "placement" or outcome.status != "answered":
            continue
        for study in outcome.static_studies:
            if not study.iterations or not study.judged_cases:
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
                        "sigma": fraction_text(scale["sigma"]),
                    }
                    for scale in outcome.drawn_scales
                ],
            }
            found.append(facts)
            try:
                facts["demand"] = demand_draws(outcome, study.judged_cases)
            except _UnavailableDemand as error:
                facts["demand_reason"] = str(error)
            try:
                losses = study_losses(outcome, study)
            except ValueError as error:
                facts["unavailable"] = str(error)
                continue
            if losses is None:
                facts["unavailable"] = "The study has no weighted cases"
                continue
            facts["classes"] = [
                {
                    "priority": item.priority,
                    "losing": _count(item.loss_probability),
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
                    # Records can judge their draws by other limits, or for other demands.
                    "key": _limit_key(limit),
                    "text": limit_text(limit),
                    "broken": _count(item.violation_rate),
                    # A limit of the utilization belongs to the links of all traffic.
                    "priorities": [
                        chosen.priority
                        for chosen in losses.classes
                        if item.demands is None
                        or not set(item.demands).isdisjoint(chosen.demands)
                    ],
                }
                for item in losses.limits
                for limit in [
                    limit_view(item.limit, item.unit, losses.delay_percentile)
                ]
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


def _draws(row: ScreenRow, facts: Object) -> Draws | None:
    if "demand" not in facts:
        return None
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
            for key in failure_draws(entry.causes, entry.cause_weights)
        ),
    )


def _share_cell(share: DrawShare, significance: float | None) -> Object:
    from ._view_summary import share_parts, share_view

    value = share_view(share)
    text, interval = share_parts(value, significance)
    return {"value": value, "text": text, "note": interval}


def _median_cells(
    groups: Sequence[tuple[Object, dict[str, Fraction], int]],
    column: str,
    points: StudyPoints,
) -> None:
    """Compare the same points within a priority, leaving pooled draw counts intact."""
    from ._view_summary import _percents, _shares
    from .views import _exact

    shared = common_points(values for _, values, _ in groups)
    for cells, values, planned in groups:
        if not values:
            if column not in ("bandwidth", "area"):
                cells[column] = dict(value=None, text="none", note="nothing offered")
        elif not shared:
            cells[column] = dict(value=None, text="none", note="no common points")
        else:
            middle = Fraction(middle_value([values[p] for p in shared]))
            show = _shares if column in ("bandwidth", "area") else _percents
            (text,) = show([middle])
            cells[column] = dict(
                value=_exact(middle),
                text=text,
                note=points.note(len(shared)),
                runs=runs_view(len(shared), planned),
            )


def _unpooled(found: Sequence[Object], points: Sequence[Object]) -> ScreenReason | None:
    """Why the draws of these rows are not one sample, if they are not."""
    if reason := next((f["unavailable"] for f in found if "unavailable" in f), None):
        return {"reason": reason, "state": "Not available", "message": reason}
    for name in {key for point in points for key in point}:
        if len({str(point.get(name)) for point in points}) > 1:
            return {
                "reason": f"choose one value of {name}",
                "state": "Choose a coordinate",
                "message": f"Choose one value of {name} to combine the draws.",
            }
    if len({facts["seed"] for facts in found}) < len(found):
        return {
            "reason": "several rows repeat one seed",
            "state": "Repeated seed",
            "message": "Several rows repeat one seed.",
        }
    if len({str([c["priority"] for c in f["classes"]]) for f in found}) > 1:
        return {
            "reason": "the rows have different priorities",
            "state": "Different priorities",
            "message": "The rows have different priorities.",
        }
    return None


def losses_block(
    study: ScreenStudy,
    selection: Mapping[str, Any],
    axis: str | None,
    points: StudyPoints,
) -> Object | None:
    """The shares of draws of each variant, or None if the question has no draws."""
    from ._screen_study import _key
    from ._view_summary import level_text

    significance = study.report.get("significance")
    planned = study.planned_runs(selection, axis)
    called = study.variant_names(axis)
    variants: dict[str, Any] = {}
    rows: dict[str, list[tuple[Object, ScreenRow, Object]]] = defaultdict(list)
    for _, row, coordinates, variant, _ in study.selected_rows(
        selection, axis, baseline=True
    ):
        other = study.shared(coordinates, axis)
        if (facts := _chosen(row, selection)) is None:
            continue
        assert row is not None
        variants.setdefault(_key(variant), variant)
        rows[_key(variant)].append((other, row, facts))
    if not rows:
        return None

    lines, priorities = [], {}
    limits: dict[str, Object] = {}
    levels: dict[str, None] = {}
    columns_by_priority: dict[
        tuple[int | None, str], list[tuple[Object, dict[str, Fraction], int]]
    ] = defaultdict(list)
    for key, entries in rows.items():
        found = [facts for _, _, facts in entries]
        line: Object = {"variant": variants[key], "label": called[key]}
        lines.append(line)
        off_seed = [
            {name: value for name, value in other.items() if name != "seed"}
            for other, _, _ in entries
        ]
        if reason := _unpooled(found, off_seed):
            line.update(reason)
            continue
        line["draws"] = sum(facts["draws"] for facts in found)
        line["runs"] = runs_view(len(found), planned[key])
        line["classes"] = []
        for at, item in enumerate(found[0]["classes"]):
            priorities.setdefault(_key(item["priority"]), item["priority"])
            levels.update(dict.fromkeys(item["satisfied"]))
            priority = item["priority"]
            samples = {_key(point): facts["classes"][at] for point, _, facts in entries}
            losing = draw_share(
                sum(facts["classes"][at]["losing"] for facts in found),
                line["draws"],
                significance,
            )
            cells = {
                "losing": {**_share_cell(losing, significance), "runs": line["runs"]}
            }
            line["classes"].append({"priority": priority, "cells": cells})
            names = ["volume", *(f"satisfied:{level}" for level in item["satisfied"])]
            if priority is not None:
                names.extend(("bandwidth", "area"))
            for name in names:
                readings = {}
                for point, row in samples.items():
                    value = (
                        row["satisfied"].get(name.removeprefix("satisfied:"))
                        if name.startswith("satisfied:")
                        else row[name]
                    )
                    if value is not None:
                        readings[point] = read_fraction(value)
                columns_by_priority[priority, name].append(
                    (cells, readings, planned[key])
                )
        line["limits"] = {}
        judged: dict[str, tuple[int, int, int]] = {}
        for facts in found:
            for item in facts["limits"]:
                name = item["key"]
                column = limits.setdefault(
                    name,
                    {
                        "key": name,
                        "text": item["text"],
                        "priorities": [],
                        "over": "together",
                    },
                )
                touched = column["priorities"]
                touched.extend(p for p in item["priorities"] if p not in touched)
                broken, draws, used = judged.get(name, (0, 0, 0))
                judged[name] = (
                    broken + item["broken"],
                    draws + facts["draws"],
                    used + 1,
                )
        for name, (broken, draws, used) in judged.items():
            cell = _share_cell(draw_share(broken, draws, significance), significance)
            cell["runs"] = runs_view(used, planned[key])
            if draws < line["draws"]:
                few = f"{draws} of {line['draws']} draws have this limit"
                cell["note"] = " · ".join(filter(None, (cell["note"], few)))
            line["limits"][name] = cell
    for (_, column), groups in columns_by_priority.items():
        _median_cells(groups, column, points)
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
    from ._view_summary import confidence_text

    counts = {line["draws"] for line in lines if "draws" in line}
    draws = next(iter(counts)) if len(counts) == 1 else None
    level = (
        confidence_text(significance) if significance is not None and counts else None
    )
    sample = [f"{draws} draws"] if draws is not None else []
    if level is not None:
        sample.append(f"{level} intervals")
    return {
        "label": "How often and how much does the network lose?",
        **_notes(study, variants, rows, sample),
        "sample": {"draws": draws, "confidence": level},
        "priorities": list(priorities.values()),
        "columns": [
            {
                "key": key,
                "label": label,
                "note": note,
                # The draws add up over the points, and the other numbers do not.
                "over": "together" if key == "losing" else "median",
            }
            for key, (label, note) in columns.items()
        ],
        "limits": list(limits.values()),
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
            drawn_text([{**s, "sigma": read_fraction(s["sigma"])} for s in scales])
            for scales in rows
        )
        return " or ".join(dict.fromkeys(text or "none" for text in texts))
    # The records with the same values of sigma form one part.
    kinds: dict[tuple, list[str]] = defaultdict(list)
    for scales in zip(*rows, strict=True):
        sigmas = sorted({read_fraction(scale["sigma"]) for scale in scales})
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
    variants: Mapping[str, Any],
    rows: Mapping[str, Sequence[tuple[Object, ScreenRow, Object]]],
    sample: Sequence[str],
) -> Object:
    from ._draws import DrawDifference
    from ._screen_study import _key

    explanations = list(
        dict.fromkeys(
            f"The offered demand is unknown: {facts['demand_reason']}"
            for entries in rows.values()
            for _, _, facts in entries
            if "demand_reason" in facts
        )
    )
    findings = []
    if text := _uncertain(
        [facts["uncertain"] for r in rows.values() for *_, facts in r]
    ):
        findings.append(f"Uncertain demand: {text}")
    notes = [*explanations, *findings, *sample]
    base = next((key for key in rows if study.is_baseline(variants[key])), None)
    if base is None:
        return {"notes": notes, "explanations": explanations, "findings": findings}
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
        comparison = compared["text"][0].upper() + compared["text"][1:]
        notes.append(comparison)
        findings.append(comparison)
    return {"notes": notes, "explanations": explanations, "findings": findings}
