"""Project the measurements and pairings declared in an authored study plan."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from fractions import Fraction
from math import isfinite
from statistics import median
from typing import TYPE_CHECKING, Any, cast

from ._screen_data import Object, Reading
from ._view_summary import _effect_texts

if TYPE_CHECKING:
    from ._screen_study import ScreenStudy
    from .results import Run
    from .study import StudyReport


def plan_readings(run: Run, report: Mapping[str, Any]) -> Object:
    from .study import StudyReport, _levels, _scalar_unit, _scalar_value, measure

    metrics = {claim["metric"] for claim in report.get("claims", {}).values()}
    if "alpha_star" in report.get("metrics", ()):
        metrics.add("alpha_star")
    if not metrics or run.status != "completed":
        return {}
    settings = {
        key: report[key] for key in StudyReport.__annotations__ if key in report
    }
    try:
        values = measure(run, report=cast("StudyReport", settings))
    except ValueError:
        return {}
    levels = _levels(report.get("bw_levels", ()))
    result = {}
    for metric in sorted(metrics):
        value = _scalar_value(values, metric, levels)
        if value is None or isinstance(value, float) and not isfinite(value):
            continue
        unit = _scalar_unit(values, metric)
        item = Reading(Fraction(value), unit).view()
        if type(value) is float:
            item.pop("exact", None)
        if metric.startswith("cost_power."):
            rate = values["cost_power"]["value"]["rate_unit"]
            item["unit"] = f"{'W' if '.power_' in metric else 'cost'} per {rate}"
        horizon = values[metric.partition(".")[0]].get("horizon")
        if horizon is not None:
            item["horizon"] = f"{horizon.amount} {horizon.unit}"
        item["post_hoc"] = values[metric.partition(".")[0]].get("post_hoc", False)
        result[metric] = item
    return result


def _amount(reading: Object) -> Fraction | float:
    return Fraction(reading["exact"]) if "exact" in reading else reading["approx"]


def _eligible(
    coordinates: Mapping[str, Any], selection: Object, *, axis: str | None
) -> bool:
    from ._screen_study import _key

    seeds = selection.get("seeds", ())
    return (not seeds or _key(coordinates.get("seed")) in map(_key, seeds)) and all(
        name == axis or _key(coordinates.get(name)) in map(_key, values)
        for name, values in selection.get("coordinates", {}).items()
    )


def planned_rows(
    study: ScreenStudy, axis: str | None
) -> dict[str, dict[str, list[str]]]:
    from ._screen_study import _key, screen_variant

    coordinates = study.report.get(
        "coordinates", {row.row: row.coordinates for row in study.rows}
    )
    names: dict[str, dict[str, list[str]]] = defaultdict(dict)
    for name in study.expected:
        if name in coordinates:
            row = coordinates[name]
            paired_by = _key({key: value for key, value in row.items() if key != axis})
            variant = _key(screen_variant(name, row, axis))
            names[variant].setdefault(paired_by, []).append(name)
    return names


def _point_reading(
    names: Sequence[str], readings: Mapping[str, Object], metric: str
) -> Object | None:
    """Find a reading for the point, independent of publication order."""
    found = None
    for name in names:
        if (reading := readings.get(name, {}).get(metric)) is not None:
            if found is not None and found != reading:
                return None
            found = reading
    return found


_COMPARISON_MESSAGES = {
    "mixed-weight-kinds": "Compare chance and draw counts separately.",
    "no-planned-pairs": "No rows match the baseline coordinates.",
    "reading-unavailable": "A paired reading is unavailable.",
    "different-units": "Paired readings have different units.",
    "different-horizons": "Paired readings cover different horizons.",
    "different-weight-kinds": "Paired readings use different kinds of weight.",
    "ratio-undefined": "The ratio needs two positive readings.",
    "no-usable-pairs": "No planned pairs have comparable readings.",
    "missing-pairs": "Some planned pairs are unavailable.",
    "one-pair": "One matched pair cannot give a confidence interval.",
    "zero-spread": "Matched ratios have no spread for a confidence interval.",
    "comparison-unavailable": "The paired comparison could not be calculated.",
}


def _comparison_note(cell: Object, reason: str) -> None:
    cell["comparison"] = {"reason": reason, "message": _COMPARISON_MESSAGES[reason]}


def apply_value_ratios(
    study: ScreenStudy,
    variants: dict[str, Object],
    axis: str | None,
    readings: Mapping[str, Object],
) -> None:
    from ._screen_study import _key
    from .metrics.paired import paired_comparison, paired_effect

    if (
        axis is None
        or axis != study.report.get("axis")
        or "baseline" not in study.report
    ):
        return
    names = planned_rows(study, axis)
    baseline_key = _key(study.report["baseline"])
    baseline = names[baseline_key]
    baseline_variant = variants.get(baseline_key)
    for key, variant in variants.items():
        if key == baseline_key:
            continue
        pending = study.running and any(
            rows["ready"] < rows["total"]
            for entry in (variant, baseline_variant)
            if entry is not None
            for rows in (entry["rows"],)
        )
        planned = baseline.keys() & names[key].keys()
        by_kind = variant["values_by_weight_kind"]
        cells = [
            (column, cell, kind)
            for kind, values in by_kind.items()
            for column, cell in values.items()
        ]
        for column, cell in variant["values"].items():
            if all(column not in values for values in by_kind.values()):
                cells.append((column, cell, None))
            elif len(by_kind) > 1 and not pending:
                _comparison_note(cell, "mixed-weight-kinds")
        for column, cell, kind in cells:
            design, before = {}, {}
            reasons = set()
            for pair in sorted(planned):
                left = _point_reading(names[key][pair], readings, column)
                right = _point_reading(baseline[pair], readings, column)
                if (
                    left is None
                    or right is None
                    or left.get("approx") is None
                    or right.get("approx") is None
                ):
                    reasons.add("reading-unavailable")
                elif (
                    left.get("weight_kind") != kind or right.get("weight_kind") != kind
                ):
                    reasons.add("different-weight-kinds")
                elif left["unit"] != right["unit"]:
                    reasons.add("different-units")
                elif left.get("horizon") != right.get("horizon"):
                    reasons.add("different-horizons")
                else:
                    a, b = _amount(left), _amount(right)
                    effect, _ = paired_effect(a, b, "log_ratio")
                    if effect is not None:
                        design[pair], before[pair] = a, b
                    else:
                        reasons.add(
                            "ratio-undefined"
                            if a <= 0 or b <= 0
                            else "comparison-unavailable"
                        )
            if not design:
                if not pending:
                    reason = (
                        "no-planned-pairs"
                        if not planned
                        else next(iter(reasons))
                        if len(reasons) == 1
                        else "no-usable-pairs"
                    )
                    _comparison_note(cell, reason)
                continue
            alpha = study.report.get("significance", 0.05)
            result = paired_comparison(
                design,
                before,
                normalization="log_ratio",
                alpha=alpha,
            )
            estimate = result.get("exact_estimate", result.get("estimate"))
            if estimate is None:
                if not pending:
                    _comparison_note(cell, "comparison-unavailable")
                continue
            used, total = len(design), len(planned)
            ratio, *ends = _ratio_texts(estimate, result, alpha)
            cell.update(
                ratio=_effect_view(estimate),
                effect=f"×{ratio}",
                pairs=dict(used=used, total=total, missing=total - used),
            )
            if (
                used == total
                and result["ci_low"] is not None
                and result["ci_high"] is not None
            ):
                cell["interval"] = {
                    side: _effect_view(result[f"ci_{side}"]) for side in ("low", "high")
                }
                cell["effect"] += f" [{'; '.join(ends)}]"
            elif not pending:
                reason = (
                    "missing-pairs"
                    if used < total
                    else "one-pair"
                    if used == 1
                    else "zero-spread"
                    if result["status"] == "zero spread"
                    else "comparison-unavailable"
                )
                _comparison_note(cell, reason)


def apply_plan_claims(
    study: ScreenStudy,
    variants: dict[str, Object],
    selection: Object,
    axis: str | None,
    readings: dict[str, Object],
) -> Sequence[Object]:
    from ._screen_study import _key
    from .metrics.paired import (
        PairedClaim,
        compare_claims,
        paired_comparison,
        paired_effect,
    )

    report = study.report
    coordinates = report.get(
        "coordinates", {row.row: row.coordinates for row in study.rows}
    )
    names = planned_rows(study, axis)
    ready = {row.row: row for row in study.rows}
    measured = {name: row.plan_readings for name, row in ready.items()}
    if "alpha_star" in report.get("metrics", ()):
        for key, variant in variants.items():
            offered = []
            for point in names[key].values():
                matching = [
                    name
                    for name in point
                    if (row := ready.get(name)) is not None
                    and _eligible(row.coordinates, selection, axis=axis)
                ]
                if (
                    reading := _point_reading(matching, measured, "alpha_star")
                ) is None:
                    continue
                offered.append(reading)
                for name in matching:
                    if "alpha_star" in measured[name]:
                        readings.setdefault(name, {})["alpha_star"] = reading
            if not offered:
                continue
            chosen = dict(selection, question=report["max_scale"], state=[])
            chosen.pop("study", None)
            if "max_scale_study" in report:
                chosen["study"] = report["max_scale_study"]
            # statistics.median also accepts mixtures of floats and fractions.
            median_amount = cast(
                "Callable[[Iterable[Fraction | float]], Fraction | float]", median
            )
            variant["values"]["alpha_star"] = dict(
                value=Reading(Fraction(median_amount(map(_amount, offered)))).view(),
                table_query=dict(
                    snapshot=study.snapshot,
                    table="cases",
                    selection={**chosen, "variants": [variant["key"]]},
                    filters=[dict(key="healthy", op="eq", value=True)],
                ),
            )
    if axis is None or axis != report.get("axis") or not report.get("claims"):
        return ()
    baseline = names[_key(report["baseline"])]
    claims = report["claims"]
    family = report["family"]
    planned_pairs = {}
    pending_families = set()
    for name, claim in claims.items():
        design_rows = names[_key(claim["variant"])]
        planned = baseline.keys() & design_rows.keys()
        pairs = {
            pair: (design_rows[pair], baseline[pair])
            for pair in sorted(planned)
            if _eligible(coordinates[design_rows[pair][0]], selection, axis=axis)
        }
        planned_pairs[name] = len(planned), pairs
        if study.running and any(
            name not in ready
            for points in pairs.values()
            for point in points
            for name in point
        ):
            if family != "per_metric":
                return ()
            pending_families.add(claim["metric"])
    paired_results = {}
    complete = {}
    descriptive = {}
    alpha = report["significance"]
    for name, claim in claims.items():
        metric = claim["metric"]
        if metric in pending_families:
            continue
        total, pairs = planned_pairs[name]
        design, before = {}, {}
        post_hoc = False
        for pair, (current, original) in pairs.items():
            left_value = _point_reading(current, measured, metric)
            right_value = _point_reading(original, measured, metric)
            if (
                left_value is None
                or right_value is None
                or left_value["unit"] != right_value["unit"]
                or left_value.get("horizon") != right_value.get("horizon")
            ):
                continue
            a, b = _amount(left_value), _amount(right_value)
            effect, _ = paired_effect(a, b, claim["normalization"])
            if effect is not None:
                design[pair], before[pair] = a, b
                post_hoc |= left_value["post_hoc"] or right_value["post_hoc"]
        counts = dict(used=len(design), total=total, missing=total - len(design))
        eligible = not post_hoc and counts["missing"] == 0
        complete[name] = PairedClaim(
            metric,
            design if eligible else {},
            before if eligible else {},
            claim["normalization"],
            claim.get("equivalence_margin"),
            str(claim["variant"]),
            str(report["baseline"]),
        )
        paired_results[name] = dict(
            name=name,
            variant=claim["variant"],
            metric=metric,
            pairs=counts,
            post_hoc=post_hoc,
        )
        if design and not eligible:
            descriptive[name] = paired_comparison(
                design,
                before,
                normalization=claim["normalization"],
                alpha=alpha,
            )
    computed = compare_claims(complete, family=family, alpha=alpha)
    for name, result in paired_results.items():
        claim = computed[name]
        result.update(
            {
                key: claim[key]
                for key in (
                    "status",
                    "conclusion",
                    "normalization",
                    "significance",
                    "p_adj",
                    "reason",
                )
                if key in claim
            }
        )
        if result["pairs"]["missing"]:
            result["reason"] = "Some planned pairs are unavailable in this selection."
        if result["post_hoc"]:
            result["reason"] = (
                "The selected reading was not declared in every paired record."
            )
        effect = descriptive.get(name, claim)
        estimate = effect.get("exact_estimate", effect.get("estimate"))
        if estimate is not None and claim["normalization"] != "difference":
            result["ratio"] = _effect_view(estimate)
        elif estimate is not None:
            result["estimate"] = _effect_view(estimate)
        if claim["ci_low"] is not None and claim["ci_high"] is not None:
            result["interval"] = {
                side: _effect_view(claim[f"ci_{side}"]) for side in ("low", "high")
            }
        used, total = result["pairs"]["used"], result["pairs"]["total"]
        effect = ""
        if "ratio" in result:
            effect = f"×{_ratio_texts(estimate, claim, alpha)[0]} · "
        reason = f" ({result['reason']})" if "reason" in result else ""
        result["text"] = (
            f"{effect}{result['conclusion']} · {used} of {total} pairs usable{reason}."
        )
    return list(paired_results.values())


def _ratio_texts(
    estimate: Fraction | float, found: Mapping[str, Any], alpha: float
) -> list[str]:
    """Write a ratio and the ends of its interval, and keep them apart from one."""
    p = None if found.get("equivalence_margin") is not None else found.get("p")
    side = found["t_stat"] if p is not None and p < alpha else None
    ends = [found[f"ci_{name}"] for name in ("low", "high")]
    return _effect_texts([estimate, *(end for end in ends if end is not None)], 1, side)


def _effect_view(value: Fraction | float) -> Object:
    if isinstance(value, Fraction):
        return Reading(value).view()
    return {"approx": value, "unit": None}
