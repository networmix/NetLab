"""Project the measurements and pairings declared in an authored study plan."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from fractions import Fraction
from math import isfinite
from statistics import median
from typing import TYPE_CHECKING, Any, cast

from ._screen_data import Object, Reading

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


def planned_rows(study: ScreenStudy, axis: str | None) -> dict[str, dict[str, str]]:
    from ._screen_study import _key, screen_variant

    coordinates = study.report.get(
        "coordinates", {row.row: row.coordinates for row in study.rows}
    )
    names: dict[str, dict[str, str]] = defaultdict(dict)
    for name in study.expected:
        if name in coordinates:
            row = coordinates[name]
            paired_by = _key({key: value for key, value in row.items() if key != axis})
            names[_key(screen_variant(name, row, axis))][paired_by] = name
    return names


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
    for key, variant in variants.items():
        if key == baseline_key:
            continue
        planned = baseline.keys() & names[key].keys()
        by_kind = variant["values_by_weight_kind"]
        cells = [
            (column, cell, kind)
            for kind, values in by_kind.items()
            for column, cell in values.items()
        ] + [
            (column, cell, None)
            for column, cell in variant["values"].items()
            if all(column not in values for values in by_kind.values())
        ]
        for column, cell, kind in cells:
            design, before = {}, {}
            for pair in sorted(planned):
                left = readings.get(names[key][pair], {}).get(column)
                right = readings.get(baseline[pair], {}).get(column)
                if (
                    left is None
                    or right is None
                    or left.get("approx") is None
                    or right.get("approx") is None
                    or left["unit"] != right["unit"]
                    or left.get("weight_kind") != kind
                    or right.get("weight_kind") != kind
                ):
                    continue
                a, b = _amount(left), _amount(right)
                effect, _ = paired_effect(a, b, "log_ratio")
                if effect is not None:
                    design[pair], before[pair] = a, b
            if not design:
                continue
            result = paired_comparison(
                design,
                before,
                normalization="log_ratio",
                alpha=study.report.get("significance", 0.05),
            )
            estimate = result.get("exact_estimate", result.get("estimate"))
            if estimate is None:
                continue
            used, total = len(design), len(planned)
            cell.update(
                ratio=_effect_view(estimate),
                pairs=dict(
                    used=used,
                    total=total,
                    missing=total - used,
                ),
            )
            if (
                used == total
                and result["ci_low"] is not None
                and result["ci_high"] is not None
            ):
                cell["interval"] = {
                    side: _effect_view(result[f"ci_{side}"]) for side in ("low", "high")
                }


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
    if "alpha_star" in report.get("metrics", ()):
        for key, variant in variants.items():
            offered = {
                name: row.plan_readings["alpha_star"]
                for name in names[key].values()
                if (row := ready.get(name)) is not None
                and _eligible(row.coordinates, selection, axis=axis)
                and "alpha_star" in row.plan_readings
            }
            if not offered:
                continue
            for name, value in offered.items():
                readings.setdefault(name, {})["alpha_star"] = value
            chosen = dict(selection, question=report["max_scale"], state=[])
            chosen.pop("study", None)
            if "max_scale_study" in report:
                chosen["study"] = report["max_scale_study"]
            # statistics.median also accepts mixtures of floats and fractions.
            median_amount = cast(
                "Callable[[Iterable[Fraction | float]], Fraction | float]", median
            )
            variant["values"]["alpha_star"] = dict(
                value=Reading(
                    Fraction(median_amount(map(_amount, offered.values())))
                ).view(),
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
    paired_results = {}
    complete = {}
    descriptive = {}
    alpha = report["significance"]
    for name, claim in report["claims"].items():
        key = _key(claim["variant"])
        metric = claim["metric"]
        planned = baseline.keys() & names[key].keys()
        design, before = {}, {}
        post_hoc = False
        for pair in sorted(planned):
            current, original = names[key][pair], baseline[pair]
            if not _eligible(coordinates[current], selection, axis=axis):
                continue
            left, right = ready.get(current), ready.get(original)
            if left is None or right is None:
                continue
            left_value, right_value = (
                left.plan_readings.get(metric),
                right.plan_readings.get(metric),
            )
            if (
                left_value is None
                or right_value is None
                or left_value["unit"] != right_value["unit"]
            ):
                continue
            a, b = _amount(left_value), _amount(right_value)
            effect, _ = paired_effect(a, b, claim["normalization"])
            if effect is not None:
                design[pair], before[pair] = a, b
                post_hoc |= left_value["post_hoc"] or right_value["post_hoc"]
        counts = dict(
            used=len(design), total=len(planned), missing=len(planned) - len(design)
        )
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
    computed = compare_claims(complete, family=report["family"], alpha=alpha)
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
        effect = f"×{result['ratio']['approx']:.4g} · " if "ratio" in result else ""
        reason = f" ({result['reason']})" if "reason" in result else ""
        result["text"] = (
            f"{effect}{result['conclusion']} · {used} of {total} pairs usable{reason}."
        )
    return list(paired_results.values())


def _effect_view(value: Fraction | float) -> Object:
    if isinstance(value, Fraction):
        return Reading(value).view()
    return {"approx": value, "unit": None}
