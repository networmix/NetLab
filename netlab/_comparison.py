"""Set the variants of a study side by side, metric by metric."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from .metrics.catalog import metric as metric_facts
from .metrics.distributions import common_points, middle_value

if TYPE_CHECKING:
    from .jobs import ModelJob
    from .metrics.paired import Normalization, SeedValue

_Pairs = Sequence[tuple[str, str]]

_ESTIMATE = ("estimate", "exact_estimate")
_TEST = ("ci_low", "ci_high", "p")


def _effect(
    name: str,
    pairs: _Pairs,
    values: Mapping[str, SeedValue],
    normalization: Normalization,
    significance: float | None,
    *,
    declared: bool,
) -> dict[str, Any]:
    """Estimate the effect of one variant on the baseline over its usable pairs.

    Only an effect ``declared`` before the run, with every planned pair, has an
    interval and a p-value.
    """
    from .metrics.paired import paired_comparison, paired_effect

    design, baseline, reasons = {}, {}, []
    for before, after in pairs:
        effect, unusable = paired_effect(
            values[after],
            values[before],
            normalization,
            design_label=after,
            baseline_label=before,
        )
        if effect is None:
            reasons.append(
                {
                    "baseline": before,
                    "variant": after,
                    "reason": "; ".join(item.message for item in unusable),
                }
            )
        else:
            design[after], baseline[after] = values[after], values[before]
    result: dict[str, Any] = {
        "metric": name,
        "normalization": normalization,
        "pairs": {"usable": len(design), "planned": len(pairs)},
        "unusable": tuple(reasons),
        "significance": significance,
        **dict.fromkeys((*_ESTIMATE, *_TEST)),
    }
    if design:
        # The estimate does not depend on the level of the interval.
        found = paired_comparison(
            design,
            baseline,
            normalization=normalization,
            alpha=0.5 if significance is None else significance,
        )
        tested = declared and significance is not None and not reasons
        result.update(
            {
                field: found[field]
                for field in (*_ESTIMATE, *(_TEST if tested else ()))
                if field in found
            }
        )
    return result


def _lists_cases(readings: Mapping[str, dict], plan: Sequence[ModelJob]) -> bool:
    """Whether the loss shares are exact chances of cases and not counts of draws."""
    found = [readings[job.row]["draw_losses"].get("value") for job in plan]
    known = {value["losses"].basis for value in found if value is not None}
    return known == {"cases"}


def compared_metrics(
    plan: Sequence[ModelJob],
    keys: Mapping[str, tuple],
    pairs: _Pairs,
    readings: Mapping[str, dict],
    scalars: Sequence[str],
    levels: dict[str, float],
    baseline: tuple[type, Any],
    significance: float | None,
    declared: Mapping[tuple[str, tuple[type, Any]], tuple[str, Normalization]],
    *,
    formal: bool,
) -> tuple[dict[str, Any], ...]:
    """Give each metric with the median and the points of every variant.

    ``declared`` names the claim of a metric and variant, with its normalization.
    Every other effect is ``post_hoc``, and all are if the comparison is not
    ``formal``, that is, declared before the run.
    """
    from .metrics.paired import Unavailable
    from .study import _reading_unit, _scalar, _scalar_value

    groups: dict[tuple[type, Any], list[ModelJob]] = {baseline: []}
    for job in plan:
        groups.setdefault(keys[job.row][0], []).append(job)
    paired: dict[tuple[type, Any], list[tuple[str, str]]] = defaultdict(list)
    for before, after in pairs:
        paired[keys[after][0]].append((before, after))

    result = []
    for name in scalars:
        facts = metric_facts(name)
        kind = name.partition(".")[0]
        units, horizons = {}, {}
        for job in plan:
            reading = readings[job.row]
            if (unit := _reading_unit(reading, name)) is not None:
                units[unit] = None
            if (horizon := reading[kind].get("horizon")) is not None:
                horizons[horizon] = None
        # The numbers of rows with different units or horizons do not compare.
        comparable = len(units) < 2 and len(horizons) < 2
        late = any(readings[job.row][kind].get("post_hoc", False) for job in plan)
        amounts = {
            job.row: _scalar_value(readings[job.row], name, levels) for job in plan
        }
        values = {
            job.row: _scalar(readings[job.row], name, levels, job.row, job.coordinates)
            for job in plan
        }
        shared = (
            common_points(
                (keys[job.row][1] for job in jobs if amounts[job.row] is not None)
                for jobs in groups.values()
            )
            if comparable
            else set()
        )
        label = facts.label
        if kind == "draw_losses" and _lists_cases(readings, plan):
            label = label.replace("draw", "case")
        variants = []
        for variant, jobs in groups.items():
            points, used = [], []
            for job in jobs:
                amount, value = amounts[job.row], values[job.row]
                included = amount is not None and keys[job.row][1] in shared
                if included:
                    used.append(amount)
                points.append(
                    {
                        "row": job.row,
                        "coordinates": dict(job.coordinates),
                        "value": amount,
                        "included": included,
                        **(
                            {"reason": value.reason}
                            if isinstance(value, Unavailable)
                            else {}
                        ),
                    }
                )
            middle = middle_value(used) if used else None
            entry = {
                "variant": variant[1],
                "baseline": variant == baseline,
                "median": middle,
                "points": tuple(points),
            }
            if variant != baseline and comparable:
                claim, normalization = declared.get(
                    (name, variant), (None, facts.normalization)
                )
                post_hoc = claim is None or late or not formal
                entry["effect"] = {
                    **_effect(
                        name,
                        paired[variant],
                        values,
                        normalization,
                        significance,
                        declared=not post_hoc,
                    ),
                    "claim": claim,
                    "post_hoc": post_hoc,
                }
            variants.append(entry)
        result.append(
            {
                "metric": name,
                "label": label,
                "better": facts.better,
                "units": tuple(units),
                "horizons": tuple(horizons),
                "post_hoc": late,
                "common_points": len(shared),
                "variants": tuple(variants),
            }
        )
    return tuple(result)
