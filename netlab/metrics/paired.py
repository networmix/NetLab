"""Paired Student inference, equivalence, and predeclared Holm families."""

from __future__ import annotations

import math
import numbers
from collections import defaultdict
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, TypeGuard, TypeVar

import numpy as np
from scipy import stats

K = TypeVar("K", bound=Hashable)
Normalization = Literal["ratio", "log_ratio", "difference"]
ZERO_SPREAD_RTOL = 1e-9
PAIRED_COMPARISON_VERSION = "2"


@dataclass(frozen=True)
class Unavailable:
    """A seed's reading that exists in its row but has no value, and why."""

    reason: str


# A seed's value: a number, a reading without a value, or no reading (None).
SeedValue = float | Unavailable | None


def _real(value: object) -> TypeGuard[numbers.Real]:
    """A real number: Python's, or a NumPy integer or float.

    A boolean is not one, nor is a NumPy duration or date: ``timedelta64``
    counts in its own unit, so 1 ns and 1000 ps would read as 1 and 1000.
    """
    if isinstance(value, np.generic):
        return value.dtype.kind in "iuf"
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


def _student(
    values: np.ndarray,
    center: float,
    alpha: float,
    margin: float | None,
    *,
    log_ratio: bool = False,
    input_magnitude: float = 0.0,
) -> dict[str, Any]:
    """One paired Student test, optionally with two one-sided margin tests."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one")
    if margin is not None and (not math.isfinite(margin) or margin <= 0):
        raise ValueError("equivalence margin must be positive and finite")
    n = len(values)
    assumptions = "paired log-ratios" if log_ratio else "paired differences"
    result: dict[str, Any] = dict(
        n=n,
        mean_diff=None,
        t_stat=None,
        p=None,
        ci_low=None,
        ci_high=None,
        status="not established",
        equivalence_p=None,
        equivalence_t=None,
        assumption=f"Paired Student inference at n={n} assumes normality of {assumptions}.",
    )
    if not n or not np.isfinite(values).all() or (log_ratio and np.any(values <= 0)):
        return result

    # Scale the operands and the reported values together before applying the
    # tolerance. Ratios have their own dimensionless scale.
    value_magnitude = float(np.max(np.abs(values)))
    operand_magnitude = input_magnitude or value_magnitude
    magnitude = max(value_magnitude, operand_magnitude)
    relative = values / magnitude if magnitude else values
    reference = float(relative.mean())
    limit = ZERO_SPREAD_RTOL * max(
        abs(reference), operand_magnitude / magnitude if magnitude else 0.0
    )
    spread_is_zero = bool(np.all(np.abs(relative - reference) <= limit))

    differences = np.log(values) if log_ratio else values - center
    scale = float(np.max(np.abs(differences)))
    scaled = differences / scale if scale else differences
    mean_scaled = float(scaled.mean())
    result["mean_diff"] = mean_scaled * scale
    if n < 2:
        return result
    if spread_is_zero:
        result["status"] = "zero spread"
        return result

    se_scaled = float(scaled.std(ddof=1)) / math.sqrt(n)
    t = mean_scaled / se_scaled
    half_width = float(stats.t.ppf(1 - alpha / 2, df=n - 1)) * se_scaled
    result.update(
        t_stat=t,
        p=float(2 * stats.t.sf(abs(t), df=n - 1)),
        ci_low=(mean_scaled - half_width) * scale,
        ci_high=(mean_scaled + half_width) * scale,
        status="tested",
    )
    if margin is not None:
        lower, upper = -margin, margin
        if log_ratio:
            upper = math.log1p(margin)
            lower = -upper
        elif center == 1:
            lower = -margin / (1 + margin)
        t_low = (mean_scaled - lower / scale) / se_scaled
        t_high = (upper / scale - mean_scaled) / se_scaled
        result["equivalence_t"] = min(t_low, t_high)
        result["equivalence_p"] = float(stats.t.sf(result["equivalence_t"], df=n - 1))
    return result


def holm_adjust(p_values: Sequence[tuple[K, float | None]]) -> dict[K, float | None]:
    """Adjust known p-values without shrinking the declared family."""
    if len({key for key, _ in p_values}) != len(p_values):
        raise ValueError("Holm test identifiers must be unique")
    valid = [(key, p) for key, p in p_values if p is not None]
    if any(not 0 <= p <= 1 for _, p in valid):
        raise ValueError("p-values must be between zero and one")
    result: dict[K, float | None] = dict.fromkeys(key for key, _ in p_values)
    previous = 0.0
    for index, (key, p) in enumerate(sorted(valid, key=lambda x: x[1])):
        previous = max(previous, min(1.0, (len(p_values) - index) * p))
        result[key] = previous
    return result


def normalize_pair(
    design: SeedValue, baseline: SeedValue, normalization: Normalization
) -> float | None:
    if normalization not in ("ratio", "log_ratio", "difference"):
        raise ValueError(f"Unknown paired normalization: {normalization}")
    if not _real(design) or not _real(baseline):
        return None
    design, baseline = float(design), float(baseline)
    if not math.isfinite(design) or not math.isfinite(baseline):
        return None
    if normalization == "log_ratio":
        result = design / baseline if design > 0 and baseline > 0 else None
        return (
            result
            if result is not None and math.isfinite(result) and result > 0
            else None
        )
    if normalization == "ratio":
        result = design / baseline if baseline else None
    else:
        result = design - baseline
    return result if result is not None and math.isfinite(result) else None


def paired_normalized(
    values: np.ndarray,
    normalization: Normalization,
    *,
    alpha: float,
    margin: float | None = None,
    input_magnitude: float = 0.0,
) -> dict[str, Any]:
    """Test normalized seeds and report the effect and interval in report units."""
    if normalization not in ("ratio", "log_ratio", "difference"):
        raise ValueError(f"Unknown paired normalization: {normalization}")
    center = 1.0 if normalization == "ratio" else 0.0
    log_ratio = normalization == "log_ratio"
    result = _student(
        values,
        center,
        alpha,
        margin,
        log_ratio=log_ratio,
        input_magnitude=input_magnitude,
    )

    def report_units(effect: float | None) -> float | None:
        if effect is None:
            return None
        return float(np.exp(effect)) if log_ratio else effect + center

    result["estimate"] = report_units(result["mean_diff"])
    result["ci_low"] = report_units(result["ci_low"])
    result["ci_high"] = report_units(result["ci_high"])
    result["median"] = (
        float(np.median(values)) if result["estimate"] is not None else None
    )
    if log_ratio:
        result.pop("mean_diff")
    return result


def paired_input_magnitude(design: SeedValue, baseline: SeedValue) -> float:
    return max(
        (
            abs(float(value))
            for value in (design, baseline)
            if _real(value) and math.isfinite(value)
        ),
        default=0.0,
    )


def missing_seed_labels(
    missing_design: Sequence[Hashable],
    missing_baseline: Sequence[Hashable],
    *,
    design_name: str | None = None,
    baseline_name: str | None = None,
) -> str:
    """Describe which side lacks each planned seed."""
    parts = []
    for side, name, seeds in (
        ("design", design_name, missing_design),
        ("baseline", baseline_name, missing_baseline),
    ):
        if seeds:
            listing = ", ".join(sorted(map(str, seeds)))
            suffix = "s" if len(seeds) > 1 else ""
            parts.append(
                f"{name} lacks seed{suffix} {listing}"
                if name
                else f"missing {side} seeds: {listing}"
            )
    return "; ".join(parts)


def unusable_seed_value(
    seed: Hashable,
    design: SeedValue,
    baseline: SeedValue,
    normalization: Normalization,
    *,
    design_label: str = "design",
    baseline_label: str = "baseline",
) -> str:
    """Explain a paired metric that cannot be computed on a known seed."""
    reasons = []
    for value, label, reference in (
        (design, design_label, False),
        (baseline, baseline_label, True),
    ):
        if isinstance(value, Unavailable):
            reasons.append(f"{label} has no value ({value.reason})")
        elif value is None or math.isnan(value):
            reasons.append(f"{label} has no reading")
        elif not math.isfinite(value):
            reasons.append(f"{label} has a non-finite value")
        elif normalization == "log_ratio" and value <= 0:
            reasons.append(f"{label} has a nonpositive value")
        elif reference and normalization == "ratio" and value == 0:
            reasons.append(f"{label} has a zero denominator")
    if not reasons:
        reasons.append("normalized value is not finite")
    return f"seed {seed}: " + ", ".join(reasons)


def paired_comparison(
    design: Mapping[K, SeedValue],
    baseline: Mapping[K, SeedValue],
    *,
    normalization: Normalization,
    alpha: float,
    margin: float | None = None,
    design_name: str | None = None,
    baseline_name: str | None = None,
) -> dict[str, Any]:
    """An incomplete planned set of seed pairs cannot establish a claim."""
    values = []
    reasons = []
    magnitude = 0.0
    for seed in dict.fromkeys((*design, *baseline)):
        a, b = design.get(seed), baseline.get(seed)
        for side, label in (
            (a, design_name or "design"),
            (b, baseline_name or "baseline"),
        ):
            if (
                side is not None
                and not isinstance(side, Unavailable)
                and not _real(side)
            ):
                raise ValueError(f"seed {seed}: {label} value {side!r} is not a number")
        value = normalize_pair(a, b, normalization)
        values.append(value)
        if seed in design and seed in baseline and value is None:
            reasons.append(
                unusable_seed_value(
                    seed,
                    a,
                    b,
                    normalization,
                    design_label=design_name or "design",
                    baseline_label=baseline_name or "baseline",
                )
            )
        if normalization == "difference":
            magnitude = max(magnitude, paired_input_magnitude(a, b))
    result = paired_normalized(
        np.asarray(values, dtype=float),
        normalization,
        alpha=alpha,
        margin=margin,
        input_magnitude=magnitude,
    )
    result["missing_seeds"] = missing_seed_labels(
        tuple(baseline.keys() - design.keys()),
        tuple(design.keys() - baseline.keys()),
        design_name=design_name,
        baseline_name=baseline_name,
    )
    result["unusable_seeds"] = "; ".join(reasons)
    return result


@dataclass(frozen=True)
class PairedClaim:
    metric: str
    design: Mapping[Hashable, SeedValue]
    baseline: Mapping[Hashable, SeedValue]
    normalization: Normalization
    equivalence_margin: float | None = None
    design_name: str | None = None
    baseline_name: str | None = None


def compare_claims(
    claims: Mapping[str, PairedClaim],
    *,
    family: Literal["per_metric"] | Sequence[str],
    alpha: float,
) -> dict[str, dict[str, Any]]:
    """Evaluate named claims and distinguish equivalence from no difference shown.

    ``alpha`` is the significance level of every test; each result records it.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one")
    groups: dict[str, list[str]] = defaultdict(list)
    if family == "per_metric":
        for name, claim in claims.items():
            groups[claim.metric].append(name)
    else:
        if (
            isinstance(family, str)
            or len(family) != len(claims)
            or set(family) != claims.keys()
        ):
            raise ValueError("family must list each named claim exactly once")
        groups["declared"] = list(family)

    results = {}
    for group in groups.values():
        preliminary = []
        for name in group:
            claim = claims[name]
            result = paired_comparison(
                claim.design,
                claim.baseline,
                normalization=claim.normalization,
                alpha=alpha,
                margin=claim.equivalence_margin,
                design_name=claim.design_name,
                baseline_name=claim.baseline_name,
            )
            p = result.pop("equivalence_p")
            t = result.pop("equivalence_t")
            if claim.equivalence_margin is not None:
                result.update(p=p, t_stat=t)
            result.update(
                metric=claim.metric,
                normalization=claim.normalization,
                equivalence_margin=claim.equivalence_margin,
                significance=alpha,
            )
            results[name] = result
            preliminary.append((name, result["p"]))
        for name, p in holm_adjust(preliminary).items():
            result = results[name]
            result["p_adj"] = p
            significant = p is not None and p <= alpha
            if result["status"] != "tested":
                conclusion = result["status"]
            elif result["equivalence_margin"] is not None:
                conclusion = "on par" if significant else "equivalence not shown"
            else:
                conclusion = (
                    "difference shown" if significant else "no difference shown"
                )
            result["conclusion"] = conclusion
    return results
