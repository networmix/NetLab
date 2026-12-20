"""Paired Student inference, equivalence, and predeclared Holm families."""

from __future__ import annotations

import math
import numbers
from collections import defaultdict
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from statistics import median
from typing import Any, Literal, SupportsFloat, TypeGuard, TypeVar

import numpy as np
from scipy import stats

K = TypeVar("K", bound=Hashable)
Normalization = Literal["ratio", "log_ratio", "difference"]
ZERO_SPREAD_RTOL = 1e-9
PAIRED_COMPARISON_VERSION = "3"


@dataclass(frozen=True)
class Unavailable:
    """A seed's reading that exists in its row but has no value, and why."""

    reason: str


# A seed's value: a number, a reading without a value, or no reading (None).
SeedValue = float | Fraction | Unavailable | None


def _real(value: object) -> TypeGuard[float | Fraction]:
    """A real number: Python's, or a NumPy integer or float.

    A boolean is not one, nor is a NumPy duration or date: ``timedelta64``
    counts in its own unit, so 1 ns and 1000 ps would read as 1 and 1000.
    """
    if isinstance(value, np.generic):
        return value.dtype.kind in "iuf"
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


def _validate_alpha(alpha: float) -> None:
    if not _real(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one")


def _rational_operand(value: float | Fraction) -> Fraction | None:
    if isinstance(value, Fraction):
        return value
    if isinstance(value, numbers.Integral):
        return Fraction(int(value))
    return None


def _student(
    values: np.ndarray | None,
    center: float,
    alpha: float,
    margin: float | None,
    *,
    log_ratio: bool = False,
    input_magnitude: float = 0.0,
    exact_effects: Sequence[Fraction] | None = None,
) -> dict[str, Any]:
    """One paired Student test, optionally with two one-sided margin tests."""
    _validate_alpha(alpha)
    if margin is not None and (not _real(margin) or not 0 < margin < math.inf):
        raise ValueError("equivalence margin must be positive and finite")
    operands = exact_effects if exact_effects is not None else values
    assert operands is not None
    n = len(operands)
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
    exact_mean: Fraction | None = None
    scale: float | Fraction
    if exact_effects and not log_ratio:
        exact_mean = sum(exact_effects, Fraction(0)) / n
        centered_mean = exact_mean - int(center)
        deviations = [effect - exact_mean for effect in exact_effects]
        scale = max(map(abs, deviations))
        result["exact_estimate"] = exact_mean
        _report_number(result, "estimate", exact_mean)
        _report_number(result, "median", median(exact_effects))
        _report_number(result, "mean_diff", centered_mean)
        if n < 2:
            return result
        if not scale:
            result["status"] = "zero spread"
            return result
        # Center and rescale before binary conversion. Distinct effects can
        # share a displayed value, including at the scale of their mean.
        scaled = np.asarray([float(deviation / scale) for deviation in deviations])
        mean_scaled = _float_effect(centered_mean / scale)
        if mean_scaled is None:
            result["reason"] = (
                "The exact mean relative to its spread is outside the floating-point range"
            )
            return result
    else:
        assert values is not None
        if (
            not n
            or not np.isfinite(values).all()
            or (log_ratio and np.any(values <= 0))
        ):
            return result
        if exact_effects and log_ratio:
            logs = []
            for effect, value in zip(exact_effects, values, strict=True):
                if Fraction(1, 2) <= effect <= 2:
                    centered = _float_effect(effect - 1)
                    if centered is None:
                        result["reason"] = (
                            "An exact log-ratio is outside the floating-point range"
                        )
                        return result
                    logs.append(math.log1p(centered))
                else:
                    logs.append(math.log(value))
            distinct = len(set(exact_effects))
            mean = math.fsum(logs) / n
            result["mean_diff"] = mean
            if n < 2:
                return result
            if distinct == 1:
                result["status"] = "zero spread"
                return result
            if len(set(logs)) < distinct:
                result["reason"] = "Distinct exact ratios round to the same logarithm"
                return result
            deviations = np.asarray(logs) - logs[0]
            scale = float(np.max(np.abs(deviations)))
            scaled = deviations / scale
            mean_scaled = mean / scale
        else:
            differences = np.log(values) if log_ratio else values - center
            scale = float(np.max(np.abs(differences)))
            scaled = differences / scale if scale else differences
            mean_scaled = float(scaled.mean())
            if log_ratio:
                result["mean_diff"] = mean_scaled * scale
            else:
                _report_number(
                    result, "mean_diff", mean_scaled * scale, nonzero=mean_scaled != 0
                )
            if n < 2:
                return result
            # Keep the relative tolerance for observations supplied as floats.
            value_magnitude = float(np.max(np.abs(values)))
            operand_magnitude = input_magnitude or value_magnitude
            magnitude = max(value_magnitude, operand_magnitude)
            relative = values / magnitude if magnitude else values
            reference = float(relative.mean())
            limit = ZERO_SPREAD_RTOL * max(
                abs(reference), operand_magnitude / magnitude if magnitude else 0.0
            )
            if np.all(np.abs(relative - reference) <= limit):
                result["status"] = "zero spread"
                return result

    se_scaled = float(scaled.std(ddof=1)) / math.sqrt(n)
    t = mean_scaled / se_scaled
    if isinstance(scale, Fraction) and not math.isfinite(t):
        result["reason"] = (
            "The exact paired test statistic is outside the floating-point range"
        )
        return result
    half_width = float(stats.t.isf(alpha / 2, df=n - 1)) * se_scaled
    _report_number(result, "t_stat", t)
    result.update(
        p=float(2 * stats.t.sf(abs(t), df=n - 1)),
        status="tested",
    )
    if isinstance(scale, Fraction):
        assert exact_mean is not None
        width = scale * Fraction(half_width) if math.isfinite(half_width) else None
        _report_number(result, "ci_low", None if width is None else exact_mean - width)
        _report_number(result, "ci_high", None if width is None else exact_mean + width)
    else:
        lower_limit, upper_limit = mean_scaled - half_width, mean_scaled + half_width
        _report_number(
            result,
            "ci_low",
            lower_limit * scale,
            nonzero=not log_ratio and lower_limit != 0,
        )
        _report_number(
            result,
            "ci_high",
            upper_limit * scale,
            nonzero=not log_ratio and upper_limit != 0,
        )
    if margin is not None:
        if isinstance(scale, Fraction):
            assert exact_mean is not None
            centered_mean = exact_mean - int(center)
            exact_margin = _rational_operand(margin)
            if exact_margin is None:
                exact_margin = Fraction(float(margin))
            low = -exact_margin / (1 + exact_margin) if center == 1 else -exact_margin
            below = _float_effect((centered_mean - low) / scale)
            above = _float_effect((exact_margin - centered_mean) / scale)
            if below is None or above is None:
                result.update(
                    status="not established",
                    reason="An equivalence test operand is outside the floating-point range",
                )
                return result
        else:
            lower, upper = -margin, margin
            if log_ratio:
                upper = math.log1p(margin)
                lower = -upper
            elif center == 1:
                lower = -margin / (1 + margin)
            below = mean_scaled - lower / scale
            above = upper / scale - mean_scaled
        t_low, t_high = below / se_scaled, above / se_scaled
        if isinstance(scale, Fraction) and not all(map(math.isfinite, (t_low, t_high))):
            result.update(
                status="not established",
                reason="An equivalence test statistic is outside the floating-point range",
            )
            return result
        equivalence_t = min(t_low, t_high)
        _report_number(result, "equivalence_t", equivalence_t)
        result["equivalence_p"] = float(stats.t.sf(equivalence_t, df=n - 1))
    return result


def holm_adjust(p_values: Sequence[tuple[K, float | None]]) -> dict[K, float | None]:
    """Adjust known p-values without shrinking the declared family."""
    if len({key for key, _ in p_values}) != len(p_values):
        raise ValueError("Holm test identifiers must be unique")
    valid = [(key, p) for key, p in p_values if p is not None]
    if any(not _real(p) or not 0 <= p <= 1 for _, p in valid):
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
    return _float_effect(_normalized_effect(design, baseline, normalization))


def _normalized_effect(
    design: SeedValue, baseline: SeedValue, normalization: Normalization
) -> float | Fraction | None:
    if normalization not in ("ratio", "log_ratio", "difference"):
        raise ValueError(f"Unknown paired normalization: {normalization}")
    if not _real(design) or not _real(baseline):
        return None
    a: float | Fraction
    b: float | Fraction
    rational_design = _rational_operand(design)
    rational_baseline = _rational_operand(baseline)
    if rational_design is not None and rational_baseline is not None:
        a, b = rational_design, rational_baseline
    else:
        try:
            a, b = float(design), float(baseline)
        except OverflowError:
            return None
        if not math.isfinite(a) or not math.isfinite(b):
            return None
    if normalization == "log_ratio":
        if a <= 0 or b <= 0:
            return None
        ratio = a / b
        return ratio if ratio > 0 else None
    elif normalization == "ratio":
        if not b:
            return None
        return a / b
    return a - b


def _finite_float(effect: SupportsFloat | None) -> float | None:
    if effect is None:
        return None
    try:
        value = float(effect)
    except OverflowError:
        return None
    return value if math.isfinite(value) else None


def _float_effect(effect: SupportsFloat | None) -> float | None:
    value = _finite_float(effect)
    return None if value == 0 and effect != 0 else value


def _report_number(
    result: dict[str, Any],
    field: str,
    value: SupportsFloat | None,
    *,
    nonzero: bool = False,
) -> None:
    """Record an attempted statistic without representing range loss as a number."""
    display = _float_effect(value)
    if display is None or (display == 0 and nonzero):
        label = {
            "estimate": "point estimate",
            "median": "median",
            "mean_diff": "mean difference",
            "ci_low": "lower confidence limit",
            "ci_high": "upper confidence limit",
            "t_stat": "paired test statistic",
            "equivalence_t": "equivalence test statistic",
        }[field]
        reason = f"The {label} is outside the floating-point range"
        prior = result.get("reason")
        result["reason"] = f"{prior}. {reason}" if prior else reason
        display = None
    result[field] = display


def paired_normalized(
    values: np.ndarray,
    normalization: Normalization,
    *,
    alpha: float,
    margin: float | None = None,
    input_magnitude: float = 0.0,
) -> dict[str, Any]:
    """Test normalized seeds and report the effect and interval in report units."""
    if (
        not isinstance(values, np.ndarray)
        or values.ndim != 1
        or values.dtype.kind not in "iuf"
    ):
        raise ValueError(
            "normalized values must be a one-dimensional array of real numbers"
        )
    exact_effects = (
        [Fraction(int(value)) for value in values]
        if values.dtype.kind in "iu"
        else None
    )
    return _paired_result(
        values, normalization, alpha, margin, input_magnitude, exact_effects
    )


def _paired_result(
    values: np.ndarray | None,
    normalization: Normalization,
    alpha: float,
    margin: float | None,
    input_magnitude: float,
    exact_effects: Sequence[Fraction] | None,
) -> dict[str, Any]:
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
        exact_effects=exact_effects,
    )
    if "exact_estimate" in result:
        return result
    assert values is not None

    for field, effect in (
        ("estimate", result["mean_diff"]),
        ("ci_low", result["ci_low"]),
        ("ci_high", result["ci_high"]),
    ):
        if effect is None:
            result[field] = None
            continue
        try:
            display = math.exp(effect) if log_ratio else effect + center
        except OverflowError:
            display = None
        _report_number(result, field, display, nonzero=log_ratio)
    result["median"] = None
    if result["estimate"] is not None:
        upper = len(values) // 2
        lower = (len(values) - 1) // 2
        middle = np.partition(values, (lower, upper))
        midpoint = (Fraction(float(middle[lower])) + Fraction(float(middle[upper]))) / 2
        _report_number(result, "median", midpoint)
    if log_ratio:
        result.pop("mean_diff")
    return result


def paired_input_magnitude(design: SeedValue, baseline: SeedValue) -> float:
    magnitude = 0.0
    for value in (design, baseline):
        if _real(value) and (approximation := _float_effect(value)) is not None:
            magnitude = max(magnitude, abs(approximation))
    return magnitude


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


@dataclass(frozen=True)
class Unusable:
    """Why one pair has no normalized effect."""

    kind: Literal[
        "unavailable",
        "missing",
        "non_finite",
        "nonpositive",
        "zero_denominator",
        "out_of_range",
    ]
    message: str


def _unusable(
    design: SeedValue,
    baseline: SeedValue,
    normalization: Normalization,
    design_label: str,
    baseline_label: str,
) -> tuple[Unusable, ...]:
    reasons = []
    for value, label, reference in (
        (design, design_label, False),
        (baseline, baseline_label, True),
    ):
        if isinstance(value, Unavailable):
            reasons.append(
                Unusable("unavailable", f"{label} has no value ({value.reason})")
            )
        elif value is None or (
            not isinstance(value, numbers.Rational) and math.isnan(value)
        ):
            reasons.append(Unusable("missing", f"{label} has no reading"))
        elif not isinstance(value, numbers.Rational) and not math.isfinite(value):
            reasons.append(Unusable("non_finite", f"{label} has a non-finite value"))
        elif normalization == "log_ratio" and value <= 0:
            reasons.append(Unusable("nonpositive", f"{label} has a nonpositive value"))
        elif reference and normalization == "ratio" and value == 0:
            reasons.append(
                Unusable("zero_denominator", f"{label} has a zero denominator")
            )
    if not reasons:
        reasons.append(
            Unusable(
                "out_of_range", "normalized effect is outside the floating-point range"
            )
        )
    return tuple(reasons)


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
    reasons = _unusable(design, baseline, normalization, design_label, baseline_label)
    return f"seed {seed}: " + ", ".join(reason.message for reason in reasons)


def paired_effect(
    design: SeedValue,
    baseline: SeedValue,
    normalization: Normalization,
    *,
    design_label: str = "design",
    baseline_label: str = "baseline",
) -> tuple[float | Fraction | None, tuple[Unusable, ...]]:
    """One pair's normalized effect, exact for rational values, or why it has none.

    A rational effect stays usable even beyond the floating-point range. A
    claim that cannot keep its effects exact states that limit in its reason.
    """
    effect = _normalized_effect(design, baseline, normalization)
    if isinstance(effect, Fraction) or _float_effect(effect) is not None:
        return effect, ()
    return None, _unusable(
        design, baseline, normalization, design_label, baseline_label
    )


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
    """Test a complete set of planned pairs.

    Integer and rational pairs are normalized exactly before the effects are
    converted for Student inference. Floating observations retain relative
    spread tolerance. A known exact estimate survives a limit on floating
    display or inference.
    """
    effects = {}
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
        effects[seed] = _normalized_effect(a, b, normalization)
        if normalization == "difference" and not (
            isinstance(a, numbers.Rational) and isinstance(b, numbers.Rational)
        ):
            magnitude = max(magnitude, paired_input_magnitude(a, b))
    exact = [effect for effect in effects.values() if isinstance(effect, Fraction)]
    exact_effects = exact if exact and len(exact) == len(effects) else None
    reasons = []
    values = None
    if exact_effects is None or normalization == "log_ratio":
        display = []
        for seed, effect in effects.items():
            value = _float_effect(effect)
            display.append(value)
            if seed in design and seed in baseline and value is None:
                reasons.append(
                    unusable_seed_value(
                        seed,
                        design[seed],
                        baseline[seed],
                        normalization,
                        design_label=design_name or "design",
                        baseline_label=baseline_name or "baseline",
                    )
                )
        values = np.asarray(display, dtype=float)
    result = _paired_result(
        values, normalization, alpha, margin, magnitude, exact_effects
    )
    result["missing_seeds"] = missing_seed_labels(
        tuple(baseline.keys() - design.keys()),
        tuple(design.keys() - baseline.keys()),
        design_name=design_name,
        baseline_name=baseline_name,
    )
    result["unusable_seeds"] = "; ".join(reasons)
    if result["status"] != "tested":
        unavailable = list(
            filter(None, (result["missing_seeds"], result["unusable_seeds"]))
        )
        explanations = [result["reason"]] if "reason" in result else []
        explanations.extend(unavailable)
        if result["status"] == "zero spread":
            explanations.append(
                "The matched pairs have no spread to estimate sampling variation"
            )
        elif result["n"] == 1 and not unavailable:
            explanations.append(
                "Only one matched pair is available to estimate sampling variation"
            )
        if not explanations:
            explanations.append(
                "No matched pairs are available to estimate sampling variation"
            )
        result["reason"] = "; ".join(explanations)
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
    _validate_alpha(alpha)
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
