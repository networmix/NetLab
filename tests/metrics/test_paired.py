from __future__ import annotations

import math
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest
from scipy import stats

from netlab.metrics.paired import (
    PairedClaim,
    Unavailable,
    compare_claims,
    holm_adjust,
    paired_comparison,
    paired_normalized,
    unusable_seed_value,
)


def _difference(a, b):
    """Paired Student inference on differences at the 5% level."""
    return paired_comparison(
        dict(enumerate(a.tolist())),
        dict(enumerate(b.tolist())),
        normalization="difference",
        alpha=0.05,
    )


def test_matches_scipy_and_has_correct_sign():
    a = np.array([2.0, 3.0, 5.0, 4.0, 7.0])
    b = np.array([1.0, 3.0, 2.0, 5.0, 2.0])
    expected = stats.ttest_rel(a, b)
    actual = _difference(a, b)
    assert actual["t_stat"] == pytest.approx(expected.statistic)
    assert actual["p"] == pytest.approx(expected.pvalue)
    assert actual["ci_low"] == pytest.approx(expected.confidence_interval().low)
    constant = _difference(np.zeros(5), np.ones(5))
    assert constant["status"] == "zero spread"
    assert (
        constant["mean_diff"] == -1
        and constant["t_stat"] is None
        and constant["p"] is None
    )


def test_holm_counts_missing_tests():
    adjusted = holm_adjust([("a", 0.01), ("b", 0.04), ("missing", None)])
    assert adjusted["a"] == 0.03
    assert adjusted["b"] == 0.08
    assert adjusted["missing"] is None


@pytest.mark.parametrize("value", [True, False, np.bool_(True), np.bool_(False)])
def test_boolean_p_values_and_margins_are_not_numbers(value):
    assert holm_adjust([("low", 0), ("high", 1)]) == {"low": 0, "high": 1}
    with pytest.raises(ValueError, match="p-values"):
        holm_adjust([("claim", value)])

    design, baseline = {1: 2, 2: 4}, {1: 1, 2: 2}
    options = dict(normalization="difference", alpha=0.05)
    assert paired_comparison(design, baseline, margin=1, **options)["estimate"] == 1.5
    with pytest.raises(ValueError, match="equivalence margin"):
        paired_comparison(design, baseline, margin=value, **options)


def test_normalized_values_require_a_real_numeric_dtype():
    result = paired_normalized(np.array([1, 2]), "difference", alpha=0.05)
    assert result["estimate"] == 1.5
    with pytest.raises(ValueError, match="real numbers"):
        paired_normalized(np.array([True, False]), "difference", alpha=0.05)


def test_exact_operands_are_subtracted_before_conversion():
    base = Fraction(2**53)
    result = paired_comparison(
        {1: base + 1, 2: base + 2},
        {1: base, 2: base},
        normalization="difference",
        alpha=0.05,
    )
    assert result["estimate"] == 1.5
    assert result["status"] == "tested" and result["p"] is not None
    out_of_range = paired_comparison(
        {1: Fraction(10**400)}, {1: Fraction(1)}, normalization="ratio", alpha=0.05
    )
    assert out_of_range["estimate"] is None
    assert out_of_range["exact_estimate"] == Fraction(10**400)
    assert "outside the floating-point range" in out_of_range["reason"]


@pytest.mark.parametrize("normalization", ["ratio", "log_ratio"])
def test_exact_ratio_tests_keep_effects_near_one(normalization):
    base = Fraction(2**60)
    result = paired_comparison(
        {1: base + 1, 2: base + 2},
        {1: base, 2: base},
        normalization=normalization,
        alpha=0.05,
    )
    assert result["estimate"] == 1.0  # The display rounds the estimated ratio.
    assert result["status"] == "tested"
    assert result["t_stat"] == pytest.approx(3.0)


def test_distinct_exact_log_ratios_are_tested_without_float_tolerance():
    one, two = Fraction(200001, 100000), Fraction(200003, 100001)
    with localcontext() as context:
        context.prec = 48
        logs = [
            (Decimal(x.numerator) / Decimal(x.denominator)).ln() for x in (one, two)
        ]
        reciprocal_t = abs(logs[1] - logs[0]) / sum(logs)
    expected_p = 2 * math.atan(float(reciprocal_t)) / math.pi
    result = paired_comparison(
        {1: one, 2: two}, {1: 1, 2: 1}, normalization="log_ratio", alpha=0.05
    )
    assert result["status"] == "tested"
    assert result["p"] == pytest.approx(expected_p, rel=1e-5, abs=0)


def test_exact_log_ratio_spread_distinguishes_equality_and_rounding_loss():
    base = Fraction(2)
    baseline = {1: 1, 2: 1}
    equal = paired_comparison(
        {1: base, 2: base}, baseline, normalization="log_ratio", alpha=0.05
    )
    assert equal["status"] == "zero spread" and equal["p"] is None
    rounded = paired_comparison(
        {1: base, 2: base + Fraction(1, 2**90)},
        baseline,
        normalization="log_ratio",
        alpha=0.05,
    )
    assert rounded["status"] == "not established" and rounded["p"] is None
    assert rounded["estimate"] == 2 and "same logarithm" in rounded["reason"]


@pytest.mark.parametrize("alpha", [0.01, 0.001, 0.0009])
def test_log_ratio_keeps_inference_when_confidence_limits_leave_float_range(alpha):
    result = paired_comparison(
        {1: 1, 2: 10}, {1: 1, 2: 1}, normalization="log_ratio", alpha=alpha
    )
    expected_high = (1 + 1 / math.tan(math.pi * alpha / 2)) * math.log(10) / 2
    assert result["estimate"] == pytest.approx(math.sqrt(10))
    assert result["t_stat"] == pytest.approx(1) and result["p"] == pytest.approx(0.5)
    assert result["status"] == "tested"
    if alpha == 0.01:
        assert math.log(result["ci_high"]) == pytest.approx(expected_high)
        assert "reason" not in result
    else:
        assert (
            result["ci_high"] is None and "upper confidence limit" in result["reason"]
        )
    if alpha == 0.0009:
        assert result["ci_low"] is None and "lower confidence limit" in result["reason"]
    else:
        assert 0 < result["ci_low"] < result["estimate"]


@pytest.mark.parametrize("normalization", ["difference", "ratio"])
@pytest.mark.parametrize("number", [1e308, 10**308], ids=["float", "integer"])
def test_additive_confidence_limits_outside_float_range_keep_finite_inference(
    normalization, number
):
    zero_or_one = 0 if normalization == "difference" else 1
    result = paired_comparison(
        {1: 0, 2: number},
        {1: zero_or_one, 2: zero_or_one},
        normalization=normalization,
        alpha=0.05,
    )
    assert result["status"] == "tested"
    assert result["estimate"] == pytest.approx(5e307)
    assert result["p"] == pytest.approx(0.5)
    assert result["ci_low"] is None and result["ci_high"] is None
    assert "confidence limit" in result["reason"]


def test_exact_mean_and_median_keep_a_small_remainder_after_cancellation():
    remainder = Fraction(1, 2**54)
    design, baseline = {1: Fraction(2), 2: remainder}, {1: Fraction(1), 2: Fraction(1)}
    for normalization, center in (("difference", 0), ("ratio", 1)):
        result = paired_comparison(
            design, baseline, normalization=normalization, alpha=0.05
        )
        expected = center + Fraction(1, 2**55)
        assert result["exact_estimate"] == expected
        assert result["estimate"] == result["median"] == float(expected)
        assert result["mean_diff"] == float(Fraction(1, 2**55))
        assert result["status"] == "tested" and result["t_stat"] > 0


def test_exact_spread_distinguishes_effects_with_equal_display_values():
    large = Fraction(2**60)
    result = paired_comparison(
        {1: large, 2: large + 1}, {1: 0, 2: 0}, normalization="difference", alpha=0.05
    )
    assert result["exact_estimate"] == large + Fraction(1, 2)
    assert result["estimate"] == float(large)
    assert result["status"] == "tested" and result["t_stat"] > 2**60


def test_inference_does_not_change_with_measurement_units():
    a = np.array([1.0, 2.0, 4.0, 8.0])
    b = np.zeros(4)
    original = _difference(a, b)
    scaled = _difference(a * 1e-15, b)
    assert scaled["p"] == pytest.approx(original["p"])
    assert scaled["t_stat"] == pytest.approx(original["t_stat"])
    assert scaled["status"] == "tested"


def test_fixture_rounded_difference_has_zero_spread():
    a = np.array([1435.9375, 1435.9374999999998])
    result = _difference(a, np.zeros(2))
    assert result["mean_diff"] == pytest.approx(1435.9375)
    assert result["status"] == "zero spread" and result["p"] is None
    assert "no spread" in result["reason"]
    assert "n=2" in result["assumption"] and "normality" in result["assumption"]


@pytest.mark.parametrize("kind", ["ratio", "log_ratio"])
def test_rounded_equal_ratios_have_zero_spread(kind):
    result = paired_comparison(
        {1: 0.9, 2: 0.6, 3: 1.5},
        {1: 0.6, 2: 0.4, 3: 1.0},
        normalization=kind,
        alpha=0.05,
        margin=0.6,
    )
    assert result["estimate"] == pytest.approx(1.5)
    assert result["status"] == "zero spread"
    assert result["p"] is None and result["equivalence_p"] is None


def test_zero_spread_tolerance_relative_to_mean_on_both_sides():
    zero = np.zeros(2)
    assert (
        _difference(np.array([1 - 0.9e-9, 1 + 0.9e-9]), zero)["status"] == "zero spread"
    )
    assert _difference(np.array([1 - 1.1e-9, 1 + 1.1e-9]), zero)["status"] == "tested"


def test_log_t_uses_geometric_mean_and_reports_ratio_interval():
    result = paired_comparison(
        {1: 2.0, 2: 8.0}, {1: 1.0, 2: 1.0}, normalization="log_ratio", alpha=0.05
    )
    assert result["estimate"] == pytest.approx(4)
    assert result["t_stat"] == pytest.approx(2)
    assert result["p"] == pytest.approx(2 * math.atan(0.5) / math.pi)
    tcrit = math.tan(0.475 * math.pi)  # 97.5th percentile of the df=1 t distribution.
    assert (result["ci_low"], result["ci_high"]) == pytest.approx(
        (4 / 2**tcrit, 4 * 2**tcrit)
    )
    assert (
        result["assumption"]
        == "Paired Student inference at n=2 assumes normality of paired log-ratios."
    )


@pytest.mark.parametrize("n", [0, 1, 2, 4, 5, 6])
def test_caveat_names_every_sample_size(n):
    samples = np.arange(n, dtype=float)
    result = _difference(samples, np.zeros(n))
    assert (
        result["assumption"]
        == f"Paired Student inference at n={n} assumes normality of paired differences."
    )
    if n == 1:
        assert result["status"] == "not established" and result["estimate"] == 0
        assert "one matched pair" in result["reason"]


@pytest.mark.parametrize(
    ("design", "baseline"), [(0, 1), (2, 0), (math.inf, 1), (2, math.inf)]
)
def test_log_ratio_requires_positive_finite_seed_values(design, baseline):
    result = paired_comparison(
        {1: 2.0, 2: 3.0, 3: design},
        {1: 1.0, 2: 1.0, 3: baseline},
        normalization="log_ratio",
        alpha=0.05,
    )
    assert result["n"] == 3 and result["status"] == "not established"
    assert result["estimate"] is None and result["p"] is None
    assert "seed 3" in result["reason"]


def test_rounding_noise_at_zero_uses_the_operand_scale():
    left = [0.1 + 0.2] * 4 + [0.3]
    right = [0.3] * 5
    results = [
        _difference(np.asarray(left), np.asarray(right)),
        paired_comparison(
            dict(enumerate(left)),
            dict(enumerate(right)),
            normalization="difference",
            alpha=0.05,
        ),
    ]
    for result in results:
        assert result["status"] == "zero spread" and result["p"] is None
        assert abs(result["mean_diff"]) < 1e-15


@pytest.mark.parametrize("kind", ["ratio", "log_ratio"])
def test_ratio_equivalence_margin_quarter_means_point_eight_to_one_point_two_five(kind):
    left, right = {1: 0.8, 2: 0.9}, {1: 1.0, 2: 1.0}
    result = paired_comparison(left, right, normalization=kind, alpha=0.05, margin=0.25)
    # The lower bound is the limiting one. For n=2 it is a one-sided Cauchy tail.
    if kind == "log_ratio":
        mean = (math.log(0.8) + math.log(0.9)) / 2
        se = (math.log(0.9) - math.log(0.8)) / 2
        t = (mean - math.log(0.8)) / se
        inverted = paired_comparison(
            right, left, normalization=kind, alpha=0.05, margin=0.25
        )
        assert inverted["equivalence_p"] == pytest.approx(0.25)
    else:
        t = ((0.8 + 0.9) / 2 - 0.8) / ((0.9 - 0.8) / 2)
    assert t == pytest.approx(1)
    assert result["equivalence_t"] == pytest.approx(1)
    assert result["equivalence_p"] == pytest.approx(0.25)


def test_incomplete_pairs_name_the_side_missing_each_seed():
    result = paired_comparison(
        {2: 2, 3: 6, 4: 400, 5: 12},
        {1: 9, 2: 1, 3: 2, 4: 100},
        normalization="log_ratio",
        alpha=0.05,
        design_name="candidate",
        baseline_name="baseline",
    )
    assert result["status"] == "not established"
    assert result["n"] == 5 and result["p"] is None
    assert result["missing_seeds"] == "candidate lacks seed 1; baseline lacks seed 5"


def test_the_significance_level_is_named_and_recorded():
    # Differences 1, 2, 3, 4: p = 0.0305, a difference at 5 % but not at 1 %.
    claim = PairedClaim(
        "test", {1: 1, 2: 2, 3: 3, 4: 4}, dict.fromkeys(range(1, 5), 0), "difference"
    )
    with pytest.raises(TypeError, match="alpha"):
        compare_claims({"c": claim}, family=["c"])  # type: ignore[call-arg]
    decisions = {}
    for level in (0.01, 0.05):
        result = compare_claims({"c": claim}, family=["c"], alpha=level)["c"]
        assert result["p"] == pytest.approx(0.030466291662170977)
        assert result["significance"] == level
        decisions[level] = result["conclusion"]
    assert decisions == {0.01: "no difference shown", 0.05: "difference shown"}


def test_a_missing_value_says_why_and_an_infinity_is_only_infinite():
    # No metric name decides the reason: a reading passes its own.
    reason = "no reliable delivery at level 0.999"
    assert (
        unusable_seed_value("s", Unavailable(reason), 1, "difference", design_label="v")
        == f"seed s: v has no value ({reason})"
    )
    assert unusable_seed_value("s", math.inf, 1, "difference", design_label="v") == (
        "seed s: v has a non-finite value"
    )
    claim = PairedClaim(
        "cost",
        {1: Unavailable(reason), 2: 3.0, 3: 4.0},
        {1: 1.0, 2: 1.0, 3: 2.0},
        "difference",
    )
    result = compare_claims({"c": claim}, family=["c"], alpha=0.05)["c"]
    assert result["unusable_seeds"] == f"seed 1: design has no value ({reason})"


@pytest.mark.parametrize(
    "kind", [int, float, np.int64, np.uint32, np.float32, np.float64]
)
def test_numpy_numbers_are_numbers(kind):
    # Differences 1, 2, 3, 4 at the 5 % level: mean 2.5, p = 0.0305, a
    # difference, whichever numeric type holds the seeds' values.
    for normalization, baseline in (("difference", 0), ("ratio", 1)):
        claim = PairedClaim(
            "test",
            {seed: kind(seed + baseline) for seed in range(1, 5)},
            {seed: kind(baseline) for seed in range(1, 5)},
            normalization,
        )
        result = compare_claims({"c": claim}, family=["c"], alpha=0.05)["c"]
        assert result["estimate"] == pytest.approx(2.5 + baseline)
        assert result["p"] == pytest.approx(0.030466291662170977)
        assert (result["status"], result["conclusion"]) == (
            "tested",
            "difference shown",
        )
        assert result["unusable_seeds"] == ""


@pytest.mark.parametrize("value", [True, np.bool_(True), "1"])
def test_a_value_that_is_not_a_number_is_refused(value):
    claim = PairedClaim("test", {1: value, 2: 2.0}, {1: 0.0, 2: 0.0}, "difference")
    with pytest.raises(ValueError, match=r"seed 1: design value .* is not a number"):
        compare_claims({"c": claim}, family=["c"], alpha=0.05)


def test_equal_durations_in_different_units_are_refused_not_compared():
    # 1-4 us written in ns and in ps are equal durations; read as plain
    # numbers they would differ by a factor of 1000 and show a difference.
    ns = {seed: np.timedelta64(seed * 1000, "ns") for seed in range(1, 5)}
    ps = {seed: np.timedelta64(seed * 1_000_000, "ps") for seed in range(1, 5)}
    assert all(ns[seed] == ps[seed] for seed in ns)
    claim = PairedClaim("delay", ps, ns, "difference")
    with pytest.raises(ValueError, match=r"seed 1: design value .* is not a number"):
        compare_claims({"c": claim}, family=["c"], alpha=0.05)
    plain = {seed: float(seed) for seed in ns}
    for design, baseline, side in ((plain, ns, "baseline"), (ps, plain, "design")):
        claim = PairedClaim("delay", design, baseline, "difference")
        with pytest.raises(
            ValueError, match=rf"seed 1: {side} value .* is not a number"
        ):
            compare_claims({"c": claim}, family=["c"], alpha=0.05)


@pytest.mark.parametrize(
    "value", [np.timedelta64(1, "s"), np.datetime64(1, "s"), np.complex128(1)]
)
def test_a_numpy_value_that_is_not_a_real_number_is_refused(value):
    claim = PairedClaim("test", {1: 1.0, 2: 2.0}, {1: value, 2: 0.0}, "difference")
    with pytest.raises(ValueError, match=r"seed 1: baseline value .* is not a number"):
        compare_claims({"c": claim}, family=["c"], alpha=0.05)
