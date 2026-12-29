"""Check metrics against independent calculations and scaling invariants."""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest
from scipy import stats

from netlab.metrics.bandwidth import DeliveryObservation, bandwidth_availability
from netlab.metrics.paired import holm_adjust, paired_comparison
from netlab.metrics.path_stretch import (
    PathDraw,
    PathObservation,
    case_p99,
    latency_stretch,
)


def _difference(a, b):
    """Paired Student inference on differences at the 5% level."""
    return paired_comparison(
        dict(enumerate(a.tolist())),
        dict(enumerate(b.tolist())),
        normalization="difference",
        alpha=0.05,
    )


@pytest.mark.parametrize(
    "n", [1, 2, 3, 10, 11, 20, 21, 100, 101, 1000, 1001, 10000, 10001]
)
def test_bandwidth_probability_matches_counting_oracle(n):
    samples = list(range(n))
    reference = max(n - 1, 1)
    actual = bandwidth_availability(map(DeliveryObservation, samples), reference)
    assert actual is not None
    for p in (Fraction(1, 2), Fraction(0.95).limit_denominator(), Fraction(999, 1000)):
        expected = max(x for x in samples if Fraction(n - x, n) >= p) / reference
        assert actual.bw_at(p) == expected, (n, p, expected)


def test_bandwidth_replicating_empirical_distribution_is_invariant():
    values = list(range(20))
    one = bandwidth_availability(map(DeliveryObservation, values), 19)
    repeat = bandwidth_availability(
        (DeliveryObservation(value, 3) for value in values), 19
    )
    assert one is not None and repeat is not None
    assert one.thresholds == repeat.thresholds
    assert one.event_shares == repeat.event_shares
    assert one.event_area == repeat.event_area


def test_empirical_survival_on_random_grids():
    rng = np.random.default_rng(744)
    for _ in range(100):
        samples = rng.integers(0, 30, size=int(rng.integers(1, 100)))
        actual = bandwidth_availability(map(DeliveryObservation, samples), 30)
        assert actual is not None
        assert actual.thresholds == tuple(sorted({x / 30 for x in samples}))
        expected = [(samples >= share * 30).mean() for share in actual.thresholds]
        np.testing.assert_allclose(actual.event_shares, expected)


def test_paired_statistics_against_scipy_and_scale_invariance():
    rng = np.random.default_rng(745)
    for n in [3, 5, 10, 50]:
        for scale in [1e-150, 1e-15, 1, 1e15, 1e150]:
            a, b = rng.normal(size=(2, n)) * scale
            actual = _difference(a, b)
            expected = stats.ttest_rel(a, b)
            np.testing.assert_allclose(actual["t_stat"], expected.statistic, rtol=1e-12)
            np.testing.assert_allclose(actual["p"], expected.pvalue, rtol=1e-12)
            ci = expected.confidence_interval()
            np.testing.assert_allclose(
                [actual["ci_low"] / scale, actual["ci_high"] / scale],
                [ci.low / scale, ci.high / scale],
                rtol=1e-12,
            )


def test_holm_matches_hand_calculation():
    # The unavailable claim still counts; the running maximum of .04, .09, .08 is .04, .09, .09.
    result = holm_adjust([("c", 0.04), ("a", 0.01), ("b", 0.03), ("missing", None)])
    assert result["a"] == pytest.approx(0.04)
    assert result["b"] == result["c"] == pytest.approx(0.09)
    assert result["missing"] is None


@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_inference_remains_valid_at_extreme_measurement_scales(scale):
    sample = np.array([1.0, 2.0, 4.0, 8.0])
    original = _difference(sample, np.zeros(4))
    scaled = _difference(sample * scale, np.zeros(4))
    assert scaled["p"] == pytest.approx(original["p"])
    assert scaled["t_stat"] == pytest.approx(original["t_stat"])
    assert scaled["status"] == "tested"


def test_constant_decimal_difference_is_detected_exactly():
    assert _difference(np.full(3, 0.1), np.zeros(3))["status"] == "zero spread"


@pytest.mark.parametrize(
    "values", [[("x", 0.1), ("x", 0.2)], [("x", math.inf)], [("x", -0.1)]]
)
def test_holm_rejects_ambiguous_or_invalid_family(values):
    with pytest.raises(ValueError):
        holm_adjust(values)


def test_latency_metrics_ignore_cost_measurement_units():
    def evaluate(scale):
        return latency_stretch(
            [PathObservation("pair", 2 * scale, 10)],
            [PathDraw([PathObservation("pair", 4 * scale, 10)], 1)],
            shortest={"pair": 2 * scale},
        ).failures

    assert evaluate(10**12) == evaluate(1)


def test_latency_weighted_tails_against_explicit_volume_replication():
    rng = np.random.default_rng(746)
    for _ in range(100):
        costs = rng.integers(1, 20, 5)
        weights = rng.integers(1, 30, 5)
        flows = [
            PathObservation("pair", int(cost), int(weight))
            for cost, weight in zip(costs, weights, strict=True)
        ]
        values = sorted(
            int(c) for c, w in zip(costs, weights, strict=True) for _ in range(int(w))
        )
        result = latency_stretch(
            [PathObservation("pair", 1, 1)],
            [PathDraw(flows, 1)],
            shortest={"pair": 1},
        ).failures
        assert result is not None
        for key, q in [
            ("p50", Fraction(1, 2)),
            ("p95", Fraction(95, 100)),
            ("p99", Fraction(99, 100)),
        ]:
            expected = values[math.ceil(len(values) * q) - 1]
            assert result[key] == expected
        assert result["WES"] == pytest.approx(sum(v - 1 for v in values) / len(values))
        assert result["best_path_share"] == pytest.approx(
            sum(v == 1 for v in values) / len(values)
        )


def test_stretch_tells_apart_costs_that_numpy_rounds_to_one():
    reference = 2**120
    paths = [
        PathObservation("pair", np.float64(reference), 1),
        PathObservation("pair", reference + 2**61 - 1, 99),
    ]
    assert paths[0].cost == paths[1].cost
    for order in (paths, paths[::-1]):
        result = latency_stretch(
            [PathObservation("pair", reference, 1)],
            [PathDraw(order)],
            shortest={"pair": reference},
        ).failures
        assert result is not None
        assert result["best_path_share"] == 0.01


def test_stretch_is_exact_for_numpy_costs_and_references():
    primes = (101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167)
    # (d+1)/d - 1 is 1/d. The sum's denominator exceeds fixed-width int64.
    expected = float(sum(Fraction(1, d) for d in primes) / len(primes))
    for number in (int, np.int64, np.float32, lambda x: Fraction(np.int64(x))):
        healthy = [PathObservation(i, number(d), 1) for i, d in enumerate(primes)]
        paths = [PathObservation(i, number(d + 1), 1) for i, d in enumerate(primes)]
        result = latency_stretch(
            healthy,
            [PathDraw(paths)],
            shortest={i: number(d) for i, d in enumerate(primes)},
        )
        assert result.failures is not None
        assert result.failures["WES"] == expected


class _BareFloat(float):
    """A float that has no hash."""

    __hash__ = None  # pyright: ignore[reportAssignmentType]


@pytest.mark.parametrize(
    "number",
    [
        lambda n: Fraction(np.int64(n), np.int64(4)),
        lambda n: Fraction(np.uint64(n), np.uint64(4)),
        lambda n: _BareFloat(n / 4),
    ],
)
def test_stretch_takes_numbers_without_a_hash(number):
    # 11/4 over 7/4 is 11/7, with either argument as the special number.
    for cost, reference in ((number(11), 1.75), (2.75, number(7))):
        path = PathObservation("pair", cost, 1)
        assert case_p99([path], {"pair": reference}) == Fraction(11, 7)
