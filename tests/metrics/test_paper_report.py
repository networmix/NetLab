"""Hand-derived observations for the paper's report."""

from __future__ import annotations

import math
from dataclasses import fields
from fractions import Fraction
from itertools import product

import pytest

from netlab.metrics.bandwidth import (
    DeliveryObservation,
    _availability,
    bandwidth_availability,
)
from netlab.metrics.cost_rates import (
    CostPowerObservation,
    CostPowerRates,
    cost_power_rates,
)
from netlab.metrics.paired import (
    PairedClaim,
    compare_claims,
    holm_adjust,
    paired_comparison,
)
from netlab.metrics.path_stretch import (
    STRETCH_REFERENCE,
    PathDraw,
    PathObservation,
    latency_stretch,
)


def test_toy_reference_shares():
    curve = bandwidth_availability(
        [DeliveryObservation(3200), DeliveryObservation(4800)], 6000
    )
    assert curve is not None
    assert curve.thresholds == (8 / 15, 4 / 5)
    assert curve.event_shares == (1, 0.5)


def test_healthy_draws_count_but_reference_does_not():
    curve = bandwidth_availability(
        [DeliveryObservation(100, 2), DeliveryObservation(80), DeliveryObservation(50)],
        100,
    )
    assert curve is not None
    assert curve.draw_count == 4
    assert curve.event_area == pytest.approx(0.825)
    assert curve.thresholds == (0.5, 0.8, 1)
    assert curve.event_shares == (1, 0.75, 0.5)
    assert [curve.bw_at(p) for p in (0.5, 0.75, 1)] == [1, 0.8, 0.5]


@pytest.mark.parametrize(
    ("n", "p", "expected"),
    [
        (999, 0.999, 0.2),
        (1000, 0.999, 0.3),
        (999, 0.9999, 0.2),
        (1000, 0.9999, 0.2),
    ],
)
def test_exact_tail_rank(n, p, expected):
    curve = bandwidth_availability(
        [
            DeliveryObservation(20),
            DeliveryObservation(30),
            DeliveryObservation(100, n - 2),
        ],
        100,
    )
    assert curve is not None
    assert curve.bw_at(p) == expected


def test_exact_rank_survives_two_equal_display_thresholds():
    n = 2**28
    low, high = Fraction(n, 2 * n + 1), Fraction(n + 1, 2 * n + 3)
    curve = _availability([(low, 1), (high, 1)])
    # One draw at or above the top half includes only the higher share.
    # Just above half requires both draws and selects the lower share.
    assert curve._bw_at(Fraction(1, 2)) == high
    assert curve._bw_at(Fraction(51, 100)) == low
    assert curve.thresholds == (float(low),)
    assert curve.event_shares == (1.0,)


def test_single_router_reference_is_not_a_draw():
    # A minimal draw set with the documented mean: 28 * .654321.
    curve = bandwidth_availability([DeliveryObservation(0.654321, 28)], 1)
    assert curve is not None
    assert curve.draw_count == 28
    assert curve.event_area == pytest.approx(0.654321)
    assert (28 * 0.654321 + 1) / 29 == pytest.approx(0.6662409655)


def test_availability_boundaries():
    assert bandwidth_availability([], 100) is None
    assert bandwidth_availability([DeliveryObservation(80, None)], 100) is None
    assert bandwidth_availability([DeliveryObservation(80)], 0) is None
    assert bandwidth_availability([DeliveryObservation(80)], None) is None
    assert (
        bandwidth_availability(
            [DeliveryObservation(None), DeliveryObservation(80)], 100
        )
        is None
    )
    for delivered, expected in ((80, 0.8), (0, 0), (100, 1), (200, 1)):
        curve = bandwidth_availability(
            [DeliveryObservation(delivered), DeliveryObservation(None, 0)], 100
        )
        assert curve is not None
        assert curve.event_area == curve.bw_at(1) == expected
    with pytest.raises(ValueError, match="occurrences must be a nonnegative integer"):
        bandwidth_availability([DeliveryObservation(80, -1)], 100)
    with pytest.raises(
        ValueError, match="delivered volume must be finite and nonnegative"
    ):
        bandwidth_availability([DeliveryObservation(float("inf"))], 100)


def test_cost_per_delivery_witness():
    assert cost_power_rates(
        [CostPowerObservation(1000, 100, 100, 0.8)]
    ) == CostPowerRates(10, 1, 12.5, 1.25)


def test_cost_and_power_median_after_division():
    seeds = [
        CostPowerObservation(cost, 2 * cost, offered, bw)
        for cost, offered, bw in (
            (1, 1, 1),
            (100, 10, 0.5),
            (101, 100, 1),
        )
    ]
    assert cost_power_rates(seeds) == CostPowerRates(1.01, 2.02, 1.01, 2.02)


def test_cost_power_boundaries():
    assert cost_power_rates([]) == CostPowerRates(None, None, None, None)
    assert cost_power_rates([CostPowerObservation(0, None, 100, 0)]) == CostPowerRates(
        0, None, math.inf, None
    )
    assert cost_power_rates(
        [
            CostPowerObservation(100, 200, 100, 1),
            CostPowerObservation(100, 200, 100, None),
        ]
    ) == CostPowerRates(1, 2, None, None)
    assert cost_power_rates([CostPowerObservation(0, 0, 0, 1)]) == CostPowerRates(
        None,
        None,
        None,
        None,
    )


def test_diamond_path_percentiles():
    report = latency_stretch(
        [
            PathObservation("pair", 2, 5),
            PathObservation("pair", 4, 11),
        ],
        [],
        shortest={"pair": 2},
    )
    assert report.healthy == {
        "p50": 2,
        "p95": 2,
        "p99": 2,
        "SLO_1_2": 5 / 16,
        "SLO_1_5": 5 / 16,
        "best_path_share": 5 / 16,
        "WES": 11 / 16,
        "reference_coverage": 1,
    }
    assert (5 * 1 + 11 * 2) / 16 == 27 / 16
    assert report.failures is None
    assert not report.draws


def test_long_paths_survive_volume_percentile():
    report = latency_stretch(
        [PathObservation("pair", 1, 98), PathObservation("pair", 8, 2)],
        [],
        shortest={"pair": 1},
    )
    assert report.healthy is not None
    assert report.healthy["p99"] == 8
    assert (98 + 2 * 8) / 100 == 1.14


def test_the_reference_is_the_least_healthy_path_cost():
    # The pair's least healthy path costs 2; its traffic used a path of cost
    # 4, and after a failure half of it one of cost 8. The cheapest path that
    # carried traffic (4) is not a reference: p99 is 2, then 4.
    healthy = [PathObservation("pair", 4, 10)]
    draws = [PathDraw([PathObservation("pair", 4, 5), PathObservation("pair", 8, 5)])]
    stretch = latency_stretch(healthy, draws, shortest={"pair": 2})
    assert stretch.healthy is not None and stretch.failures is not None
    assert (stretch.healthy["p99"], stretch.failures["p99"]) == (2, 4)
    assert STRETCH_REFERENCE == "least_healthy_path_cost"
    with pytest.raises(TypeError, match="shortest"):
        latency_stretch(healthy, draws)  # type: ignore[call-arg]
    with pytest.raises(TypeError, match="reading"):
        latency_stretch(healthy, draws, reading="forward", shortest={})  # type: ignore[call-arg]


def test_stretch_compares_path_costs_with_the_reference_exactly():
    # 10 units at the reference cost 1,500,000,001 and 5 at one more: the
    # best-path share is 10/15, and only 6/5 itself is within SLO 1.2.
    big = 1_500_000_001
    paths = [PathObservation("p", big, 10), PathObservation("p", big + 1, 5)]
    result = latency_stretch(paths, [PathDraw(paths)], shortest={"p": big})
    assert result.healthy is not None
    assert result.healthy["best_path_share"] == 2 / 3
    assert result.healthy["WES"] == 1 / (3 * big)
    edge = [PathObservation("p", 6 * big, 1), PathObservation("p", 6 * big + 1, 1)]
    result = latency_stretch(edge, [], shortest={"p": 5 * big})
    assert result.healthy is not None and result.healthy["SLO_1_2"] == 1 / 2


def test_path_observation_is_a_delivered_path_cost():
    # Readers decide the report kind; an observation is always an actual path.
    assert [item.name for item in fields(PathObservation)] == [
        "pair",
        "cost",
        "delivered",
    ]
    real = [PathObservation("S:T", 5, 2)]
    curve = latency_stretch(real, [PathDraw(real)], shortest={"S:T": 3})
    assert curve.failures is not None and curve.failures["p99"] == 5 / 3
    missing = latency_stretch(
        real,
        [PathDraw([PathObservation("S:T", None, 2)])],
        shortest={"S:T": 3},
    )
    assert missing.failures is None and missing.draws == ((None, 1),)


def test_latency_boundaries():
    good = [PathObservation("a", 3, 1)]
    long = [PathObservation("a", 12, 100)]
    assert latency_stretch([], [], shortest={"a": 3}).healthy is None
    # A pair without a reference has no stretch.
    assert latency_stretch(good, [PathDraw(good)], shortest={}).failures is None
    assert (
        latency_stretch(
            good, [PathDraw(good), PathDraw(None)], shortest={"a": 3}
        ).failures
        is None
    )
    assert (
        latency_stretch(
            good,
            [PathDraw(good), PathDraw([PathObservation("a", None, 2)])],
            shortest={"a": 3},
        ).failures
        is None
    )
    report = latency_stretch(
        good,
        [PathDraw(good, 3), PathDraw(long, 2), PathDraw([]), PathDraw(None, 0)],
        shortest={"a": 3},
    )
    assert report.healthy is not None and report.failures is not None
    assert report.healthy["p99"] == report.failures["p99"] == 1
    assert report.draws[-1] == (None, 1)
    assert report.draws[1][1] == 2
    no_count = latency_stretch(
        good, [PathDraw(good), PathDraw(good, None)], shortest={"a": 3}
    )
    assert no_count.healthy is not None and no_count.failures is None


RATIOS = dict(enumerate((1.02, 1.04, 1.03, 1.05, 1.01)))
REFERENCE = dict.fromkeys(RATIOS, 1.0)


def test_paired_ratio_student_witness():
    result = paired_comparison(RATIOS, REFERENCE, normalization="ratio", alpha=0.05)
    assert (
        result["assumption"]
        == "Paired Student inference at n=5 assumes normality of paired differences."
    )
    assert result["status"] == "tested" and result["n"] == 5
    assert result["median"] == 1.03
    assert result["mean_diff"] == pytest.approx(0.03)
    assert result["t_stat"] == pytest.approx(4.2426406871)
    assert result["p"] == pytest.approx(0.01323559956)
    assert (result["ci_low"], result["ci_high"]) == pytest.approx(
        (1.0103675684, 1.0496324316)
    )
    assert result["equivalence_p"] is None


@pytest.mark.parametrize(
    ("margin", "expected_p", "conclusion"),
    [
        (0.05, 0.02371032779, "on par"),
        (0.04, 0.11509982054, "equivalence not shown"),
    ],
)
def test_paired_tost_witness(margin, expected_p, conclusion):
    claim = PairedClaim("area", RATIOS, REFERENCE, "ratio", margin)
    result = compare_claims({"claim": claim}, family=["claim"], alpha=0.05)["claim"]
    assert result["p"] == pytest.approx(expected_p) and result["p_adj"] == result["p"]
    assert result["conclusion"] == conclusion
    assert result["equivalence_margin"] == margin
    assert result["t_stat"] == pytest.approx((margin - 0.03) / (0.01 / 2**0.5))


def test_paired_empty_single_missing_and_constant():
    for design, baseline, n in (
        ({}, {}, 0),
        ({1: 1.1}, {1: 1}, 1),
        ({1: 2, 2: None}, {1: 1, 2: 1}, 2),
    ):
        result = paired_comparison(design, baseline, normalization="ratio", alpha=0.05)
        assert result["n"] == n and result["p"] is None
        assert result["status"] == "not established"
    result = paired_comparison(
        dict(enumerate((0.03, 0.13, 0.23, 0.33, 0.43))),
        dict(enumerate((0, 0.1, 0.2, 0.3, 0.4))),
        normalization="difference",
        alpha=0.05,
        margin=0.1,
    )
    assert result["status"] == "zero spread" and result["median"] == pytest.approx(0.03)
    assert result["mean_diff"] == pytest.approx(0.03)
    assert all(
        result[field] is None
        for field in ("p", "equivalence_p", "t_stat", "ci_low", "ci_high")
    )


def test_paired_unclaimed_equivalence():
    claim = PairedClaim(
        "area", dict(enumerate((0.98, 1.02, 1.01, 0.99, 1.0))), REFERENCE, "ratio"
    )
    result = compare_claims({"claim": claim}, family="per_metric", alpha=0.05)["claim"]
    assert result["conclusion"] == "no difference shown"


def test_exact_rank_limit_at_five_pairs():
    signed_sums = [
        sum(rank * sign for rank, sign in enumerate(signs, 1))
        for signs in product((-1, 1), repeat=5)
    ]
    assert signed_sums.count(-15) + signed_sums.count(15) == 2
    assert sum(abs(total) >= 15 for total in signed_sums) / len(signed_sums) == 0.0625


def test_holm_step_down_witness():
    expected = {"a": 0.012, "b": 0.06, "c": 0.2}
    assert holm_adjust([("c", 0.2), ("a", 0.004), ("b", 0.03)]) == pytest.approx(
        expected
    )
    assert holm_adjust([("a", 0.03), ("b", 0.031), ("c", 0.99)]) == pytest.approx(
        {"a": 0.09, "b": 0.09, "c": 0.99}
    )


def test_holm_declared_family_size():
    assert holm_adjust([("a", 0.004), ("b", 0.03), ("c", None)]) == {
        "a": 0.012,
        "b": 0.06,
        "c": None,
    }
    values = [("a", 0.004), ("b", 0.03), ("c", 0.2)]
    assert holm_adjust([*values, ("d", None), ("e", None), ("f", None)])["a"] == 0.024
    assert holm_adjust([]) == {}
    with pytest.raises(ValueError, match="Holm test identifiers must be unique"):
        holm_adjust([("a", 0.01), ("a", None)])


def test_holm_named_and_per_metric_retain_unestablished_claims():
    signal = PairedClaim("area", RATIOS, REFERENCE, "ratio")
    zero = PairedClaim("area", REFERENCE, REFERENCE, "ratio")
    missing = PairedClaim("latency", {}, REFERENCE, "difference")
    claims = {"signal": signal, "zero": zero, "missing": missing}
    per_metric = compare_claims(claims, family="per_metric", alpha=0.05)
    named = compare_claims(claims, family=list(claims), alpha=0.05)
    assert per_metric["signal"]["p_adj"] == pytest.approx(2 * 0.01323559956)
    assert named["signal"]["p_adj"] == pytest.approx(3 * 0.01323559956)
    for result in (per_metric, named):
        assert (
            result["zero"]["conclusion"] == "zero spread"
            and result["zero"]["p_adj"] is None
        )
        assert (
            result["missing"]["conclusion"] == "not established"
            and result["missing"]["p_adj"] is None
        )
    with pytest.raises(
        ValueError, match="family must list each named claim exactly once"
    ):
        compare_claims(claims, family=["signal", "zero"], alpha=0.05)


def test_paired_order_not_pooled_order():
    designs = [[1, 0.9, 0.4], [0.8, 0.8, 0.8], [0.6, 0.7, 1]]
    medians, areas = [], []
    for design in designs:
        paired = paired_comparison(
            dict(enumerate(design)),
            {0: 1, 1: 1, 2: 1},
            normalization="ratio",
            alpha=0.05,
        )
        curve = bandwidth_availability(
            [
                DeliveryObservation(value, count)
                for value, count in zip(design, [1, 1, 10], strict=True)
            ],
            1,
        )
        assert curve is not None
        medians.append(paired["median"])
        areas.append(curve.event_area)
    assert medians == [0.9, 0.8, 0.7]
    assert areas == pytest.approx([5.9 / 12, 0.8, 11.3 / 12])


@pytest.mark.parametrize("equivalence", [False, True])
def test_claim_conclusion_uses_holm_not_raw_p(equivalence):
    # With df=1 the t distribution is Cauchy, so these t scores give p=.03.
    if equivalence:
        signal = PairedClaim(
            "area",
            {1: -1.0, 2: 1.0},
            {1: 0.0, 2: 0.0},
            "difference",
            1.0 / math.tan(math.pi * 0.03),
        )
        raw_claim = "on par"
        adjusted_claim = "equivalence not shown"
    else:
        t = 1.0 / math.tan(math.pi * 0.03 / 2)
        signal = PairedClaim(
            "area", {1: t - 1, 2: t + 1}, {1: 0.0, 2: 0.0}, "difference"
        )
        raw_claim = "difference shown"
        adjusted_claim = "no difference shown"
    missing = PairedClaim("area", {}, {}, "difference")
    assert (
        compare_claims({"signal": signal}, family=["signal"], alpha=0.05)["signal"][
            "conclusion"
        ]
        == raw_claim
    )
    claims = {"signal": signal, "unknown_a": missing, "unknown_b": missing}
    result = compare_claims(claims, family=list(claims), alpha=0.05)["signal"]
    assert result["p"] == pytest.approx(0.03)
    assert result["p_adj"] == pytest.approx(0.09)
    assert result["conclusion"] == adjusted_claim


def test_cost_power_preserves_infinite_reliable_denominator_at_the_median():
    finite = CostPowerObservation(1000, 100, 100, 0.8)
    failed = CostPowerObservation(1000, 100, 100, 0)
    assert cost_power_rates([failed]) == CostPowerRates(10, 1, math.inf, math.inf)
    assert cost_power_rates([finite] * 4 + [failed]) == CostPowerRates(
        10, 1, 12.5, 1.25
    )
    assert cost_power_rates([finite, failed]).cost_per_reliable_delivery == math.inf
