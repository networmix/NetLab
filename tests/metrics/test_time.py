from fractions import Fraction

from netlab.metrics.time import TimeMetrics, _covered_loss, _study_metrics


def _run(*volumes, weight, end=4, status="completed", convergence=3):
    return {
        "case": {"count": weight, "causes": []},
        "context": {"question": "timed", "case": 0},
        "events": [],
        "run": {
            "covered": [0, end],
            "horizon": 4,
            "status": status,
            "time_unit": "s",
            "rate_unit": "Gb/s",
        },
        "loss": [
            *({"period": [0, end], "volume": volume} for volume in volumes),
            {"period": [0, 1], "volume": 10},
        ],
        "convergence": {"stable_from": convergence},
    }


def test_covered_loss_is_exact_and_worst_loss_keeps_integer_serialization():
    four = _run("5/2", "3/2", weight=2)
    ten = _run(10, weight=1)
    assert _covered_loss(four) == Fraction(4)
    assert type(_covered_loss(four)) is Fraction
    result = _study_metrics({}, {"runs": [four, ten]})
    assert result == TimeMetrics(10, Fraction(6), 3)
    assert type(result.worst_loss) is int
    assert type(result.weighted_loss) is Fraction


def test_full_window_loss_and_certified_convergence_are_independent():
    full = _run("5/2", weight=1, convergence=None)
    partial = _run("3/5", weight=1, end=2, status="deadline_exceeded")
    masked = _run(weight=0, status="incomplete_baseline", convergence=None)
    assert _covered_loss(partial) == Fraction(3, 5)
    assert _covered_loss(masked) is None
    assert _study_metrics({}, {"runs": [full, masked]}) == TimeMetrics(
        Fraction(5, 2), Fraction(5, 2), None
    )
    assert _study_metrics({}, {"runs": [partial, masked]}) == TimeMetrics(None, None, 3)
    assert _study_metrics({}, {"runs": [masked]}) == TimeMetrics(None, None, None)


def test_a_full_window_with_no_loss_has_exact_zero():
    row = _run(weight=1)
    row["loss"] = []
    assert _covered_loss(row) == Fraction(0)
    assert _study_metrics({}, {"runs": [row]}) == TimeMetrics(0, Fraction(0), 3)
