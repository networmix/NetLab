"""Exact loss and convergence metrics of the time studies in an answers document."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction

TIME_METRICS_VERSION = "1"
Exact = int | Fraction


@dataclass(frozen=True)
class TimeMetrics:
    """Loss in rate × time units and convergence in time units, or None."""

    worst_loss: Exact | None
    weighted_loss: Exact | None
    largest_convergence: Exact | None


def _exact(value: int | str) -> Exact:
    from netlab_model import read_fraction

    return value if isinstance(value, int) else read_fraction(value)


def _covered_loss(row: dict) -> Fraction | None:
    """Sum each leaf's loss for the observed period of a checked time run."""
    from netlab_model import read_fraction

    run = row["run"]
    if run.get("status") == "incomplete_baseline":
        return None
    covered = run["covered"]
    return sum(
        (
            read_fraction(leaf["volume"])
            for leaf in row["loss"]
            if leaf["period"] == covered
        ),
        Fraction(0),
    )


def time_metrics(document: Mapping[str, object]) -> dict[str, list[TimeMetrics]]:
    """Each time question's metrics, one per study, from a NetLab-Model answers document.

    NetLab-Model checks the whole document first, so a run whose
    covered-period loss rows are missing is refused at its place, not read as
    no loss.
    """
    from netlab_model import build_answers

    checked = build_answers(document)
    return {
        answer["question"]: [
            _study_metrics(study) for study in answer["result"]["studies"]
        ]
        for answer in checked["answers"]
        if answer["type"] == "loss_over_time"
    }


def _study_metrics(study: dict) -> TimeMetrics:
    """Reduce one checked time study, using only full-window loss."""
    from netlab_model import read_fraction

    weight_total = Fraction(0)
    weighted = Fraction(0)
    worst: Exact = 0
    latest: Exact = 0
    loss_established = convergence_established = True
    for row in study["runs"]:
        case = row["case"]
        weight = read_fraction(case["chance"] if "chance" in case else case["count"])
        if not weight:
            continue
        weight_total += weight
        covered = row["run"]["covered"]
        loss = _covered_loss(row) if covered == [0, row["run"]["horizon"]] else None
        if loss is not None:
            weighted += weight * loss
            worst = max(worst, loss)
        else:
            loss_established = False
        start = row["convergence"].get("start")
        if start is None:
            convergence_established = False
        else:
            latest = max(latest, _exact(start))
    if not weight_total:
        return TimeMetrics(None, None, None)
    if isinstance(worst, Fraction) and worst.denominator == 1:
        worst = worst.numerator
    return TimeMetrics(
        worst if loss_established else None,
        weighted / weight_total if loss_established else None,
        latest if convergence_established else None,
    )
