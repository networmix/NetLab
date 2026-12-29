"""What each scalar reading of a study report means and how two of them compare."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from .paired import Normalization

Quantity = Literal[
    "rate",
    "volume",
    "time",
    "share",
    "count",
    "stretch",
    "excess stretch",
    "scale",
    "price",
    "power",
]


@dataclass(frozen=True, slots=True)
class Metric:
    """One scalar reading, under the name that claims and ``compare`` use.

    ``better`` says which direction is an improvement, or None if neither is by
    itself. ``normalization`` is how two variants compare without a claim: by the
    geometric mean of the ratios, or by the mean difference where zero is an ordinary
    value. ``question`` is the
    type of question that has the reading, and ``needs`` the report fields without
    which it cannot be asked for.
    """

    name: str
    label: str
    quantity: Quantity
    better: Literal["higher", "lower"] | None
    normalization: Normalization
    question: str
    needs: tuple[str, ...]
    version: str


_RATIOS = {"rate", "stretch", "scale", "price", "power"}
_PHASES = {"healthy": "without failures", "failure": "failures"}

_Facts = tuple[str, Quantity, Literal["higher", "lower"] | None]
_FACTS: dict[str, _Facts] = {
    "delivered": ("delivery without failures", "rate", "higher"),
    "alpha_star": ("scale without failures", "scale", "higher"),
    "bac.area": ("BAC", "share", "higher"),
    "draw_losses.loss_probability": ("share of draws losing traffic", "share", "lower"),
    "draw_losses.lost_volume_ratio": ("share of the volume lost", "share", "lower"),
    "draw_losses.worst_lost_ratio": (
        "greatest share of the demand lost in a draw",
        "share",
        "lower",
    ),
    "draw_losses.violation_rate": ("share of draws breaking a limit", "share", "lower"),
    "cost_power.cost_per_healthy_delivery": (
        "CAPEX per delivery without failures",
        "price",
        "lower",
    ),
    "cost_power.power_per_healthy_delivery": (
        "W per delivery without failures",
        "power",
        "lower",
    ),
    "cost_power.cost_per_reliable_delivery": (
        "CAPEX per reliable delivery",
        "price",
        "lower",
    ),
    "cost_power.power_per_reliable_delivery": (
        "W per reliable delivery",
        "power",
        "lower",
    ),
    "time_metrics.worst_loss": ("worst loss", "volume", "lower"),
    "time_metrics.weighted_loss": ("weighted loss", "volume", "lower"),
    "time_metrics.largest_convergence": (
        "largest convergence time",
        "time",
        "lower",
    ),
    "campaigns.finished": (
        "share of runs with the campaign finished",
        "share",
        "higher",
    ),
    "campaigns.closed": ("share of runs with the campaign closed", "share", "lower"),
    "campaigns.time_to_finish": ("mean time to finish", "time", "lower"),
    "campaigns.mean_affected": ("mean affected targets", "count", "lower"),
    "campaigns.most_affected": ("most affected targets", "count", "lower"),
    "campaigns.mean_sick": ("mean unhealthy time", "time", "lower"),
    "campaigns.most_values": ("most values at once", "count", None),
    "campaigns.mean_mixed": ("mean time with several values", "time", None),
    "maintenance.mean_done": ("mean tasks done", "count", "higher"),
    "maintenance.mean_left": ("mean tasks left", "count", "lower"),
    "maintenance.mean_interrupted": (
        "mean interruptions by failures",
        "count",
        "lower",
    ),
    "maintenance.mean_end": ("mean end of the work", "time", "lower"),
    "maintenance.mean_waited": ("mean waits of all tasks", "time", "lower"),
    "maintenance.max_concurrent": ("maximum simultaneous tasks", "count", None),
    "health.mean_broken": ("mean unhealthy groups", "count", "lower"),
    "health.mean_unhealthy": ("mean time with an unhealthy group", "time", "lower"),
    "health.mean_drained": (
        "mean time with a group drained by automation",
        "time",
        None,
    ),
    "finish_by.in_time": ("share of runs that met finish_by", "share", "higher"),
    "finish_by.left": (
        "share of runs that left work or closed a campaign",
        "share",
        "lower",
    ),
    "finish_by.mean_late": ("mean time after finish_by", "time", "lower"),
    "finish_by.most_late": ("most time after finish_by", "time", "lower"),
}
_STRETCH_FACTS: dict[str, tuple[Quantity, Literal["higher", "lower"]]] = {
    "p50": ("stretch", "lower"),
    "p95": ("stretch", "lower"),
    "p99": ("stretch", "lower"),
    "SLO_1_2": ("share", "higher"),
    "SLO_1_5": ("share", "higher"),
    "best_path_share": ("share", "higher"),
    "WES": ("excess stretch", "lower"),
}


def _facts(name: str) -> _Facts:
    if name in _FACTS:
        return _FACTS[name]
    kind, _, part = name.partition(".")
    if kind == "bac":
        return f"BW@{_level(part)}", "share", "higher"
    if kind == "draw_losses":
        label = f"demand satisfied in {_level(part)}% of draws with positive demand"
        return label, "share", "higher"
    phase, _, statistic = part.partition("_")
    return (
        f"stretch {statistic}, {_PHASES[phase]}",
        *_STRETCH_FACTS[statistic],
    )


def _level(part: str) -> str:
    return part.rpartition("_at_")[2].replace("_", ".")


def metric(name: str) -> Metric:
    """Read the facts of one scalar reading, such as ``bac.bw_at_90``."""
    from ..study import _REQUIRED, _VERSIONS, _metric_question

    kind = name.partition(".")[0]
    label, quantity, better = _facts(name)
    return Metric(
        name,
        label,
        quantity,
        better,
        "log_ratio" if quantity in _RATIOS else "difference",
        _metric_question(kind),
        _REQUIRED[kind],
        _VERSIONS[kind],
    )


def catalog(
    metrics: Iterable[str] | None = None, *, bw_levels: Sequence[float] = ()
) -> tuple[Metric, ...]:
    """List the scalar readings of these study metrics, or of all of them.

    ``bw_levels`` adds the readings at these shares of the cases or draws, as the
    field of the same name in a study report does.
    """
    from ..study import _REQUIRED, _levels, _scalar_metrics

    chosen = tuple(_REQUIRED) if metrics is None else tuple(metrics)
    if unknown := [name for name in chosen if name not in _REQUIRED]:
        raise ValueError(f"Unknown study metric {unknown[0]!r}")
    return tuple(map(metric, _scalar_metrics(chosen, _levels(bw_levels))))
