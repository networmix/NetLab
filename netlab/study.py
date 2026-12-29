"""Read observations and compare published rows against an independent plan."""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from concurrent.futures import CancelledError
from copy import deepcopy
from dataclasses import asdict, dataclass, fields, replace
from decimal import Decimal
from fractions import Fraction
from functools import cache
from itertools import chain
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from typing import TYPE_CHECKING, Any, Literal, NotRequired, TypeAlias, TypedDict, cast

from ._draws import Draws, compare_draws, draws_demand, read_draws
from ._run_course import NEEDS_RECOVERY, convergence_reason
from ._study_records import StudyRecords
from .failure_law import _resolved_law
from .inputs import _init_input_staging, _SourceVersions
from .jobs import (
    Coordinate,
    ModelJob,
    _input,
    _job_coordinates,
    _normalize_job,
    _plain,
    _prepare_model,
    _table_inputs,
    _time_defaults,
)
from .metrics.campaign import (
    CAMPAIGN_FIELDS,
    CAMPAIGN_METRICS_VERSION,
    campaign_metrics,
    partial_window,
)
from .metrics.cost_rates import (
    COST_POWER_RATES_VERSION,
    CostPowerObservation,
    CostPowerRates,
    cost_power_rates,
)
from .metrics.losses import DRAW_LOSSES_VERSION, check_significance, study_losses
from .metrics.model import (
    _STRETCH,
    BANDWIDTH_AVAILABILITY_VERSION,
    DRAWN_DEMAND,
    _case_groups,
    _healthy_delivery,
    _outcome,
    _placement_availability,
    _placement_latency,
    _published,
    _study_index,
    equipment_totals,
    reference_name,
)
from .metrics.path_stretch import STRETCH_REFERENCE
from .metrics.time import TIME_METRICS_VERSION
from .metrics.work import (
    FINISH_FIELDS,
    FINISH_METRICS_VERSION,
    HEALTH_FIELDS,
    HEALTH_METRICS_VERSION,
    MAINTENANCE_FIELDS,
    MAINTENANCE_METRICS_VERSION,
    finish_metrics,
    health_metrics,
    maintenance_metrics,
)
from .results import (
    Quantity,
    Run,
    StaticSelection,
    TimeStudy,
    _normalize_static_outputs,
    _normalize_time_outputs,
    _takes_nothing,
    _time_settings,
)
from .run_record import _digest, _located, _same_typed, read_run
from .tasks import TaskQueue

if TYPE_CHECKING:
    from netlab_model import Model

    from ._offers import Load
    from .metrics.paired import Normalization
    from .plan import StudyPlan
    from .results import Case, Outcome, TimeRun, TimeSelection, _PublishedRow
    from .study_file import StudyFile


def study_changes(
    recorded: Run | Mapping[str, Any] | None, current: StudyFile | ModelJob | None
) -> dict | None:
    """Compare a run's saved study settings and row definitions with the current ones.

    ``recorded`` may also be the data from ``RunExplorer.recorded_study()``.
    ``current`` is the current study file or one of its jobs. None stands for a
    plain model. Settings such as baseline and outputs are compared by name.
    For changed axes and default variables, the result lists their names.
    None means that the comparison found no differences in those study declarations.
    Use ``netlab_model.changes`` with a preview of the matching row to compare the
    effective models, including the result of recipe steps. Older records may lack
    the evidence needed to compare row definitions.
    """
    saved: Mapping[str, Any] | None
    if isinstance(recorded, Run):
        if recorded._record is None:
            raise ValueError("study_changes requires a published Run")
        saved = recorded._record.get("study")
    else:
        saved = recorded
    after = None if current is None else current._study
    if saved is None and after is None:
        return None
    if saved is None or after is None:
        return {"declaration": "removed" if after is None else "added"}

    old, new = saved["settings"], after["settings"]
    settings = [
        {
            "field": key,
            "before": deepcopy(old.get(key)),
            "after": deepcopy(new.get(key)),
        }
        for key in sorted(old.keys() | new.keys())
        if key not in old or key not in new or not _same_typed(old[key], new[key])
    ]
    first, second = saved.get("definition"), after.get("definition")
    result: dict[str, Any] = {"settings": settings} if settings else {}
    if first is None or second is None:
        if saved.get("sha256") != after["sha256"]:
            result["definition_unavailable"] = True
        return result or None
    if first["rows"] != second["rows"]:
        result["rows"] = {"before": first["rows"], "after": second["rows"]}
    for key in ("axes", "vars"):
        old, new = dict(first[key]), dict(second[key])
        names = [
            name
            for name in sorted(old.keys() | new.keys())
            if old.get(name) != new.get(name)
        ]
        if names:
            result[key] = names
    old_order, new_order = list(dict(first["axes"])), list(dict(second["axes"]))
    if set(old_order) == set(new_order) and old_order != new_order:
        result["axis_order"] = {"before": old_order, "after": new_order}
    return result or None


class StudyClaim(TypedDict):
    """A comparison of one variant with the baseline in one metric, to be tested."""

    variant: Coordinate
    metric: str
    normalization: Normalization
    equivalence_margin: NotRequired[float]


class StudyReport(TypedDict):
    """What a study reads and compares: its metrics, questions, axis and claims."""

    metrics: NotRequired[Sequence[str]]
    axis: NotRequired[str]
    baseline: NotRequired[Coordinate]
    claims: NotRequired[Mapping[str, StudyClaim]]
    family: NotRequired[Literal["per_metric"] | Sequence[str]]
    significance: NotRequired[float]
    placement: NotRequired[str]
    failure_study: NotRequired[str]
    max_scale: NotRequired[str]
    max_scale_study: NotRequired[str]
    bw_levels: NotRequired[Sequence[float]]
    reliable_bw_level: NotRequired[float]
    outputs: NotRequired[StaticSelection | None]
    time_outputs: NotRequired[TimeSelection | None]
    loss_over_time: NotRequired[str]
    time_study: NotRequired[str]
    campaign: NotRequired[str]
    campaign_field: NotRequired[str]
    maintenance_plan: NotRequired[str]
    health_policy: NotRequired[str]
    shared_through: NotRequired[str | None]


class StudyReadings(TypedDict):
    """The options that a ``ModelJob`` needs to record what a report reads."""

    outputs: StaticSelection | None
    time_outputs: NotRequired[TimeSelection | None]
    price_equipment: bool
    metrics: dict[str, str]


_REQUIRED = {
    "delivered": ("placement",),
    "alpha_star": ("max_scale",),
    "bac": ("placement", "failure_study", "bw_levels"),
    "cost_power": ("placement", "failure_study", "reliable_bw_level"),
    "latency_stretch": ("placement",),
    "draw_losses": ("placement",),
    "time_metrics": ("loss_over_time",),
    "campaigns": ("loss_over_time",),
    "maintenance": ("loss_over_time",),
    "health": ("loss_over_time",),
    "finish_by": ("loss_over_time",),
}
# The report field that names the study each question is read in.
_STUDY = {
    "placement": "failure_study",
    "max_scale": "max_scale_study",
    "loss_over_time": "time_study",
}
_LOSS_FIELDS = (
    "loss_probability",
    "lost_volume_ratio",
    "worst_lost_ratio",
    "violation_rate",
)
_TIME_FIELDS = ("worst_loss", "weighted_loss", "largest_convergence")
_Target: TypeAlias = tuple["Outcome", "int | tuple[Case, ...] | TimeStudy | None"]
# How to read a metric that concerns one named part of a time question: the
# function, its readings and the report fields that name the part.
_NAMED: dict[str, tuple[Callable[..., Any], tuple[str, ...], tuple[str, ...]]] = {
    "campaigns": (campaign_metrics, CAMPAIGN_FIELDS, ("campaign", "campaign_field")),
    "maintenance": (maintenance_metrics, MAINTENANCE_FIELDS, ("maintenance_plan",)),
    "health": (health_metrics, HEALTH_FIELDS, ("health_policy",)),
    "finish_by": (finish_metrics, FINISH_FIELDS, ()),
}
_PART_METRIC = {key: metric for metric, (*_, keys) in _NAMED.items() for key in keys}
REPORT_SELECTORS = (*chain.from_iterable(_STUDY.items()), *_PART_METRIC)
_COST_FIELDS = tuple(field.name for field in fields(CostPowerRates))
_VERSIONS = {
    "delivered": "1",
    "alpha_star": "1",
    "bac": BANDWIDTH_AVAILABILITY_VERSION,
    "cost_power": COST_POWER_RATES_VERSION,
    "latency_stretch": "2",
    "draw_losses": DRAW_LOSSES_VERSION,
    "time_metrics": TIME_METRICS_VERSION,
    "campaigns": CAMPAIGN_METRICS_VERSION,
    "maintenance": MAINTENANCE_METRICS_VERSION,
    "health": HEALTH_METRICS_VERSION,
    "finish_by": FINISH_METRICS_VERSION,
}


def _name(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _items(value: object, label: str) -> Sequence:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise ValueError(f"{label} must be a sequence")
    return value


def _names(value: object, label: str) -> Sequence[str]:
    items = _items(value, label)
    if not all(map(_name, items)) or len(set(items)) != len(items):
        raise ValueError(f"{label} must contain distinct nonempty names")
    return items


def _coordinate(value: object, label: str) -> tuple[type, Coordinate]:
    value = _input(value, label)
    if value is not None and (
        type(value) not in (str, bool, int, float)
        or (type(value) is float and not isfinite(value))
    ):
        raise ValueError(f"{label} must be a finite scalar")
    return type(value), cast(Coordinate, value)


def _probability(value: object, label: str) -> float:
    level = _input(value, label)
    if type(level) not in (int, float) or not 0 < level <= 1:
        raise ValueError(f"{label} must be in (0, 1]")
    return level


def _levels(values: object) -> dict[str, float]:
    result = {}
    for level in _items(values, "bw_levels"):
        level = _probability(level, "BW levels")
        percent = format(Decimal(str(level)).scaleb(2), "f")
        if "." in percent:
            percent = percent.rstrip("0").rstrip(".")
        name = "bw_at_" + percent.replace(".", "_")
        if name in result:
            raise ValueError(f"Duplicate BW level {level!r}")
        result[name] = level
    return result


def readings(report: StudyReport) -> StudyReadings:
    """Check a report and return the ``ModelJob`` options that record its readings."""
    return _validate(report)[0]


def _validate(
    report: StudyReport, *, automatic: bool = False
) -> tuple[StudyReadings, dict[str, float]]:
    """The report's reading options and its BW levels by claim name."""
    if (
        not isinstance(report, Mapping)
        or report.keys() - StudyReport.__annotations__.keys()
    ):
        raise ValueError("Study report contains unknown fields or is not a mapping")
    metrics = _names(report.get("metrics"), "metrics")
    if not metrics:
        raise ValueError("Study report must name at least one metric")
    for metric in metrics:
        if metric not in _REQUIRED:
            raise ValueError(f"Unknown metric {metric!r}: no reading declared")
        for key in _REQUIRED[metric]:
            if automatic and (key in _STUDY or key in _STUDY.values()):
                continue
            if not report.get(key):
                raise ValueError(f"Metric {metric!r} requires the {key!r} reading")
    for key in ("axis", *_STUDY, *_STUDY.values(), *_PART_METRIC):
        if key in report and not _name(report.get(key)):
            raise ValueError(f"{key} must name a nonempty string")
    for key, metric in _PART_METRIC.items():
        if key in report and metric not in metrics:
            raise ValueError(f"{key} requires the {metric} metric")
    if (boundary := report.get("shared_through")) is not None and not _name(boundary):
        raise ValueError("shared_through must be None or a nonempty step name")
    for question, key in _STUDY.items():
        if not automatic and key in report and question not in report:
            raise ValueError(f"{key} names a study of the {question!r} question")
    if ("axis" in report) != ("baseline" in report):
        raise ValueError("A report names its axis and its baseline together")
    alone = sorted(report.keys() & {"claims", "family", "shared_through"})
    if alone and "baseline" not in report:
        raise ValueError(
            f"A report without an axis and a baseline cannot name {', '.join(alone)}"
        )
    baseline = (
        _coordinate(report["baseline"], "baseline") if "baseline" in report else None
    )
    levels = _levels(report.get("bw_levels", ()))
    if "reliable_bw_level" in report:
        _probability(report["reliable_bw_level"], "reliable_bw_level")
    outputs = _normalize_static_outputs(report.get("outputs"), publish=True)
    time_outputs = _normalize_time_outputs(report.get("time_outputs"))
    scalars = _scalar_metrics(metrics, levels)
    claims = report.get("claims", {})
    if not isinstance(claims, Mapping) or not all(map(_name, claims)):
        raise ValueError("claims must map nonempty names to claims")
    for name, claim in claims.items():
        if (
            not isinstance(claim, Mapping)
            or claim.keys() - StudyClaim.__annotations__.keys()
            or not {"metric", "variant", "normalization"} <= claim.keys()
        ):
            raise ValueError(
                f"Claim {name!r} needs a variant, scalar metric and normalization"
            )
        if not _name(claim["metric"]) or claim["metric"] not in scalars:
            raise ValueError(
                f"Claim {name!r} has no selected scalar reading {claim['metric']!r}"
            )
        if _coordinate(claim["variant"], f"Claim {name!r} variant") == baseline:
            raise ValueError(f"Claim {name!r} cannot compare the baseline to itself")
        if claim["normalization"] not in ("ratio", "difference", "log_ratio"):
            raise ValueError(f"Claim {name!r} has an unknown normalization")
        if "equivalence_margin" in claim:
            margin = _input(claim["equivalence_margin"], "equivalence margin")
            if type(margin) not in (int, float) or not 0 < margin < float("inf"):
                raise ValueError(
                    f"Claim {name!r} needs a positive finite equivalence margin"
                )
    family = report.get("family", ())
    if family != "per_metric" and set(_names(family, "family")) != claims.keys():
        raise ValueError("family must list each named claim exactly once")
    if claims and "significance" not in report:
        raise ValueError("A report with claims names their significance level")
    if "significance" in report:
        check_significance(_input(report["significance"], "significance"))
    versions = {metric: _VERSIONS[metric] for metric in metrics}
    if claims:
        from .metrics.paired import PAIRED_COMPARISON_VERSION

        versions["paired"] = PAIRED_COMPARISON_VERSION
    if "latency_stretch" in metrics:
        outputs = StaticSelection(
            **{**outputs, "cost_distribution": True, "reference_cost": True}
        )
    selected: StudyReadings = {
        "outputs": outputs if outputs or report.get("outputs") is not None else None,
        "price_equipment": "cost_power" in metrics,
        "metrics": versions,
    }
    if "time_outputs" in report:
        selected["time_outputs"] = time_outputs
    return selected, levels


def _scalar_metrics(metrics: Sequence[str], levels: Iterable[str]) -> tuple[str, ...]:
    """The scalar readings of the selected metrics, in report and field order."""
    parts = {
        "time_metrics": _TIME_FIELDS,
        **{metric: fields for metric, (_, fields, _) in _NAMED.items()},
        "latency_stretch": tuple(
            f"{phase}_{name}" for phase in ("healthy", "failure") for name in _STRETCH
        ),
        "bac": ("area", *levels),
        "draw_losses": (*_LOSS_FIELDS, *map(_satisfied_name, levels)),
        "cost_power": _COST_FIELDS,
    }
    return tuple(
        f"{metric}.{part}" if metric in parts else metric
        for metric in metrics
        for part in parts.get(metric, ("",))
    )


def _satisfied_name(level: str) -> str:
    return level.replace("bw_at_", "satisfied_at_")


def _pair_key(coordinates: Mapping[str, Coordinate], axis: str):
    variant = _coordinate(coordinates[axis], axis)
    unswept = tuple(
        _coordinate(coordinates[name], name)
        for name in sorted(coordinates)
        if name != axis
    )
    return variant, unswept


def _pairs(rows: list[ModelJob], axis: str, baseline: tuple[type, Coordinate]):
    axes = None
    keys, points = {}, {}
    plan = []
    for row in rows:
        name = _input(row.row, "row name")
        if not _name(name) or name in keys:
            raise ValueError(f"Empty or duplicate row name: {name!r}")
        coordinates, issues = _job_coordinates(row)
        row_axes = coordinates.keys() - {axis}
        if axes is None:
            axes = row_axes
        if (
            issues
            or axis not in coordinates
            or row_axes != axes
            or not all(map(_name, coordinates))
        ):
            raise ValueError(
                f"Row {name!r} must have the comparison axis {axis!r} and the same finite coordinate axes as all rows"
            )
        variant, unswept = _pair_key(coordinates, axis)
        if (variant, unswept) in points:
            raise ValueError(f"Duplicate coordinate point at row {name!r}")
        points[variant, unswept] = name
        keys[name] = (variant, unswept)
        plan.append(replace(row, row=name, coordinates=coordinates))
    variants = {variant for variant, _ in points}
    if baseline not in variants or len(variants) < 2:
        raise ValueError("A study needs the named baseline and at least one variant")
    pairs = []
    for name, (variant, unswept) in keys.items():
        if variant == baseline:
            if any((v, unswept) not in points for v in variants):
                raise ValueError(
                    f"Baseline row {name!r} is missing a variant counterpart"
                )
        elif (baseline, unswept) not in points:
            raise ValueError(f"Row {name!r} is missing its baseline counterpart")
        else:
            pairs.append((points[baseline, unswept], name))
    return plan, keys, pairs


def _comparison_grid(rows: Iterable[ModelJob], report: StudyReport):
    if "axis" not in report or "baseline" not in report:
        raise ValueError("A comparison needs the report's axis and baseline")
    if not isinstance(rows, Iterable) or isinstance(rows, (str, bytes, Mapping)):
        raise ValueError("A study needs an iterable of planned ModelJob rows")
    plan = list(rows)
    if not plan:
        raise ValueError("A study needs at least one row")
    if any(not isinstance(row, ModelJob) for row in plan):
        raise ValueError("Each planned row must be a ModelJob")
    baseline = _coordinate(report["baseline"], "baseline")
    plan, keys, pairs = _pairs(plan, report["axis"], baseline)
    claim_pairs = {}
    for name, claim in report.get("claims", {}).items():
        variant = _coordinate(claim["variant"], name)
        matches = [
            (before, after) for before, after in pairs if keys[after][0] == variant
        ]
        if not matches:
            raise ValueError(
                f"Claim {name!r} names an unplanned variant {claim['variant']!r}"
            )
        claim_pairs[name] = matches
    return plan, keys, pairs, claim_pairs


def _planned_report(
    report: StudyReport,
    prepared: Iterable[ModelJob],
    *,
    refused: Collection[str] = (),
    authored: Iterable[ModelJob] | None = None,
    automatic: bool = False,
) -> StudyReport:
    """Freeze the report and check the grid and executable jobs before dispatch.

    A study that declares no metrics compares nothing. Its rows keep the outputs of
    their own jobs, and the report has its other settings as they were written.
    """
    if automatic and "metrics" not in report:
        return _normalized_report(
            report,
            _normalize_static_outputs(report.get("outputs"), publish=True),
            _normalize_time_outputs(report.get("time_outputs")),
        )
    selected, _ = _validate(report, automatic=automatic)
    if automatic and "baseline" not in report:
        plan, pairs = list(prepared), []
    else:
        plan, _, pairs, _ = _comparison_grid(prepared, report)
    _shared_build_pairs(plan if authored is None else authored, pairs, report, refused)
    for row in plan:
        if row.row in refused:
            continue
        if (
            row.price_equipment is not selected["price_equipment"]
            or dict(_normalize_static_outputs(row.outputs, publish=True))
            != dict(selected["outputs"] or {})
            or not _same_typed(
                _time_settings(_normalize_time_outputs(row.time_outputs)),
                _time_settings(selected.get("time_outputs")),
            )
        ):
            raise ValueError(
                f"Row {row.row!r} settings do not match the report's readings"
            )
        if not _same_typed(dict(row.metrics), selected["metrics"]):
            raise ValueError(f"Row {row.row!r} metric versions do not match the report")
    return _normalized_report(report, selected["outputs"], selected.get("time_outputs"))


def _normalized_report(
    report: StudyReport,
    outputs: StaticSelection | None,
    time_outputs: TimeSelection | None,
) -> StudyReport:
    normalized = cast(
        StudyReport,
        _input(
            {
                key: value
                for key, value in report.items()
                if key not in ("outputs", "time_outputs")
            },
            "Study report",
        ),
    )
    if "outputs" in report:
        normalized["outputs"] = None if report["outputs"] is None else outputs
    if "time_outputs" in report:
        normalized["time_outputs"] = time_outputs
    return normalized


def _measurement(
    record: Run,
    report: StudyReport,
    metric: str,
    probabilities: Sequence[float],
    outcome: Outcome,
    index: int | tuple[Case, ...],
    cases: Sequence[Case],
    availability,
) -> tuple[Any, str | None]:
    from netlab_model import fraction_text

    if metric in ("alpha_star", "delivered"):
        healthy = cases[0]
        reference = reference_name(healthy)
        if healthy.failure is not None:
            raise ValueError(
                f"{reference[0].upper()}{reference[1:]} failed: "
                f"{healthy.failure.message}"
            )
        if not _takes_nothing(healthy._study, healthy.index):
            raise ValueError(f"Question {outcome.name!r} has no answered {reference}")
        if metric == "delivered":
            return {
                "amount": healthy._total("delivered"),
                "rate_unit": outcome.rate_unit,
            }, None
        scale, stop = healthy.scale, healthy.stop_reason
        if scale is None:
            from ._scale_stop import scale_stop_text

            raise ValueError(scale_stop_text(healthy))
        if stop != "resolution":
            raise ValueError(
                f"Question {outcome.name!r} scale search stopped at {stop}; "
                f"{fraction_text(scale)} is only a lower bound"
            )
        return scale, None
    if metric == "latency_stretch":
        if (payload := record._record) is None:
            raise ValueError("Live preview has no published path cost evidence")
        assert isinstance(index, int)
        question = next(q for q in payload["questions"] if q["name"] == outcome.name)
        assert outcome._inner is not None
        stretch, reason = _placement_latency(
            question["observation"],
            outcome._inner,
            index,
            record.outputs or (),
        )
        return {**stretch, "reference": STRETCH_REFERENCE}, reason
    if metric == "cost_power" and draws_demand(case := cases[0]):
        # The healthy delivery has a price. No share of it is a reliable delivery.
        healthy, curve, area, draws = _healthy_delivery(case, None), None, None, None
    else:
        curve, healthy, area, draws = availability()
        assert curve is not None
    if metric == "bac":
        assert curve is not None
        return {
            "curve": curve,
            "area": area,
            "draws": draws,
            "healthy": healthy,
            "rate_unit": outcome.rate_unit,
            "bandwidth_shares": {p: curve._bw_at(p) for p in probabilities},
        }, None
    prices = equipment_totals(record)
    level = _probability(report.get("reliable_bw_level"), "reliable_bw_level")
    share = None if curve is None else curve.bw_at(level)
    rates = asdict(
        cost_power_rates(
            (
                CostPowerObservation(
                    float(prices.capex),
                    float(prices.power),
                    float(healthy),
                    share,
                ),
            )
        )
    )
    value = {**rates, "rate_unit": outcome.rate_unit, "reliable_bw_level": level}
    if share is None:
        return value, DRAWN_DEMAND
    return value, None if share else f"no reliable delivery at level {level}"


def _loss_measurement(
    outcome: Outcome,
    index: int | tuple[Case, ...],
    significance: float | None,
    probabilities: Sequence[float],
) -> dict[str, Any]:
    """Read the draws of the selected study, with a reason for each missing share."""
    studies = outcome.static_studies
    study = (
        studies[index]
        if isinstance(index, int)
        else next(
            item
            for item in studies
            if (item.name, item.state) == (index[0].study, index[0].state)
        )
    )
    losses = study_losses(outcome, study, significance)
    if losses is None:
        raise ValueError(
            f"Question {outcome.name!r} has no failures and no draws to count"
        )
    everything, *_ = losses.classes
    value = {
        "losses": losses,
        "seed": study.seed,
        "loss_probability": everything.loss_probability.share,
        "lost_volume_ratio": everything.lost_volume_ratio,
        "worst_lost_ratio": everything.worst_lost_ratio,
        "violation_rate": None
        if losses.violation_rate is None
        else losses.violation_rate.share,
        "satisfied_demand": {p: everything.satisfied_at(p) for p in probabilities},
    }
    reasons = {}
    if losses.violation_rate is None:
        reasons["violation_rate"] = f"Question {outcome.name!r} states no limit"
    if everything.lost_volume_ratio is None:
        for name in ("lost_volume_ratio", "worst_lost_ratio"):
            reasons[name] = f"None of the {losses.basis} offers any traffic"
    reasons.update(
        {
            _satisfied_name(name): f"None of the {losses.basis} offers any traffic"
            for name, level in _levels(probabilities).items()
            if value["satisfied_demand"][level] is None
        }
    )
    return {"status": "established", "value": value, "reasons": reasons}


def _no_convergence(runs: Sequence[TimeRun]) -> str:
    """Why the longest convergence time of these runs is not known."""
    gaps = [(run.index, gap) for run in runs if (gap := run.convergence.gap)]
    for index, gap in gaps:
        if gap.kind == "not_recorded":
            return NEEDS_RECOVERY
        if gap.kind not in ("no_change", "no_delay"):
            return f"Case {index} did not converge: {convergence_reason([gap])}"
    return "No run took any time to converge"


def _time_measurement(study: TimeStudy) -> dict[str, Any]:
    value = {field: getattr(study, field) for field in _TIME_FIELDS}
    if all(amount is not None for amount in value.values()):
        return {"status": "established", "value": value}

    participating = tuple(run for run in study.runs if run.weight > 0)
    if not participating:
        return {
            "status": "not established",
            "reason": "Time study has no positive case weight",
        }
    reasons = {}
    if study.worst_loss is None:
        for run in participating:
            if reason := partial_window(run):
                reasons.update(worst_loss=reason, weighted_loss=reason)
                break
    if study.largest_convergence is None:
        reasons["largest_convergence"] = _no_convergence(participating)
    if all(amount is None for amount in value.values()):
        return {
            "status": "not established",
            "reason": ". ".join(dict.fromkeys(reasons.values())),
        }
    return {"status": "established", "value": value, "reasons": reasons}


def _named_measurement(
    metric: str, study: TimeStudy, report: StudyReport
) -> dict[str, Any]:
    read, names, keys = _NAMED[metric]
    found = read(study, *(report.get(key) for key in keys))
    value = {name: getattr(found, name) for name in names}
    reasons = getattr(found, "reasons", None)
    return {
        "status": "established",
        "value": value,
        **({"reasons": reasons} if reasons else {}),
    }


def _measurements(
    record: Run,
    selected: dict[str, _Target],
    report: StudyReport,
    probabilities: Sequence[float],
) -> dict[str, dict[str, Any]]:
    """Reduce only the readings selected by the report."""

    @cache
    def cases(kind: str) -> Sequence[Case]:
        outcome, index = selected[kind]
        if isinstance(index, int):
            return outcome._published_cases(index)
        assert isinstance(index, tuple)
        return index

    @cache
    def availability():
        return _placement_availability(cases("placement"), curve=True)

    values = {}
    for metric in report.get("metrics", ()):
        kind = _metric_question(metric)
        try:
            if record.status != "completed":
                raise ValueError(record.reason or f"Row status is {record.status}")
            outcome, index = selected[kind]
            if index is None:
                raise ValueError(
                    outcome.reason or f"Question {outcome.name!r} is {outcome.status}"
                )
            if isinstance(index, TimeStudy):
                values[metric] = (
                    _named_measurement(metric, index, report)
                    if metric in _NAMED
                    else _time_measurement(index)
                )
                if index.runs:
                    values[metric]["horizon"] = index.runs[0].horizon
            elif metric == "draw_losses":
                values[metric] = _loss_measurement(
                    outcome, index, report.get("significance"), probabilities
                )
            else:
                value, reason = _measurement(
                    record,
                    report,
                    metric,
                    probabilities,
                    outcome,
                    index,
                    cases(kind),
                    availability,
                )
                values[metric] = {
                    "status": "established",
                    "value": value,
                    **({"reason": reason} if reason else {}),
                }
        except (ValueError, OverflowError) as error:
            values[metric] = {"status": "not established", "reason": str(error)}
        if "value" in values[metric] and _chosen_after(record, metric):
            values[metric]["post_hoc"] = True
    return values


def _chosen_after(record: Run, metric: str) -> bool:
    """Whether a published run was made without naming this metric's version."""
    if record._record is None:
        return False
    declared = record._record["provenance"]["metrics"]
    return declared.get(metric) != _VERSIONS[metric]


def _check_unanswered_study(model: Model, question: str, study: str) -> None:
    """Check the public prerequisites for a named study on an unanswered question."""
    from netlab_model import State

    table = model.questions
    row = table.row(f"/{question}")
    selection = table.get_column("failures")
    if selection is not None and selection.state[row] == State.STATED:
        failures = model.failures
        kinds = failures.column("failure_kind")
        if any(
            name == study and kinds.value_at(i) in ("set", "policy")
            for i, name in enumerate(failures.addresses)
        ):
            return
    raise ValueError(f"Question {question!r} has no study {study!r}")


def _metric_question(metric: str) -> str:
    if metric == "alpha_star":
        return "max_scale"
    if metric.partition(".")[0] in ("time_metrics", *_NAMED):
        return "loss_over_time"
    return "placement"


def _holds_loads(
    record: Run, report: StudyReport, loads: bool | tuple[str, ...]
) -> bool:
    """Whether the report's answered time questions hold every selected direction."""
    from netlab_model import resolved_network

    question = report.get("loss_over_time")
    outcomes = (
        [item for item in record.values() if item.type == "loss_over_time"]
        if question is None
        else [_outcome(record, question, "loss_over_time")]
    )
    assert record.model is not None
    rosters = resolved_network(record.model).bind_loads(loads) or ()
    wanted = {key for roster in rosters for key in roster.directions}
    for outcome in outcomes:
        # The runs of a study share its directions.
        for run in (run for study in outcome.time_studies for run in study.runs[:1]):
            found = run.loads
            if found.status == "size_limit":
                raise ValueError(
                    f"Question {outcome.name!r} has no loads: they exceeded their size limit"
                )
            if found.status != "observed" or not wanted <= run._loads.positions.keys():
                return False
    return True


def _check_declared_readings(record: Run, selected: StudyReadings) -> None:
    """Require the exact settings and metric versions named before the run."""
    payload = _published(record)
    label = f"Record {record.row!r}"
    settings = payload["settings"]
    if (
        settings.get("outputs", {}) != dict(selected["outputs"] or {})
        or settings.get("price_equipment", False) is not selected["price_equipment"]
        or not _same_typed(
            _time_settings(record.time_outputs),
            _time_settings(selected.get("time_outputs")),
        )
    ):
        raise ValueError(f"{label} was not run with the report's readings")
    recorded, versions = payload["provenance"]["metrics"], selected["metrics"]
    if not _same_typed(recorded, versions):
        raise ValueError(
            f"{label} was run for metrics {recorded}, the report asks for {versions}"
        )


def _check_requested_outputs(record: Run, report: StudyReport) -> None:
    """Name the engine readings the report asks for that the record does not hold."""
    from netlab_model import fraction_text, read_fraction

    held = record.outputs or {}
    wanted = _normalize_static_outputs(report.get("outputs"), publish=True)
    missing = [f"outputs {name}" for name in wanted if name not in held]
    time = _normalize_time_outputs(report.get("time_outputs"))
    if time is not None:
        found = record.time_outputs
        if time.delivery and not (found and found.delivery):
            missing.append("time output delivery")
        instants = {read_fraction(at) for at in found.tables_at} if found else set()
        missing.extend(
            f"forwarding table at {fraction_text(at) if isinstance(at, (Fraction, int)) else at}"
            for at in time.tables_at
            if read_fraction(at) not in instants
        )
        if time.loads is not False and not (found and found.loads is not False):
            missing.append("time output loads")
    if missing:
        raise _not_kept(record, missing)


def _not_kept(record: Run, missing: Sequence[str]) -> ValueError:
    return ValueError(
        f"Record {record.row!r} was not run with the report's readings: it has no "
        f"{', '.join(missing)}. The solver keeps these only on request. "
        "Run the row again with the options from readings(report)"
    )


def _healthy_load(targets: Mapping[str, _Target]) -> Load | None:
    """What the selected placement offers and delivers with nothing failed.

    The case counts even when no draw lands on it.
    """
    outcome, index = targets.get("placement", (None, None))
    if outcome is None or index is None or isinstance(index, TimeStudy):
        return None
    cases = outcome._published_cases(index) if isinstance(index, int) else index
    healthy = cases[0]
    if healthy.failure is not None or not _takes_nothing(healthy._study, healthy.index):
        return None

    def total(rates: Mapping[Any, Quantity]) -> Quantity:
        amounts = (rate.amount for rate in rates.values())
        return Quantity(sum(amounts, Fraction()), healthy.rate_unit)

    return {"offered": total(healthy.offered), "delivered": total(healthy.delivered)}


def _draws(targets: Mapping[str, _Target]) -> Draws | None:
    """What each draw of the selected placement study offers and fails."""
    outcome, index = targets.get("placement", (None, None))
    if outcome is None or index is None or isinstance(index, TimeStudy):
        return None
    cases = outcome._published_cases(index) if isinstance(index, int) else index
    return read_draws(outcome, cases)


def _capacity(record: Run, report: StudyReport) -> dict[str, Any] | None:
    """What the row gives a comparison of capacity and cost, if the report asks."""
    from ._added_capacity import capacity_facts

    if not report.keys() & {"max_scale", "placement"}:
        return None
    return capacity_facts(record, report)


def _added_capacity(
    pairs: Iterable[tuple[str, str]],
    facts: Mapping[str, dict[str, Any] | None],
    report: StudyReport,
) -> dict[str, Any]:
    """What each variant adds to its baseline, by pair of rows."""
    from ._added_capacity import added_capacity

    if not report.keys() & {"max_scale", "placement"}:
        return {}
    return {
        "added_capacity": {
            pair: added_capacity(facts[pair[0]], facts[pair[1]]) for pair in pairs
        }
    }


def _check_run(
    record: Run, report: StudyReport, selected: StudyReadings, *, formal: bool
) -> dict[str, _Target]:
    """Check the run's reading options and resolve each selected question and study."""
    if not isinstance(record, Run):
        raise ValueError("A reading requires a live or published Run")
    if record.status != "completed":
        return {}
    published = record._record is not None
    if published:
        if formal:
            _check_declared_readings(record, selected)
        else:
            _check_requested_outputs(record, report)
    label = f"Record {record.row!r}"
    time = selected.get("time_outputs")
    if time is not None and time.loads is not False:
        with _located(label):
            enough = _holds_loads(record, report, time.loads)
        if not enough:
            raise _not_kept(record, ["loads of every requested link"])
    targets = {}
    for kind, field in _STUDY.items():
        question = report.get(kind)
        if question is None:
            continue
        try:
            outcome = _outcome(record, question, kind)
            study = report.get(field)
            target: int | tuple[Case, ...] | TimeStudy | None = None
            if outcome.status != "answered":
                if study is not None:
                    assert record.model is not None
                    _check_unanswered_study(record.model, outcome.name, study)
            elif kind == "loss_over_time":
                timed = outcome.time_studies
                names = [item.name for item in timed]
                target = timed[_study_index(outcome.name, names, study, timed=True)]
            elif published:
                studies = record._answers[outcome.name]["result"]["studies"]
                names = [item["name"] for item in studies]
                target = _study_index(outcome.name, names, study)
            else:
                groups = tuple(_case_groups(outcome.cases))
                names = [cases[0].study for cases in groups]
                target = groups[_study_index(outcome.name, names, study)]
        except ValueError as error:
            raise ValueError(f"{label}: {error}") from error
        targets[kind] = (outcome, target)
    return targets


def _selection(
    model: Model, names: tuple[str, ...]
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    from ._planned import run_order
    from .results import _resolve

    order = run_order(model, names)
    targets = tuple(_resolve(model, name) for name in names) if names else order
    return targets, order


def _check_build(row: ModelJob, build: dict | None, label: str) -> None:
    if build is None:
        if row.build_steps:
            raise ValueError(f"{label} has no completed build evidence")
        return
    if not row.build_steps:
        raise ValueError(f"{label} has build evidence for a plain planned row")
    steps = [
        {key: value for key, value in step.items() if key != "duration"}
        for step in build["steps"]
    ]
    if not _same_typed(list(row.build_steps), steps):
        raise ValueError(f"{label} was built by other steps than its planned row")
    if not _same_typed(list(row.build_input_files), build["input_files"]):
        raise ValueError(f"{label} build input files do not match its planned row")
    if row._inputs is not None:
        return  # The bound originals were verified before reading the record.
    for item in row.build_input_files:
        path = Path(cast(str, item["path"]))
        try:
            digest = _digest(path.read_bytes())
        except OSError as error:
            raise ValueError(
                f"{label} cannot check build input {str(path)!r}: {error}"
            ) from error
        if digest != item["sha256"]:
            raise ValueError(f"{label} build input {str(path)!r} has changed bytes")


def check_row(row: ModelJob, record: Run) -> None:
    """Raise ValueError unless a published run is the run of this planned job."""
    _check_row(row, record)


def _verify_inputs(row: ModelJob, cache: dict[tuple[Path, bool], bytes]) -> None:
    if row._inputs is not None:
        try:
            row._inputs.verify(cache)
        except (ValueError, OSError) as error:
            raise ValueError(
                f"Record {row.row!r} cannot verify its planned input files: {error}"
            ) from error


def _check_row(
    row: ModelJob,
    record: Run,
    *,
    receipt: str | None = None,
    evidence: tuple[tuple[str, str] | None, float | None] | None = None,
    cache: dict[tuple[Path, bool], bytes] | None = None,
) -> None:
    from netlab_model import model_document, view_digest

    payload = _published(record)
    cache = {} if cache is None else cache
    if not isinstance(row, ModelJob):
        raise ValueError("A planned row must be a ModelJob")
    name = _input(row.row, "row name")
    coordinates, issues = _job_coordinates(row)
    if (
        not _name(name)
        or issues
        or record.row != name
        or not _same_typed(coordinates, payload["coordinates"])
    ):
        raise ValueError(
            f"Record {name!r} does not match its planned row identity and coordinates"
        )
    label = f"Record {name!r}"
    if receipt is not None and record.content_sha256 != receipt:
        raise ValueError(f"{label} does not match its planned publication receipt")
    _verify_inputs(row, cache)
    provenance = payload.get("provenance", {})
    if not _same_typed(payload.get("study"), row._study):
        raise ValueError(f"{label} has different study source or settings")
    model_facts = provenance.get("model")
    actual_model = (
        None
        if model_facts is None
        else (model_facts["sha256"], model_facts["view_digest"])
    )
    build = payload.get("build")
    if evidence is None and row._inputs is not None:
        evidence = row._inputs.model_evidence

    def read_planned_model(plan: ModelJob):
        try:
            model, document, files = _prepare_model(plan, cache=cache)
        except (ValueError, OSError) as error:
            raise ValueError(
                f"{label} cannot read its planned model: {error}"
            ) from error
        if actual_model != (_digest(document.encode("utf-8")), view_digest(model)):
            raise ValueError(f"{label} was run on another model than its planned row")
        return model, files

    if evidence is not None:
        expected_model, build_timeout = evidence
        if actual_model != expected_model:
            raise ValueError(f"{label} does not match the independently prepared model")
        if build is not None and not _same_typed(build.get("timeout"), build_timeout):
            raise ValueError(f"{label} was run with another planned build timeout")
        if actual_model is not None and isinstance(row.model, Path) and not row.recipe:
            read_planned_model(row)
    if record.status != "completed":
        if build is not None and build["status"] == "completed":
            _check_build(row, build, label)
        return
    if (
        not isinstance(row.recipe, Sequence)
        or isinstance(row.recipe, (str, bytes))
        or row.recipe
    ):
        raise ValueError(
            f"{label} requires an effective plan, without an unevaluated recipe"
        )
    plan, refused = _normalize_job(row, default_workers=1)
    if refused is not None:
        raise ValueError(
            f"{label} has an invalid planned row: {refused['issues'][0]['message']}"
        )

    if build is None and plan.build_steps:
        _check_build(plan, build, label)
    if evidence is None:
        model, model_files = read_planned_model(plan)
    else:
        model = record.model
        assert model is not None and plan._inputs is not None
        # The checked published bytes match the independently prepared model.
        model_files = [
            fact
            for fact in plan._inputs.files
            if (
                fact["kind"] == "model"
                and isinstance(plan.model, Path)
                and fact["path"] == str(plan.model)
            )
            or (
                fact["kind"] == "library"
                and Path(cast(str, fact["path"])) in plan.libraries
            )
        ]

    settings = payload["settings"]
    targets, order = _selection(model, cast(tuple[str, ...], plan.names))
    recorded_targets, _ = _selection(model, tuple(settings["names"]))
    if targets != recorded_targets or order != tuple(record):
        raise ValueError(
            f"{label} was run for another question selection than its planned row"
        )
    time_outputs = _time_settings(
        _normalize_time_outputs(_time_defaults(plan, model).time_outputs)
    )
    if (
        (row.workers is not None and settings.get("workers") != plan.workers)
        or settings.get("timeout") != plan.timeout
        or settings.get("max_rows") != plan.max_rows
        or settings.get("outputs")
        != dict(_normalize_static_outputs(plan.outputs, publish=True))
        or not _same_typed(_time_settings(record.time_outputs), time_outputs)
        or settings.get("price_equipment", False) is not plan.price_equipment
    ):
        raise ValueError(f"{label} was run with other settings than its planned row")
    if not _same_typed(provenance["metrics"], plan.metrics):
        raise ValueError(
            f"{label} was run for other metric versions than its planned row"
        )

    laws = {}
    if plan.failure_laws:
        written = model_document(model).get("failures", {})
        assert isinstance(written, Mapping)
        for key, law in plan.failure_laws.items():
            if written.get(key) != law.policy:
                raise ValueError(
                    f"{label} planned failure law {key!r} does not match the model"
                )
            resolved = _plain(_resolved_law(model, key, law))
            laws[key] = {
                field: value for field, value in resolved.items() if field != "policy"
            }
    if not _same_typed(provenance["failure_laws"], laws):
        raise ValueError(
            f"{label} was run with other failure laws than its planned row"
        )

    _check_build(plan, build, label)
    try:
        tables, snapshots, files = _table_inputs(model, plan, cache=cache)
    except ValueError as error:
        raise ValueError(
            f"{label} cannot read its planned external results: {error}"
        ) from error
    if provenance["results_count"] != len(tables):
        raise ValueError(
            f"{label} has a different number of external results inputs than its planned row"
        )
    if plan._study is not None:
        model_files.insert(0, plan._study_fact())
    if not _same_typed(provenance["input_files"], model_files + files):
        raise ValueError(f"{label} input files do not match its planned row")
    if not _same_typed(provenance["tables"], snapshots):
        raise ValueError(f"{label} forwarding tables do not match its planned row")


def measure(record: Run, *, report: StudyReport) -> dict[str, dict[str, Any]]:
    """Read the metrics of a report from a saved or live run, without solving again."""
    selected, levels = _validate(report)
    targets = _check_run(record, report, selected, formal=False)
    return _measurements(record, targets, report, tuple(levels.values()))


def _scalar_value(
    result: dict, metric: str, levels: dict[str, float]
) -> Fraction | float | None:
    """A scalar reading's amount from one row. A cost or power can be unbounded."""
    kind, _, part = metric.partition(".")
    value = result[kind].get("value")
    if value is None:
        return None
    if kind == "delivered":
        value = value["amount"]
    elif kind == "bac" and part in levels:
        value = value["bandwidth_shares"][levels[part]]
    elif kind == "draw_losses" and part.startswith("satisfied_at_"):
        level = levels[part.replace("satisfied_at_", "bw_at_")]
        value = value["satisfied_demand"][level]
    elif part:
        value = value[part]
    if isinstance(value, Quantity):
        return value.amount
    return Fraction(value) if type(value) is int else value


def _power_unit(rate: str) -> str:
    return f"W/({rate})"


def _reading_unit(readings: dict, metric: str) -> str | tuple[str, str] | None:
    """The unit of one row's reading. A model names no currency for its CAPEX."""
    kind, _, part = metric.partition(".")
    if part.startswith("cost_per_") and readings[kind].get("value") is not None:
        return f"CAPEX/({readings[kind]['value']['rate_unit']})"
    return _scalar_unit(readings, metric)


def _scalar_unit(result: dict, metric: str) -> str | tuple[str, str] | None:
    """The unit one row states for a scalar reading, or None without a unit."""
    kind, _, part = metric.partition(".")
    value = result[kind].get("value")
    if not isinstance(value, Mapping):
        return None
    if kind == "delivered":
        return value["rate_unit"]
    if kind == "cost_power" and part.startswith("power_per_"):
        return _power_unit(value["rate_unit"])
    component = value.get(part)
    return component.unit if isinstance(component, Quantity) else None


_ReadingUnits = tuple[str | None, str | None, Fraction | None]


def _reading_units(targets: Mapping[str, _Target]) -> dict[str, _ReadingUnits]:
    units = {}
    for kind, (outcome, target) in targets.items():
        if isinstance(target, TimeStudy) and target.runs:
            run = target.runs[0]
            units[kind] = (outcome.rate_unit, run.time_unit, run.horizon.amount)
        else:
            units[kind] = (outcome.rate_unit, None, None)
    return units


def _check_claim_units(
    report: StudyReport,
    readings: Mapping[str, Mapping[str, _ReadingUnits]],
    claim_pairs: Mapping[str, list[tuple[str, str]]],
) -> dict[str, str | tuple[str, str] | None]:
    """Check claim units and horizons, returning units for physical differences."""
    from netlab_model import fraction_text

    from .metrics.catalog import metric as metric_facts

    units: dict[str, str | tuple[str, str] | None] = {}
    for name, claim in report.get("claims", {}).items():
        metric = claim["metric"]
        kind = _metric_question(metric)
        rates: dict[str, str] = {}
        times: dict[str, str] = {}
        horizons: dict[Fraction, str] = {}
        for before, after in claim_pairs[name]:
            for row in (before, after):
                rate_unit, time_unit, horizon = readings[row].get(
                    kind, (None, None, None)
                )
                if rate_unit is not None:
                    rates.setdefault(rate_unit, row)
                if time_unit is not None:
                    times.setdefault(time_unit, row)
                if horizon is not None:
                    horizons.setdefault(horizon, row)
        for label, facts in (
            ("rate units", rates),
            ("time units", times),
            ("observation horizons", horizons),
        ):
            if len(facts) > 1:
                stated = ", ".join(
                    f"{fraction_text(value) if isinstance(value, Fraction) else value} in row {row!r}"
                    for value, row in facts.items()
                )
                raise ValueError(
                    f"Claim {name!r} compares rows in different {label}: {stated}"
                )
        unit: str | tuple[str, str] | None = None
        if claim["normalization"] == "difference":
            rate, time = next(iter(rates), None), next(iter(times), None)
            if metric == "delivered":
                unit = rate
            elif metric_facts(metric).quantity == "time":
                unit = time
            elif metric.partition(".")[0] in _NAMED:
                unit = None  # a count or a share of runs
            elif kind == "loss_over_time" and rate is not None and time is not None:
                unit = (rate, time)
            elif metric.startswith("cost_power.power_per_") and rate is not None:
                unit = _power_unit(rate)
        units[name] = unit
    return units


def _declares_build(row: ModelJob) -> bool:
    """Recognize a recipe or a prebuilt trace even on a refused row."""
    return isinstance(row.recipe, Path) or any(
        isinstance(entries, Sequence)
        and not isinstance(entries, (str, bytes, bytearray))
        and len(entries) > 0
        and all(isinstance(entry, Mapping) and len(entry) > 0 for entry in entries)
        for entries in (row.recipe, row.build_steps)
    )


def _shared_build_pairs(
    rows: Iterable[ModelJob],
    pairs: Iterable[tuple[str, str]],
    report: StudyReport,
    unavailable: Collection[str],
) -> list[tuple[str, str]]:
    """Validate the common boundary against each eligible pair and select build checks."""
    generated = {_input(row.row, "row name"): _declares_build(row) for row in rows}
    has_boundary = "shared_through" in report
    built_pairs = []
    for before, after in pairs:
        if before in unavailable or after in unavailable:
            continue
        pair = f"Rows {before!r} and {after!r}"
        if generated[before] != generated[after]:
            raise ValueError(f"{pair}: cannot pair a plain and a generated row")
        if generated[before]:
            if not has_boundary:
                raise ValueError(
                    f"{pair}: Generated rows require an explicit shared_through boundary"
                )
            built_pairs.append((before, after))
        elif has_boundary:
            raise ValueError(
                f"{pair}: Plain rows do not have a shared_through build boundary"
            )
    return built_pairs


_Trace = tuple[str, tuple[tuple[str, str], ...]]


def _trace_from_steps(steps: Sequence[Mapping]) -> _Trace:
    return steps[0]["input_digest"], tuple(
        (step["name"], step["output_digest"]) for step in steps
    )


_Unused = frozenset[tuple[int, str, str, str]]


def _unused_names(steps: Sequence[Mapping]) -> _Unused:
    """The entries of a recipe that matched nothing: step index, step, option, name."""
    return frozenset(
        (index, step["name"], option, name)
        for index, step in enumerate(steps)
        for option, names in step.get("unused_names", {}).items()
        for name in names
    )


def _unused_in_all(rows: Sequence[_Unused]) -> list[dict]:
    """The entries that matched nothing in every row, as ``netlab check`` shows them."""
    found = sorted(frozenset.intersection(*rows)) if rows else []
    return [
        {
            "step": index,
            "option": option,
            "name": name,
            "message": f"recipe[{index}] {step}: {option} names {name!r}, which matches "
            + ("nothing in any row" if len(rows) > 1 else "nothing in the model"),
        }
        for index, step, option, name in found
    ]


def _build_trace(record: Run) -> _Trace | None:
    if record.status == "completed" and (build := _published(record).get("build")):
        return _trace_from_steps(build["steps"])
    return None


def _model_digest(record: Run) -> str | None:
    if record.status == "completed":
        return _published(record)["provenance"]["model"]["sha256"]
    return None


def _same_model_rows(digests: Mapping[str, str | None]) -> dict[str, list[list[str]]]:
    groups: dict[str, list[str]] = {}
    for name, digest in digests.items():
        if digest is not None:
            groups.setdefault(digest, []).append(name)
    repeated = [rows for rows in groups.values() if len(rows) > 1]
    return {"same_model_rows": repeated} if repeated else {}


def _check_shared_evidence(
    traces: Mapping[str, _Trace | None],
    pairs: Iterable[tuple[str, str]],
    boundary: str | None,
) -> None:
    evidence = {}
    for before, after in pairs:
        try:
            for name in (before, after):
                if name in evidence:
                    continue
                trace = traces[name]
                assert trace is not None
                start, steps = trace
                prefix = ()
                if boundary is not None:
                    matches = [
                        i for i, (step, _) in enumerate(steps) if step == boundary
                    ]
                    if len(matches) != 1:
                        raise ValueError(
                            f"Row {name!r} must have exactly one build step named {boundary!r}"
                        )
                    prefix = steps[: matches[0] + 1]
                evidence[name] = (start, prefix)
            if evidence[before][0] != evidence[after][0]:
                raise ValueError("initial model digests differ at start")
            left, right = evidence[before][1], evidence[after][1]
            for i, (a, b) in enumerate(zip(left, right, strict=True), 1):
                if a != b:
                    step = repr(a[0]) if a[0] == b[0] else f"{a[0]!r} vs {b[0]!r}"
                    raise ValueError(
                        f"shared steps differ through {boundary!r} at step {i} ({step})"
                    )
        except ValueError as error:
            raise ValueError(f"Rows {before!r} and {after!r}: {error}") from error


@dataclass(frozen=True)
class _FileReadings:
    model_digest: str | None
    trace: _Trace | None
    units: dict[str, _ReadingUnits]
    values: dict[str, dict[str, Any]]
    healthy_load: Load | None = None
    draws: Draws | None = None
    capacity: dict[str, Any] | None = None


_ModelEvidence = tuple[tuple[str, str] | None, float | None]
_ExpectedRows = dict[str, tuple[ModelJob, str, _ModelEvidence | None]]


def _read_values(
    record: Run,
    checks: dict[str, _Target],
    report: StudyReport,
    probabilities: tuple[float, ...],
) -> _FileReadings:
    return _FileReadings(
        _model_digest(record),
        _build_trace(record),
        _reading_units(checks),
        _measurements(record, checks, report, probabilities),
        _healthy_load(checks),
        _draws(checks),
        _capacity(record, report),
    )


def _read_solved_row(
    record: Run, row: ModelJob, evidence: _ModelEvidence, report: StudyReport
) -> _FileReadings | None:
    """What a comparison by the declared report reads from the run just solved.

    A run that the report or the plan does not accept is still published. The
    comparison then reads its file and says what is wrong.
    """
    try:
        selected, levels = _validate(report)
        _check_row(row, record, evidence=evidence)
        checks = _check_run(record, report, selected, formal=True)
        return _read_values(record, checks, report, tuple(levels.values()))
    except (ValueError, OSError, MemoryError):
        return None


def _solved_readings(
    files: Mapping[str, _PublishedRow], plan: Sequence[ModelJob], cancel: Event | None
) -> dict[str, _FileReadings]:
    """The readings from the workers of a batch, for the files that are still theirs."""
    found = {}
    for row in plan:
        _check_comparison_cancelled(cancel)
        file = files[row.row]
        if file.readings is not None:
            # Read the inputs again for each row, since a file can change between them.
            _verify_inputs(row, {})
            if file.unchanged():
                found[row.row] = deepcopy(file.readings)
    return found


def _check_source_versions(rows: Iterable[ModelJob]) -> None:
    versions = _SourceVersions()
    for row in rows:
        binding = row._inputs
        assert binding is not None
        for fact in binding.files:
            digest = fact["sha256"]
            if not isinstance(digest, str):
                continue
            path = Path(cast(str, fact["path"]))
            first = versions.retain(binding, path, row.row, digest)
            if first is not None:
                raise ValueError(
                    f"Input {first.path} has different versions in rows {first.row!r} and {row.row!r} ({binding.base / path})"
                )


def _read_comparison_row(
    path: str | Path,
    expected: _ExpectedRows,
    report: StudyReport,
    selected: StudyReadings,
    probabilities: tuple[float, ...],
    verify_plan: bool = True,
    expected_row: str | None = None,
) -> tuple[str | None, _FileReadings | ValueError | None]:
    record = read_run(path)
    name = record.row
    if expected_row is not None and name != expected_row:
        return expected_row, ValueError(
            f"{path}: expected row {expected_row!r}, found {name!r}"
        )
    if name is None or name not in expected:
        return name, None
    row, receipt, evidence = expected[name]
    try:
        if verify_plan:
            _check_row(row, record, receipt=receipt, evidence=evidence, cache={})
        elif record.content_sha256 != receipt:
            raise ValueError(
                f"{path}: the publication changed since the study was read"
            )
        checks = _check_run(record, report, selected, formal=verify_plan)
    except ValueError as error:
        # The parent validates the inventory first, then reports row errors in
        # plan order. Omit the traceback and any objects retained by it.
        return name, ValueError(str(error))
    return name, _read_values(record, checks, report, probabilities)


def _require_record_names(expected: Collection[str], found: Collection[str]) -> None:
    missing, extra = set(expected) - set(found), set(found) - set(expected)
    if missing or extra:
        raise ValueError(
            f"Record names do not match the plan (missing {missing}, extra {extra})"
        )


def _check_comparison_cancelled(cancel: Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise CancelledError


def _read_comparison_files(
    paths: Sequence[str | Path] | Mapping[Path, str],
    expected: _ExpectedRows,
    report: StudyReport,
    selected: StudyReadings,
    probabilities: tuple[float, ...],
    processes: int,
    cancel: Event | None,
    *,
    verify_plan: bool = True,
) -> dict[str, _FileReadings]:
    from pebble import ProcessExpired

    found = {}
    _check_comparison_cancelled(cancel)
    if paths:
        with (
            TemporaryDirectory(prefix="netlab-compare-") as staging,
            TaskQueue(
                min(processes, len(paths)),
                initializer=_init_input_staging,
                initargs=(staging,),
            ) as queue,
        ):
            tasks = []
            for path in paths:
                _check_comparison_cancelled(cancel)
                expected_row = paths[Path(path)] if isinstance(paths, Mapping) else None
                tasks.append(
                    queue.submit(
                        _read_comparison_row,
                        path,
                        expected,
                        report,
                        selected,
                        probabilities,
                        verify_plan,
                        expected_row,
                    )
                )
            for path, future in zip(paths, tasks, strict=True):
                if cancel is not None:
                    while not future.done():
                        _check_comparison_cancelled(cancel)
                        cancel.wait(0.05)
                    _check_comparison_cancelled(cancel)
                try:
                    name, result = future.result()
                except ProcessExpired as error:
                    raise ValueError(
                        f"{path}: comparison worker died: {error}"
                    ) from error
                if name is None:
                    raise ValueError(f"{path}: the Run has no row name")
                if name in found:
                    raise ValueError(f"{path}: duplicate row name: {name!r}")
                found[name] = result
    _require_record_names(expected, found)
    observed = {}
    for name in expected:
        result = found[name]
        if isinstance(result, ValueError):
            raise result
        assert result is not None
        observed[name] = result
    return observed


def _inventory_files(
    inventory: StudyRecords,
    plan: Sequence[ModelJob],
    report: StudyReport,
    *,
    trusted: bool,
) -> tuple[_ExpectedRows, dict[Path, str], dict[str, _FileReadings]]:
    entries = {entry.row: entry for entry in inventory.rows}
    _require_record_names({row.row for row in plan}, cast(Collection[str], entries))
    study = inventory.plan
    receipts = study.receipts if study is not None else None
    omitted: dict[str, _FileReadings] = {}
    expected: _ExpectedRows = {}
    paths = {}
    for row in plan:
        entry = entries[row.row]
        if entry.status != "ready":
            omitted[row.row] = _FileReadings(
                model_digest=None,
                trace=None,
                units={},
                values={
                    name: {"status": "not established", "reason": entry.reason}
                    for name in report.get("metrics", ())
                },
            )
            continue
        assert entry.path is not None and entry.revision is not None
        if entry.path in paths:
            raise ValueError(
                f"{entry.path}: publication was assigned to more than one row"
            )
        paths[entry.path] = row.row
        expected[row.row] = (
            row,
            entry.revision if receipts is None else receipts[row.row],
            study._row_evidence(row.row) if study is not None and trusted else None,
        )
    return expected, paths, omitted


def compare(
    rows: StudyRecords | StudyPlan | Iterable[ModelJob],
    records: Mapping[str, Run] | Sequence[str | Path] | None = None,
    *,
    report: StudyReport | None = None,
    processes: int = 1,
    cancel: Event | None = None,
) -> dict[str, Any]:
    """Compare the runs of planned rows, without running or changing any of them.

    A ``StudyPlan`` has the report that was declared before the run, and requires
    records that were run for exactly its readings and metric versions. Another
    ``report`` for its rows, such as one with another baseline, and ordinary rows
    give a descriptive comparison: ``report`` can name any metric that the records
    have, and each claim is marked ``post_hoc``. It has its estimate, without an
    interval, a p-value or a conclusion.

    ``metrics`` of the result sets the variants side by side. For each scalar reading
    it has the median of each variant over the points that every variant measured,
    all points with their values or the reason why one has none, and the ``effect``
    on the baseline over the pairs of rows.

    ``records`` is a mapping of opened runs by row name or, for a ``StudyPlan``, a
    sequence of record paths. Paths are opened and checked in up to ``processes``
    workers, and the name of each row is read from its record. The ``Batch`` of the
    plan already has what its report reads from each row. The worker took it from
    the run that it checked and published, and NetLab opens only the files whose
    digest has changed since. Setting ``cancel``
    stops the comparison and raises ``concurrent.futures.CancelledError``.

    With ``StudyRecords``, give no separate ``records``. Missing or refused rows
    appear with their reasons and are excluded from paired estimates. A study
    with no plan needs an explicit report and named records with coordinates.
    Comparisons from an unpinned plan or from records alone are descriptive.
    """
    from ._comparison import compared_metrics, scalar_reading
    from .metrics.paired import PairedClaim, compare_claims
    from .plan import StudyPlan
    from .results import Batch

    if type(processes) is not int or processes < 1:
        raise ValueError("processes must be a positive integer")
    if cancel is not None and not isinstance(cancel, Event):
        raise ValueError("cancel must be a threading.Event or None")
    _check_comparison_cancelled(cancel)
    inventory = rows if isinstance(rows, StudyRecords) else None
    study = (
        inventory.plan
        if inventory is not None
        else (rows if isinstance(rows, StudyPlan) else None)
    )
    if inventory is not None and records is not None:
        raise ValueError("StudyRecords already specifies the publications")
    declared_report = report
    trusted = study is not None and study._trusted
    if study is not None:
        if not trusted and inventory is None:
            raise ValueError(
                "Comparison requires a locally produced StudyPlan "
                "or an independently pinned plan digest"
            )
        if trusted:
            study._require_representable()
        declared_report = study.report
        report = declared_report if report is None else report
        rows = study.rows
        if "metrics" not in report:
            raise ValueError(
                "The study declares no metrics to compare. Give a report with metrics, "
                "an axis and a baseline"
            )
    elif inventory is not None:
        if any(row.row is None for row in inventory.rows):
            raise ValueError("A comparison without a plan needs named publications")
        rows = [
            ModelJob(
                cast(str, row.row),
                {},
                cast(Path, row.path),
                coordinates=dict(row.coordinates),
            )
            for row in inventory.rows
        ]
    if report is None or declared_report is None:
        raise ValueError("Explicit planned rows require a report")
    formal = trusted and report is declared_report
    if "metrics" in declared_report:
        selected, levels = _validate(declared_report)
    else:
        # The plan promises no readings, so every record has what its own job kept.
        selected, levels = (
            StudyReadings(outputs=None, price_equipment=False, metrics={}),
            {},
        )
    if report is not declared_report:
        levels = _validate(report)[1]
    plan, keys, pairs, claim_pairs = _comparison_grid(
        cast(Iterable[ModelJob], rows), report
    )
    if study is None and any(
        row._inputs is not None
        and row._inputs.declared_study
        and (row._study is None or "metrics" in row._study["settings"])
        for row in plan
    ):
        raise ValueError(
            "Rows from a declared study require their StudyPlan for comparison"
        )
    receipts = study.receipts if study is not None else None
    if receipts is not None and inventory is None and receipts.keys() != keys.keys():
        raise ValueError(
            f"The study is unfinished: {len(receipts)} of {len(keys)} rows are "
            "published. Finish it, or read what there is with read_study"
        )
    if trusted:
        _check_source_versions(plan)
    probabilities = tuple(levels.values())
    solved: dict[str, _FileReadings] = {}
    if isinstance(records, Batch) and records.study is study and formal:
        files = records._files()
        solved = _solved_readings(files, plan, cancel)
        records = [file.path for name, file in files.items() if name not in solved]
    if isinstance(records, Mapping):
        _require_record_names(keys, records)
        records = {name: records[name] for name in keys}
        checks = {}
        for row in plan:
            _check_comparison_cancelled(cancel)
            record = records[row.row]
            if study is None:
                check_row(row, record)
            else:
                assert receipts is not None
                _check_row(
                    row,
                    record,
                    receipt=receipts[row.row],
                    evidence=study._row_evidence(row.row),
                    cache={},
                )
            checks[row.row] = _check_run(
                record, report, selected, formal=study is not None
            )
        digests = {name: _model_digest(records[name]) for name in keys}
        unavailable = {name for name, digest in digests.items() if digest is None}
        built_pairs = _shared_build_pairs(plan, pairs, report, unavailable)
        traces = {
            name: _build_trace(records[name]) for pair in built_pairs for name in pair
        }
        _check_shared_evidence(traces, built_pairs, report.get("shared_through"))
        claim_units = _check_claim_units(
            report,
            {name: _reading_units(targets) for name, targets in checks.items()},
            claim_pairs,
        )
        values = {
            row: _measurements(records[row], checks[row], report, probabilities)
            for row in keys
        }
        loads = {name: _healthy_load(checks[name]) for name in keys}
        draws = {name: _draws(checks[name]) for name in keys}
        capacity = {name: _capacity(records[name], report) for name in keys}
    elif inventory is not None or (
        study is not None
        and receipts is not None
        and isinstance(records, Sequence)
        and not isinstance(records, (str, bytes))
        and all(isinstance(path, (str, Path)) for path in records)
    ):
        expected: _ExpectedRows
        if inventory is not None:
            expected, paths, omitted = _inventory_files(
                inventory, plan, report, trusted=trusted
            )
        else:
            assert (
                study is not None
                and receipts is not None
                and isinstance(records, Sequence)
            )
            expected = {
                row.row: (row, receipts[row.row], study._row_evidence(row.row))
                for row in plan
                if row.row not in solved
            }
            paths, omitted = tuple(records), solved
        observed = _read_comparison_files(
            paths,
            expected,
            report,
            selected,
            probabilities,
            processes,
            cancel,
            verify_plan=trusted,
        )
        observed.update(omitted)
        observed = {name: observed[name] for name in keys}
        digests = {name: observed[name].model_digest for name in keys}
        unavailable = {name for name, digest in digests.items() if digest is None}
        built_pairs = _shared_build_pairs(plan, pairs, report, unavailable)
        _check_shared_evidence(
            {name: result.trace for name, result in observed.items()},
            built_pairs,
            report.get("shared_through"),
        )
        claim_units = _check_claim_units(
            report,
            {name: result.units for name, result in observed.items()},
            claim_pairs,
        )
        values = {name: result.values for name, result in observed.items()}
        loads = {name: result.healthy_load for name, result in observed.items()}
        draws = {name: result.draws for name, result in observed.items()}
        capacity = {name: result.capacity for name, result in observed.items()}
    else:
        raise ValueError(
            "Comparison requires a mapping of row names to published Runs "
            "or a StudyPlan with a sequence of publication paths"
        )
    names = _scalar_metrics(report.get("metrics", ()), levels)
    scalars = {
        row: {name: scalar_reading(found, name, levels) for name in names}
        for row, found in values.items()
    }
    planned = {job.row: job for job in plan}
    claims = {}
    for name, claim in report.get("claims", {}).items():
        metric = claim["metric"]
        left_values, right_values = {}, {}
        for before, after in claim_pairs[name]:
            for dest, row in ((left_values, before), (right_values, after)):
                dest[before] = scalars[row][metric].paired(planned[row])
        claims[name] = PairedClaim(
            metric,
            right_values,
            left_values,
            claim["normalization"],
            claim.get("equivalence_margin"),
            str(claim["variant"]),
            str(report.get("baseline")),
        )
    results = {}
    if claims:
        significance = report.get("significance")
        assert significance is not None  # the report check requires it with claims
        results = compare_claims(
            claims, family=report.get("family", ()), alpha=significance
        )
        for name, result in results.items():
            result["effect_unit"] = claim_units[name]
            if not formal:
                result["post_hoc"] = True
                if result["status"] == "tested":
                    # A test holds for a claim that was chosen before the results.
                    result.update(
                        status="not tested",
                        conclusion="descriptive",
                        **dict.fromkeys(("ci_low", "ci_high", "t_stat", "p", "p_adj")),
                    )
    _check_comparison_cancelled(cancel)
    declared = {}
    for name, claim in report.get("claims", {}).items():
        aimed = claim["metric"], _coordinate(claim["variant"], name)
        declared.setdefault(aimed, (name, claim["normalization"]))
    return {
        "rows": values,
        "metrics": compared_metrics(
            plan,
            keys,
            pairs,
            scalars,
            names,
            _coordinate(report.get("baseline"), "baseline"),
            report.get("significance"),
            declared,
            formal=formal,
        ),
        "pairs": tuple(pairs),
        "claims": results,
        **(
            {
                "healthy_loads": loads,
                "draw_differences": tuple(
                    compare_draws(draws[before], draws[after])
                    for before, after in pairs
                ),
            }
            if "placement" in report
            else {}
        ),
        **_added_capacity(pairs, capacity, report),
        **_same_model_rows(digests),
    }
