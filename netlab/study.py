"""Select study readings, measure published rows and compare them by coordinates."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, fields, replace
from decimal import Decimal
from functools import cache
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NotRequired, TypedDict, cast

from .failure_law import _resolved_law
from .jobs import (
    Coordinate,
    ModelJob,
    _input,
    _job_coordinates,
    _normalize_job,
    _plain,
    _table_inputs,
    _written_model,
)
from .metrics.cost_rates import (
    COST_POWER_RATES_VERSION,
    CostPowerObservation,
    CostPowerRates,
    cost_power_rates,
)
from .metrics.model import (
    _STRETCH,
    BANDWIDTH_AVAILABILITY_VERSION,
    _delivered,
    _outcome,
    _placement_availability,
    _placement_latency,
    _published,
    _study_index,
    equipment_totals,
)
from .metrics.path_stretch import STRETCH_REFERENCE
from .run_record import (
    OUTPUTS,
    _digest,
    _file_inputs,
    _same_typed,
)

if TYPE_CHECKING:
    from netlab_model import Model
    from ngraph import Outputs

    from .metrics.paired import Normalization, SeedValue
    from .results import Case, Outcome, Run


class StudyClaim(TypedDict):
    variant: Coordinate
    metric: str
    normalization: Normalization
    equivalence_margin: NotRequired[float]


class StudyReport(TypedDict):
    metrics: Sequence[str]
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
    outputs: NotRequired[Outputs | None]
    shared_through: NotRequired[str | None]


class StudyReadings(TypedDict):
    outputs: Outputs | None
    price_equipment: bool
    metrics: dict[str, str]


_REQUIRED = {
    "delivered": ("placement",),
    "alpha_star": ("max_scale",),
    "bac": ("placement", "failure_study", "bw_levels"),
    "cost_power": ("placement", "failure_study", "reliable_bw_level"),
    "latency_stretch": ("placement",),
}
# The report field that names the study each question is read in.
_STUDY = {"placement": "failure_study", "max_scale": "max_scale_study"}
_COST_FIELDS = tuple(field.name for field in fields(CostPowerRates))
_VERSIONS = {
    "delivered": "1",
    "alpha_star": "1",
    "bac": BANDWIDTH_AVAILABILITY_VERSION,
    "cost_power": COST_POWER_RATES_VERSION,
    "latency_stretch": "2",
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
    """Validate a report and return its reading options for ModelJob."""
    return _validate(report)[0]


def _validate(report: StudyReport) -> tuple[StudyReadings, dict[str, float]]:
    """The report's reading options and its BW levels by claim name."""
    from .results import _output_flags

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
            if not report.get(key):
                raise ValueError(f"Metric {metric!r} requires the {key!r} reading")
    for key in (
        "axis",
        "placement",
        "max_scale",
        "failure_study",
        "max_scale_study",
    ):
        if key in report and not _name(report.get(key)):
            raise ValueError(f"{key} must name a nonempty string")
    if (boundary := report.get("shared_through")) is not None and not _name(boundary):
        raise ValueError("shared_through must be None or a nonempty step name")
    for key, question in (
        ("failure_study", "placement"),
        ("max_scale_study", "max_scale"),
    ):
        if key in report and question not in report:
            raise ValueError(f"{key} names a study of the {question!r} question")
    if ("axis" in report) != ("baseline" in report):
        raise ValueError("A report names its axis and its baseline together")
    alone = sorted(
        report.keys() & {"claims", "family", "significance", "shared_through"}
    )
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
    outputs = report.get("outputs")
    if unsupported := sorted(_output_flags(outputs).keys() - OUTPUTS):
        raise ValueError(f"Unknown engine reading {unsupported[0]!r}")
    scalars = set(metrics) - {"bac", "cost_power", "latency_stretch"}
    if "latency_stretch" in metrics:
        scalars.update(
            f"latency_stretch.{phase}_{name}"
            for phase in ("healthy", "failure")
            for name in _STRETCH
        )
    if "bac" in metrics:
        scalars.update(f"bac.{name}" for name in ("area", *levels))
    if "cost_power" in metrics:
        scalars.update(f"cost_power.{field}" for field in _COST_FIELDS)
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
        if not claims:
            raise ValueError("A report without claims cannot name a significance")
        alpha = _input(report["significance"], "significance")
        if type(alpha) not in (int, float) or not 0 < alpha < 1:
            raise ValueError("significance must be between zero and one")
    versions = {metric: _VERSIONS[metric] for metric in metrics}
    if claims:
        from .metrics.paired import PAIRED_COMPARISON_VERSION

        versions["paired"] = PAIRED_COMPARISON_VERSION
    latency = "latency_stretch" in metrics
    if latency:
        from ngraph import Outputs

        outputs = replace(
            outputs if outputs is not None else Outputs(),
            cost_distribution=True,
            reference_cost=True,
        )
    selected: StudyReadings = {
        "outputs": outputs,
        "price_equipment": "cost_power" in metrics,
        "metrics": versions,
    }
    return selected, levels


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
        key = {a: _coordinate(v, a) for a, v in coordinates.items()}
        unswept = tuple(key[a] for a in sorted(axes))
        variant = key[axis]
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


def _measurement(
    record: Run,
    report: StudyReport,
    metric: str,
    probabilities: Sequence[float],
    outcome: Outcome,
    index: int,
    reference: Case | None,
    availability,
) -> tuple[Any, str | None]:
    if metric in ("alpha_star", "delivered"):
        healthy = reference
        assert healthy is not None
        if healthy.failure is not None:
            raise ValueError(f"Healthy reference failed: {healthy.failure.message}")
        if healthy.causes:
            raise ValueError(
                f"Question {outcome.name!r} has no answered healthy reference"
            )
        if metric == "delivered":
            return {"amount": _delivered(healthy), "rate_unit": outcome.rate_unit}, None
        scale, stop = healthy.scale, healthy.stop_reason
        if stop == "unbounded":
            raise ValueError(
                f"Question {outcome.name!r} healthy case fits every multiple "
                "of its grid; it has no largest scale"
            )
        if scale is None:
            raise ValueError(
                f"Question {outcome.name!r} has no scale that fits on its grid"
            )
        if stop != "resolution":
            raise ValueError(
                f"Question {outcome.name!r} scale search stopped at {stop}; "
                f"{scale} is only a lower bound"
            )
        return scale, None
    if metric == "latency_stretch":
        payload = _published(record)
        question = next(q for q in payload["questions"] if q["name"] == outcome.name)
        stretch, reason = _placement_latency(
            question["observation"], record._answers[outcome.name], index
        )
        return {**stretch, "reference": STRETCH_REFERENCE}, reason
    curve, healthy, _, _ = availability()
    assert curve is not None
    if metric == "bac":
        return {
            "curve": curve,
            "area": curve.event_area,
            "healthy": healthy,
            "rate_unit": outcome.rate_unit,
            "bandwidth_shares": {p: curve.bw_at(p) for p in probabilities},
        }, None
    prices = equipment_totals(record)
    level = _probability(report.get("reliable_bw_level"), "reliable_bw_level")
    share = curve.bw_at(level)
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
    return value, None if share else f"no reliable delivery at level {level}"


def _measurements(
    record: Run,
    selected: dict[str, tuple[Outcome, int | None]],
    report: StudyReport,
    probabilities: Sequence[float],
) -> dict[str, dict[str, Any]]:
    """Reduce only the readings selected by the report."""

    @cache
    def cases(kind: str) -> Sequence[Case]:
        outcome, index = selected[kind]
        assert index is not None
        return outcome._published_cases(index)

    @cache
    def availability():
        return _placement_availability(cases("placement"), curve=True)

    values = {}
    for metric in report["metrics"]:
        kind = "max_scale" if metric == "alpha_star" else "placement"
        try:
            if record.status != "completed":
                raise ValueError(record.reason or f"Row status is {record.status}")
            outcome, index = selected[kind]
            if index is None:
                raise ValueError(
                    outcome.reason or f"Question {outcome.name!r} is {outcome.status}"
                )
            reference = (
                cases(kind)[0] if metric in ("alpha_star", "delivered") else None
            )
            value, reason = _measurement(
                record,
                report,
                metric,
                probabilities,
                outcome,
                index,
                reference,
                availability,
            )
        except (ValueError, OverflowError) as error:
            values[metric] = {"status": "not established", "reason": str(error)}
        else:
            values[metric] = {
                "status": "established",
                "value": value,
                **({"reason": reason} if reason else {}),
            }
    return values


def _check_unanswered_study(model: Model, question: str, study: str) -> None:
    """Check the public prerequisites for a named study on an unanswered question."""
    from netlab_model import State

    table = model.questions
    (row,) = table.rows((f"/{question}",))
    selection = table.get_column("failures")
    if selection is not None and selection.state[int(row)] == State.STATED:
        failures = model.failures
        kinds = failures.column("failure_kind")
        if any(
            name == study and kinds.value_at(i) in ("set", "policy")
            for i, name in enumerate(failures.addresses)
        ):
            return
    raise ValueError(f"Question {question!r} has no study {study!r}")


def _check_run(
    record: Run, report: StudyReport, selected: StudyReadings
) -> dict[str, tuple[Outcome, int | None]]:
    """Check that the published run answers the report as planned."""
    from .results import _output_flags

    payload = _published(record)
    if record.status != "completed":
        return {}
    label = f"Record {record.row!r}"
    settings = payload["settings"]
    if (
        settings.get("outputs") != _output_flags(selected["outputs"])
        or settings.get("price_equipment", False) is not selected["price_equipment"]
    ):
        raise ValueError(f"{label} was not run with the report's readings")
    recorded = payload["provenance"]["metrics"]
    if recorded != selected["metrics"]:
        raise ValueError(
            f"{label} was run for metrics {recorded}, the report asks for {selected['metrics']}"
        )
    targets = {}
    for kind in ("placement", "max_scale"):
        question = report.get(kind)
        if question is None:
            continue
        try:
            outcome = _outcome(record, question, kind)
            study = report.get(_STUDY[kind])
            index = None
            if outcome.status == "answered":
                index = _study_index(record._answers[outcome.name], study)
            elif study is not None:
                assert record.model is not None
                _check_unanswered_study(record.model, outcome.name, study)
        except ValueError as error:
            raise ValueError(f"{label}: {error}") from error
        targets[kind] = (outcome, index)
    return targets


def _selection(
    model: Model, names: tuple[str, ...]
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    from netlab_model import question_order

    from .results import _resolve

    order = question_order(model, names)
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
    """Check a published run against its independently specified effective job."""
    from netlab_model import model_document, view_digest

    from .results import _output_flags

    payload = _published(record)
    if not isinstance(row, ModelJob):
        raise ValueError("A planned row must be a ModelJob")
    name = _input(row.row, "row name")
    coordinates, issues = _job_coordinates(row)
    if (
        issues
        or record.row != name
        or not _same_typed(coordinates, payload["coordinates"])
    ):
        raise ValueError(
            f"Record {name!r} does not match its planned row identity and coordinates"
        )
    if record.status != "completed":
        return
    label = f"Record {name!r}"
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

    provenance = payload["provenance"]
    try:
        model, document = _written_model(plan)
    except ValueError as error:
        raise ValueError(f"{label} cannot read its planned model: {error}") from error
    if provenance["model"]["sha256"] != _digest(document.encode("utf-8")) or provenance[
        "model"
    ]["view_digest"] != view_digest(model):
        raise ValueError(f"{label} was run on another model than its planned row")

    settings = payload["settings"]
    targets, order = _selection(model, cast(tuple[str, ...], plan.names))
    recorded_targets, _ = _selection(model, tuple(settings["names"]))
    if targets != recorded_targets or order != tuple(record):
        raise ValueError(
            f"{label} was run for another question selection than its planned row"
        )
    time_outputs = None if plan.time_outputs is None else _plain(plan.time_outputs)
    if (
        (row.workers is not None and settings.get("workers") != plan.workers)
        or settings.get("timeout") != plan.timeout
        or settings.get("outputs") != _output_flags(plan.outputs)
        or not _same_typed(settings.get("time_outputs"), time_outputs)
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
    _check_build(plan, payload.get("build"), label)

    try:
        tables, snapshots, files = _table_inputs(model, plan.results)
    except ValueError as error:
        raise ValueError(
            f"{label} cannot read its planned external results: {error}"
        ) from error
    if provenance["results_count"] != len(tables):
        raise ValueError(
            f"{label} has a different number of external results inputs than its planned row"
        )
    if not _same_typed(
        provenance["input_files"], _file_inputs(model.sources, "model") + files
    ):
        raise ValueError(f"{label} input files do not match its planned row")
    if not _same_typed(provenance["tables"], snapshots):
        raise ValueError(f"{label} forwarding tables do not match its planned row")


def measure(record: Run, *, report: StudyReport) -> dict[str, dict[str, Any]]:
    """Read the report's metrics from one published run without solving."""
    selected, levels = _validate(report)
    targets = _check_run(record, report, selected)
    return _measurements(record, targets, report, tuple(levels.values()))


def _scalar(
    result: dict, metric: str, levels: dict[str, float], record: Run
) -> SeedValue:
    """A claim's value from one row's readings."""
    from .metrics.paired import Unavailable

    kind, _, part = metric.partition(".")
    reading = result[kind]
    value = reading.get("value")
    if value is None:
        return Unavailable(
            f"row {record.row!r} {dict(record.coordinates)!r}: {reading['reason']}"
        )
    if kind == "delivered":
        value = value["amount"]
    elif kind == "bac" and part in levels:
        value = value["bandwidth_shares"][levels[part]]
    elif part:
        value = value[part]
    # A reading that says why some of its values are missing or unbounded
    # passes that reason to the claim.
    try:
        number = None if value is None else float(value)
    except OverflowError:
        return Unavailable(
            f"row {record.row!r} {dict(record.coordinates)!r}: value exceeds the display range"
        )
    if (number is None or not isfinite(number)) and "reason" in reading:
        return Unavailable(
            f"row {record.row!r} {dict(record.coordinates)!r}: {reading['reason']}"
        )
    return number


def _check_claim_units(
    report: StudyReport,
    checks: Mapping[str, dict[str, tuple[Outcome, int | None]]],
    keys: dict,
    pairs: list[tuple[str, str]],
) -> None:
    """Refuse a claim whose rows' answers state different rate units.

    Every metric is read in its question's rate unit, a share or a scale too,
    so the rows of one claim must agree before any value is read. A row
    without an answer to the question states none.
    """
    for name, claim in report.get("claims", {}).items():
        kind = "max_scale" if claim["metric"] == "alpha_star" else "placement"
        variant = _coordinate(claim["variant"], name)
        selected = [
            (before, after) for before, after in pairs if keys[after][0] == variant
        ]
        if not selected:
            raise ValueError(
                f"Claim {name!r} names an unplanned variant {claim['variant']!r}"
            )
        units: dict[str, str] = {}
        for before, after in selected:
            for row in (before, after):
                target = checks[row].get(kind)
                if target is not None and (unit := target[0].rate_unit) is not None:
                    units.setdefault(unit, row)
        if len(units) > 1:
            stated = ", ".join(f"{unit} in row {row!r}" for unit, row in units.items())
            raise ValueError(
                f"Claim {name!r} compares rows in different rate units: {stated}"
            )


def _check_shared_evidence(
    plan: list[ModelJob],
    records: Mapping[str, Run],
    pairs: list[tuple[str, str]],
    report: StudyReport,
) -> None:
    generated = any(row.build_steps or row.recipe for row in plan)
    if "shared_through" not in report:
        if generated:
            raise ValueError(
                "Generated rows require an explicit shared_through boundary"
            )
        return
    if not generated:
        raise ValueError("Plain rows do not have a shared_through build boundary")
    boundary = report.get("shared_through")
    evidence = {}
    for before, after in pairs:
        if any(records[name].status != "completed" for name in (before, after)):
            continue
        try:
            for name in (before, after):
                if name in evidence:
                    continue
                build = _published(records[name]).get("build")
                if build is None:
                    raise ValueError(f"Row {name!r} has no completed build evidence")
                steps = build["steps"]
                start = steps[0]["input_digest"]
                prefix = ()
                if boundary is not None:
                    matches = [
                        i for i, step in enumerate(steps) if step["name"] == boundary
                    ]
                    if len(matches) != 1:
                        raise ValueError(
                            f"Row {name!r} must have exactly one build step named {boundary!r}"
                        )
                    prefix = tuple(
                        (step["name"], step["output_digest"])
                        for step in steps[: matches[0] + 1]
                    )
                evidence[name] = (start, prefix)
            if evidence[before][0] != evidence[after][0]:
                raise ValueError("initial model digests differ")
            if evidence[before][1] != evidence[after][1]:
                raise ValueError(f"shared steps differ through {boundary!r}")
        except ValueError as error:
            raise ValueError(f"Rows {before!r} and {after!r}: {error}") from error


def compare(
    rows: Iterable[ModelJob],
    records: Mapping[str, Run],
    *,
    report: StudyReport,
) -> dict[str, Any]:
    """Compare the planned rows without launching or rewriting any job."""
    from .metrics.paired import PairedClaim, compare_claims

    selected, levels = _validate(report)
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
    if not isinstance(records, Mapping):
        raise ValueError(
            "Comparison records must be a mapping of row names to published Runs"
        )
    if records.keys() != keys.keys():
        raise ValueError(
            f"Record names do not match the plan (missing {keys.keys() - records.keys()}, extra {records.keys() - keys.keys()})"
        )
    records = {name: records[name] for name in keys}
    checks = {}
    for row in plan:
        record = records[row.row]
        check_row(row, record)
        checks[row.row] = _check_run(record, report, selected)
    _check_shared_evidence(plan, records, pairs, report)
    _check_claim_units(report, checks, keys, pairs)
    probabilities = tuple(levels.values())
    values = {
        row: _measurements(records[row], checks[row], report, probabilities)
        for row in keys
    }
    claims = {}
    for name, claim in report.get("claims", {}).items():
        metric = claim["metric"]
        variant = _coordinate(claim["variant"], name)
        left_values, right_values = {}, {}
        for before, after in pairs:
            if keys[after][0] == variant:
                for dest, row in ((left_values, before), (right_values, after)):
                    dest[before] = _scalar(values[row], metric, levels, records[row])
        claims[name] = PairedClaim(
            metric,
            right_values,
            left_values,
            claim["normalization"],
            claim.get("equivalence_margin"),
            str(claim["variant"]),
            str(report["baseline"]),
        )
    results = {}
    if claims:
        significance = report.get("significance")
        assert significance is not None  # the report check requires it with claims
        results = compare_claims(
            claims, family=report.get("family", ()), alpha=significance
        )
    return {"rows": values, "pairs": tuple(pairs), "claims": results}
