"""Select study readings, measure published rows and compare them by coordinates."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, fields
from decimal import Decimal
from fractions import Fraction
from itertools import zip_longest
from math import isfinite
from typing import TYPE_CHECKING, Any, Literal, NotRequired, TypedDict, cast

from .jobs import (
    Coordinate,
    JobRecord,
    ModelJob,
    _input,
    _job_coordinates,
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
    Checked,
    _answered,
    _checked,
    _delivered,
    _placement_availability,
    _placement_latency,
    _question,
    _study_index,
    _typed_answer,
)
from .metrics.path_stretch import STRETCH_REFERENCE
from .run_record import (
    OUTPUTS,
    _check_build_steps,
    _digest,
    _same_typed,
    priced_totals,
    record_status,
)

if TYPE_CHECKING:
    from .metrics.paired import Normalization, SeedValue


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
    outputs: NotRequired[Sequence[str]]
    shared_through: NotRequired[str]


class StudyReadings(TypedDict):
    outputs: dict[str, bool]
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
        "shared_through",
    ):
        if key in report and not _name(report.get(key)):
            raise ValueError(f"{key} must name a nonempty string")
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
    outputs = _names(report.get("outputs", ()), "outputs")
    for output in outputs:
        if output not in OUTPUTS:
            raise ValueError(f"Unknown engine reading {output!r}")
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
    selected: StudyReadings = {
        "outputs": dict.fromkeys(
            (*outputs, *(["cost_distribution", "reference_cost"] if latency else [])),
            True,
        ),
        "price_equipment": "cost_power" in metrics,
        "metrics": versions,
    }
    return selected, levels


def _pairs(rows: list[ModelJob], axis: str, baseline: tuple[type, Coordinate]):
    axes = None
    keys, points = {}, {}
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
    return keys, pairs


def _prefix(record: JobRecord, boundary: str) -> list:
    build = record.get("build") or {}
    if build.get("status") != "completed":
        raise ValueError(f"missing completed build evidence through {boundary!r}")
    model = record["provenance"]["model"]
    digest = _digest(model["document"].encode("utf-8"))
    if model["sha256"] != digest:
        raise ValueError("published model document digest does not match")
    steps = _check_build_steps(build.get("steps"), model_digest=digest)
    matches = [i for i, step in enumerate(steps) if step["name"] == boundary]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one build step named {boundary!r}")
    return [(step["name"], step["output_digest"]) for step in steps[: matches[0] + 1]]


def _measurement(
    record: JobRecord,
    checked: Checked,
    report: StudyReport,
    metric: str,
    probabilities: Sequence[float],
    availability,
) -> Any:
    alpha = metric == "alpha_star"
    kind = "max_scale" if alpha else "placement"
    question = report.get(kind)
    assert question is not None  # the report check requires the metric's question
    outcome = _question(record, question)
    if outcome["status"] != "answered":
        raise ValueError(
            f"Question {question!r} is {outcome['status'].replace('_', ' ')}"
        )
    answer = _typed_answer(checked, question, kind)
    if metric in ("alpha_star", "delivered"):
        index = _study_index(answer, report.get(_STUDY[kind]))
        healthy = answer["result"]["studies"][index]["cases"][0]
        if "failed" in healthy or healthy["causes"]:
            raise ValueError(f"Question {question!r} has no answered healthy reference")
        if alpha:
            scale, stop = healthy["scale"], healthy["stop_reason"]
            if stop == "unbounded":
                raise ValueError(
                    f"Question {question!r} healthy case fits every multiple "
                    "of its grid; it has no largest scale"
                )
            if scale is None:
                raise ValueError(
                    f"Question {question!r} has no scale that fits on its grid"
                )
            if stop != "resolution":
                # At up_to, or where the next step cannot be offered, more may fit.
                raise ValueError(
                    f"Question {question!r} scale search stopped at {stop}; "
                    f"{scale} is only a lower bound"
                )
            return Fraction(scale)
        return {"amount": _delivered(answer, healthy), "rate_unit": answer["rate_unit"]}
    if metric == "latency_stretch":
        stretch, reason = _placement_latency(
            outcome, answer, _study_index(answer, report.get("failure_study"))
        )
        # One reference; the reading names it.
        return {**stretch, "reference": STRETCH_REFERENCE}, reason
    curve, healthy = availability(answer, report.get("failure_study"))
    if metric == "bac":
        return {
            "curve": curve,
            "area": curve.event_area,
            "healthy": healthy,
            "rate_unit": answer["rate_unit"],
            "bandwidth_shares": {p: curve.bw_at(p) for p in probabilities},
        }
    prices = priced_totals(record["provenance"].get("equipment_totals"))
    level = _probability(report.get("reliable_bw_level"), "reliable_bw_level")
    share = curve.bw_at(level)
    rates = asdict(
        cost_power_rates(
            (
                CostPowerObservation(
                    float(prices["capex"]),
                    float(prices["power"]),
                    float(healthy),
                    share,
                ),
            )
        )
    )
    value = {**rates, "rate_unit": answer["rate_unit"], "reliable_bw_level": level}
    reason = None if share else f"no reliable delivery at level {level}"
    return value, reason


def _measurements(
    record: JobRecord,
    checked: Checked | None,
    report: StudyReport,
    probabilities: Sequence[float],
) -> dict[str, dict[str, Any]]:
    """The report's metrics from a record and the answers its check returned."""
    measured = None

    def availability(answer, name):
        nonlocal measured
        if measured is None:
            result = _placement_availability(answer, _study_index(answer, name))
            if result is None:
                raise ValueError(
                    f"Study {name!r} has no established event availability"
                )
            measured = result[:2]
        return measured

    values = {}
    for metric in report["metrics"]:
        try:
            if checked is None:
                raise ValueError(f"Row status is {record['status']}")
            value = _measurement(
                record, checked, report, metric, probabilities, availability
            )
        except (
            AttributeError,
            KeyError,
            TypeError,
            IndexError,
            ZeroDivisionError,
            OverflowError,
        ) as error:
            # A missing or damaged field of the record: this metric only.
            kind = "max_scale" if metric == "alpha_star" else "placement"
            where = f"question {report.get(kind)!r}"
            if _STUDY[kind] in report:
                where += f", study {report.get(_STUDY[kind])!r}"
            values[metric] = {
                "status": "not established",
                "reason": f"Incomplete {metric} reading of {where} ({error})",
            }
        except ValueError as error:
            values[metric] = {"status": "not established", "reason": str(error)}
        else:
            # A reading with an unavailable (None) value says why.
            reason = None
            if metric in ("latency_stretch", "cost_power"):
                value, reason = value
            values[metric] = {
                "status": "established",
                "value": value,
                **({"reason": reason} if reason else {}),
            }
    return values


def _check_run(
    record: object, report: StudyReport, selected: StudyReadings
) -> Checked | None:
    """Refuse a record that is not a run record, has no run status, was not run for the report or fails the record check.

    The record check is the one every reader of ``netlab.metrics.model`` runs
    first. It does not require completeness: a row that did not complete, and
    a question the runner refused or could not answer, pass it and their
    metrics are not established. Every question the report names must be in
    the record, and its study must be one the answered question has. The
    result is the check's answers, ``None`` for a row that did not complete.
    """
    if record_status(record) != "completed":
        return None
    assert isinstance(record, Mapping)
    row = record.get("row")
    label = "The record" if row is None else f"Record {row!r}"
    settings = record.get("settings")
    if (
        not isinstance(settings, Mapping)
        or settings.get("outputs") != selected["outputs"]
        or settings.get("price_equipment", False) is not selected["price_equipment"]
    ):
        raise ValueError(f"{label} was not run with the report's readings")
    provenance = record.get("provenance")
    recorded = provenance.get("metrics") if isinstance(provenance, Mapping) else None
    if recorded != selected["metrics"]:
        raise ValueError(
            f"{label} was run for metrics {recorded}, the report asks for {selected['metrics']}"
        )
    try:
        checked = _checked(cast(JobRecord, record))
    except ValueError as error:
        reason = str(error).removeprefix(f"Row {row!r} fails the record check: ")
        raise ValueError(f"{label} fails the record check: {reason}") from error
    for key in ("placement", "max_scale"):
        name = report.get(key)
        if name is None or checked is None:
            continue
        try:
            answer = _answered(cast(JobRecord, record), name, key, checked)
            if answer is not None:
                _study_index(answer, report.get(_STUDY[key]))
        except ValueError as error:
            raise ValueError(f"{label}: {error}") from error
    return checked


def check_row(row: ModelJob, record: JobRecord) -> None:
    """Refuse a record that was not run for its planned row.

    The row is checked on its own, whatever else the record carries. The
    record must be a run record with the row's name and coordinates. A
    completed record must have run the row's model: NetLab-Model writes the
    planned model, and its digest must be both the recorded digest and the
    recorded document's. A row that declares build steps also needs exactly
    those steps, equal in type and value at every level: ``True``, ``1`` and
    ``1.0`` differ, and so do the keys ``1`` and ``"1"``.
    """
    name = _input(row.row, "row name")
    planned, issues = _job_coordinates(row)
    coordinates = record.get("coordinates") if isinstance(record, Mapping) else None
    status = record_status(record)
    if (
        issues
        or record.get("row") != name
        or not isinstance(coordinates, Mapping)
        or {a: _coordinate(v, a) for a, v in coordinates.items()}
        != {a: _coordinate(v, a) for a, v in planned.items()}
    ):
        raise ValueError(
            f"Record {name!r} does not match its planned row identity and coordinates"
        )
    if status != "completed":
        return
    if row.build_steps:
        build = record.get("build")
        steps = build.get("steps") if isinstance(build, Mapping) else None
        if not _same_typed(_input(row.build_steps, f"Row {name!r} build_steps"), steps):
            raise ValueError(
                f"Record {name!r} was built by other steps than its planned row"
            )
    provenance = record.get("provenance")
    model = provenance.get("model") if isinstance(provenance, Mapping) else None
    if not isinstance(model, Mapping) or not isinstance(model.get("document"), str):
        raise ValueError(f"Record {name!r} has no published model document")
    _, document = _written_model(row)
    digest = _digest(document.encode("utf-8"))
    if (
        model.get("sha256") != digest
        or _digest(model["document"].encode("utf-8")) != digest
    ):
        raise ValueError(
            f"Record {name!r} was run on another model than its planned row"
        )


def measure(record: JobRecord, *, report: StudyReport) -> dict[str, dict[str, Any]]:
    """Read the report's metrics from one published run record; run nothing.

    Each metric is ``{"status": "established", "value": ...}`` or
    ``{"status": "not established", "reason": ...}``. An invalid report, a
    record of another schema or without a run status, and a completed record
    that was not run with the report's readings or fails the record check
    raise ``ValueError``.
    """
    selected, levels = _validate(report)
    checked = _check_run(record, report, selected)
    return _measurements(record, checked, report, tuple(levels.values()))


def _scalar(result: dict, metric: str, levels: dict[str, float]) -> SeedValue:
    """A claim's value from one row's readings."""
    from .metrics.paired import Unavailable

    kind, _, part = metric.partition(".")
    reading = result[kind]
    value = reading.get("value")
    if value is None:
        return None
    if kind == "delivered":
        value = value["amount"]
    elif kind == "bac" and part in levels:
        value = value["bandwidth_shares"][levels[part]]
    elif part:
        value = value[part]
    # A reading that says why some of its values are missing or unbounded
    # passes that reason to the claim.
    if (value is None or not isfinite(value)) and "reason" in reading:
        return Unavailable(reading["reason"])
    return None if value is None else float(value)


def _check_claim_units(
    report: StudyReport,
    records: Mapping[str, JobRecord],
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
        question = report.get(kind)
        assert question is not None  # the report check requires it
        variant = _coordinate(claim["variant"], name)
        units: dict[str, str] = {}
        for before, after in pairs:
            if keys[after][0] != variant:
                continue
            for row in (before, after):
                record = records[row]
                if record["status"] != "completed":
                    continue
                outcome = _question(record, question)
                if outcome["status"] == "answered":
                    (answer,) = outcome["observation"]["document"]["answers"]
                    units.setdefault(answer["rate_unit"], row)
        if len(units) > 1:
            stated = ", ".join(f"{unit} in row {row!r}" for unit, row in units.items())
            raise ValueError(
                f"Claim {name!r} compares rows in different rate units: {stated}"
            )


def compare(
    rows: Iterable[ModelJob],
    records: Mapping[str, JobRecord],
    *,
    report: StudyReport,
) -> dict[str, Any]:
    """Compare the planned rows without launching or rewriting any job."""
    from .metrics.paired import PairedClaim, compare_claims

    selected, levels = _validate(report)
    if "axis" not in report or "baseline" not in report:
        raise ValueError("A comparison needs the report's axis and baseline")
    plan = list(rows)
    if not plan:
        raise ValueError("A study needs at least one row")
    baseline = _coordinate(report["baseline"], "baseline")
    keys, pairs = _pairs(plan, report["axis"], baseline)
    if records.keys() != keys.keys():
        raise ValueError(
            f"Record names do not match the plan (missing {keys.keys() - records.keys()}, extra {records.keys() - keys.keys()})"
        )
    checks = {}
    for row in plan:
        record = records[_input(row.row, "row name")]
        check_row(row, record)
        checks[row.row] = _check_run(record, report, selected)
    boundary = report.get("shared_through")
    if boundary is None and (
        any(record.get("build") for record in records.values())
        or any(row.build_steps for row in plan)
    ):
        raise ValueError("Generated rows require a shared_through step")
    if boundary is not None:
        prefixes = {}
        for before, after in pairs:
            if any(records[name]["status"] != "completed" for name in (before, after)):
                continue
            try:
                for name in (before, after):
                    if name not in prefixes:
                        prefixes[name] = _prefix(records[name], boundary)
                for left, right in zip_longest(prefixes[before], prefixes[after]):
                    if left != right:
                        raise ValueError(
                            f"shared steps differ through {boundary!r}: {left and left[0]!r} vs {right and right[0]!r}"
                        )
            except (ValueError, KeyError, TypeError, AttributeError) as error:
                raise ValueError(f"Rows {before!r} and {after!r}: {error}") from error
    _check_claim_units(report, records, keys, pairs)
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
                    dest[before] = _scalar(values[row], metric, levels)
        if not right_values:
            raise ValueError(
                f"Claim {name!r} names an unplanned variant {claim['variant']!r}"
            )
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
