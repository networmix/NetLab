"""JSON values for inspecting public NetLab results."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from decimal import Decimal
from fractions import Fraction
from math import inf, isfinite
from re import fullmatch
from typing import TYPE_CHECKING, Any, TypeVar, cast

from .results import Quantity

if TYPE_CHECKING:
    from .metrics.model import StaticStudy
    from .plan import StudyPlan
    from .results import Case, Outcome, Run, TimeRun
    from .study import StudyReport
    from .topology import Topology

_T = TypeVar("_T")


def _integer(value: int | None) -> str | None:
    return None if value is None else str(Decimal(value))


def _rational_text(amount: Fraction) -> str:
    return f"{_integer(amount.numerator)}/{_integer(amount.denominator)}"


def _exact(amount: Fraction, unit: str | tuple[str, str] | None = None) -> dict:
    try:
        approx = float(amount)
    except OverflowError:
        approx = None
    if not approx and amount:
        approx = None
    return {
        "exact": _rational_text(amount),
        "approx": approx,
        "unit": list(unit) if isinstance(unit, tuple) else unit,
    }


def json_value(value: object) -> Any:
    """Detach public JSON data and encode exact amounts without losing precision."""
    if isinstance(value, Quantity):
        return _exact(value.amount, value.unit)
    if isinstance(value, Fraction):
        return _exact(value)
    if isinstance(value, float):
        if not isfinite(value):
            raise ValueError(f"Nonfinite JSON number: {value}")
        return value
    if type(value) is int and abs(value) >= 2**53:
        return _integer(value)
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if isinstance(value, Mapping) and all(isinstance(key, str) for key in value):
        return {key: json_value(item) for key, item in value.items()}
    raise ValueError(f"Unsupported JSON view value: {type(value).__name__}")


def _coordinate(value: Any) -> dict:
    if value is not None and type(value) not in (str, bool, int, float):
        raise ValueError(f"Unsupported coordinate: {type(value).__name__}")
    return {
        "type": "null" if value is None else type(value).__name__,
        "value": _integer(value) if type(value) is int else json_value(value),
    }


def _decimal_integer(value: object) -> int:
    if not isinstance(value, str) or not fullmatch(r"[+-]?[0-9]+", value):
        raise ValueError("An integer transport value must be decimal text")
    return int(Decimal(value))


def decode_coordinate(value: object) -> str | bool | int | float | None:
    """Read a typed coordinate without merging values of different types."""
    if not isinstance(value, Mapping) or set(value) != {"type", "value"}:
        raise ValueError("A coordinate needs type and value")
    tag, item = value["type"], value["value"]
    if tag == "int":
        return _decimal_integer(item)
    if tag == "float" and type(item) in (str, int, float):
        try:
            number = float(item)
        except (OverflowError, ValueError):
            number = inf
        if isfinite(number):
            return number
        raise ValueError("A floating coordinate must be finite")
    if (tag == "bool" and type(item) is bool) or (tag == "str" and type(item) is str):
        return item
    if tag == "null" and item is None:
        return None
    raise ValueError("Coordinate type does not match its value")


def decode_coordinates(coordinates: object) -> dict:
    """Read a named mapping of typed coordinates for a model job."""
    if not isinstance(coordinates, Mapping) or any(
        type(key) is not str for key in coordinates
    ):
        raise ValueError("Coordinates must be an object with text keys")
    return {name: decode_coordinate(value) for name, value in coordinates.items()}


def _decode_offset(value: object) -> int | float | Fraction:
    if (
        isinstance(value, Mapping)
        and set(value) == {"type", "value"}
        and value["type"] == "fraction"
    ):
        text = value["value"]
        if not isinstance(text, str) or not fullmatch(r"[+-]?[0-9]+/[0-9]+", text):
            raise ValueError("A rational instant must be numerator/denominator text")
        numerator, denominator = map(_decimal_integer, text.split("/"))
        if not denominator:
            raise ValueError("A rational instant needs a positive denominator")
        return Fraction(numerator, denominator)
    number = decode_coordinate(value)
    if type(number) is int or type(number) is float:
        return number
    raise ValueError("A capture instant needs an int, float or fraction tag")


def decode_settings(settings: object) -> dict:
    """Decode transport options through the public output selection types."""
    from .results import StaticSelection, TimeSelection

    if settings is None:
        return {}
    if not isinstance(settings, Mapping) or settings.keys() - {
        "outputs",
        "time_outputs",
        "time_seed",
    }:
        raise ValueError("Settings accept outputs, time_outputs and time_seed")
    decoded: dict[str, StaticSelection | TimeSelection | int | None] = {}
    if "outputs" in settings:
        outputs = settings["outputs"]
        if outputs is not None and (
            not isinstance(outputs, Mapping)
            or any(type(key) is not str for key in outputs)
        ):
            raise ValueError("outputs must map text flags to booleans")
        decoded["outputs"] = None if outputs is None else StaticSelection(**outputs)
    if "time_outputs" in settings:
        time = settings["time_outputs"]
        if time is not None and (
            not isinstance(time, Mapping)
            or set(time) != {"delivery", "tables_at"}
            or not isinstance(time["tables_at"], (list, tuple))
        ):
            raise ValueError(
                "time_outputs needs delivery and an ordered tables_at array"
            )
        decoded["time_outputs"] = (
            None
            if time is None
            else TimeSelection(
                delivery=time["delivery"],
                tables_at=[_decode_offset(value) for value in time["tables_at"]],
            )
        )
    if "time_seed" in settings:
        seed = settings["time_seed"]
        decoded["time_seed"] = None if seed is None else _decimal_integer(seed)
    return decoded


def _settings_view(run: Run) -> dict:
    time = run.time_outputs
    return {
        **_fields(run, "names", "timeout", "workers", "outputs"),
        "time_outputs": None
        if time is None
        else {
            "delivery": time.delivery,
            "tables_at": [
                {"type": "fraction", "value": _rational_text(instant)}
                if isinstance(instant, Fraction)
                else _coordinate(instant)
                for instant in time.tables_at
            ],
        },
    }


def _fields(source: object, *names: str) -> dict:
    return {name: json_value(getattr(source, name)) for name in names}


def _items(source: Mapping, *names: str) -> dict:
    return {name: json_value(source[name]) for name in names if name in source}


def issues_view(issues: Iterable[Mapping]) -> list[dict]:
    """Serialize detached, located public diagnostics."""
    result = []
    for issue in issues:
        view = _items(
            issue,
            "rule",
            "message",
            "elements",
            "missing_rule",
            "names",
            "requested",
            "applied",
            "row",
            "question",
        )
        if "places" in issue:
            view["places"] = [
                {
                    **_items(place, "source", "line", "column"),
                    "key_path": [
                        _coordinate(key)
                        if type(key) in (int, float)
                        else json_value(key)
                        for key in place["key_path"]
                    ],
                }
                for place in issue["places"]
            ]
        result.append(view)
    return result


def run_view(run: Run, *, detail: bool = False) -> dict:
    """Read row data and ordered question headers, with optional case navigation."""
    source = run.provenance if detail else None
    provenance: dict = {
        "input_files": [
            _items(entry, "kind", "path", "sha256", "input", "step", "parameter")
            for entry in run.input_files
        ],
    }
    if source is not None:
        provenance.update(
            _items(source, "packages", "results_count", "time_metrics_version")
        )
        if "model" in source:
            model = cast(Mapping, source["model"])
            provenance["model"] = _items(model, "sha256", "view_digest")
        if "tables" in source:
            tables = cast(Sequence[Mapping], source["tables"])
            provenance["tables"] = [
                _items(
                    table,
                    "name",
                    "input",
                    "producer",
                    "view_digest",
                    "content_sha256",
                    "case",
                    "captures",
                )
                for table in tables
            ]
    build = run.build if detail else None
    if build is not None:
        build_view = _items(
            build,
            "status",
            "source",
            "step",
            "duration",
            "timeout",
            "packages",
            "input_files",
            "step_timings",
        )
        if "steps" in build:
            build_view["steps"] = [
                _items(
                    step,
                    "name",
                    "input_digest",
                    "output_digest",
                    "input_digests",
                    "failure_pools",
                )
                for step in build["steps"]
            ]
        provenance["build"] = build_view
    return {
        **_fields(
            run,
            "row",
            "status",
            "reason",
            "duration",
            "content_sha256",
            "reuse_key",
            "reuse_refusal",
        ),
        "issues": issues_view(run.issues),
        "coordinates": {
            name: _coordinate(value) for name, value in run.coordinates.items()
        },
        "settings": _settings_view(run),
        "provenance": provenance
        if source is not None or build is not None or provenance["input_files"]
        else None,
        "questions": [outcome_view(run[name], detail=detail) for name in run],
    }


def _select(items: Sequence[_T], offset: int, label: str) -> _T:
    if type(offset) is not int or not 0 <= offset < len(items):
        raise ValueError(
            f"{label} must be a zero-based offset into {len(items)} entries"
        )
    return items[offset]


def _element(element: Mapping) -> dict:
    for kind in ("node", "link", "physical", "domain", "task"):
        if kind in element:
            return {
                "kind": kind,
                "address": json_value(element[kind]),
                **_items(element, "ends", "from", "to"),
            }
    raise ValueError(f"Unknown element reference: {element!r}")


def _causes(causes: Iterable[Mapping]) -> list[dict]:
    return [
        {**_items(cause, "failure", "effect"), "element": _element(cause["element"])}
        for cause in causes
    ]


def _case_ref(case: Case, offset: int) -> dict:
    return {
        **_fields(case, "question", "study", "state", "index"),
        "offset": offset,
    }


def _time_ref(outcome: Outcome, run: TimeRun, study_index: int, run_index: int) -> dict:
    return {
        "question": outcome.name,
        **_fields(run, "study", "task", "index", "control"),
        "occurrence": _integer(run.occurrence),
        "study_index": study_index,
        "run_index": run_index,
    }


def _time_summary(
    outcome: Outcome, run: TimeRun, study_index: int, run_index: int
) -> dict:
    return {
        "ref": _time_ref(outcome, run, study_index, run_index),
        **_fields(run, "status", "complete", "covered", "horizon"),
        "reason": _time_reason(run.reason, run.rate_unit),
    }


def _static_study(
    study: StaticStudy, positions: Mapping[int, int], unit: str | None
) -> dict:
    scale, delay = study.worst_scale_case, study.worst_delay_case
    result = {
        **_fields(study, "name", "state"),
        "seed": _integer(study.seed),
        "iterations": _integer(study.iterations),
        "judged_case_count": len(study.judged_cases),
        "violated_cases": [
            {
                "ref": _case_ref(case, positions[id(case)]),
                "weight": _exact(Fraction(case.weight)),
                "weight_kind": case.weight_kind,
            }
            for case in study.violated_cases
        ],
        "violations": [
            {**_witness(item, unit), **_items(item, "case")}
            for item in study.violations
        ],
        "worst_scale": None,
        "worst_delay": None,
    }
    if scale is not None:
        result["worst_scale"] = {
            "ref": _case_ref(scale, positions[id(scale)]),
            "factor": json_value(scale.scale),
            **_fields(scale, "bound", "stop_reason"),
        }
    if delay is not None and study.worst_delay is not None:
        result["worst_delay"] = {
            "ref": _case_ref(delay, positions[id(delay)]),
            **_fields(
                study.worst_delay,
                "key",
                "limit",
                "within",
                "delivered",
                "offered",
                "share",
            ),
        }
    return result


def outcome_view(outcome: Outcome, *, detail: bool = False) -> dict:
    """Read one question, optionally with its ordered static and timed selections."""
    header = _fields(outcome, "name", "type", "status", "verdict", "reason", "duration")
    header["failure_seeds"] = [_integer(seed) for seed in outcome.failure_seeds]
    time_studies = (
        outcome.time_studies
        if outcome.type == "loss_over_time" and outcome.status == "answered"
        else ()
    )
    header["time_complete"] = (
        all(run.complete for study in time_studies for run in study.runs)
        if any(study.runs for study in time_studies)
        else None
    )
    if not detail:
        return header
    cases = outcome.cases
    positions = {id(case): offset for offset, case in enumerate(cases)}
    return {
        **header,
        "issues": issues_view(outcome.issues),
        "missing_inputs": list(outcome.missing_inputs),
        "cases": [
            {"ref": _case_ref(case, offset), "causes": _causes(case.causes)}
            for offset, case in enumerate(cases)
        ],
        "static_studies": [
            _static_study(study, positions, outcome.rate_unit)
            for study in outcome.static_studies
        ],
        "time_studies": [
            {
                "study_index": study_index,
                "seed": _integer(study.seed),
                "iterations": _integer(study.iterations),
                **_fields(
                    study,
                    "name",
                    "task",
                    "worst_loss",
                    "weighted_loss",
                    "largest_convergence",
                ),
                "runs": [
                    _time_summary(outcome, run, study_index, run_index)
                    for run_index, run in enumerate(study.runs)
                ],
            }
            for study_index, study in enumerate(time_studies)
        ],
    }


def _reading(status: str, value: Any = None, reason: str | None = None) -> dict:
    result = {"status": status, "value": value}
    if reason is not None:
        result["reason"] = reason
    return result


def _effect(elements: Mapping) -> list[dict]:
    nodes = [{"kind": "node", "address": address} for address in elements["nodes"]]
    return nodes + [
        _element(element) for kind in ("links", "edges") for element in elements[kind]
    ]


def _witness(item: Mapping, rate_unit: str | None) -> dict:
    bound = item["bound"]
    units = {"max_loss": rate_unit, "max_utilization": None, "max_delay": None}
    if bound not in units:
        raise ValueError(f"Unknown violation bound {bound!r}")
    if bound == "max_loss" and rate_unit is None:
        raise ValueError("A loss witness requires its rate unit")
    return {
        **_items(item, "bound", "demands"),
        **({"edge": _element(item["edge"])} if "edge" in item else {}),
        "value": _exact(Fraction(item["value"]), units[bound]),
        "limit": _exact(Fraction(item["limit"]), units[bound]),
    }


def case_view(outcome: Outcome, offset: int, *, include_topology: bool = False) -> dict:
    """Read the selected static case at its zero-based position in the outcome."""
    case = _select(outcome.cases, offset, "Case offset")
    failure = case.failure
    kind = case.kind
    ref = _case_ref(case, offset)
    position = (case.study, case.state, case.index)
    view = {
        "ref": ref,
        "kind": kind,
        "weight_kind": case.weight_kind,
        "weight": _exact(Fraction(case.weight)),
        "failure": None
        if failure is None
        else _fields(failure, "kind", "message", "in_source"),
        "causes": _causes(case.causes),
        "down": _effect(case.down),
        "drop": _effect(case.drop),
        "drained": {kind: _effect(elements) for kind, elements in case.drained.items()},
        "circuits": json_value(case.circuits),
        "violations": [
            _witness(item, case.rate_unit)
            for item in outcome.violations
            if (item["study"], item["state"], item["case"]) == position
        ],
    }
    applicable = {
        "placement": ("demands", "loads", "delay_within"),
        "replay": ("demands", "delay_within", "table"),
        "max_flow": ("pairs",),
        "max_scale": ("scale",),
    }[kind]
    if kind in ("placement", "replay"):
        view["targets"] = _targets(case)
    view.update(
        {
            key: _reading("inapplicable")
            for key in ("demands", "loads", "delay_within", "table", "pairs", "scale")
        }
    )
    if failure is not None:
        view.update(
            {key: _reading("refused", reason=failure.message) for key in applicable}
        )
    elif kind in ("placement", "replay"):
        view.update(_placement(case))
    elif kind == "max_flow":
        view["pairs"] = _reading(
            "observed",
            [_fields(pair, "sources", "destinations", "flow") for pair in case.pairs],
        )
    else:
        view["scale"] = _reading(
            "observed",
            {
                "factor": json_value(case.scale),
                **_fields(case, "bound", "stop_reason", "best_probe"),
            },
        )
    if include_topology:
        from .topology import topology

        view["topology"] = topology_view(topology(case.model, case=case))
    return view


def _configured_amount(value: object, unit: str | None = None) -> dict:
    if not isinstance(value, (int, float, Fraction)) or isinstance(value, bool):
        raise ValueError(f"Expected a numeric question target, got {value!r}")
    # Model settings interpret a float by its shortest round-tripping decimal.
    return _exact(Fraction(str(value) if isinstance(value, float) else value), unit)


def _limits(value: object, unit: str | None) -> list[dict] | None:
    if value is None:
        return None
    entries = value.items() if isinstance(value, Mapping) else ((None, value),)
    return [
        {"demands": selector, "limit": _configured_amount(limit, unit)}
        for selector, limit in entries
    ]


def _targets(case: Case) -> dict:
    """Project the effective question's declared placement and replay targets."""
    questions = case.model.questions
    (row,) = questions.rows((case.question,))

    def value(field: str) -> object:
        effective = questions.effective_at(field, int(row))
        return effective[0] if effective is not None else None

    utilization = value("max_utilization")
    delay = _limits(value("max_delay"), case.time_unit)
    percentile = value("delay_percentile") if delay else None
    return {
        "max_loss": _limits(value("max_loss"), case.rate_unit),
        "max_utilization": (
            _configured_amount(utilization) if utilization is not None else None
        ),
        "max_delay": delay,
        "delay_percentile": (
            _configured_amount(100 if percentile is None else percentile, "%")
            if delay
            else None
        ),
    }


def _placement(case: Case) -> dict:
    leaves: dict[str, list[dict]] = {}
    for leaf in case.leaves:
        leaves.setdefault(leaf.demand, []).append(
            _fields(leaf, "expansion", "sources", "destinations", "delivered")
        )
    delivered, excused = case.delivered, case.excused
    result = {
        "demands": _reading(
            "observed",
            [
                {
                    "demand": demand,
                    "offered": json_value(offered),
                    "delivered": json_value(delivered[demand]),
                    "excused": json_value(excused[demand]),
                    "leaves": leaves.get(demand, []),
                }
                for demand, offered in case.offered.items()
            ],
        )
    }
    if case.kind == "replay":
        table = case.table
        result["table"] = (
            _reading("observed", table)
            if table is not None
            else _reading("unavailable")
        )
    if case.kind == "placement":
        if case.has_loads:
            result["loads"] = _reading(
                "observed",
                [
                    {
                        "scope": {"kind": kind, "address": address},
                        "directions": [
                            {"load_key": list(key), "amount": json_value(amount)}
                            for key, amount in directions.items()
                        ],
                    }
                    for (kind, address), directions in case.loads.items()
                ],
            )
        else:
            result["loads"] = _reading("not_requested")
    if case.has_delay_reading:
        result["delay_within"] = _reading(
            "observed",
            [
                _fields(
                    delay,
                    "key",
                    "limit",
                    "within",
                    "delivered",
                    "offered",
                    "share",
                    "refusal",
                )
                for delay in case.delay_within
            ],
        )
    elif case.has_delay_bounds:
        result["delay_within"] = _reading(
            "unavailable",
            reason="The declared delay bound has no reading for this case",
        )
    else:
        result["delay_within"] = _reading(
            "inapplicable", reason="No delay bound was declared"
        )
    return result


def _time_reason(reason: Any, rate_unit: str | None) -> Any:
    if not isinstance(reason, Mapping) or reason.get("kind") != "gate":
        return json_value(reason)
    checks = []
    for check in reason["checks"]:
        entry = _items(check, "question", "kind", "message", "places", "cases")
        if "q" in check:
            entry["q"] = _exact(Fraction(check["q"]), rate_unit)
        if "violations" in check:
            entry["violations"] = [
                {
                    **_witness(witness, rate_unit),
                    **_items(
                        witness,
                        "study",
                        "state",
                        "case",
                        "within",
                        "delivered",
                        "offered",
                    ),
                }
                for witness in check["violations"]
            ]
        checks.append(entry)
    return {"kind": "gate", "checks": checks}


def timeline_view(outcome: Outcome, study_index: int, run_index: int) -> dict:
    """Read a single time run's observed window and recorded evidence."""
    study = _select(outcome.time_studies, study_index, "Time study index")
    run = _select(study.runs, run_index, "Time run index")
    delivery, captures = run.delivery, run.tables_at
    rate_unit = run.rate_unit
    return {
        **_time_summary(outcome, run, study_index, run_index),
        "seed": _integer(study.seed),
        "weight": _exact(Fraction(run.weight)),
        "causes": _causes(run.causes),
        **_fields(
            run,
            "weight_kind",
            "lost",
            "convergence",
        ),
        "delivery": _reading("not_requested")
        if delivery is None
        else _reading(
            "observed",
            [
                {
                    **_fields(
                        row,
                        "demand",
                        "expansion",
                        "interval",
                        "offered",
                        "delivered",
                        "excused",
                    ),
                    "loss": [
                        {"reason": reason, "amount": json_value(amount)}
                        for reason, amount in row.loss.items()
                    ],
                }
                for row in delivery
            ],
        ),
        "tables_at": _reading("not_requested")
        if captures is None
        else _reading(
            "observed",
            [
                _fields(capture, "instant", "status", "table", "reason")
                for capture in captures
            ],
        ),
        "events": [
            {
                **_items(
                    event, "kind", "instant", "position", "element", "cause", "change"
                ),
                **(
                    {"reason": _time_reason(event["reason"], rate_unit)}
                    if "reason" in event
                    else {}
                ),
            }
            for event in run.events
        ],
    }


def topology_view(topology: Topology) -> dict:
    """Serialize an ordered public topology with resolved wire and direction IDs."""
    effects = topology.effects
    return {
        "physical": [
            {
                **_fields(
                    item,
                    "address",
                    "ends",
                    "holder",
                    "children",
                    "segments",
                    "segment_of",
                    "nodes",
                    "length",
                ),
                "wires": json_value(topology.wires_over(item.address)),
            }
            for item in topology.physical.values()
        ],
        "nodes": [
            _fields(item, "address", "site", "holder", "is_leaf", "wires", "demands")
            for item in topology.nodes.values()
        ],
        "wires": [
            {
                "identity": json_value(wire.identity),
                "carriers": [
                    _fields(carrier, "address", "circuits") for carrier in wire.carriers
                ],
                "directions": [
                    _fields(
                        direction, "identity", "load_key", "metric", "capacity", "delay"
                    )
                    for direction in wire.directions
                ],
            }
            for wire in topology.wires.values()
        ],
        "demands": [
            _fields(item, "address", "holder", "sources", "destinations")
            for item in topology.demands.values()
        ],
        "effects": None
        if effects is None
        else {
            **{
                kind: _fields(getattr(effects, kind), "nodes", "wires", "directions")
                for kind in ("down", "drop", "hard_drain", "soft_drain")
            },
            "circuit_losses": [
                _fields(loss, "wire", "carrier", "down")
                for loss in effects.circuit_losses
            ],
        },
    }


def _plan_header(report: StudyReport) -> dict:
    if "axis" not in report or "baseline" not in report:
        raise ValueError("A study plan view requires an axis and baseline")
    return {"axis": report["axis"], "baseline": _coordinate(report["baseline"])}


def plan_view(plan: StudyPlan) -> dict:
    """Project the declared structure of a plan using its public properties."""
    report = plan.report
    return {
        **_plan_header(report),
        "rows": [job.row for job in plan.rows],
        "metrics": list(report["metrics"]),
    }


def comparison_view(result: Mapping, *, plan: StudyPlan) -> dict:
    """Project public comparison results and their independently declared intent."""
    report = plan.report
    claims = report.get("claims", {})
    return {
        **_plan_header(report),
        "selectors": _items(
            report,
            "placement",
            "failure_study",
            "max_scale",
            "max_scale_study",
            "loss_over_time",
            "time_study",
        ),
        "rows": [
            {
                "row": job.row,
                "coordinates": {
                    name: _coordinate(value) for name, value in job.coordinates.items()
                },
                "readings": {
                    metric: _measurement_view(metric, reading)
                    for metric, reading in result["rows"][job.row].items()
                },
            }
            for job in plan.rows
        ],
        "pairs": [
            {"baseline": base, "variant": variant} for base, variant in result["pairs"]
        ],
        "claims": {
            name: _claim_view(claim, claims[name]["variant"])
            for name, claim in result["claims"].items()
        },
    }


def _claim_view(claim: Mapping, variant: Any) -> dict:
    view = _items(
        claim,
        "metric",
        "normalization",
        "effect_unit",
        "equivalence_margin",
        "status",
        "conclusion",
        "reason",
        "n",
        "estimate",
        "median",
        "mean_diff",
        "ci_low",
        "ci_high",
        "t_stat",
        "p",
        "p_adj",
        "significance",
        "assumption",
        "missing_seeds",
        "unusable_seeds",
    )
    if "exact_estimate" in claim:
        amount = claim["exact_estimate"]
        view["exact_estimate"] = (
            _exact(amount, claim.get("effect_unit"))
            if isinstance(amount, Fraction)
            else json_value(amount)
        )
    view["variant"] = _coordinate(variant)
    return view


def _measurement_view(metric: str, reading: Mapping) -> dict:
    result = _items(reading, "status", "reason", "reasons")
    if "value" not in reading:
        return result
    value = reading["value"]
    if metric == "delivered":
        value = (
            json_value(value)
            if isinstance(value, Quantity)
            else _exact(value["amount"], value["rate_unit"])
        )
    elif metric == "cost_power":
        unbounded = ("cost_per_reliable_delivery", "power_per_reliable_delivery")
        rates = _items(
            value,
            "rate_unit",
            "reliable_bw_level",
            "cost_per_healthy_delivery",
            "power_per_healthy_delivery",
        )
        for key in unbounded:
            amount = value[key]
            reason = reading.get("reasons", {}).get(key) or reading.get("reason")
            rates[key] = (
                _reading("unbounded", reason=reason)
                if amount == inf and reason
                else json_value(amount)
            )
        value = rates
    elif metric == "bac":
        curve = value["curve"]
        value = {
            **_items(value, "area", "rate_unit"),
            "healthy": _exact(value["healthy"], value["rate_unit"]),
            "curve": {
                **_fields(curve, "thresholds", "event_shares"),
                "draw_count": _integer(value["draws"]),
            },
            "bandwidth_shares": [
                {"probability": json_value(level), "share": json_value(share)}
                for level, share in value["bandwidth_shares"].items()
            ],
        }
    elif metric == "time_metrics":
        value = _items(value, "worst_loss", "weighted_loss", "largest_convergence")
    elif metric == "latency_stretch":
        fields = ("p50", "p95", "p99", "WES", "SLO_1_2", "SLO_1_5", "best_path_share")
        value = _items(
            value,
            "reference",
            *(
                f"{phase}_{field}"
                for phase in ("healthy", "failure")
                for field in fields
            ),
        )
    elif metric == "alpha_star":
        value = json_value(value)
    else:
        raise ValueError(f"Unknown comparison metric {metric!r}")
    return {**result, "value": value}
