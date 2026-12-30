"""JSON values for inspecting public NetLab results."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from copy import deepcopy as _deepcopy
from dataclasses import asdict, replace
from decimal import Decimal
from fractions import Fraction
from importlib.resources import files as _files
from itertools import chain, islice, pairwise
from json import JSONEncoder
from json import loads as _loads
from math import inf, isfinite
from pathlib import Path
from re import fullmatch
from typing import TYPE_CHECKING, Any, TypeVar, cast

from . import _screen_cache
from ._limits import delay_percentile, limit_label, limit_unit
from ._link_label import LinkLabels
from ._screen_data import (
    ScreenReason as ScreenReason,
)
from ._screen_data import (
    _reading_reason,
)
from ._screen_data import (
    record_header as record_header,
)
from ._screen_study import (
    ScreenConflict as ScreenConflict,
)
from ._screen_study import (
    ScreenReading as ScreenReading,
)
from ._screen_study import (
    ScreenRecordConflict as ScreenRecordConflict,
)
from ._screen_study import (
    ScreenStudy as ScreenStudy,
)
from ._screen_study import (
    check_screen_records as check_screen_records,
)
from ._screen_study import (
    screen_report as screen_report,
)
from ._screen_study import (
    screen_snapshot as screen_snapshot,
)
from ._screen_study import study_view as study_view
from ._screen_table import table_view as table_view
from ._screen_variants import variants_view as variants_view
from ._selections import attribute_value_counts as attribute_value_counts
from ._selections import selection_counts as selection_counts
from ._view_attributes import geo_location
from ._view_equipment import fabric_optics_view as fabric_optics_view
from ._view_graph import (
    _FULL_TOPOLOGY_BUDGET,
    CaseState,
    Frame,
    Graph,
    Ref,
    WireKey,
    cause_target,
    ref_json,
)
from ._view_groups import group_json
from .results import Quantity
from .run_record import _STEP_FACTS

# The workspace and the command keep the same summaries of checked records.
screen_cache = _screen_cache

if TYPE_CHECKING:
    from netlab_model import Model, Place, Table
    from netlab_topogen import Step

    from ._failure_case import Failures
    from ._view_cases import CaseRows
    from ._view_groups import Groups
    from ._view_moment import Moment, Moments
    from ._view_sites import SiteMap
    from .jobs import ModelJob
    from .metrics.model import StaticStudy
    from .metrics.paired import Unusable
    from .plan import StudyPlan
    from .results import (
        Case,
        LoadPeriod,
        Outcome,
        Run,
        TimeDelivery,
        TimeRun,
        TimeStudy,
    )
    from .study import StudyReport
    from .topology import Topology

_T = TypeVar("_T")
_FACT_PREVIEW_LIMIT = 96


def _number(value: Fraction) -> str:
    from netlab_model import display_number

    return display_number(value)


def _integer(value: int | None) -> str | None:
    from netlab_model import fraction_text

    return None if value is None else fraction_text(value)


def _rational_text(amount: Fraction) -> str:
    from netlab_model import fraction_text

    return fraction_text(amount, ratio=True)


_DISPLAY = _loads(_files("netlab").joinpath("quantity.json").read_bytes())


def _is_long(amount: Fraction, unit: str) -> bool:
    """Whether a time is written in days, hours, minutes and seconds."""
    return amount >= _DISPLAY["longTime"][unit]


def _time_text(
    amount: Fraction,
    unit: str,
    number: Callable[[Fraction], str] | None = None,
    *,
    composite: bool = False,
) -> str:
    """Write a time as ``3 d 1 h 30 min`` from ten minutes on, or in its own unit."""
    from netlab_model import fraction_text, number_display

    if not amount and composite:
        return "0 s"
    if not composite and not _is_long(amount, unit):
        text = _number(amount) if number is None else number(amount)
        return f"{text} {unit}"
    minutes, seconds = divmod(amount / (1000 if unit == "ms" else 1), 60)
    if number is None:
        reading = number_display(seconds)
        rest, exact = reading.text, reading.exact
    else:
        rest, exact = number(seconds), True
    if rest == "60":
        minutes, rest = minutes + 1, "0"
    hours, minutes = divmod(minutes, 60)
    parts = (*divmod(hours, 24), minutes, rest)
    return ("" if exact else "about ") + " ".join(
        f"{fraction_text(count) if isinstance(count, int) else count} {name}"
        for count, name in zip(parts, ("d", "h", "min", "s"), strict=True)
        if count and count != "0"
    )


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
    """Read a coordinate written as ``type`` and ``value``, so that 1 and true differ."""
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
    """Read the typed coordinates of a job, by name."""
    if not isinstance(coordinates, Mapping) or any(
        type(key) is not str for key in coordinates
    ):
        raise ValueError("Coordinates must be an object with text keys")
    return {name: decode_coordinate(value) for name, value in coordinates.items()}


def _decode_offset(value: object) -> int | float | Fraction:
    from netlab_model import read_fraction

    if (
        isinstance(value, Mapping)
        and set(value) == {"type", "value"}
        and value["type"] == "fraction"
    ):
        text = value["value"]
        if not isinstance(text, str) or not fullmatch(r"[+-]?[0-9]+/[0-9]+", text):
            raise ValueError("A rational instant must be numerator/denominator text")
        try:
            return read_fraction(text)
        except ZeroDivisionError:
            raise ValueError(
                "A rational instant needs a positive denominator"
            ) from None
    number = decode_coordinate(value)
    if type(number) is int or type(number) is float:
        return number
    raise ValueError("A capture instant needs an int, float or fraction tag")


def decode_settings(settings: object) -> dict:
    """Read the JSON form of the output selections and the seed of a job."""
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
            or set(time) - {"loads", "recovery", "fullest"} != {"delivery", "tables_at"}
            or not isinstance(time["tables_at"], (list, tuple))
        ):
            raise ValueError(
                "time_outputs needs delivery and an ordered tables_at array"
            )
        loads = False if time is None else time.get("loads", False)
        decoded["time_outputs"] = (
            None
            if time is None
            else TimeSelection(
                delivery=time["delivery"],
                recovery=time.get("recovery", False),
                fullest=time.get("fullest", False),
                tables_at=[_decode_offset(value) for value in time["tables_at"]],
                loads=tuple(loads) if isinstance(loads, list) else loads,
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
            **({"loads": json_value(time.loads)} if "loads" in time else {}),
        },
    }


def _fields(source: object, *names: str) -> dict:
    return {name: json_value(getattr(source, name)) for name in names}


def _items(source: Mapping, *names: str) -> dict:
    return {name: json_value(source[name]) for name in names if name in source}


def _place_view(place: Mapping) -> dict:
    return {
        **_items(place, "source", "line", "column"),
        "key_path": [
            _coordinate(key) if type(key) in (int, float) else json_value(key)
            for key in place["key_path"]
        ],
    }


def issues_view(issues: Iterable[Mapping]) -> list[dict]:
    """Serialize detached, located public diagnostics."""
    result = []
    for issue in issues:
        view = _items(
            issue,
            "rule",
            "message",
            "args",
            "causes",
            "elements",
            "missing_rule",
            "names",
            "requested",
            "applied",
            "row",
            "question",
        )
        if "places" in issue:
            view["places"] = [_place_view(place) for place in issue["places"]]
        result.append(view)
    return result


def run_view(run: Run, *, detail: bool = False) -> dict:
    """Read a run and the headers of its questions in order, with cases if asked."""
    return _run_view(run, detail=detail)


def _run_view(run: Run, *, detail: bool, paged: bool = False) -> dict:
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
                    *_STEP_FACTS,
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
        "warnings": list(run.warnings),
        "coordinates": {
            name: _coordinate(value) for name, value in run.coordinates.items()
        },
        "settings": _settings_view(run),
        "provenance": provenance
        if source is not None or build is not None or provenance["input_files"]
        else None,
        "questions": [
            _outcome_view(run[name], detail=detail, paged=paged) for name in run
        ],
    }


def summary_view(
    source: Run | Mapping,
    *,
    rows: Iterable[ModelJob] = (),
    report: StudyReport | None = None,
) -> dict:
    """Give the short answer of a run, or of a ``compare`` result.

    A run lists each question: the maximum scale, the healthy delivery, the
    worst case with its loss, BW@90 and BAC of a placement, or the loss and the
    worst run of a time question. With the maximum scale comes the bottleneck of
    the healthy network: the places whose links cannot carry what has to cross
    them at the next scale, or the closest such boundary found. A question with
    several failure studies lists them all. The worst case has the greatest total
    loss among the cases with positive weight. A study with draws also says how
    many of them lose traffic or break each limit, and how much they lose, for all
    demands and for each priority. These shares have an interval if ``report``
    states a ``significance``, and its ``bw_levels`` replace the 90 % of draws whose
    satisfied demand the line gives.

    A comparison needs the ``rows`` and ``report`` it was made with, such as
    those of its ``StudyPlan``. Medians use the points shared by all variants
    with a value for the metric. Each metric and claim counts its own usable
    and planned pairs. Only declared claims have intervals.

    Every ``text`` is written from the numbers beside it. ``summary_text``
    joins them.
    """
    from ._view_summary import comparison_summary, run_summary
    from .results import Run

    if isinstance(source, Run):
        return run_summary(source, report or {})
    if report is None:
        raise ValueError("The summary of a comparison needs its rows and report")
    return comparison_summary(source, rows=rows, report=report)


def summary_text(summary: Mapping) -> str:
    """Write a summary as the lines that the command line prints."""
    from ._view_summary import summary_lines

    return "\n".join(summary_lines(summary))


def comparison_report(result: Mapping, *, plan: StudyPlan) -> dict:
    """Project the comparison and its short answer in the same response."""
    return {
        **comparison_view(result, plan=plan),
        "summary": summary_view(result, rows=plan.rows, report=plan.report),
    }


def _select(items: Sequence[_T], offset: object, label: str) -> _T:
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


def _causes(causes: Iterable[Mapping], topology: Topology | None = None) -> list[dict]:
    """Serialize causes; with the case topology, add the object each one names."""
    result = []
    for cause in causes:
        item = {
            **_items(cause, "failure", "effect"),
            "element": _element(cause["element"]),
        }
        if topology is not None:
            ref, direction = cause_target(cause["element"], topology)
            item["ref"] = None if ref is None else ref_json(ref)
            item["direction"] = None if direction is None else list(direction)
        result.append(item)
    return result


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
        "reason": _time_reason(run.reason, run.rate_unit, run.time_unit),
    }


def _telling_run(runs: Iterable[TimeRun]) -> TimeRun | None:
    """Choose the first incomplete run, or else the one with the greatest loss."""
    # A control run has no weight and takes no part in the answer.
    runs = [run for run in runs if run.weight]
    stopped = [run for run in runs if not run.complete]
    return max(
        stopped[:1] or runs,
        key=lambda run: (run.lost.amount if run.lost else 0, run.stable_from is None),
        default=None,
    )


def _shown_run(studies: Iterable[tuple[int, TimeStudy]]) -> dict | None:
    """Locate the run to open first: the one that tells the answer, or any run."""
    places = [
        (run, {"study_index": study_index, "run_index": run_index})
        for study_index, study in studies
        for run_index, run in enumerate(study.runs)
    ]
    telling = _telling_run(run for run, _ in places)
    return next(
        (place for run, place in places if telling is None or run is telling), None
    )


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
            **(
                {"least_share": json_value(study.least_delay_share)}
                if isinstance(study.least_delay_share, tuple)
                else {}
            ),
            **_fields(
                study.worst_delay,
                "key",
                "demands",
                "limit",
                "within",
                "delivered",
                "offered",
                "share",
            ),
        }
    return result


_CAUSE_PREVIEW_BYTES = 4096
_PAGE_BYTES = 768 * 1024
_FRAME_BYTES = _FULL_TOPOLOGY_BUDGET + _PAGE_BYTES
_ENCODER = JSONEncoder(ensure_ascii=True, allow_nan=False, separators=(",", ":"))


def _encoded_size(value: Any, budget: int) -> int | None:
    size = 0
    for chunk in _ENCODER.iterencode(value):
        size += len(chunk)
        if size > budget:
            return None
    return size


def _cause_preview(
    causes: Sequence[Mapping], topology: Topology | None = None
) -> tuple[list[dict], int]:
    preview: list[dict] = []
    budget = _CAUSE_PREVIEW_BYTES - 2
    for cause in causes[:8]:
        (item,) = _causes((cause,), topology)
        size = _encoded_size(item, budget - bool(preview))
        if size is None:
            break
        budget -= size + bool(preview)
        preview.append(item)
    return preview, len(causes) - len(preview)


def _case_items(
    cases: Sequence[Case], offset: int, limit: int, *, preview: bool
) -> list[dict]:
    result = []
    budget = _PAGE_BYTES - 2
    for position, case in enumerate(cases[offset : offset + limit], offset):
        causes = case.causes
        items, omitted = _cause_preview(causes) if preview else (_causes(causes), 0)
        item = {"ref": _case_ref(case, position), "causes": items}
        if omitted:
            item["causes_omitted"] = omitted
        if preview:
            size = _encoded_size(item, budget - bool(result))
            if size is None:
                if result:
                    break
                raise ValueError("The case identity exceeds the response size limit")
            budget -= size + bool(result)
        result.append(item)
    return result


def outcome_view(outcome: Outcome, *, detail: bool = False) -> dict:
    """Read one question, optionally with its ordered static and timed selections."""
    return _outcome_view(outcome, detail=detail)


def _outcome_view(outcome: Outcome, *, detail: bool, paged: bool = False) -> dict:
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
    case_items = _case_items(
        cases, 0, 32 if paged and len(cases) > 64 else len(cases), preview=paged
    )
    if paged and len(case_items) < len(cases):
        header.update(
            case_count=len(cases), cases_paged=True, static_studies_omitted=True
        )
        studies = []
    else:
        positions = {id(case): offset for offset, case in enumerate(cases)}
        studies = [
            _static_study(study, positions, outcome.rate_unit)
            for study in outcome.static_studies
        ]
    return {
        **header,
        "issues": issues_view(outcome.issues),
        "missing_inputs": list(outcome.missing_inputs),
        "cases": case_items,
        "static_studies": studies,
        "shown_run": _shown_run(enumerate(time_studies)),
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
                "shown_run": _shown_run([(study_index, study)]),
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


class _CaseWindow:
    def __init__(self, focus: Ref | None) -> None:
        self.focus = focus
        self.omitted: dict[str, int] = {}

    def note(self, name: str, count: int) -> None:
        if count:
            self.omitted[name] = self.omitted.get(name, 0) + count


def _take(
    window: _CaseWindow | None,
    name: str,
    items: Iterable[_T],
) -> Iterable[_T]:
    if window is None:
        return items
    iterator = iter(items)
    visible = list(islice(iterator, _FACT_PREVIEW_LIMIT))
    window.note(name, sum(1 for _ in iterator))
    return visible


def _effect(elements: Mapping, window: _CaseWindow | None, field: str) -> list[dict]:
    nodes = ({"kind": "node", "address": address} for address in elements["nodes"])
    links = (
        _element(element) for kind in ("links", "edges") for element in elements[kind]
    )
    return list(_take(window, field, chain(nodes, links)))


def _witness(item: Mapping, rate_unit: str | None) -> dict:
    from netlab_model import QUESTION_LIMITS, read_fraction

    bound = item["bound"]
    value = item["value"]
    if bound not in QUESTION_LIMITS:
        raise ValueError(f"Unknown violation bound {bound!r}")
    # Delay violations compare shares of late traffic, not durations.
    unit = limit_unit(bound, rate_unit, None)
    return {
        **_items(item, "bound", "key", "demands"),
        **({"edge": _element(item["edge"])} if "edge" in item else {}),
        "value": (
            [_exact(read_fraction(end), unit) for end in value]
            if isinstance(value, (list, tuple))
            else _exact(read_fraction(value), unit)
        ),
        "limit": _exact(read_fraction(item["limit"]), unit),
    }


def case_view(
    outcome: Outcome,
    offset: int,
    *,
    include_topology: bool = False,
    focus: dict | None = None,
    scope: dict | None = None,
    resolve_delay: bool = False,
) -> dict:
    """Read the selected static case at its zero-based position in the outcome.

    Without topology, the case readings are complete. With topology, the
    answer is the bounded frame that ``RunExplorer.case`` returns: the full
    topology or a neighborhood of the focus, with navigation, wire states,
    groups and parallel wires. Loads are read for one forwarding ``scope``,
    selected without asking when the question has only one.
    """
    from ._case_facts import load_reading, scope_key
    from .topology import topology

    case = _select(outcome.cases, offset, "Case offset")
    selected = scope_key(scope)
    if not include_topology:
        if focus is not None or resolve_delay is not False:
            raise ValueError("focus and resolve_delay require include_topology")
        base = topology(case.model)
        view = _case_view(
            outcome, case, offset, None, causes=_causes(case.causes, base)
        )
        if view["loads"]["status"] == "observed":
            view["loads"] = load_reading(case, base, None, selected, None)
        return view
    graph = Graph(topology(case.model))
    return _case_frame(
        outcome,
        case,
        offset,
        graph,
        graph.base.with_case(case),
        focus,
        selected,
        resolve_delay,
    )


def _case_view(
    outcome: Outcome,
    case: Case,
    offset: int,
    window: _CaseWindow | None,
    *,
    causes: list[dict],
) -> dict:
    """Read a case; an observed load reading is completed by the caller."""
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
        "causes": causes,
        "down": _effect(case.down, window, "down"),
        "drop": _effect(case.drop, window, "drop"),
        "drained": {
            kind: _effect(elements, window, "drained")
            for kind, elements in case.drained.items()
        },
        "circuits": [
            json_value(item) for item in _take(window, "circuits", case.circuits)
        ],
        "violations": [
            _witness(item, case.rate_unit)
            for item in _take(
                window,
                "violations",
                (
                    item
                    for item in outcome.violations
                    if (item["study"], item["state"], item["case"]) == position
                ),
            )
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
        view.update(_placement(case, window))
    elif kind == "max_flow":
        view["pairs"] = _reading(
            "observed",
            [_endpoints(pair, "flow") for pair in _take(window, "pairs", case.pairs)],
        )
    else:
        from ._scale_stop import scale_stop_text

        view["scale"] = _reading(
            "observed",
            {
                "factor": json_value(case.scale),
                **_fields(case, "bound", "stop_reason", "best_probe"),
                **({"text": scale_stop_text(case)} if case.scale is None else {}),
            },
        )
    return view


def _targets(case: Case) -> dict:
    """Project the effective question's declared placement and replay targets."""
    from netlab_model import QUESTION_LIMITS, question_limits

    table = case.model.questions
    row = table.row(case.question)

    targets: dict[str, Any] = {
        field: None if table.value(field, row) is None else []
        for field in QUESTION_LIMITS
    }
    for limit in question_limits(case.model, case.question):
        unit = limit_unit(limit.bound, case.rate_unit, case.time_unit)
        amount = _exact(Fraction(limit.limit), unit)
        if limit.bound == "max_utilization":
            targets[limit.bound] = amount
        else:
            targets[limit.bound].append(
                dict(key=limit.key, demands=limit_label(limit), limit=amount)
            )
    targets["delay_percentile"] = (
        _exact(delay_percentile(case.model, case.question), "%")
        if targets["max_delay"]
        else None
    )
    return targets


def _endpoints(item: Any, *names: str) -> dict:
    return _fields(item, *names, "sources", "destinations")


def _replay_loss() -> dict:
    return _reading("inapplicable") | _reading_reason("replay-loss")


def _demand_rows(case: Case) -> Callable[[str], dict]:
    """Render a demand's rates; losses by kind apply to placement only."""
    offered, delivered, excused = case.offered, case.delivered, case.excused
    if case.kind == "placement":
        lost = {name: getattr(case, name) for name in ("lost_capacity", "lost_path")}

        def losses(demand: str) -> dict:
            return {
                name: _reading("observed", json_value(rates[demand]))
                for name, rates in lost.items()
            }
    else:
        inapplicable = _replay_loss()

        def losses(demand: str) -> dict:
            return {"lost_capacity": inapplicable, "lost_path": inapplicable}

    return lambda demand: {
        "demand": demand,
        "offered": json_value(offered[demand]),
        "delivered": json_value(delivered[demand]),
        "excused": json_value(excused[demand]),
        **losses(demand),
    }


def _placement(case: Case, window: _CaseWindow | None) -> dict:
    offered = case.offered
    order: Iterable[str] = offered
    if window and window.focus and len(offered) > _FACT_PREVIEW_LIMIT:
        kind, address = window.focus
        if kind == "demand" and isinstance(address, str) and address in offered:
            order = chain((address,), (key for key in offered if key != address))
    demands = tuple(_take(window, "demand_readings", order))
    shown = set(demands)
    leaves: dict[str, list[dict]] = {}
    for leaf in case.leaves:
        if window is not None and (
            leaf.demand not in shown
            or len(leaves.get(leaf.demand, [])) >= 8
            or len(leaf.sources) + len(leaf.destinations) > 64
        ):
            window.note("leaves", 1)
            continue
        leaves.setdefault(leaf.demand, []).append(
            _endpoints(leaf, "expansion", "delivered")
        )
    row = _demand_rows(case)
    result = {
        "demands": _reading(
            "observed",
            [{**row(demand), "leaves": leaves.get(demand, [])} for demand in demands],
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
            # The caller reads one scope's directions on the frame's wires.
            result["loads"] = _reading("observed")
        else:
            result["loads"] = _load_status("not_requested")
    if case.has_delay_reading:
        result["delay_within"] = _reading(
            "observed",
            [
                _fields(
                    delay,
                    "key",
                    "demands",
                    "limit",
                    "within",
                    "delivered",
                    "offered",
                    "share",
                    "refusal",
                )
                for delay in _take(window, "delay_within", case.delay_within)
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


def _time_reason(reason: Any, rate_unit: str | None, time_unit: str) -> Any:
    """Encode why a run waited or stopped, with the units of its amounts."""
    from netlab_model import read_fraction

    if not isinstance(reason, Mapping):
        return json_value(reason)
    if reason.get("kind") != "gate":
        times = {
            name: _exact(read_fraction(reason[name]), time_unit)
            for name in ("at", "instant")
            if name in reason
        }
        return {**json_value(reason), **times}
    checks: list[dict] = []
    for check in reason["checks"]:
        entry = _items(check, "question", "kind", "message", "places", "cases")
        entry["at"] = _exact(read_fraction(check["at"]), time_unit)
        if "q" in check:
            entry["q"] = _exact(read_fraction(check["q"]), rate_unit)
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


_TIMELINE_BYTES = 3 * 1024**2 + _PAGE_BYTES


def _delivery_gaps(run: TimeRun, rows: Sequence[TimeDelivery]) -> list[dict]:
    """Covered time without a delivery row, for each leaf the run registers.

    NetLab-Model refuses overlapping rows and rows outside coverage, but not a
    gap between rows or a leaf without rows, so a gap is reported instead of
    being drawn as zero.
    """
    intervals: dict[tuple[str, int], list[tuple[Quantity, Quantity]]] = {
        leaf: [] for leaf in run.leaves
    }
    for row in rows:
        intervals[row.demand, row.expansion].append(row.interval)
    gaps = []
    start, end = run.covered
    for (demand, expansion), periods in intervals.items():
        reached = start
        for begin, finish in [*sorted(periods, key=lambda p: p[0].amount), (end, end)]:
            if begin.amount > reached.amount:
                gaps.append(
                    {
                        "demand": demand,
                        "expansion": expansion,
                        "interval": json_value((reached, begin)),
                    }
                )
            reached = finish
    return gaps


def _load_period(period: LoadPeriod) -> dict:
    share = (
        _reading("observed", _exact(period.value.amount / period.capacity.amount))
        if period.capacity.amount
        else _reading("unavailable") | _reading_reason("zero_capacity")
    )
    return {
        **_fields(period, "interval", "value", "capacity"),
        "utilization": {**share, "basis": "in_force"},
    }


def _loss_view(run: TimeRun, every: bool = False) -> dict:
    """List the five greatest losses of a run by place, or every one.

    ``rest`` sums up the losses after the first five. ``complete`` says whether
    all of them add up to the run's loss, which needs every link's loads.
    """
    status, losses = run.loads.status, run.loads.loss
    if losses is None:
        return _reading("unknown" if status == "observed" else status)
    rows = sorted(losses, key=lambda row: row.volume, reverse=True)
    lost, volumes = run.lost, [row.volume for row in rows]

    def volume(parts: Sequence[Fraction]) -> str:
        unit = _unit_text((run.rate_unit, run.time_unit))
        return f"{_number(sum(parts, Fraction(0)))} {unit}"

    value = []
    for row in rows if every else rows[:5]:
        place = row.place
        if not isinstance(place, str):
            place = f"{place[0]} from {place[1]} to {place[2]}"
        text = {"text": f"{row.side} {place}", "volume": volume([row.volume])}
        value.append({**_fields(row, "side", "place", "cause", "priority"), **text})
    return {
        **_reading("observed", value),
        "volume": volume(volumes),
        "rest": {"count": len(volumes[5:]), "volume": volume(volumes[5:])},
        "complete": lost is not None and sum(volumes) == lost.amount,
    }


def _loss_periods(run: TimeRun, key: tuple[str, str, str]) -> list[dict] | None:
    """Add up one direction's losses in each period, at both of its ends."""
    losses = run.loads.loss
    if losses is None:
        return None
    parts = [
        (start.amount, end.amount, rate.amount, f"{row.side} {row.cause}")
        for row in losses
        if row.place == key
        for (start, end), rate in row.intervals
    ]
    periods = []
    for start, end in pairwise(sorted({edge for part in parts for edge in part[:2]})):
        if held := [part for part in parts if part[0] <= start < part[1]]:
            interval = [_exact(edge, run.time_unit) for edge in (start, end)]
            rate = _exact(sum((part[2] for part in held), Fraction(0)), run.rate_unit)
            causes = list(dict.fromkeys(part[3] for part in held))
            periods.append({"interval": interval, "value": rate, "causes": causes})
    return periods


def _load_status(status: str) -> dict:
    reading = _reading(status)
    return (
        reading
        if status == "observed"
        else reading | _reading_reason(status, scope="loads")
    )


def _loads_view(
    run: TimeRun, key: tuple[str, str, str] | None, list_directions: bool
) -> dict:
    """Describe a run's loads and, for one direction, read its whole series."""
    loads = run.loads
    view = {**_load_status(loads.status), "loss": _loss_view(run, list_directions)}
    if loads.limit is not None:
        view["limit"] = _fields(
            loads.limit, "reason", "name", "value", "unit", "context", "advice"
        )
    positions = loads._source.positions
    if loads.scope is not None:
        kind, address = loads.scope
        view["value"] = {
            "scope": {"kind": kind, "address": address},
            "load_basis": "traffic",
            **_fields(run, "rate_unit", "time_unit"),
            "direction_count": len(positions),
            "interval_count": sum(len(loads._series(i)) for i in positions.values()),
            "loop_interval_count": len(loads.loop_intervals),
        }
        if list_directions:
            view["directions"] = [list(item) for item in positions]
    if key is None:
        return view
    position = positions.get(key)
    if loads.status != "observed":
        series = _load_status(loads.status)
    elif position is None:
        series = _load_status("not_selected")
    else:
        series = {
            **_reading("observed", list(map(_load_period, loads._periods(position)))),
            "loop_intervals": json_value(loads.loop_intervals),
            "loss": _loss_periods(run, key),
        }
    return {**view, "series": {"direction": list(key), **series}}


def event_view(event: Mapping[str, Any], run: TimeRun) -> dict:
    """Copy the recorded facts of one event of a time run."""
    from ._view_summary import tunnel_texts

    return {
        **_items(
            event,
            "kind",
            "instant",
            "position",
            "element",
            "cause",
            "change",
            "phase",
            "breaches",
            "stage",
            "ill",
            "of",
            "affected",
            "targets",
            "set",
            "cycle",
            "read",
            "removed",
            "added",
        ),
        **tunnel_texts(event),
        **(
            {"reason": _time_reason(event["reason"], run.rate_unit, run.time_unit)}
            if "reason" in event
            else {}
        ),
    }


def timeline_view(
    outcome: Outcome,
    study_index: int,
    run_index: int,
    direction: Sequence[str] | None = None,
    list_directions: bool = False,
) -> dict:
    """Read a single time run's observed window and recorded evidence.

    Delivery gaps inside coverage are listed under ``delivery.gaps``. Stability
    is stated only by ``stable_from``; recovered delivery is not stability.
    ``loads`` says whether the run has link loads, counts them and lists the
    five greatest losses. Give a ``direction`` as ``(link, from, to)`` to read
    its whole series too. ``list_directions`` adds every direction that has a
    series, and lists every loss. ``tunnels`` is that of the run's summary.
    """
    from ._view_summary import convergence_view, tunnels_view
    from ._view_work import work_timeline

    if direction is not None and (
        not isinstance(direction, (list, tuple))
        or len(direction) != 3
        or any(not isinstance(name, str) for name in direction)
    ):
        raise ValueError("A load direction needs link, from and to addresses")
    if type(list_directions) is not bool:
        raise ValueError("list_directions must be a boolean")
    key = None if direction is None else cast(tuple[str, str, str], tuple(direction))
    study = _select(outcome.time_studies, study_index, "Time study index")
    run = _select(study.runs, run_index, "Time run index")
    delivery, captures = run.delivery, run.tables_at
    view = {
        **_time_summary(outcome, run, study_index, run_index),
        "seed": _integer(study.seed),
        "weight": _exact(Fraction(run.weight)),
        "causes": _causes(run.causes),
        **_fields(
            run,
            "weight_kind",
            "lost",
            "stable_from",
        ),
        **convergence_view(run),
        "tunnels": tunnels_view(run),
        **work_timeline(run),
        "delivery": _reading("not_requested")
        if delivery is None
        else {
            **_reading(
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
            "gaps": _delivery_gaps(run, delivery),
        },
        "tables_at": _reading("not_requested")
        if captures is None
        else _reading(
            "observed",
            [
                _fields(capture, "instant", "status", "table", "reason")
                for capture in captures
            ],
        ),
        "loads": _loads_view(run, key, list_directions),
        "events": [event_view(event, run) for event in run.events],
    }
    if _encoded_size(view, _TIMELINE_BYTES) is None:
        raise ValueError(
            f"Time run {run_index} of study {study_index} in question "
            f"{outcome.name!r} has more evidence than a time view returns "
            f"({_TIMELINE_BYTES} encoded bytes); the run record keeps all of it"
        )
    return view


def world_outline() -> dict:
    """Give the outlines of land and of states that a map draws under a network.

    ``land`` and ``states`` list lines of ``[longitude, latitude, level]``. The level
    of a point says how small a detail it draws: on a map that shows details of a
    given size in km, keep the points whose level is at least
    ``log2(size / smallest) / step``. A ring of ``rings`` lists lines of ``land`` that
    close an area, with ``~n`` for line ``n`` read backwards.
    """
    from ._map import _LEVEL_KM, LEVEL_STEP, STEPS_PER_DEGREE, _world

    world = _world()

    def parts(rows: list, lengths: str) -> list[list]:
        ends = world[lengths].cumsum().tolist()
        return [rows[start:end] for start, end in pairwise([0, *ends])]

    def lines(layer: str) -> list[list]:
        points = (world[f"{layer}_points"] / STEPS_PER_DEGREE).round(2).tolist()
        levels = world[f"{layer}_levels"].tolist()
        rows = [[*point, level] for point, level in zip(points, levels, strict=True)]
        return parts(rows, f"{layer}_lengths")

    return {
        "detail": {"smallest": _LEVEL_KM, "step": LEVEL_STEP, "unit": "km"},
        "land": lines("land"),
        "states": lines("state"),
        "rings": parts(world["rings"].tolist(), "ring_lengths"),
    }


def topology_view(
    source: Model | Topology | Case,
    *,
    within: tuple[float, float, float, float] | None = None,
    focus: dict | None = None,
) -> dict:
    """Describe physical objects, nodes, forwarding wires and demands.

    ``within`` is a west, south, east, north box in degrees. Wires and
    demands that touch its nodes are included, with their visible relations.
    ``focus`` selects a bounded neighborhood by an object reference.
    """
    from netlab_model import Model

    from ._view_topology import drawing
    from .results import Case
    from .topology import Topology, topology

    if within is not None and focus is not None:
        raise ValueError("Choose either within or focus")
    if isinstance(source, Model):
        selected = topology(source)
    elif isinstance(source, Case):
        selected = topology(source.model, case=source)
    elif isinstance(source, Topology):
        selected = source
    else:
        raise TypeError("topology_view needs a Model, Topology or Case")
    return drawing(selected, within, focus)


def preview_topology_view(model: Model, *, focus: dict | None = None) -> dict:
    """Project a prepared model with a topology drawing and preview navigation.

    A neighborhood shows a bounded selection around the focus. Its relations
    can be incomplete and its wire delays are deferred. Wire states and the
    down and partial counts of groups and parallels are null because no case
    applies. ``sites`` is the whole network by site with its map, like
    ``RunExplorer.sites`` without a case; it is null with a focus. Places
    describe authored declarations in the model's sources. A shared place can
    affect multiple objects. ``sites`` of a location are the sites of its
    object on the map.
    """
    from ._view_topology import describe_drawing
    from .topology import topology

    graph = Graph(topology(model))
    selected = graph.focus(focus)
    sites = graph.sites if focus is None else None
    site_view = sites and {**sites.plain_view(), "map": sites.map_view()}

    def project(frame: Frame) -> dict:
        view = _frame_view(graph, graph.base, frame, None, None)
        describe_drawing(view["topology"], graph.base, graph.attributes)
        return {
            **view,
            "sites": site_view,
            "locations": _preview_locations(model, view["topology"], graph.sites),
        }

    frame = _preview_frame(graph, selected)
    response = project(frame)
    if frame.visible is None and _encoded_size(response, _FRAME_BYTES) is None:
        response = project(graph.frame(selected, full=False, state=None))
    return _bounded(response)


def preview_sites(
    model: Model, *, demand: str | None = None, opened: Sequence[dict] | None = None
) -> dict:
    """Return the ``sites`` of a preview with a demand to follow and places to open.

    Both options are those of ``RunExplorer.sites``.
    """
    from .topology import topology

    sites = Graph(topology(model)).sites
    return _bounded({**sites.plain_view(demand, opened), "map": sites.map_view()})


def cable_routes_view(model: Model, *, source: str, destination: str) -> dict:
    """Show cable alternatives and the coordinate-based length of a new direct cable."""
    from ._cable_routes import route_reading

    routes, length = route_reading(model, source, destination)
    return {
        "straight_length": json_value(length),
        "routes": [
            {
                "cables": route.cables,
                "through": route.through,
                "length": json_value(route.length),
                "estimated": route.estimated,
                "unknown": route.unknown,
                "shared": route.shared,
            }
            for route in routes
        ],
    }


def written_fields(
    model: Model, kind: str, addresses: Iterable[str], fields: Sequence[str]
) -> dict[str, dict]:
    """The given fields of elements as the model document writes them, by address.

    ``kind`` is a section, such as ``demands``. The fields can stand in a record of
    a family or in a blueprint, so a value can have variables. A field that a
    parameter gives has its value, and one that nothing states is left out.
    """
    from netlab_model import model_document

    from ._written import statement

    table, document = model.tables()[kind], model_document(model)
    found = {}
    for address in addresses:
        row = table.row(address)
        values = {
            field: statement(model, document, table, row, field) for field in fields
        }
        found[address] = {
            field: value for field, value in values.items() if value is not None
        }
    return found


def short_elements(model: Model, *, include_place: bool = False) -> list[dict]:
    """List physical elements shorter than the distance between their ends.

    Both ends need coordinates of their own or of the place around them. The
    greatest difference comes first. ``text`` says it in words, in km.
    With ``include_place``, ``place`` points to the length or to the physical
    declaration when the length is derived, when that declaration has a place.
    """
    from ._view_map import Geography
    from .topology import topology

    conflicts = Geography(Graph(topology(model))).conflicts
    if not include_place:
        return conflicts

    from ._view_topology import _source_place

    physical = model.physical
    result = []
    for conflict in conflicts:
        row = physical.row(conflict["name"])
        place = None
        for field in ("length", "address"):
            found = physical.effective_at(field, row)
            if found is not None and found[1]:
                place = _source_place(model.place(found[1][0]))
                break
        result.append({**conflict, "place": place})
    return result


def questions_view(model: Model) -> list[dict]:
    """List a prepared model's questions in run order, each with its type."""
    from netlab_model import question_order

    table = model.questions
    types = table.column("type")
    return [
        {"name": name, "type": types.value_at(table.row(name))}
        for name in question_order(model)
    ]


def study_metric_kinds(question_types: Iterable[str]) -> list[str]:
    """List report metrics that use any of the given kinds of questions."""
    from .study import _REQUIRED, _metric_question

    kinds = set(question_types)
    return [metric for metric in _REQUIRED if _metric_question(metric) in kinds]


def _preview_frame(graph: Graph, focus: Ref | None) -> Frame:
    return graph.frame(focus, full=graph.small, state=None)


def _bounded(response: dict) -> dict:
    if _encoded_size(response, _FRAME_BYTES) is None:
        raise ValueError(
            "The topology view exceeds its 3 MiB plus 768 KiB response size limit"
        )
    return response


def _frame_view(
    graph: Graph,
    topology: Topology,
    frame: Frame,
    resolved: WireKey | None,
    loads: Mapping | None,
) -> dict:
    """Render a frame's topology, groups, parallels and navigation with counts.

    ``loads`` holds the selected scope's direction loads, or None without one.
    """
    state = graph.state(topology)
    view = _topology_view(
        topology, graph=graph, frame=frame, state=state, resolved=resolved
    )
    groups, parallels, links = graph.groups.frame(graph.base, frame, state, loads)
    for node in view["nodes"]:
        node["between"] = links.get(node["address"], [])
    focus = frame.focus
    navigation = {
        "mode": frame.mode,
        "focus": None if focus is None else ref_json(focus),
        "focus_details": graph.focus_details(focus),
        "counts": dict(graph.counts),
        "omitted": {
            name: total - len(view[name]) for name, total in graph.counts.items()
        },
        "effects": None if state is None else state.counts(frame),
        "attributes": graph.attributes.coverage(),
        "delay_deferred": frame.visible is not None
        and focus is not None
        and focus[0] == "wire"
        and resolved is None,
    }
    return {
        "topology": view,
        "groups": json_value(groups),
        "parallels": json_value(parallels),
        "navigation": navigation,
    }


def _preview_locations(model: Model, view: dict, sites: SiteMap) -> list[dict]:
    def stands(ref: Ref) -> list[dict]:
        return [ref_json(site) for site in sites.sites_of(ref)]

    def authored(table: Table, row: int, field: str) -> list[Place]:
        reading = table.effective_at(field, row)
        return [] if reading is None else [model.place(mark) for mark in reading[1]]

    def located(place: Place) -> bool:
        return place.line > 0 and place.column > 0 and bool(place.key_path)

    def location(places: list[Place], exact: bool) -> dict:
        written = [_place_view(asdict(place)) for place in places if located(place)]
        return {
            "status": ("exact" if exact else "shared") if written else "unknown",
            "places": written,
        }

    def declaration(
        table: Table, row: int, section: str, name: str
    ) -> tuple[list[Place], bool]:
        places = authored(table, row, "address")
        if len(places) != 1 or not located(places[0]):
            return places, False
        path = places[0].key_path
        sections = path[1::2]
        members = path[2::2]
        # A generated member can point to its family's declaration.
        direct = (
            path[0] == "network"
            and len(sections) == len(members) > 0
            and sections[-1] == section
            and all(part in ("nodes", "links") for part in sections)
            and members == tuple(name.split("/"))
        )
        return places, direct

    locations = []
    nodes = model.nodes
    for node in view["nodes"]:
        name = node["address"]
        places, direct = declaration(nodes, nodes.row(name), "nodes", name)
        locations.append(
            {
                "ref": ref_json(("node", name)),
                "sites": stands(("node", name)),
                "declaration": location(places, direct),
                "fields": {},
            }
        )

    links = model.links
    addresses = links.addresses
    identities = [cast(WireKey, tuple(wire["identity"])) for wire in view["wires"]]
    for identity, position in zip(identities, links.link_rows(identities), strict=True):
        row = int(position)
        name = identity[0]
        places, direct = declaration(links, row, "links", name)
        # The model's link rows are ordered by member and then by endpoints.
        shared = (row > 0 and addresses[row - 1] == name) or (
            row + 1 < len(links) and addresses[row + 1] == name
        )
        direct = direct and not shared
        fields = {}
        for field in ("via", "metric", "capacity"):
            candidates = authored(links, row, field)
            exact = (
                direct
                and len(candidates) == 1
                and candidates[0].source == places[0].source
                and candidates[0].key_path == (*places[0].key_path, field)
            )
            fields[field] = location(candidates, exact)
        locations.append(
            {
                "ref": ref_json(("wire", identity)),
                "sites": stands(("wire", identity)),
                "declaration": location(places, direct),
                "fields": fields,
            }
        )
    return locations


def _wire_view(
    wire: Any,
    delays: bool | None,
    focused_carrier: str | None = None,
    *,
    labels: LinkLabels,
    framed: bool = False,
    state: CaseState | None = None,
    quantities: dict | None = None,
) -> dict:
    """Serialize a wire, with its case state in a frame; null without a case."""
    key = cast(WireKey, wire.identity)
    sides = None if state is None else state.directions.get(key, ((), ()))

    def read(value):
        if value is None:
            return None
        if quantities is None:
            return json_value(value)
        exact = (
            (value.amount.numerator, value.amount.denominator, value.unit)
            if isinstance(value, Quantity)
            else (value.numerator, value.denominator)
        )
        if exact not in quantities:
            quantities[exact] = json_value(value)
        return quantities[exact].copy()

    directions = []
    for position, direction in enumerate(wire.directions):
        delay = None if delays is False else direction.delay
        item = {
            "identity": list(direction.identity),
            "metric": read(direction.metric),
            "capacity": read(direction.capacity),
            "delay": read(delay),
        }
        if delays is not None:
            item["delay_status"] = (
                "deferred"
                if not delays
                else "unavailable"
                if delay is None
                else "observed"
            )
        if framed:
            item["effects"] = None if sides is None else list(sides[position])
        directions.append(item)
    carriers = wire.carriers
    if delays is not None:
        carriers = carriers[:16]
        if focused_carrier and not any(
            carrier.address == focused_carrier for carrier in carriers
        ):
            selected = next(
                (
                    carrier
                    for carrier in wire.carriers
                    if carrier.address == focused_carrier
                ),
                None,
            )
            if selected is not None:
                carriers = (*carriers[:15], selected)
    view = {
        "identity": list(key),
        "carriers": [_fields(carrier, "address", "circuits") for carrier in carriers],
        "directions": directions,
    }
    if (label := labels.label(key[0], key[1:])) != key[0]:
        view["label"] = label
    if framed:
        view["state"] = None if state is None else state.state(key)
        view["circuit_loss"] = (
            None
            if state is None
            else [
                {"carrier": carrier, "circuits": circuits}
                for carrier, circuits in state.losses.get(key, ())
            ]
        )
    return view


def _topology_view(
    topology: Topology,
    *,
    graph: Graph | None = None,
    frame: Frame | None = None,
    state: CaseState | None = None,
    resolved: WireKey | None = None,
    all_delays: bool = False,
    without_delays: bool = False,
) -> dict:
    """Serialize the documented full form, or a frame with its added fields."""
    visible = focus = None
    if frame is not None:
        visible, focus = frame.visible, frame.focus
    # A neighborhood keeps a focused carrier among a wire's first carriers.
    focused_carrier = (
        cast(str, focus[1])
        if visible is not None and focus is not None and focus[0] == "physical"
        else None
    )

    def keys(kind: str, table: Mapping) -> Iterable:
        return table if visible is None else visible[kind]

    # Only a frame carries the attribute convention and group keys.
    attributes = groups = None
    if frame is not None:
        attributes, groups = cast(Graph, graph).attributes, cast(Graph, graph).groups

    def relation(values: Iterable, kind: str) -> list:
        shown = (
            values
            if visible is None
            else (value for value in values if value in visible[kind])
        )
        return [list(value) for value in shown] if kind == "wire" else list(shown)

    physical = []
    for address in keys("physical", topology.physical):
        item = topology.physical[address]
        paths = (
            graph.wires_over(address)
            if graph is not None
            else topology.wires_over(address)
        )
        segments = relation(item.segments, "physical")
        lists = {
            "children": (item.children, relation(item.children, "physical")),
            "segments": (item.segments, segments or list(item.segments[:1])),
            "segment_of": (item.segment_of, relation(item.segment_of, "physical")),
            "nodes": (item.nodes, relation(item.nodes, "node")),
            "wires": (paths, relation(paths, "wire")),
        }
        entry = {
            **_fields(item, "address", "ends", "holder", "length"),
            **{name: shown for name, (_, shown) in lists.items()},
        }
        if attributes is not None:
            entry["geo_location"] = geo_location(attributes.places, address)
            omitted = {
                name: len(values) - len(shown)
                for name, (values, shown) in lists.items()
                if len(values) > len(shown)
            }
            if omitted:
                entry["omitted"] = omitted
        physical.append(entry)
    nodes = []
    for address in keys("node", topology.nodes):
        node = topology.nodes[address]
        entry = {
            **_fields(node, "address", "site", "holder", "is_leaf"),
            "wires": relation(node.wires, "wire"),
            "demands": relation(node.demands, "demand"),
        }
        if attributes is not None:
            entry.update(
                group=group_json(cast("Groups", groups).key.get(address)),
                role=attributes.role.get(address),
                tier=json_value(attributes.tier.get(address)),
                geo_location=geo_location(attributes.nodes, address, node=True),
            )
        nodes.append(entry)
    wires = []
    quantities: dict = {}
    for key in keys("wire", topology.wires):
        delays = None if visible is None else all_delays or key == resolved
        if without_delays:
            delays = False
        wire = topology.wire_summary(key) if delays is False else topology.wires[key]
        wires.append(
            _wire_view(
                wire,
                delays,
                focused_carrier,
                labels=topology._link_labels,
                framed=frame is not None,
                state=state,
                quantities=quantities,
            )
        )
    demands = []
    for address in keys("demand", topology.demands):
        demand = topology.demands[address]
        demands.append(
            {
                **_fields(demand, "address", "holder"),
                "sources": relation(demand.sources, "node"),
                "destinations": relation(demand.destinations, "node"),
            }
        )

    effects = topology.effects
    effects_view = None
    if effects is not None:
        local_directions = (
            {
                tuple(direction["identity"])
                for wire in wires
                for direction in wire["directions"]
            }
            if visible is not None
            else None
        )
        effects_view = {}
        for kind in ("down", "drop", "hard_drain", "soft_drain"):
            target = getattr(effects, kind)
            effects_view[kind] = {
                "nodes": relation(target.nodes, "node"),
                "wires": relation(target.wires, "wire"),
                "directions": [
                    list(direction)
                    for direction in target.directions
                    if local_directions is None or direction in local_directions
                ],
            }
        effects_view["circuit_losses"] = [
            _fields(loss, "wire", "carrier", "down")
            for loss in effects.circuit_losses
            if visible is None or loss.wire in visible["wire"]
        ]
        if state is not None:
            effects_view["physical_down"] = [
                item["address"]
                for item in physical
                if item["address"] in state.physical_down
            ]
    return {
        "physical": physical,
        "nodes": nodes,
        "wires": wires,
        "demands": demands,
        "effects": effects_view,
    }


def _check_page(offset: int, limit: int) -> None:
    if type(offset) is not int or offset < 0:
        raise ValueError("A page offset must be a nonnegative integer")
    if type(limit) is not int or not 1 <= limit <= 64:
        raise ValueError("A page limit must be an integer from 1 to 64")


def _object_name(ref: Ref) -> str:
    return ref[1] if isinstance(ref[1], str) else ref[1][0]


def _object_label(ref: Ref, topology: Topology) -> str:
    kind, address = ref
    if isinstance(address, str):
        return f"{kind.title()}: {address}"
    link, left, right = address
    return topology._link_labels.label(link, (left, right), form="object")


def _case_choice(
    outcome: Outcome,
    case: Case,
    offset: int,
    graph: Graph,
    overlay: Topology,
    selected: Ref | None,
) -> tuple[Frame, _CaseWindow, dict]:
    """Choose a case's frame: the full topology if it and the readings fit.

    Load directions do not take part in the choice, so the scope never
    changes the frame. The readings come back without their load rows.
    """
    if _encoded_size(_case_ref(case, offset), _PAGE_BYTES) is None:
        raise ValueError("The case identity exceeds the response size limit")
    causes, omitted_causes = _cause_preview(case.causes, graph.base)
    read = None
    if graph.small:
        window = _CaseWindow(selected)
        detail = _case_view(outcome, case, offset, window, causes=causes)
        if _encoded_size({**detail, "loads": None}, _PAGE_BYTES) is not None:
            read = window, detail
    frame = graph.frame(selected, full=read is not None, state=graph.state(overlay))
    if read is None:
        window = _CaseWindow(frame.focus)
        read = window, _case_view(outcome, case, offset, window, causes=causes)
    window, detail = read
    window.note("causes", omitted_causes)
    return frame, window, detail


def _case_read(
    outcome: Outcome,
    case: Case,
    offset: int,
    graph: Graph,
    overlay: Topology,
    selected: Ref | None,
    scope: tuple[str, str] | None,
) -> tuple[Frame, _CaseWindow, dict, Mapping | None]:
    """Read a case in its frame; load rows fill the remaining case budget.

    Also return the direction loads of the scope that the reading selected.
    """
    from ._case_facts import load_reading

    frame, window, detail = _case_choice(
        outcome, case, offset, graph, overlay, selected
    )
    selected_loads = None
    if detail["loads"]["status"] == "observed":
        used = _encoded_size({**detail, "loads": None}, _PAGE_BYTES)
        budget = 0 if used is None else _PAGE_BYTES - used + len("null")
        focus = None if selected is None else ref_json(selected)
        reading = load_reading(case, graph.base, frame, scope, budget, focus)
        detail["loads"] = reading
        if reading["scope"] is not None:
            selected_loads = case.loads[
                reading["scope"]["kind"], reading["scope"]["address"]
            ]
    # Only the readings that cannot continue on evidence pages remain here.
    if _encoded_size(detail, _PAGE_BYTES) is None:
        raise ValueError("The case readings exceed the 768 KiB response size limit")
    return frame, window, detail, selected_loads


def _case_frame(
    outcome: Outcome,
    case: Case,
    offset: int,
    graph: Graph,
    overlay: Topology,
    focus: object,
    scope: tuple[str, str] | None,
    resolve_delay: object,
) -> dict:
    """Read a case with its frame, navigation and wire states."""
    if type(resolve_delay) is not bool:
        raise ValueError("resolve_delay must be a boolean")
    selected = graph.focus(focus)
    if resolve_delay and (selected is None or selected[0] != "wire"):
        raise ValueError("Choose a wire to resolve its delay")
    frame, window, detail, loads = _case_read(
        outcome, case, offset, graph, overlay, selected, scope
    )
    resolved = cast(WireKey, frame.focus[1]) if resolve_delay and frame.focus else None
    view = _frame_view(graph, overlay, frame, resolved, loads)
    view["navigation"]["omitted"].update(window.omitted)
    return _bounded({**detail, **view})


def objects(
    source: Model | Outcome,
    case_index: int | None = None,
    *,
    kind: str = "all",
    query: str = "",
    focus: dict | None = None,
    ends: Sequence | None = None,
    group: dict | None = None,
    sites: Sequence | None = None,
    route: int | None = None,
    through: dict | None = None,
    affected: bool = False,
    down: bool = False,
    frame_focus: dict | None = None,
    offset: int = 0,
    limit: int = 32,
) -> dict:
    """Page checked objects of a prepared model or of one static case.

    ``source`` is a model, with no case index, or an outcome and the
    zero-based case offset. Filters combine. ``focus`` keeps objects related
    to one object; ``group`` keeps the model's members of a group key;
    ``ends`` keeps wires between two ends, each a node or a group key, in
    either order, or physical objects between two physical places.
    ``sites`` keeps the nodes of one site and the links inside it, or the links
    between two sites, and ``route`` the links that follow a route, by its
    position in the map of ``RunExplorer.sites``. ``through`` keeps the links
    that pass a node or a physical object. A link passes a place if one of its
    nodes stands there or an element of its route ends there. The reply then
    has ``through``: a ``text`` that counts them, and their ``capacity``, each
    way, in ``unit``. Of a link in circuits only those that pass count.
    ``affected`` keeps objects with any case effect and ``down`` wires whose
    state is down; both need a case. ``query`` matches names and endpoints.
    Rows keep model order and name the object, its ends, its wire state, the
    ``effects`` on the direction from each of its ends and whether the frame
    with ``frame_focus`` shows it. Reading rows never changes a frame.
    """
    from netlab_model import Model

    from .results import Outcome
    from .topology import topology

    options = {
        "kind": kind,
        "query": query,
        "focus": focus,
        "ends": ends,
        "group": group,
        "sites": sites,
        "route": route,
        "through": through,
        "affected": affected,
        "down": down,
        "frame_focus": frame_focus,
        "offset": offset,
        "limit": limit,
    }
    if isinstance(source, Model):
        if case_index is not None:
            raise ValueError("A model has no cases; case_index must be None")
        graph = Graph(topology(source))
        return _objects(graph, None, lambda ref: _preview_frame(graph, ref), **options)
    if not isinstance(source, Outcome):
        raise TypeError("objects: source must be a netlab_model.Model or an Outcome")
    # _select refuses a missing or non-integer case index.
    index = cast(int, case_index)
    case = _select(source.cases, index, "Case offset")
    graph = Graph(topology(case.model))
    return _case_objects(
        source, case, index, graph, graph.base.with_case(case), **options
    )


def _case_objects(
    outcome: Outcome,
    case: Case,
    case_index: int,
    graph: Graph,
    overlay: Topology,
    /,
    **options: Any,
) -> dict:
    """Page a case's objects against the frame that ``case`` would choose."""

    def frame_of(ref: Ref | None) -> Frame:
        return _case_choice(outcome, case, case_index, graph, overlay, ref)[0]

    return _objects(graph, graph.state(overlay), frame_of, **options)


def _ends(graph: Graph, value: object) -> tuple[str, Callable[[Ref], bool]]:
    """Match wires between two logical ends or physical objects between places."""
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError("ends needs two ends")
    layers, matchers = [], []
    for end in value:
        if isinstance(end, Mapping) and set(end) == {"kind", "id"}:
            kind, address = cast(Ref, graph.focus(end))
            if kind not in ("node", "physical"):
                raise ValueError("An end is a node, a physical place or a group key")
            layers.append(kind)
            matchers.append(lambda name, address=address: name == address)
        else:
            key = graph.groups.parse(end)
            layers.append("node")
            matchers.append(
                lambda name, key=key: graph.groups.key.get(cast(str, name)) == key
            )
    if layers[0] != layers[1]:
        raise ValueError("Both ends are logical, or both are physical places")
    first, second = matchers

    def between(a: str, b: str) -> bool:
        return (first(a) and second(b)) or (first(b) and second(a))

    if layers[0] == "node":
        return (
            "wire",
            lambda ref: ref[0] == "wire" and between(*cast(WireKey, ref[1])[1:]),
        )

    def carrier(ref: Ref) -> bool:
        if ref[0] != "physical":
            return False
        pair = graph.base.physical[cast(str, ref[1])].ends
        return pair is not None and between(*pair)

    return "physical", carrier


def _located(
    graph: Graph,
    sites: object,
    route: object,
    passing: Mapping[WireKey, Fraction] | None,
) -> set[Ref] | None:
    """The objects that a place, a route or the links through an object allow."""
    allowed: set[Ref] | None = None
    if route is not None:
        allowed = {("wire", key) for key in graph.sites.wires_of(route)}
    if passing is not None:
        links: set[Ref] = {("wire", key) for key in passing}
        allowed = links if allowed is None else allowed & links
    if sites is not None:
        if not isinstance(sites, (list, tuple)) or len(sites) not in (1, 2):
            raise ValueError("sites needs one site or two")
        chosen = [cast(Ref, graph.focus(site)) for site in sites]
        if None in chosen or len(set(chosen)) < len(chosen):
            raise ValueError("sites needs one site or two different ones")
        found = set(graph.sites.objects_of(cast(Any, chosen)))
        allowed = found if allowed is None else allowed & found
    return allowed


def _objects(
    graph: Graph,
    state: CaseState | None,
    frame_of: Callable[[Ref | None], Frame],
    *,
    kind: str,
    query: str,
    focus: object,
    ends: object,
    group: object,
    sites: object,
    route: object,
    through: object,
    affected: object,
    down: object,
    frame_focus: object,
    offset: int,
    limit: int,
    failed: bool = False,
) -> dict:
    """Find checked objects without materializing all search matches."""
    _check_page(offset, limit)
    if type(kind) is not str or kind not in ("all", *graph.tables):
        raise ValueError("Unknown object kind")
    if not isinstance(query, str) or len(query) > 1024:
        raise ValueError("An object query must be text of at most 1024 characters")
    for name, flag in (("affected", affected), ("down", down), ("failed", failed)):
        if type(flag) is not bool:
            raise ValueError(f"{name} must be a boolean")
    if state is None and (affected or down or failed):
        raise ValueError("affected and down need a case")
    origin = graph.focus(focus)
    member = None if group is None else graph.groups.parse(group)
    table, between = (kind, None) if ends is None else _ends(graph, ends)
    if member is not None:
        table = "node"
    # Without a focus, read only the table that the filters allow.
    table = table if kind == "all" else kind
    frame = frame_of(graph.focus(frame_focus))
    impacted = cast(CaseState, state).affected if affected else None
    outages = cast(CaseState, state) if down or failed else None
    include_partial = failed and not down
    passed = graph.focus(through)
    passing = None if passed is None else graph.through(passed)
    summary = (
        {} if passing is None else {"through": graph.sites.passing(passing, state)}
    )
    allowed = _located(graph, sites, route, passing)
    term = query.strip().casefold()

    def matches(ref: Ref) -> bool:
        return (
            (kind == "all" or ref[0] == kind)
            and (allowed is None or ref in allowed)
            and (impacted is None or ref in impacted)
            and (
                outages is None
                or (
                    ref[0] == "wire"
                    and (
                        ref[1] in outages.down
                        or (include_partial and ref[1] in outages.partial)
                    )
                )
            )
            and (
                member is None
                or (
                    ref[0] == "node"
                    and graph.groups.key.get(cast(str, ref[1])) == member
                )
            )
            and (between is None or between(ref))
            and (
                not term
                or term in _object_name(ref).casefold()
                or any(term in end.casefold() for end in graph.endpoints(ref))
            )
        )

    # The whole page fits in _PAGE_BYTES. The total is known only at the end,
    # so a row that fits only with its actual digits waits until then.
    room = _PAGE_BYTES - len(
        _ENCODER.encode({"offset": offset, "total": 0, "items": [], **summary})
    )
    widest = len(str(sum(graph.counts.values()))) - 1
    items: list[dict] = []
    used, total = 0, 0
    pending: tuple[dict, int | None] | None = None
    refs = (
        graph.in_model_order(graph.related(origin))
        if origin is not None
        else graph.refs(table)
        if allowed is None
        else graph.in_model_order(allowed)
    )
    for ref in filter(matches, refs):
        if offset <= total and len(items) < limit and pending is None:
            item = _object_row(graph, state, frame, ref)
            size = _encoded_size(item, room)
            need = None if size is None else used + bool(items) + size
            if need is not None and need + widest <= room:
                items.append(item)
                used = need
            else:
                pending = item, need
        total += 1
    if offset > total:
        raise ValueError("Object offset is beyond the result count")
    if pending is not None:
        item, need = pending
        if need is not None and need + len(str(total)) - 1 <= room:
            items.append(item)
    if offset < total and not items:
        raise ValueError("The object identity exceeds the response size limit")
    return {"offset": offset, "total": total, "items": items, **summary}


def _object_row(graph: Graph, state: CaseState | None, frame: Frame, ref: Ref) -> dict:
    kind, address = ref
    ends = effects = None
    if kind == "wire":
        ends = list(cast(WireKey, address)[1:])
        if state is not None:
            sides = state.directions.get(cast(WireKey, address), ((), ()))
            effects = [list(side) for side in sides]
    elif kind == "physical":
        pair = graph.base.physical[cast(str, address)].ends
        ends = None if pair is None else list(pair)
    return {
        "ref": ref_json(ref),
        "label": _object_label(ref, graph.base),
        "ends": ends,
        "state": state.state(cast(WireKey, address))
        if state is not None and kind == "wire"
        else None,
        "effects": effects,
        "text": [] if state is None else state.words(ref),
        "in_frame": frame.shows(kind, address),
    }


def compared_failures(before: Run, after: Run) -> dict:
    """Set the failures of one run beside the same failures of another.

    It joins what `netlab.diff` finds in the two runs with the lists that
    `RunExplorer.failures` has for ``before``. ``changes`` and ``warnings`` are those of
    the two runs. Each entry of ``lists`` has the ``question`` and the ``study`` of its
    list, and ``after_study``, the name of the study in ``after``. ``reason`` says why
    the two answers have no comparison, and is ``None`` if they have one. If an answer is
    not there, ``unanswered`` has the ``run`` without it, ``before`` or ``after``, what
    that run ``lacks`` and the ``reason`` if one is recorded. It lacks all ``answers``, the
    ``question``, its ``answer``, or the ``study``, if it answers the question only for
    other failures or states.

    ``metrics`` has the figures of the list by the names in its ``summary``, and
    ``healthy``, the loss without failures. Each has ``before``, ``after`` and their
    ``delta``, or in its place the ``reason`` why there is none. ``rows`` have the same
    for each failure, by its ``case``. A failure is the same if the same elements went
    down for the same causes, or if it is the same draw of the demand. A row without a
    reading has no such failure in ``after``, or it is a run with several events.
    ``added`` counts the failures that only ``after`` has.

    ``theirs`` has the largest readings of ``after`` itself. A row has its loss there as
    ``their_after`` and the share of its fullest link as ``their_fullest``, also if other
    failures lost traffic. All have their gaps as in `RunExplorer.failures`. If a time window
    is incomplete, ``stopped`` counts the runs of each side that ended early.
    ``show_losses`` says whether either side lost traffic. In that case ``loss_order``
    maps case positions to ranks by the greater loss after convergence in either run.
    Cases with equal readings keep the order of the first record.
    """
    from ._failure_compare import compared_failures

    return compared_failures(before, after)


class RunExplorer:
    """Read one checked record in parts of limited size: cases, objects, sites and runs."""

    def __init__(self, run: Run) -> None:
        from .results import Run

        if not isinstance(run, Run) or run.content_sha256 is None:
            raise ValueError("RunExplorer requires a checked published Run")
        self._run = run
        self._graph: Graph | None = None
        self._overlay: Topology | None = None
        self._case_rows: dict[str, CaseRows] = {}
        self._largest_loss: Fraction | None = None
        self._failure_group: tuple[tuple[str, str | None, str], dict] | None = None
        self._moments: tuple[tuple, Moments] | None = None
        self._failures: Failures | None = None

    def case_screen(self, prepared: Mapping[str, Any]) -> dict:
        """Read Case using options returned by prepare_case_screen."""
        from ._screen_case import record_case_view

        return record_case_view(self._run, self, **prepared)

    def network(self) -> dict:
        """Return ``topology_view`` of the network that the record is about."""
        return topology_view(self._failure_reader().topology)

    def recorded_input_text(
        self, sha256: str, *, limit: int, metadata: bool = False
    ) -> dict:
        """Return source text only when the embedded model preserves that revision."""
        assert self._run._record is not None
        document = self._run._record.get("provenance", {}).get("model", {})
        text = document.get("document")
        if document.get("sha256") != sha256 or text is None:
            return {"text": None, "lines": None, "too_large": False}
        too_large = len(text) > limit or len(text.encode("utf-8")) > limit
        return {
            "text": None if metadata or too_large else text,
            "lines": None if too_large else len(text.splitlines()),
            "too_large": too_large,
        }

    def recorded_study(self) -> dict | None:
        """Return the definition and settings retained for this recorded study."""
        assert self._run._record is not None
        study = self._run._record.get("study")
        return (
            None
            if study is None
            else {
                key: _deepcopy(study[key])
                for key in ("sha256", "settings", "definition")
                if key in study
            }
        )

    def archived_model(self) -> dict:
        """Return the retained authored text for a checked run."""
        return {"text": self._run.model_text, "row": self._run.row}

    def record_status(self) -> dict:
        """Return the record notice without opening its topology."""
        from ._screen_data import record_notice

        return {"notice": record_notice(self._run)}

    def record_map(self) -> dict:
        """Read the whole network for drawing a read-only map.

        ``names`` holds the addresses referenced by the rows. Nodes give the
        name, place, own point, AS number and leaf flag. Wires give the link name,
        its two endpoints, capacity and delay. Places give their name, own point,
        map point and the text in ``attrs.name``. Cables give their name, endpoints
        and ordered segments. ``node_names`` and ``place_names`` give an address, its
        city, which is the nearest place with an ``attrs.name`` that holds it, and the
        text that a screen calls it by, or ``None`` where only the address is clear.
        ``data_sources`` lists the sources that the map states.
        """
        from ._view_topology import record_drawing

        failures = self._failure_reader()
        assert self._graph is not None
        return record_drawing(
            failures.topology, self._graph.attributes, failures.called
        )

    def record_links(self, *, query: str = "", offset: int = 0) -> dict:
        """Page through the network's link identities, capacities and display names."""
        from ._view_topology import record_links

        failures = self._failure_reader()
        return record_links(failures.topology, failures.called, query, offset)

    def _failure_reader(self) -> Failures:
        from ._failure_case import Failures
        from .topology import topology

        if self._failures is None:
            if self._graph is None:
                model = self._run.model
                if model is None:
                    raise ValueError("The record has no network")
                self._graph = Graph(topology(model))
            self._failures = Failures(self._run, self._graph.base)
        return self._failures

    def failures(
        self,
        *,
        question: str | None = None,
        study: int = 0,
        query: str = "",
        limit: int = 50,
        open_run: bool = False,
        loss_orders: Mapping[tuple[str, int], Mapping[int, int]] | None = None,
    ) -> dict:
        """Return every question with its answer, and one list of failures.

        With ``open_run``, a list that is one run over time is not read. The reply has
        the ``question``, ``study`` and ``run`` to open in ``only_run`` and none of the
        fields below but ``source``. It is the full reply if the record has a notice, a
        warning, an issue, an unanswered question or a broken limit, which are to be
        seen first.

        ``text`` of a question has its answer in the words of `summary_view`. Each
        study of a ``placement`` has its own in ``studies``, with a ``label`` if there
        are several, in the order of ``study`` in ``lists``. ``broken`` has the lines
        about limits that the answer breaks.

        ``lists`` names the lists: one for each study of a ``placement`` or
        ``loss_over_time`` question. A run over time joins the case of a placement
        that takes the same elements down for the same traffic. If all runs of a
        question join a list, ``time_questions`` of the list names the question.
        ``runs`` counts the runs that the failures of the list need, ``total``, and
        those that the record has, ``timed``. A case that several sets of causes lead
        to needs one for each. ``ask`` is there if one question over time can follow
        all failures of the question, and ``ask_runs`` counts them. ``apart`` says
        what the question of a list asks differently from others about the same kind
        of failure, or gives its name if that is all.

        Questions and lists keep the order of the model file, and a list that joins
        several questions stands at the first of them. ``tabs`` has that order for
        the lists together with the answered questions that have none, whose
        ``study`` is ``None``.

        ``list`` is that of ``question`` and ``study``, or the first that lost
        traffic. If none did, it is the first with failures.
        Its ``rows`` start with the greatest loss after convergence, ``after``. Those
        of unknown loss stand before those that lose nothing.
        ``during`` is the greatest loss at any moment before. ``query`` keeps the
        rows with all its words in the names of the failed elements, ``found`` counts
        them, and ``rest`` is the greatest loss of those past ``limit``. Without any
        loss, the rows start with the fullest link instead, and ``fullest`` in
        ``summary`` is that of the first. ``over_limit`` tells whether it breaks the
        ``utilization_limit`` of the question, and ``utilization`` in ``summary`` is the
        greatest share with what is unknown of it. ``loss_orders`` can give the case
        ranks from a comparison, by question and study, before the row limit applies.
        With ``several_events``
        the rows of a list are runs with a history of events. ``stretch`` is the 99th
        percentile of the path stretch of a case.

        A run that stopped early or kept no delivery leaves readings unknown. In
        ``readings`` of a row each has its ``value``, whether that is a ``bound``, and the
        ``gap`` that says why it is missing or can be larger. The largest readings in
        ``summary`` and ``rest`` are those of `combine_readings`, with ``known`` of
        ``total`` failures and their ``gaps``. The lost volume of a run has a
        ``reading`` too.
        """
        status = self.record_status()
        if status["notice"] is not None and status["notice"]["empty"]:
            from ._failure_case import _check_page, record_source

            _check_page(query, limit)
            return {
                **status,
                "source": record_source(self._run),
                "warnings": [one["message"] for one in self._run.warnings],
                "issues": [one["message"] for one in status["notice"]["issues"]],
                "questions": [],
                "tabs": [],
                "lists": [],
                "list": None,
            }
        if open_run and status["notice"] is None:
            from ._failure_case import record_source

            if (run := self._failure_reader().only_run(question, study)) is not None:
                return {
                    **status,
                    "source": record_source(self._run),
                    "only_run": run,
                }
        return {
            **self._failure_reader().results(
                question=question,
                study=study,
                query=query,
                limit=limit,
                loss_orders=loss_orders,
            ),
            **status,
        }

    def failure(
        self,
        question: str,
        study: int = 0,
        *,
        case: int | None = None,
        run: int | None = None,
        at: str | None = None,
        failure_group: str | None = None,
        late: bool = False,
    ) -> dict:
        """Return one failure of a list, with its neighbors and its course over time.

        ``case`` is its position in a study of a placement, ``run`` in one of a
        ``loss_over_time`` question. Without either, it is the first failure of the
        list, or of a ``max_scale`` question the network without failures at the
        largest scale that fits. ``scale`` then has this scale and what holds it. ``ask`` has what ``failure_over_time`` needs for a failure that no run
        followed, and ``source`` names the file and the row that the record answers. ``time`` has the loss by reason in each
        interval, the ``instants`` at which a rate, a route or an element changed,
        when each demand had its route again, and the FIB updates that ended losses
        with the steps before them. Of a run with several events it is the
        convergence period that contains ``at``, ``history`` has all events of the
        run, ``whole_run`` its bounds, the ``position`` of this period among the
        ``total`` with events, the number of ``events`` in them, the starts of the ``previous`` and the ``next`` one,
        and the greatest share of lost traffic, ``peaks``, in equal parts of the run, and ``static`` names the case of a placement with the same elements
        down. A run without its route changes is shown whole, and ``has_parts`` says that
        ``at`` chooses the part between two of its events. A number of the part that
        needs the route changes is not recorded. What the run did not record is ``None``.
        ``fullest`` in ``row`` is the fullest link of the placement, or of the run once its
        routes are at rest, and ``utilization`` its share or the ``gap`` that says why
        there is none. ``failure`` in ``row`` gives the recorded reason when the
        static calculation failed. ``failure_group`` is the key of a
        group of alike failures, as in a row of the table of demands. ``group`` then
        names its nodes and wires.

        ``limits`` of a placement has its ``verdict`` in the case and a row for each
        limit: whether it is ``broken`` and by which ``value``. A limit of the delay has
        the traffic ``within`` it and the demands that miss it, ``late``. If the record
        cannot tell these, ``can_find_late`` is true and ``late=True`` solves the case
        again.
        """
        return self._failure_reader().failure(
            question,
            study,
            case=case,
            run=run,
            at=at,
            failure_group=failure_group,
            late=late,
        )

    def failure_moment(
        self,
        question: str,
        study: int = 0,
        *,
        at: str,
        case: int | None = None,
        run: int | None = None,
        event: str | None = None,
        loads: bool = False,
        leaf: list | None = None,
        demand: str | None = None,
        node: str | None = None,
        query: str = "",
        limit: int = 100,
        list_nodes: bool = False,
    ) -> dict:
        """Return the network ``before`` a failure, ``after`` convergence or at a time.

        ``at`` is one of these words or an exact time such as ``"1/3"``, and
        ``event`` a time of the event that they mean in a run with several. The view
        has what is ``down``, the ``loads`` of each wire in both directions, what
        each node receives, the demands that lose traffic and the ``places`` where
        it is lost. ``loads`` solves a static case again if they are not recorded and
        ``can_compute_loads`` is true. Otherwise ``no_loads_reason`` says why not
        as a ``ScreenReason``. In the same way ``no_places_reason`` says why there are
        no ``places``, ``no_delivery_reason`` no ``demands`` and ``nodes``, and
        ``no_routes_reason`` no paths and FIB. Each is ``None`` if there are.
        A run that kept no loads has ``placement_loads`` after convergence: the
        ``question`` with the same failure and, with ``loads``, what it places.
        ``fullest`` is the link direction with the greatest share of its capacity in
        use at that moment, and ``utilization`` its share or the ``gap`` that says why
        there is none. They need no ``loads``.
        ``leaf`` adds the path of a demand with its changes, and its row as ``chosen``
        of ``demands``, also when it loses nothing. ``demand`` reads a whole demand
        by name and returns the totals of its expansions in ``demands.whole``.
        ``node`` adds its FIB. ``updates`` has the FIB updates of that node, or of
        all, and what each changed: the next hops it ``was``, those of ``now`` and
        the destinations. ``list_nodes`` adds the leaf node names matching
        ``query`` and their total before filtering.
        ``demands`` has at most ``limit`` rows, those with all the words of
        ``query`` in the name or the ends of the demand. ``healthy`` of a row is
        what the demand receives without failures. ``demands`` and ``nodes`` are
        ``None`` if the run did not record them. A failed static calculation has
        the network and its recorded ``failure`` reason, with no measurements.
        For a failure of a ``max_scale`` question, ``at="before"`` opens the
        failure at its own scale, as ``at="after"`` does.
        """
        failures = self._failure_reader()
        answer = failures.moment(
            question,
            study,
            case=case,
            run=run,
            at=at,
            event=event,
            loads=loads,
            leaf=leaf,
            demand=demand,
            node=node,
            query=query,
            limit=limit,
        )
        if list_nodes:
            words = query.casefold().split()
            names = [
                name for name, item in failures.topology.nodes.items() if item.is_leaf
            ]
            answer["node_list"] = {
                "names": [
                    name
                    for name in names
                    if not words or failures.called.has(words, name)
                ],
                "total": len(names),
            }
        return answer

    def failure_demands(
        self,
        question: str,
        study: int = 0,
        *,
        case: int | None = None,
        run: int | None = None,
        query: str = "",
        limit: int = 100,
    ) -> dict:
        """Find demands of a failure by the words of ``query``, losing traffic or not.

        A row has the ``leaf`` that ``failure_moment`` takes, with its ends.
        """
        return self._failure_reader().demands(
            question, study, case=case, run=run, query=query, limit=limit
        )

    def time_screen(self, **selection: Any) -> dict:
        """Read the loss, events and maintenance of a time run in this record."""
        from ._screen_run import time_run_view

        view = time_run_view(self._run, **selection)
        if "run" in view:
            view["list"] = self._failure_reader().run_list(
                view["question"], view["study"], view["run"]
            )
        return view

    def _outcome(self, question: str) -> Outcome:
        if not isinstance(question, str) or question not in tuple(self._run):
            raise ValueError("Unknown checked question")
        return self._run[question]

    def _topology(self, case: Case) -> tuple[Graph, Topology]:
        from .topology import topology

        graph = self._graph
        if graph is None:
            graph = self._graph = Graph(topology(case.model))
        overlay = self._overlay
        if overlay is None or overlay.case is not case:
            overlay = self._overlay = graph.base.with_case(case)
        return graph, overlay

    def _moment(
        self, question: str, study: int, position: int, instant: Fraction
    ) -> tuple[Graph, Topology, Moment, Fraction]:
        """Return the state of a run in time, and the largest loss in the run."""
        from ._view_moment import Moments
        from .topology import topology

        if self._graph is None:
            model = self._run.model
            assert model is not None
            self._graph = Graph(topology(model))
        graph, place = self._graph, (question, study, position)
        if self._moments is None or self._moments[0] != place:
            run = self._outcome(question).time_studies[study].runs[position]
            moments = Moments(self._run, question, run)
            moments.largest_loss = graph.sites.largest_loss(
                cast("Iterable[Case]", moments.all())
            )
            self._moments = place, moments
        moments = self._moments[1]
        moment = moments.at(instant)
        overlay = self._overlay
        if overlay is None or overlay.case is not moment:
            overlay = self._overlay = moment.overlay(graph.base)
        return graph, overlay, moment, moments.largest_loss

    def sites_at(
        self,
        question: str,
        study: int,
        position: int,
        instant: Fraction,
        *,
        demand: str | None = None,
        opened: Sequence[dict] | None = None,
    ) -> dict:
        """Return what ``sites`` does with its map, for one instant of a run in time.

        What is down follows from the recorded events, and what arrives from the
        recorded delivery. The scale of losses is that of the run.
        """
        graph, overlay, moment, largest = self._moment(
            question, study, position, instant
        )
        state = graph.state(overlay)
        assert state is not None
        view = graph.sites.view(
            cast("Case", moment), position, state, largest, demand, opened
        )
        return {**view, "map": graph.sites.map_view()}

    def objects_at(
        self,
        question: str,
        study: int,
        position: int,
        instant: Fraction,
        *,
        query: str = "",
        sites: Sequence | None = None,
        route: int | None = None,
        through: dict | None = None,
        down: bool = False,
        failed: bool = False,
        offset: int = 0,
        limit: int = 32,
    ) -> dict:
        """Page checked objects like ``objects``, for one instant of a run in time."""
        graph, overlay, _, _ = self._moment(question, study, position, instant)
        state = graph.state(overlay)
        return _objects(
            graph,
            state,
            lambda ref: graph.frame(ref, full=False, state=state),
            kind="all",
            query=query,
            focus=None,
            ends=None,
            group=None,
            sites=sites,
            route=route,
            through=through,
            affected=False,
            down=down,
            failed=failed,
            frame_focus=None,
            offset=offset,
            limit=limit,
        )

    def row(self) -> dict:
        """Return the run with its questions and the first static cases of each."""
        return _run_view(self._run, detail=True, paged=True)

    def focus_context(self, selection: object, *, find_time: bool = False) -> dict:
        """Check a portable case selection or find a comparable recorded observation."""
        from ._case_time import focus_context

        return focus_context(self, self._run, selection, find_time=find_time)

    def case_rows(
        self,
        question: str,
        *,
        order: str | None = None,
        case_index: int | None = None,
        offset: int = 0,
        limit: int = 32,
    ) -> dict:
        """Return one page of cases with their answers, the greatest loss first.

        Each row gives its answer as numbers in ``delivery`` and as ``text``.
        ``order`` is ``loss`` or ``case``, and ``orders`` in the reply lists
        those of this question: only a placement has a loss. ``offset`` counts
        rows in that order. With ``case_index``, the page holds that case.
        """
        from ._view_cases import CaseRows

        outcome = self._outcome(question)
        rows = self._case_rows.get(question)
        if rows is None:
            rows = self._case_rows[question] = CaseRows(outcome)
        return rows.page(order, case_index, offset, limit)

    def case(
        self,
        question: str,
        case_index: int,
        *,
        focus: dict | None = None,
        scope: dict | None = None,
        resolve_delay: bool = False,
    ) -> dict:
        """Return a checked case with an admitted full graph or a local topology."""
        from ._case_facts import scope_key

        outcome = self._outcome(question)
        case = _select(outcome.cases, case_index, "Case offset")
        selected = scope_key(scope)
        graph, overlay = self._topology(case)
        return _case_frame(
            outcome, case, case_index, graph, overlay, focus, selected, resolve_delay
        )

    def objects(
        self,
        question: str,
        case_index: int,
        *,
        kind: str = "all",
        query: str = "",
        focus: dict | None = None,
        ends: Sequence | None = None,
        group: dict | None = None,
        sites: Sequence | None = None,
        route: int | None = None,
        through: dict | None = None,
        affected: bool = False,
        down: bool = False,
        failed: bool = False,
        frame_focus: dict | None = None,
        offset: int = 0,
        limit: int = 32,
    ) -> dict:
        """Page checked objects of a case like ``objects``, reusing this topology."""
        outcome = self._outcome(question)
        case = _select(outcome.cases, case_index, "Case offset")
        graph, overlay = self._topology(case)
        return _case_objects(
            outcome,
            case,
            case_index,
            graph,
            overlay,
            kind=kind,
            query=query,
            focus=focus,
            ends=ends,
            group=group,
            sites=sites,
            route=route,
            through=through,
            affected=affected,
            down=down,
            failed=failed,
            frame_focus=frame_focus,
            offset=offset,
            limit=limit,
        )

    def sites(
        self,
        question: str,
        case_index: int,
        *,
        with_map: bool = False,
        demand: str | None = None,
        opened: Sequence[dict] | None = None,
    ) -> dict:
        """Return the whole network by site, with what a case took down and lost.

        A site is the physical place of its nodes. A node without one stands
        with its holder. Links between two sites are one line. ``losses`` lists
        the demands that lose traffic, the greatest loss first.

        ``with_map`` adds ``map``, which is the same for every case. Its
        ``layout`` is ``map`` when a place states coordinates. Then ``routes``
        are the courses of the links on a Mercator plane in projected km, each part
        that links share drawn once, and ``points`` counts the places by source:
        ``stated``, ``inherited`` from the place around them, ``estimated`` from
        the lengths of the elements that lead to them, or ``unplaced``.
        ``conflicts`` lists elements shorter than the distance between their ends.
        ``cities``, ``breaks`` and ``routes`` of the case stand on that plane.
        Without a map, ``row`` of a site counts the links from the nearest end
        of a demand, within its ``network``.

        ``insets`` show the inside of cities and sites: their ``parts`` and the
        ``bundles`` of links between these. ``opened`` names them by ``ref``;
        without it they are the places with a failure inside, of which there are
        ``insets_total``. ``demand`` names a demand whose ends are marked there
        and given in ``demand``, whether or not it lost anything.
        """
        outcome = self._outcome(question)
        case = _select(outcome.cases, case_index, "Case offset")
        graph, overlay = self._topology(case)
        state = graph.state(overlay)
        assert state is not None
        if self._largest_loss is None:
            outcomes = (self._run[name] for name in self._run)
            self._largest_loss = graph.sites.largest_loss(
                case
                for asked in outcomes
                if asked.type == "placement"
                for case in asked.cases
            )
        view = graph.sites.view(
            case, case_index, state, self._largest_loss, demand, opened
        )
        return {**view, "map": graph.sites.map_view()} if with_map else view

    def demand_ends(
        self, question: str, case_index: int, demands: Sequence[str]
    ) -> dict[str, dict]:
        """Name the sites where each of some demands starts and ends."""
        case = _select(self._outcome(question).cases, case_index, "Case offset")
        graph, _ = self._topology(case)
        return graph.sites.ends_of(demands)

    def facts(
        self,
        question: str,
        case_index: int,
        *,
        section: str,
        focus: dict | None = None,
        scope: dict | None = None,
        offset: int = 0,
        limit: int = 32,
    ) -> dict:
        """Read a bounded section of original case evidence."""
        from ._case_facts import fact_page

        outcome = self._outcome(question)
        case = _select(outcome.cases, case_index, "Case offset")
        graph, overlay = self._topology(case)
        return fact_page(
            graph,
            outcome,
            case_index,
            overlay,
            section=section,
            focus=focus,
            scope=scope,
            offset=offset,
            limit=limit,
        )


def facts(
    source: Model | Outcome,
    case_index: int | None = None,
    *,
    section: str,
    focus: dict | None = None,
    scope: dict | None = None,
    offset: int = 0,
    limit: int = 32,
) -> dict:
    """Read one bounded page of a model's routes and carriers or of a case's evidence.

    A model answers ``segments`` for a physical focus and ``carriers`` for a
    wire focus. A physical focus also answers ``carried_wires`` across this
    element, its contents and routes using them. Its ``total`` counts distinct
    wires, and each item gives a wire ID and whether all its carriers pass
    over the element (``whole``). ``rated_capacity`` gives the sum of the
    symmetric capacities over all pages when every wire is wholly carried.
    An outcome also answers the case sections,
    in original order.
    ``load_scopes`` counts nonzero directions in the case frame of ``focus``,
    as ``case_view`` chooses it. ``load_directions`` lists every direction of
    one ``scope``, or of every scope, in model order.
    """
    from netlab_model import Model

    from ._case_facts import fact_page
    from .results import Outcome
    from .topology import topology

    if isinstance(source, Model):
        if case_index is not None:
            raise ValueError("A model has no cases; omit case_index")
        return fact_page(
            Graph(topology(source)),
            None,
            None,
            None,
            section=section,
            focus=focus,
            scope=scope,
            offset=offset,
            limit=limit,
        )
    if not isinstance(source, Outcome):
        raise ValueError("facts reads a netlab_model.Model or a netlab.Outcome")
    case = _select(source.cases, case_index, "Case offset")
    graph = Graph(topology(case.model))
    return fact_page(
        graph,
        source,
        case_index,
        graph.base.with_case(case),
        section=section,
        focus=focus,
        scope=scope,
        offset=offset,
        limit=limit,
    )


def _plan_header(report: StudyReport) -> dict:
    if "axis" not in report or "baseline" not in report:
        raise ValueError("A study plan view requires an axis and baseline")
    return {"axis": report["axis"], "baseline": _coordinate(report["baseline"])}


def plan_view(plan: StudyPlan) -> dict:
    """Project the declared structure of a plan using its public properties."""
    from .study import REPORT_SELECTORS

    report = plan.report
    return {
        **(_plan_header(report) if "axis" in report else {}),
        "rows": [job.row for job in plan.rows],
        "coordinates": {
            job.row: {
                name: _coordinate(value) for name, value in job.coordinates.items()
            }
            for job in plan.rows
        },
        "readings": _items(report, *REPORT_SELECTORS),
        "metrics": list(report.get("metrics", ())),
    }


def comparison_view(result: Mapping, *, plan: StudyPlan) -> dict:
    """Project public comparison results and their independently declared intent.

    Each pair lists every scalar reading of the report: both rows' values in
    their own units, the raw difference when the units agree, and whether each
    claim on the pair has an effect under its normalization.
    """
    from .study import REPORT_SELECTORS, _comparison_grid, _scalar_metrics, _validate

    report = plan.report
    rows, _, _, claim_pairs = _comparison_grid(plan.rows, report)
    levels = _validate(report)[1]
    scalars = _scalar_metrics(report.get("metrics", ()), levels)
    readings = result["rows"]
    values = _metric_values(rows, readings, scalars, levels)
    pair_claims: dict[tuple[str, str], dict] = {}
    claims = _claim_views(result, report, claim_pairs, values, by_pair=pair_claims)
    pairs = []
    for base, variant in result["pairs"]:
        pairs.append(
            {
                "baseline": base,
                "variant": variant,
                "metrics": {
                    metric: _paired_metric(
                        (base, *values[base][metric]),
                        (variant, *values[variant][metric]),
                    )
                    for metric in scalars
                },
                "claims": pair_claims.get((base, variant), {}),
                **_pair_offers(result, base, variant),
                **json_value(result.get("added_capacity", {}).get((base, variant), {})),
            }
        )
    return {
        **_plan_header(report),
        **_items(result, "same_model_rows"),
        "selectors": _items(report, *REPORT_SELECTORS),
        "rows": [
            {
                "row": job.row,
                "coordinates": {
                    name: _coordinate(value) for name, value in job.coordinates.items()
                },
                "readings": {
                    metric: _measurement_view(metric, reading)
                    for metric, reading in readings[job.row].items()
                },
                **(
                    {"healthy_load": json_value(result["healthy_loads"][job.row])}
                    if "healthy_loads" in result
                    else {}
                ),
            }
            for job in plan.rows
        ],
        "pairs": pairs,
        "claims": claims,
    }


def _claim_views(
    result: Mapping,
    report: StudyReport,
    claim_pairs: Mapping[str, Sequence[tuple[str, str]]],
    values: dict,
    *,
    by_pair: dict[tuple[str, str], dict] | None = None,
) -> dict:
    """Count effects under each claim's normalization, including in the summary."""
    from .metrics.paired import paired_effect

    claims = {}
    for name, claim in result["claims"].items():
        declared = report.get("claims", {})[name]
        metric = declared["metric"]
        usable = 0
        for base, variant in claim_pairs[name]:
            _, reasons = paired_effect(
                values[variant][metric][0],
                values[base][metric][0],
                declared["normalization"],
                design_label=variant,
                baseline_label=base,
            )
            usable += not reasons
            if by_pair is not None:
                by_pair.setdefault((base, variant), {})[name] = _usability(reasons)
        claims[name] = {
            **_claim_view(claim, declared["variant"]),
            "planned": len(claim_pairs[name]),
            "usable": usable,
        }
    return claims


def _pair_offers(result: Mapping, base: str, variant: str) -> dict:
    """Whether both rows of a pair offer one healthy load."""
    from ._offers import compare_offers

    if "healthy_loads" not in result:
        return {}
    loads = [result["healthy_loads"][row] for row in (base, variant)]
    view = compare_offers(
        [({}, [(None, None if load is None else load["offered"]) for load in loads])]
    )
    assert view is not None
    return {"offered_load": view["status"]}


_Unit = str | tuple[str, str] | None
# A row, its value and unit, and the horizon that a value over time covers.
_PairedReading = tuple[str, Any, _Unit, Quantity | None]


def _metric_values(
    rows: Iterable[ModelJob], readings: Mapping, metrics: Sequence[str], levels: dict
) -> dict:
    from ._comparison import scalar_reading
    from .study import _scalar_unit

    def read(job: ModelJob, metric: str) -> tuple:
        found = scalar_reading(readings[job.row], metric, levels)
        unit = _scalar_unit(readings[job.row], metric)
        return found.paired(job), unit, found.horizon

    return {job.row: {metric: read(job, metric) for metric in metrics} for job in rows}


def _pair_difference(
    baseline: _PairedReading, variant: _PairedReading
) -> tuple[Fraction | float | None, dict]:
    """The raw difference and its usability, for both the table and the pair."""
    from .metrics.paired import paired_effect

    base, before, base_unit, base_horizon = baseline
    name, after, unit, horizon = variant
    delta = None
    if None not in (base_unit, unit) and base_unit != unit:
        usability = {
            "usable": False,
            "reason": "unit_mismatch",
            "message": f"{base} states {_unit_text(base_unit)} and {name} "
            f"states {_unit_text(unit)}; values in different units are not "
            "subtracted",
        }
    elif base_horizon and horizon and base_horizon != horizon:
        usability = {
            "usable": False,
            "reason": "horizon_mismatch",
            "message": f"{base} observes {_horizon_text(base_horizon)} and {name} "
            f"observes {_horizon_text(horizon)}; values over different horizons "
            "are not subtracted",
        }
    else:
        delta, reasons = paired_effect(
            after, before, "difference", design_label=name, baseline_label=base
        )
        usability = _usability(reasons)
    return delta, usability


def _paired_metric(baseline: _PairedReading, variant: _PairedReading) -> dict:
    """Two rows' values of one scalar and their difference in one unit."""
    delta, usability = _pair_difference(baseline, variant)
    (_, before, base_unit, _), (_, after, unit, _) = baseline, variant
    return {
        "baseline": _paired_value(before, base_unit),
        "variant": _paired_value(after, unit),
        "delta": None if delta is None else _paired_amount(delta, unit or base_unit),
        **usability,
    }


def _horizon_text(horizon: Quantity) -> str:
    return _time_text(horizon.amount, str(horizon.unit))


def _unit_text(unit: _Unit) -> str:
    """Name a unit. A rate times a time is a volume: Gb/s and ms give Mb."""
    if not isinstance(unit, tuple):
        return str(unit)
    rate, time = unit
    volume = rate.removesuffix("/s")
    return volume if time == "s" else _DISPLAY["millisecondVolume"][volume]


def _paired_amount(amount: Fraction | float, unit: _Unit) -> dict:
    if isinstance(amount, Fraction):
        return _exact(amount, unit)
    return {"approx": amount, "unit": list(unit) if isinstance(unit, tuple) else unit}


def _paired_value(value: Any, unit: _Unit) -> dict:
    from .metrics.paired import Unavailable

    if isinstance(value, Unavailable):
        return _reading("unavailable", reason=value.reason)
    return _reading("observed", _paired_amount(value, unit))


def _usability(reasons: Sequence[Unusable]) -> dict:
    return {
        "usable": not reasons,
        "reason": reasons[0].kind if reasons else None,
        "message": ", ".join(reason.message for reason in reasons) or None,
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
        "post_hoc",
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
    result = _items(reading, "status", "reason", "reasons", "post_hoc")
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
    elif metric == "draw_losses":
        from ._view_summary import losses_view

        value = {
            "seed": _integer(value["seed"]),
            **losses_view(value["losses"], value["satisfied_demand"]),
        }
    elif metric == "time_metrics":
        value = _items(value, "worst_loss", "weighted_loss", "largest_convergence")
    elif metric in ("campaigns", "maintenance", "health", "finish_by"):
        value = json_value(value)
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


def study_variant_rows_view(source: bytes, *, name: str) -> dict:
    """List a draft study's declared variants without constructing their models.

    Only the study axes and variables that define the roster are checked here.
    A plain model has no declared rows.
    """
    from netlab_model import read_document

    from .study_file import _study_axes, _study_variants, coordinates_label

    doc = read_document(source, name=name)
    root = doc.data()
    if not isinstance(root, dict) or ("recipe" not in root and "study" not in root):
        return {"rows": None}
    _, _, axes, _ = _study_axes(doc, root)
    return {
        "rows": [
            dict(
                name=row, coordinates=coordinates, label=coordinates_label(coordinates)
            )
            for _, row, coordinates, _ in _study_variants(Path(name).stem, axes)
        ]
    }


def prepare_study_input(
    job: ModelJob,
    *,
    inputs: Mapping[Path, str],
    steps: Mapping[str, Step],
    source: bytes | None = None,
) -> tuple[tuple[ModelJob, ...] | None, dict]:
    """Expand a draft study and return the jobs and their display metadata.

    Pass the permitted input digests and recipe steps. A plain model returns
    None for the jobs and rows because it does not declare its own batch.
    """
    from .plan import _report_record
    from .study_file import _checks_inferred_report, coordinates_label, read_study_file

    if not isinstance(job.model, Path):
        raise ValueError("Choose a study input file")
    study = read_study_file(
        job.model,
        output_dir=job.output.parent,
        steps=steps,
        inputs=inputs,
        source=source,
    )
    jobs = tuple(
        replace(row, libraries=job.libraries, results=job.results) for row in study.jobs
    )
    if isinstance(jobs[0].model, Path):
        return None, dict(rows=None, report={})
    return jobs, dict(
        check_inferred_report=len(jobs) > 1 and _checks_inferred_report(study.settings),
        rows=[
            dict(
                name=row.row,
                coordinates=row.coordinates,
                label=coordinates_label(row.coordinates),
            )
            for row in jobs
        ],
        report=_report_record(cast("StudyReport", study.settings)),
    )


def study_row_report_view(
    job: ModelJob,
    model: Model,
    *,
    include_choices: bool = False,
    include_selection: bool = False,
) -> dict:
    """Check a study's report against one already built row.

    An editor that requests choices gets report issues alongside them, so a report
    binding can be repaired even when the network itself was accepted.
    """
    from netlab_model import Refused

    from .results import _issue
    from .study_file import _metric_choices, _model_report, _study_document

    if job._study is None:
        return {}
    result = {}
    issues = []
    try:
        selected = _model_report(job, model)
        if include_selection and selected is not None:
            result["_report_selection"] = (job.row, job.coordinates, selected)
    except Refused as error:
        if not include_choices:
            raise
        issues = [_issue(refusal) for refusal in error.refusals]
    if include_choices:
        result.update(
            metric_choices=_metric_choices(
                _study_document(job), model, job._study["settings"]
            ),
            report_issues=issues,
        )
    return result


def study_metric_choices_view(
    job: ModelJob,
    *,
    inputs: Mapping[Path, str],
    source: bytes,
    prepare: Callable[[ModelJob, bytes | None], Model],
) -> dict:
    """Offer question and failure bindings accepted by every row of a draft.

    Expand the variants independently of the current report bindings. Use
    ``prepare`` to build each row with the caller's recipe budget and reuse.
    """
    from .study_file import _metric_choices, read_study_file

    if not isinstance(job.model, Path):
        raise ValueError("Choose a study input file")
    study = read_study_file(
        job.model,
        output_dir=job.output.parent,
        inputs=inputs,
        source=source,
        _without_report=True,
    )
    root = cast(Mapping, study.document.data())
    report = cast(Mapping, root.get("study", {}))
    found = None
    for row in study.jobs:
        plain = isinstance(row.model, Path)
        selected = (
            job if plain else replace(row, libraries=job.libraries, results=job.results)
        )
        choices = _metric_choices(
            study.document, prepare(selected, source if plain else None), report
        )
        if found is None:
            found = choices
            continue
        for metric, what in found.items():
            for key in ("choices", "defaults"):
                allowed = set(choices[metric][key])
                what[key] = [choice for choice in what[key] if choice in allowed]
    return {"metrics": found or {}}


def check_screen_request(screen: str, request: object) -> dict:
    """Validate a JSON request for the Study, Tables or Case screen."""
    from ._screen_request import check_request

    return check_request(screen, request)


def screen_summary(
    run: Run, *, report: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Summarize a checked record for reuse by screen views.

    The returned data can round-trip through JSON. Rebuild a study with
    ScreenStudy.from_summaries.
    """
    from ._screen_data import pack_summary, record_notice, summarize

    return {**pack_summary(summarize(run, report=report)), "notice": record_notice(run)}


def failure_population_view(run: Run, summary: Mapping[str, Any]) -> dict:
    """Read declared failure populations for the groups in a record's summary.

    Use the checked Run for that summary. The result can be cached and
    supplied by the populations loader when a study pages group composition.
    """
    from ._screen_data import unpack_failure_group
    from ._screen_groups import failure_populations

    contexts: dict[tuple[str, str | None], set[str]] = {}
    for entry in summary["observations"]:
        key = entry["ref"][1], entry["study"]
        contexts.setdefault(key, set()).update(entry.get("group_keys", ()))
    wires = summary["failure_wires"]
    groups = {
        key: unpack_failure_group(group, wires)
        for key, group in summary["failure_groups"].items()
    }
    return failure_populations(run.model, groups, contexts)


def _case_screen_options(
    request: Mapping[str, Any],
    *,
    snapshot: str,
    expected: Sequence[str],
    report: Mapping[str, Any],
    row: str,
    coordinates: Mapping[str, Any],
    group_context: dict | None,
) -> dict:
    from ._screen_study import screen_title, screen_variant

    axis = request.get("axis")
    return {
        **request,
        "snapshot": snapshot,
        "title": screen_title(report, request["ref"]["question"], expected),
        "variant": screen_variant(
            row,
            report.get("coordinates", {}).get(row, coordinates),
            report.get("axis") if axis is None else axis,
        ),
        "group_context": group_context,
    }


def prepare_case_screen(
    summary: Mapping[str, Any],
    request: Mapping[str, Any],
    *,
    snapshot: str,
    expected: Sequence[str],
    report: Mapping[str, Any],
) -> dict:
    """Prepare a compact Case request for a reader that keeps the record open.

    Pass a summary for the requested record and a validated Case request.
    The returned options are JSON data for RunExplorer.case_screen. A request
    for another snapshot or record raises ScreenConflict.
    """
    from ._screen_data import unpack_failure_group
    from ._screen_study import check_snapshot

    check_snapshot(request.get("snapshot"), snapshot)
    ref = request["ref"]
    if ref.get("record_revision") != summary["revision"]:
        raise ScreenConflict("The selected record changed")
    context = None
    if isinstance(group := request.get("failure_group"), str):
        entry = next(
            (
                item
                for item in summary["observations"]
                for revision, question, index, position, timed in (item["ref"],)
                if (revision, question, index, position)
                == (
                    ref.get("record_revision"),
                    ref.get("question"),
                    ref.get("study_index"),
                    ref.get("run_index" if timed else "case_index"),
                )
            ),
            None,
        )
        if entry is not None:
            saved = summary["failure_groups"].get(group)
            context = dict(
                group=(
                    unpack_failure_group(saved, summary["failure_wires"])
                    if saved is not None
                    else None
                ),
                keys=entry.get("group_keys", ()),
            )
    return _case_screen_options(
        request,
        snapshot=snapshot,
        expected=expected,
        report=report,
        row=summary["row"],
        coordinates=summary["coordinates"],
        group_context=context,
    )


def case_screen_view(
    study: ScreenStudy,
    *,
    ref: dict,
    load: Callable[[str], Run],
    snapshot: str | None = None,
    failure_group: str | None = None,
    **options: Any,
) -> dict:
    """Read one case from a checked study snapshot."""
    study.verify(snapshot)
    row = next(
        (row for row in study.rows if row.revision == ref.get("record_revision")), None
    )
    if row is None:
        raise ScreenConflict("The selected record changed")
    context = None
    if isinstance(failure_group, str):
        observation = next(
            (
                entry
                for entry in row.observations
                if all(ref.get(key) == value for key, value in entry.ref.view().items())
            ),
            None,
        )
        if observation is not None:
            context = dict(
                group=row.failure_groups.get(failure_group), keys=observation.group_keys
            )
    prepared = _case_screen_options(
        dict(ref=ref, failure_group=failure_group, **options),
        snapshot=study.snapshot,
        expected=study.expected,
        report=study.report,
        row=row.row,
        coordinates=row.coordinates,
        group_context=context,
    )
    result = RunExplorer(load(row.revision)).case_screen(prepared)
    return {**result, "progress": study.progress}
