"""Run independent model rows in spawned processes and publish complete records."""

from __future__ import annotations

import json
import math
import os
import stat
import struct
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from concurrent.futures import CancelledError, Future
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass, field, fields, is_dataclass, replace
from enum import Enum
from fractions import Fraction
from functools import partial
from itertools import count
from pathlib import Path
from queue import Empty, SimpleQueue
from shutil import copyfileobj
from sys import float_info
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter
from typing import TYPE_CHECKING, Any, BinaryIO, Literal, cast
from uuid import uuid4

from numpy import floating, generic, ndarray

from .artifacts import (
    _alias_keys,
    _AtomicTarget,
    _inode,
    _require_output_parents,
    _validate_output_parent,
    _validate_overwrite,
    atomic_path,
    fingerprint,
    recheck_run_packages,
    run_packages,
)
from .failure_law import DesignFailurePolicy, _resolved_law
from .machine import Limits, available_memory, fixed_limits, peak_memory
from .metrics.time import TIME_METRICS_VERSION, _study_metrics
from .run_record import (
    PublicationError,
    _check_build_inputs,
    _check_build_steps,
    _check_settings,
    _checked_model,
    _CheckedModel,
    _digest,
    _has_load_series,
    _row_limit,
    _same_typed,
    _seal_record,
)
from .simulation import _check_time_document, _run_questions, _time_document_error
from .tasks import TaskQueue

if TYPE_CHECKING:
    from netlab_model import (
        Answer,
        Model,
        Refused,
        Results,
        Source,
        Table,
        TimeStudy,
    )
    from netlab_topogen import Step

    from ._time_ranges import _Bounds, _Part, _Probe
    from .artifacts import _OutputParent
    from .inputs import _Inputs, _Location
    from .plan import StudyPlan, _PlanFile, _Preparation
    from .results import (
        Batch,
        Issue,
        Run,
        StaticSelection,
        TimeSelection,
        _PublishedRow,
    )
    from .simulation import _PreparedTime
    from .study import StudyReport, _FileReadings, _ModelEvidence

Document = Mapping[str, object]
ModelInput = Document | Path
_JobRecord = dict[str, Any]
Coordinate = str | int | float | bool | None


@dataclass(frozen=True)
class ModelJob:
    """One row to run: its name, model or recipe, settings and record path.

    An ordinary model job keeps delivery and recovery for time questions by
    default. Pass an empty TimeSelection to save only the loss readings.
    """

    row: str
    model: ModelInput
    output: Path
    libraries: tuple[ModelInput, ...] = ()
    names: str | tuple[str, ...] = ()
    results: tuple[ModelInput, ...] = ()
    workers: int | None = None
    outputs: StaticSelection | None = None
    timeout: float | None = None
    coordinates: Mapping[str, Coordinate] = field(default_factory=dict)
    failure_laws: Mapping[str, DesignFailurePolicy] = field(default_factory=dict)
    metrics: Mapping[str, str] = field(default_factory=dict)
    price_equipment: bool = False
    build_steps: Sequence[Mapping[str, object]] = ()
    time_outputs: TimeSelection | None = None
    recipe: Sequence[Mapping[str, Mapping[str, object]]] | Path = ()
    build_input_files: tuple[Mapping[str, object], ...] = ()
    time_seed: int | None = None
    max_rows: int | None = None
    _read_refusal: tuple = field(default=(), kw_only=True, repr=False)
    _study: dict | None = field(default=None, kw_only=True, repr=False)
    _study_text: bytes | None = field(
        default=None, kw_only=True, repr=False, compare=False
    )
    _written_step_paths: Mapping[tuple[int, str], str] = field(
        default_factory=dict, kw_only=True, repr=False
    )
    _document: Any = field(default=None, kw_only=True, repr=False, compare=False)
    _inputs: _Inputs | None = field(
        default=None, kw_only=True, repr=False, compare=False
    )

    def _declares_study(self) -> bool:
        """Whether the source states study settings or coordinate rows."""
        study = self._study
        return study is not None and bool(study["settings"] or study["coordinates"])

    def _study_fact(self) -> dict:
        assert self._study is not None
        return {
            "kind": "study",
            "path": self._study["path"],
            "sha256": self._study["sha256"],
        }


_Stage = Literal["build", "solve"]
_EventKind = Literal["queued", "started", "finished", "published", "cancelled"]


@dataclass(frozen=True, slots=True)
class JobEvent:
    """One step of a row in a batch, as ``run_jobs`` passes it to ``on_event``."""

    kind: _EventKind
    row: str
    stage: _Stage | None
    status: str | None
    content_sha256: str | None = field(default=None, compare=False, hash=False)
    file_sha256: str | None = field(default=None, compare=False, hash=False)
    file_size: int | None = field(default=None, compare=False, hash=False)
    projection: dict | None = field(default=None, compare=False, hash=False, repr=False)
    report: dict | None = field(default=None, compare=False, hash=False, repr=False)


def _plain(value: Any) -> Any:
    """Materialize selected readings, never a model or engine object."""
    from netlab_model import fraction_text

    if value is None or type(value) in (str, bool, int, float):
        return value
    if isinstance(value, Fraction):
        return fraction_text(value)
    if isinstance(value, (generic, ndarray)):
        return _plain(value.tolist())
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if is_dataclass(value):
        record = {
            item.name: _plain(getattr(value, item.name)) for item in fields(value)
        }
        if isinstance(kind := getattr(value, "kind", None), str):
            record.setdefault("kind", kind)
        return record
    raise TypeError(f"Cannot record a {type(value).__name__} reading")


def _record(job: ModelJob, status: str, *, duration: float | None = None) -> _JobRecord:
    from .results import (
        _normalize_static_outputs,
        _normalize_time_outputs,
        _time_settings,
    )

    time = _time_settings(_normalize_time_outputs(job.time_outputs))
    return {
        "row": job.row,
        "coordinates": dict(job.coordinates),
        **({"study": deepcopy(job._study)} if job._study is not None else {}),
        "status": status,
        "duration": duration,
        "settings": {
            "timeout": job.timeout,
            "names": list(job.names),
            # A row that did not reach its solve may have no number yet.
            "workers": 1 if job.workers is None else job.workers,
            "outputs": dict(_normalize_static_outputs(job.outputs)),
            **({"time_outputs": time} if time is not None else {}),
            **({"price_equipment": True} if job.price_equipment else {}),
            **_row_limit(job.max_rows),
        },
        "questions": [],
        "issues": [],
    }


def _error(
    job: ModelJob,
    error: Exception,
    *,
    duration: float | None = None,
    input_changed_is_failure: bool = False,
) -> _JobRecord:
    from netlab_model import MissingInput, Refused

    from .results import _issue

    if isinstance(error, Refused):
        status = (
            "failed"
            if input_changed_is_failure
            and any(item.rule == "input-changed" for item in error.refusals)
            else "refused"
        )
        return {
            **_record(job, status, duration=duration),
            "issues": [_issue(refusal) for refusal in error.refusals],
        }
    if isinstance(error, MissingInput):
        return {
            **_record(job, "not_answered", duration=duration),
            "issues": [{"rule": "missing_input", "names": list(error.names)}],
        }
    return {
        **_record(
            job,
            "refused" if isinstance(error, MemoryError) else "failed",
            duration=duration,
        ),
        "issues": [
            {
                "rule": type(error).__name__,
                "message": str(error)
                or (
                    "The row ran out of memory."
                    if isinstance(error, MemoryError)
                    else ""
                ),
            }
        ],
    }


def _question_kind(model: Model, answer: Answer) -> str:
    table = model.questions
    return str(table.value("type", table.row(answer.question)))


def _projected(
    model: Model, answer: Answer, engines: tuple[str, ...], *, worst_loads: bool = False
) -> dict:
    """The module's answers document of one attached answer, with its engines' versions.

    It is checked where the record is sealed, after the last step that could change it.
    """
    from importlib.metadata import version

    from netlab_model import project_answers

    return project_answers(
        model,
        (answer,),
        versions={name: version(name) for name in engines},
        worst_loads=worst_loads,
        check=False,
    )


def _static_answer(
    model: Model, answer: Answer, reference_cost: bool, *, all_loads: bool = False
) -> tuple[dict, dict]:
    """A NetGraph answer as the module projects it, with its reference costs.

    A computed placement keeps NetGraph's least healthy path cost of each
    placement row, in row order, when the row asks for ``reference_cost``;
    separate digests cover the answer document and the cost list.
    """
    kind = _question_kind(model, answer)
    document = _projected(
        model, answer, ("ngraph", "netgraph-core"), worst_loads=not all_loads
    )
    (projected,) = document["answers"]
    expected = {"kind": kind}
    observation = {"kind": kind, "document": document}
    if reference_cost and projected["result"]["kind"] == "placement":
        from ngraph import PlacementAnalysis

        healthy = answer.native
        assert isinstance(healthy, PlacementAnalysis)
        costs = healthy.reference_cost
        assert costs is not None
        reference = list(costs)
        expected["reference_cost_sha256"] = fingerprint(reference)
        observation["reference_cost"] = reference
    return expected, observation


def _snapshots(
    table: Table, external: Results | None, source: int | None
) -> list[dict]:
    from netlab_model import State

    captured: dict[str, list[dict]] = {}
    if external is not None:
        for run in external.time_runs:
            row = _plain(run.record())
            for capture in row.get("tables_at", ()):
                if "table" in capture:
                    name = capture["table"].removeprefix("/")
                    captured.setdefault(name, []).append(
                        {
                            "context": row["context"],
                            "moment": capture["instant"],
                            "time_unit": run.run["time_unit"],
                        }
                    )
    result = []
    for row, name in enumerate(table.addresses):
        stated = {}
        for reading in ("model", "case", "forwarding", "offers"):
            column = table.get_column(reading)
            if column is not None and column.state[row] == State.STATED:
                stated[reading] = _plain(column.value_at(row))
        content = {
            "forwarding": stated.get("forwarding"),
            "offers": stated.get("offers"),
        }
        model = stated.get("model", {})
        result.append(
            {
                "name": name,
                "input": source,
                "view_digest": model.get("digest"),
                "producer": model.get("producer"),
                "case": stated.get("case"),
                "captures": captured.get(name, []),
                "content_sha256": fingerprint(content),
                "content": content,
            }
        )
    return result


def _time_answer(
    answer: Answer[TimeStudy], document: dict
) -> tuple[dict, dict, dict | None]:
    """A NetLab-Sim answer's digests, metrics and any load size limit."""
    assert answer.request is not None
    (projected,) = document["answers"]
    metrics = [
        _plain(_study_metrics(projected["result"], study))
        for study in projected["result"]["studies"]
    ]
    limit = answer.load_size_limit
    # NetLab-Model gives the constant advice again when the record is read.
    stored = ("reason", "name", "value", "unit", "context")
    return (
        {
            "kind": "loss_over_time",
            "failure_seeds": [study.seed for study in answer.request.studies],
            "metrics_sha256": fingerprint(metrics),
        },
        {"kind": "loss_over_time", "document": document, "time_metrics": metrics},
        None
        if limit is None
        else {name: _plain(getattr(limit, name)) for name in stored},
    )


def _source_names(sources: Iterable[Source], facts: Sequence[dict]) -> dict[str, str]:
    if not facts:
        return {}
    return {
        source.name: fact["path"]
        for source, fact in zip(sources, facts, strict=True)
        if source.name != fact["path"]
    }


def _located_issues(issues: Iterable[Issue], names: Mapping[str, str]) -> list[Issue]:
    from .inputs import _logical_message

    result = list(issues)
    if names:
        for index, original in enumerate(result):
            issue = original.copy()
            if isinstance(message := issue.get("message"), str):
                issue["message"] = _logical_message(message, names)
            if "places" in issue:
                issue["places"] = [
                    {**place, "source": names.get(place["source"], place["source"])}
                    for place in issue["places"]
                ]
            result[index] = issue
    return result


def _model_warnings(model: Model, names: Mapping[str, str]) -> list[dict]:
    from .results import _warning_records

    return _warning_records(
        model,
        lambda place: replace(place, source=names.get(place.source, place.source)),
    )


def _prepare_model(
    job: ModelJob, *, cache: dict[tuple[Path, bool], bytes] | None = None
) -> tuple[Model, str, list[dict]]:
    from netlab_model import Refused, build_model, write_model

    from .inputs import _logical_refusal, _read_model_files
    from .pipeline import _apply_time_seed

    if isinstance(job.model, Path):
        model, files = _read_model_files(
            job.model,
            cast(tuple[Path, ...], job.libraries),
            job._inputs,
            max_rows=job.max_rows,
            cache=cache,
        )
    else:
        model = build_model(
            job.model,
            cast(tuple[Document, ...], job.libraries),
            **_row_limit(job.max_rows),
        )
        files = []
    if job.time_seed is not None:
        try:
            names = (job.names,) if isinstance(job.names, str) else job.names
            model = _apply_time_seed(model, names, job.time_seed)
        except Refused as error:
            if names := _source_names(model.sources, files):
                raise _logical_refusal(error, names) from None
            raise
    return model, write_model(model, compact=True), files


def _refuse_changed_build(job: ModelJob, digest: str) -> _JobRecord | None:
    if job.build_steps:
        from netlab_topogen import check_records

        try:
            check_records(job.build_steps, model_digest=digest)
        except ValueError as error:
            return _refuse_input(job, "build_steps", error)
    return None


def _refuse_changed_study_model(
    job: ModelJob, digest: str, view: str, duration: float
) -> _JobRecord | None:
    if job._inputs is None or job._inputs.model_evidence is None:
        return None
    expected, _ = job._inputs.model_evidence
    if expected == (digest, view):
        return None
    record = _refuse_input(
        job, "model", ValueError("The rebuilt model differs from its study plan")
    )
    record["duration"] = duration
    return record


def _table_inputs(
    model: Model, job: ModelJob, *, cache: dict[tuple[Path, bool], bytes] | None = None
) -> tuple[tuple[Results, ...], list[dict], list[dict]]:
    """Keep ordered table facts and the identity of each parsed external file."""
    from netlab_model import build_results

    from .inputs import _read_results_file

    tables = []
    snapshots = _snapshots(model.results, None, None)
    files = []
    for index, source in enumerate(job.results):
        if isinstance(source, Path):
            table, source_files = _read_results_file(
                source, job._inputs, job.max_rows, cache=cache
            )
            files.extend({**entry, "input": index} for entry in source_files)
        else:
            table = build_results(source, **_row_limit(job.max_rows))
        tables.append(table)
        snapshots.extend(_snapshots(table.results, table, index))
    return tuple(tables), snapshots, files


def _select_time_outputs(
    job: ModelJob,
    *,
    loads: bool = False,
    delivery: bool | None = None,
    recovery: bool | None = None,
) -> ModelJob:
    """Apply the readings for a timed ordinary job or explicit CLI options."""
    from .results import TimeSelection, _time_settings

    stated = job.time_outputs
    if stated is None:
        # With --loads, a recipe or study starts with only its own readings.
        defaults = not (loads and (job.recipe or job._declares_study()))
        stated = TimeSelection(delivery=defaults, recovery=defaults, fullest=defaults)
    outputs = TimeSelection(
        delivery=loads or (stated.delivery if delivery is None else delivery),
        tables_at=stated.tables_at,
        loads=True if loads else stated.loads,
        recovery=stated.recovery if recovery is None else recovery,
        fullest=stated.fullest,
    )
    study = job._study
    if loads and study is not None and "metrics" in study["settings"]:
        # The report and its rows must agree on what was recorded.
        settings = {**study["settings"], "time_outputs": _time_settings(outputs)}
        study = {**study, "settings": settings}
    return replace(job, time_outputs=outputs, _study=study)


def _time_defaults(job: ModelJob, model: Model) -> ModelJob:
    """Set the time readings of an ordinary job when it selects a time question."""
    from netlab_model import Refused

    from ._planned import run_order

    if (
        job.time_outputs is not None
        or job.build_steps
        or job._declares_study()
        or (job._inputs is not None and job._inputs.declared_study)
    ):
        return job

    names = (job.names,) if isinstance(job.names, str) else job.names
    try:
        selected = run_order(model, names)
    except Refused:
        return job  # The solve reports the invalid selection in the usual way.
    kinds = model.questions.column("type")
    if any(
        kinds.value_at(int(row)) == "loss_over_time"
        for row in model.questions.rows(selected)
    ):
        return _select_time_outputs(job)
    return job


def _price_model(job: ModelJob, model: Model, provenance: dict) -> None:
    from netlab_model import fraction_text

    if job.price_equipment:
        from netlab_model import model_cost

        cost = model_cost(model)
        provenance["equipment_totals"] = {
            "capex": fraction_text(cost.capex),
            "power": str(cost.power),
        }


@dataclass(frozen=True, slots=True)
class _EarlierRun:
    """A nominated record for a direct model or an attested built-in recipe."""

    path: Path
    build_packages: Mapping | None = None


def _run_job(
    job: ModelJob,
    *,
    checked: _CheckedModel | None = None,
    source_files: list[dict] | None = None,
    previous: _EarlierRun | None = None,
    prepared_time: _PreparedTime | None = None,
) -> _JobRecord:
    from .inputs import _AccessError, _located

    global _solved
    start = perf_counter()
    provenance: dict = {}
    names: dict[str, str] = {}
    try:
        from netlab_model import view_digest

        from .results import _normalize_static_outputs

        if checked is None:
            model, document, source_files = _prepare_model(job)
        else:
            model, document = checked.model, checked.document
            assert source_files is not None
        names = _source_names(model.sources, source_files)
        document_digest = _digest(document.encode("utf-8"))
        if refusal := _refuse_changed_build(job, document_digest):
            return refusal
        digest = view_digest(model)
        if refusal := _refuse_changed_study_model(
            job, document_digest, digest, perf_counter() - start
        ):
            return refusal
        provenance.update(
            model={
                "document": document,
                "sha256": document_digest,
                "view_digest": digest,
            },
            input_files=([job._study_fact()] if job._study is not None else [])
            + source_files,
            packages=run_packages(built=False),
            metrics=dict(job.metrics),
        )
        if job._study is not None and not job._declares_study():
            if job._study_text is not None:
                provenance["source_text"] = job._study_text.decode("utf-8")
        elif job._study is None and isinstance(job.model, Path) and model.sources:
            authored = model.sources[0].data
            if (
                authored is not None
                and _digest(authored) != document_digest
                and any(
                    fact["kind"] == "model" and fact["sha256"] == _digest(authored)
                    for fact in source_files
                )
            ):
                provenance["source_text"] = authored.decode("utf-8")
        warnings = _model_warnings(model, names)
        if warnings:
            provenance["model"]["warnings"] = warnings
        law_records = {}
        if job.failure_laws:
            from netlab_model import model_document

            from ._written import own_record, value_at

            written = model_document(model)
            for name, law in job.failure_laws.items():
                if value_at(written, own_record("failures", name)) != law.policy:
                    return {
                        **_refuse_input(
                            job,
                            "failure_laws",
                            _InputError(
                                f"Published failure law {name!r} does not match the model policy",
                                (name,),
                            ),
                        ),
                        "provenance": provenance,
                    }
                resolved = _resolved_law(model, name, law)
                law_records[name] = {
                    key: value
                    for key, value in _plain(resolved).items()
                    if key != "policy"
                }
        provenance["failure_laws"] = law_records
        tables, snapshots, files = _table_inputs(model, job)
        for fact in files:
            names.update(_source_names(tables[fact["input"]].sources, (fact,)))
        provenance["tables"] = snapshots
        provenance["results_count"] = len(job.results)
        provenance["input_files"].extend(files)
        job = _time_defaults(job, model)
        if previous is not None and (
            not job.build_steps or previous.build_packages is not None
        ):
            from ._reuse import earlier_answers

            earlier = earlier_answers(
                previous.path,
                model,
                _record(job, "completed"),
                provenance,
                previous.build_packages,
            )
            if earlier is not None:
                _price_model(job, model, earlier["provenance"])
                _solved = earlier, _CheckedModel(document, job.max_rows, model)
                return earlier
        outputs = _normalize_static_outputs(job.outputs)
        time_documents: dict[str, dict] = {}
        run = _run_questions(
            model,
            names=job.names,
            results=tables or None,
            workers=job.workers,
            outputs=outputs,
            time_outputs=job.time_outputs,
            publish=True,
            time_documents=time_documents,
            prepared_time=prepared_time,
        )
        if run.status != "completed":
            return {
                **_record(job, run.status, duration=perf_counter() - start),
                "issues": _located_issues(run.issues, names),
                "provenance": provenance,
            }
        _price_model(job, model, provenance)
        questions = []
        timed: dict[str, tuple[Answer[TimeStudy], dict]] = {}
        requested = list(run)
        for name in requested:
            item = run[name]
            expected = observation = None
            if item.answer is not None:
                request = item.answer.request
                if request is not None and request.solver == "netlab-sim":
                    timed[name] = (
                        cast("Answer[TimeStudy]", item.answer),
                        time_documents.pop(name),
                    )
                else:
                    expected, observation = _static_answer(
                        model,
                        item.answer,
                        "reference_cost" in outputs,
                        all_loads="loads" in outputs,
                    )
            questions.append(
                {
                    "name": name,
                    "status": item.status,
                    "duration": item.duration,
                    "expected": expected,
                    "observation": observation,
                    "issues": _located_issues(item.issues, names),
                    "missing_inputs": list(item.missing_inputs),
                    "failure_seeds": list(item.failure_seeds),
                }
            )
    except Exception as error:
        if isinstance(error, _AccessError):
            error = _located(error.path, "input-access", str(error))
        record = _error(
            job, error, duration=perf_counter() - start, input_changed_is_failure=True
        )
        record["issues"] = _located_issues(record["issues"], names)
        return {**record, "provenance": provenance}
    record = _record(job, "completed", duration=perf_counter() - start)
    record = {
        **record,
        "questions": questions,
        "requested_questions": requested,
        "provenance": provenance,
    }
    _solved = record, _CheckedModel(document, job.max_rows, model, timed)
    return record


class _InputError(ValueError):
    def __init__(self, message: str, path: tuple = ()):
        super().__init__(message)
        self.path = path


def _input(
    value: Any,
    location: str,
    *,
    files: bool = False,
    parents: frozenset[int] = frozenset(),
    path: tuple = (),
) -> Any:
    """Copy one process input without changing the model's scalar values."""
    if isinstance(value, generic):
        if value.dtype.kind not in "biufU":
            raise _InputError(
                f"{location}: cannot send {type(value).__name__} to a worker", path
            )
        converted = value.item()
        if isinstance(converted, generic) and isinstance(value, floating):
            converted = float(value)
            if value != converted:
                raise _InputError(
                    f"{location}: number cannot be represented exactly as binary64",
                    path,
                )
        value = converted
    if isinstance(value, Enum):
        if isinstance(value, str):
            value = str.__str__(value)
        elif isinstance(value, int):
            value = int.__int__(value)
    if value is None or type(value) in (str, bool, int, float):
        return value
    if files and isinstance(value, Path):
        return Path(value)
    if id(value) in parents:
        raise _InputError(f"{location}: recursive process input", path)
    if isinstance(value, Mapping):
        parents = parents | {id(value)}
        result = {}
        for key, item in value.items():
            name = _input(key, f"{location} key", path=path)
            if name is not None and type(name) not in (str, bool, int, float):
                raise _InputError(f"{location}: cannot send a non-scalar key", path)
            if name in result:
                raise _InputError(
                    f"{location}: duplicate normalized key {name!r}", (*path, name)
                )
            result[name] = _input(
                item,
                f"{location}[{name!r}]",
                files=files,
                parents=parents,
                path=(*path, name),
            )
        return result
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        parents = parents | {id(value)}
        return [
            _input(
                item, f"{location}[{i}]", files=files, parents=parents, path=(*path, i)
            )
            for i, item in enumerate(value)
        ]
    raise _InputError(
        f"{location}: cannot send {type(value).__name__} to a worker", path
    )


def _input_issue(job: ModelJob, field_name: str, error: Exception) -> dict:
    path = (field_name, *getattr(error, "path", ()))
    return {
        "rule": "process-input",
        "message": str(error),
        "elements": [],
        "missing_rule": None,
        "places": [
            {
                "source": f"<job:{job.row}>",
                "line": 0,
                "column": 0,
                "key_path": [str(part) for part in path],
            }
        ],
    }


def _refuse_input(job: ModelJob, field_name: str, error: Exception) -> _JobRecord:
    return {**_record(job, "refused"), "issues": [_input_issue(job, field_name, error)]}


def _limit(value: object, location: str) -> float | None:
    number = _input(value, location)
    if number is None:
        return None
    if type(number) not in (int, float) or not 0 < number <= float_info.max:
        raise ValueError(f"{location} needs a finite positive timeout or None")
    return float(number)


def _path_location(path: Path) -> tuple[tuple[int, int], Path, tuple[str, ...]]:
    resolved = path.resolve()
    missing = []
    while True:
        try:
            status = resolved.stat()
        except (FileNotFoundError, NotADirectoryError):
            missing.append(resolved.name)
            resolved = resolved.parent
        else:
            return (status.st_dev, status.st_ino), resolved, tuple(reversed(missing))


def _resolved_output(path: Path) -> Path:
    """Follow the links of the folder once, so that nothing after may follow any."""
    absolute = path.absolute()
    _require_folders(path, absolute.parent)
    return absolute.parent.resolve() / absolute.name


def _output_path(path: Path) -> Path:
    """Require directory parents and a regular file if the output exists."""
    absolute = path.absolute()
    _require_folders(path, absolute.parent)
    try:
        mode = absolute.lstat().st_mode
    except FileNotFoundError:
        return absolute
    if stat.S_ISLNK(mode):
        raise ValueError(f"Output {path} is a symlink")
    if not stat.S_ISREG(mode):
        raise ValueError(f"Output {path} is not a regular file")
    return absolute


def _require_folders(path: Path, folder: Path) -> None:
    """Accept links to directories, and refuse a file or a dangling link."""
    for component in (*reversed(folder.parents), folder):
        try:
            mode = component.lstat().st_mode
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(mode):
            try:
                mode = component.stat().st_mode
            except FileNotFoundError:
                pass  # A dangling link is not a directory.
        if not stat.S_ISDIR(mode):
            raise ValueError(
                f"Output {path} needs directory {component}, which is not a directory"
            )


@dataclass(slots=True)
class _OutputCheck:
    parent: _OutputParent | None
    overwrite: bool = True
    # A caller that names the inputs or the folder allows no link in an output path.
    restricted: bool = True
    targets: dict[Path, _AtomicTarget] = field(default_factory=dict)


_PathRole = Literal["input", "input-parent", "output", "output-parent"]
_PathEntry = tuple[Path, Path, tuple[str, ...], _PathRole]


def _check_paths(
    inputs: Iterable[Path],
    outputs: Iterable[Path],
    *,
    locate_source: Callable[[Path], _Location] | None = None,
    output_check: _OutputCheck | None = None,
) -> dict[Path, Exception]:
    from .inputs import _AccessError, _Inputs

    anchored = locate_source is not None or output_check is not None
    output_parent = None if output_check is None else output_check.parent
    overwrite = output_check is None or output_check.overwrite
    restricted = output_check is None or output_check.restricted
    targets = {}
    if anchored:
        paths = tuple(outputs)
        if output_parent is not None:
            _require_output_parents(paths, output_parent)
        targets = {
            path: _AtomicTarget.capture(
                path if restricted else _resolved_output(path),
                output_parent=output_parent,
                overwrite=overwrite,
            )
            for path in paths
        }
        destinations = [(path, targets[path].path) for path in paths]
        if output_check is not None:
            output_check.targets.update(targets)
        locate_destination = partial(_Inputs.from_paths(None).location, output=True)
    else:
        destinations = [(path, _output_path(path)) for path in outputs]
        locate_destination = _path_location
    parents: dict[Path, Path] = {}
    for path, absolute in destinations:
        for parent in (absolute if anchored else absolute.resolve()).parents:
            if parent.name:
                parents.setdefault(parent, path)
    groups: dict[tuple[int, int, bool], list[_PathEntry]] = {}
    input_errors: dict[Path, Exception] = {}
    path_groups: tuple[tuple[_PathRole, Iterable[tuple[Path, Path]]], ...] = (
        ("input", ((path, path) for path in inputs)),
        ("output-parent", parents.items()),
        ("output", ((absolute, path) for path, absolute in destinations)),
    )
    for role, paths_for_role in path_groups:
        for path, owner in paths_for_role:
            try:
                if role == "output" and anchored:
                    location = targets[owner].location()
                elif role == "input":
                    location = (locate_source or _path_location)(path)
                else:
                    location = locate_destination(path)
                (device, inode), anchor, missing = location
            except _AccessError:
                raise
            except (OSError, ValueError, RuntimeError) as error:
                if role != "input":
                    raise
                input_errors[path] = error
                continue
            key = (device, inode, bool(missing))
            groups.setdefault(key, []).append((owner, anchor, missing, role))
            if role == "input" and missing:
                # The resolved ancestor and all missing directory prefixes are
                # reserved for the input. No ancestor needs a separate grant.
                groups.setdefault((device, inode, False), []).append(
                    (owner, anchor, (), "input-parent")
                )
                groups[key].extend(
                    (owner, anchor, missing[:length], "input-parent")
                    for length in range(1, len(missing))
                )

    def require_distinct(
        entries: list[_PathEntry],
        key_for: Callable[[tuple[str, ...]], int] | None = None,
    ) -> None:
        reserved: dict[int | None, Path] = {}
        input_files: dict[int | None, Path] = {}
        for path, _, missing, role in entries:
            try:
                key = None if key_for is None else key_for(missing)
            except (OSError, ValueError) as error:
                if role not in ("input", "input-parent"):
                    raise
                input_errors.setdefault(path, error)
                continue
            if role == "input":
                input_files.setdefault(key, path)
            # Output leaves must avoid all earlier reservations. Output
            # directories may be shared, except with a declared input file.
            conflict = (
                reserved.get(key)
                if role == "output"
                else input_files.get(key)
                if role == "output-parent"
                else None
            )
            if conflict is not None:
                raise ValueError(
                    f"Output overlaps an input or another output: {path} and {conflict}"
                )
            reserved.setdefault(key, path)

    for entries in groups.values():
        roles = {role for _, _, _, role in entries}
        if len(entries) < 2 or (
            "output" not in roles and not {"input", "output-parent"} <= roles
        ):
            continue
        _, anchor, missing, _ = entries[0]
        if not missing:
            require_distinct(entries)
        elif anchored:
            with _alias_keys(anchor, output_parent=output_parent) as anchored_key:
                require_distinct(entries, anchored_key)
        else:
            # Mirror missing names on the destination volume instead of
            # guessing which spellings it considers equivalent.
            with TemporaryDirectory(prefix=".netlab-path-", dir=anchor) as temporary:

                def key_for(missing: tuple[str, ...]) -> int:
                    marker = Path(temporary).joinpath(*missing)
                    marker.mkdir(parents=True, exist_ok=True)
                    return marker.stat().st_ino

                require_distinct(entries, key_for)
    return input_errors


def _source_paths(job: ModelJob) -> Iterable[tuple[Path, tuple[str, ...]]]:
    if job._study is not None:
        yield Path(job._study["path"]), ("study",)
    for field_name in ("model", "libraries", "results"):
        value = getattr(job, field_name)
        if isinstance(value, Path):
            yield value, (field_name,)
        elif isinstance(value, Sequence):
            yield from (
                (item, (field_name, str(index)))
                for index, item in enumerate(value)
                if isinstance(item, Path)
            )
    if isinstance(job.build_input_files, Sequence):
        for index, entry in enumerate(job.build_input_files):
            if isinstance(entry, Mapping) and isinstance(
                path := entry.get("path"), str
            ):
                yield Path(path), ("build_input_files", str(index), "path")


def _read_error(path: Path, error: OSError) -> Refused:
    """An input file NetLab cannot read: rule ``read-error`` at the file, line 1, column 1."""
    from netlab_model import Place, Refusal, Refused

    return Refused(
        (
            Refusal(
                "read-error",
                f"cannot read document: {error}",
                (Place(str(path), 1, 1),),
            ),
        )
    )


def _read_input(path: Path) -> bytes:
    """The bytes of an input file; a file NetLab cannot read is refused at the file."""
    try:
        return path.read_bytes()
    except OSError as error:
        raise _read_error(path, error) from error


def _refuse_path(
    job: ModelJob, path: Path, field_path: tuple[str, ...], error: Exception
) -> _JobRecord:
    if isinstance(error, OSError):
        return _error(job, _read_error(path, error))
    field, *parts = field_path
    return _refuse_input(
        job,
        field,
        _InputError(f"cannot check input path {str(path)!r}: {error}", tuple(parts)),
    )


def _job_setting(job: ModelJob, name: str, prefix: str, default_workers: int | None):
    value = getattr(job, name)
    from .results import _normalize_static_outputs, _normalize_time_outputs

    if name == "time_outputs":
        return _normalize_time_outputs(value)
    if name == "timeout":
        return _limit(value, f"{prefix} timeout")
    if name == "outputs":
        return _normalize_static_outputs(value, publish=True)
    if name == "time_seed" and value is not None:
        value = _input(value, f"{prefix} time_seed")
        if type(value) is not int or value < 0:
            raise _InputError(f"{prefix} time_seed must be a nonnegative integer")
        if job.recipe or job.build_steps or job.build_input_files:
            raise _InputError(f"{prefix} time_seed requires a plain model")
        return value
    if name == "workers" and value is None:
        return default_workers
    if name == "names" and isinstance(value, str):
        value = (value,)
    value = _input(value, f"{prefix} {name}")
    if name == "workers":
        if type(value) is not int or value < 1:
            raise _InputError(f"{prefix} workers must be a positive integer")
    elif name == "price_equipment":
        if type(value) is not bool:
            raise _InputError(f"{prefix} {name} must be a boolean")
    elif name == "names":
        if not isinstance(value, list) or not all(
            isinstance(item, str) for item in value
        ):
            raise _InputError(f"{prefix} names must be question names")
        return tuple(value)
    return value


def _submitted(value: object, parents: frozenset[int] = frozenset()) -> object:
    """Store rejected mappings as entries, without coercing keys to JSON strings."""
    if id(value) not in parents:
        seen = parents | {id(value)}
        if isinstance(value, Mapping):
            return {
                "entries": [
                    [_submitted(key, seen), _submitted(item, seen)]
                    for key, item in value.items()
                ]
            }
        if isinstance(value, (tuple, list)):
            return [_submitted(item, seen) for item in value]
    try:
        return json.loads(
            json.dumps(_input(value, "Requested setting"), allow_nan=False)
        )
    except (TypeError, ValueError):
        kind = type(value)
        return {"type": f"{kind.__module__}.{kind.__qualname__}", "repr": repr(value)}


def _job_coordinates(job: ModelJob) -> tuple[dict, list[dict]]:
    coordinates = {}
    issues = []
    message = "Coordinates must map names to finite scalar values"
    if not isinstance(job.coordinates, Mapping):
        return {}, [
            {
                **_input_issue(job, "coordinates", _InputError(message)),
                "requested": _submitted(job.coordinates),
                "applied": None,
            }
        ]
    for key, value in job.coordinates.items():
        try:
            name = _input(key, "Coordinate key")
            item = _input(value, "Coordinate value")
            if (
                type(name) is not str
                or name in coordinates
                or (item is not None and type(item) not in (str, bool, int, float))
                or (type(item) is float and not math.isfinite(item))
            ):
                raise _InputError(message)
        except ValueError:
            issue = _input_issue(job, "coordinates", _InputError(message, (key,)))
            issues.append(
                {
                    **issue,
                    "requested": {"key": _submitted(key), "value": _submitted(value)},
                    "applied": None,
                }
            )
        else:
            coordinates[name] = item
    return coordinates, issues


def _normalize_job(
    job: ModelJob, default_workers: int | None = None
) -> tuple[ModelJob, _JobRecord | None]:
    start = job.model if isinstance(job.model, Path) else {}
    clean = ModelJob(
        job.row,
        start,
        job.output,
        recipe=job.recipe,
        _inputs=job._inputs,
        _study=deepcopy(job._study),
        _study_text=None if job._declares_study() else job._study_text,
        _document=job._document,
    )
    prefix = f"Row {job.row!r}"
    errors = {}
    for name in (
        "timeout",
        "workers",
        "names",
        "outputs",
        "price_equipment",
        "time_outputs",
        "time_seed",
        "max_rows",
    ):
        try:
            clean = replace(
                clean, **{name: _job_setting(job, name, prefix, default_workers)}
            )
        except ValueError as error:
            errors[name] = error
    coordinates, coordinate_issues = _job_coordinates(job)
    clean = replace(clean, coordinates=coordinates)
    if errors or coordinate_issues:
        refused = _record(clean, "refused")
        rejected = {}
        for name, error in errors.items():
            issue = _input_issue(clean, name, error)
            refused["issues"].append(issue)
            if name == "time_seed":
                issue.update(requested=_submitted(job.time_seed), applied=None)
                continue
            refused["settings"][name] = None
            rejected[name] = {
                "requested": _submitted(getattr(job, name)),
                "applied": None,
            }
        refused["issues"].extend(coordinate_issues)
        if rejected:
            refused["rejected_settings"] = rejected
        return clean, refused
    field_name = "metrics"
    try:
        metrics = _input(job.metrics, f"{prefix} metrics")
        if not isinstance(metrics, dict) or any(
            type(key) is not str or not key or type(value) is not str or not value
            for key, value in metrics.items()
        ):
            raise _InputError(f"{prefix} metrics must map names to nonempty versions")
        if metrics.get("time_metrics", TIME_METRICS_VERSION) != TIME_METRICS_VERSION:
            # NetLab computes one version of the time metrics; a record
            # cannot claim another.
            raise _InputError(
                "time_metrics version does not match the implementation",
                ("time_metrics",),
            )
        clean = replace(clean, metrics=metrics)
        field_name = "build_steps"
        build_steps = _input(job.build_steps, f"{prefix} build_steps")
        if not isinstance(build_steps, list):
            raise _InputError(f"{prefix} build_steps must be a sequence")
        if build_steps:
            _check_build_steps(build_steps)
            json.dumps(build_steps, allow_nan=False)
        clean = replace(clean, build_steps=tuple(build_steps))
        field_name = "build_input_files"
        build_inputs = _input(job.build_input_files, f"{prefix} build_input_files")
        if not isinstance(build_inputs, list):
            raise _InputError(
                f"{prefix} build_input_files must be a sequence of mappings"
            )
        if build_inputs:
            if not build_steps:
                raise _InputError(f"{prefix} build_input_files requires build_steps")
            _check_build_inputs(build_inputs, build_steps)
            json.dumps(build_inputs, allow_nan=False)
        clean = replace(clean, build_input_files=tuple(build_inputs))
        field_name = "failure_laws"
        if not isinstance(job.failure_laws, Mapping) or any(
            type(name) is not str or not isinstance(law, DesignFailurePolicy)
            for name, law in job.failure_laws.items()
        ):
            raise _InputError(
                f"{prefix} failure_laws must map policy names to built failure laws"
            )
        clean = replace(clean, failure_laws=deepcopy(dict(job.failure_laws)))
        field_name = "model"
        model = _input(job.model, f"{prefix} model", files=True)
        if not isinstance(model, (Path, dict)):
            raise _InputError(f"{prefix} model must be a path or a document")
        clean = replace(clean, model=model)
        for field_name in ("libraries", "results"):
            entries = _input(
                getattr(job, field_name), f"{prefix} {field_name}", files=True
            )
            if not isinstance(entries, list):
                raise _InputError(
                    f"{prefix} {field_name} must be a sequence of documents or paths"
                )
            for index, value in enumerate(entries):
                if not isinstance(value, (Path, dict)):
                    raise _InputError(
                        f"{prefix} {field_name}[{index}] must be a document or a path",
                        (index,),
                    )
                if field_name == "libraries" and isinstance(value, Path) != isinstance(
                    model, Path
                ):
                    raise _InputError(
                        f"{prefix} libraries[{index}] must be the same kind as its model",
                        (index,),
                    )
            clean = replace(clean, **{field_name: tuple(entries)})
    except ValueError as error:
        return clean, _refuse_input(clean, field_name, error)
    return clean, None


def _check_jobs(
    jobs: Iterable[ModelJob],
    *,
    extra_inputs: Iterable[Path] = (),
    locate_source: Callable[[Path], _Location] | None = None,
    output_check: _OutputCheck | None = None,
) -> tuple[list[ModelJob], dict[str, _JobRecord], dict[Path, Exception]]:
    rows = list(jobs)
    if not rows:
        return [], {}, {}
    normalized = []
    refused = {}
    sources: dict[str, tuple[tuple[Path, tuple[str, ...]], ...]] = {}
    inputs = list(extra_inputs)
    for job in rows:
        row = job.row
        sources[row] = tuple(_source_paths(job))
        inputs.extend(path for path, _ in sources[row])
        clean, refusal = _normalize_job(job)
        normalized.append(clean)
        if refusal is not None:
            refused[row] = refusal
    input_errors = _check_paths(
        inputs,
        (job.output for job in rows),
        locate_source=locate_source,
        output_check=output_check,
    )
    for job in normalized:
        if job.row not in refused:
            for path, field_path in sources[job.row]:
                if path in input_errors:
                    refused[job.row] = _refuse_path(
                        job, path, field_path, input_errors[path]
                    )
                    break
    return normalized, refused, input_errors


def _prebuilt(job: ModelJob) -> dict:
    return {
        "status": "completed",
        "source": None,
        "step": None,
        "duration": None,
        "timeout": None,
        "input_files": list(job.build_input_files),
        "steps": list(job.build_steps),
    }


def _seal_time_questions(
    job: ModelJob, record: _JobRecord, solved: _CheckedModel
) -> frozenset[str]:
    from netlab_model import Refused

    from .results import _refusal_issues

    provenance = record["provenance"]
    accepted = set()
    limits = {}
    _, selection = _check_settings(record)
    start = int(job._study is not None)
    sources = solved.model.sources
    names = _source_names(
        sources, provenance["input_files"][start : start + len(sources)]
    )
    for question in record["questions"]:
        name = question["name"]
        pending = solved.time_questions.get(name)
        if pending is None:
            continue
        answer, document = pending
        try:
            try:
                expected, observation, limit = _time_answer(answer, document)
            except (ValueError, TypeError, LookupError) as error:
                raise _time_document_error(name, error) from error
            _check_time_document(answer, observation["document"], selection)
        except Refused as error:
            issues = _located_issues(_refusal_issues(error), names)
            if job._document is not None:
                from .study_file import _locate

                _locate(job._document, job, issues)
            question.update(status="refused", issues=issues)
            continue
        question.update(expected=expected, observation=observation)
        accepted.add(name)
        if limit is not None:
            limits[name] = limit
    if accepted:
        provenance["packages"] = run_packages(built=False, timed=True)
        provenance["time_metrics_version"] = TIME_METRICS_VERSION
    if limits:
        provenance["loads"] = {"questions": limits}
        if not _has_load_series(record["questions"]):
            record["reuse_refusal"] = "load series exceeded their size limit"
    return frozenset(accepted)


def _seal_job(
    job: ModelJob, record: _JobRecord, *, checked: _CheckedModel | None = None
) -> Run:
    global _solved
    if checked is None and _solved is not None and _solved[0] is record:
        _, checked = _solved
        _solved = None
    fresh_time: frozenset[str] = frozenset()
    if checked is not None and checked.time_questions:
        fresh_time = _seal_time_questions(job, record, checked)
    if job.build_steps and "model" in record.get("provenance", {}):
        record["build"] = _prebuilt(job)
    if record["status"] == "completed":
        packages = record["provenance"]["packages"]
        build_packages = record.get("build", {}).get("packages", {})
        conflicts = [
            name
            for name in build_packages.keys() & packages.keys()
            if build_packages[name] != packages[name]
        ]
        reasons = sorted(
            {
                f"{name}: {identity['reuse_refusal']}"
                for stage in (packages, build_packages)
                for name, identity in stage.items()
                if identity.get("reuse_refusal")
            }
        )
        if prior := record.get("reuse_refusal"):
            reasons.append(prior)
        if job.build_steps:
            reasons.append("Prebuilt steps do not record the producer installation")
        if conflicts:
            reasons.append(
                f"build and solve used different installed records: {', '.join(sorted(conflicts))}"
            )
        if reasons:
            record["reuse_refusal"] = "; ".join(reasons)
        packages = {**build_packages, **packages}
        record["provenance"] = {**record["provenance"], "packages": packages}
    return _seal_record(record, checked=checked, fresh_time=fresh_time)


@dataclass(frozen=True, slots=True)
class _RecordFile:
    path: Path
    digest: str
    size: int


@dataclass(frozen=True, slots=True)
class _SealedJob:
    record: _JobRecord
    projection: dict | None = None
    file: _RecordFile | None = None
    readings: _FileReadings | None = None


@dataclass(frozen=True, slots=True)
class _WorkerReadings:
    """What to take from a checked run in the worker that solved it."""

    project_run: Callable[[Run], dict] | None = None
    # The row as the plan has it, its model evidence and the report of the study.
    study: tuple[ModelJob, _ModelEvidence, StudyReport] | None = None
    # The digest of the record file and the report of the study, for the Study page.
    screen: tuple[str, Mapping[str, Any]] | None = None

    def project(self, run: Run) -> dict | None:
        return None if self.project_run is None else self.project_run(run)

    def compare(self, run: Run) -> _FileReadings | None:
        from .study import _read_solved_row

        return None if self.study is None else _read_solved_row(run, *self.study)

    def keep_screen(self, run: Run) -> None:
        if self.screen is not None:
            from .views import screen_cache

            screen_cache.keep_run(run, *self.screen)


@dataclass(frozen=True, slots=True)
class _InvalidPublication:
    message: str


# The record that this process solved, until it is sealed, with the model behind it.
_solved: tuple[_JobRecord, _CheckedModel] | None = None

# The run that this process sealed, until the next task reads its numbers.
_sealed_run: Run | None = None


def _finish_worker_record(
    job: ModelJob, record: _JobRecord, checked: _CheckedModel | None = None
) -> _SealedJob | _InvalidPublication:
    global _sealed_run
    try:
        run = _seal_job(job, record, checked=checked)
    except PublicationError as error:
        return _InvalidPublication(str(error))
    if run.reuse_key is None and "answers_from" in record.get("provenance", {}):
        return _InvalidPublication("The reused answers lost their package evidence")
    _sealed_run = run
    return _SealedJob(record)


def _read_sealed_run(
    readings: _WorkerReadings,
) -> tuple[dict | None, _FileReadings | None]:
    """Take the numbers from the run just sealed, after the time limit of its solve."""
    global _sealed_run
    run, _sealed_run = _sealed_run, None
    assert run is not None
    found = readings.project(run), readings.compare(run)
    readings.keep_screen(run)
    return found


def _record_bytes(record: _JobRecord) -> bytes:
    header_keys = ("schema", "row", "coordinates", "status", "source")
    header = {key: record[key] for key in header_keys if key in record}
    return (
        json.dumps({**header, **record}, allow_nan=False, separators=(",", ":")) + "\n"
    ).encode()


def _stage_record(
    result: _SealedJob, staging: tuple[Path, _OutputParent]
) -> _SealedJob | _InvalidPublication:
    from .inputs import _parent

    record = result.record
    data = _record_bytes(record)
    folder, identity = staging
    path = folder / f"{uuid4().hex}.run.json"
    try:
        with _parent(path, output=True) as (directory, _, tail):
            if len(tail) != 1 or _inode(directory) != identity:
                raise OSError(f"Record staging directory changed: {folder}")
            flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
            with os.fdopen(
                os.open(path.name, flags, 0o600, dir_fd=directory), "wb"
            ) as file:
                file.write(data)
    except (OSError, ValueError) as error:
        return _InvalidPublication(str(error))
    retained = (
        "row",
        "coordinates",
        "study",
        "status",
        "content_sha256",
        "provenance",
        "build",
    )
    return _SealedJob(
        {key: record[key] for key in retained if key in record},
        result.projection,
        _RecordFile(path, _digest(data).removeprefix("sha256:"), len(data)),
        result.readings,
    )


def _with_prepared_model(record: _JobRecord, expected: dict | None) -> None:
    model = record.get("provenance", {}).get("model")
    if (
        model is not None
        and expected is not None
        and {key: value for key, value in model.items() if key != "warnings"}
        != expected
    ):
        raise PublicationError(
            f"Record {record['row']!r} does not match the independently prepared model"
        )
    if model is None and expected is not None and record["status"] != "completed":
        record.setdefault("provenance", {})["model"] = expected


def _solve_and_seal(
    job: ModelJob,
    solve: Callable,
    info: dict | None,
    places: dict | None,
    expected: dict | None,
    source_files: list[dict] | None,
    previous: Path | None = None,
    *,
    row_started: float | None = None,
) -> _SealedJob | _InvalidPublication:
    from .pipeline import _MAPPING_SOURCE, _restore_places

    global _solved
    start = perf_counter() if row_started is None else row_started
    checked = None
    given = (
        {}
        if previous is None or (info is not None and info.get("custom_steps"))
        else {
            "previous": _EarlierRun(
                previous, None if info is None else info["packages"]
            ),
        }
    )
    prepared = expected is not None and source_files is not None
    if expected is not None and source_files is not None:
        name = str(job.model) if isinstance(job.model, Path) else _MAPPING_SOURCE
        model = _checked_model({"model": expected}, job.max_rows, name=name)
        checked = _CheckedModel(expected["document"], job.max_rows, model)
        record = solve(job, checked=checked, source_files=source_files, **given)
    else:
        record = solve(job, **given)
    solved, _solved = _solved, None
    if solved is not None and solved[0] is record:
        checked = solved[1]
    record["duration"] = perf_counter() - start
    placed = [
        *record["issues"],
        *(issue for item in record["questions"] for issue in item["issues"]),
        *(
            {"rule": warning["code"], "places": [warning["place"]]}
            for warning in record.get("provenance", {})
            .get("model", {})
            .get("warnings", ())
        ),
    ]
    if info is not None:
        record["build"] = {**info, "status": "completed"}
        _restore_places(placed, places or {}, generated=prepared)
    if job._document is not None:
        from .study_file import _locate

        _locate(job._document, job, placed)
    try:
        _with_prepared_model(record, expected)
    except PublicationError as error:
        return _InvalidPublication(str(error))
    finished = _finish_worker_record(job, record, checked)
    if isinstance(finished, _InvalidPublication) and "answers_from" in record.get(
        "provenance", {}
    ):
        return _solve_and_seal(job, solve, info, places, expected, source_files)
    return finished


def _publish(
    job: ModelJob,
    result: _JobRecord | _SealedJob,
    *,
    before_replace: Callable[[], None] | None = None,
    target: _AtomicTarget | None = None,
    project_run: Callable[[Run], dict] | None = None,
    publication: bool = False,
) -> Run | _PublishedRow:
    from .results import _PublishedRow

    worker_sealed = isinstance(result, _SealedJob)
    record = result.record if isinstance(result, _SealedJob) else result
    staged = result.file if isinstance(result, _SealedJob) else None
    run = None if worker_sealed else _seal_job(job, record)
    if worker_sealed and (
        record["row"] != job.row
        or not _same_typed(record["coordinates"], dict(job.coordinates))
        or not _same_typed(record.get("study"), job._study)
    ):
        raise PublicationError(
            f"Worker result for row {job.row!r} does not match its row and coordinates"
        )
    digest = record["content_sha256"]

    def verify() -> None:
        if record["status"] == "completed" and (worker_sealed or target is not None):
            if job._inputs is not None:
                job._inputs.verify()
            if worker_sealed:
                provenance = record["provenance"]
                if job._inputs is not None:
                    frozen = job._inputs.files
                    reported = provenance["input_files"] + record.get("build", {}).get(
                        "input_files", []
                    )
                    sources = [
                        {
                            "path": str(path),
                            "kind": "library" if field == "libraries" else field,
                            **({"input": int(index[0])} if field == "results" else {}),
                        }
                        for path, (field, *index) in _source_paths(job)
                        if field != "build_input_files"
                    ]
                    actual_sources = [
                        {key: value for key, value in fact.items() if key != "sha256"}
                        for fact in provenance["input_files"]
                    ]
                    if sources != actual_sources or any(
                        fact not in frozen for fact in reported
                    ):
                        raise PublicationError(
                            f"Worker result for row {job.row!r} has different input files"
                        )
                expected = provenance["packages"]
                build_packages = record.get("build", {}).get("packages", {})
                if any(
                    expected.get(name) != identity
                    for name, identity in build_packages.items()
                ):
                    raise PublicationError(
                        f"Worker result for row {job.row!r} used different build package identities"
                    )
                problems = recheck_run_packages(
                    expected,
                    built=bool(build_packages),
                    timed="time_captures" in provenance,
                )
                if problems:
                    raise PublicationError("; ".join(problems))

    data = _record_bytes(record) if staged is None else b""
    bytes_digest = (
        _digest(data).removeprefix("sha256:") if staged is None else staged.digest
    )

    def write(file: BinaryIO) -> None:
        if staged is None:
            file.write(data)
        else:
            with staged.path.open("rb") as source:
                copyfileobj(source, file, length=1024**2)

    if target is None:

        def check() -> None:
            verify()
            if before_replace is not None:
                before_replace()

        with atomic_path(job.output, before_replace=check) as temporary:
            with temporary.open("wb") as stream:
                write(stream)
    else:
        with target.open(validate=verify, before_replace=before_replace) as file:
            write(file)
    if staged is not None:
        staged.path.unlink()
    if run is not None and not publication:
        return run
    row = _PublishedRow(
        target.path if target is not None else job.output.absolute(),
        job.row,
        record["status"],
        digest,
        bytes_digest,
        len(data) if staged is None else staged.size,
        result.projection if isinstance(result, _SealedJob) else None,
        result.readings if isinstance(result, _SealedJob) else None,
        written_path=job.output.absolute(),
    )
    if row.projection is None and project_run is not None:
        row = replace(row, projection=project_run(row.open() if run is None else run))
    return row


@dataclass(frozen=True)
class _Build:
    function: Callable
    arguments: tuple
    timeout: float | None


@dataclass(frozen=True)
class _WorkerTimeout:
    error: TimeoutError


@dataclass
class _PendingStage:
    job: ModelJob
    build: _Build | None
    info: dict | None
    clock: Path | None
    started: float | None = None
    preparing: bool = False
    sealing: bool = False
    slot: int = 0
    expected: dict | None = None
    sealed: _SealedJob | None = None

    bounds: _Bounds | None = None
    probing: bool = False
    arrived: float | None = None
    paused: float = 0.0

    @property
    def kind(self) -> _Stage:
        return "build" if self.build is not None and self.info is None else "solve"

    def read_start(self) -> float | None:
        if self.clock is None:
            return None
        try:
            timestamp = self.clock.read_bytes()
        except FileNotFoundError:
            return None
        return struct.unpack("d", timestamp)[0] if len(timestamp) == 8 else None


@dataclass
class _Splitting:
    primary: _PendingStage
    probe: _Probe
    parts: dict[int, tuple[_Part, float]]
    joining: bool = False

    def deadline(self) -> float | None:
        limit = self.primary.job.timeout
        assert self.primary.started is not None
        return (
            None
            if limit is None
            else self.primary.started + self.primary.paused + limit
        )

    def completed_prefix(
        self, parts: Mapping[int, tuple[_Part, float]]
    ) -> tuple[tuple[_Part, ...], float] | None:
        ordered = []
        end = 0
        ready = 0.0
        while end in parts:
            part, arrived = parts[end]
            ordered.append(part)
            ready = max(ready, arrived)
            end = part.runs.stop
            if part.runs.refused or end == self.probe.count:
                return tuple(ordered), ready
        return None


class _BatchCancelled(Exception):
    """Cancellation observed by the parent, distinct from a callback exception."""


def _timed(
    function: Callable,
    arguments: tuple,
    clock: Path | None,
    staging: tuple[Path, _OutputParent],
) -> tuple[float, Any, int]:
    if clock is None:
        start = perf_counter()
    else:
        with clock.open("wb", buffering=0) as file:
            start = perf_counter()
            file.write(struct.pack("d", start))
    try:
        value = function(*arguments)
        if isinstance(value, _SealedJob):
            value = _stage_record(value, staging)
        return start, value, peak_memory()
    except TimeoutError as error:
        # A callable's failure must not look like the pool's watchdog.
        return start, _WorkerTimeout(error), peak_memory()


def _prepare_study_model(
    job: ModelJob,
) -> tuple[dict, list[dict] | None] | _SealedJob | _InvalidPublication:
    from netlab_model import view_digest

    start = perf_counter()
    try:
        model, document, files = _prepare_model(job)
        data = document.encode()
        digest = _digest(data)
        if record := _refuse_changed_build(job, digest):
            record["duration"] = perf_counter() - start
            return _finish_worker_record(job, record)
        view = view_digest(model)
        if refusal := _refuse_changed_study_model(
            job, digest, view, perf_counter() - start
        ):
            return _finish_worker_record(job, refusal)
        same_source = (
            isinstance(job.model, Path)
            and len(model.sources) == 1
            and model.sources[0].data == data
        )
        evidence: dict = {
            "document": document,
            "sha256": digest,
            "view_digest": view,
        }
        if job._study is not None:
            from .study_file import _model_report

            evidence["report"] = _model_report(job, model)
        return evidence, files if same_source else None
    except Exception as error:
        return _finish_worker_record(
            job,
            _error(
                job,
                error,
                duration=perf_counter() - start,
                input_changed_is_failure=True,
            ),
        )


def _timed_out(
    job: ModelJob, limit: float, stage: str, duration: float | None
) -> _JobRecord:
    record = _record(job, "timeout", duration=duration if stage == "Row" else None)
    record["issues"] = [
        {
            "rule": "timeout",
            "message": f"{stage} exceeded its {limit:g} s limit",
            "args": {"step": stage, "seconds": limit},
        }
    ]
    return record


def _checked_build(
    job: ModelJob, evidence: dict, duration: float, *, preparing: bool
) -> tuple[ModelJob, dict, dict] | _JobRecord:
    """Check a worker's evidence without changing the plan or the worker result."""
    evidence = evidence.copy()
    text, view = evidence.pop("prepared_model")
    digest = _digest(text.encode())
    if (
        refusal := _refuse_changed_study_model(job, digest, view, duration)
    ) is not None:
        return refusal
    prepared = {"document": text, "sha256": digest, "view_digest": view}
    if preparing and "report" in evidence:
        prepared["report"] = evidence["report"]
    evidence.pop("report", None)
    trace = _check_build_steps(
        evidence["steps"], model_digest=evidence.pop("model_digest"), timed=True
    )
    if trace[0]["input_digest"] != evidence.pop("start_digest"):
        raise ValueError(
            "First build step input digest does not match the starting model"
        )
    assert job._inputs is not None
    expected_files = [
        fact
        for fact in job._inputs.files
        if fact["kind"] in {"recipe", "step"}
        or (fact["kind"] == "model" and fact["path"] == str(job.model))
    ]
    reported_files = evidence["input_files"]
    if len(reported_files) != len(expected_files) or any(
        fact not in reported_files for fact in expected_files
    ):
        raise PublicationError(
            f"Worker build for row {job.row!r} has different input files"
        )
    planned = replace(
        job,
        model={},
        recipe=(),
        build_steps=tuple(deepcopy(trace)),
        build_input_files=tuple(deepcopy(reported_files)),
    )
    return planned, prepared, evidence


_MEMORY_CHECK_SECONDS = 0.5


def _execute_jobs(
    ready: list[ModelJob],
    limits: Limits,
    builds: Mapping[str, _Build],
    plan: dict[str, ModelJob],
    preparation: _Preparation | None,
    *,
    publish: Callable[
        [ModelJob, _JobRecord | _SealedJob, Callable[[JobEvent], None]], None
    ],
    emit: Callable[[JobEvent], None],
    check_cancelled: Callable[[], None],
    watch_starts: bool,
    poll_cancel: bool,
    project_run: Callable[[Run], dict] | None,
    keep_screens: bool,
    previous: Mapping[str, Path],
    targets: Mapping[str, _AtomicTarget],
) -> None:
    from pebble import ProcessExpired

    from ._time_ranges import (
        _can_split,
        _finish_time,
        _Part,
        _Probe,
        _probe_time,
        _time_range,
    )
    from .inputs import _init_input_staging
    from .pipeline import _shared_prefixes
    from .plan import (
        _evidence,
        _forget_model,
        _planned_row,
        _read_report,
        _remember_model,
    )

    pairs = None
    if (
        preparation is not None
        and {"metrics", "shared_through"} <= preparation.report.keys()
        and all(j._study is not None for j in ready)
    ):
        from .study_file import _FilePairs

        pairs = _FilePairs(preparation.report)

    submitted = {} if preparation is None else {j.row: j for j in preparation.submitted}

    def worker_readings(stage: _PendingStage) -> _WorkerReadings:
        """Ask for the numbers of a comparison once the model has named its questions."""
        row = stage.job.row
        if (
            preparation is None
            or stage.preparing
            or "metrics" not in preparation.report
        ):
            return _WorkerReadings(project_run)
        stored = preparation.rows[row]
        planned, _ = _planned_row(submitted[row], stored, plan[row])
        report = _read_report(deepcopy(preparation.report))
        return _WorkerReadings(project_run, (planned, _evidence(stored), report))

    row_limits = limits.at_most(min(limits.most, len(ready)))
    range_processors = limits.processors - (
        limits.memory is not None and len(ready) == 1
    )

    shared = _shared_prefixes(ready, builds)
    waiting = {job.row: job for job in ready}
    submissions = waiting.copy()
    planned = dict(plan)
    # The shared recipe steps whose model each process keeps for a waiting row.
    held: dict[int, frozenset[str]] = {}
    # A row builds and solves in one process, and each process has one row.
    slots: dict[int, TaskQueue] = {}
    slot_numbers = count()
    busy: dict[int, int] = {}  # the threads in each process
    solved = peak = 0
    splitting: dict[str, _Splitting] = {}
    pending: dict[Future, _PendingStage] = {}
    done: SimpleQueue[tuple[Future, float]] = SimpleQueue()

    def notify(event: JobEvent, stage: _PendingStage | None = None) -> None:
        """Credit time when a callback holds up a ready continuation."""
        began = perf_counter()
        emit(event)
        ended = perf_counter()
        probes = [task for task in pending.values() if task.probing]
        if (
            stage is not None
            and stage.probing
            and not any(task is stage for task in probes)
        ):
            probes.append(stage)
        for task in probes:
            if task.arrived is not None:
                task.paused += max(0.0, ended - max(began, task.arrived))
        for row, progress in splitting.items():
            if progress.joining:
                continue
            parts = progress.parts.copy()
            ready_at = None
            for future, task in pending.items():
                arrived = task.arrived
                if task.job.row != row or task.bounds is None or arrived is None:
                    continue
                if not future.cancelled() and future.exception() is None:
                    _, result, _ = future.result()
                    if (
                        isinstance(result, _Part)
                        and (result.runs.start, result.runs.stop) == task.bounds
                    ):
                        parts[task.bounds[0]] = result, arrived
                        continue
                ready_at = arrived if ready_at is None else min(ready_at, arrived)
            prefix = progress.completed_prefix(parts)
            if prefix is not None:
                ready_at = prefix[1] if ready_at is None else min(ready_at, prefix[1])
            if ready_at is not None:
                progress.primary.paused += max(0.0, ended - max(began, ready_at))

    with (
        TemporaryDirectory(prefix="netlab-stage-") as staging,
        ExitStack() as spools,
        ExitStack() as workers,
    ):
        clock_root = Path(staging).resolve()
        staging_dirs: dict[
            Path, tuple[tuple[Path, _OutputParent], ExitStack, set[str]]
        ] = {}
        staging_parents: dict[str, Path] = {}
        clock_index = 0

        def close_remaining_spools() -> None:
            # The worker queues have stopped before this cleanup runs.
            with ExitStack() as remaining:
                for _, owned, _ in staging_dirs.values():
                    remaining.callback(owned.close)

        spools.callback(close_remaining_spools)

        def record_staging(job: ModelJob) -> tuple[Path, _OutputParent]:
            row = job.row
            if row in staging_parents:
                return staging_dirs[staging_parents[row]][0]
            target = targets.get(row)
            parent = target.path.parent if target else job.output.parent.resolve()
            if clock_root.parent.parent == parent and target is not None:
                # The UI supervisor owns this entire tree, including on forced stop.
                status = clock_root.stat()
                return clock_root, (status.st_dev, status.st_ino)
            if parent not in staging_dirs:
                if target is None:
                    target = _AtomicTarget.capture(parent / f".spool-{uuid4().hex}")
                with ExitStack() as owned:
                    identity = owned.enter_context(target.spool())
                    staging_dirs[parent] = identity, owned.pop_all(), set()
            identity, _, rows = staging_dirs[parent]
            rows.add(row)
            staging_parents[row] = parent
            return identity

        def release_staging(row: str) -> None:
            parent = staging_parents.pop(row, None)
            if parent is not None:
                _, owned, rows = staging_dirs[parent]
                rows.remove(row)
                if not rows:
                    del staging_dirs[parent]
                    owned.close()

        def start_stage(
            function: Callable,
            arguments: tuple,
            limit: float | None,
            stage: _PendingStage,
        ) -> None:
            check_cancelled()
            stage.arrived = None
            future = slots[stage.slot].submit(
                _timed,
                function,
                arguments,
                None if stage.sealing else stage.clock,
                record_staging(stage.job),
                timeout=limit,
            )
            pending[future] = stage

            def receive(completed: Future) -> None:
                stage.arrived = arrived = perf_counter()
                done.put((completed, arrived))

            future.add_done_callback(receive)

        def submit(
            job: ModelJob,
            slot: int,
            build: _Build | None = None,
            info: dict | None = None,
            places: dict | None = None,
            expected: dict | None = None,
            source_files: list[dict] | None = None,
        ) -> None:
            nonlocal clock_index
            check_cancelled()
            building = build is not None and info is None
            preparing = preparation is not None and not building and expected is None
            probe = (
                not waiting
                and build is None
                and not preparing
                and expected is None
                and job.row not in previous
                and limits._time_ranges
                and limits.most > 1
                and limits.processors > 1
                and _can_split(job)
            )
            serial_workers = job.workers
            if plan[job.row].workers is None:
                others = sum(busy.values()) - busy[slot]
                serial_workers = limits.threads(row_limits.tasks(solved, peak), others)
                threads = (
                    max(1, (range_processors - others) // limits.tasks(solved, peak))
                    if probe
                    else serial_workers
                )
                job = replace(job, workers=threads)
            assert job.workers is not None
            busy[slot] = 1 if building or preparing else job.workers
            if build is not None and building:
                function, arguments, limit = (
                    build.function,
                    (
                        job,
                        *build.arguments,
                        *(((shared.get(job.row, {}), held[slot]),) if shared else ()),
                    ),
                    build.timeout,
                )
            elif preparing:
                function, arguments, limit = _prepare_study_model, (job,), job.timeout
            elif probe:
                function, arguments, limit = (
                    _probe_time,
                    (job, uuid4().hex, serial_workers),
                    job.timeout,
                )
            else:
                function, arguments, limit = (
                    _solve_and_seal,
                    (
                        job,
                        _run_job,
                        info,
                        places,
                        expected,
                        source_files,
                        previous.get(job.row),
                    ),
                    job.timeout,
                )
            clock = None
            if not preparing and (building or watch_starts):
                clock = Path(staging) / str(clock_index)
                clock_index += 1
            stage = _PendingStage(
                job,
                build,
                info,
                clock,
                preparing=preparing,
                slot=slot,
                expected=expected,
                probing=probe,
            )
            start_stage(function, arguments, limit, stage)

        def new_slot() -> int:
            slot = next(slot_numbers)
            slots[slot] = workers.enter_context(
                TaskQueue(initializer=_init_input_staging, initargs=(staging,))
            )
            held[slot] = frozenset()
            return slot

        def free_slot(slot: int) -> None:
            del busy[slot]
            start_rows(slot)

        def start_rows(free: int | None = None) -> None:
            """Start the rows that the limits allow, first in the free process."""
            while waiting and len(busy) < row_limits.tasks(solved, peak):
                if limits.memory is not None and sum(busy.values()) >= (
                    limits.processors
                ):
                    break
                if limits.memory is not None and busy:
                    # Look once more, since the last look can be long ago.
                    spare = available_memory()
                    if spare is None or spare < 0:
                        break
                if free is None:
                    slot = new_slot()
                else:
                    slot, free = free, None
                busy[slot] = 1
                start_next(slot)
            if free is not None:
                # An idle process would keep the memory of its last row.
                del held[free]
                slots.pop(free).close()

        def start_next(slot: int) -> None:
            """Give a free process the waiting row that repeats the fewest steps."""
            others = frozenset().union(
                *(keys for other, keys in held.items() if other != slot)
            )

            def reach(row: str, keys: frozenset[str]) -> int:
                steps = shared.get(row, {}).items()
                return max((index for index, key in steps if key in keys), default=0)

            # Prefer steps that this process has done, then those that no other has.
            row = (
                max(
                    waiting,
                    key=lambda row: (reach(row, held[slot]), -reach(row, others)),
                )
                if shared
                else next(iter(waiting))
            )
            job = waiting.pop(row)
            needed = {key for name in waiting for key in shared.get(name, {}).values()}
            held[slot] = held[slot].union(shared.get(row, {}).values()) & needed
            submit(job, slot, builds.get(row))

        def notice_start(stage: _PendingStage) -> None:
            if stage.started is None and (start := stage.read_start()) is not None:
                stage.started = start
                notify(JobEvent("started", stage.job.row, stage.kind, None), stage)
                check_cancelled()

        def finish_build(
            stage: _PendingStage,
            value: object,
            reason: _JobRecord | None,
            duration: float,
        ) -> _JobRecord | None:
            job, build = stage.job, stage.build
            assert build is not None
            metadata = {
                "duration": duration,
                "timeout": build.timeout,
                "source": str(job.model) if isinstance(job.model, Path) else None,
                "step": None,
            }
            if reason is None:
                if not isinstance(value, tuple) or len(value) != 5:
                    raise ValueError(f"Malformed build result for row {job.row!r}")
                document, reason, metadata["step"], places, evidence = value
                if reason is not None:
                    metadata.update(evidence)
                else:
                    checked = _checked_build(
                        job, evidence, duration, preparing=preparation is not None
                    )
                    if isinstance(checked, dict):
                        reason = checked
                    else:
                        planned, prepared, evidence = checked
                        plan[job.row] = replace(planned, workers=plan[job.row].workers)
                        if preparation is not None:
                            _remember_model(preparation, job, prepared)
                        emit(JobEvent("finished", job.row, "build", "completed"))
                        if pairs is not None:
                            from .study import _trace_from_steps

                            pairs.check(job, _trace_from_steps(evidence["steps"]))
                        submit(
                            replace(job, model=document),
                            stage.slot,
                            build,
                            {**metadata, **evidence},
                            places,
                            prepared,
                            [],
                        )
                        return None
            reason["build"] = {**metadata, "status": reason["status"]}
            return reason

        def read_numbers(stage: _PendingStage, sealed: _SealedJob) -> None:
            readings = worker_readings(stage)
            if keep_screens and sealed.file is not None:
                report = {} if preparation is None else preparation.report
                readings = replace(readings, screen=(sealed.file.digest, report))
            start_stage(
                _read_sealed_run,
                (readings,),
                None,
                replace(stage, sealing=True, sealed=sealed),
            )

        def finish_parts(
            progress: _Splitting, ordered: tuple[_Part, ...]
        ) -> _JobRecord | None:
            stage = progress.primary
            discard_parts(progress)
            deadline = progress.deadline()
            if deadline is not None and perf_counter() >= deadline:
                del splitting[stage.job.row]
                assert stage.job.timeout is not None
                return _timed_out(stage.job, stage.job.timeout, "Row", None)
            assert stage.started is not None
            progress.joining = True
            # The parent owns the deadline throughout the transfer and assembly,
            # including the wait for the worker to acknowledge the arguments.
            start_stage(
                _finish_time,
                (
                    stage.job,
                    progress.probe.first.attempt,
                    ordered,
                    stage.started,
                    *((stage.paused,) if stage.paused else ()),
                ),
                None,
                stage,
            )
            return None

        def start_parts(
            stage: _PendingStage, probe: _Probe, arrived: float
        ) -> _JobRecord | None:
            stage = replace(stage, clock=None, probing=False, arrived=None)
            progress = splitting[stage.job.row] = _Splitting(
                stage, probe, {0: (probe.first, arrived)}
            )
            if probe.first.runs.refused:
                return finish_parts(progress, (probe.first,))
            available = (
                0
                if waiting
                else min(
                    limits.tasks(solved, peak) - len(busy),
                    range_processors - sum(busy.values()),
                )
            )
            if available > 0 and limits.memory is not None:
                spare = available_memory()
                if spare is None or spare < 0:
                    available = 0
            bounds = probe.remaining(1 + max(0, available))
            deadline = progress.deadline()
            if deadline is not None and perf_counter() >= deadline:
                del splitting[stage.job.row]
                assert stage.job.timeout is not None
                return _timed_out(stage.job, stage.job.timeout, "Row", None)
            if not bounds:
                return finish_parts(progress, (probe.first,))
            for i, part in enumerate(bounds):
                slot = stage.slot if i == 0 else new_slot()
                if i != 0:
                    busy[slot] = 1
                start_stage(
                    _time_range,
                    (
                        stage.job if i == 0 else replace(stage.job, workers=1),
                        probe.first.attempt,
                        None if i == 0 else probe.source_bytes,
                        probe.count,
                        part,
                    ),
                    None,
                    replace(stage, slot=slot, bounds=part),
                )
            return None

        def discard_parts(progress: _Splitting) -> None:
            row = progress.primary.job.row
            for future, task in tuple(pending.items()):
                if task.job.row == row and (
                    task.bounds is not None or progress.joining
                ):
                    del pending[future]
                    slots.pop(task.slot).kill()
                    if task.slot == progress.primary.slot:
                        slots[task.slot] = workers.enter_context(
                            TaskQueue(
                                initializer=_init_input_staging, initargs=(staging,)
                            )
                        )
                    else:
                        del held[task.slot], busy[task.slot]
            start_rows()

        def react_to_part(
            stage: _PendingStage, future: Future, arrived: float
        ) -> tuple[_PendingStage, _JobRecord] | None:
            progress = splitting[stage.job.row]
            primary = progress.primary
            failure = None
            part = None
            deadline = progress.deadline()
            try:
                if deadline is not None and arrived > deadline:
                    assert stage.job.timeout is not None
                    failure = _timed_out(stage.job, stage.job.timeout, "Row", None)
                else:
                    _, part, _ = future.result()
                    if isinstance(part, _WorkerTimeout):
                        failure = _error(stage.job, part.error)
                    else:
                        if not isinstance(part, _Part) or stage.bounds is None:
                            raise PublicationError(
                                "Malformed time run range from worker"
                            )
                        part.check(progress.probe.first.attempt, stage.bounds)
            except Exception as error:
                failure = _error(stage.job, error)
            if failure is not None:
                del splitting[stage.job.row]
                discard_parts(progress)
            elif isinstance(part, _Part):
                assert stage.bounds is not None
                progress.parts[stage.bounds[0]] = part, arrived
                prefix = progress.completed_prefix(progress.parts)
                if prefix is not None:
                    failure = finish_parts(progress, prefix[0])
            if stage.slot != primary.slot:
                free_slot(stage.slot)
            if failure is not None:
                notify(
                    JobEvent(
                        "finished", primary.job.row, primary.kind, failure["status"]
                    )
                )
                return primary, failure
            return None

        def finish_stage(
            stage: _PendingStage, future: Future, arrived: float
        ) -> _JobRecord | _SealedJob | None:
            """Return the row to publish, or submit its next stage."""
            if stage.sealed is not None:
                try:
                    _, (projection, numbers), _ = future.result()
                except Exception:
                    # The row is solved. Its numbers are read from its file instead.
                    return stage.sealed
                return replace(stage.sealed, projection=projection, readings=numbers)
            if (
                stage.expected is not None
                and not future.cancelled()
                and isinstance(error := future.exception(), ProcessExpired)
            ):
                if not stage.sealing:
                    notice_start(stage)
                    if stage.clock is not None:
                        stage.clock.unlink(missing_ok=True)
                    if stage.started is not None:
                        notify(
                            JobEvent("finished", stage.job.row, stage.kind, "failed")
                        )
                check_cancelled()
                if preparation is not None:
                    _forget_model(preparation, stage.job.row)
                if stage.info is not None:
                    job = plan[stage.job.row]
                    plan[job.row] = replace(job, build_steps=(), build_input_files=())
                return _error(stage.job, error)
            if stage.sealing:
                try:
                    _, sealed, _ = future.result()
                except MemoryError as error:
                    reason = _error(stage.job, error)
                    _with_prepared_model(reason, stage.expected)
                    if stage.info is not None:
                        reason["build"] = {**stage.info, "status": "completed"}
                    return reason
                if isinstance(sealed, _InvalidPublication):
                    raise PublicationError(sealed.message)
                read_numbers(stage, sealed)
                return None
            notice_start(stage)
            if stage.clock is not None:
                stage.clock.unlink(missing_ok=True)
            job, build, info = stage.job, stage.build, stage.info
            building = stage.kind == "build"
            limit = build.timeout if building and build is not None else job.timeout
            start = stage.started
            reason = None
            value = None
            try:
                task_start, value, _ = future.result()
                if start is None:
                    start = task_start
            except TimeoutError:
                assert limit is not None
                reason = _timed_out(job, limit, "Build" if building else "Row", None)
            except Exception as error:
                reason = _error(job, error)

            duration = (
                None
                if start is None
                else arrived - start - (0.0 if stage.probing else stage.paused)
            )
            if (
                reason is None
                and limit is not None
                and duration is not None
                and duration > limit
            ):
                reason = _timed_out(
                    job, limit, "Build" if building else "Row", duration
                )
            if reason is None and isinstance(value, _WorkerTimeout):
                reason = _error(job, value.error)

            if reason is None and isinstance(value, _Probe):
                stage.started = start
                reason = start_parts(stage, value, arrived)
                if reason is None:
                    return None

            if stage.preparing and reason is None and isinstance(value, tuple):
                assert preparation is not None
                expected, source_files = value
                _remember_model(preparation, job, expected)
                submit(job, stage.slot, expected=expected, source_files=source_files)
                return None

            if building:
                reason = finish_build(stage, value, reason, duration or 0.0)
                if reason is None:
                    return None
            elif reason is None:
                if isinstance(value, _InvalidPublication):
                    raise PublicationError(value.message)
                if not isinstance(value, _SealedJob):
                    raise PublicationError(
                        f"Malformed worker result for row {job.row!r}"
                    )
                reason = value.record
                if info is not None and not _same_typed(
                    reason.get("build"), {**info, "status": "completed"}
                ):
                    raise PublicationError(
                        f"Worker solve for row {job.row!r} has different build evidence"
                    )
            elif info is not None:
                reason["build"] = {**info, "status": "completed"}
            if start is not None and not stage.preparing:
                notify(JobEvent("finished", job.row, stage.kind, reason["status"]))
            check_cancelled()
            if isinstance(value, _SealedJob) and reason is value.record:
                read_numbers(stage, value)
                return None
            if stage.expected is not None:
                _with_prepared_model(reason, stage.expected)
                start_stage(
                    _finish_worker_record,
                    (job, reason),
                    None,
                    replace(stage, sealing=True),
                )
                return None
            return reason

        def put_back_last_row() -> None:
            """Stop the row that started last and let it start again later."""
            nonlocal limits, row_limits
            primary: dict[int, tuple[_PendingStage, Future | None]] = {
                stage.slot: (stage, future)
                for future, stage in pending.items()
                if stage.bounds is None
            }
            for progress in splitting.values():
                primary.setdefault(progress.primary.slot, (progress.primary, None))
            slot = next(slot for slot in reversed(busy) if slot in primary)
            stage, future = primary[slot]
            if future is not None and future.done():
                return
            row = stage.job.row
            splitting.pop(row, None)
            stopped = {slot}
            for other, task in tuple(pending.items()):
                if task.job.row == row:
                    del pending[other]
                    stopped.add(task.slot)
            for stopped_slot in stopped:
                del busy[stopped_slot], held[stopped_slot]
                slots.pop(stopped_slot).kill()
            limits = limits.at_most(max(1, len(busy)))
            row_limits = limits.at_most(min(limits.most, len(ready)))
            if stage.clock is not None:
                stage.clock.unlink(missing_ok=True)
            if stage.sealed is not None:
                # The row is solved. Its numbers are read from its file instead.
                publish(stage.job, stage.sealed, notify)
            else:
                if preparation is not None:
                    _forget_model(preparation, row)
                plan[row] = planned[row]
                waiting[row] = submissions[row]
                notify(JobEvent("queued", row, None, None))
            release_staging(row)
            start_rows()

        def expire_splits() -> None:
            for progress in tuple(splitting.values()):
                deadline = progress.deadline()
                if deadline is None or perf_counter() < deadline:
                    continue
                stage = progress.primary
                if any(
                    task.job.row == stage.job.row
                    and task.arrived is not None
                    and task.arrived <= deadline
                    for task in pending.values()
                ):
                    continue
                assert stage.job.timeout is not None
                result = _timed_out(stage.job, stage.job.timeout, "Row", None)
                del splitting[stage.job.row]
                discard_parts(progress)
                notify(
                    JobEvent("finished", stage.job.row, stage.kind, result["status"])
                )
                publish(stage.job, result, notify)
                release_staging(stage.job.row)
                free_slot(stage.slot)

        start_rows()
        looked = perf_counter()
        while pending:
            check_cancelled()
            expire_splits()
            if not pending:
                break
            room = bool(waiting) and len(busy) < limits.tasks(solved, peak)
            guarded = limits.memory is not None and (room or len(busy) > 1)
            if guarded and perf_counter() - looked >= _MEMORY_CHECK_SECONDS:
                looked = perf_counter()
                spare = available_memory()
                if spare is not None and spare < 0 and len(busy) > 1:
                    put_back_last_row()
                elif room:
                    start_rows()
            if watch_starts:
                for stage in pending.values():
                    notice_start(stage)
            expire_splits()
            if not pending:
                break
            try:
                wait = _MEMORY_CHECK_SECONDS if guarded else None
                future, arrived = done.get(
                    timeout=0.05 if watch_starts or poll_cancel or splitting else wait
                )
            except Empty:
                continue
            check_cancelled()
            if (stage := pending.pop(future, None)) is None:
                continue  # A stopped worker can still report its cancellation.
            if not future.cancelled() and future.exception() is None:
                _, value, memory = future.result()
                peak = max(peak, memory)
                solved += not (
                    stage.kind == "build"
                    or stage.preparing
                    or stage.sealing
                    or stage.bounds is not None
                    or isinstance(value, _Probe)
                )
            if stage.bounds is not None:
                finished = react_to_part(stage, future, arrived)
                if finished is None:
                    continue
                stage, result = finished
            else:
                if stage.job.row in splitting:
                    del splitting[stage.job.row]
                result = finish_stage(stage, future, arrived)
            if result is not None:
                publish(stage.job, result, notify)
                release_staging(stage.job.row)
                free_slot(stage.slot)


def _run_jobs(
    jobs: list[ModelJob],
    limits: Limits,
    builds: Mapping[str, _Build],
    refused: Mapping[str, _JobRecord],
    *,
    submitted: list[ModelJob],
    build_timeout: float | None,
    report: StudyReport | None,
    on_event: Callable[[JobEvent], None] | None,
    project_run: Callable[[Run], dict] | None,
    keep_screens: bool,
    cancel: Event | None,
    targets: Mapping[str, _AtomicTarget],
    previous: Mapping[str, Path],
    plan_file: _PlanFile | None,
) -> Batch:
    from .plan import _bind_study, _finish_study, _prepare_study, _require_model
    from .results import Batch, _PublishedRow
    from .run_record import _model_text, _source_header

    records: dict[str, Run | _PublishedRow] = {}
    preparation = (
        _prepare_study(
            submitted,
            jobs,
            report=report,
            build_timeout=build_timeout,
            refused=refused,
        )
        if report is not None
        else None
    )
    plan = {
        job.row: _bind_study(job) if preparation is not None else job for job in jobs
    }

    def emit(event: JobEvent) -> None:
        if on_event is not None:
            on_event(event)

    def check_cancelled() -> None:
        if cancel is not None and cancel.is_set() and len(records) < len(jobs):
            raise _BatchCancelled

    # A plan that cannot be written is an error of the finished study.
    kept = preparation is not None and not preparation.unrepresentable
    receipts: dict[str, str] = {}
    published_sources: dict[str, dict] = {}
    sources: dict[tuple[str, str], dict] = {}
    unsaved = False

    def study_so_far() -> StudyPlan:
        assert preparation is not None
        return _finish_study(
            preparation,
            tuple(plan.values()),
            receipts,
            published_sources,
            {name for name, result in records.items() if result.status == "refused"},
        )

    def save_plan() -> None:
        nonlocal unsaved
        if plan_file and kept and unsaved:
            plan_file.write(study_so_far())
            unsaved = False

    def publish(
        job: ModelJob,
        record: _JobRecord | _SealedJob,
        notify: Callable[[JobEvent], None] = emit,
    ) -> None:
        nonlocal unsaved
        check_cancelled()
        target = targets.get(job.row)
        if preparation is not None:
            _require_model(
                preparation,
                job.row,
                record.record if isinstance(record, _SealedJob) else record,
            )
        if plan_file and kept and not records:
            plan_file.declare(study_so_far())
        run = _publish(
            job,
            record,
            before_replace=check_cancelled,
            target=target,
            publication=True,
            project_run=project_run,
        )
        assert isinstance(run, _PublishedRow)
        records[job.row] = run
        if preparation is not None:
            receipts[job.row] = run.content_sha256
            if job._study is None:
                saved = record.record if isinstance(record, _SealedJob) else record
                provenance = saved.get("provenance", {})
                source = _source_header(provenance)
                if source is not None and (text := _model_text(provenance)) is not None:
                    key = source["name"], source["sha256"]
                    published_sources[job.row] = sources.setdefault(
                        key,
                        {
                            "kind": "model",
                            "path": key[0],
                            "sha256": key[1],
                            "text": text,
                        },
                    )
            unsaved = True
            if len(receipts) < len(jobs) and plan_file and plan_file.due:
                save_plan()
        notify(
            JobEvent(
                "published",
                job.row,
                None,
                run.status,
                run.content_sha256,
                run.file_sha256,
                run.file_size,
                run.projection,
                None if preparation is None else preparation.report,
            )
        )

    try:
        for job in jobs:
            emit(JobEvent("queued", job.row, None, None))
        check_cancelled()
        ready = []
        for job in plan.values():
            if job.row in refused:
                publish(job, refused[job.row], emit)
            else:
                ready.append(job)
        if ready:
            _execute_jobs(
                ready,
                limits,
                builds,
                plan,
                preparation,
                publish=publish,
                emit=emit,
                check_cancelled=check_cancelled,
                watch_starts=on_event is not None,
                project_run=project_run,
                keep_screens=keep_screens,
                poll_cancel=cancel is not None,
                previous=previous,
                targets=targets,
            )
    except _BatchCancelled:
        save_plan()
        for job in jobs:
            if job.row not in records:
                emit(JobEvent("cancelled", job.row, None, None))
        raise CancelledError from None
    except BaseException:
        save_plan()
        raise

    effective = tuple(plan.values())
    study = None if preparation is None else study_so_far()
    if plan_file is not None and study is not None:
        plan_file.write(study)
    generated = frozenset(
        job.row for job in jobs if job.row in builds and plan[job.row].build_steps
    )
    return Batch(
        records,
        effective,
        study=study,
        plan_sha256=None if plan_file is None else plan_file.sha256,
        generated=generated,
    )


def run_jobs(
    jobs: Iterable[ModelJob],
    *,
    processes: int | Limits = 1,
    steps: Mapping[str, Step] | None = None,
    build_timeout: float | None = None,
    on_event: Callable[[JobEvent], None] | None = None,
    project_run: Callable[[Run], dict] | None = None,
    keep_screens: bool = False,
    cancel: Event | None = None,
    report: StudyReport | None = None,
    inputs: Collection[Path] | Mapping[Path, str] | None = None,
    output_parent: _OutputParent | None = None,
    input_max_bytes: int | None = None,
    overwrite: bool = False,
    previous: Mapping[str, Path] | None = None,
    plan_path: str | Path | None = None,
) -> Batch:
    """Run independent rows in worker processes and publish each one when it is done.

    ``previous`` maps row names to earlier run records. NetLab prepares the model
    again and may reuse the checked answers if only component prices or power
    changed and all the build and solve packages match. Ineligible records
    cause an ordinary solve.

    A record is committed atomically. By default its path must be unused, also at
    the moment of the commit; ``overwrite=True`` replaces an existing file.
    ``output_parent`` is the (device, inode) that the directory of every record
    must have, and ``input_max_bytes`` limits each read of a file in ``inputs``.

    The ``timeout`` of a job limits its solve and ``build_timeout`` each build, from
    the start in the worker until the result is received. Setting ``cancel`` stops
    the work that is left and keeps the published records. If any row is then
    unpublished, ``concurrent.futures.CancelledError`` is raised.

    With ``plan_path`` the plan of a declared study is saved there before the first
    record, and replaced as a whole while rows are published. An interrupted batch so
    leaves a plan with the receipts of the rows that it published. The batch has the
    digest of the finished plan as ``plan_sha256``. With ``overwrite=True`` the new plan
    replaces the old one first, and the records of the old study no longer count.

    With the limits of ``shared_limits`` a row can be stopped when free memory runs
    out. Its time ranges stop with it. The row goes back into the queue and starts
    again with a lower limit on workers.

    ``on_event`` is called on the thread of the caller. ``project_run`` can take a
    few values from each checked ``Run``; it has to be picklable and its time does not
    count for the ``timeout`` of the job. If it raises an error, the batch ends. The ``published``
    event of the row then has its result, beside the digest of the file. With
    ``report`` this event also has the report of the study as the plan will have it,
    with the questions that the model of the row names for its metrics.

    With ``keep_screens`` the worker of a row also stores what the Study page of the
    workspace and the first page of the record show, so that they do not wait for the file.
    """
    from .pipeline import _prepare_jobs, _validate_steps

    if isinstance(processes, Limits):
        limits = processes
    elif type(processes) is not int or processes < 1:
        raise ValueError("processes must be a positive integer or Limits")
    else:
        limits = fixed_limits(processes)
    limit = _limit(build_timeout, "Build timeout")
    if on_event is not None and not callable(on_event):
        raise ValueError("on_event must be callable or None")
    if project_run is not None and not callable(project_run):
        raise ValueError("project_run must be callable or None")
    if cancel is not None and not isinstance(cancel, Event):
        raise ValueError("cancel must be a threading.Event or None")
    if previous is not None and (
        not isinstance(previous, Mapping)
        or not all(
            isinstance(row, str) and isinstance(path, Path)
            for row, path in previous.items()
        )
    ):
        raise ValueError("previous must map row names to paths of run records")
    earlier = (
        {}
        if previous is None
        else {row: path.absolute() for row, path in previous.items()}
    )
    _validate_steps(steps)
    _validate_output_parent(output_parent)
    _validate_overwrite(overwrite)
    if not isinstance(jobs, Iterable) or isinstance(jobs, (str, bytes, Mapping)):
        raise ValueError("jobs must be an iterable of ModelJob values")
    rows = list(jobs)
    if not all(
        isinstance(job, ModelJob) and isinstance(job.output, Path) for job in rows
    ):
        raise ValueError("jobs must contain ModelJob values with output paths")
    keys = set()
    normalized_rows = []
    for job in rows:
        row = _input(job.row, "Row name")
        if type(row) is not str or not row.strip() or row in keys:
            raise ValueError(f"Empty or duplicate row name: {row!r}")
        keys.add(row)
        if (
            job._inputs is not None
            and job._inputs.recipe_source is not None
            and job.model == {}
            and not job.recipe
            and job.build_steps
        ):
            model, recipe = job._inputs.recipe_source
            job = replace(
                job, model=model, recipe=recipe, build_steps=(), build_input_files=()
            )
        normalized_rows.append(replace(job, row=row))
    restricted = inputs is not None or output_parent is not None
    output_check = (
        _OutputCheck(output_parent, overwrite, restricted)
        if restricted or not overwrite
        else None
    )
    plan_file = None
    if plan_path is not None:
        from .plan import _PlanFile

        plan_file = _PlanFile(
            Path(plan_path) if restricted else _resolved_output(Path(plan_path)),
            output_parent=output_parent,
            overwrite=overwrite,
        )
    prior_submission = any(job._inputs is not None for job in normalized_rows)
    normalized, builds, refused = _prepare_jobs(
        normalized_rows,
        steps,
        limit,
        inputs=inputs,
        input_max_bytes=input_max_bytes,
        output_check=output_check,
    )
    normalized_rows = [
        effective
        if isinstance(job.recipe, Path) and effective._study is not None
        else job
        for job, effective in zip(normalized_rows, normalized, strict=True)
    ]
    if report is None and normalized_rows and not prior_submission:
        first = normalized_rows[0]._study
        if (
            first is not None
            and normalized_rows[0]._declares_study()
            and all(
                j._study is not None
                and _same_typed(j._study["settings"], first["settings"])
                and j._study_fact() == normalized_rows[0]._study_fact()
                for j in normalized_rows
            )
        ):
            from .plan import _read_report

            report = _read_report(first["settings"])
    targets = (
        {job.row: output_check.targets[job.output] for job in normalized}
        if output_check is not None
        else {}
    )
    return _run_jobs(
        normalized,
        limits,
        builds,
        refused,
        submitted=normalized_rows,
        build_timeout=limit,
        report=report,
        on_event=on_event,
        project_run=project_run,
        keep_screens=keep_screens,
        cancel=cancel,
        targets=targets,
        previous=earlier,
        plan_file=plan_file,
    )
