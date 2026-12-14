"""Run independent model rows in spawned processes and publish complete records."""

from __future__ import annotations

import json
import math
import os
import stat
import struct
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import Future
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass, field, fields, is_dataclass, replace
from enum import Enum
from fractions import Fraction
from pathlib import Path
from queue import SimpleQueue
from sys import float_info
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import TYPE_CHECKING, Any, cast

from numpy import floating, generic, ndarray

from .artifacts import atomic_path, fingerprint, recheck_run_packages, run_packages
from .failure_law import DesignFailurePolicy, _resolved_law
from .metrics.time import TIME_METRICS_VERSION, _study_metrics
from .run_record import (
    OUTPUTS,
    _check_build_inputs,
    _check_build_steps,
    _digest,
    _file_inputs,
    _seal_record,
    _time_captures,
)
from .simulation import _run_questions
from .tasks import TaskQueue

if TYPE_CHECKING:
    from netlab_model import Answer, Model, Refusal, Refused, Results, Table, TimeStudy
    from netlab_sim.frontend import Outputs as TimeOutputs
    from netlab_topogen import Step
    from ngraph import Outputs

    from .results import Batch, Run

Document = Mapping[str, object]
ModelInput = Document | Path
_JobRecord = dict[str, Any]
Coordinate = str | int | float | bool | None


@dataclass(frozen=True)
class ModelJob:
    """One named row with an explicit input, settings and publication path."""

    row: str
    model: ModelInput
    output: Path
    libraries: tuple[ModelInput, ...] = ()
    names: str | tuple[str, ...] = ()
    results: tuple[ModelInput, ...] = ()
    workers: int | None = None
    outputs: Outputs | None = None
    timeout: float | None = None
    coordinates: Mapping[str, Coordinate] = field(default_factory=dict)
    failure_laws: Mapping[str, DesignFailurePolicy] = field(default_factory=dict)
    metrics: Mapping[str, str] = field(default_factory=dict)
    price_equipment: bool = False
    build_steps: Sequence[Mapping[str, object]] = ()
    time_outputs: TimeOutputs | None = None
    recipe: Sequence[Mapping[str, Mapping[str, object]]] | Path = ()
    build_input_files: tuple[Mapping[str, object], ...] = ()


def _plain(value: Any) -> Any:
    """Materialize selected readings, never a model or engine object."""
    if value is None or type(value) in (str, bool, int, float):
        return value
    if isinstance(value, Fraction):
        return str(value)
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


def _issues(refusals: Iterable[Refusal]) -> list[dict]:
    return [
        {
            "rule": issue.rule,
            "message": issue.message,
            "elements": list(issue.elements),
            "places": _plain(issue.places),
            "missing_rule": issue.missing_rule,
        }
        for issue in refusals
    ]


def _record(job: ModelJob, status: str, *, duration: float | None = None) -> _JobRecord:
    from .results import _output_flags

    return {
        "row": job.row,
        "coordinates": dict(job.coordinates),
        "status": status,
        "duration": duration,
        "settings": {
            "timeout": job.timeout,
            "names": list(job.names),
            "workers": job.workers,
            "outputs": _output_flags(job.outputs),
            **(
                {"time_outputs": _plain(job.time_outputs)}
                if job.time_outputs is not None
                else {}
            ),
            **({"price_equipment": True} if job.price_equipment else {}),
        },
        "questions": [],
        "issues": [],
    }


def _error(
    job: ModelJob,
    error: Exception,
    *,
    duration: float | None = None,
) -> _JobRecord:
    from netlab_model import MissingInput, Refused

    if isinstance(error, Refused):
        return {
            **_record(job, "refused", duration=duration),
            "issues": _issues(error.refusals),
        }
    if isinstance(error, MissingInput):
        return {
            **_record(job, "not_answered", duration=duration),
            "issues": [{"rule": "missing_input", "names": list(error.names)}],
        }
    return {
        **_record(job, "failed", duration=duration),
        "issues": [{"rule": type(error).__name__, "message": str(error)}],
    }


def _question_kind(model: Model, answer: Answer) -> str:
    (row,) = model.questions.rows((answer.question,))
    return str(model.questions.column("type").value_at(int(row)))


def _projected(model: Model, answer: Answer, engines: tuple[str, ...]) -> dict:
    """The module's answers document of one attached answer, with its engines' versions."""
    from importlib.metadata import version

    from netlab_model import project_answers

    return project_answers(
        model, (answer,), versions={name: version(name) for name in engines}
    )


def _static_answer(
    model: Model, answer: Answer, reference_cost: bool
) -> tuple[dict, dict]:
    """A NetGraph answer as the module projects it, with its reference costs.

    A computed placement keeps NetGraph's least healthy path cost of each
    placement row, in row order, when the row asks for ``reference_cost``;
    separate digests cover the answer document and the cost list.
    """
    kind = _question_kind(model, answer)
    document = _projected(model, answer, ("ngraph", "netgraph-core"))
    expected = {"kind": kind, "answer_sha256": fingerprint(document)}
    observation = {"kind": kind, "document": document}
    (projected,) = document["answers"]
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


def _time_answer(model: Model, answer: Answer[TimeStudy]) -> tuple[dict, dict]:
    assert answer.request is not None
    document = _projected(model, answer, ("netlab-sim",))
    (projected,) = document["answers"]
    metrics = [
        _plain(_study_metrics(study)) for study in projected["result"]["studies"]
    ]
    return (
        {
            "kind": "loss_over_time",
            "failure_seeds": [study.seed for study in answer.request.studies],
            "answer_sha256": fingerprint(document),
            "metrics_sha256": fingerprint(metrics),
        },
        {"kind": "loss_over_time", "document": document, "time_metrics": metrics},
    )


def _written_model(job: ModelJob) -> tuple[Model, str]:
    """The row's model and the document NetLab-Model writes for it."""
    from netlab_model import build_model, read_model, write_model

    if isinstance(job.model, Path):
        model = read_model(job.model, cast(tuple[Path, ...], job.libraries))
    else:
        model = build_model(job.model, cast(tuple[Document, ...], job.libraries))
    return model, write_model(model)


def _table_inputs(
    model: Model, sources: Sequence[ModelInput]
) -> tuple[tuple[Results, ...], list[dict], list[dict]]:
    """Keep ordered table facts and the identity of each parsed external file."""
    from netlab_model import build_results, read_results

    tables = []
    snapshots = _snapshots(model.results, None, None)
    files = []
    for index, source in enumerate(sources):
        table = (
            read_results(source) if isinstance(source, Path) else build_results(source)
        )
        tables.append(table)
        files.extend(
            {**entry, "input": index}
            for entry in _file_inputs(table.sources, "results")
        )
        snapshots.extend(_snapshots(table.results, table, index))
    return tuple(tables), snapshots, files


def _run_job(job: ModelJob) -> _JobRecord:
    start = perf_counter()
    provenance: dict = {}
    try:
        from netlab_model import model_cost, view_digest

        model, document = _written_model(job)
        document_digest = _digest(document.encode("utf-8"))
        if job.build_steps:
            last_step = job.build_steps[-1]
            if last_step["output_digest"] != document_digest:
                return _refuse_input(
                    job,
                    "build_steps",
                    ValueError(
                        f"step {last_step['name']!r} output digest does not match the model document"
                    ),
                )
        provenance.update(
            model={
                "document": document,
                "sha256": document_digest,
                "view_digest": view_digest(model),
            },
            input_files=_file_inputs(model.sources, "model"),
            packages=run_packages(built=False),
            metrics=dict(job.metrics),
        )
        law_records = {}
        if job.failure_laws:
            from netlab_model import model_document

            written = model_document(model).get("failures", {})
            assert isinstance(written, Mapping)
            for name, law in job.failure_laws.items():
                if written.get(name) != law.policy:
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
        tables, snapshots, files = _table_inputs(model, job.results)
        provenance["tables"] = snapshots
        provenance["results_count"] = len(job.results)
        provenance["input_files"].extend(files)
        run = _run_questions(
            model,
            names=job.names,
            results=tables or None,
            workers=job.workers,
            outputs=job.outputs,
            time_outputs=job.time_outputs,
            publish=True,
        )
        if run.status != "completed":
            return {
                **_record(job, run.status, duration=perf_counter() - start),
                "issues": list(run.issues),
                "provenance": provenance,
            }
        if job.price_equipment:
            cost = model_cost(model)
            provenance["equipment_totals"] = {
                "capex": str(cost.capex),
                "power": str(cost.power),
            }
        questions = []
        names = list(run)
        for name in names:
            item = run[name]
            expected = observation = None
            if item.answer is not None:
                request = item.answer.request
                if request is not None and request.solver == "netlab-sim":
                    expected, observation = _time_answer(
                        model, cast("Answer[TimeStudy]", item.answer)
                    )
                    provenance.setdefault("time_captures", []).extend(
                        _time_captures(observation)
                    )
                else:
                    expected, observation = _static_answer(
                        model,
                        item.answer,
                        bool(job.outputs and job.outputs.reference_cost),
                    )
            questions.append(
                {
                    "name": name,
                    "status": item.status,
                    "duration": item.duration,
                    "expected": expected,
                    "observation": observation,
                    "issues": list(item.issues),
                    "missing_inputs": list(item.missing_inputs),
                    "failure_seeds": list(item.failure_seeds),
                }
            )
        if "time_captures" in provenance:
            provenance["packages"] = run_packages(built=False, timed=True)
            # The version of the time metrics this record keeps; `metrics`
            # stays the versions the row was run for.
            provenance["time_metrics_version"] = TIME_METRICS_VERSION
    except Exception as error:
        return {
            **_error(job, error, duration=perf_counter() - start),
            "provenance": provenance,
        }
    return {
        **_record(job, "completed", duration=perf_counter() - start),
        "questions": questions,
        "requested_questions": names,
        "provenance": provenance,
    }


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
        except FileNotFoundError:
            missing.append(resolved.name)
            resolved = resolved.parent
        else:
            return (status.st_dev, status.st_ino), resolved, tuple(reversed(missing))


def _output_path(path: Path) -> Path:
    """Require directory parents and a regular file if the output exists."""
    absolute = path.absolute()
    for component in (*reversed(absolute.parents), absolute):
        try:
            mode = component.lstat().st_mode
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(mode):
            if component == absolute:
                raise ValueError(f"Output {path} is a symlink")
            try:
                mode = component.stat().st_mode
            except FileNotFoundError:
                pass  # A dangling parent link is not a directory.
        if component == absolute and not stat.S_ISREG(mode):
            raise ValueError(f"Output {path} is not a regular file")
        if component != absolute and not stat.S_ISDIR(mode):
            raise ValueError(
                f"Output {path} needs directory {component}, which is not a directory"
            )
    return absolute


def _check_paths(
    inputs: Iterable[Path], outputs: Iterable[Path]
) -> dict[Path, Exception]:
    destinations = [(path, _output_path(path)) for path in outputs]
    parents: dict[Path, Path] = {}
    for path, absolute in destinations:
        for parent in absolute.resolve().parents:
            parents.setdefault(parent, path)
    groups: dict[
        tuple[int, int, bool], list[tuple[Path, Path, tuple[str, ...], bool, bool]]
    ] = {}
    input_errors: dict[Path, Exception] = {}
    for output, source, paths in (
        (False, True, ((path, path) for path in inputs)),
        (False, False, parents.items()),
        (True, False, ((absolute, path) for path, absolute in destinations)),
    ):
        for path, owner in paths:
            try:
                (device, inode), anchor, missing = _path_location(path)
            except (OSError, ValueError, RuntimeError) as error:
                if not source:
                    raise
                input_errors[path] = error
                continue
            groups.setdefault((device, inode, bool(missing)), []).append(
                (owner, anchor, missing, output, source)
            )

    def require_distinct(entries, root: Path | None = None) -> None:
        known = {}
        for path, _, missing, output, source in entries:
            if root is None:
                key = None  # These names already resolve to the same inode.
            else:
                try:
                    marker = root.joinpath(*missing)
                    marker.mkdir(parents=True, exist_ok=True)
                    key = marker.stat().st_ino
                except (OSError, ValueError) as error:
                    if not source:
                        raise
                    input_errors[path] = error
                    continue
            if output and key in known:
                raise ValueError(
                    f"Output overlaps an input or another output: {path} and {known[key]}"
                )
            known.setdefault(key, path)

    for entries in groups.values():
        if len(entries) < 2 or not any(output for _, _, _, output, _ in entries):
            continue
        _, anchor, missing, _, _ = entries[0]
        if missing:
            # Mirror missing names on the destination volume instead of
            # guessing which spellings it considers equivalent.
            with TemporaryDirectory(prefix=".netlab-path-", dir=anchor) as temporary:
                require_distinct(entries, Path(temporary))
        else:
            require_distinct(entries)
    return input_errors


def _available_cpus() -> int:
    if (affinity := getattr(os, "sched_getaffinity", None)) is not None:
        return len(affinity(0))
    return getattr(os, "process_cpu_count", os.cpu_count)() or 1


def _source_paths(job: ModelJob) -> Iterable[tuple[Path, tuple[str, ...]]]:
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


def _job_setting(job: ModelJob, name: str, prefix: str, default_workers: int):
    value = getattr(job, name)
    if name == "time_outputs" and value is not None:
        # NetLab-Sim's Outputs check their own fields when they are made.
        try:
            from netlab_sim.frontend import Outputs
        except ImportError as error:
            raise ValueError("time_outputs requires NetLab-Sim Outputs") from error

        if not isinstance(value, Outputs):
            raise ValueError("time_outputs must be NetLab-Sim Outputs")
        return value
    if name == "timeout":
        return _limit(value, f"{prefix} timeout")
    if name == "outputs":
        from .results import _output_flags

        flags = _output_flags(value)
        if unsupported := sorted(flags.keys() - OUTPUTS):
            raise _InputError(
                f"{prefix} has unsupported job outputs: {', '.join(unsupported)}",
                (unsupported[0],),
            )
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
    job: ModelJob, default_workers: int
) -> tuple[ModelJob, _JobRecord | None]:
    start = job.model if isinstance(job.model, Path) else {}
    clean = ModelJob(job.row, start, job.output, recipe=job.recipe)
    prefix = f"Row {job.row!r}"
    errors = {}
    for name in (
        "timeout",
        "workers",
        "names",
        "outputs",
        "price_equipment",
        "time_outputs",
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
            refused["issues"].append(_input_issue(clean, name, error))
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
            for step in _check_build_steps(build_steps):
                if step.keys() - {
                    "name",
                    "parameters",
                    "input_digest",
                    "input_digests",
                    "output_digest",
                    "failure_pools",
                }:
                    raise _InputError(
                        f"{prefix} build_steps has unsupported step fields"
                    )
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
    processes: int,
    *,
    extra_inputs: Iterable[Path] = (),
) -> tuple[list[ModelJob], dict[str, _JobRecord], dict[Path, Exception]]:
    rows = list(jobs)
    if not rows:
        return [], {}, {}
    default_workers = max(1, _available_cpus() // min(processes, len(rows)))
    normalized = []
    refused = {}
    sources: dict[str, tuple[tuple[Path, tuple[str, ...]], ...]] = {}
    inputs = list(extra_inputs)
    for job in rows:
        row = job.row
        sources[row] = tuple(_source_paths(job))
        inputs.extend(path for path, _ in sources[row])
        clean, refusal = _normalize_job(job, default_workers)
        normalized.append(clean)
        if refusal is not None:
            refused[row] = refusal
    input_errors = _check_paths(inputs, (job.output for job in rows))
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


def _publish(job: ModelJob, record: _JobRecord) -> Run:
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
    run = _seal_record(record)
    with (
        atomic_path(job.output) as temporary,
        temporary.open("w", encoding="utf-8") as file,
    ):
        file.write(json.dumps(record, allow_nan=False, separators=(",", ":")))
        file.write("\n")
    return run


@dataclass(frozen=True)
class _Build:
    function: Callable
    arguments: tuple
    timeout: float | None


def _timed(
    function: Callable, arguments: tuple, clock: Path | None
) -> tuple[float, Any]:
    if clock is None:
        start = perf_counter()
    else:
        with clock.open("wb", buffering=0) as file:
            start = perf_counter()
            file.write(struct.pack("d", start))
    return start, function(*arguments)


def _timed_out(
    job: ModelJob, limit: float, stage: str, duration: float | None
) -> _JobRecord:
    record = _record(job, "timeout", duration=duration if stage == "Row" else None)
    record["issues"] = [
        {"rule": "timeout", "message": f"{stage} exceeded its {limit:g} s limit"}
    ]
    return record


def _run_jobs(
    jobs: list[ModelJob],
    processes: int,
    builds: Mapping[str, _Build],
    refused: Mapping[str, _JobRecord],
) -> Batch:
    from .pipeline import _restore_places
    from .results import Batch

    records: dict[str, Run] = {}
    plan = {job.row: job for job in jobs}
    if not jobs:
        return Batch(records, ())
    ready = []
    for job in jobs:
        if job.row in refused:
            records[job.row] = _publish(job, refused[job.row])
        else:
            ready.append(job)
    if not ready:
        return Batch(records, tuple(plan.values()))
    pending: dict[
        Future, tuple[ModelJob, _Build | None, dict | None, dict | None, Path | None]
    ] = {}
    done: SimpleQueue[tuple[Future, float]] = SimpleQueue()
    clocks = TemporaryDirectory(prefix="netlab-build-") if builds else nullcontext()

    with (
        clocks as clock_directory,
        TaskQueue(min(processes, len(jobs))) as queue,
    ):
        clock_index = 0

        def submit(
            job: ModelJob,
            build: _Build | None = None,
            info: dict | None = None,
            places: dict | None = None,
        ) -> None:
            nonlocal clock_index
            clock = None
            if build is not None and info is None:
                function, arguments, limit = (
                    build.function,
                    (job, *build.arguments),
                    build.timeout,
                )
                assert clock_directory is not None
                clock = Path(clock_directory) / str(clock_index)
                clock_index += 1
            else:
                function, arguments, limit = _run_job, (job,), job.timeout
            future = queue.submit(_timed, function, arguments, clock, timeout=limit)
            pending[future] = (job, build, info, places, clock)
            future.add_done_callback(
                lambda completed: done.put((completed, perf_counter()))
            )

        for job in ready:
            submit(job, builds.get(job.row))

        while pending:
            future, arrived = done.get()
            job, build, info, places, clock = pending.pop(future)
            building = build is not None and info is None
            limit = build.timeout if building and build is not None else job.timeout
            duration = None
            reason = None
            value = None
            try:
                started, value = future.result()
                duration = arrived - started
                if limit is not None and duration > limit:
                    reason = _timed_out(
                        job, limit, "Build" if building else "Row", duration
                    )
            except TimeoutError:
                assert limit is not None
                reason = _timed_out(job, limit, "Build" if building else "Row", None)
            except Exception as error:
                reason = _error(job, error)

            if building:
                if duration is None:
                    assert clock is not None
                    timestamp = clock.read_bytes() if clock.exists() else b""
                    # No clock value means the build never entered its function.
                    duration = (
                        arrived - struct.unpack("d", timestamp)[0]
                        if len(timestamp) == 8
                        else 0.0
                    )
                metadata = {
                    "duration": duration,
                    "timeout": limit,
                    "source": str(job.model) if isinstance(job.model, Path) else None,
                    "step": None,
                }
                if reason is None:
                    assert value is not None
                    document, reason, step, places, evidence = value
                    metadata["step"] = step
                    if reason is None:
                        trace = _check_build_steps(
                            evidence["steps"], model_digest=evidence.pop("model_digest")
                        )
                        if trace[0]["input_digest"] != evidence.pop("start_digest"):
                            raise ValueError(
                                "First build step input digest does not match the starting model"
                            )
                        plan[job.row] = replace(
                            job,
                            model=document,
                            recipe=(),
                            build_steps=tuple(
                                deepcopy(
                                    {
                                        key: value
                                        for key, value in item.items()
                                        if key != "duration"
                                    }
                                )
                                for item in trace
                            ),
                            build_input_files=tuple(deepcopy(evidence["input_files"])),
                        )
                    metadata.update(evidence)
                    if reason is None:
                        submit(replace(job, model=document), build, metadata, places)
                        continue
                metadata["status"] = reason["status"]
                reason["build"] = metadata
            else:
                if reason is None:
                    if not isinstance(value, dict) or value.get("row") != job.row:
                        raise ValueError(f"Malformed worker result for row {job.row!r}")
                    reason = value
                    reason["duration"] = duration
                    if places:
                        issues = [
                            *reason["issues"],
                            *(
                                issue
                                for item in reason["questions"]
                                for issue in item["issues"]
                            ),
                        ]
                        _restore_places(issues, places)
                if info is not None:
                    reason["build"] = {**info, "status": "completed"}
            if reason["status"] == "completed":
                stages = (
                    reason["provenance"]["packages"],
                    reason.get("build", {}).get("packages", {}),
                )
                if all(
                    identity["record_sha256"]
                    for stage in stages
                    for identity in stage.values()
                ):
                    problems = recheck_run_packages(
                        {
                            name: identity["record_sha256"]
                            for stage in stages
                            for name, identity in stage.items()
                        }
                    )
                    if problems:
                        reason["reuse_refusal"] = "; ".join(problems)
            records[job.row] = _publish(job, reason)
    return Batch(records, tuple(plan.values()))


def run_jobs(
    jobs: Iterable[ModelJob],
    *,
    processes: int = 1,
    steps: Mapping[str, Step] | None = None,
    build_timeout: float | None = None,
) -> Batch:
    """Run independent rows and publish each finalized row atomically."""
    from .pipeline import _prepare_jobs

    if type(processes) is not int or processes < 1:
        raise ValueError("processes must be a positive integer")
    limit = _limit(build_timeout, "Build timeout")
    if steps is not None:
        from netlab_topogen import Step

        if not isinstance(steps, Mapping) or any(
            not isinstance(name, str) or not name.strip() or not isinstance(step, Step)
            for name, step in steps.items()
        ):
            raise ValueError("steps must map nonempty names to TopoGen Step values")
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
        if type(row) is not str or not row or row in keys:
            raise ValueError(f"Empty or duplicate row name: {row!r}")
        keys.add(row)
        normalized_rows.append(replace(job, row=row))
    normalized, builds, refused = _prepare_jobs(
        normalized_rows, steps, processes, limit
    )
    return _run_jobs(normalized, processes, builds, refused)
