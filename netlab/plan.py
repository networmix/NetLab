"""Save an independent study and bind its expectations to authorized sources."""

from __future__ import annotations

import json
from collections.abc import Collection, Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field, replace
from fractions import Fraction
from inspect import signature
from math import isfinite
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Any, cast

from .artifacts import (
    _AtomicTarget,
    _require_output_parents,
    _validate_overwrite,
    atomic_path,
)
from .failure_law import DesignFailurePolicy, ModeRecord
from .jobs import (
    ModelJob,
    _check_paths,
    _input,
    _job_coordinates,
    _path_location,
    _resolved_output,
)
from .run_record import (
    _RECORD_DIGEST,
    _SOURCE_DIGEST,
    _check_build_inputs,
    _check_build_steps,
    _check_study_source,
    _digest,
    _json_float,
    _json_object,
    _located,
    _row_limit,
    _same_typed,
    _valid_written_path,
)

if TYPE_CHECKING:
    from .inputs import _Inputs
    from .study import StudyReport

_SCHEMA = "netlab-plan/4"
_JOB_FIELDS = (
    "row",
    "model",
    "output",
    "libraries",
    "names",
    "results",
    "workers",
    "outputs",
    "timeout",
    "coordinates",
    "failure_laws",
    "metrics",
    "price_equipment",
    "build_steps",
    "time_outputs",
    "recipe",
    "build_input_files",
    "time_seed",
    "base",
)


def _default_model_limit() -> int:
    from netlab_model import build_model

    return cast(int, signature(build_model).parameters["max_rows"].default)


@dataclass(frozen=True, slots=True, eq=False, init=False)
class StudyPlan:
    """The jobs and the report of a study as declared, with receipts of its records.

    ``run_jobs`` makes one when it is given a report, and ``read_plan`` opens a
    saved one.
    """

    _study_plan_document: dict = field(repr=False)
    _jobs: tuple[ModelJob, ...] = field(repr=False)
    _originals: dict[Path, _Inputs] = field(repr=False)
    _destinations: tuple[Path, ...] | None = field(repr=False)
    _trusted: bool = field(repr=False)
    _positions: dict[str, int] = field(repr=False)
    _unrepresentable: tuple[str, ...] = field(repr=False)

    def __init__(self) -> None:
        raise TypeError("use run_jobs or read_plan to obtain a StudyPlan")

    @classmethod
    def _checked(
        cls,
        data: dict,
        jobs: tuple[ModelJob, ...],
        originals: dict[Path, _Inputs],
        destinations: tuple[Path, ...] | None,
        *,
        trusted: bool,
        unrepresentable: tuple[str, ...] = (),
    ) -> StudyPlan:
        plan = object.__new__(cls)
        object.__setattr__(plan, "_study_plan_document", data)
        object.__setattr__(plan, "_jobs", jobs)
        object.__setattr__(plan, "_originals", originals)
        object.__setattr__(plan, "_destinations", destinations)
        object.__setattr__(plan, "_trusted", trusted)
        object.__setattr__(plan, "_unrepresentable", unrepresentable)
        object.__setattr__(
            plan, "_positions", {job.row: i for i, job in enumerate(jobs)}
        )
        return plan

    @property
    def rows(self) -> tuple[ModelJob, ...]:
        """Copies of the jobs as they were run, in the order they were submitted."""
        rows = []
        for job in deepcopy(self._jobs):
            if job._inputs is not None:
                binding = replace(
                    job._inputs, model_evidence=self._row_evidence(job.row)
                )
                stored = self._study_plan_document["rows"][self._positions[job.row]]
                if self._destinations is not None and stored["steps"] is not None:
                    authored = _read_job(stored["job"], binding)
                    if (
                        authored._study is not None
                        or isinstance(authored.model, Path)
                        or isinstance(authored.recipe, Path)
                    ):
                        binding = replace(
                            binding, recipe_source=(authored.model, authored.recipe)
                        )
                job = replace(job, _inputs=binding)
            rows.append(job)
        return tuple(rows)

    @property
    def report(self) -> StudyReport:
        """A copy of the report as it was declared before the run."""
        return _read_report(deepcopy(self._study_plan_document["report"]))

    @property
    def receipts(self) -> Mapping[str, str]:
        """The ``content_sha256`` of each published record, by row name."""
        return self._study_plan_document["receipts"].copy()

    def model_text(self, row: str | None = None) -> str | None:
        """Return the exact authored model text, for a row or a single-source plan."""
        sources = self._study_plan_document["source_texts"]
        if row is None:
            return sources[0]["text"] if len(sources) == 1 else None
        job = self._jobs[self._positions[row]]
        if job._study_text is None:
            return None
        return job._study_text.decode("utf-8")

    def row_input_files(self, row: str) -> tuple[dict, ...]:
        """Copies of the input facts recorded for a single planned row."""
        files = self._study_plan_document["rows"][self._positions[row]]["files"]
        return tuple(dict(fact) for fact in files)

    @property
    def publications(self) -> tuple[Path, ...]:
        """The paths of the records, in row order."""
        return tuple(job._inputs.base / job.output for job in self._jobs if job._inputs)

    @property
    def input_files(self) -> tuple[dict, ...]:
        """Recorded input paths and revisions across the rows of the plan."""
        files = {}
        for row in self._study_plan_document["rows"]:
            for fact in row["files"]:
                key = fact["path"], fact["sha256"]
                files.setdefault(key, dict(fact))
        return tuple(files.values())

    def _require_representable(self) -> None:
        if self._unrepresentable:
            detail = "; ".join(self._unrepresentable)
            raise ValueError(
                f"Study plan has unrepresentable refused intent ({detail})"
            )

    def _row_evidence(self, name: str) -> tuple[tuple[str, str] | None, float | None]:
        return _evidence(self._study_plan_document["rows"][self._positions[name]])


def _evidence(row: Mapping[str, Any]) -> tuple[tuple[str, str] | None, float | None]:
    model = row["effective"]
    evidence = None if model is None else (model["sha256"], model["view_digest"])
    return evidence, row["build_timeout"]


@dataclass(slots=True)
class _Preparation:
    report: dict
    rows: dict[str, dict]
    submitted: tuple[ModelJob, ...]
    unrepresentable: tuple[str, ...]
    selected: dict | None = None


def _object(
    value: object, required: Sequence[str], optional: Sequence[str] = ()
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("expected an object")
    missing = set(required) - value.keys()
    extra = value.keys() - set(required) - set(optional)
    if missing or extra:
        raise ValueError(
            f"invalid fields (missing {sorted(missing)}, unknown {sorted(extra)})"
        )
    return value


def _array(value: object) -> list:
    if not isinstance(value, list):
        raise ValueError("expected an array")
    return value


def _text(value: object) -> str:
    if type(value) is not str or not value.strip() or "\0" in value:
        raise ValueError("expected nonempty text without NUL")
    return value


def _integer(value: object) -> int:
    if type(value) is not int:
        raise ValueError("expected an integer")
    return value


def _number(value: object) -> int | float:
    if type(value) is int or (type(value) is float and isfinite(value)):
        return value
    raise ValueError("expected a finite number")


def _scalar(value: object) -> Any:
    if value is None or type(value) in (str, bool):
        return value
    return _number(value)


def _path(value: object) -> Path:
    if type(value) is not str or not value or "\0" in value:
        raise ValueError("expected a nonempty path without NUL")
    path = Path(value)
    if str(path) != value:
        raise ValueError(f"invalid path spelling {value!r}")
    return path


def _fraction(value: object) -> Fraction:
    from netlab_model import fraction_text, read_fraction

    text = _text(value)
    try:
        fraction = read_fraction(text)
    except (ValueError, ZeroDivisionError) as error:
        raise ValueError("expected an exact fraction") from error
    if fraction_text(fraction) != text:
        raise ValueError("expected a canonical fraction")
    return fraction


def _mapping(value: object) -> dict[str, Any]:
    if not isinstance(value, dict) or any(type(key) is not str for key in value):
        raise ValueError("expected an object with text keys")
    return value


def _write_document(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            "map": [
                [_scalar(key), _write_document(item)] for key, item in value.items()
            ]
        }
    if isinstance(value, Path):
        return {"path": str(value)}
    if isinstance(value, (tuple, list)):
        return [_write_document(item) for item in value]
    return _scalar(value)


def _read_document(value: Any, *, paths: bool = False) -> Any:
    if isinstance(value, dict):
        if paths and value.keys() == {"path"}:
            return _path(value["path"])
        entries = _array(_object(value, ("map",))["map"])
        result = {}
        for pair in entries:
            if len(_array(pair)) != 2:
                raise ValueError("a document map entry must be a key/value pair")
            key, item = pair
            key = _scalar(key)
            if key in result:
                raise ValueError(f"duplicate document key {key!r}")
            result[key] = _read_document(item, paths=paths)
        return result
    if isinstance(value, list):
        return [_read_document(item, paths=paths) for item in value]
    return _scalar(value)


def _source_model(value: object) -> dict:
    document = _write_document(value)
    if isinstance(value, Path):
        return document
    return {
        "inline_sha256": _digest(
            json.dumps(document, allow_nan=False, separators=(",", ":")).encode()
        )
    }


def _read_source_model(value: object) -> Path | dict:
    if isinstance(value, dict) and value.keys() == {"path"}:
        return _path(value["path"])
    digest = _object(value, ("inline_sha256",))["inline_sha256"]
    if not _SOURCE_DIGEST(_text(digest)):
        raise ValueError("invalid inline model source digest")
    return {}


def _read_model_input(value: object) -> Any:
    if isinstance(value, dict) and value.keys() == {"path"}:
        return _path(value["path"])
    document = _read_document(value)
    if not isinstance(document, dict):
        raise ValueError("expected a document or a path")
    return document


def _law_record(law: DesignFailurePolicy) -> dict:
    from netlab_model import fraction_text

    if not isinstance(law, DesignFailurePolicy):
        raise ValueError("failure_laws values must be DesignFailurePolicy objects")
    if not isinstance(law.modes, Sequence) or any(
        not isinstance(mode, ModeRecord) for mode in law.modes
    ):
        raise ValueError("failure_laws modes must contain ModeRecord values")
    return {
        "policy": _write_document(_input(law.policy, "failure_laws policy")),
        "modes": [
            {
                "name": mode.name,
                "pool_size": mode.pool_size,
                "weight": fraction_text(mode.weight),
                "take": mode.take,
            }
            for mode in law.modes
        ],
        "common_total": fraction_text(law.common_total),
        "multiplier": law.multiplier,
        "rates_sha256": law.rates_sha256,
    }


def _read_law(value: object) -> DesignFailurePolicy:
    law = _object(
        value, ("policy", "modes", "common_total", "multiplier", "rates_sha256")
    )
    modes = []
    for value in _array(law["modes"]):
        mode = _object(value, ("name", "pool_size", "weight", "take"))
        modes.append(
            ModeRecord(
                None if mode["name"] is None else _text(mode["name"]),
                _integer(mode["pool_size"]),
                _fraction(mode["weight"]),
                _integer(mode["take"]),
            )
        )
    policy = _mapping(_read_document(law["policy"]))
    if policy.keys() != {"modes"} or not all(
        isinstance(mode, dict) for mode in _array(policy["modes"])
    ):
        raise ValueError("expected a failure policy with ordered modes")
    multiplier = _integer(law["multiplier"])
    common = _fraction(law["common_total"])
    rates = _text(law["rates_sha256"])
    if (
        multiplier < 1
        or common <= 0
        or not _RECORD_DIGEST(rates)
        or len(modes) != len(policy["modes"])
        or any(
            not 0 <= mode.take <= mode.pool_size or mode.weight < 0 for mode in modes
        )
        or sum((mode.weight for mode in modes), Fraction()) != common
    ):
        raise ValueError("invalid design failure law evidence")
    return DesignFailurePolicy(policy, tuple(modes), common, multiplier, rates)


def _read_static(value: object, *, publish: bool):
    from .results import _read_static_settings

    return None if value is None else _read_static_settings(value, publish=publish)


def _report_record(report: StudyReport) -> dict:
    from .results import (
        _normalize_static_outputs,
        _normalize_time_outputs,
        _time_settings,
    )

    data = dict(report)
    if "outputs" in data and data["outputs"] is not None:
        data["outputs"] = dict(_normalize_static_outputs(data["outputs"], publish=True))
    if "time_outputs" in data:
        data["time_outputs"] = _time_settings(
            _normalize_time_outputs(data["time_outputs"])
        )
    return _input(data, "Study report")


def _read_report(value: object) -> StudyReport:
    from .results import _read_time_settings
    from .study import StudyReport

    data = dict(_object(value, (), tuple(StudyReport.__annotations__)))
    for field_name in ("metrics", "bw_levels"):
        if field_name in data:
            _array(data[field_name])
    if "family" in data and data["family"] != "per_metric":
        _array(data["family"])
    if "outputs" in data:
        data["outputs"] = _read_static(data["outputs"], publish=True)
    if data.get("time_outputs") is not None:
        data["time_outputs"] = _read_time_settings(data["time_outputs"])
    return cast(StudyReport, data)


def _trace(value: object) -> list[dict]:
    steps = _array(value)
    if steps:
        _check_build_steps(steps)
    return steps


def _file_facts(value: object) -> list[dict]:
    facts = _array(value)
    for fact in facts:
        kind = _mapping(fact).get("kind")
        extras = {"results": ("input",), "step": ("step", "parameter")}
        if kind not in ("model", "library", "recipe", "results", "step", "study"):
            raise ValueError("unknown plan source kind")
        item = _object(
            fact,
            ("kind", "path", "sha256", *extras.get(kind, ())),
            ("written_path",) if kind == "step" else (),
        )
        _path(item["path"])
        if item["sha256"] is not None and not _SOURCE_DIGEST(_text(item["sha256"])):
            raise ValueError("invalid source SHA-256")
        if kind == "results" and _integer(item["input"]) < 0:
            raise ValueError("invalid results slot")
        if kind == "step":
            _text(item["parameter"])
            if _integer(item["step"]) < 0:
                raise ValueError("invalid step index")
    return facts


def _job_record(submitted: ModelJob, prepared: ModelJob, base: Path) -> dict:
    from .results import (
        _normalize_static_outputs,
        _normalize_time_outputs,
        _time_settings,
    )

    names = _input(submitted.names, "names")
    outputs = submitted.outputs
    failure_laws = submitted.failure_laws
    recipe = _input(submitted.recipe, "recipe", files=True)
    binding = prepared._inputs
    if isinstance(recipe, list) and binding is not None and binding._step_paths:
        for fact in binding.files:
            if fact["kind"] == "step":
                (parameters,) = recipe[cast(int, fact["step"])].values()
                parameter = cast(str, fact["parameter"])
                supplied = parameters[parameter]
                resolved = binding.step_path(Path(supplied))
                if resolved != Path(supplied):
                    parameters[parameter] = (
                        resolved if isinstance(supplied, Path) else str(resolved)
                    )
    if not isinstance(failure_laws, Mapping) or any(
        type(name) is not str for name in failure_laws
    ):
        raise ValueError("failure_laws must map policy names to built failure laws")
    return {
        "row": prepared.row,
        **({"study": deepcopy(prepared._study)} if prepared._study is not None else {}),
        "model": _write_document(submitted.model)
        if submitted._study is not None
        else _source_model(_input(submitted.model, "model", files=True)),
        "output": str(submitted.output),
        "libraries": [
            _source_model(value)
            for value in _input(submitted.libraries, "libraries", files=True)
        ],
        "names": [names] if isinstance(names, str) else names,
        "results": _write_document(_input(submitted.results, "results", files=True)),
        # Without a number the run divides the processors between its rows.
        "workers": _input(submitted.workers, "workers"),
        "outputs": None
        if outputs is None
        else dict(_normalize_static_outputs(outputs)),
        "timeout": _input(
            submitted.timeout if prepared.timeout is None else prepared.timeout,
            "timeout",
        ),
        "coordinates": dict(prepared.coordinates),
        "failure_laws": {name: _law_record(law) for name, law in failure_laws.items()},
        "metrics": _input(submitted.metrics, "metrics"),
        "price_equipment": _input(submitted.price_equipment, "price_equipment"),
        "build_steps": _input(submitted.build_steps, "build_steps"),
        "time_outputs": _time_settings(_normalize_time_outputs(submitted.time_outputs)),
        "recipe": _write_document(recipe),
        "build_input_files": _input(submitted.build_input_files, "build_input_files"),
        "time_seed": _input(submitted.time_seed, "time_seed"),
        "base": str(base),
        **_input(_row_limit(submitted.max_rows), "max_rows"),
    }


def _read_job(value: object, binding: _Inputs) -> ModelJob:
    from .results import _read_time_settings

    data = _object(value, _JOB_FIELDS, ("max_rows", "study"))
    model = (
        _read_model_input(data["model"])
        if "study" in data
        else _read_source_model(data["model"])
    )
    libraries = tuple(map(_read_source_model, _array(data["libraries"])))
    results = tuple(map(_read_model_input, _array(data["results"])))
    recipe = _read_document(data["recipe"], paths=True)
    if not isinstance(recipe, (Path, list)):
        raise ValueError("expected a recipe path or ordered steps")
    study = None
    if "study" in data:
        from .study_file import _expansion

        study = _check_study_source(data["study"], data["coordinates"])
        if (
            isinstance(model, Path)
            or isinstance(recipe, Path)
            or _expansion(model, recipe) != study["expansion"]
        ):
            raise ValueError("study expansion differs from submitted declarations")
    steps = _trace(data["build_steps"])
    files = _file_facts(data["build_input_files"])
    if files:
        if not steps:
            raise ValueError("build input files require a trace")
        _check_build_inputs(files, steps)
    names = _array(data["names"])
    if any(type(name) is not str for name in names):
        raise ValueError("expected question selectors as text")
    if type(data["price_equipment"]) is not bool:
        raise ValueError("expected a boolean price_equipment")
    return ModelJob(
        row=_text(data["row"]),
        model=model,
        output=_path(data["output"]),
        libraries=libraries,
        names=tuple(names),
        results=results,
        workers=None if data["workers"] is None else _integer(data["workers"]),
        outputs=_read_static(data["outputs"], publish=False),
        timeout=None if data["timeout"] is None else _number(data["timeout"]),
        coordinates={
            key: _scalar(item) for key, item in _mapping(data["coordinates"]).items()
        },
        failure_laws={
            key: _read_law(item) for key, item in _mapping(data["failure_laws"]).items()
        },
        metrics={key: _text(item) for key, item in _mapping(data["metrics"]).items()},
        price_equipment=data["price_equipment"],
        build_steps=tuple(steps),
        time_outputs=(
            None
            if data["time_outputs"] is None
            else _read_time_settings(data["time_outputs"])
        ),
        recipe=recipe if isinstance(recipe, Path) else tuple(recipe),
        build_input_files=tuple(files),
        time_seed=None if data["time_seed"] is None else _integer(data["time_seed"]),
        max_rows=data.get("max_rows"),
        _inputs=binding,
        _study=study,
    )


def _recipe_paths(value: object) -> Iterator[Path]:
    if isinstance(value, Path):
        yield value
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from _recipe_paths(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _recipe_paths(item)


def _source_references(job: ModelJob, files: Sequence[dict]) -> Iterator[Path]:
    captured = [fact for fact in files if fact["kind"] == "study"]
    if job._study is not None:
        if captured != [job._study_fact()]:
            raise ValueError("missing or inconsistent study source fact")
        yield _path(job._study["path"])
    elif captured:
        raise ValueError("unbound study source fact")
    for value in (job.model, *job.libraries, *job.results, *_recipe_paths(job.recipe)):
        if isinstance(value, Path):
            yield value
    for fact in (*files, *job.build_input_files):
        if not _valid_written_path(fact, study=job._study is not None):
            raise ValueError("invalid or missing written_path for a recipe step")
        path = _path(fact["path"])
        if fact["kind"] == "results":
            slot = _integer(fact["input"])
            if not 0 <= slot < len(job.results) or job.results[slot] != path:
                raise ValueError(f"results source {path!s} does not match slot {slot}")
        yield path


def _declared_sources(job: ModelJob, files: Sequence[dict]) -> tuple[Path, ...]:
    references = tuple(dict.fromkeys(_source_references(job, files)))
    frozen_paths = {_path(fact["path"]) for fact in files}
    for path in references:
        if path not in frozen_paths:
            raise ValueError(f"the plan is missing a source fact for {path}")
    return references


def _authorize(
    job: ModelJob, files: Sequence[dict], binding: _Inputs
) -> dict[Path, _Inputs]:
    return {binding.require(path): binding for path in _declared_sources(job, files)}


def _built_job(job: ModelJob, value: object, effective: dict | None) -> ModelJob:
    if not job.recipe or job.build_steps or job.libraries or effective is None:
        raise ValueError(f"{job.row!r} has unexpected generated build evidence")
    build = _object(value, ("trace", "files"))
    trace = _array(build["trace"])
    _check_build_steps(trace, model_digest=effective["sha256"])
    files = _file_facts(build["files"])
    _check_build_inputs(files, trace, require_bindings=True)
    if not isinstance(job.recipe, Path):
        _check_inline_trace(job.recipe, trace, files)
    return replace(
        job,
        model={},
        recipe=(),
        build_steps=tuple(trace),
        build_input_files=tuple(files),
    )


def _check_inline_trace(recipe: Sequence, trace: list[dict], files: list[dict]) -> None:
    step_files: dict[int, dict[str, Path]] = {}
    for fact in files:
        if fact["kind"] == "step":
            step_files.setdefault(fact["step"], {})[fact["parameter"]] = _path(
                fact["path"]
            )
    for index, (entry, step) in enumerate(zip(recipe, trace, strict=True)):
        name = step["name"]
        arguments = _mapping(_object(entry, (name,))[name]).copy()
        for parameter, path in step_files.get(index, {}).items():
            supplied = arguments.pop(parameter)
            if not isinstance(supplied, (str, Path)) or Path(supplied) != path:
                raise ValueError(
                    f"step {name!r} input {parameter!r} has a different path"
                )
        if not _same_typed(arguments, step["parameters"]):
            raise ValueError(f"step {name!r} parameters differ from the planned recipe")


def _read_effective(value: object) -> dict | None:
    if value is None:
        return None
    data = _object(value, ("sha256", "view_digest"))
    if not all(_SOURCE_DIGEST(_text(data[key])) for key in ("sha256", "view_digest")):
        raise ValueError("invalid effective model evidence")
    return data


def _receipts(value: object, names: Sequence[str]) -> dict[str, str]:
    """The digest of every published record. An unfinished study does not have all."""
    data = _mapping(value)
    if not data.keys() <= set(names) or any(
        not _RECORD_DIGEST(_text(seal)) for seal in data.values()
    ):
        raise ValueError(
            "publication receipts must name planned rows and have valid SHA-256"
        )
    return data


def _bind_study(job: ModelJob) -> ModelJob:
    if job._inputs is None:
        raise ValueError(f"Row {job.row!r} is missing bound study inputs")
    return replace(job, _inputs=replace(job._inputs, declared_study=True))


def _prepare_study(
    submitted: Sequence[ModelJob],
    prepared: Sequence[ModelJob],
    *,
    report: StudyReport,
    build_timeout: float | None,
    refused: Sequence[str] | Mapping[str, object] = (),
) -> _Preparation:
    from .inputs import _AccessError
    from .study import _planned_report

    refused_names = frozenset(refused)
    report_record = _report_record(
        _planned_report(
            report,
            prepared,
            refused=refused_names,
            authored=submitted,
            automatic=all(j._study is not None for j in submitted),
        )
    )
    rows = {}
    frozen = []
    unrepresentable = []
    for authored, job in zip(submitted, prepared, strict=True):
        _, issues = _job_coordinates(authored)
        if issues:
            raise ValueError(f"Row {job.row!r} has invalid study coordinates")
        binding = _bind_study(job)._inputs
        assert binding is not None
        files = list(binding.files)
        for fact in files:
            binding.require(Path(cast(str, fact["path"])))
        try:
            submitted_record = _job_record(authored, job, binding.base)
            submitted_job = replace(
                _read_job(submitted_record, binding), _study_text=authored._study_text
            )
            _authorize(submitted_job, _file_facts(files), binding)
        except _AccessError:
            raise
        except (ValueError, TypeError, RecursionError) as error:
            if job.row not in refused_names:
                raise ValueError(f"Row {job.row!r}: {error}") from error
            unrepresentable.append(f"row {job.row!r}: {error}")
            submitted_record = None
            submitted_job = ModelJob(
                job.row,
                job.model if isinstance(job.model, Path) else {},
                job.output,
                coordinates=dict(job.coordinates),
                _inputs=binding,
            )
        rows[job.row] = {
            "job": submitted_record,
            "build_timeout": build_timeout if submitted_job.recipe else None,
            "files": files,
            "effective": None,
            "model_limit": None,
            "steps": None,
        }
        frozen.append(submitted_job)
    return _Preparation(report_record, rows, tuple(frozen), tuple(unrepresentable))


def _remember_model(preparation: _Preparation, job: ModelJob, model: dict) -> None:
    row = job.row
    selected = model.pop("report", None)
    if selected is not None:
        from .study_file import _check_report_selection, _study_document

        if preparation.selected is not None:
            _check_report_selection(
                selected,
                preparation.selected,
                row,
                job.coordinates,
                lambda: _study_document(job),
            )
        if not _same_typed(
            {k: selected.get(k) for k in preparation.report}, preparation.report
        ):
            raise ValueError(f"Row {row!r} has different study settings")
        preparation.selected = selected
        preparation.report = selected
    evidence = _read_effective({key: model[key] for key in ("sha256", "view_digest")})
    if model["sha256"] != _digest(model["document"].encode()):
        raise ValueError(f"Row {row!r} has an inconsistent prepared model digest")
    if preparation.rows[row]["effective"] is not None:
        raise ValueError(
            f"Row {row!r} already has independently prepared model evidence"
        )
    preparation.rows[row]["effective"] = evidence
    preparation.rows[row]["model_limit"] = job.max_rows or _default_model_limit()


def _forget_model(preparation: _Preparation, row: str) -> None:
    preparation.rows[row]["effective"] = None
    preparation.rows[row]["model_limit"] = None


def _require_model(preparation: _Preparation, row: str, record: dict) -> None:
    expected = preparation.rows[row]
    model = record.get("provenance", {}).get("model")
    actual = (
        None
        if model is None
        else {key: model[key] for key in ("sha256", "view_digest")}
    )
    if actual != expected["effective"] or (
        record["status"] == "completed" and actual is None
    ):
        raise ValueError(f"Row {row!r} does not match the independently prepared model")
    if record["status"] == "completed":
        for fact in expected["files"]:
            if fact["sha256"] is None:
                raise ValueError(
                    f"Row {row!r} has no frozen input digest for {fact['path']!r}"
                )


def _planned_row(
    submitted: ModelJob, stored: Mapping[str, Any], job: ModelJob
) -> tuple[ModelJob, dict | None]:
    """A submitted row as the plan has it once it is built, and the steps it took."""
    if not submitted.recipe or not job.build_steps:
        return submitted, None
    steps = {
        "trace": _input(job.build_steps, "prepared build steps"),
        "files": _input(job.build_input_files, "prepared build files"),
    }
    return _built_job(submitted, steps, stored["effective"]), steps


def _finish_study(
    preparation: _Preparation,
    effective: Sequence[ModelJob],
    receipts: Mapping[str, str],
    published_sources: Mapping[str, dict],
    refused: Collection[str],
) -> StudyPlan:
    """The plan with the receipts so far. A row has its evidence once it is published."""
    names = tuple(preparation.rows)
    if tuple(job.row for job in effective) != names:
        raise ValueError("effective study rows must match the submitted rows in order")
    rows = []
    jobs = []
    originals = {}
    destinations = []
    sources = {}
    for job, stored, submitted in zip(
        effective, preparation.rows.values(), preparation.submitted, strict=True
    ):
        row = dict(stored)
        published = job.row in receipts
        if not published:
            row.update(effective=None, model_limit=None)
        binding = submitted._inputs
        assert binding is not None
        if row["job"] is not None:
            originals.update(_authorize(submitted, row["files"], binding))
        if submitted._study is not None:
            fact = submitted._study_fact()
            key = fact["path"], fact["sha256"]
            source = submitted._study_text
            archived = sources.get(key)
            if archived is None and source is not None and _digest(source) == key[1]:
                sources[key] = (source, {**fact, "text": source.decode("utf-8")})
            elif archived is None or archived[0] != source:
                raise ValueError(
                    f"{fact['path']}: missing or changed study source text"
                )
        elif (archived := published_sources.get(job.row)) is not None:
            fact = {k: v for k, v in archived.items() if k != "text"}
            if fact not in row["files"]:
                raise ValueError(
                    f"{job.row!r}: archived model differs from its source fact"
                )
            key = archived["path"], archived["sha256"]
            source = sources.get(key)
            if source is None:
                source = sources[key] = (archived["text"].encode("utf-8"), archived)
            submitted = replace(submitted, _study_text=source[0])
        if published:
            submitted, row["steps"] = _planned_row(submitted, row, job)
        if row["steps"] is not None:
            originals.update(_authorize(submitted, row["files"], binding))
        destinations.append(binding.base / submitted.output)
        rows.append(row)
        jobs.append(
            replace(submitted, _inputs=replace(binding, previously_refused=True))
            if job.row in refused
            else submitted
        )
    return StudyPlan._checked(
        {
            "schema": _SCHEMA,
            "report": preparation.report,
            "rows": rows,
            "receipts": _receipts(dict(receipts), names),
            "source_texts": [entry for _, entry in sources.values()],
        },
        tuple(jobs),
        originals,
        tuple(destinations),
        trusted=True,
        unrepresentable=preparation.unrepresentable,
    )


def write_plan(
    path: str | Path,
    plan: StudyPlan,
    *,
    output_parent: tuple[int, int] | None = None,
    overwrite: bool = False,
) -> str:
    """Save the plan of a study run in this process, and return the file's SHA-256.

    ``read_plan`` takes this digest, so keep it separately from the plan. An
    existing file is replaced only with ``overwrite=True``. ``output_parent`` is
    the (device, inode) that the directory of the plan must have.
    """
    _validate_overwrite(overwrite)
    if not isinstance(plan, StudyPlan) or plan._destinations is None:
        raise ValueError("only a locally produced study plan can be saved")
    plan._require_representable()
    destination = Path(path)
    restricted = output_parent is not None or _restricts_files(plan)
    target = (
        _AtomicTarget.capture(
            destination if restricted else _resolved_output(destination),
            output_parent=output_parent,
            overwrite=overwrite,
        )
        if restricted or not overwrite
        else None
    )
    return _save_plan(plan, destination, target, output_parent)


def _restricts_files(plan: StudyPlan) -> bool:
    return any(
        job._inputs is not None and job._inputs.allowed is not None
        for job in plan._jobs
    )


class _PlanFile:
    """The plan of a batch on the disk, replaced as a whole while rows are published.

    It is there before the first record, so no record is ever without its study.
    A plan has all rows, so its size grows with the study and so does the time to
    write it. Writes take at most about a twentieth of the time of the batch.
    """

    def __init__(
        self, path: Path, *, output_parent: tuple[int, int] | None, overwrite: bool
    ) -> None:
        self.output_parent = output_parent
        self.target = _AtomicTarget.capture(
            path, output_parent=output_parent, overwrite=overwrite
        )
        self.sha256: str | None = None
        self._next = 0.0

    def declare(self, plan: StudyPlan) -> None:
        """Save the plan before its first record, and the first receipt without a wait."""
        self.write(plan)
        self._next = 0.0

    @property
    def due(self) -> bool:
        return monotonic() >= self._next

    def write(self, plan: StudyPlan) -> None:
        began = monotonic()
        plan._require_representable()
        self.sha256 = _save_plan(
            plan, self.target.path, self.target, self.output_parent
        )
        # The next write replaces this file and no other.
        self.target = _AtomicTarget.capture(
            self.target.path, output_parent=self.output_parent, overwrite=True
        )
        ended = monotonic()
        self._next = ended + 20 * (ended - began)


def _save_plan(
    plan: StudyPlan,
    destination: Path,
    target: _AtomicTarget | None,
    output_parent: tuple[int, int] | None,
) -> str:
    from .inputs import _Inputs

    assert plan._destinations is not None
    destinations = plan._destinations
    encoded = (
        json.dumps(
            plan._study_plan_document,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")

    if target is not None:
        destination = target.path
    protected = (*plan._originals, *destinations)
    # Records of an unrestricted batch may lie in a folder reached by a link.
    restricted = output_parent is not None or _restricts_files(plan)
    published_runs = _Inputs.from_paths(destinations if restricted else None)

    def locate_source(source: Path):
        binding = plan._originals.get(source, published_runs)
        return (
            _path_location(source)
            if binding.allowed is None
            else binding.location(source)
        )

    def check_destinations() -> None:
        if output_parent is not None:
            _require_output_parents((destination,), output_parent)
        _check_paths(
            protected,
            (destination,),
            locate_source=locate_source if target is not None else None,
        )

    check_destinations()
    if target is not None:
        with target.open(validate=check_destinations) as stream:
            stream.write(encoded)
    else:
        with atomic_path(destination, before_replace=check_destinations) as temporary:
            temporary.write_bytes(encoded)
    return _digest(encoded).removeprefix("sha256:")


def read_plan(
    path: str | Path,
    *,
    inputs: Collection[Path] | Mapping[Path, str] = (),
    expected_sha256: str | None = None,
    input_max_bytes: int | None = None,
) -> StudyPlan:
    """Open a saved plan, to look at it or to compare records against it.

    A plan opened by its path alone shows its structure and gives no permission to
    read the files that it names. To verify a comparison, give the digest that
    ``write_plan`` returned as ``expected_sha256`` and every original input in
    ``inputs``. ``input_max_bytes`` limits each later read of an input.
    """
    return _read_plan(
        path,
        inputs=inputs,
        expected_sha256=expected_sha256,
        input_max_bytes=input_max_bytes,
    )


def _read_plan(
    path: str | Path,
    *,
    inputs: Collection[Path] | Mapping[Path, str] = (),
    expected_sha256: str | None = None,
    input_max_bytes: int | None = None,
    copy: Path | None = None,
) -> StudyPlan:
    """Open a plan, whose bytes may come from a copy. Errors name ``path``."""
    from .inputs import _Inputs
    from .study import _planned_report

    if inputs is None:
        raise ValueError("reading a plan requires explicit input permissions")
    structure_only = not inputs and expected_sha256 is None
    with _located(Path(path)):
        if expected_sha256 is not None and not _RECORD_DIGEST(_text(expected_sha256)):
            raise ValueError("invalid expected plan SHA-256")
        raw = (copy or Path(path)).read_bytes()
        if expected_sha256 is not None and expected_sha256 != _digest(raw).removeprefix(
            "sha256:"
        ):
            raise ValueError(
                "plan SHA-256 does not match the independently supplied digest"
            )
        data = _mapping(
            json.loads(
                raw.decode("utf-8"),
                object_pairs_hook=_json_object,
                parse_float=_json_float,
                parse_constant=_json_float,
            )
        )
        if data.get("schema") != _SCHEMA:
            raise ValueError(
                f"Expected {_SCHEMA}, got {data.get('schema')!r}. Rerun the study to write a new plan."
            )
        _object(data, ("schema", "report", "rows", "receipts", "source_texts"))
        jobs = []
        unavailable = []
        originals = {}
        sources = {}
        for raw_source in _array(data["source_texts"]):
            fact = _object(raw_source, ("kind", "path", "sha256", "text"))
            key = _text(fact["path"]), _text(fact["sha256"])
            text = fact["text"]
            source = text.encode("utf-8") if isinstance(text, str) else None
            if (
                fact["kind"] not in {"study", "model"}
                or key in sources
                or source is None
                or _digest(source) != key[1]
            ):
                raise ValueError("invalid or duplicate study source text")
            sources[key] = fact["kind"], source
        used_sources = set()
        source_cache: dict[tuple[Path, bool], bytes] = {}
        default_limit = _default_model_limit()
        for value in _array(data["rows"]):
            row = _object(
                value,
                ("job", "build_timeout", "files", "effective", "model_limit", "steps"),
            )
            base = _path(_mapping(row["job"]).get("base"))
            if not base.is_absolute() or ".." in base.parts:
                raise ValueError("plan rows require an absolute submission base")
            files = _file_facts(row["files"])
            binding = _Inputs.from_paths(inputs, base=base, max_bytes=input_max_bytes)
            binding = replace(
                binding.with_files(files, authorize=not structure_only),
                declared_study=True,
                imported=True,
            )
            job = _read_job(row["job"], binding)
            if job._study is not None:
                fact = job._study_fact()
                key = fact["path"], fact["sha256"]
                if (
                    key not in sources
                    or sources[key][0] != "study"
                    or fact not in files
                ):
                    raise ValueError(
                        f"{fact['path']}: the row lacks its archived study source"
                    )
                used_sources.add(key)
                settings = job._study["settings"]
                job = replace(job, _study_text=sources[key][1])
                if not _same_typed(
                    {k: data["report"].get(k) for k in settings}, settings
                ):
                    raise ValueError("study settings do not match the report")
            elif isinstance(job.model, Path) and job.row in _mapping(data["receipts"]):
                fact = next(
                    (
                        item
                        for item in files
                        if item["kind"] == "model" and _path(item["path"]) == job.model
                    ),
                    None,
                )
                if fact is not None:
                    key = fact["path"], fact["sha256"]
                    if key in sources:
                        kind, source = sources[key]
                        if kind != "model":
                            raise ValueError("invalid archived model source kind")
                        used_sources.add(key)
                        job = replace(job, _study_text=source)
            if structure_only:
                _declared_sources(job, files)
            else:
                originals.update(_authorize(job, files, binding))
                if job._study is not None:
                    binding.read_cached(_path(job._study["path"]), source_cache)
            timeout = row["build_timeout"]
            if timeout is not None and (not job.recipe or not _number(timeout) > 0):
                raise ValueError("invalid build timeout")
            if row["steps"] is not None:
                build = _object(row["steps"], ("trace", "files"))
                for item in _file_facts(build["files"]):
                    if item not in files:
                        raise ValueError(
                            "build sources must match the frozen source facts"
                        )
                    if not structure_only:
                        binding.require(_path(item["path"]))
            effective = _read_effective(row["effective"])
            limit = row["model_limit"]
            if effective is not None and job.row not in _mapping(data["receipts"]):
                raise ValueError(
                    f"Row {job.row!r} has model evidence without a publication receipt"
                )
            if effective is None:
                if limit is not None:
                    raise ValueError(
                        f"Row {job.row!r} has a model limit without model evidence"
                    )
                unavailable.append(job.row)
            elif (
                type(limit) is not int
                or limit < 1
                or (job.max_rows is not None and job.max_rows != limit)
            ):
                raise ValueError(f"Row {job.row!r} has an inconsistent model limit")
            elif job.max_rows is None and default_limit < limit:
                raise ValueError(
                    f"Row {job.row!r} was checked with max_rows={limit}, above the current default max_rows={default_limit}"
                )
            if row["steps"] is not None:
                job = _built_job(job, row["steps"], effective)
            elif effective is not None and job.recipe:
                raise ValueError(
                    f"{job.row!r} has a generated model digest without a build trace"
                )
            elif effective is not None and job.build_steps:
                _check_build_steps(job.build_steps, model_digest=effective["sha256"])
            jobs.append(job)
        if used_sources != sources.keys():
            raise ValueError("the plan has study text that belongs to no row")
        _receipts(data["receipts"], tuple(job.row for job in jobs))
        report = _read_report(data["report"])
        _planned_report(
            report,
            jobs,
            refused=unavailable,
            automatic=("baseline" not in report or "metrics" not in report)
            and all(job._study is not None for job in jobs),
        )
        return StudyPlan._checked(
            data, tuple(jobs), originals, None, trusted=expected_sha256 is not None
        )
