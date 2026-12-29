"""Build effective models with TopoGen, then run them as model jobs."""

from __future__ import annotations

import json
import pickle
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import CancelledError
from contextlib import ExitStack
from dataclasses import dataclass, replace
from functools import wraps
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter
from typing import TYPE_CHECKING, cast

from ._preview import PreviewStep, _Checkpoints, _Options, _Progress
from .artifacts import run_packages
from .inputs import (
    _AccessError,
    _Fact,
    _Grant,
    _Inputs,
    _located,
    _logical_message,
    _logical_refusal,
    _read_model_files,
    _SourceVersions,
    _staged,
)
from .jobs import (
    ModelJob,
    _Build,
    _check_jobs,
    _error,
    _input,
    _JobRecord,
    _limit,
    _located_issues,
    _model_warnings,
    _normalize_job,
    _plain,
    _prepare_model,
    _read_error,
    _read_input,
    _refuse_input,
    _refuse_path,
    _source_names,
    _source_paths,
    _table_inputs,
)
from .run_record import _digest, _file_inputs, _row_limit, _same_typed

if TYPE_CHECKING:
    from netlab_model import Document, Model, Place, Refused
    from netlab_topogen import Step, StepRecord

    from .jobs import _OutputCheck
    from .results import Issue
    from .results import Place as IssuePlace
    from .study import _Trace, _Unused
    from .study_file import _StudyOrigins

# Model places a mapping at its first record source. A recipe can then
# recover file locations for the parts that its steps left unchanged.
_MAPPING_SOURCE = "<records#1>"
_MISSING = object()


class InputError(ValueError):
    """The inputs of a preview were refused. ``issues`` says why and where."""

    def __init__(self, issues: Iterable[Issue]) -> None:
        self.issues = tuple(issues)
        super().__init__(
            "\n".join(issue.get("message") or issue["rule"] for issue in self.issues)
        )


def _apply_time_seed(
    model: Model,
    names: tuple[str, ...],
    time_seed: int | None,
    *,
    partial: bool = False,
) -> Model:
    if time_seed is None:
        return model
    from netlab_model import Refusal, Refused, State, question_order

    from .results import _resolve

    selected = set(question_order(model)) if not names else set()
    for selector in names:
        try:
            selected.add(_resolve(model, selector))
        except Refused as error:
            if not partial or any(
                issue.rule != "invalid-question" for issue in error.refusals
            ):
                raise
    questions = model.questions
    kinds = questions.column("type")
    iterations = questions.get_column("iterations")
    drawn = tuple(
        name
        for row, name in enumerate(questions.addresses)
        if name in selected
        and kinds.value_at(row) == "loss_over_time"
        and iterations is not None
        and iterations.state[row] == State.STATED
    )
    if not drawn and not partial:
        raise Refused(
            (Refusal("time-seed", "Select at least one drawn time question"),)
        )
    for name in drawn:
        model = model.with_seed(name, time_seed)
    return model


def _field(document: object, path: tuple) -> object:
    from netlab_model import Index

    for key in path:
        if isinstance(key, Index) and isinstance(document, (list, tuple)):
            if not 0 <= key.position < len(document):
                return _MISSING
            document = document[key.position]
        elif not isinstance(key, Index) and isinstance(document, Mapping):
            if isinstance(key, str):
                document = document.get(key, _MISSING)
            else:
                document = next(
                    (
                        value
                        for label, value in document.items()
                        if _same_typed(label, key)
                    ),
                    _MISSING,
                )
        else:
            return _MISSING
    return document


def _unchanged(
    places: tuple[Place, ...], before: object, after: object
) -> tuple[Place, ...]:
    kept = []
    for place in places:
        left, right = _field(before, place.key_path), _field(after, place.key_path)
        if left is not _MISSING:
            try:
                if _same_typed(left, right):
                    kept.append(place)
            except (TypeError, ValueError):
                # The provider diagnoses a step's unsupported value.
                continue
    return tuple(kept)


def _place_index(places: tuple[Place, ...]) -> dict[str, IssuePlace]:
    return {repr(_plain(place.key_path)): _plain(place) for place in places}


def _restore_places(
    issues: Iterable[Issue],
    authored: Mapping[str, IssuePlace],
    *,
    generated: bool = False,
) -> None:
    for issue in issues:
        for place in issue.get("places", ()):
            if place["source"] == _MAPPING_SOURCE:
                path = place["key_path"]
                if (match := authored.get(repr(path))) is not None:
                    place.update(match)
                elif path and (match := authored.get(repr(path[:-1]))) is not None:
                    # No step changed the record, so its source lacks the field.
                    place.update({**match, "key_path": path})
                elif generated:
                    place.update(line=0, column=0)


def _used_steps(recipe: Iterable[object], steps: Mapping[str, Step]) -> dict[str, Step]:
    """The registered steps a recipe names: what a build sends to its worker."""
    return {
        name: step
        for entry in recipe
        if isinstance(entry, Mapping)
        for name in entry
        if (step := steps.get(name)) is not None
    }


def _recipe_place(
    document: Document | None, row: str, index: int, step: str | int | float | None
) -> Place:
    from netlab_model import Index, Place

    position = Index(index)
    key = ("recipe", position) if step is None else ("recipe", position, step)
    if document is None:
        return Place(f"<job:{row}>", 0, 0, key)
    return document.place(*key)


def _bad_entry(
    index: int, step: str | int | float | None, message: str, place: Place
) -> Refused:
    from netlab_model import Refusal, Refused

    label = f"Recipe entry {index + 1}" + ("" if step is None else f", step {step!r}")
    return Refused((Refusal("invalid-recipe", f"{label}: {message}", (place,)),))


def _check_recipe(
    document: Document | None,
    row: str,
    recipe: Sequence[object],
    steps: Mapping[str, Step],
) -> None:
    """Locate TopoGen's refusal at the original recipe entry."""
    from netlab_topogen import RecipePosition, check_recipe

    try:
        check_recipe(recipe, steps)
    except ValueError as error:
        position = getattr(error, "recipe_position", None)
        if not isinstance(position, RecipePosition):
            raise
        index = position.index
        entry = recipe[index]
        key = (
            next(iter(entry))
            if isinstance(entry, Mapping) and len(entry) == 1
            else None
        )
        step = key if type(key) in (str, int, float) else None
        place = _recipe_place(document, row, index, step)
        raise _bad_entry(index, step, str(error), place) from None


_SharedPrefixes = dict[int, tuple[str, bool]]


@dataclass(frozen=True, slots=True)
class _RecipePrefix:
    model: Model
    steps: tuple[StepRecord, ...]
    places: tuple[Place, ...]
    origins: _StudyOrigins | None
    names: dict[str, str]
    model_inputs: tuple[dict, ...]


# Each build worker owns its checkpoints until the last local consumer.
# Its replacement starts cold if the worker dies or a stage times out.
_recipe_prefixes: dict[tuple[str, str], _RecipePrefix] = {}


def _build_groups(
    jobs: Sequence[ModelJob], builds: Mapping[str, _Build], processes: int
) -> tuple[dict[str, _SharedPrefixes], dict[str, int]]:
    """Pin each branch to one worker. Reserve queue zero for ordinary work."""

    def digest(value: object) -> str:
        return _digest(pickle.dumps(value))

    paths: dict[str, list[str]] = {}
    counts: Counter[str] = Counter()
    for job in jobs:
        build = builds.get(job.row)
        if build is None or build.function is not _build_document:
            continue
        entries, definitions, *_ = build.arguments
        binding = job._inputs
        assert binding is not None
        start = job.model
        facts = binding.files
        if isinstance(start, Path):
            source = next(
                (
                    fact
                    for fact in facts
                    if fact["kind"] == "model" and fact["path"] == str(start)
                ),
                None,
            )
            if source is None:
                continue
            start = ["file", source]
        key = digest([binding.base, start, job.max_rows])
        chain = []
        for index, entry in enumerate(entries):
            ((name, parameters),) = entry.items()
            files = [
                fact
                for fact in facts
                if fact.get("step") == index and fact["kind"] == "step"
            ]
            step = _digest(pickle.dumps(definitions[name]))
            key = digest([key, name, parameters, files, step])
            chain.append(key)
        paths[job.row] = chain
        counts.update(chain)
    branches = {}
    for row, chain in paths.items():
        keys = {
            index + 1: key
            for index, key in enumerate(chain)
            if counts[key] > 1
            and (index + 1 == len(chain) or counts[chain[index + 1]] != counts[key])
        }
        if keys:
            branches[row] = keys

    # Repeating a custom step on another worker could repeat its side effects.
    # Check actual definitions, including overrides of built-in names.
    width = processes - 1
    if width > 1 and branches:
        builtins = builtin_steps()
        for row, keys in branches.items():
            entries, definitions, *_ = builds[row].arguments
            if any(
                definitions[name] is not builtins.get(name)
                for entry in entries[: max(keys)]
                for name in entry
            ):
                width = 1
                break

    # The longest shared path groups rows even when their input order is
    # interleaved. Shorter paths may be common to several such groups.
    groups: dict[str, int] = {}
    lanes: dict[str, int] = {}
    last: dict[tuple[int, str], str] = {}
    for row, keys in branches.items():
        branch = keys[max(keys)]
        lane = groups.setdefault(branch, len(groups) % width + 1) if width else 0
        lanes[row] = lane
        for key in keys.values():
            last[lane, key] = row
    return {
        row: {i: (key, last[lanes[row], key] == row) for i, key in keys.items()}
        for row, keys in branches.items()
    }, lanes


def _build_document(
    job: ModelJob,
    recipe: Sequence[Mapping[str, Mapping[str, object]]],
    steps: Mapping[str, Step],
    file_inputs: tuple[Path, ...],
    recipe_document: Document | None = None,
    recipe_file: dict | None = None,
    shared: _SharedPrefixes | None = None,
    *,
    preview_model: bool = False,
    source_override: bytes | None = None,
    preview_steps: _Options | None = None,
    locate_coordinates: bool = True,
):
    from netlab_model import (
        Index,
        Model,
        Place,
        Refusal,
        Refused,
        build_model,
        model_document,
        read_document,
        view_digest,
        write_model,
    )
    from netlab_topogen import RecipePosition, run

    places: tuple[Place, ...] = ()
    previous: Mapping[str, object] | None = None
    inputs = [] if recipe_file is None else [recipe_file]
    timings: list[dict] = []
    # TopoGen calls one step function per entry, in recipe order.
    returned = 0
    saved: _Checkpoints | None = None

    def track(name: str, function: Callable) -> Callable:
        @wraps(function)
        def execute(model: Model, /, **parameters) -> Model:
            nonlocal places, previous, returned
            if preview_steps is not None:
                if (
                    name == "geography_from_census"
                    and preview_steps.cache is not None
                    and not preview_steps.build_census
                ):
                    raise Refused(
                        (
                            Refusal(
                                "explicit-build",
                                "Build Census with an explicit upto and a build_timeout of at most 600 s",
                            ),
                        )
                    )
                preview_steps.emit(returned + 1, name, "started")
            started = perf_counter()
            try:
                outcome = function(model, **parameters)
                returned += 1
            finally:
                timings.append({"name": name, "duration": perf_counter() - started})
            # A model cannot change, so only a new output needs comparing.
            if places and isinstance(outcome, Model) and outcome is not model:
                after = model_document(outcome)
                places = _unchanged(places, previous, after)
                previous = after if places else None
            return outcome

        return execute

    packages = None if preview_model else run_packages(built=True)
    start = job.model
    limit = _row_limit(job.max_rows)
    binding = job._inputs
    report = None
    origins: _StudyOrigins | None = None
    start_digest: str | None = None

    def prepare_start() -> Model:
        nonlocal places, previous, start_digest
        authored = source = None
        if isinstance(start, Path):
            # One read: the recorded digest, the places and TopoGen's start
            # are the same bytes, even if the file is replaced meanwhile.
            source = str(start)
            if source_override is not None:
                assert binding is not None
                data = binding.overlay(start, source_override)
            else:
                data = _read_input(start) if binding is None else binding.read(start)
            authored = build_model(read_document(data, name=source), **limit)
        if authored is None:
            assert not isinstance(start, Path)  # A path start is read above.
            authored = build_model(start, **limit)
        else:
            inputs.extend(_file_inputs(authored.sources, "model"))
            places = tuple(
                place
                for place in authored.places
                if place.line and place.source == source and place.key_path
            )
            if places:
                previous = model_document(authored)
        if not preview_model:
            start_digest = _digest(write_model(authored, compact=True).encode("utf-8"))
        return authored

    names: dict[str, str] = {}

    def prepare_recipe(staging: ExitStack):
        copies = staging.enter_context(
            _staged(binding, file_inputs, recipe_steps=not preview_model)
        )
        names.update((str(copy), str(original)) for original, copy in copies.items())
        return _stage_recipe(recipe, steps, copies)

    package_key = json.dumps(packages, sort_keys=True) if shared else ""
    checkpoints = {} if shared is None else shared
    resume = None
    for key, last in checkpoints.values():
        cached = _recipe_prefixes.get((package_key, key))
        if cached is not None:
            resume = cached
            if last:
                _recipe_prefixes.pop((package_key, key))

    def checkpoint(model: Model, trace: list[StepRecord]) -> None:
        if saved is not None:
            saved.save(model, trace)
        if preview_steps is not None:
            preview_steps.emit(len(trace), trace[-1]["name"], "finished")
        slot = checkpoints.get(len(trace))
        if slot is not None and not slot[1]:
            _recipe_prefixes[package_key, slot[0]] = _RecipePrefix(
                model,
                tuple(step.copy() for step in trace),
                places,
                origins.copy() if origins else None,
                names.copy(),
                tuple(fact for fact in inputs if fact["kind"] == "model"),
            )

    try:
        tracked = {
            name: replace(step, function=track(name, step.function))
            for name, step in steps.items()
        }
        with ExitStack() as staging:
            if resume is None:
                start_model = [prepare_start()]
                prefix = ()
            else:
                # The start and step files still have to match the frozen sources.
                if isinstance(start, Path):
                    assert binding is not None
                    binding.read(start)
                start_model, prefix = [resume.model], resume.steps
                places = resume.places
                origins = resume.origins.copy() if resume.origins else None
                previous = model_document(resume.model) if places else None
                names.update(resume.names)
                inputs.extend(resume.model_inputs)
                start_digest = prefix[0]["input_digest"]
                returned = len(prefix)
                timings.extend(
                    {"name": step["name"], "duration": 0.0} for step in prefix
                )
                resume = None
            if "add" in steps:
                from .study_file import _StudyOrigins

                if origins is None:
                    origins = _StudyOrigins(start_model[0], recipe_document)
                else:
                    # Another file may have supplied this common prefix.
                    origins.doc = recipe_document
            staged_recipe = prepare_recipe(staging)
            if preview_steps is not None and preview_steps.cache is not None:
                saved = _Checkpoints(
                    preview_steps.cache,
                    preview_steps.work,
                    start_model[0],
                    [fact for fact in inputs if fact["kind"] == "model"],
                    recipe,
                    staged_recipe,
                    steps,
                    job.max_rows,
                )
                for index, entry in enumerate(staged_recipe):
                    cached = saved.read(index, prefix)
                    if cached is None:
                        break
                    cached_model, prefix = cached
                    ((name, arguments),) = entry.items()
                    if places or origins is not None:
                        after = model_document(cached_model)
                        if places:
                            places = _unchanged(places, previous, after)
                            previous = after if places else None
                        if origins is not None:
                            file = arguments.get("file") if name == "add" else None
                            document = (
                                read_document(Path(file).read_bytes(), name=file)
                                if isinstance(file, str)
                                else None
                            )
                            origins.remember(
                                model_document(start_model[0]),
                                after,
                                Place(
                                    "<recipe>", key_path=("recipe", Index(index), name)
                                ),
                                document,
                            )
                    start_model[0] = cached_model
                    returned = index + 1
                    preview_steps.emit(returned, name, "reused")
            model, build = run(
                staged_recipe[len(prefix) :],
                steps=tracked,
                start=start_model.pop(),
                prefix=prefix,
                origins=origins,
                checkpoint=checkpoint
                if checkpoints or preview_steps is not None
                else None,
            )
            if job._study is not None and not preview_model:
                from .study_file import _model_report

                report = _model_report(job, model)
    except Exception as error:
        reported_position = getattr(error, "recipe_position", None)
        position = (
            reported_position if isinstance(reported_position, RecipePosition) else None
        )
        step = None if position is None else position.name
        if isinstance(error, Refused) and names:
            error = _logical_refusal(error, names)
        if isinstance(error, _AccessError):
            error = _located(error.path, "input-access", str(error))
        if isinstance(error, OSError) and error.filename is not None:
            path = Path(error.filename)
            if path in file_inputs:
                error = _read_error(path, error)
        if position is not None:
            if isinstance(error, Refused):
                if recipe_document is not None and step != "add":
                    place = _recipe_place(
                        recipe_document, job.row, position.index, step
                    )
                    error = Refused(
                        tuple(
                            replace(issue, places=(*issue.places, place))
                            for issue in error.refusals
                        )
                    )
            # TopoGen uses TypeError or ValueError for invalid step inputs.
            elif returned <= position.index and isinstance(
                error, (TypeError, ValueError)
            ):
                place = _recipe_place(recipe_document, job.row, position.index, step)
                error = _bad_entry(
                    position.index, step, _logical_message(str(error), names), place
                )
        # The provider's places identify the failed inputs or generated values.
        record = _error(job, error, input_changed_is_failure=not preview_model)
        record["issues"] = _located_issues(record["issues"], names)
        if recipe_document is not None:
            from .study_file import _locate

            _locate(
                recipe_document, job, record["issues"], coordinates=locate_coordinates
            )
        return None, record, step, {}, {"input_files": inputs, "step_timings": timings}
    authored_places = _place_index(places)
    added = {}
    if origins is not None:
        for path, declared in origins.declared(model):
            source = names.get(declared.source, declared.source)
            added[path] = replace(declared, source=source)
            authored_places[repr(_plain(path))] = _plain(added[path])
    if preview_model:
        from .study import _trace_from_steps, _unused_names

        evidence = {
            "trace": _trace_from_steps(build),
            "unused": _unused_names(build),
            "added": added,
        }
        return model, None, None, authored_places, evidence
    assert start_digest is not None and packages is not None
    step_paths = {} if binding is None else dict(binding._step_paths)
    written_paths = _written_step_paths(binding)
    for index, (entry, trace) in enumerate(zip(recipe, build, strict=True)):
        parameters = entry[trace["name"]]
        inputs.extend(
            {
                "kind": "step",
                "step": index,
                "parameter": parameter,
                "path": str(
                    step_paths.get(
                        Path(cast(str, parameters[parameter])), parameters[parameter]
                    )
                ),
                "sha256": digest,
                **_written_path_fact(written_paths, index, parameter),
            }
            for parameter, digest in trace["input_digests"].items()
        )
    written = write_model(model, compact=True)
    standard = builtin_steps()
    evidence = {
        **(
            {"custom_steps": True}
            if any(standard.get(name) != step for name, step in steps.items())
            else {}
        ),
        "start_digest": start_digest,
        "model_digest": _digest(written.encode("utf-8")),
        "prepared_model": (written, view_digest(model)),
        **({"report": report} if job._study is not None else {}),
        "input_files": inputs,
        "packages": packages,
        "steps": [
            {**step, **timing} for step, timing in zip(build, timings, strict=True)
        ],
    }
    # The solve runs in another process, so the job carries the written document.
    return (
        model_document(model) if previous is None else previous,
        None,
        None,
        authored_places,
        evidence,
    )


def builtin_steps() -> dict[str, Step]:
    """Return the built-in TopoGen steps by name, to combine with steps of your own."""
    from netlab_topogen import builtin_steps as definitions

    return definitions()


def census_available() -> bool:
    """Whether this environment has the modules required by the Census recipe step."""
    return all(
        find_spec(module) is not None
        for module in (
            "geopandas",
            "jsonschema",
            "networkx",
            "pandas",
            "pyproj",
            "scipy",
            "shapely",
        )
    )


def _validate_steps(steps: Mapping[str, Step] | None) -> None:
    if steps is not None:
        from netlab_topogen import Step

        if not isinstance(steps, Mapping) or any(
            not isinstance(name, str) or not name.strip() or not isinstance(step, Step)
            for name, step in steps.items()
        ):
            raise ValueError("steps must map nonempty names to TopoGen Step values")


def _map_recipe_files(recipe, steps, file):
    """Visit recognized Step.files bindings, even in otherwise invalid entries."""
    entries = []
    for index, entry in enumerate(recipe):
        if not isinstance(entry, Mapping):
            entries.append(entry)
            continue
        resolved = {}
        for name, parameters in entry.items():
            step = steps.get(name)
            if step is not None and isinstance(parameters, Mapping):
                parameters = {
                    key: file(index, key, value)
                    if key in step.files and isinstance(value, (str, Path))
                    else value
                    for key, value in parameters.items()
                }
            resolved[name] = parameters
        entries.append(resolved)
    return entries


def _stage_recipe(recipe, steps, copies):
    if not copies:
        return recipe
    return _map_recipe_files(
        recipe, steps, lambda index, parameter, path: str(copies[Path(path)])
    )


def _declared_files(job: ModelJob) -> list[_Fact]:
    facts: list[_Fact] = []
    if isinstance(job.recipe, Path):
        facts.append({"kind": "recipe", "path": str(job.recipe)})
    for path, position in _source_paths(job):
        field, *indices = position
        if field == "study":
            facts.append(job._study_fact())
        elif field == "build_input_files":
            supplied = job.build_input_files[int(indices[0])]
            facts.append(
                {
                    key: value
                    for key in (
                        "kind",
                        "path",
                        "step",
                        "parameter",
                        "sha256",
                        "written_path",
                    )
                    if isinstance(value := supplied.get(key), (int, str))
                }
            )
        else:
            kind = "library" if field == "libraries" else field
            fact: _Fact = {"kind": kind, "path": str(path)}
            if field == "results" and indices:
                fact["input"] = int(indices[0])
            facts.append(fact)
    return facts


def _fact_path(fact: Mapping[str, str | int | None]) -> Path:
    return Path(cast(str, fact["path"]))


def _written_step_paths(binding: _Inputs | None) -> dict[tuple[int, str], str]:
    return {
        (cast(int, fact["step"]), cast(str, fact["parameter"])): cast(
            str, fact["written_path"]
        )
        for fact in (() if binding is None else binding.files)
        if fact["kind"] == "step" and "written_path" in fact
    }


def _written_path_fact(
    paths: Mapping[tuple[int, str], str], index: int, parameter: str
) -> dict[str, str]:
    written = paths.get((index, parameter))
    return {} if written is None else {"written_path": written}


def _build_request(
    job: ModelJob,
    defined: Mapping[str, Step] | None,
    limit: float | None,
    binding: _Inputs,
    facts: list[_Fact],
    *,
    source: bytes | None = None,
    upto: int | None = None,
) -> tuple[ModelJob, _Build | None, bool]:
    recipe = job.recipe
    recipe_file: _Fact | None = None
    partial = False
    if isinstance(recipe, Path):
        from .study_file import _fail, read_study_file

        file = read_study_file(
            recipe,
            output_dir=job.output.parent,
            steps=defined,
            source=source,
            max_rows=job.max_rows,
            _binding=binding,
            _facts=facts,
            _recipe_upto=upto,
        )
        rows = file.jobs
        row = next(rows)
        if next(rows, None) is not None:
            _fail(
                file.document,
                "Use read_study_file to expand multiple rows",
                ("study", "vars"),
            )
        partial = file._recipe_partial
        if not row.recipe and not partial:
            _fail(file.document, "Expected a nonempty recipe list", ("recipe",))
        if job.model == {} and job._inputs is not None and job._inputs.recipe_source:
            raise ValueError(
                "The study plan does not retain the recipe's starting model"
            )
        if job.model:
            # SDK composition can supply a start separately to a list of steps.
            # A document with its own start must never replace that input.
            if row.model or file.settings or row.coordinates:
                _fail(file.document, "The job and the file both specify a start", ())
            recipe_file = {
                "kind": "recipe",
                "path": str(recipe),
                "sha256": file.sha256,
            }
            facts[:] = [recipe_file, *_declared_files(replace(job, recipe=()))]
            job = replace(
                job,
                recipe=row.recipe,
                _document=file.document,
                _written_step_paths=row._written_step_paths,
            )
        else:
            job = replace(
                job,
                model=row.model,
                recipe=row.recipe,
                _document=row._document,
                _study=row._study,
                _study_text=row._study_text,
                _written_step_paths=row._written_step_paths,
                coordinates=row.coordinates or job.coordinates,
            )
            if job._study is not None:
                job._study["coordinates"] = dict(job.coordinates)
                if job._study["settings"].get("metrics"):
                    job = replace(
                        job,
                        metrics=row.metrics,
                        price_equipment=row.price_equipment,
                        outputs=row.outputs,
                        time_outputs=row.time_outputs,
                    )
            facts[:] = _declared_files(job)
        recipe = job.recipe
        upto = None  # The draft reader already kept only the requested steps.
    if not isinstance(recipe, Sequence) or isinstance(recipe, (str, bytes, bytearray)):
        raise ValueError(
            f"Row {job.row!r} recipe must be a sequence of steps or a path"
        )
    if job._study is not None:
        from .study_file import _expansion

        if (
            not _same_typed(dict(job.coordinates), job._study["coordinates"])
            or _expansion(job.model, recipe) != job._study["expansion"]
        ):
            raise ValueError(f"Row {job.row!r} differs from its study expansion")
    if upto is not None:
        if upto > len(recipe):
            raise ValueError(f"Step {upto} is beyond this {len(recipe)}-step recipe")
        partial = upto < len(recipe)
        recipe = recipe[:upto]
    if not recipe:
        return (replace(job, recipe=()) if partial else job), None, partial
    steps = builtin_steps() if defined is None else defined
    document = job._document
    written_paths = job._written_step_paths or _written_step_paths(job._inputs)

    def reference(index: int, parameter: str, path: str | Path) -> str:
        relative = Path(path)
        binding.require(relative)
        source = {
            "kind": "step",
            "step": index,
            "parameter": parameter,
            "path": str(relative),
            **_written_path_fact(written_paths, index, parameter),
        }
        references.append(source)
        facts.append(source)
        return str(relative)

    references: list[_Fact] = []
    entries = (
        _map_recipe_files(recipe, steps, reference)
        if isinstance(recipe, Sequence) and not isinstance(recipe, (str, bytes))
        else []
    )
    _check_recipe(document, job.row, entries, steps)
    if job.build_steps or job.build_input_files:
        raise ValueError(
            f"Row {job.row!r} cannot combine a recipe with build_steps or build_input_files"
        )
    if job.libraries:
        raise ValueError(
            f"Row {job.row!r} recipe requires a self-contained starting model"
        )

    definitions = _used_steps(entries, steps)
    normalized = tuple(_input(entries, f"Row {job.row!r} recipe", files=True))
    for name, step in definitions.items():
        try:
            pickle.dumps(step)
        except (AttributeError, pickle.PickleError, TypeError) as error:
            raise ValueError(
                f"Recipe step {name!r} must be sendable to a worker"
            ) from error
    effective = replace(job, recipe=normalized)
    return (
        effective,
        _Build(
            _build_document,
            (
                normalized,
                definitions,
                tuple(_fact_path(fact) for fact in references),
                document,
                recipe_file,
            ),
            limit,
        ),
        partial,
    )


def _unstarted_build(
    record: _JobRecord, job: ModelJob, timeout: float | None, step: str | None = None
) -> _JobRecord:
    record["build"] = {
        "status": record["status"],
        "timeout": timeout,
        "duration": 0.0,
        "source": str(job.model) if isinstance(job.model, Path) else None,
        "step": step,
    }
    return record


def _reject_imported(job: ModelJob) -> None:
    if job._inputs is not None and job._inputs.imported:
        raise ValueError(f"Row {job.row!r} belongs to an imported plan")


def _prepare_jobs(
    rows: Sequence[ModelJob],
    steps: Mapping[str, Step] | None,
    processes: int,
    limit: float | None,
    *,
    inputs: _Grant | None = None,
    input_max_bytes: int | None = None,
    output_check: _OutputCheck | None = None,
) -> tuple[list[ModelJob], dict[str, _Build], dict[str, _JobRecord]]:
    """Authorize and freeze original sources before dispatch, even for refusals."""
    from netlab_model import Refused

    for job in rows:
        _reject_imported(job)
    binding = _Inputs.from_paths(inputs, max_bytes=input_max_bytes)
    prior = {job.row: job._inputs for job in rows if job._inputs is not None}
    inventory = {job.row: _declared_files(job) for job in rows}
    for facts in inventory.values():
        for fact in facts:
            binding.require(_fact_path(fact))

    plan = []
    builds = {}
    errors = {}
    for job in rows:
        try:
            if job._read_refusal:
                raise Refused(job._read_refusal)
            effective, build, _ = _build_request(
                job, steps, limit, binding, inventory[job.row]
            )
        except _AccessError:
            raise
        except ValueError as error:
            errors[job.row] = error
            plan.append(job)
        else:
            plan.append(effective)
            if build is not None:
                builds[job.row] = build

    covered = {path for job in plan for path, _ in _source_paths(job)}
    originals = dict.fromkeys(
        _fact_path(fact) for facts in inventory.values() for fact in facts
    )
    ready, refused, input_errors = _check_jobs(
        plan,
        processes,
        extra_inputs=(path for path in originals if path not in covered),
        locate_source=binding.location if binding.allowed is not None else None,
        output_check=output_check,
    )
    versions = _SourceVersions()
    for index, job in enumerate(ready):
        previous = prior.get(job.row)
        facts = []
        digests: dict[tuple[Path, bool], str] = {}
        step_paths: dict[Path, Path] = {}
        error = errors.get(job.row)
        error_step = None
        build = builds.get(job.row)
        for declared in inventory[job.row]:
            path = _fact_path(declared)
            kind = declared.get("kind")
            live_step = build is not None and kind == "step"
            step = None
            if build is not None and kind == "step":
                (step,) = build.arguments[0][cast(int, declared["step"])]
            failure = input_errors.get(path)
            if failure is not None:
                if job.row not in refused and error is None:
                    field = cast(str, kind or "build_input_files")
                    record = _refuse_path(job, path, (field,), failure)
                    if job.recipe:
                        record = _unstarted_build(record, job, limit, step)
                    refused[job.row] = record
                facts.append({**declared, "sha256": None})
                continue
            try:
                key = path, live_step
                digest = digests.get(key)
                if digest is None:
                    if live_step:
                        data, step_paths[path] = binding.read_step(path)
                        digest = _digest(data)
                    elif kind == "recipe" and "sha256" in declared:
                        digest = cast(str, declared["sha256"])
                    elif path != job.recipe or error is None:
                        digest = _digest(binding.read(path))
                    if digest is not None:
                        digests[key] = digest
                if digest is not None and declared.get("sha256", digest) != digest:
                    raise _located(
                        path, "input-changed", f"Input {path} changed since preparation"
                    )
            except Refused as failure:
                if error is None:
                    error = failure
                    error_step = step
                digest = None
            if digest is not None:
                first = versions.retain(binding, path, job.row, digest)
                if first is not None:
                    if error is None:
                        error = _located(
                            path,
                            "input-changed",
                            f"Input {path} changed since preparation of row {first.row!r} ({first.path})",
                        )
                        error_step = step
                    # The failed row stays bound to the version used by the study.
                    digest = first.digest
            resolved = step_paths.get(path) if live_step else None
            facts.append(
                {
                    **declared,
                    **({"path": str(resolved)} if resolved is not None else {}),
                    "sha256": digest,
                }
            )
        bound = replace(
            binding.with_files(facts), _step_paths=tuple(step_paths.items())
        )
        if build is not None and any(
            source != target for source, target in step_paths.items()
        ):
            # The worker opens the original paths for access checks and diagnostics.
            # The effective recipe carries the same paths as its sealed file facts.
            entries, definitions, *_ = build.arguments
            recipe = tuple(
                _map_recipe_files(
                    entries,
                    definitions,
                    lambda index, parameter, path, paths=step_paths: str(
                        paths.get(Path(path), path)
                    ),
                )
            )
            study = job._study
            if study is not None:
                from .study_file import _expansion

                study = {**study, "expansion": _expansion(job.model, recipe)}
            job = replace(job, recipe=recipe, _study=study)
        if previous is not None and previous.model_evidence is not None:
            bound = replace(bound, model_evidence=previous.model_evidence)
            if job.row not in refused and error is None:
                model, _ = previous.model_evidence
                message = None
                if previous.previously_refused:
                    message = "This study row was previously refused"
                elif model is None:
                    message = "The study plan has no verified model for this row"
                elif (
                    not isinstance(job.model, Path)
                    and previous.recipe_source is None
                    and job._study is None
                ) or any(not isinstance(lib, Path) for lib in job.libraries):
                    message = "The study plan does not retain the model or all of its source documents"
                elif facts != list(previous.files):
                    message = (
                        "The model inputs have changed since the study was prepared"
                    )
                if message is not None:
                    refused[job.row] = _refuse_input(job, "model", ValueError(message))
        ready[index] = replace(job, _inputs=bound)
        if job.row not in refused and error is not None:
            if isinstance(error, Refused):
                record = _error(job, error, input_changed_is_failure=True)
                if job.recipe:
                    record = _unstarted_build(record, job, limit, error_step)
            else:
                record = _refuse_input(job, "recipe", error)
            refused[job.row] = record
    return ready, builds, refused


def _preview_job(
    job: ModelJob,
    build: _Build | None,
    source: bytes | None,
    archive: Path | None = None,
    options: _Options | None = None,
    partial: bool = False,
    locate_coordinates: bool = True,
) -> tuple[
    Model | None,
    _JobRecord | None,
    _Trace | None,
    _Unused | None,
    list[dict],
    dict[tuple, Place],
]:
    from netlab_model import (
        Model,
        Refused,
        build_model,
        model_document,
        question_order,
        save_model,
    )

    trace = unused = None
    places = {}
    added: dict[tuple, Place] = {}
    names: dict[str, str] = {}
    try:
        if build is not None:
            model, failed, _, places, evidence = _build_document(
                job,
                *build.arguments,
                preview_model=True,
                source_override=source,
                preview_steps=options,
                locate_coordinates=locate_coordinates,
            )
            if failed is not None:
                return None, failed, None, None, [], {}
            assert isinstance(model, Model)
            trace = cast("_Trace", evidence["trace"])
            unused = cast("_Unused", evidence["unused"])
            added = cast("dict[tuple, Place]", evidence["added"])
            if job.max_rows is not None:
                # Steps build with the default limit. The run rebuilds with the job's.
                model = build_model(model_document(model), **_row_limit(job.max_rows))
        elif source is not None:
            assert isinstance(job.model, Path)
            model, files = _read_model_files(
                job.model,
                cast(tuple[Path, ...], job.libraries),
                job._inputs,
                source=source,
                max_rows=job.max_rows,
            )
            names = _source_names(model.sources, files)
        else:
            model, _, files = _prepare_model(replace(job, time_seed=None))
            names = _source_names(model.sources, files)
        model = _apply_time_seed(
            model, cast(tuple[str, ...], job.names), job.time_seed, partial=partial
        )
        _table_inputs(model, job)
        if not partial:
            question_order(model, job.names)
        warnings = _model_warnings(model, names)
        placed: list[Issue] = [
            {"rule": warning["code"], "message": "", "places": [warning["place"]]}
            for warning in warnings
        ]
        _restore_places(placed, places)
        if job._document is not None:
            from .study_file import _locate

            _locate(job._document, job, placed, coordinates=False)
        if archive is not None:
            save_model(model, archive)
            return None, None, trace, unused, warnings, added
    except _AccessError as error:
        failed = _error(job, _located(error.path, "input-access", str(error)))
        return None, failed, None, None, [], {}
    except Refused as error:
        record = _error(job, error)
        record["issues"] = _located_issues(record["issues"], names)
        _restore_places(record["issues"], places)
        return None, record, None, None, [], {}
    return model, None, trace, unused, warnings, added


def preview(
    job: ModelJob,
    *,
    steps: Mapping[str, Step] | None = None,
    upto: int | None = None,
    reuse: Path | None = None,
    on_step: Callable[[PreviewStep], None] | None = None,
    cancel: Event | None = None,
    build_timeout: float | None = None,
    inputs: _Grant | None = None,
    input_max_bytes: int | None = None,
    source: bytes | None = None,
    places: dict[tuple, Place] | None = None,
    _traces: dict[str, _Trace] | None = None,
    _unused: list[_Unused] | None = None,
    _warnings: list[dict] | None = None,
    _locate_coordinates: bool = True,
) -> Model:
    """Build and check the effective model of a job, without solving or publishing.

    ``source`` replaces the bytes of the recipe or model file of the job, such as
    with the unsaved text of an editor. With ``inputs``, only the listed files can
    be read, and the replaced file has to be among them. ``input_max_bytes`` limits
    the size of each file and of ``source``.

    ``upto`` builds through a one-based recipe step, with zero for the start.
    ``reuse`` is a directory of completed built-in step checkpoints. With reuse
    enabled, a Census cache miss requires ``upto`` and a deadline of at most
    600 seconds. Progress callbacks run in the calling process. Setting
    ``cancel`` stops a running build and raises ``concurrent.futures.CancelledError``.

    ``places`` is a dictionary that describes this call. ``preview`` empties it first
    and at success fills it with the places of what the ``add`` steps of a recipe
    wrote, in the recipe or in the file that a step names. Its keys are the paths in
    the model. A value that a later step changed is not there. After a refusal the
    dictionary is empty.
    """
    if places is not None:
        places.clear()
    from netlab_model import Refused, load_model

    from .results import _issue

    if not isinstance(job, ModelJob):
        raise ValueError("preview requires a ModelJob")
    _reject_imported(job)
    _validate_steps(steps)
    limit = _limit(build_timeout, "Build timeout")
    if upto is not None and (type(upto) is not int or upto < 0):
        raise ValueError("upto requires a nonnegative step number")
    if cancel is not None and cancel.is_set():
        raise CancelledError("Preview cancelled")
    binding = _Inputs.from_paths(inputs, max_bytes=input_max_bytes)
    recipe_overlay = isinstance(job.recipe, Path)
    if source is not None and (
        type(source) is not bytes or not (recipe_overlay or isinstance(job.model, Path))
    ):
        raise ValueError("source requires bytes and a named model or recipe path")

    facts = _declared_files(job)
    try:
        for fact in facts:
            binding.require(_fact_path(fact))
        prepared, build, partial = _build_request(
            job,
            steps,
            limit,
            binding,
            facts,
            source=source if recipe_overlay else None,
            upto=upto,
        )
    except _AccessError as error:
        refusal = _located(error.path, "input-access", str(error))
        raise InputError(map(_issue, refusal.refusals)) from None
    except Refused as error:
        raise InputError(map(_issue, error.refusals)) from None
    except ValueError as error:
        raise InputError(({"rule": "process-input", "message": str(error)},)) from error

    if reuse is not None and build is not None and steps is not None:
        known = builtin_steps()
        if any(
            known.get(name) is not step for name, step in build.arguments[1].items()
        ):
            raise ValueError("reuse requires built-in topology steps")
    prepared, failed = _normalize_job(prepared, default_workers=1)
    if failed is not None:
        raise InputError(failed["issues"])
    prepared = replace(prepared, _inputs=binding)
    model_overlay = None if recipe_overlay else source
    background = limit is not None or on_step is not None or cancel is not None
    if not background and reuse is None:
        model, failed, trace, unused, warnings, added = _preview_job(
            prepared,
            build,
            model_overlay,
            partial=partial,
            locate_coordinates=_locate_coordinates,
        )
    else:
        from .tasks import TaskQueue

        cache = Path(reuse).absolute() if reuse is not None else None
        if cache is not None:
            cache.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="netlab-preview-", dir=cache) as directory:
            work = Path(directory)
            archive = work / "prepared.model"
            progress = work / "progress.jsonl" if background else None
            options = _Options(
                cache,
                work,
                progress,
                upto is not None and limit is not None and limit <= 600,
            )
            if background:
                assert progress is not None
                watch = _Progress(progress, on_step, cancel)
                with TaskQueue(1) as queue:
                    future = queue.submit(
                        _preview_job,
                        prepared,
                        build,
                        model_overlay,
                        archive,
                        options,
                        partial,
                        locate_coordinates=_locate_coordinates,
                        timeout=limit,
                    )
                    watch.wait(future)
                    try:
                        model, failed, trace, unused, warnings, added = future.result()
                    except TimeoutError:
                        assert limit is not None
                        where = (
                            ""
                            if watch.active is None
                            else f" at step {watch.active.index} ({watch.active.name})"
                        )
                        issue: Issue = {
                            "rule": "timeout",
                            "message": f"Preview exceeded its {limit:g} s limit{where}",
                            "args": {
                                "step": "Preview"
                                if watch.active is None
                                else watch.active.name,
                                "seconds": limit,
                            },
                        }
                        raise InputError((issue,)) from None
                if failed is None:
                    model = load_model(archive)
            else:
                model, failed, trace, unused, warnings, added = _preview_job(
                    prepared,
                    build,
                    model_overlay,
                    options=options,
                    partial=partial,
                    locate_coordinates=_locate_coordinates,
                )
    if failed is not None:
        if failed["status"] == "failed":
            raise RuntimeError(failed["issues"][0]["message"])
        raise InputError(failed["issues"])
    assert model is not None
    if _traces is not None and trace is not None:
        _traces[job.row] = trace
    if _unused is not None and unused is not None:
        _unused.append(unused)
    if _warnings is not None:
        _warnings.extend(warnings)
    if places is not None:
        places.update(added)
    return model
