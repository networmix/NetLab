"""Build effective models with TopoGen, then run them as model jobs."""

from __future__ import annotations

import pickle
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

from .artifacts import run_packages
from .jobs import (
    ModelInput,
    ModelJob,
    _Build,
    _check_jobs,
    _error,
    _input,
    _JobRecord,
    _limit,
    _plain,
    _read_error,
    _read_input,
    _refuse_input,
    _refuse_path,
)
from .run_record import _digest, _file_inputs, _same_typed

if TYPE_CHECKING:
    from netlab_model import Document, Model, Place, Refused
    from netlab_topogen import Step

Recipe = Iterable[Mapping[str, Mapping[str, object]]]
_MISSING = object()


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


def _file_place(place: Place, inline_source: str | None) -> Place:
    if place.source == inline_source:
        return replace(place, key_path=("model", *place.key_path))
    return place


def _place_index(
    places: tuple[Place, ...], inline_source: str | None
) -> dict[str, dict]:
    # Match the generated model by model-relative path, but publish file paths.
    return {
        repr(_plain(place.key_path)): _plain(_file_place(place, inline_source))
        for place in places
    }


def _restore_places(issues: list[dict], authored: dict[str, dict]) -> None:
    for issue in issues:
        for place in issue.get("places", ()):
            if (
                place["source"] == "<records#1>"
                and (match := authored.get(repr(place["key_path"]))) is not None
            ):
                place.update(match)


def model_questions(
    start: Mapping[str, object] | Path,
    recipe: Recipe,
    steps: Mapping[str, Step],
    *,
    timeout: float | None = None,
    selectors: Iterable[str] = (),
) -> dict[str, str]:
    """Build a model and return the types for selectors or all canonical leaves.

    In a worker process and within one build deadline: a model file is read, a
    recipe runs on the built start with only the steps it uses, and the final
    model supplies the question types. A build past ``timeout``
    seconds is stopped and refused.
    """
    from .tasks import TaskQueue

    limit = _limit(timeout, "Build timeout")
    # As a job does: copy the start to a plain document or path for the worker.
    start = _input(start, "Model", files=True)
    if not isinstance(start, (Path, dict)):
        raise ValueError("Model must be a path or a document")
    entries = tuple(recipe)
    normalized = _input(entries, "Recipe", files=True)
    used = _used_steps(entries, steps)
    if not isinstance(selectors, Iterable) or isinstance(
        selectors, (str, bytes, Mapping)
    ):
        raise ValueError("selectors must be an iterable of question names")
    names = tuple(_input(tuple(selectors), "Selectors"))
    if not all(type(name) is str for name in names):
        raise ValueError("selectors must be question names")
    with TaskQueue(1) as queue:
        future = queue.submit(
            _model_questions, start, normalized, used, selectors=names, timeout=limit
        )
        try:
            return future.result()
        except TimeoutError:
            assert limit is not None
            raise ValueError(f"Build exceeded its {limit:g} s limit") from None


def _model_questions(
    start: Mapping[str, object] | Path,
    recipe: Sequence,
    steps: Mapping[str, Step],
    *,
    selectors: Iterable[str] = (),
) -> dict[str, str]:
    from netlab_model import build_model, read_model
    from netlab_topogen import run

    def prepare_start() -> Model:
        return read_model(start) if isinstance(start, Path) else build_model(start)

    try:
        if recipe:
            model, _ = run(recipe, steps=steps, start=prepare_start())
        else:
            model = prepare_start()
    except Exception as error:
        # The provider's refusal may not cross the process boundary as it is.
        raise ValueError(str(error)) from None
    if selectors:
        from .results import _resolve

        kinds = model.questions.column("type")
        selected = {}
        for selector in selectors:
            name = _resolve(model, selector)
            (row,) = model.questions.rows((name,))
            selected[selector] = str(kinds.value_at(int(row)))
        return selected
    return _question_types(model)


def _question_types(model: Model) -> dict[str, str]:
    table = model.questions
    groups = table.column("is_group")
    kinds = table.column("type")
    return {
        name: str(kinds.value_at(row))
        for row, name in enumerate(table.addresses)
        if not groups.value_at(row)
    }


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
    document: Document, index: int, step: str | int | float | None
) -> Place:
    from netlab_model import Index

    suffix = () if step is None else (step,)
    return document.place("recipe", Index(index), *suffix)


def _bad_entry(
    document: Document, index: int, message: str, step: str | int | float | None = None
) -> Refused:
    from netlab_model import Refusal, Refused

    label = f"Recipe entry {index + 1}" + ("" if step is None else f", step {step!r}")
    return Refused(
        (
            Refusal(
                "invalid-recipe",
                f"{label}: {message}",
                (_recipe_place(document, index, step),),
            ),
        )
    )


def _entry_error(
    document: Document, recipe: Iterable[object], steps: Mapping[str, Step]
) -> Refused | None:
    for index, entry in enumerate(recipe):
        if not isinstance(entry, Mapping):
            return _bad_entry(document, index, "expected a mapping of one step")
        if len(entry) != 1:
            names = ", ".join(map(str, entry)) or "none"
            return _bad_entry(document, index, f"expected one step, got {names}")
        ((name, parameters),) = entry.items()
        if not isinstance(name, str) or name not in steps:
            return _bad_entry(document, index, "not a registered step", name)
        if not isinstance(parameters, Mapping):
            return _bad_entry(document, index, "expected a parameter mapping", name)
    return None


def _build_document(
    job: ModelJob,
    recipe: Sequence[Mapping[str, Mapping[str, object]]],
    steps: Mapping[str, Step],
    file_inputs: tuple[Path, ...],
    recipe_document: Document | None = None,
    recipe_file: dict | None = None,
):
    from netlab_model import (
        Model,
        Refused,
        build_model,
        model_document,
        read_document,
        write_model,
    )
    from netlab_topogen import run

    places: tuple[Place, ...] = ()
    previous: Mapping[str, object] | None = None
    inputs = [] if recipe_file is None else [recipe_file]
    timings: list[dict] = []
    # TopoGen calls one step function per entry, in recipe order.
    returned = 0

    def track(name: str, function: Callable) -> Callable:
        def execute(model: Model, /, **parameters) -> Model:
            nonlocal places, previous, returned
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

    packages = run_packages(built=True)
    start = job.model
    inline_source = None
    starting = True
    start_digest: str | None = None

    def prepare_start() -> Model:
        nonlocal inline_source, places, previous, start_digest, starting
        authored = source = None
        if isinstance(start, Path):
            # One read: the recorded digest, the places and TopoGen's start
            # are the same bytes, even if the file is replaced meanwhile.
            source = str(start)
            authored = build_model(read_document(_read_input(start), name=source))
        elif recipe_document is not None:
            try:
                inline = recipe_document.part("model")
            except KeyError:
                pass  # The recipe has no explicit start.
            else:
                source = inline_source = inline.place().source
                authored = build_model(inline)
        if authored is None:
            assert not isinstance(start, Path)  # A path start is read above.
            authored = build_model(start)
        else:
            if source != inline_source:
                inputs.extend(_file_inputs(authored.sources, "model"))
            places = tuple(
                place
                for place in authored.places
                if place.line and place.source == source and place.key_path
            )
            if places:
                previous = model_document(authored)
        starting = False
        start_digest = _digest(write_model(authored).encode("utf-8"))
        return authored

    try:
        tracked = {
            name: replace(step, function=track(name, step.function))
            for name, step in steps.items()
        }
        model, build = run(recipe, steps=tracked, start=prepare_start())
    except Exception as error:
        if starting and inline_source is not None and isinstance(error, Refused):
            error = Refused(
                tuple(
                    replace(
                        issue,
                        places=tuple(
                            _file_place(place, inline_source) for place in issue.places
                        ),
                    )
                    for issue in error.refusals
                )
            )
        position = getattr(error, "recipe_position", None)
        step = None if position is None else position.name
        if isinstance(error, OSError) and error.filename is not None:
            path = Path(error.filename)
            if path in file_inputs:
                error = _read_error(path, error)
        # TopoGen reports invalid parameters and missing prerequisites with
        # TypeError or ValueError. Do not recast a failed postcondition.
        if recipe_document is not None and position is not None:
            if isinstance(error, Refused):
                place = _recipe_place(recipe_document, position.index, step)
                error = Refused(
                    tuple(
                        replace(issue, places=(*issue.places, place))
                        for issue in error.refusals
                    )
                )
            elif returned <= position.index and isinstance(
                error, (TypeError, ValueError)
            ):
                error = _bad_entry(recipe_document, position.index, str(error), step)
        # A failed recipe gives us no document against which to verify a
        # synthetic place. Keep only the file places the refusal already has.
        record = _error(job, error)
        return None, record, step, {}, {"input_files": inputs, "step_timings": timings}
    assert start_digest is not None
    for index, (entry, trace) in enumerate(zip(recipe, build, strict=True)):
        parameters = entry[trace["name"]]
        inputs.extend(
            {
                "kind": "step",
                "step": index,
                "parameter": parameter,
                "path": str(parameters[parameter]),
                "sha256": digest,
            }
            for parameter, digest in trace["input_digests"].items()
        )
    evidence = {
        "start_digest": start_digest,
        "model_digest": _digest(write_model(model).encode("utf-8")),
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
        _place_index(places, inline_source),
        evidence,
    )


def _public_steps() -> dict[str, Step]:
    import netlab_topogen

    return {
        name: getattr(netlab_topogen, name)
        for name in (
            "geography",
            "geography_from_census",
            "sites",
            "site_links",
            "traffic",
            "sizing",
            "ports",
            "wiring",
            "equipment",
        )
    }


def _read_recipe(
    path: Path, start: ModelInput, steps: Mapping[str, Step]
) -> tuple[ModelInput, Recipe, Document, dict]:
    from netlab_model import Refusal, Refused, read_document

    data = _read_input(path)
    document = read_document(data, name=str(path))
    row = document.data()
    assert isinstance(row, dict)

    def invalid(message: str, *places: Place) -> Refused:
        return Refused((Refusal("invalid-recipe", message, places),))

    if unknown := [key for key in row if key not in {"model", "recipe"}]:
        raise invalid(
            f"Unknown recipe file keys: {', '.join(map(str, unknown))}",
            *(document.place(key) for key in unknown),
        )
    recipe = row.get("recipe")
    if not isinstance(recipe, list) or not recipe:
        place = document.place("recipe") if "recipe" in row else document.place()
        raise invalid("'recipe' must be a nonempty list of TopoGen steps", place)
    if "model" in row:
        value = row["model"]
        if isinstance(value, str) and value:
            start = path.parent / value
        elif isinstance(value, dict):
            # The worker builds the located inline part of this document.
            start = {}
        else:
            raise invalid(
                "'model' must be a path or a model document", document.place("model")
            )
    entries = []
    for entry in recipe:
        if not isinstance(entry, dict):
            entries.append(entry)
            continue
        resolved = {}
        for name, parameters in entry.items():
            if (
                isinstance(name, str)
                and (step := steps.get(name)) is not None
                and isinstance(parameters, dict)
            ):
                parameters = {
                    key: str(path.parent / value)
                    if key in step.files and isinstance(value, str) and value
                    else value
                    for key, value in parameters.items()
                }
            resolved[name] = parameters
        entries.append(resolved)
    return (
        start,
        entries,
        document,
        {
            "kind": "recipe",
            "path": str(path),
            "sha256": _digest(data),
        },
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


def _prepare_jobs(
    rows: Sequence[ModelJob],
    steps: Mapping[str, Step] | None,
    processes: int,
    limit: float | None,
) -> tuple[list[ModelJob], dict[str, _Build], dict[str, _JobRecord]]:
    """Prepare recipes and validate the inputs and destinations of the whole batch."""
    from netlab_model import Refused

    plan = []
    inputs = []
    builds = {}
    read_errors: dict[str, Refused] = {}
    recipe_errors: dict[str, Exception] = {}
    recipe_files: dict[str, list[tuple[Path, str, str]]] = {}
    for job in rows:
        recipe_input = job.recipe
        recipe_document = None
        recipe_file = None
        if not isinstance(recipe_input, (Path, Sequence)) or isinstance(
            recipe_input, (str, bytes, bytearray)
        ):
            plan.append(replace(job, recipe=()))
            recipe_errors[job.row] = ValueError(
                f"Row {job.row!r} recipe must be a sequence of steps or a path"
            )
            continue
        if not isinstance(recipe_input, Path) and not recipe_input:
            plan.append(job)
            continue
        if steps is None:
            steps = _public_steps()
        if isinstance(recipe_input, Path):
            inputs.append(recipe_input)
            try:
                start, recipe_input, recipe_document, recipe_file = _read_recipe(
                    recipe_input, job.model, steps
                )
            except Refused as error:
                read_errors[job.row] = error
                plan.append(job)
                continue
            job = replace(job, model=start)
        plan.append(job if isinstance(job.recipe, Path) else replace(job, recipe=()))
        recipe = tuple(recipe_input)
        definitions = _used_steps(recipe, steps)
        file_inputs = []
        # Include every declared file even when another argument refuses the row.
        for entry in recipe:
            if not isinstance(entry, Mapping):
                continue
            for name, parameters in entry.items():
                if (step := steps.get(name)) is None:
                    continue
                if isinstance(parameters, Mapping):
                    for key in step.files:
                        path = parameters.get(key)
                        if isinstance(path, (str, Path)):
                            file_path = Path(path)
                            file_inputs.append(file_path)
                            recipe_files.setdefault(job.row, []).append(
                                (file_path, name, key)
                            )
        inputs.extend(file_inputs)
        if recipe_document is not None:
            if (error := _entry_error(recipe_document, recipe, steps)) is not None:
                read_errors[job.row] = error
                continue
        try:
            if job.build_steps or job.build_input_files:
                raise ValueError(
                    f"Row {job.row!r} cannot combine a recipe with build_steps or build_input_files"
                )
            if isinstance(job.libraries, Sequence) and job.libraries:
                raise ValueError(
                    f"Row {job.row!r} recipe requires a self-contained starting model"
                )
            normalized = _input(recipe, f"Row {job.row!r} recipe", files=True)
            if not isinstance(job.recipe, Path):
                plan[-1] = replace(job, recipe=tuple(normalized))
            for name, step in definitions.items():
                try:
                    pickle.dumps(step)
                except (AttributeError, pickle.PickleError, TypeError) as error:
                    raise ValueError(
                        f"Recipe step {name!r} must be sendable to a worker"
                    ) from error
        except ValueError as error:
            recipe_errors[job.row] = error
        else:
            builds[job.row] = _Build(
                _build_document,
                (
                    normalized,
                    definitions,
                    tuple(file_inputs),
                    recipe_document,
                    recipe_file,
                ),
                limit,
            )
    ready, refused, input_errors = _check_jobs(plan, processes, extra_inputs=inputs)
    for job in ready:
        if job.row in refused:
            continue
        if (failure := read_errors.get(job.row)) is not None:
            refused[job.row] = _unstarted_build(_error(job, failure), job, limit)
            continue
        if (error := recipe_errors.get(job.row)) is not None:
            refused[job.row] = _refuse_input(job, "recipe", error)
            continue
        for path, step_name, parameter in recipe_files.get(job.row, ()):
            if path in input_errors:
                record = _refuse_path(
                    job, path, ("recipe", step_name, parameter), input_errors[path]
                )
                refused[job.row] = _unstarted_build(record, job, limit, step_name)
                break
    return ready, builds, refused
