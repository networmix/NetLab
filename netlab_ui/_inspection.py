"""Read models and records in child processes with a time limit and a memory limit."""

from __future__ import annotations

import gc
import json
import os
import pickle
import tempfile
from base64 import b64decode, b64encode
from collections import Counter, deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import closing, contextmanager, suppress
from dataclasses import asdict
from functools import partial
from importlib import import_module
from math import isfinite
from multiprocessing import get_context, parent_process
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Condition, Event, Lock, Thread, Timer
from time import monotonic
from typing import Any, BinaryIO, TypeGuard
from zlib import compress, decompress

from ._editor_reply import MAX_VIEW_BYTES, editor_json
from ._project_files import MAX_SOURCE, Artifact, ProjectFiles, digest, file_kind
from ._worker_limits import (
    PROCESS_MEMORY,
    check_worker,
    close_worker,
    enter_worker,
    stop_worker,
    worker_memory,
)
from .errors import WorkspaceError

MAX_STUDY_BYTES = 32 * 1024 * 1024
INSPECTION_SECONDS = 15
_RUN_OPEN_SECONDS = 60
# A record whose first page came from the cache is read after this time without a question.
_PAUSE_SECONDS = 0.5
_READ = {"read": True}
_UNREAD = {"unread": True}
_RUN_DELAY_SECONDS = 90
SCREEN_MEMORY = 12 * 1024**3
SCREEN_SECONDS = 300
_IDLE_READER_MEMORY = 1024**3
_MAX_COMMAND_BYTES = 64 * 1024
_TARGETS = 3


def _encode(value: Any, *, ascii_only: bool = True) -> bytes:
    return json.dumps(
        value, ensure_ascii=ascii_only, allow_nan=False, separators=(",", ":")
    ).encode("utf-8", "backslashreplace")


def _pack_screen_questions(row: dict) -> dict:
    """Keep the per-record comparison definitions packed in the workspace cache."""
    facts, inventory = row["question_facts"], row["question_inventory"]
    packed = b64encode(compress(_encode([facts, inventory]), level=1)).decode("ascii")
    return {
        **row,
        "question_facts": {},
        "question_inventory": {},
        "_packed_questions": packed,
    }


def _unpack_screen_questions(row: dict, *, compare: bool) -> dict:
    packed = row.get("_packed_questions")
    if packed is None or not compare:
        return row
    facts, inventory = json.loads(decompress(b64decode(packed)))
    return {**row, "question_facts": facts, "question_inventory": inventory}


def _source_names(model: Any, files: Sequence[str]) -> dict[str, str]:
    """Name the file that each source of a model was copied from: itself, then its libraries.

    A model that a recipe or a row of a study made has no such file.
    """
    sources = model.sources
    if len(sources) != len(files) or len({one.name for one in sources}) != len(files):
        return {}
    if any(
        source.library != (index > 0) or source.part or source.data is None
        for index, source in enumerate(sources)
    ):
        return {}
    return {source.name: file for source, file in zip(sources, files, strict=True)}


def _read_run(path: Path) -> Any:
    from netlab import read_run
    from netlab.views import screen_cache

    with screen_cache.record_allocations():
        return read_run(path)


def _snapshot(artifact: Artifact, target: Path) -> str:
    try:
        with target.open("xb") as stream:
            return artifact.read(stream)
    except WorkspaceError as error:
        updated = _artifact_error(error, artifact)
        if updated is error:
            raise
        raise updated from error
    except OSError as error:
        raise WorkspaceError(
            f"Could not stage {artifact.path}: {error}",
            code="snapshot_failed",
            status=503,
            files=(artifact.path,),
        ) from error


def _compared_failures(before: Artifact, staging: Path, after: Artifact) -> dict:
    """The figures and the rows of each list of the first record beside the second."""
    from netlab import RecordError
    from netlab.views import compared_failures

    runs = []
    for number, artifact in enumerate((before, after)):
        target = staging / f"{number}.run.json"
        _snapshot(artifact, target)
        try:
            runs.append(_read_run(target))
        except RecordError as error:
            message = error.without_outer_location(target)
            raise WorkspaceError(
                message,
                code=error.issue["rule"],
                issues=[{**error.issue, "message": message}],
            ).for_file(artifact.path) from error
    found = compared_failures(*runs)
    for listed in found["lists"]:
        # A list has one column for the second record: its loss, or its fullest link.
        shown = "case", "after", "their_after", "fullest", "their_fullest"
        listed["rows"] = [
            {name: row[name] for name in shown if name in row} for row in listed["rows"]
        ]
    return {**found, "revisions": [run.content_sha256 for run in runs]}


def _source(artifact: Artifact, staging: Path, header: dict) -> dict:
    size = artifact.stamp[2]
    revision = None
    is_input = header["kind"] == "input"
    archive = is_input and artifact.path.suffix == ".zip"
    if size <= MAX_SOURCE and not archive:
        target = staging / artifact.path.name
        revision = _snapshot(artifact, target)
        try:
            data = target.read_bytes()
            contents = data.decode("utf-8")
        except UnicodeDecodeError as error:
            raise WorkspaceError("the source is not valid UTF-8.").for_file(
                artifact.path
            ) from error
        editable = {
            "sha256": revision,
            "text": contents,
            "study": not is_input
            and _declares_study(
                _model_root(data, artifact.path.name), artifact.path.name
            ),
        }
        view = {**header, "text": contents, "study": editable["study"]}
        if len(editor_json(view)) <= MAX_VIEW_BYTES:
            return editable

    if revision is None:
        revision = artifact.read()
    return {"sha256": revision, "size": size, "text": None, "study": False}


def study_rows(job: Any, inputs: Any, text: bytes | None = None) -> tuple:
    """Expand a file that declares its own rows, with the caller's auxiliary files."""
    netlab = import_module("netlab")
    from netlab.views import prepare_study_input

    return prepare_study_input(
        job, inputs=inputs, steps=netlab.builtin_steps(), source=text
    )


def _uses_census(recipe: object) -> bool:
    return isinstance(recipe, (list, tuple)) and any(
        isinstance(step, Mapping) and len(step) == 1 and "geography_from_census" in step
        for step in recipe
    )


@contextmanager
def _built_steps(census: bool, built: str | None) -> Iterator:
    """Lend a check the steps that a person had built, and keep none of its own.

    Without them NetLab refuses a Census step at once and does not start its build.
    """
    if built is None or not census:
        yield None
        return
    netlab = import_module("netlab")
    with tempfile.TemporaryDirectory() as directory:
        for path in Path(built).glob("*.zip"):
            os.link(path, Path(directory, path.name))
        try:
            yield Path(directory)
        except netlab.InputError as error:
            if [issue["rule"] for issue in error.issues] != ["explicit-build"]:
                raise
            said = "The map from Census data has not been built."
            raise netlab.InputError([{**error.issues[0], "message": said}]) from None


def _draft(
    job: Any,
    inputs: Any,
    text: bytes | None,
    row: int,
    *,
    build_timeout: int | None,
    upto: int | None = None,
    built: str | None = None,
    check_report: bool = False,
    metric_choices: bool = False,
    expanded_inputs: dict | None = None,
    places: dict | None = None,
) -> tuple[Any, dict]:
    """Build one row of a file and list the rows it declares."""
    rows, prepared = study_rows(job, inputs, text)
    if rows is None:
        row = 0
    elif row >= len(rows):
        raise WorkspaceError("The study has no such row.", code="row_not_found")
    selected = job if rows is None else rows[row]
    census = _uses_census(selected.recipe)
    model = _draft_model(
        selected,
        expanded_inputs if rows is not None and expanded_inputs is not None else inputs,
        text if rows is None else None,
        build_timeout,
        upto,
        built,
        places,
    )
    report = {}
    if check_report and upto is None:
        from netlab.views import study_row_report_view

        report = study_row_report_view(
            selected,
            model,
            include_choices=metric_choices,
            include_selection=prepared.get("check_inferred_report", False),
        )
    declared = prepared["rows"]
    return model, {
        **report,
        "census": census,
        "rows": [
            {key: row[key] for key in ("name", "label", "coordinates")}
            for row in declared
        ]
        if declared is not None
        else None,
    }


def _draft_model(
    job: Any,
    inputs: Any,
    text: bytes | None,
    build_timeout: int | None,
    upto: int | None,
    built: str | None,
    places: dict | None = None,
) -> Any:
    netlab = import_module("netlab")
    with _built_steps(_uses_census(job.recipe), built) as reuse:
        return netlab.preview(
            job,
            source=text,
            inputs=inputs,
            steps=netlab.builtin_steps(),
            build_timeout=build_timeout,
            upto=upto,
            reuse=reuse,
            places=places,
        )


def _build(text: bytes, job: Any, inputs: Any, options: dict) -> dict:
    """Build every step of a draft, and keep them for its later checks."""
    netlab = import_module("netlab")
    rows, _ = study_rows(job, inputs, text)
    row = options["row"]
    if rows is None or row >= len(rows) or not isinstance(rows[row].recipe, tuple):
        raise WorkspaceError("This model has no steps to build.")
    total = len(rows[row].recipe)

    def note(step: Any) -> None:
        with open(options["progress"], "a", encoding="utf-8") as stream:
            said = {"index": step.index, "name": step.name, "total": total}
            stream.write(json.dumps(said) + "\n")

    netlab.preview(
        rows[row],
        inputs=inputs,
        steps=netlab.builtin_steps(),
        upto=total,
        reuse=Path(options["built"]),
        on_step=note,
        build_timeout=options["build_timeout"],
    )
    return {}


def _model_root(text: bytes, name: str) -> dict:
    from netlab_model import Refused, read_document

    try:
        root = read_document(text, name=name).data()
    except Refused:
        # The file still opens for repair, and its preview reports the refusal.
        return {}
    return root if isinstance(root, dict) else {}


def _declares_study(root: dict, name: str) -> bool:
    """Tell a file that runs as a whole from a model with settings of its own."""
    return "study" in root or ("recipe" in root and file_kind(name) != "recipe")


def _changes(text: bytes, job: Any, inputs: Any, options: dict) -> dict:
    """Compare one row of a draft with the row of the same coordinates in its file."""
    from ._changes import model_changes

    row = options.get("row", 0)
    limits = {name: options[name] for name in ("build_timeout", "built")}
    after, rows = _draft(job, inputs, text, row, **limits)
    saved = options["before"].encode()
    _, prepared = study_rows(job, inputs, saved)
    ours, theirs = rows["rows"], prepared["rows"]
    own = {} if ours is None else ours[row]["coordinates"]
    known = [{}] if theirs is None else [one["coordinates"] for one in theirs]
    if own not in known:
        return {"total": None, "changes": []}
    before, _ = _draft(job, inputs, saved, known.index(own), **limits)
    return model_changes(before, after)


def _missing_time(error: Exception) -> str | None:
    """What a refusal says when all that the model lacks is a time of the simulation."""
    from netlab_model import Refused

    from ._drawing import SIMULATION_TIMES

    if not isinstance(error, Refused):
        return None
    for one in error.refusals:
        fields = {place.key_path[-1] for place in one.places if place.key_path}
        if one.rule != "missing-fact" or not fields or fields - SIMULATION_TIMES:
            return None
    return "; ".join(one.message for one in error.refusals)


def _proposal(text: bytes, job: Any, inputs: Any, options: dict) -> tuple:
    """The model of a draft and the question that follows its failures over time.

    A model without the times of a simulation gives no question but what it lacks.
    """
    from netlab_model import Refused

    from netlab import failure_over_time

    jobs, prepared = study_rows(job, inputs, text)
    declared, row = prepared["rows"], 0
    if declared is not None:
        names = [one["name"] for one in declared]
        if options["name"] not in names:
            raise WorkspaceError(f"The file has no variant {options['name']} now.")
        row = names.index(options["name"])
    limits = {name: options[name] for name in ("build_timeout", "built")}
    model, _ = _draft(job, inputs, text, row, **limits)
    own = None if jobs is None else jobs[row]
    about = {
        "study": own is not None,
        "row": row,
        "missing": None,
    }
    about |= _recorded_changes(model, own, options)
    try:
        found = failure_over_time(model, options["question"], options.get("causes"))
    except Refused as error:
        if (missing := _missing_time(error)) is None:
            raise
        return model, None, about | {"missing": missing}
    needed = [f"{one.field} on {one.target!r}" for one in found.times if one.required]
    missing = f"Write {', '.join(needed)}" if needed else None
    return model, found, about | {"missing": missing}


def _place(section: str, address: str, field: str | None) -> list[str]:
    """Where the document has an element. Its groups have the section inside them."""
    *groups, name = address.split("/")
    inner = [step for group in groups for step in (group, section)]
    return [section, *inner, name, *(field.split(".") if field else ())]


def _recorded_changes(model: Any, job: Any, options: dict) -> dict:
    from netlab_model import build_model, read_document

    from netlab import study_changes

    from ._changes import model_changes

    compared = (
        {"_study_changes": study_changes(options["recorded_study"], job)}
        if "recorded_study" in options
        else {}
    )
    if "recorded_model" not in options:
        return compared
    before = build_model(
        read_document(options["recorded_model"], name="<recorded model>")
    )
    return {
        **compared,
        "_effective_changes": model_changes(
            before,
            model,
            omit_additions=frozenset({"questions", "failures"}),
            group_fields=True,
        ),
    }


def _check_over_time(text: bytes, job: Any, inputs: Any, options: dict) -> dict:
    """Let the simulator refuse the question that a draft would get."""
    from netlab_model import Refused

    from netlab import check_failure_over_time

    counted = Path(options["progress"])

    def progress(checked: int, total: int) -> None:
        written = counted.with_suffix(".new")
        written.write_text(f"{checked} {total}", encoding="ascii")
        written.replace(counted)

    model, found, about = _proposal(text, job, inputs, options)
    if about["missing"] is None:
        try:
            check_failure_over_time(model, found, progress=progress)
        except Refused as error:
            if (missing := _missing_time(error)) is None:
                raise
            about["missing"] = missing
    return about


def _over_time(text: bytes, job: Any, inputs: Any, options: dict) -> dict:
    """Name the question that follows failures of a draft over time, and its changes."""
    from netlab_model import fields

    from ._changes import _plain

    _, found, about = _proposal(text, job, inputs, options)
    if about["missing"] is not None:
        return about
    parts = (one.path.split(".", 1) + [one.label] for one in fields())
    known = {part[1]: (part[0], part[-1]) for part in parts if len(part) == 3}
    # Most nodes have the same times, so each value is told once with what has it.
    times: dict[tuple, list[str]] = {}
    for one in found.times:
        key = one.field, one.value, one.unit, one.stated
        times.setdefault(key, []).append(one.target)
    return {
        **about,
        "question": found.question,
        "exists": found.exists,
        "runs": found.runs,
        "convergence": _plain(found.convergence),
        "changes": [
            {
                "path": _place(one.kind, one.address, one.field),
                "value": _plain(one.after),
            }
            for one in found.changes
        ],
        "times": [
            {
                "field": field,
                "label": known[field][1] if field in known else field,
                "value": _plain(value),
                "unit": unit,
                "stated": stated,
                "targets": targets[:_TARGETS],
                "count": len(targets),
            }
            for (field, value, unit, stated), targets in times.items()
        ],
    }


def _read_topology_list(text: bytes, options: dict) -> dict:
    from netlab_topogen import LinkImportError, read_links

    try:
        imported = read_links(text, **options)
    except LinkImportError as error:
        raise WorkspaceError(
            str(error),
            issues=[
                {
                    "rule": "link_list",
                    "message": str(error),
                    "line": error.line,
                }
            ],
        ) from error
    network = imported.document["network"]
    missing = Counter(item.field for item in imported.missing)
    return {
        "document": imported.document,
        "format": imported.format,
        "missing": [asdict(measurement) for measurement in imported.missing],
        "places": [asdict(place) for place in imported.places],
        "counts": {
            "nodes": len(network["nodes"]),
            "links": len(network["links"]),
            "missing": {field: missing[field] for field in ("coordinates", "capacity")},
        },
    }


def _render(operation: str, values: tuple) -> dict:
    if operation == "recipe_inputs":
        from netlab.study_file import recipe_input_names

        text, name = values
        return {"names": recipe_input_names(text, name=name)}
    if operation == "import_list":
        return _read_topology_list(*values)
    if operation == "study_rows":
        jobs, prepared = study_rows(*values)
        rows = prepared["rows"]
        return {
            "rows": [
                {"name": row["name"], "coordinates": row["coordinates"]} for row in rows
            ]
            if rows is not None
            else None,
            "report": prepared["report"],
            "census": any(_uses_census(job.recipe) for job in jobs or ()),
        }
    if operation == "changes":
        return _changes(*values)
    if operation == "over_time":
        return _over_time(*values)
    if operation == "check_over_time":
        return _check_over_time(*values)
    if operation == "build":
        return _build(*values)
    if operation == "draft_variants":
        from netlab.views import study_variant_rows_view

        text, job, _, _ = values
        return study_variant_rows_view(text, name=str(job.model))
    if operation == "check_file":
        job, inputs, options = values
        model, declared = _draft(job, inputs, None, 0, **options)
        rows = declared["rows"]
        return {
            "study": rows is not None,
            "census": declared["census"],
            "rows": len(rows or ()),
            "questions": import_module("netlab.views").questions_view(model),
        }
    if operation in {"validate", "validate_row", "drawing", "preview_cable_routes"}:
        text, job, inputs, *extra = values
        options = dict(extra[-1]) if extra else {}
        row = options.pop("row", 0)
        upto = options.pop("upto", None)
        metric_choices = options.pop("metric_choices", False)
        added: dict = {}
        model, rows = _draft(
            job,
            inputs,
            text,
            row,
            build_timeout=options.pop("build_timeout"),
            upto=upto,
            built=options.pop("built"),
            check_report=operation in {"drawing", "validate_row"},
            metric_choices=operation == "drawing" or metric_choices,
            expanded_inputs=options.pop("expanded_inputs", None),
            places=added,
        )
        if operation == "validate":
            return {
                "study": _declares_study(
                    _model_root(text, job.model.name), job.model.name
                )
            }
        if operation in {"drawing", "validate_row"}:
            from ._drawing import drawing, editor_warnings

            files = [str(path) for path in (job.model, *job.libraries)]
            names = _source_names(model, files)
            if operation == "validate_row":
                from netlab.views import fabric_optics_view

                return {
                    "study": rows["rows"] is not None,
                    "warnings": editor_warnings(model, names),
                    "fabric_optics": fabric_optics_view(model),
                    **{
                        name: rows[name]
                        for name in (
                            "metric_choices",
                            "report_issues",
                            "_report_selection",
                        )
                        if name in rows
                    },
                }
            return {
                **drawing(
                    model,
                    names,
                    added=added,
                    compare_capacity=options.pop("compare_capacity", False),
                ),
                **rows,
                "row": row if rows["rows"] is not None else 0,
            }
        from netlab.views import cable_routes_view

        return cable_routes_view(model, **options)

    if operation in {"plan", "plan_source"}:
        from netlab import read_plan
        from netlab.views import screen_report

        artifact, *options, staging = values
        target = staging / "plan.json"
        revision = _snapshot(artifact, target)
        plan = read_plan(target)
        if operation == "plan_source":
            row, receipt = options
            receipts = plan.receipts
            if row is not None and (
                row not in receipts
                or (receipt is not None and receipts[row] != receipt)
            ):
                return {
                    "revision": revision,
                    "text": None,
                    "input_files": [],
                    "rows": [],
                }
            text = plan.model_text(row)
            choices = (
                [name for name in receipts if plan.model_text(name) is not None]
                if text is None and row is None
                else []
            )
            if text is None and not choices and receipt is None:
                text, choices = _published_plan_source(plan, artifact, row, staging)
            artifact.check()
            return {
                "revision": revision,
                "text": text,
                "input_files": plan.input_files
                if row is None
                else plan.row_input_files(row),
                "rows": choices,
            }
        screen = {
            "input_files": plan.input_files,
            "sources": _plan_sources(plan),
            "report": screen_report(
                plan.report,
                title=artifact.path.parent.name,
                coordinates={job.row: job.coordinates for job in plan.rows},
            ),
            "records": [
                (job.row, str(path), plan.receipts.get(job.row), job.coordinates)
                for job, path in zip(plan.rows, plan.publications, strict=True)
            ],
        }
        artifact.check()
        return {"revision": revision, "screen": screen}
    if operation in {"screen_summary", "screen_view", "screen_composition"}:
        return _screen(operation, values)
    if operation == "model_differences":
        return _model_differences(*values)
    if operation == "screen_network":
        from netlab.views import screen_cache

        from ._changes import network_changes

        directory, *digests = values
        before, after = (screen_cache.read_network(one, directory) for one in digests)
        if before is None or after is None:
            raise ValueError("The checked network is unavailable")
        return network_changes(before, after)
    if operation == "compare_failures":
        return _compared_failures(*values)
    if operation == "source":
        return _source(*values)
    if operation == "revision":
        return {"sha256": values[0].read()}
    if operation in {"input", "model_source"}:
        artifact, staging = values
        target = staging / artifact.path.name
        sha256 = _snapshot(artifact, target)
        classify = operation == "model_source" or artifact.stamp[2] <= MAX_SOURCE
        root = _model_root(target.read_bytes(), target.name) if classify else {}
        return {
            "sha256": sha256,
            "study": _declares_study(root, target.name),
            "census": _uses_census(root.get("recipe")),
        }
    if operation == "revisions":
        return {"sha256": [artifact.read() for artifact in values[0]]}
    if operation == "input_versions":
        revisions = []
        for artifact, text_limit in values[0]:
            revision = lines = None
            try:
                if text_limit and artifact.stamp[2] <= text_limit:
                    files = ProjectFiles(artifact.root)
                    try:
                        if files.identity == artifact.identity:
                            data = files.read(
                                artifact.relative, text_limit, parent=artifact.parent
                            )
                            revision = digest(data)
                            try:
                                lines = len(data.decode("utf-8").splitlines())
                            except UnicodeDecodeError:
                                pass
                    finally:
                        files.close()
                else:
                    revision = artifact.read()
                artifact.check()
            except (OSError, WorkspaceError):
                revision = lines = None
            revisions.append(
                (None if revision is None else f"sha256:{revision}", lines)
            )
        return {"versions": revisions}

    raise WorkspaceError("Unknown inspection operation.")


def _screen(operation: str, values: tuple) -> dict:
    from netlab import RecordError
    from netlab.views import (
        ScreenConflict,
        ScreenReading,
        ScreenRecordConflict,
        ScreenStudy,
        failure_population_view,
        screen_cache,
        screen_summary,
        study_view,
        table_view,
        variants_view,
    )

    staging, *args = values

    def checked(
        artifact: Artifact,
        revision: str | None,
        receipt: str | None = None,
        *,
        staged: str | None = None,
    ) -> Any:
        target = staging / "screen.run.json"
        try:
            file_sha256 = staged or _snapshot(artifact, target)
            if revision is not None and file_sha256 != revision:
                raise ScreenConflict("Records changed")
            try:
                run = _read_run(target)
            except RecordError as error:
                message = error.without_outer_location(target)
                raise WorkspaceError(
                    message,
                    code=error.issue["rule"],
                    issues=[{**error.issue, "message": message}],
                ).for_file(artifact.path) from error
            if receipt is not None and run.content_sha256 != receipt:
                if operation == "screen_summary":
                    raise WorkspaceError(
                        "The record does not match the plan receipt.",
                        code="record-foreign",
                        issues=[
                            {
                                "args": {
                                    "expected": receipt,
                                    "actual": run.content_sha256,
                                }
                            }
                        ],
                        status=409,
                    ).for_file(artifact.path)
                raise ScreenConflict("The record does not match the plan receipt")
            artifact.check()
            return run, file_sha256
        finally:
            target.unlink(missing_ok=True)

    try:
        if operation == "screen_composition":
            artifact, revision, receipt, summary = args
            cached = screen_cache.read_part("composition", revision, receipt)
            if cached is not None:
                artifact.check()
                return cached
            with screen_cache.record_allocations():
                run, file_sha256 = checked(artifact, revision, receipt)
                result = failure_population_view(run, summary)
            screen_cache.write_part("composition", file_sha256, receipt, result)
            return result
        if operation == "screen_summary":
            artifact, revision, receipt, report, *directory = args
            target = staging / "screen.run.json"

            def lacks_network(model: str | None) -> TypeGuard[str]:
                """Whether a comparison would not find the network of this record."""
                return (
                    bool(directory)
                    and model is not None
                    and screen_cache.read_network(model, directory[0]) is None
                )

            file_sha256 = _snapshot(artifact, target)
            try:
                if revision is not None and file_sha256 != revision:
                    raise ScreenConflict("Records changed")
                cached = screen_cache.read_summary(file_sha256, report, receipt)
                if cached is not None and not lacks_network(cached.get("model_digest")):
                    return _pack_screen_questions(cached)
                with screen_cache.record_allocations():
                    try:
                        run, _ = checked(
                            artifact, file_sha256, receipt, staged=file_sha256
                        )
                    except WorkspaceError as error:
                        if receipt is not None:
                            # The workspace needs the checked file's identity even on refusal.
                            error.issues.append({"_file_sha256": file_sha256})
                        raise
                    packed = cached or {
                        **screen_summary(run, report=report),
                        "_file_sha256": file_sha256,
                    }
                    model = packed.get("model_digest")
                    if lacks_network(model):
                        network = screen_cache.network_facts(run.model)
                        screen_cache.write_network(model, directory[0], network)
                if cached is None:
                    screen_cache.write_summary(file_sha256, report, packed)
                return _pack_screen_questions(packed)
            finally:
                target.unlink(missing_ok=True)
        (
            action,
            request,
            rows,
            expected,
            report,
            running,
            artifacts,
            plan_receipts,
            unavailable,
        ) = args
        study = ScreenStudy.from_summaries(
            (
                _unpack_screen_questions(row, compare=action == "variants")
                for row in rows
            ),
            expected=expected,
            report=report,
            plan_receipts=plan_receipts,
            running=running,
            unavailable=unavailable,
        )
        current = None

        def load(revision: str) -> Any:
            nonlocal current
            if revision not in artifacts:
                raise ScreenConflict("Records changed")
            if current is None or current.content_sha256 != revision:
                current = None
                current, _ = checked(*artifacts[revision], receipt=revision)
            return current

        def loads(revisions: set[str]) -> dict[str, dict]:
            snapshots = {}
            for revision in revisions:
                if revision not in artifacts:
                    raise ScreenConflict("Records changed")
                artifact, file_sha256 = artifacts[revision]
                stored = screen_cache.read_part("loads", file_sha256, revision)
                if stored is not None:
                    artifact.check()
                else:
                    with screen_cache.record_allocations():
                        run, file_sha256 = checked(
                            artifact, file_sha256, receipt=revision
                        )
                        stored = screen_cache.cache_link_loads(
                            run, file_sha256, revision
                        )
                snapshots[revision] = stored
            return snapshots

        if action == "study":
            return study_view(study, load=load, **request)
        if action == "variants":
            pending: set[tuple[str, str]] = set()
            if (beside := request.pop("other", None)) is not None:
                rows, expected, report, plan_receipts, unavailable, running = beside
                known = request.pop("_network_results", {})

                def compare_networks(before: str, after: str) -> dict | None:
                    left, right = (before, after) if before < after else (after, before)
                    pair = (left, right)
                    result = known.get(pair)
                    if result is None and pair not in pending:
                        result = screen_cache.read_part(
                            "network-v1", left + right, right
                        )
                        if result is not None:
                            known[pair] = result
                    if result is None:
                        pending.add(pair)
                    if result is None or before == left or "fields" not in result:
                        return result
                    reverse = {"added": "removed", "removed": "added"}
                    fields = [
                        {**item, "status": reverse.get(item["status"], item["status"])}
                        for item in result["fields"]
                    ]
                    return {
                        **result,
                        "fields": sorted(
                            fields,
                            key=lambda one: (one["kind"], one["field"], one["status"]),
                        ),
                    }

                request["network_changes"] = compare_networks
                request["other"] = ScreenStudy.from_summaries(
                    (_unpack_screen_questions(row, compare=True) for row in rows),
                    expected=expected,
                    report=report,
                    plan_receipts=plan_receipts,
                    unavailable=unavailable,
                    running=running,
                )
            reply = variants_view(study, **request)
            if pending:
                reply["_network_pending"] = sorted(pending)
            return reply
        missing: list[dict] = []
        csv_metadata: dict = {}
        view = table_view(
            study,
            load=load,
            loads=loads,
            csv_missing=missing,
            csv_metadata=csv_metadata,
            **request,
        )
        if isinstance(view, str):
            return {
                **csv_metadata,
                "csv": view,
                "csv_reasons": sorted({item["reason"] for item in missing}),
            }
        return view
    except ScreenReading as error:
        raise WorkspaceError(str(error), code="record-reading", status=409) from error
    except ScreenRecordConflict as error:
        raise WorkspaceError(str(error), code="mixed_records", status=409) from error
    except ScreenConflict as error:
        raise WorkspaceError(str(error), code="conflict", status=409) from error


def _send_result(
    send: Connection,
    render: Callable[[], dict],
    limit: int | None = MAX_VIEW_BYTES,
    *,
    memory: int = PROCESS_MEMORY,
    encode: Callable[[dict], bytes] = _encode,
) -> bool:
    from netlab_model import Refused

    try:
        encoded = encode({"value": render()})
    except WorkspaceError as error:
        failure = [
            error.message,
            error.code,
            error.issues,
            error.status,
            [str(path) for path in error.files],
        ]
    except Refused as error:
        causes = getattr(error, "causes", ())
        issues = [
            {
                "rule": refusal.rule,
                "message": refusal.message,
                "places": [asdict(place) for place in refusal.places],
                **({"args": dict(refusal.args)} if refusal.args else {}),
                **(
                    {"causes": list(causes)}
                    if causes and refusal.rule != "missing-fact"
                    else {}
                ),
            }
            for refusal in error.refusals
        ]
        failure = [str(error), "invalid", _issues(issues), 400]
    except (ValueError, KeyError, IndexError, OSError) as error:
        from netlab import RecordError, record_error_files

        files = [str(path) for path in record_error_files(error)]
        if isinstance(error, RecordError):
            failure = [
                str(error),
                error.issue["rule"],
                _issues((error.issue,)),
                400,
                files,
            ]
        else:
            failure = [
                str(error),
                "invalid",
                _issues(getattr(error, "issues", ())),
                400,
                files,
            ]
    except MemoryError:
        failure = [
            f"The local operation exceeded its {memory}-byte memory budget.",
            "too_large",
            [],
            413,
        ]
    except RecursionError:
        failure = ["The document is nested too deeply.", "invalid", [], 400]
    except Exception as error:
        name = type(error).__name__
        message = f"The view could not be prepared: internal error {name}."
        failure = [message, "failed", [], 500]
    else:
        if limit is None or len(encoded) <= limit:
            send.send_bytes(encoded)
            return True
        failure = [
            f"The view is {len(encoded)} bytes. Its display limit is {limit} bytes.",
            "too_large",
            [],
            413,
        ]

    encoded = encode({"error": failure})
    if limit is not None and len(encoded) > limit:
        encoded = encode(
            {
                "error": [
                    f"The reply exceeds its {limit}-byte size limit.",
                    "too_large",
                    [],
                    413,
                ]
            }
        )
    send.send_bytes(encoded)
    return False


def _artifact_error(
    error: WorkspaceError, artifact: Artifact | Path | None
) -> WorkspaceError:
    if isinstance(artifact, Artifact):
        return error.for_file(artifact.path, size=artifact.stamp[2])
    return error if artifact is None else error.for_file(artifact)


def record_source(facts: Iterable[Mapping]) -> dict | None:
    """The study, or the model, that these recorded inputs came from, if it is one file."""
    studies, models = {}, {}
    for fact in facts:
        if fact["kind"] == "study":
            studies[fact["path"]] = fact
        elif fact["kind"] in {"model", "recipe"}:
            models[fact["path"]] = fact
    sources = studies or models
    return dict(next(iter(sources.values()))) if len(sources) == 1 else None


def _plan_sources(plan: Any) -> list[dict]:
    """The files that the rows of a plan came from, if they are not one, with their rows and inputs."""
    if record_source(plan.input_files) is not None:
        return []
    sources: dict[str, dict] = {}
    for job in plan.rows:
        facts = plan.row_input_files(job.row)
        if (source := record_source(facts)) is None:
            continue
        one = sources.setdefault(
            source["path"], {"source": source, "rows": [], "input_files": {}}
        )
        one["rows"].append(job.row)
        for fact in facts:
            one["input_files"].setdefault((fact["path"], fact["sha256"]), fact)
    return [
        {**one, "input_files": tuple(one["input_files"].values())}
        for one in sources.values()
    ]


def _published_plan_source(
    plan: Any, artifact: Artifact, row: str | None, staging: Path
) -> tuple[str | None, list[str]]:
    """Read the source of an older SDK plan from a sibling record with a receipt."""
    receipts = plan.receipts
    candidates = {}
    for job, published in zip(plan.rows, plan.publications, strict=True):
        if job.row not in receipts or (row is not None and job.row != row):
            continue
        model = next(
            (fact for fact in plan.row_input_files(job.row) if fact["kind"] == "model"),
            None,
        )
        if model is not None and file_kind(published.name) == "run":
            candidates.setdefault((model["path"], model["sha256"]), []).append(
                (job.row, published.name, model)
            )
    if len(candidates) > 1:
        return None, [name for rows in candidates.values() for name, _, _ in rows]
    if not candidates:
        return None, []
    target = staging / "published.run.json"
    with closing(ProjectFiles(artifact.root)) as project:
        if project.identity != artifact.identity:
            return None, []
        for name, filename, model in next(iter(candidates.values())):
            try:
                record = project.artifact((*artifact.relative[:-1], filename))
                if record.parent != artifact.parent:
                    continue
                _snapshot(record, target)
                run = _read_run(target)
                if (
                    run.row == name
                    and run.content_sha256 == receipts[name]
                    and model in run.input_files
                    and (text := run.model_text) is not None
                ):
                    record.check()
                    return text, []
            except (OSError, ValueError, WorkspaceError):
                continue
            finally:
                target.unlink(missing_ok=True)
    return None, []


def _brief_value(value: object) -> object:
    def scalar(item: object) -> bool:
        return isinstance(item, (str, bool, int, type(None))) or (
            isinstance(item, float) and isfinite(item)
        )

    if scalar(value) or (
        isinstance(value, list) and len(value) <= 8 and all(map(scalar, value))
    ):
        if len(str(value)) <= 128:
            return value
    return None


def _model_differences(reads: tuple, allowed: frozenset | None, staging: Path) -> dict:
    from netlab_model import Refused

    from netlab import model_text_changes, read_plan

    sources = {}
    versions = {}
    found = {}
    with closing(ProjectFiles(reads[0][2].root)) as project:
        for index, (key, kind, record, model, saved_digest) in enumerate(reads):
            if record.identity != project.identity:
                continue
            if model not in sources:
                target = staging / f"model-{index}.yaml"
                try:
                    sources[model] = _snapshot(model, target), target.read_bytes()
                except WorkspaceError:
                    continue
                finally:
                    target.unlink(missing_ok=True)
            current_digest, current = sources[model]
            target = staging / f"record-{index}.json"
            try:
                _snapshot(record, target)
                if kind == "plan":
                    plan = read_plan(target)
                    saved, facts = plan.model_text(), plan.input_files
                else:
                    run = _read_run(target)
                    saved = run.model_text
                    facts = (
                        *run.input_files,
                        *(run.build or {}).get("input_files", ()),
                    )
            except (ValueError, Refused, WorkspaceError):
                continue
            finally:
                target.unlink(missing_ok=True)
            input_changes = _label_input_changes(
                project, facts, model, allowed, versions
            )
            changed_model = saved_digest != f"sha256:{current_digest}"
            changes = None
            if changed_model and saved is not None:
                try:
                    changes = model_text_changes(saved, current)
                except (ValueError, Refused):
                    pass
            if input_changes or changes is not None:
                record.check()
                model.check()
                found[key] = {
                    "count": len(changes or ()),
                    "changes": [
                        {
                            "path": item["path"],
                            "status": item["status"],
                            "recorded": _brief_value(item["recorded"]),
                        }
                        for item in (changes or [])[:3]
                    ],
                    "compared_model": changes is not None,
                    "inputs": input_changes[:3],
                    "input_count": len(input_changes),
                }
    return {"differences": found}


def _label_input_changes(
    project: ProjectFiles,
    facts: Sequence[dict],
    model: Artifact,
    allowed: frozenset | None,
    versions: dict,
) -> list[dict]:
    changed = {}
    for fact in facts:
        if fact["sha256"] is None:
            continue
        path = Path(os.path.normpath(project.path / fact["path"]))
        if path == model.path:
            continue
        if path not in versions:
            revision = None
            if path.is_relative_to(project.path) and path != project.path:
                relative = path.relative_to(project.path).parts
                if allowed is None or relative in allowed:
                    try:
                        revision = f"sha256:{project.artifact(relative).read()}"
                    except (OSError, WorkspaceError):
                        pass
            versions[path] = revision
        revision = versions[path]
        if revision != fact["sha256"]:
            name = (
                path.relative_to(project.path).as_posix()
                if path.is_relative_to(project.path)
                else path.name
            )
            changed[name] = {"name": name, "available": revision is not None}
    return list(changed.values())


def _inspection_limit(operation: str, values: tuple) -> int | None:
    if operation in {"screen_summary", "screen_composition", "plan_source"}:
        return None
    if operation == "drawing":
        return MAX_STUDY_BYTES
    if operation == "screen_view":
        action, request, *_ = values
        if action == "study":
            return MAX_STUDY_BYTES
        if request.get("format") == "csv":
            return None
    return MAX_VIEW_BYTES


def _answer(
    send: Connection, operation: str, values: tuple, memory: int, staging: str
) -> None:
    limit = _inspection_limit(operation, values)
    # All scratch created by the SDK is under the directory owned by the UI.
    previous = tempfile.tempdir
    tempfile.tempdir = staging
    try:
        if operation in {
            "compare_failures",
            "source",
            "input",
            "model_source",
            "plan",
        }:
            values = (values[0], Path(staging), *values[1:])
        if operation in {"plan_source", "model_differences"}:
            values = (*values, Path(staging))
        if operation in {"screen_summary", "screen_view", "screen_composition"}:
            values = (Path(staging), *values)
        _send_result(
            send,
            lambda: _render(operation, values),
            limit=limit,
            memory=memory,
            encode=editor_json
            if operation in {"source", "validate", "validate_row"}
            else _encode,
        )
    finally:
        tempfile.tempdir = previous


def _inspect(
    send: Connection, operation: str, values: tuple, memory: int, staging: str
) -> None:
    with send:
        enter_worker(memory)
        _answer(send, operation, values, memory, staging)


def _warm_inspect(pipe: Connection, memory: int) -> None:
    # The worker has its own process group. Exit even if the host is killed.
    def follow_host() -> None:
        host = parent_process()
        assert host is not None
        host.join()
        os._exit(0)

    with pipe:
        enter_worker(memory)
        Thread(target=follow_host, daemon=True).start()
        import_module("netlab.views")
        while True:
            try:
                operation, values, staging = pickle.loads(pipe.recv_bytes())
            except EOFError:
                return
            _answer(pipe, operation, values, memory, staging)
            # Drop the command and collect model cycles before waiting for another project.
            del operation, values, staging
            gc.collect()


def _case_view(explorer: Any, options: dict) -> dict:
    from netlab.views import ScreenConflict

    if (view := options.pop("view", None)) is not None:
        if (
            view == "failures"
            and (path := options.pop("loss_order_file", None)) is not None
        ):
            with Path(path).open(encoding="utf-8") as file:
                options["loss_orders"] = {
                    (question, study): {int(case): rank for case, rank in order.items()}
                    for question, study, order in json.load(file)
                }
        return getattr(explorer, view)(**options)
    try:
        if "time_run" in options:
            return explorer.time_screen(**options["time_run"])
        return explorer.case_screen(options)
    except ScreenConflict as error:
        raise WorkspaceError(str(error), code="conflict", status=409) from error


def _is_kept(options: dict) -> bool:
    """Whether the cache keeps a view: the page that a record opens on, without a search."""
    return (
        options.get("view") == "failures"
        and not options.get("query")
        and "loss_order_file" not in options
    )


class _OpenRecord:
    """The record of a worker. Its header and first page can come from the cache.

    The cache keeps them by the bytes of the file and by the code that reads it, and
    only after a complete check of these bytes. Any other view needs the record itself:
    until the parent asks to read it, the answer is ``_UNREAD``.
    """

    def __init__(self, path: Path | tuple[Artifact, Path, str | None]) -> None:
        self._path = path
        self._copy: BinaryIO | None = None
        self._sha256: str | None = None
        self._receipt = ""
        self._explorer: Any = None

    def open(self) -> dict:
        from netlab.views import screen_cache

        if not isinstance(self._path, tuple):
            return self._header(_read_run(self._path))
        artifact, target, expected = self._path
        self._sha256 = revision = _snapshot(artifact, target)
        if expected is not None and revision != expected:
            raise WorkspaceError(
                "The run record changed. Reopen it before inspecting it.",
                code="conflict",
                status=409,
            )
        try:
            header = screen_cache.read_part("header", revision, None)
            if header is not None:
                # The staged file is removed after this reply. The open copy stays.
                self._copy = target.open("rb")
                self._receipt = header["content_sha256"]
                return {**header, **_UNREAD, "_file_sha256": revision}
            header = self._header(_read_run(target))
            screen_cache.write_part("header", revision, self._receipt, header)
        finally:
            artifact.check()
        return {**header, "_file_sha256": revision}

    def _header(self, run: Any) -> dict:
        views = import_module("netlab.views")
        # The record stays until the worker ends: collections leave it out.
        gc.freeze()
        self._explorer = views.RunExplorer(run)
        self._receipt = run.content_sha256
        return views.record_header(run)

    def read(self) -> dict:
        """Read and check the record that the cache answered for."""
        from netlab.views import screen_cache

        if self._explorer is None:
            assert self._copy is not None and isinstance(self._path, tuple)
            self._copy.seek(0)
            # The reader closes its own copy, so a failed reading can be repeated.
            data = os.fdopen(os.dup(self._copy.fileno()), "rb")
            self._header(screen_cache.read_copy(self._path[1], data))
            self._copy.close()
        return {}

    def view(self, options: dict) -> dict:
        from netlab.views import screen_cache

        if options == _READ:
            return self.read()
        if self._sha256 is None or not _is_kept(options):
            return self._answer(options)
        key = options["view"], self._sha256, self._receipt
        found = screen_cache.read_part(*key, options)
        if found is None:
            found = self._answer(dict(options))
            if found != _UNREAD:
                screen_cache.write_part(*key, found, options)
        return found

    def _answer(self, options: dict) -> dict:
        if self._explorer is None:
            return _UNREAD
        return _case_view(self._explorer, options)


def _read_record(
    receive: Connection,
    send: Connection,
    path: Path | tuple[Artifact, Path, str | None],
    memory: int,
) -> None:
    with receive, send:
        enter_worker(memory)
        record = _OpenRecord(path)
        if not _send_result(send, record.open, memory=memory):
            return
        while True:
            try:
                options = json.loads(receive.recv_bytes(_MAX_COMMAND_BYTES))
            except EOFError:
                return
            _send_result(
                send,
                partial(record.view, options),
                limit=None
                if options.get("view") == "archived_model"
                else MAX_VIEW_BYTES,
                memory=memory,
            )


def _check_closing(closing: Callable[[], bool]) -> None:
    if closing():
        raise WorkspaceError("The workspace is closing.", code="closed", status=503)


def _view_timeout(seconds: float) -> WorkspaceError:
    return WorkspaceError(
        f"The checked view exceeded its {seconds:g} s deadline.",
        code="timeout",
        status=503,
    )


def _receive_reply(
    receive: Connection,
    process: BaseProcess,
    *,
    closing: Callable[[], bool],
    memory: int,
    deadline: float,
    seconds: float,
    command: tuple[Connection, bytes] | None = None,
    limit: int | None = MAX_VIEW_BYTES,
) -> dict:
    frame: bytes | None = None
    finished = Event()

    def exchange() -> None:
        nonlocal frame
        try:
            if command is not None:
                send, payload = command
                send.send_bytes(payload)
            frame = receive.recv_bytes(limit)
        except (EOFError, OSError):
            pass
        finally:
            finished.set()

    # Readiness can signal a partial frame. Supervise the complete transfer.
    transfer = Thread(target=exchange)
    transfer.start()
    try:
        while True:
            _check_closing(closing)
            # The last look at the memory comes after the reply, so no growth is missed.
            replied = finished.is_set()
            check_worker(process.pid, memory)
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise _view_timeout(seconds)
            if replied:
                break
            finished.wait(min(remaining, 0.1))
        if frame is None:
            raise WorkspaceError(
                "Reading the file stopped unexpectedly. Try again.",
                code="failed",
                status=500,
            )
        return json.loads(frame)
    except BaseException:
        # Closing the child's end also unblocks a partial-frame read or write.
        stop_worker(process)
        raise
    finally:
        transfer.join()


def _result(reply: dict, sources: dict[Path, Path] | None) -> dict:
    if "error" in reply:
        message, code, issues, status, *files = reply["error"]
        originals = sources or {}
        for staged, original in originals.items():
            message = message.replace(str(staged), str(original))
        paths = (Path(path) for path in files[0]) if files else ()
        raise WorkspaceError(
            message,
            code=code,
            issues=issues,
            status=status,
            files=tuple(originals.get(path, path) for path in paths),
        )
    return reply["value"]


class RunReader:
    """Keep one checked run open in a child process that answers requests about it."""

    def __init__(self, *, closing: Event, memory: int = PROCESS_MEMORY) -> None:
        self._closing = closing
        self._memory = memory
        self._closed = Event()
        self._lock = Lock()
        self._session: tuple[BaseProcess, Connection, Connection] | None = None
        self._sources: dict[Path, Path] | None = None
        self._subject: Artifact | Path | None = None
        self._unread = False
        self._pause: Timer | None = None
        self._failure: WorkspaceError | None = None

    def _stopping(self) -> bool:
        return self._closing.is_set() or self._closed.is_set()

    def _check_stopping(self, cancel: Callable[[], bool] | None) -> None:
        if cancel is not None and cancel():
            raise WorkspaceError(
                "The operation was cancelled.", code="cancelled", status=409
            )
        _check_closing(self._stopping)

    def alive(self) -> bool:
        # A reading in a pause can hold the lock for long, and the workspace waits here.
        if not self._lock.acquire(blocking=False):
            return self._session is not None
        try:
            return self._session is not None and self._session[0].is_alive()
        finally:
            self._lock.release()

    def memory_in_use(self) -> int:
        session = self._session
        if session is not None:
            with suppress(ValueError):
                return worker_memory(session[0].pid)
        return 0

    def open(
        self,
        staged_path: Path | Artifact,
        *,
        source: Path,
        cancel: Callable[[], bool] | None = None,
        expected: str | None = None,
    ) -> dict:
        if isinstance(staged_path, Artifact):
            with TemporaryDirectory(prefix="netlab-view-") as staging:
                target = Path(staging) / staged_path.path.name
                return self._open(
                    (staged_path, target, expected), target, source, cancel
                )
        return self._open(staged_path, staged_path, source, cancel)

    def _open(
        self,
        argument: Path | tuple[Artifact, Path, str | None],
        path: Path,
        source: Path,
        cancel: Callable[[], bool] | None,
    ) -> dict:
        with self._lock:
            _check_closing(self._stopping)
            if self._session is not None:
                raise WorkspaceError("A run is already open.")
            context = get_context("spawn")
            commands, send = context.Pipe(duplex=False)
            receive, replies = context.Pipe(duplex=False)
            process = context.Process(
                target=_read_record, args=(commands, replies, argument, self._memory)
            )
            deadline = monotonic() + _RUN_OPEN_SECONDS
            with commands, replies:
                try:
                    process.start()
                except BaseException:
                    send.close()
                    receive.close()
                    raise
            self._session = process, send, receive
            self._sources = {path: source}
            self._subject = argument[0] if isinstance(argument, tuple) else source
            try:
                header = self._request(deadline, _RUN_OPEN_SECONDS, cancel=cancel)
                self._unread = header.pop("unread", False)
                return header
            except BaseException:
                self._dispose()
                raise

    def case(self, options: dict, *, cancel: Callable[[], bool] | None = None) -> dict:
        payload = _encode(options)
        solves = options.get("loads") is True or options.get("late") is True
        seconds = _RUN_DELAY_SECONDS if solves else INSPECTION_SECONDS
        limit = None if options.get("view") == "archived_model" else MAX_VIEW_BYTES

        def ask() -> dict:
            deadline = monotonic() + seconds
            return self._request(deadline, seconds, payload, cancel=cancel, limit=limit)

        with self._turn(cancel):
            if len(payload) > _MAX_COMMAND_BYTES:
                error = WorkspaceError(
                    f"The view request exceeds its {_MAX_COMMAND_BYTES}-byte limit.",
                    code="too_large",
                    status=413,
                )
                raise _artifact_error(error, self._subject)
            if self._session is None and self._failure is not None:
                raise self._failure
            reply = ask()
            if reply == _UNREAD:
                self._read(cancel)
                reply = ask()
            if self._unread and self._pause is None:
                self._pause = Timer(_PAUSE_SECONDS, self._read_in_pause)
                self._pause.daemon = True
                self._pause.start()
            return reply

    @contextmanager
    def _turn(self, cancel: Callable[[], bool] | None) -> Iterator[None]:
        """Wait for the reading in a pause, unless the question is cancelled."""
        while not self._lock.acquire(timeout=0.1):
            self._check_stopping(cancel)
        try:
            yield
        finally:
            self._lock.release()

    def _read(self, cancel: Callable[[], bool] | None = None) -> None:
        """Read and check the record in the time that opening it has."""
        deadline = monotonic() + _RUN_OPEN_SECONDS
        self._request(deadline, _RUN_OPEN_SECONDS, _encode(_READ), cancel=cancel)
        self._unread = False

    def _read_in_pause(self) -> None:
        with self._lock:
            if self._unread and self._session is not None:
                try:
                    self._read()
                except WorkspaceError as error:
                    if self._session is None:
                        # A question that waited for this reading gets its refusal.
                        self._failure = error

    def time_run(
        self, options: dict, *, cancel: Callable[[], bool] | None = None
    ) -> dict:
        return self.case({"time_run": options}, cancel=cancel)

    def _request(
        self,
        deadline: float,
        seconds: float,
        payload: bytes | None = None,
        *,
        cancel: Callable[[], bool] | None = None,
        limit: int | None = MAX_VIEW_BYTES,
    ) -> dict:
        def stopping() -> bool:
            self._check_stopping(cancel)
            return False

        _check_closing(self._stopping)
        if self._session is None:
            raise WorkspaceError(
                "The run reader has closed.", code="closed", status=503
            )
        process, send, receive = self._session
        try:
            reply = _receive_reply(
                receive,
                process,
                closing=stopping,
                memory=self._memory,
                deadline=deadline,
                seconds=seconds,
                command=None if payload is None else (send, payload),
                limit=limit,
            )
        except BaseException as error:
            self._dispose()
            if isinstance(error, WorkspaceError):
                updated = _artifact_error(error, self._subject)
                if updated is not error:
                    raise updated from error
            raise
        try:
            return _result(reply, self._sources)
        except WorkspaceError as error:
            if error.status >= 500:
                self._dispose()
            updated = _artifact_error(error, self._subject)
            if updated is error:
                raise
            raise updated from error

    def _dispose(self) -> None:
        if self._session is not None:
            process, send, receive = self._session
            self._session = None
            send.close()
            receive.close()
            close_worker(process)

    def close(self) -> None:
        self._closed.set()
        if self._pause is not None:
            self._pause.cancel()
        with self._lock:
            self._dispose()


class _WarmReader:
    def __init__(self, memory: int) -> None:
        self.memory = memory
        context = get_context("spawn")
        self.pipe, child = context.Pipe()
        self.process = context.Process(target=_warm_inspect, args=(child, memory))
        with child:
            try:
                self.process.start()
            except BaseException:
                self.pipe.close()
                self.process.close()
                raise

    def close(self) -> None:
        self.pipe.close()
        close_worker(self.process)


class ScreenReaders:
    """Bounded, workspace-owned workers for independent study requests."""

    def __init__(self, workers: int, *, idle_limit: int | None = None) -> None:
        self._workers = workers
        self._idle_limit = workers if idle_limit is None else idle_limit
        self._changed = Condition()
        self._idle: list[_WarmReader] = []
        self._busy: set[_WarmReader] = set()
        self._active = 0
        # Requests in the order they came. Without it the next row of a study takes a
        # worker as soon as the last one is read, and the page waits for all rows.
        self._waiting: deque[object] = deque()
        self._closed = False

    def memory_in_use(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Sample the busy readers and the warm readers in reuse order."""
        with self._changed:
            return (
                tuple(worker_memory(reader.process.pid) for reader in self._busy),
                tuple(worker_memory(reader.process.pid) for reader in self._idle),
            )

    def _trim_idle(self) -> None:
        if not self._active and not self._waiting:
            while len(self._idle) > self._idle_limit:
                self._idle.pop(0).close()

    def exchange(
        self,
        operation: str,
        values: tuple,
        staging: str,
        *,
        closing: Callable[[], bool],
        memory: int,
        seconds: float,
    ) -> dict:
        deadline = monotonic() + seconds

        def stopping() -> bool:
            return self._closed or closing()

        with self._changed:
            place = object()
            self._waiting.append(place)
            try:
                while True:
                    _check_closing(stopping)
                    remaining = deadline - monotonic()
                    if remaining <= 0:
                        raise _view_timeout(seconds)
                    if self._active < self._workers and self._waiting[0] is place:
                        self._active += 1
                        break
                    self._changed.wait(min(remaining, 0.1))
            finally:
                self._waiting.remove(place)
                self._trim_idle()
                self._changed.notify_all()
            index = next(
                (i for i, reader in enumerate(self._idle) if reader.memory == memory),
                None,
            )
            if index is None and self._active + len(self._idle) > self._workers:
                index = 0
            reader = self._idle.pop(index) if index is not None else None
            if reader is not None:
                self._busy.add(reader)

        keep = False
        try:
            if reader is not None and (
                reader.memory != memory or not reader.process.is_alive()
            ):
                with self._changed:
                    self._busy.remove(reader)
                stale, reader = reader, None
                stale.close()
            if reader is None:
                reader = _WarmReader(memory)
                with self._changed:
                    self._busy.add(reader)
            reply = _receive_reply(
                reader.pipe,
                reader.process,
                closing=stopping,
                memory=memory,
                deadline=deadline,
                seconds=seconds,
                command=(reader.pipe, pickle.dumps((operation, values, staging))),
                limit=_inspection_limit(operation, values),
            )
            error = reply.get("error")
            # Refused inputs leave the process usable. Memory and internal
            # errors can leave both native and Python state behind.
            keep = error is None or error[-1] in (400, 409)
            if keep:
                try:
                    check_worker(reader.process.pid, min(memory, _IDLE_READER_MEMORY))
                except WorkspaceError:
                    keep = False
            return reply
        finally:
            with self._changed:
                if reader is not None:
                    self._busy.remove(reader)
                    if keep and not self._closed:
                        self._idle.append(reader)
                    else:
                        reader.close()
                self._active -= 1
                self._trim_idle()
                self._changed.notify_all()

    def close(self) -> None:
        with self._changed:
            self._closed = True
            for reader in self._idle:
                reader.close()
            self._idle.clear()
            self._changed.notify_all()
            self._changed.wait_for(lambda: self._active == 0)


def inspect(
    operation: str,
    *values: Any,
    sources: dict[Path, Path] | None = None,
    source: Path | None = None,
    closing: Event | None = None,
    cancel: Event | None = None,
    memory: int = PROCESS_MEMORY,
    seconds: int = INSPECTION_SECONDS,
    readers: ScreenReaders | None = None,
) -> dict:
    def stopping() -> bool:
        if cancel is not None and cancel.is_set():
            raise WorkspaceError(
                "The operation was cancelled.", code="cancelled", status=409
            )
        return closing is not None and closing.is_set()

    artifact = values[0] if values and isinstance(values[0], Artifact) else None
    try:
        _check_closing(stopping)
        with TemporaryDirectory(prefix="netlab-inspect-") as staging:
            if readers is not None:
                reply = readers.exchange(
                    operation,
                    values,
                    staging,
                    closing=stopping,
                    memory=memory,
                    seconds=seconds,
                )
            else:
                context = get_context("spawn")
                receive, send = context.Pipe(duplex=False)
                with receive, send:
                    process = context.Process(
                        target=_inspect, args=(send, operation, values, memory, staging)
                    )
                    process.start()
                    send.close()
                    try:
                        reply = _receive_reply(
                            receive,
                            process,
                            closing=stopping,
                            memory=memory,
                            deadline=monotonic() + seconds,
                            seconds=seconds,
                            limit=_inspection_limit(operation, values),
                        )
                    finally:
                        process.join(0.1)
                        close_worker(process)
            if operation in {"plan", "plan_source"}:
                assert artifact is not None
                sources = {Path(staging) / "plan.json": artifact.path}
            return _result(reply, sources)
    except WorkspaceError as error:
        updated = _artifact_error(error, artifact if artifact is not None else source)
        if updated is error:
            raise
        raise updated from error


def _issues(issues: Any) -> list:
    return import_module("netlab.views").issues_view(issues) if issues else []
