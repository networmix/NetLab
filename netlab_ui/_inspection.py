"""Read models and records in child processes with a time limit and a memory limit."""

from __future__ import annotations

import gc
import json
import os
import pickle
import tempfile
from collections.abc import Callable
from dataclasses import asdict
from functools import partial
from importlib import import_module
from multiprocessing import get_context, parent_process
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Condition, Event, Lock, Thread
from time import monotonic
from typing import Any

from ._editor_reply import MAX_VIEW_BYTES, editor_json
from ._project_files import MAX_SOURCE, Artifact, digest, file_kind
from ._worker_limits import PROCESS_MEMORY, check_worker, enter_worker, stop_worker
from .errors import WorkspaceError

MAX_STUDY_BYTES = 32 * 1024 * 1024
INSPECTION_SECONDS = 15
_RUN_OPEN_SECONDS = 60
_RUN_DELAY_SECONDS = 90
SCREEN_MEMORY = 12 * 1024**3
SCREEN_SECONDS = 300
_IDLE_READER_MEMORY = 1024**3
_MAX_COMMAND_BYTES = 64 * 1024
_PREVIEW_PAGES = {
    "preview_objects": "objects",
    "preview_facts": "facts",
    "preview_sites": "preview_sites",
}


def _encode(value: Any, *, ascii_only: bool = True) -> bytes:
    return json.dumps(
        value, ensure_ascii=ascii_only, allow_nan=False, separators=(",", ":")
    ).encode("utf-8", "backslashreplace")


def _preview_source_names(model: Any, provenance: dict) -> dict[str, str]:
    if provenance["source"]["kind"] != "model":
        return {}
    checked = [provenance["source"], *provenance["libraries"]]
    sources = model.sources
    if len(sources) != len(checked):
        return {}
    names = {}
    for index, (source, grant) in enumerate(zip(sources, checked, strict=True)):
        if (
            source.library != (index > 0)
            or source.part
            or source.data is None
            or source.name in names
            or f"sha256:{digest(source.data)}" != grant["sha256"]
        ):
            return {}
        names[source.name] = grant["source"]
    return names


def _preview_view(model: Any, provenance: dict, options: dict) -> dict:
    from netlab_model import Refused, write_model

    views = import_module("netlab.views")
    reply = views.preview_topology_view(model, **options)
    names = _preview_source_names(model, provenance)
    for location in reply["locations"]:
        for reading in (location["declaration"], *location["fields"].values()):
            if any(place["source"] not in names for place in reading["places"]):
                reading.update(status="unknown", places=[])
            else:
                for place in reading["places"]:
                    place["source"] = names[place["source"]]
    try:
        document_sha256 = (
            f"sha256:{digest(write_model(model, compact=True).encode('utf-8'))}"
        )
    except Refused:
        document_sha256 = None
    reply["questions"] = views.questions_view(model)
    reply["provenance"] = {**provenance, "document_sha256": document_sha256}
    return reply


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
        ) from error


def _source(artifact: Artifact, staging: Path, header: dict) -> dict:
    size = artifact.stamp[2]
    revision = None
    if size <= MAX_SOURCE:
        target = staging / artifact.path.name
        revision = _snapshot(artifact, target)
        try:
            data = target.read_bytes()
            contents = data.decode("utf-8")
        except UnicodeDecodeError as error:
            raise WorkspaceError(
                f"{artifact.path}: the source is not valid UTF-8."
            ) from error
        editable = {
            "sha256": revision,
            "text": contents,
            "study": _declares_study(data, artifact.path.name),
        }
        view = {**header, "text": contents, "study": editable["study"]}
        if len(editor_json(view)) <= MAX_VIEW_BYTES:
            return editable

    from netlab import ModelJob

    if revision is None:
        revision = artifact.read()
    views = import_module("netlab.views")
    job = ModelJob("preview", artifact.path, artifact.path)
    model, rows = _draft(job, {artifact.path: revision}, None, 0)
    artifact.check()
    return {
        "sha256": revision,
        "size": size,
        "text": None,
        "study": rows["rows"] is not None,
        "questions": views.questions_view(model),
    }


def study_rows(job: Any, inputs: dict, text: bytes | None = None) -> tuple:
    """Expand a file that declares its own rows, with the caller's auxiliary files."""
    netlab = import_module("netlab")
    from netlab.views import prepare_study_input

    return prepare_study_input(
        job, inputs=inputs, steps=local_steps(netlab), source=text
    )


def _draft(
    job: Any, inputs: dict, text: bytes | None, row: int, *, build_timeout: int = 10
) -> tuple[Any, dict]:
    """Build one row of a file and list the rows it declares."""
    rows, prepared = study_rows(job, inputs, text)
    if rows is not None and row >= len(rows):
        raise WorkspaceError("The study has no such row.")
    netlab = import_module("netlab")
    model = netlab.preview(
        job if rows is None else rows[row],
        source=text if rows is None else None,
        inputs=inputs,
        steps=local_steps(netlab),
        build_timeout=build_timeout,
    )
    declared = prepared["rows"]
    return model, {
        "rows": [{"name": row["name"], "label": row["label"]} for row in declared]
        if declared is not None
        else None
    }


def _declares_study(text: bytes, name: str) -> bool:
    """Tell a file that runs as a whole from a model with settings of its own."""
    from netlab_model import Refused, read_document

    try:
        root = read_document(text, name=name).data()
    except Refused:
        # The file still opens for repair, and its preview reports the refusal.
        return False
    return isinstance(root, dict) and (
        "study" in root or ("recipe" in root and file_kind(name) != "recipe")
    )


def _read_topology_list(text: bytes) -> dict:
    """Call the NetLab topology-list reader when it becomes public."""
    raise WorkspaceError(
        "Topology list parsing is unavailable.",
        code="unavailable",
        status=501,
    )


def _render(operation: str, values: tuple) -> dict:
    if operation == "import_list":
        return _read_topology_list(*values)
    if operation == "study_rows":
        _, prepared = study_rows(*values)
        rows = prepared["rows"]
        return {
            "rows": [
                {"name": row["name"], "coordinates": row["coordinates"]} for row in rows
            ]
            if rows is not None
            else None,
            "report": prepared["report"],
        }
    if operation in ("validate", "preview", *_PREVIEW_PAGES):
        text, job, inputs, *extra = values
        options = dict(extra[-1]) if extra else {}
        row = options.pop("row", 0)
        model, rows = _draft(
            job, inputs, text, row, build_timeout=options.pop("build_timeout")
        )
        if operation == "validate":
            return {"study": _declares_study(text, job.model.name)}
        if operation == "preview":
            declared = rows["rows"]
            shown = None if declared is None else declared[row]["name"]
            return {
                **_preview_view(model, {**extra[0], "row": shown}, options),
                **rows,
            }
        page = getattr(import_module("netlab.views"), _PREVIEW_PAGES[operation])
        return page(model, **options)

    if operation == "plan":
        from netlab import read_plan
        from netlab.views import screen_report

        artifact, staging = values
        target = staging / "plan.json"
        revision = _snapshot(artifact, target)
        plan = read_plan(target)
        screen = {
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
    if operation == "source":
        return _source(*values)
    if operation == "revision":
        return {"sha256": values[0].read()}
    if operation in {"input", "model_source"}:
        artifact, staging = values
        target = staging / artifact.path.name
        sha256 = _snapshot(artifact, target)
        classify = operation == "model_source" or artifact.stamp[2] <= MAX_SOURCE
        return {
            "sha256": sha256,
            "study": classify and _declares_study(target.read_bytes(), target.name),
        }
    if operation == "revisions":
        return {"sha256": [artifact.read() for artifact in values[0]]}

    raise WorkspaceError("Unknown inspection operation.")


def _screen(operation: str, values: tuple) -> dict:
    from netlab.views import (
        ScreenConflict,
        ScreenRecordConflict,
        ScreenStudy,
        failure_population_view,
        screen_cache,
        screen_summary,
        study_view,
        table_view,
    )

    staging, *args = values

    def checked(
        artifact: Artifact, revision: str | None, receipt: str | None = None
    ) -> Any:
        target = staging / "screen.run.json"
        try:
            file_sha256 = _snapshot(artifact, target)
            if revision is not None and file_sha256 != revision:
                raise ScreenConflict("Records changed")
            run = _read_run(target)
            if receipt is not None and run.content_sha256 != receipt:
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
            artifact, revision, receipt, report = args
            file_sha256 = artifact.read() if revision is None else revision
            cached = screen_cache.read_summary(file_sha256, report, receipt)
            if cached is not None:
                if revision is not None and artifact.read() != revision:
                    raise ScreenConflict("Records changed")
                return cached
            with screen_cache.record_allocations():
                run, file_sha256 = checked(artifact, file_sha256, receipt)
                packed = {
                    **screen_summary(run, report=report),
                    "_file_sha256": file_sha256,
                }
            screen_cache.write_summary(file_sha256, report, packed)
            return packed
        action, request, rows, expected, report, running, artifacts, plan_receipts = (
            args
        )
        study = ScreenStudy.from_summaries(
            rows,
            expected=expected,
            report=report,
            plan_receipts=plan_receipts,
            running=running,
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

        if action == "study":
            return study_view(study, load=load, **request)
        view = table_view(study, load=load, **request)
        return {"csv": view} if isinstance(view, str) else view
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
        failure = [error.message, error.code, error.issues, error.status]
    except Refused as error:
        issues = [
            {
                "rule": refusal.rule,
                "message": refusal.message,
                "places": [asdict(place) for place in refusal.places],
                **({"args": dict(refusal.args)} if refusal.args else {}),
            }
            for refusal in error.refusals
        ]
        failure = [str(error), "invalid", _issues(issues), 400]
    except (ValueError, KeyError, IndexError, OSError) as error:
        from netlab import RecordError

        if isinstance(error, RecordError):
            failure = [str(error), error.issue["rule"], _issues((error.issue,)), 400]
        else:
            failure = [
                str(error),
                "invalid",
                _issues(getattr(error, "issues", ())),
                400,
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


def _inspection_limit(operation: str, values: tuple) -> int | None:
    if operation in {"screen_summary", "screen_composition"}:
        return None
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
        if operation in {"source", "input", "model_source", "plan"}:
            values = (values[0], Path(staging), *values[1:])
        if operation in {"screen_summary", "screen_view", "screen_composition"}:
            values = (Path(staging), *values)
        _send_result(
            send,
            lambda: _render(operation, values),
            limit=limit,
            memory=memory,
            encode=editor_json if operation in {"source", "validate"} else _encode,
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


def _record_view(explorer: Any, options: dict) -> dict:
    from netlab.views import ScreenConflict

    try:
        if "time_run" in options:
            return explorer.time_screen(**options["time_run"])
        return explorer.case_screen(options)
    except ScreenConflict as error:
        raise WorkspaceError(str(error), code="conflict", status=409) from error


def _record_header(run: Any) -> dict:
    """Project the checked header for reopened records."""
    from netlab.views import screen_record_identity, screen_source_fact

    return {
        "row": run.row,
        "status": run.status,
        "content_sha256": run.content_sha256,
        "coordinates": run.coordinates,
        "source": screen_source_fact(run),
        "identity": screen_record_identity(run),
        "timed": any(study.runs for answer in run.values() for study in answer.time_studies),
    }


def _read_record(
    receive: Connection,
    send: Connection,
    path: Path | tuple[Artifact, Path, str | None],
    memory: int,
) -> None:
    with receive, send:
        enter_worker(memory)
        run = explorer = None

        def open_record() -> dict:
            nonlocal run, explorer
            views = import_module("netlab.views")
            if isinstance(path, tuple):
                artifact, target, expected = path
                revision = _snapshot(artifact, target)
                if expected is not None and revision != expected:
                    raise WorkspaceError(
                        "The run record changed. Reopen it before inspecting it.",
                        code="conflict",
                        status=409,
                    )
                try:
                    run = _read_run(target)
                finally:
                    artifact.check()
            else:
                revision = None
                run = _read_run(path)
            # The record stays until the worker ends: collections leave it out.
            gc.freeze()
            explorer = views.RunExplorer(run)
            row = _record_header(run)
