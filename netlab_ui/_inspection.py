"""Run checked artifact reads and projections under an outer deadline."""

from __future__ import annotations

import gc
import json
import tempfile
from collections.abc import Callable
from dataclasses import asdict, replace
from functools import partial
from importlib import import_module
from multiprocessing import get_context
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from os.path import normpath
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock, Thread
from time import monotonic
from typing import Any

from ._project_files import MAX_SOURCE, Artifact, ProjectFiles, digest, file_kind
from ._worker_limits import PROCESS_MEMORY, check_worker, enter_worker, stop_worker
from .errors import WorkspaceError

MAX_VIEW_BYTES = 4 * 1024 * 1024
MAX_STUDY_BYTES = 32 * 1024 * 1024
MAX_ROW_SUMMARY = MAX_VIEW_BYTES // 64
INSPECTION_SECONDS = 15
_RUN_OPEN_SECONDS = 60
_RUN_DELAY_SECONDS = 90
COMPARE_MEMORY = 12 * 1024**3
COMPARE_SECONDS = 300
COMPARE_PROCESSES = 6
_MAX_COMMAND_BYTES = 64 * 1024
_EXPLORER_OPERATIONS = {"case", "case_rows", "facts", "objects", "row", "sites"}
_PREVIEW_PAGES = {"preview_objects": "objects", "preview_facts": "facts"}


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
    """Read one record in a worker with less frequent garbage collection.

    Reading allocates many objects that stay alive, so frequent collections
    mostly rescan them. The previous thresholds return after each read.
    """
    from netlab import read_run

    thresholds = gc.get_threshold()
    gc.set_threshold(100_000, 50, 100)
    try:
        return read_run(path)
    finally:
        gc.set_threshold(*thresholds)


def record_row(run: Any) -> dict:
    """The row of one run in the project: its header and its short answer.

    What does not fit in a row is left out: the model warnings, which the
    details of the run carry, then the answer, then the header.
    """
    views = import_module("netlab.views")
    listing = views.run_view(run)
    totals = {"questions_total": len(run), "warnings_total": len(listing["warnings"])}
    whole = {**listing, **totals, "summary": views.summary_view(run)}
    left_out = "The summary is too long for this list. Open the run to read it."
    row = dict(whole)
    if row["warnings"]:
        del row["warnings"]
    for choice in (whole, row, {**row, "summary": {"reason": left_out}}):
        # The receipt of an opening takes a part of the same frame.
        if len(_encode(choice)) <= MAX_ROW_SUMMARY - 512:
            return choice
    return {
        "row": run.row[:512],
        "status": run.status,
        "content_sha256": run.content_sha256,
        **totals,
    }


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


def _source(artifact: Artifact, staging: Path) -> dict:
    size = artifact.stamp[2]
    revision = None
    if size <= MAX_SOURCE:
        target = staging / artifact.path.name
        revision = _snapshot(artifact, target)
        try:
            contents = target.read_bytes().decode("utf-8")
        except UnicodeDecodeError as error:
            raise WorkspaceError(
                f"{artifact.path}: the source is not valid UTF-8."
            ) from error
        editable = {
            "sha256": revision,
            "text": contents,
            "study": _declares_study(contents.encode(), artifact.path.name),
        }
        if len(_encode({"value": editable})) <= MAX_VIEW_BYTES:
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


def _compare(artifact: Artifact, staging: Path, expected: str | None) -> dict:
    from netlab import compare, read_plan
    from netlab.views import comparison_report, plan_view, summary_text

    plan_path = staging / "plan.json"
    revision = _snapshot(artifact, plan_path)
    if expected is not None and revision != expected:
        raise WorkspaceError(
            f"{artifact.path}: plan SHA-256 does not match the expected digest.",
            code="plan_digest_mismatch",
        )
    structure = read_plan(plan_path)
    files = ProjectFiles(artifact.root)
    checked = [artifact]
    staged_records = {}

    def from_project(path: Path, label: str) -> Artifact:
        if not path.is_relative_to(files.path):
            raise WorkspaceError(f"{label} {path} is outside the open project folder.")
        try:
            return files.artifact(path.relative_to(files.path).parts)
        except WorkspaceError as error:
            raise WorkspaceError(
                f"{label} {path}: {error.message}", code=error.code, status=error.status
            ) from error

    try:
        if files.identity != artifact.identity:
            raise WorkspaceError(
                "The project folder changed.", code="conflict", status=409
            )
        inputs = tuple(Path(normpath(path)) for path in structure.source_paths)
        checked.extend(from_project(path, "Original input") for path in inputs)
        plan = read_plan(plan_path, inputs=inputs, expected_sha256=revision)
        for index, publication in enumerate(plan.publications, 1):
            record = from_project(Path(normpath(publication)), "Planned record")
            target = staging / f"{index}.run.json"
            _snapshot(record, target)
            staged_records[target] = record.path
            checked.append(record)
        try:
            comparison = comparison_report(
                compare(plan, tuple(staged_records), processes=COMPARE_PROCESSES),
                plan=plan,
            )
        except ValueError as error:
            message = str(error)
            for staged, original in staged_records.items():
                message = message.replace(str(staged), str(original))
            raise ValueError(message) from error
        for item in checked:
            item.check()
    finally:
        files.close()
    return {
        "comparison": {
            **comparison,
            "text": summary_text(comparison["summary"]),
            "record_count": len(staged_records),
            "input_count": len(inputs),
        },
        "plan": plan_view(plan),
        "revision": revision,
        "files": [[item.relative, item.stamp] for item in checked],
    }


def study_rows(job: Any, inputs: dict, text: bytes | None = None) -> tuple | None:
    """Expand a file that declares its own rows, with the caller's auxiliary files."""
    netlab = import_module("netlab")
    file = import_module("netlab.study_file").read_study_file(
        job.model,
        output_dir=job.output.parent,
        steps=local_steps(netlab),
        inputs=inputs,
        source=text,
    )
    rows = tuple(
        replace(row, libraries=job.libraries, results=job.results) for row in file.jobs
    )
    # A plain model has one row, read from the file itself.
    return None if isinstance(rows[0].model, Path) else rows


def _draft(job: Any, inputs: dict, text: bytes | None, row: int) -> tuple[Any, dict]:
    """Build one row of a file and list the rows it declares."""
    rows = study_rows(job, inputs, text)
    if rows is not None and row >= len(rows):
        raise WorkspaceError("The study has no such row.")
    netlab = import_module("netlab")
    model = netlab.preview(
        job if rows is None else rows[row],
        source=text if rows is None else None,
        inputs=inputs,
        steps=local_steps(netlab),
        build_timeout=10,
    )
    return model, _rows_view(rows)


def _rows_view(rows: tuple | None) -> dict:
    if rows is None:
        return {"rows": None}
    label = import_module("netlab.study_file").coordinates_label
    return {
        "rows": [{"name": row.row, "label": label(row.coordinates)} for row in rows]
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


def _render(operation: str, values: tuple) -> dict:
    if operation == "study_rows":
        rows = study_rows(*values)
        settings = rows[0]._study["settings"] if rows else {}
        return {**_rows_view(rows), "report": settings}
    if operation in ("validate", "preview", *_PREVIEW_PAGES):
        text, job, inputs, *extra = values
        options = dict(extra[-1]) if extra else {}
        row = options.pop("row", 0)
        model, rows = _draft(job, inputs, text, row)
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

    views = import_module("netlab.views")
    if operation == "plan":
        from netlab import read_plan
        from netlab._screen_study import plan_screen_report

        artifact, staging = values
        target = staging / "plan.json"
        revision = _snapshot(artifact, target)
        plan = read_plan(target)
        result = views.plan_view(plan)
        screen = {
            "report": plan_screen_report(plan, artifact.path.parent.name),
            "records": [
                (job.row, str(path), plan.receipts.get(job.row), job.coordinates)
                for job, path in zip(plan.rows, plan.publications, strict=True)
            ],
        }
        artifact.check()
        return {"summary": result, "revision": revision, "screen": screen}
    if operation == "compare":
        return _compare(*values)
    if operation in {"screen_summary", "screen_view"}:
        return _screen(operation, values)
    if operation == "source":
        return _source(*values)
    if operation == "revision":
        return {"sha256": values[0].read()}
    if operation == "input":
        artifact, staging = values
        target = staging / artifact.path.name
        sha256 = _snapshot(artifact, target)
        small = artifact.stamp[2] <= MAX_SOURCE
        return {
            "sha256": sha256,
            "study": small and _declares_study(target.read_bytes(), target.name),
        }
    if operation == "revisions":
        return {"sha256": [artifact.read() for artifact in values[0]]}

    raise WorkspaceError("Unknown inspection operation.")


def _screen(operation: str, values: tuple) -> dict:
    from netlab._screen_data import pack_summary, summarize, unpack_summary
    from netlab._screen_study import ScreenConflict, ScreenStudy
    from netlab.views import study_view, table_view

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
        if operation == "screen_summary":
            from ._screen_cache import read_summary, write_summary

            artifact, revision, receipt, report = args
            settings = digest(
                json.dumps(report, sort_keys=True, ensure_ascii=True).encode()
            )
            file_sha256 = artifact.read() if revision is None else revision
            cached = read_summary(file_sha256, settings, receipt)
            if cached is not None:
                if revision is not None and artifact.read() != revision:
                    raise ScreenConflict("Records changed")
                return cached
            run, file_sha256 = checked(artifact, file_sha256, receipt)
            packed = {
                **pack_summary(summarize(run, report=report)),
                "_file_sha256": file_sha256,
            }
            write_summary(file_sha256, settings, _encode(packed, ascii_only=False))
            return packed
        action, request, rows, expected, report, running, artifacts = args
        study = ScreenStudy.from_rows(
            tuple(map(unpack_summary, rows)),
            expected=expected,
            report=report,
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
            return study_view(study, **request)
        view = table_view(study, load=load, **request)
        return {"csv": view} if isinstance(view, str) else view
    except ScreenConflict as error:
        raise WorkspaceError(str(error), code="conflict", status=409) from error
    except TypeError as error:
        raise WorkspaceError("Invalid screen selection.") from error


def _send_result(
    send: Connection,
    render: Callable[[], dict],
    limit: int | None = MAX_VIEW_BYTES,
    *,
    memory: int = PROCESS_MEMORY,
) -> bool:
    from netlab_model import Refused

    try:
        encoded = _encode({"value": render()})
    except WorkspaceError as error:
        failure = [error.message, error.code, error.issues, error.status]
    except Refused as error:
        issues = [
            {
                "rule": refusal.rule,
                "message": refusal.message,
                "places": [asdict(place) for place in refusal.places],
            }
            for refusal in error.refusals
        ]
        failure = [str(error), "invalid", _issues(issues), 400]
    except (ValueError, KeyError, IndexError, OSError) as error:
        failure = [str(error), "invalid", _issues(getattr(error, "issues", ())), 400]
    except MemoryError:
        failure = [
            f"The local operation exceeded its {memory}-byte memory budget.",
            "too_large",
            [],
            413,
        ]
    except RecursionError:
        failure = ["The document is nested too deeply.", "invalid", [], 400]
    except Exception:
        failure = ["The checked view could not be prepared.", "failed", [], 500]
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

    encoded = _encode({"error": failure})
    if limit is not None and len(encoded) > limit:
        encoded = _encode(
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
    if operation == "screen_summary":
        return None
    if operation == "screen_view":
        action, request, *_ = values
        if action == "study":
            return MAX_STUDY_BYTES
        if request.get("format") == "csv":
            return None
    return MAX_VIEW_BYTES


def _inspect(
    send: Connection, operation: str, values: tuple, memory: int, staging: str
) -> None:
    with send:
        enter_worker(memory)
        limit = _inspection_limit(operation, values)
        # All scratch created by the SDK is under the directory owned by the UI.
        tempfile.tempdir = staging
        if operation in {"source", "input", "plan", "compare"}:
            values = (values[0], Path(staging), *values[1:])
        if operation in {"screen_summary", "screen_view"}:
            values = (Path(staging), *values)
        _send_result(
            send,
            lambda: _render(operation, values),
            limit=limit,
            memory=memory,
        )


def _record_view(run: Any, explorer: Any, operation: str, selection: list) -> dict:
    if operation == "screen_case":
        from netlab._screen_case import record_case_view
        from netlab._screen_study import ScreenConflict

        try:
            return record_case_view(run, explorer, **selection[0])
        except ScreenConflict as error:
            raise WorkspaceError(str(error), code="conflict", status=409) from error
    if operation == "row":
        return explorer.row()
    if operation == "run_summary":
        views = import_module("netlab.views")
        return {"text": views.summary_text(views.summary_view(run))}
    if operation == "focus":
        mode, value = selection
        if mode not in ("restore", "find_time"):
            raise WorkspaceError("Unknown focus operation.")
        return explorer.focus_context(value, find_time=mode == "find_time")
    question, *args = selection
    if question not in tuple(run):
        raise WorkspaceError("Unknown question.", code="not_found", status=404)
    if operation == "time":
        return import_module("netlab.views").timeline_view(run[question], *args)
    if operation in _EXPLORER_OPERATIONS:
        *positions, options = args
        return getattr(explorer, operation)(question, *positions, **options)
    raise WorkspaceError("Unknown run view.")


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
            row = record_row(run)
            return row if revision is None else {**row, "_file_sha256": revision}

        if not _send_result(send, open_record, MAX_ROW_SUMMARY, memory=memory):
            return
        while True:
            try:
                operation, selection = json.loads(
                    receive.recv_bytes(_MAX_COMMAND_BYTES)
                )
            except EOFError:
                return
            _send_result(
                send,
                partial(_record_view, run, explorer, operation, selection),
                memory=memory,
            )


def _check_closing(closing: Callable[[], bool]) -> None:
    if closing():
        raise WorkspaceError("The workspace is closing.", code="closed", status=503)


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
            check_worker(process.pid, memory)
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise WorkspaceError(
                    f"The checked view exceeded its {seconds:g} s deadline.",
                    code="timeout",
                    status=503,
                )
            if finished.is_set():
                break
            finished.wait(min(remaining, 0.1))
        if frame is None:
            raise WorkspaceError(
                "The inspection worker exited without a complete reply.",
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
        message, code, issues, status = reply["error"]
        for staged, original in (sources or {}).items():
            message = message.replace(str(staged), str(original))
        raise WorkspaceError(message, code=code, issues=issues, status=status)
    return reply["value"]


class RunReader:
    """Keep one verified run and its public explorer in an isolated child."""

    def __init__(self, *, closing: Event, memory: int = PROCESS_MEMORY) -> None:
        self._closing = closing
        self._memory = memory
        self._closed = Event()
        self._lock = Lock()
        self._session: tuple[BaseProcess, Connection, Connection] | None = None
        self._sources: dict[Path, Path] | None = None
        self._subject: Artifact | Path | None = None

    def _stopping(self) -> bool:
        return self._closing.is_set() or self._closed.is_set()

    def open(
        self,
        staged_path: Path | Artifact,
        *,
        source: Path,
        cancel: Event | None = None,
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
        cancel: Event | None,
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
                return self._request(deadline, _RUN_OPEN_SECONDS, cancel=cancel)
            except BaseException:
                self._dispose()
                raise

    def view(self, operation: str, *selection: Any) -> dict:
        if operation not in _EXPLORER_OPERATIONS and operation not in (
            "time",
            "focus",
            "run_summary",
            "screen_case",
        ):
            raise WorkspaceError("Unknown run view.")
        payload = _encode([operation, selection], ascii_only=operation != "focus")
        seconds = INSPECTION_SECONDS
        if (
            operation == "case"
            and len(selection) == 3
            and isinstance(selection[2], dict)
            and selection[2].get("resolve_delay") is True
        ):
            seconds = _RUN_DELAY_SECONDS
        if operation == "screen_case" and selection[0].get("loads") is True:
            seconds = _RUN_DELAY_SECONDS
        with self._lock:
            if len(payload) > _MAX_COMMAND_BYTES:
                error = WorkspaceError(
                    f"The view request exceeds its {_MAX_COMMAND_BYTES}-byte limit.",
                    code="too_large",
                    status=413,
                )
                raise _artifact_error(error, self._subject)
            return self._request(monotonic() + seconds, seconds, payload)

    def _request(
        self,
        deadline: float,
        seconds: float,
        payload: bytes | None = None,
        *,
        cancel: Event | None = None,
    ) -> dict:
        def stopping() -> bool:
            if cancel is not None and cancel.is_set():
                raise WorkspaceError(
                    "The operation was cancelled.", code="cancelled", status=409
                )
            return self._stopping()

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
            stop_worker(process)
            process.join()
            process.close()

    def close(self) -> None:
        self._closed.set()
        with self._lock:
            self._dispose()


def inspect(
    operation: str,
    *values: Any,
    sources: dict[Path, Path] | None = None,
    source: Path | None = None,
    closing: Event | None = None,
    cancel: Event | None = None,
    memory: int = PROCESS_MEMORY,
    seconds: int = INSPECTION_SECONDS,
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
        context = get_context("spawn")
        receive, send = context.Pipe(duplex=False)
        with TemporaryDirectory(prefix="netlab-inspect-") as staging, receive, send:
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
                stop_worker(process)
                process.close()
            if operation == "plan" or operation == "compare":
                assert artifact is not None
                sources = {Path(staging) / "plan.json": artifact.path}
            return _result(reply, sources)
    except WorkspaceError as error:
        updated = _artifact_error(error, artifact if artifact is not None else source)
        if updated is error:
            raise
        raise updated from error


def local_steps(netlab: Any) -> dict:
    allowed = {
        "add",
        "geography",
        "sites",
        "site_links",
        "traffic",
        "sizing",
        "ports",
        "wiring",
        "equipment",
    }
    return {
        name: step for name, step in netlab.builtin_steps().items() if name in allowed
    }


def _issues(issues: Any) -> list:
    return import_module("netlab.views").issues_view(issues) if issues else []
