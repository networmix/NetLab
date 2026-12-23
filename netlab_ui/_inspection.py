"""Run checked artifact reads and projections under an outer deadline."""

from __future__ import annotations

import gc
import json
from collections.abc import Callable
from dataclasses import asdict
from functools import partial
from importlib import import_module
from multiprocessing import get_context
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic
from typing import Any

from ._project_files import MAX_SOURCE, digest
from ._worker_limits import PROCESS_MEMORY, check_worker, enter_worker, stop_worker
from .errors import WorkspaceError

MAX_VIEW_BYTES = 4 * 1024 * 1024
MAX_ROW_SUMMARY = MAX_VIEW_BYTES // 64
INSPECTION_SECONDS = 15
_RUN_OPEN_SECONDS = 60
_RUN_DELAY_SECONDS = 90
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
    """The row of one run in the project: its header and its short answer."""
    views = import_module("netlab.views")
    row = views.run_view(run)
    whole = {**row, "summary": views.summary_view(run)}
    if len(_encode({"value": whole})) <= MAX_ROW_SUMMARY:
        return whole
    return {
        **row,
        "summary": {"reason": "The summary exceeds the project response limit."},
    }


def _render(operation: str, values: tuple) -> dict:
    if operation == "validate_new":
        from netlab_model import build_model, read_document

        text, source = values
        build_model(read_document(text, name=source))
        return {}
    if operation in ("validate", "preview", *_PREVIEW_PAGES):
        text, job, inputs, *extra = values
        netlab = import_module("netlab")
        model = netlab.preview(
            job,
            source=text,
            inputs=inputs,
            input_max_bytes=MAX_SOURCE,
            steps=local_steps(netlab),
            build_timeout=10,
        )
        if operation == "validate":
            return {}
        if operation == "preview":
            provenance, options = extra
            return _preview_view(model, provenance, options)
        (options,) = extra
        page = getattr(import_module("netlab.views"), _PREVIEW_PAGES[operation])
        return page(model, **options)

    views = import_module("netlab.views")
    if operation == "plan":
        from netlab import read_plan

        return views.plan_view(read_plan(values[0]))
    if operation == "compare":
        sdk = import_module("netlab")
        plan_path, record_paths, input_paths, expected_sha256 = values
        plan = sdk.read_plan(
            plan_path,
            inputs=input_paths,
            expected_sha256=expected_sha256,
            input_max_bytes=MAX_SOURCE,
        )
        records = {}
        for path in record_paths:
            run = _read_run(path)
            if run.row is None or run.row in records:
                raise ValueError("Select exactly one run record for each plan row.")
            records[run.row] = run
        return {
            "comparison": views.comparison_view(sdk.compare(plan, records), plan=plan),
            "summary": views.plan_view(plan),
        }

    raise WorkspaceError("Unknown inspection operation.")


def _send_result(
    send: Connection, render: Callable[[], dict], limit: int = MAX_VIEW_BYTES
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
            "The local operation exceeded its memory budget.",
            "too_large",
            [],
            413,
        ]
    except Exception:
        failure = ["The checked view could not be prepared.", "failed", [], 500]
    else:
        if len(encoded) <= limit:
            send.send_bytes(encoded)
            return True
        failure = ["This view exceeds the response size limit.", "too_large", [], 413]

    encoded = _encode({"error": failure})
    if len(encoded) > limit:
        encoded = (
            b'{"error":["This view exceeds the response size limit.",'
            b'"too_large",[],413]}'
        )
    send.send_bytes(encoded)
    return False


def _inspect(send: Connection, operation: str, values: tuple, memory: int) -> None:
    with send:
        enter_worker(memory)
        _send_result(send, lambda: _render(operation, values))


def _record_view(run: Any, explorer: Any, operation: str, selection: list) -> dict:
    if operation == "row":
        return explorer.row()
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
    receive: Connection, send: Connection, path: Path, memory: int
) -> None:
    with receive, send:
        enter_worker(memory)
        run = explorer = None

        def open_record() -> dict:
            nonlocal run, explorer
            views = import_module("netlab.views")
            run = _read_run(path)
            # The record stays until the worker ends: collections leave it out.
            gc.freeze()
            explorer = views.RunExplorer(run)
            return record_row(run)

        if not _send_result(send, open_record, MAX_ROW_SUMMARY):
            return
        while True:
            try:
                operation, selection = json.loads(
                    receive.recv_bytes(_MAX_COMMAND_BYTES)
                )
            except EOFError:
                return
            _send_result(
                send, partial(_record_view, run, explorer, operation, selection)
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
    command: tuple[Connection, bytes] | None = None,
) -> dict:
    frame: bytes | None = None
    finished = Event()

    def exchange() -> None:
        nonlocal frame
        try:
            if command is not None:
                send, payload = command
                send.send_bytes(payload)
            frame = receive.recv_bytes(MAX_VIEW_BYTES)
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
                    "The checked view exceeded its deadline.",
                    code="timeout",
                    status=503,
                )
            if finished.is_set():
                break
            finished.wait(min(remaining, 0.1))
        if frame is None:
            raise WorkspaceError(
                "The checked view could not be prepared.", code="failed", status=500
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

    def _stopping(self) -> bool:
        return self._closing.is_set() or self._closed.is_set()

    def open(self, staged_path: Path, *, source: Path) -> dict:
        with self._lock:
            _check_closing(self._stopping)
            if self._session is not None:
                raise WorkspaceError("A run is already open.")
            context = get_context("spawn")
            commands, send = context.Pipe(duplex=False)
            receive, replies = context.Pipe(duplex=False)
            process = context.Process(
                target=_read_record, args=(commands, replies, staged_path, self._memory)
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
            self._sources = {staged_path: source}
            try:
                return self._request(deadline)
            except BaseException:
                self._dispose()
                raise

    def view(self, operation: str, *selection: Any) -> dict:
        if operation not in _EXPLORER_OPERATIONS and operation not in ("time", "focus"):
            raise WorkspaceError("Unknown run view.")
        payload = _encode([operation, selection], ascii_only=operation != "focus")
        if len(payload) > _MAX_COMMAND_BYTES:
            raise WorkspaceError(
                "The view request is too large.", code="too_large", status=413
            )
        seconds = INSPECTION_SECONDS
        if (
            operation == "case"
            and len(selection) == 3
            and isinstance(selection[2], dict)
            and selection[2].get("resolve_delay") is True
        ):
            seconds = _RUN_DELAY_SECONDS
        with self._lock:
            return self._request(monotonic() + seconds, payload)

    def _request(self, deadline: float, payload: bytes | None = None) -> dict:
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
                closing=self._stopping,
                memory=self._memory,
                deadline=deadline,
                command=None if payload is None else (send, payload),
            )
        except BaseException:
            self._dispose()
            raise
        try:
            return _result(reply, self._sources)
        except WorkspaceError as error:
            if error.status >= 500:
                self._dispose()
            raise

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
    closing: Event | None = None,
    memory: int = PROCESS_MEMORY,
) -> dict:
    def stopping() -> bool:
        return closing is not None and closing.is_set()

    _check_closing(stopping)
    context = get_context("spawn")
    receive, send = context.Pipe(duplex=False)
    process = context.Process(target=_inspect, args=(send, operation, values, memory))
    with receive, send:
        process.start()
        send.close()
        try:
            reply = _receive_reply(
                receive,
                process,
                closing=stopping,
                memory=memory,
                deadline=monotonic() + INSPECTION_SECONDS,
            )
        finally:
            process.join(0.1)
            stop_worker(process)
            process.close()
    return _result(reply, sources)


def local_steps(netlab: Any) -> dict:
    allowed = {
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
