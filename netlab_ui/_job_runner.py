"""Run a batch of the workspace in a child process that can be stopped."""

from __future__ import annotations

import tempfile
from collections.abc import Iterator
from concurrent.futures import CancelledError
from contextlib import contextmanager
from dataclasses import replace
from importlib import import_module
from multiprocessing import get_context
from multiprocessing.connection import Connection
from pathlib import Path
from threading import Event, Thread
from time import monotonic
from typing import TYPE_CHECKING, Any

from ._inspection import study_rows
from ._project_files import ProjectFiles
from ._worker_limits import (
    PROCESS_MEMORY,
    WorkerMemoryExceeded,
    check_worker,
    close_worker,
    enter_worker,
    memory_label,
    stop_worker,
)
from .errors import WorkspaceError

if TYPE_CHECKING:
    from netlab import ModelJob, Run


def _memory_refusal(scope: str, memory: int) -> str:
    return (
        f"{scope} exceeded its {memory_label(memory)} memory budget, "
        "which you can raise with --row-memory-mib."
    )


def _memory_issue(run: Run) -> dict:
    # Linux may refuse an allocation through RLIMIT_AS before the RSS sampler
    # sees it. Send only the diagnostic, never the record or its answers.
    memory_errors = {"MemoryError", "_ArrayMemoryError"}
    return {
        "memory_exceeded": any(issue["rule"] in memory_errors for issue in run.issues)
        or any(
            issue["rule"] in memory_errors
            for outcome in run.values()
            for issue in outcome.issues
        )
    }


def _execute(
    send: Connection,
    stop: Connection,
    jobs: tuple,
    inputs: dict[Path, str],
    report: dict | None,
    build_timeout: float,
    plan_path: Path,
    output_parent: tuple[int, int],
    study: ModelJob | None,
    row_memory: int,
    staging: str,
    rows_at_once: int,
) -> None:
    directory = None
    previous_tempdir = tempfile.tempdir
    tempfile.tempdir = staging
    try:
        enter_worker(row_memory)
        netlab = import_module("netlab")
        cancel = Event()

        def relay() -> None:
            # The parent stops the batch by closing its end of the pipe.
            stop.poll(None)
            cancel.set()

        if stop.poll():
            cancel.set()
        Thread(target=relay, daemon=True).start()

        if study is not None:
            # The checked digests bind the file to the bytes that named these rows.
            rows, _ = study_rows(study, inputs)
            jobs = tuple(
                replace(
                    row,
                    output=job.output,
                    workers=study.workers,
                    timeout=study.timeout,
                )
                for row, job in zip(rows or (), jobs, strict=True)
            )
        publication = ProjectFiles(plan_path.parent)
        directory = publication
        if publication.identity != output_parent:
            raise WorkspaceError("The publication folder changed before dispatch.")

        def event(update: Any) -> None:
            if update.report is not None:
                # The model of the row names the questions that the metrics read.
                send.send(("report", update.report))
            send.send(
                (
                    "event",
                    (
                        update.row,
                        update.stage,
                        update.kind,
                        update.status,
                        update.content_sha256,
                        update.file_sha256,
                    ),
                )
            )
            if update.projection and update.projection["memory_exceeded"]:
                raise MemoryError

        batch = netlab.run_jobs(
            jobs,
            processes=rows_at_once,
            build_timeout=build_timeout,
            steps=netlab.builtin_steps(),
            inputs=inputs,
            report=report,
            on_event=event,
            project_run=_memory_issue,
            cancel=cancel,
            output_parent=output_parent,
            overwrite=False,
            plan_path=plan_path,
        )
        if batch.plan_sha256 is not None:
            send.send(("plan", batch.plan_sha256))
        send.send(("completed", None))
    except CancelledError:
        send.send(("cancelled", None))
    except (ValueError, OSError) as error:
        send.send(("failed", str(error)))
    except MemoryError:
        send.send(("failed", _memory_refusal("A run process", row_memory)))
    except Exception:
        send.send(("failed", "The local batch could not be completed."))
    finally:
        tempfile.tempdir = previous_tempdir
        if directory is not None:
            directory.close()
        send.close()


@contextmanager
def run_batch(
    jobs: tuple,
    inputs: dict[Path, str],
    report: dict | None,
    build_timeout: float,
    plan_path: Path,
    output_parent: tuple[int, int],
    cancel: Event,
    study: ModelJob | None = None,
    *,
    rows_at_once: int = 1,
    row_memory: int = PROCESS_MEMORY,
) -> Iterator[Iterator[tuple[str, Any]]]:
    context = get_context("spawn")
    receive, send = context.Pipe(duplex=False)
    # Closing a pipe never waits for the child. Setting a multiprocessing.Event
    # waits for each waiter to wake, forever if the child exited or froze.
    stopped, stop = context.Pipe(duplex=False)
    memory = row_memory * min(rows_at_once, len(jobs))

    def updates() -> Iterator[tuple[str, Any]]:
        until = None
        while until is None or monotonic() < until:
            try:
                check_worker(process.pid, memory, process_memory=row_memory)
            except WorkerMemoryExceeded as error:
                stop_worker(process)
                scope = (
                    "The run"
                    if error.scope == "The local operation"
                    else "A run process"
                )
                yield "failed", _memory_refusal(scope, error.budget)
                return
            except WorkspaceError:
                stop_worker(process)
                raise
            if cancel.is_set() and not stop.closed:
                stop.close()
                until = monotonic() + 3
            if receive.poll(0.1):
                try:
                    kind, data = receive.recv()
                except EOFError as error:
                    raise WorkspaceError(
                        "The batch stopped unexpectedly. Published records are kept."
                    ) from error
                yield kind, data
                if kind in {"completed", "cancelled", "failed"}:
                    return
        yield "cancelled", None

    with (
        receive,
        send,
        stopped,
        stop,
        tempfile.TemporaryDirectory(prefix="netlab-run-") as staging,
    ):
        process = context.Process(
            target=_execute,
            args=(
                send,
                stopped,
                jobs,
                inputs,
                report,
                build_timeout,
                plan_path,
                output_parent,
                study,
                row_memory,
                staging,
                rows_at_once,
            ),
        )
        process.start()
        send.close()
        stopped.close()
        try:
            yield updates()
        finally:
            process.join(0.2)
            if process.is_alive():
                stop.close()
                process.join(2)
            close_worker(process)
