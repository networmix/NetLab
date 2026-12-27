"""Run a batch of the workspace in a child process that can be stopped."""

from __future__ import annotations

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
from ._worker_limits import PROCESS_MEMORY, check_worker, enter_worker, stop_worker
from .errors import WorkspaceError

if TYPE_CHECKING:
    from netlab import ModelJob


def _execute(
    send: Connection,
    stop: Connection,
    jobs: tuple,
    inputs: dict[Path, str],
    report: dict | None,
    build_timeout: float,
    plan_path: Path,
    output_parent: tuple[int, int],
    submitted_settings: dict[str, frozenset[str]] | None,
    study: ModelJob | None,
    row_memory: int,
    rows_at_once: int,
) -> None:
    directory = None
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
        elif report is not None and submitted_settings is not None:
            settings = netlab.readings(report)
            jobs = tuple(
                replace(
                    job,
                    **{
                        name: value
                        for name, value in settings.items()
                        if name not in submitted_settings[job.row]
                    },
                )
                for job in jobs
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

        batch = netlab.run_jobs(
            jobs,
            processes=rows_at_once,
            build_timeout=build_timeout,
            steps=netlab.builtin_steps(),
            inputs=inputs,
            report=report,
            on_event=event,
            cancel=cancel,
            output_parent=output_parent,
            overwrite=False,
        )
        if batch.study is not None:
            sha256 = netlab.write_plan(
                plan_path, batch.study, output_parent=output_parent, overwrite=False
            )
            send.send(("plan", sha256))
        send.send(("completed", None))
    except CancelledError:
        send.send(("cancelled", None))
    except (ValueError, OSError) as error:
        send.send(("failed", str(error)))
    except MemoryError:
        send.send(("failed", "The local batch exceeded its memory budget."))
    except Exception:
        send.send(("failed", "The local batch could not be completed."))
    finally:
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
    submitted_settings: dict[str, frozenset[str]] | None,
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
            submitted_settings,
            study,
            row_memory,
            rows_at_once,
        ),
    )
    memory = row_memory * min(rows_at_once, len(jobs))

    def updates() -> Iterator[tuple[str, Any]]:
        until = None
        while until is None or monotonic() < until:
            try:
                check_worker(process.pid, memory, process_memory=row_memory)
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

    with receive, send, stopped, stop:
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
            stop_worker(process)
            process.close()
