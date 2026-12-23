"""The bounded controller for a local SDK batch."""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import CancelledError
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from importlib import import_module
from multiprocessing import get_context
from multiprocessing.connection import Connection
from pathlib import Path
from threading import Event, Thread
from time import monotonic
from typing import TYPE_CHECKING, Any

from ._inspection import _run_listing, local_steps, study_rows
from ._project_files import ProjectFiles
from ._worker_limits import check_worker, enter_worker, stop_worker
from .errors import WorkspaceError

if TYPE_CHECKING:
    from netlab import ModelJob

MAX_BATCH_SECONDS = 180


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
    selection: dict,
    study: ModelJob | None,
) -> None:
    directory = None
    try:
        enter_worker()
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
            rows = study_rows(study, inputs)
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
            summary = chosen = revision = None
            if update.kind == "published":
                projection = update.projection or {}
                revision = update.file_sha256
                summary = projection.get("summary")
                chosen = projection.get("selection")
                if summary is None:
                    path = next(job.output for job in jobs if job.row == update.row)
                    summary = {
                        "status": update.status,
                        "content_sha256": update.content_sha256,
                        "reason": f"{path} ({update.file_size} bytes): {projection.get('error', 'No checked summary is available.')}",
                    }
            send.send(
                (
                    "event",
                    (
                        update.row,
                        update.stage,
                        update.kind,
                        update.status,
                        summary,
                        chosen,
                        revision,
                    ),
                )
            )

        batch = netlab.run_jobs(
            jobs,
            processes=1,
            build_timeout=build_timeout,
            steps=local_steps(netlab),
            inputs=inputs,
            report=report,
            on_event=event,
            project_run=partial(_project, selection=selection),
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
    selection: dict,
    cancel: Event,
    study: ModelJob | None = None,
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
            selection,
            study,
        ),
    )
    deadline = monotonic() + MAX_BATCH_SECONDS

    def updates() -> Iterator[tuple[str, Any]]:
        until = deadline
        while monotonic() < until:
            try:
                check_worker(process.pid)
            except WorkspaceError:
                stop_worker(process)
                raise
            if cancel.is_set() and not stop.closed:
                stop.close()
                until = min(until, monotonic() + 3)
            if receive.poll(0.1):
                try:
                    kind, data = receive.recv()
                except EOFError as error:
                    raise WorkspaceError(
                        "The batch controller stopped before completion."
                    ) from error
                yield kind, data
                if kind in {"completed", "cancelled", "failed"}:
                    return
        if cancel.is_set():
            yield "cancelled", None
        else:
            raise WorkspaceError(
                "The local batch exceeded its deadline.", code="timeout", status=503
            )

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


def _project(run: Any, *, selection: dict) -> dict:
    try:
        summary = _run_listing(run)
        chosen = _selection(run, selection) if run.row == selection.get("row") else None
    except MemoryError:
        return {"error": "The run listing exceeded the process memory limit."}
    except Exception as error:
        return {"error": str(error) or type(error).__name__}
    return {"summary": summary, "selection": chosen}


def _selection(run: Any, requested: dict) -> dict | None:
    question, case_index = requested["question"], requested["case_index"]
    if question not in tuple(run):
        return None
    outcome = run[question]
    chosen = {"question": question, "case_index": None}
    if case_index is None:
        for index, study in enumerate(outcome.time_studies):
            if study.runs:
                chosen.update(study_index=index, run_index=0)
                break
    elif 0 <= case_index < len(outcome.cases):
        chosen["case_index"] = case_index
    return chosen
