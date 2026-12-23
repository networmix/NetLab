"""The bounded controller for a local SDK batch."""

from __future__ import annotations

import json
from collections.abc import Iterator
from concurrent.futures import CancelledError
from contextlib import contextmanager
from importlib import import_module
from multiprocessing import get_context
from multiprocessing.connection import Connection
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import monotonic
from typing import Any

from ._inspection import MAX_ROW_SUMMARY, local_steps, record_row
from ._project_files import MAX_ARTIFACT, MAX_SOURCE, ProjectFiles, digest
from ._worker_limits import check_worker, enter_worker, stop_worker
from .errors import WorkspaceError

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
) -> None:
    directory = None
    try:
        enter_worker()
        netlab = import_module("netlab")
        views = import_module("netlab.views")
        cancel = Event()

        def relay() -> None:
            # The parent stops the batch by closing its end of the pipe.
            stop.poll(None)
            cancel.set()

        if stop.poll():
            cancel.set()
        Thread(target=relay, daemon=True).start()

        if report is not None and submitted_settings is not None:
            from dataclasses import replace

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
        outputs = {job.row: job.output for job in jobs}
        publication = ProjectFiles(plan_path.parent)
        directory = publication
        if publication.identity != output_parent:
            raise WorkspaceError("The publication folder changed before dispatch.")

        def event(update: Any) -> None:
            summary = chosen = revision = None
            if update.kind == "published":
                path = outputs[update.row]
                try:
                    data = publication.read(
                        (path.name,), MAX_ARTIFACT, parent=output_parent
                    )
                    with TemporaryDirectory(prefix="netlab-view-") as scratch:
                        copy = Path(scratch) / path.name
                        copy.write_bytes(data)
                        run = netlab.read_run(copy)
                except (ValueError, OSError) as error:
                    raise WorkspaceError(
                        f"Published evidence for row {update.row!r} could not be checked."
                    ) from error
                if (
                    update.content_sha256 is None
                    or run.row != update.row
                    or run.content_sha256 != update.content_sha256
                ):
                    raise WorkspaceError(
                        f"Published evidence for row {update.row!r} does not match the producer."
                    )
                revision = digest(data)
                summary = record_row(run)
                if (
                    len(
                        json.dumps(
                            summary, ensure_ascii=False, allow_nan=False
                        ).encode()
                    )
                    > MAX_ROW_SUMMARY
                ):
                    summary = {
                        "status": update.status,
                        "reason": "The run summary exceeds the project response limit.",
                    }
                if update.row == selection.get("row"):
                    chosen = _selection(run, selection)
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
            input_max_bytes=MAX_SOURCE,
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
    selection: dict,
    cancel: Event,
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
