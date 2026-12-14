"""Run checked artifact reads and projections under an outer deadline."""

from __future__ import annotations

import json
from dataclasses import asdict
from importlib import import_module
from multiprocessing import get_context
from multiprocessing.connection import Connection
from pathlib import Path
from threading import Event
from time import monotonic
from typing import Any

from ._project_files import MAX_SOURCE
from ._worker_limits import PROCESS_MEMORY, check_worker, enter_worker, stop_worker
from .errors import WorkspaceError

MAX_VIEW_BYTES = 4 * 1024 * 1024
MAX_ROW_SUMMARY = MAX_VIEW_BYTES // 64
INSPECTION_SECONDS = 15


def _render(operation: str, values: tuple) -> dict:
    if operation == "validate_new":
        from netlab_model import build_model, read_document

        text, source = values
        build_model(read_document(text, name=source))
        return {}
    if operation in ("validate", "preview"):
        from netlab_model import question_order

        text, job, inputs = values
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
        views = import_module("netlab.views")
        types = model.questions.column("type")
        questions = [
            {
                "name": name,
                "type": types.value_at(int(model.questions.rows((name,))[0])),
            }
            for name in question_order(model)
        ]
        return {
            "topology": views.topology_view(netlab.topology(model)),
            "questions": questions,
        }

    from netlab import read_run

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
            run = read_run(path)
            if run.row is None or run.row in records:
                raise ValueError("Select exactly one run record for each plan row.")
            records[run.row] = run
        return {
            "comparison": views.comparison_view(sdk.compare(plan, records), plan=plan),
            "summary": views.plan_view(plan),
        }

    path, *selection = values
    run = read_run(path)
    if operation in ("summary", "row"):
        return views.run_view(run, detail=operation == "row")
    question, *indices = selection
    if question not in tuple(run):
        raise WorkspaceError("Unknown question.", code="not_found", status=404)
    if operation == "case":
        return views.case_view(run[question], indices[0], include_topology=True)
    return views.timeline_view(run[question], *indices)


def _inspect(send: Connection, operation: str, values: tuple, memory: int) -> None:
    try:
        enter_worker(memory)
        from netlab_model import Refused

        try:
            result = {"value": _render(operation, values)}
        except WorkspaceError as error:
            result = {"error": [error.message, error.code, error.issues, error.status]}
        except Refused as error:
            issues = [
                {
                    "rule": refusal.rule,
                    "message": refusal.message,
                    "places": [asdict(place) for place in refusal.places],
                }
                for refusal in error.refusals
            ]
            result = {"error": [str(error), "invalid", _issues(issues), 400]}
        except (ValueError, KeyError, IndexError, OSError) as error:
            result = {
                "error": [
                    str(error),
                    "invalid",
                    _issues(getattr(error, "issues", ())),
                    400,
                ]
            }
        except MemoryError:
            result = {
                "error": [
                    "The local operation exceeded its memory budget.",
                    "too_large",
                    [],
                    413,
                ]
            }
        except Exception:
            result = {
                "error": ["The checked view could not be prepared.", "failed", [], 500]
            }
        encoded = json.dumps(result, ensure_ascii=False, allow_nan=False).encode(
            "utf-8"
        )
        limit = MAX_ROW_SUMMARY if operation == "summary" else MAX_VIEW_BYTES
        if len(encoded) > limit:
            encoded = (
                b'{"error":["This view exceeds the response size limit.",'
                b'"too_large",[],413]}'
            )
        send.send_bytes(encoded)
    finally:
        send.close()


def inspect(
    operation: str,
    *values: Any,
    sources: dict[Path, Path] | None = None,
    closing: Event | None = None,
    memory: int = PROCESS_MEMORY,
) -> dict:
    if closing is not None and closing.is_set():
        raise WorkspaceError("The workspace is closing.", code="closed", status=503)
    context = get_context("spawn")
    receive, send = context.Pipe(duplex=False)
    process = context.Process(target=_inspect, args=(send, operation, values, memory))
    with receive, send:
        process.start()
        send.close()
        deadline = monotonic() + INSPECTION_SECONDS
        try:
            while not receive.poll(0.1):
                if closing is not None and closing.is_set():
                    raise WorkspaceError(
                        "The workspace is closing.", code="closed", status=503
                    )
                check_worker(process.pid, memory)
                if monotonic() >= deadline:
                    raise WorkspaceError(
                        "The checked view exceeded its deadline.",
                        code="timeout",
                        status=503,
                    )
            try:
                reply = json.loads(receive.recv_bytes(MAX_VIEW_BYTES))
            except (EOFError, OSError) as error:
                raise WorkspaceError(
                    "The checked view could not be prepared.", code="failed", status=500
                ) from error
        finally:
            process.join(0.1)
            stop_worker(process)
            process.close()
    if "error" in reply:
        message, code, issues, status = reply["error"]
        for staged, original in (sources or {}).items():
            message = message.replace(str(staged), str(original))
        raise WorkspaceError(message, code=code, issues=issues, status=status)
    return reply["value"]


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
