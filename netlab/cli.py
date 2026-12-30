"""Command-line adapters for the NetLab library services."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import shlex
import sys
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any, NoReturn, TextIO, cast

from .log_config import configure_from_env, set_global_log_level

if TYPE_CHECKING:
    from .artifacts import _AtomicTarget
    from .jobs import JobEvent, ModelJob
    from .results import Issue, Run
    from .study import StudyReport


class _Usage(Exception):
    def __init__(self, parser: _Parser, message: str) -> None:
        super().__init__(message)
        self.parser = parser


class _Help(Exception):
    def __init__(self, parser: _Parser) -> None:
        self.parser = parser


class _Parser(argparse.ArgumentParser):
    command: str | None = None

    def error(self, message: str) -> NoReturn:
        raise _Usage(self, message)

    def print_help(self, file: Any = None) -> NoReturn:
        raise _Help(self)


@dataclass(frozen=True)
class _Diagnostic:
    issue: Issue
    job: ModelJob | None = None
    question: str | None = None
    source: Path | None = None
    window: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        # --max-rows does not reach the models a recipe step builds.
        if self.issue["rule"] == "too-large" and not any(
            place["key_path"][:1] == ["recipe"]
            for place in self.issue.get("places", ())
        ):
            message = f"{self.issue.get('message')} with --max-rows"
            object.__setattr__(self, "issue", {**self.issue, "message": message})

    def text(self) -> str:
        places = [
            f"{place['source']}:{place['line']}:{place['column']}"
            if place["line"]
            else place["source"]
            for place in self.issue.get("places", ())
        ]
        if not places and self.source is not None:
            places.append(str(self.source))
        prefix = "" if self.job is None else f"{self.job.row}: "
        if self.question is not None:
            prefix += f"{self.question}: "
        message = self.issue.get("message") or self.issue["rule"]
        location = f" ({', '.join(places)})" if places else ""
        return f"{prefix}{message}{location}"

    def view(self) -> dict:
        from .views import issues_view

        (result,) = issues_view((self.issue,))
        if self.job is not None:
            result["row"] = self.job.row
            if self.job._study is not None:
                result["coordinates"] = dict(self.job.coordinates)
            if self.job.time_seed is not None:
                result["seed"] = str(self.job.time_seed)
        if self.question is not None:
            result["question"] = self.question
        if self.source is not None:
            result["source"] = str(self.source)
        if self.window is not None:
            result["window"] = self.window
        return result


@dataclass
class _Reply:
    code: int = 0
    data: dict | None = None
    issues: list[_Diagnostic] = field(default_factory=list)
    text: str = ""
    warnings: list[str] = field(default_factory=list)


def _problem(code: int, rule: str, message: str, *, data: dict | None = None) -> _Reply:
    return _Reply(code, data, [_Diagnostic({"rule": rule, "message": message})])


def _model_inputs(source: Path, *, directory: bool) -> list[Path]:
    if not directory:
        return [source]
    from ._order import by_number

    paths = sorted(
        (
            path
            for path in source.iterdir()
            if path.suffix in {".yaml", ".yml", ".json"}
            and not path.name.endswith((".run.json", ".plan.json"))
            and path.is_file()
        ),
        key=lambda path: by_number(path.name),
    )
    if not paths:
        raise ValueError(f"No model files in {source}")
    return paths


def _file_error(error, source: Path) -> _Reply:
    from .results import _issue

    return _Reply(
        2,
        issues=[_Diagnostic(_issue(issue), source=source) for issue in error.refusals],
    )


def _source(job: ModelJob) -> Path | None:
    if job._study is not None:
        return Path(job._study["path"])
    path = job.recipe if isinstance(job.recipe, Path) else job.model
    return path if isinstance(path, Path) else None


def _row_issues(result: Run) -> Iterator[tuple[Issue, str | None, dict | None]]:
    """The issues of a run, each with its question and its time window, if any."""
    for issue in result.issues:
        yield issue, None, None
    for name in result:
        outcome = result[name]
        if outcome.status != "answered":
            issues = outcome.issues or (
                {
                    "rule": "missing_input",
                    "message": f"missing answers: {', '.join(outcome.missing_inputs)}",
                    "names": list(outcome.missing_inputs),
                },
            )
            for issue in issues:
                yield issue, name, None
        elif outcome.type == "loss_over_time":
            detail = None
            for study_index, study in enumerate(outcome.time_studies):
                for run_index, run in enumerate(study.runs):
                    if run.complete:
                        continue
                    from .views import json_value, outcome_view

                    if detail is None:
                        detail = outcome_view(outcome, detail=True)["time_studies"]
                    header = detail[study_index]
                    window = {
                        **header["runs"][run_index],
                        "seed": header["seed"],
                        "lost": json_value(run.lost),
                    }
                    issue: Issue = {
                        "rule": "incomplete-window",
                        "message": run.status,
                    }
                    yield issue, name, window


def _progress(jobs: Sequence[ModelJob]) -> Callable[[JobEvent], None]:
    """Write each step of a batch to stderr with its row, stage and time."""
    from ._view_summary import row_label

    places = {
        job.row: f"[{index}/{len(jobs)}] {row_label(job.row, job.coordinates)}"
        for index, job in enumerate(jobs, 1)
    }
    since: dict[str, float] = {}
    queued = set()

    def show(event: JobEvent) -> None:
        now = perf_counter()
        if event.kind == "queued" and event.row in queued:
            text = "stopped because free memory ran out, will start again"
        elif event.kind == "queued":
            queued.add(event.row)
            return
        elif event.kind == "started":
            text = str(event.stage)
        elif event.kind in ("finished", "published"):
            step = event.stage or "record"
            text = f"{step} {event.status}"
            if event.row in since:
                text += f" · {now - since[event.row]:.1f} s"
        else:
            return
        since[event.row] = now
        _write(f"{places[event.row]} · {text}", sys.stderr)

    return show


def _new_model_file(path: Path) -> _AtomicTarget:
    """Reserve nothing, but refuse a name in use before any work is done."""
    from .artifacts import _AtomicTarget
    from .jobs import _resolved_output

    if path.suffix not in (".json", ".yaml", ".yml"):
        raise ValueError(f"{path}: --save-model writes .json, .yaml or .yml")
    try:
        return _AtomicTarget.capture(_resolved_output(path), overwrite=False)
    except FileExistsError:
        raise ValueError(
            f"{path}: already exists, and --save-model only writes a new file"
        ) from None


def _save_model(target: _AtomicTarget, run: Run) -> None:
    """Create the file, or fail if its name was taken since the check."""
    from netlab_model import model_document, write_model

    if run.model is None:
        raise ValueError(f"{target.path}: not written, the recipe built no model")
    text = (
        json.dumps(model_document(run.model), ensure_ascii=False, allow_nan=False)
        if target.path.suffix == ".json"
        else write_model(run.model)
    )
    try:
        with target.open() as stream:
            stream.write(text.encode("utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"{target.path}: model not written. {error}") from error


def _new_run_directory(source: Path) -> tuple[Path, Path | None]:
    root = Path("results")
    root.mkdir(exist_ok=True)
    if root.is_symlink():
        raise ValueError(f"{root}: choose a real directory with --output-dir")
    name = source.name if source.is_dir() else source.stem
    if not name or name == "..":
        name = source.resolve().name or "root"
    prefix = f"{name}-"
    number = 0
    previous = None
    for entry in root.iterdir():
        if entry.name.startswith(prefix):
            suffix = entry.name[len(prefix) :]
            if suffix.isascii() and suffix.isdecimal():
                index = int(suffix)
                number = max(number, index)
                if (
                    (previous is None or index > previous[0])
                    and not entry.is_symlink()
                    and entry.is_dir()
                    and any(entry.glob("*.run.json"))
                ):
                    previous = index, entry
    while True:
        number += 1
        folder = root / f"{prefix}{number}"
        try:
            folder.mkdir()
        except FileExistsError:
            continue
        return folder, previous[1] if previous else None


def _cmd_model(args: argparse.Namespace, _machine: bool) -> _Reply:
    created = args.output_dir is None
    previous = None
    args.output_parent = None
    if created:
        args.output_dir, previous = _new_run_directory(args.source)
        info = args.output_dir.stat()
        args.output_parent = (info.st_dev, info.st_ino)
    folder: Path = args.output_dir
    try:
        _write(f"Results: {folder}", sys.stderr)
        reply = _run_models(args, _machine)
        if (
            previous is not None
            and reply.code in (0, 1)
            and any(folder.glob("*.run.json"))
        ):
            _write(
                shlex.join(["netlab", "diff", str(previous), str(folder)]), sys.stderr
            )
        return reply
    finally:
        if created:
            # Remove only our own empty directory. Published rows survive a stop.
            try:
                info = folder.lstat()
                if (info.st_dev, info.st_ino) == args.output_parent:
                    folder.rmdir()
            except OSError:
                pass
        if folder.is_dir():
            _write(f"Results: {folder}", sys.stderr)


def _run_models(args: argparse.Namespace, _machine: bool) -> _Reply:
    from .tasks import early_worker

    solvers = (
        () if args.command == "build" else ("ngraph.frontend", "netlab_sim.frontend")
    )
    # Python and the packages load there while this process reads the files.
    with early_worker("netlab.jobs", *solvers):
        return _run_rows(args, _machine)


def _run_rows(args: argparse.Namespace, _machine: bool) -> _Reply:
    from netlab_model import Refused

    from .jobs import ModelJob, _check_paths
    from .pipeline import InputError, preview
    from .results import TimeSelection
    from .study_file import read_study_file, record_loads

    build = args.command == "build"
    loads = not build and args.loads
    delivery = None if build else args.delivery
    recovery = None if build else args.recovery
    if loads and delivery is False:
        args.parser.error(
            "--loads records delivery and cannot be used with --no-delivery"
        )
    readings = (
        TimeSelection(
            delivery=delivery is not False,
            recovery=recovery is not False,
            loads=loads,
            fullest=True,
        )
        if delivery is not None or recovery is not None or loads
        else None
    )
    source: Path = args.source
    seeds: tuple[int, ...] = tuple(args.seeds) if not build else ()
    directory = source.is_dir()
    if directory and seeds:
        args.parser.error("--seeds requires a single model file, not a directory")
    if any(seed < 0 for seed in seeds) or len(set(seeds)) != len(seeds):
        args.parser.error("--seeds requires distinct non-negative integers")
    if build and args.save_model is not None and directory:
        args.parser.error("--save-model requires a single recipe file")
    paths = _model_inputs(source, directory=directory)
    grants = (*paths, *args.input) if args.input else None
    jobs: list[ModelJob] = []
    groups = []
    plans = []
    dependencies = set(paths)
    for path in paths:
        offset = len(jobs)
        try:
            file = read_study_file(
                path, output_dir=args.output_dir, inputs=grants, max_rows=args.max_rows
            )
            expanded = list(file.jobs)
            if expanded and expanded[0]._declares_study():
                if delivery is not None or recovery is not None:
                    args.parser.error(
                        f"{path}: set delivery and recovery in study.time_outputs"
                    )
                plans.append(args.output_dir / f"{path.stem}.plan.json")
        except Refused as error:
            if any(
                issue.rule == "input-access"
                or (
                    not directory
                    and issue.rule in {"invalid-study", "unused-study-variable"}
                )
                for issue in error.refusals
            ):
                return _file_error(error, path)
            # Keep malformed documents as refused rows alongside runnable files.
            expanded = [
                ModelJob(
                    path.stem,
                    path,
                    args.output_dir / f"{path.stem}.run.json",
                    recipe=path if build else (),
                    _read_refusal=error.refusals,
                )
            ]
        for job in expanded:
            if loads and (job._declares_study() or job.recipe):
                job = record_loads(job)
            elif readings is not None:
                job = replace(job, time_outputs=readings)
            if seeds and job._study is not None:
                args.parser.error(
                    "--seeds requires a plain model; use study.vars for a study"
                )
            for seed in seeds or (None,):
                row = job.row if seed is None else f"{job.row}__seed{seed}"
                jobs.append(
                    replace(
                        job,
                        row=row,
                        output=args.output_dir / f"{row}.run.json",
                        names=() if build else tuple(args.questions),
                        timeout=args.deadline,
                        coordinates=job.coordinates if seed is None else {"seed": seed},
                        time_seed=seed,
                    )
                )
        groups.append((path, jobs[offset:]))
    if build and args.save_model is not None and len(jobs) != 1:
        args.parser.error("--save-model requires a single row")
    saved = (
        _new_model_file(args.save_model)
        if build and args.save_model is not None
        else None
    )
    outputs = [*(job.output for job in jobs), *plans]
    occupied = next((path for path in outputs if os.path.lexists(path)), None)
    if plans or saved is not None or occupied is not None:
        from .inputs import _Inputs
        from .pipeline import _map_recipe_files, builtin_steps

        def remember(_index, _key, value):
            dependencies.add(Path(value))
            return value

        steps = builtin_steps()
        for job in jobs:
            if not isinstance(job.recipe, Path):
                _map_recipe_files(job.recipe, steps, remember)
        advice = "Omit --output-dir or choose another directory."
        try:
            _check_paths(
                dependencies,
                [*outputs, *([saved.path] if saved else [])],
                locate_source=_Inputs.from_paths(grants).location
                if grants is not None
                else None,
            )
        except ValueError as error:
            if occupied is None:
                raise
            raise ValueError(f"{occupied}: {error}. {advice}") from error
        if occupied is not None:
            raise ValueError(f"{occupied} already exists. {advice}")
    if args.output_parent is None:
        # The explicit directory may be created later. Its nearest existing
        # parent must allow publication even when all target names are free.
        folder = args.output_dir
        parent = next(
            p for p in (folder.absolute(), *folder.absolute().parents) if p.exists()
        )
        if not parent.is_dir() or not os.access(parent, os.W_OK | os.X_OK):
            raise ValueError(
                f"{folder}: cannot write here. Omit --output-dir or choose a writable directory."
            )
    if seeds:
        try:
            preview(jobs[0])
        except InputError as error:
            return _Reply(
                2,
                issues=[
                    _Diagnostic(
                        {
                            **issue,
                            "message": "--seeds requires a selected drawn time question",
                        }
                        if issue["rule"] == "time-seed"
                        else issue,
                        jobs[0],
                        source=source,
                    )
                    for issue in error.issues
                ],
            )

    if not directory or not plans:
        return _run_files(args, _machine, source, jobs, grants, saved)

    # A study plan describes a single grid. Keep directory-wide preflight,
    # then compare each file against its own baseline and selection.
    rows, studies, issues, lines, warnings = [], [], [], [], []
    code = 0
    for path, group in groups:
        reply = _run_files(args, _machine, path, group, grants, None)
        code = max(code, reply.code)
        issues.extend(reply.issues)
        lines.append(reply.text)
        warnings.extend(reply.warnings)
        if reply.data:
            rows.extend(reply.data["rows"])
            if "plan" in reply.data or "same_model_rows" in reply.data:
                studies.append({k: v for k, v in reply.data.items() if k != "rows"})
        if reply.code == 130:
            break
    data = {"rows": rows, "studies": studies}
    return _Reply(code, data, issues, "\n".join(lines), warnings)


def _present_row(run: Run, *, machine: bool, report: StudyReport | None) -> dict:
    """What the command prints of a row. The worker that solved the row makes it."""
    from .study import _model_digest
    from .views import run_view, summary_view

    return {
        "issues": list(_row_issues(run)),
        "summary": summary_view(run, report=report),
        "view": run_view(run) if machine else {},
        "warnings": [warning["message"] for warning in run.warnings],
        "model_digest": _model_digest(run),
    }


def _run_files(
    args: argparse.Namespace,
    _machine: bool,
    source: Path,
    jobs: list[ModelJob],
    grants: tuple[Path, ...] | None,
    saved: _AtomicTarget | None,
) -> _Reply:
    from netlab_model import BuildMismatch, Refused

    from .jobs import run_jobs
    from .machine import shared_limits
    from .run_record import PublicationError
    from .views import summary_text, summary_view

    if args.jobs is None:
        processes = shared_limits(len(jobs), time_ranges=True)
        if len(jobs) > 1:
            row_limits = processes.at_most(min(processes.most, len(jobs)))
            _write(f"rows: {row_limits}", sys.stderr)
    else:
        processes = args.jobs
    published: dict[str, str | None] = {}
    plan_path = args.output_dir / f"{source.stem}.plan.json"
    progress = _progress(jobs)
    study = jobs[0]._study if jobs[0]._declares_study() else None
    present = partial(
        _present_row,
        machine=_machine,
        report=None if study is None else study["settings"],
    )

    def on_event(event: JobEvent) -> None:
        progress(event)
        if event.kind == "published":
            published[event.row] = event.status

    def committed() -> dict | None:
        if not published:
            return None
        return {
            "rows": [
                {
                    "row": job.row,
                    "status": published[job.row],
                    "output": str(job.output),
                }
                for job in jobs
                if job.row in published
            ]
        }

    try:
        batch = run_jobs(
            jobs,
            processes=processes,
            build_timeout=args.deadline,
            inputs=grants,
            on_event=on_event,
            project_run=present,
            output_parent=args.output_parent,
            plan_path=None if study is None else plan_path,
        )
    except Refused as error:
        return replace(_file_error(error, source), data=committed())
    except KeyboardInterrupt:
        return _problem(130, "interrupted", "Interrupted", data=committed())
    except BuildMismatch as error:
        return _problem(1, "execution", str(error), data=committed())
    except (OSError, PublicationError) as error:
        return _problem(1, "publication", str(error), data=committed())

    from .study import _same_model_rows, compare
    from .views import comparison_view, plan_view

    issues = []
    warnings = []
    rendered = []
    lines = []
    failed = False
    plan = batch.study
    data: dict[str, Any] = {"rows": rendered}
    if plan is not None:
        data["plan"] = {
            **plan_view(plan),
            "path": str(plan_path),
            "sha256": batch.plan_sha256,
        }
    comparison = None
    comparison_issues = []
    digests = {}
    if (
        plan is not None
        and {"metrics", "axis"} <= plan.report.keys()
        # A study refused before any solve may never select its questions.
        and "completed" in published.values()
        and plan.receipts.keys() == published.keys() == {job.row for job in jobs}
    ):
        started = perf_counter()
        _write("compare started", sys.stderr)
        try:
            comparison = compare(plan, batch, processes=args.jobs or 1)
        except (OSError, ValueError) as error:
            # The plan and records are already published. Read them as for
            # a study without a baseline, keeping each row's own diagnostics.
            comparison_issues.append(
                _Diagnostic(
                    {"rule": "comparison", "message": str(error)}, source=source
                )
            )
        else:
            _write(f"compare completed · {perf_counter() - started:.3f} s", sys.stderr)
    files = batch._files()
    for job in jobs:
        row = files[job.row]
        assert row.projection is not None
        if not row.unchanged():
            try:
                row.open()
            except (OSError, ValueError):
                if not comparison_issues:
                    raise
                # A missing or replaced publication may itself have stopped
                # the comparison. Keep the other published answers.
                failed |= published[job.row] != "completed"
                comparison_issues.append(
                    _Diagnostic(
                        {
                            "rule": "validation",
                            "message": "Published answer unavailable",
                        },
                        job,
                        source=job.output,
                    )
                )
                continue
        summary, view = row.projection["summary"], row.projection["view"]
        if comparison is None:
            if job._study is not None:
                digest = row.projection["model_digest"]
                digests.setdefault(job._study["path"], {})[job.row] = digest
            if (
                _machine
                and plan is not None
                and "metrics" in plan.report
                and "axis" not in plan.report
                and row.status == "completed"
            ):
                from .study import measure
                from .views import _measurement_view

                values = (
                    measure(row.open(), report=plan.report)
                    if row.readings is None
                    else row.readings.values
                )
                view["readings"] = {
                    metric: _measurement_view(metric, value)
                    for metric, value in values.items()
                }
            if saved is not None:
                try:
                    _save_model(saved, row.open())
                except ValueError as error:
                    issues.append(
                        _Diagnostic({"rule": "save-model", "message": str(error)})
                    )
        failed |= summary["status"] != "completed"
        issues.extend(
            _Diagnostic(issue, job, question, _source(job), window)
            for issue, question, window in row.projection["issues"]
        )
        warnings.extend(row.projection["warnings"])
        if _machine:
            rendered.append({**view, "summary": summary, "output": str(job.output)})
        lines.append(f"{summary_text(summary)}\n  {job.output}")
    if digests:
        from ._view_summary import _same_model_lines

        for group in digests.values():
            if matches := _same_model_rows(group):
                data.setdefault("same_model_rows", []).extend(
                    matches["same_model_rows"]
                )
        lines.extend(_same_model_lines(data))
    if plan is not None:
        lines.append(f"Plan {data['plan']['path']} {data['plan']['sha256']}")
        if comparison is not None:
            result = summary_view(comparison, rows=plan.rows, report=plan.report)
            data["summary"] = result
            if _machine:
                data["comparison"] = comparison_view(comparison, plan=plan)
            lines.append(summary_text(result))
    text = "\n".join(lines)
    code = int(failed or bool(issues))
    if comparison_issues:
        issues.extend(comparison_issues)
        code = code or 2
    return _Reply(code, data, issues, text, warnings)


def _cmd_check(args: argparse.Namespace, _machine: bool) -> _Reply:
    from netlab_model import Refused, write_model

    from ._view_summary import _same_model_lines
    from .pipeline import InputError, preview
    from .results import _warning_message
    from .run_record import _digest
    from .study import _same_model_rows, _unused_in_all
    from .study_file import _FilePairs, coordinates_label, read_study_file
    from .topology import topology
    from .views import questions_view, topology_view

    source: Path = args.source
    grants = (source, *args.input)
    rows = []
    traces = {}
    unused = []
    digests = {}
    lines = []
    messages = []
    try:
        file = read_study_file(
            source, output_dir=Path(), inputs=grants, max_rows=args.max_rows
        )
        pairs = (
            _FilePairs(file.settings)
            if "shared_through" in file.settings and "metrics" in file.settings
            else None
        )
        for job in file.jobs:
            warnings: list[dict] = []
            model = preview(
                job,
                build_timeout=args.deadline,
                inputs=grants,
                _traces=traces,
                _unused=unused,
                _warnings=warnings,
            )
            warnings = [{**row, "message": _warning_message(row)} for row in warnings]
            messages.extend(row["message"] for row in warnings)
            if trace := traces.pop(job.row, None):
                if pairs is not None:
                    pairs.check(job, trace)
                digests[job.row] = trace[1][-1][1]
            elif job.coordinates:
                digests[job.row] = _digest(write_model(model, compact=True).encode())
            file.report_for(model)
            questions = questions_view(model)
            rows.append(
                {
                    "questions": questions,
                    "topology": topology_view(topology(model)),
                    "warnings": warnings,
                    **(
                        {"coordinates": dict(job.coordinates)}
                        if job.coordinates
                        else {}
                    ),
                }
            )
            lines.append(
                f"Checked {source} {coordinates_label(job.coordinates)}".rstrip()
            )
            lines.extend(f"{q['name']}: {q['type']}" for q in questions)
    except Refused as error:
        return _file_error(error, source)
    except InputError as error:
        code = 1 if any(issue["rule"] == "timeout" for issue in error.issues) else 2
        return _Reply(
            code, issues=[_Diagnostic(issue, source=source) for issue in error.issues]
        )
    except RuntimeError as error:
        return _problem(1, "execution", str(error))
    data = rows[0] if len(rows) == 1 else {"rows": rows, **_same_model_rows(digests)}
    if ignored := _unused_in_all(unused):
        data["unused_names"] = ignored
        messages.extend(entry["message"] for entry in ignored)
    lines.extend(_same_model_lines(data))
    return _Reply(data=data, text="\n".join(lines), warnings=messages)


def _cmd_inspect(args: argparse.Namespace, _machine: bool) -> _Reply:
    from ._view_summary import case_lines, time_run_lines
    from .run_record import read_run
    from .topology import topology
    from .views import (
        case_view,
        outcome_view,
        run_view,
        summary_text,
        summary_view,
        timeline_view,
        topology_view,
    )

    if args.question is None and (args.case is not None or args.timeline is not None):
        args.parser.error("--case and --timeline require --question")
    run = read_run(args.source)
    summary = summary_view(run)
    warnings = list(run.warnings)
    messages = [warning["message"] for warning in warnings]
    if args.question is None:
        return _Reply(
            data={**run_view(run, detail=True), "summary": summary},
            text=summary_text(summary),
            warnings=messages,
        )
    try:
        outcome = run[args.question]
    except KeyError:
        raise ValueError(
            f"{args.source}: no recorded question {args.question!r}"
        ) from None
    timed = outcome.type == "loss_over_time"
    if args.case is not None and timed:
        raise ValueError(
            f"{outcome.name!r} is a loss_over_time question and has runs, not cases. "
            "Use --timeline in place of --case"
        )
    if args.timeline is not None and not timed:
        raise ValueError(
            f"--timeline shows a run of a loss_over_time question, and {outcome.name!r} "
            f"is a {outcome.type} question. Use --case"
        )
    summary["questions"] = [
        item for item in summary["questions"] if item["name"] == outcome.name
    ]
    text = summary_text(summary)
    data = {
        "row": run.row,
        "content_sha256": run.content_sha256,
        "summary": summary,
        "warnings": warnings,
        "question": outcome_view(
            outcome, detail=args.case is None and args.timeline is None
        ),
    }
    if args.case is not None:
        # The machine output keeps the unbounded topology form.
        data["case"] = case_view(outcome, args.case)
        case = outcome.cases[args.case]
        data["case"]["topology"] = topology_view(topology(case.model, case=case))
        text = "\n".join(case_lines(outcome, args.case))
    if args.timeline is not None:
        data["timeline"] = timeline_view(outcome, *args.timeline)
        text = "\n".join(time_run_lines(outcome, *args.timeline))
    return _Reply(data=data, text=text, warnings=messages)


def _readers(args: argparse.Namespace, paths: Iterable[Path]) -> int:
    """How many of these records to read at once."""
    from .machine import reading_limits

    if args.jobs is not None:
        return args.jobs
    sizes = []
    for path in paths:
        try:
            sizes.append(path.stat().st_size)
        except OSError:
            sizes.append(0)  # Its reader reports the error in its turn.
    return reading_limits(sizes).first


def _cmd_diff(args: argparse.Namespace, machine: bool) -> _Reply:
    from ._diff import diff
    from ._diff_text import diff_text

    paths = [
        path
        for side in (args.before, args.after)
        for path in (list(side.glob("*.run.json")) or [side])
    ]
    report = diff(args.before, args.after, processes=_readers(args, paths))
    return _Reply(data=report, text="" if machine else diff_text(report))


def _cmd_compare(args: argparse.Namespace, _machine: bool) -> _Reply:
    from .plan import read_plan
    from .study import compare
    from .views import comparison_report, summary_text

    plan = read_plan(
        args.plan, inputs=tuple(args.input), expected_sha256=args.plan_sha256
    )
    result = compare(plan, args.runs, processes=_readers(args, args.runs))
    data = comparison_report(result, plan=plan)
    return _Reply(data=data, text=summary_text(data["summary"]))


def _cmd_screens(args: argparse.Namespace, _machine: bool) -> _Reply:
    from ._screen_table import table_runs
    from .plan import read_plan
    from .run_record import read_run
    from .views import (
        ScreenConflict,
        ScreenStudy,
        case_screen_view,
        check_screen_request,
        screen_cache,
        screen_report,
        study_view,
        table_view,
        variants_view,
    )

    try:
        request = check_screen_request(
            args.screen, json.loads(args.request.read_bytes())
        )
    except ValueError as error:
        raise ValueError(f"{args.request}: {error}") from error
    if args.screen != "variants" and (args.other_plan or args.other_runs):
        raise ValueError("--other-plan and --other-runs are for the variants screen")
    if args.other_plan and not args.other_runs:
        raise ValueError("--other-plan requires --other-runs")
    if request.pop("other", None) is not None:
        raise ValueError("Choose other run records with --other-runs")

    def read_study(paths: Sequence[Path], plan_path: Path | None):
        report, readings, expected, receipts = {}, {}, None, None
        if plan_path is not None:
            plan = read_plan(plan_path)
            report = screen_report(
                plan.report,
                title=plan_path.resolve().parent.name,
                coordinates={job.row: job.coordinates for job in plan.rows},
            )
            readings = screen_report(plan.report)
            expected = tuple(job.row for job in plan.rows)
            receipts = plan.receipts
        records: dict[str, tuple[Path, dict]] = {}

        def summaries() -> Iterator[dict]:
            found = screen_cache.record_summaries(
                paths, readings, processes=_readers(args, paths)
            )
            for path, summary in zip(paths, found, strict=True):
                revision = summary["revision"]
                if receipts is not None and receipts.get(summary["row"]) != revision:
                    raise ScreenConflict(
                        f"{path}: the record does not match the plan receipt"
                    )
                records[revision] = path, summary
                yield summary

        study = ScreenStudy.from_summaries(
            summaries(), expected=expected, report=report, plan_receipts=receipts
        )
        return study, records

    study, records = read_study(args.runs, args.plan)
    other = read_study(args.other_runs, args.other_plan)[0] if args.other_runs else None
    screen_cache.prune_summaries()
    retained = None

    def load(revision: str) -> Run:
        nonlocal retained
        if retained is None or retained.content_sha256 != revision:
            with screen_cache.record_allocations():
                retained = read_run(records[revision][0])
            if retained.content_sha256 != revision:
                raise ScreenConflict("The selected record changed")
        return retained

    def parts(part: str, revisions: set[str]) -> dict[str, dict]:
        rows = {key: row for key, row in records.items() if key in revisions}
        paths = [path for path, _ in rows.values()]
        return screen_cache.record_parts(part, rows, processes=_readers(args, paths))

    missing: list[dict] = []
    if args.screen == "study":
        populations = partial(parts, "composition")
        answer = study_view(study, load=load, populations=populations, **request)
    elif args.screen == "variants":
        answer = variants_view(study, other=other, **request)
    elif args.screen == "case":
        answer = case_screen_view(study, load=load, **request)
    else:
        loads = partial(parts, "loads")
        answer = table_view(
            study, load=load, loads=loads, csv_missing=missing, **request
        )
    if isinstance(answer, str):
        # The table has no place for it, so whoever saves the file learns it here.
        runs = table_runs(study, request["selection"])
        partial_table = runs["used"] < runs["planned"]
        return _Reply(
            data={"csv": answer, "runs": runs},
            text=answer.rstrip("\n"),
            warnings=[
                *(
                    [f"The table has {runs['used']} of {runs['planned']} runs"]
                    if partial_table and (args.plan is not None or not missing)
                    else []
                ),
                *(f"{item['row']}: {item['message']}" for item in missing),
            ],
        )
    return _Reply(data=answer, text=json.dumps(answer, indent=2, allow_nan=False))


def _cmd_ui(args: argparse.Namespace, machine: bool) -> _Reply:
    if machine:
        args.parser.error("--json is only supported with --help for this command")

    from netlab_ui._launch import launch

    return _Reply(
        code=launch(
            args.project,
            no_browser=args.no_browser,
            solve_seconds=args.solve_seconds,
            build_seconds=args.build_seconds,
            rows_at_once=args.rows_at_once,
            row_memory_mib=args.row_memory_mib,
        )
    )


def _parser() -> _Parser:
    parser = _Parser(
        prog="netlab",
        description="Answer questions about network models and work with the results",
        allow_abbrev=False,
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable debug logging (overrides NETLAB_LOG_LEVEL)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Write the reply to stdout as one JSON object",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def command(
        name: str,
        handler: Callable[[argparse.Namespace, bool], _Reply],
        help_text: str,
    ) -> _Parser:
        child = cast(_Parser, sub.add_parser(name, help=help_text, allow_abbrev=False))
        child.command = name
        child.set_defaults(func=handler, parser=child)
        return child

    def limits(child: _Parser, deadline: str) -> None:
        child.add_argument(
            "--deadline",
            type=float,
            metavar="SECONDS",
            help=deadline,
        )
        child.add_argument(
            "--max-rows",
            type=int,
            metavar="N",
            help="Row limit for each model build (default: NetLab-Model's)",
        )

    def inputs(child: _Parser) -> None:
        child.add_argument(
            "--input",
            type=Path,
            action="append",
            default=[],
            metavar="PATH",
            help="Allow reading this file (repeat for each file that the source uses)",
        )

    run = command(
        "run", _cmd_model, "Answer the questions of models and record the runs"
    )
    build = command(
        "build",
        _cmd_model,
        "Build and answer models, recipes and studies, with optional model export",
    )
    for child, source in ((run, "FILE_OR_DIR"), (build, "FILE_OR_DIR")):
        child.add_argument(
            "source",
            type=Path,
            metavar=source,
            help="Model, study or recipe file, or a folder of them",
        )
        child.add_argument(
            "--output-dir",
            type=Path,
            help="Directory for the records (default: a new results/NAME-N)",
        )
        child.add_argument(
            "--jobs",
            type=int,
            metavar="N",
            help="Rows to run at the same time (default: based on free memory and "
            "processors)",
        )
        limits(
            child,
            "Time limit for each build and, separately, for the answers of a row",
        )
    run.add_argument(
        "--question",
        action="append",
        default=[],
        dest="questions",
        metavar="SELECTOR",
        help="Answer only this question and those it needs (repeat for several)",
    )
    run.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=(),
        metavar="SEED",
        help="Run one model file without a study once per distinct non-negative seed "
        "for drawn time questions",
    )
    run.add_argument(
        "--loads",
        action="store_true",
        help="Record delivery and link loads over time and print where traffic was lost "
        "(incompatible with --no-delivery)",
    )
    run.add_argument(
        "--delivery",
        action=argparse.BooleanOptionalAction,
        help="Keep delivered and excused traffic over time for plain models (default: on)",
    )
    run.add_argument(
        "--recovery",
        action=argparse.BooleanOptionalAction,
        help="Keep recovery steps for plain models (default: on)",
    )
    inputs(run)
    inputs(build)
    build.add_argument(
        "--save-model",
        type=Path,
        metavar="FILE",
        help="Also write the built model to this new .json, .yaml or .yml file",
    )

    check = command(
        "check", _cmd_check, "Validate a model, recipe or study without solving it"
    )
    check.add_argument(
        "source", type=Path, metavar="FILE", help="Model, study or recipe file"
    )
    limits(check, "Time limit for building the model of each row")
    inputs(check)

    inspect = command("inspect", _cmd_inspect, "Show the answers of a run record")
    inspect.add_argument("source", type=Path, metavar="RUN", help="Run record")
    inspect.add_argument(
        "--question", metavar="SELECTOR", help="Show only this question"
    )
    selection = inspect.add_mutually_exclusive_group()
    selection.add_argument(
        "--case",
        type=int,
        metavar="OFFSET",
        help="Show the case at this position, from 0. Requires --question.",
    )
    selection.add_argument(
        "--timeline",
        type=int,
        nargs=2,
        metavar=("STUDY_INDEX", "RUN_INDEX"),
        help="Show the time run at these positions, from 0. Requires --question.",
    )

    difference = command(
        "diff",
        _cmd_diff,
        "Show which answers differ between two result folders or run records",
    )
    difference.add_argument(
        "before",
        type=Path,
        metavar="BEFORE",
        help="Earlier result folder or run record",
    )
    difference.add_argument(
        "after", type=Path, metavar="AFTER", help="Later result folder or run record"
    )
    difference.add_argument(
        "--jobs",
        type=int,
        metavar="N",
        help="Records to read at once (default: based on free memory and processors)",
    )

    comparison = command(
        "compare",
        _cmd_compare,
        "Check the runs of a study against its plan and compare them",
    )
    comparison.add_argument("plan", type=Path, metavar="PLAN", help="Plan of the study")
    comparison.add_argument(
        "runs",
        type=Path,
        nargs="+",
        metavar="RUN",
        help="Run records of the planned rows",
    )
    comparison.add_argument(
        "--plan-sha256",
        required=True,
        metavar="HEX",
        help="SHA-256 that the plan must have, kept apart from the plan",
    )
    comparison.add_argument(
        "--jobs",
        type=int,
        metavar="N",
        help="Records to read at once (default: based on free memory and processors)",
    )
    inputs(comparison)

    screens = command(
        "screens",
        _cmd_screens,
        "Print the data behind the Study overview, charts, tables or case view",
    )
    screens.add_argument(
        "screen", choices=("study", "variants", "table", "case"), help="Screen to print"
    )
    screens.add_argument(
        "runs",
        type=Path,
        nargs="+",
        metavar="RUN",
        help="Run records to read",
    )
    screens.add_argument(
        "--request",
        type=Path,
        required=True,
        metavar="JSON",
        help="File with the request: what the screen has to show",
    )
    screens.add_argument(
        "--plan", type=Path, metavar="PLAN", help="Plan of the study, if it has one"
    )
    screens.add_argument(
        "--other-runs",
        type=Path,
        nargs="+",
        metavar="RUN",
        help="Reference records for the variants screen",
    )
    screens.add_argument(
        "--other-plan",
        type=Path,
        metavar="PLAN",
        help="Plan of the reference records, if available",
    )
    screens.add_argument(
        "--jobs",
        type=int,
        metavar="N",
        help="Records to read at once (default: based on free memory and processors)",
    )

    ui = command("ui", _cmd_ui, "Open models and saved results in the local workspace")
    ui.add_argument(
        "project", type=Path, nargs="?", help="Project folder or a single file"
    )
    ui.add_argument(
        "--no-browser", action="store_true", help="Print the URL without opening it"
    )
    ui.add_argument(
        "--solve-seconds",
        type=int,
        default=60,
        metavar="SECONDS",
        help="Solve time per row (1–3600 s, default: 60)",
    )
    ui.add_argument(
        "--row-memory-mib",
        type=int,
        metavar="MIB",
        help="Memory per run row in MiB (default: based on available memory)",
    )
    ui.add_argument(
        "--build-seconds",
        type=int,
        metavar="SECONDS",
        help="Recipe build time (1–600 s, default: 60 for a row in a draft or a run, "
        "600 for a map from Census data)",
    )
    ui.add_argument(
        "--rows-at-once",
        type=int,
        metavar="COUNT",
        help="Rows to run at once (1–6, default: based on free memory and processors)",
    )
    return parser


def _write(text: str, stream: TextIO) -> None:
    """Print a line. A reader such as ``head`` may close the stream early."""
    try:
        print(text, file=stream, flush=True)
    except BrokenPipeError:
        # Later writes and the flush at exit need somewhere to go.
        os.dup2(os.open(os.devnull, os.O_WRONLY), stream.fileno())


def main(argv: list[str] | None = None) -> None:
    from .run_record import RecordError

    parser = _parser()
    options = list(sys.argv[1:] if argv is None else argv)
    end = options.index("--") if "--" in options else len(options)
    machine = "--json" in options[:end]
    arguments = [option for option in options[:end] if option != "--json"]
    arguments.extend(options[end:])
    command = None
    try:
        args, unknown = parser.parse_known_args(arguments)
        command = args.command
        if unknown:
            args.parser.error(f"unrecognized arguments: {' '.join(unknown)}")
        if (jobs := getattr(args, "jobs", None)) is not None and jobs < 1:
            args.parser.error("--jobs requires a positive integer")
        deadline = getattr(args, "deadline", None)
        if deadline is not None and (not math.isfinite(deadline) or deadline <= 0):
            args.parser.error("--deadline requires a finite positive number")
        max_rows = getattr(args, "max_rows", None)
        if max_rows is not None and max_rows < 1:
            args.parser.error("--max-rows requires a positive integer")
        try:
            if args.verbose:
                set_global_log_level(logging.DEBUG)
            else:
                configure_from_env()
        except ValueError as error:
            parser.error(str(error))
        reply = args.func(args, machine)
    except _Help as help_request:
        command = help_request.parser.command
        help_text = help_request.parser.format_help()
        if not machine:
            _write(help_text.rstrip("\n"), sys.stdout)
            return
        reply = _Reply(data={"help": help_text})
    except _Usage as error:
        command = error.parser.command or command
        if not machine:
            error.parser.print_usage(sys.stderr)
            print(f"{error.parser.prog}: error: {error}", file=sys.stderr)
            raise SystemExit(2) from None
        reply = _problem(2, "usage", str(error))
    except RecordError as error:
        reply = _Reply(2, issues=[_Diagnostic(error.issue)])
    except (OSError, ValueError) as error:
        reply = _problem(2, "validation", str(error))
    except KeyboardInterrupt:
        reply = _problem(130, "interrupted", "Interrupted")

    for diagnostic in reply.issues:
        _write(diagnostic.text(), sys.stderr)
    if machine:
        envelope = {
            "schema": "netlab-cli/1",
            "command": command,
            "ok": reply.code == 0,
            "data": reply.data,
            "issues": [diagnostic.view() for diagnostic in reply.issues],
        }
        _write(json.dumps(envelope, allow_nan=False), sys.stdout)
    else:
        for message in reply.warnings:
            _write(f"Warning: {message}", sys.stderr)
        if reply.text:
            _write(reply.text, sys.stdout)
    if reply.code:
        raise SystemExit(reply.code)


if __name__ == "__main__":
    main()
