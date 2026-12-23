"""Command-line adapters for the NetLab library services."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any, NoReturn, TextIO, cast

from .log_config import configure_from_env, set_global_log_level

if TYPE_CHECKING:
    from .artifacts import _AtomicTarget
    from .jobs import JobEvent, ModelJob
    from .results import Issue, Run

_RECIPE_SUFFIXES = (".recipe.yaml", ".recipe.yml")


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


def _model_inputs(source: Path, *, build: bool, directory: bool) -> list[Path]:
    if not directory:
        if build and not source.name.endswith(_RECIPE_SUFFIXES):
            raise ValueError(f"{source}: expected a .recipe.yaml or .recipe.yml file")
        return [source]
    paths = sorted(
        path
        for path in source.iterdir()
        if (
            path.name.endswith(_RECIPE_SUFFIXES)
            if build
            else (
                path.suffix in {".yaml", ".yml", ".json"}
                and not path.name.endswith((*_RECIPE_SUFFIXES, ".run.json"))
            )
        )
        and path.is_file()
    )
    if not paths:
        raise ValueError(f"No {'recipe' if build else 'model'} files in {source}")
    return paths


def _source(job: ModelJob) -> Path | None:
    path = job.recipe if isinstance(job.recipe, Path) else job.model
    return path if isinstance(path, Path) else None


def _row_diagnostics(
    job: ModelJob, result: Run, *, include_windows: bool = False
) -> Iterator[_Diagnostic]:
    source = _source(job)
    for issue in result.issues:
        yield _Diagnostic(issue, job, source=source)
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
                yield _Diagnostic(issue, job, name, source)
        elif outcome.type == "loss_over_time":
            detail = None
            for study_index, study in enumerate(outcome.time_studies):
                for run_index, run in enumerate(study.runs):
                    if run.complete:
                        continue
                    window = None
                    if include_windows:
                        from .views import json_value, outcome_view

                        if detail is None:
                            detail = outcome_view(outcome, detail=True)["time_studies"]
                        header = detail[study_index]
                        window = {
                            **header["runs"][run_index],
                            "seed": header["seed"],
                            "lost": json_value(run.lost),
                        }
                    yield _Diagnostic(
                        {"rule": "incomplete-window", "message": run.status},
                        job,
                        name,
                        source,
                        window,
                    )


def _progress(jobs: Sequence[ModelJob]) -> Callable[[JobEvent], None]:
    """Write each step of a batch to stderr with its row, stage and time."""
    from ._view_summary import row_label

    places = {
        job.row: f"[{index}/{len(jobs)}] {row_label(job.row, job.coordinates)}"
        for index, job in enumerate(jobs, 1)
    }
    since: dict[str, float] = {}

    def show(event: JobEvent) -> None:
        now = perf_counter()
        if event.kind == "started":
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

    if path.suffix not in (".json", ".yaml", ".yml"):
        raise ValueError(f"{path}: --save-model writes .json, .yaml or .yml")
    try:
        # The target follows no links, so name the folder that the path leads to.
        folder = path.parent.resolve()
        return _AtomicTarget.capture(folder / path.name, overwrite=False)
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


def _cmd_model(args: argparse.Namespace, _machine: bool) -> _Reply:
    from .jobs import ModelJob, run_jobs
    from .pipeline import InputError, preview
    from .results import TimeSelection
    from .run_record import PublicationError
    from .views import run_view, summary_text, summary_view

    build = args.command == "build"
    loads = not build and args.loads
    source: Path = args.source
    seeds: tuple[int, ...] = tuple(args.seeds) if not build else ()
    directory = source.is_dir()
    if directory and seeds:
        args.parser.error("--seeds requires a single model file, not a directory")
    if any(seed < 0 for seed in seeds) or len(set(seeds)) != len(seeds):
        args.parser.error("--seeds requires distinct non-negative integers")
    if build and args.save_model is not None and directory:
        args.parser.error("--save-model requires a single recipe file")
    paths = _model_inputs(source, build=build, directory=directory)
    jobs = []
    for path in paths:
        stem = path.stem.removesuffix(".recipe") if build else path.stem
        for seed in seeds or (None,):
            row = stem if seed is None else f"{stem}__seed{seed}"
            jobs.append(
                ModelJob(
                    row=row,
                    model={} if build else path,
                    output=args.output_dir / f"{row}.run.json",
                    names=() if build else tuple(args.questions),
                    timeout=args.deadline,
                    recipe=path if build else (),
                    coordinates={} if seed is None else {"seed": seed},
                    time_seed=seed,
                    max_rows=args.max_rows,
                    time_outputs=TimeSelection(loads=True) if loads else None,
                )
            )
    saved = (
        _new_model_file(args.save_model)
        if build and args.save_model is not None
        else None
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

    published: dict[str, str | None] = {}
    progress = _progress(jobs)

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
            processes=args.jobs,
            build_timeout=args.deadline if build else None,
            inputs=(*paths, *args.input) if build and args.input else None,
            on_event=on_event,
        )
    except KeyboardInterrupt:
        return _problem(130, "interrupted", "Interrupted", data=committed())
    except (OSError, PublicationError) as error:
        return _problem(1, "publication", str(error), data=committed())

    issues = [
        issue
        for job in jobs
        for issue in _row_diagnostics(job, batch[job.row], include_windows=True)
    ]
    failed = bool(issues) or any(row.status != "completed" for row in batch.values())
    if saved is not None:
        try:
            _save_model(saved, batch[jobs[0].row])
        except ValueError as error:
            issues.append(_Diagnostic({"rule": "save-model", "message": str(error)}))
            failed = True
    summaries = {job.row: summary_view(batch[job.row]) for job in jobs}
    return _Reply(
        int(failed),
        {
            "rows": [
                {
                    **run_view(batch[job.row]),
                    "summary": summaries[job.row],
                    "output": str(job.output),
                }
                for job in jobs
            ]
        },
        issues,
        "\n".join(
            f"{summary_text(summaries[job.row])}\n  {job.output}" for job in jobs
        ),
        warnings=[
            warning["message"] for job in jobs for warning in batch[job.row].warnings
        ],
    )


def _cmd_check(args: argparse.Namespace, _machine: bool) -> _Reply:
    from .jobs import ModelJob
    from .pipeline import InputError, preview
    from .topology import topology
    from .views import questions_view, topology_view

    source: Path = args.source
    job = ModelJob(
        row=source.stem,
        model={} if args.recipe else source,
        output=Path(),
        recipe=source if args.recipe else (),
        timeout=args.deadline,
        max_rows=args.max_rows,
    )
    try:
        model = preview(job, build_timeout=args.deadline, inputs=(source, *args.input))
    except InputError as error:
        code = 1 if any(issue["rule"] == "timeout" for issue in error.issues) else 2
        return _Reply(
            code, issues=[_Diagnostic(issue, source=source) for issue in error.issues]
        )
    except RuntimeError as error:
        return _problem(1, "execution", str(error))
    questions = questions_view(model)
    return _Reply(
        data={"questions": questions, "topology": topology_view(topology(model))},
        text="\n".join(
            [
                f"Checked {source}",
                *(f"{question['name']}: {question['type']}" for question in questions),
            ]
        ),
    )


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


def _cmd_compare(args: argparse.Namespace, _machine: bool) -> _Reply:
    from .plan import read_plan
    from .run_record import read_run
    from .study import compare
    from .views import comparison_view, summary_text, summary_view

    plan = read_plan(
        args.plan, inputs=tuple(args.input), expected_sha256=args.plan_sha256
    )
    runs = {}
    for path in args.runs:
        run = read_run(path)
        if run.row is None:
            raise ValueError(f"{path}: the Run has no row name")
        if run.row in runs:
            raise ValueError(f"{path}: duplicate row name: {run.row!r}")
        runs[run.row] = run
    result = compare(plan, runs)
    summary = summary_view(result, rows=plan.rows, report=plan.report)
    return _Reply(
        data={**comparison_view(result, plan=plan), "summary": summary},
        text=summary_text(summary),
    )


def _cmd_ui(args: argparse.Namespace, machine: bool) -> _Reply:
    if machine:
        args.parser.error("--json is only supported with --help for this command")

    from netlab_ui._launch import launch

    return _Reply(code=launch(args.project, no_browser=args.no_browser))


def _parser() -> _Parser:
    parser = _Parser(prog="netlab", description="NetLab CLI", allow_abbrev=False)
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable debug logging (overrides NETLAB_LOG_LEVEL)",
    )
    parser.add_argument(
        "--json", action="store_true", help="Write one JSON response to stdout"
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

    def limits(child: _Parser) -> None:
        child.add_argument(
            "--deadline",
            type=float,
            metavar="SECONDS",
            help="Time limit for each build or answer stage",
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
            help="Permit reading this input path (repeat for each dependency)",
        )

    run = command("run", _cmd_model, "Run questions from authored model documents")
    build = command("build", _cmd_model, "Build and answer models from TopoGen recipes")
    for child, source in ((run, "MODEL_OR_DIR"), (build, "RECIPE_OR_DIR")):
        child.add_argument("source", type=Path, metavar=source)
        child.add_argument("--output-dir", type=Path, required=True)
        child.add_argument(
            "--jobs", type=int, default=1, help="Maximum concurrent tasks (default: 1)"
        )
        limits(child)
    run.add_argument(
        "--question",
        action="append",
        default=[],
        dest="questions",
        metavar="SELECTOR",
        help="Answer this question (repeat for several; default: every leaf question)",
    )
    run.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=(),
        metavar="SEED",
        help="Run one row per seed, reseeding selected drawn time questions",
    )
    run.add_argument(
        "--loads",
        action="store_true",
        help="Record link loads over time and print where traffic was lost",
    )
    inputs(build)
    build.add_argument(
        "--save-model",
        type=Path,
        metavar="FILE",
        help="Also write the built model to this new .json, .yaml or .yml file",
    )

    check = command("check", _cmd_check, "Validate a model or recipe without solving")
    check.add_argument("source", type=Path, metavar="FILE")
    check.add_argument("--recipe", action="store_true")
    limits(check)
    inputs(check)

    inspect = command("inspect", _cmd_inspect, "Open a checked run record")
    inspect.add_argument("source", type=Path, metavar="RUN")
    inspect.add_argument(
        "--question", metavar="SELECTOR", help="Show one recorded question"
    )
    selection = inspect.add_mutually_exclusive_group()
    selection.add_argument(
        "--case", type=int, metavar="OFFSET", help="Select a static case by position"
    )
    selection.add_argument(
        "--timeline",
        type=int,
        nargs=2,
        metavar=("STUDY_INDEX", "RUN_INDEX"),
        help="Select a time run by study and run positions",
    )

    comparison = command(
        "compare", _cmd_compare, "Compare runs against an independently pinned plan"
    )
    comparison.add_argument("plan", type=Path, metavar="PLAN")
    comparison.add_argument("runs", type=Path, nargs="+", metavar="RUN")
    comparison.add_argument("--plan-sha256", required=True, metavar="HEX")
    inputs(comparison)

    ui = command("ui", _cmd_ui, "Open a local NetLab workspace")
    ui.add_argument(
        "project", type=Path, nargs="?", help="Project directory or a single file"
    )
    ui.add_argument(
        "--no-browser", action="store_true", help="Print the URL without opening it"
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
        if getattr(args, "jobs", 1) < 1:
            args.parser.error("--jobs requires a positive integer")
        deadline = getattr(args, "deadline", None)
        if deadline is not None and (not math.isfinite(deadline) or deadline <= 0):
            args.parser.error("--deadline requires a finite positive number")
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
