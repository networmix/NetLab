"""Command-line adapters for the NetLab library services."""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn, cast

from .log_config import configure_from_env, set_global_log_level

if TYPE_CHECKING:
    from .jobs import JobEvent, ModelJob
    from .metrics.model import StaticStudy
    from .results import Case, Delay, Issue, Outcome, Run, TimeRun

_RECIPE_SUFFIXES = (".recipe.yaml", ".recipe.yml")
_ROWS = 5
"""The most demands, and the most tunnel events, that follow an answer line."""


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

    def text(self, *, identify_rows: bool = False) -> str:
        places = [
            f"{place['source']}:{place['line']}:{place['column']}"
            if place["line"]
            else place["source"]
            for place in self.issue.get("places", ())
        ]
        if (
            not places
            and self.source is not None
            and (self.job is None or self.job.time_seed is not None)
        ):
            places.append(str(self.source))
        prefix = ""
        if self.job is not None and (identify_rows or self.job.time_seed is not None):
            prefix = f"{self.job.row}: "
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


def _problem(code: int, rule: str, message: str, *, data: dict | None = None) -> _Reply:
    return _Reply(code, data, [_Diagnostic({"rule": rule, "message": message})])


def _element_text(element: Mapping[str, Any]) -> str:
    """Format a public element such as a link and its endpoints."""
    (kind, name), *details = element.items()
    text = f"{kind} {name}"
    for key, value in details:
        text += (
            f" between {value[0]} and {value[1]}"
            if key == "ends"
            else f" {key} {value}"
        )
    return text


def _study_label(
    name: str | None, state: Sequence[tuple[str, str, str | Mapping[str, Any]]]
) -> str:
    tasks = ", ".join(
        f"{task} of " + (target if isinstance(target, str) else _element_text(target))
        for task, _, target in state
    )
    label = (f" under {name}" if name else "") + (f" during {tasks}" if tasks else "")
    return label or " with no maintenance"


def _placement_text(study: StaticStudy) -> str:
    judged, broken = study.judged_cases, study.violated_cases
    verdict = "violated" if broken else "held"
    if study.iterations is not None:
        draws = study.iterations
        lost = sum(case.weight for case in broken)
        if (broken and broken[0].index == 0) or not draws:
            if not draws:
                count = "0 draws"
            elif lost:
                count = f"{lost} of {draws} draws violated"
            else:
                count = f"all {draws} draws held"
            return f"{verdict} in the healthy reference ({count})"
        return f"{verdict} in {lost if broken else draws} of {draws} draws"
    if len(judged) == 1:
        return verdict
    count = len(broken) if broken else len(judged)
    return f"{verdict} in {count} of {len(judged)} cases"


def _scale_text(worst: Case | None) -> str:
    if worst is None:
        return "every multiple fits"
    scale, stop = worst.scale, worst.stop_reason
    if stop in ("up_to", "offer_range"):
        text = "no scale fits" if scale is None else f"scale at least {scale}"
        return f"{text} ({stop})"
    return "no scale fits" if scale is None else f"scale {scale}"


def _causes_text(case: Case) -> str:
    return (
        ", ".join(
            f"{_element_text(cause['element'])} {cause['effect']}"
            for cause in case.causes
        )
        or "no failure"
    )


def _delay_text(case: Case, delay: Delay) -> str:
    assert delay.within is not None and delay.offered is not None
    group = "" if delay.key is None else f" for {delay.key}"
    return (
        f" (worst: case {case.index}, {_causes_text(case)}; "
        f"{delay.within.amount} of {delay.offered.amount} {delay.offered.unit}{group} "
        f"within {delay.limit.amount} {delay.limit.unit})"
    )


def _loss_text(run: TimeRun) -> str:
    from .views import _number

    end, time = run.covered[1].amount, run.time_unit
    if run.lost is None or not end:
        return f"nothing covered, {run.status}"
    lost = run.lost.amount
    text = f"lost {_number(lost)} {run.rate_unit}·{time}" if lost else "no loss"
    if not run.complete:
        horizon = _number(run.horizon.amount)
        return f"{text} by {_number(end)} of {horizon} {time}, then {run.status}"
    if run.convergence is None:
        return f"{text} by {_number(end)} {time}, no stable interval"
    stable = f", stable from {_number(run.convergence.amount)} {time}"
    return text + (stable if lost else "")


def _time_causes(run: TimeRun) -> str:
    """Name what failed at the start of the run and during it."""
    causes = list(run.causes)
    for event in run.events:
        if event["kind"] == "outage_start":
            causes.append(event["cause"]["cause"])
        elif event["kind"] == "failed" and event["instant"].amount:
            causes.append({"element": event["element"], "effect": "down"})
    names = list(
        dict.fromkeys(f"{_element_text(c['element'])} {c['effect']}" for c in causes)
    )
    more = f" and {len(names) - 3} more" if len(names) > 3 else ""
    return ", ".join(names[:3]) + more or "no failure"


def _shown_run(outcome: Outcome) -> tuple[TimeRun | None, str]:
    """Find the run that tells the answer, and name it among several."""
    from .views import _telling_run

    studies = outcome.time_studies
    runs = [run for study in studies for run in study.runs if run.weight]
    run = _telling_run(runs)
    if run is None or len(runs) == 1:
        return run, ""
    stopped = [run for run in runs if not run.complete]
    label = (
        f"{len(stopped)} of {len(runs)} runs incomplete, first" if stopped else "worst"
    )
    draw = "" if run.occurrence is None else f" draw {run.occurrence}"
    if len(studies) > 1:
        draw += _study_label(run.study, (run.task,) if run.task else ())
    return run, f" ({label}: case {run.index}{draw}, {_time_causes(run)})"


def _loss_places(run: TimeRun) -> Iterator[str]:
    """List the greatest losses of a run by place, cause and priority."""
    from .views import _loss_view

    loads, lost = run.loads, run.lost
    if loads.limit is not None:
        limit = f"{loads.limit.value} {loads.limit.unit}"
        yield f"places unknown: load series exceeded {limit} and were not recorded"
        return
    if loads.status == "not_requested" or lost is None or not lost.amount:
        return
    loss = _loss_view(run)
    if loss["value"] is None:
        yield "places unknown: the answer does not give them"
        return
    if not loss["complete"]:
        yield f"places unknown: they add up to {loss['volume']}"
        return
    for row in loss["value"]:
        yield "{text}: {volume}, {cause}, priority {priority}".format_map(row)
    if loss["rest"]["count"]:
        yield "{count} more not shown: {volume}".format_map(loss["rest"])


def _tunnel_text(tunnel: Mapping[str, Any]) -> str:
    path = ", ".join(link["link"] for link in tunnel["links"])
    return f"{tunnel['mesh']} {tunnel['head']} to {tunnel['tail']} over {path}"


def _tunnel_lines(run: TimeRun) -> Iterator[str]:
    """Tell what each demand lost and what happened to the tunnels, cycle by cycle."""
    from .views import _number

    clock = run.controller
    if clock is None:
        return
    unit = run.time_unit
    lost = sorted(run.lost_by_demand.items(), key=lambda row: -row[1].amount)
    lost = [(name, volume.amount) for name, volume in lost if volume.amount]
    for name, volume in lost[:_ROWS]:
        yield f"{name}: lost {_number(volume)} {run.rate_unit}·{unit}"
    if rest := lost[_ROWS:]:
        volume = _number(sum((volume for _, volume in rest), Fraction(0)))
        yield f"{len(rest)} more demands: lost {volume} {run.rate_unit}·{unit}"
    period, phase = clock["period"].amount, clock["phase"].amount
    wait = ", the longest wait after a failure at 0" if phase == period else ""
    yield (
        f"controller: reads every {_number(period)} {unit}, "
        f"first at {_number(phase)} {unit}{wait}"
    )
    steps: dict[tuple[str, str], list[str]] = {}
    for event in run.events:
        at = f"{_number(event['instant'].amount)} {unit}: "
        if event["kind"] == "tunnel_down":
            tunnels = steps.setdefault((at, _element_text(event["cause"])), [])
            tunnels.append(_tunnel_text(event["element"]["tunnel"]))
        elif event["kind"] == "tunnels_installed":
            text = (
                f"cycle {event['cycle']} of {event['element']['domain']}, read at "
                f"{_number(event['read'].amount)} {unit}, removed "
                f"{len(event['removed'])} tunnels and added {len(event['added'])}"
            )
            steps[at, text] = []
    for (at, text), tunnels in list(steps.items())[:_ROWS]:
        if tunnels:
            text += f" broke {'; '.join(tunnels[:_ROWS])}"
        if len(tunnels) > _ROWS:
            text += f" and {len(tunnels) - _ROWS} more"
        yield at + text
    if len(steps) > _ROWS:
        yield f"{len(steps) - _ROWS} more tunnel events not shown"


def _answer_line(result: Run, name: str) -> str | None:
    """Render a checked placement verdict, scale or loss over time in one line."""
    from .metrics.model import worst_scale_case

    outcome = result.get(name)
    if outcome is None or outcome.status != "answered":
        return None
    if outcome.type == "loss_over_time":
        run, where = _shown_run(outcome)
        if run is None:
            return "no answer: 0 draws"
        text = _loss_text(run)
        if text == "no loss":
            return text
        return ("" if run.complete else "no answer: ") + text + where
    if outcome.type == "placement" and outcome.verdict is not None:
        studies = outcome.static_studies
        texts = []
        for study in studies:
            text = _placement_text(study)
            if (
                len(study.judged_cases) > 1
                and study.worst_delay_case is not None
                and study.worst_delay is not None
            ):
                text += _delay_text(study.worst_delay_case, study.worst_delay)
            texts.append(
                text
                + (_study_label(study.name, study.state) if len(studies) > 1 else "")
            )
        return "; ".join(texts)
    if outcome.type != "max_scale":
        return None
    studies = outcome.static_studies
    worst = worst_scale_case(studies)
    text = _scale_text(worst)
    several = len(studies) > 1
    if worst is not None and (
        several or any(len(study.judged_cases) > 1 for study in studies)
    ):
        where = f"case {worst.index}"
        if several:
            where += _study_label(worst.study, worst.state)
        text += f" (worst: {where}, {_causes_text(worst)})"
    if several:
        text += "".join(
            f"; {_scale_text(study.worst_scale_case)}"
            + _study_label(study.name, study.state)
            for study in studies
        )
    return text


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


def _show_jobs(
    jobs: Sequence[ModelJob], batch: Mapping[str, Run], *, identify_rows: bool
) -> None:
    unsuccessful = False
    for job in jobs:
        result = batch[job.row]
        print(job.output)
        unsuccessful |= result.status != "completed"
        for diagnostic in _row_diagnostics(job, result):
            print(diagnostic.text(identify_rows=identify_rows), file=sys.stderr)
            unsuccessful = True
        prefix = f"{job.row}: " if identify_rows or job.time_seed is not None else ""
        for name in result:
            if line := _answer_line(result, name):
                outcome = result[name]
                if job.time_seed is not None and outcome.failure_seeds:
                    seeds = ", ".join(
                        str(seed) if seed is not None else "exact"
                        for seed in outcome.failure_seeds
                    )
                    line += f" [draw seeds: {seeds}]"
                print(f"{prefix}{name}: {line}")
                if outcome.type == "loss_over_time":
                    run, _ = _shown_run(outcome)
                    for place in (
                        (*_tunnel_lines(run), *_loss_places(run)) if run else ()
                    ):
                        print(f"  {place}")
    if unsuccessful:
        raise SystemExit(1)


def _cmd_model(args: argparse.Namespace, machine: bool) -> _Reply:
    from .jobs import ModelJob, run_jobs
    from .pipeline import InputError, preview
    from .results import TimeSelection
    from .run_record import PublicationError

    build = args.command == "build"
    loads = not build and args.loads
    source: Path = args.source
    seeds: tuple[int, ...] = tuple(args.seeds) if not build else ()
    directory = source.is_dir()
    if directory and seeds:
        args.parser.error("--seeds requires a single model file, not a directory")
    if any(seed < 0 for seed in seeds) or len(set(seeds)) != len(seeds):
        args.parser.error("--seeds requires distinct non-negative integers")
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

    def on_event(event: JobEvent) -> None:
        if event.kind == "published":
            published[event.row] = event.status

    def committed() -> dict:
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
            on_event=on_event if machine else None,
        )
    except KeyboardInterrupt:
        return _problem(
            130, "interrupted", "Interrupted", data=committed() if machine else None
        )
    except (OSError, PublicationError) as error:
        return _problem(
            1, "publication", str(error), data=committed() if published else None
        )

    if not machine:
        _show_jobs(jobs, batch, identify_rows=directory or build or bool(seeds))
        return _Reply()

    from .views import run_view

    issues = [
        issue
        for job in jobs
        for issue in _row_diagnostics(job, batch[job.row], include_windows=True)
    ]
    failed = bool(issues) or any(row.status != "completed" for row in batch.values())
    return _Reply(
        int(failed),
        {
            "rows": [
                {**run_view(batch[job.row]), "output": str(job.output)} for job in jobs
            ]
        },
        issues,
    )


def _cmd_check(args: argparse.Namespace, machine: bool) -> _Reply:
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
    if not machine:
        print(f"Checked {source}")
        for question in questions:
            print(f"{question['name']}: {question['type']}")
        return _Reply()
    return _Reply(
        data={"questions": questions, "topology": topology_view(topology(model))}
    )


def _cmd_inspect(args: argparse.Namespace, _machine: bool) -> _Reply:
    from .run_record import read_run
    from .topology import topology
    from .views import case_view, outcome_view, run_view, timeline_view, topology_view

    if args.question is None and (args.case is not None or args.timeline is not None):
        args.parser.error("--case and --timeline require --question")
    run = read_run(args.source)
    if args.question is None:
        return _Reply(data=run_view(run, detail=True))
    try:
        outcome = run[args.question]
    except KeyError:
        raise ValueError(
            f"{args.source}: no recorded question {args.question!r}"
        ) from None
    data = {
        "row": run.row,
        "content_sha256": run.content_sha256,
        "question": outcome_view(
            outcome, detail=args.case is None and args.timeline is None
        ),
    }
    if args.case is not None:
        # The machine output keeps the unbounded topology form.
        data["case"] = case_view(outcome, args.case)
        case = outcome.cases[args.case]
        data["case"]["topology"] = topology_view(topology(case.model, case=case))
    if args.timeline is not None:
        data["timeline"] = timeline_view(outcome, *args.timeline)
    return _Reply(data=data)


def _cmd_compare(args: argparse.Namespace, _machine: bool) -> _Reply:
    from .plan import read_plan
    from .run_record import read_run
    from .study import compare
    from .views import comparison_view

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
    return _Reply(data=comparison_view(compare(plan, runs), plan=plan))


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
    run.add_argument("--question", action="append", default=[], dest="questions")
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

    check = command("check", _cmd_check, "Validate a model or recipe without solving")
    check.add_argument("source", type=Path, metavar="FILE")
    check.add_argument("--recipe", action="store_true")
    limits(check)
    inputs(check)

    inspect = command("inspect", _cmd_inspect, "Open a checked run record")
    inspect.add_argument("source", type=Path, metavar="RUN")
    inspect.add_argument("--question", metavar="SELECTOR")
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
            print(help_text, end="")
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
        print(diagnostic.text(identify_rows=machine), file=sys.stderr)
    if machine:
        envelope = {
            "schema": "netlab-cli/1",
            "command": command,
            "ok": reply.code == 0,
            "data": reply.data,
            "issues": [diagnostic.view() for diagnostic in reply.issues],
        }
        print(json.dumps(envelope, allow_nan=False))
    elif reply.data is not None:
        print(json.dumps(reply.data, ensure_ascii=False, allow_nan=False, indent=2))
    if reply.code:
        raise SystemExit(reply.code)


if __name__ == "__main__":
    main()
