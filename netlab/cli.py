"""Command-line adapters for the NetLab library services."""

from __future__ import annotations

import argparse
import logging
import math
import sys
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING

from .log_config import configure_from_env, set_global_log_level

if TYPE_CHECKING:
    from .jobs import JobRecord, ModelJob
    from .metrics.model import Checked, DelayCase, WorstCase

_DEADLINE = (
    "The timeout applies to TopoGen recipe execution and to the model job. "
    "The project's Python generator runs before these stages."
)
_RECIPE_SUFFIXES = (".recipe.yaml", ".recipe.yml")


def _issue_text(issue: dict) -> str:
    message = issue.get("message", issue["rule"])
    places = [
        f"{place['source']}:{place['line']}:{place['column']}"
        if place["line"]
        else place["source"]
        for place in issue.get("places", ())
    ]
    return f"{message} ({', '.join(places)})" if places else message


def _element_text(element: dict) -> str:
    """A recorded element, such as ``link bd`` or ``link fan between B and C``."""
    (kind, name), *details = element.items()
    text = f"{kind} {name}"
    for key, value in details:
        text += (
            f" between {value[0]} and {value[1]}"
            if key == "ends"
            else f" {key} {value}"
        )
    return text


def _study_label(name: str | None, state: list) -> str:
    """The failure set and maintenance state that tell a question's studies apart."""
    tasks = ", ".join(
        f"{task} of " + (target if isinstance(target, str) else _element_text(target))
        for task, _, target in state
    )
    label = (f" under {name}" if name else "") + (f" during {tasks}" if tasks else "")
    # A question without failures may also ask in the state with no maintenance.
    return label or " with no maintenance"


def _verdict_text(answer: dict, study: dict, judged: list[dict]) -> str:
    """A study's verdict from its violating cases, with its cases or draws."""
    broken = {
        row["case"]
        for row in answer.get("violations", ())
        if (row["study"], row["state"]) == (study["name"], study["state"])
    }
    verdict = "violated" if broken else "held"
    if study["kind"] == "drawn":
        draws = sum(case["occurrences"] for case in judged)
        lost = sum(case["occurrences"] for case in judged if case["index"] in broken)
        if judged[0]["index"] in broken or not draws:
            # The healthy reference is judged even when no draw lands on it.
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
    lost = sum(case["index"] in broken for case in judged)
    return f"{verdict} in {lost if broken else len(judged)} of {len(judged)} cases"


def _scale_text(worst: WorstCase | None) -> str:
    if worst is None:
        return "every multiple fits"
    return "no scale fits" if worst.scale is None else f"scale {worst.scale}"


def _causes_text(causes: list[dict]) -> str:
    return (
        ", ".join(
            f"{_element_text(cause['element'])} {cause['effect']}" for cause in causes
        )
        or "no failure"
    )


def _delay_text(worst: DelayCase | None, answer: dict) -> str:
    """The case and group with the least share within the delay bound, in rate units."""
    if worst is None:
        return ""
    q, rate, time = (
        Fraction(answer["q"]),
        answer["rate_unit"],
        answer["result"]["time_unit"],
    )
    group = "" if worst.key is None else f" for {worst.key}"
    return (
        f" (worst: case {worst.case}, {_causes_text(worst.causes)}; "
        f"{worst.within * q} of {worst.offered * q} {rate}{group} "
        f"within {worst.limit} {time})"
    )


def _answer_line(
    record: dict, outcome: dict, checked: Checked | None = None
) -> str | None:
    """A placement verdict or a max_scale answer in one line; ``None`` for others.

    The record is checked first, unless ``checked`` holds the result of that
    check; the line then reads each study's validated cases once.
    """
    from .metrics.model import (
        _answered,
        _checked,
        _delay_cases,
        _judged,
        _least,
        _scale_minima,
    )

    if checked is None:
        checked = _checked(record)
    if checked is None or outcome["status"] != "answered":
        return None
    name, kind = outcome["name"], outcome["observation"]["kind"]
    if kind == "placement":
        answered = _answered(record, name, "placement", checked)
        assert answered is not None
        answer = answered.answer
        # A bounded placement keeps its verdict; one without bounds has none.
        if "verdict" not in answer:
            return None
        several = len(answered.studies) > 1
        delays = "delay_bounds" in answer["result"]
        texts = []
        for index, study in enumerate(answered.studies):
            judged = _judged(study)
            text = _verdict_text(answer, study, judged)
            if delays and len(judged) > 1:
                worst = _least(_delay_cases(answered, index))
                text += _delay_text(worst, answer)
            texts.append(
                text + (_study_label(study["name"], study["state"]) if several else "")
            )
        return "; ".join(texts)
    if kind != "max_scale":
        return None
    minima = _scale_minima(record, name, checked)
    if minima is None:
        return None
    worst = minima.worst
    text = _scale_text(worst)
    several = len(minima.studies) > 1
    if minima.judged > 1:
        where = f"case {worst.case}" + (
            _study_label(worst.study, worst.state) if several else ""
        )
        text += f" (worst: {where}, {_causes_text(worst.causes)})"
    if several:
        # The least scale of each failure set and maintenance state.
        text += "".join(
            f"; {_scale_text(least)}" + _study_label(study["name"], study["state"])
            for study, least in minima.studies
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


def _seeded_models(
    path: Path, names: tuple[str, ...], seeds: list[int]
) -> dict[int, dict]:
    """One effective model document per seed, each drawn time question reseeded.

    The selected drawn time questions (all questions when none is selected)
    draw with the seed; every other question, and a gate a plan asks, keeps
    the seed its model writes.
    """
    from netlab_model import State, model_document, read_model

    model = read_model(path)
    selected = set(names) or set(model.questions.addresses)
    kinds = model.questions.column("type")
    iterations = model.questions.get_column("iterations")
    drawn = [
        name
        for row, name in enumerate(model.questions.addresses)
        if name in selected
        and kinds.value_at(row) == "loss_over_time"
        and iterations is not None
        and iterations.state[row] == State.STATED
    ]
    if not drawn:
        raise ValueError("--seeds requires a selected drawn time question")
    documents = {}
    for seed in seeds:
        seeded = model
        for name in drawn:
            seeded = seeded.with_seed(name, seed)
        documents[seed] = model_document(seeded)
    return documents


def _show_jobs(
    jobs: list[ModelJob], records: dict[str, JobRecord], *, identify_rows: bool
) -> None:
    from .metrics.model import _checked
    from .run_record import _complete_time_window, _time_runs

    unsuccessful = False
    for job in jobs:
        record = records[job.row]
        prefix = f"{job.row}: " if identify_rows else ""
        # Each completed record is checked once, before any of its lines.
        try:
            checked, failure = _checked(record), None
        except ValueError as error:
            checked, failure = None, error
        print(job.output)
        unsuccessful |= record["status"] != "completed"
        for issue in record["issues"]:
            print(f"{prefix}{_issue_text(issue)}", file=sys.stderr)
        if failure is not None:
            unsuccessful = True
            print(f"{prefix}{failure}", file=sys.stderr)
            continue
        for question in record["questions"]:
            name, status = question["name"], question["status"]
            if status != "answered":
                unsuccessful = True
                details = [_issue_text(issue) for issue in question["issues"]]
                message = ", ".join(details or question["missing_inputs"]) or status
                print(f"{prefix}{name}: {message}", file=sys.stderr)
            elif (answer := question["observation"])["kind"] == "loss_over_time":
                for _, row in _time_runs(answer):
                    if not _complete_time_window(row):
                        unsuccessful = True
                        print(
                            f"{prefix}{name}: {row['run']['status']}", file=sys.stderr
                        )
            elif checked is not None:
                try:
                    line = _answer_line(record, question, checked)
                except ValueError as error:
                    unsuccessful = True
                    print(f"{prefix}{name}: {error}", file=sys.stderr)
                    continue
                if line:
                    print(f"{prefix}{name}: {line}")
    if unsuccessful:
        raise SystemExit(1)


def _cmd_model(args: argparse.Namespace) -> None:
    from .jobs import ModelJob, run_jobs

    parser: argparse.ArgumentParser = args.parser
    source: Path = args.source
    build = args.command == "build"
    seeds = getattr(args, "seeds", ())
    names = tuple(getattr(args, "questions", ()))
    deadline: float | None = args.deadline
    if args.jobs < 1:
        parser.error("--jobs requires a positive integer")
    if deadline is not None and (not math.isfinite(deadline) or deadline <= 0):
        parser.error("--deadline requires a finite positive number")

    try:
        directory = source.is_dir()
        if directory and seeds:
            parser.error("--seeds requires a single model file, not a directory")
        if any(seed < 0 for seed in seeds) or len(set(seeds)) != len(seeds):
            parser.error("--seeds requires distinct non-negative integers")
        paths = _model_inputs(source, build=build, directory=directory)
        jobs = []
        for path in paths:
            stem = path.stem.removesuffix(".recipe") if build else path.stem
            if seeds:
                for seed, document in _seeded_models(path, names, seeds).items():
                    row = f"{stem}__seed{seed}"
                    jobs.append(
                        ModelJob(
                            row=row,
                            model=document,
                            output=args.output_dir / f"{row}.run.json",
                            names=names,
                            timeout=deadline,
                            coordinates={"seed": seed},
                        )
                    )
                continue
            jobs.append(
                ModelJob(
                    row=stem,
                    model={} if build else path,
                    output=args.output_dir / f"{stem}.run.json",
                    names=names,
                    timeout=deadline,
                )
            )
        if build:
            from .pipeline import _public_steps, run_pipeline

            records = run_pipeline(
                zip(jobs, paths, strict=True),
                steps=_public_steps(),
                processes=args.jobs,
                build_timeout=deadline,
            )
        else:
            records = run_jobs(jobs, processes=args.jobs)
        _show_jobs(jobs, records, identify_rows=directory or build)
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        raise SystemExit(130) from None
    except (OSError, ValueError) as error:
        parser.error(str(error))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="netlab", description="NetLab CLI")
    ap.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable debug logging (overrides NETLAB_LOG_LEVEL)",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    ap_run = sub.add_parser("run", help="Run questions from authored model documents")
    ap_build = sub.add_parser(
        "build", help="Build and answer models from TopoGen recipes"
    )
    for parser, source in ((ap_run, "MODEL_OR_DIR"), (ap_build, "RECIPE_OR_DIR")):
        parser.add_argument("source", type=Path, metavar=source)
        parser.add_argument("--output-dir", type=Path, required=True)
        parser.add_argument(
            "--jobs", type=int, default=1, help="Maximum concurrent tasks (default: 1)"
        )
        parser.add_argument(
            "--deadline",
            type=float,
            metavar="SECONDS",
            help="Time limit for each worker task, including each build and answer stage",
        )
        parser.set_defaults(func=_cmd_model, parser=parser)
    ap_run.add_argument("--question", action="append", default=[], dest="questions")
    ap_run.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=(),
        metavar="SEED",
        help="Run one row per seed of a single model file, its drawn time questions "
        "reseeded in the row's model",
    )

    ap_auto = sub.add_parser(
        "autoresearch",
        help="Search model variants",
        description=(
            "Propose, run and score model variants or sweep template parameters."
        ),
    )
    auto_sub = ap_auto.add_subparsers(dest="auto_command", required=True)
    from .autoresearch.backend import SUPPORTED_BACKENDS
    from .autoresearch.cli import autoresearch_init, autoresearch_run

    ap_auto_init = auto_sub.add_parser(
        "init", help="Create a project whose parameters are a model's vars"
    )
    ap_auto_init.add_argument("base_model", type=Path, help="Model file to vary")
    ap_auto_init.add_argument(
        "--output", type=Path, required=True, help="New project directory"
    )
    ap_auto_init.add_argument(
        "--question",
        default=None,
        help="max_scale question to maximize when the model has several",
    )
    ap_auto_init.set_defaults(func=autoresearch_init)

    ap_auto_run = auto_sub.add_parser(
        "run", help="Propose, run and score candidates; resumes from the log"
    )
    ap_auto_run.add_argument("project_dir", type=Path, help="Project directory")
    ap_auto_run.add_argument(
        "--backend",
        default="mock",
        choices=SUPPORTED_BACKENDS,
        help="Proposal backend (default: the offline seeded mock)",
    )
    ap_auto_run.add_argument("--model", default=None, help="Backend model name")
    ap_auto_run.add_argument(
        "--openai-base-url", default=None, help="Base URL of the OpenAI-compatible API"
    )
    ap_auto_run.add_argument(
        "--backend-bin", default=None, help="Executable of a CLI-backed backend"
    )
    ap_auto_run.add_argument("--max-experiments", type=int, default=50)
    ap_auto_run.add_argument(
        "--timeout",
        type=float,
        default=600,
        help=f"Limit in seconds for each candidate. {_DEADLINE}",
    )
    ap_auto_run.add_argument(
        "--workers", type=int, default=None, help="NetGraph threads per candidate"
    )
    ap_auto_run.set_defaults(func=autoresearch_run)

    def _sweep_parser(name: str, help_text: str) -> argparse.ArgumentParser:
        parser = auto_sub.add_parser(name, help=help_text)
        parser.add_argument("project_dir", type=Path, help="Project directory")
        parser.add_argument(
            "--output", type=Path, required=True, help="Sweep directory (resumable)"
        )
        parser.add_argument(
            "--timeout",
            type=float,
            default=None,
            help=f"Limit in seconds for each point. {_DEADLINE}",
        )
        parser.add_argument(
            "--processes", type=int, default=1, help="Points run at once"
        )
        parser.add_argument(
            "--workers", type=int, default=None, help="NetGraph threads per point"
        )
        return parser

    ap_auto_sweep = _sweep_parser(
        "sweep", "Run each value of one parameter, the others at default"
    )
    ap_auto_sweep.add_argument("--param", required=True, help="Parameter to vary")

    def _cmd_autoresearch_sweep(args: argparse.Namespace) -> None:
        from netlab.autoresearch.cli import autoresearch_sweep

        autoresearch_sweep(args, [args.param])

    ap_auto_sweep.set_defaults(func=_cmd_autoresearch_sweep)

    ap_auto_cross = _sweep_parser(
        "cross-sweep", "Run every pair of values of two parameters"
    )
    ap_auto_cross.add_argument(
        "--params", nargs=2, required=True, metavar="NAME", help="Two parameters"
    )

    def _cmd_autoresearch_cross_sweep(args: argparse.Namespace) -> None:
        from netlab.autoresearch.cli import autoresearch_sweep

        autoresearch_sweep(args, list(args.params))

    ap_auto_cross.set_defaults(func=_cmd_autoresearch_cross_sweep)

    args = ap.parse_args(argv)
    try:
        if args.verbose:
            set_global_log_level(logging.DEBUG)
        else:
            configure_from_env()
    except ValueError as error:
        ap.error(str(error))
    args.func(args)


if __name__ == "__main__":
    main()
