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
    from .jobs import ModelJob
    from .metrics.model import DelayCase, WorstCase
    from .results import Batch, Run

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
    if worst.stop_reason in ("up_to", "offer_range"):
        text = (
            "no scale fits" if worst.scale is None else f"scale at least {worst.scale}"
        )
        return f"{text} ({worst.stop_reason})"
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


def _answer_line(result: Run, name: str) -> str | None:
    """Render a checked placement verdict or scale in one line."""
    from .metrics.model import (
        _delay_cases,
        _judged,
        _least,
        _scale_minima,
    )

    answer = result._answers.get(name)
    if answer is None or answer["type"] not in ("placement", "max_scale"):
        return None
    if answer["type"] == "placement":
        # A bounded placement keeps its verdict; one without bounds has none.
        if "verdict" not in answer:
            return None
        studies = answer["result"]["studies"]
        several = len(studies) > 1
        delays = "delay_bounds" in answer["result"]
        texts = []
        for study in studies:
            judged = _judged(study)
            text = _verdict_text(answer, study, judged)
            if delays and len(judged) > 1:
                worst = _least(_delay_cases(answer, study, judged))
                text += _delay_text(worst, answer)
            texts.append(
                text + (_study_label(study["name"], study["state"]) if several else "")
            )
        return "; ".join(texts)
    minima = _scale_minima(answer, name)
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
    from netlab_model import State, model_document, question_order, read_model

    from .results import _resolve

    model = read_model(path)
    selected = (
        {_resolve(model, selector) for selector in names}
        if names
        else set(question_order(model))
    )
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


def _show_jobs(jobs: list[ModelJob], batch: Batch, *, identify_rows: bool) -> None:
    from .run_record import _complete_time_window

    unsuccessful = False
    for job in jobs:
        result = batch[job.row]
        prefix = f"{job.row}: " if identify_rows else ""
        print(job.output)
        unsuccessful |= result.status != "completed"
        for issue in result.issues:
            print(f"{prefix}{_issue_text(issue)}", file=sys.stderr)
        for name in result:
            outcome = result[name]
            if outcome.status != "answered":
                unsuccessful = True
                details = [_issue_text(issue) for issue in outcome.issues]
                message = (
                    ", ".join(details)
                    if details
                    else f"missing answers: {', '.join(outcome.missing_inputs)}"
                )
                print(f"{prefix}{name}: {message}", file=sys.stderr)
            elif outcome.type == "loss_over_time":
                for study in result._answers[name]["result"]["studies"]:
                    for row in study["runs"]:
                        if not _complete_time_window(row):
                            unsuccessful = True
                            print(
                                f"{prefix}{name}: {row['run']['status']}",
                                file=sys.stderr,
                            )
            else:
                try:
                    line = _answer_line(result, name)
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
    from .run_record import _PublicationError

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
                    recipe=path if build else (),
                )
            )
        try:
            batch = run_jobs(
                jobs, processes=args.jobs, build_timeout=deadline if build else None
            )
        except (OSError, _PublicationError) as error:
            print(error, file=sys.stderr)
            raise SystemExit(1) from None
        _show_jobs(jobs, batch, identify_rows=directory or build)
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
