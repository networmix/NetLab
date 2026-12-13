"""Research projects: create them, turn parameters into candidates, run and score them."""

from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import re
import textwrap
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Any, cast

from netlab_model import (
    Document,
    Model,
    build_model,
    model_document,
    read_document,
    read_model,
    write_model,
)
from netlab_topogen import Step

from netlab.artifacts import fingerprint, package_versions, sha256_file
from netlab.jobs import JobRecord, ModelJob
from netlab.pipeline import _question_types, model_questions, run_pipeline
from netlab.run_record import _file_inputs

from ._documents import is_number, refusal, write_yaml
from .candidate import Candidate
from .experiment_log import ExperimentLog, LogEntry
from .hypothesis import Hypothesis, HypothesisTemplate
from .objective import ObjectiveFunction

PROJECT_FILES = (
    "program.md",
    "objective.yml",
    "hypothesis_template.yml",
    "base_model.yml",
    "config.yml",
)
_CONFIG_KEYS = {"generator", "steps", "seed"}
# Entries whose result repeats when the same candidate runs again.
SCORED = frozenset({"success", "infeasible", "validation_error"})

_PROGRAM_MD = textwrap.dedent("""\
    You are an autonomous network researcher. Your goal is to find parameter
    values that optimize the objective function defined in objective.yml.

    Each iteration you will:
    1. Review the experiment history and current best result.
    2. Propose a new set of parameters (a hypothesis).
    3. The system will run the experiment and report back.

    Be systematic: explore the parameter space, form hypotheses about
    which parameters matter most, and refine your approach over time.
""")


@dataclass(frozen=True)
class Project:
    """A loaded research project: what to propose, how to build and score it.

    ``directory`` is absolute. ``config`` is ``config.yml`` as read, and the
    proposal seed is its ``seed``: no other value sets it. ``base_model`` is
    the model read from ``base_model.yml``, whose ``vars`` the parameters set.
    """

    directory: Path
    program: str
    template: HypothesisTemplate
    objective: ObjectiveFunction
    config: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    base_model: Model | None = None
    generator: Callable[..., Candidate] | None = None
    steps: Mapping[str, Step] = field(default_factory=dict)
    inputs: Mapping[str, str] = field(default_factory=dict)

    @property
    def seed(self) -> int | None:
        """The proposal seed written in ``config.yml``, or None."""
        return self.config.get("seed")


_MODULE = re.compile(r"[A-Za-z_]\w*(\.[A-Za-z_]\w*)*")


def _load(document: Document, config: Mapping, key: str) -> tuple[Any, str]:
    """Import ``module:attribute``; return it with the digest of its module file.

    The module is named in full (``package.module``), never relative.
    """
    reference = config[key]
    name, _, attribute = str(reference).partition(":")
    if not (
        isinstance(reference, str)
        and _MODULE.fullmatch(name)
        and attribute.isidentifier()
    ):
        raise refusal(document, f"config {key} must be written module:attribute", key)
    try:
        module = importlib.import_module(name)
        value = getattr(module, attribute)
    except (ImportError, AttributeError) as error:
        raise refusal(
            document, f"config {key} {reference!r} cannot be loaded: {error}", key
        ) from None
    try:
        source = inspect.getsourcefile(module)
    except TypeError:
        source = None
    if source is None:
        raise refusal(document, f"config {key} has no source file to identify", key)
    return value, sha256_file(Path(source))


def load_project(directory: Path) -> Project:
    """Load the required project files and check the configuration and model source.

    The directory is made absolute at once, so a later change of the working
    directory does not move the project. YAML files are read under the model
    language's reading rules, and a refusal names the place at fault.
    """
    directory = Path(directory).absolute()
    if not directory.is_dir():
        raise ValueError(f"Project directory does not exist: {directory}")
    for name in ("program.md", "objective.yml", "hypothesis_template.yml"):
        if not (directory / name).is_file():
            raise ValueError(f"Missing required file: {directory / name}")
    config: dict = {}
    document: Document | None = None
    if (directory / "config.yml").is_file():
        path = directory / "config.yml"
        document = read_document(path.read_bytes(), name=str(path))
        config = cast(dict, document.data())
        unknown = sorted(map(str, config.keys() - _CONFIG_KEYS))
        if unknown:
            raise refusal(
                document, f"config.yml has unknown keys: {', '.join(unknown)}"
            )
        if "seed" in config and type(config["seed"]) is not int:
            raise refusal(document, "config.yml seed must be an integer", "seed")
    inputs = {
        name: sha256_file(directory / name)
        for name in PROJECT_FILES
        if (directory / name).is_file()
    }
    template = HypothesisTemplate(directory / "hypothesis_template.yml")
    project = Project(
        directory=directory,
        program=(directory / "program.md").read_text(encoding="utf-8"),
        template=template,
        objective=ObjectiveFunction(directory / "objective.yml"),
        config=MappingProxyType(dict(config)),
    )
    base = directory / "base_model.yml"
    if "generator" in config:
        assert document is not None  # config keys are read from config.yml
        if base.is_file():
            raise ValueError(
                "A project has either base_model.yml or a config generator, not both"
            )
        generator, inputs["generator"] = _load(document, config, "generator")
        if not callable(generator):
            raise refusal(
                document, "config generator must name a function", "generator"
            )
        steps: Mapping = {}
        if "steps" in config:
            steps, inputs["steps"] = _load(document, config, "steps")
            if not isinstance(steps, Mapping) or not all(
                isinstance(step, Step) for step in steps.values()
            ):
                raise refusal(
                    document,
                    "config steps must name a mapping of TopoGen steps",
                    "steps",
                )
        return replace(project, generator=generator, steps=steps, inputs=inputs)
    if "steps" in config:
        assert document is not None
        raise refusal(document, "config steps needs a config generator", "steps")
    if not base.is_file():
        raise ValueError(f"Missing required file: {base}")
    model, defined = _read_base(base)
    missing = sorted(template.params.keys() - defined.keys())
    if missing:
        raise ValueError(
            f"Template parameters without a definition in the vars of {base}: "
            f"{', '.join(missing)}"
        )
    return replace(project, base_model=model, inputs=inputs)


def _read_base(path: Path) -> tuple[Model, dict]:
    """A base model and its named values, as the model module reads them."""
    model = read_model(path)
    return model, dict(model.vars)


def make_candidate(project: Project, params: Mapping[str, Any]) -> Candidate:
    """Build the candidate for validated parameter values.

    A base model takes the values as its ``vars``; its candidate is the
    written effective document.
    """
    hypothesis = Hypothesis(dict(params), project.template)
    if project.base_model is not None:
        model = project.base_model.with_vars(hypothesis.params)
        return Candidate(model_document(model))
    assert project.generator is not None
    candidate = project.generator(**hypothesis.params)
    if not isinstance(candidate, Candidate):
        raise ValueError(
            f"The generator returned {type(candidate).__name__}, not a Candidate"
        )
    if candidate.recipe and not project.steps:
        raise ValueError("The candidate has a recipe but the project names no steps")
    return candidate


def default_params(project: Project) -> dict[str, Any]:
    missing = [n for n, p in project.template.params.items() if p.default is None]
    if missing:
        raise ValueError(f"Parameters without a default: {', '.join(missing)}")
    params = {n: p.default for n, p in project.template.params.items()}
    errors = project.template.validate_hypothesis(params)
    if errors:
        raise ValueError(f"Default parameters are invalid: {'; '.join(errors)}")
    return params


def check_project(project: Project, *, timeout: float | None = None) -> None:
    """Refuse before any run if the default model lacks the objective's questions.

    The default candidate is built as a run builds it (its model file read, its
    recipe run) in a worker, within the same build deadline as any candidate.
    """
    candidate = make_candidate(project, default_params(project))
    try:
        questions = model_questions(
            candidate.model, candidate.recipe, project.steps, timeout=timeout
        )
    except Exception as error:
        raise ValueError(
            f"The model with default parameters is refused: {error}"
        ) from None
    project.objective.check_questions(questions)


def candidate_inputs(project: Project, candidate: Candidate) -> dict[str, str]:
    """Digest what a candidate's run reads: its model and declared recipe files.

    A model document is identified by the module's written document (key
    ``model document``), a recipe by its entries in order, as the steps
    receive them (key ``recipe``), and each file by its bytes (key
    ``file <path>``).
    """
    inputs: dict[str, str] = {}
    if isinstance(candidate.model, Path):
        try:
            sources = _file_inputs(read_model(candidate.model).sources, "model")
        except (OSError, ValueError) as error:
            inputs[file_key(candidate.model)] = f"unreadable: {error}"
        else:
            inputs.update((file_key(item["path"]), item["sha256"]) for item in sources)
    else:
        inputs["model document"] = _digest(write_model(build_model(candidate.model)))
    if candidate.recipe:
        entries = [
            {
                name: dict(parameters)
                if isinstance(parameters, Mapping)
                else parameters
                for name, parameters in entry.items()
            }
            for entry in candidate.recipe
        ]
        inputs["recipe"] = _digest(
            json.dumps(entries, allow_nan=False, default=_recipe_path)
        )
    for entry in candidate.recipe:
        for name, parameters in entry.items():
            step = project.steps.get(name)
            if step is None or not isinstance(parameters, Mapping):
                continue
            for key in step.files:
                path = parameters.get(key)
                if isinstance(path, (str, Path)):
                    try:
                        inputs[file_key(path)] = "sha256:" + sha256_file(Path(path))
                    except OSError as error:
                        inputs[file_key(path)] = f"unreadable: {error}"
    return inputs


def file_key(path: str | Path) -> str:
    """The inputs key of a file: ``file <path>``, apart from the model and recipe keys."""
    return f"file {path}"


def _digest(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def _recipe_path(value: object) -> str:
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"recipe value {value!r} is not plain JSON")


def read_inputs(candidate: Candidate, record: JobRecord) -> list[tuple[str, str]]:
    """Every file read a run record reports, as (path, digest), in order.

    Model and library files come from the job's and the build's input files;
    a recipe step's declared files from its build step's input digests. A file
    read twice appears twice.
    """
    provenance = record.get("provenance") or {}
    build = record.get("build") or {}
    reads = [
        (item["path"], item["sha256"])
        for item in [*provenance.get("input_files", []), *build.get("input_files", [])]
    ]
    named = [
        (name, params) for entry in candidate.recipe for name, params in entry.items()
    ]
    for (_, parameters), step in zip(named, build.get("steps") or [], strict=False):
        for key, digest in (step.get("input_digests") or {}).items():
            path = parameters.get(key) if isinstance(parameters, Mapping) else None
            if isinstance(path, (str, Path)):
                reads.append((str(path), digest))
    return reads


def check_reuse(project: Project, entries: Iterable[LogEntry]) -> None:
    """Refuse to continue a log whose reusable results were scored on other inputs.

    Each parameter set is rebuilt once; every entry's recorded inputs are
    compared with it.
    """
    rebuilt: dict[str, dict[str, str]] = {}
    for entry in entries:
        if entry.inputs is None:
            raise ValueError(f"{entry.exp_id} has no recorded inputs")
        if entry.params_hash not in rebuilt:
            try:
                candidate = make_candidate(project, entry.params)
                rebuilt[entry.params_hash] = candidate_inputs(project, candidate)
            except ValueError as error:
                raise ValueError(f"{entry.exp_id} cannot be rebuilt: {error}") from None
        now = rebuilt[entry.params_hash]
        changed = sorted(
            name
            for name in entry.inputs.keys() | now.keys()
            if entry.inputs.get(name) != now.get(name)
        )
        if changed:
            raise ValueError(
                f"{entry.exp_id} was scored on other inputs: {', '.join(changed)} "
                f"changed. Use a new directory."
            )


def _source(source: Mapping[str, Any] | None) -> str | None:
    """Where an installed package came from: a VCS commit or a file source."""
    if not source:
        return None
    vcs = source.get("vcs_info")
    if vcs:
        return f"{vcs.get('vcs')} {vcs.get('commit_id')}"
    return str(source.get("url"))


def bind_log(log: ExperimentLog, project: Project, settings: Mapping[str, Any]) -> None:
    """Bind a log to the project files, its config as read, settings and packages.

    A log bound to another identity is refused; a package change names the
    package and both versions. The identity holds the config the seed is read
    from, so a project carrying another seed is another identity.
    """
    packages = {
        name: {
            "version": record["version"],
            "source": _source(record.get("source")),
            "content": record.get("content_sha256"),
        }
        for name, record in package_versions().items()
    }
    identity = fingerprint(
        {
            "inputs": dict(project.inputs),
            "config": dict(project.config),
            **settings,
            "packages": packages,
        }
    )
    metadata = log.metadata()
    if metadata is None:
        if log.load():
            raise ValueError(
                f"The log has no provenance: {log.project_dir}. Use a new directory."
            )
        log.write_config_hash(identity, packages)
        return
    if metadata["config_hash"] == identity:
        return
    before = metadata.get("packages") or {}
    changed = []
    for name in sorted(before.keys() | packages.keys()):
        old, new = before.get(name), packages.get(name)
        if old == new:
            continue
        if old is None or new is None or old["version"] != new["version"]:
            versions = [p["version"] if p else "not installed" for p in (old, new)]
            changed.append(f"{name} {versions[0]} -> {versions[1]}")
        elif old.get("source") != new["source"]:
            changed.append(
                f"{name} {new['version']} ({old.get('source')} -> {new['source']})"
            )
        else:
            changed.append(f"{name} {new['version']} (contents changed)")
    if changed:
        raise ValueError(
            f"Installed packages changed since the log began: {'; '.join(changed)}. "
            f"Use a new directory: {log.project_dir}"
        )
    raise ValueError(
        "Research project files or settings changed since the log began: "
        f"{log.project_dir}. Use a new directory."
    )


def run_candidates(
    project: Project,
    rows: Sequence[tuple[str, Mapping[str, Any], Candidate]],
    results_dir: Path,
    *,
    timeout: float | None,
    workers: int | None,
    processes: int = 1,
) -> dict[str, JobRecord]:
    """Run each (row, parameters, candidate) as a model job and return its record."""
    results_dir.mkdir(parents=True, exist_ok=True)
    jobs = [
        (
            ModelJob(
                row,
                candidate.model,
                results_dir / f"{row}.run.json",
                workers=workers,
                timeout=timeout,
                coordinates=dict(params),
                price_equipment=project.objective.needs_pricing,
            ),
            candidate.recipe,
        )
        for row, params, candidate in rows
    ]
    return run_pipeline(
        jobs, steps=project.steps, processes=processes, build_timeout=timeout
    )


def _first_issue(record: JobRecord) -> str:
    issues = record["issues"] or [
        issue for question in record["questions"] for issue in question["issues"]
    ]
    if not issues:
        return record["status"]
    issue = issues[0]
    return f"{record['status']}: {issue.get('message') or issue['rule']}"


def score_entry(
    project: Project,
    exp_id: str,
    hypothesis: Hypothesis,
    record: JobRecord,
    seed: int | None,
    inputs: Mapping[str, str],
    candidate: Candidate,
) -> LogEntry:
    """Turn a published record into a log entry, scored by the objective.

    ``inputs`` are the digests taken when the candidate was submitted. A row
    whose worker read other bytes is refused, never scored as those inputs.
    """
    status, metrics, score, exact, detail = "crash", None, None, None, None
    moved = sorted(
        {
            path
            for path, digest in read_inputs(candidate, record)
            if inputs.get(file_key(path), digest) != digest
        }
    )
    if moved:
        detail = f"refused: inputs changed during the run: {', '.join(moved)}"
    elif record["status"] == "timeout":
        status, detail = "timeout_no_result", record["issues"][0]["message"]
    elif record["status"] != "completed":
        detail = _first_issue(record)
    else:
        try:
            result = project.objective.evaluate(record)
        except ValueError as error:
            status, detail = "validation_error", f"Objective evaluation failed: {error}"
        else:
            status = "success" if result.status == "feasible" else "infeasible"
            metrics = {k: float(v) for k, v in result.all_metrics.items()}
            score, exact = float(result.score), str(result.score)
            if result.violated_constraints:
                detail = "violated: " + ", ".join(result.violated_constraints)
    return LogEntry(
        exp_id=exp_id,
        params=hypothesis.params,
        params_hash=hypothesis.params_hash,
        status=status,
        metrics=metrics,
        objective_score=score,
        error_detail=detail,
        execution_time_s=record["duration"],
        seed=seed,
        timestamp=now_iso(),
        exact_score=exact,
        inputs=dict(inputs),
    )


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def init_project(
    base_model: Path, output: Path, *, question: str | None = None
) -> Path:
    """Create a template project around a model whose ``vars`` are its parameters.

    Each top-level ``vars`` value that is a number or single-line text becomes a
    parameter that takes only its written value: an int or a float with that
    value as both bounds, or an enum of that text. Widen them in
    ``hypothesis_template.yml``. The objective maximizes the model's
    maximum-scale question, which must be the only one unless ``question``
    names it. ``config.yml`` holds the proposal seed, 1.
    """
    base_model, output = Path(base_model), Path(output)
    if not base_model.is_file():
        raise ValueError(f"Base model does not exist: {base_model}")
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Output directory is not empty: {output}")
    model, defined = _read_base(base_model)
    params = {
        name: spec
        for name, value in defined.items()
        if (spec := _parameter(value)) is not None
    }
    scales = [
        name for name, kind in _question_types(model).items() if kind == "max_scale"
    ]
    if question is None:
        if len(scales) != 1:
            raise ValueError(
                "Name the question to maximize with --question; "
                f"max_scale questions: {', '.join(scales) or 'none'}"
            )
        question = scales[0]
    elif question not in scales:
        raise ValueError(
            f"{question!r} is not a max_scale question of the model; "
            f"max_scale questions: {', '.join(scales) or 'none'}"
        )
    objective = {
        "direction": "maximize",
        "primary_metric": question,
        "metrics": {question: {"reading": "max_scale", "question": question}},
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "base_model.yml").write_bytes(base_model.read_bytes())
    (output / "program.md").write_text(_PROGRAM_MD, encoding="utf-8")
    (output / "objective.yml").write_text(write_yaml(objective), encoding="utf-8")
    (output / "hypothesis_template.yml").write_text(
        write_yaml({"params": params}), encoding="utf-8"
    )
    (output / "config.yml").write_text("seed: 1\n", encoding="utf-8")
    return output


def _parameter(value: object) -> dict | None:
    """The template entry for a written ``vars`` value that can be a parameter."""
    if is_number(value):
        kind = "int" if type(value) is int else "float"
        return {"type": kind, "range": [value, value], "default": value}
    if isinstance(value, str) and "\n" not in value:
        return {"type": "enum", "values": [value], "default": value}
    return None
