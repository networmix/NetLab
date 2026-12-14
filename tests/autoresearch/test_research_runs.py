"""Research runs and sweeps on model documents, scored from published records."""

from __future__ import annotations

import json
import os
import re
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Any, cast

import pytest
import yaml
from netlab_model import Model, build_model, model_document, write_model
from netlab_topogen import Step

from netlab import ModelJob, read_run, run
from netlab.autoresearch.backend import LLMBackend, SeededMockBackend
from netlab.autoresearch.candidate import Candidate
from netlab.autoresearch.experiment_log import ExperimentLog, LogEntry
from netlab.autoresearch.hypothesis import Hypothesis, HypothesisTemplate
from netlab.autoresearch.objective import ObjectiveFunction
from netlab.autoresearch.project import (
    Project,
    candidate_inputs,
    check_reuse,
    default_params,
    init_project,
    load_project,
    make_candidate,
)
from netlab.autoresearch.prompt import (
    REFLECTION_SYSTEM_PROMPT,
    ParseError,
    parse_hypothesis_response,
)
from netlab.autoresearch.runner import AutoResearchRunner, RunConfig
from netlab.autoresearch.sweep import run_sweep
from netlab.cli import main
from netlab.jobs import _publish, _record
from netlab.results import Batch
from tests.autoresearch.toy import STEPS, two_paths_model

MODELS = Path(__file__).parents[1] / "data/models"

# Maximize A's scale while priced power stays at or below 40 W.
SCALE_A_UNDER_40W = {
    "direction": "maximize",
    "primary_metric": "transit_scale",
    "metrics": {
        "transit_scale": {"reading": "max_scale", "question": "transit_scale"},
        "power": {"reading": "power"},
    },
    "constraints": [{"metric": "power", "operator": "<=", "value": 40}],
}


def _int(low: int, high: int, default: int) -> dict:
    return {"type": "int", "range": [low, high], "default": default}


def _toy_project(
    root: Path,
    *,
    a_links: dict | None = None,
    b_links: dict | None = None,
    generator: str = "tests.autoresearch.toy:two_paths",
    steps: str | None = None,
    objective: dict | None = None,
    seed: int | None = 3,
) -> Path:
    root.mkdir(parents=True)
    (root / "program.md").write_text("Find the best toy.\n", encoding="utf-8")
    template = {
        "params": {
            "a_links": a_links or _int(0, 4, 1),
            "b_links": b_links or _int(1, 3, 1),
        }
    }
    (root / "hypothesis_template.yml").write_text(yaml.safe_dump(template), "utf-8")
    (root / "objective.yml").write_text(
        yaml.safe_dump(objective or SCALE_A_UNDER_40W), "utf-8"
    )
    config = {
        "generator": generator,
        **({"steps": steps} if steps else {}),
        **({"seed": seed} if seed is not None else {}),
    }
    (root / "config.yml").write_text(yaml.safe_dump(config), "utf-8")
    return root


class Scripted(LLMBackend):
    """Answer hypothesis requests in order and reflection requests with a note."""

    def __init__(self, proposals: list[dict]) -> None:
        self._proposals = list(proposals)
        self.prompts: list[str] = []

    def generate(self, prompt: str, system: str = "") -> str:
        if system == REFLECTION_SYSTEM_PROMPT:
            return "STRATEGY:\nkeep going\n"
        self.prompts.append(prompt)
        return yaml.safe_dump({"params": self._proposals.pop(0)})


class Recording(SeededMockBackend):
    """The seeded mock, keeping the hypothesis prompts it is given."""

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def generate(self, project: Project, prompt: str, system: str = "") -> str:
        if system != REFLECTION_SYSTEM_PROMPT:
            self.prompts.append(prompt)
        return super().generate(project, prompt, system)


def _run(
    project: Path, backend: LLMBackend | SeededMockBackend, count: int, **settings
) -> AutoResearchRunner:
    """Run the project as read now."""
    runner = AutoResearchRunner(
        RunConfig(
            load_project(project), backend, max_experiments=count, workers=1, **settings
        )
    )
    runner.run()
    return runner


def _outcomes(project: Path) -> list[tuple]:
    return [
        (e.exp_id, e.params, e.status, e.objective_score, e.error_detail)
        for e in ExperimentLog(project).load()
    ]


# Mock scores on the square mesh and the mini DC-BB.

FIXTURES = [
    # Square mesh: the largest scale is min(thin, 2) (one unit per pair on
    # direct links of capacity thin or 2).
    (
        "square_mesh.yaml",
        "thin",
        [0.5, 1, 2, 3],
        lambda v: min(Fraction(str(v)), 2),
    ),
    # Mini DC-BB: two planes of 100 + path_b each way against 100 offered.
    (
        "mini_dcbb.yaml",
        "path_b",
        [0, 50, 100],
        lambda v: Fraction(2 * (100 + v), 100),
    ),
]


@pytest.mark.slow
@pytest.mark.timeout(300)
@pytest.mark.parametrize(("fixture", "name", "values", "expected"), FIXTURES)
def test_mock_scores_are_hand_derived_and_repeat(
    tmp_path, fixture, name, values, expected
):
    logs = []
    for copy in ("first", "second"):
        project = tmp_path / copy
        main(["autoresearch", "init", str(MODELS / fixture), "--output", str(project)])
        template = {
            "params": {name: {"type": "enum", "values": values, "default": values[1]}}
        }
        (project / "hypothesis_template.yml").write_text(
            yaml.safe_dump(template), "utf-8"
        )
        main(
            [
                "autoresearch",
                "run",
                str(project),
                "--max-experiments",
                "6",
                "--workers",
                "1",
                "--timeout",
                "60",
            ]
        )
        entries = ExperimentLog(project).load()
        assert len(entries) == 6
        for entry in entries:
            assert entry.status in ("success", "cached"), entry
            assert entry.objective_score == float(expected(entry.params[name]))
        assert {e.status for e in entries} == {"success", "cached"}
        best = yaml.safe_load((project / "best_hypothesis.yml").read_text("utf-8"))
        top = max(e.objective_score for e in entries)
        first_top = next(e for e in entries if e.objective_score == top)
        assert (best["exp_id"], best["objective_score"]) == (first_top.exp_id, top)
        logs.append(
            [(e.exp_id, e.params, e.status, e.objective_score) for e in entries]
        )
    assert logs[0] == logs[1]


# The named question under a power limit.


@pytest.mark.slow
@pytest.mark.timeout(300)
def test_scale_of_a_under_a_power_limit_while_the_model_also_asks_b(tmp_path):
    project = _toy_project(tmp_path / "toy")
    proposals = [
        {"a_links": a, "b_links": b}
        for a, b in ((1, 3), (2, 2), (3, 1), (4, 1), (0, 1))
    ]
    _run(project, Scripted(proposals), 5)
    assert _outcomes(project) == [
        ("exp_001", proposals[0], "success", 1.0, None),
        ("exp_002", proposals[1], "success", 2.0, None),
        ("exp_003", proposals[2], "success", 3.0, None),
        ("exp_004", proposals[3], "infeasible", 4.0, "violated: power_<=_40"),
        (
            "exp_005",
            proposals[4],
            "validation_error",
            None,
            "Objective evaluation failed: Metric 'transit_scale': question 'transit_scale' has no feasible scale",
        ),
    ]
    entries = ExperimentLog(project).load()
    assert [e.metrics for e in entries[:4]] == [
        {"transit_scale": 1.0, "power": 40.0},
        {"transit_scale": 2.0, "power": 40.0},
        {"transit_scale": 3.0, "power": 40.0},
        {"transit_scale": 4.0, "power": 50.0},
    ]
    best = yaml.safe_load((project / "best_hypothesis.yml").read_text("utf-8"))
    assert (best["exp_id"], best["params"]) == ("exp_003", {"a_links": 3, "b_links": 1})
    result = read_run(project / "results/exp_001.run.json")
    assert tuple(result) == ("backup_scale", "transit_scale")
    assert result.coordinates == {"a_links": 1, "b_links": 3}


# Resume proposes what an uninterrupted run proposes.


@pytest.mark.slow
@pytest.mark.timeout(300)
def test_resume_gives_the_same_next_candidate(tmp_path):
    straight = _toy_project(tmp_path / "straight", a_links=_int(1, 4, 1))
    resumed = _toy_project(tmp_path / "resumed", a_links=_int(1, 4, 1))

    _run(straight, SeededMockBackend(), 5, reflection_interval=2)
    _run(resumed, SeededMockBackend(), 3, reflection_interval=2)
    _run(resumed, SeededMockBackend(), 2, reflection_interval=2)

    def sequence(project: Path) -> list[tuple]:
        return [
            (e.exp_id, e.params, e.status, e.objective_score)
            for e in ExperimentLog(project).load()
        ]

    assert sequence(straight) == sequence(resumed)
    memory = (straight / "memory/strategy.md").read_text("utf-8")
    assert memory.startswith("Mock note")
    assert (resumed / "memory/strategy.md").read_text("utf-8") == memory
    following = [Recording(), Recording()]
    _run(straight, following[0], 1, reflection_interval=2)
    _run(resumed, following[1], 1, reflection_interval=2)
    assert following[0].prompts == following[1].prompts
    assert "Mock note" in following[0].prompts[0]
    assert sequence(straight)[-1] == sequence(resumed)[-1]


def test_mock_answers_depend_only_on_seed_and_prompt(tmp_path):
    project = load_project(_toy_project(tmp_path / "toy", seed=1))
    first, second = SeededMockBackend(), SeededMockBackend()
    first.generate(project, "other prompt", "s")
    assert first.generate(project, "p", "s") == second.generate(project, "p", "s")
    answers = {first.generate(project, f"p{i}", "s") for i in range(20)}
    assert len(answers) > 1
    other = load_project(_toy_project(tmp_path / "other", seed=2))
    assert {first.generate(other, f"p{i}", "s") for i in range(20)} != answers
    free = load_project(_toy_project(tmp_path / "free", a_links={"type": "int"}))
    unseeded = load_project(_toy_project(tmp_path / "unseeded", seed=None))
    for loaded, message in [
        (free, "parameter a_links needs a range"),
        (unseeded, r"unseeded/config.yml needs a seed"),
    ]:
        with pytest.raises(ValueError, match=message):
            first.generate(loaded, "p")
        # A run refuses it before it starts its log.
        with pytest.raises(ValueError, match=message):
            AutoResearchRunner(RunConfig(loaded, first, workers=1))
        assert not (loaded.directory / "experiment_log.jsonl").exists()


def test_the_proposal_seed_is_read_from_the_project(tmp_path):
    project = _toy_project(tmp_path / "toy")
    assert load_project(project).seed == 3
    config = project / "config.yml"
    for text, message in [
        ("seed: '3'\n", "config.yml seed must be an integer"),
        ("seed: true\n", "config.yml seed must be an integer"),
        ("seed: 3\nseed: 4\n", "duplicate YAML key 'seed'"),
        ("false\n", "document must be a map"),
        ("seeds: 3\n", "config.yml has unknown keys: seeds"),
    ]:
        config.write_text(text, "utf-8")
        with pytest.raises(ValueError, match=message) as error:
            load_project(project)
        assert str(config) in str(error.value)


@pytest.mark.parametrize("columns", ["60", "80"])
def test_the_cli_has_no_structural_analysis(capsys, monkeypatch, columns):
    """The help texts as words, wherever the terminal width breaks their lines."""
    monkeypatch.setenv("COLUMNS", columns)
    with pytest.raises(SystemExit):
        main(["autoresearch", "structural-analysis"])
    assert "invalid choice: 'structural-analysis'" in capsys.readouterr().err
    for args, text in (
        (["--help"], "autoresearch Search model variants"),
        (
            ["autoresearch", "--help"],
            "Propose, run and score model variants or sweep template parameters.",
        ),
    ):
        with pytest.raises(SystemExit) as stop:
            main(args)
        assert stop.value.code == 0
        shown = capsys.readouterr().out
        assert " ".join(text.split()) in " ".join(shown.split())
        assert "layout" not in shown


def test_the_cli_takes_no_seed(tmp_path, capsys):
    project = _toy_project(tmp_path / "toy")
    with pytest.raises(SystemExit):
        main(["autoresearch", "run", str(project), "--seed", "7"])
    assert "unrecognized arguments: --seed 7" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("text", "message", "place"),
    [
        ("generator: false\n", "config generator must be written module:attr", "1:12"),
        ("generator: tests.autoresearch.toy:TE\n", "must name a function", "1:12"),
        ("generator: tests.autoresearch.toy:none\n", "cannot be loaded", "1:12"),
        (
            "generator: tests.autoresearch.toy:two_paths\nsteps: false\n",
            "config steps must be written module:attribute",
            "2:8",
        ),
        (
            "generator: tests.autoresearch.toy:two_paths\n"
            "steps: tests.autoresearch.toy:TE\n",
            "config steps must name a mapping of TopoGen steps",
            "2:8",
        ),
        ("seed: 1\nsteps: false\n", "config steps needs a config generator", "2:8"),
        # A module is named in full: no empty and no relative name.
        ("generator: ':two_paths'\n", "config generator must be written", "1:12"),
        ("generator: '.toy:two_paths'\n", "config generator must be written", "1:12"),
        ("generator: 'tests.autoresearch.toy:'\n", "must be written", "1:12"),
        ("generator: sys:exit\n", "config generator has no source file", "1:12"),
        (
            "generator: tests.autoresearch.toy:two_paths\nsteps: ':STEPS'\n",
            "config steps must be written module:attribute",
            "2:8",
        ),
        (
            "generator: tests.autoresearch.toy:two_paths\nsteps: '.toy:STEPS'\n",
            "config steps must be written module:attribute",
            "2:8",
        ),
    ],
)
def test_config_references_are_refused_at_their_place(tmp_path, text, message, place):
    project = _toy_project(tmp_path / "toy")
    config = project / "config.yml"
    config.write_text(text, "utf-8")
    with pytest.raises(ValueError, match=message) as error:
        load_project(project)
    assert f"{config}:{place}" in str(error.value)


def test_a_relative_generator_is_refused_by_the_cli(tmp_path, capsys):
    project = _toy_project(tmp_path / "toy")
    config = project / "config.yml"
    config.write_text("generator: '.toy:two_paths'\nseed: 3\n", "utf-8")
    with pytest.raises(SystemExit) as stop:
        main(["autoresearch", "run", str(project), "--max-experiments", "0"])
    assert stop.value.code == 1
    assert capsys.readouterr().err == (
        "Project validation failed: config generator must be written "
        f"module:attribute ({config}:1:12)\n"
    )


def test_a_reading_that_is_not_text_is_refused_by_the_cli(tmp_path, capsys):
    project = _toy_project(tmp_path / "toy")
    objective = project / "objective.yml"
    objective.write_text(
        "direction: maximize\nprimary_metric: q\nmetrics:\n  q: {reading: [power]}\n"
    )
    with pytest.raises(SystemExit) as stop:
        main(["autoresearch", "run", str(project), "--max-experiments", "0"])
    assert stop.value.code == 1
    assert f"metric 'q': reading must be text ({objective}:4:16)" in (
        capsys.readouterr().err
    )


@pytest.mark.slow
@pytest.mark.timeout(300)
def test_a_run_proposes_with_and_logs_its_own_projects_seed(tmp_path):
    """The mock holds no project: each proposal reads the run's project seed."""

    def toy(name: str, seed: int) -> Path:
        return _toy_project(tmp_path / name, a_links=_int(1, 10, 1), seed=seed)

    def seeds_and_params(directory: Path) -> list[tuple]:
        return [(e.seed, e.params) for e in ExperimentLog(directory).load()]

    seven, eleven = toy("seven", 7), toy("eleven", 11)
    _run(seven, SeededMockBackend(), 1)
    _run(eleven, SeededMockBackend(), 1)
    ((_, params_7),) = seeds_and_params(seven)
    assert seeds_and_params(eleven) != [(11, params_7)]
    # Another mock given after the runner was made, carrying an attribute
    # naming the seed-7 project: the run still proposes with its own seed.
    swapped = toy("swapped", 11)
    config = RunConfig(
        load_project(swapped), SeededMockBackend(), max_experiments=1, workers=1
    )
    runner = AutoResearchRunner(config)
    other = SeededMockBackend()
    other.project = load_project(seven)  # read by nothing
    config.backend = other
    runner.run()
    assert seeds_and_params(swapped) == seeds_and_params(eleven)
    # No value sets the seed apart from the config it is read from.
    replaced = load_project(toy("replaced", 11))
    with pytest.raises(TypeError, match="seed"):
        replace(replaced, seed=7)
    # A project carrying another config is another identity: neither log is
    # continued under the other's seed.
    carried = replace(replaced, config=MappingProxyType({**replaced.config, "seed": 7}))
    AutoResearchRunner(
        RunConfig(carried, SeededMockBackend(), max_experiments=1, workers=1)
    ).run()
    assert seeds_and_params(replaced.directory) == [(7, params_7)]
    log = replaced.directory / "experiment_log.jsonl"
    before = log.read_bytes()
    with pytest.raises(ValueError, match="files or settings changed"):
        _run(replaced.directory, SeededMockBackend(), 1)
    assert log.read_bytes() == before
    on_eleven = load_project(eleven)
    on_eleven = replace(
        on_eleven, config=MappingProxyType({**on_eleven.config, "seed": 7})
    )
    log = eleven / "experiment_log.jsonl"
    before = log.read_bytes()
    with pytest.raises(ValueError, match="files or settings changed"):
        AutoResearchRunner(RunConfig(on_eleven, SeededMockBackend(), workers=1))
    assert log.read_bytes() == before


@pytest.mark.slow
@pytest.mark.timeout(300)
def test_a_project_loaded_by_a_relative_path_stays_where_it_was_loaded(
    tmp_path, monkeypatch
):
    """The directory is absolute from the load on: a later cwd moves nothing."""
    a = _toy_project(tmp_path / "A" / "toy", seed=7)
    b = _toy_project(tmp_path / "B" / "toy", seed=11)
    monkeypatch.chdir(a.parent)
    project = load_project(Path("toy"))
    assert project.directory == a and project.directory.is_absolute()
    config = RunConfig(
        project,
        Answers(["params: {a_links: 1, b_links: 1}"]),
        max_experiments=1,
        workers=1,
    )
    monkeypatch.chdir(b.parent)
    files = {path: path.read_bytes() for path in b.rglob("*") if path.is_file()}
    AutoResearchRunner(config).run()
    assert {path: path.read_bytes() for path in b.rglob("*") if path.is_file()} == (
        files
    )
    ((seed, params),) = [(e.seed, e.params) for e in ExperimentLog(a).load()]
    assert (seed, params) == (7, {"a_links": 1, "b_links": 1})
    assert (a / "best_hypothesis.yml").is_file()
    _run(a, Answers([]), 0)


def test_text_written_by_init_and_the_mock_reads_back_as_text(tmp_path):
    """A question and a vars value written '4e1' stay text through a project."""
    model = tmp_path / "text.yml"
    model.write_text(
        _TWO_NODES.replace("CAPACITY", "capacity: $cap")
        .replace("cap: 1", "cap: 1, mode: '4e1'")
        .replace("questions: {q:", "questions: {'4e1':"),
        "utf-8",
    )
    project = load_project(init_project(model, tmp_path / "p"))
    assert project.objective.primary_metric == "4e1"
    assert project.template.params["mode"].values == ["4e1"]
    assert default_params(project) == {"cap": 1, "mode": "4e1"}
    proposal = SeededMockBackend().generate(project, "propose")
    assert parse_hypothesis_response(proposal) == {"cap": 1, "mode": "4e1"}
    # The word written bare is still refused: YAML 1.1 reads it as text, 1.2
    # as a number.
    with pytest.raises(ParseError, match="read differently by YAML 1.1 and 1.2"):
        parse_hypothesis_response(proposal.replace('"4e1"', "4e1"))


def test_init_reads_an_integer_var_of_any_size_as_an_integer(tmp_path):
    """No float conversion: a vars integer beyond any float is an int parameter."""
    huge = 10**309
    model = tmp_path / "big.yml"
    model.write_text(
        _TWO_NODES.replace("CAPACITY", "capacity: 1").replace(
            "cap: 1", f"cap: 1, big: {huge}"
        ),
        "utf-8",
    )
    big = load_project(init_project(model, tmp_path / "p")).template.params["big"]
    assert (big.type, big.range, big.default) == ("int", (huge, huge), huge)


@pytest.mark.slow
@pytest.mark.timeout(300)
def test_the_logged_seed_is_the_projects_and_a_split_run_matches(tmp_path):
    straight = _toy_project(tmp_path / "straight", a_links=_int(1, 4, 1), seed=11)
    split = _toy_project(tmp_path / "split", a_links=_int(1, 4, 1), seed=11)
    cli = ["--workers", "1", "--timeout", "60"]
    main(["autoresearch", "run", str(straight), "--max-experiments", "4", *cli])
    main(["autoresearch", "run", str(split), "--max-experiments", "2", *cli])
    main(["autoresearch", "run", str(split), "--max-experiments", "2", *cli])
    entries = ExperimentLog(split).load()
    assert {e.seed for e in entries} == {11}
    assert [(e.exp_id, e.params, e.status) for e in entries] == [
        (e.exp_id, e.params, e.status) for e in ExperimentLog(straight).load()
    ]
    # A changed seed is a changed project: the log is not continued under it.
    (split / "config.yml").write_text(
        (split / "config.yml").read_text("utf-8").replace("11", "12"), "utf-8"
    )
    with pytest.raises(SystemExit):
        main(["autoresearch", "run", str(split), "--max-experiments", "1", *cli])


# A time limit stops a candidate's run with its reason.


@pytest.mark.slow
@pytest.mark.timeout(120)
def test_time_limit_stops_a_candidate_and_the_log_continues(tmp_path):
    project = _toy_project(
        tmp_path / "slow",
        generator="tests.autoresearch.toy:slow_two_paths",
        steps="tests.autoresearch.toy:STEPS",
    )
    # Only b_links 3 sleeps: the default candidate builds at once at startup.
    proposal = {"a_links": 1, "b_links": 3}
    _run(project, Scripted([proposal]), 1, timeout_s=1)
    assert _outcomes(project) == [
        ("exp_001", proposal, "timeout_no_result", None, "Build exceeded its 1 s limit")
    ]
    assert read_run(project / "results/exp_001.run.json").status == "timeout"
    _run(project, Scripted([{"a_links": 2, "b_links": 1}]), 1, timeout_s=1)
    assert [e.exp_id for e in ExperimentLog(project).load()] == ["exp_001", "exp_002"]


# One- and two-parameter sweeps on the two-parameter toy.


_SWEEP_CAPACITY = {"capacity": 10}


def detached_sweep_model(a_links, b_links):
    document = two_paths_model(1, b_links)
    document["network"]["links"]["a0"]["capacity"] = 10 * a_links
    return Candidate(document)


def shared_sweep_model(a_links, b_links):
    document = two_paths_model(1, b_links)
    _SWEEP_CAPACITY["capacity"] = 10 * a_links
    document["vars"] = MappingProxyType(_SWEEP_CAPACITY)
    document["network"]["links"]["a0"]["capacity"] = "$capacity"
    return Candidate(MappingProxyType(document))


def shared_sweep_recipe(a_links, b_links):
    _SWEEP_CAPACITY["capacity"] = 10 * a_links
    recipe = ({"set_capacity": {"options": _SWEEP_CAPACITY}},)
    return Candidate(two_paths_model(1, b_links), recipe)


def _set_sweep_capacity(model, *, options):
    document = model_document(model)
    document["network"]["links"]["a0"]["capacity"] = options["capacity"]
    return build_model(document)


SWEEP_STEPS = {"set_capacity": Step(_set_sweep_capacity, writes=("network.links",))}


@pytest.mark.parametrize(
    "generator", ["detached_sweep_model", "shared_sweep_model", "shared_sweep_recipe"]
)
def test_sweep_keeps_each_generated_candidate(tmp_path, generator):
    from_recipe = generator == "shared_sweep_recipe"
    module = "tests.autoresearch.test_research_runs"
    project = _toy_project(
        tmp_path / "toy",
        a_links=_int(1, 2, 1),
        generator=f"{module}:{generator}",
        steps=f"{module}:SWEEP_STEPS" if from_recipe else None,
    )
    output = tmp_path / "sweep"
    entries = run_sweep(project, output, ["a_links"], workers=1)
    files = [output / "experiment_log.jsonl"]
    for scale, entry in zip((1, 2), entries, strict=True):
        path = output / "results" / f"{entry.exp_id}.run.json"
        files.append(path)
        solved = read_run(path)
        assert solved.model is not None
        assert solved.coordinates == entry.params == {"a_links": scale, "b_links": 1}
        capacity = 10 * scale
        link = int(solved.model.links.rows(("a0",))[0])
        assert solved.model.links.column("capacity").value_at(link) == capacity
        if from_recipe:
            written = json.dumps(
                [{"set_capacity": {"options": {"capacity": capacity}}}]
            )
            assert solved.build is not None
            (step,) = solved.build["steps"]
            assert step["parameters"] == {"options": {"capacity": capacity}}
            assert (
                entry.inputs["recipe"]
                == "sha256:" + sha256(written.encode()).hexdigest()
            )
        else:
            written = write_model(solved.model)
            assert (
                entry.inputs["model document"]
                == "sha256:" + sha256(written.encode()).hexdigest()
            )
        assert solved["transit_scale"].cases[0].scale == scale
        assert (entry.status, entry.exact_score) == ("success", str(scale))
    saved = [path.read_bytes() for path in files]
    assert run_sweep(project, output, ["a_links"], workers=1) == entries
    assert [path.read_bytes() for path in files] == saved


@pytest.mark.slow
@pytest.mark.timeout(300)
def test_one_side_and_cross_side_sweeps(tmp_path):
    project = _toy_project(tmp_path / "toy", a_links=_int(1, 3, 1))
    one = run_sweep(project, tmp_path / "one", ["a_links"], workers=1, processes=2)
    assert [(e.exp_id, e.params, e.status, e.objective_score) for e in one] == [
        ("point_001", {"a_links": 1, "b_links": 1}, "success", 1.0),
        ("point_002", {"a_links": 2, "b_links": 1}, "success", 2.0),
        ("point_003", {"a_links": 3, "b_links": 1}, "success", 3.0),
    ]
    cross = run_sweep(
        project, tmp_path / "cross", ["a_links", "b_links"], workers=1, processes=2
    )
    expected = []
    for a in (1, 2, 3):
        for b in (1, 2, 3):
            # Power is 10 W per link end pair: 10 * (a + b).
            status = "success" if 10 * (a + b) <= 40 else "infeasible"
            expected.append(({"a_links": a, "b_links": b}, status, float(a)))
    assert [(e.params, e.status, e.objective_score) for e in cross] == expected
    lines = (tmp_path / "cross/experiment_log.jsonl").read_text("utf-8")
    again = run_sweep(project, tmp_path / "cross", ["a_links", "b_links"], workers=1)
    assert again == cross
    assert (tmp_path / "cross/experiment_log.jsonl").read_text("utf-8") == lines


def test_sweep_retries_only_unscored_points(tmp_path, monkeypatch):
    from netlab.autoresearch import sweep

    project = _toy_project(tmp_path / "toy", a_links=_int(1, 2, 1))
    output = tmp_path / "out"
    calls: list[list[str]] = []
    real = sweep.run_candidates

    def fake(project_, rows, results_dir, **settings):
        calls.append([row for row, _, _ in rows])
        status = "timeout" if len(calls) == 1 else "failed"
        successful = [item for item in rows if item[0] == "point_001"]
        batch = (
            real(project_, successful, results_dir, **settings) if successful else None
        )
        results = {} if batch is None else dict(batch)
        planned = () if batch is None else batch.plan
        ((row, parameters, candidate),) = [
            item for item in rows if item[0] == "point_002"
        ]
        job = ModelJob(
            row,
            candidate.model,
            results_dir / f"{row}.run.json",
            coordinates=parameters,
            workers=1,
        )
        record = _record(job, status, duration=0.1)
        record["issues"] = [{"rule": status, "message": f"{status} here"}]
        results[row] = _publish(job, record)
        return Batch(results, (*planned, job))

    monkeypatch.setattr(sweep, "run_candidates", fake)
    first = run_sweep(project, output, ["a_links"])
    assert [e.status for e in first] == ["success", "timeout_no_result"]
    second = run_sweep(project, output, ["a_links"])
    assert calls == [["point_001", "point_002"], ["point_002"]]
    assert [(e.status, e.error_detail) for e in second] == [
        ("success", None),
        ("crash", "failed: failed here"),
    ]


def test_sweep_with_one_value_runs_one_point(tmp_path):
    project = _toy_project(
        tmp_path / "toy", a_links={"type": "enum", "values": [2], "default": 2}
    )
    (entry,) = run_sweep(project, tmp_path / "one", ["a_links"], workers=1)
    assert (entry.params, entry.objective_score) == ({"a_links": 2, "b_links": 1}, 2.0)


def test_sweep_compares_the_written_power_limit_exactly(tmp_path):
    project = _toy_project(tmp_path / "toy", a_links=_int(3, 3, 3))
    objective = project / "objective.yml"
    config = objective.read_text(encoding="utf-8")
    objective.write_text(
        config.replace("value: 40", "value: 39.9999999999999999"), encoding="utf-8"
    )
    (over,) = run_sweep(project, tmp_path / "over", ["a_links"], workers=1)
    # Three transit links and one backup link use two 5 W optics each.
    assert (over.status, over.exact_score, over.error_detail) == (
        "infeasible",
        "3",
        "violated: power_<=_39.9999999999999999",
    )
    assert over.metrics == {"transit_scale": 3.0, "power": 40.0}
    objective.write_text(config, encoding="utf-8")
    (at_limit,) = run_sweep(project, tmp_path / "limit", ["a_links"], workers=1)
    assert (at_limit.status, at_limit.exact_score, at_limit.metrics) == (
        "success",
        "3",
        over.metrics,
    )


def test_sweep_logs_the_score_returned_by_the_objective_hook(tmp_path, monkeypatch):
    project = _toy_project(tmp_path / "toy", a_links=_int(2, 2, 2))
    evaluate = ObjectiveFunction.evaluate

    def adjusted(self, result):
        baseline = evaluate(self, result)
        assert baseline.score == 2
        return replace(baseline, score=baseline.score + Fraction(1, 3))

    monkeypatch.setattr(ObjectiveFunction, "evaluate", adjusted)
    (entry,) = run_sweep(project, tmp_path / "sweep", ["a_links"], workers=1)
    assert (entry.status, entry.exact_score) == ("success", "7/3")
    assert entry.metrics == {"transit_scale": 2.0, "power": 30.0}


def test_zero_experiments_complete_with_an_empty_log(tmp_path):
    project = _toy_project(tmp_path / "toy")
    runner = _run(project, Scripted([]), 0)
    assert runner.status == "completed"
    assert ExperimentLog(project).load() == []
    assert not (project / "results").exists()


# Refusals before any candidate runs.


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (
            {
                "objective": {
                    **SCALE_A_UNDER_40W,
                    "metrics": {
                        "transit_scale": {
                            "reading": "max_scale",
                            "question": "scale_c",
                        },
                        "power": {"reading": "power"},
                    },
                }
            },
            "'scale_c' names no record",
        ),
        (
            {
                "objective": {
                    "direction": "maximize",
                    "primary_metric": "x",
                    "metrics": {
                        "x": {"reading": "bandwidth_area", "question": "transit_scale"}
                    },
                }
            },
            "'transit_scale' is a max_scale question; the objective reads a placement answer",
        ),
        (
            {"generator": "tests.autoresearch.toy:slow_two_paths"},
            "The candidate has a recipe but the project names no steps",
        ),
        ({"generator": "tests.autoresearch.toy:missing"}, "cannot be loaded"),
        (
            {"generator": "tests.autoresearch.toy:two_paths_model"},
            "returned dict, not a Candidate",
        ),
        (
            {"a_links": {"type": "int", "range": [0, 4]}},
            "Parameters without a default: a_links",
        ),
    ],
)
def test_projects_that_cannot_be_scored_are_refused_before_running(
    tmp_path, change, message
):
    project = _toy_project(tmp_path / "toy", **change)
    with pytest.raises(ValueError, match=message):
        AutoResearchRunner(RunConfig(load_project(project), Scripted([])))
    with pytest.raises(ValueError, match=message):
        run_sweep(project, tmp_path / "sweep", ["b_links"])
    assert not (project / "results").exists()
    assert not (tmp_path / "sweep/results").exists()


@pytest.mark.parametrize(
    ("params", "message"),
    [
        (["c_links"], "'c_links' is not a template parameter"),
        (["a_links", "a_links"], "two different parameters"),
        ([], "one parameter or two"),
        (["x"], "a sweep needs enum values or an int range; give enum values"),
    ],
)
def test_sweep_parameters_must_be_enumerable(tmp_path, params, message):
    project = _toy_project(tmp_path / "toy")
    template = yaml.safe_load((project / "hypothesis_template.yml").read_text("utf-8"))
    template["params"]["x"] = {"type": "float", "range": [0, 1], "default": 0.5}
    (project / "hypothesis_template.yml").write_text(yaml.safe_dump(template), "utf-8")
    (project / "config.yml").write_text(
        yaml.safe_dump({"generator": "tests.autoresearch.test_research_runs:with_x"}),
        "utf-8",
    )
    with pytest.raises(ValueError, match=message):
        run_sweep(project, tmp_path / "sweep", params)


def with_x(a_links: int, b_links: int, x: float):
    from tests.autoresearch.toy import two_paths

    return two_paths(a_links, b_links)


def test_resume_refuses_changed_inputs(tmp_path):
    project = _toy_project(tmp_path / "toy")
    _run(project, Scripted([]), 0)
    (project / "program.md").write_text("Another goal.\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Research project files or settings changed"):
        AutoResearchRunner(RunConfig(load_project(project), Scripted([])))


# Project creation.


def test_init_names_the_only_max_scale_question(tmp_path):
    project = init_project(MODELS / "mini_dcbb.yaml", tmp_path / "p")
    objective = yaml.safe_load((project / "objective.yml").read_text("utf-8"))
    assert objective == {
        "direction": "maximize",
        "primary_metric": "scale",
        "metrics": {"scale": {"reading": "max_scale", "question": "scale"}},
    }
    # A vars value becomes a parameter that takes only its written value.
    template = yaml.safe_load((project / "hypothesis_template.yml").read_text("utf-8"))
    assert template == {
        "params": {"path_b": {"type": "int", "range": [50, 50], "default": 50}}
    }
    assert (project / "config.yml").read_text("utf-8") == "seed: 1\n"
    assert (project / "base_model.yml").read_bytes() == (
        MODELS / "mini_dcbb.yaml"
    ).read_bytes()


_TWO_NODES = """\
units: {resolution: 1}
vars: {cap: 1}
network:
  nodes: {A: {}, B: {}}
  links: {ab: {ends: [A, B], CAPACITY}}
domains:
  net:
    nodes: "**"
    forwarding: {routing: centralized_te, admission: controlled, source_allocation: optimized}
demands: {d: {source: A, destination: B, rate: 1}}
questions: {q: {type: max_scale, resolution: 0.01, demands: d}}
"""


@pytest.mark.parametrize(
    ("capacity", "message", "place"),
    [
        # The model reader refuses both; a research base model is read by it.
        ("capacity: 012", "read differently by YAML 1.1 and 1.2", "5:40"),
        ("capacity: 3, capacity: $cap", "duplicate YAML key 'capacity'", "5:53"),
    ],
)
def test_a_base_model_is_read_by_the_model_reader(tmp_path, capacity, message, place):
    model = tmp_path / "model.yml"
    model.write_text(_TWO_NODES.replace("CAPACITY", capacity), "utf-8")
    with pytest.raises(ValueError, match=message) as error:
        init_project(model, tmp_path / "refused")
    assert f"{model}:{place}" in str(error.value)
    assert not (tmp_path / "refused").exists()
    model.write_text(_TWO_NODES.replace("CAPACITY", "capacity: $cap"), "utf-8")
    project = init_project(model, tmp_path / "p")
    base = project / "base_model.yml"
    base.write_text(_TWO_NODES.replace("CAPACITY", capacity), "utf-8")
    with pytest.raises(ValueError, match=message) as error:
        load_project(project)
    assert f"{base}:{place}" in str(error.value)


def test_a_parameter_sets_its_vars_value_with_its_type(tmp_path):
    model = tmp_path / "model.yml"
    model.write_text(
        _TWO_NODES.replace("CAPACITY", "capacity: $cap").replace(
            "vars: {cap: 1}",
            "vars: {cap: 1, ratio: 0.5, mode: 'on', flag: true, list: [1]}",
        ),
        "utf-8",
    )
    project = init_project(model, tmp_path / "p")
    template = yaml.safe_load((project / "hypothesis_template.yml").read_text("utf-8"))
    assert template == {
        "params": {
            "cap": {"type": "int", "range": [1, 1], "default": 1},
            "ratio": {"type": "float", "range": [0.5, 0.5], "default": 0.5},
            "mode": {"type": "enum", "values": ["on"], "default": "on"},
        }
    }
    template["params"]["cap"]["range"] = [1, 9]
    template["params"]["mode"]["values"] = ["on", "off"]
    (project / "hypothesis_template.yml").write_text(yaml.safe_dump(template), "utf-8")
    loaded = load_project(project)
    candidate = make_candidate(loaded, {"cap": 7, "ratio": 0.5, "mode": "off"})
    assert isinstance(candidate.model, dict)
    assert candidate.model["vars"] == {
        "cap": 7,
        "ratio": 0.5,
        "mode": "off",
        "flag": True,
        "list": [1],
    }
    # The demand offers 1 over one link: the largest scale is its capacity.
    result = run(build_model(candidate.model), workers=1)
    assert result["q"].cases[0].scale == 7


def test_a_parameter_needs_a_vars_value(tmp_path):
    project = init_project(MODELS / "mini_dcbb.yaml", tmp_path / "p")
    (project / "hypothesis_template.yml").write_text(
        "params:\n"
        "  path_b: {type: int, range: [0, 9], default: 1}\n"
        "  path_c: {type: int, range: [0, 9], default: 1}\n"
    )
    with pytest.raises(
        ValueError,
        match="Template parameters without a definition in the vars .*: path_c",
    ):
        load_project(project)


def test_init_names_the_max_scale_leaf_not_its_group(tmp_path):
    model = MODELS / "question_group.yaml"
    project = init_project(model, tmp_path / "p")
    objective = yaml.safe_load((project / "objective.yml").read_text("utf-8"))
    assert objective == {
        "direction": "maximize",
        "primary_metric": "night/grow",
        "metrics": {"night/grow": {"reading": "max_scale", "question": "night/grow"}},
    }
    refused = tmp_path / "refused"
    with pytest.raises(ValueError, match="ask each question that 'night' holds"):
        init_project(model, refused, question="night")
    assert not refused.exists()


@pytest.mark.parametrize("selector", ["/night/grow", "**/grow"])
def test_search_resolves_selectors_on_the_effective_model(tmp_path, selector):
    source = MODELS / "question_group.yaml"
    with pytest.raises(
        ValueError, match="question address 'night/\\*' must name one row"
    ):
        init_project(source, tmp_path / "ambiguous", question="night/*")
    model = tmp_path / "group.yml"
    model.write_text("vars: {spare: 1}\n" + source.read_text(), encoding="utf-8")
    project = init_project(model, tmp_path / "p", question=selector)
    (entry,) = run_sweep(project, tmp_path / "sweep", ["spare"], workers=1)
    # One 10 Gb/s wire carries a demand of 5 Gb/s.
    assert (entry.status, entry.exact_score) == ("success", "2")
    result = read_run(tmp_path / "sweep/results/point_001.run.json")
    assert result[selector].name == "night/grow"


def test_init_needs_a_question_when_the_model_asks_several(tmp_path):
    model = tmp_path / "toy.yaml"
    model.write_text(yaml.safe_dump(two_paths_model(1, 1)), encoding="utf-8")
    with pytest.raises(
        ValueError, match="max_scale questions: backup_scale, transit_scale"
    ):
        init_project(model, tmp_path / "p")
    with pytest.raises(ValueError, match="'nope' names no record"):
        init_project(model, tmp_path / "p", question="nope")
    project = init_project(model, tmp_path / "p", question="transit_scale")
    objective = yaml.safe_load((project / "objective.yml").read_text("utf-8"))
    assert objective["metrics"] == {
        "transit_scale": {"reading": "max_scale", "question": "transit_scale"}
    }
    with pytest.raises(ValueError, match="Output directory is not empty"):
        init_project(model, project, question="transit_scale")


def test_cli_reports_refusals(tmp_path, capsys):
    with pytest.raises(SystemExit) as stopped:
        main(
            [
                "autoresearch",
                "init",
                str(tmp_path / "none.yaml"),
                "--output",
                str(tmp_path / "p"),
            ]
        )
    assert stopped.value.code == 1
    assert "Base model does not exist" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["autoresearch", "run", str(tmp_path / "missing")])
    assert "Project directory does not exist" in capsys.readouterr().err


# Exact ranking: unequal values that round to one float, and true ties.

CAPEX = {
    "direction": "maximize",
    "primary_metric": "capex",
    "metrics": {"capex": {"reading": "capex"}},
}


@pytest.mark.slow
@pytest.mark.timeout(300)
def test_the_best_is_chosen_on_exact_scores(tmp_path):
    project = _toy_project(
        tmp_path / "toy", generator="tests.autoresearch.toy:costly", objective=CAPEX
    )
    # 3000004, then 3000004.00000000004: both log as 3000004.0.
    _run(project, Scripted([{"a_links": 1, "b_links": 1}]), 1)
    _run(project, Scripted([{"a_links": 2, "b_links": 1}]), 1)
    entries = ExperimentLog(project).load()
    assert [e.objective_score for e in entries] == [3000004.0, 3000004.0]
    assert ExperimentLog(project).best_entry().exp_id == "exp_002"
    best = yaml.safe_load((project / "best_hypothesis.yml").read_text("utf-8"))
    assert best["exp_id"] == "exp_002"
    # A true tie keeps the earlier entry, also after a restart.
    _run(project, Scripted([{"a_links": 2, "b_links": 2}]), 1)
    (project / "best_hypothesis.yml").unlink()
    _run(project, Scripted([]), 0)
    best = yaml.safe_load((project / "best_hypothesis.yml").read_text("utf-8"))
    assert best["exp_id"] == "exp_002"


# Reuse only results whose inputs are unchanged.


def _two_paths_file(path: Path, a_links: int) -> Path:
    path.write_text(yaml.safe_dump(two_paths_model(a_links, 1)), encoding="utf-8")
    return path


@pytest.mark.slow
@pytest.mark.timeout(300)
def test_a_changed_model_file_stops_reuse(tmp_path, monkeypatch):
    model = _two_paths_file(tmp_path / "model.yaml", 1)
    monkeypatch.setenv("TOY_MODEL", str(model))
    project = _toy_project(
        tmp_path / "toy",
        generator="tests.autoresearch.toy:model_file",
        a_links=_int(1, 2, 1),
    )
    _run(project, Scripted([{"a_links": 1, "b_links": 1}]), 1)
    run_sweep(project, tmp_path / "sweep", ["a_links"], workers=1)
    _two_paths_file(model, 2)
    message = f"exp_001 was scored on other inputs: file {model} changed"
    with pytest.raises(ValueError, match=re.escape(message)):
        AutoResearchRunner(RunConfig(load_project(project), Scripted([])))
    message = f"point_001 was scored on other inputs: file {model} changed"
    with pytest.raises(ValueError, match=re.escape(message)):
        run_sweep(project, tmp_path / "sweep", ["a_links"], workers=1)
    # A fresh directory reads the new model.
    fresh = run_sweep(project, tmp_path / "fresh", ["a_links"], workers=1)
    assert [e.objective_score for e in fresh] == [2.0, 2.0]


@pytest.mark.slow
@pytest.mark.timeout(300)
def test_a_changed_recipe_file_stops_reuse(tmp_path, monkeypatch):
    source = _two_paths_file(tmp_path / "source.yaml", 1)
    monkeypatch.setenv("TOY_SOURCE", str(source))
    project = _toy_project(
        tmp_path / "toy",
        generator="tests.autoresearch.toy:recipe_file",
        steps="tests.autoresearch.toy:STEPS",
    )
    _run(project, Scripted([{"a_links": 1, "b_links": 1}]), 1)
    assert ExperimentLog(project).load()[0].objective_score == 1.0
    _run(project, Scripted([]), 0)  # unchanged inputs continue
    _two_paths_file(source, 2)
    message = f"exp_001 was scored on other inputs: file {source} changed"
    with pytest.raises(ValueError, match=re.escape(message)):
        AutoResearchRunner(RunConfig(load_project(project), Scripted([])))


@pytest.mark.slow
@pytest.mark.timeout(300)
@pytest.mark.parametrize(("b_links", "status"), [(1, "success"), (4, "infeasible")])
def test_reordered_routes_stop_a_resumed_run_and_sweep(
    tmp_path, monkeypatch, b_links, status
):
    # The step also reads a file whose path is the word "recipe".
    monkeypatch.chdir(tmp_path)
    Path("recipe").write_text("north south", "utf-8")
    monkeypatch.setenv("TOY_SOURCE", "recipe")
    monkeypatch.setenv("TOY_ROUTES", "north,south")
    project = _toy_project(
        tmp_path / "toy",
        a_links=_int(1, 1, 1),
        b_links=_int(b_links, b_links, b_links),
        generator="tests.autoresearch.toy:routed",
        steps="tests.autoresearch.toy:STEPS",
    )
    _run(project, Scripted([{"a_links": 1, "b_links": b_links}]), 1)
    sweep = tmp_path / "sweep"
    points = run_sweep(project, sweep, ["a_links"], workers=1)
    # Path A has the first route's capacity, 10 for north, against 10 offered;
    # four B links draw 50 W against the 40 W limit.
    (entry,) = ExperimentLog(project).load()
    assert (entry.status, entry.objective_score) == (status, 1.0)
    assert [(e.status, e.objective_score) for e in points] == [(status, 1.0)]
    assert entry.inputs is not None
    assert {"recipe", "file recipe"} <= entry.inputs.keys()
    monkeypatch.setenv("TOY_ROUTES", "south,north")  # would give 2
    message = "_001 was scored on other inputs: recipe changed"
    with pytest.raises(ValueError, match="exp" + message):
        AutoResearchRunner(RunConfig(load_project(project), Scripted([])))
    with pytest.raises(ValueError, match="point" + message):
        run_sweep(project, sweep, ["a_links"], workers=1)


@pytest.mark.slow
@pytest.mark.timeout(300)
@pytest.mark.parametrize(
    ("name", "tail", "message"),
    [
        ("experiment_log.jsonl", b'{"exp_id": "exp_002"', "the last line is not"),
        ("memory/insights.jsonl", b"{truncated\n", "insights.jsonl line 1: "),
        # Valid JSON of another shape is refused before it reaches a prompt.
        (
            "memory/insights.jsonl",
            b'{"id":"i","created_at_exp":1,"updated_at_exp":1,"claim":"avoid",'
            b'"claim":"choose","evidence_for":["exp_001"]}\n',
            "insights.jsonl line 1: field 'claim' is written twice",
        ),
        (
            "memory/insights.jsonl",
            b'{"id":"i","created_at_exp":1,"updated_at_exp":1,"claim":"a",'
            b'"evidence_for":"exp_001"}\n',
            "insights.jsonl line 1: evidence_for must be a list of experiment ids",
        ),
        (
            "memory/dead_ends.jsonl",
            b'{"id":"d","exp_ids":null}\n',
            "dead_ends.jsonl line 1: exp_ids must be a list of experiment ids",
        ),
    ],
)
def test_a_damaged_log_or_notes_file_stops_a_resumed_run(tmp_path, name, tail, message):
    project = _toy_project(tmp_path / "toy")
    _run(project, Scripted([{"a_links": 1, "b_links": 1}]), 1, reflection_interval=1)
    path = project / name
    damaged = (path.read_bytes() if path.exists() else b"") + tail
    path.write_bytes(damaged)
    log = (project / "experiment_log.jsonl").read_bytes()
    backend = Scripted([{"a_links": 2, "b_links": 1}])
    with pytest.raises(ValueError, match=message):
        _run(project, backend, 1, reflection_interval=1)
    assert backend.prompts == []
    assert path.read_bytes() == damaged
    assert (project / "experiment_log.jsonl").read_bytes() == log


@pytest.mark.slow
@pytest.mark.timeout(300)
def test_a_score_written_twice_stops_a_resumed_run(tmp_path):
    project = _toy_project(
        tmp_path / "toy", a_links=_int(1, 2, 1), b_links=_int(1, 1, 1)
    )
    _run(project, Scripted([{"a_links": 1, "b_links": 1}]), 1)
    _run(project, Scripted([{"a_links": 2, "b_links": 1}]), 1)
    assert ExperimentLog(project).best_entry().exp_id == "exp_002"  # pyright: ignore[reportOptionalMemberAccess]
    path, best = project / "experiment_log.jsonl", project / "best_hypothesis.yml"
    text = path.read_text("utf-8")
    assert text.count('"exact_score":"1"') == 1
    # exp_001 scored 1 and exp_002 scored 2; a second score 99 for exp_001
    # would make it the best.
    path.write_text(
        text.replace('"exact_score":"1"', '"exact_score":"1","exact_score":"99"'),
        "utf-8",
    )
    damaged, best_before = path.read_bytes(), best.read_bytes()
    backend = Scripted([{"a_links": 1, "b_links": 1}])
    message = f"{path} line 2: field 'exact_score' is written twice"
    with pytest.raises(ValueError, match=re.escape(message)):
        _run(project, backend, 1)
    assert backend.prompts == []
    assert path.read_bytes() == damaged
    assert best.read_bytes() == best_before


def _first_route(model: Model, *, routes: dict) -> Model:
    document = cast(dict[str, Any], model_document(model))
    document["network"]["links"]["ab"]["capacity"] = next(iter(routes.values()))
    return build_model(document)


def _route_project(tmp_path: Path, routes: dict) -> Project:
    from netlab_topogen import Step

    (tmp_path / "t.yml").write_text("params: {}\n")
    (tmp_path / "o.yml").write_text(
        "direction: maximize\nprimary_metric: q\n"
        "metrics: {q: {reading: max_scale, question: q}}\n"
    )
    model = {
        "network": {
            "nodes": {"A": {}, "B": {}},
            "links": {"ab": {"ends": ["A", "B"], "capacity": 1}},
        }
    }
    return Project(
        tmp_path,
        "choose the first route",
        HypothesisTemplate(tmp_path / "t.yml"),
        ObjectiveFunction(tmp_path / "o.yml"),
        generator=lambda: Candidate(model, ({"choose": dict(routes)},)),
        steps={"choose": Step(_first_route, writes=("network.links",))},
    )


def test_a_reordered_recipe_is_another_input(tmp_path):
    """The step reads the first route: reordering the routes changes the model."""
    from netlab_topogen import run

    routes = {"north": 2, "south": 4}
    project = _route_project(tmp_path, {"routes": routes})
    reordered = _route_project(tmp_path, {"routes": dict(reversed(routes.items()))})
    before = candidate_inputs(project, make_candidate(project, {}))
    after = candidate_inputs(reordered, make_candidate(reordered, {}))
    assert before["recipe"] != after["recipe"]
    assert before["model document"] == after["model document"]
    entry = LogEntry(
        "exp_001",
        {},
        Hypothesis({}, project.template).params_hash,
        "success",
        {"q": 2.0},
        2.0,
        None,
        1.0,
        None,
        "t",
        "2",
        before,
    )
    check_reuse(project, [entry])
    with pytest.raises(ValueError, match="exp_001 was scored on other inputs: recipe"):
        check_reuse(reordered, [entry])
    # The same values scored again on the other order: each entry is compared,
    # not only the first of its values.
    again = replace(entry, exp_id="exp_002", inputs=after)
    with pytest.raises(ValueError, match="exp_002 was scored on other inputs: recipe"):
        check_reuse(project, [entry, again])
    # The model is identified as TopoGen identifies the start it reads, and
    # the two orders build different models.
    for case, capacity in ((project, 2), (reordered, 4)):
        candidate = make_candidate(case, {})
        built, trace = run(
            candidate.recipe, steps=case.steps, start=build_model(candidate.model)
        )
        assert before["model document"] == trace[0]["input_digest"]
        document = model_document(built)
        assert document["network"]["links"]["ab"]["capacity"] == capacity


def test_a_nonportable_recipe_value_is_refused_when_acquired(tmp_path):
    valid = _route_project(tmp_path, {"routes": {"north": 0.5}})
    assert make_candidate(valid, {}).recipe == ({"choose": {"routes": {"north": 0.5}}},)
    project = _route_project(tmp_path, {"routes": {"north": Fraction(1, 2)}})
    message = "Recipe[0]['choose']['routes']['north']: cannot send Fraction to a worker"
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        make_candidate(project, {})


def test_a_candidate_that_cannot_be_rebuilt_names_its_entry(tmp_path):
    project = init_project(MODELS / "mini_dcbb.yaml", tmp_path / "p")
    entry = LogEntry(
        "exp_004",
        {"path_b": "wide"},
        "h",
        "success",
        {"scale": 1.0},
        1.0,
        None,
        1.0,
        1,
        "t",
        "1",
        {"model document": "sha256:0"},
    )
    with pytest.raises(ValueError, match="exp_004 cannot be rebuilt: .*path_b"):
        check_reuse(load_project(project), [entry])


def test_the_log_is_bound_to_the_model_provider_too():
    from netlab.artifacts import package_versions

    assert "netlab-model" in package_versions()


# A reflection that was due is applied before the next proposal.


class Interrupting(SeededMockBackend):
    """The seeded mock, stopping the process inside the first reflection request."""

    def generate(self, project: Project, prompt: str, system: str = "") -> str:
        if system == REFLECTION_SYSTEM_PROMPT:
            raise KeyboardInterrupt
        return super().generate(project, prompt, system)


@pytest.mark.slow
@pytest.mark.timeout(300)
def test_an_interrupted_reflection_is_finished_on_restart(tmp_path):
    straight = _toy_project(tmp_path / "straight", a_links=_int(1, 4, 1))
    resumed = _toy_project(tmp_path / "resumed", a_links=_int(1, 4, 1))

    def mock() -> Recording:
        return Recording()

    reference = mock()
    _run(straight, reference, 7, reflection_interval=1)
    with pytest.raises(KeyboardInterrupt):
        _run(
            resumed,
            Interrupting(),
            3,
            reflection_interval=1,
        )
    assert len(ExperimentLog(resumed).load()) == 1
    (resumed / "best_hypothesis.yml").unlink(missing_ok=True)
    later = [mock(), mock()]
    _run(resumed, later[0], 2, reflection_interval=1)
    _run(resumed, later[1], 4, reflection_interval=1)

    def sequence(project: Path) -> list[tuple]:
        return [
            (e.exp_id, e.params, e.status, e.objective_score)
            for e in ExperimentLog(project).load()
        ]

    assert sequence(resumed) == sequence(straight)
    assert later[0].prompts + later[1].prompts == reference.prompts[1:]
    for name in ("strategy.md", "insights.jsonl", "dead_ends.jsonl"):
        assert (resumed / "memory" / name).read_bytes() == (
            straight / "memory" / name
        ).read_bytes()
    assert (resumed / "best_hypothesis.yml").read_bytes() == (
        straight / "best_hypothesis.yml"
    ).read_bytes()


# The default model is checked as runs build it, recipe included.


def test_a_default_model_built_by_a_recipe_is_checked_before_any_run(tmp_path):
    project = _toy_project(
        tmp_path / "toy",
        generator="tests.autoresearch.toy:unchanged_without_transit",
        steps="tests.autoresearch.toy:STEPS",
    )
    with pytest.raises(ValueError, match="'transit_scale' names no record"):
        AutoResearchRunner(RunConfig(load_project(project), Scripted([])))
    with pytest.raises(ValueError, match="'transit_scale' names no record"):
        run_sweep(project, tmp_path / "sweep", ["b_links"])
    assert not (project / "results").exists()
    assert not (tmp_path / "sweep/results").exists()


@pytest.mark.slow
@pytest.mark.timeout(300)
def test_a_recipe_may_add_the_objective_question(tmp_path):
    project = _toy_project(
        tmp_path / "toy",
        generator="tests.autoresearch.toy:transit_asked_by_recipe",
        steps="tests.autoresearch.toy:STEPS",
    )
    _run(project, Scripted([{"a_links": 2, "b_links": 1}]), 1)
    assert _outcomes(project) == [
        ("exp_001", {"a_links": 2, "b_links": 1}, "success", 2.0, None)
    ]


# Proposal values: the mock stays in range, the grid stays whole, odd YAML is refused.


@pytest.mark.slow
@pytest.mark.timeout(300)
@pytest.mark.parametrize("bounds", [[0.000011, 0.000012], [0.5, 0.5]])
def test_the_mock_proposes_floats_inside_their_range(tmp_path, bounds):
    project = _toy_project(
        tmp_path / "toy",
        a_links={"type": "enum", "values": [1], "default": 1},
        b_links={"type": "enum", "values": [1], "default": 1},
    )
    template = yaml.safe_load((project / "hypothesis_template.yml").read_text("utf-8"))
    template["params"]["x"] = {"type": "float", "range": bounds, "default": bounds[0]}
    (project / "hypothesis_template.yml").write_text(yaml.safe_dump(template), "utf-8")
    (project / "config.yml").write_text(
        yaml.safe_dump(
            {"generator": "tests.autoresearch.test_research_runs:with_x", "seed": 3}
        ),
        "utf-8",
    )
    main(
        [
            "autoresearch",
            "run",
            str(project),
            "--max-experiments",
            "3",
            "--workers",
            "1",
        ]
    )
    entries = ExperimentLog(project).load()
    assert len(entries) == 3
    assert {e.status for e in entries} <= {"success", "cached"}
    assert all(bounds[0] <= e.params["x"] <= bounds[1] for e in entries)


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        (
            {"type": "int", "range": [1, 4], "step": 1.5, "default": 1},
            "Parameter a_links: step must be an integer above zero",
        ),
        (
            {"type": "int", "range": [0.5, 4], "default": 1},
            "Parameter a_links: range must be two bounds, each an integer",
        ),
    ],
)
def test_an_integer_grid_is_whole(tmp_path, spec, message):
    project = _toy_project(tmp_path / "toy", a_links=spec)
    with pytest.raises(ValueError, match=message):
        AutoResearchRunner(RunConfig(load_project(project), Scripted([])))
    with pytest.raises(ValueError, match=message):
        run_sweep(project, tmp_path / "sweep", ["a_links"])
    assert not (tmp_path / "sweep/results").exists()


@pytest.mark.slow
@pytest.mark.timeout(300)
def test_an_integer_sweep_takes_its_stride(tmp_path):
    project = _toy_project(
        tmp_path / "toy",
        a_links={"type": "int", "range": [1, 4], "step": 2, "default": 1},
    )
    points = run_sweep(project, tmp_path / "sweep", ["a_links"], workers=1)
    assert [e.params["a_links"] for e in points] == [1, 3]


class Answers(LLMBackend):
    def __init__(self, answers: list[str]) -> None:
        self._answers = list(answers)

    def generate(self, prompt: str, system: str = "") -> str:
        if system == REFLECTION_SYSTEM_PROMPT:
            return "STRATEGY:\nkeep going\n"
        return self._answers.pop(0)


@pytest.mark.slow
@pytest.mark.timeout(300)
def test_a_proposal_of_another_yaml_type_is_logged_and_refused(tmp_path):
    project = _toy_project(tmp_path / "toy")
    answers = [
        "params:\n  a_links: 2026-12-10\n  b_links: 1\n",
        "params:\n  a_links: 2\n  b_links: 1\n",
    ]
    _run(project, Answers(answers), 2)
    assert _outcomes(project) == [
        (
            "exp_001",
            {},
            "parse_error",
            None,
            "Cannot read the response (no YAML block): an unquoted YAML date is "
            "not a model value. Quote it for text (line 2, column 12)",
        ),
        ("exp_002", {"a_links": 2, "b_links": 1}, "success", 2.0, None),
    ]


@pytest.mark.slow
@pytest.mark.timeout(300)
def test_a_proposal_key_that_is_not_text_is_a_parse_error_at_its_place(tmp_path):
    """42 is placed as written: the run logs a parse error and goes on."""
    project = _toy_project(tmp_path / "toy")
    answers = ["params: {}\n42: 3\n", "params:\n  a_links: 2\n  b_links: 1\n"]
    _run(project, Answers(answers), 2)
    assert _outcomes(project) == [
        (
            "exp_001",
            {},
            "parse_error",
            None,
            "The YAML holds keys besides params: 42 (line 2, column 5)",
        ),
        ("exp_002", {"a_links": 2, "b_links": 1}, "success", 2.0, None),
    ]


@pytest.mark.slow
@pytest.mark.timeout(300)
def test_an_integer_beyond_any_float_is_out_of_range(tmp_path):
    """10**309 is compared as an integer: refused as out of range, run goes on."""
    project = _toy_project(tmp_path / "toy")
    huge = 10**309
    answers = [
        f"params: {{a_links: {huge}, b_links: 1}}\n",
        "params: {a_links: 2, b_links: 1}\n",
    ]
    _run(project, Answers(answers), 2)
    first, second = ExperimentLog(project).load()
    assert (first.status, first.params) == (
        "invalid_hypothesis",
        {"a_links": huge, "b_links": 1},
    )
    assert first.error_detail == f"Parameter a_links: value {huge} out of range [0, 4]"
    assert (second.status, second.exact_score) == ("success", "2")


def test_cli_help_says_what_the_time_limit_covers(capsys):
    wording = (
        "The timeout applies to TopoGen recipe execution and to the model job. "
        "The project's Python generator runs before these stages."
    )
    for command in ("run", "sweep", "cross-sweep"):
        with pytest.raises(SystemExit):
            main(["autoresearch", command, "--help"])
        assert " ".join(capsys.readouterr().out.split()).count(wording) == 1


@pytest.mark.slow
@pytest.mark.timeout(300)
def test_a_reflection_cut_after_its_save_is_redone_from_the_old_notes(
    tmp_path, monkeypatch
):
    from netlab.autoresearch.memory import ResearchMemory

    straight = _toy_project(tmp_path / "straight", a_links=_int(1, 4, 1))
    resumed = _toy_project(tmp_path / "resumed", a_links=_int(1, 4, 1))
    _run(straight, SeededMockBackend(), 4, reflection_interval=1)
    _run(resumed, SeededMockBackend(), 2, reflection_interval=1)
    save = ResearchMemory.save

    def save_then_stop(memory: ResearchMemory) -> None:
        save(memory)
        raise KeyboardInterrupt

    monkeypatch.setattr(ResearchMemory, "save", save_then_stop)
    with pytest.raises(KeyboardInterrupt):
        _run(resumed, SeededMockBackend(), 1, reflection_interval=1)
    monkeypatch.setattr(ResearchMemory, "save", save)
    _run(resumed, SeededMockBackend(), 1, reflection_interval=1)
    assert [(e.exp_id, e.params) for e in ExperimentLog(resumed).load()] == [
        (e.exp_id, e.params) for e in ExperimentLog(straight).load()
    ]
    for name in ("strategy.md", "insights.jsonl", "dead_ends.jsonl"):
        assert (resumed / "memory" / name).read_bytes() == (
            straight / "memory" / name
        ).read_bytes()


@pytest.mark.slow
@pytest.mark.timeout(120)
def test_the_start_check_takes_the_build_deadline(tmp_path):
    import time

    project = _toy_project(
        tmp_path / "stalled",
        generator="tests.autoresearch.toy:stalled_two_paths",
        steps="tests.autoresearch.toy:STEPS",
    )
    message = (
        "The model with default parameters is refused: Build exceeded its 1 s limit"
    )
    started = time.perf_counter()
    with pytest.raises(ValueError, match=message):
        AutoResearchRunner(RunConfig(load_project(project), Scripted([]), timeout_s=1))
    with pytest.raises(ValueError, match=message):
        run_sweep(project, tmp_path / "sweep", ["b_links"], timeout=1)
    # Each check stops at its deadline instead of waiting out the 30 s step.
    assert time.perf_counter() - started < 30
    assert not (project / "results").exists()
    assert not (tmp_path / "sweep/results").exists()


# Confirmation of snapshot 2.

STEPS_WITH_UNUSED = {**STEPS, "unused": Step(lambda model: model)}


@pytest.mark.slow
@pytest.mark.timeout(300)
def test_a_live_runner_checks_reuse_on_every_call(tmp_path, monkeypatch):
    model = _two_paths_file(tmp_path / "model.yaml", 1)
    monkeypatch.setenv("TOY_MODEL", str(model))
    project = _toy_project(
        tmp_path / "toy", generator="tests.autoresearch.toy:model_file"
    )
    proposal = {"a_links": 1, "b_links": 1}
    runner = AutoResearchRunner(
        RunConfig(
            load_project(project),
            Scripted([proposal, proposal]),
            max_experiments=1,
            workers=1,
        )
    )
    runner.run()
    assert ExperimentLog(project).load()[0].objective_score == 1.0
    _two_paths_file(model, 2)
    with pytest.raises(ValueError, match=re.escape(f"{model} changed")):
        runner.run()
    assert len(ExperimentLog(project).load()) == 1


@pytest.mark.slow
@pytest.mark.timeout(300)
def test_a_row_whose_inputs_changed_while_running_is_refused(tmp_path, monkeypatch):
    from netlab.autoresearch import runner as loop

    model = _two_paths_file(tmp_path / "model.yaml", 1)
    monkeypatch.setenv("TOY_MODEL", str(model))
    project = _toy_project(
        tmp_path / "toy", generator="tests.autoresearch.toy:model_file"
    )
    proposal = {"a_links": 1, "b_links": 1}
    real = loop.run_candidates

    def edited(*args, **kwargs):
        _two_paths_file(model, 2)  # after the digest, before the worker reads
        return real(*args, **kwargs)

    monkeypatch.setattr(loop, "run_candidates", edited)
    _run(project, Scripted([proposal]), 1)
    monkeypatch.setattr(loop, "run_candidates", real)
    assert _outcomes(project) == [
        (
            "exp_001",
            proposal,
            "crash",
            None,
            f"refused: inputs changed during the run: {model}",
        )
    ]
    _two_paths_file(model, 1)
    _run(project, Scripted([proposal]), 1)
    assert _outcomes(project)[-1] == ("exp_002", proposal, "success", 1.0, None)


def test_a_package_change_names_the_package_and_both_versions(tmp_path, monkeypatch):
    from netlab import artifacts

    project = _toy_project(tmp_path / "toy")
    _run(project, Scripted([]), 0)
    real = artifacts.distribution
    installed = real("netlab-model").version

    class Changed:
        version = installed + "+changed"

        @staticmethod
        def read_text(name):
            return real("netlab-model").read_text(name)

    monkeypatch.setattr(
        artifacts,
        "distribution",
        lambda name: Changed() if name == "netlab-model" else real(name),
    )
    message = f"netlab-model {installed} -> {installed}+changed"
    with pytest.raises(ValueError, match=re.escape(message)):
        AutoResearchRunner(RunConfig(load_project(project), Scripted([])))


@pytest.mark.slow
@pytest.mark.timeout(300)
def test_a_failed_notes_save_leaves_the_update_due(tmp_path, monkeypatch):
    from netlab.autoresearch.memory import ResearchMemory

    straight = _toy_project(tmp_path / "straight", a_links=_int(1, 4, 1))
    split = _toy_project(tmp_path / "split", a_links=_int(1, 4, 1))
    save = ResearchMemory.save

    def fail_first_save(monkeypatch) -> None:
        calls: list[bool] = []

        def save_once(memory: ResearchMemory) -> None:
            if not calls:
                calls.append(True)
                raise OSError("transient notes write failure")
            save(memory)

        monkeypatch.setattr(ResearchMemory, "save", save_once)

    reference = Recording()
    fail_first_save(monkeypatch)
    _run(straight, reference, 3, reflection_interval=1)
    fail_first_save(monkeypatch)
    later = [Recording() for _ in range(2)]
    _run(split, later[0], 1, reflection_interval=1)
    _run(split, later[1], 2, reflection_interval=1)
    monkeypatch.setattr(ResearchMemory, "save", save)
    assert later[0].prompts + later[1].prompts == reference.prompts
    assert [(e.exp_id, e.params) for e in ExperimentLog(split).load()] == [
        (e.exp_id, e.params) for e in ExperimentLog(straight).load()
    ]
    assert "Mock note" in reference.prompts[1]


@pytest.mark.slow
@pytest.mark.timeout(120)
def test_the_start_check_reads_a_model_file_within_the_deadline(tmp_path, monkeypatch):
    model = _two_paths_file(tmp_path / "model.yaml", 1)
    model.write_text(yaml.safe_dump(two_paths_model(3000, 1)), encoding="utf-8")
    monkeypatch.setenv("TOY_MODEL", str(model))
    project = _toy_project(
        tmp_path / "toy", generator="tests.autoresearch.toy:model_file"
    )
    backend = Scripted([])
    message = (
        "The model with default parameters is refused: Build exceeded its 0.01 s limit"
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        AutoResearchRunner(RunConfig(load_project(project), backend, timeout_s=0.01))
    assert backend.prompts == [] and not (project / "results").exists()


@pytest.mark.slow
@pytest.mark.timeout(300)
def test_the_start_check_sends_only_the_steps_a_recipe_uses(tmp_path):
    project = _toy_project(
        tmp_path / "toy",
        generator="tests.autoresearch.toy:transit_asked_by_recipe",
        steps="tests.autoresearch.test_research_runs:STEPS_WITH_UNUSED",
    )
    _run(project, Scripted([{"a_links": 2, "b_links": 1}]), 1)
    assert _outcomes(project) == [
        ("exp_001", {"a_links": 2, "b_links": 1}, "success", 2.0, None)
    ]


@pytest.mark.parametrize(
    "line",
    [
        "{type: int, range: [1, 3], step: 1.0000000000000001, default: 1}",
        "{type: int, range: [1, 3.0000000000000001], default: 1}",
    ],
)
def test_an_integer_grid_is_read_from_its_written_digits(tmp_path, line):
    project = _toy_project(tmp_path / "toy")
    (project / "hypothesis_template.yml").write_text(
        f"params:\n  a_links: {line}\n  b_links: {{type: enum, values: [1], default: 1}}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Parameter a_links: (step|range) must be"):
        run_sweep(project, tmp_path / "sweep", ["a_links"], workers=1)
    assert not (tmp_path / "sweep/results").exists()


# Confirmation of snapshot 3.


def _restore_then_read(model: Model, *, data: bytes) -> Model:
    # Puts the shared file back to "1" between the recipe's two reads of it.
    Path(os.environ["TOY_SHARED"]).write_text("1", encoding="utf-8")
    return build_model(two_paths_model(int(data), 1))


def _read_b(model: Model, *, data: bytes) -> Model:
    document = cast(dict[str, Any], model_document(model))
    a_links = sum(name.startswith("a") for name in document["network"]["links"])
    return build_model(two_paths_model(a_links, int(data)))


SHARED_STEPS = {
    "restore_then_read": Step(_restore_then_read, files=("data",), writes=("network",)),
    "read_b": Step(_read_b, files=("data",), writes=("network",)),
}


def same_file_twice(a_links: int, b_links: int):
    from netlab.autoresearch.candidate import Candidate

    path = os.environ["TOY_SHARED"]
    return Candidate(
        two_paths_model(1, 1),
        ({"restore_then_read": {"data": path}}, {"read_b": {"data": path}}),
    )


@pytest.mark.slow
@pytest.mark.timeout(300)
def test_every_read_of_a_repeated_input_is_compared(tmp_path, monkeypatch):
    from netlab.autoresearch import runner as loop

    shared = tmp_path / "count"
    shared.write_text("1", encoding="utf-8")
    monkeypatch.setenv("TOY_SHARED", str(shared))
    project = _toy_project(
        tmp_path / "toy",
        generator="tests.autoresearch.test_research_runs:same_file_twice",
        steps="tests.autoresearch.test_research_runs:SHARED_STEPS",
    )
    real = loop.run_candidates

    def edited(*args, **kwargs):
        shared.write_text("2", encoding="utf-8")  # the first read sees 2, the second 1
        return real(*args, **kwargs)

    monkeypatch.setattr(loop, "run_candidates", edited)
    proposal = {"a_links": 1, "b_links": 1}
    _run(project, Scripted([proposal]), 1)
    monkeypatch.setattr(loop, "run_candidates", real)
    (entry,) = ExperimentLog(project).load()
    assert (entry.status, entry.objective_score) == ("crash", None)
    assert entry.error_detail == f"refused: inputs changed during the run: {shared}"
    _run(project, Scripted([proposal]), 1)
    assert _outcomes(project)[-1] == ("exp_002", proposal, "success", 1.0, None)


def test_a_package_source_change_names_both_sources(tmp_path, monkeypatch):
    from netlab import artifacts

    project = _toy_project(tmp_path / "toy")
    real = artifacts.distribution

    def provider(commit: str):
        class Installed:
            version = "1.0"

            @staticmethod
            def read_text(name: str) -> str:
                return json.dumps(
                    {
                        "url": "https://example.invalid/model",
                        "vcs_info": {"vcs": "git", "commit_id": commit},
                    }
                )

        return lambda name: Installed() if name == "netlab-model" else real(name)

    monkeypatch.setattr(artifacts, "distribution", provider("a" * 40))
    _run(project, Scripted([]), 0)
    monkeypatch.setattr(artifacts, "distribution", provider("b" * 40))
    message = f"netlab-model 1.0 (git {'a' * 40} -> git {'b' * 40})"
    with pytest.raises(ValueError, match=re.escape(message)):
        AutoResearchRunner(RunConfig(load_project(project), Scripted([])))


@pytest.mark.slow
@pytest.mark.timeout(300)
def test_a_second_failed_notes_save_stops_the_run(tmp_path, monkeypatch):
    from netlab.autoresearch.memory import ResearchMemory

    project = _toy_project(tmp_path / "toy")

    def never(memory: ResearchMemory) -> None:
        raise OSError(28, "No space left on device", str(tmp_path / "strategy.md"))

    monkeypatch.setattr(ResearchMemory, "save", never)
    backend = Scripted([{"a_links": 1, "b_links": 1}, {"a_links": 2, "b_links": 1}])
    with pytest.raises(OSError, match="Research notes could not be saved") as stopped:
        _run(project, backend, 2, reflection_interval=1)
    assert str(tmp_path / "strategy.md") in str(stopped.value)
    assert len(backend.prompts) == 1  # no proposal while the update is due
    state = json.loads((project / "memory/reflection.json").read_text("utf-8"))
    assert (state["applied"], state["pending"]) == (None, "exp_001")


def frozen_two_paths(a_links: int, b_links: int):
    from types import MappingProxyType

    from netlab.autoresearch.candidate import Candidate

    return Candidate(MappingProxyType(two_paths_model(a_links, b_links)))


@pytest.mark.slow
@pytest.mark.timeout(300)
def test_the_start_check_takes_a_read_only_mapping_as_a_job_does(tmp_path):
    project = _toy_project(
        tmp_path / "toy",
        generator="tests.autoresearch.test_research_runs:frozen_two_paths",
    )
    _run(project, Scripted([{"a_links": 2, "b_links": 1}]), 1)
    assert _outcomes(project)[-1][2:4] == ("success", 2.0)


def by_parity(seed: int, b_links: int):
    from tests.autoresearch.toy import two_paths

    return two_paths(1 + seed % 2, b_links)


@pytest.mark.slow
@pytest.mark.timeout(300)
def test_an_integer_grid_beyond_float_precision_visits_each_value(tmp_path):
    low = 2**53
    project = _toy_project(
        tmp_path / "toy",
        a_links={"type": "int", "range": [low, low + 1], "default": low},
        generator="tests.autoresearch.test_research_runs:by_parity",
    )
    (project / "hypothesis_template.yml").write_text(
        f"params:\n  seed: {{type: int, range: [{low}, {low + 1}], default: {low}}}\n"
        "  b_links: {type: enum, values: [1], default: 1}\n",
        encoding="utf-8",
    )
    points = run_sweep(project, tmp_path / "sweep", ["seed"], workers=1)
    assert [(e.params["seed"], e.objective_score) for e in points] == [
        (low, 1.0),
        (low + 1, 2.0),
    ]
