"""Maintenance decisions and reproducible draw seeds through the real engines."""

import json
import os
import re
import shutil
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import netlab_model as nm
import pytest
import yaml

from netlab.cli import _seeded_models
from netlab.jobs import ModelJob, run_jobs
from netlab.run_record import check_observations, run_key
from netlab.simulation import run_model
from tests.record_samples import with_wheel_identities

pytest.importorskip("netlab_sim")

MODELS = Path(__file__).parent / "data/models"
UPGRADE = MODELS / "gated_upgrade.yaml"
DRAWN = MODELS / "drawn_time.yaml"


@pytest.fixture
def documented_time_run(tmp_path):
    root = Path(__file__).resolve().parents[1]
    text = (root / "docs/time_runs.md").read_text()
    shutil.copytree(MODELS, tmp_path / "tests/data/models")
    env = {
        **os.environ,
        "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}",
    }

    def run(example):
        examples = re.findall(r"```bash\n(.*?)```", text, re.DOTALL)
        return subprocess.run(
            ["bash", "-eu"],
            cwd=tmp_path,
            env=env,
            input=examples[example],
            capture_output=True,
            text=True,
            timeout=20,
        )

    return text, run, tmp_path / "build/time"


def test_documented_outage(tmp_path, documented_time_run):
    text, example, out = documented_time_run
    result = example(0)
    assert result.returncode == 0, result.stderr
    record = json.loads((out / "timed_outage.run.json").read_text())
    assert record["questions"][0]["observation"]["time_metrics"] == [
        {"worst_loss": 4, "weighted_loss": "4", "largest_convergence": 3}
    ]
    (block,) = re.findall(r"```python\n(.*?)```", text, re.DOTALL)
    script = tmp_path / "outage.py"
    script.write_text(block, encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-B", str(script)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stderr


def _time_study(model, **kwargs):
    (question,) = run_model(model, names="timed", workers=1, **kwargs).questions
    assert question.status == "answered", question.refusals
    (study,) = question.answer.studies
    return study


def _tasks(events, kind):
    return [
        (e["element"]["task"][-1], e["instant"]) for e in events if e["kind"] == kind
    ]


def _first_wait(events, task):
    return next(
        e
        for e in events
        if e["kind"] == "task_wait" and e["element"]["task"][-1] == task
    )


def _cli(source, out, *options):
    return subprocess.run(
        [
            str(Path(sys.executable).parent / "netlab"),
            "run",
            str(source),
            "--question",
            "timed",
            "--output-dir",
            str(out),
            *options,
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_e10_rechecks_on_the_proposed_state():
    # B leaves C and E, so another cut still leaves 10 for the offer of 8.
    # With B+C drained, either link on E cuts all 8. B's end makes C eligible.
    study = _time_study(nm.read_model(UPGRADE))
    (run,) = study.runs
    assert _tasks(run.events, "task_start") == [("B", 0), ("C", 60), ("E", 120)]
    assert _tasks(run.events, "task_end") == [("B", 60), ("C", 120), ("E", 180)]
    for candidate, cuts in (("C", (3, 6)), ("E", (2, 5))):
        event = _first_wait(run.events, candidate)
        assert event["instant"] == 0
        assert event["reason"]["kind"] == "gate"
        (check,) = event["reason"]["checks"]
        assert check["question"] == "operating/one-more"
        assert check["violations"] == tuple(
            {
                "state": (("upgrade", "nodes", "B"), ("upgrade", "nodes", candidate)),
                "study": "one-link",
                "case": index,
                "bound": "max_loss",
                "demands": "gold",
                "value": 8,
                "limit": 0,
            }
            for index in cuts
        )
    assert study.value("lost", 0) == 0

    doc = yaml.safe_load(UPGRADE.read_text())
    del doc["maintenance"]["upgrade"]["gate"]
    ungated = _time_study(nm.build_model(doc))
    assert _tasks(ungated.runs[0].events, "task_start") == [
        ("B", 0),
        ("C", 0),
        ("E", 0),
    ]
    assert ungated.value("lost", 0) == 8 * 60


def test_gate_includes_an_outage_before_any_task():
    doc = yaml.safe_load(UPGRADE.read_text())
    doc["questions"]["timed"]["outages"] = [{"failures": "cd", "start": 0, "end": 30}]
    study = _time_study(nm.build_model(doc))
    events = study.runs[0].events
    wait = _first_wait(events, "B")
    assert (wait["instant"], wait["reason"]["kind"]) == (0, "gate")
    (check,) = wait["reason"]["checks"]
    # C-D is already out. Trying B leaves E as the only surviving path.
    assert [(v["case"], v["value"]) for v in check["violations"]] == [(3, 8), (6, 8)]
    assert _tasks(events, "task_start")[0] == ("C", 0)
    assert study.value("lost", 0) == 0


def test_unbound_gate_stops_with_its_model_reason_and_keeps_coverage(tmp_path):
    doc = yaml.safe_load(UPGRADE.read_text())
    plan = doc["maintenance"]["upgrade"]
    plan.update(select={"nodes": "B"}, windows=[{"start": 10, "end": 200}])
    control = _time_study(nm.build_model(doc))
    assert _tasks(control.runs[0].events, "task_start") == [("B", 10)]

    doc["questions"]["operating"]["questions"]["one-more"]["forwarding"] = {
        "table": "missing"
    }
    source = tmp_path / "refused.yaml"
    source.write_text(yaml.safe_dump(doc))
    (run,) = _time_study(nm.read_model(source)).runs
    assert (run.run["status"], run.covered, run.run["horizon"]) == (
        "gate_refused",
        (0, 10),
        200,
    )
    assert _tasks(run.events, "task_start") == []
    assert run.run["reason"]["kind"] == "gate"
    (reason,) = run.run["reason"]["checks"]
    assert reason == {
        "kind": "gate_refused",
        "question": "operating/one-more",
        "message": "Write the address of one forwarding result. 'missing' names no result",
        "places": (
            ("questions", "operating", "questions", "one-more", "forwarding", "table"),
        ),
    }
    job = ModelJob(
        "refused", source, tmp_path / "refused.run.json", names="timed", workers=1
    )
    record = run_jobs((job,))[job.row]
    assert json.loads(job.output.read_text()) == record
    (question,) = record["questions"]
    (answer,) = question["observation"]["document"]["answers"]
    (study,) = answer["result"]["studies"]
    (saved,) = study["runs"]
    assert saved["run"]["covered"] == [0, 10]
    assert saved["run"]["reason"]["checks"] == [
        {**reason, "places": [list(path) for path in reason["places"]]}
    ]
    assert run_key(with_wheel_identities(record)) is None
    result = _cli(source, tmp_path / "cli")
    assert result.returncode == 1, result.stderr
    assert "timed: gate_refused" in result.stderr.splitlines()


def test_gated_cli_writes_the_same_e10_as_python(tmp_path, documented_time_run):
    _, example, out = documented_time_run
    response = example(1)
    assert response.returncode == 0, response.stderr
    cli = json.loads((out / "gated_upgrade.run.json").read_text())
    job = ModelJob(
        "gated_upgrade", UPGRADE, tmp_path / "direct.json", names="timed", workers=1
    )
    python = run_jobs((job,))[job.row]
    assert cli["questions"][0]["observation"] == python["questions"][0]["observation"]
    (answer,) = cli["questions"][0]["observation"]["document"]["answers"]
    (run,) = answer["result"]["studies"][0]["runs"]
    assert _tasks(run["events"], "task_start") == [("B", 0), ("C", 60), ("E", 120)]


def test_seeded_rows_are_repeatable_and_change_the_initial_draws(
    tmp_path, documented_time_run
):
    # Four stream keys [seed, occurrence] choose a mode and then one of
    # [ab, bc]. Seed 3 cuts ab four times. Seed 4 cuts ab once and bc thrice.
    # Cutting ab loses 2 for 4 s = 8. Cutting bc leaves the entire offer.
    _, example, out = documented_time_run
    source = tmp_path / "tests/data/models/drawn_time.yaml"
    jobs = [
        ModelJob(
            f"drawn_time__seed{seed}",
            document,
            tmp_path / f"python{seed}.json",
            coordinates={"seed": seed},
        )
        for seed, document in _seeded_models(source, (), [3, 4]).items()
    ]
    python = run_jobs(jobs)
    observations = []
    for _ in range(2):
        command = example(2)
        assert command.returncode == 0, command.stderr
        assert command.stdout.splitlines() == [
            str(Path("build/time") / f"{job.row}.run.json") for job in jobs
        ]
        records = [
            json.loads((out / f"{job.row}.run.json").read_text()) for job in jobs
        ]
        observed = []
        keys = set()
        for record, job, counts, mean in zip(
            records, jobs, ([0, 4], [0, 1, 3]), (8, 2), strict=True
        ):
            seed = job.coordinates["seed"]
            assert record["row"] == job.row
            assert record["coordinates"] == {"seed": seed}
            assert "draw_seed" not in record["settings"]
            # The row's model states the seed it draws with.
            model = record["provenance"]["model"]
            assert model == python[job.row]["provenance"]["model"]
            assert (
                yaml.safe_load(model["document"])["questions"]["timed"]["seed"] == seed
            )
            check_observations(record)
            (question,) = record["questions"]
            assert question["failure_seeds"] == [seed]
            answer = question["observation"]
            assert answer == python[job.row]["questions"][0]["observation"]
            (study,) = answer["document"]["answers"][0]["result"]["studies"]
            assert (study["seed"], study["iterations"]) == (seed, 4)
            assert [r["case"]["count"] for r in study["runs"]] == counts
            assert [
                r["case"]["causes"][0]["element"]["link"] for r in study["runs"][1:]
            ] == ["ab", "bc"][: len(counts) - 1]
            assert [r["loss"][0]["volume"] for r in study["runs"]] == [0, 8, 0][
                : len(counts)
            ]
            assert answer["time_metrics"] == [
                {"worst_loss": 8, "weighted_loss": str(mean), "largest_convergence": 0}
            ]
            eligible = with_wheel_identities(record)
            key = run_key(eligible)
            assert key
            assert key == run_key(with_wheel_identities(python[job.row]))
            keys.add(key)
            observed.append(answer)
        assert len(keys) == 2
        observations.append(observed)
    assert observations[0] == observations[1]

    # The recorded document alone repeats the row: no setting carries the seed.
    recorded = records[0]
    effective = tmp_path / "effective.yaml"
    effective.write_text(recorded["provenance"]["model"]["document"], encoding="utf-8")
    settings = recorded["settings"]
    replay = ModelJob(
        recorded["row"],
        effective,
        tmp_path / "replay.json",
        names=tuple(settings["names"]),
        workers=settings["workers"],
        outputs=settings["outputs"],
        timeout=settings["timeout"],
    )
    repeated = run_jobs([replay])[replay.row]
    check_observations(repeated)
    assert [q["observation"] for q in repeated["questions"]] == [
        q["observation"] for q in recorded["questions"]
    ]


def test_a_seeded_model_draws_only_its_drawn_time_questions_anew(tmp_path):
    model = nm.read_model(DRAWN)

    def counts(record):
        # Each answer belongs to the model the record asked, seeded or not.
        (question,) = record.questions
        (answer,) = nm.project_answers(
            record.model,
            (question.answer,),
            versions={"netlab-sim": version("netlab-sim")},
        )["answers"]
        (study,) = answer["result"]["studies"]
        return [r["case"]["count"] for r in study["runs"]]

    assert counts(run_model(model, workers=1)) == [0, 3, 1]
    assert counts(run_model(model.with_seed("timed", 0), workers=1)) == [0, 2, 2]
    record = run_model(model.with_seed("timed", 3), workers=1)
    (question,) = record.questions
    assert question.failure_seeds == (3,)
    assert counts(record) == [0, 4]
    doc = yaml.safe_load(DRAWN.read_text())
    doc["questions"].update(
        exact={"type": "loss_over_time", "demands": "gold", "horizon": 4},
        static={
            "type": "placement",
            "demands": "gold",
            "failures": ["one-link"],
            "iterations": 4,
            "seed": 9,
        },
    )
    path = tmp_path / "mixed.yaml"
    path.write_text(yaml.safe_dump(doc), encoding="utf-8")
    (seeded,) = _seeded_models(path, (), [3]).values()
    mixed = run_model(nm.build_model(seeded), workers=1)
    assert [(q.name, q.status, q.failure_seeds) for q in mixed.questions] == [
        ("exact", "answered", (None,)),
        ("static", "answered", (9,)),
        ("timed", "answered", (3,)),
    ]
