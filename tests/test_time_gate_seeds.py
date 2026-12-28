"""Maintenance decisions and reproducible draw seeds through the real engines."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
from importlib.metadata import version
from pathlib import Path

import netlab_model as nm
import pytest
import yaml

import netlab
from netlab import ModelJob, StaticSelection, read_run, run_jobs
from netlab._screen_study import ScreenStudy
from netlab._screen_time import timeline_facts
from netlab.artifacts import fingerprint
from netlab.jobs import _publish
from netlab.pipeline import preview
from netlab.views import case_screen_view
from tests.record_samples import with_wheel_identities

pytest.importorskip("netlab_sim")

MODELS = Path(__file__).parent / "data/models"
UPGRADE = MODELS / "gated_upgrade.yaml"
DRAWN = MODELS / "drawn_time.yaml"


def _examples(text, language):
    """The blocks of a page in one language, each with the output shown after it."""
    blocks = re.findall(r"```(\w+)\n(.*?)```", text, re.DOTALL)
    return [
        (code, output if shown == "text" else None)
        for (written, code), (shown, output) in zip(
            blocks, [*blocks[1:], ("", "")], strict=True
        )
        if written == language
    ]


@pytest.fixture
def documented_time_run(tmp_path):
    root = Path(__file__).resolve().parents[1]
    text = (root / "docs/time_runs.md").read_text()
    shutil.copytree(MODELS, tmp_path / "tests/data/models")
    # The console script and pytest must import the same NetLab producer.
    python_path = str(Path(netlab.__file__).resolve().parents[1])
    if inherited_path := os.environ.get("PYTHONPATH"):
        python_path += os.pathsep + inherited_path
    env = {
        **os.environ,
        "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}",
        "PYTHONPATH": python_path,
    }

    def run(example):
        return subprocess.run(
            ["bash", "-eu"],
            cwd=tmp_path,
            env=env,
            input=_examples(text, "bash")[example][0],
            capture_output=True,
            text=True,
            timeout=60,
        )

    return text, run, tmp_path / "build/time"


def test_documented_outage(tmp_path, documented_time_run):
    text, example, out = documented_time_run
    result = example(0)
    assert result.returncode == 0, result.stderr
    assert result.stdout == _examples(text, "bash")[0][1]
    record = json.loads((out / "timed_outage.run.json").read_text())
    # The routers of this model take no time, so there is no convergence to measure.
    assert record["questions"][0]["observation"]["time_metrics"] == [
        {"worst_loss": 4, "weighted_loss": "4", "largest_convergence": None}
    ]
    # The last script of the page needs a file of its own: see test_tunnels.py.
    for index, (source, output) in enumerate(_examples(text, "python")[:-1]):
        script = tmp_path / f"example_{index}.py"
        script.write_text(source, encoding="utf-8")
        result = subprocess.run(
            [sys.executable, "-B", str(script)],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert result.returncode == 0, result.stderr
        assert output is None or result.stdout == output
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "netlab.cli",
            "inspect",
            str(out / "timed_outage.run.json"),
            "--question",
            "/timed",
            "--timeline",
            "0",
            "0",
            "--json",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    timeline = json.loads(result.stdout)["data"]["timeline"]
    assert timeline["complete"] is True
    assert timeline["lost"] == {"exact": "4/1", "approx": 4, "unit": ["Gb/s", "s"]}
    assert timeline["stable_from"]["exact"] == "3/1"


def _time_study(model, **kwargs):
    question = netlab.run(model, names="timed", workers=1, **kwargs)["timed"]
    assert question.status == "answered", question.issues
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
            "/timed",
            "--output-dir",
            str(out),
            *options,
        ],
        capture_output=True,
        text=True,
        timeout=60,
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
        assert (check["question"], check["at"]) == ("operating/one-more", 0)
        assert check["violations"] == tuple(
            {
                "state": (("upgrade", "nodes", "B"), ("upgrade", "nodes", candidate)),
                "study": "one-link",
                "case": index,
                "bound": "max_loss",
                "key": 0,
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


def test_gate_limit_belongs_to_the_gate_question(tmp_path):
    job = ModelJob("gate", UPGRADE, tmp_path / "gate.json", names="timed", workers=1)
    run_jobs([job])
    record = json.loads(job.output.read_bytes())
    (question,) = record["questions"]
    document = question["observation"]["document"]
    (answer,) = document["answers"]
    row = answer["result"]["studies"][0]["runs"][0]
    (check,) = _first_wait(row["events"], "C")["reason"]["checks"]
    check["violations"][0]["key"] = 1
    question["expected"]["answer_sha256"] = fingerprint(document)
    with pytest.raises(
        ValueError,
        match="checks/0/violations/0/limit: question 'operating/one-more' has another max_loss",
    ):
        _publish(job, record)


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


@pytest.mark.parametrize("refused", [False, True])
def test_gate_reuses_a_task_action_at_the_new_instant(monkeypatch, refused):
    from netlab_sim.frontend import GateRequest

    from netlab.simulation import _make_gate

    doc = yaml.safe_load(UPGRADE.read_text())
    doc["domains"]["net"]["drain"]["soft"] = {"metric": 100}
    doc["maintenance"]["upgrade"].update(
        select={"nodes": "B"},
        phases=[
            {"drain": "soft"},
            {"after": 20, "effect": "down"},
            {"after": 50, "drain": "soft"},
        ],
    )
    # With C-D cut, an extra cut on E can leave B as the only path.
    # B carries 10 of 12 on a soft drain and none while down.
    doc["demands"]["gold"]["rate"] = 12
    doc["questions"]["timed"]["outages"] = [{"failures": "cd", "start": 0, "end": 60}]
    if refused:
        doc["questions"]["operating"]["questions"]["one-more"]["forwarding"] = {
            "table": "missing"
        }
    model = nm.build_model(doc)
    timed = nm.ask(model, "timed")
    time = timed.time
    (plan,) = time.maintenance
    (task,) = plan.tasks
    resolver = nm.TimeCaseResolver(model)
    asked = []
    ask = nm.ask

    def counted(*args, **kwargs):
        asked.append(kwargs["base"])
        return ask(*args, **kwargs)

    monkeypatch.setattr(nm, "ask", counted)
    gate = _make_gate(timed, {}, answers={}, results=None, workers=1)

    def check(index):
        case = resolver.resolve(time.outages, tasks=((task, index),))
        at = Fraction(task.phases[index].after)
        (result,) = gate(GateRequest(plan.gate, at, case, (), task, ((at, case),)))
        assert result["at"] == at
        return result

    first, down, last = map(check, range(3))
    assert last == {**first, "at": 50}
    if refused:
        assert first["kind"] == "gate_refused"
    else:
        assert max(v["value"] for v in first["violations"]) == 2
        assert max(v["value"] for v in down["violations"]) == 12
    assert len(asked) == 2


# Two equal routers lead from A to B, 10 each. By day 16 is offered, by night 8.
# Work on R1 leaves 10: it would lose 6 by day and nothing by night.
NIGHT = """
units: {time: s, rate: Gb/s, resolution: 1}
vars: {cycle: {values: [2, 1], every: 100, period: 200}}
network:
  nodes: {A: {}, B: {}, R1: {}, R2: {}}
  links:
    a1: {ends: [A, R1], capacity: 10}
    b1: {ends: [R1, B], capacity: 10}
    a2: {ends: [A, R2], capacity: 10}
    b2: {ends: [R2, B], capacity: 10}
domains:
  net: {nodes: '**', spf_delay: 0, drain: {hard: exclude},
        forwarding: {routing: shortest_paths, admission: none}}
maintenance:
  reboot: {select: {nodes: R1}, duration: 30, phases: [{effect: down}], gate: [safe]}
demands:
  d: {source: A, destination: B, rate: 8, scale: $cycle}
questions:
  safe: {questions: {fits: {type: placement, demands: '**', max_loss: 0}}}
  timed: {type: loss_over_time, demands: '**', horizon: 400, maintenance: [reboot]}
  shorter: {type: loss_over_time, demands: '**', horizon: 200, maintenance: [reboot]}
"""


def _night(demands=1, **vars):
    doc = yaml.safe_load(NIGHT)
    doc["vars"].update(vars)
    whole = doc["demands"]["d"]
    part = {**whole, "rate": whole["rate"] // demands}
    doc["demands"] = {f"d{i}": part for i in range(demands)}
    for node in doc["network"]["nodes"].values():
        node.update(detection_time=0, fib_update_time=0)
    return nm.build_model(doc)


def test_work_waits_for_the_demand_of_the_night():
    study = _time_study(_night())
    events = study.runs[0].events
    wait = _first_wait(events, "R1")
    (check,) = wait["reason"]["checks"]
    assert (wait["instant"], check["at"]) == (0, 0)
    assert [v["value"] for v in check["violations"]] == [6]
    assert _tasks(events, "task_start") == [("R1", 100)]
    assert _tasks(events, "task_end") == [("R1", 130)]
    assert study.value("lost", 0) == 0


@pytest.mark.parametrize(
    ("demands", "text"), [(1, "demand d0"), (4, "demand d0, d1, d2 and 1 more")]
)
def test_demands_that_step_together_share_a_line(demands, text):
    question = netlab.run(_night(demands), names="timed", workers=1)["timed"]
    shown, _ = timeline_facts(question.time_studies[0].runs[0], lambda *_: "")
    steps = [e["text"] for e in shown if e["text"].startswith("Next step")]
    # Boundaries at 100, 200 and 300, before the horizon of 400.
    assert steps == [f"Next step of {text}"] * 3


@pytest.fixture
def gated(monkeypatch):
    """Ask the gate about work on R1 at an instant, and count questions and solutions."""
    from netlab_sim.frontend import GateRequest
    from ngraph import frontend

    from netlab.simulation import _make_gate

    counts = {"ask": 0, "run": 0}

    def counted(name, call):
        def wrapped(*args, **kwargs):
            counts[name] += 1
            return call(*args, **kwargs)

        return wrapped

    ask, solved = nm.ask, {}
    monkeypatch.setattr(nm, "ask", counted("ask", ask))
    monkeypatch.setattr(frontend, "run", counted("run", frontend.run))

    def start(model, question="timed"):
        timed = ask(model, question)
        (plan,) = timed.time.maintenance
        (task,) = plan.tasks
        case = nm.TimeCaseResolver(model).resolve((), tasks=((task, 0),))
        gate = _make_gate(timed, solved, answers={}, results=None, workers=1)

        def lost(at):
            at = Fraction(at)
            found = gate(GateRequest(plan.gate, at, case, (), task, ((at, case),)))
            assert all(check["at"] == at for check in found)
            return [v["value"] for check in found for v in check["violations"]]

        return lost

    return start, counts


def test_the_gate_reads_the_demand_of_the_instant_and_solves_each_offer_once(gated):
    start, counts = gated
    lost = start(_night())
    # The horizon closes the second night, and no third day begins there.
    assert [lost(at) for at in (0, 99, 100, 199, 200, 300, 400)] == [
        [6],
        [6],
        [],
        [],
        [6],
        [],
        [],
    ]
    # Four stretches of equal demand, and two different offers in them.
    assert counts == {"ask": 4, "run": 2}


def test_constant_demand_is_asked_once(gated):
    start, counts = gated
    lost = start(_night(cycle=2))
    assert [lost(at) for at in (0, 100, 200, 400)] == [[6]] * 4
    assert counts == {"ask": 1, "run": 1}


def test_time_questions_share_what_the_gate_solved(gated):
    start, counts = gated
    model = _night()
    assert [start(model)(at) for at in (0, 100)] == [[6], []]
    # Its horizon ends the first night, which still has the offers of the night.
    assert [start(model, "shorter")(at) for at in (0, 100, 200)] == [[6], [], []]
    assert counts["run"] == 2


def test_gate_asks_about_the_later_phases_of_a_task():
    # Only B leads to D until C-D is repaired at 30. A soft drain keeps B in use,
    # and the hard one 20 later would lose all 8. So B may start at 30.
    doc = yaml.safe_load(UPGRADE.read_text())
    doc["domains"]["net"]["drain"]["soft"] = {"metric": 100}
    doc["failures"]["ed"] = {"links": "E-D"}
    del doc["questions"]["operating"]["questions"]["one-more"]["failures"]
    doc["maintenance"]["upgrade"].update(
        select={"nodes": "B"},
        phases=[{"drain": "soft"}, {"after": 20, "drain": "hard"}],
    )
    doc["questions"]["timed"]["outages"] = [
        {"failures": "cd", "start": 0, "end": 30},
        {"failures": "ed", "start": 0, "end": 200},
    ]
    study = _time_study(nm.build_model(doc))
    events = study.runs[0].events
    (check,) = _first_wait(events, "B")["reason"]["checks"]
    assert check["at"] == 20
    assert [violation["value"] for violation in check["violations"]] == [8]
    assert _tasks(events, "task_start") == [("B", 30)]
    assert study.value("lost", 0) == 0


def test_gate_asks_while_automation_drains_one_link_of_an_entry():
    # Links of one entry differ by their ends. S[1] is down from 10 to 900, and the
    # policy drains its link at 40. The 5 fit through S[2] alone, so S[3] starts
    # with its window.
    doc = {
        "units": {"time": "s", "resolution": 1},
        "network": {
            "nodes": {"A": {}, "D": {}, "S": {"count": 3}},
            "links": {
                "in": {"ends": ["A", "S"], "links": {"line": {"capacity": 10}}},
                "out": {"ends": ["S", "D"], "capacity": 10},
            },
        },
        "rules": [{"nodes": "**", "set": {"detection_time": 0, "fib_update_time": 0}}],
        "domains": {
            "net": {
                "nodes": "**",
                "spf_delay": 0,
                "forwarding": {"routing": "shortest_paths", "admission": "none"},
                "drain": {"soft": {"metric": 100}},
            }
        },
        "demands": {"d": {"source": "A", "destination": "D", "rate": 5}},
        "failures": {"broken": {"nodes": "S[1]"}},
        "health": {
            "alive": {
                "links": "in",
                "require": {"min_up": [{"links": "*", "limit": "100%"}]},
                "counts": ["failures"],
                "for": 30,
                "phases": [{"drain": "soft"}],
            }
        },
        "maintenance": {
            "work": {
                "select": {"nodes": "S[3]"},
                "duration": 100,
                "phases": [{"drain": "soft"}],
                "gate": ["safe"],
                "windows": [{"start": 200, "end": 500}],
            }
        },
        "questions": {
            "safe": {
                "questions": {
                    "fits": {"type": "placement", "demands": "d", "max_loss": 0}
                }
            },
            "timed": {
                "type": "loss_over_time",
                "demands": "d",
                "horizon": 1000,
                "maintenance": ["work"],
                "outages": [{"failures": "broken", "start": 10, "end": 900}],
            },
        },
    }
    events = _time_study(nm.build_model(doc)).runs[0].events
    drained = [
        (event["element"]["group"], event["instant"])
        for event in events
        if event["kind"] == "health_phase"
    ]
    link = {"link": "in", "ends": ("A", "S[1]")}
    assert drained == [(("alive", "links", link), 40)]
    assert _tasks(events, "task_start") == [("S[3]", 200)]
    assert _tasks(events, "task_end") == [("S[3]", 300)]


def _screen_run(run):
    study = ScreenStudy.from_runs([run])
    (observation,) = study.rows[0].observations
    return case_screen_view(
        study, ref=observation.ref.view(), load=lambda _: run, map=False
    )


def test_case_screen_shows_the_maintenance_gate_without_delivery_series(tmp_path):
    source = (
        Path(netlab.__file__).resolve().parents[1]
        / "netlab_ui/examples/gated_upgrade.yaml"
    )
    job = ModelJob(
        "gate",
        source,
        tmp_path / "gate.run.json",
        names="timed",
        workers=1,
        time_outputs=netlab.TimeSelection(),
    )
    run_jobs((job,))
    case = _screen_run(read_run(job.output))
    assert case["statement"]["lost"]["exact"] == "0/1"
    assert case["timeline"]["interval"] is None
    assert case["timeline"]["intervals"] == []
    events = case["timeline"]["events"]
    ends = [event for event in events if event["kind"] == "task_end"]
    assert [event["instant"]["exact"] for event in ends] == ["60/1", "120/1", "180/1"]
    assert [event["text"] for event in ends] == [
        f"Maintenance ended for upgrade on {node}" for node in ("B", "C", "E")
    ]
    assert any(
        event["text"] == "Maintenance waits for upgrade on C: gate operating/one-more, "
        "forecast loss for gold 8 Gb/s at 0 s in a case of one-link, limit 0 Gb/s"
        for event in events
    )
    details = case["statement"]["details"]
    # The run loses nothing, so its facts do not name a loss that a gate foresaw.
    assert not any("loss" in item for item in details)
    (group,) = case["timeline"]["tracks"]["groups"]
    assert [
        (wait["period"], wait["text"].partition(",")[0]) for wait in group["waits"]
    ] == [
        ("[0 s, 2 min)", "1 to 2 wait: gate operating/one-more"),
    ]
    assert any(item.startswith("Certified stable from ") for item in details)
    assert not any(item.startswith("Incomplete window.") for item in details)


@pytest.mark.timeout(120)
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
        "at": 10,
    }
    job = ModelJob(
        "refused", source, tmp_path / "refused.run.json", names="timed", workers=1
    )
    result = run_jobs((job,))[job.row]
    record = json.loads(job.output.read_text())
    assert read_run(job.output)["timed"].evidence == result["timed"].evidence
    (question,) = record["questions"]
    (answer,) = question["observation"]["document"]["answers"]
    (study,) = answer["result"]["studies"]
    (saved,) = study["runs"]
    assert saved["run"]["covered"] == [0, 10]
    case = _screen_run(read_run(job.output))
    details = case["statement"]["details"]
    assert "Incomplete window. Covered [0, 10) s of 200 s (gate refused)." in details
    assert any(
        item.startswith(
            "Maintenance stopped: gate operating/one-more refused: Write the address"
        )
        for item in details
    )
    assert not any(item.startswith("Certified stable from ") for item in details)
    assert saved["run"]["reason"]["checks"] == [
        {**reason, "places": [list(path) for path in reason["places"]]}
    ]
    assert _publish(job, with_wheel_identities(record)).reuse_key is None
    result = _cli(source, tmp_path / "cli")
    assert result.returncode == 1, result.stderr
    last = result.stderr.splitlines()[-1]
    assert last.startswith("refused: timed: gate_refused (")
    result = _cli(source, tmp_path / "machine", "--json")
    assert result.returncode == 1, result.stderr
    response = json.loads(result.stdout)
    assert response["ok"] is False
    (issue,) = response["issues"]
    assert (issue["rule"], issue["question"]) == ("incomplete-window", "timed")
    assert [instant["exact"] for instant in issue["window"]["covered"]] == [
        "0/1",
        "10/1",
    ]
    assert issue["window"]["horizon"]["exact"] == "200/1"


@pytest.mark.parametrize("command", [1, 3, 4, 6])
def test_documented_answers(documented_time_run, command):
    text, example, _ = documented_time_run
    result = example(command)
    assert result.returncode == 0, result.stderr
    assert result.stdout == _examples(text, "bash")[command][1]


def test_gated_cli_writes_the_same_e10_as_python(tmp_path, documented_time_run):
    _, example, out = documented_time_run
    response = example(2)
    assert response.returncode == 0, response.stderr
    cli = json.loads((out / "gated_upgrade.run.json").read_text())
    job = ModelJob(
        "gated_upgrade", UPGRADE, tmp_path / "direct.json", names="timed", workers=1
    )
    run_jobs((job,))
    python = json.loads(job.output.read_text())
    assert cli["questions"][0]["observation"] == python["questions"][0]["observation"]
    (answer,) = cli["questions"][0]["observation"]["document"]["answers"]
    (run,) = answer["result"]["studies"][0]["runs"]
    assert _tasks(run["events"], "task_start") == [("B", 0), ("C", 60), ("E", 120)]
    # A task waits for the reason that the events give, with the demands of its bound.
    (saved,) = read_run(job.output)["timed"].time_studies[0].runs
    waiting = next(task for task in saved.tasks if "C" in str(task.target))
    (wait,) = waiting.waits
    told = _first_wait(saved.events, "C")["reason"]
    assert wait.reason["checks"][0]["violations"] == told["checks"][0]["violations"]
    assert [row["demands"] for row in told["checks"][0]["violations"]] == ["gold"] * 2


@pytest.mark.timeout(120)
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
            source,
            tmp_path / f"python{seed}.json",
            names="/timed",
            coordinates={"seed": seed},
            time_seed=seed,
        )
        for seed in (3, 4)
    ]
    run_jobs(jobs)
    python = {job.row: json.loads(job.output.read_text()) for job in jobs}
    observations = []
    for attempt in range(2):
        if attempt:
            out.rename(tmp_path / "previous")
        command = example(5)
        assert command.returncode == 0, command.stderr
        assert command.stdout.splitlines() == [
            "drawn_time__seed3 seed=3",
            "  timed  lost 8 Gb, stable from 0 s [draw seeds: 3]",
            "         lost for 4 s, at most 2 Gb/s",
            "  build/time/drawn_time__seed3.run.json",
            "drawn_time__seed4 seed=4",
            "  timed  lost 8 Gb, stable from 0 s "
            "(worst: case 1, link ab down) [draw seeds: 4]",
            "         lost for 4 s, at most 2 Gb/s",
            "  build/time/drawn_time__seed4.run.json",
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
            opened = read_run(out / f"{job.row}.run.json")
            assert opened["/timed"].failure_seeds == (seed,)
            (input_file,) = opened.input_files
            assert input_file["path"] == "tests/data/models/drawn_time.yaml"
            source_sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
            assert input_file["sha256"] == f"sha256:{source_sha256}"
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
                {
                    "worst_loss": 8,
                    "weighted_loss": str(mean),
                    "largest_convergence": None,
                }
            ]
            proof = replace(job, output=tmp_path / f"installed-{seed}.json")
            key = _publish(proof, with_wheel_identities(record)).reuse_key
            assert key
            assert (
                key == _publish(proof, with_wheel_identities(python[job.row])).reuse_key
            )
            keys.add(key)
            observed.append(answer)
        assert len(keys) == 2
        observations.append(observed)
    assert observations[0] == observations[1]

    # Changing both recorded seed copies still disagrees with the effective model.
    changed = deepcopy(records[0])
    (outcome,) = changed["questions"]
    observation = outcome["observation"]
    document = observation["document"]
    (study,) = document["answers"][0]["result"]["studies"]
    study["seed"] = 4
    outcome["failure_seeds"] = outcome["expected"]["failure_seeds"] = [4]
    outcome["expected"]["answer_sha256"] = fingerprint(document)
    del changed["content_sha256"]
    changed["content_sha256"] = fingerprint(changed)
    tampered = tmp_path / "wrong-seed.json"
    tampered.write_text(json.dumps(changed))
    with pytest.raises(
        ValueError,
        match="Question 'timed': .*study.seed does not match the effective model",
    ):
        read_run(tampered)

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
        outputs=StaticSelection(**settings["outputs"]),
        timeout=settings["timeout"],
    )
    result = run_jobs([replay])[replay.row]
    repeated = json.loads(replay.output.read_text())
    assert (
        result["timed"].failure_seeds == read_run(replay.output)["timed"].failure_seeds
    )
    assert [q["observation"] for q in repeated["questions"]] == [
        q["observation"] for q in recorded["questions"]
    ]


def test_a_seeded_model_draws_only_its_drawn_time_questions_anew(tmp_path):
    model = nm.read_model(DRAWN)

    def counts(record):
        # Each answer belongs to the model the record asked, seeded or not.
        question = record["timed"]
        (answer,) = nm.project_answers(
            record.model,
            (question.answer,),
            versions={"netlab-sim": version("netlab-sim")},
        )["answers"]
        (study,) = answer["result"]["studies"]
        return [r["case"]["count"] for r in study["runs"]]

    assert counts(netlab.run(model, workers=1)) == [0, 3, 1]
    assert counts(netlab.run(model.with_seed("timed", 0), workers=1)) == [0, 2, 2]
    record = netlab.run(model.with_seed("timed", 3), workers=1)
    question = record["timed"]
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
    seeded = preview(ModelJob("mixed", path, tmp_path / "unused.json", time_seed=3))
    mixed = netlab.run(seeded, workers=1)
    assert [
        (name, mixed[name].status, mixed[name].failure_seeds) for name in mixed
    ] == [
        ("exact", "answered", (None,)),
        ("static", "answered", (9,)),
        ("timed", "answered", (3,)),
    ]


@pytest.mark.parametrize("seeds", [(3,), (3, 4)])
def test_seeded_question_errors_keep_original_places_and_row_context(tmp_path, seeds):
    authored = yaml.safe_load(DRAWN.read_text())
    authored["questions"]["bad"] = {"type": "placement"}
    source = tmp_path / "mixed.yaml"
    source.write_text(yaml.safe_dump(authored), encoding="utf-8")
    out = tmp_path / "out"
    args = [
        sys.executable,
        "-B",
        "-m",
        "netlab.cli",
        "run",
        str(source),
        "--seeds",
        *map(str, seeds),
        "--output-dir",
        str(out),
        "--json",
    ]
    result = subprocess.run(args, capture_output=True, text=True, timeout=60)
    assert result.returncode == 1, result.stderr
    response = json.loads(result.stdout)
    assert response["ok"] is False
    assert len(response["issues"]) == len(response["data"]["rows"]) == len(seeds)
    for seed, issue, row in zip(
        seeds, response["issues"], response["data"]["rows"], strict=True
    ):
        name = f"mixed__seed{seed}"
        assert row["row"] == issue["row"] == name
        assert issue["seed"] == str(seed)
        assert (issue["question"], issue["places"][0]["source"]) == (
            "bad",
            str(source),
        )
        assert issue["places"][0]["line"] > 0
        assert f"{name}: bad:" in result.stderr
        timed = next(q for q in row["questions"] if q["name"] == "timed")
        assert timed["failure_seeds"] == [str(seed)]


@pytest.mark.parametrize("offset", [0.1, Fraction(1, 10)])
def test_run_record_checks_capture_offsets_and_metrics_independently(
    tmp_path, monkeypatch, offset
):
    from netlab import TimeSelection
    from netlab.metrics import time

    source = MODELS / "timed_outage.yaml"
    job = ModelJob(
        "offset",
        source,
        tmp_path / "offset.json",
        workers=1,
        names="/timed",
        time_outputs=TimeSelection(delivery=True, tables_at=(offset,)),
    )
    result = run_jobs([job])[job.row]
    reopened = read_run(job.output)

    def already_checked(*_):
        pytest.fail("reading published metrics repeated the time reduction")

    with monkeypatch.context() as patch:
        patch.setattr(time, "_study_metrics", already_checked)
        for checked in (result, reopened):
            (study,) = checked["timed"].time_studies
            (instant,) = study.runs[0].tables_at
            assert instant.instant.amount == Fraction(offset)
            assert checked.time_outputs["tables_at"] == (Fraction(offset),)
            assert study.worst_loss.amount == 4
            assert study.largest_convergence is None
            assert study.runs[0].stable_from.amount == 3

    valid = json.loads(job.output.read_text())
    wrong_offset = deepcopy(valid)
    wrong_offset["settings"]["time_outputs"]["tables_at"][0] = (
        "1/10" if type(offset) is float else 0.1
    )
    wrong_metric = deepcopy(valid)
    (outcome,) = wrong_metric["questions"]
    metrics = outcome["observation"]["time_metrics"]
    metrics[0]["worst_loss"] = 5
    outcome["expected"]["metrics_sha256"] = fingerprint(metrics)
    for record, problem in (
        (wrong_offset, "tables_at does not match settings.time_outputs"),
        (wrong_metric, "observation.time_metrics does not match the answer"),
    ):
        del record["content_sha256"]
        record["content_sha256"] = fingerprint(record)
        job.output.write_text(json.dumps(record))
        with pytest.raises(ValueError, match=problem):
            read_run(job.output)
