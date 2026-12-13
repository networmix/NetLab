"""Independent NetLab time run, publication and metrics witnesses."""

import builtins
import json
import re
import subprocess
import sys
from copy import deepcopy
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

import netlab_model as nm
import pytest
import yaml

import netlab
from netlab.cli import _show_jobs
from netlab.jobs import ModelJob, _publish, _run_job, run_jobs
from netlab.run_record import check_observations, run_key
from netlab.simulation import run_model
from tests.record_samples import with_wheel_identities


@pytest.fixture
def two_nodes():
    # One path carries 2. A two-second outage loses 4 and its end restores
    # delivery at 3. No routing timers run beyond the events.
    fixture = Path(__file__).parent / "data/models/timed_outage.yaml"
    return yaml.safe_load(fixture.read_text())


@pytest.fixture
def sim():
    pytest.importorskip("netlab_sim")
    from netlab_sim import frontend

    return frontend


def test_cli_refused_question_exits_one(two_nodes, tmp_path):
    two_nodes["questions"] = {
        "missing-table": {
            "type": "placement",
            "demands": "gold",
            "forwarding": {"table": "missing"},
        },
    }
    source = tmp_path / "refused.yaml"
    source.write_text(yaml.safe_dump(two_nodes))
    result = subprocess.run(
        [
            str(Path(sys.executable).parent / "netlab"),
            "run",
            str(source),
            "--output-dir",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 1, result.stderr
    assert result.stderr.startswith(
        "missing-table: Write the address of one forwarding result. 'missing' names no result"
    )
    record = json.loads((tmp_path / "refused.run.json").read_text())
    assert record["status"] == "completed"
    assert [(q["name"], q["status"]) for q in record["questions"]] == [
        ("missing-table", "refused")
    ]


def test_cli_rejects_bad_seeds_with_the_specific_reason(tmp_path):
    source = Path(__file__).parent / "data/models/drawn_time.yaml"
    out = tmp_path / "invalid"
    reason = "--seeds requires distinct non-negative integers"
    for args, message in (
        (("3", "3"), reason),
        (("-1",), reason),
        (("3.5",), "argument --seeds: invalid int value: '3.5'"),
    ):
        result = subprocess.run(
            [
                str(Path(sys.executable).parent / "netlab"),
                "run",
                str(source),
                "--output-dir",
                str(out),
                "--seeds",
                *args,
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert result.returncode == 2
        assert result.stderr.splitlines()[-1] == f"netlab run: error: {message}"
    assert not out.exists()


def test_time_dispatch_uses_real_engines_and_exact_offsets(two_nodes, sim, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Model execution attempted an external command")

    monkeypatch.setattr(subprocess, "Popen", forbidden)
    record = run_model(
        nm.build_model(two_nodes),
        workers=1,
        time_outputs=sim.Outputs(delivery=True, tables_at=(Fraction(1, 2), 3)),
    )
    static, timed = record.questions
    assert static.answer.studies[0].leaf_value("delivered", 0) == [2]
    (study,) = timed.answer.studies
    assert (timed.status, timed.failure_seeds) == ("answered", (None,))
    assert study.value("lost", 0) == 4
    assert study.value("convergence", 0) == 3
    assert study.value("downtime", 0) == (2,)
    (row,) = study.runs
    assert (row.run["status"], row.covered) == ("converged", (0, 4))
    assert [(item["interval"], item["delivered"]) for item in row.delivery] == [
        ((0, 1), 2),
        ((1, 3), 0),
        ((3, 4), 2),
    ]
    assert [entry["instant"] for entry in row.tables_at] == [Fraction(1, 2), 3]
    assert all("table" in entry for entry in row.tables_at)


def test_missing_sim_is_reported_before_any_question_is_asked(monkeypatch):
    imported = builtins.__import__
    attempts = []

    def no_sim(name, *args, **kwargs):
        if name == "netlab_sim.frontend":
            attempts.append(name)
            raise ModuleNotFoundError("No module named 'netlab_sim'", name="netlab_sim")
        return imported(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_sim)
    source = Path(__file__).parent / "data/models/timed_outage.yaml"
    model = nm.read_model(source)
    (static,) = run_model(model, names="static", workers=1).questions
    assert static.status == "answered"
    assert not attempts

    def forbidden(*args, **kwargs):
        pytest.fail("Missing-Sim preflight allowed a question to start")

    monkeypatch.setattr(nm, "ask", forbidden)
    record = run_model(model, workers=1)
    assert len(attempts) == 1
    assert not record.questions
    (issue,) = record.refusals
    assert (issue.rule, issue.elements) == ("missing-sim", ("timed",))
    assert (
        issue.message
        == "Question 'timed' requires NetLab-Sim. Run `pip install 'netlab[sim]'`"
    )
    (place,) = issue.places
    line = source.read_text().splitlines().index("    type: loss_over_time") + 1
    assert (place.source, place.line, place.key_path) == (
        str(source),
        line,
        ("questions", "timed", "type"),
    )


def test_refused_time_question_does_not_discard_static_or_time_answers(two_nodes, sim):
    two_nodes["questions"]["a-short"] = {
        "type": "loss_over_time",
        "demands": "gold",
        "horizon": 1,
    }
    refusal, static, timed = run_model(
        nm.build_model(two_nodes), workers=1, time_outputs=sim.Outputs(tables_at=(2,))
    ).questions
    assert refusal.status == "refused"
    (issue,) = refusal.refusals
    assert (issue.rule, issue.elements) == ("invalid-time-run", ("a-short",))
    assert (
        issue.message
        == "outputs.tables_at[0]: expected a distinct offset in [0, horizon)"
    )
    assert static.answer.studies[0].leaf_value("delivered", 0) == [2]
    assert timed.answer.studies[0].value("lost", 0) == 4


def test_time_outputs_are_not_silently_ignored(two_nodes, sim, tmp_path):
    refusal = run_model(
        nm.build_model(two_nodes), names="static", time_outputs=sim.Outputs()
    )
    assert not refusal.questions
    assert refusal.refusals[0].rule == "unused-time-outputs"
    # NetLab-Sim checks its outputs when they are made; NetLab adds no check.
    with pytest.raises(
        ValueError, match="outputs.delivery: expected True or False, got 1"
    ):
        sim.Outputs(delivery=1)
    job = ModelJob(
        "bad", two_nodes, tmp_path / "bad.json", time_outputs={"delivery": True}
    )
    record = run_jobs((job,))[job.row]
    assert record["status"] == "refused"
    assert "time_outputs must be NetLab-Sim Outputs" in record["issues"][0]["message"]


def _row(loss, convergence, *, case, coverage=4):
    return {
        "case": case,
        "run": {"horizon": 4, "covered": [0, coverage]},
        "loss": [{"period": [0, coverage], "volume": loss}],
        "convergence": {"start": convergence},
    }


@pytest.mark.parametrize("weights", [("chance", "1/4", "3/4"), ("count", 1, 3)])
def test_time_metrics_are_exact_and_use_only_the_population(weights):
    from netlab.metrics.time import TimeMetrics, _study_metrics

    key, w1, w2 = weights
    one = _row(4, 0, case={key: w1})
    two = _row(8, "5/2", case={key: w2})
    control = _row(100, None, case={key: 0})
    assert _study_metrics({"runs": [control, one, two]}) == TimeMetrics(
        8, 7, Fraction(5, 2)
    )
    assert _study_metrics({"runs": [one, {**two, "convergence": {}}]}) == TimeMetrics(
        8, 7, None
    )
    short = _row(8, None, case={key: w2}, coverage=3)
    assert _study_metrics({"runs": [one, short]}) == TimeMetrics(None, None, None)
    first = _row("1/2", 0, case={key: w1})
    second = _row("3/2", 0, case={key: w2})
    fractional = _study_metrics({"runs": [first, second]})
    assert fractional == TimeMetrics(Fraction(3, 2), Fraction(5, 4), 0)
    assert type(fractional.weighted_loss) is Fraction
    zero = _row(0, 0, case={key: 1})
    assert _study_metrics({"runs": [zero]}) == TimeMetrics(0, 0, 0)
    assert _study_metrics({"runs": [control]}) == TimeMetrics(None, None, None)
    assert _study_metrics({"runs": []}) == TimeMetrics(None, None, None)


def test_a_record_with_a_static_and_a_timed_answer_reads_through_a_study(
    two_nodes, sim, tmp_path
):
    # Each row answers the placement and the timed outage in one record; a
    # study reads the placement as from a row without the timed answer.
    report = {
        "metrics": ["delivered"],
        "placement": "static",
        "axis": "rate",
        "baseline": 2,
        "claims": {
            "gain": {"variant": 4, "metric": "delivered", "normalization": "ratio"}
        },
        "family": ["gain"],
        "significance": 0.05,
    }
    settings = netlab.readings(report)
    rows = []
    for rate in (2, 4):
        model = deepcopy(two_nodes)
        model["demands"]["gold"]["rate"] = rate
        rows.append(
            ModelJob(
                str(rate),
                model,
                tmp_path / f"{rate}.json",
                names=("static", "timed"),
                coordinates={"rate": rate},
                workers=1,
                **settings,
            )
        )
    records = run_jobs(rows)
    for job in rows:
        record = records[job.row]
        assert [(q["name"], q["status"]) for q in record["questions"]] == [
            ("static", "answered"),
            ("timed", "answered"),
        ]
        assert json.loads(job.output.read_text()) == record
        (delivered,) = netlab.measure(record, report=report).values()
        assert delivered["status"] == "established"
        assert delivered["value"]["amount"] == int(job.row)
    result = netlab.compare(rows, records, report=report)
    assert result["pairs"] == (("2", "4"),)
    assert result["claims"]["gain"]["estimate"] == 2
    for record in records.values():
        # The row's metric versions stay as the report gave them; the time
        # metrics' version is the record's own.
        assert record["provenance"]["metrics"] == settings["metrics"]
        assert record["provenance"]["time_metrics_version"] == "1"


@pytest.mark.parametrize("version", ["1", "99"])
def test_a_requested_time_metrics_version_is_the_implementations(
    two_nodes, sim, tmp_path, version
):
    job = ModelJob(
        "declared",
        two_nodes,
        tmp_path / "declared.json",
        names=("timed",),
        workers=1,
        metrics={"time_metrics": version},
    )
    record = run_jobs((job,))[job.row]
    assert json.loads(job.output.read_text()) == record
    if version == "1":
        assert record["status"] == "completed", record["issues"]
        assert record["provenance"]["metrics"] == {"time_metrics": "1"}
        assert record["provenance"]["time_metrics_version"] == "1"
        assert run_key(with_wheel_identities(record))
        return
    # A version NetLab does not implement is refused before anything runs.
    assert record["status"] == "refused"
    assert "provenance" not in record and record["reuse_key"] is None
    (issue,) = record["issues"]
    assert (issue["rule"], issue["message"]) == (
        "process-input",
        "time_metrics version does not match the implementation",
    )
    assert issue["places"][0]["key_path"] == ["metrics", "time_metrics"]


@pytest.fixture
def mixed(two_nodes, sim, tmp_path):
    """One record with the static and the timed answer of the outage model."""
    job = ModelJob("both", two_nodes, tmp_path / "both.json", workers=1)
    record = run_jobs((job,))[job.row]
    assert record["status"] == "completed", record["issues"]
    return record


@pytest.mark.parametrize(
    ("question", "path"),
    [
        *(
            (question, path)
            for question in ("static", "timed")
            for path in (
                "observation.kind",
                "observation.document",
                "expected.kind",
                "expected.answer_sha256",
                "failure_seeds",
            )
        ),
        ("timed", "observation.time_metrics"),
        ("timed", "expected.failure_seeds"),
        ("timed", "expected.metrics_sha256"),
    ],
)
def test_a_missing_record_field_names_its_question_and_path(mixed, question, path):
    from netlab.metrics.model import placement_bandwidth

    damaged = deepcopy(mixed)
    (outcome,) = [q for q in damaged["questions"] if q["name"] == question]
    *owners, field = path.split(".")
    owner = outcome
    for key in owners:
        owner = owner[key]
    del owner[field]
    message = f"Question '{question}': {path} is missing or invalid"
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        check_observations(damaged)
    # A reader refuses the record with the same message.
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        placement_bandwidth(damaged, "static", probabilities=())
    assert run_key(with_wheel_identities(damaged)) is None


def test_a_reuse_key_needs_the_time_metrics_version_as_text(mixed):
    assert run_key(with_wheel_identities(mixed))
    for version in (None, "", True, 1, {"x": 1}, ["1"]):
        changed = deepcopy(mixed)
        if version is None:
            del changed["provenance"]["time_metrics_version"]
        else:
            changed["provenance"]["time_metrics_version"] = version
        assert run_key(with_wheel_identities(changed)) is None, version


def test_time_metrics_check_the_answers_document_first(sim):
    from importlib.metadata import version

    from netlab_model import project_answers, read_model

    from netlab.metrics.time import TimeMetrics, time_metrics

    model = read_model(Path(__file__).parent / "data/models/timed_outage.yaml")
    record = run_model(model, names=("timed",), time_outputs=sim.Outputs(delivery=True))
    (question,) = record.questions
    document = project_answers(
        model, (question.answer,), versions={"netlab-sim": version("netlab-sim")}
    )
    # 2 Gb/s lost over [1, 3): 4 Gb, stable again at 3 s.
    assert time_metrics(document) == {"timed": [TimeMetrics(4, 4, 3)]}
    # Without its loss evidence the run still has downtime: NetLab-Model
    # refuses the document instead of reading no loss.
    changed = deepcopy(document)
    for run in changed["answers"][0]["result"]["studies"][0]["runs"]:
        run["loss"] = []
    with pytest.raises(
        ValueError, match=r"covered-period loss row .*runs/\[0\]/loss\)"
    ):
        time_metrics(changed)


def test_time_job_publishes_valid_reads_and_capture_provenance(
    two_nodes, sim, tmp_path
):
    job = ModelJob(
        "outage",
        two_nodes,
        tmp_path / "run.json",
        names="timed",
        workers=1,
        time_outputs=sim.Outputs(delivery=True, tables_at=(3, Fraction(1, 2))),
    )
    record = run_jobs((job,))[job.row]
    assert json.loads(job.output.read_text()) == record
    assert record["status"] == "completed", record["issues"]
    check_observations(record)
    (timed,) = record["questions"]
    observation = timed["observation"]
    assert observation["kind"] == "loss_over_time"
    assert observation["time_metrics"] == [
        {"worst_loss": 4, "weighted_loss": "4", "largest_convergence": 3}
    ]
    assert record["provenance"]["time_metrics_version"] == "1"
    assert record["provenance"]["metrics"] == {}
    assert "netlab-sim" in record["provenance"]["packages"]
    (answer,) = observation["document"]["answers"]
    (study,) = answer["result"]["studies"]
    (row,) = study["runs"]
    assert row["loss"][0]["volume"] == 4
    assert row["run"]["covered"] == [0, 4]
    captures = record["provenance"]["time_captures"]
    assert [capture["moment"] for capture in captures] == [3, "1/2"]
    for capture in captures:
        note = study["records"][capture["name"]]
        assert capture["producer"] == "netlab-sim"
        assert capture["case"] == {
            "down": [],
            "circuits": [],
            "drain": {"soft": [], "hard": []},
        }
        assert capture["time_unit"] == "s"
        assert capture["context"] == row["context"]
        assert (
            capture["content_sha256"]
            == sha256(json.dumps(note, sort_keys=True).encode()).hexdigest()
        )
    path = tmp_path / "effective.yaml"
    path.write_text(record["provenance"]["model"]["document"], encoding="utf-8")
    settings = record["settings"]
    selected = settings["time_outputs"]
    replay = ModelJob(
        record["row"],
        path,
        tmp_path / "replay.json",
        names=tuple(settings["names"]),
        workers=settings["workers"],
        time_outputs=sim.Outputs(
            delivery=selected["delivery"],
            tables_at=tuple(
                Fraction(v) if isinstance(v, str) else v for v in selected["tables_at"]
            ),
        ),
    )
    repeated = run_jobs([replay])[replay.row]
    assert repeated["questions"][0]["observation"] == observation
    reusable = with_wheel_identities(record)
    assert run_key(reusable)
    for damaged in (
        lambda value: value["settings"]["time_outputs"].update(delivery=False),
        lambda value: value["questions"][0].update(failure_seeds=[4]),
        lambda value: value["provenance"]["packages"].pop("netlab-sim"),
        lambda value: value["provenance"]["time_captures"].pop(),
        lambda value: value["questions"][0]["observation"]["time_metrics"].clear(),
    ):
        copy = deepcopy(reusable)
        damaged(copy)
        assert run_key(copy) is None


def test_published_control_case_contains_only_outages_active_at_zero(sim, tmp_path):
    source = Path(__file__).parent / "data/models/drawn_time.yaml"
    doc = yaml.safe_load(source.read_text())
    doc["failures"].update(initial={"links": "bc"}, later={"links": "ab"})
    doc["questions"]["timed"]["outages"] = [
        {"failures": "initial", "start": 0, "end": 1},
        {"failures": "later", "start": 2, "end": 3},
    ]
    job = ModelJob("outages", doc, tmp_path / "outages.json", workers=1)
    run_jobs((job,))
    record = json.loads(job.output.read_text())
    assert record["status"] == "completed", record["issues"]
    check_observations(record)
    (timed,) = record["questions"][0]["observation"]["document"]["answers"]
    (study,) = timed["result"]["studies"]
    (control,) = (row for row in study["runs"] if row["context"].get("control"))
    assert control["case"] == {
        "down": {"nodes": [], "links": [{"link": "bc"}], "edges": []},
        "drop": {"nodes": [], "links": [], "edges": []},
        "circuits": [],
        "causes": [{"failure": "initial", "effect": "down", "element": {"link": "bc"}}],
        "count": 0,
    }
    later = {"failure": "later", "effect": "down", "element": {"link": "ab"}}
    assert [
        (event["kind"], event["instant"], event["cause"])
        for event in control["events"]
        if event["kind"] in ("outage_start", "outage_end")
        and event["cause"]["cause"]["failure"] == "later"
    ] == [
        ("outage_start", 2, {"cause": later, "interval": [2, 3]}),
        ("outage_end", 3, {"cause": later, "interval": [2, 3]}),
    ]


def test_the_command_checks_a_row_of_time_questions(two_nodes, sim, tmp_path, capsys):
    # A time question prints no line of its own; the command still checks
    # the record before it reports success.
    job = ModelJob(
        "outage",
        two_nodes,
        tmp_path / "run.json",
        names="timed",
        workers=1,
        time_outputs=sim.Outputs(delivery=True, tables_at=(3, Fraction(1, 2))),
    )
    record = run_jobs((job,))[job.row]
    _show_jobs([job], {job.row: record}, identify_rows=False)
    assert capsys.readouterr() == (f"{job.output}\n", "")
    assert record["provenance"]["time_captures"]
    record["provenance"]["time_captures"] = []
    with pytest.raises(SystemExit):
        _show_jobs([job], {job.row: record}, identify_rows=False)
    assert capsys.readouterr() == (
        f"{job.output}\n",
        "Time capture provenance does not match observations\n",
    )


def test_stopped_time_answer_is_published_but_not_reusable(
    two_nodes, sim, tmp_path, monkeypatch
):
    real_run = sim.run

    def short(request, **kwargs):
        return real_run(request, event_budget=1, **kwargs)

    monkeypatch.setattr(sim, "run", short)
    job = ModelJob("short", two_nodes, tmp_path / "short.json", names=("timed",))
    record = _publish(job, _run_job(job))
    assert json.loads(job.output.read_text()) == record
    assert record["status"] == "completed", record["issues"]
    (question,) = record["questions"]
    observation = question["observation"]
    (answer,) = observation["document"]["answers"]
    (study,) = answer["result"]["studies"]
    (row,) = study["runs"]
    assert row["run"]["status"] == "budget_exceeded"
    assert row["run"]["covered"] == [0, 1]
    assert observation["time_metrics"] == [
        {"worst_loss": None, "weighted_loss": None, "largest_convergence": None}
    ]
    with pytest.raises(ValueError, match="incomplete time window"):
        check_observations(record)
    assert run_key(with_wheel_identities(record)) is None
    # The readings of the row's other questions still accept it.
    check_observations(record, complete=False)


def test_sim_hint_runs_the_same_ungated_python_job(two_nodes, sim, tmp_path):
    source = tmp_path / "one_link.yaml"
    source.write_text(yaml.safe_dump(two_nodes))
    root = Path(__file__).resolve().parents[1]
    hint = subprocess.run(
        [str(Path(sys.executable).parent / "netlab-sim"), "run", str(source)],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert hint.returncode == 1, hint.stderr
    error = hint.stderr
    assert "use `netlab run`" in error
    command, subcommand = error.split("use `", 1)[1].split("`", 1)[0].split()
    cli_process = subprocess.run(
        [
            str(Path(sys.executable).parent / command),
            subcommand,
            str(source),
            "--output-dir",
            str(tmp_path / "cli"),
        ],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=15,
    )
    path = tmp_path / "cli" / "one_link.run.json"
    assert cli_process.returncode == 0, cli_process.stderr
    assert cli_process.stdout.strip() == str(path)
    cli = json.loads(path.read_text())
    job = ModelJob("one_link", source, tmp_path / "python.json")
    python = run_jobs((job,))[job.row]
    for record in (cli, python):
        assert record["duration"] >= 0
        for question in record["questions"]:
            assert question.pop("duration") >= 0
    assert cli["settings"] == python["settings"]
    assert cli["provenance"]["model"] == python["provenance"]["model"]
    assert cli["questions"] == python["questions"]
