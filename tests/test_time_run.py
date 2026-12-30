"""Independent NetLab time run, publication and metrics witnesses."""

import json
import re
import subprocess
import sys
import tomllib
from copy import deepcopy
from dataclasses import asdict, replace
from fractions import Fraction
from hashlib import sha256
from importlib import import_module
from pathlib import Path

import netlab_model as nm
import pytest
import yaml
from netlab_model import fraction_text

import netlab
from netlab import ModelJob, PublicationError, TimeSelection, read_run, run, run_jobs
from netlab.artifacts import fingerprint
from netlab.jobs import _publish, _run_job, _SealedJob, _solve_and_seal
from netlab.results import Quantity, _read_time_settings, _time_settings, _time_study
from netlab.views import screen_summary
from tests.record_samples import answer_text, reusable, with_wheel_identities


@pytest.fixture
def two_nodes():
    # One path carries 2. A two-second outage loses 4 and its end restores
    # delivery at 3. No routing timers run beyond the events.
    fixture = Path(__file__).parent / "data/models/timed_outage.yaml"
    return yaml.safe_load(fixture.read_text())


def test_time_study_reads_long_exact_metrics(two_nodes):
    denominator = 10**6000 + 1
    expected = Fraction(denominator - 1, denominator)
    encoded = fraction_text(expected)
    study = {"runs": [{"run": {"time_unit": "s", "rate_unit": "Gb/s"}, "context": {}}]}
    found = _time_study(
        {},
        study,
        nm.build_model(two_nodes),
        None,
        worst_loss=encoded,
        weighted_loss=encoded,
        largest_convergence=encoded,
    )
    assert found.worst_loss == found.weighted_loss == Quantity(expected, ("Gb/s", "s"))
    assert found.largest_convergence == Quantity(expected, "s")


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
        timeout=60,
    )
    assert result.returncode == 1, result.stderr
    assert result.stderr.splitlines()[-1].startswith(
        "refused: missing-table: Write the address of one forwarding result. 'missing' names no result"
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
            timeout=60,
        )
        assert result.returncode == 2
        assert result.stderr.splitlines()[-1] == f"netlab run: error: {message}"
    assert not out.exists()


@pytest.mark.parametrize("time_unit", ["s", "ms"])
def test_time_dispatch_uses_real_engines_and_exact_offsets(
    two_nodes, sim, monkeypatch, time_unit
):
    def forbidden(*args, **kwargs):
        pytest.fail("Model execution attempted an external command")

    monkeypatch.setattr(subprocess, "Popen", forbidden)
    two_nodes["units"].update(rate="Gb/s", time=time_unit)
    record = run(
        nm.build_model(two_nodes),
        workers=1,
        time_outputs=TimeSelection(delivery=True, tables_at=(Fraction(1, 2), 3)),
    )
    static, timed = record["static"], record["timed"]
    assert static.answer.studies[0].leaf_value("delivered", 0) == [2]
    (study,) = timed.answer.studies
    assert (timed.status, timed.failure_seeds) == ("answered", (None,))
    assert study.value("lost", 0) == 4
    assert study.value("stable_from", 0) == 3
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
    assert timed.cases == static.time_studies == ()
    (measured,) = timed.time_studies
    (observed,) = measured.runs
    assert (observed.status, observed.index, observed.occurrence, observed.control) == (
        "converged",
        0,
        None,
        False,
    )
    assert observed.study is observed.task is observed.reason is None
    assert (observed.weight_kind, observed.weight) == ("chance", Fraction(1))
    assert (measured.seed, measured.iterations) == (None, None)
    assert (
        measured.worst_loss
        == measured.weighted_loss
        == observed.lost
        == Quantity(Fraction(4), ("Gb/s", time_unit))
    )
    assert observed.stable_from == Quantity(Fraction(3), time_unit)
    # The outage starts later than the run, and no routing changes were asked for.
    assert observed.convergence.gap.kind == "not_recorded"
    assert measured.largest_convergence is None
    assert observed.covered == (
        Quantity(Fraction(0), time_unit),
        Quantity(Fraction(4), time_unit),
    )
    assert observed.horizon == Quantity(Fraction(4), time_unit)
    assert [entry.instant for entry in observed.tables_at] == [
        Quantity(Fraction(1, 2), time_unit),
        Quantity(Fraction(3), time_unit),
    ]
    assert all(
        entry.status == "recorded" and entry.table for entry in observed.tables_at
    )
    assert [
        (entry.demand, entry.expansion, entry.delivered) for entry in observed.delivery
    ] == [("gold", 0, Quantity(Fraction(amount), "Gb/s")) for amount in (2, 0, 2)]


def _install(site, module, version, *requires, files=True, record=True):
    """Lay out what pip leaves of a wheel, with a link to the package under test."""
    info = site / f"{module}-{version}.dist-info"
    info.mkdir()
    name = module.replace("_", "-")
    lines = ["Metadata-Version: 2.4", f"Name: {name}", f"Version: {version}"]
    lines += [f"Requires-Dist: {requirement}" for requirement in requires]
    (info / "METADATA").write_text("\n".join(lines) + "\n")
    if record:
        (info / "RECORD").write_text(f"{module}/__init__.py,,\n")
    if files:
        (site / module).symlink_to(Path(import_module(module).__file__).parent)


NEEDED_SIM = "netlab-sim<0.8,>=0.7.2"


@pytest.mark.parametrize("version", ["0.6.9", "0.7.1", "0.8", "0.8.0", "0.10.0"])
def test_a_time_question_refuses_a_sim_of_another_version(
    monkeypatch, tmp_path, sim, version
):
    _install(tmp_path, "netlab", "0.99.0", "numpy>=1.24", NEEDED_SIM)
    _install(tmp_path, "netlab_sim", version)
    monkeypatch.syspath_prepend(tmp_path)
    # An old Sim can fail while it is imported, before it says anything.
    monkeypatch.setitem(sys.modules, "netlab_sim.frontend", None)
    model = nm.read_model(Path(__file__).parent / "data/models/timed_outage.yaml")
    assert run(model, names="static", workers=1).status == "completed"
    record = run(model, names="timed", workers=1)
    assert record.status == "refused"
    (issue,) = record.issues
    assert (issue["rule"], issue["elements"]) == ("sim-version", ["timed"])
    assert issue["message"] == (
        "Question 'timed' requires NetLab-Sim >=0.7.2,<0.8, and "
        f"{version} is installed. Run `pip install -U netlab`"
    )
    (place,) = issue["places"]
    assert place["key_path"] == ["questions", "timed", "type"]


@pytest.mark.parametrize(
    ("version", "requires", "netlab_layout", "sim_layout"),
    [
        ("0.7.2", NEEDED_SIM, {}, {}),
        ("0.7.2.dev3", NEEDED_SIM, {}, {}),  # A build before the release it leads to.
        ("0.7.10", NEEDED_SIM, {}, {}),
        # The metadata is not that of the code that runs, as with a source tree.
        ("0.6.9", NEEDED_SIM, {"files": False}, {}),
        ("0.6.9", NEEDED_SIM, {}, {"files": False}),
        ("0.6.9", NEEDED_SIM, {}, {"record": False}),
        ("0.6.9", "numpy>=1.24", {}, {}),
    ],
)
def test_a_time_question_runs_with_a_fitting_or_unknown_version_of_sim(
    monkeypatch, tmp_path, sim, version, requires, netlab_layout, sim_layout
):
    _install(tmp_path, "netlab", "0.99.0", requires, **netlab_layout)
    _install(tmp_path, "netlab_sim", version, **sim_layout)
    monkeypatch.syspath_prepend(tmp_path)
    model = nm.read_model(Path(__file__).parent / "data/models/timed_outage.yaml")
    record = run(model, names="timed", workers=1)
    assert record["timed"].status == "answered"


def test_the_bounds_of_sim_have_the_form_that_a_run_reads():
    project = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())[
        "project"
    ]
    (needed,) = (
        item for item in project["dependencies"] if item.startswith("netlab-sim")
    )
    assert re.fullmatch(r"netlab-sim>=\d+(\.\d+)*,<\d+(\.\d+)*", needed)


def test_refused_time_question_does_not_discard_static_or_time_answers(two_nodes, sim):
    two_nodes["questions"]["a-short"] = {
        "type": "loss_over_time",
        "demands": "gold",
        "horizon": 1,
    }
    record = run(
        nm.build_model(two_nodes), workers=1, time_outputs=TimeSelection(tables_at=(2,))
    )
    refusal, static, timed = record["a-short"], record["static"], record["timed"]
    assert refusal.status == "refused"
    (issue,) = refusal.issues
    assert (issue["rule"], issue["elements"]) == ("invalid-time-run", ["a-short"])
    assert (
        issue["message"]
        == "outputs.tables_at[0]: expected a distinct offset in [0, horizon)"
    )
    assert static.answer.studies[0].leaf_value("delivered", 0) == [2]
    assert timed.answer.studies[0].value("lost", 0) == 4


def test_gate_keeps_task_and_wait_witnesses_on_reopen(sim, tmp_path):
    source = Path(__file__).parent / "data/models/gated_upgrade.yaml"
    job = ModelJob("gate", source, tmp_path / "gate.json", names="/timed", workers=1)
    batch = run_jobs((job,))
    for result in (
        run(nm.read_model(source), names="/timed", workers=1),
        batch["gate"],
        read_run(job.output),
    ):
        assert tuple(result) == ("timed",)
        outcome = result["timed"]
        studies = outcome.time_studies
        assert studies and all(
            study.worst_loss == Quantity(Fraction(0), ("Gb/s", "s"))
            for study in studies
        )
        starts = set()
        witnesses = []
        for study in studies:
            for observed in study.runs:
                for event in observed.events:
                    if event["kind"] == "task_start":
                        starts.add((event["element"]["task"], event["instant"]))
                    elif (
                        event["kind"] == "task_wait"
                        and event["reason"]["kind"] == "gate"
                    ):
                        witnesses.extend(event["reason"]["checks"])
        assert starts == {
            (("upgrade", "nodes", name), Quantity(Fraction(start), "s"))
            for name, start in (("B", 0), ("C", 60), ("E", 120))
        }
        assert any(
            witness["question"] == "operating/one-more" and witness["violations"]
            for witness in witnesses
        )


def test_time_outputs_are_not_silently_ignored(two_nodes, sim, tmp_path):
    refusal = run(
        nm.build_model(two_nodes), names="static", time_outputs=TimeSelection()
    )
    assert refusal.status == "refused" and not refusal
    assert refusal.issues[0]["rule"] == "unused-time-outputs"
    for name in ("loss_over_time", "--loads", "time_outputs"):
        assert name in refusal.issues[0]["message"]
    with pytest.raises(ValueError, match=r"time_outputs: expected TimeSelection"):
        run(nm.build_model(two_nodes), time_outputs={"delivery": True})
    with pytest.raises(ValueError, match="expected TimeSelection"):
        run(nm.build_model(two_nodes), time_outputs=sim.Outputs(delivery=True))
    with pytest.raises(ValueError, match="time_outputs.delivery: expected a boolean"):
        TimeSelection(delivery=1)
    job = ModelJob(
        "bad", two_nodes, tmp_path / "bad.json", time_outputs={"delivery": True}
    )
    record = run_jobs((job,))[job.row]
    assert record.status == "refused"
    assert record.issues[0]["message"].startswith(
        "time_outputs: expected TimeSelection"
    )
    assert record.issues[0]["requested"] == {"entries": [["delivery", True]]}
    assert record.issues[0]["applied"] is None
    assert read_run(job.output).issues == record.issues


@pytest.mark.parametrize(
    "settings",
    [
        {"delivery": False, "tables_at": []},
        {"delivery": True, "tables_at": [1]},
    ],
)
def test_static_only_record_cannot_claim_time_outputs(two_nodes, tmp_path, settings):
    job = ModelJob(
        "static", two_nodes, tmp_path / "static.json", names=("static",), workers=1
    )
    _publish(job, _run_job(job))
    assert read_run(job.output).time_outputs is None

    requested = TimeSelection(
        delivery=settings["delivery"], tables_at=settings["tables_at"]
    )
    refused = replace(job, output=tmp_path / "refused.json", time_outputs=requested)
    assert _publish(refused, _run_job(refused)).status == "refused"
    reopened = read_run(refused.output)
    assert reopened.time_outputs == requested
    assert reopened.issues[0]["rule"] == "unused-time-outputs"

    previous = job.output.read_bytes()
    forged = json.loads(previous)
    del forged["content_sha256"]
    forged["reuse_key"] = None
    forged["settings"]["time_outputs"] = settings
    forged["content_sha256"] = sha256(
        json.dumps(forged, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    candidate = tmp_path / "candidate.json"
    candidate.write_text(json.dumps(forged))
    message = r"settings\.time_outputs requires a selected time question"
    with pytest.raises(ValueError, match=message):
        read_run(candidate)
    with pytest.raises(PublicationError, match=message):
        _publish(job, forged)
    assert job.output.read_bytes() == previous


@pytest.mark.parametrize(
    ("choices", "recorded", "timed_status"),
    [
        (
            None,
            TimeSelection(delivery=True, recovery=True, fullest=True),
            "answered",
        ),
        (TimeSelection(), TimeSelection(), "answered"),
        (
            TimeSelection(delivery=True, tables_at=(4,)),
            TimeSelection(delivery=True, tables_at=(4,)),
            "refused",
        ),
    ],
)
def test_completed_record_preserves_selected_time_choices(
    two_nodes, sim, tmp_path, choices, recorded, timed_status
):
    job = ModelJob(
        "mixed", two_nodes, tmp_path / "mixed.json", workers=1, time_outputs=choices
    )
    assert _publish(job, _run_job(job)).status == "completed"
    result = read_run(job.output)
    assert result.time_outputs == recorded
    assert result["static"].cases[0].delivered["gold"].amount == 2
    timed = result["timed"]
    assert timed.status == timed_status
    if timed_status == "answered":
        (study,) = timed.time_studies
        (observed,) = study.runs
        assert (observed.delivery is not None) == recorded.delivery
        assert (observed.recovery is not None) == recorded.recovery
        assert (observed.fullest is not None) == recorded.fullest
        assert observed.tables_at is None
        assert result.provenance["time_captures"] == ()
    else:
        assert timed.issues[0]["rule"] == "invalid-time-run"
        assert timed.time_studies == () and "time_captures" not in result.provenance


@pytest.mark.parametrize(
    ("offset", "expected"),
    [
        (0.1, Fraction(3602879701896397, 36028797018963968)),
        (Fraction(1, 10), Fraction(1, 10)),
    ],
)
def test_capture_settings_keep_the_same_exact_instant(
    two_nodes, sim, tmp_path, offset, expected
):
    options = TimeSelection(tables_at=(offset,))
    job = ModelJob(
        "timed",
        two_nodes,
        tmp_path / "timed.json",
        names="timed",
        workers=1,
        time_outputs=options,
    )
    model = nm.build_model(two_nodes)
    batch = run_jobs((job,))
    reopened = read_run(job.output)
    for result in (
        run(model, names="timed", time_outputs=options),
        batch["timed"],
        reopened,
    ):
        assert result.status == "completed", result.issues
        assert isinstance(result.time_outputs, TimeSelection)
        assert result.time_outputs == {"delivery": False, "tables_at": (offset,)}
        assert type(result.time_outputs["tables_at"][0]) is type(offset)
        (study,) = result["timed"].time_studies
        assert result["timed"].time_studies[0] is study
        assert study.name is study.task is None
        (observed,) = study.runs
        assert (observed.rate_unit, observed.time_unit) == ("Gb/s", "s")
        assert observed.complete
        (capture,) = observed.tables_at
        assert capture.instant == Quantity(expected, "s")
        assert capture.status == "recorded"
    assert netlab.check_row(batch.plan[0], reopened) is None
    reused = replace(
        job, output=tmp_path / "reused.json", time_outputs=reopened.time_outputs
    )
    run_jobs((reused,))
    assert netlab.check_row(batch.plan[0], read_run(reused.output)) is None
    local = run(model, names="timed", time_outputs=reopened.time_outputs)
    (observed,) = local["timed"].time_studies[0].runs
    assert observed.tables_at[0].instant == capture.instant


@pytest.mark.parametrize("value", [True, float("inf"), "1/2"])
def test_time_selection_rejects_non_numeric_or_nonfinite_offsets(value):
    with pytest.raises(ValueError, match=r"time_outputs.tables_at\[1\]"):
        TimeSelection(tables_at=(0, value))


def test_time_settings_preserve_equal_values_of_three_different_types():
    selection = TimeSelection(tables_at=(1, 1.0, Fraction(1)))
    wire = {"delivery": False, "tables_at": [1, 1.0, "1"]}
    encoded = _time_settings(selection)
    assert encoded == wire
    assert [type(value) for value in encoded["tables_at"]] == [int, float, str]
    decoded = _read_time_settings(wire)
    assert decoded == selection
    assert [type(value) for value in decoded.tables_at] == [int, float, Fraction]
    with pytest.raises(ValueError, match="canonical fraction"):
        _read_time_settings({"delivery": False, "tables_at": ["1/1"]})


def _row(loss, convergence, *, case, coverage=4):
    return {
        "case": {**case, "causes": []},
        "context": {"question": "timed", "case": 0},
        "events": [],
        "run": {
            "horizon": 4,
            "covered": [0, coverage],
            "status": "converged" if coverage == 4 else "budget_exceeded",
            "time_unit": "s",
            "rate_unit": "Gb/s",
        },
        "loss": [{"period": [0, coverage], "volume": loss}],
        "convergence": {"stable_from": convergence},
    }


@pytest.mark.parametrize("weights", [("chance", "1/4", "3/4"), ("count", 1, 3)])
def test_time_metrics_are_exact_and_use_only_the_population(weights):
    from netlab.metrics.time import TimeMetrics, _study_metrics

    key, w1, w2 = weights
    one = _row(4, 0, case={key: w1})
    two = _row(8, "5/2", case={key: w2})
    control = _row(100, None, case={key: 0})
    assert _study_metrics({}, {"runs": [control, one, two]}) == TimeMetrics(
        8, 7, Fraction(5, 2)
    )
    assert _study_metrics(
        {}, {"runs": [one, {**two, "convergence": {}}]}
    ) == TimeMetrics(8, 7, None)
    short = _row(8, None, case={key: w2}, coverage=3)
    assert _study_metrics({}, {"runs": [one, short]}) == TimeMetrics(None, None, None)
    first = _row("1/2", 0, case={key: w1})
    second = _row("3/2", 0, case={key: w2})
    fractional = _study_metrics({}, {"runs": [first, second]})
    assert fractional == TimeMetrics(Fraction(3, 2), Fraction(5, 4), None)
    assert type(fractional.weighted_loss) is Fraction
    zero = _row(0, 0, case={key: 1})
    assert _study_metrics({}, {"runs": [zero]}) == TimeMetrics(0, 0, None)
    assert _study_metrics({}, {"runs": [control]}) == TimeMetrics(None, None, None)
    assert _study_metrics({}, {"runs": []}) == TimeMetrics(None, None, None)


def test_saved_time_study_reads_checked_metrics_without_reducing(
    two_nodes, sim, tmp_path, monkeypatch
):
    two_nodes["failures"]["cut"]["probability"] = 0.125
    two_nodes["failures"]["frequent"] = {"links": "wire", "probability": 0.375}
    timed = two_nodes["questions"]["timed"]
    del timed["outages"]
    timed.update(horizon=3, failures=["cut", "frequent"])
    job = ModelJob(
        "timed", two_nodes, tmp_path / "timed.json", names="timed", workers=1
    )
    local = run(nm.build_model(two_nodes), names="timed", workers=1)["timed"]
    published = run_jobs((job,))["timed"]["timed"]
    reopened = read_run(job.output)["timed"]

    # Losing a 2 Gb/s path throughout the 3 s window loses 6 Gb.
    # The two failure populations have chances 1/8 and 3/8.
    expected = [("cut", Fraction(3, 4)), ("frequent", Fraction(9, 4))]
    assert [
        (study.name, study.weighted_loss.amount) for study in local.time_studies
    ] == expected

    def forbidden(*args, **kwargs):
        pytest.fail("reading a checked time study ran the reducer again")

    monkeypatch.setattr("netlab.metrics.time._study_metrics", forbidden)
    for saved in (published, reopened):
        for _ in range(2):
            studies = saved.time_studies
            assert [
                (study.name, study.weighted_loss.amount) for study in studies
            ] == expected
            for study in studies:
                assert study.worst_loss == Quantity(Fraction(6), ("Gb/s", "s"))
                assert study.weighted_loss.unit == ("Gb/s", "s")
                healthy, cut = study.runs
                assert healthy.lost.amount == 0
                assert cut.lost.amount == 6 and cut.covered[-1] == cut.horizon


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
        assert [(name, record[name].status) for name in record] == [
            ("static", "answered"),
            ("timed", "answered"),
        ]
        reopened = read_run(job.output)
        assert (
            reopened["static"].cases[0].delivered == record["static"].cases[0].delivered
        )
        (delivered,) = netlab.measure(record, report=report).values()
        assert delivered["status"] == "established"
        assert delivered["value"]["amount"] == int(job.row)
    result = netlab.compare(rows, records, report=report)
    assert result["pairs"] == (("2", "4"),)
    assert result["claims"]["gain"]["estimate"] == 2
    for job in rows:
        record = json.loads(job.output.read_text())
        # The row's metric versions stay as the report gave them; the time
        # metrics' version is the record's own.
        assert record["provenance"]["metrics"] == settings["metrics"]
        assert record["provenance"]["time_metrics_version"] == "2"


@pytest.mark.parametrize("version", ["2", "1"])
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
    reopened = read_run(job.output)
    assert (reopened.status, reopened.issues) == (record.status, record.issues)
    wire = json.loads(job.output.read_text())
    if version == "2":
        assert record.status == "completed", record.issues
        assert wire["provenance"]["metrics"] == {"time_metrics": "2"}
        assert wire["provenance"]["time_metrics_version"] == "2"
        installed = _publish(job, with_wheel_identities(wire))
        assert installed.reuse_key and reusable(job.output, installed.reuse_key)
        return
    # A version NetLab does not implement is refused before anything runs.
    assert record.status == "refused"
    assert "provenance" not in wire and record.reuse_key is None
    (issue,) = record.issues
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
    assert record.status == "completed", record.issues
    assert tuple(read_run(job.output)) == ("static", "timed")
    return job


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
    damaged = json.loads(mixed.output.read_text())
    (outcome,) = [q for q in damaged["questions"] if q["name"] == question]
    *owners, field = path.split(".")
    owner = outcome
    for key in owners:
        owner = owner[key]
    del owner[field]
    message = f"Question '{question}': {path} is missing or invalid"
    if path != "expected.answer_sha256":
        prior = mixed.output.read_bytes()
        with pytest.raises(ValueError, match=f"{re.escape(message)}$"):
            _publish(mixed, damaged)
        assert mixed.output.read_bytes() == prior
    mixed.output.write_text(json.dumps(damaged))
    with pytest.raises(ValueError, match=f"{re.escape(message)}$"):
        read_run(mixed.output)


def test_a_reuse_key_needs_the_time_metrics_version_as_text(mixed):
    wire = json.loads(mixed.output.read_text())
    valid = _publish(mixed, with_wheel_identities(wire))
    assert valid.reuse_key and reusable(mixed.output, valid.reuse_key)
    prior = mixed.output.read_bytes()
    for version in (None, "", True, 1, {"x": 1}, ["1"]):
        changed = with_wheel_identities(wire)
        if version is None:
            del changed["provenance"]["time_metrics_version"]
        else:
            changed["provenance"]["time_metrics_version"] = version
        with pytest.raises(ValueError, match=r"provenance.time_metrics_version"):
            _publish(mixed, changed)
        assert mixed.output.read_bytes() == prior, version


def test_time_metadata_is_bound_to_each_run_of_the_exact_question(
    two_nodes, sim, tmp_path
):
    from netlab.metrics.time import time_metrics
    from netlab.run_record import _content_digest
    from netlab.views import RunExplorer

    two_nodes["units"]["precision"] = 0.03
    questions = two_nodes["questions"]
    questions["static"]["failures"] = "cut"
    questions["clock"] = {**questions["timed"], "quiet_time": 0.3}
    two_nodes["failures"]["sampled"] = {"links": "wire", "probability": 0.25}
    questions["timed"] = {
        "type": "loss_over_time",
        "demands": "gold",
        "horizon": 5.5,
        "failures": "sampled",
    }
    job = ModelJob(
        "checked",
        two_nodes,
        tmp_path / "correct.run.json",
        workers=1,
        time_outputs=TimeSelection(delivery=True),
    )
    run_jobs((job,))
    correct = _publish(job, with_wheel_identities(json.loads(job.output.read_bytes())))
    prior = job.output.read_bytes()
    assert correct.reuse_key and reusable(job.output, correct.reuse_key)
    restored = read_run(job.output)
    query = {
        "row": restored.row,
        "content_sha256": restored.content_sha256,
        "case_question": "static",
        "case": {"study": "cut", "state": [], "index": 1, "offset": 1},
        "time_question": "clock",
        "flow": {"demand": "gold", "expansion": 0},
    }
    explorer = RunExplorer(restored)
    coordinates = {"study_index": 0, "run_index": 0}
    found = explorer.focus_context(
        {**query, "time_run": coordinates, "instant": "3/2 s"}, find_time=True
    )
    copied = explorer.focus_context(
        {
            **query,
            "time": {**coordinates, "instant": "3/2 s"},
            "object": {"kind": "wire", "id": ["wire", "A", "B"]},
            "view": {"layer": "logical", "projection": "plan"},
        }
    )
    assert found["status"] == copied["status"] == "accepted"
    assert found["comparison"] == copied["comparison"]

    for field, replacement in (
        ("horizon", 6),
        ("quiet_time", 1),
        ("precision", "1/100"),
    ):
        for all_runs in (False, True):
            record = json.loads(prior)
            question = record["questions"][-1]
            assert question["name"] == "timed"
            document = question["observation"]["document"]
            (answer,) = document["answers"]
            runs = [
                row for study in answer["result"]["studies"] for row in study["runs"]
            ]
            assert len(runs) > 1
            for row in runs if all_runs else runs[-1:]:
                row["run"][field] = replacement
                if field == "horizon":
                    row["run"]["status"] = "budget_exceeded"
            question["expected"]["answer_sha256"] = fingerprint(document)
            if all_runs:
                # The answer schema permits a consistent substitution across all runs.
                observation = question["observation"]
                observation["time_metrics"] = [
                    {
                        name: str(value) if isinstance(value, Fraction) else value
                        for name, value in asdict(metric).items()
                    }
                    for metric in time_metrics(document)["timed"]
                ]
                question["expected"]["metrics_sha256"] = fingerprint(
                    observation["time_metrics"]
                )
                message = rf"Question 'timed': .*run/{field}: time run {field} does not"
            else:
                # Model's answers schema diagnoses inconsistent runs before the binding.
                message = rf"Question 'timed': .*run/{field}.*share their metadata"
            with pytest.raises(PublicationError, match=message):
                _publish(job, deepcopy(record))
            assert job.output.read_bytes() == prior

            changed = tmp_path / f"{field}-{all_runs}.run.json"
            # A matching seal, even without a reuse key, cannot establish provenance.
            if not all_runs:
                record["reuse_key"] = None
            record["content_sha256"] = _content_digest(record)
            raw = json.dumps(record).encode()
            changed.write_bytes(raw)
            with pytest.raises(ValueError, match=message):
                read_run(changed)
            assert reusable(changed, correct.reuse_key) is None
            assert changed.read_bytes() == raw


def test_time_metrics_check_the_answers_document_first(sim):
    from importlib.metadata import version

    from netlab_model import project_answers, read_model

    from netlab.metrics.time import TimeMetrics, time_metrics

    model = read_model(Path(__file__).parent / "data/models/timed_outage.yaml")
    question = run(model, names=("timed",), time_outputs=TimeSelection(delivery=True))[
        "timed"
    ]
    document = project_answers(
        model, (question.answer,), versions={"netlab-sim": version("netlab-sim")}
    )
    # 2 Gb/s lost over [1, 3): 4 Gb. No routing changes were asked for.
    assert time_metrics(document) == {"timed": [TimeMetrics(4, 4, None)]}
    # Without its loss evidence the run still has downtime: NetLab-Model
    # refuses the document instead of reading no loss.
    changed = deepcopy(document)
    for row in changed["answers"][0]["result"]["studies"][0]["runs"]:
        row["loss"] = []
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
        time_outputs=TimeSelection(delivery=True, tables_at=(3, Fraction(1, 2))),
    )
    result = run_jobs((job,))[job.row]
    assert result.status == "completed", result.issues
    reopened = read_run(job.output)
    assert reopened.time_outputs == {"delivery": True, "tables_at": (3, Fraction(1, 2))}
    assert reopened["timed"].evidence == result["timed"].evidence
    record = json.loads(job.output.read_text())
    (timed,) = record["questions"]
    observation = timed["observation"]
    assert observation["kind"] == "loss_over_time"
    assert observation["time_metrics"] == [
        {"worst_loss": 4, "weighted_loss": "4", "largest_convergence": None}
    ]
    assert record["provenance"]["time_metrics_version"] == "2"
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
        time_outputs=TimeSelection(
            delivery=selected["delivery"],
            tables_at=tuple(
                Fraction(v) if isinstance(v, str) else v for v in selected["tables_at"]
            ),
        ),
    )
    repeated = run_jobs([replay])[replay.row]
    assert repeated["timed"].evidence == observation
    installed = _publish(job, with_wheel_identities(record))
    assert installed.reuse_key and reusable(job.output, installed.reuse_key)
    previous = job.output.read_bytes()
    for damaged in (
        lambda value: value["settings"]["time_outputs"].update(delivery=False),
        lambda value: value["questions"][0].update(failure_seeds=[4]),
        lambda value: value["provenance"]["packages"].pop("netlab-sim"),
        lambda value: value["provenance"]["time_captures"].pop(),
        lambda value: value["questions"][0]["observation"]["time_metrics"].clear(),
    ):
        changed = with_wheel_identities(record)
        damaged(changed)
        with pytest.raises(ValueError):
            _publish(job, changed)
        assert job.output.read_bytes() == previous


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
    reopened = read_run(job.output)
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
    (observed_study,) = reopened["timed"].time_studies
    observed = next(row for row in observed_study.runs if row.control)
    assert (
        observed.index,
        observed.occurrence,
        observed.weight_kind,
        observed.weight,
    ) == (0, None, "occurrences", 0)
    assert observed.causes == tuple(control["case"]["causes"])
    assert [
        (event["kind"], event["instant"].amount)
        for event in observed.events
        if event["kind"] in ("outage_start", "outage_end")
        and event["cause"]["cause"]["failure"] == "later"
    ] == [("outage_start", 2), ("outage_end", 3)]


def test_a_record_of_time_questions_is_checked_when_opened(two_nodes, sim, tmp_path):
    job = ModelJob(
        "outage",
        two_nodes,
        tmp_path / "run.json",
        names="timed",
        workers=1,
        time_outputs=TimeSelection(delivery=True, tables_at=(3, Fraction(1, 2))),
    )
    batch = run_jobs((job,))
    line = "lost 4 Gb, stable from 3 s"
    assert answer_text(batch["outage"], "timed") == [
        line,
        "lost for 2 s, at most 2 Gb/s",
    ]
    record = json.loads(job.output.read_text())
    from copy import deepcopy

    from netlab.run_record import _content_digest

    changed = deepcopy(record)
    question = changed["questions"][0]
    document = question["observation"]["document"]
    delivery = document["answers"][0]["result"]["studies"][0]["runs"][0]["delivery"]
    delivery[0].update(offered=3, delivered=3)
    question["expected"]["answer_sha256"] = fingerprint(document)
    changed["content_sha256"] = _content_digest(changed)
    job.output.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match=r"the request has 2"):
        read_run(job.output)

    unstamped = deepcopy(record)
    question = unstamped["questions"][0]
    document = question["observation"]["document"]
    snapshots = document["answers"][0]["result"]["studies"][0]["records"]
    del next(iter(snapshots.values()))["model"]["captured_at"]
    question["expected"]["answer_sha256"] = fingerprint(document)
    unstamped["content_sha256"] = _content_digest(unstamped)
    job.output.write_text(json.dumps(unstamped))
    with pytest.raises(ValueError, match=r"captured_at: required field is missing"):
        read_run(job.output)

    assert record["provenance"]["time_captures"]
    record["provenance"]["time_captures"] = []
    job.output.write_text(json.dumps(record))
    with pytest.raises(ValueError, match=r"provenance.time_captures.*observations"):
        read_run(job.output)


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("offer", "the request has 2"),
        ("profile", "its trajectory has 4"),
        ("notice", "each element of an announced outage"),
        ("volume", "Lost volume must equal"),
        ("downtime", "Downtime must equal"),
        ("gap", "must cover the run without gaps"),
        ("delivered", "Delivered rate exceeds"),
        ("negative", "nonnegative"),
        ("event", "no outage of the question starts here"),
        ("stable", "Convergence requires"),
        ("peak", "greatest share"),
        ("capture_reference", "captured at another offset"),
        ("capture_body", "captured at another offset"),
        ("missing_capture", "No recorded forwarding table"),
        ("numeric_capture", "must be text"),
        ("missing_producer", "producer: required field is missing"),
        ("missing_capture_offset", "captured_at: required field is missing"),
        ("wrong_capture_case", "capture failures differ"),
        ("wrong_capture_units", "offered units by source differ"),
        ("loss_period", "Lost volume must equal"),
        ("downtime_period", "Downtime must equal"),
        ("loss_without_delivery", "loss exceeds the integral"),
        ("missing_delivery", "does not match settings.time_outputs"),
        ("missing_loads", "load series"),
    ],
)
def test_time_result_is_checked_before_the_question_returns(
    two_nodes, sim, tmp_path, monkeypatch, fault, message
):
    monkeypatch.delenv("NETLAB_CHECK_EVERY_BUILD", raising=False)
    if fault == "notice":
        two_nodes["questions"]["timed"]["outages"][0]["notice"] = 1
    elif fault == "profile":
        two_nodes["demands"]["gold"]["scale"] = {
            "values": [2, 1],
            "every": 2,
            "period": 4,
        }
        two_nodes["questions"]["static"]["at"] = 0
    solve = sim.run

    def planted(*args, **kwargs):
        result = solve(*args, **kwargs)
        (study,) = result.studies
        (reading,) = study.runs
        if fault in {"offer", "profile"}:
            amount = 3 if fault == "offer" else 5
            reading.delivery[0].update(offered=amount, delivered=amount)
        elif fault == "notice":
            next(event for event in reading.events if event["kind"] == "outage_notice")[
                "start"
            ] += 1
        elif fault == "volume":
            reading.loss[0]["volume"] += 1
        elif fault == "downtime":
            reading.downtime[0]["duration"] += 1
        elif fault == "gap":
            reading.delivery[1]["interval"] = (2, 3)
        elif fault == "delivered":
            reading.delivery[0]["delivered"] += 1
        elif fault == "negative":
            reading.loss[0]["volume"] = -1
        elif fault == "event":
            reading.events[0]["instant"] = 5
        elif fault == "stable":
            reading.convergence["stable_from"] = 6
        elif fault == "peak":
            reading.peak["utilization"] = 2
        elif fault in {"capture_reference", "capture_body", "missing_capture"}:
            first, second = reading.tables_at[:2]
            left, right = first["table"], second["table"]
            if fault == "capture_reference":
                first["table"], second["table"] = right, left
            elif fault == "capture_body":
                study.records[left], study.records[right] = (
                    study.records[right],
                    study.records[left],
                )
            else:
                del study.records[left]
        elif fault in {
            "numeric_capture",
            "missing_producer",
            "missing_capture_offset",
            "wrong_capture_case",
            "wrong_capture_units",
        }:
            first, second = reading.tables_at[:2]
            snapshot = study.records[first["table"]]
            if fault == "numeric_capture":
                first["table"] = 0
            elif fault == "missing_producer":
                del snapshot["model"]["producer"]
            elif fault == "missing_capture_offset":
                del snapshot["model"]["captured_at"]
            elif fault == "wrong_capture_case":
                later = study.records[second["table"]]
                snapshot.update(case=later["case"], forwarding=later["forwarding"])
            else:
                snapshot["offers"]["rows"][0]["sources"][0]["units"] += 1
        elif fault == "loss_period":
            reading = replace(
                reading,
                loss=(
                    *reading.loss,
                    {**reading.loss[0], "period": (0, 1), "volume": 1},
                ),
            )
        elif fault == "downtime_period":
            reading = replace(
                reading,
                downtime=(
                    *reading.downtime,
                    {**reading.downtime[0], "period": (0, 1), "duration": 1},
                ),
            )
        elif fault == "loss_without_delivery":
            reading.loss[0]["volume"] = 999
        elif fault == "missing_delivery":
            reading = replace(reading, delivery=None)
        elif fault == "missing_loads":
            reading = replace(reading, loads=None)
        return replace(result, studies=(replace(study, runs=(reading,)),))

    monkeypatch.setattr(sim, "run", planted)
    outputs = TimeSelection(
        delivery=fault != "loss_without_delivery",
        loads=True,
        recovery=True,
        fullest=True,
        tables_at=(0, 1, 3),
    )
    direct = run(nm.build_model(two_nodes), workers=1, time_outputs=outputs)
    assert direct.status == "completed"
    assert direct["static"].status == "answered"
    assert direct["timed"].status == "refused" and direct["timed"].answer is None
    assert message in direct["timed"].issues[0]["message"]
    job = ModelJob(
        "time", two_nodes, tmp_path / "run.json", workers=1, time_outputs=outputs
    )
    sealed = _solve_and_seal(job, _run_job, None, None, None, None)
    assert isinstance(sealed, _SealedJob), sealed
    record = sealed.record
    assert record["status"] == "completed", record["issues"]
    assert {row["name"]: row["status"] for row in record["questions"]} == {
        "static": "answered",
        "timed": "refused",
    }
    assert message in record["questions"][1]["issues"][0]["message"]
    _publish(job, sealed)
    opened = read_run(job.output)
    assert opened["timed"].status == "refused"


def test_live_time_answer_owns_the_sequence_of_load_series(two_nodes, sim, monkeypatch):
    monkeypatch.delenv("NETLAB_CHECK_EVERY_BUILD", raising=False)
    solve = sim.run
    supplied = []

    def external_list(*args, **kwargs):
        result = solve(*args, **kwargs)
        (study,) = result.studies
        (reading,) = study.runs
        supplied.append(list(reading.loads))
        return replace(
            result,
            studies=(replace(study, runs=(replace(reading, loads=supplied[-1]),)),),
        )

    monkeypatch.setattr(sim, "run", external_list)
    direct = run(
        nm.build_model(two_nodes),
        names="timed",
        workers=1,
        time_outputs=TimeSelection(loads=True),
    )
    answer = direct["timed"].answer
    assert answer is not None, direct["timed"].issues
    reading = answer.studies[0].runs[0]
    assert reading.loads == tuple(supplied[0])
    supplied[0].clear()
    assert len(reading.loads) == 1


def test_time_range_split_saves_more_than_another_preparation():
    from types import SimpleNamespace

    from netlab._time_ranges import _Probe

    tor = SimpleNamespace(
        runs=SimpleNamespace(stop=2, refused=False, seconds=(1.78, 1.73))
    )
    assert _Probe(tor, b"", 5, 1.07).remaining(4) == ((2, 5),)

    openr = SimpleNamespace(
        runs=SimpleNamespace(stop=2, refused=False, seconds=(0.086, 0.041))
    )
    bounds = _Probe(openr, b"", 716, 0.29).remaining(4)
    assert len(bounds) == 4
    assert bounds[0][0] == 2 and bounds[-1][1] == 716


def _wait_in_extra_time_range(job, attempt, source, count, bounds):
    from time import sleep

    from netlab._time_ranges import _time_range

    if source is not None:
        sleep(30)
    return _time_range(job, attempt, source, count, bounds)


def _time_range_io_error(job, attempt, source, count, bounds):
    from netlab._time_ranges import _time_range

    if source is not None:
        raise TimeoutError("worker IO")
    return _time_range(job, attempt, source, count, bounds)


def _wait_before_acknowledging_time_assembly():
    from time import sleep

    sleep(30)


class _DelayedTimeAssembly:
    def __reduce__(self):
        return _wait_before_acknowledging_time_assembly, ()


@pytest.mark.parametrize(
    "case",
    ["ordinary", "swapped", "timeout", "memory", "pressure", "callback", "io", "ack"],
)
def test_time_ranges_keep_their_preparation(
    two_nodes, sim, tmp_path, monkeypatch, case
):
    from concurrent.futures import Future
    from threading import Event
    from time import sleep

    from netlab import jobs as jobs_module
    from netlab._time_ranges import _finish_time, _Probe, _probe_time, _time_range
    from netlab.jobs import _timed
    from netlab.machine import Limits
    from netlab.tasks import TaskQueue

    two_nodes["network"]["links"].update(
        {
            f"backup{i}": {"ends": ["A", "B"], "capacity": 10, "metric": 2 + i}
            for i in range(5)
        }
    )
    two_nodes["failures"]["cut"] = {"any": 1, "links": "**"}
    timed = two_nodes["questions"]["timed"]
    del timed["outages"]
    timed["failures"] = "cut"
    source = tmp_path / "model.yaml"
    source.write_text(yaml.safe_dump(two_nodes))
    job = ModelJob(
        "time",
        source,
        tmp_path / "parallel.json",
        names="timed",
        workers=1,
        timeout=5 if case in ("timeout", "callback", "ack", "io") else None,
        time_outputs=TimeSelection(
            delivery=True, recovery=True, fullest=True, tables_at=(0,)
        ),
    )
    serial_job = replace(job, output=tmp_path / "serial.json")
    limits = Limits(2, 2, 2)
    assert run_jobs((serial_job,), processes=1)["time"].status == "completed"

    def split(probe, places):
        if case == "pressure":
            assert places == 1
            return ((2, probe.count),)
        assert places == 2 and probe.count >= 4
        return (2, 3), (3, probe.count)

    started, events = [], []
    range_queues, stopped = set(), set()
    assembling = set()
    probed = Event()
    submit = TaskQueue.submit
    kill = TaskQueue.kill

    def remember_killed(queue):
        stopped.add(queue)
        return kill(queue)

    def track(queue, function, *args, **kwargs):
        if function is _timed and args[0] is _probe_time and case == "callback":
            future = submit(queue, function, *args, **kwargs)
            future.add_done_callback(lambda _: probed.set())
            return future
        if function is _timed and args[0] is _finish_time and case == "ack":
            assembling.add(queue)
            request, attempt, _, *timing = args[1]
            return submit(
                queue,
                function,
                args[0],
                (request, attempt, _DelayedTimeAssembly(), *timing),
                *args[2:],
                **kwargs,
            )
        if function is not _timed or args[0] is not _time_range:
            return submit(queue, function, *args, **kwargs)
        bounds = args[1][-1]
        started.append(bounds)
        range_queues.add(queue)
        if case in ("memory", "timeout"):
            return submit(
                queue, function, _wait_in_extra_time_range, *args[1:], **kwargs
            )
        if case == "io":
            return submit(queue, function, _time_range_io_error, *args[1:], **kwargs)
        future = submit(queue, function, *args, **kwargs)
        if case != "swapped" or bounds[0] == 2:
            return future
        exchanged = Future()

        def take(part_future):
            try:
                begin, part, peak = part_future.result()
                exchanged.set_result(
                    (
                        begin,
                        replace(part, attempt=replace(part.attempt, id="other")),
                        peak,
                    )
                )
            except Exception as error:
                exchanged.set_exception(error)

        future.add_done_callback(take)
        return exchanged

    monkeypatch.setattr(_Probe, "remaining", split)
    monkeypatch.setattr(TaskQueue, "submit", track)
    if case in ("memory", "ack"):
        monkeypatch.setattr(TaskQueue, "kill", remember_killed)
    if case == "memory":
        limits = replace(limits, processors=3, memory=2**40)
        monkeypatch.setattr(jobs_module, "_MEMORY_CHECK_SECONDS", 0)
        monkeypatch.setattr(
            jobs_module, "available_memory", lambda: -(len(started) == 2)
        )
    if case == "pressure":
        limits = replace(limits, processors=3, memory=2**40)
        monkeypatch.setattr(jobs_module, "available_memory", lambda: -1)

    def on_event(event):
        events.append(event)
        if case == "callback" and event.kind == "started":
            assert probed.wait(4)
            sleep(5)

    result = run_jobs((job,), processes=limits, on_event=on_event)["time"]
    if case == "pressure":
        assert len(started) == 1 and started[0][0] == 2
    else:
        assert len(started) == 2 and started[0] == (2, 3)
    if case in ("ack", "timeout"):
        assert result.status == "timeout"
        assert result.issues[0]["args"]["seconds"] == 5
        if case == "ack":
            assert len(assembling) == 1 and stopped == assembling
        return
    if case == "io":
        assert result.status == "failed"
        assert any("worker IO" in issue["message"] for issue in result.issues)
        return
    if case == "swapped":
        assert result.status == "failed"
        assert any(
            "does not match its row preparation" in issue["message"]
            for issue in result.issues
        )
        return
    if case == "memory":
        assert stopped == range_queues
        assert [event.kind for event in events].count("queued") == 2
        assert [event.kind for event in events].count("published") == 1
    assert result.status == "completed", result.issues
    normalized = []
    for path in (job.output, serial_job.output):
        record = json.loads(path.read_text())
        record.pop("content_sha256")
        record.pop("duration")
        for question in record["questions"]:
            question.pop("duration")
        normalized.append(record)
    assert normalized[0] == normalized[1]


def test_time_record_matches_full_validation(two_nodes, sim, tmp_path, monkeypatch):
    job = ModelJob(
        "time",
        two_nodes,
        tmp_path / "run.json",
        names=("timed",),
        workers=1,
        time_outputs=TimeSelection(
            delivery=True, recovery=True, fullest=True, tables_at=(0, 3)
        ),
    )
    monkeypatch.delenv("NETLAB_CHECK_EVERY_BUILD", raising=False)
    ordinary = _solve_and_seal(job, _run_job, None, None, None, None)
    monkeypatch.setenv("NETLAB_CHECK_EVERY_BUILD", "1")
    strict = _solve_and_seal(job, _run_job, None, None, None, None)
    assert isinstance(ordinary, _SealedJob), ordinary
    assert isinstance(strict, _SealedJob), strict
    for record in (ordinary.record, strict.record):
        assert record["status"] == "completed", record["issues"]
        assert record["questions"][0]["status"] == "answered", record["questions"][0][
            "issues"
        ]
        record.pop("content_sha256")
        record.pop("duration")
        for question in record["questions"]:
            question.pop("duration")
    assert ordinary.record == strict.record


def test_time_document_is_checked_once_at_the_output_boundary(
    two_nodes, sim, tmp_path, monkeypatch
):
    from netlab_model import _answers_schema

    calls = []
    check = _answers_schema.check_answers

    def counted(document, *args, **kwargs):
        calls.append(document["answers"][0]["question"])
        check(document, *args, **kwargs)

    monkeypatch.setattr(_answers_schema, "check_answers", counted)
    monkeypatch.delenv("NETLAB_CHECK_EVERY_BUILD", raising=False)
    direct = run(nm.build_model(two_nodes), names="timed", workers=1)
    assert direct["timed"].status == "answered"
    assert direct["timed"].time_studies
    assert calls == ["timed"]
    calls.clear()

    job = ModelJob(
        "time", two_nodes, tmp_path / "run.json", names=("timed",), workers=1
    )

    def solve(job, **kwargs):
        record = _run_job(job, **kwargs)
        assert calls == []
        return record

    sealed = _solve_and_seal(job, solve, None, None, None, None)
    assert isinstance(sealed, _SealedJob), sealed
    assert sealed.record["questions"][0]["status"] == "answered"
    assert calls == ["timed"]


@pytest.mark.parametrize(
    ("limit", "status", "covered_end", "loss"),
    [
        ({"event_budget": 1}, "budget_exceeded", 1, 0),
        ({"event_budget": 7}, "budget_exceeded", 3, 4),
        ({"baseline_iterations": 1}, "incomplete_baseline", 0, None),
    ],
)
def test_stopped_time_answer_is_published_but_not_reusable(
    two_nodes, sim, tmp_path, monkeypatch, limit, status, covered_end, loss
):
    real_run = sim.run

    def short(request, **kwargs):
        return real_run(request, **limit, **kwargs)

    monkeypatch.setattr(sim, "run", short)
    job = ModelJob(
        "short",
        two_nodes,
        tmp_path / "short.json",
        names=("static", "timed"),
        workers=1,
    )
    result = _publish(job, _run_job(job))
    assert result.status == "completed", result.issues
    reopened = read_run(job.output)
    record = json.loads(job.output.read_text())
    _, question = record["questions"]
    observation = question["observation"]
    (answer,) = observation["document"]["answers"]
    (study,) = answer["result"]["studies"]
    (row,) = study["runs"]
    assert row["run"]["status"] == status
    assert row["run"]["covered"] == [0, covered_end]
    assert observation["time_metrics"] == [
        {"worst_loss": None, "weighted_loss": None, "largest_convergence": None}
    ]
    (reading,) = reopened["timed"].time_studies
    (short_run,) = reading.runs
    assert short_run.status == status and not short_run.complete
    assert short_run.lost == (
        None
        if loss is None
        else Quantity(Fraction(loss), (reopened["timed"].rate_unit, "s"))
    )
    assert reopened["static"].cases[0].delivered["gold"].amount == 2
    facts = screen_summary(reopened)["question_facts"]["timed"]
    (shown,) = facts["readings"]
    assert shown["basis"] == "first_incomplete" and not shown["complete"]
    assert Fraction(shown["covered"][1]["exact"]) == covered_end
    measured = shown["values"]["lost_volume"]
    assert (None if measured is None else Fraction(measured["exact"])) == loss
    assert (
        reading.worst_loss
        is reading.weighted_loss
        is reading.largest_convergence
        is None
    )
    assert _publish(job, with_wheel_identities(record)).reuse_key is None


def test_sim_hint_runs_the_same_ungated_python_job(two_nodes, sim, tmp_path):
    source = tmp_path / "one_link.yaml"
    source.write_text(yaml.safe_dump(two_nodes))
    root = Path(__file__).resolve().parents[1]
    hint = subprocess.run(
        [str(Path(sys.executable).parent / "netlab-sim"), "run", str(source)],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=60,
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
        timeout=60,
    )
    path = tmp_path / "cli" / "one_link.run.json"
    assert cli_process.returncode == 0, cli_process.stderr
    assert cli_process.stdout.splitlines() == [
        "one_link",
        "  static  healthy 2 Gb/s",
        "  timed   lost 4 Gb, stable from 3 s",
        "          lost for 2 s, at most 2 Gb/s",
        f"  {path}",
    ]
    cli = json.loads(path.read_text())
    job = ModelJob("one_link", source, tmp_path / "python.json")
    run_jobs((job,))
    python = json.loads(job.output.read_text())
    for record in (cli, python):
        assert record["duration"] >= 0
        for question in record["questions"]:
            assert question.pop("duration") >= 0
    assert cli["settings"] == python["settings"]
    assert cli["provenance"]["model"] == python["provenance"]["model"]
    assert cli["questions"] == python["questions"]


def test_recovery_selection_is_checked_when_read(two_nodes, tmp_path):
    settings = TimeSelection(delivery=True, recovery=True)
    source = tmp_path / "recovery.yaml"
    source.write_text(yaml.safe_dump(two_nodes))
    job = ModelJob(
        "recovery",
        source,
        tmp_path / "recovery.run.json",
        names=("timed",),
        workers=1,
        time_outputs=settings,
    )
    run_jobs((job,))
    opened = read_run(job.output)
    assert opened.time_outputs == settings
    wire = json.loads(job.output.read_bytes())
    assert tuple(wire)[:5] == ("schema", "row", "coordinates", "status", "source")
    assert Path(wire["source"]["name"]).name == source.name
    assert (
        wire["source"]["sha256"] == "sha256:" + sha256(source.read_bytes()).hexdigest()
    )
    wire["source"]["name"] = "different.yaml"
    job.output.write_text(json.dumps(wire))
    with pytest.raises(ValueError, match="source header does not match"):
        read_run(job.output)
    wire["source"]["name"] = wire["provenance"]["input_files"][0]["path"]
    answer = wire["questions"][0]["observation"]["document"]["answers"][0]
    row = answer["result"]["studies"][0]["runs"][0]
    initial = row["recovery"]["initial"][0]["routes"]
    initial.append({**initial[0], "next_hops": []})
    job.output.write_text(json.dumps(wire))
    with pytest.raises(ValueError, match="Duplicate recovery route"):
        read_run(job.output)
    wire["schema"] = "netlab-run/7"
    job.output.write_text(json.dumps(wire))
    with pytest.raises(
        ValueError, match=r"expected a netlab-run/10 record.+Rerun the job"
    ):
        read_run(job.output)


def test_failure_events_distinguish_a_case_name_from_the_same_link():
    from types import SimpleNamespace

    from netlab._time_failures import failure_spans, time_causes
    from netlab._view_moment import _lasting

    link = {"link": "ab"}
    picked = {"failure": "ab", "effect": "down", "element": link}
    case = {"kind": "case", "failure": "ab"}
    process = {"kind": "process"}
    events = [
        dict(
            kind="failed",
            instant="0",
            position=0,
            cause=case,
            element=link,
            change={"down": {"links": [link]}},
        ),
        dict(kind="failed", instant="1", position=1, cause=process, element=link),
        dict(kind="repaired", instant="2", position=2, cause=process, element=link),
    ]
    row = {"case": {"causes": [picked]}, "events": events}
    random = {**picked, "failure": "random_failures", "kind": "process"}
    assert time_causes(row) == (picked, random)
    first, second = failure_spans(row)
    assert (first.cause, first.start, first.stop) == (picked, 0, None)
    assert (second.cause, second.start, second.stop) == (random, 1, 2)
    assert [json.loads(cause) for cause in _lasting(SimpleNamespace(_row=row))] == [
        picked
    ]
