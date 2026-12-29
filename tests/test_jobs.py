"""Model job witnesses with expected amounts derived from the input network."""

import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import netlab_model as nm
import numpy as np
import pytest
import yaml

import netlab.jobs as jobs
from dev.regenerate_fixtures import regenerate_fixtures
from netlab import ModelJob, StaticSelection, read_run, run_jobs
from netlab.artifacts import fingerprint
from netlab.jobs import _publish, _run_job
from netlab.metrics.cost_rates import CostPowerObservation, cost_power_rates
from netlab.results import Quantity
from netlab.views import RunExplorer
from tests.record_samples import answer_of, units, with_wheel_identities

DIAMOND = Path(__file__).parent / "data/models/placement_diamond.yaml"


def test_model_python_guide_examples(tmp_path):
    root = DIAMOND.parents[3]
    guide = (root / "docs/python.md").read_text()
    copied = tmp_path / "tests/data/models/placement_diamond.yaml"
    copied.parent.mkdir(parents=True)
    shutil.copyfile(DIAMOND, copied)
    sections = [
        guide.split(f"## {heading}\n", 1)[1].split("\n## ", 1)[0]
        for heading in (
            "Run a NetLab-Model model in Python",
            "Run model jobs in Python",
        )
    ]
    architecture = (root / "dev/ARCHITECTURE.md").read_text()
    sections.append(
        architecture.split("### Repeat a recorded run", 1)[1].split("\n## ", 1)[0]
    )
    for section in sections:
        if section == sections[-1]:
            copied.unlink()  # The replay must not consult the original input.
        (block,) = re.findall(r"```python\n(.*?)```", section, re.DOTALL)
        path = tmp_path / "example.py"
        path.write_text(block, encoding="utf-8")
        result = subprocess.run(
            [sys.executable, "-B", str(path)],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert result.returncode == 0, result.stderr
        assert result.stdout == "5 Gb/s\n"
    original = tmp_path / "build/kept.run.json"
    first = _read(original)
    second = _read(tmp_path / "build/kept.repeated.run.json")
    assert first["questions"][0]["observation"] == second["questions"][0]["observation"]
    first["provenance"]["model"]["document"] += "# data changed\n"
    original.write_text(json.dumps(first), encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-B", str(path)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode != 0
    assert "does not match provenance.model.sha256" in result.stderr


def _job(root, row, name="healthy", **settings):
    return ModelJob(
        row, DIAMOND, root / f"{row}.run.json", names=(name,), workers=1, **settings
    )


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _cases(record, name):
    assert record["status"] == "completed", record["issues"]
    answer = answer_of(record, name)
    (study,) = answer["result"]["studies"]
    return [nm.unfold_case(answer, 0, case["index"]) for case in study["cases"]]


def _deliveries(record, name):
    return [units(case)[0] for case in _cases(record, name)]


def _amounts(run, question, demand="d"):
    return [case.delivered[demand].amount for case in run[question].cases]


def _slow_worker(job):
    # The row named late takes 2 s before it starts its work.
    if job.row == "late":
        job.output.with_suffix(".started").write_text(str(os.getpid()))
        time.sleep(2)
        job.output.with_suffix(".finished").touch()
    return _run_job(job)


def _four_jobs(root, *, model=DIAMOND):
    return (
        replace(_job(root, "late", "cut", timeout=1), model=model),
        _job(root, "healthy", timeout=30),
        _job(root, "cut", "cut", timeout=30),
        _job(root, "stale", "stale", timeout=30),
    )


def _blocked_worker(job):
    # The row starts and would not reach its work within any test's limit.
    job.output.with_suffix(".started").touch()
    time.sleep(60)
    job.output.with_suffix(".finished").touch()
    return _run_job(job)


def test_a_row_past_its_limit_is_stopped_and_publishes_a_timeout(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "_run_job", _blocked_worker)
    late = _four_jobs(tmp_path)[0]
    result = run_jobs((late,))[late.row]
    assert result.status == "timeout" and not tuple(result)
    assert result.reason == "Row exceeded its 1 s limit"
    record = _read(late.output)
    seal = record.pop("content_sha256")
    assert seal == fingerprint(record)
    assert record == {
        "schema": "netlab-run/10",
        "reuse_key": None,
        "row": "late",
        "coordinates": {},
        "status": "timeout",
        "source": None,
        "duration": None,
        "settings": {"timeout": 1, "names": ["cut"], "workers": 1, "outputs": {}},
        "questions": [],
        "issues": [
            {
                "rule": "timeout",
                "message": "Row exceeded its 1 s limit",
                "args": {"step": "Row", "seconds": 1},
            }
        ],
    }
    assert read_run(late.output).reason == result.reason
    # run_jobs returns once its workers have ended: the row started and was
    # stopped, not left to finish.
    assert late.output.with_suffix(".started").exists()
    assert not late.output.with_suffix(".finished").exists()


# A schedule that stops publishing fails the test after this many seconds
# instead of hanging it.
_GUARD = 25


def _wait_for(paths):
    end = time.monotonic() + _GUARD
    while not all(path.is_file() for path in paths):
        assert time.monotonic() < end, f"not published within {_GUARD} s"
        time.sleep(0.01)


def _held_worker(job):
    # The row named late holds its worker until the other rows' records are
    # published; the others start their work only after it has started.
    folder = job.output.parent
    entered = folder / "late.entered"
    if job.row == "late":
        entered.touch()
        names = (folder / "late.waits-for").read_text().split()
        others = [folder / f"{row}.run.json" for row in names]
        _wait_for(others)
        assert not job.output.exists()
        assert all(_read(path)["status"] == "completed" for path in others)
        (folder / "late.saw-others").touch()
    else:
        _wait_for([entered])
    return _run_job(job)


def _held_rows(root, *, model=DIAMOND, rows=("late", "healthy", "cut", "stale")):
    """The named rows of `_four_jobs` without a limit; late waits for the others."""
    held = [
        replace(job, timeout=None)
        for job in _four_jobs(root, model=model)
        if job.row in rows
    ]
    (root / "late.waits-for").write_text(
        " ".join(job.row for job in held if job.row != "late")
    )
    return held


@pytest.mark.parametrize("processes", [2, 4])
def test_rows_publish_while_another_row_is_still_running(
    tmp_path, monkeypatch, processes
):
    monkeypatch.setattr(jobs, "_run_job", _held_worker)
    rows = _held_rows(tmp_path)
    records = run_jobs(rows, processes=processes)
    assert (tmp_path / "late.saw-others").exists()
    # Healthy and recomputed cut can fit all 10. Kept forwarding loses its 5
    # units on B–D after the cut and cannot reroute them.
    for row, name, expected in (
        ("late", "cut", [10, 10]),
        ("healthy", "healthy", [10]),
        ("cut", "cut", [10, 10]),
        ("stale", "stale", [10, 5]),
    ):
        assert _amounts(records[row], name) == expected
    for job in rows:
        reopened = read_run(job.output)
        assert tuple(reopened) == tuple(records[job.row])
        assert _amounts(reopened, job.names[0]) == _amounts(
            records[job.row], job.names[0]
        )
    assert [job.row for job in records.plan] == [job.row for job in rows]


@pytest.mark.timeout(120)
def test_retry_replaces_only_the_late_row(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "_run_job", _slow_worker)
    late, *good = _four_jobs(tmp_path)
    records = run_jobs((late, *good), processes=4)
    assert records["late"].status == "timeout"
    before = [(job.output.read_bytes(), job.output.stat().st_ino) for job in good]

    retried = run_jobs((replace(late, timeout=30),), overwrite=True)
    assert tuple(retried) == ("late",)
    assert retried["late"].timeout == 30
    # Both before and after the cut, the surviving path can carry the full 10.
    assert _amounts(retried["late"], "cut") == [10, 10]
    assert late.output.with_suffix(".finished").exists()
    assert _amounts(read_run(late.output), "cut") == [10, 10]
    assert before == [
        (job.output.read_bytes(), job.output.stat().st_ino) for job in good
    ]


def test_repeated_failure_mask_does_not_hold_other_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "_run_job", _held_worker)
    document = yaml.safe_load(DIAMOND.read_text())
    document["questions"]["cut"].update(iterations=2, seed=3)
    rows = _held_rows(tmp_path, model=document, rows=("late", "healthy"))
    records = run_jobs(rows, processes=2)
    # Healthy was published and read while late, the row whose draws repeat
    # one mask, still held its worker.
    assert (tmp_path / "late.saw-others").exists()
    assert _amounts(records["healthy"], "healthy") == [10]
    for job in rows:
        assert read_run(job.output).status == records[job.row].status
    # B–D is the only drawable mask. Both draws must hit it, with none
    # assigned to the healthy reference. Recomputed delivery still fits 10.
    cases = _cases(_read(rows[0].output), "cut")
    assert [case["occurrences"] for case in cases] == [0, 2]
    assert cases[1]["causes"] == [
        {"failure": "cut-bd", "effect": "down", "element": {"link": "bd"}}
    ]
    assert units(cases[1]) == [10]


def test_located_model_refusal_crosses_process_boundary(tmp_path):
    source = tmp_path / "invalid.yaml"
    source.write_text(DIAMOND.read_text().replace("capacity: 11", "capacity: -1", 1))
    invalid = replace(_job(tmp_path, "invalid"), model=source)
    healthy = _job(tmp_path, "valid")
    records = run_jobs((invalid, healthy), processes=2)
    rejected = records["invalid"]
    # A negative capacity is refused at the value of the first link, line 5.
    assert rejected.status == "refused" and not tuple(rejected)
    assert list(rejected.issues) == [
        {
            "rule": "range",
            "message": "link 'ab' capacity must be a nonnegative number",
            "elements": [],
            "missing_rule": None,
            "places": [
                {
                    "source": str(source),
                    "line": 5,
                    "column": 34,
                    "key_path": ["network", "links", "ab", "capacity"],
                }
            ],
        }
    ]
    assert read_run(invalid.output).issues == rejected.issues
    assert _amounts(records["valid"], "healthy") == [10]


def test_located_question_refusal_keeps_independent_answer(tmp_path):
    source = tmp_path / "questions.yaml"
    source.write_text(DIAMOND.read_text() + "  bad: {type: placement}\n")
    job = replace(_job(tmp_path, "questions"), model=source, names=("bad", "healthy"))
    result = run_jobs((job,))[job.row]
    bad = result["bad"]
    # A placement with no demands is refused at the question. The distinct
    # healthy placement still sends all 10 units down the equal branches.
    assert bad.status == "refused" and bad.evidence is None
    assert list(bad.issues) == [
        {
            "rule": "presence",
            "message": "question 'bad' must state demands. Write demands: '**' to select every demand",
            "elements": ["bad"],
            "missing_rule": None,
            "places": [
                {
                    "source": str(source),
                    "line": 21,
                    "column": 8,
                    "key_path": ["questions", "bad"],
                }
            ],
        }
    ]
    assert tuple(result) == ("bad", "healthy")
    assert _amounts(result, "healthy") == [10]
    assert 0 <= bad.duration <= result.duration
    assert math.isfinite(result.duration)


def test_rule_refusal_points_at_the_equipment_reference(tmp_path):
    source = tmp_path / "equipment.yaml"
    text = "components: {O: {}, P: {}}\n" + DIAMOND.read_text().replace(
        "nodes: {A: {}", "nodes: {A: {hardware: {component: {components: '*'}}}"
    ).replace(
        "rules:\n",
        "rules:\n  - nodes: A\n    match: {hardware.component: {exists: true}}\n"
        "    set: {attrs.labeled: true}\n",
    )
    source.write_text(text)
    refused = replace(_job(tmp_path, "ambiguous", "healthy"), model=source)
    control = tmp_path / "one_component.yaml"
    control.write_text(text.replace("{components: '*'}", "O"))
    valid = replace(_job(tmp_path, "one_component", "healthy"), model=control)
    records = run_jobs((refused, valid))
    record = records[refused.row]
    assert record.status == "refused" and not tuple(record)
    (issue,) = record.issues
    assert issue["rule"] == "names-two"
    assert issue["message"] == (
        "hardware.component names more than one component. "
        "Write a name or selection that finds one component."
    )
    (place,) = issue["places"]
    assert place["source"] == str(source) and place["line"] == 4
    assert place["key_path"] == ["network", "nodes", "A", "hardware", "component"]
    assert _amounts(records[valid.row], "healthy") == [10]


def test_two_site_variants_from_sources_to_publications(tmp_path):
    from experiments.two_site.study import run_experiment

    records = run_experiment(tmp_path)
    assert set(records) == {"wan-10", "wan-20"}
    # A WAN cut leaves exactly c of cut capacity and a route attaining it.
    # Healthy max flow uses both routes. Shortest-path placement uses the
    # direct route until it is cut, then the route using the other WAN.
    for capacity, share in ((10, Fraction(1, 3)), (20, Fraction(2, 3))):
        row = f"wan-{capacity}"
        record = records[row]
        fit = record["fit"].cases
        cap = record["cap"].cases
        assert [case.offered["d"].amount for case in fit] == [30] * 3
        assert _amounts(record, "fit") == [capacity] * 3
        assert (
            min(case.delivered["d"].amount / case.offered["d"].amount for case in fit)
            == share
        )
        assert [[pair.flow.amount for pair in case.pairs] for case in cap] == [
            [2 * capacity],
            [capacity],
            [capacity],
        ]
        assert _amounts(read_run(tmp_path / f"{row}.run.json"), "fit") == [capacity] * 3


def _interrupt_driver(root):
    root = Path(root)
    ready = _job(root, "healthy")
    run_jobs((ready,))
    jobs._run_job = _blocked_worker
    (root / "runner.pid").write_text(str(os.getpid()))
    run_jobs((_job(root, "late", timeout=60),))


@pytest.mark.timeout(120)
def test_ctrl_c_exits_130_without_publishing_a_partial_row(tmp_path):
    command = [
        "bash",
        "-c",
        '"$@"; exit "$?"',
        "test-driver",
        sys.executable,
        "-c",
        "from tests.test_jobs import _interrupt_driver; import sys; _interrupt_driver(sys.argv[1])",
        str(tmp_path),
    ]
    with subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    ) as proc:
        ready, late = (_job(tmp_path, name).output for name in ("healthy", "late"))
        started = late.with_suffix(".started")
        runner = tmp_path / "runner.pid"
        try:
            until = time.monotonic() + 60
            while not started.exists():
                assert proc.poll() is None
                assert time.monotonic() < until, "Worker did not start"
                time.sleep(0.01)
            before = ready.read_bytes()
            # Before SIGINT the completed row has 10; the slow row has not
            # published. Cancel the running worker rather than letting it finish.
            assert _deliveries(json.loads(before), "healthy") == [10]
            os.kill(int(runner.read_text()), signal.SIGINT)
            _, stderr = proc.communicate(timeout=20)
        finally:
            if proc.poll() is None and runner.exists():
                os.kill(int(runner.read_text()), signal.SIGINT)
                proc.communicate(timeout=20)
        assert proc.returncode == 130, stderr.decode()
    assert ready.read_bytes() == before
    assert not late.exists()
    assert not late.with_suffix(".finished").exists()
    assert not list(tmp_path.glob(".netlab-*"))


def test_atomic_replace_preserves_previous_row_on_writer_failure(tmp_path, monkeypatch):
    job = _job(tmp_path, "fit")
    run_jobs((job,))
    before = job.output.read_bytes()
    # The healthy record has 10. The replacement is the cut with kept
    # forwarding and should have 5; it must remain invisible until replace.
    replacement = replace(job, names=("stale",))
    original = Path.replace

    def fail_replace(source, target):
        if target == job.output:
            assert job.output.read_bytes() == before
            assert _deliveries(_read(source), "stale") == [10, 5]
            raise OSError("injected replace failure")
        return original(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", fail_replace)
        with pytest.raises(OSError, match="injected replace failure"):
            run_jobs((replacement,), overwrite=True)
    assert job.output.read_bytes() == before
    assert list(tmp_path.iterdir()) == [job.output]
    new = run_jobs((replacement,), overwrite=True)["fit"]
    assert _amounts(new, "stale") == [10, 5]
    assert _amounts(read_run(job.output), "stale") == [10, 5]


def test_compact_writer_rejects_nonfinite_values_without_replacing(tmp_path):
    job = _job(tmp_path, "fit")
    assert _amounts(run_jobs((job,))[job.row], "healthy") == [10]
    before = job.output.read_bytes()
    assert before.endswith(b"\n") and before.count(b"\n") == 1
    assert _amounts(read_run(job.output), "healthy") == [10]
    record = json.loads(before)
    with pytest.raises(ValueError, match="duration"):
        _publish(job, {**record, "duration": math.inf})
    assert job.output.read_bytes() == before
    assert list(tmp_path.iterdir()) == [job.output]
    # A legitimate refusal still replaces a completed row.
    refusal = run_jobs([replace(job, workers=0)], overwrite=True)[job.row]
    assert refusal.status == "refused" and not tuple(refusal)
    assert refusal.reuse_key is None
    assert read_run(job.output).issues == refusal.issues
    assert job.output.read_bytes() != before


def test_plain_keeps_exact_values_and_supported_containers():
    assert jobs._plain(
        [None, "é", False, 2**80, 1.25, Fraction(2, 3), np.array([3, 5]), {2: ()}]
    ) == [None, "é", False, 2**80, 1.25, "2/3", [3, 5], {"2": []}]
    with pytest.raises(TypeError, match="Cannot record a complex reading"):
        jobs._plain(1j)


def test_pricing_reports_exact_installed_totals_and_identity(tmp_path):
    from dev.verify_metrics import diamond

    doc = diamond()
    doc["components"]["router"]["capex"] = 100.125
    doc["components"]["optic"].update(power=1.0625, power_max=2)
    source = tmp_path / "model.yaml"
    source.write_text(yaml.safe_dump(doc), encoding="utf-8")
    job = ModelJob(
        "priced", source, tmp_path / "priced.json", names=("placement",), workers=1
    )
    assert run_jobs([job])[job.row].status == "completed"
    plain = _read(job.output)
    priced_job = replace(job, price_equipment=True)
    assert run_jobs([priced_job], overwrite=True)[job.row].status == "completed"
    priced = _read(job.output)
    source.unlink()
    assert read_run(job.output).status == "completed"
    assert "equipment_totals" not in plain["provenance"]
    assert "price_equipment" not in plain["settings"]
    assert priced["settings"]["price_equipment"] is True
    # Four routers and eight optics, irrespective of placement or failures.
    assert priced["provenance"]["equipment_totals"] == {
        "capex": "833/2",
        "power": "97/2",
    }
    plain_key = _publish(job, with_wheel_identities(plain)).reuse_key
    reusable = with_wheel_identities(priced)
    priced_key = _publish(priced_job, reusable).reuse_key
    assert plain_key and priced_key and plain_key != priced_key
    invalid = _read(job.output)
    del invalid["provenance"]["equipment_totals"]
    assert _publish(priced_job, invalid).reuse_key is None
    assert read_run(job.output).reuse_key is None


def test_provider_accepted_price_gets_complete_seal(tmp_path):
    from dev.verify_metrics import diamond

    doc = diamond()
    job = ModelJob(
        "priced",
        doc,
        tmp_path / "priced.json",
        names=("placement",),
        workers=1,
        price_equipment=True,
    )
    assert run_jobs([job])[job.row].status == "completed"
    record = _read(job.output)
    # Four routers at 100 and eight optics at 2.
    assert record["provenance"]["equipment_totals"] == {"capex": "416", "power": "48"}
    sealed = _publish(job, with_wheel_identities(record))
    key = sealed.reuse_key
    assert key and read_run(job.output).reuse_key == key
    published = _read(job.output)
    seal = published.pop("content_sha256")
    assert seal == fingerprint(published)
    observation = CostPowerObservation(416, 48, 8, 1)
    assert cost_power_rates([observation]).cost_per_healthy_delivery == 52.0


def test_negative_price_is_the_model_refusal(tmp_path):
    from dev.verify_metrics import diamond

    doc = diamond()
    doc["components"]["router"]["capex"] = -100
    job = ModelJob(
        "priced",
        doc,
        tmp_path / "priced.json",
        names=("placement",),
        workers=1,
        price_equipment=True,
    )
    result = run_jobs([job])[job.row]
    # The model is refused when read, before any provenance is recorded.
    assert result.status == "refused" and _read(job.output)["provenance"] == {}
    assert result.reuse_key is None and not tuple(result)
    (issue,) = result.issues
    assert issue["rule"] == "range"
    assert issue["message"] == "components 'router' capex must be a nonnegative number"
    assert [place["key_path"] for place in issue["places"]] == [
        ["components", "router", "capex"]
    ]
    # A direct caller of the rate still gets its own refusal.
    with pytest.raises(ValueError, match="cost must be finite and nonnegative"):
        cost_power_rates([CostPowerObservation(-384, 48, 8, 1)])


def test_pricing_missing_price_refuses_only_opt_in_and_empty_inventory_prices_at_zero(
    tmp_path,
):
    from dev.verify_metrics import diamond

    doc = diamond()
    del doc["components"]["router"]["capex"]
    base = ModelJob(
        "plain", doc, tmp_path / "plain.json", names=("placement",), workers=1
    )
    priced = replace(
        base, row="priced", output=tmp_path / "priced.json", price_equipment=True
    )
    empty = _job(tmp_path, "empty", price_equipment=True)
    invalid = _job(tmp_path, "invalid", price_equipment=1)
    records = run_jobs([base, priced, empty, invalid])
    assert records["plain"].status == "completed"
    refusal = records["priced"]
    assert (
        refusal.status == "refused"
        and "equipment_totals" not in _read(priced.output)["provenance"]
    )
    (issue,) = refusal.issues
    assert issue["rule"] == "missing-fact"
    assert issue["message"] == (
        "Cost requires capex or capex_per_length on router. State the missing fact"
    )
    assert [place["key_path"] for place in issue["places"]] == [
        ["components", "router"]
    ]
    assert _read(empty.output)["provenance"]["equipment_totals"] == {
        "capex": "0",
        "power": "0",
    }
    bad = records["invalid"]
    assert bad.status == "refused" and "provenance" not in _read(invalid.output)
    (issue,) = bad.issues
    assert issue["rule"] == "process-input"
    assert [place["key_path"] for place in issue["places"]] == [["price_equipment"]]


def test_requested_cost_bins_survive_as_plain_values(tmp_path):
    model = yaml.safe_load(DIAMOND.read_text())
    links = model["network"]["links"]
    links["bd"]["capacity"] = 5
    links["ac"]["metric"] = links["cd"]["metric"] = 2
    model["demands"]["d"]["rate"] = 20
    model["domains"]["net"]["forwarding"] = {
        "routing": "centralized_te",
        "admission": "controlled",
        "source_allocation": "optimized",
    }
    a = replace(
        _job(tmp_path, "with-cost", outputs=StaticSelection(cost_distribution=True)),
        model=model,
    )
    b = replace(_job(tmp_path, "without-cost"), model=model)
    records = run_jobs((a, b), processes=2)
    # The 5-unit route has cost 1+1. The 11-unit route has cost 2+2.
    for record in records.values():
        assert _amounts(record, "healthy") == [16]
    with_readings = _read(a.output)
    (with_cost,) = _cases(with_readings, "healthy")
    (without_cost,) = _cases(_read(b.output), "healthy")
    (row,) = with_cost["rows"]
    cost = row["cost_distribution"]
    assert cost["kind"] == "delivered_by_path_cost"
    assert cost["cost_domain"] == "physical_network"
    assert [
        (item["physical_path_cost"], item["delivered_units"]) for item in cost["bins"]
    ] == [
        (2, 5),
        (4, 11),
    ]
    (plain,) = without_cost["rows"]
    assert "cost_distribution" not in plain
    assert "reference_cost" not in with_readings["questions"][0]["observation"]


def test_reference_costs_are_an_opt_in_output_of_computed_placements(tmp_path):
    document = yaml.safe_load(DIAMOND.read_text())
    document["questions"]["most"] = {
        "type": "max_scale",
        "resolution": 0.01,
        "demands": "d",
    }
    base = replace(
        _job(tmp_path, "paths", outputs=StaticSelection(reference_cost=True)),
        model=document,
        names=("healthy", "cut", "stale", "most"),
    )
    invalid = _job(tmp_path, "invalid", outputs={"reference_cost": 1})
    records = run_jobs([base, invalid])
    result = records["paths"]
    assert result.status == "completed", result.issues
    record = _read(base.output)
    assert record["settings"]["outputs"] == {"reference_cost": True}
    observations = {q["name"]: q["observation"] for q in record["questions"]}
    # A to D over A-B-D costs 1+1 on the healthy network, one cost per
    # placement row, also under installed forwarding; the scale search keeps none.
    for name in ("healthy", "cut", "stale"):
        assert observations[name]["reference_cost"] == [2]
    assert "reference_cost" not in observations["most"]
    bad = records["invalid"]
    assert bad.status == "refused" and "provenance" not in _read(invalid.output)
    (issue,) = bad.issues
    assert issue["rule"] == "process-input"
    assert [place["key_path"] for place in issue["places"]] == [["outputs"]]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        # One cost fewer than the case's placement rows.
        (lambda costs: costs.clear(), "does not give one cost per placement row"),
        # A cost that is not a nonnegative whole metric.
        (lambda costs: costs.__setitem__(0, -2), "is missing or invalid"),
        (lambda costs: costs.__setitem__(0, 2.0), "is missing or invalid"),
    ],
)
def test_reference_costs_are_one_per_placement_row(tmp_path, change, message):
    job = _job(tmp_path, "paths", "cut", outputs=StaticSelection(reference_cost=True))
    assert run_jobs([job])["paths"]["cut"].evidence["reference_cost"] == [2]
    record = _read(job.output)
    (question,) = record["questions"]
    costs = question["observation"]["reference_cost"]
    assert costs == [2]
    change(costs)
    # Sealed again, so only the list's own check can refuse it.
    question["expected"]["reference_cost_sha256"] = fingerprint(costs)
    with pytest.raises(
        ValueError, match=f"Question 'cut': observation.reference_cost {message}"
    ):
        _publish(job, record)


def test_reference_costs_are_kept_only_where_the_row_asks(tmp_path):
    asked = _job(tmp_path, "asked", "cut", outputs=StaticSelection(reference_cost=True))
    plain = _job(tmp_path, "plain", "cut")
    records = run_jobs([asked, plain])
    assert records["asked"]["cut"].evidence["reference_cost"] == [2]
    assert "reference_cost" not in records["plain"]["cut"].evidence
    kept = _read(asked.output)["questions"][0]
    # The plain row's question gains the costs and their digest from the other.
    added = _read(plain.output)
    (question,) = added["questions"]
    assert "reference_cost" not in question["observation"]
    question["observation"]["reference_cost"] = kept["observation"]["reference_cost"]
    question["expected"]["reference_cost_sha256"] = kept["expected"][
        "reference_cost_sha256"
    ]
    message = (
        "Question 'cut': observation.reference_cost does not match the row's outputs"
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        _publish(plain, added)
    # The asking row without its costs is refused the same way.
    dropped = _read(asked.output)
    del dropped["questions"][0]["observation"]["reference_cost"]
    with pytest.raises(ValueError, match=re.escape(message)):
        _publish(asked, dropped)


def _snap(model):
    return {
        "results": {
            "snap": {
                "model": {
                    "digest": nm.view_digest(model),
                    "producer": "hand",
                },
                "forwarding": [
                    {
                        "node": "A",
                        "domain": "net",
                        "destination": "D",
                        "next_hops": [{"link": "ab"}],
                    },
                    {
                        "node": "B",
                        "domain": "net",
                        "destination": "D",
                        "next_hops": [{"link": "bd"}],
                    },
                    {
                        "node": "D",
                        "domain": "net",
                        "destination": "D",
                        "action": "receive",
                    },
                ],
            }
        }
    }


@pytest.mark.parametrize(
    ("capacity", "rate", "offered", "delivered"),
    [(11, 10, 10, 10), (2.5, 2.25, 3, 2)],
)
def test_recorded_table_documents_are_rebuilt_in_worker(
    tmp_path, capacity, rate, offered, delivered
):
    model = yaml.safe_load(DIAMOND.read_text())
    model["network"]["links"]["bd"]["capacity"] = capacity
    model["demands"]["d"]["rate"] = rate
    model["questions"]["replay"] = {
        "type": "placement",
        "demands": "d",
        "failures": ["cut-bd"],
        "forwarding": {"table": "snap"},
    }
    table = _snap(nm.build_model(model))
    source = tmp_path / "table.yaml"
    source.write_text(yaml.safe_dump(table))
    rows = [
        replace(_job(tmp_path, row, "replay"), model=model, results=(entry,))
        for row, entry in (("document", table), ("path", source))
    ]
    batch = run_jobs(rows, processes=2)
    for row in rows:
        # All offers use B–D. Before its cut, 2.5/1 capacity quanta give
        # 2 units and 2.25/1 offer quanta ask for 3. After the cut none arrive.
        assert _amounts(batch[row.row], "replay") == [delivered, 0]
        record = _read(row.output)
        healthy, cut = _cases(record, "replay")
        for case in (healthy, cut):
            assert units(case, "offered") == [offered]
        assert cut["pairs"][0]["dropped_units"] == offered


def test_external_source_count_and_file_slots_survive_equal_table_content(tmp_path):
    model = yaml.safe_load(DIAMOND.read_text())
    table = _snap(nm.build_model(model))
    file = tmp_path / "tables.json"
    file.write_text(json.dumps(table))
    job = replace(_job(tmp_path, "same"), model=model)
    keys = []
    snapshots = []
    for sources, slot, count in (
        ((file, table), 0, 2),
        ((table, file), 1, 2),
        ((table, file, {}), 1, 3),
    ):
        row = replace(job, results=sources)
        assert _amounts(run_jobs([row], overwrite=True)[row.row], "healthy") == [10]
        raw = _read(row.output)
        facts = raw["provenance"]
        assert facts["results_count"] == count
        assert [table["input"] for table in facts["tables"]] == [0, 1]
        snapshots.append(facts["tables"])
        (source,) = facts["input_files"]
        assert source["kind"] == "results" and source["input"] == slot
        assert source["path"] == str(file)
        keys.append(_publish(row, with_wheel_identities(raw)).reuse_key)
    assert snapshots[0] == snapshots[1] == snapshots[2]
    first, reordered, extended = keys
    assert first and reordered and extended
    assert first != reordered, "moving the file to another slot must change the key"
    assert reordered != extended, "adding an empty source must change the key"


def test_pooled_replay_refusal_keeps_authored_demand_mode_place(tmp_path):
    source = tmp_path / "replay.yaml"
    document = (
        DIAMOND.read_text().replace(
            "source: A, destination:", "source: [A, B], mode: combine, destination:"
        )
        + "  replay: {type: placement, demands: d, forwarding: {table: snap}}\n"
    )
    source.write_text(document)
    refused = replace(
        _job(tmp_path, "combine", "replay"),
        model=source,
        results=(_snap(nm.read_model(source)),),
    )
    pairwise = tmp_path / "pairwise.yaml"
    pairwise.write_text(document.replace("mode: combine", "mode: pairwise"))
    valid = replace(
        _job(tmp_path, "pairwise", "replay"),
        model=pairwise,
        results=(_snap(nm.read_model(pairwise)),),
    )
    records = run_jobs((refused, valid), processes=2)
    question = records["combine"]["replay"]
    assert question.status == "refused" and question.evidence is None
    (issue,) = question.issues
    assert issue["rule"] == "missing-rule" and issue["elements"] == ["d"]
    assert issue["places"] == [
        {
            "source": str(source),
            "line": 14,
            "column": 29,
            "key_path": ["demands", "d", "mode"],
        }
    ]
    # Pairwise splits 10 evenly across A and B; both paths share B–D's
    # 11-unit capacity, so their two 5-unit leaves fit together.
    (case,) = records["pairwise"]["replay"].cases
    assert [leaf.delivered.amount for leaf in case.leaves] == [5, 5]
    assert [leaf.offered.amount for leaf in case.leaves] == [5, 5]
    losses = RunExplorer(read_run(valid.output)).sites("replay", 0)["losses"]
    assert (losses["cause"], losses["lost_path"]) == (None, None)


@pytest.mark.parametrize(
    ("capacity", "rate", "offered", "delivered"),
    [(0.75, 1.25, 5, 3), (0.625, 1.0625, 5, 2)],
)
def test_quantized_counts_and_loads_keep_their_units(
    tmp_path, capacity, rate, offered, delivered
):
    model = {
        "units": {"resolution": 0.25},
        "network": {
            "nodes": {"A": {}, "B": {}},
            "links": {"ab": {"ends": ["A", "B"], "capacity": capacity}},
        },
        "rules": [{"nodes": "**", "set": {"local_repair": False, "switchover": False}}],
        "domains": {
            "net": {
                "nodes": "**",
                "forwarding": {"routing": "shortest_paths", "admission": "none"},
            }
        },
        "demands": {"d": {"source": "A", "destination": "B", "rate": rate}},
        "questions": {"healthy": {"type": "placement", "demands": "d"}},
    }
    input_job = replace(
        _job(tmp_path, "quarter", outputs=StaticSelection(loads=True)), model=model
    )
    result = run_jobs((input_job,))["quarter"]
    (reading,) = result["healthy"].cases
    assert reading.delivered["d"] == Quantity(Fraction(delivered, 4), "Gb/s")
    assert reading.offered["d"] == Quantity(Fraction(offered, 4), "Gb/s")
    for run in (result, read_run(input_job.output)):
        (reading,) = run["healthy"].cases
        assert reading.loads[("domain", "net")][("ab", "A", None)] == Quantity(
            Fraction(delivered, 4), "Gb/s"
        )
    record = _read(input_job.output)
    (case,) = _cases(record, "healthy")
    # At q=1/4, the second row has 2.5 capacity quanta (round down to 2)
    # and 4.25 offered quanta (round up to 5). The first row is exact.
    answer = answer_of(record, "healthy")
    assert answer["q"] == "1/4" and answer["rate_unit"] == "Gb/s"
    assert case["demands"] == [
        {
            "demand": "d",
            "offered_units": offered,
            "delivered_units": delivered,
            "lost_capacity_units": offered - delivered,
            "lost_path_units": 0,
            "excused_units": 0,
        }
    ]
    (scope,) = case["scopes"]
    # Loads are in rate units: delivered quanta of 1/4.
    assert scope["loads"] == {"ab": {"A": str(Fraction(delivered, 4)), "B": 0}}


def test_placement_job_records_shared_link_grants(tmp_path):
    model = {
        "units": {"resolution": 1},
        "network": {
            "nodes": {"A": {}, "B": {}},
            "links": {"ab": {"ends": ["A", "B"], "capacity": 9}},
        },
        "domains": {
            "net": {
                "nodes": "**",
                "forwarding": {"routing": "shortest_paths"},
            },
        },
        "demands": {
            "a": {"source": "A", "destination": "B", "rate": 10},
            "b": {"source": "A", "destination": "B", "rate": 10},
        },
        "questions": {"healthy": {"type": "placement", "demands": "**"}},
    }
    job = ModelJob(
        "shared",
        model,
        tmp_path / "shared.json",
        workers=1,
        outputs=StaticSelection(loads=True, drops_by_edge=True),
    )
    records = run_jobs((job,))
    record = _read(job.output)
    (reading,) = records[job.row]["healthy"].cases
    assert reading.delivered == {"a": Quantity(5, "Gb/s"), "b": Quantity(4, "Gb/s")}
    (case,) = _cases(record, "healthy")
    # With default controlled admission, equal asks alternate whole units,
    # with the earlier address winning ties. Four pairs use eight units and
    # a takes the ninth. Unadmitted units never reach the link.
    assert [
        (
            demand["offered_units"],
            demand["delivered_units"],
            demand["lost_capacity_units"],
        )
        for demand in case["demands"]
    ] == [(10, 5, 5), (10, 4, 6)]
    assert [
        (row["demand"], row["result"]["delivered_units"]) for row in case["rows"]
    ] == [
        ("a", 5),
        ("b", 4),
    ]
    (scope,) = case["scopes"]
    assert scope["loads"] == {"ab": {"A": 9, "B": 0}}
    assert [row["result"]["edge_drops"] for row in case["rows"]] == [[], []]


def _invalid_build(model):
    document = nm.model_document(model)
    document["network"]["links"]["ab"]["capacity"] = -1
    return nm.build_model(document)


def test_pipeline_records_a_refused_build_beside_a_valid_row(tmp_path):
    from netlab_topogen import Step

    bad = _job(tmp_path, "bad")
    good = _job(tmp_path, "good")
    rows = (replace(bad, recipe=({"invalid": {}},)), good)
    records = run_jobs(
        rows,
        steps={
            "invalid": Step(_invalid_build, writes=("network.links",)),
            "unused": Step(lambda model: model),
        },
    )
    assert records["bad"].status == "refused"
    assert records["bad"].issues[0]["rule"] == "range"
    assert not tuple(records["bad"])
    assert [job.row for job in records.plan] == ["bad", "good"]
    # The valid uncut diamond runs even though the other build refused.
    assert _amounts(records["good"], "healthy") == [10]


def test_model_job_lists_and_answers_leaves_not_groups(tmp_path):
    model = DIAMOND.with_name("question_group.yaml")
    job = ModelJob("group", model, tmp_path / "group.json", workers=1)
    result = run_jobs([job])[job.row]
    assert list(result) == [
        "healthy",
        "night/fit",
        "night/grow",
    ]
    for name in ("healthy", "night/fit"):
        assert result[name].status == "answered"
        assert _amounts(result, name, "base") == [5]
    # 10 units on the only link, against an offer of 5.
    assert result["night/grow"].cases[0].scale == 2


def test_fixture_regeneration_publishes_answered_questions(tmp_path):
    root = DIAMOND.parents[3]
    text = (root / "tests/data/README.md").read_text()
    (block,) = re.findall(r"```python\n(.*?)```", text, re.DOTALL)
    path = tmp_path / "generate.py"
    path.write_text(block, encoding="utf-8")
    (tmp_path / "dev").symlink_to(root / "dev", target_is_directory=True)
    result = subprocess.run(
        [sys.executable, "-B", str(path)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    expected = Path("build/fixtures/placement_diamond.run.json")
    assert result.stdout.splitlines() == [str(expected)]
    target = tmp_path / expected
    record = _read(target)
    # Recompute after the cut to recover all 10, or keep the split and get 5.
    assert _deliveries(record, "cut") == [10 * 4096, 10 * 4096]
    assert _deliveries(record, "healthy") == [10 * 4096]
    assert _deliveries(record, "stale") == [10 * 4096, 5 * 4096]
    (step,) = record["build"]["steps"]
    assert step["name"] == "scale_question"
    healthy, cut = _cases(record, "bound")
    # After the cut only A-C-D carries 11 of the offer 10: 11/10 on the grid.
    assert healthy["scale"] == "11/5" and cut["scale"] == "11/10"
    best = healthy["history"][healthy["best_probe"]]
    assert best["totals"]["delivered_units"] == 22 * 4096
    assert list(target.parent.iterdir()) == [target]


def test_fixture_regeneration_leaves_the_previous_record_on_refusal(
    tmp_path, monkeypatch
):
    from dev import regenerate_fixtures as fixtures

    monkeypatch.setattr(fixtures, "_scale_question", _invalid_build)
    target = tmp_path / "placement_diamond.run.json"
    target.write_text("previous")
    with pytest.raises(
        RuntimeError, match="link 'ab' capacity must be a nonnegative number"
    ):
        regenerate_fixtures(tmp_path)
    assert target.read_text() == "previous"
    assert list(tmp_path.iterdir()) == [target]


def test_invalid_batch_cannot_overwrite_model_or_another_output(tmp_path):
    source = tmp_path / "source.yaml"
    source.write_bytes(DIAMOND.read_bytes())
    valid = replace(_job(tmp_path, "first"), model=source)
    competing = replace(_job(tmp_path, "second"), output=valid.output)
    for conflict in (competing, replace(competing, output=source)):
        with pytest.raises(ValueError, match="Output overlaps"):
            run_jobs((valid, conflict), overwrite=True)
    with pytest.raises(ValueError, match="steps must map nonempty names"):
        run_jobs([valid], steps={"bad": object()})
    for timeout in (0, -1, float("inf"), float("nan")):
        rejected = replace(_job(tmp_path, "rejected"), timeout=timeout)
        record = run_jobs((rejected,), overwrite=True)["rejected"]
        assert record.status == "refused"
        assert "finite positive timeout" in record.issues[0]["message"]
    assert source.read_bytes() == DIAMOND.read_bytes()
    empty = run_jobs(())
    assert not empty and empty.plan == () and not valid.output.exists()
    # Removing the conflict runs the same source, with uncut delivery of 10.
    assert _amounts(run_jobs((valid,))["first"], "healthy") == [10]


def test_a_scale_search_publishes_edge_flows_and_loads(tmp_path):
    document = yaml.safe_load(DIAMOND.read_text())
    document["questions"]["most"] = {
        "type": "max_scale",
        "resolution": 0.01,
        "demands": "d",
    }
    rows = [
        ModelJob(
            flag,
            document,
            tmp_path / f"{flag}.json",
            names=("healthy", "scaled"),
            workers=1,
            outputs=StaticSelection(**{flag: True}),
        )
        for flag in ("loads", "edge_flows")
    ]
    document["questions"]["scaled"] = {
        "type": "placement",
        "demands": "d",
        "scale": "most",
    }
    records = run_jobs(rows)
    loads, flows = records["loads"], records["edge_flows"]
    assert loads.status == flows.status == "completed"
    for record in (loads, flows):
        assert [record[name].status for name in record] == ["answered"] * 3
        assert record["most"].cases[0].scale == Fraction(11, 5)
        assert _amounts(record, "healthy") == [10]
        assert _amounts(record, "scaled") == [22]

    # Both 11-unit paths are saturated at the best scale, with no reverse offer.
    expected_flows = {
        "ab": {"A": 11, "B": 0},
        "ac": {"A": 11, "C": 0},
        "bd": {"B": 11, "D": 0},
        "cd": {"C": 11, "D": 0},
    }

    def edge_flows(answer):
        (study,) = answer["result"]["studies"]
        (case,) = study["cases"]
        (row,) = case["rows"]
        return row["edge_flows"]["links"]

    for record in (loads, read_run(rows[0].output)):
        (answer,) = record["most"].evidence["document"]["answers"]
        (study,) = answer["result"]["studies"]
        (case,) = study["cases"]
        assert case["scopes"] == [
            {"scope": {"kind": "domain", "address": "net"}, "loads": expected_flows}
        ]
        (answer,) = record["scaled"].evidence["document"]["answers"]
        (study,) = answer["result"]["studies"]
        (case,) = study["cases"]
        (scope,) = case["scopes"]
        assert scope["loads"] == expected_flows

    assert edge_flows(answer_of(_read(rows[1].output), "most")) == expected_flows
    for result in (flows, read_run(rows[1].output)):
        (answer,) = result["most"].evidence["document"]["answers"]
        witness = edge_flows(answer)
        assert witness == expected_flows
        witness["ab"]["A"] = 0
        (fresh,) = result["most"].evidence["document"]["answers"]
        assert edge_flows(fresh) == expected_flows


def test_the_request_keeps_the_readings_its_row_asked_for(tmp_path):
    # The row asks for residual capacity and link loads; the module's
    # document keeps both, and the record check refuses outputs it does not know.
    from copy import deepcopy

    job = ModelJob(
        "row",
        DIAMOND,
        tmp_path / "row.json",
        names=("healthy",),
        workers=1,
        outputs=StaticSelection(residual=True, loads=True),
    )
    result = run_jobs([job])["row"]
    assert result.status == "completed", result.issues
    record = _read(job.output)
    (case,) = _cases(record, "healthy")
    assert all("residual" in row for row in case["rows"])
    assert all("loads" in scope for scope in case["scopes"])
    assert _publish(job, with_wheel_identities(record)).reuse_key
    for change in (
        lambda r: r["settings"]["outputs"].update(residual="yes"),
        lambda r: r["settings"]["outputs"].update(flows=True),
    ):
        changed = deepcopy(record)
        change(changed)
        with pytest.raises(ValueError, match="settings.outputs"):
            _publish(job, changed)


@pytest.mark.parametrize(
    ("outputs", "path"),
    [
        ({"loads": True}, ["outputs"]),
        (StaticSelection(forwarding=True), ["outputs", "forwarding"]),
    ],
)
def test_job_rejects_nonportable_or_untyped_outputs_before_dispatch(
    tmp_path, outputs, path
):
    invalid = _job(tmp_path, "invalid", outputs=outputs)
    valid = _job(
        tmp_path, "valid", outputs=StaticSelection(loads=True, forwarding=False)
    )
    batch = run_jobs([invalid, valid])
    assert batch["invalid"].status == "refused" and not tuple(batch["invalid"])
    (issue,) = batch["invalid"].issues
    assert issue["rule"] == "process-input"
    assert issue["places"][0]["key_path"] == path
    record = _read(invalid.output)
    assert record["settings"]["outputs"] is None
    assert record["rejected_settings"]["outputs"]["applied"] is None
    assert _amounts(batch["valid"], "healthy") == [10]
    assert _read(valid.output)["settings"]["outputs"] == {"loads": True}
