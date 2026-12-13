"""Model job boundary regressions, with independent checks of the data at risk."""

import json
import os
import signal
import sys
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType
from unittest.mock import patch

import netlab_model as nm
import numpy as np
import pytest
import yaml
from netlab_topogen import Step

import netlab.jobs as jobs
from netlab.artifacts import atomic_path
from netlab.jobs import ModelJob, _run_job, run_jobs
from netlab.pipeline import run_pipeline
from tests.record_samples import answer_of, units
from tests.test_jobs import DIAMOND, _cases, _deliveries, _snap


def _row(root, name, **kwargs):
    return ModelJob(name, DIAMOND, root / f"{name}.json", **kwargs)


def test_case_aliases_do_not_overwrite_inputs_or_missing_outputs(tmp_path):
    authored = tmp_path / "Input.yaml"
    authored.write_bytes(DIAMOND.read_bytes())
    upper = tmp_path / "INPUT.yaml"
    output = tmp_path / "result.json"
    alias = tmp_path / "RESULT.json"
    a = replace(_row(tmp_path, "one", workers=1), output=output)
    b = replace(_row(tmp_path, "two", workers=1), output=alias)
    if upper.exists():
        for rows, names in (
            ((a, b), (output, alias)),
            ((replace(a, model=authored, output=upper),), (authored, upper)),
        ):
            with pytest.raises(ValueError) as error:
                run_jobs(rows, processes=2)
            assert all(str(path) in str(error.value) for path in names)
            assert authored.read_bytes() == DIAMOND.read_bytes()
            assert not output.exists()
    else:
        # Distinct spellings may legally publish distinct files on this volume.
        records = run_jobs((a, b), processes=2)
        assert _deliveries(records["one"], "healthy") == [10]
        assert _deliveries(records["two"], "healthy") == [10]
        assert not output.samefile(alias)


def _read_rate(model, *, data):
    document = nm.model_document(model)
    document["demands"]["d"]["rate"] = int(data)
    return nm.build_model(document)


def test_a_recipe_file_is_an_input_of_the_entire_plan(tmp_path):
    data = tmp_path / "rate.txt"
    data.write_bytes(b"7\n")
    ready = _row(tmp_path, "ready", workers=1)
    build = _row(tmp_path, "build", workers=1)
    recipe = ({"rate": {"data": str(data)}},)
    steps = {"rate": Step(_read_rate, writes=("demands",), files=("data",))}
    for output, other in ((ready, build), (build, ready)):
        left = replace(output, output=data)
        rows = (
            (left if output == ready else other, ()),
            (left if output == build else other, recipe),
        )
        with pytest.raises(ValueError) as error:
            run_pipeline(rows, steps=steps, processes=2)
        assert str(error.value).count(str(data)) == 2
        assert data.read_bytes() == b"7\n"
        assert not output.output.exists() and not other.output.exists()
    records = run_pipeline(((ready, ()), (build, recipe)), steps=steps, processes=2)
    assert _deliveries(records["build"], "healthy") == [7]
    assert data.read_bytes() == b"7\n"


def _near_deadline_worker(job):
    start = time.perf_counter()
    original = jobs._run_questions

    def delayed(*args, **kwargs):
        record = original(*args, **kwargs)
        time.sleep(max(0, 0.26 - (time.perf_counter() - start)))
        return record

    with patch.object(jobs, "_run_questions", delayed):
        return _run_job(job)


def test_parent_rejects_a_completed_result_arriving_after_the_limit(
    tmp_path, monkeypatch
):
    # Simulate the pool observing the result just before its next timeout sweep.
    original = jobs.TaskQueue.submit

    def slow_sweep(self, function, *args, timeout=None, **kwargs):
        return original(self, function, *args, timeout=5, **kwargs)

    monkeypatch.setattr(jobs.TaskQueue, "submit", slow_sweep)
    monkeypatch.setattr(jobs, "_run_job", _near_deadline_worker)
    job = _row(tmp_path, "late", names="healthy", workers=1, timeout=0.25)
    record = run_jobs((job,))["late"]
    # All ten could fit, but even a numerically right late answer must not publish.
    assert record["status"] == "timeout", record
    assert record["duration"] >= 0.26 and record["questions"] == []
    assert json.loads(job.output.read_text()) == record


def _slow_builder(model, *, marker, sibling):
    marker = Path(marker)
    marker.write_text(str(os.getpid()))
    while not Path(sibling).exists():
        time.sleep(0.01)
    marker.with_suffix(".sibling").touch()
    time.sleep(1.5)
    marker.with_suffix(".finished").touch()
    return model


def test_build_limit_runs_in_its_own_process_without_holding_ready_rows(tmp_path):
    ready = _row(tmp_path, "ready", workers=1)
    slow = _row(tmp_path, "slow", workers=1, timeout=5)
    marker = tmp_path / "build.pid"
    recipe = ({"slow": {"marker": str(marker), "sibling": str(ready.output)}},)
    records = run_pipeline(
        ((ready, ()), (slow, recipe)),
        steps={"slow": Step(_slow_builder)},
        processes=2,
        build_timeout=0.9,
    )
    assert _deliveries(records["ready"], "healthy") == [10]
    assert int(marker.read_text()) != os.getpid()
    assert marker.with_suffix(".sibling").exists()
    assert not marker.with_suffix(".finished").exists()
    assert records["slow"]["status"] == "timeout"
    assert records["slow"]["settings"]["timeout"] == 5
    assert records["slow"]["build"]["timeout"] == 0.9
    # Successful builds separately record an actual build duration and solve time.
    okay = run_pipeline(
        ((slow, ({"identity": {}},)),),
        steps={"identity": Step(_identity)},
        build_timeout=5,
    )["slow"]
    assert _deliveries(okay, "healthy") == [10]
    assert 0 <= okay["build"]["duration"] <= 5 and 0 <= okay["duration"] <= 5


def test_process_inputs_are_materialized_once_before_any_submission(tmp_path):
    document = MappingProxyType(yaml.safe_load(DIAMOND.read_text()))
    job = replace(
        _row(
            tmp_path,
            "normalized",
            names="healthy",
            workers=np.int64(1),
            timeout=np.int64(3),
            outputs=MappingProxyType({"loads": np.bool_(True)}),
        ),
        model=document,
    )
    result = run_jobs((job,))[job.row]
    assert _deliveries(result, "healthy") == [10]
    assert json.loads(job.output.read_text())["settings"] == {
        "names": ["healthy"],
        "workers": 1,
        "timeout": 3.0,
        "outputs": {"loads": True},
    }
    untouched = _row(tmp_path, "untouched", workers=1)
    unknown = replace(job, model={"network": object()})
    adjacent = run_jobs((untouched, unknown))
    assert _deliveries(adjacent["untouched"], "healthy") == [10]
    assert adjacent[unknown.row]["status"] == "refused"
    assert "model['network']" in adjacent[unknown.row]["issues"][0]["message"]


def test_selected_demands_name_accounts_and_map_each_leaf_to_the_model(tmp_path):
    model = yaml.safe_load(DIAMOND.read_text())
    model["demands"] = {
        "a": {"source": "A", "destination": "D", "rate": 8},
        "skip": {"source": "A", "destination": "D", "rate": 1},
        "to-self": {"source": "A", "destination": "A", "rate": 7},
        "z-self": {"source": "D", "destination": "D", "rate": 3},
    }
    model["questions"] = {
        "selected": {"type": "placement", "demands": ["a", "to-self", "z-self"]},
        "sparse": {"type": "placement", "demands": ["skip"]},
    }
    job = replace(_row(tmp_path, "demand-positions", workers=1), model=model)
    result = run_jobs((job,))[job.row]
    # The self pairs discard 7 and 3. Only a contributes a delivery row.
    accounting = answer_of(result, "selected")["result"]["accounting"]
    assert [(entry["demand"], entry["discarded"]) for entry in accounting] == [
        ("a", 0),
        ("to-self", 7),
        ("z-self", 3),
    ]
    assert _deliveries(result, "selected") == [8]
    # The only selected demand is named by its address and fits one unit.
    (case,) = _cases(result, "sparse")
    (row,) = case["rows"]
    assert (row["demand"], row["expansion"], row["result"]["delivered_units"]) == (
        "skip",
        0,
        1,
    )


def test_cases_keep_first_draw_identity_and_selected_table(tmp_path):
    wan = yaml.safe_load(
        (DIAMOND.parents[3] / "experiments/two_site/network.yaml").read_text()
    )
    sampled = []
    for seed in (3, 18):
        model = {
            **wan,
            "questions": {
                "fit": {**wan["questions"]["fit"], "iterations": 6, "seed": seed}
            },
        }
        sampled.append(replace(_row(tmp_path, str(seed), workers=1), model=model))
    model = yaml.safe_load(DIAMOND.read_text())
    model["questions"]["capture"] = {
        "type": "placement",
        "demands": "d",
        "failures": ["cut-bd"],
        "forwarding": {"table": ["table-cut", "table-clear"]},
    }
    tables = _snap(nm.build_model(model))["results"]
    tables["table-clear"] = tables.pop("snap")
    tables["table-cut"] = {
        "model": tables["table-clear"]["model"],
        "case": {"down": [{"links": "bd"}]},
        "forwarding": [
            {
                "node": "A",
                "domain": "net",
                "destination": "D",
                "next_hops": [{"link": "ac"}],
            },
            {
                "node": "C",
                "domain": "net",
                "destination": "D",
                "next_hops": [{"link": "cd"}],
            },
            {"node": "D", "domain": "net", "destination": "D", "action": "receive"},
        ],
    }
    replay = replace(
        _row(tmp_path, "replay", workers=1), model=model, results=({"results": tables},)
    )
    records = run_jobs((*sampled, replay), processes=3)
    # With the compact JSON seed/draw keys, both seeds cut wan2 once, but
    # on different draws. The case counts alone cannot recover the trace.
    for seed, first in ((3, 5), (18, 4)):
        (study,) = answer_of(records[str(seed)], "fit")["result"]["studies"]
        assert (study["seed"], study["iterations"]) == (seed, 6)
        cases = _cases(records[str(seed)], "fit")
        assert [x["occurrences"] for x in cases] == [0, 5, 1]
        # The healthy reference was never drawn: it has no trace.
        assert "trace" not in cases[0]
        assert [x["trace"] for x in cases[1:]] == [
            {
                "draw": draw,
                "mode": 0,
                "causes": [
                    {"failure": "one-wan", "effect": "down", "element": {"link": link}}
                ],
            }
            for draw, link in ((0, "wan1"), (first, "wan2"))
        ]
        assert [units(x) for x in cases] == [[10], [10], [10]]
    # Each table uses a different live path, each can carry all ten.
    cases = _cases(records["replay"], "capture")
    assert [x["table"] for x in cases] == ["table-clear", "table-cut"]
    assert [units(x) for x in cases] == [[10], [10]]


def test_failure_case_keeps_the_disabled_wire_not_just_the_cause(tmp_path):
    job = _row(tmp_path, "physical", names=("stale",), workers=1)
    base, cut = _cases(run_jobs((job,))[job.row], "stale")
    # Cutting B–D leaves only the 5 units on A–C–D under the installed split.
    assert base["down"]["links"] == []
    assert cut["causes"] == [
        {"failure": "cut-bd", "effect": "down", "element": {"link": "bd"}}
    ]
    assert cut["down"]["links"] == [{"link": "bd"}]
    assert units(cut) == [5]


def _check_engine_budget(job):
    actual = jobs._run_questions
    expected = 3 if job.row == "explicit" else 2

    def observe(*args, **kwargs):
        assert kwargs["workers"] == expected
        return actual(*args, **kwargs)

    with patch.object(jobs, "_run_questions", observe):
        return _run_job(job)


def test_cpu_budget_is_divided_over_the_pool_and_passed_to_the_engine(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(jobs, "_available_cpus", lambda: 10, raising=False)
    monkeypatch.setattr(jobs, "_run_job", _check_engine_budget)
    rows = [_row(tmp_path, row) for row in ("a", "b", "c")] + [
        _row(tmp_path, "explicit", workers=3)
    ]
    result = run_jobs(rows, processes=4)
    for job in rows:
        rec = result[job.row]
        assert _deliveries(rec, "healthy") == [10]
        assert rec["settings"]["workers"] == (3 if job.row == "explicit" else 2)


def _identity(model):
    return model


def _broken(model, *, model_file):
    nm.read_model(Path(os.fsdecode(model_file)))


def test_build_diagnostic_carries_step_and_preserves_known_authored_places(tmp_path):
    source = tmp_path / "source.yaml"
    source.write_text(DIAMOND.read_text() + "  bad: {type: placement}\n")
    invalid = tmp_path / "invalid.yaml"
    invalid.write_text(DIAMOND.read_text().replace("capacity: 11", "capacity: -1", 1))
    steps = {"first": Step(_identity), "second": Step(_broken, files=("model_file",))}
    # Trigger an authored model refusal from the second step, not from step one.
    failed = replace(_row(tmp_path, "failed", workers=1), model=source)
    diagnosed = replace(
        _row(tmp_path, "diagnosed", names=("bad", "healthy"), workers=1), model=source
    )
    params = tmp_path / "model-path.txt"
    params.write_bytes(os.fsencode(invalid))
    records = run_pipeline(
        (
            (failed, ({"first": {}}, {"second": {"model_file": str(params)}})),
            (diagnosed, ({"first": {}},)),
        ),
        steps=steps,
        processes=2,
    )
    error = records["failed"]
    assert error["status"] == "refused" and error["build"]["step"] == "second"
    assert error["issues"][0]["places"][0] == {
        "source": str(invalid),
        "line": 5,
        "column": 34,
        "key_path": ["network", "links", "ab", "capacity"],
    }
    completed = records["diagnosed"]
    assert _deliveries(completed, "healthy") == [10]
    assert completed["build"]["source"] == str(source)
    (issue,) = completed["questions"][0]["issues"]
    assert issue["places"] == [
        {
            "source": str(source),
            "line": 21,
            "column": 8,
            "key_path": ["questions", "bad"],
        }
    ]


def test_interrupt_cleans_up_during_allocation_and_writing(tmp_path, monkeypatch):
    job = _row(tmp_path, "atomic", names=("healthy",), workers=1)
    prior = run_jobs((job,))[job.row]
    original = job.output.read_bytes()
    target = atomic_path.__wrapped__.__code__

    def at_creation(frame, event, arg):
        if (
            event == "line"
            and frame.f_code is target
            and len(list(tmp_path.iterdir())) == 2
        ):
            sys.settrace(None)
            signal.raise_signal(signal.SIGINT)
        return at_creation

    previous_trace = sys.gettrace()
    sys.settrace(at_creation)
    try:
        with pytest.raises(KeyboardInterrupt):
            run_jobs((job,))
    finally:
        sys.settrace(previous_trace)
    assert list(tmp_path.iterdir()) == [job.output]
    assert job.output.read_bytes() == original

    real_open = Path.open

    @contextmanager
    def interrupting_stream(path, *args, **kwargs):
        with real_open(path, *args, **kwargs) as output:

            class Writer:
                def write(self, text):
                    output.write(text[:7])
                    output.flush()
                    signal.raise_signal(signal.SIGINT)

            yield Writer()

    def open_path(path, *args, **kwargs):
        if (
            path.parent == tmp_path
            and path.name.startswith(".netlab-")
            and args == ("w",)
        ):
            return interrupting_stream(path, *args, **kwargs)
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_path)
    with pytest.raises(KeyboardInterrupt):
        run_jobs((job,))
    assert list(tmp_path.iterdir()) == [job.output]
    assert job.output.read_bytes() == original
    assert _deliveries(prior, "healthy") == [10]
