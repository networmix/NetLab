"""Model job boundary regressions, with independent checks of the data at risk."""

import json
import os
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from unittest.mock import patch

import netlab_model as nm
import numpy as np
import pytest
import yaml
from netlab_topogen import Step

import netlab.jobs as jobs
import netlab.pipeline as pipeline
from netlab import (
    ModelJob,
    StaticSelection,
    check_row,
    machine,
    read_run,
    run_jobs,
)
from netlab.artifacts import atomic_path
from netlab.jobs import _run_job
from tests.record_samples import answer_of, units
from tests.test_jobs import DIAMOND, _amounts, _cases, _read, _snap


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
                run_jobs(rows, processes=2, overwrite=True)
            assert all(str(path) in str(error.value) for path in names)
            assert authored.read_bytes() == DIAMOND.read_bytes()
            assert not output.exists()
    else:
        # Distinct spellings may legally publish distinct files on this volume.
        records = run_jobs((a, b), processes=2)
        assert _amounts(records["one"], "healthy") == [10]
        assert _amounts(records["two"], "healthy") == [10]
        assert not output.samefile(alias)


def _read_rate(model, *, data):
    document = nm.model_document(model)
    document["demands"]["d"]["rate"] = int(data)
    return nm.build_model(document)


def _counted_rate(model, *, data, calls):
    with Path(calls).open("ab") as output:
        output.write(data)
    return _read_rate(model, data=data)


def test_a_recipe_file_is_an_input_of_the_entire_plan(tmp_path):
    data = tmp_path / "rate.txt"
    data.write_bytes(b"7\n")
    ready = _row(tmp_path, "ready", workers=1)
    recipe = ({"rate": {"data": str(data)}},)
    build = _row(tmp_path, "build", workers=1, recipe=recipe)
    steps = {"rate": Step(_read_rate, writes=("demands",), files=("data",))}
    for output, other in ((ready, build), (build, ready)):
        rows = (replace(output, output=data), other)
        with pytest.raises(ValueError) as error:
            run_jobs(rows, steps=steps, processes=2, overwrite=True)
        assert str(error.value).count(str(data)) == 2
        assert data.read_bytes() == b"7\n"
        assert not output.output.exists() and not other.output.exists()
    records = run_jobs((ready, build), steps=steps, processes=2)
    assert _amounts(records["build"], "healthy") == [7]
    assert data.read_bytes() == b"7\n"


def test_effective_plan_keeps_ordered_builder_inputs_and_detaches_them(tmp_path):
    source = tmp_path / "source.yaml"
    source.write_bytes(DIAMOND.read_bytes())
    data = tmp_path / "rate.txt"
    data.write_bytes(b"7\n")
    calls = tmp_path / "calls.txt"
    recipe = tmp_path / "variant.recipe.yaml"
    recipe.write_text(
        source.read_text()
        + "recipe:\n"
        + (f"  - rate: {{data: rate.txt, calls: {calls}}}\n" * 2)
    )
    job = replace(_row(tmp_path, "recipe", workers=1, recipe=recipe), model={})
    steps = {"rate": Step(_counted_rate, writes=("demands",), files=("data",))}
    for protected in (recipe, data):
        prior = protected.read_bytes()
        neighbor = _row(tmp_path, "plain", workers=1)
        with pytest.raises(ValueError, match="Output overlaps"):
            run_jobs(
                [job, replace(neighbor, output=protected)], steps=steps, overwrite=True
            )
        assert protected.read_bytes() == prior
        assert not job.output.exists() and not calls.exists()

    batch = run_jobs([job], steps=steps)
    result = batch[job.row]
    assert _amounts(result, "healthy") == [7]
    assert calls.read_bytes() == b"7\n7\n"
    (effective,) = batch.plan
    assert _read(job.output)["provenance"]["input_files"] == [
        {
            "kind": "study",
            "path": str(recipe),
            "sha256": "sha256:" + sha256(recipe.read_bytes()).hexdigest(),
        }
    ]
    expected = [
        *(
            {
                "kind": "step",
                "step": step,
                "parameter": "data",
                "path": str(data),
                "written_path": "rate.txt",
                "sha256": "sha256:" + sha256(b"7\n").hexdigest(),
            }
            for step in (0, 1)
        ),
    ]
    assert result.build["input_files"] == expected
    assert _read(job.output)["build"]["input_files"] == expected
    assert effective.build_input_files == tuple(expected)
    assert effective.recipe == ()
    assert nm.build_model(effective.model).demands.column("rate").value_at(0) == 7
    assert [step["name"] for step in effective.build_steps] == ["rate", "rate"]
    assert all("duration" not in step for step in effective.build_steps)
    result.build["input_files"][0]["path"] = "altered"
    effective.build_input_files[0]["path"] = "changed"
    assert batch.plan[0].build_input_files == tuple(expected)
    assert read_run(job.output).build["input_files"] == expected


@pytest.mark.parametrize("with_files", [False, True], ids=["trace", "trace-and-files"])
def test_invalid_prebuilt_evidence_refuses_only_its_row(tmp_path, with_files):
    source = _row(tmp_path, "built", workers=1, recipe=({"same": {}},))
    batch = run_jobs([source], steps={"same": Step(_identity)})
    (effective,) = batch.plan
    (step,) = effective.build_steps
    assert effective.build_input_files
    good = replace(
        effective,
        row="prebuilt",
        output=tmp_path / "prebuilt.json",
        build_input_files=effective.build_input_files if with_files else (),
        build_steps=({**step, "failure_pools": {"outer": {"inner": [1, -0.0]}}},),
    )
    invalid_steps = [
        replace(
            good,
            row=name,
            output=tmp_path / f"{name}.json",
            build_steps=({**step, "failure_pools": pools},),
        )
        for name, pools in (
            ("null-pools", None),
            ("mixed-keys", {"segment": 0, 1: 3}),
            ("numeric-keys", {1: 3}),
            ("nested-key", {"outer": [{1: 3}]}),
        )
    ]
    half_told = replace(
        good,
        row="half-told",
        output=tmp_path / "half-told.json",
        build_steps=({**step, "augmented_links": {"a-b": {"before": 1}}},),
    )
    not_a_list = replace(
        good,
        row="not-a-list",
        output=tmp_path / "not-a-list.json",
        build_steps=({**step, "unused_names": {"platforms": "cor"}},),
    )
    invalid_files = []
    if with_files:
        (file,) = good.build_input_files
        invalid_files = [
            replace(
                good,
                row=name,
                output=tmp_path / f"{name}.json",
                build_input_files=({**file, **change},),
            )
            for name, change in (
                ("bad-file-digest", {"sha256": "invalid"}),
                ("nonfinite-file", {"extra": [float("inf")]}),
                ("numeric-file-key", {"extra": {1: 3}}),
            )
        ]
    wrong_digest = replace(
        good,
        row="wrong-digest",
        output=tmp_path / "wrong-digest.json",
        build_steps=({**step, "output_digest": "sha256:" + "0" * 64},),
    )
    sibling = _row(tmp_path, "sibling", workers=1)

    runs = run_jobs(
        [
            *invalid_steps,
            *invalid_files,
            half_told,
            not_a_list,
            wrong_digest,
            good,
            sibling,
        ]
    )
    (issue,) = read_run(not_a_list.output).issues
    assert "unused_names must give a list of names" in issue["message"]
    (issue,) = read_run(half_told.output).issues
    assert issue["places"][0]["key_path"] == ["build_steps"]
    assert "capacity before and after" in issue["message"]
    for rows, field in (
        (invalid_steps, "build_steps"),
        (invalid_files, "build_input_files"),
    ):
        for bad in rows:
            refused = read_run(bad.output)
            assert runs[bad.row].status == refused.status == "refused", bad.row
            assert refused.duration is None and not tuple(refused)
            (issue,) = refused.issues
            assert issue["rule"] == "process-input"
            assert issue["places"][0]["key_path"] == [field]
            if field == "build_steps":
                assert "failure_pools" in issue["message"]
    mismatched = read_run(wrong_digest.output)
    assert mismatched.status == "refused" and not tuple(mismatched)
    (issue,) = mismatched.issues
    assert issue["rule"] == "process-input"
    assert issue["places"][0]["key_path"] == ["build_steps"]
    assert (
        issue["message"] == "record[0]['same']: output_digest does not match the model"
    )
    for row in (good, sibling):
        assert _amounts(runs[row.row], "healthy") == [10]
        reopened = read_run(row.output)
        assert _amounts(reopened, "healthy") == [10]
        check_row(row, reopened)
    assert _read(good.output)["build"]["input_files"] == list(good.build_input_files)


def _corrupt_build(*args, part):
    document, reason, step, places, evidence = pipeline._build_document(*args)
    trace = evidence["steps"]
    digest = "sha256:" + "0" * 64
    if part == "first":
        trace[0]["input_digest"] = digest
    elif part == "middle":
        trace[1]["input_digest"] = digest
    else:
        trace[-1]["output_digest"] = digest
    return document, reason, step, places, evidence


@pytest.mark.parametrize(
    ("part", "message"),
    [
        ("first", "First build step input digest"),
        ("middle", "does not continue the digest of the step before"),
        ("last", "output_digest does not match the model"),
    ],
)
def test_inconsistent_build_trace_cannot_publish(tmp_path, monkeypatch, part, message):
    job = _row(
        tmp_path, "recipe", names="healthy", workers=1, recipe=({"same": {}},) * 2
    )
    steps = {"same": Step(_identity)}
    assert _amounts(run_jobs([job], steps=steps)[job.row], "healthy") == [10]
    original = job.output.read_bytes()
    monkeypatch.setattr(pipeline, "_build_document", partial(_corrupt_build, part=part))
    with pytest.raises(ValueError, match=message):
        run_jobs([job], steps=steps, overwrite=True)
    assert job.output.read_bytes() == original
    assert list(tmp_path.iterdir()) == [job.output]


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
        return original(self, function, *args, timeout=25, **kwargs)

    monkeypatch.setattr(jobs.TaskQueue, "submit", slow_sweep)
    monkeypatch.setattr(jobs, "_run_job", _near_deadline_worker)
    job = _row(tmp_path, "late", names="healthy", workers=1, timeout=0.25)
    record = run_jobs((job,))["late"]
    # All ten could fit, but even a numerically right late answer must not publish.
    assert record.status == "timeout", record
    assert record.duration >= 0.26 and not tuple(record)
    assert read_run(job.output).duration == record.duration


def _damaged_solve(job, **kwargs):
    record = _run_job(job, **kwargs)
    record["questions"][0]["duration"] = float("inf")
    return record


@pytest.mark.parametrize("recipe", [(), ({"same": {}},)], ids=["plain", "recipe"])
def test_malformed_worker_result_preserves_previous_row(tmp_path, monkeypatch, recipe):
    job = _row(tmp_path, "same", names="healthy", workers=1, recipe=recipe)
    steps = {"same": Step(_identity)}
    assert _amounts(run_jobs([job], steps=steps)[job.row], "healthy") == [10]
    previous = job.output.read_bytes()
    monkeypatch.setattr(jobs, "_run_job", _damaged_solve)
    with pytest.raises(ValueError, match="duration"):
        run_jobs([job], steps=steps, overwrite=True)
    assert job.output.read_bytes() == previous
    assert _amounts(read_run(job.output), "healthy") == [10]
    assert list(tmp_path.iterdir()) == [job.output]


def _slow_builder(model, *, marker, sibling):
    marker = Path(marker)
    marker.write_text(str(os.getpid()))
    while not Path(sibling).exists():
        time.sleep(0.01)
    marker.with_suffix(".sibling").touch()
    time.sleep(60)
    marker.with_suffix(".finished").touch()
    return model


@pytest.mark.timeout(120)
def test_build_limit_runs_in_its_own_process_without_holding_ready_rows(tmp_path):
    ready = _row(tmp_path, "ready", workers=1)
    slow = _row(tmp_path, "slow", workers=1, timeout=5)
    marker = tmp_path / "build.pid"
    recipe = ({"slow": {"marker": str(marker), "sibling": str(ready.output)}},)
    records = run_jobs(
        (ready, replace(slow, recipe=recipe)),
        steps={"slow": Step(_slow_builder)},
        processes=2,
        build_timeout=10,
    )
    assert _amounts(records["ready"], "healthy") == [10]
    assert int(marker.read_text()) != os.getpid()
    assert marker.with_suffix(".sibling").exists()
    assert not marker.with_suffix(".finished").exists()
    assert records["slow"].status == "timeout"
    assert records["slow"].timeout == 5
    assert records["slow"].build["timeout"] == 10
    # Successful builds separately record an actual build duration and solve time.
    okay = run_jobs(
        (replace(slow, recipe=({"identity": {}},)),),
        steps={"identity": Step(_identity)},
        build_timeout=5,
        overwrite=True,
    )["slow"]
    assert _amounts(okay, "healthy") == [10]
    assert 0 <= okay.build["duration"] <= 5 and 0 <= okay.duration <= 5


def test_process_inputs_are_materialized_once_before_any_submission(tmp_path):
    document = MappingProxyType(yaml.safe_load(DIAMOND.read_text()))
    job = replace(
        _row(
            tmp_path,
            "normalized",
            names="healthy",
            workers=np.int64(1),
            timeout=np.int64(30),
            outputs=StaticSelection(loads=True),
        ),
        model=document,
    )
    result = run_jobs((job,))[job.row]
    assert _amounts(result, "healthy") == [10]
    assert json.loads(job.output.read_text())["settings"] == {
        "names": ["healthy"],
        "workers": 1,
        "timeout": 30.0,
        "outputs": {"loads": True},
    }
    untouched = _row(tmp_path, "untouched", workers=1)
    unknown = replace(
        job, model={"network": object()}, output=tmp_path / "unknown.json"
    )
    adjacent = run_jobs((untouched, unknown))
    assert _amounts(adjacent["untouched"], "healthy") == [10]
    assert adjacent[unknown.row].status == "refused"
    assert "model['network']" in adjacent[unknown.row].issues[0]["message"]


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
    accounting = answer_of(_read(job.output), "selected")["result"]["accounting"]
    assert [(entry["demand"], entry["discarded"]) for entry in accounting] == [
        ("a", 0),
        ("to-self", 7),
        ("z-self", 3),
    ]
    assert _amounts(result, "selected", "a") == [8]
    # The only selected demand is named by its address and fits one unit.
    (case,) = result["sparse"].cases
    (row,) = case.leaves
    assert (row.demand, row.expansion, row.delivered.amount) == ("skip", 0, 1)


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
    for job, (seed, first) in zip(sampled, ((3, 5), (18, 4)), strict=True):
        record = _read(job.output)
        (study,) = answer_of(record, "fit")["result"]["studies"]
        assert (study["seed"], study["iterations"]) == (seed, 6)
        cases = _cases(record, "fit")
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
    cases = records["replay"]["capture"].cases
    assert [case.table for case in cases] == ["table-clear", "table-cut"]
    assert _amounts(records["replay"], "capture") == [10, 10]


def test_failure_case_keeps_the_disabled_wire_not_just_the_cause(tmp_path):
    job = _row(tmp_path, "physical", names=("stale",), workers=1)
    base, cut = run_jobs((job,))[job.row]["stale"].cases
    # Cutting B–D leaves only the 5 units on A–C–D under the installed split.
    assert not base.down["links"]
    assert list(cut.causes) == [
        {"failure": "cut-bd", "effect": "down", "element": {"link": "bd"}}
    ]
    assert list(cut.down["links"]) == [{"link": "bd"}]
    assert cut.delivered["d"].amount == 5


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
    monkeypatch.setattr(machine, "available_processors", lambda: 10)
    monkeypatch.setattr(jobs, "_run_job", _check_engine_budget)
    rows = [_row(tmp_path, row) for row in ("a", "b", "c")] + [
        _row(tmp_path, "explicit", workers=3)
    ]
    result = run_jobs(rows, processes=4)
    for job in rows:
        rec = result[job.row]
        assert _amounts(rec, "healthy") == [10]
        assert rec.workers == (3 if job.row == "explicit" else 2)


@pytest.mark.parametrize(
    ("memory", "processors", "most"), [(2**40, 4, 3), (1, 4, 1), (2**40, 1, 1)]
)
def test_rows_and_their_threads_stay_within_the_limits(
    tmp_path, memory, processors, most
):
    rows = [_row(tmp_path, str(number)) for number in range(6)]
    limits = machine.Limits(1, 3, processors, memory)
    running, seen = set(), []

    def observe(event):
        if event.kind == "started":
            running.add(event.row)
            seen.append(len(running))
        elif event.kind == "finished":
            running.discard(event.row)

    batch = run_jobs(rows, processes=limits, on_event=observe)
    assert list(batch) == [job.row for job in rows]
    assert max(seen) <= most
    for run in batch.values():
        assert _amounts(run, "healthy") == [10]
        assert 1 <= run.workers <= processors
    # The number depends on the machine, so the plan does not have it.
    assert {job.workers for job in batch.plan} == {None}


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
    records = run_jobs(
        (
            replace(
                failed, recipe=({"first": {}}, {"second": {"model_file": str(params)}})
            ),
            replace(diagnosed, recipe=({"first": {}},)),
        ),
        steps=steps,
        processes=2,
    )
    error = records["failed"]
    assert error.status == "refused" and error.build["step"] == "second"
    assert error.issues[0]["places"][0] == {
        "source": str(invalid),
        "line": 5,
        "column": 34,
        "key_path": ["network", "links", "ab", "capacity"],
    }
    completed = records["diagnosed"]
    assert _amounts(completed, "healthy") == [10]
    assert completed.build["source"] == str(source)
    (issue,) = completed["bad"].issues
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
            and len([path for path in tmp_path.iterdir() if path.is_file()]) == 2
        ):
            sys.settrace(None)
            signal.raise_signal(signal.SIGINT)
        return at_creation

    previous_trace = sys.gettrace()
    sys.settrace(at_creation)
    try:
        with pytest.raises(KeyboardInterrupt):
            run_jobs((job,), overwrite=True)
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
            and args == ("wb",)
        ):
            return interrupting_stream(path, *args, **kwargs)
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_path)
    with pytest.raises(KeyboardInterrupt):
        run_jobs((job,), overwrite=True)
    assert list(tmp_path.iterdir()) == [job.output]
    assert job.output.read_bytes() == original
    assert _amounts(prior, "healthy") == [10]


def _wrong_coordinates(job):
    return _run_job(replace(job, coordinates={"cap": 20}))


def _wrong_model_bytes(job):
    record = _run_job(job)
    model = record["provenance"]["model"]
    document = json.loads(model["document"])
    document["network"]["links"]["ab"]["capacity"] = 20
    text = nm.write_model(nm.build_model(document), compact=True)
    model.update(document=text, sha256=jobs._digest(text.encode()))
    return record


def _wrong_package_version(job):
    record = _run_job(job)
    record["provenance"]["packages"]["netlab"]["version"] = "1900.1"
    return record


@pytest.mark.parametrize(
    ("solve", "message"),
    [
        (_wrong_coordinates, "row and coordinates"),
        (_wrong_model_bytes, "view_digest"),
        (_wrong_package_version, "package identity changed"),
    ],
)
def test_worker_evidence_cannot_replace_the_previous_record(
    tmp_path, monkeypatch, solve, message
):
    job = _row(tmp_path, "same", names="healthy", workers=1, coordinates={"cap": 10})
    run_jobs([job])
    previous = job.output.read_bytes()

    monkeypatch.setattr(jobs, "_run_job", solve)
    with pytest.raises(ValueError, match=message):
        run_jobs([job], overwrite=True)
    assert job.output.read_bytes() == previous


def _memory_limited_row(job, **kwargs):
    if job.row == "limited":
        raise MemoryError("allocation refused")
    return _run_job(job, **kwargs)


def test_memory_refuses_one_row_and_spools_beside_each_output(tmp_path, monkeypatch):
    outputs = [tmp_path / path for path in ("small", "large")]
    temporary = tmp_path / "system-tmp"
    temporary.mkdir()
    monkeypatch.setattr("tempfile.tempdir", str(temporary))
    monkeypatch.setattr(jobs, "_run_job", _memory_limited_row)
    publish = jobs._publish
    spooled = []

    def check_spool(job, result, **kwargs):
        if isinstance(result, jobs._SealedJob):
            assert result.file is not None
            assert result.file.path.parent.parent == job.output.parent
            spooled.append(job.row)
        return publish(job, result, **kwargs)

    monkeypatch.setattr(jobs, "_publish", check_spool)
    limited, next_row, last = (
        _row(root, name, names="healthy", workers=1)
        for root, name in zip(
            [*outputs, outputs[0]], ["limited", "next", "last"], strict=True
        )
    )
    records = run_jobs([limited, next_row, last])
    assert records["limited"].status == "refused"
    assert records["limited"].issues == (
        {"rule": "MemoryError", "message": "allocation refused"},
    )
    assert records["next"].status == records["last"].status == "completed"
    assert spooled == ["next", "last"]
    assert set(outputs[0].iterdir()) == {limited.output, last.output}
    assert set(outputs[1].iterdir()) == {next_row.output}
    assert not list(temporary.iterdir())


def _publish_in_many_output_folders(root):
    import resource

    limit = 64
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft != resource.RLIM_INFINITY:
        limit = min(soft, limit)
    resource.setrlimit(resource.RLIMIT_NOFILE, (limit, hard))
    # Each output has its own spool. More folders than descriptors fit at once.
    rows = [
        _row(root / str(index), str(index), names="healthy", workers=1)
        for index in range(80)
    ]
    records = run_jobs(rows, processes=2)
    assert len(records) == len(rows)
    for job in rows:
        assert records[job.row].status == "completed", records[job.row].issues
        assert set(job.output.parent.iterdir()) == {job.output}


def test_many_output_folders_release_spools_after_publication(tmp_path):
    child = (
        "import sys\n"
        "from pathlib import Path\n"
        "from tests.test_job_regressions import _publish_in_many_output_folders\n"
        "_publish_in_many_output_folders(Path(sys.argv[1]))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", child, str(tmp_path)],
        cwd=DIAMOND.parents[3],
        capture_output=True,
        text=True,
        timeout=25,
    )
    assert result.returncode == 0, result.stderr


def test_changed_worker_file_cannot_replace_the_previous_record(tmp_path, monkeypatch):
    job = _row(tmp_path, "same", names="healthy", workers=1)
    run_jobs([job])
    previous = job.output.read_bytes()
    publish = jobs._publish

    def change_file(job, result, **kwargs):
        assert result.file is not None
        assert "questions" not in result.record
        result.file.path.write_bytes(b"changed after the solver sealed the file")
        return publish(job, result, **kwargs)

    monkeypatch.setattr(jobs, "_publish", change_file)
    with pytest.raises(jobs.PublicationError, match="Temporary output changed"):
        run_jobs([job], overwrite=True)
    assert job.output.read_bytes() == previous


def test_temporary_run_changed_after_writing_cannot_replace_previous_bytes(
    tmp_path, monkeypatch
):
    from netlab.artifacts import _AtomicTarget

    job = _row(tmp_path, "sealed-file", names="healthy", workers=1)
    run_jobs([job])
    previous = job.output.read_bytes()
    open_target = _AtomicTarget.open

    def open_and_change(target, *, validate=None, **options):
        def change_temporary():
            assert validate is not None
            validate()
            (temporary,) = (
                path for path in tmp_path.glob(".netlab-*") if path.is_file()
            )
            temporary.write_bytes(b"changed after verification")

        return open_target(target, validate=change_temporary, **options)

    monkeypatch.setattr(_AtomicTarget, "open", open_and_change)
    directory = tmp_path.stat()
    with pytest.raises(OSError, match="Temporary output changed"):
        run_jobs(
            [job], output_parent=(directory.st_dev, directory.st_ino), overwrite=True
        )
    assert job.output.read_bytes() == previous
    assert set(tmp_path.iterdir()) == {job.output}


def _solve_other_model(job, **kwargs):
    document = yaml.safe_load(DIAMOND.read_bytes())
    document["network"]["links"]["ab"]["capacity"] = 20
    return _run_job(replace(job, model=document))


def _crash_after_preparation(job, **kwargs):
    raise RuntimeError("solve failed after build")


def test_solve_failure_keeps_the_prepared_model_and_build(tmp_path, monkeypatch):
    job = replace(
        _row(tmp_path, "prepared", names="healthy", workers=1),
        recipe=({"keep": {}},),
    )
    monkeypatch.setattr(jobs, "_run_job", _crash_after_preparation)
    record = run_jobs([job], steps={"keep": Step(_identity)})[job.row]
    assert record.status == "failed"
    assert record.build["status"] == "completed"
    assert record.model == nm.read_model(DIAMOND)
    assert read_run(job.output).model == record.model


def test_study_plan_does_not_take_model_from_solver_result(tmp_path, monkeypatch):
    from netlab import read_plan, readings, write_plan

    report = {
        "metrics": ["delivered"],
        "placement": "healthy",
        "axis": "cap",
        "baseline": 10,
    }
    job = _row(
        tmp_path,
        "same",
        names="healthy",
        workers=1,
        coordinates={"cap": 10},
        **readings(report),
    )
    sibling = replace(
        job, row="sibling", output=tmp_path / "sibling.json", coordinates={"cap": 20}
    )
    batch = run_jobs([job, sibling], report=report)
    original = job.output.read_bytes()
    path = tmp_path / "plan.json"
    digest = write_plan(path, batch.study)
    plan = json.loads(path.read_bytes())
    assert plan["schema"] == "netlab-plan/4"
    assert set(plan["rows"][0]["effective"]) == {"sha256", "view_digest"}
    assert (
        read_plan(path, inputs=[DIAMOND], expected_sha256=digest).receipts
        == batch.study.receipts
    )

    monkeypatch.setattr(jobs, "_run_job", _solve_other_model)
    with pytest.raises(ValueError, match="independently prepared model"):
        run_jobs([job, sibling], report=report, overwrite=True)
    assert job.output.read_bytes() == original


def test_recipe_runs_a_common_prefix_once_with_full_row_traces(tmp_path):
    source = tmp_path / "source.yaml"
    source.write_bytes(DIAMOND.read_bytes())
    data = tmp_path / "rate.txt"
    data.write_bytes(b"7\n")
    other = tmp_path / "other.txt"
    other.write_bytes(b"8\n")
    calls = tmp_path / "calls"
    steps = {
        "rate": Step(_counted_rate, files=("data",), writes=("demands",)),
        "final": Step(_identity),
    }
    rows = [
        replace(
            _row(tmp_path, row, names="healthy", workers=1),
            model=source,
            recipe=({"rate": {"data": str(path), "calls": str(calls)}}, *tail),
        )
        for row, path, tail in (
            ("a", data, ({"final": {}},)),
            ("b", data, ()),
            ("c", other, ({"final": {}},)),
        )
    ]
    outputs = run_jobs(rows, steps=steps, inputs=[source, data, other])
    assert sorted(calls.read_text().splitlines()) == ["7", "8"]
    assert [_amounts(outputs[name], "healthy") for name in outputs] == [[7], [7], [8]]
    a, b, c = (outputs[row.row].build["steps"] for row in rows)
    assert [step["name"] for step in a] == ["rate", "final"]
    assert [step["name"] for step in b] == ["rate"]
    assert [step["name"] for step in c] == ["rate", "final"]
    assert a[0]["output_digest"] == b[0]["output_digest"] == a[1]["input_digest"]
    assert a[0]["input_digests"] == b[0]["input_digests"] != c[0]["input_digests"]
    assert b[0]["duration"] == 0
    assert "failure_pools" in b[0] and "failure_pools" not in a[0]


def _record_branch(model, *, path, row, fail):
    with (Path(path) / "built").open("a") as log:
        print(row, os.getpid(), file=log)
    if row == "a1":
        # Another process takes the second group before it repeats the first.
        deadline = time.monotonic() + 20
        while "b1 " not in (Path(path) / "built").read_text():
            if time.monotonic() >= deadline:
                raise RuntimeError("the second group could not start")
            time.sleep(0.01)
    if row == fail:
        os._exit(17)
    return model


def _note_start(model, *, path):
    with Path(path).open("a") as log:
        print(os.getpid(), file=log)
    return model


@pytest.mark.parametrize("fail", [None, "a1"])
def test_each_process_keeps_the_shared_steps_that_it_has_done(tmp_path, fail):
    from netlab_topogen import add

    rows = [
        _row(
            tmp_path,
            row,
            names="healthy",
            workers=1,
            recipe=(
                {"add": {"physical": {"common": {}}}},
                {"add": {"physical": {row[0]: {}}}},
                {"record": {"path": str(tmp_path), "row": row, "fail": fail}},
            ),
        )
        for row in ("a1", "a2", "a3", "b1", "b2")
    ]
    batch = run_jobs(
        rows, processes=2, steps={"add": add, "record": Step(_record_branch)}
    )
    assert list(batch) == [row.row for row in rows]
    built = [line.split() for line in (tmp_path / "built").read_text().splitlines()]
    assert sorted(row for row, _ in built) == [row.row for row in rows]
    done = set()
    reused = {}
    for row, pid in built:
        reused[row] = pid in done, (pid, row[0]) in done
        done |= {pid, (pid, row[0])}
    assert reused["a1"] == reused["b1"] == (False, False)
    for job in rows:
        record = read_run(job.output)
        if job.row == fail:
            assert record.status == "failed" and "ProcessExpired" in str(record.issues)
            continue
        assert _amounts(record, "healthy") == [10]
        steps = record.build["steps"]
        assert [step["duration"] == 0 for step in steps] == [*reused[job.row], False]
        assert steps[0]["output_digest"] == steps[1]["input_digest"]


@pytest.mark.parametrize("processes", [1, 4])
def test_each_process_does_a_shared_step_of_your_own_once(tmp_path, processes):
    from netlab_topogen import add

    calls = tmp_path / "calls"
    rows = [
        _row(
            tmp_path,
            row,
            names="healthy",
            workers=1,
            recipe=(
                {"traffic": {"path": str(calls)}},
                {"add": {"physical": {row[0]: {}}}},
            ),
        )
        for row in ("a1", "a2", "b1", "b2")
    ]
    batch = run_jobs(
        rows, processes=processes, steps={"traffic": Step(_note_start), "add": add}
    )
    assert all(batch[row.row].status == "completed" for row in rows)
    pids = calls.read_text().splitlines()
    assert len(pids) == len(set(pids)) == processes
