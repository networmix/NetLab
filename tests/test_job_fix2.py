"""Model job inputs, deadlines and publication."""

from __future__ import annotations

import os
import time
from concurrent.futures import Future
from dataclasses import replace
from enum import StrEnum
from pathlib import Path
from threading import Thread

import pytest
import yaml
from netlab_model import build_model, model_document
from netlab_topogen import Step

import netlab.jobs as jobs
from netlab import ModelJob, read_run, run_jobs
from tests.test_jobs import DIAMOND, _amounts


def _job(root, name, **settings):
    return ModelJob(name, DIAMOND, root / name, workers=1, **settings)


def test_file_and_required_output_directory_conflict_before_either_publication(
    tmp_path,
):
    for index, existing in enumerate((False, True)):
        folder = tmp_path / str(index)
        folder.mkdir()
        parent = _job(folder, "rows", names="healthy")
        child = replace(
            _job(folder, "child", names="healthy"),
            output=parent.output / "variant.json",
        )
        if existing:
            parent.output.write_bytes(b"prior contents")
        for plan in ((parent, child), (child, parent)):
            with pytest.raises(ValueError) as error:
                run_jobs(plan, overwrite=True)
            assert all(str(job.output) in str(error.value) for job in plan)
            assert list(folder.iterdir()) == ([parent.output] if existing else [])
            if existing:
                assert parent.output.read_bytes() == b"prior contents"
    # With non-overlapping destinations the live diamond still fits 10.
    ready = _job(tmp_path, "ready", names="healthy")
    assert _amounts(run_jobs((ready,))[ready.row], "healthy") == [10]


def _identity(model):
    return model


def test_killed_build_duration_excludes_time_waiting_for_a_slot(tmp_path, monkeypatch):
    # The queue accepts the build at 10, dispatches it at 17 and reports a
    # timeout at 20. Run the real worker entry point so it writes its start
    # time, but deliver only the timeout, as for a killed worker.
    now = 10.0

    def submit(self, worker, *args, timeout):
        nonlocal now
        assert timeout == 2
        now = 17.0
        worker(*args)
        now = 20.0
        future = Future()
        future.set_exception(TimeoutError())
        return future

    monkeypatch.setattr(jobs, "perf_counter", lambda: now)
    monkeypatch.setattr(jobs.TaskQueue, "submit", submit)
    slow = _job(tmp_path, "slow", names="healthy")
    records = run_jobs(
        (replace(slow, recipe=({"identity": {}},)),),
        steps={"identity": Step(_identity)},
        build_timeout=2,
    )
    record = records["slow"]
    assert record.status == "timeout" and not tuple(record)
    assert record.build["timeout"] == 2
    assert record.build["duration"] == 3


def test_invalid_model_and_unconvertible_inputs_refuse_only_their_rows(tmp_path):
    class LocalName(StrEnum):
        GOOD = "good"

    source = yaml.safe_load(DIAMOND.read_text())
    bad_model = replace(_job(tmp_path, "bad-model"), model={**source, True: {}})
    bad_libraries = replace(_job(tmp_path, "bad-library"), libraries=9)
    bad_results = replace(_job(tmp_path, "bad-results"), results=(object(),))
    good = replace(_job(tmp_path, "good", names="healthy"), row=LocalName.GOOD)
    records = run_jobs((bad_model, bad_libraries, bad_results, good), processes=2)
    assert _amounts(records["good"], "healthy") == [10]
    assert all(type(name) is str for name in records)
    for job, rule, place in (
        (bad_model, "invalid-name", [True]),
        (bad_libraries, "process-input", ["libraries"]),
        (bad_results, "process-input", ["results", "0"]),
    ):
        result = records[job.row]
        assert result.status == "refused" and not tuple(result)
        (issue,) = result.issues
        assert issue["rule"] == rule
        assert issue["places"][0]["key_path"] == place
        assert read_run(job.output).issues == result.issues


def _add_bad_sibling(model):
    document = model_document(model)
    document["questions"]["generated"] = {"type": "placement"}
    return build_model(document)


def _wait_for_edit(model, *, opened, edited):
    Path(opened).touch()
    deadline = time.monotonic() + 20
    while not Path(edited).exists():
        assert time.monotonic() < deadline
        time.sleep(0.01)
    return model


def test_build_rejects_an_edited_source_and_maps_refusals_from_each_revision(tmp_path):
    source = tmp_path / "study.yaml"
    contents = DIAMOND.read_text() + "  bad: {type: placement}\n"
    source.write_text(contents)
    opened, edited = tmp_path / "opened", tmp_path / "edited"
    job = replace(
        _job(tmp_path, "during-edit", names=("bad", "generated", "healthy")),
        model=source,
    )
    steps = {
        "wait": Step(_wait_for_edit),
        "append": Step(_add_bad_sibling, writes=("questions",)),
    }
    initial = replace(job, recipe=({"append": {}},))
    record = run_jobs((initial,), steps=steps)[job.row]
    previous = job.output.read_bytes()

    def editor():
        deadline = time.monotonic() + 20
        while not opened.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        if opened.exists():
            source.write_text("# next revision\n" * 5 + contents)
            edited.touch()

    edit = Thread(target=editor)
    edit.start()
    try:
        recipe = (
            {"wait": {"opened": str(opened), "edited": str(edited)}},
            {"append": {}},
        )
        with pytest.raises(ValueError, match="changed since preparation"):
            run_jobs((replace(job, recipe=recipe),), steps=steps, overwrite=True)
    finally:
        edit.join(25)
    assert edited.exists()
    assert job.output.read_bytes() == previous
    authored, generated = record["bad"], record["generated"]
    assert authored.status == generated.status == "refused"
    assert authored.issues[0]["places"] == [
        {
            "source": str(source),
            "line": 21,
            "column": 8,
            "key_path": ["questions", "bad"],
        }
    ]
    assert generated.issues[0]["places"] == [
        {
            "source": "<records#1>",
            "line": 0,
            "column": 0,
            "key_path": ["questions", "generated"],
        }
    ]
    assert _amounts(record, "healthy") == [10]

    # A later build using the new revision maps the same refusal to its new line.
    second = replace(job, row="validate", output=tmp_path / "validation")
    rec = run_jobs(
        (replace(second, recipe=({"append": {}},)),),
        steps=steps,
    )[second.row]
    assert rec.status == "completed" and rec["bad"].status == "refused"
    assert rec["bad"].issues[0]["places"] == [
        {
            "source": str(source),
            "line": 26,
            "column": 8,
            "key_path": ["questions", "bad"],
        }
    ]


def test_atomic_publication_accepts_a_long_final_name(tmp_path):
    allowed = os.pathconf(tmp_path, "PC_NAME_MAX")
    name = "r" * (allowed - 5)
    job = replace(_job(tmp_path, "long-name", names="stale"), output=tmp_path / name)
    job.output.write_bytes(b"previous contents")
    result = run_jobs((job,), overwrite=True)[job.row]
    assert _amounts(result, "stale") == [10, 5]
    assert _amounts(read_run(job.output), "stale") == [10, 5]
    assert list(tmp_path.iterdir()) == [job.output]
