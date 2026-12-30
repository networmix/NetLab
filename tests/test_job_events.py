"""Public lifecycle, cancellation, and seeded source preservation."""

import errno
import json
import multiprocessing
import os
import signal
import time
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import FrozenInstanceError, replace
from hashlib import sha256
from pathlib import Path
from threading import Event, get_ident

import pytest
from netlab_topogen import Step

import netlab.jobs as jobs
from netlab import (
    JobEvent,
    ModelJob,
    PublicationError,
    compare,
    machine,
    read_plan,
    read_run,
    readings,
    run_jobs,
    write_plan,
)

MODELS = Path(__file__).parent / "data" / "models"
_SOLVE = jobs._run_job
_SOLVE_AND_SEAL = jobs._solve_and_seal
_SEAL = jobs._finish_worker_record


def _job(root, row="a", **kwargs):
    return ModelJob(
        row,
        MODELS / "placement_diamond.yaml",
        root / f"{row}.run.json",
        names="healthy",
        workers=1,
        **kwargs,
    )


def _identity(model):
    return model


def _hold_shared_solve(job, **kwargs):
    if job.row == "a":
        return _hold(job, **kwargs)
    Event().wait(25)
    job.output.with_suffix(".solver-finished").touch()
    return _SOLVE(job, **kwargs)


def _label(model, *, value):
    import netlab_model as nm

    declaration = nm.model_document(model)
    declaration["vars"] = {**declaration.get("vars", {}), "label": value}
    return nm.build_model(declaration)


def test_timeout_seals_before_the_next_shared_recipe_solve(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "_run_job", _hold_shared_solve)
    first = _job(
        tmp_path, "a", recipe=({"identity": {}}, {"label": {"value": "a"}}), timeout=1.5
    )
    second = _job(tmp_path, "b", recipe=({"identity": {}}, {"label": {"value": "b"}}))
    cancel = Event()

    def observe(event):
        if event.kind == "published" and event.row == "a":
            assert event.status == "timeout"
            assert not second.output.with_suffix(".solver-finished").exists()
            cancel.set()

    with pytest.raises(CancelledError):
        run_jobs(
            [first, second],
            steps={
                "identity": Step(_identity),
                "label": Step(_label, writes=("vars",)),
            },
            processes=2,
            cancel=cancel,
            on_event=observe,
        )
    refused = read_run(first.output)
    assert refused.status == "timeout"
    assert refused.model is not None
    assert not second.output.exists()


def test_compact_recipe_does_not_change_demand_selection(tmp_path):
    import netlab_model as nm

    source = nm.model_document(nm.read_model(MODELS / "placement_diamond.yaml"))
    source["demands"] = {
        "d": {"source": "A", "destination": "D", "rate": 3, "attrs": {"n": "a\x85b"}},
        "e": {"source": "A", "destination": "D", "rate": 4, "attrs": {"n": "a b"}},
    }
    source["questions"] = {
        "q": {
            "type": "placement",
            "demands": {"demands": "**", "match": {"attrs.n": "a b"}},
        }
    }
    source.pop("failures", None)
    job = ModelJob(
        "recipe",
        source,
        tmp_path / "recipe.json",
        workers=1,
        recipe=({"identity": {}},),
    )
    run_jobs([job], steps={"identity": Step(_identity)})
    observed = read_run(job.output)
    assert observed.status == "completed"
    assert dict(observed["q"].cases[0].delivered).keys() == {"e"}
    assert observed["q"].cases[0].delivered["e"].amount == 4


def _step_timeout(model):
    raise TimeoutError("step operation timed out")


def _hold(job, **kwargs):
    # A finite guard allows a broken scheduler to exit without an orphaned test.
    Event().wait(25)
    job.output.with_suffix(".escaped").touch()
    return jobs._record(job, "failed")


def _hold_first(job):
    return _hold(job) if job.row == "a" else _SOLVE(job)


def _die_in_solve(job, *args):
    if job.row == "a":
        os.kill(os.getpid(), signal.SIGKILL)
    return _SOLVE_AND_SEAL(job, *args)


def _die_sealing_timeout(job, record, *args):
    if job.row == "a" and record["status"] == "timeout":
        os.kill(os.getpid(), signal.SIGKILL)
    return _SEAL(job, record, *args)


@pytest.mark.parametrize("death", ["generated-solve", "timeout-seal"])
def test_worker_death_after_model_preparation_finishes_study(
    tmp_path, monkeypatch, death
):
    report = {
        "metrics": ["delivered"],
        "placement": "healthy",
        "axis": "design",
        "baseline": "original",
    }
    original = replace(
        _job(tmp_path), coordinates={"design": "original"}, **readings(report)
    )
    sibling = replace(
        _job(tmp_path, "b"), coordinates={"design": "change"}, **readings(report)
    )
    if death == "generated-solve":
        original = replace(original, recipe=({"identity": {}},))
        sibling = replace(sibling, recipe=original.recipe)
        report["shared_through"] = "identity"
        monkeypatch.setattr(jobs, "_solve_and_seal", _die_in_solve)
    else:
        original = replace(original, timeout=1.5)
        monkeypatch.setattr(jobs, "_run_job", _hold_first)
        monkeypatch.setattr(jobs, "_finish_worker_record", _die_sealing_timeout)

    batch = run_jobs(
        [original, sibling], report=report, steps={"identity": Step(_identity)}
    )
    failed = read_run(original.output)
    assert failed.status == "failed"
    assert failed.model is None
    assert "ProcessExpired" in str(failed.issues)
    assert batch["b"].status == "completed"
    assert batch.study is not None
    assert batch.study.receipts["a"] == failed.content_sha256
    archive = tmp_path / "study.json"
    digest = write_plan(archive, batch.study)
    plan = read_plan(archive, inputs=(original.model,), expected_sha256=digest)
    assert set(compare(plan, batch)["rows"]) == {"a", "b"}


def _status(run):
    return {"status": run.status}


def test_a_row_refused_before_its_solve_has_its_projection(tmp_path):
    report = {
        "metrics": ["delivered"],
        "placement": "healthy",
        "axis": "design",
        "baseline": "a",
    }
    good = replace(_job(tmp_path), coordinates={"design": "a"}, **readings(report))
    source = tmp_path / "bad.yaml"
    source.write_text(good.model.read_text().replace("rate: 10", "rate: -10"))
    bad = replace(
        good,
        row="b",
        model=source,
        output=tmp_path / "b.run.json",
        coordinates={"design": "b"},
    )
    seen = {}

    def observe(event):
        if event.kind == "published":
            seen[event.row] = event.projection

    run_jobs([good, bad], report=report, project_run=_status, on_event=observe)
    assert seen == {"a": {"status": "completed"}, "b": {"status": "refused"}}


def _slow(run):
    time.sleep(2)
    return {"status": run.status}


def _die_reading(readings):
    os.kill(os.getpid(), signal.SIGKILL)


def test_the_numbers_of_a_row_do_not_count_for_its_time_limit(tmp_path):
    job = replace(_job(tmp_path), timeout=1.5)
    seen = []
    batch = run_jobs([job], project_run=_slow, on_event=seen.append)
    assert batch["a"].status == "completed"
    assert seen[-1].projection == {"status": "completed"}


@pytest.mark.timeout(120)
def test_no_row_starts_beside_others_while_the_free_memory_is_unknown(
    tmp_path, monkeypatch
):
    rows = [_job(tmp_path, name) for name in "abcdef"]
    running, published, beside = set(), [], []

    def available():
        # The reading is lost when two rows run, and returns after four rows.
        return None if len(beside) >= 2 and len(published) < 4 else 1

    def observe(event):
        if event.kind == "started":
            beside.append(len(running))
            running.add(event.row)
        elif event.kind == "published":
            running.discard(event.row)
            published.append(event.row)

    monkeypatch.setattr(jobs, "_MEMORY_CHECK_SECONDS", 0.05)
    monkeypatch.setattr(jobs, "available_memory", available)
    limits = machine.Limits(2, 6, 7, 2**40)
    batch = run_jobs(rows, processes=limits, project_run=_slow, on_event=observe)
    assert {run.status for run in batch.values()} == {"completed"}
    # Two rows start, two more one after another, and the last two together.
    assert beside == [0, 1, 0, 0, 0, 1]


def test_a_shortage_after_the_solve_costs_a_row_only_its_numbers(tmp_path, monkeypatch):
    rows = [_job(tmp_path, name) for name in "ab"]
    solved, seen = [], []

    def observe(event):
        seen.append((event.row, event.kind))
        if event.kind == "finished":
            solved.append(event.row)

    monkeypatch.setattr(jobs, "_MEMORY_CHECK_SECONDS", 0)
    monkeypatch.setattr(jobs, "available_memory", lambda: -(len(solved) == 2))
    limits = machine.Limits(2, 2, 4, 2**40)
    batch = run_jobs(rows, processes=limits, project_run=_slow, on_event=observe)
    # Both rows are solved, so the one that is stopped does not start again.
    assert sorted(solved) == ["a", "b"]
    assert [kind for _, kind in seen].count("queued") == 2
    assert {run.status for run in batch.values()} == {"completed"}


def test_a_solved_row_is_published_if_its_process_dies_later(tmp_path, monkeypatch):
    report = {
        "metrics": ["delivered"],
        "placement": "healthy",
        "axis": "design",
        "baseline": "a",
    }
    rows = [
        replace(_job(tmp_path, name), coordinates={"design": name}, **readings(report))
        for name in "ab"
    ]
    monkeypatch.setattr(jobs, "_read_sealed_run", _die_reading)
    seen = {}

    def observe(event):
        if event.kind == "published":
            seen[event.row] = event.projection

    batch = run_jobs(rows, report=report, project_run=_status, on_event=observe)
    assert seen == dict.fromkeys("ab", {"status": "completed"})
    assert compare(batch.study, batch)["rows"].keys() == {"a", "b"}


def test_recipe_file_without_retained_inline_start_refuses_study_replay(tmp_path):
    import netlab_model as nm

    recipe = tmp_path / "recipe.yaml"
    recipe.write_text("recipe:\n  - identity: {}\n")
    report = {
        "metrics": ["delivered"],
        "placement": "healthy",
        "axis": "design",
        "baseline": "original",
        "shared_through": "identity",
    }
    job = replace(
        _job(tmp_path),
        model=nm.model_document(nm.read_model(MODELS / "placement_diamond.yaml")),
        coordinates={"design": "original"},
        recipe=recipe,
        **readings(report),
    )
    steps = {"identity": Step(_identity)}
    sibling = replace(
        job, row="b", output=tmp_path / "b.run.json", coordinates={"design": "change"}
    )
    batch = run_jobs([job, sibling], report=report, steps=steps)
    assert batch["a"].status == "completed"
    assert batch.study is not None
    replay = replace(batch.study.rows[0], output=tmp_path / "replay.json")
    refused = run_jobs([replay], steps=steps)["a"]
    assert refused.status == "refused"
    assert "does not retain the recipe's starting model" in str(refused.issues)


def _timeout_outside_record(job):
    raise TimeoutError("operation timed out before it formed a result")


def _events(row, stages=("solve",)):
    return [
        event
        for stage in stages
        for event in (
            JobEvent("started", row, stage, None),
            JobEvent("finished", row, stage, "completed"),
        )
    ]


def _children():
    return {child.pid for child in multiprocessing.active_children()}


def test_preflight_has_no_events_or_worker_and_cancellation_keeps_inventory(
    tmp_path, monkeypatch
):
    def no_pool(*args, **kwargs):
        pytest.fail("preflight must not start a worker")

    monkeypatch.setattr(jobs, "TaskQueue", no_pool)
    a = _job(tmp_path)
    b = replace(_job(tmp_path, "b"), workers=0)
    events = []
    assert not run_jobs([], on_event=events.append)
    for malformed in (replace(a, row=" \t"), replace(b, row=a.row)):
        with pytest.raises(ValueError, match="row"):
            run_jobs([a, malformed], on_event=events.append)
    assert events == []
    cancel = Event()
    cancel.set()
    with pytest.raises(CancelledError):
        run_jobs([a, b], on_event=events.append, cancel=cancel)
    assert events == [
        JobEvent("queued", "a", None, None),
        JobEvent("queued", "b", None, None),
        JobEvent("cancelled", "a", None, None),
        JobEvent("cancelled", "b", None, None),
    ]
    assert list(tmp_path.iterdir()) == []


def test_preflight_refusal_and_real_build_and_solve_lifecycle(tmp_path):
    actual = _job(tmp_path, recipe=({"identity": {}},))
    refused = replace(_job(tmp_path, "refused"), workers=0)
    events = []
    caller = get_ident()

    def observe(event):
        assert get_ident() == caller
        if event.kind == "published":
            job = refused if event.row == refused.row else actual
            assert read_run(job.output).status == event.status
        events.append(event)

    # A recipe takes an inline or file start but does not permit libraries.
    batch = run_jobs(
        [actual, refused], steps={"identity": Step(_identity)}, on_event=observe
    )
    assert list(batch) == ["a", "refused"]
    assert events == [
        JobEvent("queued", "a", None, None),
        JobEvent("queued", "refused", None, None),
        JobEvent("published", "refused", None, "refused"),
        *_events("a", ("build", "solve")),
        JobEvent("published", "a", None, "completed"),
    ]
    with pytest.raises(FrozenInstanceError):
        events[0].row = "edited"


def test_external_cancel_while_solve_waits_leaves_queued_row_unstarted(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(jobs, "_run_job", _hold)
    a = _job(tmp_path, recipe=({"identity": {}},))
    b = _job(tmp_path, "b")
    events = []
    entered, cancel = Event(), Event()
    before = _children()

    def observe(event):
        events.append(event)
        if event == JobEvent("started", "a", "solve", None):
            entered.set()

    with ThreadPoolExecutor(1) as service:
        run = service.submit(
            run_jobs,
            [a, b],
            steps={"identity": Step(_identity)},
            processes=1,
            cancel=cancel,
            on_event=observe,
        )
        try:
            assert entered.wait(25)
        finally:
            cancel.set()
        with pytest.raises(CancelledError):
            run.result(25)

    assert events == [
        JobEvent("queued", "a", None, None),
        JobEvent("queued", "b", None, None),
        *_events("a", ("build",)),
        JobEvent("started", "a", "solve", None),
        JobEvent("cancelled", "a", None, None),
        JobEvent("cancelled", "b", None, None),
    ]
    assert _children() == before
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("raise_error", [False, True])
def test_build_finished_callback_can_stop_before_solve(tmp_path, raise_error):
    job = _job(tmp_path, recipe=({"identity": {}},))
    cancel = Event()
    error = CancelledError("from callback")
    before = _children()
    events = []

    def observe(event):
        events.append(event)
        if event.kind == "finished":
            if raise_error:
                raise error
            cancel.set()

    with pytest.raises(CancelledError) as caught:
        run_jobs(
            [job], steps={"identity": Step(_identity)}, cancel=cancel, on_event=observe
        )
    assert (caught.value is error) is raise_error
    assert events == [
        JobEvent("queued", "a", None, None),
        *_events("a", ("build",)),
        *([] if raise_error else [JobEvent("cancelled", "a", None, None)]),
    ]
    assert _children() == before
    assert list(tmp_path.iterdir()) == []


def test_cancellation_after_writer_closes_preserves_previous_record(
    tmp_path, monkeypatch
):
    job = _job(tmp_path)
    run_jobs([job])
    original = job.output.read_bytes()
    cancel = Event()
    events = []
    real_open = Path.open

    @contextmanager
    def open_temporary(path, *args, **kwargs):
        with real_open(path, *args, **kwargs) as stream:
            yield stream
        cancel.set()

    def open_path(path, *args, **kwargs):
        if (
            path.parent == tmp_path
            and path.name.startswith(".netlab-")
            and args == ("wb",)
        ):
            return open_temporary(path, *args, **kwargs)
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_path)
    updated = replace(job, names="stale")
    with pytest.raises(CancelledError):
        run_jobs([updated], cancel=cancel, on_event=events.append, overwrite=True)
    assert events == [
        JobEvent("queued", "a", None, None),
        *_events("a"),
        JobEvent("cancelled", "a", None, None),
    ]
    assert job.output.read_bytes() == original
    assert list(tmp_path.iterdir()) == [job.output]


@pytest.mark.parametrize("second_row", [False, True])
def test_publication_callback_cancellation_preserves_already_committed_row(
    tmp_path, second_row
):
    a, b = _job(tmp_path), _job(tmp_path, "b")
    cancel = Event()
    events = []

    def observe(event):
        events.append(event)
        if event.kind == "published":
            cancel.set()

    if second_row:
        with pytest.raises(CancelledError):
            run_jobs([a, b], cancel=cancel, on_event=observe)
    else:
        batch = run_jobs([a], cancel=cancel, on_event=observe)
        assert tuple(batch) == ("a",)
    assert events == [
        JobEvent("queued", "a", None, None),
        *([JobEvent("queued", "b", None, None)] if second_row else []),
        *_events("a"),
        JobEvent("published", "a", None, "completed"),
        *([JobEvent("cancelled", "b", None, None)] if second_row else []),
    ]
    assert read_run(a.output).status == "completed"
    assert not b.output.exists()


def test_timeout_error_inside_build_is_a_failed_stage(tmp_path):
    a = _job(tmp_path, recipe=({"fail": {}},))
    b = _job(tmp_path, "b")
    events = []
    batch = run_jobs(
        [a, b], steps={"fail": Step(_step_timeout)}, on_event=events.append
    )
    assert batch["a"].status == "failed"
    assert "step operation timed out" in batch["a"].reason
    assert batch["b"].status == "completed"
    assert events == [
        JobEvent("queued", "a", None, None),
        JobEvent("queued", "b", None, None),
        JobEvent("started", "a", "build", None),
        JobEvent("finished", "a", "build", "failed"),
        JobEvent("published", "a", None, "failed"),
        *_events("b"),
        JobEvent("published", "b", None, "completed"),
    ]


def test_seeded_alias_is_rejected_before_publication(tmp_path):
    target = tmp_path / "model__seed4.run.json"
    old = (MODELS / "drawn_time.yaml").read_bytes()
    target.write_bytes(old)
    source = tmp_path / "model.yaml"
    source.symlink_to(target.name)
    a = ModelJob("seed3", source, tmp_path / "model__seed3.run.json", time_seed=3)
    b = ModelJob("seed4", source, target, time_seed=4)
    events = []
    with pytest.raises(ValueError, match="overlap"):
        run_jobs([a, b], on_event=events.append, overwrite=True)
    assert events == []
    assert target.read_bytes() == old
    assert source.is_symlink() and source.read_bytes() == old
    assert not a.output.exists()


def test_seed_binds_original_file_and_keeps_sibling_diagnostic(tmp_path):
    pytest.importorskip("netlab_sim")
    source = tmp_path / "model.yaml"
    authored = (
        MODELS / "drawn_time.yaml"
    ).read_bytes() + b"  missing: {type: placement}\n"
    source.write_bytes(authored)
    a = ModelJob("seed3", source, tmp_path / "a.json", workers=1, time_seed=3)
    b = ModelJob("seed4", source, tmp_path / "b.json", workers=1, time_seed=4)
    invalid = replace(
        a, row="invalid", output=tmp_path / "invalid.json", time_seed=True
    )
    batch = run_jobs([a, b, invalid])
    assert [row.model for row in batch.plan] == [source, source, source]
    for job, weighted in ((a, "8"), (b, "2")):
        opened = read_run(job.output)
        assert opened["timed"].failure_seeds == (job.time_seed,)
        assert opened.input_files == (
            {
                "kind": "model",
                "path": str(source),
                "sha256": "sha256:" + sha256(authored).hexdigest(),
            },
        )
        assert opened["missing"].issues[0]["places"][0] == {
            "source": str(source),
            "line": 27,
            "column": 12,
            "key_path": ["questions", "missing"],
        }
        raw = json.loads(job.output.read_text())
        timed = next(item for item in raw["questions"] if item["name"] == "timed")
        assert timed["observation"]["time_metrics"][0]["weighted_loss"] == weighted
        assert "time_seed" not in raw["settings"]
    refusal = batch["invalid"]
    assert refusal.status == "refused"
    assert refusal.issues[0]["rule"] == "process-input"
    assert refusal.issues[0]["places"][0]["key_path"] == ["time_seed"]


def test_restricted_run_rechecks_source_revision_before_commit(tmp_path):
    source = tmp_path / "source.yaml"
    source.write_bytes((MODELS / "placement_diamond.yaml").read_bytes())
    job = replace(_job(tmp_path), model=source)
    inputs = {source: sha256(source.read_bytes()).hexdigest()}
    run_jobs([job], inputs=inputs)
    prior = job.output.read_bytes()

    def edit_after_solve(event):
        if event.kind == "finished":
            source.write_bytes(source.read_bytes() + b"# changed\n")

    with pytest.raises(ValueError, match="changed"):
        run_jobs(
            [replace(job, names="stale")],
            inputs=inputs,
            on_event=edit_after_solve,
            overwrite=True,
        )
    assert job.output.read_bytes() == prior
    assert set(tmp_path.iterdir()) == {job.output, source}


def test_anchored_writer_discards_temporary_when_parent_changes(tmp_path):
    from netlab.artifacts import _AtomicTarget

    directory = tmp_path / "actual"
    directory.mkdir()
    target = directory / "row.json"
    target.write_bytes(b"old")
    original = tmp_path / "original"
    destination = _AtomicTarget.capture(target, output_parent=_folder_id(directory))

    def validate():
        pytest.fail(
            "validation must not probe paths after the selected directory changed"
        )

    with pytest.raises(OSError, match="changed"):
        with destination.open(validate=validate) as stream:
            stream.write(b"new")
            directory.rename(original)
            directory.mkdir()
            target.write_bytes(b"other")

    assert sorted(path.name for path in original.iterdir()) == ["row.json"]
    assert sorted(path.name for path in directory.iterdir()) == ["row.json"]
    assert (original / "row.json").read_bytes() == b"old"
    assert target.read_bytes() == b"other"


def test_restricted_job_can_create_regular_output_parents(tmp_path):
    job = _job(tmp_path / "new" / "records")
    batch = run_jobs([job], inputs=(job.model,))
    assert batch[job.row].status == "completed"
    assert read_run(job.output).content_sha256 == batch[job.row].content_sha256


def test_arrival_clock_excludes_callback_delay_and_rejects_late_answers(
    tmp_path, monkeypatch
):
    now = 10.0

    def submit(self, worker, *args, timeout):
        nonlocal now
        # The task that reads the numbers of a row has no time limit.
        times = {"a": (17, 18), "b": (19, 22)}
        start, arrival = times["b" if timeout and args[1][0].row == "b" else "a"]
        now = start
        result = worker(*args)
        now = arrival
        future = Future()
        future.set_result(result)
        return future

    monkeypatch.setattr(jobs, "perf_counter", lambda: now)
    monkeypatch.setattr(jobs.TaskQueue, "submit", submit)
    events = []

    def observe(event):
        nonlocal now
        events.append(event)
        if event.kind == "started":
            now = 25.0

    a, b = _job(tmp_path, timeout=2), _job(tmp_path, "b", timeout=2)
    batch = run_jobs([a, b], processes=2, on_event=observe)
    assert batch["a"].status == "completed" and batch["a"].duration == 0
    assert batch["b"].status == "timeout" and batch["b"].duration == 3
    assert read_run(b.output).status == "timeout"
    assert JobEvent("finished", "b", "solve", "timeout") in events


def test_preentry_fault_publishes_without_started_or_finished(tmp_path, monkeypatch):
    def submit(self, worker, *args, timeout):
        future = Future()
        future.set_exception(TypeError("cannot serialize task"))
        return future

    monkeypatch.setattr(jobs.TaskQueue, "submit", submit)
    events = []
    job = _job(tmp_path)
    run = run_jobs([job], on_event=events.append)[job.row]
    assert run.status == "failed"
    assert run.reason == "cannot serialize task"
    assert events == [
        JobEvent("queued", "a", None, None),
        JobEvent("published", "a", None, "failed"),
    ]


def test_worker_timeout_exception_without_a_deadline_is_not_a_watchdog_timeout(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(jobs, "_run_job", _timeout_outside_record)
    job = _job(tmp_path)
    events = []
    run = run_jobs([job], on_event=events.append)[job.row]
    assert run.status == "failed" and run.issues[0]["rule"] == "TimeoutError"
    assert events == [
        JobEvent("queued", "a", None, None),
        JobEvent("started", "a", "solve", None),
        JobEvent("finished", "a", "solve", "failed"),
        JobEvent("published", "a", None, "failed"),
    ]


def test_threaded_callers_own_their_callbacks_and_cancellation(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "_run_job", _hold_first)
    a, b = _job(tmp_path), _job(tmp_path, "b")
    cancel = Event()
    entered = Event()
    prior_children = _children()

    def run_one(job, control=None):
        caller = get_ident()

        def observe(event):
            assert get_ident() == caller
            assert event.row == job.row
            if event == JobEvent("started", "a", "solve", None):
                entered.set()

        return run_jobs([job], cancel=control, on_event=observe)

    with ThreadPoolExecutor(2) as threads:
        a_call = threads.submit(run_one, a, cancel)
        try:
            assert entered.wait(25)
            other = threads.submit(run_one, b).result(25)
            assert other["b"].status == "completed"
            assert not a_call.done()
        finally:
            cancel.set()
        with pytest.raises(CancelledError):
            a_call.result(25)

    assert not a.output.exists()
    assert not a.output.with_suffix(".escaped").exists()
    assert b.output.exists() and _children() == prior_children


def test_declared_study_finishes_with_successful_and_refused_siblings(tmp_path):
    report = {
        "metrics": ["delivered"],
        "placement": "healthy",
        "axis": "design",
        "baseline": "original",
        "family": ["gain"],
        "significance": 0.05,
        "claims": {
            "gain": {
                "variant": "change",
                "metric": "delivered",
                "normalization": "difference",
            }
        },
    }
    options = readings(report)
    good = replace(_job(tmp_path), coordinates={"design": "original"}, **options)
    bad = replace(
        _job(tmp_path, "refused"),
        coordinates={"design": "change"},
        workers=0,
    )
    batch = run_jobs([good, bad], report=report)
    assert batch["a"].status == "completed"
    assert batch["refused"].status == "refused"
    assert batch.study is not None
    assert batch.study.receipts == {
        name: row.content_sha256 for name, row in batch.items()
    }
    assert compare(batch.study, batch)["claims"]["gain"]["status"] == "not established"
    with pytest.raises(ValueError, match="StudyPlan|declared study"):
        compare(batch.plan, batch, report=report)


def test_restricted_overlap_leaves_missing_parent_untouched(tmp_path):
    job = _job(tmp_path / "new")
    duplicate = replace(job, row="different")
    with pytest.raises(ValueError, match="overlap"):
        run_jobs([job, duplicate], inputs=(job.model,))
    assert list(tmp_path.iterdir()) == []


def _folder_id(path):
    status = path.stat()
    return status.st_dev, status.st_ino


def test_a_mismatched_parent_refuses_the_whole_inventory_before_leaf_probes(
    tmp_path, monkeypatch
):
    from netlab import artifacts

    selected = tmp_path / "selected"
    selected.mkdir()
    replaced = tmp_path / "replaced"
    replaced.mkdir()
    a, b = _job(selected), _job(replaced, "b")
    events = []

    def unexpected_probe(*args):
        pytest.fail("the complete output inventory must be anchored first")

    monkeypatch.setattr(artifacts, "_destination_identity", unexpected_probe)
    with pytest.raises(ValueError, match="Output parent"):
        run_jobs([a, b], output_parent=_folder_id(selected), on_event=events.append)
    assert events == []
    assert list(selected.iterdir()) == [] and list(replaced.iterdir()) == []


def test_output_parent_detects_directory_swapped_before_dispatch(tmp_path):
    root = tmp_path / "selected"
    root.mkdir()
    parent = _folder_id(root)
    original = tmp_path / "original"
    root.rename(original)
    root.mkdir()
    job = _job(root)
    job.output.write_bytes(b"untouched")

    with pytest.raises(ValueError, match="Output parent"):
        run_jobs([job], output_parent=parent)
    assert job.output.read_bytes() == b"untouched"
    assert list(original.iterdir()) == []


def test_pinned_output_parent_runs_and_rechecks_after_solve(tmp_path):
    root = tmp_path / "selected"
    root.mkdir()
    parent = _folder_id(root)
    job = _job(root)
    batch = run_jobs([job], output_parent=parent)
    old = job.output.read_bytes()
    assert read_run(job.output).content_sha256 == batch[job.row].content_sha256
    original = tmp_path / "original"

    def substitute(event):
        if event.kind == "finished":
            root.rename(original)
            root.mkdir()
            job.output.write_bytes(b"other directory")

    with pytest.raises(OSError, match="Output directory changed"):
        run_jobs(
            [replace(job, names="stale")],
            output_parent=parent,
            on_event=substitute,
            overwrite=True,
        )
    assert job.output.read_bytes() == b"other directory"
    assert (original / job.output.name).read_bytes() == old
    assert list(root.iterdir()) == [job.output]
    assert list(original.iterdir()) == [original / job.output.name]


def test_restricted_run_forwards_the_source_read_limit(tmp_path):
    source = tmp_path / "source.yaml"
    authored = (MODELS / "placement_diamond.yaml").read_bytes()
    source.write_bytes(authored)
    job = replace(_job(tmp_path), model=source)
    inputs = {source: sha256(authored).hexdigest()}
    events = []
    batch = run_jobs(
        [job], inputs=inputs, input_max_bytes=len(authored) - 1, on_event=events.append
    )
    refused = batch[job.row]
    assert refused.status == "refused"
    assert refused.issues[0]["rule"] == "input-too-large"
    assert refused.issues[0]["places"][0]["source"] == str(source)
    assert events == [
        JobEvent("queued", job.row, None, None),
        JobEvent("published", job.row, None, "refused"),
    ]
    accepted = run_jobs(
        [job], inputs=inputs, input_max_bytes=len(authored), overwrite=True
    )
    assert accepted[job.row].status == "completed"


@pytest.mark.parametrize("restricted", [False, True])
@pytest.mark.parametrize("input_is_ancestor", [False, True])
def test_missing_input_and_output_cannot_occupy_each_others_ancestors(
    tmp_path, restricted, input_is_ancestor
):
    common = tmp_path / "not-yet.yaml"
    missing = common if input_is_ancestor else common / "model.yaml"
    destination = common / "row.json" if input_is_ancestor else common
    bad = replace(_job(tmp_path, "bad"), model=missing)
    valid = _job(tmp_path, "valid")
    grants = (missing, valid.model) if restricted else None
    events = []

    with pytest.raises(ValueError, match="Output overlaps") as caught:
        run_jobs(
            [replace(valid, output=destination), bad],
            inputs=grants,
            on_event=events.append,
        )
    assert str(missing) in str(caught.value) and str(destination) in str(caught.value)
    assert events == []
    assert list(tmp_path.iterdir()) == []

    runs = run_jobs([valid, bad], inputs=grants)
    assert read_run(valid.output)["healthy"].cases[0].delivered["d"].amount == 10
    assert runs["bad"].status == read_run(bad.output).status == "refused"
    assert not common.exists()


def test_existing_output_cannot_be_an_ancestor_of_a_declared_input(tmp_path):
    output = tmp_path / "previous.json"
    output.write_bytes(b"previous record")
    source = output / "model.yaml"
    job = replace(_job(tmp_path), model=source, output=output)
    events = []
    with pytest.raises(ValueError, match="Output overlaps"):
        run_jobs([job], on_event=events.append, overwrite=True)
    assert events == []
    assert output.read_bytes() == b"previous record"


@pytest.mark.parametrize("overwrite", [None, 0, "false"])
def test_overwrite_requires_a_boolean(tmp_path, overwrite):
    events = []
    with pytest.raises(ValueError, match="overwrite"):
        run_jobs([_job(tmp_path)], overwrite=overwrite, on_event=events.append)
    assert events == []
    assert list(tmp_path.iterdir()) == []


def test_create_only_rejects_an_occupied_target_and_allows_explicit_replace(tmp_path):
    a, b = _job(tmp_path), _job(tmp_path, "b")
    b.output.write_bytes(b"occupied")
    events = []
    with pytest.raises(FileExistsError, match=b.output.name):
        run_jobs([a, b], on_event=events.append)
    assert not a.output.exists()
    assert b.output.read_bytes() == b"occupied"
    assert events == []

    original = run_jobs([b], overwrite=True)["b"]
    updated = run_jobs([replace(b, names="cut")], overwrite=True)["b"]
    assert original.content_sha256 != updated.content_sha256
    assert read_run(b.output).content_sha256 == updated.content_sha256


def test_create_only_keeps_an_intervening_file_and_a_committed_neighbor(
    tmp_path, monkeypatch
):
    a, b = _job(tmp_path), _job(tmp_path, "b")
    real_link = os.link
    events = []

    def competing_link(source, destination, *, src_dir_fd, dst_dir_fd, follow_symlinks):
        if destination == b.output.name:
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
            with os.fdopen(
                os.open(destination, flags, 0o600, dir_fd=dst_dir_fd), "wb"
            ) as file:
                file.write(b"competing writer")
        real_link(
            source,
            destination,
            src_dir_fd=src_dir_fd,
            dst_dir_fd=dst_dir_fd,
            follow_symlinks=follow_symlinks,
        )

    monkeypatch.setattr(os, "link", competing_link)
    with pytest.raises(FileExistsError):
        run_jobs(
            [a, b],
            overwrite=False,
            output_parent=_folder_id(tmp_path),
            on_event=events.append,
        )
    published = [event for event in events if event.kind == "published"]
    assert published == [JobEvent("published", "a", None, "completed")]
    assert published[0].content_sha256 == read_run(a.output).content_sha256
    assert b.output.read_bytes() == b"competing writer"
    assert set(tmp_path.iterdir()) == {a.output, b.output}


def test_create_only_fails_closed_if_atomic_installation_is_unsupported(
    tmp_path, monkeypatch
):
    def unsupported(*args, **kwargs):
        raise OSError(errno.EOPNOTSUPP, "Operation not supported")

    monkeypatch.setattr(os, "link", unsupported)
    events = []
    with pytest.raises(OSError) as caught:
        run_jobs([_job(tmp_path)], overwrite=False, on_event=events.append)
    assert caught.value.errno == errno.EOPNOTSUPP
    assert not any(event.kind == "published" for event in events)
    assert list(tmp_path.iterdir()) == []


def test_create_only_cancellation_before_installation_discards_temporary(
    tmp_path, monkeypatch
):
    from netlab.artifacts import _AtomicTarget

    real_open = _AtomicTarget.open
    cancel = Event()
    events = []

    def open_and_cancel(self, *, before_replace=None, **kwargs):
        def cancel_before_installation():
            cancel.set()
            assert before_replace is not None
            before_replace()

        return real_open(self, before_replace=cancel_before_installation, **kwargs)

    monkeypatch.setattr(_AtomicTarget, "open", open_and_cancel)
    with pytest.raises(CancelledError):
        run_jobs(
            [_job(tmp_path)], overwrite=False, cancel=cancel, on_event=events.append
        )
    assert events[-1] == JobEvent("cancelled", "a", None, None)
    assert not any(event.kind == "published" for event in events)
    assert list(tmp_path.iterdir()) == []


def test_publication_event_identity_is_the_producers_and_outside_event_equality(
    tmp_path,
):
    a = _job(tmp_path)
    b = replace(_job(tmp_path, "b"), workers=0)
    events = []
    batch = run_jobs([a, b], overwrite=False, on_event=events.append)
    for event in events:
        if event.kind == "published":
            plain = JobEvent(event.kind, event.row, event.stage, event.status)
            assert event == plain and hash(event) == hash(plain)
            assert event.content_sha256 == batch[event.row].content_sha256
            assert event.content_sha256 is not None
        else:
            assert event.content_sha256 is None


def test_late_source_access_failure_preserves_committed_row_and_old_destination(
    tmp_path,
):
    a = _job(tmp_path)
    source = tmp_path / "source.yaml"
    source.write_bytes((MODELS / "placement_diamond.yaml").read_bytes())
    b = replace(_job(tmp_path, "b"), model=source)
    inputs = (a.model, source)
    run_jobs([b], inputs=inputs)
    old = b.output.read_bytes()
    events = []

    def substitute(event):
        events.append(event)
        if event.kind == "finished" and event.row == b.row:
            source.unlink()
            source.symlink_to(a.model)

    with pytest.raises(PublicationError, match="regular file|symbolic"):
        run_jobs(
            [a, replace(b, names="cut")],
            inputs=inputs,
            on_event=substitute,
            overwrite=True,
        )
    assert b.output.read_bytes() == old
    published = [event for event in events if event.kind == "published"]
    assert published == [JobEvent("published", a.row, None, "completed")]
    assert read_run(a.output).content_sha256 == published[0].content_sha256
    assert {path.name for path in tmp_path.iterdir()} == {
        a.output.name,
        b.output.name,
        source.name,
    }


def test_late_output_backup_is_a_publication_error_and_retains_committed_rows(tmp_path):
    a, b = _job(tmp_path), _job(tmp_path, "b")
    inputs = (a.model,)
    old = run_jobs([b], inputs=inputs)["b"]
    original = b.output.read_bytes()
    backup = tmp_path / "backup.json"
    events = []

    def make_backup(event):
        events.append(event)
        if event.kind == "finished" and event.row == b.row:
            backup.hardlink_to(b.output)

    update = replace(b, names="cut")
    with pytest.raises(PublicationError, match="regular file without aliases"):
        run_jobs([a, update], inputs=inputs, on_event=make_backup, overwrite=True)

    published = [event for event in events if event.kind == "published"]
    assert published == [JobEvent("published", a.row, None, "completed")]
    kept = read_run(a.output)
    assert kept.content_sha256 == published[0].content_sha256
    assert kept["healthy"].cases[0].delivered["d"].amount == 10
    assert b.output.read_bytes() == backup.read_bytes() == original
    assert set(tmp_path.iterdir()) == {a.output, b.output, backup}

    early = []
    with pytest.raises(ValueError, match="regular file without aliases") as caught:
        run_jobs([update], inputs=inputs, on_event=early.append, overwrite=True)
    assert type(caught.value) is ValueError
    assert not early and b.output.read_bytes() == original

    backup.unlink()
    replacement = run_jobs([update], inputs=inputs, overwrite=True)["b"]
    assert replacement.content_sha256 != old.content_sha256
    assert read_run(b.output).content_sha256 == replacement.content_sha256


def test_published_callback_keeps_original_value_error_and_committed_record(tmp_path):
    job = _job(tmp_path)
    error = ValueError("from the caller's progress hook")

    def fail_after_publish(event):
        if event.kind == "published":
            raise error

    with pytest.raises(ValueError) as caught:
        run_jobs([job], inputs=(job.model,), on_event=fail_after_publish)
    assert caught.value is error
    assert read_run(job.output).status == "completed"


def _synchronize_then_crash(job, *args):
    if job.row != "following":
        job.output.with_suffix(".ready").touch()
        for _ in range(1250):
            if len(list(job.output.parent.glob("*.ready"))) == 4:
                break
            Event().wait(0.02)
        else:
            raise AssertionError("Four solves did not start")
        if job.row.startswith("lost"):
            os.kill(os.getpid(), signal.SIGKILL)
    return _SOLVE_AND_SEAL(job, *args)


@pytest.mark.parametrize("count", [1, 2, 3, 4, 4])
def test_simultaneous_deaths_leave_other_rows_intact(tmp_path, monkeypatch, count):
    monkeypatch.setattr(jobs, "_solve_and_seal", _synchronize_then_crash)
    rows = [f"lost{i}" if i < count else f"kept{i}" for i in range(4)]
    batch_jobs = [_job(tmp_path, name) for name in [*rows, "following"]]
    events = []
    before = _children()
    batch = run_jobs(batch_jobs, processes=4, on_event=events.append)
    assert _children() <= before
    published = [event.row for event in events if event.kind == "published"]
    assert sorted(published) == sorted([*rows, "following"])
    for job in batch_jobs:
        run = read_run(job.output)
        assert batch[job.row].status == run.status
        if job.row.startswith("lost"):
            assert run.status == "failed"
            assert "ProcessExpired" in str(run.issues)
        else:
            assert run.status == "completed"
