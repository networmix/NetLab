"""Workspace routing keeps drill-downs on their checked answer set."""

import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
from json import dumps, loads
from pathlib import Path
from shutil import copyfile
from threading import Event
from types import SimpleNamespace

import pytest
import yaml

from netlab import ModelJob, _screen_cache, read_plan, readings, run_jobs, write_plan
from netlab.cli import main
from netlab.jobs import _publish, _run_job
from netlab.study_file import read_study_file
from netlab_ui import _inspection, server
from netlab_ui._project_files import ProjectFiles, digest
from netlab_ui.workspace import WorkspaceError, open_workspace
from tests.test_screen_request import WRONG
from tests.test_screen_views import STATIC, publish_study
from ui.tests.test_server import HOST, ORIGIN, TOKEN, post
from ui.tests.test_workspace import _finished


def row_counts(variant):
    return {key: variant["rows"][key] for key in ("ready", "total")}


def ready(workspace):
    request = {"selection": {"question": "placed", "study": "cable", "state": []}}
    reply = workspace.screen_study(request)
    if reply["progress"]["running"]:
        workspace._screen_reader.join(timeout=60)
        reply = workspace.screen_study(request)
    assert reply["progress"] == {"ready": 1, "total": 1, "running": False}
    return reply


def drilldown(study):
    (series,) = study["distribution"]["series"]
    return series["past"]["table_query"]


def test_mixed_opened_records_refuse_all_screens_before_loading_summaries(tmp_path):
    doc = yaml.safe_load(STATIC)
    doc.pop("study")
    jobs = []
    for name, demand in (("before", 10), ("after", 12)):
        model = {**doc, "demands": {"d": {**doc["demands"]["d"], "rate": demand}}}
        job = ModelJob(
            name,
            model,
            tmp_path / f"{name}.run.json",
            workers=1,
            coordinates={"capacity": 10},
        )
        jobs.append((job, _publish(job, _run_job(job))))
    (before, run), (after, _) = jobs
    duplicate = tmp_path / "copy.run.json"
    copyfile(before.output, duplicate)
    workspace = open_workspace(tmp_path)
    try:
        files = {item["name"]: item["id"] for item in workspace.project_view()["files"]}
        workspace.open_file({"id": files[before.output.name]})
        workspace.open_file({"id": files[duplicate.name]})
        assert ready(workspace)["progress"]["ready"] == 1
        workspace.open_file({"id": files[after.output.name]})
        selection = {"selection": {"question": "placed"}}
        case = {
            "ref": {
                "record_revision": run.content_sha256,
                "question": "placed",
                "study_index": 0,
                "case_index": 0,
            },
            "map": False,
        }
        for screen, body in (
            (workspace.screen_study, selection),
            (workspace.screen_table, selection),
            (workspace.screen_case, case),
        ):
            with pytest.raises(
                WorkspaceError, match=r"before.run.json.*after.run.json"
            ) as error:
                screen(body)
            assert (error.value.status, error.value.code) == (409, "mixed_records")
    finally:
        workspace.close()


def test_opening_a_new_revision_replaces_the_same_path_only(tmp_path):
    doc = yaml.safe_load(STATIC)
    doc.pop("study")
    job = ModelJob("design", doc, tmp_path / "design.run.json", workers=1)
    original = _publish(job, _run_job(job))
    copyfile(job.output, tmp_path / "retained.run.json")
    workspace = open_workspace(tmp_path)
    try:
        files = {item["name"]: item["id"] for item in workspace.project_view()["files"]}
        key = files[job.output.name]
        assert (
            workspace.open_file({"id": key})["record_revision"]
            == original.content_sha256
        )
        assert ready(workspace)["progress"]["ready"] == 1
        updated_model = yaml.safe_load(STATIC.replace("rate: 10", "rate: 12"))
        updated_model.pop("study")
        revised = replace(job, model=updated_model)
        changed = _publish(revised, _run_job(revised))
        assert changed.content_sha256 != original.content_sha256
        reply = workspace.open_file({"id": key})
        assert reply["record_revision"] == changed.content_sha256
        stale = {"id": key, "revision": original.content_sha256}
        for read, options in (
            (workspace.screen_record, {"view": "network"}),
            (workspace.screen_run, {}),
        ):
            with pytest.raises(WorkspaceError, match="records changed") as error:
                read({**stale, **options})
            assert (error.value.status, error.value.code) == (409, "record_changed")
        assert [row["content_sha256"] for row in reply["rows"]] == [
            changed.content_sha256
        ]
        assert ready(workspace)["progress"]["ready"] == 1
        workspace.open_file({"id": files["retained.run.json"]})
        with pytest.raises(
            WorkspaceError, match=r"design.run.json.*retained.run.json.*same row name"
        ) as error:
            workspace.screen_study({"selection": {"question": "placed"}})
        assert (error.value.status, error.value.code) == (409, "mixed_records")
    finally:
        workspace.close()


@pytest.mark.timeout(240)
def test_previous_answer_survives_launch_for_one_generation(tmp_path):
    source, record, run = publish_study(tmp_path)
    editable = tmp_path / "model.yaml"
    editable.write_text(source.read_text().replace("study: {}\n", ""))
    workspace = open_workspace(tmp_path)
    try:
        files = {item["name"]: item["id"] for item in workspace.project_view()["files"]}
        workspace.open_file({"id": files[record.name]})
        original = ready(workspace)
        old_query = drilldown(original)
        original_source = {
            "id": files[source.name],
            "name": source.name,
            "sha256": run.input_files[0]["sha256"],
        }
        assert original["source"] == original_source
        draft = workspace.source({"id": files[editable.name]})
        row = {key: draft[key] for key in ("id", "revision")}

        def start(name):
            job = _finished(
                workspace, workspace.start({"rows": [{**row, "name": name}]})
            )
            assert job["status"] == "completed", job
            return Path(job["location"]) / "1.run.json"

        start("next")
        new = ready(workspace)
        assert original["snapshot"] != new["snapshot"]
        new_source = {
            "id": files[editable.name],
            "name": editable.name,
            "sha256": f"sha256:{sha256(editable.read_bytes()).hexdigest()}",
        }
        assert new["source"] == new_source
        new_rows = workspace.screen_table(drilldown(new))
        assert new_rows["source"] == new_source
        assert (
            workspace.screen_case(
                {
                    "snapshot": new["snapshot"],
                    "ref": new_rows["rows"][0]["case_ref"],
                    "map": False,
                }
            )["source"]
            == new_source
        )
        assert (
            workspace.screen_study(
                {"selection": original["selection"], "snapshot": original["snapshot"]}
            )["source"]
            == original_source
        )
        old_rows = workspace.screen_table(old_query)
        assert old_rows["source"] == original_source
        case_request = {
            "snapshot": original["snapshot"],
            "ref": old_rows["rows"][0]["case_ref"],
            "map": False,
        }
        assert workspace.screen_case(case_request)["source"] == original_source
        session = next(
            value
            for (_, artifact), value in workspace._run_sessions.items()
            if artifact.path == record
        )
        assert (
            workspace.screen_case({**case_request, "map": True})["source"]
            == original_source
        )
        assert next(reversed(workspace._run_sessions.values())) is session
        source.write_text(source.read_text() + "# new draft\n")
        assert workspace.screen_table(old_query)["source"] == original_source
        record.write_bytes(record.read_bytes() + b"\n")
        with pytest.raises(WorkspaceError) as changed:
            workspace.screen_case(case_request)
        assert (changed.value.code, changed.value.status) == ("conflict", 409)
        assert (
            workspace.screen_study({"selection": new["selection"]})["snapshot"]
            == new["snapshot"]
        )

        start("third")
        assert ready(workspace)["snapshot"] != new["snapshot"]
        assert workspace.screen_table(drilldown(new))["snapshot"] == new["snapshot"]
        with pytest.raises(WorkspaceError) as superseded:
            workspace.screen_table(old_query)
        assert (superseded.value.code, superseded.value.status) == ("conflict", 409)
    finally:
        workspace.close()


def test_running_study_keeps_planned_variants_before_and_after_first_publication(
    tmp_path, monkeypatch
):
    source = tmp_path / "study.yaml"
    source.write_text(
        STATIC.replace("capacity: 10", "capacity: $capacity")
        .replace("rate: 10", "rate: $seed")
        .replace(", failures: [cable]", "")
        .replace(
            "study: {}",
            """study:
  vars: {design: {V: {capacity: 10}, W: {capacity: 5}}, seed: [10]}
  metrics: [delivered]
  baseline: {design: V}
""".rstrip(),
        )
    )
    workspace = open_workspace(tmp_path)
    started, published = Event(), Event()
    begin, finish = Event(), Event()
    original_run, original_event = workspace._run, workspace._job_event

    def inspect_queue(*args):
        started.set()
        assert begin.wait(30)
        original_run(*args)

    def pause_after_publication(
        job, outputs, folder, parent, name, stage, state, status, content, revision
    ):
        original_event(
            job, outputs, folder, parent, name, stage, state, status, content, revision
        )
        if state == "published" and not published.is_set():
            published.set()
            assert finish.wait(30)

    monkeypatch.setattr(workspace, "_run", inspect_queue)
    monkeypatch.setattr(workspace, "_job_event", pause_after_publication)
    try:
        (entry,) = workspace.project_view()["files"]
        draft = workspace.source({"id": entry["id"]})
        job = workspace.start(
            {"study": {key: draft[key] for key in ("id", "revision")}}
        )
        assert started.wait(30)
        request = {"selection": {"question": "placed", "study": None}}
        queued = workspace.screen_study(request)
        assert queued["progress"] == {"ready": 0, "total": 2, "running": True}
        assert [(item["key"], row_counts(item)) for item in queued["variants"]] == [
            ("V", {"ready": 0, "total": 1}),
            ("W", {"ready": 0, "total": 1}),
        ]
        assert (
            workspace.screen_study(
                {"selection": {**request["selection"], "seeds": [10]}}
            )["variants"]
            == queued["variants"]
        )
        assert [row["coordinates"] for row in job["rows"]] == [
            {"design": "V", "seed": 10},
            {"design": "W", "seed": 10},
        ]
        begin.set()
        assert published.wait(30)
        workspace.screen_study(request)
        workspace._screen_reader.join(timeout=30)
        partial = workspace.screen_study(request)
        assert partial["progress"] == {"ready": 1, "total": 2, "running": True}
        baseline, candidate = partial["variants"]
        assert baseline["rows"]["key"] != queued["variants"][0]["rows"]["key"]
        assert candidate["rows"]["key"] == queued["variants"][1]["rows"]["key"]
        assert (baseline["key"], baseline["baseline"], row_counts(baseline)) == (
            "V",
            True,
            {"ready": 1, "total": 1},
        )
        assert baseline["values"]["area"]["value"]["exact"] == "1/1"
        assert (candidate["key"], row_counts(candidate), candidate["values"]) == (
            "W",
            {"ready": 0, "total": 1},
            {},
        )
        (row,) = workspace._screen_current.summaries.values()
        assert (
            workspace.prepare_case(
                {
                    "snapshot": partial["snapshot"],
                    "ref": dict(
                        record_revision=row["revision"],
                        question="placed",
                        study_index=0,
                        case_index=0,
                    ),
                }
            )
            == {}
        )
        assert not workspace._run_sessions
        finish.set()
        assert _finished(workspace, job)["status"] == "completed"
    finally:
        begin.set()
        finish.set()
        workspace.close()


def test_a_case_waits_while_its_record_is_read_again(tmp_path):
    _, record, _ = publish_study(tmp_path)
    workspace = open_workspace(record)
    try:
        ready(workspace)
        table = workspace.screen_table({"selection": {}})
        request = {"ref": table["rows"][0]["case_ref"]}
        original = workspace.screen_case(request)
        # The plan of a finished run has the same effect.
        workspace._screen_rows.clear()
        assert workspace.screen_case(request) == original
        gone = {"ref": {**request["ref"], "record_revision": "gone"}}
        workspace._screen_rows.clear()
        with pytest.raises(WorkspaceError, match="Records changed") as refused:
            workspace.screen_case(gone)
        assert refused.value.code == "conflict"
    finally:
        workspace.close()


@pytest.fixture
def three_records(tmp_path):
    source = tmp_path / "model.yaml"
    source.write_text(STATIC.replace("study: {}\n", ""))
    report = {
        "metrics": ["delivered"],
        "placement": "placed",
        "failure_study": "cable",
        "axis": "design",
        "baseline": "a",
    }
    jobs = tuple(
        ModelJob(
            name,
            source,
            tmp_path / f"{name}.run.json",
            workers=1,
            coordinates={"design": name},
            **readings(report),
        )
        for name in ("a", "b", "c")
    )
    plan = tmp_path / "study.plan.json"
    write_plan(plan, run_jobs(jobs, report=report).study)
    workspace = open_workspace(tmp_path)
    try:
        selected = next(
            row["id"]
            for row in workspace.project_view()["files"]
            if row["name"] == plan.name
        )
        workspace.open_file({"id": selected})
        selection = {"selection": {"question": "placed", "study": "cable"}}
        study = workspace.screen_study(selection)
        if study["progress"]["running"]:
            workspace._screen_reader.join(timeout=30)
            study = workspace.screen_study(selection)
        assert study["progress"] == {"total": 3, "ready": 3, "running": False}
        paths = {job.row: job.output for job in jobs}
        requests = {
            name: dict(
                snapshot=study["snapshot"],
                ref=dict(
                    record_revision=row["revision"],
                    question="placed",
                    study_index=0,
                    case_index=1,
                ),
            )
            for name, row in workspace._screen_current.summaries.items()
        }
        yield workspace, paths, requests
    finally:
        workspace.close()


@pytest.mark.parametrize("damaged", [False, True])
def test_opening_a_moved_plan_checks_its_own_records(three_records, damaged):
    workspace, paths, _ = three_records
    root = paths["a"].parent
    moved = root / "moved"
    moved.mkdir()
    plan = "study.plan.json"
    copyfile(root / plan, moved / plan)
    for path in paths.values():
        copyfile(path, moved / path.name)
    # The original path still exists but now points to a different checked row.
    copyfile(paths["b"], paths["a"])
    if damaged:
        (moved / paths["a"].name).write_text("{")
        # A foreign but valid sibling also fails the receipt check.
        copyfile(paths["b"], moved / paths["c"].name)
    files = workspace.refresh_files({})["files"]
    folder = next(item for item in files if item["name"] == moved.name)
    files = workspace.open_file({"id": folder["id"]})["files"]
    selected = next(item for item in files if item["name"] == plan)
    opened = workspace.open_file({"id": selected["id"]})
    revision = sha256((moved / plan).read_bytes()).hexdigest()
    assert opened["record_revision"] == revision
    for read, options in (
        (workspace.screen_study, {"selection": {}}),
        (workspace.screen_variants, {}),
        (workspace.screen_table, {"plan": selected["id"], "selection": {}}),
    ):
        with pytest.raises(WorkspaceError, match="records changed") as error:
            read({**options, "plan_revision": "a different plan"})
        assert (error.value.status, error.value.code) == (409, "record_changed")
    request = {
        "selection": {"question": "placed", "study": "cable"},
        "plan_revision": revision,
    }
    study = workspace.screen_study(request)
    if study["progress"]["running"]:
        workspace._screen_reader.join(timeout=30)
        study = workspace.screen_study(request)
    assert study["progress"] == {"total": 3, "ready": 3, "running": False}
    checked = {
        artifact.path for artifact, _ in workspace._screen_current.artifacts.values()
    }
    names = ("b",) if damaged else ("a", "b", "c")
    assert checked == {moved / paths[name].name for name in names}


def test_comparison_rejects_a_replaced_plan_at_the_same_path(three_records):
    workspace, paths, _ = three_records
    folder = paths["a"].parent
    primary = folder / "study.plan.json"
    other = folder / "other.plan.json"
    copyfile(primary, other)
    selected = next(
        row["id"]
        for row in workspace.refresh_files({})["files"]
        if row["name"] == other.name
    )
    old = sha256(other.read_bytes()).hexdigest()
    request = {"plan_revision": old, "other": selected}
    assert workspace.screen_variants(request)["other_revision"] == old
    assert (
        workspace.screen_variants({**request, "other_revision": old})["other_revision"]
        == old
    )

    other.write_bytes(primary.read_bytes() + b"\n")
    with pytest.raises(WorkspaceError) as changed:
        workspace.screen_variants({**request, "other_revision": old})
    assert (changed.value.status, changed.value.code) == (409, "comparison_changed")
    assert (
        workspace.screen_variants(request)["other_revision"]
        == sha256(other.read_bytes()).hexdigest()
    )


def test_tables_first_explains_the_state_of_twenty_plan_records(tmp_path, monkeypatch):
    source = tmp_path / "model.yaml"
    source.write_text(STATIC.replace("study: {}\n", ""))
    outputs = tmp_path / "records" / "batch"
    outputs.mkdir(parents=True)
    report = {
        "metrics": ["delivered"],
        "placement": "placed",
        "failure_study": "cable",
        "axis": "design",
        "baseline": "design-00",
    }
    jobs = [
        ModelJob(
            name,
            source,
            outputs / f"{name}.run.json",
            workers=1,
            coordinates={"design": name},
            **readings(report),
        )
        for name in (f"design-{i:02}" for i in range(20))
    ]
    batch = run_jobs(jobs, report=report, processes=2)
    assert all(batch[job.row].status == "completed" for job in jobs)
    plan = tmp_path / "batch.plan.json"
    write_plan(plan, batch.study)
    local_plan = outputs / plan.name
    copyfile(plan, local_plan)

    workspace = open_workspace(tmp_path)
    release = Event()
    prepare = workspace._prepare_screen_rows

    def held(*args):
        assert release.wait(30)
        prepare(*args)

    monkeypatch.setattr(workspace, "_prepare_screen_rows", held)
    try:
        files = {item["name"]: item["id"] for item in workspace.project_view()["files"]}
        request = {
            "plan": files[plan.name],
            "table": "runs",
            "selection": {},
            "include_axes": True,
        }
        workspace.open_file({"id": request["plan"]})
        misplaced = workspace.screen_table(request)
        assert misplaced["progress"] == {"ready": 0, "total": 20, "running": False}
        assert {
            (item["row"], item["reason"], item["args"]["path"])
            for item in misplaced["missing"]
        } == {
            (job.row, "record-missing", str(plan.with_name(job.output.name)))
            for job in jobs
        }

        folders = workspace.open_file({"id": files["records"]})["files"]
        batch_folder = next(item["id"] for item in folders if item["name"] == "batch")
        adjacent = workspace.open_file({"id": batch_folder})["files"]
        request["plan"] = next(
            item["id"] for item in adjacent if item["name"] == plan.name
        )
        workspace.open_file({"id": request["plan"]})
        first = workspace.screen_table(request)
        assert first["progress"] == {"ready": 0, "total": 20, "running": True}
        assert {item["reason"] for item in first["missing"]} == {"record-reading"}
        release.set()
        workspace._screen_reader.join(timeout=30)
        table = workspace.screen_table(request)
        assert table["progress"] == {"ready": 20, "total": 20, "running": False}
        assert not table["missing"]
        assert {row["row"] for row in table["rows"]} == {job.row for job in jobs}

        missing, version, damaged, another, *unchanged = jobs
        missing.output.unlink()
        version.output.write_text(dumps({"schema": "netlab-run/0"}))
        damaged.output.write_text("{")
        copyfile(unchanged[0].output, another.output)
        workspace.screen_table(request)
        workspace._screen_reader.join(timeout=30)
        current = workspace.screen_table(request)
        assert current["progress"]["running"] is False
        reasons = {item["row"]: item for item in current["missing"]}
        assert {name: item["reason"] for name, item in reasons.items()} == {
            missing.row: "record-missing",
            version.row: "record-version",
            damaged.row: "record-damaged",
            another.row: "record-foreign",
        }
        assert reasons[version.row]["args"]["found"] == "netlab-run/0"
        assert str(missing.output) in reasons[missing.row]["message"]
        assert {row["row"] for row in current["rows"]} == {job.row for job in unchanged}
    finally:
        release.set()
        workspace.close()


def test_two_tabs_reuse_readers_and_evict_the_least_recent(three_records):
    workspace, paths, requests = three_records
    # Interleave the requests from both Case pages before either gets its map.
    for name in ("a", "b"):
        workspace.screen_case({**requests[name], "map": False})
    first, second = [session.reader for session in workspace._run_sessions.values()]
    for name in ("a", "b", "a"):
        assert "map" in workspace.screen_case(requests[name])
    assert [session.reader for session in workspace._run_sessions.values()] == [
        second,
        first,
    ]
    workspace.screen_case(requests["c"])
    assert len(workspace._run_sessions) == 2
    assert first.alive() and not second.alive()

    substitute = paths["a"].with_suffix(".substitute")
    copyfile(paths["b"], substitute)
    substitute.replace(paths["a"])
    with pytest.raises(WorkspaceError) as changed:
        workspace.screen_case(requests["a"])
    assert changed.value.code == "conflict"
    assert not first.alive()
    assert len(workspace._run_sessions) == 1


def _reader_of(workspace, paths, name):
    return next(
        (
            s.reader
            for (_, a), s in workspace._run_sessions.items()
            if a.path == paths[name]
        ),
        None,
    )


def _hold_first_reader_call(monkeypatch, method):
    original = getattr(_inspection.RunReader, method)
    entered, release = Event(), Event()
    calls = []

    def held(reader, *args, **kwargs):
        calls.append(reader)
        if len(calls) == 1:
            entered.set()
            assert release.wait(20)
        return original(reader, *args, **kwargs)

    monkeypatch.setattr(_inspection.RunReader, method, held)
    return entered, release, calls


@pytest.mark.parametrize("method", ["open", "case"])
def test_another_preparation_leaves_the_reader_a_case_is_waiting_for(
    three_records, monkeypatch, method
):
    workspace, paths, requests = three_records
    entered, release, readers = _hold_first_reader_call(monkeypatch, method)
    waiting, queued = Event(), Event()
    wait = workspace._reader_changed.wait

    def observe(timeout=None):
        if workspace._preparation_waiters:
            waiting.set()
        current = workspace._preparation
        if current is not None and current[0][1].path == paths["b"]:
            queued.set()
        return wait(timeout)

    monkeypatch.setattr(workspace._reader_changed, "wait", observe)
    with ThreadPoolExecutor(3) as pool:
        first = pool.submit(workspace.prepare_case, requests["a"])
        try:
            assert entered.wait(20)
            _, stop = workspace._preparation
            case = pool.submit(workspace.screen_case, requests["a"])
            assert waiting.wait(10)
            other = pool.submit(workspace.prepare_case, requests["b"])
            assert queued.wait(10)
            assert not stop.is_set()
        finally:
            release.set()
        assert "map" in case.result(20)
        assert first.result(20) == other.result(20) == {}
    assert _reader_of(workspace, paths, "a") is readers[0] and readers[0].alive()


@pytest.mark.parametrize("finished", [True, False])
def test_a_case_evicts_the_prepared_record_before_the_open_one(
    three_records, monkeypatch, finished
):
    workspace, paths, requests = three_records
    workspace.screen_case(requests["b"])
    shown = _reader_of(workspace, paths, "b")
    entered, release, readers = _hold_first_reader_call(monkeypatch, "open")
    with ThreadPoolExecutor(2) as pool:
        preparing = pool.submit(workspace.prepare_case, requests["a"])
        try:
            assert entered.wait(20)
            if finished:
                release.set()
                assert preparing.result(20) == {}
            assert "map" in pool.submit(workspace.screen_case, requests["c"]).result(20)
            assert not readers[0].alive()
            assert shown.alive()
        finally:
            release.set()
        if not finished:
            with pytest.raises(WorkspaceError) as refused:
                preparing.result(20)
            assert refused.value.code == "closed"
    assert _reader_of(workspace, paths, "b") is shown
    assert _reader_of(workspace, paths, "a") is None


def test_prepared_records_do_not_close_the_case_that_is_open(three_records):
    workspace, paths, requests = three_records
    workspace.screen_case(requests["a"])
    shown = _reader_of(workspace, paths, "a")
    workspace.prepare_case(requests["b"])
    prepared = _reader_of(workspace, paths, "b")
    workspace.prepare_case(requests["c"])
    assert shown.alive(), "two selections in Study closed the record of the open Case"
    assert not prepared.alive()

    latest = _reader_of(workspace, paths, "c")
    workspace.screen_case(requests["c"])
    workspace.prepare_case(requests["b"])
    assert latest.alive() and not shown.alive()


def test_preparation_does_not_render_for_a_reader_that_is_open(
    three_records, monkeypatch
):
    workspace, paths, requests = three_records
    workspace.screen_case(requests["a"])
    shown = _reader_of(workspace, paths, "a")

    def unexpected(*args, **kwargs):
        pytest.fail("preparation rendered for an open reader")

    monkeypatch.setattr(_inspection.RunReader, "case", unexpected)
    assert (
        workspace.prepare_case(
            {**requests["a"], "ref": {**requests["a"]["ref"], "case_index": 0}}
        )
        == {}
    )
    assert shown.alive()


def test_preparation_survives_repeat_selection_until_another_record_needs_it(
    three_records, monkeypatch
):
    workspace, paths, requests = three_records
    render = _inspection.RunReader.case
    entered, release = Event(), Event()
    readers = []

    def pause(reader, options, *, cancel=None):
        readers.append(reader)
        if len(readers) == 1:
            entered.set()
            assert release.wait(20)
        return render(reader, options, cancel=cancel)

    monkeypatch.setattr(_inspection.RunReader, "case", pause)
    a = requests["a"]
    other_case = {**a, "ref": {**a["ref"], "case_index": 0}}
    with ThreadPoolExecutor(3) as pool:
        first = pool.submit(workspace.prepare_case, a)
        try:
            assert entered.wait(20)
            _, stop = workspace._preparation
            assert pool.submit(workspace.prepare_case, other_case).result(10) == {}
            assert not stop.is_set() and not first.done()
            replacement = pool.submit(workspace.prepare_case, requests["b"])
            assert stop.wait(10)
            assert pool.submit(workspace.prepare_case, requests["b"]).result(10) == {}
        finally:
            release.set()
        with pytest.raises(WorkspaceError) as refused:
            first.result(20)
        assert refused.value.code == "cancelled"
        assert replacement.result(20) == {}
        first_reader, next_reader = readers
        assert not first_reader.alive()
        assert _reader_of(workspace, paths, "b") is next_reader and next_reader.alive()


@pytest.fixture
def ready_record_folder(tmp_path):
    """A folder project whose record is open in Study, and a model that can be run."""
    source, record, _ = publish_study(tmp_path)
    editable = tmp_path / "model.yaml"
    editable.write_text(source.read_text().replace("study: {}\n", ""))
    workspace = open_workspace(tmp_path)
    try:
        files = {item["name"]: item["id"] for item in workspace.project_view()["files"]}
        workspace.open_file({"id": files[record.name]})
        study = ready(workspace)
        ref = workspace.screen_table(drilldown(study))["rows"][0]["case_ref"]
        yield (
            workspace,
            files,
            record,
            editable,
            {"snapshot": study["snapshot"], "ref": ref},
        )
    finally:
        workspace.close()


def test_a_result_file_opens_while_its_record_is_prepared(
    ready_record_folder, monkeypatch
):
    workspace, files, record, _, request = ready_record_folder
    workspace._close_run_reader()
    entered, release, waiting = Event(), Event(), Event()
    open_run = _inspection.RunReader.open
    wait = workspace._reader_changed.wait
    readers = []

    def pause(reader, *args, **kwargs):
        readers.append(reader)
        entered.set()
        assert release.wait(20)
        return open_run(reader, *args, **kwargs)

    def observe(timeout=None):
        if workspace._preparation_waiters:
            waiting.set()
        return wait(timeout)

    monkeypatch.setattr(_inspection.RunReader, "open", pause)
    monkeypatch.setattr(workspace._reader_changed, "wait", observe)
    with ThreadPoolExecutor(2) as pool:
        preparing = pool.submit(workspace.prepare_case, request)
        try:
            assert entered.wait(20)
            opening = pool.submit(workspace.open_file, {"id": files[record.name]})
            assert waiting.wait(20)
        finally:
            release.set()
        opening.result(20)
        assert preparing.result(20) == {}
        (reader,) = readers
        assert reader.alive()


def test_cancelling_a_file_that_waits_for_preparation(ready_record_folder, monkeypatch):
    workspace, files, record, _, request = ready_record_folder
    workspace._close_run_reader()
    entered, release, _ = _hold_first_reader_call(monkeypatch, "open")
    waiting = Event()
    wait = workspace._reader_changed.wait

    def observe(timeout=None):
        if workspace._preparation_waiters:
            waiting.set()
        return wait(timeout)

    monkeypatch.setattr(workspace._reader_changed, "wait", observe)
    with ThreadPoolExecutor(2) as pool:
        preparing = pool.submit(workspace.prepare_case, request)
        try:
            assert entered.wait(20)
            opening = pool.submit(
                workspace.open_file, {"id": files[record.name], "operation": "one"}
            )
            assert waiting.wait(10)
            workspace.cancel_inspection({"id": "one"})
            with pytest.raises(WorkspaceError) as refused:
                opening.result(2)
            assert refused.value.code == "cancelled" and not preparing.done()
        finally:
            release.set()
        assert preparing.result(20) == {}


@pytest.mark.parametrize("unavailable", ["different plan", "removed file"])
def test_http_preparation_skips_unavailable_records(three_records, unavailable):
    workspace, paths, requests = three_records
    service = SimpleNamespace(
        workspace=workspace, assets={}, authority=HOST, origin=ORIGIN, token=TOKEN
    )
    request = requests["a"]

    def send(route, body):
        status, _, reply = post(
            service, f"/api/v1/screens/{route}", dumps(body).encode()
        )
        return status, loads(reply)

    invalid = {**request, "ref": {**request["ref"], "case_index": "one"}}
    assert send("prepare-case", invalid)[0] == 400
    if unavailable == "different plan":
        plan = paths["a"].with_name("other.plan.json")
        report = {
            "metrics": ["delivered"],
            "placement": "placed",
            "failure_study": "cable",
            "axis": "design",
            "baseline": "other-a",
        }
        jobs = tuple(
            ModelJob(
                name,
                plan.with_name("model.yaml"),
                plan.with_name(f"{name}.run.json"),
                workers=1,
                coordinates={"design": name},
                **readings(report),
            )
            for name in ("other-a", "other-b")
        )
        write_plan(plan, run_jobs(jobs, report=report).study)
        selected = next(
            row["id"]
            for row in workspace.refresh_files({})["files"]
            if row["name"] == plan.name
        )
        workspace.open_file({"id": selected})
        selection = {"selection": {"question": "placed", "study": "cable"}}
        study = workspace.screen_study(selection)
        if study["progress"]["running"]:
            workspace._screen_reader.join(timeout=30)
            study = workspace.screen_study(selection)
        assert study["progress"] == {"ready": 2, "total": 2, "running": False}
        assert study["snapshot"] != request["snapshot"]
    else:
        paths["a"].unlink()
    assert send("case", request)[0] == 409
    assert send("prepare-case", request) == (200, {})
    assert not workspace._run_sessions


def test_a_preparation_waits_for_the_case_that_is_being_read(three_records):
    workspace, _, requests = three_records
    with ThreadPoolExecutor(1) as pool:
        with workspace._reading():
            preparing = pool.submit(workspace.prepare_case, requests["a"])
            with pytest.raises(TimeoutError):
                preparing.result(0.5)
        assert preparing.result(20) == {}
    assert len(workspace._run_sessions) == 1


def test_nothing_is_prepared_while_a_run_goes_on(ready_record_folder, monkeypatch):
    workspace, files, _, editable, request = ready_record_folder
    begin, original = Event(), workspace._run

    def held(*args):
        assert begin.wait(30)
        original(*args)

    monkeypatch.setattr(workspace, "_run", held)
    draft = workspace.source({"id": files[editable.name]})
    job = workspace.start(
        {"rows": [{"id": draft["id"], "revision": draft["revision"], "name": "next"}]}
    )
    try:
        old = workspace.screen_study(
            {
                "snapshot": request["snapshot"],
                "selection": {"question": "placed", "study": "cable"},
            }
        )
        assert old["progress"]["running"] is False
        assert workspace.prepare_case(request) == {}
        assert not workspace._run_sessions, (
            "a record was opened in the background beside the run"
        )
    finally:
        begin.set()
        _finished(workspace, job)


def test_case_facts_take_over_after_preparation_opens_the_record(
    three_records, monkeypatch
):
    workspace, _, requests = three_records
    opened, release, waiting = Event(), Event(), Event()
    open_run, render = _inspection.RunReader.open, _inspection.RunReader.case
    wait = workspace._reader_changed.wait
    readers, calls = [], []

    def pause_after_open(reader, *args, **kwargs):
        result = open_run(reader, *args, **kwargs)
        readers.append(reader)
        opened.set()
        assert release.wait(20)
        return result

    def observe_wait(timeout=None):
        if workspace._preparing_run is not None:
            waiting.set()
        return wait(timeout)

    def observe_case(reader, options, *, cancel=None):
        calls.append((reader, options.get("map", True), cancel is not None))
        return render(reader, options, cancel=cancel)

    monkeypatch.setattr(_inspection.RunReader, "open", pause_after_open)
    monkeypatch.setattr(_inspection.RunReader, "case", observe_case)
    monkeypatch.setattr(workspace._reader_changed, "wait", observe_wait)
    with ThreadPoolExecutor(max_workers=2) as pool:
        request = requests["a"]
        preparing = pool.submit(workspace.prepare_case, request)
        try:
            assert opened.wait(20)
            facts = pool.submit(workspace.screen_case, {**request, "map": False})
            assert waiting.wait(20)
        finally:
            release.set()
        assert "map" not in facts.result(20)
        assert preparing.result(20) == {}
        (reader,) = readers
        assert calls == [(reader, False, False)]
        assert "map" in workspace.screen_case(request)
        assert calls == [(reader, False, False), (reader, True, False)]
        assert readers == [reader]


@pytest.mark.parametrize("outcome", ["ready", "killed"])
def test_waiting_case_reuses_or_recovers_preparation(
    three_records, monkeypatch, outcome
):
    workspace, _, requests = three_records
    entered, release, waiting = Event(), Event(), Event()
    render, wait = _inspection.RunReader.case, workspace._reader_changed.wait
    candidate = []

    def pause(reader, options, *, cancel=None):
        if cancel is not None:
            candidate.append(reader)
            entered.set()
            assert release.wait(20)
        return render(reader, options, cancel=cancel)

    def observe(timeout=None):
        if workspace._preparing_run is not None:
            waiting.set()
        return wait(timeout)

    monkeypatch.setattr(_inspection.RunReader, "case", pause)
    monkeypatch.setattr(workspace._reader_changed, "wait", observe)
    with ThreadPoolExecutor(max_workers=2) as pool:
        preparing = pool.submit(workspace.prepare_case, requests["a"])
        try:
            assert entered.wait(20)
            # The other tab proceeds while this reader's map is still held.
            assert "map" in workspace.screen_case(requests["b"])
            if outcome == "killed":
                candidate[0]._session[0].kill()
            clicked = pool.submit(workspace.screen_case, requests["a"])
            assert waiting.wait(20)
            assert not clicked.done()
        finally:
            release.set()
        if outcome == "ready":
            assert preparing.result(20) == {}
        else:
            with pytest.raises(WorkspaceError) as refused:
                preparing.result(20)
            assert refused.value.code == "failed"
        assert "map" in clicked.result(20)
        assert candidate[0].alive() == (outcome == "ready")
        assert len(workspace._run_sessions) == 2


def test_the_workspace_names_the_wrong_field_as_the_command_does(tmp_path):
    _, record, _ = publish_study(tmp_path)
    workspace = open_workspace(record)
    try:
        ready(workspace)
        ref = workspace.screen_table({"selection": {}})["rows"][0]["case_ref"]
        for screen, request, message in [
            *WRONG,
            ("case", {"ref": {**ref, "case_index": 9}}, "ref.case_index: the study"),
        ]:
            with pytest.raises(WorkspaceError) as refused:
                getattr(workspace, f"screen_{screen}")(request)
            assert message in refused.value.message
            assert (refused.value.code, refused.value.status) == ("invalid", 400)
    finally:
        workspace.close()


def test_source_keeps_provenance_without_an_editable_file(tmp_path):
    source, record, run = publish_study(tmp_path)
    workspace = open_workspace(record)
    try:
        assert ready(workspace)["source"] == {
            "id": None,
            "name": source.name,
            "sha256": run.input_files[0]["sha256"],
        }
    finally:
        workspace.close()


def test_summary_cache_reuses_only_the_checked_publication(tmp_path, monkeypatch):
    _, record, run = publish_study(tmp_path)
    root = tmp_path / "cache"
    monkeypatch.setattr(_screen_cache, "_cache_root", lambda: root)
    project = ProjectFiles(tmp_path)
    original = _inspection._read_run
    reads = []

    def checked(path):
        reads.append(path)
        return original(path)

    monkeypatch.setattr(_inspection, "_read_run", checked)
    stage = tmp_path / "stage"
    stage.mkdir()
    folder = root / "screen-summaries"
    sidecar = record.with_name(record.name + ".screen-summary")

    def summary(
        report=None, *, source=record, receipt=run.content_sha256, artifact=None
    ):
        result = _inspection._screen(
            "screen_summary",
            (
                stage,
                artifact or project.artifact(source.relative_to(tmp_path).parts),
                None,
                receipt,
                report or {},
            ),
        )
        return loads(_inspection._encode(result))

    try:
        cold = summary()
        (entry,) = folder.iterdir()
        assert not sidecar.exists() and len(reads) == 1
        assert summary() == cold and len(reads) == 1
        # `netlab screens` takes the summary that the workspace has stored.
        with monkeypatch.context() as command:
            command.setattr("netlab.run_record._decode_record", None)
            assert list(_screen_cache.record_summaries([record], {})) == [cold]
        original_entry = entry.read_bytes()
        header, payload = original_entry.split(b"\n", 1)
        changed = loads(payload)
        changed["observations"][0]["readings"]["delivery"][0] = "123456789"
        forged = dumps(changed).encode()
        # The old project-side format would accept this hash and record revision.
        settings = digest(b"{}")
        legacy_header = dumps(["netlab-screen-summary/1", settings, digest(forged)])
        supplied = legacy_header.encode() + b"\n" + forged
        sidecar.write_bytes(supplied)
        entry.unlink()
        assert summary() == cold and len(reads) == 2
        assert sidecar.read_bytes() == supplied
        assert entry.read_bytes() == original_entry
        entry.write_bytes(header + b"\n" + forged)
        assert summary() == cold and len(reads) == 3
        assert entry.read_bytes() == original_entry
        entry.write_bytes(b"damaged")
        assert summary() == cold and len(reads) == 4

        record.write_bytes(record.read_bytes() + b"\n")
        rewritten = summary()
        assert rewritten["revision"] == cold["revision"] and len(reads) == 5
        assert rewritten["_file_sha256"] != cold["_file_sha256"]
        report = {"bw_levels": [0.8]}
        assert summary(report) == rewritten and len(reads) == 6
        assert summary(report) == rewritten and len(reads) == 6
        assert len(list(folder.iterdir())) == 3
        monkeypatch.setattr(_screen_cache, "_code", lambda: "another build")
        assert summary() == rewritten and len(reads) == 7
        assert len(list(folder.iterdir())) == 4

        blocked = tmp_path / "cache-unavailable"
        blocked.write_text("A regular file blocks creation of the cache directory.")
        monkeypatch.setattr(_screen_cache, "_cache_root", lambda: blocked)
        assert summary() == rewritten and len(reads) == 8

        artifact = project.artifact((record.name,))
        record.unlink()
        with pytest.raises((WorkspaceError, FileNotFoundError)):
            summary(artifact=artifact)
        assert len(reads) == 8
    finally:
        project.close()


def test_server_prunes_only_old_cache_entries(tmp_path, monkeypatch):
    monkeypatch.setattr(_screen_cache, "_cache_root", lambda: tmp_path)
    folder = tmp_path / "screen-summaries"
    folder.mkdir()
    now = time.time()
    old = now - 31 * 86400
    names = [_screen_cache._entry("loads", digest(bytes([i])), None) for i in range(5)]
    expired, used, untouched, linked, directory = (folder / name for name in names)
    unrelated = folder / "keep.json"
    for path in (expired, unrelated):
        path.write_text("old")
        os.utime(path, (old, old))
    untouched.write_text("fresh")
    linked.symlink_to(unrelated)
    directory.mkdir()
    os.utime(directory, (old, old))
    file_hash = digest(b"\x01")
    packed = {"row": "used"}
    _screen_cache.write_part("loads", file_hash, "revision", packed)
    os.utime(used, (old, old))
    assert _screen_cache.read_part("loads", file_hash, "revision") == packed
    assert used.stat().st_mtime > now - 60

    def bind(instance, address, handler):
        instance.server_port = 12345

    monkeypatch.setattr(server.ThreadingHTTPServer, "__init__", bind)
    server.LocalServer(None, {})
    assert set(folder.iterdir()) == {used, untouched, unrelated, linked, directory}


def test_cache_platform_directories(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    with monkeypatch.context() as platform:
        platform.setattr(_screen_cache.sys, "platform", "darwin")
        assert _screen_cache._cache_root() == tmp_path / "Library/Caches/netlab"
        platform.setattr(_screen_cache.sys, "platform", "linux")
        assert _screen_cache._cache_root() == tmp_path / "xdg/netlab"
        platform.setenv("XDG_CACHE_HOME", "relative")
        assert _screen_cache._cache_root() == tmp_path / ".cache/netlab"


def test_workspace_binds_background_rows_and_refusals_to_each_plan(tmp_path):
    source = tmp_path / "study.yaml"
    template = STATIC.replace("capacity: 10", "capacity: $capacity").replace(
        "study: {}",
        """study:
  vars: {design: {A: {capacity: 8}, B: {capacity: 10}}}
  metrics: [delivered]
  baseline: {design: A}
""",
    )
    for name, rate in (("old", 12), ("new", 16)):
        source.write_text(template.replace("rate: 10", f"rate: {rate}"))
        file = read_study_file(source, output_dir=tmp_path)
        jobs = [replace(job, workers=1) for job in file.jobs]
        batch = run_jobs(jobs, report=file.settings, processes=1, overwrite=True)
        write_plan(tmp_path / f"{name}.plan.json", batch.study)
    jobs[1].output.rename(tmp_path / "held.record")
    request = {"selection": {"question": "placed", "study": "cable", "state": []}}

    for order in (("new", "old", "new"), ("old", "new", "old")):
        workspace = open_workspace(tmp_path)
        try:
            files = {
                item["name"]: item["id"] for item in workspace.project_view()["files"]
            }
            for name in order:
                workspace.open_file({"id": files[f"{name}.plan.json"]})
                screen = workspace.screen_study(request)
                for _ in range(2):
                    if not screen["progress"]["running"]:
                        break
                    workspace._screen_reader.join(timeout=60)
                    screen = workspace.screen_study(request)
                assert screen["progress"] == {"ready": 1, "total": 2, "running": False}
                current, missing = screen["variants"]
                assert missing["key"] == "B" and not missing["values"].get("loss")
                value = current["values"].get("loss", {}).get("value", {}).get("exact")
                state = workspace._screen_current
                row = state.summaries[jobs[0].row]
                if name == "new":
                    assert value == "16/1" and row["status"] == "completed"
                    assert row["revision"] == state.plan_receipts[jobs[0].row]
                else:
                    assert value is None and row["status"] == "refused"
                    assert (
                        "does not match the plan receipt" in row["issues"][0]["message"]
                    )
                    assert not state.artifacts
        finally:
            workspace.close()


def test_cli_and_workspace_use_same_plan_snapshot_and_check_receipts(tmp_path, capsys):
    source = tmp_path / "model.yaml"
    source.write_text(STATIC.replace("study: {}\n", ""))
    report = {
        "metrics": ["delivered"],
        "placement": "placed",
        "failure_study": "cable",
        "axis": "design",
        "baseline": "canonical",
    }
    job = ModelJob(
        "planned",
        source,
        tmp_path / "canonical.run.json",
        workers=1,
        coordinates={"design": "canonical", "seed": 1},
        **readings(report),
    )
    plan_path = tmp_path / "plan.json"
    alternative = replace(
        job,
        row="alternative",
        output=tmp_path / "alternative.run.json",
        coordinates={"design": "alternative", "seed": 1},
    )
    batch = run_jobs([job, alternative], report=report)
    write_plan(plan_path, batch.study)
    other = yaml.safe_load(source.read_text())
    other["network"]["links"]["ab"]["capacity"] = 6
    impostor = replace(job, model=other, output=tmp_path / "substituted.run.json")
    run_jobs([impostor])
    request_path = tmp_path / "request.json"
    request_path.write_text('{"selection": {}}')
    options = [
        "--json",
        "screens",
        "study",
        "--plan",
        str(plan_path),
        "--request",
        str(request_path),
    ]

    main([*options, str(job.output), str(alternative.output)])
    cli = loads(capsys.readouterr().out)["data"]
    workspace = open_workspace(plan_path)
    try:
        screen = workspace.screen_study({"selection": {}})
        if screen["progress"]["running"]:
            workspace._screen_reader.join(timeout=60)
            screen = workspace.screen_study({"selection": {}})
        # The workspace has the file of the plan, so it can name its digest as well.
        plan = sha256(plan_path.read_bytes()).hexdigest()
        assert screen.pop("plan") == {"sha256": plan}
        bound = read_plan(plan_path, inputs=(source,), expected_sha256=plan)
        assert bound.receipts == batch.study.receipts
        assert screen == cli
        assert screen["progress"]["ready"] == 2
    finally:
        workspace.close()

    with pytest.raises(SystemExit) as conflict:
        main([*options, str(impostor.output), str(alternative.output)])
    assert conflict.value.code == 2
    assert "does not match the plan receipt" in capsys.readouterr().err
