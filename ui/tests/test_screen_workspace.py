"""Workspace routing keeps drill-downs on their checked answer set."""

import os
import pickle
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from copy import deepcopy
from csv import DictReader
from dataclasses import replace
from functools import partial
from hashlib import sha256
from json import dumps, loads
from multiprocessing import get_context
from pathlib import Path
from queue import Queue
from shutil import copyfile
from threading import Event
from types import SimpleNamespace

import pytest
import yaml

from netlab import (
    ModelJob,
    _screen_cache,
    read_plan,
    read_run,
    readings,
    run_jobs,
    write_plan,
)
from netlab import jobs as job_runner
from netlab.cli import main
from netlab.jobs import _publish, _run_job
from netlab.plan import _remember_model
from netlab.study_file import read_study_file
from netlab.views import record_header
from netlab_ui import _inspection, _job_runner, _reader_budget, server
from netlab_ui import workspace as workspace_module
from netlab_ui._project_files import Artifact, ProjectFiles, digest
from netlab_ui.workspace import Workspace, WorkspaceError, open_workspace
from tests.test_screen_request import WRONG
from tests.test_screen_views import MODEL, STATIC, publish_study
from ui.tests.test_server import HOST, ORIGIN, TOKEN, post
from ui.tests.test_workspace import _finished, wait_for_screen_rows


def publish_plan_with_identical_solves(jobs, report, monkeypatch):
    def publish_identical_solves(
        ready, _processes, builds, _plan, preparation, *, publish, **_options
    ):
        assert not builds and preparation is not None
        first = ready[0]
        solved = _run_job(first)
        assert solved["status"] == "completed", solved["issues"]
        for job in ready:
            assert job._inputs == first._inputs
            assert (
                replace(
                    job,
                    row=first.row,
                    output=first.output,
                    coordinates=first.coordinates,
                )
                == first
            )
            record = deepcopy(solved)
            record["row"] = job.row
            record["coordinates"] = dict(job.coordinates)
            model = record["provenance"]["model"]
            _remember_model(preparation, job, dict(model))
            publish(job, record)

    # Give each plan row its own receipt from the same model answers.
    with monkeypatch.context() as prepare:
        prepare.setattr(job_runner, "_execute_jobs", publish_identical_solves)
        return run_jobs(jobs, report=report)


def row_counts(variant):
    return {key: variant["rows"][key] for key in ("ready", "total")}


def study_entries(project, sizes):
    return [
        workspace_module._ScreenRecord(
            f"row-{i}",
            Artifact(
                project.path,
                project.identity,
                (f"row-{i}.run.json",),
                project.identity,
                (0, i, size * 1024**2, 0, 0),
            ),
            "receipt",
        )
        for i, size in enumerate(sizes)
    ]


@pytest.mark.parametrize(
    ("cores", "budget", "sizes", "started"),
    [
        (4, 5 * 1024**3, [50] * 20, 3),
        (4, 2 * 1024**3, [50] * 20, 3),
        (4, 1024**3, [50] * 20, 2),
        (28, 12 * 1024**3, [50] * 20, 8),
        (28, 12 * 1024**3, [50] * 2, 2),
        (28, 3 * 1024**3, [140, 50, 50, 50], 2),
        (28, -512 * 1024**2, [50] * 2, 1),
        (28, None, [50] * 20, 3),
    ],
)
def test_study_row_admission(monkeypatch, tmp_path, cores, budget, sizes, started):
    monkeypatch.setattr(_reader_budget, "available_processors", lambda: cores)
    monkeypatch.setattr(workspace_module, "available_memory", lambda: budget)
    release = Event()

    def read_row(_entry, _report):
        assert release.wait(10)
        return {"revision": "checked"}

    with closing(ProjectFiles(tmp_path)) as project, closing(Workspace()) as workspace:
        monkeypatch.setattr(workspace, "_read_screen_row", read_row)
        entries = study_entries(project, sizes)
        reading = workspace_module._ScreenRead({})
        try:
            with workspace._changed:
                workspace._queue_study_rows(
                    (project, "study", "report"), reading, entries
                )
                assert len(reading.active) == started
                assert len(reading.pending) == len(entries) - started
        finally:
            release.set()
        wait_for_screen_rows(workspace, timeout=10)
        assert reading.rows.keys() == set(entries)
        assert workspace._screen_rows_memory == 0


def test_study_reader_progresses_with_large_record_open(tmp_path, monkeypatch):
    from unittest.mock import Mock

    gib = 1024**3
    monkeypatch.setattr(workspace_module, "available_memory", lambda: 8 * gib)
    release = Event()

    def read_row(_entry, _report):
        assert release.wait(10)
        return {"revision": "checked"}

    with closing(ProjectFiles(tmp_path)) as project, closing(Workspace()) as workspace:
        monkeypatch.setattr(workspace, "_read_screen_row", read_row)
        entries = study_entries(project, [500] * 2)
        reader = Mock()
        reader.memory_in_use.return_value = 4 * gib
        workspace._run_sessions[(project, entries[0].artifact)] = (
            workspace_module._RunSession(reader, {}, "", 8 * gib)
        )
        reading = workspace_module._ScreenRead({})
        try:
            with workspace._changed:
                workspace._queue_study_rows(
                    (project, "study", "report"), reading, entries
                )
                assert len(reading.active) == 1
                assert len(reading.pending) == 1
                assert workspace._screen_rows_memory == 7500 * 1024**2
        finally:
            release.set()
        wait_for_screen_rows(workspace, timeout=10)
        assert reading.rows.keys() == set(entries)


def test_study_keeps_three_readers_as_they_use_memory(monkeypatch, tmp_path):
    gib = 1024**3
    peak = 960 * 1024**2
    busy, warm, submitted = [], [], deque()
    available_samples = []

    def available():
        return 4 * gib - sum(busy) - sum(warm)

    def budget():
        available_samples.append(available())
        return available_samples[-1] - 2 * gib

    def read_row(_entry, _report):
        warm.append(busy.pop())
        return {"revision": "checked"}

    monkeypatch.setattr(_reader_budget, "available_processors", lambda: 4)
    monkeypatch.setattr(workspace_module, "available_memory", budget)
    with closing(ProjectFiles(tmp_path)) as project, closing(Workspace()) as workspace:
        rows = study_entries(project, [50] * 8)
        reading = workspace_module._ScreenRead({})
        monkeypatch.setattr(workspace, "_read_screen_row", read_row)
        monkeypatch.setattr(
            workspace._screen_row_workers,
            "submit",
            lambda work, *args: submitted.append((work, args)),
        )
        monkeypatch.setattr(
            workspace._screen_row_readers,
            "memory_in_use",
            lambda: (tuple(busy), tuple(warm)),
        )
        with workspace._changed:
            workspace._queue_study_rows((project, "study", "report"), reading, rows)

        for remaining in range(len(rows), 0, -1):
            assert len(submitted) == min(3, remaining)
            while len(busy) < len(submitted):
                busy.append(warm.pop(0) if warm else peak)
            assert available() >= gib
            work, args = submitted.popleft()
            work(*args)

        assert available_samples[0] == 4 * gib
        assert min(available_samples) == 4 * gib - 3 * peak
        assert reading.rows.keys() == set(rows)
        assert workspace._screen_rows_memory == 0


def ready(workspace):
    request = {"selection": {"question": "placed", "study": "cable", "state": []}}
    reply = workspace.screen_study(request)
    if reply["progress"]["running"]:
        wait_for_screen_rows(workspace, timeout=60)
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
    (before, _), (after, _) = jobs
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
        for screen, body in (
            (workspace.screen_study, selection),
            (workspace.screen_table, selection),
        ):
            with pytest.raises(
                WorkspaceError, match=r"before.run.json.*after.run.json"
            ) as error:
                screen(body)
            assert (error.value.status, error.value.code) == (409, "mixed_records")
    finally:
        workspace.close()


def test_tables_for_one_record_use_only_that_record_and_match_cli_csv(
    tmp_path, capsys, monkeypatch
):
    doc = yaml.safe_load(STATIC)
    doc.pop("study")
    jobs = [
        ModelJob(
            name,
            doc,
            tmp_path / f"{name}.run.json",
            workers=1,
            coordinates={"cap": cap, "place": place},
        )
        for name, cap, place in (("first", 10, "west"), ("second", 20, "east"))
    ]
    for job in jobs:
        _publish(job, _run_job(job))

    workspace = open_workspace(tmp_path)
    release = Event()
    read = workspace._read_screen_row

    def delayed_read(*args, **kwargs):
        assert release.wait(30)
        return read(*args, **kwargs)

    monkeypatch.setattr(workspace, "_read_screen_row", delayed_read)
    try:
        files = {item["name"]: item["id"] for item in workspace.project_view()["files"]}
        options = {
            "table": "cases",
            "selection": {"question": "placed", "study": "cable"},
            "filters": [{"key": "kind", "text": "cable"}],
            "group_by": ["kind", "coordinate:cap", "coordinate:place"],
        }
        csv_request = {**options, "format": "csv", "include_axes": True}
        args = tmp_path / "table.json"
        args.write_text(dumps(csv_request))
        for job, cap, place in zip(jobs, (10, 20), ("west", "east"), strict=True):
            record = files[job.output.name]
            workspace.open_file({"id": record})
            deferred = [
                csv_request,
                {
                    **options,
                    "group_by": [],
                    "filters": [{"key": "coordinate:cap", "text": "10"}],
                },
                {**options, "group_by": [], "sort": [{"key": "coordinate:cap"}]},
                {
                    **options,
                    "group_by": [],
                    "pivot": "coordinate:place",
                    "value": "loss",
                },
                {**options, "group_by": ["unknown"]},
            ]
            if job is jobs[0]:
                service = SimpleNamespace(
                    workspace=workspace,
                    assets={},
                    authority=HOST,
                    origin=ORIGIN,
                    token=TOKEN,
                )
                try:
                    for query in deferred:
                        status, _, body = post(
                            service,
                            "/api/v1/screens/table",
                            dumps({**query, "record": record}).encode(),
                        )
                        assert (status, loads(body)["error"]["code"]) == (
                            409,
                            "record-reading",
                        )
                finally:
                    release.set()
            workspace.screen_table({"selection": {}, "record": record})
            wait_for_screen_rows(workspace, timeout=15)
            if job is jobs[0]:
                for query in deferred[1:-1]:
                    assert workspace.screen_table({**query, "record": record})["rows"]
                with pytest.raises(WorkspaceError, match="Group and pivot") as error:
                    workspace.screen_table({**deferred[-1], "record": record})
                assert (error.value.status, error.value.code) == (400, "invalid")
            exported = workspace.screen_table({**csv_request, "record": record})["csv"]
            table = workspace.screen_table({**options, "record": record})
            assert table["progress"] == {"ready": 1, "total": 1, "running": False}
            (row,) = table["rows"]
            assert (row["kind"], row["coordinate:cap"], row["coordinate:place"]) == (
                "cable",
                cap,
                place,
            )
            (csv_row,) = DictReader(exported.splitlines())
            assert (csv_row["coordinate:cap"], csv_row["coordinate:place"]) == (
                str(cap),
                place,
            )
            main(["screens", "table", str(job.output), "--request", str(args)])
            captured = capsys.readouterr()
            assert captured.out == exported
            assert not captured.err
    finally:
        workspace.close()


def test_timed_record_csv_uses_the_answered_table_name(tmp_path, monkeypatch):
    job = ModelJob("timed", MODEL, tmp_path / "timed.run.json", workers=1)
    assert _publish(job, _run_job(job)).status == "completed"
    with closing(open_workspace(tmp_path)) as workspace:
        (entry,) = workspace.project_view()["files"]
        workspace.open_file({"id": entry["id"]})
        service = SimpleNamespace(
            workspace=workspace, assets={}, authority=HOST, origin=ORIGIN, token=TOKEN
        )
        options = {
            "record": entry["id"],
            "selection": {"question": "timed"},
            "include_axes": True,
        }
        release = Event()
        read = workspace._read_screen_row

        def held(entry, report):
            assert release.wait(15)
            return read(entry, report)

        monkeypatch.setattr(workspace, "_read_screen_row", held)
        body = dumps({**options, "format": "csv"}).encode()
        stale = dumps(
            {
                "selection": options["selection"],
                "include_axes": True,
                "format": "csv",
                "snapshot": "old-snapshot",
            }
        ).encode()
        try:
            status, _, reading = post(service, "/api/v1/screens/table", body)
            assert status == 409
            assert loads(reading)["error"]["code"] == "record-reading"
            status, _, reading = post(service, "/api/v1/screens/table", stale)
            assert (status, loads(reading)["error"]["code"]) == (409, "record-reading")
        finally:
            release.set()
        wait_for_screen_rows(workspace, timeout=15)
        status, _, error = post(service, "/api/v1/screens/table", stale)
        assert (status, loads(error)["error"]["code"]) == (409, "conflict")
        status, headers, exported = post(service, "/api/v1/screens/table", body)
        assert status == 200
        table = workspace.screen_table(options)
        assert table["table"] == "runs"
        rows = list(DictReader(exported.decode().splitlines()))
        assert len(rows) == len(table["rows"]) > 0
        assert headers["Content-Disposition"] == 'attachment; filename="runs.csv"'


def test_refused_record_csv_explains_the_missing_result_in_http_and_cli(
    tmp_path, capsys
):
    doc = yaml.safe_load(STATIC.replace("capacity: 10", "capacity: -1"))
    doc.pop("study")
    job = ModelJob("refused", doc, tmp_path / "refused.run.json", workers=1)
    run = _publish(job, _run_job(job))
    assert run.status == "refused"
    reason = run.issues[0]["message"]
    workspace = open_workspace(tmp_path)
    try:
        (entry,) = workspace.project_view()["files"]
        workspace.open_file({"id": entry["id"]})
        service = SimpleNamespace(
            workspace=workspace, assets={}, authority=HOST, origin=ORIGIN, token=TOKEN
        )
        options = {
            "table": "cases",
            "selection": {},
            "format": "csv",
            "include_axes": True,
        }
        workspace.screen_table(
            {"record": entry["id"], "table": "cases", "selection": {}}
        )
        wait_for_screen_rows(workspace, timeout=15)
        status, headers, exported = post(
            service,
            "/api/v1/screens/table",
            dumps({**options, "record": entry["id"]}).encode(),
        )
        assert status == 200
        assert headers["Content-Disposition"] == (
            'attachment; filename="cases-partial-record-refused.csv"'
        )
        assert len(exported.splitlines()) == 1
        args = tmp_path / "table.json"
        args.write_text(dumps(options))
        main(["screens", "table", str(job.output), "--request", str(args)])
        captured = capsys.readouterr()
        assert captured.out.encode() == exported
        assert captured.err == f"Warning: refused: {reason}\n"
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


def test_reopen_record_addresses_after_opening_more_than_32_files(
    tmp_path, monkeypatch
):
    _, record, run = publish_study(tmp_path)
    project = tmp_path / "project"
    project.mkdir()
    names = [f"{index:02}.run.json" for index in range(1, 34)]
    for name in names:
        copyfile(record, project / name)

    with closing(open_workspace(project)) as workspace:
        files = {item["name"]: item["id"] for item in workspace.project_view()["files"]}
        header = record_header(run)
        revision = digest(record.read_bytes())

        def open_copy(reader, artifact, **options):
            # The numbered files are byte-for-byte copies of the checked record.
            assert artifact.read() == revision
            return {**header, "_file_sha256": revision}

        with monkeypatch.context() as copies:
            copies.setattr(_inspection.RunReader, "open", open_copy)
            for name in names:
                opened = workspace.open_file({"id": files[name]})
                assert opened["record_revision"] == run.content_sha256
                assert name in {row["record"] for row in opened["rows"]}
        assert [row["record"] for row in opened["rows"]] == names[1:]

        by_address = {item["name"]: item["id"] for item in opened["inventory"]}
        for address in (names[0], names[-1]):
            key = by_address[address]
            assert key == files[address]
            opened = workspace.open_file({"id": key})
            assert opened["record_revision"] == run.content_sha256
            assert address in {row["record"] for row in opened["rows"]}


@pytest.fixture
def open_record(tmp_path):
    source, record, original = publish_study(tmp_path)
    workspace = open_workspace(tmp_path)
    try:
        key = next(
            item["id"]
            for item in workspace.project_view()["files"]
            if item["name"] == record.name
        )
        workspace.open_file({"id": key})
        yield workspace, source, record, original, key
    finally:
        workspace.close()


@pytest.mark.parametrize("screen", ["study", "table"])
@pytest.mark.parametrize("pinned", [False, True])
def test_screen_rechecks_the_open_record_after_reading(
    open_record, monkeypatch, screen, pinned
):
    import netlab_ui.workspace as workspace_module

    workspace, source, record, original, key = open_record
    before = ready(workspace)
    document = yaml.safe_load(source.read_text())
    document.pop("study")
    document["demands"]["d"]["rate"] = 12
    job = ModelJob(original.row, document, record, workers=1)
    replacement = _run_job(job)
    inspect = workspace_module.inspect
    snapshots = []

    def replacing_after_read(operation, *values, **options):
        reply = inspect(operation, *values, **options)
        if operation == "screen_view":
            snapshots.append(reply["snapshot"])
            if len(snapshots) == 1:
                changed = _publish(job, replacement)
                assert changed.content_sha256 != original.content_sha256
                assert (
                    workspace.open_file({"id": key})["record_revision"]
                    == changed.content_sha256
                )
                with monkeypatch.context() as reading:
                    reading.setattr(workspace_module, "inspect", inspect)
                    workspace.screen_variants({})
                wait_for_screen_rows(workspace, timeout=30)
        return reply

    monkeypatch.setattr(workspace_module, "inspect", replacing_after_read)
    request = {"selection": {"question": "placed", "study": "cable"}}
    read = getattr(workspace, f"screen_{screen}")
    if screen == "table":
        request["table"] = "cases"
    if pinned:
        with pytest.raises(WorkspaceError, match="^Records changed$") as error:
            read({**request, "snapshot": before["snapshot"]})
        assert (error.value.status, error.value.code) == (409, "conflict")
        assert snapshots == [before["snapshot"]]
    else:
        latest = read(request)
        assert latest["snapshot"] != before["snapshot"]
        assert latest["progress"] == {"ready": 1, "total": 1, "running": False}
        assert snapshots == [before["snapshot"], latest["snapshot"]]


def test_tables_explain_the_loss_of_an_open_record(open_record):
    workspace, _, record, original, _ = open_record
    assert ready(workspace)["progress"]["ready"] == 1
    record.unlink()
    reply = workspace.screen_table(
        {
            "selection": {"question": "placed", "study": "cable"},
            "table": "cases",
        }
    )
    assert reply["progress"] == {"ready": 0, "total": 1, "running": False}
    (missing,) = reply["missing"]
    assert missing["row"] == original.row
    assert missing["reason"] == "record-missing"
    assert missing["args"]["path"] == str(record)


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

        def start():
            job = _finished(workspace, workspace.start({"model": row}))
            assert job["status"] == "completed", job
            path = Path(job["location"]) / "1.run.json"
            return next(
                item["id"]
                for item in workspace.project_view()["inventory"]
                if item["name"] == str(path.relative_to(tmp_path))
            )

        def ask(key, table):
            ref = table["rows"][0]["case_ref"]
            return workspace.screen_record(
                {
                    "id": key,
                    "view": "failure",
                    "question": ref["question"],
                    "study": ref["study_index"],
                    "case": ref["case_index"],
                }
            )

        new_record = start()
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
        assert ask(new_record, new_rows)["source"]["id"] == new_source["id"]
        assert (
            workspace.screen_study(
                {"selection": original["selection"], "snapshot": original["snapshot"]}
            )["source"]
            == original_source
        )
        old_rows = workspace.screen_table(old_query)
        assert old_rows["source"] == original_source
        assert (
            ask(files[record.name], old_rows)["source"]["id"] == original_source["id"]
        )
        session = next(
            value
            for (_, artifact), value in workspace._run_sessions.items()
            if artifact.path == record
        )
        ask(files[record.name], old_rows)
        assert next(reversed(workspace._run_sessions.values())) is session
        source.write_text(source.read_text() + "# new draft\n")
        assert workspace.screen_table(old_query)["source"] == original_source
        record.write_bytes(record.read_bytes() + b"\n")
        with pytest.raises(WorkspaceError) as changed:
            workspace.screen_table(old_query)
        assert (changed.value.code, changed.value.status) == ("conflict", 409)
        assert (
            workspace.screen_study({"selection": new["selection"]})["snapshot"]
            == new["snapshot"]
        )

        start()
        assert ready(workspace)["snapshot"] != new["snapshot"]
        assert workspace.screen_table(drilldown(new))["snapshot"] == new["snapshot"]
        with pytest.raises(WorkspaceError) as superseded:
            workspace.screen_table(old_query)
        assert (superseded.value.code, superseded.value.status) == ("conflict", 409)
    finally:
        workspace.close()


def _hold_study_after_first_publication(pipe, *args, finish):
    def send(update):
        pipe.send(update)
        kind, data = update
        if kind == "event" and data[2] == "published":
            if not finish.wait(30):
                raise TimeoutError("The study test did not release publication.")

    _job_runner._execute(SimpleNamespace(send=send, close=pipe.close), *args)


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
    workspace = open_workspace(tmp_path, rows_at_once=1)
    started, published = Event(), Event()
    begin, finish = Event(), get_context("spawn").Event()
    original_run, original_event = workspace._run, workspace._job_event

    def inspect_queue(*args):
        started.set()
        assert begin.wait(30)
        original_run(*args)

    def note_publication(
        job, outputs, folder, parent, name, stage, state, status, content, revision
    ):
        original_event(
            job, outputs, folder, parent, name, stage, state, status, content, revision
        )
        if state == "published":
            published.set()

    # Hold the batch process where it publishes files. The workspace only receives its events.
    monkeypatch.setattr(
        _job_runner,
        "_execute",
        partial(_hold_study_after_first_publication, finish=finish),
    )
    monkeypatch.setattr(workspace, "_run", inspect_queue)
    monkeypatch.setattr(workspace, "_job_event", note_publication)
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
        wait_for_screen_rows(workspace, timeout=30)
        running = workspace.screen_study(request)
        assert running["progress"] == {"ready": 1, "total": 2, "running": True}
        baseline, candidate = running["variants"]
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
        table_request = {
            **request,
            "table": "cases",
            "include_axes": True,
            "job": job["id"],
        }
        table = workspace.screen_table(table_request)
        assert table["progress"] == running["progress"]
        assert table["missing_count"] == 1
        (record,) = [
            entry
            for entry in workspace.result_files({})["files"]
            if entry["kind"] == "run"
        ]
        for name in ("case_summary", "demand_summary"):
            named = {
                **request,
                "table": name,
                "include_axes": True,
                "record": record["id"],
            }
            assert workspace.screen_table(named)["progress"]["total"] == 1
            cases = workspace.screen_table({**named, "study_rows": True})
            assert cases["progress"] == running["progress"]
            assert cases["runs"]["planned"] == 2
            with pytest.raises(WorkspaceError) as pending:
                workspace.screen_table({**named, "study_rows": True, "format": "csv"})
            assert (pending.value.status, pending.value.code) == (409, "record-reading")
        with pytest.raises(WorkspaceError, match="The open study changed") as stale:
            workspace.screen_table({**table_request, "job": "previous-job"})
        assert (stale.value.status, stale.value.code) == (409, "conflict")
        finish.set()
        assert _finished(workspace, job)["status"] == "completed"
    finally:
        begin.set()
        finish.set()
        workspace.close()


def test_a_case_reads_its_record_without_study_summaries(tmp_path):
    _, record, _ = publish_study(tmp_path)
    workspace = open_workspace(record)
    try:
        (file,) = workspace.project_view()["files"]
        request = {"id": file["id"], "view": "failure", "question": "placed", "case": 0}
        original = workspace.screen_record(request)
        ready(workspace)
        for reading in workspace._screen_reads.values():
            reading.rows.clear()
        assert workspace.screen_record(request) == original
        with pytest.raises(WorkspaceError, match="file") as refused:
            workspace.screen_record({**request, "id": "gone"})
        assert refused.value.code == "not_found"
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
            wait_for_screen_rows(workspace, timeout=30)
            study = workspace.screen_study(selection)
        assert study["progress"] == {"total": 3, "ready": 3, "running": False}
        paths = {job.row: job.output for job in jobs}
        files = {
            item["name"]: item["id"] for item in workspace.project_view()["inventory"]
        }
        requests = {
            name: dict(
                id=files[path.name],
                view="failure_moment",
                question="placed",
                study=0,
                case=1,
                at="after",
            )
            for name, path in paths.items()
        }
        yield workspace, paths, requests
    finally:
        workspace.close()


@pytest.mark.parametrize("stopped", [False, True])
def test_named_tables_and_study_reopen_after_another_tab_launches(
    three_records, monkeypatch, stopped
):
    workspace, paths, _ = three_records
    files = {item["name"]: item["id"] for item in workspace.project_view()["inventory"]}
    plan = files["study.plan.json"]
    plan_revision = sha256(
        paths["a"].with_name("study.plan.json").read_bytes()
    ).hexdigest()
    record = files[paths["a"].name]
    record_revision = workspace.open_file({"id": record})["record_revision"]
    source = workspace.input_revision({"id": files["model.yaml"]})

    if stopped:

        @contextmanager
        def cancelled(*args, **kwargs):
            yield iter([("cancelled", None)])

        monkeypatch.setattr(workspace_module, "run_batch", cancelled)
    job = _finished(workspace, workspace.start({"model": source}))
    assert job["status"] == ("cancelled" if stopped else "completed")
    assert workspace._screen_plan is None
    opened = workspace.project_view()["rows"]

    targets = (
        ({"record": record, "record_revision": record_revision}, 1),
        ({"plan": plan, "plan_revision": plan_revision}, 3),
    )
    for target, count in (*targets, *targets):
        for screen, query in (
            (workspace.screen_table, {"table": "runs", "selection": {}}),
            (workspace.screen_study, {"selection": {"question": "placed"}}),
            (workspace.screen_variants, {}),
        ):
            request = {**query, **target}
            answer = screen(request)
            for _ in range(3):
                if not answer["progress"]["running"]:
                    break
                wait_for_screen_rows(workspace, timeout=15)
                answer = screen(request)
            assert answer["progress"] == {
                "ready": count,
                "total": count,
                "running": False,
            }
    assert workspace._screen_plan is None
    assert workspace.project_view()["rows"] == opened

    for key in ("record_revision", "plan_revision"):
        target = next(item for item, _ in targets if key in item)
        with pytest.raises(WorkspaceError) as changed:
            workspace.screen_study(
                {**target, key: "stale", "selection": {"question": "placed"}}
            )
        assert (changed.value.code, changed.value.status) == ("record_changed", 409)


def test_studies_with_different_reports_finish_in_alternating_tabs(
    tmp_path, monkeypatch
):
    source = tmp_path / "model.yaml"
    source.write_text(STATIC.replace("study: {}\n", ""))
    plans = []
    for index, metrics in enumerate(
        (
            ["delivered"],
            ["delivered", "latency_stretch"],
            ["latency_stretch"],
            ["delivered"],
            ["latency_stretch"],
        )
    ):
        folder = tmp_path / f"tab-{index}"
        folder.mkdir()
        report = {
            "metrics": metrics,
            "placement": "placed",
            "axis": "capacity",
            "baseline": 1,
        }
        jobs = [
            ModelJob(
                f"row-{number}",
                source,
                folder / f"{number}.run.json",
                workers=1,
                coordinates={"capacity": number},
                **readings(report),
            )
            for number in (1, 2)
        ]
        plan = folder / "study.plan.json"
        write_plan(
            plan, publish_plan_with_identical_solves(jobs, report, monkeypatch).study
        )
        plans.append(str(plan.relative_to(tmp_path)))

    release = Event()
    monkeypatch.setattr(workspace_module, "study_reader_limit", lambda: 3)
    monkeypatch.setattr(workspace_module, "available_memory", lambda: 5 * 1024**3)
    with closing(open_workspace(tmp_path)) as workspace:
        read = workspace._read_screen_row

        def held(*args, **kwargs):
            assert release.wait(20)
            return read(*args, **kwargs)

        monkeypatch.setattr(workspace, "_read_screen_row", held)
        files = {
            item["name"]: item["id"] for item in workspace.result_files({})["files"]
        }
        requests = [{"plan": files[name]} for name in plans]
        try:
            for target in requests:
                assert workspace.screen_variants(target)["progress"] == {
                    "ready": 0,
                    "total": 2,
                    "running": True,
                }
            assert workspace._screen_rows_active == 3
        finally:
            release.set()
        wait_for_screen_rows(workspace, timeout=20)
        complete = {"ready": 2, "total": 2, "running": False}
        for target in requests:
            assert workspace.screen_variants(target)["progress"] == complete

        assert len(workspace._screen_reads) == len(requests)


def test_eviction_drops_queued_rows_and_ignores_a_finishing_read(
    three_records, monkeypatch
):
    workspace, paths, _ = three_records
    folder = paths["a"].parent
    original = folder / "study.plan.json"
    copies = [folder / f"{number}.plan.json" for number in range(3)]
    for copy in copies:
        copyfile(original, copy)

    monkeypatch.setattr(workspace, "_screen_row_limit", 1)
    monkeypatch.setattr(workspace_module, "_SCREEN_READ_GRACE", 0)
    monkeypatch.setattr(
        workspace_module,
        "_SCREEN_SUMMARY_BYTES",
        2 * workspace_module._SCREEN_STUDY_OVERHEAD,
    )
    # Charge just the fixed overhead here to exercise eviction independently of
    # the fixture's summaries.
    monkeypatch.setattr(workspace_module, "_screen_summary_size", lambda row: 0)
    release = Event()
    started = Event()
    read = workspace._read_screen_row
    called = []

    def held(entry, report, **kwargs):
        called.append(entry.name)
        started.set()
        assert release.wait(15)
        return read(entry, report, **kwargs)

    monkeypatch.setattr(workspace, "_read_screen_row", held)
    ids = {file["name"]: file["id"] for file in workspace.refresh_files({})["files"]}

    def ask(index):
        return workspace.screen_variants({"plan": ids[copies[index].name]})["progress"]

    try:
        assert ask(0) == {"ready": 0, "total": 3, "running": True}
        assert started.wait(5)
        first = next(iter(workspace._screen_reads.values()))
        assert len(first.pending) == 2
        assert ask(1)["running"]
        assert ask(2)["running"]
        assert not first.pending
        assert len(workspace._screen_reads) == 2
    finally:
        release.set()

    wait_for_screen_rows(workspace, timeout=15)
    assert not first.rows
    assert called == ["a", "a", "a", "b", "b", "c", "c"]
    complete = {"ready": 3, "total": 3, "running": False}
    assert ask(1) == ask(2) == complete
    ask(0)
    wait_for_screen_rows(workspace, timeout=15)
    assert ask(0) == complete


def test_polling_studies_finish_above_the_budget_then_release_cold_rows(
    three_records, monkeypatch
):
    workspace, paths, _ = three_records
    monkeypatch.setattr(workspace, "_screen_row_limit", 3)
    plan = paths["a"].parent / "study.plan.json"
    copies = [plan.with_name(f"polled-{number}.plan.json") for number in range(2)]
    for copy in copies:
        copyfile(plan, copy)
    ids = {file["name"]: file["id"] for file in workspace.refresh_files({})["files"]}
    clock = [workspace_module.monotonic() + 11]
    monkeypatch.setattr(workspace_module, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        workspace_module,
        "_SCREEN_SUMMARY_BYTES",
        workspace_module._SCREEN_STUDY_OVERHEAD,
    )
    release = Event()
    read = workspace._read_screen_row

    def held(entry, report):
        assert release.wait(20)
        return read(entry, report)

    monkeypatch.setattr(workspace, "_read_screen_row", held)
    requests = [{"plan": ids[file.name]} for file in copies]
    try:
        for request in requests * 3:
            assert workspace.screen_variants(request)["progress"]["running"]
            clock[0] += 3
        assert len(workspace._screen_reads) == 2
        assert not all(
            reading.pending == {} for reading in workspace._screen_reads.values()
        )
    finally:
        release.set()
    wait_for_screen_rows(workspace, timeout=20)
    for request in requests:
        assert workspace.screen_variants(request)["progress"] == {
            "ready": 3,
            "total": 3,
            "running": False,
        }
    clock[0] += 11
    assert workspace.screen_variants(requests[1])["progress"]["ready"] == 3
    assert len(workspace._screen_reads) == 1


def test_slow_comparison_protects_both_studies_until_after_the_answer(
    three_records, monkeypatch
):
    workspace, paths, _ = three_records
    plan = paths["a"].with_name("study.plan.json")
    other = plan.with_name("slow-beside.plan.json")
    copyfile(plan, other)
    ids = {file["name"]: file["id"] for file in workspace.refresh_files({})["files"]}
    clock = [workspace_module.monotonic() + 11]
    monkeypatch.setattr(workspace_module, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        workspace_module,
        "_SCREEN_SUMMARY_BYTES",
        workspace_module._SCREEN_STUDY_OVERHEAD,
    )
    inspect = workspace_module.inspect
    held_reads = {}

    def slow(operation, *args, **kwargs):
        if operation == "screen_view":
            with workspace._changed:
                held_reads.update(workspace._screen_reads)
                assert len(held_reads) == 2
                assert (
                    workspace._screen_read_bytes
                    > workspace_module._SCREEN_SUMMARY_BYTES
                )
                # Advance elapsed time inside the answer without sleeping.
                clock[0] += 12
                workspace._trim_screen_reads()
                assert workspace._screen_reads == held_reads
        return inspect(operation, *args, **kwargs)

    with monkeypatch.context() as during_answer:
        during_answer.setattr(workspace_module, "inspect", slow)
        workspace.screen_variants({"plan": ids[plan.name], "other": ids[other.name]})
    wait_for_screen_rows(workspace, timeout=20)

    with workspace._changed:
        clock[0] += 9.9
        workspace._trim_screen_reads()
        assert workspace._screen_reads == held_reads
        assert all(len(reading.rows) == 3 for reading in held_reads.values())
        clock[0] += 0.2
        workspace._trim_screen_reads()
        assert len(workspace._screen_reads) == 1


def test_screen_cache_trims_after_grace_without_another_request(
    three_records, monkeypatch
):
    workspace, paths, _ = three_records
    plan = paths["a"].with_name("study.plan.json")
    other = plan.with_name("timer-beside.plan.json")
    copyfile(plan, other)
    ids = {file["name"]: file["id"] for file in workspace.refresh_files({})["files"]}
    monkeypatch.setattr(workspace_module, "_SCREEN_READ_GRACE", 0.25)
    monkeypatch.setattr(
        workspace_module,
        "_SCREEN_SUMMARY_BYTES",
        workspace_module._SCREEN_STUDY_OVERHEAD,
    )
    trimmed = Event()
    trim = workspace._trim_screen_reads_after_grace

    def observe_timer():
        trim()
        with workspace._changed:
            if len(workspace._screen_reads) == 1:
                trimmed.set()

    monkeypatch.setattr(workspace, "_trim_screen_reads_after_grace", observe_timer)
    workspace.screen_variants({"plan": ids[plan.name], "other": ids[other.name]})
    assert trimmed.wait(5), "The timer did not release an expired study."


def test_opening_a_plan_can_start_with_all_row_readers_held(three_records, monkeypatch):
    workspace, paths, _ = three_records
    monkeypatch.setattr(workspace_module, "available_memory", lambda: 5 * 1024**3)
    workers = min(3, workspace._screen_row_limit)
    monkeypatch.setattr(workspace, "_screen_row_limit", workers)
    plan = paths["a"].parent / "study.plan.json"
    first = plan.with_name("held.plan.json")
    beside = plan.with_name("beside.plan.json")
    copyfile(plan, first)
    copyfile(plan, beside)
    ids = {file["name"]: file["id"] for file in workspace.refresh_files({})["files"]}
    release, plan_started = Event(), Event()
    started: Queue = Queue()
    receive = _inspection._receive_reply

    def held(*args, command=None, **kwargs):
        if command is not None:
            operation = pickle.loads(command[1])[0]
            if operation == "screen_summary":
                started.put(operation)
                assert release.wait(20)
            elif operation == "plan":
                plan_started.set()
        return receive(*args, command=command, **kwargs)

    monkeypatch.setattr(_inspection, "_receive_reply", held)
    workspace.screen_variants({"plan": ids[first.name]})
    plan_started.clear()
    with ThreadPoolExecutor(max_workers=1) as tasks:
        try:
            for _ in range(workers):
                assert started.get(timeout=8) == "screen_summary"
            opened = tasks.submit(workspace.open_file, {"id": ids[beside.name]})
            assert plan_started.wait(5)
        finally:
            release.set()
        assert opened.result(timeout=15)["record_revision"]
    wait_for_screen_rows(workspace, timeout=20)


@pytest.mark.parametrize(
    ("target", "revision"),
    [("record", "plan_revision"), ("plan", "record_revision")],
)
def test_named_study_rejects_the_other_file_kinds_revision(tmp_path, target, revision):
    with closing(open_workspace(tmp_path)) as workspace:
        for screen in (
            workspace.screen_study,
            workspace.screen_variants,
            workspace.screen_table,
        ):
            with pytest.raises(
                WorkspaceError, match="The revision must belong"
            ) as error:
                screen({target: "file", revision: "checked"})
            assert error.value.status == 400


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
        wait_for_screen_rows(workspace, timeout=30)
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

    batch = publish_plan_with_identical_solves(jobs, report, monkeypatch)
    assert all(batch[job.row].status == "completed" for job in jobs)
    plan = tmp_path / "batch.plan.json"
    write_plan(plan, batch.study)
    local_plan = outputs / plan.name
    copyfile(plan, local_plan)

    workspace = open_workspace(tmp_path)
    release = Event()
    read = workspace._read_screen_row

    def held(*args, **kwargs):
        assert release.wait(30)
        return read(*args, **kwargs)

    monkeypatch.setattr(workspace, "_read_screen_row", held)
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
        wait_for_screen_rows(workspace, timeout=30)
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
        wait_for_screen_rows(workspace, timeout=30)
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
        variants = workspace.screen_variants({})
        assert variants["run_status"] == {
            "completed": 16,
            "refused": 0,
            "timeout": 0,
            "failed": 0,
            "not_answered": 0,
            "missing": 1,
        }
        counts = {
            item["state"]: item["count"] for item in variants["records_unavailable"]
        }
        assert counts == {
            "Record missing": 1,
            "Unreadable record": 2,
            "Different record": 1,
        }
        (absent,) = [
            item
            for item in variants["records_unavailable"]
            if item["state"] == "Record missing"
        ]
        assert absent["message"] == reasons[missing.row]["message"]
    finally:
        release.set()
        workspace.close()


def test_record_notices_bound_details_and_keep_links_inside_project(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    recipe = project / "bad.recipe.yaml"
    external = tmp_path / "external.yaml"
    invalid = (
        "network:\n  nodes: {a: {}, b: {}}\n  links:\n"
        "    ab: {ends: [a, b], capacity: -1}\n"
    )
    steps = "recipe:\n  - add:\n      demands:\n        extra: {source: a, destination: b, rate: 1}\n"
    recipe.write_text(invalid + steps)
    external.write_text(invalid)
    report = {
        "metrics": ["delivered"],
        "placement": "placed",
        "axis": "design",
        "baseline": 0,
    }
    jobs = [
        ModelJob(
            f"row-{i:02}",
            external if i == 1 else {},
            project / f"row-{i:02}.run.json",
            recipe=() if i == 1 else recipe,
            workers=1,
            coordinates={"design": i},
            **readings(report),
        )
        for i in range(26)
    ]
    batch = run_jobs(jobs, report=report)
    empty = project / "empty.recipe.yaml"
    empty.write_text(invalid.replace("capacity: -1", "capacity: 1") + steps)
    empty_record = project / "empty.run.json"
    assert (
        run_jobs((ModelJob("empty", {}, empty_record, recipe=empty, workers=1),))[
            "empty"
        ].status
        == "completed"
    )
    assert all(batch[job.row].status == "refused" for job in jobs)
    plan = project / "batch.plan.json"
    write_plan(plan, batch.study)
    workspace = open_workspace(project)
    try:
        files = {item["name"]: item["id"] for item in workspace.project_view()["files"]}
        empty_notice = workspace.screen_record(
            {"id": files[empty_record.name], "view": "record_status"}
        )["notice"]
        assert empty_notice["no_questions"] and empty_notice["source"] == empty.name
        plan_id = files[plan.name]
        opened = workspace.open_file({"id": plan_id})
        request = {"plan_revision": opened["record_revision"]}
        if workspace.screen_variants(request)["progress"]["running"]:
            wait_for_screen_rows(workspace, timeout=30)
        single = {}
        for job, link in zip(jobs[:2], (recipe.name, None), strict=True):
            notice = workspace.screen_record(
                {"id": files[job.output.name], "view": "record_status"}
            )["notice"]
            assert notice["source"] is None
            (issue,) = notice["issues"]
            assert "capacity must be a nonnegative number" in issue["message"]
            (place,) = issue["places"]
            assert (place["file"], place["line"]) == (link, 4)
            single[job.row] = {"row": job.row, **notice}
        for answer in (
            workspace.screen_variants(request),
            workspace.screen_table(
                {**request, "plan": plan_id, "table": "runs", "selection": {}}
            ),
        ):
            notices = answer["record_notices"]
            assert notices["total"] == 26 and len(notices["rows"]) == 25
            listed = {row["row"]: row for row in notices["rows"]}
            assert {name: listed[name] for name in single} == single
    finally:
        workspace.close()


def test_two_tabs_reuse_readers_and_evict_the_least_recent(three_records):
    workspace, paths, requests = three_records
    # Interleave the requests from both Case pages before either gets its map.
    for name in ("a", "b"):
        request = {key: value for key, value in requests[name].items() if key != "at"}
        workspace.screen_record({**request, "view": "failure"})
    first, second = [session.reader for session in workspace._run_sessions.values()]
    for name in ("a", "b", "a"):
        assert "down" in workspace.screen_record(requests[name])
    assert [session.reader for session in workspace._run_sessions.values()] == [
        second,
        first,
    ]
    workspace.screen_record(requests["c"])
    assert len(workspace._run_sessions) == 2
    assert first.alive() and not second.alive()

    request = {key: value for key, value in requests["a"].items() if key != "at"}
    key = request["id"]
    revision = read_run(paths["a"]).content_sha256
    substitute = paths["a"].with_suffix(".substitute")
    copyfile(paths["b"], substitute)
    substitute.replace(paths["a"])
    with pytest.raises(WorkspaceError, match="records changed") as error:
        workspace.screen_record({**request, "view": "failure", "revision": revision})
    assert (error.value.status, error.value.code) == (409, "record_changed")
    reopened = workspace.open_file({"id": key})["record_revision"]
    assert reopened == read_run(paths["b"]).content_sha256
    failure = workspace.screen_record(
        {**request, "view": "failure", "revision": reopened}
    )
    assert failure["source"]["row"] == "b"
    assert not first.alive()
    assert len(workspace._run_sessions) == 2


def test_the_workspace_names_the_wrong_field_as_the_command_does(tmp_path):
    _, record, _ = publish_study(tmp_path)
    workspace = open_workspace(record)
    try:
        ready(workspace)
        for screen, request, message in WRONG:
            if screen == "case":
                continue
            with pytest.raises(WorkspaceError) as refused:
                getattr(workspace, f"screen_{screen}")(request)
            assert message in refused.value.message
            assert (refused.value.code, refused.value.status) == ("invalid", 400)
    finally:
        workspace.close()


def test_source_keeps_provenance_when_the_file_is_missing(tmp_path):
    source, record, run = publish_study(tmp_path)
    source.unlink()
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
        # The CLI reads the shared summary on disk. Workspace packs its copy.
        assert cold["_packed_questions"] and not cold["question_facts"]
        unpacked = _inspection._unpack_screen_questions(cold, compare=True)
        del unpacked["_packed_questions"]
        with monkeypatch.context() as command:
            command.setattr("netlab.run_record._decode_record", None)
            assert list(_screen_cache.record_summaries([record], {})) == [unpacked]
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
                    wait_for_screen_rows(workspace, timeout=60)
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
            wait_for_screen_rows(workspace, timeout=60)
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


def test_single_plan_resolves_only_checked_publications(three_records):
    _, paths, _ = three_records
    root = paths["a"].parent
    target = root / "study.plan.json"
    copyfile(paths["a"], root / "unlisted.run.json")
    copyfile(paths["a"], paths["c"])
    with closing(open_workspace(target)) as workspace:
        origin = workspace.project_view()
        assert [file["name"] for file in origin["inventory"]] == [target.name]
        assert workspace.resolve_related({"name": "unlisted.run.json"}) is None
        assert workspace.resolve_related({"name": paths["c"].name}) is None
        related = workspace.resolve_related({"name": paths["a"].name})
        assert related is not None
        files = {file["name"]: file["id"] for file in related["inventory"]}
        assert set(files) == {target.name, paths["a"].name}
        opened = workspace.open_file({"id": files[paths["a"].name]})
        assert opened["record_revision"] == read_run(paths["a"]).content_sha256
        copyfile(paths["b"], paths["a"])
        with pytest.raises(WorkspaceError, match="records changed"):
            workspace.open_file({"id": files[paths["a"].name]})


def test_single_plan_with_a_foreign_record_keeps_its_snapshot(three_records):
    _, paths, _ = three_records
    plan = paths["a"].with_name("study.plan.json")
    copyfile(paths["b"], paths["c"])

    def runs(workspace, **address):
        (file,) = workspace.project_view()["inventory"]
        opened = workspace.open_file({"id": file["id"]})
        request = {
            "plan": file["id"],
            "plan_revision": opened["record_revision"],
            "table": "runs",
            "selection": {},
            **address,
        }
        try:
            result = workspace.screen_table(request)
        except WorkspaceError as error:
            if error.code != "record-reading":
                raise
            assert error.status == 409
        else:
            if not result["progress"]["running"]:
                return result
        wait_for_screen_rows(workspace, timeout=30)
        return workspace.screen_table(request)

    with closing(open_workspace(plan)) as workspace:
        table = runs(workspace)
        assert [(row["row"], row["reason"]) for row in table["missing"]] == [
            ("c", "record-foreign")
        ]
        assert {row["row"] for row in table["rows"]} == {"a", "b"}

    with closing(open_workspace(plan)) as workspace:
        assert runs(workspace, snapshot=table["snapshot"]) == table

    with paths["c"].open("ab") as record:
        record.write(b"\n")
    with closing(open_workspace(plan)) as workspace:
        changed = runs(workspace)
        assert changed["missing"] == table["missing"]
        assert changed["snapshot"] != table["snapshot"]
        with pytest.raises(WorkspaceError, match="Records changed") as error:
            runs(workspace, snapshot=table["snapshot"])
        assert (error.value.status, error.value.code) == (409, "conflict")


def test_single_plan_cannot_read_records_outside_its_folder(three_records):
    _, paths, _ = three_records
    root = paths["a"].parent
    folder = root / "opened"
    folder.mkdir()
    plan = folder / "study.plan.json"
    (folder / paths["c"].name).symlink_to(paths["c"])
    locations = (f"../{paths['a'].name}", str(paths["b"]), paths["c"].name)
    document = loads((root / plan.name).read_bytes())
    for row, output in zip(document["rows"], locations, strict=True):
        row["job"].update(base=str(folder), output=output)
    plan.write_text(dumps(document))

    with closing(open_workspace(plan)) as workspace:
        table = workspace.screen_table({"table": "runs", "selection": {}})
        assert table["progress"] == {"ready": 0, "total": 3, "running": False}
        assert not table["rows"]
        assert {
            (row["row"], row["reason"], row["args"]["path"]) for row in table["missing"]
        } == {
            (name, "record-missing", str(folder / path.name))
            for name, path in paths.items()
        }
        for location in (*locations, paths["a"].name, paths["b"].name):
            assert workspace.resolve_related({"name": location}) is None
        assert [file["name"] for file in workspace.project_view()["inventory"]] == [
            plan.name
        ]


def test_single_record_resolves_its_unchanged_model(tmp_path):
    source, record, _ = publish_study(tmp_path)
    copyfile(source, tmp_path / "another.yaml")
    with closing(open_workspace(record)) as workspace:
        # A cold address can go directly to the model.
        assert workspace.resolve_related({"name": "another.yaml"}) is None
        related = workspace.resolve_related({"name": source.name})
        assert related is not None
        assert related["record_model"] == source.name
        files = {file["name"]: file["id"] for file in related["inventory"]}
        assert set(files) == {source.name, record.name}
        model = workspace.source({"id": files[source.name]})
        assert model["text"] == source.read_text()
        with pytest.raises(WorkspaceError, match="Open the project folder"):
            workspace.save(
                {
                    "id": files[source.name],
                    "revision": model["revision"],
                    "text": model["text"] + "# edit\n",
                    "check": False,
                }
            )
        source.write_text("network: {}\n")
        assert workspace.resolve_related({"name": source.name}) is None
