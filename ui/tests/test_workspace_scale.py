from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from json import dumps, loads
from threading import Event
from unittest.mock import Mock

import pytest

from netlab import read_run, run_jobs
from netlab.views import record_header
from netlab_ui import _inspection
from netlab_ui import workspace as service
from netlab_ui.errors import WorkspaceError
from netlab_ui.examples import make_example


def test_job_progress_delta_has_only_the_latest_state_of_each_changed_row(tmp_path):
    workspace = service.open_workspace(tmp_path)
    job = service._Job(
        {name: {"name": name, "id": name} for name in ("a", "b", "c")},
        str(tmp_path),
    )
    try:
        workspace._job = job
        assert [row["id"] for row in workspace.job_snapshot(job.id)["rows"]] == [
            "a",
            "b",
            "c",
        ]
        for name, state in [("a", "queued"), ("b", "queued"), ("a", "running")]:
            workspace._job_event(
                job, {}, "results", (0, 0), name, "solve", state, None, None, None
            )
        events = workspace.job_snapshot(job.id, after=0, changes=True)
        assert "rows" not in events
        assert [(row["id"], row["state"]) for row in events["changed_rows"]] == [
            ("b", "queued"),
            ("a", "running"),
        ]
        assert workspace.job_snapshot(job.id, after=3, changes=True) is None
        workspace.cancel(job.id)
        assert (
            workspace.job_snapshot(job.id, after=3, changes=True)["changed_rows"] == []
        )
        assert [row["id"] for row in workspace.job_snapshot(job.id)["rows"]] == [
            "a",
            "b",
            "c",
        ]
    finally:
        workspace.close()


def test_stopping_marks_rows_whose_worker_events_were_not_delivered(
    tmp_path, monkeypatch
):
    from netlab import ModelJob

    @contextmanager
    def cancelled(*args, **kwargs):
        yield iter(
            [
                ("event", ("published", None, "published", "completed", "sha", "rev")),
                ("event", ("started", "solve", "started", None, None, None)),
                ("event", ("queued", None, "queued", None, None, None)),
                ("cancelled", None),
            ]
        )

    monkeypatch.setattr(service, "run_batch", cancelled)
    workspace = service.open_workspace(tmp_path)
    names = ("published", "started", "queued", "pending")
    jobs = tuple(
        ModelJob(name, tmp_path / "model.yaml", tmp_path / "run.json") for name in names
    )
    try:
        with workspace._changed:
            initial = workspace._launch(jobs, {}, None, 30, None)
        workspace._thread.join(timeout=5)
        terminal = workspace.job_snapshot(initial["id"], after=3, changes=True)
        assert terminal["status"] == "cancelled"
        assert [(row["name"], row["state"]) for row in terminal["changed_rows"]] == [
            (name, "cancelled") for name in names[1:]
        ]
        complete = workspace.job_snapshot(initial["id"])["rows"][0]
        assert complete["state"] == "published" and complete["status"] == "completed"
    finally:
        workspace.close()


def test_draft_drawing_omits_wires_with_endpoints_outside_the_drawing(monkeypatch):
    from netlab_model import build_model, read_document

    from netlab._view_topology import _LIMITS
    from netlab_ui._drawing import drawing

    model = build_model(
        read_document(
            """
network:
  nodes: {A: {}, B: {}, C: {}}
  links:
    ab: {ends: [A, B], capacity: 1}
    bc: {ends: [B, C], capacity: 1}
""",
            name="network.yaml",
        )
    )
    monkeypatch.setitem(_LIMITS, "node", 2)
    result = drawing(model)

    assert [node["address"] for node in result["nodes"]] == ["A", "B"]
    assert [wire["identity"] for wire in result["wires"]] == [["ab", "A", "B"]]
    assert result["omitted"]["nodes"] == result["omitted"]["wires"] == 1
    assert (result["totals"]["nodes"], result["totals"]["links"]) == (3, 2)


def test_drawing_reply_limit_includes_the_whole_draft_answer(tmp_path, monkeypatch):
    source = tmp_path / "model.yaml"
    source.write_text("network: {nodes: {A: {}}}\n", encoding="utf-8")
    workspace = service.open_workspace(source)
    try:
        (entry,) = workspace.project_view()["files"]
        draft = workspace.source({"id": entry["id"]})
        request = {key: draft[key] for key in ("id", "revision", "text")}
        expected = workspace.preview_drawing(request)
        size = len(dumps({"value": expected}, separators=(",", ":")).encode())
        limit = size - 1
        assert len(dumps(expected["nodes"]).encode()) < limit

        real_inspect = service.inspect

        def inspect(operation, *values, **options):
            if operation != "drawing":
                return real_inspect(operation, *values, **options)
            assert options["seconds"] == service.BUILD_SECONDS + 5
            send = Mock()
            _inspection._send_result(
                send, lambda: _inspection._render(operation, values), limit
            )
            frame = send.send_bytes.call_args.args[0]
            assert len(frame) <= limit
            return _inspection._result(loads(frame), None)

        monkeypatch.setattr(service, "inspect", inspect)
        with pytest.raises(WorkspaceError) as error:
            workspace.preview_drawing(request)
        assert (error.value.code, error.value.status) == ("too_large", 413)
        limit = size
        assert workspace.preview_drawing(request) == expected
    finally:
        workspace.close()


@pytest.fixture
def saved_run(tmp_path):
    example = make_example("shared", tmp_path)
    job = example.jobs[0]
    run_jobs((job,), inputs=example.inputs, overwrite=False)
    return job.output


def case_request(workspace, index=1):
    (entry,) = [
        item for item in workspace.project_view()["inventory"] if item["kind"] == "run"
    ]
    return {
        "id": entry["id"],
        "view": "failure_moment",
        "question": "duct-cut",
        "study": 0,
        "case": index,
        "at": "after",
    }


@pytest.fixture
def readers(monkeypatch):
    opened = []

    class Reader:
        def __init__(self, *, closing, memory):
            self.memory = memory
            self.closed = False
            self.before_reply = None

        def open(self, artifact, *, source, cancel=None, expected=None):
            revision = artifact.read()
            if expected is not None and revision != expected:
                raise service._changed_run()
            self.run = read_run(artifact.path)
            opened.append(self)
            return {**record_header(self.run), "_file_sha256": revision}

        def case(self, options, *, cancel=None):
            if self.before_reply is not None:
                self.before_reply()
            return {"case": options["case"]}

        def close(self):
            self.closed = True

        def alive(self):
            return not self.closed

    monkeypatch.setattr(_inspection, "RunReader", Reader, raising=False)
    return opened


def test_reuses_reader_and_refuses_inflight_change(saved_run, readers):
    workspace = service.open_workspace(saved_run)
    try:
        (before,) = workspace.project_view()["rows"]
        cut = case_request(workspace)
        healthy = {**cut, "case": 0}
        assert workspace.screen_record(cut)["case"] == cut["case"]
        assert workspace.screen_record(healthy)["case"] == healthy["case"]
        (reader,) = readers
        assert reader.memory == service.PROCESS_MEMORY

        original = saved_run.read_bytes()
        reader.before_reply = lambda: saved_run.write_bytes(original + b"\n")
        with pytest.raises(WorkspaceError, match="The run record changed") as error:
            workspace.screen_record(cut)
        assert error.value.code == "conflict"
        assert str(saved_run) in error.value.message
        assert reader.closed

        (entry,) = workspace.project_view()["files"]
        (after,) = workspace.open_file({"id": entry["id"]})["rows"]
        assert after["id"] != before["id"]
        assert after["content_sha256"] == before["content_sha256"]
        assert len(readers) == 2
        cut = case_request(workspace)
        saved_run.unlink()
        with pytest.raises(WorkspaceError):
            workspace.screen_record(cut)
    finally:
        workspace.close()
    assert all(reader.closed for reader in readers)


def test_record_over_old_admission_limit_opens_in_worker(saved_run):
    with saved_run.open("ab") as file:
        block = b" " * (1024 * 1024)
        for _ in range(65):
            file.write(block)
    workspace = service.open_workspace(saved_run.parent)
    try:
        (entry,) = [
            item for item in workspace.project_view()["files"] if item["kind"] == "run"
        ]
        (row,) = workspace.open_file({"id": entry["id"]})["rows"]
        assert row["status"] == "completed"
    finally:
        workspace.close()


def test_reader_does_not_block_status_or_cancellation(saved_run, readers):
    workspace = service.open_workspace(saved_run)
    entered, release = Event(), Event()

    def hold_reply():
        entered.set()
        assert release.wait(25)

    try:
        selector = case_request(workspace)
        job = service._Job({}, str(saved_run.parent))
        workspace._job = job
        (reader,) = readers
        reader.before_reply = hold_reply
        with ThreadPoolExecutor(max_workers=2) as pool:
            view = pool.submit(workspace.screen_record, selector)
            try:
                assert entered.wait(25)
                progress = pool.submit(workspace.job_snapshot, job.id).result(25)
                assert progress is not None and progress["status"] == "running"
                assert (
                    pool.submit(workspace.cancel, job.id).result(25)["status"]
                    == "cancelling"
                )
                queued = pool.submit(workspace.screen_record, selector)
                assert not queued.done()
            finally:
                release.set()
            assert view.result(25)["case"] == selector["case"]
            assert queued.result(25)["case"] == selector["case"]
        assert job.stop.is_set()
    finally:
        workspace.close()


def test_case_queue_drops_abandoned_read_and_serves_remaining_cases(
    saved_run, readers, monkeypatch
):
    workspace = service.open_workspace(saved_run)
    queued, left = Event(), Event()
    is_abandoned = left.is_set
    wait = workspace._wait_for_case_reader

    def wait_for_case(inspection, abandoned):
        if abandoned is is_abandoned:
            queued.set()
        wait(inspection, abandoned)

    monkeypatch.setattr(workspace, "_wait_for_case_reader", wait_for_case)
    try:
        request = case_request(workspace)
        replacement = {**request, "case": 0}
        (reader,) = readers
        calls = []
        instrumented = reader.case

        def case(options, **kwargs):
            calls.append(options["case"])
            return instrumented(options, **kwargs)

        monkeypatch.setattr(reader, "case", case)
        with ThreadPoolExecutor(max_workers=2) as pool:
            with workspace._reading():
                previous = pool.submit(
                    workspace.screen_record, request, abandoned=is_abandoned
                )
                assert queued.wait(10)
                with workspace._changed:
                    assert len(workspace._waiting_cases) == 1
                left.set()
                latest = pool.submit(workspace.screen_record, replacement)
                with pytest.raises(WorkspaceError) as error:
                    previous.result(10)
                assert error.value.code == "cancelled"
                assert not latest.done()
                assert not calls
            assert latest.result(10)["case"] == replacement["case"]
        assert calls == [replacement["case"]]
        assert readers == [reader] and not reader.closed
    finally:
        workspace.close()


def test_abandoned_active_case_releases_the_next_request(
    saved_run, readers, monkeypatch
):
    workspace = service.open_workspace(saved_run)
    entered, release, queued, left = Event(), Event(), Event(), Event()
    wait = workspace._wait_for_case_reader

    def wait_for_case(inspection, abandoned):
        if abandoned is None:
            queued.set()
        wait(inspection, abandoned)

    def case(options, *, cancel):
        if options["case"] == 1:
            entered.set()
            assert release.wait(10)
        return {"case": options["case"]}

    try:
        request = case_request(workspace)
        monkeypatch.setattr(readers[0], "case", case)
        monkeypatch.setattr(workspace, "_wait_for_case_reader", wait_for_case)
        with ThreadPoolExecutor(max_workers=2) as pool:
            previous = pool.submit(
                workspace.screen_record, request, abandoned=left.is_set
            )
            try:
                assert entered.wait(10)
                left.set()
                current = pool.submit(workspace.screen_record, {**request, "case": 0})
                assert queued.wait(10)
                assert not current.done()
            finally:
                release.set()
            assert previous.result(10)["case"] == 1
            assert current.result(10)["case"] == 0
        assert len(readers) == 1 and not readers[0].closed
    finally:
        workspace.close()


def test_close_releases_queued_case_before_the_active_reader(
    saved_run, readers, monkeypatch
):
    workspace = service.open_workspace(saved_run)
    queued = Event()
    wait = workspace._wait_for_case_reader

    def wait_for_case(*args):
        queued.set()
        wait(*args)

    monkeypatch.setattr(workspace, "_wait_for_case_reader", wait_for_case)
    try:
        request = case_request(workspace)
        with ThreadPoolExecutor(max_workers=2) as pool:
            with workspace._reading():
                pending = pool.submit(workspace.screen_record, request)
                assert queued.wait(10)
                closing = pool.submit(workspace.close)
                with pytest.raises(WorkspaceError) as error:
                    pending.result(10)
                assert error.value.code == "busy"
                assert not closing.done()
            closing.result(10)
        (reader,) = readers
        assert reader.closed
    finally:
        workspace.close()


def test_queued_case_refuses_a_replaced_record(saved_run, readers, monkeypatch):
    workspace = service.open_workspace(saved_run)
    queued = Event()
    wait = workspace._wait_for_case_reader

    def wait_for_case(*args):
        queued.set()
        wait(*args)

    monkeypatch.setattr(workspace, "_wait_for_case_reader", wait_for_case)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            with workspace._reading():
                pending = pool.submit(workspace.screen_record, case_request(workspace))
                assert queued.wait(10)
                saved_run.write_bytes(saved_run.read_bytes() + b"\n")
            with pytest.raises(WorkspaceError) as error:
                pending.result(10)
            assert (error.value.code, error.value.status) == ("conflict", 409)
    finally:
        workspace.close()


def test_cancelled_record_open_keeps_the_open_records(saved_run, readers, monkeypatch):
    other = saved_run.with_name("other.run.json")
    other.write_bytes(saved_run.read_bytes())
    workspace = service.open_workspace(saved_run.parent)
    try:
        project = workspace.project_view()
        ids = {file["name"]: file["id"] for file in project["files"]}
        rows = workspace.open_file({"id": ids[other.name]})["rows"]
        request = {"id": ids[saved_run.name], "operation": "early"}

        warm_reader = readers[-1]
        workspace.cancel_inspection({"id": "early"})
        with pytest.raises(WorkspaceError) as error:
            workspace.open_file(request)
        assert error.value.code == "cancelled"
        assert readers == [warm_reader] and not warm_reader.closed
        assert workspace.project_view()["rows"] == rows

        reader_open = type(warm_reader).open

        def cancel_before_reply(reader, *args, **kwargs):
            result = reader_open(reader, *args, **kwargs)
            workspace.cancel_inspection({"id": "late"})
            return result

        monkeypatch.setattr(type(warm_reader), "open", cancel_before_reply)
        with pytest.raises(WorkspaceError) as error:
            workspace.open_file({**request, "operation": "late"})
        assert error.value.code == "cancelled"
        assert workspace.project_view()["rows"] == rows
    finally:
        workspace.close()


@pytest.mark.parametrize("phase", ["revisions", "drawing"])
def test_cancel_active_preview_releases_reader_before_ack(tmp_path, monkeypatch, phase):
    model = "network: {nodes: {A: {}}}\n"
    old = tmp_path / "old.yaml"
    new = tmp_path / "new.yaml"
    old.write_text(model, encoding="utf-8")
    new.write_text(model.replace("A", "B"), encoding="utf-8")
    workspace = service.open_workspace(tmp_path)
    entered, cancelled, release = Event(), Event(), Event()
    original_inspect = service.inspect

    def inspect(operation, *values, cancel=None, **options):
        if operation != phase:
            return original_inspect(operation, *values, cancel=cancel, **options)
        assert cancel is not None
        entered.set()
        assert cancel.wait(25)
        cancelled.set()
        assert release.wait(25)
        service._check_cancelled(cancel)

    try:
        ids = {file["name"]: file["id"] for file in workspace.project_view()["files"]}
        old_source = workspace.source({"id": ids[old.name]})
        draft = {key: old_source[key] for key in ("id", "text", "revision")}
        key = "preview-in-flight"
        workspace.cancel_inspection({"id": key, "running_only": True})
        monkeypatch.setattr(service, "inspect", inspect)
        with ThreadPoolExecutor(max_workers=2) as pool:
            preview = pool.submit(workspace.preview_drawing, draft, inspection=key)
            try:
                assert entered.wait(25)
                acknowledgement = pool.submit(
                    workspace.cancel_inspection, {"id": key, "running_only": True}
                )
                assert cancelled.wait(25)
                assert not acknowledgement.done()
            finally:
                release.set()
            assert acknowledgement.result(25) == {}
            assert workspace.source({"id": ids[new.name]})["text"] == new.read_text()
            with pytest.raises(WorkspaceError) as error:
                preview.result(25)
            assert error.value.code == "cancelled"
    finally:
        workspace.close()


def test_record_open_stops_a_saved_model_check_from_another_page(
    saved_run, monkeypatch
):
    workspace = service.open_workspace(saved_run.parent)
    entered = Event()
    cancelled = Event()
    release = Event()
    original_inspect = service.inspect

    def inspect(operation, *values, cancel=None, **options):
        if operation != "check_file":
            return original_inspect(operation, *values, cancel=cancel, **options)
        assert cancel is not None
        entered.set()
        assert cancel.wait(10)
        cancelled.set()
        assert release.wait(10)
        service._check_cancelled(cancel)

    monkeypatch.setattr(service, "inspect", inspect)
    monkeypatch.setattr(service, "_BACKGROUND_GRACE", 0)
    try:
        entries = workspace.project_view()["files"]
        model = next(entry for entry in entries if entry["kind"] == "model")
        record = next(entry for entry in entries if entry["name"] == saved_run.name)
        request = workspace.input_revision({"id": model["id"]})
        with ThreadPoolExecutor(max_workers=2) as pool:
            check = pool.submit(workspace.preview_file, {**request, "background": True})
            try:
                assert entered.wait(10)
                opening = pool.submit(workspace.open_file, {"id": record["id"]})
                assert cancelled.wait(10)
                assert not opening.done()
            finally:
                release.set()
            with pytest.raises(WorkspaceError) as error:
                check.result(10)
            assert error.value.code == "cancelled"
            opened = opening.result(10)
            assert opened["record_revision"] == read_run(saved_run).content_sha256
    finally:
        workspace.close()


def test_oversized_reply_is_not_a_record_revision_conflict(saved_run, readers):
    workspace = service.open_workspace(saved_run)
    try:
        request = case_request(workspace)
        (reader,) = readers

        def oversized_reply():
            raise WorkspaceError(
                "The reply is too large.", code="too_large", status=413
            )

        reader.before_reply = oversized_reply
        with pytest.raises(WorkspaceError, match="The reply is too large") as error:
            workspace.screen_record(request)
        assert error.value.status == 413
        assert reader.closed
    finally:
        workspace.close()


def test_start_retires_reader_of_revoked_rows(saved_run, readers):
    workspace = service.open_workspace(saved_run.parent)
    try:
        files = {item["name"]: item["id"] for item in workspace.project_view()["files"]}
        workspace.open_file({"id": files[saved_run.name]})
        (reader,) = readers
        selected = workspace.source({"id": files["shared.yaml"]})
        job = workspace.start(
            {"model": {"id": selected["id"], "revision": selected["revision"]}}
        )
        assert reader.closed
        assert workspace.project_view()["rows"] == []
        for _ in range(200):
            if job["status"] in {"completed", "failed", "cancelled"}:
                break
            job = (
                workspace.job_snapshot(job["id"], after=job["revision"], timeout=1)
                or job
            )
        assert job["status"] == "completed", job
    finally:
        workspace.close()


def test_failed_start_respects_the_row_limit_after_an_explicit_open(
    saved_run, monkeypatch
):
    other = saved_run.with_name("another.run.json")
    other.write_bytes(saved_run.read_bytes())
    begun, release = Event(), Event()

    @contextmanager
    def failed(*args, **kwargs):
        begun.set()
        assert release.wait(25)
        yield iter([("failed", "test: no publication")])

    monkeypatch.setattr(service, "MAX_OPENED_ROWS", 1)
    monkeypatch.setattr(service, "run_batch", failed)
    workspace = service.open_workspace(saved_run.parent)
    try:
        files = {item["name"]: item["id"] for item in workspace.project_view()["files"]}
        workspace.open_file({"id": files[saved_run.name]})
        source = workspace.source({"id": files["shared.yaml"]})
        job = workspace.start(
            {"model": {"id": source["id"], "revision": source["revision"]}}
        )
        try:
            assert begun.wait(25)
            assert workspace.project_view()["rows"] == []
            (selected,) = workspace.open_file({"id": files[other.name]})["rows"]
        finally:
            release.set()
        finished = workspace.job_snapshot(job["id"], after=job["revision"], timeout=25)
        assert finished and finished["status"] == "failed"
        assert workspace.project_view()["rows"] == [selected]
    finally:
        workspace.close()


def test_start_revokes_a_pending_cold_open(saved_run, monkeypatch):
    begun, release = Event(), Event()

    class PendingReader:
        def __init__(self, *, closing, memory):
            assert memory == service.PROCESS_MEMORY

        def open(self, artifact, *, source, cancel=None, expected=None):
            run = read_run(artifact.path)
            begun.set()
            assert release.wait(25)
            return {**record_header(run), "_file_sha256": artifact.read()}

        def close(self):
            assert workspace.project_view()["job"] is not None
            release.set()

    monkeypatch.setattr(_inspection, "RunReader", PendingReader, raising=False)
    workspace = service.open_workspace(saved_run.parent)
    try:
        files = {item["name"]: item["id"] for item in workspace.project_view()["files"]}
        selected = workspace.source({"id": files["shared.yaml"]})
        with ThreadPoolExecutor(max_workers=1) as pool:
            opening = pool.submit(workspace.open_file, {"id": files[saved_run.name]})
            try:
                assert begun.wait(25)
                workspace.start(
                    {"model": {"id": selected["id"], "revision": selected["revision"]}}
                )
                assert release.is_set()
                with pytest.raises(WorkspaceError, match="Unknown row"):
                    opening.result(25)
            finally:
                release.set()
        assert workspace.project_view()["rows"] == []
    finally:
        workspace.close()
