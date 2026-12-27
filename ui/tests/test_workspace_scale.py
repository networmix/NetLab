from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from json import dumps, loads
from threading import Event
from unittest.mock import Mock

import pytest

from netlab import read_run, run_jobs
from netlab_ui import _inspection
from netlab_ui import workspace as service
from netlab_ui.errors import WorkspaceError
from netlab_ui.examples import make_example


def test_preview_neighborhood_keeps_full_fabric_counts(tmp_path):
    source = tmp_path / "fabric.yaml"
    source.write_text(
        """\
units: {rate: Gb/s, resolution: 1}
network:
  nodes:
    leaf: {count: 1024}
    spine: {count: 32}
  links:
    fabric: {ends: [leaf, spine], capacity: 100, metric: 1}
domains:
  fabric: {nodes: '**', forwarding: {routing: shortest_paths, admission: none}}
demands:
  replication: {source: 'leaf[1]', destination: 'leaf[1024]', rate: 80}
failures:
  spine-cut: {nodes: 'spine[1]'}
questions:
  replication: {type: placement, demands: replication, failures: spine-cut, max_loss: 0}
""",
        encoding="utf-8",
    )
    workspace = service.open_workspace(source)
    try:
        (entry,) = workspace.project_view()["files"]
        draft = workspace.source({"id": entry["id"]})
        reply = workspace.preview(
            {key: draft[key] for key in ("id", "revision", "text")}
        )
        assert reply["navigation"]["mode"] == "neighborhood"
        assert reply["navigation"]["focus"] == {"kind": "node", "id": "leaf[1]"}
        counts = {"physical": 0, "nodes": 1056, "wires": 32768, "demands": 1}
        assert reply["navigation"]["counts"] == counts
        view = reply["topology"]
        assert reply["navigation"]["omitted"] == {
            kind: total - len(view[kind]) for kind, total in counts.items()
        }
        assert len(view["physical"]) == 0
        assert 0 < len(view["nodes"]) <= 18
        assert 0 < len(view["wires"]) <= 24
        assert len(view["demands"]) == 1
        assert view["effects"] is None
        assert all(
            direction["delay_status"] == "deferred"
            for wire in view["wires"]
            for direction in wire["directions"]
        )
        wire = next(
            location
            for location in reply["locations"]
            if location["ref"]["kind"] == "wire"
        )
        assert wire["declaration"]["status"] == "shared"
        assert wire["fields"]["via"] == {"status": "unknown", "places": []}
        assert (
            len(
                dumps({"value": reply}, separators=(",", ":"), allow_nan=False).encode()
            )
            <= _inspection.MAX_VIEW_BYTES
        )
        assert workspace.project_view()["job"] is None
    finally:
        workspace.close()


def test_preview_reply_limit_includes_locations_and_provenance(tmp_path, monkeypatch):
    source = tmp_path / "model.yaml"
    source.write_text("network: {nodes: {A: {}}}\n", encoding="utf-8")
    workspace = service.open_workspace(source)
    try:
        (entry,) = workspace.project_view()["files"]
        draft = workspace.source({"id": entry["id"]})
        request = {key: draft[key] for key in ("id", "revision", "text")}
        expected = workspace.preview(request)
        size = len(dumps({"value": expected}, separators=(",", ":")).encode())
        limit = size - 1
        assert len(dumps(expected["topology"]).encode()) < limit

        real_inspect = service.inspect

        def inspect(operation, *values, **options):
            if operation != "preview":
                return real_inspect(operation, *values, **options)
            assert options["seconds"] == 15
            send = Mock()
            _inspection._send_result(
                send, lambda: _inspection._render(operation, values), limit
            )
            frame = send.send_bytes.call_args.args[0]
            assert len(frame) <= limit
            return _inspection._result(loads(frame), None)

        monkeypatch.setattr(service, "inspect", inspect)
        with pytest.raises(WorkspaceError) as error:
            workspace.preview(request)
        assert (error.value.code, error.value.status) == ("too_large", 413)
        limit = size
        assert workspace.preview(request) == expected
    finally:
        workspace.close()


@pytest.fixture
def saved_run(tmp_path):
    example = make_example("shared", tmp_path)
    job = example.jobs[0]
    run_jobs((job,), inputs=example.inputs, overwrite=False)
    return job.output


def opened_row(run):
    return {name: getattr(run, name) for name in ("row", "status", "content_sha256")}


def case_request(workspace, index=1):
    """Read the records of the open study and name one of its cases."""
    request = {"selection": {"question": "duct-cut"}}
    reply = workspace.screen_study(request)
    while reply["progress"]["running"]:
        workspace._screen_reader.join(timeout=15)
        reply = workspace.screen_study(request)
    ref = {"question": "duct-cut", "study_index": 0, "case_index": index}
    (row,) = workspace.project_view()["rows"]
    return {
        "snapshot": reply["snapshot"],
        "ref": {**ref, "record_revision": row["content_sha256"]},
    }


@pytest.fixture
def readers(monkeypatch):
    opened = []

    class Reader:
        def __init__(self, *, closing):
            self.closed = False
            self.before_reply = None

        def open(self, artifact, *, source, cancel=None, expected=None):
            revision = artifact.read()
            if expected is not None and revision != expected:
                raise service._changed_run()
            self.run = read_run(artifact.path)
            opened.append(self)
            return {**opened_row(self.run), "_file_sha256": revision}

        def case(self, options):
            if self.before_reply is not None:
                self.before_reply()
            return {"ref": options["ref"]}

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
        healthy = {**cut, "ref": {**cut["ref"], "case_index": 0}}
        assert workspace.screen_case(cut)["ref"] == cut["ref"]
        assert workspace.screen_case(healthy)["ref"] == healthy["ref"]
        (reader,) = readers

        original = saved_run.read_bytes()
        reader.before_reply = lambda: saved_run.write_bytes(original + b"\n")
        with pytest.raises(WorkspaceError, match="The run record changed") as error:
            workspace.screen_case(cut)
        assert error.value.code == "conflict"
        assert str(saved_run) in error.value.message
        assert reader.closed
        with pytest.raises(WorkspaceError) as error:
            workspace.screen_case(cut)
        assert (error.value.code, error.value.status) == ("conflict", 409)
        assert readers == [reader]

        (entry,) = workspace.project_view()["files"]
        (after,) = workspace.open_file({"id": entry["id"]})["rows"]
        assert after["id"] != before["id"]
        assert after["content_sha256"] == before["content_sha256"]
        assert len(readers) == 2
        cut = case_request(workspace)
        saved_run.unlink()
        with pytest.raises(WorkspaceError):
            workspace.screen_case(cut)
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
            view = pool.submit(workspace.screen_case, selector)
            try:
                assert entered.wait(25)
                progress = pool.submit(workspace.job_snapshot, job.id).result(25)
                assert progress is not None and progress["status"] == "running"
                assert (
                    pool.submit(workspace.cancel, job.id).result(25)["status"]
                    == "cancelling"
                )
                queued = pool.submit(workspace.screen_case, selector)
                assert not queued.done()
            finally:
                release.set()
            assert view.result(25)["ref"] == selector["ref"]
            assert queued.result(25)["ref"] == selector["ref"]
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
        replacement = {**request, "ref": {**request["ref"], "case_index": 0}}
        (reader,) = readers
        calls = []
        instrumented = reader.case

        def case(options, **kwargs):
            calls.append(options["ref"])
            return instrumented(options, **kwargs)

        monkeypatch.setattr(reader, "case", case)
        with ThreadPoolExecutor(max_workers=2) as pool:
            with workspace._reading():
                previous = pool.submit(
                    workspace.screen_case, request, abandoned=is_abandoned
                )
                assert queued.wait(10)
                with workspace._changed:
                    assert len(workspace._waiting_cases) == 1
                left.set()
                latest = pool.submit(workspace.screen_case, replacement)
                with pytest.raises(WorkspaceError) as error:
                    previous.result(10)
                assert error.value.code == "cancelled"
                assert not latest.done()
                assert not calls
            assert latest.result(10)["ref"] == replacement["ref"]
        assert calls == [replacement["ref"]]
        assert readers == [reader] and not reader.closed
    finally:
        workspace.close()


def test_abandoned_active_case_keeps_the_reader_and_its_drawing(
    saved_run, readers, monkeypatch
):
    workspace = service.open_workspace(saved_run)
    entered, release, queued, left = Event(), Event(), Event(), Event()
    is_abandoned = left.is_set
    calls = []

    def case(options):
        calls.append((options["ref"], options["map"]))
        if len(calls) == 1:
            entered.set()
            assert release.wait(10)
        reply = {"ref": options["ref"]}
        if options["map"]:
            reply["map"] = {"sites": []}
        return reply

    wait = workspace._wait_for_case_reader

    def wait_for_case(inspection, abandoned):
        if abandoned is not is_abandoned:
            queued.set()
        wait(inspection, abandoned)

    try:
        request = {**case_request(workspace), "map": True}
        (reader,) = readers
        monkeypatch.setattr(reader, "case", case)
        monkeypatch.setattr(workspace, "_wait_for_case_reader", wait_for_case)
        with ThreadPoolExecutor(max_workers=2) as pool:
            previous = pool.submit(
                workspace.screen_case, request, abandoned=is_abandoned
            )
            try:
                assert entered.wait(10)
                left.set()
                facts = pool.submit(workspace.screen_case, {**request, "map": False})
                assert queued.wait(10)
                assert not facts.done()
                assert readers == [reader] and not reader.closed
            finally:
                release.set()
            previous.result(10)
            facts.result(10)
        assert workspace.screen_case(request)["map"] == {"sites": []}
        assert calls == [(request["ref"], True), (request["ref"], False)]
        other = {**request, "ref": {**request["ref"], "case_index": 0}}
        assert workspace.screen_case(other)["ref"] == other["ref"]
        assert calls[-1] == (other["ref"], True)
        assert readers == [reader] and not reader.closed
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
                pending = pool.submit(workspace.screen_case, request)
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


def test_queued_case_rechecks_snapshot_after_start(saved_run, readers, monkeypatch):
    workspace = service.open_workspace(saved_run.parent)
    queued = Event()
    wait = workspace._wait_for_case_reader

    def wait_for_case(*args):
        queued.set()
        wait(*args)

    monkeypatch.setattr(workspace, "_wait_for_case_reader", wait_for_case)
    try:
        files = {item["name"]: item["id"] for item in workspace.project_view()["files"]}
        source = workspace.source({"id": files["shared.yaml"]})
        workspace.open_file({"id": files[saved_run.name]})
        request = case_request(workspace)
        with ThreadPoolExecutor(max_workers=1) as pool:
            with workspace._reading():
                pending = pool.submit(workspace.screen_case, request)
                assert queued.wait(10)
                job = workspace.start(
                    {
                        "rows": [
                            {
                                "id": source["id"],
                                "revision": source["revision"],
                                "name": "new",
                            }
                        ],
                    }
                )
                assert job["status"] == "running"
            with pytest.raises(WorkspaceError) as error:
                pending.result(10)
            assert error.value.code == "conflict"
        (reader,) = readers
        assert reader.closed
    finally:
        workspace.close()


@pytest.mark.parametrize("pinned", [False, True])
def test_queued_case_rechecks_open_record_set(saved_run, readers, monkeypatch, pinned):
    second = saved_run.parent / "second"
    second.mkdir()
    example = make_example("shared", second)
    other = replace(
        example.jobs[0], row="other", output=saved_run.with_name("other.run.json")
    )
    run_jobs((other,), inputs=example.inputs)
    workspace = service.open_workspace(saved_run.parent)
    opening, queued, release = Event(), Event(), Event()
    read_record = _inspection.RunReader.open
    wait_for_case = workspace._wait_for_case_reader

    def open_record(reader, artifact, **options):
        record = read_record(reader, artifact, **options)
        if artifact.path == other.output:
            opening.set()
            assert release.wait(10)
        return record

    def wait(*args):
        queued.set()
        wait_for_case(*args)

    monkeypatch.setattr(_inspection.RunReader, "open", open_record)
    monkeypatch.setattr(workspace, "_wait_for_case_reader", wait)
    try:
        files = {item["name"]: item["id"] for item in workspace.project_view()["files"]}
        workspace.open_file({"id": files[saved_run.name]})
        request = case_request(workspace)
        if not pinned:
            request.pop("snapshot")
        with ThreadPoolExecutor(max_workers=2) as pool:
            opened = pool.submit(workspace.open_file, {"id": files[other.output.name]})
            try:
                assert opening.wait(10)
                pending = pool.submit(workspace.screen_case, request)
                assert queued.wait(10)
            finally:
                release.set()
            assert len(opened.result(10)["rows"]) == 2
            if pinned:
                with pytest.raises(WorkspaceError) as error:
                    pending.result(10)
                assert error.value.code == "conflict"
            else:
                reply = pending.result(10)
                assert reply["ref"] == request["ref"]
                assert reply["progress"]["total"] == 2
                assert len(workspace._screen_current.expected) == 2
    finally:
        workspace.close()


@pytest.mark.parametrize("pinned", [False, True])
@pytest.mark.parametrize("phase", ["queued", "rendering"])
def test_case_observes_completion_of_same_job(
    saved_run, readers, monkeypatch, pinned, phase
):
    workspace = service.open_workspace(saved_run)
    blocked, release = Event(), Event()
    try:
        request = case_request(workspace)
        (row,) = workspace.project_view()["rows"]
        with workspace._changed, workspace._progress:
            job = service._Job({row["name"]: row}, str(saved_run.parent))
            workspace._job = job
            workspace._screen_opened = False
        before = workspace.screen_study({"selection": {"question": "duct-cut"}})
        assert before["progress"]["running"]
        assert before["snapshot"] == request["snapshot"]
        if not pinned:
            request.pop("snapshot")
        if phase == "queued":
            original = workspace._wait_for_case_reader

            def wait(*args):
                blocked.set()
                original(*args)

            monkeypatch.setattr(workspace, "_wait_for_case_reader", wait)
        else:

            def render():
                blocked.set()
                assert release.wait(15)

            readers[-1].before_reply = render

        @contextmanager
        def block_reader():
            if phase == "queued":
                with workspace._reading():
                    yield
            else:
                yield

        with ThreadPoolExecutor(max_workers=1) as pool:
            with block_reader():
                pending = pool.submit(workspace.screen_case, request)
                try:
                    assert blocked.wait(15)
                    with workspace._changed, workspace._progress:
                        job.status = "completed"
                    latest = workspace.screen_study(
                        {"selection": {"question": "duct-cut"}}
                    )
                    assert latest["snapshot"] == before["snapshot"]
                    assert not latest["progress"]["running"]
                finally:
                    release.set()
            if pinned:
                with pytest.raises(WorkspaceError) as error:
                    pending.result(15)
                assert (error.value.code, error.value.status) == ("conflict", 409)
            else:
                assert pending.result(15)["progress"] == latest["progress"]
            assert workspace._screen_current.progress == latest["progress"]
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


@pytest.mark.parametrize("phase", ["revisions", "preview"])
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
            preview = pool.submit(workspace.preview, draft, inspection=key)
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
            workspace.screen_case(request)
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
            {
                "rows": [
                    {
                        "id": selected["id"],
                        "revision": selected["revision"],
                        "name": "new",
                    }
                ],
            }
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

    monkeypatch.setattr(service, "MAX_ROWS", 1)
    monkeypatch.setattr(service, "run_batch", failed)
    workspace = service.open_workspace(saved_run.parent)
    try:
        files = {item["name"]: item["id"] for item in workspace.project_view()["files"]}
        workspace.open_file({"id": files[saved_run.name]})
        source = workspace.source({"id": files["shared.yaml"]})
        job = workspace.start(
            {
                "rows": [
                    {"id": source["id"], "revision": source["revision"], "name": "new"}
                ]
            }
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
        def __init__(self, *, closing):
            pass

        def open(self, artifact, *, source, cancel=None, expected=None):
            run = read_run(artifact.path)
            begun.set()
            assert release.wait(25)
            return {**opened_row(run), "_file_sha256": artifact.read()}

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
                    {
                        "rows": [
                            {
                                "id": selected["id"],
                                "revision": selected["revision"],
                                "name": "new",
                            }
                        ],
                    }
                )
                assert release.is_set()
                with pytest.raises(WorkspaceError, match="Unknown row"):
                    opening.result(25)
            finally:
                release.set()
        assert workspace.project_view()["rows"] == []
    finally:
        workspace.close()
