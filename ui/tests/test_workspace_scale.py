from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from json import dumps, loads
from threading import Event
from unittest.mock import Mock

import pytest

from netlab import read_run, run_jobs, write_plan
from netlab.views import case_view, run_view
from netlab_ui import _inspection, _project_files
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

        def inspect(operation, *values, closing):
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


@pytest.fixture
def readers(monkeypatch):
    opened = []

    class Reader:
        def __init__(self, *, closing):
            self.closed = False
            self.before_reply = None

        def open(self, staged_path, *, source):
            self.run = read_run(staged_path)
            opened.append(self)
            return run_view(self.run)

        def view(self, operation, question, index, options):
            assert operation == "case"
            assert options == {"focus": None, "resolve_delay": False}
            result = case_view(self.run[question], index)
            if self.before_reply is not None:
                self.before_reply()
            return result

        def close(self):
            self.closed = True

    monkeypatch.setattr(_inspection, "RunReader", Reader, raising=False)
    return opened


def test_reuses_reader_and_refuses_inflight_change(saved_run, readers):
    workspace = service.open_workspace(saved_run)
    try:
        (before,) = workspace.project_view()["rows"]
        row_id = before["id"]
        selector = {"row_id": row_id, "question": "duct-cut", "case_index": 1}
        cut = workspace.case_view(selector)
        assert cut["ref"]["offset"] == 1
        assert cut["demands"]["value"][0]["delivered"]["exact"] == "0/1"
        assert workspace.case_view({**selector, "case_index": 0})["ref"]["offset"] == 0
        (reader,) = readers

        original = saved_run.read_bytes()
        reader.before_reply = lambda: saved_run.write_bytes(original + b"\n")
        with pytest.raises(WorkspaceError, match="The run record changed") as error:
            workspace.case_view(selector)
        assert error.value.code == "conflict"
        assert reader.closed
        with pytest.raises(WorkspaceError, match="The run record changed"):
            workspace.case_view(selector)
        assert readers == [reader]

        (entry,) = workspace.project_view()["files"]
        reopened = workspace.open_file({"id": entry["id"]})
        assert reopened["selection"]["row_id"] != row_id
        (after,) = reopened["rows"]
        assert after["record_revision"] != before["record_revision"]
        assert after["content_sha256"] == before["content_sha256"]
        assert len(readers) == 2
        saved_run.unlink()
        with pytest.raises(WorkspaceError) as error:
            workspace.case_view({**selector, "row_id": reopened["selection"]["row_id"]})
        assert error.value.code == "not_found"
        assert readers[-1].closed
    finally:
        workspace.close()
    assert all(reader.closed for reader in readers)


def test_larger_byte_limit_applies_only_to_run_viewer(saved_run, readers, monkeypatch):
    size = saved_run.stat().st_size
    monkeypatch.setattr(service, "MAX_ARTIFACT", size - 1)
    monkeypatch.setattr(_project_files, "MAX_VIEW_RECORD", size)
    plan = saved_run.with_name("plan.json")
    plan.write_bytes(b" " * size)
    second = saved_run.with_name("other.run.json")
    second.write_bytes(saved_run.read_bytes())
    workspace = service.open_workspace(saved_run.parent)
    try:
        files = {item["name"]: item["id"] for item in workspace.project_view()["files"]}
        first_open = workspace.open_file({"id": files[saved_run.name]})
        assert len(readers) == 1

        workspace.open_file({"id": files[second.name]})
        first, current = readers
        assert first.closed and not current.closed
        with pytest.raises(WorkspaceError) as error:
            workspace.open_file({"id": files[plan.name]})
        assert error.value.status == 413
        assert current.closed

        with saved_run.open("ab") as file:
            file.write(b"\n")
        with pytest.raises(WorkspaceError) as error:
            workspace.row_view(first_open["selection"]["row_id"])
        assert error.value.code == "conflict"
        with pytest.raises(WorkspaceError) as error:
            workspace.open_file({"id": files[saved_run.name]})
        assert error.value.status == 413
        assert len(readers) == 2
    finally:
        workspace.close()


def test_case_and_object_pages_forward_only_bounded_typed_selectors(
    tmp_path, monkeypatch
):
    workspace = service.open_workspace(tmp_path)
    try:
        dispatch = Mock(return_value={"items": []})
        monkeypatch.setattr(workspace, "_view_run", dispatch)
        base = {"row_id": "row", "question": "placed"}
        assert workspace.cases_view({**base, "offset": 19900}) == {"items": []}
        dispatch.assert_called_once_with(
            "row", "cases", "placed", {"offset": 19900, "limit": 32}
        )

        focus = {"kind": "wire", "id": ["wan", "a", "b"]}
        workspace.case_view(
            {**base, "case_index": 19900, "focus": focus, "resolve_delay": True}
        )
        dispatch.assert_called_with(
            "row",
            "case",
            "placed",
            19900,
            {"focus": focus, "resolve_delay": True},
        )
        workspace.objects_view(
            {
                **base,
                "case_index": 19900,
                "focus": focus,
                "affected": True,
                "query": "wan",
                "kind": "wire",
                "offset": 40,
                "limit": 64,
            }
        )
        dispatch.assert_called_with(
            "row",
            "objects",
            "placed",
            19900,
            {
                "focus": focus,
                "affected": True,
                "query": "wan",
                "kind": "wire",
                "offset": 40,
                "limit": 64,
            },
        )

        workspace.facts_view(
            {**base, "case_index": 19900, "section": "leaves", "offset": 32}
        )
        dispatch.assert_called_with(
            "row",
            "facts",
            "placed",
            19900,
            {"section": "leaves", "offset": 32, "limit": 32},
        )

        for section, selected in (
            ("carriers", focus),
            ("segments", {"kind": "physical", "id": "duct"}),
        ):
            workspace.facts_view(
                {
                    **base,
                    "case_index": 19900,
                    "section": section,
                    "focus": selected,
                }
            )
            dispatch.assert_called_with(
                "row",
                "facts",
                "placed",
                19900,
                {"section": section, "focus": selected, "offset": 0, "limit": 32},
            )

        dispatch.reset_mock()
        for request in ({"offset": True}, {"limit": 65}, {"limit": 0}, {"unknown": 1}):
            with pytest.raises(WorkspaceError):
                workspace.cases_view({**base, **request})
        for request in (
            {"case_index": False},
            {"resolve_delay": 1},
            {"focus": {"kind": "wire", "id": ["wan", "a"]}},
        ):
            with pytest.raises(WorkspaceError):
                workspace.case_view({**base, "case_index": 19900, **request})
        for request in ({"query": "x" * 1025}, {"affected": 1}, {"kind": "folder"}):
            with pytest.raises(WorkspaceError):
                workspace.objects_view({**base, "case_index": 19900, **request})
        for request in (
            {"section": "anything"},
            {"offset": False},
            {"limit": 65},
            {"focus": None},
            {"focus": focus},
            {"section": "carriers"},
            {"section": "segments", "focus": focus},
            {"section": "carriers", "focus": {"kind": "physical", "id": "duct"}},
        ):
            with pytest.raises(WorkspaceError):
                workspace.facts_view(
                    {**base, "case_index": 19900, "section": "down", **request}
                )
        dispatch.assert_not_called()
    finally:
        workspace.close()


def test_reader_does_not_block_status_or_cancellation(saved_run, readers):
    workspace = service.open_workspace(saved_run)
    entered, release = Event(), Event()

    def hold_reply():
        entered.set()
        assert release.wait(5)

    try:
        job = service._Job({}, str(saved_run.parent))
        workspace._job = job
        (reader,) = readers
        reader.before_reply = hold_reply
        row_id = workspace.project_view()["selection"]["row_id"]
        selector = {"row_id": row_id, "question": "duct-cut", "case_index": 1}
        with ThreadPoolExecutor(max_workers=2) as pool:
            view = pool.submit(workspace.case_view, selector)
            try:
                assert entered.wait(5)
                progress = pool.submit(workspace.job_snapshot, job.id).result(3)
                assert progress is not None and progress["status"] == "running"
                assert (
                    pool.submit(workspace.cancel, job.id).result(3)["status"]
                    == "cancelling"
                )
                with pytest.raises(WorkspaceError) as error:
                    workspace.case_view(selector)
                assert error.value.code == "busy"
            finally:
                release.set()
            assert view.result(5)["ref"]["offset"] == 1
        assert job.stop.is_set()
    finally:
        workspace.close()


def test_oversized_reply_is_not_a_record_revision_conflict(saved_run, readers):
    workspace = service.open_workspace(saved_run)
    try:
        (reader,) = readers

        def oversized_reply():
            raise WorkspaceError(
                "The reply is too large.", code="too_large", status=413
            )

        reader.before_reply = oversized_reply
        row = workspace.project_view()["selection"]["row_id"]
        with pytest.raises(WorkspaceError, match="The reply is too large") as error:
            workspace.case_view(
                {"row_id": row, "question": "duct-cut", "case_index": 1}
            )
        assert error.value.status == 413
        assert reader.closed
    finally:
        workspace.close()


def test_failed_cold_open_rechecks_compared_record(tmp_path, monkeypatch):
    example = make_example("shared", tmp_path)
    batch = run_jobs(example.jobs, inputs=example.inputs, report=example.report)
    assert batch.study is not None
    pin = write_plan(tmp_path / "plan.json", batch.study)
    record = example.jobs[0].output
    original = record.read_bytes()
    closed = []
    replace_record = False

    class TimeoutReader:
        def __init__(self, *, closing):
            pass

        def open(self, staged_path, *, source):
            assert staged_path.read_bytes() == original
            assert source == record
            if replace_record:
                record.write_bytes(original + b"\n")
            raise WorkspaceError("Opening timed out.", code="timeout", status=503)

        def close(self):
            closed.append(self)

    monkeypatch.setattr(_inspection, "RunReader", TimeoutReader, raising=False)
    workspace = service.open_workspace(tmp_path)
    try:
        files = {item["name"]: item["id"] for item in workspace.project_view()["files"]}
        workspace.compare(
            {
                "plan_id": files["plan.json"],
                "record_ids": [files[job.output.name] for job in example.jobs],
                "input_ids": [files[path.name] for path in example.inputs],
                "expected_sha256": pin,
            }
        )
        selected = {"id": files[record.name]}
        with pytest.raises(WorkspaceError, match="Opening timed out"):
            workspace.open_file(selected)
        assert workspace.project_view()["plan"]["status"] == "verified"

        replace_record = True
        with pytest.raises(WorkspaceError, match="The run record changed") as error:
            workspace.open_file(selected)
        assert error.value.code == "conflict"
        state = workspace.project_view()
        assert state["plan"]["status"] == "unverified"
        assert state["rows"] == [] and state["selection"] is None
        assert len(closed) == 2
    finally:
        workspace.close()


def test_start_retires_reader_of_revoked_rows(saved_run, readers):
    workspace = service.open_workspace(saved_run.parent)
    try:
        files = {item["name"]: item["id"] for item in workspace.project_view()["files"]}
        opened = workspace.open_file({"id": files[saved_run.name]})
        old_row = opened["selection"]["row_id"]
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
        with pytest.raises(WorkspaceError, match="Unknown row"):
            workspace.row_view(old_row)
        for _ in range(20):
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
        assert release.wait(5)
        yield iter([("failed", "test: no publication")])

    monkeypatch.setattr(service, "MAX_ROWS", 1)
    monkeypatch.setattr(service, "run_batch", failed)
    workspace = service.open_workspace(saved_run.parent)
    try:
        files = {item["name"]: item["id"] for item in workspace.project_view()["files"]}
        prior = workspace.open_file({"id": files[saved_run.name]})
        old_row = prior["selection"]["row_id"]
        source = workspace.source({"id": files["shared.yaml"]})
        job = workspace.start(
            {
                "rows": [
                    {"id": source["id"], "revision": source["revision"], "name": "new"}
                ]
            }
        )
        try:
            assert begun.wait(5)
            assert workspace.project_view()["rows"] == []
            with pytest.raises(WorkspaceError, match="Unknown row"):
                workspace.row_view(old_row)
            manually_opened = workspace.open_file({"id": files[other.name]})
            selected = manually_opened["selection"]["row_id"]
        finally:
            release.set()
        finished = workspace.job_snapshot(job["id"], after=job["revision"], timeout=5)
        assert finished and finished["status"] == "failed"
        project = workspace.project_view()
        assert [row["id"] for row in project["rows"]] == [selected]
        assert project["selection"]["row_id"] == selected
    finally:
        workspace.close()


def test_start_revokes_a_pending_cold_open(saved_run, monkeypatch):
    begun, release = Event(), Event()

    class PendingReader:
        def __init__(self, *, closing):
            pass

        def open(self, staged_path, *, source):
            run = read_run(staged_path)
            begun.set()
            assert release.wait(5)
            return run_view(run)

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
                assert begun.wait(5)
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
                    opening.result(5)
            finally:
                release.set()
        assert workspace.project_view()["selection"] is None
    finally:
        workspace.close()
