from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from json import dumps, loads
from threading import Event
from unittest.mock import Mock

import pytest

from netlab import ModelJob, read_run, run_jobs, write_plan
from netlab.views import case_view, run_view, summary_view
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

        def inspect(operation, *values, closing, cancel=None, source=None):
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

        def open(self, artifact, *, source, cancel=None, expected=None):
            revision = artifact.read()
            if expected is not None and revision != expected:
                raise service._changed_run()
            self.run = read_run(artifact.path)
            opened.append(self)
            return {**run_view(self.run), "_file_sha256": revision}

        def view(self, operation, question, index, options):
            assert operation == "case"
            assert options == {}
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
        assert str(saved_run) in error.value.message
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
        project = workspace.open_file({"id": entry["id"]})
        selected = project["selection"]["row_id"]
        assert workspace.row_view(selected)["id"] == selected
    finally:
        workspace.close()


def test_long_run_summary_does_not_limit_open_or_details(tmp_path):
    source = tmp_path / "long.yaml"
    names = [f"question-{index:03d}-" + "x" * 275 for index in range(110)]
    source.write_text(
        """\
units: {rate: Gb/s, resolution: 1}
network:
  nodes: {A: {}, B: {}}
  links:
    wire: {ends: [A, B], capacity: 10, metric: 1}
domains:
  net: {nodes: '**', forwarding: {routing: shortest_paths, admission: none}}
demands:
  trial: {source: A, destination: B, rate: 5}
questions:
"""
        + "".join(
            f"  {name}: {{type: placement, demands: trial, max_loss: 0}}\n"
            for name in names
        ),
        encoding="utf-8",
    )
    workspace = service.open_workspace(tmp_path)
    try:
        (file,) = workspace.project_view()["files"]
        submitted = workspace.input_revision({"id": file["id"]})
        job = workspace.start({"rows": [{**submitted, "name": "long"}]})
        for _ in range(60):
            if job["status"] in {"completed", "failed", "cancelled"}:
                break
            job = (
                workspace.job_snapshot(job["id"], after=job["revision"], timeout=1)
                or job
            )
        assert job["status"] == "completed", job
        (batch_row,) = workspace.project_view()["rows"]
        assert batch_row["questions_total"] == len(names)
        assert "text" not in batch_row
        row_id = batch_row["id"]
        summary = workspace.run_summary({"row_id": row_id})
        detail = workspace.row_view(row_id)
        assert [question["name"] for question in detail["questions"]] == names
        assert all(name in summary["text"] for name in names)
        assert (
            len(_inspection._encode({"value": {**batch_row, **summary}}))
            > _inspection.MAX_ROW_SUMMARY
        )

        results = next(
            file
            for file in workspace.project_view()["files"]
            if file["kind"] == "folder"
        )
        (record,) = [
            file
            for file in workspace.open_file({"id": results["id"]})["files"]
            if file["kind"] == "run"
        ]
        workspace._close_run_reader()
        opened = workspace.open_file({"id": record["id"]})
        assert opened["selection"]["row_id"] == row_id
        assert workspace.run_summary({"row_id": row_id}) == summary
        assert workspace.row_view(row_id) == detail
    finally:
        workspace.close()


def test_many_model_warnings_leave_the_rest_of_the_listing(tmp_path):
    count = 140
    source = tmp_path / "warned.yaml"
    source.write_text(
        "units: {rate: Gb/s, resolution: 1}\n"
        "network:\n  nodes: {a: {count: 3}, b: {count: 2}}\n  links:\n"
        + "".join(
            f"    spare-{index:03d}: {{ends: ['a[$i]', 'b[$i]'], capacity: 10}}\n"
            for index in range(count)
        ),
        encoding="utf-8",
    )
    output = tmp_path / "warned.run.json"
    run = run_jobs((ModelJob("warned", source, output, coordinates={"growth": 2}),))[
        "warned"
    ]
    expected = loads(dumps(run_view(run)))
    assert len(expected["warnings"]) == count
    assert len(_inspection._encode(expected)) > _inspection.MAX_ROW_SUMMARY

    listing = _inspection.record_row(run)
    assert listing.pop("summary") == loads(dumps(summary_view(run)))
    assert listing.pop("warnings_total") == count
    assert listing.pop("questions_total") == 0
    del expected["warnings"]
    assert listing == expected

    workspace = service.open_workspace(output)
    try:
        (file,) = workspace.project_view()["files"]
        (row,) = workspace.open_file({"id": file["id"]})["rows"]
        assert row["coordinates"] == expected["coordinates"]
        assert len(workspace.row_view(row["id"])["warnings"]) == count
    finally:
        workspace.close()


def test_case_and_object_pages_forward_named_fields_as_sent(tmp_path, monkeypatch):
    """Condition 17 in part: the route checks names; NetLab checks the values."""
    workspace = service.open_workspace(tmp_path)
    try:
        dispatch = Mock(return_value={"items": []})
        monkeypatch.setattr(workspace, "_view_run", dispatch)
        base = {"row_id": "row", "question": "placed"}
        assert workspace.cases_view({**base, "offset": 19900}) == {"items": []}
        dispatch.assert_called_once_with(
            "row", "case_rows", "placed", {"offset": 19900}
        )

        focus = {"kind": "wire", "id": ["wan", "a", "b"]}
        group = {"holder": "pod[1]", "family": None, "site": None}
        scope = {"kind": "domain", "address": "net"}
        case = {"focus": focus, "scope": scope, "resolve_delay": True}
        workspace.case_view({**base, "case_index": 19900, **case})
        dispatch.assert_called_with("row", "case", "placed", 19900, case)
        rows = {
            "kind": "wire",
            "query": "wan",
            "focus": focus,
            "ends": [group, {"kind": "node", "id": "a"}],
            "group": group,
            "affected": True,
            "down": True,
            "frame_focus": None,
            "offset": 40,
            "limit": 64,
        }
        workspace.objects_view({**base, "case_index": 19900, **rows})
        dispatch.assert_called_with("row", "objects", "placed", 19900, rows)
        for section in (
            {"section": "load_scopes", "focus": None, "offset": 16},
            {"section": "load_directions", "scope": scope, "limit": 64},
            {"section": "carriers", "focus": focus},
        ):
            workspace.facts_view({**base, "case_index": 19900, **section})
            dispatch.assert_called_with("row", "facts", "placed", 19900, section)

        # Values that NetLab refuses still pass the route unchanged.
        odd = {"kind": "folder", "limit": 65, "affected": 1, "focus": {"id": 1}}
        workspace.objects_view({**base, "case_index": 19900, **odd})
        dispatch.assert_called_with("row", "objects", "placed", 19900, odd)

        dispatch.reset_mock()
        draft = {"id": "model", "text": "", "revision": "r"}
        for route, request in (
            (workspace.cases_view, {**base, "unknown": 1}),
            (workspace.cases_view, {**base, "section": "down"}),
            (workspace.case_view, {**base, "case_index": False}),
            (workspace.case_view, {**base, "case_index": 0, "section": "down"}),
            (workspace.objects_view, {**base, "case_index": 0, "unknown": 1}),
            (workspace.objects_view, {**base, "case_index": 0, **draft}),
            (workspace.facts_view, {**base, "case_index": 0}),
            (workspace.facts_view, {**base, "case_index": 0, "kind": "wire"}),
            (workspace.preview_objects, {**draft, **base}),
            (workspace.preview_facts, {**draft, "case_index": 0, "section": "x"}),
            (workspace.preview_facts, draft),
            (workspace.preview, {**draft, "scope": scope}),
        ):
            with pytest.raises(WorkspaceError) as error:
                route(request)
            assert (error.value.code, error.value.status) == ("invalid", 400)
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


def test_cancelled_record_open_keeps_selection(saved_run, readers, monkeypatch):
    other = saved_run.with_name("other.run.json")
    other.write_bytes(saved_run.read_bytes())
    workspace = service.open_workspace(saved_run.parent)
    try:
        project = workspace.project_view()
        ids = {file["name"]: file["id"] for file in project["files"]}
        original = workspace.open_file({"id": ids[saved_run.name]})
        original_row = original["selection"]["row_id"]
        selection = workspace.open_file({"id": ids[other.name]})["selection"]
        request = {"id": ids[saved_run.name], "operation": "early"}

        workspace.case_view(
            {"row_id": original_row, "question": "duct-cut", "case_index": 0}
        )
        warm_reader = readers[-1]
        workspace.cancel_inspection({"id": "early"})
        with pytest.raises(WorkspaceError) as error:
            workspace.open_file(request)
        assert error.value.code == "cancelled"
        assert readers[-1] is warm_reader and not warm_reader.closed
        assert workspace.project_view()["selection"] == selection

        workspace.open_file({"id": ids[other.name]})
        reader_open = type(warm_reader).open

        def cancel_before_reply(reader, *args, **kwargs):
            result = reader_open(reader, *args, **kwargs)
            workspace.cancel_inspection({"id": "late"})
            return result

        monkeypatch.setattr(type(warm_reader), "open", cancel_before_reply)
        with pytest.raises(WorkspaceError) as error:
            workspace.open_file({**request, "operation": "late"})
        assert error.value.code == "cancelled"
        assert workspace.project_view()["selection"] == selection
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
        assert cancel.wait(5)
        cancelled.set()
        assert release.wait(5)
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
                assert entered.wait(5)
                acknowledgement = pool.submit(
                    workspace.cancel_inspection, {"id": key, "running_only": True}
                )
                assert cancelled.wait(5)
                assert not acknowledgement.done()
            finally:
                release.set()
            assert acknowledgement.result(5) == {}
            assert workspace.source({"id": ids[new.name]})["text"] == new.read_text()
            with pytest.raises(WorkspaceError) as error:
                preview.result(5)
            assert error.value.code == "cancelled"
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

        def open(self, artifact, *, source, cancel=None, expected=None):
            assert artifact.path.read_bytes() == original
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

        def open(self, artifact, *, source, cancel=None, expected=None):
            run = read_run(artifact.path)
            begun.set()
            assert release.wait(5)
            return {**run_view(run), "_file_sha256": artifact.read()}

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
