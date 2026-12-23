"""Focused lifecycle and byte-bound checks for the checked-record worker."""

import json
from multiprocessing import get_context
from pathlib import Path
from threading import Event
from time import monotonic
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call

import pytest

from netlab_ui import _inspection as inspection
from netlab_ui import server
from netlab_ui._project_files import ProjectFiles
from netlab_ui.errors import WorkspaceError

_PRIOR_THRESHOLDS = (701, 11, 13)


@pytest.fixture
def steps(monkeypatch):
    """Record collector calls in order and leave pytest's own collector alone."""
    steps = Mock()
    steps.gc.get_threshold.return_value = _PRIOR_THRESHOLDS
    monkeypatch.setattr(inspection, "gc", steps.gc)
    return steps


def _relaxed_read(path):
    return [
        call.gc.get_threshold(),
        call.gc.set_threshold(100_000, 50, 100),
        call.read_run(path),
        call.gc.set_threshold(*_PRIOR_THRESHOLDS),
    ]


def test_run_reader_keeps_one_worker_until_close(monkeypatch):
    commands, send, receive, replies = (MagicMock() for _ in range(4))
    process = Mock(pid=None)
    process.is_alive.return_value = False
    context = Mock()
    context.Pipe.side_effect = [(commands, send), (receive, replies)]
    context.Process.return_value = process
    monkeypatch.setattr(inspection, "get_context", lambda method: context)
    summary = {"row": "shared"}
    page = {"offset": 19900, "total": 19901, "items": []}
    detail = {"ref": {"offset": 19900}}
    facts = {
        "offset": 1,
        "total": 2,
        "items": [{"kind": "node", "address": "spine[200]"}],
    }
    receive.recv_bytes.side_effect = [
        json.dumps({"value": value}).encode()
        for value in (summary, page, detail, facts)
    ]

    reader = inspection.RunReader(closing=Event())
    try:
        assert (
            reader.open(Path("snapshot.run.json"), source=Path("study.run.json"))
            == summary
        )
        assert reader.view("case_rows", "placed", {"offset": 19900}) == page
        assert reader.view("case", "placed", 19900, {}) == detail
        assert (
            reader.view("facts", "placed", 19900, {"section": "down", "offset": 1})
            == facts
        )
        context.Process.assert_called_once()
        process.start.assert_called_once()
        assert [
            json.loads(call.args[0]) for call in send.send_bytes.call_args_list
        ] == [
            ["case_rows", ["placed", {"offset": 19900}]],
            ["case", ["placed", 19900, {}]],
            ["facts", ["placed", 19900, {"section": "down", "offset": 1}]],
        ]
    finally:
        reader.close()
        reader.close()
    process.close.assert_called_once()
    send.close.assert_called_once()
    receive.close.assert_called_once()
    with pytest.raises(WorkspaceError, match="closing"):
        reader.view("row")


@pytest.mark.parametrize(
    ("selection", "seconds"), [({}, 15), ({"resolve_delay": True}, 90)]
)
def test_retained_view_timeout_names_record_and_deadline(
    monkeypatch, selection, seconds
):
    context = Mock()
    receive = Mock()
    context.Pipe.side_effect = [(MagicMock(), Mock()), (receive, MagicMock())]
    context.Process.return_value = Mock(pid=None)
    monkeypatch.setattr(inspection, "get_context", lambda _: context)
    monkeypatch.setattr(inspection, "stop_worker", Mock())
    source = Path("study.run.json")
    receive.recv_bytes.return_value = b'{"value": {}}'
    reader = inspection.RunReader(closing=Event())
    try:
        reader.open(Path("staged.run.json"), source=source)
        monkeypatch.setattr(inspection, "monotonic", Mock(side_effect=[0, seconds + 1]))
        with pytest.raises(WorkspaceError) as error:
            reader.view("case", "placed", 0, selection)
        assert (error.value.code, error.value.status) == ("timeout", 503)
        assert str(source) in error.value.message
        assert f"{seconds} s deadline" in error.value.message
        assert "memory" not in error.value.message
    finally:
        reader.close()


def test_model_preview_deadline_names_the_opened_model(tmp_path, monkeypatch):
    model = tmp_path / "large.yaml"
    model.write_text("network: {}\n")
    context = Mock()
    context.Pipe.return_value = (MagicMock(), MagicMock())
    monkeypatch.setattr(inspection, "get_context", lambda _: context)
    monkeypatch.setattr(inspection, "stop_worker", Mock())
    monkeypatch.setattr(
        inspection,
        "_receive_reply",
        lambda *args, **kwargs: {
            "error": ["Preview exceeded its 10 s limit", "invalid", [], 400]
        },
    )
    project = ProjectFiles(tmp_path)
    try:
        artifact = project.artifact((model.name,))
        with pytest.raises(WorkspaceError) as error:
            inspection.inspect("source", artifact, "model")
        assert str(model) in error.value.message
        assert "Preview exceeded its 10 s limit" in error.value.message
    finally:
        project.close()


def test_worker_without_a_reply_names_the_record(monkeypatch):
    context = Mock()
    receive = Mock()
    receive.recv_bytes.side_effect = EOFError
    context.Pipe.side_effect = [(MagicMock(), Mock()), (receive, MagicMock())]
    context.Process.return_value = Mock(pid=None)
    monkeypatch.setattr(inspection, "get_context", lambda _: context)
    monkeypatch.setattr(inspection, "stop_worker", Mock())
    reader = inspection.RunReader(closing=Event())
    try:
        with pytest.raises(WorkspaceError) as error:
            reader.open(Path("staged.run.json"), source=Path("study.run.json"))
        assert (error.value.code, error.value.status) == ("failed", 500)
        assert "study.run.json" in error.value.message
        assert "worker exited without a complete reply" in error.value.message
        assert "staged.run.json" not in error.value.message
    finally:
        reader.close()


@pytest.mark.parametrize(
    ("reader", "name"),
    [("read_run", "study.run.json"), ("read_plan", "study.plan.json")],
)
def test_json_parser_recursion_error_names_the_document(
    tmp_path, monkeypatch, reader, name
):
    import netlab

    source = tmp_path / name
    source.write_text("{}")
    monkeypatch.setattr(json, "loads", Mock(side_effect=RecursionError))
    with pytest.raises(ValueError) as error:
        getattr(netlab, reader)(source)
    assert str(source) in str(error.value)
    assert "nested too deeply" in str(error.value)


def test_compare_diagnostic_names_the_original_record(tmp_path, monkeypatch):
    import netlab

    plan = tmp_path / "plan.json"
    record = tmp_path / "study.run.json"
    plan.write_text("{}")
    record.write_text("{}")
    staging = tmp_path / "staging"
    staging.mkdir()
    monkeypatch.setattr(
        netlab,
        "read_plan",
        lambda *args, **kwargs: SimpleNamespace(
            source_paths=(), publications=(record,)
        ),
    )
    monkeypatch.setattr(
        netlab,
        "compare",
        lambda plan, records, *, processes: netlab.read_run(records[0]),
    )
    monkeypatch.setattr(json, "loads", Mock(side_effect=RecursionError))
    project = ProjectFiles(tmp_path)
    try:
        with pytest.raises(ValueError) as error:
            inspection._compare(project.artifact((plan.name,)), staging, None)
        assert str(record) in str(error.value)
        assert "nested too deeply" in str(error.value)
        assert str(staging) not in str(error.value)
    finally:
        project.close()


def test_record_worker_opens_and_constructs_explorer_once(monkeypatch, steps):
    import netlab
    import netlab.views as views

    run = ("placed",)
    explorer = Mock()
    explorer.case_rows.return_value = {"total": 19901}
    explorer.case.return_value = {"ref": {"offset": 19900}}
    explorer.facts.return_value = {"total": 2}
    explorer.focus_context.return_value = {
        "status": "rejected",
        "field": "case_question",
    }
    opened = Mock(return_value=run)
    constructor = Mock(return_value=explorer)
    steps.attach_mock(opened, "read_run")
    steps.attach_mock(constructor, "RunExplorer")
    monkeypatch.setattr(netlab, "read_run", opened)
    monkeypatch.setattr(views, "RunExplorer", constructor, raising=False)
    monkeypatch.setattr(
        views, "run_view", lambda run: {"row": "checked", "warnings": []}
    )
    monkeypatch.setattr(views, "summary_view", lambda run: {"text": ["checked"]})
    monkeypatch.setattr(inspection, "enter_worker", lambda limit: None)
    receive, send = MagicMock(), MagicMock()
    receive.recv_bytes.side_effect = [
        b'["case_rows",["placed",{"offset":19900,"limit":1}]]',
        b'["case",["placed",19900,{}]]',
        b'["facts",["placed",19900,{"section":"down"}]]',
        b'["focus",["find_time",{"case_question":false}]]',
        EOFError(),
    ]

    path = Path("snapshot.run.json")
    inspection._read_record(receive, send, path, inspection.PROCESS_MEMORY)
    opened.assert_called_once_with(path)
    constructor.assert_called_once_with(run)
    assert steps.mock_calls[:6] == [
        *_relaxed_read(path),
        call.gc.freeze(),
        call.RunExplorer(run),
    ]
    assert len(steps.gc.mock_calls) == 4
    explorer.case_rows.assert_called_once_with("placed", offset=19900, limit=1)
    explorer.case.assert_called_once_with("placed", 19900)
    explorer.facts.assert_called_once_with("placed", 19900, section="down")
    explorer.focus_context.assert_called_once_with(
        {"case_question": False}, find_time=True
    )
    answer = {"summary": {"text": ["checked"]}}
    totals = {"warnings": [], "questions_total": 1, "warnings_total": 0}
    assert [json.loads(call.args[0]) for call in send.send_bytes.call_args_list] == [
        {"value": {"row": "checked", **totals, **answer}},
        {"value": {"total": 19901}},
        {"value": {"ref": {"offset": 19900}}},
        {"value": {"total": 2}},
        {"value": {"status": "rejected", "field": "case_question"}},
    ]


def test_record_worker_restores_thresholds_after_a_failed_read(monkeypatch, steps):
    import netlab

    steps.read_run.side_effect = ValueError("The record is damaged.")
    monkeypatch.setattr(netlab, "read_run", steps.read_run)
    monkeypatch.setattr(inspection, "enter_worker", lambda limit: None)
    receive, send = MagicMock(), MagicMock()

    path = Path("snapshot.run.json")
    inspection._read_record(receive, send, path, inspection.PROCESS_MEMORY)
    assert steps.mock_calls == _relaxed_read(path)
    (reply,) = send.send_bytes.call_args_list
    assert json.loads(reply.args[0]) == {
        "error": ["The record is damaged.", "invalid", [], 400]
    }
    receive.recv_bytes.assert_not_called()


def test_incomplete_worker_reply_still_times_out(monkeypatch):
    ended = Event()
    receive, process = Mock(), Mock(pid=None)

    def blocked_receive(limit):
        assert ended.wait(2)
        raise EOFError

    receive.recv_bytes.side_effect = blocked_receive
    stop = Mock(side_effect=lambda worker: ended.set())
    monkeypatch.setattr(inspection, "stop_worker", stop)
    with pytest.raises(WorkspaceError) as error:
        inspection._receive_reply(
            receive,
            process,
            closing=lambda: False,
            memory=inspection.PROCESS_MEMORY,
            deadline=monotonic() + 0.05,
            seconds=0.05,
        )
    assert error.value.code == "timeout"
    assert "0.05 s deadline" in error.value.message
    stop.assert_called_once_with(process)
    receive.recv_bytes.assert_called_once_with(inspection.MAX_VIEW_BYTES)


def test_reply_limit_accounts_for_http_unicode_encoding():
    send = Mock()
    assert not inspection._send_result(send, lambda: {"name": "国" * 24}, limit=128)
    payload = send.send_bytes.call_args.args[0]
    assert len(payload) <= 128
    assert json.loads(payload)["error"] == [
        "The view is 165 bytes. Its display limit is 128 bytes.",
        "too_large",
        [],
        413,
    ]


_TEST_WORKER = """
import os
import struct
if stall:
    os.write(replies.fileno(), struct.pack("!i", 32) + b'{')
    ready.send_bytes(b'partial')
else:
    replies.send_bytes(b'{"value":{"row":"next"}}')
try:
    commands.recv_bytes()
except EOFError:
    pass
"""


def test_stalled_frame_reaps_real_child_and_next_open_succeeds(monkeypatch):
    context = get_context("spawn")
    confirmed, ready = context.Pipe(duplex=False)
    real_stop = inspection.stop_worker
    stopped = []

    def process(*, target, args):
        assert target is inspection._read_record
        commands, replies, path, _ = args
        return context.Process(
            target=exec,
            args=(
                _TEST_WORKER,
                {
                    "commands": commands,
                    "replies": replies,
                    "ready": ready,
                    "stall": path.name == "stall.run.json",
                },
            ),
        )

    def stop(worker):
        real_stop(worker)
        stopped.append((worker.exitcode, worker.is_alive()))

    def clock():
        return monotonic() + (120 if confirmed.poll() else 0)

    monkeypatch.setattr(
        inspection,
        "get_context",
        lambda _: SimpleNamespace(Pipe=context.Pipe, Process=process),
    )
    monkeypatch.setattr(inspection, "stop_worker", stop)
    monkeypatch.setattr(inspection, "monotonic", clock)
    with confirmed, ready:
        reader = inspection.RunReader(closing=Event())
        try:
            with pytest.raises(WorkspaceError) as error:
                reader.open(Path("stall.run.json"), source=Path("study.run.json"))
            assert error.value.code == "timeout"
            assert "study.run.json" in error.value.message
            assert "60 s deadline" in error.value.message
            assert "memory" not in error.value.message
            assert confirmed.poll() and confirmed.recv_bytes() == b"partial"
            assert reader._session is None
            assert stopped and all(
                code is not None and not alive for code, alive in stopped
            )
        finally:
            reader.close()

        fresh = inspection.RunReader(closing=Event())
        try:
            assert fresh.open(
                Path("fresh.run.json"), source=Path("study.run.json")
            ) == {"row": "next"}
        finally:
            fresh.close()


@pytest.mark.parametrize(
    ("path", "method"),
    [("cases", "cases_view"), ("objects", "objects_view"), ("facts", "facts_view")],
)
def test_page_routes_forward_a_bounded_json_body(path, method):
    selection = {"row_id": "id", "question": "placed", "offset": 19900}
    page = {"offset": 19900, "total": 19901, "items": []}
    view = Mock(return_value=page)
    handler = SimpleNamespace(
        command="POST",
        path=f"/api/v1/{path}",
        _service=SimpleNamespace(workspace=SimpleNamespace(**{method: view})),
        _body=Mock(return_value=selection),
        _json=Mock(),
    )
    server.Handler._api(handler)
    handler._body.assert_called_once_with(False)
    view.assert_called_once_with(selection)
    handler._json.assert_called_once_with(200, page)
