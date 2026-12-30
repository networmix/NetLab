"""Focused lifecycle and byte-bound checks for the checked-record worker."""

import json
from multiprocessing import get_context
from pathlib import Path
from threading import Event
from time import monotonic
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call

import pytest

from netlab import _screen_cache, _screen_data
from netlab_ui import _inspection as inspection
from netlab_ui import _worker_limits
from netlab_ui._project_files import ProjectFiles
from netlab_ui.errors import WorkspaceError

_PRIOR_THRESHOLDS = (701, 11, 13)


@pytest.fixture
def steps(monkeypatch):
    """Record collector calls in order and leave pytest's own collector alone."""
    steps = Mock()
    steps.gc.get_threshold.return_value = _PRIOR_THRESHOLDS
    for module in (inspection, _screen_cache):
        monkeypatch.setattr(module, "gc", steps.gc)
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
    replies_in_order = [{"label": "a"}, {"label": "b"}]
    requests = [{"ref": {"case_index": 19900}}, {"ref": {"case_index": 0}}]
    receive.recv_bytes.side_effect = [
        json.dumps({"value": value}).encode() for value in (summary, *replies_in_order)
    ]

    reader = inspection.RunReader(closing=Event())
    try:
        assert (
            reader.open(Path("snapshot.run.json"), source=Path("study.run.json"))
            == summary
        )
        assert [reader.case(request) for request in requests] == replies_in_order
        context.Process.assert_called_once()
        process.start.assert_called_once()
        assert [
            json.loads(call.args[0]) for call in send.send_bytes.call_args_list
        ] == requests
    finally:
        reader.close()
        reader.close()
    process.close.assert_called_once()
    send.close.assert_called_once()
    receive.close.assert_called_once()
    with pytest.raises(WorkspaceError, match="closing"):
        reader.case({})


def test_run_reader_refuses_an_oversized_request(monkeypatch):
    subject = Path("study.run.json")
    reader = inspection.RunReader(closing=Event())
    monkeypatch.setattr(reader, "_subject", subject)
    request = reader._request = Mock()
    monkeypatch.setattr(inspection, "_MAX_COMMAND_BYTES", 32)
    boundary = {"event": "x" * 20}
    assert len(inspection._encode(boundary)) == 32
    assert reader.case(boundary) is request.return_value
    request.reset_mock()
    with pytest.raises(WorkspaceError, match="exceeds its 32-byte limit") as error:
        reader.case({"event": "x" * 21})
    assert (error.value.code, error.value.status) == ("too_large", 413)
    assert str(subject) in error.value.message
    request.assert_not_called()


@pytest.mark.parametrize(("selection", "seconds"), [({}, 15), ({"loads": True}, 90)])
def test_retained_view_timeout_names_record_and_deadline(
    monkeypatch, selection, seconds
):
    context = Mock()
    receive = Mock()
    context.Pipe.side_effect = [(MagicMock(), Mock()), (receive, MagicMock())]
    context.Process.return_value = Mock(pid=None)
    monkeypatch.setattr(inspection, "get_context", lambda _: context)
    monkeypatch.setattr(inspection, "stop_worker", Mock())
    monkeypatch.setattr(inspection, "close_worker", Mock())
    source = Path("study.run.json")
    receive.recv_bytes.return_value = b'{"value": {}}'
    reader = inspection.RunReader(closing=Event())
    try:
        reader.open(Path("staged.run.json"), source=source)
        monkeypatch.setattr(inspection, "monotonic", Mock(side_effect=[0, seconds + 1]))
        with pytest.raises(WorkspaceError) as error:
            reader.case(selection)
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
    monkeypatch.setattr(inspection, "close_worker", Mock())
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
            inspection.inspect("source", artifact, {})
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
    monkeypatch.setattr(inspection, "close_worker", Mock())
    reader = inspection.RunReader(closing=Event())
    try:
        with pytest.raises(WorkspaceError) as error:
            reader.open(Path("staged.run.json"), source=Path("study.run.json"))
        assert (error.value.code, error.value.status) == ("failed", 500)
        assert "study.run.json" in error.value.message
        assert "stopped unexpectedly" in error.value.message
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


def test_record_worker_opens_and_constructs_explorer_once(monkeypatch, steps):
    import netlab
    import netlab.views as views

    source = {"kind": "study", "path": "capacity.yaml", "sha256": "sha256:" + "a" * 64}
    run = SimpleNamespace(
        row="checked",
        status="completed",
        content_sha256="ab",
        coordinates={"cap": 8},
        input_files=(source,),
        values=lambda: (),
    )
    identity = {
        "kind": "study",
        "model": "sha256:" + "b" * 64,
        "questions": ["placed"],
        "inputs": [],
    }
    extract_identity = Mock(return_value=identity)
    explorer = Mock()
    explorer.case_screen.return_value = {"label": "a"}
    explorer.time_screen.return_value = {"label": "run"}
    opened = Mock(return_value=run)
    constructor = Mock(return_value=explorer)
    steps.attach_mock(opened, "read_run")
    steps.attach_mock(constructor, "RunExplorer")
    monkeypatch.setattr(netlab, "read_run", opened)
    monkeypatch.setattr(views, "RunExplorer", constructor, raising=False)
    monkeypatch.setattr(_screen_data, "screen_record_identity", extract_identity)
    monkeypatch.setattr(inspection, "enter_worker", lambda limit: None)
    receive, send = MagicMock(), MagicMock()
    receive.recv_bytes.side_effect = [
        b'{"ref":{"case_index":19900}}',
        b'{"time_run":{"question":"timed"}}',
        b'{"ref":{"case_index":0}}',
        EOFError(),
    ]

    path = Path("snapshot.run.json")
    inspection._read_record(receive, send, path, inspection.PROCESS_MEMORY)
    opened.assert_called_once_with(path)
    constructor.assert_called_once_with(run)
    extract_identity.assert_called_once_with(run)
    assert steps.mock_calls[:6] == [
        *_relaxed_read(path),
        call.gc.freeze(),
        call.RunExplorer(run),
    ]
    assert len(steps.gc.mock_calls) == 4
    assert explorer.case_screen.call_args_list == [
        call({"ref": {"case_index": index}}) for index in (19900, 0)
    ]
    explorer.time_screen.assert_called_once_with(question="timed")
    summary = {
        "row": "checked",
        "status": "completed",
        "content_sha256": "ab",
        "coordinates": {"cap": 8},
        "source": source,
        "identity": identity,
        "timed": False,
    }
    assert [json.loads(call.args[0]) for call in send.send_bytes.call_args_list] == [
        {"value": summary},
        {"value": {"label": "a"}},
        {"value": {"label": "run"}},
        {"value": {"label": "a"}},
    ]


def test_record_worker_restores_thresholds_after_a_failed_read(monkeypatch, steps):
    import netlab

    issue = netlab.RecordError(
        "expected netlab-run/10, got 'other-record/1'",
        "not-a-record",
        {"found": "other-record/1", "supported": "netlab-run/10"},
    )
    steps.read_run.side_effect = issue
    monkeypatch.setattr(netlab, "read_run", steps.read_run)
    monkeypatch.setattr(inspection, "enter_worker", lambda limit: None)
    receive, send = MagicMock(), MagicMock()

    path = Path("snapshot.run.json")
    inspection._read_record(receive, send, path, inspection.PROCESS_MEMORY)
    assert steps.mock_calls == _relaxed_read(path)
    (reply,) = send.send_bytes.call_args_list
    assert json.loads(reply.args[0]) == {
        "error": [str(issue), "not-a-record", [issue.issue], 400, []]
    }
    receive.recv_bytes.assert_not_called()


def test_incomplete_worker_reply_still_times_out(monkeypatch):
    ended = Event()
    receive, process = Mock(), Mock(pid=None)

    def blocked_receive(limit):
        assert ended.wait(20)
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


def test_a_worker_that_has_just_exited_is_stopped_without_an_error(monkeypatch):
    process = Mock(pid=12345)
    process.is_alive.side_effect = [True, False]
    monkeypatch.setattr(_worker_limits.os, "getpgid", lambda pid: pid)
    refused = Mock(side_effect=PermissionError(1, "Operation not permitted"))
    monkeypatch.setattr(_worker_limits.os, "killpg", refused)

    _worker_limits.stop_worker(process)

    refused.assert_called_once()
    process.kill.assert_not_called()
    process.join.assert_called_once_with()
