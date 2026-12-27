"""Warm readers reuse processes and keep failures local to one request."""

import pickle
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from multiprocessing import active_children
from pathlib import Path
from sys import platform
from threading import Event
from time import sleep
from types import SimpleNamespace
from weakref import ref

import pytest

from netlab_ui import _inspection as inspection
from netlab_ui.errors import WorkspaceError


def _serve(pipe, memory):
    import os
    import pickle
    from time import sleep

    inspection.enter_worker(memory)
    with pipe:
        while True:
            operation, values, staging = pickle.loads(pipe.recv_bytes())
            if operation == "hang":
                Path(values[0]).touch()
                sleep(60)
            if operation == "row":
                Path(values[0]).touch()
                sleep(0.1)
            if operation == "die":
                os._exit(7)
            pipe.send_bytes(inspection._encode({"value": {"pid": os.getpid()}}))


@pytest.fixture
def readers(monkeypatch):
    monkeypatch.setattr(inspection, "_warm_inspect", _serve)
    pool = inspection.ScreenReaders(1)
    try:
        yield pool
    finally:
        pool.close()


def ask(
    readers, tmp_path, operation="plan", *, seconds=10, memory=inspection.PROCESS_MEMORY
):
    return readers.exchange(
        operation,
        (tmp_path / "entered",),
        str(tmp_path),
        closing=lambda: False,
        memory=memory,
        seconds=seconds,
    )["value"]["pid"]


def test_reuses_worker_and_recovers_after_exit(readers, tmp_path):
    pid = ask(readers, tmp_path)
    assert ask(readers, tmp_path) == pid
    with pytest.raises(WorkspaceError) as error:
        ask(readers, tmp_path, "die")
    assert error.value.code == "failed"
    assert ask(readers, tmp_path) != pid


class _CommandData:
    pass


def test_worker_releases_command_and_cycles_before_receiving_again(monkeypatch):
    live = []

    def receive():
        if live:
            assert [reference() is None for reference in live] == [True, True]
            raise EOFError
        return pickle.dumps(("screen_summary", (_CommandData(),), "staging"))

    def answer(pipe, operation, values, memory, staging):
        model = _CommandData()
        model.cycle = model
        live.extend((ref(values[0]), ref(model)))

    pipe = nullcontext()
    monkeypatch.setattr(pipe, "recv_bytes", receive, raising=False)
    monkeypatch.setattr(inspection, "enter_worker", lambda memory: None)
    monkeypatch.setattr(
        inspection, "Thread", lambda **_: SimpleNamespace(start=lambda: None)
    )
    monkeypatch.setattr(inspection, "_answer", answer)
    inspection._warm_inspect(pipe, inspection.PROCESS_MEMORY)


def test_reaps_a_hung_worker_and_bounds_waiting_tabs(readers, tmp_path):
    pid = ask(readers, tmp_path)
    with ThreadPoolExecutor(max_workers=9) as tabs:
        hanging = tabs.submit(ask, readers, tmp_path, "hang", seconds=2)
        import time

        deadline = time.monotonic() + 1
        while not (tmp_path / "entered").exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert (tmp_path / "entered").exists()
        waiting = [tabs.submit(ask, readers, tmp_path, seconds=0.1) for _ in range(8)]
        for request in waiting:
            with pytest.raises(WorkspaceError) as error:
                request.result(timeout=3)
            assert error.value.code == "timeout"
        with pytest.raises(WorkspaceError) as error:
            hanging.result(timeout=4)
        assert error.value.code == "timeout"
    assert ask(readers, tmp_path) != pid


def test_a_page_does_not_wait_for_all_rows_of_a_study(readers, tmp_path):
    """Rows follow each other at once, and a page that asks meanwhile is next."""
    order = []

    def rows():
        for name in range(12):
            ask(readers, tmp_path, "row")
            order.append(name)

    with ThreadPoolExecutor(max_workers=2) as tabs:
        reading = tabs.submit(rows)
        while not (tmp_path / "entered").exists():
            sleep(0.01)
        ask(readers, tmp_path)
        order.append("page")
        reading.result(timeout=10)
    assert order.index("page") <= 2


def test_memory_failure_discards_the_process(readers, tmp_path, monkeypatch):
    pid = ask(readers, tmp_path)

    def check_worker(pid, memory):
        raise WorkspaceError("Memory limit reached.", code="too_large", status=413)

    with monkeypatch.context() as cap:
        cap.setattr(inspection, "check_worker", check_worker)
        with pytest.raises(WorkspaceError) as error:
            ask(readers, tmp_path)
        assert error.value.code == "too_large"
    assert ask(readers, tmp_path) != pid


@pytest.mark.skipif(platform != "darwin", reason="macOS samples resident memory")
def test_real_resident_limit_reaps_a_reader(readers, tmp_path):
    with pytest.raises(WorkspaceError) as error:
        ask(readers, tmp_path, memory=1024**2)
    assert error.value.code == "too_large"
    assert ask(readers, tmp_path) in {child.pid for child in active_children()}


def test_stop_reaps_idle_worker(readers, tmp_path):
    pid = ask(readers, tmp_path)
    assert pid in {child.pid for child in active_children()}
    readers.close()
    assert pid not in {child.pid for child in active_children()}


def test_stop_reaps_active_worker(readers, tmp_path, monkeypatch):
    entered = Event()
    receive = inspection._receive_reply

    def observe(*args, **kwargs):
        entered.set()
        return receive(*args, **kwargs)

    monkeypatch.setattr(inspection, "_receive_reply", observe)
    with ThreadPoolExecutor() as tabs:
        result = tabs.submit(ask, readers, tmp_path, "hang")
        assert entered.wait(5)
        readers.close()
        with pytest.raises(WorkspaceError) as error:
            result.result(timeout=2)
        assert error.value.code == "closed"
    with pytest.raises(WorkspaceError) as error:
        ask(readers, tmp_path)
    assert error.value.code == "closed"
