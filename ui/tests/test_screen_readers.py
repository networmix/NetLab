"""Warm readers reuse processes and keep failures local to one request."""

import os
import pickle
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from multiprocessing import active_children
from os import getpid
from pathlib import Path
from threading import Barrier, Event, Thread, current_thread
from time import monotonic, sleep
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


def test_a_reader_closes_while_another_process_starts(readers, tmp_path, monkeypatch):
    pid = ask(readers, tmp_path)
    killpg, waitpid = os.killpg, os.waitpid
    # Starting a process first collects every finished one, as active_children does.
    starting = Thread(target=active_children)
    collected = Event()

    def collect(child, flags):
        if current_thread() is not starting or child != pid:
            return waitpid(child, flags)
        found = waitpid(child, 0)
        collected.set()
        sleep(0.2)  # The other thread has the exit code and has not stored it yet.
        return found

    def kill(group, signal):
        killpg(group, signal)
        if group == pid:
            starting.start()
            assert collected.wait(timeout=10)

    monkeypatch.setattr(os, "waitpid", collect)
    monkeypatch.setattr(os, "killpg", kill)
    # Another memory limit replaces the idle reader.
    assert ask(readers, tmp_path, memory=inspection.SCREEN_MEMORY) != pid
    starting.join()


def test_a_reader_with_a_lost_exit_code_holds_the_pool_for_a_short_time(
    readers, tmp_path, monkeypatch
):
    pid = ask(readers, tmp_path)
    killpg = os.killpg

    def kill(group, signal):
        killpg(group, signal)
        if group == pid:
            os.waitpid(pid, 0)  # Nobody can read the exit code after this.

    monkeypatch.setattr(os, "killpg", kill)
    begun = monotonic()
    second = ask(readers, tmp_path, memory=inspection.SCREEN_MEMORY)
    assert second != pid and monotonic() - begun < 5
    assert ask(readers, tmp_path, memory=inspection.SCREEN_MEMORY) == second


def test_idle_pool_shrinks_but_keeps_three_workers(tmp_path, monkeypatch):
    monkeypatch.setattr(inspection, "_warm_inspect", _serve)
    monkeypatch.setattr(inspection, "worker_memory", lambda pid: pid or 0)
    pool = inspection.ScreenReaders(5, idle_limit=3)
    samples = []
    all_reading = Barrier(5, action=lambda: samples.append(pool.memory_in_use()))
    receive = inspection._receive_reply

    def wait_for_all(*args, **kwargs):
        all_reading.wait(timeout=10)
        return receive(*args, **kwargs)

    try:
        with monkeypatch.context() as parallel, ThreadPoolExecutor(5) as tabs:
            parallel.setattr(inspection, "_receive_reply", wait_for_all)
            requests = [tabs.submit(ask, pool, tmp_path) for _ in range(5)]
            readers = {request.result(timeout=15) for request in requests}
        assert len(readers) == 5
        ((busy, idle),) = samples
        assert set(busy) == readers and not idle
        remaining = readers & {child.pid for child in active_children()}
        assert len(remaining) == 3
        busy, idle = pool.memory_in_use()
        assert not busy and set(idle) == remaining
        assert ask(pool, tmp_path) in remaining
    finally:
        pool.close()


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


@dataclass
class _AllocatingRead:
    started: Path
    size: int

    def read(self):
        pid = getpid()
        self.started.write_text(str(pid))
        # Multiplication writes the pages. Keep them resident across the parent's poll.
        data = bytearray(b"\x01") * self.size
        if self.size > 1:
            sleep(1)
        assert data[-1] == 1
        return str(pid)


@pytest.mark.parametrize("warm", [False, True], ids=["cold", "lower-than-warm"])
def test_real_memory_limit_reaps_a_reader(tmp_path, monkeypatch, warm):
    # Leave room to import the SDK under RLIMIT_AS, independent of BLAS thread stacks.
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")
    limit = 512 * 1024**2
    readers = inspection.ScreenReaders(1)
    baseline = {child.pid for child in active_children()}
    started = tmp_path / "reader.pid"

    def request(size, memory):
        return inspection.inspect(
            "revision",
            _AllocatingRead(started, size),
            memory=memory,
            seconds=15,
            readers=readers,
        )

    def live_readers():
        return {child.pid for child in active_children()} - baseline

    warm_pid = None
    try:
        if warm:
            warm_pid = int(request(1, inspection.PROCESS_MEMORY)["sha256"])
            assert live_readers() == {warm_pid}
            started.unlink()

        with pytest.raises(WorkspaceError) as error:
            request(limit + 128 * 1024**2, limit)
        assert (error.value.code, error.value.status) == ("too_large", 413)
        failed_pid = int(started.read_text())
        assert failed_pid != warm_pid
        assert not live_readers()

        next_pid = int(request(1, limit)["sha256"])
        assert next_pid != failed_pid
        assert live_readers() == {next_pid}
    finally:
        readers.close()
    assert not live_readers()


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
