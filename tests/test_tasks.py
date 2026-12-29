"""Process timeouts and worker recovery with engine-free callables."""

import atexit
import gc
import os
import signal
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path

import pytest

import netlab.tasks as tasks
from netlab.tasks import TaskQueue, early_worker


def _late_write(path: Path) -> None:
    time.sleep(2)
    path.write_text("worker was not stopped")


def _crash() -> None:
    os._exit(3)


def test_old_generation_threshold_is_local_to_worker():
    original = gc.get_threshold()
    with TaskQueue() as queue:
        threshold = queue.submit(gc.get_threshold).result(timeout=25)
        assert threshold[2] == 200
        assert gc.get_threshold() == original
    assert gc.get_threshold() == original


def _imported(name: str) -> tuple[int, bool]:
    return os.getpid(), name in sys.modules


def test_next_queue_takes_an_early_worker():
    with early_worker("no_such_module", "colorsys"):
        with TaskQueue() as queue:
            first, imported = queue.submit(_imported, "colorsys").result(timeout=25)
            assert imported
            assert queue.submit(os.getpid).result(timeout=25) == first
        with TaskQueue() as queue:
            assert queue.submit(os.getpid).result(timeout=25) != first


def test_unused_early_worker_stops_with_its_caller():
    with pytest.raises(ValueError, match="mistake"), early_worker("colorsys"):
        (worker,) = tasks._early
        raise ValueError("mistake")
    assert not tasks._early and worker[0].exitcode == -signal.SIGKILL


@pytest.mark.skipif(not hasattr(os, "killpg"), reason="needs process groups")
def test_interrupt_during_an_early_start_is_quiet(tmp_path):
    script = tmp_path / "early.py"
    script.write_text(
        """import os, signal, time
from netlab.tasks import early_worker
if __name__ == "__main__":
    try:
        with early_worker("netlab.jobs"):
            os.killpg(0, signal.SIGINT)
            time.sleep(20)
    except KeyboardInterrupt:
        print("interrupted")
"""
    )
    result = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        timeout=15,
        start_new_session=True,
        # A shell can start a job in the background with the signal ignored.
        preexec_fn=lambda: signal.signal(signal.SIGINT, signal.default_int_handler),
    )
    assert (result.returncode, result.stdout, result.stderr) == (0, "interrupted\n", "")


@pytest.mark.skipif(not hasattr(os, "killpg"), reason="needs process groups")
def test_interrupt_right_after_an_early_start_stops_a_worker_that_still_imports(
    tmp_path,
):
    (tmp_path / "held.py").write_text("import time\ntime.sleep(60)\n")
    script = tmp_path / "early.py"
    script.write_text(
        """import os, signal
from multiprocessing.context import SpawnProcess
from netlab.tasks import early_worker
start = SpawnProcess.start
def interrupted(process):
    start(process)
    print(process.pid, flush=True)
    os.killpg(0, signal.SIGINT)
if __name__ == "__main__":
    SpawnProcess.start = interrupted
    try:
        with early_worker("held"):
            print("not interrupted")
    except KeyboardInterrupt:
        print("interrupted")
"""
    )
    result = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        timeout=15,
        start_new_session=True,
        # A shell can start a job in the background with the signal ignored.
        preexec_fn=lambda: signal.signal(signal.SIGINT, signal.default_int_handler),
    )
    pid, outcome = result.stdout.split()
    assert (result.returncode, outcome, result.stderr) == (0, "interrupted", "")
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid), 0)


def test_timeout_stops_work_and_queue_recovers(tmp_path):
    marker = tmp_path / "late"
    with TaskQueue() as queue:
        timed = queue.submit(_late_write, marker, timeout=0.1)
        following = queue.submit(pow, 3, 4, timeout=20)
        with pytest.raises(TimeoutError):
            timed.result()
        assert following.result() == 81
    time.sleep(2.1)
    assert not marker.exists()


@pytest.mark.parametrize("status_available", [True, False])
def test_crashed_worker_is_replaced(monkeypatch, status_available):
    from multiprocessing.process import BaseProcess

    from pebble import ProcessExpired

    if not status_available:
        monkeypatch.setattr(BaseProcess, "exitcode", property(lambda self: None))

    with TaskQueue() as queue:
        crashed = queue.submit(_crash, timeout=20)
        with pytest.raises(ProcessExpired):
            crashed.result()
        assert queue.submit(pow, 2, 5, timeout=20).result() == 32


def test_interrupted_normal_join_stops_and_rejoins(monkeypatch):
    steps = []
    error = KeyboardInterrupt()

    def shutdown(self, *, cancel_futures):
        steps.append(cancel_futures)
        if not cancel_futures:
            raise error

    monkeypatch.setattr("netlab.tasks.ThreadPoolExecutor.shutdown", shutdown)
    with pytest.raises(KeyboardInterrupt) as caught, TaskQueue():
        pass
    assert caught.value is error
    assert steps == [False, True]


def _exit_on_receive():
    os._exit(17)


class _LostBeforeAck:
    def __reduce__(self):
        return _exit_on_receive, ()


def test_workers_lost_while_receiving_only_fail_assigned_tasks():
    from pebble import ProcessExpired

    with TaskQueue(4) as queue:
        for count in (4, 1, 3, 4):
            lost = [queue.submit(str, _LostBeforeAck()) for _ in range(count)]
            healthy = [queue.submit(pow, 2, i) for i in range(5)]
            for future in lost:
                with pytest.raises(ProcessExpired):
                    future.result(timeout=25)
            assert [f.result(timeout=25) for f in healthy] == [1, 2, 4, 8, 16]


def _hang(finished: Path) -> None:
    finished.touch()
    time.sleep(60)


def _hang_at_exit(finished: Path) -> int:
    atexit.register(_hang, finished)
    return os.getpid()


def test_worker_that_hangs_at_its_exit_is_stopped(tmp_path):
    finished = tmp_path / "finished"
    with TaskQueue() as queue:
        worker = queue.submit(_hang_at_exit, finished).result(timeout=25)
        started = time.monotonic()
    assert time.monotonic() - started < 10
    assert finished.exists()
    with pytest.raises(ProcessLookupError):
        os.kill(worker, 0)


def _leave_helper(folder: Path) -> None:
    helper = os.fork()
    if helper == 0:
        try:
            end = time.monotonic() + 25
            while not (folder / "release").exists() and time.monotonic() < end:
                time.sleep(0.05)
            (folder / "finished").touch()
        finally:
            os._exit(0)
    (folder / "helper").write_text(str(helper))
    os._exit(9)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires fork")
def test_dead_worker_does_not_wait_for_its_helper(tmp_path):
    from pebble import ProcessExpired

    with TaskQueue() as queue:
        try:
            lost = queue.submit(_leave_helper, tmp_path)
            with pytest.raises(ProcessExpired):
                lost.result(timeout=25)
            assert queue.submit(pow, 2, 5).result(timeout=25) == 32
            assert not (tmp_path / "finished").exists()
        finally:
            (tmp_path / "release").touch()
    # The queue kills the helper if it meets the worker before its last moment.
    helper = int((tmp_path / "helper").read_text())
    end = time.monotonic() + 20
    while _runs(helper) and time.monotonic() < end:
        time.sleep(0.05)
    assert not _runs(helper)


def _start_family(folder: Path) -> None:
    """Start a child with a child of its own, and go on with them."""
    inner = (
        "import os, sys, time;"
        "print(os.getpid(), file=open(sys.argv[1], 'w'), flush=True); time.sleep(60)"
    )
    outer = (
        "import subprocess, sys, time;"
        "subprocess.Popen([sys.executable, '-c', *sys.argv[1:]]); time.sleep(60)"
    )
    command = [sys.executable, "-c", outer, inner, str(folder / "inner")]
    child = subprocess.Popen(command)
    (folder / "child").write_text(str(child.pid))
    time.sleep(60)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires process signals")
@pytest.mark.parametrize("ending", ["deadline", "kill", "interrupt"])
def test_a_stopped_task_takes_the_processes_that_it_started_with_it(tmp_path, ending):
    own = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    pids = [tmp_path / "child", tmp_path / "inner"]
    try:
        with suppress(KeyboardInterrupt), TaskQueue(2) as queue:
            beside = queue.submit(time.sleep, 0.1)
            limit = 5 if ending == "deadline" else None
            task = queue.submit(_start_family, tmp_path, timeout=limit)
            until = time.monotonic() + 20
            while time.monotonic() < until and not all(
                path.exists() and path.read_text() for path in pids
            ):
                time.sleep(0.02)
            family = [int(path.read_text()) for path in pids]
            beside.result(timeout=20)
            if ending == "interrupt":
                raise KeyboardInterrupt
            if ending == "kill":
                queue.kill()
            assert task.exception(timeout=20) is not None
        until = time.monotonic() + 10
        for pid in family:
            while _runs(pid) and time.monotonic() < until:
                time.sleep(0.02)
            assert not _runs(pid)
        assert own.poll() is None
    finally:
        own.kill()
        own.wait()


def _runs(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _fail_in_worker() -> None:
    raise ValueError("worker failed")


def test_worker_traceback_is_preserved_as_cause():
    with TaskQueue() as queue:
        with pytest.raises(ValueError, match="worker failed") as caught:
            queue.submit(_fail_in_worker).result(timeout=25)
    assert "in _fail_in_worker" in str(caught.value.__cause__)
