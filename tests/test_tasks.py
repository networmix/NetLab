"""Process timeouts and worker recovery with engine-free callables."""

import time
from pathlib import Path

import pytest

from netlab.tasks import TaskQueue


def _late_write(path: Path) -> None:
    time.sleep(2)
    path.write_text("worker was not stopped")


def _crash() -> None:
    import os

    os._exit(3)


def test_timeout_stops_work_and_queue_recovers(tmp_path):
    marker = tmp_path / "late"
    with TaskQueue() as queue:
        timed = queue.submit(_late_write, marker, timeout=0.1)
        following = queue.submit(pow, 3, 4, timeout=3)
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
        crashed = queue.submit(_crash, timeout=3)
        with pytest.raises(ProcessExpired):
            crashed.result()
        assert queue.submit(pow, 2, 5, timeout=3).result() == 32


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
    import os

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
                    future.result(timeout=10)
            assert [f.result(timeout=10) for f in healthy] == [1, 2, 4, 8, 16]
