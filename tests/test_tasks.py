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


def test_crashed_worker_is_replaced():
    from pebble import ProcessExpired

    with TaskQueue() as queue:
        crashed = queue.submit(_crash, timeout=3)
        with pytest.raises(ProcessExpired):
            crashed.result()
        assert queue.submit(pow, 2, 5, timeout=3).result() == 32


def test_interrupted_normal_join_stops_and_rejoins(monkeypatch):
    steps = []
    error = KeyboardInterrupt()

    class Pool:
        def __init__(self, **options):
            pass

        def close(self):
            steps.append("close")

        def stop(self):
            steps.append("stop")

        def join(self):
            steps.append("join")
            if steps == ["close", "join"]:
                raise error

    monkeypatch.setattr("pebble.ProcessPool", Pool)
    with pytest.raises(KeyboardInterrupt) as caught, TaskQueue():
        pass
    assert caught.value is error
    assert steps == ["close", "join", "stop", "join"]
