"""How many tasks run at once follows from free memory and processors."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from netlab import machine

GiB = 1024**3


def test_mac_memory_counts_cached_pages_once(monkeypatch):
    page_size = 16 * 1024
    counters = {
        "Pages free": GiB // 2,
        "Pages speculative": GiB // 8,
        "Pages purgeable": GiB // 4,
        "File-backed pages": 6 * GiB,
    }
    output = "\n".join(
        f"{name}: {size // page_size}." for name, size in counters.items()
    )
    monkeypatch.setattr(machine.sys, "platform", "darwin")
    monkeypatch.setattr(machine.os, "sysconf", lambda _: page_size)
    monkeypatch.setattr(
        machine.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(stdout=output),
    )

    assert machine.available_memory() == 4 * GiB + 3 * GiB // 4


def test_cgroup_budget_excludes_inactive_file_cache(monkeypatch):
    files = {
        "/proc/meminfo": f"MemAvailable: {16 * GiB // 1024} kB\n",
        "/proc/self/cgroup": "0::/work/ui\n",
        "/sys/fs/cgroup/work/ui/memory.max": "max\n",
        "/sys/fs/cgroup/work/memory.max": f"{8 * GiB}\n",
        "/sys/fs/cgroup/work/memory.current": f"{15 * GiB // 2}\n",
        "/sys/fs/cgroup/work/memory.stat": f"file {7 * GiB}\ninactive_file {6 * GiB}\n",
        "/sys/fs/cgroup/memory.max": "max\n",
    }
    monkeypatch.setattr(machine.sys, "platform", "linux")
    monkeypatch.setattr(Path, "read_text", lambda path: files[str(path)])

    assert machine.available_memory() == 9 * GiB // 2


def test_truncated_memory_counter_is_unavailable(monkeypatch):
    monkeypatch.setattr(machine.sys, "platform", "linux")
    monkeypatch.setattr(Path, "read_text", lambda _: "MemAvailable:\n")

    assert machine.available_memory() is None


@pytest.mark.parametrize(
    ("processors", "free", "count", "first", "most", "threads"),
    [
        (28, 200, 20, 4, 20, 6),
        (28, 200, 2, 2, 2, 13),
        (28, 200, 1, 1, 1, 28),
        (28, 14, 20, 1, 20, 27),
        (4, 200, 20, 3, 3, 1),
        (2, 200, 20, 1, 1, 1),
        (1, 200, 20, 1, 1, 1),
        (28, 0.5, 20, 1, 20, 27),
        (28, None, 20, 1, 20, 27),
    ],
)
def test_shared_limits_leave_the_machine_usable(
    monkeypatch, processors, free, count, first, most, threads
):
    monkeypatch.setattr(machine, "available_processors", lambda: processors)
    monkeypatch.setattr(machine, "available_memory", lambda: free and int(free * GiB))
    limits = machine.shared_limits(count)
    assert (limits.first, limits.most) == (first, most)
    assert limits.threads(limits.tasks(), 0) == threads


def test_finished_tasks_make_room_until_the_memory_is_shared_out():
    limits = machine.Limits(first=2, most=8, processors=9, memory=12 * GiB)
    assert [limits.tasks(finished, GiB) for finished in (0, 1, 3, 20)] == [2, 3, 5, 8]
    assert limits.tasks(20, 2 * GiB) == 4
    assert limits.tasks(20, 100 * GiB) == 1
    # A small task does not promise that the next ones are smaller still.
    assert machine.Limits(1, 8, 9, 3 * GiB).tasks(20, 1) == 3


def test_a_known_need_sets_the_number_of_tasks(monkeypatch):
    monkeypatch.setattr(machine, "available_processors", lambda: 28)
    monkeypatch.setattr(machine, "available_memory", lambda: 20 * GiB)
    counts = [machine.shared_limits(9, need=need * GiB).first for need in (1, 4, 30)]
    assert counts == [9, 2, 1]
    sizes = [machine.record_memory(size * 1024**2) // 1024**2 for size in (1, 50, 500)]
    assert sizes == [512, 1000, 7500]
    counts = [
        machine.reading_limits([1, size * 1024**2] * 6).first for size in (1, 100, 500)
    ]
    assert counts == [10, 5, 1]
    assert machine.reading_limits([]).first == 1
