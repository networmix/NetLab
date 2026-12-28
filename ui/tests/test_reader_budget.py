"""Study admission can use memory the operating system can reclaim."""

from pathlib import Path
from types import SimpleNamespace

from netlab_ui import _reader_budget as budget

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
    monkeypatch.setattr(budget.sys, "platform", "darwin")
    monkeypatch.setattr(budget.os, "sysconf", lambda _: page_size)
    monkeypatch.setattr(
        budget.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout=output)
    )

    assert budget.study_memory_budget() == 4 * GiB + 5 * GiB // 8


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
    monkeypatch.setattr(budget.sys, "platform", "linux")
    monkeypatch.setattr(Path, "read_text", lambda path: files[str(path)])

    assert budget.study_memory_budget() == 9 * GiB // 2


def test_truncated_memory_counter_is_unavailable(monkeypatch):
    monkeypatch.setattr(budget.sys, "platform", "linux")
    monkeypatch.setattr(Path, "read_text", lambda _: "MemAvailable:\n")

    assert budget.study_memory_budget() is None
