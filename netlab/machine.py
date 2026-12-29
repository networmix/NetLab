"""What this machine has free, and how many tasks may use it at the same time."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path

_GIB = 1024**3
_FOREGROUND_MEMORY = 2 * _GIB
# What tasks share if the system does not say how much memory is free.
_UNMEASURED_MEMORY = 3 * _GIB
# A map from Census data needs this much. It is the largest need known before a task runs.
_UNKNOWN_NEED = 12 * _GIB
_LEAST_NEED = _GIB
_FIRST_TASKS = 4
# A 49 MiB Interconnect record peaked at 754 MiB while it was checked and summarized.
_RECORD_EXPANSION = 20
# A 497 MiB record peaked at 5.55 GiB, about 11.4 times its size. Allow about 30% more.
_LARGE_RECORD_EXPANSION = 15


@dataclass(frozen=True, slots=True)
class Limits:
    """How many tasks run at the same time, and what they share.

    ``first`` tasks start. With a ``memory`` to share, each finished task makes room
    for one more, up to ``most``, as long as that many tasks of the largest size seen,
    with a half added, fit into it. The threads of all tasks stay within ``processors``.
    """

    first: int
    most: int
    processors: int
    memory: int | None = None

    def tasks(self, finished: int = 0, peak: int = 0) -> int:
        """How many tasks may run now, if the largest took ``peak`` bytes so far."""
        if self.memory is None or not peak:
            return self.first
        fitting = self.memory // max(_LEAST_NEED, peak * 3 // 2)
        return max(1, min(self.most, self.first + finished, fitting))

    def threads(self, tasks: int, busy: int) -> int:
        """The threads of a task beside ``busy`` ones, if ``tasks`` of them may run."""
        return max(1, min(self.processors // tasks, self.processors - busy))

    def __str__(self) -> str:
        if self.memory is None:
            return f"{self.first} at a time"
        plural = "" if self.processors == 1 else "s"
        room = (
            f"{self.processors} processor{plural} and "
            f"{self.memory / _GIB:.0f} GiB to share"
        )
        if self.first == self.most:
            return f"{self.first} at a time ({room})"
        return (
            f"{self.first} at a time, then up to {self.most} as memory allows ({room})"
        )


def fixed_limits(tasks: int) -> Limits:
    """Limits for a number of tasks that the caller has chosen."""
    return Limits(tasks, tasks, available_processors())


def shared_limits(
    count: int, *, most: int | None = None, need: int | None = None
) -> Limits:
    """Limits for ``count`` tasks that leave the machine usable for other work.

    Several tasks leave one processor and half of the free memory. If ``need``, the
    memory of a task, is not known, a few start and show what they need.
    """
    processors = available_processors()
    if count > 1:
        processors = max(1, processors - 1)
    available = available_memory()
    memory = (
        _UNMEASURED_MEMORY if available is None else max(_LEAST_NEED, available // 2)
    )
    top = max(1, min(count, processors, count if most is None else most))
    if need is not None:
        top = max(1, min(top, memory // need))
        return Limits(top, top, processors)
    first = max(1, min(top, _FIRST_TASKS, memory // _UNKNOWN_NEED))
    return Limits(first, top, processors, memory)


def reading_limits(sizes: Collection[int]) -> Limits:
    """How many saved records of these file sizes to read at once."""
    need = max(_LEAST_NEED, record_memory(max(sizes, default=0)))
    return shared_limits(len(sizes), need=need)


def record_memory(file_size: int) -> int:
    """The memory to check a saved record of this size and take its numbers."""
    small = min(3 * _GIB, max(_GIB // 2, _RECORD_EXPANSION * file_size))
    return max(small, _LARGE_RECORD_EXPANSION * file_size)


def available_processors() -> int:
    """The processors that this process may use."""
    if (affinity := getattr(os, "sched_getaffinity", None)) is not None:
        return len(affinity(0))
    return getattr(os, "process_cpu_count", os.cpu_count)() or 1


def peak_memory() -> int:
    """The most memory that this process has had, or 0 if the system does not say."""
    try:
        import resource
    except ImportError:
        return 0
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def _mac_memory_available() -> int:
    result = subprocess.run(
        ["/usr/bin/vm_stat"], capture_output=True, text=True, timeout=0.5, check=True
    )
    counters = {}
    for line in result.stdout.splitlines():
        name, _, count = line.partition(":")
        if name in {
            "Pages free",
            "Pages purgeable",
            "File-backed pages",
        }:
            counters[name] = int(count.strip().rstrip("."))
    pages = (
        counters["Pages free"]
        + counters.get("Pages purgeable", 0)
        + counters.get("File-backed pages", 0)
    )
    return pages * os.sysconf("SC_PAGE_SIZE")


def _inactive_file(group: Path) -> int:
    try:
        return next(
            (
                int(line.split()[1])
                for line in (group / "memory.stat").read_text().splitlines()
                if line.startswith("inactive_file ")
            ),
            0,
        )
    except FileNotFoundError:
        return 0


def _linux_memory_available() -> int:
    available = next(
        int(line.split()[1]) * 1024
        for line in Path("/proc/meminfo").read_text().splitlines()
        if line.startswith("MemAvailable:")
    )
    # A cgroup may give the server less memory than the whole machine.
    root = Path("/sys/fs/cgroup")
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        if line.startswith("0::"):
            group = root / line[3:].lstrip("/")
            while group.is_relative_to(root):
                try:
                    ceiling = (group / "memory.max").read_text().strip()
                    if ceiling != "max":
                        current = int((group / "memory.current").read_text())
                        current = max(0, current - _inactive_file(group))
                        available = min(available, int(ceiling) - current)
                except FileNotFoundError:
                    pass
                group = group.parent
            break
    return available


def available_memory() -> int | None:
    """Free memory beyond a reserve for foreground work, or None without a counter."""
    try:
        if sys.platform == "darwin":
            available = _mac_memory_available()
        elif sys.platform == "linux":
            available = _linux_memory_available()
        else:
            return None
    except (
        OSError,
        ValueError,
        LookupError,
        StopIteration,
        subprocess.SubprocessError,
    ):
        return None
    return available - _FOREGROUND_MEMORY
