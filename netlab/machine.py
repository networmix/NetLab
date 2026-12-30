"""What this machine has free, and how many tasks may use it at the same time."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from collections.abc import Collection
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath

_GIB = 1024**3
_FOREGROUND_MEMORY = 2 * _GIB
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
    for one more, up to ``most``, while so many tasks of the largest size seen fit into
    it. That needs no margin of its own: ``memory`` is half of what was free at the start,
    and the other half is the margin. The threads of all tasks stay within ``processors``.
    """

    first: int
    most: int
    processors: int
    memory: int | None = None
    _time_ranges: bool = True

    def tasks(self, finished: int = 0, peak: int = 0) -> int:
        """How many tasks may run now, if the largest took ``peak`` bytes so far."""
        if self.memory is None or not peak:
            return self.first
        return max(1, min(self.most, self.first + finished, self.memory // peak))

    def at_most(self, tasks: int) -> Limits:
        """These limits after so many tasks turned out to be all that fit."""
        return replace(self, first=min(self.first, tasks), most=tasks)

    def threads(self, tasks: int, busy: int) -> int:
        """The threads of a task beside ``busy`` ones, if ``tasks`` of them may run."""
        return max(1, min(self.processors // tasks, self.processors - busy))

    def __str__(self) -> str:
        if self.memory is None:
            return f"{self.first} at a time"
        if not self.memory:
            return f"{self.first} at a time (no free memory to share)"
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
    count: int,
    *,
    most: int | None = None,
    need: int | None = None,
    reserved: int = 0,
    time_ranges: bool = False,
) -> Limits:
    """Limits for ``count`` tasks that leave the machine usable for other work.

    Several tasks leave one processor and half of the free memory without what is
    ``reserved``. If ``need``, the memory of a task, is not known, a few start and show
    what they need. One task runs at a time if the free memory is not known.
    With ``time_ranges``, a row can use spare places for ranges of its time runs.
    """
    processors = available_processors()
    if count > 1:
        processors = max(1, processors - 1)
    memory = max(0, (available_memory() or 0) - reserved) // 2
    tasks = max(1, processors - (count == 1)) if time_ranges else count
    top = max(1, min(tasks, processors, tasks if most is None else most))
    if need is not None or not memory:
        top = max(1, min(top, memory // (need or _UNKNOWN_NEED)))
        return Limits(top, top, processors, memory)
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
    """The processors available to this process within its affinity and CPU quota."""
    try:
        if (affinity := getattr(os, "sched_getaffinity", None)) is not None:
            processors = len(affinity(0)) or 1
        else:
            processors = getattr(os, "process_cpu_count", os.cpu_count)() or 1
    except OSError:
        processors = os.cpu_count() or 1
    if sys.platform == "linux":
        with suppress(OSError, ValueError, LookupError):
            old, groups = _control_groups("cpu")
            for group in groups:
                with suppress(OSError, ValueError):
                    if (ceiling := _group_processors(old, group)) is not None:
                        processors = min(processors, ceiling)
    return processors


def _group_processors(old: bool, group: Path) -> int | None:
    if old:
        quota = (group / "cpu.cfs_quota_us").read_text().strip()
        if quota == "-1":
            return None
        period = (group / "cpu.cfs_period_us").read_text()
    else:
        quota, period = (group / "cpu.max").read_text().split()
        if quota == "max":
            return None
    quota_us, period_us = int(quota), int(period)
    if quota_us <= 0 or period_us <= 0:
        return None
    return max(1, quota_us // period_us)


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


def _control_groups(controller: str) -> tuple[bool, list[Path]]:
    """The control groups that limit this process, and whether they are of version 1.

    The inner group comes first. An error means that there may be a limit out of sight.
    """
    place = None
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        _, controllers, path = line.split(":", 2)
        if controller in controllers.split(","):
            place = True, path
            break
        if not controllers:
            place = False, path
    if place is None:
        return False, []
    old, path = place
    inner = PurePosixPath(path)
    mounts = []
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        fields, _, system = line.partition(" - ")
        kind, _, options = system.split(" ", 2)
        if kind != ("cgroup" if old else "cgroup2") or (
            old and controller not in options.split(",")
        ):
            continue
        # The kernel writes a space in a path as \040, and so on.
        root, mount = (
            re.sub(r"\\([0-7]{3})", lambda code: chr(int(code[1], 8)), field)
            for field in fields.split()[3:5]
        )
        # A mount can show only a part of the groups, as in a container.
        if ".." not in inner.parts and inner.is_relative_to(root):
            mounts.append((len(root), Path(mount), inner.relative_to(root)))
    if not mounts:
        raise LookupError(f"The {controller} group of this process is not in sight")
    # The mount that starts nearest to the top shows the most limits.
    _, top, group = min(mounts)
    return old, [top / group, *(top / one for one in group.parents)]


def _group_memory(old: bool, group: Path) -> int | None:
    """The memory that a control group leaves, or None if it has no limit."""
    limit, usage, cache = (
        ("memory.limit_in_bytes", "memory.usage_in_bytes", "total_inactive_file")
        if old
        else ("memory.max", "memory.current", "inactive_file")
    )
    try:
        ceiling = (group / limit).read_text().strip()
    except FileNotFoundError:
        return None
    if ceiling == "max":
        return None
    used = int((group / usage).read_text())
    with suppress(FileNotFoundError):
        for line in (group / "memory.stat").read_text().splitlines():
            name, _, size = line.partition(" ")
            if name == cache:
                used = max(0, used - int(size))
    return int(ceiling) - used


def _linux_memory_available() -> int:
    available = next(
        int(line.split()[1]) * 1024
        for line in Path("/proc/meminfo").read_text().splitlines()
        if line.startswith("MemAvailable:")
    )
    # A control group may give this process less memory than the machine has.
    old, groups = _control_groups("memory")
    left = (_group_memory(old, group) for group in groups)
    return min([available, *(size for size in left if size is not None)])


def available_memory() -> int | None:
    """Free memory beyond a reserve for foreground work, or None if it is not known.

    It is below zero while other work uses the reserve.
    """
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
