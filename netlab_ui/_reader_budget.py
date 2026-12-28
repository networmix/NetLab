"""Estimate how many saved Study rows can be read in the background."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from ._worker_limits import PROCESS_MEMORY

MAX_STUDY_READERS = 8
_FOREGROUND_MEMORY = 2 * 1024**3
# Keep 1 GiB for foreground work when admitting the original three readers.
STUDY_BASELINE_MEMORY_ALLOWANCE = 1024**3
_MIN_ROW_MEMORY = 512 * 1024**2
# A 49 MiB Interconnect row peaked at 754 MiB while it was checked and summarized.
_SMALL_ROW_EXPANSION = 20
# Results peaked at 5.55 GiB while reading a 497 MiB record (about 11.4 times
# the saved size). Allow about 30% more for large record readers.
_LARGE_RECORD_EXPANSION = 15


def study_reader_limit() -> int:
    """Leave a processor for foreground requests, within the machine's CPU set."""
    process_cpu_count = getattr(os, "process_cpu_count", None)
    get_affinity = getattr(os, "sched_getaffinity", None)
    if process_cpu_count is not None:
        processors = process_cpu_count()
    elif get_affinity is not None:
        processors = len(get_affinity(0))
    else:
        processors = os.cpu_count()
    return max(1, min(MAX_STUDY_READERS, (processors or 1) - 1))


def record_reader_memory(file_size: int, *, limit: int) -> int:
    return min(limit, _LARGE_RECORD_EXPANSION * file_size)


def study_row_memory(file_size: int, *, limit: int = PROCESS_MEMORY) -> int:
    """Reserve enough memory for a Study reader before admitting more rows."""
    small_row = min(
        PROCESS_MEMORY, max(_MIN_ROW_MEMORY, _SMALL_ROW_EXPANSION * file_size)
    )
    return max(min(limit, small_row), record_reader_memory(file_size, limit=limit))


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


def study_memory_budget() -> int | None:
    """Available memory minus the foreground reserve, or None without a counter."""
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
