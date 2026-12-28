"""Limit the memory of a child process and of the processes that it starts.

On macOS the limit covers the resident memory of all of them together, which the
parent has to sample. Elsewhere it is the limit on address space that each process
inherits, so it applies to each of them separately.
"""

from __future__ import annotations

import ctypes
import os
import signal
import sys
from collections.abc import Iterable, Iterator
from contextlib import suppress
from functools import cache
from pathlib import Path
from time import monotonic, sleep
from typing import Any

from .errors import WorkspaceError

PROCESS_MEMORY = 3 * 1024**3
MIB = 1024**2
# Generating a map from the Census archives holds the roads of the whole country.
CENSUS_MEMORY = 12 * 1024**3
_MAX_GROUP_PROCESSES = 16
_EXIT_CODE_SECONDS = 1


def memory_label(memory: int) -> str:
    if memory >= 1024 * MIB:
        return f"{memory / (1024 * MIB):.2f}".rstrip("0").rstrip(".") + " GiB"
    return f"{memory // MIB} MiB"


class WorkerMemoryExceeded(WorkspaceError):
    """A monitored process or group ran out of its assigned memory."""

    def __init__(self, scope: str, memory: int) -> None:
        self.budget = memory
        self.scope = scope
        super().__init__(
            f"{scope} exceeded its {memory_label(memory)} memory budget.",
            code="too_large",
            status=413,
        )


def enter_worker(memory: int = PROCESS_MEMORY) -> None:
    os.setsid()
    if sys.platform != "darwin":
        import resource

        _, hard = resource.getrlimit(resource.RLIMIT_AS)
        if hard != resource.RLIM_INFINITY:
            memory = min(memory, hard)
        resource.setrlimit(resource.RLIMIT_AS, (memory, memory))


@cache
def _libproc() -> ctypes.CDLL:
    lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
    lib.proc_listpids.argtypes = [
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_int,
    ]
    lib.proc_listpids.restype = ctypes.c_int
    lib.proc_pidinfo.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_int,
    ]
    lib.proc_pidinfo.restype = ctypes.c_int
    lib.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    lib.proc_pid_rusage.restype = ctypes.c_int
    return lib


def worker_memory(pid: int | None) -> int:
    """Estimate one reader's resident memory outside the reclaimable file cache."""
    if pid is None:
        return 0
    if sys.platform == "darwin":
        # RUSAGE_INFO_V0 is a 16-byte UUID followed by ten uint64 counters.
        info = (ctypes.c_uint64 * 12)()
        if _libproc().proc_pid_rusage(pid, 0, ctypes.byref(info)) == 0:
            # The footprint can include compressed pages. Cap it at resident size.
            return min(info[8], info[9])
    elif sys.platform == "linux":
        try:
            return next(
                (
                    int(line.split()[1]) * 1024
                    for line in Path(f"/proc/{pid}/status").read_text().splitlines()
                    if line.startswith("RssAnon:")
                ),
                0,
            )
        except (OSError, ValueError, IndexError):
            return 0
    return 0


def check_worker(
    pid: int | None, memory: int = PROCESS_MEMORY, *, process_memory: int | None = None
) -> None:
    if pid is None:
        return
    if sys.platform == "linux" and process_memory is not None:
        # A per-process address-space ceiling by itself does not bound a batch.
        residents = (worker_memory(member) for member in _linux_group_members(pid))
        _check_residents(residents, memory, process_memory)
        return
    if sys.platform != "darwin":
        return
    lib = _libproc()
    members = (ctypes.c_int * (_MAX_GROUP_PROCESSES + 1))()
    # PROC_PGRP_ONLY restricts the scan to the operation's own descendants.
    length = lib.proc_listpids(2, pid, members, ctypes.sizeof(members))
    if length < 0:
        raise WorkspaceError(
            "The local process group could not be inspected.", code="failed", status=500
        )
    if length == 0:
        return
    count = length // ctypes.sizeof(ctypes.c_int)
    if count > _MAX_GROUP_PROCESSES:
        raise WorkspaceError(
            f"The local operation exceeded its {_MAX_GROUP_PROCESSES}-process limit.",
            code="too_large",
            status=413,
        )
    residents = []
    for member in members[:count]:
        if not member:
            continue
        # proc_taskinfo contains six 64-bit counters followed by twelve 32-bit
        # fields. The second counter is the resident size in bytes.
        task = (ctypes.c_uint64 * 12)()
        if lib.proc_pidinfo(member, 4, 0, task, ctypes.sizeof(task)) == ctypes.sizeof(
            task
        ):
            residents.append(task[1])
    _check_residents(residents, memory, process_memory)


def _linux_group_members(group: int) -> Iterator[int]:
    for path in Path("/proc").iterdir():
        if not path.name.isdecimal():
            continue
        try:
            # comm can contain spaces and parentheses.
            fields = (path / "stat").read_text().rsplit(")", 1)[-1].split()
            if int(fields[2]) == group:
                yield int(path.name)
        except (OSError, ValueError, IndexError):
            continue


def _check_residents(
    residents: Iterable[int], memory: int, process_memory: int | None
) -> None:
    total = 0
    for resident in residents:
        if process_memory is not None and resident > process_memory:
            raise WorkerMemoryExceeded("A local process", process_memory)
        total += resident
    if total > memory:
        raise WorkerMemoryExceeded("The local operation", memory)


def stop_worker(process: Any) -> None:
    if process.is_alive():
        # macOS refuses a signal to a group whose processes have just exited.
        with suppress(ProcessLookupError, PermissionError):
            if os.getpgid(process.pid) == process.pid:
                os.killpg(process.pid, signal.SIGKILL)
        if process.is_alive():
            process.kill()
        process.join()


def close_worker(process: Any) -> None:
    """Stop a process and release it, without an error if its exit code is missing."""
    stop_worker(process)
    # Another thread that starts a process also collects finished ones. Until it
    # stores the exit code, this process counts as running and close() refuses.
    # Callers can hold the lock of a pool, so the wait is short. A process whose code
    # comes later is released when another one starts. If the code is lost, Python
    # keeps the ended process in its list of children, with two open descriptors.
    until = monotonic() + _EXIT_CODE_SECONDS
    while process.is_alive():
        if monotonic() >= until:
            return
        sleep(0.001)
    process.close()
