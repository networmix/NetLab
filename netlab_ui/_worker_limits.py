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
from contextlib import suppress
from functools import cache
from typing import Any

from .errors import WorkspaceError

PROCESS_MEMORY = 3 * 1024**3
# Generating a map from the Census archives holds the roads of the whole country.
CENSUS_MEMORY = 12 * 1024**3
_MAX_GROUP_PROCESSES = 16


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
    return lib


def check_worker(
    pid: int | None, memory: int = PROCESS_MEMORY, *, process_memory: int | None = None
) -> None:
    if pid is None or sys.platform != "darwin":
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
    total = 0
    for member in members[:count]:
        if not member:
            continue
        # proc_taskinfo contains six 64-bit counters followed by twelve 32-bit
        # fields. The second counter is the resident size in bytes.
        task = (ctypes.c_uint64 * 12)()
        if lib.proc_pidinfo(member, 4, 0, task, ctypes.sizeof(task)) == ctypes.sizeof(
            task
        ):
            resident = task[1]
            if process_memory is not None and resident > process_memory:
                raise WorkspaceError(
                    f"A local process exceeded its {process_memory}-byte memory budget.",
                    code="too_large",
                    status=413,
                )
            total += resident
    if total > memory:
        raise WorkspaceError(
            f"The local operation exceeded its {memory}-byte memory budget.",
            code="too_large",
            status=413,
        )


def stop_worker(process: Any) -> None:
    if process.is_alive():
        # macOS refuses a signal to a group whose processes have just exited.
        with suppress(ProcessLookupError, PermissionError):
            if os.getpgid(process.pid) == process.pid:
                os.killpg(process.pid, signal.SIGKILL)
        if process.is_alive():
            process.kill()
        process.join()
