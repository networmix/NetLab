"""One child process that runs the checks, watched from outside.

A case that takes too much memory or time cannot stop itself reliably, so the parent
does it. The child has a process group of its own, and what it starts is counted and
stopped with it. The caller writes the case to disk before it is run.
"""

from __future__ import annotations

import contextlib
import ctypes
import json
import os
import selectors
import signal
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import IO, Any, cast

MEMORY = 1 << 30
SECONDS = 20.0
_POLL = 0.05
_START = 60.0


def _group(leader: int) -> list[int]:
    """The live processes of a process group."""
    if sys.platform == "darwin":
        library = ctypes.CDLL("/usr/lib/libproc.dylib")
        rows = (ctypes.c_int * 1024)()
        count = library.proc_listpgrppids(leader, rows, ctypes.sizeof(rows))
        return [leader, *(pid for pid in rows[: max(count, 0)] if pid != leader)]
    found = []
    for path in Path("/proc").glob("[0-9]*/stat"):
        try:
            # The name before the last bracket can hold anything.
            fields = path.read_text().rpartition(")")[2].split()
        except (FileNotFoundError, ProcessLookupError):
            continue
        if int(fields[2]) == leader:
            found.append(int(path.parent.name))
    return found


def _memory(leader: int) -> int:
    """The bytes that the live processes of a group hold."""
    return sum(map(_held, _group(leader)))


def _held(pid: int) -> int:
    if sys.platform == "darwin":
        library = ctypes.CDLL("/usr/lib/libproc.dylib")
        # rusage_info_v0: a 16-byte identifier, then 64-bit fields. Field 9 after it is
        # the footprint, with compressed pages.
        info = (ctypes.c_uint64 * 32)()
        failed = library.proc_pid_rusage(pid, 0, ctypes.byref(info))
        return 0 if failed else info[9]
    try:
        text = Path(f"/proc/{pid}/status").read_text()
    except (FileNotFoundError, ProcessLookupError):
        return 0
    sizes = [line.split() for line in text.splitlines() if line.startswith("VmRSS")]
    return int(sizes[0][1]) * 1024 if sizes else 0


class Worker:
    """Run one case after another. A stopped child is replaced by the next call."""

    def __init__(
        self, part: str, memory: int = MEMORY, seconds: float = SECONDS
    ) -> None:
        self.part, self.memory, self.seconds = part, memory, seconds
        self.child: subprocess.Popen[bytes] | None = None

    def __enter__(self) -> Worker:
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()

    def stop(self) -> None:
        child, self.child = self.child, None
        if child is None:
            return
        # The leader is not yet waited for, so its number still names this group.
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(child.pid, signal.SIGKILL)
        child.wait()
        for stream in (child.stdin, child.stdout):
            if stream is not None:
                with contextlib.suppress(BrokenPipeError):
                    stream.close()

    def _start(self, *command: str) -> None:
        run = f"from {__name__} import main; main()"
        self.child = subprocess.Popen(
            command or (sys.executable, "-c", run, self.part),
            cwd=Path(__file__).parents[2],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            start_new_session=True,
        )
        ready = {"status": "ready"} if command else self._answer(_START)
        if ready != {"status": "ready"}:
            raise RuntimeError(f"the worker did not start: {ready}")

    def _answer(self, seconds: float) -> dict[str, Any]:
        """Read one whole line, and watch the group until it is there."""
        child = cast("subprocess.Popen[bytes]", self.child)
        output = cast(IO[bytes], child.stdout).fileno()
        end, line = time.monotonic() + seconds, b""
        reason = None
        with selectors.DefaultSelector() as ready:
            ready.register(output, selectors.EVENT_READ)
            while reason is None and not line.endswith(b"\n"):
                if _memory(child.pid) > self.memory:
                    reason = f"memory over {self.memory} bytes"
                elif ready.select(max(0.0, min(_POLL, end - time.monotonic()))):
                    # The child answers one case at a time, so no second line follows.
                    part = os.read(output, 1 << 16)
                    if not part:
                        reason = "the process ended"
                    line += part
                # A whole answer that comes too late is late as well.
                if time.monotonic() > end:
                    reason = reason or f"time over {seconds} s"
        if reason:
            self.stop()
            return {"status": "stopped", "check": reason}
        return json.loads(line)

    def run(self, case: dict[str, Any]) -> dict[str, Any]:
        """The result of a case: ``status`` is ok, refused, failed or stopped."""
        if self.child is None:
            self._start()
        stream = cast(IO[bytes], cast("subprocess.Popen[bytes]", self.child).stdin)
        stream.write(json.dumps(case).encode() + b"\n")
        stream.flush()
        return self._answer(self.seconds)


def _plain(value: Any) -> str:
    if isinstance(value, Fraction):
        return str(value)
    if isinstance(value, (set, frozenset)):
        return "{" + ", ".join(sorted(map(_plain, value))) + "}"
    if isinstance(value, dict):
        rows = (f"{_plain(key)}: {_plain(item)}" for key, item in value.items())
        return "{" + ", ".join(sorted(rows)) + "}"
    return repr(value)


def _result(part: str, case: dict[str, Any]) -> dict[str, Any]:
    from netlab_model import Refused

    from .checks import Mismatch, check_failures
    from .limit_checks import check_limits
    from .reference import Unread

    checks = {"failures": check_failures, "limits": check_limits}

    try:
        return {"status": "ok", **checks[part](case)}
    except Mismatch as error:
        facts = {name: _plain(value) for name, value in error.facts.items()}
        return {"status": "failed", "check": error.check, "facts": facts}
    except (Refused, Unread) as error:
        return {"status": "refused", "check": str(error)}
    except Exception as error:
        check = f"{type(error).__name__} in {_place(error)}"
        return {"status": "failed", "check": check, "facts": {"error": str(error)}}


def _place(error: BaseException) -> str:
    trace = error.__traceback__
    while trace is not None and trace.tb_next is not None:
        trace = trace.tb_next
    return trace.tb_frame.f_code.co_name if trace is not None else "?"


def main() -> None:
    # The packages may print. Only results go to the pipe.
    results, sys.stdout = sys.stdout, sys.stderr
    from . import checks, limit_checks  # noqa: F401  Import before a case is timed.

    print(json.dumps({"status": "ready"}), file=results, flush=True)
    for line in sys.stdin:
        print(json.dumps(_result(sys.argv[1], json.loads(line))), file=results)
        results.flush()
