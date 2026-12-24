"""One child process that runs the checks, watched from outside.

A case that takes too much memory or time cannot stop itself reliably, so the parent
does it. The caller writes the case to disk before it is run.
"""

from __future__ import annotations

import ctypes
import json
import selectors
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


def _memory(pid: int) -> int:
    """The bytes a live process holds, or zero when it has ended."""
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
        self.child: subprocess.Popen[str] | None = None

    def __enter__(self) -> Worker:
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()

    def stop(self) -> None:
        if self.child is not None:
            self.child.kill()
            self.child.communicate()
            self.child = None

    def _start(self) -> subprocess.Popen[str]:
        self.child = subprocess.Popen(
            [sys.executable, "-c", f"from {__name__} import main; main()", self.part],
            cwd=Path(__file__).parents[2],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        if (ready := self._answer(_START)) != {"status": "ready"}:
            raise RuntimeError(f"the worker did not start: {ready}")
        return self.child

    def _answer(self, seconds: float) -> dict[str, Any]:
        child = cast("subprocess.Popen[str]", self.child)
        output = cast(IO[str], child.stdout)
        end, reason = time.monotonic() + seconds, None
        with selectors.DefaultSelector() as ready:
            ready.register(output, selectors.EVENT_READ)
            while not ready.select(_POLL):
                if (held := _memory(child.pid)) > self.memory:
                    reason = f"memory over {self.memory} bytes: {held}"
                elif time.monotonic() > end:
                    reason = f"time over {seconds} s"
                if reason:
                    self.stop()
                    return {"status": "stopped", "check": reason.partition(":")[0]}
        if line := output.readline():
            return json.loads(line)
        code = child.wait()
        self.stop()
        return {"status": "stopped", "check": f"the process ended with {code}"}

    def run(self, case: dict[str, Any]) -> dict[str, Any]:
        """The result of a case: ``status`` is ok, refused, failed or stopped."""
        child = self.child or self._start()
        stream = cast(IO[str], child.stdin)
        stream.write(json.dumps(case) + "\n")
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

    from .checks import CHECKS, Mismatch
    from .reference import Unread

    try:
        return {"status": "ok", **CHECKS[part](case)}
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
    from . import checks  # noqa: F401  Import before the first case is timed.

    print(json.dumps({"status": "ready"}), file=results, flush=True)
    for line in sys.stdin:
        print(json.dumps(_result(sys.argv[1], json.loads(line))), file=results)
        results.flush()
