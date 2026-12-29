"""Launch the workspace on a private loopback port."""

import signal
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from types import FrameType

from ._worker_limits import memory_label
from .errors import WorkspaceError
from .server import LocalServer, load_assets


def _open_browser(url: str) -> None:
    if sys.platform == "darwin":
        command = ["/usr/bin/open", url]
    elif sys.platform.startswith("linux"):
        command = ["/usr/bin/gio", "open", url]
    else:
        print("Open the URL above in your browser.", file=sys.stderr)
        return
    try:
        subprocess.run(
            command,
            check=True,
            timeout=5,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        print("Could not open the browser. Open the URL above.", file=sys.stderr)


def launch(
    project: Path | None,
    *,
    no_browser: bool,
    solve_seconds: int = 60,
    build_seconds: int | None = None,
    rows_at_once: int | None = None,
    row_memory_mib: int | None = None,
) -> int:
    from .workspace import open_workspace

    interrupted: int | None = None

    def interrupt(signum: int, frame: FrameType | None) -> None:
        nonlocal interrupted
        if interrupted is None:
            interrupted = signum
            raise KeyboardInterrupt

    with ExitStack() as signals:
        try:
            for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
                previous = signal.signal(signum, interrupt)
                signals.callback(signal.signal, signum, previous)
            assets = load_assets()
            if (
                project is not None
                and project.name.endswith(".run.json")
                and project.is_file()
            ):
                print(
                    "netlab ui: Checking the run record…", file=sys.stderr, flush=True
                )
            workspace = open_workspace(
                project,
                solve_seconds=solve_seconds,
                build_seconds=build_seconds,
                rows_at_once=rows_at_once,
                row_memory_mib=row_memory_mib,
            )
            memory = (
                "adaptive memory per row"
                if row_memory_mib is None
                else f"{memory_label(workspace.row_memory_bytes)} per row"
            )
            rows = (
                "rows at once as memory and processors allow"
                if rows_at_once is None
                else f"{rows_at_once} row(s) at once"
            )
            print(
                f"netlab ui: {rows}, {memory}.",
                file=sys.stderr,
                flush=True,
            )
            with LocalServer(workspace, assets) as server:
                url = f"{server.origin}/#{server.token}"
                print(url, flush=True)
                if not no_browser:
                    _open_browser(url)
                server.serve_forever()
        except KeyboardInterrupt:
            return 128 + (interrupted if interrupted is not None else signal.SIGINT)
        except (OSError, WorkspaceError) as error:
            print(f"netlab ui: {error}", file=sys.stderr)
            return 1
    return 0
