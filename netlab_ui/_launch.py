"""Launch the workspace on a private loopback port."""

import subprocess
import sys
from pathlib import Path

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


def launch(project: Path | None, *, no_browser: bool) -> int:
    from .workspace import open_workspace

    try:
        assets = load_assets()
        if (
            project is not None
            and project.name.endswith(".run.json")
            and project.is_file()
        ):
            print("netlab ui: Checking the run record…", file=sys.stderr, flush=True)
        workspace = open_workspace(project)
        with LocalServer(workspace, assets) as server:
            url = f"{server.origin}/#{server.token}"
            print(url, flush=True)
            if not no_browser:
                _open_browser(url)
            server.serve_forever()
    except KeyboardInterrupt:
        return 130
    except (OSError, WorkspaceError) as error:
        print(f"netlab ui: {error}", file=sys.stderr)
        return 1
    return 0
