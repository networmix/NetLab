"""Launch the workspace on a private loopback port."""

import argparse
import subprocess
import sys
from inspect import Parameter, signature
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="netlab-ui", description="Open a local NetLab workspace."
    )
    parser.add_argument(
        "project", type=Path, nargs="?", help="Project directory or a single file"
    )
    parser.add_argument(
        "--no-browser", action="store_true", help="Print the URL without opening it"
    )
    args = parser.parse_args(argv)
    try:
        # Require the SDK used by the workspace before opening a project.
        from netlab import JobEvent, preview, read_plan, run_jobs, write_plan
        from netlab.views import (  # noqa: F401
            RunExplorer,
            plan_view,
            preview_topology_view,
            run_view,
        )

        for operation, required in (
            (preview, {"input_max_bytes"}),
            (run_jobs, {"input_max_bytes", "output_parent", "overwrite"}),
            (read_plan, {"input_max_bytes", "expected_sha256"}),
            (write_plan, {"output_parent", "overwrite"}),
        ):
            accepted = {
                parameter.name
                for parameter in signature(operation).parameters.values()
                if parameter.kind
                in (Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY)
            }
            if missing := required - accepted:
                names = ", ".join(sorted(missing))
                raise ImportError(f"netlab.{operation.__name__} lacks {names}")
        if not hasattr(JobEvent, "content_sha256"):
            raise ImportError("netlab.JobEvent lacks content_sha256")
    except ImportError as error:
        print(
            f"netlab-ui: compatible NetLab SDK required ({error}).\n"
            "Reinstall matching NetLab and NetLab UI artifacts in the same environment.\n"
            "For the tested verification command, see ui/README.md in the matching "
            "source checkout.",
            file=sys.stderr,
        )
        return 1

    from .workspace import open_workspace

    try:
        assets = load_assets()
        if (
            args.project is not None
            and args.project.name.endswith(".run.json")
            and args.project.is_file()
        ):
            print("netlab-ui: Checking the run record…", file=sys.stderr, flush=True)
        workspace = open_workspace(args.project)
        with LocalServer(workspace, assets) as server:
            url = f"{server.origin}/#{server.token}"
            print(url, flush=True)
            if not args.no_browser:
                _open_browser(url)
            server.serve_forever()
    except KeyboardInterrupt:
        return 130
    except (OSError, WorkspaceError) as error:
        print(f"netlab-ui: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
