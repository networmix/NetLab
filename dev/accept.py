"""Run NetLab's CI checks on HEAD and optional local dependency commits."""

import argparse
import os
import pty
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ElementTree
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

CHECKOUT = Path(__file__).resolve().parents[1]
PROJECTS = {
    "model": "netlab-model",
    "topogen": "netlab-topogen",
    "netgraph": "ngraph",
    "sim": "netlab-sim",
    "core": "netgraph-core",
}
VERSIONS = ("3.11", "3.12", "3.13")
PARTS = ("part-1", "part-2", "part-3")
BROWSER_PART_COUNT = 10
BROWSER_PARTS = {
    f"browser-{part}": f"{part}/{BROWSER_PART_COUNT}"
    for part in range(1, BROWSER_PART_COUNT + 1)
}
UI_STAGES = ("node", "browser-environment", *BROWSER_PARTS)
STAGES = (
    "packages",
    "environment",
    "imports",
    "collect",
    "lint",
    *PARTS,
    "wheel",
    "metrics",
    "ui",
    *UI_STAGES,
    "each-test-once",
    "coverage",
)
interrupted = False


def environment() -> dict[str, str]:
    # In particular, never inherit pytest selection, Python import paths, an
    # installation target, user pip configuration or an existing test venv.
    env = {
        k: os.environ[k]
        for k in ("PATH", "HOME", "USER", "LANG", "TMPDIR")
        if k in os.environ
    }
    env.update(
        NETLAB_CHECK_EVERY_BUILD="1",
        NETLAB_TEST_VENV="venv",
        PIP_CONFIG_FILE=os.devnull,
        PIP_NO_CACHE_DIR="1",
        CMAKE_BUILD_PARALLEL_LEVEL="4",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        RAYON_NUM_THREADS="1",
    )
    if sys.platform == "darwin":
        env["DYLD_FALLBACK_LIBRARY_PATH"] = "/opt/homebrew/lib:/usr/local/lib:/usr/lib"
    return env


# The shell may have ignored SIGINT before starting us in the background.
# Claim the terminal in a fresh interpreter, never in a threaded preexec_fn.
TERMINAL = """
import fcntl, os, signal, sys, termios
fcntl.ioctl(0, termios.TIOCSCTTY, 0)
signal.signal(signal.SIGINT, signal.SIG_DFL)
os.execvp(sys.argv[1], sys.argv[1:])
"""


def run(
    command: list[str],
    cwd: Path,
    log: Path,
    env: dict[str, str],
    *,
    terminal: bool = False,
    timeout: int = 1800,
) -> None:
    if terminal:
        command = [sys.executable, "-I", "-S", "-c", TERMINAL, *command]
    master, slave = pty.openpty() if terminal else (-1, subprocess.DEVNULL)
    try:
        with (
            log.open("wb") as output,
            subprocess.Popen(
                command,
                cwd=cwd,
                env=env,
                start_new_session=True,
                stdin=slave,
                stdout=output,
                stderr=subprocess.STDOUT,
            ) as child,
        ):
            deadline = time.monotonic() + timeout
            while child.poll() is None:
                if interrupted or time.monotonic() >= deadline:
                    os.killpg(child.pid, signal.SIGKILL)
                    raise RuntimeError("interrupted" if interrupted else "timeout")
                try:
                    child.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    continue
            if child.returncode:
                raise subprocess.CalledProcessError(child.returncode, command)
    finally:
        if terminal:
            os.close(slave)
            os.close(master)


def test_result(report: Path) -> tuple[str, str]:
    cases = list(ElementTree.parse(report).iter("testcase"))
    if not cases:
        raise ValueError("empty test report")
    skips = []
    for case in cases:
        for skip in case.findall("skipped"):
            reason = skip.get("message")
            if not reason or reason == "collection skipped":
                reason = skip.text or reason
            skips.append(reason or "unknown")
    failures = sum(
        c.find("error") is not None or c.find("failure") is not None for c in cases
    )
    status = "FAIL" if failures else "SKIP" if skips else "PASS"
    details = f"{len(cases)} tests, {failures} failed"
    if skips:
        details += f", {len(skips)} skipped: " + ", ".join(sorted(set(skips)))
    return status, details


def check_browser_log(log: Path, part: str) -> None:
    if log.read_text(errors="replace").splitlines()[-2:] != [
        f"PASS installed NetLab UI browser smoke part {part}",
        "Finished installed check: browser",
    ]:
        raise ValueError(f"browser part {part} did not finish")


@dataclass
class Row:
    status: str = "NOT RUN"
    note: str = "sources unavailable"
    seconds: float = 0


def snapshot(repo: Path, revision: str, target: Path, env: dict[str, str]) -> str:
    def git(*args: str) -> str:
        return subprocess.check_output(
            ["git", *args], cwd=repo, env=env, text=True, stderr=subprocess.STDOUT
        ).strip()

    if Path(git("rev-parse", "--show-toplevel")).resolve() != repo.resolve():
        raise ValueError(f"{repo} is not a repository root")
    commit = git("rev-parse", "--verify", "--end-of-options", revision + "^{commit}")
    archive = target.with_suffix(".tar")
    git("archive", "--format=tar", f"--output={archive}", commit)
    target.mkdir()
    subprocess.run(["tar", "-xf", str(archive)], cwd=target, env=env, check=True)
    archive.unlink()
    return commit


def uncommitted(repo: Path, env: dict[str, str]) -> int:
    # NUL-delimited paths include embedded newlines. Count both paths of a rename.
    return subprocess.check_output(
        [
            "git",
            "--no-optional-locks",
            "status",
            "--porcelain=v1",
            "-z",
            "--no-renames",
            "--untracked-files=all",
        ],
        cwd=repo,
        env=env,
    ).count(b"\0")


def scope(repo: Path, local: dict[str, str | None]) -> str:
    if not local:
        return "release check with published dependencies"
    # Compare against the exported NetLab commit, even if the checkout has edits.
    requirements = repo / "dev/requirements-ci.txt"
    pins = {}
    if requirements.is_file():
        for line in requirements.read_text().splitlines():
            match = re.fullmatch(r"(\S+)\s+@\s+git\+\S+@([0-9a-f]{40})", line.strip())
            if match:
                pins[match[1]] = match[2]
    choices = []
    for name, commit in local.items():
        pin = pins.get(name)
        comparison = f"CI pins {pin[:7]}" if pin else "CI pin unknown"
        if commit and commit == pin:
            comparison = "matches CI"
        choices.append(
            f"{name} {commit[:7] if commit else 'unavailable'} ({comparison})"
        )
    return (
        "local commits "
        + ", ".join(choices)
        + ". For a release check, run without local commits."
    )


def check_version(work: Path, version: str, rows: dict[str, Row]) -> None:
    repo = work / "netlab"
    env = environment()
    env["PYTHON"] = f"python{version}"
    python = "venv/bin/python"
    installed = ["bash", "dev/check_installed.sh", str(work)]
    reports = {part: work / f"{part}.xml" for part in PARTS}
    reports["ui"] = work / "results/junit.xml"
    coverage = [str(work / f"coverage-{part}") for part in PARTS]

    def check(stage: str) -> None:
        row = rows[stage]
        if interrupted:
            row.note = "interrupted"
            return
        started = time.monotonic()
        log = work / f"{stage}.log"
        options = env.copy()
        try:
            if stage == "packages":
                command = [*installed, "local-packages"]
            elif stage == "imports":
                command = [python, "-I", "dev/check_imports.py", str(work / "packages")]
            elif stage == "collect":
                command = [
                    python,
                    "-m",
                    "pytest",
                    "--collect-only",
                    "-q",
                    "--no-cov",
                    "tests",
                    "ui/tests",
                ]
            elif stage == "lint":
                command = ["make", "lint", f"PYTHON={python}"]
            elif stage in PARTS:
                index = PARTS.index(stage)
                run(
                    [python, "dev/suite_parts.py", "files", f"{index + 1}/3"],
                    repo,
                    log,
                    options,
                )
                files = log.read_text().split()
                if not files:
                    raise ValueError("empty test part")
                options["COVERAGE_FILE"] = coverage[index]
                command = [
                    python,
                    "-m",
                    "pytest",
                    f"--junitxml={reports[stage]}",
                    "--cov-report=",
                    *files,
                ]
            elif stage == "each-test-once":
                command = [
                    python,
                    "dev/suite_parts.py",
                    "check",
                    version,
                    str(work / "collect.log"),
                    *map(str, reports.values()),
                ]
            elif stage == "coverage":
                options["COVERAGE_FILE"] = str(work / "combined")
                log = work / "combine.log"
                run(
                    [python, "-m", "coverage", "combine", "--keep", *coverage],
                    repo,
                    log,
                    options,
                )
                log = work / "coverage.log"
                command = [python, "-m", "coverage", "report", "--show-missing"]
            elif stage in BROWSER_PARTS:
                command = [*installed, "browser", "--part", BROWSER_PARTS[stage]]
            else:
                command = [*installed, stage]

            browser = stage in BROWSER_PARTS
            run(
                command,
                repo,
                log,
                options,
                terminal=stage in reports or browser,
                timeout=600
                if browser
                else {
                    "metrics": 120,
                    "node": 600,
                    "browser-environment": 600,
                }.get(stage, 1800),
            )
            if browser:
                check_browser_log(log, BROWSER_PARTS[stage])
            elif command[: len(installed)] == installed:
                marker = f"Finished installed check: {command[-1]}"
                if marker not in log.read_text(errors="replace").splitlines():
                    raise ValueError(f"{stage} did not finish")
            row.status, row.note = "PASS", ""
            if stage in reports:
                row.status, row.note = test_result(reports[stage])
            elif stage in ("imports", "each-test-once"):
                row.note = log.read_text().strip().splitlines()[-1]
        except subprocess.CalledProcessError as error:
            code = error.returncode
            row.status = "FAIL"
            row.note = f"signal {-code}" if code < 0 else f"exit {code}"
            if stage in reports and reports[stage].exists():
                try:
                    row.note += ", " + test_result(reports[stage])[1]
                except (ElementTree.ParseError, ValueError):
                    row.note += ", incomplete report"
        except Exception as error:
            row.status, row.note = "FAIL", str(error)
        finally:
            row.seconds = time.monotonic() - started
            if row.status != "PASS":
                row.note += f" ({version}/{log.name})"

    # These checks have their own environments and can run if the
    # development environment cannot be installed.
    independent_stages = ("wheel", *UI_STAGES)
    for row in rows.values():
        row.note = "packages unavailable"
    check("packages")
    if rows["packages"].status != "PASS":
        return
    with ThreadPoolExecutor(max_workers=min(5, os.cpu_count() or 1)) as pool:
        independent = [pool.submit(check, "wheel")]
        if "node" in rows:
            independent.append(pool.submit(check, "node"))
            pool.submit(check, "browser-environment").result()
            if rows["browser-environment"].status == "PASS":
                independent.extend(pool.submit(check, stage) for stage in BROWSER_PARTS)
            else:
                for stage in BROWSER_PARTS:
                    rows[stage].note = "browser environment unavailable"
        for stage in ("environment", "imports"):
            pool.submit(check, stage).result()
            if rows[stage].status != "PASS":
                for name, row in rows.items():
                    if name not in independent_stages and row.status == "NOT RUN":
                        row.note = f"{stage} unavailable"
                break
        else:
            list(pool.map(check, [*PARTS, "ui", "collect", "lint", "metrics"]))
            list(pool.map(check, ["each-test-once", "coverage"]))
        for future in independent:
            future.result()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    for project in PROJECTS:
        parser.add_argument(f"--{project}", nargs=2, metavar=("REPO", "COMMIT"))
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="accept-", dir=args.work.resolve()))
    print(f"Logs and packages in {root}", flush=True)

    def stop(signum, frame):
        global interrupted
        interrupted = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    sources = {"netlab": Row()}
    selected = {"netlab": (CHECKOUT, "HEAD")}
    local: dict[str, str | None] = {}
    for flag, name in PROJECTS.items():
        pin = getattr(args, flag)
        if pin:
            selected[name] = (Path(pin[0]), pin[1])
            sources[name] = Row(note=pin[1])
            local[name] = None
        else:
            sources[name] = Row("INDEX", "published within dependency bounds")
    matrix = {
        version: {s: Row() for s in STAGES if s not in UI_STAGES or version == "3.12"}
        for version in VERSIONS
    }
    for name, (repo, ref) in selected.items():
        row = sources[name]
        start = time.monotonic()
        try:
            env = environment()
            ignored = uncommitted(repo, env)
            commit = snapshot(repo, ref, root / name, env)
            row.note = f"{commit}, {ignored} uncommitted paths ignored"
            row.status = "PASS"
            if name in local:
                local[name] = commit
        except Exception as error:
            row.status, row.note = "FAIL", f"{ref}: {error}"
        row.seconds = time.monotonic() - start

    if all(sources[name].status == "PASS" for name in selected):
        for version, rows in matrix.items():
            if interrupted:
                break
            work = root / version
            try:
                work.mkdir()
                requirements = []
                for name in selected:
                    target = work / name
                    shutil.copytree(root / name, target, symlinks=True)
                    if name != "netlab":
                        requirements.append(f"{name} @ {target.as_uri()}\n")
                (work / "sources.txt").write_text("".join(requirements))
                check_version(work, version, rows)
            except Exception as error:
                rows["setup"] = Row("FAIL", str(error))
                for row in rows.values():
                    if row.status == "NOT RUN":
                        row.note = "setup failed"
    print("Python  Check            Status    Seconds  Detail")
    failures = []
    unrun = []
    for label, group in [("source", sources), *matrix.items()]:
        for name, row in group.items():
            if row.status != "PASS" and not (
                label == "source" and row.status == "INDEX"
            ):
                if row.status == "NOT RUN":
                    unrun.append(f"{label} {name}")
                else:
                    failures.append(f"{label} {name}")
            if interrupted and row.status == "NOT RUN":
                row.note = "interrupted"
            note = " ".join(row.note.splitlines())
            print(
                f"{label:7} {name:16} {row.status:8} {row.seconds:8.2f}  {note}".rstrip()
            )
    print(
        f"Local checks on {os.uname().sysname}. "
        "Unchecked here are the GitHub Actions runs on Linux and macOS."
    )
    if interrupted:
        failures.insert(0, "interrupted")
    failures = failures or unrun
    verdict = "FAILED: " + ", ".join(failures) if failures else "PASSED"
    print(f"{verdict} | {scope(root / 'netlab', local)}")
    return 130 if interrupted else int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
