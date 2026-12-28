"""Local acceptance must fail closed even when a child exits successfully."""

import os
import subprocess
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from dev import accept, check_imports


def test_bad_revision_leaves_the_whole_matrix_unrun(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "dev/accept.py",
            str(tmp_path),
            "--model",
            str(tmp_path),
            "absent",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "FAIL" in result.stdout and "absent" in result.stdout
    for version in ("3.11", "3.12", "3.13"):
        assert any(
            version in line and "NOT RUN" in line and "part-3" in line
            for line in result.stdout.splitlines()
        )


def test_background_child_has_a_terminal_and_can_receive_interrupt(tmp_path):
    probe = """
import os, signal
assert os.isatty(0) and os.tcgetpgrp(0) == os.getpgrp()
assert signal.getsignal(signal.SIGINT) != signal.SIG_IGN
assert 'PYTEST_ADDOPTS' not in os.environ
assert 'PYTHONPATH' not in os.environ
"""
    accept.run(
        [sys.executable, "-I", "-c", probe],
        tmp_path,
        tmp_path / "terminal.log",
        accept.environment(),
        terminal=True,
    )


@pytest.mark.parametrize("exit_code", [1, 130, -15])
def test_failure_or_signal_cannot_pass(tmp_path, exit_code):
    program = (
        "import os; os.kill(os.getpid(), 15)" if exit_code < 0 else f"exit({exit_code})"
    )
    with pytest.raises(subprocess.CalledProcessError) as error:
        accept.run(
            [sys.executable, "-I", "-c", program],
            tmp_path,
            tmp_path / "failure.log",
            accept.environment(),
        )
    assert error.value.returncode == exit_code


def test_missing_or_interrupted_report_cannot_pass(tmp_path):
    report = tmp_path / "junit.xml"
    with pytest.raises(FileNotFoundError):
        accept.test_result(report)
    report.write_text("<testsuites><testsuite>")
    with pytest.raises(accept.ElementTree.ParseError):
        accept.test_result(report)
    report.write_text("<testsuites/>")
    with pytest.raises(ValueError, match="empty"):
        accept.test_result(report)


def test_missing_or_interrupted_browser_part_cannot_pass(tmp_path):
    log = tmp_path / "browser.log"
    with pytest.raises(FileNotFoundError):
        accept.check_browser_log(log, "1/10")
    passed = "PASS installed NetLab UI browser smoke part 1/10\n"
    finished = "Finished installed check: browser\n"
    for incomplete in (
        "RUN model-actions\n",
        passed,
        finished,
        passed + finished + "extra\n",
    ):
        log.write_text(incomplete)
        with pytest.raises(ValueError, match="browser part 1/10 did not finish"):
            accept.check_browser_log(log, "1/10")
    log.write_text(passed + finished)
    accept.check_browser_log(log, "1/10")
    with pytest.raises(ValueError, match="browser part 2/10 did not finish"):
        accept.check_browser_log(log, "2/10")


def test_skipped_test_names_the_reason(tmp_path):
    report = tmp_path / "junit.xml"
    report.write_text(
        '<testsuites><testsuite><testcase name="port"><skipped message="no socket"/>'
        "</testcase></testsuite></testsuites>"
    )
    status, detail = accept.test_result(report)
    assert status == "SKIP" and "no socket" in detail


@pytest.fixture
def repository(tmp_path):
    source = tmp_path / "source"
    source.mkdir()

    def git(*args):
        return subprocess.check_output(
            ["git", "-c", "user.name=Test", "-c", "user.email=t@example.org", *args],
            cwd=source,
            env={**accept.environment(), "GIT_CONFIG_GLOBAL": os.devnull},
            text=True,
        ).strip()

    git("init", "--quiet")
    return source, git


def test_snapshot_leaves_uncommitted_work_alone(tmp_path, repository):
    source, git = repository
    tracked = source / "file"
    tracked.write_text("requested")
    git("add", "file")
    git("commit", "-qm", "snapshot")
    commit = git("rev-parse", "HEAD")
    tracked.write_text("next commit")
    git("commit", "-qam", "later")
    tracked.write_text("still editing")
    (source / "local").touch()
    target = tmp_path / "copy"
    assert accept.snapshot(source, commit, target, accept.environment()) == commit
    assert (target / "file").read_text() == "requested"
    assert not (target / "local").exists()
    assert tracked.read_text() == "still editing"
    assert (source / "local").exists()


def test_same_version_different_code_is_rejected(tmp_path, monkeypatch):
    packages = tmp_path / "packages"
    (packages / "wheels").mkdir(parents=True)
    (packages / "local").mkdir()
    (tmp_path / "fixture").mkdir()
    wheel = packages / "wheels/fixture-1-py3-none-any.whl"
    with ZipFile(wheel, "w") as archive:
        archive.writestr("fixture.py", "imported = True")
        archive.writestr("logic.py", "answer = 42")
    local = packages / "local" / wheel.name
    local.write_bytes(wheel.read_bytes())
    module = tmp_path / "fixture.py"
    module.write_text("imported = True")
    logic = tmp_path / "logic.py"
    logic.write_text("answer = 42")

    monkeypatch.setattr(sys, "prefix", str(tmp_path))
    monkeypatch.setattr(
        check_imports,
        "distribution",
        lambda _: SimpleNamespace(version="1", locate_file=lambda _: tmp_path),
    )
    monkeypatch.setattr(
        check_imports, "import_module", lambda _: SimpleNamespace(__file__=module)
    )
    assert check_imports.check(packages, "fixture", "fixture") == "fixture=1"
    logic.write_text("answer = 41")
    with pytest.raises(ValueError, match="logic.py differs"):
        check_imports.check(packages, "fixture", "fixture")
    logic.write_text("answer = 42")
    local.write_bytes(b"other wheel")
    with pytest.raises(ValueError, match="whl differs"):
        check_imports.check(packages, "fixture", "fixture")


def test_skip_during_collection_explains_the_missing_file(tmp_path):
    report = tmp_path / "junit.xml"
    report.write_text(
        '<testsuite><testcase name="test_module"><skipped message="collection skipped">'
        "('test_module.py', 2, 'Skipped: missing Cairo')</skipped></testcase></testsuite>"
    )
    status, detail = accept.test_result(report)
    assert status == "SKIP" and "missing Cairo" in detail


@pytest.mark.parametrize("scenario", ["release", "local", "lint", "setup"])
def test_verdict_names_the_checked_sources_and_failures(
    tmp_path, repository, monkeypatch, capsys, scenario
):
    repo, git = repository
    (repo / "dev").mkdir()
    git("commit", "--allow-empty", "-qm", "dependency")
    pin = git("rev-parse", "HEAD")
    requirements = repo / "dev/requirements-ci.txt"
    requirements.write_text(f"ngraph @ git+https://example.org/repo.git@{pin}\n")
    git("add", "dev")
    git("commit", "-qm", "NetLab")
    commit = git("rev-parse", "HEAD")
    requirements.write_text("uncommitted")
    (repo / "new file").touch()
    work = (repo if scenario == "release" else tmp_path) / "work"
    args = ["accept.py", str(work)]
    if scenario != "release":
        args.extend(["--netgraph", str(repo), "HEAD" if scenario == "local" else pin])

    def checks(work, version, rows):
        for stage in accept.UI_STAGES:
            assert (stage in rows) == (version == "3.12")
        if scenario == "setup":
            raise RuntimeError("no space")
        for stage, row in rows.items():
            row.status = "FAIL" if scenario == "lint" and stage == "lint" else "PASS"
            row.note = ""

    monkeypatch.setattr(accept, "CHECKOUT", repo)
    monkeypatch.setattr(accept, "check_version", checks)
    monkeypatch.setattr(accept.signal, "signal", lambda *_: None)
    monkeypatch.setattr(sys, "argv", args)
    assert accept.main() == int(scenario in ("lint", "setup"))
    output = capsys.readouterr().out
    summary = output.splitlines()[-1]
    assert "2 uncommitted paths ignored" in output
    assert "each-test-once" in output
    assert f"Local checks on {accept.os.uname().sysname}" in output
    assert "Unchecked here are the GitHub Actions runs on Linux and macOS." in output
    for stage in accept.UI_STAGES:
        assert [
            line.split()[0] for line in output.splitlines() if stage in line.split()
        ] == ["3.12"]
    if scenario == "release":
        assert summary.startswith("PASSED") and "release check" in summary
    else:
        assert "local commits" in summary and "ngraph" in summary
        assert pin[:7] in summary and "CI" in summary
        if scenario == "local":
            assert summary.startswith("PASSED") and commit[:7] in summary
            assert "run without" in summary
        else:
            assert summary.startswith("FAILED") and f"3.12 {scenario}" in summary
            assert "matches CI" in summary
    if scenario == "setup":
        assert "setup failed" in output
        assert "sources unavailable" not in output


def test_core_must_load_the_extension_from_its_wheel(tmp_path, monkeypatch):
    import netgraph_core

    packages = tmp_path / "packages"
    (packages / "wheels").mkdir(parents=True)
    package = tmp_path / "netgraph_core/__init__.py"
    package.parent.mkdir()
    extension = tmp_path / "native.so"
    package.touch()
    extension.write_bytes(b"selected extension")
    with ZipFile(packages / "wheels/netgraph_core-1-example.whl", "w") as archive:
        for path in (package, extension):
            archive.write(path, path.relative_to(tmp_path))
    monkeypatch.setattr(sys, "prefix", str(tmp_path))
    monkeypatch.setattr(
        check_imports,
        "distribution",
        lambda _: SimpleNamespace(version="1", locate_file=lambda _: tmp_path),
    )
    monkeypatch.setattr(netgraph_core, "import_files", lambda: (package, extension))
    assert check_imports.check(packages, "netgraph-core") == "netgraph-core=1"
    foreign = tmp_path / "other.so"
    foreign.write_bytes(extension.read_bytes())
    monkeypatch.setattr(netgraph_core, "import_files", lambda: (package, foreign))
    with pytest.raises(ValueError, match="other.so does not belong"):
        check_imports.check(packages, "netgraph-core")
