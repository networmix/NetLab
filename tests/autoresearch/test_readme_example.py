"""The README's research example runs as shown and prints what it says."""

from __future__ import annotations

import contextlib
import io
import re
import shlex
import shutil
from pathlib import Path

import pytest

from netlab.cli import main

ROOT = Path(__file__).parents[2]


@pytest.mark.slow
@pytest.mark.timeout(300)
def test_search_example_prints_the_documented_results(tmp_path, monkeypatch):
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    section = text[text.index("## Search model variants") :]
    section = section[: section.index("\n## ", 1)]
    code, printed = re.findall(r"```(?:python|text)\n(.*?)```", section, re.DOTALL)
    (session,) = re.findall(r"```console\n(.*?)```", section, re.DOTALL)
    command, *shown = session.splitlines()
    fixture = Path("tests/data/models/mini_dcbb.yaml")
    (tmp_path / fixture.parent).mkdir(parents=True)
    shutil.copy(ROOT / fixture, tmp_path / fixture)
    monkeypatch.chdir(tmp_path)
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        exec(compile(code, "README.md", "exec"), {"__name__": "__main__"})
    assert output.getvalue() == printed
    assert printed == "0 2.0\n50 3.0\n100 4.0\n"
    prompt, program, *args = shlex.split(command)
    assert (prompt, program) == ("$", "netlab")
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        main(args)
    assert output.getvalue().splitlines() == shown
    # The mock, seeded 7 in config.yml, proposed 50, 100 and 100; the scores
    # follow 2 * (100 + path_b) / 100.
    assert [line.split()[1:4] for line in shown[:3]] == [
        ["path_b=50", "success", "score=3"],
        ["path_b=100", "success", "score=4"],
        ["path_b=100", "cached", "score=4"],
    ]
