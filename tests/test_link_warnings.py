"""Published warnings keep their data and their source through CLI inspection."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from netlab import read_run

_MODEL = """network:
  nodes: {a: {count: 3}, b: {count: 2}}
  links:
    w: {ends: ['a[$i]', 'b[$i]'], capacity: 10}
"""


def _cli(tmp_path: Path, *args: str | Path):
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-m", "netlab.cli", *map(str, args)],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    return result


@pytest.mark.parametrize("recipe", [False, True])
def test_warning_from_build_survives_publication(tmp_path: Path, recipe: bool):
    source = tmp_path / "network.yaml"
    source.write_text(_MODEL)
    output = tmp_path / "out"
    command = "run"
    document = source
    inputs = []
    if recipe:
        command = "build"
        document = tmp_path / "network.recipe.yaml"
        step = tmp_path / "geo.yaml"
        step.write_text("physical: {facility: {}}\n")
        document.write_text(
            "model: network.yaml\nrecipe:\n  - geography: {file: geo.yaml}\n"
        )
        inputs = ["--input", source, "--input", step]

    result = _cli(tmp_path, command, document, "--output-dir", output, *inputs)
    (record,) = output.glob("*.run.json")
    (warning,) = read_run(record).warnings
    assert warning["code"] == "unpaired-link-ends"
    assert warning["record"] == "w"
    assert warning["variables"] == ["i"]
    assert warning["instances"] == 1
    assert warning["place"] == {
        "source": str(source),
        "line": 4,
        "column": 16,
        "key_path": ["network", "links", "w", "ends", {"position": 0}],
    }
    assert warning["ends"] == [
        {"end": 1, "unmatched": 1, "total": 3, "examples": ["a[3]"]}
    ]
    assert f"Warning: {warning['message']}" in result.stderr

    source.unlink()
    inspected = _cli(tmp_path, "inspect", record)
    assert f"Warning: {warning['message']}" in inspected.stderr
    machine = json.loads(_cli(tmp_path, "inspect", record, "--json").stdout)
    assert machine["ok"] and not machine["issues"]
    assert machine["data"]["warnings"] == [warning]

    source.write_text(_MODEL)
    machine_run = json.loads(
        _cli(
            tmp_path,
            command,
            document,
            *inputs,
            "--output-dir",
            tmp_path / "json",
            "--json",
        ).stdout
    )
    assert machine_run["ok"] and not machine_run["issues"]
    assert machine_run["data"]["rows"][0]["warnings"] == [warning]
