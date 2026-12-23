"""Published warnings keep their data and their source through CLI inspection."""

import json
import subprocess
import sys
from copy import copy
from dataclasses import replace
from pathlib import Path

import pytest

from netlab import ModelJob, read_run, run_jobs
from netlab.run_record import _content_digest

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
    stored = json.loads(record.read_text())["provenance"]["model"]["warnings"]
    assert stored == [
        {key: value for key, value in warning.items() if key != "message"}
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


def _replace_warning(model):
    (warning,) = model.warnings
    result = copy(model)
    object.__setattr__(result, "warnings", (replace(warning, record="forged"),))
    return result


def test_recipe_warning_comes_from_final_model(tmp_path):
    from netlab_topogen import Step

    source = tmp_path / "network.yaml"
    source.write_text(_MODEL)
    output = tmp_path / "network.run.json"
    job = ModelJob("network", source, output, recipe=({"replace": {}},), workers=1)
    run_jobs((job,), steps={"replace": Step(_replace_warning)})

    (warning,) = read_run(output).warnings
    assert warning["record"] == "w"
    assert warning["place"]["source"] == str(source)

    valid = json.loads(output.read_text())
    (stored,) = valid["provenance"]["model"]["warnings"]
    (end,) = stored["ends"]
    for update in (
        {"message": warning["message"]},
        {"instances": True},
        {"ends": []},
        {"ends": [end, end]},
        {"ends": [{**end, "end": 3}]},
        {"ends": [{**end, "unmatched": 0}]},
        {"ends": [{**end, "unmatched": 4}]},
        {"ends": [{**end, "examples": ["a[3]", "a[4]"]}]},
    ):
        valid["provenance"]["model"]["warnings"] = [stored | update]
        valid["content_sha256"] = _content_digest(valid)
        output.write_text(json.dumps(valid))
        with pytest.raises(ValueError, match=r"provenance\.model\.warnings"):
            read_run(output)
