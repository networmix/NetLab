"""Published warnings keep their data and their source through CLI inspection."""

import json
import subprocess
import sys
import textwrap
from copy import copy
from dataclasses import replace
from pathlib import Path

import pytest
import yaml
from netlab_model import build_model, model_document
from netlab_topogen import Step

from netlab import (
    ModelJob,
    compare,
    read_plan,
    read_run,
    readings,
    run,
    run_jobs,
    write_plan,
)
from netlab.pipeline import builtin_steps
from netlab.run_record import _content_digest
from netlab.study_file import read_study_file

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
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    return result


def test_live_run_reports_the_same_unpaired_ends_as_publication(tmp_path):
    document = yaml.safe_load(_MODEL)
    live = run(build_model(document), workers=1)
    job = ModelJob("unpaired", document, tmp_path / "row.json", workers=1)
    saved = run_jobs([job])[job.row]
    (warning,) = live.warnings
    assert warning["code"] == "unpaired-link-ends"
    assert warning["ends"][0]["unmatched"] == 1
    assert live.warnings == saved.warnings
    warning["ends"].clear()
    assert live.warnings == saved.warnings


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
        document.write_text(f"{_MODEL}recipe:\n  - geography: {{file: geo.yaml}}\n")
        inputs = ["--input", document, "--input", step]

    result = _cli(tmp_path, command, document, "--output-dir", output, *inputs)
    (record,) = output.glob("*.run.json")
    (warning,) = read_run(record).warnings
    assert warning["code"] == "unpaired-link-ends"
    assert warning["record"] == "w"
    assert warning["variables"] == ["i"]
    assert warning["instances"] == 1
    assert warning["place"] == {
        "source": str(document),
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
    object.__setattr__(
        result, "_unpaired_warnings", (replace(warning, record="forged"),)
    )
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


def test_saved_study_compares_rows_whose_models_have_warnings(tmp_path):
    report = {
        "metrics": ["delivered"],
        "placement": "q",
        "axis": "design",
        "baseline": "thin",
    }
    question = """demands: {d: {source: 'a[1]', destination: 'b[1]', rate: 16}}
domains: {net: {nodes: '**', forwarding: {routing: shortest_paths, admission: none}}}
questions: {q: {type: placement, demands: d}}
"""
    sources = {}
    for design, capacity in (("thin", 10), ("wide", 20)):
        sources[design] = tmp_path / f"{design}.yaml"
        sources[design].write_text(
            _MODEL.replace("capacity: 10", f"capacity: {capacity}") + question
        )
    jobs = [
        ModelJob(
            f"{design}-{seed}",
            source,
            tmp_path / f"{design}-{seed}.run.json",
            coordinates={"design": design, "seed": seed},
            workers=1,
            **readings(report),
        )
        for design, source in sources.items()
        for seed in (1, 2)
    ]
    files = list(sources.values())
    batch = run_jobs(jobs, report=report, inputs=files)
    digest = write_plan(tmp_path / "plan.json", batch.study)
    plan = read_plan(tmp_path / "plan.json", inputs=files, expected_sha256=digest)
    result = compare(plan, [job.output for job in jobs])
    delivered = {
        row: values["delivered"]["value"]["amount"]
        for row, values in result["rows"].items()
    }
    assert delivered == {"thin-1": 10, "thin-2": 10, "wide-1": 16, "wide-2": 16}
    for job in jobs:
        expected = ["unpaired-link-ends"]
        if delivered[job.row] == 10:
            expected.append("traffic-exceeds-links")
        assert [
            warning["code"] for warning in read_run(job.output).warnings
        ] == expected


@pytest.mark.parametrize("directory", [False, True])
def test_one_file_study_reports_each_warning_at_its_declaration(tmp_path, directory):
    folder = tmp_path / "studies"
    folder.mkdir()
    source = folder / "sweep.yaml"
    source.write_text(
        _MODEL.replace("capacity: 10", "capacity: $cap")
        + """domains: {net: {nodes: '**', forwarding: {routing: shortest_paths, admission: none}}}
demands: {d: {source: 'a[1]', destination: 'b[1]', rate: 16}}
questions: {q: {type: placement, demands: d}}
study: {vars: {cap: [10, 20]}, metrics: [delivered], baseline: {cap: 10}}
"""
    )
    output = tmp_path / "out"
    result = _cli(
        tmp_path, "run", folder if directory else source, "--output-dir", output
    )
    records = sorted(output.rglob("*.run.json"))
    assert len(records) == 2
    expected_codes = []
    for record in records:
        warning, *other = read_run(record).warnings
        assert warning["code"] == "unpaired-link-ends"
        expected_codes.append([item["code"] for item in other])
        assert warning["place"]["source"] == str(source)
        assert (warning["place"]["line"], warning["place"]["column"]) == (4, 16)
    assert sorted(expected_codes) == [[], ["traffic-exceeds-links"]]
    assert result.stderr.count(f"Warning: {warning['message']}") == 2


_LATE = """network:
  links:
    w: {ends: ['a[$i]', 'b[$i]'], capacity: 10}
domains:
  net:
    nodes: '**'
    forwarding:
      routing: shortest_paths
      admission: none
      allocation: weighted
      edge_weights: t
      weights: {t: {entries: [{router: 'a[1]', link: x, value: 1}]}}
demands: {d: {source: 'a[1]', destination: 'b[1]', rate: 1}}
questions: {q: {type: placement, demands: d}}
"""
_START = """network:
  nodes: {a: {count: 3}, b: {count: 2}}
  links: {x: {ends: ['a[1]', 'b[1]'], capacity: 10}, y: {ends: ['a[1]', 'b[1]'], capacity: 10}}
"""


def _added_study(folder: Path, name: str, external: bool, lead: str = "") -> Path:
    source = folder / f"{name}.yaml"
    if external:
        (folder / "late.yaml").write_text(_LATE)
        step = "  - add: {file: late.yaml}\n"
    else:
        step = "  - add:\n" + textwrap.indent(_LATE, "      ")
    source.write_text(f"{lead}{_START}recipe:\n{step}")
    return source


def _pointed(place: dict) -> tuple[str, str]:
    line = Path(place["source"]).read_text().splitlines()[place["line"] - 1]
    return Path(place["source"]).name, line[place["column"] - 1 :]


@pytest.mark.parametrize("external", [False, True])
def test_added_records_are_named_at_their_declaration(tmp_path, external):
    source = _added_study(tmp_path, "study", external)
    declared = "late.yaml" if external else "study.yaml"
    inputs = [part for path in tmp_path.glob("*.yaml") for part in ("--input", path)]
    checked = json.loads(_cli(tmp_path, "check", source, *inputs, "--json").stdout)
    (warning,) = checked["data"]["warnings"]
    assert _pointed(warning["place"]) == (declared, "'a[$i]', 'b[$i]'], capacity: 10}")
    assert (
        f"Warning: {warning['message']}"
        in _cli(tmp_path, "check", source, *inputs).stderr
    )

    (job,) = read_study_file(source, output_dir=tmp_path).jobs
    run = run_jobs([job])[job.row]
    assert list(run.warnings) == [warning]
    (issue,) = run["q"].issues
    assert "none for its next hop" in issue["message"]
    (place,) = issue["places"]
    assert _pointed(place) == (
        declared,
        "{entries: [{router: 'a[1]', link: x, value: 1}]}}",
    )


def test_files_that_share_a_prefix_name_their_own_lines(tmp_path):
    jobs = [
        replace(job, row=name, output=tmp_path / f"{name}.run.json")
        for name, lead in (("first", ""), ("second", "# One more line\n"))
        for job in read_study_file(
            _added_study(tmp_path, name, False, lead), output_dir=tmp_path
        ).jobs
    ]
    batch = run_jobs(jobs, processes=1)
    lines = []
    for name in ("first", "second"):
        (warning,) = batch[name].warnings
        assert _pointed(warning["place"])[0] == f"{name}.yaml"
        lines.append(warning["place"]["line"])
    assert lines[1] == lines[0] + 1


def _swap_ends(model):
    document = model_document(model)
    document["network"]["links"]["w"]["ends"].reverse()
    return build_model(document)


def test_a_record_that_a_later_step_changed_has_no_declaration(tmp_path):
    source = _added_study(tmp_path, "study", False)
    source.write_text(source.read_text() + "  - swap: {}\n")
    steps = {**builtin_steps(), "swap": Step(_swap_ends, writes=("network",))}
    file = read_study_file(source, output_dir=tmp_path, steps=steps)
    batch = run_jobs(file.jobs, steps=steps)
    (row,) = batch
    (warning,) = batch[row].warnings
    assert (warning["place"]["source"], warning["place"]["line"]) == ("<records#1>", 0)
    (issue,) = batch[row]["q"].issues
    assert _pointed(issue["places"][0])[0] == "study.yaml"
