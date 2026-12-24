"""Study says what extra capacity buys, in the words of a real answer."""

import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

import netlab_ui
from netlab import ModelJob, _screen_cache, read_run, readings, run_jobs
from netlab.views import ScreenStudy, study_view
from netlab_ui import _inspection
from netlab_ui._project_files import ProjectFiles

TESTS = Path(__file__).parent
LINE = """
units: {rate: Gb/s, resolution: 1}
components:
  Box: {capex: 100, power: 1, power_max: 1}
network:
  nodes: {A: {hardware: {component: Box, count: 1}}, B: {}}
  links: {ab: {ends: [A, B], capacity: 10}}
domains:
  net: {nodes: '**', forwarding: {routing: shortest_paths}}
demands:
  x: {source: A, destination: B, rate: 10}
failures: {one: {links: '*', any: 1}}
questions:
  most: {type: max_scale, demands: x, resolution: 0.5}
  placed: {type: placement, demands: x, failures: one}
"""


REPORT = {
    "axis": "design",
    "baseline": "now",
    "metrics": ["alpha_star"],
    "max_scale": "most",
    "placement": "placed",
}


def _worker(folder, operation, *values):
    """What a worker of the workspace sends for one operation."""
    sent = []
    answered = _inspection._send_result(
        SimpleNamespace(send_bytes=sent.append),
        lambda: _inspection._screen(operation, (folder, *values)),
    )
    (reply,) = map(json.loads, sent)
    return answered, reply


def test_saved_summaries_price_the_delivery_as_the_records_do(tmp_path, monkeypatch):
    monkeypatch.setattr(_screen_cache, "_cache_root", lambda: tmp_path / "cache")
    jobs = []
    # Any one of two lines fails. The other design has a wider second line.
    for name, capacity, capex in (("now", 4, 100), ("wide", 8, 160)):
        document = yaml.safe_load(LINE)
        links = document["network"]["links"]
        links["ab"]["capacity"], links["ba"] = 10, {**links["ab"], "capacity": capacity}
        document["components"]["Box"]["capex"] = capex
        output = tmp_path / f"{name}.run.json"
        coordinates = {"design": name}
        asked = readings(REPORT)
        jobs.append(
            ModelJob(
                name, document, output, workers=1, coordinates=coordinates, **asked
            )
        )
    run_jobs(tuple(jobs), report=REPORT)
    runs = [read_run(job.output) for job in jobs]
    report = {
        **REPORT,
        "coordinates": {job.row: dict(job.coordinates) for job in jobs},
    }
    stage = tmp_path / "stage"
    stage.mkdir()
    project = ProjectFiles(tmp_path)
    try:
        artifacts = [project.artifact((job.output.name,)) for job in jobs]
        for _turn in range(2):
            rows = []
            for artifact, run in zip(artifacts, runs, strict=True):
                values = artifact, None, run.content_sha256, report
                done, reply = _worker(stage, "screen_summary", *values)
                assert done, reply
                rows.append(reply["value"])
            # The second turn reads no record.
            monkeypatch.setattr(_inspection, "_read_run", None)
        request = {"selection": {}}
        names, receipts = [job.row for job in jobs], None
        values = "study", request, rows, names, report, False, {}, receipts
        done, reply = _worker(stage, "screen_view", *values)
        assert done, reply
    finally:
        project.close()
    direct = study_view(ScreenStudy.from_runs(runs, report=report), **request)
    capacity = reply["value"]["extra_capacity"]
    assert capacity == json.loads(json.dumps(direct["extra_capacity"]))
    fields = {field["key"]: field for field in capacity["fields"]}
    # Half of the outcomes leave only the second line. It carries 4 or 8 of the 10,
    # so the mean is 2 more for 60 more.
    assert fields["added_mean_delivery"]["value"]["exact"] == "2/1"
    assert fields["capex_per_added_mean_delivery"]["value"]["exact"] == "30/1"


def test_an_internal_error_is_not_a_wrong_selection(tmp_path, monkeypatch):
    def fail(*_, **__):
        raise TypeError("unhashable type: 'dict'")

    monkeypatch.setattr("netlab.views.study_view", fail)
    values = "study", {"selection": {}}, [], [], {}, False, {}, None
    done, reply = _worker(tmp_path, "screen_view", *values)
    assert not done
    message, code, _, status = reply["error"]
    assert (code, status) == ("failed", 500)
    assert "internal error TypeError" in message


def test_the_block_stands_after_the_bottleneck_and_asks_for_the_chosen_pair(tmp_path):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js runs the client modules, and it is not installed")
    jobs = []
    for name, capacity, capex in (("now", 10, 100), ("x2", 20, 400), ("x3", 25, 500)):
        document = yaml.safe_load(LINE)
        document["network"]["links"]["ab"]["capacity"] = capacity
        document["components"]["Box"]["capex"] = capex
        source = tmp_path / f"{name}.yaml"
        source.write_text(yaml.safe_dump(document))
        jobs.append(
            ModelJob(
                name,
                source,
                tmp_path / f"{name}.run.json",
                workers=1,
                coordinates={"design": name},
            )
        )
    run_jobs(tuple(jobs))
    study = ScreenStudy.from_runs(
        [read_run(job.output) for job in jobs],
        report=REPORT,
    )
    modules = tmp_path / "modules"
    shutil.copytree(Path(netlab_ui.__file__).parent / "static", modules)
    (modules / "package.json").write_text('{"type": "module"}')
    first = {"selection": {"question": "placed"}}
    later = {**first, "pair": {"before": "x2", "after": "x3"}}
    steps = {
        "screen": "study",
        "state": first,
        "nextState": later,
        "answers": {
            "first": study_view(study, **first),
            "next": study_view(study, **later),
        },
        "parts": {
            "heads": "h2",
            "fields": ".capacity-fields",
            "scales": ".capacity-scales",
        },
    }
    done = subprocess.run(
        [node, TESTS / "client_screen.mjs", modules],
        input=json.dumps(steps),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    played = json.loads(done.stdout)
    heads = played["before"]["heads"]
    place = heads.index("Bottleneck")
    assert heads[place + 1] == "What does the extra capacity buy?"
    # 300 more for 10 Gb/s more, then 100 more for one step of the search.
    (fields,) = played["before"]["fields"]
    assert "Added CAPEXonly the equipment that the author priced300" in fields
    assert "CAPEX per Gb/s of added limit30" in fields
    (scales,) = played["before"]["scales"]
    assert "1.0×A, out2.0×A, out" in scales
    (fields,) = played["after"]["fields"]
    assert "one grid step" in fields
    (scales,) = played["after"]["scales"]
    assert "2.0×A, out2.5×A, out" in scales
    assert played["requests"][-1]["pair"] == later["pair"]
