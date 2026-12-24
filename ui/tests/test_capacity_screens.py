"""Study says what extra capacity buys, in the words of a real answer."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

import netlab_ui
from netlab import ModelJob, read_run, run_jobs
from netlab.views import ScreenStudy, study_view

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
        report={
            "axis": "design",
            "baseline": "now",
            "metrics": ["alpha_star"],
            "max_scale": "most",
            "placement": "placed",
        },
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
