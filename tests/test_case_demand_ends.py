"""Case text must agree with the subsequent map, including its city labels."""

import json

import pytest

from netlab import ModelJob, read_run
from netlab._screen_case import record_case_view
from netlab.jobs import _publish, _run_job
from netlab.views import RunExplorer

MODEL = """
units: {rate: Gb/s, resolution: 1}
physical:
  metro-east-1: {attrs: {lat: 42, lon: -71}, physical: {rack: {}}}
  metro-west-2: {attrs: {lat: 48, lon: -122}}
  neighbor: {attrs: {lat: 42, lon: -71}}
network:
  nodes:
    A: {location: /metro-east-1/rack}
    B: {location: /metro-west-2}
    C: {location: /neighbor}
  links: {ab: {ends: [A, B], capacity: 10}}
domains:
  wan:
    nodes: '**'
    forwarding: {routing: centralized_te, admission: controlled, source_allocation: optimized}
demands: {d: {source: A, destination: B, rate: 10}}
failures: {cable: {links: ab}}
questions: {placed: {type: placement, demands: d, failures: [cable]}}
"""


@pytest.mark.parametrize(
    ("source", "label", "direct"),
    [
        (MODEL, "East", True),
        (MODEL.replace("source: A,", "source: [A, C], mode: combine,"), "East", True),
        (
            MODEL.replace("source: A,", "source: [A, C], mode: combine,").replace(
                "/neighbor", "/metro-east-1/rack"
            ),
            "East",
            True,
        ),
        (
            MODEL.replace("lat: 42, lon: -71}}", "lat: 43, lon: -71}}"),
            "metro-east-1",
            True,
        ),
        (MODEL.replace("{attrs: {lat: 48, lon: -122}}", "{}"), "East", False),
        (MODEL.replace("{location: /metro-east-1/rack}", "{}"), "A", True),
        (
            MODEL.replace("lat:", "xx:").replace("lon:", "yy:"),
            "metro-east-1/rack",
            True,
        ),
        (MODEL.replace("lat: 48", "lat: 98"), "East", False),
        (MODEL.replace("lat: 48, ", ""), "East", False),
        (
            MODEL.replace("lat: 42, lon: -71", "lat: 90, lon: -71").replace(
                "lon: -71}}", "lon: 10}}"
            ),
            "East",
            True,
        ),
    ],
)
def test_text_before_map(tmp_path, source, label, direct):
    path = tmp_path / "source.yaml"
    path.write_text(source)
    job = ModelJob("sites", path, tmp_path / "sites.run.json", workers=1)
    assert _publish(job, _run_job(job)).status == "completed"
    run = read_run(job.output)
    explorer = RunExplorer(run)
    ref = dict(
        record_revision=run.content_sha256,
        question="placed",
        study_index=0,
        case_index=1,
    )
    options = dict(snapshot="f" * 64, ref=ref, title="placed", variant="test")
    text = record_case_view(run, explorer, map=False, **options)
    assert text["losses"]["rows"][0]["from"][0]["label"] == label
    if direct:
        assert explorer._graph is None
    mapped = record_case_view(run, explorer, map=True, **options)
    assert json.dumps(text["losses"]) == json.dumps(mapped["losses"])
    assert json.dumps(text) == json.dumps(
        record_case_view(run, explorer, map=False, **options)
    )
