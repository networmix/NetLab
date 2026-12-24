"""Campaigns in compare and diff, read from published records.

The network and its loss are real. The campaign is written into the answer, and
NetLab-Model derives and checks its rows. It starts at 0 with one target.
"""

import json
from copy import deepcopy
from fractions import Fraction
from pathlib import Path

import netlab_model as nm
import pytest
import yaml

import netlab
from netlab import ModelJob, read_run
from netlab._diff_text import diff_text
from netlab.artifacts import fingerprint
from netlab.jobs import _publish, _run_job
from netlab.results import Quantity
from netlab.study_file import read_study_file
from netlab.views import summary_text, summary_view

MODEL = Path(__file__).parent / "data/models/timed_outage.yaml"
OLD, NEW = {"value": 41}, {"value": 42}
REPORT = {
    "metrics": ["campaigns"],
    "loss_over_time": "/timed",
    "axis": "design",
    "baseline": "slow",
}


def _record(path, coordinates, stop, events, course):
    """Publish a run of the model with a campaign whose one job ends at ``stop``."""
    model = yaml.safe_load(MODEL.read_text())
    model["questions"].pop("static")
    path.parent.mkdir(exist_ok=True)
    job = ModelJob(
        path.name.split(".")[0],
        model,
        path,
        coordinates=coordinates,
        workers=1,
        **netlab.readings(REPORT),
    )
    assert _publish(job, _run_job(job)).status == "completed"
    record = json.loads(path.read_text())
    (question,) = record["questions"]
    document = question["observation"]["document"]
    result = document["answers"][0]["result"]
    (run,) = result["studies"][0]["runs"]
    work = {"element": {"task": ["reload", "nodes", "A"]}, "cause": "reload"}
    sets = {"set": {"attrs.v": NEW}, "change": {}}
    added = [
        {
            "instant": 0,
            "element": {"campaign": "sw"},
            "kind": "campaign_stage",
            "stage": 0,
        },
        {"instant": 0, **work, "kind": "task_start", **sets},
        {"instant": stop, **work, "kind": "task_end", **sets},
        *(
            {
                "instant": at,
                "element": {"campaign": "sw"},
                "kind": f"campaign_{kind}",
                **more,
            }
            for at, kind, more in events
        ),
    ]
    made = sorted([*run["events"], *added], key=lambda event: event["instant"])
    moved = {e["position"]: i for i, e in enumerate(made, 1) if "position" in e}
    run["events"] = [
        {**e, "position": i, **({"batch": moved[e["batch"]]} if "batch" in e else {})}
        for i, e in enumerate(made, 1)
    ]
    run["campaigns"] = [
        {
            "campaign": "sw",
            "stages": [{"stage": 0, "start": 0}],
            "sick": [],
            "affected": [],
            "displaced": [],
            "finished": None,
            **course,
        }
    ]
    run["values"] = [
        {
            "field": "attrs.v",
            "steps": [
                {"start": 0, "stop": stop, "counts": [{**OLD, "count": 1}]},
                {"start": stop, "stop": 4, "counts": [{**NEW, "count": 1}]},
            ],
            "most": 1,
            "most_time": 4,
        }
    ]
    run["tasks"] = [
        {"plan": "reload", "done": 1, "not_started": 0, "not_finished": 0, "end": stop}
    ]
    result["campaigns"] = [
        {"campaign": "sw", "start": 0, "stages": 1, "targets": 1, "plans": ["reload"]}
    ]
    initial = [{**OLD, "targets": [["nodes", "A"]]}]
    result["fields"] = [{"field": "attrs.v", "initial": initial}]
    document["schema"] = "netlab-answers/7"
    checked = nm.build_answers(deepcopy(document))
    question["observation"]["document"] = checked
    question["expected"]["answer_sha256"] = fingerprint(checked)
    del record["content_sha256"]
    record["content_sha256"] = fingerprint(record)
    path.write_text(json.dumps(record))
    return job, read_run(path)


def _course(**more):
    return {"outcome": "finished", **more}


SICK = [["nodes", "A"]]

# When the job ends, the events of the campaign after its start, and its row.
COURSES = {
    "slow": (2, [(3, "finished", {"stage": 0})], _course(finished=3, end=3)),
    "fast": (1, [(2, "finished", {"stage": 0})], _course(finished=2, end=2)),
    "bad": (
        1,
        [
            (1, "affected", {"affected": 1, "targets": SICK}),
            (1, "sick", {"ill": 1, "of": 1, "targets": SICK}),
            (3, "closed", {"stage": 0}),
        ],
        _course(outcome="closed", sick=[[1, 3, 1, 1]], affected=[[1, 1]], end=3),
    ),
}


@pytest.fixture(scope="module", autouse=True)
def _sim():
    pytest.importorskip("netlab_sim.frontend")


@pytest.fixture(scope="module")
def records(tmp_path_factory):
    folder = tmp_path_factory.mktemp("campaigns")
    return {
        design: _record(folder / f"{design}.json", {"design": design}, *course)
        for design, course in COURSES.items()
    }


def _claim(variant, metric):
    return {"variant": variant, "metric": metric, "normalization": "difference"}


def test_compare_reads_campaigns(records):
    jobs = [job for job, _ in records.values()]
    claims = {
        "faster": _claim("fast", "campaigns.time_to_finish"),
        "hurt": _claim("bad", "campaigns.mean_affected"),
        "late": _claim("bad", "campaigns.time_to_finish"),
        "sooner": _claim("fast", "maintenance.mean_end"),
        "same": _claim("fast", "maintenance.mean_done"),
    }
    metrics = ["campaigns", "maintenance"]
    report = {
        **REPORT,
        "metrics": metrics,
        "claims": claims,
        "family": list(claims),
        "significance": 0.05,
    }
    result = netlab.compare(
        jobs, {j.row: r for j, r in records.values()}, report=report
    )
    rows = {name: row["campaigns"]["value"] for name, row in result["rows"].items()}
    assert {name: (v["finished"], v["closed"]) for name, v in rows.items()} == {
        "slow": (1, 0),
        "fast": (1, 0),
        "bad": (0, 1),
    }
    assert rows["bad"]["mean_sick"] == Quantity(Fraction(2), "s")
    text = summary_text(summary_view(result, rows=jobs, report=report))
    assert "share of runs with the campaign finished" in text
    assert "mean time to finish, s" in text
    found = result["claims"]
    assert (found["faster"]["estimate"], found["faster"]["effect_unit"]) == (-1, "s")
    assert (found["hurt"]["estimate"], found["hurt"].get("effect_unit")) == (1, None)
    assert (found["sooner"]["estimate"], found["sooner"]["effect_unit"]) == (-1, "s")
    assert (found["same"]["estimate"], found["same"].get("effect_unit")) == (0, None)
    assert found["late"]["estimate"] is None
    assert "left the campaign closed" in json.dumps(found["late"], default=str)


def test_a_study_compares_the_patience_of_a_campaign(tmp_path):
    text = (MODEL.parent / "release.yaml").read_text()
    file = tmp_path / "patience.yaml"
    study = (
        "study: {vars: {patience: [40, 20]}, metrics: [campaigns, maintenance, health],"
        " maintenance_plan: undo}\n"
    )
    file.write_text(text + study)
    source = read_study_file(file, output_dir=tmp_path)
    jobs = list(source.jobs)
    report = source.report_for(source.preview(jobs[0]))
    rows = {}
    for job in jobs:
        result = netlab.run(source.preview(job), workers=1)
        found = netlab.measure(result, report=report)
        rows[job.coordinates["patience"]] = found, result["timed"]
    # R[2] fails when it gets the release at 100 s, and the campaign closes on time.
    for patience, (found, question) in rows.items():
        value = found["campaigns"]["value"]
        (run,) = question.time_studies[0].runs
        assert run.campaigns[0].end == Quantity(Fraction(100 + patience), "s")
        assert value["mean_sick"] == Quantity(Fraction(patience), "s")
        assert (value["closed"], value["mean_affected"]) == (1, 1)
        # Two of four routers are down together for 10 s and lose 4 of 24 Gb/s.
        assert run.lost.amount == 40
        undo = found["maintenance"]["value"]
        assert (undo["mean_done"], undo["mean_left"]) == (2, 0)
        assert undo["mean_end"] == Quantity(Fraction(110 + patience), "s")
        # R[2] is unhealthy until it has 40 again.
        health = found["health"]["value"]
        assert health["mean_broken"] == 1
        assert health["mean_unhealthy"] == Quantity(Fraction(10 + patience), "s")


def test_diff_reads_campaigns(tmp_path):
    for name in ("slow", "bad"):
        _record(tmp_path / name / "row.run.json", {}, *COURSES[name])
    report = netlab.diff(tmp_path / "slow", tmp_path / "bad")
    (answer,) = report["groups"][0]["pairs"][0]["answers"]
    metrics = answer["metrics"]
    assert metrics["campaign sw.finished"]["delta"]["exact"] == "-1/1"
    assert metrics["campaign sw.mean_sick"]["delta"]["exact"] == "2/1"
    assert metrics["campaign sw.time_to_finish"]["after"] is None
    assert metrics["field attrs.v.most_values"]["delta"]["exact"] == "0/1"
    # The job ends at 2 in one record and at 1 in the other.
    assert metrics["plan reload.mean_end"]["delta"]["exact"] == "-1/1"
    assert metrics["plan reload.mean_done"]["delta"]["exact"] == "0/1"
    text = diff_text(report)
    first = text[: text.index("Details for")]
    assert "campaign sw.closed  0 share of runs → 1 share of runs" in first
    assert "campaign sw.mean_affected  0 targets → 1 targets" in first


def test_a_campaign_name_needs_its_metric(records):
    _, run = records["slow"]
    report = {"metrics": ["time_metrics"], "loss_over_time": "/timed", "campaign": "sw"}
    with pytest.raises(ValueError, match="campaign requires the campaigns metric"):
        netlab.measure(run, report=report)
    report = {**report, "health_policy": "x"}
    del report["campaign"]
    with pytest.raises(ValueError, match="health_policy requires the health metric"):
        netlab.measure(run, report=report)
    report = {"metrics": ["campaigns"], "loss_over_time": "/timed", "campaign": "os"}
    reading = netlab.measure(run, report=report)["campaigns"]
    assert "no campaign 'os', only sw" in reading["reason"]
