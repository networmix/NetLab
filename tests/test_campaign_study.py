"""Campaigns in compare and diff, read from published records.

The network and its loss are real. The campaign is written into the answer, and
NetLab-Model derives and checks its rows. It starts at 0 with one target.
"""

import csv
import json
from copy import deepcopy
from fractions import Fraction
from io import StringIO
from pathlib import Path

import netlab_model as nm
import pytest
import yaml

import netlab
from netlab import ModelJob, read_run
from netlab._diff_text import diff_text
from netlab._failure_laws import read_value_failures, value_failure_difference
from netlab.artifacts import fingerprint
from netlab.jobs import _publish, _run_job
from netlab.results import Quantity
from netlab.study_file import read_study_file
from netlab.views import (
    ScreenStudy,
    case_screen_view,
    comparison_view,
    study_view,
    summary_text,
    summary_view,
    table_view,
)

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
    old_events = run["events"]
    made = sorted(enumerate([*old_events, *added]), key=lambda item: item[1]["instant"])
    moved = {old: new for new, (old, _) in enumerate(made)}
    positions = {
        (event["instant"], event["position"]): moved[old] + 1
        for old, event in enumerate(old_events)
    }
    run["events"] = [
        {
            **event,
            "position": moved[old] + 1,
            **(
                {"batch": positions[event["instant"], event["batch"]]}
                if "batch" in event
                else {}
            ),
        }
        for old, event in made
    ]
    for kind in ("steps", "changes"):
        for row in run["recovery"][kind]:
            if "event" in row:
                row["event"] = moved[row["event"]]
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
        {
            "campaign": "sw",
            "start": 0,
            "stages": 1,
            "targets": 1,
            "plans": ["reload"],
            "set": {"attrs.v": NEW},
        }
    ]
    initial = [{**OLD, "targets": [["nodes", "A"]]}]
    result["fields"] = [{"field": "attrs.v", "initial": initial}]
    document["schema"] = "netlab-answers/10"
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
        "peak": _claim("fast", "maintenance.max_concurrent"),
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
    assert result["rows"]["slow"]["maintenance"]["value"]["max_concurrent"] == 1
    text = summary_text(summary_view(result, rows=jobs, report=report))
    assert "share of runs with the campaign finished" in text
    assert "mean time to finish, s" in text
    found = result["claims"]
    assert (found["peak"]["estimate"], found["peak"].get("effect_unit")) == (0, None)
    assert (found["faster"]["estimate"], found["faster"]["effect_unit"]) == (-1, "s")
    assert (found["hurt"]["estimate"], found["hurt"].get("effect_unit")) == (1, None)
    assert (found["sooner"]["estimate"], found["sooner"]["effect_unit"]) == (-1, "s")
    assert (found["same"]["estimate"], found["same"].get("effect_unit")) == (0, None)
    assert found["late"]["estimate"] is None
    assert "left the campaign closed" in json.dumps(found["late"], default=str)


def test_peak_work_in_tables_and_csv(records):
    _, record = records["slow"]
    study = ScreenStudy.from_runs([record], report={"maintenance_plan": "reload"})
    query = {"selection": {"question": "timed"}, "table": "runs"}
    table = table_view(study, **query)
    (row,) = table["rows"]
    assert row["max_concurrent"] == {"exact": "1/1", "approx": 1, "unit": None}
    (row,) = csv.DictReader(StringIO(table_view(study, **query, format="csv")))
    assert row["max_concurrent"] == "1"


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


def _changed(**changes):
    """The documented release with other settings of its parts."""
    model = yaml.safe_load((MODEL.parent / "release.yaml").read_text())
    for path, value in changes.items():
        *parents, name = path.split("__")
        part = model
        for parent in parents:
            part = part[int(parent) if parent.isdecimal() else parent]
        if value is None:
            del part[name]
        else:
            part[name] = deepcopy(value)
    return model


def _release(folder, coordinates=None, row=None, **changes):
    """Publish the documented release with other settings of its parts."""
    model = _changed(**changes)
    folder.mkdir()
    job = ModelJob(
        row or folder.name,
        model,
        folder / f"{row or folder.name}.run.json",
        coordinates=coordinates or {},
        workers=1,
        **netlab.readings({**REPORT, "metrics": ["campaigns", "time_metrics"]}),
    )
    return job


def _publish_release(folder, *args, **changes):
    job = _release(folder, *args, **changes)
    assert _publish(job, _run_job(job)).status == "completed"
    return job


OUTAGE = "questions__timed__outages__0__"
FIVE = {"mean": 5, "distribution": "constant"}
REPAIRED = {"failures": "defect", "time_to_repair": FIVE}
CHANCE = "failures__defect__probability"
DRAWN = {CHANCE: 0.5, "questions__timed__iterations": 5, "questions__timed__seed": 1}
PILOT = {"campaigns__release__select": {"nodes": ["R[1]", "R[2]"]}}
ALL = {"failures__defect__any": "all"}
WIDE = {"failures__defect__nodes": ["R[1]", "R[2]"], **ALL}
BEYOND = {"failures__defect__nodes": ["R[2]", "R[4]"], **ALL}
LINKS = {
    "network__links__up__attrs": {"version": 40},
    "campaigns__release__select": {"links": "up"},
    "health__watch__nodes": None,
    "health__watch__links": "up",
    "failures": {
        "defect": {
            "links": "up",
            "match": {"attrs.version": 41},
            "any": "all",
            "effect": "drop",
        }
    },
}
TAGGED = {
    "campaigns__release__set": {"attrs.version": {"tag": 41, "share": 0.5}},
    "failures__defect__match": {"attrs.version.tag": 41},
}
ONE_WAY = {**LINKS, "failures__defect__from": "A"}


def _defect(*nodes, **fields):
    """Routers that fail at 41: all of them, unless the fields say which."""
    names = [f"R[{node}]" for node in nodes]
    if len(nodes) > 1 and not fields:
        fields = {"any": "all"}
    return {"nodes": names, "match": {"attrs.version": 41}, **fields}


def _outages(*names, **sets):
    """Failure sets, and an item of ``outages`` for each name with its own start."""
    outages = [
        {"failures": name, "while": "matches", "start": start}
        for start, name in enumerate(names, 1)
    ]
    return {"failures": sets, OUTAGE[:-5]: outages}


HALF = _defect(1, 2, probability=0.5)
TWICE = {**DRAWN, **_outages("one", "one", one=HALF, two=HALF)}
APART = {**DRAWN, **_outages("one", "two", one=HALF, two=HALF)}
BOTH = {"one": _defect(1), "two": _defect(2), "both": _defect(1, 2)}
ONLY_ONE = {"campaigns__release__select": {"nodes": "R[1]"}}
PICK = {**DRAWN, **_outages("one", one=_defect(1, 2, 3, any=1))}


def _modes(*modes, **sets):
    policy = [dict(weight=w, failures=failures) for w, *failures in modes]
    return {**DRAWN, **_outages("mix", **BOTH, mix={"modes": policy})}


MIX = _modes((1, "one", "two"), (3, "two"))
WRITTEN = "written in another way"


def _grouped(*failing, **group):
    """Routers that fail at 41, each by itself, and take their failure domain along."""
    policy = {"modes": [{"weight": 1, "failures": ["set"]}], "expand_groups": True}
    return {
        **_outages("all", set=_defect(*failing), all=policy),
        "domains__risk": {"failure": {}, **group},
    }


FIFTH = {"network__nodes__R__count": 5, "campaigns__release__stages__0__first": 1}


@pytest.mark.parametrize(
    ("before", "after", "reason"),
    [
        # The pilot breaks too, or R[2] breaks at another time.
        ({}, WIDE, "different failures by value"),
        ({}, {OUTAGE + "start": 150}, "different failures by value"),
        ({}, {OUTAGE + "after": FIVE}, "different failures by value"),
        ({}, {OUTAGE[:-5]: [REPAIRED]}, "different failures by value"),
        (DRAWN, {**DRAWN, CHANCE: 0.6}, "different failures by value"),
        (DRAWN, {**DRAWN, "vars__patience": 20}, None),
        ({}, {"failures__defect__match": {"attrs.version": 40}}, "different"),
        ({}, {"questions__timed__outages": []}, "different failures by value"),
        ({}, {"questions__timed__quiet_time": 3}, "different question objectives"),
        # The first campaign never reaches R[4], so its run cannot tell of it.
        (PILOT, BEYOND, "different failures by value"),
        ({}, PILOT, None),
        (TAGGED, {**TAGGED, **WIDE}, "different failures by value"),
        (TAGGED, {**TAGGED, "vars__patience": 20}, None),
        # The links fail both ways, or only from A.
        (LINKS, ONE_WAY, "different failures by value"),
        (ONE_WAY, {**ONE_WAY, "vars__patience": 20}, None),
        # Two items with one policy fail the same routers, and with two they do not.
        (TWICE, APART, "different failures by value"),
        (APART, {**APART, **_outages("two", "one", one=HALF, two=HALF)}, None),
        (TWICE, {**DRAWN, **_outages("b", "b", b=HALF)}, None),
        # The question turns to another set while the campaign reaches further.
        (
            {**ONLY_ONE, **_outages("one", **BOTH)},
            _outages("both", **BOTH),
            "different failures by value",
        ),
        ({**ONLY_ONE, **_outages("both", **BOTH)}, _outages("both", **BOTH), None),
        # The order of sets and modes, the split into sets, and `any` of all.
        (MIX, _modes((6, "two"), (2, "two", "one")), None),
        (MIX, _modes((1, "both"), (3, "two")), None),
        (MIX, _modes((1, "one", "two"), (1, "two")), WRITTEN),
        # The same odds, but `any` and modes are not matched with each other.
        (
            {**DRAWN, **_outages("one", one=_defect(1, 2, any=1))},
            _modes((1, "one"), (1, "two")),
            WRITTEN,
        ),
        # Only the wider campaign breaks R[2], and only its R[2] takes a link along.
        (
            {**ONLY_ONE, **_grouped(1, 2, nodes=["R[2]"])},
            _grouped(1, 2, nodes=["R[2]"], links="up"),
            "other elements fail together",
        ),
        (
            {**ONLY_ONE, **_grouped(1, 2, nodes=["R[2]"], links="up")},
            _grouped(1, 2, nodes=["R[2]"], links="up"),
            None,
        ),
        # The new router takes an old one along, or nothing.
        (
            _grouped(1, 2, nodes=["R[1]"]),
            {**FIFTH, **_grouped(1, 2, 5, nodes=["R[1]", "R[5]"])},
            "other elements fail together",
        ),
        (
            _grouped(1, 2, nodes=["R[1]"]),
            {**FIFTH, **_grouped(1, 2, 5, nodes=["R[1]"])},
            None,
        ),
        (
            _outages("both", **BOTH),
            _outages("all", all=_defect(1, 2, any=2)),
            None,
        ),
        # The campaign of one model changes links, and that of the other routers.
        (LINKS, {}, "different failures by value"),
        # One of two routers that can have the value fails, or one of three.
        ({**PICK, **PILOT}, PICK, WRITTEN),
        (PICK, {**PICK, "vars__patience": 20}, None),
        ({}, {"vars__patience": 20}, None),
        ({}, {"maintenance__undo__max_parallel": 1}, None),
        # Another router and another name for the same failure.
        ({}, {"network__nodes__R__count": 5}, None),
        (
            {},
            {
                "failures": {"bug": {"nodes": "R[2]", "match": {"attrs.version": 41}}},
                OUTAGE + "failures": "bug",
            },
            None,
        ),
    ],
)
def test_diff_subtracts_only_runs_of_one_failure_scenario(
    tmp_path, before, after, reason
):
    _publish_release(tmp_path / "before", row="row", **before)
    _publish_release(tmp_path / "after", row="row", **after)
    report = netlab.diff(tmp_path / "before", tmp_path / "after")
    (answer,) = report["groups"][0]["pairs"][0]["answers"]
    reading = answer["metrics"]["campaign release.mean_affected"]
    if reason is None:
        assert reading["delta"] is not None
        assert reading.get("reason") is None
    else:
        assert reading["delta"] is None
        assert reason in reading["reason"]


def _value_failures(document, question="timed"):
    model = nm.build_model(document)
    return read_value_failures(
        model, question, nm.ask(model, question).time, json.dumps(document)
    )


def test_comparing_single_target_campaigns_needs_no_draws():
    def failures(node):
        return _value_failures(
            _changed(
                **_outages("one", one=_defect(1, 2, any=1)),
                campaigns__release__select={"nodes": f"R[{node}]"},
            )
        )

    assert value_failure_difference(failures(1), failures(2)) is None


def test_diff_says_why_it_cannot_compare_failures_by_value(monkeypatch):
    def failures(**changes):
        return _value_failures(_changed(**changes))

    whole, pilot = failures(), failures(**PILOT)
    # Another question names the campaign, and that does not matter.
    doc = _changed()
    doc["questions"]["again"] = {**doc["questions"]["timed"]}
    again = _value_failures(doc, "again")
    assert value_failure_difference(again, pilot) is None

    def refused(model, question, reach):
        return sources(model, question, {("nodes", "attrs.version"): (["S"], [41])})

    sources = nm.value_sources
    monkeypatch.setattr(nm, "value_sources", refused)
    reason = value_failure_difference(whole, pilot)
    assert reason.startswith("failures by value cannot be compared: ")
    assert "'S'" in reason


@pytest.fixture(scope="module")
def windows(tmp_path_factory):
    folder = tmp_path_factory.mktemp("windows")
    long = _release(folder / "long", {"design": "slow"})
    short = _release(
        folder / "short", {"design": "short"}, questions__timed__horizon=150
    )
    report = {**REPORT, "metrics": ["campaigns", "time_metrics"]}
    return netlab.run_jobs([long, short], processes=1, report=report)


def test_values_over_different_horizons_are_not_subtracted(windows):
    plan = windows.study
    result = netlab.compare(plan, windows)
    (pair,) = comparison_view(result, plan=plan)["pairs"]
    assert {
        (reading["delta"], reading["usable"], reading["reason"])
        for reading in pair["metrics"].values()
    } == {(None, False, "horizon_mismatch")}
    affected = pair["metrics"]["campaigns.mean_affected"]
    assert affected["baseline"]["value"]["exact"] == "1/1"
    assert affected["message"] == (
        "long observes 200 s and short observes 150 s; "
        "values over different horizons are not subtracted"
    )
    text = summary_text(summary_view(result, rows=plan.rows, report=plan.report))
    assert "rows observe different horizons: 200 s, 150 s" in text


def test_the_study_screen_gives_no_ratio_over_different_horizons(windows):
    claims = {"loss": {**_claim("short", "time_metrics.weighted_loss")}}
    report = {
        **REPORT,
        "metrics": ["time_metrics"],
        "claims": claims,
        "family": ["loss"],
        "significance": 0.05,
    }
    study = ScreenStudy.from_runs(list(windows.values()), report=report)
    view = study_view(study, selection={"question": "timed"}, axis="design")
    short = next(v for v in view["variants"] if "short" in v["key"])
    assert short["values"]["loss"]["comparison"]["reason"] == "different-horizons"
    (claim,) = view["claims"]
    assert claim["pairs"] == {"used": 0, "total": 1, "missing": 1}


def test_claims_on_campaigns_need_one_rate_unit(tmp_path):
    jobs = [
        _publish_release(tmp_path / "slow", {"design": "slow"}),
        _publish_release(tmp_path / "other", {"design": "other"}, units__rate="Mb/s"),
    ]
    for metric in ("campaigns.closed", "maintenance.mean_done", "health.mean_broken"):
        report = {
            **REPORT,
            "metrics": [metric.partition(".")[0]],
            "maintenance_plan": "undo",
            "claims": {"same": _claim("other", metric)},
            "family": ["same"],
            "significance": 0.05,
        }
        if not metric.startswith("maintenance"):
            del report["maintenance_plan"]
        with pytest.raises(ValueError, match="'same' compares rows in different rate"):
            netlab.compare(
                jobs, {job.row: read_run(job.output) for job in jobs}, report=report
            )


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


def _named(tmp_path, study, **changes):
    """The report that ``check`` resolves for the documented release."""
    file = tmp_path / "named.yaml"
    model = _changed(**changes)
    file.write_text(yaml.safe_dump({**model, "study": study}))
    source = read_study_file(file, output_dir=tmp_path)
    return source.report_for(source.preview(next(iter(source.jobs))))


def test_check_refuses_a_metric_that_does_not_say_which_part(tmp_path):
    study = {"vars": {"patience": [40, 20]}, "metrics": ["campaigns", "maintenance"]}
    text = "maintenance plan, and question 'timed' has install, undo. Name one"
    with pytest.raises(nm.Refused, match=text):
        _named(tmp_path, study)
    assert _named(tmp_path, {**study, "maintenance_plan": "undo"})
    # A question with one campaign and one field needs no name for them.
    assert _named(tmp_path, {**study, "metrics": ["campaigns"]})
    two = {"campaigns__release__set": {"attrs.version": 41, "attrs.ring": 1}}
    with pytest.raises(nm.Refused, match="campaign field.*Name one"):
        _named(tmp_path, {**study, "metrics": ["campaigns"]}, **two)


def test_check_refuses_to_measure_a_deadline_that_is_not_there(tmp_path):
    study = {"vars": {"patience": [40, 20]}, "metrics": ["finish_by"]}
    with pytest.raises(nm.Refused, match="'timed' has no finish_by"):
        _named(tmp_path, study)
    assert _named(tmp_path, study, questions__timed__finish_by=100)


def test_the_order_of_the_fields_of_a_link_does_not_matter(tmp_path):
    job = _publish_release(tmp_path / "links", **LINKS, failures__defect__effect="down")
    record = json.loads(job.output.read_text())
    turned = json.loads(json.dumps(record, sort_keys=True))
    assert turned == record

    def shown(text):
        path = tmp_path / "shown.run.json"
        path.write_text(text)
        run = netlab.read_run(path)
        study = ScreenStudy.from_runs([run])
        ref = study.rows[0].observations[0].ref.view()
        view = case_screen_view(study, ref=ref, load=lambda _: run, map=False)
        return view["timeline"]["tracks"], summary_view(run)["questions"][0]["text"]

    tracks, text = shown(json.dumps(record))
    (row,) = tracks["campaigns"][0]["rows"]
    assert row["name"] == "up between A and R[1]"
    assert {bar["kind"] for bar in row["bars"]} >= {"down", "unhealthy"}
    assert shown(json.dumps(turned)) == (tracks, text)
