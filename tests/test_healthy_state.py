"""The healthy case is the network with nothing down, whatever its case lists as causes."""

import csv
import hashlib
import json
from fractions import Fraction
from io import StringIO

import netlab_model as nm
import pytest
import yaml

from netlab import ModelJob, compare, diff, measure, read_run, readings, run_jobs
from netlab._added_capacity import capacity_facts
from netlab._diff_text import diff_text
from netlab._screen_run import time_run_view
from netlab._time_failures import _failure, time_causes
from netlab._view_summary import (
    _element_text,
    answer_text,
    case_lines,
    time_run_lines,
)
from netlab.cli import main
from netlab.views import (
    RunExplorer,
    ScreenStudy,
    case_screen_view,
    summary_view,
    table_view,
    variants_view,
)
from tests.test_jobs import DIAMOND, _snap

METRICS = ("alpha_star", "delivered", "bac", "cost_power")
REPORT = {
    "metrics": list(METRICS),
    "placement": "plan",
    "max_scale": "most",
    "failure_study": "cuts",
    "bw_levels": [0.9],
    "reliable_bw_level": 0.9,
}


def _two_ducts(*modes):
    """A link of 100 in ``used``, and ``empty`` that carries nothing. 60 are offered."""
    ends = {"ends": ["X", "Y"], "length": 2}
    return {
        "units": {"rate": "Gb/s", "resolution": 1},
        "components": {"box": {"capex": 30, "power": 6, "power_max": 6}},
        "physical": {"X": {}, "Y": {}, "used": ends, "empty": dict(ends)},
        "network": {
            "nodes": {
                "A": {"location": "X", "hardware": {"component": "box"}},
                "B": {"location": "Y"},
            },
            "links": {"ab": {"ends": ["A", "B"], "via": "used", "capacity": 100}},
        },
        "domains": {
            "net": {"nodes": "**", "forwarding": {"routing": "shortest_paths"}}
        },
        "demands": {"d": {"source": "A", "destination": "B", "rate": 60}},
        "failures": {
            "cuts": {
                "modes": [
                    {"weight": weight, "failures": [{"physical": name} for name in cut]}
                    for weight, cut in modes
                ]
            }
        },
        "questions": {
            "plan": {"type": "placement", "demands": "d", "failures": ["cuts"]},
            "most": {
                "type": "max_scale",
                "demands": "d",
                "failures": ["cuts"],
                "resolution": 0.1,
            },
        },
    }


# A cut of the empty duct changes nothing, so both laws describe one set of networks.
MERGED = _two_ducts((97, ()), (1, ("used",)), (2, ("empty",)))
PLAIN = _two_ducts((99, ()), (1, ("used",)))


def _record(directory, name, document, **settings):
    path = directory / f"{name}.run.json"
    run_jobs([ModelJob(name, document, path, workers=1, **settings)])
    return read_run(path)


@pytest.fixture(scope="module")
def merged(tmp_path_factory):
    return _record(tmp_path_factory.mktemp("merged"), "row", MERGED, **readings(REPORT))


@pytest.fixture(scope="module")
def plain(tmp_path_factory):
    return _record(tmp_path_factory.mktemp("plain"), "row", PLAIN, **readings(REPORT))


def test_a_cut_without_effect_leaves_every_metric(merged, plain):
    case = merged["plan"].cases[0]
    # The case keeps both ways to reach this network, with 97% and 2%.
    assert [cause["element"] for cause in case.causes] == [{"physical": "empty"}]
    assert [weight for _, weight in case.cause_weights] == [
        Fraction(97, 100),
        Fraction(2, 100),
    ]
    values = measure(merged, report=REPORT)
    assert {name: values[name]["status"] for name in METRICS} == dict.fromkeys(
        METRICS, "established"
    )
    # 100 / 60 = 1.66 is 1.6 on a grid of 0.1.
    assert values["alpha_star"]["value"] == Fraction(16, 10)
    assert values["delivered"]["value"]["amount"] == 60
    assert values["bac"]["value"]["area"] == Fraction(99, 100)
    assert values == measure(plain, report=REPORT)


def _report_over_designs():
    return {
        **REPORT,
        "metrics": ["alpha_star", "bac"],
        "axis": "design",
        "baseline": "now",
    }


def _with_link(document, **link):
    links = {**document["network"]["links"], **link}
    return {**document, "network": {**document["network"], "links": links}}


def test_a_comparison_reads_the_healthy_load_and_added_capacity(tmp_path):
    report = _report_over_designs()
    more = {"ends": ["A", "B"], "via": "used", "capacity": 200}
    designs = {"now": MERGED, "more": _with_link(MERGED, ab=more)}
    jobs = [
        ModelJob(
            name,
            document,
            tmp_path / f"{name}.run.json",
            coordinates={"design": name},
            workers=1,
            **readings(report),
        )
        for name, document in designs.items()
    ]
    batch = run_jobs(jobs, report=report)
    result = compare(batch.study, batch)
    loads = result["healthy_loads"]
    assert set(loads) == set(designs)
    for load in loads.values():
        assert {name: rate.amount for name, rate in load.items()} == {
            "offered": 60,
            "delivered": 60,
        }
    limits = {name: capacity_facts(batch[name], report) for name in designs}
    # The grid step is 0.1: 100 / 60 is 1.6 and 200 / 60 is 3.3.
    assert {name: facts["limit"]["value"] for name, facts in limits.items()} == {
        "now": "8/5",
        "more": "33/10",
    }


def test_diff_pairs_the_healthy_network_with_itself(tmp_path):
    # Another link makes the cut of the empty duct a case of its own.
    other = {"ends": ["A", "B"], "via": "empty", "capacity": 100}
    for name, document in (("a", MERGED), ("b", _with_link(MERGED, cd=other))):
        (tmp_path / name).mkdir()
        _record(tmp_path / name, "row", document)
    (group,) = diff(tmp_path / "a", tmp_path / "b")["groups"]
    (pair,) = group["pairs"]
    (answer,) = [item for item in pair["answers"] if item["question"] == "plan"]
    weights = {
        "+".join(cause["element"]["physical"] for cause in case["causes"]): [
            value and value["exact"]
            for side in ("before", "after")
            for value in [case["metrics"]["weight"][side]]
        ]
        for case in answer["cases"]
    }
    assert weights == {
        "": ["99/100", "97/100"],
        "used": ["1/100", "1/100"],
        "empty": [None, "1/50"],
    }


DRAINED, TAKEN_DOWN = {"drain": "hard"}, {"effect": "down"}


@pytest.fixture(scope="module", params=[DRAINED, TAKEN_DOWN], ids=["drain", "down"])
def at_work(request, tmp_path_factory):
    """Work on one of two links of 40. 60 are offered, and the other link can fail."""
    document = _two_ducts((97, ()), (1, ("used",)), (2, ("empty",)))
    link = {"ends": ["A", "B"], "capacity": 40}
    document["network"]["links"] = {"ab": {**link, "via": "used"}, "other": link}
    document["units"]["time"] = "s"
    document["domains"]["net"]["drain"] = {"hard": "exclude"}
    document["maintenance"] = {
        "swap": {"select": {"links": "other"}, "duration": 9, "phases": [request.param]}
    }
    for question in document["questions"].values():
        question["maintenance"] = {"swap": {"any": 1}}
    path = tmp_path_factory.mktemp("work")
    return _record(path, "row", document, **readings(REPORT))


def test_work_that_takes_a_link_down_leaves_the_reference_of_its_state(at_work):
    # The state alone carries 40 of 60, whether the link is drained or down. A cut of
    # the empty duct changes nothing in it, and a cut of the used one takes the rest.
    alone, cut, *same = at_work["plan"].cases
    delivered = [case.delivered["d"].amount for case in (alone, cut, *same)]
    assert delivered == [40, 0, 40][: len(delivered)]
    values = measure(at_work, report=REPORT)
    assert {name: values[name]["status"] for name in METRICS} == dict.fromkeys(
        METRICS, "established"
    )
    # 40 / 60 = 0.66 is 0.6 on a grid of 0.1.
    assert values["alpha_star"]["value"] == Fraction(6, 10)
    assert values["delivered"]["value"]["amount"] == 40
    assert values["bac"]["value"]["area"] == Fraction(99, 100)
    study = ScreenStudy.from_runs([at_work])
    rows = table_view(study, selection={"question": "plan"}, table="cases")["rows"]
    kinds = {row["kind"]: row["healthy"] for row in rows}
    assert kinds["During swap of other"] and not kinds.keys() & {
        "No failure",
        "Cause not recorded",
    }


def test_a_network_under_planned_work_is_named_by_the_work(at_work):
    # A link is out of service although nothing failed, so "no failure" or "healthy"
    # would hide it. The page of the case, the tables, their CSV and the text agree.
    name = "During swap of other"
    plan, *_ = answer_text(at_work["plan"], {})["studies"][0]["text"]
    assert plan["text"].startswith("during swap of other 40 of 60 Gb/s")
    said = case_lines(at_work["plan"], 0)
    assert "during swap of other" in said[0] and "  no failure" not in said
    most = " ".join(line["text"] for line in answer_text(at_work["most"], {})["text"])
    assert "healthy" not in most and "no failure" not in most

    study = ScreenStudy.from_runs([at_work])
    chosen = {"question": "plan"}
    for table in ("cases", "case_summary", "demands"):
        view = table_view(study, selection=chosen, table=table, load=lambda _: at_work)
        rows = {row["kind"] for row in view["rows"]}
        assert "No failure" not in rows, table
        assert table == "demands" or name in rows, table
    text = table_view(study, selection=chosen, table="cases", format="csv")
    assert name in text and "No failure" not in text

    row, *_ = (
        row
        for row in table_view(study, selection=chosen, table="cases")["rows"]
        if row["healthy"]
    )
    case = case_screen_view(study, ref=row["case_ref"], load=lambda _: at_work)
    assert (case["label"], case["healthy"]) == (name, True)

    (facts,) = (row.question_facts["plan"] for row in study.rows)
    healthy = next(one for one in facts["readings"] if one["basis"] == "healthy")
    assert healthy["state_name"] == name


def _under_work(**network):
    """Two links of 40, of which work takes ``other`` away. Every question asks about it."""
    document = _two_ducts((97, ()), (3, ("used",)))
    link = {"ends": ["A", "B"], "capacity": 40, **network}
    document["network"]["links"] = {"ab": {**link, "via": "used"}, "other": link}
    document["units"]["time"] = "s"
    for node in document["network"]["nodes"].values():
        node.update(detection_time=0, fib_update_time=0)
    document["domains"]["net"].update(drain={"hard": "exclude"}, spf_delay=0)
    document["failures"]["cut"] = {"physical": "used"}
    document["maintenance"] = {
        "swap": {"select": {"links": "other"}, "duration": 9, "phases": [DRAINED]}
    }
    alone = {"type": "placement", "demands": "d", "max_loss": 0}
    flow = {"type": "max_flow", "source": "A", "destination": "B"}
    questions = {**document["questions"], "alone": alone, "flow": flow}
    for question in questions.values():
        question["maintenance"] = {"swap": {"any": 1}}
    return {**document, "questions": questions}


def test_a_diff_names_the_loss_of_a_network_under_planned_work(tmp_path):
    for name, capacity in (("a", 40), ("b", 30)):
        (tmp_path / name).mkdir()
        _record(tmp_path / name, "row", _under_work(capacity=capacity))
    report = diff(tmp_path / "a", tmp_path / "b")
    text = diff_text(report)
    assert "demand d loss during swap of other  20 Gb/s → 30 Gb/s (+10 Gb/s)" in text
    # The keys of the answer stay.
    answers = report["groups"][0]["pairs"][0]["answers"]
    (alone,) = [one for one in answers if one["question"] == "alone"]
    assert {"healthy.lost", "healthy.delivered"} <= alone["metrics"].keys()

    # Without the work the question is another one, and its loss has no such name.
    document = _under_work(capacity=30)
    for question in document["questions"].values():
        del question["maintenance"]
    document["demands"]["d"]["rate"] = 70
    (tmp_path / "c").mkdir()
    _record(tmp_path / "c", "row", document)
    text = diff_text(diff(tmp_path / "a", tmp_path / "c"))
    loss = "demand d loss without failures"
    assert f"{loss}  20 Gb/s → unavailable" in text
    assert f"{loss}  unavailable → 10 Gb/s" in text
    assert "loss during" not in text


@pytest.mark.parametrize("mixed", [True, False], ids=["mixed", "uniform"])
def test_a_label_of_several_variants_names_no_planned_work(tmp_path, capsys, mixed):
    """Work takes ``other`` from the first variant, and from the second if not mixed."""
    under = _under_work(capacity="$cap")
    asked = under.pop("questions")
    intact = {
        name: {key: value for key, value in one.items() if key != "maintenance"}
        for name, one in asked.items()
    }
    for name, questions in (("under", asked), ("intact", intact)):
        (tmp_path / f"{name}.yaml").write_text(json.dumps({"questions": questions}))
    if mixed:
        values = {"first": {"asked": "under.yaml"}, "second": {"asked": "intact.yaml"}}
        under |= {"recipe": [{"add": {"file": "$asked"}}]}
        settings = {"shared_through": "start", **REPORT}
    else:
        values = {"first": {"cap": 40}, "second": {"cap": 50}}
        under |= {"questions": asked}
        settings = REPORT
    document = {
        **under,
        "vars": {"cap": 40},
        "study": {
            "vars": {"design": values},
            "baseline": {"design": "first"},
            **settings,
        },
    }
    source = tmp_path / "study.yaml"
    # JSON is YAML without the anchors, which a model must not have.
    source.write_text(json.dumps(document))
    out = tmp_path / "out"
    main(["run", str(source), "--output-dir", str(out)])
    said = capsys.readouterr().out
    table = said[said.index("  median") :]
    delivered = 60 if mixed else 50
    rows = {
        line[: line.index("  ")].partition(" (")[0]: line.split()[-2:]
        for line in map(str.strip, table.splitlines())
        if "without failures" in line
    }
    assert rows["delivery without failures, Gb/s"] == ["40", str(delivered)]
    assert rows["offered without failures, Gb/s"] == ["60", "60"]
    assert rows["delivered without failures, Gb/s"] == ["40", str(delivered)]
    assert {
        "scale without failures",
        "CAPEX per Gb/s of delivery without failures",
        "W per Gb/s of delivery without failures",
    } <= rows.keys()
    assert "during swap" not in table
    # The added limit is about the network with nothing down, which nobody asked about.
    assert "healthy" not in table.replace("has no healthy case", "")

    (plan,), records = out.glob("*.plan.json"), sorted(out.glob("*.run.json"))
    digest = hashlib.sha256(plan.read_bytes()).hexdigest()
    names = ["compare", str(plan), *map(str, records), "--plan-sha256", digest]
    added = (tmp_path / "under.yaml", tmp_path / "intact.yaml") if mixed else ()
    inputs = [part for path in (source, *added) for part in ("--input", str(path))]
    main([*names, *inputs, "--json"])
    summary = json.loads(capsys.readouterr().out)["data"]["summary"]
    labels = {one["metric"]: one["label"] for one in summary["metrics"]}
    assert labels["delivered"] == "delivery without failures, Gb/s"
    assert labels["alpha_star"] == "scale without failures"
    price = "cost_power.cost_per_healthy_delivery"
    assert labels[price] == "CAPEX per Gb/s of delivery without failures"
    assert "healthy_state" not in summary

    runs = [read_run(path) for path in records]
    study = ScreenStudy.from_runs(runs, report=json.loads(plan.read_text())["report"])
    answer = variants_view(study, question="plan", failures="cuts")
    names = {one["metric"]: one["label"] for one in answer["metrics"]}
    assert names["delivered"] == "delivery without failures, Gb/s"
    # The tooltip of a variant is its own, so it names the work of this variant.
    during, amounts = "during swap of other: ", "60 Gb/s offered"
    assert [one["healthy_load"]["text"] for one in answer["variants"]] == [
        f"{during}{amounts}, 40 delivered",
        f"without failures: {amounts} and delivered"
        if mixed
        else f"{during}{amounts}, 50 delivered",
    ]


def test_facts_errors_and_runs_name_planned_work(tmp_path):
    record = _record(tmp_path, "row", _under_work())
    during = "during swap of other"
    flow = json.dumps(answer_text(record["flow"], {}))
    assert f'"Flow {during}"' in flow and "without failures" not in flow

    # The simulator takes no more than the 40 of the link that is left.
    document = _under_work()
    document["demands"]["d"]["rate"] = 30
    work = document["questions"]["alone"]["maintenance"]
    timed = {"type": "loss_over_time", "demands": "d", "horizon": 20}
    timed |= {"failures": "cut", "maintenance": work}
    record = _record(tmp_path, "timed", {**document, "questions": {"timed": timed}})
    runs = time_run_view(record, question="timed")["runs"]
    assert [run.get("name") for run in runs if run["control"]] == [
        "During swap of other"
    ]
    assert not any("name" in run for run in runs if not run["control"])

    dark = _record(tmp_path, "dark", _under_work(capacity=0))
    reason = measure(dark, report=REPORT)["bac"]["reason"]
    assert reason == f"Network {during} delivers no traffic"


def test_the_list_and_the_map_of_a_case_show_the_planned_work(at_work):
    explorer = RunExplorer(at_work)
    (listed,) = (
        one for one in explorer.failures()["lists"] if one["question"] == "plan"
    )
    assert listed["healthy"]["standing"] == "during swap of other"
    assert listed["healthy"]["held"] == "works"
    down = explorer.failure_moment("plan", case=0, at="before")["down"]
    wires = [name for name, *_ in down["wires"]]
    drained = [name for name, *_ in down.get("drained", {}).get("wires", [])]
    assert wires + drained == ["other"]
    failed = explorer.failure("plan", case=1)
    assert failed["reference"]["kind"] == "works"


def _replay(directory, **state):
    """A placement of 10 over B, on tables that were recorded in this state."""
    document = yaml.safe_load(DIAMOND.read_text())
    # Three circuits of 11 leave enough on bd when two of them are cut.
    duct = {"ends": ["X", "Y"]}
    document["physical"] = {"X": {}, "Y": {}, "path-a": duct, "path-b": dict(duct)}
    document["network"]["nodes"].update(B={"location": "X"}, D={"location": "Y"})
    document["network"]["links"]["bd"].update(
        capacity=33, via={"path-a": 2, "path-b": 1}
    )
    document["questions"] = {
        "plan": {
            "type": "placement",
            "demands": "d",
            "forwarding": {"table": "snap"},
        }
    }
    table = _snap(nm.build_model(document))
    if state:
        table["results"]["snap"]["case"] = state
    directory.mkdir(exist_ok=True)
    return _record(directory, "row", document, results=(table,))


@pytest.fixture(scope="module")
def replayed(tmp_path_factory):
    return _replay(tmp_path_factory.mktemp("replayed"), down=["bd"])


def test_a_replay_of_a_network_with_failures_is_not_healthy(replayed):
    (case,) = replayed["plan"].cases
    assert case.cause_weights == (((), 1),)
    assert (case.causes, case.down["links"]) == ((), ({"link": "bd"},))
    report = {"metrics": ["delivered"], "placement": "plan"}
    value = measure(replayed, report=report)["delivered"]
    assert value["status"] == "not established"
    (question,) = summary_view(replayed)["questions"]
    (view,) = question["studies"]
    assert view["healthy"] is None
    # The tables send all 10 over the link that is down.
    assert view["worst"]["lost"]["exact"] == "10/1"
    assert question["text"] == ["worst 0 (lost 100%), case 0"]
    study = ScreenStudy.from_runs([replayed])
    (row,) = table_view(study, selection={"question": "plan"})["rows"]
    assert not row["healthy"]
    screen = case_screen_view(study, ref=row["case_ref"], load=lambda _: replayed)
    assert not screen["healthy"]
    assert [item["label"] for item in screen["cases"]["rows"]] == ["Case 0"]
    assert screen["statement"]["cause_text"] == "Cause not recorded"
    assert not case.causes_known


def test_replay_loss_is_measured_but_its_split_is_inapplicable(replayed):
    study = ScreenStudy.from_runs([replayed])
    (row,) = table_view(study, selection={"question": "plan"})["rows"]
    screen = case_screen_view(study, ref=row["case_ref"], load=lambda _: replayed)
    (loss,) = screen["losses"]["rows"]
    for entry in (screen["statement"], loss):
        assert entry["lost"]["exact"] == "10/1"
        for key in ("lost_path", "lost_capacity"):
            assert entry[key]["status"] == "inapplicable"
    assert row["lost"]["exact"] == "10/1"
    assert row["path"]["status"] == "inapplicable"


_NO_LOADS = "Link loads are not available for a given forwarding table."
_NO_LOADS_REASON = {
    "reason": "given-forwarding-table",
    "state": "Not applicable",
    "message": _NO_LOADS,
}


def test_replay_names_the_given_table_in_case(replayed):
    study = ScreenStudy.from_runs([replayed])
    (row,) = table_view(study, selection={"question": "plan"})["rows"]
    screen = case_screen_view(study, ref=row["case_ref"], load=lambda _: replayed)
    assert screen["loads"] == {
        "source": "unavailable",
        **_NO_LOADS_REASON,
    }


def test_a_replay_says_that_its_loads_cannot_be_computed_before_it_is_asked(replayed):
    explorer = RunExplorer(replayed)
    (case,) = replayed["plan"].cases
    with pytest.raises(ValueError, match=_NO_LOADS):
        replayed.loads_of(case)
    for loads in (False, True):
        view = explorer.failure_moment("plan", case=0, at="after", loads=loads)
        assert (view["loads"], view["can_compute_loads"]) == (None, False)
        assert view["no_loads_reason"] == _NO_LOADS_REASON


@pytest.mark.parametrize("group_by", [[], ["kind"]])
def test_replay_retains_the_rate_unit_of_no_path(replayed, group_by):
    study = ScreenStudy.from_runs([replayed])
    selection = {"question": "plan"}
    page = table_view(study, selection=selection, group_by=group_by)
    column = next(item for item in page["columns"] if item["key"] == "path")
    assert column["unit"] == "Gb/s"
    header, row = csv.reader(
        StringIO(
            table_view(study, selection=selection, group_by=group_by, format="csv")
        )
    )
    assert row[header.index("path (Gb/s)")] == ""


def test_the_screens_keep_the_merged_case_healthy(merged):
    study = ScreenStudy.from_runs([merged])
    selection = {"question": "plan", "study": "cuts", "state": []}
    rows = table_view(study, selection=selection)["rows"]
    assert {row["case_ref"]["case_index"]: row["healthy"] for row in rows} == {
        0: True,
        1: False,
    }
    chosen = next(row["case_ref"] for row in rows if row["healthy"])
    screen = case_screen_view(study, ref=chosen, load=lambda _: merged)
    assert screen["healthy"]


@pytest.mark.parametrize("drain", ["hard", "soft"])
def test_a_replay_of_a_drained_network_is_not_healthy(tmp_path, drain):
    # No plan is named, so only the drains of the study tell the state.
    run = _replay(tmp_path, drain={drain: ["bd"]})
    (case,) = run["plan"].cases
    assert (case.state, case.down["links"]) == ((), ())
    assert case.drained[drain]["links"] == ({"link": "bd"},)
    report = {"metrics": ["delivered"], "placement": "plan"}
    assert measure(run, report=report)["delivered"]["status"] == "not established"
    assert summary_view(run)["questions"][0]["studies"][0]["healthy"] is None
    study = ScreenStudy.from_runs([run])
    (row,) = table_view(study, selection={"question": "plan"})["rows"]
    assert not row["healthy"]
    assert not case_screen_view(study, ref=row["case_ref"], load=lambda _: run)[
        "healthy"
    ]
    assert case_lines(run["plan"], 0)[-1] == f"  link bd {drain} drain"


def test_an_unhealthy_replay_names_what_is_down(tmp_path, replayed):
    assert case_lines(replayed["plan"], 0)[-1] == "  link bd down"
    study = ScreenStudy.from_runs([replayed])
    (row,) = table_view(study, selection={"question": "plan"})["rows"]
    assert row["kind"] == "Cause not recorded"
    # The tables avoid cd, so its cut loses nothing. That of bd loses all 10.
    _replay(tmp_path / "a", down=["cd"])
    _replay(tmp_path / "b", down=["bd"])
    report = diff(tmp_path / "a", tmp_path / "b")
    (answer,) = report["groups"][0]["pairs"][0]["answers"]
    assert not [name for name in answer["metrics"] if name.startswith("healthy.")]
    assert answer["metrics"]["worst.lost"]["after"]["exact"] == "10/1"
    text = diff_text(report)
    assert "demand d loss" in text
    assert "healthy" not in text


@pytest.mark.parametrize(
    ("state", "lines"),
    [
        (
            {"down": ["B"]},
            ["node B down", "link ab down", "link bd down"],
        ),
        ({"drain": {"hard": ["B"]}}, ["node B hard drain"]),
        ({"drain": {"soft": ["bd"]}}, ["link bd soft drain"]),
        (
            {"circuits": [{"link": "bd", "carriers": {"path-a": 2}}]},
            ["link bd 2 circuits down on path-a"],
        ),
    ],
)
def test_inspect_names_every_element_out_of_service(tmp_path, capsys, state, lines):
    run = _replay(tmp_path, **state)
    record = str(tmp_path / "row.run.json")
    main(["inspect", record, "--question", "plan", "--case", "0"])
    shown = capsys.readouterr().out.splitlines()
    assert shown[-len(lines) :] == [f"  {line}" for line in lines]
    assert case_lines(run["plan"], 0)[-len(lines) :] == shown[-len(lines) :]


def test_every_table_says_that_the_cause_of_a_replay_is_not_recorded(replayed):
    study = ScreenStudy.from_runs([replayed])
    for table in ("cases", "demands"):
        view = table_view(
            study,
            selection={"question": "plan"},
            table=table,
            load=lambda _: replayed,
        )
        assert {row["kind"] for row in view["rows"]} == {"Cause not recorded"}


def test_a_label_of_a_healthy_replay_finds_its_row(tmp_path):
    run = _replay(tmp_path)
    study = ScreenStudy.from_runs([run])
    selection = {"question": "plan"}
    for table in ("cases", "demands"):
        for label, kinds, found in (
            ("No failure", [], ["No failure"]),
            ("Cause not recorded", None, []),
        ):
            for key, value in (("kind", label), ("failure_kinds", kinds)):
                view = table_view(
                    study,
                    selection=selection,
                    table=table,
                    filters=[{"key": key, "op": "eq", "value": value}],
                    load=lambda _: run,
                )
                kept = [row["kind"] for row in view["rows"]]
                assert kept == found, (table, key, value)


def test_a_failure_during_a_run_is_not_a_healthy_run(tmp_path):
    # The wire fails at 1 and at 3, and is repaired at 2.
    document = yaml.safe_load(DIAMOND.with_name("timed_outage.yaml").read_text())
    clock = {"mean": 1, "distribution": "constant"}
    document["network"]["links"]["wire"].update(
        time_to_failure=clock, time_to_repair=clock
    )
    timed = document["questions"]["timed"]
    del document["questions"]["static"], timed["outages"]
    timed.update(random_failures={"links": "wire"}, iterations=1, seed=3)
    run = _record(tmp_path, "row", document)
    drawn = run["timed"].time_studies[0].runs[-1]
    assert (drawn.causes, drawn.lost.amount > 0) == ((), True)
    study = ScreenStudy.from_runs([run])
    (row,) = table_view(study, selection={"question": "timed"}, table="runs")["rows"]
    assert (row["healthy"], row["kind"]) == (False, "random_failures")
    case = case_screen_view(study, ref=row["case_ref"], load=lambda _: run)
    assert not case["healthy"]
    shown = {item["label"]: item["healthy"] for item in case["cases"]["rows"]}
    assert shown == {"No failure": True, "Run 1": False}


# Release 41 goes to both routers at once and breaks R1. The campaign closes after 3
# unhealthy seconds, and each router then goes down for 3 s to return to 40.
RELEASE = """
units: {time: s, rate: Gb/s, resolution: 1}
network:
  nodes:
    A: {detection_time: 0, fib_update_time: 0}
    B: {detection_time: 0, fib_update_time: 0}
    R1: {detection_time: 0, fib_update_time: 0, attrs: {version: 40}}
    R2: {detection_time: 0, fib_update_time: 0, attrs: {version: 40}}
  links:
    a1: {ends: [A, R1], capacity: 10}
    b1: {ends: [R1, B], capacity: 10}
    a2: {ends: [A, R2], capacity: 10}
    b2: {ends: [R2, B], capacity: 10}
domains:
  net:
    nodes: '**'
    spf_delay: 0
    drain: {hard: exclude}
    forwarding: {routing: shortest_paths, admission: none}
health:
  watch: {nodes: [R1, R2], require: {min_up: 100%}, counts: [failures]}
maintenance:
  install: {duration: 4, phases: [], max_parallel: 2}
  undo: {duration: 3, phases: [{effect: down}], max_parallel: 2}
campaigns:
  release:
    select: {nodes: [R1, R2]}
    set: {attrs.version: 41}
    start: 0
    via: [install]
    stages: [{first: 100%, order: [name]}]
    healthy: [watch]
    rollback: {after: 3, via: [undo]}
failures:
  defect: {nodes: R1, match: {attrs.version: 41}}
demands:
  d: {source: A, destination: B, rate: 8}
questions:
  timed:
    type: loss_over_time
    demands: d
    horizon: 16
    campaigns: [release]
    outages: [{failures: defect, while: matches}]
"""


def test_faults_of_one_instant_each_have_their_own_effect(tmp_path):
    document = yaml.safe_load(RELEASE)
    of = {"match": {"attrs.version": 41}}
    faults = [{"nodes": "R1", **of, "effect": "drop"}, {"nodes": "R2", **of}]
    document["failures"]["defect"] = {"modes": [{"weight": 1, "failures": faults}]}
    run = _record(tmp_path, "row", document)
    (timed,) = run["timed"].time_studies[0].runs
    found = [(x["element"]["node"], x["effect"]) for x in time_causes(timed._row)]
    assert found == [("R1", "drop"), ("R2", "down")]
    assert time_run_lines(run["timed"], 0, 0)[-2:] == [
        "  node R1 drop",
        "  node R2 down",
    ]


# Version 41 is installed at 4. Version 40 is there from the start.
@pytest.mark.parametrize("version", [41, 40])
@pytest.mark.parametrize("effect", [None, "drop"])
def test_a_fault_of_a_version_is_named_by_its_failure_set(tmp_path, version, effect):
    document = yaml.safe_load(RELEASE)
    document["failures"]["defect"] = {
        "nodes": "R1",
        "match": {"attrs.version": version},
    }
    if effect is None:
        effect = "down"
    else:
        document["failures"]["defect"]["effect"] = effect
    run = _record(tmp_path, "row", document)
    study = ScreenStudy.from_runs([run])
    (row,) = table_view(study, selection={"question": "timed"}, table="runs")["rows"]
    assert (row["healthy"], row["kind"]) == (False, "defect")
    case = case_screen_view(study, ref=row["case_ref"], load=lambda _: run)
    assert not case["healthy"]
    (timed,) = run["timed"].time_studies[0].runs
    (cause,) = time_causes(timed._row)
    assert cause == {
        "kind": "value",
        "failure": "defect",
        "effect": effect,
        "element": {"node": "R1"},
    }
    assert time_run_lines(run["timed"], 0, 0)[-1] == f"  node R1 {effect}"


# Each draw of an uncertain demand is a case of its own, and case 0 holds the mean.
SCALE = {"mean": 1, "distribution": "lognormal", "sigma": 0.5}
DRAWS = 20


def _drawn(directory, *modes, **links):
    document = _with_link(_two_ducts(*modes), **links)
    document["rules"] = [{"demands": "d", "set": {"scale": SCALE}}]
    document["questions"]["plan"].update(iterations=DRAWS, seed=3)
    if not modes:
        del document["failures"], document["questions"]["plan"]["failures"]
    del document["questions"]["most"]
    directory.mkdir()
    return _record(directory, "row", document)


def test_a_draw_without_a_failure_is_no_unknown_cause(tmp_path):
    run = _drawn(tmp_path / "a", (2, ()), (1, ("used",)), (2, ("empty",)))
    reference, *draws = run["plan"].cases
    assert (reference.weight, len(draws)) == (0, DRAWS)
    causes = {
        case.index: {cause["element"]["physical"] for cause in case.causes}
        for case in draws
    }
    assert {frozenset(names) for names in causes.values()} == {
        frozenset(),
        frozenset({"used"}),
        frozenset({"empty"}),
    }
    study = ScreenStudy.from_runs([run])
    for table in ("cases", "demands"):
        view = table_view(
            study, selection={"question": "plan"}, table=table, load=lambda _: run
        )
        kinds = {
            row["case_ref"]["case_index"]: row["kind"].partition("/")[0]
            for row in view["rows"]
        }
        assert {index: kinds[index] for index in causes} == {
            index: "cuts" if names else "No failure" for index, names in causes.items()
        }


def test_a_draw_keeps_a_cut_that_only_one_design_feels(tmp_path):
    # The added link crosses the empty duct. A cut of it is still the same draw.
    modes = (2, ()), (1, ("used",)), (2, ("empty",))
    other = {"ends": ["A", "B"], "via": "empty", "capacity": 100}
    before = _drawn(tmp_path / "a", *modes)
    after = _drawn(tmp_path / "b", *modes, cd=other)
    delivered = [
        [sum(rate.amount for rate in case.delivered.values()) for case in cases]
        for cases in (before["plan"].cases, after["plan"].cases)
    ]
    (group,) = diff(tmp_path / "a", tmp_path / "b")["groups"]
    (answer,) = group["pairs"][0]["answers"]
    assert len(answer["cases"]) == DRAWS
    for case in answer["cases"]:
        old, new = (amounts[case["draw"]] for amounts in delivered)
        assert case["causes"] == case["after_causes"]
        change = case["metrics"]["delivered"]
        assert (change["reason"], change["delta"]["exact"]) == (
            None,
            f"{(new - old).numerator}/{(new - old).denominator}",
        )


def test_diff_calls_the_loss_of_the_draws_of_a_healthy_network_a_mean(tmp_path):
    # Nothing fails, and at the mean demand of 60 neither network loses any traffic.
    losses = {}
    for name, capacity in (("a", 100), ("b", 80)):
        link = {"ends": ["A", "B"], "via": "used", "capacity": capacity}
        run = _drawn(tmp_path / name, ab=link)
        reference, *draws = run["plan"].cases
        assert reference.delivered == reference.offered
        offers = [case.offered["d"].amount for case in draws]
        losses[name] = sum(max(offer - capacity, 0) for offer in offers) / DRAWS
    assert 0 < losses["a"] < losses["b"]
    report = diff(tmp_path / "a", tmp_path / "b")
    (answer,) = report["groups"][0]["pairs"][0]["answers"]
    change = answer["lost_by_demand"]["d"]
    assert {
        name: Fraction(change[side]["exact"])
        for name, side in (("a", "before"), ("b", "after"))
    } == losses
    text = diff_text(report)
    assert "demand d mean loss" in text
    assert "demand d healthy loss" not in text


def test_the_order_of_the_fields_of_a_link_does_not_change_its_name():
    link = {"link": "up", "ends": ["A", "B"]}
    turned = {"ends": ["A", "B"], "link": "up"}
    assert _element_text(link) == _element_text(turned) == "link up between A and B"
    failure = {
        "element": turned,
        "cause": {"kind": "process"},
        "instant": "0",
        "position": 0,
        "change": {},
    }
    assert _failure(failure, {})["failure"] == "random_failures"
