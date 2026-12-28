"""The list of failures, one failure over time and the network at one moment."""

import json
from fractions import Fraction
from pathlib import Path

import pytest
import yaml
from netlab_model import Refused, TimeCaseResolver, ask, build_model

import netlab
from netlab import (
    ModelJob,
    StaticSelection,
    TimeSelection,
    failure_over_time,
    read_run,
    run_jobs,
)
from netlab._place_names import demand_labels
from netlab._question_traffic import traffic_of
from netlab._screen_data import pack_summary, summarize, unpack_summary
from netlab._screen_groups import FailureGroups
from netlab._view_moment import steps
from netlab.artifacts import fingerprint
from netlab.run_record import RecordError, _content_digest
from netlab.views import RunExplorer

pytest.importorskip("netlab_sim")
_MODELS = Path(__file__).parent / "data/models"

# A demand of 8 from A to D takes the short way over B. When that fails, A sends it
# over C after 3 s: detection, SPF and the FIB take 1 s each. C has room for 6.
_MODEL = """
units: {rate: Gb/s, time: s, resolution: 0.0009765625}
network:
  nodes: {A: {}, B: {}, C: {}, D: {}}
  links:
    ab: {ends: [A, B], capacity: 10, metric: 1, delay: 0}
    bd: {ends: [B, D], capacity: 10, metric: 1, delay: 0}
    ac: {ends: [A, C], capacity: 6, metric: 5, delay: 0}
    cd: {ends: [C, D], capacity: 6, metric: 5, delay: 0}
rules:
  - {nodes: "**", set: {detection_time: 1, fib_update_time: 1, local_repair: false}}
domains:
  all: {nodes: "**", spf_delay: 1, forwarding: {routing: shortest_paths, admission: none}}
demands:
  big: {source: A, destination: D, rate: 8}
failures:
  one-link: {links: "**", any: 1}
questions:
  static: {type: placement, demands: big, failures: one-link}
  timed: {type: loss_over_time, demands: big, failures: one-link, horizon: 20}
  growth: {type: max_scale, demands: big, resolution: 0.25}
"""
_ALL = {
    "outputs": StaticSelection(loads=True),
    "time_outputs": TimeSelection(
        delivery=True, loads=True, recovery=True, fullest=True
    ),
}


# Without the fullest link of each moment, as in the records of an earlier version.
_LOADS = {"time_outputs": TimeSelection(delivery=True, loads=True)}


def _publish(folder, model, **selection):
    path = folder / "failures.run.json"
    job = ModelJob("failures", model, path, workers=1, **selection)
    (one,) = run_jobs((job,)).values()
    assert one.status == "completed", one.issues
    return RunExplorer(read_run(path))


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    folder = tmp_path_factory.mktemp("small")
    return _publish(folder, yaml.safe_load(_MODEL), **_ALL)


def _named(view):
    return [
        ["-".join(cause["ends"]) for cause in row["causes"]]
        for row in view["list"]["rows"]
    ]


def test_the_list_of_questions_names_the_largest_scales_that_can_be_opened(small):
    scales = {one["name"]: one["scales"] for one in small.failures()["questions"]}
    assert (scales["static"], scales["timed"]) == ([], [])
    (one,) = scales["growth"]
    shown = small.failure("growth", one["study"])
    assert shown["is_healthy"]
    assert (one["factor"], one["fit"]) == (
        shown["scale"]["factor"],
        shown["scale"]["fit"],
    )


def test_a_run_over_time_joins_the_case_with_the_same_elements_down(small):
    view = small.failures()
    (listed,) = view["lists"]
    assert (listed["question"], listed["time_questions"]) == ("static", ["timed"])
    assert not listed["several_events"]
    assert (listed["kind"], listed["failures"]) == ("link", 4)
    assert _named(view) == [["A-B"], ["B-D"], ["A-C"], ["C-D"]]
    first, last = view["list"]["rows"][0], view["list"]["rows"][-1]
    assert (first["after"]["share"], first["during"]["share"]) == (0.25, 1)
    assert first["readings"]["peak"] == {
        "value": {"exact": "1/1", "approx": 1, "unit": None},
        "bound": "exact",
        "gap": None,
    }
    assert (last["after"]["share"], last["during"]["share"]) == (0, 0)
    summary = listed["summary"]
    after = summary["after"]
    assert (after["value"]["approx"], after["bound"]) == (0.25, "exact")
    assert [
        after[name] for name in ("known", "total", "losing", "higher", "lower")
    ] == [
        4,
        4,
        2,
        2,
        0,
    ]
    assert summary["simulated"]["differs"] == 0
    assert summary["convergence"]["value"]["approx"] == 3
    for phase in ("after", "during", "simulated", "convergence", "peak"):
        assert summary[phase]["at_case"]["case"] == first["case"]
        assert summary[phase]["at_case"]["causes"] == first["causes"]
    assert summary["after"]["at_case"]["tied"] == 1
    assert summary["during"]["at_case"]["tied"] == 1
    shortened = small.failures(limit=1)
    assert shortened["list"]["rest"]["at_case"]["case"] != first["case"]
    assert shortened["list"]["rest"]["at_case"]["causes"][0]["ends"] == ["B", "D"]
    assert [one["name"] for one in view["questions"]] == ["static", "timed", "growth"]
    assert "1.25" in " ".join(line["text"] for line in view["questions"][2]["text"])


def test_a_measured_run_does_not_replace_a_failed_placement(tmp_path):
    solved = _publish(tmp_path, yaml.safe_load(_MODEL), **_ALL)
    result = solved.failures(question="static")
    case = result["list"]["rows"][0]["case"]
    path = tmp_path / "failures.run.json"
    record = json.loads(path.read_text())
    question = next(one for one in record["questions"] if one["name"] == "static")
    document = question["observation"]["document"]
    cases = document["answers"][0]["result"]["studies"][0]["cases"]
    keep = ("index", "down", "drop", "circuits", "causes", "cause_weights", "chance")
    reason = "No stable forwarding"
    cases[case] = {field: cases[case][field] for field in keep}
    cases[case]["failed"] = {"kind": "reaction", "message": reason, "in_source": True}
    question["expected"]["answer_sha256"] = fingerprint(document)
    record["content_sha256"] = _content_digest(record)
    path.write_text(json.dumps(record))
    run = read_run(path)
    explorer = RunExplorer(run)
    static = explorer.failures(question="static")
    assert static["lists"][0]["time_questions"] == ["timed"]
    after = static["lists"][0]["summary"]["after"]
    assert after["known"] == 3
    assert [(gap["kind"], gap["count"]) for gap in after["gaps"]] == [
        ("calculation_failed", 1)
    ]
    item = next(row for row in static["list"]["rows"] if row["case"] == case)
    gap = item["readings"]["after"]["gap"]
    assert item["after"] is None and (gap["kind"], gap["reason"]) == (
        "calculation_failed",
        reason,
    )
    assert item["simulated"]["share"] == 0.25
    shown = explorer.failure("static", case=case, at="2")
    assert shown["row"]["after"] is None
    assert shown["row"]["readings"]["after"]["gap"] == gap
    assert shown["row"]["readings"]["during"]["value"]["approx"] == 1
    assert shown["row"]["readings"]["convergence"]["value"]["approx"] == 3
    assert shown["time"]["course"][0]["share"] == 1
    moment = explorer.failure_moment("static", case=case, at="2")
    assert (moment["at"], moment["phase"], moment["demands"]["rows"][0]["lost"]) == (
        "2",
        "during",
        8,
    )

    (timed,) = (
        index
        for index, followed in enumerate(run["timed"].time_studies[0].runs)
        if followed._row["case"]["causes"] == cases[case]["causes"]
    )
    page = explorer.failure("timed", run=timed)
    assert page["time"] is not None
    assert (shown["time"]["question"], shown["time"]["run"]) == ("timed", timed)
    assert page["row"]["failure"] is None and page["row"]["after"]["share"] == 0.25

    compared = netlab.diff(path, path)
    ((pair,),) = (group["pairs"] for group in compared["groups"])
    placement = next(
        answer for answer in pair["answers"] if answer["question"] == "static"
    )
    assert placement["metrics"]["largest.lost_share"]["incomplete"] == dict.fromkeys(
        ("before", "after"), f"1 calculation gave no result ({reason})"
    )


def test_a_list_can_be_searched_and_cut(small):
    found = small.failures(query="d b")["list"]
    assert (found["found"], len(found["rows"])) == (1, 1)
    cut = small.failures(limit=1)["list"]
    assert (cut["found"], len(cut["rows"])) == (4, 1)
    assert (cut["rest"]["value"]["approx"], cut["rest"]["total"]) == (1, 3)
    with pytest.raises(ValueError, match="growth has no failures"):
        small.failures(question="growth")


def test_a_failure_has_its_neighbors_course_and_last_update(small):
    rows = small.failures()["list"]["rows"]
    view = small.failure("static", case=rows[1]["case"])
    assert (view["rank"], view["failures"]) == (1, 4)
    assert [view[one]["case"] for one in ("previous", "next")] == [
        rows[0]["case"],
        rows[2]["case"],
    ]
    time = view["time"]
    assert [(one["start"], one["end"], one["loss"]) for one in time["course"]] == [
        (0, 3, {"down": 8}),
        (3, 20, {"capacity": 2}),
    ]
    assert time["volume"]["value"]["exact"] == "58/1"
    assert (time["volume"]["bound"], time["volume"]["gap"]) == ("exact", None)
    assert time["whole_run"] is None
    assert time["duration"] == 20 and time["has_convergence"]
    assert time["worst_at"] == "0"
    assert (time["after_at"], time["after"]) == ("3", 3)
    assert [(part["share"], part["loss_shares"]) for part in time["course"]] == [
        (1, {"down": 1}),
        (0.25, {"capacity": 0.25}),
    ]
    (flow,) = time["flows"]["rows"]
    # What a full link drops does not count: the demand has its route again.
    assert (flow["recovered"], flow["recovery_time"], flow["lasting"]) == (
        "3",
        3,
        False,
    )
    (update,) = time["last_updates"]
    assert (update["node"], update["at"]) == ("A", "3")
    # B, which now reaches D over A, writes its FIB at the same time.
    assert time["last_change"] == {"at": "3", "node": "A", "to": "D", "others": 1}
    assert [step["kind"] for step in update["steps"]][-1] == "fib_update"
    assert update["steps"][-1]["duration"] == 1
    run = small.failure("timed", run=time["run"])
    assert run["row"] == view["row"]
    with pytest.raises(ValueError, match="either a case or a run"):
        small.failure("static", case=1, run=1)


@pytest.mark.parametrize(
    ("phase", "delay", "fib", "recovery", "steps"),
    [
        (
            5,
            0.5,
            1,
            6.5,
            [
                ("controller_read", 0, 5),
                ("controller", 5, 5.5),
                ("tunnel_installation", 5.5, 6.5),
            ],
        ),
        (
            0.5,
            0.5,
            1,
            7,
            [
                # The preceding read did not see this failure yet.
                ("controller_read", 0, 5.5),
                ("controller", 5.5, 6),
                ("tunnel_installation", 6, 7),
            ],
        ),
        (
            5,
            0.5,
            10,
            12,
            [
                ("controller_read", 0, 5),
                ("controller", 5, 5.5),
                ("tunnel_installation", 5.5, 12),
            ],
        ),
        (
            5,
            6,
            1,
            12,
            [
                ("controller_read", 0, 5),
                ("controller", 5, 11),
                ("tunnel_installation", 11, 12),
            ],
        ),
    ],
)
def test_tunnel_steps_follow_the_installed_cycle(
    tmp_path, phase, delay, fib, recovery, steps
):
    model = _tunnel_model(phase, delay, fib)
    view = _publish(tmp_path, model, **_ALL).failure("timed", run=1)["time"]
    (flow,) = view["flows"]["rows"]
    assert flow["recovery_time"] == recovery
    (update,) = view["last_updates"]
    assert (update["node"], update["leaf"]) == ("A", ["big", 0])
    assert [
        (step["kind"], step["start"], step["end"]) for step in update["steps"]
    ] == steps


def _tunnel_model(phase, delay, fib):
    model = yaml.safe_load(_MODEL)
    model["domains"]["all"].update(
        controller_period=5,
        controller_delay=delay,
        decision_delay=0,
        meshes={
            "gold": {
                "demands": "big",
                "count": 1,
                "routing": "centralized_te",
                "admission": "none",
            }
        },
    )
    model["rules"][0]["set"]["fib_update_time"] = fib
    model["network"]["links"]["ac"]["capacity"] = model["network"]["links"]["cd"][
        "capacity"
    ] = 10
    model["failures"]["one-link"] = {"links": "ab"}
    model["questions"]["timed"].update(controller_phase=phase, horizon=40)
    return model


def test_a_node_has_no_tunnel_to_itself_in_its_fib(tmp_path):
    explorer = _publish(tmp_path, _tunnel_model(5, 6, 1), **_ALL)
    (row,) = explorer.failures()["list"]["rows"]
    # The tunnel goes from A to D, and the record has the mesh of both for themselves.
    for node, meshes in (("A", ["all/gold"]), ("D", [])):
        fib = explorer.failure_moment("static", case=row["case"], at="after", node=node)
        rows = fib["fib"]["rows"]
        assert [one["mesh"] for one in rows if one["mesh"]] == meshes
        (own,) = [one for one in rows if one["to"] == node]
        assert (own["mesh"], own["local"]) == (None, True)
        assert fib["fib"]["total"] == len(rows)


@pytest.mark.parametrize(
    ("at", "start", "end"), [(0, 0, 40), (3, 3, 40), (8, 0, 40), (12, 0, 12)]
)
def test_controller_convergence_follows_the_last_event_before_read(
    tmp_path, at, start, end
):
    model = _tunnel_model(5, 6, 1)
    model["network"]["nodes"].update(U={}, V={})
    model["network"]["links"]["uv"] = {"ends": ["U", "V"], "capacity": 10, "delay": 0}
    model["failures"]["other"] = {"links": "uv"}
    timed = model["questions"]["timed"]
    del timed["failures"]
    timed["outages"] = [
        {"failures": "one-link", "start": 0},
        {"failures": "other", "start": at},
    ]

    explorer = _publish(tmp_path, model, **_ALL)
    run = read_run(tmp_path / "failures.run.json")["timed"].time_studies[0].runs[0]
    periods = run.convergence_periods
    assert periods is not None
    if start:
        interrupted = periods[0]
        assert (interrupted.start.amount, interrupted.end.amount) == (0, start)
        assert interrupted.settled is None and interrupted.lost_after is None
        assert interrupted.lost_before.amount == 24
        case = explorer.failure("timed", run=0, at="0")
        screen = explorer.time_screen(question="timed", run=0)
        row = screen["events"]["rows"][0]
        assert case["time"]["settled"] is None
        for metric, run_metric in (
            ("convergence", "duration"),
            ("after", "peak_after"),
        ):
            reading = case["row"]["readings"][metric]
            assert reading["value"] is reading["bound"] is None
            assert reading["gap"]["kind"] == "interrupted"
            assert row[f"{run_metric}_reading"]["gaps"][0]["kind"] == "interrupted"
        assert case["row"]["readings"]["during"]["bound"] == "exact"
        assert row["peak_during_reading"]["bound"] == "exact"
        summary = next(
            listed["summary"]
            for listed in explorer.failures(question="timed")["lists"]
            if listed["question"] == "timed"
        )
        for reading in (summary["convergence"], screen["convergence_reading"]):
            assert reading["bound"] == "exact"
            assert reading["value"]["approx"] == 12 - start
        with pytest.raises(ValueError, match="when the next event began"):
            explorer.failure_moment("timed", run=0, at="after", event="0")
    period = periods[bool(start)]
    assert (period.start.amount, period.settled.amount, period.end.amount) == (
        start,
        12,
        end,
    )
    assert (period.lost_before.amount, period.lost_after.amount) == (
        8 * (12 - start),
        0,
    )
    assert sum(period.lost_before.amount for period in periods) == run.lost.amount == 96
    case = explorer.failure("timed", run=0, at=str(start))
    view = case["time"]
    assert view["settled"] == 12
    if end == 12:
        assert view["after_at"] is None
        assert case["row"]["readings"]["convergence"]["value"]["approx"] == 12
        assert case["row"]["readings"]["after"]["gap"]["kind"] == "no_time"
    (update,) = view["last_updates"]
    assert [(step["kind"], step["start"], step["end"]) for step in update["steps"]] == [
        ("controller_read", start, 5),
        ("controller", 5, 11),
        ("tunnel_installation", 11, 12),
    ]


@pytest.mark.parametrize("per_router", [False, True])
def test_an_earlier_tunnel_recovery_record_requires_a_rerun(tmp_path, per_router):
    _publish(tmp_path, _tunnel_model(5, 0.5, 1), **_ALL)
    path = tmp_path / "failures.run.json"
    record = json.loads(path.read_text())
    question = next(row for row in record["questions"] if row["name"] == "timed")
    document = question["observation"]["document"]
    run = document["answers"][0]["result"]["studies"][0]["runs"][-1]
    (change,) = (row for row in run["recovery"]["changes"] if "controller" in row)
    if per_router:
        del change["controller"]["events"]
    else:
        event = next(
            i
            for i, row in enumerate(run["events"])
            if row["kind"] == "tunnels_installed"
        )
        del change["controller"]
        change["event"] = event
        assert change["instant"] == run["events"][event]["instant"]
    question["expected"]["answer_sha256"] = fingerprint(document)
    record["content_sha256"] = _content_digest(record)
    path.write_text(json.dumps(record))

    with pytest.raises(RecordError, match="earlier build.*Rerun the job") as error:
        read_run(path)
    assert error.value.issue["rule"] == "record-version"


@pytest.mark.parametrize(
    ("model_name", "second_fault", "installed", "periods"),
    [
        (
            "controller_late_detection",
            1500,
            [(2, 980, 1500), (2, 980, 1500)],
            [
                (0, 0, 980, 0, 0),
                (980, None, 1500, 5200, None),
                (1500, 2200, 6000, 14000, 0),
            ],
        ),
        (
            "controller_late_detection",
            2050,
            [(2, 980, 980), (3, 2050, 2050)],
            [(0, 0, 980, 0, 0), (980, 3200, 6000, 23210, 0)],
        ),
        (
            "controller_replaced_answer",
            None,
            [(2, 0, 21)],
            [(0, None, 21, 420, None), (21, 46, 200, 500, 0)],
        ),
        (
            "controller_long_path",
            None,
            [(2, 1, 1), (2, 1, 1), (2, 1, 1)],
            [(0, 0, 1, 0, 0), (1, 35, 120, 374, 935)],
        ),
    ],
    ids=["D1", "D2", "replaced", "long-8"],
)
def test_controller_periods_follow_the_seen_events(
    tmp_path, model_name, second_fault, installed, periods
):
    model = yaml.safe_load((_MODELS / f"{model_name}.yaml").read_text())
    if second_fault is not None:
        model["questions"]["timed"]["outages"][1]["start"] = second_fault
    _publish(tmp_path, model, **_ALL)
    run = read_run(tmp_path / "failures.run.json")["timed"].time_studies[0].runs[-1]
    answers = [
        change.controller for change in run.recovery.changes if change.controller
    ]
    assert [
        (answer.cycle, *(instant.amount for instant in answer.events))
        for answer in answers
    ] == installed
    assert [
        tuple(
            None if x is None else x.amount
            for x in (
                period.start,
                period.settled,
                period.end,
                period.lost_before,
                period.lost_after,
            )
        )
        for period in run.convergence_periods
    ] == periods


def test_a_drop_on_an_unused_link_does_not_move_the_start_of_the_wait(tmp_path):
    model = yaml.safe_load((_MODELS / "controller_late_detection.yaml").read_text())
    model["failures"]["unused"] = {"links": "A-An", "effect": "drop"}
    model["questions"]["timed"]["outages"].append(
        {"failures": "unused", "start": 1600, "end": 1650}
    )
    _publish(tmp_path, model, **_ALL)
    run = read_run(tmp_path / "failures.run.json")["timed"].time_studies[0].runs[-1]
    (answer,) = (
        change.controller
        for change in run.recovery.changes
        if change.controller and change.controller.cycle == 2
    )
    assert tuple(instant.amount for instant in answer.events) == (980, 980)


def test_a_failure_of_what_is_down_does_not_move_the_wait_for_the_controller(tmp_path):
    def periods(name, *outages):
        folder = tmp_path / name
        folder.mkdir()
        text = (_MODELS / "controller_late_detection.yaml").read_text()
        model = yaml.safe_load(text)
        model["questions"]["timed"]["outages"] = [
            {"failures": "f0", "start": 980},
            *outages,
        ]
        _publish(folder, model, **_ALL)
        run = read_run(folder / "failures.run.json")["timed"].time_studies[0].runs[-1]
        return [
            (one.start.amount, one.settled.amount, one.end.amount)
            for one in run.convergence_periods
        ]

    alone = periods("alone")
    assert [start for start, *_ in alone] == [0, 980]
    # The controller reads at 2000 ms, after the same link has failed again.
    again = {"failures": "f0", "start": 1500, "end": 1700}
    assert periods("again", again) == alone


def test_a_controller_read_without_a_route_change_does_not_extend_convergence(tmp_path):
    model = _tunnel_model(5, 6, 1)
    model["failures"] = {"one-link": {"links": "ac"}, "other": {"links": "cd"}}
    timed = model["questions"]["timed"]
    del timed["failures"]
    timed["outages"] = [
        {"failures": "one-link", "start": 0},
        {"failures": "other", "start": 4},
    ]
    _publish(tmp_path, model, **_ALL)
    run = read_run(tmp_path / "failures.run.json")["timed"].time_studies[0].runs[-1]
    assert run.recovery is not None
    assert all(change.controller is None for change in run.recovery.changes)
    assert all(event["kind"] != "tunnels_installed" for event in run.events)
    first, second = run.convergence_periods
    assert first.settled is not None and first.settled.amount < 4
    assert first.end.amount == second.start.amount == 4
    assert first.lost_after.amount == second.lost_after.amount == 0


def test_work_keeps_its_own_loss_when_it_starts_before_the_controller_reads(tmp_path):
    model = _tunnel_model(5, 6, 1)
    model["domains"]["all"]["forwarding"]["routing"] = "open_r"
    model["rules"][0]["set"]["switchover"] = False
    model["network"]["nodes"]["U"] = {}
    model["network"]["links"]["au"] = {"ends": ["A", "U"], "capacity": 10}
    for link in model["network"]["links"].values():
        link["delay"] = 1
    model["failures"]["one-link"] = {"links": "au"}
    model["maintenance"] = {
        "job": {
            "select": {"links": "ab"},
            "duration": 20,
            "phases": [{"effect": "down"}],
            "windows": [{"start": 3, "end": 30}],
        },
    }
    timed = model["questions"]["timed"]
    del timed["failures"]
    timed["outages"] = [{"failures": "one-link", "start": 0}]
    timed["maintenance"] = ["job"]

    _publish(tmp_path, model, **_ALL)
    run = read_run(tmp_path / "failures.run.json")["timed"].time_studies[0].runs[-1]
    outage, work, *_ = run.convergence_periods
    assert outage.end.amount == work.start.amount == 3
    assert outage.settled is None and outage.lost_before.amount == 0
    assert work.settled is not None and work.lost_after.amount == 0
    by_work = netlab.losses(run, by="operation")
    (row,) = by_work.rows
    assert row.lost.amount == row.alone.amount == work.lost_before.amount > 0
    assert by_work.operation.amount == by_work.lost.amount == run.lost.amount


def _load(view, wire):
    (found,) = [one for one in view["loads"] if one["wire"][0] == wire]
    return found["directions"]


def test_the_network_before_during_and_after(small):
    case = small.failures()["list"]["rows"][1]["case"]
    leaf = small.failure("static", case=case)["time"]["flows"]["rows"][0]["leaf"]

    def at(moment):
        return small.failure_moment("static", case=case, at=moment, leaf=leaf, node="A")

    before, during, after = at("before"), at("2"), at("after")
    assert before["down"] == {"nodes": [], "wires": [], "physical": [], "either": []}
    assert during["down"]["wires"] == after["down"]["wires"] == [["bd", "B", "D"]]
    assert _load(before, "ab") == [[8, 10], [0, 10]]
    assert _load(after, "ac") == [[6, 6], [0, 6]]
    ab = next(one for one in before["loads"] if one["wire"][0] == "ab")
    assert ab["utilization"][0]["share"] == 0.8
    (received,) = after["nodes"]
    assert received["loss_share"] == 0.25
    assert [before["phase"], during["phase"], after["phase"]] == [
        "before",
        "during",
        "after",
    ]
    ways = {
        name: {(one["wire"][0], one["kind"]) for one in view["path"]["steps"]}
        for name, view in (("before", before), ("during", during), ("after", after))
    }
    assert ways == {
        "before": {("ab", "now"), ("bd", "now")},
        "during": {("ab", "now"), ("bd", "blackhole")},
        "after": {("ac", "now"), ("cd", "now"), ("ab", "old"), ("bd", "old")},
    }
    (place,) = during["places"]
    assert (place["from"], place["to"], place["cause"], place["lost"]) == (
        "B",
        "D",
        "down",
        8,
    )
    (place,) = after["places"]
    assert (place["from"], place["to"], place["cause"], place["lost"]) == (
        "A",
        "C",
        "capacity",
        2,
    )
    (row,) = [one for one in during["fib"]["rows"] if one["to"] == "D"]
    assert (row["hops"], row["next"]) == ([{"to": "B", "link": "ab"}], "3")
    (row,) = [one for one in after["fib"]["rows"] if one["to"] == "D"]
    assert row["hops"] == [{"to": "C", "link": "ac"}]
    assert row["was"]["hops"] == [{"to": "B", "link": "ab"}]
    # A node has a route to itself, which counts as every row of the table does.
    (own,) = [one for one in after["fib"]["rows"] if one["to"] == "A"]
    assert (own["local"], own["hops"], row["local"]) == (True, [], False)
    assert after["fib"]["total"] == len(after["fib"]["rows"])
    assert after["fib"]["asn"] is None
    # An update tells the next hops that it took away and those that it wrote.
    updates = [one for one in after["updates"]["rows"] if one["node"] == "A"]
    moved = [
        (
            one["at"],
            [hop["to"] for hop in change["was"]["hops"]],
            [hop["to"] for hop in change["now"]["hops"]],
        )
        for one in updates
        for change in one["changes"]
        if "D" in change["to"]
    ]
    assert moved == [("3", ["B"], ["C"])]
    # A time between two changes is that of the last change.
    assert at("5/2")["path"] == during["path"]
    with pytest.raises(ValueError, match="Choose a time from 0 to 20 s"):
        at("20")


def test_the_wires_are_named_as_in_the_network_view(small):
    known = {tuple(wire["identity"]) for wire in small.network()["wires"]}
    case = small.failures()["list"]["rows"][0]["case"]
    view = small.failure_moment("static", case=case, at="after")
    assert {tuple(one["wire"]) for one in view["loads"]} == known
    for wire in small.network()["wires"]:
        assert wire["directions"][0]["identity"] == wire["identity"]


def test_a_failure_group_names_the_elements_that_fail_alike(small):
    case = small.failures()["list"]["rows"][0]["case"]
    keys = FailureGroups(small._run.model)
    (cause,) = small._run["static"].cases[case].causes
    key = keys.add(cause, expand=False)
    view = small.failure("static", case=case, failure_group=key)["group"]
    known = {tuple(wire["identity"]) for wire in small.network()["wires"]}
    assert view["members"] == len(view["wires"]) == 1
    assert {tuple(wire) for wire in view["wires"]} <= known
    with pytest.raises(ValueError, match="failure group"):
        small.failure("static", case=case, failure_group="other")


def test_loads_that_are_not_recorded_are_solved_on_request(tmp_path):
    model = yaml.safe_load(_MODEL)
    del model["questions"]["timed"]
    explorer = _publish(tmp_path, model, outputs=StaticSelection(loads=False))
    # A record without loads still has those of its worst cases.
    row = explorer.failures()["list"]["rows"][2]
    view = explorer.failure_moment("static", case=row["case"], at="after")
    assert (view["loads"], view["loads_recorded"]) == (None, False)
    view = explorer.failure_moment("static", case=row["case"], at="after", loads=True)
    assert _load(view, "ab") == [[8, 10], [0, 10]]
    assert row["during"] is None
    with pytest.raises(ValueError, match="no answer over time"):
        explorer.failure_moment("static", case=row["case"], at="1")


def test_without_loss_the_fullest_link_orders_the_list(tmp_path):
    model = yaml.safe_load(_MODEL)
    del model["questions"]["timed"]
    model["demands"]["big"]["rate"] = 3
    listed = _publish(tmp_path, model, outputs=_ALL["outputs"]).failures()["list"]
    shares = [row["fullest"]["share"] for row in listed["rows"]]
    assert shares == [0.5, 0.5, 0.3, 0.3]


def test_the_list_names_the_fullest_of_two_parallel_links(tmp_path):
    model = yaml.safe_load(_MODEL)
    del model["questions"]["timed"]
    model["demands"]["big"]["rate"] = 3
    links = model["network"]["links"]
    links["ab2"] = dict(links["ab"])
    shown = _publish(tmp_path, model).failures()
    found = [row["fullest"] for row in shown["list"]["rows"]]
    for one in (*found, shown["lists"][0]["summary"]["fullest"]):
        several = {one["from"], one["to"]} == {"A", "B"}
        assert one["label"] == (one["link"] if several else None)
    # Without one of the two, the other carries its traffic.
    assert {"ab", "ab2"} <= {one["label"] for one in found}


def test_a_link_beside_another_is_told_by_its_own_name(tmp_path):
    model = yaml.safe_load(_MODEL)
    del model["questions"]["timed"]
    links = model["network"]["links"]
    links["second"] = dict(links["ab"])
    explorer = _publish(tmp_path, model)
    causes = [row["causes"][0] for row in explorer.failures()["list"]["rows"]]
    told = {cause["address"] for cause in causes if cause["parallel"]}
    assert told == {"ab", "second"}
    (found,) = explorer.failures(query="second")["list"]["rows"]
    assert found["causes"][0]["address"] == "second"


def test_arpanet_loses_a_third_before_convergence(tmp_path):
    model = yaml.safe_load((_MODELS / "arpanet.yaml").read_text())
    explorer = _publish(tmp_path, model, **_ALL)
    (row,) = explorer.failures()["list"]["rows"]
    assert row["causes"][0]["ends"] == ["BBN-2", "RAND"]
    assert round(row["during"]["share"], 3) == 0.309
    assert round(row["after"]["share"], 3) == 0.224
    assert row["settled"] == 12


@pytest.mark.parametrize(
    ("cut", "source", "destination", "expected"),
    [
        # The old BBN-2 table points at the cut. The old BBN and MIT tables
        # each send traffic back to their predecessor on the new path.
        ("bbn-2-rand", "BBN-2", "RAND", {"BBN-2", "BBN", "MIT"}),
        # Either UCLA or RAND suffices. UCLA is first from the source.
        ("bbn-2-rand", "UCLA", "MIT", {"UCLA"}),
        # AMES alone still loses half the demand. SRI alone delivers it all.
        ("illinois-utah", "AMES", "CARNEGIE", {"SRI"}),
    ],
)
def test_last_updates_for_one_arpanet_demand(
    tmp_path, cut, source, destination, expected
):
    model = yaml.safe_load((_MODELS / "arpanet.yaml").read_text())
    model["failures"]["one-link"]["links"] = cut
    model["demands"] = {
        "one": {"source": source, "destination": destination, "rate": 2}
    }
    explorer = _publish(tmp_path, model, **_ALL)
    (row,) = explorer.failures()["list"]["rows"]
    time = explorer.failure("loss-one-link", case=row["case"])["time"]
    updates = time["last_updates"]
    assert sorted(one["node"] for one in updates) == sorted(expected)
    assert time["last_updates_overlap"] == (len(expected) > 1)
    for one in updates:
        assert (one["at"], one["flows"], one["leaf"]) == ("12", 1, ["one", 0])
        assert one["steps"][-1]["node"] == one["node"]


def test_last_updates_keep_the_steps_of_the_example_demand(tmp_path):
    model = yaml.safe_load(_MODEL)
    # C already reaches B via D, so only A needs to update.
    model["network"]["links"]["cd"]["metric"] = 4
    model["demands"]["extra"] = {"source": "A", "destination": "B", "rate": 1}
    model["failures"]["one-link"] = {"links": "ab"}
    model["questions"] = {"timed": dict(model["questions"]["timed"], demands="**")}
    _publish(tmp_path, model, **_ALL)

    # Sim groups a router's changes by cause. Give its two destinations
    # separate changes at the same instant, only one with recorded steps.
    path = tmp_path / "failures.run.json"
    record = json.loads(path.read_text())
    (outcome,) = record["questions"]
    document = outcome["observation"]["document"]
    runs = document["answers"][0]["result"]["studies"][0]["runs"]
    changes = runs[-1]["recovery"]["changes"]
    change = next(row for row in changes if row["node"] == "A")
    routes = {route["destination"]: route for route in change["routes"]}
    change["routes"] = [routes["D"]]
    changes.insert(
        changes.index(change) + 1,
        {
            "instant": change["instant"],
            "node": "A",
            "cause": "unknown",
            "routes": [routes["B"]],
        },
    )
    outcome["expected"]["answer_sha256"] = fingerprint(document)
    record["content_sha256"] = _content_digest(record)
    path.write_text(json.dumps(record))

    explorer = RunExplorer(read_run(path))
    (row,) = explorer.failures()["list"]["rows"]
    time = explorer.failure("timed", run=row["case"])["time"]
    (update,) = time["last_updates"]
    assert (update["node"], update["flows"], update["leaf"]) == ("A", 2, ["big", 0])
    assert not time["last_updates_overlap"]
    assert update["steps"][-1]["node"] == "A"


def test_the_new_split_at_was_still_needs_the_update_at_atl(tmp_path):
    # WAS used to go only via ATL. Its new route also goes via NYC.
    # Restoring WAS keeps the detour through MIA working, restoring ATL
    # sends the part via ATL into the failed link again.
    model = yaml.safe_load(_MODEL)
    links = "WAS-ATL ATL-DAL DAL-PHX ATL-MIA MIA-DAL WAS-NYC NYC-CHI CHI-SEA SEA-PHX"
    model["network"] = {
        "nodes": {name: {} for name in links.replace("-", " ").split()},
        "links": {
            name: {"ends": name.split("-"), "capacity": 10, "metric": 1, "delay": 0}
            for name in links.split()
        },
    }
    model["failures"] = {"one-link": {"links": "ATL-DAL"}}
    model["demands"] = {"big": {"source": "WAS", "destination": "PHX", "rate": 8}}
    explorer = _publish(tmp_path, model, **_ALL)
    (row,) = explorer.failures()["list"]["rows"]
    time = explorer.failure("static", case=row["case"])["time"]
    (update,) = time["last_updates"]
    assert (update["node"], update["flows"], update["at"]) == ("ATL", 1, "3")
    assert not time["last_updates_overlap"]


def test_a_time_chooses_the_event_of_a_run_with_several(tmp_path):
    model = yaml.safe_load(_MODEL)
    model["failures"] = {"one": {"links": "bd"}, "other": {"links": "ac"}}
    outages = [
        {"failures": "one", "start": 10, "end": 30},
        {"failures": "other", "start": 40, "end": 50},
    ]
    model["questions"] = {
        "events": {
            "type": "loss_over_time",
            "demands": "big",
            "horizon": 60,
            "outages": outages,
        }
    }
    explorer = _publish(tmp_path, model, **_ALL)
    runs = explorer.failures()["list"]["rows"]
    run = next(row["case"] for row in runs if row["causes"] or row["during"]["lost"])

    def seen(at):
        view = explorer.failure("events", run=run, at=at)
        return view["time"], view["row"]

    time, row = seen("12")
    assert (time["part"], time["start"], time["end"]) == (True, 10, 30)
    assert (row["settled"], row["during"]["share"], row["after"]["share"]) == (
        3,
        1,
        0.25,
    )
    assert row["causes"][0]["ends"] == ["B", "D"]
    assert [(one["at"], one["event"], one["address"]) for one in time["events"]] == [
        ("10", "outage_start", "bd")
    ]
    assert explorer.failures()["lists"][0]["several_events"]
    assert seen(None)[0]["start"] == 10
    assert seen("30")[0]["start"] == 30

    def moment(at):
        return explorer.failure_moment("events", run=run, at=at, event="12")

    assert moment("before")["down"]["wires"] == []
    assert moment("after")["down"]["wires"] == [["bd", "B", "D"]]
    assert _load(moment("after"), "ac") == [[6, 6], [0, 6]]


def test_a_run_without_its_delivery_does_not_say_what_was_lost(tmp_path, small):
    explorer = _publish(
        tmp_path,
        yaml.safe_load(_MODEL),
        outputs=_ALL["outputs"],
        time_outputs=TimeSelection(recovery=True),
    )
    listed = explorer.failures()
    row = listed["list"]["rows"][0]
    # The loss after convergence is that of the placement, and only that.
    assert (row["loss_recorded"], row["during"]) == (False, None)
    assert (row["after"]["share"], row["settled"]) == (0.25, 3)
    assert listed["lists"][0]["summary"]["loss_recorded"] is False
    time = explorer.failure("static", case=row["case"])["time"]
    assert (time["volume"]["value"], time["flows"], time["course"]) == (None, None, [])
    assert time["volume"]["gap"]["kind"] == "not_recorded"
    for at in ("0", "3"):
        view = explorer.failure_moment("static", case=row["case"], at=at)
        assert (view["demands"], view["nodes"], view["places"]) == (None, None, None)
        assert view["down"]["wires"] == [["ab", "A", "B"]]
        assert "delivery: true" in view["no_delivery_reason"]["message"]
        assert "link loads over time" in view["no_places_reason"]["message"]
        assert view["no_loads_reason"]["reason"] == "not_requested"
        assert view["no_routes_reason"] is None
    (alone,) = [one for one in explorer.failures()["lists"]]
    assert alone["healthy"]["loss_recorded"] in (None, False)
    row = small.failures()["list"]["rows"][0]
    assert row["loss_recorded"] is True


def test_a_moment_says_why_it_lacks_a_part(tmp_path, small):
    def reasons(explorer, at="after", **which):
        (row, *_) = explorer.failures()["list"]["rows"]
        view = explorer.failure_moment("static", case=row["case"], at=at, **which)
        found = {
            name: view[f"no_{name}_reason"]
            for name in ("delivery", "places", "loads", "routes")
        }
        for reason in found.values():
            assert reason is None or reason["state"] and reason["message"][-1] == "."
        return {name: one and one["reason"] for name, one in found.items()}

    nothing = dict.fromkeys(("delivery", "places", "loads", "routes"))
    assert reasons(small, node="A") == nothing
    model = yaml.safe_load(_MODEL)
    kept = _publish(tmp_path, model, time_outputs=TimeSelection(delivery=True))
    missing = {"places": "loss-places-not-recorded", "loads": "not_requested"}
    assert reasons(kept) == {**nothing, **missing, "routes": "routes-not-recorded"}
    # A placement alone tells how much each demand loses, but not where.
    del model["questions"]["timed"]
    (tmp_path / "static").mkdir()
    static = _publish(tmp_path / "static", model)
    assert reasons(static, loads=True) == {
        **nothing,
        "places": "loss-places-of-placement",
        "routes": "routes-not-simulated",
    }


def test_a_run_that_only_time_answers_has_no_loss_after_convergence(tmp_path):
    model = yaml.safe_load(_MODEL)
    del model["questions"]["static"]
    explorer = _publish(tmp_path, model, time_outputs=TimeSelection(recovery=True))
    row = explorer.failures()["list"]["rows"][0]
    assert (row["after"], row["during"], row["settled"]) == (None, None, 3)
    assert row["loss_recorded"] is False
    found = explorer.failure("timed", run=row["case"])["row"]
    assert found["fullest"] is None
    # What the record lacks is told with the output that keeps it.
    for name, output in (
        ("during", "delivery"),
        ("after", "delivery"),
        ("utilization", "fullest"),
    ):
        gap = found[name if name == "utilization" else "readings"]
        gap = (gap if name == "utilization" else gap[name])["gap"]
        assert gap["kind"] == "not_recorded"
        assert f"set {output}: true under study.time_outputs" in gap["message"]


@pytest.mark.parametrize(
    ("horizon", "amount", "bound"), [(100, 2, "at_least"), (200, 10, "exact")]
)
def test_excused_rate_needs_a_settled_reading_from_each_weighted_run(
    tmp_path, horizon, amount, bound
):
    model = yaml.safe_load((_MODELS / "timed_loads.yaml").read_text())
    model["demands"]["extra"] = {"source": "C", "destination": "D", "rate": 2}
    old_rule = model["rules"][0]["set"]
    model["rules"] = [
        {"nodes": ["A", "C", "D"], "set": old_rule},
        {"nodes": "B", "set": {**old_rule, "detection_time": 55}},
    ]
    model["failures"] = {
        "sites": {
            "modes": [
                {"weight": 1, "failures": [{"nodes": "C"}]},
                {"weight": 1, "failures": [{"nodes": "A"}]},
            ]
        }
    }
    model["questions"] = {
        "timed": {
            **model["questions"]["timed"],
            "demands": "**",
            "failures": "sites",
            "horizon": horizon,
        }
    }
    explorer = _publish(tmp_path, model, time_outputs=TimeSelection(delivery=True))
    (listed,) = explorer.failures()["lists"]
    summary = listed["summary"]
    assert (summary["excused"], summary["excused_bound"]) == (amount, bound)


@pytest.mark.parametrize("recorded", [{}, _ALL, _LOADS], ids=["usual", "all", "loads"])
@pytest.mark.parametrize(("size", "then"), [(5, ("EF", 0.8, 0)), (10, ("EF", 0.4, 1))])
def test_a_moment_begins_when_only_the_links_change(tmp_path, recorded, size, then):
    """Demands take turns, so the traffic of the whole network stays the same."""
    turns = {"CD": [1, 0], "EF": [0, 1]}
    model = {
        "units": {"resolution": 1, "time": "ms"},
        "network": {
            "nodes": dict.fromkeys(
                "ABCDEF",
                {"detection_time": 0, "fib_update_time": 0.05, "local_repair": False},
            ),
            "links": {
                name: {"ends": list(ends), "capacity": size, "metric": 1}
                for name, ends, size in (
                    ("CD", "CD", 10),
                    ("EF", "EF", size),
                    ("Z", "AB", 10),
                )
            },
        },
        "domains": {
            "all": {
                "nodes": "**",
                "spf_delay": 0,
                "forwarding": {"routing": "shortest_paths", "admission": "none"},
            }
        },
        "demands": {"steady": {"source": "A", "destination": "B", "rate": 4}}
        | {
            name: {
                "source": name[0],
                "destination": name[1],
                "rate": 4,
                "scale": {"values": values, "every": 50},
            }
            for name, values in turns.items()
        },
        "questions": {
            "timed": {"type": "loss_over_time", "demands": "**", "horizon": 100}
        },
    }
    explorer = _publish(tmp_path, model, **recorded)
    times = [at["exact"] for at in explorer.failure("timed", run=0)["time"]["instants"]]
    assert times == ["0", "50"]
    first = "CD", 0.4, 1
    for at, expected in (("49", first), ("50", then), ("51", then), ("after", then)):
        moment = explorer.failure_moment("timed", run=0, at=at)
        found = moment["fullest"]
        assert (found["link"], found["share"], found["ties"]) == expected
        if recorded:
            used = {row["wire"][0]: row["directions"][0][0] for row in moment["loads"]}
            quiet = "EF" if expected is first else "CD"
            assert used == {"CD": 4, "EF": 4, "Z": 4} | {quiet: 0}


def _changing(rates):
    """A placement and a run of one failure, with a demand that changes after 50 ms."""
    link = {"capacity": 10, "metric": 1}
    late = {"detection_time": 0, "fib_update_time": 5, "local_repair": False}
    forwarding = {"routing": "shortest_paths", "admission": "none"}
    asked = {"demands": "**", "failures": ["cut"]}
    return {
        "units": {"resolution": 1, "time": "ms"},
        "network": {
            "nodes": dict.fromkeys("ABC", late),
            "links": {
                "AB1": {"ends": ["A", "B"], **link},
                "AB2": {"ends": ["A", "B"], **link},
                "BC": {"ends": ["B", "C"], **link},
            },
        },
        "domains": {"net": {"nodes": "**", "spf_delay": 0, "forwarding": forwarding}},
        "demands": {
            "x": {
                "source": "A",
                "destination": "B",
                "rate": 1,
                "scale": {"every": 50, "values": rates},
            },
            "y": {"source": "B", "destination": "C", "rate": 1},
        },
        "failures": {"cut": {"links": "AB1"}},
        "questions": {
            "fit": {"type": "placement", "at": 0, **asked},
            "time": {"type": "loss_over_time", "horizon": 100, **asked},
        },
    }


@pytest.mark.parametrize("recorded", [{}, _ALL, _LOADS], ids=["usual", "all", "loads"])
@pytest.mark.parametrize(
    ("rates", "placed", "last"),
    [([16, 4], (6 / 17, 1), (0, 0.4)), ([4, 16], (0, 0.4), (6 / 17, 1))],
    ids=["fall", "rise"],
)
def test_after_convergence_every_number_of_the_state_is_of_its_last_moment(
    tmp_path, recorded, rates, placed, last
):
    """The placement has the traffic at the failure, and the demand changes later."""
    explorer = _publish(tmp_path, _changing(rates), **recorded)
    row = explorer.failure("time", run=1)["row"]
    # The loss and the link of the case come from its placement.
    assert (row["after"]["share"], row["fullest"]["share"]) == placed
    assert row["simulated"]["share"] == last[0]
    assert row["traffic_changes"] is True
    shares = {}
    for at in ("10", "49", "50", "after"):
        moment = explorer.failure_moment("time", run=1, at=at, loads=True)
        shares[at] = moment["fullest"]["share"]
        loads = moment["loads"] or (moment["placement_loads"] or {}).get("loads")
        if loads is None:
            # The placement has other traffic than this moment.
            assert not recorded and at in ("50", "after")
            continue
        used = [
            load / capacity
            for wire in loads
            for load, capacity in filter(None, wire["directions"])
            if capacity
        ]
        assert max(used) == shares[at]
    assert shares == dict.fromkeys(("10", "49"), placed[1]) | dict.fromkeys(
        ("50", "after"), last[1]
    )


@pytest.mark.parametrize(
    ("rates", "recorded", "changes"),
    [([16, 4], False, None), ([16, 4], True, True), ([16, 16], True, False)],
)
def test_a_row_tells_whether_its_run_ends_with_other_traffic_than_its_placement(
    tmp_path, rates, recorded, changes
):
    outputs = TimeSelection(fullest=True, recovery=True, delivery=recorded)
    explorer = _publish(tmp_path, _changing(rates), time_outputs=outputs)
    assert explorer.failure("time", run=1)["row"]["traffic_changes"] is changes
    assert [row["traffic_changes"] for row in explorer.failures()["list"]["rows"]] == [
        changes
    ]


def test_the_fullest_of_several_links_between_two_nodes_has_its_name(tmp_path):
    model = yaml.safe_load(_MODEL)
    model["network"]["links"]["ab2"] = model["network"]["links"]["ab"]
    explorer = _publish(tmp_path, model)
    names = set()
    for one in explorer.failures()["list"]["rows"]:
        found = explorer.failure("timed", run=one["case"])["row"]["fullest"]
        several = {found["from"], found["to"]} == {"A", "B"}
        assert found["label"] == (found["link"] if several else None)
        names.add(found["label"])
    assert len(names) > 1


def test_an_ordinary_run_over_time_names_the_fullest_link(tmp_path):
    model = yaml.safe_load(_MODEL)
    explorer = _publish(tmp_path, model)
    full, seen = _publish(tmp_path / "all", model, **_ALL), set()
    for one in explorer.failures()["list"]["rows"]:
        placed = explorer.failure("static", case=one["case"])["row"]
        timed = explorer.failure("timed", run=one["case"])
        # After convergence the run has the network of the placement.
        assert timed["row"]["fullest"] == placed["fullest"]
        assert timed["row"]["utilization"] == placed["utilization"]
        assert placed["utilization"]["value"]["approx"] == placed["fullest"]["share"]
        # Each moment has the fullest of its own loads, also in a record without them.
        times = [now["exact"] for now in timed["time"]["instants"]]
        for at in ("before", *times, "after"):
            ask = {"run": one["case"], "at": at}
            moment = explorer.failure_moment("timed", **ask)
            loads = full.failure_moment("timed", **ask)["loads"]
            # The network before is that of the placement without failures.
            assert (moment["loads"] is None) is (at != "before")
            share = moment["utilization"]["value"]["approx"]
            assert share == moment["fullest"]["share"]
            assert moment["fullest"]["share"] == max(
                load / capacity
                for wire in loads
                for load, capacity in filter(None, wire["directions"])
                if capacity
            )
            seen.add(moment["fullest"]["share"])
        assert moment["fullest"] == timed["row"]["fullest"]
    assert len(seen) > 1
    # Before a stopped run came to rest nobody knows its fullest link.
    del model["questions"]["static"], model["questions"]["growth"]
    model["questions"]["timed"]["horizon"] = 2
    late = _publish(tmp_path / "late", model)
    row = late.failure("timed", run=1)["row"]
    assert (row["fullest"], row["utilization"]["value"]) == (None, None)
    assert row["utilization"]["gap"]["kind"] in ("stopped", "not_reached")


def test_the_demands_of_a_case_stand_beside_the_network_without_failures(small):
    case = small.failures()["list"]["rows"][0]["case"]
    for at, delivered in (("before", None), ("2", 0), ("after", 6)):
        demands = small.failure_moment("static", case=case, at=at)["demands"]
        if delivered is None:
            assert demands["rows"] == []
            continue
        (row,) = demands["rows"]
        assert (row["healthy"], row["delivered"]) == (8, delivered)


def test_the_demands_of_a_case_can_be_searched_and_cut(tmp_path):
    model = yaml.safe_load(_MODEL)
    del model["questions"]["timed"]
    model["demands"] = {
        f"d{i}": {"source": "A", "destination": "D", "rate": 1 + i} for i in range(6)
    }
    model["questions"] = {
        "static": model["questions"]["static"] | {"demands": "**"},
    }
    explorer = _publish(tmp_path, model, outputs=_ALL["outputs"])
    case = explorer.failures()["list"]["rows"][0]["case"]

    def demands(**asked):
        return explorer.failure_moment("static", case=case, at="after", **asked)[
            "demands"
        ]

    everything = demands()
    assert everything["total"] == everything["found"] == len(everything["rows"]) > 2
    assert len(demands(limit=2)["rows"]) == 2
    name = everything["rows"][-1]["leaf"][0]
    found = demands(query=f"{name} a", limit=2)
    assert [one["leaf"][0] for one in found["rows"]] == [name]
    assert (found["found"], found["total"]) == (1, everything["total"])
    lost = sum(one["lost"] for one in everything["rows"])
    row = explorer.failure("static", case=case)["row"]
    assert lost == pytest.approx(row["after"]["lost"])


def test_every_demand_of_a_failure_can_be_found_and_chosen(tmp_path, small):
    model = yaml.safe_load(_MODEL)
    model["demands"]["big"] = {
        "source": "A",
        "destination": ["B", "D"],
        "rate": 8,
        "mode": "pairwise",
    }
    del model["questions"]["timed"]
    explorer = _publish(tmp_path, model)
    (row,) = explorer.failures()["list"]["rows"][-1:]
    where = {"question": "static", "case": row["case"]}
    found = explorer.failure_demands(**where, query="BIG d")
    assert found == {
        "rows": [{"leaf": ["big", 1], "from": ["A"], "to": ["D"], "label": None}],
        "found": 1,
    }
    assert explorer.failure_demands(**where, limit=1)["found"] == 2
    demands = explorer.failure_moment(**where, at="after", leaf=["big", 1])["demands"]
    assert demands["rows"] == []
    assert (demands["chosen"]["delivered"], demands["chosen"]["lost"]) == (4, 0)
    with pytest.raises(ValueError, match="Unknown demand"):
        explorer.failure_moment(**where, at="after", leaf=["big", 7])
    timed = small.failure_demands("timed", run=0)
    assert [one["leaf"] for one in timed["rows"]] == [["big", 0]]


def test_demands_with_the_same_ends_are_told_apart_in_every_answer(tmp_path):
    model = yaml.safe_load(_MODEL)
    del model["questions"]["growth"]
    model["demands"] = {
        "gold": {"source": "A", "destination": "D", "rate": 7},
        # One of its parts goes to D beside `gold`, and one to B, where nothing else goes.
        "rest": {
            "source": ["A"],
            "destination": ["B", "D"],
            "rate": 2,
            "mode": "pairwise",
        },
    }
    for question in model["questions"].values():
        question["demands"] = "**"
    model["network"]["nodes"]["A"] = {"asn": 65020}
    explorer = _publish(tmp_path, model, **_ALL)
    labels = {("gold", 0): "gold", ("rest", 0): None, ("rest", 1): "rest"}

    def told(rows):
        return {tuple(row["leaf"]): row["label"] for row in rows}

    (row, *_) = explorer.failures()["list"]["rows"]
    static, timed = {"case": row["case"]}, {"run": row["case"]}
    assert told(explorer.failure_demands("static", **static)["rows"]) == labels
    flows = explorer.failure("timed", **timed)["time"]["flows"]
    assert told(flows["rows"]) == labels
    for question, where in (("static", static), ("timed", timed)):
        view = explorer.failure_moment(question, **where, at="after", leaf=["gold", 0])
        assert view["demands"]["chosen"]["label"] == "gold"
        # The other demand has the label also when no row is about the first.
        for one in view["demands"]["rows"]:
            assert one["label"] == labels[tuple(one["leaf"])]
    assert view["path"]["label"] == "gold"
    whole = explorer.failure_moment(
        "timed", **timed, at="after", demand="rest", node="A"
    )
    assert whole["demands"]["whole"]["count"] == 2
    assert whole["fib"]["asn"] == 65020


def test_parts_of_one_demand_with_the_same_ends_have_their_numbers():
    ends = ("A",), ("B",)
    assert demand_labels(
        {
            ("gold", 0): ends,
            ("rest", 0): ends,
            ("rest", 4): ends,
            ("rest", 5): (ends[1], ends[0]),
        }
    ) == {
        ("gold", 0): "gold",
        ("rest", 0): "rest, expansion 0",
        ("rest", 4): "rest, expansion 4",
    }


def test_failures_of_several_links_are_not_named_as_one(tmp_path):
    model = yaml.safe_load(_MODEL)
    del model["questions"]["timed"]
    model["failures"]["one-link"] = {"links": ["bd", "cd"], "any": 2}
    listed = _publish(tmp_path, model, outputs=_ALL["outputs"]).failures()["list"]
    assert len(listed["rows"][0]["causes"]) == 2
    assert listed["kind"] is None


def test_a_case_has_the_stretch_of_its_paths(tmp_path, small):
    model = yaml.safe_load(_MODEL)
    del model["questions"]["timed"]
    model["demands"]["big"]["rate"] = 4
    outputs = StaticSelection(loads=True, cost_distribution=True, reference_cost=True)
    view = _publish(tmp_path, model, outputs=outputs).failures()
    # The way over C costs 10, and the shortest one costs 2.
    found = {
        name[0]: row["stretch"]
        for name, row in zip(_named(view), view["list"]["rows"], strict=False)
    }
    assert found == {"A-B": 5, "B-D": 5, "A-C": 1, "C-D": 1}
    most = view["lists"][0]["summary"]["stretch"]
    assert (most["most"], most["causes"][0]["ends"]) == (5, ["A", "B"])
    assert most["share"] == 0.99


def test_a_failure_that_no_run_followed_says_what_to_ask(tmp_path, small):
    model = yaml.safe_load(_MODEL)
    del model["questions"]["timed"]
    explorer = _publish(tmp_path, model, outputs=StaticSelection(loads=True))
    # Without a case, it is the first failure of the question.
    view = explorer.failure("static")
    assert view["case"] == explorer.failures()["list"]["rows"][0]["case"]
    assert view["ask"]["question"] == "static"
    assert [one["element"] for one in view["ask"]["causes"]] == [
        one["element"] for one in explorer._run["static"].cases[view["case"]].causes
    ]
    assert (view["stretch_share"], view["source"]["row"]) == (0.99, "failures")
    growth = explorer.failure("growth", case=0)
    assert growth["is_healthy"] and growth["row"]["case"] == 0
    assert growth["scale"] == explorer.failure("growth")["scale"]
    # These questions have failures, but not at this address.
    for question, asked in (("static", {"study": 9}), ("timed", {"case": 0})):
        with pytest.raises(ValueError, match="Unknown list of failures"):
            small.failure(question, **asked)
    with pytest.raises(ValueError, match="Unknown list of failures"):
        small.failure("static", study=9, case=0)
    assert small.failure("timed")["time"]["question"] == "timed"
    assert small.failure("static")["ask"] is None
    assert small.failures()["lists"][0]["summary"]["stretch"] is None


def test_a_case_without_time_says_why_traffic_is_lost(tmp_path):
    model = yaml.safe_load(_MODEL)
    model["demands"]["big"] = {
        "source": "A",
        "destination": ["B", "D"],
        "rate": 16,
        "mode": "pairwise",
    }
    model["failures"] = {"one-link": {"links": "**", "any": 2}}
    del model["questions"]["timed"], model["questions"]["growth"]
    explorer = _publish(tmp_path, model)
    listed = explorer.failures()["list"]["rows"]
    found = {
        frozenset(cause["address"] for cause in row["causes"]): row["case"]
        for row in listed
    }

    def lost(*links):
        view = explorer.failure_moment(
            "static", case=found[frozenset(links)], at="after"
        )
        rows = {row["to"][0]: row["loss"] for row in view["demands"]["rows"]}
        return view["reasons"], rows

    # A is cut off, and nothing reaches either of the two.
    assert lost("ab", "ac") == (
        {"lost_path": 16},
        {"B": {"lost_path": 8}, "D": {"lost_path": 8}},
    )
    # B is cut off, and D has only the way over C. The record has one split for both.
    unsplit = {"lost_path": None, "lost_capacity": None}
    assert lost("ab", "bd") == (
        {"lost_capacity": 2, "lost_path": 8},
        {"B": unsplit, "D": unsplit},
    )


def test_failures_with_the_same_lost_traffic_lead_to_each_other(tmp_path):
    model = yaml.safe_load(_MODEL)
    # Both failures lose 5, and the traffic to D is not offered when D is down.
    model["demands"] = {
        "one": {"source": "A", "destination": "B", "rate": 5},
        "two": {"source": "A", "destination": "C", "rate": 5},
        "gone": {"source": "A", "destination": "D", "rate": 4},
    }
    ends = {"ab": ["A", "B"], "ac": ["A", "C"], "ad": ["A", "D"]}
    model["network"]["links"] = {
        name: {"ends": pair, "capacity": 10} for name, pair in ends.items()
    }
    alone, both = [{"links": "ab"}], [{"links": "ac"}, {"nodes": "D"}]
    model["failures"] = {
        "modes": {
            "modes": [{"weight": 1, "failures": found} for found in (alone, both)]
        }
    }
    model["questions"] = {
        "static": {"type": "placement", "demands": "**", "failures": "modes"}
    }
    explorer = _publish(tmp_path, model)
    rows = {len(row["causes"]): row for row in explorer.failures()["list"]["rows"]}
    lost = [(row["after"]["offered"], row["after"]["lost"]) for row in rows.values()]
    assert sorted(lost) == [(10, 5), (14, 5)]
    same = explorer.failure("static", case=rows[1]["case"])["same_loss"]
    assert (same["failures"], same["next"]["case"]) == (1, rows[2]["case"])


def test_failures_that_leave_the_same_network_are_one_case_with_their_weight(tmp_path):
    model = yaml.safe_load(_MODEL)
    model["physical"] = {
        "P": {},
        "Q": {},
        "R": {},
        "near": {"ends": ["P", "Q"], "length": 1},
        "far": {"ends": ["Q", "R"], "length": 1},
        "other": {"ends": ["P", "R"], "length": 1},
        "way": {"ends": ["P", "R"], "segments": ["near", "far"]},
    }
    model["units"]["length"] = "km"
    for name, place in {"A": "P", "B": "R", "D": "P"}.items():
        model["network"]["nodes"][name] = {"location": place}
    for name, via in {"ab": "way", "bd": "other"}.items():
        del model["network"]["links"][name]["delay"]
        model["network"]["links"][name]["via"] = via
    model["failures"] = {"one-link": {"physical": ["near", "far", "other"], "any": 1}}
    del model["questions"]["timed"], model["questions"]["growth"]
    explorer = _publish(tmp_path, model)
    rows = {
        tuple(sorted(cause["address"] for cause in row["causes"])): row
        for row in explorer.failures()["list"]["rows"]
    }
    assert rows["other",]["cause_sets"] is None
    both = rows["far", "near"]
    assert sorted(both["cause_sets"]) == [[0], [1]]
    view = explorer.failure("static", case=both["case"])
    assert view["weight"]["kind"] == "chance"
    assert view["weight"]["share"] == pytest.approx(2 / 3)
    # Without either link the traffic goes over C, so both cases lose the same.
    assert view["weight"]["study"] == "under one-link"
    # Only one of the two failed, whichever it is, and the link over them is down.
    down = explorer.failure_moment("static", case=both["case"], at="after")["down"]
    assert (down["physical"], sorted(down["either"])) == ([], [["far"], ["near"]])
    assert [wire[0] for wire in down["wires"]] == ["ab"]
    other = explorer.failure_moment("static", case=rows["other",]["case"], at="after")
    assert (other["down"]["physical"], other["down"]["either"]) == (["other"], [])
    assert view["same_loss"]["failures"] == 1
    assert view["same_loss"]["next"]["case"] == rows["other",]["case"]
    whole = explorer.failure("static", case=0)
    assert (whole["same_loss"], whole["weight"]["amount"]) == (None, 0)


def test_a_scale_that_fits_never_reads_as_the_next_one(tmp_path):
    model = yaml.safe_load(_MODEL)
    # 1.2509 times 8 takes 10248 units of 1/1024, and the next step takes one more.
    for link in ("ab", "bd"):
        model["network"]["links"][link]["capacity"] = 10.0078125
    model["questions"]["growth"]["resolution"] = 0.0001
    explorer = _publish(tmp_path, model)
    scale = explorer.failure("growth")["scale"]
    held = scale["bottleneck"]
    assert (held["scale"]["text"], held["next_scale"]["text"]) == ("1.2509", "1.251")
    (question,) = [
        one for one in explorer.failures()["questions"] if one["name"] == "growth"
    ]
    assert question["scales"][0]["factor"] == scale["factor"] == held["scale"]
    assert question["text"][0]["text"].startswith("scale 1.2509 ")
    # The server keeps what a table shows of a record as JSON.
    packed = json.dumps(
        pack_summary(summarize(read_run(tmp_path / "failures.run.json")))
    )
    (reading,) = [
        entry.readings["scale"].view()
        for entry in unpack_summary(json.loads(packed)).observations
        if entry.healthy and "scale" in entry.readings
    ]
    assert reading == scale["factor"]


def test_each_study_of_a_largest_scale_has_its_name_and_boundary(tmp_path):
    model = yaml.safe_load(_MODEL)
    model["failures"]["first"] = {"links": "ab", "any": 1}
    model["failures"]["second"] = {"links": "cd", "any": 1}
    model["questions"]["growth"]["failures"] = ["first", "second"]
    explorer = _publish(tmp_path, model)
    (question,) = [
        one for one in explorer.failures()["questions"] if one["name"] == "growth"
    ]
    names = [(one["study"], one["name"]) for one in question["scales"]]
    assert names == [(0, "under first"), (1, "under second")]
    first, second = (explorer.failure("growth", n)["scale"] for n in (0, 1))
    assert second["bottleneck"]["next_scale"]["text"] == "1.5"
    assert first == second


def test_a_question_for_the_largest_scale_shows_its_network_without_failures(tmp_path):
    model = yaml.safe_load(_MODEL)
    model["questions"]["none"] = {**model["questions"]["growth"], "resolution": 3}
    explorer = _publish(tmp_path, model)
    view = explorer.failure("growth")
    assert view["is_healthy"] and (view["case"], view["failures"]) == (None, 0)
    # Of 8, 1.25 times fills the way over B, which has room for 10.
    after = view["row"]["after"]
    assert (after["offered"], after["lost"]) == (10, 0)
    scale = view["scale"]
    assert (scale["factor"]["exact"], scale["fit"]) == ("5/4", "largest")
    held = scale["bottleneck"]
    assert held["next_scale"]["exact"] == "3/2"
    assert scale["stop"] is None
    assert held["facts"] == [
        dict(
            label="Bottleneck",
            value="Not established",
            message="No boundary between places rules out the next step.",
        ),
        dict(label="Nearest boundary", value="A, out", message=None),
        dict(label="Capacity", value="16 Gb/s", message=None),
        dict(
            label="Scale across the boundary",
            value="up to 2",
            message="The largest step of the scale at which the traffic that has to "
            "cross the boundary fits its capacity; other links can allow less.",
        ),
        dict(label="Needed at scale 1.25", value="10 Gb/s", message=None),
        dict(label="Load at scale 1.25", value="10 Gb/s", message=None),
    ]
    (first, *_) = held["boundary"]["corridors"]
    assert (first["from"], first["to"]) == tuple(first["ends"])
    assert {first["from"], first["to"]} == set(first["wires"][0][1:])
    moment = explorer.failure_moment("growth", at="before")
    (full, *_) = [one for one in moment["loads"] if one["wire"][0] == "ab"]
    assert full["directions"][0] == [10, 10]
    assert moment["demands"]["total"] == 0
    assert [(one["node"], one["delivered"]) for one in moment["nodes"]] == [("D", 10)]
    # Every page writes the scale and the next probe with the same digits.
    assert (scale["factor"]["text"], held["next_scale"]["text"]) == ("1.25", "1.5")
    assert explorer.failure("static")["scale"] is None
    no_scale = explorer.failure("none")["scale"]
    assert no_scale == {
        "factor": None,
        "fit": "none",
        "text": "No scale fits at this resolution",
        "stop": {
            "reason": "no-feasible-scale",
            "state": "No feasible scale",
            "message": "No scale fits at this resolution",
        },
        "bottleneck": None,
    }
    with pytest.raises(ValueError, match="growth has no study 1"):
        explorer.failure("growth", 1)


def test_a_run_with_several_events_lists_them_and_its_static_case(tmp_path):
    model = yaml.safe_load(_MODEL)
    model["failures"] = {"one": {"links": "bd"}}
    model["questions"]["static"]["failures"] = "one"
    del model["questions"]["timed"]
    model["questions"]["events"] = {
        "type": "loss_over_time",
        "demands": "big",
        "horizon": 60,
        "outages": [{"failures": "one", "start": 10, "end": 30}],
    }
    explorer = _publish(tmp_path, model, **_ALL)
    listed = explorer.failures(question="events")["list"]
    run = next(row["case"] for row in listed["rows"] if row["causes"] or row["during"])
    view = explorer.failure("events", run=run, at="12")["time"]
    assert [(one["at"], one["text"].split(":")[0]) for one in view["history"]["rows"]]
    assert {one["at"] for one in view["history"]["rows"]} >= {"10", "30"}
    static = view["static"]
    assert static["question"] == "static"
    case = explorer.failure("static", study=static["study"], case=static["case"])
    assert case["row"]["causes"][0]["ends"] == ["B", "D"]
    assert static["after"]["share"] == case["row"]["after"]["share"] == 0.25
    assert explorer.failure("events", run=run, at="30")["time"]["static"] is None


def _nights():
    """Maintenance of four nodes and one outage, all of it one run."""
    model = yaml.safe_load((_MODELS / "rollout.yaml").read_text())
    del model["questions"]["operating"], model["maintenance"]["os"]["gate"]
    return model


def test_the_only_run_of_a_record_is_named_without_its_list(tmp_path):
    explorer = _publish(tmp_path, _nights())
    listed = explorer.failures()
    assert (listed["course"]["count"], len(listed["list"]["rows"])) == (1, 1)
    asked = explorer.failures(open_run=True)
    assert asked == {
        "notice": None,
        "source": listed["source"],
        "only_run": {
            name: listed["course"][name] for name in ("question", "study", "run")
        },
    }
    assert explorer.failures(question="nights", open_run=True) == asked


@pytest.mark.parametrize(
    "why", ["broken limit", "several runs", "one failure", "a warning"]
)
def test_a_list_with_more_to_tell_than_one_run_is_read(tmp_path, small, why):
    if why == "one failure":
        explorer = small
    else:
        model = _nights()
        nights = model["questions"]["nights"]
        if why == "broken limit":
            nights["finish_by"] = 87000
        elif why == "a warning":  # Nothing pairs with x[3].
            model["network"]["nodes"].update(x={"count": 3}, y={"count": 2})
            model["network"]["links"]["w"] = {
                "ends": ["x[$i]", "y[$i]"],
                "capacity": 10,
            }
        else:
            model["failures"] = {"any": {"nodes": "**", "any": 1}}
            nights["failures"] = "any"
        explorer = _publish(tmp_path, model)
    listed = explorer.failures()
    assert bool(listed["warnings"]) == (why == "a warning")
    assert explorer.failures(open_run=True) == listed


def test_an_event_knows_its_place_in_the_whole_run(tmp_path):
    model = yaml.safe_load(_MODEL)
    model["failures"] = {"one": {"links": "bd"}}
    model["questions"]["static"]["failures"] = "one"
    del model["questions"]["timed"]
    model["questions"]["events"] = {
        "type": "loss_over_time",
        "demands": "big",
        "horizon": 60,
        "outages": [{"failures": "one", "start": 10, "end": 30}],
    }
    explorer = _publish(tmp_path, model, **_ALL)
    listed = explorer.failures(question="events")["list"]
    run = next(row["case"] for row in listed["rows"] if row["causes"] or row["during"])

    def place(at):
        time = explorer.failure("events", run=run, at=at)["time"]
        whole = time["whole_run"]
        return (whole["position"], whole["previous"], whole["next"]), whole, time

    first, whole, time = place("12")
    assert first == (0, None, "30")
    assert place("30")[0] == (1, "10", None)
    # The time before the first event is no event of the run.
    assert place("0")[0] == (None, None, "10")
    assert (whole["start"], whole["end"], whole["total"]) == (0, 60, 2)
    assert whole["events"] == 2
    # Every part of the run has the greatest loss of the times that it covers.
    peaks, size = whole["peaks"], 60 / len(whole["peaks"])
    # The network after convergence is that of the placement, with the same fullest link.
    twin = time["static"]
    fullest = explorer.failure("events", run=run, at="12")["row"]["fullest"]
    assert (
        fullest
        == explorer.failure("static", twin["study"], case=twin["case"])["row"][
            "fullest"
        ]
    )
    assert max(peaks) == max(part["share"] for part in time["course"]) > 0
    assert not any(peaks[: int(10 / size)])
    assert peaks[int(29 / size)] == time["course"][-1]["share"]


def test_a_period_with_several_events_shows_the_network_at_each(tmp_path):
    model = yaml.safe_load(_MODEL)
    model["failures"] = {"one": {"links": "bd"}, "other": {"links": "ab"}}
    model["questions"]["static"]["failures"] = "one"
    del model["questions"]["timed"]
    model["questions"]["events"] = {
        "type": "loss_over_time",
        "demands": "big",
        "horizon": 60,
        "outages": [
            {"failures": "one", "start": 10, "end": 40},
            {"failures": "other", "start": 10.5, "end": 11.5},
        ],
    }
    explorer = _publish(tmp_path, model, **_ALL)
    time = explorer.failure("events", run=0, at="21/2")["time"]
    whole = time["whole_run"]
    assert (whole["position"], whole["total"], whole["events"]) == (0, 2, 4)
    assert [one["at"] for one in time["events"]] == ["10", "21/2", "23/2"]
    down = {
        at: {
            wire[0]
            for wire in explorer.failure_moment("events", run=0, at=at)["down"]["wires"]
        }
        for at in ("10", "10.5", "21/2", "23/2")
    }
    both = {"ab", "bd"}
    assert down == {"10": {"bd"}, "10.5": both, "21/2": both, "23/2": {"bd"}}


def _walk(explorer, question=None):
    """Compare each number of a list with those of the pages behind it."""
    seen = 0
    for one in explorer.failures()["lists"]:
        if question not in (None, one["question"]):
            continue
        where = (one["question"], one["study"])
        rows = explorer.failures(question=where[0], study=where[1])["list"]["rows"]
        for row in rows:
            address = {name: row[name] for name in ("case", "run") if name in row}
            case = explorer.failure(*where, **address)
            assert {
                name: case["row"][name] for name in ("after", "during", "settled")
            } == {name: row[name] for name in ("after", "during", "settled")}
            course = (case["time"] or {}).get("course") or []
            for step in course:
                middle = str(Fraction((step["start"] + step["end"]) / 2))
                view = explorer.failure_moment(*where, **address, at=middle)
                lost = sum(step["loss"].values())
                assert _lost(view) == pytest.approx([lost] * 3)
                seen += 1
            if course and row["during"]:
                worst = max(
                    sum(step["loss"].values()) / step["offered"]
                    for step in course
                    if step["start"] < row["settled"]
                )
                assert row["during"]["share"] == pytest.approx(worst)
            if row["after"] and row["loss_recorded"] is not False:
                after = explorer.failure_moment(*where, **address, at="after")
                assert _lost(after)[0] == pytest.approx(row["after"]["lost"])
                seen += 1
    return seen


def _lost(view):
    """Return the loss by demand, by the node that it ends at, and by place."""
    return [
        sum(row["offered"] - row["delivered"] for row in view["demands"]["rows"]),
        sum(row["offered"] - row["delivered"] for row in view["nodes"]),
        sum(row["lost"] for row in view["places"] or ()),
    ]


def test_every_total_is_the_sum_of_its_rows_and_a_row_agrees_with_its_page(
    tmp_path, small
):
    assert _walk(small) > 8
    model = yaml.safe_load(_MODEL)
    model["demands"]["back"] = {"source": "D", "destination": "A", "rate": 3}
    model["failures"]["pairs"] = {"links": "**", "any": 2}
    for question in ("static", "timed"):
        model["questions"][question] |= {"demands": ["big", "back"]}
        model["questions"][question]["failures"] = "pairs"
    assert _walk(_publish(tmp_path, model, **_ALL)) > 12


def test_questions_about_other_failures_share_one_list(tmp_path):
    model = yaml.safe_load(_MODEL)
    model["failures"] |= {
        "first": {"links": "ab", "any": 1},
        "second": {"links": "bd", "any": 1},
        "either": {"links": ["ab", "bd"], "any": 1},
    }
    timed = model["questions"].pop("timed")
    for name in ("first", "second"):
        model["questions"][name] = timed | {"failures": name}
    model["questions"]["static"]["failures"] = "either"
    explorer = _publish(tmp_path, model, **_ALL)
    (one,) = explorer.failures()["lists"]
    assert one["time_questions"] == ["first", "second"]
    rows = explorer.failures()["list"]["rows"]
    assert [row["during"]["share"] for row in rows] == [1, 1]
    # An address with the run of either question opens the same failure.
    opened = explorer.failure("second", run=1)["row"]
    assert opened["causes"][0]["ends"] == ["B", "D"]
    assert opened["case"] in [row["case"] for row in rows]


def test_every_placement_that_asks_the_same_has_the_run(tmp_path):
    model = yaml.safe_load(_MODEL)
    static = model["questions"]["static"]
    # The first two ask the same, and the third has only one of the failures.
    model["failures"] |= _CUT
    model["questions"] |= {"again": static, "cut": static | {"failures": "cut"}}
    explorer = _publish(tmp_path, model, **_ALL)
    assert _joined(explorer) == {name: ["timed"] for name in ("again", "cut", "static")}
    seen = []
    for question in ("again", "cut", "static"):
        rows = explorer.failures(question=question)["list"]["rows"]
        row = next(one for one in rows if one["causes"][0]["ends"] == ["B", "D"])
        view = explorer.failure(question, case=row["case"])
        assert view["ask"] is None
        seen.append((view["time"]["question"], view["time"]["run"], row["during"]))
    assert seen[0] == seen[1] == seen[2]


def test_a_run_opens_in_the_study_with_its_name(tmp_path):
    model = yaml.safe_load(_MODEL)
    model["failures"] |= {
        "a-first": {"links": ["ab", "bd"], "any": 1},
        "b-second": {"links": ["bd", "cd"], "any": 1},
    }
    both = ["a-first", "b-second"]
    for name in ("static", "timed"):
        model["questions"][name]["failures"] = both
    explorer = _publish(tmp_path, model, **_ALL)
    names = {one["study"]: one["name"] for one in explorer.failures()["lists"]}
    assert list(names.values()) == both
    for study, name in names.items():
        # Both studies have the failure of BD.
        for run in range(3):
            opened = explorer.failure("timed", study=study, run=run)["list"]
            assert names[opened["study"]] == name
            screen = explorer.time_screen(question="timed", study=study, run=run)
            assert screen["list"] == {"question": "static", "study": study}


def test_a_run_joins_the_list_with_its_failure_and_not_the_one_without_any(tmp_path):
    model = yaml.safe_load(_MODEL)
    model["failures"] |= {
        "one-node": {"nodes": "B", "any": 1},
        "b-fails": {"nodes": "B"},
    }
    model["questions"] = {
        "a-links": model["questions"]["static"],
        "b-nodes": model["questions"]["static"] | {"failures": "one-node"},
        "node-timed": model["questions"]["timed"] | {"failures": "b-fails"},
    }
    explorer = _publish(tmp_path, model, **_ALL)
    joined = {
        one["question"]: one["time_questions"] for one in explorer.failures()["lists"]
    }
    assert joined == {"a-links": [], "b-nodes": ["node-timed"]}
    # The network without failures is the same in both, so both have its run.
    row = explorer.failure("node-timed")["row"]
    assert [one["address"] for one in row["causes"]] == ["B"]
    assert row["during"]["share"] == 1
    screen = explorer.time_screen(question="node-timed", run=row["case"])
    assert screen["list"] == {"question": "b-nodes", "study": 0}


def test_a_run_without_its_case_keeps_a_list_of_its_own(tmp_path):
    model = yaml.safe_load(_MODEL)
    model["failures"]["two"] = {
        "modes": [
            {"weight": 1, "failures": [{"links": "ab"}]},
            {"weight": 1, "failures": [{"links": "ab"}, {"links": "cd"}]},
        ]
    }
    model["questions"]["timed"]["failures"] = "two"
    explorer = _publish(tmp_path, model, **_ALL)
    static, timed = explorer.failures()["lists"]
    assert (static["question"], static["time_questions"]) == ("static", ["timed"])
    assert timed["question"] == "timed"
    rows = explorer.failures(question="timed")["list"]["rows"]
    assert max(len(row["causes"]) for row in rows) == 2


def test_loads_that_a_case_did_not_record_are_computed_when_asked(tmp_path):
    model = yaml.safe_load(_MODEL)
    del model["questions"]["timed"]
    explorer = _publish(tmp_path, model)
    rows = explorer.failures(question="static")["list"]["rows"]
    left = {
        row["case"]
        for row in rows
        if explorer.failure_moment("static", case=row["case"], at="after")[
            "can_compute_loads"
        ]
    }
    assert left, "By default a record keeps the loads of the worst case only."
    (tmp_path / "all").mkdir()
    kept = _publish(tmp_path / "all", model, outputs=StaticSelection(loads=True))
    for case in left:
        ask = {"case": case, "at": "after"}
        offered = explorer.failure_moment("static", **ask)
        assert (offered["loads"], offered["no_loads_reason"]) == (None, None)
        computed = explorer.failure_moment("static", **ask, loads=True)
        assert computed["loads_recorded"] is False
        recorded = kept.failure_moment("static", **ask)
        assert recorded["loads_recorded"] is True
        assert computed["loads"] == recorded["loads"]


@pytest.mark.parametrize(("start", "found"), [(0, False), (5, True)])
def test_a_run_that_begins_with_its_event_has_nothing_before_it(tmp_path, start, found):
    model = yaml.safe_load(_MODEL)
    model["failures"]["b-fails"] = {"nodes": "B"}
    outages = [
        {"failures": "b-fails", "start": start, "end": 10},
        {"failures": "b-fails", "start": 15},
    ]
    model["questions"] = {
        "timed": {
            "type": "loss_over_time",
            "demands": "big",
            "horizon": 20,
            "outages": outages,
        }
    }
    explorer = _publish(tmp_path, model, **_ALL)
    assert explorer.failure("timed", run=0)["has_before"] is found
    if found:
        before = explorer.failure_moment("timed", run=0, at="before")
        assert not any(before["down"].values())
    else:
        with pytest.raises(ValueError, match="no answer before this failure"):
            explorer.failure_moment("timed", run=0, at="before")
    # The later event of the same run has the time after the first one before it.
    assert explorer.failure("timed", run=0, at="15")["has_before"]


def test_loads_of_the_placement_stand_beside_a_run_that_kept_none(tmp_path):
    kept_none = TimeSelection(delivery=True, recovery=True)
    explorer = _publish(tmp_path, yaml.safe_load(_MODEL), time_outputs=kept_none)
    (tmp_path / "all").mkdir()
    full = _publish(tmp_path / "all", yaml.safe_load(_MODEL), **_ALL)
    for row in explorer.failures(question="static")["list"]["rows"]:
        ask = {"case": row["case"], "at": "after"}
        offered = explorer.failure_moment("static", **ask)
        assert offered["placement_loads"] == {
            "question": "static",
            "loads": None,
            "no_loads_reason": None,
        }
        shown = explorer.failure_moment("static", **ask, loads=True)
        assert (shown["loads"], shown["loads_recorded"]) == (None, False)
        settled = full.failure_moment("static", **ask)
        assert settled["placement_loads"] is None
        assert shown["placement_loads"]["loads"] == settled["loads"]
        for at in ("before", "0"):
            moment = explorer.failure_moment("static", case=row["case"], at=at)
            assert moment["placement_loads"] is None


def test_a_run_that_ended_early_has_no_network_after_convergence(tmp_path):
    model = yaml.safe_load(_MODEL)
    model["questions"]["timed"]["horizon"] = 2
    selection = TimeSelection(delivery=True, recovery=True)
    explorer = _publish(tmp_path, model, time_outputs=selection)
    view = explorer.failure("static")
    assert view["time"]["settled"] is None
    with pytest.raises(ValueError, match="still changing when the run ended"):
        explorer.failure_moment("static", case=view["case"], at="after")
    last = view["time"]["instants"][-1]["exact"]
    moment = explorer.failure_moment("static", case=view["case"], at=last, loads=True)
    assert (moment["loads"], moment["placement_loads"]) == (None, None)


_DRAWN = {"mean": 1, "distribution": "lognormal", "sigma": 0.3}


def _drawn(folder, question):
    model = yaml.safe_load(_MODEL)
    model["demands"]["big"]["scale"] = _DRAWN
    model["failures"] = {"mode": {"links": "bd", "probability": 0.5}}
    model["questions"] = {"asked": question | {"iterations": 8, "seed": 3}}
    selection = _ALL if question["type"] == "loss_over_time" else {}
    return _publish(folder, model, **selection)


@pytest.mark.parametrize("kind", ["placement", "loss_over_time"])
def test_a_draw_of_the_demand_is_not_called_a_failure(tmp_path, kind):
    question = {"type": kind, "demands": "big"}
    if kind == "loss_over_time":
        question["horizon"] = 20
    explorer = _drawn(tmp_path, question)
    view = explorer.failures()
    listed, rows = view["lists"][0], view["list"]["rows"]
    assert (listed["kind"], view["list"]["kind"]) == ("demand", "demand")
    assert sorted(row["draw"]["number"] for row in rows) == list(range(8))
    assert not any(row["causes"] or row["draw"]["with_failures"] for row in rows)
    assert listed["healthy"]["draw"]["number"] is None
    found = explorer.failures(query="Draw 5")["list"]["rows"]
    assert [row["draw"]["number"] for row in found] == [5]

    address = "run" if kind == "loss_over_time" else "case"
    one = explorer.failure("asked", **{address: found[0]["case"]})
    assert one["ask"] is None
    assert one["before_mean_demand"]
    (factor,) = one["demand_factors"]["rows"]
    assert factor["address"] == "big"
    # The one drawn record is all of the traffic.
    assert factor["factor"]["text"] == one["row"]["draw"]["traffic"]["text"]
    assert one["weight"]["total"] == 8
    if kind == "loss_over_time":
        # All draws have the same failure, or none, so its number does not name a run.
        shown = explorer.time_screen(run=found[0]["case"])
        assert shown["draw"] == {"number": 5}
        assert {run["draw"]["number"] for run in shown["runs"]} == {None, *range(8)}


def test_a_draw_of_demand_and_failures_says_both(tmp_path):
    explorer = _drawn(
        tmp_path, {"type": "placement", "demands": "big", "failures": "mode"}
    )
    view = explorer.failures()
    rows = view["list"]["rows"]
    assert view["list"]["kind"] == "demand_and_failure"
    assert all(row["draw"]["with_failures"] for row in rows)
    failed = [row for row in rows if row["causes"]]
    assert 0 < len(failed) < len(rows)
    for words, expected in (("B D draw", failed), ("no failure", None)):
        found = explorer.failures(query=words)["list"]["rows"]
        wanted = expected or [row for row in rows if not row["causes"]]
        assert [one["case"] for one in found] == [one["case"] for one in wanted]
    # A question over time about one failure needs a demand that is not drawn.
    assert explorer.failure("asked", case=failed[0]["case"])["ask"] is None


def test_a_draw_joins_only_the_run_with_the_same_demand(tmp_path):
    model = yaml.safe_load(_MODEL)
    model["demands"]["big"]["scale"] = _DRAWN
    timed = {"type": "loss_over_time", "demands": "big", "horizon": 20, "iterations": 4}
    model["questions"] = {
        "static": {"type": "placement", "demands": "big", "iterations": 4, "seed": 3},
        "same": timed | {"seed": 3},
        "other": timed | {"seed": 4},
        "failing": timed | {"seed": 3, "failures": "one-link"},
    }
    # Without the traffic of the runs, only the draws tell the demands apart.
    explorer = _publish(tmp_path, model, outputs=StaticSelection(loads=True))
    joined = {
        one["question"]: one["time_questions"] for one in explorer.failures()["lists"]
    }
    assert joined == {
        "static": ["same"],
        "other": ["other"],
        "failing": ["failing"],
    }
    for row in explorer.failures(question="static")["list"]["rows"]:
        run = explorer.failure("static", case=row["case"])["time"]["run"]
        same = explorer.failure("same", run=run)
        assert same["row"]["draw"]["number"] == row["draw"]["number"]


_CUT = {"cut": {"links": "bd"}}


def _asked(folder, demands, questions, **selection):
    """Records of a cut of BD, with the demands and questions given."""
    model = yaml.safe_load(_MODEL)
    model |= {"demands": demands, "failures": _CUT, "questions": questions}
    return _publish(folder, model, **selection)


def _joined(explorer):
    return {
        one["question"]: one["time_questions"] for one in explorer.failures()["lists"]
    }


@pytest.mark.parametrize("other", [{"destination": "B"}, {"priority": 1}])
def test_equal_totals_of_other_demands_do_not_join_two_questions(tmp_path, other):
    left = {"source": "A", "destination": "D", "rate": 12}
    explorer = _asked(
        tmp_path,
        {"left": left, "right": left | other},
        {
            "static": {"type": "placement", "demands": "left", "failures": "cut"},
            "other": {
                "type": "loss_over_time",
                "demands": "right",
                "failures": "cut",
                "horizon": 20,
            },
        },
        **_ALL,
    )
    assert _joined(explorer) == {"static": [], "other": ["other"]}
    one = explorer.failure("static")
    # C has room for 6 of the 12. The demand to B loses only 2 of 12.
    assert one["row"]["after"]["share"] == 0.5
    assert one["time"] is None and one["ask"]["question"] == "static"


@pytest.mark.parametrize("change", [{"seed": 4}, {"demands": ["big", "side"]}])
def test_a_draw_joins_by_its_definition_and_not_by_its_factor(tmp_path, change):
    # So small a sigma gives every draw of every seed the factor 1.
    scale = {"mean": 1, "distribution": "lognormal", "sigma": 1e-20}
    big = {"source": "A", "destination": "D", "rate": 8, "scale": scale}
    # Without the traffic of the runs, no sum can tell these questions apart.
    demands = {"big": big, "side": {"source": "A", "destination": "C", "rate": 5}}
    drawn = {"demands": "big", "failures": "cut", "iterations": 3, "seed": 3}
    timed = drawn | {"type": "loss_over_time", "horizon": 20}
    explorer = _asked(
        tmp_path,
        demands,
        {
            "static": drawn | {"type": "placement"},
            "same": timed,
            "other": timed | change,
        },
    )
    assert _joined(explorer) == {"static": ["same"], "other": ["other"]}


def test_the_placement_keeps_its_loss_beside_a_demand_that_changes(tmp_path):
    scale = {"values": [1, 2], "every": 5}
    explorer = _asked(
        tmp_path,
        {"big": {"source": "A", "destination": "D", "rate": 8, "scale": scale}},
        {
            "start": {
                "type": "placement",
                "demands": "big",
                "failures": "cut",
                "at": 0,
            },
            "later": {
                "type": "placement",
                "demands": "big",
                "failures": "cut",
                "at": 6,
            },
            "timed": {
                "type": "loss_over_time",
                "demands": "big",
                "failures": "cut",
                "horizon": 9,
            },
        },
        **_ALL,
    )
    # The failure begins at 0, and so does only the first placement.
    assert _joined(explorer) == {"start": ["timed"], "later": []}
    row = explorer.failure("start")["row"]
    assert (row["after"]["share"], row["after"]["interval"]) == (0.25, None)
    assert row["during"]["interval"] == {"start": 0, "end": 3}
    # From 5 s on the demand is 16, and C still has room for 6.
    assert row["simulated"]["share"] == 0.625
    assert row["simulated"]["interval"] == {"start": 5, "end": 9}
    lists = {one["question"]: one for one in explorer.failures()["lists"]}
    summary = lists["start"]["summary"]
    most = [summary[name]["value"]["approx"] for name in ("after", "simulated")]
    assert most == [0.25, 0.625]
    assert summary["simulated"]["differs"] == 1
    # Without a placement, the run itself answers for the end.
    alone = explorer.failure("later")["row"]
    assert (alone["after"]["share"], alone["simulated"]) == (0.625, None)


def test_a_simulation_is_offered_only_where_it_can_be_asked(tmp_path):
    big = {"source": "A", "destination": "D", "rate": 8}
    later = big | {"scale": {"values": [1, 2], "every": 5}}
    asked = {"type": "placement", "demands": "big", "failures": "cut"}
    explorer = _asked(
        tmp_path,
        {
            "big": big,
            "later": later,
            "drawn": big | {"scale": _DRAWN},
        },
        {
            "yes": asked,
            "sampled": asked | {"iterations": 4, "seed": 3},
            "scaled": asked | {"scale": 2},
            "instant": asked | {"demands": "later", "at": 6},
            "drawn": asked | {"demands": "drawn", "iterations": 4, "seed": 3},
        },
    )
    offered = {}
    for question, outcome in explorer._run.items():
        case = next(one for one in outcome.cases if one.causes)
        try:
            failure_over_time(explorer._run.model, question, case.causes)
            accepted = True
        except Refused as error:
            accepted = False
            assert [one.rule for one in error.refusals] == ["no-time-question"]
        view = explorer.failure(question, case=case.index)
        offered[question] = view["ask"] is not None
        assert offered[question] == accepted
    assert [name for name, said in offered.items() if said] == ["sampled", "yes"]


def test_a_simulation_is_offered_if_the_model_only_lacks_a_time(tmp_path, monkeypatch):
    model = yaml.safe_load(_MODEL)
    del model["rules"], model["questions"]["timed"]
    explorer = _publish(tmp_path, model)
    # The page of a case does not wait for a model with the new question.
    monkeypatch.setattr("netlab_model.build_model", None)
    monkeypatch.setattr("netlab_model.model_document", None)
    asked = explorer.failure("static")["ask"]
    monkeypatch.undo()
    with pytest.raises(Refused, match="Write detection_time on 'A'") as error:
        failure_over_time(explorer._run.model, asked["question"], asked["causes"])
    assert [one.rule for one in error.value.refusals] == ["missing-fact"]


def test_a_demand_with_exclude_cannot_be_followed_over_time(tmp_path):
    model = yaml.safe_load(_MODEL)
    big, exclude = model["demands"]["big"], {"links": "ac"}
    model["failures"] = _CUT
    model["demands"] = {
        "free": big,
        "own": big | {"exclude": exclude},
        "set": {"exclude": exclude, "demands": {"inner": big}},
        "ruled": big,
    }
    model["rules"].append({"demands": "ruled", "set": {"exclude": exclude}})
    asked = {"type": "placement", "failures": "cut"}
    chosen = {name: name for name in ("free", "own", "ruled")}
    chosen |= {"inherited": "set/inner", "mixed": ["free", "own"]}
    model["questions"] = {
        name: asked | {"demands": demands} for name, demands in chosen.items()
    }
    explorer = _publish(tmp_path, model)
    offered = set()
    for question, outcome in explorer._run.items():
        case = next(one for one in outcome.cases if one.causes)
        if explorer.failure(question, case=case.index)["ask"]:
            offered.add(question)
            failure_over_time(explorer._run.model, question, case.causes)
            continue
        with pytest.raises(Refused, match="exclude on demand") as error:
            failure_over_time(explorer._run.model, question, case.causes)
        assert [one.rule for one in error.value.refusals] == ["no-time-question"]
    assert offered == {"free"}


_IGP = {"routing": "shortest_paths", "admission": "none"}
_MESH = {
    "demands": "**",
    "count": 2,
    "routing": "centralized_te",
    "admission": "none",
}


@pytest.mark.parametrize(
    ("domain", "reason"),
    [
        ({"forwarding": {"routing": "centralized_te"}}, "implement centralized_te"),
        (
            {
                "forwarding": _IGP,
                "meshes": {"m": _MESH | {"traffic_matrix": "forecast", "headroom": 2}},
            },
            "cannot read headroom",
        ),
        # The simulator runs these. The model only lacks the time of the controller.
        ({"forwarding": _IGP, "meshes": {"m": _MESH}}, None),
        ({"forwarding": _IGP | {"routing": "open_r"}, "meshes": {"m": _MESH}}, None),
    ],
)
def test_a_simulation_is_offered_only_for_forwarding_that_it_can_have(
    tmp_path, domain, reason
):
    model = yaml.safe_load(_MODEL)
    model["domains"]["all"] |= domain
    for link in model["network"]["links"].values():
        link["delay"] = 0.001
    del model["questions"]["timed"], model["questions"]["growth"]
    explorer = _publish(tmp_path, model)
    (outcome,) = explorer._run.values()
    case = next(one for one in outcome.cases if one.causes)
    offered = explorer.failure("static", case=case.index)["ask"]
    assert (offered is None) == (reason is not None)
    with pytest.raises(Refused, match=reason or "Write controller_delay") as error:
        failure_over_time(explorer._run.model, "static", case.causes)
    (one,) = error.value.refusals
    assert one.places and (one.rule == "no-time-question") == (reason is not None)


def test_no_simulation_is_offered_where_a_whole_domain_drops_traffic(tmp_path):
    model = yaml.safe_load(_MODEL)
    model["domains"]["pair"] = {"nodes": ["B"], "failure": {}}
    model["failures"] = {
        name: {"domains": "pair", "effect": name} for name in ("down", "drop")
    }
    asked = {"type": "placement", "demands": "big"}
    model["questions"] = {name: asked | {"failures": name} for name in ("down", "drop")}
    explorer = _publish(tmp_path, model)
    for question, outcome in explorer._run.items():
        case = next(one for one in outcome.cases if one.causes)
        offered = explorer.failure(question, case=case.index)["ask"] is not None
        assert offered == (question == "down")
        if offered:
            failure_over_time(explorer._run.model, question, case.causes)
            continue
        with pytest.raises(Refused, match="cannot drop domain 'pair'") as error:
            failure_over_time(explorer._run.model, question, case.causes)
        assert [one.rule for one in error.value.refusals] == ["no-time-question"]


@pytest.mark.parametrize(
    ("weights", "effects", "followed"),
    [
        # The domain is likelier, and no time question can drop it. Node B can follow.
        ({"whole": 3, "node": 2}, ("drop", "drop"), ("node", [1])),
        ({"whole": 1, "node": 2}, ("drop", "drop"), ("node", [0])),
        ({"whole": 3, "node": 2}, ("down", "down"), ("whole", [0])),
        ({"whole": 3, "other": 2}, ("drop", "drop"), None),
    ],
)
def test_a_simulation_follows_the_likeliest_failure_that_can_have_one(
    tmp_path, weights, effects, followed
):
    model = yaml.safe_load(_MODEL)
    whole, node = effects
    model["domains"] |= {
        name: {"nodes": ["B"], "failure": {}} for name in ("one", "two")
    }
    model["failures"] = {
        "whole": {"domains": "one", "effect": whole},
        "other": {"domains": "two", "effect": whole},
        "node": {"nodes": "B", "effect": node},
        "cut": {
            "modes": [
                {"weight": weight, "failures": [name]}
                for name, weight in weights.items()
            ]
        },
    }
    model["questions"] = {
        "static": {"type": "placement", "demands": "big", "failures": "cut"}
    }
    explorer = _publish(tmp_path, model)
    (case,) = [one for one in explorer._run["static"].cases if one.causes]
    assert len(case.causes) == 2
    view = explorer.failure("static", case=case.index)
    if followed is None:
        assert (view["ask"], view["asked_set"]) == (None, None)
        return
    name, position = followed
    (cause,) = view["ask"]["causes"]
    assert cause["failure"] == name
    assert view["asked_set"] == view["row"]["cause_sets"][position[0]]
    assert view["asked_set"] == [list(case.causes).index(cause)]
    failure_over_time(explorer._run.model, "static", view["ask"]["causes"])


def test_the_answer_of_a_gate_is_not_that_of_the_question(tmp_path):
    model = yaml.safe_load(_MODEL)
    model["demands"]["big"]["scale"] = _DRAWN
    drawn = {"demands": "big", "iterations": 4, "seed": 3}
    timed = drawn | {"type": "loss_over_time", "horizon": 40}
    model["maintenance"] = {
        "work": {
            "select": {"links": "ac"},
            "duration": 5,
            "phases": [{"effect": "down"}],
            "gate": ["safe"],
        }
    }
    model["questions"] = {
        "safe": {
            "questions": {"static": drawn | {"type": "placement", "max_loss": 100}}
        },
        "same": timed,
        "worked": timed | {"maintenance": ["work"]},
    }
    explorer = _publish(tmp_path, model, **_ALL)
    # The gate asks the same definition on the state of a run and draws other demand.
    model, name = explorer._run.model, "safe/static"
    static = ask(model, name).studies[0].demand_factors
    gate = ask(model, name, base=TimeCaseResolver(model).resolve(()))
    assert gate.studies[0].demand_factors != static
    joined = _joined(explorer)
    assert joined == {name: ["same"], "worked": ["worked"]}
    assert traffic_of(model, "worked") is None
    for row in explorer.failures(question=name)["list"]["rows"]:
        (said,) = static[row["draw"]["number"] + 1]
        assert row["draw"]["traffic"]["approx"] == pytest.approx(float(said), rel=0.01)


def test_the_traffic_of_a_draw_is_its_factor_and_not_a_rounded_volume(tmp_path):
    model = yaml.safe_load(_MODEL)
    model["units"]["resolution"] = 1
    model["demands"]["big"] |= {"rate": 1, "scale": _DRAWN}
    drawn = {"demands": "big", "iterations": 4, "seed": 3}
    model["questions"] = {
        "static": drawn | {"type": "placement"},
        "timed": drawn | {"type": "loss_over_time", "horizon": 20, "seed": 4},
    }
    # Runs without their traffic know the factor too.
    explorer = _publish(tmp_path, model)
    for question in ("static", "timed"):
        rows = explorer.failures(question=question)["list"]["rows"]
        assert len({row["draw"]["traffic"]["text"] for row in rows}) == 4
        for row in rows:
            address = {"case" if question == "static" else "run": row["case"]}
            view = explorer.failure(question, **address)
            (factor,) = view["demand_factors"]["rows"]
            assert factor["factor"] == row["draw"]["traffic"]


def test_a_case_is_found_by_the_title_that_the_page_shows(tmp_path):
    explorer = _drawn(
        tmp_path, {"type": "placement", "demands": "big", "failures": "mode"}
    )
    rows = explorer.failures()["list"]["rows"]
    failed = next(row for row in rows if row["causes"])
    whole = next(row for row in rows if not row["causes"])
    for row, name in ((failed, "B – D"), (whole, "No failure")):
        title = f"Draw {row['draw']['number']}: {name}"
        found = explorer.failures(query=title)["list"]["rows"]
        assert [one["case"] for one in found] == [row["case"]]
    wrong = f"Draw {whole['draw']['number']}: B – D"
    assert explorer.failures(query=wrong)["list"]["rows"] == []


_REPLAY = """
units: {resolution: 1}
network:
  nodes: {s: {}, b: {}, t: {}}
  links:
    sb: {ends: [s, b], capacity: 10}
    p: {ends: [b, t], capacity: 6}
    qlink: {ends: [b, t], capacity: 4}
domains:
  amber:
    nodes: [s, b]
    links: [sb]
    forwarding: {routing: shortest_paths}
    meshes:
      uncontrolled: {demands: full-traffic, count: 1, routing: centralized_te, admission: none}
  blue: {nodes: [b, t], links: [p, qlink], transit: false, forwarding: {routing: shortest_paths}}
demands:
  traffic: {source: s, destination: t, rate: 8}
  full-traffic: {source: s, destination: t, rate: 8}
results:
  cut:
    model: {digest: 'sha256:bb7cef8995cea367ffd99c759d19ed48eeeb4ef7eb4333e0ff985fbae3d18c54'}
    case: {down: [p]}
    forwarding:
      - {node: s, domain: amber, destination: t, next_hops: [{link: sb}]}
      - {node: b, domain: amber, destination: t, hand_to: blue}
      - {node: b, domain: blue, destination: t, next_hops: [{link: qlink}]}
      - {node: t, domain: blue, destination: t, action: receive}
questions:
  controlled: {type: placement, demands: traffic, forwarding: {table: cut}}
"""


def test_a_replayed_table_says_what_is_out_of_service(tmp_path):
    # A replayed table gives the state of its network and not what led to it.
    explorer = _publish(tmp_path, yaml.safe_load(_REPLAY))
    (row,) = explorer.failures()["list"]["rows"]
    assert (row["causes"], row["draw"]) == ([], None)
    assert row["standing"] == "link p down"
    assert explorer.failure("controlled", case=row["case"])["ask"] is None
    assert explorer.failures(query="link p")["list"]["found"] == 1


# `fast` takes 1 ms, `slow` 5 ms, and `twin` is divided between 1 ms and 5 ms.
_DELAYS = """
units: {rate: Gb/s, time: ms, resolution: 1}
network:
  nodes: {A: {}, B: {}, C: {}, D: {}}
  links:
    ab: {ends: [A, B], capacity: 100, metric: 1, delay: 1}
    ac: {ends: [A, C], capacity: 100, metric: 1, delay: 5}
    ad-1: {ends: [A, D], capacity: 100, metric: 1, delay: 1}
    ad-2: {ends: [A, D], capacity: 100, metric: 1, delay: 5}
domains:
  all: {nodes: "**", forwarding: {routing: shortest_paths, admission: none}}
demands:
  fast: {source: A, destination: B, rate: 10}
  slow: {source: A, destination: C, rate: 20}
  twin: {source: A, destination: D, rate: 8}
questions:
  near:
    type: placement
    demands: "**"
    max_loss: 5
    delay_percentile: 100
    max_delay: [{demands: "**", limit: 2}, {demands: slow, limit: 6}]
"""


def test_the_limits_of_a_case_have_what_breaks_them(tmp_path):
    view = _publish(tmp_path, yaml.safe_load(_DELAYS))
    (question,) = view.failures()["questions"]
    (study,) = question["studies"]
    broken = (
        "violated: max_delay 2 ms for 100% of ** · 14 of 38 Gb/s for ** within 2 ms"
    )
    assert study["text"][0]["text"].startswith(broken)

    limits = view.failure("near", case=0)["limits"]
    loss, group, slow = limits["rows"]
    assert limits["verdict"] == "violated"
    assert (loss["text"], loss["broken"], loss["value"]["text"]) == (
        "max_loss 5 Gb/s",
        False,
        "0 Gb/s",
    )
    assert (slow["text"], slow["broken"]) == ("max_delay 6 ms for 100% of slow", False)
    assert slow["late"] == {"total": 0, "rows": []}
    # The record has the traffic in time of all demands together, not of each one.
    assert (group["text"], group["broken"]) == ("max_delay 2 ms for 100% of **", True)
    assert [group[key]["exact"] for key in ("within", "offered")] == ["14/1", "38/1"]
    assert (group["late"], group["can_find_late"]) == (None, True)
    group = view.failure("near", case=0, late=True)["limits"]["rows"][1]
    assert not group["can_find_late"]
    assert [
        (row["leaf"], row["from"], row["to"], row["offered"]["exact"], row["late"])
        for row in group["late"]["rows"]
    ] == [
        (
            ["slow", 0],
            ["A"],
            ["C"],
            "20/1",
            {"exact": "20/1", "approx": 20.0, "unit": "Gb/s"},
        ),
        (
            ["twin", 0],
            ["A"],
            ["D"],
            "8/1",
            {"exact": "4/1", "approx": 4.0, "unit": "Gb/s"},
        ),
    ]


def test_a_limit_of_the_delay_says_how_much_has_to_arrive(tmp_path):
    source = yaml.safe_load(_DELAYS)
    source["questions"]["near"]["delay_percentile"] = 30
    view = _publish(tmp_path, source)
    (question,) = view.failures()["questions"]
    said = question["studies"][0]["text"][0]["text"]
    assert said.startswith("held · 14 of 38 Gb/s for ** within 2 ms, at least 30% need")
    limits = view.failure("near", case=0)["limits"]
    _, group, _ = limits["rows"]
    assert limits["verdict"] == "held"
    assert group["text"] == "max_delay 2 ms for at least 30% of **"
    assert (group["value"]["text"], group["value"]["exact"]) == ("36.8421%", "7/19")


_CLOSE = """
units: {rate: Gb/s, resolution: 1}
network:
  nodes: {A: {}, B: {}}
  links:
    primary: {ends: [A, B], capacity: 100}
    spare: {ends: [A, B], capacity: 100}
domains:
  net: {nodes: "**", forwarding: {routing: shortest_paths, admission: none}}
demands:
  users: {source: A, destination: B, rate: 120}
failures:
  cut: {links: primary}
questions:
  tight: {type: placement, demands: users, failures: cut, max_loss_ratio: 0.16666666}
  loose: {type: placement, demands: users, failures: cut, max_loss_ratio: 0.16666669}
"""


def test_a_limit_and_the_loss_beside_it_keep_their_order(tmp_path):
    """The loss is 20 of 120, between two limits that read 16.6667% in six digits."""
    view = _publish(tmp_path, yaml.safe_load(_CLOSE))
    read = {}
    for name in ("tight", "loose"):
        (row,) = view.failure(name, case=1)["limits"]["rows"]
        assert (row["value"]["exact"], row["value"]["unit"]) == ("1/6", None)
        read[name] = row["text"], row["broken"], row["value"]["text"]
    assert read == {
        "tight": ("max_loss_ratio 16.666666%", True, "16.666667%"),
        "loose": ("max_loss_ratio 16.666669%", False, "16.666667%"),
    }
    said = {
        one["name"]: one["studies"][0]["text"] for one in view.failures()["questions"]
    }
    assert "max_loss_ratio 16.666666%" in said["tight"][0]["text"]


@pytest.mark.parametrize(
    ("bound", "limit", "text"),
    [
        ("max_loss_ratio", 0.0029296875, "0.29296875%"),
        ("max_loss", 0.0029296875, "0.0029296875 Gb/s"),
    ],
)
def test_a_loss_at_its_limit_reads_as_the_limit(tmp_path, bound, limit, text):
    """The loss is 3 of 1024 parts, and in six digits it would read above the limit."""
    source = yaml.safe_load(_CLOSE)
    source["units"]["resolution"] = 0.0009765625
    source["network"]["links"]["primary"]["capacity"] = 0.9970703125
    source["network"]["links"]["spare"]["capacity"] = 0.9970703125
    source["demands"]["users"]["rate"] = 1
    source["questions"] = {
        "equal": {
            "type": "placement",
            "demands": "users",
            "failures": "cut",
            bound: limit,
        }
    }
    (row,) = _publish(tmp_path, source).failure("equal", case=1)["limits"]["rows"]
    assert not row["broken"]
    assert (row["text"], row["value"]["text"]) == (f"{bound} {text}", text)


def test_a_kept_limit_has_the_loss_that_a_broken_one_has(tmp_path):
    """The loss is read from the record, and has to be the one that was judged."""
    source = yaml.safe_load(_CLOSE)
    limits = {"max_loss": 0, "max_loss_ratio": 0, "max_excused": 0}
    source["demands"]["gone"] = {"source": "C", "destination": "A", "rate": 7}
    source["network"]["nodes"]["C"] = {}
    source["network"]["links"]["ca"] = {"ends": ["C", "A"], "capacity": 100}
    source["network"]["links"]["primary"]["ends"] = ["C", "B"]
    source["failures"]["cut"] = {"nodes": "C"}
    source["questions"] = {
        name: {"type": "placement", "demands": "**", "failures": "cut"}
        | {bound: value + kept for bound, value in limits.items()}
        for name, kept in (("broken", 0), ("kept", 100))
    }
    view = _publish(tmp_path, source)
    broken, kept = (
        {
            row["bound"]: (row["broken"], row["value"]["exact"])
            for row in view.failure(name, case=1)["limits"]["rows"]
        }
        for name in ("broken", "kept")
    )
    assert broken == {
        "max_loss": (True, "20/1"),
        "max_loss_ratio": (True, "1/6"),
        "max_excused": (True, "7/1"),
    }
    assert kept == {name: (False, value) for name, (_, value) in broken.items()}


def test_a_case_without_limits_has_no_verdict(small):
    assert small.failure("static", case=1)["limits"] is None
    assert small.failure("growth")["limits"] is None
    assert small.failure("timed", run=0)["limits"] is None


def test_every_question_says_its_answer_in_words(small):
    said = {one["name"]: one for one in small.failures()["questions"]}
    assert all(one["text"] or one["studies"] for one in said.values())
    assert said["growth"]["text"][0]["text"].startswith("scale 1.25")


def test_lists_say_what_tells_two_of_one_kind_apart(tmp_path):
    model = yaml.safe_load(_MODEL)
    static = model["questions"]["static"]
    model["failures"] |= {
        "any-node": {"nodes": "B", "any": 1},
        "some": {"links": ["ab", "bd"], "any": 1},
    }
    model["questions"] = {
        "a-nodes": static | {"failures": "any-node"},
        "b-healthy": {"type": "placement", "demands": "**"},
        "doubled": static | {"scale": 2},
        "one": static,
        "one-again": static | {"max_loss": 0},
        "part": static | {"failures": "some"},
    }
    view = _publish(tmp_path, model).failures()
    lists = {one["question"]: one for one in view["lists"]}
    assert [one["kind"] for one in view["lists"]] == ["node", None, *["link"] * 4]
    # Only the name tells two questions about the same loss apart.
    assert lists["one"]["apart"][0] == {"label": None, "value": "one"}
    assert lists["a-nodes"]["apart"] == lists["b-healthy"]["apart"] == []

    del model["questions"]["one-again"]
    (tmp_path / "again").mkdir()
    view = _publish(tmp_path / "again", model).failures()
    assert {
        one["question"]: [(word["label"], word["value"]) for word in one["apart"]]
        for one in view["lists"]
        if one["kind"] == "link"
    } == {
        "doubled": [("Scale", "2"), ("Failures", static["failures"])],
        "one": [("Failures", static["failures"])],
        "part": [("Failures", "some")],
    }


def test_a_record_opens_with_the_first_list_of_the_file_that_lost_traffic(tmp_path):
    model = yaml.safe_load(_MODEL)
    static = model["questions"]["static"]
    model["failures"]["any-node"] = {"nodes": "B", "any": 1}
    model["questions"] = {
        "whole": {"type": "placement", "demands": "**"},
        "work": {"questions": {"idle": static | {"scale": 0.001}}},
        "small": static,
        "large": static | {"failures": "any-node", "scale": 3},
        "growth": model["questions"]["growth"],
        "again": static | {"scale": 0.001},
    }
    view = _publish(tmp_path, model).failures()
    names = ["whole", "work/idle", "small", "large", "growth", "again"]
    assert [one["name"] for one in view["questions"]] == names
    assert [one["question"] for one in view["lists"]] == [
        one for one in names if one != "growth"
    ]
    peaks = {
        one["question"]: (value := one["summary"]["peak"]["value"]) and value["approx"]
        for one in view["lists"]
    }
    assert peaks["work/idle"] == 0 < peaks["small"] < peaks["large"]
    assert view["list"]["question"] == "small"

    for name in ("small", "large"):
        del model["questions"][name]
    (tmp_path / "idle").mkdir()
    view = _publish(tmp_path / "idle", model).failures()
    assert view["list"]["question"] == "work/idle"


def test_joined_questions_stand_at_the_first_of_them_in_the_file(tmp_path):
    model = yaml.safe_load(_MODEL)
    static, timed = (model["questions"][name] for name in ("static", "timed"))
    model["questions"] = {
        "over-time": timed,
        "growth": model["questions"]["growth"],
        "middle": static | {"scale": 2},
        "after": static,
    }
    view = _publish(tmp_path, model).failures()
    assert view["tabs"] == [
        {"question": "after", "study": 0},
        {"question": "growth", "study": None},
        {"question": "middle", "study": 0},
    ]
    assert [one["question"] for one in view["lists"]] == ["after", "middle"]
    assert view["lists"][0]["time_questions"] == ["over-time"]
    # Both lost traffic, and the pair is written first.
    assert view["list"]["question"] == "after"


def test_a_record_opens_with_a_run_that_kept_only_its_lost_volume(tmp_path):
    model = yaml.safe_load(_MODEL)
    timed = model["questions"]["timed"]
    model["questions"] = {
        "idle": model["questions"]["static"] | {"scale": 0.001},
        "timed": timed,
    }
    selected = TimeSelection(recovery=True)
    view = _publish(tmp_path, model, time_outputs=selected).failures()
    peaks = {
        one["question"]: (value := one["summary"]["peak"]["value"]) and value["approx"]
        for one in view["lists"]
    }
    assert peaks == {"idle": 0, "timed": None}
    assert view["list"]["question"] == "timed"


def test_an_answer_names_the_limits_that_it_breaks(tmp_path):
    model = yaml.safe_load(_MODEL)
    static = model["questions"]["static"]
    model["questions"] = {
        "broken": static | {"max_loss": 0},
        "kept": static | {"max_loss_ratio": 1},
        "plain": static,
    }
    view = _publish(tmp_path, model).failures()
    broken = {one["name"]: one["broken"] for one in view["questions"]}
    assert broken["kept"] == broken["plain"] == []
    (line,) = broken["broken"]
    assert line["name"] is None
    assert line["text"].startswith("violated in 2 of 5 cases: max_loss 0 ")
    assert _facts(line) == [
        (None, "Violated", None),
        ("max_loss", "0/1", None),
    ]
    assert line["facts"][0]["count"] == {"count": 2, "total": 5, "kind": "cases"}
    assert line["facts"][1]["value"]["unit"] == "Gb/s"


def _facts(line):
    """The names, values and bounds that a page shows instead of a line."""

    def value(said):
        return said if not isinstance(said, dict) else said["exact"]

    return [
        (one["metric"] or one["label"], value(one["value"]), one["bound"])
        for one in line["facts"]
    ]


def test_every_line_of_an_answer_has_its_values_with_names(small):
    said = {one["name"]: one for one in small.failures()["questions"]}
    (study,) = said["static"]["studies"]
    placed, chance = study["text"]
    assert _facts(placed) == [
        ("Delivered without failures", "8/1", None),
        ("loss_healthy", "0/1", None),
        ("Largest loss", "2/1", "exact"),
        ("Delivered in this case", "6/1", None),
        ("BW@90", "3/4", None),
        ("BAC", "7/8", None),
    ]
    lost, delivered = placed["facts"][2:4]
    assert lost["share"]["exact"] == "1/4"
    assert (delivered["of"]["exact"], delivered["of"]["unit"]) == ("8/1", "Gb/s")
    assert "case 1" in placed["text"]
    assert lost["case"] == {"number": 1, "study": 0, "case": 1, "run": None}
    # What nine of ten cases deliver is a lower bound, and it stays one without the line.
    assert "at least 75.0% of it with chance 90%" in chance["text"]
    assert _facts(chance) == [
        ("loss_probability", "1/2", None),
        ("lost_volume_ratio", "1/8", None),
        ("Delivered with chance 90%", "3/4", "at_least"),
    ]
    lost, longest = said["timed"]["text"]
    assert _facts(lost) == [
        ("Largest lost volume", "58/1", "exact"),
        ("Stable in this case from", "3/1", None),
    ]
    assert _facts(longest) == [
        ("loss_time", "20/1", "exact"),
        ("Highest loss in this case", "8/1", "exact"),
    ]
    (scale,) = said["growth"]["text"]
    assert _facts(scale) == [
        ("Largest scale", "5/4", None),
        ("Bottleneck", "Not established", None),
        ("Nearest boundary", "A, out", None),
        ("Capacity", "16/1", None),
        ("Scale across the boundary", "2/1", "at_most"),
        ("Needed at scale 1.25", "10/1", None),
        ("Load at scale 1.25", "10/1", None),
    ]


def _outages(failures, outages):
    text = _MODEL.replace(
        "timed: {type: loss_over_time, demands: big, failures: one-link, horizon: 20}",
        f"timed: {{type: loss_over_time, demands: big, horizon: 20, {failures}"
        f"outages: [{outages}]}}",
    ).replace("failures:\n", 'failures:\n  cut: {links: "ab"}\n', 1)
    return yaml.safe_load(text)


def _causes_by_time(run):
    return [(step.start, len(step.causes)) for step in steps(run)]


def test_an_outage_from_the_start_is_no_cause_after_its_end():
    model = _outages("", "{failures: cut, start: 0, end: 5}, {failures: cut, start: 8}")
    (study,) = netlab.run(build_model(model), workers=1)["timed"].time_studies
    assert _causes_by_time(study.runs[0]) == [(0, 1), (5, 0), (8, 1)]


@pytest.mark.parametrize(
    ("cut", "repair", "participation"),
    [(3, None, 710), (30, None, 710), (31, None, 700), (3, 25, 220)],
)
def test_link_failure_overlapping_a_failure_of_its_endpoint(cut, repair, participation):
    model = yaml.safe_load(_MODEL)
    model["units"].update(time="ms", resolution=1)
    model["network"]["links"]["ac"]["capacity"] = 40
    model["network"]["links"]["cd"]["capacity"] = 40
    model["rules"][0]["nodes"] = ["B", "C", "D"]
    model["network"]["nodes"]["A"].update(
        detection_time=1, fib_update_time=100, local_repair=False
    )
    model["domains"]["all"]["spf_delay"] = 0
    model["demands"]["big"]["rate"] = 10
    model["failures"].update(router={"nodes": "B"}, link={"links": "bd"})
    timed = model["questions"]["timed"]
    del timed["failures"]
    line = {"failures": "link", "start": cut}
    if repair is not None:
        line["end"] = repair
    timed.update(
        horizon=200, outages=[{"failures": "router", "start": 0, "end": 30}, line]
    )

    (study,) = netlab.run(build_model(model), workers=1, **_ALL)["timed"].time_studies
    run = study.runs[-1]
    during = netlab.losses(run, by="failure", within=(3, 30))
    before_return = {row.key: row.lost.amount for row in during.rows}
    accounted = netlab.losses(run, by="failure")
    by_failure = {
        row.key: (row.lost.amount, row.alone.amount) for row in accounted.rows
    }
    if repair is None:
        assert set(before_return) == {"router"}
        assert accounted.lost.amount == run.lost.amount == 1010
        assert by_failure == {
            "router": (1010, 1010 - participation),
            "link": (participation, 0),
        }
        after = netlab.losses(run, by="failure", within=(30, 101))
        assert (
            next(row.lost.amount for row in after.rows if row.key == "link")
            == participation
        )
    else:
        # Here the routes settled before the link failed. Both active outages count.
        assert run.convergence_periods[0].settled.amount == 1
        assert before_return == {"router": 270, "link": participation}
        assert accounted.lost.amount == run.lost.amount == 310
        assert by_failure == {
            "router": (310, 310 - participation),
            "link": (participation, 0),
        }
    assert accounted.no_failure.amount == accounted.unknown.amount == 0


@pytest.mark.parametrize(
    ("outages", "end"),
    [
        ("{failures: cut, start: 0, end: 5}", 5),
        ("{failures: cut, start: 0, end: 5}, {failures: cut, start: 0, end: 8}", 8),
    ],
)
def test_a_failure_stays_a_cause_after_an_outage_with_the_same_cause(
    tmp_path, outages, end
):
    model = _outages("failures: cut, ", outages)
    path = tmp_path / "both.run.json"
    run_jobs([ModelJob("both", model, path, workers=1)])
    control, failed = read_run(path)["timed"].time_studies[0].runs
    assert control.control
    assert _causes_by_time(control) == [(0, 1), (end, 0)]
    assert _causes_by_time(failed) == [(0, 1)]
    explorer = RunExplorer(read_run(path))
    moments = [
        explorer.failure_moment("timed", run=run, at=at)["down"]["wires"]
        for run in (0, 1)
        for at in ("2", "9")
    ]
    assert [len(wires) for wires in moments] == [1, 0, 1, 1]
    # The control is no failure. The other run is one from start to end.
    (group,) = netlab.diff(path, path)["groups"]
    (timed,) = (
        answer
        for answer in group["pairs"][0]["answers"]
        if answer["question"] == "timed"
    )
    (row,) = timed["cases"]
    assert [cause["element"] for cause in row["causes"]] == [{"link": "ab"}]
