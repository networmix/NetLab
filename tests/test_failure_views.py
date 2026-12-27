"""The list of failures, one failure over time and the network at one moment."""

from pathlib import Path

import pytest
import yaml

from netlab import ModelJob, StaticSelection, TimeSelection, read_run, run_jobs
from netlab._screen_groups import FailureGroups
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
    "time_outputs": TimeSelection(delivery=True, loads=True, recovery=True),
}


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


def test_a_run_over_time_joins_the_case_with_the_same_elements_down(small):
    view = small.failures()
    (listed,) = view["lists"]
    assert (listed["question"], listed["time_question"]) == ("static", "timed")
    assert not listed["several_events"]
    assert (listed["kind"], listed["failures"]) == ("link", 4)
    assert _named(view) == [["A-B"], ["B-D"], ["A-C"], ["C-D"]]
    first, last = view["list"]["rows"][0], view["list"]["rows"][-1]
    assert (first["after"]["share"], first["during"]["share"]) == (0.25, 1)
    assert (last["after"]["share"], last["during"]["share"]) == (0, 0)
    summary = listed["summary"]
    assert summary["after"] | {"most": None} == {
        "most": None,
        "known": 4,
        "losing": 2,
        "higher": 2,
        "lower": 0,
    }
    assert summary["convergence"]["most"] == 3
    assert [one["name"] for one in view["questions"]] == ["growth", "static", "timed"]
    assert "1.25" in " ".join(view["questions"][0]["text"])


def test_a_list_can_be_searched_and_cut(small):
    found = small.failures(query="d b")["list"]
    assert (found["found"], len(found["rows"])) == (1, 1)
    cut = small.failures(limit=1)["list"]
    assert (cut["found"], len(cut["rows"]), cut["rest"]) == (4, 1, 1)
    with pytest.raises(ValueError, match="Unknown list"):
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
    assert time["volume"] == 3 * 8 + 17 * 2
    (flow,) = time["flows"]["rows"]
    # What a full link drops does not count: the demand has its route again.
    assert (flow["recovered"], flow["lasting"]) == ("3", False)
    (update,) = time["last_updates"]
    assert (update["node"], update["at"]) == ("A", "3")
    assert [step["kind"] for step in update["steps"]][-1] == "fib_update"
    run = small.failure("timed", run=time["run"])
    assert run["row"] == view["row"]
    with pytest.raises(ValueError, match="either a case or a run"):
        small.failure("static")


def _load(view, wire):
    (found,) = [one for one in view["loads"] if one["wire"][0] == wire]
    return found["directions"]


def test_the_network_before_during_and_after(small):
    case = small.failures()["list"]["rows"][1]["case"]
    leaf = small.failure("static", case=case)["time"]["flows"]["rows"][0]["leaf"]

    def at(moment):
        return small.failure_moment("static", case=case, at=moment, leaf=leaf, node="A")

    before, during, after = at("before"), at("2"), at("after")
    assert before["down"] == {"nodes": [], "wires": [], "physical": []}
    assert during["down"]["wires"] == after["down"]["wires"] == [["bd", "B", "D"]]
    assert _load(before, "ab") == [[8, 10], [0, 10]]
    assert _load(after, "ac") == [[6, 6], [0, 6]]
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


def test_arpanet_loses_a_third_before_convergence(tmp_path):
    model = yaml.safe_load((_MODELS / "arpanet.yaml").read_text())
    explorer = _publish(tmp_path, model, **_ALL)
    (row,) = explorer.failures()["list"]["rows"]
    assert row["causes"][0]["ends"] == ["BBN-2", "RAND"]
    assert round(row["during"]["share"], 3) == 0.309
    assert round(row["after"]["share"], 3) == 0.224
    assert row["settled"] == 12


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
