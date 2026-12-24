"""Campaigns that give links another capacity, as a gate and the Case screen read it."""

from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace

import netlab_model as nm
import pytest
import yaml

import netlab
from netlab._screen_case import _interval_readings
from netlab._view_moment import steps
from netlab.results import TimeSelection
from netlab.simulation import _make_gate, _state_key
from netlab.views import RunExplorer


def test_a_gate_tells_apart_states_with_other_capacities():
    # The work is over in both, so the capacity is all that differs.
    empty = {"causes": (), "tasks": (), "reactions": ()}
    keys = {
        _state_key(SimpleNamespace(**empty, capacities=capacities))
        for capacities in ((), ((3, 20),), ((3, 40),), ((4, 20),))
    }
    assert len(keys) == 4


PORTS = """
units: {time: s, rate: Gb/s, resolution: 1}
network:
  nodes: {a: {}, b: {}}
  links:
    x: {ends: [a, b], capacity: 10}
    y: {ends: [a, b], capacity: 10}
rules: [{nodes: '**', set: {detection_time: 0, fib_update_time: 0}}]
domains:
  net:
    nodes: '**'
    spf_delay: 0
    forwarding: {routing: shortest_paths, admission: none}
demands: {d: {source: a, destination: b, rate: 12}}
maintenance:
  swap: {duration: 4, phases: [{effect: down}], max_parallel: 1, gate: [safe]}
campaigns:
  up:
    select: {links: [x, y]}
    set: {capacity: 20}
    start: 0
    stages: [{first: 100%, order: [name]}]
    via: [swap]
questions:
  safe: {questions: {fits: {type: placement, demands: d, max_loss: 0}}}
  timed: {type: loss_over_time, demands: d, horizon: 100, campaigns: [up]}
"""


def test_a_gate_asks_again_when_a_link_has_another_capacity():
    """With x down, y must carry all 12: it loses 2 with a capacity of 10."""
    GateRequest = pytest.importorskip("netlab_sim.frontend").GateRequest
    model = nm.build_model(yaml.safe_load(PORTS))
    timed = nm.ask(model, "timed")
    (plan,) = timed.time.maintenance
    task = next(task for task in plan.tasks if task.identity[2] == "x")
    rows = {name: int(model.links.rows((name,))[0]) for name in "xy"}
    gate = _make_gate(timed, {}, answers={}, results=None, workers=1)

    def lost(amount):
        case = nm.TimeCaseResolver(model).resolve(
            (), tasks=((task, 0),), capacities=((rows["y"], amount),)
        )
        at = Fraction(0)
        found = gate(GateRequest(plan.gate, at, case, (), task, ((at, case),)))
        return [v["value"] for check in found for v in check["violations"]]

    assert [lost(amount) for amount in (10, 20, 10)] == [[2], [], [2]]


def _run(doc):
    pytest.importorskip("netlab_sim.frontend")
    selection = TimeSelection(loads=True)
    result = netlab.run(
        nm.build_model(doc), names="timed", workers=1, time_outputs=selection
    )
    question = result["timed"]
    assert question.status == "answered", question.reason
    (run,) = question.time_studies[0].runs
    return result, run


def _shown(result, run, start, stop):
    """The readings that the Case screen has for an interval, of each link from `a`."""
    span = Fraction(start), Fraction(stop)
    found = _interval_readings(result.model, result["timed"].q, run, *span)
    return {
        link: tuple(None if amount is None else int(amount) for amount in reading)
        for (link, sender, _), reading in found.items()
        if sender == "a"
    }


@pytest.fixture(scope="module")
def swapped():
    """With 15 on y, x can go at once. Then y can go only because x now has 20."""
    doc = yaml.safe_load(PORTS)
    doc["network"]["links"]["y"]["capacity"] = 15
    return _run(doc)


def test_work_goes_on_with_the_capacity_that_earlier_work_gave(swapped):
    _, run = swapped
    assert run.lost.amount == 0
    assert [
        (event["instant"].amount, event["kind"], event["element"]["task"][2])
        for event in run.events
        if event["kind"] in ("task_start", "task_end")
    ] == [
        (0, "task_start", "x"),
        (4, "task_end", "x"),
        (4, "task_start", "y"),
        (8, "task_end", "y"),
    ]


def test_a_step_has_the_capacities_of_finished_work(swapped):
    _, run = swapped
    assert [
        (step.start, {link["link"]: amount for link, amount in step.capacities})
        for step in steps(run)
    ] == [(0, {"x": 10, "y": 15}), (4, {"x": 20, "y": 15}), (8, {"x": 20, "y": 20})]


def test_the_screen_gives_the_configured_capacity_of_the_moment(swapped):
    """Load, open, physical and configured capacity. The 12 split evenly over two."""
    assert _shown(*swapped, 0, 4) == {"x": (0, 0, 0, 10), "y": (12, 15, 15, 15)}
    assert _shown(*swapped, 4, 8) == {"x": (12, 20, 20, 20), "y": (0, 0, 0, 15)}
    assert _shown(*swapped, 8, 100) == {"x": (6, 20, 20, 20), "y": (6, 20, 20, 20)}


def test_half_of_a_replaced_link_stays_open_in_coarse_units():
    """Half of 16 is one unit of 8. Half of the 8 in the model would be none."""
    doc = yaml.safe_load(PORTS)
    doc["units"]["resolution"] = 8
    doc["demands"]["d"]["rate"] = 8
    doc["physical"] = {
        "A": {},
        "B": {},
        **{name: {"ends": ["A", "B"], "length": 0} for name in ("one", "two")},
    }
    network = doc["network"]
    network["nodes"] = {"a": {"location": "A"}, "b": {"location": "B"}}
    network["links"]["x"].update(capacity=8, via={"one": 1, "two": 1})
    network["links"]["y"]["capacity"] = 8
    doc["domains"]["net"]["drain"] = {"hard": "exclude"}
    doc["campaigns"]["up"].update(select={"links": "x"}, set={"capacity": 16})
    del doc["maintenance"]["swap"]["gate"]
    doc["maintenance"]["close"] = {
        "select": {"links": "y"},
        "duration": 30,
        "phases": [{"drain": "hard"}],
    }
    doc["failures"] = {"cut": {"physical": "two"}}
    doc["questions"]["timed"].update(
        maintenance=["close"],
        outages=[{"failures": "cut", "start": 20, "end": 30}],
    )
    assert _shown(*_run(doc), 20, 30) == {"x": (8, 8, 8, 16), "y": (0, 0, 8, None)}


def test_every_text_of_the_map_has_the_capacity_of_the_moment(tmp_path):
    """One link between two cities gets 32 for 8 at 2 s, and is cut at 10 s."""
    doc = yaml.safe_load(PORTS)
    doc["physical"] = {
        "A": {"attrs": {"lat": 40, "lon": -74}},
        "B": {"attrs": {"lat": 48, "lon": -122}},
    }
    network = doc["network"]
    network["nodes"] = {"a": {"location": "A"}, "b": {"location": "B"}}
    network["links"] = {"x": {"ends": ["a", "b"], "capacity": 8}}
    doc["maintenance"]["swap"] = {"duration": 2, "phases": []}
    doc["campaigns"]["up"].update(select={"links": "x"}, set={"capacity": 32})
    doc["failures"] = {"cut": {"links": "x"}}
    doc["questions"]["timed"].update(
        horizon=20, outages=[{"failures": "cut", "start": 10}]
    )
    selection = TimeSelection(delivery=True, loads=True)
    path = tmp_path / "ports.run.json"
    job = netlab.ModelJob("ports", doc, path, workers=1, names=("timed",))
    result = netlab.run_jobs((replace(job, time_outputs=selection),))["ports"]
    assert result.status == "completed", result.issues
    explorer = RunExplorer(netlab.read_run(path))

    def shown(instant):
        view = explorer.sites_at("timed", 0, 0, Fraction(instant))
        (route,) = view["map"]["routes"]
        through = {"kind": "node", "id": "a"}
        links = explorer.objects_at("timed", 0, 0, Fraction(instant), through=through)
        down = [item["down"] for item in view["routes"]]
        capacity = view["route_capacities"].get(0, route["capacity"])
        return capacity, links["through"]["capacity"], down

    assert [shown(at) for at in (0, 2, 10)] == [
        (8, 8, []),
        (32, 32, []),
        (32, 32, [32]),
    ]
