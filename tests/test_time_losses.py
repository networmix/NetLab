"""Loss attribution with observed time, exact boundaries and scoped traffic."""

from copy import deepcopy
from csv import DictReader
from dataclasses import replace
from fractions import Fraction
from io import StringIO
from itertools import pairwise
from json import dumps
from pathlib import Path
from random import Random

import netlab_model as nm
import pytest
import yaml

import netlab
from netlab._time_losses import time_losses
from netlab.views import RunExplorer


def _document(*, independent=False, left_rate=8):
    wires = {"a": ("A", "X"), "b": ("X", "T")}
    demands = {"new": {"source": "A", "destination": "T", "rate": 8}}
    if independent:
        wires["b"] = ("Y", "T")
        demands = {
            "old": {"source": "A", "destination": "X", "rate": left_rate},
            "new": {"source": "Y", "destination": "T", "rate": 8},
        }
    return {
        "units": {"resolution": 1, "rate": "Gb/s", "time": "s"},
        "network": {
            "nodes": {
                node: {
                    "detection_time": int(independent),
                    "fib_update_time": 0,
                    "local_repair": False,
                }
                for node in sorted({node for ends in wires.values() for node in ends})
            },
            "links": {
                name: {"ends": ends, "capacity": 10, "delay": 0}
                for name, ends in wires.items()
            },
        },
        "domains": {
            "net": {
                "nodes": "**",
                "spf_delay": 0,
                "forwarding": {"routing": "shortest_paths", "admission": "none"},
            },
        },
        "demands": demands,
        "questions": {
            "time": {
                "type": "loss_over_time",
                "demands": "**",
                "horizon": 8,
                "outages": [
                    {"failures": "a", "start": 1, "end": 5},
                    {"failures": "b", "start": 3, "end": 7},
                ],
            },
        },
        "failures": {name: {"links": name, "effect": "down"} for name in wires},
    }


def _run(tmp_path, doc, *, recovery=True):
    job = netlab.ModelJob(
        "timed",
        doc,
        tmp_path / "record.json",
        names=("time",),
        workers=1,
        time_outputs=netlab.TimeSelection(delivery=True, recovery=recovery),
    )
    netlab.run_jobs((job,))
    (study,) = netlab.read_run(job.output)["time"].time_studies
    return next(row for row in study.runs if row.events)


def _amounts(breakdown):
    return {row.key: (row.lost.amount, row.alone.amount) for row in breakdown.rows}


def test_operation_overlap_counts_full_loss_and_only_one_total(tmp_path):
    doc = _document()
    # Keep both events effective during the overlap. Rebooting X leaves b up.
    nodes, links = doc["network"]["nodes"], doc["network"]["links"]
    nodes["Y"] = dict(nodes["X"])
    links["middle"] = {**links["b"], "ends": ("X", "Y")}
    links["b"]["ends"] = ("Y", "T")
    doc["maintenance"] = {
        "reboot": {
            "select": {"nodes": "X"},
            "duration": 3,
            "phases": [{"effect": "down"}],
            "windows": [{"start": 2, "end": 8}],
        }
    }
    doc["questions"]["time"].update(
        maintenance=["reboot"], outages=[{"failures": "b", "start": 3, "end": 7}]
    )
    run = _run(tmp_path, doc)
    key = {"kind": "work", "name": "reboot", "target": {"node": "X"}}
    operations = netlab.losses(run, by="operation")
    (work,) = operations.rows
    assert work.key == key
    assert (work.lost.amount, work.alone.amount, operations.lost.amount) == (24, 8, 40)
    failure = netlab.losses(run, by="failure")
    assert _amounts(failure) == {"b": (32, 16)}
    assert (
        failure.operation.amount,
        failure.unknown.amount,
        failure.no_failure.amount,
    ) == (24, 0, 0)
    assert netlab.losses(run, by="failure", where={"operation": key}).lost.amount == 24

    explorer = RunExplorer(netlab.read_run(tmp_path / "record.json"))
    screen = explorer.time_screen(by="operation", participant=dumps(key))
    assert "operation" in screen["breakdown"]["options"]
    assert screen["breakdown"]["rows"][0]["key"] == key
    assert screen["breakdown"]["operation"]["exact"] == "24/1"

    (task,) = screen["work"]["tasks"]
    assert (task["lost"]["exact"], task["alone"]["exact"]) == ("24/1", "8/1")
    export = explorer.time_screen(by="operation", format="csv")
    assert export["filename"] == "run-works.csv"
    assert list(DictReader(StringIO(export["csv"]))) == [
        {
            "Work": "reboot",
            "Action": "work",
            "Target": "node X",
            "Campaigns": "",
            "Row": "participant",
            "Lost volume (Gb)": "24",
            "Sole cause (Gb)": "8",
            "Question": "time",
            "Time study": str(screen["study"]),
            "Run": str(screen["run"]),
            "Reducer": "sum",
            "Scope": "run",
            "From (s)": "0",
            "To (s)": "8",
            "Horizon (s)": "8",
            "Run status": "complete",
            "complete": "true",
            "reason": "",
        }
    ]
    interval = explorer.time_screen(by="operation", start="2", end="5", format="csv")
    assert interval["filename"] == "run-works-interval.csv"
    (row,) = DictReader(StringIO(interval["csv"]))
    assert (row["Scope"], row["From (s)"], row["To (s)"]) == ("interval", "2", "5")
    assert (row["Horizon (s)"], row["complete"]) == ("8", "true")
    event = explorer.failure("time", run=screen["run"], at="3")["time"]
    assert [row["event"] for row in event["events"]] == ["outage_start"]
    (ongoing,) = event["works"]
    assert ongoing["key"] == key
    assert ongoing["events"] == []
    assert (ongoing["lost"]["exact"], ongoing["alone"]["exact"]) == ("16/1", "0/1")


def test_loss_through_undrain_is_named_until_routes_return(tmp_path):
    doc = _document()
    doc["domains"]["net"].update(spf_delay=1, drain={"hard": "exclude"})
    doc["maintenance"] = {
        "check": {
            "select": {"nodes": "X"},
            "duration": 3,
            "phases": [{"drain": "hard"}],
            "windows": [{"start": 2, "end": 8}],
        }
    }
    doc["questions"]["time"].update(maintenance=["check"], outages=[])
    run = _run(tmp_path, doc)
    report = netlab.losses(run, by="operation")
    assert {
        row.key["kind"]: (row.lost.amount, row.alone.amount) for row in report.rows
    } == {
        "drain": (24, 24),
        "undrain": (8, 8),
    }
    assert (report.lost.amount, report.operation.amount, report.unknown.amount) == (
        32,
        32,
        0,
    )
    assert netlab.losses(run, by="operation", within=(6, 8)).operation.amount == 0


def test_destination_restart_loss_belongs_to_the_repair_period(tmp_path):
    doc = _document()
    network = doc["network"]
    network["nodes"] = {
        node: {"detection_time": 2, "fib_update_time": 0} for node in ("A", "B")
    }
    network["links"] = {"ab": {"ends": ["A", "B"], "capacity": 10}}
    doc["domains"]["net"]["spf_delay"] = 30
    doc["demands"] = {"to_b": {"source": "A", "destination": "B", "rate": 4}}
    doc["failures"] = {"B": {"nodes": "B", "effect": "down"}}
    doc["questions"]["time"].update(
        horizon=60, outages=[{"failures": "B", "start": 0, "end": 5}]
    )
    run = _run(tmp_path, doc)
    repaired = run.convergence_periods[-1]
    assert (repaired.start.amount, repaired.settled.amount) == (5, 35)
    assert (repaired.lost_before.amount, repaired.lost_after.amount) == (120, 0)
    loss = netlab.losses(run, by="failure")
    assert loss.lost.amount == 120
    assert loss.no_failure.amount == loss.unknown.amount == 0
    assert _amounts(loss) == {"B": (120, 120)}


def _physical_failure_document():
    doc = _document(independent=True)
    nodes, links = doc["network"]["nodes"], doc["network"]["links"]
    nodes["A"]["fib_update_time"] = 10
    nodes["M"] = {**nodes["X"], "location": "site"}
    nodes["X"]["location"] = "far"
    links["head"] = {**links["a"], "ends": ("A", "M")}
    links["a"].update(ends=("M", "X"), via="fibre")
    doc["physical"] = {
        "site": {},
        "far": {},
        "fibre": {"ends": ["site", "far"]},
        "parallel": {"ends": ["site", "far"]},
    }
    doc["domains"].update(
        wire={"links": "a", "failure": {}},
        carrier={"physical": "fibre", "failure": {}},
        router={"nodes": "M", "failure": {}},
    )
    doc["demands"]["reverse"] = {"source": "X", "destination": "A", "rate": 8}
    doc["questions"]["time"].update(
        horizon=70, outages=[{"failures": "one", "start": 10, "end": 40}]
    )
    return doc


@pytest.mark.parametrize(
    "target",
    [
        pytest.param({"links": "a"}, id="link"),
        pytest.param({"links": ["a", "b"], "any": "all"}, id="links"),
        pytest.param({"domains": "wire"}, id="link-risk-group"),
        pytest.param({"domains": "carrier"}, id="fibre-risk-group"),
        pytest.param({"physical": "fibre"}, id="fibre"),
        pytest.param({"physical": "parallel"}, id="fibre-with-some-circuits"),
        pytest.param({"links": "a", "from": "M", "effect": "drop"}, id="from-M"),
        pytest.param({"links": "a", "from": "X", "effect": "drop"}, id="from-X"),
        pytest.param({"nodes": "M"}, id="node"),
        pytest.param({"domains": "router"}, id="node-risk-group"),
        pytest.param({"physical": "site"}, id="site"),
    ],
)
def test_one_failure_accounts_for_the_whole_loss(tmp_path, target):
    doc = _physical_failure_document()
    if target.get("physical") == "parallel":
        doc["network"]["links"]["a"]["via"] = {"fibre": 1, "parallel": 1}
    doc["failures"] = {"one": {"effect": "down", **target}}
    run = _run(tmp_path, doc)

    loss = netlab.losses(run, by="failure")
    assert loss.lost.amount == run.lost.amount > 0
    assert _amounts(loss) == {"one": (run.lost.amount, run.lost.amount)}
    assert loss.no_failure.amount == loss.unknown.amount == 0
    if target in ({"physical": "site"}, {"domains": "router"}):
        recovery = netlab.losses(run, by="failure", within=(40, 70))
        assert recovery.lost.amount > 0
        assert _amounts(recovery) == {
            "one": (recovery.lost.amount, recovery.lost.amount)
        }


def test_site_covers_a_node_only_while_routes_are_rebuilding(tmp_path):
    doc = _physical_failure_document()
    doc["domains"]["net"]["spf_delay"] = 18
    doc["failures"] = {
        "one": {"physical": "site", "effect": "down"},
        "inside": {"nodes": "M", "effect": "down"},
        "settled": {"nodes": "M", "effect": "down"},
    }
    doc["questions"]["time"]["outages"] = [
        {"failures": "one", "start": 10, "end": 50},
        {"failures": "inside", "start": 12, "end": 16},
        {"failures": "settled", "start": 42, "end": 48},
    ]
    run = _run(tmp_path, doc)
    rebuilding = next(p for p in run.convergence_periods if p.start.amount == 10)
    assert 16 <= rebuilding.settled.amount <= 42
    loss = netlab.losses(run, by="failure", within=(12, 16))
    assert loss.lost.amount == 64
    assert _amounts(loss) == {"one": (64, 64)}
    loss = netlab.losses(run, by="failure", within=(42, 48))
    assert loss.lost.amount == 96
    assert _amounts(loss) == {"one": (96, 0), "settled": (96, 0)}


def test_fibre_and_its_only_link_hand_over_during_the_same_convergence(tmp_path):
    doc = _physical_failure_document()
    doc["domains"]["net"]["spf_delay"] = 35
    doc["failures"] = {
        "one": {"physical": "fibre", "effect": "down"},
        "next": {"links": "a", "effect": "down"},
    }
    doc["questions"]["time"]["outages"] = [
        {"failures": "one", "start": 10, "end": 30},
        {"failures": "next", "start": 20, "end": 50},
    ]
    run = _run(tmp_path, doc)
    rebuilding = next(p for p in run.convergence_periods if p.start.amount == 10)
    assert rebuilding.end.amount >= 40
    assert rebuilding.settled is None or rebuilding.settled.amount >= 40
    before = netlab.losses(run, by="failure", within=(20, 30))
    assert _amounts(before) == {"one": (160, 160)}
    after = netlab.losses(run, by="failure", within=(30, 40))
    assert _amounts(after) == {"next": (160, 160)}


def test_fibre_repair_keeps_its_share_beside_an_unrelated_cut(tmp_path):
    doc = _physical_failure_document()
    doc["failures"]["one"] = {"physical": "fibre", "effect": "down"}
    doc["questions"]["time"]["outages"].append({"failures": "b", "start": 40})
    run = _run(tmp_path, doc)

    during_recovery = netlab.losses(run, by="failure", within=(40, 50))
    assert during_recovery.lost.amount == 160
    assert _amounts(during_recovery) == {"one": (160, 0), "b": (160, 0)}
    settled = netlab.losses(run, by="failure", within=(50, 70))
    assert _amounts(settled) == {"b": (160, 160)}


def test_loss_while_a_bgp_decision_has_no_known_cause(tmp_path):
    doc = _document()
    doc["units"]["time"] = "ms"
    doc["network"] = {
        "nodes": {
            node: {
                "asn": 65100 if node == "O" else 65000,
                "detection_time": detection,
                "fib_update_time": 10 if node == "B" else 0,
                "local_repair": False,
                "switchover": False,
            }
            for node, detection in zip("ABCO", (20, 5, 0, 20), strict=True)
        },
        "links": {
            wire: {
                "ends": list(wire),
                "metric": metric,
                "capacity": 10**7,
                "delay": delay,
            }
            for wire, metric, delay in (
                ("AB", 2, 1),
                ("AC", 1, 1),
                ("BC", 3, 1),
                ("AO", 1, 2),
                ("BO", 1, 2),
            )
        },
    }
    doc["domains"]["net"].update(
        forwarding={
            "routing": "bgp",
            "igp": "open_r",
            "admission": "none",
            "multipath": True,
        },
        decision_delay=10,
        controller_period=100,
        controller_delay=20,
        meshes={
            "te": {
                "demands": "**",
                "routing": "centralized_te",
                "admission": "none",
                "count": 1,
            }
        },
    )
    doc["demands"] = {
        "in": {"source": "O", "destination": "A", "rate": 15120},
        "out": {"source": "A", "destination": "O", "rate": 15120},
    }
    doc["failures"] = {"restart": {"nodes": "B"}, "cut": {"links": "AC"}}
    doc["questions"]["time"].update(
        horizon=100,
        outages=[
            {"failures": "restart", "start": 0, "end": 12},
            {"failures": "cut", "start": 15, "end": 27},
        ],
    )
    run = _run(tmp_path, doc)
    loss = netlab.losses(run, by="failure", within=(12, 15))
    assert (loss.lost.amount, loss.no_failure.amount, loss.unknown.amount) == (
        22680,
        0,
        22680,
    )
    readings = []
    selected = time_losses(
        run,
        "reason",
        {"element": {"link": "AC"}},
        Fraction(0),
        (12, 27),
        reading=lambda start, end, offered, reasons: readings.append(
            (start, end, offered, reasons)
        ),
    )
    assert readings == [
        (15, 22, 30240, {"no_route": Fraction(7560)}),
        (22, 24, 30240, {}),
        (24, 27, 30240, {}),
    ]
    assert (
        selected.lost.amount,
        selected.no_failure.amount,
        selected.unknown.amount,
    ) == (
        52920,
        0,
        75600,
    )
    assert selected.unknown_bgp == selected.unknown


def test_run_screen_needs_a_measurement_for_a_part_of_a_lean_run(tmp_path):
    job = netlab.ModelJob(
        "timed",
        _document(),
        tmp_path / "lean.json",
        names=("time",),
        workers=1,
        time_outputs=netlab.TimeSelection(delivery=False, recovery=False),
    )
    netlab.run_jobs((job,))
    explorer = RunExplorer(netlab.read_run(job.output))

    assert explorer.time_screen()["lost"]["exact"] == "48/1"
    selected = explorer.time_screen(start="0", end="1")
    assert selected["lost"] is None
    assert [row["lost"] for row in selected["events"]["rows"]] == [None]


@pytest.mark.parametrize("initial_loss", [False, True])
def test_run_screen_keeps_a_start_without_events_only_when_it_has_loss(
    tmp_path, initial_loss
):
    doc = _document()
    if initial_loss:
        doc["network"]["nodes"]["Z"] = {}
        doc["demands"]["isolated"] = {"source": "A", "destination": "Z", "rate": 3}
    _run(tmp_path, doc)
    explorer = RunExplorer(netlab.read_run(tmp_path / "record.json"))
    screen = explorer.time_screen(event_order="time", at="0", limit=1)
    (first,) = screen["events"]["rows"]
    assert first["initial_loss"] is initial_loss
    if initial_loss:
        assert first["start"]["exact"] == "0/1"
        assert first["lost"]["exact"] == "3/1"
        assert first["events"] == []
    else:
        assert first["start"]["exact"] == "1/1"
        assert first["events"]
    assert screen["instant"]["at"]["exact"] == "0/1"


def test_overlapping_outages_have_exact_half_open_volumes(tmp_path):
    run = _run(tmp_path, _document())
    result = netlab.losses(run, by="failure")
    assert result.basis == "time"
    assert result.attribution == "whole_network"
    assert (result.total_weight, result.unanswered, result.loss_weight) == (8, 0, 6)
    assert result.lost == run.lost == netlab.Quantity(Fraction(48), ("Gb/s", "s"))
    assert result.offered.amount == 64
    assert (result.no_failure.amount, result.unknown.amount) == (0, 0)
    assert _amounts(result) == {"a": (32, 16), "b": (32, 16)}
    explorer = RunExplorer(netlab.read_run(tmp_path / "record.json"))
    selected = explorer.time_screen(
        participant=dumps({"link": "a"}), network_revision="new"
    )
    assert selected["lost"]["exact"] == "32/1"
    assert (
        sum(Fraction(row["lost"]["exact"]) for row in selected["events"]["rows"]) == 32
    )
    assert {
        row["key"]["link"]: (row["lost"]["exact"], row["alone"]["exact"])
        for row in selected["breakdown"]["rows"]
    } == {"a": ("32/1", "16/1"), "b": ("16/1", "0/1")}
    assert {
        row["key"]["link"]: row["volume"]["exact"]
        for row in selected["map_losses"]["element"]
    } == {"a": "32/1", "b": "16/1"}
    participant = dumps({"link": "a"})
    export = explorer.time_screen(participant=participant, format="csv")
    assert [
        (row["Failure"], row["Lost volume (Gb)"], row["Sole cause (Gb)"])
        for row in DictReader(StringIO(export["csv"]))
    ] == [("A – X", "32", "16"), ("T – X", "16", "0")]
    numbers = explorer.time_screen(participant=participant)
    assert numbers["network"] is None and numbers["map_losses"] is None
    for key in ("lost", "chart", "events", "breakdown"):
        assert numbers[key] == selected[key]
    assert explorer.time_screen(participant=participant, map_losses_only=True) == {
        "revision": selected["revision"],
        "map_losses": selected["map_losses"],
    }
    quiet = explorer.time_screen(participant=dumps({"link": "a"}), start="7", end="8")
    assert quiet["lost"]["exact"] == "0/1" and quiet["breakdown"]["rows"] == []
    assert [
        (row.loss_weight, row.alone_weight, row.present_weight, row.worst_lost.amount)
        for row in result.rows
    ] == [
        (4, 2, 4, 16),
        (4, 2, 4, 16),
    ]
    assert [tuple(bound.amount for bound in row.worst) for row in result.rows] == [
        (1, 3),
        (3, 5),
    ]
    clipped = netlab.losses(run, by="failure", within=(2, "9/2"))
    assert (clipped.total_weight, clipped.lost.amount) == (Fraction(5, 2), 20)
    assert _amounts(clipped) == {"a": (20, 8), "b": (12, 0)}
    period = netlab.losses(run, by="period", where={"period": (3, 5)}, within=(4, 6))
    (row,) = period.rows
    assert tuple(bound.amount for bound in row.key) == (3, 5)
    assert tuple(bound.amount for bound in row.worst) == (4, 5)
    assert (period.lost.amount, row.worst_lost.amount) == (8, 8)
    outside = netlab.losses(run, by="period", where={"period": (3, 5)}, within=(1, 2))
    assert outside.lost.amount == 0 and outside.rows == ()
    threshold = netlab.losses(
        run,
        by="failure",
        beyond=Fraction(1, 2),
        within=(netlab.Quantity(Fraction(6), "s"), 8),
    )
    assert (threshold.lost.amount, threshold.loss_weight, threshold.total_weight) == (
        8,
        1,
        2,
    )


def test_time_screen_uses_attributed_traffic_for_chart_and_event_totals(tmp_path):
    run = _run(tmp_path, _document())
    explorer = RunExplorer(netlab.read_run(tmp_path / "record.json"))
    whole = explorer.time_screen()
    assert whole["chart"]["volume"]["exact"] == "48/1"
    assert {
        (row["lost"]["exact"], row["alone"]["exact"])
        for row in whole["breakdown"]["rows"]
    } == {("32/1", "16/1")}
    assert len(whole["breakdown"]["rows"]) == 2
    key = next(
        row.key
        for row in netlab.losses(run, by="element").rows
        if row.key["link"] == "a"
    )
    participant = dumps(dict(key))
    selected = explorer.time_screen(participant=participant)
    assert selected["breakdown"]["participant"] == dict(key)
    assert selected["chart"]["volume"]["exact"] == "32/1"
    assert (
        sum(Fraction(row["lost"]["exact"]) for row in selected["events"]["rows"]) == 32
    )
    for row in selected["events"]["rows"]:
        assert Fraction(row["during"]["exact"]) + Fraction(
            row["after"]["exact"]
        ) == Fraction(row["lost"]["exact"])
    later = explorer.time_screen(participant=participant, start="5", end="7")
    assert later["chart"]["volume"]["exact"] == "0/1"
    # The chosen link's repair remains visible even when it loses nothing.
    (repair,) = later["events"]["rows"]
    assert repair["start"]["exact"] == "5/1" and repair["lost"]["exact"] == "0/1"
    assert explorer.time_screen(by="demand")["breakdown"]["rows"][0]["key"] == "new"


@pytest.mark.parametrize("horizon, settled", [(10, False), (14, True)])
def test_run_screen_distinguishes_a_cut_convergence_from_a_finished_one(
    tmp_path, horizon, settled
):
    doc = _document(independent=True)
    for node in doc["network"]["nodes"].values():
        node["fib_update_time"] = 2
    doc["questions"]["time"].update(
        horizon=horizon,
        outages=[{"failures": "a", "start": 1}, {"failures": "b", "start": 9}],
    )
    run = _run(tmp_path, doc)
    explorer = RunExplorer(netlab.read_run(tmp_path / "record.json"))
    assert (run.stable_from is not None) == settled

    last = run.convergence_periods[-1]
    whole = explorer.time_screen(event_order="convergence")
    row = next(row for row in whole["events"]["rows"] if row["start"]["exact"] == "9/1")
    case = explorer.failure("time", run=whole["run"], at="9")["row"]
    if settled:
        assert last.settled.amount == 12
        assert row["duration"]["exact"] == "3/1"
        assert row["after"] is not None
        assert case["settled"] == 3 and case["after"] is not None
        assert not whole["convergence_at_least"]
    else:
        assert last.settled is None
        assert last.lost_before.amount == 16 and last.lost_after is None
        assert row["during"] == row["lost"]
        assert row["peak_during"]["exact"] == "1/1"
        assert row["after"] is row["peak_after"] is row["duration"] is None
        assert case["settled"] is case["after"] is None
        assert case["during"]["share"] == 1
        assert whole["convergence_at_least"]


def test_selected_run_readings_use_the_selected_events_and_all_offered_traffic(
    tmp_path,
):
    doc = _document(independent=True)
    for index, node in enumerate(doc["network"]["nodes"].values()):
        node.update(fib_update_time=2, asn=65000 + index)
    for node in ("Y", "T"):
        doc["network"]["nodes"][node]["fib_update_time"] = 0
    doc["questions"]["time"].update(
        horizon=14,
        outages=[{"failures": "a", "start": 1}, {"failures": "b", "start": 9}],
    )
    run = _run(tmp_path, doc)
    explorer = RunExplorer(netlab.read_run(tmp_path / "record.json"))
    whole = explorer.time_screen()
    assert whole["events"]["count"] == 2
    assert whole["convergence_time"]["exact"] == "3/1"
    for by, selected, column in (
        ("element", {"link": "b"}, "Failure"),
        ("as", doc["network"]["nodes"]["Y"]["asn"], "AS"),
        ("node", "Y", "Node"),
        ("pair", ["Y", "T"], "Demand"),
    ):
        participant = dumps(selected)
        scoped = explorer.time_screen(by=by, participant=participant)
        shown = scoped["breakdown"]["rows"]
        assert any(row["key"] == selected for row in shown)
        export = explorer.time_screen(by=by, participant=participant, format="csv")
        assert [
            (
                line[column],
                Fraction(line["Lost volume (Gb)"]),
                Fraction(line["Sole cause (Gb)"]),
            )
            for line in DictReader(StringIO(export["csv"]))
        ] == [
            (
                row["label"] or str(row["key"]),
                Fraction(row["lost"]["exact"]),
                Fraction(row["alone"]["exact"]),
            )
            for row in shown
        ]
        assert scoped["events"]["count"] == scoped["events"]["convergence_periods"] == 1
        (row,) = scoped["events"]["rows"]
        assert row["start"]["exact"] == "9/1"
        assert scoped["convergence_time"]["exact"] == row["duration"]["exact"] == "1/1"
        assert Fraction(scoped["chart"]["share"]["exact"]) == Fraction(
            scoped["lost"]["exact"]
        ) / (16 * 14)

    participant = dumps({"link": "b"})
    selected = explorer.time_screen(by="element", participant=participant)
    pairs = explorer.time_screen(
        by="pair", participant_by="element", participant=participant
    )
    assert pairs["breakdown"]["participant_by"] == "element"
    assert pairs["lost"] == selected["lost"]
    assert {row["label"] for row in pairs["breakdown"]["rows"]} >= {"Y → T"}
    scope = {"by": "node", "participant_by": "element", "participant": participant}
    regrouped = explorer.time_screen(**scope)["breakdown"]["rows"]
    csv = explorer.time_screen(**scope, format="csv")["csv"]
    # Both outages stay in force after b starts, keeping losses at all four ends.
    assert {row["key"]: Fraction(row["lost"]["exact"]) for row in regrouped} == {
        node: 40 for node in ("A", "T", "X", "Y")
    }
    assert [
        (row["Node"], Fraction(row["Lost volume (Gb)"]))
        for row in DictReader(StringIO(csv))
    ] == [(row["key"], Fraction(row["lost"]["exact"])) for row in regrouped]
    assert netlab.losses(run, by="pair", where={"pair": ["Y", "T"]}).rows[0].key == (
        "Y",
        "T",
    )


def test_run_window_extends_at_convergence_and_clips_quiet_loss(tmp_path):
    doc = _document(independent=True)
    for node in doc["network"]["nodes"].values():
        node["fib_update_time"] = 2
    doc["questions"]["time"].update(
        horizon=14,
        outages=[{"failures": "a", "start": 1}, {"failures": "b", "start": 9}],
    )
    _run(tmp_path, doc)
    explorer = RunExplorer(netlab.read_run(tmp_path / "record.json"))
    moving = explorer.time_screen(start="2", end="3")
    (period,) = moving["events"]["rows"]
    assert (period["start"]["exact"], period["end"]["exact"]) == ("1/1", "4/1")
    assert period["duration"]["exact"] == "3/1"
    assert period["peak_after_reading"]["gaps"][0]["kind"] == "not_in_interval"
    quiet = explorer.time_screen(start="5", end="7")
    (period,) = quiet["events"]["rows"]
    assert (period["start"]["exact"], period["end"]["exact"]) == ("5/1", "7/1")
    assert quiet["events"]["count"] == 0
    assert quiet["lost"]["exact"] == period["lost"]["exact"] == "16/1"
    assert period["peak_during_reading"]["gaps"][0]["kind"] == "not_in_interval"


@pytest.mark.parametrize(
    "rate, expected", [(8, {"a": (8, 0), "b": (8, 0)}), (0, {"b": (8, 8)})]
)
def test_attribution_reads_the_whole_network_before_where(tmp_path, rate, expected):
    run = _run(tmp_path, _document(independent=True, left_rate=rate))
    period = next(
        period for period in run.convergence_periods if period.start.amount == 3
    )
    assert period.settled.amount == 4
    result = netlab.losses(run, by="failure", where={"demand": "new"}, within=(3, 4))
    assert result.lost.amount == 8
    assert _amounts(result) == expected
    assert _amounts(
        netlab.losses(run, by="source", where={"demand": "new"}, within=(3, 4))
    ) == {
        "Y": (8, 8),
    }


def test_absent_recovery_and_uncovered_delivery_are_explicit(tmp_path):
    run = _run(tmp_path, _document(), recovery=False)
    estimated = netlab.losses(run, by="failure")
    assert estimated.lost == run.lost
    assert estimated.unknown == run.lost and estimated.rows == ()
    with pytest.raises(ValueError, match="recovery=True"):
        netlab.losses(run, by="period")
    row = run._row
    with pytest.raises(ValueError, match="delivery=True"):
        netlab.losses(
            replace(run, _row={k: v for k, v in row.items() if k != "delivery"}),
            by="failure",
        )
    delivery = row["delivery"]
    omitted = next(
        part for part in delivery if tuple(map(Fraction, part["interval"])) == (1, 7)
    )
    incomplete = replace(
        run,
        _row={**row, "delivery": [part for part in delivery if part is not omitted]},
    )
    found = netlab.losses(incomplete, by="demand")
    assert found.unanswered == 6 and found.lost.amount == 0
    partial = replace(
        run,
        _row={
            **row,
            "run": {**row["run"], "covered": (0, 7)},
            "delivery": delivery[:-1],
        },
    )
    found = netlab.losses(partial, by="demand", within=(6, 8))
    assert (found.unanswered, found.lost.amount, found.total_weight) == (1, 8, 2)


def test_splitting_delivery_does_not_change_rows_or_the_worst_period(tmp_path):
    run = _run(tmp_path, _document())
    row = run._row
    split = []
    for part in row["delivery"]:
        start, stop = map(Fraction, part["interval"])
        middle = (start + stop) / 2
        split.extend(
            (
                {**part, "interval": (start, middle)},
                {**part, "interval": (middle, stop)},
            )
        )
    split_run = replace(run, _row={**row, "delivery": split})
    for by in ("failure", "period", "reason", "priority", "destination"):
        assert netlab.losses(split_run, by=by) == netlab.losses(run, by=by)


def _maintenance_document(*, phase, target="X", start=5, stop=20):
    doc = _document()
    doc["network"]["nodes"].update(Y={}, Q={})
    doc["network"]["links"].update(
        ay={"ends": ["A", "Y"], "metric": 2, "capacity": 10},
        yt={"ends": ["Y", "T"], "metric": 2, "capacity": 10},
    )
    for node in doc["network"]["nodes"].values():
        node.update(detection_time=2, fib_update_time=1, local_repair=False)
    doc["domains"]["net"].update(
        spf_delay=1, drain={"soft": {"metric": 100}, "hard": "exclude"}
    )
    doc["maintenance"] = {
        "m": {
            "select": {"nodes": target},
            "duration": stop - start,
            "phases": phase,
            "windows": [{"start": start, "end": stop}],
        }
    }
    doc["questions"]["time"].update(horizon=30, maintenance=["m"], outages=[])
    return doc


def test_quiet_drain_is_absent_during_later_failure_convergence(tmp_path):
    doc = _maintenance_document(phase=[{"drain": "soft"}])
    doc["failures"]["ay"] = {"links": "ay"}
    doc["network"]["links"]["a"]["capacity"] = 4
    # Keep the low-capacity path quiet until traffic needs it after the break.
    doc["network"]["links"]["a"]["metric"] = 3
    doc["questions"]["time"]["outages"] = [{"failures": "ay", "start": 10, "end": 17}]
    run = _run(tmp_path, doc)
    convergence = netlab.losses(run, by="failure", within=(10, 14))
    operations = netlab.losses(run, by="operation", within=(10, 14))
    assert convergence.lost.amount > 0
    assert _amounts(convergence) == {"ay": (convergence.lost.amount,) * 2}
    assert operations.rows == ()
    settled = netlab.losses(run, by="operation", within=(14, 17))
    assert {row.key["kind"] for row in settled.rows} == {"drain"}


@pytest.mark.parametrize("phase", [[], [{"effect": "down"}]], ids=["empty", "masked"])
def test_quiet_work_does_not_enter_unrelated_convergence(tmp_path, phase):
    doc = _maintenance_document(phase=phase, target="Q")
    doc["failures"]["Q"] = {"nodes": "Q"}
    doc["questions"]["time"]["outages"] = [
        {"failures": "Q", "start": 3, "end": 23},
        {"failures": "a", "start": 10, "end": 17},
    ]
    run = _run(tmp_path, doc)
    result = netlab.losses(run, by="failure", within=(10, 14))
    assert _amounts(result) == {"a": (32, 32)}
    assert netlab.losses(run, by="operation", within=(10, 14)).rows == ()
    if not phase:
        assert netlab.losses(run, by="operation").rows == ()


def _limited_spare():
    doc = _maintenance_document(phase=[{"effect": "down"}], start=10, stop=30)
    doc["network"]["links"]["ay"]["capacity"] = 5
    doc["failures"]["X"] = {"nodes": "X"}
    doc["failures"]["Y"] = {"nodes": "Y"}
    doc["questions"]["time"]["horizon"] = 60
    return doc


def test_masked_work_end_at_start_of_work_on_another_node(tmp_path):
    doc = _maintenance_document(phase=[{"effect": "down"}], start=15, stop=25)
    work = doc["maintenance"]["m"]
    work.update(
        select={"nodes": ["Q", "X"]},
        order=["name"],
        max_parallel=1,
        windows=[{"start": 15, "end": 50}],
    )
    doc["failures"]["Q"] = {"nodes": "Q"}
    doc["questions"]["time"].update(
        horizon=60, outages=[{"failures": "Q", "start": 5, "end": 55}]
    )
    run = _run(tmp_path, doc)
    result = netlab.losses(run, by="operation", within=(25, 29))
    (row,) = result.rows
    assert row.key == {"kind": "work", "name": "m", "target": {"node": "X"}}
    assert (result.lost.amount, row.lost.amount, row.alone.amount) == (32, 32, 32)


def test_masked_work_end_does_not_join_running_failure_convergence(tmp_path):
    doc = _maintenance_document(
        phase=[{"effect": "down"}], target="Q", start=5, stop=26
    )
    doc["maintenance"]["m2"] = {
        **doc["maintenance"]["m"],
        "duration": 40,
        "windows": [{"start": 10, "end": 50}],
    }
    doc["questions"]["time"].update(
        horizon=60,
        maintenance=["m", "m2"],
        outages=[{"failures": "a", "start": 25, "end": 40}],
    )
    run = _run(tmp_path, doc)
    result = netlab.losses(run, by="failure", within=(25, 29))
    assert result.lost.amount == 32
    assert _amounts(result) == {"a": (32, 32)}
    assert netlab.losses(run, by="operation", within=(25, 29)).rows == ()

    explorer = RunExplorer(netlab.read_run(tmp_path / "record.json"))
    screen = explorer.time_screen(by="operation", start="25", end="29")
    assert screen["lost"]["exact"] == "32/1"
    assert not screen["breakdown"]["rows"]
    ended = next(row for row in screen["work"]["tasks"] if row["plan"] == "m")
    assert (ended["lost"]["exact"], ended["alone"]["exact"]) == ("0/1", "0/1")
    event = explorer.failure("time", run=screen["run"], at="26")["time"]
    (work,) = event["works"]
    assert event["volume"]["value"]["exact"] == "32/1"
    assert work["key"] == {"kind": "work", "name": "m", "target": {"node": "Q"}}
    assert work["events"] == [{"at": "26", "kind": "task_end"}]
    assert (work["lost"]["exact"], work["alone"]["exact"]) == (
        "0/1",
        "0/1",
    )


def test_masked_repair_does_not_join_running_failure_convergence(tmp_path):
    doc = _maintenance_document(phase=[])
    doc.pop("maintenance")
    doc["failures"].update(Q={"nodes": "Q"}, Q2={"nodes": "Q"})
    question = doc["questions"]["time"]
    question.pop("maintenance")
    question.update(
        horizon=60,
        outages=[
            {"failures": "Q", "start": 5, "end": 26},
            {"failures": "Q2", "start": 10, "end": 50},
            {"failures": "a", "start": 25, "end": 40},
        ],
    )
    run = _run(tmp_path, doc)
    result = netlab.losses(run, by="failure", within=(25, 29))
    assert result.lost.amount == 32
    assert _amounts(result) == {"a": (32, 32)}


def test_failure_handoff_does_not_credit_a_repair_at_an_unrelated_cut(tmp_path):
    doc = _document(independent=True)
    doc["failures"]["a2"] = doc["failures"]["a"].copy()
    doc["questions"]["time"]["outages"] = [
        {"failures": "a", "start": 1, "end": 5},
        {"failures": "a2", "start": 3, "end": 7},
        {"failures": "b", "start": 5, "end": 7},
    ]
    run = _run(tmp_path, doc)

    breakdown = netlab.losses(run, by="failure", within=(5, 7))
    assert breakdown.lost.amount == 32
    assert _amounts(breakdown) == {"a2": (32, 0), "b": (32, 0)}


def test_link_failing_with_its_destination_acts_when_the_destination_returns(tmp_path):
    doc = _document()
    doc["failures"]["tail"] = {"nodes": "T", "effect": "down"}
    doc["questions"]["time"]["outages"] = [
        {"failures": "tail", "start": 1, "end": 4},
        {"failures": "b", "start": 1, "end": 7},
    ]
    run = _run(tmp_path, doc)

    released = netlab.losses(run, by="failure", within=(4, 7))
    assert released.lost.amount == 24
    assert _amounts(released)["b"][0] == 24


def test_link_failure_handoff_keeps_its_share_while_an_endpoint_is_down(tmp_path):
    doc = _document()
    doc["failures"]["node"] = {"nodes": "X", "effect": "down"}
    doc["questions"]["time"]["outages"] = [
        {"failures": "a", "start": 0, "end": 7},
        {"failures": "node", "start": 2, "end": 6},
    ]
    split = deepcopy(doc)
    split["failures"]["a2"] = split["failures"]["a"].copy()
    outages = split["questions"]["time"]["outages"]
    outages[0]["end"] = 4
    outages.append({"failures": "a2", "start": 3, "end": 7})
    long = netlab.losses(_run(tmp_path, doc), by="failure", within=(4, 6))
    split_path = tmp_path / "split"
    split_path.mkdir()
    divided = netlab.losses(_run(split_path, split), by="failure", within=(4, 6))

    assert (long.lost.amount, divided.lost.amount) == (16, 16)
    assert _amounts(long) == {"a": (16, 0), "node": (16, 0)}
    assert _amounts(divided) == {"a2": (16, 0), "node": (16, 0)}


def test_site_outage_chain_keeps_its_loss_through_an_outage_of_its_only_node(tmp_path):
    doc = _document()
    doc["units"]["time"] = "ms"
    doc["physical"] = {"site": {}}
    doc["network"] = {
        "nodes": {
            node: {
                "detection_time": 1,
                "fib_update_time": 100,
                "local_repair": False,
                "switchover": False,
                **({"location": "site"} if node == "X" else {}),
            }
            for node in ("A", "X", "Y", "T")
        },
        "links": {
            name: {"ends": tuple(name), "capacity": 40, "metric": metric, "delay": 0}
            for name, metric in (("AX", 1), ("XT", 1), ("AY", 3), ("YT", 3))
        },
    }
    doc["domains"]["net"].update(
        controller_period=20,
        controller_delay=2,
        meshes={
            "te": {
                "demands": "**",
                "count": 1,
                "routing": "centralized_te",
                "admission": "none",
            }
        },
    )
    doc["demands"]["new"]["rate"] = 10
    doc["failures"] = {
        "site": {"physical": "site", "effect": "down"},
        "node": {"nodes": "X", "effect": "down"},
    }
    doc["questions"]["time"].update(
        horizon=200,
        controller_phase=20,
        outages=[
            {"failures": "site", "start": 0, "end": 60},
            {"failures": "node", "start": 10, "end": 90},
        ],
    )
    split = deepcopy(doc)
    split["failures"]["site-again"] = split["failures"]["site"].copy()
    outages = split["questions"]["time"]["outages"]
    outages[0]["end"] = 30
    outages.append({"failures": "site-again", "start": 20, "end": 60})
    split_path = tmp_path / "split"
    split_path.mkdir()
    long = _run(tmp_path, doc)
    divided = _run(split_path, split)

    assert long.lost.amount == divided.lost.amount == 1010
    assert _amounts(netlab.losses(long, by="failure")) == {
        "site": (600, 600),
        "node": (410, 410),
    }
    assert _amounts(netlab.losses(divided, by="failure")) == {
        "site": (300, 300),
        "site-again": (300, 300),
        "node": (410, 410),
    }

    # Grouping by element counts each segment of the site outage only once.
    for window in (None, *pairwise((0, 10, 20, 30, 60, 90, 101, 200))):
        whole, parts = (
            netlab.losses(run, by="element", within=window) for run in (long, divided)
        )
        assert whole == parts


@pytest.mark.parametrize("section, target", [("nodes", "X"), ("links", "a")])
@pytest.mark.parametrize(
    "cover, failure_end", [("work", 20), ("work", 15), ("outage", 20)]
)
def test_failure_enters_when_the_same_element_is_released(
    tmp_path, section, target, cover, failure_end
):
    doc = _maintenance_document(phase=[{"effect": "down"}], start=5, stop=15)
    doc["maintenance"]["m"]["select"] = {section: target}
    del doc["network"]["links"]["ay"], doc["network"]["links"]["yt"]
    doc["failures"]["later"] = {section: target, "effect": "down"}
    question = doc["questions"]["time"]
    if cover == "outage":
        doc.pop("maintenance")
        question.pop("maintenance")
        doc["failures"]["earlier"] = doc["failures"]["later"].copy()
        question["outages"].append({"failures": "earlier", "start": 5, "end": 15})
    question["outages"].append({"failures": "later", "start": 10, "end": failure_end})
    run = _run(tmp_path, doc)

    covered = netlab.losses(run, by="failure", within=(10, 15))
    assert covered.lost.amount == 40
    assert _amounts(covered) == {
        **({"earlier": (40, 0)} if cover == "outage" else {}),
        "later": (40, 0),
    }
    released = netlab.losses(run, by="failure", within=(15, 20))
    if failure_end == 20:
        assert _amounts(released) == {"later": (40, 40)}
    else:
        assert "later" not in _amounts(released)


@pytest.mark.parametrize("first", ["work", "outage", "same_batch"])
def test_overlapping_work_keeps_its_phase_in_force(tmp_path, first):
    doc = _limited_spare()
    work = doc["maintenance"]["m"]
    question = doc["questions"]["time"]
    if first == "same_batch":
        doc["maintenance"]["m2"] = work.copy()
    else:
        doc["maintenance"]["m2"] = {
            **work,
            "duration": 30,
            "windows": [{"start": 20, "end": 50}],
        }
    if first == "outage":
        del doc["maintenance"]["m"]
        question["outages"] = [{"failures": "X", "start": 10, "end": 30}]
    question["maintenance"] = list(doc["maintenance"])
    run = _run(tmp_path, doc)
    result = netlab.losses(run, by="operation")
    assert result.lost.amount == (86 if first == "same_batch" else 146)
    assert result.no_failure.amount == 0
    assert {row.key["name"]: row.lost.amount for row in result.rows}["m2"] == (
        86 if first == "same_batch" else 96
    )
    (period,) = [p for p in run.convergence_periods if p.start.amount == 10]
    assert period.settled.amount > 10


def test_no_failure_excludes_loss_with_a_phase_or_outage_in_force():
    losses_with_cause = 0
    for seed in range(80):
        rng = Random(seed)
        doc = _limited_spare()
        targets = ("X", "Y", "a", "b", "ay")
        works = {}
        for index in range(rng.randint(1, 3)):
            start = rng.choice((5, 10, 20))
            duration = rng.choice((10, 15, 25))
            target = rng.choice(targets)
            works[f"m{index}"] = {
                "select": {"nodes" if target in ("X", "Y") else "links": target},
                "duration": duration,
                "phases": [rng.choice(({"effect": "down"}, {"drain": "hard"}))],
                "windows": [{"start": start, "end": start + duration}],
            }
        doc["maintenance"] = works
        question = doc["questions"]["time"]
        question["maintenance"] = list(works)
        if rng.choice((False, True)):
            start = rng.choice((5, 12, 20))
            question["outages"] = [
                {
                    "failures": rng.choice(("X", "Y", "a", "b")),
                    "start": start,
                    "end": start + rng.choice((10, 15, 25)),
                }
            ]
        outcome = netlab.run(
            nm.build_model(doc),
            workers=1,
            time_outputs=netlab.TimeSelection(delivery=True, recovery=True),
        )["time"]
        assert outcome.status == "answered", (seed, outcome.issues)
        (study,) = outcome.time_studies
        (run,) = [row for row in study.runs if row.events]

        # All generated tasks have one phase. Their recorded starts and ends
        # determine the union of active windows independently of attribution.
        changes = {}
        signs = {
            "task_start": 1,
            "task_end": -1,
            "outage_start": 1,
            "outage_end": -1,
        }
        for event in run.events:
            if event["kind"] in signs:
                at = event["instant"].amount
                changes[at] = changes.get(at, 0) + signs[event["kind"]]
        assert changes and sum(changes.values()) == 0, seed
        active = 0
        for start, stop in pairwise(sorted(changes)):
            active += changes[start]
            assert active >= 0, (seed, start)
            if active:
                result = netlab.losses(run, by="operation", within=(start, stop))
                assert result.no_failure.amount == 0, (seed, start, stop)
                losses_with_cause += bool(result.lost.amount)
    assert losses_with_cause >= 80


def test_lost_tail_without_operation_trace_is_unknown(tmp_path):
    doc = _maintenance_document(phase=[{"drain": "hard"}], start=10)
    doc["demands"]["new"]["destination"] = "X"
    run = _run(tmp_path, doc, recovery=False)
    result = netlab.losses(run, by="operation", within=(20, 22))
    assert (result.lost.amount, result.unknown.amount, result.no_failure.amount) == (
        16,
        16,
        0,
    )
    explorer = RunExplorer(netlab.read_run(tmp_path / "record.json"))
    assert explorer.failure("time", at="20")["time"]["work_unknown"]["exact"] == "16/1"


def test_ambiguous_simultaneous_return_has_no_sole_participant(tmp_path):
    doc = _maintenance_document(phase=[{"effect": "down"}], start=10)
    doc["demands"]["new"]["destination"] = "X"
    doc["network"]["links"].pop("b")
    doc["failures"].pop("b")
    doc["questions"]["time"]["outages"] = [{"failures": "a", "start": 15, "end": 20}]
    run = _run(tmp_path, doc)
    operations = netlab.losses(run, by="operation", within=(20, 22))
    failures = netlab.losses(run, by="failure", within=(20, 22))
    assert failures.lost.amount == failures.unknown.amount == 16
    assert failures.no_failure.amount == 0
    assert all(row.alone.amount == 0 for row in failures.rows)
    (work,) = operations.rows
    assert (work.key["name"], work.lost.amount, work.alone.amount) == ("m", 16, 0)


def test_unknown_routes_in_a_legacy_operation_trace(tmp_path):
    doc = _maintenance_document(phase=[{"drain": "hard"}], start=10)
    doc["demands"]["new"]["destination"] = "X"
    run = _run(tmp_path, doc)
    row = run._row
    recovery = row["recovery"]
    legacy = replace(
        run,
        _row={
            **row,
            "events": [
                {
                    field: value
                    for field, value in event.items()
                    if field != "work_effect"
                }
                for event in row["events"]
            ],
            "recovery": {
                **recovery,
                "changes": [
                    {
                        **{k: v for k, v in change.items() if k != "event"},
                        "cause": "unknown",
                    }
                    if Fraction(change["instant"]) >= 20
                    else change
                    for change in recovery["changes"]
                ],
            },
        },
    )
    tail = netlab.losses(legacy, by="operation", within=(20, 22))
    assert tail.lost.amount == tail.unknown.amount == 16
    assert tail.no_failure.amount == 0
    assert all(row.alone.amount == 0 for row in tail.rows)


def test_campaign_is_a_field_on_the_operation_row(tmp_path):
    source = Path(__file__).parent / "data/models/release.yaml"
    doc = yaml.safe_load(source.read_text())
    doc["questions"]["time"] = doc["questions"].pop("timed")
    run = _run(tmp_path, doc)
    rows = netlab.losses(run, by="operation").rows
    assert rows
    assert {row.key["campaign"] for row in rows} == {"release"}
    assert "undo" in {row.key["name"] for row in rows}
    explorer = RunExplorer(netlab.read_run(tmp_path / "record.json"))
    screen = explorer.time_screen(by="operation", participant=dumps(dict(rows[0].key)))
    assert screen["breakdown"]["rows"][0]["key"]["campaign"] == "release"
