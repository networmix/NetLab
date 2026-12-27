"""Addresses, removal and forwarding evidence on the checked-record path."""

import json
from dataclasses import replace
from fractions import Fraction

import pytest

from netlab import (
    Fullest,
    ModelJob,
    Quantity,
    RecoveryPath,
    StaticSelection,
    TimeSelection,
    read_run,
    run_jobs,
)
from netlab.artifacts import fingerprint
from netlab.run_record import _content_digest


def _network():
    return {
        "units": {"time": "s", "resolution": 1},
        "network": {
            "nodes": {
                node: {"detection_time": 0, "fib_update_time": 0} for node in "ABT"
            },
            "links": {
                name: {"ends": list(name), "capacity": 10, "metric": 1}
                for name in ("AB", "AT", "BT")
            },
        },
        "domains": {
            "net": {
                "nodes": "**",
                "spf_delay": 0,
                "forwarding": {"routing": "shortest_paths", "admission": "none"},
            }
        },
        "demands": {"d": {"source": "A", "destination": "T", "rate": 4}},
        "failures": {
            "cut": {"links": "BT", "effect": "down"},
            "cable": {"links": "BT", "effect": "down"},
        },
        "questions": {
            "placed": {"type": "placement", "demands": "d", "failures": "cut"},
            "another": {"type": "placement", "demands": "d", "failures": "cable"},
            "timed": {
                "type": "loss_over_time",
                "demands": "d",
                "horizon": 4,
                "outages": [{"failures": "cut", "start": 1, "end": 3}],
            },
        },
    }


def _publish(tmp_path, model, name="record"):
    path = tmp_path / f"{name}.run.json"
    job = ModelJob(
        name,
        model,
        path,
        workers=1,
        outputs=StaticSelection(loads=True),
        time_outputs=TimeSelection(delivery=True, recovery=True)
        if "timed" in model["questions"]
        else None,
    )
    run_jobs((job,))
    return path, read_run(path)


def test_case_refs_and_removal_across_two_causes(tmp_path):
    _, run = _publish(tmp_path, _network())
    _, other = _publish(tmp_path, _network(), "other")
    healthy, cut = run["placed"].cases
    _, cable = run["another"].cases
    timed = run["timed"].time_studies[0].runs[0]
    for row in (healthy, cut, cable, timed):
        assert row.ref is not None
        assert run.case(row.ref) is row
        with pytest.raises(ValueError, match="another record revision"):
            other.case(row.ref)
    with pytest.raises(ValueError, match="was not found"):
        run.case(replace(cut.ref, state=("different",)))
    assert cut.causes == (
        {"failure": "cut", "effect": "down", "element": {"link": "BT"}},
    )
    assert cable.causes[0]["failure"] == "cable"
    assert cut.removed == cable.removed != healthy.removed
    assert cut.removed.down.links == (("BT",),)
    assert healthy.fullest == Fullest(
        ("AT", "A", None), Quantity(4, "Gb/s"), Quantity(10, "Gb/s"), Fraction(2, 5)
    )
    assert run.loads_of(run.case(healthy.ref)) == healthy.loads


@pytest.mark.parametrize("effect", ["down", "drop"])
@pytest.mark.parametrize(("capacity", "reason"), [(10, "failed"), (0, "closed")])
def test_fullest_of_a_case_with_zero_capacity(tmp_path, capacity, reason, effect):
    model = _network()
    model["network"]["links"] = {"AT": {"ends": ["A", "T"], "capacity": capacity}}
    model["failures"] = {"cut": {"links": "AT", "effect": effect}}
    model["questions"] = {"placed": model["questions"]["placed"]}
    _, run = _publish(tmp_path, model)
    _, failed = run["placed"].cases
    peak = failed.fullest
    assert peak.direction == ("AT", "A", None)
    assert (peak.capacity.amount, peak.load.amount, peak.share, peak.reason) == (
        0,
        0,
        None,
        reason,
    )


def test_walk_distinguishes_loop_blackhole_and_withdrawal(tmp_path):
    path, _ = _publish(tmp_path, _network())
    record = json.loads(path.read_text())
    outcome = next(row for row in record["questions"] if row["name"] == "timed")
    document = outcome["observation"]["document"]
    row = document["answers"][0]["result"]["studies"][0]["runs"][0]

    def route(node, *hops):
        return {
            "node": node,
            "routes": [
                {
                    "destination": "T",
                    "next_hops": [
                        {"link": link, "weight": weight} for link, weight in hops
                    ],
                }
            ],
        }

    row["recovery"] = {
        "initial": [
            route("A", ("AB", 1), ("AT", 3)),
            route("B", ("AB", 1)),
            {
                "node": "T",
                "routes": [{"destination": "T", "protocol": "local", "next_hops": []}],
            },
        ],
        "changes": [
            {"instant": 1, "event": 0, **route("B", ("BT", 1))},
            {"instant": 3, "cause": "unknown", **route("B")},
        ],
        "steps": [],
    }
    outcome["expected"]["answer_sha256"] = fingerprint(document)
    record["content_sha256"] = _content_digest(record)
    path.write_text(json.dumps(record))
    timed = read_run(path)["timed"].time_studies[0].runs[0]
    recovery = timed.recovery
    (leaf,) = timed.leaves
    for instant, indirect in (
        (0, RecoveryPath(("A", "B", "A"), ("AB", "AB"), Fraction(1, 4), "loop")),
        (1, RecoveryPath(("A", "B"), ("AB", "BT"), Fraction(1, 4), "blackhole")),
        (3, RecoveryPath(("A", "B"), ("AB",), Fraction(1, 4), "no_route")),
    ):
        assert set(recovery.walk(leaf, Quantity(instant, "s"))) == {
            indirect,
            RecoveryPath(("A", "T"), ("AT",), Fraction(3, 4), "delivered"),
        }
    with pytest.raises(ValueError, match="must lie in"):
        recovery.walk(leaf, Quantity(4, "s"))


@pytest.mark.parametrize("mesh", [None, "net/te"])
def test_walk_requires_an_installed_local_route_after_restart(tmp_path, mesh):
    model = _network()
    model["network"]["nodes"] = {
        node: {"detection_time": 2, "fib_update_time": 0} for node in "AT"
    }
    model["network"]["links"] = {"AT": model["network"]["links"]["AT"]}
    model["network"]["links"]["AT"]["delay"] = 1
    model["domains"]["net"]["spf_delay"] = 30
    if mesh is not None:
        for node in model["network"]["nodes"].values():
            node.update(local_repair=False, switchover=False)
        model["domains"]["net"].update(
            controller_period=100,
            controller_delay=2,
            meshes={
                "te": {
                    "demands": "d",
                    "routing": "centralized_te",
                    "admission": "none",
                    "count": 1,
                }
            },
        )
    model["failures"] = {"restart": {"nodes": "T", "effect": "down"}}
    timed = model["questions"]["timed"]
    timed.update(horizon=60, outages=[{"failures": "restart", "start": 0, "end": 5}])
    model["questions"] = {"timed": timed}
    _, run = _publish(tmp_path, model)
    timed = run["timed"].time_studies[0].runs[0]
    recovery = timed.recovery
    assert recovery is not None
    (leaf,) = timed.leaves
    for instant, outcome in (
        (4, "blackhole"),
        (5, "no_route"),
        (34, "no_route"),
        (35, "delivered"),
    ):
        assert {
            path.outcome for path in recovery.walk(leaf, Quantity(instant, "s"))
        } == {outcome}
    while_restarting = recovery.table("T", Quantity(5, "s"), mesh=mesh).get("T")
    assert while_restarting is None or not while_restarting.decapsulates
    recovered = recovery.table("T", Quantity(35, "s"), mesh=mesh)["T"]
    assert recovered.protocol == "local"
    assert recovered.decapsulates == (mesh is not None)
    after_repair = timed.convergence_periods[-1]
    assert (after_repair.start.amount, after_repair.settled.amount) == (5, 35)


@pytest.mark.parametrize("multipath", (False, True))
def test_walk_records_unusable_mesh_branches(tmp_path, multipath):
    model = _network()
    model["units"]["time"] = "ms"
    nodes, wires = (
        ("ABCO", ("AB", "BC", "AO", "CO")) if multipath else ("DAB", ("DA", "AB"))
    )
    model["network"] = {
        "nodes": {
            node: {
                "detection_time": 0 if node == "D" else 20,
                "fib_update_time": 0,
                "local_repair": False,
                "switchover": False,
                **({"asn": 65100 if node == "O" else 65000} if multipath else {}),
            }
            for node in nodes
        },
        "links": {
            name: {"ends": list(name), "delay": 1, "metric": 1, "capacity": 1000}
            for name in wires
        },
    }
    domain = model["domains"]["net"]
    domain.update(
        spf_delay=10,
        controller_period=100,
        controller_delay=20,
        meshes={
            "te": {
                "demands": "d",
                "routing": "centralized_te",
                "admission": "none",
                "count": 1,
            }
        },
    )
    if multipath:
        domain.update(
            decision_delay=10,
            forwarding={
                "routing": "bgp",
                "igp": "open_r",
                "admission": "none",
                "multipath": True,
            },
        )
    source, target = ("B", "O") if multipath else ("D", "B")
    model["demands"] = {"d": {"source": source, "destination": target, "rate": 100}}
    model["failures"] = {"restart": {"nodes": "C" if multipath else "A"}}
    timed = model["questions"]["timed"]
    timed.update(
        horizon=600,
        outages=[{"failures": "restart", "start": 0, "end": 400 if multipath else 12}],
    )
    model["questions"] = {"timed": timed}
    _, record = _publish(tmp_path, model)
    (run,) = record["timed"].time_studies[0].runs
    at = Quantity(150 if multipath else 15, "ms")
    (leaf,) = run.leaves
    missing = Fraction(1, 2) if multipath else Fraction(1)
    row = next(
        row
        for row in run.delivery
        if row.interval[0].amount <= at.amount < row.interval[1].amount
    )
    assert row.loss["no_route"].amount == missing * row.offered.amount
    paths = run.recovery.walk(leaf, at)
    assert sum(path.share for path in paths if path.outcome == "no_route") == missing
    assert (
        sum(path.share for path in paths if path.outcome == "delivered") == 1 - missing
    )
