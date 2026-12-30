"""Addresses, removal and forwarding evidence on the checked-record path."""

import json
from dataclasses import replace
from fractions import Fraction

import pytest
from netlab_model import build_model

from netlab import (
    Fullest,
    ModelJob,
    Quantity,
    RecoveryPath,
    StaticSelection,
    TimeSelection,
    diff,
    read_run,
    run,
    run_jobs,
)
from netlab.artifacts import fingerprint
from netlab.run_record import _content_digest
from netlab.views import RunExplorer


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
        ("AT", "A", None), Quantity(4, "Gb/s"), Quantity(10, "Gb/s"), Fraction(2, 5), 0
    )
    assert run.loads_of(run.case(healthy.ref)) == healthy.loads


@pytest.mark.parametrize("effect", ["down", "drop"])
def test_a_case_without_any_capacity_has_no_fullest_link(tmp_path, effect):
    model = _network()
    model["network"]["links"] = {"AT": {"ends": ["A", "T"], "capacity": 10}}
    model["failures"] = {"cut": {"links": "AT", "effect": effect}}
    model["questions"] = {"placed": model["questions"]["placed"]}
    _, run = _publish(tmp_path, model)
    healthy, failed = run["placed"].cases
    assert healthy.fullest.share == Fraction(2, 5)
    assert failed.fullest is None


def test_every_placement_has_its_fullest_link_without_loads(tmp_path):
    model = _network()
    model["questions"] = {
        "placed": model["questions"]["placed"],
        "most": {"type": "max_scale", "demands": "**", "resolution": 0.5},
    }
    path = tmp_path / "bare.run.json"
    run_jobs([ModelJob("bare", model, path, workers=1)])
    saved, live = read_run(path), run(build_model(model), workers=1)
    _, kept = _publish(tmp_path, model)
    for one, other, full in zip(
        saved["placed"].cases, live["placed"].cases, kept["placed"].cases, strict=True
    ):
        assert one.fullest == other.fullest == full.fullest
    # A search keeps the loads of the case that it reports, and they say the same.
    healthy = kept["most"].cases[0]
    found, (carried,) = healthy.fullest, healthy.loads.values()
    carried = {key: load.amount for key, load in carried.items()}
    assert found.load == Quantity(carried[found.direction], "Gb/s")
    assert found.share == max(
        carried[direction] / capacity.amount
        for direction, capacity in healthy.open_capacities.items()
        if capacity.amount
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


def test_walk_requires_each_continuation_but_other_lsps_share_the_egress(tmp_path):
    from netlab_model import fraction_text

    from netlab._failure_case import Course
    from netlab._failure_list import Followed
    from netlab._recovery import _Walks
    from netlab.metrics.time import time_metrics
    from netlab.topology import topology

    model = _network()
    model["network"]["nodes"]["C"] = {"detection_time": 0, "fib_update_time": 0}
    for node in model["network"]["nodes"].values():
        node.update(local_repair=False, switchover=False)
    model["network"]["links"] = {
        wire: {"ends": list(wire), "capacity": 10, "delay": 1}
        for wire in ("AB", "BC", "CT", "AT")
    }
    timed = model["questions"]["timed"]
    model["questions"] = {"timed": timed}
    model["failures"] = {"cut": {"links": "AT"}}
    model["domains"]["net"].update(
        controller_period=100,
        controller_delay=0,
        meshes={
            "te": {
                "demands": "d",
                "routing": "centralized_te",
                "admission": "none",
                "count": 2,
            }
        },
    )
    path, _ = _publish(tmp_path, model)
    record = json.loads(path.read_text())
    (outcome,) = record["questions"]
    document = outcome["observation"]["document"]
    (row,) = document["answers"][0]["result"]["studies"][0]["runs"]

    mesh = "net/te"
    links = [{"link": wire} for wire in ("AB", "BC", "CT")]
    tunnel = {"head": "A", "tail": "T", "mesh": mesh, "links": links}
    continuations = [{"after_links": 1, "id": 65}, {"after_links": 2, "id": 91}]

    def installed(node, wire, continuation=None):
        route = {
            "destination": node,
            "next_hops": [],
            "tunnel_egress": [{"link": wire}],
        }
        if continuation is not None:
            route["tunnel_continuations"] = [continuation]
        return {"node": node, "routes": [route]}

    row["recovery"] = {
        "initial": [
            installed("B", "BC", 65),
            installed("C", "CT", 91),
            {
                "node": "A",
                "routes": [
                    *installed("A", "AB")["routes"],
                    {
                        "destination": "T",
                        "mesh": mesh,
                        "next_hops": [],
                        "tunnel_weights": [1, 3],
                        "tunnels": [
                            {**tunnel, "lsps": [1], "continuations": continuations},
                            {**tunnel, "lsps": [2]},
                        ],
                    },
                ],
            },
            {
                "node": "T",
                "routes": [
                    {
                        "destination": "T",
                        "mesh": mesh,
                        "protocol": "local",
                        "decapsulates": True,
                        "next_hops": [],
                    },
                ],
            },
        ],
        "changes": [
            {"instant": 1, "cause": "unknown", **installed("B", "BC")},
            {"instant": 2, "cause": "unknown", **installed("B", "BC", 65)},
            {"instant": 3, "cause": "unknown", **installed("C", "CT")},
        ],
        "steps": [],
    }
    metrics = [
        {
            key: fraction_text(value) if isinstance(value, Fraction) else value
            for key, value in vars(metric).items()
        }
        for metric in time_metrics(document)["timed"]
    ]
    outcome["observation"]["time_metrics"] = metrics
    outcome["expected"]["answer_sha256"] = fingerprint(document)
    outcome["expected"]["metrics_sha256"] = fingerprint(metrics)
    record["content_sha256"] = _content_digest(record)
    path.write_text(json.dumps(record))
    saved = read_run(path)
    timed = saved["timed"].time_studies[0].runs[0]
    recovery = timed.recovery
    (leaf,) = timed.leaves
    full = ("A", "B", "C", "T"), ("AB", "BC", "CT")
    other = RecoveryPath(*full, Fraction(3, 4), "delivered")
    delivery = RecoveryPath(*full, Fraction(1, 4), "delivered")
    assert set(recovery.walk(leaf, Quantity(0, "s"))) == {other, delivery}
    for at, router, stopping in ((1, "B", 1), (3, "C", 2)):
        instant = Quantity(at, "s")
        failed = RecoveryPath(
            full[0][: stopping + 1], full[1][:stopping], Fraction(1, 4), "no_route"
        )
        assert set(recovery.walk(leaf, instant)) == {other, failed}
        used = {}
        previous = _Walks(recovery, instant).walk(
            leaf, without=frozenset({router}), used=used
        )
        assert set(previous) == {other, delivery}
        assert used[router].instant == instant
    assert recovery.table("B", Quantity(2, "s"))["B"].tunnel_continuations == (65,)
    assert recovery.table("A", mesh=mesh)["T"].tunnels[0].continuations == (
        (1, 65),
        (2, 91),
    )
    course = Course(saved, Followed("timed", 0, 0, timed), topology(saved.model))
    assert [row["at"] for row in course.path_changes(leaf)] == ["0", "1", "2", "3"]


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


def test_the_fullest_link_counts_the_others_that_are_as_full(tmp_path):
    model = _network()
    model["network"] = {
        "nodes": {"A": {}, "M": {}, "T": {}},
        "links": {
            "AM": {"ends": ["A", "M"], "capacity": 10},
            "MT": {"ends": ["M", "T"], "capacity": 10},
        },
    }
    model["questions"] = {"placed": model["questions"]["placed"]}
    model["questions"]["placed"].pop("failures", None)
    model.pop("failures", None)
    (live,) = run(build_model(model), workers=1)["placed"].cases
    _, saved = _publish(tmp_path, model)
    for case in (live, saved["placed"].cases[0]):
        # Both links carry the whole demand, and the other directions nothing.
        assert (case.fullest.direction[0], case.fullest.ties) == ("AM", 1)


def test_an_answer_can_leave_out_the_fullest_link(tmp_path):
    model = _network()
    model["questions"] = {"placed": model["questions"]["placed"]}
    path = tmp_path / "bare.run.json"
    run_jobs([ModelJob("bare", model, path, workers=1)])
    listed = RunExplorer(read_run(path)).failures()["lists"][0]
    assert listed["summary"]["utilization"]["complete"] is True
    record = json.loads(path.read_text())
    (question,) = record["questions"]
    document = question["observation"]["document"]
    for case in document["answers"][0]["result"]["studies"][0]["cases"]:
        case["readings"]["case.fullest"] = {"unavailable": "not_recorded"}
    question["expected"]["answer_sha256"] = fingerprint(document)
    record["content_sha256"] = _content_digest(record)
    path.write_text(json.dumps(record))
    left = read_run(path)
    assert not any(case.has_fullest for case in left["placed"].cases)
    with pytest.raises(ValueError, match="fullest is unavailable: not recorded"):
        _ = left["placed"].cases[0].fullest
    listed = RunExplorer(left).failures()["lists"][0]
    assert listed["summary"]["fullest"] is None
    (gap,) = listed["summary"]["utilization"]["gaps"]
    assert (gap["kind"], gap["count"]) == ("not_recorded", 1)
    rows = RunExplorer(left).failures()["list"]["rows"]
    assert [row["fullest"] for row in rows] == [None]
    (answer,) = diff(path, path)["groups"][0]["pairs"][0]["answers"]
    missing = answer["metrics"]["largest.utilization"]
    assert (missing["before"], missing["after"]) == (None, None)
    assert missing["reason"] == "1 not recorded"


def test_another_link_with_the_same_share_is_no_difference(tmp_path):
    for folder, first in (("one", "AT"), ("two", "ZT")):
        model = _network()
        links = model["network"]["links"]
        links[first] = links.pop("AT")
        links["MT"] = links["BT"] | {"ends": ["B", "T"]}
        model["demands"]["other"] = {"source": "B", "destination": "T", "rate": 8}
        model["failures"] = {"idle": {"links": "AB"}}
        model["questions"] = {
            "placed": {"type": "placement", "demands": "**", "failures": "idle"},
        }
        (tmp_path / folder).mkdir()
        path = tmp_path / folder / "net.run.json"
        run_jobs([ModelJob("net", model, path, workers=1)])
        _, case = read_run(path)["placed"].cases
        # A – T carries 4 of 10, and each of the two links from B to T as much.
        assert (case.fullest.share, case.fullest.ties) == (Fraction(2, 5), 2)
        assert case.fullest.direction[0] == ("AT" if folder == "one" else "BT")
    (group,) = diff(tmp_path / "one", tmp_path / "two")["groups"]
    (answer,) = group["pairs"][0]["answers"]
    assert answer["metrics"]["largest.utilization"]["delta"]["approx"] == 0


def test_the_list_says_which_failures_fill_a_link_above_the_limit(tmp_path):
    def listed(limit, name):
        model = _network()
        # Without B – T, the traffic from B crosses A, and A – T carries 9 of 10.
        model["demands"]["other"] = {"source": "B", "destination": "T", "rate": 5}
        model["failures"] = {"one": {"links": "**", "any": 1}}
        question = {"type": "placement", "demands": "**", "failures": "one"}
        if limit is not None:
            question["max_utilization"] = limit
        model["questions"] = {"placed": question}
        path = tmp_path / f"{name}.run.json"
        run_jobs([ModelJob(name, model, path, workers=1)])
        view = RunExplorer(read_run(path)).failures()
        rows = [row["fullest"] for row in view["list"]["rows"]]
        return view["lists"][0]["summary"], rows

    summary, rows = listed(0.8, "limited")
    assert summary["utilization_limit"] == 0.8
    assert [(row["share"], row["over_limit"]) for row in rows] == [
        (0.9, True),
        (0.9, True),
        (0.5, False),
    ]
    # Of the two that fill a link as much, the total names that of the first row.
    assert summary["fullest"] == rows[0] != rows[1]
    summary, rows = listed(None, "free")
    assert summary["utilization_limit"] is None
    assert [row["over_limit"] for row in rows] == [None, None, None]
