"""Links that lose traffic for each other in a ring: Core and NetLab-Sim agree.

One demand crosses X and then Y, another Y and then X. What X loses depends on Y
and the other way round, and with whole units such a ring can have several steady
states. Both engines get the same paths here. They must come to the same state,
or both refuse.
"""

import random
from collections import Counter

import netgraph_core as ngc
import netlab_model as nm
import pytest

from netlab import ModelJob, read_run, run_jobs
from netlab.metrics.losses import placement_losses
from netlab.metrics.model import placement_bandwidth

sim = pytest.importorskip("netlab_sim.frontend")

WIDE = 1000


def ring(draw):
    """Lines, each of one link or two in a row, and demands with the paths of LSPs."""
    capacities = [
        [draw.randint(1, 5)] * draw.choice((1, 1, 1, 2))
        for _ in range(draw.randint(2, 4))
    ]
    demands = []
    for _ in range(draw.randint(2, 4)):
        paths = {
            tuple(draw.sample(range(len(capacities)), draw.randint(1, len(capacities))))
            for _ in range(draw.choice((1, 1, 1, 2)))
        }
        demands.append((draw.randint(1, 5), sorted(paths)))
    return capacities, demands


def wires(capacities, demands):
    """Every way from a link to another one, by router: (from, to, capacity)."""
    rows = {}
    for i, line in enumerate(capacities):
        ends = [f"n{i}a", *(f"n{i}m" for _ in line[1:]), f"n{i}b"]
        for part, capacity in enumerate(line):
            rows[f"n{i}{part}"] = (*ends[part : part + 2], capacity)
    for i in range(len(capacities)):
        rows |= {
            f"w{i}{j}": (f"n{i}b", f"n{j}a", WIDE)
            for j in range(len(capacities))
            if i != j
        }
        rows |= {f"h{d}{i}": (f"head{d}", f"n{i}a", WIDE) for d in range(len(demands))}
        rows |= {f"t{d}{i}": (f"n{i}b", f"tail{d}", WIDE) for d in range(len(demands))}
    return rows


def route(d, path, capacities):
    """The links of a path, with the wide ones that join them."""
    return [
        f"h{d}{path[0]}",
        *(
            name
            for i, line in enumerate(path)
            for name in [
                *([f"w{path[i - 1]}{line}"] if i else []),
                *(f"n{line}{part}" for part in range(len(capacities[line]))),
            ]
        ),
        f"t{d}{path[-1]}",
    ]


def in_core(capacities, demands):
    """The units that each demand delivers, or None without a steady state."""
    rows = wires(capacities, demands)
    nodes = sorted({end for a, b, _ in rows.values() for end in (a, b)})
    names = sorted(rows)
    graph = ngc.Graph(
        len(nodes),
        [nodes.index(rows[n][0]) for n in names],
        [nodes.index(rows[n][1]) for n in names],
        [rows[n][2] for n in names],
        [1] * len(names),
        1.0,
    )
    edge = {names[p]: e for e, p in enumerate(graph.input_positions().tolist())}
    ledger, updates = ngc.FlowLedger(graph), []
    for d, (offer, paths) in enumerate(demands):
        ends = nodes.index(f"head{d}"), nodes.index(f"tail{d}")
        lsps = [
            ngc.RouteDefinition(
                ends[0],
                ngc.Path(graph, [[edge[name]] for name in route(d, path, capacities)]),
            )
            for path in paths
        ]
        program = ngc.ForwardingProgram.from_routes(graph, *ends, lsps)
        config = ngc.FlowPolicyConfig(
            routing=ngc.Pinned(program), admission=ngc.Admission.LOSSY
        )
        updates.append(ngc.Replace(ngc.FlowPolicy(ledger, *ends, config), offer))
    try:
        results = ngc.apply_actions(ledger, updates, mode=ngc.BatchMode.SIMULTANEOUS)
    except ngc.ForwardingConvergenceError:
        return None
    return {f"d{d}": row.call_delivered for d, row in enumerate(results)}


def in_a_run(capacities, demands, meet=None):
    """The same from a run over the same LSPs, once it has settled.

    With `meet` False, other traffic is in a loop between U and V from 3 to 27 ms. With
    True, it also shares a full link, M1-M2, with all LSPs after the ring. The result
    is then all that each line of the ring carries in the course of the run.
    """
    rows = wires(capacities, demands)
    metric = Counter()
    if meet is not None:
        rows |= {
            "sm": ("S", "M1", WIDE),
            "mm": ("M1", "M2", 3),
            "mu": ("M2", "U", WIDE),
        }
        rows |= {"uv": ("U", "V", WIDE), "vg": ("V", "G", WIDE)}
        rows |= {"uw": ("U", "W", WIDE), "wg": ("W", "G", WIDE)}
        metric |= {"uw": 3, "wg": 2}
    if meet:
        rows |= {f"q{i}": (f"n{i}b", "M1", WIDE) for i in range(len(capacities))}
        rows |= {f"z{d}": ("M2", f"tail{d}", WIDE) for d in range(len(demands))}
        metric |= {name: 50 for name in rows if name[0] in "qz"}
    model = nm.build_model(
        {
            "units": {"rate": "Gb/s", "time": "ms", "resolution": 1},
            "network": {
                "nodes": {
                    name: {
                        "detection_time": 1,
                        "fib_update_time": 25 if name == "U" else 1,
                        "local_repair": False,
                        "switchover": False,
                    }
                    for a, b, _ in rows.values()
                    for name in (a, b)
                },
                "links": {
                    name: {
                        "ends": [a, b],
                        "metric": 1 + metric[name],
                        "capacity": c,
                        "delay": 1,
                    }
                    for name, (a, b, c) in rows.items()
                },
            },
            "domains": {
                "net": {
                    "nodes": "**",
                    "spf_delay": 1,
                    "controller_period": 50,
                    "controller_delay": 1,
                    "forwarding": {"routing": "shortest_paths", "admission": "none"},
                    "meshes": {
                        f"m{d}": {
                            "demands": f"d{d}",
                            "count": len(paths),
                            "routing": "centralized_te",
                            "admission": "none",
                        }
                        for d, (_, paths) in enumerate(demands)
                    },
                }
            },
            "demands": {
                f"d{d}": {
                    "source": f"head{d}",
                    "destination": f"tail{d}",
                    "rate": offer,
                }
                for d, (offer, _) in enumerate(demands)
            }
            | (
                {}
                if meet is None
                else {"other": {"source": "S", "destination": "G", "rate": 5}}
            ),
            "failures": {} if meet is None else {"cut": {"links": "vg"}},
            "questions": {
                "t": {"type": "loss_over_time", "demands": "**", "horizon": 40}
                | ({} if meet is None else {"failures": "cut"})
            },
        }
    )
    request = nm.ask(model, "t")
    number = {model.links.identity(i).split()[0]: i for i in range(len(rows))}

    def way(d, path):
        names = route(d, path, capacities)
        return [*names[:-1], f"q{path[-1]}", "mm", f"z{d}"] if meet else names

    def controller(call):
        ends = {offer.mesh: (offer.head, offer.tail) for offer in call.offers}
        return [
            nm.Tunnel(
                mesh,
                *ends[mesh],
                tuple(number[n] for n in way(d, path)),
                (i,),
            )
            for d, (_, paths) in enumerate(demands)
            for mesh in [f"m{d}"]
            for i, path in enumerate(paths)
        ]

    outputs = sim.Outputs(delivery=True, loads=True)
    try:
        result = sim.run(request, controller=controller, outputs=outputs)
    except nm.Refused as refused:
        assert "Capacity sharing did not settle" in refused.refusals[0].message
        return None
    (study,) = nm.attach(model, request, result).studies
    if meet is not None:
        row = study.runs[-1]
        looped = {
            r["leaf"]["demand"] for r in row.delivery if "loop" in dict(r["loss"])
        }
        assert looped == {"other"}
        lines = {name for name in rows if name[0] == "n"}
        (roster,), (loads,) = study.scopes, row.loads
        return {
            (key.link, key.from_): {part.value for part in parts}
            for key, parts in zip(roster.directions, loads.directions, strict=True)
            if key.link in lines and key.from_ == rows[key.link][0]
        }
    (row,) = study.runs
    end = max(tuple(item["interval"]) for item in row.delivery)
    got = Counter({f"d{d}": 0 for d in range(len(demands))})
    for item in row.delivery:
        if tuple(item["interval"]) == end:
            got[item["leaf"]["demand"]] += item["delivered"]
    return dict(got)


@pytest.mark.timeout(120)
def test_both_engines_come_to_one_state():
    outcomes = Counter()
    # Rounds from the full load, over all links at once, take other ways through the
    # rings of the first four seeds. They settle in another state there.
    for seed in (2013, 2141, 3470, 3781, 33, 116, 223, 362, 398, *range(20)):
        network = ring(random.Random(seed))
        core = in_core(*network)
        assert in_a_run(*network) == core, seed
        outcomes[core is None] += 1
    assert outcomes[True] and outcomes[False]


# Settling all full links in one way, the loop's too, refuses the first five.
@pytest.mark.parametrize("seed", [16, 33, 49, 136, 161, *range(4)])
def test_a_loop_elsewhere_changes_nothing_in_a_ring(seed):
    network = ring(random.Random(seed))
    core = in_core(*network)
    apart, meeting = (in_a_run(*network, meet=meet) for meet in (False, True))
    assert apart == meeting
    assert (apart is None) == (core is None)
    assert apart is None or all(len(values) == 1 for values in apart.values())
    if seed == 0:
        # At least one of these rings must settle.
        assert core is not None


def next_state(capacities, demands, carried):
    """What the lines carry of each demand if they carried this much before."""
    after = [dict() for _ in demands]
    for line, (capacity,) in enumerate(capacities):
        arriving = {}
        for d, (offer, (path,)) in enumerate(demands):
            i = path.index(line)
            arriving[d] = carried[d][path[i - 1]] if i else offer
            after[d][line] = 0
        # Each unit goes to the largest arrival per unit it would then have.
        for _ in range(min(capacity, sum(arriving.values()))):
            _, d = max((arriving[d] / (after[d][line] + 1), -d) for d in arriving)
            after[-d][line] += 1
    return after


def test_a_ring_can_have_another_steady_state():
    x, y, z = range(3)
    capacities = [[3], [2], [1]]
    demands = [(3, [(y, z, x)]), (1, [(z, y, x)]), (3, [(x, z, y)])]
    reached = {"d0": 0, "d1": 0, "d2": 0}
    assert in_core(capacities, demands) == in_a_run(capacities, demands) == reached
    nothing_delivered = [{x: 0, y: 2, z: 0}, {x: 0, y: 0, z: 0}, {x: 3, y: 0, z: 1}]
    one_delivered = [{x: 1, y: 2, z: 1}, {x: 0, y: 0, z: 0}, {x: 2, y: 0, z: 0}]
    for state in (nothing_delivered, one_delivered):
        assert next_state(capacities, demands, state) == state


def refusing_document():
    """Without `wide`, A-B and C-D lose traffic for each other and never settle."""

    def way(sender, receiver, capacity, metric=1):
        return {
            "ends": [sender, receiver],
            "metric": metric,
            "delay": 1,
            "capacity": {sender: capacity, receiver: 0},
        }

    def ask(kind, **fields):
        return {"type": kind, "demands": "**", "failures": "cut", **fields}

    return {
        "units": {"rate": "Gb/s", "time": "ms", "resolution": 1},
        "network": {
            "nodes": {
                name: {
                    "detection_time": 5,
                    "fib_update_time": 3,
                    "local_repair": False,
                    "switchover": False,
                }
                for name in "ABCD"
            },
            "links": {
                "wide": way("A", "B", 20),
                "narrow": way("A", "B", 1, metric=2),
                "bc": way("B", "C", 20),
                "cd": way("C", "D", 2),
                "da": way("D", "A", 20),
            },
        },
        "domains": {
            "net": {
                "nodes": "**",
                "spf_delay": 2,
                "forwarding": {"routing": "shortest_paths", "admission": "none"},
            }
        },
        "demands": {
            "a": {"source": "A", "destination": "D", "rate": 1},
            "b": {"source": "C", "destination": "B", "rate": 2},
        },
        "failures": {"cut": {"links": "wide", "probability": 0.5}},
        "questions": {
            "plain": ask("placement"),
            "drawn": ask("placement", iterations=20, seed=1),
            "limited": ask("placement", max_loss=100),
            "scale": ask("max_scale", up_to=4, resolution=1),
            "timed": ask("loss_over_time", horizon=100),
        },
    }


def test_a_refusal_leaves_no_loss_and_no_verdict(tmp_path):
    path = tmp_path / "ring.run.json"
    run_jobs([ModelJob("ring", refusing_document(), path, workers=1)])
    record = read_run(path)
    why = (
        "on links cd (C, D) from C, narrow (A, B) from A. What each of them loses "
        "depends on the others, and the rounds of the loss rule alternate between "
        "states. Try another `resolution`"
    )
    text = "capacity sharing did not settle"
    static = f"{text} at priority 0 {why}"
    messages = {
        "limited": static,
        "scale": static,
        "timed": f"{text} at 10 ms at priority 0 for demands a, b {why}",
    }
    for name, message in messages.items():
        outcome = record[name]
        assert (outcome.status, outcome.verdict) == ("refused", None)
        assert outcome.answer is None and not outcome.cases
        (issue,) = outcome.issues
        assert message in issue["message"].replace("Capacity", "capacity")
    for name in ("plain", "drawn"):
        outcome = record[name]
        assert (outcome.status, outcome.verdict) == ("answered", None)
        healthy, cut = outcome.cases
        assert healthy.failure is None and static in cut.failure.message
        for reading in ("offered", "delivered", "lost_capacity", "lost_path", "leaves"):
            assert getattr(healthy, reading)
            with pytest.raises(ValueError, match="did not settle"):
                getattr(cut, reading)
        assert placement_bandwidth(record, name, probabilities=[0.5]) is None
    with pytest.raises(ValueError, match="did not settle"):
        placement_losses(record, "drawn")
