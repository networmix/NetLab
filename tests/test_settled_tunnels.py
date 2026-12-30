"""A placement question gives the rates at which NetLab-Sim settles.

Random networks carry demands over a mesh and beside it. The unit is as coarse as
the rates, so each rounding shows, and the two answers must be equal.
"""

import random

import netlab_model as nm
import pytest

from netlab import TimeSelection, run

pytest.importorskip("netlab_sim.frontend")

HORIZON = 4000
MESH = {"routing": "centralized_te", "admission": "none"}
FACTS = {
    "detection_time": 5,
    "fib_update_time": 3,
    "local_repair": True,
    "switchover": False,
}
CLOCK = {
    "spf_delay": 2,
    "decision_delay": 2,
    "adjacency_delay": 5,
    "controller_period": 100,
    "controller_delay": 2,
}


def network(draw):
    """A connected network of three to five routers with up to four further links."""
    names = "ABCDE"[: draw.choice((3, 4, 5))]
    ends = [(draw.choice(names[: i + 1]), b) for i, b in enumerate(names[1:])]
    ends += [tuple(draw.sample(names, 2)) for _ in range(draw.randint(1, 4))]
    links = {
        f"L{i}": {
            "ends": list(pair),
            "metric": draw.randint(1, 3),
            "capacity": draw.randint(1, 8),
            "delay": 1,
        }
        for i, pair in enumerate(ends)
    }
    return names, links


def traffic(draw, names, kind):
    """The demands of up to three pairs on the mesh, and those beside it."""
    ordered = [(a, b) for a in names for b in names if a != b]
    pairs = draw.sample(ordered, draw.randint(1, 3))
    demands, meshes = {}, {}
    if kind == "everything":
        return everything(draw, ordered)
    several = kind != "one demand"
    for i, (a, b) in enumerate(pairs):
        for j in range(draw.randint(2, 4) if several else 1):
            demands[f"m{i}{j}"] = {
                "source": a,
                "destination": b,
                "rate": draw.randint(1, 3) if several else draw.randint(1, 9),
                "priority": i if kind == "several meshes" else 1,
            }
    if kind == "several meshes":
        for i in range(len(pairs)):
            meshes[f"mesh{i}"] = {
                "demands": [name for name in demands if name.startswith(f"m{i}")],
                "count": draw.randint(1, 4),
                **MESH,
            }
    else:
        count = {"up_to": 4} if kind == "up to" else draw.randint(1, 4)
        meshes["mesh"] = {"demands": list(demands), "count": count, **MESH}
        if kind == "forecast":
            meshes["mesh"]["traffic_matrix"] = "forecast"
    beside = {"older traffic": 0, "equal traffic": 1, "younger traffic": 2}.get(kind)
    if beside is not None:
        for i in range(draw.randint(1, 2)):
            a, b = draw.choice(ordered)
            demands[f"ip{i}"] = {
                "source": a,
                "destination": b,
                "rate": draw.randint(1, 8),
                "priority": beside,
            }
    return demands, meshes


def everything(draw, ordered):
    """Up to three meshes of up to three pairs each, and traffic of any priority."""
    demands, meshes = {}, {}

    def add(pair, priority):
        name = f"d{len(demands)}"
        demands[name] = {
            "source": pair[0],
            "destination": pair[1],
            "rate": draw.randint(1, 4),
            "priority": priority,
        }
        return name

    for i in range(draw.randint(1, 3)):
        priority = draw.randint(0, 3)
        pairs = draw.sample(ordered, draw.randint(1, 3))
        meshes[f"mesh{i}"] = {
            "demands": [
                add(pair, priority) for pair in pairs for _ in range(draw.randint(1, 3))
            ],
            "count": draw.choice((1, 2, 3, 5, {"up_to": 4})),
            **MESH,
        }
    for _ in range(draw.randint(0, 3)):
        add(draw.choice(ordered), draw.randint(0, 4))
    return demands, meshes


def document(draw, kind, routing):
    names, links = network(draw)
    demands, meshes = traffic(draw, names, kind)
    forwarding = {"routing": routing, "admission": "none"}
    clock = dict(CLOCK)
    if routing.startswith("bgp"):
        forwarding = {
            "routing": "bgp",
            "igp": "shortest_paths" if routing == "bgp" else "open_r",
            "admission": "none",
        }
    else:
        del clock["decision_delay"]
    if forwarding.get("igp", routing) != "open_r":
        del clock["adjacency_delay"]
    nodes = {name: dict(FACTS) for name in names}
    if "bgp" in routing:
        for node in nodes.values():
            node["asn"] = 65000
    return {
        "units": {"rate": "Gb/s", "time": "ms", "resolution": 1},
        "network": {"nodes": nodes, "links": links},
        "domains": {
            "net": {
                "nodes": "**",
                **clock,
                "forwarding": forwarding,
                "meshes": meshes,
            }
        },
        "demands": demands,
        "failures": {
            "cut": {"links": draw.choice(sorted(links)), "effect": "down"},
        },
        "questions": {
            "placed": {"type": "placement", "demands": "**", "failures": "cut"},
            "timed": {
                "type": "loss_over_time",
                "demands": "**",
                "failures": "cut",
                "horizon": HORIZON,
            },
        },
    }


def behind_borders(draw, doc):
    """Move the ends of the mesh's demands to neighbours in other AS.

    Each neighbour has one wide link, so BGP has no choice and the border routers
    are the ends of the LSPs. Demands of several neighbours meet at a head.
    """
    nodes, links = doc["network"]["nodes"], doc["network"]["links"]
    width = sum(demand["rate"] for demand in doc["demands"].values())

    def beyond(router, side):
        name = f"{router}{side}"
        if name not in nodes:
            nodes[name] = {**FACTS, "asn": 65001 + len(nodes)}
            links[f"to-{name}"] = {
                "ends": [router, name],
                "capacity": width,
                "delay": 1,
            }
        return name

    for demand in doc["demands"].values():
        demand["source"] = beyond(demand["source"], draw.choice("xy"))
        demand["destination"] = beyond(demand["destination"], draw.choice("xy"))


def settled(row):
    """The last constant rates of a run, by demand."""
    end = row.covered[1]
    rates = {}
    for item in row.delivery:
        start, stop = item["interval"]
        if start < end <= stop:
            name = item["leaf"]["demand"]
            rates[name] = rates.get(name, 0) + item["delivered"]
    return rates


def compare(seed, kind, routing="shortest_paths", borders=False):
    """The rates of a placement and of a settled run, without and with the failure.

    The placement always routes by shortest paths, which the other protocols give
    too. NetGraph computes neither BGP nor a mesh beside Open/R.
    """
    answers = []
    for name, protocol in (("placed", "shortest_paths"), ("timed", routing)):
        draw = random.Random(f"{seed} {kind}")
        doc = document(draw, kind, protocol)
        if borders and name == "timed":
            behind_borders(draw, doc)
        model = nm.build_model(doc)
        result = run(
            model,
            names=name,
            workers=1,
            time_outputs=TimeSelection(delivery=True) if name == "timed" else None,
        )[name]
        assert result.status == "answered", result.issues
        answers.append(result.answer.studies[0])
    static, timed = answers
    return [
        (
            {row.demand: row.units["delivered"] for row in static.delivery(case)},
            settled(row),
        )
        for case, row in enumerate(timed.runs)
    ]


@pytest.mark.parametrize(
    "kind",
    [
        "one demand",
        "several demands",
        "several meshes",
        "forecast",
        "up to",
        "older traffic",
        "equal traffic",
        "younger traffic",
        "everything",
    ],
)
def test_a_placement_is_where_a_run_settles(kind):
    # The offers of 120 do not settle on full links as one demand for each tunnel
    # group. In 153 and 231 an older mesh loses units that only its load shows.
    for seed in (*range(20), 120, 153, 231):
        for placed, timed in compare(seed, kind):
            assert placed == timed, seed


@pytest.mark.parametrize("kind", ["several demands", "older traffic", "everything"])
@pytest.mark.parametrize(
    ("routing", "borders"),
    [("open_r", False), ("bgp", False), ("bgp", True), ("bgp over open_r", True)],
)
def test_other_routing_settles_at_the_same_rates(kind, routing, borders):
    for seed in range(12):
        for placed, timed in compare(seed, kind, routing, borders):
            assert placed == timed, seed


def part(draw, names, meshes):
    """The links and demands of one part, with some demands of each mesh in it."""
    ordered = [(a, b) for a in names for b in names if a != b]
    ends = [(draw.choice(names[: i + 1]), b) for i, b in enumerate(names[1:])]
    ends += [tuple(draw.sample(names, 2)) for _ in range(draw.randint(2, 4))]
    links = {
        f"{names[0]}{i}": {
            "ends": list(pair),
            "metric": draw.randint(1, 3),
            "capacity": draw.randint(2, 8),
            "delay": 1,
        }
        for i, pair in enumerate(ends)
    }
    demands = {}
    for mesh, policy in (*meshes.items(), ("", {"priority": draw.randint(0, 3)})):
        for i in range(draw.randint(1, 3)):
            a, b = draw.choice(ordered)
            demands[f"{names[0]}{mesh}{i}"] = {
                "source": a,
                "destination": b,
                "rate": draw.randint(1, 6),
                "priority": policy["priority"],
                "attrs": {"mesh": mesh},
            }
    return links, demands


def loss_question(meshes, *parts, cut):
    links, demands = (
        {k: v for x in column for k, v in x.items()}
        for column in zip(*parts, strict=False)
    )
    clock = {k: v for k, v in CLOCK.items() if k in ("spf_delay", "controller_delay")}
    question = {"type": "loss_over_time", "demands": "**", "horizon": HORIZON}
    return {
        "units": {"rate": "Gb/s", "time": "ms", "resolution": 1},
        "network": {
            "nodes": {
                end: dict(FACTS) for link in links.values() for end in link["ends"]
            },
            "links": links,
        },
        "domains": {
            "net": {
                "nodes": "**",
                **clock,
                "controller_period": 100,
                "forwarding": {"routing": "shortest_paths", "admission": "none"},
                "meshes": {
                    name: {
                        "demands": {"match": {"attrs.mesh": name}},
                        "count": policy["count"],
                        **MESH,
                    }
                    for name, policy in meshes.items()
                },
            }
        },
        "demands": demands,
        "failures": {"cut": {"links": cut, "effect": "down"}} if cut else {},
        "questions": {"timed": question | ({"failures": "cut"} if cut else {})},
    }


def course(doc):
    """The delivered rate of each demand from each instant at which it changes."""
    result = run(
        nm.build_model(doc), workers=1, time_outputs=TimeSelection(delivery=True)
    )["timed"]
    assert result.status == "answered", result.issues
    course = {name: [] for name in doc["demands"]}
    items = result.answer.studies[0].runs[-1].delivery
    for item in sorted(items, key=lambda item: item["interval"]):
        steps = course[item["leaf"]["demand"]]
        if not steps or steps[-1][1] != item["delivered"]:
            steps.append((item["interval"][0], item["delivered"]))
    return course


@pytest.mark.timeout(120)
def test_a_failure_elsewhere_changes_nothing():
    """Two parts without a link between them share the controller and its meshes."""
    for seed in range(20):
        draw = random.Random(seed)
        meshes = {
            f"m{i}": {
                "priority": draw.randint(0, 2),
                "count": draw.choice((1, 2, 3, {"up_to": 3})),
            }
            for i in range(3)
        }
        here, there = part(draw, "ABCD", meshes), part(draw, "KLMN", meshes)
        cut = draw.choice(sorted(here[0]))
        assert course(loss_question(meshes, here, there, cut=cut)) == {
            **course(loss_question(meshes, here, cut=cut)),
            **course(loss_question(meshes, there, cut=None)),
        }, seed
