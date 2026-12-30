"""Tunnels that NetGraph places as the controller of a time question."""

import json
import random
import re
from fractions import Fraction
from pathlib import Path

import netlab_model as nm
import pytest
import yaml

from netlab import ModelJob, StaticSelection, TimeSelection, read_run, run, run_jobs
from netlab._screen_time import phase_reader, timeline_facts
from netlab.cli import main
from netlab.results import Quantity
from netlab.views import summary_view, timeline_view
from tests.record_samples import answer_text
from tests.test_loss_line import MODELS

pytest.importorskip("netlab_sim.frontend")


def backbone(failure, **question):
    document = yaml.safe_load((MODELS / "backbone_tunnels.yaml").read_text())
    document["failures"]["cut"] = {**failure, "effect": "down"}
    document["questions"]["timed"].update(question)
    return nm.build_model(document)


def answer(model, **options):
    result = run(model, names="timed", workers=1, **options)
    assert result["timed"].status == "answered", result["timed"].issues
    return result, result["timed"].time_studies[0].runs[-1]


def lost(timed):
    return tuple(timed.lost_by_demand[name].amount for name in ("x1", "gold", "bulk"))


@pytest.mark.parametrize(
    ("failure", "volumes"),
    [
        # The IGP moves x1 in 20 + 10 + 50. Half of gold is lost until the
        # cycle that reads at 30000 is in the routers at 31050.
        ({"links": "P1-E1"}, (10 * 80, 20 * 31050, 0)),
        # The head takes the tunnel out when its port notices, at 20.
        ({"links": "R-P1"}, (10 * 80, 20 * 20, 0)),
        # The one tunnel of bulk is gone, and bulk does not move to gold. All of
        # gold and x1 want P1-E1 of 35. Gold goes first and is 5 short.
        (
            {"links": "R-P2"},
            (10 * 31030, 20 * 20 + 5 * 31030, 40 * 31050),
        ),
        # E1 sends the tunnels' traffic on to E2 from 80. x1 loops between E1 and
        # P2 until R, which hears at 31, has a new table at 91.
        ({"links": "E1-X"}, (10 * 91, 40 * 80, 40 * 80)),
        # The IGP removes E1 at 30, so BGP moves without the controller.
        ({"nodes": "E1"}, (10 * 80, 40 * 80, 40 * 80)),
    ],
    ids=["further on", "at the head", "whole mesh", "external", "egress"],
)
def test_what_each_class_loses(failure, volumes):
    _, timed = answer(backbone(failure))
    assert lost(timed) == volumes
    assert timed.status == "converged"


def test_the_healthy_tunnels_are_placed_once_for_all_failures(monkeypatch):
    from ngraph import frontend

    place, healthy = frontend.place_tunnels, []

    def controller(request, topology, offers):
        healthy.append(len(topology) == 2 * len(request.network.link_rows))
        return place(request, topology, offers)

    def runs(*failures):
        document = yaml.safe_load((MODELS / "mesh_offer_order.yaml").read_text())
        (question,) = document["questions"].values()
        document["failures"] = {name: {"links": name} for name in failures}
        question["failures"] = list(failures)
        result = run(nm.build_model(document), workers=1)
        (timed,) = result.values()
        assert timed.status == "answered", timed.issues
        return [study.runs[-1].lost_by_demand for study in timed.time_studies]

    monkeypatch.setattr(frontend, "place_tunnels", controller)
    names = ["A-B", "B-D", "A-C", "C-D"]
    together = runs(*names)
    assert healthy.count(True) == 1
    assert together == [lost for name in names for lost in runs(name)]


@pytest.mark.parametrize("reverse_offers", [False, True])
def test_reordering_controller_offers_keeps_the_loss_per_mesh(
    monkeypatch, reverse_offers
):
    from ngraph import frontend

    place = frontend.place_tunnels

    def controller(request, topology, offers):
        assert tuple(offer.mesh for offer in offers) == ("gold", "bulk")
        given = offers[::-1] if reverse_offers else offers
        return place(request, topology, given)

    monkeypatch.setattr(frontend, "place_tunnels", controller)
    document = yaml.safe_load((MODELS / "mesh_offer_order.yaml").read_text())
    _, timed = answer(nm.build_model(document))
    assert timed.status == "converged"
    # Half of gold uses B-D until the controller's new tunnels take effect.
    assert {name: loss.amount for name, loss in timed.lost_by_demand.items()} == {
        "gold": 20 * 31050,
        "bulk": 0,
    }


@pytest.mark.parametrize(
    ("written", "read", "text"),
    [
        ("worst", 30000, " (controller_phase: worst)"),
        ("mean", 15000, " (controller_phase: mean)"),
        (20, 20, ""),
        # The IGP does not know of the failure at 19. The next read finds it.
        (19, 30019, ""),
        (15000, 15000, ""),
        (30000, 30000, ""),
    ],
)
def test_the_phase_sets_the_loss_and_the_answer_says_who_chose_it(written, read, text):
    result, timed = answer(backbone({"links": "P1-E1"}, controller_phase=written))
    assert lost(timed)[1] == 20 * (read + 1050)
    first = read % 30000 or 30000
    text = f"period 30000 ms, first read {first} ms{text}"
    assert f"controller: {text}" in answer_text(result, "timed")
    clock = timeline_view(result["timed"], 0, 1)["tunnels"]["controller"]
    assert clock["text"] == text
    assert clock["mode"] == (written if isinstance(written, str) else "given")


@pytest.mark.parametrize(("word", "wait"), [("worst", 10000), ("mean", 5000)])
def test_a_word_for_the_phase_follows_the_period(word, wait):
    document = yaml.safe_load((MODELS / "backbone_tunnels.yaml").read_text())
    document["domains"]["wan"]["controller_period"] = 10000
    document["questions"]["timed"]["controller_phase"] = word
    _, timed = answer(nm.build_model(document))
    assert lost(timed)[1] == 20 * (wait + 1050)
    assert timed.controller["mode"] == word


def test_the_documented_average_over_phases(tmp_path, monkeypatch, capsys):
    text = (Path(__file__).parents[1] / "docs/time_runs.md").read_text("utf-8")
    text = text[text.index("**The phase.**") :]
    document = yaml.safe_load((MODELS / "backbone_tunnels.yaml").read_text())
    document["vars"] = {"phase": "worst"}
    document["questions"]["timed"]["controller_phase"] = "$phase"
    (tmp_path / "backbone.yaml").write_text(yaml.safe_dump(document, sort_keys=False))
    monkeypatch.chdir(tmp_path)
    (code,), (output, *_) = (
        re.findall(rf"```{kind}\n(.*?)```", text, re.DOTALL)
        for kind in ("python", "text")
    )
    exec(code, {})
    assert capsys.readouterr().out == output


def test_the_phase_is_the_first_read_also_for_a_failure_that_is_not_at_zero():
    document = yaml.safe_load((MODELS / "backbone_tunnels.yaml").read_text())
    question = document["questions"]["timed"]
    del question["failures"]
    question["outages"] = [{"failures": "cut", "start": 10000}]
    result, timed = answer(nm.build_model(document))
    # The read at 30000 is 20000 after the failure, not the whole period.
    assert lost(timed)[1] == 20 * 21050
    text = "period 30000 ms, first read 30000 ms (controller_phase: worst)"
    assert f"controller: {text}" in answer_text(result, "timed")


def test_the_command_tells_who_lost_until_which_cycle_and_why(tmp_path, capsys):
    model = MODELS / "backbone_tunnels.yaml"
    main(["run", str(model), "--loads", "--output-dir", str(tmp_path)])
    record = str(tmp_path / "backbone_tunnels.run.json")
    name, *lines, path = capsys.readouterr().out.splitlines()
    assert (name, path) == ("backbone_tunnels", f"  {record}")
    assert [line[9:] for line in lines] == [
        "lost 621800 Mb, stable from 31050 ms",
        # Gold loses 20 Gb/s all the time and x1 another 10 for the first 80 ms.
        "lost for 31050 ms, at most 30 Gb/s",
        "gold: lost 621000 Mb",
        "x1: lost 800 Mb",
        "controller: period 30000 ms, first read 30000 ms (controller_phase: worst)",
        "0 ms: link P1-E1 broke "
        "wan/bulk E1 to R over P1-E1, R-P1 (LSP 0); "
        "wan/gold E1 to R over P1-E1, R-P1 (LSPs 0, 1); "
        "wan/gold R to E1 over R-P1, P1-E1 (LSP 0)",
        "31050 ms: cycle 1 of wan, read at 30000 ms, removed 4 tunnels and added 3",
        "out P1-E1 from P1 to E1: 621000 Mb, down, priority 0",
        "out P1-E1 from P1 to E1: 800 Mb, down, priority 1",
    ]
    main(["inspect", record])
    assert capsys.readouterr().out.splitlines()[1:] == lines
    timeline = ["inspect", record, "--question", "timed", "--timeline", "0", "1"]
    main(timeline)
    _, *shown = capsys.readouterr().out.splitlines()
    assert shown == [f"  {line[9:]}" for line in lines] + ["  link P1-E1 down"]
    main(["--json", *timeline])
    data = json.loads(capsys.readouterr().out)["data"]
    (question,) = data["summary"]["questions"]
    assert question["tunnels"] == data["timeline"]["tunnels"]


def test_each_statement_about_the_tunnels_has_a_field():
    result, _ = answer(backbone({"links": "P1-E1"}))
    (question,) = json.loads(json.dumps(summary_view(result)))["questions"]
    tunnels = question["tunnels"]
    assert tunnels["controller"]["mode"] == "worst"
    demands, events = tunnels["demands"], tunnels["events"]
    lost = {row["demand"]: row["lost"]["exact"] for row in demands["value"]}
    assert lost == {"gold": "621000/1", "x1": "800/1"}
    assert demands["rest"]["count"] == events["rest"]["count"] == 0
    down, cycle = events["value"]
    assert down["kind"] == "tunnel_down" and down["cause"]["link"] == "P1-E1"
    assert (len(down["broken"]), down["broken_omitted"]) == (3, 0)
    assert (cycle["domain"], cycle["cycle"]) == ("wan", 1)
    assert (cycle["removed_count"], cycle["added_count"]) == (4, 3)
    assert cycle["instant"]["exact"] == "31050/1"
    assert cycle["read"]["exact"] == "30000/1"


def test_long_lists_are_cut_and_counted():
    document = yaml.safe_load((MODELS / "backbone_tunnels.yaml").read_text())
    gold = document["demands"].pop("gold")
    for index in range(7):
        rate = gold["rate"] * (index + 1) / 28
        document["demands"][f"gold{index}"] = {**gold, "rate": rate}
    mesh = document["domains"]["wan"]["meshes"]["gold"]
    mesh["demands"] = [f"gold{index}" for index in range(7)]
    question = document["questions"]["timed"]
    question.pop("failures")
    question["outages"] = [
        {"failures": "cut", "start": start, "end": start + 1000}
        for start in range(0, 700000, 100000)
    ]
    question["horizon"] = 800000
    result, timed = answer(nm.build_model(document))
    tunnels = summary_view(result)["questions"][0]["tunnels"]
    for part, unit in (("demands", "demand"), ("events", "tunnel event")):
        rest = tunnels[part]["rest"]
        assert len(tunnels[part]["value"]) == 5 and rest["count"] > 0
        assert rest["text"].startswith(f"{rest['count']} more {unit}s")
        assert rest["text"] in answer_text(result, "timed")
    volumes = [row["lost"] for row in tunnels["demands"]["value"]]
    volumes.append(tunnels["demands"]["rest"]["lost"])
    total = sum(Fraction(volume["exact"]) for volume in volumes)
    assert total == timed.lost.amount


def test_the_timeline_view_has_the_clock_and_the_tunnels():
    result, timed = answer(backbone({"links": "P1-E1"}))
    assert timed.controller == {
        "period": Quantity(30000, "ms"),
        "delay": Quantity(1000, "ms"),
        "phase": Quantity(30000, "ms"),
        "mode": "worst",
    }
    view = json.loads(json.dumps(timeline_view(result["timed"], 0, 1)))
    assert view["tunnels"]["controller"]["phase"]["exact"] == "30000/1"
    *down, cycle = [e for e in view["events"] if e["kind"].startswith("tunnel")]
    assert [event["element"]["tunnel"]["mesh"] for event in down] == [
        "wan/bulk",
        "wan/gold",
        "wan/gold",
    ]
    assert down[0]["text"] == {"tunnel": "wan/bulk E1 to R over P1-E1, R-P1 (LSP 0)"}
    assert len(cycle["text"]["removed"]) == 4
    assert cycle["text"]["added"][-1] == "wan/gold R to E1 over R-P2, P2-E1 (LSPs 0, 1)"
    assert (cycle["kind"], cycle["cycle"]) == ("tunnels_installed", 1)
    assert cycle["read"]["exact"] == "30000/1"
    gold = cycle["added"][-1]
    assert (gold["head"], gold["tail"], gold["lsps"]) == ("R", "E1", [0, 1])
    assert [link["link"] for link in gold["links"]] == ["R-P2", "P2-E1"]
    events, _ = timeline_facts(timed, phase_reader(result.model))
    *broken, installed = [
        event for event in events if event["kind"].startswith("tunnel")
    ]
    assert (
        broken[0]["text"]
        == "Tunnel breaks on link P1-E1. wan/bulk E1 to R over P1-E1, R-P1 (LSP 0)"
    )
    assert broken[0]["display"] == {
        "name": "Tunnel break",
        "fields": ["link P1-E1", "wan/bulk", "E1 → R"],
    }
    assert installed["display"] == {
        "name": "Controller cycle 1",
        "fields": ["wan", "Read 30 s", "Tunnels −4 +3"],
    }
    assert installed["instant"]["exact"] == cycle["instant"]["exact"] == "31050/1"
    assert installed["text"] == (
        "Controller cycle 1 installed in wan. Read at 30000 ms, "
        "4 tunnels removed and 3 added"
    )


def test_a_run_without_meshes_has_no_controller():
    model = nm.read_model(MODELS / "bgp_exits.yaml")
    result, timed = answer(model)
    assert timed.controller is None
    assert summary_view(result)["questions"][0]["tunnels"] is None
    assert (
        timeline_view(
            result["timed"], 0, len(result["timed"].time_studies[0].runs) - 1
        )["tunnels"]
        is None
    )


def small_network(seed):
    """At most 10 routers and 18 links."""
    draw = random.Random(seed)
    count = draw.randint(4, 10)
    pairs = {(i, draw.randrange(i)) for i in range(1, count)}
    for _ in range(min(18 - len(pairs), count)):
        a, b = draw.sample(range(count), 2)
        pairs.add((max(a, b), min(a, b)))
    nodes = [f"n{i}" for i in range(count)]
    links = {
        f"l{a}-{b}": {
            "ends": [nodes[a], nodes[b]],
            "metric": draw.randint(1, 9),
            "capacity": draw.choice((24, 48, 96, 400)),
        }
        for a, b in sorted(pairs)
    }
    demands, meshes = {}, {}
    for priority, mesh in enumerate(("gold", "bulk")):
        names = [f"{mesh}{i}" for i in range(draw.randint(1, 3))]
        for name in names:
            source, destination = draw.sample(nodes, 2)
            demands[name] = {
                "source": source,
                "destination": destination,
                "rate": draw.randint(5, 50),
                "priority": priority,
            }
        meshes[mesh] = {
            "demands": names,
            "count": draw.randint(1, 4),
            "routing": "centralized_te",
            "admission": "none",
        }
    facts = {
        "detection_time": 20,
        "fib_update_time": 50,
        "local_repair": draw.random() < 0.8,
        "switchover": False,
    }
    placed = {"type": "placement", "demands": "**"}
    timed = {"type": "loss_over_time", "demands": "**", "horizon": 70000}
    return {
        "units": {"rate": "Gb/s", "time": "ms", "resolution": 1 / 1024},
        "network": {"nodes": dict.fromkeys(nodes, {}), "links": links},
        "rules": [
            {"nodes": "**", "set": facts},
            {"links": "**", "set": {"delay": 1}},
        ],
        "domains": {
            "wan": {
                "nodes": "**",
                "spf_delay": 10,
                "controller_delay": 1000,
                "forwarding": {"routing": "shortest_paths", "admission": "none"},
                "meshes": meshes,
            }
        },
        "demands": demands,
        "failures": {"cut": {"links": draw.choice(sorted(links)), "effect": "down"}},
        "questions": {
            "before": placed,
            "between": {**placed, "failures": "cut", "forwarding": {"from": "before"}},
            "after": {**placed, "failures": "cut"},
            "timed": {**timed, "outages": [{"failures": "cut", "start": 1000}]},
        },
    }


@pytest.mark.timeout(120)
def test_the_settled_delivery_is_what_netgraph_answers():
    """Before the failure, on the tunnels that it broke and after the cycle.

    Tunnels carry all the traffic here. An IGP that has moved its own traffic
    by the second instant is not what a static question on old tables computes.
    Sim and NetGraph give the odd units of an equal split to different tunnels,
    so rates may differ by a few units of 1/1024.
    """
    lossy = moved = 0
    for seed in range(40):
        result = run(
            nm.build_model(small_network(seed)),
            workers=1,
            time_outputs=TimeSelection(delivery=True),
        )
        (timed,) = result["timed"].time_studies[0].runs
        totals = []
        for name, instant in (("before", 500), ("between", 20000), ("after", 60000)):
            simulated = {
                row.demand: row.delivered.amount
                for row in timed.delivery
                if row.interval[0].amount <= instant < row.interval[1].amount
            }
            delivered = result[name].cases[-1].delivered
            assert simulated.keys() == delivered.keys()
            for demand, rate in delivered.items():
                apart = abs(simulated[demand] - rate.amount)
                assert apart <= Fraction(1, 100), (seed, name, demand)
            totals.append(sum(rate.amount for rate in delivered.values()))
        before, between, after = totals
        lossy += between < before
        moved += between != after
    assert lossy > 10 and moved > 10


def test_a_mesh_and_a_weight_vector_do_not_change_each_other():
    # S reaches T over A or over B at one cost. rest takes the domain's vector, gold the mesh.
    def square(entries):
        return nm.build_model(
            {
                "units": {"time": "ms", "resolution": 1},
                "network": {
                    "nodes": {
                        name: {
                            "detection_time": 20,
                            "fib_update_time": 50,
                            "local_repair": True,
                            "switchover": False,
                        }
                        for name in "SABT"
                    },
                    "links": {
                        a + b: {"ends": [a, b], "capacity": 100, "delay": 1}
                        for a, b in ("SA", "SB", "AT", "BT")
                    },
                },
                "domains": {
                    "net": {
                        "nodes": "**",
                        "spf_delay": 10,
                        "controller_delay": 1000,
                        "forwarding": {
                            "routing": "shortest_paths",
                            "admission": "none",
                            "allocation": "weighted",
                            "edge_weights": "w",
                            "weights": {
                                "w": {
                                    "entries": [
                                        {"router": "S", "link": link, "value": value}
                                        for link, value in entries.items()
                                    ]
                                }
                            },
                        },
                        "meshes": {
                            "gold": {
                                "demands": "gold",
                                "count": 2,
                                "routing": "centralized_te",
                                "admission": "none",
                            }
                        },
                    }
                },
                "demands": {
                    "gold": {"source": "S", "destination": "T", "rate": 6},
                    "rest": {"source": "S", "destination": "T", "rate": 8},
                },
                "failures": {"cut": {"links": "AT", "effect": "down"}},
                "questions": {
                    "timed": {
                        "type": "loss_over_time",
                        "demands": "**",
                        "failures": "cut",
                        "horizon": 40000,
                    },
                    "gold": {
                        "type": "loss_over_time",
                        "demands": "gold",
                        "failures": "cut",
                        "horizon": 40000,
                    },
                },
            }
        )

    _, timed = answer(square({"SA": 3, "SB": 1}))
    # The IGP moves the 6 of rest on A at 20 + 10 + 50, the controller all of gold at 31050.
    losses = {name: loss.amount for name, loss in timed.lost_by_demand.items()}
    assert losses == {"rest": 6 * 80, "gold": 6 * 31050}
    # A gap in the vector stops the questions that use it, not the mesh.
    gap = square({"SA": 3})
    refused = run(gap, names="timed", workers=1)["timed"]
    assert refused.status == "refused"
    assert "router 'S' has weights but none for its next hop 'SB'" in str(
        refused.issues
    )
    alone = run(gap, names="gold", workers=1)["gold"].time_studies[0].runs[-1]
    assert alone.lost_by_demand["gold"].amount == 6 * 31050


def test_the_summary_names_the_largest_gap_of_a_plan(tmp_path):
    """Two heads ask for 14 and 8, and two paths of 10 have room for 20."""
    document = {
        "units": {"resolution": 1},
        "network": {
            "nodes": {name: {} for name in ("S1", "S2", "A", "M", "T")},
            "links": {
                "s1": {"ends": ["S1", "A"], "capacity": 100},
                "s2": {"ends": ["S2", "A"], "capacity": 100},
                "short": {"ends": ["A", "T"], "capacity": 10},
                "long1": {"ends": ["A", "M"], "capacity": 10},
                "long2": {"ends": ["M", "T"], "capacity": 10},
            },
        },
        "demands": {
            "one": {"source": "S1", "destination": "T", "rate": 14},
            "two": {"source": "S2", "destination": "T", "rate": 8},
        },
        "domains": {
            "net": {
                "nodes": "**",
                "forwarding": {"routing": "shortest_paths"},
                "meshes": {
                    "gold": {"demands": "**", "routing": "centralized_te", "count": 8}
                },
            }
        },
        "questions": {"fit": {"type": "placement", "demands": "**"}},
    }
    path = tmp_path / "gap.yaml"
    path.write_text(yaml.safe_dump(document))
    selection = StaticSelection(plan=True)
    live = run(nm.read_model(path), names="fit", outputs=selection)
    output = tmp_path / "gap.run.json"
    run_jobs([ModelJob("gap", path, output, names="fit", outputs=selection)])
    for result in (live, read_run(output)):
        assert answer_text(result, "fit") == [
            "control 20 of 22 Gb/s",
            "plan below demand: one, S1 to T, 13 of 14 Gb/s for the pair, 8 of 8 LSPs up "
            "(largest gap of 2)",
        ]
        (study,) = result["fit"].static_studies
        assert [
            (
                p.demand,
                p.sources,
                p.destination,
                p.pair_requested.amount,
                p.pair_planned.amount,
            )
            for p in study.judged_cases[0].lsp_plans
        ] == [("one", ("S1",), "T", 14, 13), ("two", ("S2",), "T", 8, 7)]
        (question,) = summary_view(result)["questions"]
        (summary,) = question["studies"]
        assert [
            (row["pair_requested"]["exact"], row["pair_planned"]["exact"])
            for row in summary["short_plans"]["largest"]
        ] == [("14/1", "13/1"), ("8/1", "7/1")]
    plain = run(nm.read_model(path), names="fit")
    record = tmp_path / "plain.run.json"
    run_jobs([ModelJob("plain", path, record, names="fit")])
    for result in (plain, read_run(record)):
        assert answer_text(result, "fit") == [
            "control 20 of 22 Gb/s",
            "plans of the LSPs not recorded: StaticSelection(plan=True) in outputs "
            "shows those below demand",
        ]
    # With the short way cut, the other one has room for 10. The healthy case comes first.
    document["failures"] = {"cut": {"links": "short", "effect": "down"}}
    document["questions"]["fit"]["failures"] = "cut"
    document["demands"]["one"]["rate"] = 12
    path.write_text(yaml.safe_dump(document))
    failed = run(nm.read_model(path), names="fit", outputs=selection)
    text = answer_text(failed, "fit")[1]
    assert text.startswith("plan below demand: one, S1 to T, ")
    assert text.endswith(" LSPs up, case 1 (largest gap of 2)")
    # Without meshes there is nothing to record.
    del document["domains"]["net"]["meshes"]
    path.write_text(yaml.safe_dump(document))
    plain = answer_text(run(nm.read_model(path), names="fit"), "fit")
    assert not any("plan" in line for line in plain)
