"""Hand-derived observations of the effective physical and logical topology."""

import subprocess
import sys
from dataclasses import FrozenInstanceError
from fractions import Fraction
from pathlib import Path
from typing import cast

import pytest
from netlab_model import (
    DirectionalColumns,
    Model,
    RequestNetwork,
    build_model,
    read_document,
    read_model,
)

import netlab
from netlab import ModelJob, StaticSelection, read_run, run, run_jobs
from netlab.results import Case, Quantity
from netlab.topology import (
    Carrier,
    CaseEffects,
    CircuitLoss,
    Demand,
    Direction,
    Node,
    Physical,
    Targets,
    topology,
)

ROOT = Path(__file__).resolve().parents[1]


def _model(document: str) -> Model:
    return build_model(read_document(document.encode(), name="<topology>"))


def _readme_document(variant: str) -> str:
    source = (ROOT / "README.md").read_text(encoding="utf-8")
    document = source.split("<<'YAML'\n", 1)[1].split("\nYAML\n", 1)[0]
    if variant == "upgraded":
        return document.replace("capacity: 100", "capacity: 200")
    if variant == "rerouted":
        return document.replace("via: south-route", "via: bypass")
    return document


@pytest.mark.parametrize(
    ("variant", "capacity", "carrier", "wires_over_duct"),
    [
        ("shared", 100, "south-route", (("a", "DC1", "PoP1"), ("b", "DC1", "PoP2"))),
        ("upgraded", 200, "south-route", (("a", "DC1", "PoP1"), ("b", "DC1", "PoP2"))),
        ("rerouted", 100, "bypass", (("a", "DC1", "PoP1"),)),
    ],
)
def test_readme_duct(variant, capacity, carrier, wires_over_duct):
    model = _model(_readme_document(variant))
    view = topology(model)
    assert view.case is view.effects is None
    assert tuple(view.physical) == (
        "Junction",
        "North",
        "South",
        "West",
        "bypass",
        "duct",
        "north-route",
        "north-tail",
        "south-route",
        "south-tail",
    )
    assert tuple(view.nodes) == ("DC1", "DC2", "PoP1", "PoP2")
    assert tuple(view.wires) == (
        ("a", "DC1", "PoP1"),
        ("b", "DC1", "PoP2"),
        ("c", "DC2", "PoP1"),
        ("d", "DC2", "PoP2"),
    )
    assert view.wires_over("duct") == wires_over_duct
    assert view.wires_over("south-route") == (
        () if variant == "rerouted" else (("b", "DC1", "PoP2"),)
    )
    assert view.wires_partly_over("duct") == ()
    assert view.physical["duct"] == Physical(
        address="duct",
        ends=("West", "Junction"),
        holder=None,
        children=(),
        segments=(),
        segment_of=("north-route", "south-route"),
        nodes=(),
        length=Quantity(Fraction(3), "km"),
    )
    assert view.physical["north-route"].segments == ("duct", "north-tail")
    assert view.physical["north-route"].length == Quantity(Fraction(20), "km")
    assert view.physical["bypass"].length == Quantity(Fraction(28), "km")
    assert view.physical["West"].nodes == ("DC1",)
    assert view.physical["Junction"].ends is None
    assert view.physical["Junction"].nodes == ()
    assert view.physical["Junction"].length is None
    assert view.nodes["DC2"] == Node(
        address="DC2",
        site=None,
        holder=None,
        is_leaf=True,
        wires=(("c", "DC2", "PoP1"), ("d", "DC2", "PoP2")),
        demands=("sync",),
    )
    assert view.demands["sync"] == Demand("sync", None, ("DC1",), ("DC2",))
    b = view.wires[("b", "DC1", "PoP2")]
    assert b.identity == ("b", "DC1", "PoP2")
    assert b.carriers == (Carrier(carrier, None),)
    assert b.directions == (
        Direction(
            ("b", "DC1", "PoP2"),
            ("b", "DC1", None),
            Fraction(1),
            Quantity(Fraction(capacity), "Gb/s"),
            None,
        ),
        Direction(
            ("b", "PoP2", "DC1"),
            ("b", "PoP2", None),
            Fraction(1),
            Quantity(Fraction(capacity), "Gb/s"),
            None,
        ),
    )
    assert view.wires[("d", "DC2", "PoP2")].carriers == ()
    with pytest.raises(KeyError) as error:
        view.wires_over("unknown")
    assert error.value.args == ("unknown",)

    healthy, cut = run(model, workers=1, names="/duct-cut")["duct-cut"].cases
    assert topology(model, case=healthy).effects == CaseEffects()
    selected = topology(model, case=cut)
    assert selected.case is cut
    assert (cut.question, cut.study, cut.state, cut.index) == (
        "duct-cut",
        "duct-down",
        (),
        1,
    )
    assert selected.effects == CaseEffects(down=Targets(wires=wires_over_duct))
    delivered = 80 if variant == "rerouted" else 0
    assert cut.delivered["sync"] == Quantity(Fraction(delivered), "Gb/s")


def test_two_plane_parallel_wires():
    view = topology(
        read_model(ROOT / "experiments" / "dc_bb_interconnect" / "network.yaml")
    )
    assert not view.physical
    assert all(node.site is None for node in view.nodes.values())
    assert len(view.wires) == 8
    for plane in ("1", "2"):
        a, b = f"bb-a{plane}", f"bb-b{plane}"
        assert view.nodes[a].wires == (
            (f"access-a{plane}", a, "dc-a"),
            (f"wan-a{plane}", a, b),
            (f"wan-b{plane}", a, b),
        )
        for link, capacity in ((f"wan-a{plane}", 100), (f"wan-b{plane}", 50)):
            directions = view.wires[(link, a, b)].directions
            assert tuple(direction.identity for direction in directions) == (
                (link, a, b),
                (link, b, a),
            )
            assert (
                tuple(direction.capacity for direction in directions)
                == (Quantity(Fraction(capacity), "Gb/s"),) * 2
            )
    assert view.demands["east"].sources == ("dc-a",)
    assert view.demands["east"].destinations == ("dc-b",)
    assert view.demands["west"].sources == ("dc-b",)
    assert view.demands["west"].destinations == ("dc-a",)


def test_expanded_wires_and_demand_endpoints():
    model = _model("""
units: {rate: Mb/s, resolution: 0.125}
network:
  nodes:
    P: {nodes: {router: {expand: {vars: [{region: [left, right]}]}}}}
    X: {}
    T: {}
  links:
    fan: {ends: [P/router, X], capacity: 11}
    xt: {ends: [X, T], capacity: {X: 15.125, T: 3}, metric: {T: 5, X: 2}, delay: {T: 0, X: 0.1}}
domains:
  left: {nodes: 'P/router[left]', forwarding: {routing: shortest_paths}}
  right: {nodes: 'P/router[right]', forwarding: {routing: shortest_paths}}
demands:
  pair:
    demands:
      left: {source: 'P/router[left]', destination: T, rate: 2.125}
      right: {source: 'P/router[right]', destination: T, rate: 7.25}
failures:
  direction: {links: fan, from: X, any: 1}
  whole: {links: fan, any: 1}
questions:
  fit: {type: placement, demands: pair, failures: [direction, whole]}
""")
    view = topology(model)
    left, right = "P/router[left]", "P/router[right]"
    assert tuple(view.nodes) == ("P", left, right, "T", "X")
    assert view.nodes["P"] == Node("P", None, None, False, (), ())
    assert tuple(view.wires) == (
        ("fan", left, "X"),
        ("fan", right, "X"),
        ("xt", "T", "X"),
    )
    assert view.nodes["T"].demands == ("pair/left", "pair/right")
    for node, demand in ((left, "pair/left"), (right, "pair/right")):
        assert view.nodes[node] == Node(
            node, None, "P", True, (("fan", node, "X"),), (demand,)
        )
        forward, reverse = view.wires[("fan", node, "X")].directions
        assert (forward.identity, forward.load_key) == (("fan", node, "X"),) * 2
        assert (reverse.identity, reverse.load_key) == (("fan", "X", node),) * 2
        assert view.demands[demand] == Demand(demand, "pair", (node,), ("T",))
    assert view.demands["pair"] == Demand("pair", None, (), ())
    assert view.wires[("xt", "T", "X")].directions == (
        Direction(
            ("xt", "T", "X"),
            ("xt", "T", None),
            Fraction(5),
            Quantity(Fraction(3), "Mb/s"),
            Quantity(Fraction(0), "s"),
        ),
        Direction(
            ("xt", "X", "T"),
            ("xt", "X", None),
            Fraction(2),
            Quantity(Fraction(121, 8), "Mb/s"),
            Quantity(Fraction(1, 10), "s"),
        ),
    )
    cases = run(model, workers=1, outputs=StaticSelection(loads=True))["fit"].cases
    case = next(case for case in cases if case.study == "direction" and case.index == 0)
    xt = view.wires[("xt", "T", "X")].directions[1]
    for domain, node, other, rate in (
        ("left", left, right, Fraction(17, 8)),
        ("right", right, left, Fraction(29, 4)),
    ):
        scoped = case.loads[("domain", domain)]
        fan = view.wires[("fan", node, "X")].directions[0]
        other_fan = view.wires[("fan", other, "X")].directions[0]
        assert scoped[fan.load_key] == scoped[xt.load_key] == Quantity(rate, "Mb/s")
        assert scoped[other_fan.load_key] == Quantity(Fraction(0), "Mb/s")
    assert [
        topology(model, case=case).effects
        for case in cases
        if case.study == "direction" and case.index > 0
    ] == [
        CaseEffects(down=Targets(directions=(("fan", "X", node),)))
        for node in (left, right)
    ]
    assert [
        topology(model, case=case).effects
        for case in cases
        if case.study == "whole" and case.index > 0
    ] == [
        CaseEffects(down=Targets(wires=(("fan", node, "X"),))) for node in (left, right)
    ]


def test_ordered_nested_routes_and_circuits():
    view = topology(
        _model("""
units: {time: ms, length: m}
physical:
  East: {}
  West: {}
  Mid: {}
  tail: {ends: [Mid, East], delay: 1, length: 1.2}
  z-duct: {ends: [West, Mid], delay: 0.5, length: 0.1}
  red: {segments: [z-duct, tail]}
  red-route: {segments: [red]}
  blue-tail: {ends: [Mid, East], delay: 1}
  blue: {segments: [z-duct, blue-tail]}
  site: {physical: {room: {}}}
  sheath: {ends: [West, East], length: 4.1, physical: {core: {}, loose: {length: 0}}}
network:
  nodes: {A: {location: West}, C: {location: East}, spare: {location: site/room}}
  links:
    wire: {ends: [A, C], capacity: {A: 9, C: 6}, via: {red-route: 2, blue: 1}}
""")
    )
    wire = ("wire", "A", "C")
    assert view.physical["red-route"].ends == ("West", "East")
    assert view.physical["red-route"].segments == ("red",)
    assert view.physical["red-route"].length == Quantity(Fraction(13, 10), "m")
    assert view.physical["red"].length == Quantity(Fraction(13, 10), "m")
    assert view.physical["red"].segments == ("z-duct", "tail")
    assert view.physical["z-duct"].length == Quantity(Fraction(1, 10), "m")
    assert view.physical["z-duct"].segment_of == ("blue", "red")
    for physical in ("z-duct", "tail", "red", "red-route", "blue"):
        assert view.wires_over(physical) == (wire,)
    assert view.wires_over("Mid") == ()
    assert view.wires[wire].carriers == (Carrier("blue", 1), Carrier("red-route", 2))
    assert (
        tuple(d.delay for d in view.wires[wire].directions)
        == (Quantity(Fraction(3, 2), "ms"),) * 2
    )
    assert view.physical["site"].children == ("site/room",)
    assert view.physical["site/room"].holder == "site"
    assert view.physical["site/room"].nodes == ("spare",)
    assert view.nodes["spare"].site == "site/room"
    assert view.physical["sheath"].children == ("sheath/core", "sheath/loose")
    core = view.physical["sheath/core"]
    assert core.ends == ("West", "East")
    assert core.holder == "sheath"
    assert core.length == Quantity(Fraction(41, 10), "m")
    assert view.physical["sheath/loose"].length == Quantity(Fraction(0), "m")


@pytest.mark.parametrize("bypass", [False, True])
def test_duct_holds_sibling_carriers(bypass):
    document = """
units: {resolution: 1}
physical:
  north: {}
  south: {}
  duct: {ends: [north, south], physical: {alpha: {}, beta: {}}}
  bypass: {ends: [north, south]}
network:
  nodes: {N: {location: north}, S: {location: south}}
  links:
    secondary: {ends: [N, S], capacity: 35, via: duct/beta}
    primary: {ends: [N, S], capacity: 45, via: duct/alpha}
domains:
  transport: {nodes: '**', forwarding: {routing: centralized_te, admission: controlled, source_allocation: optimized}}
demands:
  replication: {source: N, destination: S, rate: 80}
failures:
  splice: {physical: duct/alpha}
questions:
  placement: {type: placement, demands: replication, failures: splice}
"""
    if bypass:
        document = document.replace("via: duct/beta", "via: bypass")
    model = _model(document)
    view = topology(model)
    primary = ("primary", "N", "S")
    secondary = ("secondary", "N", "S")
    duct_wires = (primary,) if bypass else (primary, secondary)
    assert view.wires_over("duct") == duct_wires
    assert view.wires_over("duct/alpha") == (primary,)
    assert view.wires_over("duct/beta") == (() if bypass else (secondary,))
    assert view.wires_over("bypass") == ((secondary,) if bypass else ())
    assert view.physical_for(primary) == ("duct/alpha", "duct")
    assert view.physical_for(secondary) == (
        ("bypass",) if bypass else ("duct/beta", "duct")
    )

    _, splice = run(model, workers=1)["placement"].cases
    selected = topology(model, case=splice)
    assert selected.wires_over("duct") == duct_wires
    assert selected.effects == CaseEffects(down=Targets(wires=(primary,)))


def test_deep_containment_reaches_routes_without_reaching_other_segments():
    view = topology(
        _model("""
physical:
  West: {}
  Mid: {}
  East: {}
  duct:
    ends: [West, Mid]
    physical:
      sleeve: {physical: {fibre: {}}}
  tail: {ends: [Mid, East]}
  route: {segments: [duct/sleeve/fibre, tail]}
  wrapper: {segments: [route]}
network:
  nodes: {A: {location: West}, C: {location: East}, M: {location: Mid}}
  links:
    z-tail: {ends: [M, C], capacity: 10, via: tail}
    m-local: {ends: [A, M], capacity: 10, via: duct/sleeve/fibre}
    a-route: {ends: [A, C], capacity: 20, via: {route: 1, wrapper: 1}}
""")
    )
    long_wire = ("a-route", "A", "C")
    local_wire = ("m-local", "A", "M")
    tail_wire = ("z-tail", "C", "M")
    for physical in ("duct", "duct/sleeve", "duct/sleeve/fibre"):
        assert view.wires_over(physical) == (long_wire, local_wire)
    assert view.wires_over("wrapper") == (long_wire,)
    assert view.wires_over("tail") == (long_wire, tail_wire)
    assert view.physical_for(local_wire) == (
        "duct/sleeve/fibre",
        "duct/sleeve",
        "duct",
    )
    assert view.physical_for(long_wire) == (
        "route",
        "wrapper",
        "duct/sleeve/fibre",
        "tail",
        "duct/sleeve",
        "duct",
    )
    assert view.physical_for(tail_wire) == ("tail",)
    for wire_id in (long_wire, local_wire, tail_wire):
        assert set(view.physical_for(wire_id)) == {
            entry for entry in view.physical if wire_id in view.wires_over(entry)
        }


def test_empty_exact_and_read_only():
    view = topology(build_model({}))
    assert view.physical == view.nodes == view.wires == view.demands == {}

    model = _model("""
physical:
  east: {}
  west: {}
  route: {ends: [west, east], length: 2}
network:
  nodes: {a: {}, b: {}}
  links:
    wide: {ends: [a, b], capacity: 9007199254740993}
    zero: {ends: [a, b], capacity: 0}
""")
    view = topology(model)
    assert view.physical["route"].length == Quantity(Fraction(2), "km")
    assert tuple(view.wires) == (("wide", "a", "b"), ("zero", "a", "b"))
    for link, capacity in (("wide", 9007199254740993), ("zero", 0)):
        assert (
            tuple(d.capacity for d in view.wires[(link, "a", "b")].directions)
            == (Quantity(Fraction(capacity), "Gb/s"),) * 2
        )
    with pytest.raises(TypeError):
        cast(dict[str, Node], view.nodes)["a"] = view.nodes["b"]
    node = view.nodes["a"]
    with pytest.raises(FrozenInstanceError):
        type(node).__setattr__(node, "site", "elsewhere")
    assert topology(model).nodes["a"] == node

    with pytest.raises(
        TypeError, match=r"^topology: model must be a netlab_model\.Model$"
    ):
        topology(cast(Model, {}))


def test_static_effects_keep_distinct_targets():
    model = _model("""
units: {time: ms, resolution: 0.5}
physical:
  West: {}
  East: {}
  red: {ends: [West, East], delay: 1.5}
  blue: {ends: [West, East], delay: 1.5}
network:
  nodes: {A: {location: West}, C: {location: East}}
  links:
    wire: {ends: [A, C], capacity: {A: 9, C: 6}, via: {red: 2, blue: 1}}
domains:
  net: {nodes: '**', forwarding: {routing: shortest_paths}, drain: {hard: exclude, soft: {metric: 100}}}
demands:
  d: {source: A, destination: C, rate: 4}
failures:
  endpoint: {nodes: C}
  combined: {physical: [red, blue], any: all}
  partial: {physical: red}
  drop: {links: wire, from: A, effect: drop}
maintenance:
  hard: {select: {links: wire}, phases: [{drain: hard}]}
  soft: {select: {links: wire, from: C}, phases: [{drain: soft}]}
questions:
  damaged: {type: placement, demands: d, failures: [endpoint, combined, drop]}
  partial: {type: placement, demands: d, failures: partial, max_delay: 2}
  maintained: {type: placement, demands: d, maintenance: [hard, soft]}
""")
    result = run(model, workers=1)
    wire = ("wire", "A", "C")
    assert {
        case.study: topology(model, case=case).effects
        for case in result["damaged"].cases
        if case.index == 1
    } == {
        "endpoint": CaseEffects(down=Targets(nodes=("C",), wires=(wire,))),
        "combined": CaseEffects(down=Targets(wires=(wire,))),
        "drop": CaseEffects(drop=Targets(directions=(("wire", "A", "C"),))),
    }

    _, damaged = result["partial"].cases
    view = topology(model, case=damaged)
    assert view.effects == CaseEffects(circuit_losses=(CircuitLoss(wire, "red", 2),))
    assert view.wires[wire].directions[0].capacity == Quantity(Fraction(9), "Gb/s")
    (delay,) = damaged.delay_within
    assert delay.limit == Quantity(Fraction(2), "ms")
    assert delay.within == damaged.delivered["d"] == Quantity(Fraction(3), "Gb/s")

    # Hard drain covers both senders and takes precedence over the C drain.
    assert [
        (tuple(task[0] for task in case.state), topology(model, case=case).effects)
        for case in result["maintained"].cases
    ] == [
        ((), CaseEffects()),
        (("hard",), CaseEffects(hard_drain=Targets(wires=(wire,)))),
        (("soft",), CaseEffects(soft_drain=Targets(directions=(("wire", "C", "A"),)))),
        (("hard", "soft"), CaseEffects(hard_drain=Targets(wires=(wire,)))),
    ]


def test_case_binding_after_reopening(tmp_path):
    source = tmp_path / "shared.yaml"
    source.write_text(_readme_document("shared"), encoding="utf-8")
    record = tmp_path / "shared.run.json"
    job = ModelJob("shared", source, record, names="/duct-cut", workers=1)
    published = run_jobs([job])["shared"]
    reopened = read_run(record)
    assert published.model is not None and reopened.model is not None
    assert published.model is not reopened.model
    saved = reopened["duct-cut"].cases[1]
    fresh = published["duct-cut"].cases[1]
    view = topology(reopened.model, case=saved)
    expected = CaseEffects(
        down=Targets(wires=(("a", "DC1", "PoP1"), ("b", "DC1", "PoP2")))
    )
    assert view.case is saved
    assert view.effects == topology(published.model, case=fresh).effects == expected
    assert saved.delivered["sync"] == Quantity(Fraction(0), "Gb/s")
    assert saved.causes == (
        {
            "failure": "duct-down",
            "effect": "down",
            "element": {"physical": "duct"},
        },
    )

    reopened_again = read_run(record)
    assert reopened_again.model is not None
    for other in (
        reopened_again.model,
        read_model(source),
        _model(_readme_document("upgraded")),
    ):
        with pytest.raises(
            ValueError, match=r"^topology: case belongs to a different model$"
        ):
            topology(other, case=saved)
    with pytest.raises(
        TypeError, match=r"^topology: case must be a netlab\.Case or None$"
    ):
        topology(reopened.model, case=cast(Case, {}))
    assert view.effects is not None
    down = view.effects.down
    with pytest.raises(FrozenInstanceError):
        type(down).__setattr__(down, "wires", ())

    script = """
import sys
from pathlib import Path

source = Path(sys.argv[1])
sys.path.insert(0, str(source.parents[1]))
import netlab

assert Path(netlab.__file__).resolve() == source
execution = {"ngraph", "netgraph_core", "netlab_sim", "netlab_topogen", "pebble", "networkx", "cairosvg"}
loaded = (execution | {"netlab_model", "netlab.jobs"}) & sys.modules.keys()
assert not loaded, loaded

from netlab import read_run, topology
reopened = read_run(sys.argv[2])
cut = reopened["duct-cut"].cases[1]
view = topology(reopened.model, case=cut)
assert view.wires_over("duct") == view.effects.down.wires == (
    ("a", "DC1", "PoP1"), ("b", "DC1", "PoP2")
)
assert cut.delivered["sync"].amount == 0
assert "netlab_model" in sys.modules
loaded = execution & sys.modules.keys()
assert not loaded, loaded
"""
    reader = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            script,
            str(Path(netlab.__file__).resolve()),
            str(record),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert reader.returncode == 0, reader.stderr


def test_stale_forwarding_has_distinct_readings_with_the_same_effects():
    model = read_model(ROOT / "tests" / "data" / "models" / "placement_diamond.yaml")
    result = run(model, names=("cut", "stale"), workers=1)
    cut, stale = result["cut"].cases[1], result["stale"].cases[1]
    assert (
        topology(model, case=cut).effects
        == topology(model, case=stale).effects
        == CaseEffects(down=Targets(wires=(("bd", "B", "D"),)))
    )
    assert cut.delivered["d"] == Quantity(Fraction(10), "Gb/s")
    assert stale.delivered["d"] == Quantity(Fraction(5), "Gb/s")


def test_case_switches_share_structure_and_defer_exact_delay(monkeypatch):
    document = """
units: {time: ms, resolution: 1}
physical:
  west: {}
  east: {}
  duct: {ends: [west, east]}
network:
  nodes: {A: {location: west}, B: {location: east}, C: {}}
  links:
    near: {ends: [A, B], capacity: 10, delay: {A: 0, B: 0.1}, via: duct}
    far: {ends: [B, C], capacity: 10}
domains: {net: {nodes: '**', forwarding: {routing: shortest_paths}}}
demands: {flow: {source: A, destination: C, rate: 3}}
failures: {cut: {physical: duct}}
questions: {placement: {type: placement, demands: flow, failures: cut}}
"""
    model = _model(document)
    healthy, cut = run(model, workers=1)["placement"].cases
    _, foreign = run(_model(document), workers=1)["placement"].cases
    original_delay = RequestNetwork.delay
    reads = []

    def observe_delay(network: RequestNetwork) -> DirectionalColumns:
        reads.append(network)
        return original_delay.__get__(network)

    monkeypatch.setattr(RequestNetwork, "delay", property(observe_delay))

    base = topology(model)
    near, far = ("near", "A", "B"), ("far", "B", "C")
    assert tuple(base.wires) == tuple(base.wires.keys()) == (far, near)
    assert near in base.wires and ("unknown", "A", "C") not in base.wires
    assert base.wires.get(("unknown", "A", "C")) is None
    assert base.wires_over("duct") == (near,)
    assert base.physical_for(near) == ("duct",)
    assert base.physical_for(far) == ()
    missing = ("unknown", "A", "C")
    with pytest.raises(KeyError) as error:
        base.physical_for(missing)
    assert error.value.args == (missing,)
    summary = base.wire_summary(near)
    assert (summary.identity, summary.carriers) == (near, (Carrier("duct", None),))
    assert [
        (d.identity, d.load_key, d.metric, d.capacity) for d in summary.directions
    ] == [
        (
            ("near", "A", "B"),
            ("near", "A", None),
            Fraction(1),
            Quantity(Fraction(10), "Gb/s"),
        ),
        (
            ("near", "B", "A"),
            ("near", "B", None),
            Fraction(1),
            Quantity(Fraction(10), "Gb/s"),
        ),
    ]
    assert all(not hasattr(d, "delay") for d in summary.directions)

    intact = base.with_case(healthy)
    failed = intact.with_case(cut)
    cleared = failed.with_case(None)
    assert intact.case is healthy and intact.effects == CaseEffects()
    assert failed.case is cut and failed.effects == CaseEffects(
        down=Targets(wires=(near,))
    )
    assert base.case is base.effects is cleared.case is cleared.effects is None
    for selected in (intact, failed, cleared):
        assert selected.wires is base.wires
        assert selected.physical is base.physical
        assert selected.nodes is base.nodes
        assert selected.demands is base.demands
        assert selected.wire_summary(near) is summary
    with pytest.raises(ValueError, match="case belongs to a different model"):
        base.with_case(foreign)
    assert not reads

    exact = failed.wires[near]
    assert tuple(d.delay for d in exact.directions) == (
        Quantity(Fraction(0), "ms"),
        Quantity(Fraction(1, 10), "ms"),
    )
    assert base.wires[near] is exact
    assert tuple(d.delay for d in cleared.wires[far].directions) == (None, None)
    assert len(reads) == 1


def test_wide_structure_does_not_read_delay_for_counts_or_selection(monkeypatch):
    def no_delay(network: RequestNetwork) -> DirectionalColumns:
        raise AssertionError("structural browsing requested propagation delay")

    monkeypatch.setattr(RequestNetwork, "delay", property(no_delay))
    names = tuple(f"leaf{i:03}" for i in range(128))
    base = topology(
        build_model(
            {
                "network": {
                    "nodes": {"hub": {}, **{name: {} for name in names}},
                    "links": {
                        f"wire-{name}": {"ends": [name, "hub"], "capacity": 7}
                        for name in names
                    },
                },
            }
        )
    )
    wire = ("wire-leaf127", "hub", "leaf127")
    assert len(base.wires) == len(base.nodes["hub"].wires) == 128
    assert base.nodes["leaf127"].wires == (wire,)
    assert base.wire_summary(wire).identity == wire
