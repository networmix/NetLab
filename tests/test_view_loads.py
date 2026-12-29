"""Case readings and evidence pages: loads by scope, losses, causes and continuation."""

import json
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType

import pytest
import yaml
from netlab_model import build_model

from netlab import ModelJob, StaticSelection, read_run, run, run_jobs, topology, views
from netlab._case_facts import fact_page
from netlab._view_graph import cause_target
from netlab.views import (
    RunExplorer,
    case_view,
    facts,
    preview_topology_view,
    topology_view,
)
from tests.record_samples import viewed_cases_of
from tests.test_jobs import _snap

_MODELS = Path(__file__).parent / "data/models"
_LOADS = StaticSelection(loads=True)


def _forwarding(nodes="**"):
    return {"nodes": nodes, "forwarding": {"routing": "shortest_paths"}}


def _publish(tmp_path, name, model, **options):
    job = ModelJob(
        name,
        model,
        tmp_path / f"{name}.run.json",
        outputs=_LOADS,
        workers=1,
        **options,
    )
    run_jobs([job])
    return read_run(job.output)


def _live(model):
    return run(build_model(model), workers=1, outputs=_LOADS)


def _keys(value):
    if isinstance(value, dict):
        yield from value
        for item in value.values():
            yield from _keys(item)
    elif isinstance(value, list):
        for item in value:
            yield from _keys(item)


def _check_loads(reading):
    """Condition 14: shown, received and continuation counts agree."""
    scopes = reading["scopes"]
    assert scopes["total"] == len(scopes["items"]) + scopes["not_received"]
    assert (scopes["continuation"] is None) == (scopes["not_received"] == 0)
    coverage = reading["coverage"]
    if coverage is None:
        assert reading["value"] is reading["scope"] is reading["continuation"] is None
        return
    assert coverage["received"] == len(reading["value"])
    assert coverage["shown"] == coverage["received"] + coverage["not_received"]
    assert (reading["continuation"] is None) == (coverage["not_received"] == 0)


def _directions(model):
    view = topology(model)
    return [
        list(direction.identity)
        for key in view.wires
        for direction in view.wire_summary(key).directions
    ]


def _hub():
    """One scope over 96 wires between two hubs and 48 leaves: 192 directions."""
    return {
        "units": {"rate": "Gb/s", "resolution": 1},
        "network": {
            "nodes": {"hub": {"count": 2}, "leaf": {"count": 48}},
            "links": {"up": {"ends": ["hub", "leaf"], "capacity": 400}},
        },
        "domains": {"net": _forwarding()},
        "demands": {"d": {"source": "hub[1]", "destination": "leaf[41]", "rate": 100}},
        "questions": {"probe": {"type": "placement", "demands": "d"}},
    }


def _pages(read, **options):
    rows, offset, total = [], options.pop("offset", 0), None
    while total is None or offset < total:
        page = read(offset=offset, limit=64, **options)
        assert page["offset"] + len(page["items"]) <= page["total"]
        rows.extend(page["items"])
        offset, total = offset + len(page["items"]), page["total"]
    return rows


def test_one_scope_covers_every_shown_direction_without_load_keys(tmp_path):
    """Condition 2: all 192 directions arrive, named by direction and wire."""
    published = _publish(tmp_path, "hub", _hub())
    explorer = RunExplorer(published)
    frame = explorer.case("probe", 0)
    live = case_view(_live(_hub())["probe"], 0, include_topology=True)
    for name in ("loads", "demands", "causes"):
        assert live[name] == frame[name]
    assert frame["navigation"]["mode"] == "full"

    loads = frame["loads"]
    _check_loads(loads)
    scope = {"kind": "domain", "address": "net"}
    assert loads["scope"] == scope
    assert loads["coverage"] == {"shown": 192, "received": 192, "not_received": 0}
    assert loads["scopes"]["items"] == [{"scope": scope, "nonzero": 1}]
    model = published["probe"].cases[0].model
    assert [row["direction"] for row in loads["value"]] == _directions(model)
    (loaded,) = [row for row in loads["value"] if row["amount"]["exact"] != "0/1"]
    assert loaded == {
        "direction": ["up", "hub[1]", "leaf[41]"],
        "wire": ["up", "hub[1]", "leaf[41]"],
        "amount": {"exact": "100/1", "approx": 100.0, "unit": "Gb/s"},
        "capacity": {"exact": "400/1", "approx": 400.0, "unit": "Gb/s"},
        "configured": {"exact": "400/1", "approx": 400.0, "unit": "Gb/s"},
        "utilization": {
            "status": "observed",
            "value": {"exact": "1/4", "approx": 0.25, "unit": None},
            "basis": "in_force",
            "scope": scope,
        },
    }
    assert loads["value"][1]["utilization"]["value"]["exact"] == "0/1"

    complete = case_view(published["probe"], 0)["loads"]
    assert complete["value"] == loads["value"]
    page = explorer.facts("probe", 0, section="load_directions", scope=scope)
    assert page == facts(published["probe"], 0, section="load_directions", scope=scope)
    assert page["total"] == 192 and page["items"] == loads["value"][:32]
    responses = (
        frame,
        complete,
        page,
        explorer.facts("probe", 0, section="load_scopes"),
        topology_view(topology(model)),
        preview_topology_view(model),
    )
    assert not any("load_key" in _keys(response) for response in responses)


def test_byte_budget_continues_directions_on_the_evidence_page(tmp_path, monkeypatch):
    """Condition 13: cut rows continue through facts in the same order."""
    published = _publish(tmp_path, "hub", _hub())
    complete = case_view(published["probe"], 0)["loads"]["value"]
    whole = RunExplorer(published).case("probe", 0)
    rest = {
        key: value
        for key, value in whole.items()
        if key not in ("topology", "groups", "parallels", "navigation")
    }
    used = views._encoded_size({**rest, "loads": None}, 2**40)
    budget = used + 6000
    monkeypatch.setattr(views, "_PAGE_BYTES", budget)
    explorer = RunExplorer(published)
    frame = explorer.case("probe", 0)
    assert frame["navigation"] == whole["navigation"]
    loads = frame["loads"]
    _check_loads(loads)
    received = loads["coverage"]["received"]
    assert 0 < received < 192 and loads["value"] == complete[:received]
    # The loaded direction hub[1] to leaf[41] is row 80, cut from the reading,
    # yet the summaries count it.
    assert received <= 80
    assert frame["groups"] == whole["groups"]
    assert frame["topology"]["nodes"] == whole["topology"]["nodes"]
    (hubs,) = [group for group in frame["groups"] if group["label"] == "hub"]
    assert [(item["wires"], item["loaded"]) for item in hubs["between"]] == [(96, 1)]
    detail = {
        key: value
        for key, value in frame.items()
        if key not in ("topology", "groups", "parallels", "navigation")
    }
    assert views._encoded_size(detail, budget) is not None
    continuation = loads["continuation"]
    assert continuation == {
        "section": "load_directions",
        "scope": loads["scope"],
        "offset": received,
    }

    def read(**options):
        return explorer.facts("probe", 0, section=continuation["section"], **options)

    assert (
        loads["value"] + _pages(read, scope=loads["scope"], offset=received) == complete
    )

    # A neighborhood reads its own wires in model order with the same rows.
    monkeypatch.setattr(views.Graph, "_small", lambda graph: False)
    focus = {"kind": "node", "id": "leaf[41]"}
    near = RunExplorer(published).case("probe", 0, focus=focus)
    shown = [wire["identity"] for wire in near["topology"]["wires"]]
    assert near["loads"]["coverage"]["shown"] == 2 * len(shown) > 0
    assert near["loads"]["value"] == [row for row in complete if row["wire"] in shown]


def _scopes(count, rate=3):
    """Each domain forwards its own source to a shared sink over its own link."""
    nodes = {f"s{i}": {} for i in range(1, count + 1)}
    return {
        "units": {"rate": "Gb/s", "resolution": 1},
        "network": {
            "nodes": {**nodes, "T": {}},
            "links": {
                f"l{i}": {"ends": [f"s{i}", "T"], "capacity": 10}
                for i in range(1, count + 1)
            },
        },
        "domains": {f"d{i}": _forwarding([f"s{i}", "T"]) for i in range(1, count + 1)},
        "demands": {
            f"e{i}": {"source": f"s{i}", "destination": "T", "rate": rate}
            for i in range(1, count + 1)
        },
        "questions": {
            "probe": {
                "type": "placement",
                "demands": [f"e{i}" for i in range(1, count + 1)],
            }
        },
    }


def _paired_scopes():
    """Two scopes, each over one wire from the family s to t[1]."""
    return {
        "units": {"rate": "Gb/s", "resolution": 1},
        "network": {
            "nodes": {"s": {"count": 2}, "t": {"count": 2}},
            "links": {
                f"l{i}": {"ends": [f"s[{i}]", "t[1]"], "capacity": 10} for i in (1, 2)
            },
        },
        "domains": {f"d{i}": _forwarding([f"s[{i}]", "t[1]"]) for i in (1, 2)},
        "demands": {
            f"e{i}": {"source": f"s[{i}]", "destination": "t[1]", "rate": 3}
            for i in (1, 2)
        },
        "questions": {"probe": {"type": "placement", "demands": ["e1", "e2"]}},
    }


def test_summaries_count_loads_of_the_selected_scope_only(tmp_path):
    """С7: no scope gives null, a scope counts its own nonzero wires, zero is observed."""
    published = _publish(tmp_path, "paired", _paired_scopes())
    explorer = RunExplorer(published)

    def loaded(view):
        nodes = {node["address"]: node["between"] for node in view["topology"]["nodes"]}
        (group,) = [group for group in view["groups"] if group["label"] == "s"]
        return (
            [item["loaded"] for item in group["between"]],
            [item["loaded"] for name in ("s[1]", "s[2]") for item in nodes[name]],
        )

    unchosen = explorer.case("probe", 0)
    assert unchosen["loads"]["scope"] is None
    assert loaded(unchosen) == ([None], [None, None])
    for index, expected in ((1, [1, 0]), (2, [0, 1])):
        scope = {"kind": "domain", "address": f"d{index}"}
        view = explorer.case("probe", 0, scope=scope)
        assert loaded(view) == ([1], expected)
        assert view["navigation"] == unchosen["navigation"]
        live = case_view(
            _live(_paired_scopes())["probe"], 0, include_topology=True, scope=scope
        )
        assert (live["groups"], live["topology"]) == (view["groups"], view["topology"])

    # Without requested loads, nothing is observed.
    model = build_model(_paired_scopes())
    unrequested = case_view(run(model, workers=1)["probe"], 0, include_topology=True)
    assert unrequested["loads"]["status"] == "not_requested"
    assert loaded(unrequested) == ([None], [None, None])


def test_each_scope_is_read_alone_and_the_choice_keeps_the_frame(tmp_path):
    """Condition 7: a zero in one scope and 3 Gb/s in another, never a sum."""
    published = _publish(tmp_path, "two", _scopes(2))
    explorer = RunExplorer(published)
    first, second = ({"kind": "domain", "address": f"d{i}"} for i in (1, 2))
    unchosen = explorer.case("probe", 0)
    loads = unchosen["loads"]
    _check_loads(loads)
    assert (loads["scope"], loads["coverage"], loads["value"]) == (None, None, None)
    assert loads["scopes"]["items"] == [
        {"scope": first, "nonzero": 1},
        {"scope": second, "nonzero": 1},
    ]
    direction = ["l2", "s2", "T"]
    readings = {}
    for scope in (first, second):
        view = explorer.case("probe", 0, scope=scope)
        assert view["topology"] == unchosen["topology"]
        assert view["navigation"] == unchosen["navigation"]
        _check_loads(view["loads"])
        assert view["loads"]["scope"] == scope
        (row,) = [
            row for row in view["loads"]["value"] if row["direction"] == direction
        ]
        readings[scope["address"]] = row["amount"]["exact"]
        assert row["utilization"]["scope"] == scope
        live = case_view(
            _live(_scopes(2))["probe"], 0, include_topology=True, scope=scope
        )
        assert live["loads"] == view["loads"]
        page = explorer.facts("probe", 0, section="load_directions", scope=scope)
        assert page["items"] == view["loads"]["value"]
    assert readings == {"d1": "0/1", "d2": "3/1"}
    every = explorer.facts("probe", 0, section="load_directions")
    assert every["total"] == 8
    assert [row["utilization"]["scope"] for row in every["items"]] == [first] * 4 + [
        second
    ] * 4

    for scope, message in (
        ({"kind": "domain", "address": "d9"}, "no such load scope"),
        ({"kind": "area", "address": "d1"}, "kind domain or mesh"),
        ({"kind": "domain"}, "kind domain or mesh"),
        ("d1", "kind domain or mesh"),
    ):
        with pytest.raises(ValueError, match=message):
            explorer.case("probe", 0, scope=scope)
        with pytest.raises(ValueError, match=message):
            explorer.facts("probe", 0, section="load_directions", scope=scope)
    with pytest.raises(ValueError, match="Only directional load pages"):
        explorer.facts("probe", 0, section="load_scopes", scope=first)


def test_seventeen_scopes_continue_on_the_scope_page(tmp_path):
    """Condition 7: the 17th scope is marked not received rather than zero."""
    published = _publish(tmp_path, "many", _scopes(17))
    explorer = RunExplorer(published)
    loads = explorer.case("probe", 0)["loads"]
    _check_loads(loads)
    scopes = loads["scopes"]
    assert (scopes["total"], scopes["not_received"], len(scopes["items"])) == (
        17,
        1,
        16,
    )
    assert scopes["continuation"] == {
        "section": "load_scopes",
        "focus": None,
        "offset": 16,
    }
    page = explorer.facts("probe", 0, section="load_scopes")
    assert page["items"][:16] == scopes["items"]
    rest = explorer.facts("probe", 0, section="load_scopes", offset=16)
    # Scopes keep the model's order.
    (last,) = rest["items"]
    assert last == {"scope": page["items"][16]["scope"], "nonzero": 1}
    assert last["scope"] not in [item["scope"] for item in scopes["items"]]
    complete = case_view(published["probe"], 0)["loads"]["scopes"]
    assert complete["items"] == page["items"] and complete["continuation"] is None


def _losses():
    return {
        "units": {"rate": "Gb/s", "resolution": 0.5},
        "network": {
            "nodes": {"A": {}, "B": {}},
            "links": {"ab": {"ends": ["A", "B"], "capacity": 1}},
        },
        "domains": {"net": _forwarding()},
        "demands": {"d": {"source": "A", "destination": "B", "rate": 2.5}},
        "failures": {"cut": {"links": "ab"}},
        "questions": {
            "probe": {"type": "placement", "demands": "d", "failures": "cut"}
        },
    }


def _rate(text, approx):
    return {
        "status": "observed",
        "value": {"exact": text, "approx": approx, "unit": "Gb/s"},
    }


def test_lost_rates_apply_the_quantum_once(tmp_path):
    """Condition 5: three recorded units of 1/2 Gb/s read as 3/2 Gb/s."""
    published = _publish(tmp_path, "losses", _losses())
    record = json.loads((tmp_path / "losses.run.json").read_text())
    healthy, cut = viewed_cases_of(record, "probe")
    assert healthy["demands"][0]["lost_capacity_units"] == 3
    assert cut["demands"][0]["lost_path_units"] == 5
    live = _live(_losses())["probe"]
    for index, capacity, path in (
        (0, ("3/2", 1.5), ("0/1", 0.0)),
        (1, ("0/1", 0.0), ("5/2", 2.5)),
    ):
        (row,) = case_view(published["probe"], index)["demands"]["value"]
        assert row["lost_capacity"] == _rate(*capacity)
        assert row["lost_path"] == _rate(*path)
        assert (
            case_view(live, index)["demands"]
            == case_view(published["probe"], index)["demands"]
        )
        (page,) = facts(published["probe"], index, section="demand_readings")["items"]
        assert page == {key: value for key, value in row.items() if key != "leaves"}
    assert live.cases[0].lost_capacity == published["probe"].cases[0].lost_capacity


def test_replay_losses_are_inapplicable(tmp_path):
    """Condition 6: a replay has no loss breakdown and raises no error."""
    model = yaml.safe_load((_MODELS / "placement_diamond.yaml").read_text())
    model["questions"]["replayed"] = {
        **model["questions"]["cut"],
        "forwarding": {"table": "snap"},
    }
    published = _publish(
        tmp_path,
        "replay",
        model,
        names=("replayed",),
        results=(_snap(build_model(model)),),
    )
    outcome = published["replayed"]
    view = case_view(outcome, 1)
    assert view["kind"] == "replay"
    (row,) = view["demands"]["value"]
    for name in ("lost_capacity", "lost_path"):
        assert row[name]["status"] == "inapplicable" and row[name]["reason"]
    assert view["loads"]["status"] == "inapplicable"
    (page,) = facts(outcome, 1, section="demand_readings")["items"]
    assert page["lost_capacity"] == row["lost_capacity"]
    with pytest.raises(ValueError, match="inapplicable to replay"):
        outcome.cases[1].lost_path  # noqa: B018


def test_zero_capacity_share_is_unavailable(tmp_path):
    """Condition 8: the load is observed and its share is unavailable."""
    model = {
        "network": {
            "nodes": {"a": {}, "b": {}},
            "links": {
                "wide": {"ends": ["a", "b"], "capacity": 9},
                "zero": {"ends": ["a", "b"], "capacity": 0},
            },
        },
        "domains": {"net": _forwarding()},
        "demands": {"d": {"source": "a", "destination": "b", "rate": 1}},
        "questions": {"probe": {"type": "placement", "demands": "d"}},
    }
    loads = RunExplorer(_publish(tmp_path, "zero", model)).case("probe", 0)["loads"]
    rows = {tuple(row["direction"]): row for row in loads["value"]}
    zero = rows["zero", "a", "b"]
    assert zero["amount"]["unit"] == "Gb/s"
    assert zero["utilization"] == {
        "status": "unavailable",
        "value": None,
        "reason": "zero_capacity",
        "state": "Not applicable",
        "message": "Utilization is undefined at zero open capacity.",
        "basis": "in_force",
        "scope": {"kind": "domain", "address": "net"},
    }
    assert rows["wide", "a", "b"]["utilization"]["status"] == "observed"


def test_partial_circuit_loss_share_uses_the_capacity_left(tmp_path):
    """Two of three circuits are lost: 3 of 9 is left, and a load of 3 fills it."""
    model = {
        "units": {"rate": "Gb/s", "resolution": 1},
        "physical": {
            "West": {},
            "East": {},
            "red": {"ends": ["West", "East"]},
            "blue": {"ends": ["West", "East"]},
        },
        "network": {
            "nodes": {"A": {"location": "West"}, "B": {"location": "East"}},
            "links": {
                "wire": {
                    "ends": ["A", "B"],
                    "capacity": 9,
                    "via": {"red": 2, "blue": 1},
                }
            },
        },
        "domains": {"net": _forwarding()},
        "demands": {"d": {"source": "A", "destination": "B", "rate": 3}},
        "failures": {"cut": {"physical": "red"}},
        "questions": {
            "probe": {"type": "placement", "demands": "d", "failures": "cut"}
        },
    }
    view = RunExplorer(_publish(tmp_path, "circuits", model)).case("probe", 1)
    (wire,) = view["topology"]["wires"]
    assert (wire["state"], wire["circuit_loss"]) == (
        "up",
        [{"carrier": "red", "circuits": 2}],
    )
    forward = view["loads"]["value"][0]
    assert forward["direction"] == ["wire", "A", "B"]
    assert forward["amount"]["exact"] == "3/1"
    assert forward["capacity"]["exact"] == "3/1"
    assert forward["configured"]["exact"] == "9/1"
    assert forward["utilization"]["value"]["exact"] == "1/1"
    assert forward["utilization"]["basis"] == "in_force"


def _shared(bypass=False):
    second = {"r2": 1, "bypass": 1} if bypass else "r2"
    return {
        "units": {"rate": "Gb/s", "resolution": 1},
        "physical": {
            "W": {},
            "E": {},
            "X": {},
            "Y": {},
            "west": {"ends": ["W", "X"]},
            "shared": {"ends": ["X", "Y"]},
            "east": {"ends": ["Y", "E"]},
            "bypass": {"ends": ["X", "Y"]},
            "r1": {"segments": ["west", "shared", "east"]},
            "r2": {"segments": ["shared"]},
        },
        "network": {
            "nodes": {
                "A": {"location": "W"},
                "B": {"location": "E"},
                "C": {"location": "X"},
                "D": {"location": "Y"},
                "F": {"count": 2},
            },
            "links": {
                "first": {"ends": ["A", "B"], "capacity": 10, "via": "r1"},
                "second": {"ends": ["C", "D"], "capacity": 10, "via": second},
                "fan": {"ends": ["A", "F"], "capacity": 10},
            },
        },
        "domains": {"net": _forwarding()},
        "demands": {"d": {"source": "A", "destination": "B", "rate": 1}},
        "failures": {
            "duct": {"physical": "shared"},
            "node": {"nodes": "D"},
            "link": {"links": "first"},
            "direction": {"links": "fan", "from": "A", "any": 1},
        },
        "questions": {
            "probe": {
                "type": "placement",
                "demands": "d",
                "failures": ["duct", "node", "link", "direction"],
            }
        },
    }


def test_causes_name_one_object_alike_in_frame_and_page(tmp_path, monkeypatch):
    """Condition 10: each cause names its object once, the same on every reading."""
    published = _publish(tmp_path, "shared", _shared())
    outcome = published["probe"]
    explorer = RunExplorer(published)
    expected = {
        "duct": ({"kind": "physical", "id": "shared"}, None),
        "node": ({"kind": "node", "id": "D"}, None),
        "link": ({"kind": "wire", "id": ["first", "A", "B"]}, None),
    }
    seen = {}
    for offset in range(len(outcome.cases)):
        frame = explorer.case("probe", offset)
        page = explorer.facts("probe", offset, section="causes")["items"]
        assert frame["causes"] == page == case_view(outcome, offset)["causes"]
        live = case_view(_live(_shared())["probe"], offset, include_topology=True)
        assert live["causes"] == frame["causes"]
        for cause in page:
            seen.setdefault(cause["failure"], set()).add(
                json.dumps([cause["ref"], cause["direction"]])
            )
    for failure, (ref, direction) in expected.items():
        assert seen[failure] == {json.dumps([ref, direction])}
    # Wires sharing one link address are told apart by the receiving end.
    assert seen["direction"] == {
        json.dumps(
            [{"kind": "wire", "id": ["fan", "A", f"F[{i}]"]}, ["fan", "A", f"F[{i}]"]]
        )
        for i in (1, 2)
    }

    monkeypatch.setattr(views.Graph, "_small", lambda graph: False)
    duct = next(
        i
        for i, case in enumerate(outcome.cases)
        if case.study == "duct" and case.causes
    )
    near = RunExplorer(published).case("probe", duct, focus={"kind": "node", "id": "A"})
    assert near["navigation"]["mode"] == "neighborhood"
    (cause,) = near["causes"]
    assert (cause["ref"], cause["direction"]) == expected["duct"]
    assert near["navigation"]["effects"]["down"] == {
        "total": 2,
        "shown": 1,
        "outside": 1,
    }
    base = topology(outcome.cases[0].model)
    assert cause_target({"domain": "net"}, base) == (None, None)


def test_model_and_case_pages_share_one_path_and_check_arguments(tmp_path):
    published = _publish(tmp_path, "shared", _shared(bypass=True))
    outcome = published["probe"]
    model = outcome.cases[0].model
    explorer = RunExplorer(published)
    route = {"kind": "physical", "id": "r1"}
    wire = {"kind": "wire", "id": ["second", "C", "D"]}
    for section, focus in (("segments", route), ("carriers", wire)):
        page = facts(model, section=section, focus=focus)
        assert page == explorer.facts("probe", 1, section=section, focus=focus)
        assert page == facts(outcome, 1, section=section, focus=focus)
    assert [
        item["address"]
        for item in facts(model, section="segments", focus=route)["items"]
    ] == [
        "west",
        "shared",
        "east",
    ]
    assert facts(model, section="carriers", focus=wire)["items"] == [
        {"address": "bypass", "circuits": 1},
        {"address": "r2", "circuits": 1},
    ]
    cable = {"kind": "physical", "id": "shared"}
    for offset, name, ends, whole in (
        (0, "first", ["A", "B"], True),
        (1, "second", ["C", "D"], False),
    ):
        options = dict(section="carried_wires", focus=cable, offset=offset, limit=1)
        expected = {
            "offset": offset,
            "total": 2,
            "items": [{"wire": [name, *ends], "whole": whole}],
            "rated_capacity": None,
        }
        assert facts(model, **options) == expected
        assert explorer.facts("probe", 1, **options) == expected
    assert topology(model).wires_partly_over("shared") == (("second", "C", "D"),)
    assert facts(
        model, section="carried_wires", focus={"kind": "physical", "id": "W"}
    ) == {
        "offset": 0,
        "total": 0,
        "items": [],
        "rated_capacity": None,
    }
    all_on_shared = build_model(_shared())
    assert facts(all_on_shared, section="carried_wires", focus=cable, limit=1)[
        "rated_capacity"
    ] == {"approx": 20, "exact": "20/1", "unit": "Gb/s"}
    for section in ("causes", "down", "demand_readings", "load_directions"):
        assert explorer.facts("probe", 1, section=section) == facts(
            outcome, 1, section=section
        )

    for call, message in (
        (lambda: facts(model, section="causes"), "route and carrier pages only"),
        (lambda: facts(model, 0, section="segments", focus=route), "omit case_index"),
        (lambda: facts({}, section="segments"), "Model or a netlab.Outcome"),
        (lambda: facts(outcome, None, section="causes"), "Case offset"),
        (lambda: facts(outcome, 1, section="segments"), "requires a physical focus"),
        (
            lambda: facts(outcome, 1, section="carriers", focus=route),
            "requires a wire focus",
        ),
        (lambda: facts(outcome, 1, section="causes", focus=route), "accept focus"),
        (lambda: facts(model, section="route", focus=route), "section"),
        (lambda: facts(model, section="segments", focus=route, offset=-1), "offset"),
        (lambda: facts(model, section="segments", focus=route, offset=4), "offset"),
        (lambda: facts(model, section="segments", focus=route, limit=65), "limit"),
        (
            lambda: facts(
                model,
                section="segments",
                focus=route,
                scope={"kind": "domain", "address": "net"},
            ),
            "Only directional load pages",
        ),
    ):
        with pytest.raises(ValueError, match=message):
            call()


def test_route_pages_keep_repeated_segments():
    model = build_model(_shared())
    base = topology(model)
    item = base.physical["r1"]
    repeated = replace(item, segments=("west", "shared", "shared", "east"))
    graph = views.Graph(
        replace(base, physical=MappingProxyType({**base.physical, "r1": repeated}))
    )
    page = fact_page(
        graph,
        None,
        None,
        None,
        section="segments",
        focus={"kind": "physical", "id": "r1"},
        limit=3,
    )
    assert page == {
        "offset": 0,
        "total": 4,
        "items": [{"address": "west"}, {"address": "shared"}, {"address": "shared"}],
    }


def _spokes(count, name=""):
    """One scope per spoke wire; extra physical objects force a neighborhood."""
    nodes = {f"a{i}": {} for i in range(count)}
    return {
        "units": {"rate": "Gb/s", "resolution": 1},
        "physical": {"block": {"count": 1025}},
        "network": {
            "nodes": {**nodes, "end": {}},
            "links": {
                f"wire{i}": {"ends": [f"a{i}", "end"], "capacity": 20}
                for i in range(count)
            },
        },
        "domains": {
            f"scope{i}{name}": _forwarding([f"a{i}", "end"]) for i in range(count)
        },
        "demands": {
            f"need{i}": {"source": f"a{i}", "destination": "end", "rate": 17}
            for i in range(count)
        },
        "questions": {
            "probe": {
                "type": "placement",
                "demands": [f"need{i}" for i in range(count)],
            }
        },
    }


@pytest.mark.parametrize("focus", [None, "a0", "a9"])
def test_scope_continuation_counts_the_same_frame(focus):
    """Condition 7: the 17th scope counts the frame's directions, not the network's."""
    outcome = _live(_spokes(17))["probe"]
    ref = None if focus is None else {"kind": "node", "id": focus}
    view = case_view(outcome, 0, include_topology=True, focus=ref)
    assert view["navigation"]["mode"] == "neighborhood"
    shown = {tuple(wire["identity"]) for wire in view["topology"]["wires"]}
    loads = view["loads"]
    _check_loads(loads)
    continuation = loads["scopes"]["continuation"]
    assert continuation == {"section": "load_scopes", "focus": ref, "offset": 16}
    rest = facts(outcome, 0, **continuation)
    pages = facts(outcome, 0, section="load_scopes", focus=ref)
    assert pages["items"][:16] == loads["scopes"]["items"]
    assert rest["items"] == pages["items"][16:]
    for item in pages["items"]:
        selected = case_view(
            outcome, 0, include_topology=True, focus=ref, scope=item["scope"]
        )
        rows = selected["loads"]["value"]
        assert {tuple(row["wire"]) for row in rows} == shown
        assert item["nonzero"] == sum(row["amount"]["exact"] != "0/1" for row in rows)
    # Scope 9 loads wire 9 only: nonzero outside the frame, zero inside it.
    (last,) = rest["items"]
    assert last["scope"] == {"kind": "domain", "address": "scope9"}
    assert last["nonzero"] == (focus == "a9")
    assert (("wire9", "a9", "end") in shown) == (focus == "a9")
    # Direction pages stay complete for the scope, in model order.
    every = facts(outcome, 0, section="load_directions", scope=last["scope"], limit=64)
    assert every["total"] == 34
    assert sum(row["amount"]["exact"] != "0/1" for row in every["items"]) == 1
    with pytest.raises(ValueError, match="accept focus"):
        facts(
            outcome,
            0,
            section="load_directions",
            focus=ref or {"kind": "node", "id": "a0"},
        )


def test_case_readings_refuse_only_what_cannot_continue():
    """Condition 13: the required readings beyond 768 KiB are refused."""
    # Two copies of a 396 006-character scope name are required in the reading.
    with pytest.raises(ValueError, match="768 KiB response size limit"):
        case_view(_live(_spokes(1, "c" * 396000))["probe"], 0, include_topology=True)
    # Half that name leaves the rows to continue on the evidence page.
    view = case_view(_live(_spokes(1, "c" * 198000))["probe"], 0, include_topology=True)
    assert view["navigation"]["mode"] == "neighborhood"
    loads = view["loads"]
    _check_loads(loads)
    assert loads["coverage"]["not_received"] > 0
    detail = {k: v for k, v in view.items() if k not in ("topology", "navigation")}
    assert views._encoded_size(detail, views._PAGE_BYTES) is not None
