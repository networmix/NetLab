"""One bounded frame for Preview, live and published cases: states, counts, size."""

import json

import pytest
from netlab_model import build_model

from netlab import ModelJob, StaticSelection, read_run, run, run_jobs, topology, views
from netlab.cli import main
from netlab.views import (
    RunExplorer,
    case_view,
    preview_topology_view,
    topology_view,
)

_FORWARDING = {"net": {"nodes": "**", "forwarding": {"routing": "shortest_paths"}}}
_KINDS = ("physical", "nodes", "wires", "demands")


def _placement(network, physical, failure, demand=("A", "B")):
    source, destination = demand
    return {
        "units": {"rate": "Gb/s", "resolution": 1},
        "physical": physical,
        "network": network,
        "domains": _FORWARDING,
        "demands": {"d": {"source": source, "destination": destination, "rate": 1}},
        "failures": {"cut": failure},
        "questions": {
            "probe": {"type": "placement", "demands": "d", "failures": "cut"}
        },
    }


def _trunk(demand=("spine", "super[1]")):
    return _placement(
        {
            "nodes": {
                "spine": {"location": "hall"},
                "super": {"count": 2, "location": "core"},
            },
            "links": {
                "uplink": {"ends": ["spine", "super"], "capacity": 400, "via": "trunk"}
            },
        },
        {"hall": {}, "core": {}, "trunk": {"ends": ["hall", "core"]}},
        {"physical": "trunk"},
        demand,
    )


def _use1():
    return _placement(
        {
            "nodes": {"A": {}, "B": {}, "C": {}},
            "links": {
                "p": {"ends": ["A", "B"], "capacity": {"A": 10, "B": 4}},
                "q": {"ends": ["A", "B"], "capacity": {"A": 2, "B": 7}},
                "r": {"ends": ["A", "C"], "capacity": 5},
            },
        },
        {},
        {"links": "p", "from": "B"},
    )


def _circuits():
    return _placement(
        {
            "nodes": {"A": {"location": "West"}, "B": {"location": "East"}},
            "links": {
                "wire": {
                    "ends": ["A", "B"],
                    "capacity": 9,
                    "via": {"red": 2, "blue": 1},
                }
            },
        },
        {
            "West": {},
            "East": {},
            "red": {"ends": ["West", "East"]},
            "blue": {"ends": ["West", "East"]},
        },
        {"physical": "red"},
    )


def _shared_segment(bypass):
    second = {"r2": 1, "bypass": 1} if bypass else "r2"
    return _placement(
        {
            "nodes": {
                "A": {"location": "W"},
                "B": {"location": "E"},
                "C": {"location": "X"},
                "D": {"location": "Y"},
            },
            "links": {
                "first": {"ends": ["A", "B"], "capacity": 10, "via": "r1"},
                "second": {"ends": ["C", "D"], "capacity": 10, "via": second},
            },
        },
        {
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
        {"physical": "shared"},
    )


def _publish(tmp_path, name, model):
    job = ModelJob(name, model, tmp_path / f"{name}.run.json", workers=1)
    run_jobs([job])
    return read_run(job.output)


def _wires(view):
    return {tuple(wire["identity"]): wire for wire in view["topology"]["wires"]}


def _check_counts(view):
    """Condition 14: shown plus omitted is the total, and so are effect counts."""
    navigation = view["navigation"]
    for kind in _KINDS:
        assert (
            len(view["topology"][kind]) + navigation["omitted"][kind]
            == navigation["counts"][kind]
        )
    for count in (navigation["effects"] or {}).values():
        assert count["shown"] + count["outside"] == count["total"]
        assert 0 <= count["shown"] <= count["total"]


def _check_estimate(view, model):
    """A full frame stays within the estimate that admitted it."""
    graph = views.Graph(topology(model))
    assert graph.small and view["navigation"]["mode"] == "full"
    drawn = [view["topology"], view["groups"], view["parallels"]]
    size = views._encoded_size(drawn, 2**40)
    assert size is not None and size <= graph._estimated_encoded_size()


def test_trunk_cut_frame_is_full_and_shared_by_live_and_published_cases(tmp_path):
    """Condition 2 in part: a full frame with both cut uplinks counted once."""
    published = _publish(tmp_path, "trunk", _trunk())
    reopened = RunExplorer(published).case("probe", 1)
    live = case_view(
        run(build_model(_trunk()), workers=1, outputs=StaticSelection(loads=True))[
            "probe"
        ],
        1,
        include_topology=True,
    )
    assert reopened == case_view(published["probe"], 1, include_topology=True)
    assert live["topology"] == reopened["topology"]
    assert live["navigation"] == reopened["navigation"]
    assert live["loads"] == reopened["loads"]
    assert reopened["loads"]["status"] == "observed"

    navigation = reopened["navigation"]
    assert (navigation["mode"], navigation["focus"]) == ("full", None)
    assert navigation["delay_deferred"] is False
    assert navigation["effects"] == {
        "down": {"total": 2, "shown": 2, "outside": 0},
        "partial": {"total": 0, "shown": 0, "outside": 0},
        "circuit_loss": {"total": 0, "shown": 0, "outside": 0},
        "nodes_down": {"total": 0, "shown": 0, "outside": 0},
    }
    for wire in reopened["topology"]["wires"]:
        assert (wire["state"], wire["circuit_loss"]) == ("down", [])
        assert [d["effects"] for d in wire["directions"]] == [["down"], ["down"]]
        assert all("load_key" not in direction for direction in wire["directions"])
    assert reopened["topology"]["effects"]["physical_down"] == ["trunk"]
    for node in reopened["topology"]["nodes"]:
        assert (node["role"], node["tier"], node["geo_location"]) == (None, None, None)
    for item in reopened["topology"]["physical"]:
        assert item["geo_location"] is None and "omitted" not in item
    _check_counts(reopened)
    _check_estimate(reopened, published["probe"].cases[1].model)

    control = RunExplorer(published).case("probe", 0)
    assert {wire["state"] for wire in control["topology"]["wires"]} == {"up"}
    assert control["navigation"]["effects"]["down"]["total"] == 0


def test_tier_and_role_do_not_follow_demands():
    """Condition 3: moving demand ends does not change any node's tier or role."""
    readings = []
    for demand in (("spine", "super[1]"), ("super[1]", "super[2]")):
        view = preview_topology_view(build_model(_trunk(demand)))
        readings.append(
            {n["address"]: (n["role"], n["tier"]) for n in view["topology"]["nodes"]}
        )
    assert readings[0] == readings[1]
    assert set(readings[0].values()) == {(None, None)}


def test_one_failed_direction_is_partial_and_keeps_both_directions():
    """Condition 4 in part: USE 1 parallel wires with one direction down."""
    outcome = run(build_model(_use1()), workers=1)["probe"]
    view = case_view(outcome, 1, include_topology=True)
    wires = _wires(view)
    p, q = wires["p", "A", "B"], wires["q", "A", "B"]
    assert (p["state"], q["state"], wires["r", "A", "C"]["state"]) == (
        "partial",
        "up",
        "up",
    )
    assert [(d["identity"], d["effects"]) for d in p["directions"]] == [
        (["p", "A", "B"], []),
        (["p", "B", "A"], ["down"]),
    ]
    (row,) = views.objects(outcome, 1, kind="wire", affected=True)["items"]
    assert (row["ends"], row["effects"]) == (["A", "B"], [[], ["down"]])
    assert [d["capacity"]["exact"] for d in p["directions"]] == ["10/1", "4/1"]
    assert [d["capacity"]["exact"] for d in q["directions"]] == ["2/1", "7/1"]
    effects = view["navigation"]["effects"]
    assert effects["down"]["total"] == 0
    assert effects["partial"] == {"total": 1, "shown": 1, "outside": 0}
    _check_counts(view)
    _check_estimate(view, outcome.cases[1].model)


def test_partial_circuit_loss_is_affected_but_up(tmp_path):
    """Condition 9: a carrier cut that leaves circuits keeps the wire up."""
    published = _publish(tmp_path, "circuits", _circuits())
    explorer = RunExplorer(published)
    view = explorer.case("probe", 1)
    (wire,) = view["topology"]["wires"]
    assert wire["state"] == "up"
    assert wire["circuit_loss"] == [{"carrier": "red", "circuits": 2}]
    assert [d["effects"] for d in wire["directions"]] == [[], []]
    effects = view["navigation"]["effects"]
    assert effects["down"]["total"] == effects["partial"]["total"] == 0
    assert effects["circuit_loss"] == {"total": 1, "shown": 1, "outside": 0}
    affected = explorer.objects("probe", 1, kind="wire", affected=True)
    assert [item["ref"]["id"] for item in affected["items"]] == [["wire", "A", "B"]]
    _check_counts(view)
    _check_estimate(view, published["probe"].cases[1].model)


@pytest.mark.parametrize("bypass", [False, True])
def test_shared_segment_counts_lines_outside_the_frame(tmp_path, monkeypatch, bypass):
    """Conditions 10 and 11 in part: one cause, lines in and outside the frame."""
    published = _publish(tmp_path, f"shared-{bypass}", _shared_segment(bypass))
    monkeypatch.setattr(views.Graph, "_small", lambda graph: False)
    explorer = RunExplorer(published)
    view = explorer.case("probe", 1, focus={"kind": "node", "id": "A"})
    assert len(view["causes"]) == 1
    assert view["navigation"]["mode"] == "neighborhood"
    assert set(_wires(view)) == {("first", "A", "B")}
    effects = view["navigation"]["effects"]
    if bypass:
        assert effects["down"] == {"total": 1, "shown": 1, "outside": 0}
        assert effects["circuit_loss"] == {"total": 1, "shown": 0, "outside": 1}
    else:
        assert effects["down"] == {"total": 2, "shown": 1, "outside": 1}
    assert view["topology"]["effects"]["physical_down"] == []
    _check_counts(view)
    routed = explorer.objects(
        "probe", 1, kind="wire", focus={"kind": "physical", "id": "shared"}
    )
    assert [item["ref"]["id"] for item in routed["items"]] == [
        ["first", "A", "B"],
        ["second", "C", "D"],
    ]

    default = explorer.case("probe", 1)
    assert default["navigation"]["focus"] == {"kind": "physical", "id": "shared"}
    assert default["topology"]["effects"]["physical_down"] == ["shared"]
    _check_counts(default)


def test_truncated_readings_keep_the_full_frame(tmp_path, monkeypatch):
    """A full frame stays full when its case readings are cut short."""
    published = _publish(tmp_path, "trunk", _trunk())
    monkeypatch.setattr(views, "_CAUSE_PREVIEW_BYTES", 16)
    view = RunExplorer(published).case("probe", 1)
    assert view["navigation"]["mode"] == "full"
    assert view["navigation"]["omitted"]["causes"] == 1
    assert view["causes"] == []
    _check_counts(view)


def test_preview_frame_has_no_case_state_and_follows_its_focus(monkeypatch):
    model = build_model(_use1())
    focus = {"kind": "wire", "id": ["r", "A", "C"]}
    full = preview_topology_view(model, focus=focus)
    assert full["navigation"]["mode"] == "full"
    assert full["navigation"]["focus"] == focus
    assert full["navigation"]["effects"] is None
    for wire in full["topology"]["wires"]:
        assert (wire["state"], wire["circuit_loss"]) == (None, None)
        assert [d["effects"] for d in wire["directions"]] == [None, None]
    assert full["topology"]["effects"] is None

    monkeypatch.setattr(views.Graph, "_small", lambda graph: False)
    near = preview_topology_view(model, focus=focus)
    navigation = near["navigation"]
    assert (navigation["mode"], navigation["focus"]) == ("neighborhood", focus)
    assert navigation["focus_details"] == {"carriers": 0}
    assert navigation["delay_deferred"] is True
    shown = {("node", n["address"]) for n in near["topology"]["nodes"]} | {
        ("wire", tuple(w["identity"])) for w in near["topology"]["wires"]
    }
    located = {
        (loc["ref"]["kind"], tuple(loc["ref"]["id"]))
        if loc["ref"]["kind"] == "wire"
        else (loc["ref"]["kind"], loc["ref"]["id"])
        for loc in near["locations"]
    }
    assert located == shown and ("wire", ("r", "A", "C")) in shown
    _check_counts(near)
    with pytest.raises(ValueError, match="absent"):
        preview_topology_view(model, focus={"kind": "node", "id": "Z"})


def _deep(levels):
    """Wires over a carrier and its holders: each of the levels lists all 210."""
    chain = {"s0": {}, "s1": {}, "c": {"ends": ["s0", "s1"]}}
    for _ in range(levels - 1):
        chain = {"h": {"physical": chain}}
    # Addresses stay within the full frame's 128-character limit.
    holder = "h/" * (levels - 1)
    physical = {**chain, **{f"idle-{i}": {} for i in range(20)}}
    return build_model(
        {
            "physical": physical,
            "network": {
                "nodes": {
                    "a": {"count": 15, "location": f"{holder}s0"},
                    "b": {"count": 14, "location": f"{holder}s1"},
                },
                "links": {
                    "w": {"ends": ["a", "b"], "capacity": 1, "via": f"{holder}c"}
                },
            },
        }
    )


def test_full_frame_counts_actual_physical_wire_relations():
    """Condition 13: the full frame admits at most 8192 actual reverse relations."""
    admitted = preview_topology_view(_deep(39))
    counts = admitted["navigation"]["counts"]
    # The former product bound refused this model.
    assert counts["physical"] * counts["wires"] > 8192
    assert sum(len(item["wires"]) for item in admitted["topology"]["physical"]) == 8190
    assert admitted["navigation"]["mode"] == "full"
    _check_estimate(admitted, _deep(39))
    refused = preview_topology_view(_deep(40))
    assert refused["navigation"]["mode"] == "neighborhood"
    _check_counts(refused)
    carriers = 0
    for item in refused["topology"]["physical"]:
        address, omitted = item["address"], item.get("omitted", {})
        if address.rsplit("/", 1)[-1] in ("h", "c"):
            carriers += 1
            assert len(item["wires"]) + omitted["wires"] == 210
        else:
            assert "wires" not in omitted
    assert carriers


def test_whole_frame_size_is_checked(tmp_path, monkeypatch):
    """Condition 13: an oversized frame is refused rather than trimmed."""
    published = _publish(tmp_path, "trunk", _trunk())
    model = published["probe"].cases[1].model
    monkeypatch.setattr(views, "_FRAME_BYTES", 2048)
    for call in (
        lambda: preview_topology_view(model),
        lambda: RunExplorer(published).case("probe", 1),
        lambda: case_view(published["probe"], 1, include_topology=True),
    ):
        with pytest.raises(ValueError, match="response size limit"):
            call()
    assert case_view(published["probe"], 1)["ref"]["offset"] == 1


def test_case_view_options_need_topology(tmp_path):
    outcome = run(build_model(_use1()), workers=1)["probe"]
    with pytest.raises(ValueError, match="include_topology"):
        case_view(outcome, 1, focus={"kind": "node", "id": "A"})
    with pytest.raises(ValueError, match="include_topology"):
        case_view(outcome, 1, resolve_delay=True)
    with pytest.raises(ValueError, match="resolve_delay"):
        case_view(outcome, 1, include_topology=True, resolve_delay=1)
    focused = case_view(
        outcome, 1, include_topology=True, focus={"kind": "node", "id": "C"}
    )
    assert focused["navigation"]["focus"] == {"kind": "node", "id": "C"}


def test_cli_case_keeps_the_full_topology_form(tmp_path, capsys):
    published = _publish(tmp_path, "trunk", _trunk())
    path = tmp_path / "trunk.run.json"
    main(["inspect", str(path), "--question", "probe", "--case", "1", "--json"])
    data = json.loads(capsys.readouterr().out)["data"]["case"]
    case = published["probe"].cases[1]
    assert "navigation" not in data
    assert data["topology"] == json.loads(
        json.dumps(topology_view(topology(case.model, case=case)))
    )
    assert data["demands"] == case_view(published["probe"], 1)["demands"]
