"""The preview and both CLI commands use the same checked quantities."""

import json
from pathlib import Path

import pytest
from netlab_model import read_model

from netlab import read_run, warnings
from netlab.cli import main
from netlab_ui.workspace import open_workspace

_MODEL = """units: {rate: Mb/s}
components: {R: {power: 7, power_max: 6, attrs: {capacity: 99}}}
network:
  nodes: {A: {hardware: {component: R}}, B: {}}
  links: {wire: {ends: [A, B], capacity: {A: 10, B: 100}}}
demands: {flow: {source: A, destination: B, rate: 6, scale: 2}}
"""

_CUT = """units: {rate: Gb/s, resolution: 1}
physical:
  east:
    physical: {room1: {}, room2: {}}
  west: {}
  duct: {ends: [east, west]}
network:
  nodes:
    a: {location: east/room1}
    b: {location: west}
    c: {location: east/room2}
  links:
    main: {ends: [a, b], capacity: 10, via: duct}
    spare: {ends: [a, b], capacity: 10}
    local: {ends: [a, c], capacity: 10}
domains: {transport: {nodes: '**', forwarding: {routing: shortest_paths}}}
demands: {flow: {source: a, destination: b, rate: 6}}
failures: {cut: {physical: duct}}
questions: {fit: {type: placement, demands: flow, failures: cut}}
"""


@pytest.mark.parametrize("with_question", [False, True])
def test_model_check_run_and_preview_warn_with_same_values(
    tmp_path: Path, capsys, with_question
):
    source = tmp_path / "network.yaml"
    text = _MODEL
    if with_question:
        text += """domains: {transport: {nodes: '**', forwarding: {routing: shortest_paths}}}
questions: {busy: {type: placement, demands: flow}}
"""
    source.write_text(text)
    observed = list(warnings(read_model(source)))
    assert [
        (row["code"], row["amount"], row["limit"], row["unit"]) for row in observed
    ] == [
        ("power-max-below-power", "7", "6", "W"),
        ("traffic-exceeds-links", "12", "10", "Mb/s"),
        ("platform-too-small", "100", "99", "Mb/s"),
    ]
    traffic = observed[1]
    if with_question:
        assert traffic["question"] == "busy"
        assert "question 'busy'" in traffic["message"]
    else:
        assert "question" not in traffic
        assert "all demands are sent together" in traffic["message"]
    main(["check", str(source), "--json"])
    assert json.loads(capsys.readouterr().out)["data"]["warnings"] == observed

    main(["run", str(source), "--output-dir", str(tmp_path / "out"), "--json"])
    assert (
        json.loads(capsys.readouterr().out)["data"]["rows"][0]["warnings"] == observed
    )
    (record,) = (tmp_path / "out").glob("*.run.json")
    assert list(read_run(record).warnings) == observed

    workspace = open_workspace(tmp_path)
    try:
        entry = next(
            item
            for item in workspace.project_view()["files"]
            if item["name"] == source.name
        )
        content = workspace.source({"id": entry["id"]})
        response = workspace.preview_drawing(
            {key: content[key] for key in ("id", "revision", "text")}
        )
    finally:
        workspace.close()
    for actual, expected in zip(response["warnings"], observed, strict=True):
        assert actual["code"] == expected["code"]
        place = actual["place"]
        assert place == expected["place"]
        prefix = f"{place['source']}:{place['line']}:{place['column']}: "
        assert prefix + actual["message"] == expected["message"]


def test_conduit_cut_warns_only_about_link_without_an_inter_site_route(
    tmp_path, capsys
):
    source = tmp_path / "cut.yaml"
    source.write_text(_CUT, encoding="utf-8")
    (warning,) = warnings(read_model(source))
    assert (warning["code"], warning["record"]) == ("unrouted-inter-site-link", "spare")
    assert "write it in via" in warning["message"]
    assert warning["place"]["source"] == str(source)

    main(["run", str(source), "--output-dir", str(tmp_path / "out"), "--json"])
    row = json.loads(capsys.readouterr().out)["data"]["rows"][0]
    assert row["warnings"] == [warning]
    (record,) = (tmp_path / "out").glob("*.run.json")
    assert list(read_run(record).warnings) == [warning]

    source.write_text(
        _CUT.replace("physical: duct", "physical: west"), encoding="utf-8"
    )
    assert not warnings(read_model(source))


def test_carrier_ends_distinguish_buildings_and_group_the_warning(tmp_path, capsys):
    source = tmp_path / "metro.yaml"
    text = _CUT.replace(
        "  east:\n    physical: {room1: {}, room2: {}}\n  west: {}",
        "  city:\n    attrs: {kind: metro}\n    physical:\n"
        "      east:\n        physical: {room1: {}, room2: {}}\n      west: {}",
    ).replace("ends: [east, west]", "ends: [city/east, city/west]")
    text = text.replace("location: east/", "location: city/east/").replace(
        "location: west", "location: city/west"
    )
    links = "".join(
        f"    extra{i:02}: {{ends: [b, a], capacity: 10}}\n" for i in range(49)
    )
    source.write_text(text.replace("domains:", links + "domains:", 1), encoding="utf-8")
    (warning,) = warnings(read_model(source))
    assert warning["count"] == 50
    assert len(warning["examples"]) == 3
    assert "local" not in warning["examples"]
    assert "50 links" in warning["message"]
    main(["run", str(source), "--output-dir", str(tmp_path / "out"), "--json"])
    row = json.loads(capsys.readouterr().out)["data"]["rows"][0]
    assert row["warnings"] == [warning]
    (record,) = (tmp_path / "out").glob("*.run.json")
    assert list(read_run(record).warnings) == [warning]


@pytest.mark.parametrize("cut", ["first", "duct"])
def test_carrier_cut_warns_using_the_outer_ends_of_segments(tmp_path, cut):
    text = _CUT.replace(
        "  duct: {ends: [east, west]}",
        "  north: {}\n  first: {ends: [north, east]}\n"
        "  second: {ends: [north, west]}\n  duct: {segments: [first, second]}",
    ).replace("physical: duct", f"physical: {cut}")
    source = tmp_path / "chain.yaml"
    source.write_text(text, encoding="utf-8")
    (warning,) = warnings(read_model(source))
    assert warning["record"] == "spare"
    assert warning.get("count", 1) == 1


@pytest.mark.parametrize("same_building", [False, True])
def test_carrier_warning_uses_via_place_matching(tmp_path, same_building):
    text = _CUT.replace("  west: {}", "  west: {physical: {room1: {}}}")
    if same_building:
        text = (
            text.replace("location: west", "location: east/room2")
            .replace("ends: [east, west]", "ends: [east/room1, east/room2]")
            .replace("    local: {ends: [a, c], capacity: 10}\n", "")
        )
    else:
        text = text.replace("location: east/room1", "location: east").replace(
            "ends: [east, west]", "ends: [east/room1, west/room1]"
        )
    source = tmp_path / "rooms.yaml"
    source.write_text(text, encoding="utf-8")
    (warning,) = warnings(read_model(source))
    assert warning["record"] == "spare"
    assert warning.get("count", 1) == 1
    assert ": Link 'spare'" in warning["message"]


def test_unread_as_number_warns_in_check_and_in_the_saved_run(tmp_path, capsys):
    source = tmp_path / "unread.yaml"
    text = _MODEL.replace("B: {}}", "B: {asn: 65001}, C: {asn: 65002}}") + (
        "domains: {net: {nodes: '**', forwarding: {routing: shortest_paths}}}\n"
        "questions: {fit: {type: placement, demands: flow}}\n"
    )
    source.write_text(text)
    main(["check", str(source), "--json"])
    checked = json.loads(capsys.readouterr().out)["data"]["warnings"]
    (unread,) = [row for row in checked if row["code"] == "unread-field"]
    assert (unread["record"], unread["field"], unread["others"]) == ("B", "asn", 1)
    assert "routing: bgp" in unread["message"]
    main(["run", str(source), "--output-dir", str(tmp_path), "--json"])
    capsys.readouterr()
    output = tmp_path / "unread.run.json"
    assert unread in read_run(output).warnings

    record = json.loads(output.read_text())
    stored = record["provenance"]["model"]["warnings"]
    (row,) = [row for row in stored if row["code"] == "unread-field"]
    row["others"] = -1
    output.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="invalid entry"):
        read_run(output)
