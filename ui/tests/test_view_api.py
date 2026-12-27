"""View routes over a real local listener, compared with NetLab for the same arguments."""

import json
import math
from http.client import HTTPConnection
from threading import Thread

import pytest
import yaml
from netlab_model import build_model, read_document

from netlab._geography import EARTH_KM
from netlab.views import (
    cable_routes_view,
    facts,
    objects,
    preview_sites,
    preview_topology_view,
    questions_view,
)
from netlab_ui import _inspection, server
from netlab_ui._project_files import digest
from netlab_ui.workspace import open_workspace

_BYPASS = ["bypass", "plane/pod[1]/leaf[1]", "plane/pod[2]/leaf[1]"]


def _network():
    return {
        "units": {"rate": "Gb/s", "resolution": 1},
        "network": {
            "nodes": {
                "plane": {
                    "nodes": {
                        "pod": {"count": 2, "nodes": {"leaf": {"count": 2}}},
                        "super": {"location": "/core"},
                    },
                    "links": {
                        f"uplink-{pod}": {
                            "ends": [f"pod[{pod}]/leaf[1]", "super"],
                            "capacity": 400,
                            "via": f"/trunk-{pod}",
                        }
                        for pod in (1, 2)
                    },
                }
            },
            "links": {"bypass": {"ends": _BYPASS[1:], "capacity": 10}},
        },
        "physical": {
            "row": {"count": 2},
            "core": {},
            "trunk-1": {"ends": ["row[1]", "core"]},
            "trunk-2": {"ends": ["row[2]", "core"]},
        },
        "rules": [
            {"nodes": "plane/pod[1]", "set": {"location": "/row[1]"}},
            {"nodes": "plane/pod[2]", "set": {"location": "/row[2]"}},
        ],
        "domains": {
            "net": {"nodes": "**", "forwarding": {"routing": "shortest_paths"}}
        },
        "demands": {
            "d": {
                "source": "plane/pod[1]/leaf[1]",
                "destination": "plane/pod[2]/leaf[1]",
                "rate": 1,
            }
        },
        "failures": {"cut": {"physical": "trunk-1"}},
        "questions": {
            "probe": {"type": "placement", "demands": "d", "failures": "cut"}
        },
    }


class Client:
    def __init__(self, listener):
        self.listener = listener

    def send(self, method, path, body=b""):
        listener = self.listener
        connection = HTTPConnection("127.0.0.1", listener.server_port, timeout=120)
        try:
            headers = {
                "Host": listener.authority,
                "Authorization": f"Bearer {listener.token}",
            }
            if method == "POST":
                headers |= {
                    "Origin": listener.origin,
                    "Content-Type": "application/json",
                }
            connection.request(method, f"/api/v1{path}", body, headers)
            reply = connection.getresponse()
            return reply.status, json.loads(reply.read())
        finally:
            connection.close()

    def post(self, path, body):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        return self.send("POST", path, data)

    def ok(self, path, body):
        status, reply = self.post(path, body)
        assert status == 200, reply
        return reply

    def refused(self, path, body, status=400, code="invalid"):
        actual, reply = self.post(path, body)
        assert (actual, reply["error"]["code"]) == (status, code), reply
        return reply["error"]["message"]

    def files(self):
        status, project = self.send("GET", "/project")
        assert status == 200
        return {item["name"]: item["id"] for item in project["files"]}


def _sdk(value):
    """NetLab's answer in the form that JSON carries."""
    return json.loads(json.dumps(value, allow_nan=False))


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    folder = tmp_path_factory.mktemp("views")
    text = yaml.safe_dump(_network(), sort_keys=False)
    (folder / "network.yaml").write_text(text, encoding="utf-8")
    return folder


@pytest.fixture
def client(project):
    listener = server.LocalServer(open_workspace(project), server.load_assets())
    thread = Thread(target=listener.serve_forever)
    thread.start()
    try:
        yield Client(listener)
    finally:
        listener.shutdown()
        listener.server_close()
        thread.join()


def _model(text, path):
    return build_model(read_document(text, name=str(path)))


def test_draft_preview_and_pages_share_one_checked_binding(project, client):
    """Condition 17: Preview, its pages and places follow the draft at its revision."""
    path = project / "network.yaml"
    source = client.ok("/source", {"id": client.files()[path.name]})
    draft = {key: source[key] for key in ("id", "revision", "text")}
    focus = {"kind": "wire", "id": _BYPASS}

    document = yaml.safe_load(draft["text"])
    document["network"]["links"]["bypass"].update(capacity=11, via="bypass-path")
    document["physical"]["bypass-path"] = {"ends": ["row[1]", "row[2]"]}
    edited = {**draft, "text": "# draft\n" + yaml.safe_dump(document, sort_keys=False)}

    def check_preview(request, capacity):
        reply = client.ok("/preview", {**request, "focus": focus})
        model = _model(request["text"], path)
        sdk = _sdk(preview_topology_view(model, focus=focus))
        assert {key: reply[key] for key in sdk} == sdk
        assert (
            reply["questions"]
            == questions_view(model)
            == [{"name": "probe", "type": "placement"}]
        )
        assert reply["navigation"]["focus"] == focus
        (location,) = [item for item in reply["locations"] if item["ref"] == focus]
        assert location["declaration"]["status"] == "exact"
        (place,) = location["fields"]["capacity"]["places"]
        assert place["source"] == str(path)
        assert place["key_path"] == ["network", "links", "bypass", "capacity"]
        text = request["text"].splitlines()[place["line"] - 1]
        assert text[place["column"] - 1 :] == capacity
        return model, place["line"]

    _, saved_line = check_preview(draft, "10")
    model, edited_line = check_preview(edited, "11")
    assert edited_line == saved_line + 1

    # Read each page once. The padded draft also exercises the editor body budget.
    opened = [preview_sites(model)["sites"][0]["ref"]]
    padded = {**edited, "text": edited["text"] + "#" * (64 * 1024) + "\n"}
    options = {"through": {"kind": "physical", "id": "row[1]"}, "limit": 1}
    assert client.ok("/preview/objects", {**padded, **options}) == _sdk(
        objects(model, **options)
    )
    carrier = {"section": "carriers", "focus": focus}
    assert client.ok("/preview/facts", {**edited, **carrier}) == _sdk(
        facts(model, **carrier)
    )
    carried = {"section": "carried_wires", "focus": options["through"], "limit": 1}
    assert client.ok("/preview/facts", {**edited, **carried}) == _sdk(
        facts(model, **carried)
    )
    reply = client.ok("/preview/sites", {**padded, "opened": opened})
    assert reply == _sdk(preview_sites(model, opened=opened)) and reply["insets"]
    assert "no demand" in client.refused("/preview/sites", {**edited, "demand": "none"})
    for route, body in (
        ("/preview/objects", {**edited, "row_id": "row"}),
        ("/preview/objects", {**edited, "down": True}),
        ("/preview/facts", {**edited, "case_index": 0, "section": "carriers"}),
        ("/preview/facts", edited),
        ("/preview", {**edited, "scope": None}),
    ):
        client.refused(route, body)

    huge = {**edited, "text": "#" * (2 * 1024 * 1024 + 1)}
    client.refused("/preview/objects", huge, 413, "too_large")

    # A changed file refuses the old revision on every draft route.
    original = path.read_bytes()
    try:
        path.write_bytes(original + b"\n")
        for route, options in (
            ("/preview", {}),
            ("/preview/objects", {}),
            ("/preview/facts", {"section": "carriers", "focus": focus}),
            ("/preview/sites", {}),
        ):
            client.refused(route, {**edited, **options}, 409, "conflict")
    finally:
        path.write_bytes(original)


def test_preview_routes_uses_draft_cable_lengths_and_checks_the_revision(
    project, client
):
    path = project / "network.yaml"
    opened = client.ok("/source", {"id": client.files()[path.name]})
    draft = {key: opened[key] for key in ("id", "revision", "text")}
    pair = {"source": "row[1]", "destination": "row[2]"}
    document = yaml.safe_load(draft["text"])
    document["units"] = {"length": "m"}
    document["physical"]["trunk-1"]["length"] = 400
    document["physical"]["trunk-2"]["length"] = 600
    edited = {**draft, "text": yaml.safe_dump(document, sort_keys=False)}

    before = client.ok("/preview/routes", {**draft, **pair})
    (unknown,) = before["routes"]
    assert before["straight_length"] is None
    assert unknown["length"] is None
    assert unknown["unknown"] == ["trunk-1", "trunk-2"]
    reply = client.ok("/preview/routes", {**edited, **pair})
    assert reply == _sdk(cable_routes_view(_model(edited["text"], path), **pair))
    document["physical"].update(
        west={"attrs.lat": 0, "attrs.lon": 0},
        east={"attrs.lat": 0, "attrs.lon": 0.000001},
    )
    short = {**draft, "text": yaml.safe_dump(document, sort_keys=False)}
    distance = client.ok(
        "/preview/routes", {**short, "source": "west", "destination": "east"}
    )
    assert distance["routes"] == []
    assert distance["straight_length"]["unit"] == "m"
    assert distance["straight_length"]["approx"] == 0.1112
    assert reply["routes"] == [
        {
            "cables": ["trunk-1", "trunk-2"],
            "through": ["core"],
            "length": {"exact": "1000/1", "approx": 1000, "unit": "m"},
            "estimated": [],
            "unknown": [],
            "shared": [[]],
        }
    ]
    client.refused("/preview/routes", {**edited, **pair, "source": "trunk-1"})
    client.refused("/preview/routes", {**edited, **pair, "source": []})
    original = path.read_bytes()
    try:
        path.write_bytes(original + b"\n")
        client.refused("/preview/routes", {**edited, **pair}, 409, "conflict")
    finally:
        path.write_bytes(original)


@pytest.mark.parametrize(
    ("longitude", "map_point", "length"),
    [(None, [0, 0], 1112), (0.001, [0, 0.0005], 1112), (2, None, None)],
)
def test_straight_length_uses_the_same_place_as_the_drawing(
    client, longitude, map_point, length
):
    a = {"location": "W", "attrs.lat": 0, "attrs.lon": 0}
    nodes = {
        "a": a,
        "z": {"location": "E", "attrs.lat": 0, "attrs.lon": 10},
    }
    if longitude is not None:
        nodes["b"] = {**a, "attrs.lon": longitude}
    text = yaml.safe_dump(
        {
            "units": {"length": "km"},
            "physical": {"W": {}, "E": {}},
            "network": {"nodes": nodes},
        }
    )
    route = client.ok(
        "/preview/routes", {"text": text, "source": "W", "destination": "E"}
    )
    assert (
        None if route["straight_length"] is None else route["straight_length"]["approx"]
    ) == length
    drawn = client.ok("/preview/drawing", {"text": text})
    points = {one["address"]: one["map_point"] for one in drawn["physical"]}
    assert points == {
        "W": pytest.approx(map_point) if map_point else None,
        "E": [0, 10],
    }


@pytest.mark.parametrize(
    ("west_km", "center_km", "length"),
    [((0, 0.6, 1.2), None, None), ((0, 0.9), 0.45, 1.05)],
)
def test_renaming_nodes_keeps_the_place_and_cable_length(
    client, west_km, center_km, length
):
    degrees_per_km = 180 / (EARTH_KM * math.pi)
    answers = []
    for positions in (west_km, (*west_km[1:], west_km[0])):
        nodes = {
            name: {"location": "W", "attrs.lat": 0, "attrs.lon": km * degrees_per_km}
            for name, km in zip("abc"[: len(positions)], positions, strict=True)
        }
        nodes["z"] = {
            "location": "E",
            "attrs.lat": 0,
            "attrs.lon": 1.5 * degrees_per_km,
        }
        text = yaml.safe_dump(
            {
                "units": {"length": "km"},
                "physical": {"W": {}, "E": {}},
                "network": {"nodes": nodes},
            }
        )
        drawn = client.ok("/preview/drawing", {"text": text})
        mark = next(one for one in drawn["physical"] if one["address"] == "W")
        route = client.ok(
            "/preview/routes", {"text": text, "source": "W", "destination": "E"}
        )
        answers.append((mark["map_point"], route["straight_length"]))
    assert answers[0] == answers[1]
    center, reading = answers[0]
    if center_km is None:
        assert center is reading is None
    else:
        assert center == pytest.approx([0, center_km * degrees_per_km])
        assert reading["approx"] == length


def test_binding_places_leaves_the_sdk_answer_unchanged(project):
    """Places bind to checked files on the reply; NetLab's next answer is unchanged."""
    path = project / "network.yaml"
    data = path.read_bytes()
    model = _model(data.decode("utf-8"), path)
    focus = {"kind": "wire", "id": _BYPASS}
    before = _sdk(preview_topology_view(model, focus=focus))
    checked = {"kind": "model", "source": "/checked/network.yaml"}
    grant = {"source": {**checked, "sha256": f"sha256:{digest(data)}"}, "libraries": []}
    bound = _inspection._preview_view(model, grant, {"focus": focus})
    stale = {**grant, "source": {**checked, "sha256": "sha256:" + "0" * 64}}
    unchecked = _inspection._preview_view(model, stale, {"focus": focus})
    assert _sdk(preview_topology_view(model, focus=focus)) == before

    def sources(view):
        return {
            place["source"]
            for location in view["locations"]
            for reading in (location["declaration"], *location["fields"].values())
            for place in reading["places"]
        }

    assert sources(before) == {str(path)}
    assert sources(bound) == {"/checked/network.yaml"}
    assert sources(unchecked) == set()

    def drawing_sources(view):
        return {
            place["source"]
            for kind in ("nodes", "wires", "physical")
            for item in view["topology"][kind]
            for reading in item["fields"].values()
            for part in (reading, reading.get("values_from", {"places": []}))
            for place in part["places"]
        }

    assert drawing_sources(before) == {str(path)}
    assert drawing_sources(bound) == {"/checked/network.yaml"}
    assert drawing_sources(unchecked) == set()
    assert {
        key: _sdk(bound[key]) for key in before if key not in ("locations", "topology")
    } == {
        key: value
        for key, value in before.items()
        if key not in ("locations", "topology")
    }
