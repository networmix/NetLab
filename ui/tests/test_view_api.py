"""View routes over a real local listener, compared with NetLab for the same arguments."""

import json
from http.client import HTTPConnection
from threading import Thread

import pytest
import yaml
from netlab_model import build_model, read_document

from netlab import ModelJob, StaticSelection, run_jobs
from netlab.views import (
    facts,
    objects,
    preview_topology_view,
    questions_view,
)
from netlab_ui import _inspection, server
from netlab_ui._project_files import digest
from netlab_ui.workspace import open_workspace

_LOADS = StaticSelection(loads=True)
_POD = {
    "nodes": {"leaf": {"count": 2}, "spine": {"count": 2}},
    "links": {"fabric": {"ends": ["leaf", "spine"], "capacity": 200}},
}
_UPLINKS = {
    "uplink-1": {"ends": ["pod/spine[1]", "spine-plane[1]/super"], "capacity": 400},
    "uplink-2": {"ends": ["pod/spine[2]", "spine-plane[2]/super"], "capacity": 400},
}
_BYPASS = ["bypass", "plane/pod[1]/leaf[1]", "plane/pod[2]/leaf[1]"]
_POD1 = {"holder": "plane/pod[1]", "family": None, "site": "row[1]"}
_PLANE1 = {"holder": "plane/spine-plane[1]", "family": None, "site": "core"}


def _clos():
    """Four declared groups; the cut of trunk-1 takes two uplinks down."""
    return {
        "units": {"rate": "Gb/s", "resolution": 1},
        "physical": {
            "row": {"count": 2},
            "core": {},
            "trunk-1": {"ends": ["row[1]", "core"]},
            "trunk-2": {"ends": ["row[2]", "core"]},
        },
        "network": {
            "nodes": {
                "plane": {
                    "nodes": {
                        "pod": {"count": 2, **_POD},
                        "spine-plane": {"count": 2, "nodes": {"super": {"count": 2}}},
                    },
                    "links": _UPLINKS,
                }
            },
            "links": {"bypass": {"ends": _BYPASS[1:], "capacity": 10}},
        },
        "rules": [
            {"nodes": "plane/spine-plane", "set": {"location": "/core"}},
            {"nodes": "plane/pod[1]", "set": {"location": "/row[1]"}},
            {"nodes": "plane/pod[2]", "set": {"location": "/row[2]"}},
            *(
                {
                    "links": "plane/uplink-1",
                    "match": {"ends": [f"plane/pod[{pod}]", "plane/spine-plane[1]"]},
                    "set": {"via": f"/trunk-{pod}"},
                }
                for pod in (1, 2)
            ),
        ],
        "domains": {
            "net": {"nodes": "**", "forwarding": {"routing": "shortest_paths"}}
        },
        "demands": {
            "d": {
                "source": "plane/pod[1]/leaf[1]",
                "destination": "plane/pod[2]/leaf[2]",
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

    def open_run(self, name):
        project = self.ok("/open", {"id": self.files()[name]})
        return project["selection"]["row_id"]


def _sdk(value):
    """NetLab's answer in the form that JSON carries."""
    return json.loads(json.dumps(value, allow_nan=False))


def _publish(folder, name, model):
    path = folder / f"{name}.yaml"
    path.write_text(yaml.safe_dump(model, sort_keys=False), encoding="utf-8")
    job = ModelJob(name, path, folder / f"{name}.run.json", outputs=_LOADS, workers=1)
    run_jobs([job], inputs=(path,))
    return job.output


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    folder = tmp_path_factory.mktemp("views")
    runs = {
        name: _publish(folder, name, model(*args))
        for name, model, args in (("clos", _clos, ()),)
    }
    return folder, runs


@pytest.fixture
def client(project):
    folder, _ = project
    listener = server.LocalServer(open_workspace(folder), server.load_assets())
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
    folder, _ = project
    path = folder / "clos.yaml"
    source = client.ok("/source", {"id": client.files()[path.name]})
    draft = {key: source[key] for key in ("id", "revision", "text")}
    focus = {"kind": "wire", "id": _BYPASS}

    # The draft differs from the saved bytes by one leading line at the same revision.
    edited = {**draft, "text": "# draft\n" + draft["text"]}
    lines = {}
    for request in (draft, edited):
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
        assert text[place["column"] - 1 :] == "10"
        lines[request["text"]] = place["line"]
    assert lines[edited["text"]] == lines[draft["text"]] + 1

    model = _model(edited["text"], path)
    group = {"holder": "plane/pod[2]", "family": None, "site": "row[2]"}
    places = [{"kind": "physical", "id": "core"}, {"kind": "physical", "id": "row[2]"}]
    for options in (
        {"ends": [_POD1, group]},
        {"ends": [{"kind": "node", "id": _BYPASS[2]}, _POD1], "kind": "wire"},
        {"ends": places},
        {"group": _POD1, "frame_focus": focus, "offset": 1, "limit": 2},
        {"query": "leaf", "focus": focus},
    ):
        reply = client.ok("/preview/objects", {**edited, **options})
        assert reply == _sdk(objects(model, **options))
    bypass = client.ok("/preview/objects", {**edited, "ends": [_POD1, group]})
    assert [item["ref"]["id"] for item in bypass["items"]] == [_BYPASS]
    for options in (
        {"section": "carriers", "focus": focus},
        {"section": "segments", "focus": places[0], "limit": 1},
    ):
        reply = client.ok("/preview/facts", {**edited, **options})
        assert reply == _sdk(facts(model, **options))
    for route, options, message in (
        ("/preview/objects", {"down": True}, "need a case"),
        ("/preview/objects", {"affected": True}, "need a case"),
        ("/preview/facts", {"section": "down"}, "route and carrier pages only"),
        ("/preview", {"focus": _POD1}, "kind and id"),
    ):
        assert message in client.refused(route, {**edited, **options})
    for route, body in (
        ("/preview/objects", {**edited, "row_id": "row"}),
        ("/preview/facts", {**edited, "case_index": 0, "section": "carriers"}),
        ("/preview/facts", edited),
        ("/preview", {**edited, "scope": None}),
    ):
        client.refused(route, body)

    # Editor bodies keep their larger budget, and their text limit.
    padded = {**edited, "text": edited["text"] + "#" * (64 * 1024) + "\n"}
    assert client.ok("/preview/objects", {**padded, "ends": places}) == _sdk(
        objects(model, ends=places)
    )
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
        ):
            client.refused(route, {**edited, **options}, 409, "conflict")
    finally:
        path.write_bytes(original)
    assert client.ok("/preview/objects", {**edited, "ends": places})["total"] == 1


def test_binding_places_leaves_the_sdk_answer_unchanged(project):
    """Places bind to checked files on the reply; NetLab's next answer is unchanged."""
    folder, _ = project
    path = folder / "clos.yaml"
    data = path.read_bytes()
    model = _model(data.decode("utf-8"), path)
    focus = {"kind": "wire", "id": _BYPASS}
    before = _sdk(preview_topology_view(model, focus=focus))
    checked = {"kind": "model", "source": "/checked/clos.yaml"}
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
    assert sources(bound) == {"/checked/clos.yaml"}
    assert sources(unchecked) == set()
    assert {key: _sdk(bound[key]) for key in before if key != "locations"} == {
        key: value for key, value in before.items() if key != "locations"
    }
