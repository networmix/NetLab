"""View routes over a real local listener, compared with NetLab for the same arguments."""

import json
from http.client import HTTPConnection
from threading import Thread

import pytest
import yaml
from netlab_model import build_model, read_document

from netlab import ModelJob, StaticSelection, read_run, run_jobs
from netlab.views import (
    RunExplorer,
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


def _spokes(count):
    """One scope per spoke wire; extra physical objects force a neighborhood."""
    return {
        "units": {"rate": "Gb/s", "resolution": 1},
        "physical": {"block": {"count": 1025}},
        "network": {
            "nodes": {**{f"a{i}": {} for i in range(count)}, "end": {}},
            "links": {
                f"wire{i}": {"ends": [f"a{i}", "end"], "capacity": 20}
                for i in range(count)
            },
        },
        "domains": {
            f"scope{i}": {
                "nodes": [f"a{i}", "end"],
                "forwarding": {"routing": "shortest_paths"},
            }
            for i in range(count)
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
        for name, model, args in (
            ("clos", _clos, ()),
            ("spokes", _spokes, (17,)),
        )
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


def test_case_rows_and_evidence_equal_the_sdk(project, client):
    """Condition 17: each reply is NetLab's answer for the same arguments."""
    _, runs = project
    explorer = RunExplorer(read_run(runs["clos"]))
    row = {"row_id": client.open_run("clos.run.json"), "question": "probe"}
    case = {**row, "case_index": 1}
    spine = {"kind": "node", "id": "plane/pod[1]/spine[1]"}
    scope = {"kind": "domain", "address": "net"}
    places = [{"kind": "physical", "id": "row[1]"}, {"kind": "physical", "id": "core"}]

    def same(path, options, *positions):
        name = "case_rows" if path == "/cases" else path.strip("/")
        sdk = getattr(explorer, name)("probe", *positions, **options)
        sent = {**(case if positions else row), **options}
        reply = client.ok(path, sent)
        assert reply == _sdk(sdk)
        return reply

    before = same("/case", {}, 1)
    assert before["navigation"]["effects"]["down"]["total"] == 2
    same("/case", {"focus": spine, "scope": scope}, 1)
    same("/case", {"focus": None, "scope": None, "resolve_delay": False}, 1)
    same("/cases", {"offset": 1, "limit": 1})
    same("/cases", {"order": "case", "case_index": 1})
    sites = same("/sites", {}, 1)
    ends = [sites["sites"][end]["ref"] for end in sites["lines"][0]["ends"]]
    between = same("/objects", {"sites": ends}, 1)
    assert between["total"] == len(sites["lines"][0]["objects"])
    # Ends in the logical layer: two group keys, or a node and a group key.
    pair = same("/objects", {"ends": [_POD1, _PLANE1]}, 1)
    assert pair["total"] == 2
    assert {(item["state"], item["in_frame"]) for item in pair["items"]} == {
        ("down", True)
    }
    assert same("/objects", {"ends": [_PLANE1, spine]}, 1)["items"] == pair["items"]
    # Ends in the physical layer: carriers between two places.
    carriers = same("/objects", {"ends": places}, 1)
    assert [item["ref"]["id"] for item in carriers["items"]] == ["trunk-1"]
    assert same("/objects", {"down": True}, 1)["items"] == pair["items"]
    affected = same("/objects", {"affected": True, "kind": "wire", "limit": 64}, 1)
    assert affected["total"] >= pair["total"]
    members = same("/objects", {"group": _POD1, "query": "spine", "limit": 1}, 1)
    assert (members["total"], len(members["items"])) == (2, 1)
    same("/objects", {"group": _POD1, "frame_focus": spine, "offset": 1}, 1)
    same("/objects", {"focus": spine, "frame_focus": None, "kind": "all"}, 1)
    for options in (
        {"section": "load_directions", "scope": scope, "offset": 2, "limit": 3},
        {"section": "load_scopes", "focus": spine},
        {
            "section": "carriers",
            "focus": {"kind": "wire", "id": pair["items"][0]["ref"]["id"]},
        },
        {"section": "segments", "focus": places[0]},
        {"section": "down"},
    ):
        same("/facts", options, 1)
    # Reading rows never changes the frame.
    assert client.ok("/case", case) == before


def test_form_and_netlab_refusals_are_400_and_the_reader_continues(project, client):
    """Condition 17: field names and SDK values give 400; strict JSON and 413 remain."""
    _, runs = project
    explorer = RunExplorer(read_run(runs["clos"]))
    row_id = client.open_run("clos.run.json")
    case = {"row_id": row_id, "question": "probe", "case_index": 1}
    expected = _sdk(explorer.objects("probe", 1, group=_POD1))
    draft = {"id": client.files()["clos.yaml"], "text": "", "revision": "r"}
    fields = "Unexpected or missing request fields."
    for path, body, message in (
        ("/objects", {**case, "unknown": 1}, fields),
        ("/objects", {**case, "text": ""}, fields),
        ("/objects", {**draft, **case}, fields),
        ("/facts", case, fields),
        ("/case", {**case, "section": "down"}, fields),
        ("/case", {**case, "case_index": False}, "nonnegative positional index"),
    ):
        assert message in client.refused(path, body)
    for path, options, message in (
        ("/objects", {"focus": {**_POD1}}, "A focus needs kind and id"),
        ("/objects", {"focus": {"kind": "node", "id": "x", "extra": 1}}, "kind and id"),
        ("/objects", {"group": {**_POD1, "extra": None}}, "holder, family and site"),
        ("/objects", {"group": {**_POD1, "site": 1}}, "text or null"),
        ("/objects", {"ends": [_POD1]}, "two ends"),
        ("/objects", {"kind": "folder"}, "Unknown object kind"),
        ("/objects", {"limit": 65}, "limit"),
        ("/objects", {"down": 1}, "down must be a boolean"),
        ("/case", {"focus": _POD1}, "kind and id"),
        ("/case", {"scope": {"kind": "area", "address": "net"}}, "domain or mesh"),
        ("/facts", {"section": "anything"}, "Unknown case evidence section"),
        (
            "/facts",
            {"section": "down", "scope": {"kind": "domain", "address": "net"}},
            "scope",
        ),
        (
            "/facts",
            {
                "section": "load_directions",
                "focus": None,
                "scope": {"kind": "domain", "address": "none"},
            },
            "no such load scope",
        ),
    ):
        assert message in client.refused(path, {**case, **options})
        assert client.ok("/objects", {**case, "group": _POD1}) == expected

    # The value checks that the route once repeated now come from NetLab.
    row = {"row_id": row_id, "question": "probe"}
    wire = {"kind": "wire", "id": _BYPASS}
    duct = {"kind": "physical", "id": "trunk-1"}
    node = {"kind": "node", "id": _BYPASS[1]}
    down = {**case, "section": "down"}
    page_limit = "page limit must be an integer from 1 to 64"
    for path, body, message in (
        ("/cases", {**row, "offset": True}, "page offset must be a nonnegative"),
        ("/cases", {**row, "limit": 0}, page_limit),
        ("/cases", {**row, "limit": 65}, page_limit),
        ("/case", {**case, "resolve_delay": 1}, "resolve_delay must be a boolean"),
        ("/case", {**case, "focus": {**wire, "id": _BYPASS[:2]}}, "both endpoints"),
        ("/objects", {**case, "query": "x" * 1025}, "at most 1024 characters"),
        ("/objects", {**case, "affected": 1}, "affected must be a boolean"),
        ("/facts", {**down, "offset": False}, "offset must be a nonnegative"),
        ("/facts", {**down, "limit": 65}, "limit must be between 1 and 64"),
        ("/facts", {**down, "focus": node}, "accept focus"),
        ("/facts", {**case, "section": "carriers"}, "carriers requires a wire"),
        ("/facts", {**case, "section": "carriers", "focus": duct}, "requires a wire"),
        ("/facts", {**case, "section": "segments"}, "segments requires a physical"),
        (
            "/facts",
            {**case, "section": "segments", "focus": wire},
            "requires a physical",
        ),
    ):
        assert message in client.refused(path, body)
    # An explicit null focus means no focus.
    assert client.ok("/facts", {**down, "focus": None}) == _sdk(
        explorer.facts("probe", 1, section="down")
    )
    assert client.ok("/objects", {**case, "group": _POD1}) == expected

    # Strict JSON applies inside nested selectors, before any view runs.
    repeated = json.dumps({**case, "group": _POD1})[:-1] + ', "group": null}'
    for body in (
        repeated.encode(),
        json.dumps({**case, "focus": {"kind": "node", "id": "x"}})
        .replace('"id": "x"', '"id": "x", "id": "y"')
        .encode(),
        json.dumps({**case, "offset": 0}).replace("0}", "NaN}").encode(),
    ):
        client.refused("/objects", body)
    too_large = {**case, "query": "x" * (32 * 1024)}
    client.refused("/objects", too_large, 413, "too_large")
    assert client.ok("/objects", {**case, "group": _POD1}) == expected


def test_group_key_focus_is_refused_while_portable_refusals_remain(project, client):
    """Condition 12: a group key is never a focus; other stale objects stay rejected."""
    _, runs = project
    published = read_run(runs["clos"])
    row_id = client.open_run("clos.run.json")
    status, detail = client.send("GET", f"/rows/{row_id}")
    assert status == 200
    ref = RunExplorer(published).case("probe", 1)["ref"]
    selection = {
        "row": published.row,
        "content_sha256": published.content_sha256,
        "case_question": "probe",
        "case": {name: ref[name] for name in ("study", "state", "index", "offset")},
        "view": {"layer": "logical", "projection": "plan"},
    }

    def restore(obj):
        return {
            "row_id": row_id,
            "record_revision": detail["record_revision"],
            "operation": "restore",
            "selection": json.dumps({**selection, "object": obj}),
        }

    message = client.refused("/focus", restore(_POD1))
    assert "group key" in message
    stale = client.ok("/focus", restore({"kind": "node", "id": "plane/absent"}))
    assert (stale["status"], stale["field"]) == ("rejected", "object")
    node = {"kind": "node", "id": "plane/pod[1]/leaf[1]"}
    accepted = client.ok("/focus", restore(node))
    assert accepted["status"] == "accepted"
    assert accepted["selection"]["object"] == node
    other = {**selection, "content_sha256": "sha256:" + "0" * 64, "object": node}
    reply = client.ok("/focus", {**restore(node), "selection": json.dumps(other)})
    assert (reply["status"], reply["field"]) == ("rejected", "content_sha256")


@pytest.mark.parametrize("focus", [None, "a0", "a9"])
def test_scope_continuation_reads_the_same_frame(project, client, focus):
    """Condition 7: the 17th scope continues with the case's focus, including null."""
    _, runs = project
    outcome = read_run(runs["spokes"])["probe"]
    ref = None if focus is None else {"kind": "node", "id": focus}
    case = {
        "row_id": client.open_run("spokes.run.json"),
        "question": "probe",
        "case_index": 0,
    }
    view = client.ok("/case", {**case, "focus": ref})
    assert view["navigation"]["mode"] == "neighborhood"
    scopes = view["loads"]["scopes"]
    assert (scopes["total"], len(scopes["items"])) == (17, 16)
    continuation = scopes["continuation"]
    assert continuation == {"section": "load_scopes", "focus": ref, "offset": 16}
    rest = client.ok("/facts", {**case, **continuation})
    assert rest == _sdk(facts(outcome, 0, **continuation))
    (last,) = rest["items"]
    assert last == {
        "scope": {"kind": "domain", "address": "scope9"},
        "nonzero": int(focus == "a9"),
    }
    directions = {"section": "load_directions", "scope": last["scope"], "limit": 64}
    every = client.ok("/facts", {**case, **directions})
    assert every == _sdk(facts(outcome, 0, **directions))
    assert every["total"] == 34
    selected = client.ok("/case", {**case, "focus": ref, "scope": last["scope"]})
    assert selected["loads"]["scope"] == last["scope"]
    message = client.refused(
        "/facts",
        {
            **case,
            "section": "load_directions",
            "focus": ref or {"kind": "node", "id": "a0"},
        },
    )
    assert "accept focus" in message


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
