"""The page keeps what a person chose, whatever they do before the reply arrives."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

import netlab
import netlab_ui
from netlab_ui.examples import make_example
from netlab_ui.workspace import open_workspace

STATIC = Path(netlab_ui.__file__).parent / "static"
TESTS = Path(__file__).parent
# Drawing needs a browser; the order of actions and replies does not.
DRAWINGS = {
    "topology.js": """
export * from "./topology-drawn.js";
export function mountTopology() {
  return new Proxy({}, { get: () => () => ({ status: "clear" }) });
}""",
}
EVIDENCE = [
    [path, {}]
    for path in (
        "/rows/r1",
        "/run-summary",
        "/cases",
        "/case",
        "/sites",
        "/objects",
        "/facts",
    )
    + ("/time", "/focus", "/preview/objects", "/preview/facts")
] + [["/preview", {"focus": {"kind": "node", "id": "A"}}]]
STATE = [
    [path, {}]
    for path in ("/source", "/input", "/preview", "/compare", "/save", "/files")
]


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    """Run a script against the client modules and the replies of one record."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js runs the client modules, and it is not installed")
    folder = tmp_path_factory.mktemp("order")
    make_example("shared", folder)
    record = folder / "shared.run.json"
    netlab.run_jobs(
        [netlab.ModelJob("shared", folder / "shared.yaml", record, names="/duct-cut")]
    )
    workspace = open_workspace(folder)
    try:
        files = workspace.project_view()["files"]
        (listed,) = [file for file in files if file["name"] == record.name]
        project = workspace.open_file({"id": listed["id"]})
        row = workspace.row_view(project["selection"]["row_id"])
        asked = {"row_id": row["id"], "question": "duct-cut"}
        cases = workspace.cases_view(asked)
        offsets = [item["ref"]["offset"] for item in cases["items"][:2]]
        at = {**asked, "case_index": offsets[0]}
        replies = {
            "project": project,
            "row": row,
            "cases": cases,
            "opened": workspace.case_view(at),
            "views": {
                offset: workspace.sites_view(
                    {**asked, "case_index": offset, "with_map": True}
                )
                for offset in offsets
            },
        }
    finally:
        workspace.close()
    modules = folder / "modules"
    shutil.copytree(STATIC, modules)
    (modules / "package.json").write_text('{"type": "module"}')
    (modules / "topology.js").rename(modules / "topology-drawn.js")
    for name, text in DRAWINGS.items():
        (modules / name).write_text(text)
    recorded = folder / "replies.json"
    recorded.write_text(json.dumps(replies))

    def play(script, steps):
        done = subprocess.run(
            [node, TESTS / script, modules, recorded, json.dumps(steps)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert done.returncode == 0, done.stderr
        return json.loads(done.stdout)

    return play, offsets


@pytest.fixture(scope="module")
def played(client):
    play, _ = client
    return play("client_order.mjs", EVIDENCE + STATE)


@pytest.mark.parametrize("picked", ["case", "run"])
def test_a_case_opens_when_it_is_picked_again_before_its_reply(played, picked):
    assert "Unable" not in played[picked]["shown"]
    assert "delivered" in played[picked]["shown"]
    assert played[picked]["reads"] == 1


@pytest.mark.parametrize("read", EVIDENCE, ids=lambda read: read[0])
def test_a_later_action_leaves_a_read_of_evidence(played, read):
    key = json.dumps(read, separators=(",", ":"))
    assert played["orders"]["command"][key] == f"reply {read[0]}"
    assert played["orders"]["leave"][key] == "AbortError"


@pytest.mark.parametrize("read", STATE, ids=lambda read: read[0])
def test_a_later_action_replaces_a_request_about_the_project(played, read):
    key = json.dumps(read, separators=(",", ":"))
    assert played["orders"]["command"][key] == "superseded"


def test_the_site_map_never_shows_one_case_beside_another(client):
    play, (first, second) = client
    lost, kept = ["run", first], ["run", second]
    seen = play(
        "client_sites.mjs",
        {
            "case": [lost, "reply", kept, "click", "reply"],
            "run": [lost, "reply", ["other", first], "reply"],
            "return": [lost, "reply", kept, lost, "reply"],
            "clear": [lost, "reply", "clear", lost, "reply"],
            "fail": [lost, "reply", kept, "fail", lost, "reply"],
            "same": [lost, "reply", lost],
        },
    )
    empty = {"facts": "", "buttons": 0, "choices": 0, "drawn": 0}
    empty |= {"label": "Network by site", "waiting": True}
    whole = seen["case"]["shown"][1]
    assert (
        "1 demand loses traffic" in whole["facts"]
        and whole["buttons"]
        and whole["choices"]
    )
    assert not whole["waiting"]
    # While a reply is on its way, nothing of the former case is left to read or open.
    assert seen["case"]["shown"][2:4] == [empty, empty]
    assert seen["case"]["shown"][4]["facts"] not in ("", whole["facts"])
    for name in ("run", "return", "clear", "fail"):
        steps = seen[name]["shown"]
        assert steps[0] == steps[-2] == empty, name
        assert steps[-1] == whole, name
    assert seen["clear"]["shown"][2] == {**empty, "waiting": False}
    assert seen["fail"]["shown"][3] == empty
    assert seen["same"]["shown"][1:] == [whole, whole]
    # The map under the network is read once for a run.
    asked = {name: [ask[2] for ask in item["asked"]] for name, item in seen.items()}
    assert asked == {
        "case": [True, False],
        "run": [True, True],
        "return": [True, False, False],
        "clear": [True, False],
        "fail": [True, False, False],
        "same": [True],
    }


def test_a_drawing_shown_in_full_stands_above_the_closed_site_map(played):
    assert played["case"]["leads"] is False


def test_the_status_line_names_the_file_until_it_is_open(client):
    play, _ = client
    shown = play("client_opening.mjs", [])
    for kind in ("model", "run"):
        name = f"Opening late.{kind}…"
        assert shown[kind] == [name, f"{name} 1 s", "Opening cancelled."]
    assert shown["opened"] == ""
