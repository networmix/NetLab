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
SCRIPT = Path(__file__).with_name("client_order.mjs")
# Drawing needs a browser; the order of actions and replies does not.
DRAWINGS = {
    "topology.js": """
export * from "./topology-drawn.js";
export function mountTopology() {
  return new Proxy({}, { get: () => () => ({ status: "clear" }) });
}""",
    "sites.js": """
import { element } from "./dom.js";
export function createSiteMap() {
  return { root: element("div"), show() {}, present() {}, clear() {} };
}""",
}
EVIDENCE = [
    [path, {}]
    for path in ("/rows/r1", "/cases", "/case", "/sites", "/objects", "/facts")
    + ("/time", "/focus", "/preview/objects", "/preview/facts")
] + [["/preview", {"focus": {"kind": "node", "id": "A"}}]]
STATE = [
    [path, {}]
    for path in ("/source", "/input", "/preview", "/compare", "/save", "/files")
]


@pytest.fixture(scope="module")
def played(tmp_path_factory):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js runs the client modules, and it is not installed")
    folder = tmp_path_factory.mktemp("order")
    make_example("shared", folder)
    record = folder / "shared.run.json"
    netlab.run_jobs(
        [
            netlab.ModelJob(
                "shared", folder / "shared.yaml", record, names="/single-link"
            )
        ]
    )
    workspace = open_workspace(folder)
    try:
        files = workspace.project_view()["files"]
        (listed,) = [file for file in files if file["name"] == record.name]
        project = workspace.open_file({"id": listed["id"]})
        row = workspace.row_view(project["selection"]["row_id"])
        asked = {"row_id": row["id"], "question": "single-link"}
        cases = workspace.cases_view(asked)
        at = {**asked, "case_index": cases["items"][0]["ref"]["offset"]}
        replies = {
            "project": project,
            "row": row,
            "cases": cases,
            "opened": workspace.case_view(at),
            "sites": None,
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
    done = subprocess.run(
        [node, SCRIPT, modules, recorded, json.dumps(EVIDENCE + STATE)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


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
