"""The page keeps what a person chose, whatever they do before the reply arrives."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

import netlab_ui

STATIC = Path(netlab_ui.__file__).parent / "static"
TESTS = Path(__file__).parent
PROJECT = {
    "name": "study",
    "location": "/study",
    "can_create_model": True,
    "new_model_prefix": "/study/",
    "limits": {"solve_seconds": 60, "build_seconds": 30, "folder_depth": 8},
    "files": [],
    "folder_depth_limited": False,
    "inventory": [],
    "inventory_truncated": False,
    "rows": [],
    "job": None,
    "examples": [],
}
DRAFT = [
    ["/preview/objects", {}],
    ["/preview/facts", {}],
    ["/preview/sites", {}],
    ["/preview", {"focus": {"kind": "node", "id": "A"}}],
]
STATE = [[path, {}] for path in ("/source", "/input", "/preview", "/save", "/files")]


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    """Run a script against the client modules."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js runs the client modules, and it is not installed")
    folder = tmp_path_factory.mktemp("order")
    modules = folder / "modules"
    shutil.copytree(STATIC, modules)
    (modules / "package.json").write_text('{"type": "module"}')

    def play(script, steps):
        done = subprocess.run(
            [node, TESTS / script, modules],
            input=json.dumps(steps),
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert done.returncode == 0, done.stderr
        return json.loads(done.stdout)

    return play


@pytest.fixture(scope="module")
def played(client):
    return client("client_order.mjs", {"project": PROJECT, "reads": DRAFT + STATE})


@pytest.mark.parametrize("read", DRAFT, ids=lambda read: read[0])
def test_a_later_action_leaves_a_read_of_the_draft(played, read):
    key = json.dumps(read, separators=(",", ":"))
    assert played["orders"]["command"][key] == f"reply {read[0]}"
    assert played["orders"]["leave"][key] == "AbortError"


@pytest.mark.parametrize("read", STATE, ids=lambda read: read[0])
def test_a_later_action_replaces_a_request_about_the_project(played, read):
    key = json.dumps(read, separators=(",", ":"))
    assert played["orders"]["command"][key] == "superseded"


def test_the_status_line_names_the_file_until_it_is_open(client):
    shown = client("client_opening.mjs", PROJECT)
    for kind in ("model", "run"):
        name = f"Opening late.{kind}…"
        assert shown[kind] == [name, f"{name} 1 s", "Opening cancelled."]
    assert shown["opened"] == ""
