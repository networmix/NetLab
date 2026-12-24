"""Study and Case say what holds the maximum scale, in the words of a real answer."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

import netlab_ui
from netlab import ModelJob, read_run, run_jobs
from netlab.views import ScreenStudy, case_screen_view, study_view

STATIC = Path(netlab_ui.__file__).parent / "static"
TESTS = Path(__file__).parent
RING = """
units: {rate: Gb/s, resolution: 1}
network:
  nodes: {A: {}, B: {}, C: {}, D: {}}
  links:
    ab: {ends: [A, B], capacity: 25}
    bc: {ends: [B, C], capacity: 40}
    cd: {ends: [C, D], capacity: 25}
    ad: {ends: [A, D], capacity: 25}
domains:
  net: {nodes: '**', forwarding: {routing: shortest_paths}}
demands:
  x: {source: A, destination: C, rate: 20}
  y: {source: D, destination: B, rate: 6}
failures: {one: {links: '*', any: 1}}
questions:
  most: {type: max_scale, demands: [x, y], resolution: 0.5}
  placed: {type: placement, demands: [x, y], failures: one}
"""


@pytest.fixture(scope="module")
def recorded(tmp_path_factory):
    """Two rows that offer different loads to one ring."""
    folder = tmp_path_factory.mktemp("bottleneck")
    jobs = []
    for name, rate in (("light", 6), ("heavy", 9)):
        document = yaml.safe_load(RING)
        document["demands"]["y"]["rate"] = rate
        source = folder / f"{name}.yaml"
        source.write_text(yaml.safe_dump(document))
        jobs.append(ModelJob(name, source, folder / f"{name}.run.json", workers=1))
    run_jobs(tuple(jobs))
    runs = {job.output.name.split(".")[0]: read_run(job.output) for job in jobs}
    return ScreenStudy.from_runs(list(runs.values())), runs


@pytest.fixture(scope="module")
def play(tmp_path_factory):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js runs the client modules, and it is not installed")
    modules = tmp_path_factory.mktemp("screens") / "modules"
    shutil.copytree(STATIC, modules)
    (modules / "package.json").write_text('{"type": "module"}')

    def run(**steps):
        done = subprocess.run(
            [node, TESTS / "client_screen.mjs", modules, json.dumps(steps)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert done.returncode == 0, done.stderr
        return json.loads(done.stdout)

    return run


def test_study_shows_what_holds_each_row_beside_its_load(recorded, play):
    study, runs = recorded
    answer = study_view(study, selection={"question": "placed"})
    played = play(
        screen="study",
        state={"selection": {"question": "placed"}},
        answers={"first": answer},
        parts={"held": ".bottleneck-shown", "rows": "tr"},
        press="heavy, Scale: 1.5×",
    )
    light, heavy = (
        next(row for row in played["before"]["rows"] if row.startswith(name))
        for name in ("light", "heavy")
    )
    assert "26delivered 26" in light and "29delivered 29" in heavy
    assert played["before"]["held"][0].startswith(
        "light · scale 1.5×A and D, out50 Gb/s of capacity, 52 needed at 2×"
    )
    assert played["after"]["held"][0].startswith(
        "heavy · scale 1.5×A and D, out50 Gb/s of capacity, 58 needed at 2×"
    )
    # The chosen row belongs to the page and is no part of the question to the server.
    assert played["requests"] and not any("held" in item for item in played["requests"])
    (case,) = played["cases"]
    opened = case_screen_view(
        study, ref=case["ref"], load=lambda _: runs["heavy"], map=False
    )
    assert opened["variant"] == "heavy" and opened["healthy"]


def test_a_healthy_case_names_the_boundary_once(recorded, play):
    study, runs = recorded
    ref = {
        "record_revision": runs["light"].content_sha256,
        "question": "most",
        "study_index": 0,
        "case_index": 0,
    }
    first, drawn = (
        case_screen_view(study, ref=ref, load=lambda _: runs["light"], map=drawing)
        for drawing in (False, True)
    )
    parts = {"screen": ".screen", "panel": ".case-losses"}
    played = play(
        screen="case",
        state={"ref": ref},
        answers={"first": first, "map": drawn},
        parts=parts,
    )
    (screen,), (panel,) = played["after"]["screen"], played["after"]["panel"]
    assert "Scale 1.5× · bottleneck: A and D, out, 2 corridors" in screen
    assert screen.count("bottleneck") == 1
    assert panel.startswith("Corridors50 Gb/s of capacity, 52 needed at 2×")
    assert "A and D" not in panel
