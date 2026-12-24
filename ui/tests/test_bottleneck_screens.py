"""Study and Case say what holds the maximum scale, in the words of a real answer."""

import json
import shutil
import subprocess
from fractions import Fraction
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
    """Rows of one ring: two offer one load, and one offers more."""
    folder = tmp_path_factory.mktemp("bottleneck")
    jobs = []
    for name, rate in (("light", 6), ("heavy", 9), ("twin", 6)):
        document = yaml.safe_load(RING)
        document["demands"]["y"]["rate"] = rate
        source = folder / f"{name}.yaml"
        source.write_text(yaml.safe_dump(document))
        jobs.append(ModelJob(name, source, folder / f"{name}.run.json", workers=1))
    run_jobs(tuple(jobs))
    runs = {job.output.name.split(".")[0]: read_run(job.output) for job in jobs}
    return ScreenStudy.from_runs([runs["light"], runs["heavy"]]), runs


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    """Node.js and a copy of the client modules that it can import."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js runs the client modules, and it is not installed")
    modules = tmp_path_factory.mktemp("screens") / "modules"
    shutil.copytree(STATIC, modules)
    (modules / "package.json").write_text('{"type": "module"}')
    return node, modules


@pytest.fixture(scope="module")
def play(client):
    node, modules = client

    def run(**steps):
        done = subprocess.run(
            [node, TESTS / "client_screen.mjs", modules],
            input=json.dumps(steps),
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
        parts={"held": ".bottleneck-shown", "rows": "tr", "loads": ".study-loads"},
        press="heavy, Scale: 1.5×",
    )
    light, heavy = (
        next(row for row in played["before"]["rows"] if row.startswith(name))
        for name in ("light", "heavy")
    )
    assert "26" in light and "29" in heavy
    # The loads stand in one column, and its head says once that they differ.
    assert "delivered" not in light + heavy
    heads = [row for row in played["before"]["rows"] if "Offered load" in row]
    assert len(heads) == 1 and heads[0].count("at different offered loads") == 1
    assert not played["before"]["loads"]
    assert played["before"]["held"][0].startswith(
        "light · scale 1.5×A and D, out50 Gb/s of capacity, 52 needed at 2.0×"
    )
    assert played["after"]["held"][0].startswith(
        "heavy · scale 1.5×A and D, out50 Gb/s of capacity, 58 needed at 2.0×"
    )
    # The chosen row belongs to the page and is no part of the question to the server.
    assert played["requests"] and not any("held" in item for item in played["requests"])
    (case,) = played["cases"]
    opened = case_screen_view(
        study, ref=case["ref"], load=lambda _: runs["heavy"], map=False
    )
    assert opened["variant"] == "heavy" and opened["healthy"]


def test_one_load_of_all_variants_is_said_once_under_the_table(recorded, play):
    _, runs = recorded
    study = ScreenStudy.from_runs([runs["light"], runs["twin"]])
    played = play(
        screen="study",
        state={"selection": {"question": "placed"}},
        answers={"first": study_view(study, selection={"question": "placed"})},
        parts={"rows": "tr", "loads": ".study-loads"},
    )
    assert not any("Offered load" in row for row in played["before"]["rows"])
    (line,) = played["before"]["loads"]
    assert line.startswith("Offered load with no failure: 26 Gb/s · the same total")


def test_study_passes_preparation_to_the_visible_case_in_the_same_tab(recorded, play):
    study, _ = recorded
    selection = {"question": "placed"}
    first = {"selection": selection, "focus": {"variant": "heavy"}}
    next_state = {"selection": selection, "focus": {"variant": "light"}}
    answers = [study_view(study, **state) for state in (first, next_state)]

    def worst(answer):
        parts = [
            row["worst"] for row in answer["participants"]["rows"][:8] if row["worst"]
        ]
        assert answer["distribution"]["metric"] == "delivery"
        return min(parts, key=lambda row: Fraction(row["value"]["exact"]))["case_query"]

    played = play(
        screen="study",
        state=first,
        nextState=next_state,
        followPrepared=True,
        answers={"first": answers[0], "next": answers[1]},
        parts={"notice": ".screen-notice"},
    )
    assert played["prepared"] == [
        {"body": worst(answers[0]), "cancellable": False},
        {"body": worst(answers[1]), "cancellable": False},
    ]
    assert played["opened"] == worst(answers[1])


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


@pytest.mark.parametrize("ends", ["AB", "BA"])
def test_the_map_marks_the_side_of_two_places_with_one_name(client, tmp_path, ends):
    # Node A has its own coordinates, and node B stands in the physical place A.
    document = yaml.safe_load(RING)
    document["physical"] = {"A": {"attrs": {"lat": 41, "lon": 10}}}
    document["network"] = {
        "nodes": {"A": {"attrs": {"lat": 45, "lon": 17}}, "B": {"location": "/A"}},
        "links": {"ab": {"ends": ["A", "B"], "capacity": {"A": 4, "B": 7}}},
    }
    document["demands"] = {"d": {"source": ends[0], "destination": ends[1], "rate": 2}}
    del document["failures"]
    document["questions"] = {
        "most": {"type": "max_scale", "demands": "d", "resolution": 0.5}
    }
    source = tmp_path / "names.yaml"
    source.write_text(yaml.safe_dump(document))
    job = ModelJob("names", source, tmp_path / "names.run.json", workers=1)
    run_jobs((job,))
    run = read_run(job.output)
    ref = {
        "record_revision": run.content_sha256,
        "question": "most",
        "study_index": 0,
        "case_index": 0,
    }
    study = ScreenStudy.from_runs([run])
    view = case_screen_view(study, ref=ref, load=lambda _: run, map=True)
    node, modules = client
    script = """
      const { readFileSync } = await import("node:fs");
      const { layoutNetwork, corridorsOf } = await import(process.argv[1] + "/network-layout.js");
      const { map, bottleneck } = JSON.parse(readFileSync(0, "utf8"));
      const { marks } = layoutNetwork(map, 860, 500, { scale: 1, x: 0, y: 0 });
      const { inside, corridors } = corridorsOf(map, bottleneck.boundary, marks);
      const nodes = mark => mark.sites.map(site => map.sites[site].ref.kind);
      console.log(JSON.stringify([inside.map(nodes), corridors.map(({ from, to }) => [nodes(from), nodes(to)])]));
    """
    done = subprocess.run(
        [node, "--input-type=module", "-e", script, modules],
        input=json.dumps(view),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    kind = {"A": ["node"], "B": ["physical"]}
    start, end = (kind[name] for name in ends)
    boundary = view["bottleneck"]["boundary"]
    assert boundary["direction"] == "out" and boundary["place_count"] == 1
    assert json.loads(done.stdout) == [[start], [[start, end]]]


def test_a_load_that_cannot_be_compared_is_said_beside_those_that_differ(
    recorded, play, tmp_path
):
    _, runs = recorded
    document = yaml.safe_load(RING)
    document["units"]["rate"] = "Mb/s"
    source = tmp_path / "small.yaml"
    source.write_text(yaml.safe_dump(document))
    job = ModelJob("small", source, tmp_path / "small.run.json", workers=1)
    run_jobs((job,))
    study = ScreenStudy.from_runs([runs["light"], runs["heavy"], read_run(job.output)])
    answer = study_view(study, selection={"question": "placed"})
    assert answer["load_comparison"]["pairs"] == {
        "total": 1,
        "different": 1,
        "unknown": 1,
    }
    played = play(
        screen="study",
        state={"selection": {"question": "placed"}},
        answers={"first": answer},
        parts={"rows": "tr"},
    )
    (head,) = (row for row in played["before"]["rows"] if "Offered load" in row)
    said = "at different offered loads; offered loads unknown in 1 of 1 pair"
    assert said in head


@pytest.mark.parametrize("fails", [False, True])
def test_a_scale_stands_once_and_says_how_many_seeds_it_is_of(play, tmp_path, fails):
    jobs = []
    # No step of the search fits the last seed.
    for seed, capacity in enumerate((25, 40, 45, 0)):
        document = yaml.safe_load(RING)
        for link in document["network"]["links"].values():
            link["capacity"] = capacity
        if fails:
            document["questions"]["most"]["failures"] = "one"
        source = tmp_path / f"{seed}.yaml"
        source.write_text(yaml.safe_dump(document))
        jobs.append(
            ModelJob(
                f"row-{seed}",
                source,
                tmp_path / f"{seed}.run.json",
                workers=1,
                coordinates={"design": "one", "seed": seed},
            )
        )
    run_jobs(tuple(jobs))
    study = ScreenStudy.from_runs(
        [read_run(job.output) for job in jobs],
        report={
            "axis": "design",
            "baseline": "one",
            "metrics": ["alpha_star"],
            "max_scale": "most",
        },
    )
    answer = study_view(study, selection={"question": "most"})
    (variant,) = answer["variants"]
    for name in ("scale", "alpha_star"):
        assert variant["values"][name]["seeds"] == {"used": 3, "total": 4}
    played = play(
        screen="study",
        state={"selection": {"question": "most"}},
        answers={"first": answer},
        parts={"rows": "tr"},
    )
    # With failures, the scale of the cases is not the one with no failure.
    names = [(item["key"], item["label"]) for item in answer["metrics"]]
    plan = ("alpha_star", "Scale α*")
    assert names == ([("scale", "Scale"), plan] if fails else [plan])
    head, row = played["before"]["rows"][:2]
    assert head.count("median of seeds") == len(names)
    assert row.count("3 of 4 seeds") == len(names)
    # The one column still opens the curve of its cases.
    assert answer["metrics"][0]["distribution"] == answer["distribution"]["metric"]
