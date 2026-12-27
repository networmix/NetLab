"""The build of a Census step, which only a person starts."""

import json
from contextlib import closing
from importlib.metadata import requires
from threading import Event
from time import monotonic, sleep
from zipfile import ZipFile

import pytest
from packaging.requirements import Requirement

from netlab import census_available, pipeline
from netlab_ui import workspace as service
from netlab_ui._inspection import _render
from netlab_ui._worker_limits import CENSUS_MEMORY
from netlab_ui.workspace import WorkspaceError, open_workspace

RECIPE = """\
recipe:
  - add: {network: {nodes: {anchor: {}}}}
  - geography_from_census:
      uac_polygons: areas.zip
      tiger_roads: roads.zip
      conus_boundary: states.zip
      settings: {clustering: {metro_clusters: 2}}
  - sites: {pops: 1, dc_at: []}
"""


def test_census_checks_the_modules_in_topogens_geography_extra(monkeypatch):
    metadata = requires("netlab-topogen")
    assert metadata is not None
    modules = {
        requirement.name
        for line in metadata
        if (requirement := Requirement(line)).marker
        and requirement.marker.evaluate({"extra": "geography"})
        and not requirement.marker.evaluate({"extra": ""})
    }
    checked = set()
    missing = modules.copy()

    def find_spec(name):
        checked.add(name)
        return None if name in missing else object()

    monkeypatch.setattr(pipeline, "find_spec", find_spec)
    assert modules
    assert not census_available()
    missing.clear()
    assert census_available()
    assert checked == modules


@pytest.mark.parametrize(
    ("text", "census"),
    [
        ("# geography_from_census was too coarse here\nnetwork: {}\n", False),
        ("network: {nodes: {geography_from_census: {}}}\n", False),
        ('recipe: [{"geography\\u005ffrom_census": {}}]\n', True),
    ],
)
def test_build_limit_comes_from_a_parsed_recipe_step(tmp_path, text, census):
    source = tmp_path / "model.yaml"
    source.write_text(text)
    with closing(open_workspace(source)) as workspace:
        artifact = workspace._project.artifact((source.name,))
        staging = tmp_path / "staging"
        staging.mkdir()
        answer = _render("model_source", (artifact, staging))
        assert answer["census"] is census


def square(lon, lat, half):
    ring = [(-half, -half), (half, -half), (half, half), (-half, half), (-half, -half)]
    return {
        "type": "Polygon",
        "coordinates": [[[lon + x, lat + y] for x, y in ring]],
    }


@pytest.fixture
def folder(tmp_path):
    """Two cities on one road, in archives with the layers of the Census files."""
    pytest.importorskip("geopandas")
    cities = {"Aton": (-97.0, 38.0), "Beton": (-96.0, 38.1)}
    line = {"type": "LineString", "coordinates": list(cities.values())}
    layers = {
        "areas": [
            ({"UACE20": name, "NAME20": name, "ALAND20": 1000}, square(*at, 0.001))
            for name, at in cities.items()
        ],
        "roads": [({"MTFCC": "S1100"}, line)],
        "states": [({"STATEFP": "20"}, square(-96.5, 38, 2))],
    }
    for name, items in layers.items():
        features = [
            {"type": "Feature", "properties": said, "geometry": shape}
            for said, shape in items
        ]
        text = json.dumps({"type": "FeatureCollection", "features": features})
        with ZipFile(tmp_path / f"{name}.zip", "w") as bundle:
            bundle.writestr(f"{name}.geojson", text)
    (tmp_path / "m.yaml").write_text(RECIPE, encoding="utf-8")
    return tmp_path


def revision(workspace, key):
    return {"revision": workspace.input_revision({"id": key})["revision"]}


def draft(workspace):
    ids = {one["name"]: one["id"] for one in workspace.project_view()["files"]}
    source = workspace.source({"id": ids["m.yaml"]})
    inputs = [
        {"id": ids[name], **revision(workspace, ids[name])}
        for name in ("areas.zip", "roads.zip", "states.zip")
    ]
    return {
        **{name: source[name] for name in ("id", "revision", "text")},
        "inputs": inputs,
    }


def ended(workspace):
    until = monotonic() + 60
    while (view := workspace.step_build({}))["status"] == "running":
        assert monotonic() < until
        sleep(0.05)
    return view


def refusal(workspace, request):
    with pytest.raises(WorkspaceError) as error:
        workspace.preview_drawing(request)
    (issue,) = error.value.issues
    assert issue["message"].endswith("The map from Census data has not been built.")
    return [issue["rule"]]


def test_a_check_uses_the_map_that_a_person_had_built(folder):
    workspace = open_workspace(folder)
    try:
        assert workspace.step_build({})["status"] is None
        model = draft(workspace)
        assert refusal(workspace, {**model, "row": 0}) == ["explicit-build"]
        started = workspace.build_steps(model)
        assert (started["status"], started["model"]) == ("running", model["id"])
        view = ended(workspace)
        assert view["status"] == "completed", view
        assert view["step"] == {"index": 3, "name": "sites", "total": 3}
        escaped = model["text"].replace(
            "geography_from_census", '"geography\\u005ffrom_census"'
        )
        checked = workspace.preview_drawing({**model, "text": escaped, "row": 0})
        assert checked["physical"]
        assert checked["census"] is True
        # The steps after the map are made again without another build of it.
        more = model["text"].replace("pops: 1", "pops: 2")
        assert workspace.preview_drawing({**model, "text": more, "row": 0})["physical"]
        # Another map needs a build of its own.
        other = model["text"].replace(
            "metro_clusters: 2}", "metro_clusters: 2, coordinate_precision: 3}"
        )
        assert refusal(workspace, {**model, "text": other, "row": 0}) == [
            "explicit-build"
        ]
    finally:
        workspace.close()


def test_one_build_at_a_time_that_a_person_can_stop(folder, monkeypatch):
    workspace = open_workspace(folder)
    building, limits = Event(), {}
    inspect = service.inspect

    def held(operation, *values, **options):
        if operation != "build":
            return inspect(operation, *values, **options)
        limits.update(options)
        building.set()
        assert options["cancel"].wait(30)
        raise WorkspaceError("Cancelled.", code="cancelled", status=409)

    monkeypatch.setattr(service, "inspect", held)
    try:
        model = draft(workspace)
        workspace.build_steps(model)
        assert building.wait(10)
        assert limits["memory"] == CENSUS_MEMORY
        with pytest.raises(WorkspaceError) as error:
            workspace.build_steps(model)
        assert (error.value.code, error.value.status) == ("busy", 409)
        workspace.cancel_step_build({})
        assert ended(workspace)["status"] == "cancelled"
    finally:
        workspace.close()


def test_a_run_of_a_census_model_has_the_time_and_memory_of_its_map(
    folder, monkeypatch
):
    workspace = open_workspace(folder)
    launched = []

    def launch(self, jobs, inputs, report, build_timeout, **options):
        launched.append((build_timeout, options["census"]))
        return {}

    monkeypatch.setattr(service.Workspace, "_launch", launch)
    try:
        model = draft(workspace)
        study = {name: model[name] for name in ("id", "revision", "inputs")}
        workspace.start({"study": study})
        workspace.start({"study": {**study, "build_timeout": 40}})
        assert launched == [(service.MAX_BUILD_SECONDS, True), (40, True)]
    finally:
        workspace.close()


def test_a_save_and_a_question_over_time_use_the_built_map(folder):
    small = """\
units: {rate: Gb/s, time: s, resolution: 0.0009765625}
recipe:
  - add:
      network: {nodes: {a: {}, b: {}}, links: {ab: {ends: [a, b], capacity: 10}}}
      rules: [{nodes: '**', set: {detection_time: 1, fib_update_time: 1}}]
      domains: {all: {nodes: [a, b], spf_delay: 0.5, forwarding: {routing: shortest_paths, admission: none}}}
      demands: {d: {source: a, destination: b, rate: 1}}
      failures: {any: {links: [ab], any: 1}}
      questions: {q: {type: placement, demands: d, failures: any}}
"""
    census = RECIPE.split("\n", 2)[2].split("  - sites")[0]
    (folder / "m.yaml").write_text(small + census, encoding="utf-8")
    workspace = open_workspace(folder)
    try:
        model = draft(workspace)
        cause = {"failure": "any", "effect": "down", "element": {"link": "ab"}}
        asked = {**model, "question": "q", "causes": [cause], "name": "m"}
        # Neither of them begins the build.
        with pytest.raises(WorkspaceError) as error:
            workspace.preview_over_time(asked)
        assert [one["rule"] for one in error.value.issues] == ["explicit-build"]
        saved = workspace.save({**model, "text": model["text"] + "# one\n"})
        assert [one["rule"] for one in saved["validation"]["issues"]] == [
            "explicit-build"
        ]
        model = draft(workspace)
        workspace.build_steps(model)
        view = ended(workspace)
        assert view["status"] == "completed", view
        assert workspace.preview_over_time({**asked, **model})["changes"]
        saved = workspace.save({**model, "text": model["text"] + "# two\n"})
        assert "validation" not in saved
    finally:
        workspace.close()
