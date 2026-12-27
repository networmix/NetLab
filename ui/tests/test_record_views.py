"""The workspace answers the pages of one record by the id of its file."""

import json
from contextlib import closing
from copy import deepcopy

import pytest
import yaml

from netlab import ModelJob, run_jobs
from netlab_ui._inspection import _render
from netlab_ui._project_files import digest
from netlab_ui.workspace import WorkspaceError, open_workspace
from ui.tests.test_server import post, service

__all__ = ["service"]  # A fixture.

_MODEL = {
    "network": {
        "nodes": {"A": {}, "B": {}},
        "links": {
            "one": {"ends": ["A", "B"], "capacity": 10},
            "two": {"ends": ["A", "B"], "capacity": 5},
        },
    },
    "domains": {"all": {"nodes": "**", "forwarding": {"routing": "shortest_paths"}}},
    "demands": {"d": {"source": "A", "destination": "B", "rate": 12}},
    "failures": {"any": {"links": "**", "any": 1}},
    "questions": {"q": {"type": "placement", "demands": "d", "failures": "any"}},
}


@pytest.fixture
def workspace(tmp_path):
    run_jobs((ModelJob("r", _MODEL, tmp_path / "r.run.json", workers=1),))
    workspace = open_workspace(tmp_path)
    try:
        yield workspace
    finally:
        workspace.close()


def _file(workspace):
    (one,) = workspace.project_view()["files"]
    return one["id"]


def test_the_views_of_a_record(workspace):
    key = _file(workspace)
    network = workspace.screen_record({"id": key, "view": "network"})
    assert {wire["identity"][0] for wire in network["wires"]} == {"one", "two"}
    listed = workspace.screen_record({"id": key, "view": "failures", "query": "A"})
    first, _ = listed["list"]["rows"]
    named = {"id": key, "question": "q", "case": first["case"]}
    failure = workspace.screen_record({**named, "view": "failure"})
    assert failure["row"]["causes"][0]["address"] == "one"
    assert failure["ask"]["question"] == "q"
    # The project has no file of this record's model.
    assert failure["source"].keys() == {"id", "row"}
    moment = {**named, "view": "failure_moment", "at": "after"}
    assert workspace.screen_record(moment)["down"]["wires"] == [["one", "A", "B"]]


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ({"view": "case_screen"}, "Unknown view"),
        ({"view": ["network"]}, "Unknown view"),
        ({"view": "network", "question": "q"}, "Unexpected or missing"),
        ({"view": "failure", "question": 3}, "Expected text"),
        ({"view": "failure", "question": "q", "case": -1}, "positional index"),
        ({"view": "failure", "question": "q", "case": 9}, "has no case 9"),
        ({"view": "failure", "question": "x", "case": 0}, "Unknown list"),
        (
            {"view": "failure_moment", "question": "q", "case": 0, "at": "x"},
            "Write before, after or an exact time",
        ),
        (
            {"view": "failure_moment", "question": "q", "case": 0, "at": "0"},
            "over time",
        ),
    ],
)
def test_a_wrong_request_is_refused_and_the_record_stays_open(workspace, body, message):
    key = _file(workspace)
    with pytest.raises(WorkspaceError, match=message) as error:
        workspace.screen_record({"id": key, **body})
    assert error.value.status == 400
    assert workspace.screen_record({"id": key, "view": "failures"})["list"]


def test_an_unknown_file_and_the_route(workspace, service):  # noqa: F811
    with pytest.raises(WorkspaceError, match="file"):
        workspace.screen_record({"id": "gone", "view": "network"})
    service.workspace = workspace
    body = json.dumps({"id": _file(workspace), "view": "failures"}).encode()
    status, _, reply = post(service, "/api/v1/screens/record", body)
    assert status == 200
    assert json.loads(reply)["questions"][0]["name"] == "q"


def test_the_question_over_time_about_a_failure_of_a_draft(tmp_path):
    path = tmp_path / "model.yaml"
    timers = {"nodes": "**", "set": {"detection_time": 1, "fib_update_time": 1}}
    model = _MODEL | {
        "units": {"rate": "Gb/s", "time": "s", "resolution": 0.0009765625},
        "rules": [timers],
        "domains": {"all": _MODEL["domains"]["all"] | {"spf_delay": 0.5}},
    }

    def ask(document):
        text = yaml.safe_dump(document).encode()
        job, inputs = ModelJob("preview", path, path), {path: digest(text)}
        path.write_bytes(text)
        cause = {"failure": "any", "effect": "down", "element": {"link": "one"}}
        options = {"question": "q", "causes": [cause], "name": "model"}
        options |= {"build_timeout": None, "built": None}
        return _render("over_time", (text, job, inputs, options))

    found = ask(model)
    assert (found["study"], found["exists"]) == (False, False)
    failure, question = found["changes"]
    assert (failure["path"][0], question["path"]) == (
        "failures",
        ["questions", found["question"]],
    )
    assert question["value"]["type"] == "loss_over_time"
    spf = {"label": "SPF delay", "value": 0.5, "unit": "s", "stated": True}
    spf |= {"field": "spf_delay", "required": False}
    assert spf | {"targets": ["all"], "count": 1} in found["times"]
    assert [
        (one["value"], one["targets"])
        for one in found["times"]
        if one["label"] == "Detection time"
    ] == [(1, ["A", "B"])]
    # With the changes in the file, NetLab finds the question there.
    for change in found["changes"]:
        section, name = change["path"]
        model = model | {section: model[section] | {name: change["value"]}}
    again = ask(model)
    assert (again["question"], again["exists"], again["changes"]) == (
        found["question"],
        True,
        [],
    )


def test_a_missing_spf_delay_is_asked_for_and_the_check_is_a_request_of_its_own(
    tmp_path,
):
    path = tmp_path / "model.yaml"
    times = {"detection_time": 1, "fib_update_time": 1, "local_repair": True}
    timers = {"nodes": "**", "set": times}
    model = _MODEL | {
        "units": {"rate": "Gb/s", "time": "s", "resolution": 0.0009765625},
        "rules": [timers],
        "domains": {"group": {"domains": {"all": _MODEL["domains"]["all"]}}},
        "demands": {"d": _MODEL["demands"]["d"] | {"rate": 3}},
    }
    cause = {"failure": "any", "effect": "down", "element": {"link": "one"}}
    path.write_text(yaml.safe_dump(model))
    with closing(open_workspace(path)) as workspace:
        (key,) = [
            one["id"]
            for one in workspace.project_view()["inventory"]
            if one["name"] == path.name
        ]
        source = workspace.source({"id": key})
        body = {
            "id": key,
            "revision": source["revision"],
            "question": "q",
            "causes": [cause],
            "name": "model",
        }

        def ask(document, check=False):
            text = {"text": yaml.safe_dump(document)}
            call = workspace.check_over_time if check else workspace.preview_over_time
            return call(body | text)

        found = ask(model)
        (required,) = found["required"]
        assert required == {
            "path": ["domains", "group", "domains", "all", "spf_delay"],
            "label": "SPF delay",
            "unit": "s",
            "target": "group/all",
        }
        assert all(change["value"] is not None for change in found["changes"])
        # A question already in the file needs the missing timer as well.
        saved = deepcopy(model)
        for change in found["changes"]:
            section, name = change["path"]
            saved.setdefault(section, {})[name] = change["value"]
        missing = ask(saved)
        assert missing["exists"] and not missing["changes"]
        assert missing["question"] == found["question"]
        assert missing["required"] == [required]
        saved["domains"]["group"]["domains"]["all"]["spf_delay"] = 2
        ready = ask(saved)
        assert ready["exists"] and ready["question"] == found["question"]
        assert ready["required"] == []
        model["domains"]["group"]["domains"]["all"]["spf_delay"] = 2
        again = ask(model)
        assert again["required"] == []
        assert ask(model, check=True) == {"question": again["question"]}
        # NetLab has a question for more traffic too, and only the simulator refuses it.
        assert ask(model | {"demands": _MODEL["demands"]})["changes"]
        with pytest.raises(WorkspaceError, match="NetLab-Sim cannot limit traffic"):
            ask(model | {"demands": _MODEL["demands"]}, check=True)
        workspace.cancel_inspection({"id": "left"})
        with pytest.raises(WorkspaceError, match="cancelled"):
            workspace.check_over_time(
                body | {"text": yaml.safe_dump(model)}, inspection="left"
            )
