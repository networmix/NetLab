"""The workspace answers the pages of one record by the id of its file."""

import json
from fractions import Fraction
from types import SimpleNamespace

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


def test_the_question_over_time_about_a_failure_of_a_draft(tmp_path, monkeypatch):
    asked = []

    def failure_over_time(model, question, causes):
        asked.append((tuple(model.questions.addresses), question, causes))
        return SimpleNamespace(
            question="q-over-time",
            exists=False,
            changes=(SimpleNamespace(path=("questions", "q-over-time"), value={}),),
            times=(
                SimpleNamespace(
                    field="spf_delay", value=Fraction(1, 2), unit="s", stated=True
                ),
            ),
        )

    monkeypatch.setattr("netlab.failure_over_time", failure_over_time, raising=False)
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump(_MODEL), encoding="utf-8")
    text = path.read_bytes()
    job, inputs = ModelJob("preview", path, path), {path: digest(text)}
    options = {"question": "q", "causes": [{}], "name": "model", "build_timeout": None}
    assert _render("over_time", (text, job, inputs, options)) == {
        "study": False,
        "question": "q-over-time",
        "exists": False,
        "changes": [{"path": ["questions", "q-over-time"], "value": {}}],
        "times": [{"label": "SPF delay", "value": 0.5, "unit": "s", "stated": True}],
    }
    assert asked == [(("q",), "q", [{}])]
