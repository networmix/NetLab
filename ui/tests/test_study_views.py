"""What the workspace shows of a record is what the command line prints."""

import json
from pathlib import Path

import pytest

from netlab import read_run
from netlab.cli import main
from netlab.views import summary_text, summary_view
from netlab_ui import _inspection
from netlab_ui.workspace import open_workspace

MODELS = Path(__file__).parents[2] / "tests/data/models"


def _open(workspace, name):
    """Open a record of the listed folder and give its row in the project."""
    files = {file["name"]: file["id"] for file in workspace.project_view()["files"]}
    project = workspace.open_file({"id": files[name]})
    row_id = project["selection"]["row_id"]
    (row,) = [row for row in project["rows"] if row["id"] == row_id]
    return row


@pytest.fixture(scope="module")
def records(tmp_path_factory):
    folder = tmp_path_factory.mktemp("records")
    names = ("none", "under_cut", "exact_links", "margin_m3", "margin_two", "flow_cut")
    main(
        ["run", str(MODELS / "failover.yaml"), "--output-dir", str(folder)]
        + [part for name in names for part in ("--question", name)]
    )
    return folder


def test_a_row_carries_the_summary_of_the_command_line(records, capsys):
    path = records / "failover.run.json"
    main(["inspect", str(path)])
    printed = capsys.readouterr().out
    main(["inspect", str(path), "--json"])
    data = json.loads(capsys.readouterr().out)["data"]
    workspace = open_workspace(records)
    try:
        summary = _open(workspace, path.name)["summary"]
    finally:
        workspace.close()
    assert f"{summary_text(summary)}\n" == printed
    assert summary == data["summary"]
    questions = {item["name"]: item for item in summary["questions"]}
    (study,) = questions["under_cut"]["studies"]
    assert study["worst"]["ref"]["offset"] == 1
    assert study["worst"]["delivered"]["exact"] == "70/1"


def test_a_row_without_room_for_its_summary_still_opens(records, monkeypatch):
    run = read_run(records / "failover.run.json")
    whole = _inspection.record_row(run)
    assert whole["summary"] == json.loads(json.dumps(summary_view(run)))
    # An opening adds its receipt to the row in the same frame.
    size = len(_inspection._encode(whole)) + 512
    monkeypatch.setattr(_inspection, "MAX_ROW_SUMMARY", size)
    assert _inspection.record_row(run) == whole
    monkeypatch.setattr(_inspection, "MAX_ROW_SUMMARY", size - 1)
    short = _inspection.record_row(run)
    assert short["summary"] == {
        "reason": "The summary is too long for this list. Open the run to read it."
    }
    assert {**short, "summary": None} == {**whole, "summary": None}
    size = len(_inspection._encode(short)) + 512
    monkeypatch.setattr(_inspection, "MAX_ROW_SUMMARY", size - 1)
    kept = ("row", "status", "content_sha256", "questions_total", "warnings_total")
    assert _inspection.record_row(run) == {name: whole[name] for name in kept}


def test_the_first_listed_case_is_the_worst_of_the_summary(records):
    workspace = open_workspace(records)
    try:
        row = _open(workspace, "failover.run.json")
        base = {"row_id": row["id"], "question": "exact_links"}
        page = workspace.cases_view(base)
        second = workspace.cases_view({**base, "offset": 2, "limit": 2})
        numbered = workspace.cases_view({**base, "order": "case", "case_index": 3})
        worst = workspace.case_view(
            {**base, "case_index": page["items"][0]["ref"]["offset"]}
        )
    finally:
        workspace.close()
    (summary,) = [q for q in row["summary"]["questions"] if q["name"] == "exact_links"]
    (study,) = summary["studies"]
    first = page["items"][0]
    assert first["ref"] == study["worst"]["ref"] == worst["ref"]
    assert first["delivery"]["delivered"] == study["worst"]["delivered"]
    assert second["items"] == page["items"][2:4]
    assert [row["ref"]["offset"] for row in numbered["items"]] == list(range(8))


def test_refreshing_the_files_lists_the_shown_folder_again(records, tmp_path):
    (tmp_path / "runs").mkdir()
    (tmp_path / "gone.yaml").write_text("{}", encoding="utf-8")
    workspace = open_workspace(tmp_path)

    def names():
        return [file["name"] for file in workspace.refresh_files({})["files"]]

    try:
        before = {file["name"]: file for file in workspace.project_view()["files"]}
        (tmp_path / "gone.yaml").unlink()
        record = (records / "failover.run.json").read_bytes()
        (tmp_path / "new.run.json").write_bytes(record)
        assert "new.run.json" not in {
            file["name"] for file in workspace.project_view()["files"]
        }
        assert names() == ["runs", "new.run.json"]
        opened = _open(workspace, "new.run.json")

        workspace.open_file({"id": before["runs"]["id"]})
        (tmp_path / "runs" / "inner.run.json").write_bytes(record)
        assert names() == ["..", "inner.run.json"]
        # What was opened stays open.
        assert [row["id"] for row in workspace.project_view()["rows"]] == [opened["id"]]
    finally:
        workspace.close()


def test_a_project_of_one_file_keeps_its_file(records):
    workspace = open_workspace(records / "failover.run.json")
    try:
        listed = workspace.project_view()["files"]
        assert workspace.refresh_files({})["files"] == listed
    finally:
        workspace.close()
