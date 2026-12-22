"""Link loads over time through the workspace: the recording request and /time."""

from pathlib import Path
from shutil import copyfile

import pytest
import yaml

from netlab import ModelJob, TimeSelection, read_run, views
from netlab.jobs import _publish, _run_job
from netlab_ui.workspace import WorkspaceError, open_workspace

frontend = pytest.importorskip("netlab_sim.frontend")

MODEL = Path(__file__).parents[2] / "tests/data/models/timed_loads.yaml"
AC, CA = ["A-C", "A", "C"], ["A-C", "C", "A"]


def published(path, model=MODEL, **selection):
    job = ModelJob(
        "row", model, path, workers=1, time_outputs=TimeSelection(**selection)
    )
    _publish(job, _run_job(job))
    return read_run(path)["timed"]


def request_for(workspace, run_index=1):
    (row,) = workspace.project_view()["rows"]
    return {
        "row_id": row["id"],
        "question": "timed",
        "study_index": 0,
        "run_index": run_index,
    }


@pytest.fixture
def opened(tmp_path):
    outcome = published(tmp_path / "row.run.json", loads=("A-C", "B-D"))
    workspace = open_workspace(tmp_path / "row.run.json")
    yield workspace, outcome
    workspace.close()


def test_time_returns_the_sdk_view_of_the_requested_loads(opened):
    workspace, outcome = opened
    base = request_for(workspace)
    summary = workspace.time_view(base)
    assert summary == views.timeline_view(outcome, 0, 1)
    assert summary["loads"]["value"]["direction_count"] == 4
    assert not {"directions", "series"} & summary["loads"].keys()

    listed = workspace.time_view({**base, "list_directions": True})
    assert listed == views.timeline_view(outcome, 0, 1, None, True)
    assert listed["loads"]["directions"][:2] == [AC, CA]

    for direction, status in (
        (AC, "observed"),
        (CA, "observed"),
        (["A-B", "A", "B"], "not_selected"),
        (["A-C", "A", "D"], "not_selected"),
        (["A-C ", "A", "C"], "not_selected"),
    ):
        reply = workspace.time_view({**base, "direction": direction})
        assert reply == views.timeline_view(outcome, 0, 1, direction)
        series = reply["loads"]["series"]
        assert (series["direction"], series["status"]) == (direction, status)
        assert "directions" not in reply["loads"]


@pytest.mark.parametrize(
    "change",
    [
        {"direction": "A-C"},
        {"direction": ["A-C", "A"]},
        {"direction": ["A-C", "A", 1]},
        {"direction": {"link": "A-C", "from": "A", "to": "C"}},
        {"list_directions": 1},
        {"list_directions": None},
        {"list_directions": "true"},
        {"links": ["A-C"]},
        {"run_index": 2},
        {"run_index": True},
    ],
)
def test_time_refuses_other_load_requests(opened, change):
    workspace, _ = opened
    base = request_for(workspace)
    with pytest.raises(WorkspaceError) as refused:
        workspace.time_view({**base, **change})
    assert refused.value.status == 400
    # A refused request leaves the record open.
    assert workspace.time_view(base)["loads"]["status"] == "observed"


def test_a_list_beyond_the_view_limit_leaves_each_direction_readable(tmp_path):
    # The addresses alone pass the limit of a view. No limit is changed here.
    name = "very-long-address-" * 11
    document = yaml.safe_load(MODEL.read_text(encoding="utf-8"))
    document["network"]["nodes"].update({f"{name}{end}": {} for end in "xy"})
    document["network"]["links"].update(
        {
            f"{name}{index}": {
                "ends": [f"{name}x", f"{name}y"],
                "capacity": 1,
                "metric": 1,
            }
            for index in range(3300)
        }
    )
    source = tmp_path / "long.yaml"
    source.write_text(yaml.safe_dump(document), encoding="utf-8")
    published(tmp_path / "row.run.json", model=source, loads=True)
    workspace = open_workspace(tmp_path / "row.run.json")
    try:
        base = request_for(workspace)
        with pytest.raises(WorkspaceError, match=r"encoded bytes\).*keeps all of it"):
            workspace.time_view({**base, "list_directions": True})
        assert workspace.time_view(base)["loads"]["value"]["direction_count"] == 6608
        for direction in (AC, CA):
            reply = workspace.time_view({**base, "direction": direction})
            assert reply["loads"]["series"]["status"] == "observed"
    finally:
        workspace.close()


def test_a_record_over_its_load_limit_keeps_the_reason(tmp_path, monkeypatch):
    with monkeypatch.context() as patch:
        # Only the writer has the lower limit; the record is read as usual.
        patch.setattr(frontend, "_LOAD_SIZE_LIMIT", 460)
        outcome = published(tmp_path / "row.run.json", loads=True, delivery=True)
    workspace = open_workspace(tmp_path / "row.run.json")
    try:
        view = workspace.time_view({**request_for(workspace), "direction": AC})
    finally:
        workspace.close()
    assert view == views.timeline_view(outcome, 0, 1, AC)
    assert view["loads"]["status"] == "size_limit"
    assert view["loads"]["limit"]["value"] == 460
    assert view["loads"]["series"]["status"] == "size_limit"
    assert view["loads"]["loss"] == {"status": "size_limit", "value": None}
    assert view["delivery"]["status"] == "observed"


@pytest.mark.parametrize("delivery", [False, True])
@pytest.mark.parametrize("loads", [False, True])
def test_batch_records_delivery_and_loads_independently(tmp_path, delivery, loads):
    copyfile(MODEL, tmp_path / "model.yaml")
    selection = {"delivery": delivery, "tables_at": []}
    if loads:
        selection["loads"] = True
    workspace = open_workspace(tmp_path)
    try:
        (item,) = workspace.project_view()["files"]
        source = workspace.source({"id": item["id"]})
        job = workspace.start(
            {
                "rows": [
                    {
                        "id": source["id"],
                        "revision": source["revision"],
                        "name": "row",
                        "questions": ["/timed"],
                        "settings": {"time_outputs": selection},
                    }
                ]
            }
        )
        for _ in range(60):
            if job["status"] in {"completed", "failed", "cancelled"}:
                break
            job = (
                workspace.job_snapshot(job["id"], after=job["revision"], timeout=1)
                or job
            )
        assert job["status"] == "completed", job["reason"]
    finally:
        workspace.close()

    (record,) = tmp_path.glob("**/*.run.json")
    reopened = open_workspace(record)
    try:
        view = reopened.time_view({**request_for(reopened), "direction": AC})
    finally:
        reopened.close()
    named = {False: "not_requested", True: "observed"}
    assert view["delivery"]["status"] == named[delivery]
    assert view["loads"]["status"] == view["loads"]["loss"]["status"] == named[loads]
    # The static loads are a separate choice.
    assert "loads" not in read_run(record).outputs
