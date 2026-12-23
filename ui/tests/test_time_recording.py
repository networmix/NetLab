"""The batch settings that choose what a time run records."""

from pathlib import Path
from shutil import copyfile

import pytest

from netlab import read_run, views
from netlab_ui.workspace import open_workspace

pytest.importorskip("netlab_sim.frontend")

MODEL = Path(__file__).parents[2] / "tests/data/models/timed_loads.yaml"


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
        for _ in range(200):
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
    view = views.timeline_view(read_run(record)["timed"], 0, 1, ["A-C", "A", "C"])
    named = {False: "not_requested", True: "observed"}
    assert view["delivery"]["status"] == named[delivery]
    assert view["loads"]["status"] == view["loads"]["loss"]["status"] == named[loads]
    # The static loads are a separate choice.
    assert "loads" not in read_run(record).outputs
