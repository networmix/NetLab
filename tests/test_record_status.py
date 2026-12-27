"""The status of a checked record does not depend on a drawable network."""

import pytest

from netlab import ModelJob, read_run, run_jobs
from netlab.views import RunExplorer, screen_summary


@pytest.mark.parametrize("status", ["refused", "timeout", "completed"])
def test_record_status_survives_without_cases(tmp_path, status):
    source = tmp_path / "model.yaml"
    capacity = -1 if status == "refused" else 10
    source.write_text(
        f"network:\n  nodes: {{A: {{}}, B: {{}}}}\n  links:\n"
        f"    ab: {{ends: [A, B], capacity: {capacity}}}\n"
    )
    path = tmp_path / "model.run.json"
    timeout = 0.00001 if status == "timeout" else None
    run_jobs((ModelJob("row", source, path, workers=1, timeout=timeout),))
    run = read_run(path)
    assert run.status == status
    explorer = RunExplorer(run)
    view = explorer.failures(question="unavailable")
    assert view["list"] is None and view["questions"] == []
    notice = view["notice"]
    assert notice == explorer.record_status()["notice"] == screen_summary(run)["notice"]
    assert notice["status"] == status
    assert notice["empty"]
    assert notice["no_questions"] == (status == "completed")
    if status == "refused":
        assert (
            notice["issues"][0]["message"]
            == "link 'ab' capacity must be a nonnegative number"
        )
        assert notice["issues"][0]["places"][0]["line"] == 4
    elif status == "timeout":
        assert notice["issues"][0]["message"] == "Row exceeded its 1e-05 s limit"
    else:
        assert notice["issues"] == []
        assert notice["source"] == str(source)
