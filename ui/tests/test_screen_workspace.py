"""Workspace routing keeps drill-downs on their checked answer set."""

from dataclasses import replace
from hashlib import sha256
from json import dumps, loads
from pathlib import Path

import pytest
import yaml

from netlab import ModelJob, read_plan, readings, run_jobs, write_plan
from netlab.cli import main
from netlab_ui import _inspection
from netlab_ui._project_files import ProjectFiles
from netlab_ui.workspace import WorkspaceError, open_workspace
from tests.test_screen_views import STATIC, publish_study
from ui.tests.test_workspace import _finished


def ready(workspace):
    request = {"selection": {"question": "placed", "study": "cable", "state": []}}
    reply = workspace.screen_study(request)
    if reply["progress"]["running"]:
        workspace._screen_reader.join(timeout=15)
        reply = workspace.screen_study(request)
    assert reply["progress"] == {"ready": 1, "total": 1, "running": False}
    return reply


def drilldown(study):
    (series,) = study["distribution"]["series"]
    return series["past"]["table_query"]


def test_previous_answer_survives_launch_for_one_generation(tmp_path):
    source, record, run = publish_study(tmp_path)
    editable = tmp_path / "model.yaml"
    editable.write_text(source.read_text().replace("study: {}\n", ""))
    workspace = open_workspace(tmp_path)
    try:
        files = {item["name"]: item["id"] for item in workspace.project_view()["files"]}
        workspace.open_file({"id": files[record.name]})
        original = ready(workspace)
        old_query = drilldown(original)
        original_source = {
            "id": files[source.name],
            "name": source.name,
            "sha256": run.input_files[0]["sha256"],
        }
        assert original["source"] == original_source
        draft = workspace.source({"id": files[editable.name]})
        row = {key: draft[key] for key in ("id", "revision")}

        def start(name):
            job = _finished(
                workspace, workspace.start({"rows": [{**row, "name": name}]})
            )
            assert job["status"] == "completed", job
            return Path(job["location"]) / "1.run.json"

        start("next")
        new = ready(workspace)
        assert original["snapshot"] != new["snapshot"]
        assert new["source"] is None
        assert (
            workspace.screen_study(
                {"selection": original["selection"], "snapshot": original["snapshot"]}
            )["source"]
            == original_source
        )
        old_rows = workspace.screen_table(old_query)
        assert old_rows["source"] == original_source
        case_request = {
            "snapshot": original["snapshot"],
            "ref": old_rows["rows"][0]["case_ref"],
            "map": False,
        }
        assert workspace.screen_case(case_request)["source"] == original_source
        session = workspace._run_session
        assert (
            workspace.screen_case({**case_request, "map": True})["source"]
            == original_source
        )
        assert workspace._run_session is session
        source.write_text(source.read_text() + "# new draft\n")
        assert workspace.screen_table(old_query)["source"] == original_source
        record.write_bytes(record.read_bytes() + b"\n")
        with pytest.raises(WorkspaceError) as changed:
            workspace.screen_case(case_request)
        assert (changed.value.code, changed.value.status) == ("conflict", 409)
        assert (
            workspace.screen_study({"selection": new["selection"]})["snapshot"]
            == new["snapshot"]
        )

        start("third")
        assert ready(workspace)["snapshot"] != new["snapshot"]
        assert workspace.screen_table(drilldown(new))["snapshot"] == new["snapshot"]
        with pytest.raises(WorkspaceError) as superseded:
            workspace.screen_table(old_query)
        assert (superseded.value.code, superseded.value.status) == ("conflict", 409)
    finally:
        workspace.close()


def test_source_keeps_provenance_without_an_editable_file(tmp_path):
    source, record, run = publish_study(tmp_path)
    workspace = open_workspace(record)
    try:
        assert ready(workspace)["source"] == {
            "id": None,
            "name": source.name,
            "sha256": run.input_files[0]["sha256"],
        }
    finally:
        workspace.close()


def test_summary_cache_reuses_only_the_checked_publication(tmp_path, monkeypatch):
    _, record, run = publish_study(tmp_path)
    project = ProjectFiles(tmp_path)
    original = _inspection._read_run
    reads = []

    def checked(path):
        reads.append(path)
        return original(path)

    monkeypatch.setattr(_inspection, "_read_run", checked)
    stage = tmp_path / "stage"
    stage.mkdir()
    sidecar = record.with_name(record.name + ".screen-summary")

    def summary(
        report=None, *, source=record, receipt=run.content_sha256, artifact=None
    ):
        result = _inspection._screen(
            "screen_summary",
            (
                stage,
                artifact or project.artifact(source.relative_to(tmp_path).parts),
                None,
                receipt,
                report or {},
            ),
        )
        return loads(_inspection._encode(result))

    try:
        cold = summary()
        assert sidecar.is_file() and len(reads) == 1
        assert summary() == cold and len(reads) == 1
        original_sidecar = sidecar.read_bytes()
        header, payload = original_sidecar.split(b"\n", 1)
        changed = loads(payload)
        changed["observations"][0]["readings"]["delivery"][0] = "123456789"
        sidecar.write_bytes(header + b"\n" + dumps(changed).encode())
        assert summary() == cold and len(reads) == 2
        assert sidecar.read_bytes() == original_sidecar
        sidecar.write_bytes(b"damaged")
        assert summary() == cold and len(reads) == 3
        record.write_bytes(record.read_bytes() + b"\n")
        rewritten = summary()
        assert rewritten["revision"] == cold["revision"] and len(reads) == 4
        assert rewritten["_file_sha256"] != cold["_file_sha256"]
        report = {"bw_levels": [0.8]}
        assert summary(report) == rewritten and len(reads) == 5
        assert summary(report) == rewritten and len(reads) == 5

        other_dir = tmp_path / "other"
        other_dir.mkdir()
        model = yaml.safe_load(STATIC)
        model.pop("study")
        model["demands"]["d"]["rate"] = 91
        other = other_dir / "other.run.json"
        run_jobs([ModelJob("other", model, other, workers=1)])
        foreign = summary(source=other, receipt=None)
        assert foreign["observations"] != rewritten["observations"]
        foreign_sidecar = other.with_name(other.name + ".screen-summary")
        sidecar.write_bytes(foreign_sidecar.read_bytes())
        assert summary(receipt=None) == rewritten and len(reads) == 7

        # A readable run in a directory that rejects writes still supplies the answer.
        sidecar.unlink()
        tmp_path.chmod(0o555)
        try:
            assert summary() == rewritten and len(reads) == 8
            assert not sidecar.exists()
        finally:
            tmp_path.chmod(0o755)
        assert summary() == rewritten and sidecar.is_file() and len(reads) == 9

        artifact = project.artifact((record.name,))
        record.unlink()
        with pytest.raises((WorkspaceError, FileNotFoundError)):
            summary(artifact=artifact)
        assert sidecar.is_file() and len(reads) == 9
    finally:
        project.close()


def test_cli_and_workspace_use_same_plan_snapshot_and_check_receipts(tmp_path, capsys):
    source = tmp_path / "model.yaml"
    source.write_text(STATIC.replace("study: {}\n", ""))
    report = {
        "metrics": ["delivered"],
        "placement": "placed",
        "failure_study": "cable",
        "axis": "design",
        "baseline": "canonical",
    }
    job = ModelJob(
        "planned",
        source,
        tmp_path / "canonical.run.json",
        workers=1,
        coordinates={"design": "canonical", "seed": 1},
        **readings(report),
    )
    plan_path = tmp_path / "plan.json"
    alternative = replace(
        job,
        row="alternative",
        output=tmp_path / "alternative.run.json",
        coordinates={"design": "alternative", "seed": 1},
    )
    batch = run_jobs([job, alternative], report=report)
    write_plan(plan_path, batch.study)
    other = yaml.safe_load(source.read_text())
    other["network"]["links"]["ab"]["capacity"] = 6
    impostor = replace(job, model=other, output=tmp_path / "substituted.run.json")
    run_jobs([impostor])
    request_path = tmp_path / "request.json"
    request_path.write_text('{"selection": {}}')
    options = [
        "--json",
        "screens",
        "study",
        "--plan",
        str(plan_path),
        "--request",
        str(request_path),
    ]

    main([*options, str(job.output), str(alternative.output)])
    cli = loads(capsys.readouterr().out)["data"]
    workspace = open_workspace(plan_path)
    try:
        screen = workspace.screen_study({"selection": {}})
        if screen["progress"]["running"]:
            workspace._screen_reader.join(timeout=15)
            screen = workspace.screen_study({"selection": {}})
        # The workspace has the file of the plan, so it can name its digest as well.
        plan = sha256(plan_path.read_bytes()).hexdigest()
        assert screen.pop("plan") == {"sha256": plan}
        bound = read_plan(plan_path, inputs=(source,), expected_sha256=plan)
        assert bound.receipts == batch.study.receipts
        assert screen == cli
        assert screen["progress"]["ready"] == 2
    finally:
        workspace.close()

    with pytest.raises(SystemExit) as conflict:
        main([*options, str(impostor.output), str(alternative.output)])
    assert conflict.value.code == 2
    assert "does not match the plan receipt" in capsys.readouterr().err
