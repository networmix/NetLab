from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from selectors import EVENT_READ, DefaultSelector
from subprocess import PIPE, Popen, TimeoutExpired
from sys import executable, platform
from unittest.mock import Mock

import pytest
from netlab_ui import _job_runner as controller
from netlab_ui import workspace as service
from netlab_ui._worker_limits import check_worker
from netlab_ui.examples import make_example
from netlab_ui.workspace import WorkspaceError, open_workspace

import netlab


def test_directory_lists_only_supported_regular_entries(tmp_path):
    model = tmp_path / "model.yaml"
    model.write_text("network: {}\n", encoding="utf-8")
    (tmp_path / "folder").mkdir()
    (tmp_path / ".hidden.yaml").write_text("private", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("notes", encoding="utf-8")
    (tmp_path / "alias.yaml").symlink_to(model)
    (tmp_path / "linked.yaml").hardlink_to(tmp_path / "notes.txt")

    workspace = open_workspace(tmp_path)
    try:
        project = workspace.project_view()
        assert project["location"] == str(tmp_path)
        assert project["can_create_model"] is True
        assert [(item["name"], item["kind"]) for item in project["files"]] == [
            ("folder", "folder"),
            ("model.yaml", "model"),
        ]
        model_id = project["files"][1]["id"]
        assert model_id != model.name
        source = workspace.source({"id": model_id})
        assert source["source"] == str(model)
        assert source["text"] == "network: {}\n"
        with pytest.raises(WorkspaceError) as error:
            workspace.source({"id": "../notes.txt"})
        assert (error.value.code, error.value.status) == ("not_found", 404)
    finally:
        workspace.close()


def test_single_file_does_not_authorize_siblings(tmp_path):
    first = tmp_path / "a.yaml"
    first.write_text("network: {}\n", encoding="utf-8")
    (tmp_path / "b.yaml").write_text("network: {}\n", encoding="utf-8")
    workspace = open_workspace(first)
    try:
        assert workspace.project_view()["location"] == str(first)
        (entry,) = workspace.project_view()["files"]
        assert workspace.project_view()["can_create_model"] is False
        assert entry["name"] == "a.yaml"
        assert workspace.source({"id": entry["id"]})["name"] == "a.yaml"
        with pytest.raises(WorkspaceError):
            workspace.save({"name": "new.yaml", "text": "network: {}\n"})
        assert not (tmp_path / "new.yaml").exists()
    finally:
        workspace.close()


@pytest.mark.parametrize("filename", [None, "first.yaml"])
def test_relative_launch_preserves_the_explicit_grant(tmp_path, monkeypatch, filename):
    project = tmp_path / "Project with spaces"
    project.mkdir()
    (project / "first.yaml").write_text("network: {}\n", encoding="utf-8")
    (project / "second.yaml").write_text("network: {}\n", encoding="utf-8")
    caller = tmp_path / "caller"
    caller.mkdir()
    monkeypatch.chdir(caller)
    relative = Path("..") / project.name
    expected_names = ["first.yaml", "second.yaml"]
    if filename is not None:
        relative /= filename
        expected_names = [filename]
    workspace = open_workspace(relative)
    try:
        view = workspace.project_view()
        assert Path(view["location"]) == relative.resolve()
        assert [item["name"] for item in view["files"]] == expected_names
        reopened = open_workspace(Path(view["location"]))
        try:
            assert [
                item["name"] for item in reopened.project_view()["files"]
            ] == expected_names
        finally:
            reopened.close()
    finally:
        workspace.close()
    (tmp_path / "alias").symlink_to(project, target_is_directory=True)
    with pytest.raises(WorkspaceError):
        open_workspace(Path("../alias/../Project with spaces"))


def test_revisiting_a_folder_refreshes_its_inventory_ids(tmp_path, monkeypatch):
    monkeypatch.setattr(service, "MAX_INVENTORY", 2)
    for folder, names in (
        ("earlier", ["first.yaml"]),
        ("later", ["next.yaml", "last.yaml"]),
    ):
        directory = tmp_path / folder
        directory.mkdir()
        for name in names:
            (directory / name).write_text("network: {}\n", encoding="utf-8")
    workspace = open_workspace(tmp_path)
    try:
        earlier, later = workspace.project_view()["files"]
        up, first = workspace.open_file({"id": earlier["id"]})["files"]
        workspace.open_file({"id": up["id"]})
        busy = workspace.open_file({"id": later["id"]})
        assert busy["inventory_truncated"]
        assert first["id"] not in [item["id"] for item in busy["inventory"]]
        revisited = workspace.open_file({"id": earlier["id"]})
        assert first["id"] in [item["id"] for item in revisited["inventory"]]
    finally:
        workspace.close()


def test_replaced_directory_cannot_redirect_a_source_read(tmp_path):
    directory = tmp_path / "work"
    directory.mkdir()
    (directory / "model.yaml").write_text("network: {}\n", encoding="utf-8")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "model.yaml").write_text("outside", encoding="utf-8")
    workspace = open_workspace(tmp_path)
    try:
        entries = workspace.project_view()["files"]
        directory_id = next(item["id"] for item in entries if item["name"] == "work")
        project = workspace.open_file({"id": directory_id})
        model_id = next(
            item["id"] for item in project["files"] if item["name"] == "model.yaml"
        )
        directory.rename(tmp_path / "moved")
        directory.symlink_to(outside, target_is_directory=True)
        with pytest.raises(WorkspaceError):
            workspace.source({"id": model_id})
        assert (outside / "model.yaml").read_text(encoding="utf-8") == "outside"
    finally:
        workspace.close()


def test_explicit_alias_is_refused(tmp_path):
    target = tmp_path / "model.yaml"
    target.write_text("network: {}\n", encoding="utf-8")
    alias = tmp_path / "alias.yaml"
    alias.symlink_to(target)
    with pytest.raises(WorkspaceError):
        open_workspace(alias)
    assert target.read_text(encoding="utf-8") == "network: {}\n"


def test_file_revision_detects_external_edit(tmp_path):
    path = tmp_path / "model.yaml"
    path.write_text("network: {}\n", encoding="utf-8")
    workspace = open_workspace(path)
    try:
        (entry,) = workspace.project_view()["files"]
        source = workspace.source({"id": entry["id"]})
        path.write_text("network: {}\n# external edit\n", encoding="utf-8")
        with pytest.raises(WorkspaceError) as error:
            workspace.save(
                {
                    "id": entry["id"],
                    "revision": source["revision"],
                    "text": "network: {}\n",
                }
            )
        assert (error.value.code, error.value.status) == ("conflict", 409)
        assert path.read_text(encoding="utf-8") == "network: {}\n# external edit\n"
    finally:
        workspace.close()


def test_oversized_source_is_refused(tmp_path):
    path = tmp_path / "model.yaml"
    with path.open("wb") as file:
        file.truncate(2 * 1024 * 1024 + 1)
    workspace = open_workspace(path)
    try:
        (entry,) = workspace.project_view()["files"]
        with pytest.raises(WorkspaceError) as error:
            workspace.source({"id": entry["id"]})
        assert (error.value.code, error.value.status) == ("too_large", 413)
    finally:
        workspace.close()


def test_saves_valid_model_and_locates_refused_draft(tmp_path):
    path = tmp_path / "model.yaml"
    path.write_text("network: {}\n", encoding="utf-8")
    workspace = open_workspace(path)
    try:
        (entry,) = workspace.project_view()["files"]
        original = workspace.source({"id": entry["id"]})
        valid = "# retained revision\nnetwork: {}\n"
        saved = workspace.save(
            {"id": entry["id"], "revision": original["revision"], "text": valid}
        )
        assert path.read_text(encoding="utf-8") == saved["text"] == valid
        assert original["revision"] != saved["revision"]
        with pytest.raises(WorkspaceError) as error:
            workspace.save(
                {
                    "id": entry["id"],
                    "revision": saved["revision"],
                    "text": "network: [\n",
                }
            )
        issue = error.value.issues[0]
        assert isinstance(issue, dict)
        place = issue["places"][0]
        assert place["source"] == str(path)
        assert place["line"] > 0
        assert path.read_text(encoding="utf-8") == valid
    finally:
        workspace.close()


def test_new_source_never_replaces_an_existing_file(tmp_path):
    workspace = open_workspace(tmp_path)
    try:
        first = workspace.save({"name": "new.yaml", "text": "network: {}\n"})
        with pytest.raises(WorkspaceError) as error:
            workspace.save({"name": "new.yaml", "text": "network: {}\n# second\n"})
        assert error.value.status == 409
        assert workspace.source({"id": first["id"]}) == first
        assert sorted(path.name for path in tmp_path.iterdir()) == ["new.yaml"]
    finally:
        workspace.close()


def _finished(workspace, job):
    for _ in range(60):
        if job["status"] in {"completed", "failed", "cancelled"}:
            return job
        job = workspace.job_snapshot(job["id"], after=job["revision"], timeout=1) or job
    pytest.fail("The example did not reach a terminal state.")


def test_fresh_demo_reopens_and_requires_independent_plan_pin(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    workspace = open_workspace(None)
    try:
        finished = _finished(workspace, workspace.project_view()["job"])
        assert finished["status"] == "completed", finished["reason"]
        project = workspace.project_view()
        location = Path(project["location"])
        assert location.parent == tmp_path / "NetLab Examples"
        assert project["name"] == "Shared duct"
        assert project["selection"] == {
            "row_id": project["rows"][0]["id"],
            "question": "duct-cut",
            "case_index": 1,
        }
        assert [row["name"] for row in project["rows"]] == [
            "shared",
            "upgraded",
            "rerouted",
        ]
        for row, expected in zip(project["rows"], ("0/1", "0/1", "80/1"), strict=True):
            payload = workspace.case_view(
                {"row_id": row["id"], "question": "duct-cut", "case_index": 1}
            )
            (demand,) = payload["demands"]["value"]
            assert demand["delivered"]["exact"] == expected

        plan = project["plan"]
        plan_path = location / plan["name"]
        pin = sha256(plan_path.read_bytes()).hexdigest()
        assert plan["sha256"] == pin
        assert len(plan["record_ids"]) == len(plan["input_ids"]) == 3
        compared = workspace.compare(
            {
                "plan_id": plan["plan_id"],
                "record_ids": plan["record_ids"],
                "input_ids": plan["input_ids"],
            }
        )
        assert [r["row"] for r in compared["rows"]] == [
            "shared",
            "upgraded",
            "rerouted",
        ]
        published = workspace.open_file({"id": plan["plan_id"]})["plan"]
        with pytest.raises(WorkspaceError):
            workspace.compare(
                {
                    "plan_id": plan["plan_id"],
                    "record_ids": plan["record_ids"][:-1],
                    "input_ids": plan["input_ids"],
                }
            )
        retained = workspace.project_view()["plan"]
        assert retained["summary"] == published["summary"]
        assert retained["sha256"] == pin
        assert retained["status"] == "unverified"
        original_bytes = plan_path.read_bytes()
        plan_path.write_bytes(original_bytes + b"\n")
        with pytest.raises(WorkspaceError, match="SHA-256"):
            workspace.compare(
                {
                    "plan_id": plan["plan_id"],
                    "record_ids": plan["record_ids"],
                    "input_ids": plan["input_ids"],
                }
            )
        changed = workspace.project_view()["plan"]
        assert changed["status"] == "unverified"
        assert "summary" not in changed
        assert "sha256" not in changed
        plan_path.write_bytes(original_bytes)
        assert workspace.open_file({"id": plan["plan_id"]})["plan"]["sha256"] == pin
    finally:
        workspace.close()

    isolated_path = tmp_path / "plan.json"
    isolated_path.write_bytes(plan_path.read_bytes())
    original_model = location / "shared.yaml"
    moved_model = tmp_path / "shared.yaml"
    original_model.rename(moved_model)
    try:
        isolated = open_workspace(isolated_path)
        try:
            project = isolated.project_view()
            assert [entry["kind"] for entry in project["files"]] == ["plan"]
            assert project["plan"]["summary"]["rows"] == [
                "shared",
                "upgraded",
                "rerouted",
            ]
            assert project["plan"]["status"] == "unverified"
            assert "sha256" not in project["plan"]
        finally:
            isolated.close()
    finally:
        moved_model.rename(original_model)

    reopened = open_workspace(location)
    try:
        top = reopened.project_view()
        folder = next(
            item for item in top["files"] if item["name"] == plan_path.parent.name
        )
        view = reopened.open_file({"id": folder["id"]})
        assert sum(item["kind"] == "model" for item in view["inventory"]) == 3
        record_files = [item for item in view["files"] if item["kind"] == "run"]
        request = {
            "plan_id": next(
                item["id"] for item in view["files"] if item["kind"] == "plan"
            ),
            "record_ids": [item["id"] for item in record_files],
            "input_ids": [
                item["id"] for item in view["inventory"] if item["kind"] == "model"
            ],
        }
        selected_plan = reopened.open_file({"id": request["plan_id"]})["plan"]
        assert selected_plan["status"] == "unverified"
        assert "sha256" not in selected_plan
        assert selected_plan["summary"] == {
            "axis": "design",
            "baseline": {"type": "str", "value": "shared"},
            "rows": ["shared", "upgraded", "rerouted"],
            "metrics": ["delivered", "bac"],
        }
        with pytest.raises(WorkspaceError, match="saved separately"):
            reopened.compare(request)
        pinned = {**request, "expected_sha256": pin}
        assert reopened.compare(pinned) == compared
        verified = reopened.project_view()["plan"]
        assert verified["status"] == "verified"
        assert verified["summary"] == selected_plan["summary"]
        assert "sha256" not in verified
        with pytest.raises(WorkspaceError):
            reopened.compare({"plan_id": request["plan_id"]})
        stale = reopened.project_view()["plan"]
        assert stale["status"] == "unverified"
        assert stale["summary"] == verified["summary"]
        assert reopened.compare(pinned) == compared
        first_input = reopened.source({"id": request["input_ids"][0]})
        reopened.save({key: first_input[key] for key in ("id", "text", "revision")})
        saved = reopened.project_view()["plan"]
        assert saved["status"] == "unverified"
        assert saved["summary"] == verified["summary"]
        assert "sha256" not in saved
        plan_path.write_bytes(plan_path.read_bytes() + b"\n")
        with pytest.raises(WorkspaceError, match="digest|SHA-256"):
            reopened.compare({**request, "expected_sha256": pin})

        first = reopened.open_file({"id": record_files[0]["id"]})
        old_row = first["selection"]["row_id"]
        assert first["selection"] == {
            "row_id": old_row,
            "question": None,
            "case_index": None,
        }
        second = reopened.open_file({"id": record_files[1]["id"]})
        other_row = second["selection"]["row_id"]
        assert other_row != old_row
        assert (
            reopened.open_file({"id": record_files[0]["id"]})["selection"]["row_id"]
            == old_row
        )
        original = plan_path.parent / record_files[0]["name"]
        replacement = plan_path.parent / record_files[2]["name"]
        original.write_bytes(replacement.read_bytes())
        with pytest.raises(WorkspaceError) as error:
            reopened.row_view(old_row)
        assert error.value.code == "conflict"
        changed = reopened.open_file({"id": record_files[0]["id"]})
        assert changed["selection"]["row_id"] not in (old_row, other_row)
        assert reopened.row_view(other_row)["row"] == "upgraded"
    finally:
        reopened.close()


def test_recheck_updates_plan_summary_for_new_pinned_bytes(tmp_path):
    example = make_example("shared", tmp_path)
    assert example.report is not None
    plan_path = tmp_path / "plan.json"
    original = netlab.run_jobs(
        example.jobs, inputs=example.inputs, report=example.report
    )
    assert original.study is not None
    pin = netlab.write_plan(plan_path, original.study)

    workspace = open_workspace(tmp_path)
    try:
        files = {item["name"]: item["id"] for item in workspace.project_view()["files"]}
        plan_id = files["plan.json"]
        opened = workspace.open_file({"id": plan_id})["plan"]["summary"]
        assert opened["baseline"]["value"] == "shared"
        request = {
            "plan_id": plan_id,
            "record_ids": [files[job.output.name] for job in example.jobs],
            "input_ids": [files[path.name] for path in example.inputs],
            "expected_sha256": pin,
        }
        assert workspace.compare(request)["baseline"] == opened["baseline"]
        assert workspace.project_view()["plan"]["summary"] == opened

        updated = netlab.run_jobs(
            example.jobs,
            inputs=example.inputs,
            report={**example.report, "baseline": "upgraded"},
        )
        assert updated.study is not None
        new_pin = netlab.write_plan(plan_path, updated.study)
        assert new_pin != pin
        result = workspace.compare({**request, "expected_sha256": new_pin})
        verified = workspace.project_view()["plan"]
        assert verified["status"] == "verified"
        assert (
            verified["summary"]["baseline"]
            == result["baseline"]
            == {
                "type": "str",
                "value": "upgraded",
            }
        )
        assert "sha256" not in verified

        plan_path.write_bytes(b"invalid plan\n")
        with pytest.raises(WorkspaceError):
            workspace.open_file({"id": plan_id})
        state = workspace.project_view()["plan"]
        assert state["status"] == "unverified"
        assert "summary" not in state
        assert "sha256" not in state
    finally:
        workspace.close()


def test_reopening_replaced_run_invalidates_verified_plan(tmp_path):
    example = make_example("shared", tmp_path)
    batch = netlab.run_jobs(example.jobs, inputs=example.inputs, report=example.report)
    assert batch.study is not None
    plan_path = tmp_path / "plan.json"
    pin = netlab.write_plan(plan_path, batch.study)
    job = example.jobs[0]
    original = job.output.read_bytes()

    workspace = open_workspace(tmp_path)
    try:
        files = {item["name"]: item["id"] for item in workspace.project_view()["files"]}
        plan_id = files["plan.json"]
        record_id = files[job.output.name]
        summary = workspace.open_file({"id": plan_id})["plan"]["summary"]
        request = {
            "plan_id": plan_id,
            "record_ids": [files[row.output.name] for row in example.jobs],
            "input_ids": [files[path.name] for path in example.inputs],
            "expected_sha256": pin,
        }
        workspace.compare(request)
        unchanged = workspace.open_file({"id": record_id})
        old_row_id = unchanged["selection"]["row_id"]
        assert unchanged["plan"]["status"] == "verified"

        # A genuine publication replaces the checked row at the same path.
        netlab.run_jobs((replace(job, names="single-link"),), inputs=example.inputs)
        reopened = workspace.open_file({"id": record_id})
        assert reopened["selection"]["row_id"] != old_row_id
        assert reopened["plan"]["status"] == "unverified"
        assert reopened["plan"]["summary"] == summary
        assert "sha256" not in reopened["plan"]
        with pytest.raises(WorkspaceError, match="Unknown row"):
            workspace.row_view(old_row_id)
        with pytest.raises(WorkspaceError, match="publication receipt"):
            workspace.compare(request)
        refused = workspace.project_view()["plan"]
        assert refused["status"] == "unverified"
        assert refused["summary"] == summary
        assert "publication receipt" in refused["reason"]

        job.output.write_bytes(original)
        workspace.compare(request)
        verified = workspace.project_view()["plan"]
        assert verified["status"] == "verified"
        assert verified["summary"] == summary

        # The comparison also tracked rows for which no case view was opened.
        unseen = example.jobs[1]
        netlab.run_jobs((replace(unseen, names="single-link"),), inputs=example.inputs)
        unseen_reopened = workspace.open_file({"id": files[unseen.output.name]})
        assert unseen_reopened["plan"]["status"] == "unverified"
    finally:
        workspace.close()


def test_reopening_externally_edited_source_invalidates_verified_plan(tmp_path):
    example = make_example("shared", tmp_path)
    batch = netlab.run_jobs(example.jobs, inputs=example.inputs, report=example.report)
    assert batch.study is not None
    plan_path = tmp_path / "plan.json"
    pin = netlab.write_plan(plan_path, batch.study)
    original = example.inputs[0]

    workspace = open_workspace(tmp_path)
    try:
        files = {item["name"]: item["id"] for item in workspace.project_view()["files"]}
        plan_id = files[plan_path.name]
        request = {
            "plan_id": plan_id,
            "record_ids": [files[job.output.name] for job in example.jobs],
            "input_ids": [files[path.name] for path in example.inputs],
            "expected_sha256": pin,
        }
        source_id = {"id": files[original.name]}
        workspace.compare(request)
        first = workspace.source(source_id)
        assert workspace.project_view()["plan"]["status"] == "verified"

        assert "rate: 80" in first["text"]
        updated = first["text"].replace("rate: 80", "rate: 77")
        original.write_text(updated, encoding="utf-8")
        assert workspace.project_view()["plan"]["status"] == "verified"
        changed = workspace.source(source_id)
        assert changed["text"] == updated and changed["revision"] != first["revision"]
        assert workspace.project_view()["plan"]["status"] == "unverified"
        with pytest.raises(WorkspaceError):
            workspace.compare(request)

        original.write_text(first["text"], encoding="utf-8")
        workspace.compare(request)
        original.unlink()
        assert workspace.project_view()["plan"]["status"] == "verified"
        with pytest.raises(WorkspaceError):
            workspace.source(source_id)
        assert workspace.project_view()["plan"]["status"] == "unverified"
    finally:
        workspace.close()


def test_reading_changed_recipe_auxiliary_invalidates_verified_plan(tmp_path):
    example = make_example("recipe", tmp_path)
    (template,) = example.jobs
    recipe, auxiliary = example.inputs
    report: netlab.StudyReport = {
        "metrics": ["delivered"],
        "placement": "latency",
        "axis": "variant",
        "baseline": "a",
        "shared_through": None,
    }
    jobs = tuple(
        replace(
            template,
            row=row,
            output=tmp_path / f"{row}.run.json",
            coordinates={"variant": row},
            **netlab.readings(report),
        )
        for row in ("a", "b")
    )
    batch = netlab.run_jobs(jobs, inputs=example.inputs, report=report)
    assert batch.study is not None
    plan_path = tmp_path / "plan.json"
    pin = netlab.write_plan(plan_path, batch.study)
    content = auxiliary.read_bytes()
    assert b"length: 100" in content
    modified = content.replace(b"length: 100", b"length: 120")

    workspace = open_workspace(tmp_path)
    try:
        files = {item["name"]: item["id"] for item in workspace.project_view()["files"]}
        request = {
            "plan_id": files[plan_path.name],
            "record_ids": [files[job.output.name] for job in jobs],
            "input_ids": [files[path.name] for path in example.inputs],
            "expected_sha256": pin,
        }
        auxiliary_id = {"id": files[auxiliary.name]}
        workspace.compare(request)
        selected = workspace.input_revision(auxiliary_id)
        assert workspace.project_view()["plan"]["status"] == "verified"
        auxiliary.write_bytes(modified)
        assert workspace.project_view()["plan"]["status"] == "verified"
        assert (
            workspace.input_revision(auxiliary_id)["revision"] != selected["revision"]
        )
        assert workspace.project_view()["plan"]["status"] == "unverified"

        auxiliary.write_bytes(content)
        workspace.compare(request)
        source = workspace.source({"id": files[recipe.name]})
        draft = {key: source[key] for key in ("id", "text", "revision")}
        auxiliary.write_bytes(modified)
        assert workspace.project_view()["plan"]["status"] == "verified"
        with pytest.raises(WorkspaceError, match="The source changed"):
            workspace.preview({**draft, "inputs": [selected]})
        assert workspace.project_view()["plan"]["status"] == "unverified"

        auxiliary.write_bytes(content)
        workspace.compare(request)
        auxiliary.unlink()
        with pytest.raises(WorkspaceError):
            workspace.input_revision(auxiliary_id)
        assert workspace.project_view()["plan"]["status"] == "unverified"
    finally:
        workspace.close()


def test_timed_report_preserves_fractional_capture_and_delivery(tmp_path):
    example = make_example("timed", tmp_path)
    (source,) = example.inputs
    two = source.read_text(encoding="utf-8")
    assert two.count("end: 3") == 1
    (tmp_path / "one.yaml").write_text(
        two.replace("end: 3", "end: 2"), encoding="utf-8"
    )
    workspace = open_workspace(tmp_path)
    try:
        files = {item["name"]: item["id"] for item in workspace.project_view()["files"]}
        rows = []
        for name, file_name in (("two", source.name), ("one", "one.yaml")):
            selected = workspace.source({"id": files[file_name]})
            rows.append(
                {
                    "id": selected["id"],
                    "revision": selected["revision"],
                    "name": name,
                    "questions": ["/timed"],
                    "coordinates": {"repair": {"type": "str", "value": name}},
                }
            )
        capture = {
            "delivery": True,
            "tables_at": [{"type": "fraction", "value": "1/2"}],
        }
        report = {
            "metrics": ["time_metrics"],
            "loss_over_time": "timed",
            "axis": "repair",
            "baseline": {"type": "str", "value": "two"},
            "time_outputs": capture,
        }
        finished = _finished(
            workspace, workspace.start({"rows": rows, "report": report})
        )
        assert finished["status"] == "completed", finished["reason"]
        project = workspace.project_view()
        plan = project["plan"]
        verified = workspace.compare(
            {key: plan[key] for key in ("plan_id", "record_ids", "input_ids")}
        )
        assert [
            row["readings"]["time_metrics"]["value"]["worst_loss"]["exact"]
            for row in verified["rows"]
        ] == ["4/1", "2/1"]
        for row, loss in zip(project["rows"], ("4/1", "2/1"), strict=True):
            assert row["settings"]["time_outputs"] == capture
            timeline = workspace.time_view(
                {
                    "row_id": row["id"],
                    "question": "timed",
                    "study_index": 0,
                    "run_index": 0,
                }
            )
            assert timeline["lost"]["exact"] == loss
            assert timeline["delivery"]["status"] == "observed"
            assert [
                entry["instant"]["exact"] for entry in timeline["tables_at"]["value"]
            ] == ["1/2"]
        assert workspace.project_view()["plan"]["status"] == "verified"
        record_id = plan["record_ids"][0]
        record = next(item for item in project["inventory"] if item["id"] == record_id)
        (tmp_path / record["name"]).unlink()
        assert workspace.project_view()["plan"]["status"] == "verified"
        with pytest.raises(WorkspaceError):
            workspace.time_view(
                {
                    "row_id": project["rows"][0]["id"],
                    "question": "timed",
                    "study_index": 0,
                    "run_index": 0,
                }
            )
        assert workspace.project_view()["plan"]["status"] == "unverified"
    finally:
        workspace.close()


def test_auxiliary_revision_requires_explicit_selection_and_current_bytes(tmp_path):
    (tmp_path / "model.yaml").write_text("network: {}\n", encoding="utf-8")
    dependency = tmp_path / "step.csv"
    dependency.write_text("a,b\n", encoding="utf-8")
    workspace = open_workspace(tmp_path)
    try:
        model, step = workspace.project_view()["files"]
        source = workspace.source({"id": model["id"]})
        selected = workspace.input_revision({"id": step["id"]})
        assert selected["id"] == step["id"]
        assert workspace.input_revision({"id": step["id"]}) == selected
        body = {key: source[key] for key in ("id", "text", "revision")}
        with pytest.raises(WorkspaceError):
            workspace.preview({**body, "inputs": [step["id"]]})
        dependency.write_text("a,c\n", encoding="utf-8")
        for action in (workspace.preview, workspace.save):
            with pytest.raises(WorkspaceError) as error:
                action({**body, "inputs": [selected]})
            assert error.value.code == "conflict"
        with pytest.raises(WorkspaceError) as error:
            workspace.start(
                {
                    "rows": [
                        {
                            "id": model["id"],
                            "name": "a",
                            "revision": source["revision"],
                            "inputs": [selected],
                        }
                    ],
                }
            )
        assert error.value.code == "conflict"
        assert workspace.source({"id": model["id"]}) == source
        assert workspace.project_view()["job"] is None
    finally:
        workspace.close()


@pytest.mark.parametrize(
    "invalid",
    [
        {"timeout": 0},
        {"settings": {"outputs": {"loads": 1}}},
        {"settings": {"time_outputs": {"delivery": 1, "tables_at": []}}},
    ],
)
def test_bad_row_settings_do_not_stop_valid_row(tmp_path, invalid):
    make_example("shared", tmp_path)
    workspace = open_workspace(tmp_path)
    try:
        entry = next(
            item
            for item in workspace.project_view()["files"]
            if item["name"] == "shared.yaml"
        )
        source = workspace.source({"id": entry["id"]})
        selection = {key: source[key] for key in ("id", "revision")}
        valid = {**selection, "name": "valid", "questions": ["/duct-cut"]}
        invalid_row = {**valid, "name": "invalid", **invalid}
        finished = _finished(workspace, workspace.start({"rows": [valid, invalid_row]}))
        assert finished["status"] == "completed", finished["reason"]
        rows = workspace.project_view()["rows"]
        assert [(row["name"], row["status"]) for row in rows] == [
            ("valid", "completed"),
            ("invalid", "refused"),
        ]
        assert rows[1]["issues"]
        case = workspace.case_view(
            {
                "row_id": rows[0]["id"],
                "question": "duct-cut",
                "case_index": 1,
            }
        )
        assert case["demands"]["value"][0]["delivered"]["exact"] == "0/1"
    finally:
        workspace.close()


@pytest.mark.parametrize(
    "invalid",
    [
        {"timeout": None},
        {"timeout": 61},
        {"timeout": float("inf")},
        {"build_timeout": 1},
        {"settings": {"unknown": True}},
        {"settings": {"outputs": {"unknown": 1}}},
        {
            "settings": {
                "time_outputs": {
                    "delivery": 1,
                    "tables_at": [{"type": "unknown", "value": 1}],
                }
            }
        },
    ],
)
def test_invalid_request_does_not_dispatch_mixed_batch(tmp_path, invalid):
    (tmp_path / "model.yaml").write_text("network: {}\n", encoding="utf-8")
    workspace = open_workspace(tmp_path)
    try:
        view = workspace.project_view()
        assert view["limits"] == {"solve_seconds": 60, "build_seconds": 30}
        (entry,) = view["files"]
        source = workspace.source({"id": entry["id"]})
        selection = {key: source[key] for key in ("id", "revision")}
        with pytest.raises(WorkspaceError) as error:
            workspace.start(
                {
                    "rows": [
                        {**selection, "name": "valid"},
                        {**selection, "name": "invalid", **invalid},
                    ],
                }
            )
        if invalid == {"timeout": 61}:
            assert "at most 60 seconds" in error.value.message
        assert workspace.project_view()["job"] is None
        assert list(tmp_path.iterdir()) == [tmp_path / "model.yaml"]
    finally:
        workspace.close()


def test_substituted_same_row_is_a_visible_publication_failure(tmp_path, monkeypatch):
    make_example("shared", tmp_path)
    replacement = tmp_path / "replacement.run.json"
    netlab.run_jobs(
        [
            netlab.ModelJob(
                "shared",
                tmp_path / "rerouted.yaml",
                replacement,
                names="/duct-cut",
                workers=1,
            )
        ]
    )
    replacement_run = netlab.read_run(replacement)
    assert replacement_run.row == "shared"
    assert replacement_run["duct-cut"].cases[1].delivered["sync"].amount == 80
    run_jobs = netlab.run_jobs

    def replace_before_display(jobs, *, on_event, **kwargs):
        (job,) = jobs

        def substitute(event):
            if event.kind == "published":
                assert event.content_sha256 != replacement_run.content_sha256
                job.output.write_bytes(replacement.read_bytes())
            on_event(event)

        return run_jobs(jobs, on_event=substitute, **kwargs)

    @contextmanager
    def execute_on_test_thread(*args, cancel, **kwargs):
        messages = []
        pipe = Mock()
        pipe.send.side_effect = messages.append
        controller._execute(pipe, cancel, *args, **kwargs)
        yield iter(messages)

    monkeypatch.setattr(netlab, "run_jobs", replace_before_display)
    monkeypatch.setattr(controller, "enter_worker", lambda: None)
    monkeypatch.setattr(service, "run_batch", execute_on_test_thread)
    workspace = open_workspace(tmp_path)
    try:
        entry = next(
            item
            for item in workspace.project_view()["files"]
            if item["name"] == "shared.yaml"
        )
        source = workspace.source({"id": entry["id"]})
        request = {
            "id": entry["id"],
            "revision": source["revision"],
            "name": "shared",
            "questions": ["/duct-cut"],
        }
        finished = _finished(workspace, workspace.start({"rows": [request]}))
        assert finished["status"] == "failed"
        assert "does not match the producer" in finished["reason"]
        assert workspace.project_view()["rows"] == []
        assert workspace.project_view()["selection"] is None
        (row,) = finished["rows"]
        assert row["state"] != "published"
    finally:
        workspace.close()


def test_replaced_publication_folder_leaves_new_directory_untouched(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    run_batch = service.run_batch

    def displaced(*args, plan_path, **kwargs):
        destination = plan_path.parent
        destination.rename(destination.with_name("displaced"))
        destination.mkdir()
        (destination / "prior.txt").write_text("retained", encoding="utf-8")
        return run_batch(*args, plan_path=plan_path, **kwargs)

    monkeypatch.setattr(service, "run_batch", displaced)
    workspace = open_workspace(None)
    try:
        finished = _finished(workspace, workspace.project_view()["job"])
        assert finished["status"] == "failed"
        assert "publication folder changed" in finished["reason"]
        destination = Path(finished["location"])
        assert [entry.name for entry in destination.iterdir()] == ["prior.txt"]
        assert (destination / "prior.txt").read_text(encoding="utf-8") == "retained"
        assert workspace.project_view()["rows"] == []
        assert workspace.project_view()["plan"] is None
    finally:
        workspace.close()


def test_job_control_does_not_wait_for_project_io(tmp_path):
    workspace = open_workspace(tmp_path)
    try:
        job = service._Job({}, str(tmp_path))
        workspace._job = job
        with ThreadPoolExecutor(max_workers=1) as control:
            with workspace._changed:
                snapshot = control.submit(workspace.job_snapshot, job.id).result(3)
                assert snapshot is not None
                assert snapshot["status"] == "running"
                assert (
                    control.submit(workspace.cancel, job.id).result(3)["status"]
                    == "cancelling"
                )
        assert job.stop.is_set()
    finally:
        workspace.close()


def test_example_parent_must_be_a_real_folder(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (home / "NetLab Examples").symlink_to(outside, target_is_directory=True)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    with pytest.raises(WorkspaceError):
        open_workspace(None)
    assert list(outside.iterdir()) == []


_MEMORY_WORKER = """
from sys import argv, stdin

from netlab_ui._worker_limits import enter_worker


def allocate(mebibytes):
    data = bytearray(mebibytes * 1024**2)
    data[::4096] = b"x" * (len(data) // 4096)
    return data


enter_worker(int(argv[1]))
small = allocate(8)
print("small", flush=True)
if stdin.buffer.read(1):
    try:
        large = allocate(144)
    except MemoryError:
        print("limited", flush=True)
    else:
        print("resident", flush=True)
        stdin.buffer.read(1)
"""


def test_worker_limits_small_and_oversized_memory(tmp_path):
    limit = 128 * 1024**2
    with (
        Popen(
            [executable, "-I", "-B", "-c", _MEMORY_WORKER, str(limit)],
            cwd=tmp_path,
            stdin=PIPE,
            stdout=PIPE,
            bufsize=0,
        ) as worker,
        DefaultSelector() as signals,
    ):
        assert worker.stdin is not None and worker.stdout is not None
        signals.register(worker.stdout, EVENT_READ)
        try:
            assert signals.select(10) and worker.stdout.readline() == b"small\n"
            check_worker(worker.pid, limit)
            worker.stdin.write(b"+")
            assert signals.select(10)
            if platform == "darwin":
                assert worker.stdout.readline() == b"resident\n"
                with pytest.raises(WorkspaceError, match="memory budget"):
                    check_worker(worker.pid, limit)
            else:
                assert worker.stdout.readline() == b"limited\n"
        finally:
            worker.stdin.close()
            try:
                worker.wait(timeout=3)
            except TimeoutExpired:
                worker.kill()
                worker.wait()
        assert worker.returncode == 0
