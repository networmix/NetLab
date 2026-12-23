from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
from json import dumps
from multiprocessing import get_context
from os import kill, sep
from pathlib import Path
from selectors import EVENT_READ, DefaultSelector
from shutil import copyfile
from signal import SIGSTOP
from subprocess import PIPE, Popen, TimeoutExpired
from sys import executable, platform
from threading import Event
from unittest.mock import MagicMock, Mock

import pytest
from netlab_model import build_model, read_document, view_digest

import netlab
from netlab_ui import _job_runner as controller
from netlab_ui import _project_files
from netlab_ui import workspace as service
from netlab_ui._project_files import ProjectFiles, digest
from netlab_ui._worker_limits import check_worker
from netlab_ui.examples import make_example
from netlab_ui.workspace import WorkspaceError, open_workspace


def test_folder_listing_reports_its_entry_limit(tmp_path, monkeypatch):
    folder = tmp_path / "models"
    folder.mkdir()
    monkeypatch.setattr(_project_files, "MAX_ENTRIES", 2)
    for name in ("first.yaml", "second.yaml"):
        (folder / name).write_text("network: {}\n")
    workspace = open_workspace(tmp_path)
    try:
        (entry,) = workspace.project_view()["files"]
        view = workspace.open_file({"id": entry["id"]})
        assert [child["name"] for child in view["files"]] == [
            "..",
            "first.yaml",
            "second.yaml",
        ]
        (folder / "third.yaml").write_text("network: {}\n")
        with pytest.raises(WorkspaceError) as error:
            workspace.open_file({"id": entry["id"]})
        assert (error.value.code, error.value.status) == ("too_large", 413)
        assert str(folder) in error.value.message
        assert "2-entry folder limit" in error.value.message
    finally:
        workspace.close()


def test_folder_listing_marks_omitted_subfolders_at_the_depth_limit(tmp_path):
    folder = tmp_path
    for depth in range(_project_files.MAX_DEPTH):
        folder = folder / f"level-{depth + 1}"
        folder.mkdir()
    (folder / "model.yaml").write_text("network: {}\n")
    workspace = open_workspace(tmp_path)
    try:
        view = workspace.project_view()
        for depth in range(_project_files.MAX_DEPTH):
            assert not view["folder_depth_limited"]
            entry = next(
                child
                for child in view["files"]
                if child["name"] == f"level-{depth + 1}"
            )
            view = workspace.open_file({"id": entry["id"]})
        assert not view["folder_depth_limited"]
        assert view["limits"]["folder_depth"] == _project_files.MAX_DEPTH
        (folder / "beyond-limit").mkdir()
        view = workspace.open_file({"id": entry["id"]})
        assert view["folder_depth_limited"]
        assert [child["name"] for child in view["files"]] == ["..", "model.yaml"]
        view = workspace.open_file({"id": view["files"][0]["id"]})
        assert not view["folder_depth_limited"]
    finally:
        workspace.close()


def test_directory_lists_only_supported_regular_entries(tmp_path):
    model = tmp_path / "model.yaml"
    model.write_text("network: {}\n", encoding="utf-8")
    (tmp_path / "folder").mkdir()
    for name in ("plan.json", "sweep.plan.json"):
        (tmp_path / name).write_text("{}", encoding="utf-8")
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
            ("plan.json", "plan"),
            ("sweep.plan.json", "plan"),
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
            workspace.save(
                {
                    "name": "new.yaml",
                    "text": "network: {}\n",
                    "new_model_prefix": str(tmp_path) + sep,
                }
            )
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


def test_large_source_opens_read_only(tmp_path):
    make_example("shared", tmp_path)
    path = tmp_path / "shared.yaml"
    with path.open("ab") as file:
        file.write(("# " + "x" * 100 + "\n").encode() * 21_000)
    assert path.stat().st_size > 2 * 1024 * 1024
    workspace = open_workspace(path)
    try:
        (entry,) = workspace.project_view()["files"]
        opened = workspace.source({"id": entry["id"]})
        assert opened["text"] is None
        assert opened["size"] == path.stat().st_size
        assert opened["questions"]
        assert (
            workspace.input_revision({"id": entry["id"]})["revision"]
            == opened["revision"]
        )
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
        request = {
            "name": "new.yaml",
            "text": "network: {}\n",
            "new_model_prefix": workspace.project_view()["new_model_prefix"],
        }
        first = workspace.save(request)
        with pytest.raises(WorkspaceError) as error:
            workspace.save({**request, "text": "network: {}\n# second\n"})
        assert (error.value.code, error.value.status) == ("conflict", 409)
        assert str(error.value) == "A file with this name already exists."
        assert workspace.source({"id": first["id"]}) == first
        assert sorted(path.name for path in tmp_path.iterdir()) == ["new.yaml"]
    finally:
        workspace.close()


def test_new_model_prefix_identifies_the_actual_creation_directory(tmp_path):
    source = tmp_path / "existing.yaml"
    source.write_text("network: {}\n", encoding="utf-8")
    nested = tmp_path / "inner"
    nested.mkdir()
    workspace = open_workspace(tmp_path)
    try:
        project = workspace.project_view()
        assert (
            project["can_create_model"]
            and project["new_model_prefix"] == str(tmp_path) + sep
        )
        folder = next(file for file in project["files"] if file["name"] == nested.name)
        project = workspace.open_file({"id": folder["id"]})
        assert (
            project["can_create_model"]
            and project["new_model_prefix"] == str(nested) + sep
        )
        with pytest.raises(WorkspaceError) as error:
            workspace.save(
                {
                    "name": "new.yaml",
                    "text": "invalid: [}\n",
                    "new_model_prefix": project["new_model_prefix"],
                }
            )
        (issue,) = error.value.issues
        (place,) = issue["places"]
        assert place["source"] == project["new_model_prefix"] + "new.yaml"
        assert not (nested / "new.yaml").exists()
    finally:
        workspace.close()

    workspace = open_workspace(source)
    try:
        project = workspace.project_view()
        assert not project["can_create_model"]
        assert project["new_model_prefix"] is None
    finally:
        workspace.close()


def test_new_source_rejects_stale_or_unavailable_destination(tmp_path, monkeypatch):
    root = tmp_path / "project"
    nested = root / "drafts"
    nested.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    workspace = open_workspace(root)
    try:
        project = workspace.project_view()
        draft = {"name": "new.yaml", "text": "network: {nodes: {V: {}}}\n"}
        folder = next(file for file in project["files"] if file["name"] == nested.name)
        current = workspace.open_file({"id": folder["id"]})["new_model_prefix"]
        with monkeypatch.context() as guard:
            inspect = Mock(
                side_effect=AssertionError("Save must refuse before validation")
            )
            guard.setattr(service, "inspect", inspect)
            for prefix in (
                project["new_model_prefix"],
                str(outside) + sep,
                str(nested / ".." / nested.name) + sep,
            ):
                with pytest.raises(WorkspaceError) as error:
                    workspace.save({**draft, "new_model_prefix": prefix})
                assert (error.value.code, error.value.status) == ("conflict", 409)
            with pytest.raises(WorkspaceError) as error:
                workspace.save(draft)
            assert (error.value.code, error.value.status) == ("invalid", 400)
            with pytest.raises(WorkspaceError) as error:
                workspace.save(
                    {**draft, "name": "../new.yaml", "new_model_prefix": current}
                )
            assert (error.value.code, error.value.status) == ("invalid", 400)
            guard.setattr(service.ProjectFiles, "writable", lambda self, path: False)
            assert workspace.project_view()["new_model_prefix"] is None
            with pytest.raises(WorkspaceError) as error:
                workspace.save({**draft, "new_model_prefix": current})
            assert (error.value.code, error.value.status) == ("conflict", 409)
            inspect.assert_not_called()
        assert not list(tmp_path.rglob("new.yaml"))

        saved = workspace.save({**draft, "new_model_prefix": current})
        target = nested / "new.yaml"
        assert list(tmp_path.rglob("new.yaml")) == [target]
        assert saved["source"] == str(target) and saved["name"] == target.name
        assert workspace.source({"id": saved["id"]}) == saved
        assert target.read_bytes() == draft["text"].encode("utf-8")
    finally:
        workspace.close()


@pytest.mark.parametrize(
    "change", ["browse", "replace-parent", "replace-project-root", "switch-project"]
)
def test_new_source_holds_captured_destination_through_validation(
    tmp_path, monkeypatch, change
):
    root = tmp_path / "project"
    nested = root / "drafts"
    nested.mkdir(parents=True)
    other = tmp_path / "different-project"
    other.mkdir()
    workspace = open_workspace(root)
    try:
        project = workspace.project_view()
        folder = next(file for file in project["files"] if file["name"] == nested.name)
        if change == "replace-parent":
            project = workspace.open_file({"id": folder["id"]})
        draft = {
            "name": "new.yaml",
            "text": "network: {}\n",
            "new_model_prefix": project["new_model_prefix"],
        }
        inspect = service.inspect

        def change_during_validation(operation, *values, source, **options):
            assert operation == "validate"
            assert str(source) == draft["new_model_prefix"] + draft["name"]
            result = inspect(operation, *values, source=source, **options)
            if change == "browse":
                workspace.open_file({"id": folder["id"]})
            elif change == "replace-parent":
                nested.rename(root / "former-parent")
                nested.mkdir()
            elif change == "replace-project-root":
                root.rename(tmp_path / "former-project")
                root.mkdir()
            else:
                with workspace._changed:
                    workspace._activate(other)
            return result

        monkeypatch.setattr(service, "inspect", change_during_validation)
        if change == "browse":
            saved = workspace.save(draft)
            assert saved["source"] == str(root / "new.yaml")
            assert workspace.project_view()["new_model_prefix"] == str(nested) + sep
            assert list(tmp_path.rglob("new.yaml")) == [root / "new.yaml"]
            assert (root / "new.yaml").read_bytes() == draft["text"].encode("utf-8")
        else:
            with pytest.raises(WorkspaceError) as error:
                workspace.save(draft)
            expected = (
                ("not_found", 404) if change == "switch-project" else ("conflict", 409)
            )
            assert (error.value.code, error.value.status) == expected
            assert not list(tmp_path.rglob("new.yaml"))
    finally:
        workspace.close()


def test_existing_source_rejects_replaced_project_root_after_validation(
    tmp_path, monkeypatch
):
    root = tmp_path / "project"
    root.mkdir()
    model = root / "opened.yaml"
    original = "network: {}\n"
    replacement = "# Replacement project\nnetwork: {}\n"
    model.write_text(original)
    workspace = open_workspace(root)
    try:
        (entry,) = workspace.project_view()["files"]
        source = workspace.source({"id": entry["id"]})
        inspect = service.inspect

        def change_during_validation(operation, *values, **options):
            result = inspect(operation, *values, **options)
            if operation == "validate":
                root.rename(tmp_path / "former-project")
                root.mkdir()
                model.write_text(replacement)
            return result

        monkeypatch.setattr(service, "inspect", change_during_validation)
        with pytest.raises(WorkspaceError) as error:
            workspace.save(
                {
                    "id": source["id"],
                    "revision": source["revision"],
                    "text": "# Edited\nnetwork: {}\n",
                }
            )
        assert (error.value.code, error.value.status) == ("conflict", 409)
        assert f"The project folder {root} changed." in error.value.message
        assert model.read_text() == replacement
        assert (tmp_path / "former-project" / model.name).read_text() == original
    finally:
        workspace.close()


def _finished(workspace, job):
    for _ in range(60):
        if job["status"] in {"completed", "failed", "cancelled"}:
            return job
        job = workspace.job_snapshot(job["id"], after=job["revision"], timeout=1) or job
    pytest.fail("The example did not reach a terminal state.")


def test_batch_deadline_preserves_published_rows(tmp_path, monkeypatch):
    make_example("shared", tmp_path)
    summary = {"status": "completed"}
    events = [
        ("ready", None, "published", "completed", summary, None, "ab" * 32),
        ("solving", "solve", "started", None, None, None, None),
        ("built", "build", "finished", "completed", None, None, None),
        ("waiting", None, "queued", None, None, None, None),
    ]
    context = MagicMock()
    receive = MagicMock()
    context.Pipe.return_value = receive, MagicMock()
    context.Process.return_value.is_alive.return_value = False
    context.Process.return_value.pid = None
    receive.poll.return_value = True
    receive.recv.side_effect = [("event", event) for event in events]
    monkeypatch.setattr(controller, "get_context", lambda start: context)
    clock = Mock(side_effect=[0] * (len(events) + 1) + [180])
    monkeypatch.setattr(controller, "monotonic", clock)

    workspace = open_workspace(tmp_path)
    try:
        files = {item["name"]: item["id"] for item in workspace.project_view()["files"]}
        source = workspace.source({"id": files["shared.yaml"]})
        names = [event[0] for event in events] + ["pending"]
        rows = [
            {"id": source["id"], "name": name, "revision": source["revision"]}
            for name in names
        ]
        finished = _finished(workspace, workspace.start({"rows": rows}))
        assert finished["status"] == "failed"
        assert "deadline" in finished["reason"]
        published, *unfinished = finished["rows"]
        assert published["stage"] is None
        assert published["state"] == "published"
        assert published["status"] == "completed"
        assert [row["name"] for row in unfinished] == names[1:]
        for row in unfinished:
            assert row["stage"] is None
            assert row["state"] == "unfinished"
            assert row["status"] == "timeout"
        (result,) = workspace.project_view()["rows"]
        assert result["id"] == published["id"]
        assert result["name"] == "ready"
        assert result["status"] == "completed"
    finally:
        workspace.close()


class _RecordedSpawn:
    """Keep the controller process that run_batch starts."""

    def __init__(self):
        self._context = get_context("spawn")
        self.process = None

    def __getattr__(self, name):
        return getattr(self._context, name)

    def Process(self, **kwargs):
        self.process = self._context.Process(**kwargs)
        return self.process


@pytest.mark.parametrize("moment", ["starting", "stopped", "exited", "exiting"])
def test_batch_stop_reaches_a_live_controller_and_skips_an_exited_one(
    tmp_path, monkeypatch, moment
):
    example = make_example("fabric", tmp_path)
    inputs = {path: digest(path.read_bytes()) for path in example.inputs}
    folder = ProjectFiles(tmp_path)
    try:
        parent = folder.identity
    finally:
        folder.close()
    spawn = _RecordedSpawn()
    monkeypatch.setattr(controller, "get_context", lambda start: spawn)
    cancel = Event()
    with controller.run_batch(
        example.jobs,
        inputs,
        None,
        30,
        tmp_path / "plan.json",
        parent,
        None,
        dict(example.selection),
        cancel,
    ) as updates:
        process = spawn.process
        if moment == "stopped":
            assert next(updates)[0] == "event"
            kill(process.pid, SIGSTOP)
        elif moment in ("exited", "exiting"):
            # The controller waited for a stop while its batch ran, then exited.
            process.join(60)
            assert process.exitcode == 0
        if moment == "exiting":
            # The cleanup sampled the controller just before it exited.
            alive = iter([True])
            process.is_alive = lambda: next(alive, False)
        else:
            cancel.set()
        outcome = list(updates)
        if moment == "starting":
            process.join(60)
            assert process.exitcode == 0
    expected = "completed" if moment in ("exited", "exiting") else "cancelled"
    assert outcome[-1] == (expected, None)


@pytest.mark.parametrize(
    "outcome",
    [
        "thread-failed",
        "worker-failed",
        "cancelled",
        "published-then-failed",
        "completed",
    ],
)
def test_previous_single_file_run_remains_available_until_replaced(
    tmp_path, monkeypatch, outcome
):
    make_example("shared", tmp_path)
    workspace = open_workspace(tmp_path / "shared.yaml")
    try:
        (entry,) = workspace.project_view()["files"]
        source = workspace.source({"id": entry["id"]})
        row = {key: source[key] for key in ("id", "revision")}
        row["questions"] = ["duct-cut"]
        first = _finished(
            workspace, workspace.start({"rows": [{**row, "name": "earlier"}]})
        )
        assert first["status"] == "completed", first
        (old,) = workspace.project_view()["rows"]
        artifact = Path(first["location"]) / "1.run.json"
        original = artifact.read_bytes()
        saved = workspace.save(
            {
                "id": row["id"],
                "revision": row["revision"],
                "text": source["text"].replace(
                    "south-via: south-route", "south-via: bypass"
                ),
            }
        )
        selection = {"question": "duct-cut", "case_index": 1}
        prior_case = workspace.case_view({"row_id": old["id"], **selection})
        assert prior_case["demands"]["value"][0]["delivered"]["exact"] == "0/1"

        run_batch = service.run_batch

        @contextmanager
        def stop_before_publication(*args, **kwargs):
            if outcome == "worker-failed":
                artifact.write_bytes(original + b"\n")
                yield iter([("failed", "test: worker stopped")])
            else:
                yield iter([("cancelled", None)])

        @contextmanager
        def fail_after_publication(*args, **kwargs):
            with run_batch(*args, **kwargs) as updates:
                yield (
                    ("failed", "test: worker stopped after publication")
                    if kind == "completed"
                    else (kind, data)
                    for kind, data in updates
                )

        with monkeypatch.context() as fault:
            if outcome == "thread-failed":
                thread = Mock()
                thread.start.side_effect = RuntimeError("test: thread could not start")
                fault.setattr(service, "Thread", Mock(return_value=thread))
            elif outcome in ("worker-failed", "cancelled"):
                fault.setattr(service, "run_batch", stop_before_publication)
            elif outcome == "published-then-failed":
                fault.setattr(service, "run_batch", fail_after_publication)
            finished = _finished(
                workspace,
                workspace.start(
                    {
                        "rows": [
                            {
                                **row,
                                "revision": saved["revision"],
                                "name": "new attempt",
                            }
                        ]
                    }
                ),
            )
        expected_status = outcome if outcome in ("completed", "cancelled") else "failed"
        assert finished["status"] == expected_status
        (attempt,) = finished["rows"]
        assert attempt["name"] == "new attempt"
        with pytest.raises(WorkspaceError) as error:
            workspace.row_view(old["id"])
        assert error.value.code == "not_found"

        project = workspace.project_view()
        assert project["plan"] is None
        assert project["selection"] is None
        (visible,) = project["rows"]
        assert visible["id"] != old["id"]
        restored = outcome in ("thread-failed", "worker-failed", "cancelled")
        if restored:
            assert visible["id"] != attempt["id"]
            assert visible["name"] == "earlier"
            assert visible["content_sha256"] == old["content_sha256"]
            assert visible["record_revision"] == old["record_revision"]
            if outcome == "worker-failed":
                with pytest.raises(
                    WorkspaceError, match="The run record changed"
                ) as error:
                    workspace.case_view({"row_id": visible["id"], **selection})
                assert (error.value.code, error.value.status) == ("conflict", 409)
                artifact.write_bytes(original)
        else:
            assert visible["id"] == attempt["id"]
            assert visible["content_sha256"] != old["content_sha256"]
        available = workspace.case_view({"row_id": visible["id"], **selection})
        assert available["demands"]["value"][0]["delivered"]["exact"] == (
            "0/1" if restored else "80/1"
        )
        if outcome == "worker-failed":
            artifact.parent.rename(tmp_path / "moved-record")
            artifact.parent.mkdir()
            artifact.write_bytes(original)
            with pytest.raises(
                WorkspaceError, match="The publication folder changed"
            ) as error:
                workspace.case_view({"row_id": visible["id"], **selection})
            assert (error.value.code, error.value.status) == ("conflict", 409)
    finally:
        workspace.close()


def test_runs_of_one_name_show_their_files(tmp_path):
    make_example("shared", tmp_path)
    source = tmp_path / "shared.yaml"
    before, after = tmp_path / "plain.run.json", tmp_path / "after/plain.run.json"
    after.parent.mkdir()
    job = netlab.ModelJob("plain", source, before, names="duct-cut", workers=1)
    netlab.run_jobs([job])
    copyfile(before, after)
    workspace = open_workspace(tmp_path)

    def opened(name):
        files = workspace.project_view()["files"]
        entry = next(item for item in files if item["name"] == name)
        rows = workspace.open_file({"id": entry["id"]})["rows"]
        names = [row["name"] for row in rows]
        assert [workspace.row_view(row["id"])["name"] for row in rows] == names
        return names

    try:
        assert opened("plain.run.json") == ["plain"]
        assert opened("after") == ["plain"]
        assert opened("plain.run.json") == [
            "plain · plain.run.json",
            "plain · after/plain.run.json",
        ]
    finally:
        workspace.close()


def test_preview_draft_locations_and_checked_run_provenance(tmp_path):
    make_example("shared", tmp_path)
    path = tmp_path / "shared.yaml"
    original_bytes = path.read_bytes()
    workspace = open_workspace(tmp_path)
    try:
        entry = next(
            f for f in workspace.project_view()["files"] if f["name"] == path.name
        )
        source = workspace.source({"id": entry["id"]})
        draft = {key: source[key] for key in ("id", "revision", "text")}
        reference = {"kind": "wire", "id": ["b", "DC1", "PoP2"]}

        base = workspace.preview(draft)
        counts = {"physical": 10, "nodes": 4, "wires": 4, "demands": 1}
        assert base["navigation"] == {
            "mode": "full",
            "focus": None,
            "focus_details": {},
            "counts": counts,
            "omitted": dict.fromkeys(counts, 0),
            "effects": None,
            "attributes": {
                "role": {"available": 0, "total": 4},
                "tier": {"available": 0, "total": 4},
                "geo_location": {"available": 0, "total": 10},
                "rejected": [],
            },
            "delay_deferred": False,
        }
        assert base["questions"] == [
            {"name": "duct-cut", "type": "placement"},
            {"name": "single-link", "type": "placement"},
        ]
        location = next(loc for loc in base["locations"] if loc["ref"] == reference)
        assert location["fields"]["via"] == {
            "status": "exact",
            "places": [
                {
                    "source": str(path),
                    "line": 22,
                    "column": 70,
                    "key_path": ["network", "links", "b", "via"],
                }
            ],
        }
        assert location["declaration"]["status"] == "exact"
        assert location["declaration"]["places"][0]["key_path"] == [
            "network",
            "links",
            "b",
        ]
        wire = next(
            w for w in base["topology"]["wires"] if w["identity"] == reference["id"]
        )
        assert wire["carriers"] == [{"address": "south-route", "circuits": None}]
        assert [d["capacity"]["exact"] for d in wire["directions"]] == [
            "100/1",
            "100/1",
        ]

        edited = draft["text"].replace("south-via: south-route", "south-via: bypass")
        rerouted = workspace.preview({**draft, "text": edited})
        assert rerouted["navigation"] == base["navigation"]
        wire = next(
            w for w in rerouted["topology"]["wires"] if w["identity"] == reference["id"]
        )
        assert wire["carriers"] == [{"address": "bypass", "circuits": None}]
        assert [d["capacity"]["exact"] for d in wire["directions"]] == [
            "100/1",
            "100/1",
        ]

        invalid = {**draft, "text": edited + "invalid: [}\n"}
        with pytest.raises(WorkspaceError) as error:
            workspace.preview(invalid)
        assert (error.value.code, error.value.status) == ("invalid", 400)
        assert any(
            place["source"] == str(path)
            and (place["line"], place["column"]) == (35, 11)
            for issue in error.value.issues
            for place in issue["places"]
        )
        assert path.read_bytes() == original_bytes
        assert workspace.project_view()["job"] is None

        edited = edited.replace("link-capacity: 100", "link-capacity: 90")
        request = {**draft, "text": edited}
        accepted = workspace.preview(request)
        wire = next(
            w for w in accepted["topology"]["wires"] if w["identity"] == reference["id"]
        )
        assert wire["carriers"] == [{"address": "bypass", "circuits": None}]
        assert [d["capacity"]["exact"] for d in wire["directions"]] == ["90/1", "90/1"]
        provenance = accepted["provenance"]
        draft_sha256 = f"sha256:{sha256(edited.encode('utf-8')).hexdigest()}"
        assert provenance["source"] == {
            "id": source["id"],
            "kind": "model",
            "source": str(path),
            "revision": source["revision"],
            "sha256": draft_sha256,
        }
        assert all(
            provenance[group] == [] for group in ("inputs", "libraries", "results")
        )
        assert provenance["document_sha256"] != base["provenance"]["document_sha256"]

        saved = workspace.save(request)
        assert saved["sha256"] == draft_sha256
        assert saved["revision"] != source["revision"]
        with pytest.raises(WorkspaceError) as error:
            workspace.preview(request)
        assert (error.value.code, error.value.status) == ("conflict", 409)

        row = {key: saved[key] for key in ("id", "revision")}
        job = workspace.start(
            {"rows": [{**row, "name": "edited", "questions": ["duct-cut"]}]}
        )
        finished = _finished(workspace, job)
        assert finished["status"] == "completed", finished["reason"]
        (summary,) = workspace.project_view()["rows"]
        record = workspace.row_view(summary["id"])
        artifact = Path(finished["location"]) / "1.run.json"
        actual = netlab.read_run(artifact)
        assert record["record_revision"] == summary["record_revision"]
        assert record["record_revision"] != sha256(artifact.read_bytes()).hexdigest()
        assert record["content_sha256"] == actual.content_sha256
        assert record["provenance"]["input_files"] == [
            {"kind": "model", "path": str(path), "sha256": draft_sha256}
        ]
        assert record["provenance"]["model"]["sha256"] == provenance["document_sha256"]
        assert (
            record["provenance"]["model"]["view_digest"]
            != provenance["document_sha256"]
        )

        lower_offer = edited.replace("rate: 80", "rate: 70")
        newer = workspace.preview({**row, "text": lower_offer})
        assert newer["topology"] == accepted["topology"]
        assert newer["navigation"] == accepted["navigation"]
        assert newer["provenance"]["source"]["sha256"] != draft_sha256
        prepared = build_model(read_document(lower_offer, name=str(path)))
        assert view_digest(prepared) == record["provenance"]["model"]["view_digest"]
        assert (
            newer["provenance"]["document_sha256"]
            != record["provenance"]["model"]["sha256"]
        )
        reopened = workspace.row_view(summary["id"])
        assert reopened["content_sha256"] == record["content_sha256"]
        assert reopened["record_revision"] == record["record_revision"]
        assert (
            reopened["provenance"]["input_files"] == record["provenance"]["input_files"]
        )
        cut = workspace.case_view(
            {"row_id": summary["id"], "question": "duct-cut", "case_index": 1}
        )
        (demand,) = cut["demands"]["value"]
        assert demand["offered"]["exact"] == demand["delivered"]["exact"] == "80/1"
    finally:
        workspace.close()


def test_preview_binds_library_places_to_checked_source(tmp_path):
    make_example("shared", tmp_path)
    path = tmp_path / "shared.yaml"
    library = tmp_path / "library.yaml"
    library.write_text(
        "blueprints: {duct-wire: {capacity: 90, metric: 2}}\n", encoding="utf-8"
    )
    variables = tmp_path / "common" / library.name
    variables.parent.mkdir()
    variables.write_text("vars: {extra-capacity: 80}\n", encoding="utf-8")
    tables = [tmp_path / f"tables-{i}.yaml" for i in (0, 1)]
    for index, table in enumerate(tables):
        table.write_text(f"# Input {index}\nresults: {{}}\n", encoding="utf-8")
    text = path.read_text().replace(
        "capacity: $link-capacity, metric: 1, via: $south-via",
        "blueprint: duct-wire, via: $south-via",
    )
    path.write_text(text, encoding="utf-8")
    workspace = open_workspace(tmp_path)
    try:
        ids = {file["name"]: file["id"] for file in workspace.project_view()["files"]}
        source = workspace.source({"id": ids[path.name]})
        project = workspace.open_file({"id": ids["common"]})
        ids = {file["name"]: file["id"] for file in project["inventory"]}
        order = {"libraries": [variables, library], "results": tables[::-1]}
        grants = {
            role: [
                workspace.input_revision(
                    {"id": ids[file.relative_to(tmp_path).as_posix()]}
                )
                for file in files
            ]
            for role, files in order.items()
        }
        source_key = {key: source[key] for key in ("id", "revision")}
        draft = {**source_key, "text": text}
        result = workspace.preview({**draft, **grants})
        location = next(
            loc
            for loc in result["locations"]
            if loc["ref"]["id"] == ["b", "DC1", "PoP2"]
        )
        assert location["fields"]["via"]["places"][0]["source"] == str(path)
        assert location["fields"]["capacity"] == {
            "status": "shared",
            "places": [
                {
                    "source": str(library),
                    "line": 1,
                    "column": 36,
                    "key_path": ["blueprints", "duct-wire", "capacity"],
                }
            ],
        }
        reversed_grants = {role: selection[::-1] for role, selection in grants.items()}
        reversed_result = workspace.preview({**draft, **reversed_grants})
        assert result["topology"] == reversed_result["topology"]
        assert result["locations"] == reversed_result["locations"]
        for role, files in order.items():
            expected = [
                {
                    **grant,
                    "source": str(file),
                    "sha256": f"sha256:{sha256(file.read_bytes()).hexdigest()}",
                }
                for grant, file in zip(grants[role], files, strict=True)
            ]
            assert result["provenance"][role] == expected
            assert reversed_result["provenance"][role] == expected[::-1]
        assert "netlab-input-" not in dumps(result)
        with pytest.raises(WorkspaceError) as error:
            workspace.preview({**draft, **grants, "results": [grants["libraries"][1]]})
        assert error.value.code == "invalid"

        finished = _finished(
            workspace,
            workspace.start(
                {
                    "rows": [
                        {
                            **source_key,
                            **grants,
                            "name": "checked",
                            "questions": ["duct-cut"],
                        }
                    ]
                }
            ),
        )
        assert finished["status"] == "completed"
        (summary,) = workspace.project_view()["rows"]
        recorded = workspace.row_view(summary["id"])["provenance"]
        assert recorded["model"]["sha256"] == result["provenance"]["document_sha256"]
        assert [
            (fact["kind"], fact["path"], fact.get("input"))
            for fact in recorded["input_files"]
        ] == [
            ("model", str(path), None),
            ("library", str(variables), None),
            ("library", str(library), None),
            ("results", str(tables[1]), 0),
            ("results", str(tables[0]), 1),
        ]
        assert all(
            fact["sha256"]
            == f"sha256:{sha256(Path(fact['path']).read_bytes()).hexdigest()}"
            for fact in recorded["input_files"]
        )
    finally:
        workspace.close()


def test_preview_recipe_grants_and_worker_rechecks_used_bytes(tmp_path, monkeypatch):
    recipe, geography = make_example("recipe", tmp_path).inputs
    spare = tmp_path / "unused.csv"
    spare.write_text("key,value\nspare,1\n", encoding="utf-8")
    original = geography.read_bytes()
    workspace = open_workspace(tmp_path)
    try:
        ids = {file["name"]: file["id"] for file in workspace.project_view()["files"]}
        source = workspace.source({"id": ids[recipe.name]})
        files = [spare, geography]
        selected = [workspace.input_revision({"id": ids[file.name]}) for file in files]
        source_key = {key: source[key] for key in ("id", "revision")}
        request = {**source_key, "text": source["text"], "inputs": selected}

        inspect = service.inspect

        def substitute_after_grant(operation, *args, **kwargs):
            if operation == "preview":
                geography.write_bytes(original.replace(b"length: 100", b"length: 120"))
            return inspect(operation, *args, **kwargs)

        with monkeypatch.context() as change:
            change.setattr(service, "inspect", substitute_after_grant)
            with pytest.raises(WorkspaceError) as error:
                workspace.preview(request)
        assert (error.value.code, error.value.status) == ("invalid", 400)
        assert any(issue["rule"] == "input-changed" for issue in error.value.issues)
        geography.write_bytes(original)

        accepted = workspace.preview(request)
        evidence = accepted["provenance"]
        assert evidence["source"]["kind"] == "recipe"
        assert (
            evidence["source"]["sha256"]
            == f"sha256:{sha256(recipe.read_bytes()).hexdigest()}"
        )
        assert evidence["libraries"] == evidence["results"] == []
        assert evidence["inputs"] == [
            {
                **grant,
                "source": str(file),
                "sha256": f"sha256:{sha256(file.read_bytes()).hexdigest()}",
            }
            for grant, file in zip(selected, files, strict=True)
        ]
        assert accepted["navigation"]["counts"] == {
            "physical": 3,
            "nodes": 2,
            "wires": 1,
            "demands": 1,
        }
        for location in accepted["locations"]:
            for reading in (location["declaration"], *location["fields"].values()):
                assert reading == {"status": "unknown", "places": []}

        finished = _finished(
            workspace,
            workspace.start(
                {
                    "rows": [
                        {
                            **source_key,
                            "inputs": selected,
                            "name": "metro",
                            "questions": ["latency"],
                        }
                    ]
                }
            ),
        )
        assert finished["status"] == "completed"
        (summary,) = workspace.project_view()["rows"]
        recorded = workspace.row_view(summary["id"])["provenance"]
        assert recorded["model"]["sha256"] == evidence["document_sha256"]
        assert recorded["input_files"] == [
            {
                "kind": "study",
                "path": str(recipe),
                "sha256": evidence["source"]["sha256"],
            },
        ]
        assert recorded["build"]["input_files"] == [
            {
                "kind": "step",
                "path": str(geography),
                "sha256": evidence["inputs"][1]["sha256"],
                "step": 0,
                "parameter": "file",
            },
        ]
    finally:
        workspace.close()


def test_fresh_demo_reopens_plan_with_automatic_files_and_optional_pin(
    tmp_path, monkeypatch
):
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
            }
        )
        assert [r["row"] for r in compared["rows"]] == [
            "shared",
            "upgraded",
            "rerouted",
        ]
        published = workspace.open_file({"id": plan["plan_id"]})["plan"]
        missing = plan_path.parent / "3.run.json"
        moved = missing.with_suffix(".missing")
        missing.rename(moved)
        try:
            with pytest.raises(WorkspaceError, match=r"3\.run\.json"):
                workspace.compare({"plan_id": plan["plan_id"]})
        finally:
            moved.rename(missing)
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
            with pytest.raises(WorkspaceError, match="Open the project folder"):
                isolated.compare({"plan_id": project["plan"]["plan_id"]})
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
        }
        selected_plan = reopened.open_file({"id": request["plan_id"]})["plan"]
        assert selected_plan["status"] == "unverified"
        assert "sha256" not in selected_plan
        assert selected_plan["summary"] == {
            "axis": "design",
            "baseline": {"type": "str", "value": "shared"},
            "rows": ["shared", "upgraded", "rerouted"],
            "coordinates": {
                name: {"design": {"type": "str", "value": name}}
                for name in ("shared", "upgraded", "rerouted")
            },
            "readings": {"failure_study": "duct-down", "placement": "duct-cut"},
            "metrics": ["delivered", "bac"],
        }
        assert reopened.compare(request) == compared
        assert compared["files_consistent"] is True
        assert compared["independent_sha256_matched"] is None
        pinned = {**request, "expected_sha256": pin}
        pinned_result = {**compared, "independent_sha256_matched": True}
        assert reopened.compare(pinned) == pinned_result
        verified = reopened.project_view()["plan"]
        assert verified["status"] == "verified"
        assert verified["files_consistent"] is True
        assert verified["independent_sha256_matched"] is True
        assert verified["summary"] == selected_plan["summary"]
        assert "sha256" not in verified
        with pytest.raises(WorkspaceError, match="SHA-256"):
            reopened.compare({**request, "expected_sha256": "0" * 64})
        stale = reopened.project_view()["plan"]
        assert stale["status"] == "unverified"
        assert stale["files_consistent"] is False
        assert stale["independent_sha256_matched"] is False
        assert stale["summary"] == verified["summary"]
        assert reopened.compare(pinned) == pinned_result
        model_id = next(
            item["id"] for item in view["inventory"] if item["kind"] == "model"
        )
        first_input = reopened.source({"id": model_id})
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


@pytest.mark.parametrize("filename", ["rerouted.yaml", "plan.json", "3.run.json"])
@pytest.mark.parametrize("change", ["edit", "remove"])
def test_project_view_rechecks_verified_files(tmp_path, monkeypatch, filename, change):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    workspace = open_workspace(None)
    try:
        finished = _finished(workspace, workspace.project_view()["job"])
        assert finished["status"] == "completed", finished["reason"]
        view = workspace.project_view()
        published = view["plan"]
        request = {"plan_id": published["plan_id"]}
        workspace.compare(request)
        verified = workspace.project_view()["plan"]
        assert (verified["status"], verified["reason"]) == ("verified", None)
        directory = Path(
            view["location"] if filename == "rerouted.yaml" else finished["location"]
        )
        path = directory / filename
        original = path.read_bytes()
        if change == "edit":
            path.write_bytes(original + b"\n")
        else:
            path.unlink()

        stale = workspace.project_view()["plan"]
        assert stale["status"] == "unverified"
        reason = stale["reason"]
        assert filename in reason
        assert ("changed" if change == "edit" else "could not be read") in reason
        assert stale["summary"] == verified["summary"]
        assert stale["sha256"] == published["sha256"]
        if filename == "plan.json" and change == "edit":
            with pytest.raises(WorkspaceError, match="SHA-256"):
                workspace.compare(request)
        path.write_bytes(original)
        assert workspace.project_view()["plan"]["status"] == "unverified"
        workspace.compare(request)
        assert workspace.project_view()["plan"] == verified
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
            "expected_sha256": pin,
        }
        source_id = {"id": files[original.name]}
        workspace.compare(request)
        first = workspace.source(source_id)
        assert workspace.project_view()["plan"]["status"] == "verified"

        assert "rate: 80" in first["text"]
        updated = first["text"].replace("rate: 80", "rate: 77")
        original.write_text(updated, encoding="utf-8")
        changed = workspace.source(source_id)
        assert changed["text"] == updated and changed["revision"] != first["revision"]
        assert workspace.project_view()["plan"]["status"] == "unverified"
        with pytest.raises(WorkspaceError):
            workspace.compare(request)

        original.write_text(first["text"], encoding="utf-8")
        workspace.compare(request)
        original.unlink()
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
            "expected_sha256": pin,
        }
        auxiliary_id = {"id": files[auxiliary.name]}
        workspace.compare(request)
        selected = workspace.input_revision(auxiliary_id)
        assert workspace.project_view()["plan"]["status"] == "verified"
        auxiliary.write_bytes(modified)
        assert (
            workspace.input_revision(auxiliary_id)["revision"] != selected["revision"]
        )
        assert workspace.project_view()["plan"]["status"] == "unverified"

        auxiliary.write_bytes(content)
        workspace.compare(request)
        source = workspace.source({"id": files[recipe.name]})
        draft = {key: source[key] for key in ("id", "text", "revision")}
        auxiliary.write_bytes(modified)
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
        verified = workspace.compare({"plan_id": plan["plan_id"]})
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
        stale = workspace.project_view()["plan"]
        assert stale["status"] == "unverified"
        assert record["name"] in stale["reason"]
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
            assert (error.value.code, error.value.status) == ("conflict", 409)
            assert error.value.issues == [
                {
                    "rule": "input-changed",
                    "message": (
                        "The file 'step.csv' changed in the inputs selection. "
                        "Clear its checkbox and select it again."
                    ),
                }
            ]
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
        assert error.value.issues == []
        assert workspace.source({"id": model["id"]}) == source
        assert workspace.project_view()["job"] is None
    finally:
        workspace.close()


@pytest.mark.parametrize(
    ("roles", "selection_message"),
    [
        (
            "libraries",
            "the libraries selection. Clear its checkbox and select it again.",
        ),
        ("results", "the results selection. Clear its checkbox and select it again."),
        (
            "libraries results",
            "the libraries and results selections. "
            "Clear its checkbox and select it again in each of these groups.",
        ),
        (
            "inputs libraries results",
            "the inputs, libraries and results selections. "
            "Clear its checkbox and select it again in each of these groups.",
        ),
    ],
)
def test_editor_conflict_names_all_selected_dependency_roles(
    tmp_path, roles, selection_message
):
    model = tmp_path / "model.yaml"
    model.write_text("network: {}\n", encoding="utf-8")
    folder = tmp_path / "parts"
    folder.mkdir()
    dependency = folder / "dependency.yaml"
    dependency.write_text("{}\n", encoding="utf-8")
    workspace = open_workspace(tmp_path)
    try:
        files = {item["name"]: item["id"] for item in workspace.project_view()["files"]}
        source = workspace.source({"id": files[model.name]})
        opened = workspace.open_file({"id": files[folder.name]})
        (file,) = [item for item in opened["files"] if item["name"] == dependency.name]
        selected = workspace.input_revision({"id": file["id"]})
        draft = {
            "id": source["id"],
            "revision": source["revision"],
            "text": "network: {nodes: {draft: {}}}\n",
        }
        groups = roles.split()
        request = {**draft, **dict.fromkeys(groups, [selected])}
        assert [
            node["address"] for node in workspace.preview(request)["topology"]["nodes"]
        ] == ["draft"]
        dependency.write_text("# Changed\n{}\n", encoding="utf-8")
        expected = [
            {
                "rule": "input-changed",
                "message": f"The file 'parts/dependency.yaml' changed in {selection_message}",
            }
        ]
        for operation in (workspace.preview, workspace.save):
            with pytest.raises(WorkspaceError) as error:
                operation(request)
            conflict = error.value
            assert (conflict.code, conflict.status) == ("conflict", 409)
            assert str(conflict) == "The source changed. Reopen it before continuing."
            assert conflict.issues == expected

        updated = workspace.input_revision({"id": file["id"]})
        if len(groups) > 1:
            conflicting = {
                **expected[0],
                "message": expected[0]["message"].replace(
                    "changed in the", "has different selected revisions in the", 1
                ),
            }
            for operation in (workspace.preview, workspace.save):
                with pytest.raises(WorkspaceError) as error:
                    operation({**request, groups[0]: [updated]})
                assert (error.value.code, error.value.status) == ("conflict", 409)
                assert (
                    str(error.value)
                    == "Choose one version of the source for this operation."
                )
                assert error.value.issues == [conflicting]
        fresh = {**draft, **dict.fromkeys(groups, [updated])}
        assert [
            node["address"] for node in workspace.preview(fresh)["topology"]["nodes"]
        ] == ["draft"]
        assert model.read_text() == source["text"]
        model.write_text("# Changed\nnetwork: {}\n", encoding="utf-8")
        for operation in (workspace.preview, workspace.save):
            with pytest.raises(WorkspaceError) as error:
                operation(fresh)
            assert (error.value.code, error.value.status) == ("conflict", 409)
            assert error.value.issues == []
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
        assert view["limits"] == {
            "solve_seconds": 60,
            "build_seconds": 30,
            "folder_depth": _project_files.MAX_DEPTH,
        }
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


def test_batch_uses_producer_projection_and_rejects_replaced_record_on_open(
    tmp_path, monkeypatch
):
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
        job, _ = jobs

        def substitute(event):
            if event.kind == "published":
                if event.row == job.row:
                    assert event.content_sha256 != replacement_run.content_sha256
                    job.output.write_bytes(replacement.read_bytes())
                else:
                    event = replace(
                        event,
                        projection={"error": "The per-row display limit was exceeded."},
                    )
            on_event(event)

        return run_jobs(jobs, on_event=substitute, **kwargs)

    @contextmanager
    def execute_on_test_thread(*args, cancel, **kwargs):
        messages = []
        pipe = Mock()
        pipe.send.side_effect = messages.append
        stop = Mock()
        stop.poll.side_effect = lambda timeout=0.0: cancel.wait(timeout)
        controller._execute(pipe, stop, *args, **kwargs)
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
        requests = [request, {**request, "name": "large-summary"}]
        finished = _finished(workspace, workspace.start({"rows": requests}))
        assert finished["status"] == "completed", finished["reason"]
        row, oversized = workspace.project_view()["rows"]
        assert row["content_sha256"] != replacement_run.content_sha256
        assert row["questions"] and row["summary"]["text"]
        assert "questions" not in oversized
        assert (
            f"2.run.json ({(Path(finished['location']) / '2.run.json').stat().st_size} bytes): "
            "The per-row display limit was exceeded."
        ) in oversized["reason"]
        assert workspace.row_view(oversized["id"])["row"] == "large-summary"
        assert workspace.run_summary({"row_id": oversized["id"]})["text"]
        with pytest.raises(WorkspaceError, match="The run record changed") as error:
            workspace.row_view(row["id"])
        assert error.value.opening_lost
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


def test_focus_verifies_open_row_and_file_around_the_warm_reader(tmp_path, monkeypatch):
    example = make_example("shared", tmp_path)
    job = example.jobs[0]
    netlab.run_jobs((job,))
    workspace = open_workspace(job.output)
    try:
        (entry,) = workspace.project_view()["files"]
        opened = workspace.open_file({"id": entry["id"]})
        (row,) = opened["rows"]
        row_id = row["id"]
        detail = workspace.row_view(row_id)
        question = detail["questions"][0]["name"]
        case = workspace.cases_view({"row_id": row_id, "question": question})["items"][
            0
        ]["ref"]
        selection = {
            "row": job.row,
            "content_sha256": detail["content_sha256"],
            "case_question": question,
            "case": {
                name: case[name] for name in ("study", "state", "index", "offset")
            },
            "object": {"kind": "wire", "id": ["b", "DC1", "PoP2"]},
            "view": {"layer": "logical", "projection": "plan"},
        }
        request = {
            "row_id": row_id,
            "record_revision": detail["record_revision"],
            "operation": "restore",
            "selection": selection,
        }
        session = workspace._run_session
        reader = session.reader
        view = Mock(wraps=reader.view)
        monkeypatch.setattr(reader, "view", view)
        accepted = workspace.focus_view(request)
        assert accepted == {
            "status": "accepted",
            "selection": selection,
            "row_id": row_id,
            "content_sha256": detail["content_sha256"],
            "record_revision": detail["record_revision"],
        }
        for field in ("row", "content_sha256", "case_question"):
            changed = {**selection, field: "another"}
            reply = workspace.focus_view({**request, "selection": changed})
            assert (reply["status"], reply["field"]) == ("rejected", field)
            assert workspace._run_session is session
        view.reset_mock()
        for change in ({"row_id": entry["id"]}, {"record_revision": "a" * 64}):
            with pytest.raises(WorkspaceError) as error:
                workspace.focus_view({**request, **change})
            assert (error.value.status, error.value.code) == (409, "invalid_run")
            assert error.value.opening_lost is ("row_id" in change)
        with workspace._reader, pytest.raises(WorkspaceError) as error:
            workspace.focus_view(request)
        assert (error.value.status, error.value.code) == (409, "busy")
        assert not error.value.opening_lost
        view.assert_not_called()
        assert workspace._run_session is session

        def change_during_view(*args):
            receipt = view(*args)
            with job.output.open("ab") as file:
                file.write(b"\n")
            return receipt

        monkeypatch.setattr(reader, "view", change_during_view)
        with pytest.raises(WorkspaceError) as error:
            workspace.focus_view(request)
        assert (error.value.status, error.value.code) == (409, "invalid_run")
        assert error.value.opening_lost
        assert workspace._run_session is None
        with pytest.raises(WorkspaceError) as error:
            workspace.focus_view(request)
        assert error.value.code == "invalid_run"
        assert error.value.opening_lost
    finally:
        workspace.close()


def test_run_reads_preserve_diagnostics_and_identify_opening_loss(
    tmp_path, monkeypatch
):
    example = make_example("shared", tmp_path)
    job = example.jobs[0]
    netlab.run_jobs((job,))
    original = job.output.read_bytes()
    workspace = open_workspace(job.output)
    try:
        (entry,) = workspace.project_view()["files"]
        (row,) = workspace.project_view()["rows"]
        row_id = row["id"]
        request = {"row_id": row_id, "question": "missing"}
        views = (
            (workspace.cases_view, request),
            (workspace.case_view, {**request, "case_index": 0}),
            (workspace.objects_view, {**request, "case_index": 0}),
            (workspace.facts_view, {**request, "case_index": 0, "section": "causes"}),
            (workspace.time_view, {**request, "study_index": 0, "run_index": 0}),
        )
        for view, body in views:
            with pytest.raises(WorkspaceError, match="Unknown question") as error:
                view(body)
            assert (error.value.status, error.value.code, error.value.opening_lost) == (
                404,
                "not_found",
                False,
            )
        assert workspace.row_view(row_id)["record_revision"] == row["record_revision"]

        workspace._close_run_reader()
        from netlab_ui._inspection import RunReader

        def fail_snapshot(self, *args, **kwargs):
            raise WorkspaceError(
                "Could not stage the record: the workspace scratch is full",
                code="snapshot_failed",
                status=503,
            )

        with monkeypatch.context() as patches:
            patches.setattr(RunReader, "open", fail_snapshot)
            with pytest.raises(
                WorkspaceError, match="the workspace scratch is full"
            ) as error:
                workspace.row_view(row_id)
            assert (error.value.status, error.value.code, error.value.opening_lost) == (
                503,
                "snapshot_failed",
                False,
            )
            with pytest.raises(WorkspaceError) as error:
                workspace.focus_view(
                    {
                        "row_id": row_id,
                        "record_revision": row["record_revision"],
                        "operation": "restore",
                        "selection": {},
                    }
                )
            assert (error.value.status, error.value.code, error.value.opening_lost) == (
                409,
                "invalid_run",
                False,
            )
        assert job.output.read_bytes() == original
        assert workspace.row_view(row_id)["id"] == row_id

        reader = workspace._run_session.reader
        view_before = reader.view

        def vanish_during_question(*args):
            try:
                return view_before(*args)
            finally:
                job.output.unlink()

        monkeypatch.setattr(reader, "view", vanish_during_question)
        with pytest.raises(
            WorkspaceError, match="selected file or folder is unavailable"
        ) as error:
            workspace.case_view({**request, "case_index": 0})
        assert str(job.output) in error.value.message
        assert (error.value.status, error.value.code, error.value.opening_lost) == (
            404,
            "not_found",
            True,
        )
        for view, body in (*views, (workspace.row_view, row_id)):
            with pytest.raises(WorkspaceError) as error:
                view(body)
            assert (error.value.status, error.value.code, error.value.opening_lost) == (
                404,
                "not_found",
                True,
            )
        with pytest.raises(WorkspaceError) as error:
            workspace.open_file({"id": entry["id"]})
        assert not error.value.opening_lost
        job.output.write_bytes(original)
        (reopened,) = workspace.open_file({"id": entry["id"]})["rows"]
        assert reopened == row
        assert workspace.row_view(row_id)["content_sha256"] == row["content_sha256"]
    finally:
        workspace.close()


STUDY = (Path(__file__).parents[2] / "docs/examples/study/inline.yaml").read_text()


def test_study_file_previews_saves_and_runs_every_row(tmp_path):
    (tmp_path / "inline.yaml").write_text(STUDY)
    workspace = open_workspace(tmp_path)
    try:
        (file,) = workspace.project_view()["files"]
        source = workspace.source({"id": file["id"]})
        assert source["study"]
        selected = {key: source[key] for key in ("id", "revision")}
        assert workspace.input_revision({"id": file["id"]}) == selected
        assert workspace.input_revision({"id": file["id"], "study": True})["study"]
        draft = {**selected, "text": source["text"]}
        first, last = workspace.preview(draft), workspace.preview({**draft, "row": 3})
        assert first["rows"] == last["rows"]
        assert first["rows"][3] == {
            "name": "inline-4",
            "label": "rate=15, design=Large",
        }
        assert last["provenance"]["row"] == "inline-4"
        documents = [item["provenance"]["document_sha256"] for item in (first, last)]
        assert documents[0] != documents[1]
        objects = workspace.preview_objects({**draft, "row": 3, "kind": "node"})
        assert {item["ref"]["id"] for item in objects["items"]} == {"A", "B"}
        with pytest.raises(WorkspaceError, match="no such row"):
            workspace.preview({**draft, "row": 4})

        saved = workspace.save({**draft, "text": STUDY + "# Reviewed\n"})
        assert saved["study"]
        broken = STUDY.replace("metrics: [delivered]", "metrics: [speed]")
        with pytest.raises(WorkspaceError) as error:
            workspace.save({**selected, "revision": saved["revision"], "text": broken})
        assert any(
            issue["places"][0]["key_path"][0] == "study" for issue in error.value.issues
        )

        with pytest.raises(WorkspaceError) as error:
            workspace.start({"study": selected})
        assert error.value.code == "conflict"
        current = {**selected, "revision": saved["revision"]}
        finished = _finished(workspace, workspace.start({"study": current}))
        assert finished["status"] == "completed"
        assert [row["name"] for row in finished["rows"]] == [
            row["name"] for row in first["rows"]
        ]
        project = workspace.project_view()
        assert project["plan"]["status"] == "published"
        record = workspace.row_view(project["rows"][3]["id"])
        assert record["provenance"]["model"]["sha256"] == documents[1]
        (evidence,) = record["provenance"]["input_files"]
        assert (evidence["kind"], evidence["sha256"]) == ("study", saved["sha256"])
    finally:
        workspace.close()


def test_run_refuses_a_plain_model_as_a_study_and_too_many_rows(tmp_path):
    rates = ", ".join(map(str, range(1, service.MAX_ROWS + 1)))
    (tmp_path / "wide.yaml").write_text(STUDY.replace("[10, 15]", f"[{rates}]"))
    (tmp_path / "plain.yaml").write_text("network: {}\n")
    workspace = open_workspace(tmp_path)
    try:
        for file, message in zip(
            workspace.project_view()["files"],
            ("declares no study", "has 64 rows.*netlab run wide.yaml"),
            strict=True,
        ):
            with pytest.raises(WorkspaceError, match=message):
                workspace.start({"study": workspace.input_revision({"id": file["id"]})})
        assert workspace.project_view()["job"] is None
    finally:
        workspace.close()


def test_new_study_file_is_checked_before_it_is_created(tmp_path):
    workspace = open_workspace(tmp_path)
    try:
        prefix = workspace.project_view()["new_model_prefix"]
        draft = {"name": "new.yaml", "new_model_prefix": prefix}
        with pytest.raises(WorkspaceError):
            workspace.save({**draft, "text": STUDY.replace("$rate", "$speed")})
        assert not (tmp_path / "new.yaml").exists()
        assert workspace.save({**draft, "text": STUDY})["study"]
        assert (tmp_path / "new.yaml").read_text() == STUDY
    finally:
        workspace.close()
