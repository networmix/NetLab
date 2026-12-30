from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from fractions import Fraction
from hashlib import sha256
from itertools import count
from json import dumps, loads
from multiprocessing import get_context
from os import kill, sep, utime
from pathlib import Path
from selectors import EVENT_READ, DefaultSelector
from shutil import copyfile
from signal import SIGSTOP
from subprocess import PIPE, Popen, TimeoutExpired
from sys import executable, platform
from threading import Event, Thread
from time import monotonic, sleep
from unittest.mock import MagicMock, Mock

import pytest
import yaml
from netlab_model import Refused, build_model, read_document, view_digest

import netlab
from netlab import machine
from netlab.jobs import _publish, _run_job
from netlab.study_file import read_study_file
from netlab_ui import _job_runner as controller
from netlab_ui import _project_files
from netlab_ui import workspace as service
from netlab_ui._project_files import ProjectFiles, digest
from netlab_ui._worker_limits import PROCESS_MEMORY, check_worker
from netlab_ui.examples import make_example
from netlab_ui.workspace import WorkspaceError, open_workspace


def test_workspaces_serialize_saves_of_the_same_revision(tmp_path, monkeypatch):
    path = tmp_path / "model.yaml"
    path.write_text("network: {}\n", encoding="utf-8")
    path.chmod(0o640)
    confirmed, draft = open_workspace(path), open_workspace(path)
    first_replacing, second_saving, second_replacing = Event(), Event(), Event()
    allow_first = Event()
    replace_file = _project_files.os.replace
    save_file = ProjectFiles.save
    valid_text = "network: {}\n# confirmed\n"
    invalid_text = "network: [\n"

    def save(project, relative, data, revision, **kwargs):
        if data == invalid_text.encode():
            second_saving.set()
        return save_file(project, relative, data, revision, **kwargs)

    def replace(src, dst, **kwargs):
        if dst == path.name and not first_replacing.is_set():
            first_replacing.set()
            assert allow_first.wait(10)
        elif dst == path.name:
            second_replacing.set()
        return replace_file(src, dst, **kwargs)

    def request(workspace, text):
        (entry,) = workspace.project_view()["files"]
        source = workspace.source({"id": entry["id"]})
        return {"id": source["id"], "revision": source["revision"], "text": text}

    try:
        first = request(confirmed, valid_text)
        second = request(draft, invalid_text)
        monkeypatch.setattr(ProjectFiles, "save", save)
        monkeypatch.setattr(_project_files.os, "replace", replace)
        with ThreadPoolExecutor(2) as writers:
            accepted = writers.submit(confirmed.save, first)
            try:
                assert first_replacing.wait(10)
                stale = writers.submit(draft.save, second)
                assert second_saving.wait(10)
                simultaneous = second_replacing.wait(0.5)
            finally:
                allow_first.set()
            assert accepted.result(timeout=10)["text"] == valid_text
            with pytest.raises(WorkspaceError) as error:
                stale.result(timeout=10)
            assert (error.value.code, error.value.status) == ("conflict", 409)
            assert not simultaneous
        assert path.read_text(encoding="utf-8") == valid_text
        assert path.stat().st_mode & 0o777 == 0o640
        assert list(tmp_path.iterdir()) == [path]
    finally:
        confirmed.close()
        draft.close()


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
        assert "launch_file" not in project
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


def test_directory_orders_numbers_in_names(tmp_path):
    for name in ("folder10", "folder2"):
        (tmp_path / name).mkdir()
    for name in ("line10.yaml", "line2.yaml", "line02.yaml"):
        (tmp_path / name).write_text("network: {}\n", encoding="utf-8")

    workspace = open_workspace(tmp_path)
    try:
        assert [item["name"] for item in workspace.project_view()["files"]] == [
            "folder2",
            "folder10",
            "line02.yaml",
            "line2.yaml",
            "line10.yaml",
        ]
    finally:
        workspace.close()


def test_single_file_does_not_authorize_siblings(tmp_path):
    first = tmp_path / "a.yaml"
    first.write_text("network: {}\n", encoding="utf-8")
    (tmp_path / "b.yaml").write_text("network: {}\n", encoding="utf-8")
    workspace = open_workspace(first)
    try:
        assert workspace.project_view()["location"] == str(first)
        assert workspace.project_view()["launch_file"] == {
            "name": "a.yaml",
            "kind": "model",
        }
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


def test_open_a_list_as_a_read_only_input(tmp_path):
    source = tmp_path / "links.csv"
    contents = "source,target,capacity\nA,B,10\n"
    source.write_text(contents, encoding="utf-8")
    workspace = open_workspace(source)
    try:
        project = workspace.project_view()
        assert project["launch_file"] == {"name": source.name, "kind": "input"}
        (file,) = project["files"]
        reply = workspace.source({"id": file["id"]})
        assert reply["text"] == contents
        assert reply["study"] is False
        with pytest.raises(WorkspaceError):
            workspace.save(
                {"id": file["id"], "revision": reply["revision"], "text": "a"}
            )
        assert source.read_text(encoding="utf-8") == contents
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


def test_a_file_over_the_limit_of_the_editor_opens_before_its_check(tmp_path):
    make_example("shared", tmp_path)
    path = tmp_path / "shared.yaml"
    good, more = path.read_bytes(), ("# " + "x" * 100 + "\n").encode() * 21_000
    workspace = open_workspace(tmp_path)

    def opened(text):
        path.write_bytes(text + more)
        assert path.stat().st_size > 2 * 1024 * 1024
        (entry,) = (
            one
            for one in workspace.project_view()["inventory"]
            if one["name"] == "shared.yaml"
        )
        source = workspace.source({"id": entry["id"]})
        assert (source["text"], source["size"]) == (None, path.stat().st_size)
        named = {"id": entry["id"]}
        assert workspace.input_revision(named)["revision"] == source["revision"]
        return {**named, "revision": source["revision"]}

    try:
        old = opened(good)
        checked = workspace.preview_file(old)
        assert checked["questions"]
        assert (checked["study"], checked["rows"]) == (False, 0)
        broken = opened(good + b"demands: []\n")
        with pytest.raises(WorkspaceError, match="demands"):
            workspace.preview_file(broken)
        with pytest.raises(WorkspaceError) as changed:
            workspace.preview_file(old)
        assert changed.value.code == "conflict"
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
        draft = "network: [\n"
        refused = workspace.save(
            {"id": entry["id"], "revision": saved["revision"], "text": draft}
        )
        assert refused["text"] == draft
        assert refused["revision"] != saved["revision"]
        assert (refused["validation"]["code"]) == "invalid"
        issue = refused["validation"]["issues"][0]
        assert isinstance(issue, dict)
        place = issue["places"][0]
        assert place["source"] == str(path)
        assert place["line"] > 0
        assert path.read_text(encoding="utf-8") == draft
        reopened = workspace.source({"id": entry["id"]})
        assert reopened["text"] == draft
        assert reopened["revision"] == refused["revision"]
        assert (
            workspace.save(
                {"id": reopened["id"], "revision": reopened["revision"], "text": valid}
            )["text"]
            == valid
        )
    finally:
        workspace.close()


def test_saves_a_text_while_its_check_is_running(tmp_path, monkeypatch):
    """A person can save a model whose build takes long or that NetLab refuses."""
    path, library = tmp_path / "model.yaml", tmp_path / "library.yaml"
    path.write_text("network: {}\n", encoding="utf-8")
    library.write_text("blueprints: {}\n", encoding="utf-8")
    workspace = open_workspace(tmp_path)
    checking, finish = Event(), Event()
    inspect = service.inspect

    def held(operation, *values, **options):
        assert operation != "validate", "The save asked for a build"
        if operation == "drawing":
            checking.set()
            assert finish.wait(30)
        return inspect(operation, *values, **options)

    monkeypatch.setattr(service, "inspect", held)
    try:
        ids = {one["name"]: one["id"] for one in workspace.project_view()["files"]}
        source = workspace.source({"id": ids["model.yaml"]})
        draft = {"id": source["id"], "revision": source["revision"]}
        read = {
            "id": ids["library.yaml"],
            "revision": workspace.input_revision({"id": ids["library.yaml"]})[
                "revision"
            ],
        }
        with ThreadPoolExecutor(1) as reader:
            answer = reader.submit(
                workspace.preview_drawing, {**draft, "text": source["text"], "row": 0}
            )
            try:
                assert checking.wait(10)
                refused = "network: [\n"
                saved = workspace.save({**draft, "text": refused, "check": False})
                assert path.read_text(encoding="utf-8") == refused
                assert "validation" not in saved
                with pytest.raises(WorkspaceError) as error:
                    workspace.save({**draft, "text": "network: {}\n", "check": False})
                assert (error.value.code, error.value.status) == ("conflict", 409)
                copy = {
                    "name": "copy.yaml",
                    "text": refused,
                    "new_model_prefix": workspace.project_view()["new_model_prefix"],
                }
                workspace.save({**copy, "check": False})
                assert (tmp_path / "copy.yaml").read_text(encoding="utf-8") == refused
            finally:
                finish.set()
            # The file has another version now, so the page asks again.
            with pytest.raises(WorkspaceError, match="changed"):
                answer.result(timeout=30)

        # A text that belongs to a check of other files is not written after they changed.
        library.write_text("blueprints: {}\n# later\n", encoding="utf-8")
        with pytest.raises(WorkspaceError) as error:
            workspace.save(
                {
                    "id": saved["id"],
                    "revision": saved["revision"],
                    "text": "network: {}\n",
                    "libraries": [read],
                    "check": False,
                }
            )
        assert (error.value.code, error.value.status) == ("conflict", 409)
        assert path.read_text(encoding="utf-8") == refused
        assert workspace.source({"id": saved["id"]})["revision"] == saved["revision"]
    finally:
        finish.set()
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
        draft = "invalid: [}\n"
        saved = workspace.save(
            {
                "name": "new.yaml",
                "text": draft,
                "new_model_prefix": project["new_model_prefix"],
            }
        )
        (issue,) = saved["validation"]["issues"]
        (place,) = issue["places"]
        assert place["source"] == project["new_model_prefix"] + "new.yaml"
        assert (nested / "new.yaml").read_text() == draft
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
    deadline = monotonic() + 200
    while monotonic() < deadline:
        if job["status"] in {"completed", "failed", "cancelled"}:
            return job
        job = workspace.job_snapshot(job["id"], after=job["revision"], timeout=1) or job
    pytest.fail("The example did not reach a terminal state.")


def wait_for_screen_rows(workspace, timeout):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        with workspace._changed:
            if workspace._screen_rows_active == 0:
                return
        sleep(0.01)
    pytest.fail("The workspace row queue did not drain.")


def answered(workspace, action, request):
    """Ask a screen again until its records are read."""
    ask = getattr(workspace, f"screen_{action}")
    reply = ask(request)
    while reply["progress"]["running"]:
        wait_for_screen_rows(workspace, timeout=15)
        reply = ask(request)
    return reply


def cases_of(workspace, question):
    """The worst case of a question for each row, and the requests that opened them."""
    study = answered(workspace, "study", {"selection": {"question": question}})
    table = workspace.screen_table(
        {
            "snapshot": study["snapshot"],
            "selection": study["selection"],
            "table": "cases",
            "include_axes": True,
        }
    )
    files = {item["name"]: item["id"] for item in workspace.project_view()["inventory"]}
    return {
        row["row"]: {
            "id": files[table["case_records"][ref["record_revision"]]],
            "view": "failure",
            "question": ref["question"],
            "study": ref["study_index"],
            "case": ref["case_index"],
        }
        for row in table["rows"]
        if not row["healthy"] and (ref := row["case_ref"])
    }


def test_batch_keeps_receiving_after_the_old_deadline(monkeypatch, tmp_path):
    context = MagicMock()
    receive = MagicMock()
    context.Pipe.return_value = receive, MagicMock()
    context.Process.return_value.is_alive.return_value = False
    context.Process.return_value.pid = None
    receive.poll.return_value = True
    events = [
        ("event", ("first", None, "published", "completed", "sha256", "file-sha256")),
        ("event", ("second", None, "published", "completed", "sha256", "file-sha256")),
        ("completed", None),
    ]
    receive.recv.side_effect = events
    monkeypatch.setattr(controller, "get_context", lambda start: context)
    monkeypatch.setattr(controller, "monotonic", Mock(side_effect=[0, 0, 181, 200]))
    with (
        closing(ProjectFiles(tmp_path)) as project,
        controller.run_batch(
            (Mock(), Mock()),
            {},
            None,
            30,
            tmp_path / "plan.json",
            project.identity,
            Event(),
            limits=(limits := machine.Limits(1, 6, 8, 1)),
            row_memory=1,
            memory=6,
        ) as updates,
    ):
        assert list(updates) == events
    assert context.Process.call_args.kwargs["args"][-1] == limits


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
        cancel,
        limits=machine.fixed_limits(1),
        row_memory=PROCESS_MEMORY,
        memory=PROCESS_MEMORY,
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
    assert not list(tmp_path.glob(".netlab-spool-*"))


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
def test_the_previous_answer_stays_at_its_link_after_an_attempt(
    tmp_path, monkeypatch, outcome
):
    make_example("shared", tmp_path)
    workspace = open_workspace(tmp_path / "shared.yaml")
    try:
        (entry,) = workspace.project_view()["files"]
        source = workspace.source({"id": entry["id"]})
        row = {key: source[key] for key in ("id", "revision")}
        row["questions"] = ["duct-cut"]

        @contextmanager
        def publish_initial_answer(jobs, *args, **kwargs):
            # Seed the old link with a real record and receipt in this process.
            (job,) = jobs
            published = _publish(job, _run_job(job), publication=True)
            assert published.status == "completed", published
            yield iter(
                [
                    (
                        "event",
                        (
                            published.row,
                            None,
                            "published",
                            published.status,
                            published.content_sha256,
                            published.file_sha256,
                        ),
                    ),
                    ("completed", None),
                ]
            )

        with monkeypatch.context() as setup:
            setup.setattr(service, "run_batch", publish_initial_answer)
            first = _finished(workspace, workspace.start({"model": row}))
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
                "check": False,
            }
        )
        prior_study = answered(
            workspace, "study", {"selection": {"question": "duct-cut"}}
        )
        prior_table = {k: prior_study[k] for k in ("snapshot", "selection")}
        (prior,) = cases_of(workspace, "duct-cut").values()
        assert workspace.screen_record(prior)["row"]["after"]["lost"] == 80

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
                workspace.start({"model": {**row, "revision": saved["revision"]}}),
            )
        expected_status = outcome if outcome in ("completed", "cancelled") else "failed"
        assert finished["status"] == expected_status
        (attempt,) = finished["rows"]
        assert attempt["name"] == "shared"
        published = outcome in ("published-then-failed", "completed")
        rows = workspace.project_view()["rows"]
        assert [row["id"] for row in rows] == ([attempt["id"]] if published else [])
        if published:
            (case,) = cases_of(workspace, "duct-cut").values()
            assert workspace.screen_record(case)["row"]["after"]["lost"] == 0
        # The answer before the attempt stays at its own link.
        if outcome == "worker-failed":
            with pytest.raises(WorkspaceError) as error:
                workspace.screen_table(prior_table)
            assert (error.value.code, error.value.status) == ("conflict", 409)
            artifact.write_bytes(original)
        else:
            assert workspace.screen_record(prior)["row"]["after"]["lost"] == 80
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
        return [row["name"] for row in rows]

    try:
        assert opened("plain.run.json") == ["plain"]
        assert opened("after") == ["plain"]
        assert opened("plain.run.json") == [
            "plain · plain.run.json",
            "plain · after/plain.run.json",
        ]
    finally:
        workspace.close()


def test_draft_drawing_tracks_places_and_job_provenance(tmp_path):
    make_example("shared", tmp_path)
    path = tmp_path / "shared.yaml"
    original = path.read_bytes()
    with closing(open_workspace(tmp_path)) as workspace:
        entry = next(
            item
            for item in workspace.project_view()["files"]
            if item["name"] == path.name
        )
        source = workspace.source({"id": entry["id"]})
        draft = {key: source[key] for key in ("id", "revision", "text")}

        def wire(view):
            return next(
                item
                for item in view["wires"]
                if item["identity"] == ["b", "DC1", "PoP2"]
            )

        base = wire(workspace.preview_drawing(draft))
        assert base["carriers"] == [{"address": "south-route", "circuits": None}]
        (place,) = base["fields"]["via"]["places"]
        assert place == {
            "source": str(path),
            "line": 22,
            "column": 70,
            "key_path": ["network", "links", "b", "via"],
        }
        edited = (
            draft["text"]
            .replace("south-via: south-route", "south-via: bypass")
            .replace("link-capacity: 100", "link-capacity: 90")
        )
        request = {**draft, "text": edited}
        accepted = wire(workspace.preview_drawing(request))
        assert accepted["carriers"] == [{"address": "bypass", "circuits": None}]
        assert [side["capacity"]["exact"] for side in accepted["directions"]] == [
            "90/1",
            "90/1",
        ]
        with pytest.raises(WorkspaceError) as error:
            workspace.preview_drawing({**request, "text": edited + "invalid: [}\n"})
        assert error.value.code == "invalid"
        assert any(
            place["source"] == str(path)
            and (place["line"], place["column"]) == (35, 11)
            for issue in error.value.issues
            for place in issue["places"]
        )
        assert path.read_bytes() == original
        assert workspace.project_view()["job"] is None

        saved = workspace.save(request)
        assert saved["sha256"] == f"sha256:{sha256(edited.encode()).hexdigest()}"
        with pytest.raises(WorkspaceError) as error:
            workspace.preview_drawing(request)
        assert error.value.code == "conflict"
        row = {key: saved[key] for key in ("id", "revision")}
        finished = _finished(
            workspace, workspace.start({"model": {**row, "questions": ["duct-cut"]}})
        )
        assert finished["status"] == "completed", finished["reason"]
        record = netlab.read_run(Path(finished["location"]) / "1.run.json").provenance
        assert list(record["input_files"]) == [
            {"kind": "model", "path": str(path), "sha256": saved["sha256"]}
        ]
        prepared = build_model(read_document(edited, name=str(path)))
        assert view_digest(prepared) == record["model"]["view_digest"]


def test_a_draft_is_drawn_before_and_after_it_has_a_file(tmp_path):
    text = """units: {time: ms}
network:
  nodes: {a: {spf: 1}, b: {}}
  links: {ab: {ends: [a, b], capacity: 10}}
"""
    broken, good = (
        text,
        text.replace("{spf: 1}", "{detection_time: 3}")
        + (
            "domains: {net: {nodes: '**', forwarding: {routing: shortest_paths, admission: none}}}\n"
            "failures: {any-link: {links: '**', any: 1}}\n"
            "questions: {lost: {type: max_flow, source: a, destination: b}}\n"
        ),
    )
    workspace = open_workspace(tmp_path)
    try:
        with pytest.raises(WorkspaceError) as error:
            workspace.preview_drawing({"text": broken})
        assert error.value.issues[0]["places"][0]["line"] == 3
        assert not list(tmp_path.iterdir())

        fresh = workspace.preview_drawing({"text": good})
        prefix = workspace.project_view()["new_model_prefix"]
        saved = workspace.save(
            {"name": "net.yaml", "text": good, "new_model_prefix": prefix}
        )
        draft = {key: saved[key] for key in ("id", "revision")}
        view = workspace.preview_drawing({**draft, "text": good})
        assert [node["address"] for node in view["nodes"]] == ["a", "b"]
        assert view["source"] == str(tmp_path / "net.yaml")
        assert (view["rows"], view["row"]) == (None, 0)
        assert view["failures"] == ["any-link"]
        assert view["questions"] == [{"name": "lost", "type": "max_flow"}]
        (domain,) = view["domains"]
        assert (domain["nodes"], domain["admission"]) == (["a", "b"], "none")
        noticed = view["times"]["detection_time"]
        path = ["network", "nodes", "a", "detection_time"]
        (stated,) = noticed["stated"]
        assert (stated["value"], stated["count"]) == (3, 1)
        assert stated["places"] == [{"source": view["source"], "key_path": path}]
        assert noticed["without"] == ["b"]
        assert fresh["wires"][0]["identity"] == view["wires"][0]["identity"]

        (tmp_path / "net.yaml").write_text(text)
        with pytest.raises(WorkspaceError) as error:
            workspace.preview_drawing({**draft, "text": good})
        assert error.value.status == 409
    finally:
        workspace.close()


def test_a_drawing_tells_which_resolution_the_model_states(tmp_path):
    network = "network: {nodes: {a: {}}}\n"
    with closing(open_workspace(tmp_path)) as workspace:
        for units, stated in (
            ("", None),
            ("units: {resolution: 0.5}\n", "0.5"),
        ):
            view = workspace.preview_drawing({"text": units + network})
            assert view["units"]["resolution"] == {"stated": stated}


def test_a_drawing_stops_after_the_chosen_step(tmp_path):
    text = (
        "physical: {A: {attrs.kind: metro}, B: {attrs.kind: metro}}\n"
        "recipe:\n"
        "  - sites: {pops: 1, dc_at: [A]}\n"
        "  - sites: {pops: nothing, dc_at: []}\n"
        "  - add: {domains: {net: {nodes: '**', forwarding: {routing: open_r}}}}\n"
    )
    workspace = open_workspace(tmp_path)
    try:
        start = workspace.preview_drawing({"text": text, "upto": 0})
        sites = workspace.preview_drawing({"text": text, "upto": 1})
        assert (len(start["nodes"]), sites["domains"]) == (0, [])
        assert {node["address"] for node in sites["nodes"]} >= {"A/pop[1]", "A/dc"}
        for upto in (None, 2):
            asked = {"text": text} if upto is None else {"text": text, "upto": upto}
            with pytest.raises(WorkspaceError, match="pops"):
                workspace.preview_drawing(asked)
        with pytest.raises(WorkspaceError):
            workspace.preview_drawing({"text": text, "upto": -1})
    finally:
        workspace.close()


def test_a_drawing_lists_the_rows_with_their_coordinates(tmp_path):
    text = (
        "network: {nodes: {A: {}, B: {}}, links: {ab: {ends: [A, B], capacity: $c}}}\n"
        "study: {vars: {c: [1, 2], design: {small: {}, large: {}}}}\n"
    )
    workspace = open_workspace(tmp_path)
    try:
        view = workspace.preview_drawing({"text": text, "row": 3})
        assert [row["coordinates"] for row in view["rows"]] == [
            {"c": 1, "design": "small"},
            {"c": 1, "design": "large"},
            {"c": 2, "design": "small"},
            {"c": 2, "design": "large"},
        ]
        assert view["row"] == 3
        shorter = text.replace("[1, 2]", "[1]")
        with pytest.raises(WorkspaceError, match="no such row") as missing:
            workspace.preview_drawing({"text": shorter, "row": 3})
        assert missing.value.code == "row_not_found"
        edited = workspace.preview_drawing({"text": shorter, "row": 0})
        assert edited["row"] == 0
        assert len(edited["rows"]) == 2
        with pytest.raises(WorkspaceError, match="no such row"):
            workspace.preview_row({"text": text, "row": 4})
        assert workspace.preview_row({"text": text, "row": 1}) == {
            "study": True,
            "warnings": [],
            "fabric_optics": {"pairs": {}, "components": {}},
        }
        made = (
            "physical: {A: {attrs.kind: metro}}\n"
            "recipe:\n"
            "  - add: {network: {nodes: {prefix: {}}}}\n"
            "  - sites: {pops: $pops, dc_at: []}\n"
            "study: {vars: {pops: [1, nothing]}}\n"
        )
        assert workspace.preview_drawing({"text": made})["rows"]
        assert workspace.preview_row({"text": made, "row": 0})
        assert workspace.preview_drawing({"text": made, "row": 1, "upto": 1})["nodes"]
        with pytest.raises(WorkspaceError, match="pops") as refused:
            workspace.preview_row({"text": made, "row": 1})
        assert refused.value.issues
    finally:
        workspace.close()


ROW_REPORT = """\
network: {nodes: {A: {}, B: {}}, links: {ab: {ends: [A, B], capacity: 100}}}
domains: {net: {nodes: '**', forwarding: {routing: shortest_paths}}}
demands: {flow: {source: A, destination: B, rate: 10}}
failures:
  near: {modes: [{weight: 1, failures: [{links: ab}]}]}
  far: {modes: [{weight: 1, failures: [{nodes: B}]}]}
questions:
  delivery: {type: placement, demands: flow, failures: $events, iterations: 3, seed: 1}
study:
  vars: {design: {Near: {events: near}, Far: {events: far}}}
"""
ROW_BINDING = """\
  metrics: [bac]
  bw_levels: [0.95]
  placement: delivery
  failure_study: near
"""


def test_a_full_drawing_offers_its_own_metric_bindings_and_checks_other_rows(tmp_path):
    workspace = open_workspace(tmp_path)
    try:
        defaults = workspace.preview_drawing({"text": ROW_REPORT})
        assert defaults["report_issues"] == []
        assert ["delivery", "near"] in defaults["metric_choices"]["bac"]["defaults"]
        assert ["delivery", "far"] not in defaults["metric_choices"]["bac"]["choices"]
        with pytest.raises(WorkspaceError, match="true or false"):
            workspace.preview_row({"text": ROW_REPORT, "row": 0, "metric_choices": 1})
        draft = {"text": ROW_REPORT + ROW_BINDING, "row": 1}
        partial = workspace.preview_drawing({**draft, "upto": 0})
        assert "metric_choices" not in partial and "report_issues" not in partial
        drawing = workspace.preview_drawing(draft)
        assert drawing["nodes"]
        (issue,) = drawing["report_issues"]
        assert "near" in issue["message"]
        assert issue["places"][0]["key_path"] == ["study", "failure_study"]
        assert issue["places"][0]["line"] > 0
        assert ["delivery", "far"] in drawing["metric_choices"]["bac"]["choices"]
        full = workspace.preview_row({**draft, "metric_choices": True})
        assert full["report_issues"] == drawing["report_issues"]
        assert full["metric_choices"] == drawing["metric_choices"]
        with pytest.raises(WorkspaceError, match="near") as rejected:
            workspace.preview_row(draft)
        assert rejected.value.issues[0]["places"] == issue["places"]
    finally:
        workspace.close()


def test_a_row_checks_inferred_report_bindings_against_the_study(tmp_path):
    text = (ROW_REPORT + ROW_BINDING).replace("  failure_study: near\n", "")
    source = tmp_path / "inferred.yaml"
    source.write_text(text)
    dependency = tmp_path / "links.csv"
    dependency.write_text("A,B,100\n")
    workspace = open_workspace(tmp_path)
    try:
        entries = {item["name"]: item for item in workspace.project_view()["files"]}
        entry = entries[source.name]
        input_id = entries[dependency.name]["id"]

        def inputs():
            return [
                {
                    "id": input_id,
                    "revision": workspace.input_revision({"id": input_id})["revision"],
                }
            ]

        revision = workspace.source({"id": entry["id"]})["revision"]
        draft = {"id": entry["id"], "revision": revision, "text": text}
        later = workspace.preview_drawing({**draft, "row": 1})
        assert later["report_issues"] == []
        assert "report_mismatch" not in later and "_report_selection" not in later
        earlier = workspace.preview_row(draft)
        assert earlier["report_mismatch"]["row"] == 1
        issue = earlier["report_mismatch"]["issue"]
        assert "_report_selection" not in earlier
        assert issue["rule"] == "study-report-selection"
        assert (
            "one failure study name" in issue["message"] and "vars" in issue["message"]
        )
        assert issue["places"][0]["key_path"] == ["study", "vars", "design", "Far"]
        assert issue["places"][0]["line"] == 10
        (drawn,) = workspace.preview_drawing({**draft, "row": 1})["report_issues"]
        assert {key: drawn[key] for key in issue} == issue

        changed = {**draft, "text": text + "\n# Different draft\n"}
        assert "report_mismatch" not in workspace.preview_row({**changed, "row": 1})
        assert workspace.preview_drawing(changed)["report_mismatch"]["issue"] == issue
        with_input = {**draft, "inputs": inputs()}
        assert workspace.preview_drawing(with_input)["report_issues"] == []
        assert (
            workspace.preview_row({**with_input, "row": 1})["report_mismatch"]["row"]
            == 1
        )
        dependency.write_text("A,B,200\n")
        changed_input = {**with_input, "inputs": inputs(), "row": 1}
        assert "report_mismatch" not in workspace.preview_row(changed_input)
        unnamed = {"text": text, "inputs": inputs()}
        # A new draft has its own source path and gets the same checks.
        assert "report_mismatch" not in workspace.preview_row({**unnamed, "row": 1})
        assert workspace.preview_drawing(unnamed)["report_mismatch"]["row"] == 1

        output = tmp_path / "output"
        output.mkdir()
        study = read_study_file(source, output_dir=output)
        jobs = list(study.jobs)
        events = []
        with pytest.raises(
            Refused, match="different questions or failure studies"
        ) as start:
            netlab.run_jobs(
                jobs, report=study.settings, processes=1, on_event=events.append
            )
        started_solves = [
            event.row
            for event in events
            if event.kind == "started" and event.stage == "solve"
        ]
        assert started_solves == [jobs[0].row]
        (failure,) = start.value.refusals
        assert failure.message == issue["message"]
        assert list(failure.places[0].key_path) == issue["places"][0]["key_path"]
        assert failure.places[0].line == issue["places"][0]["line"]

        repaired = (
            text.replace("failures: $events", "failures: near")
            .replace("failures: [{links: ab}]", "failures: [$outage]")
            .replace("{events: near}", "{outage: {links: ab}}")
            .replace("{events: far}", "{outage: {nodes: B}}")
        )
        assert (
            workspace.preview_drawing({**draft, "text": repaired, "row": 1})[
                "report_issues"
            ]
            == []
        )
        source.write_text(repaired)
        fixed_output = tmp_path / "fixed"
        fixed_output.mkdir()
        fixed = read_study_file(source, output_dir=fixed_output)
        result = netlab.run_jobs(fixed.jobs, report=fixed.settings, processes=1)
        assert [row.status for row in result.values()] == ["completed", "completed"]
    finally:
        workspace.close()


def test_a_save_waits_for_the_run_that_still_reads_its_files(tmp_path):
    rows = ", ".join(str(10 + one) for one in range(12))
    text = (
        "network: {nodes: {A: {}, B: {}}, "
        "links: {ab: {ends: [A, B], capacity: $cap}}}\n"
        "domains: {net: {nodes: '**', "
        "forwarding: {routing: shortest_paths, admission: none}}}\n"
        "demands: {d: {source: A, destination: B, rate: 5}}\n"
        "questions: {q: {type: placement, demands: d}}\n"
        f"study: {{vars: {{cap: [{rows}]}}}}\n"
    )
    path = tmp_path / "m.yaml"
    path.write_text(text)
    workspace = open_workspace(tmp_path)
    try:
        (file,) = workspace.project_view()["files"]
        source = workspace.source({"id": file["id"]})
        named = {"id": file["id"], "revision": source["revision"]}
        job = workspace.start({"study": named})
        with pytest.raises(WorkspaceError, match="still reads its files") as refused:
            workspace.save({**named, "text": text + "# later\n", "check": False})
        assert (refused.value.code, refused.value.status) == ("running", 409)
        assert path.read_text() == text
        workspace.cancel(job["id"])
        while workspace.job_snapshot(job["id"])["status"] not in (
            "cancelled",
            "completed",
            "failed",
        ):
            sleep(0.05)
        workspace.save({**named, "text": text + "# later\n", "check": False})
        assert path.read_text().endswith("# later\n")
    finally:
        workspace.close()


@pytest.mark.parametrize("ask", ["draw", "save"])
def test_a_row_in_the_background_gives_way_to_a_question(tmp_path, ask):
    workspace = open_workspace(tmp_path)
    started, stopped = Event(), []

    def background():
        with workspace._reading(background=True) as stop:
            started.set()
            stopped.append(stop.wait(20))

    thread = Thread(target=background)
    try:
        thread.start()
        assert started.wait(5)
        with pytest.raises(WorkspaceError) as refused:
            workspace.preview_row({"text": "network: {nodes: {A: {}}}\n", "row": 0})
        assert refused.value.code == "busy"
        assert not stopped
        text = "network: {nodes: {A: {}}}\n"
        if ask == "draw":
            assert workspace.preview_drawing({"text": text})["nodes"]
        else:
            prefix = workspace.project_view()["new_model_prefix"]
            body = {"name": "new.yaml", "text": text, "new_model_prefix": prefix}
            assert workspace.save(body)["text"] == text
        assert stopped == [True]
    finally:
        thread.join(20)
        workspace.close()


def test_a_drawing_has_the_warnings_of_its_model(tmp_path):
    text = "components: {R: {power: 100, power_max: 50}}\nnetwork: {nodes: {A: {}}}\n"
    workspace = open_workspace(tmp_path)
    try:
        view = workspace.preview_drawing({"text": text})
        (warning,) = view["warnings"]
        assert warning["message"] == (
            "Component 'R' has typical power 100 W above maximum 50 W"
        )
        assert warning["place"]["source"] == view["source"]
        assert (warning["place"]["line"], warning["place"]["key_path"][-1]) == (
            1,
            "power_max",
        )
    finally:
        workspace.close()


def test_a_drawing_does_not_guess_that_a_platform_was_not_meant(tmp_path):
    text = (
        "components:\n"
        "  Core: {capex: 90, attrs: {capacity: 200, ports: 4}}\n"
        "  SpineRouter: {capex: 10, attrs: {capacity: 200, ports: 4}}\n"
        "network:\n"
        "  nodes:\n"
        "    A: {hardware: {component: Core}, attrs.role: spine}\n"
        "    B: {hardware: {component: Core}, attrs.role: spine}\n"
        "  links: {ab: {ends: [A, B], capacity: 100}}\n"
    )
    workspace = open_workspace(tmp_path)
    try:
        assert workspace.preview_drawing({"text": text})["warnings"] == []
    finally:
        workspace.close()


def test_a_drawing_warns_of_a_cable_shorter_than_the_way_between_its_ends(tmp_path):
    text = (
        "physical:\n"
        "  a: {attrs: {lat: 40, lon: -100}}\n"
        "  b: {attrs: {lat: 40, lon: -94}}\n"
        "  cable: {ends: [a, b], length: 1}\n"
        "network: {nodes: {A: {location: /a}, B: {location: /b}}}\n"
    )
    workspace = open_workspace(tmp_path)
    try:
        view = workspace.preview_drawing({"text": text})
        (warning,) = view["warnings"]
        assert warning["message"].startswith("cable: length 1 km, but its ends are 51")
        assert warning["place"]["source"] == view["source"]
        assert warning["place"]["line"] == 4
    finally:
        workspace.close()


def test_routes_over_cables_are_found_before_a_model_has_a_file(tmp_path):
    text = (
        "physical:\n"
        "  a: {}\n  b: {}\n  c: {}\n"
        "  ab: {ends: [a, b], length: 5}\n"
        "  bc: {ends: [b, c], length: 7}\n"
        "network: {nodes: {A: {location: /a}, C: {location: /c}}}\n"
    )
    workspace = open_workspace(tmp_path)
    try:
        pair = {"source": "a", "destination": "c"}
        (route,) = workspace.preview_cable_routes({"text": text, **pair})["routes"]
        assert (route["cables"], route["through"]) == (["ab", "bc"], ["b"])
        assert route["length"]["approx"] == 12
        with pytest.raises(WorkspaceError):
            workspace.preview_cable_routes({"text": text, "source": "a"})
    finally:
        workspace.close()


def test_a_draft_lists_what_it_changes_in_its_file(tmp_path):
    saved = (
        "network: {nodes: {A: {}, B: {}}, links: {ab: {ends: [A, B], capacity: $c}}}\n"
        "study: {vars: {c: [1, 2]}}\n"
    )
    (tmp_path / "pair.yaml").write_text(saved)
    workspace = open_workspace(tmp_path)
    try:
        (file,) = workspace.project_view()["files"]
        source = workspace.source({"id": file["id"]})

        def changes(text, row):
            return workspace.preview_changes(
                {
                    "id": file["id"],
                    "revision": source["revision"],
                    "text": text,
                    "before": saved,
                    "row": row,
                }
            )

        assert changes(saved, 1) == {"total": 0, "counts": {}, "changes": []}
        text = saved.replace("B: {}", "B: {}, C: {}").replace(
            "capacity:", "delay: 5, capacity:"
        )
        found = changes(text, 1)
        assert found["total"] == len(found["changes"]) == 2
        assert {
            (one["status"], one["kind"], one["address"]) for one in found["changes"]
        } == {
            ("added", "nodes", "C"),
            ("changed", "links", "ab"),
        }
        assert [
            one["after"] for one in found["changes"] if one["field"] == "delay"
        ] == [5]
        assert changes(saved.replace("[1, 2]", "[1, 2, 3]"), 2)["total"] is None
        with pytest.raises(WorkspaceError):
            changes("network: 1", 0)
    finally:
        workspace.close()


def _drawn_from(view):
    """Name the files that the objects of a drawing come from."""
    items = [*view["physical"], *view["nodes"], *view["wires"]]
    fields = [field for item in items for field in item["fields"].values()]
    return {place["source"] for field in fields for place in field["places"]}


def test_a_draft_of_a_study_is_drawn_with_the_files_that_it_names(tmp_path):
    (tmp_path / "links.csv").write_text("a,b,10\n")
    (tmp_path / "study.yaml").write_text("""network:
  nodes: {a: {}, b: {}}
  links: {ab: {ends: [a, b], capacity: $capacity}}
study: {vars: {capacity: [10, 20]}}
""")
    workspace = open_workspace(tmp_path)
    try:
        files = {one["name"]: one for one in workspace.project_view()["files"]}
        source = workspace.source({"id": files["study.yaml"]["id"]})
        draft = {key: source[key] for key in ("id", "revision", "text")}
        granted = workspace.input_revision({"id": files["links.csv"]["id"]})
        capacities = []
        for row in (0, 1):
            request = {**draft, "row": row, "inputs": [granted]}
            view = workspace.preview_drawing(request)
            assert (view["row"], len(view["rows"])) == (row, 2)
            # A row of a study is built from its values, which are in no file.
            assert _drawn_from(view) == {view["source"]} == {"<records#1>"}
            side = view["wires"][0]["directions"][0]
            capacities.append(side["capacity"]["approx"])
        assert capacities == [10, 20]
        with pytest.raises(WorkspaceError):
            workspace.preview_drawing({**draft, "row": 2})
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
        reflected = []
        for given in (
            grants,
            {role: selection[::-1] for role, selection in grants.items()},
        ):
            view = workspace.preview_drawing({**draft, **given})
            assert view["source"] == str(path)
            assert _drawn_from(view) == {str(path), str(library)}
            wire = next(
                item
                for item in view["wires"]
                if item["identity"] == ["b", "DC1", "PoP2"]
            )
            assert wire["fields"]["via"]["places"][0]["source"] == str(path)
            assert wire["fields"]["capacity"]["places"][0]["source"] == str(library)
            reflected.append(view)
        assert reflected[0] == reflected[1]
        assert "netlab-input-" not in dumps(reflected[0])
        with pytest.raises(WorkspaceError) as error:
            workspace.preview_drawing(
                {**draft, **grants, "results": [grants["libraries"][1]]}
            )
        assert error.value.code == "invalid"

        finished = _finished(
            workspace,
            workspace.start(
                {"model": {**source_key, **grants, "questions": ["duct-cut"]}}
            ),
        )
        assert finished["status"] == "completed"
        recorded = netlab.read_run(Path(finished["location"]) / "1.run.json").provenance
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
            if operation == "drawing":
                geography.write_bytes(original.replace(b"length: 100", b"length: 120"))
            return inspect(operation, *args, **kwargs)

        with monkeypatch.context() as change:
            change.setattr(service, "inspect", substitute_after_grant)
            with pytest.raises(WorkspaceError) as error:
                workspace.preview_drawing(request)
        assert (error.value.code, error.value.status) == ("invalid", 400)
        assert any(issue["rule"] == "input-changed" for issue in error.value.issues)
        geography.write_bytes(original)

        accepted = workspace.preview_drawing(request)
        assert [node["address"] for node in accepted["nodes"]] == ["a", "b"]
        finished = _finished(
            workspace, workspace.start({"study": {**source_key, "inputs": selected}})
        )
        assert finished["status"] == "completed"
        run = netlab.read_run(Path(finished["location"]) / "1.run.json")
        recorded = run.provenance
        assert list(recorded["input_files"]) == [
            {
                "kind": "study",
                "path": str(recipe),
                "sha256": f"sha256:{sha256(recipe.read_bytes()).hexdigest()}",
            },
        ]
        assert list(run.build["input_files"]) == [
            {
                "kind": "step",
                "path": str(geography),
                "sha256": f"sha256:{sha256(original).hexdigest()}",
                "written_path": geography.name,
                "step": 0,
                "parameter": "file",
            },
        ]
    finally:
        workspace.close()


def test_timed_model_preserves_fractional_capture_and_delivery(tmp_path):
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
        capture = {
            "delivery": True,
            "tables_at": [{"type": "fraction", "value": "1/2"}],
        }
        for file_name, loss in ((source.name, Fraction(4)), ("one.yaml", Fraction(2))):
            selected = workspace.source({"id": files[file_name]})
            request = {
                "id": selected["id"],
                "revision": selected["revision"],
                "questions": ["/timed"],
                "settings": {"time_outputs": capture},
            }
            finished = _finished(workspace, workspace.start({"model": request}))
            assert finished["status"] == "completed", finished["reason"]
            record = Path(finished["location"]) / "1.run.json"
            outcome = netlab.read_run(record)["timed"]
            timeline = netlab.views.timeline_view(outcome, 0, 0)
            assert Fraction(timeline["lost"]["exact"]) == loss
            assert timeline["delivery"]["status"] == "observed"
            assert [
                entry["instant"]["exact"] for entry in timeline["tables_at"]["value"]
            ] == ["1/2"]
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
            workspace.preview_drawing({**body, "inputs": [step["id"]]})
        dependency.write_text("a,c\n", encoding="utf-8")
        for action in (workspace.preview_drawing, workspace.save):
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
                    "model": {
                        "id": model["id"],
                        "revision": source["revision"],
                        "inputs": [selected],
                    },
                }
            )
        assert error.value.code == "conflict"
        assert error.value.issues[0]["rule"] == "input-changed"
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
            node["address"] for node in workspace.preview_drawing(request)["nodes"]
        ] == ["draft"]
        dependency.write_text("# Changed\n{}\n", encoding="utf-8")
        expected = [
            {
                "rule": "input-changed",
                "message": f"The file 'parts/dependency.yaml' changed in {selection_message}",
            }
        ]
        for operation in (workspace.preview_drawing, workspace.save):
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
            for operation in (workspace.preview_drawing, workspace.save):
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
            node["address"] for node in workspace.preview_drawing(fresh)["nodes"]
        ] == ["draft"]
        assert model.read_text() == source["text"]
        model.write_text("# Changed\nnetwork: {}\n", encoding="utf-8")
        for operation in (workspace.preview_drawing, workspace.save):
            with pytest.raises(WorkspaceError) as error:
                operation(fresh)
            assert (error.value.code, error.value.status) == ("conflict", 409)
            assert error.value.issues == []
    finally:
        workspace.close()


@pytest.mark.parametrize(
    "invalid",
    [
        {"settings": {"outputs": {"loads": 1}}},
        {"settings": {"time_outputs": {"delivery": 1, "tables_at": []}}},
    ],
)
def test_bad_model_settings_do_not_stop_the_next_launch(tmp_path, invalid):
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
        model = {**selection, "questions": ["/duct-cut"]}
        request = {"selection": {"question": "duct-cut"}}
        finished = _finished(
            workspace, workspace.start({"model": {**model, **invalid}})
        )
        assert finished["status"] == "completed", finished["reason"]
        (row,) = workspace.project_view()["rows"]
        assert (row["name"], row["status"]) == ("shared", "refused")
        (refused,) = answered(workspace, "study", request)["variants"]
        assert refused["key"] == "shared" and refused["issues"]
        finished = _finished(workspace, workspace.start({"model": model}))
        assert finished["status"] == "completed", finished["reason"]
        (valid,) = answered(workspace, "study", request)["variants"]
        assert (valid["key"], valid["issues"]) == ("shared", [])
        case = cases_of(workspace, "duct-cut")["shared"]
        assert workspace.screen_record(case)["row"]["after"]["lost"] == 80
    finally:
        workspace.close()


@pytest.mark.parametrize(
    "invalid",
    [
        {"timeout": 0},
        {"timeout": None},
        {"timeout": 61},
        {"timeout": float("inf")},
        {"build_timeout": 61},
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
def test_invalid_request_does_not_dispatch_a_model(tmp_path, monkeypatch, invalid):
    (tmp_path / "model.yaml").write_text("network: {}\n", encoding="utf-8")
    workspace = open_workspace(tmp_path)
    try:
        view = workspace.project_view()
        assert view["limits"] == {
            "solve_seconds": 60,
            "build_seconds": 60,
            "longest_build_seconds": 600,
            "rows_at_once": None,
            "row_memory_bytes": 3 * 1024**3,
            "folder_depth": _project_files.MAX_DEPTH,
            "editor_bytes": _project_files.MAX_SOURCE,
        }
        (entry,) = view["files"]
        source = workspace.source({"id": entry["id"]})
        selection = {key: source[key] for key in ("id", "revision")}
        with pytest.raises(WorkspaceError) as error:
            workspace.start({"model": {**selection, **invalid}})
        if invalid == {"timeout": 61}:
            assert "at most 60 seconds" in error.value.message
        assert workspace.project_view()["job"] is None
        assert list(tmp_path.iterdir()) == [tmp_path / "model.yaml"]
    finally:
        workspace.close()


def test_workspace_explicit_row_memory(tmp_path):
    with closing(open_workspace(tmp_path, row_memory_mib=1536)) as workspace:
        assert workspace.project_view()["limits"]["row_memory_bytes"] == 1536 * 1024**2
    with pytest.raises(WorkspaceError, match="positive whole number of MiB"):
        open_workspace(tmp_path, row_memory_mib=0)


@pytest.mark.parametrize(
    ("initial", "available", "parallel", "count", "census", "explicit", "expected"),
    [
        (2, 8, 1, 2, False, None, 3),
        (2, 2, 1, 2, False, None, 3),
        (3, 3, 6, 6, False, None, 3),
        (20, 14, 1, 2, False, None, 4.5),
        (8, 4.5, 1, 2, False, None, 3),
        (12, 12, 4, 1, False, None, 3.5),
        (20, 20, 4, 1, False, None, 7.5),
        (20, 20, 4, 2, False, None, 3.75),
        (12, 12, 2, 2, True, None, 12),
        (20, 20, 1, 1, True, None, 12),
        (8, 8, 2, 2, False, 4, None),
        (11, 11, 2, 2, False, 3, 3),
        (101, 101, None, 4, False, None, 12),
        (20, 20, None, 4, False, None, 7.5),
        (11, 11, None, 2, False, 4, 4),
    ],
)
def test_run_uses_current_memory_and_actual_row_count(
    tmp_path,
    monkeypatch,
    initial,
    available,
    parallel,
    count,
    census,
    explicit,
    expected,
):
    gib = 1024**3
    memory = initial
    monkeypatch.setattr(machine.sys, "platform", "darwin")
    monkeypatch.setattr(machine, "_mac_memory_available", lambda: int(memory * gib))
    monkeypatch.setattr(machine, "available_processors", lambda: 8)
    launched = []

    @contextmanager
    def run_batch(*args, row_memory, memory, limits, **kwargs):
        launched.append(row_memory)
        assert row_memory * limits.first <= memory
        if parallel is None:
            assert memory <= (available - 5) * gib
        yield iter([("completed", None)])

    monkeypatch.setattr(service, "run_batch", run_batch)
    jobs = tuple(
        netlab.ModelJob(str(index), {}, tmp_path / "output.json")
        for index in range(count)
    )
    with closing(
        open_workspace(
            tmp_path,
            rows_at_once=parallel,
            row_memory_mib=None if explicit is None else explicit * 1024,
        )
    ) as workspace:
        memory = available
        # Beside the reserve of 2 GiB, three readers may still take 3 GiB.
        workspace._screen_rows_active = 3
        workspace._screen_rows_memory = 3 * gib
        if expected is None:
            with pytest.raises(
                WorkspaceError, match=r"4 GiB per row \(8 GiB total\)"
            ) as error:
                workspace._launch(jobs, {}, None, 60, census=census)
            assert error.value.status == 413
            assert not launched
        else:
            finished = _finished(
                workspace, workspace._launch(jobs, {}, None, 60, census=census)
            )
            assert finished["status"] == "completed", finished["reason"]
            assert launched == [expected * gib]
            assert (
                workspace.project_view()["limits"]["row_memory_bytes"] == expected * gib
            )


@pytest.mark.parametrize(
    ("free_gib", "limit_mib"),
    [(10, 4500), (6, 4096), (3, 3072)],
)
def test_large_tables_summary_starts_beside_an_open_record(
    tmp_path, monkeypatch, free_gib, limit_mib
):
    mib = 1024**2
    monkeypatch.setattr(machine.sys, "platform", "darwin")
    monkeypatch.setattr(machine, "_mac_memory_available", lambda: free_gib * 1024 * mib)
    inspect = Mock(return_value={"revision": "checked"})
    monkeypatch.setattr(service, "inspect", inspect)
    with closing(open_workspace(tmp_path)) as workspace:
        reader = Mock()
        reader.memory_in_use.return_value = 4 * 1024 * mib
        project = workspace._project
        artifact = _project_files.Artifact(
            project.path,
            project.identity,
            ("large.run.json",),
            project.identity,
            (0, 0, 300 * mib, 0, 0),
        )
        key = (project, artifact)
        session = service._RunSession(reader, {}, "opened", 6 * 1024 * mib)
        workspace._run_sessions[key] = session
        assert workspace._run_reader_memory(artifact.stamp[2]) == limit_mib * mib
        assert workspace._run_reader_memory(8 * mib) == 3072 * mib
        assert workspace._screen_summary(artifact, None, None, {}) == {
            "revision": "checked"
        }
        assert inspect.call_args.kwargs["memory"] == limit_mib * mib
        assert workspace._run_sessions[key] is session
        reader.close.assert_not_called()


@pytest.mark.parametrize("kind", ["model", "study"])
def test_run_closes_open_record_reader(tmp_path, kind):
    make_example("shared", tmp_path)
    source = "shared.yaml"
    if kind == "study":
        source = "study.yaml"
        write_study_without_steps(tmp_path / source)
    record = tmp_path / "previous.run.json"
    netlab.run_jobs(
        [
            netlab.ModelJob(
                "previous",
                tmp_path / "rerouted.yaml",
                record,
                names="duct-cut",
                workers=1,
            )
        ]
    )
    with closing(open_workspace(tmp_path)) as workspace:
        files = {item["name"]: item["id"] for item in workspace.project_view()["files"]}
        selected = workspace.input_revision({"id": files[source]})
        assert (
            workspace.screen_record({"id": files[record.name], "view": "failures"})[
                "source"
            ]["name"]
            == "rerouted.yaml"
        )
        assert workspace._run_sessions
        started = workspace.start({kind: selected})
        assert not workspace._run_sessions
        finished = _finished(workspace, started)
        assert finished["status"] == "completed", finished["reason"]


def test_a_record_replaced_before_it_is_shown_gives_no_answer(tmp_path, monkeypatch):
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
    def execute_on_test_thread(*args, cancel, memory, **kwargs):
        messages = []
        pipe = Mock()
        pipe.send.side_effect = messages.append
        stop = Mock()
        stop.poll.side_effect = lambda timeout=0.0: cancel.wait(timeout)
        controller._execute(pipe, stop, *args, staging=str(tmp_path), **kwargs)
        yield iter(messages)

    monkeypatch.setattr(netlab, "run_jobs", replace_before_display)
    monkeypatch.setattr(controller, "enter_worker", lambda memory: None)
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
            "questions": ["/duct-cut"],
        }
        finished = _finished(workspace, workspace.start({"model": request}))
        assert finished["status"] == "completed", finished["reason"]
        (row,) = workspace.project_view()["rows"]
        assert row["content_sha256"] != replacement_run.content_sha256
        # The screens read what the batch published, never what replaced it.
        request = {"selection": {"question": "duct-cut"}}
        study = answered(workspace, "study", request)
        (variant,) = study["variants"]
        assert variant["status"] == "unavailable"
        assert "Records changed" in variant["issues"][0]["message"]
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
    finally:
        workspace.close()


def test_job_control_does_not_wait_for_project_io(tmp_path):
    workspace = open_workspace(tmp_path)
    try:
        job = service._Job({}, str(tmp_path))
        workspace._job = job
        with ThreadPoolExecutor(max_workers=1) as control:
            with workspace._changed:
                snapshot = control.submit(workspace.job_snapshot, job.id).result(25)
                assert snapshot is not None
                assert snapshot["status"] == "running"
                assert (
                    control.submit(workspace.cancel, job.id).result(25)["status"]
                    == "cancelling"
                )
        assert job.stop.is_set()
    finally:
        workspace.close()


@pytest.mark.parametrize(
    ("example", "source", "question", "expected"),
    [
        # Each event has its loss during and after convergence and its convergence
        # time. None stands for a network that converges without delay.
        ("timed", "timed_outage.yaml", "timed", [(None, 1, None), (None, 0, None)]),
        ("maintenance", "gated_upgrade.yaml", "timed", [(None, 0, None)] * 4),
        (
            "static-timed-cut",
            "static-timed-cut.yaml",
            "duct-timeline",
            [(1, 1, Fraction(1, 4)), (1, 0, Fraction(3, 20))],
        ),
    ],
)
def test_an_opened_example_shows_what_run_shows(
    tmp_path, monkeypatch, example, source, question, expected
):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    project = tmp_path / "project"
    project.mkdir()
    workspace = open_workspace(project)

    def file(name):
        return next(
            item for item in workspace.project_view()["files"] if item["name"] == name
        )

    def shown(job):
        finished = _finished(workspace, job)
        assert finished["status"] == "completed", finished["reason"]
        record = Path(finished["location"]) / "1.run.json"
        workspace.open_file({"id": file(record.parent.name)["id"]})
        view = workspace.screen_run(
            {
                "id": file(record.name)["id"],
                "question": question,
                "study": 0,
                "run": 0,
            }
        )
        return netlab.read_run(record).time_outputs, view["events"]

    def amount(value):
        return None if value is None else Fraction(value["exact"])

    try:
        job = workspace.open_file({"example": example})["job"]
        readings, events = shown(job)
        assert events["convergence"]
        for row in events["rows"]:
            assert (row["peak_during_status"] == "no_delay") == (
                row["peak_during"] is None
            )
        assert [
            tuple(amount(row[key]) for key in ("peak_during", "peak_after", "duration"))
            for row in events["rows"]
        ] == expected

        workspace.open_file({"id": file("..")["id"]})
        selected = workspace.source({"id": file(source)["id"]})
        # Run sends no readings when nobody has chosen any.
        request = {key: selected[key] for key in ("id", "revision")}
        again = workspace.start({"model": {**request, "questions": [], "settings": {}}})
        assert shown(again) == (readings, events)
    finally:
        workspace.close()


def test_opening_an_example_explains_why_a_running_project_stays_open(tmp_path):
    workspace = open_workspace(tmp_path)
    try:
        job = service._Job({}, str(tmp_path))
        workspace._job = job
        with pytest.raises(
            WorkspaceError, match="The run is still going in this project"
        ) as caught:
            workspace.open_file({"example": "timed"})
        assert caught.value.code == "running"
        assert caught.value.status == 409
        project = workspace.project_view()
        assert project["location"] == str(tmp_path)
        assert project["job"]["id"] == job.id
        assert project["job"]["status"] == "running"
        assert not job.stop.is_set()
    finally:
        workspace.close()


def test_example_parent_must_be_a_real_folder(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (home / "NetLab Examples").symlink_to(outside, target_is_directory=True)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.chdir(tmp_path)
    workspace = open_workspace(None)
    try:
        project = workspace.project_view()
        assert project["location"] == str(tmp_path)
        assert "Could not copy the Shared duct example" in project["startup_notice"]
        assert project["job"] is None
        with pytest.raises(WorkspaceError):
            workspace.open_file({"example": "shared"})
    finally:
        workspace.close()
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
            assert signals.select(30) and worker.stdout.readline() == b"small\n"
            check_worker(worker.pid, limit)
            worker.stdin.write(b"+")
            assert signals.select(30)
            if platform == "darwin":
                assert worker.stdout.readline() == b"resident\n"
                with pytest.raises(WorkspaceError, match="memory budget"):
                    check_worker(worker.pid, limit)
                with pytest.raises(WorkspaceError, match="A local process exceeded"):
                    check_worker(worker.pid, limit * 2, process_memory=limit)
            else:
                assert worker.stdout.readline() == b"limited\n"
        finally:
            worker.stdin.close()
            try:
                worker.wait(timeout=20)
            except TimeoutExpired:
                worker.kill()
                worker.wait()
        assert worker.returncode == 0


@pytest.mark.timeout(240)
def test_fresh_demo_answers_and_reopens_from_its_plan(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    question = {"selection": {"question": "duct-cut"}}
    workspace = open_workspace(None)
    try:
        finished = _finished(workspace, workspace.project_view()["job"])
        assert finished["status"] == "completed", finished["reason"]
        project = workspace.project_view()
        location = Path(project["location"])
        assert location.parent == tmp_path / "NetLab Examples"
        assert project["name"] == "Shared duct"
        names = ["shared", "upgraded", "rerouted"]
        assert [row["name"] for row in project["rows"]] == names
        cases = cases_of(workspace, "duct-cut")
        lost = {
            name: workspace.screen_record(case)["row"]["after"]["lost"]
            for name, case in cases.items()
        }
        assert lost == {"shared": 80, "upgraded": 80, "rerouted": 0}
        published = answered(workspace, "study", question)
    finally:
        workspace.close()

    plan = Path(finished["location"]) / "plan.json"
    assert published["plan"] == {"sha256": sha256(plan.read_bytes()).hexdigest()}
    reopened = open_workspace(location)
    try:
        files = {item["name"]: item["id"] for item in reopened.project_view()["files"]}
        view = reopened.open_file({"id": files[plan.parent.name]})
        assert sum(item["kind"] == "model" for item in view["inventory"]) == 3
        (key,) = [item["id"] for item in view["files"] if item["kind"] == "plan"]
        reopened.open_file({"id": key})
        answer = answered(reopened, "study", question)
        assert answer["plan"] == published["plan"]
        # The links of a reopened answer belong to its own snapshot.
        readings = [
            [
                {name: item["value"] for name, item in variant["values"].items()}
                for variant in reply["variants"]
            ]
            for reply in (published, answer)
        ]
        assert len(readings[0]) == 3 and readings[0] == readings[1]
        assert answer["claims"] == published["claims"]
        records = [item["id"] for item in view["files"] if item["kind"] == "run"]
        reopened.open_file({"id": records[2]})
        alone = answered(reopened, "study", question)
        assert alone["plan"] is None
        assert [variant["coordinates"] for variant in alone["variants"]] == [
            {"design": "rerouted"}
        ]
        reopened.open_file({"id": key})
        answered(reopened, "study", question)
        plan.write_bytes(plan.read_bytes() + b"\n")
        with pytest.raises(WorkspaceError) as error:
            reopened.screen_study(question)
        assert error.value.status == 409
    finally:
        reopened.close()


def test_the_study_shows_what_was_opened_last(tmp_path):
    make_example("shared", tmp_path)
    old = tmp_path / "old.run.json"
    model = tmp_path / "rerouted.yaml"
    netlab.run_jobs([netlab.ModelJob("old", model, old, names="/duct-cut", workers=1)])
    question = {"selection": {"question": "duct-cut"}}
    workspace = open_workspace(tmp_path)

    def shown():
        reply = answered(workspace, "study", question)
        return [variant["key"] for variant in reply["variants"]]

    try:
        files = {item["name"]: item["id"] for item in workspace.project_view()["files"]}
        source = workspace.source({"id": files["shared.yaml"]})
        row = {key: source[key] for key in ("id", "revision")}
        finished = _finished(
            workspace,
            workspace.start({"model": {**row, "questions": ["duct-cut"]}}),
        )
        assert finished["status"] == "completed" and shown() == ["shared"]
        workspace.open_file({"id": files[old.name]})
        assert shown() == ["old"]
        folder = workspace.open_file(
            {
                "id": next(
                    item["id"]
                    for item in workspace.refresh_files({})["files"]
                    if item["kind"] == "folder"
                )
            }
        )
        (record,) = [item["id"] for item in folder["files"] if item["kind"] == "run"]
        workspace.open_file({"id": record})
        assert shown() == ["shared"]
    finally:
        workspace.close()


def test_refreshing_the_files_lists_the_shown_folder_again(tmp_path):
    (tmp_path / "runs").mkdir()
    (tmp_path / "gone.yaml").write_text("{}", encoding="utf-8")
    workspace = open_workspace(tmp_path)

    def names():
        return [file["name"] for file in workspace.refresh_files({})["files"]]

    try:
        (folder,) = [
            file["id"]
            for file in workspace.project_view()["files"]
            if file["name"] == "runs"
        ]
        (tmp_path / "gone.yaml").unlink()
        (tmp_path / "new.yaml").write_text("{}", encoding="utf-8")
        listed = workspace.project_view()["files"]
        assert "new.yaml" not in {file["name"] for file in listed}
        assert names() == ["runs", "new.yaml"]
        workspace.open_file({"id": folder})
        (tmp_path / "runs" / "inner.yaml").write_text("{}", encoding="utf-8")
        assert names() == ["..", "inner.yaml"]
    finally:
        workspace.close()


def test_saved_result_labels_read_each_unchanged_header_once(tmp_path, monkeypatch):
    from netlab.run_record import RUN_SCHEMA

    def record(model):
        return dumps(
            {
                "schema": RUN_SCHEMA,
                "row": "one",
                "coordinates": {},
                "status": "completed",
                "source": {"name": model, "sha256": "sha256:" + "1" * 64},
                "answer": None,
            }
        )

    saved = tmp_path / "saved.run.json"
    saved.write_text(record("before.yaml"), encoding="utf-8")
    folder = tmp_path / "results-1234567890abcdef"
    folder.mkdir()
    plan, first = folder / "plan.json", folder / "1.run.json"
    plan.write_text("{}", encoding="utf-8")
    first.write_text(record("study.yaml"), encoding="utf-8")
    read = Mock(wraps=netlab.read_header)
    monkeypatch.setattr(netlab, "read_header", read)

    with closing(open_workspace(tmp_path)) as workspace:
        initial = workspace.project_view()["files"]
        assert [file["model"] for file in initial] == ["study.yaml", "before.yaml"]
        assert read.call_count == 2
        assert workspace.refresh_files({})["files"] == initial
        assert len(workspace.result_files({"model": None})["files"]) == 2
        assert read.call_count == 2

        stamp = saved.stat()
        newer = tmp_path / "next.run.json"
        newer.write_text(record("edited.yaml"), encoding="utf-8")
        assert newer.stat().st_size == stamp.st_size
        utime(newer, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        newer.replace(saved)
        changed = workspace.refresh_files({})["files"]
        assert changed[1]["model"] == "edited.yaml"
        assert changed[1]["changed"] == initial[1]["changed"]
        assert read.call_count == 3

        stamp = plan.stat()
        utime(plan, ns=(stamp.st_atime_ns, (stamp.st_mtime_ns + 1_000_000_000)))
        listed = workspace.refresh_files({})["files"]
        assert listed[0]["changed"] == initial[0]["changed"] + 1000
        assert read.call_count == 3


def test_the_file_menu_groups_a_saved_study_from_inside_its_output_folder(tmp_path):
    from netlab.run_record import RUN_SCHEMA

    model = tmp_path / "study.yaml"
    model.write_text("network: {}\n", encoding="utf-8")
    folder = tmp_path / "results-1234567890abcdef"
    folder.mkdir()
    (folder / "plan.json").write_text("{}", encoding="utf-8")
    header = dumps(
        {
            "schema": RUN_SCHEMA,
            "row": "one",
            "coordinates": {},
            "status": "completed",
            "source": {"name": model.name, "sha256": "sha256:" + "1" * 64},
            "answer": None,
        }
    )
    for name in ("1.run.json", "2.run.json"):
        (folder / name).write_text(header, encoding="utf-8")
    (tmp_path / "standalone.run.json").write_text(header, encoding="utf-8")

    with closing(open_workspace(tmp_path)) as workspace:
        (output,) = [
            one for one in workspace.project_view()["files"] if one["kind"] == "folder"
        ]
        opened = workspace.open_file({"id": output["id"]})["files"]
        menu = workspace.result_files({"menu": True})
        assert [one["name"] for one in menu["models"]] == [model.name]
        assert {(one["name"], one["kind"]) for one in menu["files"]} == {
            (f"{folder.name}/plan.json", "plan"),
            ("standalone.run.json", "run"),
        }
        assert workspace.project_view()["files"] == opened
        assert {one["name"] for one in opened} == {
            "..",
            "plan.json",
            "1.run.json",
            "2.run.json",
        }

        (folder / "1.run.json").write_text("damaged", encoding="utf-8")
        workspace.refresh_files({})
        for query in ({"menu": True}, {"model": model.name}):
            results = workspace.result_files(query)
            (study,) = [one for one in results["files"] if one["kind"] == "plan"]
            assert study["name"] == f"{folder.name}/plan.json"
            assert study["model"] == model.name

        (folder / "2.run.json").write_text("damaged", encoding="utf-8")
        results = workspace.result_files({"menu": True})
        (study,) = [one for one in results["files"] if one["kind"] == "plan"]
        assert study["name"] == f"{folder.name}/plan.json"
        assert study["model"] is None


def test_a_project_of_one_file_keeps_its_file(tmp_path):
    (tmp_path / "model.yaml").write_text("network: {}\n", encoding="utf-8")
    workspace = open_workspace(tmp_path / "model.yaml")
    try:
        listed = workspace.project_view()["files"]
        assert workspace.refresh_files({})["files"] == listed
    finally:
        workspace.close()


STUDY = (Path(__file__).parents[2] / "docs/examples/study/inline.yaml").read_text()


def write_study_without_steps(path):
    study = yaml.safe_load(STUDY)
    (addition,) = study.pop("recipe")
    study.update(addition["add"])
    path.write_text(yaml.safe_dump(study, sort_keys=False))


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("timeout", 61, "at most 60 seconds"),
        ("timeout", "60", "finite numeric row deadline"),
        ("build_timeout", 61, "at most 60 seconds"),
        ("build_timeout", "60", "at most 60 seconds"),
    ],
)
def test_study_rejects_an_invalid_deadline_before_dispatch(
    tmp_path, field, value, message
):
    path = tmp_path / "study.yaml"
    path.write_text(STUDY)
    with closing(open_workspace(tmp_path)) as workspace:
        (file,) = workspace.project_view()["files"]
        source = workspace.source({"id": file["id"]})
        selection = {name: source[name] for name in ("id", "revision")}
        with pytest.raises(WorkspaceError, match=message) as error:
            workspace.start({"study": {**selection, field: value}})
        assert (error.value.status, error.value.code) == (400, "invalid")
        assert workspace.project_view()["job"] is None
        assert list(tmp_path.iterdir()) == [path]


def test_draft_variants_are_available_before_a_row_builds(tmp_path):
    with closing(open_workspace(tmp_path)) as workspace:
        # The substitution succeeds even though the first variant cannot build.
        draft = {"text": STUDY.replace("cap: 8", "cap: -8")}
        rows = workspace.preview_variants(draft)["rows"]
        assert [row["coordinates"] for row in rows] == [
            {"rate": 10, "design": "Small"},
            {"rate": 10, "design": "Large"},
            {"rate": 15, "design": "Small"},
            {"rate": 15, "design": "Large"},
        ]
        with pytest.raises(WorkspaceError, match="nonnegative"):
            workspace.preview_drawing(draft)
        assert workspace.preview_drawing({"text": STUDY, "row": 1})["rows"] == rows


def test_study_file_previews_saves_and_runs_every_row(tmp_path):
    path = tmp_path / "inline.yaml"
    write_study_without_steps(path)
    workspace = open_workspace(tmp_path)
    try:
        (file,) = workspace.project_view()["files"]
        source = workspace.source({"id": file["id"]})
        assert source["study"]
        selected = {key: source[key] for key in ("id", "revision")}
        assert workspace.input_revision({"id": file["id"]}) == selected
        assert workspace.input_revision({"id": file["id"], "study": True})["study"]
        draft = {**selected, "text": source["text"]}
        first, last = (
            workspace.preview_drawing(draft),
            workspace.preview_drawing({**draft, "row": 3}),
        )
        assert first["rows"] == last["rows"]
        assert first["rows"][3] == {
            "name": "inline-4",
            "label": "rate=15, design=Large",
            "coordinates": {"rate": 15, "design": "Large"},
        }
        assert (first["row"], last["row"]) == (0, 3)
        assert [item["address"] for item in last["nodes"]] == ["A", "B"]
        with pytest.raises(WorkspaceError, match="no such row"):
            workspace.preview_drawing({**draft, "row": 4})

        reviewed = source["text"] + "# Reviewed\n"
        broken = reviewed.replace("- delivered\n", "- speed\n")
        refused = workspace.save({**draft, "text": broken})
        assert refused["text"] == broken
        assert (tmp_path / "inline.yaml").read_text() == broken
        assert refused["validation"]["code"] == "invalid"
        assert any(
            issue["places"][0]["key_path"][0] == "study"
            for issue in refused["validation"]["issues"]
        )

        with pytest.raises(WorkspaceError) as error:
            workspace.start({"study": selected})
        assert error.value.code == "conflict"
        saved = workspace.save(
            {**selected, "revision": refused["revision"], "text": reviewed}
        )
        assert saved["study"]
        assert "validation" not in saved
        current = {**selected, "revision": saved["revision"]}
        finished = _finished(workspace, workspace.start({"study": current}))
        assert finished["status"] == "completed"
        assert [row["name"] for row in finished["rows"]] == [
            row["name"] for row in first["rows"]
        ]
        record = netlab.read_run(Path(finished["location"]) / "4.run.json").provenance
        (evidence,) = record["input_files"]
        assert (evidence["kind"], evidence["sha256"]) == ("study", saved["sha256"])
    finally:
        workspace.close()


def test_run_refuses_a_plain_model_as_a_study_and_runs_a_wide_study(
    tmp_path, monkeypatch
):
    # One row over the former 32-row limit, with no questions to solve.
    capacities = ", ".join(map(str, range(1, 34)))
    (tmp_path / "wide.yaml").write_text(
        "network:\n"
        "  nodes: {A: {}, B: {}}\n"
        "  links: {ab: {ends: [A, B], capacity: $cap}}\n"
        f"study: {{vars: {{cap: [{capacities}]}}}}\n"
    )
    (tmp_path / "plain.yaml").write_text("network: {}\n")

    @contextmanager
    def publish(jobs, *args, **kwargs):
        # Stand in for the batch worker at its publication event boundary.
        def updates():
            for job in jobs:
                content = job.row.encode()
                job.output.write_bytes(content)
                revision = digest(content)
                yield (
                    "event",
                    (job.row, None, "published", "completed", revision, revision),
                )
            yield "completed", None

        yield updates()

    monkeypatch.setattr(service, "run_batch", publish)
    workspace = open_workspace(tmp_path, rows_at_once=2)
    try:
        plain, wide = workspace.project_view()["files"]
        with pytest.raises(WorkspaceError, match="declares no study"):
            workspace.start({"study": workspace.input_revision({"id": plain["id"]})})
        assert workspace.project_view()["job"] is None
        job = workspace.start({"study": workspace.input_revision({"id": wide["id"]})})
        assert len(job["rows"]) == 33
        finished = _finished(workspace, job)
        assert finished["status"] == "completed", finished
        folder = Path(finished["location"])
        for index, row in enumerate(finished["rows"], 1):
            assert (row["state"], row["status"]) == ("published", "completed")
            name = f"{index}.run.json"
            assert row["record"]["name"] == name
            assert (folder / name).read_text() == row["name"]
        assert len(list(folder.glob("*.run.json"))) == 33
    finally:
        workspace.close()


def test_published_studies_do_not_exhaust_the_file_registry(tmp_path, monkeypatch):
    monkeypatch.setattr(service, "MAX_FILES", 8)
    (tmp_path / "study.yaml").write_text(STUDY)
    genuine_batch = service.run_batch
    seed_plan = None
    repetitions = count(1)

    @contextmanager
    def repeat_publication(jobs, *args, plan_path, **kwargs):
        nonlocal seed_plan
        if seed_plan is None:
            with genuine_batch(jobs, *args, plan_path=plan_path, **kwargs) as updates:
                yield updates
            seed_plan = plan_path
            return

        # Reuse the four answers. Each publication still has its own files,
        # revisions, plan, and workspace grants.
        plan = loads(seed_plan.read_bytes())
        repetition = next(repetitions)

        def updates():
            for planned, job in zip(plan["rows"], jobs, strict=True):
                record = loads(seed_plan.with_name(job.output.name).read_bytes())
                assert planned["job"]["row"] == record["row"] == job.row
                record["duration"] += repetition
                run = _publish(job, record)
                planned["job"]["output"] = str(job.output)
                plan["receipts"][job.row] = run.content_sha256
                yield (
                    "event",
                    (
                        job.row,
                        None,
                        "published",
                        run.status,
                        run.content_sha256,
                        digest(job.output.read_bytes()),
                    ),
                )
            data = dumps(plan).encode()
            plan_path.write_bytes(data)
            yield "plan", digest(data)
            yield "completed", None

        yield updates()

    monkeypatch.setattr(service, "run_batch", repeat_publication)
    workspace = open_workspace(tmp_path, rows_at_once=2)
    try:
        (source,) = workspace.project_view()["files"]
        selected = workspace.input_revision({"id": source["id"]})
        drawing = workspace.preview_drawing({**selected, "text": STUDY, "row": 3})
        assert drawing["row"] == 3
        assert [node["address"] for node in drawing["nodes"]] == ["A", "B"]
        previous = []
        for expected_plans in range(1, 4):
            job = _finished(workspace, workspace.start({"study": selected}))
            assert job["status"] == "completed", job
            if expected_plans == 1:
                record = netlab.read_run(
                    Path(job["location"]) / "4.run.json"
                ).provenance
                (evidence,) = record["input_files"]
                assert (evidence["kind"], evidence["sha256"]) == (
                    "study",
                    f"sha256:{digest(STUDY.encode())}",
                )
            files = workspace.result_files({})["files"]
            assert len(files) == expected_plans
            assert all(file["kind"] == "plan" for file in files)
            path = job["rows"][0]["record"]["path"]
            run = next(
                file
                for file in workspace.project_view()["inventory"]
                if file["name"] == path
            )
            opened = workspace.open_file({"id": run["id"]})
            assert any(row["record"] == path for row in opened["rows"])
            previous.append((run, opened["record_revision"]))
        assert len({revision for _, revision in previous}) == 3
        for run, revision in previous:
            (found,) = workspace.result_files({"path": run["name"]})["files"]
            assert found == run
            assert workspace.open_file({"id": run["id"]})["record_revision"] == revision
        assert all(run["id"] not in workspace._entries for run, _ in previous)
    finally:
        workspace.close()


def test_a_result_is_listed_from_the_moment_when_it_can_be_opened(
    tmp_path, monkeypatch
):
    make_example("shared", tmp_path)
    source = tmp_path / "shared.yaml"
    seed = tmp_path.with_name(f"{tmp_path.name}-seed.run.json")
    job = netlab.ModelJob("shared", source, seed, names=("duct-cut",), workers=1)
    saved = _publish(job, _run_job(job), publication=True)
    assert saved.status == "completed", saved
    seen = []

    @contextmanager
    def two_written(jobs, *args, **kwargs):
        def updates():
            for one in jobs:
                copyfile(seed, one.output)
            seen.append(workspace.result_files({})["files"])
            digests = saved.content_sha256, saved.file_sha256
            yield "event", (jobs[0].row, None, "published", "completed", *digests)
            seen.append(workspace.result_files({})["files"])
            yield "cancelled", None

        yield updates()

    monkeypatch.setattr(service, "run_batch", two_written)
    with closing(open_workspace(tmp_path)) as workspace:
        jobs = (job, netlab.ModelJob("second", source, seed))
        with workspace._changed:
            started = workspace._launch(jobs, {}, None, 30)
        finished = _finished(workspace, started)
        assert finished["status"] == "cancelled"
        path = finished["rows"][0]["record"]["path"]
        before, after = seen
        assert before == []
        # The second file has no event, so the stopped run does not show it either.
        for listed in (after, workspace.result_files({})["files"]):
            assert [one["name"] for one in listed] == [path]
        assert workspace.open_file({"id": path})["record_revision"]


def test_result_grant_covers_only_the_published_numbers(tmp_path, monkeypatch):
    make_example("shared", tmp_path)
    source = tmp_path / "shared.yaml"
    seed = tmp_path / "seed.run.json"
    job = netlab.ModelJob("shared", source, seed, names=("duct-cut",), workers=1)
    saved = _publish(job, _run_job(job), publication=True)
    assert saved.status == "completed", saved

    @contextmanager
    def one_published(jobs, *args, **kwargs):
        published = jobs[1]
        copyfile(seed, published.output)
        yield iter(
            [
                (
                    "event",
                    (
                        published.row,
                        None,
                        "published",
                        "completed",
                        saved.content_sha256,
                        saved.file_sha256,
                    ),
                ),
                ("cancelled", None),
            ]
        )

    monkeypatch.setattr(service, "run_batch", one_published)
    with closing(open_workspace(source)) as workspace:
        jobs = (job, netlab.ModelJob("second", source, seed))
        with workspace._changed:
            started = workspace._launch(jobs, {}, None, 30)
        finished = _finished(workspace, started)
        assert finished["status"] == "cancelled"
        skipped, published = finished["rows"]
        assert skipped["state"] == "cancelled"
        assert published["state"] == "published"

        folder = Path(finished["location"])
        key = published["id"]
        assert (
            workspace.open_file({"id": key})["record_revision"] == saved.content_sha256
        )
        for number in (1, 3):
            relative = f"{folder.name}/{number}.run.json"
            copyfile(seed, tmp_path / relative)
            assert workspace.result_files({"path": relative})["files"] == []
            with pytest.raises(WorkspaceError, match="Unknown file"):
                workspace.open_file({"id": relative})

        archived = folder.with_name("archived")
        folder.rename(archived)
        folder.mkdir()
        copyfile(seed, folder / "2.run.json")
        assert workspace.result_files({"path": key})["files"] == []
        with pytest.raises(WorkspaceError, match="Unknown file"):
            workspace.open_file({"id": key})
        (folder / "2.run.json").unlink()
        folder.rmdir()
        archived.rename(folder)
        assert (
            workspace.open_file({"id": key})["record_revision"] == saved.content_sha256
        )

        # Starting a new project session revokes handles even for the same folder.
        with workspace._changed:
            workspace._activate(tmp_path)
            workspace._activate(source)
        assert workspace.result_files({"path": key})["files"] == []
        with pytest.raises(WorkspaceError, match="Unknown file"):
            workspace.open_file({"id": key})


def test_the_results_of_a_model_are_listed_the_newest_first(tmp_path, monkeypatch):
    (tmp_path / "net").mkdir()
    for name in ("one.yaml", "net/two.yaml"):
        (tmp_path / name).write_text(
            "network: {nodes: {A: {}, B: {}}, "
            "links: {ab: {ends: [A, B], capacity: 1}}}\n"
            "questions: {cut: {type: max_flow, source: A, destination: B}}\n"
        )
    write_study_without_steps(tmp_path / "study.yaml")

    def publish(source, folder):
        output = tmp_path / folder / "1.run.json"
        job = netlab.ModelJob("w", tmp_path / source, output, workers=1)
        assert _publish(job, _run_job(job)).status == "completed"
        return f"{folder}/1.run.json"

    first = publish("one.yaml", "results-b")
    other = publish("net/two.yaml", "results-c")
    second = publish("one.yaml", "results-a")
    for at, name in enumerate((first, other, second)):
        utime(tmp_path / name, (1000 + at, 1000 + at))
    (tmp_path / "damaged.run.json").write_text("{")
    workspace = open_workspace(tmp_path, rows_at_once=2)
    try:
        selected = workspace.input_revision(
            {
                "id": next(
                    one["id"]
                    for one in workspace.project_view()["files"]
                    if one["name"] == "study.yaml"
                )
            }
        )
        job = _finished(workspace, workspace.start({"study": selected}))
        assert job["model"] == "study.yaml"
        plan = f"{Path(job['location']).name}/plan.json"
    finally:
        workspace.close()

    # A server that starts later finds the same in the folder.
    workspace = open_workspace(tmp_path)
    try:

        def results(model):
            found = workspace.result_files({"model": model})
            assert not found["truncated"]
            return [
                (one["name"], one["kind"], one["status"], one["changed"])
                for one in found["files"]
            ]

        assert results("one.yaml") == [
            (second, "run", "completed", 1_002_000),
            (first, "run", "completed", 1_000_000),
        ]
        assert results("net/two.yaml") == [(other, "run", "completed", 1_001_000)]
        text = (tmp_path / "one.yaml").read_bytes()
        assert {
            one["model_sha256"]
            for one in workspace.result_files({"model": "one.yaml"})["files"]
        } == {f"sha256:{sha256(text).hexdigest()}"}
        ((name, kind, status, _),) = results("study.yaml")
        assert (name, kind, status) == (plan, "plan", None)
        assert results("none.yaml") == []
        every = workspace.result_files({"model": None})["files"]
        assert [one["model"] for one in every] == [
            "study.yaml",
            "one.yaml",
            "net/two.yaml",
            "one.yaml",
        ]
        with monkeypatch.context() as patch:
            patch.setattr(service, "MAX_INVENTORY", 1)
            cut = workspace.result_files({"model": "one.yaml"})
            assert [one["name"] for one in cut["files"]] == [second]
            assert cut["truncated"]
            assert not workspace.result_files({"model": "net/two.yaml"})["truncated"]
        (newest, *_) = workspace.result_files({"model": "one.yaml"})["files"]
        opened = workspace.open_file({"id": newest["id"]})
        view = workspace.screen_record(
            {
                "id": newest["id"],
                "revision": opened["record_revision"],
                "view": "failures",
            }
        )
        assert view["source"]["name"] == "one.yaml"
    finally:
        workspace.close()


def test_study_start_timeout_suggests_the_cli(tmp_path, monkeypatch):
    source = tmp_path / "wide study.yaml"
    source.write_text(STUDY)
    workspace = open_workspace(tmp_path)
    inspect = service.inspect

    def time_out(operation, *args, **kwargs):
        if operation == "study_rows":
            raise WorkspaceError("Too slow", code="timeout", status=503)
        return inspect(operation, *args, **kwargs)

    try:
        (entry,) = workspace.project_view()["files"]
        selected = workspace.input_revision({"id": entry["id"]})
        monkeypatch.setattr(service, "inspect", time_out)
        with pytest.raises(WorkspaceError, match="15 s deadline") as caught:
            workspace.start({"study": selected})
        assert (caught.value.status, caught.value.code) == (503, "timeout")
        assert "`netlab run './wide study.yaml'`" in caught.value.message
        assert workspace.project_view()["job"] is None
    finally:
        workspace.close()


def test_new_study_with_errors_can_be_repaired_after_saving(tmp_path):
    workspace = open_workspace(tmp_path)
    try:
        prefix = workspace.project_view()["new_model_prefix"]
        draft = STUDY.replace("metrics: [delivered]", "metrics: [speed]")
        saved = workspace.save(
            {"name": "new.yaml", "new_model_prefix": prefix, "text": draft}
        )
        assert any(
            place["key_path"] == ["study", "metrics"]
            for issue in saved["validation"]["issues"]
            for place in issue["places"]
        )
        assert (tmp_path / "new.yaml").read_text() == draft
        assert workspace.save(
            {"id": saved["id"], "revision": saved["revision"], "text": STUDY}
        )["study"]
        assert (tmp_path / "new.yaml").read_text() == STUDY
    finally:
        workspace.close()


def test_open_cli_results_in_project(tmp_path, monkeypatch):
    from netlab.cli import main

    source = Path(__file__).resolve().parents[2] / "docs/examples/study/capacity.yaml"
    monkeypatch.chdir(tmp_path)
    copyfile(source, "capacity.yaml")
    main(["check", "capacity.yaml"])
    assert not Path("results").exists()
    main(["build", "capacity.yaml"])
    workspace = open_workspace(tmp_path)
    try:
        view = workspace.project_view()
        for name in ("results", "capacity-1", "capacity.plan.json"):
            entry = next(item for item in view["files"] if item["name"] == name)
            view = workspace.open_file({"id": entry["id"]})
        request = {"selection": {"question": "placed"}}
        screen = workspace.screen_study(request)
        if screen["progress"]["running"]:
            wait_for_screen_rows(workspace, timeout=20)
            screen = workspace.screen_study(request)
        assert screen["progress"] == {"ready": 3, "total": 3, "running": False}
        variants = workspace.screen_variants({})
        assert variants["run_status"] == {
            "completed": 3,
            "refused": 0,
            "timeout": 0,
            "failed": 0,
            "not_answered": 0,
            "missing": 0,
        }
        assert (
            len(
                [
                    row
                    for variant in variants["variants"]
                    for row in variant["rows"]
                    if row["record"]
                ]
            )
            == 3
        )
        assert [
            row["values"]["area"]["value"]["exact"] for row in screen["variants"]
        ] == ["2/3", "5/6", "1/1"]
    finally:
        workspace.close()


def test_single_recipe_grants_only_its_declared_file(tmp_path, monkeypatch):
    recipe, geography = make_example("recipe", tmp_path).inputs
    nested = tmp_path / "maps"
    nested.mkdir()
    target = nested / "metro locations.yaml"
    geography.rename(target)
    spare = nested / "unrelated.yaml"
    spare.write_text("{}\n")
    recipe.write_text(
        recipe.read_text().replace("metros.yaml", "maps/metro locations.yaml")
        + "# unrelated.yaml is a comment, not an input\n"
    )
    with closing(open_workspace(recipe)) as workspace:
        (primary,) = workspace.project_view()["files"]
        declared = [
            entry
            for entry in workspace.project_view()["inventory"]
            if entry.get("declared")
        ]
        (entry,) = declared
        assert entry["name"] == "maps/metro locations.yaml"
        grant = workspace.input_revision({"id": entry["id"]})
        source = workspace.source({"id": primary["id"]})
        request = {key: source[key] for key in ("id", "text", "revision")}
        view = workspace.preview_drawing({**request, "inputs": [grant]})
        assert [node["address"] for node in view["nodes"]] == ["a", "b"]
        with pytest.raises(WorkspaceError, match="read-only"):
            workspace.save({**grant, "text": "{}\n", "check": False})
        with monkeypatch.context() as during_save:

            def no_read(*args, **kwargs):
                pytest.fail("A plain Save must not inspect the recipe")

            during_save.setattr(service, "inspect", no_read)
            saved = workspace.save(
                {
                    **request,
                    "text": request["text"].replace(
                        "maps/metro locations.yaml", "unavailable.yaml"
                    ),
                    "check": False,
                }
            )
        assert "unavailable.yaml" in recipe.read_text()
        assert saved["revision"] != source["revision"]
        with pytest.raises(WorkspaceError, match="Unknown file"):
            workspace.input_revision({"id": entry["id"]})


@pytest.mark.parametrize(
    "reference", ["../outside.yaml", "indirect.yaml", "alias/outside.yaml"]
)
def test_single_recipe_does_not_grant_an_input_outside_its_directory(
    tmp_path, reference
):
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    recipe, geography = make_example("recipe", source_dir).inputs
    outside = tmp_path / "outside.yaml"
    geography.rename(outside)
    (source_dir / "indirect.yaml").symlink_to(outside)
    (source_dir / "alias").symlink_to(tmp_path, target_is_directory=True)
    recipe.write_text(recipe.read_text().replace("metros.yaml", reference))
    with closing(open_workspace(recipe)) as workspace:
        (primary,) = workspace.project_view()["inventory"]
        source = workspace.source({"id": primary["id"]})
        request = {key: source[key] for key in ("id", "text", "revision")}
        with pytest.raises(WorkspaceError, match="path is not authorized"):
            workspace.preview_drawing(request)
