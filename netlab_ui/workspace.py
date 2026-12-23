"""The local project and checked evidence behind the visual client."""

from __future__ import annotations

from collections.abc import Set as AbstractSet
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field, replace
from hmac import digest as keyed_digest
from importlib import import_module
from math import isfinite
from os import fsencode
from os.path import join, normpath
from pathlib import Path
from re import fullmatch
from secrets import token_bytes, token_urlsafe
from threading import Condition, Event, Lock, RLock, Thread
from typing import TYPE_CHECKING, Any

from ._inspection import COMPARE_MEMORY, COMPARE_SECONDS, inspect
from ._job_runner import run_batch
from ._project_files import (
    MAX_DEPTH,
    MAX_SOURCE,
    Artifact,
    FileStamp,
    ProjectFiles,
    Relative,
    digest,
    file_kind,
    simple_name,
)
from .errors import WorkspaceError

if TYPE_CHECKING:
    from netlab import ModelJob

    from ._inspection import RunReader

MAX_FILES = 4_096
MAX_INVENTORY = 512
MAX_ROWS = 32
MAX_INPUTS = 64
BUILD_SECONDS = 30
SOLVE_SECONDS = 60
_SCREEN_READERS = 3
_TERMINAL = frozenset({"cancelled", "completed", "failed"})
_AUXILIARY_ROLES = ("inputs", "libraries", "results")
_AUXILIARY = frozenset(_AUXILIARY_ROLES)
# Request field names of each view call. NetLab checks the values.
_DRAFT = frozenset({"id", "text", "revision"})
_CASE = frozenset({"row_id", "question", "case_index"})
_PAGE = frozenset({"offset", "limit"})
_ROW_OPTIONS = _PAGE | {"order", "case_index"}
_CASE_OPTIONS = frozenset({"focus", "scope", "resolve_delay"})
_OBJECT_OPTIONS = _PAGE | {
    "kind",
    "query",
    "focus",
    "ends",
    "group",
    "sites",
    "route",
    "affected",
    "down",
    "frame_focus",
}
_FACT_OPTIONS = _PAGE | {"focus", "scope"}
_SECTION = frozenset({"section"})


def _unknown(what: str, *, opening_lost: bool = False) -> WorkspaceError:
    return WorkspaceError(
        f"Unknown {what}.", code="not_found", status=404, opening_lost=opening_lost
    )


def _changed_run(*, opening_lost: bool = False) -> WorkspaceError:
    return WorkspaceError(
        "The run record changed. Reopen it before inspecting it.",
        code="conflict",
        status=409,
        opening_lost=opening_lost,
    )


def _invalid_run(*, opening_lost: bool = False) -> WorkspaceError:
    return WorkspaceError(
        "The open run is no longer valid. Reopen it before inspecting it.",
        code="invalid_run",
        status=409,
        opening_lost=opening_lost,
    )


def _busy() -> WorkspaceError:
    return WorkspaceError(
        "A workspace operation is in progress.", code="busy", status=409
    )


def _check_cancelled(stop: Event) -> None:
    if stop.is_set():
        raise WorkspaceError(
            "The operation was cancelled.", code="cancelled", status=409
        )


def _input_change_issues(
    path: Relative, roles: set[str], *, conflicting_revisions: bool = False
) -> list[dict]:
    if not roles:
        return []
    filename = "/".join(path)
    if len(roles) == 1:
        (role,) = roles
        message = (
            f"The file {filename!r} changed in the {role} selection. "
            "Clear its checkbox and select it again."
        )
    else:
        ordered = [role for role in _AUXILIARY_ROLES if role in roles]
        groups = ", ".join(ordered[:-1]) + f" and {ordered[-1]}"
        reason = (
            "has different selected revisions" if conflicting_revisions else "changed"
        )
        message = (
            f"The file {filename!r} {reason} in the {groups} selections. "
            "Clear its checkbox and select it again in each of these groups."
        )
    return [{"rule": "input-changed", "message": message}]


def _body(
    body: object, required: AbstractSet[str], extra: AbstractSet[str] = frozenset()
) -> dict:
    if not isinstance(body, dict) or not required <= body.keys() <= required | extra:
        raise WorkspaceError("Unexpected or missing request fields.")
    return body


def _text(value: object, *, limit: int = 1024) -> str:
    if not isinstance(value, str) or not value or len(value) > limit:
        raise WorkspaceError("Expected text in the request.")
    return value


def _source_bytes(value: object) -> bytes:
    if not isinstance(value, str):
        raise WorkspaceError("Expected source text.")
    if len(value) > MAX_SOURCE:
        raise WorkspaceError(
            "Source text exceeds the size limit.", code="too_large", status=413
        )
    try:
        data = value.encode("utf-8")
    except UnicodeEncodeError as error:
        raise WorkspaceError("Source text must be valid UTF-8.") from error
    if len(data) > MAX_SOURCE:
        raise WorkspaceError(
            "Source text exceeds the size limit.", code="too_large", status=413
        )
    return data


def _index(value: object) -> int:
    if type(value) is not int or value < 0:
        raise WorkspaceError("Expected a nonnegative positional index.")
    return value


def _options(request: dict, names: frozenset[str]) -> dict:
    return {name: request[name] for name in names if name in request}


def _items(value: object, maximum: int) -> list:
    if not isinstance(value, list) or len(value) > maximum:
        raise WorkspaceError("Expected a bounded list in the request.")
    return value


def _deadline(value: object, maximum: int) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not 0 < value <= maximum
    ):
        raise WorkspaceError(
            f"Choose a deadline above zero and at most {maximum} seconds."
        )
    return float(value)


def _solve_deadline(value: object) -> int | float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or (isinstance(value, float) and not isfinite(value))
    ):
        raise WorkspaceError("Choose a finite numeric row deadline.")
    if value > SOLVE_SECONDS:
        raise WorkspaceError(
            f"The workspace allows at most {SOLVE_SECONDS} seconds per solve."
        )
    return value


def _row_settings(value: object, views: Any) -> dict:
    if not isinstance(value, dict):
        return _decode(views.decode_settings, value)
    checked = value.copy()
    rejected = {}

    def check_scalar(flag: object) -> None:
        if type(flag) not in (str, int, float, bool, type(None)) or (
            isinstance(flag, float) and not isfinite(flag)
        ):
            raise WorkspaceError("An output flag needs a finite JSON scalar.")

    outputs = checked.get("outputs")
    if isinstance(outputs, dict) and any(
        type(flag) is not bool for flag in outputs.values()
    ):
        for flag in outputs.values():
            check_scalar(flag)
        checked["outputs"] = dict.fromkeys(outputs, False)
        rejected["outputs"] = outputs
    time = checked.get("time_outputs")
    if (
        isinstance(time, dict)
        and "delivery" in time
        and type(time["delivery"]) is not bool
    ):
        check_scalar(time["delivery"])
        checked["time_outputs"] = {**time, "delivery": False}
        rejected["time_outputs"] = time
    # Validate flag names and tagged values before the SDK refuses known invalid settings.
    return _decode(views.decode_settings, checked) | rejected


def _decode_report(report: dict, views: Any) -> dict:
    result = report.copy()
    if "baseline" in result:
        result["baseline"] = _decode(views.decode_coordinate, result["baseline"])
    claims = result.get("claims")
    if isinstance(claims, dict):
        result["claims"] = {
            name: {
                **claim,
                "variant": _decode(views.decode_coordinate, claim["variant"]),
            }
            if isinstance(claim, dict) and "variant" in claim
            else claim
            for name, claim in claims.items()
        }
    options = {
        name: result[name] for name in ("outputs", "time_outputs") if name in result
    }
    if options:
        result.update(_decode(views.decode_settings, options))
    return result


def _decode(decoder: Any, value: object) -> Any:
    try:
        return decoder(value)
    except ValueError as error:
        raise WorkspaceError(str(error)) from error


@dataclass(frozen=True)
class _Entry:
    relative: Relative
    kind: str


@dataclass
class _Row:
    path: Relative
    name: str
    summary: dict
    revision: str | None = None
    parent: tuple[int, int] | None = None


@dataclass
class _RunSession:
    key: tuple[ProjectFiles, Artifact]
    reader: RunReader
    summary: dict
    revision: str


@dataclass
class _Inspection:
    key: str | None
    stop: Event = field(default_factory=Event)
    finished: Event = field(default_factory=Event)


@dataclass(frozen=True)
class _ScreenState:
    snapshot: str
    summaries: dict[str, dict]
    expected: tuple[str, ...]
    report: dict
    artifacts: dict[str, tuple[Artifact, str]]
    running: bool
    plan: str | None

    @property
    def progress(self) -> dict:
        return {
            "ready": len(self.summaries),
            "total": len(self.expected),
            "running": self.running,
        }


@dataclass
class _Job:
    rows: dict[str, dict]
    location: str
    id: str = field(default_factory=token_urlsafe)
    revision: int = 0
    status: str = "running"
    reason: str | None = None
    stop: Event = field(default_factory=Event)
    previous_rows: tuple[_Row, ...] = ()
    screen_report: dict = field(default_factory=dict)
    plan_sha256: str | None = None

    def snapshot(self) -> dict:
        return {
            "id": self.id,
            "revision": self.revision,
            "status": self.status,
            "reason": self.reason,
            "location": self.location,
            "rows": deepcopy(list(self.rows.values())),
        }


def _examples() -> Any:
    return import_module("netlab_ui.examples")


@contextmanager
def _project_selection(path: Path):
    absolute = path.absolute()
    if not Path(normpath(absolute)).name:
        raise WorkspaceError("Choose a project folder or file.")
    single = None
    if absolute.name == "..":
        project = ProjectFiles(absolute, launch=True)
    else:
        project = ProjectFiles(absolute.parent, launch=True)
        try:
            kind = project.kind((absolute.name,))
            if kind == "folder":
                child = project.open_directory(absolute.name)
                project.close()
                project = child
            else:
                single = _Entry((absolute.name,), kind)
        except BaseException:
            project.close()
            raise
    try:
        yield project, single
    except BaseException:
        project.close()
        raise


class Workspace:
    def __init__(self) -> None:
        self._changed = RLock()
        self._progress = Condition()
        self._reader = Lock()
        self._run_session: _RunSession | None = None
        self._project: ProjectFiles
        self._name = ""
        self._folder: Relative = ()
        self._single: _Entry | None = None
        self._entries: dict[str, _Entry] = {}
        self._entry_ids: dict[_Entry, str] = {}
        self._visible: list[dict] = []
        self._folder_depth_limited = False
        self._rows: dict[str, _Row] = {}
        self._selection: dict | None = None
        self._plan: dict | None = None
        self._plan_stamp: FileStamp | None = None
        self._screen_plan: dict | None = None
        self._screen_current: _ScreenState | None = None
        self._screen_previous: _ScreenState | None = None
        self._screen_rows: dict[Artifact, dict] = {}
        self._screen_reading_report: dict = {}
        self._screen_reader: Thread | None = None
        self._verified_files: dict[Relative, FileStamp] = {}
        self._inspection: _Inspection | None = None
        self._cancelled_inspections: dict[str, None] = {}
        self._pins: dict[Relative, dict] = {}
        self._job: _Job | None = None
        self._thread: Thread | None = None
        self._closing = Event()

    def _activate(self, path: Path) -> None:
        with _project_selection(path) as (project, single):
            listed, depth_limited = (
                project.entries(()) if single is None else ([], False)
            )
            entries = (
                [single]
                if single is not None
                else [_Entry((name,), kind) for name, kind in listed]
            )
            previous = getattr(self, "_project", None)
            self._project = project
            self._revision_key = token_bytes(32)
            self._name = project.path.name if single is None else single.relative[-1]
            self._folder = ()
            self._single = single
            self._entries.clear()
            self._entry_ids.clear()
            self._rows.clear()
            self._selection = self._plan = None
            self._screen_plan = None
            self._screen_rows.clear()
            self._screen_reading_report = {}
            self._screen_current = self._screen_previous = None
            self._plan_stamp = None
            self._verified_files.clear()
            self._pins.clear()
            with self._progress:
                self._job = None
            self._visible = [self._entry_view(entry) for entry in entries]
            self._folder_depth_limited = depth_limited
            if previous is not None:
                previous.close()

    def _entry_view(self, entry: _Entry, label: str | None = None) -> dict:
        if entry not in self._entry_ids:
            if len(self._entries) >= MAX_FILES:
                raise WorkspaceError(
                    "Too many files have been opened in this workspace."
                )
            key = token_urlsafe()
            self._entry_ids[entry] = key
        key = self._entry_ids[entry]
        self._entries.pop(key, None)
        self._entries[key] = entry
        return {
            "id": key,
            "name": label or entry.relative[-1],
            "kind": entry.kind,
        }

    def _entry(self, value: object, *kinds: str) -> _Entry:
        key = _text(value)
        entry = self._entries.get(key)
        if entry is None or (kinds and entry.kind not in kinds):
            raise _unknown("file")
        self._entries.pop(key)
        self._entries[key] = entry
        return entry

    def _list(self, folder: Relative) -> None:
        try:
            listed, depth_limited = self._project.entries(folder)
        except WorkspaceError as error:
            updated = error.for_file(self._project.path.joinpath(*folder))
            if updated is error:
                raise
            raise updated from error
        entries = [
            self._entry_view(_Entry((*folder, name), kind)) for name, kind in listed
        ]
        if folder:
            entries.insert(0, self._entry_view(_Entry(folder[:-1], "folder"), ".."))
        self._folder = folder
        self._visible = entries
        self._folder_depth_limited = depth_limited

    def _new_model_prefix(self) -> str | None:
        if self._single is None and self._project.writable(self._folder):
            return join(self._project.path.joinpath(*self._folder), "")
        return None

    def project_view(self) -> dict:
        with self._changed:
            self._check_verified_files()
            with self._progress:
                job = None if self._job is None else self._job.snapshot()
            ordered = [] if job is None else [row["id"] for row in job["rows"]]
            rows = [
                {
                    "id": key,
                    "name": self._row_label(row),
                    **deepcopy(row.summary),
                    "record_revision": (
                        None
                        if row.revision is None
                        else self._revision(row.path, row.revision)
                    ),
                }
                for key in dict.fromkeys([*ordered, *self._rows])
                if (row := self._rows.get(key)) is not None
            ]
            files = [
                (key, entry)
                for key, entry in self._entries.items()
                if entry.kind != "folder"
            ]
            new_model_prefix = self._new_model_prefix()
            return {
                "name": self._name,
                "location": str(
                    self._project.path
                    if self._single is None
                    else self._project.path.joinpath(*self._single.relative)
                ),
                "can_create_model": new_model_prefix is not None,
                "new_model_prefix": new_model_prefix,
                "limits": {
                    "solve_seconds": SOLVE_SECONDS,
                    "build_seconds": BUILD_SECONDS,
                    "folder_depth": MAX_DEPTH,
                },
                "files": deepcopy(self._visible),
                "folder_depth_limited": self._folder_depth_limited,
                "inventory": [
                    {"id": key, "name": "/".join(entry.relative), "kind": entry.kind}
                    for key, entry in files[-MAX_INVENTORY:]
                ],
                "inventory_truncated": len(files) > MAX_INVENTORY,
                "rows": rows,
                "selection": deepcopy(self._selection),
                "job": job,
                "plan": deepcopy(self._plan),
                "examples": [
                    {"id": key, "name": name}
                    for key, name in _examples().EXAMPLES.items()
                ],
            }

    def _close_run_reader(self) -> None:
        with self._changed:
            session, self._run_session = self._run_session, None
        if session is not None:
            session.reader.close()

    @contextmanager
    def _reading(self, operation: object = None):
        key = None if operation is None else _text(operation, limit=64)
        inspection = _Inspection(key)
        with self._changed:
            if self._closing.is_set():
                raise _busy()
            if key is not None and key in self._cancelled_inspections:
                del self._cancelled_inspections[key]
                inspection.stop.set()
            _check_cancelled(inspection.stop)
            if not self._reader.acquire(blocking=False):
                raise _busy()
            self._inspection = inspection
        try:
            yield inspection.stop
        finally:
            with self._changed:
                self._inspection = None
                self._reader.release()
                inspection.finished.set()

    def cancel_inspection(self, body: object) -> dict:
        request = _body(body, {"id"}, {"running_only"})
        key = _text(request["id"], limit=64)
        running_only = request.get("running_only", False)
        if not isinstance(running_only, bool):
            raise WorkspaceError("Expected a boolean for running_only.")
        finished = None
        with self._changed:
            active = self._inspection
            if active is not None and active.key == key:
                active.stop.set()
                finished = active.finished
            elif not running_only:
                self._cancelled_inspections[key] = None
                if len(self._cancelled_inspections) > MAX_ROWS:
                    del self._cancelled_inspections[
                        next(iter(self._cancelled_inspections))
                    ]
        if running_only and finished is not None:
            finished.wait()
        return {}

    def _plan_artifact(
        self, project: ProjectFiles, path: Relative, plan_id: str, operation: object
    ) -> None:
        with self._reading(operation) as stop:
            self._close_run_reader()
            with self._changed:
                if project is not self._project:
                    raise _unknown("file")
                self._select_plan(path, plan_id)
            try:
                with self._changed:
                    artifact = self._artifact(project, path)
                    self._forget_stale_plan(artifact.stamp)
                result = inspect("plan", artifact, closing=self._closing, cancel=stop)
                with self._changed:
                    self._check_artifact(project, artifact)
                    assert self._plan is not None
                    self._remember_plan_stamp(artifact, result["revision"])
                    self._plan["summary"] = result["summary"]
                    self._screen_plan = {
                        "artifact": artifact,
                        "sha256": result["revision"],
                        **result["screen"],
                    }
            except WorkspaceError as error:
                self._plan_error(project, plan_id, error)
                raise

    def _check_run_grant(
        self, project: ProjectFiles, row_id: str | None, row: _Row, job: _Job | None
    ) -> None:
        if (
            self._closing.is_set()
            or project is not self._project
            or job is not self._job
            or (row_id is not None and row is not self._rows.get(row_id))
        ):
            raise _unknown("row", opening_lost=row_id is not None)

    def _read_run_artifact(
        self,
        project: ProjectFiles,
        row: _Row,
        operation: str,
        *selection: Any,
        row_id: str | None = None,
        cancellation: object = None,
    ) -> dict:
        from ._inspection import RunReader

        with self._reading(cancellation) as stop:
            identified = False
            try:
                parent = row.parent
                if parent is None:
                    raise _unknown("row", opening_lost=row_id is not None)
                with self._changed:
                    job = self._job
                    self._check_run_grant(project, row_id, row, job)
                    artifact = self._artifact(project, row.path)
                    if artifact.parent != parent:
                        raise WorkspaceError(
                            "The publication folder changed.",
                            code="conflict",
                            status=409,
                        ).for_file(artifact.path)
                    session = self._run_session
                key = project, artifact
                try:
                    if session is None or session.key != key:
                        self._close_run_reader()
                        reader = RunReader(closing=self._closing)
                        session = _RunSession(key, reader, {}, "")
                        with self._changed:
                            self._check_run_grant(project, row_id, row, job)
                            self._run_session = session
                        try:
                            summary = reader.open(
                                artifact,
                                source=artifact.path,
                                cancel=stop,
                                expected=row.revision,
                            )
                        except BaseException:
                            self._close_run_reader()
                            raise
                        session.revision = summary.pop("_file_sha256")
                        session.summary = summary
                    if row.revision is not None and session.revision != row.revision:
                        raise _changed_run(opening_lost=row_id is not None).for_file(
                            artifact.path
                        )
                    identified = True
                    result = (
                        session.summary
                        if operation == "summary"
                        else session.reader.view(operation, *selection)
                    )
                finally:
                    with self._changed:
                        self._check_run_grant(project, row_id, row, job)
                        try:
                            self._check_artifact(project, artifact, run=True)
                        except WorkspaceError as error:
                            if row_id is not None and error.code in {
                                "conflict",
                                "not_found",
                            }:
                                error.opening_lost = True
                            raise
                with self._changed:
                    self._check_run_grant(project, row_id, row, job)
                    _check_cancelled(stop)
                    if operation == "summary":
                        self._remember_opened_run(
                            row.path, parent, result, session.revision
                        )
                    elif operation == "row":
                        result["record_revision"] = self._revision(
                            row.path, session.revision
                        )
                return result
            except WorkspaceError as error:
                if error.status != 400:
                    self._close_run_reader()
                if (
                    not identified
                    and row_id is not None
                    and error.code in {"conflict", "not_found"}
                ):
                    error.opening_lost = True
                raise
            except BaseException:
                self._close_run_reader()
                raise

    def refresh_files(self, body: object) -> dict:
        """List the shown folder again; a project of one file has no list."""
        _body(body, frozenset())
        with self._changed:
            if self._single is None:
                self._list(self._folder)
        return self.project_view()

    def open_file(self, body: object) -> dict:
        if isinstance(body, dict) and "example" in body:
            request = _body(body, {"example"})
            self._open_example(_text(request["example"]))
            return self.project_view()
        request = _body(body, {"id"}, {"operation"})
        with self._changed:
            entry = self._entry(request["id"])
            project = self._project
            if entry.kind == "folder":
                self._list(entry.relative)
        if entry.kind == "plan":
            self._plan_artifact(
                project, entry.relative, request["id"], request.get("operation")
            )
        if entry.kind == "run":
            with self._changed:
                if project is not self._project:
                    raise _unknown("file")
                parent = self._artifact(project, entry.relative).parent
            self._read_run_artifact(
                project,
                _Row(entry.relative, entry.relative[-1], {}, parent=parent),
                "summary",
                cancellation=request.get("operation"),
            )
        return self.project_view()

    def _remember_opened_run(
        self,
        path: Relative,
        parent: tuple[int, int],
        summary: dict,
        revision: str,
    ) -> None:
        previous = [key for key, row in self._rows.items() if row.path == path]
        key = next(
            (
                key
                for key in previous
                if self._rows[key].revision == revision
                and self._rows[key].parent == parent
            ),
            None,
        )
        for stale in previous:
            if stale != key:
                del self._rows[stale]
                if self._selection and self._selection["row_id"] == stale:
                    self._selection = None
        key = key or token_urlsafe()
        if key not in self._rows and len(self._rows) >= MAX_ROWS:
            raise WorkspaceError("Too many open run records.")
        self._rows[key] = _Row(
            path, summary["row"] or path[-1], summary, revision, parent
        )
        self._selection = {"row_id": key, "question": None, "case_index": None}

    def _row(self, row_id: object) -> tuple[ProjectFiles, _Row]:
        key = _text(row_id)
        with self._changed:
            if key not in self._rows:
                raise _unknown("row", opening_lost=True)
            return self._project, self._rows[key]

    def row_view(self, row_id: str) -> dict:
        project, row = self._row(row_id)
        detail = self._read_run_artifact(project, row, "row", row_id=row_id)
        with self._changed:
            name = self._row_label(row)
        return {"id": row_id, "name": name, **detail}

    def run_summary(self, body: object) -> dict:
        request = _body(body, {"row_id"})
        return self._view_run(request["row_id"], "run_summary")

    def _prepare_screen_rows(
        self,
        project: ProjectFiles,
        entries: tuple[tuple[str, Artifact, str | None, str | None, dict], ...],
        report: dict,
    ) -> None:
        with ThreadPoolExecutor(max_workers=_SCREEN_READERS) as workers:
            tasks = [
                workers.submit(self._prepare_screen_row, project, entry, report)
                for entry in entries
            ]
            for task in tasks:
                task.result()

    def _prepare_screen_row(
        self,
        project: ProjectFiles,
        entry: tuple[str, Artifact, str | None, str | None, dict],
        report: dict,
    ) -> None:
        from ._inspection import PROCESS_MEMORY

        name, artifact, revision, receipt, coordinates = entry
        with self._changed:
            if (
                self._closing.is_set()
                or project is not self._project
                or report != self._screen_reading_report
                or artifact in self._screen_rows
            ):
                return
        try:
            row = inspect(
                "screen_summary",
                artifact,
                revision,
                receipt,
                report,
                closing=self._closing,
                seconds=60,
                memory=PROCESS_MEMORY,
            )
            if row["row"] != name:
                raise WorkspaceError(
                    "Published row does not match the selected plan row."
                )
        except (WorkspaceError, OSError) as error:
            row = dict(
                row=name,
                coordinates=coordinates,
                revision=None,
                status="refused",
                issues=[
                    dict(
                        rule=getattr(error, "code", "record"),
                        message=str(error),
                        places=[],
                    )
                ],
                warnings=[],
                questions=[],
                nodes=None,
                observations=[],
                cost=None,
            )
        with self._changed:
            if (
                self._closing.is_set()
                or project is not self._project
                or report != self._screen_reading_report
            ):
                return
            self._screen_rows[artifact] = row

    def _screen_view(self, action: str, body: object) -> dict:
        options = {
            "case": {"snapshot", "demand", "map", "opened", "page", "loads"},
            "study": {"snapshot", "axis", "metric", "limits", "limit", "focus"},
            "table": {
                "table",
                "snapshot",
                "filters",
                "sort",
                "group_by",
                "pivot",
                "value",
                "cursor",
                "limit",
                "format",
                "load_ref",
            },
        }
        request = _body(
            body,
            {"ref"} if action == "case" else {"selection"},
            options[action],
        )
        field = "ref" if action == "case" else "selection"
        if not isinstance(request[field], dict):
            raise WorkspaceError("Choose a screen selection object.")
        with self._changed, self._progress:
            project = self._project
            job = self._job
            screen_plan = self._screen_plan
            previous = self._screen_previous
            archived = (
                previous is not None and request.get("snapshot") == previous.snapshot
            )
            state = (
                previous
                if archived
                else self._collect_screen(project, job, screen_plan)
            )
            if request.get("snapshot") not in (None, state.snapshot):
                raise WorkspaceError("Records changed", code="conflict", status=409)
            if archived:
                self._check_screen_artifacts(project, state)
        if action == "case":
            reply = self._screen_case(project, request, state)
        else:
            summaries = state.summaries.values()
            if request.get("table") != "demands":
                summaries = (
                    {
                        key: value
                        for key, value in row.items()
                        if key != "demand_readings"
                    }
                    for row in summaries
                )
            reply = inspect(
                "screen_view",
                action,
                request,
                tuple(summaries),
                state.expected,
                state.report,
                state.running,
                state.artifacts,
                closing=self._closing,
                seconds=COMPARE_SECONDS,
                memory=COMPARE_MEMORY,
            )
        with self._changed:
            if project is not self._project or (
                previous is not self._screen_previous
                if archived
                else screen_plan is not self._screen_plan or job is not self._job
            ):
                raise WorkspaceError("Records changed", code="conflict", status=409)
            self._check_screen_artifacts(project, state)
            if not archived and state.summaries:
                self._screen_current = state
            if action == "study":
                reply["plan"] = state.plan and {"sha256": state.plan}
            if reply.get("source") is not None:
                records = state.summaries.values()
                if action == "case":
                    records = [
                        row
                        for row in records
                        if row["revision"] == request["ref"]["record_revision"]
                    ]
                fact = next(iter(records))["source"]
                reply["source"]["id"] = self._study_source_id(project, fact["path"])
        return reply

    def _collect_screen(
        self, project: ProjectFiles, job: _Job | None, screen_plan: dict | None
    ) -> _ScreenState:
        from netlab._screen_study import screen_report, screen_snapshot

        report: dict = {}
        entries = []
        plan = None
        if screen_plan is not None:
            plan = screen_plan["sha256"]
            self._check_artifact(project, screen_plan["artifact"])
            report = screen_plan["report"]
            expected = tuple(name for name, *_ in screen_plan["records"])
            for name, location, receipt, coordinates in screen_plan["records"]:
                path = Path(normpath(location))
                if not path.is_relative_to(project.path) or receipt is None:
                    continue
                try:
                    artifact = self._artifact(
                        project, path.relative_to(project.path).parts
                    )
                except (WorkspaceError, OSError):
                    continue
                entries.append((name, artifact, None, receipt, coordinates))
        else:
            selected_job = job is not None and bool(job.rows)
            if selected_job:
                report = dict(job.screen_report)
                plan = job.plan_sha256
                expected = tuple(job.rows)
                opened = [
                    self._rows[row["id"]]
                    for row in job.rows.values()
                    if row["id"] in self._rows
                ]
            else:
                opened = list(self._rows.values())
                expected = tuple(dict.fromkeys(row.name for row in opened))
            for row in opened:
                try:
                    artifact = self._artifact(project, row.path)
                except (WorkspaceError, OSError):
                    continue
                if artifact.parent == row.parent and row.revision is not None:
                    entries.append(
                        (
                            row.name,
                            artifact,
                            row.revision,
                            row.summary.get("content_sha256"),
                            {},
                        )
                    )
        reading_report = screen_report(report)
        if reading_report != self._screen_reading_report:
            self._screen_rows.clear()
            self._screen_reading_report = reading_report
        if not self._screen_reader or not self._screen_reader.is_alive():
            active = {entry[1] for entry in entries}
            self._screen_rows = {
                key: value for key, value in self._screen_rows.items() if key in active
            }
            pending = tuple(
                entry for entry in entries if entry[1] not in self._screen_rows
            )
            if pending:
                thread = Thread(
                    target=self._prepare_screen_rows,
                    args=(project, pending, reading_report),
                    daemon=True,
                )
                thread.start()
                self._screen_reader = thread
        summaries = {}
        artifacts = {}
        for name, artifact, revision, _, _ in entries:
            if (row := self._screen_rows.get(artifact)) is not None:
                summaries[name] = (
                    row
                    if row["revision"] is not None
                    else {
                        **row,
                        "revision": self._revision(
                            artifact.relative, digest(repr(artifact.stamp).encode())
                        ),
                    }
                )
                if row["revision"] is not None:
                    artifacts[row["revision"]] = (
                        artifact,
                        revision or row["_file_sha256"],
                    )
        reading = any(artifact not in self._screen_rows for _, artifact, *_ in entries)
        running = reading or (
            job is not None and job.status in {"running", "cancelling"}
        )
        snapshot = screen_snapshot(
            expected,
            [summaries[name]["revision"] for name in expected if name in summaries],
            report,
        )
        return _ScreenState(
            snapshot, summaries, expected, report, artifacts, running, plan
        )

    def _check_screen_artifacts(
        self, project: ProjectFiles, state: _ScreenState
    ) -> None:
        for artifact, _ in state.artifacts.values():
            try:
                self._check_artifact(project, artifact, run=True)
            except (WorkspaceError, OSError) as error:
                raise _changed_run().for_file(artifact.path) from error

    def _study_source_id(self, project: ProjectFiles, location: str) -> str | None:
        path = Path(normpath(location))
        if path.is_absolute():
            if not path.is_relative_to(project.path):
                return None
            path = path.relative_to(project.path)
        relative = path.parts
        entry = _Entry(relative, "model")
        if entry not in self._entry_ids:
            return None
        try:
            if project.kind(relative) == entry.kind:
                return self._entry_ids[entry]
        except (WorkspaceError, OSError):
            pass
        return None

    def _screen_case(
        self, project: ProjectFiles, request: dict, state: _ScreenState
    ) -> dict:
        from netlab._screen_study import screen_title, screen_variant

        revision = _text(request["ref"].get("record_revision"), limit=128)
        if revision not in state.artifacts:
            raise WorkspaceError("Records changed", code="conflict", status=409)
        name, summary = next(
            (name, row)
            for name, row in state.summaries.items()
            if row["revision"] == revision
        )
        artifact, digest = state.artifacts[revision]
        row = _Row(artifact.relative, name, {}, digest, artifact.parent)
        options = {
            **request,
            "snapshot": state.snapshot,
            "title": screen_title(
                state.report, _text(request["ref"].get("question")), state.expected
            ),
            "variant": screen_variant(
                name, summary["coordinates"], state.report.get("axis")
            ),
        }
        result = self._read_run_artifact(project, row, "screen_case", options)
        return {**result, "progress": state.progress}

    def screen_case(self, body: object) -> dict:
        return self._screen_view("case", body)

    def screen_study(self, body: object) -> dict:
        return self._screen_view("study", body)

    def screen_table(self, body: object) -> dict:
        return self._screen_view("table", body)

    def _row_label(self, row: _Row) -> str:
        """Name an open run, with its file when another open run has the same name."""
        if sum(other.name == row.name for other in self._rows.values()) < 2:
            return row.name
        return f"{row.name} · {'/'.join(row.path)}"

    def _view_run(self, row_id: object, operation: str, *selection: Any) -> dict:
        key = _text(row_id)
        project, row = self._row(key)
        return self._read_run_artifact(project, row, operation, *selection, row_id=key)

    def _view_case(
        self,
        body: object,
        operation: str,
        options: frozenset[str],
        required: frozenset[str] = frozenset(),
    ) -> dict:
        request = _body(body, _CASE | required, options)
        return self._view_run(
            request["row_id"],
            operation,
            _text(request["question"]),
            _index(request["case_index"]),
            _options(request, required | options),
        )

    def case_view(self, body: object) -> dict:
        return self._view_case(body, "case", _CASE_OPTIONS)

    def cases_view(self, body: object) -> dict:
        request = _body(body, {"row_id", "question"}, _ROW_OPTIONS)
        return self._view_run(
            request["row_id"],
            "case_rows",
            _text(request["question"]),
            _options(request, _ROW_OPTIONS),
        )

    def sites_view(self, body: object) -> dict:
        return self._view_case(body, "sites", frozenset({"with_map"}))

    def objects_view(self, body: object) -> dict:
        return self._view_case(body, "objects", _OBJECT_OPTIONS)

    def facts_view(self, body: object) -> dict:
        return self._view_case(body, "facts", _FACT_OPTIONS, _SECTION)

    def time_view(self, body: object) -> dict:
        request = _body(
            body,
            {"row_id", "question", "study_index", "run_index"},
            {"direction", "list_directions"},
        )
        return self._view_run(
            request["row_id"],
            "time",
            _text(request["question"]),
            _index(request["study_index"]),
            _index(request["run_index"]),
            request.get("direction"),
            request.get("list_directions", False),
        )

    def focus_view(self, body: object) -> dict:
        request = _body(body, {"row_id", "record_revision", "operation", "selection"})
        row_id = _text(request["row_id"])
        revision = _text(request["record_revision"])
        operation = request["operation"]
        if operation not in ("find_time", "restore"):
            raise WorkspaceError("Unknown focus operation.")
        try:
            project, row = self._row(row_id)
            if row.revision is None or revision != self._revision(
                row.path, row.revision
            ):
                raise _invalid_run()
            result = self._read_run_artifact(
                project, row, "focus", operation, request["selection"], row_id=row_id
            )
        except WorkspaceError as error:
            if error.code == "snapshot_failed":
                raise _invalid_run() from error
            if error.opening_lost:
                raise _invalid_run(opening_lost=error.opening_lost) from None
            raise
        if result["content_sha256"] != row.summary.get("content_sha256"):
            raise WorkspaceError(
                "The checked view has a different identity.", code="failed", status=500
            )
        return {**result, "row_id": row_id, "record_revision": revision}

    def _source_view(
        self, key: str, entry: _Entry, content: bytes, sha256: str
    ) -> dict:
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError as error:
            raise WorkspaceError("The source is not valid UTF-8.") from error
        return {
            "id": key,
            "name": entry.relative[-1],
            "source": str(self._project.path.joinpath(*entry.relative)),
            "kind": entry.kind,
            "text": text,
            "revision": self._revision(entry.relative, sha256),
            "sha256": f"sha256:{sha256}",
        }

    def source(self, body: object) -> dict:
        request = _body(body, {"id"}, {"operation"})
        with self._reading(request.get("operation")) as stop:
            self._close_run_reader()
            with self._changed:
                entry = self._entry(request["id"], "model", "recipe")
                project = self._project
                artifact = self._artifact(project, entry.relative)
            result = inspect("source", artifact, closing=self._closing, cancel=stop)
            with self._changed:
                self._check_artifact(project, artifact)
                sha256 = result["sha256"]
                return {
                    **result,
                    "id": request["id"],
                    "name": entry.relative[-1],
                    "source": str(artifact.path),
                    "kind": entry.kind,
                    "revision": self._revision(entry.relative, sha256),
                    "sha256": f"sha256:{sha256}",
                }

    def _revision(self, path: Relative, sha256: str) -> str:
        message = fsencode("/".join(path)) + b"\x00" + bytes.fromhex(sha256)
        return keyed_digest(self._revision_key, message, "sha256").hex()

    def input_revision(self, body: object) -> dict:
        request = _body(body, {"id"}, frozenset({"study"}))
        asked = request.get("study", False)
        if type(asked) is not bool:
            raise WorkspaceError("The study field must be true or false.")
        with self._changed:
            entry = self._entry(request["id"], "model", "input", "recipe")
            project = self._project
            artifact = self._artifact(project, entry.relative)
        operation = "input" if asked else "revision"
        result = inspect(operation, artifact, closing=self._closing)
        with self._changed:
            self._check_artifact(project, artifact)
            return {
                "id": request["id"],
                "revision": self._revision(entry.relative, result["sha256"]),
                **({"study": result["study"]} if asked else {}),
            }

    def _selected_entries(self, values: object, *kinds: str) -> list[_Entry]:
        return [self._entry(value, *kinds) for value in _items(values, MAX_INPUTS)]

    def _selected_revisions(
        self, values: object, *kinds: str
    ) -> list[tuple[_Entry, str]]:
        selections = []
        for value in _items(values, MAX_INPUTS):
            item = _body(value, {"id", "revision"})
            selections.append(
                (self._entry(item["id"], *kinds), _text(item["revision"]))
            )
        return selections

    def _auxiliary(self, request: dict) -> tuple[list[tuple[_Entry, str]], ...]:
        return (
            self._selected_revisions(request.get("inputs", []), "model", "input"),
            self._selected_revisions(request.get("libraries", []), "model"),
            self._selected_revisions(request.get("results", []), "model"),
        )

    def _input_paths(
        self,
        selections: list[tuple[_Entry, str | None]],
        *,
        roles: dict[Relative, set[str]] | None = None,
        project: ProjectFiles | None = None,
        cancel: Event | None = None,
    ) -> dict[Path, str]:
        roles = {} if roles is None else roles
        paths: dict[Relative, str | None] = {}
        for entry, version in selections:
            if paths.setdefault(entry.relative, version) != version:
                selected_roles = roles.get(entry.relative, set())
                raise WorkspaceError(
                    "Choose one version of the source for this operation.",
                    code="conflict",
                    issues=(
                        _input_change_issues(
                            entry.relative, selected_roles, conflicting_revisions=True
                        )
                        if len(selected_roles) > 1
                        else []
                    ),
                    status=409,
                )
        if len(paths) > MAX_INPUTS:
            raise WorkspaceError("Too many files were selected as inputs.")
        allowed = {}
        with self._changed:
            project = self._project if project is None else project
            if project is not self._project:
                raise _unknown("project")
            artifacts = [self._artifact(project, path) for path in paths]
        revisions = inspect(
            "revisions", tuple(artifacts), closing=self._closing, cancel=cancel
        )["sha256"]
        with self._changed:
            for (path, version), item, found in zip(
                paths.items(), artifacts, revisions, strict=True
            ):
                self._check_artifact(project, item)
                if version is not None and self._revision(path, found) != version:
                    raise WorkspaceError(
                        "The source changed. Reopen it before continuing.",
                        code="conflict",
                        issues=_input_change_issues(path, roles.get(path, set())),
                        status=409,
                    )
                allowed[project.path.joinpath(*path)] = found
        return allowed

    def _editor_job(
        self,
        request: dict,
        entry: _Entry,
        project: ProjectFiles,
        *,
        cancel: Event | None = None,
    ):
        from netlab import ModelJob

        with self._changed:
            if project is not self._project:
                raise _unknown("project")
            auxiliary = self._auxiliary(request)
        steps, libraries, results = auxiliary
        primary = project.path.joinpath(*entry.relative)
        job = ModelJob(
            "preview",
            primary,
            primary,
            libraries=tuple(
                project.path.joinpath(*item.relative) for item, _ in libraries
            ),
            results=tuple(project.path.joinpath(*item.relative) for item, _ in results),
        )
        roles: dict[Relative, set[str]] = {}
        for role, selection in zip(_AUXILIARY_ROLES, auxiliary, strict=True):
            for dependency, _ in selection:
                if dependency.relative != entry.relative:
                    roles.setdefault(dependency.relative, set()).add(role)
        inputs = self._input_paths(
            [(entry, _text(request["revision"])), *steps, *libraries, *results],
            roles=roles,
            project=project,
            cancel=cancel,
        )
        return job, inputs, auxiliary

    def _inspect_draft(
        self,
        body: object,
        operation: str,
        options: frozenset[str],
        required: frozenset[str] = frozenset(),
        *,
        inspection: object = None,
    ) -> dict:
        """Read a draft with the same checked bindings for the preview and its pages."""
        request = _body(body, _DRAFT | required, _AUXILIARY | options)
        data = _source_bytes(request["text"])
        choices = _options(request, required | options)
        if "row" in choices:
            _index(choices["row"])
        values: tuple = (choices,)
        with self._reading(inspection) as stop:
            with self._changed:
                project = self._project
                entry = self._entry(request["id"], "model", "recipe")
            job, inputs, auxiliary = self._editor_job(
                request, entry, project, cancel=stop
            )
            with self._changed:
                _check_cancelled(stop)
                if (
                    self._project is not project
                    or self._entries.get(request["id"]) != entry
                ):
                    raise _unknown("file")
                if operation == "preview":
                    provenance: dict = {
                        "source": {
                            "id": request["id"],
                            "kind": entry.kind,
                            "source": str(project.path.joinpath(*entry.relative)),
                            "revision": request["revision"],
                            "sha256": f"sha256:{digest(data)}",
                        }
                    }
                    for role, selection in zip(
                        _AUXILIARY_ROLES, auxiliary, strict=True
                    ):
                        bindings = []
                        for dependency, revision in selection:
                            path = project.path.joinpath(*dependency.relative)
                            bindings.append(
                                {
                                    "id": self._entry_ids[dependency],
                                    "source": str(path),
                                    "revision": revision,
                                    "sha256": f"sha256:{inputs[path]}",
                                }
                            )
                        provenance[role] = bindings
                    values = (provenance, *values)
            self._close_run_reader()
            result = inspect(
                operation,
                data,
                job,
                inputs,
                *values,
                source=project.path.joinpath(*entry.relative),
                closing=self._closing,
                cancel=stop,
            )
            with self._changed:
                _check_cancelled(stop)
                if (
                    self._closing.is_set()
                    or self._project is not project
                    or self._entries.get(request["id"]) != entry
                ):
                    raise _unknown("file")
            return result

    def preview(self, body: object, *, inspection: object = None) -> dict:
        return self._inspect_draft(
            body, "preview", frozenset({"focus", "row"}), inspection=inspection
        )

    def preview_objects(self, body: object) -> dict:
        return self._inspect_draft(body, "preview_objects", _OBJECT_OPTIONS | {"row"})

    def preview_facts(self, body: object) -> dict:
        return self._inspect_draft(
            body, "preview_facts", _FACT_OPTIONS | {"row"}, _SECTION
        )

    def save(self, body: object) -> dict:
        from netlab import ModelJob

        creating = isinstance(body, dict) and "name" in body
        request = _body(
            body,
            {"name", "text", "new_model_prefix"}
            if creating
            else {"id", "text", "revision"},
            _AUXILIARY if not creating else frozenset(),
        )
        data = _source_bytes(request["text"])
        with self._changed:
            self._require_idle()
            project = self._project
            if creating:
                name = _text(request["name"], limit=255)
                if (
                    self._single is not None
                    or not simple_name(name)
                    or file_kind(name) != "model"
                ):
                    raise WorkspaceError(
                        "Choose a new model name in an open project folder."
                    )
                expected_prefix = request["new_model_prefix"]
                if not isinstance(expected_prefix, str):
                    raise WorkspaceError("Expected a new model destination prefix.")
                if expected_prefix != self._new_model_prefix():
                    raise WorkspaceError(
                        "The destination folder changed. Return to the intended folder and try again.",
                        code="conflict",
                        status=409,
                    )
                entry = _Entry((*self._folder, name), "model")
                primary = project.path.joinpath(*entry.relative)
                job = ModelJob("preview", primary, primary)
                inputs = (primary,)
                revision = None
            else:
                entry = self._entry(request["id"], "model", "recipe")
                if entry.relative in self._verified_files:
                    self._unverify_plan(
                        "An original input is being edited. Verify the plan again."
                    )
                job, inputs, _ = self._editor_job(request, entry, project)
                revision = inputs[project.path.joinpath(*entry.relative)]
            name = str(project.path.joinpath(*entry.relative))
            parent = project.parent_identity(entry.relative)
        if not self._reader.acquire(blocking=False):
            raise _busy()
        try:
            self._close_run_reader()
            study = inspect(
                "validate",
                data,
                job,
                inputs,
                source=Path(name),
                closing=self._closing,
            )["study"]
            with self._changed:
                self._require_idle()
                if self._project is not project:
                    raise _unknown("file")
                if entry not in self._entry_ids and len(self._entries) >= MAX_FILES:
                    raise WorkspaceError(
                        "Too many files have been opened in this workspace."
                    )
                try:
                    current_project = ProjectFiles(project.path)
                except WorkspaceError as error:
                    raise WorkspaceError(
                        f"The project folder {project.path} is unavailable.",
                        code="conflict",
                        status=409,
                    ) from error
                try:
                    if current_project.identity != project.identity:
                        raise WorkspaceError(
                            f"The project folder {project.path} changed.",
                            code="conflict",
                            status=409,
                        )
                finally:
                    current_project.close()
                project.save(entry.relative, data, revision, parent=parent)
                if entry.relative in self._verified_files:
                    self._unverify_plan(
                        "An original input was saved. Verify the plan again."
                    )
                item = self._entry_view(entry)
                if creating and self._folder == entry.relative[:-1]:
                    self._visible.append(item)
                    self._visible.sort(
                        key=lambda file: (file["kind"] != "folder", file["name"])
                    )
                view = self._source_view(item["id"], entry, data, digest(data))
                return {**view, "study": study}
        finally:
            self._reader.release()

    def _require_idle(self) -> None:
        with self._progress:
            if self._closing.is_set() or (
                self._job is not None and self._job.status not in _TERMINAL
            ):
                raise _busy()

    def _open_example(self, example: str) -> None:
        examples = _examples()
        if example not in examples.EXAMPLES:
            raise _unknown("example")
        if not self._reader.acquire(blocking=False):
            raise _busy()
        try:
            self._close_run_reader()
            with self._changed:
                self._require_idle()
                home = ProjectFiles(Path.home())
                try:
                    examples_parent = home.example_parent()
                    try:
                        copy = examples_parent.new_directory(example)
                    finally:
                        examples_parent.close()
                finally:
                    home.close()
                try:
                    directory = copy.path
                    demo = examples.make_example(example, directory)
                except (OSError, ValueError) as error:
                    raise WorkspaceError(str(error)) from error
                finally:
                    copy.close()
                self._activate(directory)
                self._name = examples.EXAMPLES[example]
                authorized = self._input_paths(
                    [
                        (_Entry(path.relative_to(directory).parts, "model"), None)
                        for path in demo.inputs
                    ]
                )
                jobs = tuple(
                    replace(job, workers=1, timeout=SOLVE_SECONDS) for job in demo.jobs
                )
                self._launch(
                    jobs, authorized, demo.report, BUILD_SECONDS, demo.selection, None
                )
        finally:
            self._reader.release()

    def _start_study(self, body: object) -> dict:
        """Run every row a study file declares, with the readings it selects."""
        from netlab import ModelJob

        request = _body(
            body,
            {"id", "revision"},
            _AUXILIARY | frozenset({"timeout", "build_timeout"}),
        )
        timeout = _solve_deadline(request.get("timeout", SOLVE_SECONDS))
        build_timeout = _deadline(
            request.get("build_timeout", BUILD_SECONDS), BUILD_SECONDS
        )
        with self._changed:
            self._require_idle()
            entry = self._entry(request["id"], "model", "recipe")
            study, inputs, _ = self._editor_job(request, entry, self._project)
            declared = inspect(
                "study_rows",
                study,
                inputs,
                source=study.output,
                closing=self._closing,
            )
            rows = declared["rows"]
            if rows is None:
                raise WorkspaceError("This file declares no study or recipe.")
            if len(rows) > MAX_ROWS:
                raise WorkspaceError(
                    f"The study has {len(rows)} rows. The workspace runs at most "
                    f"{MAX_ROWS}. Use netlab run {entry.relative[-1]}."
                )
            study = replace(study, workers=1, timeout=timeout)
            jobs = tuple(
                ModelJob(row["name"], study.model, study.output) for row in rows
            )
            result = self._launch(
                jobs,
                inputs,
                declared["report"],
                build_timeout,
                {},
                None,
                study=study,
            )
            session, self._run_session = self._run_session, None
        if session is not None:
            session.reader.close()
        return result

    def start(self, body: object) -> dict:
        from netlab import ModelJob

        if isinstance(body, dict) and "study" in body:
            return self._start_study(_body(body, {"study"})["study"])
        request = _body(body, {"rows"}, frozenset({"report"}))
        submitted = _items(request["rows"], MAX_ROWS)
        if not submitted:
            raise WorkspaceError("Choose at least one source to run.")
        report = request.get("report")
        if report is not None and not isinstance(report, dict):
            raise WorkspaceError("The report must be an object.")
        with self._changed:
            self._require_idle()
            jobs, grants, names, build_limits = [], [], set(), set()
            submitted_settings = {}
            views = import_module("netlab.views")
            for value in submitted:
                row = _body(
                    value,
                    {"id", "name", "revision"},
                    frozenset(
                        {
                            "inputs",
                            "libraries",
                            "results",
                            "questions",
                            "coordinates",
                            "settings",
                            "timeout",
                            "build_timeout",
                        }
                    ),
                )
                entry = self._entry(row["id"], "model", "recipe")
                version = _text(row["revision"])
                primary = self._project.path.joinpath(*entry.relative)
                name = _text(row["name"], limit=256)
                if name in names:
                    raise WorkspaceError("Each row needs a distinct name.")
                names.add(name)
                steps, libraries, results = self._auxiliary(row)
                grants.extend([(entry, version), *steps, *libraries, *results])
                recipe = entry.kind == "recipe"
                settings = _row_settings(row.get("settings", {}), views)
                submitted_settings[name] = frozenset(settings)
                jobs.append(
                    ModelJob(
                        name,
                        {} if recipe else primary,
                        primary,
                        libraries=tuple(
                            self._project.path.joinpath(*item.relative)
                            for item, _ in libraries
                        ),
                        results=tuple(
                            self._project.path.joinpath(*item.relative)
                            for item, _ in results
                        ),
                        names=tuple(
                            _text(question)
                            for question in _items(row.get("questions", []), 128)
                        ),
                        coordinates=_decode(
                            views.decode_coordinates, row.get("coordinates", {})
                        ),
                        workers=1,
                        timeout=_solve_deadline(row.get("timeout", SOLVE_SECONDS)),
                        recipe=primary if recipe else (),
                        **settings,
                    )
                )
                build_limits.add(
                    _deadline(row.get("build_timeout", BUILD_SECONDS), BUILD_SECONDS)
                )
            if len(build_limits) != 1:
                raise WorkspaceError("Use the same build deadline for all rows.")
            if report is not None:
                report = _decode_report(report, views)
            result = self._launch(
                tuple(jobs),
                self._input_paths(grants),
                report,
                build_limits.pop(),
                {},
                submitted_settings,
            )
            session, self._run_session = self._run_session, None
        if session is not None:
            session.reader.close()
        return result

    def _launch(
        self,
        jobs: tuple,
        inputs: dict[Path, str],
        report: dict | None,
        build_timeout: float,
        selection: dict,
        submitted_settings: dict[str, frozenset[str]] | None,
        study: ModelJob | None = None,
    ) -> dict:
        from netlab._screen_study import screen_report

        if not 0 < len(jobs) <= MAX_ROWS:
            raise WorkspaceError("The batch exceeds the workspace row limit.")
        folder = self._project.new_directory("results")
        try:
            if self._single is None:
                self._list(self._folder)
        except BaseException:
            folder.close()
            raise
        view = _Job(
            {
                j.row: {
                    "id": token_urlsafe(),
                    "name": j.row,
                    "stage": None,
                    "state": "pending",
                    "status": None,
                }
                for j in jobs
            },
            str(folder.path),
            previous_rows=tuple(
                row
                for row in self._rows.values()
                if row.parent is not None and row.revision is not None
            ),
            screen_report={
                **screen_report(report or {}),
                "coordinates": {job.row: job.coordinates for job in jobs},
            },
        )
        self._rows.clear()
        self._selection = self._plan = None
        if self._screen_current is not None:
            self._screen_previous = replace(self._screen_current, running=False)
            self._screen_current = None
        self._screen_plan = None
        self._plan_stamp = None
        self._verified_files.clear()
        with self._progress:
            self._job = view
        thread = Thread(
            target=self._run,
            args=(
                view,
                jobs,
                inputs,
                # Each row of a study resolves the report of its own file.
                report if study is None else None,
                build_timeout,
                selection,
                submitted_settings,
                folder,
                study,
            ),
            daemon=True,
        )
        try:
            thread.start()
        except RuntimeError as error:
            folder.close()
            with self._progress:
                self._restore_previous_rows(view)
                view.status = "failed"
                view.reason = f"The local batch could not start: {error}"
                view.revision += 1
                self._progress.notify_all()
            self._thread = None
        else:
            self._thread = thread
        with self._progress:
            return view.snapshot()

    def _restore_previous_rows(self, job: _Job) -> None:
        # A fresh grant still checks the saved parent and file revision on read.
        paths = {row.path for row in self._rows.values()}
        for row in job.previous_rows:
            if len(self._rows) >= MAX_ROWS:
                break
            if row.path not in paths:
                self._rows[token_urlsafe()] = row
                paths.add(row.path)
        job.previous_rows = ()

    def _run(
        self,
        job: _Job,
        jobs: tuple,
        inputs: dict[Path, str],
        report: dict | None,
        build_timeout: float,
        selection: dict,
        submitted_settings: dict[str, frozenset[str]] | None,
        folder: ProjectFiles,
        study: ModelJob | None,
    ) -> None:
        plan = initial_selection = None
        status, reason = "failed", "The local batch stopped before completion."
        timed_out = False
        try:
            output_parent = folder.identity
            pending = tuple(
                replace(item, output=folder.path / f"{index + 1}.run.json")
                for index, item in enumerate(jobs)
            )
            outputs = {item.row: item.output.name for item in pending}
            with run_batch(
                pending,
                inputs,
                report,
                build_timeout,
                plan_path=folder.path / "plan.json",
                output_parent=output_parent,
                submitted_settings=submitted_settings,
                selection=selection,
                study=study,
                cancel=job.stop,
            ) as updates:
                for kind, data in updates:
                    if kind == "event":
                        chosen = self._job_event(
                            job, outputs, folder.path.name, output_parent, *data
                        )
                        if chosen is not None:
                            initial_selection = chosen
                    elif kind == "plan":
                        plan = self._publish_plan(
                            job, folder.path.name, output_parent, data, inputs
                        )
                    else:
                        status, reason = kind, data
        except (ValueError, OSError) as error:
            status, reason = "failed", str(error)
            timed_out = isinstance(error, WorkspaceError) and error.code == "timeout"
        except Exception:
            status, reason = "failed", "The local batch could not be completed."
        finally:
            folder.close()
            with self._changed, self._progress:
                self._restore_previous_rows(job)
                if initial_selection is not None:
                    self._selection = initial_selection
                if plan is not None:
                    self._plan = plan
                    self._plan_stamp = None
                    self._verified_files.clear()
                if timed_out:
                    for row in job.rows.values():
                        if row["state"] not in {"published", "cancelled"}:
                            row.update(stage=None, state="unfinished", status="timeout")
                job.status, job.reason = status, reason
                job.revision += 1
                self._progress.notify_all()

    def _job_event(
        self,
        job: _Job,
        outputs: dict,
        folder: str,
        parent: tuple[int, int],
        name: str,
        stage: str | None,
        state: str,
        status: str | None,
        summary: dict | None,
        chosen: dict | None,
        revision: str | None,
    ) -> dict | None:
        published = None
        if state == "published":
            path = (folder, outputs[name])
            published = _Row(
                path, name, summary or {"status": status}, revision, parent
            )
        with self._changed, self._progress:
            row = job.rows[name]
            row.update(stage=stage, state=state, status=status)
            if published is not None:
                job.previous_rows = ()
                self._rows[row["id"]] = published
            job.revision += 1
            self._progress.notify_all()
            return {"row_id": row["id"], **chosen} if chosen is not None else None

    def _publish_plan(
        self,
        job: _Job,
        folder: str,
        parent: tuple[int, int],
        sha256: str,
        inputs: dict[Path, str],
    ) -> dict:
        path = (folder, "plan.json")
        with self._changed:
            project = self._project
            artifact = self._artifact(project, path)
        changed = WorkspaceError(
            "The published plan changed before it could be retained."
        )
        if artifact.parent != parent:
            raise changed
        result = inspect("plan", artifact, closing=self._closing)
        if result["revision"] != sha256:
            raise changed
        with self._changed:
            self._check_artifact(project, artifact)
            # The plan names the questions of the metrics and the coordinates of the
            # rows. Its folder is no title for a study that was run from its source.
            report = result["screen"]["report"]
            job.screen_report = {k: v for k, v in report.items() if k != "title"}
            job.plan_sha256 = sha256
            plan = {
                "plan_id": self._entry_view(_Entry(path, "plan"))["id"],
                "name": "/".join(path),
                "status": "published",
                "reason": None,
                "files_consistent": False,
                "independent_sha256_matched": None,
                "sha256": sha256,
                "record_ids": [
                    self._entry_view(_Entry(row.path, "run"))["id"]
                    for row in self._rows.values()
                    if row.path[:1] == (folder,)
                ],
                "input_ids": [
                    self._entry_view(
                        _Entry(
                            source.relative_to(self._project.path).parts,
                            file_kind(source.name) or "input",
                        )
                    )["id"]
                    for source in inputs
                ],
            }
            if len(self._pins) >= MAX_ROWS:
                del self._pins[next(iter(self._pins))]
            self._pins[path] = plan
        return plan

    def _unverify_plan(self, reason: str) -> None:
        if self._plan is not None and self._plan["status"] == "verified":
            self._plan.update(
                status="unverified", reason=reason, files_consistent=False
            )
        self._verified_files.clear()

    def _invalidate_changed_file(self, path: Relative, stamp: FileStamp | None) -> None:
        expected = self._verified_files.get(path)
        if expected is not None and stamp != expected:
            if self._plan is not None and self._plan["name"] == "/".join(path):
                self._plan["independent_sha256_matched"] = None
            change = "changed" if stamp is not None else "could not be read"
            self._unverify_plan(
                f"Checked file {'/'.join(path)!r} {change}. Verify the plan again."
            )

    def _artifact(self, project: ProjectFiles, path: Relative) -> Artifact:
        try:
            artifact = project.artifact(path)
        except WorkspaceError as error:
            self._invalidate_changed_file(path, None)
            updated = error.for_file(project.path.joinpath(*path))
            if updated is error:
                raise
            raise updated from error
        except OSError:
            self._invalidate_changed_file(path, None)
            raise
        self._invalidate_changed_file(path, artifact.stamp)
        return artifact

    def _check_artifact(
        self, project: ProjectFiles, artifact: Artifact, *, run: bool = False
    ) -> None:
        if project is not self._project or self._closing.is_set():
            raise _unknown("project")
        try:
            artifact.check()
        except WorkspaceError as error:
            self._invalidate_changed_file(artifact.relative, None)
            if run and error.code == "conflict":
                raise _changed_run().for_file(artifact.path) from error
            updated = error.for_file(artifact.path)
            if updated is error:
                raise
            raise updated from error
        except OSError:
            self._invalidate_changed_file(artifact.relative, None)
            raise

    def _check_verified_files(self) -> None:
        for path in tuple(self._verified_files):
            try:
                artifact = self._artifact(self._project, path)
                artifact.check()
            except (WorkspaceError, OSError):
                self._invalidate_changed_file(path, None)
                break
            if not self._verified_files:
                break

    def _select_plan(self, path: Relative, plan_id: str) -> None:
        pin = self._pins.get(path)
        prior = self._plan
        self._plan = {
            **(pin or {}),
            **(prior if prior is not None and prior["plan_id"] == plan_id else {}),
            "plan_id": plan_id,
            "name": "/".join(path),
            "status": "unverified",
            "reason": None,
            "files_consistent": False,
            "independent_sha256_matched": None,
        }
        self._screen_plan = None
        self._verified_files.clear()

    def _remember_plan_stamp(self, artifact: Artifact, revision: str) -> None:
        assert self._plan is not None
        self._plan_stamp = artifact.stamp
        pin = self._pins.get(artifact.relative)
        if pin is not None and pin["sha256"] == revision:
            self._plan["sha256"] = revision
        else:
            self._plan.pop("sha256", None)

    def _forget_stale_plan(self, stamp: FileStamp) -> None:
        if self._plan_stamp is not None and stamp != self._plan_stamp:
            assert self._plan is not None
            self._plan.pop("summary", None)
            self._plan.pop("sha256", None)

    def _plan_error(
        self,
        project: ProjectFiles,
        plan_id: str,
        error: WorkspaceError,
        *,
        independent: bool = False,
    ) -> None:
        with self._changed:
            if (
                self._project is project
                and self._plan is not None
                and self._plan["plan_id"] == plan_id
            ):
                self._plan["reason"] = error.message
                if independent and error.code == "plan_digest_mismatch":
                    self._plan["independent_sha256_matched"] = False

    def compare(self, body: object) -> dict:
        request = _body(body, {"plan_id"}, {"expected_sha256", "operation"})
        independent = "expected_sha256" in request
        with self._reading(request.get("operation")) as stop:
            self._close_run_reader()
            with self._changed:
                project = self._project
                entry = self._entry(request["plan_id"], "plan")
                if self._single is not None:
                    raise WorkspaceError(
                        "Open the project folder to compare its plan and files."
                    )
                pin = self._pins.get(entry.relative)
                self._select_plan(entry.relative, request["plan_id"])
                expected = request.get(
                    "expected_sha256", None if pin is None else pin["sha256"]
                )
            try:
                with self._changed:
                    artifact = self._artifact(project, entry.relative)
                    self._forget_stale_plan(artifact.stamp)
                if (independent or expected is not None) and (
                    not isinstance(expected, str)
                    or fullmatch("[0-9a-f]{64}", expected) is None
                ):
                    raise WorkspaceError(
                        "Enter a plan SHA-256 with 64 lowercase hex digits."
                    )
                result = inspect(
                    "compare",
                    artifact,
                    expected,
                    closing=self._closing,
                    cancel=stop,
                    memory=COMPARE_MEMORY,
                    seconds=COMPARE_SECONDS,
                )
                with self._changed:
                    self._check_artifact(project, artifact)
                    assert self._plan is not None
                    self._plan.update(
                        summary=result["plan"],
                        status="verified",
                        reason=None,
                        files_consistent=True,
                        independent_sha256_matched=True if independent else None,
                    )
                    self._remember_plan_stamp(artifact, result["revision"])
                    self._verified_files = {
                        tuple(path): tuple(stamp) for path, stamp in result["files"]
                    }
                    self._check_verified_files()
                    if self._plan["status"] != "verified":
                        raise WorkspaceError(
                            self._plan["reason"], code="conflict", status=409
                        )
                    return {
                        **result["comparison"],
                        "files_consistent": self._plan["files_consistent"],
                        "independent_sha256_matched": self._plan[
                            "independent_sha256_matched"
                        ],
                    }
            except WorkspaceError as error:
                self._plan_error(
                    project, request["plan_id"], error, independent=independent
                )
                raise

    def job_snapshot(
        self, id: str, *, after: int | None = None, timeout: float = 0
    ) -> dict | None:
        with self._progress:
            job = self._job
            if job is None or job.id != id:
                raise _unknown("job")
            if after is not None:
                self._progress.wait_for(
                    lambda: self._closing.is_set()
                    or job.revision > after
                    or job.status in _TERMINAL,
                    timeout=min(max(timeout, 0), 15),
                )
                if job.revision <= after:
                    return None
            return job.snapshot()

    def cancel(self, id: str) -> dict:
        with self._progress:
            job = self._job
            if job is None or job.id != id:
                raise _unknown("job")
            if job.status == "running":
                job.status = "cancelling"
                job.stop.set()
                job.revision += 1
                self._progress.notify_all()
            return job.snapshot()

    def close(self) -> None:
        with self._changed, self._progress:
            if self._closing.is_set():
                return
            self._closing.set()
            if self._inspection is not None:
                self._inspection.stop.set()
            if self._job is not None:
                self._job.stop.set()
            self._progress.notify_all()
        if self._thread is not None:
            self._thread.join()
        if self._screen_reader is not None:
            self._screen_reader.join()
        with self._reader:
            self._close_run_reader()
            if project := getattr(self, "_project", None):
                project.close()


def open_workspace(project: Path | None) -> Workspace:
    workspace = Workspace()
    try:
        if project is None:
            workspace._open_example("shared")
        else:
            workspace._activate(project)
            if workspace._single is not None:
                (key,) = workspace._entries
                if workspace._single.kind in ("run", "plan"):
                    workspace.open_file({"id": key})
        return workspace
    except BaseException:
        workspace.close()
        raise
