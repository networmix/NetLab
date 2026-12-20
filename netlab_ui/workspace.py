"""The local project and checked evidence behind the visual client."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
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
from tempfile import TemporaryDirectory
from threading import Condition, Event, Lock, Thread
from typing import TYPE_CHECKING, Any, BinaryIO

from ._inspection import inspect
from ._job_runner import run_batch
from ._project_files import (
    MAX_ARTIFACT,
    MAX_SOURCE,
    ProjectFiles,
    Relative,
    SnapshotWriteError,
    digest,
    file_kind,
    simple_name,
)
from .errors import WorkspaceError

if TYPE_CHECKING:
    from ._inspection import RunReader

MAX_FILES = 4_096
MAX_INVENTORY = 512
MAX_ROWS = 32
MAX_INPUTS = 64
MAX_RECORD_SET = 128 * 1024 * 1024
BUILD_SECONDS = 30
SOLVE_SECONDS = 60
_TERMINAL = frozenset({"cancelled", "completed", "failed"})
_AUXILIARY_ROLES = ("inputs", "libraries", "results")
_AUXILIARY = frozenset(_AUXILIARY_ROLES)
_OBJECT_KINDS = frozenset({"physical", "node", "wire", "demand"})
_PAGE_FIELDS = frozenset({"offset", "limit"})
_FACT_SECTIONS = frozenset(
    {
        "causes",
        "down",
        "drop",
        "drained",
        "violations",
        "circuits",
        "demand_readings",
        "leaves",
        "load_scopes",
        "load_directions",
        "delay_within",
        "pairs",
    }
)

_FACT_FOCUS = {"segments": "physical", "carriers": "wire"}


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
    body: object, required: set[str], extra: frozenset[str] = frozenset()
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


def _boolean(value: object) -> bool:
    if type(value) is not bool:
        raise WorkspaceError("Expected a boolean in the request.")
    return value


def _focus(value: object) -> dict | None:
    if value is None:
        return None
    item = _body(value, {"kind", "id"})
    kind = _text(item["kind"])
    if kind not in _OBJECT_KINDS:
        raise WorkspaceError("Unknown topology object kind.")
    identity = item["id"]
    if kind == "wire":
        parts = _items(identity, 3)
        if len(parts) != 3:
            raise WorkspaceError(
                "A wire ID must contain its address and both endpoints."
            )
        return {"kind": kind, "id": [_text(part, limit=32 * 1024) for part in parts]}
    return {"kind": kind, "id": _text(identity, limit=32 * 1024)}


def _page_options(body: dict) -> dict:
    offset = _index(body.get("offset", 0))
    limit = _index(body.get("limit", 32))
    if not 1 <= limit <= 64:
        raise WorkspaceError("The page limit must be between 1 and 64.")
    return {"offset": offset, "limit": limit}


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
    key: tuple[ProjectFiles, Relative, tuple[int, int], str]
    reader: RunReader
    summary: dict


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
        self._changed = Lock()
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
        self._rows: dict[str, _Row] = {}
        self._selection: dict | None = None
        self._plan: dict | None = None
        self._plan_revision: str | None = None
        self._verified_files: dict[Relative, str] = {}
        self._pins: dict[Relative, dict] = {}
        self._job: _Job | None = None
        self._thread: Thread | None = None
        self._closing = Event()

    def _activate(self, path: Path) -> None:
        with _project_selection(path) as (project, single):
            entries = (
                [single]
                if single is not None
                else [_Entry((name,), kind) for name, kind in project.entries(())]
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
            self._plan_revision = None
            self._verified_files.clear()
            self._pins.clear()
            with self._progress:
                self._job = None
            self._visible = [self._entry_view(entry) for entry in entries]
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
        entries = [
            self._entry_view(_Entry((*folder, name), kind))
            for name, kind in self._project.entries(folder)
        ]
        if folder:
            entries.insert(0, self._entry_view(_Entry(folder[:-1], "folder"), ".."))
        self._folder = folder
        self._visible = entries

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
                    "name": row.name,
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
                },
                "files": deepcopy(self._visible),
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

    def _plan_artifact(
        self, project: ProjectFiles, path: Relative, plan_id: str
    ) -> tuple[dict, str]:
        if not self._reader.acquire(blocking=False):
            raise _busy()
        try:
            self._close_run_reader()
            with self._changed:
                if self._closing.is_set() or project is not self._project:
                    raise _unknown("file")
                data, revision = self._read_plan_snapshot(
                    path,
                    plan_id,
                    "Open the project folder and select the original inputs and run files to verify this plan.",
                )
                source = project.path.joinpath(*path)
            with TemporaryDirectory(prefix="netlab-view-") as directory:
                copied = Path(directory) / source.name
                copied.write_bytes(data)
                result = inspect(
                    "plan", copied, sources={copied: source}, closing=self._closing
                )
            return result, revision
        finally:
            self._reader.release()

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
    ) -> dict:
        from ._inspection import RunReader

        if not self._reader.acquire(blocking=False):
            raise _busy()
        try:
            parent = row.parent
            if parent is None:
                raise _unknown("row", opening_lost=row_id is not None)
            with self._changed:
                job = self._job
                self._check_run_grant(project, row_id, row, job)
                files = project.duplicate()
                session = self._run_session
            try:
                key = (project, row.path, parent, row.revision)
                warm = session is not None and session.key == key
                scratch = (
                    nullcontext(None)
                    if warm
                    else TemporaryDirectory(prefix="netlab-run-")
                )
                with scratch as directory:
                    copied = (
                        None if directory is None else Path(directory) / row.path[-1]
                    )
                    with (
                        nullcontext(None) if copied is None else copied.open("xb")
                    ) as file:
                        current = self._run_revision(
                            project,
                            files,
                            row.path,
                            parent,
                            file,
                            expected=row.revision,
                            opened=row_id is not None,
                        )
                    try:
                        with self._changed:
                            self._check_run_grant(project, row_id, row, job)
                        actual_key = (project, row.path, parent, current)
                        if session is None or session.key != actual_key:
                            assert copied is not None
                            self._close_run_reader()
                            reader = RunReader(closing=self._closing)
                            with self._changed:
                                self._check_run_grant(project, row_id, row, job)
                                session = self._run_session = _RunSession(
                                    actual_key, reader, {}
                                )
                            try:
                                session.summary = reader.open(
                                    copied, source=project.path.joinpath(*row.path)
                                )
                            except BaseException:
                                self._close_run_reader()
                                raise
                        result = (
                            session.summary
                            if operation == "summary"
                            else session.reader.view(operation, *selection)
                        )
                    finally:
                        with self._changed:
                            self._check_run_grant(project, row_id, row, job)
                        self._run_revision(
                            project,
                            files,
                            row.path,
                            parent,
                            expected=current,
                            opened=row_id is not None,
                        )
                with self._changed:
                    self._check_run_grant(project, row_id, row, job)
                    if operation == "summary":
                        self._remember_opened_run(row.path, parent, result, current)
                    elif operation == "row":
                        result["record_revision"] = self._revision(row.path, current)
                return result
            finally:
                files.close()
        except WorkspaceError as error:
            if error.status != 400:
                self._close_run_reader()
            raise
        except BaseException:
            self._close_run_reader()
            raise
        finally:
            self._reader.release()

    def _run_revision(
        self,
        project: ProjectFiles,
        files: ProjectFiles,
        path: Relative,
        parent: tuple[int, int],
        snapshot: BinaryIO | None = None,
        *,
        expected: str | None = None,
        opened: bool = False,
    ) -> str:
        current = None
        try:
            try:
                current = files.run_revision(path, parent=parent, snapshot=snapshot)
            except SnapshotWriteError:
                raise
            except WorkspaceError as error:
                if expected is not None and error.status == 413:
                    raise _changed_run(opening_lost=opened) from error
                if opened and error.code in ("conflict", "not_found"):
                    error.opening_lost = True
                raise
            if expected is not None and current != expected:
                raise _changed_run(opening_lost=opened)
            return current
        finally:
            with self._changed:
                if project is self._project:
                    self._invalidate_changed_file(path, current)

    def open_file(self, body: object) -> dict:
        if isinstance(body, dict) and "example" in body:
            request = _body(body, {"example"})
            self._open_example(_text(request["example"]))
            return self.project_view()
        request = _body(body, {"id"})
        with self._changed:
            entry = self._entry(request["id"])
            project = self._project
            if entry.kind == "folder":
                self._list(entry.relative)
        if entry.kind == "plan":
            plan_id = request["id"]
            summary, revision = self._plan_artifact(project, entry.relative, plan_id)
            with self._changed:
                if project is not self._project:
                    raise _unknown("file")
                if (
                    self._plan is not None
                    and self._plan["plan_id"] == plan_id
                    and self._plan_revision == revision
                ):
                    self._plan["summary"] = summary
        if entry.kind == "run":
            with self._changed:
                if project is not self._project:
                    raise _unknown("file")
                try:
                    parent = project.parent_identity(entry.relative)
                except (WorkspaceError, OSError):
                    self._invalidate_changed_file(entry.relative, None)
                    raise
            self._read_run_artifact(
                project,
                _Row(entry.relative, entry.relative[-1], {}, parent=parent),
                "summary",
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
        return {"id": row_id, "name": row.name, **detail}

    def _view_run(self, row_id: object, operation: str, *selection: Any) -> dict:
        key = _text(row_id)
        project, row = self._row(key)
        return self._read_run_artifact(project, row, operation, *selection, row_id=key)

    def case_view(self, body: object) -> dict:
        request = _body(
            body,
            {"row_id", "question", "case_index"},
            frozenset({"focus", "resolve_delay"}),
        )
        return self._view_run(
            request["row_id"],
            "case",
            _text(request["question"]),
            _index(request["case_index"]),
            {
                "focus": _focus(request.get("focus")),
                "resolve_delay": _boolean(request.get("resolve_delay", False)),
            },
        )

    def cases_view(self, body: object) -> dict:
        request = _body(body, {"row_id", "question"}, _PAGE_FIELDS)
        return self._view_run(
            request["row_id"],
            "cases",
            _text(request["question"]),
            _page_options(request),
        )

    def objects_view(self, body: object) -> dict:
        request = _body(
            body,
            {"row_id", "question", "case_index"},
            _PAGE_FIELDS | {"kind", "query", "focus", "affected"},
        )
        kind = _text(request.get("kind", "all"))
        if kind != "all" and kind not in _OBJECT_KINDS:
            raise WorkspaceError("Unknown topology object kind.")
        query = request.get("query", "")
        if not isinstance(query, str) or len(query) > 1024:
            raise WorkspaceError(
                "Topology query must be text of at most 1024 characters."
            )
        return self._view_run(
            request["row_id"],
            "objects",
            _text(request["question"]),
            _index(request["case_index"]),
            {
                **_page_options(request),
                "kind": kind,
                "query": query,
                "focus": _focus(request.get("focus")),
                "affected": _boolean(request.get("affected", False)),
            },
        )

    def facts_view(self, body: object) -> dict:
        request = _body(
            body,
            {"row_id", "question", "case_index", "section"},
            _PAGE_FIELDS | {"focus"},
        )
        section = _text(request["section"])
        if section not in _FACT_SECTIONS and section not in _FACT_FOCUS:
            raise WorkspaceError("Unknown case evidence section.")
        options = {"section": section, **_page_options(request)}
        kind = _FACT_FOCUS.get(section)
        if kind is not None:
            focus = _focus(request.get("focus"))
            if focus is None or focus["kind"] != kind:
                raise WorkspaceError(
                    f"Select a {kind} object for this evidence section."
                )
            options["focus"] = focus
        elif "focus" in request:
            raise WorkspaceError(
                "A focus is only available for route segments and link carriers."
            )
        return self._view_run(
            request["row_id"],
            "facts",
            _text(request["question"]),
            _index(request["case_index"]),
            options,
        )

    def time_view(self, body: object) -> dict:
        request = _body(body, {"row_id", "question", "study_index", "run_index"})
        return self._view_run(
            request["row_id"],
            "time",
            _text(request["question"]),
            _index(request["study_index"]),
            _index(request["run_index"]),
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
            if error.opening_lost or isinstance(error, SnapshotWriteError):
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
        request = _body(body, {"id"})
        with self._changed:
            entry = self._entry(request["id"], "model", "recipe")
            return self._source_view(
                request["id"],
                entry,
                *self._read_checked_file(entry.relative, MAX_SOURCE),
            )

    def _revision(self, path: Relative, sha256: str) -> str:
        message = fsencode("/".join(path)) + b"\x00" + bytes.fromhex(sha256)
        return keyed_digest(self._revision_key, message, "sha256").hex()

    def input_revision(self, body: object) -> dict:
        request = _body(body, {"id"})
        with self._changed:
            entry = self._entry(request["id"], "model", "input")
            _, sha256 = self._read_checked_file(entry.relative, MAX_SOURCE)
            return {
                "id": request["id"],
                "revision": self._revision(entry.relative, sha256),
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
        remaining = MAX_ARTIFACT
        allowed = {}
        for path, version in paths.items():
            data, found = self._read_checked_file(path, min(MAX_SOURCE, remaining))
            if version is not None and self._revision(path, found) != version:
                raise WorkspaceError(
                    "The source changed. Reopen it before continuing.",
                    code="conflict",
                    issues=_input_change_issues(path, roles.get(path, set())),
                    status=409,
                )
            remaining -= len(data)
            allowed[self._project.path.joinpath(*path)] = found
        return allowed

    def _editor_job(self, request: dict, entry: _Entry):
        from netlab import ModelJob

        auxiliary = self._auxiliary(request)
        steps, libraries, results = auxiliary
        primary = self._project.path.joinpath(*entry.relative)
        recipe = entry.kind == "recipe"
        job = ModelJob(
            "preview",
            {} if recipe else primary,
            primary,
            recipe=primary if recipe else (),
            libraries=tuple(
                self._project.path.joinpath(*item.relative) for item, _ in libraries
            ),
            results=tuple(
                self._project.path.joinpath(*item.relative) for item, _ in results
            ),
        )
        roles: dict[Relative, set[str]] = {}
        for role, selection in zip(_AUXILIARY_ROLES, auxiliary, strict=True):
            for dependency, _ in selection:
                if dependency.relative != entry.relative:
                    roles.setdefault(dependency.relative, set()).add(role)
        inputs = self._input_paths(
            [(entry, _text(request["revision"])), *steps, *libraries, *results],
            roles=roles,
        )
        return job, inputs, auxiliary

    def preview(self, body: object) -> dict:
        request = _body(body, {"id", "text", "revision"}, _AUXILIARY)
        data = _source_bytes(request["text"])
        with self._changed:
            project = self._project
            entry = self._entry(request["id"], "model", "recipe")
            job, inputs, auxiliary = self._editor_job(request, entry)
            provenance: dict = {
                "source": {
                    "id": request["id"],
                    "kind": entry.kind,
                    "source": str(project.path.joinpath(*entry.relative)),
                    "revision": request["revision"],
                    "sha256": f"sha256:{digest(data)}",
                }
            }
            for role, selection in zip(_AUXILIARY_ROLES, auxiliary, strict=True):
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
        if not self._reader.acquire(blocking=False):
            raise _busy()
        try:
            self._close_run_reader()
            result = inspect(
                "preview", data, job, inputs, provenance, closing=self._closing
            )
            with self._changed:
                if (
                    self._closing.is_set()
                    or self._project is not project
                    or self._entries.get(request["id"]) != entry
                ):
                    raise _unknown("file")
            return result
        finally:
            self._reader.release()

    def save(self, body: object) -> dict:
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
                job = None
                inputs = {}
                revision = None
            else:
                entry = self._entry(request["id"], "model", "recipe")
                if entry.relative in self._verified_files:
                    self._unverify_plan(
                        "An original input is being edited. Verify the plan again."
                    )
                job, inputs, _ = self._editor_job(request, entry)
                revision = inputs[project.path.joinpath(*entry.relative)]
            name = str(project.path.joinpath(*entry.relative))
            parent = project.parent_identity(entry.relative)
        if not self._reader.acquire(blocking=False):
            raise _busy()
        try:
            self._close_run_reader()
            if job is None:
                inspect("validate_new", data, name, closing=self._closing)
            else:
                inspect("validate", data, job, inputs, closing=self._closing)
            with self._changed:
                self._require_idle()
                if self._project is not project:
                    raise _unknown("file")
                if entry not in self._entry_ids and len(self._entries) >= MAX_FILES:
                    raise WorkspaceError(
                        "Too many files have been opened in this workspace."
                    )
                if creating:
                    current_project = ProjectFiles(project.path)
                    try:
                        if current_project.identity != project.identity:
                            raise WorkspaceError(
                                "The project folder changed.",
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
                return self._source_view(item["id"], entry, data, digest(data))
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

    def start(self, body: object) -> dict:
        from netlab import ModelJob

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
    ) -> dict:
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
        )
        self._rows.clear()
        self._selection = self._plan = None
        self._plan_revision = None
        self._verified_files.clear()
        with self._progress:
            self._job = view
        thread = Thread(
            target=self._run,
            args=(
                view,
                jobs,
                inputs,
                report,
                build_timeout,
                selection,
                submitted_settings,
                folder,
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
                            folder.path.name, output_parent, data, inputs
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
                    self._plan_revision = plan["sha256"]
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
        folder: str,
        parent: tuple[int, int],
        sha256: str,
        inputs: dict[Path, str],
    ) -> dict:
        path = (folder, "plan.json")
        content = self._project.read(path, MAX_ARTIFACT, parent=parent)
        if digest(content) != sha256:
            raise WorkspaceError(
                "The published plan changed before it could be retained."
            )
        with self._changed:
            plan = {
                "plan_id": self._entry_view(_Entry(path, "plan"))["id"],
                "name": "/".join(path),
                "status": "published",
                "reason": "Keep this SHA-256 separately to verify the plan after reopening.",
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
            self._plan = {**self._plan, "status": "unverified", "reason": reason}
        self._verified_files.clear()

    def _invalidate_changed_file(self, path: Relative, revision: str | None) -> None:
        expected = self._verified_files.get(path)
        if expected is not None and revision != expected:
            change = "changed" if revision is not None else "could not be read"
            self._unverify_plan(
                f"Checked file {'/'.join(path)!r} {change}. Verify the plan again."
            )

    def _check_verified_files(self) -> None:
        for path in tuple(self._verified_files):
            limit = (
                MAX_ARTIFACT if file_kind(path[-1]) in {"plan", "run"} else MAX_SOURCE
            )
            try:
                self._read_checked_file(path, limit)
            except (WorkspaceError, OSError):
                break
            if not self._verified_files:
                break

    def _read_checked_file(
        self, path: Relative, limit: int, *, parent: tuple[int, int] | None = None
    ) -> tuple[bytes, str]:
        try:
            data = self._project.read(path, limit, parent=parent)
        except (WorkspaceError, OSError):
            self._invalidate_changed_file(path, None)
            raise
        sha256 = digest(data)
        self._invalidate_changed_file(path, sha256)
        return data, sha256

    def _read_plan_snapshot(
        self, path: Relative, plan_id: str, reason: str
    ) -> tuple[bytes, str]:
        revision = None
        try:
            data = self._project.read(path, MAX_ARTIFACT)
            revision = digest(data)
            return data, revision
        finally:
            pin = self._pins.get(path)
            prior = self._plan
            summary = (
                prior.get("summary")
                if prior is not None
                and prior["plan_id"] == plan_id
                and revision is not None
                and self._plan_revision == revision
                else None
            )
            self._plan = {
                **(pin if pin is not None and pin["sha256"] == revision else {}),
                "plan_id": plan_id,
                "name": "/".join(path),
                "status": "unverified",
                "reason": reason
                if revision is not None
                else "The selected plan could not be read.",
            }
            if summary is not None:
                self._plan["summary"] = summary
            self._plan_revision = revision
            self._verified_files.clear()

    def compare(self, body: object) -> dict:
        with self._changed:
            self._unverify_plan(
                "Verify the plan with the selected records and original inputs."
            )
        request = _body(
            body, {"plan_id", "record_ids", "input_ids"}, frozenset({"expected_sha256"})
        )
        if not self._reader.acquire(blocking=False):
            raise _busy()
        project = None
        try:
            self._close_run_reader()
            with TemporaryDirectory(prefix="netlab-compare-") as directory:
                root = Path(directory)
                plan = root / "plan.json"
                records = []
                record_revisions = {}
                with self._changed:
                    if self._closing.is_set():
                        raise _busy()
                    project = self._project
                    plan_entry = self._entry(request["plan_id"], "plan")
                    pin = self._pins.get(plan_entry.relative)
                    plan_bytes, revision = self._read_plan_snapshot(
                        plan_entry.relative,
                        request["plan_id"],
                        "The selected plan and inputs await verification.",
                    )
                    expected = request.get(
                        "expected_sha256", None if pin is None else pin["sha256"]
                    )
                    if expected is None:
                        raise WorkspaceError(
                            "Enter the SHA-256 you saved separately when the plan was written.",
                            code="plan_trust_required",
                        )
                    if (
                        not isinstance(expected, str)
                        or fullmatch("[0-9a-f]{64}", expected) is None
                    ):
                        raise WorkspaceError(
                            "Enter a plan SHA-256 with 64 lowercase hex digits."
                        )
                    record_entries = self._selected_entries(
                        request["record_ids"], "run"
                    )
                    if not 0 < len(record_entries) <= MAX_ROWS:
                        raise WorkspaceError("Choose the records for the planned rows.")
                    inputs = self._input_paths(
                        [
                            (entry, None)
                            for entry in self._selected_entries(
                                request["input_ids"], "model", "recipe", "input"
                            )
                        ]
                    )
                    origins = {plan: project.path.joinpath(*plan_entry.relative)}
                    remaining = MAX_RECORD_SET - len(plan_bytes)
                    plan.write_bytes(plan_bytes)
                for index, entry in enumerate(record_entries):
                    with self._changed:
                        if self._closing.is_set() or self._project is not project:
                            raise _unknown("project")
                        data, sha256 = self._read_checked_file(
                            entry.relative, min(remaining, MAX_ARTIFACT)
                        )
                    remaining -= len(data)
                    record = root / f"{index + 1}.run.json"
                    record.write_bytes(data)
                    records.append(record)
                    record_revisions[entry.relative] = sha256
                    origins[record] = project.path.joinpath(*entry.relative)
                result = inspect(
                    "compare",
                    plan,
                    records,
                    inputs,
                    expected,
                    sources=origins,
                    closing=self._closing,
                )
            with self._changed:
                if self._project is not project or self._closing.is_set():
                    raise _unknown("project")
                if (
                    self._plan is not None
                    and self._plan["plan_id"] == request["plan_id"]
                    and self._plan_revision == revision
                ):
                    self._plan.update(
                        summary=result["summary"], status="verified", reason=None
                    )
                    self._verified_files = (
                        {plan_entry.relative: revision}
                        | {
                            source.relative_to(project.path).parts: sha256
                            for source, sha256 in inputs.items()
                        }
                        | record_revisions
                    )
            return result["comparison"]
        except WorkspaceError as error:
            with self._changed:
                if (
                    self._project is project
                    and self._plan is not None
                    and self._plan["plan_id"] == request["plan_id"]
                    and self._plan["status"] == "unverified"
                ):
                    self._plan["reason"] = error.message
            raise
        finally:
            self._reader.release()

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
            if self._job is not None:
                self._job.stop.set()
            self._progress.notify_all()
        if self._thread is not None:
            self._thread.join()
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
