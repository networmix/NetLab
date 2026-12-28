"""The state of a workspace session: its project, its open records and its batch."""

from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Callable, Iterable, Iterator
from collections.abc import Set as AbstractSet
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager, nullcontext, suppress
from copy import deepcopy
from dataclasses import dataclass, field, replace
from difflib import unified_diff
from hmac import digest as keyed_digest
from importlib import import_module
from json import dump
from math import inf, isfinite
from os import fsencode
from os.path import join, normpath
from pathlib import Path
from re import compile as compile_pattern
from secrets import token_bytes, token_hex, token_urlsafe
from shlex import quote
from sys import getsizeof
from tempfile import NamedTemporaryFile, TemporaryDirectory
from threading import Condition, Event, Lock, RLock, Thread, Timer
from time import monotonic
from typing import TYPE_CHECKING, Any

from ._editor_reply import require_editor_reply
from ._inspection import (
    INSPECTION_SECONDS,
    SCREEN_MEMORY,
    SCREEN_SECONDS,
    ScreenReaders,
    inspect,
    record_source,
)
from ._job_runner import run_batch
from ._project_files import (
    MAX_DEPTH,
    MAX_SOURCE,
    Artifact,
    ProjectFiles,
    Relative,
    digest,
    file_kind,
    simple_name,
)
from ._reader_budget import (
    STUDY_BASELINE_MEMORY_ALLOWANCE,
    study_memory_budget,
    study_reader_limit,
    study_row_memory,
)
from ._screen_networks import ScreenNetworks
from ._step_build import StepBuild
from ._worker_limits import CENSUS_MEMORY, MIB, PROCESS_MEMORY, memory_label
from .errors import LINK_LOADS_SIZE_HINT, WorkspaceError

if TYPE_CHECKING:
    from netlab import ModelJob, RunHeader

    from ._inspection import RunReader

MAX_FILES = 4_096
MAX_INVENTORY = 512
MAX_OPENED_ROWS = 32
_CANCELLED_INSPECTIONS = 32
MAX_INPUTS = 64
MAX_CAUSES = 256
_CHECK_SECONDS = 24 * 60 * 60
"""The most time to check a question. A person sees the count and can stop it earlier."""
BUILD_SECONDS = 60
SOLVE_SECONDS = 60
MAX_SOLVE_SECONDS = 3600
MAX_BUILD_SECONDS = 600
MAX_CONCURRENT_ROWS = 6
_SCREEN_READERS = 3
_SCREEN_SUMMARY_BYTES = 256 * 1024**2
_SCREEN_STUDY_OVERHEAD = 4096
_SCREEN_READ_GRACE = 10
# Keep a second tab's record without retaining a model for every visited row.
_OPEN_RUNS = 2
_CASE_WAIT_POLL = 0.1
# A reading in the background may end by itself in this time before another stops it.
_BACKGROUND_GRACE = 0.5
_TERMINAL = frozenset({"cancelled", "completed", "failed"})
_AUXILIARY_ROLES = ("inputs", "libraries", "results")
_AUXILIARY = frozenset(_AUXILIARY_ROLES)
# Request field names of each view call. NetLab checks the values.
_DRAFT = frozenset({"id", "text", "revision"})
_ROUTE_ENDS = frozenset({"source", "destination"})
_COMPARE_INPUT_BYTES = 128 * 1024
_COMPARE_INPUT_LINES = 4000
_RESULT_PATH = compile_pattern(r"(results-[0-9a-f]{16})/([1-9][0-9]*)\.run\.json")


_ReportDraft = tuple[
    ProjectFiles,
    Path,
    str,
    tuple[Path, ...],
    tuple[Path, ...],
    tuple[tuple[Path, str], ...],
]
_ReportSelection = tuple[str, dict, dict]


def _unknown(what: str) -> WorkspaceError:
    return WorkspaceError(f"Unknown {what}.", code="not_found", status=404)


def _changed_run() -> WorkspaceError:
    return WorkspaceError(
        "The run record changed. Reopen it before inspecting it.",
        code="conflict",
        status=409,
    )


def _check_record_revision(
    expected: str | None, actual: str | None, *, code: str = "record_changed"
) -> None:
    if expected is not None and expected != actual:
        raise WorkspaceError(
            "The records changed after this link was made.",
            code=code,
            status=409,
        )


def _input_diff(recorded: str, current: str, basis: str) -> str:
    return "".join(
        line if line.endswith("\n") else line + "\n\\ No newline at end of file\n"
        for line in unified_diff(
            recorded.splitlines(keepends=True),
            current.splitlines(keepends=True),
            fromfile="Recorded",
            tofile=basis,
        )
    )


def _recorded_input_versions(facts: Iterable[dict]) -> dict[Path, set[str]]:
    versions: dict[Path, set[str]] = {}
    for fact in facts:
        if fact["sha256"] is not None:
            path = Path(normpath(fact["path"]))
            versions.setdefault(path, set()).add(fact["sha256"])
    return versions


def _record_lookup_problem(
    project: ProjectFiles, relative: Relative, error: WorkspaceError | OSError
) -> dict:
    path = str(project.path.joinpath(*relative))
    code = getattr(error, "code", "record-read-failed")
    if code == "not_found":
        return dict(
            reason="record-missing",
            message=f"Record not found at {path}.",
            args={"path": path},
        )
    return dict(reason=code, message=str(error), args={"path": path})


class _ScreenSelectionChanged(WorkspaceError):
    def __init__(self) -> None:
        super().__init__("Records changed", code="conflict", status=409)


def _busy() -> WorkspaceError:
    return WorkspaceError(
        "A workspace operation is in progress.", code="busy", status=409
    )


def _check_cancelled(
    stop: Event | None = None, *, abandoned: Callable[[], bool] | None = None
) -> None:
    if (stop is not None and stop.is_set()) or (abandoned is not None and abandoned()):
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


_FAILURE = {"question", "study", "case", "run", "at"}
_RECORD_VIEWS: dict[str, AbstractSet[str]] = {
    "record_status": frozenset(),
    "network": frozenset(),
    "record_map": frozenset(),
    "record_links": {"query", "offset"},
    "failures": {"question", "study", "query", "limit", "open_run", "compare"},
    "failure": _FAILURE | {"failure_group", "late"},
    "failure_demands": (_FAILURE - {"at"}) | {"query", "limit"},
    "failure_moment": _FAILURE
    | {"event", "loads", "leaf", "demand", "node", "query", "limit", "list_nodes"},
}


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


def _solve_deadline(value: object, maximum: int) -> int | float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or (isinstance(value, float) and not isfinite(value))
    ):
        raise WorkspaceError("Choose a finite numeric row deadline.")
    if value > maximum:
        raise WorkspaceError(
            f"The workspace allows at most {maximum} seconds per solve."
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


def _decode(decoder: Any, value: object) -> Any:
    try:
        return decoder(value)
    except ValueError as error:
        raise WorkspaceError(str(error)) from error


@dataclass(frozen=True)
class _Entry:
    relative: Relative
    kind: str
    parent: tuple[int, int] | None = None


@dataclass
class _ResultFolder:
    identity: tuple[int, int]
    published: bytearray


@dataclass
class _Row:
    path: Relative
    name: str
    status: str
    content_sha256: str
    revision: str
    parent: tuple[int, int]
    coordinates: dict = field(default_factory=dict)
    source: dict | None = None
    identity: dict | None = None
    timed: bool = False

    @classmethod
    def from_reading(
        cls, path: Relative, parent: tuple[int, int], summary: dict, revision: str
    ) -> _Row:
        return cls(
            path,
            summary["row"] or path[-1],
            summary["status"],
            summary["content_sha256"],
            revision,
            parent,
            summary.get("coordinates", {}),
            summary.get("source"),
            summary.get("identity"),
            summary.get("timed", False),
        )


@dataclass
class _RunSession:
    reader: RunReader
    summary: dict
    revision: str
    memory: int


@dataclass
class _Inspection:
    key: str | None
    background: bool = False
    stop: Event = field(default_factory=Event)
    finished: Event = field(default_factory=Event)


@dataclass(frozen=True)
class _ScreenRecord:
    name: str
    artifact: Artifact
    receipt: str
    file_sha256: str | None = None


_ScreenReadKey = tuple[ProjectFiles, Artifact | str | tuple[_ScreenRecord, ...], str]


@dataclass
class _ScreenRead:
    report: dict
    generation: object = field(default_factory=object)
    rows: dict[_ScreenRecord, dict] = field(default_factory=dict)
    sizes: dict[_ScreenRecord, int] = field(default_factory=dict)
    entries: set[_ScreenRecord] = field(default_factory=set)
    pending: dict[_ScreenRecord, None] = field(default_factory=dict)
    active: set[_ScreenRecord] = field(default_factory=set)
    size: int = _SCREEN_STUDY_OVERHEAD
    answered_at: float = 0
    requests: int = 0


def _screen_summary_size(row: dict) -> int:
    """Count the Python containers and their contents, once per summary."""
    seen: set[int] = set()
    values: list[Any] = [row]
    size = 0
    while values:
        value = values.pop()
        identity = id(value)
        if identity in seen:
            continue
        seen.add(identity)
        size += getsizeof(value)
        if isinstance(value, dict):
            values.extend(value.keys())
            values.extend(value.values())
        elif isinstance(value, (tuple, list, set, frozenset)):
            values.extend(value)
    return size


@dataclass(frozen=True)
class _ScreenTarget:
    artifact: Artifact
    plan: dict | None = None
    row: _Row | None = None


@dataclass(frozen=True)
class _ScreenState:
    snapshot: str
    summaries: dict[str, dict]
    expected: tuple[str, ...]
    report: dict
    artifacts: dict[str, tuple[Artifact, str]]
    running: bool
    plan: str | None
    plan_receipts: dict[str, str | None] = field(default_factory=dict)
    unavailable: dict[str, dict] = field(default_factory=dict)

    @property
    def identity(self) -> tuple[str, str | None, bool]:
        return self.snapshot, self.plan, self.running

    def grown_to(self, later: _ScreenState) -> bool:
        """Whether ``later`` has the same study and only more of its rows."""
        return (
            self.running
            and len(self.summaries) < len(later.summaries)
            and (self.plan, self.expected, self.report, self.plan_receipts)
            == (later.plan, later.expected, later.report, later.plan_receipts)
            and all(
                name in later.summaries
                and row["revision"] == later.summaries[name]["revision"]
                for name, row in self.summaries.items()
            )
        )


@dataclass
class _Job:
    rows: dict[str, dict]
    location: str
    model: str | None = None
    """The project-relative model or study, or the title of a built-in example."""
    source: str | None = None
    """The project-relative file when an example title stands in for it."""
    id: str = field(default_factory=token_urlsafe)
    revision: int = 0
    status: str = "running"
    reason: str | None = None
    stop: Event = field(default_factory=Event)
    screen_report: dict = field(default_factory=dict)
    plan_sha256: str | None = None
    plan_receipts: dict[str, str | None] = field(default_factory=dict)
    row_revisions: dict[str, int] = field(default_factory=dict)
    started: float = field(default_factory=monotonic)
    ended: float | None = None

    def row_changed(self, name: str) -> None:
        self.row_revisions.pop(name, None)
        self.row_revisions[name] = self.revision

    def snapshot(self, *, changed_after: int | None = None) -> dict:
        if changed_after is None:
            rows = {"rows": deepcopy(list(self.rows.values()))}
        else:
            changed = []
            for name in reversed(self.row_revisions):
                if self.row_revisions[name] <= changed_after:
                    break
                changed.append(self.rows[name])
            rows = {"changed_rows": deepcopy(list(reversed(changed)))}
        return {
            "id": self.id,
            "revision": self.revision,
            "status": self.status,
            "reason": self.reason,
            "location": self.location,
            "model": self.model,
            **({"source": self.source} if self.source is not None else {}),
            "elapsed_seconds": (self.ended if self.ended is not None else monotonic())
            - self.started,
            **rows,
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


class _ExampleCopyError(WorkspaceError):
    """The example could not be copied into the person's home directory."""


class Workspace:
    def __init__(
        self,
        *,
        solve_seconds: int = SOLVE_SECONDS,
        build_seconds: int | None = None,
        rows_at_once: int = 1,
        row_memory_mib: int | None = None,
    ) -> None:
        _deadline(solve_seconds, MAX_SOLVE_SECONDS)
        if build_seconds is not None:
            _deadline(build_seconds, MAX_BUILD_SECONDS)
        if (
            type(rows_at_once) is not int
            or not 1 <= rows_at_once <= MAX_CONCURRENT_ROWS
        ):
            raise WorkspaceError(
                f"Choose between 1 and {MAX_CONCURRENT_ROWS} rows at once."
            )
        self._solve_seconds = solve_seconds
        self._build_seconds = BUILD_SECONDS if build_seconds is None else build_seconds
        # A build that a person starts has more time than the usual one, unless the limit is given.
        self._longest_build = (
            MAX_BUILD_SECONDS if build_seconds is None else build_seconds
        )
        self._steps = StepBuild()
        self._draft_capacities: OrderedDict[str, tuple[object, str, list]] = (
            OrderedDict()
        )
        self._checked: Path | None = None
        self._rows_at_once = rows_at_once
        if row_memory_mib is not None and (
            type(row_memory_mib) is not int or not 1 <= row_memory_mib < 2**43
        ):
            raise WorkspaceError(
                "Choose a positive whole number of MiB for each run row."
            )
        self._row_memory = None if row_memory_mib is None else row_memory_mib * MIB
        self.row_memory_bytes = self._row_memory or PROCESS_MEMORY
        self._changed = RLock()
        self._progress = Condition()
        self._reader = Lock()
        self._reader_changed = Condition(self._changed)
        self._waiting_cases: deque[_Inspection] = deque()
        self._run_sessions: dict[tuple[ProjectFiles, Artifact], _RunSession] = {}
        self._project: ProjectFiles
        self._name = ""
        self._startup_notice: str | None = None
        self._folder: Relative = ()
        self._single: _Entry | None = None
        self._declared: set[_Entry] = set()
        self._related: dict[Relative, tuple[Artifact, Artifact]] = {}
        self._record_model: str | None = None
        self._declared_dirty = False
        self._entries: dict[str, _Entry] = {}
        self._entry_ids: dict[_Entry, str] = {}
        self._visible: list[dict] = []
        self._result_headers: OrderedDict[
            Relative, tuple[Artifact, RunHeader | None]
        ] = OrderedDict()
        self._folder_depth_limited = False
        self._rows: dict[str, _Row] = {}
        self._result_folders: dict[str, _ResultFolder] = {}
        self._screen_plan: dict | None = None
        # The person opened records after the last run, so the study is of them.
        self._screen_opened = False
        self._screen_current: _ScreenState | None = None
        self._screen_previous: _ScreenState | None = None
        self._screen_reads: OrderedDict[_ScreenReadKey, _ScreenRead] = OrderedDict()
        self._screen_read_bytes = 0
        self._screen_trim_timer: Timer | None = None
        self._screen_row_queue: OrderedDict[_ScreenReadKey, None] = OrderedDict()
        self._screen_rows_active = 0
        self._screen_rows_memory = 0
        self._screen_row_limit = study_reader_limit()
        self._screen_row_workers = ThreadPoolExecutor(
            max_workers=self._screen_row_limit
        )
        # Keep plan checks and page answers moving while all row readers are busy.
        self._screen_row_readers = ScreenReaders(
            self._screen_row_limit, idle_limit=_SCREEN_READERS
        )
        self._screen_readers = ScreenReaders(_SCREEN_READERS)
        self._screen_models = TemporaryDirectory(prefix="netlab-screen-models-")
        self._screen_networks = ScreenNetworks(
            lambda left, right, stop: self._screen_network(left, right, stop)
        )
        self._screen_population_lock = Lock()
        self._comparing = Lock()
        self._compared: tuple[tuple[Artifact, ...], dict] | None = None
        self._screen_population_workers = ThreadPoolExecutor(
            max_workers=_SCREEN_READERS
        )
        self._screen_population_pending: dict[tuple[str, str], Future[dict]] = {}
        self._draft_reports: OrderedDict[_ReportDraft, dict[int, _ReportSelection]] = (
            OrderedDict()
        )
        self._inspection: _Inspection | None = None
        self._cancelled_inspections: dict[str, None] = {}
        self._job: _Job | None = None
        self._thread: Thread | None = None
        self._closing = Event()

    def _declared_recipe_inputs(
        self, project: ProjectFiles, source: _Entry
    ) -> set[_Entry]:
        if source.kind not in {"recipe", "model"}:
            return set()
        try:
            data = project.read(source.relative, MAX_SOURCE)
            names = inspect(
                "recipe_inputs",
                data,
                source.relative[-1],
                closing=self._closing,
                seconds=self._build_seconds + 5,
            )["names"]
        except (WorkspaceError, OSError):
            return set()  # The source or preview request reports the read error.
        entries: set[_Entry] = set()
        for name in names:
            path = Path(name)
            if (
                path.is_absolute()
                or not 1 <= len(path.parts) <= MAX_DEPTH + 1
                or not all(map(simple_name, path.parts))
            ):
                continue
            relative = (*source.relative[:-1], *path.parts)
            if relative == source.relative:
                continue
            try:
                kind = project.kind(relative)
            except (WorkspaceError, OSError):
                continue
            if kind in {"model", "input"}:
                entries.add(_Entry(relative, kind))
                if len(entries) == MAX_INPUTS:
                    break
        if len((self._entry_ids.keys() - self._declared) | entries) > MAX_FILES:
            raise WorkspaceError("Too many files have been opened in this workspace.")
        return entries

    def _set_declared_inputs(self, declared: set[_Entry]) -> None:
        for entry in self._declared - declared:
            self._entries.pop(self._entry_ids.pop(entry), None)
        for entry in sorted(declared - self._declared, key=lambda one: one.relative):
            self._entry_view(entry)
        self._declared = declared

    def _refresh_declared_inputs(self) -> None:
        assert self._single is not None
        try:
            declared = self._declared_recipe_inputs(self._project, self._single)
        except WorkspaceError:
            declared = set()
        self._set_declared_inputs(declared)
        self._declared_dirty = False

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
            self._draft_capacities.clear()
            self._startup_notice = None
            self._revision_key = token_bytes(32)
            self._name = project.path.name if single is None else single.relative[-1]
            self._folder = ()
            self._single = single
            self._entries.clear()
            self._entry_ids.clear()
            self._declared.clear()
            self._related.clear()
            self._record_model = None
            self._declared_dirty = False
            self._rows.clear()
            self._result_folders.clear()
            self._result_headers.clear()
            self._screen_plan = None
            self._screen_opened = False
            self._screen_reads.clear()
            self._screen_read_bytes = 0
            self._screen_row_queue.clear()
            self._screen_current = self._screen_previous = None
            self._screen_networks.reset()
            with self._progress:
                self._job = None
            self._visible = [self._listed_file(entry) for entry in entries]
            if single is not None:
                self._refresh_declared_inputs()
            self._folder_depth_limited = depth_limited
            if previous is not None:
                previous.close()

    def _entry_view(
        self, entry: _Entry, label: str | None = None, *, key: str | None = None
    ) -> dict:
        if entry not in self._entry_ids:
            if len(self._entries) >= MAX_FILES:
                raise WorkspaceError(
                    "Too many files have been opened in this workspace."
                )
            self._entry_ids[entry] = token_urlsafe() if key is None else key
        key = self._entry_ids[entry]
        self._entries.pop(key, None)
        self._entries[key] = entry
        return {
            "id": key,
            "name": label or entry.relative[-1],
            "kind": entry.kind,
        }

    def _granted(self, path: str) -> tuple[_ResultFolder, bool] | None:
        """The folder that this workspace made for a record, and whether it published it."""
        match = _RESULT_PATH.fullmatch(path)
        if match is None or (grant := self._result_folders.get(match[1])) is None:
            return None
        index = int(match[2]) - 1
        return grant, index < len(grant.published) and bool(grant.published[index])

    def _result_entry(self, path: str) -> _Entry | None:
        granted = self._granted(path)
        if granted is None or not granted[1]:
            return None
        grant, _ = granted
        relative = tuple(path.split("/"))
        with suppress(WorkspaceError):
            if self._project.parent_identity(relative) == grant.identity:
                return _Entry(relative, "run", grant.identity)
        return None

    def _entry(self, value: object, *kinds: str) -> _Entry:
        key = _text(value)
        if self._declared_dirty and self._entries.get(key) in self._declared:
            self._refresh_declared_inputs()
        entry = self._entries.get(key)
        if entry is None:
            if "/" not in key and (row := self._rows.get(key)) is not None:
                entry = _Entry(row.path, "run", row.parent)
            else:
                entry = self._result_entry(key)
        if entry is None or (kinds and entry.kind not in kinds):
            raise _unknown("file")
        if key in self._entries:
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
            self._listed_file(_Entry((*folder, name), kind)) for name, kind in listed
        ]
        if folder:
            entries.insert(0, self._entry_view(_Entry(folder[:-1], "folder"), ".."))
        self._folder = folder
        self._visible = entries
        self._folder_depth_limited = depth_limited

    def _listed_file(self, entry: _Entry) -> dict:
        view = self._entry_view(entry)
        folder = entry.relative if entry.kind == "folder" else entry.relative[:-1]
        first = (*folder, "1.run.json")
        generated = _RESULT_PATH.fullmatch("/".join(first))
        target = entry
        if entry.kind == "folder" and generated:
            plan = (*folder, "plan.json")
            target = _Entry(first, "run")
            with suppress(WorkspaceError, OSError):
                self._project.artifact(plan)
                target = _Entry(plan, "plan")
        if target.kind == "run":
            reading = target.relative
        elif target.kind == "plan" and generated:
            reading = first
        else:
            return view
        if (result := self._saved_result(target, (reading,))) is not None:
            _, details = result
            view.update(details)
        return view

    def _new_model_prefix(self) -> str | None:
        if self._single is None and self._project.writable(self._folder):
            return join(self._project.path.joinpath(*self._folder), "")
        return None

    def project_view(self) -> dict:
        from netlab import census_available

        with self._changed:
            if self._declared_dirty:
                self._refresh_declared_inputs()
            with self._progress:
                job = None if self._job is None else self._job.snapshot()
            ordered = [] if job is None else [row["id"] for row in job["rows"]]
            rows = [
                {
                    "id": key,
                    "name": self._row_label(row),
                    "status": row.status,
                    "content_sha256": row.content_sha256,
                    "record": "/".join(row.path),
                    **({"time_record": "/".join(row.path)} if row.timed else {}),
                }
                for key in dict.fromkeys([*ordered, *self._rows])
                if (row := self._rows.get(key)) is not None
            ]
            files = [
                (key, entry)
                for key, entry in self._entries.items()
                if entry.kind != "folder"
            ]
            files.extend(
                (key, entry)
                for key in ordered
                if (row := self._rows.get(key)) is not None
                and (entry := _Entry(row.path, "run")) not in self._entry_ids
            )
            new_model_prefix = self._new_model_prefix()
            return {
                "name": self._name,
                **(
                    {"startup_notice": self._startup_notice}
                    if self._startup_notice
                    else {}
                ),
                "location": str(
                    self._project.path
                    if self._single is None
                    else self._project.path.joinpath(*self._single.relative)
                ),
                **(
                    {
                        "launch_file": {
                            "name": "/".join(self._single.relative),
                            "kind": self._single.kind,
                        }
                    }
                    if self._single is not None
                    else {}
                ),
                **({"record_model": self._record_model} if self._record_model else {}),
                "can_create_model": new_model_prefix is not None,
                "census_available": census_available(),
                "new_model_prefix": new_model_prefix,
                "limits": {
                    "solve_seconds": self._solve_seconds,
                    "build_seconds": self._build_seconds,
                    "longest_build_seconds": self._longest_build,
                    "rows_at_once": self._rows_at_once,
                    "row_memory_bytes": self.row_memory_bytes,
                    "folder_depth": MAX_DEPTH,
                    "editor_bytes": MAX_SOURCE,
                },
                "files": deepcopy(self._visible),
                "folder_depth_limited": self._folder_depth_limited,
                "inventory": [
                    {
                        "id": key,
                        "name": "/".join(entry.relative),
                        "kind": entry.kind,
                        **({"declared": True} if entry in self._declared else {}),
                    }
                    for key, entry in files[-MAX_INVENTORY:]
                ],
                "inventory_truncated": len(files) > MAX_INVENTORY,
                "rows": rows,
                "job": job,
                "examples": [
                    {"id": key, "name": name}
                    for key, name in _examples().EXAMPLES.items()
                ],
            }

    def _run_readers_headroom(self, *, opening_only: bool = False) -> int:
        # The free memory counter already excludes memory used by these workers.
        return sum(
            max(0, session.memory - session.reader.memory_in_use())
            for session in self._run_sessions.values()
            if session.memory > PROCESS_MEMORY
            and (not opening_only or not session.revision)
        )

    def _screen_readers_headroom(
        self, busy: tuple[int, ...], warm: tuple[int, ...]
    ) -> int:
        awaiting = max(0, self._screen_rows_active - len(busy))
        return max(0, self._screen_rows_memory - sum(busy) - sum(warm[:awaiting]))

    def _run_reader_memory(self, file_size: int, *, summary: bool = False) -> int:
        requested = study_row_memory(file_size, limit=SCREEN_MEMORY)
        if requested <= PROCESS_MEMORY or (available := study_memory_budget()) is None:
            return PROCESS_MEMORY
        another_large = any(
            session.memory > PROCESS_MEMORY for session in self._run_sessions.values()
        )
        if summary:
            # Keep room for an opening record. Once it is open, its resident
            # memory is already reflected in the system counter.
            available -= self._run_readers_headroom(opening_only=True)
            overlapping = another_large
        else:
            busy, warm = self._screen_row_readers.memory_in_use()
            available -= self._run_readers_headroom()
            available -= self._screen_readers_headroom(busy, warm)
            overlapping = another_large or self._screen_rows_active > 0
        if overlapping and available < requested:
            raise WorkspaceError(
                f"Reading this record needs up to {memory_label(requested)}, "
                "so close another record or free memory before trying again.",
                code="reader-memory",
                status=413,
            )
        return max(PROCESS_MEMORY, min(available, requested))

    def _close_run_reader(
        self, key: tuple[ProjectFiles, Artifact] | None = None
    ) -> None:
        with self._changed:
            released = False
            for entry in tuple(self._run_sessions) if key is None else (key,):
                session = self._run_sessions.pop(entry, None)
                if session is not None:
                    session.reader.close()
                    released |= session.memory > PROCESS_MEMORY
            if released:
                self._dispatch_screen_rows()

    def _release_reader(self) -> None:
        with self._reader_changed:
            self._reader.release()
            self._reader_changed.notify_all()

    def _wait_for_case_reader(
        self, inspection: _Inspection, abandoned: Callable[[], bool] | None
    ) -> None:
        if not self._waiting_cases and self._reader.acquire(False):
            return
        self._waiting_cases.append(inspection)
        try:
            if self._inspection is not None and self._inspection.background:
                self._inspection.stop.set()
            while True:
                if self._closing.is_set():
                    raise _busy()
                _check_cancelled(inspection.stop, abandoned=abandoned)
                if self._waiting_cases[0] is inspection and self._reader.acquire(False):
                    return
                self._reader_changed.wait(_CASE_WAIT_POLL if abandoned else None)
        finally:
            self._waiting_cases.remove(inspection)
            self._reader_changed.notify_all()

    def _take_reader(self, inspection: _Inspection) -> None:
        """Take the reader now. A reading in the background gives way to any other."""
        running = self._inspection
        if (
            running is not None
            and running.background
            and not inspection.background
            and self._reader.locked()
        ):

            def ended() -> bool:
                return self._inspection is not running

            if not self._reader_changed.wait_for(ended, _BACKGROUND_GRACE):
                running.stop.set()
                self._reader_changed.wait_for(ended)
        if self._closing.is_set() or not self._reader.acquire(blocking=False):
            raise _busy()

    @contextmanager
    def _reading(
        self,
        operation: object = None,
        *,
        background: bool = False,
        wait_for_case: bool = False,
        abandoned: Callable[[], bool] | None = None,
    ):
        key = None if operation is None else _text(operation, limit=64)
        inspection = _Inspection(key, background)
        with self._changed:
            if self._closing.is_set():
                raise _busy()
            if key is not None and key in self._cancelled_inspections:
                del self._cancelled_inspections[key]
                inspection.stop.set()
            _check_cancelled(inspection.stop)
            if wait_for_case:
                self._wait_for_case_reader(inspection, abandoned)
            else:
                self._take_reader(inspection)
            self._inspection = inspection
        try:
            yield inspection.stop
        finally:
            with self._changed:
                self._inspection = None
                self._release_reader()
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
                if len(self._cancelled_inspections) > _CANCELLED_INSPECTIONS:
                    del self._cancelled_inspections[
                        next(iter(self._cancelled_inspections))
                    ]
        if running_only and finished is not None:
            finished.wait()
        return {}

    def _read_plan(self, artifact: Artifact, cancel: Event | None = None) -> dict:
        result = inspect(
            "plan",
            artifact,
            closing=self._closing,
            cancel=cancel,
            readers=self._screen_readers,
        )
        return {"artifact": artifact, "sha256": result["revision"], **result["screen"]}

    def _open_plan(
        self, project: ProjectFiles, path: Relative, operation: object
    ) -> tuple[str, dict | None, dict | None, int]:
        with self._reading(operation) as stop:
            self._close_run_reader()
            with self._changed:
                if project is not self._project:
                    raise _unknown("file")
                self._screen_plan = None
                self._screen_opened = False
                artifact = self._artifact(project, path)
            plan = self._read_plan(artifact, stop)
            with self._changed:
                self._check_artifact(project, artifact)
                self._screen_plan = plan
                facts = plan["input_files"]
                source = self._record_header(
                    project, artifact.path, record_source(facts), facts
                )
                study = self._record_study(project, artifact, plan["sources"])
                return plan["sha256"], source, study, artifact.stamp[3] // 1_000_000

    def _record_study(
        self, project: ProjectFiles, artifact: Artifact, sources: list[dict]
    ) -> dict | None:
        """Name a study of several files, and each file with its rows and inputs."""
        if not sources:
            return None
        return {
            "name": artifact.path.parent.name,
            "sources": [
                {**header, "rows": one["rows"]}
                for one in sources
                if (
                    header := self._record_header(
                        project, artifact.path, one["source"], one["input_files"]
                    )
                )
            ],
        }

    def _check_run_grant(self, project: ProjectFiles, job: _Job | None) -> None:
        if (
            self._closing.is_set()
            or project is not self._project
            or job is not self._job
        ):
            raise _unknown("row")

    @contextmanager
    def _run_reader(
        self,
        project: ProjectFiles,
        path: Relative,
        parent: tuple[int, int],
        revision: str | None = None,
        cancellation: object = None,
        *,
        case_check: Callable[[], object] | None = None,
        abandoned: Callable[[], bool] | None = None,
        remember_open: bool = False,
        held: Event | None = None,
    ):
        """Give the reader of one record, checked before and after its use."""
        from ._inspection import RunReader

        reader = (
            self._reading(
                cancellation, wait_for_case=case_check is not None, abandoned=abandoned
            )
            if held is None
            else nullcontext(held)
        )
        with reader as stop:
            with self._changed:
                if case_check is not None:
                    case_check()
                job = self._job
            key = None
            opening = False
            try:
                with self._changed:
                    self._check_run_grant(project, job)
                    _check_cancelled(stop)
                    artifact = self._artifact(project, path)
                    if artifact.parent != parent:
                        raise WorkspaceError(
                            "The publication folder changed.",
                            code="conflict",
                            status=409,
                        ).for_file(artifact.path)
                    key = project, artifact
                    session = self._run_sessions.pop(key, None)
                    if session is not None and not session.reader.alive():
                        session.reader.close()
                        session = None
                    opening = session is None
                    if session is None:
                        if len(self._run_sessions) >= _OPEN_RUNS:
                            self._close_run_reader(next(iter(self._run_sessions)))
                        memory = self._run_reader_memory(artifact.stamp[2])
                        session = _RunSession(
                            RunReader(closing=self._closing, memory=memory),
                            {},
                            "",
                            memory,
                        )
                    self._run_sessions[key] = session
                completed = False
                try:
                    if opening:
                        summary = session.reader.open(
                            artifact,
                            source=artifact.path,
                            cancel=stop.is_set,
                            expected=revision,
                        )
                        session.revision = summary.pop("_file_sha256")
                        session.summary = summary
                        opening = False
                    if revision is not None and session.revision != revision:
                        raise _changed_run().for_file(artifact.path)
                    yield session, stop
                    completed = True
                finally:
                    with self._changed:
                        self._check_run_grant(project, job)
                        self._check_artifact(project, artifact, run=True)
                        if completed:
                            _check_cancelled(stop)
                            if remember_open:
                                assert session is not None
                                self._remember_opened_run(
                                    path, parent, session.summary, session.revision
                                )
                                if self._single == _Entry(path, "run"):
                                    self._grant_record_model(artifact, session.summary)
            except WorkspaceError as error:
                if key is not None and (opening or error.status != 400):
                    self._close_run_reader(key)
                raise
            except BaseException:
                if key is not None:
                    self._close_run_reader(key)
                raise

    def refresh_files(self, body: object) -> dict:
        """List the shown folder again; a project of one file has no list."""
        _body(body, frozenset())
        with self._changed:
            if self._single is None:
                self._list(self._folder)
            else:
                self._refresh_declared_inputs()
        return self.project_view()

    def result_files(self, body: object) -> dict:
        """The plans and run records of the project, without the records of a plan.

        A folder that has a plan is a study, and the plan stands for its records. The
        plan of the running study changes with every row, so it waits for the end.
        A path asks for one run published from this workspace, including past jobs.
        A model asks for the results of that file, the newest first, and no name for
        those of every file.
        """
        request = _body(body, frozenset(), {"path", "model", "menu"})
        with self._changed:
            if request.get("menu") is True:
                return self._file_menu()
            if "path" in request:
                return self._find_result(_text(request["path"]))
            if self._single is not None:
                return {"files": [], "truncated": False}
            if "model" in request:
                model = request["model"]
                return self._model_results(None if model is None else _text(model))
            found, truncated = self._results(MAX_INVENTORY)
            return {
                "files": [
                    self._result_file_view(entry) for entry, _ in found[:MAX_INVENTORY]
                ],
                "truncated": truncated,
            }

    def _file_menu(self) -> dict:
        """List the model folder and one row per saved calculation for the file menu."""
        folder = self._folder
        if _RESULT_PATH.fullmatch("/".join((*folder, "1.run.json"))):
            folder = folder[:-1]
            listed, _ = self._project.entries(folder)
            visible = [
                self._entry_view(_Entry((*folder, name), kind)) for name, kind in listed
            ]
        else:
            visible = self._visible
        results = (
            self._model_results(None, limit=MAX_INVENTORY)
            if self._single is None
            else {"files": [], "truncated": False}
        )
        output_folders = {
            one["name"].split("/", 1)[0]
            for one in results["files"]
            if "/" in one["name"]
        }
        files = []
        for one in visible:
            if one["kind"] not in {"folder", "model", "recipe"}:
                continue
            entry = self._entries[one["id"]]
            path = "/".join(entry.relative)
            if (
                one["kind"] == "folder"
                and path in output_folders
                and _RESULT_PATH.fullmatch(f"{path}/1.run.json")
            ):
                continue
            files.append({**one, "path": path})
        return {"models": files, **results}

    def _results(
        self, limit: float = inf
    ) -> tuple[list[tuple[_Entry, tuple[Relative, ...]]], bool]:
        """Each saved plan or run and its candidate records for the model label."""
        with self._progress:
            job = self._job
            changing = (
                None
                if job is None or job.status in _TERMINAL
                else Path(job.location).name
            )
        folders: deque[Relative] = deque([()])
        found: list[tuple[_Entry, tuple[Relative, ...]]] = []
        truncated = False
        while folders:
            folder = folders.popleft()
            try:
                listed, limited = self._project.entries(folder)
            except (WorkspaceError, OSError):
                truncated = True
                continue
            truncated |= limited
            folders.extend((*folder, n) for n, kind in listed if kind == "folder")
            # The file of a run stands there a moment before it is published, and can
            # stay after a stop. Nobody can open it then.
            runs = tuple(
                run
                for name, kind in listed
                if kind == "run"
                and (
                    (granted := self._granted("/".join(run := (*folder, name)))) is None
                    or granted[1]
                )
            )
            plans = [
                (*folder, name)
                for name, kind in listed
                if kind == "plan" and folder != (changing,)
            ]
            found.extend((_Entry(plan, "plan"), runs) for plan in plans)
            if not plans:
                found.extend((_Entry(run, "run"), (run,)) for run in runs)
            if len(found) + len(folders) > limit:
                truncated = True
                break
        return found, truncated

    def _model_results(self, model: str | None, *, limit: float = inf) -> dict:
        """The results of a model or study file, or of every file, the newest first.

        A plan is listed even if its records no longer give the model name.
        """
        found, truncated = self._results(limit)
        results = []
        for entry, records in found:
            result = self._saved_result(entry, records)
            if result is None:
                continue
            changed, details = result
            if model in (None, details["model"]):
                results.append((changed, entry, details))
        results.sort(key=lambda one: one[0], reverse=True)
        return {
            "files": [
                {**self._result_file_view(entry), **details}
                for _, entry, details in results[:MAX_INVENTORY]
            ],
            "truncated": truncated or len(results) > MAX_INVENTORY,
        }

    def model_differences(self, body: object) -> dict:
        """Name the written differences of the selected saved calculations."""
        request = _body(body, {"ids"})
        ids = request["ids"]
        if not isinstance(ids, list) or len(ids) > MAX_INVENTORY:
            raise WorkspaceError("Choose saved runs from the results list.")
        with self._changed:
            project = self._project
            selected = {self._entry(key, "run", "plan"): _text(key) for key in ids}
            available, _ = self._results()
            reads = []
            allowed = (
                frozenset(entry.relative for entry in self._entry_ids)
                if self._single
                else None
            )
            for entry, records in available:
                if entry not in selected:
                    continue
                saved = self._saved_result(entry, records)
                if saved is None or not saved[1]["model"]:
                    continue
                name = tuple(saved[1]["model"].split("/"))
                if not all(map(simple_name, name)):
                    continue
                if self._single is not None and not any(
                    item.relative == name for item in self._entry_ids
                ):
                    continue
                with suppress(OSError, WorkspaceError):
                    source = self._artifact(project, name)
                    result = self._artifact(
                        project, entry.relative, parent=entry.parent
                    )
                    reads.append(
                        (
                            selected[entry],
                            entry.kind,
                            result,
                            source,
                            saved[1]["model_sha256"],
                        )
                    )
        if not reads:
            return {"differences": {}}
        found = inspect(
            "model_differences",
            tuple(reads),
            allowed,
            closing=self._closing,
            readers=self._screen_readers,
            seconds=SCREEN_SECONDS,
        )
        with self._changed:
            if project is not self._project:
                raise _unknown("file")
        return found

    def _result_header(self, record: Relative) -> tuple[Artifact, RunHeader] | None:
        from netlab import RecordError, read_header

        try:
            artifact = self._project.artifact(record)
            cached = self._result_headers.pop(record, None)
            if cached is not None and cached[0] == artifact:
                header = cached[1]
            else:
                with self._project.opened(artifact) as file:
                    try:
                        header = read_header(artifact.path, file)
                    except RecordError:
                        header = None
            self._result_headers[record] = artifact, header
            if len(self._result_headers) > MAX_FILES:
                self._result_headers.popitem(last=False)
        except (WorkspaceError, OSError):
            return None
        return (artifact, header) if header is not None else None

    def _saved_result(
        self, entry: _Entry, records: tuple[Relative, ...]
    ) -> tuple[int, dict] | None:
        reading = next(
            (
                found
                for record in records
                if (found := self._result_header(record)) is not None
            ),
            None,
        )
        header = reading[1] if reading is not None else None
        if entry.kind == "plan":
            try:
                saved = self._project.artifact(entry.relative)
            except (WorkspaceError, OSError):
                return None
        elif reading is None:
            return None
        else:
            saved = reading[0]
        changed = saved.stamp[3]
        name = header.source if header is not None else None
        path = Path(normpath(name or ""))
        if path.is_absolute() and path.is_relative_to(self._project.path):
            path = path.relative_to(self._project.path)
        return changed, {
            "model": path.as_posix() if name else None,
            "model_sha256": header.source_sha256 if header is not None else None,
            "changed": changed // 1_000_000,
            "status": header.status
            if header is not None and entry.kind == "run"
            else None,
        }

    def _find_result(self, path: str) -> dict:
        files = []
        if (entry := self._result_entry(path)) is not None:
            with suppress(WorkspaceError):
                self._artifact(self._project, entry.relative, parent=entry.parent)
                files.append({"id": path, "name": path, "kind": entry.kind})
        return {"files": files, "truncated": False}

    def _result_file_view(self, entry: _Entry) -> dict:
        path = "/".join(entry.relative)
        if entry.kind == "run" and self._result_entry(path) is not None:
            return {"id": path, "name": path, "kind": entry.kind}
        return self._entry_view(entry, path)

    def resolve_related(self, body: object) -> dict | None:
        """Resolve a file named by a single-file launch without listing its folder."""
        from ._inspection import RunReader

        name = _text(_body(body, {"name"})["name"])
        path = tuple(name.split("/"))
        with self._changed:
            single, project = self._single, self._project
            if single is None or single.kind not in {"plan", "run"}:
                return None
            if not all(map(simple_name, path)):
                return None
            origin = self._artifact(project, single.relative)
            plan = self._screen_plan
        if single.kind == "run":
            if file_kind(path[-1]) != "model":
                return None
            with self._run_reader(project, origin.relative, origin.parent) as (
                session,
                _,
            ):
                with self._changed:
                    self._check_artifact(project, origin, run=True)
                    self._grant_record_model(origin, session.summary)
            with self._changed:
                self._check_artifact(project, origin, run=True)
                return self.project_view() if self._record_model == name else None

        if len(path) != 1 or file_kind(name) != "run":
            return None
        if plan is None or plan["artifact"] != origin:
            plan = inspect(
                "plan", origin, closing=self._closing, readers=self._screen_readers
            )["screen"]
        matching = [
            (row, receipt)
            for row, location, receipt, _ in plan["records"]
            if Path(location).name == name and receipt is not None
        ]
        if len(matching) != 1:
            return None
        ((row, receipt),) = matching
        with self._changed:
            self._check_artifact(project, origin)
            try:
                artifact = project.artifact(path)
            except (OSError, WorkspaceError):
                return None
            if self._related.get(path) == (origin, artifact):
                self._entry_view(_Entry(path, "run"))
                return self.project_view()
            entry = _ScreenRecord(row, artifact, receipt)
            checked = any(
                reading.rows.get(entry, {}).get("revision") == receipt
                for reading in self._screen_reads.values()
            )
        if not checked:
            try:
                with closing(RunReader(closing=self._closing)) as reader:
                    header = reader.open(artifact, source=artifact.path)
            except (OSError, WorkspaceError):
                return None
            if header["row"] != row or header["content_sha256"] != receipt:
                return None
        with self._changed:
            self._check_artifact(project, origin)
            self._check_artifact(project, artifact, run=True)
            self._entry_view(_Entry(path, "run"))
            self._related[path] = (origin, artifact)
            return self.project_view()

    def _grant_record_model(self, origin: Artifact, summary: dict) -> None:
        self._record_model = None
        fact = summary.get("source")
        if fact is None or fact["sha256"] is None:
            return
        project = self._project
        path = Path(fact["path"])
        if path.is_absolute():
            if not path.is_relative_to(project.path):
                return
            path = path.relative_to(project.path)
        if not path.parts or file_kind(path.name) != "model":
            return
        try:
            artifact = project.artifact(path.parts)
            if self._related.get(path.parts) != (origin, artifact):
                if f"sha256:{artifact.read()}" != fact["sha256"]:
                    return
                self._entry_view(_Entry(path.parts, "model"))
                self._related[path.parts] = (origin, artifact)
        except (OSError, WorkspaceError):
            return
        self._record_model = path.as_posix()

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
        record_revision = None
        header = study = changed = None
        if entry.kind == "plan":
            record_revision, header, study, changed = self._open_plan(
                project, entry.relative, request.get("operation")
            )
        if entry.kind == "run":
            with self._changed:
                if project is not self._project:
                    raise _unknown("file")
                artifact = self._artifact(project, entry.relative, parent=entry.parent)
            with self._run_reader(
                project,
                entry.relative,
                artifact.parent,
                cancellation=request.get("operation"),
                remember_open=True,
            ) as opened:
                assert opened is not None
                session, _ = opened
                record_revision = session.summary["content_sha256"]
                summary = session.summary
            changed = artifact.stamp[3] // 1_000_000
            with self._changed:
                if project is not self._project:
                    raise _unknown("file")
                facts = summary["identity"]["inputs"]
                source = summary["source"] or record_source(facts)
                header = self._record_header(
                    project, project.path.joinpath(*entry.relative), source, facts
                )
        view = self.project_view()
        if record_revision is not None:
            view["record_revision"] = record_revision
            view["record_source"] = header
            view["record_study"] = study
            view["record_changed"] = changed
        return view

    def _record_header(
        self,
        project: ProjectFiles,
        record: Path,
        source: dict | None,
        facts: Iterable[dict],
        *,
        restore: bool = False,
    ) -> dict | None:
        """Name the source of the checked record, with inputs authorized for a fresh run."""
        if source is None:
            return None
        location = source["path"]
        found = self._launch_source(project, record, location)
        name, file_id = found.get("name", Path(location).name), found["id"]
        header = {"name": name, "id": file_id}
        if file_id is not None:
            primary = project.path.joinpath(*self._entries[file_id].relative)
        elif restore:
            primary = Path(normpath(project.path / location))
            if primary.is_relative_to(project.path) and primary != project.path:
                header["folder_source"] = primary.relative_to(project.path).as_posix()
        else:
            return header
        try:
            selected = self._record_auxiliary(
                project, primary, facts, {}, available_only=restore
            )
        except WorkspaceError:
            return header
        return {
            **header,
            "read": {
                role: [self._entry_ids[entry] for entry, _ in entries]
                for role, entries in zip(_AUXILIARY_ROLES, selected, strict=True)
            },
        }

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
        key = key or token_urlsafe()
        published = self._job_rows()
        if (
            key not in self._rows
            and len(self._rows.keys() - published) >= MAX_OPENED_ROWS
        ):
            oldest = next(row for row in self._rows if row not in published)
            del self._rows[oldest]
        opened = key not in published
        self._rows[key] = _Row.from_reading(path, parent, summary, revision)
        self._screen_plan = None
        self._screen_opened = opened

    def _job_rows(self) -> set[str]:
        job = self._job
        return set() if job is None else {row["id"] for row in job.rows.values()}

    def _trim_screen_reads(self) -> None:
        # A study keeps its rows during the answer and for one polling interval
        # with room for delay afterwards, even above the budget.
        now = monotonic()
        while (
            self._screen_read_bytes > _SCREEN_SUMMARY_BYTES
            and len(self._screen_reads) > 1
        ):
            idle = next(
                (
                    (key, reading)
                    for key, reading in self._screen_reads.items()
                    if not reading.requests
                ),
                None,
            )
            if idle is None:
                break
            key, reading = idle
            remaining = reading.answered_at + _SCREEN_READ_GRACE - now
            if remaining > 0:
                if self._screen_trim_timer is None and not self._closing.is_set():
                    timer = Timer(remaining, self._trim_screen_reads_after_grace)
                    timer.daemon = True
                    self._screen_trim_timer = timer
                    timer.start()
                break
            del self._screen_reads[key]
            self._screen_read_bytes -= reading.size
            self._screen_row_queue.pop(key, None)
            reading.pending.clear()

    def _trim_screen_reads_after_grace(self) -> None:
        with self._changed:
            self._screen_trim_timer = None
            if not self._closing.is_set():
                self._trim_screen_reads()

    def _finish_screen_read(self, key: _ScreenReadKey, reading: _ScreenRead) -> None:
        with self._changed:
            reading.requests -= 1
            if self._screen_reads.get(key) is reading:
                reading.answered_at = monotonic()
                self._screen_reads.move_to_end(key)
                self._trim_screen_reads()

    def _dispatch_screen_rows(self) -> None:
        """Give each study with queued rows a turn as workers become free."""
        limit = self._screen_row_limit
        if (
            not self._screen_row_queue
            or self._screen_rows_active >= limit
            or self._closing.is_set()
        ):
            return
        busy, warm = self._screen_row_readers.memory_in_use()
        budget = study_memory_budget()
        if budget is None:
            limit = min(limit, _SCREEN_READERS)
        else:
            budget -= self._run_readers_headroom()
        while self._screen_row_queue and self._screen_rows_active < limit:
            key = next(iter(self._screen_row_queue))
            reading = self._screen_reads[key]
            entry = next(iter(reading.pending))
            memory = study_row_memory(entry.artifact.stamp[2], limit=SCREEN_MEMORY)
            if budget is not None and self._screen_rows_active:
                available = budget - self._screen_readers_headroom(busy, warm)
                if self._screen_rows_active < _SCREEN_READERS:
                    available += STUDY_BASELINE_MEMORY_ALLOWANCE
                awaiting = max(0, self._screen_rows_active - len(busy))
                if awaiting < len(warm):
                    available += min(warm[awaiting], memory)
                if memory > available:
                    break
            del self._screen_row_queue[key]
            del reading.pending[entry]
            if reading.pending:
                self._screen_row_queue[key] = None
            reading.active.add(entry)
            self._screen_rows_active += 1
            self._screen_rows_memory += memory
            self._screen_row_workers.submit(
                self._prepare_screen_row,
                key,
                reading.generation,
                entry,
                reading.report,
                memory,
            )

    def _prepare_screen_row(
        self,
        key: _ScreenReadKey,
        generation: object,
        entry: _ScreenRecord,
        report: dict,
        memory: int,
    ) -> None:
        row = None
        size = 0
        try:
            row = self._read_screen_row(entry, report)
            size = _screen_summary_size(row)
        finally:
            with self._changed:
                self._screen_rows_active -= 1
                self._screen_rows_memory -= memory
                reading = self._screen_reads.get(key)
                if reading is not None and reading.generation is generation:
                    reading.active.discard(entry)
                    if (
                        row is not None
                        and not self._closing.is_set()
                        and entry in reading.entries
                    ):
                        reading.rows[entry] = row
                        reading.sizes[entry] = size
                        reading.size += size
                        self._screen_read_bytes += size
                        self._trim_screen_reads()
                self._dispatch_screen_rows()

    def _screen_summary(
        self,
        artifact: Artifact,
        sha256: str | None,
        receipt: str | None,
        report: dict,
    ) -> dict:
        with self._changed:
            memory = self._run_reader_memory(artifact.stamp[2], summary=True)
        return inspect(
            "screen_summary",
            artifact,
            sha256,
            receipt,
            report,
            Path(self._screen_models.name),
            closing=self._closing,
            seconds=60,
            memory=memory,
            readers=self._screen_row_readers,
        )

    def _screen_network(self, left: str, right: str, stop: Event) -> dict:
        from netlab.views import screen_cache

        key = left + right
        found = screen_cache.read_part("network-v1", key, right)
        if found is not None:
            return found
        found = inspect(
            "screen_network",
            Path(self._screen_models.name),
            left,
            right,
            closing=self._closing,
            cancel=stop,
            seconds=SCREEN_SECONDS,
            memory=PROCESS_MEMORY,
            readers=self._screen_readers,
        )
        if "unavailable" not in found:
            screen_cache.write_part("network-v1", key, right, found)
        return found

    def _read_screen_row(self, entry: _ScreenRecord, report: dict) -> dict:
        """The summary of one record, or a refused row with the reason."""
        file_sha256 = None
        try:
            row = self._screen_summary(
                entry.artifact, entry.file_sha256, entry.receipt, report
            )
            file_sha256 = row.get("_file_sha256")
            if row["revision"] != entry.receipt:
                raise WorkspaceError(
                    "The record does not match the plan receipt.",
                    code="record-foreign",
                )
            if row["row"] != entry.name:
                raise WorkspaceError(
                    "Published row does not match the selected plan row.",
                    code="record-foreign",
                )
        except (WorkspaceError, OSError) as error:
            args = {"path": str(entry.artifact.path)}
            for issue in getattr(error, "issues", ()):
                if isinstance(issue, dict):
                    args.update(issue.get("args", {}))
                    file_sha256 = issue.get("_file_sha256", file_sha256)
            rule, message = getattr(error, "code", "record"), str(error)
            facts = ("refused", entry.name, entry.receipt, file_sha256, rule, message)
            row = dict(
                row=entry.name,
                revision=None,
                _refused_revision=digest(repr(facts).encode()),
                identity=None,
                status="refused",
                issues=[
                    dict(
                        rule=rule,
                        message=message,
                        places=[],
                        args=args,
                    )
                ],
                warnings=[],
                questions=[],
                nodes=None,
                observations=[],
                cost=None,
            )
        return row

    @staticmethod
    def _refused_row(coordinates: dict, row: dict) -> dict:
        """A record that cannot be used, at its place in the plan."""
        refused = {**row, "coordinates": coordinates}
        refused["revision"] = refused.pop("_refused_revision")
        return refused

    def _planned_records(
        self, project: ProjectFiles, folder: Relative, planned: Iterable[tuple]
    ) -> tuple[dict[_ScreenRecord, dict], dict[str, dict]]:
        """The records of a plan that are beside it, and why it has no others.

        A plan keeps the places where its records were written. They move with it.
        """
        entries, unavailable = {}, {}
        for name, location, receipt, coordinates in planned:
            relative = (*folder, Path(location).name)
            if receipt is None:
                unavailable[name] = dict(
                    reason="record-not-published",
                    message="The plan has no publication receipt for this record.",
                    args={"path": str(project.path.joinpath(*relative))},
                )
                continue
            try:
                artifact = self._artifact(project, relative, related=False)
            except (WorkspaceError, OSError) as error:
                unavailable[name] = _record_lookup_problem(project, relative, error)
                continue
            entries[_ScreenRecord(name, artifact, receipt)] = coordinates
        return entries, unavailable

    def _beside_screen(
        self,
        project: ProjectFiles,
        id: object,
        own: dict,
        expected_revision: str | None,
        abandoned: Callable[[], bool] | None,
        serving: ExitStack,
    ) -> tuple[_ScreenTarget, _ScreenState, str]:
        with self._changed:
            kind = self._entry(id, "plan", "run").kind
        target = self._screen_target(project, _text(id), kind, abandoned)
        if target.plan is not None:
            revision = target.plan["sha256"]
        else:
            assert target.row is not None
            revision = target.row.content_sha256
        _check_record_revision(expected_revision, revision, code="comparison_changed")
        with self._changed:
            self._check_artifact(project, target.artifact, run=target.row is not None)
            state, _ = self._collect_screen(
                project,
                None,
                target.plan,
                target.row,
                None,
                serving,
                record_report={
                    key: value
                    for key, value in own.items()
                    if key
                    not in {"axis", "baseline", "claims", "family", "coordinates"}
                },
            )
        return target, state, revision

    def _screen_view(
        self,
        action: str,
        body: object,
        *,
        abandoned: Callable[[], bool] | None = None,
        network_visit: str | None = None,
    ) -> dict:
        from netlab.views import check_screen_request

        choice = None
        plan_revision = other_revision = record_revision = job_id = None
        study_rows = False
        if isinstance(body, dict):
            body = body.copy()
            targets = {"job", "plan", "record"} & body.keys()
            if len(targets) > 1:
                raise WorkspaceError("Choose a study job, study plan or run record.")
            if ("record" in targets and "plan_revision" in body) or (
                "plan" in targets and "record_revision" in body
            ):
                raise WorkspaceError(
                    "The revision must belong to the named plan or run record."
                )
            if "plan" in targets:
                choice = _text(body.pop("plan")), "plan"
            if "record" in targets:
                choice = _text(body.pop("record")), "run"
                if (revision := body.pop("record_revision", None)) is not None:
                    record_revision = _text(revision, limit=128)
            if action == "table":
                study_rows = body.pop("study_rows", False)
                if not isinstance(study_rows, bool):
                    raise WorkspaceError("study_rows must be true or false.")
                if "job" in targets:
                    job_id = _text(body.pop("job"))
            if "plan_revision" in body:
                plan_revision = _text(body.pop("plan_revision"), limit=128)
            if action == "variants" and "other_revision" in body:
                other_revision = _text(body.pop("other_revision"), limit=128)
        try:
            request = check_screen_request(action, body)
        except ValueError as error:
            raise WorkspaceError(str(error)) from error
        with self._changed:
            project = self._project
        target = (
            None if choice is None else self._screen_target(project, *choice, abandoned)
        )
        if target is not None and target.row is not None:
            _check_record_revision(record_revision, target.row.content_sha256)
        while True:
            try:
                with ExitStack() as serving:
                    return self._screen_answer(
                        project,
                        action,
                        request,
                        target,
                        plan_revision,
                        other_revision,
                        network_visit,
                        job_id,
                        abandoned,
                        serving,
                        study_rows=study_rows,
                    )
            except _ScreenSelectionChanged:
                if request.get("snapshot") is not None:
                    raise

    def _screen_target(
        self,
        project: ProjectFiles,
        key: str,
        kind: str,
        abandoned: Callable[[], bool] | None,
    ) -> _ScreenTarget:
        """Read a named file without changing the workspace's selected study."""
        with self._changed:
            if project is not self._project:
                raise _unknown("file")
            entry = self._entry(key, kind)
            artifact = self._artifact(project, entry.relative, parent=entry.parent)
            opened_plan = self._screen_plan
        if kind == "plan":
            plan = (
                opened_plan
                if opened_plan is not None and opened_plan["artifact"] == artifact
                else self._read_plan(artifact)
            )
            return _ScreenTarget(artifact, plan=plan)

        with self._run_reader(
            project,
            entry.relative,
            artifact.parent,
            case_check=lambda: self._check_artifact(project, artifact, run=True),
            abandoned=abandoned,
        ) as (session, _):
            row = _Row.from_reading(
                entry.relative, artifact.parent, session.summary, session.revision
            )
        return _ScreenTarget(artifact, row=row)

    def _screen_answer(
        self,
        project: ProjectFiles,
        action: str,
        request: dict,
        target: _ScreenTarget | None,
        plan_revision: str | None,
        other_revision: str | None,
        network_visit: str | None,
        job_id: str | None,
        abandoned: Callable[[], bool] | None,
        serving: ExitStack,
        *,
        study_rows: bool,
    ) -> dict:
        record = None if target is None else target.row
        selected: tuple[_ScreenReadKey, _ScreenRead] | None = None

        def current_plan() -> dict | None:
            plan = self._screen_plan if target is None else target.plan
            _check_record_revision(
                plan_revision, None if plan is None else plan["sha256"]
            )
            return plan

        def batch_for_record() -> _Job | None:
            if (
                (action != "table" or study_rows)
                and record is not None
                and "/".join(record.path) in self._rows
            ):
                return self._job
            return None

        def collect() -> _ScreenState:
            nonlocal selected
            job = None
            plan = None
            one = None
            if job_id is not None:
                job = self._job
                if job is None or job.id != job_id:
                    raise WorkspaceError(
                        "The open study changed", code="conflict", status=409
                    )
                _check_record_revision(plan_revision, None)
            elif record is not None:
                # A row from the active batch stands for that batch in Study.
                # A named record in Tables always stands for itself.
                assert target is not None
                self._check_artifact(project, target.artifact, run=True)
                job = batch_for_record()
                if job is None:
                    one = record
            else:
                plan = current_plan()
                job = self._job if plan is None and not self._screen_opened else None
            state, selected = self._collect_screen(
                project, job, plan, one, selected, serving
            )
            return state

        with self._changed, self._progress:
            _check_cancelled(self._closing, abandoned=abandoned)
            if project is not self._project:
                raise WorkspaceError("Records changed", code="conflict", status=409)
            previous = self._screen_previous
            if (
                target is None
                and plan_revision is None
                and job_id is None
                and previous is not None
                and request.get("snapshot") == previous.snapshot
            ):
                state = previous
            else:
                state = collect()
            if action == "table" and request.get("format") == "csv" and state.running:
                raise WorkspaceError(
                    "The published records are still being read.",
                    code="record-reading",
                    status=409,
                )
            if request.get("snapshot") not in (None, state.snapshot):
                if target is not None and state.running:
                    raise WorkspaceError(
                        "The published records are still being read.",
                        code="record-reading",
                        status=409,
                    )
                raise WorkspaceError("Records changed", code="conflict", status=409)
        archived = state is previous

        def check_current() -> bool:
            """Refuse an answer about other records. Say if it has all that are ready.

            An answer about the rows so far holds while more of them are read.
            Otherwise nobody would get one before the last row.
            """
            _check_cancelled(self._closing, abandoned=abandoned)
            if project is not self._project or (
                archived and previous is not self._screen_previous
            ):
                raise WorkspaceError("Records changed", code="conflict", status=409)
            if not archived:
                # The caller holds _changed, so selection and publication share
                # the same lock as updates from the job and the record reader.
                with self._progress:
                    current = collect()
                    if (
                        state.identity != current.identity
                        or state.unavailable != current.unavailable
                    ):
                        if state.grown_to(current):
                            return False
                        raise _ScreenSelectionChanged()
            return True

        comparison = None
        with self._changed:
            if archived:
                self._check_screen_artifacts(project, state)
        if action == "study" and request.get("page") is not None:
            reply = self._screen_failure_page(request, state)
        else:
            summaries = state.summaries.values()
            if record is not None and action == "table":
                request = {"include_axes": True, **request}
            if request.get("table") not in {"demands", "demand_summary"}:
                summaries = ({**row, "demand_readings": None} for row in summaries)
            if (other := request.get("other")) is not None:
                comparison = self._beside_screen(
                    project, other, state.report, other_revision, abandoned, serving
                )
                _, beside, _ = comparison
                request = {
                    **request,
                    "_network_results": self._screen_networks.known(network_visit),
                    "other": (
                        tuple(
                            {**row, "demand_readings": None}
                            for row in beside.summaries.values()
                        ),
                        beside.expected,
                        beside.report,
                        beside.plan_receipts,
                        beside.unavailable,
                        beside.running,
                    ),
                }
            try:
                reply = inspect(
                    "screen_view",
                    action,
                    request,
                    tuple(summaries),
                    state.expected,
                    state.report,
                    state.running,
                    state.artifacts,
                    state.plan_receipts,
                    state.unavailable,
                    closing=self._closing,
                    seconds=SCREEN_SECONDS,
                    memory=SCREEN_MEMORY,
                    readers=self._screen_readers,
                )
            except WorkspaceError as error:
                if error.code == "too_large" and request.get("table") == "link_loads":
                    raise WorkspaceError(
                        error.message + LINK_LOADS_SIZE_HINT,
                        code=error.code,
                        issues=error.issues,
                        status=error.status,
                    ) from error
                raise
        with self._changed:
            latest = check_current()
            self._check_screen_artifacts(project, state)
            if (
                latest
                and (
                    target is None
                    or (target.plan is not None and target.plan is self._screen_plan)
                    or batch_for_record() is not None
                )
                and not archived
                and state.summaries
                and "page" not in request
            ):
                self._screen_current = state
            if action in {"study", "variants"}:
                reply["plan"] = state.plan and {"sha256": state.plan}
            if action == "table" and "missing" in reply:
                for item in reply["missing"]:
                    if item["reason"] != "solver-refused":
                        item.update(state.unavailable.get(item["row"], {}))
            if action == "table" and request.get("include_axes") and "rows" in reply:
                revisions = {
                    ref["record_revision"]
                    for row in reply["rows"]
                    for field in ("case_ref", "most_case_ref")
                    if (ref := row.get(field)) is not None
                }
                reply["case_records"] = {
                    key: "/".join(state.artifacts[key][0].relative)
                    for key in revisions & state.artifacts.keys()
                }
            if action == "variants":
                if comparison is not None:
                    compared, beside, revision = comparison
                    self._check_artifact(
                        project, compared.artifact, run=compared.row is not None
                    )
                    self._check_screen_artifacts(project, beside)
                    reply["other_revision"] = revision
                    reply["other_running"] = beside.running
                    pending = reply.pop("_network_pending", ())
                    if not beside.running and not state.running:
                        self._screen_networks.want(
                            network_visit, ((left, right) for left, right in pending)
                        )
                for row in (row for one in reply["variants"] for row in one["rows"]):
                    found = state.artifacts.get(row["revision"])
                    row["record"] = found and "/".join(found[0].relative)
            if action in {"variants", "table"} and not isinstance(reply, str):
                notices = [row for row in state.summaries.values() if row.get("notice")]
                if notices:
                    reply["record_notices"] = {
                        "total": len(notices),
                        "rows": [
                            {
                                "row": row["row"],
                                **self._record_notice_view(project, row["notice"]),
                            }
                            for row in notices[:25]
                        ],
                    }
            if reply.get("source") is not None:
                records = state.summaries.values()
                fact = next(iter(records))["source"]
                reply["source"] = {
                    **reply["source"],
                    "id": self._study_source_id(project, fact["path"]),
                }
        return reply

    def _screen_failure_page(self, request: dict, state: _ScreenState) -> dict:
        from netlab.views import (
            ScreenConflict,
            ScreenReading,
            ScreenRecordConflict,
            ScreenStudy,
            study_view,
        )

        page = request["page"]
        if not isinstance(page, dict):
            raise WorkspaceError("Choose a failure group to page.")
        group = _text(page.get("group"))
        try:
            study = ScreenStudy.from_summaries(
                state.summaries.values(),
                expected=state.expected,
                report=state.report,
                plan_receipts=state.plan_receipts,
                running=state.running,
                failure_group=group,
            )
            return study_view(
                study,
                populations=lambda keys: self._screen_populations(state, keys),
                **request,
            )
        except ScreenRecordConflict as error:
            raise WorkspaceError(
                str(error), code="mixed_records", status=409
            ) from error
        except ScreenReading as error:
            raise WorkspaceError(
                str(error), code="record-reading", status=409
            ) from error
        except ScreenConflict as error:
            raise WorkspaceError(str(error), code="conflict", status=409) from error
        except (ValueError, KeyError, TypeError) as error:
            raise WorkspaceError("Invalid failure group selection.") from error

    def _screen_populations(self, state: _ScreenState, revisions: set[str]) -> dict:
        from netlab.views import screen_cache

        def load(row: dict) -> dict:
            revision = row["revision"]
            artifact, file_sha256 = state.artifacts[revision]
            summary = {
                "failure_groups": row["failure_groups"],
                "failure_wires": row["failure_wires"],
                "observations": [
                    {
                        key: entry[key]
                        for key in ("ref", "study", "group_keys")
                        if key in entry
                    }
                    for entry in row["observations"]
                ],
            }
            return inspect(
                "screen_composition",
                artifact,
                file_sha256,
                revision,
                summary,
                closing=self._closing,
                seconds=SCREEN_SECONDS,
                readers=self._screen_readers,
            )

        result = {}
        pending = {}
        with self._screen_population_lock:
            if self._closing.is_set():
                raise _unknown("project")
            for row in state.summaries.values():
                revision = row["revision"]
                if revision not in revisions:
                    continue
                identity = row["_file_sha256"], revision
                cached = screen_cache.read_part("composition", *identity)
                if cached is not None:
                    result[revision] = cached
                    continue
                future = self._screen_population_pending.get(identity)
                if future is None:
                    future = self._screen_population_workers.submit(load, row)
                    self._screen_population_pending[identity] = future
                pending[identity] = future
        try:
            for (_, revision), future in pending.items():
                result[revision] = future.result()
            return result
        finally:
            with self._screen_population_lock:
                for identity, future in pending.items():
                    if (
                        future.done()
                        and self._screen_population_pending.get(identity) is future
                    ):
                        del self._screen_population_pending[identity]

    def _queue_study_rows(
        self,
        key: _ScreenReadKey,
        reading: _ScreenRead,
        entries: Iterable[_ScreenRecord],
    ) -> None:
        if key not in self._screen_reads:
            self._screen_reads[key] = reading
            self._screen_read_bytes += reading.size
        reading.entries = set(entries)
        stale_rows = reading.rows.keys() - reading.entries
        for entry in reading.rows.keys() & reading.entries:
            issues = reading.rows[entry].get("issues", ())
            if issues and issues[0]["rule"] == "reader-memory":
                try:
                    self._run_reader_memory(entry.artifact.stamp[2], summary=True)
                except WorkspaceError:
                    continue
                stale_rows.add(entry)
        for stale in stale_rows:
            del reading.rows[stale]
            size = reading.sizes.pop(stale)
            reading.size -= size
            self._screen_read_bytes -= size
        reading.pending = {
            entry: None
            for entry in entries
            if entry not in reading.rows and entry not in reading.active
        }
        if reading.pending:
            self._screen_row_queue[key] = None
        else:
            self._screen_row_queue.pop(key, None)
        self._trim_screen_reads()
        self._dispatch_screen_rows()

    def _collect_screen(
        self,
        project: ProjectFiles,
        job: _Job | None,
        screen_plan: dict | None,
        record: _Row | None,
        selected: tuple[_ScreenReadKey, _ScreenRead] | None,
        serving: ExitStack,
        *,
        record_report: dict | None = None,
    ) -> tuple[_ScreenState, tuple[_ScreenReadKey, _ScreenRead]]:
        from netlab.views import (
            ScreenRecordConflict,
            check_screen_records,
            screen_report,
            screen_snapshot,
        )

        report: dict = {}
        entries: dict[_ScreenRecord, dict] = {}
        records: list[tuple[_ScreenRecord, dict]] = []
        identity: Artifact | str | tuple[_ScreenRecord, ...]
        plan = None
        plan_receipts = {}
        unavailable: dict[str, dict] = {}
        if screen_plan is not None:
            plan = screen_plan["sha256"]
            self._check_artifact(project, screen_plan["artifact"])
            report = screen_plan["report"]
            expected = tuple(name for name, *_ in screen_plan["records"])
            folder = screen_plan["artifact"].relative[:-1]
            plan_receipts = {name: one for name, _, one, _ in screen_plan["records"]}
            entries, unavailable = self._planned_records(
                project, folder, screen_plan["records"]
            )
            identity = screen_plan["artifact"]
            records = [
                (
                    entry,
                    dict(
                        revision=None,
                        coordinates=coordinates,
                        source=None,
                        identity=None,
                    ),
                )
                for entry, coordinates in entries.items()
            ]
        else:
            if record is not None:
                report = {} if record_report is None else record_report
                opened = [record]
                expected = (record.name,)
            elif job is not None and job.rows:
                report = dict(job.screen_report)
                plan = job.plan_sha256
                plan_receipts = job.plan_receipts
                expected = tuple(job.rows)
                opened = [
                    self._rows[row["id"]]
                    for row in job.rows.values()
                    if row["id"] in self._rows
                ]
            else:
                published = self._job_rows()
                opened = [
                    row for key, row in self._rows.items() if key not in published
                ]
                expected = tuple(dict.fromkeys(row.name for row in opened))
            for row in opened:
                try:
                    artifact = self._artifact(project, row.path)
                except (WorkspaceError, OSError) as error:
                    unavailable[row.name] = _record_lookup_problem(
                        project, row.path, error
                    )
                    continue
                if artifact.parent == row.parent:
                    entry = _ScreenRecord(
                        row.name, artifact, row.content_sha256, row.revision
                    )
                    entries[entry] = report.get("coordinates", {}).get(row.name, {})
                    records.append(
                        (
                            entry,
                            dict(
                                revision=row.content_sha256,
                                coordinates=row.coordinates,
                                source=row.source,
                                identity=row.identity,
                            ),
                        )
                    )
            identity = job.id if job is not None else tuple(entries)

        reading_report = screen_report(report)
        key = project, identity, screen_snapshot((), (), reading_report)
        if selected is not None:
            previous_key, reading = selected
            if key != previous_key:
                raise _ScreenSelectionChanged()
        else:
            reading = self._screen_reads.get(key) or _ScreenRead(reading_report)

        def checked_records():
            for entry, facts in records:
                summary = reading.rows.get(entry, {})
                yield dict(
                    row=entry.name,
                    revision=summary.get("revision")
                    if screen_plan is not None
                    else facts["revision"],
                    coordinates=summary.get("coordinates", facts["coordinates"]),
                    source=summary.get("source", facts["source"]),
                    identity=summary.get("identity", facts["identity"]),
                    publication=str(entry.artifact.path),
                )

        try:
            check_screen_records(
                checked_records(),
                plan_receipts=plan_receipts,
                coordinates=report.get("coordinates"),
            )
        except ScreenRecordConflict as error:
            raise WorkspaceError(
                str(error), code="mixed_records", status=409
            ) from error

        if selected is None:
            # Revalidating an answer must not revive an evicted study.
            reading.requests += 1
            serving.callback(self._finish_screen_read, key, reading)
            self._queue_study_rows(key, reading, entries)
        summaries = {}
        artifacts = {}
        for entry, coordinates in entries.items():
            row = reading.rows.get(entry)
            artifact = entry.artifact
            if row is None:
                unavailable[entry.name] = dict(
                    reason="record-reading",
                    message="The published record is still being read.",
                    args={"path": str(artifact.path)},
                )
                continue
            if row["revision"] is None:
                issue = row["issues"][0]
                unavailable[entry.name] = dict(
                    reason=issue["rule"],
                    message=issue["message"],
                    args=issue["args"],
                )
                summaries[entry.name] = self._refused_row(coordinates, row)
            else:
                summaries[entry.name] = row
                artifacts[row["revision"]] = (
                    artifact,
                    entry.file_sha256 or row["_file_sha256"],
                )
        loading = any(entry not in reading.rows for entry in entries)
        running = loading or (
            job is not None and job.status in {"running", "cancelling"}
        )
        snapshot = screen_snapshot(
            expected,
            [summaries[name]["revision"] for name in expected if name in summaries],
            report,
        )
        state = _ScreenState(
            snapshot,
            summaries,
            expected,
            report,
            artifacts,
            running,
            plan,
            plan_receipts,
            unavailable,
        )
        return state, (key, reading)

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
                if self._single is not None:
                    self._artifact(project, relative)
                return self._entry_ids[entry]
        except (WorkspaceError, OSError):
            pass
        return None

    @staticmethod
    def _launch_input_path(project: ProjectFiles, record: Path, location: str) -> Path:
        written = Path(location)
        if written.is_absolute():
            return Path(normpath(written))
        candidates = dict.fromkeys(
            Path(normpath(folder / written)) for folder in (project.path, record.parent)
        )
        found = []
        for path in candidates:
            if not path.is_relative_to(project.path) or path == project.path:
                continue
            try:
                if project.kind(path.relative_to(project.path).parts) != "folder":
                    found.append(path)
            except (WorkspaceError, OSError):
                pass
        if len(found) > 1:
            names = ", ".join(
                path.relative_to(project.path).as_posix() for path in found
            )
            raise WorkspaceError(
                f"The recorded input {location!r} matches more than one file: {names}.",
                code="ambiguous_input",
            )
        return found[0] if found else Path(normpath(project.path / written))

    def _launch_source(
        self, project: ProjectFiles, record: Path, location: str
    ) -> dict:
        name = Path(location).name
        try:
            path = self._launch_input_path(project, record, location)
            if not path.is_relative_to(project.path):
                return {
                    "id": None,
                    "problem": f"The record points to another folder for {name}.",
                }
            relative = path.relative_to(project.path).parts
            if relative:
                kind = project.kind(relative)
                if kind in {"model", "recipe"}:
                    entry = _Entry(relative, kind)
                    if self._single is None or entry in self._entry_ids:
                        return {
                            "id": self._entry_view(entry)["id"],
                            "name": "/".join(relative),
                        }
        except WorkspaceError as error:
            if error.code == "ambiguous_input":
                return {"id": None, "problem": str(error)}
        except OSError:
            pass
        return {"id": None, "name": name}

    def _record_notice_view(self, project: ProjectFiles, notice: dict) -> dict:
        """Only offer links to models and recipes in the open project."""

        def model_path(location: str | None) -> str | None:
            if not location:
                return None
            path = Path(normpath(location))
            if path.is_absolute():
                if not path.is_relative_to(project.path):
                    return None
                path = path.relative_to(project.path)
            if not path.parts or ".." in path.parts:
                return None
            if self._single is not None:
                if self._study_source_id(project, path.as_posix()) is not None:
                    return path.as_posix()
                return None
            try:
                if project.kind(path.parts) in {"model", "recipe"}:
                    return path.as_posix()
            except (WorkspaceError, OSError):
                pass
            return None

        source = model_path(notice["source"])
        return {
            **notice,
            "source": source,
            "issues": [
                {
                    **issue,
                    "places": [
                        {**place, "file": model_path(place.get("source"))}
                        for place in issue.get("places", ())
                    ],
                }
                for issue in notice["issues"]
            ],
        }

    def screen_record(
        self, body: object, *, abandoned: Callable[[], bool] | None = None
    ) -> dict:
        """Answer about one record by the id of its file: a view of ``RunExplorer``."""
        view = body.get("view") if isinstance(body, dict) else None
        if not isinstance(view, str) or view not in _RECORD_VIEWS:
            raise WorkspaceError("Unknown view of a record.")
        options = _body(body, {"id", "view"}, _RECORD_VIEWS[view] | {"revision"}).copy()
        expected = (
            _text(options.pop("revision"), limit=128) if "revision" in options else None
        )
        if "list_nodes" in options and type(options["list_nodes"]) is not bool:
            raise WorkspaceError("Choose whether to list the nodes.")
        if "open_run" in options and type(options["open_run"]) is not bool:
            raise WorkspaceError("Choose whether to open the only run.")
        if view == "record_links" and "query" in options:
            _text(options["query"])
        for name in ("question", "at", "event", "node"):
            if name in options:
                _text(options[name])
        for name in ("study", "case", "run", "offset"):
            if name in options:
                _index(options[name])
        key = options.pop("id")
        orders = []
        if "compare" in options:
            other = _body(options.pop("compare"), {"id", "revision"})
            comparison = self._compare_records(
                key,
                other["id"],
                expected,
                _text(other["revision"], limit=128),
                abandoned,
            )
            orders = [
                (one["question"], one["study"], one["loss_order"])
                for one in comparison["lists"]
                if one["loss_order"]
                and (
                    "question" not in options
                    or (one["question"], one["study"])
                    == (options["question"], options.get("study", 0))
                )
            ]
        with self._changed:
            project = self._project
            entry = self._entry(key, "run")
            artifact = self._artifact(project, entry.relative, parent=entry.parent)

        def check_current() -> None:
            if project is not self._project or self._entry(key, "run") != entry:
                raise _unknown("file")
            self._check_artifact(project, artifact, run=True)

        with ExitStack() as stack:
            if orders:
                # The ranks can cover many cases. The reader's command stays bounded.
                ranks = stack.enter_context(
                    NamedTemporaryFile(
                        mode="w", encoding="utf-8", prefix="netlab-loss-order-"
                    )
                )
                dump(orders, ranks, separators=(",", ":"))
                ranks.flush()
                options["loss_order_file"] = ranks.name
            session, stop = stack.enter_context(
                self._run_reader(
                    project,
                    entry.relative,
                    artifact.parent,
                    case_check=check_current,
                    abandoned=abandoned,
                )
            )
            _check_record_revision(expected, session.summary["content_sha256"])
            reply = session.reader.case(options, cancel=stop.is_set)
        if view in {"failure", "failures"}:
            path = reply["source"].pop("path")
            with self._changed:
                check_current()
                reply["source"].update(
                    {"id": None}
                    if path is None
                    else self._launch_source(project, artifact.path, path)
                )
        if view in {"record_status", "failures"} and reply["notice"] is not None:
            with self._changed:
                check_current()
                reply["notice"] = self._record_notice_view(project, reply["notice"])
        return reply

    def screen_compare(
        self, body: object, *, abandoned: Callable[[], bool] | None = None
    ) -> dict:
        """Set the failures of one record beside the same failures of another."""
        request = _body(body, {"id", "other"}, {"revision", "other_revision"})
        expected, other = (
            _text(request[name], limit=128) if name in request else None
            for name in ("revision", "other_revision")
        )
        reply = self._compare_records(
            request["id"], request["other"], expected, other, abandoned
        )
        return {
            **reply,
            "lists": [
                {name: value for name, value in one.items() if name != "loss_order"}
                for one in reply["lists"]
            ],
        }

    def _compare_records(
        self,
        key: str,
        other_key: str,
        expected: str | None,
        other: str | None,
        abandoned: Callable[[], bool] | None,
    ) -> dict:
        with self._changed:
            project = self._project
            entries = [self._entry(name, "run") for name in (key, other_key)]
            artifacts = tuple(
                self._artifact(project, entry.relative, parent=entry.parent)
                for entry in entries
            )
        # Each comparison reads two records in a process of its own, so one at a time.
        while not self._comparing.acquire(timeout=_CASE_WAIT_POLL):
            _check_cancelled(self._closing, abandoned=abandoned)
        try:
            if self._compared is None or self._compared[0] != artifacts:
                self._compared = (
                    artifacts,
                    inspect(
                        "compare_failures",
                        *artifacts,
                        closing=self._closing,
                        seconds=SCREEN_SECONDS,
                    ),
                )
            reply = dict(self._compared[1])
        finally:
            self._comparing.release()
        revision, reply["other_revision"] = reply.pop("revisions")
        _check_record_revision(expected, revision)
        _check_record_revision(
            other, reply["other_revision"], code="comparison_changed"
        )
        with self._changed:
            for artifact in artifacts:
                self._check_artifact(project, artifact, run=True)
        return reply

    def screen_inputs(self, body: object) -> dict:
        """Check today's files against the inputs named by a run or study plan."""
        request = _body(body, {"id"}, {"revision", "compare", "restore", "row"})
        expected = (
            _text(request["revision"], limit=128) if "revision" in request else None
        )
        compare = None
        if "compare" in request:
            compare = _body(request["compare"], {"name", "on_disk"})
            _text(compare["name"])
            _text(compare["on_disk"], limit=128)
            if expected is None:
                raise WorkspaceError("Choose the revision of the record to compare.")
        with self._changed:
            project = self._project
            entry = self._entry(request["id"], "run", "plan")
            artifact = self._artifact(project, entry.relative, parent=entry.parent)
            plan = self._screen_plan
        if "restore" in request:
            if (
                request["restore"] is not True
                or compare is not None
                or expected is None
            ):
                raise WorkspaceError("Choose the revision whose model text to restore.")
            row = _text(request["row"]) if "row" in request else None
            if row is not None and entry.kind != "plan":
                raise WorkspaceError("Choose a row of the study.")
            version, original, source, facts, choices = self._archived_model(
                project, artifact, entry.kind, expected, row
            )
            if original is None:
                if choices:
                    return {"revision": version, "rows": choices}
                raise WorkspaceError("The original model text is unavailable.")
            with self._changed:
                self._check_artifact(project, artifact)
                header = self._record_header(
                    project, artifact.path, source, facts, restore=True
                )
            changes = self._input_changes(project, artifact, facts)
            return {
                "revision": version,
                "text": original,
                "source": header,
                "changed_inputs": [
                    change
                    for change in changes
                    if header is None or change["name"] != header["name"]
                ],
            }
        if "row" in request:
            raise WorkspaceError("Choose a row when restoring a study.")
        if entry.kind == "plan":
            if compare is not None:
                raise WorkspaceError(
                    "Use the archived model text to compare this study."
                )
            if plan is None or plan["artifact"] != artifact:
                answer = inspect(
                    "plan",
                    artifact,
                    closing=self._closing,
                    readers=self._screen_readers,
                )
                plan = {**answer["screen"], "sha256": answer["revision"]}
            _check_record_revision(expected, plan["sha256"])
            return {
                "revision": plan["sha256"],
                "changes": self._input_changes(project, artifact, plan["input_files"]),
            }
        revision, facts, model, embedded, _ = self._record_input_source(
            project, artifact, expected, with_text=compare is not None
        )

        def versions() -> dict:
            return {
                "revision": revision,
                "changes": self._input_changes(
                    project, artifact, facts, model=model, embedded=embedded
                ),
            }

        reply = versions()
        if compare is None:
            return reply
        name, on_disk = compare["name"], compare["on_disk"]
        matching = next((one for one in reply["changes"] if one["name"] == name), None)
        if (
            matching is None
            or matching["current"] != on_disk
            or not matching["can_compare"]
        ):
            return reply
        with self._changed:
            self._check_artifact(project, artifact)
            try:
                current = project.read(tuple(name.split("/")), _COMPARE_INPUT_BYTES)
            except (OSError, WorkspaceError):
                current = None
        if current is None or f"sha256:{digest(current)}" != on_disk:
            return versions()
        assert embedded is not None and embedded["text"] is not None
        return {
            **reply,
            "diff": _input_diff(embedded["text"], current.decode("utf-8"), "On disk"),
        }

    def _archived_model(
        self,
        project: ProjectFiles,
        artifact: Artifact,
        kind: str,
        expected: str,
        row: str | None,
    ) -> tuple[str, str | None, dict | None, list[dict], list[str]]:
        if kind == "plan":
            found = self._plan_source_text(artifact, row)
            revision, facts = found["revision"], found["input_files"]
            _check_record_revision(expected, revision)
            return (
                revision,
                found["text"],
                record_source(facts),
                facts,
                found["rows"],
            )
        with self._run_reader(project, artifact.relative, artifact.parent) as (
            session,
            stop,
        ):
            summary = session.summary
            revision = summary["content_sha256"]
            _check_record_revision(expected, revision)
            source = summary["source"]
            facts = ([source] if source else []) + summary["identity"]["inputs"]
            found = session.reader.case({"view": "archived_model"}, cancel=stop.is_set)
        original = found["text"]
        if original is None and source is not None and source["kind"] == "study":
            # A row reads the text from the plan that has its publication receipt.
            folder = artifact.relative[:-1]
            with self._changed:
                self._check_artifact(project, artifact)
                listed, _ = project.entries(folder)
                plans = []
                for name, kind in listed:
                    if kind == "plan":
                        with suppress(WorkspaceError, OSError):
                            plans.append(
                                self._artifact(
                                    project, (*folder, name), parent=artifact.parent
                                )
                            )
            for plan in plans:
                with suppress(WorkspaceError):
                    text = self._plan_source_text(plan, found["row"], revision)["text"]
                    if (
                        text is not None
                        and f"sha256:{digest(text.encode('utf-8'))}" == source["sha256"]
                    ):
                        original = text
                        break
        return revision, original, source, facts, []

    def _plan_source_text(
        self, artifact: Artifact, row: str | None = None, receipt: str | None = None
    ) -> dict:
        return inspect(
            "plan_source",
            artifact,
            row,
            receipt,
            closing=self._closing,
            readers=self._screen_readers,
        )

    def _record_input_source(
        self,
        project: ProjectFiles,
        artifact: Artifact,
        expected: str | None,
        *,
        with_text: bool,
        held: Event | None = None,
        effective: bool = False,
    ) -> tuple[str, list[dict], str | None, dict | None, dict | None]:
        with self._run_reader(
            project, artifact.relative, artifact.parent, held=held
        ) as (
            session,
            stop,
        ):
            summary = session.summary
            revision = summary["content_sha256"]
            _check_record_revision(expected, revision)
            identity = summary["identity"]
            source = summary["source"]
            facts = ([source] if source else []) + identity["inputs"]
            model = identity["model"]
            embedded = None
            if model is not None and (
                effective or any(fact["sha256"] == model for fact in facts)
            ):
                embedded = session.reader.case(
                    {
                        "view": "recorded_input_text",
                        "sha256": model,
                        "limit": MAX_SOURCE if effective else _COMPARE_INPUT_BYTES,
                        "metadata": not with_text,
                    },
                    cancel=stop.is_set,
                )
            study = (
                session.reader.case({"view": "recorded_study"}, cancel=stop.is_set)
                if effective and source is not None and source["kind"] == "study"
                else None
            )
        return revision, facts, model, embedded, study

    def _draft_input_changes(
        self,
        project: ProjectFiles,
        primary: Path,
        data: bytes,
        inputs: dict[Path, str],
        facts: list[dict],
        effective: dict | None,
        embedded: dict | None,
        study: dict | None,
    ) -> list[dict]:
        """Compare a checked draft's source bytes and pinned inputs to its answer."""
        recorded: dict[Path, set[str]] = {}
        for path, versions in _recorded_input_versions(facts).items():
            recorded.setdefault(project.path / path, set()).update(versions)

        primary_digest = digest(data)
        current = inputs | {primary: primary_digest}
        changes = []
        for path in dict.fromkeys((*recorded, *current)):
            previous = recorded.get(path, set())
            version = f"sha256:{current[path]}" if path in current else None
            fields = effective if path == primary else None
            batch = study if path == primary and previous != {version} else None
            if batch is None and (
                (fields is not None and not fields["total"])
                or (fields is None and previous == {version})
            ):
                continue
            name = (
                path.relative_to(project.path).as_posix()
                if path.is_relative_to(project.path)
                else path.name
            )
            basis = (
                "Draft"
                if path == primary and primary_digest != inputs[primary]
                else "On disk"
            )
            if version is None:
                basis = "For this run"
            change = {
                "name": name,
                "recorded": sorted(previous),
                "current": version,
                "basis": basis,
            }
            if batch is not None:
                change["study"] = batch
            if fields is not None and fields["total"]:
                change["fields"] = fields
            elif fields is None and path == primary:
                if embedded is not None and embedded["too_large"]:
                    change["comparison_too_large"] = True
                else:
                    change["comparison_unavailable"] = True
            changes.append(change)
        return changes

    def _record_auxiliary(
        self,
        project: ProjectFiles,
        primary: Path,
        facts: Iterable[dict],
        request: dict,
        *,
        available_only: bool = False,
    ) -> tuple[
        list[tuple[_Entry, str | None]],
        list[tuple[_Entry, str | None]],
        list[tuple[_Entry, str | None]],
    ]:
        """Recover the ordered input selections of an answer in this project."""
        selected: dict[str, list[tuple[_Entry, str | None]]] = {
            role: [] for role in _AUXILIARY_ROLES
        }
        missing = []
        with self._changed:
            for fact in facts:
                path = Path(normpath(project.path / fact["path"]))
                role = {"library": "libraries", "results": "results"}.get(
                    fact["kind"], "inputs"
                )
                if path == primary and role == "inputs":
                    continue
                if not path.is_relative_to(project.path):
                    missing.append(path.name)
                    continue
                relative = path.relative_to(project.path).parts
                names = {"model", "recipe", "input"} if role == "inputs" else {"model"}
                kind = file_kind(path.name)
                if kind not in names:
                    missing.append("/".join(relative))
                    continue
                assert kind is not None
                entry = _Entry(relative, kind)
                if self._single is not None and (
                    role != "inputs" or entry not in self._entry_ids
                ):
                    missing.append("/".join(relative))
                    continue
                try:
                    available = project.kind(relative) == kind
                except (WorkspaceError, OSError):
                    available = False
                if not available:
                    missing.append("/".join(relative))
                    continue
                self._entry_view(entry)
                choice = (entry, None)
                if role == "results" or choice not in selected[role]:
                    selected[role].append(choice)
            supplied = self._auxiliary(request) if _AUXILIARY & request.keys() else None
        if missing and not available_only:
            names = ", ".join(dict.fromkeys(missing))
            raise WorkspaceError(
                f"Connect the recorded inputs to this project before continuing: {names}.",
                code="missing_input",
            )
        if supplied is not None:
            for role, pinned in zip(_AUXILIARY_ROLES, supplied, strict=True):
                if role not in request:
                    continue
                if [entry for entry, _ in pinned] != [
                    entry for entry, _ in selected[role]
                ]:
                    raise WorkspaceError(
                        f"The selected {role} differ from those of the recorded calculation."
                    )
                selected[role] = pinned
        return selected["inputs"], selected["libraries"], selected["results"]

    def _input_changes(
        self,
        project: ProjectFiles,
        record: Artifact,
        facts: Iterable[dict],
        *,
        model: str | None = None,
        embedded: dict | None = None,
    ) -> list[dict]:
        """Bind the recorded paths to readable inputs of this project."""
        groups = _recorded_input_versions(facts)
        entries = []
        with self._changed:
            self._check_artifact(project, record)
            for path, recorded in groups.items():
                relative = (
                    path.relative_to(project.path).parts
                    if path.is_absolute() and path.is_relative_to(project.path)
                    else path.parts
                    if not path.is_absolute()
                    else ()
                )
                kind = file_kind(relative[-1]) if relative else None
                readable = (
                    kind in {"model", "recipe", "input", "run"}
                    and all(map(simple_name, relative))
                    and (
                        self._single is None
                        or _Entry(relative, kind) in self._entry_ids
                    )
                )
                current = None
                if readable:
                    with suppress(OSError, WorkspaceError):
                        current = self._artifact(project, relative)
                entries.append(("/".join(relative) or path.name, recorded, current))
        artifacts = tuple(
            (current, _COMPARE_INPUT_BYTES if embedded and model in recorded else 0)
            for _, recorded, current in entries
            if current is not None
        )
        revisions = (
            iter(
                inspect(
                    "input_versions",
                    artifacts,
                    closing=self._closing,
                    readers=self._screen_readers,
                )["versions"]
            )
            if artifacts
            else iter(())
        )
        changes = []
        for name, recorded, current in entries:
            revision, lines = next(revisions) if current is not None else (None, None)
            if recorded == {revision}:
                continue
            comparison = (
                embedded if model in recorded and revision is not None else None
            )
            too_large = bool(
                comparison
                and current is not None
                and (
                    comparison["too_large"]
                    or current.stamp[2] > _COMPARE_INPUT_BYTES
                    or (
                        lines is not None
                        and comparison["lines"] is not None
                        and lines + comparison["lines"] > _COMPARE_INPUT_LINES
                    )
                )
            )
            changes.append(
                {
                    "name": name,
                    "recorded": sorted(recorded),
                    "current": revision,
                    "can_compare": bool(
                        comparison
                        and comparison["lines"] is not None
                        and lines is not None
                        and not too_large
                    ),
                    **({"comparison_too_large": True} if too_large else {}),
                }
            )
        with self._changed:
            self._check_artifact(project, record)
        return changes

    def screen_study(
        self, body: object, *, abandoned: Callable[[], bool] | None = None
    ) -> dict:
        return self._screen_view("study", body, abandoned=abandoned)

    def screen_run(
        self, body: object, *, abandoned: Callable[[], bool] | None = None
    ) -> dict:
        request = _body(
            body,
            {"id"},
            {
                "question",
                "study",
                "run",
                "revision",
                "start",
                "end",
                "at",
                "limit",
                "offset",
                "work_offset",
                "breakdown_offset",
                "event_order",
                "by",
                "participant",
                "participant_by",
                "network_revision",
                "map_losses_only",
                "work_losses",
                "format",
                "pixels",
            },
        ).copy()
        if (
            "map_losses_only" in request
            and type(request["map_losses_only"]) is not bool
        ):
            raise WorkspaceError("Choose whether to read only the map's losses.")
        if "work_losses" in request and type(request["work_losses"]) is not bool:
            raise WorkspaceError("Choose whether to read the work's losses.")
        for key in {
            "question",
            "revision",
            "start",
            "end",
            "at",
            "event_order",
            "by",
            "participant_by",
            "network_revision",
            "format",
        } & request.keys():
            _text(request[key], limit=256)
        if "participant" in request:
            _text(request["participant"], limit=2048)
        expected = request.pop("revision", None)
        with self._changed:
            project = self._project
            entry = self._entry(_text(request.pop("id")), "run")
            parent = self._artifact(project, entry.relative, parent=entry.parent).parent
        with self._run_reader(project, entry.relative, parent, abandoned=abandoned) as (
            session,
            stop,
        ):
            _check_record_revision(expected, session.summary["content_sha256"])
            return session.reader.time_run(
                request, cancel=lambda: stop.is_set() or bool(abandoned and abandoned())
            )

    def screen_network_interest(self, body: object) -> dict:
        request = _body(body, set(), {"leave"})
        with self._changed:
            if "leave" in request:
                self._screen_networks.leave(_text(request["leave"], limit=128))
                return {}
            _check_cancelled(self._closing)
            return {"visit": self._screen_networks.open()}

    def screen_variants(
        self, body: object, *, abandoned: Callable[[], bool] | None = None
    ) -> dict:
        if not isinstance(body, dict) or "network_visit" not in body:
            return self._screen_view("variants", body, abandoned=abandoned)
        request = body.copy()
        visit = _text(request.pop("network_visit"), limit=128)
        with self._screen_networks.serving(visit):
            return self._screen_view(
                "variants", request, abandoned=abandoned, network_visit=visit
            )

    def screen_table(
        self, body: object, *, abandoned: Callable[[], bool] | None = None
    ) -> dict:
        return self._screen_view("table", body, abandoned=abandoned)

    def _row_label(self, row: _Row) -> str:
        """Name an open run, with its file when another open run has the same name."""
        if sum(other.name == row.name for other in self._rows.values()) < 2:
            return row.name
        return f"{row.name} · {'/'.join(row.path)}"

    def _source_header(self, key: str, entry: _Entry, sha256: str) -> dict:
        return {
            "id": key,
            "name": entry.relative[-1],
            "source": str(self._project.path.joinpath(*entry.relative)),
            "kind": entry.kind,
            "revision": self._revision(entry.relative, sha256),
            "sha256": f"sha256:{sha256}",
        }

    def source(self, body: object) -> dict:
        request = _body(body, {"id"}, {"operation"})
        with self._reading(request.get("operation")) as stop:
            self._close_run_reader()
            with self._changed:
                entry = self._entry(request["id"], "model", "recipe", "input")
                project = self._project
                artifact = self._artifact(project, entry.relative)
                # The worker needs the HTTP envelope size. Both digests have fixed widths.
                header = self._source_header(request["id"], entry, "0" * 64)
            result = inspect(
                "source", artifact, header, closing=self._closing, cancel=stop
            )
            with self._changed:
                self._check_artifact(project, artifact)
                return {
                    **result,
                    **self._source_header(request["id"], entry, result["sha256"]),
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
        result = inspect(
            operation, artifact, closing=self._closing, readers=self._screen_readers
        )
        with self._changed:
            self._check_artifact(project, artifact)
            return {
                "id": request["id"],
                "revision": self._revision(entry.relative, result["sha256"]),
                **({"study": result["study"]} if asked else {}),
            }

    def _selected_revisions(
        self, values: object, *kinds: str
    ) -> list[tuple[_Entry, str | None]]:
        selections = []
        for value in _items(values, MAX_INPUTS):
            item = _body(value, {"id", "revision"})
            selections.append(
                (self._entry(item["id"], *kinds), _text(item["revision"]))
            )
        return selections

    def _auxiliary(self, request: dict) -> tuple[list[tuple[_Entry, str | None]], ...]:
        if self._single is not None and (
            request.get("libraries") or request.get("results")
        ):
            raise WorkspaceError(
                "Open the project folder to choose libraries and external results."
            )
        return (
            self._selected_revisions(
                request.get("inputs", []), "model", "input", "recipe"
            ),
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
            "revisions",
            tuple(artifacts),
            closing=self._closing,
            cancel=cancel,
            readers=self._screen_readers,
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
        recorded: tuple[list[tuple[_Entry, str | None]], ...] | None = None,
    ):
        from netlab import ModelJob

        with self._changed:
            if project is not self._project:
                raise _unknown("project")
            auxiliary = self._auxiliary(request) if recorded is None else recorded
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
        background: bool = False,
        seconds: int | None = None,
        counted: bool = False,
    ) -> dict:
        """Read a draft with its selected inputs, for the preview and for its pages."""
        request = _body(body, _DRAFT | required, _AUXILIARY | options)
        data = _source_bytes(request["text"])
        choices = _options(request, (required | options) - {"record"})
        if "row" in choices:
            _index(choices["row"])
        values: tuple = ({**choices, **self._draft_limits()},)
        with (
            self._reading(inspection, background=background) as stop,
            self._counting(values[0]) if counted else nullcontext(),
        ):
            with self._changed:
                project = self._project
                entry = self._entry(request["id"], "model", "recipe")
                primary = project.path.joinpath(*entry.relative)
                reference = request.get("record")
                artifact = None
                if reference is not None:
                    record = self._entry(reference["id"], "run")
                    artifact = self._artifact(
                        project, record.relative, parent=record.parent
                    )
            recorded = None
            facts = None
            embedded = None
            if artifact is not None and reference is not None:
                sources = self._record_input_source(
                    project,
                    artifact,
                    reference["revision"],
                    with_text=True,
                    held=stop,
                    effective=True,
                )
                facts = [
                    {
                        **fact,
                        "path": str(
                            self._launch_input_path(
                                project, artifact.path, fact["path"]
                            )
                        ),
                    }
                    for fact in sources[1]
                ]
                if facts and facts[0]["kind"] in {"model", "study", "recipe"}:
                    origin = Path(facts[0]["path"])
                    if not origin.is_relative_to(project.path):
                        raise WorkspaceError(
                            f"The record points to another folder for {origin.name}.",
                            code="missing_input",
                        )
                    if origin != primary:
                        raise WorkspaceError(
                            f"The record points to {origin.relative_to(project.path)}.",
                            code="wrong_input",
                        )
                recorded = self._record_auxiliary(project, primary, facts, request)
                embedded = sources[3]
                values[0]["recorded_study"] = sources[4]
                if embedded is not None and embedded["text"] is not None:
                    values[0]["recorded_model"] = embedded["text"]
            job, inputs, auxiliary = self._editor_job(
                request, entry, project, cancel=stop, recorded=recorded
            )
            with self._changed:
                _check_cancelled(stop)
                if (
                    self._project is not project
                    or self._entries.get(request["id"]) != entry
                ):
                    raise _unknown("file")
            self._close_run_reader()
            result = inspect(
                operation,
                data,
                job,
                inputs,
                *values,
                source=primary,
                closing=self._closing,
                cancel=stop,
                seconds=self._build_seconds + 5 if seconds is None else seconds,
            )
            with self._changed:
                _check_cancelled(stop)
                if (
                    self._closing.is_set()
                    or self._project is not project
                    or self._entries.get(request["id"]) != entry
                ):
                    raise _unknown("file")
                if artifact is not None and facts is not None:
                    self._check_artifact(project, artifact, run=True)
                    result["input_changes"] = self._draft_input_changes(
                        project,
                        primary,
                        data,
                        inputs,
                        facts,
                        result.pop("_effective_changes", None),
                        embedded,
                        result.pop("_study_changes", None),
                    )
                    result["read"] = {
                        role: [
                            {
                                "id": self._entry_ids[item],
                                "revision": self._revision(
                                    item.relative,
                                    inputs[project.path.joinpath(*item.relative)],
                                ),
                            }
                            for item, _ in selection
                        ]
                        for role, selection in zip(
                            _AUXILIARY_ROLES, auxiliary, strict=True
                        )
                    }
            return result

    def preview_drawing(self, body: object, *, inspection: object = None) -> dict:
        """Draw a draft, or a new model that has no file yet, in a reader that stays."""
        return self._read_draft(
            body, "drawing", {"row", "upto", "capacity_comparison"}, inspection
        )

    def preview_variants(self, body: object, *, inspection: object = None) -> dict:
        """Expand the variants of a draft without building any of them."""
        return self._read_draft(body, "draft_variants", set(), inspection)

    def preview_row(self, body: object, *, inspection: object = None) -> dict:
        """Build one row of a draft while nobody asks for anything else.

        The whole model gives the warnings and installed fabric optics of the row.
        The selected row can also give its metric choices to a partial drawing.
        """
        return self._read_draft(
            body, "validate_row", {"row", "metric_choices"}, inspection, background=True
        )

    def preview_file(self, body: object, *, inspection: object = None) -> dict:
        """Check a saved file as it is, also one that is too large for the editor."""
        request = _body(body, {"id", "revision"}, _AUXILIARY | {"background"})
        background = request.get("background", False)
        if type(background) is not bool:
            raise WorkspaceError("The background field must be true or false.")
        with self._reading(inspection, background=background) as stop:
            with self._changed:
                project = self._project
                entry = self._entry(request["id"], "model", "recipe")
            job, inputs, _ = self._editor_job(request, entry, project, cancel=stop)
            limit = self._build_seconds
            return inspect(
                "check_file",
                job,
                inputs,
                {"build_timeout": limit, "built": str(self._steps.built)},
                source=job.output,
                closing=self._closing,
                cancel=stop,
                seconds=int(limit) + 15,
            )

    def _draft_limits(self) -> dict:
        """How long a check may build a network, and the steps that it need not build."""
        return {
            "build_timeout": self._build_seconds,
            "built": str(self._steps.built),
        }

    def _draft_job(
        self, request: dict, project: ProjectFiles, folder: Relative, stop: Event | None
    ) -> tuple:
        """The job and the granted files of a draft, or of a new model that has no file yet."""
        from netlab import ModelJob

        if "id" in request:
            entry = self._entry(request["id"], "model", "recipe")
            job, inputs, _ = self._editor_job(request, entry, project, cancel=stop)
            return job, inputs
        steps, libraries, results = self._auxiliary(request)
        primary = project.path.joinpath(*folder, "model.yaml")
        granted = self._input_paths(
            [*steps, *libraries, *results], project=project, cancel=stop
        )
        job = ModelJob(
            "preview",
            primary,
            primary,
            libraries=tuple(
                project.path.joinpath(*item.relative) for item, _ in libraries
            ),
            results=tuple(project.path.joinpath(*item.relative) for item, _ in results),
        )
        return job, granted

    def _compare_draft_reports(
        self, key: _ReportDraft, data: bytes, row: int, result: dict
    ) -> None:
        """Compare full report checks of the same draft and granted inputs."""
        from netlab import compare_report_selections

        selection = result.pop("_report_selection", None)
        if selection is None:
            return
        known = self._draft_reports.setdefault(key, {})
        known[row] = selection
        self._draft_reports.move_to_end(key)
        if len(self._draft_reports) > 8:
            self._draft_reports.popitem(last=False)
        if len(known) > 64:
            del known[max(index for index in known if index != row)]

        order = sorted(known)
        _, _, reference = known[order[0]]
        for number in order[1:]:
            name, coordinates, selected = known[number]
            issue = compare_report_selections(
                selected,
                reference,
                row=name,
                coordinates=coordinates,
                source=data,
                source_name=str(key[1]),
            )
            if issue is not None:
                result["report_mismatch"] = {"row": number, "issue": issue}
                if number == row:
                    result.setdefault("report_issues", []).append(issue)
                break

    def _read_draft(
        self,
        body: object,
        operation: str,
        options: set[str],
        inspection: object,
        required: frozenset[str] = frozenset(),
        *,
        background: bool = False,
    ) -> dict:
        named = isinstance(body, dict) and "id" in body
        needed = (_DRAFT if named else {"text"}) | required
        request = _body(body, needed, _AUXILIARY | options)
        choices: dict[str, object] = {name: _text(request[name]) for name in required}
        data = _source_bytes(request["text"])
        row, upto = request.get("row", 0), request.get("upto")
        _index(row)
        if "metric_choices" in request:
            metric_choices = request["metric_choices"]
            if type(metric_choices) is not bool:
                raise WorkspaceError("The metric_choices field must be true or false.")
            choices["metric_choices"] = metric_choices
        if upto is not None:
            _index(upto)
        comparison = None
        renamed: dict[str, str] = {}
        if "capacity_comparison" in request:
            comparison = _body(
                request["capacity_comparison"], set(), {"before", "renamed"}
            )
            if "before" in comparison:
                _text(comparison["before"], limit=32)
            addresses = comparison.get("renamed", {})
            if not isinstance(addresses, dict):
                raise WorkspaceError("Expected renamed addresses.")
            renamed = {_text(name): _text(value) for name, value in addresses.items()}
            choices["compare_capacity"] = True
        with self._reading(inspection, background=background) as stop:
            with self._changed:
                project, folder = self._project, self._folder
            job, grants = self._draft_job(request, project, folder, stop)
            revision = digest(data)
            # An unnamed draft has no primary file version. Expanded rows carry
            # that inline source and can pin every file selected as an input.
            inputs = grants if named else (job.model, *grants)
            if not named:
                choices["expanded_inputs"] = {job.model: revision, **grants}
            # The reader itself has a deadline, so the build needs no process of its own.
            result = inspect(
                operation,
                data,
                job,
                inputs,
                {
                    **choices,
                    "row": row,
                    "build_timeout": None,
                    "upto": upto,
                    "built": str(self._steps.built),
                },
                source=job.output,
                closing=self._closing,
                cancel=stop,
                seconds=self._build_seconds + 5,
                readers=self._screen_readers,
            )
            if comparison is not None:
                from ._drawing import capacity_changes

                current = result.pop("_capacities")
                unit = result["units"]["rate"]
                before = comparison.get("before")
                with self._changed:
                    _check_cancelled(stop)
                    if project is not self._project:
                        raise _unknown("project")
                    prior = (
                        self._draft_capacities.get(before)
                        if before is not None
                        else None
                    )
                    token = token_hex(16)
                    self._draft_capacities[token] = (project, unit, current)
                    while len(self._draft_capacities) > 4:
                        self._draft_capacities.popitem(last=False)
                result["capacity_snapshot"] = token
                if prior is not None and prior[0] is project:
                    result["capacity_changes"] = {
                        "before": before,
                        "count": capacity_changes(
                            prior[2], current, prior[1] == unit, renamed
                        ),
                    }

            # Only a completed check in this project contributes report evidence.
            if "_report_selection" in result:
                with self._changed:
                    _check_cancelled(stop)
                    if project is not self._project:
                        raise _unknown("project")
                    key = (
                        project,
                        job.model,
                        revision,
                        job.libraries,
                        job.results,
                        tuple(
                            sorted(
                                (path, value)
                                for path, value in grants.items()
                                if path != job.model
                            )
                        ),
                    )
                    self._compare_draft_reports(key, data, row, result)
            return result

    def build_steps(self, body: object) -> dict:
        """Start the build of all steps of a draft, whose Census step no check begins."""
        named = isinstance(body, dict) and "id" in body
        request = _body(
            body, _DRAFT if named else {"text"}, _AUXILIARY | {"row", "build_timeout"}
        )
        data = _source_bytes(request["text"])
        row = request.get("row", 0)
        _index(row)
        limit = _deadline(
            request.get("build_timeout", self._longest_build), self._longest_build
        )
        with self._changed:
            _check_cancelled(self._closing)
            project, folder = self._project, self._folder
        job, grants = self._draft_job(request, project, folder, None)
        inputs = grants if named else (job.model, *grants)

        def build(progress: str, stop: Event) -> None:
            options = {"row": row, "build_timeout": limit, "progress": progress}
            inspect(
                "build",
                data,
                job,
                inputs,
                {**options, "built": str(self._steps.built)},
                source=job.output,
                closing=self._closing,
                cancel=stop,
                # The build ends by its own limit, which names the step.
                seconds=int(limit) + 15,
                memory=CENSUS_MEMORY,
            )

        return self._steps.start(build, request.get("id"))

    def step_build(self, body: object) -> dict:
        _body(body, set())
        return self._steps.view()

    def cancel_step_build(self, body: object) -> dict:
        _body(body, set())
        return self._steps.cancel()

    def preview_changes(self, body: object) -> dict:
        """List what a draft changes in the model of its file, whose text is `before`."""
        if isinstance(body, dict):
            _source_bytes(body.get("before"))
        return self._inspect_draft(
            body, "changes", frozenset({"row"}), frozenset({"before"})
        )

    def preview_over_time(self, body: object, *, inspection: object = None) -> dict:
        """Say what a draft needs to follow a question over time.

        Without ``causes`` that is every failure of the question.
        """
        return self._time_question("over_time", body, inspection)

    def check_over_time(self, body: object, *, inspection: object = None) -> dict:
        """Let the simulator check that question while nobody asks for anything else."""
        return self._time_question(
            "check_over_time",
            body,
            inspection,
            background=True,
            seconds=_CHECK_SECONDS,
            counted=True,
        )

    @contextmanager
    def _counting(self, options: dict) -> Iterator[None]:
        """Show the count of a check for as long as it holds the reader."""
        with TemporaryDirectory(prefix="netlab-check-") as folder:
            self._checked = Path(folder, "checked")
            options["progress"] = str(self._checked)
            try:
                yield
            finally:
                self._checked = None

    def checked_over_time(self, body: object) -> dict:
        """How many failures the check that goes on has passed, and of how many."""
        _body(body, set())
        checked = runs = None  # No check goes on, or it has not begun to count.
        if (counted := self._checked) is not None:
            with suppress(FileNotFoundError):
                checked, runs = map(int, counted.read_text("ascii").split())
        return {"checked": checked, "runs": runs}

    def _time_question(
        self, operation: str, body: object, inspection: object, **limits: Any
    ) -> dict:
        if isinstance(body, dict):
            _text(body.get("question"))
            _text(body.get("name"))
            if "causes" in body:
                _items(body["causes"], MAX_CAUSES)
            if "record" in body:
                reference = _body(body["record"], {"id", "revision"})
                _text(reference["revision"], limit=128)
        return self._inspect_draft(
            body,
            operation,
            frozenset({"record", "causes"}),
            frozenset({"question", "name"}),
            inspection=inspection,
            **limits,
        )

    def preview_cable_routes(self, body: object, *, inspection: object = None) -> dict:
        """Suggest routes over the cables of a draft, or of a new model that has no file yet."""
        return self._read_draft(
            body, "preview_cable_routes", {"row", "upto"}, inspection, _ROUTE_ENDS
        )

    def _creation_entry(self, request: dict, kind: str) -> _Entry:
        name = _text(request["name"], limit=255)
        if self._single is not None or not simple_name(name):
            raise WorkspaceError("Choose a file name in an open project folder.")
        expected = request["new_model_prefix"]
        if not isinstance(expected, str):
            raise WorkspaceError("Expected a destination folder prefix.")
        if expected != self._new_model_prefix():
            raise WorkspaceError(
                "The destination folder changed. Return to the intended folder and try again.",
                code="conflict",
                status=409,
            )
        return _Entry((*self._folder, name), kind)

    def _write_project_file(
        self,
        project: ProjectFiles,
        entry: _Entry,
        data: bytes,
        revision: str | None,
        parent: tuple[int, int],
        *,
        key: str | None = None,
    ) -> dict:
        self._require_idle(writing=True)
        if self._project is not project:
            raise _unknown("file")
        if entry.relative in self._related:
            raise WorkspaceError("Open the project folder to save the model.")
        if entry in self._declared:
            raise WorkspaceError(
                "Declared inputs are read-only in a single-file project."
            )
        if entry not in self._entry_ids and len(self._entries) >= MAX_FILES:
            raise WorkspaceError("Too many files have been opened in this workspace.")
        try:
            current = ProjectFiles(project.path)
        except WorkspaceError as error:
            raise WorkspaceError(
                f"The project folder {project.path} is unavailable.",
                code="conflict",
                status=409,
            ) from error
        try:
            if current.identity != project.identity:
                raise WorkspaceError(
                    f"The project folder {project.path} changed.",
                    code="conflict",
                    status=409,
                )
        finally:
            current.close()
        project.save(entry.relative, data, revision, parent=parent)
        if entry == self._single:
            self._declared_dirty = True
        item = self._entry_view(entry, key=key)
        if revision is None and self._folder == entry.relative[:-1]:
            self._visible.append(item)
            self._visible.sort(
                key=lambda file: (file["kind"] != "folder", file["name"])
            )
        return item

    def import_list(self, body: object) -> dict:
        request = _body(body, {"text"}, {"format", "near_km"})
        options = {}
        if "format" in request:
            options["format"] = _text(request["format"])
        if "near_km" in request:
            options["near_km"] = request["near_km"]
        try:
            return inspect(
                "import_list",
                _source_bytes(request["text"]),
                options,
                closing=self._closing,
            )
        except WorkspaceError as error:
            if error.code == "too_large":
                message = (
                    "The link list is too long to display. "
                    "Split it into smaller lists or save it as a file."
                )
            elif error.code == "timeout":
                message = (
                    "The link list took too long to read. "
                    "Try a smaller list or save it as a file."
                )
            else:
                raise
            raise WorkspaceError(
                message, code=error.code, issues=error.issues, status=error.status
            ) from error

    def save(self, body: object) -> dict:
        """Write a text into its file, or into a new one, after a check that tells its errors.

        With ``check`` false the text is written as it is, and nothing waits for a build.
        """
        from netlab import ModelJob

        from ._editor_reply import require_editor_reply

        creating = isinstance(body, dict) and "name" in body
        request = _body(
            body,
            {"name", "text", "new_model_prefix"}
            if creating
            else {"id", "text", "revision"},
            {"check"} if creating else _AUXILIARY | {"check"},
        )
        check = request.get("check", True)
        if type(check) is not bool:
            raise WorkspaceError("The check field must be true or false.")
        text = request["text"]
        data = _source_bytes(text)
        if not check:
            return self._save_as_written(request, data)
        with self._changed:
            self._require_idle(writing=True)
            project = self._project
            if creating:
                entry = self._new_model(request)
                primary = project.path.joinpath(*entry.relative)
                job = ModelJob("preview", primary, primary)
                inputs = (primary,)
                revision = None
            else:
                entry = self._entry(request["id"], "model", "recipe")
                job, inputs, _ = self._editor_job(request, entry, project)
                revision = inputs[project.path.joinpath(*entry.relative)]
            name = str(project.path.joinpath(*entry.relative))
            parent = project.parent_identity(entry.relative)
        with self._changed:
            self._take_reader(_Inspection(None))
        try:
            self._close_run_reader()
            validation = None
            try:
                study = inspect(
                    "validate",
                    data,
                    job,
                    inputs,
                    self._draft_limits(),
                    source=Path(name),
                    closing=self._closing,
                    seconds=self._build_seconds + 5,
                )["study"]
            except WorkspaceError as error:
                if error.code != "invalid" or error.status != 400:
                    raise
                validation = dict(
                    message=error.message, code=error.code, issues=error.issues
                )
                study = False
            with self._changed:
                key = self._entry_ids.get(entry) or token_urlsafe()
                # A reopened file can classify a broken study differently. Allow
                # space for either boolean encoding in the source reply.
                view = {
                    **self._source_header(key, entry, digest(data)),
                    "text": text,
                    "study": False,
                }
                if validation is not None:
                    view["validation"] = validation
                require_editor_reply(view)
                view["study"] = study
                self._write_project_file(
                    project, entry, data, revision, parent, key=key
                )
                return view
        finally:
            self._release_reader()

    def _new_model(self, request: dict) -> _Entry:
        entry = self._creation_entry(request, "model")
        if file_kind(entry.relative[-1]) != "model":
            raise WorkspaceError("Choose a new model name in an open project folder.")
        return entry

    def _save_as_written(self, request: dict, data: bytes) -> dict:
        from ._editor_reply import require_editor_reply

        with self._changed:
            self._require_idle(writing=True)
            project = self._project
            revision = None
            if "name" in request:
                entry = self._new_model(request)
            else:
                entry = self._entry(request["id"], "model", "recipe")
                if any(request.get(role) for role in _AUXILIARY_ROLES):
                    # The text was checked with these files, so they must be the same.
                    _, inputs, _ = self._editor_job(request, entry, project)
                    revision = inputs[project.path.joinpath(*entry.relative)]
                else:
                    # A reader could be busy with a long check.
                    revision = digest(project.read(entry.relative, MAX_SOURCE))
                    if self._revision(entry.relative, revision) != request["revision"]:
                        raise WorkspaceError(
                            "The source changed. Reopen it before saving.",
                            code="conflict",
                            status=409,
                        )
            key = self._entry_ids.get(entry) or token_urlsafe()
            header = self._source_header(key, entry, digest(data))
            require_editor_reply({**header, "text": request["text"], "study": False})
            parent = project.parent_identity(entry.relative)
            self._write_project_file(project, entry, data, revision, parent, key=key)
            return header

    def _require_idle(
        self, *, writing: bool = False, changing_project: bool = False
    ) -> None:
        """Refuse while a run goes on. It reads its files up to its last row."""
        with self._progress:
            if self._closing.is_set():
                raise _busy()
            if self._job is not None and self._job.status not in _TERMINAL:
                if changing_project:
                    raise WorkspaceError(
                        "The run is still going in this project. Wait for it to finish "
                        "or stop it before opening another project.",
                        code="running",
                        status=409,
                    )
                if not writing:
                    raise _busy()
                raise WorkspaceError(
                    "A run still reads its files. Save when it has ended, or stop it.",
                    code="running",
                    status=409,
                )

    def _open_example(self, example: str) -> None:
        examples = _examples()
        if example not in examples.EXAMPLES:
            raise _unknown("example")
        with self._changed:
            self._require_idle(changing_project=True)
            self._take_reader(_Inspection(None))
        try:
            self._close_run_reader()
            with self._changed:
                self._require_idle(changing_project=True)
                try:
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
                    finally:
                        copy.close()
                except WorkspaceError as error:
                    raise _ExampleCopyError(
                        str(error),
                        code=error.code,
                        issues=error.issues,
                        status=error.status,
                    ) from error
                except (OSError, ValueError) as error:
                    raise _ExampleCopyError(str(error)) from error
                self._activate(directory)
                self._name = examples.EXAMPLES[example]
                authorized = self._input_paths(
                    [
                        (_Entry(path.relative_to(directory).parts, "model"), None)
                        for path in demo.inputs
                    ]
                )
                jobs = tuple(
                    replace(job, workers=1, timeout=self._solve_seconds)
                    for job in demo.jobs
                )
                source = (jobs[0].recipe or jobs[0].model) if len(jobs) == 1 else None
                self._launch(
                    jobs,
                    authorized,
                    demo.report,
                    self._build_seconds,
                    model=self._name,
                    source=source.relative_to(directory).as_posix()
                    if isinstance(source, Path)
                    else None,
                )
        finally:
            self._release_reader()

    def _build_limit(self, request: dict, census: bool) -> float:
        """The deadline of a run's builds. A map from Census data has all the time there is."""
        most = self._longest_build if census else self._build_seconds
        return _deadline(request.get("build_timeout", most), most)

    def _start_study(self, body: object) -> dict:
        """Run every row a study file declares, with the readings it selects."""
        from netlab import ModelJob

        request = _body(
            body,
            {"id", "revision"},
            _AUXILIARY | frozenset({"timeout", "build_timeout"}),
        )
        timeout = _solve_deadline(
            request.get("timeout", self._solve_seconds), self._solve_seconds
        )
        with self._changed:
            self._require_idle()
            entry = self._entry(request["id"], "model", "recipe")
            study, inputs, _ = self._editor_job(request, entry, self._project)
            try:
                declared = inspect(
                    "study_rows",
                    study,
                    inputs,
                    source=study.output,
                    closing=self._closing,
                )
            except WorkspaceError as error:
                if error.code == "timeout":
                    command = quote("./" + "/".join(entry.relative))
                    raise WorkspaceError(
                        f"Reading the study exceeded its {INSPECTION_SECONDS} s deadline. "
                        f"Run `netlab run {command}` from the project folder.",
                        code=error.code,
                        status=error.status,
                        issues=error.issues,
                    ) from error
                raise
            build_timeout = self._build_limit(request, declared["census"])
            rows = declared["rows"]
            if rows is None:
                raise WorkspaceError("This file declares no study or recipe.")
            study = replace(study, workers=1, timeout=timeout)
            jobs = tuple(
                ModelJob(
                    row["name"],
                    study.model,
                    study.output,
                    coordinates=row["coordinates"],
                )
                for row in rows
            )
            result = self._launch(
                jobs,
                inputs,
                declared["report"],
                build_timeout,
                study=study,
                model="/".join(entry.relative),
                census=declared["census"],
            )
        return result

    def _start_model(self, body: object) -> dict:
        """Publish one run from the authorized revision of an ordinary model."""
        request = _body(
            body,
            {"id", "revision"},
            _AUXILIARY | {"questions", "settings", "timeout", "build_timeout"},
        )
        timeout = _deadline(
            request.get("timeout", self._solve_seconds), self._solve_seconds
        )
        names = tuple(
            _text(question) for question in _items(request.get("questions", []), 128)
        )
        views = import_module("netlab.views")
        settings = _row_settings(request.get("settings", {}), views)
        with self._changed:
            self._require_idle()
            project = self._project
            entry = self._entry(request["id"], "model", "recipe")
            source, inputs, _ = self._editor_job(request, entry, project)
            primary = source.output
            artifact = self._artifact(project, entry.relative)
            checked = inspect("model_source", artifact, closing=self._closing)
            self._check_artifact(project, artifact)
            if checked["sha256"] != inputs[primary]:
                raise WorkspaceError(
                    "The source changed. Reopen it before continuing.",
                    code="conflict",
                    status=409,
                )
            if checked["study"]:
                raise WorkspaceError("Use the study run for this file.")
            build_timeout = self._build_limit(request, checked["census"])
            recipe = entry.kind == "recipe"
            job = replace(
                source,
                row=primary.stem,
                model={} if recipe else primary,
                names=names,
                workers=1,
                timeout=timeout,
                recipe=primary if recipe else (),
                **settings,
            )
            result = self._launch(
                (job,),
                inputs,
                None,
                build_timeout,
                model="/".join(entry.relative),
                census=checked["census"],
            )
        return result

    def start(self, body: object) -> dict:
        if isinstance(body, dict) and "model" in body:
            return self._start_model(_body(body, {"model"})["model"])
        return self._start_study(_body(body, {"study"})["study"])

    def _launch(
        self,
        jobs: tuple,
        inputs: dict[Path, str],
        report: dict | None,
        build_timeout: float,
        study: ModelJob | None = None,
        *,
        model: str | None = None,
        source: str | None = None,
        census: bool = False,
    ) -> dict:
        from netlab.views import screen_report

        if not jobs:
            raise WorkspaceError("Choose at least one source to run.")
        count = min(self._rows_at_once, len(jobs))
        available = study_memory_budget()
        if self._row_memory is None:
            # Leave half of the available memory for readers and other work.
            share = ((available or 0) // (2 * count * MIB)) * MIB
            row_memory = max(CENSUS_MEMORY if census else PROCESS_MEMORY, share)
        else:
            row_memory = self._row_memory
            if available is not None and row_memory * count > available:
                total = (
                    f" ({memory_label(row_memory * count)} total)" if count > 1 else ""
                )
                raise WorkspaceError(
                    f"The run needs {memory_label(row_memory)} per row{total}. "
                    "Free memory or lower --row-memory-mib.",
                    code="too_large",
                    status=413,
                )
        folder_name = f"results-{token_hex(8)}"
        location = self._project.path / folder_name
        pending = tuple(
            replace(item, output=location / f"{index}.run.json")
            for index, item in enumerate(jobs, 1)
        )
        view = _Job(
            {
                j.row: {
                    "id": f"{folder_name}/{j.output.name}",
                    "name": j.row,
                    "coordinates": dict(j.coordinates),
                    "stage": None,
                    "state": "pending",
                    "status": None,
                }
                for j in pending
            },
            str(location),
            model,
            source=source,
            screen_report=screen_report(
                report or {}, coordinates={job.row: job.coordinates for job in jobs}
            ),
        )
        snapshot = view.snapshot()
        require_editor_reply(snapshot)
        folder = self._project.create_directory(folder_name)
        try:
            if self._single is None:
                self._list(self._folder)
        except BaseException:
            folder.close()
            raise
        # Retain one grant per launched batch. A published row keeps its file
        # handle after subsequent launches clear the rows of the current job.
        self._result_folders[folder_name] = _ResultFolder(
            folder.identity, bytearray(len(pending))
        )
        self._rows.clear()
        if self._screen_current is not None:
            self._screen_previous = replace(self._screen_current, running=False)
            self._screen_current = None
        self._screen_plan = None
        self._screen_opened = False
        with self._progress:
            self._job = view
        thread = Thread(
            target=self._run,
            args=(
                view,
                pending,
                inputs,
                # Each row of a study resolves the report of its own file.
                report if study is None else None,
                build_timeout,
                folder,
                study,
                row_memory,
            ),
            daemon=True,
        )
        self.row_memory_bytes = row_memory
        try:
            thread.start()
        except RuntimeError as error:
            folder.close()
            with self._progress:
                view.status = "failed"
                view.reason = f"The local batch could not start: {error}"
                view.ended = monotonic()
                view.revision += 1
                self._progress.notify_all()
            self._thread = None
            return view.snapshot()
        else:
            self._thread = thread
        return snapshot

    def _run(
        self,
        job: _Job,
        jobs: tuple,
        inputs: dict[Path, str],
        report: dict | None,
        build_timeout: float,
        folder: ProjectFiles,
        study: ModelJob | None,
        row_memory: int,
    ) -> None:
        from netlab.views import screen_report

        status, reason = "failed", "The local batch stopped before completion."
        try:
            output_parent = folder.identity
            outputs = {item.row: item.output.name for item in jobs}
            with run_batch(
                jobs,
                inputs,
                report,
                build_timeout,
                plan_path=folder.path / "plan.json",
                output_parent=output_parent,
                study=study,
                cancel=job.stop,
                rows_at_once=self._rows_at_once,
                row_memory=row_memory,
            ) as updates:
                for kind, data in updates:
                    if kind == "event":
                        self._job_event(
                            job, outputs, folder.path.name, output_parent, *data
                        )
                    elif kind == "report":
                        with self._changed:
                            job.screen_report = screen_report(
                                data, coordinates=job.screen_report["coordinates"]
                            )
                    elif kind == "plan":
                        self._read_published_plan(
                            job, folder.path.name, output_parent, data
                        )
                    else:
                        status, reason = kind, data
        except (ValueError, OSError) as error:
            status, reason = "failed", str(error)
        except Exception:
            status, reason = "failed", "The local batch could not be completed."
        finally:
            folder.close()
            with self._changed, self._progress:
                job.status, job.reason = status, reason
                job.ended = monotonic()
                job.revision += 1
                if status == "cancelled":
                    # The worker may stop before all its row events reach the workspace.
                    for name, row in job.rows.items():
                        if row["state"] not in {"published", "cancelled"}:
                            row.update(stage=None, state="cancelled", status=None)
                            job.row_changed(name)
                self._progress.notify_all()
            with self._changed:
                self._dispatch_screen_rows()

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
        content_sha256: str | None,
        revision: str | None,
    ) -> None:
        published = None
        if state == "published":
            assert status is not None and content_sha256 is not None
            assert revision is not None
            path = (folder, outputs[name])
            published = _Row(
                path,
                name,
                status,
                content_sha256,
                revision,
                parent,
                coordinates=job.rows[name]["coordinates"],
            )
        with self._changed, self._progress:
            row = job.rows[name]
            row.update(stage=stage, state=state, status=status)
            if published is not None:
                number = int(outputs[name].removesuffix(".run.json"))
                self._result_folders[folder].published[number - 1] = 1
                self._rows[row["id"]] = published
                row["record"] = {
                    "name": published.path[-1],
                    "path": "/".join(published.path),
                    "content_sha256": published.content_sha256,
                }
            job.revision += 1
            job.row_changed(name)
            self._progress.notify_all()

    def _read_published_plan(
        self, job: _Job, folder: str, parent: tuple[int, int], sha256: str
    ) -> None:
        path = (folder, "plan.json")
        with self._changed:
            project = self._project
            artifact = self._artifact(project, path)
        changed = WorkspaceError(
            "The published plan changed before it could be retained."
        )
        if artifact.parent != parent:
            raise changed
        result = inspect(
            "plan", artifact, closing=self._closing, readers=self._screen_readers
        )
        if result["revision"] != sha256:
            raise changed
        with self._changed:
            self._check_artifact(project, artifact)
            # The plan names the questions of the metrics and the coordinates of the
            # rows. Its folder is no title for a study that was run from its source.
            report = result["screen"]["report"]
            job.screen_report = {k: v for k, v in report.items() if k != "title"}
            job.plan_sha256 = sha256
            job.plan_receipts = {
                name: receipt for name, _, receipt, _ in result["screen"]["records"]
            }

    def _artifact(
        self,
        project: ProjectFiles,
        path: Relative,
        *,
        related: bool = True,
        parent: tuple[int, int] | None = None,
    ) -> Artifact:
        artifact = None
        try:
            artifact = project.artifact(path)
            if parent is not None and artifact.parent != parent:
                raise _unknown("file")
            if related and (grant := self._related.get(path)) is not None:
                origin, checked = grant
                if artifact != checked or project.artifact(origin.relative) != origin:
                    raise WorkspaceError(
                        "The records changed after this link was made.",
                        code="record_changed",
                        status=409,
                    )
            return artifact
        except WorkspaceError as error:
            updated = error.for_file(project.path.joinpath(*path))
            if updated is error:
                raise
            raise updated from error
        finally:
            for key in tuple(self._run_sessions):
                if key[0] is project and key[1].relative == path and key[1] != artifact:
                    self._close_run_reader(key)

    def _check_artifact(
        self, project: ProjectFiles, artifact: Artifact, *, run: bool = False
    ) -> None:
        if project is not self._project or self._closing.is_set():
            raise _unknown("project")
        try:
            artifact.check()
        except WorkspaceError as error:
            if run and error.code == "conflict":
                raise _changed_run().for_file(artifact.path) from error
            updated = error.for_file(artifact.path)
            if updated is error:
                raise
            raise updated from error

    def job_snapshot(
        self,
        id: str,
        *,
        after: int | None = None,
        timeout: float = 0,
        changes: bool = False,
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
            return job.snapshot(changed_after=after if changes else None)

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
            if self._screen_trim_timer is not None:
                self._screen_trim_timer.cancel()
                self._screen_trim_timer = None
            self._screen_row_queue.clear()
            self._reader_changed.notify_all()
            if self._inspection is not None:
                self._inspection.stop.set()
            if self._job is not None:
                self._job.stop.set()
            self._progress.notify_all()
        self._steps.close()
        self._screen_networks.close()
        self._screen_readers.close()
        if self._thread is not None:
            self._thread.join()
        self._screen_row_readers.close()
        self._screen_row_workers.shutdown(cancel_futures=True)
        self._screen_population_workers.shutdown(cancel_futures=True)
        self._screen_models.cleanup()
        with self._reader:
            self._close_run_reader()
            if project := getattr(self, "_project", None):
                project.close()


def open_workspace(
    project: Path | None,
    *,
    solve_seconds: int = SOLVE_SECONDS,
    build_seconds: int | None = None,
    rows_at_once: int = 1,
    row_memory_mib: int | None = None,
) -> Workspace:
    workspace = Workspace(
        solve_seconds=solve_seconds,
        build_seconds=build_seconds,
        rows_at_once=rows_at_once,
        row_memory_mib=row_memory_mib,
    )
    try:
        if project is None:
            try:
                workspace._open_example("shared")
            except _ExampleCopyError:
                workspace._activate(Path.cwd())
                workspace._startup_notice = (
                    "Could not copy the Shared duct example to ~/NetLab Examples. "
                    "The current folder is open."
                )
        else:
            workspace._activate(project)
            if workspace._single is not None and workspace._single.kind in (
                "run",
                "plan",
            ):
                workspace.open_file({"id": workspace._entry_ids[workspace._single]})
        return workspace
    except BaseException:
        workspace.close()
        raise
