"""Screen readings of checked run records, kept for the user between commands."""

from __future__ import annotations

import gc
import json
import os
import re
import stat
import sys
import time
from base64 import b64decode, b64encode
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from functools import cache
from hashlib import sha256
from importlib.util import find_spec
from io import BytesIO
from pathlib import Path
from secrets import token_hex
from typing import TYPE_CHECKING, Any, BinaryIO
from zlib import compress, decompress

if TYPE_CHECKING:
    from netlab_model import Model

    from .results import Run

_LIMIT = 64 * 1024 * 1024
_MAX_AGE = 30 * 24 * 60 * 60
_NAME = re.compile(r"screen-summary-[0-9a-f]{64}\.json(\.[0-9a-f]{16})?")


def _cache_root() -> Path:
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "netlab"
    configured = Path(os.environ.get("XDG_CACHE_HOME", ""))
    root = configured if configured.is_absolute() else Path.home() / ".cache"
    return root / "netlab"


@contextmanager
def _folder(*, create: bool = False) -> Iterator[int]:
    directory = _cache_root() / "screen-summaries"
    if create:
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        info = os.fstat(fd)
        if info.st_uid != os.getuid() or info.st_mode & 0o022:
            raise PermissionError("The screen cache is not private to this user")
        yield fd
    finally:
        os.close(fd)


def _require_owned(info: os.stat_result) -> None:
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_uid != os.getuid()
        or info.st_nlink != 1
    ):
        raise PermissionError("The screen cache entry is not an owned regular file")


@cache
def _code() -> str:
    """Identify by content the code that reads and summarizes a record.

    A version alone would keep the readings of a source checkout after an edit.
    """
    import numpy
    import yaml

    state = sha256(f"{sys.version} {numpy.__version__} {yaml.__version__}".encode())
    for package in ("netlab", "netlab_model"):
        # A stored answer needs no import of the model package, only its files.
        spec = find_spec(package)
        assert spec is not None and spec.origin is not None
        root = Path(spec.origin).parent
        for path in sorted(root.rglob("*")):
            if "__pycache__" not in path.parts and path.is_file():
                data = path.read_bytes()
                name = path.relative_to(root).as_posix()
                state.update(f"\n{name} {len(data)}\n".encode())
                state.update(data)
    return state.hexdigest()


def _entry(part: str, file_sha256: str, report: Mapping[str, Any] | None) -> str:
    settings = json.dumps(report or {}, sort_keys=True)
    key = json.dumps([part, file_sha256, settings, _code()])
    return f"screen-summary-{sha256(key.encode()).hexdigest()}.json"


def _encode(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode("utf-8", "backslashreplace")


def _read(
    part: str,
    file_sha256: str,
    receipt: str | None,
    report: Mapping[str, Any] | None = None,
) -> dict | None:
    """Return a sound entry. Any doubt or failure means that there is none."""
    try:
        name = _entry(part, file_sha256, report)
        with _folder() as folder:
            flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
            with os.fdopen(os.open(name, flags, dir_fd=folder), "rb") as file:
                info = os.fstat(file.fileno())
                _require_owned(info)
                if info.st_size > _LIMIT:
                    return None
                header, payload = file.read().split(b"\n", 1)
            if json.loads(header) != [name, sha256(payload).hexdigest()]:
                return None
            entry = json.loads(payload)
            if entry["_file_sha256"] != file_sha256 or (
                receipt is not None and receipt != entry["revision"]
            ):
                return None
            with suppress(OSError):
                os.utime(name, dir_fd=folder, follow_symlinks=False)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        return None
    return entry


def _write(
    part: str,
    file_sha256: str,
    value: Mapping[str, Any],
    report: Mapping[str, Any] | None = None,
) -> None:
    # A failed write only means that the record is read again.
    with suppress(OSError, RuntimeError):
        name = _entry(part, file_sha256, report)
        payload = _encode({**value, "_file_sha256": file_sha256})
        header = json.dumps([name, sha256(payload).hexdigest()]).encode()
        if len(header) + 1 + len(payload) > _LIMIT:
            return
        with _folder(create=True) as folder:
            draft = f"{name}.{token_hex(8)}"
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
            fd = os.open(draft, flags, 0o600, dir_fd=folder)
            try:
                with os.fdopen(fd, "wb") as file:
                    file.write(header + b"\n" + payload)
                os.replace(draft, name, src_dir_fd=folder, dst_dir_fd=folder)
            except BaseException:
                os.unlink(draft, dir_fd=folder)
                raise


def read_summary(
    file_sha256: str, report: Mapping[str, Any], receipt: str | None = None
) -> dict | None:
    """Return the stored summary of a record file with these exact bytes."""
    from ._screen_data import complete_summary

    summary = _read("summary", file_sha256, receipt, report)
    return summary if summary is not None and complete_summary(summary) else None


def write_summary(
    file_sha256: str, report: Mapping[str, Any], summary: Mapping[str, Any]
) -> None:
    """Store the summary of a record that was read and checked in full."""
    _write("summary", file_sha256, summary, report)


def read_part(
    part: str,
    file_sha256: str,
    receipt: str | None,
    request: Mapping[str, Any] | None = None,
) -> dict | None:
    """Return a stored part of a record file, such as its ``composition`` or ``loads``.

    ``request`` has the options that the part was read with.
    """
    entry = _read(part, file_sha256, receipt, request)
    if entry is not None and isinstance(entry.get(part), dict):
        return entry[part]
    return None


def write_part(
    part: str,
    file_sha256: str,
    receipt: str,
    value: Mapping[str, Any],
    request: Mapping[str, Any] | None = None,
) -> None:
    """Store a part of a record that was read and checked in full."""
    _write(part, file_sha256, {"revision": receipt, part: value}, request)


def cache_link_loads(run: Run, file_sha256: str, receipt: str) -> dict:
    """Build and store a link load snapshot from this checked record."""
    from ._screen_loads import link_load_snapshot

    result = link_load_snapshot(run)
    write_part("loads", file_sha256, receipt, result)
    return result


# Study compares what is asked of a network apart from the network itself.
_QUESTION_KINDS = {"questions", "failures", "maintenance", "campaigns", "health"}


def network_facts(model: Model) -> dict:
    """The facts of a model that Study compares, as JSON: a model is built once for all its pairs."""
    from netlab_model import model_facts

    facts = {
        kind: {
            address: {
                name: {key: _fact(one) for key, one in value.items()}
                if name == "attrs" and isinstance(value, Mapping)
                else _fact(value)
                for name, value in row.items()
            }
            for address, row in rows.items()
        }
        for kind, rows in model_facts(model).items()
        if kind not in _QUESTION_KINDS
    }
    links = model.links
    return {
        "facts": facts,
        "links": {
            links.identity(row): name for row, name in enumerate(links.addresses)
        },
    }


def _fact(value: Any) -> str | None:
    """One text for each value that a model distinguishes: 0.5 and 1/2 are one, 1 and true are two."""
    from netlab_model import fraction_text, model_number

    if value is None:
        return None
    if isinstance(value, (bool, str)):
        return json.dumps(value)
    if isinstance(value, Mapping):
        items = sorted(
            (_fact(key) or "null", _fact(one) or "null") for key, one in value.items()
        )
        return "{" + ",".join(f"{key}:{one}" for key, one in items) + "}"
    if isinstance(value, Sequence):
        return "[" + ",".join(_fact(one) or "null" for one in value) + "]"
    return fraction_text(model_number(value))


def read_network(digest: str, staging: Path) -> dict | None:
    """Return the network of a checked model, kept for the comparisons of a study.

    A file that another model or other code wrote, or a damaged one, is no network.
    """
    with suppress(OSError):
        network = _unpack_network(digest, (staging / digest).read_bytes())
        if network is not None:
            return network
    kept = read_part("network", digest, digest)
    if kept is None:
        return None
    return _unpack_network(digest, b64decode(kept["packed"]))


# What the page of a record asks for when it opens. Another request is another entry.
FIRST_PAGE = {"view": "failures", "limit": 40, "open_run": True}


def keep_run(run: Run, file_sha256: str, report: Mapping[str, Any]) -> None:
    """Store what Study and the first page of a record show, where it was solved and checked.

    ``report`` has the settings of the plan, and is empty for a row without a study.
    """
    from ._screen_study import screen_report
    from .views import RunExplorer, record_header, screen_summary

    settings = screen_report(report)
    with record_allocations():
        receipt = run.content_sha256
        assert receipt is not None
        write_part("header", file_sha256, receipt, record_header(run))
        page = {name: value for name, value in FIRST_PAGE.items() if name != "view"}
        shown = RunExplorer(run).failures(**page)
        write_part("failures", file_sha256, receipt, shown, FIRST_PAGE)
        summary = screen_summary(run, report=settings)
        write_summary(file_sha256, settings, summary)
        digest, model = summary.get("model_digest"), run.model
        if digest is None or model is None:
            return
        if read_part("network", digest, digest) is None:
            _keep_network(digest, _pack_network(digest, network_facts(model)))


def write_network(digest: str, staging: Path, value: Mapping[str, Any]) -> None:
    """Keep the network of a checked model for this server, and for later ones."""
    packed = _pack_network(digest, value)
    draft = staging / token_hex(16)
    try:
        with draft.open("xb") as file:
            file.write(packed)
        draft.replace(staging / digest)
    finally:
        draft.unlink(missing_ok=True)
    _keep_network(digest, packed)


def _pack_network(digest: str, value: Mapping[str, Any]) -> bytes:
    body = compress(_encode(value), level=1)
    return _network_header(digest, body) + b"\n" + body


def _keep_network(digest: str, packed: bytes) -> None:
    entry = {"packed": b64encode(packed).decode("ascii")}
    write_part("network", digest, digest, entry)


def _network_header(digest: str, body: bytes) -> bytes:
    """What a stored network has to match: its model, the code that wrote it and its bytes."""
    return json.dumps([digest, _code(), sha256(body).hexdigest()]).encode()


def _unpack_network(digest: str, packed: bytes) -> dict | None:
    header, _, body = packed.partition(b"\n")
    if header != _network_header(digest, body):
        return None
    return json.loads(decompress(body))


def prune_summaries() -> None:
    """Remove the entries that nobody has read for 30 days."""
    cutoff = time.time() - _MAX_AGE
    with suppress(OSError, RuntimeError), _folder() as folder:
        for name in os.listdir(folder):
            if _NAME.fullmatch(name):
                with suppress(OSError):
                    info = os.stat(name, dir_fd=folder, follow_symlinks=False)
                    _require_owned(info)
                    if info.st_mtime < cutoff:
                        os.unlink(name, dir_fd=folder)


# Records by path


@contextmanager
def record_allocations() -> Iterator[None]:
    """Avoid rescanning a checked record while its objects are still in use."""
    thresholds = gc.get_threshold()
    gc.set_threshold(100_000, 50, 100)
    try:
        yield
    finally:
        gc.set_threshold(*thresholds)


def read_copy(path: Path, data: BinaryIO) -> Run:
    """Read and check an open copy of a record in full, and close it."""
    from .run_record import _read_checked

    with record_allocations():
        return _read_checked(path, data)


def _checked(
    path: Path,
    make: Callable[[Run, str], dict],
    stored: Callable[[str], dict | None] | None = None,
) -> dict:
    """Read and check a record in full, and make an entry for the hash of its bytes.

    The file is read once. Its name can lead to another file a moment later, so
    the hash of an entry has to belong to the very bytes that were checked.
    """
    with record_allocations():
        with BytesIO(path.read_bytes()) as data:
            file_sha256 = sha256(data.getbuffer()).hexdigest()
            cached = None if stored is None else stored(file_sha256)
            if cached is not None:
                return cached
            run = read_copy(path, data)
        # A first answer goes through the same text as a repeated one.
        return json.loads(_encode(make(run, file_sha256)))


def _summary(path: Path, report: Mapping[str, Any]) -> dict:
    from .views import screen_summary

    def make(run: Run, file_sha256: str) -> dict:
        summary = screen_summary(run, report=report)
        write_summary(file_sha256, report, summary)
        return summary

    return _checked(path, make, lambda digest: read_summary(digest, report))


def _part(path: Path, part: str, summary: Mapping[str, Any]) -> dict:
    """Read a part of a summarized record: failure populations or link loads."""
    from .views import ScreenConflict, failure_population_view

    revision = summary["revision"]

    def make(run: Run, file_sha256: str) -> dict:
        if run.content_sha256 != revision:
            raise ScreenConflict("The selected record changed")
        if part == "loads":
            return cache_link_loads(run, file_sha256, revision)
        value = failure_population_view(run, summary)
        write_part(part, file_sha256, revision, value)
        return value

    return _checked(path, make, lambda digest: read_part(part, digest, revision))


def _each(
    read: Callable[..., dict],
    stored: Callable[..., dict | None],
    tasks: Sequence[tuple[Any, ...]],
    processes: int,
) -> Iterator[dict]:
    """Yield results in order and check each file's bytes on one worker.

    Workers start only for two or more files that have no entry yet. A file that
    cannot be read counts as one of them, so its error comes in its turn.
    """
    found: list[dict | None] = [None] * len(tasks)
    if processes > 1:
        for index, (path, *rest) in enumerate(tasks):
            with suppress(OSError):
                found[index] = stored(sha256(path.read_bytes()).hexdigest(), *rest)
    missing = [task for task, value in zip(tasks, found, strict=True) if value is None]
    if processes == 1 or len(missing) < 2:
        for task, value in zip(tasks, found, strict=True):
            yield read(*task) if value is None else value
        return

    from pebble import ProcessExpired

    from .tasks import TaskQueue

    with TaskQueue(min(processes, len(missing))) as queue:
        futures = iter([queue.submit(read, *task) for task in missing])
        for (path, *_), value in zip(tasks, found, strict=True):
            if value is not None:
                yield value
                continue
            future = next(futures)
            try:
                yield future.result()
            except ProcessExpired as error:
                raise ValueError(f"{path}: reading worker died: {error}") from error


def record_summaries(
    paths: Sequence[Path], report: Mapping[str, Any], *, processes: int = 1
) -> Iterator[dict]:
    """Summarize records in order for ``ScreenStudy.from_summaries``."""
    tasks = [(path, report) for path in paths]
    return _each(_summary, read_summary, tasks, processes)


def record_parts(
    part: str, rows: Mapping[str, tuple[Path, Mapping[str, Any]]], *, processes: int = 1
) -> dict[str, dict]:
    """Read one part of several records, given by revision with their summaries."""
    tasks = [(path, part, summary) for path, summary in rows.values()]

    def stored(file_sha256: str, part: str, summary: Mapping[str, Any]) -> dict | None:
        return read_part(part, file_sha256, summary["revision"])

    found = _each(_part, stored, tasks, processes)
    return dict(zip(rows, found, strict=True))
