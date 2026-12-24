"""Screen readings of checked run records, kept for the user between commands."""

from __future__ import annotations

import json
import os
import re
import stat
import sys
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from functools import cache
from hashlib import file_digest, sha256
from importlib.resources import files
from pathlib import Path
from secrets import token_hex
from typing import Any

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
        root = Path(str(files(package)))
        for path in sorted(root.rglob("*")):
            if "__pycache__" not in path.parts and path.is_file():
                data = path.read_bytes()
                name = path.relative_to(root).as_posix()
                state.update(f"\n{name} {len(data)}\n".encode())
                state.update(data)
    return state.hexdigest()


def _entry(kind: str, file_sha256: str, report: Mapping[str, Any] | None = None) -> str:
    settings = json.dumps(report or {}, sort_keys=True)
    key = json.dumps([kind, file_sha256, settings, _code()])
    return f"screen-summary-{sha256(key.encode()).hexdigest()}.json"


def _encode(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode("utf-8", "backslashreplace")


def _read(name: str, file_sha256: str, receipt: str | None) -> dict | None:
    try:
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


def _write(name: str, entry: Mapping[str, Any]) -> None:
    payload = _encode(entry)
    header = json.dumps([name, sha256(payload).hexdigest()]).encode()
    if len(header) + 1 + len(payload) > _LIMIT:
        return
    # A failed write only means that the record is read again.
    with suppress(OSError, RuntimeError), _folder(create=True) as folder:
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
    summary = _read(_entry("summary", file_sha256, report), file_sha256, receipt)
    if (
        summary is not None
        and isinstance(summary.get("row"), str)
        and isinstance(summary.get("observations"), list)
    ):
        return summary
    return None


def write_summary(
    file_sha256: str, report: Mapping[str, Any], summary: Mapping[str, Any]
) -> None:
    """Store the summary of a record that was read and checked in full."""
    entry = {**summary, "_file_sha256": file_sha256}
    _write(_entry("summary", file_sha256, report), entry)


def read_part(part: str, file_sha256: str, receipt: str) -> dict | None:
    """Return a stored part of a record file: its ``composition`` or its ``loads``."""
    entry = _read(_entry(part, file_sha256), file_sha256, receipt)
    if entry is not None and isinstance(entry.get(part), dict):
        return entry[part]
    return None


def write_part(
    part: str, file_sha256: str, receipt: str, value: Mapping[str, Any]
) -> None:
    """Store a part of a record that was read and checked in full."""
    entry = {"_file_sha256": file_sha256, "revision": receipt, part: value}
    _write(_entry(part, file_sha256), entry)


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


def _file(path: Path) -> tuple[str, tuple[int, ...]] | None:
    """Hash a regular file. A pipe can be read only once, so it is not hashed."""
    try:
        if not path.is_file():
            return None
        with path.open("rb") as file:
            digest = file_digest(file, "sha256").hexdigest()
            info = os.fstat(file.fileno())
    except OSError:
        return None  # Reading the record names the reason.
    return digest, (
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )


def _stored_summary(path: Path, report: Mapping[str, Any]) -> dict | None:
    file = _file(path)
    return None if file is None else read_summary(file[0], report)


def _summary(path: Path, report: Mapping[str, Any]) -> dict:
    """Summarize a record. Unless its summary is stored, read and check it in full."""
    from ._screen_loads import recorded_loads
    from .run_record import read_run
    from .views import screen_summary

    file = _file(path)
    if file is not None and (stored := read_summary(file[0], report)) is not None:
        return stored
    run = read_run(path)
    summary = screen_summary(run, report=report)
    if file is not None and _file(path) == file:
        summary["_file_sha256"] = file[0]
        write_summary(file[0], report, summary)
        write_part("loads", file[0], summary["revision"], recorded_loads(run))
    # A first answer goes through the same text as a repeated one.
    return json.loads(_encode(summary))


def _stored_part(path: Path, part: str, summary: Mapping[str, Any]) -> dict | None:
    file = _file(path)
    if file is None or file[0] != summary.get("_file_sha256"):
        return None
    return read_part(part, file[0], summary["revision"])


def _part(path: Path, part: str, summary: Mapping[str, Any]) -> dict:
    """Read a part of a summarized record: failure populations or link loads."""
    from ._screen_loads import recorded_loads
    from .run_record import read_run
    from .views import ScreenConflict, failure_population_view

    stored = _stored_part(path, part, summary)
    if stored is not None:
        return stored
    file, run = _file(path), read_run(path)
    if run.content_sha256 != summary["revision"]:
        raise ScreenConflict("The selected record changed")
    value = (
        recorded_loads(run)
        if part == "loads"
        else failure_population_view(run, summary)
    )
    if file is not None and _file(path) == file:
        write_part(part, file[0], summary["revision"], value)
    return json.loads(_encode(value))


def _each(
    stored: Callable[..., dict | None],
    read: Callable[..., dict],
    tasks: Sequence[tuple[Any, ...]],
    processes: int,
) -> Iterator[dict]:
    """Yield results in order. Extra processes read only what is not stored."""
    if processes == 1:
        for task in tasks:
            yield read(*task)
        return
    found = [stored(*task) for task in tasks]
    missing = found.count(None)
    if not missing:
        yield from filter(None, found)
        return

    from pebble import ProcessExpired

    from .tasks import TaskQueue

    with TaskQueue(min(processes, missing)) as queue:
        futures = [
            queue.submit(read, *task) if result is None else None
            for task, result in zip(tasks, found, strict=True)
        ]
        for (path, *_), result, future in zip(tasks, found, futures, strict=True):
            if future is not None:
                try:
                    result = future.result()
                except ProcessExpired as error:
                    raise ValueError(f"{path}: reading worker died: {error}") from error
            assert result is not None
            yield result


def record_summaries(
    paths: Sequence[Path], report: Mapping[str, Any], *, processes: int = 1
) -> Iterator[dict]:
    """Summarize records in order for ``ScreenStudy.from_summaries``."""
    tasks = [(path, report) for path in paths]
    return _each(_stored_summary, _summary, tasks, processes)


def record_parts(
    part: str, rows: Mapping[str, tuple[Path, Mapping[str, Any]]], *, processes: int = 1
) -> dict[str, dict]:
    """Read one part of several records, given by revision with their summaries."""
    tasks = [(path, part, summary) for path, summary in rows.values()]
    found = _each(_stored_part, _part, tasks, processes)
    return dict(zip(rows, found, strict=True))
