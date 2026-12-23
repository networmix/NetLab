"""Reusable, per-user screen readings for checked run records."""

from __future__ import annotations

import json
import os
import re
import stat
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

from ._project_files import ProjectFiles, _directory_flags, digest
from .errors import WorkspaceError

_FORMAT = "netlab-screen-summary/6"
_LIMIT = 64 * 1024 * 1024
_MAX_AGE = 30 * 24 * 60 * 60
_NAME = re.compile(r"screen-summary-[0-9a-f]{64}\.json")


def _cache_root() -> Path:
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "netlab"
    configured = Path(os.environ.get("XDG_CACHE_HOME", ""))
    root = configured if configured.is_absolute() else Path.home() / ".cache"
    return root / "netlab"


@contextmanager
def _entries(*, create: bool = False) -> Iterator[tuple[ProjectFiles, int]]:
    directory = _cache_root() / "screen-summaries"
    if create:
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(directory, _directory_flags())
    try:
        info = os.fstat(fd)
        if info.st_uid != os.getuid() or info.st_mode & 0o022:
            raise PermissionError("The screen cache is not private to this user")
        files = ProjectFiles(directory, directory=fd)
        try:
            yield files, fd
        finally:
            files.close()
    finally:
        os.close(fd)


def _entry(file_sha256: str, settings: str) -> str:
    from netlab import __version__

    key = digest(json.dumps([_FORMAT, file_sha256, settings, __version__]).encode())
    return f"screen-summary-{key}.json"


def _owned_file(fd: int, name: str) -> os.stat_result:
    info = os.stat(name, dir_fd=fd, follow_symlinks=False)
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_uid != os.getuid()
        or info.st_nlink != 1
    ):
        raise PermissionError("The screen cache entry is not an owned regular file")
    return info


def read_summary(file_sha256: str, settings: str, receipt: str | None) -> dict | None:
    name = _entry(file_sha256, settings)
    try:
        with _entries() as (files, fd):
            _owned_file(fd, name)
            header, payload = files.read((name,), _LIMIT).split(b"\n", 1)
            if json.loads(header) != [name, digest(payload)]:
                return None
            summary = json.loads(payload)
            if (
                summary["_file_sha256"] != file_sha256
                or (receipt is not None and receipt != summary["revision"])
                or not isinstance(summary["row"], str)
                or not isinstance(summary["observations"], list)
            ):
                return None
            with suppress(OSError):
                os.utime(name, dir_fd=fd, follow_symlinks=False)
    except (OSError, WorkspaceError, ValueError, KeyError, TypeError, RuntimeError):
        return None
    return summary


def write_summary(file_sha256: str, settings: str, payload: bytes) -> None:
    name = _entry(file_sha256, settings)
    header = json.dumps([name, digest(payload)]).encode()
    data = header + b"\n" + payload
    if len(data) > _LIMIT:
        return
    try:
        with _entries(create=True) as (files, fd):
            try:
                _owned_file(fd, name)
                previous = files.read((name,), _LIMIT)
            except FileNotFoundError:
                previous = None
            if previous != data:
                files.save(
                    (name,),
                    data,
                    digest(previous) if previous is not None else None,
                    parent=files.identity,
                    existing_limit=_LIMIT,
                )
    except (OSError, WorkspaceError, RuntimeError):
        # Cache availability never determines whether an answer can be read.
        return


def prune_summaries() -> None:
    cutoff = time.time() - _MAX_AGE
    with suppress(OSError, WorkspaceError, RuntimeError):
        with _entries() as (_, fd):
            for name in os.listdir(fd):
                if _NAME.fullmatch(name):
                    with suppress(OSError):
                        if _owned_file(fd, name).st_mtime < cutoff:
                            os.unlink(name, dir_fd=fd)
