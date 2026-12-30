"""Read and write files only inside the directory opened at launch."""

from __future__ import annotations

import hashlib
import os
import re
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from fcntl import LOCK_EX, flock
from pathlib import Path
from secrets import token_hex
from typing import BinaryIO

from .errors import WorkspaceError

Relative = tuple[str, ...]
MAX_SOURCE = 2 * 1024 * 1024
MAX_ENTRIES = 2_000
MAX_DEPTH = 8
FileStamp = tuple[int, int, int, int, int]
_NUMBER = re.compile(r"([0-9]+)")


def _file_order(name: str) -> tuple[tuple[str | tuple[int, str], ...], str]:
    parts: list[str | tuple[int, str]] = []
    for index, part in enumerate(_NUMBER.split(name)):
        if index % 2:
            digits = part.lstrip("0")
            parts.append((len(digits), digits))
        else:
            parts.append(part)
    return tuple(parts), name


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def simple_name(name: str) -> bool:
    return bool(
        name
        and not name.startswith(".")
        and "/" not in name
        and "\\" not in name
        and all(character.isprintable() for character in name)
    )


def file_kind(name: str) -> str | None:
    if name == "plan.json" or name.endswith(".plan.json"):
        return "plan"
    if name.endswith(".run.json"):
        return "run"
    if name.endswith((".recipe.yaml", ".recipe.yml")):
        return "recipe"
    if name.endswith((".yaml", ".yml", ".json")):
        return "model"
    if name.endswith((".csv", ".tsv", ".zip", ".gml")):
        return "input"
    return None


def _unavailable() -> WorkspaceError:
    return WorkspaceError(
        "The selected file or folder is unavailable.", code="not_found", status=404
    )


def _too_large(name: str, size: int, limit: int) -> WorkspaceError:
    return WorkspaceError(
        f"{name}: {size} bytes exceeds the {limit}-byte text limit.",
        code="too_large",
        status=413,
    )


def _directory_flags() -> int:
    if not hasattr(os, "O_NOFOLLOW") or not hasattr(os, "O_DIRECTORY"):
        raise WorkspaceError("This platform cannot open project folders securely.")
    return os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


@contextmanager
def _walk(start: int, names: Relative, *, allow_parent: bool = False) -> Iterator[int]:
    fd = os.dup(start)
    try:
        for name in names:
            if not simple_name(name) and not (allow_parent and name == ".."):
                raise _unavailable()
            child = os.open(name, _directory_flags(), dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    except OSError as error:
        raise _unavailable() from error
    finally:
        os.close(fd)


def _regular(mode: os.stat_result) -> bool:
    return stat.S_ISREG(mode.st_mode) and mode.st_nlink == 1


@contextmanager
def _lock_directory(folder: int) -> Iterator[int]:
    # Open a separate description so even callers sharing an anchor contend.
    fd = os.open(".", _directory_flags(), dir_fd=folder)
    try:
        flock(fd, LOCK_EX)
        yield fd
    finally:
        os.close(fd)


@contextmanager
def _open_at(
    directory: int, name: str, limit: int | None, *, verify_name: bool = False
) -> Iterator[BinaryIO]:
    if not simple_name(name):
        raise _unavailable()
    # Check before opening special files and again on the opened descriptor.
    before = os.stat(name, dir_fd=directory, follow_symlinks=False)
    if not _regular(before):
        raise _unavailable()
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    with os.fdopen(fd, "rb") as file:
        info = os.fstat(file.fileno())
        if not _regular(info) or (before.st_dev, before.st_ino) != (
            info.st_dev,
            info.st_ino,
        ):
            raise _unavailable()
        if limit is not None and info.st_size > limit:
            raise _too_large(name, info.st_size, limit)
        yield file
        after = os.fstat(file.fileno())
        if _version(after) != _version(info):
            raise WorkspaceError(
                "The source changed while it was read.", code="conflict", status=409
            )
        if verify_name:
            named = os.stat(name, dir_fd=directory, follow_symlinks=False)
            if (
                not _regular(named)
                or (named.st_dev, named.st_ino) != (info.st_dev, info.st_ino)
                or _version(named) != _version(info)
            ):
                raise WorkspaceError(
                    "The run record changed while it was read.",
                    code="conflict",
                    status=409,
                )


def _read_at(directory: int, name: str, limit: int) -> bytes:
    with _open_at(directory, name, limit) as file:
        content = file.read(limit + 1)
    if len(content) > limit:
        raise _too_large(name, len(content), limit)
    return content


def _version(info: os.stat_result) -> tuple[int, int, int]:
    return info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _stamp(info: os.stat_result) -> FileStamp:
    return info.st_dev, info.st_ino, *_version(info)


@dataclass(frozen=True)
class Artifact:
    root: Path
    identity: tuple[int, int]
    relative: Relative
    parent: tuple[int, int]
    stamp: FileStamp

    @property
    def path(self) -> Path:
        return self.root.joinpath(*self.relative)

    def read(self, snapshot: BinaryIO | None = None) -> str:
        files = ProjectFiles(self.root)
        try:
            if files.identity != self.identity:
                raise _unavailable()
            return files.run_revision(
                self.relative, parent=self.parent, snapshot=snapshot, stamp=self.stamp
            )
        finally:
            files.close()

    def check(self) -> None:
        files = ProjectFiles(self.root)
        try:
            if files.identity != self.identity or files.artifact(self.relative) != self:
                raise WorkspaceError(
                    f"The source {self.path} changed.", code="conflict", status=409
                )
        finally:
            files.close()


class ProjectFiles:
    def __init__(
        self, path: Path, *, directory: int | None = None, launch: bool = False
    ) -> None:
        supplied = path.absolute()
        self.path = Path(os.path.normpath(supplied)) if launch else supplied
        if directory is not None:
            self._fd = os.dup(directory)
            return
        try:
            root = os.open(supplied.anchor, _directory_flags())
        except OSError as error:
            raise _unavailable() from error
        try:
            with _walk(root, supplied.parts[1:], allow_parent=launch) as folder:
                self._fd = os.dup(folder)
        finally:
            os.close(root)

    def close(self) -> None:
        os.close(self._fd)

    @property
    def identity(self) -> tuple[int, int]:
        info = os.fstat(self._fd)
        return info.st_dev, info.st_ino

    def kind(self, relative: Relative) -> str:
        with _walk(self._fd, relative[:-1]) as folder:
            name = relative[-1]
            if not simple_name(name):
                raise _unavailable()
            info = os.stat(name, dir_fd=folder, follow_symlinks=False)
        if stat.S_ISDIR(info.st_mode):
            return "folder"
        if _regular(info) and (kind := file_kind(name)) is not None:
            return kind
        raise _unavailable()

    def entries(self, relative: Relative) -> tuple[list[tuple[str, str]], bool]:
        found = []
        depth_limited = False
        with _walk(self._fd, relative) as folder, os.scandir(folder) as entries:
            for index, entry in enumerate(entries):
                if index == MAX_ENTRIES:
                    path = self.path.joinpath(*relative)
                    raise WorkspaceError(
                        f"{path} exceeds the "
                        f"{MAX_ENTRIES}-entry folder limit. Open a file directly.",
                        code="too_large",
                        status=413,
                        files=(path,),
                    )
                if not simple_name(entry.name):
                    continue
                try:
                    info = entry.stat(follow_symlinks=False)
                except FileNotFoundError:
                    continue
                if stat.S_ISDIR(info.st_mode):
                    if len(relative) < MAX_DEPTH:
                        found.append((entry.name, "folder"))
                    else:
                        depth_limited = True
                elif _regular(info) and (kind := file_kind(entry.name)) is not None:
                    found.append((entry.name, kind))
        return sorted(
            found, key=lambda item: (item[1] != "folder", _file_order(item[0]))
        ), depth_limited

    def read(
        self,
        relative: Relative,
        limit: int,
        *,
        parent: tuple[int, int] | None = None,
    ) -> bytes:
        with _walk(self._fd, relative[:-1]) as folder:
            if parent is not None:
                info = os.fstat(folder)
                if (info.st_dev, info.st_ino) != parent:
                    raise WorkspaceError(
                        "The publication folder changed.", code="conflict", status=409
                    )
            return _read_at(folder, relative[-1], limit)

    @contextmanager
    def opened(self, artifact: Artifact) -> Iterator[BinaryIO]:
        """Read part of the checked file through this project's directory anchor."""
        relative = artifact.relative
        with _walk(self._fd, relative[:-1]) as folder:
            parent = os.fstat(folder)
            if (parent.st_dev, parent.st_ino) != artifact.parent:
                raise _unavailable()
            with _open_at(folder, relative[-1], None, verify_name=True) as file:
                if _stamp(os.fstat(file.fileno())) != artifact.stamp:
                    raise _unavailable()
                yield file

    def duplicate(self) -> ProjectFiles:
        return ProjectFiles(self.path, directory=self._fd)

    def artifact(self, relative: Relative) -> Artifact:
        with _walk(self._fd, relative[:-1]) as folder:
            name = relative[-1]
            if not simple_name(name):
                raise _unavailable()
            info = os.stat(name, dir_fd=folder, follow_symlinks=False)
            if not _regular(info):
                raise _unavailable()
            parent = os.fstat(folder)
        return Artifact(
            self.path,
            self.identity,
            relative,
            (parent.st_dev, parent.st_ino),
            _stamp(info),
        )

    def run_revision(
        self,
        relative: Relative,
        *,
        parent: tuple[int, int],
        snapshot: BinaryIO | None = None,
        stamp: FileStamp | None = None,
    ) -> str:
        sha256 = hashlib.sha256()
        with _walk(self._fd, relative[:-1]) as folder:
            info = os.fstat(folder)
            if (info.st_dev, info.st_ino) != parent:
                raise WorkspaceError(
                    "The publication folder changed.", code="conflict", status=409
                )
            with _open_at(folder, relative[-1], None, verify_name=True) as file:
                if stamp is not None and _stamp(os.fstat(file.fileno())) != stamp:
                    raise WorkspaceError(
                        f"The source {self.path.joinpath(*relative)} changed.",
                        code="conflict",
                        status=409,
                    )
                while data := file.read(1024 * 1024):
                    sha256.update(data)
                    if snapshot is not None:
                        try:
                            snapshot.write(data)
                        except OSError as error:
                            path = self.path.joinpath(*relative)
                            raise WorkspaceError(
                                f"Could not stage {path}: {error}",
                                code="snapshot_failed",
                                status=503,
                            ) from error
        # Recheck the authorized directory name after reading through the anchor.
        current = ProjectFiles(self.path)
        try:
            if (
                current.identity != self.identity
                or current.parent_identity(relative) != parent
            ):
                raise WorkspaceError(
                    "The project folder changed.", code="conflict", status=409
                )
        finally:
            current.close()
        return sha256.hexdigest()

    def parent_identity(self, relative: Relative) -> tuple[int, int]:
        with _walk(self._fd, relative[:-1]) as folder:
            info = os.fstat(folder)
            return info.st_dev, info.st_ino

    def save(
        self,
        relative: Relative,
        data: bytes,
        revision: str | None,
        *,
        parent: tuple[int, int],
        existing_limit: int = MAX_SOURCE,
    ) -> None:
        name = relative[-1]
        if not simple_name(name):
            raise _unavailable()
        with (
            _walk(self._fd, relative[:-1]) as anchor,
            _lock_directory(anchor) as folder,
        ):
            info = os.fstat(folder)
            if (info.st_dev, info.st_ino) != parent:
                raise WorkspaceError(
                    "The destination folder changed.", code="conflict", status=409
                )
            temporary = f".netlab-save-{token_hex(12)}"
            fd = os.open(
                temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=folder
            )
            try:
                with os.fdopen(fd, "wb") as file:
                    if revision is not None:
                        previous = os.stat(name, dir_fd=folder, follow_symlinks=False)
                        if not _regular(previous):
                            raise _unavailable()
                        os.fchmod(file.fileno(), previous.st_mode & 0o777)
                    file.write(data)
                    file.flush()
                    os.fsync(file.fileno())
                if revision is None:
                    try:
                        os.link(temporary, name, src_dir_fd=folder, dst_dir_fd=folder)
                    except FileExistsError as error:
                        raise WorkspaceError(
                            "A file with this name already exists.",
                            code="conflict",
                            status=409,
                        ) from error
                else:
                    current = _read_at(folder, name, existing_limit)
                    if digest(current) != revision:
                        raise WorkspaceError(
                            "The source changed. Reopen it before saving.",
                            code="conflict",
                            status=409,
                        )
                    os.replace(temporary, name, src_dir_fd=folder, dst_dir_fd=folder)
            finally:
                try:
                    os.unlink(temporary, dir_fd=folder)
                except FileNotFoundError:
                    pass

    def new_directory(self, prefix: str) -> ProjectFiles:
        return self.create_directory(f"{prefix}-{token_hex(8)}")

    def create_directory(self, name: str) -> ProjectFiles:
        if not simple_name(name):
            raise _unavailable()
        with _walk(self._fd, ()) as folder:
            os.mkdir(name, 0o700, dir_fd=folder)
        return self.open_directory(name)

    def open_directory(self, name: str) -> ProjectFiles:
        with _walk(self._fd, (name,)) as child:
            return ProjectFiles(self.path / name, directory=child)

    def example_parent(self) -> ProjectFiles:
        name = "NetLab Examples"
        with _walk(self._fd, ()) as root:
            try:
                os.mkdir(name, 0o700, dir_fd=root)
            except FileExistsError:
                pass
        project = self.open_directory(name)
        info = os.fstat(project._fd)
        if info.st_uid != os.getuid() or info.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
            project.close()
            raise WorkspaceError(
                "The examples directory must be writable only by its owner."
            )
        return project

    def writable(self, relative: Relative) -> bool:
        try:
            with _walk(self._fd, relative) as folder:
                return os.access(".", os.W_OK | os.X_OK, dir_fd=folder)
        except WorkspaceError:
            return False
