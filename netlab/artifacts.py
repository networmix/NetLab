"""Atomic artifact publication and content-based provenance."""

from __future__ import annotations

import csv
import errno
import hashlib
import json
import os
import stat
from collections.abc import Callable, Iterable, Mapping
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass
from importlib.metadata import Distribution, PackageNotFoundError, distribution
from importlib.util import find_spec
from pathlib import Path
from shutil import rmtree
from typing import TYPE_CHECKING, Any, BinaryIO, Iterator
from uuid import uuid4

if TYPE_CHECKING:
    from .inputs import _Location

_OutputParent = tuple[int, int]

_RUN_MODULES = {
    "netlab": "netlab",
    "netlab-model": "netlab_model",
    "netlab-sim": "netlab_sim",
    "netlab-topogen": "netlab_topogen",
    "ngraph": "ngraph",
    "netgraph-core": "netgraph_core",
}
_INSTALLATION_CHANGED = "installation changed during the run"
_SOLVE_PACKAGES = ("netlab", "netlab-model", "ngraph", "netgraph-core")
_BUILD_PACKAGES = ("netlab", "netlab-model", "netlab-topogen")


@contextmanager
def _publication_errors() -> Iterator[None]:
    """Classify path validation after publication has begun."""
    try:
        yield
    except (ValueError, RuntimeError) as error:
        from .run_record import PublicationError

        if isinstance(error, PublicationError):
            raise
        raise PublicationError(str(error)) from error


@contextmanager
def atomic_path(
    path: Path, *, before_replace: Callable[[], None] | None = None
) -> Iterator[Path]:
    """Yield a temporary file beside ``path`` that replaces it if the block succeeds."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".netlab-{uuid4().hex}")
    try:
        try:
            with open(
                temporary, "xb", opener=lambda name, flags: os.open(name, flags, 0o600)
            ) as reserved:
                reserved.flush()
        except FileExistsError:
            temporary = None
            raise
        yield temporary
        with _publication_errors():
            if before_replace is not None:
                before_replace()
            temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _inode(directory: int) -> tuple[int, int]:
    status = os.fstat(directory)
    return status.st_dev, status.st_ino


def _validate_output_parent(output_parent: _OutputParent | None) -> None:
    if output_parent is not None and (
        type(output_parent) is not tuple
        or len(output_parent) != 2
        or any(type(value) is not int or value < 0 for value in output_parent)
    ):
        raise ValueError("output_parent must be a (device, inode) pair")


def _validate_overwrite(overwrite: bool) -> None:
    if type(overwrite) is not bool:
        raise ValueError("overwrite must be a boolean")


def _output_absolute(path: Path) -> Path:
    path = Path(os.path.abspath(path))
    if not path.name:
        raise ValueError(f"Output {path} must name a file")
    return path


def _require_output_parent(
    path: Path, directory: int, tail: tuple[str, ...], identity: _OutputParent
) -> None:
    if len(tail) != 1 or _inode(directory) != identity:
        raise ValueError(f"Output parent is not the selected directory: {path.parent}")


def _require_output_parents(paths: Iterable[Path], identity: _OutputParent) -> None:
    """Check all immediate parents before inspecting any destination leaf."""
    from .inputs import _parent

    for output in paths:
        path = _output_absolute(output)
        with _parent(path, output=True) as (directory, _, tail):
            _require_output_parent(path, directory, tail, identity)


def _destination_identity(
    directory: int, name: str, *, overwrite: bool = True
) -> tuple[int, ...] | None:
    try:
        status = os.stat(name, dir_fd=directory, follow_symlinks=False)
    except FileNotFoundError:
        return None
    if not overwrite:
        raise FileExistsError(errno.EEXIST, "Output already exists", name)
    if not stat.S_ISREG(status.st_mode) or status.st_nlink != 1:
        raise ValueError(f"Output {name} must be a regular file without aliases")
    return _file_revision(status)


def _file_revision(status: os.stat_result) -> tuple[int, ...]:
    return (
        status.st_dev,
        status.st_ino,
        status.st_size,
        status.st_mtime_ns,
        status.st_ctime_ns,
    )


@contextmanager
def _open_directories(directory: int, names: Iterable[str]) -> Iterator[int]:
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    with ExitStack() as opened:
        for name in names:
            try:
                os.mkdir(name, dir_fd=directory)
            except FileExistsError:
                pass
            directory = os.open(name, flags, dir_fd=directory)
            opened.callback(os.close, directory)
        yield directory


@contextmanager
def _alias_keys(
    anchor: Path, *, output_parent: _OutputParent | None = None
) -> Iterator[Callable[[tuple[str, ...]], int]]:
    """Probe missing name aliases on their volume without following parent links."""
    from .inputs import _parent

    temporary = f".netlab-path-{uuid4().hex}"
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    with _parent(anchor / temporary, output=True) as (directory, _, tail):
        if output_parent is not None:
            _require_output_parent(anchor / temporary, directory, tail, output_parent)
        if len(tail) != 1:
            raise OSError(f"Output directory changed: {anchor}")
        os.mkdir(temporary, 0o700, dir_fd=directory)
        try:
            root = os.open(temporary, flags, dir_fd=directory)
            try:

                def key(missing: tuple[str, ...]) -> int:
                    with _open_directories(root, missing) as marker:
                        return _inode(marker)[1]

                yield key
            finally:
                os.close(root)
        finally:
            rmtree(temporary, dir_fd=directory)


@dataclass(frozen=True, slots=True)
class _AtomicTarget:
    """A restricted publication and its initial directory and file identities."""

    path: Path
    anchor: Path
    directory_id: _OutputParent
    file_id: tuple[int, ...] | None
    overwrite: bool = True

    @classmethod
    def capture(
        cls,
        path: Path,
        *,
        output_parent: _OutputParent | None = None,
        overwrite: bool = True,
    ) -> _AtomicTarget:
        from .inputs import _parent

        _validate_output_parent(output_parent)
        _validate_overwrite(overwrite)
        path = _output_absolute(path)
        with _parent(path, output=True) as (directory, anchor, tail):
            if output_parent is not None:
                _require_output_parent(path, directory, tail, output_parent)
            identity = (
                _destination_identity(directory, tail[0], overwrite=overwrite)
                if len(tail) == 1
                else None
            )
            return cls(path, anchor, _inode(directory), identity, overwrite)

    def location(self) -> _Location:
        if self.file_id is not None:
            device, inode = self.file_id[:2]
            return (device, inode), self.path, ()
        return self.directory_id, self.anchor, self.path.relative_to(self.anchor).parts

    def _check_anchor(self) -> None:
        from .inputs import _parent

        with _parent(self.anchor / self.path.name, output=True) as (directory, _, tail):
            if len(tail) != 1 or _inode(directory) != self.directory_id:
                raise OSError(f"Output directory changed: {self.anchor}")

    def _check_destination(self, directory: int) -> None:
        from .inputs import _parent

        self._check_anchor()
        with _parent(self.path, output=True) as (current, _, tail):
            if len(tail) != 1 or _inode(directory) != _inode(current):
                raise OSError(f"Output directory changed: {self.path.parent}")
            if (
                _destination_identity(current, self.path.name, overwrite=self.overwrite)
                != self.file_id
            ):
                raise OSError(f"Output changed: {self.path}")

    @contextmanager
    def _output_directory(self) -> Iterator[int]:
        from .inputs import _parent

        relative = self.path.relative_to(self.anchor)
        with _parent(self.anchor / self.path.name, output=True) as (directory, _, tail):
            if len(tail) != 1 or _inode(directory) != self.directory_id:
                raise OSError(f"Output directory changed: {self.anchor}")
            with _open_directories(directory, relative.parts[:-1]) as output:
                yield output

    @contextmanager
    def spool(self) -> Iterator[tuple[Path, _OutputParent]]:
        """Keep staged records on the target volume and clean through its handle."""
        name = f".netlab-spool-{uuid4().hex}"
        with self._output_directory() as directory:
            os.mkdir(name, 0o700, dir_fd=directory)
            try:
                status = os.stat(name, dir_fd=directory, follow_symlinks=False)
                yield self.path.parent / name, (status.st_dev, status.st_ino)
            finally:
                with suppress(FileNotFoundError):
                    rmtree(name, dir_fd=directory)

    @contextmanager
    def open(
        self,
        *,
        validate: Callable[[], None] | None = None,
        before_replace: Callable[[], None] | None = None,
        expected_digest: str | None = None,
    ) -> Iterator[BinaryIO]:
        with ExitStack() as opened:
            with _publication_errors():
                directory = opened.enter_context(self._output_directory())
                name = self.path.name
                if (
                    _destination_identity(directory, name, overwrite=self.overwrite)
                    != self.file_id
                ):
                    raise OSError(f"Output changed: {self.path}")
            temporary = f".netlab-{uuid4().hex}"
            try:
                try:
                    fd = os.open(
                        temporary,
                        os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                        0o600,
                        dir_fd=directory,
                    )
                except FileExistsError:
                    temporary = None
                    raise
                with os.fdopen(fd, "wb") as stream:
                    yield stream
                    stream.flush()
                    written = os.fstat(stream.fileno())
                with _publication_errors():
                    if validate is not None:
                        self._check_destination(directory)
                        validate()
                    self._check_destination(directory)
                    if expected_digest is not None:
                        read_fd = os.open(
                            temporary, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=directory
                        )
                        with os.fdopen(read_fd, "rb") as stream:
                            digest = hashlib.file_digest(stream, "sha256").hexdigest()
                        if digest != expected_digest:
                            raise OSError(f"Temporary output changed: {self.path}")
                    if _destination_identity(directory, temporary) != _file_revision(
                        written
                    ):
                        raise OSError(f"Temporary output changed: {self.path}")
                if before_replace is not None:
                    before_replace()
                if self.overwrite:
                    os.replace(
                        temporary, name, src_dir_fd=directory, dst_dir_fd=directory
                    )
                else:
                    os.link(
                        temporary,
                        name,
                        src_dir_fd=directory,
                        dst_dir_fd=directory,
                        follow_symlinks=False,
                    )
            finally:
                if temporary is not None:
                    with suppress(FileNotFoundError):
                        os.unlink(temporary, dir_fd=directory)


@contextmanager
def publication_staging_directory(
    path: Path, *, output_parent: tuple[int, int]
) -> Iterator[Path]:
    """Stage files beside an unused output in the selected directory.

    Pass the output directory's device and inode as ``output_parent``.
    The working directory is removed when the context exits.
    """
    target = _AtomicTarget.capture(path, output_parent=output_parent, overwrite=False)
    with target.spool() as (staging, _):
        yield staging


def write_text_atomic(path: Path, content: str) -> None:
    with atomic_path(path) as temporary:
        temporary.write_text(content, encoding="utf-8")


def write_json_atomic(path: Path, data: Any) -> None:
    write_text_atomic(path, json.dumps(data, indent=2) + "\n")


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint(data: Any) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def _record_path(dist: Distribution) -> Path | None:
    record = next(
        (p for p in dist.files or () if str(p).endswith(".dist-info/RECORD")), None
    )
    return None if record is None else Path(record.locate())


def _capture_installation() -> dict[str, str | None]:
    """Keep the installed manifests seen when this process first imports NetLab."""
    digests: dict[str, str | None] = {}
    for package in _RUN_MODULES:
        try:
            path = _record_path(distribution(package))
            digests[package] = None if path is None else sha256_file(path)
        except (
            PackageNotFoundError,
            csv.Error,
            OSError,
            TypeError,
            ValueError,
            AttributeError,
        ):
            digests[package] = None
    return digests


def _loaded_files(package: str) -> tuple[Path, ...]:
    """The files from which Python loads a package. NetGraph-Core also names its extension."""
    if package == "netgraph-core":
        import netgraph_core

        return netgraph_core.import_files()
    spec = find_spec(_RUN_MODULES[package])
    return () if spec is None or spec.origin is None else (Path(spec.origin),)


def _installed_identity(
    package: str, *, expected: Mapping[str, str | None] | None = None
) -> dict[str, str | None]:
    """The version of an installed package and the digest of its RECORD file.

    The digest is given only if RECORD describes the code that Python loads.
    """
    identity: dict[str, str | None] = {"version": None, "record_sha256": None}
    try:
        dist = distribution(package)
        identity["version"] = dist.version
        record = _record_path(dist)
        digest = None if record is None else sha256_file(record)
        origin = json.loads(dist.read_text("direct_url.json") or "{}")
        if expected is not None and digest != expected[package]:
            identity["reuse_refusal"] = _INSTALLATION_CHANGED
        elif "dir_info" in origin:
            editable = origin["dir_info"].get("editable")
            identity["reuse_refusal"] = (
                "editable install" if editable else "path install"
            )
        elif record is None:
            identity["reuse_refusal"] = "no installed RECORD"
        elif not (loaded := _loaded_files(package)):
            identity["reuse_refusal"] = "package import location is unknown"
        else:
            root = record.parent.parent
            installed = {os.path.abspath(root / name) for name in dist.files or ()}
            for path in loaded:
                if os.path.abspath(path) not in installed:
                    # Such as a source tree that PYTHONPATH puts before the package.
                    identity["reuse_refusal"] = f"{path}: missing from RECORD"
                    break
            else:
                identity["record_sha256"] = digest
    except (PackageNotFoundError, FileNotFoundError):
        identity["reuse_refusal"] = (
            _INSTALLATION_CHANGED
            if expected is not None and expected[package] is not None
            else "installed RECORD identity is unavailable"
        )
    except (
        csv.Error,
        ImportError,
        OSError,
        TypeError,
        ValueError,
        AttributeError,
    ):
        identity["reuse_refusal"] = "installed RECORD identity is unavailable"
    return identity


def run_packages(
    *, built: bool, timed: bool = False
) -> dict[str, dict[str, str | None]]:
    """Identify the packages of a producer, as they were when it imported NetLab."""
    from . import _IMPORTED_RECORDS

    required = _BUILD_PACKAGES if built else _SOLVE_PACKAGES
    if timed:
        required += ("netlab-sim",)
    return {
        package: _installed_identity(package, expected=_IMPORTED_RECORDS)
        for package in required
    }


def recheck_run_packages(
    expected: Mapping[str, Mapping[str, str | None]], *, built: bool, timed: bool
) -> list[str]:
    """Verify the installation still matches the producers just before publication."""
    from . import _IMPORTED_RECORDS

    required: set[str] = set(_SOLVE_PACKAGES)
    if built:
        required.update(_BUILD_PACKAGES)
    if timed:
        required.add("netlab-sim")
    if required != expected.keys():
        return [
            "Worker result has different package identities than its stages require"
        ]
    reasons = []
    digests = {
        name: identity.get("record_sha256") or _IMPORTED_RECORDS[name]
        for name, identity in expected.items()
    }
    for package, produced in expected.items():
        identity = _installed_identity(package, expected=digests)
        if (
            identity["version"] != produced["version"]
            or identity["record_sha256"] != produced.get("record_sha256")
            or identity.get("reuse_refusal") == _INSTALLATION_CHANGED
        ):
            reasons.append(
                f"{package}: installed package identity changed before publication"
            )
    return reasons
