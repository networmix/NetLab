"""Read the source files of jobs, each only if permitted and in its chosen revision."""

from __future__ import annotations

import os
import re
import stat
from collections.abc import Collection, Iterable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from sys import maxsize
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, BinaryIO

from .run_record import _digest, _row_limit

if TYPE_CHECKING:
    from netlab_model import Model, Refused, Results

    from .jobs import ModelInput

_Fact = dict[str, str | int | None]
_Location = tuple[tuple[int, int], Path, tuple[str, ...]]
_Grant = Collection[Path] | Mapping[Path, str]
_staging_root: str | None = None


def _init_input_staging(directory: str) -> None:
    """Tell a worker the directory of the caller in which to keep copies of inputs."""
    global _staging_root
    _staging_root = directory


class _AccessError(ValueError):
    def __init__(self, path: Path, reason: str, *, output: bool = False) -> None:
        self.path = path
        super().__init__(f"{'Output' if output else 'Input'} {path}: {reason}")


def _absolute(base: Path, path: Path) -> Path:
    return Path(os.path.normpath(base / path))


@contextmanager
def _parent(path: Path, *, output: bool = False):
    """Walk from the root using directory handles, including for a missing leaf."""
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    rooted = Path(path.anchor)
    directory = os.open(rooted, flags)
    tail = path.parts[1:]
    try:
        for index, name in enumerate(tail[:-1]):
            try:
                child = os.open(name, flags, dir_fd=directory)
            except FileNotFoundError:
                yield directory, rooted, tail[index:]
                return
            except NotADirectoryError as error:
                raise _AccessError(
                    path,
                    f"{rooted / name} is not a real directory",
                    output=output,
                ) from error
            os.close(directory)
            directory = child
            rooted /= name
        yield directory, rooted, tail[-1:]
    finally:
        os.close(directory)


def _located(path: Path, rule: str, message: str) -> Refused:
    from netlab_model import Place, Refusal, Refused

    return Refused((Refusal(rule, message, (Place(str(path), 1, 1),)),))


@dataclass(frozen=True, slots=True)
class _Inputs:
    base: Path
    allowed: frozenset[Path] | None
    max_bytes: int | None = None
    declared_study: bool = False
    imported: bool = False
    model_evidence: tuple[tuple[str, str] | None, float | None] | None = None
    previously_refused: bool = False
    recipe_source: (
        tuple[ModelInput, Sequence[Mapping[str, Mapping[str, object]]] | Path] | None
    ) = None
    _revisions: tuple[tuple[Path, str], ...] = ()
    _files: tuple[tuple[tuple[str, str | int | None], ...], ...] = ()
    _step_paths: tuple[tuple[Path, Path], ...] = ()

    @classmethod
    def from_paths(
        cls,
        paths: _Grant | None,
        *,
        base: Path | None = None,
        max_bytes: int | None = None,
    ) -> _Inputs:
        if max_bytes is not None and (
            type(max_bytes) is not int or not 0 < max_bytes < maxsize
        ):
            raise ValueError(
                "input_max_bytes must be a positive supported byte count or None"
            )
        grant_base = Path.cwd()
        base = grant_base if base is None else base
        if not base.is_absolute():
            raise ValueError("Input base must be an absolute path")
        if paths is None:
            return cls(base, None, max_bytes=max_bytes)
        if not isinstance(paths, Collection) or isinstance(paths, (str, bytes)):
            raise ValueError(
                "inputs must be a collection of Paths or a Path-to-digest mapping"
            )
        if not all(isinstance(path, Path) for path in paths):
            raise ValueError("inputs must contain only Paths")
        allowed = frozenset(_absolute(grant_base, path) for path in paths)
        if not isinstance(paths, Mapping):
            return cls(base, allowed, max_bytes=max_bytes)
        revisions = {}
        for path, digest in paths.items():
            if (
                not isinstance(digest, str)
                or re.fullmatch(r"[a-fA-F0-9]{64}", digest) is None
            ):
                raise ValueError(f"Input {path}: expected a SHA-256 hex digest")
            absolute = _absolute(grant_base, path)
            pinned = "sha256:" + digest.lower()
            if revisions.setdefault(absolute, pinned) != pinned:
                raise ValueError(f"Input {path}: conflicting SHA-256 digests")
        return cls(
            base, allowed, max_bytes=max_bytes, _revisions=tuple(revisions.items())
        )

    def require(self, path: Path) -> Path:
        if self.allowed is None:
            return self.base / path
        absolute = _absolute(self.base, path)
        if absolute not in self.allowed:
            raise _AccessError(path, "path is not authorized")
        return absolute

    def version_path(self, path: Path) -> Path:
        absolute = self.require(path)
        if ".." in absolute.parts:
            # Unrestricted reads allow symlinks in the parent directory.
            return absolute.parent.resolve() / absolute.name
        return absolute

    def version_identity(self, absolute: Path) -> tuple[int, int] | None:
        """Find the current regular file without reading its contents."""
        try:
            if self.allowed is None:
                info = absolute.stat()
            else:
                with _parent(absolute) as (directory, _, tail):
                    if len(tail) != 1:
                        return None
                    info = os.stat(tail[0], dir_fd=directory, follow_symlinks=False)
        except (OSError, _AccessError):
            # Missing or inaccessible files still have a path version. The
            # authorized read reports the underlying refusal if required.
            return None
        return (info.st_dev, info.st_ino) if stat.S_ISREG(info.st_mode) else None

    @property
    def files(self) -> tuple[_Fact, ...]:
        return tuple(dict(record) for record in self._files)

    def with_files(
        self, facts: Iterable[Mapping[str, str | int | None]], *, authorize: bool = True
    ) -> _Inputs:
        files = tuple(tuple(record.items()) for record in facts)
        if authorize:
            for record in files:
                path = dict(record)["path"]
                assert isinstance(path, str)
                self.require(Path(path))
        return replace(self, _files=files)

    def location(self, path: Path, *, output: bool = False) -> _Location:
        """Identify a permitted source, to find an output that would overlap it."""
        absolute = self.require(path)
        if not absolute.name:
            raise _AccessError(path, "expected a file path", output=output)
        with _parent(absolute, output=output) as (directory, anchor, tail):
            if len(tail) == 1:
                try:
                    status = os.stat(tail[0], dir_fd=directory, follow_symlinks=False)
                except FileNotFoundError:
                    pass
                else:
                    if stat.S_ISLNK(status.st_mode):
                        raise _AccessError(
                            path, "symbolic links are not allowed", output=output
                        )
                    return (status.st_dev, status.st_ino), absolute, ()
            status = os.fstat(directory)
            return (status.st_dev, status.st_ino), anchor, tail

    def read(self, path: Path) -> bytes:
        return self._read(path)[0]

    def step_path(self, path: Path) -> Path:
        return next(
            (resolved for source, resolved in self._step_paths if source == path), path
        )

    def read_step(self, path: Path) -> tuple[bytes, Path]:
        """Read a recipe dependency and identify the path of the opened file."""
        return self._read(path, step=True)

    def _read(self, path: Path, *, step: bool = False) -> tuple[bytes, Path]:
        absolute = self.require(path)
        resolved = absolute
        try:
            if self.allowed is None:
                with absolute.open("rb") as file:
                    if step:
                        try:
                            resolved = absolute.resolve(strict=True)
                            matches = os.path.samestat(
                                resolved.stat(), os.fstat(file.fileno())
                            )
                        except (OSError, RuntimeError):
                            matches = False
                        if not matches:
                            raise _located(
                                path,
                                "input-changed",
                                f"Input {path} changed while reading",
                            )
                    data = self._read_stream(path, file)
            else:
                data = self._read_regular(path, absolute)
        except OSError as error:
            detail = error.strerror or str(error)
            raise _located(
                path, "read-error", f"cannot read document {path}: {detail}"
            ) from error
        if step and self._step_paths and resolved != self.step_path(path):
            raise _located(
                path, "input-changed", f"Input {path} changed since preparation"
            )
        return self.check(path, data, step_path=resolved if step else None), resolved

    def read_cached(
        self, path: Path, cache: dict[tuple[Path, bool], bytes] | None
    ) -> bytes:
        if cache is None:
            return self.read(path)
        key = self.require(path), self.allowed is not None
        if key not in cache:
            cache[key] = self.read(path)
            return cache[key]
        return self.check(path, self._check_size(path, cache[key]))

    def check(self, path: Path, data: bytes, *, step_path: Path | None = None) -> bytes:
        """Refuse bytes that are not the selected revision or differ from a recorded fact."""
        absolute = self.require(path)
        expected = [digest for name, digest in self._revisions if name == absolute]
        for record in self.files:
            written, digest = record["path"], record["sha256"]
            assert isinstance(written, str)
            if not isinstance(digest, str):
                continue
            location = self.require(Path(written))
            if location == absolute or (
                record["kind"] == "step" and location == step_path
            ):
                expected.append(digest)
        if expected:
            actual = _digest(data)
            if any(digest != actual for digest in expected):
                raise _located(
                    path, "input-changed", f"Input {path} changed since preparation"
                )
        return data

    def overlay(self, path: Path, data: bytes) -> bytes:
        absolute = self.require(path)
        self._check_size(path, data)
        if any(name == absolute for name, _ in self._revisions):
            self.read(path)
        return data

    def _check_size(self, path: Path, data: bytes) -> bytes:
        if self.max_bytes is not None and len(data) > self.max_bytes:
            raise _located(
                path, "input-too-large", f"Input {path} exceeds {self.max_bytes} bytes"
            )
        return data

    def _read_stream(self, path: Path, file: BinaryIO) -> bytes:
        if self.max_bytes is None:
            return file.read()
        return self._check_size(path, file.read(self.max_bytes + 1))

    def _read_regular(self, path: Path, absolute: Path) -> bytes:
        if not absolute.name:
            raise _AccessError(path, "expected a file path")
        with _parent(absolute) as (directory, _, tail):
            if len(tail) != 1:
                raise FileNotFoundError(f"parent directory does not exist: {path}")
            name = tail[0]
            before = os.stat(name, dir_fd=directory, follow_symlinks=False)
            if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
                raise _AccessError(path, "expected a regular file without aliases")
            flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
            with os.fdopen(os.open(name, flags, dir_fd=directory), "rb") as file:
                opened = os.fstat(file.fileno())
                if (before.st_dev, before.st_ino) != (opened.st_dev, opened.st_ino):
                    raise _AccessError(path, "file identity changed while opening")
                if not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1:
                    raise _AccessError(path, "expected a regular file without aliases")
                data = self._read_stream(path, file)
                after = os.fstat(file.fileno())
                if (opened.st_mtime_ns, opened.st_ctime_ns, opened.st_size) != (
                    after.st_mtime_ns,
                    after.st_ctime_ns,
                    after.st_size,
                ):
                    raise _located(
                        path, "input-changed", f"Input {path} changed while reading"
                    )
                return data

    def verify(self, cache: dict[tuple[Path, bool], bytes] | None = None) -> None:
        checked = set()
        for source, resolved in self._step_paths:
            self.read_step(source)
            checked.add(resolved)
        for record in self.files:
            written = record["path"]
            assert isinstance(written, str)
            path = Path(written)
            location = self.require(path)
            pinned = any(name == location for name, _ in self._revisions)
            if location not in checked and (record["sha256"] is not None or pinned):
                self.read_cached(path, cache)
                checked.add(location)


@dataclass(frozen=True, slots=True)
class _SourceVersion:
    path: Path
    row: str
    digest: str


class _SourceVersions:
    def __init__(self) -> None:
        self._paths: dict[Path, _SourceVersion] = {}
        self._identities: dict[tuple[int, int], _SourceVersion] = {}

    def retain(
        self, binding: _Inputs, path: Path, row: str, digest: str
    ) -> _SourceVersion | None:
        absolute = binding.version_path(path)
        identity = binding.version_identity(absolute)
        prior_path = self._paths.get(absolute)
        prior_file = None if identity is None else self._identities.get(identity)
        conflict = next(
            (
                version
                for version in (prior_path, prior_file)
                if version is not None and version.digest != digest
            ),
            None,
        )
        first = (
            conflict
            or prior_path
            or prior_file
            or _SourceVersion(absolute, row, digest)
        )
        self._paths.setdefault(absolute, first)
        if identity is not None:
            self._identities.setdefault(identity, first)
        return conflict


@contextmanager
def _staged(
    binding: _Inputs | None,
    paths: Iterable[Path],
    *,
    overlay: tuple[Path, bytes] | None = None,
    cache: dict[tuple[Path, bool], bytes] | None = None,
    recipe_steps: bool = False,
):
    """Copy permitted files for readers that need a path."""
    paths = tuple(dict.fromkeys(paths))
    if binding is None or not paths:
        yield {}
        return
    with TemporaryDirectory(prefix="netlab-input-", dir=_staging_root) as directory:
        copies = {}
        for index, path in enumerate(paths):
            copy = Path(directory) / f"{index}.yaml"
            if recipe_steps:
                data, _ = binding.read_step(path)
            elif overlay is not None and overlay[0] == path:
                data = binding.overlay(path, overlay[1])
            else:
                data = binding.read_cached(path, cache)
            copy.write_bytes(data)
            copy.chmod(0o400)
            copies[path] = copy
        yield copies


def _logical_message(message: str, names: Mapping[str, str]) -> str:
    for source, original in names.items():
        message = message.replace(source, original)
    return message


def _logical_refusal(error: Refused, names: Mapping[str, str]) -> Refused:
    from netlab_model import Refused

    return Refused(
        tuple(
            replace(
                issue,
                message=_logical_message(issue.message, names),
                places=tuple(
                    replace(place, source=names.get(place.source, place.source))
                    for place in issue.places
                ),
            )
            for issue in error.refusals
        )
    )


def _read_model_files(
    path: Path,
    libraries: tuple[Path, ...],
    binding: _Inputs | None,
    *,
    source: bytes | None = None,
    max_rows: int | None = None,
    cache: dict[tuple[Path, bool], bytes] | None = None,
) -> tuple[Model, list[dict]]:
    from netlab_model import Refused, build_model, read_document, read_model

    limit = _row_limit(max_rows)
    if binding is not None and (
        binding.allowed is not None
        or binding.max_bytes is not None
        or source is not None
        or cache is not None
    ):
        if not libraries:
            data = (
                binding.read_cached(path, cache)
                if source is None
                else binding.overlay(path, source)
            )
            model = build_model(read_document(data, name=str(path)), **limit)
        else:
            overlay = None if source is None else (path, source)
            with _staged(
                binding, (path, *libraries), overlay=overlay, cache=cache
            ) as copies:
                names = {str(copy): str(original) for original, copy in copies.items()}
                try:
                    model = read_model(
                        copies[path], (copies[item] for item in libraries), **limit
                    )
                except Refused as error:
                    raise _logical_refusal(error, names) from None
    elif binding is not None and binding.base != Path.cwd():
        model = read_model(
            binding.require(path), map(binding.require, libraries), **limit
        )
    else:
        model = read_model(path, libraries, **limit)
    facts = []
    for index, (original, parsed) in enumerate(
        zip((path, *libraries), model.sources, strict=True)
    ):
        assert parsed.data is not None
        if binding is not None and (source is None or index != 0):
            binding.check(original, parsed.data)
        facts.append(
            {
                "kind": "library" if parsed.library else "model",
                "path": str(original),
                "sha256": _digest(parsed.data),
            }
        )
    return model, facts


def _read_results_file(
    path: Path,
    binding: _Inputs | None,
    max_rows: int | None = None,
    *,
    cache: dict[tuple[Path, bool], bytes] | None = None,
) -> tuple[Results, list[dict]]:
    from netlab_model import Refused, read_results

    limit = _row_limit(max_rows)
    if binding is not None and (
        binding.allowed is not None
        or binding.max_bytes is not None
        or cache is not None
    ):
        with _staged(binding, (path,), cache=cache) as copies:
            try:
                table = read_results(copies[path], **limit)
            except Refused as error:
                raise _logical_refusal(error, {str(copies[path]): str(path)}) from None
    elif binding is not None and binding.base != Path.cwd():
        table = read_results(binding.require(path), **limit)
    else:
        table = read_results(path, **limit)
    (source,) = table.sources
    assert source.data is not None
    if binding is not None:
        binding.check(path, source.data)
    facts = [{"kind": "results", "path": str(path), "sha256": _digest(source.data)}]
    return table, facts
