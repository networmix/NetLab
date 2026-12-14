"""Atomic artifact publication and content-based provenance."""

from __future__ import annotations

import _imp
import csv
import hashlib
import io
import json
import marshal
import os
from base64 import urlsafe_b64encode
from collections.abc import Mapping
from contextlib import contextmanager
from importlib.machinery import (
    BYTECODE_SUFFIXES,
    EXTENSION_SUFFIXES,
    SOURCE_SUFFIXES,
    ExtensionFileLoader,
    FileFinder,
    SourceFileLoader,
    SourcelessFileLoader,
    all_suffixes,
)
from importlib.metadata import Distribution, PackageNotFoundError, distribution
from importlib.util import MAGIC_NUMBER, cache_from_source, find_spec, source_hash
from pathlib import Path
from typing import Any, Iterator
from uuid import uuid4

_RUN_MODULES = {
    "netlab": ("netlab",),
    "netlab-model": ("netlab_model",),
    "netlab-sim": ("netlab_sim", "netlab_sim.frontend"),
    "netlab-topogen": ("netlab_topogen",),
    "ngraph": ("ngraph", "ngraph.frontend"),
    "netgraph-core": ("netgraph_core",),
}
_INSTALLATION_CHANGED = "installation changed during the run"


@contextmanager
def atomic_path(path: Path) -> Iterator[Path]:
    """Publish a same-filesystem temporary file only after a successful write."""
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
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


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


def _importable(path: Path) -> bool:
    # Cached bytecode is reached from its source, where the interpreter puts it.
    return path.parent.name != "__pycache__" and path.name.endswith(
        tuple(all_suffixes())
    )


_LOADERS = (
    (ExtensionFileLoader, EXTENSION_SUFFIXES),
    (SourceFileLoader, SOURCE_SUFFIXES),
    (SourcelessFileLoader, BYTECODE_SUFFIXES),
)


def _loads_bytecode_file(path: Path) -> bool:
    """Whether the path finder takes this .pyc for its module, having no source."""
    package = path.stem == "__init__"
    directory = path.parent.parent if package else path.parent
    name = path.parent.name if package else path.stem
    spec = FileFinder(str(directory), *_LOADERS).find_spec(name)
    return spec is not None and spec.origin is not None and Path(spec.origin) == path


def _bytecode_refusal(source: Path) -> str | None:
    """Refuse the cache this interpreter would run for a source unless it holds its code."""
    try:
        path = Path(cache_from_source(str(source)))
    except NotImplementedError:
        return None  # This interpreter keeps no bytecode cache.
    try:
        data = path.read_bytes()
        source_bytes = source.read_bytes()
        status = source.stat()
    except FileNotFoundError:
        return None  # The loader compiles the source.
    flags = int.from_bytes(data[4:8], "little")
    if len(data) < 16 or data[:4] != MAGIC_NUMBER or flags & ~0b11:
        return None  # The loader compiles the source instead.
    if flags & 0b1:
        # The loader validates a hash-based pyc as this interpreter is told to.
        mode = _imp.check_hash_based_pycs
        if mode != "never" and (flags & 0b10 or mode == "always"):
            if data[8:16] != source_hash(source_bytes):
                return None
    elif (
        int.from_bytes(data[8:12], "little"),
        int.from_bytes(data[12:16], "little"),
    ) != (int(status.st_mtime) & 0xFFFFFFFF, status.st_size & 0xFFFFFFFF):
        return None
    try:
        code = marshal.loads(memoryview(data)[16:])
    except (EOFError, ValueError, TypeError):
        return f"{path}: bytecode cannot be read"
    if code != compile(source_bytes, str(source), "exec", dont_inherit=True):
        return f"{path}: bytecode does not match its source"
    return None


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


def _import_files(
    package: str, modules: tuple[str, ...]
) -> list[tuple[Path, tuple[Path, ...]]] | None:
    """Each file a package's import loads, with the directories it imports from.

    NetGraph-Core names its own files, its native extension included; the
    other packages' modules are found as the interpreter finds them.
    """
    if package == "netgraph-core":
        import netgraph_core

        package_file, *extensions = netgraph_core.import_files()
        return [
            (package_file, (package_file.parent,)),
            *((extension, ()) for extension in extensions),
        ]
    specs = tuple(find_spec(module) for module in modules)
    loaded = []
    for spec in specs:
        if spec is None or spec.origin is None:
            return None
        locations = tuple(Path(path) for path in spec.submodule_search_locations or ())
        loaded.append((Path(spec.origin), locations))
    return loaded


def _installed_identity(
    package: str,
    modules: tuple[str, ...],
    *,
    expected: Mapping[str, str | None] | None = None,
) -> dict[str, str | None]:
    """Use the installed distribution's RECORD, never a scan of a source tree."""
    identity: dict[str, str | None] = {"version": None, "record_sha256": None}
    try:
        dist = distribution(package)
        identity["version"] = dist.version
        record_path = _record_path(dist)
        record_bytes = None if record_path is None else record_path.read_bytes()
        digest = (
            None if record_bytes is None else hashlib.sha256(record_bytes).hexdigest()
        )
        if expected is not None and digest != expected[package]:
            identity["reuse_refusal"] = _INSTALLATION_CHANGED
            return identity
        origin = json.loads(dist.read_text("direct_url.json") or "{}")
        if "dir_info" in origin:
            identity["reuse_refusal"] = (
                "editable install"
                if origin["dir_info"].get("editable")
                else "path install"
            )
            return identity
        if record_path is None or record_bytes is None:
            identity["reuse_refusal"] = "no installed RECORD"
            return identity
        loaded = _import_files(package, modules)
        if loaded is None:
            identity["reuse_refusal"] = "package import location is unknown"
            return identity
        install_root = record_path.parent.parent
        manifest = {}
        for name, file_hash, _size in csv.reader(
            io.StringIO(record_bytes.decode("utf-8"), newline="")
        ):
            path = Path(name)
            if _importable(path):
                manifest[Path(os.path.abspath(install_root / path))] = file_hash
        sources = set(manifest)
        for origin, locations in loaded:
            sources.add(Path(os.path.abspath(origin)))
            for location in locations:
                root = Path(os.path.abspath(location))
                for directory, children, names in os.walk(root):
                    for child in children:
                        path = Path(directory, child)
                        if path.is_symlink():
                            identity["reuse_refusal"] = (
                                f"{path}: import directory is not covered by RECORD"
                            )
                            return identity
                    sources.update(
                        path
                        for name in names
                        if _importable(path := Path(directory, name))
                    )
        # A .pyc beside its module's source is never loaded; a sourceless one is.
        ordered_sources = sorted(
            path
            for path in sources
            if path.suffix not in BYTECODE_SUFFIXES or _loads_bytecode_file(path)
        )
        for path in ordered_sources:
            mode, _, expected = manifest.get(path, "").partition("=")
            if not mode or not expected:
                reason = (
                    "missing from RECORD"
                    if path not in manifest
                    else "no hash in RECORD"
                )
                identity["reuse_refusal"] = f"{path}: {reason}"
                return identity
            try:
                with path.open("rb") as stream:
                    file_digest = hashlib.file_digest(stream, mode).digest()
            except (OSError, ValueError):
                identity["reuse_refusal"] = f"{path}: could not verify RECORD hash"
                return identity
            actual = urlsafe_b64encode(file_digest).decode("ascii").rstrip("=")
            if actual != expected:
                identity["reuse_refusal"] = f"{path}: does not match RECORD hash"
                return identity
        # Sources are verified; the cache the interpreter would run must be their code.
        for path in ordered_sources:
            if path.suffix in SOURCE_SUFFIXES and (reason := _bytecode_refusal(path)):
                identity["reuse_refusal"] = reason
                return identity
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
    """Check a producer's installation against the manifests seen at import."""
    from . import _IMPORTED_RECORDS

    required = (
        ("netlab", "netlab-model", "netlab-topogen")
        if built
        else ("netlab", "netlab-model", "ngraph", "netgraph-core")
    )
    if timed:
        required += ("netlab-sim",)
    return {
        package: _installed_identity(
            package, _RUN_MODULES[package], expected=_IMPORTED_RECORDS
        )
        for package in required
    }


def recheck_run_packages(expected: Mapping[str, str | None]) -> list[str]:
    """Verify the installation still matches the producers just before publication."""
    reasons = []
    for package in sorted(expected):
        identity = _installed_identity(
            package, _RUN_MODULES[package], expected=expected
        )
        if reason := identity.get("reuse_refusal"):
            reasons.append(f"{package}: {reason}")
    return reasons


def package_versions() -> dict[str, dict[str, Any]]:
    """Identify the installed producers' revisions, including editable contents.

    The producers are those a run record names, NetLab-Sim included; one
    that is not installed is left out.
    """
    packages = {}
    for name in _RUN_MODULES:
        try:
            package = distribution(name)
        except PackageNotFoundError:
            continue
        record: dict[str, Any] = {"version": package.version}
        direct_url = package.read_text("direct_url.json")
        if direct_url:
            record["source"] = json.loads(direct_url)
            if record["source"].get("dir_info", {}).get("editable"):
                spec = find_spec(name.replace("-", "_"))
                if spec is None or not spec.submodule_search_locations:
                    raise ValueError(f"Cannot fingerprint editable package {name}")
                files = {}
                for location in spec.submodule_search_locations:
                    root = Path(location)
                    for path in sorted(root.rglob("*")):
                        if path.is_file() and path.suffix in {".py", ".so", ".pyd"}:
                            files[str(path.relative_to(root))] = sha256_file(path)
                record["content_sha256"] = fingerprint(files)
        packages[name] = record
    return packages
