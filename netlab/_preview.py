"""Verified checkpoints and progress messages for an interactive recipe."""

from __future__ import annotations

import json
import os
import shutil
import sys
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import CancelledError, Future, wait
from dataclasses import dataclass
from hashlib import file_digest
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING, Literal, cast
from zipfile import BadZipFile, ZipFile

from .run_record import _digest, _same_typed

if TYPE_CHECKING:
    from netlab_model import Model
    from netlab_topogen import Step, StepRecord


@dataclass(frozen=True, slots=True)
class PreviewStep:
    """Progress of a one-based recipe step, delivered to the preview caller."""

    index: int
    name: str
    status: Literal["started", "finished", "reused"]


@dataclass(frozen=True, slots=True)
class _Options:
    cache: Path | None
    work: Path
    progress: Path | None
    build_census: bool

    def emit(
        self, index: int, name: str, status: Literal["started", "finished", "reused"]
    ) -> None:
        if self.progress is not None:
            with self.progress.open("ab") as stream:
                stream.write(json.dumps([index, name, status]).encode() + b"\n")


class _Progress:
    def __init__(
        self,
        path: Path,
        callback: Callable[[PreviewStep], None] | None,
        cancel: Event | None,
    ):
        self.path = path
        self.callback = callback
        self.cancel = cancel
        self.offset = 0
        self.active: PreviewStep | None = None

    def _drain(self) -> None:
        try:
            stream = self.path.open("rb")
        except FileNotFoundError:
            return
        with stream:
            stream.seek(self.offset)
            for line in stream:
                if not line.endswith(b"\n"):
                    break
                self.offset += len(line)
                event = PreviewStep(*json.loads(line))
                self.active = event if event.status == "started" else None
                if self.callback is not None:
                    self.callback(event)
                if self.cancel is not None and self.cancel.is_set():
                    raise CancelledError("Preview cancelled")

    def wait(self, future: Future) -> None:
        while True:
            if self.cancel is not None and self.cancel.is_set():
                raise CancelledError("Preview cancelled")
            done, _ = wait((future,), timeout=0.05)
            self._drain()
            if done:
                return


def _hash_file(path: Path) -> str:
    with path.open("rb") as stream:
        return "sha256:" + file_digest(stream, "sha256").hexdigest()


def _key(value: object) -> str:
    return _digest(json.dumps(value, ensure_ascii=True, allow_nan=False).encode())


def _packages() -> dict:
    import netgraph_core

    packages: dict = {"python": sys.version, "platform": sys.platform}
    for name in (
        "netlab",
        "netlab-model",
        "netlab-topogen",
        "ngraph",
        "netgraph-core",
        "numpy",
        "scipy",
        "pandas",
        "geopandas",
        "pyogrio",
        "fiona",
        "pyproj",
        "shapely",
        "networkx",
        "jsonschema",
        "PyYAML",
    ):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    # The recipe also runs from source checkouts with no installed distribution.
    for name in (
        "netlab",
        "netlab_model",
        "netlab_topogen",
        "ngraph",
        "netgraph_core",
    ):
        spec = find_spec(name)
        if spec is None or spec.origin is None:
            continue
        root = Path(spec.origin)
        if spec.submodule_search_locations is not None:
            root = root.parent
            packages[name + "-files"] = _key(
                [
                    [path.relative_to(root).as_posix(), _hash_file(path)]
                    for path in sorted(root.rglob("*"))
                    if path.suffix in {".py", ".so", ".pyd", ".json", ".yaml", ".yml"}
                    and path.is_file()
                ]
            )
        else:
            packages[name + "-files"] = _hash_file(root)
    # Core's extension can lie outside its package.
    packages["netgraph_core-extensions"] = [
        _hash_file(Path(path)) for path in netgraph_core.import_files()[1:]
    ]
    return packages


def _model_digest(model: Model) -> str:
    from netlab_model import write_model

    return _digest(write_model(model, compact=True).encode("utf-8"))


class _Checkpoints:
    def __init__(
        self,
        directory: Path,
        work: Path,
        model: Model,
        start_files: Sequence[dict],
        recipe: Sequence[Mapping[str, Mapping[str, object]]],
        staged: Sequence[Mapping[str, Mapping[str, object]]],
        steps: Mapping[str, Step],
        max_rows: int | None,
    ):
        self.directory = directory
        self.work = work
        self.start = _model_digest(model)
        key = _key([_packages(), self.start, start_files, max_rows])
        self.keys: list[str] = []
        self.requests: list[tuple[str, dict, dict[str, str]]] = []
        digests: dict[Path, str] = {}
        for entry, copied in zip(recipe, staged, strict=True):
            ((name, written),) = entry.items()
            files = {}
            for key_name in steps[name].files:
                if isinstance(path := copied[name].get(key_name), str):
                    file = Path(path)
                    if file not in digests:
                        digests[file] = _hash_file(file)
                    files[key_name] = digests[file]
            params = {
                name: value for name, value in written.items() if name not in files
            }
            key = _key([key, name, written, files])
            self.keys.append(key)
            self.requests.append((name, params, files))

    def _file(self, key: str) -> Path:
        return self.directory / (key.removeprefix("sha256:") + ".zip")

    def read(
        self, index: int, previous: Sequence[StepRecord]
    ) -> tuple[Model, tuple[StepRecord, ...]] | None:
        from netlab_model import Refused, load_model
        from netlab_topogen import check_records

        path = self._file(self.keys[index])
        try:
            with ZipFile(path) as archive:
                if sorted(archive.namelist()) != ["checkpoint.json", "model.zip"]:
                    return None
                key, trace = json.loads(archive.read("checkpoint.json"))
                if (
                    key != self.keys[index]
                    or not isinstance(trace, list)
                    or len(trace) != index + 1
                ):
                    return None
                check_records(trace)
                if trace[0]["input_digest"] != self.start or not _same_typed(
                    trace[:-1], list(previous)
                ):
                    return None
                last = trace[-1]
                name, params, files = self.requests[index]
                if (
                    last["name"] != name
                    or not _same_typed(last["parameters"], params)
                    or last["input_digests"] != files
                ):
                    return None
                model_path = self.work / "read.model"
                with archive.open("model.zip") as data, model_path.open("wb") as out:
                    shutil.copyfileobj(data, out)
            model = load_model(model_path)
            if _model_digest(model) == last["output_digest"]:
                return model, tuple(cast(list["StepRecord"], trace))
        except (
            OSError,
            ValueError,
            UnicodeError,
            BadZipFile,
            Refused,
            TypeError,
            KeyError,
        ):
            return None
        return None

    def save(self, model: Model, trace: list[StepRecord]) -> None:
        from netlab_model import save_model

        key = self.keys[len(trace) - 1]
        payload = self.work / "write.model"
        save_model(model, payload)
        temporary = self.work / "step.zip"
        with ZipFile(temporary, "w") as archive:
            archive.writestr(
                "checkpoint.json", json.dumps([key, trace], allow_nan=False)
            )
            archive.write(payload, "model.zip")
        os.replace(temporary, self._file(key))
