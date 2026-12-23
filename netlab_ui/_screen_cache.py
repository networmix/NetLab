"""Reusable screen readings beside their checked run records."""

from __future__ import annotations

import json

from ._project_files import Artifact, ProjectFiles, Relative, digest
from .errors import WorkspaceError

_FORMAT = "netlab-screen-summary/1"
_LIMIT = 64 * 1024 * 1024


def _sidecar(artifact: Artifact) -> Relative:
    return (*artifact.relative[:-1], artifact.relative[-1] + ".screen-summary")


def read_summary(
    artifact: Artifact, settings: str, revision: str | None, receipt: str | None
) -> dict | None:
    try:
        files = ProjectFiles(artifact.root)
        try:
            if files.identity != artifact.identity:
                return None
            data = files.read(_sidecar(artifact), _LIMIT, parent=artifact.parent)
        finally:
            files.close()
        header, payload = data.split(b"\n", 1)
        if json.loads(header) != [_FORMAT, settings, digest(payload)]:
            return None
        summary = json.loads(payload)
        file_sha = summary["_file_sha256"]
        if (
            (revision is not None and revision != file_sha)
            or (receipt is not None and receipt != summary["revision"])
            or not isinstance(summary["row"], str)
            or not isinstance(summary["observations"], list)
            or artifact.read() != file_sha
        ):
            return None
    except (OSError, WorkspaceError, ValueError, KeyError, TypeError):
        return None
    return summary


def write_summary(artifact: Artifact, settings: str, payload: bytes) -> None:
    header = json.dumps([_FORMAT, settings, digest(payload)]).encode()
    data = header + b"\n" + payload
    if len(data) > _LIMIT:
        return
    try:
        files = ProjectFiles(artifact.root)
        try:
            if files.identity != artifact.identity:
                return
            artifact.check()
            sidecar = _sidecar(artifact)
            try:
                previous = files.read(sidecar, _LIMIT, parent=artifact.parent)
            except FileNotFoundError:
                previous = None
            except WorkspaceError:
                # Atomic creation still verifies the parent and will leave an
                # existing nonregular entry alone.
                previous = None
            if previous != data:
                files.save(
                    sidecar,
                    data,
                    digest(previous) if previous is not None else None,
                    parent=artifact.parent,
                    existing_limit=_LIMIT,
                )
        finally:
            files.close()
    except (OSError, WorkspaceError):
        # A read-only directory or a concurrent writer does not affect the answer.
        return
