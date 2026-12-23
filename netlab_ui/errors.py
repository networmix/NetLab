"""Diagnostics shared by the workspace and its HTTP transport."""

from collections.abc import Sequence
from pathlib import Path


class WorkspaceError(ValueError):
    """A safe, user-facing workspace refusal."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "invalid",
        issues: Sequence[object] | None = None,
        status: int = 400,
        opening_lost: bool = False,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.issues = list(issues) if issues is not None else []
        self.status = status
        self.opening_lost = opening_lost

    def for_file(self, path: Path, *, size: int | None = None) -> "WorkspaceError":
        if str(path) in self.message:
            return self
        label = str(path) if size is None else f"{path} ({size} bytes)"
        return WorkspaceError(
            f"{label}: {self.message}",
            code=self.code,
            issues=self.issues,
            status=self.status,
            opening_lost=self.opening_lost,
        )
