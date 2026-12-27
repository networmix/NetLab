"""Diagnostics shared by the workspace and its HTTP transport."""

from collections.abc import Sequence
from pathlib import Path

LINK_LOADS_SIZE_HINT = " Filter by Case, Variant or Link to read fewer directions."


class WorkspaceError(ValueError):
    """A refusal whose message can be shown to the user as it is."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "invalid",
        issues: Sequence[object] | None = None,
        status: int = 400,
        files: tuple[Path, ...] = (),
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.issues = list(issues) if issues is not None else []
        self.status = status
        self.files = files

    def for_file(self, path: Path, *, size: int | None = None) -> "WorkspaceError":
        if path in self.files:
            return self
        label = str(path) if size is None else f"{path} ({size} bytes)"
        return WorkspaceError(
            f"{label}: {self.message}",
            code=self.code,
            issues=self.issues,
            status=self.status,
            files=(path, *self.files),
        )
