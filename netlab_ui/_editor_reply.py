"""The byte budget shared by the draft worker, save preflight and HTTP replies."""

from json import dumps

from .errors import WorkspaceError

MAX_VIEW_BYTES = 4 * 1024 * 1024


def editor_json(value: dict) -> bytes:
    return dumps(
        value, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode("utf-8", "backslashreplace")


def require_editor_reply(value: dict) -> None:
    size = len(editor_json(value))
    if size > MAX_VIEW_BYTES:
        raise WorkspaceError(
            f"The view is {size} bytes. Its display limit is {MAX_VIEW_BYTES} bytes.",
            code="too_large",
            status=413,
        )
