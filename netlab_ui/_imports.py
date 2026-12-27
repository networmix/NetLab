"""Bound the files that the local workspace accepts into a project."""

from base64 import b64decode
from binascii import Error as Base64Error
from copy import copy
from io import BytesIO
from json import loads
from stat import S_IFDIR, S_IFMT, S_IFREG
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile
from zlib import error as CompressionError

from ._project_files import MAX_SOURCE
from .errors import WorkspaceError

MAX_UPLOAD = 8 * 1024**2
MAX_UPLOAD_BODY = 4 * ((MAX_UPLOAD + 2) // 3) + 32 * 1024
_MAX_UNPACKED = 64 * 1024**2
_MAX_MEMBERS = 2_000
_CHUNK = 64 * 1024


def _too_large(message: str) -> WorkspaceError:
    return WorkspaceError(message, code="too_large", status=413)


def _check_archive(data: bytes) -> None:
    try:
        with ZipFile(BytesIO(data)) as archive:
            entries = archive.infolist()
            if len(entries) > _MAX_MEMBERS:
                raise _too_large("The ZIP has too many entries.")
            if sum(entry.file_size for entry in entries) > _MAX_UNPACKED:
                raise _too_large("The unpacked ZIP is too large.")
            names: set[str] = set()
            for entry in entries:
                name = entry.orig_filename
                parts = name.removesuffix("/").split("/")
                kind = S_IFMT(entry.external_attr >> 16)
                if (
                    any(part in {"", ".", ".."} for part in parts)
                    or any(ch in name for ch in ("\\", ":"))
                    or not name.isprintable()
                    or kind not in (0, S_IFDIR if entry.is_dir() else S_IFREG)
                    or (entry.is_dir() and entry.file_size != 0)
                    or "/".join(parts) in names
                ):
                    raise WorkspaceError("The ZIP contains an unsafe entry.")
                names.add("/".join(parts))
                if entry.flag_bits & 1 or entry.compress_type not in (
                    ZIP_STORED,
                    ZIP_DEFLATED,
                ):
                    raise WorkspaceError(
                        "Use an unencrypted ZIP with stored or deflated entries."
                    )
                # ZipExtFile normally stops at the declared size. Read one
                # byte beyond it so a forged small size cannot truncate the check.
                probe = copy(entry)
                probe.file_size += 1
                read = 0
                with archive.open(probe) as member:
                    while block := member.read(_CHUNK):
                        read += len(block)
                        if read > entry.file_size:
                            raise WorkspaceError(
                                "A ZIP entry exceeds its declared size."
                            )
                if read != entry.file_size:
                    raise WorkspaceError("A ZIP entry has an incorrect declared size.")
    except (
        BadZipFile,
        CompressionError,
        EOFError,
        NotImplementedError,
        ValueError,
    ) as error:
        if isinstance(error, WorkspaceError):
            raise
        raise WorkspaceError(
            "The ZIP is invalid or has an incorrect declared size."
        ) from error


def upload_bytes(suffix: str, encoded: object) -> bytes:
    if suffix not in {".csv", ".json", ".zip", ".gml"}:
        raise WorkspaceError(
            "Choose a CSV, JSON, ZIP or GML file.", code="media_type", status=415
        )
    limit = MAX_SOURCE if suffix == ".json" else MAX_UPLOAD
    if not isinstance(encoded, str):
        raise WorkspaceError("Expected base64-encoded file contents.")
    if len(encoded) > 4 * ((limit + 2) // 3):
        raise _too_large("The file is too large.")
    try:
        data = b64decode(encoded, validate=True)
    except (Base64Error, ValueError) as error:
        raise WorkspaceError("Expected base64-encoded file contents.") from error
    if len(data) > limit:
        raise _too_large("The file is too large.")
    if suffix == ".zip":
        _check_archive(data)
    else:
        try:
            text = data.decode("utf-8-sig")
            if "\x00" in text:
                raise ValueError("Unexpected NUL")
            if suffix == ".json":
                loads(text)
        except (ValueError, RecursionError) as error:
            raise WorkspaceError(
                "The file is not valid UTF-8 text in the selected format."
            ) from error
    return data
