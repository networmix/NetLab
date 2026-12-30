"""The HTTP server of the workspace: its fixed routes on the loopback address."""

import http.client
import io
import json
import re
import secrets
import socket
import sys
import threading
import time
import traceback
from collections.abc import Callable, Iterator
from contextlib import suppress
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from importlib.resources.abc import Traversable
from pathlib import PurePosixPath
from select import select
from socketserver import TCPServer
from typing import Any, Protocol, cast

from ._editor_reply import MAX_VIEW_BYTES, editor_json
from ._inspection import MAX_STUDY_BYTES
from .errors import LINK_LOADS_SIZE_HINT, WorkspaceError

_HEAD_LIMIT = 64 * 1024
_BODY_LIMIT = 32 * 1024
_TEXT_LIMIT = 2 * 1024 * 1024
_EDITOR_LIMIT = 2 * _TEXT_LIMIT + _BODY_LIMIT
_TIMEOUT = 5.0
_HEARTBEAT = 1.0
# A browser opens six at once, and a page that was left can hold its own for seconds.
_CONNECTIONS = 24
_STREAMS = 2
_CSP = (
    "default-src 'none'; script-src 'self'; style-src 'self'; "
    "img-src 'self'; connect-src 'self'; base-uri 'none'; "
    "frame-ancestors 'none'; form-action 'none'"
)
_STYLE_NONCE = b"__NETLAB_STYLE_NONCE__"
_ASSET_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".json": "application/json",
    ".txt": "text/plain; charset=utf-8",
    ".svg": "image/svg+xml",
}
_ID = r"[A-Za-z0-9_.~-]+"
_JOB_PATH = re.compile(rf"/api/v1/jobs/({_ID})/(events|cancel)")
_JSON_TYPE = re.compile(
    r'application/json(?:\s*;\s*charset\s*=\s*(?:"utf-8"|utf-8))?', re.I
)
_POST_ROUTES = {
    "/api/v1/screens/study": "screen_study",
    "/api/v1/screens/network-interest": "screen_network_interest",
    "/api/v1/screens/variants": "screen_variants",
    "/api/v1/screens/record": "screen_record",
    "/api/v1/screens/compare": "screen_compare",
    "/api/v1/screens/inputs": "screen_inputs",
    "/api/v1/screens/model-differences": "model_differences",
    "/api/v1/screens/run": "screen_run",
    "/api/v1/screens/table": "screen_table",
    "/api/v1/files": "refresh_files",
    "/api/v1/related": "resolve_related",
    "/api/v1/results": "result_files",
    "/api/v1/open": "open_file",
    "/api/v1/inspection/cancel": "cancel_inspection",
    "/api/v1/source": "source",
    "/api/v1/input": "input_revision",
    "/api/v1/preview/drawing": "preview_drawing",
    "/api/v1/preview/variants": "preview_variants",
    "/api/v1/preview/changes": "preview_changes",
    "/api/v1/preview/over-time": "preview_over_time",
    "/api/v1/preview/over-time/check": "check_over_time",
    "/api/v1/preview/over-time/check/state": "checked_over_time",
    "/api/v1/preview/row": "preview_row",
    "/api/v1/preview/file": "preview_file",
    "/api/v1/preview/routes": "preview_cable_routes",
    "/api/v1/preview/build": "build_steps",
    "/api/v1/preview/build/state": "step_build",
    "/api/v1/preview/build/cancel": "cancel_step_build",
    "/api/v1/save": "save",
    "/api/v1/import-list": "import_list",
    "/api/v1/jobs": "start",
}
_EDITOR_ROUTES = {
    "/api/v1/preview/drawing",
    "/api/v1/preview/variants",
    "/api/v1/preview/changes",
    "/api/v1/preview/over-time",
    "/api/v1/preview/over-time/check",
    "/api/v1/preview/row",
    "/api/v1/preview/routes",
    "/api/v1/preview/build",
    "/api/v1/save",
    "/api/v1/import-list",
}
_INSPECTIONS = {
    "preview_drawing",
    "preview_variants",
    "preview_cable_routes",
    "preview_file",
    "preview_over_time",
    "check_over_time",
}
"""What a page can stop by the ID that it gives."""
_TERMINAL = {"cancelled", "completed", "failed"}

Assets = dict[str, tuple[str, bytes]]
JsonObject = dict[str, Any]
_ServerRequest = socket.socket | tuple[bytes, socket.socket]


class Workspace(Protocol):
    def project_view(self) -> JsonObject: ...
    def screen_study(
        self, body: object, *, abandoned: Callable[[], bool] | None = None
    ) -> JsonObject: ...
    def screen_table(
        self, body: object, *, abandoned: Callable[[], bool] | None = None
    ) -> JsonObject: ...
    def screen_record(
        self, body: object, *, abandoned: Callable[[], bool]
    ) -> JsonObject: ...
    def screen_compare(
        self, body: object, *, abandoned: Callable[[], bool]
    ) -> JsonObject: ...
    def screen_run(
        self, body: object, *, abandoned: Callable[[], bool]
    ) -> JsonObject: ...
    def job_snapshot(
        self,
        job_id: str,
        /,
        *,
        after: int | None = None,
        timeout: float = 0,
        changes: bool = False,
    ) -> JsonObject | None: ...
    def cancel(self, job_id: str, /) -> JsonObject: ...
    def close(self) -> None: ...


def _packaged(directory: Traversable, prefix: str = "") -> Iterator[tuple[str, bytes]]:
    for entry in directory.iterdir():
        name = prefix + entry.name
        if entry.is_dir():
            yield from _packaged(entry, f"{name}/")
        elif name in {"index.html", "netlab.svg"} or PurePosixPath(name).suffix in {
            ".js",
            ".css",
            ".json",
            ".txt",
        }:
            yield name, entry.read_bytes()


def load_assets() -> Assets:
    """Load the packaged application assets once at startup."""
    from netlab_model import fields

    from netlab import builtin_steps
    from netlab.views import world_outline

    language = json.dumps([asdict(one) for one in fields()], separators=(",", ":"))
    outline = json.dumps(world_outline(), separators=(",", ":")).encode("ascii")
    quantities = files("netlab").joinpath("quantity.json").read_bytes()
    steps = {
        name: {"options": step.option_names(), "files": step.files}
        for name, step in builtin_steps().items()
    }
    assets = {
        "/netlab/quantity.json": (_ASSET_TYPES[".json"], quantities),
        "/netlab/recipe-steps.json": (
            _ASSET_TYPES[".json"],
            json.dumps(steps, separators=(",", ":")).encode("ascii"),
        ),
        "/netlab/world.json": (_ASSET_TYPES[".json"], outline),
        "/netlab/fields.json": (_ASSET_TYPES[".json"], language.encode("ascii")),
    }
    for name, content in _packaged(files("netlab_ui").joinpath("static")):
        route = "/" if name == "index.html" else f"/static/{name}"
        assets[route] = (_ASSET_TYPES[PurePosixPath(name).suffix], content)
    if "/" not in assets:
        raise FileNotFoundError("NetLab UI index.html is missing from the installation")
    return assets


class _DeadlineInput(io.RawIOBase):
    def __init__(self, connection: socket.socket):
        super().__init__()
        self.connection = connection
        self.deadline = time.monotonic() + _TIMEOUT

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> int:
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError
        self.connection.settimeout(remaining)
        return self.connection.recv_into(buffer)


class _RequestHead(io.BufferedReader):
    def __init__(self, connection: socket.socket):
        super().__init__(_DeadlineInput(connection))
        self.remaining = _HEAD_LIMIT
        self.malformed = False

    def readline(self, size: int | None = -1, /) -> bytes:
        limit = self.remaining + 1
        line = super().readline(limit if size is None or size < 0 else min(size, limit))
        if len(line) > self.remaining:
            raise http.client.LineTooLong("request head")
        is_header = self.remaining != _HEAD_LIMIT
        self.remaining -= len(line)
        if not line.endswith(b"\r\n") or (is_header and line[:1] in (b" ", b"\t")):
            self.malformed = True
        return line


def _unique_keys(items: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("Duplicate JSON key")
    return result


def _finite_float(number: str) -> float:
    value = float(number)
    if not float("-inf") < value < float("inf"):
        raise ValueError("Nonfinite JSON number")
    return value


def _strict_json(data: str) -> Any:
    return json.loads(
        data,
        object_pairs_hook=_unique_keys,
        parse_float=_finite_float,
        parse_constant=_finite_float,
    )


def _json_bytes(obj: JsonObject) -> bytes:
    return json.dumps(obj, allow_nan=False, separators=(",", ":")).encode("utf-8")


def _log_failure(error: Exception) -> None:
    """Say which lines of NetLab the error passed.

    Its message, source lines and paths of files could hold project data.
    """
    if sys.stderr is None:
        return
    # The log can be closed. The answer does not depend on it.
    with suppress(Exception):
        places = [
            f"{module}:{line}"
            for frame, line in traceback.walk_tb(error.__traceback__)
            if (module := str(frame.f_globals.get("__name__"))).partition(".")[0]
            in {"netlab", "netlab_ui"}
        ]
        print(
            f"netlab ui: internal error {type(error).__name__} at {', '.join(places)}",
            file=sys.stderr,
            flush=True,
        )


class Handler(BaseHTTPRequestHandler):
    @property
    def _service(self) -> "LocalServer":
        return cast("LocalServer", self.server)

    def setup(self) -> None:
        self.connection = self.request
        self.rfile = self._head = _RequestHead(self.connection)
        self.wfile = self.connection.makefile("wb")
        self._started = False

    def finish(self) -> None:
        try:
            super().finish()
        except OSError:
            # A disconnected peer may reject the buffered response on close.
            self.rfile.close()

    def log_message(self, format: str, *args: Any) -> None:
        # Request targets and unexpected client data are never written to logs.
        pass

    def handle_one_request(self) -> None:
        self.close_connection = True
        self.command = ""
        self.requestline = ""
        self.request_version = "HTTP/1.0"
        try:
            self.raw_requestline = self.rfile.readline(_HEAD_LIMIT + 1)
            if self.raw_requestline and self.parse_request():
                self._dispatch()
        except http.client.LineTooLong:
            self.send_error(431)
        except OSError:
            # Timeouts and peer disconnects terminate this one connection.
            pass

    def send_error(
        self, code: int, message: str | None = None, explain: str | None = None
    ) -> None:
        if self.request_version == "HTTP/0.9":
            self.request_version = "HTTP/1.0"
        self._error(code, "invalid_http", HTTPStatus(code).phrase)

    def _headers(
        self, status: int, mime: str, length: int | None, *, style_nonce: str = ""
    ) -> None:
        self.connection.settimeout(_TIMEOUT)
        self._started = True
        self.send_response(status)
        self.send_header("Connection", "close")
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        policy = _CSP
        if style_nonce:
            policy = policy.replace(
                "style-src 'self';", f"style-src 'self' 'nonce-{style_nonce}';"
            )
        self.send_header("Content-Security-Policy", policy)
        if length is not None:
            self.send_header("Content-Length", str(length))

    def _send(
        self,
        status: int,
        mime: str,
        body: bytes,
        *,
        allow: str | None = None,
        style_nonce: str = "",
        filename: str | None = None,
    ) -> None:
        self._headers(status, mime, len(body), style_nonce=style_nonce)
        if allow is not None:
            self.send_header("Allow", allow)
        if filename is not None:
            self.send_header(
                "Content-Disposition", f'attachment; filename="{filename}"'
            )
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)
        self.wfile.flush()

    def _json(
        self,
        status: int,
        obj: JsonObject,
        *,
        allow: str | None = None,
        limit: int | None = None,
        editor: bool = False,
        size_hint: str = "",
    ) -> None:
        payload = editor_json(obj) if editor else _json_bytes(obj)
        limit = MAX_VIEW_BYTES if limit is None else limit
        if len(payload) > limit:
            self._error(
                413,
                "too_large",
                f"The view is {len(payload)} bytes. Its display limit is {limit} bytes.{size_hint}",
            )
            return
        self._send(status, "application/json; charset=utf-8", payload, allow=allow)

    def _error(
        self,
        status: int,
        code: str,
        message: str,
        *,
        issues: list[object] | None = None,
        allow: str | None = None,
    ) -> None:
        error: JsonObject = {"code": code, "message": message, "issues": issues or []}
        self._json(status, {"error": error}, allow=allow)

    def _dispatch(self) -> None:
        if (
            self.request_version not in {"HTTP/1.0", "HTTP/1.1"}
            or self._head.malformed
            or self.headers.defects
            or self.requestline.split()[1] != self.path
        ):
            self.send_error(400)
            return
        origins = self.headers.get_all("Origin", [])
        if (
            self.headers.get_all("Host") != [self._service.authority]
            or (origins and origins != [self._service.origin])
            or (self.command == "POST" and origins != [self._service.origin])
        ):
            self._error(403, "forbidden", "Request origin is not allowed")
            return

        api = self.path.startswith("/api/")
        if api:
            auth = self.headers.get_all("Authorization", [])
            if (
                len(auth) != 1
                or not auth[0].isascii()
                or not secrets.compare_digest(auth[0], f"Bearer {self._service.token}")
            ):
                self._error(403, "forbidden", "Workspace authorization required")
                return

        try:
            if any(
                name in self.headers
                for name in ("Transfer-Encoding", "Content-Encoding", "Expect")
            ) or (
                self.command != "POST"
                and self.headers.get_all("Content-Length", []) not in ([], ["0"])
            ):
                raise WorkspaceError("Invalid request framing")
            asset = self._service.assets.get(self.path)
            if asset is not None:
                if self.command == "GET":
                    mime, body = asset
                    if self.path == "/":
                        nonce = secrets.token_urlsafe(24)
                        self._send(
                            200,
                            mime,
                            body.replace(_STYLE_NONCE, nonce.encode("ascii")),
                            style_nonce=nonce,
                        )
                    else:
                        self._send(200, *asset)
                else:
                    self._method("GET")
            elif api:
                self._api()
            else:
                self._error(404, "not_found", "Resource not found")
        except TimeoutError:
            raise
        except WorkspaceError as error:
            if not self._started:
                self._error(
                    error.status,
                    error.code,
                    error.message,
                    issues=error.issues,
                )
        except Exception as error:
            if not self._started:
                try:
                    self._error(500, "internal", "NetLab could not do this.")
                finally:
                    _log_failure(error)

    def _method(self, allowed: str) -> None:
        self._error(
            405, "method_not_allowed", "Request method is not allowed", allow=allowed
        )

    def _api(self) -> None:
        workspace = self._service.workspace
        job = _JOB_PATH.fullmatch(self.path)
        action = _POST_ROUTES.get(self.path)
        project = self.path == "/api/v1/project"

        if project or (job is not None and job[2] == "events"):
            if self.command != "GET":
                self._method("GET")
            elif project:
                self._json(200, workspace.project_view())
            elif job is not None:
                self._events(job[1])
        elif action is not None or job is not None:
            if self.command != "POST":
                self._method("POST")
                return
            editor = self.path in _EDITOR_ROUTES
            body = self._body(_EDITOR_LIMIT if editor else _BODY_LIMIT, editor=editor)
            if action in _INSPECTIONS:
                inspections = self.headers.get_all("X-NetLab-Inspection", [])
                if len(inspections) > 1:
                    raise WorkspaceError("Expected a single inspection ID")
                self._json(
                    200,
                    getattr(workspace, action)(
                        body, inspection=inspections[0] if inspections else None
                    ),
                    limit=MAX_STUDY_BYTES if action == "preview_drawing" else None,
                )
            elif action == "screen_table":
                result = workspace.screen_table(body, abandoned=self._client_left)
                if "csv" in result:
                    name = result.get("filename_stem", result["table"])
                    if reasons := result["csv_reasons"]:
                        name = "-".join((name, "partial", *reasons))
                    self._send(
                        200,
                        "text/csv; charset=utf-8",
                        result["csv"].encode("utf-8"),
                        filename=f"{name}.csv",
                    )
                else:
                    self._json(
                        200,
                        result,
                        size_hint=LINK_LOADS_SIZE_HINT
                        if body.get("table") == "link_loads"
                        else "",
                    )
            elif action == "screen_study":
                self._json(
                    200,
                    workspace.screen_study(body, abandoned=self._client_left),
                    limit=MAX_STUDY_BYTES,
                )
            elif action == "screen_run":
                result = workspace.screen_run(body, abandoned=self._client_left)
                if "csv" in result:
                    self._send(
                        200,
                        "text/csv; charset=utf-8",
                        result["csv"].encode("utf-8"),
                        filename=result["filename"],
                    )
                else:
                    self._json(200, result)
            elif action in {"screen_compare", "screen_record", "screen_variants"}:
                inspect = getattr(workspace, action)
                self._json(200, inspect(body, abandoned=self._client_left))
            elif action is not None:
                self._json(
                    200,
                    getattr(workspace, action)(body),
                    editor=action in {"save", "source", "start"},
                )
            elif job is not None:
                if body:
                    raise WorkspaceError("Cancellation requires an empty JSON object")
                self._json(200, workspace.cancel(job[1]))
        else:
            self._error(404, "not_found", "Resource not found")

    def _client_left(self) -> bool:
        connection = self.connection
        if not isinstance(connection, socket.socket):
            return False
        # One request per connection. Peek for EOF without reading any client data.
        try:
            readable, _, _ = select((connection,), (), (), 0)
            return bool(readable) and not connection.recv(1, socket.MSG_PEEK)
        except OSError:
            return True

    def _body(self, limit: int, *, editor: bool) -> JsonObject:
        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) != 1 or re.fullmatch(r"[0-9]+", lengths[0]) is None:
            raise WorkspaceError("A single decimal Content-Length is required")
        length = lengths[0].lstrip("0") or "0"
        maximum = str(limit)
        if (len(length), length) > (len(maximum), maximum):
            raise WorkspaceError(
                "Request body is too large", code="too_large", status=413
            )
        types = self.headers.get_all("Content-Type", [])
        if len(types) != 1 or _JSON_TYPE.fullmatch(types[0]) is None:
            raise WorkspaceError(
                "Expected UTF-8 application/json", code="media_type", status=415
            )
        size = int(length)
        data = self.rfile.read(size)
        if len(data) != size:
            raise WorkspaceError("Incomplete request body")
        try:
            body = _strict_json(data.decode("utf-8"))
            if not isinstance(body, dict):
                raise ValueError("Expected a JSON object")
            text = body.get("text") if editor else None
            if isinstance(text, str) and len(text.encode("utf-8")) > _TEXT_LIMIT:
                raise WorkspaceError(
                    "Editor text is too large", code="too_large", status=413
                )
        except WorkspaceError:
            raise
        except (ValueError, RecursionError):
            raise WorkspaceError("Expected a valid UTF-8 JSON object") from None
        return body

    def _events(self, job_id: str) -> None:
        """Send all rows on connect, then changed rows only, even when the job ends."""
        if not self._service.streams.acquire(blocking=False):
            self._error(503, "busy", "Progress streams are busy")
            return
        try:
            workspace = self._service.workspace
            state = workspace.job_snapshot(job_id)
            if state is None:
                self._error(404, "not_found", "Job not found")
                return
            first = _json_bytes(state)
            self._headers(200, "text/event-stream; charset=utf-8", None)
            self.end_headers()
            self.wfile.write(b"data: " + first + b"\n\n")
            self.wfile.flush()
            while (
                state["status"] not in _TERMINAL and not self._service.closing.is_set()
            ):
                newer = workspace.job_snapshot(
                    job_id, after=state["revision"], timeout=_HEARTBEAT, changes=True
                )
                if self._service.closing.is_set():
                    break
                if newer is None or newer["revision"] <= state["revision"]:
                    self.wfile.write(b": idle\n\n")
                else:
                    self.wfile.write(b"data: " + _json_bytes(newer) + b"\n\n")
                    state = newer
                self.wfile.flush()
        finally:
            self._service.streams.release()


class LocalServer(ThreadingHTTPServer):
    """Use one IPv4 loopback listener with a bounded set of active connections."""

    request_queue_size = _CONNECTIONS

    def __init__(self, workspace: Workspace, assets: Assets):
        self.workspace = workspace
        self.assets = assets
        self.token = secrets.token_urlsafe(32)
        self.streams = threading.BoundedSemaphore(_STREAMS)
        self.closing = threading.Event()
        self._connections_changed = threading.Condition()
        self._connections: set[socket.socket] = set()
        try:
            super().__init__(("127.0.0.1", 0), Handler)
        except BaseException:
            if not self.closing.is_set():
                self.workspace.close()
            raise
        self.authority = f"127.0.0.1:{self.server_port}"
        self.origin = f"http://{self.authority}"

        from netlab.views import screen_cache

        screen_cache.prune_summaries()

    def server_bind(self) -> None:
        # HTTPServer also asks DNS for the name of the address, which nothing here
        # uses and which can take half a minute.
        TCPServer.server_bind(self)
        self.server_name, self.server_port = "127.0.0.1", self.server_address[1]

    def process_request(
        self, request: _ServerRequest, client_address: tuple[str, int]
    ) -> None:
        # HTTPServer accepts TCP sockets. The mix-in also types datagram requests.
        connection = cast(socket.socket, request)
        with self._connections_changed:
            admitted = (
                not self.closing.is_set() and len(self._connections) < _CONNECTIONS
            )
            if admitted:
                self._connections.add(connection)
        if not admitted:
            with suppress(OSError):
                connection.setblocking(False)
                connection.sendall(
                    b"HTTP/1.0 503 Service Unavailable\r\n"
                    b"Cache-Control: no-store\r\nConnection: close\r\n"
                    b"Content-Length: 0\r\n\r\n"
                )
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.shutdown_request(request)
            raise

    def shutdown_request(self, request: _ServerRequest) -> None:
        try:
            super().shutdown_request(request)
        finally:
            with self._connections_changed:
                self._connections.discard(cast(socket.socket, request))
                self._connections_changed.notify_all()

    def handle_error(self, request: object, client_address: object) -> None:
        # socketserver's default traceback could expose project data.
        pass

    def server_close(self) -> None:
        with self._connections_changed:
            if self.closing.is_set():
                return
            self.closing.set()
            for connection in self._connections:
                with suppress(OSError):
                    connection.shutdown(socket.SHUT_RDWR)
        try:
            super().server_close()
        finally:
            try:
                self.workspace.close()
            finally:
                with self._connections_changed:
                    self._connections_changed.wait_for(lambda: not self._connections)
