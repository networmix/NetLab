"""Exercise the HTTP handler and launcher without opening a listener."""

import importlib
import io
import json
import re
import signal
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from importlib.resources import files
from pathlib import Path
from selectors import EVENT_READ, DefaultSelector
from socket import SHUT_WR, socket, socketpair
from subprocess import PIPE, Popen
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock

import pytest
from netlab_model import fields

from netlab.cli import main
from netlab_ui import _launch, server
from netlab_ui.errors import WorkspaceError

HOST = "127.0.0.1:23456"
ORIGIN = f"http://{HOST}"
TOKEN = "test-token"
AUTH = f"Host: {HOST}\r\nAuthorization: Bearer {TOKEN}"
SNAPSHOT = {"id": "job", "revision": 3, "status": "running", "rows": [], "reason": None}


class Workspace:
    def __init__(self):
        self.calls = []
        self.failure = None

    def project_view(self):
        self.calls.append(("project",))
        if self.failure:
            raise self.failure
        return {"rows": [{"id": "shared"}]}

    def screen_record(self, body, *, abandoned):
        assert not abandoned()
        self.calls.append(("record", body))
        return {"lost": {"exact": "9007199254740993/1", "approx": None, "unit": None}}

    def input_revision(self, body):
        self.calls.append(("input", body))
        if body["id"] != "step-file":
            raise WorkspaceError("Unknown input", code="not_found", status=404)
        return {"id": "step-file", "revision": "a" * 64}

    def cancel_inspection(self, body):
        self.calls.append(("cancel_inspection", body))
        return {}

    def preview_drawing(self, body, *, inspection):
        self.calls.append(("preview_drawing", body, inspection))
        return {}

    def preview_variants(self, body, *, inspection):
        self.calls.append(("preview_variants", body, inspection))
        return {}

    def preview_cable_routes(self, body, *, inspection):
        self.calls.append(("preview_cable_routes", body, inspection))
        return {}

    def start(self, body):
        self.calls.append(("start", body))
        return {"rows": []}

    def save(self, body):
        self.calls.append(("save", body))
        return {"id": "model", "revision": "next"}

    def job_snapshot(self, job_id, *, after=None, timeout=0, changes=False):
        self.calls.append(("snapshot", job_id, after, timeout, changes))
        if after is None:
            return dict(SNAPSHOT)
        state = {**SNAPSHOT, "revision": 4, "status": "completed"}
        if changes:
            state["changed_rows"] = state.pop("rows")
        return state

    def cancel(self, job_id):
        self.calls.append(("cancel", job_id))
        return {**SNAPSHOT, "status": "cancelling"}

    def close(self):
        self.calls.append(("close",))


class MemoryOutput(io.BytesIO):
    def close(self):
        # Keep the completed response readable by the test.
        pass


class MemoryConnection:
    def __init__(self, request):
        self.input = io.BytesIO(request)
        self.output = MemoryOutput()

    def recv_into(self, buffer):
        return self.input.readinto(buffer)

    def settimeout(self, seconds):
        pass

    def makefile(self, mode, buffering=-1):
        assert mode == "wb"
        return self.output


@pytest.fixture
def service():
    return SimpleNamespace(
        workspace=Workspace(),
        assets={
            "/": ("text/html; charset=utf-8", b"<!doctype html>"),
            "/static/main.js": ("text/javascript; charset=utf-8", b"export {};"),
        },
        authority=HOST,
        origin=ORIGIN,
        token=TOKEN,
        closing=threading.Event(),
        streams=threading.BoundedSemaphore(2),
    )


def request(service, method, path, headers=AUTH, body=b""):
    connection = MemoryConnection(
        f"{method} {path} HTTP/1.1\r\n{headers}\r\n\r\n".encode() + body
    )
    server.Handler(
        cast(socket, connection), ("127.0.0.1", 1), cast(server.LocalServer, service)
    )
    raw = connection.output.getvalue()
    head, payload = raw.split(b"\r\n\r\n", 1)
    status, *fields = head.decode().split("\r\n")
    return (
        int(status.split()[1]),
        dict(field.split(": ", 1) for field in fields),
        payload,
    )


def post(service, path, body=b"{}", origin=ORIGIN, content_type="application/json"):
    return request(
        service,
        "POST",
        path,
        AUTH
        + f"\r\nOrigin: {origin}\r\nContent-Type: {content_type}"
        + f"\r\nContent-Length: {len(body)}",
        body,
    )


def test_saved_unicode_draft_with_yaml_error_can_be_reopened(service, tmp_path):
    from netlab_ui.workspace import open_workspace

    path = tmp_path / "model.yaml"
    path.write_text("network: {}\n", encoding="utf-8")
    text = ('# "\\\t' + "я" * 100 + "\n") * 7000 + "network: [\n"
    service.workspace = workspace = open_workspace(path)
    try:
        (entry,) = workspace.project_view()["files"]
        selection = {"id": entry["id"]}
        source = workspace.source(selection)
        body = json.dumps(
            {**selection, "revision": source["revision"], "text": text},
            ensure_ascii=False,
        ).encode()
        status, _, saved = post(service, "/api/v1/save", body)
        assert status == 200
        saved = json.loads(saved)
        assert saved["validation"]["code"] == "invalid"
        assert saved["text"] == path.read_text(encoding="utf-8") == text

        status, _, reopened = post(
            service, "/api/v1/source", json.dumps(selection).encode()
        )
        assert status == 200
        assert json.loads(reopened) == {
            key: value for key, value in saved.items() if key != "validation"
        }
    finally:
        workspace.close()


def test_save_reply_limit_includes_escaped_text_and_diagnostics(
    service, tmp_path, monkeypatch
):
    from netlab_ui import workspace as host

    path = tmp_path / "model.yaml"
    original = "network: {}\n"
    path.write_text(original, encoding="utf-8")
    service.workspace = workspace = host.open_workspace(path)
    try:
        (entry,) = workspace.project_view()["files"]
        source = workspace.source({"id": entry["id"]})

        inspect = host.inspect

        def invalid(operation, *args, **kwargs):
            if operation == "validate":
                raise WorkspaceError("Invalid draft. " * 100)
            return inspect(operation, *args, **kwargs)

        monkeypatch.setattr(host, "inspect", invalid)
        text = "\x01" * ((server.MAX_VIEW_BYTES - 512) // 6)
        body = json.dumps(
            {"id": source["id"], "revision": source["revision"], "text": text}
        ).encode()
        assert len(body) < server.MAX_VIEW_BYTES
        status, _, rejected = post(service, "/api/v1/save", body)
        assert status == 413
        assert json.loads(rejected)["error"]["code"] == "too_large"
        assert path.read_text(encoding="utf-8") == original
    finally:
        workspace.close()


@pytest.mark.parametrize(
    ("route", "cancelled"), [("record", False), ("record", True), ("run", False)]
)
@pytest.mark.parametrize("can_read", [False, True])
def test_case_attempts_reply_after_peer_eof(service, route, cancelled, can_read):
    entered, peer_closed = threading.Event(), threading.Event()
    observed = []

    def finish(abandoned=None):
        observed.append(abandoned() if abandoned else None)
        entered.set()
        assert peer_closed.wait(10)
        observed.append(abandoned() if abandoned else None)
        if cancelled:
            raise WorkspaceError(
                "The operation was cancelled.", code="cancelled", status=409
            )
        return {}

    def case(body, *, abandoned):
        return finish(abandoned)

    setattr(service.workspace, f"screen_{route}", case)
    peer, connection = socketpair()
    with peer, connection, ThreadPoolExecutor(max_workers=1) as pool:
        handler = pool.submit(
            server.Handler,
            connection,
            ("127.0.0.1", 1),
            cast(server.LocalServer, service),
        )
        try:
            peer.sendall(
                (
                    f"POST /api/v1/screens/{route} HTTP/1.1\r\n{AUTH}\r\n"
                    f"Origin: {ORIGIN}\r\nContent-Type: application/json\r\n"
                    "Content-Length: 2\r\n\r\n{}"
                ).encode()
            )
            assert entered.wait(10)
        finally:
            if can_read:
                peer.shutdown(SHUT_WR)
            else:
                peer.close()
            peer_closed.set()
        handler.result(10)
        if can_read:
            peer.settimeout(10)
            response = peer.recv(4096)
            assert response.split(b" ", 2)[1] == (b"409" if cancelled else b"200")
    assert observed == [False, True]


def test_asset_headers_and_fixed_paths(service):
    status, headers, body = request(service, "GET", "/static/main.js", f"Host: {HOST}")
    assert (status, body) == (200, b"export {};")
    assert headers["Content-Type"] == "text/javascript; charset=utf-8"
    assert headers["Cache-Control"] == "no-store"
    assert headers["X-Content-Type-Options"] == "nosniff"
    assert headers["Referrer-Policy"] == "no-referrer"
    policy = headers["Content-Security-Policy"]
    assert "default-src 'none'" in policy
    assert "frame-ancestors 'none'" in policy
    assert "object-src" not in policy or "object-src 'none'" in policy
    assert "unsafe-inline" not in policy and "unsafe-eval" not in policy
    assert not any(name.lower().startswith("access-control-") for name in headers)
    for path in (
        "/model.yaml",
        "/../app.js",
        "/%2e%2e/app.js",
        "//app.js",
        "/static/main.js?x=1",
    ):
        assert request(service, "GET", path)[0] in (400, 404)
    assert service.workspace.calls == []


def test_quantity_module_reads_only_the_shared_display_units(service):
    service.assets = server.load_assets()
    status, headers, body = request(service, "GET", "/netlab/quantity.json")
    assert status == 200 and headers["Content-Type"] == "application/json"
    assert body == files("netlab").joinpath("quantity.json").read_bytes()
    assert request(service, "GET", "/netlab/views.py")[0] == 404


def test_recipe_steps_publish_the_options_checked_by_topogen(service):
    from netlab import builtin_steps

    service.assets = server.load_assets()
    status, _, body = request(service, "GET", "/netlab/recipe-steps.json")
    assert status == 200
    steps = json.loads(body)
    assert steps == json.loads(
        json.dumps(
            {
                name: {"options": step.option_names(), "files": step.files}
                for name, step in builtin_steps().items()
            }
        )
    )
    assert "network" in steps["add"]["options"]
    assert {"file", "model"} <= set(steps["traffic"]["options"])
    assert steps["traffic"]["files"] == ["file"]


def test_outline_of_the_world_and_packaged_data_are_json(service):
    service.assets = server.load_assets()
    for path in (
        "/netlab/world.json",
        "/netlab/fields.json",
        "/static/map/cities.json",
    ):
        status, headers, body = request(service, "GET", path)
        assert (status, headers["Content-Type"]) == (200, "application/json")
        assert json.loads(body)


def test_the_fields_of_a_model_are_those_of_the_installed_language(service):
    service.assets = server.load_assets()
    _, _, body = request(service, "GET", "/netlab/fields.json")
    found = {one["path"]: one for one in json.loads(body)}
    assert set(found) == {one.path for one in fields()}
    assert found["demand.rate"]["unit"] == "rate"
    assert "shortest_paths" in found["domain.forwarding.routing"]["allowed"]


@pytest.mark.parametrize(
    "path",
    [
        "/next",
        "/next/",
        "/next/index.html",
        "/static/index.html",
        "/static/next/main.js",
        "/static/app.js",
    ],
)
def test_the_new_page_has_one_address(service, path):
    service.assets = server.load_assets()
    assert request(service, "GET", path)[0] == 404


def test_editor_style_nonce_is_unique_and_only_applied_to_the_document(service):
    path = "/"
    service.assets = server.load_assets()
    nonces = []
    for _ in range(2):
        status, headers, body = request(service, "GET", path)
        assert status == 200
        assert headers["Content-Length"] == str(len(body))
        assert headers["Content-Type"] == "text/html; charset=utf-8"
        script = re.search(rb'<script id="netlab-entry" nonce="([\w-]{32})"', body)
        assert script
        nonce = script[1].decode("ascii")
        directives = headers["Content-Security-Policy"].split("; ")
        assert f"style-src 'self' 'nonce-{nonce}'" in directives
        assert "script-src 'self'" in directives
        assert "default-src 'none'" in directives
        assert not any(
            "unsafe-inline" in part or "unsafe-eval" in part for part in directives
        )
        assert nonce != TOKEN
        nonces.append(nonce)
    assert nonces[0] != nonces[1]

    for name, mime in (
        ("model-editor.js", "text/javascript; charset=utf-8"),
        ("editor-line-endings.js", "text/javascript; charset=utf-8"),
        ("editor-syntax.js", "text/javascript; charset=utf-8"),
        ("editor-deps.js", "text/javascript; charset=utf-8"),
        ("editor.css", "text/css; charset=utf-8"),
    ):
        status, headers, body = request(service, "GET", f"/static/{name}")
        assert status == 200
        assert headers["Content-Type"] == mime
        assert "'nonce-" not in headers["Content-Security-Policy"]
        assert body


def test_packaged_favicon_is_served_as_svg(service, monkeypatch, tmp_path):
    mark = files("netlab_ui").joinpath("static", "netlab.svg").read_bytes()
    directory = tmp_path / "static"
    directory.mkdir()
    (directory / "index.html").write_bytes(b"<!doctype html>")
    (directory / "netlab.svg").write_bytes(mark)
    (directory / "other.svg").write_bytes(mark)
    monkeypatch.setattr(
        server,
        "files",
        lambda package: tmp_path if package == "netlab_ui" else files(package),
    )
    service.assets = server.load_assets()

    status, headers, body = request(service, "GET", "/static/netlab.svg")
    assert (status, headers["Content-Type"], body) == (200, "image/svg+xml", mark)
    assert request(service, "GET", "/static/other.svg")[0] == 404


@pytest.mark.parametrize(
    "headers",
    [
        f"Host: localhost:23456\r\nAuthorization: Bearer {TOKEN}",
        AUTH + f"\r\nHost: {HOST}",
        AUTH + "\r\nOrigin: https://unrelated.invalid",
        AUTH + f"\r\nOrigin: {ORIGIN}\r\nOrigin: {ORIGIN}",
        f"Host: {HOST}",
        f"Host: {HOST}\r\nAuthorization: Bearer wrong",
        AUTH + f"\r\nAuthorization: Bearer {TOKEN}",
    ],
)
def test_api_refuses_invalid_request_identity(service, headers, capsys):
    status, _, body = request(service, "GET", "/api/v1/project", headers)
    assert status == 403
    assert json.loads(body)["error"]["code"] == "forbidden"
    assert TOKEN.encode() not in body
    assert capsys.readouterr().err == ""
    assert service.workspace.calls == []
    status, _, body = request(service, "GET", "/api/v1/project")
    assert status == 200 and json.loads(body)["rows"] == [{"id": "shared"}]


def test_input_revision_uses_protected_write_route(service):
    path = "/api/v1/input"
    selector = {"id": "step-file"}
    body = json.dumps(selector).encode()
    anonymous = (
        f"Host: {HOST}\r\nOrigin: {ORIGIN}\r\nContent-Type: application/json"
        f"\r\nContent-Length: {len(body)}"
    )
    assert request(service, "POST", path, anonymous, body)[0] == 403
    assert post(service, path, body, origin="null")[0] == 403
    status, headers, _ = request(service, "GET", path)
    assert status == 405 and headers["Allow"] == "POST"
    assert service.workspace.calls == []

    status, _, reply = post(service, path, body)
    assert (status, json.loads(reply)) == (
        200,
        {"id": "step-file", "revision": "a" * 64},
    )
    status, _, reply = post(service, path, b'{"id":"unknown"}')
    assert status == 404 and json.loads(reply)["error"]["code"] == "not_found"
    assert service.workspace.calls == [
        ("input", selector),
        ("input", {"id": "unknown"}),
    ]


@pytest.mark.parametrize(
    ("fields", "body", "status"),
    [
        ("", b"{}", 400),
        ("Content-Length: 2\r\nContent-Length: 2", b"{}", 400),
        ("Content-Length: 2\r\nTransfer-Encoding: chunked", b"{}", 400),
        ("Content-Length: 2\r\nContent-Encoding: gzip", b"{}", 400),
        ("Content-Length: 4", b"{}", 400),
        ("Content-Length: +2", b"{}", 400),
        ("Content-Length: 32769", b"", 413),
        ("Content-Length: 999999999999999999999", b"", 413),
    ],
)
def test_framing_is_rejected_before_dispatch(service, fields, body, status):
    headers = AUTH + f"\r\nOrigin: {ORIGIN}\r\nContent-Type: application/json"
    if fields:
        headers += "\r\n" + fields
    assert (
        request(service, "POST", "/api/v1/screens/record", headers, body)[0] == status
    )
    assert service.workspace.calls == []


@pytest.mark.parametrize(
    "body",
    [
        b"{}",
        b'{"a":1,"a":2}',
        b'{"a":NaN}',
        b'{"a":1e999}',
        b'{"a":"\xff"}',
        b"[]",
        b"{",
    ],
)
def test_json_object_rules(service, body):
    status, _, _ = post(service, "/api/v1/screens/record", body)
    assert status == (200 if body == b"{}" else 400)
    assert len(service.workspace.calls) == (1 if body == b"{}" else 0)


def test_body_budgets_and_write_origin(service):
    body = b"{}" + b" " * (32 * 1024 - 2)
    assert post(service, "/api/v1/screens/record", body)[0] == 200
    assert post(service, "/api/v1/screens/record", body + b" ")[0] == 413
    assert post(service, "/api/v1/screens/record", origin="null")[0] == 403
    assert (
        request(
            service, "POST", "/api/v1/screens/record", AUTH + "\r\nContent-Length: 0"
        )[0]
        == 403
    )
    assert post(service, "/api/v1/screens/record", content_type="text/plain")[0] == 415
    editor_bytes = 2 * 1024 * 1024
    body = b'{"text":"' + b"x" * editor_bytes + b'"}'
    assert post(service, "/api/v1/save", body)[0] == 200
    assert len(service.workspace.calls[-1][1]["text"]) == editor_bytes
    assert post(service, "/api/v1/save", body[:-2] + b'x"}')[0] == 413
    assert len(service.workspace.calls) == 2


def test_head_budget_and_method_handling(service):
    large = "a" * 32768
    assert (
        request(service, "GET", "/api/v1/project", AUTH + "\r\nX-One: " + large)[0]
        == 200
    )
    headers = AUTH + "\r\nX-One: " + large + "\r\nX-Two: " + large
    assert request(service, "GET", "/api/v1/project", headers)[0] == 431
    status, fields, _ = request(service, "DELETE", "/api/v1/project")
    assert status == 405 and fields["Allow"] == "GET"
    assert request(service, "GET", "/api/v1/absent")[0] == 404
    assert service.workspace.calls == [("project",)]


def test_workspace_errors_and_unexpected_failures(service, capsys):
    issues = [{"message": "Source changed", "line": 2}]
    service.workspace.failure = WorkspaceError(
        "Source changed", code="changed", issues=issues, status=409
    )
    status, _, body = request(service, "GET", "/api/v1/project")
    assert status == 409
    assert json.loads(body) == {
        "error": {"code": "changed", "message": "Source changed", "issues": issues}
    }
    service.workspace.failure = RuntimeError("private project data")
    status, _, body = request(service, "GET", "/api/v1/project")
    assert status == 500
    assert json.loads(body)["error"]["code"] == "internal"
    assert b"private project data" not in body
    written = capsys.readouterr().err
    # Only the kind of the error and the lines of NetLab, without this test's own frame.
    line = r"netlab_ui\.server:[0-9]+"
    assert re.fullmatch(
        rf"netlab ui: internal error RuntimeError at {line}(, {line})*\n", written
    )
    service.workspace.failure = None
    assert request(service, "GET", "/api/v1/project")[0] == 200


@pytest.mark.parametrize("failure", [BrokenPipeError(), ValueError("closed"), None])
def test_an_unexpected_failure_is_answered_before_it_is_logged(
    service, monkeypatch, capsys, failure
):
    connection = MemoryConnection(
        f"GET /api/v1/project HTTP/1.1\r\n{AUTH}\r\n\r\n".encode()
    )
    seen = []

    def write(text):
        seen.append(connection.output.getvalue())
        raise failure

    log = failure and SimpleNamespace(write=write, flush=lambda: None)
    monkeypatch.setattr(sys, "stderr", log)
    service.workspace.failure = RuntimeError("private project data")
    server.Handler(
        cast(socket, connection), ("127.0.0.1", 1), cast(server.LocalServer, service)
    )
    answer = connection.output.getvalue()
    assert b" 500 " in answer and b"NetLab could not do this." in answer
    assert seen == ([answer] if failure else [])
    assert not capsys.readouterr().out


def test_event_reconnect_cancel_and_stream_capacity(service):
    path = "/api/v1/jobs/job/events"
    update = {**SNAPSHOT, "revision": 4, "status": "completed"}
    update["changed_rows"] = update.pop("rows")
    for _ in range(2):
        status, headers, body = request(service, "GET", path)
        assert status == 200
        assert headers["Content-Type"] == "text/event-stream; charset=utf-8"
        assert [
            json.loads(frame.removeprefix(b"data: "))
            for frame in body.split(b"\n\n")
            if frame
        ] == [SNAPSHOT, update]
    assert [call[:3] for call in service.workspace.calls] == [
        ("snapshot", "job", None),
        ("snapshot", "job", 3),
    ] * 2
    assert service.streams.acquire(blocking=False)
    assert service.streams.acquire(blocking=False)
    try:
        assert request(service, "GET", path)[0] == 503
        status, _, body = post(service, "/api/v1/jobs/job/cancel")
        assert status == 200 and json.loads(body)["status"] == "cancelling"
        assert service.workspace.calls[-1] == ("cancel", "job")
    finally:
        service.streams.release()
        service.streams.release()
    assert request(service, "GET", path)[0] == 200


def test_the_server_starts_without_a_name_lookup(monkeypatch):
    def lookup(*_):
        raise AssertionError("the server asked for the name of its address")

    monkeypatch.setattr("socket.getfqdn", lookup)
    with server.LocalServer(Mock(), Mock()) as listener:
        assert listener.server_port == listener.socket.getsockname()[1] > 0


def test_connection_capacity_recovers_after_close_and_start_failure(monkeypatch):
    admitted = []
    closed = []

    def start_thread(_, request, address):
        admitted.append(request)
        if request.fail:
            raise RuntimeError("thread unavailable")

    monkeypatch.setattr(server.ThreadingHTTPServer, "process_request", start_thread)
    monkeypatch.setattr(
        server.ThreadingHTTPServer,
        "shutdown_request",
        lambda _, request: closed.append(request),
    )
    listener = server.LocalServer.__new__(server.LocalServer)
    listener.closing = threading.Event()
    listener._connections_changed = threading.Condition()
    listener._connections = set()

    peer = ("127.0.0.1", 1)
    connections = [Mock(fail=False) for _ in range(server._CONNECTIONS)]
    for connection in connections:
        listener.process_request(connection, peer)
    assert admitted == connections
    busy = Mock()
    listener.process_request(busy, peer)
    assert admitted == connections and closed == [busy]
    assert busy.sendall.call_args.args[0].startswith(b"HTTP/1.0 503 ")
    listener.shutdown_request(connections[0])
    failed = Mock(fail=True)
    with pytest.raises(RuntimeError, match="thread unavailable"):
        listener.process_request(failed, peer)
    next_connection = Mock(fail=False)
    listener.process_request(next_connection, peer)
    assert admitted[-2:] == [failed, next_connection]
    assert closed == [busy, connections[0], failed]


def test_read_deadline_applies_to_the_prelude(service, monkeypatch):
    clock = iter((0.0, 0.1, 5.1))
    monkeypatch.setattr(server, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    connection = MemoryConnection(
        b"GET /api/v1/project HTTP/1.1\r\n" + AUTH.encode() + b"\r\n\r\n"
    )
    read = connection.recv_into
    monkeypatch.setattr(
        connection, "recv_into", lambda buffer: read(memoryview(buffer)[:4])
    )
    server.Handler(
        cast(socket, connection), ("127.0.0.1", 1), cast(server.LocalServer, service)
    )
    assert connection.output.getvalue() == b""
    assert service.workspace.calls == []


def test_a_case_keeps_exact_numbers_both_ways(service):
    request = {
        "id": "record",
        "view": "failure",
        "question": "/duct-cut",
        "study": 9007199254740993,
        "case": 1,
    }
    status, _, body = post(
        service, "/api/v1/screens/record", json.dumps(request).encode()
    )
    assert status == 200 and service.workspace.calls == [("record", request)]
    assert json.loads(body) == {
        "lost": {"exact": "9007199254740993/1", "approx": None, "unit": None}
    }


def test_unknown_paths_do_not_reach_the_workspace(service):
    for route in (
        "unknown",
        "preview",
        "preview/objects",
        "preview/facts",
        "preview/sites",
        "upload",
        "screens/case",
        "screens/prepare-case",
    ):
        assert post(service, f"/api/v1/{route}")[0] == 404
    assert request(service, "GET", "/api/v1/unknown/item")[0] == 404
    assert service.workspace.calls == []


def test_an_operation_is_cancelled_by_its_own_name(service):
    stop = {"id": "opening"}
    path = "/api/v1/inspection/cancel"
    assert post(service, path, json.dumps(stop).encode(), origin="null")[0] == 403
    assert post(service, path, json.dumps(stop).encode())[0] == 200
    assert service.workspace.calls == [("cancel_inspection", stop)]


@pytest.mark.parametrize(
    "action",
    ["preview_drawing", "preview_cable_routes", "preview_variants"],
)
def test_preview_operation_header_does_not_change_draft(service, action):
    path = "/api/v1/preview/" + action.removeprefix("preview_").replace(
        "_", "-"
    ).removeprefix("cable-")
    draft = {"id": "model", "text": "draft", "revision": "revision"}
    payload = json.dumps(draft).encode()
    headers = (
        AUTH
        + f"\r\nOrigin: {ORIGIN}\r\nContent-Type: application/json"
        + f"\r\nContent-Length: {len(payload)}"
    )
    inspection = "\r\nX-NetLab-Inspection: checking"
    assert request(service, "POST", path, headers, payload)[0] == 200
    assert request(service, "POST", path, headers + inspection, payload)[0] == 200
    assert request(service, "POST", path, headers + inspection * 2, payload)[0] == 400
    assert service.workspace.calls == [
        (action, draft, None),
        (action, draft, "checking"),
    ]


def test_http_reply_limit_includes_the_workspace_envelope(service, monkeypatch):
    monkeypatch.setattr(server, "MAX_VIEW_BYTES", 256)
    monkeypatch.setattr(service.workspace, "project_view", lambda: {"name": "国" * 100})
    status, _, body = request(service, "GET", "/api/v1/project")
    assert status == 413
    error = json.loads(body)["error"]
    assert error["code"] == "too_large"
    assert "611 bytes" in error["message"] and "256 bytes" in error["message"]


def test_http_link_loads_reply_limit_suggests_filters(service, monkeypatch):
    monkeypatch.setattr(server, "MAX_VIEW_BYTES", 256)
    monkeypatch.setattr(
        service.workspace,
        "screen_table",
        lambda body, *, abandoned: {"link": "国" * 100},
        raising=False,
    )
    status, _, body = post(service, "/api/v1/screens/table", b'{"table":"link_loads"}')
    assert status == 413
    error = json.loads(body)["error"]
    assert error["code"] == "too_large"
    assert "Filter by Case, Variant or Link" in error["message"]


def test_job_request_preserves_wide_and_tagged_values(service):
    settings = {
        "time_seed": "9007199254740993",
        "time_outputs": {"tables_at": [{"type": "fraction", "value": "1/3"}]},
    }
    auxiliary = {
        "inputs": [{"id": "step-file", "revision": "a" * 64}],
        "libraries": [{"id": "library", "revision": "b" * 64}],
        "results": [{"id": "snapshot", "revision": "c" * 64}],
    }
    requested = {"model": {"id": "model", "settings": settings, **auxiliary}}
    status, _, body = post(service, "/api/v1/jobs", json.dumps(requested).encode())
    assert status == 200 and json.loads(body) == {"rows": []}
    [(action, received)] = service.workspace.calls
    assert action == "start" and received == requested


def test_import_ui_without_sdk(monkeypatch):
    monkeypatch.setitem(sys.modules, "netlab", None)
    monkeypatch.setitem(sys.modules, "netlab_ui.workspace", None)
    monkeypatch.delitem(sys.modules, "netlab_ui")
    assert importlib.import_module("netlab_ui").__name__ == "netlab_ui"


def test_ui_help_does_not_load_the_launcher(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "netlab_ui._launch", None)
    main(["ui", "--help"])
    out, err = capsys.readouterr()
    assert out.startswith("usage: netlab ui ")
    assert "--no-browser" in out and "project" in out and err == ""


@pytest.mark.parametrize(
    ("arguments", "project", "no_browser", "budget"),
    [
        ([], None, False, None),
        (["--no-browser", "selected.yaml"], "selected.yaml", True, None),
        (
            ["project", "--no-browser", "--row-memory-mib", "8192"],
            "project",
            True,
            8192,
        ),
    ],
)
def test_launch_uses_selected_path_and_browser_option(
    service, monkeypatch, capsys, arguments, project, no_browser, budget
):
    opened = []
    browser_urls = []

    def open_workspace(
        path, *, solve_seconds, build_seconds, rows_at_once, row_memory_mib
    ):
        assert (solve_seconds, build_seconds, rows_at_once) == (60, None, None)
        assert row_memory_mib == budget
        opened.append(path)
        return SimpleNamespace(row_memory_bytes=(row_memory_mib or 3072) * 1024**2)

    fake = SimpleNamespace(
        origin=ORIGIN, token=TOKEN, serve_forever=lambda: opened.append("serve")
    )
    monkeypatch.setitem(
        sys.modules,
        "netlab_ui.workspace",
        SimpleNamespace(open_workspace=open_workspace),
    )
    monkeypatch.setattr(_launch, "load_assets", lambda: service.assets)
    monkeypatch.setattr(_launch, "LocalServer", lambda *args: nullcontext(fake))

    monkeypatch.setattr(_launch, "_open_browser", browser_urls.append)

    main(["ui", *arguments])

    url = f"{ORIGIN}/#{TOKEN}"
    assert opened == [Path(project) if project is not None else None, "serve"]
    assert browser_urls == ([] if no_browser else [url])
    out, err = capsys.readouterr()
    assert out == f"{url}\n"
    memory = "adaptive memory per row" if budget is None else "8 GiB per row"
    assert err == (
        f"netlab ui: rows at once as memory and processors allow, {memory}.\n"
    )


def test_invalid_project_does_not_report_readiness(service, monkeypatch, capsys):
    def open_workspace(
        path, *, solve_seconds, build_seconds, rows_at_once, row_memory_mib
    ):
        assert (solve_seconds, build_seconds, rows_at_once) == (60, None, None)
        assert row_memory_mib is None
        raise WorkspaceError("Project cannot be opened")

    monkeypatch.setitem(
        sys.modules,
        "netlab_ui.workspace",
        SimpleNamespace(open_workspace=open_workspace),
    )
    monkeypatch.setattr(_launch, "load_assets", lambda: service.assets)
    with pytest.raises(SystemExit) as failure:
        main(["ui", "--no-browser", "missing.yaml"])
    assert failure.value.code == 1
    out, err = capsys.readouterr()
    assert out == ""
    assert err == "netlab ui: Project cannot be opened\n"


def test_cold_record_check_reports_progress_without_the_path(
    service, monkeypatch, capsys, tmp_path
):
    record = tmp_path / "private.run.json"
    record.touch()

    def open_workspace(
        path, *, solve_seconds, build_seconds, rows_at_once, row_memory_mib
    ):
        assert (solve_seconds, build_seconds, rows_at_once) == (60, None, None)
        assert row_memory_mib is None
        assert path == record
        assert capsys.readouterr() == ("", "netlab ui: Checking the run record…\n")
        raise WorkspaceError("The record could not be opened.")

    monkeypatch.setitem(
        sys.modules,
        "netlab_ui.workspace",
        SimpleNamespace(open_workspace=open_workspace),
    )
    monkeypatch.setattr(_launch, "load_assets", lambda: service.assets)
    with pytest.raises(SystemExit) as failure:
        main(["ui", "--no-browser", str(record)])
    assert failure.value.code == 1
    assert capsys.readouterr() == ("", "netlab ui: The record could not be opened.\n")


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM, signal.SIGHUP])
def test_signal_during_cold_record_check_removes_its_snapshot(
    tmp_path, monkeypatch, signum
):
    record = tmp_path / "study.run.json"
    record.write_text("{}")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setenv("TMPDIR", str(scratch))
    script = tmp_path / "launch_record.py"
    script.write_text(
        """\
import sys
from pathlib import Path

from netlab_ui import _inspection, _launch


def hold_record(commands, replies, argument, memory):
    artifact, target, _ = argument
    with target.open("xb") as stream:
        artifact.read(stream)
    print("staged", flush=True)
    commands.poll(60)


if __name__ == "__main__":
    _inspection._read_record = hold_record
    raise SystemExit(_launch.launch(Path(sys.argv[1]), no_browser=True))
"""
    )
    process = Popen(
        [sys.executable, str(script), str(record)], stdout=PIPE, stderr=PIPE
    )
    assert process.stdout is not None
    try:
        with DefaultSelector() as selector:
            selector.register(process.stdout, EVENT_READ)
            assert selector.select(30)
            assert process.stdout.readline() == b"staged\n"
        (snapshot,) = scratch.glob("netlab-view-*/*.run.json")
        assert snapshot.read_bytes() == record.read_bytes()
        process.send_signal(signum)
        _, stderr = process.communicate(timeout=30)
        assert process.returncode == 128 + signum, stderr.decode()
        assert not list(scratch.iterdir())
    finally:
        if process.poll() is None:
            process.kill()
        process.communicate()
