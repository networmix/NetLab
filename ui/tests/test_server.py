"""Exercise the HTTP handler and launcher without opening a listener."""

import importlib
import io
import json
import re
import runpy
import sys
import threading
from contextlib import nullcontext
from importlib.resources import files
from socket import socket
from types import ModuleType, SimpleNamespace
from typing import cast
from unittest.mock import Mock

import pytest
from netlab_ui import __main__, server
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
        return {"rows": [{"id": "shared"}], "selection": None}

    def row_view(self, row_id):
        self.calls.append(("row", row_id))
        return {"id": row_id}

    def case_view(self, body):
        self.calls.append(("case", body))
        return {"delivered": {"exact": "0/1", "approx": 0, "unit": "Gb/s"}}

    def input_revision(self, body):
        self.calls.append(("input", body))
        if body["id"] != "step-file":
            raise WorkspaceError("Unknown input", code="not_found", status=404)
        return {"id": "step-file", "revision": "a" * 64}

    def compare(self, body):
        self.calls.append(("compare", body))
        if self.failure:
            raise self.failure
        return {"gain": {"exact": "9007199254740993/1", "approx": None, "unit": None}}

    def start(self, body):
        self.calls.append(("start", body))
        return {"rows": []}

    def save(self, body):
        self.calls.append(("save", body))
        return {"id": "model", "revision": "next"}

    def job_snapshot(self, job_id, *, after=None, timeout=0):
        self.calls.append(("snapshot", job_id, after, timeout))
        if after is None:
            return dict(SNAPSHOT)
        return {**SNAPSHOT, "revision": 4, "status": "completed"}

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
            "/static/app.js": ("text/javascript; charset=utf-8", b"export {};"),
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


def test_asset_headers_and_fixed_paths(service):
    status, headers, body = request(service, "GET", "/static/app.js", f"Host: {HOST}")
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
        "/static/app.js?x=1",
    ):
        assert request(service, "GET", path)[0] in (400, 404)
    assert service.workspace.calls == []


def test_editor_style_nonce_is_unique_and_only_applied_to_the_document(service):
    service.assets = server.load_assets()
    nonces = []
    for _ in range(2):
        status, headers, body = request(service, "GET", "/")
        assert status == 200
        assert headers["Content-Length"] == str(len(body))
        assert b'href="/static/editor.css"' in body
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
    monkeypatch.setattr(server, "files", lambda package: tmp_path)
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


def test_transport_passes_row_and_full_case_selector(service):
    assert json.loads(request(service, "GET", "/api/v1/rows/shared")[2]) == {
        "id": "shared"
    }
    selector = {"row_id": "shared", "question": "/duct-cut", "case_index": 1}
    status, _, body = post(service, "/api/v1/case", json.dumps(selector).encode())
    assert status == 200
    assert json.loads(body) == {
        "delivered": {"exact": "0/1", "approx": 0, "unit": "Gb/s"}
    }
    assert service.workspace.calls == [("row", "shared"), ("case", selector)]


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
    assert request(service, "POST", "/api/v1/case", headers, body)[0] == status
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
    status, _, _ = post(service, "/api/v1/case", body)
    assert status == (200 if body == b"{}" else 400)
    assert len(service.workspace.calls) == (1 if body == b"{}" else 0)


def test_body_budgets_and_write_origin(service):
    body = b"{}" + b" " * (32 * 1024 - 2)
    assert post(service, "/api/v1/case", body)[0] == 200
    assert post(service, "/api/v1/case", body + b" ")[0] == 413
    assert post(service, "/api/v1/case", origin="null")[0] == 403
    assert (
        request(service, "POST", "/api/v1/case", AUTH + "\r\nContent-Length: 0")[0]
        == 403
    )
    assert post(service, "/api/v1/case", content_type="text/plain")[0] == 415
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
    assert "private project data" not in capsys.readouterr().err
    service.workspace.failure = None
    assert request(service, "GET", "/api/v1/project")[0] == 200


def test_event_reconnect_cancel_and_stream_capacity(service):
    path = "/api/v1/jobs/job/events"
    for _ in range(2):
        status, headers, body = request(service, "GET", path)
        assert status == 200
        assert headers["Content-Type"] == "text/event-stream; charset=utf-8"
        assert [
            json.loads(frame.removeprefix(b"data: "))
            for frame in body.split(b"\n\n")
            if frame
        ] == [SNAPSHOT, {**SNAPSHOT, "revision": 4, "status": "completed"}]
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
    connections = [Mock(fail=False) for _ in range(8)]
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


def test_plan_comparison_passes_only_the_supplied_pin(service):
    selection = {"plan_id": "plan", "record_ids": ["record"], "input_ids": ["model"]}
    service.workspace.failure = WorkspaceError(
        "An independently retained plan digest is required",
        code="plan_trust_required",
    )
    status, _, body = post(service, "/api/v1/compare", json.dumps(selection).encode())
    assert status == 400
    assert json.loads(body)["error"]["code"] == "plan_trust_required"
    assert service.workspace.calls == [("compare", selection)]

    service.workspace.failure = None
    pinned = {**selection, "expected_sha256": "a" * 64}
    status, _, body = post(service, "/api/v1/compare", json.dumps(pinned).encode())
    assert status == 200 and service.workspace.calls[-1] == ("compare", pinned)
    assert json.loads(body) == {
        "gain": {"exact": "9007199254740993/1", "approx": None, "unit": None}
    }


def test_job_request_preserves_wide_and_tagged_values(service):
    coordinates = {
        "large": {"type": "int", "value": "9007199254740993"},
        "number": {"type": "float", "value": 1.0},
        "flag": {"type": "bool", "value": True},
    }
    settings = {
        "time_seed": "9007199254740993",
        "time_outputs": {"tables_at": [{"type": "fraction", "value": "1/3"}]},
    }
    auxiliary = {
        "inputs": [{"id": "step-file", "revision": "a" * 64}],
        "libraries": [{"id": "library", "revision": "b" * 64}],
        "results": [{"id": "snapshot", "revision": "c" * 64}],
    }
    requested = {
        "rows": [
            {
                "id": "model",
                "coordinates": coordinates,
                "settings": settings,
                **auxiliary,
            }
        ]
    }
    status, _, body = post(service, "/api/v1/jobs", json.dumps(requested).encode())
    assert status == 200 and json.loads(body) == {"rows": []}
    [(action, received)] = service.workspace.calls
    assert action == "start" and received == requested
    assert type(received["rows"][0]["coordinates"]["number"]["value"]) is float
    assert type(received["rows"][0]["coordinates"]["flag"]["value"]) is bool


def _mock_sdk(monkeypatch):
    def preview(job, *, input_max_bytes=None):
        pass

    def run_jobs(jobs, *, input_max_bytes=None, output_parent=None, overwrite=True):
        pass

    def read_plan(path, *, input_max_bytes=None, expected_sha256=None):
        pass

    def write_plan(path, plan, *, output_parent=None, overwrite=True):
        pass

    class JobEvent:
        content_sha256 = None

    sdk = ModuleType("netlab")
    sdk.__dict__.update(
        __version__="0.8.0",
        preview=preview,
        run_jobs=run_jobs,
        read_plan=read_plan,
        write_plan=write_plan,
        JobEvent=JobEvent,
    )
    views = ModuleType("netlab.views")
    views.__dict__.update(
        RunExplorer=Mock(),
        run_view=Mock(),
        plan_view=Mock(),
        preview_topology_view=Mock(),
    )
    monkeypatch.setitem(sys.modules, "netlab", sdk)
    monkeypatch.setitem(sys.modules, "netlab.views", views)


def test_import_ui_without_sdk(monkeypatch):
    monkeypatch.setitem(sys.modules, "netlab", None)
    monkeypatch.setitem(sys.modules, "netlab_ui.workspace", None)
    monkeypatch.delitem(sys.modules, "netlab_ui")
    assert importlib.import_module("netlab_ui").__name__ == "netlab_ui"


def test_module_help_without_sdk(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "netlab", None)
    monkeypatch.setitem(sys.modules, "netlab_ui.workspace", None)
    monkeypatch.delitem(sys.modules, "netlab_ui.__main__", raising=False)
    monkeypatch.setattr(sys, "argv", ["netlab-ui", "--help"])
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_module("netlab_ui", run_name="__main__")
    assert exit_info.value.code == 0
    out, err = capsys.readouterr()
    assert "--no-browser" in out and err == ""


def _assert_sdk_error(capsys, missing):
    out, err = capsys.readouterr()
    diagnostic, _, guidance = err.partition("\n")
    assert out == ""
    assert diagnostic.startswith("netlab-ui: compatible NetLab SDK required (")
    assert missing in diagnostic
    assert guidance == (
        "Reinstall matching NetLab and NetLab UI artifacts in the same environment.\n"
        "For the tested verification command, see ui/README.md in the matching "
        "source checkout.\n"
    )


@pytest.mark.parametrize(
    "missing",
    [
        "read_plan",
        "netlab.views",
        "plan_view",
        "preview_topology_view",
        "RunExplorer",
        "input_max_bytes",
    ],
)
def test_launch_refuses_older_core_before_accessing_the_project(
    monkeypatch, capsys, missing
):
    _mock_sdk(monkeypatch)
    if missing == "read_plan":
        monkeypatch.delattr(sys.modules["netlab"], "read_plan")
    elif missing == "netlab.views":
        monkeypatch.setitem(sys.modules, "netlab.views", None)
    elif missing in {"plan_view", "preview_topology_view", "RunExplorer"}:
        monkeypatch.delattr(sys.modules["netlab.views"], missing)
    else:

        def read_plan(path, *, expected_sha256=None):
            pass

        monkeypatch.setattr(sys.modules["netlab"], "read_plan", read_plan)

    def unexpected_workspace(path):
        pytest.fail("The project was opened before checking the SDK")

    monkeypatch.setitem(
        sys.modules,
        "netlab_ui.workspace",
        SimpleNamespace(open_workspace=unexpected_workspace),
    )
    monkeypatch.setattr(__main__, "load_assets", dict)
    assert __main__.main(["--no-browser", "selected.yaml"]) == 1
    _assert_sdk_error(capsys, missing)


@pytest.mark.parametrize(
    ("component", "missing"),
    [
        ("run_jobs", "overwrite"),
        ("write_plan", "overwrite"),
        ("JobEvent", "content_sha256"),
    ],
)
def test_launch_requires_safe_publication_support(
    monkeypatch, capsys, component, missing
):
    _mock_sdk(monkeypatch)
    sdk = sys.modules["netlab"]

    def old_writer(*args, input_max_bytes=None, output_parent=None):
        pass

    if component == "JobEvent":
        monkeypatch.delattr(sdk.JobEvent, missing)
    else:
        monkeypatch.setattr(sdk, component, old_writer)

    def unexpected_workspace(path):
        pytest.fail("The project was opened before checking publication support")

    monkeypatch.setitem(
        sys.modules,
        "netlab_ui.workspace",
        SimpleNamespace(open_workspace=unexpected_workspace),
    )
    monkeypatch.setattr(__main__, "load_assets", dict)
    assert __main__.main(["--no-browser", "selected.yaml"]) == 1
    _assert_sdk_error(capsys, f"lacks {missing}")


def test_launch_does_not_relabel_other_sdk_initialization_errors(monkeypatch, capsys):
    _mock_sdk(monkeypatch)
    sdk = sys.modules["netlab"]

    def broken_export(name):
        if name == "read_plan":
            raise ValueError("Invalid SDK configuration")
        raise AttributeError(name)

    monkeypatch.delattr(sdk, "read_plan")
    monkeypatch.setattr(sdk, "__getattr__", broken_export, raising=False)
    with pytest.raises(ValueError, match="Invalid SDK configuration"):
        __main__.main(["--no-browser", "selected.yaml"])
    assert capsys.readouterr() == ("", "")


def test_launch_uses_selected_path_without_opening_a_browser(
    service, monkeypatch, capsys
):
    opened = []
    _mock_sdk(monkeypatch)

    def open_workspace(path):
        opened.append(path)
        return service.workspace

    fake = SimpleNamespace(
        origin=ORIGIN, token=TOKEN, serve_forever=lambda: opened.append("serve")
    )
    monkeypatch.setitem(
        sys.modules,
        "netlab_ui.workspace",
        SimpleNamespace(open_workspace=open_workspace),
    )
    monkeypatch.setattr(__main__, "load_assets", lambda: service.assets)
    monkeypatch.setattr(__main__, "LocalServer", lambda *args: nullcontext(fake))

    def unexpected_opener(url):
        pytest.fail("The browser opener ran with --no-browser")

    monkeypatch.setattr(__main__, "_open_browser", unexpected_opener)
    assert __main__.main(["--no-browser", "selected.yaml"]) == 0
    assert [str(item) for item in opened] == ["selected.yaml", "serve"]
    assert capsys.readouterr().out == f"{ORIGIN}/#{TOKEN}\n"


def test_invalid_project_does_not_report_readiness(service, monkeypatch, capsys):
    _mock_sdk(monkeypatch)

    def open_workspace(path):
        raise WorkspaceError("Project cannot be opened")

    monkeypatch.setitem(
        sys.modules,
        "netlab_ui.workspace",
        SimpleNamespace(open_workspace=open_workspace),
    )
    monkeypatch.setattr(__main__, "load_assets", lambda: service.assets)
    assert __main__.main(["--no-browser", "missing.yaml"]) == 1
    out, err = capsys.readouterr()
    assert out == ""
    assert err == "netlab-ui: Project cannot be opened\n"


def test_cold_record_check_reports_progress_without_the_path(
    service, monkeypatch, capsys, tmp_path
):
    _mock_sdk(monkeypatch)
    record = tmp_path / "private.run.json"
    record.touch()

    def open_workspace(path):
        assert path == record
        assert capsys.readouterr() == ("", "netlab-ui: Checking the run record…\n")
        raise WorkspaceError("The record could not be opened.")

    monkeypatch.setitem(
        sys.modules,
        "netlab_ui.workspace",
        SimpleNamespace(open_workspace=open_workspace),
    )
    monkeypatch.setattr(__main__, "load_assets", lambda: service.assets)
    assert __main__.main(["--no-browser", str(record)]) == 1
    assert capsys.readouterr() == ("", "netlab-ui: The record could not be opened.\n")


def test_focus_route_keeps_strict_nested_selection_and_actual_body_limit(service):
    view = Mock(return_value={"status": "accepted"})
    service.workspace.focus_view = view
    envelope = {"row_id": "open", "record_revision": "revision", "operation": "restore"}
    path = "/api/v1/focus"

    def send(selection):
        body = json.dumps(
            {**envelope, "selection": selection}, ensure_ascii=False
        ).encode()
        status, _, reply = post(service, path, body)
        return status, json.loads(reply)

    status, reply = send(
        '{"case":{"offset":9007199254740993},"time":{"instant":"11/10 s"}}'
    )
    assert (status, reply) == (200, {"status": "accepted"})
    view.assert_called_once_with(
        {
            **envelope,
            "selection": {
                "case": {"offset": 9007199254740993},
                "time": {"instant": "11/10 s"},
            },
        }
    )
    view.reset_mock()
    empty = json.dumps({**envelope, "selection": "{}"}, ensure_ascii=False).encode()
    padding = " " * (32 * 1024 - len(empty))
    assert send("{}" + padding) == (200, {"status": "accepted"})
    assert send("{}" + padding + " ")[0] == 413
    view.assert_called_once_with({**envelope, "selection": {}})
    view.reset_mock()
    for malformed in (
        '{"case":{"offset":1,"offset":2}}',
        '{"index":1e9999}',
        '{"index":NaN}',
        "{",
        {},
    ):
        status, reply = send(malformed)
        assert (status, reply["error"]["code"]) == (400, "invalid_focus")
    status, reply = send("界" * 12_000)
    assert (status, reply["error"]["code"]) == (413, "too_large")
    view.assert_not_called()

    envelope["operation"] = "find_time"
    assert send({"instant": "11/10 s"}) == (200, {"status": "accepted"})
    view.assert_called_once_with({**envelope, "selection": {"instant": "11/10 s"}})

    view.side_effect = WorkspaceError("Read timed out.", code="timeout", status=503)
    status, reply = send({})
    assert (status, reply["error"]["code"]) == (503, "timeout")


def test_opening_loss_is_optional_and_preserves_the_error_envelope(service):
    view = Mock()
    service.workspace.case_view = view
    expected = {
        "code": "not_found",
        "message": "The selected file or folder is unavailable.",
        "issues": [],
    }
    for lost in (False, True):
        view.side_effect = WorkspaceError(
            expected["message"],
            code="not_found",
            status=404,
            opening_lost=lost,
        )
        status, _, reply = post(service, "/api/v1/case")
        assert status == 404
        assert json.loads(reply) == {
            "error": {**expected, **({"opening_lost": True} if lost else {})}
        }
