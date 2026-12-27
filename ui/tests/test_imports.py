"""Imports are accepted only through the authenticated project workspace."""

import json
from base64 import b64encode
from io import BytesIO
from stat import S_IFLNK
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import pytest

from netlab_ui import _imports, _inspection, server
from netlab_ui.workspace import open_workspace
from ui.tests import test_server as http
from ui.tests.test_server import AUTH, HOST, ORIGIN, post, request

service = http.service


def archive(name="data.csv", data=b"a,b\n1,2\n"):
    output = BytesIO()
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as zipped:
        zipped.writestr(name, data)
    return output.getvalue()


def payload(workspace, name, data):
    return json.dumps(
        {
            "new_model_prefix": workspace.project_view()["new_model_prefix"],
            "name": name,
            "data": b64encode(data).decode(),
        }
    ).encode()


@pytest.mark.parametrize(
    ("name", "data"),
    [
        ("points.csv", b"name,lat,lon\nNYC,40,-74\n"),
        ("model.json", b'{"network": {}}\n'),
        ("topology.zip", archive()),
        ("topology.gml", b"graph [ node [ id 1 ] ]\n"),
    ],
)
def test_upload_stores_exact_bytes_and_never_replaces(service, tmp_path, name, data):
    workspace = service.workspace = open_workspace(tmp_path)
    try:
        body = payload(workspace, name, data)
        status, _, reply = post(service, "/api/v1/upload", body)
        assert status == 200
        entry = json.loads(reply)
        assert entry in workspace.project_view()["files"]
        assert (tmp_path / name).read_bytes() == data
        next_data = b"{}" if name.endswith(".json") else data
        assert (
            post(service, "/api/v1/upload", payload(workspace, name, next_data))[0]
            == 409
        )
        assert (tmp_path / name).read_bytes() == data
    finally:
        workspace.close()


def test_import_http_guards(service, tmp_path):
    workspace = service.workspace = open_workspace(tmp_path)
    try:
        for route, maximum in (
            ("/api/v1/upload", server.MAX_UPLOAD_BODY),
            ("/api/v1/import-list", server._EDITOR_LIMIT),
        ):
            assert (
                request(
                    service,
                    "POST",
                    route,
                    f"Host: {HOST}\r\nOrigin: {ORIGIN}\r\nContent-Type: application/json\r\nContent-Length: 2",
                    b"{}",
                )[0]
                == 403
            )
            assert post(service, route, content_type="text/plain")[0] == 415
            assert (
                request(
                    service,
                    "POST",
                    route,
                    AUTH
                    + f"\r\nOrigin: {ORIGIN}\r\nContent-Type: application/json\r\nContent-Length: {maximum + 1}",
                )[0]
                == 413
            )
        assert not list(tmp_path.iterdir())
    finally:
        workspace.close()


def test_upload_rejects_bad_names_links_and_archive_sizes(
    service, tmp_path, monkeypatch
):
    root = tmp_path / "project"
    root.mkdir()
    outside = tmp_path / "external.csv"
    outside.write_bytes(b"untouched")
    (root / "link.csv").symlink_to(outside)
    parent_link = root / "elsewhere"
    parent_link.symlink_to(tmp_path, target_is_directory=True)
    workspace = service.workspace = open_workspace(root)
    link = ZipInfo("link.csv")
    link.create_system = 3
    link.external_attr = (S_IFLNK | 0o777) << 16
    forged = bytearray(archive(data=b"x" * 32))
    central = forged.index(b"PK\x01\x02")
    forged[central + 24 : central + 28] = (1).to_bytes(4, "little")
    assert len(forged) < 256
    monkeypatch.setattr(_imports, "_MAX_UNPACKED", 64)
    monkeypatch.setattr(_imports, "MAX_UPLOAD", 1024)
    try:
        cases = [
            ("../external.csv", b"x", 400),
            (str(outside), b"x", 400),
            ("elsewhere/external.csv", b"x", 400),
            ("link.csv", b"x", 409),
            ("not-a-model.html", b"x", 415),
            ("bad.zip", archive("../external.csv"), 400),
            ("bad.zip", archive(link, b"target.csv"), 400),
            ("bad.zip", bytes(forged), 400),
            ("big.zip", archive(data=b"x" * 65), 413),
            ("big.csv", b"x" * 1025, 413),
        ]
        for name, data, expected in cases:
            response = post(service, "/api/v1/upload", payload(workspace, name, data))
            assert response[0] == expected, (name, response)
        assert outside.read_bytes() == b"untouched"
        assert set(root.iterdir()) == {root / "link.csv", parent_link}
    finally:
        workspace.close()


def test_import_passes_paste_to_api_hook(service, tmp_path, monkeypatch):
    workspace = service.workspace = open_workspace(tmp_path)
    literal = "NYC 40 -74\n"
    try:
        body = json.dumps({"text": literal}).encode()
        status, _, response = post(service, "/api/v1/import-list", body)
        assert status == 501
        assert json.loads(response)["error"]["code"] == "unavailable"

        def fake_inspect(operation, *values, **options):
            return _inspection._render(operation, values)

        def read_list(text):
            assert text == literal.encode("utf-8")
            return {"nodes": ["NYC"]}

        monkeypatch.setattr("netlab_ui.workspace.inspect", fake_inspect)
        monkeypatch.setattr(_inspection, "_read_topology_list", read_list)
        status, _, response = post(service, "/api/v1/import-list", body)
        assert status == 200
        assert json.loads(response) == {"nodes": ["NYC"]}
        assert not list(tmp_path.iterdir())
    finally:
        workspace.close()


@pytest.mark.parametrize(
    ("code", "status", "diagnostic", "message"),
    [
        (
            "too_large",
            413,
            "The view exceeds its display limit.",
            "The link list is too long to display. Split it into smaller lists or save it as a file.",
        ),
        (
            "timeout",
            503,
            "The checked view exceeded its deadline.",
            "The link list took too long to read. Try a smaller list or save it as a file.",
        ),
    ],
)
def test_pasted_list_limits_explain_what_to_do(
    service, tmp_path, monkeypatch, code, status, diagnostic, message
):
    from netlab_ui.errors import WorkspaceError

    def refused(operation, *values, **options):
        assert operation == "import_list"
        raise WorkspaceError(diagnostic, code=code, status=status)

    monkeypatch.setattr("netlab_ui.workspace.inspect", refused)
    workspace = service.workspace = open_workspace(tmp_path)
    try:
        actual, _, response = post(
            service, "/api/v1/import-list", json.dumps({"text": "A B 10"}).encode()
        )
        assert actual == status
        error = json.loads(response)["error"]
        assert (error["code"], error["message"]) == (code, message)
        assert not list(tmp_path.iterdir())
    finally:
        workspace.close()
