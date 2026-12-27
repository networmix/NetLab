"""Imports are accepted only through the authenticated project workspace."""

import json
from base64 import b64encode
from io import BytesIO
from stat import S_IFLNK
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import pytest

from netlab_ui import _imports, server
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


@pytest.mark.parametrize("send_format", [False, True])
@pytest.mark.parametrize(
    ("format", "literal", "capacity", "line"),
    [
        ("csv", "source,target,capacity\nNYC,B,0.07\nB,C,", 0.07, 3),
        ("text", "node NYC 40 -74\nNYC B 0\nB C", 0, 3),
        (
            "gml",
            'graph [\n node [ id 1 label "NYC" ]\n'
            ' node [ id 2 label "B" ]\n node [ id 3 label "C" ]\n'
            " edge [ source 1 target 2 LinkSpeedRaw 70000000 ]\n"
            " edge [ source 2 target 3 ]\n]",
            0.07,
            6,
        ),
    ],
)
def test_import_list_returns_draft_and_missing_measurements(
    service, tmp_path, format, literal, capacity, line, send_format
):
    workspace = service.workspace = open_workspace(tmp_path)
    try:
        request = {"text": literal}
        if send_format:
            request["format"] = format
        body = json.dumps(request).encode()
        status, _, response = post(service, "/api/v1/import-list", body)
        assert status == 200
        answer = json.loads(response)
        assert answer["format"] == format
        assert answer["counts"] == {
            "nodes": 3,
            "links": 2,
            "missing": {"coordinates": 2 if format == "text" else 3, "capacity": 1},
        }
        assert answer["places"] == (
            [{"nodes": ["NYC"], "center": [40, -74]}] if format == "text" else []
        )
        assert answer["document"]["units"] == {"rate": "Gb/s"}
        network = answer["document"]["network"]
        assert list(network["nodes"]) == ["NYC", "B", "C"]
        assert network["links"] == {
            "link-1": {"ends": ["NYC", "B"], "capacity": capacity},
            "link-2": {"ends": ["B", "C"]},
        }
        missing = answer["missing"]
        assert missing[0] == {
            "kind": "links",
            "address": "link-2",
            "field": "capacity",
            "line": line,
        }
        assert {item["address"] for item in missing[1:]} == (
            {"B", "C"} if format == "text" else {"NYC", "B", "C"}
        )
        assert all(
            item["kind"] == "nodes" and item["field"] == "coordinates"
            for item in missing[1:]
        )
        if format == "text":
            assert network["nodes"]["NYC"] == {"attrs": {"lat": 40.0, "lon": -74.0}}
        assert not list(tmp_path.iterdir())
    finally:
        workspace.close()


def test_import_list_passes_distance_to_the_reader(service, tmp_path):
    workspace = service.workspace = open_workspace(tmp_path)
    try:
        source = "node A 0 179.99\nnode B 0 -179.99\nA B 1"
        for options, groups in (
            ({}, [["A", "B"]]),
            ({"near_km": 2}, [["A"], ["B"]]),
        ):
            body = json.dumps({"text": source, **options}).encode()
            status, _, response = post(service, "/api/v1/import-list", body)
            assert status == 200
            places = json.loads(response)["places"]
            assert [group["nodes"] for group in places] == groups
            if not options:
                assert places[0]["center"] == [0, 180]
        for distance in (-1, None, "30", True):
            body = json.dumps({"text": source, "near_km": distance}).encode()
            assert post(service, "/api/v1/import-list", body)[0] == 400
    finally:
        workspace.close()


def test_import_list_locates_errors_and_defaults_to_text(service, tmp_path):
    workspace = service.workspace = open_workspace(tmp_path)
    try:
        body = json.dumps({"text": "A B 1\nB B 1"}).encode()
        status, _, response = post(service, "/api/v1/import-list", body)
        assert status == 400
        error = json.loads(response)["error"]
        assert error["code"] == "invalid"
        assert error["issues"][0]["line"] == 2
        assert "Line 2:" in error["message"]
        for format in ("yaml", []):
            body = json.dumps({"text": "A B 1", "format": format}).encode()
            assert post(service, "/api/v1/import-list", body)[0] == 400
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
