"""A saved model uses the authenticated job and publication API."""

import json
import shutil
import subprocess
import sys
from contextlib import closing, contextmanager
from pathlib import Path
from threading import Event

import netlab
from netlab_ui import workspace as workspace_module
from netlab_ui.workspace import open_workspace
from ui.tests import test_server as http

service = http.service

SOURCE = """\
units: {rate: Gb/s, resolution: 1}
network:
  nodes: {A: {}, B: {}}
  links: {ab: {ends: [A, B], capacity: 10}}
domains:
  wan:
    nodes: '**'
    forwarding: {routing: centralized_te, admission: controlled, source_allocation: optimized}
demands: {d: {source: A, destination: B, rate: 10}}
failures: {cable: {links: ab}}
questions:
  impact: {type: placement, demands: d, failures: [cable]}
  other: {type: placement, demands: d, failures: [cable]}
"""


def post(service, route, body):
    status, _, reply = http.post(service, f"/api/v1/{route}", json.dumps(body).encode())
    return status, json.loads(reply)


def source_request(service, workspace, name):
    entry = next(
        item for item in workspace.project_view()["files"] if item["name"] == name
    )
    status, source = post(service, "source", {"id": entry["id"]})
    assert status == 200 and not source["study"]
    return {key: source[key] for key in ("id", "revision")}


def finished(service, job):
    stream = f"/api/v1/jobs/{job['id']}/events"
    status, headers, body = http.request(service, "GET", stream)
    assert status == 200 and headers["Content-Type"].startswith("text/event-stream")
    frames = [
        json.loads(frame.removeprefix(b"data: "))
        for frame in body.split(b"\n\n")
        if frame.startswith(b"data: ")
    ]
    rows = {row["id"]: row for row in frames[0]["rows"]}
    for frame in frames[1:]:
        rows.update((row["id"], row) for row in frame["changed_rows"])
    return {**frames[-1], "rows": list(rows.values())}


def test_model_job_publishes_the_selected_questions_for_cli(service, tmp_path):
    model = tmp_path / "network.yaml"
    model.write_text(SOURCE)
    with closing(
        open_workspace(model, solve_seconds=90, build_seconds=45)
    ) as workspace:
        service.workspace = workspace
        source = source_request(service, workspace, model.name)
        status, job = post(
            service,
            "jobs",
            {
                "model": {
                    **source,
                    "questions": ["impact"],
                    "timeout": 70,
                    "build_timeout": 40,
                }
            },
        )
        assert status == 200, job
        assert job["status"] == "running"
        completed = finished(service, job)
        assert completed["status"] == "completed", completed
        (row,) = completed["rows"]
        assert (row["name"], row["state"], row["status"]) == (
            "network",
            "published",
            "completed",
        )
        directory = Path(completed["location"])
        (record,) = directory.iterdir()
        assert row["record"]["name"] == record.name
        path = record.relative_to(tmp_path).as_posix()
        assert row["record"]["path"] == path
        status, failure = post(
            service,
            "screens/record",
            {
                "id": row["id"],
                "revision": row["record"]["content_sha256"],
                "view": "failure",
                "question": "impact",
                "case": 1,
            },
        )
        assert status == 200, failure
        assert failure["case"] == 1
        (listed,) = [
            one for one in workspace.project_view()["inventory"] if one["name"] == path
        ]
        assert listed["kind"] == "run"
        assert workspace.project_view()["rows"][0]["id"] == row["id"]
        view = workspace.project_view()
        names = [entry["name"] for entry in view["inventory"]]
        assert view["rows"][0]["record"] in names

    answer = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-m",
            "netlab.cli",
            "inspect",
            str(record),
            "--json",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert answer.returncode == 0, answer.stderr
    data = json.loads(answer.stdout)["data"]
    assert [question["name"] for question in data["questions"]] == ["impact"]
    assert data["settings"]["timeout"] == 70
    assert data["content_sha256"] == row["record"]["content_sha256"]


def test_model_job_refuses_stale_inputs_and_incompatible_requests(service, tmp_path):
    model = tmp_path / "network.yaml"
    model.write_text(SOURCE)
    with closing(open_workspace(model)) as workspace:
        service.workspace = workspace
        source = source_request(service, workspace, model.name)
        for body in (
            {"model": source, "rows": [source]},
            {"model": [source, source]},
            {"model": {**source, "timeout": 61}},
            {"model": {**source, "timeout": 0}},
            {"model": {**source, "build_timeout": 61}},
        ):
            status, reply = post(service, "jobs", body)
            assert (status, reply["error"]["code"]) == (400, "invalid")

        model.write_text(SOURCE + "study: {}\n")
        status, reply = post(service, "jobs", {"model": source})
        assert (status, reply["error"]["code"]) == (409, "conflict")

        status, current = post(service, "source", {"id": source["id"]})
        assert status == 200 and current["study"]
        source["revision"] = current["revision"]
        status, reply = post(service, "jobs", {"model": source})
        assert status == 400
        assert reply["error"]["message"] == "Use the study run for this file."
        assert list(tmp_path.iterdir()) == [model]


def test_model_recipe_uses_the_selected_input_and_build_deadline(service, tmp_path):
    model = tmp_path / "network.recipe.yaml"
    model.write_text(SOURCE + "recipe: [{geography: {file: geography.yaml}}]\n")
    dependency = tmp_path / "geography.yaml"
    dependency.write_text("physical: {facility: {}}\n")
    with closing(open_workspace(tmp_path, build_seconds=45)) as workspace:
        service.workspace = workspace
        source = source_request(service, workspace, model.name)
        entry = next(
            item
            for item in workspace.project_view()["files"]
            if item["name"] == dependency.name
        )
        status, selected = post(service, "input", {"id": entry["id"]})
        assert status == 200
        status, job = post(
            service,
            "jobs",
            {"model": {**source, "inputs": [selected], "build_timeout": 40}},
        )
        assert status == 200, job
        completed = finished(service, job)
        (row,) = completed["rows"]
        assert row["status"] == "completed", completed
        record = Path(completed["location"]) / row["record"]["name"]
        saved = netlab.read_run(record)
        assert saved.model is not None
        assert set(saved) == {"impact", "other"}
        assert saved.build["timeout"] == 40
        files = {one["name"]: one["id"] for one in workspace.result_files({})["files"]}
        ref = {
            "id": files[record.relative_to(tmp_path).as_posix()],
            "question": "impact",
        }
        cases = workspace.screen_record(ref | {"view": "failures"})
        case = cases["list"]["rows"][0]["case"]
        failure = workspace.screen_record(ref | {"view": "failure", "case": case})
        assert failure["source"]["id"] == source["id"]

    copy = tmp_path / "copy"
    copy.mkdir()
    shutil.copyfile(model, copy / model.name)
    shutil.copyfile(record, copy / record.name)
    with closing(open_workspace(copy)) as workspace:
        files = {
            one["name"]: one["id"] for one in workspace.project_view()["inventory"]
        }
        ref = {"id": files[record.name], "question": "impact"}
        failure = workspace.screen_record(ref | {"view": "failure", "case": case})
        assert failure["source"]["id"] is None
        assert "points to another folder" in failure["source"]["problem"]
        assert any(
            item["path"] == str(dependency) for item in saved.build["input_files"]
        )


def test_model_job_cancel_uses_the_batch_controller(service, tmp_path, monkeypatch):
    model = tmp_path / "network.yaml"
    model.write_text(SOURCE)
    started = Event()

    @contextmanager
    def run_batch(*args, cancel, **options):
        def updates():
            yield "event", ("network", "solve", "started", None, None, None)
            started.set()
            assert cancel.wait(10)
            yield "cancelled", None

        yield updates()

    monkeypatch.setattr(workspace_module, "run_batch", run_batch)
    with closing(open_workspace(model)) as workspace:
        service.workspace = workspace
        status, job = post(
            service, "jobs", {"model": source_request(service, workspace, model.name)}
        )
        assert status == 200 and started.wait(10)
        view = workspace.job_snapshot(job["id"])
        assert view["rows"][0]["stage"] == "solve"
        status, stopping = post(service, f"jobs/{job['id']}/cancel", {})
        assert status == 200 and stopping["status"] == "cancelling"
        completed = finished(service, job)
        assert completed["status"] == "cancelled"
        assert "record" not in completed["rows"][0]
        assert not list(Path(completed["location"]).iterdir())
