"""The workspace answers the pages of one record by the id of its file."""

import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from threading import Event

import pytest
import yaml
from netlab_model import build_model, read_model, view_digest, write_model

import netlab_ui.workspace as workspace_module
from netlab import ModelJob, read_run, run_jobs, write_plan
from netlab.artifacts import fingerprint
from netlab.jobs import _publish, _run_job
from netlab.run_record import _content_digest
from netlab.study_file import read_study_file
from netlab_ui._changes import model_changes
from netlab_ui._drawing import drawing
from netlab_ui._inspection import _render
from netlab_ui._project_files import digest
from netlab_ui.workspace import WorkspaceError, open_workspace
from ui.tests.test_server import post, service
from ui.tests.test_workspace import answered

__all__ = ["service"]  # A fixture.

_MODEL = {
    "network": {
        "nodes": {"A": {}, "B": {}},
        "links": {
            "one": {"ends": ["A", "B"], "capacity": 10},
            "two": {"ends": ["A", "B"], "capacity": 5},
        },
    },
    "domains": {"all": {"nodes": "**", "forwarding": {"routing": "shortest_paths"}}},
    "demands": {"d": {"source": "A", "destination": "B", "rate": 12}},
    "failures": {"any": {"links": "**", "any": 1}},
    "questions": {"q": {"type": "placement", "demands": "d", "failures": "any"}},
}


@pytest.fixture
def workspace(tmp_path):
    run_jobs((ModelJob("r", _MODEL, tmp_path / "r.run.json", workers=1),))
    workspace = open_workspace(tmp_path)
    try:
        yield workspace
    finally:
        workspace.close()


def _file(workspace):
    (one,) = workspace.project_view()["files"]
    return one["id"]


def test_worker_errors_remember_which_file_has_already_been_named(tmp_path):
    from multiprocessing import Pipe

    from netlab_ui._inspection import _encode, _result, _send_result

    staged = tmp_path / "staged" / "report: a.run.json"
    original = tmp_path / "report: a.run.json"
    mention = WorkspaceError(f"See {original} for details.")
    assert mention.for_file(original).message == f"{original}: {mention.message}"

    def refuse():
        raise WorkspaceError("Invalid record.", code="record-damaged").for_file(staged)

    receive, send = Pipe(duplex=False)
    with receive, send:
        assert not _send_result(send, refuse, encode=_encode)
        reply = json.loads(receive.recv_bytes())
    with pytest.raises(WorkspaceError) as caught:
        _result(reply, {staged: original})
    error = caught.value
    assert error.for_file(original, size=1) is error
    assert error.message == f"{original}: Invalid record."
    assert error.code == "record-damaged"


def test_the_views_of_a_record(workspace):
    key = _file(workspace)
    network = workspace.screen_record({"id": key, "view": "network"})
    assert {wire["identity"][0] for wire in network["wires"]} == {"one", "two"}
    compact = workspace.screen_record({"id": key, "view": "record_map"})
    assert len(compact["names"]) == len(set(compact["names"]))
    assert [
        [compact["names"][index] for index in wire[:3]] for wire in compact["wires"]
    ] == [wire["identity"] for wire in network["wires"]]
    links = workspace.screen_record({"id": key, "view": "record_links", "query": "one"})
    assert links == {
        "rows": [["one", "A", "B", 10, 10, "one"]],
        "total": 2,
        "unit": network["units"]["rate"]["effective"],
        "matched": 1,
        "previous": None,
        "next": None,
    }
    listed = workspace.screen_record({"id": key, "view": "failures", "query": "A"})
    first, _ = listed["list"]["rows"]
    named = {"id": key, "question": "q", "case": first["case"]}
    failure = workspace.screen_record({**named, "view": "failure"})
    assert failure["row"]["causes"][0]["address"] == "one"
    # The model states no times, and the person can still add them.
    assert failure["ask"]["question"] == "q"
    # The project has no file of this record's model.
    assert failure["source"].keys() == {"id", "row"}
    moment = {**named, "view": "failure_moment", "at": "after"}
    assert workspace.screen_record(moment)["down"]["wires"] == [["one", "A", "B"]]


def test_the_map_of_a_record_has_the_names_of_its_cities(tmp_path):
    places = {
        "metro-1": {"attrs": {"lat": 40, "lon": -74, "name": "Two--Rivers, NY"}},
        "junction-1": {"attrs": {"lat": 41, "lon": -75}},
        "metro-2": {"attrs": {"lat": 42, "lon": -76, "name": 5}},
    }
    names = {"metro-1": "Two--Rivers, NY", "junction-1": None, "metro-2": None}
    model = _MODEL | {"physical": places}
    drawn = drawing(build_model(model))["physical"]
    assert {item["address"]: item["name"] for item in drawn} == names
    job = ModelJob("r", model, tmp_path / "r.run.json")
    assert run_jobs((job,))["r"].status == "completed"
    with closing(open_workspace(tmp_path)) as workspace:
        view = workspace.screen_record({"id": _file(workspace), "view": "record_map"})
    assert {view["names"][row[0]]: row[3] for row in view["places"]} == names
    called = [
        [*map(view["names"].__getitem__, row[:2]), row[2]]
        for row in view["place_names"]
    ]
    assert called == [["metro-1", "metro-1", "Two–Rivers, NY"]]
    assert view["node_names"] == []


@pytest.mark.parametrize("typed", ["metro-1", "Two–Rivers, NY: pop[1]", "two--rivers"])
def test_a_node_a_link_and_a_demand_are_found_by_the_name_of_their_place(
    tmp_path, typed
):
    places = {
        name: {"attrs": {"lat": 40, "lon": -74, "name": title}}
        for name, title in {"metro-1": "Two--Rivers, NY", "metro-2": "Hill"}.items()
    }
    pop = {"count": 1}
    groups = {
        name: {"nodes": {"pop": {**pop, "location": f"/{name}"}}} for name in places
    }
    demand = {"source": "metro-1/pop", "destination": "metro-2/pop", "rate": 1}
    network = {
        "nodes": groups,
        "links": {"up": {"ends": ["metro-1/pop", "metro-2/pop"], "capacity": 5}},
    }
    model = _MODEL | {"physical": places, "network": network}
    model["demands"] = {"d": demand}
    job = ModelJob("r", model, tmp_path / "r.run.json")
    result = run_jobs((job,))["r"]
    assert result.status == "completed", result
    with closing(open_workspace(tmp_path)) as workspace:
        ask = {"id": _file(workspace), "query": typed}
        assert workspace.screen_record({**ask, "view": "record_links"})["matched"] == 1
        case = {**ask, "question": "q", "case": 0}
        found = workspace.screen_record({**case, "view": "failure_demands"})
        assert [row["leaf"][0] for row in found["rows"]] == ["d"]
        moment = {**case, "view": "failure_moment", "at": "after", "list_nodes": True}
        listed = workspace.screen_record(moment)["node_list"]
        assert listed == {"names": ["metro-1/pop[1]"], "total": 2}


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ({"view": "case_screen"}, "Unknown view"),
        ({"view": ["network"]}, "Unknown view"),
        ({"view": "network", "question": "q"}, "Unexpected or missing"),
        ({"view": "failure", "question": 3}, "Expected text"),
        ({"view": "failure", "question": "q", "case": -1}, "positional index"),
        ({"view": "failure", "question": "q", "case": 9}, "has no case 9"),
        ({"view": "failure", "question": "x", "case": 0}, "Unknown list"),
        (
            {"view": "failure_moment", "question": "q", "case": 0, "at": "x"},
            "Write before, after or an exact time",
        ),
        (
            {"view": "failure_moment", "question": "q", "case": 0, "at": "0"},
            "over time",
        ),
    ],
)
def test_a_wrong_request_is_refused_and_the_record_stays_open(workspace, body, message):
    key = _file(workspace)
    with pytest.raises(WorkspaceError, match=message) as error:
        workspace.screen_record({"id": key, **body})
    assert error.value.status == 400
    assert workspace.screen_record({"id": key, "view": "failures"})["list"]


@pytest.mark.parametrize(
    "query",
    [
        {},
        {"group_by": ["link"]},
        {"pivot": "link", "value": "load"},
        {"sort": [{"key": "load", "order": "desc"}]},
        {"filters": [{"key": "to", "op": "eq", "value": "B"}]},
        {"format": "csv"},
    ],
)
def test_oversized_link_loads_suggest_filters(workspace, query, monkeypatch):
    key = _file(workspace)
    revision = workspace.open_file({"id": key})["record_revision"]
    asked = {
        "record": key,
        "record_revision": revision,
        "table": "link_loads",
        "selection": {"question": "q"},
    }
    # A CSV is refused while the record is still being read.
    answered(workspace, "table", asked)
    inspect = workspace_module.inspect

    def limited(operation, *args, **kwargs):
        if operation == "screen_view":
            raise WorkspaceError("The table did not fit.", code="too_large", status=413)
        return inspect(operation, *args, **kwargs)

    monkeypatch.setattr(workspace_module, "inspect", limited)
    with pytest.raises(
        WorkspaceError, match="Filter by Case, Variant or Link"
    ) as error:
        workspace.screen_table(asked | query)
    assert (error.value.code, error.value.status) == ("too_large", 413)


def test_an_unknown_file_and_the_route(workspace, service):  # noqa: F811
    with pytest.raises(WorkspaceError, match="file"):
        workspace.screen_record({"id": "gone", "view": "network"})
    service.workspace = workspace
    body = json.dumps({"id": _file(workspace), "view": "failures"}).encode()
    status, _, reply = post(service, "/api/v1/screens/record", body)
    assert status == 200
    assert json.loads(reply)["questions"][0]["name"] == "q"


def test_record_input_versions_follow_the_checked_sources(tmp_path, service):  # noqa: F811
    model = tmp_path / "model.yaml"
    original = yaml.safe_dump(_MODEL).encode()
    model.write_bytes(original)
    library = tmp_path / "library.yaml"
    library.write_text("vars: {unused: 10}\n")
    record = tmp_path / "r.run.json"
    run_jobs(
        (ModelJob("r", model, record, libraries=(library,), workers=1),),
        inputs=(model, library),
    )

    with closing(open_workspace(tmp_path)) as opened:
        service.workspace = opened
        files = {one["name"]: one["id"] for one in opened.project_view()["files"]}
        body = json.dumps({"id": files[record.name]}).encode()

        def versions():
            status, _, reply = post(service, "/api/v1/screens/inputs", body)
            assert status == 200
            return json.loads(reply)["changes"]

        assert versions() == []
        current = original + b"# edited\n"
        model.write_bytes(current)
        assert versions() == [
            {
                "name": model.name,
                "recorded": [f"sha256:{digest(original)}"],
                "current": f"sha256:{digest(current)}",
                "can_compare": False,
            }
        ]
        model.unlink()
        assert versions()[0]["current"] is None
        library.write_text("vars: {unused: 20}\n")
        assert {change["name"] for change in versions()} == {model.name, library.name}


def test_study_and_record_check_the_recipe_input(tmp_path):
    source = tmp_path / "study.yaml"
    geography = tmp_path / "map.yaml"
    geography.write_text(yaml.safe_dump({"questions": _MODEL["questions"]}))
    source.write_text(
        yaml.safe_dump(
            {name: value for name, value in _MODEL.items() if name != "questions"}
            | {
                "recipe": [{"add": {"file": geography.name}}],
                "study": {"metrics": ["delivered"]},
            }
        )
    )
    original = source.read_bytes()
    study = read_study_file(source, output_dir=tmp_path)
    jobs = tuple(study.jobs)
    batch = run_jobs(jobs, steps=study.steps)
    assert batch.study and batch[jobs[0].row].status == "completed"
    plan = tmp_path / "saved.plan.json"
    write_plan(plan, batch.study)
    other = tmp_path / "other"
    other.mkdir()
    source.write_bytes(original + b"# another revision\n")
    alternate = read_study_file(source, output_dir=other)
    different = run_jobs(alternate.jobs, steps=alternate.steps)
    assert different.study.receipts.keys() == batch.study.receipts.keys()
    assert different.study.receipts != batch.study.receipts
    write_plan(tmp_path / "plan.json", different.study)
    source.write_bytes(original)
    with closing(open_workspace(tmp_path)) as opened:
        files = {one["name"]: one["id"] for one in opened.project_view()["files"]}
        requests = [{"id": files[path.name]} for path in (jobs[0].output, plan)]
        for request in requests:
            assert opened.screen_inputs(request)["changes"] == []
        geography.write_text(geography.read_text() + "# a different map\n")
        for request in requests:
            assert [
                one["name"] for one in opened.screen_inputs(request)["changes"]
            ] == [geography.name]
        source.write_text(source.read_text() + "# after the study\n")
        for request in requests:
            assert {
                one["name"] for one in opened.screen_inputs(request)["changes"]
            } == {source.name, geography.name}
            revision = opened.screen_inputs(request)["revision"]
            restored = opened.screen_inputs(
                {**request, "revision": revision, "restore": True}
            )
            assert restored["text"].encode("utf-8") == original
            assert restored["source"]["name"] == source.name
            assert [one["name"] for one in restored["changed_inputs"]] == [
                geography.name
            ]


@pytest.mark.parametrize("recipe", ["external", "inline", "sdk"])
def test_a_single_recipe_record_preserves_its_written_text(tmp_path, recipe):
    source = tmp_path / "model.yaml"
    step = tmp_path / "step.yaml"
    step.write_text(yaml.safe_dump({"questions": _MODEL["questions"]}))
    start = {key: value for key, value in _MODEL.items() if key != "questions"}
    add = (
        {"questions": _MODEL["questions"]}
        if recipe == "inline"
        else {"file": step.name}
    )
    original = (
        b"\xef\xbb\xbf# authored\r\n"
        + yaml.safe_dump(start | {"recipe": [{"add": add}]}).encode().rstrip()
        + b"  "
    )
    source.write_bytes(original)
    study = read_study_file(source, output_dir=tmp_path)
    job = (
        ModelJob("direct", {}, tmp_path / "direct.run.json", recipe=source, workers=1)
        if recipe == "sdk"
        else next(study.jobs)
    )
    batch = run_jobs((job,), steps=study.steps)
    assert batch.study is None
    run = read_run(job.output)
    assert run.status == "completed", run.issues
    assert run.model_text.encode() == original


@pytest.mark.parametrize("multiple", [False, True])
def test_sdk_plan_restores_the_model_of_a_published_row(tmp_path, multiple):
    library = tmp_path / "parts.yaml"
    library.write_text("components: {Box: {}}\n")
    original = b"\xef\xbb\xbf# original\r\n" + yaml.safe_dump(_MODEL).encode().rstrip()
    source = tmp_path / "model.yaml"
    source.write_bytes(original)
    second = source
    if multiple:
        second = tmp_path / "second.yaml"
        second.write_bytes(original + b"  # second model")
    plan = tmp_path / "saved.plan.json"
    batch = run_jobs(
        [
            ModelJob(
                f"row{index}",
                path,
                tmp_path / f"row{index}.run.json",
                workers=1,
                libraries=(library,),
                coordinates={"design": index},
                metrics={"delivered": "1"},
            )
            for index, path in enumerate((source, second))
        ],
        report={
            "metrics": ["delivered"],
            "placement": "placed",
            "axis": "design",
            "baseline": 0,
        },
        plan_path=plan,
    )
    assert all(row.status == "completed" for row in batch.values())
    assert len(json.loads(plan.read_bytes())["source_texts"]) == (2 if multiple else 1)
    from netlab import read_plan

    archive = read_plan(plan)
    assert archive.model_text("row0").encode() == original
    assert archive.model_text() == (None if multiple else original.decode())
    library.write_text("components: {Box: {capex: 42}}\n")
    with closing(open_workspace(tmp_path)) as opened:
        files = {one["name"]: one["id"] for one in opened.project_view()["files"]}
        ref = {"id": files[plan.name]}
        ref["revision"] = opened.screen_inputs(ref)["revision"]
        saved = opened.screen_inputs({**ref, "restore": True})
        if multiple:
            assert set(saved["rows"]) == {"row0", "row1"}
            saved = opened.screen_inputs({**ref, "restore": True, "row": "row1"})
        assert saved["text"].encode() == second.read_bytes()
        assert saved["source"]["name"] == second.name
        assert [change["name"] for change in saved["changed_inputs"]] == [library.name]
        named = opened.model_differences({"ids": [files[plan.name]]})["differences"]
        assert named[files[plan.name]]["inputs"] == [
            {"name": library.name, "available": True}
        ]


def test_sdk_plan_restores_the_model_after_refused_records_are_removed(tmp_path):
    original = b"\xef\xbb\xbf# original\r\n" + yaml.safe_dump(_MODEL).encode().rstrip()
    source = tmp_path / "model.yaml"
    source.write_bytes(original)
    plan = tmp_path / "saved.plan.json"
    jobs = [
        ModelJob(
            f"row{index}",
            source,
            tmp_path / f"row{index}.run.json",
            names=("missing",),
            workers=1,
            coordinates={"design": index},
            metrics={"delivered": "1"},
        )
        for index in range(2)
    ]
    batch = run_jobs(
        jobs,
        report={
            "metrics": ["delivered"],
            "placement": "placed",
            "axis": "design",
            "baseline": 0,
        },
        plan_path=plan,
    )
    assert {row.status for row in batch.values()} == {"refused"}
    for job in jobs:
        assert read_run(job.output).model_text.encode() == original
        job.output.unlink()
    source.write_bytes(original + b"\n# edited after publication\n")

    with closing(open_workspace(tmp_path)) as opened:
        files = {one["name"]: one["id"] for one in opened.project_view()["files"]}
        ref = {"id": files[plan.name]}
        ref["revision"] = opened.screen_inputs(ref)["revision"]
        saved = opened.screen_inputs({**ref, "restore": True})
        assert saved["text"].encode() == original
        assert saved["source"]["name"] == source.name


def test_restoring_a_renamed_model_keeps_the_available_library(tmp_path):
    source = tmp_path / "model.yaml"
    source.write_text(yaml.safe_dump(_MODEL))
    library = tmp_path / "parts.yaml"
    library.write_text("components: {Box: {}}\n")
    record = tmp_path / "model.run.json"
    run_jobs((ModelJob("r", source, record, workers=1, libraries=(library,)),))
    original = source.read_bytes()
    source.rename(tmp_path / "moved.yaml")
    library.write_text("components: {Box: {capex: 42}}\n")
    with closing(open_workspace(tmp_path)) as opened:
        files = {one["name"]: one["id"] for one in opened.project_view()["files"]}
        ref = {"id": files[record.name]}
        ref["revision"] = opened.screen_inputs(ref)["revision"]
        saved = opened.screen_inputs({**ref, "restore": True})
        assert saved["text"].encode() == original
        assert saved["source"]["id"] is None
        assert saved["source"]["read"]["libraries"] == [files[library.name]]
        assert [change["name"] for change in saved["changed_inputs"]] == [library.name]


def test_compare_uses_the_embedded_text_only_at_the_recorded_revision(tmp_path):
    model = tmp_path / "model.json"
    original = write_model(build_model(_MODEL), compact=True)
    model.write_text(original)
    record = tmp_path / "r.run.json"
    run_jobs((ModelJob("r", model, record, workers=1),), inputs=(model,))
    model.write_text(original.replace('"capacity":10', '"capacity":8'))
    assert model.read_text() != original
    with closing(open_workspace(tmp_path)) as opened:
        request = {
            "id": next(
                one["id"]
                for one in opened.project_view()["files"]
                if one["name"] == record.name
            ),
        }
        shown = opened.screen_inputs(request)
        (change,) = shown["changes"]
        assert change["can_compare"]
        compare = {
            **request,
            "revision": shown["revision"],
            "compare": {"name": model.name, "on_disk": change["current"]},
        }
        diff = opened.screen_inputs(compare)["diff"]
        assert '"capacity":10' in diff
        assert '"capacity":8' in diff
        model.write_text(original.replace('"capacity":10', '"capacity":6'))
        updated = opened.screen_inputs(compare)
        assert "diff" not in updated
        assert updated["changes"][0]["current"] != change["current"]
        model.write_text(original)
        assert opened.screen_inputs(compare)["changes"] == []
        model.write_text(original + "\n" * 4001)
        (large,) = opened.screen_inputs(request)["changes"]
        assert not large["can_compare"]
        assert large["comparison_too_large"]


def test_the_question_over_time_about_a_failure_of_a_draft(tmp_path):
    path = tmp_path / "model.yaml"
    timers = {"nodes": "**", "set": {"detection_time": 1, "fib_update_time": 1}}
    model = _MODEL | {
        "units": {"rate": "Gb/s", "time": "s", "resolution": 0.0009765625},
        "rules": [timers],
        "domains": {"all": _MODEL["domains"]["all"] | {"spf_delay": 0.5}},
    }

    def ask(document):
        text = yaml.safe_dump(document).encode()
        job, inputs = ModelJob("preview", path, path), {path: digest(text)}
        path.write_bytes(text)
        cause = {"failure": "any", "effect": "down", "element": {"link": "one"}}
        options = {"question": "q", "causes": [cause], "name": "model"}
        options |= {"build_timeout": None, "built": None}
        return _render("over_time", (text, job, inputs, options))

    found = ask(model)
    assert (found["study"], found["exists"]) == (False, False)
    failure, question = found["changes"]
    assert (failure["path"][0], question["path"]) == (
        "failures",
        ["questions", found["question"]],
    )
    assert question["value"]["type"] == "loss_over_time"
    spf = {"label": "SPF delay", "value": 0.5, "unit": "s", "stated": True}
    spf |= {"field": "spf_delay"}
    assert spf | {"targets": ["all"], "count": 1} in found["times"]
    assert [
        (one["value"], one["targets"])
        for one in found["times"]
        if one["label"] == "Detection time"
    ] == [(1, ["A", "B"])]
    # With the changes in the file, NetLab finds the question there.
    for change in found["changes"]:
        section, name = change["path"]
        model = model | {section: model[section] | {name: change["value"]}}
    again = ask(model)
    assert (again["question"], again["exists"], again["changes"]) == (
        found["question"],
        True,
        [],
    )


def _time_model():
    return deepcopy(_MODEL) | {
        "units": {"rate": "Gb/s", "time": "s", "resolution": 0.0009765625},
        "rules": [
            {
                "nodes": "**",
                "set": {
                    "detection_time": 1,
                    "fib_update_time": 1,
                    "local_repair": False,
                },
            }
        ],
        "domains": {
            "all": _MODEL["domains"]["all"]
            | {
                "spf_delay": 0.5,
                "forwarding": {"routing": "shortest_paths", "admission": "none"},
            }
        },
        "demands": {"d": _MODEL["demands"]["d"] | {"rate": 2}},
    }


def test_case_groups_equal_field_changes_before_limiting_the_readings():
    original = _time_model()
    original["network"]["nodes"].update({f"N{i:03}": {} for i in range(201)})
    revised = deepcopy(original)
    revised["rules"][0]["nodes"] = [
        name for name in revised["network"]["nodes"] if name != "A"
    ]
    revised["rules"][0]["set"]["detection_time"] = 2
    revised["rules"].append(
        {"nodes": "A", "set": revised["rules"][0]["set"] | {"detection_time": 3}}
    )
    revised["demands"]["d"]["rate"] = 8
    before, after = build_model(original), build_model(revised)

    grouped = model_changes(before, after, group_fields=True)
    assert grouped["total"] == 204
    assert grouped["counts"] == {"demands": 1, "nodes": 203}
    assert len(grouped["changes"]) == 3
    nodes = [one for one in grouped["changes"] if one["kind"] == "nodes"]
    assert [(one["before"], one["after"], one.get("count")) for one in nodes] == [
        (1, 3, None),
        (1, 2, 202),
    ]
    assert nodes[0]["address"] == "A"
    assert nodes[1]["addresses"] == ["B", "N000", "N001"]
    assert any(one["kind"] == "demands" for one in grouped["changes"])

    ungrouped = model_changes(before, after)
    assert ungrouped["total"] == grouped["total"]
    assert len(ungrouped["changes"]) == 200
    assert all("count" not in one for one in ungrouped["changes"])


def test_a_draft_can_follow_every_failure_of_a_question_over_time(tmp_path):
    model = _time_model()
    model["failures"]["any"] = {"links": "**", "any": 1}
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump(model))
    with closing(open_workspace(path)) as workspace:
        (file,) = workspace.project_view()["files"]
        source = workspace.source({"id": file["id"]})
        request = {name: source[name] for name in ("id", "revision", "text")}
        request |= {"question": "q", "name": "model"}
        found = workspace.preview_over_time(request)
        assert found["runs"] == len(model["network"]["links"])
        (added,) = found["changes"]
        assert added["value"]["failures"] == model["questions"]["q"]["failures"]
        assert workspace.check_over_time(request)["missing"] is None
        # Only a check that goes on has something to count.
        assert workspace.checked_over_time({}) == {"checked": None, "runs": None}


def test_a_check_that_finds_the_reader_busy_leaves_the_count_of_the_other(
    tmp_path, monkeypatch
):
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump(_time_model()))
    counted, release = Event(), Event()

    read = workspace_module.inspect

    def inspect(operation, *arguments, **limits):
        if operation != "check_over_time":
            return read(operation, *arguments, **limits)
        Path(arguments[-1]["progress"]).write_text("15 68")
        counted.set()
        assert release.wait(20)
        return {"missing": None}

    with (
        closing(open_workspace(path)) as workspace,
        ThreadPoolExecutor(1) as pool,
    ):
        (file,) = workspace.project_view()["files"]
        source = workspace.source({"id": file["id"]})
        request = {name: source[name] for name in ("id", "revision", "text")}
        request |= {"question": "q", "name": "model"}
        monkeypatch.setattr("netlab_ui.workspace.inspect", inspect)
        first = pool.submit(workspace.check_over_time, request, inspection="first")
        try:
            assert counted.wait(20)
            with pytest.raises(WorkspaceError) as refused:
                workspace.check_over_time(request, inspection="second")
            assert refused.value.code == "busy"
            assert workspace.checked_over_time({}) == {"checked": 15, "runs": 68}
        finally:
            release.set()
        assert first.result(20)["missing"] is None
        assert workspace.checked_over_time({}) == {"checked": None, "runs": None}


def test_time_proposal_compares_the_effective_yaml_model_with_the_record(
    tmp_path, monkeypatch
):
    model = _time_model()
    original = yaml.safe_dump(model)
    path = tmp_path / "model.yaml"
    path.write_text(original)
    record = tmp_path / "r.run.json"
    run_jobs((ModelJob("r", path, record, workers=1),), inputs=(path,))
    cause = {"failure": "any", "effect": "down", "element": {"link": "one"}}
    inspect = workspace_module.inspect
    with closing(open_workspace(tmp_path)) as workspace:
        files = {one["name"]: one["id"] for one in workspace.project_view()["files"]}
        source = workspace.source({"id": files[path.name]})
        ref = {"id": files[record.name]}
        ref["revision"] = workspace.screen_inputs(ref)["revision"]
        request = {
            "id": files[path.name],
            "revision": source["revision"],
            "text": original,
            "question": "q",
            "causes": [cause],
            "name": "model",
            "record": ref,
        }
        first = workspace.preview_over_time(request)
        assert first["input_changes"] == []

        # That preview and the check below go through processes of their own, as for a
        # user. The other drafts are built here, and the record stays open for them,
        # since most of the time is the start of processes.
        def here(operation, *values, **options):
            if operation != "over_time":
                return inspect(operation, *values, **options)
            *draft, limits = values
            return _render(operation, (*draft, limits | {"build_timeout": None}))

        close = workspace._close_run_reader

        def close_refused(key=None):
            if key is not None:
                close(key)

        with monkeypatch.context() as patched:
            patched.setattr(workspace_module, "inspect", here)
            patched.setattr(workspace, "_close_run_reader", close_refused)
            edited = yaml.safe_dump(
                model | {"demands": {"d": model["demands"]["d"] | {"rate": 8}}}
            )
            prepared = request | {"text": edited}
            (change,) = workspace.preview_over_time(prepared)["input_changes"]
            assert change["recorded"] == [f"sha256:{digest(original.encode())}"]
            assert change["current"] == f"sha256:{digest(edited.encode())}"
            assert change["basis"] == "Draft"
            assert {
                "kind": "demands",
                "address": "d",
                "status": "changed",
                "field": "rate",
                "before": 2,
                "after": 8,
            } in change["fields"]["changes"]
            assert workspace.check_over_time(prepared)["input_changes"] == [change]
            more = deepcopy(model)
            more["demands"]["extra"] = {"source": "A", "destination": "B", "rate": 1}
            more["questions"]["q"]["max_loss"] = 1
            more["failures"]["any"]["any"] = 2
            (notice,) = workspace.preview_over_time(
                request | {"text": yaml.safe_dump(more)}
            )["input_changes"]
            assert set(notice["fields"]["counts"]) >= {
                "demands",
                "questions",
                "failures",
            }
            added = next(
                row for row in notice["fields"]["changes"] if row["status"] == "added"
            )
            assert added["kind"] == "demands"
            assert added["after"] == {"source": "A", "destination": "B", "rate": 1}
            extended = deepcopy(model)
            for item in first["changes"]:
                section, name = item["path"]
                extended[section][name] = item["value"]
            for link in ("one", "two"):
                again = request | {
                    "text": yaml.safe_dump(extended),
                    "causes": [
                        {"failure": "any", "effect": "down", "element": {"link": link}}
                    ],
                }
                assert workspace.preview_over_time(again)["input_changes"] == []
            with pytest.raises(WorkspaceError, match="records changed") as error:
                workspace.preview_over_time(
                    request | {"record": ref | {"revision": "old"}}
                )
            assert error.value.code == "record_changed"
            assert workspace.screen_inputs(ref)["changes"] == []
            assert path.read_text() == original


def test_case_launch_names_changes_to_the_rest_of_a_study(tmp_path):
    model = _time_model()
    model["network"]["links"]["one"]["capacity"] = "$cap"
    model["vars"] = {"cap": 10}
    model["study"] = {"vars": {"cap": [10, 20]}, "baseline": {"cap": 10}}
    original = yaml.safe_dump(model)
    path = tmp_path / "study.yaml"
    path.write_text(original)
    study = read_study_file(path, output_dir=tmp_path, inputs=(path,))
    for row in study.jobs:
        job = replace(row, workers=1)
        assert _publish(job, _run_job(job)).status == "completed"
    with closing(open_workspace(tmp_path)) as workspace:
        files = {one["name"]: one["id"] for one in workspace.project_view()["files"]}
        source = workspace.source({"id": files[path.name]})
        ref = {"id": files["study-1.run.json"]}
        ref["revision"] = workspace.screen_inputs(ref)["revision"]
        request = {
            "id": files[path.name],
            "revision": source["revision"],
            "text": original,
            "question": "q",
            "causes": [
                {"failure": "any", "effect": "down", "element": {"link": "one"}}
            ],
            "name": "study-1",
            "record": ref,
        }
        assert workspace.preview_over_time(request)["input_changes"] == []
        edited = deepcopy(model)
        edited["study"]["vars"]["cap"] = [10, 1, 30]
        edited["study"]["baseline"] = {"cap": 30}
        edited["study"]["outputs"] = {"loads": True}
        changed = request | {"text": yaml.safe_dump(edited)}
        (notice,) = workspace.preview_over_time(changed)["input_changes"]
        assert "fields" not in notice
        assert notice["study"]["axes"] == ["cap"]
        assert notice["study"]["rows"] == {"before": 2, "after": 3}
        settings = {row["field"]: row for row in notice["study"]["settings"]}
        assert settings["baseline"] == {"field": "baseline", "before": 10, "after": 30}
        assert settings["outputs"]["after"]["loads"] is True
        assert workspace.check_over_time(changed)["input_changes"] == [notice]

        extended = deepcopy(model)
        extended["questions"]["extra"] = extended["questions"]["q"].copy()
        extended["failures"]["extra"] = {"links": "two"}
        assert (
            workspace.preview_over_time(request | {"text": yaml.safe_dump(extended)})[
                "input_changes"
            ]
            == []
        )


def test_case_launch_restores_libraries_and_external_results_and_names_missing_files(
    tmp_path,
):
    model = _time_model()
    model["network"] = deepcopy(model["network"])
    model["network"]["nodes"]["A"]["hardware"] = {"component": "Box"}
    source = tmp_path / "network.yaml"
    source.write_text(yaml.safe_dump(model))
    library = tmp_path / "library.yaml"
    library.write_text("components: {Box: {}}\n")
    other = tmp_path / "other.yaml"
    other.write_text("vars: {unused: 10}\n")
    results = tmp_path / "prior.yaml"
    results.write_text(
        yaml.safe_dump(
            {
                "results": {
                    "snap": {
                        "model": {
                            "digest": view_digest(read_model(source, (library, other))),
                            "producer": "hand",
                        },
                        "forwarding": [
                            {
                                "node": "A",
                                "domain": "all",
                                "destination": "B",
                                "next_hops": [{"link": "one"}],
                            },
                            {
                                "node": "B",
                                "domain": "all",
                                "destination": "B",
                                "action": "receive",
                            },
                        ],
                    }
                }
            }
        )
    )
    record = tmp_path / "r.run.json"
    run_jobs(
        (
            ModelJob(
                "r",
                source,
                record,
                libraries=(other, library),
                results=(results,),
                workers=1,
            ),
        ),
        inputs=(source, library, other, results),
    )
    run = read_run(record)
    assert run.status == "completed", run.issues
    with closing(open_workspace(tmp_path)) as workspace:
        files = {
            one["name"]: one["id"] for one in workspace.project_view()["inventory"]
        }
        picked = workspace.source({"id": files[source.name]})
        request = {
            "id": files[source.name],
            "revision": picked["revision"],
            "text": source.read_text(),
            "question": "q",
            "causes": [
                {"failure": "any", "effect": "down", "element": {"link": "one"}}
            ],
            "name": source.stem,
            "record": {"id": files[record.name], "revision": run.content_sha256},
        }
        prepared = workspace.preview_over_time(request)
        assert prepared["input_changes"] == []
        assert prepared["read"]["inputs"] == []
        assert [one["id"] for one in prepared["read"]["libraries"]] == [
            files[other.name],
            files[library.name],
        ]
        assert [one["id"] for one in prepared["read"]["results"]] == [
            files[results.name]
        ]
        checked = workspace.check_over_time(request | prepared["read"])
        assert checked["read"] == prepared["read"]
        changed_results = yaml.safe_load(results.read_text())
        changed_results["results"]["snap"]["forwarding"][0]["next_hops"] = [
            {"link": "two"}
        ]
        results.write_text(yaml.safe_dump(changed_results))
        reopened = workspace.preview_over_time(request)
        assert [change["name"] for change in reopened["input_changes"]] == [
            results.name
        ]
        assert reopened["read"]["results"] != prepared["read"]["results"]
        library.unlink()
        results.unlink()
        with pytest.raises(WorkspaceError) as error:
            workspace.preview_over_time(request)
        assert error.value.code == "missing_input"
        assert library.name in str(error.value) and results.name in str(error.value)


def test_case_launch_refuses_a_relative_path_that_matches_twice(tmp_path, monkeypatch):
    nested = tmp_path / "nested"
    nested.mkdir()
    model = _time_model()
    text = yaml.safe_dump(model)
    (nested / "network.yaml").write_text(text)
    (tmp_path / "network.yaml").write_text(text)
    record = nested / "r.run.json"
    with monkeypatch.context() as patch:
        patch.chdir(nested)
        run_jobs(
            (ModelJob("r", Path("network.yaml"), record, workers=1),),
            inputs=(Path("network.yaml"),),
        )
    run = read_run(record)
    assert run.input_files[0]["path"] == "network.yaml"
    with closing(open_workspace(tmp_path)) as workspace:
        folder = next(
            one for one in workspace.project_view()["files"] if one["name"] == "nested"
        )
        workspace.open_file({"id": folder["id"]})
        files = {
            one["name"]: one["id"] for one in workspace.project_view()["inventory"]
        }
        ref = {"id": files["nested/r.run.json"], "revision": run.content_sha256}
        case = workspace.screen_record(
            ref | {"view": "failure", "question": "q", "case": 1}
        )
        assert case["source"]["id"] is None
        assert "matches more than one file" in case["source"]["problem"]
        picked = workspace.source({"id": files["network.yaml"]})
        with pytest.raises(
            WorkspaceError, match="network.yaml, nested/network.yaml"
        ) as error:
            workspace.preview_over_time(
                {
                    "id": files["network.yaml"],
                    "revision": picked["revision"],
                    "text": text,
                    "question": "q",
                    "causes": [
                        {"failure": "any", "effect": "down", "element": {"link": "one"}}
                    ],
                    "name": "network",
                    "record": ref,
                }
            )
        assert error.value.code == "ambiguous_input"
        (tmp_path / "network.yaml").unlink()
        case = workspace.screen_record(
            ref | {"view": "failure", "question": "q", "case": 1}
        )
        assert case["source"]["id"] == files["nested/network.yaml"]


def test_an_added_demand_of_a_family_is_shown_as_the_file_writes_it():
    before = build_model(_MODEL)
    family = {"count": 2, "source": "A", "destination": "B"}
    demands = {**_MODEL["demands"], "f": family, "f[$p]": {"rate": 3}}
    found = model_changes(before, build_model(_MODEL | {"demands": demands}))
    assert {
        row["address"]: row["after"]
        for row in found["changes"]
        if row["status"] == "added"
    } == dict.fromkeys(("f[1]", "f[2]"), {"source": "A", "destination": "B", "rate": 3})


def test_a_model_without_times_names_what_it_lacks(tmp_path):
    path = tmp_path / "model.yaml"
    times = {"detection_time": 1, "fib_update_time": 1, "local_repair": True}
    model = _MODEL | {
        "units": {"rate": "Gb/s", "time": "s", "resolution": 0.0009765625},
        "rules": [{"nodes": "**", "set": times}],
        "domains": {"group": {"domains": {"all": _MODEL["domains"]["all"]}}},
        "demands": {"d": _MODEL["demands"]["d"] | {"rate": 3}},
    }

    def ask(document, operation="over_time"):
        text = yaml.safe_dump(document).encode()
        job, inputs = ModelJob("preview", path, path), {path: digest(text)}
        path.write_bytes(text)
        cause = {"failure": "any", "effect": "down", "element": {"link": "one"}}
        options = {"question": "q", "causes": [cause], "name": "model"}
        options |= {"build_timeout": None, "built": None}
        options["progress"] = str(tmp_path / "checked")
        return _render(operation, (text, job, inputs, options))

    spf = {"study": False, "row": 0, "missing": "Write spf_delay on 'group/all'"}
    assert ask(model) == ask(model, "check_over_time") == spf
    timed = deepcopy(model)
    timed["domains"]["group"]["domains"]["all"]["spf_delay"] = 2
    found = ask(timed)
    assert found["missing"] is None
    # A question already in the file needs the missing timer as well.
    saved = deepcopy(model)
    for change in found["changes"]:
        section, name = change["path"]
        saved.setdefault(section, {})[name] = change["value"]
    assert ask(saved) == spf
    # The simulator alone misses some of them, and the check tells it.
    for name in times:
        left = {key: value for key, value in times.items() if key != name}
        without = timed | {"rules": [{"nodes": "**", "set": left}]}
        assert (ask(without)["missing"] is None) == (name != "detection_time")
        assert name in ask(without, "check_over_time")["missing"]


def test_the_check_of_the_question_over_time_is_a_request_of_its_own(tmp_path):
    path = tmp_path / "model.yaml"
    times = {"detection_time": 1, "fib_update_time": 1, "local_repair": True}
    timers = {"nodes": "**", "set": times}
    model = _MODEL | {
        "units": {"rate": "Gb/s", "time": "s", "resolution": 0.0009765625},
        "rules": [timers],
        "domains": {"all": _MODEL["domains"]["all"] | {"spf_delay": 2}},
        "demands": {"d": _MODEL["demands"]["d"] | {"rate": 3}},
    }
    cause = {"failure": "any", "effect": "down", "element": {"link": "one"}}
    path.write_text(yaml.safe_dump(model))
    with closing(open_workspace(path)) as workspace:
        (key,) = [
            one["id"]
            for one in workspace.project_view()["inventory"]
            if one["name"] == path.name
        ]
        source = workspace.source({"id": key})
        body = {
            "id": key,
            "revision": source["revision"],
            "question": "q",
            "causes": [cause],
            "name": "model",
        }

        def ask(document, check=False):
            text = {"text": yaml.safe_dump(document)}
            call = workspace.check_over_time if check else workspace.preview_over_time
            return call(body | text)

        assert ask(model)["missing"] is None
        assert ask(model, check=True) == {"study": False, "row": 0, "missing": None}
        # NetLab has a question for more traffic too, and only the simulator refuses it.
        assert ask(model | {"demands": _MODEL["demands"]})["changes"]
        with pytest.raises(WorkspaceError, match="NetLab-Sim cannot limit traffic"):
            ask(model | {"demands": _MODEL["demands"]}, check=True)
        workspace.cancel_inspection({"id": "left"})
        with pytest.raises(WorkspaceError, match="cancelled"):
            workspace.check_over_time(
                body | {"text": yaml.safe_dump(model)}, inspection="left"
            )


def test_a_compared_failure_over_time_keeps_what_the_second_run_knows(tmp_path):
    model = _time_model()
    question = {"type": "loss_over_time", "demands": "d", "failures": "any"}
    # The routes need 2.5 s.
    model["questions"] = {"q": question | {"horizon": 2}}
    names = "one.run.json", "two.run.json"
    run_jobs([ModelJob(name, model, tmp_path / name, workers=1) for name in names])
    with closing(open_workspace(tmp_path)) as workspace:
        ids = {one["name"]: one["id"] for one in workspace.project_view()["files"]}
        body = {"id": ids[names[0]], "other": ids[names[1]]}
        (listed,) = workspace.screen_compare(body)["lists"]
        gaps = [row["their_after"]["gap"] for row in listed["rows"] if row["case"]]
        assert [gap["kind"] for gap in gaps] == ["not_reached"] * 2


def test_a_compared_failure_says_why_the_second_run_has_no_fullest_link(tmp_path):
    """The reading of the second run reaches the page with its reason."""
    model = deepcopy(_MODEL)
    model["demands"]["d"]["rate"] = 3
    names = "one.run.json", "two.run.json"
    run_jobs([ModelJob(name, model, tmp_path / name, workers=1) for name in names])
    path = tmp_path / names[1]
    record = json.loads(path.read_text(encoding="utf-8"))
    (question,) = record["questions"]
    document = question["observation"]["document"]
    cases = document["answers"][0]["result"]["studies"][0]["cases"]
    # A record can leave out the fullest link of a case.
    cases[1]["readings"]["case.fullest"] = {"unavailable": "not_recorded"}
    question["expected"]["answer_sha256"] = fingerprint(document)
    record["content_sha256"] = _content_digest(record)
    path.write_text(json.dumps(record), encoding="utf-8")
    with closing(open_workspace(tmp_path)) as workspace:
        ids = {one["name"]: one["id"] for one in workspace.project_view()["files"]}
        body = {"id": ids[names[0]], "other": ids[names[1]]}
        (listed,) = workspace.screen_compare(body)["lists"]
    theirs = [row["their_fullest"] for row in listed["rows"] if row["case"]]
    assert theirs[0]["value"] is None and theirs[1]["value"]["exact"] == "3/10"
    assert theirs[0]["gap"]["kind"] == "not_recorded" and theirs[1]["gap"] is None


def test_the_failures_of_two_records_are_compared_by_their_checked_versions(
    tmp_path, monkeypatch
):
    asked = []

    def inspect(operation, *arguments, **limits):
        asked.append(operation)
        return run_inspection(operation, *arguments, **limits)

    run_inspection = workspace_module.inspect
    monkeypatch.setattr(workspace_module, "inspect", inspect)
    path = tmp_path / "other.run.json"
    primary = deepcopy(_MODEL)
    primary["questions"]["second"] = deepcopy(primary["questions"]["q"])
    left = tmp_path / "r.run.json"

    def publish(rate):
        model = deepcopy(primary)
        model["demands"]["d"]["rate"] = rate
        run_jobs((ModelJob("other", model, path, workers=1),), overwrite=True)

    run_jobs((ModelJob("r", primary, left, workers=1),))
    publish(14)
    with closing(open_workspace(tmp_path)) as workspace:
        ids = {one["name"]: one["id"] for one in workspace.project_view()["files"]}
        body = {"id": ids["r.run.json"], "other": ids["other.run.json"]}
        found = workspace.screen_compare(body)
        listed, second = found["lists"]
        after = listed["metrics"]["after"]
        assert (after["before"]["exact"], after["after"]["exact"]) == ("7/12", "9/14")
        assert after["delta"] is None and "offered traffic" in after["reason"]
        assert all(
            row.keys() <= {"case", "after", "their_after", "fullest", "their_fullest"}
            for row in listed["rows"]
        )
        pinned = {**body, "other_revision": found["other_revision"]}
        assert workspace.screen_compare(pinned) == found
        ordered = {
            "id": body["id"],
            "revision": read_run(left).content_sha256,
            "view": "failures",
            "compare": {"id": body["other"], "revision": found["other_revision"]},
        }
        assert listed["show_losses"] and listed["theirs"]["after"]["at_case"]["causes"]
        for tab in (listed, second):
            scope = {**ordered, "question": tab["question"], "study": tab["study"]}
            limited = workspace.screen_record({**scope, "limit": 1})["list"]
            (worst,) = limited["rows"]
            assert limited["found"] == 2
            their_row = next(one for one in tab["rows"] if one["case"] == worst["case"])
            assert their_row["their_after"]["value"]["exact"] == "9/14"
            full = workspace.screen_record({**scope, "query": "A", "limit": 1000})[
                "list"
            ]
            assert full["rows"][0]["case"] == worst["case"] and len(full["rows"]) == 2
        assert asked.count("compare_failures") == 1
        with pytest.raises(WorkspaceError) as caught:
            workspace.screen_compare({**pinned, "revision": "0" * 64})
        assert caught.value.code == "record_changed"
        publish(15)
        with pytest.raises(WorkspaceError) as caught:
            workspace.screen_compare(pinned)
        assert caught.value.code == "comparison_changed"
        with pytest.raises(WorkspaceError) as caught:
            workspace.screen_record(ordered)
        assert caught.value.code == "comparison_changed"
        listed, _ = workspace.screen_compare(body)["lists"]
        assert listed["metrics"]["after"]["after"]["exact"] == "2/3"
        with pytest.raises(WorkspaceError):
            workspace.screen_compare({"id": body["id"]})
