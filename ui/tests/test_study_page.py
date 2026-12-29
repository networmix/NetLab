"""What the page of a study asks of the workspace: the runs of a project, and two of them."""

import json
from hashlib import sha256
from queue import Queue
from shutil import copytree
from threading import Event
from time import monotonic, sleep

import pytest
import yaml

from netlab import ModelJob, read_plan, read_run, readings, run_jobs, write_plan
from netlab.artifacts import fingerprint
from netlab.jobs import _publish, _run_job
from netlab.views import (
    RunExplorer,
    record_header,
    screen_cache,
    screen_report,
    screen_summary,
)
from netlab_ui import _screen_networks
from netlab_ui import workspace as workspace_module
from netlab_ui._screen_networks import ScreenNetworks
from netlab_ui.workspace import WorkspaceError, open_workspace
from tests.record_samples import answer_of, cases_of, fail_placement
from tests.test_screen_variants import linked_study
from tests.test_screen_views import STATIC
from ui.tests.test_workspace import wait_for_screen_rows

TWO_NODES = """\
units: {{rate: Gb/s}}
network:
  nodes: {{A: {{}}, B: {{}}}}
  links:
    ab: {{ends: [A, B], capacity: {capacity}}}
domains:
  net: {{nodes: '**', forwarding: {{routing: shortest_paths, admission: none}}}}
demands:
  one: {{source: A, destination: B, rate: 15}}
questions:
  placed: {{type: placement, demands: '*'}}
"""


@pytest.fixture(autouse=True)
def cache_folder(tmp_path, monkeypatch):
    """Start each Study test with a cold cache, including in spawned readers."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / ".cache"))


def make_project(root):
    """Two runs in folders of their own, the second in other units, and one record."""
    root.mkdir()
    for name, options in (("first", {}), ("second", {"unit": "Mb/s", "scale": 1000})):
        jobs, batch = linked_study(root / name, rates=(10,), **options)
        write_plan(root / name / "study.plan.json", batch.study)
    (root / "alone").mkdir()
    copied = root / "alone" / "copy.run.json"
    copied.write_bytes(jobs[0].output.read_bytes())


@pytest.fixture(scope="module")
def prepared_project(tmp_path_factory):
    root = tmp_path_factory.mktemp("study-project") / "project"
    make_project(root)
    return root


@pytest.fixture
def project(tmp_path, prepared_project):
    root = tmp_path / "project"
    copytree(prepared_project, root)
    workspace = open_workspace(root)
    try:
        yield root, workspace
    finally:
        workspace.close()


def ready(workspace, request):
    reply = workspace.screen_variants(request)
    while reply["progress"]["running"] or reply.get("other_running"):
        wait_for_screen_rows(workspace, timeout=60)
        reply = workspace.screen_variants(request)
    return reply


def networks_ready(workspace, request):
    deadline = monotonic() + 30
    while True:
        reply = workspace.screen_variants(request)
        if not (
            reply["progress"]["running"]
            or reply.get("other_running")
            or reply["other"]["network_comparison"]["pending"]
        ):
            return reply
        assert monotonic() < deadline, "network comparison did not settle"
        sleep(0.03)


def area(other):
    (found,) = [one for one in other["metrics"] if one["metric"] == "bac.area"]
    return found["variants"]


def test_study_names_an_added_link_once():
    from netlab_model import build_model, read_document

    from netlab._screen_cache import network_facts
    from netlab_ui._changes import network_changes

    document = yaml.safe_load(STATIC)
    document.pop("study")
    models = [build_model(read_document(yaml.safe_dump(document), name="before.yaml"))]
    document["network"]["links"]["extra"] = {"ends": ["A", "B"], "capacity": 4}
    models.append(
        build_model(read_document(yaml.safe_dump(document), name="after.yaml"))
    )
    before, after = map(network_facts, models)
    for left, right, word in ((before, after, "added"), (after, before, "removed")):
        reported = network_changes(left, right)
        assert [
            row
            for row in reported["fields"]
            if row["kind"] in {"links", "link_members"}
        ] == [{"kind": "links", "status": word, "field": "", "count": 1}]


def test_network_facts_count_what_the_changes_of_the_models_name():
    from netlab_model import build_model, changes

    from netlab._screen_cache import network_facts
    from netlab_ui._changes import network_changes

    def model(**edits):
        document = yaml.safe_load(TWO_NODES.format(capacity=10))
        document["network"]["nodes"]["A"] = {"attrs": {"weight": 0.5, "core": True}}
        document["network"]["nodes"]["C"] = {"count": 2}
        document["network"]["links"]["bc"] = {"ends": ["B", "C"], "capacity": 10}
        for path, value in edits.items():
            *above, last = path.split("__")
            place = document
            for name in above:
                place = place[name]
            if value is None:
                del place[last]
            else:
                place[last] = value
        return build_model(document)

    def count(kind, field="", status="changed", count=1):
        return {"kind": kind, "field": field, "status": status, "count": count}

    before = model()
    for edits, expected in (
        ({}, []),
        ({"network__links__ab__capacity": 10.0}, []),
        ({"network__nodes__A__attrs__weight": 0.50}, []),
        (
            {"network__nodes__A__attrs": {"weight": 0.25, "core": 1}},
            [count("nodes", "attrs.core"), count("nodes", "attrs.weight")],
        ),
        ({"network__links__bc__capacity": 20}, [count("links", "capacity", count=2)]),
        ({"demands__one__rate": 16}, [count("demands", "rate")]),
        ({"units__rate": "Mb/s"}, [count("units")]),
        ({"questions__other": {"type": "placement", "demands": "*"}}, []),
    ):
        after = model(**edits)
        # The stored form is JSON, and a comparison reads it back.
        facts = [json.loads(json.dumps(network_facts(one))) for one in (before, after)]
        reported = network_changes(*facts)
        assert reported["fields"] == expected, edits
        named = [one for one in changes(before, after) if one.kind != "questions"]
        assert reported["total"] == len(named), edits


def test_two_runs_of_a_project_stand_side_by_side(project, monkeypatch):
    _, workspace = project
    listed = workspace.result_files({})
    files = {one["name"]: one["id"] for one in listed["files"]}
    # A plan stands for its records.
    assert files.keys() == {
        "alone/copy.run.json",
        "first/study.plan.json",
        "second/study.plan.json",
    }
    assert listed["truncated"] is False

    workspace.open_file({"id": files["first/study.plan.json"]})
    alone = ready(workspace, {})
    assert alone["other"] is None and alone["progress"]["ready"] == 2
    # A case opens in the record of its row, by the path in the project.
    assert [row["record"] for one in alone["variants"] for row in one["rows"]] == [
        "first/thin-10.run.json",
        "first/wide-10.run.json",
    ]

    request = {"other": files["second/study.plan.json"]}
    release = Event()
    calls = []
    compare = workspace._screen_network

    def held(left, right, stop):
        calls.append((left, right))
        assert release.wait(30)
        return compare(left, right, stop)

    monkeypatch.setattr(workspace, "_screen_network", held)
    try:
        both = ready(workspace, request)
        assert both["other"]["network_comparison"] == {
            "pairs": 2,
            "pending": 2,
            "unavailable": 0,
            "missing": 0,
        }
        assert both["metrics"] == alone["metrics"]
        assert [
            one["difference"]["estimate"]["approx"] for one in area(both["other"])
        ] == [0, 0]
        assert (
            workspace.screen_variants(request)["other"]["network_comparison"]["pending"]
            == 2
        )
    finally:
        release.set()
    both = networks_ready(workspace, request)
    assert both["metrics"] == alone["metrics"]
    assert both["other"]["progress"] == {"ready": 2, "total": 2, "running": False}
    assert [one["difference"]["estimate"]["approx"] for one in area(both["other"])] == [
        0,
        0,
    ]
    assert both["other"]["network_comparison"]["pending"] == 0
    assert len(both["other"]["network_differences"]) == 1
    for difference in both["other"]["network_differences"]:
        assert difference["own"] == ["thin-10", "wide-10"]
        assert {
            "kind": "links",
            "status": "changed",
            "field": "capacity",
            "count": 2,
        } in difference["network"]["fields"]
    assert len(calls) == 2 and len(set(calls)) == 2
    workspace.open_file({"id": files["second/study.plan.json"]})
    reversed_view = ready(workspace, {"other": files["first/study.plan.json"]})
    assert reversed_view["other"]["network_comparison"]["pending"] == 0
    assert len(calls) == 2
    workspace.open_file({"id": files["first/study.plan.json"]})

    # The sole variant supplies its own median for each plan variant, without pairing cases.
    single = networks_ready(workspace, {"other": files["alone/copy.run.json"]})["other"]
    assert single["progress"]["total"] == 1
    assert single["network_comparison"] == {
        "pairs": 2,
        "pending": 0,
        "unavailable": 0,
        "missing": 0,
    }
    assert [
        name
        for difference in single["network_differences"]
        for name in difference["own"]
    ] == ["thin-10", "wide-10"]
    first, second = area(single)
    assert first["median"] == second["median"] is not None
    assert not single["paired"]
    assert all(one["beside"] and one["comparable"] for one in (first, second))
    expected = [
        one["median"]["approx"] - first["median"]["approx"] for one in area(alone)
    ]
    assert [
        one["difference"]["estimate"]["approx"] for one in (first, second)
    ] == pytest.approx(expected)


def test_failed_network_comparison_leaves_other_pairs_and_retries_on_reopen(
    project, monkeypatch
):
    _, workspace = project
    files = {one["name"]: one["id"] for one in workspace.result_files({})["files"]}
    workspace.open_file({"id": files["first/study.plan.json"]})
    request = {"other": files["second/study.plan.json"]}
    calls = []

    def changes(left, right, stop):
        calls.append((left, right))
        if len(calls) == 1:
            raise OSError("Temporary storage is full")
        return {"total": 0, "fields": []}

    monkeypatch.setattr(workspace, "_screen_network", changes)
    first = workspace.screen_network_interest({})["visit"]
    compared = ready(workspace, {**request, "network_visit": first})
    assert compared["other"]
    checked = networks_ready(workspace, {**request, "network_visit": first})["other"]
    assert checked["network_comparison"] == {
        "pairs": 2,
        "pending": 0,
        "unavailable": 1,
        "missing": 0,
    }
    (failed,) = checked["network_differences"]
    assert failed["own"] == failed["other"]
    assert failed["own"] in (["thin-10"], ["wide-10"])
    assert failed["network"]["unavailable"] == "Temporary storage is full"
    assert failed["network"]["reading"]["state"] == "Not compared"
    assert len(calls) == 2

    workspace.screen_network_interest({"leave": first})
    second = workspace.screen_network_interest({})["visit"]
    try:
        retry = networks_ready(workspace, {**request, "network_visit": second})["other"]
        assert retry["network_comparison"]["unavailable"] == 0
        assert not retry["network_differences"]
        assert len(calls) == 3 and calls[2] == calls[0]
    finally:
        workspace.screen_network_interest({"leave": second})


def test_network_visit_stays_open_during_a_slow_read_and_renews_when_polled(
    project, monkeypatch
):
    _, workspace = project
    files = {one["name"]: one["id"] for one in workspace.result_files({})["files"]}
    workspace.open_file({"id": files["first/study.plan.json"]})
    ready(workspace, {})

    now = 0.0
    monkeypatch.setattr(_screen_networks, "_IDLE", 1)
    monkeypatch.setattr(_screen_networks, "monotonic", lambda: now)
    read = workspace._read_screen_row
    inspect = workspace_module.inspect
    release = Event()

    def slow_answer(operation, *args, **kwargs):
        nonlocal now
        if operation == "screen_view" and now == 0:
            now = 2.0  # One answer takes longer than the entire idle period.
        return inspect(operation, *args, **kwargs)

    def slow_row(row, report):
        if row.artifact.relative == ("second", "thin-10.run.json"):
            assert release.wait(10)
        return read(row, report)

    monkeypatch.setattr(workspace_module, "inspect", slow_answer)
    monkeypatch.setattr(workspace, "_read_screen_row", slow_row)
    visit = workspace.screen_network_interest({})["visit"]
    request = {"other": files["second/study.plan.json"], "network_visit": visit}
    try:
        partial = workspace.screen_variants(request)
        assert partial["other_running"]
        assert partial["other"]["progress"]["ready"] < 2
        assert not workspace._screen_networks.known(visit)
    finally:
        release.set()
    assert ready(workspace, request)["other"]["progress"]["ready"] == 2

    # Each poll occurs within one idle period of the previous answer. By the
    # second poll the first answer alone would no longer keep the visit open.
    now = 2.75
    assert workspace.screen_variants(request)["other_revision"]
    now = 3.5
    assert workspace.screen_variants(request)["other_revision"]

    now = 4.75
    with pytest.raises(WorkspaceError, match="The open comparison changed"):
        workspace.screen_variants(request)


def test_network_queue_keeps_only_wanted_pairs_and_prefers_the_new_view():
    started = Queue()
    release = Event()

    def compare(left, right, stop):
        started.put(((left, right), stop))
        assert release.wait(5)
        return {"total": 0}

    worker = ScreenNetworks(compare)
    first = worker.open()
    worker.want(first, [("a", "1"), ("a", "2"), ("shared", "1")])
    try:
        pair, first_stop = started.get(timeout=5)
        assert pair == ("a", "1")
        older = worker.open()
        worker.want(older, [("older", "1"), ("shared", "1")])
        latest = worker.open()
        worker.want(latest, [("b", "1"), ("shared", "1")])
        assert not first_stop.is_set()
        worker.leave(first)
        assert first_stop.is_set()
        release.set()
        assert started.get(timeout=5)[0] == ("b", "1")
        assert started.get(timeout=5)[0] == ("shared", "1")
        assert started.get(timeout=5)[0] == ("older", "1")
    finally:
        release.set()
        worker.close()
    assert started.empty()


def test_project_change_discards_the_in_flight_comparison_and_its_queue(
    project, tmp_path, monkeypatch
):
    _, workspace = project
    files = {one["name"]: one["id"] for one in workspace.result_files({})["files"]}
    workspace.open_file({"id": files["first/study.plan.json"]})
    before = workspace.screen_network_interest({})["visit"]
    begun = Queue()
    release = Event()

    def compare(left, right, stop):
        begun.put(stop)
        assert release.wait(15)
        return {"total": 0}

    monkeypatch.setattr(workspace, "_screen_network", compare)
    try:
        request = {"other": files["second/study.plan.json"], "network_visit": before}
        reply = ready(workspace, request)
        assert reply["other"]["network_comparison"]["pending"] == 2
        stop = begun.get(timeout=5)
        other = tmp_path / "next-project"
        other.mkdir()
        workspace._activate(other)
        assert stop.is_set()
        with pytest.raises(WorkspaceError, match="The open comparison changed"):
            workspace._screen_networks.known(before)
        after = workspace.screen_network_interest({})["visit"]
        assert not workspace._screen_networks.known(after)
    finally:
        release.set()
        workspace._screen_networks.close()
    assert begun.empty()


def test_network_matching_counts_a_pair_without_a_record(project, monkeypatch):
    root, workspace = project
    (root / "second" / "wide-10.run.json").unlink()

    def matching(left, right, stop):
        return {"total": 0, "fields": []}

    monkeypatch.setattr(workspace, "_screen_network", matching)
    files = {one["name"]: one["id"] for one in workspace.result_files({})["files"]}
    workspace.open_file({"id": files["first/study.plan.json"]})
    request = {"other": files["second/study.plan.json"]}
    ready(workspace, request)
    other = networks_ready(workspace, request)["other"]
    assert other["network_comparison"] == {
        "pairs": 2,
        "pending": 0,
        "unavailable": 0,
        "missing": 1,
    }
    (missing,) = other["network_differences"]
    assert missing["own"] == missing["other"] == ["wide-10"]
    assert missing["network"]["missing"]["other"]["state"] == "Record missing"
    assert missing["network"]["missing"]["other"]["message"]


def test_comparison_counts_unread_rows_as_pending(project, monkeypatch):
    _, workspace = project
    files = {one["name"]: one["id"] for one in workspace.result_files({})["files"]}
    workspace.open_file({"id": files["first/study.plan.json"]})
    ready(workspace, {})
    release = Event()
    read = workspace._read_screen_row

    def held(entry, report):
        assert release.wait(20)
        return read(entry, report)

    monkeypatch.setattr(workspace, "_read_screen_row", held)
    request = {"other": files["second/study.plan.json"]}
    try:
        reply = workspace.screen_variants(request)
        assert reply["other_running"]
        other = reply["other"]
        assert other["network_comparison"] == {
            "pairs": 2,
            "pending": 2,
            "unavailable": 0,
            "missing": 0,
        }
        assert not other["network_differences"]
    finally:
        release.set()


def test_a_changed_record_of_the_other_run_is_read_again(project):
    root, workspace = project
    files = {one["name"]: one["id"] for one in workspace.result_files({})["files"]}
    workspace.open_file({"id": files["first/study.plan.json"]})
    request = {"other": files["second/study.plan.json"]}
    assert ready(workspace, request)["other"]["progress"]["ready"] == 2
    # Another record in its place does not match the plan, and the plan still says
    # to which variant it belongs.
    (root / "second" / "wide-10.run.json").write_bytes(
        (root / "second" / "thin-10.run.json").read_bytes()
    )
    _, wide = area(ready(workspace, request)["other"])
    assert "median" not in wide or wide["median"] is None
    assert wide["other"] == {"type": "str", "value": "wide"} and wide["reason"]


def test_a_copied_project_reads_both_runs_from_the_copy(prepared_project, tmp_path):
    root = prepared_project
    copy = tmp_path / "copy"
    copytree(root, copy)
    originals = {record: record.read_bytes() for record in root.glob("*/*.run.json")}
    workspace = open_workspace(copy)
    try:
        # Refuse the absolute paths in the copied plans.
        for record in originals:
            record.write_bytes(b"{}")
        files = {one["name"]: one["id"] for one in workspace.result_files({})["files"]}
        workspace.open_file({"id": files["first/study.plan.json"]})
        reply = ready(workspace, {"other": files["second/study.plan.json"]})
        assert reply["progress"]["ready"] == reply["other"]["progress"]["ready"] == 2
        assert all("difference" in one for one in area(reply["other"]))
    finally:
        for record, data in originals.items():
            record.write_bytes(data)
        workspace.close()


def test_a_record_of_the_other_run_that_appears_later_is_read(project):
    root, workspace = project
    wide = root / "second" / "wide-10.run.json"
    whole = wide.read_bytes()
    wide.unlink()
    files = {one["name"]: one["id"] for one in workspace.result_files({})["files"]}
    workspace.open_file({"id": files["first/study.plan.json"]})
    request = {"other": files["second/study.plan.json"]}
    _, missing = area(ready(workspace, request)["other"])
    assert missing["median"] is None and "reason" in missing
    wide.write_bytes(whole)
    _, found = area(ready(workspace, request)["other"])
    assert found["median"] is not None


def test_a_record_that_is_still_read_says_so(project, monkeypatch):
    _, workspace = project
    files = {one["name"]: one["id"] for one in workspace.result_files({})["files"]}
    go_on, read = Event(), workspace._read_screen_row

    def held(entry, report):
        assert go_on.wait(60)
        return read(entry, report)

    monkeypatch.setattr(workspace, "_read_screen_row", held)
    workspace.open_file({"id": files["first/study.plan.json"]})
    try:
        reply = workspace.screen_variants({})
        assert reply["progress"]["ready"] == 0
        points = [one["points"][0] for one in area(reply)]
        assert {point["reason"] for point in points} == {
            "The published record is still being read."
        }
    finally:
        go_on.set()


def test_missing_foreign_and_damaged_records_say_so(project):
    root, workspace = project
    files = {one["name"]: one["id"] for one in workspace.result_files({})["files"]}
    thin, wide = (root / "first" / f"{name}-10.run.json" for name in ("thin", "wide"))
    whole = wide.read_bytes()

    def rows():
        workspace.open_file({"id": files["first/study.plan.json"]})
        reply = ready(workspace, {})
        return {row["row"]: row for one in reply["variants"] for row in one["rows"]}

    wide.write_bytes(thin.read_bytes())
    foreign = rows()["wide-10"]
    wide.write_bytes(whole[:3000])
    damaged = rows()["wide-10"]
    for row in (foreign, damaged):
        assert row["status"] == "refused" and row["revision"] is None
    assert foreign["issues"][0]["rule"] == "record-foreign"
    assert damaged["issues"][0]["rule"] == "record-damaged"
    assert foreign["issues"][0]["reading"]["state"] == "Different record"
    assert damaged["issues"][0]["reading"]["state"] == "Unreadable record"

    wide.unlink()
    found = rows()
    assert found["wide-10"]["status"] is None
    assert found["wide-10"]["issues"][0]["rule"] == "record-missing"
    assert found["thin-10"]["status"] == "completed"


def test_an_answer_about_the_rows_so_far_is_given_while_others_are_read(
    project, monkeypatch
):
    """Rows that are ready one after another do not keep the page without numbers."""
    _, workspace = project
    files = {one["name"]: one["id"] for one in workspace.result_files({})["files"]}
    read, inspect = workspace._read_screen_row, workspace_module.inspect
    first, second = Event(), Event()

    def read_in_turn(entry, report):
        if entry.name == "wide-10":
            assert second.wait(30)
        row = read(entry, report)
        if entry.name == "thin-10":
            first.set()
        return row

    def answer_late(operation, *values, **options):
        """The other row is ready before the answer about the first one."""
        reply = inspect(operation, *values, **options)
        if operation == "screen_view" and not second.is_set() and values[2]:
            second.set()
            wait_for_screen_rows(workspace, timeout=60)
        return reply

    monkeypatch.setattr(workspace, "_read_screen_row", read_in_turn)
    monkeypatch.setattr(workspace_module, "inspect", answer_late)
    workspace.open_file({"id": files["first/study.plan.json"]})
    workspace.screen_variants({})
    assert first.wait(30)
    while not any(reading.rows for reading in workspace._screen_reads.values()):
        sleep(0.01)
    reply = workspace.screen_variants({})
    assert reply["progress"] == {"ready": 1, "total": 2, "running": True}
    assert second.is_set()
    assert workspace.screen_variants({})["progress"] == {
        "ready": 2,
        "total": 2,
        "running": False,
    }


def test_a_run_of_a_study_has_its_numbers_before_the_others_end(tmp_path, monkeypatch):
    # The study names no question. The model of a row has the only one it can read.
    (tmp_path / "study.yaml").write_text("""
network:
  nodes: {a: {}, b: {}}
  links: {ab: {ends: [a, b], capacity: $capacity}}
domains:
  net: {nodes: "**", forwarding: {routing: shortest_paths}}
demands: {main: {source: a, destination: b, rate: 10}}
questions: {placed: {type: placement, demands: main}}
study:
  vars: {capacity: [6, 10]}
  metrics: [delivered]
  baseline: {capacity: 6}
""")
    workspace = open_workspace(tmp_path, rows_at_once=1)
    published, go_on = Event(), Event()
    event, read, seen = workspace._job_event, workspace._read_screen_row, []

    def held(*args):
        event(*args)
        if args[6] == "published" and not published.is_set():
            published.set()
            assert go_on.wait(60)

    def counted(entry, report):
        seen.append(entry.name)
        return read(entry, report)

    monkeypatch.setattr(workspace, "_job_event", held)
    monkeypatch.setattr(workspace, "_read_screen_row", counted)

    def medians(reply):
        (found,) = [m for m in reply["metrics"] if m["metric"] == "delivered"]
        return [
            [p["value"] and p["value"]["exact"] for p in one["points"]]
            for one in found["variants"]
        ]

    try:
        (entry,) = workspace.project_view()["files"]
        draft = workspace.source({"id": entry["id"]})
        chosen = {key: draft[key] for key in ("id", "revision")}
        job = workspace.start({"study": chosen})
        assert published.wait(60)
        workspace.screen_variants({})
        wait_for_screen_rows(workspace, timeout=60)
        during = workspace.screen_variants({})
        assert during["progress"] == {"ready": 1, "total": 2, "running": True}
        assert medians(during) == [["6/1"], [None]]
        go_on.set()
        while workspace.job_snapshot(job["id"])["status"] == "running":
            sleep(0.05)
        assert medians(ready(workspace, {})) == [["6/1"], ["10/1"]]
        # The plan changes nothing in what was read before.
        assert len(seen) == 2
    finally:
        go_on.set()
        workspace.close()


@pytest.mark.parametrize("study", [True, False])
def test_the_pages_open_no_record_that_the_workspace_has_just_solved(tmp_path, study):
    network = """
network:
  nodes: {a: {}, b: {}}
  links: {ab: {ends: [a, b], capacity: CAPACITY}}
domains:
  net: {nodes: "**", forwarding: {routing: shortest_paths}}
demands: {main: {source: a, destination: b, rate: 10}}
questions: {placed: {type: placement, demands: main}}
"""
    variants = """study:
  vars: {capacity: [6, 10]}
  metrics: [delivered]
  baseline: {capacity: 6}
"""
    text = network.replace("CAPACITY", "$capacity") + variants
    source = tmp_path / "own.yaml"
    source.write_text(text if study else network.replace("CAPACITY", "6"))
    folder = screen_cache._cache_root() / "screen-summaries"
    workspace = open_workspace(tmp_path)
    try:
        (entry,) = workspace.project_view()["files"]
        draft = workspace.source({"id": entry["id"]})
        chosen = {key: draft[key] for key in ("id", "revision")}
        job = workspace.start({"study": chosen} if study else {"model": chosen})
        while workspace.job_snapshot(job["id"])["status"] == "running":
            sleep(0.05)
        records = sorted(tmp_path.rglob("*.run.json"))
        assert len(records) == (2 if study else 1)
        kept = set(folder.iterdir())
        # A summary and a network for Study, a header and a first page for the record.
        assert len(kept) == 4 * len(records)
        plans = [read_plan(plan) for plan in tmp_path.rglob("plan.json")]
        report = screen_report(plans[0].report if plans else {})
        for path in records:
            run, digest = read_run(path), sha256(path.read_bytes()).hexdigest()
            summary = json.loads(json.dumps(screen_summary(run, report=report)))
            stored = screen_cache.read_summary(digest, report, run.content_sha256)
            assert stored == {**summary, "_file_sha256": digest}
            page = {k: v for k, v in screen_cache.FIRST_PAGE.items() if k != "view"}
            for part, value, request in (
                ("header", record_header(run), None),
                (
                    "failures",
                    RunExplorer(run).failures(**page),
                    screen_cache.FIRST_PAGE,
                ),
            ):
                found = screen_cache.read_part(
                    part, digest, run.content_sha256, request
                )
                assert found == json.loads(json.dumps(value))
        # Study takes these entries: a record that it opened would leave another one.
        ready(workspace, {})
        assert set(folder.iterdir()) == kept
    finally:
        workspace.close()


def test_a_study_without_metrics_opens_as_a_study_the_next_day(tmp_path):
    (tmp_path / "study.yaml").write_text("""
network:
  nodes: {a: {}, b: {}}
  links: {ab: {ends: [a, b], capacity: $capacity}}
domains:
  net: {nodes: "**", forwarding: {routing: shortest_paths}}
demands: {main: {source: a, destination: b, rate: 10}}
questions: {placed: {type: placement, demands: main}}
study: {vars: {capacity: [6, 10]}}
""")
    workspace = open_workspace(tmp_path)
    try:
        (entry,) = workspace.project_view()["files"]
        draft = workspace.source({"id": entry["id"]})
        job = workspace.start(
            {"study": {key: draft[key] for key in ("id", "revision")}}
        )
        while workspace.job_snapshot(job["id"])["status"] == "running":
            sleep(0.05)
    finally:
        workspace.close()

    workspace = open_workspace(tmp_path)
    try:
        (plan,) = workspace.result_files({})["files"]
        assert plan["kind"] == "plan"
        workspace.open_file({"id": plan["id"]})
        reply = ready(workspace, {})
        assert reply["progress"] == {"ready": 2, "total": 2, "running": False}
        assert [v["label"] for v in reply["variants"]] == ["capacity 6", "capacity 10"]
        assert (reply["question"], reply["metrics"]) == ("placed", [])
    finally:
        workspace.close()


def test_a_cancelled_study_opens_with_the_runs_that_it_has(tmp_path, monkeypatch):
    (tmp_path / "study.yaml").write_text(
        """
network:
  nodes: {a: {}, b: {}}
  links: {ab: {ends: [a, b], capacity: $capacity}}
domains:
  net: {nodes: "**", forwarding: {routing: shortest_paths}}
demands: {main: {source: a, destination: b, rate: 10}}
questions: {placed: {type: placement, demands: main}}
study: {vars: {capacity: ROWS}}
""".replace("ROWS", str(list(range(6, 38))))
    )
    workspace = open_workspace(tmp_path)
    monkeypatch.setattr(workspace, "_rows_at_once", 1)
    job_event, published, go_on = workspace._job_event, Event(), Event()

    def held(*args):
        job_event(*args)
        if args[6] == "published":
            published.set()
            assert go_on.wait(60)

    monkeypatch.setattr(workspace, "_job_event", held)
    try:
        (entry,) = workspace.project_view()["files"]
        draft = workspace.source({"id": entry["id"]})
        job = workspace.start(
            {"study": {key: draft[key] for key in ("id", "revision")}}
        )
        assert published.wait(60)
        # The plan is there already, but it changes with every row of this job.
        (folder,) = tmp_path.glob("results-*")
        assert (folder / "plan.json").exists()
        assert {one["kind"] for one in workspace.result_files({})["files"]} == {"run"}
        workspace.cancel(job["id"])
        go_on.set()
        while workspace.job_snapshot(job["id"])["status"] != "cancelled":
            sleep(0.05)
        (plan,) = workspace.result_files({})["files"]
        assert plan["kind"] == "plan"
        workspace.open_file({"id": plan["id"]})
        reply = ready(workspace, {})
        done = reply["progress"]["ready"]
        assert reply["progress"] == {"ready": done, "total": 32, "running": False}
        assert 1 <= done < 32
        rows = [row for one in reply["variants"] for row in one["rows"]]
        rules = [one["issues"][0]["rule"] for one in rows if one["issues"]]
        assert rules == ["record-not-published"] * (32 - done)
    finally:
        go_on.set()
        workspace.close()


def test_a_run_of_no_project_file_is_refused(project):
    _, workspace = project
    files = {one["name"]: one["id"] for one in workspace.result_files({})["files"]}
    workspace.open_file({"id": files["first/study.plan.json"]})
    with pytest.raises(WorkspaceError):
        ready(workspace, {"other": "nothing"})


def test_a_record_of_its_own_stays_a_study_of_one(project):
    root, workspace = project
    other = root / "alone" / "other.run.json"
    doc = yaml.safe_load(STATIC)
    doc.pop("study")
    job = ModelJob("other", doc, other, workers=1)
    _publish(job, _run_job(job))
    files = {one["name"]: one["id"] for one in workspace.result_files({})["files"]}
    names = {"alone/copy.run.json": None, "alone/other.run.json": None}
    # There and back, without another start of the server.
    for name in (*names, *names):
        workspace.open_file({"id": files[name]})
        request = {"record": files[name]}
        answer = ready(workspace, request)
        assert answer["progress"]["total"] == 1
        (variant,) = answer["variants"]
        assert [row["record"] for row in variant["rows"]] == [name]
        names[name] = names[name] or answer["snapshot"]
        assert answer["snapshot"] == names[name]
        cases = workspace.screen_study(
            {**request, "selection": {"question": answer["question"]}}
        )
        assert cases["snapshot"] == answer["snapshot"]
    assert len(set(names.values())) == 2


@pytest.mark.parametrize(
    "population", ["enumerated", "sampled", "all_failed", "no_studies"]
)
def test_study_and_tables_keep_a_record_with_missing_case_rows(tmp_path, population):
    doc = yaml.safe_load(STATIC)
    doc.pop("study")
    if population in {"sampled", "all_failed"}:
        doc["failures"]["cable"]["probability"] = 1
        doc["questions"]["placed"].update(iterations=3, seed=2)
    job = ModelJob("record", doc, tmp_path / "failed.run.json", workers=1)
    record = _run_job(job)
    (question,) = record["questions"]
    failure = "capacity sharing did not settle"
    if population == "no_studies":
        answer_of(record, "placed")["result"]["studies"] = []
        question["failure_seeds"] = []
    else:
        cases = cases_of(record, "placed")
        for case in cases if population == "all_failed" else cases[:1]:
            fail_placement(
                record, "placed", case["index"], failure, kind="loss_iteration"
            )
    question["expected"]["answer_sha256"] = fingerprint(
        question["observation"]["document"]
    )
    _publish(job, record)

    run = read_run(job.output)
    summary = screen_summary(run)
    facts = summary["question_facts"]["placed"]
    if population in {"all_failed", "no_studies"}:
        assert facts["readings"] == []
        assert facts["demand"] is None
        reason = (
            "The study has no cases"
            if population == "no_studies"
            else f"Case 0 failed: {failure}"
        )
        assert facts["demand_reason"] == reason
    else:
        assert run["placed"].cases[1].failure is None
        assert [reading["case"] for reading in facts["readings"]] == [1]
        assert facts["demand"]["total"]["exact"] == "10/1"

    workspace = open_workspace(tmp_path)
    try:
        (entry,) = workspace.result_files({})["files"]
        request = {"record": entry["id"]}
        workspace.open_file({"id": entry["id"]})
        answer = ready(workspace, request)
        assert answer["progress"] == {"ready": 1, "total": 1, "running": False}
        selection = {"question": "placed", "study": "cable"}
        table = workspace.screen_table(
            {**request, "table": "cases", "selection": selection}
        )
        assert table["progress"] == answer["progress"]
        if population == "no_studies":
            assert table["rows"] == []
        else:
            assert {row["case"] for row in table["rows"]} == {0, 1}
            failed = next(row for row in table["rows"] if row["case"] == 0)
            assert failed["failed"] == failure
    finally:
        workspace.close()


def test_a_plan_of_two_files_names_the_study_and_the_file_of_each_row(tmp_path):
    project = tmp_path / "sizes"
    project.mkdir()
    report = {
        "metrics": ["delivered"],
        "placement": "placed",
        "axis": "size",
        "baseline": "small",
    }
    jobs = []
    for name, capacity in (("small", 10), ("large", 20)):
        source = project / f"{name}.yaml"
        source.write_text(TWO_NODES.format(capacity=capacity), encoding="utf-8")
        output = project / f"{name}.run.json"
        size = {"size": name}
        jobs.append(
            ModelJob(
                name, source, output, workers=1, coordinates=size, **readings(report)
            )
        )
    write_plan(project / "both.plan.json", run_jobs(jobs, report=report).study)
    workspace = open_workspace(project)
    try:
        ids = {one["name"]: one["id"] for one in workspace.project_view()["files"]}
        opened = workspace.open_file({"id": ids["both.plan.json"]})
        assert opened["record_source"] is None
        assert opened["record_study"] == {
            "name": "sizes",
            "sources": [
                {
                    "name": f"{name}.yaml",
                    "id": ids[f"{name}.yaml"],
                    "read": {"libraries": [], "results": [], "inputs": []},
                    "rows": [name],
                }
                for name in ("small", "large")
            ],
        }
        asked = {
            "id": ids["both.plan.json"],
            "revision": opened["record_revision"],
        }
        assert workspace.screen_inputs(asked)["changes"] == []
        with (project / "large.yaml").open("a", encoding="utf-8") as file:
            file.write("# later\n")
        (change,) = workspace.screen_inputs(asked)["changes"]
        assert change["name"] == "large.yaml"
        run = workspace.open_file({"id": ids["small.run.json"]})
        assert run["record_source"]["name"] == "small.yaml"
        assert run["record_study"] is None
    finally:
        workspace.close()
