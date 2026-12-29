"""`netlab screens` keeps the summaries of records it has read and checked."""

import gc
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from netlab import (
    RecordError,
    _screen_cache,
    read_plan,
    read_run,
    run_jobs,
    run_record,
    tasks,
    write_plan,
)
from netlab.cli import main
from netlab.study_file import read_study_file
from netlab.tasks import TaskQueue
from netlab.views import (
    ScreenStudy,
    case_screen_view,
    screen_report,
    study_view,
    table_view,
)
from tests.test_screen_views import STATIC

STUDY = (
    STATIC.replace("capacity: 10", "capacity: $capacity")
    .replace(
        "study: {}",
        """study:
  vars: {design: {A: {capacity: 8}, B: {capacity: 10}}}
  metrics: [delivered]
  baseline: {design: A}
""",
    )
    .replace(
        "questions: {",
        "questions: {most: {type: max_scale, demands: d, resolution: 0.5}, ",
    )
)
SELECTION = {"selection": {"question": "placed", "study": "cable"}}


@pytest.fixture(scope="module")
def published(tmp_path_factory):
    root = tmp_path_factory.mktemp("published")
    source, plan = root / "study.yaml", root / "study.plan.json"
    source.write_text(STUDY)
    file = read_study_file(source, output_dir=root)
    jobs = [replace(job, workers=1) for job in file.jobs]
    write_plan(plan, run_jobs(jobs, report=file.settings, processes=1).study)
    return plan, [job.output for job in jobs]


@pytest.fixture
def records(published, tmp_path):
    """Copies of the records, so that a test can change them."""
    plan, outputs = published
    copies = [tmp_path / path.name for path in outputs]
    for path, copy in zip(outputs, copies, strict=True):
        copy.write_bytes(path.read_bytes())
    return plan, copies


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(_screen_cache, "_cache_root", lambda: tmp_path / "cache")
    return tmp_path / "cache/screen-summaries"


@pytest.fixture
def reads(monkeypatch):
    """The records that were read in full."""
    original, found = run_record._decode_record, []

    def counted(record):
        found.append(record.get("row"))
        return original(record)

    monkeypatch.setattr(run_record, "_decode_record", counted)
    return found


@pytest.fixture
def ask(tmp_path, capsys):
    def ask(screen, paths, request=SELECTION, *options):
        file = tmp_path / "request.json"
        file.write_text(json.dumps(request))
        # One reader is this process, where a test can count what it reads.
        command = ["screens", screen, *map(str, paths), "--request", str(file)]
        main([*command, "--jobs", "1", *options])
        return capsys.readouterr().out

    return ask


def direct(plan_path, paths):
    """Build the study from the records themselves, without summaries in JSON."""
    plan = read_plan(plan_path)
    return ScreenStudy.from_runs(
        map(read_run, paths),
        expected=[job.row for job in plan.rows],
        report=screen_report(
            plan.report,
            title=plan_path.parent.name,
            coordinates={job.row: job.coordinates for job in plan.rows},
        ),
        plan_receipts=plan.receipts,
    )


def printed(answer):
    return json.dumps(answer, indent=2, allow_nan=False) + "\n"


def test_a_table_of_a_part_of_the_runs_says_so_beside_the_csv(
    published, folder, tmp_path, capsys
):
    plan, paths = published
    request = tmp_path / "request.json"
    request.write_text(json.dumps({**SELECTION, "table": "runs", "format": "csv"}))
    planned = len(paths)
    for given in (paths, paths[:1]):
        command = ["screens", "table", *map(str, given), "--plan", str(plan)]
        command += ["--request", str(request)]
        main(command)
        shown = capsys.readouterr()
        main(["--json", *command])
        data = json.loads(capsys.readouterr().out)["data"]
        assert data["runs"] == {"used": len(given), "planned": planned}
        assert data["csv"].rstrip("\n") == shown.out.rstrip("\n")
        warnings = []
        if len(given) < planned:
            warnings.append(f"Warning: The table has {len(given)} of {planned} runs")
            warnings.extend(
                f"Warning: {read_run(path).row}: Published record is unavailable."
                for path in paths[len(given) :]
            )
        assert shown.err.splitlines() == warnings


def test_standalone_table_csv_uses_the_requested_columns_for_any_record_count(
    published, folder, ask
):
    _, paths = published
    request = {**SELECTION, "table": "cases", "format": "csv"}
    single = ask("table", paths[:1], request).splitlines()[0]
    multiple = ask("table", paths, request).splitlines()[0]
    assert single == multiple
    assert {"seed", "scale", "lost (Gb/s)"} <= set(single.split(","))
    with_axes = {**request, "include_axes": True}
    explicit = ask("table", paths[:1], with_axes).splitlines()[0]
    assert "coordinate:design" in explicit.split(",")


def test_a_repeated_question_reads_no_record_again(published, folder, reads, ask):
    plan, paths = published
    study, names = direct(plan, paths), [read_run(path).row for path in paths]
    options = ("--plan", str(plan))
    load = study._records.__getitem__

    whole = study_view(study, **SELECTION)
    assert whole["bottleneck"]["boundaries"]
    for expected in (names, []):
        reads.clear()
        assert ask("study", paths, SELECTION, *options) == printed(whole)
        assert reads == expected

    # Every other question about the study starts from the same summaries.
    reads.clear()
    table = {**SELECTION, "table": "cases"}
    assert ask("table", paths, table, *options) == printed(
        table_view(study, load=load, **table)
    )
    assert reads == []

    # Link capacities are read on demand and then reused for the same records.
    table["table"] = "link_loads"
    expected = printed(table_view(study, load=load, **table))
    assert json.loads(expected)["rows"]
    assert ask("table", paths, table, *options) == expected and reads == names
    reads.clear()
    assert ask("table", paths, table, *options) == expected and reads == []
    for entry in folder.iterdir():
        if b'"loads":' in entry.read_bytes()[:400]:
            entry.unlink()
    assert ask("table", paths, table, *options) == expected and reads == names

    # The size of a failure group in the model needs its records once more.
    (group,) = whole["participants"]["rows"]
    query = group["composition_query"]
    for expected in (names[:1], []):
        reads.clear()
        assert ask("study", paths, query, *options) == printed(
            study_view(study, **query)
        )
        assert reads == expected

    # A case is drawn from its own record, which is read and checked each time.
    case = group["worst"]["case_query"]
    for _ in range(2):
        reads.clear()
        assert ask("case", paths, case, *options) == printed(
            case_screen_view(study, load=load, **case)
        )
        assert len(reads) == 1


def damage(entry, other):
    entry.write_bytes(b"damaged")


def cut_short(entry, other):
    entry.write_bytes(entry.read_bytes()[:-20])


def edit(entry, other):
    data = entry.read_bytes()
    changed = data.replace(b'"status":"completed"', b'"status":"incomplete"')
    assert changed != data
    entry.write_bytes(changed)


def put_another_record_there(entry, other):
    entry.write_bytes(other.read_bytes())


def link_elsewhere(entry, other):
    held = entry.with_name("held")
    entry.rename(held)
    entry.symlink_to(held)


def share_folder(entry, other):
    entry.parent.chmod(0o777)


@pytest.mark.parametrize(
    "change",
    [damage, cut_short, edit, put_another_record_there, link_elsewhere, share_folder],
)
def test_an_unreliable_summary_leads_to_the_record(
    published, folder, reads, ask, change
):
    _, paths = published
    answers = [ask("study", [path]) for path in paths]
    entry, other = (
        path
        for path in sorted(folder.iterdir())
        if b'"observations":' in path.read_bytes()
    )
    reads.clear()
    change(entry, other)
    assert [ask("study", [path]) for path in paths] == answers
    assert len(reads) == (2 if change is share_folder else 1)


def test_a_summary_belongs_to_exact_bytes_settings_and_code(
    records, folder, reads, ask, monkeypatch, capsys
):
    plan, (path, other) = records
    answer = ask("study", [path])
    path.write_bytes(path.read_bytes() + b"\n")
    assert ask("study", [path]) == answer and len(reads) == 2
    ask("study", [path, other], SELECTION, "--plan", str(plan))
    assert len(reads) == 4
    monkeypatch.setattr(_screen_cache, "_code", lambda: "another build")
    assert ask("study", [path]) == answer and len(reads) == 5

    # A stored summary never stands in for a record that no longer passes.
    record = json.loads(path.read_bytes())
    record["questions"][0]["name"] = "renamed"
    path.write_text(json.dumps(record))
    with pytest.raises(SystemExit) as refused:
        ask("study", [path])
    assert refused.value.code == 2 and str(path) in capsys.readouterr().err
    path.unlink()
    with pytest.raises(SystemExit):
        ask("study", [path])


def test_code_identity_follows_the_source(tmp_path, monkeypatch):
    package = tmp_path / "package"
    (package / "__pycache__").mkdir(parents=True)
    source = package / "module.py"
    source.write_text("value = 1\n")
    spec = SimpleNamespace(origin=str(package / "__init__.py"))
    monkeypatch.setattr(_screen_cache, "find_spec", lambda name: spec)
    code = _screen_cache._code.__wrapped__
    first = code()
    (package / "__pycache__/module.pyc").write_bytes(b"compiled")
    assert code() == first
    source.write_text("value = 2\n")
    assert code() != first


# A name that leads to the other record only while the file is opened once.
SWITCH = """
import os, sys
from netlab.cli import main

path, own, other, turn, *command = sys.argv[1:]
opened = 0

def lead_to(target):
    os.symlink(target, path + ".next")
    os.replace(path + ".next", path)

def switch(event, args):
    global opened
    if event == "open" and str(args[0]) == path:
        opened += 1
        if opened in (int(turn), int(turn) + 1):
            lead_to(other if opened == int(turn) else own)

lead_to(own)
sys.addaudithook(switch)
main(command)
"""


@pytest.mark.parametrize("turn", [1, 2, 3])
def test_a_summary_describes_the_bytes_that_were_checked(
    records, tmp_path, monkeypatch, ask, capsys, turn
):
    plan, (own, other) = records
    current, request = tmp_path / "current.run.json", tmp_path / "request.json"
    request.write_text(json.dumps(SELECTION))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    command = ["screens", "study", str(current), "--request", str(request)]
    subprocess.run(
        [sys.executable, "-c", SWITCH, current, own, other, str(turn), *command],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    for path in (own, other):
        run = read_run(path)
        study = ScreenStudy.from_runs([run])
        assert ask("study", [path]) == printed(study_view(study, **SELECTION))
    own.write_text("{}")
    with pytest.raises(SystemExit) as refused:
        ask("study", [own], SELECTION, "--plan", str(plan))
    assert refused.value.code == 2 and str(own) in capsys.readouterr().err


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads every file")
def test_without_a_key_for_the_code_every_record_is_read(
    published, folder, reads, ask, monkeypatch, tmp_path
):
    _, paths = published
    answer = ask("study", paths)
    package = tmp_path / "package"
    package.mkdir()
    (package / "editors-note.txt").write_text("private")
    (package / "editors-note.txt").chmod(0)
    spec = SimpleNamespace(origin=str(package / "__init__.py"))
    monkeypatch.setattr(_screen_cache, "find_spec", lambda name: spec)
    monkeypatch.setattr(_screen_cache, "_code", _screen_cache._code.__wrapped__)
    entries = set(folder.iterdir())
    for _ in range(2):
        reads.clear()
        assert ask("study", paths) == answer and len(reads) == len(paths)
    assert set(folder.iterdir()) == entries


def test_a_question_needs_no_cache(published, tmp_path, monkeypatch, ask):
    _, paths = published
    blocked = tmp_path / "blocked"
    blocked.write_text("A file stands where the cache folder should be.")
    monkeypatch.setattr(_screen_cache, "_cache_root", lambda: blocked)
    first = ask("study", paths)
    assert ask("study", paths) == first


def test_jobs_read_in_parallel_what_is_not_stored(
    records, tmp_path, monkeypatch, reads, ask, capsys
):
    plan, paths = records
    # Worker processes find the cache through the environment.
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    options = ("--plan", str(plan))
    alone = printed(study_view(direct(plan, paths), **SELECTION))
    parallel = (*options, "--jobs", "2")
    reads.clear()
    assert ask("study", paths, SELECTION, *parallel) == alone
    assert reads == []
    # The workers have stored the summaries, so that nobody needs a worker again.
    queue = tasks.TaskQueue
    monkeypatch.delattr(tasks, "TaskQueue")
    assert ask("study", paths, SELECTION, *parallel) == alone
    assert reads == []
    paths[1].write_bytes(paths[1].read_bytes() + b"\n")
    assert ask("study", paths, SELECTION, *parallel) == alone
    assert len(reads) == 1
    monkeypatch.setattr(tasks, "TaskQueue", queue, raising=False)
    reads.clear()
    whole = json.loads(alone)["participants"]["rows"][0]
    query = whole["composition_query"] | {"focus": None}
    first = ask("study", paths, query, *parallel)
    reads.clear()
    assert ask("study", paths, query, *options) == first
    assert reads == []

    # The first record in the order of the command names the refusal, also if the
    # second one cannot even be opened.
    paths[0].write_text("{}")
    paths[1].write_text("[]")
    for present in (True, False):
        errors = []
        for jobs in ("1", "2"):
            with pytest.raises(SystemExit) as refused:
                ask("study", paths, SELECTION, *options, "--jobs", jobs)
            assert refused.value.code == 2
            errors.append(capsys.readouterr().err)
        assert errors[0] == errors[1] and str(paths[0]) in errors[0]
        if present:
            paths[1].unlink()


def test_jobs_must_be_positive(published, ask, capsys):
    with pytest.raises(SystemExit) as refused:
        ask("study", published[1], SELECTION, "--jobs", "0")
    assert refused.value.code == 2
    assert "--jobs requires a positive integer" in capsys.readouterr().err


def test_a_read_restores_the_garbage_collector(records, tmp_path, monkeypatch):
    _, (path, other) = records
    # Worker processes find the cache through the environment.
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    before, during = gc.get_threshold(), []

    def make(run, file_sha256):
        during.append(gc.get_threshold())
        return {}

    _screen_cache._checked(path, make)
    assert during != [before] and gc.get_threshold() == before
    other.write_text("{}")
    with pytest.raises(ValueError):
        _screen_cache._checked(other, make)
    assert gc.get_threshold() == before

    # A worker process keeps its own setting between two records.
    with TaskQueue(1) as queue:
        first = queue.submit(gc.get_threshold).result()
        queue.submit(_screen_cache._summary, path, {}).result()
        assert queue.submit(gc.get_threshold).result() == first


@pytest.mark.parametrize(
    ("payload", "rule"),
    [
        (b'{"schema":"netlab-run/7"}', "record-version"),
        (b'{"schema":"netlab-run/10",', "record-damaged"),
    ],
)
def test_summary_parts_and_cli_keep_record_refusal(
    records, folder, monkeypatch, tmp_path, capsys, payload, rule
):
    _, (path, _) = records
    revision = read_run(path).content_sha256
    path.write_bytes(payload)
    original, opened = Path.open, []

    def open_counted(self, *args, **kwargs):
        if self == path:
            opened.append(self)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_counted)
    with pytest.raises(RecordError) as direct:
        read_run(path)
    request = tmp_path / "request.json"
    request.write_text(json.dumps(SELECTION))
    for read in (
        lambda: next(_screen_cache.record_summaries([path], {})),
        lambda: _screen_cache.record_parts(
            "loads", {revision: (path, {"revision": revision})}
        ),
    ):
        opened.clear()
        with pytest.raises(RecordError) as refused:
            read()
        assert refused.value.issue == direct.value.issue
        assert opened == [path]
    with pytest.raises(SystemExit) as refused:
        main(["--json", "screens", "study", str(path), "--request", str(request)])
    assert refused.value.code == 2
    assert json.loads(capsys.readouterr().out)["issues"] == [direct.value.issue]
    assert direct.value.issue["rule"] == rule


def test_a_stored_network_belongs_to_its_model_and_code(folder, tmp_path, monkeypatch):
    """Whatever stands under its name, a comparison reads the facts of the model or none."""
    staging, network = tmp_path / "staging", {"facts": {}, "links": {"x": "ab"}}
    staging.mkdir()
    first, second = "1" * 64, "2" * 64
    _screen_cache.write_network(first, staging, network)
    assert _screen_cache.read_network(first, staging) == network
    whole = (staging / first).read_bytes()

    for other in (whole, whole[:-9], whole[:-1] + b"?", b""):
        (staging / second).write_bytes(other)
        assert _screen_cache.read_network(second, staging) is None
    entry = _screen_cache.read_part("network", first, first)
    assert entry is not None
    (staging / second).unlink()
    _screen_cache.write_part("network", second, second, {"packed": entry["packed"]})
    assert _screen_cache.read_network(second, staging) is None

    # A damaged file of this server leaves the entry that later servers read.
    (staging / first).write_bytes(whole[:-9])
    assert _screen_cache.read_network(first, staging) == network
    monkeypatch.setattr(_screen_cache, "_code", lambda: "another version")
    (staging / first).write_bytes(whole)
    assert _screen_cache.read_network(first, staging) is None
