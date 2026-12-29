"""The page that a record opens on comes from the cache only for bytes that were checked."""

import json
import re
from contextlib import closing
from pathlib import Path
from threading import Event

import pytest

from netlab import RecordError, _screen_cache
from netlab import run_record as records
from netlab.jobs import run_jobs
from netlab_ui import _inspection as inspection
from netlab_ui._project_files import ProjectFiles
from netlab_ui.errors import WorkspaceError
from netlab_ui.examples import make_example

PAGE = {"view": "failures"}
CASE = {"view": "failure", "question": "duct-cut", "study": 0, "case": 1}


@pytest.fixture(scope="module")
def solved(tmp_path_factory):
    example = make_example("shared", tmp_path_factory.mktemp("solved"))
    job = example.jobs[0]
    run_jobs((job,), inputs=example.inputs, overwrite=False)
    return job.output.read_bytes()


@pytest.fixture
def record(solved, tmp_path, monkeypatch):
    monkeypatch.setattr(_screen_cache, "_cache_root", lambda: tmp_path / "cache")
    monkeypatch.setattr(inspection, "enter_worker", lambda limit: None)
    path = tmp_path / "project" / "shared.run.json"
    path.parent.mkdir()
    path.write_bytes(solved)
    return path


@pytest.fixture
def reads(monkeypatch):
    """The complete checks of a record in this process."""
    found, check = [], records._read_checked

    def counted(path, data=None):
        found.append(Path(path).name)
        return check(path, data)

    monkeypatch.setattr(records, "_read_checked", counted)
    return found


class Commands:
    """The commands of a parent. ``None`` is a pause longer than the first page takes."""

    def __init__(self, commands, staged):
        self.commands, self.staged = list(commands), staged

    def __enter__(self):
        return self

    def __exit__(self, *error):
        pass

    def poll(self, seconds):
        self.staged.unlink(missing_ok=True)
        if self.commands and self.commands[0] is None:
            del self.commands[0]
            return False
        return True

    def recv_bytes(self, limit):
        # The parent removes the staged file after the first reply.
        self.staged.unlink(missing_ok=True)
        while self.commands and self.commands[0] is None:
            del self.commands[0]
        if not self.commands:
            raise EOFError
        return json.dumps(self.commands.pop(0)).encode()


class Replies(list):
    def __enter__(self):
        return self

    def __exit__(self, *error):
        pass

    def send_bytes(self, data):
        self.append(json.loads(data))


@pytest.fixture
def worker(record, tmp_path):
    """Run one worker with these commands and return its replies: the header comes first."""

    def run(*commands):
        target = tmp_path / "staged.run.json"
        replies = Replies()
        with closing(ProjectFiles(record.parent)) as project:
            artifact = project.artifact((record.name,))
            inspection._read_record(
                Commands(commands, target),
                replies,
                (artifact, target, None),
                inspection.PROCESS_MEMORY,
            )
        target.unlink(missing_ok=True)
        return replies

    return run


def test_the_second_opening_reads_the_record_only_for_another_view(worker, reads):
    header, page, case = worker(PAGE, CASE)
    assert reads == ["staged.run.json"] and "error" not in page

    reads.clear()
    again, *shown = worker(PAGE)
    assert again["value"].pop("_unread") and (again, shown) == (header, [page])
    assert reads == []
    assert worker(PAGE, CASE)[1:] == [page, case]
    assert reads == ["staged.run.json"]


def test_a_pause_after_the_first_page_reads_the_record(worker, reads):
    _, page, case = worker(PAGE, CASE)
    reads.clear()
    assert worker(PAGE, None)[1:] == [page] and len(reads) == 1
    assert worker(PAGE, None, CASE, CASE)[1:] == [page, case, case]
    assert len(reads) == 2
    reads.clear()
    assert worker(None, PAGE)[1:] == [page] and reads == []


@pytest.mark.parametrize("change", ["the file", "the code"])
def test_nothing_is_shown_for_unchecked_bytes_or_other_code(
    worker, reads, record, monkeypatch, change
):
    header, page = worker(PAGE)
    reads.clear()
    if change == "the code":
        monkeypatch.setattr(_screen_cache, "_code", lambda: "other")
        assert worker(PAGE) == [header, page]
    else:
        record.write_bytes(record.read_bytes().replace(b'"shared"', b'"snared"', 1))
        (refused,) = worker(PAGE)
        assert refused["error"][1] == "record-damaged"
    assert len(reads) == 1


def test_a_refused_record_leaves_nothing_in_the_cache(worker, record, tmp_path):
    record.write_bytes(record.read_bytes().replace(b'"shared"', b'"snared"', 1))
    for _ in range(2):
        (refused,) = worker(PAGE)
        assert refused["error"][1] == "record-damaged"
    assert not (tmp_path / "cache").exists()


def test_a_search_and_a_comparison_are_not_kept(worker, reads, tmp_path):
    orders = tmp_path / "orders.json"
    orders.write_text("[]")
    views = [PAGE | {"query": "duct"}, PAGE | {"loss_order_file": str(orders)}]
    worker(*views)
    kept = list((tmp_path / "cache").rglob("*.json"))
    assert len(kept) == 1
    worker(PAGE | {"limit": 1}, PAGE | {"limit": 2})
    assert len(list((tmp_path / "cache").rglob("*.json"))) == 3
    reads.clear()
    worker(views[0])
    assert len(reads) == 1


def test_a_failed_reading_in_a_pause_is_repeated_for_the_question(
    worker, monkeypatch, record
):
    _, _, case = worker(PAGE, CASE)
    check, failures = records._read_checked, [MemoryError()]

    def failing(path, data=None):
        if failures:
            raise failures.pop()
        return check(path, data)

    monkeypatch.setattr(records, "_read_checked", failing)
    assert worker(PAGE, None, CASE)[2:] == [case] and not failures
    refusal = RecordError("Broken", "record-damaged")
    failures[:] = [refusal, refusal]
    refused = worker(PAGE, None, CASE)[2]
    assert refused["error"][:2] == [str(refusal), "record-damaged"] and not failures


def test_the_reading_in_a_pause_keeps_the_memory_limit(monkeypatch):
    stopped = Event()

    def over(pid, memory):
        raise WorkspaceError("Too large", code="too_large")

    monkeypatch.setattr(inspection, "check_worker", over)
    monkeypatch.setattr(inspection.os, "_exit", lambda code: stopped.set())
    with inspection._own_limit(1):
        assert stopped.wait(10)


def test_a_question_to_an_unread_record_has_the_time_to_read_it(record, monkeypatch):
    seconds, receive = [], inspection._receive_reply

    def timed(*args, **options):
        seconds.append(options["seconds"])
        return receive(*args, **options)

    monkeypatch.setattr(inspection, "_receive_reply", timed)
    opening, view = inspection._RUN_OPEN_SECONDS, inspection.INSPECTION_SECONDS
    replies = []
    with closing(ProjectFiles(record.parent)) as project:
        artifact = project.artifact((record.name,))
        for _ in range(2):
            with closing(inspection.RunReader(closing=Event())) as reader:
                replies.append(
                    [
                        reader.open(artifact, source=record),
                        *(reader.case(dict(one)) for one in (PAGE, CASE, CASE)),
                    ]
                )
    assert replies[0] == replies[1]
    first = [opening, view, view, view]
    assert seconds == [*first, opening, *[opening + view] * 2, view]


def test_the_process_that_solves_a_row_stores_the_request_of_the_page():
    page = Path(inspection.__file__).parent / "static" / "pages" / "results" / "page.js"
    text = page.read_text(encoding="utf-8")
    first = re.search(r"const first = (\d+)", text)
    assert first is not None and int(first[1]) == _screen_cache.FIRST_PAGE["limit"]
    assert re.search(r'view: "failures", limit: all \? every : first,', text)
    assert re.search(r"state\.answer \? \{\} : \{ open_run: true \}", text)
