"""The page that a record opens on comes from the cache only for bytes that were checked."""

import json
import re
from contextlib import closing
from pathlib import Path
from threading import Event, Thread
from time import monotonic, sleep
from types import SimpleNamespace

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


class Parent:
    """Both ends of the pipes of a worker. ``None`` asks to read the record in a pause.

    As in ``RunReader``, an unread record is read and the question is repeated.
    """

    def __init__(self, commands, staged):
        self.commands, self.staged = list(commands), staged
        self.replies, self.asked = [], None

    def __enter__(self):
        return self

    def __exit__(self, *error):
        pass

    def recv_bytes(self, limit):
        # The parent removes the staged file after the first reply.
        self.staged.unlink(missing_ok=True)
        if not self.commands:
            raise EOFError
        self.asked = self.commands.pop(0)
        return json.dumps(self.asked or inspection._READ).encode()

    def send_bytes(self, data):
        reply = json.loads(data)
        if reply.get("value") == inspection._UNREAD:
            self.commands[:0] = [inspection._READ, self.asked]
        elif self.asked is None and self.replies:
            pass
        elif self.asked != inspection._READ:
            self.replies.append(reply)
        elif "error" in reply:
            # The question gets the refusal of the reading.
            del self.commands[0]
            self.replies.append(reply)


@pytest.fixture
def worker(record, tmp_path):
    """Run one worker with these commands and return its replies: the header comes first."""

    def run(*commands):
        target = tmp_path / "staged.run.json"
        parent = Parent(commands, target)
        with closing(ProjectFiles(record.parent)) as project:
            artifact = project.artifact((record.name,))
            inspection._read_record(
                parent,
                parent,
                (artifact, target, None),
                inspection.PROCESS_MEMORY,
            )
        target.unlink(missing_ok=True)
        return parent.replies

    return run


def test_the_second_opening_reads_the_record_only_for_another_view(worker, reads):
    header, page, case = worker(PAGE, CASE)
    assert reads == ["staged.run.json"] and "error" not in page

    reads.clear()
    again, *shown = worker(PAGE)
    assert again["value"].pop("unread") and (again, shown) == (header, [page])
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


@pytest.fixture
def opened(record, monkeypatch):
    """Open a record whose first page is in the cache, with the requests that it makes."""
    asked, receive = [], inspection._receive_reply

    def timed(*args, **options):
        command = options.get("command")
        asked.append((command and json.loads(command[1]), options["seconds"]))
        return receive(*args, **options)

    with closing(ProjectFiles(record.parent)) as project:
        artifact = project.artifact((record.name,))

        def read(pause):
            monkeypatch.setattr(inspection, "_PAUSE_SECONDS", pause)
            reader = inspection.RunReader(closing=Event())
            return reader, reader.open(artifact, source=record)

        reader, header = read(60)
        with closing(reader):
            replies = [header, *(reader.case(dict(one)) for one in (PAGE, CASE))]
        monkeypatch.setattr(inspection, "_receive_reply", timed)
        yield read, asked, replies


OPENING, VIEW = inspection._RUN_OPEN_SECONDS, inspection.INSPECTION_SECONDS


def test_a_question_does_not_share_its_time_with_the_reading(opened):
    read, asked, replies = opened
    reader, header = read(60)
    with closing(reader):
        assert [header, reader.case(dict(PAGE)), reader.case(dict(CASE))] == replies
        assert reader.case(dict(PAGE)) == replies[1]
    questions = [(PAGE, VIEW), (CASE, VIEW), (inspection._READ, OPENING)]
    assert asked == [(None, OPENING), *questions, (CASE, VIEW), (PAGE, VIEW)]


def wait_for(done):
    deadline = monotonic() + 30
    while not done():
        assert monotonic() < deadline
        sleep(0.01)


def test_a_reading_in_a_pause_has_the_limits_of_an_opening(opened):
    read, asked, replies = opened
    reader, _ = read(0)
    with closing(reader):
        assert reader.case(dict(PAGE)) == replies[1]
        wait_for(lambda: not reader._unread)
        assert reader.case(dict(CASE)) == replies[2]
    questions = [(PAGE, VIEW), (inspection._READ, OPENING), (CASE, VIEW)]
    assert asked == [(None, OPENING), *questions]


@pytest.mark.parametrize("end", ["a refusal", "a cancelled question", "a closed page"])
def test_a_question_does_not_outwait_a_reading_that_ends(opened, monkeypatch, end):
    read, _, _ = opened
    receive, reading, go_on = inspection._receive_reply, Event(), Event()

    def stalled(*args, **options):
        if (command := options.get("command")) is None or json.loads(
            command[1]
        ) != inspection._READ:
            return receive(*args, **options)
        reading.set()
        while not go_on.wait(0.01):
            inspection._check_closing(options["closing"])
        raise WorkspaceError("Too large", code="too_large", status=503)

    monkeypatch.setattr(inspection, "_receive_reply", stalled)
    reader, _ = read(0)
    refusals = []

    def ask():
        try:
            reader.case(dict(CASE), cancel=lambda: end == "a cancelled question")
        except WorkspaceError as error:
            refusals.append(error.code)

    with closing(reader):
        reader.case(dict(PAGE))
        assert reading.wait(30) and reader.alive()
        question = Thread(target=ask)
        question.start()
        if end == "a refusal":
            go_on.set()
        elif end == "a closed page":
            reader.close()
        question.join(30)
        assert not question.is_alive()
        go_on.set()
        code = {"a refusal": "too_large", "a closed page": "closed"}
        assert refusals == [code.get(end, "cancelled")]


def test_a_growth_between_the_last_look_and_the_reply_is_seen(monkeypatch):
    looks, replied = [], Event()

    class Pipe:
        def recv_bytes(self, limit):
            assert replied.wait(10)
            return b"{}"

    def check(pid, memory):
        looks.append(replied.is_set())
        if replied.is_set():
            raise WorkspaceError("Too large", code="too_large")
        # The worker grows and replies right after this look.
        replied.set()
        sleep(0.05)

    process = SimpleNamespace(pid=1)
    monkeypatch.setattr(inspection, "check_worker", check)
    monkeypatch.setattr(inspection, "stop_worker", lambda process: None)
    with pytest.raises(WorkspaceError, match="Too large"):
        inspection._receive_reply(
            Pipe(),
            process,
            closing=lambda: False,
            memory=1,
            deadline=monotonic() + 10,
            seconds=10,
        )
    assert looks == [False, True]


def test_the_process_that_solves_a_row_stores_the_request_of_the_page():
    page = Path(inspection.__file__).parent / "static" / "pages" / "results" / "page.js"
    text = page.read_text(encoding="utf-8")
    first = re.search(r"const first = (\d+)", text)
    assert first is not None and int(first[1]) == _screen_cache.FIRST_PAGE["limit"]
    assert re.search(r'view: "failures", limit: all \? every : first,', text)
    assert re.search(r"state\.answer \? \{\} : \{ open_run: true \}", text)
