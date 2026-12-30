"""A refused record says why in a code, without its text being parsed."""

import json
from hashlib import sha256
from pickle import dumps, loads

import pytest

from netlab import ModelJob, RecordError, read_header, read_run, run_jobs
from netlab.run_record import _content_digest


def test_only_the_current_run_schema_is_recognized(tmp_path):
    found = "other-record/1"
    path = tmp_path / "result.run.json"
    path.write_text(json.dumps({"schema": found}))
    for reader in (read_header, read_run):
        with pytest.raises(RecordError) as error:
            reader(path)
        assert error.value.message == f"expected netlab-run/10, got {found!r}"
        assert error.value.issue["rule"] == "not-a-record"
        assert error.value.issue["args"] == {
            "found": found,
            "supported": "netlab-run/10",
        }


@pytest.mark.parametrize(
    "content, rule",
    ((b"", "not-a-record"), (b"text", "not-a-record"), (b"{", "record-damaged")),
)
def test_a_file_without_a_whole_record_is_refused_by_a_code(tmp_path, content, rule):
    path = tmp_path / "result.run.json"
    path.write_bytes(content)
    for reader in (read_header, read_run):
        with pytest.raises(RecordError) as error:
            reader(path)
        assert error.value.issue["rule"] == rule
        restored = loads(dumps(error.value))
        assert restored.locations == (path,)
        assert restored.message == restored.without_outer_location(path)
        assert str(restored) == error.value.issue["message"]


@pytest.mark.parametrize("document", ({}, {"a": 1}, {"row": "example"}))
def test_an_object_without_a_schema_is_not_a_record(tmp_path, document):
    path = tmp_path / "result.run.json"
    path.write_text(json.dumps(document))
    for reader in (read_header, read_run):
        with pytest.raises(RecordError) as error:
            reader(path)
        assert error.value.issue["rule"] == "not-a-record"
        assert error.value.issue["args"] == {
            "found": None,
            "supported": "netlab-run/10",
        }
        assert error.value.locations[0] == path


def test_the_header_of_a_record_is_read_without_the_rest(tmp_path):
    source = tmp_path / "input.yaml"
    source.write_text(
        "network: {nodes: {A: {}, B: {}}, links: {ab: {ends: [A, B], capacity: 1}}}\n"
        "questions: {cut: {type: max_flow, source: A, destination: B}}\n"
    )
    path, plain = tmp_path / "result.run.json", tmp_path / "plain.run.json"
    run_jobs((ModelJob("w", source, path, workers=1),))
    run = read_run(path)
    header = read_header(path)
    assert (header.row, header.status) == (run.row, run.status) == ("w", "completed")
    assert dict(header.coordinates) == dict(run.coordinates)
    assert header.source == str(source)
    assert header.source_sha256 == f"sha256:{sha256(source.read_bytes()).hexdigest()}"

    # What follows the header is not looked at.
    data = path.read_bytes()
    path.write_bytes(data[: data.index(b'"duration"') + 10] + b"\xff" * 100_000)
    assert read_header(path) == header
    with pytest.raises(RecordError):
        read_run(path)
    with path.open("rb") as file:
        assert read_header(path, file) == header
        assert not file.closed

    wire = json.loads(data)
    del wire["source"]
    wire["content_sha256"] = _content_digest(wire)
    path.write_text(json.dumps(wire))
    for reader in (read_header, read_run):
        with pytest.raises(RecordError, match="missing field 'source'"):
            reader(path)

    # A model that is given as an object has no file.
    model = {"network": {"nodes": {"A": {}}}}
    run_jobs((ModelJob("plain", model, plain, workers=1),))
    assert read_header(plain).source is None


def test_record_location_deduplication_does_not_read_the_reason():
    from netlab.run_record import _located

    with pytest.raises(RecordError) as caught, _located("record"), _located("question"):
        raise RecordError(
            "question: literal reason", "record-damaged", locations=("question",)
        )
    assert caught.value.locations == ("record", "question")
    assert caught.value.message == "question: literal reason"
    assert str(caught.value) == "record: question: question: literal reason"


def test_invalid_field_arguments_survive_a_refused_record(tmp_path):
    path = tmp_path / "result.run.json"
    model = {
        "network": {
            "nodes": {"A": {}},
            "links": {"bad": {"ends": ["A", "A"], "capcity": 10}},
        }
    }
    run_jobs((ModelJob("bad", model, path, workers=1),))
    issue = read_run(path).issues[0]
    assert issue["args"]["name"] == "capcity"
    assert issue["args"]["suggestion"] == "capacity"
