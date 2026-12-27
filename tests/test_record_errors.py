"""A refused record says why in a code, without its text being parsed."""

import json
from pickle import dumps, loads

import pytest

from netlab import ModelJob, RecordError, read_run, run_jobs


@pytest.mark.parametrize(
    "found, rule",
    (
        ("netlab-run/7", "record-version"),
        ("netlab-plan/4", "not-a-record"),
    ),
)
def test_foreign_or_old_schema_is_structured(tmp_path, found, rule):
    path = tmp_path / "result.run.json"
    path.write_text(json.dumps({"schema": found}))
    with pytest.raises(RecordError) as error:
        read_run(path)
    assert error.value.issue["rule"] == rule
    assert error.value.issue["args"] == {"found": found, "supported": "netlab-run/8"}


@pytest.mark.parametrize(
    "content, rule",
    ((b"", "not-a-record"), (b"text", "not-a-record"), (b"{", "record-damaged")),
)
def test_a_file_without_a_whole_record_is_refused_by_a_code(tmp_path, content, rule):
    path = tmp_path / "result.run.json"
    path.write_bytes(content)
    with pytest.raises(RecordError) as error:
        read_run(path)
    assert error.value.issue["rule"] == rule
    restored = loads(dumps(error.value))
    assert restored.locations == (path,)
    assert restored.message == restored.without_outer_location(path)
    assert str(restored) == error.value.issue["message"]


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
