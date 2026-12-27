"""A bounded header can be read without trusting the rest of the record."""

import json
from hashlib import sha256
from pathlib import Path
from pickle import dumps, loads

import pytest

from netlab import ModelJob, RecordError, read_header, read_run, run_jobs


def test_header_reads_only_the_prefix_of_a_checked_record(tmp_path):
    source = tmp_path / "input.yaml"
    source.write_bytes(
        (Path(__file__).parent / "data/models/timed_loads.yaml").read_bytes()
    )
    path = tmp_path / "result.run.json"
    run_jobs((ModelJob("w", source, path, names=("static",), workers=1),))
    head = read_header(path)
    assert head is not None
    assert (head.schema, head.row, head.status, head.verified) == (
        "netlab-run/8",
        "w",
        "completed",
        False,
    )
    assert Path(head.source_name).name == source.name
    assert head.source_sha256 == "sha256:" + sha256(source.read_bytes()).hexdigest()
    assert read_run(path).row == "w"

    data = path.read_bytes()
    prefix, _, _ = data.partition(b',"duration":')
    path.write_bytes(prefix + b',"duration":' + b"x" * 100_000)
    assert read_header(path) == head
    with pytest.raises(RecordError) as damaged:
        read_run(path)
    assert damaged.value.issue["rule"] == "record-damaged"
    restored = loads(dumps(damaged.value))
    assert restored.locations == (path,)
    assert restored.message == restored.without_outer_location(path)
    assert str(restored) == damaged.value.issue["message"]
    path.write_bytes(prefix + b',"duration":\xff')
    assert read_header(path) == head

    path.write_bytes(
        prefix.split(b',"source":', 1)[0] + b',"source":{"name":"' + b"x" * 100_000
    )
    assert read_header(path) is None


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
    for reader in (read_header, read_run):
        with pytest.raises(RecordError) as error:
            reader(path)
        assert error.value.issue["rule"] == rule
        assert error.value.issue["args"]["found"] == found
        assert error.value.issue["args"]["supported"] == "netlab-run/8"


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
