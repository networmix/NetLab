"""A bad input path refuses its own row without holding a healthy neighbor."""

import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import netlab.jobs as jobs
from netlab import ModelJob, read_run, run_jobs
from tests.test_jobs import DIAMOND, _amounts


@pytest.mark.parametrize("bad_first", (True, False))
@pytest.mark.parametrize(
    ("case", "rule", "field_path"),
    (
        ("missing", "read-error", []),
        ("model", "process-input", ["model"]),
        ("libraries", "process-input", ["libraries", "0"]),
        ("results", "process-input", ["results", "0"]),
        ("invalid-number", "process-input", ["model", "demands", "nan"]),
    ),
)
def test_bad_input_paths_and_values_do_not_prevent_neighbor_publication(
    tmp_path, bad_first, case, rule, field_path
):
    missing = tmp_path / "not-found.yaml"
    invalid = Path(json.loads(r'"bad\u0000name.yaml"'))
    fields = {
        "missing": {"model": missing},
        "model": {"model": invalid},
        "libraries": {"libraries": (invalid,)},
        "results": {"results": (invalid,)},
        "invalid-number": {"model": {"demands": {np.nan: np.datetime64("2025-01-03")}}},
    }[case]
    good = ModelJob(
        "good", DIAMOND, tmp_path / "good.json", names=("healthy",), workers=1
    )
    bad = replace(good, row="bad", output=tmp_path / "bad.json", **fields)

    records = run_jobs((bad, good) if bad_first else (good, bad))
    # Both healthy branches fit the full 10-unit offer.
    assert _amounts(records["good"], "healthy") == [10]
    refusal = records["bad"]
    assert refusal.status == "refused" and not tuple(refusal)
    (issue,) = refusal.issues
    assert issue["rule"] == rule
    (place,) = issue["places"]
    assert place["key_path"] == field_path
    if case == "missing":
        assert (place["source"], place["line"], place["column"]) == (str(missing), 1, 1)
    else:
        assert place["source"] == "<job:bad>"
        if case in ("model", "libraries", "results"):
            assert repr(str(invalid)) in issue["message"]
    for row in (bad, good):
        assert read_run(row.output).issues == records[row.row].issues


def test_an_input_check_oserror_is_not_retried_as_a_read(tmp_path, monkeypatch):
    readable = tmp_path / "readable.yaml"
    readable.write_bytes(DIAMOND.read_bytes())
    original = jobs._path_location

    def denied(path):
        if path == readable:
            raise OSError("injected input path inspection error")
        return original(path)

    monkeypatch.setattr(jobs, "_path_location", denied)
    good = ModelJob(
        "good", DIAMOND, tmp_path / "good.json", names=("healthy",), workers=1
    )
    bad = replace(good, row="bad", model=readable, output=tmp_path / "bad.json")
    records = run_jobs((bad, good))
    assert _amounts(records["good"], "healthy") == [10]
    refusal = records["bad"]
    assert refusal.status == "refused" and not tuple(refusal)
    (issue,) = refusal.issues
    assert issue["rule"] == "read-error"
    assert issue["places"][0]["source"] == str(readable)
    assert "injected input path inspection error" in issue["message"]
    assert read_run(bad.output).issues == refusal.issues
    assert _amounts(read_run(good.output), "healthy") == [10]


def test_unusable_input_in_a_missing_directory_does_not_break_path_comparison(tmp_path):
    overlong = "x" * (os.pathconf(tmp_path, "PC_NAME_MAX") + 1)
    invalid = tmp_path / "not-created" / overlong
    good = ModelJob(
        "good", DIAMOND, tmp_path / "good.json", names=("healthy",), workers=1
    )
    bad = replace(good, row="bad", model=invalid, output=tmp_path / "bad.json")
    records = run_jobs((bad, good))
    assert _amounts(records["good"], "healthy") == [10]
    assert records["bad"].status == "refused"
    (issue,) = records["bad"].issues
    assert issue["rule"] == "read-error"
    assert issue["places"][0]["source"] == str(invalid)
    assert read_run(bad.output).issues == records["bad"].issues
    assert _amounts(read_run(good.output), "healthy") == [10]
    assert not invalid.parent.exists()
