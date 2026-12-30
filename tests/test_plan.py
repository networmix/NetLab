"""A study keeps its own inputs and publication receipts across reopening."""

from __future__ import annotations

import errno
import json
import os
import signal
import subprocess
import sys
from concurrent.futures import CancelledError, ThreadPoolExecutor
from dataclasses import replace
from enum import Enum
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from threading import Event

import netlab_model as nm
import pytest

import netlab.study as study_module
from netlab import (
    ModelJob,
    TimeSelection,
    check_row,
    compare,
    model_text_changes,
    preview,
    read_plan,
    read_run,
    read_study,
    readings,
    run_jobs,
    write_plan,
)
from netlab.failure_law import DesignFailurePolicy
from netlab.study_file import read_study_file

EXAMPLES = Path(__file__).parents[1] / "docs/examples/study"
DIAMOND = Path(__file__).parent / "data/models/placement_diamond.yaml"
_READ_COMPARISON_ROW = study_module._read_comparison_row
REPORT = {
    "metrics": ["delivered"],
    "placement": "healthy",
    "axis": "design",
    "baseline": True,
    "claims": {
        "gain": {
            "variant": 1,
            "metric": "delivered",
            "normalization": "difference",
            "equivalence_margin": 1.5,
        }
    },
    "family": ["gain"],
    "significance": 0.05,
}


@pytest.fixture
def study(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("base.yaml").write_bytes(DIAMOND.read_bytes())
    # The second independently authored row offers 7 instead of 10.
    Path("repair.yaml").write_bytes(
        DIAMOND.read_bytes().replace(b"rate: 10", b"rate: 7")
    )
    jobs = [
        ModelJob(
            name,
            Path(f"{name}.yaml"),
            Path(f"{name}.run.json"),
            workers=1,
            coordinates={"design": value, "trial": 2**80 + 1},
            **readings(REPORT),
        )
        for name, value in (("base", True), ("repair", 1))
    ]
    grants = [tmp_path / job.model for job in jobs]
    batch = run_jobs(jobs, inputs=grants, report=REPORT)
    assert batch.study is not None
    target = tmp_path / "study.json"
    digest = write_plan(target, batch.study)
    assert digest == sha256(target.read_bytes()).hexdigest()
    return target, jobs, grants, batch, digest


def test_reopen_in_fresh_process(study, tmp_path):
    target, jobs, grants, _, digest = study
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "base.yaml").write_text("decoy", encoding="utf-8")
    script = """
import sys
from pathlib import Path
from netlab import compare, read_plan, read_run

plan = read_plan(sys.argv[1], inputs=tuple(map(Path, sys.argv[3:5])), expected_sha256=sys.argv[2])
assert tuple(job.row for job in plan.rows) == ("base", "repair")
assert plan.rows[0].model == Path("base.yaml")
assert type(plan.rows[0].coordinates["design"]) is bool
assert type(plan.rows[1].coordinates["design"]) is int
assert plan.rows[0].coordinates["trial"] == 2**80 + 1
assert plan.report["claims"]["gain"]["equivalence_margin"] == 1.5
records = {name: read_run(path) for name, path in zip(("base", "repair"), sys.argv[5:])}
result = compare(plan, records)
assert result["pairs"] == (("base", "repair"),)
assert [result["rows"][name]["delivered"]["value"]["amount"] for name in records] == [10, 7]
gain = result["claims"]["gain"]
assert (gain["estimate"], gain["p"], gain["conclusion"]) == (-3, None, "not established")
assert {"ngraph", "netgraph_core", "netlab_sim", "netlab_topogen"}.isdisjoint(sys.modules)
"""
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            script,
            str(target),
            digest,
            *map(str, grants),
            *(str(tmp_path / job.output) for job in jobs),
        ],
        cwd=outside,
        timeout=60,
        check=True,
    )


def test_trusts_the_checked_plan_and_its_detached_views(study):
    target, _, grants, batch, digest = study
    plan = read_plan(target, inputs=grants, expected_sha256=digest)
    report = plan.report
    report["placement"] = "cut"
    report["claims"]["gain"]["variant"] = 2
    coordinates = plan.rows[0].coordinates
    assert isinstance(coordinates, dict)
    coordinates["design"] = False
    receipts = plan.receipts
    assert isinstance(receipts, dict)
    receipts["base"] = "0" * 64
    assert plan.report["placement"] == "healthy"
    assert plan.report["claims"]["gain"]["variant"] == 1
    assert plan.rows[0].coordinates["design"] is True
    assert dict(plan.receipts) == {name: batch[name].content_sha256 for name in batch}
    with pytest.raises(ValueError):
        compare(plan, batch, report=report)
    assert compare(plan, batch)["claims"]["gain"]["estimate"] == -3
    with pytest.raises(ValueError):
        compare(plan.rows, batch, report=REPORT)


def test_open_plan_must_be_independently_pinned_for_comparison(study):
    target, _, grants, batch, digest = study
    opened = read_plan(target, inputs=grants)
    assert opened.report["placement"] == "healthy"
    with pytest.raises(ValueError, match="trust|digest"):
        compare(opened, batch)
    with pytest.raises(ValueError, match="locally produced"):
        write_plan(target.with_name("copy.json"), opened)

    # A different valid report can still ask its own question. It no longer
    # matches the independently retained digest of the study that was written.
    edited = json.loads(target.read_bytes())
    edited["report"]["placement"] = "cut"
    target.write_text(json.dumps(edited), encoding="utf-8")
    assert read_plan(target, inputs=grants).report["placement"] == "cut"
    with pytest.raises(ValueError, match="SHA-256"):
        read_plan(target, inputs=grants, expected_sha256=digest)


def test_imported_rows_cannot_start_execution_or_preview(study, tmp_path, monkeypatch):
    from netlab.inputs import _Inputs

    target, _, grants, batch, digest = study
    pinned = read_plan(target, inputs=grants, expected_sha256=digest)
    assert compare(pinned, batch)["claims"]["gain"]["estimate"] == -3

    data = json.loads(target.read_bytes())
    forbidden = tmp_path / "foreign-output.json"
    forbidden.write_bytes(b"untouched")
    data["rows"][0]["job"]["output"] = str(forbidden)
    target.write_text(json.dumps(data), encoding="utf-8")
    imported = read_plan(target, inputs=grants)
    assert imported.rows[0].output == forbidden

    def unexpected_access(*args, **kwargs):
        pytest.fail("imported rows must refuse before probing any inputs or outputs")

    with monkeypatch.context() as patch:
        patch.setattr(_Inputs, "read", unexpected_access)
        patch.setattr(_Inputs, "location", unexpected_access)
        patch.setattr(Path, "lstat", unexpected_access)
        with pytest.raises(ValueError, match="imported|reopened"):
            run_jobs(imported.rows)
        with pytest.raises(ValueError, match="imported|reopened"):
            run_jobs(pinned.rows, inputs=grants)
        with pytest.raises(ValueError, match="imported|reopened"):
            preview(imported.rows[0], inputs=grants)
    assert forbidden.read_bytes() == b"untouched"


def test_changed_source_refuses_old_plan_even_with_a_new_run(study):
    target, jobs, grants, batch, digest = study
    plan = read_plan(target, inputs=grants, expected_sha256=digest)
    file = grants[0]
    raw = file.read_bytes()
    replacement = file.with_suffix(".copy")
    replacement.write_bytes(raw)
    replacement.replace(file)
    check_row(plan.rows[0], batch["base"])

    file.write_bytes(raw + b"\n# New revision, same network\n")
    with pytest.raises(ValueError, match="base.yaml"):
        compare(plan, batch)
    with pytest.raises(ValueError, match="base.yaml"):
        compare(plan, [job.output for job in reversed(jobs)], processes=2)
    later = run_jobs([replace(jobs[0], output=Path("later.run.json"))], inputs=grants)
    assert later["base"]["healthy"].cases[0].delivered["d"].amount == 10
    with pytest.raises(ValueError, match="base.yaml"):
        check_row(plan.rows[0], later["base"])


def test_local_plan_reruns_only_rows_with_reproducible_models(tmp_path):
    source = tmp_path / "model.yaml"
    source.write_bytes(DIAMOND.read_bytes())
    declaration = nm.model_document(nm.read_model(source))
    bad = nm.model_document(nm.read_model(source))
    bad["demands"]["d"]["source"] = "ZZ"
    jobs = [
        ModelJob(
            name,
            model,
            tmp_path / f"{name}.run.json",
            coordinates={"design": design},
            workers=1,
            **readings(REPORT),
        )
        for name, model, design in (
            ("file", source, True),
            ("inline", declaration, 1),
            ("bad", bad, "bad"),
        )
    ]
    batch = run_jobs(jobs, report=REPORT)
    assert batch["bad"].status == "refused"
    assert batch["bad"].duration > 0
    rows = [
        replace(row, output=tmp_path / f"again-{row.row}.run.json")
        for row in batch.study.rows
    ]
    again = run_jobs(rows)
    assert again["file"].status == "completed"
    assert tuple(again["file"]) == tuple(batch["file"])
    assert again["inline"].status == "refused"
    assert "does not retain" in again["inline"].issues[0]["message"]
    assert again["bad"].status == "refused"
    assert "previously refused" in again["bad"].issues[0]["message"]

    changed_settings = run_jobs(
        [replace(rows[0], model=source, output=tmp_path / "new.run.json", max_rows=1)]
    )
    assert changed_settings["file"].status == "refused"
    source.write_bytes(source.read_bytes().replace(b"rate: 10", b"rate: 9"))
    assert (
        "inputs have changed"
        in run_jobs(rows[:1], overwrite=True)["file"].issues[0]["message"]
    )
    source.unlink()
    assert (
        "cannot read document"
        in run_jobs(rows[:1], overwrite=True)["file"].issues[0]["message"]
    )


def test_named_model_is_checked_against_source_even_with_matching_plan_and_record(
    study,
):
    from netlab.run_record import _content_digest, _seal_record

    target, jobs, grants, batch, _ = study
    source = jobs[1].model
    original = source.read_bytes()
    source.write_bytes(original.replace(b"rate: 7", b"rate: 3"))
    other_jobs = [replace(job, output=Path(f"other-{job.output}")) for job in jobs]
    other = run_jobs(other_jobs, report=REPORT, inputs=grants)
    source.write_bytes(original)
    data = json.loads(target.read_bytes())
    record = json.loads(other_jobs[1].output.read_bytes())
    original_record = json.loads(jobs[1].output.read_bytes())
    record["provenance"]["input_files"] = original_record["provenance"]["input_files"]
    record["source"] = original_record["source"]
    record["content_sha256"] = _content_digest(record)
    other_jobs[1].output.write_text(json.dumps(record))
    with pytest.raises(
        ValueError, match="source_text does not match the captured input"
    ):
        read_run(other_jobs[1].output)
    record["provenance"]["source_text"] = original_record["provenance"]["source_text"]
    _seal_record(record)
    other_jobs[1].output.write_text(json.dumps(record))
    data["rows"][1]["effective"] = other.study._study_plan_document["rows"][1][
        "effective"
    ]
    data["receipts"]["repair"] = record["content_sha256"]
    encoded = json.dumps(data).encode()
    target.write_bytes(encoded)
    plan = read_plan(target, inputs=grants, expected_sha256=sha256(encoded).hexdigest())
    with pytest.raises(ValueError, match="another model than its planned row"):
        compare(plan, {"base": batch["base"], "repair": read_run(other_jobs[1].output)})
    with pytest.raises(ValueError, match="another model than its planned row"):
        compare(plan, [jobs[0].output, other_jobs[1].output], processes=2)


def _count_source_reads(path, *args):
    from netlab.inputs import _Inputs

    read = _Inputs.read

    def track(binding, source):
        with Path("worker-source-reads.txt").open("a") as log:
            log.write(f"{source}\n")
        return read(binding, source)

    _Inputs.read = track
    try:
        return _READ_COMPARISON_ROW(path, *args)
    finally:
        _Inputs.read = read


def test_compare_reads_each_named_source_once_per_row(study, monkeypatch):
    from netlab.inputs import _Inputs

    target, jobs, grants, _, _ = study
    table = Path("table.yaml")
    table.write_text("results: {}\n")
    grants.append(table.absolute())
    rows = [
        replace(
            job,
            model=jobs[0].model,
            results=(table,),
            output=Path(f"shared-{job.output}"),
        )
        for job in jobs
    ]
    batch = run_jobs(rows, report=REPORT, inputs=grants)
    digest = write_plan(target, batch.study, overwrite=True)
    reopened = read_plan(target, inputs=grants, expected_sha256=digest)
    files = []
    read = _Inputs.read

    def track(binding, path):
        files.append(path)
        return read(binding, path)

    monkeypatch.setattr(_Inputs, "read", track)
    assert compare(reopened, batch)["claims"]["gain"]["estimate"] == 0
    expected = sorted([jobs[0].model, table] * len(rows))
    assert sorted(files) == expected
    monkeypatch.setattr(study_module, "_read_comparison_row", _count_source_reads)
    assert (
        compare(reopened, [job.output for job in rows])["claims"]["gain"]["estimate"]
        == 0
    )
    assert sorted(Path("worker-source-reads.txt").read_text().splitlines()) == [
        str(path) for path in expected
    ]


def _no_pool(*_, **__):
    raise AssertionError("the comparison opened a record")


def test_comparison_of_a_batch_uses_what_its_workers_read(study, monkeypatch):
    target, jobs, grants, batch, digest = study
    paths = [job.output for job in jobs]
    reopened = read_plan(target, inputs=grants, expected_sha256=digest)
    expected = compare(reopened, paths)
    assert expected["claims"]["gain"]["estimate"] == -3
    with monkeypatch.context() as patch:
        patch.setattr(study_module, "TaskQueue", _no_pool)
        first = compare(batch.study, batch)
        assert repr(first) == repr(expected)
        first["rows"]["base"].clear()
        assert repr(compare(batch.study, batch)) == repr(expected)
        with pytest.raises(AssertionError, match="opened a record"):
            compare(batch.study, paths)

    # The same record in other bytes is read in full, and another one is refused.
    original = paths[0].read_bytes()
    paths[0].write_text(json.dumps(json.loads(original), indent=1))
    assert repr(compare(batch.study, batch)) == repr(expected)
    paths[0].write_bytes(
        original.replace(b'"status":"completed"', b'"status":"failed"')
    )
    with pytest.raises(ValueError, match="base.run.json"):
        compare(batch.study, batch)
    paths[0].write_bytes(original)
    jobs[0].model.write_bytes(jobs[0].model.read_bytes() + b"# later\n")
    with pytest.raises(ValueError, match="cannot verify its planned input files"):
        compare(batch.study, batch)


def test_a_batch_comparison_reads_a_shared_input_again_for_each_row(
    tmp_path, monkeypatch
):
    source = tmp_path / "capacity.yaml"
    source.write_bytes(Path("docs/examples/study/capacity.yaml").read_bytes())
    jobs = list(read_study_file(source, output_dir=tmp_path).jobs)
    batch = run_jobs(jobs, inputs=[source])
    compare(batch.study, batch)
    verify = study_module._verify_inputs

    def change_after_the_first(row, cache):
        verify(row, cache)
        if row.row == jobs[0].row:
            source.write_text(source.read_text().replace("rate: 12", "rate: 7"))

    monkeypatch.setattr(study_module, "_verify_inputs", change_after_the_first)
    with pytest.raises(ValueError, match=f"{jobs[1].row}.*planned input files"):
        compare(batch.study, batch)


@pytest.mark.parametrize("alias", ["nested/../base.yaml", "hardlink.yaml"])
def test_comparison_rejects_conflicting_versions_before_opening_runs(
    study, monkeypatch, alias
):
    target, jobs, grants, batch, _ = study
    document = json.loads(target.read_bytes())
    later = document["rows"][1]
    if alias == "hardlink.yaml":
        Path(alias).hardlink_to(jobs[0].model)
        grants.append(Path(alias).absolute())
    original_path = later["files"][0]["path"]
    for source in document["source_texts"]:
        if source["kind"] == "model" and source["path"] == original_path:
            source["path"] = alias
    later["job"]["model"]["path"] = alias
    later["files"][0]["path"] = alias
    encoded = json.dumps(document).encode()
    target.write_bytes(encoded)
    plan = read_plan(target, inputs=grants, expected_sha256=sha256(encoded).hexdigest())

    def no_pool(*args, **kwargs):
        pytest.fail("the source versions must be checked before launching workers")

    monkeypatch.setattr(study_module, "TaskQueue", no_pool)
    message = r"Input .*base.yaml has different versions in rows 'base' and 'repair'"
    for processes in (1, 2, 6):
        with pytest.raises(ValueError, match=message) as error:
            compare(plan, [job.output for job in jobs], processes=processes)
        assert alias in str(error.value)
    with pytest.raises(ValueError, match=message):
        compare(plan, batch)


@pytest.mark.parametrize(
    ("kind", "restricted"),
    [("model", True), ("model", False), ("results", True), ("hardlink", False)],
)
def test_run_jobs_fails_the_row_that_reads_another_shared_version(
    study, monkeypatch, kind, restricted
):
    from netlab.inputs import _Inputs

    target, jobs, grants, _, _ = study
    table = Path("table.yaml")
    table.write_text("results: {}\n")
    grants.append(table.absolute())
    jobs = [replace(job, model=jobs[0].model, results=(table,)) for job in jobs]
    source = table if kind == "results" else jobs[0].model
    if kind == "model":
        Path("nested").mkdir()
        jobs[1] = replace(jobs[1], model=Path("nested/../base.yaml"))
    elif kind == "hardlink":
        alias = Path("hardlink.yaml")
        alias.hardlink_to(source)
        jobs[1] = replace(jobs[1], model=alias)
    original = source.read_bytes()
    read = _Inputs.read
    observed = []

    def change_after_read(binding, path):
        data = read(binding, path)
        if source.samefile(path):
            observed.append(data)
            if len(observed) == 1:
                source.write_bytes(original + b"# another version\n")
            elif len(observed) == 2:
                source.write_bytes(original)
        return data

    with monkeypatch.context() as patch:
        patch.setattr(_Inputs, "read", change_after_read)
        batch = run_jobs(
            jobs,
            inputs=grants if restricted else None,
            report=REPORT,
            processes=2,
            overwrite=True,
        )
    assert observed[:2] == [original, original + b"# another version\n"]
    assert batch["base"].status == "completed"
    assert batch["repair"].status == "failed"
    assert batch["repair"].issues[0]["rule"] == "input-changed"
    assert "changed since preparation of row 'base'" in batch["repair"].reason
    digest = write_plan(target, batch.study, overwrite=True)
    if kind == "hardlink":
        assert "hardlink.yaml" in batch["repair"].reason
        assert compare(
            batch.study, [job.output for job in jobs], processes=2
        ) == compare(batch.study, batch)
        return
    plan = read_plan(target, inputs=grants, expected_sha256=digest)
    assert compare(plan, [job.output for job in jobs], processes=2) == compare(
        plan, batch
    )


def test_compare_files_preserves_identity_receipts_and_read_locations(study):
    target, jobs, grants, batch, digest = study
    plan = read_plan(target, inputs=grants, expected_sha256=digest)
    result = compare(plan, batch)
    moved = Path("renamed.json")
    jobs[0].output.rename(moved)
    paths = (jobs[1].output, moved)
    assert compare(plan, paths) == compare(plan, paths, processes=2) == result

    with pytest.raises(ValueError, match=r"renamed.json: duplicate row name: 'base'"):
        compare(plan, (*paths, moved), processes=2)
    replica = replace(jobs[0], output=Path("replica.json"), timeout=10)
    run_jobs([replica], inputs=grants)
    with pytest.raises(ValueError, match=r"Record 'base'.*planned publication receipt"):
        compare(plan, (jobs[1].output, replica.output), processes=2)

    moved.write_bytes(b"{")
    with pytest.raises(ValueError, match=r"renamed.json"):
        compare(plan, paths, processes=2)


def _stage_comparing_row(path, expected, *args, die: bool):
    from netlab.inputs import _staged

    if path == Path("base.run.json"):
        row, _, _ = expected["base"]
        with _staged(row._inputs, (row.model,)) as copies:
            marker = Path("compare-worker-started")
            pending = marker.with_suffix(".tmp")
            pending.write_text(str(copies[row.model]))
            pending.rename(marker)
            if die:
                os.kill(os.getpid(), signal.SIGKILL)
            Event().wait(60)
    return _READ_COMPARISON_ROW(path, expected, *args)


def _die_comparing_row(path, *args):
    return _stage_comparing_row(path, *args, die=True)


def _hold_comparing_row(path, *args):
    return _stage_comparing_row(path, *args, die=False)


def test_compare_files_refuses_a_worker_death(study, monkeypatch):
    target, jobs, grants, _, digest = study
    plan = read_plan(target, inputs=grants, expected_sha256=digest)
    monkeypatch.setattr(study_module, "_read_comparison_row", _die_comparing_row)
    with pytest.raises(ValueError, match=r"base.run.json: comparison worker died"):
        compare(plan, [job.output for job in jobs], processes=2)
    staged = Path(Path("compare-worker-started").read_text())
    assert not staged.parent.parent.exists()


def test_cancel_active_file_comparison(study, monkeypatch):
    target, jobs, grants, _, digest = study
    plan = read_plan(target, inputs=grants, expected_sha256=digest)
    monkeypatch.setattr(study_module, "_read_comparison_row", _hold_comparing_row)
    cancel = Event()
    with ThreadPoolExecutor(1) as threads:
        future = threads.submit(
            compare, plan, [job.output for job in jobs], processes=2, cancel=cancel
        )
        try:
            for _ in range(500):
                if Path("compare-worker-started").exists():
                    break
                cancel.wait(0.05)
            assert Path("compare-worker-started").exists()
        finally:
            cancel.set()
        with pytest.raises(CancelledError):
            future.result(timeout=20)
    staged = Path(Path("compare-worker-started").read_text())
    assert not staged.parent.parent.exists()


def test_refused_row_keeps_frozen_inputs(tmp_path):
    left = tmp_path / "left.yaml"
    right = tmp_path / "right.yaml"
    for path in (left, right):
        path.write_bytes(DIAMOND.read_bytes())
    jobs = [
        ModelJob(
            row,
            path,
            path.with_suffix(".run.json"),
            coordinates={"design": design},
            names=names,
            workers=0 if row == "refused" else 1,
            **readings(REPORT),
        )
        for row, path, design, names in (
            ("refused", left, True, ("missing-leaf",)),
            ("good", right, 1, ()),
        )
    ]
    batch = run_jobs(jobs, report=REPORT, inputs=(left, right))
    assert batch["refused"].status == "refused"
    assert batch["good"].status == "completed"
    target = tmp_path / "study.json"
    digest = write_plan(target, batch.study)
    plan = read_plan(target, inputs=(left, right), expected_sha256=digest)
    assert plan.receipts["refused"] == batch["refused"].content_sha256
    assert plan.rows[0].workers == 0
    compared = compare(plan, batch)
    assert compared["pairs"] == (("refused", "good"),)
    assert compared["claims"]["gain"]["conclusion"] == "not established"
    left.write_bytes(left.read_bytes() + b"\n# Changed refused-row input\n")
    with pytest.raises(ValueError, match="left.yaml"):
        check_row(plan.rows[0], batch["refused"])


@pytest.mark.parametrize(
    ("changes", "field"),
    [
        pytest.param({"outputs": {"loads": 1}}, "outputs", id="outputs"),
        pytest.param({"model": Path("bad\0model.yaml")}, "path", id="nul_model"),
        pytest.param({"failure_laws": None}, "failure_laws", id="failure_laws_none"),
        pytest.param(
            {"failure_laws": {"broken": None}}, "failure_laws", id="failure_laws_entry"
        ),
        pytest.param(
            {
                "workers": 0,
                "failure_laws": {
                    "broken": DesignFailurePolicy(
                        {"modes": [{}]}, (None,), Fraction(1), 1, "a" * 64
                    )
                },
            },
            "failure_laws",
            id="failure_laws_mode",
        ),
    ],
)
def test_unencodable_refusal_preserves_published_sibling(study, changes, field):
    target, jobs, grants, _, _ = study
    invalid = replace(jobs[0], **changes)
    permissions = (*grants, invalid.model) if "model" in changes else grants
    batch = run_jobs(
        [invalid, jobs[1]], report=REPORT, inputs=permissions, overwrite=True
    )
    assert batch["base"].status == "refused"
    assert batch["repair"].status == "completed"
    assert read_run(jobs[1].output)["healthy"].cases[0].delivered["d"].amount == 7
    assert batch.study is not None
    assert dict(batch.study.receipts) == {
        name: batch[name].content_sha256 for name in batch
    }
    before = target.read_bytes()
    with pytest.raises(ValueError, match=rf"unrepresentable.*base.*{field}"):
        write_plan(target, batch.study)
    assert target.read_bytes() == before
    with pytest.raises(ValueError, match=rf"unrepresentable.*base.*{field}"):
        compare(batch.study, batch)


def test_ungranted_unencodable_path_refuses_before_events(study):
    _, jobs, grants, _, _ = study
    invalid = replace(jobs[0], model=Path("bad\0model.yaml"))
    events = []
    with pytest.raises(ValueError, match="not authorized"):
        run_jobs(
            [invalid, jobs[1]], report=REPORT, inputs=grants, on_event=events.append
        )
    assert events == []


def test_single_enum_question_selector_keeps_its_string_value(study):
    target, jobs, grants, _, _ = study

    class Question(str, Enum):
        HEALTHY = "healthy"

    selected = [
        replace(jobs[0], names=Question.HEALTHY),
        replace(jobs[1], names=(Question.HEALTHY,)),
    ]
    batch = run_jobs(selected, report=REPORT, inputs=grants, overwrite=True)
    digest = write_plan(target, batch.study, overwrite=True)
    plan = read_plan(target, inputs=grants, expected_sha256=digest)
    assert [row.names for row in plan.rows] == [("healthy",), ("healthy",)]
    assert all(type(row.names[0]) is str for row in plan.rows)
    assert compare(plan, batch)["claims"]["gain"]["estimate"] == -3


def test_unauthorized_paths_refuse_without_source_access(study, monkeypatch):
    target, _, grants, _, _ = study
    opener = Path.open

    def open_only_plan(path, *args, **kwargs):
        assert path == target
        return opener(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_only_plan)
    with pytest.raises(ValueError):
        read_plan(target, inputs=None)
    with pytest.raises(ValueError, match="repair.yaml"):
        read_plan(target, inputs=grants[:1])
    plan = read_plan(target, inputs=grants)
    assert len(plan.rows) == 2


def test_structure_only_open_does_not_probe_ungranted_sources(study, monkeypatch):
    from netlab.inputs import _Inputs

    target, _, grants, batch, digest = study
    record = batch["base"]
    opener = Path.open

    def open_only_plan(path, *args, **kwargs):
        assert path == target
        return opener(path, *args, **kwargs)

    def unexpected_probe(*args, **kwargs):
        pytest.fail("the structure-only reader probed an ungranted source")

    monkeypatch.setattr(Path, "open", open_only_plan)
    monkeypatch.setattr(_Inputs, "location", unexpected_probe)
    monkeypatch.setattr(_Inputs, "_read_regular", unexpected_probe)
    plan = read_plan(target)
    assert plan.report["axis"] == "design"
    assert plan.report["baseline"] is True
    assert [row.row for row in plan.rows] == ["base", "repair"]
    assert plan.receipts["base"] == record.content_sha256
    with pytest.raises(ValueError, match="authorized"):
        check_row(plan.rows[0], record)
    with pytest.raises(ValueError, match="trust|digest"):
        compare(plan, batch)
    with pytest.raises(ValueError, match="authorized"):
        read_plan(target, expected_sha256=digest)
    with pytest.raises(ValueError, match="authorized"):
        read_plan(target, inputs=grants[:1])


def test_plan_input_byte_limit_applies_to_originals_when_checked(study):
    target, jobs, grants, batch, digest = study
    admitted = read_plan(
        target, inputs=grants, expected_sha256=digest, input_max_bytes=4096
    )
    assert compare(admitted, batch)["claims"]["gain"]["estimate"] == -3

    limited = read_plan(
        target, inputs=grants, expected_sha256=digest, input_max_bytes=1
    )
    assert [row.row for row in limited.rows] == ["base", "repair"]
    with pytest.raises(ValueError, match=r"base.yaml.*exceeds 1 bytes"):
        compare(limited, batch)
    with pytest.raises(ValueError, match=r"base.yaml.*exceeds 1 bytes"):
        compare(limited, [job.output for job in reversed(jobs)], processes=2)


def test_plan_output_parent_authority_before_path_checks(study, tmp_path, monkeypatch):
    from netlab import plan as plan_module

    _, _, _, batch, _ = study
    parent = tmp_path / "issued"
    parent.mkdir()
    target = parent / "study.json"
    stat = parent.stat()
    identity = (stat.st_dev, stat.st_ino)
    digest = write_plan(target, batch.study, output_parent=identity)
    assert digest == sha256(target.read_bytes()).hexdigest()

    evacuated = parent.with_name("evacuated")
    parent.rename(evacuated)
    parent.mkdir()

    def unexpected_overlap_check(*args, **kwargs):
        pytest.fail("the plan checked output paths before honoring the parent identity")

    monkeypatch.setattr(plan_module, "_check_paths", unexpected_overlap_check)
    with pytest.raises((ValueError, OSError), match="parent|directory"):
        write_plan(target, batch.study, output_parent=identity)
    assert not target.exists()
    assert sha256((evacuated / target.name).read_bytes()).hexdigest() == digest


def test_plan_output_parent_authority_at_commit(study, tmp_path, monkeypatch):
    from netlab import plan as plan_module

    _, _, _, batch, _ = study
    parent = tmp_path / "issued"
    parent.mkdir()
    target = parent / "study.json"
    stat = parent.stat()
    identity = (stat.st_dev, stat.st_ino)
    digest = write_plan(target, batch.study, output_parent=identity)
    original_overlap_check = plan_module._check_paths
    evacuated = parent.with_name("evacuated")
    checks = 0

    def swap_at_final_overlap_check(*args, **kwargs):
        nonlocal checks
        checks += 1
        result = original_overlap_check(*args, **kwargs)
        if checks == 2:
            parent.rename(evacuated)
            parent.mkdir()
        return result

    monkeypatch.setattr(plan_module, "_check_paths", swap_at_final_overlap_check)
    with pytest.raises((ValueError, OSError), match="parent|directory"):
        write_plan(target, batch.study, output_parent=identity, overwrite=True)
    assert checks == 2
    assert not target.exists()
    assert set(evacuated.iterdir()) == {evacuated / target.name}
    assert sha256((evacuated / target.name).read_bytes()).hexdigest() == digest


@pytest.mark.parametrize(
    ("key_path", "value"),
    [
        (("schema",), "netlab-plan/9"),
        (("receipts",), {}),
        (("receipts", "base"), "g" * 64),
        (("rows", 0, "job", "workers"), True),
        (("rows", 0, "job", "unknown"), 1),
        (("report", "claims", "gain", "unknown"), None),
    ],
)
def test_closed_plan_schema(study, key_path, value):
    target, _, grants, _, _ = study
    data = json.loads(target.read_bytes())
    entry = data
    for part in key_path[:-1]:
        entry = entry[part]
    entry[key_path[-1]] = value
    target.write_text(json.dumps(data), encoding="utf-8")
    message = (
        "expected netlab-plan/4, got 'netlab-plan/9'"
        if key_path == ("schema",)
        else None
    )
    with pytest.raises(ValueError, match=message):
        read_plan(target, inputs=grants)


def test_strict_json_rejects_duplicate_and_nonfinite(study):
    target, _, grants, _, _ = study
    data = target.read_text(encoding="utf-8")
    for edited in (
        '{"receipts": {},' + data[1:],
        data.replace('"significance":0.05', '"significance":1e999'),
    ):
        assert edited != data
        target.write_text(edited, encoding="utf-8")
        with pytest.raises(ValueError):
            read_plan(target, inputs=grants)


def test_atomic_plan_keeps_previous_bytes_on_replace_error(study, monkeypatch):
    target, jobs, _, batch, _ = study
    old = target.read_bytes()
    before = set(target.parent.iterdir())

    def fail(source, destination, *, src_dir_fd, dst_dir_fd):
        assert source.startswith(".netlab-")
        assert destination == target.name
        assert src_dir_fd == dst_dir_fd
        raise OSError("replacement failed")

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail)
        with pytest.raises(OSError, match="replacement failed"):
            write_plan(target, batch.study, overwrite=True)
    assert target.read_bytes() == old
    assert set(target.parent.iterdir()) == before
    for path in (jobs[0].model, jobs[0].output):
        old = path.read_bytes()
        with pytest.raises(ValueError, match="overlap"):
            write_plan(path, batch.study, overwrite=True)
        assert path.read_bytes() == old


def test_create_only_plan_leaves_existing_plan_and_runs_untouched(study, tmp_path):
    target, jobs, _, batch, digest = study
    run_bytes = {job.output: job.output.read_bytes() for job in jobs}
    prior = target.read_bytes()
    with pytest.raises(FileExistsError):
        write_plan(target, batch.study)
    assert target.read_bytes() == prior

    new = tmp_path / "new.json"
    st = new.parent.stat()
    parent = (st.st_dev, st.st_ino)
    assert write_plan(new, batch.study, output_parent=parent, overwrite=False) == digest
    assert new.read_bytes() == prior
    assert {output: output.read_bytes() for output in run_bytes} == run_bytes

    new.write_bytes(b"old plan")
    assert write_plan(new, batch.study, output_parent=parent, overwrite=True) == digest
    assert new.read_bytes() == prior


def test_create_only_plan_cannot_replace_a_last_instant_creation(
    study, tmp_path, monkeypatch
):
    _, jobs, _, batch, _ = study
    target = tmp_path / "collision.json"
    run_bytes = {job.output: job.output.read_bytes() for job in jobs}
    before = set(target.parent.iterdir())
    link = os.link

    def occupied_at_link(src, dst, *, src_dir_fd, dst_dir_fd, follow_symlinks):
        assert dst == target.name
        assert src_dir_fd == dst_dir_fd
        assert follow_symlinks is False
        with os.fdopen(
            os.open(
                dst, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600, dir_fd=dst_dir_fd
            ),
            "wb",
        ) as file:
            file.write(b"intervening plan")
        return link(
            src,
            dst,
            src_dir_fd=src_dir_fd,
            dst_dir_fd=dst_dir_fd,
            follow_symlinks=False,
        )

    monkeypatch.setattr(os, "link", occupied_at_link)
    with pytest.raises(FileExistsError):
        write_plan(target, batch.study, overwrite=False)
    assert target.read_bytes() == b"intervening plan"
    assert set(target.parent.iterdir()) == before | {target}
    assert {output: output.read_bytes() for output in run_bytes} == run_bytes


def test_create_only_plan_fails_closed_when_atomic_install_is_unsupported(
    study, tmp_path, monkeypatch
):
    _, _, _, batch, _ = study
    target = tmp_path / "unsupported.json"
    before = set(target.parent.iterdir())

    def unavailable(*args, **kwargs):
        raise OSError(errno.ENOTSUP, "atomic installation unavailable")

    monkeypatch.setattr(os, "link", unavailable)
    with pytest.raises(OSError, match="(?:atomic installation|supported)"):
        write_plan(target, batch.study, overwrite=False)
    assert set(target.parent.iterdir()) == before


def test_plan_overwrite_requires_bool_before_output_probes(
    study, tmp_path, monkeypatch
):
    from netlab import plan as plan_module

    _, _, _, batch, _ = study

    def unexpected_probe(*args, **kwargs):
        pytest.fail("invalid overwrite must refuse before checking the destination")

    monkeypatch.setattr(plan_module, "_check_paths", unexpected_probe)
    with pytest.raises(ValueError, match="overwrite"):
        write_plan(tmp_path / "new.json", batch.study, overwrite=1)


def test_receipt_rejects_resealed_answer_with_correct_input_membership(tmp_path):
    doc = nm.model_document(nm.read_model(DIAMOND))
    doc["questions"]["send"] = {
        "type": "placement",
        "demands": "d",
        "failures": "cut-bd",
        "forwarding": {"table": "snap"},
    }
    report = {**REPORT, "placement": "send"}
    view = nm.view_digest(nm.build_model(doc))
    jobs = []
    for via, design in (("C", True), ("B", 1)):
        rules = [
            {
                "node": node,
                "domain": "net",
                "destination": "D",
                "next_hops": [{"link": (node + hop).lower()}],
            }
            for node, hop in (("A", via), (via, "D"))
        ]
        rules.append(
            {"node": "D", "domain": "net", "destination": "D", "action": "receive"}
        )
        table = {
            "results": {
                "snap": {
                    "model": {"digest": view, "producer": "hand"},
                    "forwarding": rules,
                }
            }
        }
        jobs.append(
            ModelJob(
                via,
                doc,
                tmp_path / f"{via}.json",
                coordinates={"design": design},
                names=("send",),
                workers=1,
                results=(table, {}),
                **readings(report),
            )
        )
    batch = run_jobs(jobs, report=report)
    target = tmp_path / "study.json"
    digest = write_plan(target, batch.study)
    plan = read_plan(target, expected_sha256=digest)
    assert batch["C"]["send"].cases[1].delivered["d"].amount == 10
    assert batch["B"]["send"].cases[1].delivered["d"].amount == 0
    with pytest.raises(ValueError):
        check_row(replace(plan.rows[0], results=plan.rows[0].results[::-1]), batch["C"])

    data = json.loads(jobs[0].output.read_bytes())
    data["questions"] = json.loads(jobs[1].output.read_bytes())["questions"]
    del data["content_sha256"]
    data["content_sha256"] = sha256(
        json.dumps(data, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    exchanged = tmp_path / "exchanged.json"
    exchanged.write_text(json.dumps(data), encoding="utf-8")
    run = read_run(exchanged)
    check_row(plan.rows[0], run)
    assert run["send"].cases[1].delivered["d"].amount == 0
    with pytest.raises(ValueError, match="receipt"):
        compare(plan, {"C": run, "B": batch["B"]})


def test_exact_time_selections_round_trip(tmp_path):
    pytest.importorskip("netlab_sim")
    model = DIAMOND.with_name("timed_outage.yaml")
    selection = TimeSelection(
        delivery=True, tables_at=(0, 0.5, Fraction(1), Fraction(3, 2))
    )
    report = {
        "metrics": ["time_metrics"],
        "loss_over_time": "timed",
        "axis": "design",
        "baseline": "first",
        "time_outputs": selection,
    }
    jobs = [
        ModelJob(
            row,
            model,
            tmp_path / f"{row}.run.json",
            coordinates={"design": row},
            workers=1,
            **readings(report),
        )
        for row in ("first", "second")
    ]
    batch = run_jobs(jobs, report=report)
    path = tmp_path / "study.json"
    write_plan(path, batch.study)
    plan = read_plan(path, inputs=(model,))
    offsets = plan.rows[0].time_outputs["tables_at"]
    assert tuple(map(type, offsets)) == (int, float, Fraction, Fraction)
    assert offsets == (0, 0.5, Fraction(1), Fraction(3, 2))
    assert plan.report["time_outputs"]["tables_at"] == offsets


def _offer_from_file(model, *, rate):
    document = nm.model_document(model)
    document["demands"]["d"]["rate"] = int(rate)
    return nm.build_model(document)


def _different_offer_from_file(model, *, rate):
    return _offer_from_file(model, rate=int(rate) + 1)


@pytest.mark.timeout(120)
def test_generated_plan_keeps_start_and_step_inputs(tmp_path):
    from netlab_topogen import Step

    start = tmp_path / "start.yaml"
    start.write_bytes(DIAMOND.read_bytes())
    report = {**REPORT, "shared_through": None}
    grants = [start]
    jobs = []
    for row, design, rate in (("base", True, 10), ("repair", 1, 7)):
        marker = tmp_path / f"{row}.txt"
        marker.write_text(str(rate), encoding="utf-8")
        grants.append(marker)
        jobs.append(
            ModelJob(
                row,
                start,
                tmp_path / f"{row}.run.json",
                coordinates={"design": design},
                recipe=({"offer": {"rate": marker}},),
                workers=1,
                **readings(report),
            )
        )
    batch = run_jobs(
        jobs,
        steps={"offer": Step(_offer_from_file, writes=("demands",), files=("rate",))},
        inputs=grants,
        report=report,
    )
    assert all(run.status == "completed" for run in batch.values())
    target = tmp_path / "generated.json"
    digest = write_plan(target, batch.study)
    plan = read_plan(target, inputs=grants, expected_sha256=digest)
    assert not plan.rows[0].recipe
    assert len(plan.rows[0].build_steps) == 1
    expected = compare(plan, batch)
    paths = [job.output for job in jobs]
    assert expected["claims"]["gain"]["estimate"] == -3
    assert compare(plan, paths, processes=2) == expected
    rows = [
        replace(row, output=tmp_path / f"again-{row.row}.run.json")
        for row in batch.study.rows
    ]
    replay = run_jobs(
        rows,
        steps={"offer": Step(_offer_from_file, writes=("demands",), files=("rate",))},
        inputs=grants,
        report=report,
    )
    assert compare(replay.study, replay)["claims"]["gain"]["estimate"] == -3
    changed = run_jobs(
        rows,
        steps={
            "offer": Step(
                _different_offer_from_file, writes=("demands",), files=("rate",)
            )
        },
        inputs=grants,
        overwrite=True,
    )
    assert all(
        run.status == "refused"
        and "differs from its study plan" in run.issues[0]["message"]
        for run in changed.values()
    )
    with pytest.raises(ValueError, match="repair.txt"):
        read_plan(target, inputs=grants[:-1])
    start.write_bytes(start.read_bytes() + b"\n# Changed start\n")
    with pytest.raises(ValueError, match="start.yaml"):
        compare(plan, batch)
    with pytest.raises(ValueError, match="start.yaml"):
        compare(plan, paths, processes=2)


def test_document_maps_keep_position_and_key_types():
    from netlab.plan import _read_document, _write_document

    authored = {1: "int", "1": "text", 2.5: [-0.0, None, False]}
    wire = _write_document(authored)
    assert wire == {"map": [[1, "int"], ["1", "text"], [2.5, [-0.0, None, False]]]}
    restored = _read_document(wire)
    assert list(map(type, restored)) == [int, str, float]
    assert restored[2.5][0].hex() == "-0x0.0p+0"
    assert restored[2.5][1] is None
    assert restored[2.5][2] is False
    with pytest.raises(ValueError, match="duplicate document key"):
        _read_document({"map": [[True, 1], [1, 2]]})


def test_failure_law_retains_exact_weights_and_rejects_bad_totals():
    from netlab.failure_law import Rate, build_failure_policies
    from netlab.plan import _law_record, _read_law

    models = {
        row: nm.build_model({"network": {"nodes": {"r": {"count": count}}}})
        for row, count in (("base", 1), ("bigger", 3))
    }
    laws = build_failure_policies(
        models,
        {"device": {"nodes": "**", "any": 1}},
        {"device": Rate(Fraction(1, 3), "test")},
    )
    wire = _law_record(laws["base"])
    assert wire["modes"][0]["weight"] == "1/3"
    assert wire["modes"][1]["weight"] == "2/3"
    assert wire["common_total"] == "1"
    assert wire["multiplier"] == 3
    assert _read_law(wire) == laws["base"]
    wire["common_total"] = "2"
    with pytest.raises(ValueError, match="failure law"):
        _read_law(wire)


INTERRUPTED = """
import os, signal, sys
from pathlib import Path
from threading import Event

from netlab import run_jobs
from netlab.study_file import read_study_file

if __name__ == "__main__":
    how, stop = sys.argv[1], Event()
    if how == "between":
        # The first record is there, and its receipt is not.
        from netlab import plan

        write, plans = plan._save_plan, []

        def killed(*args):
            if plans:
                os.kill(os.getpid(), signal.SIGKILL)
            plans.append(write(*args))
            return plans[0]

        plan._save_plan = killed

    def on_event(event):
        if event.kind == "published":
            if how == "cancel":
                stop.set()
            elif how == "interrupt":
                raise KeyboardInterrupt
            else:
                os.kill(os.getpid(), signal.SIGKILL)

    study = read_study_file(Path(sys.argv[2]), output_dir=Path("out"))
    run_jobs(
        study.jobs,
        steps=study.steps,
        cancel=stop,
        on_event=on_event,
        plan_path="out/study.plan.json",
        overwrite=len(sys.argv) > 3,
    )
"""


@pytest.mark.parametrize("sizes", ["[8]", "[8, 10, 16]"])
@pytest.mark.parametrize("before", [False, True])
def test_a_kill_after_a_record_leaves_its_study(tmp_path, monkeypatch, sizes, before):
    monkeypatch.chdir(tmp_path)
    source, script = tmp_path / "capacity.yaml", tmp_path / "script.py"
    text = (EXAMPLES / "capacity.yaml").read_text()
    text = text.replace("[8, 10, 16]", sizes).replace("  baseline: {cap: 8}\n", "")
    source.write_text(text)
    script.write_text(INTERRUPTED)
    path, old = Path("out/study.plan.json"), {}
    if before:
        study = read_study_file(source, output_dir=Path("out"))
        run_jobs(study.jobs, plan_path=path)
        old = {job.output: job.output.read_bytes() for job in study.jobs}
        source.write_text(text.replace("rate: 12", "rate: 9"))
    command = [sys.executable, script, "between", source, *["overwrite"] * before]
    assert subprocess.run(command, capture_output=True).returncode < 0
    plan = read_plan(path)
    found = read_study("out")
    assert (
        not plan.receipts and len(plan.rows) == len(found.rows) == sizes.count(",") + 1
    )
    first, *rest = found.rows
    # Neither the new record nor one of the old study is taken for a row of this one.
    assert first.path.read_bytes() != old.get(first.path)
    for row in found.rows if before else [first]:
        assert row.status != "ready"
        assert "no publication receipt" in str(row.reason)
    assert before or all(row.status == "missing" for row in rest)


@pytest.mark.parametrize("how", ["cancel", "interrupt", "kill"])
@pytest.mark.parametrize("name", ["capacity", "inline"])
def test_an_interrupted_study_keeps_its_plan(tmp_path, monkeypatch, name, how):
    monkeypatch.chdir(tmp_path)
    source = tmp_path / f"{name}.yaml"
    source.write_bytes((EXAMPLES / f"{name}.yaml").read_bytes())
    script = tmp_path / "script.py"
    script.write_text(INTERRUPTED)
    ended = subprocess.run(
        [sys.executable, script, how, source], capture_output=True, text=True
    )
    assert ended.returncode != 0
    path = Path("out/study.plan.json")
    plan = read_plan(path)
    names = [job.row for job in plan.rows]
    assert list(plan.receipts) == names[:1] and len(names) > 1
    found = read_study("out")
    assert [row.status for row in found.rows] == ["ready"] + ["missing"] * (
        len(names) - 1
    )
    pinned = read_plan(
        path, inputs=[source], expected_sha256=sha256(path.read_bytes()).hexdigest()
    )
    if "baseline" in pinned.report:
        with pytest.raises(ValueError, match="unfinished: 1 of 3 rows"):
            compare(pinned, [row.path for row in found.rows])
    # The answers of the first attempt are reused, and the plan is complete.
    study = read_study_file(source, output_dir=Path("out"))
    batch = run_jobs(
        study.jobs,
        steps=study.steps,
        previous={names[0]: found.rows[0].path},
        overwrite=True,
        plan_path=path,
    )
    assert batch.plan_sha256 == sha256(path.read_bytes()).hexdigest()
    assert read_plan(path).receipts == batch.study.receipts
    assert list(batch.study.receipts) == names


def test_a_plan_is_not_written_more_often_than_it_is_worth(tmp_path, monkeypatch):
    from netlab import plan as module

    written = []
    save, clock = module._save_plan, iter(range(1000))

    def slow(plan, *args):
        written.append(len(plan.receipts))
        next(clock)
        return save(plan, *args)

    monkeypatch.setattr(module, "monotonic", lambda: next(clock))
    monkeypatch.setattr(module, "_save_plan", slow)
    source = tmp_path / "capacity.yaml"
    text = (EXAMPLES / "capacity.yaml").read_text()
    source.write_text(text.replace("[8, 10, 16]", str([8, *range(10, 19)])))
    study = read_study_file(source, output_dir=tmp_path)
    path = tmp_path / "study.plan.json"
    run_jobs(study.jobs, plan_path=path)
    assert written == [0, 1, 10]
    assert len(read_plan(path).receipts) == 10


def test_study_preserves_one_exact_source_even_after_it_changes(tmp_path):
    source = tmp_path / "capacity.yaml"
    original = b"\xef\xbb\xbf# original\r\n" + (
        EXAMPLES / "capacity.yaml"
    ).read_bytes().replace(b"\n", b"\r\n").rstrip(b"\r\n")
    source.write_bytes(original)
    declared = read_study_file(source, output_dir=tmp_path)
    path = tmp_path / "study.plan.json"
    run_jobs(declared.jobs, plan_path=path)
    source.write_bytes(b"# changed on disk\n")
    plan = read_plan(path)
    assert plan.model_text().encode("utf-8") == original
    for row in plan.rows:
        assert plan.model_text(row.row).encode("utf-8") == original
    wire = json.loads(path.read_bytes())
    assert len(wire["source_texts"]) == 1
    wire["source_texts"][0]["text"] += " "
    path.write_text(json.dumps(wire))
    with pytest.raises(ValueError, match="invalid or duplicate study source text"):
        read_plan(path)


def test_a_run_keeps_the_original_text_with_an_effective_model(tmp_path):
    source = tmp_path / "model.yaml"
    original = b"\xef\xbb\xbf# authored\r\n" + DIAMOND.read_bytes().replace(
        b"\n", b"\r\n"
    ).rstrip(b"\r\n")
    source.write_bytes(original)
    library = tmp_path / "components.yaml"
    library.write_text("components: {Box: {}}\n")
    path = tmp_path / "model.run.json"
    (run,) = run_jobs(
        [ModelJob("model", source, path, workers=1, libraries=(library,))]
    ).values()
    assert run.status == "completed", run.issues
    source.unlink()
    library.unlink()
    assert read_run(path).model_text.encode("utf-8") == original


def test_model_text_changes_name_the_old_values_at_their_paths():
    past = 'failures: {mix: {links: "*"}}\nrecipe: [{sizing: {headroom: 1.5}}]'
    now = past.replace('"*"', '"**"').replace("1.5", "1.2")
    assert model_text_changes(past, now) == [
        {
            "path": ["failures", "mix", "links"],
            "recorded": "*",
            "current": "**",
            "status": "changed",
        },
        {
            "path": ["recipe", 0, "sizing", "headroom"],
            "recorded": 1.5,
            "current": 1.2,
            "status": "changed",
        },
    ]


def test_a_name_in_use_is_refused_before_the_study_starts(tmp_path):
    study = read_study_file(EXAMPLES / "capacity.yaml", output_dir=tmp_path)
    path = tmp_path / "study.plan.json"
    path.write_text("kept")
    with pytest.raises(FileExistsError, match="study.plan.json"):
        run_jobs(study.jobs, plan_path=path)
    assert [one.name for one in tmp_path.iterdir()] == [path.name]
    assert path.read_text() == "kept"
