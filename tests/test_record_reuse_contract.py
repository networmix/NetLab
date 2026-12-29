"""A published measurement must match both its request and its recorded inputs."""

import json
import os
import re
import shutil
import stat
import subprocess
import sys
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest
import yaml
from netlab_model import build_model

import netlab.jobs as jobs
from dev import verify_metrics
from netlab import StaticSelection, read_run
from netlab.artifacts import fingerprint
from netlab.failure_law import build_failure_policies
from netlab.jobs import ModelJob, run_jobs
from netlab.metrics.model import placement_bandwidth
from tests.record_samples import (
    answer_of,
    cases_of,
    measured_column,
    reusable,
    units,
    viewed_cases_of,
    with_wheel_identities,
)
from tests.test_failure_law import _STUB_MODES, _STUB_RATES, _stub
from tests.test_run_model import DIAMOND


def test_editable_worker_startup_change_never_gets_a_reuse_key(tmp_path):
    # The spawned consumer imports jobs before the pool begins work. Edit
    # that source in this gap, and check both the old and new processes.
    package = Path(jobs.__file__).parent
    shutil.copytree(
        package, tmp_path / "netlab", ignore=shutil.ignore_patterns("__pycache__")
    )
    copied_module = tmp_path / "netlab/jobs.py"
    copied_module.chmod(copied_module.stat().st_mode | stat.S_IWUSR)
    metadata = tmp_path / "netlab-0.7.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Name: netlab\nVersion: 0.7.0\n")
    (metadata / "direct_url.json").write_text(
        json.dumps(
            {
                "dir_info": {"editable": True},
                "url": tmp_path.as_uri(),
            }
        )
    )
    script = tmp_path / "run.py"
    script.write_text(
        """
import json
import sys
from pathlib import Path
from netlab.jobs import ModelJob, run_jobs
from netlab import read_run

if __name__ == "__mp_main__":
    marker = Path(__file__).parent / "edited"
    if not marker.exists():
        source = Path(__file__).parent / "netlab/jobs.py"
        original = source.read_text()
        needle = 'observation = {"kind": kind, "document": document}'
        assert original.count(needle) == 1
        source.write_text(original.replace(needle, needle[:-1] + ', "edited": True}'))
        marker.touch()

if __name__ == "__main__":
    def run(label):
        job = ModelJob("same", Path(sys.argv[1]), Path(label + ".json"), names=("stale",), workers=1)
        run_jobs([job])
        return json.loads(job.output.read_text())

    before, after = run("before"), run("after")
    def edited(record):
        question, = [q for q in record["questions"] if q["name"] == "stale"]
        return question["observation"].get("edited", False)

    assert not edited(before) and edited(after)
    for record in before, after:
        assert record["reuse_key"] is None and "netlab: editable install" in record["reuse_refusal"], record["reuse_key"]
    assert read_run(Path("before.json")).reuse_key is None
""".lstrip()
    )
    result = subprocess.run(
        [sys.executable, "-B", str(script), str(DIAMOND.resolve())],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_publication_preserves_previous_file_if_worker_evidence_is_incomplete(tmp_path):
    job = ModelJob("row", DIAMOND, tmp_path / "row.json", names=("cut",), workers=1)
    complete = with_wheel_identities(jobs._run_job(job))
    saved = jobs._publish(job, deepcopy(complete))
    assert saved.reuse_key and reusable(job.output, saved.reuse_key) is not None
    previous = job.output.read_bytes()
    for missing in ("quantum", "delivery", "case"):
        broken = deepcopy(complete)
        answer = answer_of(broken, "cut")
        cases = answer["result"]["studies"][0]["cases"]
        assert [units(x) for x in viewed_cases_of(broken, "cut")] == [[10], [10]]
        if missing == "quantum":
            del answer["q"]
        elif missing == "delivery":
            del cases[1]["readings"]["demand.delivered_units"]
        else:
            cases.pop(1)
        with pytest.raises(ValueError, match="Question 'cut': answers "):
            jobs._publish(job, broken)
        assert job.output.read_bytes() == previous
        assert reusable(job.output, saved.reuse_key) is not None


def test_bandwidth_distinguishes_zero_from_missing_delivery_and_missing_draws(tmp_path):
    exact_job = ModelJob(
        "exact", DIAMOND, tmp_path / "exact.json", names=("cut",), workers=1
    )
    # Without `cd`, cutting `bd` leaves D unreachable: nothing is delivered.
    isolated = yaml.safe_load(DIAMOND.read_text())
    del isolated["network"]["links"]["cd"]
    isolated_job = ModelJob(
        "isolated", isolated, tmp_path / "isolated.json", names=("cut",), workers=1
    )
    drawn_doc = verify_metrics.with_modes(
        verify_metrics.diamond(),
        [verify_metrics._mode(1, name) for name in verify_metrics.LINKS],
        iterations=9,
        seed=101,
    )
    drawn_job = ModelJob(
        "drawn", drawn_doc, tmp_path / "drawn.json", names=("placement",), workers=1
    )
    records = run_jobs([exact_job, isolated_job, drawn_job])
    exact, drawn = records["exact"], records["drawn"]
    assert placement_bandwidth(exact, "cut", probabilities=()).area == 1
    # A run that delivers nothing in the cut case reads as zero delivered.
    isolated = records["isolated"]
    assert read_run(isolated_job.output)["cut"].cases[1].delivered["d"].amount == 0
    (_, cut) = viewed_cases_of(json.loads(isolated_job.output.read_text()), "cut")
    (demand,) = cut["demands"]
    assert (
        demand["offered_units"],
        demand["delivered_units"],
        demand["lost_path_units"],
    ) == (10, 0, 10)
    assert placement_bandwidth(isolated, "cut", probabilities=()).area == 0
    # A delivery changed or removed after publication is refused, never read.
    exact_wire = json.loads(exact_job.output.read_text())
    cases = cases_of(exact_wire, "cut")
    measured_column(answer_of(exact_wire, "cut"), "demand.delivered_units", 1)[0] = 0
    exact_job.output.write_text(json.dumps(exact_wire))
    with pytest.raises(ValueError, match="Question 'cut': "):
        read_run(exact_job.output)
    del cases[1]["readings"]["demand.delivered_units"]
    exact_job.output.write_text(json.dumps(exact_wire))
    with pytest.raises(ValueError, match="Question 'cut': answers .*delivered_units"):
        read_run(exact_job.output)
    assert placement_bandwidth(drawn, "placement", probabilities=()).draws == 9
    drawn_wire = json.loads(drawn_job.output.read_text())
    cases = cases_of(drawn_wire, "placement")
    assert cases[-1]["occurrences"] > 0
    cases.pop()
    drawn_job.output.write_text(json.dumps(drawn_wire))
    with pytest.raises(ValueError, match="Question 'placement': answers "):
        read_run(drawn_job.output)


@pytest.fixture(scope="module")
def seeded(tmp_path_factory):
    """A drawn placement (seed 101) and an exact one (no seed), published."""
    out = tmp_path_factory.mktemp("seeded")
    drawn = verify_metrics.with_modes(
        verify_metrics.diamond(),
        [verify_metrics._mode(1, name) for name in verify_metrics.LINKS],
        iterations=9,
        seed=101,
    )
    rows = [
        ModelJob("drawn", drawn, out / "drawn.json", names=("placement",), workers=1),
        ModelJob("exact", DIAMOND, out / "exact.json", names=("cut",), workers=1),
    ]
    run_jobs(rows)
    return {job.row: job for job in rows}


@pytest.mark.parametrize(
    ("row", "question", "change", "problem"),
    [
        ("drawn", "placement", [123], "does not match the answer's study seeds"),
        ("drawn", "placement", [101.0], "is missing or invalid"),
        ("drawn", "placement", [None], "does not match the answer's study seeds"),
        ("drawn", "placement", [101, 101], "does not match the answer's study seeds"),
        ("exact", "cut", [0], "does not match the answer's study seeds"),
        ("exact", "cut", [], "does not match the answer's study seeds"),
        ("drawn", "placement", 101, "is missing or invalid"),
        ("drawn", "placement", None, "is missing or invalid"),
    ],
)
def test_a_static_answer_keeps_the_seeds_of_its_studies(
    tmp_path, seeded, row, question, change, problem
):
    job = replace(seeded[row], output=tmp_path / "seeds.json")
    record = json.loads(seeded[row].output.read_text())
    (outcome,) = record["questions"]
    seeds = [
        study.get("seed") for study in answer_of(record, question)["result"]["studies"]
    ]
    assert outcome["failure_seeds"] == seeds == ([101] if row == "drawn" else [None])
    assert jobs._publish(job, with_wheel_identities(record)).reuse_key
    changed = deepcopy(record)
    if change is None:
        del changed["questions"][0]["failure_seeds"]
    else:
        changed["questions"][0]["failure_seeds"] = change
    message = f"Question '{question}': failure_seeds {problem}"
    previous = job.output.read_bytes()
    with pytest.raises(ValueError, match=re.escape(message)):
        jobs._publish(job, with_wheel_identities(changed))
    assert job.output.read_bytes() == previous
    job.output.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match=re.escape(message)):
        read_run(job.output)


def test_sampler_pool_is_resolved_against_the_model_that_ran(tmp_path):
    designs = {"router": _stub(False), "fabric": _stub(True)}
    built = {name: build_model(doc) for name, doc in designs.items()}
    law = build_failure_policies(built, _STUB_MODES, _STUB_RATES)["router"]
    doc = deepcopy(designs["router"])
    # 10+30 and 10+20+10 have the same weight (40) but different pool sizes.
    doc["physical"]["s2"]["length"] = 20
    doc["physical"]["s3"] = {**doc["physical"]["s2"], "length": 10}
    doc["failures"] = {"mix": law.policy}
    doc["questions"] = {
        "q": {
            "type": "placement",
            "demands": "d",
            "failures": ["mix"],
            "iterations": 7,  # The segment race first picks s3 on draw 6.
            "seed": 11,
        }
    }
    job = ModelJob(
        "stub", doc, tmp_path / "stub.json", workers=1, failure_laws={"mix": law}
    )
    run_jobs([job])
    record = json.loads(job.output.read_text())
    assert record["status"] == "completed", record["issues"]
    first = record["provenance"]["failure_laws"]["mix"]["modes"][0]
    assert first == {"name": "segment", "pool_size": 3, "weight": "40", "take": 1}
    assert any(
        cause["element"] == {"physical": "s3"}
        for case in cases_of(record, "q")
        for cause in case["causes"]
    )


@pytest.mark.timeout(120)
@pytest.mark.parametrize(
    "plant, diagnostic", [("swap", "placement cut"), ("capacity", "capacity cut")]
)
def test_seed_verifier_rejects_bad_values_for_individual_cuts(
    tmp_path, monkeypatch, plant, diagnostic
):
    read, rate = verify_metrics._read, verify_metrics._rate
    row = None

    def track(job, completed):
        nonlocal row
        row = job.row
        record = read(job, completed)
        if row == "baseline-101" and plant == "swap":
            cuts = {
                verify_metrics._down(case): case for case in record["placement"].cases
            }
            assert cuts[frozenset({"ab"})].weight == cuts[frozenset({"cd"})].weight == 1
            assert rate(cuts[frozenset({"cd"})], capacity=False) == 5
        return record

    def corrupt(case, *, capacity):
        value = rate(case, capacity=capacity)
        if (
            row == "baseline-101"
            and verify_metrics._down(case) == {"ab"}
            and capacity == (plant == "capacity")
        ):
            assert value == 3
            return 103 if capacity else 5
        return value

    monkeypatch.setattr(verify_metrics, "_read", track)
    monkeypatch.setattr(verify_metrics, "_rate", corrupt)
    with pytest.raises(AssertionError, match=diagnostic):
        verify_metrics.verify_seeds(tmp_path)


@pytest.mark.timeout(120)
def test_seed_report_binds_every_metric_version_to_rows_and_paired_summary(tmp_path):
    report = verify_metrics.verify_seeds(tmp_path)
    versions = report.get("metrics", {})
    assert set(versions) == {
        "bandwidth_availability",
        "cost_power_rates",
        "paired_comparison",
    }
    assert report["paired"]["metric"] == "paired_comparison"
    assert report["paired"]["version"] == versions["paired_comparison"]
    for path in sorted(tmp_path.glob("*.run.json")):
        record = json.loads(path.read_text())
        assert record["provenance"]["metrics"] == versions
        installed = with_wheel_identities(record)
        job = ModelJob(record["row"], {}, tmp_path / "installed.json")
        key = jobs._publish(job, deepcopy(installed)).reuse_key
        assert key
        for name in versions:
            changed = deepcopy(installed)
            changed["provenance"]["metrics"][name] += "-next"
            changed_key = jobs._publish(job, changed).reuse_key
            assert changed_key and changed_key != key


def test_early_setting_refusal_preserves_coordinates_and_other_settings(tmp_path):
    good = ModelJob(
        "good",
        DIAMOND,
        tmp_path / "good.json",
        workers=1,
        timeout=8,
        names=("healthy",),
        outputs=StaticSelection(loads=True),
        coordinates={"site": "west", "generation_seed": 23},
    )
    bad = replace(good, row="bad", output=tmp_path / "bad.json", workers=0)
    late = replace(
        good,
        row="late",
        output=tmp_path / "late.json",
        model={"units": {"resolution": -1}},
    )
    run_jobs([good, bad, late])
    valid, rejected, model_refusal = (
        json.loads(job.output.read_text()) for job in (good, bad, late)
    )
    assert units(viewed_cases_of(valid, "healthy")[0]) == [10]
    assert rejected["status"] == model_refusal["status"] == "refused"
    assert rejected["coordinates"] == model_refusal["coordinates"] == good.coordinates
    assert rejected["settings"] == {**valid["settings"], "workers": None}
    assert rejected["rejected_settings"] == {
        "workers": {"requested": 0, "applied": None}
    }
    assert rejected["issues"][0]["places"][0]["key_path"] == ["workers"]
    assert model_refusal["settings"] == valid["settings"]


def test_installed_record_identity_covers_the_imported_package(tmp_path, monkeypatch):
    import hashlib
    from base64 import urlsafe_b64encode
    from importlib.metadata import Distribution
    from importlib.util import spec_from_file_location

    from netlab import artifacts

    root = tmp_path / "sample"
    root.mkdir()
    imported = root / "__init__.py"
    data = b"VALUE = 1\n"
    imported.write_bytes(data)
    metadata = tmp_path / "sample-1.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Name: sample\nVersion: 1.0\n")
    record = metadata / "RECORD"
    digest = urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
    record.write_text(
        f"sample/__init__.py,sha256={digest},{len(data)}\nsample-1.0.dist-info/RECORD,,\n"
    )
    monkeypatch.setattr(
        artifacts, "distribution", lambda name: Distribution.at(metadata)
    )
    monkeypatch.setattr(
        artifacts, "find_spec", lambda name: spec_from_file_location(name, imported)
    )
    assert artifacts._installed_identity("sample", ("sample",)) == {
        "version": "1.0",
        "record_sha256": hashlib.sha256(record.read_bytes()).hexdigest(),
    }
    direct = metadata / "direct_url.json"
    direct.write_text('{"dir_info": {}, "url": "file:///source"}')
    assert (
        artifacts._installed_identity("sample", ("sample",))["reuse_refusal"]
        == "path install"
    )
    direct.unlink()
    record.write_text("sample/__init__.py,,\nsample-1.0.dist-info/RECORD,,\n")
    assert artifacts._installed_identity("sample", ("sample",))["record_sha256"] is None
    record.unlink()
    assert (
        artifacts._installed_identity("sample", ("sample",))["reuse_refusal"]
        == "no installed RECORD"
    )


def _placed_and_capacity(tmp_path):
    model = verify_metrics.with_modes(
        verify_metrics.diamond(), [verify_metrics._mode(1, "ab")]
    )
    return ModelJob(
        "two",
        model,
        tmp_path / "two.json",
        names=("capacity", "placement"),
        workers=1,
        outputs=StaticSelection(
            cost_distribution=True, edge_flows=True, reference_cost=True
        ),
    )


def _placement_case(record: dict, index: int) -> dict:
    return cases_of(record, "placement")[index]


@pytest.mark.parametrize(
    "damage",
    [
        "question",
        "cost bins",
        "edge flows",
        "pair endpoints",
        "row identity",
        "accounting",
        "row loss",
        "reference costs",
        "case swapped",
        "case weight",
        "case order",
        "bin order",
    ],
)
def test_any_change_to_worker_evidence_preserves_the_published_answer(tmp_path, damage):
    # Damage to a worker answer leaves the previous, reusable result in place.
    job = _placed_and_capacity(tmp_path)
    complete = with_wheel_identities(jobs._run_job(job))
    good = jobs._publish(job, deepcopy(complete))
    assert good.reuse_key and reusable(job.output, good.reuse_key) is not None
    previous = job.output.read_bytes()
    damaged = deepcopy(complete)
    healthy, cut = cases_of(damaged, "placement")
    if damage == "question":
        damaged["questions"] = [
            q for q in damaged["questions"] if q["name"] != "placement"
        ]
    elif damage == "cost bins":
        # 5 units over A-B-D at cost 1+1, 3 over A-C-D at cost 2+2.
        (cost,) = healthy["readings"]["leaf.cost_distribution"]["values"]
        bins = cost["bins"]
        assert [(b["physical_path_cost"], b["delivered_units"]) for b in bins] == [
            (2, 5),
            (4, 3),
        ]
        healthy["readings"]["leaf.cost_distribution"] = {"unavailable": "not_recorded"}
        (placement,) = [
            item for item in damaged["questions"] if item["name"] == "placement"
        ]
        placement["expected"]["answer_sha256"] = fingerprint(
            placement["observation"]["document"]
        )
    elif damage == "edge flows":
        (flows,) = healthy["readings"]["case.edge_flows"]["values"]
        assert flows["ab"] == {"A": 5, "B": 0}
        flows["ab"]["A"] = 4
    elif damage == "pair endpoints":
        (case,) = cases_of(damaged, "capacity")[:1]
        assert case["pairs"][0]["sources"] == ["A"]
        case["pairs"][0]["sources"] = []
    elif damage == "row identity":
        del answer_of(damaged, "placement")["result"]["studies"][0]["registry"][
            "leaves"
        ][0]["demand"]
    elif damage == "accounting":
        del answer_of(damaged, "placement")["result"]["accounting"]
    elif damage == "row loss":
        del cut["readings"]["leaf.reference_shortfall_units"]
    elif damage == "reference costs":
        (placement,) = [q for q in damaged["questions"] if q["name"] == "placement"]
        # A to D costs 1+1 over A-B-D.
        assert placement["observation"]["reference_cost"] == [2]
        del placement["observation"]["reference_cost"]
    elif damage == "case swapped":
        answer = answer_of(damaged, "placement")
        answer["result"]["studies"][0]["cases"][1] = {
            **healthy,
            **{key: cut[key] for key in ("index", "chance")},
        }
    elif damage == "case weight":
        healthy["chance"], cut["chance"] = cut["chance"], healthy["chance"]
    elif damage == "case order":
        cases_of(damaged, "placement").reverse()
    else:
        # The same two bins in the other order: a different answer document.
        healthy["readings"]["leaf.cost_distribution"]["values"][0]["bins"].reverse()
    problem = (
        "requested_questions"
        if damage == "question"
        else "Question '(placement|capacity)': "
    )
    if damage == "cost bins":
        problem = r"\.cost_distribution is required by settings.outputs"
    with pytest.raises(ValueError, match=problem):
        jobs._publish(job, damaged)
    assert job.output.read_bytes() == previous
    assert reusable(job.output, good.reuse_key) is not None


def test_resealed_changes_to_a_case_are_refused_by_the_module(tmp_path):
    job = ModelJob("cut", DIAMOND, tmp_path / "row.json", names="cut", workers=1)
    run_jobs((job,))
    assert read_run(job.output)["cut"].status == "answered"
    record = json.loads(job.output.read_text())
    (question,) = record["questions"]
    document = question["observation"]["document"]
    _, cut = cases_of(record, "cut")
    for causes in (None, {}, [{}], [{"failure": 42}], [{"failure": ""}]):
        cut["causes"] = causes
        question["expected"]["answer_sha256"] = fingerprint(document)
        job.output.write_text(json.dumps(record))
        with pytest.raises(
            ValueError, match=r"Question 'cut': answers /answers/0/result/studies/0"
        ):
            read_run(job.output)


@pytest.mark.parametrize("effect", ["down", "drop"])
def test_published_directional_cases_have_distinct_physical_identities(
    tmp_path, effect
):
    model = verify_metrics.diamond()
    model["failures"] = {
        "direction-down": {"links": "ab", "from": "A"},
        "direction-drop": {"links": "ab", "from": "A", "effect": "drop"},
    }
    model["questions"]["placement"]["failures"] = list(model["failures"])
    job = ModelJob(
        "directions", model, tmp_path / "row.json", names="placement", workers=1
    )
    run_jobs((job,))
    record = json.loads(job.output.read_text())
    assert record["status"] == "completed", record["issues"]
    studies = {
        study["name"]: study
        for study in answer_of(record, "placement")["result"]["studies"]
    }
    name = f"direction-{effect}"
    healthy, case = studies[name]["cases"]
    target = {"link": "ab", "from": "A"}
    assert case[effect] == {"nodes": [], "links": [], "edges": [target]}
    assert case["causes"] == [{"failure": name, "effect": effect, "element": target}]
    other = studies["direction-drop" if effect == "down" else "direction-down"]

    # The other study cuts the same direction with the other effect.
    other_effect = "drop" if effect == "down" else "down"
    assert other["cases"][1][other_effect]["edges"] == [target]
    assert other["cases"][1][effect]["edges"] == []
    assert healthy[effect]["edges"] == []
    assert read_run(job.output)["placement"].status == "answered"
    assert jobs._publish(job, with_wheel_identities(record)).reuse_key


def test_invalid_coordinates_and_non_string_setting_keys_are_not_lost(tmp_path):
    job = ModelJob(
        "bad",
        DIAMOND,
        tmp_path / "bad.json",
        workers=0,
        names=("healthy",),
        coordinates={"site": "west", "seed": [23], "rack": {"name": "one"}},
        outputs={1: True, "1": False},
    )
    result = run_jobs([job])[job.row]
    record = json.loads(job.output.read_text())
    assert record["status"] == "refused" and record["coordinates"] == {"site": "west"}
    assert record["settings"]["names"] == ["healthy"]
    issues = {
        tuple(issue["places"][0]["key_path"]): issue for issue in record["issues"]
    }
    assert issues["coordinates", "seed"]["requested"] == {"key": "seed", "value": [23]}
    assert issues["coordinates", "rack"]["requested"] == {
        "key": "rack",
        "value": {"entries": [["name", "one"]]},
    }
    assert all(
        issues["coordinates", name]["applied"] is None for name in ("seed", "rack")
    )
    assert record["rejected_settings"]["outputs"] == {
        "requested": {"entries": [[1, True], ["1", False]]},
        "applied": None,
    }
    assert read_run(job.output).issues == result.issues


@pytest.mark.parametrize("damage", ["changed", "unhashed", "unlisted"])
def test_record_hashes_cover_non_anchor_importable_code(tmp_path, monkeypatch, damage):
    import hashlib
    from base64 import urlsafe_b64encode
    from importlib.metadata import Distribution
    from importlib.util import spec_from_file_location

    from netlab import artifacts

    root = tmp_path / "sample"
    root.mkdir()
    imported = root / "__init__.py"
    worker = root / "jobs.py"
    metadata = tmp_path / "sample-1.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Name: sample\nVersion: 1.0\n")
    record = metadata / "RECORD"
    main = b"VERSION = 1\n"
    before = b"DELIVERED = 5\n"
    imported.write_bytes(main)
    worker.write_bytes(before)

    def recorded(name, data):
        digest = urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
        return f"sample/{name},sha256={digest},{len(data)}\n"

    entry = recorded("jobs.py", before)
    anchor = recorded("__init__.py", main)
    trailer = "sample-1.0.dist-info/RECORD,,\n"
    record.write_text(anchor + entry + trailer)
    monkeypatch.setattr(
        artifacts, "distribution", lambda name: Distribution.at(metadata)
    )
    monkeypatch.setattr(
        artifacts, "find_spec", lambda name: spec_from_file_location(name, imported)
    )
    assert artifacts._installed_identity("sample", ("sample",)) == {
        "version": "1.0",
        "record_sha256": hashlib.sha256(record.read_bytes()).hexdigest(),
    }
    if damage == "changed":
        worker.write_bytes(b"DELIVERED = 10\n")
        reason = "does not match RECORD hash"
    elif damage == "unhashed":
        record.write_text(anchor + "sample/jobs.py,,\n" + trailer)
        reason = "no hash in RECORD"
    else:
        record.write_text(anchor + trailer)
        reason = "missing from RECORD"
    found = artifacts._installed_identity("sample", ("sample",))
    assert (
        found["record_sha256"] is None
        and f"jobs.py: {reason}" in found["reuse_refusal"]
    )


def _pyc(source: Path, code_text: bytes, *, flags: int = 0) -> bytes:
    """Bytecode whose header passes the loader's check for ``source``."""
    import importlib.util
    import marshal
    import struct

    if flags & 1:
        check = importlib.util.source_hash(source.read_bytes())
    else:
        status = source.stat()
        check = struct.pack(
            "<II", int(status.st_mtime) & 0xFFFFFFFF, status.st_size & 0xFFFFFFFF
        )
    code = compile(code_text, str(source), "exec", dont_inherit=True)
    return (
        importlib.util.MAGIC_NUMBER
        + struct.pack("<I", flags)
        + check
        + marshal.dumps(code)
    )


@pytest.mark.parametrize(
    "bytecode",
    [
        "compiled",
        "planted",
        "stale",
        "unchecked hash",
        "checked hash",
        "other tag",
        "unreadable",
        "sourceless",
        "legacy beside source",
    ],
)
def test_bytecode_is_trusted_only_as_its_verified_source(
    tmp_path, monkeypatch, bytecode
):
    import hashlib
    from base64 import urlsafe_b64encode
    from importlib.metadata import Distribution
    from importlib.util import spec_from_file_location

    from netlab import artifacts

    root = tmp_path / "sample"
    cache = root / "__pycache__"
    cache.mkdir(parents=True)
    imported = root / "__init__.py"
    worker = root / "jobs.py"
    imported.write_bytes(b"VERSION = 1\n")
    worker.write_bytes(b"DELIVERED = 5\n")
    tag = sys.implementation.cache_tag
    level = f".opt-{sys.flags.optimize}" if sys.flags.optimize else ""
    compiled = cache / f"jobs.{tag}{level}.pyc"
    metadata = tmp_path / "sample-1.0.dist-info"
    metadata.mkdir()

    def recorded(path):
        data = path.read_bytes()
        digest = urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
        return f"{path.relative_to(tmp_path).as_posix()},sha256={digest},{len(data)}\n"

    # pip lists the bytecode it compiles without a hash.
    lines = [
        recorded(imported),
        recorded(worker),
        f"{compiled.relative_to(tmp_path).as_posix()},,\n",
        "sample-1.0.dist-info/RECORD,,\n",
    ]
    planted = b"DELIVERED = 10\n"
    refusal = None
    if bytecode == "compiled":
        compiled.write_bytes(_pyc(worker, worker.read_bytes()))
    elif bytecode == "planted":
        compiled.write_bytes(_pyc(worker, planted))
        refusal = f"{compiled}: bytecode does not match its source"
    elif bytecode == "stale":
        data = bytearray(_pyc(worker, planted))
        data[8:12] = (int.from_bytes(data[8:12], "little") ^ 1).to_bytes(4, "little")
        compiled.write_bytes(bytes(data))
    elif bytecode in ("unchecked hash", "checked hash"):
        compiled.write_bytes(
            _pyc(worker, planted, flags=1 if bytecode == "unchecked hash" else 3)
        )
        refusal = f"{compiled}: bytecode does not match its source"
    elif bytecode == "other tag":
        (cache / "jobs.other-99.pyc").write_bytes(_pyc(worker, planted))
    elif bytecode == "unreadable":
        compiled.write_bytes(_pyc(worker, planted)[:16] + b"\xff")
        refusal = f"{compiled}: bytecode cannot be read"
    elif bytecode == "sourceless":
        (root / "extra.pyc").write_bytes(_pyc(worker, planted))
        refusal = f"{root / 'extra.pyc'}: missing from RECORD"
    else:
        # The path finder takes __init__.py; it never loads __init__.pyc.
        (root / "__init__.pyc").write_bytes(_pyc(imported, b"VERSION = 2\n"))
    (metadata / "METADATA").write_text("Name: sample\nVersion: 1.0\n")
    (metadata / "RECORD").write_text("".join(lines))
    monkeypatch.setattr(
        artifacts, "distribution", lambda name: Distribution.at(metadata)
    )
    monkeypatch.setattr(
        artifacts, "find_spec", lambda name: spec_from_file_location(name, imported)
    )
    found = artifacts._installed_identity("sample", ("sample",))
    if refusal is None:
        assert found == {
            "version": "1.0",
            "record_sha256": hashlib.sha256(
                (metadata / "RECORD").read_bytes()
            ).hexdigest(),
        }
    else:
        assert found["record_sha256"] is None and found["reuse_refusal"] == refusal


@pytest.fixture
def sample(tmp_path, monkeypatch):
    """An installed package of one module with its bytecode, the only one of a producer."""
    import importlib.util
    from importlib.metadata import Distribution

    import netlab
    from netlab import artifacts

    source = tmp_path / "sample/__init__.py"
    source.parent.mkdir()
    source.write_bytes(b"DELIVERED = 5\n")
    compiled = Path(importlib.util.cache_from_source(str(source)))
    compiled.parent.mkdir(parents=True, exist_ok=True)
    compiled.write_bytes(_pyc(source, source.read_bytes()))
    metadata = tmp_path / "sample-1.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Name: sample\nVersion: 1.0\n")
    monkeypatch.setattr(
        artifacts, "distribution", lambda name: Distribution.at(metadata)
    )
    monkeypatch.setattr(
        artifacts,
        "find_spec",
        lambda name: importlib.util.spec_from_file_location(name, source),
    )
    monkeypatch.setattr(artifacts, "_RUN_MODULES", {"sample": ("sample",)})
    monkeypatch.setattr(artifacts, "_SOLVE_PACKAGES", ("sample",))
    monkeypatch.setattr(artifacts, "_MATCHING_BYTECODE", {})
    compared = []

    def counted(code, name, *args, **options):
        compared.append(name)
        return compile(code, name, *args, **options)

    monkeypatch.setattr(artifacts, "compile", counted, raising=False)

    def record():
        import hashlib
        from base64 import urlsafe_b64encode

        digest = urlsafe_b64encode(hashlib.sha256(source.read_bytes()).digest())
        text = f"sample/__init__.py,sha256={digest.decode().rstrip('=')},\n"
        text += "sample-1.0.dist-info/RECORD,,\n"
        (metadata / "RECORD").write_text(text)
        found = hashlib.sha256(text.encode()).hexdigest()
        monkeypatch.setattr(netlab, "_IMPORTED_RECORDS", {"sample": found})

    record()
    return source, compiled, record, compared


def _replace(path, data):
    """Write other bytes of the same length into a file and put its time back."""
    status = path.stat()
    assert len(data) == status.st_size and data != path.read_bytes()
    path.write_bytes(data)
    os.utime(path, ns=(status.st_atime_ns, status.st_mtime_ns))
    now = path.stat()
    assert (now.st_ino, now.st_size, now.st_mtime_ns) == (
        status.st_ino,
        status.st_size,
        status.st_mtime_ns,
    )


def test_three_rows_compare_the_same_bytecode_once(sample):
    from netlab.artifacts import recheck_run_packages, run_packages

    source, _, _, compared = sample
    for _ in range(3):
        packages = run_packages(built=False)
        assert packages["sample"]["record_sha256"]
        assert not recheck_run_packages(packages, built=False, timed=False)
    assert compared == [str(source)]


@pytest.mark.parametrize("changed", ["bytecode", "source"])
def test_a_file_changed_between_two_publications_is_refused(sample, changed):
    from netlab.artifacts import recheck_run_packages, run_packages

    source, compiled, _, _ = sample
    packages = run_packages(built=False)
    path = {"bytecode": compiled, "source": source}[changed]
    data = path.read_bytes()
    other = {
        "bytecode": _pyc(source, b"DELIVERED = 7\n"),
        "source": b"DELIVERED = 7\n",
    }[changed]
    for _ in range(2):
        assert not recheck_run_packages(packages, built=False, timed=False)
        _replace(path, other)
        # A refusal is found again each time.
        for _ in range(2):
            (refused,) = recheck_run_packages(packages, built=False, timed=False)
            assert "identity changed before publication" in refused
        _replace(path, data)


def test_new_source_in_record_is_compared_with_the_old_bytecode(sample):
    from netlab.artifacts import run_packages

    source, compiled, record, compared = sample
    assert run_packages(built=False)["sample"]["record_sha256"]
    _replace(source, b"DELIVERED = 7\n")
    record()
    for _ in range(2):
        found = run_packages(built=False)["sample"]
        assert found["record_sha256"] is None
        assert (
            found["reuse_refusal"] == f"{compiled}: bytecode does not match its source"
        )
    assert len(compared) == 3


def test_wheel_replaced_after_worker_import_cannot_claim_new_record(tmp_path):
    # Use a private wheel-shaped installation. The replacement updates both
    # the module and its observed RECORD after the worker imports NetLab.
    package = Path(jobs.__file__).parent
    shutil.copytree(
        package, tmp_path / "netlab", ignore=shutil.ignore_patterns("__pycache__")
    )
    source = tmp_path / "netlab/jobs.py"
    source.chmod(source.stat().st_mode | stat.S_IWUSR)
    metadata = tmp_path / "netlab-0.7.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Name: netlab\nVersion: 0.7.0\n")
    script = tmp_path / "run.py"
    script.write_text(
        """
from base64 import urlsafe_b64encode
from csv import writer
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import sys

ROOT = Path(__file__).parent
RECORD = ROOT / "netlab-0.7.0.dist-info/RECORD"
SOURCE = ROOT / "netlab/jobs.py"
MARKER = ROOT / "upgrade"


def wheel_record():
    with RECORD.open("w", newline="") as file:
        csv = writer(file)
        for path in sorted((ROOT / "netlab").rglob("*.py")):
            data = path.read_bytes()
            digest = urlsafe_b64encode(sha256(data).digest()).decode().rstrip("=")
            csv.writerow([path.relative_to(ROOT).as_posix(), f"sha256={digest}", len(data)])
        csv.writerow([RECORD.relative_to(ROOT).as_posix(), "", ""])


if __name__ == "__main__":
    wheel_record()

from netlab import artifacts
from netlab.jobs import ModelJob, run_jobs
from netlab import read_run
from netlab.run_record import PublicationError

# Isolate the package under replacement. The other ledger entries keep
# their installed versions, which the answers state, with a stable record.
verify = artifacts._installed_identity


def installed(package, modules, **options):
    if package == "netlab":
        return verify(package, modules, **options)
    return {"version": version(package), "record_sha256": "1" * 64}


artifacts._installed_identity = installed

if __name__ == "__mp_main__" and MARKER.is_file():
    code = SOURCE.read_text()
    needle = 'observation = {"kind": kind, "document": document}'
    assert code.count(needle) == 1
    SOURCE.write_text(code.replace(needle, needle[:-1] + ', "edited": True}'))
    wheel_record()
    MARKER.unlink()


def solve(label):
    job = ModelJob("same", Path(sys.argv[1]), ROOT / f"{label}.json", names=("stale",), workers=1)
    run_jobs([job], overwrite=True)
    record = json.loads(job.output.read_text())
    question, = [item for item in record["questions"] if item["name"] == "stale"]
    edited = question["observation"].get("edited", False)
    print(label, edited, record["reuse_key"], record.get("reuse_refusal"), flush=True)
    return job.output, record, edited


if __name__ == "__main__":
    old_record = sha256(RECORD.read_bytes()).hexdigest()
    clean_path, clean, original = solve("clean")
    assert not original and clean["reuse_key"]
    assert clean["provenance"]["packages"]["netlab"]["record_sha256"] == old_record
    old_path = ROOT / "loaded.json"
    old_bytes = clean_path.read_bytes()
    old_path.write_bytes(old_bytes)
    MARKER.touch()
    try:
        solve("loaded")
    except PublicationError as error:
        assert "package identity changed before publication" in str(error)
    else:
        raise AssertionError("the changed package was allowed to publish")
    assert old_path.read_bytes() == old_bytes
    new_path, fresh, after = solve("fresh")
    assert after
    latest = sha256(RECORD.read_bytes()).hexdigest()
    assert fresh["reuse_key"] and fresh["reuse_key"] != clean["reuse_key"]
    assert fresh["provenance"]["packages"]["netlab"]["record_sha256"] == latest != old_record
    assert json.loads(new_path.read_text()) == fresh and read_run(new_path).reuse_key == fresh["reuse_key"]
""".lstrip()
    )
    result = subprocess.run(
        [sys.executable, "-B", str(script), str(DIAMOND.resolve())],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _two_scope_load_job(tmp_path):
    model = {
        "units": {"resolution": 1},
        "network": {
            "nodes": dict.fromkeys("ABCD", {}),
            "links": {
                "ab": {"ends": ["A", "B"], "capacity": 10},
                "cd": {"ends": ["C", "D"], "capacity": 10},
            },
        },
        "domains": {
            name: {
                "nodes": nodes,
                "forwarding": {"routing": "shortest_paths", "admission": "none"},
            }
            for name, nodes in (("west", ["A", "B"]), ("east", ["C", "D"]))
        },
        "demands": {
            "left": {"source": "A", "destination": "B", "rate": 3},
            "right": {"source": "C", "destination": "D", "rate": 7},
        },
        "questions": {"fit": {"type": "placement", "demands": "**"}},
    }
    return ModelJob(
        "two",
        model,
        tmp_path / "two.json",
        names=("fit",),
        workers=1,
        outputs=StaticSelection(loads=True),
    )


def test_requested_loads_keep_each_forwarding_scope(tmp_path):
    job = _two_scope_load_job(tmp_path)
    raw = with_wheel_identities(jobs._run_job(job))
    full = jobs._publish(job, deepcopy(raw))
    assert full.reuse_key and reusable(job.output, full.reuse_key) is not None
    previous = job.output.read_bytes()
    (case,) = cases_of(raw, "fit")
    # The left demand uses west, the right uses east; each scope keeps its loads.
    assert [
        (scope["scope"]["address"], scope["delivered_units"], scope["loads"])
        for scope in case["scopes"]
    ] == [
        ("east", 7, {"ab": {"A": 0, "B": 0}, "cd": {"C": 7, "D": 0}}),
        ("west", 3, {"ab": {"A": 3, "B": 0}, "cd": {"C": 0, "D": 0}}),
    ]
    case["scopes"].reverse()
    with pytest.raises(ValueError, match="Question 'fit': "):
        jobs._publish(job, raw)
    assert job.output.read_bytes() == previous
    assert reusable(job.output, full.reuse_key) is not None


def _sample(tmp_path, monkeypatch, worker_text):
    """A hashed two-file package whose RECORD lists its compiled cache unhashed."""
    import hashlib
    from base64 import urlsafe_b64encode
    from importlib.metadata import Distribution
    from importlib.util import spec_from_file_location

    from netlab import artifacts

    root = tmp_path / "sample"
    root.mkdir()
    imported = root / "__init__.py"
    worker = root / "jobs.py"
    imported.write_bytes(b"VERSION = 1\n")
    worker.write_bytes(worker_text)
    metadata = tmp_path / "sample-1.0.dist-info"
    metadata.mkdir()

    def recorded(path):
        data = path.read_bytes()
        digest = urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
        return f"{path.relative_to(tmp_path).as_posix()},sha256={digest},{len(data)}\n"

    tag = sys.implementation.cache_tag
    (metadata / "METADATA").write_text("Name: sample\nVersion: 1.0\n")
    (metadata / "RECORD").write_text(
        recorded(imported)
        + recorded(worker)
        + f"sample/__pycache__/jobs.{tag}.pyc,,\n"
        + "sample-1.0.dist-info/RECORD,,\n"
    )
    monkeypatch.setattr(
        artifacts, "distribution", lambda name: Distribution.at(metadata)
    )
    monkeypatch.setattr(
        artifacts, "find_spec", lambda name: spec_from_file_location(name, imported)
    )
    return worker, metadata, recorded


_HASH_MODE_IDENTITY = """
import json, sys
from importlib.metadata import Distribution
from importlib.util import spec_from_file_location
from pathlib import Path

from netlab import artifacts

metadata, imported = Path(sys.argv[1]), Path(sys.argv[2])
artifacts.distribution = lambda name: Distribution.at(metadata)
artifacts.find_spec = lambda name: spec_from_file_location(name, imported)
identity = artifacts._installed_identity("sample", ("sample",))
from sample import jobs

print(json.dumps({"identity": identity, "delivered": jobs.DELIVERED}))
"""


@pytest.mark.parametrize(
    ("flags", "mode", "runs"),
    [
        (3, "default", False),
        (3, "always", False),
        (3, "never", True),
        (1, "default", True),
        (1, "never", True),
        (1, "always", False),
    ],
)
def test_hash_based_bytecode_follows_the_interpreter_check_mode(
    tmp_path, monkeypatch, flags, mode, runs
):
    # A hash-based cache of the previous jobs.py (DELIVERED = 5) survives an
    # upgrade of the source (DELIVERED = 10) and its RECORD. The loader
    # checks the hash for a checked pyc unless the mode is "never", and for
    # an unchecked one only under "always"; a failed check makes it compile
    # the new source. The subprocess runs under the mode and imports jobs.
    import hashlib
    from importlib.util import cache_from_source

    worker, metadata, recorded = _sample(tmp_path, monkeypatch, b"DELIVERED = 5\n")
    cache = Path(cache_from_source(str(worker)))
    cache.parent.mkdir()
    cache.write_bytes(_pyc(worker, worker.read_bytes(), flags=flags))
    worker.write_bytes(b"DELIVERED = 10\n")
    record = metadata / "RECORD"
    lines = record.read_text().splitlines(keepends=True)
    record.write_text("".join(recorded(worker) if "jobs.py" in x else x for x in lines))
    script = tmp_path / "hash_mode_identity.py"
    script.write_text(_HASH_MODE_IDENTITY)
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "--check-hash-based-pycs",
            mode,
            str(script),
            str(metadata),
            str(worker.parent / "__init__.py"),
        ],
        capture_output=True,
        text=True,
        timeout=60,
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr
    found = json.loads(result.stdout)
    assert found["delivered"] == (5 if runs else 10)
    if runs:
        assert found["identity"] == {
            "version": "1.0",
            "record_sha256": None,
            "reuse_refusal": f"{cache}: bytecode does not match its source",
        }
    else:
        assert found["identity"] == {
            "version": "1.0",
            "record_sha256": hashlib.sha256(record.read_bytes()).hexdigest(),
        }


_CACHED_IDENTITY = """
import json, marshal, struct, sys
from importlib.metadata import Distribution
from importlib.util import MAGIC_NUMBER, cache_from_source, spec_from_file_location
from pathlib import Path

from netlab import artifacts

metadata, imported, worker = (Path(arg) for arg in sys.argv[1:4])
if sys.argv[4] == "interpreter":
    target = Path(cache_from_source(str(worker)))
else:
    level = f".opt-{sys.flags.optimize}" if sys.flags.optimize else ""
    tag = sys.implementation.cache_tag
    target = worker.parent / "__pycache__" / f"{worker.stem}.{tag}{level}.pyc"
target.parent.mkdir(parents=True, exist_ok=True)
status = worker.stat()
header = struct.pack(
    "<III", 0, int(status.st_mtime) & 0xFFFFFFFF, status.st_size & 0xFFFFFFFF
)
code = compile(b"DELIVERED = 10\\n", str(worker), "exec", dont_inherit=True)
target.write_bytes(MAGIC_NUMBER + header + marshal.dumps(code))
artifacts.distribution = lambda name: Distribution.at(metadata)
artifacts.find_spec = lambda name: spec_from_file_location(name, imported)
identity = artifacts._installed_identity("sample", ("sample",))
print(json.dumps({"planted": str(target), "identity": identity}))
"""


@pytest.mark.parametrize("place", ["interpreter", "package"])
@pytest.mark.parametrize("level", [0, 1])
def test_bytecode_is_read_where_the_interpreter_caches_it(
    tmp_path, monkeypatch, level, place
):
    # With a relocated cache prefix the interpreter loads jobs.py's bytecode
    # from under the prefix, at its optimization level, and never from the
    # package's __pycache__. A planted header-valid pyc counts only there.
    worker, metadata, _ = _sample(tmp_path, monkeypatch, b"DELIVERED = 5\n")
    script = tmp_path / "cached_identity.py"
    script.write_text(_CACHED_IDENTITY)
    prefix = tmp_path / "prefix"
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            *(["-O"] if level else []),
            "-X",
            f"pycache_prefix={prefix}",
            str(script),
            str(metadata),
            str(worker.parent / "__init__.py"),
            str(worker),
            place,
        ],
        capture_output=True,
        text=True,
        timeout=60,
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr
    found = json.loads(result.stdout)
    planted = Path(found["planted"])
    assert planted.is_relative_to(prefix) is (place == "interpreter")
    identity = found["identity"]
    if place == "interpreter":
        assert identity["record_sha256"] is None
        assert (
            identity["reuse_refusal"]
            == f"{planted}: bytecode does not match its source"
        )
    else:
        assert identity.get("reuse_refusal") is None and identity["record_sha256"]


def test_open_requires_strict_json_and_a_seal_even_without_reuse(tmp_path):
    job = ModelJob(
        "plain", DIAMOND, tmp_path / "plain.json", names="healthy", workers=1
    )
    run_jobs([job])
    original = json.loads(job.output.read_text())
    original["reuse_key"] = None
    del original["content_sha256"]
    original["content_sha256"] = fingerprint(original)
    valid = json.dumps(original, separators=(",", ":"))
    job.output.write_text(valid)
    assert read_run(job.output)["healthy"].cases[0].delivered["d"].amount == 10

    for source, field in (
        (valid[:-1], "Expecting"),
        (
            valid.replace('"workers":1', '"workers":1,"workers":1', 1),
            "duplicate JSON key 'workers'",
        ),
        (valid.replace('"workers":1', '"workers":NaN', 1), "nonfinite JSON number NaN"),
        (
            valid.replace('"workers":1', '"workers":1e309', 1),
            "nonfinite JSON number 1e309",
        ),
    ):
        job.output.write_text(source)
        with pytest.raises(ValueError, match=field) as failure:
            read_run(job.output)
        assert str(job.output) in str(failure.value)

    del original["content_sha256"]
    job.output.write_text(json.dumps(original))
    with pytest.raises(ValueError, match="content_sha256"):
        read_run(job.output)
    with pytest.raises(FileNotFoundError):
        read_run(tmp_path / "absent.json")


def test_a_resealed_rate_unit_must_match_the_effective_model(tmp_path):
    job = ModelJob("unit", DIAMOND, tmp_path / "unit.json", names="healthy", workers=1)
    result = run_jobs([job])[job.row]
    assert (
        result["healthy"].rate_unit
        == read_run(job.output)["healthy"].rate_unit
        == "Gb/s"
    )
    wire = json.loads(job.output.read_text())
    (question,) = wire["questions"]
    document = question["observation"]["document"]
    document["answers"][0]["rate_unit"] = "Mb/s"
    question["expected"]["answer_sha256"] = fingerprint(document)
    del wire["content_sha256"]
    wire["content_sha256"] = fingerprint(wire)
    job.output.write_text(json.dumps(wire))
    with pytest.raises(
        ValueError, match="Question 'healthy': .*rate_unit must be 'Gb/s'"
    ):
        read_run(job.output)
