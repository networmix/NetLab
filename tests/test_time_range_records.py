"""Published time records agree when runs travel between solver processes."""

import json
from dataclasses import replace
from pathlib import Path

import netlab_model as nm
import pytest
import yaml

from netlab import ModelJob, TimeSelection, _time_ranges, read_run, run_jobs
from netlab._time_ranges import _Probe, _probe_time, _time_range
from netlab.jobs import _timed
from netlab.machine import Limits
from netlab.tasks import TaskQueue

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "tests/data/models"
EXAMPLES = [
    pytest.param(path, id=path.stem)
    for folder in (MODELS, ROOT / "docs/examples")
    for path in sorted(folder.rglob("*.yaml"))
    if "loss_over_time" in path.read_text()
]


def probe_one(job, attempt, serial_workers):
    return _probe_time(job, attempt, serial_workers, sample_runs=1)


@pytest.fixture
def force_time_ranges(monkeypatch):
    probes, transferred = [], []
    submit = TaskQueue.submit

    def split(probe, places):
        assert places >= 2
        if probe.count == 2:
            return ((1, 2),)
        return (1, 2), (2, probe.count)

    def track(queue, function, *args, **kwargs):
        if function is not _timed:
            return submit(queue, function, *args, **kwargs)
        if args[0] is probe_one:
            future = submit(queue, function, *args, **kwargs)
            probes.append(future)
            return future
        if args[0] is _time_range:
            job, attempt, source, count, bounds = args[1]
            if count == 2:
                # The ordinary scheduler keeps a sole continuation in the first
                # worker. Send it through a second process for this boundary case.
                probe = probes[-1].result()[1]
                queue = helper
                args = (
                    _time_range,
                    (job, attempt, probe.source_bytes, count, bounds),
                    *args[2:],
                )
                transferred.append(bounds)
            elif source is not None:
                transferred.append(bounds)
        return submit(queue, function, *args, **kwargs)

    monkeypatch.setattr(_time_ranges, "_probe_time", probe_one)
    monkeypatch.setattr(_Probe, "remaining", split)
    with TaskQueue() as helper:
        monkeypatch.setattr(TaskQueue, "submit", track)
        yield probes, transferred


def published_record(path):
    read_run(path)  # Check the on-disk seal before removing timing fields.
    record = json.loads(path.read_text())
    del record["content_sha256"], record["duration"]
    for question in record["questions"]:
        question.pop("duration", None)
    return record


def compare_time_records(
    source, name, request, tmp_path, force, *, expected, transfers=None
):
    probes, transferred = force
    probes.clear()
    transferred.clear()
    job = ModelJob(
        "timed",
        source,
        tmp_path / "ranged.run.json",
        names=name,
        workers=1,
        time_outputs=TimeSelection(
            loads=True, delivery=True, recovery=True, fullest=True, tables_at=(0,)
        ),
    )
    ordinary = replace(job, output=tmp_path / "ordinary.run.json")
    serial = run_jobs((ordinary,), processes=1)["timed"]
    assert serial.status == "completed", serial.issues
    assert serial[name].status in ("answered", "refused")
    if expected is not None:
        assert serial[name].status == expected, serial[name].issues
    ranged = run_jobs((job,), processes=Limits(2, 2, 2))["timed"]
    assert ranged.status == serial.status, ranged.issues
    assert published_record(job.output) == published_record(ordinary.output)
    (probe,) = probes
    count = sum(len(study.time_runs) for study in request.studies)
    result = probe.result()[1]
    if transfers is None:
        transfers = count >= 2 and serial[name].status == "answered"
    if transfers:
        assert isinstance(result, _Probe) and not result.first.runs.refused
        assert transferred == [(1, 2) if count == 2 else (2, count)]
    else:
        assert not transferred


@pytest.mark.parametrize("source", EXAMPLES)
def test_timed_example_records_match_with_run_ranges(
    source, tmp_path, force_time_ranges
):
    pytest.importorskip("netlab_sim")
    model = nm.read_model(source)
    names = [
        name
        for row, name in enumerate(model.questions.addresses)
        if model.questions.value("type", row) == "loss_over_time"
    ]
    assert names
    for i, name in enumerate(names):
        directory = tmp_path / str(i)
        directory.mkdir()
        compare_time_records(
            source,
            name,
            nm.ask(model, name),
            directory,
            force_time_ranges,
            expected="refused" if source.stem == "diamond_repair" else "answered",
        )


@pytest.mark.parametrize(
    ("example", "name", "kind"),
    [
        ("release", "timed", "campaign"),
        ("gated_upgrade", "timed", "maintenance"),
        ("timed_outage", "timed", "random-profile"),
        ("drawn_time", "timed", "grouped-combine"),
        ("drawn_time", "timed", "pooled-combine"),
        ("diamond_repair", "q", "runtime-refusal"),
    ],
)
def test_timed_record_ranges_cover_more_run_types(
    example, name, kind, tmp_path, force_time_ranges
):
    pytest.importorskip("netlab_sim")
    doc = yaml.safe_load((MODELS / f"{example}.yaml").read_text())
    timed = doc["questions"][name]
    if kind == "random-profile":
        del timed["outages"]
        timed.update(random_failures={"links": "wire"}, iterations=1, seed=3)
        clock = {"mean": 1, "distribution": "constant"}
        doc["network"]["links"]["wire"].update(
            time_to_failure=clock, time_to_repair=clock.copy()
        )
        doc["demands"]["gold"]["scale"] = {"values": [1, 2], "every": 2}
    elif kind == "grouped-combine":
        for node in ("B", "C"):
            doc["network"]["nodes"][node]["attrs"] = {"site": node}
        doc["demands"]["gold"].update(
            destination={"nodes": ["B", "C"], "group_by": "attrs.site"},
            mode="combine",
        )
    elif kind == "pooled-combine":
        doc["demands"]["gold"].update(destination=["B", "C"], mode="combine")
    elif kind == "runtime-refusal":
        del timed["outages"]
        timed["failures"] = "one"
    else:
        doc["failures"]["initial"] = {"links": "**", "any": 1}
        timed["failures"] = "initial"
    source = tmp_path / f"{example}.yaml"
    source.write_text(yaml.safe_dump(doc))
    request = nm.ask(nm.read_model(source), name)
    assert sum(len(study.time_runs) for study in request.studies) >= 2
    compare_time_records(
        source,
        name,
        request,
        tmp_path,
        force_time_ranges,
        expected="refused"
        if kind in ("pooled-combine", "runtime-refusal")
        else "answered",
        transfers=kind != "pooled-combine",
    )
