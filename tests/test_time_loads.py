"""Link loads of time runs: selection, readings, run records and reuse."""

import json
import sys
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import netlab_model as nm
import pytest
import yaml

from netlab import (
    ModelJob,
    PublicationError,
    TimeSelection,
    check_row,
    compare,
    measure,
    read_plan,
    read_run,
    readings,
    run,
    run_jobs,
    views,
    write_plan,
)
from netlab.jobs import _publish, _run_job, _seal_job
from netlab.results import LoadReading, Quantity
from netlab.run_record import _content_digest
from tests.record_samples import with_wheel_identities

frontend = pytest.importorskip("netlab_sim.frontend")

MODEL = Path(__file__).parent / "data/models/timed_loads.yaml"
AC, CA = ("A-C", "A", "C"), ("A-C", "C", "A")
WIRES = [("A-B", "A", "B"), AC, ("B-D", "B", "D"), ("C-D", "C", "D")]
REPORT = {"metrics": ["time_metrics"], "loss_over_time": "timed"}


@pytest.fixture
def document():
    return yaml.safe_load(MODEL.read_text())


def job_for(path, loads, *, row="row", model=MODEL, **fields):
    selection = TimeSelection(loads=loads)
    return ModelJob(row, model, path, workers=1, time_outputs=selection, **fields)


def published(path, loads, **fields):
    job = job_for(path, loads, **fields)
    return job, _publish(job, _run_job(job)), json.loads(path.read_text())


def test_the_fullest_direction_of_each_interval_needs_no_link_loads(tmp_path):
    path = tmp_path / "plain.run.json"
    run_jobs([ModelJob("row", MODEL, path, workers=1)])
    record = read_run(path)
    # An ordinary run keeps it, and not the loads of the links.
    assert record.time_outputs == TimeSelection(
        delivery=True, recovery=True, fullest=True
    )
    kept = TimeSelection(loads=True, fullest=True)
    live = run(nm.read_model(MODEL), workers=1, time_outputs=kept)
    for saved, whole in zip(
        record["timed"].time_studies[0].runs,
        live["timed"].time_studies[0].runs,
        strict=True,
    ):
        assert saved.loads.status == "not_requested"
        assert saved.fullest == whole.fullest
        end = Fraction(0)
        for row in whole.fullest:
            start, end, reached = *(bound.amount for bound in row.interval), end
            assert start == reached
            loads = [
                (reading.utilization, link)
                for link in whole.loads.directions
                if (reading := whole.loads.at(*link, start)).utilization is not None
            ]
            most = max(share for share, _ in loads)
            tied = [link for share, link in loads if share == most]
            found = row.fullest
            assert (found.share, found.ties) == (most, len(tied) - 1)
            assert found.direction[:2] == min(tied)[:2]
            assert found.load.amount / found.capacity.amount == most
            assert found.load.unit == whole.rate_unit
        assert end == whole.covered[1].amount
    job, _, _ = published(tmp_path / "bare.run.json", True)
    assert cut_run(read_run(job.output)).fullest is None


def cut_run(result, question="timed"):
    """The run with the failure. The study's first run has none."""
    (study,) = result[question].time_studies
    return study.runs[-1]


def gbps(value):
    return Quantity(Fraction(value), "Gb/s")


def reopen(path, record):
    record["content_sha256"] = _content_digest(record)
    path.write_text(json.dumps(record))
    return read_run(path)


def test_live_and_recorded_loads_agree_without_netlab_sim(tmp_path, monkeypatch):
    _, sealed, record = published(tmp_path / "run.json", True)
    live = run(nm.read_model(MODEL), workers=1, time_outputs=TimeSelection(loads=True))
    monkeypatch.setitem(sys.modules, "netlab_sim", None)
    monkeypatch.setitem(sys.modules, "netlab_sim.frontend", None)
    reopened = read_run(tmp_path / "run.json")
    monkeypatch.undo()

    assert record["schema"] == "netlab-run/10"
    assert record["settings"]["time_outputs"]["loads"] is True
    assert "loads" not in record["provenance"]
    assert "size limit" not in record.get("reuse_refusal", "")
    for result in (live, sealed, reopened):
        assert result.time_outputs == TimeSelection(loads=True)
        timed = cut_run(result)
        loads = timed.loads
        assert (loads.status, loads.scope, loads.limit) == (
            "observed",
            ("domain", "net"),
            None,
        )
        # The even split sends 5 each way until A installs its new route at 50 ms.
        for offset, amounts in ((49, (5, 5, 0, 5)), (50, (0, 10, 0, 10))):
            found = [loads.at(*wire, offset) for wire in WIRES]
            assert [item.value for item in found] == list(map(gbps, amounts))
            assert [item.capacity for item in found] == list(map(gbps, (11, 11, 0, 11)))
            assert found[1].utilization == Fraction(amounts[1], 11)
            assert (found[2].utilization, found[2].reason) == (None, "zero_capacity")
            assert not any(item.in_loop for item in found)
            assert loads.at("A-C", "C", "A", offset).value == gbps(0)
        assert loads.at(*AC, Fraction(99, 2)).value == gbps(5)
        assert timed.lost == Quantity(Fraction(250), ("Gb/s", "ms"))
        assert len(loads.directions) == 8 and loads.loop_intervals == ()
        assert loads.directions == cut_run(live).loads.directions
        assert [(p.value, p.capacity) for p in loads.directions[AC]] == [
            (gbps(5), gbps(11)),
            (gbps(10), gbps(11)),
        ]
        first = result["timed"].time_studies[0].runs[0].loads
        assert [first.at(*wire, 0).value for wire in WIRES] == [gbps(5)] * 4


def test_reading_states_why_a_load_is_missing(tmp_path):
    _, sealed, _ = published(tmp_path / "run.json", ("A-C",))
    timed = cut_run(sealed)
    assert list(timed.loads.directions) == [AC, CA]
    # The roster comes first, so an unselected link reads the same at any offset.
    for offset in (-1, 0, 100):
        assert timed.loads.at("A-B", "A", "B", offset) == LoadReading("not_selected")
        assert timed.loads.at("A-C", "A", "D", offset).status == "not_selected"
    for offset in (-1, 100, 10**309, Fraction(10**310, 3)):
        outside = timed.loads.at(*AC, offset)
        assert (outside.status, outside.value) == ("outside_coverage", None)
        assert outside.covered == timed.covered and outside.reason == timed.status
    for offset in (float("nan"), float("inf"), "1", True):
        with pytest.raises(ValueError, match="offset: expected a finite number"):
            timed.loads.at(*AC, offset)

    plain = run(nm.read_model(MODEL), workers=1)
    assert cut_run(plain).loads.at(*AC, 0) == LoadReading("not_requested")
    assert cut_run(plain).loads.directions == {}
    bare = type(timed)(timed._row, timed._owner_model)
    assert bare.loads.status == bare.loads.at(*AC, 0).status == "unknown"


def test_stopped_run_reports_its_boundary(tmp_path, monkeypatch):
    original = frontend.run
    for budget, covered in ((0, 0), (6, 50)):
        monkeypatch.setattr(
            frontend,
            "run",
            lambda *args, budget=budget, **kwargs: original(
                *args, event_budget=budget, **kwargs
            ),
        )
        _, sealed, record = published(tmp_path / f"{budget}.json", ("A-C",))
        assert record["schema"] == "netlab-run/10"
        timed = cut_run(sealed)
        assert (timed.status, timed.covered[1].amount) == ("budget_exceeded", covered)
        outside = timed.loads.at(*AC, covered)
        assert outside.status == "outside_coverage"
        assert (outside.covered, outside.reason) == (timed.covered, "budget_exceeded")
        assert bool(timed.loads.directions[AC]) == bool(covered)
        assert timed.loads.at("A-B", "A", "B", covered).status == "not_selected"


def test_loop_and_fractional_quantum_reach_the_reading(document, tmp_path):
    # B installs its route to D through A at 50 ms. A still splits evenly
    # until 200 ms, so half of what B returns reaches B again.
    document["units"]["resolution"] = 0.5
    document["demands"] = {"d": {"source": "B", "destination": "D", "rate": 9}}
    timers = document.pop("rules")[0]["set"]
    for name, node in document["network"]["nodes"].items():
        node.update(timers, fib_update_time=200 if name == "A" else 50)
    document["questions"]["timed"]["horizon"] = 300
    _, sealed, _ = published(tmp_path / "loop.json", ("A-B",), model=document)
    timed = cut_run(read_run(tmp_path / "loop.json"))
    assert timed.delivery is None
    assert timed.loads.loop_intervals == (
        (Quantity(Fraction(50), "ms"), Quantity(Fraction(200), "ms")),
    )
    back = timed.loads.at("A-B", "A", "B", 100)
    assert (back.value, back.in_loop) == (gbps(Fraction(9, 2)), True)
    assert timed.loads.at("A-B", "B", "A", 100).value == gbps(9)
    assert not timed.loads.at("A-B", "A", "B", 200).in_loop
    assert cut_run(sealed).loads.directions == timed.loads.directions
    (index,) = [
        index
        for index, item in enumerate(sealed["timed"].time_studies[0].runs)
        if item.loads.loop_intervals
    ]
    loads = views.timeline_view(sealed["timed"], 0, index, ("A-B", "A", "B"))["loads"]
    assert loads["value"]["loop_interval_count"] == 1
    (marks,) = loads["series"]["loop_intervals"]
    assert [(mark["exact"], mark["unit"]) for mark in marks] == [
        ("50/1", "ms"),
        ("200/1", "ms"),
    ]


def test_unanswered_selection_stays_in_the_record(tmp_path):
    typo, sealed, record = published(tmp_path / "typo.json", ("A-X",))
    late = job_for(tmp_path / "late.json", ("A-C",), row="late", timeout=0.001)
    broken = job_for(tmp_path / "broken.json", True, row="broken", model={"no": 1})
    batch = run_jobs((late, broken))
    assert sealed["static"].status == "answered"
    assert sealed["timed"].status == "refused"
    assert "'A-X'" in sealed["timed"].reason
    assert batch["late"].status == "timeout" and batch["broken"].status == "refused"
    for job in (typo, late, broken):
        record = json.loads(job.output.read_text())
        assert record["schema"] == "netlab-run/10"
        selection = job.time_outputs.loads
        assert record["settings"]["time_outputs"] == {
            "delivery": False,
            "tables_at": [],
            "loads": True if selection is True else list(selection),
        }
        assert "loads" not in record.get("provenance", {})
        reopened = read_run(job.output)
        assert reopened.time_outputs == job.time_outputs
        assert (
            views.run_view(reopened, detail=True)["settings"]["time_outputs"]["loads"]
            == record["settings"]["time_outputs"]["loads"]
        )
        check_row(job, reopened)
    with pytest.raises(ValueError, match="other settings"):
        check_row(replace(typo, time_outputs=TimeSelection()), read_run(typo.output))

    # The refused question alone withholds the key, whatever else is reusable.
    clean = with_wheel_identities(json.loads(typo.output.read_text()))
    other = replace(typo, output=tmp_path / "clean.json")
    assert _publish(other, deepcopy(clean)).reuse_key is None
    assert "reuse_refusal" not in json.loads(other.output.read_text())


def test_reuse_key_covers_the_selection(tmp_path):
    keys = set()
    for index, loads in enumerate((False, True, ("A-C",))):
        job, _, record = published(tmp_path / f"{index}.json", loads)
        again = replace(job, output=tmp_path / f"{index}-clean.json")
        key = _publish(again, with_wheel_identities(record)).reuse_key
        assert key is not None and read_run(again.output).reuse_key == key
        keys.add(key)
    assert len(keys) == 3


@pytest.mark.parametrize("loads", [["A-C"], {"A-C"}, "A-C", 1, None, (1,)])
def test_selection_checks_only_its_type(loads):
    with pytest.raises(ValueError, match=r"time_outputs\.loads: expected a boolean"):
        TimeSelection(loads=loads)


def test_time_job_refuses_native_output_options(tmp_path):
    job = job_for(tmp_path / "bad.json", False)
    native = frontend.Outputs(loads=True)
    refused = run_jobs([replace(job, time_outputs=native)])["row"]
    assert refused.status == "refused"
    assert refused.issues[0]["requested"]["type"].endswith("Outputs")
    assert read_run(job.output).time_outputs is None


def test_selection_is_a_value_and_names_loads_only_when_set():
    assert dict(TimeSelection()) == {"delivery": False, "tables_at": ()}
    assert len(TimeSelection(loads=True)) == len(dict(TimeSelection(loads=True))) == 3
    assert TimeSelection(loads=("A-C",)) != TimeSelection(loads=("A-B",))
    with pytest.raises(KeyError):
        TimeSelection()["loads"]
    for loads in (True, ("A-C", "A-B")):
        selection = TimeSelection(delivery=True, loads=loads)
        wire = {"delivery": True, "tables_at": [], "loads": loads}
        wire = json.loads(json.dumps(wire))
        assert views.decode_settings({"time_outputs": wire}) == {
            "time_outputs": selection
        }


def limited(monkeypatch, value):
    monkeypatch.setattr(frontend, "_LOAD_SIZE_LIMIT", value)


@pytest.mark.parametrize(("limit", "in_run"), [(1, False), (460, True)])
def test_size_limit_replaces_loads_and_keeps_the_rest(
    tmp_path, monkeypatch, limit, in_run
):
    _, plain, before = published(tmp_path / "plain.json", False)
    limited(monkeypatch, limit)
    job, sealed, record = published(tmp_path / "limited.json", ("A-C",))
    live = run(nm.read_model(MODEL), workers=1, time_outputs=job.time_outputs)
    assert record["schema"] == "netlab-run/10"
    assert record["settings"]["time_outputs"]["loads"] == ["A-C"]
    assert record["reuse_key"] is None
    assert "load series exceeded their size limit" in record["reuse_refusal"]
    (timed,) = [item for item in record["questions"] if item["name"] == "timed"]
    (same,) = [item for item in before["questions"] if item["name"] == "timed"]
    assert timed["observation"] == same["observation"]
    found = record["provenance"]["loads"]
    assert set(found) == {"questions"}
    diagnostic = found["questions"]["timed"]
    assert diagnostic["answer_sha256"] == timed["expected"]["answer_sha256"]
    assert ("case" in diagnostic["context"]) == in_run
    for result in (live, sealed, read_run(job.output)):
        assert result.time_outputs == job.time_outputs
        reading = cut_run(result).loads
        assert reading.status == reading.at(*AC, 0).status == "size_limit"
        assert (reading.limit.reason, reading.limit.value) == ("size_limit", limit)
        assert (reading.limit.name, reading.limit.unit) == ("load_size", "bytes")
        assert reading.limit.context["question"] == "timed"
        assert reading.limit.advice and reading.directions == {}
        assert reading.limit == cut_run(live).loads.limit
        assert cut_run(result).lost == cut_run(plain).lost
    check_row(job, sealed)
    report = {**REPORT, "time_outputs": job.time_outputs}
    with pytest.raises(ValueError, match="'timed' has no loads: they exceeded"):
        measure(replace_metrics(sealed), report=report)


def replace_metrics(result):
    """Declare the versions a report asks for, without another run."""
    result._record["provenance"]["metrics"] = readings(REPORT)["metrics"]
    return result


def test_size_limit_names_the_task_and_its_wire(document, tmp_path, monkeypatch):
    # Both wires of a group link have the address `in`, so the task gives its ends.
    link = {"capacity": 11, "metric": 1}
    document["network"] = {
        "nodes": {"A": {}, "S": {"count": 2}, "D": {}},
        "links": {
            "in": {"ends": ["A", "S"], **link},
            "out": {"ends": ["S", "D"], **link},
        },
    }
    document["domains"]["net"]["drain"] = {"hard": "exclude"}
    del document["failures"]
    document["maintenance"] = {
        "swap": {
            "select": {"links": "in"},
            "duration": 60,
            "phases": [{"drain": "hard"}],
        }
    }
    document["questions"] = {
        "timed": {
            "type": "loss_over_time",
            "demands": "d",
            "horizon": 60,
            "maintenance": {"swap": {"any": 1}},
        }
    }
    limited(monkeypatch, 700)
    job, sealed, _ = published(tmp_path / "task.json", ("in",), model=document)
    for result in (sealed, read_run(job.output)):
        run = result["timed"].time_studies[0].runs[0]
        task = run.loads.limit.context["task"]
        assert (
            task
            == run.task
            == ("swap", "links", {"link": "in", "ends": task[2]["ends"]})
        )
        assert task[2]["ends"] == ("A", "S[1]")


def test_one_limited_question_does_not_affect_another(document, tmp_path, monkeypatch):
    document["questions"]["whole"] = document["questions"]["timed"] | {
        "failures": ["cut", "other"]
    }
    document["failures"]["other"] = {"links": "A-C"}
    limited(monkeypatch, 700)
    job, sealed, record = published(tmp_path / "mixed.json", ("A-C",), model=document)
    assert record["schema"] == "netlab-run/10"
    assert record["settings"]["time_outputs"]["loads"] == ["A-C"]
    assert set(record["provenance"]["loads"]["questions"]) == {"whole"}
    assert "exceeded" not in record.get("reuse_refusal", "")
    forms = {
        item["name"]: item["observation"]["document"]["schema"]
        for item in record["questions"]
    }
    assert forms == {
        "static": "netlab-answers/10",
        "timed": "netlab-answers/10",
        "whole": "netlab-answers/10",
    }
    reopened = read_run(job.output)
    assert cut_run(reopened).loads.at(*AC, 50).value == gbps(10)
    assert reopened["whole"].time_studies[0].runs[0].loads.status == "size_limit"
    assert reopened.provenance["loads"]["questions"]["whole"]["name"] == "load_size"


def series(record):
    (question,) = [q for q in record["questions"] if q["name"] == "timed"]
    return question["observation"]["document"]["answers"][0]["result"]["studies"][0]


def seal_answer(record):
    """Give a changed answer the digest its question expects."""
    from netlab.artifacts import fingerprint

    for question in record["questions"]:
        if question["name"] == "timed":
            document = question["observation"]["document"]
            question["expected"]["answer_sha256"] = fingerprint(document)


def drop_link(record):
    study = series(record)
    del study["scopes"][0]["directions"][2:]
    for row in study["runs"]:
        loads = row["loads"][0]
        del loads["directions"][2:]
        # Loss rows name directions by position.
        loads["loss"] = [
            loss for loss in loads["loss"] if loss.get("out", loss.get("in", 0)) < 2
        ]


CHANGES = {
    "wrong version": (
        lambda r: r.update(schema="netlab-run/7"),
        r"netlab-run/10 record, got 'netlab-run/7'. Rerun",
    ),
    "missing loss": (
        lambda r: series(r)["runs"][0]["loads"][0].pop("loss"),
        "loss",
    ),
    "smaller selection": (
        lambda r: r["settings"]["time_outputs"].update(loads=["A-C"]),
        "does not hold the selected link directions",
    ),
    "no selection": (
        lambda r: r["settings"]["time_outputs"].pop("loads"),
        "does not match the selected loads",
    ),
    "written off": (
        lambda r: r["settings"]["time_outputs"].update(loads=False),
        "must be true or an array",
    ),
    "unknown link": (
        lambda r: r["settings"]["time_outputs"].update(loads=["A-X"]),
        "no wire has the link address 'A-X'",
    ),
    "empty selection": (
        lambda r: r["settings"]["time_outputs"].update(loads=[]),
        "list at least one link address",
    ),
    "smaller roster": (drop_link, "does not hold the selected link directions"),
    "swapped side": (
        lambda r: series(r)["scopes"][0]["directions"][0].update({"to": "C"}),
        "does not hold the selected link directions",
    ),
    "array length": (
        lambda r: series(r)["runs"][0]["loads"][0]["directions"].pop(),
        "directions",
    ),
    "gap": (
        lambda r: series(r)["runs"][1]["loads"][0]["directions"][0]["intervals"].pop(),
        "intervals",
    ),
    "unit": (
        lambda r: series(r)["runs"][0]["run"].update(rate_unit="Mb/s"),
        "rate_unit",
    ),
    "unread diagnostic": (
        lambda r: r["provenance"].update(loads={"selection": True, "questions": {}}),
        "must give only nonempty questions",
    ),
    "diagnostic beside series": (
        lambda r: r["provenance"].update(loads={"questions": {"timed": {}}}),
        "gives a size limit beside load series",
    ),
    "empty diagnostic beside series": (
        lambda r: r["provenance"].update(loads={"questions": {"timed": None}}),
        "gives a size limit beside load series",
    ),
    "diagnostic for a static question": (
        lambda r: r["provenance"].update(loads={"questions": {"static": {}}}),
        "names a question without a time answer",
    ),
}


@pytest.fixture(scope="module")
def complete(tmp_path_factory):
    path = tmp_path_factory.mktemp("loads") / "run.json"
    return published(path, True)[2]


@pytest.mark.parametrize("name", CHANGES)
def test_changed_load_evidence_is_refused(complete, tmp_path, name):
    change, message = CHANGES[name]
    record = deepcopy(complete)
    record["reuse_key"] = None
    change(record)
    seal_answer(record)
    with pytest.raises(ValueError, match=message):
        reopen(tmp_path / "changed.json", record)


LIMIT_CHANGES = {
    "missing diagnostic": (
        lambda r: r["provenance"].pop("loads"),
        "does not match the selected loads",
    ),
    "limit lost": (
        lambda r: r["provenance"]["loads"]["questions"].clear(),
        "must give only nonempty questions",
    ),
    "reuse allowed": (lambda r: r.pop("reuse_refusal"), "requires reuse_refusal"),
    "another reason": (
        lambda r: r["provenance"]["loads"]["questions"]["timed"].update(reason="x"),
        "provenance.loads.questions",
    ),
    "another answer": (
        lambda r: r["provenance"]["loads"]["questions"]["timed"].update(
            answer_sha256="sha256:" + "0" * 64
        ),
        "belongs to another answer",
    ),
    "another run": (
        lambda r: r["provenance"]["loads"]["questions"]["timed"]["context"].update(
            case=9
        ),
        "names neither this question nor one of its runs",
    ),
    "stored advice": (
        lambda r: r["provenance"]["loads"]["questions"]["timed"].update(
            advice="List fewer links in loads"
        ),
        r"provenance\.loads\.questions\['timed'\]",
    ),
    "empty diagnostic": (
        lambda r: r["provenance"]["loads"]["questions"].update(timed=None),
        r"provenance\.loads\.questions\['timed'\]",
    ),
    "bad value": (
        lambda r: r["provenance"]["loads"]["questions"]["timed"].update(value="1"),
        "load size limit value",
    ),
    "unknown link": (
        lambda r: r["settings"]["time_outputs"].update(loads=["A-X"]),
        "no wire has the link address 'A-X'",
    ),
    "no selection": (
        lambda r: r["settings"]["time_outputs"].pop("loads"),
        "requires settings.time_outputs.loads",
    ),
}


@pytest.fixture(scope="module")
def overflowed(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(frontend, "_LOAD_SIZE_LIMIT", 460)
        path = tmp_path_factory.mktemp("limit") / "run.json"
        return published(path, ("A-C",))[2]


@pytest.mark.parametrize("name", LIMIT_CHANGES)
def test_changed_size_limit_is_refused(overflowed, tmp_path, name):
    change, message = LIMIT_CHANGES[name]
    record = deepcopy(overflowed)
    change(record)
    with pytest.raises(ValueError, match=message):
        reopen(tmp_path / "changed.json", record)


def test_unpublishable_series_leave_no_file(tmp_path):
    job = job_for(tmp_path / "run.json", True)
    record = _run_job(job)
    _seal_job(job, record)
    drop_link(record)
    seal_answer(record)
    with pytest.raises(PublicationError, match="selected link directions"):
        _publish(job, record)
    assert not job.output.exists()


def test_a_larger_roster_answers_a_smaller_request(tmp_path):
    def stored(name, loads):
        selected = {**REPORT, "time_outputs": TimeSelection(loads=loads)}
        path = tmp_path / name
        job = ModelJob(name, MODEL, path, workers=1, **readings(selected))
        return job, _publish(job, _run_job(job))

    def asks(loads):
        return {**REPORT, "time_outputs": TimeSelection(loads=loads)}

    job, whole = stored("whole", True)
    _, listed = stored("listed", ("A-B", "A-C", "B-D", "C-D"))
    _, one = stored("one", ("A-C",))
    _, none = stored("none", False)
    for held, loads in (
        (whole, ("A-C",)),
        (whole, True),
        (listed, True),
        (listed, ("C-D", "A-B")),
        (one, ("A-C",)),
        (one, False),
    ):
        assert measure(held, report=asks(loads))["time_metrics"]["value"]
    for held, loads in ((one, True), (one, ("A-B",)), (none, ("A-C",)), (none, True)):
        with pytest.raises(ValueError, match="not run with the report's readings"):
            measure(held, report=asks(loads))
    with pytest.raises(ValueError, match="no wire has the link address 'A-X'"):
        measure(whole, report=asks(("A-X",)))
    # An exact check of a record's origin still needs the same selection.
    check_row(job, whole)
    with pytest.raises(ValueError, match="other settings"):
        check_row(replace(job, time_outputs=TimeSelection(loads=("A-C",))), whole)


def test_live_run_answers_a_request_by_its_directions(monkeypatch):
    model = nm.read_model(MODEL)

    def live(loads):
        return run(model, workers=1, time_outputs=TimeSelection(loads=loads))

    def read(held, loads):
        return measure(
            held, report={**REPORT, "time_outputs": TimeSelection(loads=loads)}
        )

    whole, one, none = live(True), live(("A-C",)), live(False)
    limited(monkeypatch, 1)
    short = live(("A-C",))
    expected = measure(none, report=REPORT)
    assert expected["time_metrics"]["value"]["worst_loss"].amount == 250
    for held in (whole, one, none, short):
        assert measure(held, report=REPORT) == read(held, False) == expected
    for held, loads in ((whole, True), (whole, ("A-C",)), (one, ("A-C",))):
        assert read(held, loads) == expected
    for held, loads in ((one, True), (one, ("A-B",)), (none, ("A-C",))):
        with pytest.raises(ValueError, match="not run with the report's readings"):
            read(held, loads)
    with pytest.raises(ValueError, match="no wire has the link address 'A-X'"):
        read(whole, ("A-X",))
    with pytest.raises(ValueError, match="'timed' has no loads: they exceeded"):
        read(short, ("A-C",))


@pytest.mark.timeout(120)
def test_plan_keeps_the_selection(tmp_path, monkeypatch):
    selection = TimeSelection(delivery=True, loads=("C-D", "A-C"))
    report = {
        **REPORT,
        "axis": "design",
        "baseline": "first",
        "time_outputs": selection,
    }
    jobs = [
        ModelJob(
            row,
            MODEL,
            tmp_path / f"{row}.json",
            coordinates={"design": row},
            workers=1,
            **readings(report),
        )
        for row in ("first", "second")
    ]
    batch = run_jobs(jobs, report=report)
    path = tmp_path / "study.json"
    digest = write_plan(path, batch.study)
    plan = read_plan(path, inputs=(MODEL,), expected_sha256=digest)
    assert plan.report["time_outputs"] == plan.rows[0].time_outputs == selection
    assert set(compare(plan, batch)["rows"]) == {"first", "second"}
    limited(monkeypatch, 1)
    short = {job.row: _publish(job, _run_job(job)) for job in jobs}
    check_row(jobs[0], short["first"])
    with pytest.raises(ValueError, match="'timed' has no loads: they exceeded"):
        compare(jobs, short, report=report)


def test_timeline_describes_loads_and_reads_one_direction(tmp_path):
    job, _, _ = published(tmp_path / "run.json", ("A-C", "B-D"))
    outcome = read_run(job.output)["timed"]
    view = views.timeline_view(outcome, 0, 1)
    assert view["loads"] == {
        "status": "observed",
        "value": {
            "scope": {"kind": "domain", "address": "net"},
            "load_basis": "traffic",
            "rate_unit": "Gb/s",
            "time_unit": "ms",
            "direction_count": 4,
            "interval_count": 5,
            "loop_interval_count": 0,
        },
        "loss": {
            "status": "observed",
            "value": [
                {
                    "side": "out",
                    "place": ["B-D", "B", "D"],
                    "text": "out B-D from B to D",
                    "volume": "250 Mb",
                    "cause": "down",
                    "priority": 0,
                }
            ],
            "volume": "250 Mb",
            "rest": {"count": 0, "volume": "0 Mb"},
            "complete": True,
        },
    }

    def amount(value, unit):
        return views.json_value(Quantity(Fraction(value), unit))

    def row(start, end, value, share):
        return {
            "interval": [amount(start, "ms"), amount(end, "ms")],
            "value": amount(value, "Gb/s"),
            "capacity": amount(11, "Gb/s"),
            "utilization": {
                "status": "observed",
                "value": views.json_value(share),
                "basis": "in_force",
            },
        }

    chosen = views.timeline_view(outcome, 0, 1, list(AC))
    series = chosen["loads"].pop("series")
    assert chosen == view
    assert series == {
        "direction": list(AC),
        "status": "observed",
        "value": [
            row(0, 50, 5, Fraction(5, 11)),
            row(50, 100, 10, Fraction(10, 11)),
        ],
        "loop_intervals": [],
        "loss": [],
    }
    failed = views.timeline_view(outcome, 0, 1, ("B-D", "B", "D"))["loads"]["series"]
    assert failed["loss"] == [
        {
            "interval": [amount(0, "ms"), amount(50, "ms")],
            "value": amount(5, "Gb/s"),
            "causes": ["out down"],
        }
    ]
    (down,) = failed["value"]
    assert down["value"] == down["capacity"] == amount(0, "Gb/s")
    assert down["utilization"] == {
        "status": "unavailable",
        "value": None,
        "reason": "zero_capacity",
        "state": "Not applicable",
        "message": "Utilization is undefined at zero open capacity.",
        "basis": "in_force",
    }
    listed = views.timeline_view(outcome, 0, 1, list_directions=True)
    assert listed["loads"].pop("directions") == [
        ["A-C", "A", "C"],
        ["A-C", "C", "A"],
        ["B-D", "B", "D"],
        ["B-D", "D", "B"],
    ]
    assert listed == view
    with pytest.raises(ValueError, match="list_directions must be a boolean"):
        views.timeline_view(outcome, 0, 1, None, 1)
    absent = views.timeline_view(outcome, 0, 1, ("A-B", "A", "B"))
    assert absent["loads"]["series"] == {
        "direction": ["A-B", "A", "B"],
        "status": "not_selected",
        "value": None,
        "reason": "not_selected",
        "state": "Not recorded",
        "message": "This direction is outside the recorded load scope.",
    }
    for direction in ("A-C", ("A-C",), ("A-C", "A", None), {"link": "A-C"}):
        with pytest.raises(ValueError, match="needs link, from and to addresses"):
            views.timeline_view(outcome, 0, 1, direction)


def test_timeline_gives_the_reason_for_missing_loads(tmp_path, monkeypatch):
    _, plain, _ = published(tmp_path / "plain.json", False)
    assert views.timeline_view(plain["timed"], 0, 1)["loads"] == {
        "status": "not_requested",
        "value": None,
        "reason": "not_requested",
        "state": "Not recorded",
        "message": "Link loads were not requested for this run.",
        "loss": {"status": "not_requested", "value": None},
    }
    limited(monkeypatch, 460)
    _, short, record = published(tmp_path / "short.json", ("A-C",))
    loads = views.timeline_view(short["timed"], 0, 1, AC)["loads"]
    assert loads["series"] == {
        "direction": list(AC),
        "status": "size_limit",
        "value": None,
        "reason": "size_limit",
        "state": "Not recorded",
        "message": "Link loads exceeded the recording size limit.",
    }
    expected = record["provenance"]["loads"]["questions"]["timed"]
    del expected["answer_sha256"]
    assert "advice" not in expected
    assert loads["limit"] == {**expected, "advice": "List fewer links in loads"}
    assert loads["loss"] == {"status": "size_limit", "value": None}
    # Other readings of the run stay in the same view.
    assert views.timeline_view(short["timed"], 0, 1)["lost"]["exact"] == "250/1"


def test_timeline_refuses_a_series_beyond_its_size_limit(tmp_path, monkeypatch):
    job, _, _ = published(tmp_path / "run.json", ("A-C",))
    outcome = read_run(job.output)["timed"]
    whole = views._encoded_size(views.timeline_view(outcome, 0, 1), 2**40)
    monkeypatch.setattr(views, "_TIMELINE_BYTES", whole)
    assert views.timeline_view(outcome, 0, 1)["loads"]["status"] == "observed"
    with pytest.raises(
        ValueError, match=rf"\({whole} encoded bytes\).*keeps all of it"
    ):
        views.timeline_view(outcome, 0, 1, AC)
    assert cut_run(read_run(job.output)).loads.directions[AC]
