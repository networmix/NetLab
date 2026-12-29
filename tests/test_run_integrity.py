"""An ordinary run checks each answer once, and the strict one writes the same record."""

import json
from dataclasses import replace
from pathlib import Path

import netlab_model as nm
import ngraph.frontend
import numpy as np
import pytest
import yaml
from netlab_model import _answers_schema

import netlab
import netlab.jobs as jobs
from netlab import read_run
from netlab.artifacts import fingerprint
from netlab.cli import main
from netlab.jobs import ModelJob, _SealedJob
from tests.test_run_model import DIAMOND

ROOT = Path(__file__).parents[1]
MODELS = sorted(
    path
    for folder in ("tests/data/models", "docs/examples", "netlab_ui/examples")
    for path in (ROOT / folder).rglob("*.yaml")
    if ".recipe." not in path.name
)


@pytest.fixture(autouse=True)
def ordinary(monkeypatch):
    monkeypatch.delenv("NETLAB_CHECK_EVERY_BUILD", raising=False)


def example_model(path, folder):
    """The model of a file, or that of the first row of a study."""
    if {"study", "recipe"} & yaml.safe_load(path.read_text()).keys():
        main(["build", str(path), "--output-dir", str(folder)])
        return read_run(min(folder.glob("*.run.json"))).model
    return nm.read_model(path)


def _seal(tmp_path, name, *questions):
    job = ModelJob(name, DIAMOND, tmp_path / f"{name}.json", names=questions, workers=1)
    sealed = jobs._solve_and_seal(job, jobs._run_job, None, None, None, None)
    assert isinstance(sealed, _SealedJob), sealed
    return job, sealed


def _without_times(value):
    if isinstance(value, dict):
        return {
            key: _without_times(item)
            for key, item in value.items()
            if key not in ("duration", "content_sha256", "row", "created_at")
        }
    return (
        [_without_times(item) for item in value] if isinstance(value, list) else value
    )


def test_a_run_writes_the_record_of_the_strict_way(tmp_path, monkeypatch):
    _, plain = _seal(tmp_path, "plain")
    monkeypatch.setenv("NETLAB_CHECK_EVERY_BUILD", "1")
    _, strict = _seal(tmp_path, "strict")
    assert _without_times(plain.record) == _without_times(strict.record)


def test_a_run_checks_each_answer_once_and_keeps_its_model(tmp_path, monkeypatch):
    calls = []
    for name in ("build_answers", "build_model"):
        used = getattr(nm, name)
        monkeypatch.setattr(
            nm,
            name,
            lambda *a, used=used, name=name, **k: calls.append(name) or used(*a, **k),
        )
    _, sealed = _seal(tmp_path, "plain")
    ordinary = list(calls)
    assert ordinary.count("build_answers") == len(sealed.record["questions"])
    calls.clear()
    monkeypatch.setenv("NETLAB_CHECK_EVERY_BUILD", "1")
    _seal(tmp_path, "strict")
    assert calls.count("build_answers") == ordinary.count("build_answers")
    assert calls.count("build_model") == ordinary.count("build_model") + 1


@pytest.mark.parametrize("field", ["offered", "delivered"])
def test_a_wrong_number_of_the_solver_stops_the_question(tmp_path, monkeypatch, field):
    solve = ngraph.frontend.run

    def wrong(*args, **kwargs):
        result = solve(*args, **kwargs)
        study = result.studies[0]
        amounts = np.array(getattr(study, field))
        amounts.flat[0] += 1
        return replace(result, studies=(replace(study, **{field: amounts}),))

    monkeypatch.setattr(ngraph.frontend, "run", wrong)
    _, sealed = _seal(tmp_path, "wrong", "healthy")
    assert sealed.record["status"] == "failed", sealed.record
    assert not sealed.record.get("questions")


def _readings(question):
    (answer,) = question["observation"]["document"]["answers"]
    return answer["result"]["studies"][0]["cases"][0]["readings"]


def _changed(tmp_path, change, model=DIAMOND, question="healthy", **settings):
    """Change the record of a job between its answers and its seal."""

    def solve(job, **given):
        record = jobs._run_job(job, **given)
        change(record)
        return record

    job = ModelJob(
        "late",
        model,
        tmp_path / "late.json",
        names=(question,),
        workers=1,
        **settings,
    )
    return job, jobs._solve_and_seal(job, solve, None, None, None, None)


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(
            lambda q: _readings(q)["demand.delivered_units"].update(values=[9]),
            id="answer",
        ),
        pytest.param(lambda q: q["observation"].update(kind="max_flow"), id="kind"),
    ],
)
def test_a_mistake_after_the_answers_are_written_is_not_sealed(tmp_path, change):
    job, sealed = _changed(tmp_path, lambda record: change(record["questions"][0]))
    assert isinstance(sealed, jobs._InvalidPublication), sealed
    assert not job.output.exists()


def test_a_mistake_while_a_time_answer_is_put_together_is_not_sealed(
    tmp_path, monkeypatch
):
    put_together = jobs._time_answer

    def wrong(answer, document):
        run = document["answers"][0]["result"]["studies"][0]["runs"][0]["run"]
        run["time_unit"] = "ms"
        return put_together(answer, document)

    monkeypatch.setattr(jobs, "_time_answer", wrong)
    model = ROOT / "tests/data/models/timed_outage.yaml"
    _, sealed = _changed(tmp_path, lambda record: None, model, "timed")
    assert isinstance(sealed, _SealedJob), sealed
    (question,) = sealed.record["questions"]
    assert question["status"] == "refused"
    assert "time_unit" in question["issues"][0]["message"]


def test_the_digest_is_of_the_answer_that_is_sealed(tmp_path):
    def remeasure(record):
        (answer,) = record["questions"][0]["observation"]["document"]["answers"]
        # A sum that only the engine knows, which nothing else in the answer repeats.
        answer["units_report"]["augmented_cost_sum"] += 1

    model = ROOT / "tests/data/models/failover.yaml"
    job, sealed = _changed(tmp_path, remeasure, model, "margin_two")
    assert isinstance(sealed, _SealedJob), sealed
    (question,) = sealed.record["questions"]
    document = question["observation"]["document"]
    assert question["expected"]["answer_sha256"] == fingerprint(document)
    jobs._publish(job, sealed)
    assert read_run(job.output)["margin_two"].status == "answered"


def test_an_equipment_total_is_that_of_the_model(tmp_path):
    def wrong(record):
        record["provenance"]["equipment_totals"]["capex"] = "187"

    job, sealed = _changed(tmp_path, wrong, price_equipment=True)
    assert isinstance(sealed, jobs._InvalidPublication), sealed
    assert "equipment_totals does not match the model" in str(sealed)

    job, sealed = _changed(tmp_path, lambda record: None, price_equipment=True)
    jobs._publish(job, sealed)
    record = json.loads(job.output.read_text())
    wrong(record)
    del record["content_sha256"]
    record["content_sha256"] = fingerprint(record)
    job.output.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="equipment_totals does not match the model"):
        read_run(job.output)


@pytest.mark.parametrize("path", MODELS, ids=lambda path: str(path.relative_to(ROOT)))
def test_the_recorded_text_of_an_example_gives_the_same_model(path, tmp_path):
    model = example_model(path, tmp_path)
    text = nm.write_model(model, compact=True)
    again = nm.build_model(nm.read_document(text.encode(), name="record"))
    assert nm.view_digest(again) == nm.view_digest(model)
    assert nm.write_model(again, compact=True) == text


def test_a_direct_run_checks_a_time_answer_before_it_returns(monkeypatch):
    model = nm.read_model(ROOT / "tests/data/models/timed_outage.yaml")
    checked = []
    used = _answers_schema.check_answers
    monkeypatch.setattr(
        _answers_schema,
        "check_answers",
        lambda *a, **k: checked.append(a[0]) or used(*a, **k),
    )
    run = netlab.run(model)
    assert len(checked) == sum(q.type == "loss_over_time" for q in run.values()) > 0
    for question in run.values():
        assert question.time_studies or question.static_studies
    assert len(checked) == sum(q.type == "loss_over_time" for q in run.values())

    def wrong(document, *args, **kwargs):
        run = document["answers"][0]["result"]["studies"][0]["runs"][0]
        run["loss"][0]["volume"] = -1
        return used(document, *args, **kwargs)

    monkeypatch.setattr(_answers_schema, "check_answers", wrong)
    run = netlab.run(model)
    assert [q.status for q in run.values() if q.type == "loss_over_time"] == ["refused"]


def test_a_published_row_opens_with_the_full_check(tmp_path):
    job, sealed = _seal(tmp_path, "row", "healthy")
    row = jobs._publish(job, sealed)
    assert row.status == "completed"
    assert read_run(job.output)["healthy"].cases[0].delivered["d"].amount == 10
    record = json.loads(job.output.read_text())
    assert record["content_sha256"] == sealed.record["content_sha256"]
