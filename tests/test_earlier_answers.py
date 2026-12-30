"""Answer reuse compares the effective model and both producer stages."""

import json
from concurrent.futures import Future
from copy import deepcopy
from pathlib import Path

import pytest
import yaml

import netlab._reuse as reuse
import netlab.jobs as jobs
from netlab import StaticSelection, TimeSelection, read_run
from netlab.jobs import ModelJob, run_jobs
from tests.record_samples import with_wheel_identities
from tests.test_run_model import DIAMOND

MODELS = Path(__file__).parent / "data/models"
TIMED = MODELS / "timed_loads.yaml"


def priced(source=DIAMOND, **facts):
    model = yaml.safe_load(source.read_text())
    model["components"] = {"Box": {"capex": 5, "power": 3, "power_max": 4, **facts}}
    for node, value in model["network"]["nodes"].items():
        model["network"]["nodes"][node] = {
            **(value or {}),
            "hardware": {"component": "Box"},
        }
    return model


def unchanged_model(model):
    return model


@pytest.fixture
def solve(tmp_path, monkeypatch):
    """Publish a row, with the package identities of an installed wheel, and say if it was solved."""
    solved = []
    questions = jobs._run_questions
    monkeypatch.setattr(
        jobs, "_run_questions", lambda *a, **k: solved.append(1) or questions(*a, **k)
    )
    packages = reuse.run_packages

    def installed(**stage):
        record = {"provenance": {"packages": packages(**stage)}}
        return with_wheel_identities(record)["provenance"]["packages"]

    monkeypatch.setattr(reuse, "run_packages", installed)
    monkeypatch.setattr(jobs, "run_packages", installed)

    def row(name, model, previous=None, *, row_name="row", **settings):
        solved.clear()
        job = ModelJob(
            row_name,
            model,
            tmp_path / f"{name}.json",
            workers=1,
            timeout=60,
            **settings,
        )
        record = jobs._run_job(
            job, previous=None if previous is None else jobs._EarlierRun(previous)
        )
        jobs._publish(job, record)
        return job.output, bool(solved)

    return row


def answers(path):
    record = json.loads(path.read_text())
    return [
        (question["name"], question["expected"], question["observation"])
        for question in record["questions"]
    ]


def test_a_new_price_keeps_the_answers_and_changes_the_cost(solve):
    first, solved = solve("first", priced(), names=("cut",), price_equipment=True)
    assert solved
    model = priced(capex=9, power=1)
    second, solved = solve("second", model, first, names=("cut",), price_equipment=True)
    assert not solved
    record = json.loads(second.read_text())
    nodes = len(model["network"]["nodes"])
    assert record["provenance"]["equipment_totals"] == {
        "capex": str(9 * nodes),
        "power": str(nodes),
    }
    assert (
        record["provenance"]["answers_from"]
        == json.loads(first.read_text())["content_sha256"]
    )
    again, solved = solve("again", model, names=("cut",), price_equipment=True)
    assert solved and answers(again) == answers(second)
    assert read_run(second)["cut"].status == "answered"
    # An answer can be taken from a record that took it from another one.
    _, solved = solve("third", priced(capex=1), second, names=("cut",))
    assert not solved


def test_time_answers_are_bound_to_the_new_model(solve):
    settings = {
        "names": ("/timed",),
        "time_outputs": TimeSelection(delivery=True, tables_at=(0,)),
    }
    first, _ = solve("first", priced(TIMED), **settings)
    model = priced(TIMED, capex=9)
    second, solved = solve("second", model, first, **settings)
    again, _ = solve("again", model, **settings)
    assert not solved and answers(second) == answers(again)
    runs = read_run(second)["timed"].time_studies[0].runs
    assert [one.lost for one in runs] == [
        one.lost for one in read_run(again)["timed"].time_studies[0].runs
    ]


def test_any_other_difference_is_solved(solve):
    first, _ = solve("first", priced(), names=("cut",))
    faster = priced()
    link = next(iter(faster["network"]["links"].values()))
    link["capacity"] = 1 + link["capacity"]
    fact = priced(**{"attrs.speed": 1})
    # A rule can read a price, so this model has no price that can be left out.
    ruled = priced(capex=9)
    del ruled["components"]["Box"]["power_max"]
    ruled["rules"] = [
        *ruled.get("rules", []),
        {"components": "Box", "set": {"power_max": 9}},
    ]
    for name, model in (("link", faster), ("fact", fact), ("rule", ruled)):
        _, solved = solve(name, model, first, names=("cut",))
        assert solved, name
    _, solved = solve("names", priced(capex=9), first, names=("cut", "stale"))
    assert solved
    _, solved = solve(
        "outputs", priced(), first, names=("cut",), outputs=StaticSelection(loads=True)
    )
    assert solved


def test_a_foreign_row_is_solved(solve):
    first, _ = solve("first", priced(), names=("cut",))
    _, solved = solve(
        "second", priced(capex=9), first, names=("cut",), row_name="other"
    )
    assert solved
    _, solved = solve(
        "coordinates", priced(capex=9), first, names=("cut",), coordinates={"x": 1}
    )
    assert solved


def test_reuse_propagates_an_internal_error(solve, monkeypatch):
    first, _ = solve("first", priced(), names=("cut",))
    record = json.loads(first.read_text())
    model = read_run(first).model

    def broken_basis(document):
        raise TypeError("invalid internal answer basis")

    monkeypatch.setattr(reuse, "_answer_basis", broken_basis)
    with pytest.raises(TypeError, match="invalid internal answer basis"):
        reuse.earlier_answers(first, model, record, record["provenance"], None)


@pytest.mark.parametrize(
    "damage", ["content", "packages", "missing", "refused", "old", "truncated"]
)
def test_a_record_that_cannot_be_trusted_is_not_used(solve, damage):
    first, _ = solve("first", priced(), names=("cut",))
    raw = json.loads(first.read_text())
    if damage == "missing":
        first.unlink()
    elif damage == "truncated":
        first.write_text(first.read_text()[:100])
    else:
        if damage == "old":
            raw["schema"] = "other-record/1"
        elif damage == "content":
            raw["questions"][0]["duration"] = 7
        elif damage == "packages":
            raw["provenance"]["packages"]["ngraph"]["record_sha256"] = "0" * 64
        else:
            raw["reuse_key"], raw["reuse_refusal"] = None, "path install"
        first.write_text(json.dumps(raw))
    _, solved = solve("second", priced(capex=9), first, names=("cut",))
    assert solved


def test_answers_that_do_not_hold_are_solved(solve, tmp_path, monkeypatch):
    first, _ = solve("first", priced(), names=("cut",))
    earlier = reuse.earlier_answers

    def wrong(*args):
        found = deepcopy(earlier(*args))
        (answer,) = found["questions"][0]["observation"]["document"]["answers"]
        case = answer["result"]["studies"][0]["cases"][0]
        case["readings"]["demand.delivered_units"]["values"] = [9]
        return found

    monkeypatch.setattr(reuse, "earlier_answers", wrong)
    job = ModelJob(
        "row", priced(capex=9), tmp_path / "x.json", names=("cut",), workers=1
    )
    sealed = jobs._solve_and_seal(job, jobs._run_job, None, None, None, None, first)
    assert isinstance(sealed, jobs._SealedJob), sealed
    assert sealed.record["status"] == "completed"
    assert "answers_from" not in sealed.record["provenance"]


def test_reuse_checks_the_build_installation_and_the_built_capacity(
    tmp_path, monkeypatch
):
    from netlab import pipeline

    packages = reuse.run_packages
    builder_version = "0.11.0"

    def installed(**stage):
        raw = {"provenance": {"packages": packages(**stage)}}
        identities = with_wheel_identities(raw)["provenance"]["packages"]
        if "netlab-topogen" in identities:
            identities["netlab-topogen"]["version"] = builder_version
        return identities

    # Exercise the normal build/solve dispatch with the fixture's package versions.
    def local_submit(self, function, *args, timeout=None):
        future = Future()
        future.set_result(function(*args))
        return future

    monkeypatch.setattr(jobs.TaskQueue, "submit", local_submit)
    monkeypatch.setattr(pipeline, "run_packages", installed)
    monkeypatch.setattr(reuse, "run_packages", installed)
    monkeypatch.setattr(jobs, "run_packages", installed)
    monkeypatch.setattr(jobs, "recheck_run_packages", lambda *args, **kwargs: [])

    def publish(name, price, previous=None):
        model = priced(capex=price, attrs={"capacity": 10})
        model["components"]["Larger"] = {"capex": 5, "attrs": {"capacity": 20}}
        # The price can change while retaining the same selected equipment.
        selected = min(model["components"].values(), key=lambda item: item["capex"])
        recipe = [
            {
                "add": {
                    "network": {
                        "links": {
                            "boost": {
                                "ends": ["A", "D"],
                                "capacity": selected["attrs"]["capacity"],
                            }
                        }
                    }
                }
            }
        ]
        job = ModelJob(
            "row",
            model,
            tmp_path / f"{name}.run.json",
            recipe=recipe,
            names=("cut",),
            price_equipment=True,
        )
        batch = run_jobs(
            [job], previous=None if previous is None else {"row": previous}
        )
        assert batch["row"].status == "completed", batch["row"].issues
        return job.output, json.loads(job.output.read_text())

    first, first_record = publish("first", 1)
    _, reused = publish("reuse", 2, first)
    assert reused["provenance"]["answers_from"] == first_record["content_sha256"]
    _, upgraded = publish("capacity", 8, first)
    assert "answers_from" not in upgraded["provenance"]
    assert (
        upgraded["provenance"]["model"]["view_digest"]
        != first_record["provenance"]["model"]["view_digest"]
    )
    builder_version = "0.11.1"
    _, rebuilt = publish("version", 2, first)
    assert "answers_from" not in rebuilt["provenance"]
    assert (
        rebuilt["provenance"]["model"]["view_digest"]
        == first_record["provenance"]["model"]["view_digest"]
    )


def test_run_jobs_takes_the_records_by_row(tmp_path):
    job = ModelJob("row", DIAMOND, tmp_path / "a.json", names=("cut",), workers=1)
    with pytest.raises(ValueError, match="previous must map row names"):
        run_jobs([job], previous={"row": "a.json"})
    batch = run_jobs([job], previous={"row": tmp_path / "absent.json"})
    assert batch["row"].status == "completed", batch["row"].issues


def test_a_custom_build_neither_takes_nor_gives_answers(tmp_path, monkeypatch):
    from netlab_topogen import Step

    from netlab import pipeline

    def local_submit(self, function, *args, timeout=None):
        future = Future()
        future.set_result(function(*args))
        return future

    run_packages = reuse.run_packages

    def attested(**stage):
        record = {"provenance": {"packages": run_packages(**stage)}}
        return with_wheel_identities(record)["provenance"]["packages"]

    monkeypatch.setattr(jobs.TaskQueue, "submit", local_submit)
    for module in (jobs, pipeline, reuse):
        monkeypatch.setattr(module, "run_packages", attested)
    monkeypatch.setattr(jobs, "recheck_run_packages", lambda *args, **kwargs: [])

    def publish(name, *, previous=None, custom=False):
        recipe = [{"same": {}}] if custom else ()
        output = tmp_path / f"{name}.run.json"
        job = ModelJob("row", priced(), output, names=("cut",), recipe=recipe)
        batch = run_jobs(
            [job],
            previous={} if previous is None else {"row": previous},
            steps={"same": Step(unchanged_model)} if custom else None,
        )
        assert batch["row"].status == "completed", batch["row"].issues
        return output, json.loads(output.read_text())

    plain, original = publish("plain")
    _, control = publish("control", previous=plain)
    assert control["provenance"]["answers_from"] == original["content_sha256"]
    custom, built = publish("custom", previous=plain, custom=True)
    assert built["build"]["custom_steps"] is True
    assert "answers_from" not in built["provenance"]
    _, returned = publish("returned", previous=custom)
    assert "answers_from" not in returned["provenance"]
