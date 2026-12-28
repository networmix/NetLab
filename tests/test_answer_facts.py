"""A page shows the facts of an answer, and they have every number of its line."""

from pathlib import Path

import pytest
import yaml
from netlab_model import build_model

import netlab
from netlab import ModelJob, StaticSelection, read_run, run_jobs
from netlab._view_summary import answer_text, broken_limits
from netlab.views import RunExplorer

from .answer_facts import answer_line_items, numbers_left_out

pytest.importorskip("netlab_sim")
MODELS = Path(__file__).parent / "data/models"
REPORT = {"significance": 0.05}


def _model(name):
    model = yaml.safe_load((MODELS / f"{name}.yaml").read_text())
    model.pop("study", None)
    return model


def _lines(model, report=REPORT, **options):
    """Each question of the model that has an answer, with the lines of the answer."""
    outcomes = netlab.run(build_model(model), workers=1, **options)
    return {
        name: answer_line_items(
            {**answer_text(outcome, report), "broken": broken_limits(outcome)}
        )
        for name, outcome in outcomes.items()
        if outcome.status == "answered"
    }


def _compare(lines):
    assert lines
    left_out = {
        line["text"]: missing
        for answer in lines.values()
        for line in answer
        if (missing := numbers_left_out(line))
    }
    assert left_out == {}


# The engines refuse the only question of `diamond_repair`.
@pytest.mark.parametrize(
    "name", sorted({path.stem for path in MODELS.glob("*.yaml")} - {"diamond_repair"})
)
def test_the_facts_have_every_number_of_the_answers(name):
    _compare(_lines(_model(name)))


@pytest.mark.parametrize("finish_by", [87000, 87600, 90000, 172800])
def test_the_facts_of_a_deadline_have_every_number(finish_by):
    model = _model("rollout")
    model["questions"]["nights"]["finish_by"] = finish_by
    lines = _lines(model)
    _compare(lines)
    # With several runs the answer is a share of them.
    del model["questions"]["nights"]["outages"]
    model["questions"]["nights"]["failures"] = "one-more"
    several = _lines(model)
    assert any(" of runs" in line["text"] for line in several["nights"])
    _compare(several)


def _two_heads():
    """Two heads ask for 12 and 8, and two paths of 10 have room for 20, or for 10."""
    ends = {"s1": ["S1", "A"], "s2": ["S2", "A"]}
    paths = {"short": ["A", "T"], "long1": ["A", "M"], "long2": ["M", "T"]}
    mesh = {"demands": "**", "routing": "centralized_te", "count": 8}
    return {
        "units": {"resolution": 1},
        "network": {
            "nodes": {name: {} for name in ("S1", "S2", "A", "M", "T")},
            "links": {
                name: {"ends": pair, "capacity": 100 if name in ends else 10}
                for name, pair in {**ends, **paths}.items()
            },
        },
        "demands": {
            "one": {"source": "S1", "destination": "T", "rate": 12},
            "two": {"source": "S2", "destination": "T", "rate": 8},
        },
        "domains": {
            "net": {
                "nodes": "**",
                "forwarding": {"routing": "shortest_paths"},
                "meshes": {"gold": mesh},
            }
        },
        "failures": {"cut": {"links": "short", "effect": "down"}},
        "questions": {"fit": {"type": "placement", "demands": "**", "failures": "cut"}},
    }


def test_the_facts_of_lsp_plans_have_every_number():
    lines = _lines(_two_heads(), outputs=StaticSelection(plan=True))
    assert any("LSPs up" in line["text"] for line in lines["fit"])
    _compare(lines)


def test_the_facts_of_each_priority_have_every_number():
    model = _two_heads()
    del model["domains"]["net"]["meshes"]
    for priority, name in enumerate(model["demands"]):
        model["demands"][name]["priority"] = priority
    lines = _lines(model)
    assert any("priority" in str(line["facts"]).lower() for line in lines["fit"])
    _compare(lines)


def test_a_number_that_the_facts_lose_is_found():
    for line in _lines(_model("failover"))["sampled_links"]:
        assert numbers_left_out(line) == []
        words = [{**fact, "value": str(fact["value"])} for fact in line["facts"]]
        assert numbers_left_out({**line, "facts": words})
    limits, *_ = _lines(_model("delay_bound"))["ny-chi-10ms"]
    for fact in limits["facts"]:
        if fact["label"] in ("max_delay for ny-chi", "Needed in time"):
            rest = [one for one in limits["facts"] if one is not fact]
            assert numbers_left_out({**limits, "facts": rest})


def test_a_share_of_draws_has_their_number_and_its_interval():
    answers = _lines(_model("failover"))
    share = answers["sampled_links"][1]["facts"][0]
    assert share["metric"] == "loss_probability"
    assert share["count"] == {"count": 11, "total": 16, "kind": "draws"}
    interval = share["interval"]
    assert interval["level"]["exact"] == "19/20"
    assert interval["low"]["approx"] == pytest.approx(0.4134, abs=1e-4)
    assert interval["high"]["approx"] == pytest.approx(0.8898, abs=1e-4)
    # Without a significance there is no level, and an exact chance counts no draws.
    (_, plain, *_) = _lines(_model("failover"), {})["sampled_links"]
    assert plain["facts"][0]["interval"] is None
    exact = answers["exact_links"][1]["facts"]
    assert {(one["count"], one["interval"]) for one in exact} == {(None, None)}


def test_the_number_of_a_case_leads_to_the_case_with_the_value(tmp_path):
    path = tmp_path / "delay.run.json"
    run_jobs([ModelJob("delay", _model("delay_bound"), path, workers=1)])
    explorer = RunExplorer(read_run(path))
    found = 0
    for question in explorer.failures()["questions"]:
        for line in answer_line_items(question):
            for fact in line["facts"]:
                if fact["label"] != "Worst case lost":
                    continue
                place = fact["case"]
                assert f"case {place['number']}" in line["text"]
                shown = explorer.failure(
                    question["name"], study=place["study"], case=place["case"]
                )
                assert shown["row"]["after"]["share"] == fact["value"]["approx"]
                found += 1
    assert found
