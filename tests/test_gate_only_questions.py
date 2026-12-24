"""Questions of a gate that have no answer without an instant of a run."""

import json

import netlab_model as nm
import pytest
import yaml

import netlab
from netlab._planned import gate_only_questions
from netlab.cli import main
from netlab.views import summary_view

pytest.importorskip("netlab_sim")

# The offer is 4 before 10 s and 8 after it. Work on x leaves y with 5, so the
# gate lets it start only if it ends by 10 s.
MODEL = """
units: {time: s, rate: Gb/s, resolution: 1}
network:
  nodes: {a: {}, b: {}}
  links:
    x: {ends: [a, b], capacity: 5}
    y: {ends: [a, b], capacity: 5}
rules: [{nodes: '**', set: {detection_time: 0, fib_update_time: 0}}]
domains:
  net:
    nodes: '**'
    spf_delay: 0
    forwarding: {routing: shortest_paths, admission: none}
demands: {d: {source: a, destination: b, rate: 4, scale: {values: [1, 2], every: 10}}}
maintenance:
  swap:
    select: {links: x}
    duration: 6
    phases: [{effect: down}]
    windows: [{start: 0, end: 20}]
    gate: [safe]
questions:
  safe: {questions: {fits: {type: placement, demands: d, max_loss: 0}}}
  timed: {type: loss_over_time, demands: d, horizon: 20, maintenance: [swap]}
"""


@pytest.fixture
def document():
    return yaml.safe_load(MODEL)


def test_a_plain_run_leaves_such_a_question_to_the_gate(document, tmp_path, capsys):
    path = tmp_path / "ports.yaml"
    path.write_text(json.dumps(document))
    main(["run", str(path), "--output-dir", str(tmp_path)])
    text = capsys.readouterr().out
    assert "  left to the gate: safe/fits, with demand that changes with time\n" in text
    run = netlab.read_run(tmp_path / "ports.run.json")
    assert list(run) == ["timed"] and run["timed"].status == "answered"
    main(["inspect", str(tmp_path / "ports.run.json")])
    assert "left to the gate: safe/fits" in capsys.readouterr().out


def test_the_question_is_refused_if_someone_asks_for_it(document):
    run = netlab.run(nm.build_model(document), names="safe/fits", workers=1)
    assert run["safe/fits"].status == "refused"
    assert "changes with time" in run["safe/fits"].reason
    assert summary_view(run)["gate_only"] == []


def test_a_question_with_constant_demand_is_answered_by_itself(document):
    del document["demands"]["d"]["scale"]
    run = netlab.run(nm.build_model(document), workers=1)
    assert list(run) == ["safe/fits", "timed"]
    assert summary_view(run)["gate_only"] == []


def test_a_question_that_no_gate_names_is_still_refused(document):
    document["questions"]["other"] = {"type": "placement", "demands": "d"}
    model = nm.build_model(document)
    assert gate_only_questions(model) == ("safe/fits",)
    run = netlab.run(model, workers=1)
    assert (list(run), run["other"].status) == (["other", "timed"], "refused")


def test_a_question_that_is_wrong_at_every_instant_is_still_refused(document):
    question = document["questions"]["safe"]["questions"]["fits"]
    # No link states a delay.
    question.update(max_delay=5, delay_percentile=95)
    assert gate_only_questions(nm.build_model(document)) == ()


def test_a_model_with_no_other_question_gets_the_refusal(document):
    del document["questions"]["timed"]
    run = netlab.run(nm.build_model(document), workers=1)
    assert run["safe/fits"].status == "refused"
