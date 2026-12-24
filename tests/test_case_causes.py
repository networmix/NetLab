"""The recorded combinations of causes behind a case, and the loss counted by them.

A triangle offers 14 from a to c. The direct link carries 6 and the way through b
carries 10. So a loss of ac drops 4, a loss of ab or bc drops 8, and a loss of ac
together with either of the others drops all 14.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import netlab_model as nm
import yaml

from netlab import ModelJob, read_run, run, run_jobs
from netlab.artifacts import fingerprint
from netlab.jobs import _publish
from netlab.views import ScreenStudy, table_view
from tests.record_samples import cases_of

TRIANGLE = """
physical:
  A: {}
  B: {}
  C: {}
  ac_duct: {ends: [A, C], length: 10}
  ab_duct: {ends: [A, B], length: 10}
  bc_duct: {ends: [B, C], length: 10}
network:
  nodes: {a: {location: A}, b: {location: B}, c: {location: C}}
  links:
    ab: {ends: [a, b], capacity: 10, via: ab_duct}
    bc: {ends: [b, c], capacity: 10, via: bc_duct}
    ac: {ends: [a, c], capacity: 6, via: ac_duct}
domains:
  net:
    nodes: '**'
    forwarding: {routing: centralized_te, admission: controlled}
demands: {d: {source: a, destination: c, rate: 14}}
"""


def _document(policy: object = None, **question: object) -> dict:
    doc = yaml.safe_load(TRIANGLE)
    doc["questions"] = {"fit": {"type": "placement", "demands": "d", **question}}
    if policy is not None:
        doc["failures"] = {"mix": policy}
        doc["questions"]["fit"]["failures"] = "mix"
    return doc


def _answers(doc: dict, tmp_path) -> list:
    """The same question answered in this process, by a worker and from its record."""
    job = ModelJob("fit", doc, tmp_path / "fit.run.json", workers=1)
    batch = run_jobs((job,), overwrite=True)
    assert batch["fit"].status == "completed", batch["fit"].issues
    return [run(nm.build_model(doc), workers=1), batch["fit"], read_run(job.output)]


def _lost(case) -> Fraction:
    offered = sum(rate.amount for rate in case.offered.values())
    return offered - sum(rate.amount for rate in case.delivered.values())


def _elements(case) -> dict[frozenset[str], Fraction | int]:
    """The weight of each combination, by the names of its elements."""
    return {
        frozenset(
            name for cause in causes for name in cause["element"].values()
        ): weight
        for causes, weight in case.cause_weights
    }


def _by_kind(cases) -> dict[str, Fraction]:
    """The expected loss of each set of failure rules that happened together."""
    loss: dict[str, Fraction] = defaultdict(Fraction)
    for case in cases:
        for causes, weight in case.cause_weights:
            kinds = sorted({cause["failure"] for cause in causes})
            loss[" + ".join(kinds) or "No failure"] += weight * _lost(case)
    return loss


def _table_by_kind(result) -> dict[str, Fraction]:
    """The same loss from the table: the weight of a kind times its mean loss."""
    rows = table_view(
        ScreenStudy.from_runs([result]),
        selection={"question": "fit"},
        table="cases",
        group_by=["kind"],
        value="lost",
    )["rows"]
    return {
        row["kind"]: Fraction(row["weight"]["exact"]) * Fraction(row["lost"]["exact"])
        for row in rows
        if Fraction(row["weight"]["exact"])
    }


def test_weighted_failures_keep_the_weight_of_each_cause(tmp_path):
    # Two ducts share 3/4 and three links 1/4. A duct and its link have one
    # consequence, so they are alternatives of one case: 3/8 and 1/12.
    doc = _document(
        {
            "modes": [
                {
                    "weight": 3,
                    "failures": [{"physical": ["ac_duct", "ab_duct"], "any": 1}],
                },
                {"weight": 1, "failures": [{"links": "**", "any": 1}]},
            ]
        }
    )
    duct, link = Fraction(3, 8), Fraction(1, 12)
    expected = {
        frozenset({"ac_duct"}): (duct, 4),
        frozenset({"ac"}): (link, 4),
        frozenset({"ab_duct"}): (duct, 8),
        frozenset({"ab"}): (link, 8),
        frozenset({"bc"}): (link, 8),
    }
    for result in _answers(doc, tmp_path):
        healthy, *failed = result["fit"].cases
        # The case without failures is only the reference here: it never happens.
        assert (healthy.weight, healthy.cause_weights) == (0, ())
        assert {
            names: (weight, _lost(case))
            for case in failed
            for names, weight in _elements(case).items()
        } == expected
        for case in failed:
            assert sum(weight for _, weight in case.cause_weights) == case.weight
        # 3/8 * 4 + 3/8 * 8 for the ducts, (4 + 8 + 8) / 12 for the links.
        loss = _by_kind(result["fit"].cases)
        assert loss == {
            "mix/modes/[0]/failures/[0]": Fraction(9, 2),
            "mix/modes/[1]/failures/[0]": Fraction(5, 3),
        }
        if result.content_sha256 is not None:
            assert _table_by_kind(result) == loss


def test_two_failures_of_one_kind_count_their_loss_once(tmp_path):
    # Three pairs of links, 1/3 each: ab + bc drops 8, the two pairs with ac 14.
    for result in _answers(_document({"links": "**", "any": 2}), tmp_path):
        pairs = {}
        for case in result["fit"].cases[1:]:
            pairs |= _elements(case)
        assert pairs == {
            frozenset(pair): Fraction(1, 3)
            for pair in (("ab", "bc"), ("ab", "ac"), ("ac", "bc"))
        }
        assert _by_kind(result["fit"].cases) == {"mix": 12}
        if result.content_sha256 is not None:
            assert _table_by_kind(result) == {"mix": 12}


def test_two_kinds_in_one_combination_stay_together(tmp_path):
    # bc always fails, with ab or with ac: 8 / 2 + 14 / 2.
    doc = _document(
        {
            "modes": [
                {
                    "weight": 1,
                    "failures": [{"links": "bc"}, {"links": ["ab", "ac"], "any": 1}],
                }
            ]
        }
    )
    both = "mix/modes/[0]/failures/[0] + mix/modes/[0]/failures/[1]"
    for result in _answers(doc, tmp_path):
        assert _by_kind(result["fit"].cases) == {both: 11}
        if result.content_sha256 is not None:
            assert _table_by_kind(result) == {both: 11}


def test_drawn_weights_are_counts_of_the_draws(tmp_path):
    # Each of 8 draws takes the duct or its link. Whatever the split, all 8 drop 4.
    policy = {
        "modes": [
            {"weight": 1, "failures": [{"physical": "ac_duct"}]},
            {"weight": 1, "failures": [{"links": "ac"}]},
        ]
    }
    doc = _document(policy, iterations=8, seed=3)
    for result in _answers(doc, tmp_path):
        healthy, drawn = result["fit"].cases
        assert (healthy.weight, healthy.cause_weights) == (0, ())
        assert drawn.weight_kind == "occurrences"
        assert (drawn.weight, drawn.iterations) == (8, 8)
        counts = _elements(drawn)
        assert counts.keys() == {frozenset({"ac_duct"}), frozenset({"ac"})}
        assert all(type(count) is int for count in counts.values())
        assert sum(counts.values()) == 8
        loss = _by_kind(result["fit"].cases)
        assert sum(loss.values()) / drawn.iterations == 4


def test_nothing_failed_is_a_combination_without_causes(tmp_path):
    for result in _answers(_document(), tmp_path):
        (only,) = result["fit"].cases
        assert only.cause_weights == (((), 1),)
    # With ac at one chance in four, nothing fails in the other three.
    for result in _answers(_document({"links": "ac", "probability": 0.25}), tmp_path):
        healthy, cut = result["fit"].cases
        assert healthy.cause_weights == (((), Fraction(3, 4)),)
        ((causes, weight),) = cut.cause_weights
        assert (causes, weight) == (cut.causes, Fraction(1, 4))


def test_an_answer_without_weights_does_not_say_that_nothing_failed(tmp_path):
    job = ModelJob(
        "fit", _document({"links": "ac"}), tmp_path / "fit.run.json", workers=1
    )
    run_jobs((job,))
    record = json.loads(job.output.read_text())
    # Answers older than version 6 have neither the weights nor the selected loads.
    for case in cases_of(record, "fit"):
        del case["cause_weights"]
        case.pop("selected_loads", None)
    (question,) = record["questions"]
    document = question["observation"]["document"]
    document["schema"] = "netlab-answers/2"
    question["expected"]["answer_sha256"] = fingerprint(document)
    for result in (_publish(job, record), read_run(job.output)):
        healthy, cut = result["fit"].cases
        assert healthy.causes == () and healthy.cause_weights is None
        assert cut.causes and cut.cause_weights is None


def test_the_causes_of_a_combination_are_detached():
    model = nm.build_model(_document({"links": "ac"}))
    cut = run(model, workers=1)["fit"].cases[1]
    ((causes, _),) = cut.cause_weights
    causes[0]["element"]["link"] = "elsewhere"
    assert cut.cause_weights == ((cut.causes, 1),)
    assert cut.causes[0]["element"] == {"link": "ac"}


def test_the_guide_counts_the_loss_of_each_kind(tmp_path):
    guide = (Path(__file__).parents[1] / "docs/python.md").read_text(encoding="utf-8")
    section = guide.split("## Count the loss of each kind of failure\n", 1)[1]
    (code,) = re.findall(r"```python\n(.*?)```", section.split("\n## ")[0], re.DOTALL)
    (tmp_path / "example.py").write_text(code, encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-B", "example.py"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    # The printed lines are the comments below each loop.
    shown = re.findall(r"^    # (.*)$", code, re.MULTILINE)
    assert result.stdout.splitlines() == shown and len(shown) == 5
