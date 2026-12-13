"""Objective parsing and scoring on published run records."""

from __future__ import annotations

import re
from fractions import Fraction
from pathlib import Path

import pytest
import yaml

from netlab.autoresearch.objective import ObjectiveFunction
from netlab.jobs import ModelJob, run_jobs
from netlab.metrics.model import placement_bandwidth
from tests.record_samples import max_scale_outcome, sample_record

DIAMOND = Path(__file__).parents[1] / "data/models/placement_diamond.yaml"


def _objective(tmp_path: Path, data: dict) -> ObjectiveFunction:
    path = tmp_path / "objective.yml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return ObjectiveFunction(path)


def _record(questions: list[dict], *, totals: dict | None = None) -> dict:
    return sample_record(questions, totals=totals)


def _scale(name: str, scalar: str | None, status: str = "answered") -> dict:
    return max_scale_outcome(name, scalar, status=status)


SCALE_AND_POWER = {
    "direction": "maximize",
    "primary_metric": "a",
    "metrics": {
        "a": {"reading": "max_scale", "question": "scale_a"},
        "power": {"reading": "power"},
    },
    "constraints": [{"metric": "power", "operator": "<=", "value": 40}],
}


def test_reads_the_named_question_and_checks_an_exact_limit(tmp_path):
    objective = _objective(tmp_path, SCALE_AND_POWER)
    assert objective.questions == {"scale_a": "max_scale"}
    assert objective.needs_pricing
    questions = [_scale("scale_b", "7"), _scale("scale_a", "5/2")]
    at_limit = objective.evaluate(
        _record(questions, totals={"capex": "3", "power": "40"})
    )
    assert (at_limit.status, at_limit.score, at_limit.violated_constraints) == (
        "feasible",
        Fraction(5, 2),
        [],
    )
    assert at_limit.all_metrics == {"a": Fraction(5, 2), "power": Fraction(40)}
    over = objective.evaluate(
        _record(questions, totals={"capex": "3", "power": "81/2"})
    )
    assert (over.status, over.score, over.violated_constraints) == (
        "infeasible",
        Fraction(5, 2),
        ["power_<=_40"],
    )


@pytest.mark.parametrize(
    ("operator", "value", "feasible"),
    [(">=", 3, True), (">=", "3.0001", False), ("==", 3, True), ("==", 2.5, False)],
)
def test_operators_compare_exact_values(tmp_path, operator, value, feasible):
    data = {
        "direction": "minimize",
        "primary_metric": "a",
        "metrics": {"a": {"reading": "max_scale", "question": "q"}},
        "constraints": [
            {"metric": "a", "operator": operator, "value": value, "name": "c"}
        ],
    }
    result = _objective(tmp_path, data).evaluate(_record([_scale("q", "3")]))
    assert result.score == -3 and result.primary_value == 3
    assert result.status == ("feasible" if feasible else "infeasible")


def test_decimal_limits_are_read_exactly(tmp_path):
    data = {
        **SCALE_AND_POWER,
        "constraints": [{"metric": "a", "operator": "<=", "value": 0.1}],
    }
    (constraint,) = _objective(tmp_path, data).constraints
    assert constraint.value == Fraction(1, 10)
    assert constraint.value != Fraction(0.1)


@pytest.mark.parametrize(
    ("questions", "totals", "message"),
    [
        (
            [_scale("scale_a", None)],
            {"capex": "0", "power": "0"},
            "'scale_a' has no feasible scale",
        ),
        (
            [_scale("scale_a", None, "refused")],
            {"capex": "0", "power": "0"},
            "'scale_a' is refused",
        ),
        (
            [_scale("scale_b", "1")],
            {"capex": "0", "power": "0"},
            "no question 'scale_a'",
        ),
        ([_scale("scale_a", "1")], None, "has no priced equipment totals"),
    ],
)
def test_a_metric_without_a_value_is_an_error_naming_why(
    tmp_path, questions, totals, message
):
    objective = _objective(tmp_path, SCALE_AND_POWER)
    with pytest.raises(ValueError, match=message):
        objective.evaluate(_record(questions, totals=totals))
    # The same objective scores a record that has the values.
    assert (
        objective.evaluate(
            _record([_scale("scale_a", "1")], totals={"capex": "0", "power": "0"})
        ).score
        == 1
    )


def test_a_question_of_another_type_is_refused(tmp_path):
    objective = _objective(tmp_path, SCALE_AND_POWER)
    question = _scale("scale_a", "1")
    # An answer of another type than its request fails the record check.
    question["observation"]["kind"] = "placement"
    with pytest.raises(
        ValueError, match="'scale_a': expected.kind does not match the observation"
    ):
        objective.evaluate(_record([question], totals={"capex": "0", "power": "0"}))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"metrics": {"a": {"path": "steps.x"}}}, "unknown keys: path"),
        ({"metrics": {"a": {"reading": "alpha"}}}, "unknown reading 'alpha'"),
        ({"metrics": {"a": {"reading": "max_scale"}}}, "needs a question"),
        (
            {"metrics": {"a": {"reading": "power", "question": "q"}}},
            "takes no question",
        ),
        ({"direction": "up"}, "direction must be"),
        ({"primary_metric": "b"}, "primary_metric 'b' not found"),
        (
            {"constraints": [{"metric": "a", "operator": "<", "value": 1}]},
            "unsupported operator",
        ),
        (
            {"constraints": [{"metric": "b", "operator": "<=", "value": 1}]},
            "unknown metric 'b'",
        ),
        (
            {"constraints": [{"metric": "a", "operator": "<=", "value": "inf"}]},
            "must be a decimal number or a fraction, not 'inf'",
        ),
        ({"weights": {}}, "unknown keys: weights"),
        (
            {"metrics": {"a": {"reading": "max_scale", "question": "q", "study": "x"}}},
            "reading 'max_scale' takes no study",
        ),
        (
            {
                "metrics": {
                    "a": {"reading": "bandwidth_area", "question": "q", "study": 1}
                }
            },
            "metric 'a': study must be text",
        ),
        (
            {
                "metrics": {
                    "a": {"reading": "bandwidth_area", "question": "q", "levels": [0.9]}
                }
            },
            "unknown keys: levels",
        ),
    ],
)
def test_undecided_objectives_are_refused(tmp_path, change, message):
    base = {
        "direction": "maximize",
        "primary_metric": "a",
        "metrics": {"a": {"reading": "max_scale", "question": "q"}},
    }
    _objective(tmp_path, base)  # the base itself is accepted
    with pytest.raises(ValueError, match=message):
        _objective(tmp_path, {**base, **change})


@pytest.mark.timeout(120)
def test_bandwidth_area_reads_the_placement_study(tmp_path):
    record = run_jobs([ModelJob("d", DIAMOND, tmp_path / "d.json", workers=1)])["d"]
    objective = _objective(
        tmp_path,
        {
            "direction": "maximize",
            "primary_metric": "stale",
            "metrics": {
                "stale": {"reading": "bandwidth_area", "question": "stale"},
                "cut": {"reading": "bandwidth_area", "question": "cut"},
            },
        },
    )
    values = objective.evaluate(record).all_metrics
    # Recomputed forwarding still delivers all 10 after the cut; kept
    # forwarding delivers 5 of 10 in its only failure case.
    assert values == {"stale": Fraction(1, 2), "cut": Fraction(1)}
    reading = placement_bandwidth(record, "stale", probabilities=())
    assert reading is not None and values["stale"] == Fraction(reading.area)
    with pytest.raises(ValueError, match="'healthy' has no bandwidth reading"):
        _objective(
            tmp_path,
            {
                "direction": "maximize",
                "primary_metric": "h",
                "metrics": {"h": {"reading": "bandwidth_area", "question": "healthy"}},
            },
        ).evaluate(record)


@pytest.mark.timeout(120)
def test_bandwidth_area_of_several_studies_reads_the_named_one(tmp_path):
    # `cut` asks under two studies: with B-D cut all 10 take A-C-D (area 1);
    # with B-D and C-D cut in the only weighted case nothing arrives (area 0).
    document = yaml.safe_load(DIAMOND.read_text())
    document["failures"]["cut-two"] = {
        "modes": [{"weight": 1, "failures": [{"links": "bd"}, {"links": "cd"}]}]
    }
    document["questions"] = {
        "cut": {"type": "placement", "demands": "d", "failures": ["cut-bd", "cut-two"]}
    }
    job = ModelJob("two", document, tmp_path / "two.json", workers=1)
    record = run_jobs([job])["two"]

    def area(spec: dict) -> Fraction:
        objective = _objective(
            tmp_path,
            {
                "direction": "maximize",
                "primary_metric": "a",
                "metrics": {
                    "a": {"reading": "bandwidth_area", "question": "cut", **spec}
                },
            },
        )
        return objective.evaluate(record).all_metrics["a"]

    assert (area({"study": "cut-bd"}), area({"study": "cut-two"})) == (1, 0)
    # Without a name, or with a name the question does not ask, nothing is read.
    for spec, message in (
        (
            {},
            "Metric 'a': Question 'cut' has studies 'cut-bd', 'cut-two'; name the one",
        ),
        ({"study": "nope"}, "Metric 'a': Question 'cut' has no study 'nope'"),
    ):
        with pytest.raises(ValueError, match=re.escape(message)):
            area(spec)


@pytest.mark.parametrize(
    ("written", "status"),
    [
        ("39.9999999999999999", "infeasible"),
        ('"39.9999999999999999"', "infeasible"),
        ("40.0000000000000000", "feasible"),
        ("4.0e+1", "feasible"),
        ("0x28", "feasible"),
        ('"119/3"', "infeasible"),
        ("040.00", "feasible"),
        ('"040.00"', "feasible"),
    ],
)
def test_a_limit_keeps_the_digits_written_in_the_file(tmp_path, written, status):
    # The float nearest 39.9999999999999999 is 40, so a float would let 40 W pass.
    path = tmp_path / "objective.yml"
    path.write_text(
        "direction: maximize\n"
        "primary_metric: a\n"
        "metrics:\n"
        "  a: {reading: max_scale, question: scale_a}\n"
        "  power: {reading: power}\n"
        "constraints:\n"
        f"  - {{metric: power, operator: '<=', value: {written}}}\n",
        encoding="utf-8",
    )
    objective = ObjectiveFunction(path)
    result = objective.evaluate(
        _record([_scale("scale_a", "1")], totals={"capex": "0", "power": "40"})
    )
    assert result.status == status
    digits = written.strip('"')
    if status == "infeasible" and digits.startswith("39"):
        assert result.violated_constraints == [f"power_<=_{digits}"]


@pytest.mark.parametrize(
    ("written", "message"),
    [
        (".inf", "expected text, a boolean or a finite number"),
        (".nan", "expected text, a boolean or a finite number"),
        # The model language refuses what YAML 1.1 and 1.2 read differently.
        ("1:30", "read differently by YAML 1.1 and 1.2"),
        ("017", "read differently by YAML 1.1 and 1.2"),
        ("4_0", "read differently by YAML 1.1 and 1.2"),
        ("4e1", "read differently by YAML 1.1 and 1.2"),
        ('"4_0"', "constraint 0 value must be a decimal number or a fraction, not"),
        ("true", "constraint 0 value must be a decimal number or a fraction"),
        ("[40]", "constraint 0 value must be a decimal number or a fraction"),
    ],
)
def test_a_limit_must_be_a_finite_decimal(tmp_path, written, message):
    path = tmp_path / "objective.yml"
    path.write_text(
        "direction: maximize\nprimary_metric: p\nmetrics: {p: {reading: power}}\n"
        f"constraints: [{{metric: p, operator: '<=', value: {written}}}]\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=message) as error:
        ObjectiveFunction(path)
    assert f"{path}:4:50" in str(error.value)


_HEAD = "direction: maximize\nprimary_metric: a\nmetrics: {a: {reading: power}}\n"


@pytest.mark.parametrize(
    ("text", "message", "place"),
    [
        # A file that states nothing is not an objective.
        ("false\n", "document must be a map", "1:1"),
        (_HEAD + "direction: minimize\n", "duplicate YAML key 'direction'", "4:1"),
        (_HEAD + "constraints: false\n", "constraints must be a list", "4:14"),
        (_HEAD + "constraints: null\n", "null states nothing", "4:14"),
        (
            _HEAD + "constraints: [{}]\n",
            "constraint 0 needs: metric, operator, value",
            "4:15",
        ),
        (
            "direction: maximize\nprimary_metric: [a]\nmetrics: {a: {reading: power}}\n",
            "primary_metric must be text",
            "2:17",
        ),
        (
            "direction: maximize\nprimary_metric: q\nmetrics:\n  q: {reading: [power]}\n",
            "metric 'q': reading must be text",
            "4:16",
        ),
    ],
)
def test_an_objective_file_is_read_as_written_or_refused_at_its_place(
    tmp_path, text, message, place
):
    path = tmp_path / "objective.yml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=message) as error:
        ObjectiveFunction(path)
    assert f"{path}:{place}" in str(error.value)


def test_constraints_may_be_left_out(tmp_path):
    path = tmp_path / "objective.yml"
    path.write_text(_HEAD)
    assert ObjectiveFunction(path).constraints == []


@pytest.mark.timeout(120)
def test_bandwidth_area_is_exact_when_a_third_of_the_paths_fails(tmp_path):
    # Three equal paths carry 10 each; kept forwarding loses the one through B
    # after its cut, so the only failure case delivers 20 of 30.
    model = yaml.safe_load(DIAMOND.read_text(encoding="utf-8"))
    model["network"]["nodes"]["E"] = {}
    model["network"]["links"]["ae"] = {"ends": ["A", "E"], "capacity": 11}
    model["network"]["links"]["ed"] = {"ends": ["E", "D"], "capacity": 11}
    model["demands"]["d"]["rate"] = 30
    record = run_jobs([ModelJob("t", model, tmp_path / "t.json", workers=1)])["t"]
    reading = placement_bandwidth(record, "stale", probabilities=())
    assert reading is not None and reading.area == Fraction(2, 3)
    objective = _objective(
        tmp_path,
        {
            "direction": "maximize",
            "primary_metric": "stale",
            "metrics": {"stale": {"reading": "bandwidth_area", "question": "stale"}},
            "constraints": [{"metric": "stale", "operator": "==", "value": "2/3"}],
        },
    )
    result = objective.evaluate(record)
    assert (result.status, result.primary_value) == ("feasible", Fraction(2, 3))


@pytest.mark.parametrize("order", [("area", "scale"), ("scale", "area")])
def test_one_question_read_as_two_types_is_refused(tmp_path, order):
    readings = {
        "area": {"reading": "bandwidth_area", "question": "q"},
        "scale": {"reading": "max_scale", "question": "q"},
    }
    data = {
        "direction": "maximize",
        "primary_metric": order[0],
        "metrics": {name: readings[name] for name in order},
    }
    with pytest.raises(
        ValueError, match="Question 'q' is read both as a placement and as a max_scale"
    ):
        _objective(tmp_path, data)


def test_two_metrics_may_read_one_question_the_same_way(tmp_path):
    objective = _objective(
        tmp_path,
        {
            "direction": "maximize",
            "primary_metric": "x",
            "metrics": {
                "x": {"reading": "max_scale", "question": "q"},
                "y": {"reading": "max_scale", "question": "q"},
            },
        },
    )
    assert objective.questions == {"q": "max_scale"}
