"""Objective parsing and scoring on published run records."""

from __future__ import annotations

import json
import re
from fractions import Fraction
from pathlib import Path

import pytest
import yaml
from ngraph import Outputs

from netlab import ModelJob, read_run, run_jobs
from netlab.artifacts import fingerprint
from netlab.autoresearch.objective import ObjectiveFunction
from netlab.metrics.model import placement_bandwidth
from tests.autoresearch.toy import two_paths_model

DIAMOND = Path(__file__).parents[1] / "data/models/placement_diamond.yaml"


def _objective(tmp_path: Path, data: dict) -> ObjectiveFunction:
    path = tmp_path / "objective.yml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return ObjectiveFunction(path)


def _scale_job(
    directory: Path,
    row: str,
    scales: dict[str, Fraction | int | None],
    *,
    power: Fraction | int | None = None,
    outputs: Outputs | None = None,
) -> ModelJob:
    model = two_paths_model(1, 1)
    if power is not None:
        # Two links, two optics each. The chassis draw zero watts.
        model["components"]["optic"].update(power=float(Fraction(power) / 4))
        model["components"]["optic"]["power_max"] = model["components"]["optic"][
            "power"
        ]
        model["components"]["optic"]["capex"] = 0
    questions = {}
    for (name, scale), side in zip(scales.items(), "AB"[: len(scales)], strict=True):
        # The demand asks for 10. The next factor on the half-step grid will
        # overflow the link. At capacity 1, even the first factor fails.
        model["network"]["links"][f"{side.lower()}0"]["capacity"] = (
            1 if scale is None else int(scale * 10)
        )
        questions[name] = {"type": "max_scale", "demands": side, "resolution": 0.5}
    model["questions"] = questions
    return ModelJob(
        row,
        model,
        directory / f"{row}.run.json",
        workers=1,
        price_equipment=power is not None,
        outputs=outputs,
    )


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
    scales = {"backup_scale": 7, "scale_a": Fraction(5, 2)}
    before = _scale_job(tmp_path, "limit", scales, power=40)
    after = _scale_job(tmp_path, "over", scales, power=Fraction(81, 2))
    runs = run_jobs([before, after])
    assert tuple(runs["limit"]) == ("backup_scale", "scale_a")
    at_limit = objective.evaluate(read_run(before.output))
    assert (at_limit.status, at_limit.score, at_limit.violated_constraints) == (
        "feasible",
        Fraction(5, 2),
        [],
    )
    assert at_limit.all_metrics == {"a": Fraction(5, 2), "power": Fraction(40)}
    over = objective.evaluate(runs["over"])
    assert (over.status, over.score, over.violated_constraints) == (
        "infeasible",
        Fraction(5, 2),
        ["power_<=_40"],
    )


def test_evaluate_calls_the_metric_hook_for_each_read(tmp_path, monkeypatch):
    objective = _objective(tmp_path, SCALE_AND_POWER)
    job = _scale_job(tmp_path, "limit", {"scale_a": 1}, power=40)
    result = run_jobs([job])[job.row]
    original = objective.read_metric
    surcharge = Fraction()

    def adjusted(run, name):
        value = original(run, name)
        return value + surcharge if name == "power" else value

    monkeypatch.setattr(objective, "read_metric", adjusted)
    assert objective.evaluate(result).status == "feasible"
    surcharge = Fraction(1, 10**16)
    evaluation = objective.evaluate(result)
    assert evaluation.status == "infeasible"
    assert evaluation.all_metrics == {"a": 1, "power": 40 + surcharge}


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
    job = _scale_job(tmp_path, "operators", {"q": 3})
    result = _objective(tmp_path, data).evaluate(run_jobs([job])[job.row])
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
    ("scales", "price", "outputs", "message"),
    [
        (
            {"scale_a": None},
            0,
            None,
            "'scale_a' has no feasible scale",
        ),
        (
            {"scale_a": 1},
            0,
            Outputs(loads=True),
            "'scale_a' is refused",
        ),
        (
            {"scale_b": 1},
            0,
            None,
            "scale_a",
        ),
        ({"scale_a": 1}, None, None, "has no priced equipment totals"),
    ],
)
def test_a_metric_without_a_value_is_an_error_naming_why(
    tmp_path, scales, price, outputs, message
):
    objective = _objective(tmp_path, SCALE_AND_POWER)
    job = _scale_job(tmp_path, "bad", scales, power=price, outputs=outputs)
    control = _scale_job(tmp_path, "good", {"scale_a": 1}, power=0)
    batch = run_jobs([job, control])
    with pytest.raises(ValueError, match=message):
        objective.evaluate(batch[job.row])
    assert objective.evaluate(batch[control.row]).score == 1


def test_a_question_of_another_type_is_refused(tmp_path):
    objective = _objective(tmp_path, SCALE_AND_POWER)
    job = _scale_job(tmp_path, "scale", {"scale_a": 1}, power=0)
    result = run_jobs([job])[job.row]
    assert objective.evaluate(result).score == 1

    record = json.loads(job.output.read_text())
    (question,) = record["questions"]
    question["observation"]["kind"] = "placement"
    record.pop("content_sha256")
    record["content_sha256"] = fingerprint(record)
    job.output.write_text(json.dumps(record))
    with pytest.raises(ValueError, match=r"'scale_a'.*observation.kind"):
        read_run(job.output)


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
    job = _scale_job(tmp_path, "priced", {"scale_a": 1}, power=40)
    result = objective.evaluate(run_jobs([job])[job.row])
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
