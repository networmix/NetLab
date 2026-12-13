"""Tests for hypothesis management module."""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from netlab.autoresearch.hypothesis import (
    Hypothesis,
    HypothesisTemplate,
    ParamDef,
)

TEMPLATE_YAML = textwrap.dedent("""\
    params:
      link_capacity:
        type: int
        range: [100, 1000]
        step: 100
        default: 500
        description: "Link capacity in Mbps"
      preset:
        type: enum
        values: ["SHORTEST_PATHS_ECMP", "SHORTEST_PATHS", "MIN_COST"]
        default: "SHORTEST_PATHS_ECMP"
        description: "Flow policy for routing"
      demand_scale:
        type: float
        range: [0.1, 10.0]
        step: 0.1
        default: 1.0
        description: "Demand scaling factor"
      num_paths:
        type: int
        range: [1, 16]
        step: 1
        default: 4
        description: "Number of ECMP paths"
""")


@pytest.fixture
def template_path(tmp_path: Path) -> Path:
    p = tmp_path / "hypothesis_template.yml"
    p.write_text(TEMPLATE_YAML)
    return p


@pytest.fixture
def template(template_path: Path) -> HypothesisTemplate:
    return HypothesisTemplate(template_path)


VALID_PARAMS = {
    "link_capacity": 400,
    "preset": "SHORTEST_PATHS_ECMP",
    "demand_scale": 2.5,
    "num_paths": 8,
}


class TestParseTemplate:
    def test_parse_valid_template(self, template: HypothesisTemplate) -> None:
        """template.params has 4 entries, each with correct type/range/default."""
        params = template.params
        assert len(params) == 4

        lc = params["link_capacity"]
        assert lc.type == "int"
        assert lc.range == (100.0, 1000.0)
        assert lc.step == 100.0
        assert lc.default == 500
        assert lc.description == "Link capacity in Mbps"

        fp = params["preset"]
        assert fp.type == "enum"
        assert fp.values == ["SHORTEST_PATHS_ECMP", "SHORTEST_PATHS", "MIN_COST"]
        assert fp.default == "SHORTEST_PATHS_ECMP"

        ds = params["demand_scale"]
        assert ds.type == "float"
        assert ds.range == (0.1, 10.0)
        assert ds.step == 0.1
        assert ds.default == 1.0

        np_ = params["num_paths"]
        assert np_.type == "int"
        assert np_.range == (1.0, 16.0)
        assert np_.default == 4


class TestValidateInRange:
    def test_validate_in_range(self, template: HypothesisTemplate) -> None:
        """Valid params produce no errors."""
        h = Hypothesis(VALID_PARAMS, template)
        errors = h.validate()
        assert errors == []


class TestRejectOutOfRange:
    def test_reject_out_of_range(self, template: HypothesisTemplate) -> None:
        """Out-of-range link_capacity produces error naming link_capacity and range."""
        params = {**VALID_PARAMS, "link_capacity": 9999}
        h = Hypothesis(params, template)
        errors = h.validate()
        assert len(errors) == 1
        assert "link_capacity" in errors[0]
        assert "9999" in errors[0]
        assert "100" in errors[0]
        assert "1000" in errors[0]


class TestRejectWrongType:
    def test_reject_wrong_type(self, template: HypothesisTemplate) -> None:
        """String for int param produces error naming link_capacity and int."""
        params = {**VALID_PARAMS, "link_capacity": "fast"}
        h = Hypothesis(params, template)
        errors = h.validate()
        assert len(errors) == 1
        assert "link_capacity" in errors[0]
        assert "int" in errors[0]


class TestRejectUnknownParam:
    def test_reject_unknown_param(self, template: HypothesisTemplate) -> None:
        """Unknown param 'nonexistent' produces error naming it."""
        params = {**VALID_PARAMS, "nonexistent": 5}
        h = Hypothesis(params, template)
        errors = h.validate()
        assert any("nonexistent" in e for e in errors)


class TestRejectMissingParam:
    def test_reject_missing_param(self, template: HypothesisTemplate) -> None:
        """Providing only 3 of 4 params produces error naming the missing one."""
        params = {
            "link_capacity": 400,
            "preset": "SHORTEST_PATHS_ECMP",
            "demand_scale": 2.5,
            # num_paths is missing
        }
        h = Hypothesis(params, template)
        errors = h.validate()
        assert any("num_paths" in e for e in errors)


class TestDeterministicHash:
    def test_same_params_different_order(self, template: HypothesisTemplate) -> None:
        """Same params in different dict order produce identical hash."""
        params_a = {
            "link_capacity": 400,
            "preset": "SHORTEST_PATHS_ECMP",
            "demand_scale": 2.5,
            "num_paths": 8,
        }
        params_b = {
            "num_paths": 8,
            "demand_scale": 2.5,
            "link_capacity": 400,
            "preset": "SHORTEST_PATHS_ECMP",
        }
        h1 = Hypothesis(params_a, template)
        h2 = Hypothesis(params_b, template)
        assert h1.params_hash == h2.params_hash

    def test_hash_distinguishes_different_values(
        self, template: HypothesisTemplate
    ) -> None:
        """Different param values produce different hashes."""
        h1 = Hypothesis(VALID_PARAMS, template)
        h2 = Hypothesis({**VALID_PARAMS, "link_capacity": 500}, template)
        assert h1.params_hash != h2.params_hash


class TestParamDefDataclass:
    def test_param_def_defaults(self) -> None:
        """ParamDef can be constructed with minimal args."""
        pd = ParamDef(name="x", type="int")
        assert pd.name == "x"
        assert pd.type == "int"
        assert pd.range is None
        assert pd.step is None
        assert pd.values is None
        assert pd.default is None
        assert pd.description == ""


class TestEnumValidation:
    def test_reject_invalid_enum_value(self, template: HypothesisTemplate) -> None:
        """Invalid enum value produces error."""
        params = {**VALID_PARAMS, "preset": "INVALID_POLICY"}
        h = Hypothesis(params, template)
        errors = h.validate()
        assert any("preset" in e for e in errors)
        assert any("INVALID_POLICY" in e for e in errors)


class TestFloatRangeValidation:
    def test_reject_float_out_of_range(self, template: HypothesisTemplate) -> None:
        """Float value out of range produces error."""
        params = {**VALID_PARAMS, "demand_scale": 99.9}
        h = Hypothesis(params, template)
        errors = h.validate()
        assert len(errors) == 1
        assert "demand_scale" in errors[0]

    def test_int_accepted_for_float_param(self, template: HypothesisTemplate) -> None:
        """An int value for a float param should be accepted."""
        params = {**VALID_PARAMS, "demand_scale": 5}
        h = Hypothesis(params, template)
        errors = h.validate()
        assert errors == []


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_hypothesis_is_invalid(tmp_path, value):
    path = tmp_path / "template.yml"
    path.write_text("params:\n  x: {type: float, range: [0, 10]}\n")
    assert HypothesisTemplate(path).validate_hypothesis({"x": value})


def test_unknown_parameter_type_is_rejected(tmp_path):
    path = tmp_path / "template.yml"
    path.write_text("params:\n  x: {type: arbitrary}\n")
    with pytest.raises(ValueError, match="unsupported type"):
        HypothesisTemplate(path)


@pytest.mark.parametrize(
    ("written", "message", "place"),
    [
        # A text where a list belongs is not a list of its characters.
        ("x: {type: enum, values: AB}", "enum values must be a nonempty list", "2:27"),
        # Flags are not bounds.
        ("x: {type: int, range: [false, true]}", "range must be two bounds", "2:25"),
        ("x: {type: float, range: [0, true]}", "range must be two bounds", "2:27"),
        ("x: {type: int, range: [1.0, 4]}", "each an integer", "2:25"),
        ("x: {type: int, range: [1, 4], step: 0.5}", "an integer above zero", "2:39"),
        ("x: {type: float, range: [4, 1]}", "range must not decrease", "2:27"),
        ("x: {type: float, range: [1, 2, 3]}", "range must be two bounds", "2:27"),
        ("x: {type: float, step: 0}", "step must be a finite number above", "2:26"),
        ("x: {type: enum, values: [A, A]}", "enum values must be distinct", "2:27"),
        ("x: {type: enum, values: [[A]]}", "finite numbers or single-line", "2:27"),
        ("x: {type: enum, values: [A], range: [0, 1]}", "takes no range", "2:6"),
        ("x: {type: int, description: [a]}", "description must be text", "2:31"),
        ("x: [int]", "a parameter is a map", "2:6"),
        # The model language refuses what YAML versions read differently.
        ("x: {type: enum, values: [on, off]}", "YAML 1.1 and 1.2", "2:28"),
        ("x: {type: int, range: [012, 20]}", "YAML 1.1 and 1.2", "2:26"),
        ("x: {type: int}\n  x: {type: float}", "duplicate YAML key 'x'", "3:6"),
        ("x: {type: int, default: null}", "null states nothing", "2:27"),
        # A default is a value the parameter takes.
        ("cap: {type: int, default: false}", "default: expected type int", "2:29"),
        ("x: {type: int, range: [1, 4], default: 5}", "default: value 5 out", "2:42"),
        # An integer is compared as an integer, never made a float.
        (f"x: {{type: int, range: [0, 4], default: {10**309}}}", "out of", "2:42"),
        (f"x: {{type: float, range: [0, {10**309}]}}", "each a finite", "2:27"),
        (f"x: {{type: float, step: {10**309}}}", "step must be a finite", "2:26"),
        ("x: {type: float, default: '1'}", "default: expected type float", "2:29"),
        ("x: {type: float, default: true}", "default: expected type float", "2:29"),
        ("x: {type: enum, values: [a], default: b}", "default: value 'b' not", "2:41"),
    ],
)
def test_a_template_is_read_as_written_or_refused_at_its_place(
    tmp_path, written, message, place
):
    path = tmp_path / "template.yml"
    path.write_text(f"params:\n  {written}\n")
    with pytest.raises(ValueError, match=message) as error:
        HypothesisTemplate(path)
    assert f"{path}:{place}" in str(error.value)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("false\n", "document must be a map"),
        ("params: {}\nseed: 1\n", "unknown keys: seed"),
        ("{}\n", "needs params"),
        ("params: [x]\n", "params must be a map"),
    ],
)
def test_a_template_holds_one_params_map(tmp_path, text, message):
    path = tmp_path / "template.yml"
    path.write_text(text)
    with pytest.raises(ValueError, match=message):
        HypothesisTemplate(path)


def test_quoted_flags_stay_text_and_numbers_keep_their_type(tmp_path):
    path = tmp_path / "template.yml"
    path.write_text(
        "params:\n"
        "  mode: {type: enum, values: ['on', 'off', 1, 2.5]}\n"
        "  n: {type: int, range: [1, 4], step: 1}\n"
        "  r: {type: float, range: [0, 1]}\n"
    )
    params = HypothesisTemplate(path).params
    assert params["mode"].values == ["on", "off", 1, 2.5]
    assert params["n"].range == (1, 4) and type(params["n"].range[0]) is int
    assert params["r"].range == (0.0, 1.0) and type(params["r"].range[0]) is float
