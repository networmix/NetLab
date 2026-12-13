"""Check the square-mesh fixture and research template."""

from __future__ import annotations

from pathlib import Path

from netlab.autoresearch.hypothesis import HypothesisTemplate, ParamDef


class TestSampleTemplate:
    """Verify the sample hypothesis_template.yml fixture."""

    def test_template_path_exists(self, sample_template_path: Path) -> None:
        assert sample_template_path.exists()

    def test_template_has_four_params(
        self, sample_template: HypothesisTemplate
    ) -> None:
        params = sample_template.params
        assert len(params) == 4

    def test_template_param_names(self, sample_template: HypothesisTemplate) -> None:
        params = sample_template.params
        assert set(params.keys()) == {
            "link_capacity",
            "preset",
            "demand_volume",
            "seed",
        }

    def test_link_capacity_param(self, sample_template: HypothesisTemplate) -> None:
        p = sample_template.params["link_capacity"]
        assert isinstance(p, ParamDef)
        assert p.type == "int"
        assert p.range == (100.0, 1000.0)
        assert p.step == 100.0
        assert p.default == 400

    def test_flow_policy_param(self, sample_template: HypothesisTemplate) -> None:
        p = sample_template.params["preset"]
        assert isinstance(p, ParamDef)
        assert p.type == "enum"
        assert p.values == ["SHORTEST_PATHS_ECMP"]
        assert p.default == "SHORTEST_PATHS_ECMP"

    def test_demand_volume_param(self, sample_template: HypothesisTemplate) -> None:
        p = sample_template.params["demand_volume"]
        assert isinstance(p, ParamDef)
        assert p.type == "float"
        assert p.range == (1000.0, 100000.0)
        assert p.step == 1000.0
        assert p.default == 10000.0

    def test_seed_param(self, sample_template: HypothesisTemplate) -> None:
        p = sample_template.params["seed"]
        assert isinstance(p, ParamDef)
        assert p.type == "int"
        assert p.range == (1.0, 1000.0)
        assert p.step == 1.0
        assert p.default == 42

    def test_all_params_have_descriptions(
        self, sample_template: HypothesisTemplate
    ) -> None:
        for name, p in sample_template.params.items():
            assert p.description, f"Parameter {name} has no description"
