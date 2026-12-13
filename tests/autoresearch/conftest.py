"""Shared fixtures for autoresearch tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from netlab.autoresearch.hypothesis import HypothesisTemplate

DATA_DIR = Path(__file__).parent / "data"


@pytest.fixture
def sample_template_path() -> Path:
    """Path to the sample hypothesis_template.yml fixture."""
    return DATA_DIR / "hypothesis_template.yml"


@pytest.fixture
def sample_template(sample_template_path: Path) -> HypothesisTemplate:
    """Parsed HypothesisTemplate from the sample fixture."""
    return HypothesisTemplate(sample_template_path)
