"""Check the source tree with the same package boundary as the wheel."""

from importlib.metadata import PackagePath, PathDistribution
from pathlib import Path
from unittest.mock import Mock

from dev.check_distributions import check_public_boundary


def test_ui_uses_the_public_sdk():
    root = Path(__file__).resolve().parents[1]
    checkout = PathDistribution(root / "netlab.dist-info")
    files = []
    for package in ("netlab", "netlab_ui"):
        for path in (root / package).rglob("*.py"):
            entry = PackagePath(path.relative_to(root))
            entry.dist = checkout
            files.append(entry)
    check_public_boundary(Mock(files=files))
