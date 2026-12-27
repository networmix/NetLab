"""Run the tests of the browser modules that need no browser."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

TESTS = Path(__file__).parent / "pages"
MODULES = sorted(path.name for path in TESTS.glob("*.test.mjs"))


@pytest.mark.parametrize("name", MODULES)
def test_modules(name):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js runs the browser modules, and it is not installed")
    done = subprocess.run(
        [node, "--test", str(TESTS / name)],
        env={**os.environ, "NETLAB_PYTHON": sys.executable},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stdout + done.stderr
