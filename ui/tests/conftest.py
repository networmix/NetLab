"""Find the helpers that tests share, also when only the wheel is importable."""

import shutil
import sys
from importlib.resources import files
from pathlib import Path

import pytest

# Last on the path, so that an installed NetLab is not replaced by the checkout.
sys.path.append(str(Path(__file__).resolve().parents[2]))


@pytest.fixture(scope="module")
def client_modules(tmp_path_factory):
    """Keep the relative import from quantity.js to the shared JSON file."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js runs the client modules, and it is not installed")
    root = tmp_path_factory.mktemp("client")
    modules = root / "netlab_ui" / "static"
    shutil.copytree(str(files("netlab_ui").joinpath("static")), modules)
    (modules / "package.json").write_text('{"type": "module"}')
    (root / "netlab").mkdir()
    (root / "netlab" / "quantity.json").write_bytes(
        files("netlab").joinpath("quantity.json").read_bytes()
    )
    return node, modules
