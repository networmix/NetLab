"""Exercise the documented composition of built-in and caller-supplied steps."""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import netlab

ROOT = Path(__file__).resolve().parents[1]


def test_documented_composed_recipe(tmp_path: Path):
    source = Path("tests/data/models/placement_diamond.yaml")
    (tmp_path / source).parent.mkdir(parents=True)
    shutil.copyfile(ROOT / source, tmp_path / source)

    cli = (ROOT / "docs/cli.md").read_text(encoding="utf-8")
    (geography,) = re.findall(
        r"cat > build/cli/recipes/metro\.yaml <<'YAML'\n(.*?)\nYAML", cli, re.DOTALL
    )
    recipe_dir = tmp_path / "build/cli/recipes"
    recipe_dir.mkdir(parents=True)
    (recipe_dir / "metro.yaml").write_text(geography + "\n", encoding="utf-8")

    guide = (ROOT / "docs/python.md").read_text(encoding="utf-8")
    example = guide.split("## Compose recipe steps\n", 1)[1]
    (code,) = re.findall(r"```python\n(.*?)```", example, re.DOTALL)
    script = tmp_path / "compose_steps.py"
    script.write_text(code, encoding="utf-8")
    assert netlab.__file__ is not None
    package_root = Path(netlab.__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-B", str(script)],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(package_root)},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == "10 Gb/s\n"


def test_documented_second_study(tmp_path: Path):
    shutil.copytree(ROOT / "docs/examples/study", tmp_path / "docs/examples/study")
    guide = (ROOT / "docs/python.md").read_text(encoding="utf-8")
    example = guide.split("### Set a second study beside the first\n", 1)[1]
    example = example.split("### Build a server on these functions\n", 1)[0]
    blocks = re.findall(r"```(bash|python|text)\n(.*?)```", example, re.DOTALL)
    assert [kind for kind, _ in blocks] == ["bash", "python", "text", "python", "text"]
    assert netlab.__file__ is not None
    package_root = Path(netlab.__file__).resolve().parents[1]

    def run(arguments, script):
        return subprocess.run(
            [*arguments, script],
            cwd=tmp_path,
            env={
                **os.environ,
                "PYTHONPATH": str(package_root),
                "PYTHON": sys.executable,
            },
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        ).stdout

    netlab_command = 'netlab() { "$PYTHON" -B -m netlab.cli "$@"; }\n'
    run(["bash", "-ec"], netlab_command + blocks[0][1])
    for (_, code), (_, printed) in (blocks[1:3], blocks[3:5]):
        assert run([sys.executable, "-B", "-c"], code) == printed
