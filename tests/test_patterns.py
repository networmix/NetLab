"""Run every example of the modelling patterns page, and the limits it states."""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from netlab_model import build_model

import netlab

ROOT = Path(__file__).resolve().parents[1]
PAGE = (ROOT / "docs/patterns.md").read_text(encoding="utf-8")
COMMANDS = re.findall(r"```bash\n(.*?)```", PAGE, re.DOTALL)
OUTPUTS = re.findall(r"```text\n(.*?)```", PAGE, re.DOTALL)
MODELS = dict(re.findall(r"cat > (\w+)\.yaml <<'YAML'\n(.*?)YAML\n", PAGE, re.DOTALL))


@pytest.mark.parametrize(
    ("command", "output"), list(zip(COMMANDS, OUTPUTS, strict=True))
)
def test_documented_pattern(tmp_path, command, output):
    python_path = [str(Path(netlab.__file__).resolve().parents[1])]
    python_path += filter(None, [os.environ.get("PYTHONPATH")])
    result = subprocess.run(
        ["bash", "-eu"],
        cwd=tmp_path,
        env={
            **os.environ,
            "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}",
            "PYTHONPATH": os.pathsep.join(python_path),
        },
        input=command,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.stdout == output, result.stderr


def pattern(name):
    return yaml.safe_load(MODELS[name])


def lost(document, question):
    answer = netlab.run(build_model(document), names=f"/{question}")[question]
    reading = answer.cases[1]
    return {
        name: rate.amount - reading.delivered[name].amount
        for name, rate in reading.offered.items()
    }


def test_a_service_node_is_not_a_way_between_its_sites():
    document = pattern("sites")
    document["failures"]["east-down"] = {"links": "to-west"}
    assert lost(document, "one-site") == {"movable": 0, "resident": 80}
    for link in ("at-east", "at-west"):
        document["network"]["links"][link]["capacity"] = 1000
    assert sum(lost(document, "one-site").values()) == 10


def test_a_data_centre_as_the_destination_hides_its_own_failure():
    document = pattern("lookup")
    document["failures"]["backbone"] = {"nodes": ["DC1", "DC2"], "any": "all"}
    assert lost(document, "service") == {"to-records": 30}
    document["demands"]["to-records"]["destination"] = "DC1"
    assert lost(document, "service") == {"to-records": 0}


def test_tools_priority_decides_who_loses_the_same_total():
    document = pattern("tools")
    assert lost(document, "last") == {"users": 20, "tools-last": 1}
    assert lost(document, "first") == {"users": 21, "tools-first": 0}
    document["failures"]["cut"] = {"nodes": "B"}
    answer = netlab.run(build_model(document), names="/last")["last"]
    assert answer.verdict == "held"
