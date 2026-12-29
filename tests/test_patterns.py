"""Run every example of the modelling patterns page, and the limits it states."""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from netlab_model import Refused, ask, build_model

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


def planes(domain, **changes):
    """The documented planes without the fields for BGP, under another routing domain."""
    document = pattern("planes")
    nodes = document["network"]["nodes"]
    for node in nodes.values():
        del node["asn"]
        node.pop("ebgp_export", None)
    document["domains"]["wan"] = domain
    return {**document, **changes}


def delivered(document):
    run = netlab.run(build_model(document))
    return {
        name: sum(rate.amount for rate in run[name].cases[-1].delivered.values())
        for name in run
    }


def test_one_controller_over_the_planes_needs_no_bgp():
    (text,) = re.findall(r"```yaml\n(  wan:\n.*?)```", PAGE, re.DOTALL)
    document = planes(yaml.safe_load(text)["wan"])
    assert delivered(document) == {"drained": 160, "plane": 100, "site": 0}


def test_a_demand_inside_each_plane_is_refused_as_the_page_says():
    said = " ".join(re.findall(r"^> (.*)$", PAGE, re.MULTILINE))
    document = {
        "network": {
            "nodes": {"plane": {"count": 2, "nodes": {"S": {}, "T": {}}}},
            "links": {
                "long": {"ends": ["plane[$p]/S", "plane[$p]/T"], "capacity": 100}
            },
        },
        "domains": {
            "wan": {"nodes": "**", "forwarding": {"routing": "shortest_paths"}},
            "one": {"nodes": "plane[1]", "failure": {}},
        },
        "demands": {
            "plane": {"count": 2, "priority": 0},
            "plane[$p]": {
                "demands": {
                    "S-T": {
                        "source": "plane[$p]/S",
                        "destination": "plane[$p]/T",
                        "rate": 80,
                    }
                }
            },
        },
        "failures": {
            "plane-down": {"domains": "one"},
            "cut": {
                "links": {"link": "long", "from": "plane[1]/S", "to": "plane[1]/T"}
            },
        },
        "questions": {
            name: {"type": "placement", "demands": "**", "failures": name}
            for name in ("plane-down", "cut")
        },
    }
    document["questions"]["plane"] = document["questions"].pop("plane-down")
    with pytest.raises(Refused) as caught:
        ask(build_model(document), "plane")
    assert [refusal.message for refusal in caught.value.refusals] == [said]
    del document["questions"]["plane"]
    assert delivered(document) == {"cut": 80}
