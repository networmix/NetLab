"""Run the external skill's examples with the public CLI and SDK."""

import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

import netlab
from netlab import read_run
from netlab._added_capacity import FIELDS

ROOT = Path(__file__).resolve().parents[1]
DESIGNS = ("shared", "upgraded", "rerouted")
USABLE = {"usable": True, "reason": None, "message": None}


def _blocks(language):
    skill = (ROOT / "skills/netlab/SKILL.md").read_text(encoding="utf-8")
    return re.findall(rf"^```{language}\n(.*?)^```$", skill, re.MULTILINE | re.DOTALL)


@pytest.fixture
def project(tmp_path):
    assert not tmp_path.is_relative_to(ROOT)
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    shared = readme.split("<<'YAML'\n", 1)[1].split("\nYAML\n", 1)[0] + "\n"
    plans = tmp_path / "plans"
    plans.mkdir()
    for design, model in zip(
        DESIGNS,
        (
            shared,
            shared.replace("capacity: 100", "capacity: 200"),
            shared.replace("via: south-route", "via: bypass"),
        ),
        strict=True,
    ):
        (plans / f"{design}.yaml").write_text(model, encoding="utf-8")
    origin = _python(tmp_path, "-c", "import netlab; print(netlab.__file__)")
    assert Path(origin.stdout.strip()).resolve() == Path(netlab.__file__).resolve()
    return tmp_path


def _python(cwd, *args, status=0):
    package_root = str(Path(netlab.__file__).resolve().parents[1])
    env = {**os.environ, "PYTHONPATH": package_root}
    result = subprocess.run(
        [sys.executable, "-B", *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    assert result.returncode == status, result.stderr
    return result


def _cli(cwd, command, status=0):
    executable, *args = shlex.split(command)
    assert executable == "netlab"
    result = _python(cwd, "-m", "netlab.cli", *args, status=status)
    reply = json.loads(result.stdout)
    assert set(reply) == {"schema", "command", "ok", "data", "issues"}
    assert reply["schema"] == "netlab-cli/1" and reply["command"] == args[1]
    assert reply["ok"] is (status == 0)
    if status:
        assert reply["issues"] and result.stderr
        assert "Traceback" not in result.stderr
    else:
        assert reply["issues"] == []
    return reply


def _paired(baseline, variant, unit=None):
    def amount(value):
        return {"exact": f"{value}/1", "approx": value, "unit": unit}

    return {
        "baseline": {"status": "observed", "value": amount(baseline)},
        "variant": {"status": "observed", "value": amount(variant)},
        "delta": amount(variant - baseline),
        **USABLE,
    }


@pytest.mark.timeout(120)
def test_cli_workflow(project):
    models, recipes, _ = _blocks("sh")
    check, run, inspect = models.splitlines()
    check_recipe, build = recipes.splitlines()
    traffic, recipe = _blocks("yaml")
    (project / "metro.yaml").write_text(traffic, encoding="utf-8")
    (project / "metro.yml").write_text(
        (project / "plans/shared.yaml").read_text() + "\n" + recipe, encoding="utf-8"
    )

    preview = _cli(project, check)["data"]
    assert {q["name"] for q in preview["questions"]} == {"single-link", "duct-cut"}
    primary_only = check_recipe.split(" --input ", 1)[0]
    denied = _cli(project, primary_only, status=2)
    assert denied["data"] is None
    issue = denied["issues"][0]
    assert issue["rule"] == "input-access"
    place = project / issue["places"][-1]["source"]
    assert place.resolve() == (project / "metro.yaml").resolve()
    generated = _cli(project, check_recipe)["data"]
    assert generated["questions"] == preview["questions"]
    assert not list(project.rglob("*.run.json"))
    restricted_build = build.replace(
        " --input metro.yaml", " --input plans/shared.yaml"
    ).replace("--output-dir records", "--output-dir restricted-records")
    denied = _cli(project, restricted_build, status=2)
    assert denied["data"] is None
    assert "metro.yaml" in denied["issues"][0]["message"]
    assert not (project / "restricted-records/metro.run.json").exists()

    rows = {row["row"]: row for row in _cli(project, run)["data"]["rows"]}
    assert set(rows) == set(DESIGNS)
    shared = _cli(project, inspect)["data"]
    assert shared["content_sha256"] == rows["shared"]["content_sha256"]
    assert shared["question"]["verdict"] == "violated"
    case = shared["case"]
    assert (case["ref"]["offset"], case["ref"]["study"]) == (1, "duct-down")
    assert case["causes"] == [
        {
            "failure": "duct-down",
            "effect": "down",
            "element": {"kind": "physical", "address": "duct"},
            "ref": {"kind": "physical", "id": "duct"},
            "direction": None,
        }
    ]
    (demand,) = case["demands"]["value"]
    assert demand["offered"] == {"exact": "80/1", "approx": 80, "unit": "Gb/s"}
    assert demand["delivered"] == {"exact": "0/1", "approx": 0, "unit": "Gb/s"}
    assert case["topology"]["effects"]["down"]["wires"] == [
        ["a", "DC1", "PoP1"],
        ["b", "DC1", "PoP2"],
    ]

    (built,) = _cli(project, build)["data"]["rows"]
    assert (built["row"], built["status"]) == ("metro", "completed")
    for design, healthy, delivered, down in (
        ("shared", 80, 0, ("a", "b")),
        ("upgraded", 80, 0, ("a", "b")),
        ("rerouted", 80, 80, ("a",)),
        ("metro", 60, 0, ("a", "b")),
    ):
        row = read_run(project / "records" / f"{design}.run.json")
        assert row.status == "completed"
        assert row["single-link"].verdict == "held"
        cut = row["duct-cut"]
        assert cut.verdict == ("held" if delivered else "violated")
        for outcome, rates in (
            (row["single-link"], [healthy, healthy]),
            (cut, [healthy, delivered]),
        ):
            deliveries = [case.delivered["sync"] for case in outcome.cases]
            assert [(d.amount, d.unit) for d in deliveries] == [
                (rate, "Gb/s") for rate in rates
            ]
        failed = cut.cases[1]
        assert tuple(link["link"] for link in failed.down["links"]) == down

    mixed = project / "mixed"
    mixed.mkdir()
    source = (project / "plans/rerouted.yaml").read_text(encoding="utf-8")
    (mixed / "good.yaml").write_text(source, encoding="utf-8")
    (mixed / "invalid.yaml").write_text(
        source.replace("capacity: 100", "capacity: -1", 1), encoding="utf-8"
    )
    run_mixed = _cli(
        project, "netlab --json run mixed --output-dir mixed-records", status=1
    )
    assert {r["row"]: r["status"] for r in run_mixed["data"]["rows"]} == {
        "good": "completed",
        "invalid": "refused",
    }
    good = read_run(project / "mixed-records/good.run.json")
    assert good["duct-cut"].cases[1].delivered["sync"].amount == 80
    inspect_invalid = "netlab --json inspect mixed-records/invalid.run.json"
    refused = _cli(project, inspect_invalid)["data"]
    assert refused["status"] == "refused"
    issue = refused["issues"][0]
    assert issue["rule"] == "range"
    assert Path(issue["places"][0]["source"]).name == "invalid.yaml"


@pytest.mark.timeout(120)
def test_reopened_study(project):
    (source,) = _blocks("python")
    (project / "study.py").write_text(source, encoding="utf-8")
    _, _, commands = _blocks("sh")
    start, reopen, compare = commands.splitlines()
    python, *start_args = shlex.split(start)
    assert python == "python"
    digest = _python(project, *start_args).stdout.strip()
    study = project / "study"
    saved = {path: path.read_bytes() for path in study.iterdir()}
    plan = study / "plan.json"
    assert set(saved) == {plan, *(study / f"{name}.run.json" for name in DESIGNS)}
    assert digest == hashlib.sha256(saved[plan]).hexdigest()
    retry = _python(project, *start_args, status=1)
    assert "FileExistsError" in retry.stderr
    assert {path: path.read_bytes() for path in study.iterdir()} == saved
    python, *reopen_args = shlex.split(reopen.replace("DIGEST", digest))
    assert python == "python"
    restarted = _python(project, *reopen_args)
    assert json.loads(restarted.stdout) == {
        "gain": {"estimate": 1.0, "conclusion": "not established"},
        "healthy": ["80", "Gb/s"],
        "after_cut": ["0", "Gb/s"],
        "wires_over_duct": [["a", "DC1", "PoP1"], ["b", "DC1", "PoP2"]],
    }
    compare_cli = compare.replace("DIGEST", digest)
    checked = _cli(project, compare_cli)["data"]
    # The rerouted design keeps 80 Gb/s after the cut, and no design has a price.
    for pair, gain in zip(checked["pairs"], (0, 80), strict=True):
        added = {field: pair.pop(field) for field in FIELDS}
        assert added["added_mean_delivery"]["value"]["approx"] == gain
        assert added["added_capex"]["status"] == "no prices"
    assert checked["pairs"] == [
        {
            "baseline": "shared",
            "variant": "upgraded",
            "metrics": {
                "delivered": _paired(80, 80, "Gb/s"),
                "bac.area": _paired(0, 0),
                "bac.bw_at_100": _paired(0, 0),
            },
            "claims": {},
            # Every design offers 80 Gb/s with nothing failed.
            "offered_load": "same_total",
        },
        {
            "baseline": "shared",
            "variant": "rerouted",
            "metrics": {
                "delivered": _paired(80, 80, "Gb/s"),
                "bac.area": _paired(0, 1),
                "bac.bw_at_100": _paired(0, 1),
            },
            "claims": {"gain": USABLE},
            "offered_load": "same_total",
        },
    ]
    areas = {
        row["row"]: row["readings"]["bac"]["value"]["area"]["exact"]
        for row in checked["rows"]
    }
    assert areas == {"shared": "0/1", "upgraded": "0/1", "rerouted": "1/1"}
    gain = checked["claims"]["gain"]
    assert gain["n"] == 1 and gain["estimate"] == 1.0
    assert gain["p"] is gain["p_adj"] is None
    assert gain["conclusion"] == "not established"

    wrong_digest = ("0" if digest[0] != "0" else "1") + digest[1:]
    refused = _cli(project, compare.replace("DIGEST", wrong_digest), status=2)
    assert refused["data"] is None and "SHA-256" in refused["issues"][0]["message"]
    partial_grants = compare_cli.removesuffix(" --input plans/rerouted.yaml")
    refused = _cli(project, partial_grants, status=2)
    assert refused["data"] is None
    assert "rerouted.yaml" in refused["issues"][0]["message"]
    with pytest.raises(ValueError, match=r"(?i)authoriz|permission|grant"):
        netlab.read_plan(plan, expected_sha256=digest)
    changed = project / "plans/shared.yaml"
    changed.write_bytes(changed.read_bytes() + b"\n# Same network, changed revision\n")
    refused = _cli(project, compare_cli, status=2)
    assert refused["data"] is None and "shared.yaml" in refused["issues"][0]["message"]
    row = _cli(project, "netlab --json inspect study/shared.run.json")["data"]
    assert row["status"] == "completed"
    assert {path: path.read_bytes() for path in study.iterdir()} == saved

    changed.rename(changed.with_suffix(".unavailable"))
    unpinned = netlab.read_plan(plan)
    assert unpinned.report["axis"] == "design"
    assert unpinned.report["baseline"] == "shared"
    assert tuple(row.row for row in unpinned.rows) == DESIGNS
    records = {name: read_run(study / f"{name}.run.json") for name in DESIGNS}
    with pytest.raises(ValueError, match=r"independent.*digest"):
        netlab.compare(unpinned, records)
