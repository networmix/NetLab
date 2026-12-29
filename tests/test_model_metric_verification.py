"""Fresh model observations and report bindings checked with independent bounds."""

import json
import os
import re
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest
import yaml

from dev import verify_metrics
from dev.verify_metrics import diamond, verify_seeds, verify_subsets, verify_variants
from netlab import ModelJob, TimeSelection, read_run, run_jobs
from netlab.artifacts import fingerprint
from netlab.metrics.model import (
    EquipmentTotals,
    PlacementBandwidth,
    equipment_totals,
    placement_bandwidth,
)
from netlab.results import Quantity
from tests.record_samples import answer_of, viewed_cases_of


def test_verifier_exercises_the_weighted_sixteen_cut_population(tmp_path):
    # The 5-unit route has total weight 28 and the 3-unit route 10.
    # The weighted delivery is 170 out of 136*8 possible.
    assert verify_subsets(tmp_path) == {"cuts": 16, "weight": 136, "area": 5 / 32}


@pytest.mark.timeout(120)
def test_documented_live_verifier_publishes_the_checked_metrics(tmp_path):
    root = Path(__file__).resolve().parents[1]
    text = (root / "dev/METRICS_VERIFICATION.md").read_text()
    (block,) = re.findall(r"```bash\n(.*?)```", text, re.DOTALL)
    # The other lines name pytest suites. Running them here would recurse.
    (command,) = [
        line for line in block.splitlines() if " -m dev.verify_metrics " in line
    ]
    (tmp_path / "venv").symlink_to(
        Path(sys.executable).parent.parent, target_is_directory=True
    )
    (tmp_path / "dev").symlink_to(root / "dev", target_is_directory=True)
    # Keep the documented subprocess independent of pre-existing bytecode.
    pycache = tmp_path / "empty-cache"
    pycache.mkdir()
    result = subprocess.run(
        ["bash", "-eu"],
        cwd=tmp_path,
        input=command,
        capture_output=True,
        text=True,
        timeout=60,
        env={
            **os.environ,
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPYCACHEPREFIX": str(pycache),
        },
    )
    assert result.returncode == 0, result.stderr
    assert not any(pycache.iterdir())
    output = tmp_path / "build/live-metrics"
    report = json.loads((output / "verification.json").read_text())
    assert report["subsets"] == {"cuts": 16, "weight": 136, "area": 5 / 32}
    assert report["scale"] == {"scale": "3/8"}
    assert report["seeds"]["paired"]["n"] == 5
    rows = {
        "weighted-cuts",
        "scale",
        "priorities",
        "pairwise",
        "combine",
        "bidirectional",
        "baseline-only",
        "disconnected",
    } | {
        f"{design}-{seed}"
        for design in ("baseline", "upgraded", "lean")
        for seed in range(101, 106)
    }
    assert {path.name for path in output.glob("*.run.json")} == {
        f"{row}.run.json" for row in rows
    }


def test_verifier_exercises_the_discriminating_model_variants(tmp_path):
    # Each variant carries its separate hand calculation in the live checker.
    assert verify_variants(tmp_path)["variants"] == [
        "priorities",
        "pairwise",
        "combine",
        "bidirectional",
        "baseline-only",
        "disconnected",
    ]


@pytest.mark.timeout(120)
def test_verifier_reports_five_matched_seeds(tmp_path):
    # Each seed uses four equally weighted single-link cuts and a different
    # draw count. The checker derives the seed results and the paired t statistic.
    result = verify_seeds(tmp_path)
    assert result["seeds"] == result["paired"]["n"] == 5
    assert result["designs"] == ["baseline", "upgraded", "lean"]


def test_reopened_capture_and_equipment_pricing_hold_together(tmp_path):
    pytest.importorskip("netlab_sim.frontend")
    model = Path(__file__).parent / "data/models/timed_outage.yaml"
    document = yaml.safe_load(model.read_text(encoding="utf-8"))
    document["components"] = {
        "chassis": {"capex": 3, "power": 1.25, "power_max": 1.25},
        "optic": {"capex": 2.5, "power": 0.75, "power_max": 0.75},
    }
    for node in document["network"]["nodes"].values():
        node["hardware"] = {"component": "chassis"}
    document["network"]["links"]["wire"]["hardware"] = {"component": "optic"}
    job = ModelJob(
        "captures",
        document,
        tmp_path / "captures.run.json",
        workers=1,
        price_equipment=True,
        time_outputs=TimeSelection(tables_at=(Fraction(1, 2), 3)),
    )
    run_jobs([job])
    result = read_run(job.output)
    assert equipment_totals(result) == EquipmentTotals(Fraction(11), Fraction(4))
    (study,) = result["timed"].time_studies
    (observed,) = study.runs
    assert observed.lost == Quantity(Fraction(4), ("Gb/s", "s"))
    assert observed.stable_from == Quantity(Fraction(3), "s")
    captures = observed.tables_at
    assert captures is not None
    assert [(entry.instant, entry.status) for entry in captures] == [
        (Quantity(Fraction(1, 2), "s"), "recorded"),
        (Quantity(Fraction(3), "s"), "recorded"),
    ]
    wire = json.loads(job.output.read_text(encoding="utf-8"))
    assert [entry.table for entry in captures] == [
        entry["name"] for entry in wire["provenance"]["time_captures"]
    ]


def test_verification_does_not_replace_a_report_after_a_failed_check(
    tmp_path, monkeypatch
):
    # A previous complete summary survives an oracle rejecting a fresh result.
    report = tmp_path / "verification.json"
    report.write_bytes(b'{"subsets": {"area": 0.15625}}\n')
    monkeypatch.setattr("sys.argv", ["verify_metrics", "--output", str(tmp_path)])

    def failed_variant(_):
        raise AssertionError("independent value disagrees")

    monkeypatch.setattr(verify_metrics, "verify_variants", failed_variant)
    with pytest.raises(AssertionError, match="independent value disagrees"):
        verify_metrics.main()
    assert report.read_bytes() == b'{"subsets": {"area": 0.15625}}\n'


def test_fresh_results_preserve_exact_units_and_reference_accounting(tmp_path):
    doc = diamond()
    doc["units"]["resolution"] = 1 / 256
    doc["network"]["links"] = {
        "ab": {"ends": ["A", "B"], "capacity": 600},
        "bd": {"ends": ["B", "D"], "capacity": 600},
    }
    doc["demands"]["d"]["rate"] = 601
    doc["failures"] = {
        "mix": {
            "modes": [
                {"weight": 1, "failures": []},
                {"weight": 1, "failures": [{"links": "bd"}]},
                {"weight": 2, "failures": [{"nodes": "D"}]},
            ]
        }
    }
    doc["questions"]["placement"]["failures"] = ["mix"]
    job = ModelJob(
        "units", doc, tmp_path / "units.json", names=("placement",), workers=1
    )
    result = run_jobs([job])[job.row]
    record = json.loads(job.output.read_text(encoding="utf-8"))
    answer = answer_of(record, "placement")
    assert answer["q"] == "1/256" and answer["rate_unit"] == "Gb/s"
    cases = {
        tuple(tuple(cause["element"].items()) for cause in case["causes"]): case
        for case in viewed_cases_of(record, "placement")
    }

    def demand(offered, delivered, capacity, path, excused):
        return [
            {
                "demand": "d",
                "offered_units": offered,
                "delivered_units": delivered,
                "lost_capacity_units": capacity,
                "lost_path_units": path,
                "excused_units": excused,
            }
        ]

    # 601 * 256 offered and 600 * 256 delivered when healthy, with one Gb/s
    # lost to capacity. The cut loses all 601 to path. A failed endpoint
    # instead removes all 601 from the offer and records them as excused.
    assert cases[()]["demands"] == demand(153856, 153600, 256, 0, 0)
    assert cases[((("link", "bd"),),)]["demands"] == demand(153856, 0, 0, 153856, 0)
    assert cases[((("node", "D"),),)]["demands"] == demand(0, 0, 0, 0, 153856)
    # Only the actual 1/4 chance of the healthy case contributes to the area.
    p = (Fraction(1, 4), Fraction(1, 2))
    assert placement_bandwidth(
        read_run(job.output), "placement", probabilities=p
    ) == PlacementBandwidth(
        Fraction(600),
        "Gb/s",
        0.25,
        {p[0]: 1.0, p[1]: 0.0},
        None,
    )
    outcome = result["placement"]
    assert [case.delivered["d"].amount for case in outcome.cases] == [600, 0, 0]
    answer["result"]["studies"][0]["cases"][1]["readings"].pop("demand.delivered_units")
    (question,) = record["questions"]
    question["expected"]["answer_sha256"] = fingerprint(
        question["observation"]["document"]
    )
    record.pop("content_sha256")
    record["content_sha256"] = fingerprint(record)
    job.output.write_text(json.dumps(record), encoding="utf-8")
    # A case without its readings fails NetLab-Model's check of the document.
    with pytest.raises(
        ValueError,
        match="Question 'placement': answers /answers/0/result/studies/0/cases/1",
    ):
        read_run(job.output)


@pytest.mark.parametrize(
    "levels", ["0.9", [True], [0], [1.5], [float("nan")], [None], 0.9]
)
def test_placement_bandwidth_takes_stated_levels_in_the_unit_interval(tmp_path, levels):
    source = Path(__file__).parent / "data/models/placement_diamond.yaml"
    job = ModelJob("levels", source, tmp_path / "levels.json", names="cut", workers=1)
    result = run_jobs([job])[job.row]
    assert placement_bandwidth(result, "cut", probabilities=(1,)) is not None
    with pytest.raises(ValueError, match=r"levels in \(0, 1\]"):
        placement_bandwidth(result, "cut", probabilities=levels)
    with pytest.raises(TypeError, match="probabilities"):
        placement_bandwidth(result, "cut")  # pyright: ignore[reportCallIssue]
