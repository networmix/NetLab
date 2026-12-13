"""Fresh model observations and report bindings checked with independent bounds."""

import json
import os
import re
import subprocess
import sys
from copy import deepcopy
from fractions import Fraction
from pathlib import Path

import pytest

from dev import verify_metrics
from dev.verify_metrics import diamond, verify_seeds, verify_subsets, verify_variants
from netlab.jobs import ModelJob, run_jobs
from netlab.metrics.model import PlacementBandwidth, placement_bandwidth
from tests.record_samples import answer_of


def test_verifier_exercises_the_weighted_sixteen_cut_population(tmp_path):
    # The 5-unit route has total weight 28 and the 3-unit route 10.
    # The weighted delivery is 170 out of 136*8 possible.
    assert verify_subsets(tmp_path) == {"cuts": 16, "weight": 136, "area": 5 / 32}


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
    result = subprocess.run(
        ["bash", "-eu"],
        cwd=tmp_path,
        input=command,
        capture_output=True,
        text=True,
        timeout=20,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    assert result.returncode == 0, result.stderr
    report = json.loads((tmp_path / "build/live-metrics/verification.json").read_text())
    assert report["subsets"] == {"cuts": 16, "weight": 136, "area": 5 / 32}
    assert report["scale"] == {"scale": "3/8"}
    assert report["seeds"]["paired"]["n"] == 5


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


def test_verifier_reports_five_matched_seeds(tmp_path):
    # Each seed uses four equally weighted single-link cuts and a different
    # draw count. The checker derives the seed results and the paired t statistic.
    result = verify_seeds(tmp_path)
    assert result["seeds"] == result["paired"]["n"] == 5
    assert result["designs"] == ["baseline", "upgraded", "lean"]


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
    record = run_jobs([job])[job.row]
    answer = answer_of(record, "placement")
    assert answer["q"] == "1/256" and answer["rate_unit"] == "Gb/s"
    (study,) = answer["result"]["studies"]
    cases = {
        tuple(tuple(cause["element"].items()) for cause in case["causes"]): case
        for case in study["cases"]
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
        record, "placement", probabilities=p
    ) == PlacementBandwidth(
        Fraction(600),
        "Gb/s",
        0.25,
        {p[0]: 1.0, p[1]: 0.0},
        None,
    )
    incomplete = deepcopy(record)
    incomplete_answer = answer_of(incomplete, "placement")
    incomplete_answer["result"]["studies"][0]["cases"][1].pop("demands")
    # A case without its readings fails NetLab-Model's check of the document.
    with pytest.raises(
        ValueError,
        match="^Question 'placement': answers /answers/0/result/studies/0/cases/1",
    ):
        placement_bandwidth(incomplete, "placement", probabilities=())


@pytest.mark.parametrize(
    "levels", ["0.9", [True], [0], [1.5], [float("nan")], [None], 0.9]
)
def test_placement_bandwidth_takes_stated_levels_in_the_unit_interval(levels):
    # Checked before the record is read: no level is assumed or skipped.
    with pytest.raises(ValueError, match=r"levels in \(0, 1\]"):
        placement_bandwidth({}, "q", probabilities=levels)
    with pytest.raises(TypeError, match="probabilities"):
        placement_bandwidth({}, "q")  # pyright: ignore[reportCallIssue]
