"""One short answer in the command line, its JSON and Python."""

from __future__ import annotations

import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import netlab_model as nm
import pytest
import yaml

import netlab
from netlab import ModelJob, read_run, run_jobs, write_plan
from netlab.artifacts import fingerprint
from netlab.cli import main
from netlab.metrics.model import placement_bandwidth
from netlab.views import summary_text, summary_view
from tests.record_samples import answer_text

MODELS = Path(__file__).parent / "data/models"
RECIPE = "model: start.yaml\nrecipe:\n  - geography: {file: metro.yaml}\n"


def _question(summary, name):
    (question,) = [item for item in summary["questions"] if item["name"] == name]
    return question


def test_one_record_gives_the_same_numbers_everywhere(tmp_path, capsys):
    names = ("under_cut", "margin_m3", "sampled_links")
    argv = ["run", str(MODELS / "failover.yaml"), "--output-dir", str(tmp_path)]
    for name in names:
        argv += ["--question", name]
    main(argv)
    shown = capsys.readouterr().out
    path = tmp_path / "failover.run.json"
    run = read_run(path)
    summary = summary_view(run)
    text = summary_text(summary)
    assert shown == f"{text}\n  {path}\n"

    main([*argv, "--json"])
    (row,) = json.loads(capsys.readouterr().out)["data"]["rows"]
    main(["inspect", str(path)])
    assert capsys.readouterr().out == f"{text}\n"
    main(["inspect", str(path), "--json"])
    inspected = json.loads(capsys.readouterr().out)["data"]
    wire = json.loads(json.dumps(summary))
    assert row["summary"] == inspected["summary"] == wire

    # With m2 cut, 70 of 100 Gb/s arrive. The healthy case has no weight.
    (study,) = _question(summary, "under_cut")["studies"]
    assert study["healthy"]["delivered"]["exact"] == "100/1"
    assert study["worst"]["delivered"]["exact"] == "70/1"
    assert study["worst"]["lost_share"]["exact"] == "3/10"
    assert study["worst"]["ref"]["offset"] == 1
    assert study["violated"]["case_count"] == 1
    # The summary and the metric functions read one curve.
    (drawn,) = _question(summary, "sampled_links")["studies"]
    curve = placement_bandwidth(run, "sampled_links", probabilities=(0.9,))
    assert Fraction(drawn["area"]["exact"]) == Fraction(curve.area)
    (level,) = drawn["bandwidth_shares"]
    assert level["share"]["approx"] == curve.bandwidth_shares[0.9]
    # The case that the line names opens with inspect.
    offset = drawn["worst"]["ref"]["offset"]
    main(["inspect", str(path), "--question", "sampled_links", "--case", str(offset)])
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == f"sampled_links case {offset} under any-link, 1 of 16 draws"
    assert lines[1] == "  delivered 10 of 100 Gb/s (lost 90%)"


def test_the_worst_case_has_the_greatest_loss_and_a_positive_weight():
    run = netlab.run(nm.read_model(MODELS / "failover.yaml"), names="exact_links")
    (study,) = _question(summary_view(run), "exact_links")["studies"]
    losses = [
        sum(
            case.offered[name].amount - case.delivered[name].amount
            for name in case.offered
        )
        for case in run["exact_links"].cases
        if case.weight > 0
    ]
    assert Fraction(study["worst"]["lost"]["exact"]) == max(losses)


def test_several_failure_studies_are_each_named():
    run = netlab.run(nm.read_model(MODELS / "delay_bound.yaml"), names="two_sets")
    studies = _question(summary_view(run), "two_sets")["studies"]
    assert [study["name"] for study in studies] == ["cle-once", "pit-once"]
    first, second = answer_text(run, "two_sets")
    assert first.startswith("under cle-once: ")
    assert second.startswith("under pit-once: ")


def test_a_number_that_the_answer_lacks_is_not_shown():
    run = netlab.run(
        nm.read_model(MODELS / "failover.yaml"), names=("healthy", "no_draws")
    )
    assert answer_text(run, "healthy") == ["healthy 100 Gb/s"]
    (line,) = answer_text(run, "no_draws")
    assert "BW@" not in line and "worst" not in line
    assert line.endswith("no BAC: Failure study has no positively weighted cases")


@pytest.fixture
def study(tmp_path):
    """Two designs in three pairs: the variant offers and delivers 1 more."""
    document = yaml.safe_load((MODELS / "placement_diamond.yaml").read_text())
    report = {
        "metrics": ["delivered", "bac"],
        "placement": "cut",
        "axis": "design",
        "baseline": "old",
        "failure_study": "cut-bd",
        "bw_levels": [0.9],
    }
    jobs = []
    for seed, rate in enumerate((4, 6, 9)):
        for design in ("old", "new"):
            document["demands"]["d"]["rate"] = rate + (design == "new")
            source = tmp_path / f"{design}{seed}.yaml"
            source.write_text(yaml.safe_dump(document))
            jobs.append(
                ModelJob(
                    f"{design}{seed}",
                    source,
                    tmp_path / f"{design}{seed}.run.json",
                    names="cut",
                    coordinates={"design": design, "seed": seed},
                )
            )
    return jobs, report


def test_a_comparison_without_claims_gives_medians_only(study):
    jobs, report = study
    batch = run_jobs(jobs, processes=2)
    result = netlab.compare(jobs, batch, report=report)
    summary = summary_view(result, rows=jobs, report=report)
    delivered = summary["metrics"][0]
    assert [cell["median"]["exact"] for cell in delivered["variants"]] == ["6/1", "7/1"]
    assert delivered["post_hoc"] and summary["claims"] == {}
    lines = summary_text(summary).splitlines()
    assert lines[0].split() == ["median,", "3", "pairs", "old", "new"]
    assert lines[1].split() == ["healthy", "delivery,", "Gb/s", "6", "7"]
    assert lines[-1] == "  descriptive: no claims were declared"
    assert "interval" not in summary_text(summary)
    with pytest.raises(ValueError, match="needs its rows and report"):
        summary_view(result)


def test_a_declared_comparison_reads_the_same_from_the_command(study, tmp_path, capsys):
    jobs, report = study
    report |= {
        "claims": {
            "gain": {
                "variant": "new",
                "metric": "delivered",
                "normalization": "ratio",
            }
        },
        "family": ["gain"],
        "significance": 0.05,
    }
    jobs = [
        ModelJob(
            job.row,
            job.model,
            job.output,
            coordinates=job.coordinates,
            names=job.names,
            **netlab.readings(report),
        )
        for job in jobs
    ]
    batch = run_jobs(jobs, processes=2, report=report)
    plan = tmp_path / "plan.json"
    digest = write_plan(plan, batch.study)
    result = netlab.compare(batch.study, batch)
    summary = summary_view(result, rows=jobs, report=report)
    claim = summary["claims"]["gain"]
    assert f"×{claim['estimate']:.4g}" in claim["text"]
    assert "95% interval" in claim["text"]
    argv = ["compare", str(plan), *(str(job.output) for job in jobs)]
    argv += ["--plan-sha256", digest]
    for job in jobs:
        argv += ["--input", str(job.model)]
    main(argv)
    assert capsys.readouterr().out == f"{summary_text(summary)}\n"
    main([*argv, "--json"])
    data = json.loads(capsys.readouterr().out)["data"]
    assert data["summary"] == json.loads(json.dumps(summary))


def test_progress_goes_to_stderr_and_the_answer_to_stdout(tmp_path, capsys):
    source = str(MODELS / "drawn_time.yaml")
    argv = ["run", source, "--seeds", "3", "4", "--output-dir", str(tmp_path)]
    main([*argv, "--question", "/timed", "--json"])
    captured = capsys.readouterr()
    assert json.loads(captured.out)["ok"]
    lines = captured.err.splitlines()
    assert lines[0] == "[1/2] drawn_time__seed3 seed=3 · solve"
    assert lines[1].startswith("[1/2] drawn_time__seed3 seed=3 · solve completed · ")
    assert lines[-1].startswith("[2/2] drawn_time__seed4 seed=4 · record completed · ")
    assert lines[-1].endswith(" s")


@pytest.mark.parametrize("closed", ["stdout", "stderr"])
def test_a_reader_may_close_the_output_early(tmp_path, closed):
    script = f"""\
import os, sys
from netlab.cli import main
read, write = os.pipe()
os.close(read)
os.dup2(write, sys.{closed}.fileno())
main()
"""
    source = MODELS / "failover.yaml"
    argv = ["run", source, "--question", "none", "--output-dir", tmp_path]
    result = subprocess.run(
        [sys.executable, "-c", script, *map(str, argv)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0
    assert "Traceback" not in result.stderr and "Error" not in result.stderr
    assert read_run(tmp_path / "failover.run.json").status == "completed"


@pytest.fixture
def recipe(tmp_path):
    (tmp_path / "start.yaml").write_bytes(
        (MODELS / "placement_diamond.yaml").read_bytes()
    )
    (tmp_path / "metro.yaml").write_text("physical: {A: {attrs.kind: metro}}\n")
    path = tmp_path / "metro.recipe.yaml"
    path.write_text(RECIPE)
    return path


@pytest.mark.parametrize("suffix", ["json", "yaml"])
def test_build_saves_the_built_model(recipe, tmp_path, suffix):
    saved = tmp_path / f"built.{suffix}"
    out = tmp_path / "out"
    main(["build", str(recipe), "--output-dir", str(out), "--save-model", str(saved)])
    record = read_run(out / "metro.run.json")
    model = nm.read_model(saved)
    assert "A" in nm.model_document(model)["physical"]
    assert fingerprint(nm.model_document(model)) == fingerprint(
        nm.model_document(record.model)
    )
    again = netlab.run(model, names="healthy")
    assert answer_text(again, "healthy") == answer_text(record, "healthy")


@pytest.mark.parametrize(
    ("target", "message", "code"),
    [
        ("metro.recipe.yaml", "would replace an input", 2),
        ("out/metro.run.json", "would replace an input or a record", 2),
        ("built.txt", "writes .json, .yaml or .yml", 2),
        ("start.yaml", "would replace an input", 1),
        ("metro.yaml", "would replace an input", 1),
    ],
)
def test_save_model_never_replaces_an_input(
    recipe, tmp_path, capsys, target, message, code
):
    path = tmp_path / target
    before = path.read_bytes() if path.exists() else None
    argv = ["build", str(recipe), "--output-dir", str(tmp_path / "out")]
    with pytest.raises(SystemExit) as failure:
        main([*argv, "--save-model", str(path)])
    assert failure.value.code == code
    assert message in capsys.readouterr().err
    assert (path.read_bytes() if path.exists() else None) == before


def test_save_model_needs_one_recipe_and_a_built_model(recipe, tmp_path, capsys):
    saved = str(tmp_path / "built.yaml")
    argv = ["--output-dir", str(tmp_path / "out"), "--save-model", saved]
    with pytest.raises(SystemExit) as usage:
        main(["build", str(tmp_path), *argv])
    assert usage.value.code == 2
    assert "--save-model requires a single recipe file" in capsys.readouterr().err
    (tmp_path / "metro.yaml").write_text("physical: [\n")
    with pytest.raises(SystemExit) as refused:
        main(["build", str(recipe), *argv])
    assert refused.value.code == 1
    assert "the recipe built no model" in capsys.readouterr().err
    assert not Path(saved).exists()
