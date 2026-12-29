"""One short answer in the command line, its JSON and Python."""

from __future__ import annotations

import json
import random
import re
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import netlab_model as nm
import pytest
import yaml

import netlab
from netlab import ModelJob, read_run, run_jobs, write_plan
from netlab._diff import compare_projected, project
from netlab._diff_text import _quantities
from netlab._view_summary import (
    _claim_text,
    _delivery_texts,
    _fixed,
    _in_order,
    _part_text,
    _rounded,
    _shares,
    bottleneck_facts,
    bottleneck_lines,
    level_text,
)
from netlab.artifacts import fingerprint
from netlab.cli import main
from netlab.metrics.model import placement_bandwidth
from netlab.results import Case
from netlab.views import summary_text, summary_view
from tests.record_samples import answer_text

MODELS = Path(__file__).parent / "data/models"
RECIPE = (
    MODELS / "placement_diamond.yaml"
).read_text() + "recipe:\n  - geography: {file: metro.map}\n"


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

    argv[3] = str(tmp_path / "machine")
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
    first, *_, last = lines = answer_text(run, "two_sets")
    assert first.startswith("under cle-once: violated")
    assert last.startswith("under pit-once: held")
    assert all(
        line.startswith(("under cle-once: ", "under pit-once: ")) for line in lines
    )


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
    label = "delivery without failures, Gb/s"
    assert lines[1].split() == [*label.split(), "6", "7"]
    assert lines[-1] == "  descriptive: no claims were declared"
    assert "interval" not in summary_text(summary)
    assert summary["descriptive"] is True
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
    assert summary["descriptive"] is False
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
    start, rows, *lines, finish = captured.err.splitlines()
    assert start == finish == f"Results: {tmp_path}"
    assert re.fullmatch(r"rows: [12] at a time( .*)?", rows)
    # Rows that run at the same time mix their lines, but each keeps its own order.
    first, second = "[1/2] drawn_time__seed3 seed=3", "[2/2] drawn_time__seed4 seed=4"
    assert lines[0] == f"{first} · solve"
    assert {line.partition(" · ")[0] for line in lines} == {first, second}
    for row in (first, second):
        start, solved, *_, finish = [line for line in lines if line.startswith(row)]
        assert start == f"{row} · solve"
        assert solved.startswith(f"{row} · solve completed · ")
        assert finish.startswith(f"{row} · record completed · ")
        assert finish.endswith(" s")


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
        timeout=60,
    )
    assert result.returncode == 0
    assert "Traceback" not in result.stderr and "Error" not in result.stderr
    assert read_run(tmp_path / "failover.run.json").status == "completed"


@pytest.fixture
def recipe(tmp_path):
    (tmp_path / "start.yaml").write_bytes(
        (MODELS / "placement_diamond.yaml").read_bytes()
    )
    (tmp_path / "metro.map").write_text("physical: {A: {attrs.kind: metro}}\n")
    path = tmp_path / "metro.yaml"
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
    "target", ["other.run.json", "metro.yaml", "start.yaml", "link.yaml"]
)
def test_save_model_refuses_an_existing_file_before_the_build(
    recipe, tmp_path, capsys, target
):
    path = tmp_path / target
    if target == "other.run.json":
        source = str(MODELS / "placement_diamond.yaml")
        main(["run", source, "--output-dir", str(tmp_path / "earlier")])
        (tmp_path / "earlier/placement_diamond.run.json").rename(path)
    elif target == "link.yaml":
        path.symlink_to(tmp_path / "absent.yaml")
    before = None if path.is_symlink() else path.read_bytes()
    out = tmp_path / "out"
    argv = ["build", str(recipe), "--output-dir", str(out), "--save-model", str(path)]
    capsys.readouterr()
    with pytest.raises(SystemExit) as failure:
        main(argv)
    assert failure.value.code == 2
    assert "already exists" in capsys.readouterr().err
    assert not out.exists() and not (tmp_path / "absent.yaml").exists()
    assert before is None or path.read_bytes() == before


def test_save_model_keeps_a_file_that_appears_during_the_build(
    recipe, tmp_path, monkeypatch, capsys
):
    import netlab.jobs as jobs

    saved, out = tmp_path / "built.json", tmp_path / "out"
    run_batch = jobs.run_jobs

    def interfere(*args, **kwargs):
        batch = run_batch(*args, **kwargs)
        saved.write_text("another result")
        return batch

    monkeypatch.setattr(jobs, "run_jobs", interfere)
    argv = ["build", str(recipe), "--output-dir", str(out), "--save-model", str(saved)]
    with pytest.raises(SystemExit) as failure:
        main(argv)
    assert failure.value.code == 1
    assert str(saved) in capsys.readouterr().err
    assert saved.read_text() == "another result"
    assert read_run(out / "metro.run.json").status == "completed"
    assert not list(tmp_path.glob(".netlab-*"))


def test_save_model_writes_through_a_linked_folder(recipe, tmp_path):
    # /tmp is such a link on macOS.
    (tmp_path / "real").mkdir()
    (tmp_path / "linked").symlink_to(tmp_path / "real")
    saved = tmp_path / "linked/new/built.yaml"
    argv = ["build", str(recipe), "--output-dir", str(tmp_path / "out")]
    main([*argv, "--save-model", str(saved)])
    assert "A" in nm.model_document(nm.read_model(saved))["physical"]


def test_save_model_rejects_the_record_path_before_building(recipe, tmp_path, capsys):
    record = tmp_path / "out/metro.run.json"
    argv = ["build", str(recipe), "--output-dir", str(record.parent)]
    with pytest.raises(SystemExit) as failure:
        main([*argv, "--save-model", str(record)])
    assert failure.value.code == 2
    diagnostic = capsys.readouterr().err
    assert "Output overlaps" in diagnostic and str(record) in diagnostic
    assert not record.parent.exists()


def test_save_model_checks_the_file_type_before_the_build(recipe, tmp_path, capsys):
    out = tmp_path / "out"
    argv = ["build", str(recipe), "--output-dir", str(out)]
    with pytest.raises(SystemExit) as failure:
        main([*argv, "--save-model", str(tmp_path / "built.txt")])
    assert failure.value.code == 2
    assert "writes .json, .yaml or .yml" in capsys.readouterr().err
    assert not out.exists()


def test_save_model_needs_one_recipe_and_a_built_model(recipe, tmp_path, capsys):
    saved = str(tmp_path / "built.yaml")
    argv = ["--output-dir", str(tmp_path / "out"), "--save-model", saved]
    with pytest.raises(SystemExit) as usage:
        main(["build", str(tmp_path), *argv])
    assert usage.value.code == 2
    assert "--save-model requires a single recipe file" in capsys.readouterr().err
    (tmp_path / "metro.map").write_text("physical: [\n")
    with pytest.raises(SystemExit) as refused:
        main(["build", str(recipe), *argv])
    assert refused.value.code == 1
    assert "the recipe built no model" in capsys.readouterr().err
    assert not Path(saved).exists()


def _box(spare, *, rate=100, chance=0.25, capex=1000):
    """A link carries the whole rate and a spare one takes over when it fails.

    With no spare capacity, both links fail together.
    """
    return {
        "units": {"resolution": 1, "rate": "Gb/s"},
        "network": {
            "nodes": {"A": {"hardware": {"component": "box"}}, "B": {}},
            "links": {
                "main": {"ends": ["A", "B"], "capacity": rate},
                "spare": {"ends": ["A", "B"], "capacity": spare or 1},
            },
        },
        "components": {"box": {"capex": capex, "power": 200, "power_max": 200}},
        "domains": {
            "net": {
                "nodes": "**",
                "forwarding": {
                    "routing": "centralized_te",
                    "admission": "controlled",
                    "source_allocation": "optimized",
                },
            }
        },
        "demands": {"d": {"source": "A", "destination": "B", "rate": rate}},
        "questions": {"q": {"type": "placement", "demands": "d", "failures": ["mix"]}},
        "failures": {
            "mix": {"links": "main" if spare else "**", "probability": chance}
        },
    }


def _pairs(tmp_path, report, pairs, *, planned):
    """Run pairs of designs a and b, and compare them with or without a plan."""
    report = {
        "placement": "q",
        "failure_study": "mix",
        "axis": "design",
        "baseline": "a",
        **report,
    }
    jobs = [
        ModelJob(
            f"{design}{seed}",
            model,
            tmp_path / f"{design}{seed}.run.json",
            coordinates={"design": design, "seed": seed},
            workers=1,
            **netlab.readings(report),
        )
        for seed, pair in enumerate(pairs)
        for design, model in zip("ab", pair, strict=True)
    ]
    batch = run_jobs(jobs, processes=2, report=report if planned else None)
    if planned:
        result = netlab.compare(batch.study, batch)
    else:
        result = netlab.compare(jobs, batch, report=report)
    return jobs, batch, result, summary_view(result, rows=jobs, report=report)


def _claim(metric, normalization):
    return {
        "claims": {
            "gain": {"variant": "b", "metric": metric, "normalization": normalization}
        },
        "family": ["gain"],
        "significance": 0.05,
    }


def _median(summary, metric, variant=0):
    (item,) = [item for item in summary["metrics"] if item["metric"] == metric]
    return item["variants"][variant]


def test_an_unbounded_rate_keeps_its_place_in_the_median(tmp_path):
    # Reliable delivery is 100, 50 and 0 Gb/s, so CAPEX 1000 gives the rates
    # 10, 20 and unbounded, and 200 W gives 2, 4 and unbounded.
    report = {"metrics": ["cost_power"], "reliable_bw_level": 0.99}
    pairs = [(_box(spare), _box(60)) for spare in (100, 50, 0)]
    *_, summary = _pairs(tmp_path, report, pairs, planned=True)
    cost, power = "cost_per_reliable_delivery", "power_per_reliable_delivery"
    for metric, middle in ((cost, 20), (power, 4)):
        cell = _median(summary, f"cost_power.{metric}")
        assert cell["median"]["approx"] == middle and cell["text"] == str(middle)
        assert (cell["count"], cell["planned"]) == (3, 3)
    # The other design costs 1000 / 60 in every row, and so it is cheaper.
    other = _median(summary, f"cost_power.{cost}", 1)
    assert other["median"]["approx"] == pytest.approx(1000 / 60)
    assert ", a: 1 of 3 rows is unbounded. row" in summary_text(summary)


def test_the_median_of_an_even_count_can_be_unbounded(tmp_path):
    report = {"metrics": ["cost_power"], "reliable_bw_level": 0.99}
    pairs = [(_box(spare), _box(60)) for spare in (100, 0)]
    *_, summary = _pairs(tmp_path, report, pairs, planned=True)
    cell = _median(summary, "cost_power.cost_per_reliable_delivery")
    assert cell["median"]["status"] == "unbounded"
    assert "no reliable delivery at level 0.99" in cell["median"]["reason"]
    assert (cell["text"], cell["count"]) == ("unbounded", 2)
    json.dumps(summary, allow_nan=False)


def test_the_median_of_great_finite_rates_does_not_overflow(tmp_path):
    report = {"metrics": ["cost_power"], "reliable_bw_level": 0.9}
    pairs = [(_box(1, rate=1, capex=10**308), _box(1, rate=1, capex=20))] * 2
    *_, summary = _pairs(tmp_path, report, pairs, planned=True)
    cell = _median(summary, "cost_power.cost_per_healthy_delivery")
    assert cell["median"]["approx"] == 1e308 and cell["text"] == "1e+308"
    json.dumps(summary, allow_nan=False)


def test_a_claim_without_a_saved_plan_is_descriptive(tmp_path):
    # The run named a claim on BW@75, where the designs are equal. A claim on
    # BW@90, chosen after seeing the result, has a difference in every pair.
    before = {"metrics": ["bac"], "bw_levels": [0.75]}
    before |= _claim("bac.bw_at_75", "difference")
    pairs = [(_box(50), _box(spare)) for spare in (80, 81, 79)]
    jobs, batch, result, summary = _pairs(tmp_path, before, pairs, planned=False)
    assert result["claims"]["gain"]["post_hoc"] is True
    assert result["claims"]["gain"]["conclusion"] == "zero spread"

    after = {
        **before,
        "bw_levels": [0.9],
        "placement": "q",
        "failure_study": "mix",
        "axis": "design",
        "baseline": "a",
        **_claim("bac.bw_at_90", "difference"),
    }
    result = netlab.compare(jobs, batch, report=after)
    claim = result["claims"]["gain"]
    assert claim["estimate"] == pytest.approx(0.3)
    # The spread would pass a test, but a test of a chosen effect does not hold.
    tested = ("ci_low", "ci_high", "t_stat", "p", "p_adj")
    assert [claim[name] for name in tested] == [None] * 5
    assert (claim["post_hoc"], claim["conclusion"]) == (True, "descriptive")
    view = summary_view(result, rows=jobs, report=after)["claims"]["gain"]
    assert (view["post_hoc"], view["conclusion"]) == (True, "descriptive")
    assert "+0.3" in view["text"] and "difference shown" not in view["text"]
    assert "interval" not in view["text"] and "adjusted p" not in view["text"]
    assert "post hoc: no study plan declared it before the run" in view["text"]


def test_rounding_keeps_an_interval_apart_from_no_effect(tmp_path):
    report = {"metrics": ["delivered"], **_claim("delivered", "ratio")}
    pairs = [(_box(50, rate=10**5), _box(50, rate=10**5 + i)) for i in (9, 10, 11)]
    _, _, result, summary = _pairs(tmp_path, report, pairs, planned=True)
    claim = summary["claims"]["gain"]
    assert claim["conclusion"] == "difference shown" and "post_hoc" not in claim
    assert "×1.0001, 95% interval 1.00008 to 1.00012," in claim["text"]


@pytest.mark.parametrize(
    ("normalization", "t_stat", "center", "shown"),
    [
        ("ratio", 9, 1.0, ">1"),
        ("log_ratio", -9, 1.0, "<1"),
        ("difference", 9, 0.0, ">0"),
    ],
)
def test_a_limit_that_a_float_cannot_tell_from_no_effect(
    normalization, t_stat, center, shown
):
    claim = {
        "variant": {"value": "b"},
        "normalization": normalization,
        "estimate": center,
        "ci_low": center,
        "ci_high": center,
        "t_stat": t_stat,
        "p": 0.01,
        "p_adj": 0.01,
        "significance": 0.05,
        "equivalence_margin": None,
        "n": 3,
        "usable": 3,
        "planned": 3,
        "conclusion": "difference shown",
    }
    text = _claim_text("gain", claim, "BAC")
    assert f"95% interval {shown} to {shown}" in text


@pytest.mark.parametrize(
    ("adjusted", "conclusion", "shown"),
    [
        (0.04999, "difference shown", "0.04999"),
        (0.05001, "no difference shown", "0.05001"),
        (0.05, "difference shown", "0.05"),
    ],
)
def test_an_adjusted_p_stays_on_its_side_of_the_significance(
    adjusted, conclusion, shown
):
    claim = {
        "variant": {"value": "b"},
        "normalization": "ratio",
        "estimate": 2.0,
        "ci_low": 1.5,
        "ci_high": 2.5,
        "t_stat": 5.0,
        "p": 0.01,
        "p_adj": adjusted,
        "significance": 0.05,
        "equivalence_margin": None,
        "n": 3,
        "usable": 3,
        "planned": 3,
        "conclusion": conclusion,
    }
    assert _claim_text("gain", claim, "BAC").endswith(f"adjusted p {shown}")


@pytest.mark.parametrize(
    ("value", "shown"),
    [
        (Fraction(1), "1.000"),
        (Fraction(0), "0.000"),
        (1 - Fraction(1, 10**5), "0.99999"),
        (1 - Fraction(5, 10**18), "0.999999999999999995"),
        (Fraction(1, 10**30), f"0.{'0' * 29}1"),
    ],
)
def test_a_share_below_one_never_reads_as_one(value, shown):
    assert _shares([value]) == [shown]


def _close_numbers(source, top=None):
    """Draw a few numbers: equal, almost equal or far apart."""
    base = Fraction(source.randint(1, 10**6), source.randint(1, 10**6))
    base = base / (base + 1) if top else base * 10 ** source.randint(-9, 18)
    values = [base]
    for _ in range(source.randint(1, 3)):
        near = 1 + Fraction(source.randint(-9, 9), 10 ** source.randint(1, 24))
        values.append(source.choice(values) * near)
    if top:
        values = [min(value, Fraction(top)) for value in values]
    return values


def _same_order(texts, values):
    shown = [Fraction(text) for text in texts]
    return all(
        (a > b) - (a < b) == (x > y) - (x < y)
        for a, x in zip(shown, values, strict=True)
        for b, y in zip(shown, values, strict=True)
    )


def test_rounded_numbers_keep_their_order_and_equality():
    source = random.Random(1)
    for _ in range(3000):
        values = _close_numbers(source)
        signed = [value - values[0] for value in values]
        for numbers in (values, signed, [float(value) for value in values]):
            assert _same_order(_in_order(numbers, 4), numbers)
        assert _same_order(_in_order(values, 2, _fixed), values)
        shares = [*_close_numbers(source, 1), Fraction(0), Fraction(1)]
        assert _same_order(_shares(shares), shares)
    # One digit more than the whole part, and the step to the "e" form.
    edges = [Fraction(10) ** 16 + step for step in (-1, 0, Fraction(1, 10**9), 1)]
    assert _same_order(_in_order(edges, 4), edges)
    assert _rounded(Fraction(462154), 4) == "462154"


def test_an_adjusted_p_keeps_its_order_with_the_printed_level():
    source = random.Random(2)
    claim = {
        "variant": {"value": "b"},
        "normalization": "ratio",
        "estimate": 2.0,
        "ci_low": 1.5,
        "ci_high": 2.5,
        "n": 3,
        "usable": 3,
        "planned": 3,
        "conclusion": "difference shown",
    }
    pairs = [(0.003316758722356861, 0.003316758722356862), (0.05, 0.05)]
    for _ in range(2000):
        alpha = float(f"{source.uniform(1e-4, 0.5):.{source.randint(1, 17)}g}")
        step = source.choice([0, 1e-16, 1e-9, 1e-3, 0.3]) * source.choice([-1, 1])
        pairs.append((alpha * (1 + step), alpha))
    for p, alpha in pairs:
        text = _claim_text("gain", {**claim, "p_adj": p, "significance": alpha}, "BAC")
        level = Fraction(text.partition("% interval")[0].rpartition(", ")[2])
        shown = Fraction(text.rpartition("adjusted p ")[2])
        assert 1 - level / 100 == Fraction(str(alpha))
        assert _same_order([shown, 1 - level / 100], [p, alpha])


def test_a_lost_unit_shows_in_the_delivery(tmp_path):
    # One of 10**8 units is lost with nothing failed, and all but one after it.
    model = _box(1, rate=10**8)
    model["network"]["links"]["main"]["capacity"] = 10**8 - 2
    run = netlab.run(nm.build_model(model), workers=1)
    line, chances = answer_text(run, "q")
    assert "traffic lost with chance 100%" in chances
    assert line.startswith("control 99999999 of 100000000 Gb/s")
    assert "worst 1 (lost 99.999999%), case 1" in line
    # Here the offer needs the extra digits, not the delivery.
    model = _box(0, rate=1 + 2**-20)
    model["units"]["resolution"] = 2**-20
    model["network"]["links"] = {"main": {"ends": ["A", "B"], "capacity": 1}}
    del model["questions"]["q"]["failures"], model["failures"]
    run = netlab.run(nm.build_model(model), workers=1)
    assert answer_text(run, "q") == ["control 1 of 1.000001 Gb/s"]


def test_the_deliveries_of_two_cases_keep_their_order():
    source = random.Random(3)
    for _ in range(1000):
        values = (_close_numbers(source) * 4)[:4]
        readings = [
            {"delivered": {"exact": str(a)}, "offered": {"exact": str(b)}}
            for a, b in (values[:2], values[2:])
        ]
        texts = [text for pair in _delivery_texts(readings) for text in pair]
        assert _same_order(texts, values)


def test_medians_that_differ_read_apart(tmp_path):
    pairs = [(_box(50, rate=10**6), _box(50, rate=10**6 + 0.25))]
    for _, model in pairs:
        model["units"]["resolution"] = 0.25
    summary = _pairs(tmp_path, {"metrics": ["delivered"]}, pairs, planned=False)[3]
    (row,) = summary["metrics"]
    assert [cell["text"] for cell in row["variants"]] == ["1000000", "1000000.2"]


def test_a_line_names_the_causes_of_its_field_and_counts_the_rest():
    links = {f"l{number}": {"ends": ["A", "B"], "capacity": 1} for number in range(10)}
    model = {
        "units": {"rate": "Gb/s", "resolution": 1},
        "network": {"nodes": {"A": {}, "B": {}}, "links": links},
        "domains": {
            "net": {"nodes": "**", "forwarding": {"routing": "shortest_paths"}}
        },
        "demands": {"gold": {"source": "A", "destination": "B", "rate": 1}},
        "failures": {"outage": {"links": list(links)[:9], "any": 9}},
        "questions": {
            "most": {
                "type": "max_scale",
                "demands": "gold",
                "failures": "outage",
                "resolution": 1,
            }
        },
    }
    run = netlab.run(nm.build_model(model), workers=1)
    (question,) = summary_view(run)["questions"]
    worst, line = question["worst"], question["text"][0]
    assert (len(worst["causes"]), worst["causes_omitted"]) == (8, 1)
    assert line.endswith("link l6 down, link l7 down and 1 more)")


def test_each_statement_of_a_placement_line_has_a_field():
    model = nm.read_model(MODELS / "failover.yaml")
    names = ("reference_lost", "under_cut", "healthy")
    summary = summary_view(netlab.run(model, names=names))
    (excused,) = _question(summary, "reference_lost")["studies"]
    assert (excused["verdict"], excused["violated"]["healthy_reference"]) == (
        "violated",
        True,
    )
    assert (excused["complete"], excused["loses_traffic"]) == (True, False)
    assert excused["excuses_traffic"] is True
    largest = excused["largest_excused"]
    whole = {"exact": "104/1", "approx": 104.0, "unit": "Gb/s"}
    assert (largest["value"], largest["of"]) == (whole, whole)
    (lossy,) = _question(summary, "under_cut")["studies"]
    assert (lossy["verdict"], lossy["loses_traffic"]) == ("violated", True)
    assert lossy["violated"]["healthy_reference"] is False
    (healthy,) = _question(summary, "healthy")["studies"]
    assert healthy["verdict"] is healthy["complete"] is healthy["worst"] is None


def test_a_worst_case_among_answered_cases_only_says_so(tmp_path, monkeypatch):
    job = ModelJob(
        "failover",
        MODELS / "failover.yaml",
        tmp_path / "failover.run.json",
        names="exact_links",
        workers=1,
    )
    run_jobs([job])
    run = read_run(job.output)
    study = run["exact_links"].static_studies[0]
    unanswered = study.judged_cases[-1]
    failure = SimpleNamespace(message="no route")
    monkeypatch.setattr(
        Case,
        "failure",
        property(lambda case: failure if case.index == unanswered.index else None),
    )
    (view,) = _question(summary_view(run), "exact_links")["studies"]
    assert view["complete"] is False and view["unanswered_case_count"] == 1
    assert "worst answered 0 (lost 100%)" in answer_text(run, "exact_links")[0]
    # A comparison does not give the worst answered case as the worst one either.
    group = compare_projected(project(run), project(run))
    (answer,) = group["pairs"][0]["answers"]
    for name in ("worst.lost", "largest.lost_share"):
        reading = answer["metrics"][name]
        assert reading["before"]["bound"] == "at_least" and reading["delta"] is None
    # What else the worst answered case delivered would pass for that of the worst one.
    assert {name for name in answer["metrics"] if name[:6] == "worst."} == {
        "worst.lost"
    }
    # The case without an answer has only its weight on both sides.
    total = len(answer["cases"])
    assert answer["compared_cases"] == {"known": total - 1, "total": total}


def test_each_statement_of_a_scale_line_has_a_field():
    model = nm.read_model(MODELS / "backup_path.yaml")
    scale = _question(summary_view(netlab.run(model, names="two_sets")), "two_sets")
    assert [scale["fit"], *(study["fit"] for study in scale["studies"])] == [
        "largest"
    ] * 3
    (cause,) = scale["worst"]["causes"]
    assert cause["effect"] == "down"
    model = nm.read_model(MODELS / "failover.yaml")
    summary = summary_view(netlab.run(model, names="margin_two"))
    assert _question(summary, "margin_two")["fit"] == "none"


def test_a_part_reads_as_all_only_if_it_is():
    assert _part_text(Fraction(1), 3) == "100%"
    assert _part_text(Fraction(1, 3), 3) == "33.3%"
    # With three digits 99.96% would read as 100%.
    assert _part_text(Fraction(9996, 10000), 3) == "99.96%"
    assert level_text(0.99999) == "99.999%"


def test_two_readings_of_a_metric_never_read_alike():
    amounts = [Fraction(1), 1 - Fraction(1, 10**10)]
    before, after = (dict(exact=str(amount), unit="Gb/s") for amount in amounts)
    assert _quantities(before, after) == ["1 Gb/s", "0.9999999999 Gb/s"]
    assert _quantities(before, None) == ["1 Gb/s", "unavailable"]


def test_the_capacity_of_a_boundary_is_compared_with_what_must_cross():
    def rate(amount):
        return dict(exact=str(Fraction(amount)), unit="Gb/s")

    boundary = dict(
        places=["A"],
        place_count=1,
        direction="out",
        capacity=rate(10),
        limit=dict(exact="2/1", text="2"),
        needed=rate("9.9999999"),
        load=None,
    )
    view = dict(
        boundary=boundary,
        status="open",
        reason=None,
        scale=dict(exact="19/10", text="1.9"),
    )
    assert bottleneck_lines(view)[1:] == [
        "nearest: A, out: 10 Gb/s of capacity allow 2",
        "at 1.9: 9.9999999 Gb/s must cross",
    ]
    facts = [(one["label"], one["value"]) for one in bottleneck_facts(view)]
    assert facts == [
        ("Bottleneck", "Not established"),
        ("Nearest boundary", "A, out"),
        ("Capacity", "10 Gb/s"),
        ("Scale across the boundary", "up to 2"),
        ("Needed at scale 1.9", "9.9999999 Gb/s"),
    ]
    held = {
        **view,
        "status": "established",
        "next_scale": dict(exact="21/10", text="2.1"),
        "boundary": {
            **boundary,
            "needed_next": rate("10.0000001"),
            "corridor_count": 1,
        },
    }
    facts = [(one["label"], one["value"]) for one in bottleneck_facts(held)]
    assert facts == [
        ("Bottleneck", "A, out"),
        ("Capacity", "10 Gb/s"),
        ("Needed at scale 2.1", "10.0000001 Gb/s"),
    ]


def test_a_scale_without_a_boundary_says_why():
    view = dict(boundary=None, status="open", reason="one-place", scale=None)
    assert bottleneck_facts(view) == [
        dict(
            label="Bottleneck",
            value="Not established",
            message="The network stands in one place.",
        )
    ]
