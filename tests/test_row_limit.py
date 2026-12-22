"""The row limit of model builds: every build uses it, and no answer depends on it."""

import json
from dataclasses import replace
from pathlib import Path

import netlab_model as nm
import pytest
import yaml
from netlab_topogen import Step

import netlab.pipeline
from netlab import (
    InputError,
    ModelJob,
    compare,
    preview,
    read_plan,
    read_run,
    readings,
    run_jobs,
    write_plan,
)
from netlab.cli import main
from tests.test_jobs import _snap

DIAMOND = Path(__file__).parent / "data/models/placement_diamond.yaml"
FOUR_NODES = {"network": {"nodes": {"R": {"count": 4}}}}
# The model has four nodes and no longer table.
ENOUGH, SHORT = 4, 3


def lower_default(monkeypatch):
    """Let NetLab-Model build one row unless its caller passes a limit."""
    for call in (nm.build_model, nm.read_model, nm.build_results, nm.read_results):
        monkeypatch.setitem(call.__kwdefaults__, "max_rows", 1)


def keep(model):
    return model


def grow(model):
    return nm.build_model(FOUR_NODES, max_rows=ENOUGH)


def overflow(model):
    return nm.build_model(FOUR_NODES, max_rows=SHORT)


def test_records_keep_the_limit_and_the_same_answers(tmp_path, monkeypatch):
    limits = {"default": None, "exact": ENOUGH, "large": 20_000_000, "short": SHORT}
    jobs = [
        ModelJob(row, DIAMOND, tmp_path / f"{row}.json", workers=1, max_rows=limit)
        for row, limit in limits.items()
    ]
    batch = run_jobs(jobs, processes=2)
    records = [json.loads(job.output.read_text()) for job in jobs]
    assert "max_rows" not in records[0]["settings"]
    assert [record["settings"].get("max_rows") for record in records] == [
        *limits.values()
    ]
    default, exact, large, _ = (
        [question["observation"] for question in record["questions"]]
        for record in records
    )
    assert len(default) == 3 and default == exact == large
    assert [issue["rule"] for issue in batch["short"].issues] == ["too-large"]

    lower_default(monkeypatch)
    for job in jobs[1:]:
        assert read_run(job.output).status == batch[job.row].status
    with pytest.raises(ValueError, match=r"max_rows=1\b"):
        read_run(jobs[0].output)


def two_tables(model):
    (table,) = _snap(model)["results"].values()
    return {"results": {"first": table, "second": table}}


@pytest.mark.parametrize("granted", [False, True])
@pytest.mark.parametrize(
    "form", ["file", "text", "mapping", "library", "recipe", "inline", "steps"]
)
def test_every_build_of_a_job_uses_its_limit(tmp_path, monkeypatch, form, granted):
    model = yaml.safe_load(DIAMOND.read_text())
    table = two_tables(nm.build_model(model))
    lower_default(monkeypatch)
    source, library, recipe, results = files = [
        tmp_path / name for name in ("m.yaml", "l.yaml", "x.recipe.yaml", "t.yaml")
    ]
    start = "m.yaml" if form == "recipe" else model
    contents = (model, {}, {"model": start, "recipe": [{"keep": {}}]}, table)
    for path, content in zip(files, contents, strict=True):
        path.write_text(json.dumps(content))
    job = ModelJob(
        "row",
        model if form in ("mapping", "steps") else source,
        tmp_path / "unused",
        libraries=(library,) if form == "library" else (),
        recipe={"recipe": recipe, "inline": recipe, "steps": ({"keep": {}},)}.get(
            form, ()
        ),
        results=(results, table),
        max_rows=ENOUGH,
    )
    options = {
        "steps": {"keep": Step(keep)},
        "inputs": files if granted else None,
        "source": source.read_bytes() if form == "text" else None,
    }
    assert len(preview(job, **options).nodes) == ENOUGH
    with pytest.raises(InputError, match=f"max_rows={SHORT}"):
        preview(replace(job, max_rows=SHORT), **options)


@pytest.mark.parametrize("limits", [(None, None), (ENOUGH, 1000)])
def test_a_plan_keeps_the_limits(tmp_path, monkeypatch, limits):
    monkeypatch.chdir(tmp_path)
    report = {"metrics": ["delivered"], "placement": "healthy"}
    report |= {"axis": "design", "baseline": 0}
    source, table = Path("m.yaml"), Path("t.yaml")
    source.write_bytes(DIAMOND.read_bytes())
    table.write_text(json.dumps(two_tables(nm.read_model(source))))
    jobs = [
        ModelJob(
            f"r{index}",
            source,
            Path(f"r{index}.json"),
            results=(table,),
            workers=1,
            coordinates={"design": index},
            max_rows=limit,
            **readings(report),
        )
        for index, limit in enumerate(limits)
    ]
    batch = run_jobs(jobs, report=report)
    path = tmp_path / "plan.json"
    digest = write_plan(path, batch.study)
    rows = json.loads(path.read_text())["rows"]
    assert [row["job"].get("max_rows") for row in rows] == [*limits]
    assert ["max_rows" in row["job"] for row in rows] == [bool(n) for n in limits]

    lower_default(monkeypatch)
    # Checking a plan from another directory reads the files where the jobs ran.
    monkeypatch.chdir(tmp_path.parent)
    grants = (tmp_path / source, tmp_path / table)
    if limits == (None, None):
        with pytest.raises(ValueError, match=r"max_rows=1\b"):
            read_plan(path, inputs=grants, expected_sha256=digest)
        return
    for plan in (batch.study, read_plan(path, inputs=grants, expected_sha256=digest)):
        assert compare(plan, batch)["pairs"] == (("r0", "r1"),)


@pytest.mark.parametrize("value", [0, True, "4", object()])
def test_an_invalid_limit_refuses_its_row(tmp_path, value):
    job = ModelJob("row", DIAMOND, tmp_path / "row.json", workers=1, max_rows=value)
    run_jobs([job])
    run = read_run(job.output)
    assert run.status == "refused" and "max_rows" in run.reason


@pytest.mark.parametrize("command", ["check", "run"])
def test_the_refusal_names_the_flag(tmp_path, capsys, command):
    arguments = [command, str(DIAMOND), "--json", "--max-rows"]
    if command == "run":
        arguments[2:2] = ["--output-dir", str(tmp_path)]
    with pytest.raises(SystemExit) as failure:
        main([*arguments, str(SHORT)])
    assert failure.value.code == (2 if command == "check" else 1)
    shown = capsys.readouterr()
    (issue,) = json.loads(shown.out)["issues"]
    assert issue["message"].endswith("pass a larger max_rows with --max-rows")
    assert issue["message"] in shown.err
    main([*arguments, str(ENOUGH)])
    assert json.loads(capsys.readouterr().out)["ok"]


def test_a_step_refusal_does_not_name_a_flag_that_cannot_help(
    tmp_path, capsys, monkeypatch
):
    steps = {"grow": Step(grow, writes=("network",)), "overflow": Step(overflow)}
    monkeypatch.setattr(netlab.pipeline, "builtin_steps", lambda: steps)
    source = tmp_path / "x.recipe.yaml"

    def refusal(step, limit):
        source.write_text(f"recipe:\n  - {step}: {{}}\n")
        with pytest.raises(SystemExit):
            main(["check", "--recipe", str(source), "--max-rows", str(limit)])
        return capsys.readouterr().err

    in_step = refusal("overflow", 100)
    assert f"max_rows={SHORT}" in in_step and "--max-rows" not in in_step
    # A build solves the final model under the job's limit, so the check uses it too.
    assert "with --max-rows" in refusal("grow", SHORT)
