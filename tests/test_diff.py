"""Between-run comparisons use saved evidence, never a current model file."""

import json
import shlex
from concurrent.futures import CancelledError
from pathlib import Path
from shutil import copyfile
from threading import Event

import pytest
import yaml

import netlab
from netlab._diff_text import diff_text
from netlab.cli import main
from netlab.study_file import read_study_file
from netlab.tasks import TaskQueue

CAPACITY = Path(__file__).parents[1] / "docs/examples/study/capacity.yaml"


class _SameProcess(TaskQueue):
    """Run each task in the thread that waits for it."""

    def _call(self, function, args, kwargs, timeout):
        return function(*args, **kwargs)


@pytest.fixture(autouse=True)
def cheap_records(monkeypatch):
    """Save the records without workers, which take nearly all the time of a tiny run.

    The comparisons have their own workers.
    """
    monkeypatch.setattr("netlab.jobs.TaskQueue", _SameProcess)


@pytest.fixture
def runs(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    source = Path("my study.yaml")
    original = CAPACITY.read_text()
    source.write_text(original)
    main(["run", str(source)])
    source.write_text(original.replace("rate: 12", "rate: 16"))
    main(["run", str(source)])
    source.write_text("invalid: [")
    before, after = Path("results/my study-1"), Path("results/my study-2")
    output = capsys.readouterr()
    return before, after, output.err


def test_diff_after_edit_in_api_cli_and_json(runs, capsys):
    before, after, progress = runs
    argv = ["diff", str(before), str(after)]
    assert shlex.join(["netlab", *argv]) in progress
    report = netlab.diff(before, after)
    main([*argv, "--jobs", "2", "--json"])
    assert json.loads(capsys.readouterr().out)["data"] == report
    (group,) = report["groups"]
    (edit,) = group["changes"]
    assert edit["path"] == ["demands", "d", "rate"]
    assert (edit["before"], edit["after"]) == (12, 16)
    assert [row["coordinates"]["cap"] for row in group["pairs"]] == [8, 10, 16]
    for pair, delivered, lost in zip(group["pairs"], [0, 0, 4], [4, 4, 0], strict=True):
        assert not pair["changes"]
        (answer,) = pair["answers"]
        metrics = answer["metrics"]
        assert metrics["healthy.delivered"]["delta"]["exact"] == f"{delivered}/1"
        assert metrics["healthy.lost"]["delta"]["approx"] == lost
        share = metrics["healthy.lost_share"]
        assert share["delta"] is None and "offered" in share["reason"]
    main(argv)
    text = capsys.readouterr().out
    assert text.count("demands.d.rate") == 1
    assert "12" in text and "16" in text and "+4" in text and "Gb/s" in text


def test_diff_moved_reordered_partial_and_mixed_records(runs, capsys):
    before, after, _ = runs
    source = Path("other.yaml")
    source.write_text(CAPACITY.read_text().replace("[8, 10, 16]", "[16, 8, 20]"))
    main(["run", str(source)])
    moved = Path("results/other-1").rename("moved")
    (group,) = netlab.diff(before, moved)["groups"]
    assert {p["coordinates"]["cap"] for p in group["pairs"]} == {8, 16}
    assert [p["coordinates"] for p in group["added"]] == [{"cap": 20}]
    assert [p["coordinates"] for p in group["removed"]] == [{"cap": 10}]
    source.unlink()
    partial = Path("partial")
    partial.mkdir()
    first, second, _ = sorted(before.glob("*.run.json"))
    copyfile(first, partial / first.name)
    main(["diff", str(before), str(partial)])
    printed = capsys.readouterr().out
    assert "(plan missing, expected count unknown, 1 record)" in printed
    (group,) = netlab.diff(before, partial)["groups"]
    assert group["after"]["unfinished"] and len(group["pairs"]) == 1
    copyfile(after / second.name, partial / second.name)
    with pytest.raises(ValueError, match="different versions"):
        netlab.diff(before, partial)
    copyfile(after / second.name, second)
    with pytest.raises(ValueError, match="receipt"):
        netlab.diff(before, moved)
    second.unlink()
    with pytest.raises(ValueError, match="missing"):
        netlab.diff(before, moved)
    second.symlink_to((after / second.name).resolve())
    with pytest.raises(ValueError, match="regular"):
        netlab.diff(before, moved)


def test_two_rows_of_one_study_are_compared_with_each_other(runs, capsys):
    # The links carry 8 of 12 Gb/s in one row and 10 in the other.
    before, _, _ = runs
    small, large = sorted(before.glob("*.run.json"))[:2]
    main(["diff", str(small), str(large)])
    text = capsys.readouterr().out
    assert '{"cap":8} → {"cap":10}' in text
    (group,) = netlab.diff(small, large)["groups"]
    (pair,) = group["pairs"]
    assert not group["added"] and not group["removed"]
    (answer,) = pair["answers"]
    assert answer["metrics"]["healthy.delivered"]["delta"]["exact"] == "2/1"


def test_diff_says_what_it_compares(runs, capsys):
    before, _, _ = runs
    record = next(before.glob("*.run.json"))
    plan = next(before.glob("*.plan.json"))
    for pair, reason in (
        ((before, record), "Compare two folders of results or two"),
        ((record, plan), "not a run record"),
        ((plan, record), "not a run record"),
    ):
        with pytest.raises(ValueError, match=reason):
            netlab.diff(*pair)


def test_diff_stops_before_reading(tmp_path):
    stop = Event()
    stop.set()
    with pytest.raises(CancelledError):
        netlab.diff(tmp_path, tmp_path, cancel=stop)
    for count in (True, 0, -1):
        with pytest.raises(ValueError, match="processes"):
            netlab.diff(tmp_path, tmp_path, processes=count)
    with pytest.raises(ValueError, match="no records"):
        netlab.diff(tmp_path, tmp_path)


def test_link_counts_distinguish_missing_models_from_different_units(tmp_path):
    doc = yaml.safe_load(CAPACITY.read_text().split("study:")[0].replace("$cap", "20"))

    def save(name, model):
        path = tmp_path / name / "row.run.json"
        path.parent.mkdir()
        netlab.run_jobs([netlab.ModelJob("row", model, path, workers=1)])
        return path

    ready = save("ready", doc)
    refused = save("refused", {**doc, "network": 5})
    other = save("other", {**doc, "units": {**doc["units"], "rate": "Mb/s"}})
    for left, right, reason in (
        (ready, other, "different rate units"),
        (ready, refused, "reading unavailable"),
        (refused, ready, "reading unavailable"),
    ):
        (pair,) = netlab.diff(left, right)["groups"][0]["pairs"]
        counts = pair["equipment"]["(unclassified) · 20 Gb/s links"]
        assert counts["delta"] is None
        assert counts["reason"] == reason


def test_change_in_reference_delivery_is_not_a_gain(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model = Path("model.yaml")
    original = (
        CAPACITY.read_text()
        .split("study:")[0]
        .replace(
            "ab: {ends: [A, B], capacity: $cap}",
            "firm: {ends: [A, B], capacity: 10}, weak: {ends: [A, B], capacity: 10}",
        )
        .replace("rate: 12", "rate: 40")
        .replace(
            "questions: {placed: {type: placement, demands: d}}",
            """failures: {f: {links: weak, probability: 0.2}}
questions:
  placed: {type: placement, demands: d, failures: f}
  most: {type: max_scale, resolution: 0.01, demands: d}""",
        )
    )
    for text in (original, original.replace("capacity: 10}}", "capacity: 1}}")):
        model.write_text(text)
        main(["run", str(model)])
    model.unlink()
    (group,) = netlab.diff("results/model-1", "results/model-2")["groups"]
    assert not group["after"]["unfinished"]
    (pair,) = group["pairs"]
    answers = {a["question"]: a["metrics"] for a in pair["answers"]}
    placement = answers["placed"]
    bac = placement["BAC"]
    assert bac["before"]["exact"] == "9/10" and bac["after"]["exact"] == "54/55"
    assert bac["delta"] is None and "delivery without failures" in bac["reason"]
    assert placement["BW@90"]["delta"] is None
    assert placement["mean.delivered"]["delta"]["exact"] == "-36/5"
    assert answers["most"]["scale"]["delta"] is not None


@pytest.mark.parametrize(("time", "volume"), [("s", "Gb"), ("ms", "Mb")])
def test_saved_scale_flow_time_and_refused_answer(tmp_path, monkeypatch, time, volume):
    pytest.importorskip("netlab_sim")
    monkeypatch.chdir(tmp_path)
    source = Path("test.yaml")
    timed = Path(__file__).parent / "data/models/timed_outage.yaml"
    model = (
        timed.read_text().replace("time: s", f"time: {time}")
        + """  flow: {type: max_flow, source: A, destination: B, mode: pairwise}
  most: {type: max_scale, resolution: 0.01, demands: gold}
  broken: {type: placement}
"""
    )
    for document in (
        model,
        model.replace("capacity: 10", "capacity: 12")
        .replace("rate: 2", "rate: 3")
        .replace("horizon: 4", "horizon: 5"),
    ):
        source.write_text(document)
        with pytest.raises(SystemExit) as exc:
            main(["run", str(source)])
        assert exc.value.code == 1
    report = netlab.diff("results/test-1", "results/test-2")
    (group,) = report["groups"]
    (pair,) = group["pairs"]
    results = {a["question"]: a for a in pair["answers"]}
    assert "must state demands" in results["broken"]["before"]["reason"]
    assert results["broken"]["metrics"] == {}
    loss = results["timed"]["metrics"]["worst.loss"]
    assert f"4 {volume} → 6 {volume}" in diff_text(report)
    assert loss["before"]["exact"] == "4/1"
    assert loss["after"]["exact"] == "6/1"
    assert loss["delta"] is None and "window" in loss["reason"]
    scale = results["most"]["metrics"]["scale"]
    assert scale["delta"] is None and "matrices" in scale["reason"]
    (flow,) = results["flow"]["cases"]
    assert flow["metrics"]['[["A"],["B"]]']["delta"]["exact"] == "2/1"
    assert results["static"]["metrics"]["healthy.delivered"]["delta"]["exact"] == "1/1"


def test_point_identity_preserves_all_axes_and_types():
    from netlab._diff import _point

    assert _point({"x": 8, "y": True}) == _point({"y": True, "x": 8.0})
    assert len({_point({"x": value}) for value in (1, True, "1", None)}) == 4
    assert _point({"x": 1}) != _point({"x": 1, "seed": 3})
    assert _point({"x": 1, "seed": 3}) != _point({"x": 1, "seed": 4})


def test_change_in_failure_law_and_a_new_question(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = Path("sample.yaml")
    original = (
        CAPACITY.read_text().split("questions:")[0].replace("$cap", "10")
        + """
failures: {cut: {links: ab, probability: 0.25}}
questions:
  q: {type: placement, demands: d, failures: cut}
"""
    )
    for model in (
        original,
        original.replace("0.25", "0.5") + "  added: {type: placement, demands: d}\n",
    ):
        source.write_text(model)
        main(["run", str(source)])
    (pair,) = netlab.diff("results/sample-1", "results/sample-2")["groups"][0]["pairs"]
    results = {a["question"]: a for a in pair["answers"]}
    assert results["added"]["before"]["status"] == "missing"
    assert results["added"]["metrics"]["healthy.delivered"]["delta"] is None
    bac = results["q"]["metrics"]["BAC"]
    assert bac["before"]["exact"] == "3/4" and bac["after"]["exact"] == "1/2"
    assert bac["delta"] is None and "failure law" in bac["reason"]


def test_directory_sources_and_malformed_plan(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    for folder, names in (("old", ["a", "same"]), ("new", ["b", "same"])):
        directory = Path(folder)
        directory.mkdir()
        for name in names:
            (directory / f"{name}.yaml").write_text(
                CAPACITY.read_text().split("study:")[0].replace("$cap", "10")
            )
        main(["run", folder])
    before, after = Path("results/old-1"), Path("results/new-1")
    report = netlab.diff(before, after)
    (group,) = report["groups"]
    assert group["before"]["source"]["path"] == "old/same.yaml"
    assert [r["source"]["path"] for r in report["removed"]] == ["old/a.yaml"]
    assert [r["source"]["path"] for r in report["added"]] == ["new/b.yaml"]
    capsys.readouterr()
    (after / "same.plan.json").write_text("{")
    with pytest.raises(SystemExit) as exc:
        main(["diff", str(before), str(after), "--json"])
    assert exc.value.code == 2
    body = json.loads(capsys.readouterr().out)
    assert not body["ok"] and body["data"] is None
    assert "same.plan.json" in body["issues"][0]["message"]


def test_draw_counts_match_failed_link_and_effect(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = Path("draw.yaml")
    original = """units: {rate: Gb/s, resolution: 1}
network:
  nodes: {A: {}, B: {}, C: {}, D: {}}
  links: {ab: {ends: [A, B], capacity: 10}, cd: {ends: [C, D], capacity: 10}}
domains:
  wan: {nodes: '**', forwarding: {routing: shortest_paths}}
demands: {big: {source: A, destination: B, rate: 10}, small: {source: C, destination: D, rate: 2}}
failures: {one: {links: '**', any: 1, weight_by: capacity}}
questions:
  placed: {type: placement, demands: '**', failures: one, iterations: 64, seed: 1}
"""
    for document in (original, original.replace("capacity: 10}}", "capacity: 30}}")):
        source.write_text(document)
        main(["run", str(source)])
    (pair,) = netlab.diff("results/draw-1", "results/draw-2")["groups"][0]["pairs"]
    (answer,) = pair["answers"]
    assert "weights" in " ".join(answer["warnings"])
    assert answer["metrics"]["BAC"]["delta"] is not None
    for side in ("before", "after"):
        assert answer[side]["seed"] == 1 and answer[side]["draws"] == 64
        total = 0
        for case in answer["cases"]:
            (cause,) = case["causes"]
            assert cause["effect"] == "down"
            values = case["metrics"]
            total += case[side + "_count"]
            assert values["weight"][side]["approx"] == case[side + "_count"] / 64
            assert (
                values["delivered"][side]["approx"]
                == {"ab": 2, "cd": 10}[cause["element"]["link"]]
            )
            assert values["delivered"]["delta"]["exact"] == "0/1"
        assert total == 64


def test_a_refused_file_is_named_where_the_user_has_it(runs):
    before, after, _ = runs
    record = min(after.glob("*.run.json")).resolve()
    plan = min(after.glob("*plan.json")).resolve()
    whole = record.read_bytes()
    record.write_bytes(whole[:-100])
    for sides in ((before, after), (min(before.glob("*.run.json")), record)):
        with pytest.raises(netlab.RecordError) as refused:
            netlab.diff(*sides)
        assert str(refused.value).startswith(f"{record}: ")
        assert refused.value.issue["rule"] == "record-damaged"
    record.write_bytes(whole)
    plan.write_bytes(plan.read_bytes()[:-100])
    with pytest.raises(ValueError) as refused:
        netlab.diff(before, after)
    assert str(refused.value).startswith(f"{plan}: ")


def test_cancel_active_read_cleans_up_staging(runs, monkeypatch, tmp_path):
    import tempfile

    before, after, _ = runs
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    stop = Event()

    def cancel(timeout):
        assert timeout > 0
        assert list(tmp_path.glob("netlab-diff-*"))
        stop.set()

    monkeypatch.setattr(stop, "wait", cancel)
    with pytest.raises(CancelledError):
        netlab.diff(before, after, cancel=stop)
    assert not list(tmp_path.glob("netlab-diff-*"))


def test_records_that_a_new_plan_no_longer_has_are_named(runs):
    before, _, _ = runs
    folder = Path("shrunk")
    source = Path("capacity.yaml")
    source.write_text(CAPACITY.read_text())
    main(["run", str(source), "--output-dir", str(folder)])
    source.write_text(CAPACITY.read_text().replace("[8, 10, 16]", "[8, 10]"))
    study = read_study_file(source, output_dir=folder)
    batch = netlab.run_jobs(study.jobs, overwrite=True)
    netlab.write_plan(folder / "capacity.plan.json", batch.study, overwrite=True)
    refusal = "outside the plan capacity.plan.json: capacity-3.run.json$"
    with pytest.raises(ValueError, match=refusal):
        netlab.diff(before, folder)


def test_a_study_without_metrics_has_a_plan(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = Path("test.yaml")
    source.write_text(CAPACITY.read_text().split("  metrics:")[0])
    main(["run", str(source)])
    folder = "results/test-1"
    (group,) = netlab.diff(folder, folder)["groups"]
    assert group["before"]["plan"] is not None
    assert not group["before"]["unfinished"]
    Path(folder, "test.plan.json").unlink()
    (group,) = netlab.diff(folder, folder)["groups"]
    assert group["before"]["plan"] is None and group["before"]["unfinished"]


def test_changed_recipe_input_and_build_refusal(tmp_path, monkeypatch):
    from tests.test_cli_model_batch import GEOGRAPHY, RECIPE

    monkeypatch.chdir(tmp_path)
    source = Path("metro.yaml")
    geography = Path("metro.map")
    for value, cap in [("metro", 11), ("town", 12)]:
        geography.write_text(GEOGRAPHY.replace("metro", value))
        source.write_text(RECIPE.replace("capacity: 11", f"capacity: {cap}"))
        main(["build", str(source)])
    source.write_text(RECIPE.replace("capacity: 11", "capacity: -1"))
    with pytest.raises(SystemExit) as exc:
        main(["build", str(source)])
    assert exc.value.code == 1
    source.unlink()
    geography.unlink()
    first, second, refused = sorted(Path("results").iterdir())
    (group,) = netlab.diff(first, second)["groups"]
    assert any(e["path"] == ["inputs", "metro.map"] for e in group["changes"])
    (pair,) = group["pairs"]
    (bad,) = netlab.diff(first, refused)["groups"][0]["pairs"]
    assert bad["after"]["status"] == "refused"
    assert "capacity" in bad["after"]["reason"]
    assert all(v["delta"] is None for v in bad["equipment"].values())
    assert (
        pair["equipment"]["(unclassified) · 11 Gb/s links"]["delta"]["exact"] == "-4/1"
    )
    assert (
        pair["equipment"]["(unclassified) · 12 Gb/s links"]["delta"]["exact"] == "4/1"
    )


def test_different_rate_units_do_not_create_link_or_delivery_deltas(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    source = Path("rates.yaml")
    original = CAPACITY.read_text().split("study:")[0].replace("$cap", "10")
    for unit in ("Gb/s", "Mb/s"):
        source.write_text(original.replace("Gb/s", unit))
        main(["run", str(source)])
    (pair,) = netlab.diff("results/rates-1", "results/rates-2")["groups"][0]["pairs"]
    (answer,) = pair["answers"]
    for value in (answer["metrics"]["healthy.delivered"], *pair["equipment"].values()):
        assert value["delta"] is None and "units" in value["reason"]
