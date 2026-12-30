"""Refuse ambiguous output paths and preserve verifiable refusal locations."""

from dataclasses import replace

import netlab_model as nm
import numpy as np
import pytest
from netlab_topogen import Step

from netlab import (
    ModelJob,
    StudyReport,
    read_plan,
    read_run,
    readings,
    run_jobs,
    write_plan,
)
from netlab.pipeline import _unchanged
from tests.test_jobs import DIAMOND, _amounts


def _job(root, name, **options):
    return ModelJob(name, DIAMOND, root / name, workers=1, **options)


def test_invalid_output_paths_are_refused_before_any_row_publishes(tmp_path):
    actual = tmp_path / "stored"
    actual.mkdir()
    link = tmp_path / "rows"
    link.symlink_to(actual, target_is_directory=True)
    prior = tmp_path / "previous.json"
    prior.write_bytes(b"old")
    leaf = actual / "variant.json"
    leaf.symlink_to(prior)
    linked_file = tmp_path / "linked-file"
    linked_file.symlink_to(prior)
    dangling = tmp_path / "dangling"
    dangling.symlink_to(tmp_path / "missing", target_is_directory=True)
    good = _job(tmp_path, "good", names="healthy")

    # Refuse a final symlink even through a valid parent link, and refuse
    # a real file or an unresolved link where a directory is needed.
    for target, segment, problem in (
        (leaf, leaf, "symlink"),
        (link / leaf.name, link / leaf.name, "symlink"),
        (prior / "record.json", prior, "not a directory"),
        (linked_file / "record.json", linked_file, "not a directory"),
        (dangling / "record.json", dangling, "not a directory"),
    ):
        bad = replace(_job(tmp_path, "bad", names="healthy"), output=target)
        for plan in ((bad, good), (good, bad)):
            with pytest.raises(ValueError, match=problem) as caught:
                run_jobs(plan, overwrite=True)
            assert str(target) in str(caught.value) and str(segment) in str(
                caught.value
            )
            assert not good.output.exists()
            assert prior.read_bytes() == b"old"
            assert link.is_symlink() and leaf.is_symlink()
    assert _amounts(run_jobs((good,))["good"], "healthy") == [10]


def test_output_can_use_a_parent_directory_symlink(tmp_path):
    actual = tmp_path / "stored"
    actual.mkdir()
    link = tmp_path / "rows"
    link.symlink_to(actual, target_is_directory=True)
    row = _job(link, "variant.json", names="healthy")

    record = run_jobs([row], overwrite=True)[row.row]
    assert _amounts(record, "healthy") == [10]
    assert _amounts(read_run(actual / row.output.name), "healthy") == [10]
    assert link.is_symlink()


@pytest.fixture
def linked(tmp_path):
    """A folder and a link to it, as /tmp and /private/tmp are on macOS."""
    actual = tmp_path / "stored"
    actual.mkdir()
    link = tmp_path / "rows"
    link.symlink_to(actual, target_is_directory=True)
    return actual, link


def test_a_batch_writes_new_files_through_a_linked_directory(linked):
    actual, link = linked
    folder = link / "new"
    report = StudyReport(
        metrics=("delivered",), placement="healthy", axis="cap", baseline=1
    )
    rows = [
        _job(folder, f"{cap}.json", coordinates={"cap": cap}, **readings(report))
        for cap in (1, 2)
    ]
    plan, copy = folder / "study.plan.json", link / "copy.plan.json"

    batch = run_jobs(rows, report=report, plan_path=plan)
    assert [_amounts(run, "healthy") for run in batch.values()] == [[10], [10]]
    outputs = tuple(row.output for row in rows)
    assert batch.study.publications == read_plan(plan).publications == outputs
    assert write_plan(copy, batch.study) == batch.plan_sha256
    # The staging folders are gone too.
    names = {"new", "1.json", "2.json", "study.plan.json", "copy.plan.json"}
    assert {path.name for path in actual.rglob("*")} == names

    before = {path: path.read_bytes() for path in actual.rglob("*.json")}
    others = [replace(row, output=link / row.output.name) for row in rows]
    for again in (
        lambda: run_jobs(rows),
        lambda: run_jobs(others, report=report, plan_path=plan),
        lambda: write_plan(copy, batch.study),
    ):
        with pytest.raises(FileExistsError):
            again()
    assert {path: path.read_bytes() for path in actual.rglob("*.json")} == before


def test_a_link_that_moves_during_a_run_does_not_move_its_files(linked, tmp_path):
    actual, link = linked
    other = tmp_path / "other"
    other.mkdir()
    row = _job(link, "variant.json", names="healthy")

    def move(event):
        if event.kind == "finished":
            link.unlink()
            link.symlink_to(other, target_is_directory=True)

    batch = run_jobs([row], on_event=move)
    stored = read_run(actual / row.output.name)
    assert _amounts(stored, "healthy") == [10]
    assert not any(other.iterdir())
    assert batch[row.row].content_sha256 == stored.content_sha256
    assert batch.plan[0].output == row.output


def test_a_batch_reads_its_record_after_the_directory_moves(linked, tmp_path):
    actual, link = linked
    job = _job(link, "variant.json", names="healthy")
    batch = run_jobs([job])
    receipt = batch[job.row].content_sha256
    moved = actual.rename(tmp_path / "moved")
    link.unlink()
    link.symlink_to(moved, target_is_directory=True)
    assert batch[job.row].content_sha256 == receipt

    other = tmp_path / "other"
    other.mkdir()
    run_jobs([replace(job, output=other / job.output.name, coordinates={"cap": 2})])
    link.unlink()
    link.symlink_to(other, target_is_directory=True)
    with pytest.raises(ValueError, match="publication receipt"):
        batch[job.row]


def test_a_new_file_needs_a_directory_even_through_a_link(linked, tmp_path):
    actual, link = linked
    dangling = tmp_path / "dangling"
    dangling.symlink_to(tmp_path / "missing", target_is_directory=True)
    (actual / "file").write_bytes(b"old")
    (actual / "leaf.json").symlink_to(tmp_path / "missing.json")
    for output, problem in (
        (dangling / "variant.json", f"{dangling}, which is not a directory"),
        (link / "file" / "variant.json", f"{link / 'file'}, which is not a directory"),
        (link / "leaf.json", "Output already exists"),
    ):
        with pytest.raises((ValueError, FileExistsError)) as error:
            run_jobs([replace(_job(tmp_path, "variant"), output=output)])
        assert problem in str(error.value)
    assert not (tmp_path / "missing").exists()
    assert not (tmp_path / "missing.json").exists()


def test_a_caller_that_names_files_or_the_folder_allows_no_links(linked, tmp_path):
    actual, link = linked
    source = link / "model.yaml"
    source.write_bytes(DIAMOND.read_bytes())
    row = replace(_job(tmp_path, "variant.json", names="healthy"), model=source)
    with pytest.raises(ValueError) as error:
        run_jobs([row], inputs=[source])
    assert str(error.value) == f"Input {source}: {link} is not a real directory"

    output = link / "variant.json"
    status = actual.stat()
    for restriction in (
        {"inputs": [DIAMOND]},
        {"output_parent": (status.st_dev, status.st_ino)},
    ):
        with pytest.raises(ValueError) as error:
            run_jobs([_job(link, output.name, names="healthy")], **restriction)
        assert str(error.value) == f"Output {output}: {link} is not a real directory"
    assert [path.name for path in actual.iterdir()] == ["model.yaml"]


@pytest.mark.parametrize(
    ("existing", "overwrite"), [(False, True), (True, True), (False, False)]
)
def test_parent_directory_symlink_does_not_hide_output_alias(
    tmp_path, existing, overwrite
):
    actual = tmp_path / "stored"
    actual.mkdir()
    link = tmp_path / "rows"
    link.symlink_to(actual, target_is_directory=True)
    output = actual / "variant.json"
    if existing:
        output.write_bytes(b"old")
    plain = _job(actual, output.name, names="healthy")
    alias = replace(plain, row="alias", output=link / output.name)

    for plan in ((plain, alias), (alias, plain)):
        with pytest.raises(
            ValueError, match="Output overlaps an input or another output"
        ) as caught:
            run_jobs(plan, overwrite=overwrite)
        assert str(plain.output) in str(caught.value)
        assert str(alias.output) in str(caught.value)
        if existing:
            assert output.read_bytes() == b"old"
        else:
            assert not output.exists()


def test_parent_directory_symlink_and_hard_link_do_not_hide_input_alias(tmp_path):
    actual = tmp_path / "stored"
    actual.mkdir()
    link = tmp_path / "rows"
    link.symlink_to(actual, target_is_directory=True)
    original = DIAMOND.read_bytes()
    source = actual / "model.yaml"
    source.write_bytes(original)
    row = replace(_job(link, source.name, names="healthy"), model=source)

    with pytest.raises(
        ValueError, match="Output overlaps an input or another output"
    ) as caught:
        run_jobs([row], overwrite=True)
    assert str(row.output) in str(caught.value) and str(source) in str(caught.value)
    assert source.read_bytes() == original
    hard_link = tmp_path / "model-copy.yaml"
    hard_link.hardlink_to(source)
    with pytest.raises(ValueError, match="Output overlaps an input or another output"):
        run_jobs([replace(row, output=hard_link)], overwrite=True)
    assert hard_link.samefile(source) and hard_link.read_bytes() == original


def _read_parameter(model, *, data):
    return model


def test_unreadable_input_and_unrenderable_value_refuse_only_their_rows(tmp_path):
    good = _job(tmp_path, "good-file-neighbor", names="healthy")
    build_neighbor = replace(good, output=tmp_path / "build-file-neighbor")
    restricted = tmp_path / "restricted"
    restricted.mkdir()
    source = restricted / "model.yaml"
    source.write_bytes(DIAMOND.read_bytes())
    denied = replace(_job(tmp_path, "denied"), model=source)
    restricted.chmod(0)
    try:
        # Privileged test runners can read through directory permissions.
        # A directory is still an unreadable model file on those runners.
        try:
            direct = source.read_bytes()
        except PermissionError:
            pass
        else:
            assert direct == DIAMOND.read_bytes()
            denied = replace(denied, model=restricted)
        records = run_jobs((denied, good), processes=2)
        recipe_job = _job(tmp_path, "denied-recipe")
        recipe = ({"read": {"data": str(denied.model)}},)
        build = run_jobs(
            (replace(recipe_job, recipe=recipe), build_neighbor),
            steps={"read": Step(_read_parameter, files=("data",))},
            processes=2,
        )
    finally:
        restricted.chmod(0o700)
    assert _amounts(records[good.row], "healthy") == [10]
    refusal = records[denied.row]
    assert refusal.status == "refused" and not tuple(refusal)
    (issue,) = refusal.issues
    assert issue["rule"] == "read-error"
    assert issue["places"] == [
        {
            "source": str(denied.model),
            "line": 1,
            "column": 1,
            "key_path": [],
        }
    ]
    assert read_run(denied.output).issues == refusal.issues
    assert _amounts(build[good.row], "healthy") == [10]
    assert _amounts(read_run(good.output), "healthy") == [10]
    refused_build = build[recipe_job.row]
    assert refused_build.status == "refused" and refused_build.build["step"] == "read"
    assert refused_build.issues[0]["rule"] == "read-error"
    assert refused_build.issues[0]["places"] == issue["places"]
    assert read_run(recipe_job.output).issues == refused_build.issues

    bad = replace(
        _job(tmp_path, "bad-value"),
        model={"demands": {np.nan: np.datetime64("2025-01-03")}},
    )
    good = _job(tmp_path, "good-value-neighbor", names="healthy")
    records = run_jobs((bad, good))
    assert _amounts(records[good.row], "healthy") == [10]
    refusal = records[bad.row]
    assert refusal.status == "refused" and not tuple(refusal)
    (issue,) = refusal.issues
    assert issue["rule"] == "process-input"
    assert issue["places"][0]["key_path"] == ["model", "demands", "nan"]
    assert read_run(bad.output).issues == refusal.issues
    assert _amounts(read_run(good.output), "healthy") == [10]


def _copy_and_validate(model):
    copied = nm.model_document(model)
    copied["network"]["links"]["ab"]["capacity"] = -1
    return nm.build_model(copied)


def _add_sibling(model):
    document = nm.model_document(model)
    document["questions"]["sibling"] = {"type": "placement", "demands": "d"}
    return nm.build_model(document)


def _edit_question_type(model, /, *, kind):
    document = nm.model_document(model)
    document["questions"]["bad"]["type"] = kind
    return nm.build_model(document)


def test_a_step_refusing_its_own_copy_does_not_blame_the_source_value(tmp_path):
    bad = _job(tmp_path, "bad")
    original = tmp_path / "with-refused-question.yaml"
    original.write_text(DIAMOND.read_text() + "  bad: {type: placement}\n")
    good = replace(
        _job(tmp_path, "unchanged", names=("bad", "healthy")), model=original
    )
    records = run_jobs(
        (
            replace(bad, recipe=({"validate": {}},)),
            replace(good, recipe=({"append": {}},)),
        ),
        steps={
            "validate": Step(_copy_and_validate, writes=("network.links",)),
            "append": Step(_add_sibling, writes=("questions",)),
        },
        processes=2,
    )
    refusal = records[bad.row]
    assert refusal.status == "refused" and refusal.build["step"] == "validate"
    (issue,) = refusal.issues
    # The refusal concerns the generated -1. The source at this path was 11.
    assert issue["rule"] == "range"
    assert issue["places"] == [
        {
            "source": "<records#1>",
            "line": 0,
            "column": 0,
            "key_path": ["network", "links", "ab", "capacity"],
        }
    ]
    untouched = records[good.row]
    assert _amounts(untouched, "healthy") == [10]
    assert untouched["bad"].issues[0]["places"] == [
        {
            "source": str(original),
            "line": 21,
            "column": 8,
            "key_path": ["questions", "bad"],
        }
    ]


def test_restoring_a_question_does_not_restore_its_authored_place(tmp_path):
    source = tmp_path / "with-refused-question.yaml"
    source.write_text(DIAMOND.read_text() + "  bad: {type: placement}\n")
    job = replace(_job(tmp_path, "edited", names=("bad", "healthy")), model=source)
    recipe = (
        {"edit": {"kind": "max_scale"}},
        {"edit": {"kind": "placement"}},
    )
    steps = {"edit": Step(_edit_question_type, writes=("questions",))}
    record = run_jobs((replace(job, recipe=recipe),), steps=steps)[job.row]
    assert _amounts(record, "healthy") == [10]
    assert record["bad"].issues[0]["places"] == [
        {
            "source": "<records#1>",
            "line": 0,
            "column": 0,
            "key_path": ["questions", "bad"],
        }
    ]


def test_replacing_a_numeric_key_drops_its_authored_places():
    stamp = 1_700_000_000_000_000_256
    assert stamp == float(stamp)
    before = {"vars": {"schedule": {stamp: "east", 2: "west"}}}
    after = {"vars": {"schedule": {float(stamp): "east", 2: "west"}}}
    path = ("vars", "schedule")
    schedule = nm.Place("start.yml", 2, 3, path)
    east = nm.Place("start.yml", 3, 5, (*path, stamp))
    west = nm.Place("start.yml", 4, 5, (*path, 2))
    places = (schedule, east, west)

    assert _unchanged(places, before, before) == places
    assert _unchanged(places, before, after) == (west,)
