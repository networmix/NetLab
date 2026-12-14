"""One input grant covers preview, jobs and checks of frozen sources."""

from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest

from netlab import InputError, ModelJob, preview, run_jobs
from netlab.inputs import _Inputs

MODEL = b"physical:\n  A: {attrs.kind: metro}\n"


def test_bound_facts_are_ordered_and_rechecked_from_original_bytes(tmp_path):
    source = tmp_path / "places.yaml"
    source.write_bytes(MODEL)
    spelling = Path("places.yaml")
    grant = _Inputs.from_paths((source,), base=tmp_path)
    assert grant.require(spelling) == source
    facts = [
        {
            "kind": "model",
            "path": str(spelling),
            "sha256": "sha256:" + sha256(MODEL).hexdigest(),
        },
        {
            "kind": "results",
            "input": 1,
            "path": str(source),
            "sha256": "sha256:" + sha256(MODEL).hexdigest(),
        },
    ]
    bound = grant.with_files(facts)
    assert bound.files == tuple(facts)
    bound.files[0]["path"] = "elsewhere.yaml"
    assert bound.files[0]["path"] == str(spelling)
    bound.verify()
    source.write_bytes(MODEL + b"# comment\n")
    with pytest.raises(ValueError, match="changed"):
        bound.verify()


def test_preview_overlay_does_not_grant_the_named_input(tmp_path):
    named = tmp_path / "original.yaml"
    out = tmp_path / "unused"
    job = ModelJob("draft", named, out)
    model = preview(job, source=MODEL, inputs=(named,))
    assert tuple(model.physical.addresses) == ("A",)
    with pytest.raises(InputError) as caught:
        preview(job, source=MODEL, inputs=())
    assert caught.value.issues[0]["rule"] == "input-access"
    assert not named.exists()
    assert not out.exists()


def test_jobs_check_the_original_and_recipe_start_before_opening_dependencies(
    tmp_path, monkeypatch
):
    recipe = tmp_path / "metro.recipe.yaml"
    named = tmp_path / "declared.yaml"
    start = tmp_path / "start.yaml"
    data = tmp_path / "metro.yaml"
    output = tmp_path / "existing.run.json"
    original_open = _Inputs.read
    reads = []

    def observed(grant, path):
        reads.append(path)
        return original_open(grant, path)

    monkeypatch.setattr(_Inputs, "read", observed)
    recipe.write_bytes(
        b"model: start.yaml\nrecipe:\n  - geography: {file: metro.yaml}\n"
    )
    for path in (named, start, data):
        path.write_bytes(MODEL)
    output.write_bytes(b"prior publication")
    job = ModelJob("metro", named, output, recipe=recipe)
    for grant, expected_reads in (
        ((recipe, start, data), []),
        ((recipe, named, start), [recipe]),
    ):
        reads.clear()
        with pytest.raises(ValueError, match="not authorized"):
            run_jobs((job,), inputs=grant)
        assert reads == expected_reads
        assert output.read_bytes() == b"prior publication"
    model = preview(
        replace(job, output=tmp_path / "unused"), inputs=(recipe, named, start, data)
    )
    assert tuple(model.physical.addresses) == ("A",)


def test_refused_setting_cannot_discard_a_declared_source(tmp_path):
    source = tmp_path / "places.yaml"
    original = tmp_path / "previous.run.json"
    source.write_bytes(MODEL)
    original.write_bytes(b"prior publication")
    job = ModelJob("draft", {}, original, results=(source,), names=(1,))
    with pytest.raises(ValueError, match="not authorized"):
        run_jobs((job,), inputs=())
    assert original.read_bytes() == b"prior publication"


def test_pinned_revision_is_checked_even_for_an_editor_override(tmp_path):
    source = tmp_path / "draft.yaml"
    source.write_bytes(MODEL)
    grant = {source: sha256(MODEL).hexdigest()}
    job = ModelJob("draft", source, tmp_path / "unused")
    edited = b"physical:\n  B: {}\n"
    model = preview(job, source=edited, inputs=grant)
    assert tuple(model.physical.addresses) == ("B",)
    source.write_bytes(MODEL + b"# saved since the editor opened it\n")
    with pytest.raises(InputError) as caught:
        preview(job, source=edited, inputs=grant)
    assert caught.value.issues[0]["rule"] == "input-changed"
    assert caught.value.issues[0]["places"][0]["source"] == str(source)


@pytest.mark.parametrize(
    "contents",
    (
        b"unknown: 1\nrecipe:\n  - traffic: {file: traffic.yaml}\n",
        b"recipe:\n  - {sites: {}, traffic: {file: traffic.yaml}}\n",
    ),
)
def test_refused_recipe_checks_a_recognized_optional_file_before_reads(
    tmp_path, contents
):
    recipe = tmp_path / "optional.recipe.yaml"
    recipe.write_bytes(contents)
    job = ModelJob("optional", {}, tmp_path / "unused", recipe=recipe)
    with pytest.raises(InputError) as caught:
        preview(job, inputs=(recipe,))
    assert caught.value.issues[0]["rule"] == "input-access"
    assert caught.value.issues[0]["places"][0]["source"] == str(
        tmp_path / "traffic.yaml"
    )


def test_preview_rejects_an_imported_row_before_inspection(tmp_path, monkeypatch):
    source = tmp_path / "draft.yaml"
    source.write_bytes(MODEL)
    binding = replace(_Inputs.from_paths((source,)), imported=True)
    job = ModelJob("saved", source, tmp_path / "unused", _inputs=binding)

    def unexpected(*args):
        pytest.fail("an imported output hint must not be used to prepare a job")

    monkeypatch.setattr(_Inputs, "read", unexpected)
    with pytest.raises(ValueError, match="imported plan"):
        preview(job)
    with pytest.raises(ValueError, match="imported plan"):
        run_jobs((job,))
    assert not job.output.exists()


def test_refused_sibling_keeps_the_approved_paths_in_its_frozen_facts(tmp_path):
    source = Path(__file__).parent / "data/models/placement_diamond.yaml"
    bad = tmp_path / "invalid.yaml"
    bad.write_bytes(b"units: {resolution: -1}\n")
    good_job = ModelJob(
        "good", source, tmp_path / "good.run.json", names=("healthy",), workers=1
    )
    bad_job = ModelJob("bad", bad, tmp_path / "bad.run.json", workers=1)
    batch = run_jobs(
        (bad_job, good_job),
        inputs={
            bad: sha256(bad.read_bytes()).hexdigest(),
            source: sha256(source.read_bytes()).hexdigest(),
        },
    )
    assert tuple(batch) == ("bad", "good")
    assert batch["bad"].status == "refused"
    assert batch["bad"].issues[0]["places"][0]["source"] == str(bad)
    assert batch["good"].status == "completed"
    assert batch["good"]["healthy"].cases[0].delivered["d"].amount == 10
    bad_plan, good_plan = batch.plan
    assert bad_plan._inputs.files[0]["path"] == str(bad)
    assert good_plan._inputs.files[0]["path"] == str(source)


def test_missing_recipe_file_parameter_retains_its_binding_and_step(tmp_path):
    recipe = tmp_path / "metro.recipe.yaml"
    missing = tmp_path / "absent.yaml"
    recipe.write_bytes(b"recipe:\n  - geography: {file: absent.yaml}\n")
    job = ModelJob("metro", {}, tmp_path / "missing.run.json", recipe=recipe)
    batch = run_jobs((job,), inputs=(recipe, missing))
    run = batch["metro"]
    assert run.status == "refused"
    assert run.build["step"] == "geography"
    assert run.issues[0]["rule"] == "read-error"
    assert run.issues[0]["places"][0]["source"] == str(missing)
    assert batch.plan[0]._inputs.files[-1] == {
        "kind": "step",
        "step": 0,
        "parameter": "file",
        "path": str(missing),
        "sha256": None,
    }


def test_selected_revision_reads_at_most_the_limit_plus_one(tmp_path, monkeypatch):
    from contextlib import contextmanager

    import netlab.inputs as sources

    path = tmp_path / "input.yaml"
    calls = []
    real_open = sources.os.fdopen

    @contextmanager
    def instrumented_open(*args, **kwargs):
        with real_open(*args, **kwargs) as file:

            class ObservedFile:
                def fileno(self):
                    return file.fileno()

                def read(self, size=-1):
                    calls.append(size)
                    return file.read(size)

            yield ObservedFile()

    monkeypatch.setattr(sources.os, "fdopen", instrumented_open)
    for count in (4, 5):
        data = b"x" * count
        path.write_bytes(data)
        grant = _Inputs.from_paths({path: sha256(data).hexdigest()}, max_bytes=4)
        if count == 4:
            assert grant.read(path) == data
        else:
            with pytest.raises(ValueError, match="4 bytes") as caught:
                grant.read(path)
            assert caught.value.refusals[0].rule == "input-too-large"
    assert calls == [5, 5]


def test_empty_grant_can_attach_facts_for_inspection_but_cannot_check_them(
    tmp_path, monkeypatch
):
    source = tmp_path / "unauthorized.yaml"
    binding = _Inputs.from_paths(()).with_files(
        ({"kind": "model", "path": str(source), "sha256": None},), authorize=False
    )

    def unexpected(*args):
        pytest.fail("inspection cannot open a source outside its grant")

    monkeypatch.setattr(_Inputs, "read", unexpected)
    assert binding.files[0]["path"] == str(source)
    with pytest.raises(ValueError, match="not authorized"):
        binding.verify()


def test_run_jobs_refuses_only_the_row_over_the_source_cap(tmp_path):
    source = Path(__file__).parent / "data/models/placement_diamond.yaml"
    data = source.read_bytes()
    oversized = tmp_path / "oversized.yaml"
    oversized_data = data + b"\n"
    oversized.write_bytes(oversized_data)
    grant = {
        source: sha256(data).hexdigest(),
        oversized: sha256(oversized_data).hexdigest(),
    }
    good = ModelJob(
        "good", source, tmp_path / "good.run.json", names=("healthy",), workers=1
    )
    bad = replace(good, row="bad", model=oversized, output=tmp_path / "bad.run.json")

    batch = run_jobs((bad, good), inputs=grant, input_max_bytes=len(data))

    assert batch["bad"].status == "refused"
    assert batch["bad"].issues[0]["rule"] == "input-too-large"
    assert batch["good"]["healthy"].cases[0].delivered["d"].amount == 10
    assert batch.plan[0]._inputs.files[0]["sha256"] is None


@pytest.mark.parametrize("from_file", [False, True], ids=["inline", "file"])
def test_malformed_step_entry_is_refused_without_stopping_a_neighbor(
    tmp_path, from_file
):
    diamond = Path(__file__).parent / "data/models/placement_diamond.yaml"
    geography = tmp_path / "geography.yaml"
    geography.write_bytes(MODEL)
    good = ModelJob(
        "good",
        diamond,
        tmp_path / "good.run.json",
        names="healthy",
        workers=1,
        recipe=({"geography": {"file": str(geography)}},),
    )
    bad_recipe = ({"geography": {"file": str(geography)}, "sites": {}},)
    grant = [diamond]
    place = {
        "source": "<job:bad>",
        "line": 0,
        "column": 0,
        "key_path": ["recipe", {"position": 0}],
    }
    if from_file:
        recipe_file = tmp_path / "bad.recipe.yaml"
        recipe_file.write_text(
            "recipe:\n  - {geography: {file: geography.yaml}, sites: {}}\n"
        )
        bad_recipe = recipe_file
        grant.append(recipe_file)
        place.update(source=str(recipe_file), line=2, column=5)
    bad = replace(good, row="bad", output=tmp_path / "bad.run.json", recipe=bad_recipe)

    with pytest.raises(ValueError, match="not authorized"):
        run_jobs((bad,), inputs=grant)
    assert not bad.output.exists() and not good.output.exists()

    batch = run_jobs((bad, good), inputs=(*grant, geography))
    assert tuple(batch) == ("bad", "good")
    assert batch["bad"].status == batch["bad"].build["status"] == "refused"
    (issue,) = batch["bad"].issues
    assert (issue["rule"], issue["message"], issue["places"]) == (
        "invalid-recipe",
        "Recipe entry 1: expected one step, got geography, sites",
        [place],
    )
    assert batch["good"]["healthy"].cases[0].delivered["d"].amount == 10
    assert batch.plan[0]._inputs.files[-1] == {
        "kind": "step",
        "path": str(geography),
        "step": 0,
        "parameter": "file",
        "sha256": "sha256:" + sha256(MODEL).hexdigest(),
    }
