"""Public preview checks Model and TopoGen inputs without publishing."""

from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from threading import Event

import pytest
from netlab_model import build_model, model_document
from netlab_topogen import Step

from netlab import InputError, ModelJob, builtin_steps, preview

DRAWN = Path(__file__).parent / "data/models/drawn_time.yaml"


def _keep(model):
    return model


def _wait(model):
    Event().wait()
    return model


def test_preview_preserves_the_original_model_and_never_uses_the_output(tmp_path):
    source = tmp_path / "draft.yaml"
    source.write_bytes(b"physical:\n  West: {}\n")
    output = tmp_path / "existing.run.json"
    output.write_bytes(b"prior publication")
    job = ModelJob("draft", source, output)
    model = preview(job, inputs=(source,))
    assert tuple(model.physical.addresses) == ("West",)
    assert model.sources[0].name == str(source)
    assert model.sources[0].data == b"physical:\n  West: {}\n"
    assert output.read_bytes() == b"prior publication"

    edited = b"physical:\n  East: {}\n"
    model = preview(job, inputs=(source,), source=edited, build_timeout=25)
    assert tuple(model.physical.addresses) == ("East",)
    assert model.sources[0].name == str(source)
    assert model.sources[0].data == edited
    assert source.read_bytes() == b"physical:\n  West: {}\n"
    assert output.read_bytes() == b"prior publication"

    with pytest.raises(InputError) as caught:
        preview(job, inputs=(source,), source=b"units: {resolution: -1}\n")
    (issue,) = caught.value.issues
    assert issue["places"] == [
        {
            "source": str(source),
            "line": 1,
            "column": 21,
            "key_path": ["units", "resolution"],
        }
    ]
    assert output.read_bytes() == b"prior publication"


def test_preview_uses_the_chosen_step_set_and_recipe_directory(tmp_path):
    recipe = tmp_path / "metro.recipe.yaml"
    geo = tmp_path / "metro.yaml"
    recipe.write_bytes(b"recipe:\n  - geography: {file: metro.yaml}\n  - keep: {}\n")
    geo.write_bytes(b"physical:\n  Metro: {attrs.kind: metro}\n")
    output = tmp_path / "never-created.run.json"
    job = ModelJob("metro", {}, output, recipe=recipe)
    steps = {**builtin_steps(), "keep": Step(_keep)}
    steps["unused"] = Step(lambda model: model)
    model = preview(job, inputs=(recipe, geo), steps=steps, build_timeout=25)
    assert tuple(model.physical.addresses) == ("Metro",)
    assert model.physical.column("attrs.kind").value_at(0) == "metro"
    assert "keep" not in builtin_steps()
    with pytest.raises(InputError) as caught:
        preview(job, inputs=(recipe, geo), steps={})
    assert caught.value.issues[0]["places"][0]["key_path"] == [
        "recipe",
        {"position": 0},
        "geography",
    ]
    assert not output.exists()


def test_preview_locates_a_refusal_in_the_inline_model(tmp_path):
    recipe = tmp_path / "draft.recipe.yaml"
    recipe.write_bytes(b"recipe:\n  - keep: {}\n")
    job = ModelJob("draft", {}, tmp_path / "never-created", recipe=recipe)
    model = preview(job, steps={"keep": Step(_keep)}, inputs=(recipe,))
    assert tuple(model.physical.addresses) == ()
    with pytest.raises(InputError) as caught:
        preview(
            job,
            steps={"keep": Step(_keep)},
            inputs=(recipe,),
            source=b"units: {resolution: -1}\nrecipe:\n  - keep: {}\n",
        )
    assert caught.value.issues[0]["places"] == [
        {
            "source": str(recipe),
            "line": 1,
            "column": 21,
            "key_path": ["units", "resolution"],
        }
    ]


@pytest.mark.parametrize("upto", [None, 0])
def test_preview_applies_the_seed_to_the_selected_drawn_time_leaf_only(tmp_path, upto):
    source = tmp_path / "seed.yaml"
    data = (
        DRAWN.read_bytes()
        + b"""\
  static:
    type: placement
    demands: gold
    failures: [one-link]
    iterations: 4
    seed: 7
  timed-exact: {type: loss_over_time, demands: gold, horizon: 4}
  timed-other:
    type: loss_over_time
    demands: gold
    horizon: 4
    failures: [one-link]
    iterations: 4
    seed: 11
"""
    )
    source.write_bytes(data)
    job = ModelJob(
        "seed", source, tmp_path / "unused", names=("**/timed",), time_seed=0
    )
    model = preview(job, inputs=(source,), upto=upto)
    questions = model_document(model)["questions"]
    assert questions["timed"]["seed"] == 0
    assert questions["timed-other"]["seed"] == 11
    assert questions["static"]["seed"] == 7
    assert "seed" not in questions["timed-exact"]
    assert model.sources[0].name == str(source)
    assert model.sources[0].data == data
    assert model.sources[0].overrides == ((("questions", "timed", "seed"), 0),)
    all_drawn = model_document(preview(replace(job, names=()), inputs=(source,)))[
        "questions"
    ]
    assert all_drawn["timed"]["seed"] == all_drawn["timed-other"]["seed"] == 0
    assert source.read_bytes() == data


def test_preview_stops_a_stalled_build_without_publishing(tmp_path):
    job = ModelJob("watchdog", {}, tmp_path / "unused", recipe=({"custom": {}},))
    model = preview(job, steps={"custom": Step(_keep)}, build_timeout=25)
    assert tuple(model.physical.addresses) == ()
    with pytest.raises(InputError) as caught:
        preview(job, steps={"custom": Step(_wait)}, build_timeout=0.25)
    assert caught.value.issues[0]["rule"] == "timeout"
    assert not job.output.exists()


def test_preview_overlays_the_named_start_of_an_inline_recipe(tmp_path):
    source = tmp_path / "start.yaml"
    source.write_bytes(b"physical: {West: {}}\n")
    job = ModelJob("start", source, tmp_path / "unused", recipe=({"keep": {}},))
    model = preview(
        job,
        steps={"keep": Step(_keep)},
        inputs=(source,),
        source=b"physical: {East: {}}\n",
    )
    assert tuple(model.physical.addresses) == ("East",)
    assert model.sources[0].name == str(source)
    assert source.read_bytes() == b"physical: {West: {}}\n"


@pytest.mark.parametrize("name", ["unregistered", 17])
def test_inline_recipe_failure_exposes_job_step_location(tmp_path, name):
    job = ModelJob("metro", {}, tmp_path / "unused", recipe=({name: {}},))
    with pytest.raises(InputError) as caught:
        preview(job, steps={})
    assert caught.value.issues[0]["rule"] == "invalid-recipe"
    assert caught.value.issues[0]["places"] == [
        {
            "source": "<job:metro>",
            "line": 0,
            "column": 0,
            "key_path": ["recipe", {"position": 0}, name],
        }
    ]


def test_preview_applies_the_same_byte_limit_to_editor_text_and_recipe_dependencies(
    tmp_path,
):
    source = tmp_path / "draft.yaml"
    dependency = tmp_path / "geography.yaml"
    recipe = tmp_path / "build.recipe.yaml"
    recipe.write_bytes(b"recipe:\n  - geography: {file: geography.yaml}\n")
    output = tmp_path / "unused"
    limit = 64
    edited = b"{}\n#" + b"x" * (limit - 4)
    draft = ModelJob("draft", source, output)
    model = preview(draft, source=edited, inputs=(source,), input_max_bytes=limit)
    assert tuple(model.physical.addresses) == ()
    with pytest.raises(InputError) as caught:
        preview(draft, source=edited + b"x", inputs=(source,), input_max_bytes=limit)
    assert caught.value.issues[0]["rule"] == "input-too-large"
    assert caught.value.issues[0]["places"][0]["source"] == str(source)

    geography = b"physical: {Metro: {attrs.kind: metro}}\n#"
    geography += b"x" * (limit - len(geography))
    assert len(geography) == limit
    recipe_job = ModelJob("build", {}, output, recipe=recipe)
    for data in (geography, geography + b"x"):
        dependency.write_bytes(data)
        grant = {
            path: sha256(path.read_bytes()).hexdigest() for path in (recipe, dependency)
        }
        if len(data) == limit:
            model = preview(recipe_job, inputs=grant, input_max_bytes=limit)
            assert tuple(model.physical.addresses) == ("Metro",)
        else:
            with pytest.raises(InputError) as caught:
                preview(recipe_job, inputs=grant, input_max_bytes=limit)
            assert caught.value.issues[0]["rule"] == "input-too-large"
            assert caught.value.issues[0]["places"][0]["source"] == str(dependency)
    assert not output.exists()


def _refuse_generated_resolution(model):
    document = model_document(model)
    document["units"]["resolution"] = -1
    return build_model(document)


def test_step_refusal_adds_a_recipe_place_only_for_a_recipe_file(tmp_path):
    source = tmp_path / "model.yaml"
    source.write_text("units: {resolution: 1}\n")
    output = tmp_path / "unused"
    steps = {"reject": Step(_refuse_generated_resolution, writes=("units",))}
    generated_place = {
        "source": "<records#1>",
        "line": 0,
        "column": 0,
        "key_path": ["units", "resolution"],
    }

    inline = ModelJob("inline", source, output, recipe=({"reject": {}},))
    with pytest.raises(InputError) as caught:
        preview(inline, steps=steps, inputs=(source,))
    assert caught.value.issues[0]["rule"] == "range"
    assert caught.value.issues[0]["places"] == [generated_place]

    recipe = tmp_path / "check.recipe.yaml"
    recipe.write_text(source.read_text() + "recipe:\n  - reject: {}\n")
    authored = ModelJob("authored", {}, output, recipe=recipe)
    with pytest.raises(InputError) as caught:
        preview(authored, steps=steps, inputs=(recipe, source))
    assert caught.value.issues[0]["rule"] == "range"
    assert caught.value.issues[0]["places"] == [
        {**generated_place, "source": str(recipe), "line": 1, "column": 21},
        {
            "source": str(recipe),
            "line": 3,
            "column": 13,
            "key_path": ["recipe", {"position": 0}, "reject"],
        },
    ]
    assert source.read_text() == "units: {resolution: 1}\n"
    assert not output.exists()


def test_preview_validates_the_start_before_staging_its_dependencies(tmp_path):
    source = tmp_path / "start.yaml"
    source.write_text("units: {resolution: -1}\n")
    missing = tmp_path / "absent.yaml"
    recipe = tmp_path / "check.recipe.yaml"
    recipe.write_text(
        source.read_text() + "recipe:\n  - geography: {file: absent.yaml}\n"
    )
    job = ModelJob("check", {}, tmp_path / "unused", recipe=recipe)

    with pytest.raises(InputError) as caught:
        preview(job, inputs=(recipe, source, missing))

    (issue,) = caught.value.issues
    assert issue["rule"] == "range"
    assert issue["places"] == [
        {
            "source": str(recipe),
            "line": 1,
            "column": 21,
            "key_path": ["units", "resolution"],
        }
    ]
