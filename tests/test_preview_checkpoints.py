"""Recipe drafts can end early and keep verified completed steps."""

from concurrent.futures import CancelledError
from dataclasses import replace
from threading import Event
from time import sleep

import pytest
from netlab_model import Index, build_model, model_document
from netlab_topogen import Step, builtin_steps

from netlab import InputError, ModelJob, PreviewStep, preview


def _slow(model):
    sleep(20)
    return model


def _add(name):
    return {"add": {"network": {"nodes": {name: {}}}}}


def test_preview_prefix_zero_and_grants(tmp_path):
    recipe = tmp_path / "draft.yaml"
    recipe.write_text(
        "recipe:\n  - add: {network: {nodes: {A: {}}}}\n  - add: {file: later.yaml}\n"
    )
    job = ModelJob("draft", {}, tmp_path / "out", recipe=recipe)
    assert tuple(preview(job, upto=0, inputs=(recipe,)).nodes.addresses) == ()
    assert tuple(preview(job, upto=1, inputs=(recipe,)).nodes.addresses) == ("A",)
    with pytest.raises(InputError, match="beyond"):
        preview(job, upto=3, inputs=(recipe, tmp_path / "later.yaml"))
    with pytest.raises(InputError, match="later.yaml"):
        preview(job, inputs=(recipe,))


def test_preview_only_checks_step_names_in_the_prefix(tmp_path):
    recipe = tmp_path / "draft.yaml"
    recipe.write_text(
        "recipe:\n  - add: {network: {nodes: {A: {}}}}\n  - unfinished: {}\n"
    )
    job = ModelJob("draft", {}, tmp_path / "out", recipe=recipe, names=("later",))
    assert tuple(preview(job, upto=1).nodes.addresses) == ("A",)
    with pytest.raises(InputError, match="unfinished"):
        preview(job, upto=2)


def test_preview_validates_selected_questions_at_the_full_recipe(tmp_path):
    job = ModelJob(
        "draft", {}, tmp_path / "out", recipe=(_add("A"),), names=("absent",)
    )
    assert tuple(preview(job, upto=0).nodes.addresses) == ()
    with pytest.raises(InputError, match="absent"):
        preview(job, upto=1)


def test_preview_reuses_only_verified_prefix(tmp_path):
    source = tmp_path / "add.yaml"
    source.write_text("network: {nodes: {B: {}}}\n")
    cache = tmp_path / "cache"
    job = ModelJob(
        "draft",
        {},
        tmp_path / "out",
        recipe=(_add("A"), {"add": {"file": source}}, _add("C")),
    )
    events: list[PreviewStep] = []
    first = preview(job, upto=2, reuse=cache, on_step=events.append)
    assert tuple(first.nodes.addresses) == ("A", "B")
    assert [(event.index, event.status) for event in events] == [
        (1, "started"),
        (1, "finished"),
        (2, "started"),
        (2, "finished"),
    ]
    events.clear()
    second = preview(job, reuse=cache, on_step=events.append)
    assert tuple(second.nodes.addresses) == ("A", "B", "C")
    assert [(event.index, event.status) for event in events] == [
        (1, "reused"),
        (2, "reused"),
        (3, "started"),
        (3, "finished"),
    ]
    events.clear()
    edited_job = replace(job, recipe=(*job.recipe[:2], _add("Edited")))
    edited = preview(edited_job, reuse=cache, on_step=events.append)
    assert tuple(edited.nodes.addresses) == ("A", "B", "Edited")
    assert [event.status for event in events] == [
        "reused",
        "reused",
        "started",
        "finished",
    ]
    events.clear()
    source.write_text("network: {nodes: {D: {}}}\n")
    changed = preview(job, reuse=cache, on_step=events.append)
    assert tuple(changed.nodes.addresses) == ("A", "C", "D")
    assert [event.status for event in events] == [
        "reused",
        "started",
        "finished",
        "started",
        "finished",
    ]
    for checkpoint in cache.glob("*.zip"):
        checkpoint.write_bytes(b"not a saved model")
    events.clear()
    assert preview(job, reuse=cache, on_step=events.append) == changed
    assert [event.status for event in events] == ["started", "finished"] * 3


def test_cancel_running_step_and_report_timed_out_step(tmp_path):
    cancel = Event()
    job = ModelJob("draft", {}, tmp_path / "out", recipe=(_add("A"), {"slow": {}}))
    from netlab import builtin_steps

    definitions = {**builtin_steps(), "slow": Step(_slow)}
    events = []

    def progress(step):
        events.append(step)
        if step.name == "slow":
            cancel.set()

    with pytest.raises(CancelledError):
        preview(job, steps=definitions, cancel=cancel, on_step=progress)
    assert [(event.name, event.status) for event in events] == [
        ("add", "started"),
        ("add", "finished"),
        ("slow", "started"),
    ]
    with pytest.raises(InputError, match=r"step 2 \(slow\)") as error:
        preview(job, steps=definitions, build_timeout=2)
    assert error.value.issues[0]["rule"] == "timeout"
    assert error.value.issues[0]["args"] == {"step": "slow", "seconds": 2}


@pytest.mark.parametrize("limit", (None, 30))
def test_preview_tells_where_the_steps_of_a_recipe_add_from(tmp_path, limit):
    part = tmp_path / "part.yaml"
    part.write_text(
        "network: {nodes: {A: {}}}\nrules:\n  - {nodes: A, set: {asn: 7}}\n"
    )
    recipe = tmp_path / "model.yaml"
    recipe.write_text(
        "recipe:\n  - add: {file: part.yaml}\n"
        "  - add:\n      network: {nodes: {B: {}}}\n"
        "      rules:\n        - {nodes: B, set: {asn: 8}}\n"
    )
    job = ModelJob("draft", {}, tmp_path / "out", recipe=recipe)
    places: dict = {}
    model = preview(job, places=places, build_timeout=limit)
    assert tuple(model.nodes.addresses) == ("A", "B")
    found = [places["rules", Index(i), "set", "asn"] for i in range(2)]
    assert [(place.source, place.line) for place in found] == [
        (str(part), 3),
        (str(recipe), 6),
    ]
    assert found[1].key_path[:3] == ("recipe", Index(1), "add")


def _edit(model, *, kind):
    document = model_document(model)
    nodes, rules = document["network"]["nodes"], document.get("rules")
    if kind == "remove":
        del nodes["A"]
    elif kind == "rule":
        del rules[0]
    else:
        nodes["A"]["asn"] = kind
    return build_model(document)


STEPS = {**builtin_steps(), "edit": Step(_edit, writes=("network", "rules"))}
NODES = (
    "  - add:\n      network:\n        nodes:\n          A: {asn: 7}\n          B: {}\n"
)
RULES = """  - add:
      network: {nodes: {A: {}, B: {}}}
      rules:
        - {nodes: A, set: {asn: 7}}
        - {nodes: B, set: {asn: 8}}
"""
EQUAL = RULES.replace("nodes: B, set: {asn: 8}", "nodes: A, set: {asn: 7}")
# The same two rules again, with the keys of the second in another order.
SWAPPED = EQUAL.replace("{asn: 7}", "{asn: 7, attrs.x: 2}", 1).replace(
    "{nodes: A, set: {asn: 7}}", "{set: {attrs.x: 2, asn: 7}, nodes: A}"
)
ASN = ("network", "nodes", "A", "asn")


def _recipe(folder, *entries, start=""):
    path = folder / "model.yaml"
    path.write_text(start + "recipe:\n" + "".join(entries))
    return ModelJob("draft", {}, folder / "out", recipe=path)


@pytest.mark.parametrize("number", (7, 8))
def test_a_record_that_a_later_step_adds_again_has_its_new_place(tmp_path, number):
    part = tmp_path / "part.yaml"
    part.write_text(f"network:\n  nodes:\n    A: {{asn: {number}}}\n")
    job = _recipe(
        tmp_path, NODES, "  - edit: {kind: remove}\n", "  - add: {file: part.yaml}\n"
    )
    places: dict = {}
    preview(job, steps=STEPS, places=places)
    assert (places[ASN].source, places[ASN].line) == (str(part), 3)


@pytest.mark.parametrize(
    ("entries", "path"),
    (
        ((NODES, "  - edit: {kind: 17}\n", "  - edit: {kind: 7}\n"), ASN),
        ((EQUAL, "  - edit: {kind: rule}\n"), ("rules", Index(0), "set", "asn")),
        ((SWAPPED, "  - edit: {kind: rule}\n"), ("rules", Index(0), "set", "asn")),
    ),
)
def test_what_a_step_changed_has_no_place(tmp_path, entries, path):
    places: dict = {}
    preview(_recipe(tmp_path, *entries), steps=STEPS, places=places)
    assert places and path not in places


def test_places_describe_the_last_call(tmp_path):
    job = _recipe(tmp_path, NODES, "  - edit: {kind: remove}\n")
    places: dict = {}
    preview(job, steps=STEPS, places=places, upto=1)
    assert places[ASN].line == 5
    preview(job, steps=STEPS, places=places)
    assert {path[2] for path in places if len(path) > 2} == {"B"}
    with pytest.raises(InputError):
        preview(_recipe(tmp_path, NODES, NODES), steps=STEPS, places=places)
    assert places == {}


@pytest.mark.parametrize(
    ("entries", "start", "lines"),
    (
        # The value of the first step is still there.
        ((NODES, "A"), "", [5, 7]),
        ((NODES, "  - edit: {kind: 17}\n", "A"), "", [7, 8]),
        ((RULES, "  - edit: {kind: rule}\n", "B"), "", [8]),
        ((SWAPPED, "  - edit: {kind: rule}\n", "A"), "", [8]),
        (
            ("  - edit: {kind: 17}\n", "A"),
            "network:\n  nodes: {A: {asn: 7}, B: {}}\n",
            [4, 5],
        ),
        (
            (
                "  - add: {rules: [{nodes: B, set: {asn: 8}}]}\n",
                "  - edit: {kind: rule}\n",
                "B",
            ),
            "network: {nodes: {A: {}, B: {}}}\nrules:\n  - {nodes: A, set: {asn: 7}}\n",
            [7],
        ),
    ),
)
def test_a_refusal_names_the_step_that_changed_a_value_and_not_its_old_line(
    tmp_path, entries, start, lines
):
    *before, node = entries
    rule = f"  - add: {{rules: [{{nodes: {node}, set: {{asn: 9}}}}]}}\n"
    with pytest.raises(InputError, match="conflicting") as refused:
        preview(_recipe(tmp_path, *before, rule, start=start), steps=STEPS)
    assert [place["line"] for place in refused.value.issues[0]["places"]] == lines


EQUIPPED = """components: {P: {attrs.capacity: 8}, Q: {attrs.capacity: 8}}
network:
  nodes: {A: {attrs.role: leaf}, B: {attrs.role: spine}}
  links:
    f:
      ends: [A, B]
      capacity: 8
      metric: 5
      attrs.kind: fabric
      hardware: {component: P, count: 1}
recipe:
  - equipment: {fabric_optics: {leaf->spine: Q, spine->leaf: Q}}
"""


@pytest.mark.parametrize(
    ("field", "lines"),
    (
        ("hardware: {A: {component: P, count: 1}}", [12, 13]),
        ("hardware.component: P", [12, 13]),
        ("metric: 6", [8, 13]),
    ),
)
def test_a_refusal_of_a_whole_field_names_the_step_that_changed_it(
    tmp_path, field, lines
):
    path = tmp_path / "model.yaml"
    path.write_text(f"{EQUIPPED}  - add: {{rules: [{{links: f, set: {{{field}}}}}]}}\n")
    with pytest.raises(InputError, match="conflicting") as refused:
        preview(ModelJob("draft", {}, tmp_path / "out", recipe=path))
    assert [place["line"] for place in refused.value.issues[0]["places"]] == lines
