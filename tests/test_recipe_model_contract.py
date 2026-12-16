"""Model guarantees required by recipe jobs and failure laws."""

import numpy as np
import pytest
from netlab_model import build_model, read_document
from netlab_topogen import Step, run

from netlab import ModelJob, run_jobs
from netlab.failure_law import Rate, build_failure_policies
from netlab.pipeline import _build_document

COLLISION = b"""\
physical:
  t: {ends: [h/P, h/Q]}
  h:
    physical:
      P: {}
      Q: {}
      s: {ends: [P, Q], segments: [/t]}
      r: {count: 1, ends: [P, Q]}
      r[01]: {segments: [s]}
      r[1]: {segments: [/h/s]}
"""


@pytest.mark.filterwarnings(
    "ignore:Setting the (dtype|shape) on a NumPy array:DeprecationWarning"
)
@pytest.mark.parametrize("edit", ["dtype", "shape"])
def test_step_array_metadata_edits_leave_failure_law_weights_intact(edit):
    def network(length):
        return build_model(
            {
                "physical": {
                    "A": {},
                    "B": {},
                    "road": {
                        "ends": ["A", "B"],
                        "length": length,
                        "attrs.kind": "segment",
                    },
                }
            }
        )

    start = network(10)
    other = network(17)
    initial = start.physical.effective("length").value.ints
    expected_shape = initial.shape
    expected_dtype = initial.dtype

    def edit_array(model):
        array = model.physical.effective("length").value.ints
        assert not array.flags.writeable
        if edit == "dtype":
            array.dtype = np.float64
        else:
            array.shape = (1, array.size)
        return model

    result, _ = run([{"touch": {}}], start=start, steps={"touch": Step(edit_array)})
    assert result is start
    policies = build_failure_policies(
        {"a": result, "b": other},
        {"cut": {"physical": "road", "weight_by": "length", "any": 1}},
        {"cut": Rate(1, "example")},
    )
    assert [policy.modes[0].weight for policy in policies.values()] == [10, 17]
    current = start.physical.effective("length").value.ints
    assert (current.shape, current.dtype) == (expected_shape, expected_dtype)


@pytest.mark.parametrize("writes", [(), ("physical",)], ids=["forbidden", "allowed"])
def test_unwritable_recipe_result_is_refused_when_the_step_builds_it(tmp_path, writes):
    returned = []

    def emit(_start):
        model = build_model(read_document(COLLISION, name="collision.yml"))
        returned.append(True)
        return model

    job = ModelJob("emit", {}, tmp_path / "emit.run.json")
    recipe = read_document(b"recipe:\n  - emit: {}\n", name="emit.recipe.yml")
    _, record, step, _, _ = _build_document(
        job, ({"emit": {}},), {"emit": Step(emit, writes=writes)}, (), recipe
    )
    assert step == "emit" and record["status"] == "refused"
    assert [place for issue in record["issues"] for place in issue["places"]] == [
        {
            "source": "collision.yml",
            "line": 9,
            "column": 25,
            "key_path": ["physical", "h", "physical", "r[01]", "segments"],
        },
        {
            "source": "collision.yml",
            "line": 10,
            "column": 24,
            "key_path": ["physical", "h", "physical", "r[1]", "segments"],
        },
        {
            "source": "emit.recipe.yml",
            "line": 2,
            "column": 11,
            "key_path": ["recipe", {"position": 0}, "emit"],
        },
    ]
    assert returned == []


def test_model_job_refuses_conflicting_physical_declarations(tmp_path):
    valid_file = tmp_path / "valid.yml"
    invalid_file = tmp_path / "collision.yml"
    valid_file.write_bytes(COLLISION.replace(b"      r[1]: {segments: [/h/s]}\n", b""))
    invalid_file.write_bytes(COLLISION)
    valid = ModelJob("valid", valid_file, tmp_path / "valid.run.json")
    invalid = ModelJob("invalid", invalid_file, tmp_path / "invalid.run.json")

    batch = run_jobs([valid, invalid])

    assert batch["valid"].status == "completed"
    assert list(batch["valid"]) == []
    refused = batch["invalid"]
    assert refused.status == "refused"
    assert [
        (place["source"], place["line"], place["column"])
        for issue in refused.issues
        for place in issue["places"]
    ] == [(str(invalid_file), 9, 25), (str(invalid_file), 10, 24)]
