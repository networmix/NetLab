"""Helpers for independent assertions on published run files."""

from __future__ import annotations

import json
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING

from netlab import read_run
from netlab.views import summary_view

if TYPE_CHECKING:
    from netlab.results import Run


def answer_of(record: dict, name: str) -> dict:
    """An answered question's answer, from the answers document its record keeps."""
    (question,) = [item for item in record["questions"] if item["name"] == name]
    assert question["status"] == "answered", question["issues"]
    (answer,) = question["observation"]["document"]["answers"]
    return answer


def cases_of(record: dict, name: str, study: int = 0) -> list[dict]:
    """The stored cases in their wire format, for checking or editing the record."""
    return answer_of(record, name)["result"]["studies"][study]["cases"]


def viewed_cases_of(record: dict, name: str, study: int = 0) -> list[dict]:
    """The readings of every case, unfolded from the published answer."""
    from netlab_model import unfold_case

    answer = answer_of(record, name)
    cases = answer["result"]["studies"][study]["cases"]
    return [unfold_case(answer, study, index) for index in range(len(cases))]


def fail_placement(
    record: dict, question: str, index: int, reason: str, *, kind: str = "reaction"
) -> None:
    """Keep the plan facts of a case whose solver reported no measurement."""
    study = answer_of(record, question)["result"]["studies"][0]
    case = study["cases"][index]
    if index == 0:
        for later in study["cases"][1:]:
            for name, value in later["readings"].items():
                if value == "control":
                    later["readings"][name] = deepcopy(case["readings"][name])
    plan = (
        "index",
        "down",
        "drop",
        "circuits",
        "causes",
        "cause_weights",
        "chance",
        "occurrences",
        "trace",
        "demand_factors",
    )
    study["cases"][index] = {
        **{field: case[field] for field in plan if field in case},
        "readings": dict.fromkeys(case["readings"], {"unavailable": "failed"}),
        "failed": {"kind": kind, "message": reason, "in_source": True},
    }
    if "selected_cases" in study:
        remaining = [each for each in study["selected_cases"] if each != index]
        if remaining:
            study["selected_cases"] = remaining
        else:
            del study["selected_cases"]


def measured_column(answer: dict, name: str, index: int, study: int = 0) -> list:
    """Edit one measured column of a placement case, taking a copy if shared."""
    cases = answer["result"]["studies"][study]["cases"]
    readings = cases[index]["readings"]
    if readings[name] == "control":
        readings[name] = deepcopy(cases[0]["readings"][name])
    return readings[name]["values"]


def units(case: dict, kind: str = "delivered") -> list[int]:
    """A placement case's units of one kind per demand: delivered, offered or excused."""
    return [demand[f"{kind}_units"] for demand in case["demands"]]


def answer_text(run: Run, name: str) -> list[str]:
    """The lines a run's summary gives for one question."""
    (question,) = [
        item for item in summary_view(run)["questions"] if item["name"] == name
    ]
    return question["text"]


def verdicts(run: Run, name: str) -> list[str]:
    """Only the verdict of each line, without the delivery after it."""
    return [text.split(" · ")[0] for text in answer_text(run, name)]


def reusable(path: Path, key: str | None) -> Run | None:
    """The checked run when its seal and reuse identity match the file."""
    if key is None:
        return None
    try:
        result = read_run(path)
    except ValueError:
        return None
    record = json.loads(path.read_text(encoding="utf-8"))
    body = {name: value for name, value in record.items() if name != "content_sha256"}
    encoded = json.dumps(body, sort_keys=True, allow_nan=False).encode("utf-8")
    intact = record.get("content_sha256") == sha256(encoded).hexdigest()
    if intact and record.get("reuse_key") == result.reuse_key == key:
        return result
    return None


def with_wheel_identities(record):
    """Substitute stable RECORD identities, without changing any measurements."""
    record = deepcopy(record)
    record.pop("reuse_refusal", None)
    record.pop("reuse_key", None)
    record.pop("content_sha256", None)
    for packages in (
        record["provenance"]["packages"],
        record.get("build", {}).get("packages", {}),
    ):
        for name, identity in packages.items():
            if identity.get("reuse_refusal"):
                identity.pop("reuse_refusal")
                identity["record_sha256"] = sha256(
                    f"test RECORD for {name}".encode()
                ).hexdigest()
    return record
