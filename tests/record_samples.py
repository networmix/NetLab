"""Run-record fixtures: installed identities and small answered outcomes."""

import json
from copy import deepcopy
from fractions import Fraction
from hashlib import sha256
from importlib.metadata import version
from math import ceil
from pathlib import Path

import netlab_model as nm
import numpy as np

from netlab.artifacts import fingerprint
from netlab.run_record import RUN_SCHEMA, run_key

# The sample answers' model: one demand of rate 4 and a max_scale question on
# the grid of 1/2 for each name a sample answers.
SAMPLE_QUESTIONS = ("q", "scale_a", "scale_b", "transit_scale")
_RESOLUTION = Fraction(1, 2)
_MODEL = nm.build_model(
    {
        "network": {
            "nodes": {"A": {}, "B": {}},
            "links": {"ab": {"ends": ["A", "B"], "capacity": 1000}},
        },
        "domains": {
            "net": {"nodes": "**", "forwarding": {"routing": "shortest_paths"}}
        },
        "demands": {"d": {"source": "A", "destination": "B", "rate": 4}},
        "questions": {
            name: {"type": "max_scale", "demands": "d", "resolution": 0.5}
            for name in SAMPLE_QUESTIONS
        },
    }
)
# The engine versions the sample answers name, as the sample record installs them.
_ENGINES = {"ngraph": "sample", "netgraph-core": "sample"}


def answer_of(record: dict, name: str) -> dict:
    """An answered question's answer, from the answers document its record keeps."""
    (question,) = [item for item in record["questions"] if item["name"] == name]
    assert question["status"] == "answered", question["issues"]
    (answer,) = question["observation"]["document"]["answers"]
    return answer


def cases_of(record: dict, name: str, study: int = 0) -> list[dict]:
    """The cases of one study of an answered question, in case order."""
    return answer_of(record, name)["result"]["studies"][study]["cases"]


def units(case: dict, kind: str = "delivered") -> list[int]:
    """A placement case's units of one kind per demand: delivered, offered or excused."""
    return [demand[f"{kind}_units"] for demand in case["demands"]]


def reusable(path: Path, key: str | None) -> dict | None:
    """The record saved at ``path`` when it is intact and its identity is ``key``."""
    record = json.loads(path.read_text(encoding="utf-8"))
    body = {name: value for name, value in record.items() if name != "content_sha256"}
    intact = record.get("content_sha256") == fingerprint(body)
    if key and record.get("reuse_key") == key and intact and run_key(record) == key:
        return record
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


def _totals(asked: int, delivered: int) -> nm.PlacementTotals:
    return nm.PlacementTotals(
        asked,
        delivered,
        asked - delivered,
        0,
        0,
        asked - delivered,
        Fraction(delivered, asked) if asked else 1,
        delivered == asked,
    )


def _scale_document(name: str, scale: Fraction | None) -> dict:
    """The module's answers document of a healthy case whose largest factor is ``scale``.

    The search proves it: ``scale`` fits and the next multiple of 1/2 does
    not; with no scale, 1/2 does not fit. The solver's bound is that next
    multiple.
    """
    request = nm.ask(_MODEL, name)
    if scale is None:
        probes = (nm.ScaleProbe(0, _RESOLUTION, "infeasible", _totals(2, 1)),)
        evidence = nm.CaseEvidence(
            None,
            None,
            search=nm.ScaleSearch("resolution", None, probes, bound=_RESOLUTION),
        )
    else:
        units, next_units = ceil(4 * scale), ceil(4 * (scale + _RESOLUTION))
        probes = (
            nm.ScaleProbe(0, scale, "feasible", _totals(units, units)),
            nm.ScaleProbe(
                1, scale + _RESOLUTION, "infeasible", _totals(next_units, units)
            ),
        )
        row = nm.RowEvidence(
            nm.RowDelivery(units, None, 0, 0, units, units, 0, 0, "delivered"),
            reference_request_units=units,
            reference_shortfall_units=0,
        )
        evidence = nm.CaseEvidence(
            (row,),
            _totals(units, units),
            search=nm.ScaleSearch("resolution", 0, probes, bound=scale + _RESOLUTION),
        )
    none = np.zeros((1, 1), dtype=np.int64)
    study = nm.ResultStudy(
        None,
        ("ok",),
        none,
        none,
        none,
        none,
        none,
        None,
        None,
        (4,),
        (4,),
        (0,),
        (None,),
        leaves=request.leaves,
        leaf_amounts={},
        state=0,
        evidence=(evidence,),
        scale=(scale,),
    )
    units_report = nm.StaticEvidence(
        nm.UnitsReport(
            Fraction(1),
            "manual",
            Fraction(1, 1000),
            True,
            "declared",
            None,
            None,
            None,
            None,
            0,
            0,
            (),
        )
    )
    result = nm.Result(request.token, Fraction(1), (study,), evidence=units_report)
    answer = nm.attach(_MODEL, request, result)
    return nm.project_answers(_MODEL, [answer], versions=_ENGINES)


def max_scale_outcome(
    name: str, scale: str | None, *, status: str = "answered"
) -> dict:
    """A max_scale outcome of one healthy case whose search found ``scale``.

    The outcome passes the record check of a record with ``sample_provenance``.
    Another ``status`` gives the shape the runner writes for a question it
    refused or could not answer.
    """
    assert name in SAMPLE_QUESTIONS
    if status != "answered":
        # The shape the runner writes for a question it refused or could not answer.
        refusal = {
            "rule": "engine-refused",
            "message": f"{name} refused",
            "elements": [],
            "places": [],
            "missing_rule": None,
        }
        return {
            "name": name,
            "status": status,
            "duration": None,
            "issues": [refusal] if status == "refused" else [],
            "missing_inputs": ["inputs"] if status == "not_answered" else [],
            "failure_seeds": [],
            "expected": None,
            "observation": None,
        }
    document = _scale_document(name, None if scale is None else Fraction(scale))
    return {
        "name": name,
        "status": status,
        "duration": 0.0,
        "issues": [],
        "missing_inputs": [],
        "failure_seeds": [None],
        "expected": {"kind": "max_scale", "answer_sha256": fingerprint(document)},
        "observation": {"kind": "max_scale", "document": document},
    }


def sample_provenance() -> dict:
    """The model view and installed versions the sample answers name."""
    return {
        "model": {"view_digest": nm.view_digest(_MODEL)},
        "packages": {
            "netlab-model": {"version": version("netlab-model")},
            **{name: {"version": number} for name, number in _ENGINES.items()},
        },
    }


def sample_record(questions: list[dict], *, totals: dict | None = None) -> dict:
    """A completed row of sample outcomes, priced when ``totals`` are given."""
    return {
        "schema": RUN_SCHEMA,
        "row": "r",
        "status": "completed",
        "duration": 0.0,
        "settings": {"timeout": None, "names": [], "outputs": {}},
        "questions": questions,
        "requested_questions": [question["name"] for question in questions],
        "issues": [],
        "provenance": {
            **sample_provenance(),
            **({} if totals is None else {"equipment_totals": totals}),
        },
    }
