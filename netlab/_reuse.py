"""Reuse checked answers of a freshly prepared model after a price change."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping
from io import BytesIO
from pathlib import Path
from stat import S_ISREG
from typing import TYPE_CHECKING

from .artifacts import fingerprint, run_packages
from .run_record import (
    RUN_SCHEMA,
    _decode_record,
    _digest,
    _read_record,
    _same_typed,
    _time_captures,
    _time_runs,
)

if TYPE_CHECKING:
    from netlab_model import Model

# The only component declarations that model_cost reads and forwarding does not.
_PRICES = frozenset({"capex", "capex_per_length", "power", "power_max"})
_PRICE = re.compile(rf"(?<![\w-])(?<!attrs\.)({'|'.join(sorted(_PRICES))})(?![\w-])")
# Worker count, timeout and equipment totals do not enter a question.
_EXECUTION = frozenset({"timeout", "workers", "price_equipment"})


def _mentions_price(value: object) -> bool:
    """A rule or selection referring to a price makes the model ineligible."""
    if isinstance(value, dict):
        return any(
            _mentions_price(key)
            or _mentions_price(
                {f"attrs.{name}": val for name, val in item.items()}
                if key == "attrs" and isinstance(item, dict)
                else item
            )
            for key, item in value.items()
        )
    if isinstance(value, list):
        return any(_mentions_price(item) for item in value)
    return isinstance(value, str) and _PRICE.search(value) is not None


def _answer_basis(document: str) -> dict:
    """The compact effective model, with the unused component prices removed."""
    data = json.loads(document)
    if not isinstance(components := data.get("components"), dict):
        return data
    stripped = {
        **data,
        "components": {
            name: {key: item for key, item in part.items() if key not in _PRICES}
            if isinstance(part, dict)
            else part
            for name, part in components.items()
        },
    }
    return data if _mentions_price(stripped) else stripped


def _question_settings(settings: dict) -> dict:
    return {key: item for key, item in settings.items() if key not in _EXECUTION}


def _study_scope(study: dict | None) -> tuple | None:
    if study is None:
        return None
    return study["path"], study["settings"]


def _rebind_time(record: dict, model: Model) -> None:
    from netlab_model import write_model

    digest = _digest(write_model(model).encode())
    captures = []
    for question in record["questions"]:
        observation = question["observation"]
        if observation["kind"] != "loss_over_time":
            continue
        document = observation["document"]
        for _, run in _time_runs(observation):
            run["context"]["model"]["document_digest"] = digest
        captures.extend(_time_captures(observation))
        answer_digest = fingerprint(document)
        question["expected"]["answer_sha256"] = answer_digest
        limits = record["provenance"].get("loads", {}).get("questions", {})
        if question["name"] in limits:
            limits[question["name"]]["answer_sha256"] = answer_digest
    record["provenance"]["time_captures"] = captures


def earlier_answers(
    path: Path,
    model: Model,
    current: dict,
    provenance: dict,
    build_packages: Mapping | None,
) -> dict | None:
    """Read one eligible record and check it before transferring its answers."""
    try:
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NONBLOCK), "rb") as stream:
            if not S_ISREG(os.fstat(stream.fileno()).st_mode):
                return None
            record = _read_record(path, BytesIO(stream.read()))
        if (
            record["schema"] != RUN_SCHEMA
            or record["status"] != "completed"
            or not record.get("reuse_key")
            or record["row"] != current["row"]
            or not _same_typed(record["coordinates"], current["coordinates"])
            or not _same_typed(
                _study_scope(record.get("study")), _study_scope(current.get("study"))
            )
            or not _same_typed(
                _question_settings(record["settings"]),
                _question_settings(current["settings"]),
            )
            or ("build" in record) != (build_packages is not None)
            or record.get("build", {}).get("custom_steps") is True
        ):
            return None
        old = record["provenance"]
        timed = "time_captures" in old
        solve_packages = (
            run_packages(built=False, timed=True) if timed else provenance["packages"]
        )
        if build_packages is not None and record["build"]["packages"] != build_packages:
            return None
        if old["packages"] != {**(build_packages or {}), **solve_packages}:
            return None
        if (
            any(
                not _same_typed(old[key], provenance[key])
                for key in ("tables", "results_count", "failure_laws", "metrics")
            )
            or old["model"]["view_digest"] != provenance["model"]["view_digest"]
            or not _same_typed(
                _answer_basis(old["model"]["document"]),
                _answer_basis(provenance["model"]["document"]),
            )
        ):
            return None
        _decode_record(record)
        if timed:
            _rebind_time(record, model)
        return {
            **current,
            "questions": record["questions"],
            "requested_questions": record["requested_questions"],
            "provenance": {
                **provenance,
                "packages": solve_packages,
                "answers_from": record["content_sha256"],
                **{
                    key: old[key]
                    for key in ("time_captures", "time_metrics_version", "loads")
                    if key in old
                },
            },
        }
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        IndexError,
        RecursionError,
    ):
        return None
