"""Integrity checks for published model runs."""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from fractions import Fraction
from hashlib import sha256
from io import TextIOWrapper
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, BinaryIO, TypedDict

from .artifacts import fingerprint

if TYPE_CHECKING:
    from netlab_model import (
        Answer,
        Model,
        RequestNetwork,
        RequestUnits,
        Source,
        TimeStudy,
    )

    from .results import Issue, Run, StaticSelection, TimeSelection

RUN_SCHEMA = "netlab-run/10"
# The statuses run_jobs publishes; only a completed row has answers.
STATUSES = ("completed", "timeout", "failed", "refused", "not_answered")
# The readings a job may ask NetGraph to keep, as NetGraph's output flags.
OUTPUTS = frozenset(
    (
        "residual",
        "edge_reservations",
        "min_cut",
        "saturated_boundary_edges",
        "cost_distribution",
        "plan",
        "by_tunnel",
        "by_source",
        "drops_by_edge",
        "loads",
        "edge_flows",
        "reference_cost",
    )
)


class PublicationError(ValueError):
    """A row could not be published."""


def _digest(data: bytes) -> str:
    return "sha256:" + sha256(data).hexdigest()


def _same_typed(left: object, right: object) -> bool:
    """Compare nested data by type and value, including mapping keys."""
    if type(left) is not type(right):
        return False
    if isinstance(left, float) and isinstance(right, float):
        return left.hex() == right.hex()
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        typed = {(type(key), key): item for key, item in right.items()}
        return len(left) == len(typed) and all(
            (type(key), key) in typed and _same_typed(item, typed[type(key), key])
            for key, item in left.items()
        )
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(map(_same_typed, left, right))
    return left == right


def _text_keys(value: object) -> bool:
    """Whether every mapping in ``value``, at any level, has only text keys."""
    if isinstance(value, Mapping):
        return all(type(key) is str and _text_keys(item) for key, item in value.items())
    if isinstance(value, (list, tuple)):
        return all(_text_keys(item) for item in value)
    return True


_STEP_FACTS = ("failure_pools", "augmented_links", "unused_names", "assumptions")
"""What a step of a build trace can add to its digests."""


def _check_build_steps(
    steps: object, *, model_digest: str | None = None, timed: bool = False
) -> Sequence[Mapping]:
    """Check NetLab's timing and JSON fields and return the TopoGen records."""
    from netlab_topogen import check_records

    if not isinstance(steps, (list, tuple)) or not steps:
        raise ValueError("missing build steps")
    records = []
    for index, step in enumerate(steps):
        if not isinstance(step, Mapping):
            raise ValueError(f"build step {index + 1} must be a mapping")
        if timed and "duration" in step:
            _check_elapsed(step, "duration", f"build.steps[{index}]")
            step = dict(step)
            del step["duration"]
        records.append(step)
    check_records(records, model_digest=model_digest)
    for index, step in enumerate(records):
        raised = step.get("augmented_links", {})
        if not isinstance(raised, dict) or any(
            not isinstance(change, dict) or change.keys() != {"before", "after"}
            for change in raised.values()
        ):
            raise ValueError(
                f"build.steps[{index}].augmented_links must give each link's "
                "capacity before and after"
            )
        unused = step.get("unused_names", {})
        if not isinstance(unused, dict) or any(
            not isinstance(names, list) or any(type(name) is not str for name in names)
            for names in unused.values()
        ):
            raise ValueError(
                f"build.steps[{index}].unused_names must give a list of names for "
                "each option"
            )
        if not _text_keys(step["parameters"]):
            raise ValueError(
                f"step {step['name']!r} parameters have a key that is not text at some "
                "level; the record's JSON would write it as text"
            )
        for field in _STEP_FACTS:
            if not _text_keys(step.get(field)):
                raise ValueError(
                    f"build.steps[{index}].{field} must have text-only keys"
                )
    return records


def _file_inputs(sources: Iterable[Source], kind: str) -> list[dict]:
    """The files a model or its recorded results were read from, by the bytes parsed.

    The module keeps the bytes it parsed. Reopening paths could attest to
    different inputs if an editor replaced a file while the job ran. A
    producer's mapping has no bytes and is no file.
    """
    return [
        {
            "kind": "library" if source.library else kind,
            "path": source.name,
            "sha256": _digest(source.data),
        }
        for source in sources
        if source.data is not None
    ]


def priced_totals(totals: object) -> dict[str, Fraction]:
    """The exact CAPEX and power of a priced row, as the worker writes them."""
    from netlab_model import fraction_text

    if not isinstance(totals, Mapping) or totals.keys() != {"capex", "power"}:
        raise ValueError("provenance.equipment_totals must give capex and power")
    amounts = {}
    for field in ("capex", "power"):
        value = totals[field]
        amount = _exact(value) if type(value) is str else None
        if amount is None or amount < 0 or fraction_text(amount) != value:
            raise ValueError(
                f"provenance.equipment_totals.{field} is not an exact "
                f"nonnegative number: {value!r}"
            )
        amounts[field] = amount
    return amounts


def _invalid(
    question: dict, field: str, problem: str = "is missing or invalid"
) -> ValueError:
    return _LocatedError(f"{field} {problem}", (f"Question {question.get('name')!r}",))


def _required(question: dict, path: str, kind: type) -> None:
    """Require a field of type ``kind`` at the question's dotted ``path``."""
    value: object = question
    for key in path.split("."):
        value = value.get(key) if isinstance(value, dict) else None
    if not isinstance(value, kind):
        raise _invalid(question, path)


def _study_seeds(question: dict, answer: dict) -> bool:
    """Whether the question's ``failure_seeds`` are its answer's study seeds, in order.

    A drawn study's seed is a whole number; a study that draws nothing has ``None``.
    """
    listed = question["failure_seeds"]
    seeds = [study.get("seed") for study in answer["result"]["studies"]]
    return len(listed) == len(seeds) and all(
        seed is None if given is None else type(given) is int and given == seed
        for given, seed in zip(listed, seeds, strict=True)
    )


def _exact(value: str) -> Fraction | None:
    """Read the exact amount written as a string in the record."""
    from netlab_model import read_fraction

    try:
        return read_fraction(value)
    except (ValueError, ZeroDivisionError):
        return None


# The statuses of a question without an answer, each with the field that says why.
_UNANSWERED = {"refused": "issues", "not_answered": "missing_inputs"}


def _check_unanswered(question: dict) -> None:
    """A question without an answer keeps the shape the runner writes for it.

    Each reason is one the command can print: a refusal names its rule, and
    a missing input is a name.
    """
    reason = _UNANSWERED[question["status"]]
    other = "missing_inputs" if reason == "issues" else "issues"
    for field in ("expected", "observation"):
        if field not in question:
            raise _invalid(question, field)
    if question["expected"] is not None or question["observation"] is not None:
        raise _invalid(question, "status", "does not match the attached answer")
    if not question[reason]:
        raise _invalid(question, reason)
    if question[other]:
        raise _invalid(question, other)
    readable = _readable_issue if reason == "issues" else _input_name
    for index, entry in enumerate(question[reason]):
        if not readable(entry):
            raise _invalid(question, f"{reason}[{index}]")


def _input_name(entry: object) -> bool:
    return isinstance(entry, str) and bool(entry)


def _readable_issue(issue: object) -> bool:
    """An issue with a rule, and the message and places the command prints."""
    from .results import Issue, _path_step

    if (
        not isinstance(issue, dict)
        or issue.keys() - Issue.__annotations__.keys()
        or not _input_name(issue.get("rule"))
    ):
        return False
    if "message" in issue and not isinstance(issue["message"], str):
        return False
    if "args" in issue and (
        not isinstance(issue["args"], dict)
        or any(
            not _input_name(name)
            or (value is not None and type(value) not in (str, int, float))
            or (type(value) is float and not math.isfinite(value))
            for name, value in issue["args"].items()
        )
    ):
        return False
    for field in ("elements", "names"):
        if field in issue and (
            not isinstance(issue[field], list)
            or not all(isinstance(name, str) for name in issue[field])
            or (field == "names" and (not issue[field] or not all(issue[field])))
        ):
            return False
    causes = issue.get("causes", [])
    if not isinstance(causes, list) or not all(
        isinstance(cause, dict)
        and cause.keys() == {"failure", "effect", "element"}
        and _input_name(cause["failure"])
        and _input_name(cause["effect"])
        and isinstance(cause["element"], dict)
        for cause in causes
    ):
        return False
    if issue.get("missing_rule") is not None and not _input_name(issue["missing_rule"]):
        return False
    if ("applied" in issue) != ("requested" in issue) or issue.get(
        "applied"
    ) is not None:
        return False
    places = issue.get("places", [])
    return isinstance(places, list) and all(
        isinstance(place, dict)
        and place.keys() == {"source", "line", "column", "key_path"}
        and _input_name(place["source"])
        and type(place["line"]) is int
        and place["line"] >= 0
        and type(place["column"]) is int
        and place["column"] >= 0
        and isinstance(place["key_path"], list)
        and all(_path_step(step, rule=issue["rule"]) for step in place["key_path"])
        for place in places
    )


def _check_rejected_issues(record: dict) -> None:
    from .results import _rejected_field

    rejected = record.get("rejected_settings", {})
    if not rejected:
        return
    attributed = set()
    message = "rejected_settings must match the row's process-input issues"
    for issue in record["issues"]:
        field = _rejected_field(issue, record["row"])
        if field not in rejected:
            continue
        if field in attributed or (
            "requested" in issue
            and not _same_typed(issue["requested"], rejected[field]["requested"])
        ):
            raise ValueError(message)
        attributed.add(field)
    if attributed != rejected.keys():
        raise ValueError(message)


def _time_runs(observation: dict):
    (answer,) = observation["document"]["answers"]
    return (
        (study, row) for study in answer["result"]["studies"] for row in study["runs"]
    )


def _older_controller_trace(observation: dict) -> bool:
    try:
        return any(
            isinstance(controller := change.get("controller"), dict)
            and controller.keys() == {"cycle", "read", "ready"}
            for _, row in _time_runs(observation)
            for change in row.get("recovery", {}).get("changes", ())
        )
    except (AttributeError, KeyError, TypeError, ValueError):
        return False


def _complete_time_window(row: dict) -> bool:
    from netlab_model import read_fraction

    run = row["run"]
    return run["status"] in {"converged", "deadline_exceeded"} and tuple(
        map(read_fraction, run["covered"])
    ) == (0, read_fraction(run["horizon"]))


def _time_captures(observation: dict) -> list[dict]:
    captures = []
    for study, row in _time_runs(observation):
        for capture in row.get("tables_at", ()):
            if capture["status"] != "recorded":
                continue
            name = capture["table"]
            snapshot = study["records"][name]
            captures.append(
                {
                    "name": name,
                    "context": row["context"],
                    "moment": capture["instant"],
                    "time_unit": row["run"]["time_unit"],
                    "producer": snapshot["model"]["producer"],
                    "case": snapshot["case"],
                    "content_sha256": fingerprint(snapshot),
                }
            )
    return captures


def _check_document(
    question: dict,
    provenance: dict,
    solver: str,
    model: Model,
    *,
    recorded: bool,
    fresh_time: bool,
) -> dict:
    """The question's one answer, from its answers document, bound to the record.

    NetLab-Model checks the document against the model, including its limits
    and capacities. The record binds one answer to this question, kind,
    solver, installed packages and ``expected.answer_sha256``.
    The digest is compared when reading a record and made here when sealing one.
    """
    from netlab_model import answer_view, build_answers

    observation, expected = question["observation"], question["expected"]
    if recorded:
        _required(question, "expected.answer_sha256", str)
    kind = observation["kind"]
    document = observation["document"]
    try:
        checked = document if fresh_time else build_answers(document, model=model)
    except ValueError as error:
        if kind == "loss_over_time" and _older_controller_trace(observation):
            raise RecordError(
                "The tunnel recovery trace was made by an earlier build. Rerun the job.",
                "record-version",
            ) from error
        raise
    answers = checked["answers"]
    versions = checked["provenance"]["versions"]
    packages = provenance["packages"]
    if expected["kind"] != kind:
        raise _invalid(question, "expected.kind", "does not match the observation")
    if len(answers) != 1 or (
        answers[0]["question"],
        answers[0]["type"],
        answers[0]["solver"],
    ) != (question["name"], kind, solver):
        raise _invalid(
            question,
            "observation.document",
            f"does not hold one {kind} answer to this question by {solver}",
        )
    if any(
        version != packages.get(name, {}).get("version")
        for name, version in versions.items()
    ):
        raise _invalid(
            question,
            "observation.document",
            "names other package versions than the record installed",
        )
    digest = fingerprint(checked)
    if not recorded:
        expected["answer_sha256"] = digest
    elif digest != expected["answer_sha256"]:
        raise _invalid(
            question, "observation.document", "does not match expected.answer_sha256"
        )
    observation["document"] = checked
    return answer_view(answers[0])


_CASE_READINGS = {"edge_flows", "edge_reservations", "residual"}
_ROW_READINGS = _CASE_READINGS | {
    "min_cut",
    "saturated_boundary_edges",
    "cost_distribution",
}
_DELIVERY_READINGS = {
    "by_source": "by_source",
    "by_tunnel": "by_tunnel",
    "plan": "plan",
    "edge_drops": "drops_by_edge",
}


def _check_readings(
    question: dict, data: dict, where: str, expected: set[str], fields: set[str]
) -> None:
    present = data.keys() & fields
    if missing := expected - present:
        raise _invalid(
            question, f"{where}.{min(missing)}", "is required by settings.outputs"
        )
    if extra := present - expected:
        raise _invalid(
            question, f"{where}.{min(extra)}", "was not requested by settings.outputs"
        )


def _check_static_answer(question: dict, record: dict, answer: dict) -> None:
    """Check which diagnostics the producer publishes at each answer coordinate."""
    observation, expected = question["observation"], question["expected"]
    result = answer["result"]
    kind = result["kind"]
    outputs = record["settings"]["outputs"].keys()
    cost_requested = "reference_cost" in outputs and kind == "placement"
    costs = observation.get("reference_cost")
    if cost_requested != ("reference_cost" in observation):
        raise _invalid(
            question, "observation.reference_cost", "does not match the row's outputs"
        )
    if cost_requested != ("reference_cost_sha256" in expected):
        raise _invalid(question, "expected.reference_cost_sha256")
    if cost_requested and (
        not isinstance(costs, list)
        or any(
            cost is not None and (type(cost) is not int or cost < 0) for cost in costs
        )
        or fingerprint(costs) != expected["reference_cost_sha256"]
    ):
        raise _invalid(question, "observation.reference_cost")
    if kind == "replay":
        if outputs - {"edge_flows", "loads", "reference_cost"}:
            raise _invalid(
                question, "settings.outputs", "cannot give these readings for replay"
            )
        if outputs & {"loads", "edge_flows"}:
            _check_replay_flows(question, result)
        return
    if "loads" in outputs and kind not in {"placement", "max_scale"}:
        raise _invalid(
            question,
            "settings.outputs.loads",
            "requires a computed placement or scale search",
        )
    row_fields = _ROW_READINGS | ({"loads"} if kind == "max_flow" else set())
    row_readings = outputs & _ROW_READINGS
    if kind == "max_flow" and "edge_flows" in outputs:
        row_readings.add("loads")
    delivery_fields = set(_DELIVERY_READINGS)
    delivery_readings = {
        field for field, flag in _DELIVERY_READINGS.items() if flag in outputs
    }
    placement_loads = {"loads"} if outputs & {"loads", "edge_flows"} else set()
    for study_index, study in enumerate(result["studies"]):
        for case in study["cases"]:
            where = f"observation.document result.studies[{study_index}].cases[{case['index']}]"
            if (
                kind == "max_scale"
                and "loads" in outputs
                and case.get("scale") is not None
                and "scopes" not in case
            ):
                raise _invalid(
                    question,
                    f"{where}.scopes",
                    "requested loads need readings at the best scale",
                )
            if "failed" in case:
                continue
            row_key = "pairs" if kind == "max_flow" else "rows"
            rows = case[row_key] if kind == "placement" else case.get(row_key, ())
            if kind == "placement":
                if costs is not None and len(rows) != len(costs):
                    raise _invalid(
                        question,
                        "observation.reference_cost",
                        f"does not give one cost per placement row of case {case['index']}",
                    )
                _check_readings(
                    question, case, where, outputs & _CASE_READINGS, _CASE_READINGS
                )
                for index, scope in enumerate(case["scopes"]):
                    _check_readings(
                        question,
                        scope,
                        f"{where}.scopes[{index}]",
                        placement_loads,
                        {"loads"},
                    )
            if not isinstance(rows, list | tuple) and all(
                rows.covers(field, delivery=delivery) is (True if asked else None)
                for delivery, fields, readings in (
                    (False, row_fields, row_readings),
                    (True, delivery_fields, delivery_readings),
                )
                for field in fields
                for asked in (field in readings,)
            ):
                continue
            # Name the first row that differs from the settings.
            for index, row in enumerate(rows):
                at = f"{where}.{row_key}[{index}]"
                _check_readings(question, row, at, row_readings, row_fields)
                _check_readings(
                    question,
                    row["result"],
                    f"{at}.result",
                    delivery_readings,
                    delivery_fields,
                )


def _has_load_series(questions: list[dict]) -> bool:
    """Whether an answer in the record holds load series, even for no directions."""
    return any(
        "scopes" in study
        for question in questions
        if question["status"] == "answered"
        and question["observation"]["kind"] == "loss_over_time"
        for answer in question["observation"]["document"]["answers"]
        for study in answer["result"]["studies"]
    )


def _load_limits(record: dict, time_outputs: TimeSelection | None) -> dict:
    provenance = record.get("provenance", {})
    if "loads" not in provenance:
        return {}
    loads = provenance["loads"]
    if (
        not isinstance(loads, dict)
        or loads.keys() != {"questions"}
        or not isinstance(loads["questions"], dict)
        or not loads["questions"]
    ):
        raise ValueError("provenance.loads must give only nonempty questions")
    if time_outputs is None or time_outputs.loads is False:
        raise ValueError("provenance.loads requires settings.time_outputs.loads")
    return loads["questions"]


def _check_loads(
    question: dict,
    record: dict,
    answer: dict,
    network: RequestNetwork,
    answer_model: Mapping[str, str],
    loads: bool | tuple[str, ...],
    recorded: bool,
) -> None:
    """Check that an answer has exactly the series selected, or its size limit."""
    studies = answer["result"]["studies"]
    limits = record["provenance"].get("loads", {}).get("questions", {})
    rosters = network.bind_loads(loads)
    series = any("scopes" in study for study in studies)
    if question["name"] in limits:
        if series:
            raise _invalid(
                question, "provenance.loads", "gives a size limit beside load series"
            )
        limit = limits[question["name"]]
        if not recorded:
            limit["answer_sha256"] = question["expected"]["answer_sha256"]
        _check_load_limit(question, answer_model, answer, limit)
        return
    if series != (rosters is not None):
        raise _invalid(
            question, "observation.document loads", "does not match the selected loads"
        )
    if rosters is None:
        return
    selected = [roster.record() for roster in rosters]
    if any(study["scopes"] != selected for study in studies):
        raise _invalid(
            question,
            "observation.document scopes",
            "does not hold the selected link directions of the model",
        )


def _check_load_limit(
    question: dict, answer_model: Mapping[str, str], answer: dict, limit: object
) -> None:
    from netlab_model import LoadSizeLimit

    label = f"provenance.loads.questions[{question['name']!r}]"
    if not isinstance(limit, dict) or limit.keys() != {
        "reason",
        "name",
        "value",
        "unit",
        "context",
        "answer_sha256",
    }:
        raise _invalid(question, label)
    built = LoadSizeLimit(
        limit["name"], limit["value"], limit["unit"], limit["context"]
    )
    if limit["reason"] != built.reason:
        raise _invalid(question, f"{label}.reason")
    if limit["answer_sha256"] != question["expected"]["answer_sha256"]:
        raise _invalid(question, label, "belongs to another answer")
    contexts = [
        {
            "model": answer_model,
            "question": question["name"],
        },
        *(
            run["context"]
            for study in answer["result"]["studies"]
            for run in study["runs"]
        ),
    ]
    if not any(_same_typed(limit["context"], context) for context in contexts):
        raise _invalid(
            question, label, "names neither this question nor one of its runs"
        )


def _check_time_answer(
    question: dict,
    record: dict,
    answer: dict,
    units: RequestUnits,
    time_outputs: TimeSelection | None,
    timing: Mapping[str, Fraction],
    answer_model: Mapping[str, str],
    *,
    fresh_time: bool,
) -> tuple[list, bool]:
    from netlab_model import fraction_text, read_fraction

    from .metrics.time import TIME_METRICS_VERSION, _study_metrics

    observation, expected = question["observation"], question["expected"]
    found = observation["time_metrics"]
    if not _same_typed(question["failure_seeds"], expected["failure_seeds"]):
        raise _invalid(
            question, "expected.failure_seeds", "does not match failure_seeds"
        )
    if record["provenance"].get("time_metrics_version") != TIME_METRICS_VERSION:
        raise _invalid(question, "provenance.time_metrics_version")
    if not fresh_time:
        derived = [
            {
                field: fraction_text(value) if isinstance(value, Fraction) else value
                for field, value in vars(
                    _study_metrics(answer["result"], study)
                ).items()
            }
            for study in answer["result"]["studies"]
        ]
        if (
            not _same_typed(derived, found)
            or fingerprint(found) != expected["metrics_sha256"]
        ):
            raise _invalid(
                question, "observation.time_metrics", "does not match the answer"
            )
    complete = True
    for _, row in _time_runs(observation):
        for field, value in timing.items():
            if read_fraction(row["run"][field]) != value:
                raise _invalid(
                    question,
                    f"observation.document run.{field}",
                    f"must match the effective model value {fraction_text(value)}",
                )
        for field, expected_unit in (
            ("rate_unit", units.rate),
            ("time_unit", units.time),
        ):
            if row["run"][field] != expected_unit:
                raise _invalid(
                    question,
                    f"observation.document run.{field}",
                    f"must be {expected_unit!r}",
                )
        if row["context"]["model"] != answer_model:
            raise _invalid(
                question,
                "observation.document context.model",
                "does not match the model",
            )
        complete &= _complete_time_window(row)
    if not fresh_time:
        _check_time_outputs(question, observation["document"], time_outputs)
    return _time_captures(observation), complete


def _check_time_outputs(
    question: dict, document: dict, time_outputs: TimeSelection | None
) -> None:
    """Check that the time runs contain the requested optional readings."""
    from netlab_model import read_fraction

    offsets = (
        []
        if time_outputs is None
        else [read_fraction(at) for at in time_outputs.tables_at]
    )
    for _, row in _time_runs({"document": document}):
        if ("delivery" in row) != (time_outputs is not None and time_outputs.delivery):
            raise _invalid(
                question,
                "observation.document delivery",
                "does not match settings.time_outputs",
            )
        fullest = time_outputs is not None and time_outputs.fullest
        if ("fullest" in row) != fullest:
            raise _invalid(
                question,
                "observation.document fullest",
                "does not match settings.time_outputs",
            )
        recovery = (
            time_outputs is not None
            and time_outputs.recovery
            and row["run"]["status"] != "incomplete_baseline"
        )
        if ("recovery" in row) != recovery:
            raise _invalid(
                question,
                "observation.document recovery",
                "does not match settings.time_outputs or baseline status",
            )
        if recovery and any(
            "controller" not in change
            and "event" in change
            and row["events"][change["event"]]["kind"] == "tunnels_installed"
            for change in row["recovery"]["changes"]
        ):
            raise RecordError(
                "The tunnel recovery trace was made by an earlier build. Rerun the job.",
                "record-version",
            )
        if ("tables_at" in row) != bool(offsets) or [
            read_fraction(at["instant"]) for at in row.get("tables_at", ())
        ] != offsets:
            raise _invalid(
                question,
                "observation.document tables_at",
                "does not match settings.time_outputs",
            )


def _check_elapsed(
    owner: Mapping, field: str, label: str, *, positive: bool = False
) -> None:
    value = owner.get(field, False)
    if value is not None and (
        type(value) not in (int, float)
        or type(value) is float
        and not math.isfinite(value)
        or value < 0
        or positive
        and value == 0
    ):
        raise ValueError(f"{label}.{field} is missing or invalid")


class _LocatedError(ValueError):
    def __init__(self, message: str, locations: tuple[str | Path, ...]) -> None:
        self.message = message
        self.locations = locations
        super().__init__(": ".join((*map(str, locations), message)))

    def without_outer_location(self, label: str | Path) -> str:
        locations = (
            self.locations[1:] if self.locations[:1] == (label,) else self.locations
        )
        return ": ".join((*map(str, locations), self.message))

    def __reduce__(self) -> tuple:
        return type(self), (self.message, self.locations)


class RecordError(_LocatedError):
    """A record refusal with an issue suitable for reporting without parsing text."""

    def __init__(
        self,
        message: str,
        rule: str,
        details: dict[str, str | int | float | None] | None = None,
        locations: tuple[str | Path, ...] = (),
    ) -> None:
        super().__init__(message, locations)
        self.issue: Issue = {"rule": rule, "message": str(self)}
        if details is not None:
            self.issue["args"] = details

    def __reduce__(self) -> tuple:
        return type(self), (
            self.message,
            self.issue["rule"],
            self.issue.get("args"),
            self.locations,
        )


def record_error_files(error: BaseException) -> tuple[Path, ...]:
    """Return the file locations reported by a record or plan reader."""
    if not isinstance(error, _LocatedError):
        return ()
    return tuple(part for part in error.locations if isinstance(part, Path))


def _check_schema(schema: object) -> None:
    if schema == RUN_SCHEMA:
        return
    old = isinstance(schema, str) and schema.startswith("netlab-run/")
    raise RecordError(
        f"expected a {RUN_SCHEMA} record, got {schema!r}. Rerun the job.",
        "record-version" if old else "not-a-record",
        {"found": schema if isinstance(schema, str) else None, "supported": RUN_SCHEMA},
    )


@contextmanager
def _located(label: str | Path) -> Iterator[None]:
    try:
        yield
    except _LocatedError as error:
        if error.locations[:1] == (label,):
            raise
        locations = (label, *error.locations)
        if isinstance(error, RecordError):
            raise RecordError(
                error.message, error.issue["rule"], error.issue.get("args"), locations
            ) from error
        raise _LocatedError(error.message, locations) from error
    except RecursionError as error:
        raise _LocatedError("the document is nested too deeply", (label,)) from error
    except (ValueError, KeyError, TypeError, ArithmeticError) as error:
        message = (
            f"missing field {error}" if isinstance(error, KeyError) else str(error)
        )
        raise _LocatedError(message, (label,)) from error


_ENVELOPE = (
    ("observation", dict),
    ("observation.kind", str),
    ("observation.document", dict),
    ("expected", dict),
    ("expected.kind", str),
)
_TIME_ENVELOPE = (
    ("observation.time_metrics", list),
    ("expected.failure_seeds", list),
    ("expected.metrics_sha256", str),
)
_RECORD_DIGEST = re.compile(r"[0-9a-f]{64}").fullmatch
_SOURCE_DIGEST = re.compile(r"sha256:[0-9a-f]{64}").fullmatch


def _check_settings(
    record: dict,
) -> tuple[StaticSelection | None, TimeSelection | None]:
    from .results import _read_static_settings, _read_time_settings

    settings = record.get("settings")
    if not isinstance(settings, dict):
        raise ValueError("settings must be an object")
    rejected = record.get("rejected_settings", {})
    fields = {
        "names",
        "timeout",
        "workers",
        "outputs",
        "price_equipment",
        "time_outputs",
        "max_rows",
    }
    if (
        settings.keys() - fields
        or not isinstance(rejected, dict)
        or rejected.keys() - fields
        or (rejected and record["status"] != "refused")
    ):
        raise ValueError("settings or rejected_settings has invalid fields")
    for field, item in rejected.items():
        if (
            not isinstance(item, dict)
            or item.keys() != {"requested", "applied"}
            or item["applied"] is not None
            or field not in settings
            or settings[field] is not None
        ):
            raise ValueError(
                f"rejected_settings.{field} must record a request and null application"
            )
    _check_elapsed(settings, "timeout", "settings", positive=True)
    names = settings.get("names")
    if "names" not in rejected and (
        not isinstance(names, list) or not all(type(name) is str for name in names)
    ):
        raise ValueError("settings.names must be a list of selectors")
    workers = settings.get("workers")
    if "workers" not in rejected and (type(workers) is not int or workers < 1):
        raise ValueError("settings.workers must be a positive integer")
    static_selection = (
        None
        if "outputs" in rejected
        else _read_static_settings(settings.get("outputs"))
    )
    if "price_equipment" in settings and "price_equipment" not in rejected:
        if settings["price_equipment"] is not True:
            raise ValueError("settings.price_equipment must be true when present")
    time_selection = (
        _read_time_settings(settings["time_outputs"])
        if "time_outputs" in settings and "time_outputs" not in rejected
        else None
    )
    return static_selection, time_selection


def _check_files(files: object, label: str, kinds: set[str]) -> list[dict]:
    if not isinstance(files, list):
        raise ValueError(f"{label} must be a list")
    for index, file in enumerate(files):
        if (
            not isinstance(file, dict)
            or type(file.get("kind")) is not str
            or file["kind"] not in kinds
            or not _input_name(file.get("path"))
            or not _input_name(file.get("sha256"))
            or not _SOURCE_DIGEST(file["sha256"])
        ):
            raise ValueError(f"{label}[{index}] has invalid kind, path or sha256")
    return files


def _valid_written_path(item: Mapping, *, study: bool) -> bool:
    """Only a study file guarantees an authored path for every step input."""
    if "written_path" not in item:
        return not study or item["kind"] != "step"
    path = item["written_path"]
    return item["kind"] == "step" and _input_name(path) and "\0" not in path


def _check_build_inputs(
    files: object,
    steps: Sequence[Mapping] | None,
    *,
    require_bindings: bool = False,
    study: bool = False,
) -> None:
    """Check build file facts and bind them to a validated trace when present."""
    checked = _check_files(
        files, "build.input_files", {"model", "library", "recipe", "step"}
    )
    bindings = {}
    for index, item in enumerate(checked):
        if not _text_keys(item):
            raise ValueError(f"build.input_files[{index}] must have text-only keys")
        if not _valid_written_path(item, study=study):
            raise ValueError(f"build.input_files[{index}] has an invalid written_path")
        if item["kind"] != "step":
            continue
        step, parameter = item.get("step"), item.get("parameter")
        if type(step) is not int or step < 0 or not _input_name(parameter):
            raise ValueError(
                f"build.input_files[{index}] has an invalid step or parameter"
            )
        if (step, parameter) in bindings:
            raise ValueError(f"build.input_files[{index}] repeats a step parameter")
        bindings[step, parameter] = item["sha256"]
    # A prebuilt trace can omit producer files. An incomplete build has no trace.
    if steps is not None and (checked or require_bindings):
        expected = {
            (index, parameter): digest
            for index, step in enumerate(steps)
            for parameter, digest in step["input_digests"].items()
        }
        if bindings != expected:
            raise ValueError(
                "build.input_files step bindings do not match build.steps input_digests"
            )


def _check_build(build: dict, *, study: bool, model_digest: str | None) -> None:
    status = build.get("status")
    if status not in STATUSES:
        raise ValueError("build.status is missing or invalid")
    _check_elapsed(build, "duration", "build")
    _check_elapsed(build, "timeout", "build", positive=True)
    for field in ("source", "step"):
        if field not in build or (
            build[field] is not None and not _input_name(build[field])
        ):
            raise ValueError(f"build.{field} is missing or invalid")
    if status != "completed" and "steps" in build:
        raise ValueError("build.steps on an incomplete build")
    steps = (
        _check_build_steps(build.get("steps"), timed=True, model_digest=model_digest)
        if status == "completed"
        else None
    )
    if "input_files" in build or status == "completed":
        _check_build_inputs(
            build.get("input_files"),
            steps,
            require_bindings=bool(build.get("packages")),
            study=study,
        )
    if "custom_steps" in build and (
        status != "completed" or build["custom_steps"] is not True
    ):
        raise ValueError(
            "build.custom_steps requires a completed build and must be true"
        )
    timings = build.get("step_timings", [])
    if not isinstance(timings, list):
        raise ValueError("build.step_timings must be a list")
    for index, timing in enumerate(timings):
        if not isinstance(timing, dict):
            raise ValueError(f"build.step_timings[{index}] must be an object")
        if not _text_keys(timing):
            raise ValueError(f"build.step_timings[{index}] must have text-only keys")
        _check_elapsed(timing, "duration", f"build.step_timings[{index}]")
    if "packages" in build:
        _check_packages(build["packages"], "build.packages")
        if not _text_keys(build["packages"]):
            raise ValueError("build.packages must have text-only keys")


class _RowLimit(TypedDict, total=False):
    max_rows: int


def _row_limit(max_rows: int | None) -> _RowLimit:
    """Leave an omitted limit to NetLab-Model."""
    return {} if max_rows is None else {"max_rows": max_rows}


@dataclass(frozen=True, slots=True)
class _CheckedModel:
    """A model that this process built, and the text that it wrote of it."""

    document: str
    max_rows: int | None
    model: Model
    time_questions: Mapping[str, tuple[Answer[TimeStudy], dict]] = dataclass_field(
        default_factory=dict
    )


def _readable_warning(warning: object) -> bool:
    if (
        not isinstance(warning, dict)
        or not {"code", "place", "record"} <= warning.keys()
    ):
        return False
    if (
        not _input_name(warning["code"])
        or not _readable_issue({"rule": warning["code"], "places": [warning["place"]]})
        or not _input_name(warning["record"])
    ):
        return False
    if warning["code"] in (
        "traffic-exceeds-links",
        "power-max-below-power",
        "platform-too-small",
    ):
        fields = {"code", "place", "record", "amount", "limit", "unit"}
        if "question" in warning:
            if warning["code"] != "traffic-exceeds-links" or not _input_name(
                warning["question"]
            ):
                return False
            fields.add("question")
        if warning.keys() != fields:
            return False
        if not _input_name(warning["unit"]) or not all(
            isinstance(warning[key], str)
            and re.fullmatch(r"[0-9]+(?:[./][0-9]+)?", warning[key])
            for key in ("amount", "limit")
        ):
            return False
        amount, limit = _exact(warning["amount"]), _exact(warning["limit"])
        return amount is not None and limit is not None and amount > limit >= 0
    if warning["code"] == "own-as-refused":
        names = {"record", "neighbour", "destination"} | warning.keys() & {"during"}
        numbers = {"asn", "occurrences", "allowas_in", "others"}
        if warning.keys() != {"code", "place", "as_path"} | names | numbers:
            return False
        path = warning["as_path"]
        return (
            all(_input_name(warning[key]) for key in names)
            and all(type(warning[key]) is int and warning[key] >= 0 for key in numbers)
            and isinstance(path, list)
            and all(type(number) is int for number in path)
            and path.count(warning["asn"])
            == warning["occurrences"]
            > warning["allowas_in"]
        )
    if (
        warning.keys() != {"code", "place", "record", "variables", "instances", "ends"}
        or warning["code"] != "unpaired-link-ends"
        or type(warning["instances"]) is not int
        or warning["instances"] < 1
    ):
        return False
    variables = warning["variables"]
    ends = warning["ends"]
    if (
        not isinstance(variables, list)
        or not variables
        or not all(_input_name(name) for name in variables)
        or len(set(variables)) != len(variables)
        or not isinstance(ends, list)
        or not 1 <= len(ends) <= 2
    ):
        return False
    numbers = set()
    for end in ends:
        if (
            not isinstance(end, dict)
            or end.keys() != {"end", "unmatched", "total", "examples"}
            or type(end["end"]) is not int
            or end["end"] not in (1, 2)
            or end["end"] in numbers
            or type(end["unmatched"]) is not int
            or type(end["total"]) is not int
            or not 0 < end["unmatched"] <= end["total"]
            or not isinstance(end["examples"], list)
            or not 1 <= len(end["examples"]) <= min(4, end["unmatched"])
            or not all(_input_name(example) for example in end["examples"])
        ):
            return False
        numbers.add(end["end"])
    return True


def _checked_model(
    provenance: dict,
    max_rows: int | None = None,
    *,
    checked: _CheckedModel | None = None,
    name: str = "<published model>",
) -> Model:
    from netlab_model import build_model, read_document, view_digest

    data = provenance["model"]
    if not isinstance(data, dict) or not isinstance(text := data.get("document"), str):
        raise ValueError("provenance.model.document must be text")
    warnings = data.get("warnings", [])
    if not isinstance(warnings, list) or not all(map(_readable_warning, warnings)):
        raise ValueError("provenance.model.warnings has an invalid entry")
    with _located("provenance.model.document"):
        document = text.encode("utf-8")
        if _digest(document) != data.get("sha256"):
            raise ValueError("does not match provenance.model.sha256")
        if (
            checked is not None
            and checked.document == text
            and checked.max_rows == max_rows
        ):
            model = checked.model
        else:
            model = build_model(
                read_document(document, name=name), **_row_limit(max_rows)
            )
    if view_digest(model) != data.get("view_digest"):
        raise ValueError("provenance.model.view_digest does not match the model")
    return model


def _check_study_source(value: object, coordinates: object) -> dict:
    fields = {"path", "sha256", "settings", "coordinates", "expansion"}
    if (
        not isinstance(value, dict)
        or value.keys() - {"definition"} != fields
        or not _input_name(value["path"])
        or not isinstance(value["settings"], dict)
        or not _same_typed(value["coordinates"], coordinates)
        or not all(
            isinstance(value[k], str) and _SOURCE_DIGEST(value[k])
            for k in ("sha256", "expansion")
        )
    ):
        raise ValueError("invalid study source or coordinates")
    if "definition" in value:
        definition = value["definition"]
        if (
            not isinstance(definition, dict)
            or definition.keys() != {"rows", "axes", "vars"}
            or type(definition["rows"]) is not int
            or definition["rows"] < 1
            or not isinstance(definition["axes"], list)
            or not isinstance(definition["vars"], dict)
            or not all(
                isinstance(axis, list)
                and len(axis) == 2
                and _input_name(axis[0])
                and isinstance(axis[1], str)
                and _SOURCE_DIGEST(axis[1])
                for axis in definition["axes"]
            )
            or not all(
                _input_name(key) and isinstance(digest, str) and _SOURCE_DIGEST(digest)
                for key, digest in definition["vars"].items()
            )
        ):
            raise ValueError("invalid study definition")
    return value


def _source_header(provenance: dict) -> dict[str, str] | None:
    files = provenance.get("input_files", ())
    for kind in ("model", "study"):
        for fact in files:
            if fact["kind"] == kind:
                return {"name": fact["path"], "sha256": fact["sha256"]}
    return None


def _model_text(provenance: dict) -> str | None:
    if "source_text" in provenance:
        return provenance["source_text"]
    source = _source_header(provenance)
    model = provenance.get("model", {})
    if source is not None and source["sha256"] == model.get("sha256"):
        return model["document"]
    return None


def _check_sources(provenance: dict, *, required: bool) -> None:
    count = provenance.get("results_count")
    if (required or "results_count" in provenance) and (
        type(count) is not int or count < 0
    ):
        raise ValueError("provenance.results_count must be a nonnegative integer")
    files = _check_files(
        provenance.get("input_files", None if required else []),
        "provenance.input_files",
        {"model", "library", "results", "study"},
    )
    if "source_text" in provenance:
        text = provenance["source_text"]
        source = _source_header(provenance)
        if (
            not isinstance(text, str)
            or source is None
            or _digest(text.encode("utf-8")) != source["sha256"]
        ):
            raise ValueError("provenance.source_text does not match the captured input")
    prior = -1
    for index, item in enumerate(files):
        if item["kind"] == "results":
            slot = item.get("input")
            if (
                type(slot) is not int
                or slot <= prior
                or (count is not None and slot >= count)
            ):
                raise ValueError(
                    f"provenance.input_files[{index}].input is not an increasing results slot"
                )
            prior = slot
        elif "input" in item or prior >= 0:
            raise ValueError(f"provenance.input_files[{index}] is out of source order")
    tables = provenance.get("tables", None if required else [])
    if not isinstance(tables, list):
        raise ValueError("provenance.tables must be a list")
    prior = -1
    for index, table in enumerate(tables):
        label = f"provenance.tables[{index}]"
        if (
            not isinstance(table, dict)
            or not _input_name(table.get("name"))
            or "input" not in table
        ):
            raise ValueError(f"{label} must give a name and input slot")
        slot = table["input"]
        if slot is not None:
            if (
                type(slot) is not int
                or slot < max(0, prior)
                or (count is not None and slot >= count)
            ):
                raise ValueError(f"{label}.input is not an ordered results slot")
            prior = slot
        elif prior >= 0:
            raise ValueError(
                f"{label}.input places a model table after external results"
            )
        content = table.get("content")
        if not isinstance(content, dict) or content.keys() != {"forwarding", "offers"}:
            raise ValueError(f"{label}.content must give forwarding and offers")
        if fingerprint(content) != table.get("content_sha256"):
            raise ValueError(f"{label}.content does not match content_sha256")
        for field in ("view_digest", "producer", "case", "captures"):
            if field not in table:
                raise ValueError(f"{label}.{field} is missing")
        for field in ("view_digest", "producer"):
            if table[field] is not None and not _input_name(table[field]):
                raise ValueError(f"{label}.{field} must be text or null")
        if table["case"] is not None and not isinstance(table["case"], dict):
            raise ValueError(f"{label}.case must be an object or null")
        if not isinstance(table["captures"], list) or any(
            not isinstance(capture, dict)
            or capture.keys() != {"context", "moment", "time_unit"}
            or not isinstance(capture["context"], dict)
            or not _input_name(capture["time_unit"])
            or type(capture["moment"]) not in (int, float, str)
            or (
                type(capture["moment"]) is float
                and not math.isfinite(capture["moment"])
            )
            or (type(capture["moment"]) is str and _exact(capture["moment"]) is None)
            for capture in table["captures"]
        ):
            raise ValueError(f"{label}.captures has invalid entries")


def _check_packages(packages: object, label: str) -> None:
    if not isinstance(packages, dict) or any(
        not isinstance(identity, dict)
        or "version" not in identity
        or not (identity["version"] is None or _input_name(identity["version"]))
        or (
            identity.get("record_sha256") is not None
            and (
                not _input_name(identity["record_sha256"])
                or not _RECORD_DIGEST(identity["record_sha256"])
            )
        )
        or ("reuse_refusal" in identity and not _input_name(identity["reuse_refusal"]))
        for identity in packages.values()
    ):
        raise ValueError(f"{label} has an invalid package identity")


def _check_issue_list(issues: object, label: str, *, required: bool) -> None:
    if (
        not isinstance(issues, list)
        or (required and not issues)
        or (not required and issues)
    ):
        raise ValueError(f"{label} does not match the status")
    for index, issue in enumerate(issues):
        if not _readable_issue(issue):
            raise ValueError(f"{label}[{index}] is invalid")


def _check_question_shape(question: dict) -> None:
    _check_elapsed(question, "duration", f"Question {question['name']!r}")
    for field in ("issues", "missing_inputs"):
        _required(question, field, list)
    _required(question, "failure_seeds", list)
    if any(
        seed is not None and (type(seed) is not int or seed < 0)
        for seed in question["failure_seeds"]
    ):
        raise _invalid(question, "failure_seeds")
    status = question.get("status")
    if type(status) is not str:
        raise _invalid(question, "status")
    if status in _UNANSWERED:
        _check_unanswered(question)
    elif status != "answered":
        raise _invalid(question, "status")
    elif question["issues"] or question["missing_inputs"]:
        raise _invalid(question, "status", "does not match issues or missing_inputs")


def _check_replay_flows(question: dict, result: dict) -> None:
    for index, study in enumerate(result["studies"]):
        for case in study["cases"]:
            if "failed" in case:
                continue
            if "edge_flows" not in case:
                raise _invalid(
                    question,
                    f"observation.document result.studies[{index}].cases[{case['index']}].edge_flows",
                    "is required by settings.outputs",
                )


def _check_answers(
    model: Model,
    order: tuple[str, ...],
    record: dict,
    time_outputs: TimeSelection | None,
    recorded: bool,
    fresh_time: frozenset[str],
) -> tuple[list, bool, bool]:
    from netlab_model import (
        State,
        fraction_text,
        model_number,
        question_dependencies,
        question_order,
        read_fraction,
        resolved_network,
        write_model,
    )

    table = model.questions
    kind_column = table.column("type")
    scale_column = table.get_column("scale")
    forwarding_column = table.get_column("forwarding")
    seed_column = table.get_column("seed")
    iteration_column = table.get_column("iterations")
    rows = {name: index for index, name in enumerate(table.addresses)}
    if time_outputs is not None and not any(
        kind_column.value_at(rows[name]) == "loss_over_time" for name in order
    ):
        raise ValueError("settings.time_outputs requires a selected time question")
    dependencies = question_dependencies(model)
    network = (
        resolved_network(model)
        if any(question["status"] == "answered" for question in record["questions"])
        else None
    )
    units = None if network is None else network.units
    prior: dict[str, dict] = {}
    captures: list[dict] = []
    complete, timed = bool(order), False
    answer_model = None

    def references(name: str) -> tuple[str | None, str | None]:
        return (
            next(
                (
                    ref
                    for ref in dependencies[name]
                    if kind_column.value_at(rows[ref]) == "max_scale"
                ),
                None,
            ),
            next(
                (
                    ref
                    for ref in dependencies[name]
                    if kind_column.value_at(rows[ref]) == "placement"
                ),
                None,
            ),
        )

    def literal(name: str) -> Fraction:
        row = rows[name]
        if scale_column is not None and scale_column.state[row] == State.STATED:
            value = scale_column.value_at(row)
            if type(value) is int or type(value) is float or type(value) is Fraction:
                return Fraction(model_number(value))
        return Fraction(1)

    def has_table(name: str) -> bool:
        row = rows[name]
        return bool(
            forwarding_column is not None
            and forwarding_column.state[row] == State.STATED
            and isinstance(value := forwarding_column.value_at(row), Mapping)
            and "table" in value
        )

    def time_setting(
        question: dict, field: str, *, default: int | None = None
    ) -> Fraction:
        row = rows[question["name"]]
        column = table.get_column(field)
        value = (
            column.value_at(row)
            if column is not None and column.state[row] == State.STATED
            else default
        )
        if (
            isinstance(value, Fraction)
            or type(value) is int
            or (type(value) is float and math.isfinite(value))
        ):
            return Fraction(model_number(value))
        raise _invalid(question, field, "requires an exact effective model value")

    for question in record["questions"]:
        name = question["name"]
        with _located(f"Question {name!r}"):
            _check_question_shape(question)
            status = question["status"]
            if status == "refused":
                for issue in question["issues"]:
                    if issue["rule"] != "unpublishable-output":
                        continue
                    places = issue.get("places", [])
                    path = places[0]["key_path"] if len(places) == 1 else []
                    if (
                        len(path) != 2
                        or path[0] != "outputs"
                        or type(path[1]) is not str
                        or path[1] not in record["settings"]["outputs"]
                        or places[0]["source"] != "<outputs>"
                        or issue.get("elements") != [name]
                    ):
                        raise _invalid(
                            question, "issues", "must identify a requested output"
                        )
                complete = False
                continue
            own, producer = references(name)
            producer_scale = None if producer is None else references(producer)[0]
            # Model asks for the consumer's search first, then the producer's.
            # A forwarding reference alone does not require the producer's answer.
            required = (
                set(question_order(model, (name,))) - {name}
                if own is not None or producer_scale is not None
                else set()
            )
            for ref in dict.fromkeys((own, producer_scale)):
                if ref is None or ref not in required:
                    continue
                if ref not in prior:
                    if status == "not_answered" and question["missing_inputs"] == [ref]:
                        break
                    raise _invalid(
                        question,
                        "missing_inputs",
                        f"must report unavailable prerequisite {ref!r}",
                    )
                if prior[ref]["result"]["scale"] is None:
                    raise _invalid(
                        question, "status", f"requires a feasible scale from {ref!r}"
                    )
            else:
                if status == "not_answered":
                    raise _invalid(
                        question,
                        "missing_inputs",
                        "does not name an unavailable prerequisite",
                    )
            if status == "not_answered":
                complete = False
                continue
            factor = (
                literal(name)
                if own is None
                else read_fraction(prior[own]["result"]["scale"])
            )
            if producer is not None:
                forwarded_factor = (
                    literal(producer)
                    if producer_scale is None
                    else read_fraction(prior[producer_scale]["result"]["scale"])
                )
                if forwarded_factor != factor:
                    raise _invalid(
                        question,
                        "forwarding.from",
                        f"{producer!r} uses scale {fraction_text(forwarded_factor)}, expected {fraction_text(factor)}",
                    )
            for path, kind in _ENVELOPE:
                _required(question, path, kind)
            kind = kind_column.value_at(rows[name])
            if question["observation"]["kind"] != kind:
                raise _invalid(
                    question,
                    "observation.kind",
                    f"expected model question type {kind!r}",
                )
            assert network is not None and units is not None
            solver = "netlab-sim" if kind == "loss_over_time" else "netgraph"
            answer = _check_document(
                question,
                record["provenance"],
                solver,
                model,
                recorded=recorded,
                fresh_time=name in fresh_time,
            )
            if kind == "loss_over_time":
                timed = True
                for path, field_type in _TIME_ENVELOPE:
                    _required(question, path, field_type)
                if "reference_cost" in question["observation"]:
                    raise _invalid(question, "observation.reference_cost")
                if "reference_cost_sha256" in question["expected"]:
                    raise _invalid(question, "expected.reference_cost_sha256")
                if answer_model is None:
                    answer_model = {
                        "digest": record["provenance"]["model"]["view_digest"],
                        "document_digest": _digest(write_model(model).encode()),
                    }
                observed, covered = _check_time_answer(
                    question,
                    record,
                    answer,
                    units,
                    time_outputs,
                    {
                        "horizon": time_setting(question, "horizon"),
                        "quiet_time": time_setting(question, "quiet_time", default=0),
                        "precision": Fraction(units.precision),
                    },
                    answer_model,
                    fresh_time=name in fresh_time,
                )
                _check_loads(
                    question,
                    record,
                    answer,
                    network,
                    answer_model,
                    False if time_outputs is None else time_outputs.loads,
                    recorded,
                )
                captures.extend(observed)
                complete &= covered
            else:
                for path, _ in _TIME_ENVELOPE:
                    section, field = path.split(".")
                    if field in question[section]:
                        raise _invalid(question, path, "requires a time answer")
                _check_static_answer(question, record, answer)
                result = answer["result"]
                if kind == "placement":
                    replay = has_table(name) or (
                        producer is not None and has_table(producer)
                    )
                    expected_kind = "replay" if replay else "placement"
                    if result["kind"] != expected_kind:
                        raise _invalid(
                            question,
                            "observation.document result.kind",
                            f"expected {expected_kind!r}",
                        )
                    if not replay and read_fraction(result["scale"]) != factor:
                        raise _invalid(
                            question,
                            "observation.document result.scale",
                            f"expected effective scale {fraction_text(factor)}",
                        )
                if "time_unit" in result and result["time_unit"] != units.time:
                    raise _invalid(
                        question,
                        "observation.document result.time_unit",
                        f"must be {units.time!r}",
                    )
            if not _study_seeds(question, answer):
                raise _invalid(
                    question, "failure_seeds", "does not match the answer's study seeds"
                )
            row = rows[name]
            for study in answer["result"]["studies"]:
                if "seed" in study:
                    for field, column in (
                        ("seed", seed_column),
                        ("iterations", iteration_column),
                    ):
                        if (
                            column is None
                            or column.state[row] != State.STATED
                            or study[field] != column.value_at(row)
                        ):
                            raise _invalid(
                                question,
                                f"observation.document study.{field}",
                                "does not match the effective model",
                            )
            if answer["rate_unit"] != units.rate:
                raise _invalid(
                    question,
                    "observation.document rate_unit",
                    f"must be {units.rate!r}",
                )
            # A producer's scale contributes its factor, not its automatic quantum.
            expected_q = (
                units.resolution if own is None else read_fraction(prior[own]["q"])
            )
            if expected_q != "auto" and read_fraction(answer["q"]) != expected_q:
                raise _invalid(
                    question,
                    "observation.document q",
                    f"must match rate quantum {fraction_text(expected_q)}",
                )
            prior[name] = answer
    return captures, complete, timed


def _check_record(
    record: dict,
    *,
    checked: _CheckedModel | None = None,
    recorded: bool = True,
    fresh_time: frozenset[str] = frozenset(),
) -> tuple[Model | None, bool, bool, StaticSelection | None, TimeSelection | None]:
    from ._planned import run_order

    schema = record.get("schema") if isinstance(record, dict) else None
    _check_schema(schema)
    if record.get("status") not in STATUSES:
        raise ValueError("status is missing or invalid")
    row = record.get("row")
    if not isinstance(row, str) or not row.strip():
        raise ValueError("row must be a nonblank string")
    coordinates = record.get("coordinates")
    if not isinstance(coordinates, dict):
        raise ValueError("coordinates must be an object")
    for key, value in coordinates.items():
        if (
            type(key) is not str
            or (value is not None and type(value) not in (str, bool, int, float))
            or (type(value) is float and not math.isfinite(value))
        ):
            raise ValueError(f"coordinates[{key!r}] must be a finite JSON scalar")
    completed = record["status"] == "completed"
    _check_elapsed(record, "duration", "record")
    outputs, time_outputs = _check_settings(record)
    _check_issue_list(record.get("issues"), "issues", required=not completed)
    _check_rejected_issues(record)
    questions = record.get("questions")
    if not isinstance(questions, list) or (not completed and questions):
        raise ValueError("questions does not match the run status")
    requested = record.get("requested_questions", [])
    if not isinstance(requested, list) or (not completed and requested):
        raise ValueError("requested_questions does not match the run status")
    if "reuse_refusal" in record and not _input_name(record["reuse_refusal"]):
        raise ValueError("reuse_refusal must be a nonempty string")
    provenance = record.get("provenance", {})
    if not isinstance(provenance, dict):
        raise ValueError("provenance must be an object")
    limited = _load_limits(record, time_outputs)
    build = record.get("build")
    model = (
        _checked_model(provenance, record["settings"].get("max_rows"), checked=checked)
        if "model" in provenance
        else None
    )
    if "build" in record:
        if not isinstance(build, dict):
            raise ValueError("build must be an object")
        if completed and build.get("status") != "completed":
            raise ValueError("build.status must be completed for a completed run")
        _check_build(
            build,
            study="study" in record,
            model_digest=provenance["model"]["sha256"] if model is not None else None,
        )
    _check_sources(provenance, required=completed)
    if "source" in record and record["source"] != _source_header(provenance):
        raise ValueError("source header does not match the captured input")
    sources = [f for f in provenance.get("input_files", ()) if f["kind"] == "study"]
    if "study" in record:
        study = _check_study_source(record["study"], record["coordinates"])
        fact = {"kind": "study", "path": study["path"], "sha256": study["sha256"]}
        if (completed or sources) and sources != [fact]:
            raise ValueError("study input does not match the captured source")
    elif sources:
        raise ValueError("missing study source settings")
    if completed or "packages" in provenance:
        _check_packages(provenance.get("packages"), "provenance.packages")
    if (completed or "failure_laws" in provenance) and not isinstance(
        provenance.get("failure_laws"), dict
    ):
        raise ValueError("provenance.failure_laws must be an object")
    metrics = provenance.get("metrics", None if completed else {})
    if not isinstance(metrics, dict) or not all(
        _input_name(name) and _input_name(version) for name, version in metrics.items()
    ):
        raise ValueError("provenance.metrics must map metric names to versions")
    if "time_metrics" in metrics:
        from .metrics.time import TIME_METRICS_VERSION

        if metrics["time_metrics"] != TIME_METRICS_VERSION:
            raise ValueError(
                "provenance.metrics.time_metrics does not match the implementation"
            )
    if "answers_from" in provenance and not (
        completed
        and isinstance(provenance["answers_from"], str)
        and _RECORD_DIGEST(provenance["answers_from"])
    ):
        raise ValueError(
            "provenance.answers_from must be the digest of a completed record"
        )
    if "equipment_totals" in provenance:
        if record["settings"].get("price_equipment") is not True:
            raise ValueError(
                "provenance.equipment_totals requires settings.price_equipment"
            )
        totals = priced_totals(provenance["equipment_totals"])
        if model is not None:
            from netlab_model import model_cost

            cost = model_cost(model)
            if totals != {"capex": cost.capex, "power": cost.power}:
                raise ValueError("provenance.equipment_totals does not match the model")
    if not completed:
        if {"time_captures", "time_metrics_version"} & provenance.keys():
            raise ValueError(
                "provenance.time_captures and time_metrics_version require a time answer"
            )
        if limited:
            raise ValueError("load series and their size limits require a time answer")
        return model, False, False, outputs, time_outputs
    if model is None:
        raise ValueError("provenance.model is missing")
    if "requested_questions" not in record or any(
        not isinstance(question, dict) or not _input_name(question.get("name"))
        for question in questions
    ):
        raise ValueError("requested_questions or questions has an invalid shape")
    with _located("settings.names"):
        ordered = run_order(model, tuple(record["settings"]["names"]))
    if list(ordered) != requested or requested != [
        question["name"] for question in questions
    ]:
        raise ValueError(
            f"requested_questions and questions must match model order {list(ordered)!r}"
        )
    captures, complete, timed = _check_answers(
        model, ordered, record, time_outputs, recorded, fresh_time
    )
    if fresh_time:
        provenance["time_captures"] = captures
    if limited and not _has_load_series(questions) and "reuse_refusal" not in record:
        raise ValueError("provenance.loads requires reuse_refusal")
    if limited.keys() - {
        question["name"]
        for question in questions
        if question["status"] == "answered"
        and question["observation"]["kind"] == "loss_over_time"
    }:
        raise ValueError("provenance.loads names a question without a time answer")
    if (
        timed != ("time_captures" in provenance)
        or not _same_typed(provenance.get("time_captures", []), captures)
        or (not timed and "time_metrics_version" in provenance)
    ):
        raise ValueError(
            "provenance.time_captures or time_metrics_version does not match the observations"
        )
    return model, complete, timed, outputs, time_outputs


def _reuse_key(record: dict, complete: bool, timed: bool) -> str | None:
    if not complete or record.get("reuse_refusal"):
        return None
    provenance = record["provenance"]
    packages = provenance["packages"]
    required = {"netlab", "netlab-model", "ngraph", "netgraph-core"}
    build = record.get("build")
    if build is not None:
        required.add("netlab-topogen")
        if not build.get("packages") or any(
            packages.get(name) != identity
            for name, identity in build["packages"].items()
        ):
            return None
    if timed:
        required.add("netlab-sim")
    if not required <= packages.keys() or any(
        not identity.get("record_sha256")
        or not identity["version"]
        or identity.get("reuse_refusal")
        for identity in packages.values()
    ):
        return None
    if (
        record["settings"].get("price_equipment")
        and "equipment_totals" not in provenance
    ):
        return None
    model = provenance["model"]
    return fingerprint(
        {
            "schema": record["schema"],
            "row": record["row"],
            "coordinates": record["coordinates"],
            # The machine can set the number of threads. It never changes an answer.
            "settings": {
                name: value
                for name, value in record["settings"].items()
                if name != "workers"
            },
            "packages": packages,
            "model": (model["sha256"], model["view_digest"]),
            "results_count": provenance["results_count"],
            "files": [
                (item["kind"], item.get("input"), item["sha256"])
                for item in provenance["input_files"]
            ],
            "build": None
            if build is None
            else {
                "timeout": build["timeout"],
                "files": [
                    (
                        item["kind"],
                        item.get("step"),
                        item.get("parameter"),
                        item["sha256"],
                    )
                    for item in build["input_files"]
                ],
                "steps": [
                    {key: value for key, value in step.items() if key != "duration"}
                    for step in build["steps"]
                ],
            },
            "tables": [
                {key: value for key, value in table.items() if key != "content"}
                for table in provenance["tables"]
            ],
            **(
                {
                    "time_captures": provenance["time_captures"],
                    "time_metrics_version": provenance["time_metrics_version"],
                }
                if timed
                else {}
            ),
            "failure_laws": provenance["failure_laws"],
            "metrics": provenance["metrics"],
            "questions": [
                (question["name"], question["failure_seeds"])
                for question in record["questions"]
            ],
        }
    )


def _content_digest(record: dict) -> str:
    fields = {name: value for name, value in record.items() if name != "content_sha256"}
    return sha256(
        json.dumps(fields, allow_nan=False, sort_keys=True).encode()
    ).hexdigest()


def _seal_record(
    record: dict,
    *,
    checked: _CheckedModel | None = None,
    fresh_time: frozenset[str] = frozenset(),
) -> Run:
    """Check new producer evidence, seal it and transfer ownership to the Run.

    The row uses the time documents checked for its questions. The model that
    this process solved, given as `checked`, is reused unless
    `NETLAB_CHECK_EVERY_BUILD=1`. The digests of the answers are made here.
    """
    from .results import _from_record

    if os.environ.get("NETLAB_CHECK_EVERY_BUILD") == "1":
        checked = None
    try:
        with _located(f"Record {record.get('row')!r}"):
            record.setdefault("schema", RUN_SCHEMA)
            model, complete, timed, outputs, time_outputs = _check_record(
                record, checked=checked, recorded=False, fresh_time=fresh_time
            )
            record["source"] = _source_header(record.get("provenance", {}))
            record["reuse_key"] = _reuse_key(record, complete, timed)
            record["content_sha256"] = _content_digest(record)
            return _from_record(record, model, outputs, time_outputs)
    except ValueError as error:
        raise PublicationError(str(error)) from error


def _decode_record(record: dict) -> Run:
    """Take ownership of a decoded JSON object and verify the published evidence."""
    from .results import _from_record

    label = f"Record {record.get('row')!r}" if isinstance(record, dict) else "Record"
    with _located(label):
        model, complete, timed, outputs, time_outputs = _check_record(record)
        reuse = record.get("reuse_key", False)
        if reuse is not None and (
            not isinstance(reuse, str) or reuse != _reuse_key(record, complete, timed)
        ):
            raise ValueError("reuse_key does not match the checked inputs")
        if record.get("content_sha256") != _content_digest(record):
            raise ValueError("content_sha256 does not match the record")
        return _from_record(record, model, outputs, time_outputs)


def _json_object(pairs: list[tuple[str, object]]) -> dict:
    result: dict = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _json_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"nonfinite JSON number {text}")
    return value


@dataclass(frozen=True, slots=True)
class RunHeader:
    """What a record says about itself in its first fields. Its answers are not checked.

    `source` is the path of the model or study file as the run was given it, and
    `source_sha256` is the digest of its text.
    """

    row: str
    coordinates: Mapping[str, str | int | float | bool | None]
    status: str
    source: str | None
    source_sha256: str | None = None


_HEADER_BYTES = 64 * 1024
_HEADER_FIELDS = frozenset({"schema", "row", "coordinates", "status", "source"})


def _first_fields(text: str) -> dict:
    """The fields that name a record. They stand before all others."""
    decode = json.JSONDecoder(object_pairs_hook=_json_object).raw_decode

    def after(at: int, sign: str) -> int:
        """The place behind a sign and the spaces around it."""
        found = re.compile(rf"\s*{sign}\s*").match(text, at)
        if found is None:
            raise ValueError(f"expected {sign!r} at character {at}")
        return found.end()

    fields: dict = {}
    at = after(0, "{")
    while True:
        key, at = decode(text, at)
        if key not in _HEADER_FIELDS:
            return fields
        fields[key], at = decode(text, after(at, ":"))
        if key == "schema":
            _check_schema(fields[key])
        at = after(at, ",")


def read_header(path: str | Path, data: BinaryIO | None = None) -> RunHeader:
    """Read the first fields of a record, from its path or from an open file.

    This takes the same short time for a record of any size, so a program can list the
    records of a folder. `read_run` checks a record before its answers are used.
    """
    try:
        with _located(Path(path)):
            with Path(path).open("rb") if data is None else nullcontext(data) as file:
                text = file.read(_HEADER_BYTES).decode("utf-8", errors="ignore")
            if not text.lstrip().startswith("{"):
                _check_schema(None)
            fields = _first_fields(text)
            source = fields.get("source")
            match fields["row"], fields["coordinates"], fields["status"]:
                case str(row), dict(coordinates), str(status) if status in STATUSES:
                    return RunHeader(
                        row,
                        MappingProxyType(coordinates),
                        status,
                        None if source is None else str(source["name"]),
                        None if source is None else source.get("sha256"),
                    )
            raise ValueError("invalid run header")
    except RecordError:
        raise
    except _LocatedError as error:
        raise RecordError(
            error.message, "record-damaged", locations=error.locations
        ) from error


def _read_record(path: str | Path, data: BinaryIO | None = None) -> dict:
    """Parse a record, from its path or from an open copy of it."""
    with _located(Path(path)):
        with Path(path).open("rb") if data is None else data as file:
            text = TextIOWrapper(file, encoding="utf-8").read()
        if not text.lstrip().startswith("{"):
            _check_schema(None)
        return json.loads(
            text,
            object_pairs_hook=_json_object,
            parse_float=_json_float,
            parse_constant=_json_float,
        )


def _read_published(path: Path, row: str, receipt: str) -> Run:
    """Open a row already checked by the worker for this batch."""
    from .results import _from_record

    record = _read_record(path)
    with _located(Path(path)):
        if (
            not isinstance(record, dict)
            or record.get("row") != row
            or record.get("content_sha256") != receipt
            or _content_digest(record) != receipt
        ):
            raise ValueError("run does not match its publication receipt")
        outputs, time_outputs = _check_settings(record)
        provenance = record.get("provenance", {})
        model = (
            _checked_model(provenance, record["settings"].get("max_rows"))
            if "model" in provenance
            else None
        )
        return _from_record(record, model, outputs, time_outputs)


def read_run(path: str | Path) -> Run:
    """Open and verify a run using only its published evidence."""
    return _read_checked(path)


def _read_checked(path: str | Path, data: BinaryIO | None = None) -> Run:
    """Check a record, from its path or from an open copy that is then closed."""
    try:
        record = _read_record(path, data)
        with _located(Path(path)):
            return _decode_record(record)
    except RecordError:
        raise
    except _LocatedError as error:
        raise RecordError(
            error.message, "record-damaged", locations=error.locations
        ) from error
    except ValueError as error:
        raise RecordError(str(error), "record-damaged") from error
