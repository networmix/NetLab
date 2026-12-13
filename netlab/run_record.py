"""In-process model run records and published observation checks."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from typing import TYPE_CHECKING, Any, Literal

from .artifacts import fingerprint

if TYPE_CHECKING:
    from netlab_model import Answer, Model, Refusal, Results, Source
    from netlab_sim.frontend import Outputs as TimeOutputs
    from ngraph import Outputs

RUN_SCHEMA = "netlab-run/2"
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
# The engines that answer each solver's questions, as an answers document
# names their versions.
_ENGINES = {"netgraph": ("ngraph", "netgraph-core"), "netlab-sim": ("netlab-sim",)}


@dataclass(frozen=True)
class QuestionRecord:
    """The attached answer or structured issue for one model question."""

    name: str
    status: Literal["answered", "refused", "not_answered"]
    duration: float
    answer: Answer | None = None
    refusals: tuple[Refusal, ...] = ()
    missing_inputs: tuple[str, ...] = ()
    failure_seeds: tuple[int | None, ...] = ()


@dataclass(frozen=True)
class RunRecord:
    """The model, execution settings and outcomes in dependency order."""

    model: Model
    names: tuple[str, ...]
    results: Results | tuple[Results, ...] | None
    workers: int | None
    outputs: Outputs
    questions: tuple[QuestionRecord, ...]
    duration: float
    refusals: tuple[Refusal, ...] = ()
    requested_questions: tuple[str, ...] = ()
    time_outputs: TimeOutputs | None = None


def _digest(data: bytes) -> str:
    return "sha256:" + sha256(data).hexdigest()


def _same_typed(left: object, right: object) -> bool:
    """Compare nested data by type and value, including mapping keys."""
    if type(left) is not type(right):
        return False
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


def _check_build_steps(
    steps: object, *, model_digest: str | None = None
) -> Sequence[Mapping]:
    """Validate a TopoGen trace and optionally bind it to the effective document."""
    digest = re.compile(r"sha256:[0-9a-f]{64}").fullmatch
    if not isinstance(steps, (list, tuple)) or not steps:
        raise ValueError("missing build steps")
    previous = None
    for index, step in enumerate(steps):
        if not isinstance(step, Mapping):
            raise ValueError(f"build step {index + 1} must be a mapping")
        name = step.get("name")
        if type(name) is not str or not name:
            raise ValueError(f"build step {index + 1} must name the step")
        inputs = step.get("input_digests")
        if (
            not isinstance(step.get("parameters"), Mapping)
            or not isinstance(inputs, Mapping)
            or any(type(key) is not str for key in inputs)
            or any(
                type(value) is not str or not digest(value)
                for value in (
                    step.get("input_digest"),
                    step.get("output_digest"),
                    *inputs.values(),
                )
            )
        ):
            raise ValueError(f"step {name!r} has malformed parameters or digests")
        if not _text_keys(step["parameters"]):
            raise ValueError(
                f"step {name!r} parameters have a key that is not text at some "
                "level; the record's JSON would write it as text"
            )
        if previous is not None and step["input_digest"] != previous:
            raise ValueError(
                f"step {name!r} does not continue the preceding step digest"
            )
        previous = step["output_digest"]
    if model_digest is not None and previous != model_digest:
        raise ValueError(
            f"step {steps[-1]['name']!r} output digest does not match the model document"
        )
    return steps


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


def record_status(record: object) -> str:
    """The status of a published run record; anything else is an error."""
    row = record.get("row") if isinstance(record, Mapping) else None
    label = "The record" if row is None else f"Record {row!r}"
    if not isinstance(record, Mapping) or record.get("schema") != RUN_SCHEMA:
        raise ValueError(f"{label} is not a {RUN_SCHEMA} record")
    status = record.get("status")
    if status not in STATUSES:
        raise ValueError(f"{label} status is missing or invalid")
    return status


def priced_totals(totals: object) -> dict[str, Fraction]:
    """The exact CAPEX and power of a priced row, as the worker writes them."""
    if not isinstance(totals, Mapping) or totals.keys() != {"capex", "power"}:
        raise ValueError("provenance.equipment_totals must give capex and power")
    amounts = {}
    for field in ("capex", "power"):
        value = totals[field]
        amount = _exact(value) if type(value) is str else None
        if amount is None or amount < 0 or str(amount) != value:
            raise ValueError(
                f"provenance.equipment_totals.{field} is not an exact "
                f"nonnegative number: {value!r}"
            )
        amounts[field] = amount
    return amounts


def _invalid(
    question: dict, field: str, problem: str = "is missing or invalid"
) -> ValueError:
    return ValueError(f"Question {question.get('name')!r}: {field} {problem}")


def _required(question: dict, path: str, kind: type) -> Any:
    """The question's field at the dotted ``path``, of type ``kind``; a located error if not."""
    value: object = question
    for key in path.split("."):
        value = value.get(key) if isinstance(value, dict) else None
    if not isinstance(value, kind):
        raise _invalid(question, path)
    return value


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


def _exact(value: object) -> Fraction | None:
    """An exact amount as the record writes it (an integer or a rational string)."""
    if type(value) is int:
        return Fraction(value)
    if isinstance(value, str):
        try:
            return Fraction(value)
        except (ValueError, ZeroDivisionError):
            return None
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
    if not isinstance(issue, dict) or not _input_name(issue.get("rule")):
        return False
    if "message" in issue and not isinstance(issue["message"], str):
        return False
    places = issue.get("places", [])
    return isinstance(places, list) and all(
        isinstance(place, dict)
        and isinstance(place.get("source"), str)
        and "line" in place
        and (not place["line"] or "column" in place)
        for place in places
    )


def _time_runs(observation: dict):
    (answer,) = observation["document"]["answers"]
    return (
        (study, row) for study in answer["result"]["studies"] for row in study["runs"]
    )


def _complete_time_window(row: dict) -> bool:
    run = row["run"]
    return run["status"] in {"converged", "deadline_exceeded"} and run["covered"] == [
        0,
        run["horizon"],
    ]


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


def _check_document(question: dict, provenance: dict, solver: str) -> dict:
    """The question's one answer, from its answers document, bound to the record.

    NetLab-Model checks the document's form and arithmetic. The record binds
    it: one answer, to this question, of the observation's kind, from the
    solver, on the record's model view, by the versions the record installed,
    sealed by ``expected.answer_sha256``.
    """
    from netlab_model import build_answers

    observation, expected = question["observation"], question["expected"]
    kind = observation["kind"]
    document = observation["document"]
    build_answers(document)
    answers = document["answers"]
    versions = document["provenance"]["versions"]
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
    if document["provenance"]["view_digest"] != provenance["model"]["view_digest"]:
        raise _invalid(
            question, "observation.document", "answers another model than the record's"
        )
    if any(
        versions.get(name) != packages.get(name, {}).get("version")
        for name in ("netlab-model", *_ENGINES[solver])
    ):
        raise _invalid(
            question,
            "observation.document",
            "names other package versions than the record installed",
        )
    if fingerprint(document) != expected["answer_sha256"]:
        raise _invalid(
            question, "observation.document", "does not match expected.answer_sha256"
        )
    return answers[0]


def _check_static_answer(question: dict, record: dict) -> dict:
    """A NetGraph answer, and the reference costs a computed placement keeps.

    The costs are present exactly when the row's outputs ask for
    ``reference_cost`` and the answer is a computed placement: one least
    healthy path cost (or ``None`` for an unreachable row) per placement row
    of each answered case, in row order.
    """
    observation, expected = question["observation"], question["expected"]
    answer = _check_document(question, record["provenance"], "netgraph")
    if not _study_seeds(question, answer):
        raise _invalid(
            question, "failure_seeds", "does not match the answer's study seeds"
        )
    costs = observation.get("reference_cost")
    asked = record["settings"]["outputs"].get("reference_cost") is True
    if (costs is not None) != (asked and answer["result"]["kind"] == "placement"):
        raise _invalid(
            question, "observation.reference_cost", "does not match the row's outputs"
        )
    if costs is None:
        if "reference_cost_sha256" in expected:
            raise _invalid(question, "expected.reference_cost_sha256")
        return answer
    if (
        fingerprint(costs) != expected.get("reference_cost_sha256")
        or not isinstance(costs, list)
        or any(
            cost is not None and (type(cost) is not int or cost < 0) for cost in costs
        )
    ):
        raise _invalid(question, "observation.reference_cost")
    for study in answer["result"]["studies"]:
        for case in study["cases"]:
            if "failed" not in case and len(case["rows"]) != len(costs):
                raise _invalid(
                    question,
                    "observation.reference_cost",
                    f"does not give one cost per placement row of case {case['index']}",
                )
    return answer


def _check_time_answer(question: dict, record: dict) -> None:
    observation, expected = question["observation"], question["expected"]
    answer = _check_document(question, record["provenance"], "netlab-sim")
    if (
        question["failure_seeds"] != expected["failure_seeds"]
        or not _study_seeds(question, answer)
        or fingerprint(observation["time_metrics"]) != expected["metrics_sha256"]
    ):
        raise ValueError("Time observations do not match attached answer")
    settings, model = record["settings"], record["provenance"]["model"]
    options = settings.get("time_outputs", {})
    offsets = [Fraction(at) for at in options.get("tables_at", ())]
    for _, row in _time_runs(observation):
        if (
            row["context"]["model"]
            != {"digest": model["view_digest"], "document_digest": model["sha256"]}
            or ("delivery" in row) != options.get("delivery", False)
            or [Fraction(at["instant"]) for at in row.get("tables_at", ())] != offsets
        ):
            raise ValueError(
                "Time observations do not match request or selected outputs"
            )


def check_observations(record: dict, *, complete: bool = True) -> dict[str, dict]:
    """Require the complete set of answered questions, each with its checked answer.

    The readers pass ``complete=False``: a question the runner refused or
    could not answer is then allowed in the shape the runner writes (no
    request or answer, and the refusal or missing inputs), as is a time
    window that did not finish. Every answered question is checked as for
    reuse, and a model without questions has nothing to read. The result
    holds each answered static question's answer from its answers document,
    which NetLab-Model checked. The record must have the current form: the row,
    its build and each question state their elapsed ``duration`` and the row
    and build their ``timeout``, in seconds or ``None``. A record of another
    schema, without one, or without a run status is refused first.
    """
    record_status(record)
    settings = record.get("settings")
    selected = settings.get("names") if isinstance(settings, dict) else None
    if not isinstance(selected, list) or not all(
        isinstance(name, str) for name in selected
    ):
        raise ValueError("Record settings.names is missing or invalid")
    outputs = settings.get("outputs") if isinstance(settings, dict) else None
    if not isinstance(outputs, dict) or any(
        name not in OUTPUTS or type(flag) is not bool for name, flag in outputs.items()
    ):
        raise ValueError("Record settings.outputs is missing or invalid")
    _check_elapsed(record, "duration", "Record duration")
    _check_elapsed(settings, "timeout", "Record settings.timeout")
    build = record.get("build")
    if build is not None:
        _check_elapsed(build, "duration", "Record build.duration")
        _check_elapsed(build, "timeout", "Record build.timeout")
    questions = record.get("questions")
    requested = record.get("requested_questions")
    if (
        not isinstance(questions, list)
        or not isinstance(requested, list)
        or not all(
            isinstance(question, dict) and isinstance(question.get("name"), str)
            for question in questions
        )
        or (complete and not questions)
        or [question["name"] for question in questions] != requested
        or len(set(requested)) != len(requested)
        # Each question the row selected is requested, with what it needs.
        or not set(selected) <= set(requested)
    ):
        raise ValueError(
            "Published question list does not match the requested questions"
        )
    checked: dict[str, dict] = {}
    captures: list = []
    for question in questions:
        with _located(question):
            _check_question(question, record, complete, checked, captures)
    if record["provenance"].get("time_captures", []) != captures:
        raise ValueError("Time capture provenance does not match observations")
    return checked


def _check_elapsed(owner: object, field: str, label: str) -> None:
    """Elapsed wall-clock seconds, or None where there are none, under ``field``."""
    value = owner.get(field, False) if isinstance(owner, Mapping) else False
    if value is not None and (
        type(value) not in (int, float) or not math.isfinite(value) or value < 0
    ):
        raise ValueError(f"{label} is missing or invalid")


@contextmanager
def _located(question: dict) -> Iterator[None]:
    """Name the question in an error of its check that does not name it yet."""
    try:
        yield
    except ValueError as error:
        name = f"Question {question.get('name')!r}"
        message = str(error)
        if message.startswith(name):
            raise
        raise ValueError(f"{name}: {message.removeprefix('Question ')}") from error


# The fields every answered question's record carries, and those of a timed one.
_ENVELOPE = (
    ("observation", dict),
    ("observation.kind", str),
    ("observation.document", dict),
    ("expected", dict),
    ("expected.kind", str),
    ("expected.answer_sha256", str),
    ("failure_seeds", list),
)
_TIME_ENVELOPE = (
    ("observation.time_metrics", list),
    ("expected.failure_seeds", list),
    ("expected.metrics_sha256", str),
)


def _check_question(
    question: dict,
    record: dict,
    complete: bool,
    checked: dict[str, dict],
    captures: list,
) -> None:
    """Check one question of a record."""
    status = question.get("status")
    if not isinstance(status, str):
        raise _invalid(question, "status")
    _check_elapsed(question, "duration", f"Question {question['name']!r} duration")
    for field in ("issues", "missing_inputs"):
        if not isinstance(question.get(field), list):
            raise _invalid(question, field)
    if status in _UNANSWERED:
        if complete:
            raise ValueError(f"Question {question['name']!r} is incomplete")
        _check_unanswered(question)
        return
    if status != "answered":
        raise _invalid(question, "status")
    answer = question.get("observation")
    if answer is None or question["issues"] or question["missing_inputs"]:
        raise ValueError(f"Question {question['name']!r} is incomplete")
    # The envelope's fields first, so a missing one is named, never a KeyError.
    for path, kind in _ENVELOPE:
        _required(question, path, kind)
    if answer["kind"] == "loss_over_time":
        for path, kind in _TIME_ENVELOPE:
            _required(question, path, kind)
        _check_time_answer(question, record)
        if complete and any(
            not _complete_time_window(row) for _, row in _time_runs(answer)
        ):
            raise ValueError(
                f"Question {question['name']!r} has an incomplete time window"
            )
        captures.extend(_time_captures(answer))
        return
    checked[question["name"]] = _check_static_answer(question, record)


def run_key(record: dict) -> str | None:
    """Return a complete record's reuse key, or None when no answer is reusable."""
    if (
        record.get("schema") != RUN_SCHEMA
        or record.get("status") != "completed"
        or record.get("reuse_refusal")
        or record["issues"]
    ):
        return None
    provenance = record["provenance"]
    packages = provenance["packages"]
    required = {"netlab", "netlab-model", "ngraph", "netgraph-core"}
    build = record.get("build")
    if build is not None:
        if build["status"] != "completed":
            return None
        required.add("netlab-topogen")
    if not required <= packages.keys() or any(
        not identity.get("record_sha256") or not identity["version"]
        for identity in packages.values()
    ):
        return None
    try:
        check_observations(record)
        timed = any(
            question["observation"]["kind"] == "loss_over_time"
            for question in record["questions"]
        )
        if timed and (
            "netlab-sim" not in packages
            or not isinstance(provenance.get("time_metrics_version"), str)
            or not provenance["time_metrics_version"]
            or "time_captures" not in provenance
        ):
            return None
        if "price_equipment" in record["settings"] or "equipment_totals" in provenance:
            if record["settings"]["price_equipment"] is not True:
                return None
            priced_totals(provenance["equipment_totals"])
    except (KeyError, TypeError, ValueError, ZeroDivisionError, AttributeError):
        return None
    questions = [
        (question["name"], question["failure_seeds"])
        for question in record["questions"]
    ]
    model = provenance["model"]
    if (
        not model["view_digest"]
        or _digest(model["document"].encode("utf-8")) != model["sha256"]
        or any(
            fingerprint(table["content"]) != table["content_sha256"]
            for table in provenance["tables"]
        )
    ):
        return None
    return fingerprint(
        {
            "schema": RUN_SCHEMA,
            "row": record["row"],
            "coordinates": record["coordinates"],
            "settings": record["settings"],
            "packages": packages,
            "model": (model["sha256"], model["view_digest"]),
            "files": [
                (item["kind"], item["sha256"]) for item in provenance["input_files"]
            ],
            "build": None
            if build is None
            else {
                "timeout": build["timeout"],
                "files": [
                    (item["kind"], item["sha256"]) for item in build["input_files"]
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
            "questions": questions,
        }
    )


def _seal_record(record: dict) -> None:
    record["schema"] = RUN_SCHEMA
    record["reuse_key"] = run_key(record)
    if record["reuse_key"] is not None:
        record["content_sha256"] = fingerprint(record)
