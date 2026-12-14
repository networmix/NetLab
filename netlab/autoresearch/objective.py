"""Score a published model run against an objective with constraints."""

from __future__ import annotations

import operator
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from netlab_model import Document, Index, read_document

from netlab.metrics.model import (
    _StudyChoice,
    equipment_totals,
    placement_bandwidth,
    scale_worst_case,
)

from ._documents import refusal

if TYPE_CHECKING:
    from netlab.results import Run

# Reading name -> (question type it reads, or None when it reads the row).
READINGS: dict[str, str | None] = {
    "max_scale": "max_scale",
    "bandwidth_area": "placement",
    "power": None,
    "capex": None,
}

_OPERATORS: dict[str, Callable[[Fraction, Fraction], bool]] = {
    ">=": operator.ge,
    "<=": operator.le,
    "==": operator.eq,
}


@dataclass(frozen=True)
class MetricDef:
    reading: str
    question: str | None
    study: str | None = None


@dataclass(frozen=True)
class ConstraintDef:
    metric: str
    operator: str
    value: Fraction
    name: str


@dataclass
class ObjectiveResult:
    score: Fraction  # higher ranks better: the primary value, negated to minimize
    status: str  # "feasible" or "infeasible"
    primary_value: Fraction
    violated_constraints: list[str] = field(default_factory=list)
    all_metrics: dict[str, Fraction] = field(default_factory=dict)


# A limit is an integer, a decimal (39.5, 040.00, 4.0e+1) read from the digits
# written, or quoted decimal or fraction text ("2/3").
_EXACT = re.compile(
    r"[-+]?(?:[0-9]+\.[0-9]*|\.[0-9]+|0|[1-9][0-9]*)(?:[eE][-+]?[0-9]+)?"
)
_FRACTION = re.compile(r"[-+]?(?:0|[1-9][0-9]*)/[1-9][0-9]*")
_LINES = re.compile(r"\r\n|\r|\n")


def _limit(
    document: Document, lines: list[str], label: str, *where: str | Index
) -> str:
    """A constraint's limit as the exact text written: digits or a fraction."""
    value = document.part(*where).data()
    message = f"{label} must be a decimal number or a fraction"
    if type(value) is int:
        return str(value)
    if isinstance(value, str):
        if not (_EXACT.fullmatch(value) or _FRACTION.fullmatch(value)):
            raise refusal(document, f"{message}, not {value!r}", *where)
        return value
    if type(value) is float:
        # The float keeps about 17 digits; the limit is the decimal written there.
        place = document.place(*where)
        line = lines[place.line - 1] if 0 < place.line <= len(lines) else ""
        written = _EXACT.match(line, place.column - 1)
        if written is not None and float(written.group()) == value:
            return written.group()
    raise refusal(document, message, *where)


def _fields(
    document: Document,
    value: object,
    label: str,
    where: tuple[str | Index, ...],
    allowed: set[str],
    required: set[str],
) -> dict:
    """A map with only the allowed keys and every required one."""
    if not isinstance(value, dict):
        raise refusal(document, f"{label} must be a map", *where)
    unknown = sorted(map(str, value.keys() - allowed))
    if unknown:
        raise refusal(
            document, f"{label} has unknown keys: {', '.join(unknown)}", *where
        )
    missing = sorted(required - value.keys())
    if missing:
        raise refusal(document, f"{label} needs: {', '.join(missing)}", *where)
    return value


def _text(document: Document, value: object, label: str, *where: str | Index) -> str:
    if not isinstance(value, str):
        raise refusal(document, f"{label} must be text", *where)
    return value


class ObjectiveFunction:
    """Parse ``objective.yml``; read each metric from a run record by name.

    The file is read under the model language's reading rules; a refusal names
    the place of the value at fault.
    """

    def __init__(self, path: Path) -> None:
        data = Path(path).read_bytes()
        document = read_document(data, name=str(path))
        lines = _LINES.split(data.decode("utf-8-sig"))
        data = _fields(
            document,
            document.data(),
            "objective",
            (),
            {"direction", "primary_metric", "metrics", "constraints"},
            {"direction", "primary_metric", "metrics"},
        )
        self.direction: str = _text(
            document, data["direction"], "direction", "direction"
        )
        if self.direction not in ("maximize", "minimize"):
            raise refusal(
                document,
                f"direction must be 'maximize' or 'minimize', got {self.direction!r}",
                "direction",
            )
        metrics = data["metrics"]
        if not isinstance(metrics, dict) or not metrics:
            raise refusal(document, "metrics must map names to readings", "metrics")
        self.metrics: dict[str, MetricDef] = {}
        self._document = document
        for name, spec in metrics.items():
            where = ("metrics", name)
            label = f"metric {name!r}"
            if not isinstance(name, str):
                raise refusal(document, f"{label}: a metric name is text", *where)
            spec = _fields(
                document,
                spec,
                label,
                where,
                {"reading", "question", "study"},
                {"reading"},
            )
            reading = _text(
                document, spec["reading"], f"{label}: reading", *where, "reading"
            )
            if reading not in READINGS:
                raise refusal(
                    document,
                    f"{label}: unknown reading {reading!r}; readings: {', '.join(READINGS)}",
                    *where,
                    "reading",
                )
            question = spec.get("question")
            if READINGS[reading] is None and question is not None:
                raise refusal(
                    document, f"{label}: reading {reading!r} takes no question", *where
                )
            if READINGS[reading] is not None and (
                not isinstance(question, str) or not question
            ):
                raise refusal(
                    document, f"{label}: reading {reading!r} needs a question", *where
                )
            kind = READINGS[reading]
            if kind is not None and isinstance(question, str):
                read = self.questions.get(question)
                if read is not None and read != kind:
                    raise refusal(
                        document,
                        f"Question {question!r} is read both as a {read} and as a "
                        f"{kind}; read each question one way",
                        *where,
                    )
            study = spec.get("study")
            if study is not None:
                if reading != "bandwidth_area":
                    raise refusal(
                        document,
                        f"{label}: reading {reading!r} takes no study",
                        *where,
                        "study",
                    )
                study = _text(document, study, f"{label}: study", *where, "study")
            self.metrics[name] = MetricDef(reading, question, study)
        self.primary_metric: str = _text(
            document, data["primary_metric"], "primary_metric", "primary_metric"
        )
        if self.primary_metric not in self.metrics:
            raise refusal(
                document,
                f"primary_metric {self.primary_metric!r} not found in metrics",
                "primary_metric",
            )
        constraints = data.get("constraints", [])
        if not isinstance(constraints, list):
            raise refusal(document, "constraints must be a list", "constraints")
        self.constraints: list[ConstraintDef] = []
        for index, spec in enumerate(constraints):
            where = ("constraints", Index(index))
            label = f"constraint {index}"
            spec = _fields(
                document,
                spec,
                label,
                where,
                {"metric", "operator", "value", "name"},
                {"metric", "operator", "value"},
            )
            metric = _text(
                document, spec["metric"], f"{label} metric", *where, "metric"
            )
            if metric not in self.metrics:
                raise refusal(document, f"{label}: unknown metric {metric!r}", *where)
            operator = _text(
                document, spec["operator"], f"{label} operator", *where, "operator"
            )
            if operator not in _OPERATORS:
                raise refusal(
                    document,
                    f"{label}: unsupported operator {operator!r}; "
                    f"operators: {', '.join(_OPERATORS)}",
                    *where,
                    "operator",
                )
            limit = _limit(document, lines, f"{label} value", *where, "value")
            name = _text(
                document,
                spec.get("name", f"{metric}_{operator}_{limit}"),
                f"{label} name",
                *where,
            )
            self.constraints.append(
                ConstraintDef(metric, operator, Fraction(limit), name)
            )

    @property
    def questions(self) -> dict[str, str]:
        """Each question the metrics read, with the question type it must have."""
        return {
            spec.question: kind
            for spec in self.metrics.values()
            if spec.question is not None
            and (kind := READINGS[spec.reading]) is not None
        }

    @property
    def needs_pricing(self) -> bool:
        return any(READINGS[spec.reading] is None for spec in self.metrics.values())

    def check_questions(self, asked: Mapping[str, str]) -> None:
        """Refuse a model, given as its questions' types, that lacks a metric's question."""
        for question, kind in self.questions.items():
            if question not in asked:
                raise ValueError(f"The model asks no question {question!r}")
            if asked[question] != kind:
                raise ValueError(
                    f"Question {question!r} is a {asked[question]} question; "
                    f"the objective reads a {kind} answer"
                )

    def read_metric(self, result: Run, name: str) -> Fraction:
        """Read one metric; raise ValueError naming why it has no value."""
        spec = self.metrics[name]
        if spec.reading in ("power", "capex"):
            return getattr(equipment_totals(result), spec.reading)
        assert spec.question is not None
        try:
            outcome = result[spec.question]
        except KeyError:
            raise ValueError(
                f"Metric {name!r}: the run has no question {spec.question!r}"
            ) from None
        if outcome.status != "answered":
            raise ValueError(
                f"Metric {name!r}: question {spec.question!r} is "
                f"{outcome.status}: {outcome.reason}"
            )
        if spec.reading == "max_scale":
            worst = scale_worst_case(result, outcome.name)
            value = None if worst is None else worst.scale
        else:
            # The area reads no probability level; a question with several
            # studies is read at the study the metric names.
            try:
                reading = placement_bandwidth(
                    result, outcome.name, study=spec.study, probabilities=()
                )
            except _StudyChoice as error:
                raise refusal(
                    self._document,
                    f"Metric {name!r}: {error}",
                    "metrics",
                    name,
                    *(() if spec.study is None else ("study",)),
                ) from None
            value = None if reading is None else reading.area
        if value is not None:
            return value
        reason = (
            "has no feasible scale"
            if spec.reading == "max_scale"
            else "has no bandwidth reading"
        )
        raise ValueError(f"Metric {name!r}: question {spec.question!r} {reason}")

    def evaluate(self, result: Run) -> ObjectiveResult:
        """Read every metric and check the constraints on exact values."""
        values = {name: self.read_metric(result, name) for name in self.metrics}
        violated = [
            c.name
            for c in self.constraints
            if not _OPERATORS[c.operator](values[c.metric], c.value)
        ]
        primary = values[self.primary_metric]
        return ObjectiveResult(
            score=primary if self.direction == "maximize" else -primary,
            status="infeasible" if violated else "feasible",
            primary_value=primary,
            violated_constraints=violated,
            all_metrics=values,
        )
