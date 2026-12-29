"""Compare two backbone designs at the scale each supports when healthy."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING

import netlab_model as nm

from netlab import ModelJob, check_row, measure, read_run, readings
from netlab.study import StudyReport

from .drawing import DcBbVisualizer, topology

if TYPE_CHECKING:
    from netlab.results import Case, Outcome, Run

_REPORT: StudyReport = {"metrics": ["alpha_star"], "max_scale": "scale"}
_DIRECTIONS = ("east", "west")


@dataclass(frozen=True)
class FailureCase:
    """One case with its weight, a chance or a number of draws, and its rates."""

    index: int
    causes: list[dict]
    weight: Fraction
    delivered: Fraction
    offered: Fraction
    excused: Fraction

    @property
    def delivery_ratio(self) -> Fraction | None:
        return self.delivered / self.offered if self.offered else None


@dataclass(frozen=True)
class FailureReading:
    weight_kind: str
    cases: tuple[FailureCase, ...]
    worst: FailureCase | None
    mean_delivery_ratio: Fraction | None
    directional_area: dict[str, Fraction | None]


@dataclass(frozen=True)
class DesignReading:
    scale: Fraction
    rate_unit: str
    failures: dict[str, FailureReading]
    topology: DcBbVisualizer


def plan(output: Path) -> list[ModelJob]:
    """The two variants with 50 and 100 Gb/s on each secondary WAN wire."""
    source = Path(__file__).with_name("network.yaml")
    settings = readings(_REPORT)
    jobs = []
    model = nm.read_model(source)
    for capacity in (50, 100):
        # The variant is the model with its swept variable set.
        document = nm.model_document(model.with_vars({"path-b": capacity}))
        name = f"path-b-{capacity}"
        jobs.append(
            ModelJob(
                name,
                document,
                output / f"{name}.run.json",
                coordinates={"path-b": capacity},
                workers=1,
                **settings,
            )
        )
    return jobs


def _failure(name: str, cases: list[Case]) -> FailureReading:
    healthy = cases[0]
    taken = (*healthy.down.values(), *healthy.drop.values(), healthy.circuits)
    if healthy.index != 0 or any(taken):
        raise ValueError(f"Study {name!r} needs a control without failures")
    positive = [case for case in cases if case.weight > 0]
    for case in (healthy, *positive):
        if case.failure is not None:
            raise ValueError(
                f"Study {name!r} has a judged case without delivery: {case.failure.message}"
            )
    reference = {key: value.amount for key, value in healthy.delivered.items()}
    if reference.keys() != set(_DIRECTIONS):
        raise ValueError("Question 'placed' needs the east and west demands")
    weighted_directions = dict.fromkeys(_DIRECTIONS, Fraction())
    observed = []
    for case in positive:
        weight = Fraction(case.weight)
        delivered = {key: value.amount for key, value in case.delivered.items()}
        observed.append(
            FailureCase(
                case.index,
                [dict(cause) for cause in case.causes],
                weight,
                sum(delivered.values(), Fraction()),
                sum((value.amount for value in case.offered.values()), Fraction()),
                sum((value.amount for value in case.excused.values()), Fraction()),
            )
        )
        for direction in _DIRECTIONS:
            if reference[direction]:
                weighted_directions[direction] += weight * min(
                    1, delivered[direction] / reference[direction]
                )
    ratios = [(entry.delivery_ratio, entry) for entry in observed]
    measured = [(ratio, entry) for ratio, entry in ratios if ratio is not None]
    worst = min(measured, key=lambda pair: pair[0])[1] if measured else None
    weight_total = sum((entry.weight for entry in observed), Fraction())
    mean = (
        sum(ratio * entry.weight for ratio, entry in measured) / weight_total
        if weight_total and len(measured) == len(observed)
        else None
    )
    directional = {
        key: value / weight_total if reference[key] and weight_total else None
        for key, value in weighted_directions.items()
    }
    return FailureReading(
        healthy.weight_kind, tuple(observed), worst, mean, directional
    )


def _placement(answer: Outcome) -> tuple[str, dict[str, FailureReading]]:
    """The checked answer of question 'placed': each failure study's delivery."""
    if answer.status != "answered":
        raise ValueError(f"Question 'placed' is {answer.status}: {answer.reason}")
    cases = answer.cases
    if answer.type != "placement" or any(case.table is not None for case in cases):
        raise ValueError("Question 'placed' must be a computed placement")
    studies: dict[str, list[Case]] = {}
    for case in cases:
        name = case.study
        if not name or case.state:
            raise ValueError(
                "Question 'placed' needs distinct named failure studies without maintenance"
            )
        study = studies.setdefault(name, [])
        if study and case.index == 0:
            raise ValueError("Question 'placed' needs distinct named failure studies")
        study.append(case)
    assert answer.rate_unit is not None
    return answer.rate_unit, {
        name: _failure(name, study) for name, study in studies.items()
    }


def report(rows: Sequence[ModelJob]) -> dict[str, DesignReading]:
    """Read the plan's published runs and prepare SVG layouts without solving again."""
    records: dict[str, Run] = {}
    result = {}
    for row in rows:
        if not isinstance(row.row, str) or not row.row.strip() or row.row in records:
            raise ValueError(f"Empty or duplicate row name: {row.row!r}")
        try:
            record = read_run(row.output)
            # The record was run for this row: its name, coordinates and model.
            check_row(row, record)
            if record.status != "completed":
                raise ValueError(f"Expected a completed run: {record.reason}")
        except ValueError as error:
            raise ValueError(f"{row.output}: {error}") from error
        records[row.row] = record
    for row in rows:
        record = records[row.row]
        scale = measure(record, report=_REPORT)["alpha_star"]
        if scale["status"] != "established":
            raise ValueError(f"{row.row}: {scale['reason']}")
        try:
            answer = record["placed"]
        except KeyError:
            raise ValueError(f"{row.row}: The run has no answer for 'placed'") from None
        unit, failures = _placement(answer)
        assert record.model is not None
        result[row.row] = DesignReading(
            scale["value"], unit, failures, topology(record.model)
        )
    return result
