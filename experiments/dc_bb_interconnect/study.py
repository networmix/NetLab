"""Compare two backbone designs at the scale each supports when healthy."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import netlab_model as nm

from netlab import check_row, measure, readings
from netlab.jobs import ModelJob
from netlab.run_record import check_observations
from netlab.study import StudyReport

from .drawing import DcBbVisualizer, topology

_REPORT: StudyReport = {"metrics": ["alpha_star"], "max_scale": "scale"}
_DIRECTIONS = ("east", "west")


@dataclass(frozen=True)
class FailureCase:
    """One measured case, with exact chance or draw count and physical rates."""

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


def _failure(
    study: dict, quantum: Fraction, directions: dict[str, int]
) -> FailureReading:
    cases = study["cases"]
    if cases[0]["causes"]:
        raise ValueError(f"Study {study['name']!r} has no healthy reference")
    weight_kind = "occurrences" if study["kind"] == "drawn" else "chance"
    positive = [
        (weight, case) for case in cases if (weight := Fraction(case[weight_kind])) > 0
    ]
    if any("failed" in case for case in (cases[0], *(case for _, case in positive))):
        raise ValueError(f"Study {study['name']!r} has a judged case without delivery")
    reference = [demand["delivered_units"] for demand in cases[0]["demands"]]
    observed = tuple(
        FailureCase(
            case["index"],
            case["causes"],
            weight,
            *(
                quantum * sum(demand[f"{key}_units"] for demand in case["demands"])
                for key in ("delivered", "offered", "excused")
            ),
        )
        for weight, case in positive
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
        name: sum(
            weight
            * min(
                Fraction(1),
                Fraction(case["demands"][i]["delivered_units"], reference[i]),
            )
            for weight, case in positive
        )
        / weight_total
        if reference[i] and weight_total
        else None
        for name, i in directions.items()
    }
    return FailureReading(weight_kind, observed, worst, mean, directional)


def _placement(answer: dict) -> tuple[str, dict[str, FailureReading]]:
    """The checked answer of question 'placed': each failure study's delivery."""
    if answer["type"] != "placement" or answer["result"]["kind"] != "placement":
        raise ValueError("Question 'placed' must be a computed placement")
    result = {}
    quantum = Fraction(answer["q"])
    for study in answer["result"]["studies"]:
        name = study["name"]
        if not name or study["state"] or name in result:
            raise ValueError(
                "Question 'placed' needs distinct named failure studies without maintenance"
            )
        demands = [demand["demand"] for demand in study["cases"][0]["demands"]]
        directions = {demand: i for i, demand in enumerate(demands)}
        if directions.keys() != set(_DIRECTIONS) or len(demands) != len(directions):
            raise ValueError("Question 'placed' needs the east and west demands")
        result[name] = _failure(study, quantum, directions)
    return answer["rate_unit"], result


def report(rows: Sequence[ModelJob]) -> dict[str, DesignReading]:
    """Read the plan's published runs and prepare SVG layouts without solving again."""
    records = {}
    result = {}
    for row in rows:
        if not isinstance(row.row, str) or not row.row.strip() or row.row in records:
            raise ValueError(f"Empty or duplicate row name: {row.row!r}")
        try:
            record = json.loads(row.output.read_text(encoding="utf-8"))
            # The record was run for this row: its name, coordinates and model.
            check_row(row, record)
            if record["status"] != "completed":
                raise ValueError("Expected a completed run")
            answers = check_observations(record)
        except (ValueError, KeyError, TypeError, IndexError, AttributeError) as error:
            raise ValueError(f"{row.output}: {error}") from error
        records[row.row] = record, answers
    for row in rows:
        record, answers = records[row.row]
        scale = measure(record, report=_REPORT)["alpha_star"]
        if scale["status"] != "established":
            raise ValueError(f"{row.row}: {scale['reason']}")
        unit, failures = _placement(answers["placed"])
        result[row.row] = DesignReading(
            scale["value"], unit, failures, topology(record)
        )
    return result
