"""Small working sets for study screens built from checked run revisions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from .metrics.model import _case_paths, _published
from .metrics.path_stretch import case_p99
from .metrics.time import _covered_loss
from .results import Run

Object = dict[str, Any]
Unit = str | tuple[str, str] | None

METRICS = {
    "delivery": "Delivery",
    "p99": "Path stretch p99",
    "loss": "Loss",
    "scale": "Scale",
}
DISPLAY = {"delivery": "percent", "p99": "ratio", "scale": "ratio"}


@dataclass(frozen=True, slots=True)
class Reading:
    value: Fraction | None
    unit: Unit = None
    reason: str | None = None

    def view(self) -> Object:
        from .views import _exact

        if self.value is None:
            reason = self.reason or "reading-unavailable"
            messages = {
                "path-costs-unpublished": "The record does not contain healthy reference path costs.",
                "no-delivered-paths": "No traffic reached a destination.",
                "no-offered-traffic": "No traffic was offered.",
                "incomplete-horizon": "The run does not cover the full horizon.",
                "no-feasible-scale": "The search found no feasible scale.",
                "no-weight": "The selection has no weighted draws.",
                "equipment-prices-unavailable": "This run has no published equipment prices.",
            }
            return {
                "status": "unavailable",
                "reason": reason,
                "message": messages.get(
                    reason, "The selected records do not give this reading."
                ),
            }
        return _exact(self.value, self.unit)


@dataclass(frozen=True, slots=True)
class CaseRef:
    record_revision: str
    question: str
    study_index: int
    index: int
    timed: bool = False

    def view(self) -> Object:
        return {
            "record_revision": self.record_revision,
            "question": self.question,
            "study_index": self.study_index,
            "run_index" if self.timed else "case_index": self.index,
        }


@dataclass(frozen=True, slots=True)
class Observation:
    ref: CaseRef
    study: str | None
    state: list[Any]
    weight_kind: str
    weight: Fraction
    readings: Mapping[str, Reading]
    healthy: bool
    causes: tuple[Object, ...]
    cause_weights: tuple[tuple[tuple[int, ...], Fraction], ...] | None
    basis: str = "case"
    failure: str | None = None


@dataclass(frozen=True, slots=True)
class ScreenRow:
    row: str
    coordinates: Object
    revision: str
    status: str
    issues: list[Object]
    warnings: tuple[Object, ...]
    questions: tuple[str, ...]
    observations: tuple[Observation, ...]
    cost: Object | None = None
    nodes: int | None = None


def _p99(case: Object, references: Sequence[int | None] | None) -> Reading:
    if references is None:
        return Reading(None, reason="path-costs-unpublished")
    shortest = {leaf: cost for leaf, cost in enumerate(references) if cost}
    try:
        value = case_p99(_case_paths(case), shortest)
    except ValueError:
        return Reading(None, reason="path-costs-incomplete")
    return Reading(value, reason="no-delivered-paths" if value is None else None)


def _static(
    answer: Object, observation: Object, ref: CaseRef, study: Object
) -> Observation:
    case = study["cases"][ref.index]
    weight_kind = "occurrences" if "occurrences" in case else "chance"
    weight = Fraction(case[weight_kind])
    reading: dict[str, Reading] = {}
    if "demands" in case:
        offered = sum(row["offered_units"] for row in case["demands"])
        delivered = sum(row["delivered_units"] for row in case["demands"])
        reading = {
            "offered_rate": Reading(
                offered * Fraction(answer["q"]), answer["rate_unit"]
            ),
            "delivered_rate": Reading(
                delivered * Fraction(answer["q"]), answer["rate_unit"]
            ),
            "path": Reading(
                sum(row.get("lost_path_units", 0) for row in case["demands"])
                * Fraction(answer["q"]),
                answer["rate_unit"],
            ),
            "delivery": Reading(
                Fraction(delivered, offered) if offered else None,
                reason=None if offered else "no-offered-traffic",
            ),
            "loss": Reading(
                (offered - delivered) * Fraction(answer["q"]), answer["rate_unit"]
            ),
            "p99": _p99(case, observation.get("reference_cost")),
        }
    if "scale" in case:
        reading["scale"] = Reading(
            None if case["scale"] is None else Fraction(case["scale"]),
            reason="no-feasible-scale" if case["scale"] is None else None,
        )
    cause_weights = case.get("cause_weights")
    return Observation(
        ref,
        study["name"],
        study["state"],
        weight_kind,
        weight,
        reading,
        ref.index == 0,
        tuple(case["causes"]),
        None
        if cause_weights is None
        else tuple(
            (tuple(row["causes"]), Fraction(row["weight"])) for row in cause_weights
        ),
        failure=case.get("failed", {}).get("message"),
    )


def _timed(ref: CaseRef, study: Object) -> Observation:
    row = study["runs"][ref.index]
    run, case, context = row["run"], row["case"], row["context"]
    kind = "chance" if "chance" in case else "occurrences"
    weight = Fraction(case["chance"] if kind == "chance" else case["count"])
    full = run.get("covered") == [0, run["horizon"]]
    amount = _covered_loss(row) if full else None
    observed = {
        "loss": Reading(
            amount,
            (run["rate_unit"], run["time_unit"]),
            "incomplete-horizon" if amount is None else None,
        )
    }
    causes = tuple(case["causes"])
    groups = ((tuple(range(len(causes))), weight),) if weight else ()
    control = context.get("control", False)
    return Observation(
        ref,
        context.get("study"),
        [context["task"]] if "task" in context else [],
        kind,
        weight,
        observed,
        control or not causes,
        causes,
        groups,
        "control" if control else "run",
    )


def summarize(run: Run) -> ScreenRow:
    """Extract screen readings and retain only their published case addresses."""
    from ._screen_cost import summarize_cost
    from .views import issues_view

    doc = _published(run)
    revision = doc["content_sha256"]
    observations = []
    issues = issues_view(run.issues)
    for question in doc["questions"]:
        outcome = run.get(question["name"])
        if outcome is not None:
            issues.extend(issues_view(outcome.issues))
        observation = question.get("observation")
        if not observation:
            continue
        (answer,) = observation["document"]["answers"]
        for index, study in enumerate(answer["result"]["studies"]):
            timed = "runs" in study
            for i in range(len(study["runs" if timed else "cases"])):
                ref = CaseRef(revision, question["name"], index, i, timed)
                observations.append(
                    _timed(ref, study)
                    if timed
                    else _static(answer, observation, ref, study)
                )
    return ScreenRow(
        doc["row"],
        doc["coordinates"],
        revision,
        run.status,
        issues,
        run.warnings,
        tuple(run),
        tuple(observations),
        summarize_cost(run),
        None
        if run.model is None
        else int(run.model.nodes.column("is_leaf").values.sum()),
    )


def pack_summary(row: ScreenRow) -> Object:
    """Transport a compact summary from the record reader to a screen worker."""
    return dict(
        row=row.row,
        coordinates=row.coordinates,
        revision=row.revision,
        status=row.status,
        issues=row.issues,
        warnings=list(row.warnings),
        questions=list(row.questions),
        nodes=row.nodes,
        observations=[
            dict(
                ref=[
                    entry.ref.record_revision,
                    entry.ref.question,
                    entry.ref.study_index,
                    entry.ref.index,
                    entry.ref.timed,
                ],
                study=entry.study,
                state=entry.state,
                weight_kind=entry.weight_kind,
                weight=str(entry.weight),
                readings={
                    key: [
                        None if item.value is None else str(item.value),
                        item.unit,
                        item.reason,
                    ]
                    for key, item in entry.readings.items()
                },
                healthy=entry.healthy,
                causes=list(entry.causes),
                basis=entry.basis,
                failure=entry.failure,
                cause_weights=None
                if entry.cause_weights is None
                else [(index, str(weight)) for index, weight in entry.cause_weights],
            )
            for entry in row.observations
        ],
        cost=None
        if row.cost is None
        else {
            "totals": {key: str(value) for key, value in row.cost["totals"].items()},
            "parts": [
                {**part, "capex": str(part["capex"]), "power": str(part["power"])}
                for part in row.cost["parts"]
            ],
        },
    )


def unpack_summary(row: Object) -> ScreenRow:
    """Restore exact arithmetic from the record reader's summary transport."""
    return ScreenRow(
        row["row"],
        row["coordinates"],
        row["revision"],
        row["status"],
        row["issues"],
        tuple(row["warnings"]),
        tuple(row["questions"]),
        tuple(
            Observation(
                CaseRef(*item["ref"]),
                item["study"],
                item["state"],
                item["weight_kind"],
                Fraction(item["weight"]),
                {
                    key: Reading(
                        None if value is None else Fraction(value),
                        tuple(unit) if isinstance(unit, list) else unit,
                        reason,
                    )
                    for key, (value, unit, reason) in item["readings"].items()
                },
                item["healthy"],
                tuple(item["causes"]),
                None
                if item["cause_weights"] is None
                else tuple(
                    (tuple(indices), Fraction(weight))
                    for indices, weight in item["cause_weights"]
                ),
                item["basis"],
                item["failure"],
            )
            for item in row["observations"]
        ),
        None
        if row["cost"] is None
        else {
            "totals": {
                key: Fraction(value) for key, value in row["cost"]["totals"].items()
            },
            "parts": [
                {
                    **part,
                    "capex": Fraction(part["capex"]),
                    "power": Fraction(part["power"]),
                }
                for part in row["cost"]["parts"]
            ],
        },
        row["nodes"],
    )
