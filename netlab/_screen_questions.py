"""Descriptive readings and the question each published value answers."""

from __future__ import annotations

import json
from collections.abc import Mapping
from hashlib import sha256
from typing import TYPE_CHECKING

from ._view_summary import answer_readings

if TYPE_CHECKING:
    from ._screen_data import Object
    from .results import Run


def _declaration(groups: Mapping, name: str) -> Mapping | None:
    if name in groups:
        return groups[name]
    head, sep, rest = name.partition("/")
    return (
        _declaration(groups.get(head, {}).get("questions", {}), rest) if sep else None
    )


def _digest(value: object) -> str:
    return sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=True).encode()
    ).hexdigest()


def question_facts(run: Run, doc: Object, report: Mapping) -> Object:
    """Keep question definitions independently of the plan's choice of metrics."""
    from ._comparison import curve_facts
    from .metrics.model import _placement_availability, _UnavailableReading
    from .views import json_value

    model = run.model
    if model is None:
        return {}
    written = json.loads(doc["provenance"]["model"]["document"])
    # Capacity, routes and settings may change between designs. The populations,
    # selection rules and conditions of an experiment must be the same.
    demands = written.get("demands", {})
    if isinstance(demands, dict):
        demands = {
            name: {key: value for key, value in body.items() if key != "rate"}
            if isinstance(body, dict)
            else body
            for name, body in demands.items()
        }
    context = _digest(
        [
            list(model.nodes.addresses),
            list(model.links.addresses),
            list(model.demands.addresses),
            demands,
            written.get("failures", {}),
            written.get("rules", []),
        ]
    )
    timed_context = None
    questions = {}
    table = model.questions
    asked = set(table.addresses)
    demand_scope = table.get_relation("demands")
    for name in run:
        outcome = run[name]
        declaration = _declaration(written.get("questions", {}), name)
        definition = None
        if declaration is not None and name in asked:
            if outcome.type == "loss_over_time" and timed_context is None:
                timed_context = _digest(
                    [
                        model.units.effective_time,
                        written.get("maintenance", {}),
                        written.get("health", {}),
                        written.get("campaigns", {}),
                    ]
                )
            definition = _digest(
                [
                    context,
                    timed_context if outcome.type == "loss_over_time" else None,
                    declaration,
                    None
                    if demand_scope is None
                    else sorted(
                        model.demands.addresses[int(row)]
                        for row in demand_scope.targets_at(table.row(name))
                    ),
                ]
            )
        availability = availability_scope = None
        if outcome.type == "placement" and outcome.status == "answered":
            selected = (
                report.get("failure_study") if name == report.get("placement") else None
            )
            studies = [
                study
                for study in outcome.static_studies
                if study.name is not None
                and (selected is None or study.name == selected)
            ]
            if len(studies) == 1:
                study = studies[0]
                try:
                    curve, *_ = _placement_availability(study.judged_cases, curve=True)
                except _UnavailableReading:
                    pass
                else:
                    assert curve is not None
                    availability = curve_facts({"bac": {"value": {"curve": curve}}})
                    availability_scope = json_value(
                        [study.name, study.state, study.judged_cases[0].weight_kind]
                    )
        questions[name] = {
            "definition": definition,
            "type": outcome.type,
            "status": outcome.status,
            "reason": outcome.reason,
            "readings": answer_readings(outcome),
            "availability": availability,
            "availability_scope": availability_scope,
        }
    return questions


def names(ready: Mapping) -> list[str]:
    """The order questions appear in the checked publications."""
    return list(
        dict.fromkeys(name for row in ready.values() for name in row.question_facts)
    )


def matching_question(
    ready: Mapping, question: str | None, others: Mapping, name: str
) -> bool:
    if question is None:
        return False

    def definitions(rows: Mapping, key: str) -> set[str]:
        return {
            definition
            for row in rows.values()
            if (definition := row.question_facts.get(key, {}).get("definition"))
            is not None
        }

    return bool(definitions(ready, question) & definitions(others, name))


def same_point(
    ready: Mapping, question: str, left: str, others: Mapping, chosen: str, right: str
) -> bool:
    own, other = ready.get(left), others.get(right)
    a = None if own is None else own.question_facts.get(question, {}).get("definition")
    b = (
        None
        if other is None
        else other.question_facts.get(chosen, {}).get("definition")
    )
    return a is not None and a == b


def describe(
    ready: Mapping, question: str | None, variants: list[Object]
) -> list[Object]:
    """Retain the actual row and study of every reading, with no cross-run reduction."""
    if question is None:
        return []
    result = []
    for variant in variants:
        rows = []
        for name in variant["names"]:
            row = ready.get(name)
            facts = {} if row is None else row.question_facts.get(question, {})
            rows.append(
                {
                    "row": name,
                    "readings": facts.get("readings", []),
                    "reason": facts.get("reason"),
                }
            )
        result.append({**variant, "rows": rows})
    return result


def pair_readings(
    own: list[Object],
    other: list[Object],
    ready: Mapping,
    question: str,
    others: Mapping,
    chosen: str,
    keys: Mapping,
    other_keys: Mapping,
) -> list[Object]:
    """Pair only readings of an identical question, typed point and coverage."""
    right = {
        other_keys[row["row"]]: row for variant in other for row in variant["rows"]
    }
    paired = []
    for variant in own:
        for row in variant["rows"]:
            match = right.get(keys[row["row"]])
            if match is None or not same_point(
                ready, question, row["row"], others, chosen, match["row"]
            ):
                continue
            for left in row["readings"]:
                for beside in match["readings"]:
                    facts = (
                        "study",
                        "state",
                        "basis",
                        "complete",
                        "covered",
                        "horizon",
                    )
                    if not left["complete"] or any(
                        left.get(key) != beside.get(key) for key in facts
                    ):
                        continue
                    measured = left["values"].keys() & beside["values"].keys()
                    shared = [
                        key
                        for key in left["values"]
                        if key in measured
                        and left["values"][key] is not None
                        and beside["values"][key] is not None
                        and left["values"][key]["unit"] == beside["values"][key]["unit"]
                    ]
                    if shared:
                        paired.append(
                            {
                                "variant": variant["label"],
                                "row": row["row"],
                                "other_row": match["row"],
                                "own": left,
                                "other": beside,
                                "keys": shared,
                            }
                        )
    return paired
