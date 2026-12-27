"""Descriptive readings and the question each published value answers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from ._draws import demand_difference as draw_difference
from ._failure_laws import _digest
from ._planned import _UnavailableDemand
from ._question_definition import definition, demand_facts, same_definition
from ._traffic import rounding, rounding_view
from ._view_summary import answer_readings

if TYPE_CHECKING:
    from ._screen_data import Object, ScreenRow
    from ._screen_study import ScreenStudy
    from .results import Run


def question_facts(run: Run, report: Mapping) -> tuple[Object, Object]:
    """Keep question definitions independently of the plan's choice of metrics."""
    from netlab_model import question_dependencies

    from ._comparison import curve_facts
    from .metrics.model import _placement_availability, _UnavailableReading
    from .views import json_value

    model = run.model
    if model is None:
        return {}, {}
    questions: Object = {}
    inventories: Object = {}
    dependencies = question_dependencies(model)
    link_roster = _digest(
        sorted(model.links.identity(row) for row in range(len(model.links)))
    )
    for name in run:
        outcome = run[name]
        effective = (
            definition(model, outcome, inventories, dependencies=dependencies)
            if outcome.status == "answered"
            else None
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
            if len(studies) == 1 and studies[0].judged_cases:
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
        demand_reason = None
        try:
            demand = demand_facts(model, outcome, report)
        except _UnavailableDemand as error:
            demand, demand_reason = None, str(error)
        questions[name] = {
            "definition": effective,
            "demand": demand,
            **({"demand_reason": demand_reason} if demand_reason else {}),
            "link_roster": link_roster,
            "sampled": any(
                study.iterations
                for study in (*outcome.static_studies, *outcome.time_studies)
            ),
            "seeds": sorted(
                {
                    study.seed
                    for study in (*outcome.static_studies, *outcome.time_studies)
                    if study.iterations and study.seed is not None
                }
            ),
            "type": outcome.type,
            "status": outcome.status,
            "reason": outcome.reason,
            "readings": answer_readings(outcome),
            "availability": availability,
            "availability_scope": availability_scope,
        }
    return questions, inventories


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

    return any(
        same_question(a, question, b, name)
        for a in ready.values()
        for b in others.values()
    )


def same_question(
    own: ScreenRow | None, question: str, other: ScreenRow | None, chosen: str
) -> bool:
    if own is None or other is None:
        return False
    a = own.question_facts.get(question, {}).get("definition")
    b = other.question_facts.get(chosen, {}).get("definition")
    return (
        a is not None
        and b is not None
        and same_definition(a, b, own.question_inventory, other.question_inventory)
    )


def same_point(
    ready: Mapping, question: str, left: str, others: Mapping, chosen: str, right: str
) -> bool:
    return same_question(ready.get(left), question, others.get(right), chosen)


def demand_difference(own: Object, other: Object) -> str | None:
    if reason := own.get("demand_reason") or other.get("demand_reason"):
        return f"The offered demand is unknown: {reason}"
    a, b = own.get("demand"), other.get("demand")
    if a is None or b is None:
        return None
    if a["ends"] != b["ends"]:
        return "The offered demand has different endpoints"
    offers = a["offer"], b["offer"]
    if offers[0]["key"] == offers[1]["key"] or rounding(*offers):
        if a["draws"] is None or b["draws"] is None:
            same = a["draws"] is b["draws"]
        else:
            drawn = [(one["draws"], len(one["draws"]["key"])) for one in (a, b)]
            same = draw_difference(*drawn) is None
        if same:
            return None
    return "The runs offer different demand"


def demand_rounding(own: Object, other: Object) -> Object | None:
    """How two rows rounded one demand, if they differ in nothing else."""
    if own.get("demand") is None or other.get("demand") is None:
        return None
    if demand_difference(own, other):
        return None
    found = rounding(own["demand"]["offer"], other["demand"]["offer"])
    return found and rounding_view(found)


def different_samples(first: Object, second: Object) -> bool:
    return (first["sampled"] or second["sampled"]) and first["link_roster"] != second[
        "link_roster"
    ]


def selections_added(before: Object, after: Object) -> list[Object]:
    """Name extra selected equipment, including equipment unique to one network."""
    found = []
    for name, old in before["selected"].items():
        new = after["selected"][name]
        for side, addresses in (
            ("own", old["members"].keys() - new["members"].keys()),
            ("other", new["members"].keys() - old["members"].keys()),
        ):
            if addresses:
                action = (
                    "fails"
                    if name.startswith("failure:") or name == "random"
                    else "is selected"
                )
                found.append(
                    {
                        "side": side,
                        "action": action,
                        "addresses": sorted(addresses)[:3],
                        "count": len(addresses),
                    }
                )
    return found


def describe(
    study: ScreenStudy, ready: Mapping, question: str | None, variants: list[Object]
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
            reason = facts.get("reason") or facts.get("demand_reason")
            if not facts.get("readings") and reason is None:
                reason = missing_reading(study, name, row, "reading for this question")
            rows.append(
                {
                    "row": name,
                    "readings": facts.get("readings", []),
                    "reason": reason,
                }
            )
        result.append({**variant, "rows": rows})
    return result


def missing_reading(
    study: ScreenStudy, name: str, row: ScreenRow | None, what: str
) -> str:
    if row is None:
        return (
            study.unavailable.get(name, {}).get("message")
            or "This run has no record yet"
        )
    return row.unread or next(
        (issue["message"] for issue in row.issues), f"The record has no {what}"
    )


def pair_readings(
    own: list[Object],
    other: list[Object],
    ready: Mapping,
    question: str,
    others: Mapping,
    chosen: str,
    keys: Mapping,
    other_keys: Mapping,
) -> tuple[list[Object], list[str]]:
    """Pair only readings of an identical question, typed point and coverage."""
    right = {
        other_keys[row["row"]]: row for variant in other for row in variant["rows"]
    }
    paired = []
    reasons: dict[str, None] = {}
    for variant in own:
        for row in variant["rows"]:
            match = right.get(keys[row["row"]])
            if match is None:
                reasons[row["reason"] or "Some points have no matching reading"] = None
                continue
            if not row["readings"] or not match["readings"]:
                for item in (row, match):
                    if not item["readings"]:
                        reasons[
                            item["reason"] or "Some points have no matching reading"
                        ] = None
                continue
            if not same_point(
                ready, question, row["row"], others, chosen, match["row"]
            ):
                reasons["The questions have different definitions at some points"] = (
                    None
                )
                continue
            facts = (
                ready[row["row"]].question_facts[question],
                others[match["row"]].question_facts[chosen],
            )
            if why := demand_difference(*facts):
                reasons[why] = None
            identity = ("study", "state", "basis")
            for left in row["readings"]:
                matched_basis = False
                for beside in match["readings"]:
                    if any(left.get(key) != beside.get(key) for key in identity):
                        continue
                    matched_basis = True
                    if (
                        not left["complete"]
                        or not beside["complete"]
                        or any(
                            left.get(key) != beside.get(key)
                            for key in ("covered", "horizon")
                        )
                    ):
                        reasons[
                            "The readings cover different cases or times, or coverage is incomplete"
                        ] = None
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
                    if any(
                        left["values"][key] is not None
                        and beside["values"][key] is not None
                        and left["values"][key]["unit"] != beside["values"][key]["unit"]
                        for key in measured
                    ):
                        reasons["Some readings use different units"] = None
                    if shared:
                        paired.append(
                            {
                                "variant": variant["label"],
                                "row": row["row"],
                                "other_row": match["row"],
                                "own": left,
                                "other": beside,
                                "keys": shared,
                                "rounding": demand_rounding(*facts),
                            }
                        )
                if not matched_basis:
                    reasons["Some points have no matching reading"] = None
    return paired, list(reasons)
