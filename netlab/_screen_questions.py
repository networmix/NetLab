"""Descriptive readings and the question each published value answers."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from typing import TYPE_CHECKING

from ._failure_laws import _digest
from ._planned import _UnavailableDemand
from ._question_definition import definition, demand_facts, same_definition
from ._view_summary import answer_readings

if TYPE_CHECKING:
    from ._screen_data import Object, ScreenRow
    from ._screen_study import ScreenStudy
    from .results import Run


def question_facts(
    run: Run, report: Mapping, measured: Object | None
) -> tuple[Object, Object]:
    """Keep question definitions independently of the plan's choice of metrics."""
    from netlab_model import question_dependencies

    from ._comparison import curve_facts
    from ._view_summary import limit_text, limit_view
    from .metrics.model import (
        _placement_availability,
        _study_index,
        _StudyChoice,
        _UnavailableReading,
    )
    from .study import _STUDY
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
        preferred_availability = None
        by_study: Object = {}
        subject = limits = None
        kind = outcome.type
        if kind in _STUDY and name == report.get(kind) and outcome.status == "answered":
            studies = (
                outcome.time_studies
                if kind == "loss_over_time"
                else outcome.static_studies
            )
            names = [study.name for study in studies]
            try:
                index = _study_index(
                    name,
                    names,
                    report.get(_STUDY[kind]),
                    timed=kind == "loss_over_time",
                )
            except _StudyChoice:
                pass
            else:
                subject = {"study": names[index]}
            measured_loss = (measured or {}).get("draw_losses", {}).get("value") or {}
            if (
                kind == "placement"
                and (losses := measured_loss.get("losses")) is not None
            ):
                limits = []
                for item in losses.limits:
                    limit = limit_view(item.limit, item.unit, losses.delay_percentile)
                    caption = limit_text(limit)
                    if limit["bound"] == "max_loss_ratio" and not limit["demands"]:
                        caption = "limit " + caption.removeprefix("max_loss_ratio ")
                    limits.append({**limit, "text": caption})
        if outcome.type == "placement" and outcome.status == "answered":
            selected = (
                report.get("failure_study") if name == report.get("placement") else None
            )
            studies = [
                study for study in outcome.static_studies if study.name is not None
            ]
            counts = Counter(study.name for study in studies)
            preferred = [
                study for study in studies if selected is None or study.name == selected
            ]
            for study in studies:
                name_of_study = study.name
                if (
                    name_of_study is None
                    or counts[name_of_study] != 1
                    or not study.judged_cases
                ):
                    continue
                try:
                    curve, *_ = _placement_availability(study.judged_cases, curve=True)
                except _UnavailableReading:
                    pass
                else:
                    assert curve is not None
                    facts = curve_facts({"bac": {"value": {"curve": curve}}})
                    scope = json_value(
                        [study.name, study.state, study.judged_cases[0].weight_kind]
                    )
                    by_study[name_of_study] = {"curve": facts, "scope": scope}
                    if len(preferred) == 1 and study is preferred[0]:
                        preferred_availability = name_of_study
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
            "preferred_availability": preferred_availability,
            "availability_by_study": by_study,
            "measured_subject": subject,
            "measured_limits": limits,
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
    if a["rates"] != b["rates"] or a["draws"] != b["draws"]:
        return "The runs offer different demand"
    return None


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
    study: ScreenStudy,
    ready: Mapping,
    question: str | None,
    variants: list[Object],
    *,
    selection: Mapping | None = None,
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
            readings = facts.get("readings", [])
            if selection is not None:
                readings = [
                    item for item in readings if item["study"] == selection.get("study")
                ]
            reason = facts.get("reason") or facts.get("demand_reason")
            if not readings and reason is None:
                reason = missing_reading(study, name, row, "reading for this question")
            rows.append(
                {
                    "row": name,
                    "readings": readings,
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
            if why := demand_difference(
                ready[row["row"]].question_facts[question],
                others[match["row"]].question_facts[chosen],
            ):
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
                            }
                        )
                if not matched_basis:
                    reasons["Some points have no matching reading"] = None
    return paired, list(reasons)
