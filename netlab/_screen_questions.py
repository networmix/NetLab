"""Descriptive readings and the question each published value answers."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Container, Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from heapq import nsmallest
from json import dumps
from typing import TYPE_CHECKING
from urllib.parse import unquote

if TYPE_CHECKING:
    from netlab_model import Model

    from ._screen_data import Object, ScreenReason, ScreenRow
    from ._screen_study import ScreenStudy
    from .results import Outcome, Run


@dataclass(frozen=True, slots=True)
class QuestionScope:
    question: str
    study: str | None

    @classmethod
    def from_view(cls, view: Mapping) -> QuestionScope | None:
        name = view.get("question")
        return None if name is None else cls(name, view.get("study"))

    def view(self) -> Object:
        return {"question": self.question, "study": self.study}


def _descriptive_readings(
    outcome: Outcome, study_names: list[str | None]
) -> list[Object]:
    """Keep the coverage and bounds beside the descriptive numbers Study displays."""
    from ._scale_stop import scale_stop
    from ._screen_data import _reading_reason
    from ._view_summary import _fit, _reported_time, _unbounded_cases, answer_readings
    from .views import json_value

    if outcome.type == "loss_over_time":
        readings = []
        scopes = [{name} for name in study_names] if len(study_names) > 1 else [None]
        for scope in scopes:
            entries = answer_readings(outcome, studies=scope)
            run, _, _ = _reported_time(outcome, scope)
            for reading in entries:
                if reading["basis"] == "most_excused":
                    continue
                if run is not None and (gap := run.convergence.gap) is not None:
                    reading["convergence_gap"] = gap.view()
                no_interval = run is not None and not run.covered[1].amount
                loss_reason = (
                    "no_time"
                    if no_interval
                    else "delivery-not-recorded"
                    if run is not None and run.delivery is None
                    else "not-recorded"
                )
                missing_reason = {
                    "stable_from": "did-not-converge",
                    "worst_loss": loss_reason,
                    "time_with_loss": loss_reason,
                    "lost_volume": "no_time" if no_interval else "not-recorded",
                }
                missing = {
                    key: _reading_reason(missing_reason.get(key, "not-recorded"))
                    for key, value in reading["values"].items()
                    if value is None
                    and (key != "convergence" or "convergence_gap" not in reading)
                }
                if missing:
                    reading["value_states"] = missing
            readings.extend(entries)
        return readings

    readings = answer_readings(outcome)
    if not any(not reading["complete"] or reading.get("note") for reading in readings):
        return readings
    studies = {
        dumps([study.name, json_value(study.state)]): study
        for study in outcome.static_studies
    }
    for reading in readings:
        study = studies[dumps([reading["study"], reading["state"]])]
        if outcome.type == "max_scale":
            if reading["basis"] == "most_excused":
                continue
            case = study.worst_scale_case
            unbounded = _unbounded_cases(study)
            if unbounded:
                reading["unbounded_cases"] = sum(
                    count for _, count in unbounded.values()
                )
            if case is None:
                case, _ = next(iter(unbounded.values()), (None, 0))
            scale = reading["values"]["scale"]
            if scale is not None and _fit(case) == "at_least":
                scale["bound"] = "at_least"
            elif scale is None:
                state = (
                    _reading_reason("scale-unbounded", message=reading["note"])
                    if case is None
                    else _reading_reason(scale_stop(case))
                )
                reading["value_states"] = {"scale": state}
        elif reading["basis"] in {"worst", "most_excused"} and not reading["complete"]:
            cases = [case for case in study.judged_cases if case.weight > 0]
            reading["cases"] = {
                "used": sum(
                    case.failure is None
                    and (outcome.type != "max_flow" or bool(case.pairs))
                    for case in cases
                ),
                "planned": len(cases),
            }
    return readings


def question_facts(
    run: Run, report: Mapping, measured: Object | None
) -> tuple[Object, Object]:
    """Keep question definitions independently of the plan's choice of metrics."""
    from netlab_model import question_dependencies, question_limits

    from ._comparison import curve_facts
    from ._failure_laws import _digest
    from ._planned import _UnavailableDemand
    from ._question_definition import definition, demand_facts
    from ._view_summary import calm_name, limit_text, limit_view
    from .metrics.losses import study_losses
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

    def traffic_share_limits(name: str) -> list[Object]:
        """The limits of the lost share of all traffic, which every case can break."""
        views = [
            limit_view(limit, None, Fraction(100))
            for limit in question_limits(model, name)
            if limit.bound == "max_loss_ratio" and limit.demands is None
        ]
        return [{"value": view["limit"], "text": limit_text(view)} for view in views]

    dependencies = question_dependencies(model)
    link_roster = _digest(
        sorted(model.links.identity(row) for row in range(len(model.links)))
    )

    def comparison(
        outcome: Outcome, study_filter: Container[str | None] | None = None
    ) -> Object:
        effective = (
            definition(
                model,
                outcome,
                inventories,
                dependencies=dependencies,
                studies=study_filter,
            )
            if outcome.status == "answered"
            else None
        )
        facts: Object = {"definition": effective}
        try:
            facts["demand"] = demand_facts(model, outcome, report, studies=study_filter)
        except _UnavailableDemand as error:
            facts.update(demand=None, demand_reason=str(error))
        sampled = [
            (iterations, study.seed)
            for study in (*outcome.static_studies, *outcome.time_studies)
            if (iterations := study.iterations)
            and (study_filter is None or study.name in study_filter)
        ]
        return {
            **facts,
            "sampled": bool(sampled),
            "sample_sizes": sorted({iterations for iterations, _ in sampled}),
            "seeds": sorted({seed for _, seed in sampled if seed is not None}),
        }

    for name in run:
        outcome = run[name]
        studies = (*outcome.static_studies, *outcome.time_studies)
        study_names = list(dict.fromkeys(study.name for study in studies))

        availability_by_study: Object = {}
        subject = limits = None
        kind = outcome.type
        if kind in _STUDY and name == report.get(kind) and outcome.status == "answered":
            measured_studies = (
                outcome.time_studies
                if kind == "loss_over_time"
                else outcome.static_studies
            )
            names = [study.name for study in measured_studies]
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
            named = [
                study for study in outcome.static_studies if study.name is not None
            ]
            counts = Counter(study.name for study in named)
            for study in named:
                name_of_study = study.name
                if (
                    name_of_study is None
                    or counts[name_of_study] != 1
                    or not study.judged_cases
                ):
                    continue
                try:
                    curve, _, area, _ = _placement_availability(
                        study.judged_cases, curve=True
                    )
                except _UnavailableReading:
                    pass
                else:
                    assert curve is not None
                    facts = curve_facts({"bac": {"value": {"curve": curve}}})
                    scope = json_value(
                        [study.name, study.state, study.judged_cases[0].weight_kind]
                    )
                    availability_by_study[name_of_study] = {
                        "curve": facts,
                        "scope": scope,
                    }
                    if "bac" not in report.get("metrics", ()):
                        availability_by_study[name_of_study].update(
                            area=json_value(area),
                            ranks=list(curve._cumulative_counts),
                            thresholds=[
                                json_value(value) for value in curve._rank_thresholds
                            ],
                        )
            if "draw_losses" not in report.get("metrics", ()):
                for study in named:
                    name_of_study = study.name
                    if name_of_study is None or counts[name_of_study] != 1:
                        continue
                    try:
                        losses = study_losses(outcome, study)
                    except _UnavailableReading:
                        continue
                    if losses is None:
                        continue
                    totals = losses.classes[0]
                    target = availability_by_study.setdefault(name_of_study, {})
                    target.update(
                        loss_basis=losses.basis,
                        lost_volume_ratio=json_value(totals.lost_volume_ratio),
                        loss_probability=json_value(totals.loss_probability.share),
                        worst_lost_ratio=json_value(totals.worst_lost_ratio),
                    )
        scoped = len(study_names) > 1
        scale = model.questions.value("scale", model.questions.row(name))
        questions[name] = {
            **comparison(outcome),
            "studies": study_names,
            "comparison_by_study": {
                dumps(study_name): comparison(outcome, {study_name})
                for study_name in study_names
            }
            if scoped
            else {},
            "link_roster": link_roster,
            "type": outcome.type,
            "status": outcome.status,
            "reason": outcome.reason,
            "readings": [
                {**reading, "state_name": calm_name(reading["state"])}
                if reading["state"]
                else reading
                for reading in _descriptive_readings(outcome, study_names)
            ],
            "availability_by_study": availability_by_study,
            "measured_subject": subject,
            "measured_limits": limits,
            "traffic_share_limits": traffic_share_limits(name)
            if kind == "placement"
            else [],
            # The growth question whose answer multiplies the traffic of this one.
            **({"scaled_by": scale} if isinstance(scale, str) else {}),
        }
    if inventories:
        inventories["_selection_names"] = _selection_names(model, inventories)
    return questions, inventories


def names(ready: Mapping) -> list[str]:
    """The order questions appear in the checked publications."""
    return list(
        dict.fromkeys(name for row in ready.values() for name in row.question_facts)
    )


def scope_facts(row: ScreenRow, scope: QuestionScope) -> Object:
    facts = row.question_facts.get(scope.question, {})
    if facts.get("studies") and scope.study not in facts["studies"]:
        return {}
    if scoped := facts.get("comparison_by_study"):
        return {**facts, "demand_reason": None, **scoped[dumps(scope.study)]}
    return facts


def matching_question(
    ready: Mapping,
    scope: QuestionScope | None,
    keys: Mapping,
    others: Mapping,
    chosen: QuestionScope,
    other_keys: Mapping,
    *,
    same_axis: bool,
) -> bool:
    """Prove equality at corresponding coordinates or for two invariant slices."""
    if scope is None or not keys or not other_keys:
        return False

    first = {point: name for name, point in keys.items()}
    second = {point: name for name, point in other_keys.items()}
    if (
        same_axis
        and len(first) == len(keys)
        and len(second) == len(other_keys)
        and first.keys() == second.keys()
    ):
        return all(
            same_question(ready.get(name), scope, others.get(second[point]), chosen)
            for point, name in first.items()
        )

    def invariant(
        rows: Mapping, names: Mapping, selection: QuestionScope
    ) -> ScreenRow | None:
        reference = rows.get(next(iter(names)))
        definition = (
            scope_facts(reference, selection).get("definition") if reference else None
        )
        if definition is not None and all(
            (row := rows.get(name)) is not None
            and scope_facts(row, selection).get("definition") == definition
            for name in names
        ):
            return reference
        return None

    return same_question(
        invariant(ready, keys, scope),
        scope,
        invariant(others, other_keys, chosen),
        chosen,
    )


def same_question(
    own: ScreenRow | None,
    scope: QuestionScope,
    other: ScreenRow | None,
    chosen: QuestionScope,
) -> bool:
    from ._question_definition import same_definition

    if own is None or other is None:
        return False
    a = scope_facts(own, scope).get("definition")
    b = scope_facts(other, chosen).get("definition")
    return (
        a is not None
        and b is not None
        and same_definition(a, b, own.question_inventory, other.question_inventory)
    )


def same_point(
    ready: Mapping,
    scope: QuestionScope,
    left: str,
    others: Mapping,
    chosen: QuestionScope,
    right: str,
) -> bool:
    return scope.study == chosen.study and same_question(
        ready.get(left), scope, others.get(right), chosen
    )


def demand_difference(own: Object, other: Object) -> str | None:
    from ._draws import demand_difference as draw_difference
    from ._traffic import rounding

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
    from ._traffic import rounding, rounding_view

    if own.get("demand") is None or other.get("demand") is None:
        return None
    if demand_difference(own, other):
        return None
    found = rounding(own["demand"]["offer"], other["demand"]["offer"])
    return found and rounding_view(found)


def different_samples(first: Object, second: Object) -> bool:
    return bool(first.get("sampled") or second.get("sampled")) and first.get(
        "link_roster"
    ) != second.get("link_roster")


def failure_difference(first: Object, second: Object) -> list[str]:
    """Describe different failure laws without treating extra equipment as a new law."""
    own, other = first.get("definition"), second.get("definition")
    if own is None or other is None:
        return []
    before, after = (
        own.get("link_failure_units", {}),
        other.get("link_failure_units", {}),
    )
    units = {
        (before[key], after[key])
        for key in before.keys() & after.keys()
        if before[key] != after[key]
    }
    if len(units) == 1:
        return list(next(iter(units)))
    if units or any(
        own["options"].get(key) != other["options"].get(key)
        for key in ("failures", "outages")
    ):
        return ["Failure laws differ"]
    if first.get("link_roster") == second.get("link_roster") and any(
        item["action"] == "fails" for item in selections_added(own, other)
    ):
        return ["Failure selections differ"]
    return []


def selections_added(
    before: Object | None,
    after: Object | None,
    *,
    names: tuple[Object, Object] | None = None,
) -> list[Object]:
    """Count and preview extra selected equipment, including equipment unique to one network."""
    if before is None or after is None:
        return []
    found = []
    own, other = before["selected"], after["selected"]
    for name in sorted(own.keys() | other.keys()):
        old = own.get(name, {}).get("members", {})
        new = other.get(name, {}).get("members", {})
        for index, (side, section, addresses) in enumerate(
            (
                ("own", own.get(name, {}).get("kind"), old.keys() - new.keys()),
                ("other", other.get(name, {}).get("kind"), new.keys() - old.keys()),
            )
        ):
            if addresses:
                action = (
                    "fails"
                    if name.startswith("failure:") or name == "random"
                    else "is selected"
                )
                preview = nsmallest(3, addresses)
                selected = {
                    "side": side,
                    "action": action,
                    "kind": section,
                    "addresses": preview,
                    "count": len(addresses),
                }
                if names is not None:
                    labels = names[index].get(section, {})
                    selected["labels"] = [
                        labels.get(address) or unquote(address) for address in preview
                    ]
                found.append(selected)
    return found


_RECORD_RULES = {
    "record-foreign",
    "record-missing",
    "record-not-published",
    "record-damaged",
    "record-reading",
}
_RUN_RULES = {
    "refused": "run-refused",
    "timeout": "run-timeout",
    "failed": "run-failed",
    "not_answered": "question-unanswered",
}


def _record_issues(
    issues: Sequence[Object], *, fallback: str | None = None
) -> list[Object]:
    from ._screen_data import _reading_reason

    result = []
    for issue in issues:
        rule = issue["rule"] if issue["rule"] in _RECORD_RULES else fallback
        if rule is not None:
            reading = _reading_reason(rule)
            message = issue["message"]
            reading["message"] = (
                message
                if message.startswith(reading["message"].rstrip("."))
                else f"{reading['message']}\n{message}"
            )
            issue = {**issue, "reading": reading}
        result.append(issue)
    return result


def record_issues(study: ScreenStudy, name: str, row: ScreenRow | None) -> list[Object]:
    """Use the published run status or the reason the record could not be read."""
    if row is not None and row.identity is not None:
        return _record_issues(row.issues, fallback=_RUN_RULES.get(row.status))
    if (known := study.unavailable.get(name)) is not None:
        issue = {
            "rule": known["reason"],
            "message": known["message"],
            "places": [],
            "args": known["args"],
        }
        return _record_issues([issue], fallback="record-damaged")
    if row is not None:
        return _record_issues(row.issues, fallback="record-damaged")
    return []


def reading_state(
    study: ScreenStudy,
    name: str,
    row: ScreenRow | None,
    what: str,
    facts: Mapping | None = None,
) -> ScreenReason:
    from ._screen_data import _reading_reason

    for issue in record_issues(study, name, row):
        if "reading" in issue:
            return issue["reading"]
    if row is None:
        return _reading_reason("record-not-published")
    if row.identity is None:
        return _reading_reason("record-damaged", message=row.unread)
    if rule := _RUN_RULES.get(row.status):
        return _reading_reason(rule, message=row.unread)
    facts = facts or {}
    rule = {"refused": "question-refused", "unanswered": "question-unanswered"}.get(
        facts.get("status", ""), "not-recorded"
    )
    return _reading_reason(
        rule,
        message=facts.get("reason")
        or facts.get("demand_reason")
        or missing_reading(study, name, row, what),
    )


def counted_states(states: Iterable[ScreenReason]) -> list[Object]:
    grouped = defaultdict(list)
    for state in states:
        grouped[state["reason"]].append(state)
    return [
        {
            **items[0],
            "count": len(items),
            "message": "\n".join(dict.fromkeys(item["message"] for item in items)),
        }
        for items in grouped.values()
    ]


def point_field(points: Mapping[str, str], row: str) -> Object:
    """The name of a row beside its variant, where the rows of the answer differ."""
    return {"point": points[row]} if points.get(row) else {}


def describe(
    study: ScreenStudy,
    ready: Mapping,
    scope: QuestionScope | None,
    variants: list[Object],
    points: Mapping[str, str],
) -> list[Object]:
    """Retain the actual row and study of every reading, with no cross-run reduction."""
    if scope is None:
        return []
    from .views import _coordinate

    planned = study.report.get("coordinates", {})
    result = []
    for variant in variants:
        rows = []
        for name in variant["names"]:
            row = ready.get(name)
            facts = {} if row is None else scope_facts(row, scope)
            readings = [
                item
                for item in facts.get("readings", [])
                if item["study"] == scope.study
            ]
            reason = facts.get("reason") or facts.get("demand_reason")
            state = None
            if not readings:
                state = reading_state(
                    study, name, row, "reading for this question", facts
                )
                reason = state["message"]
            coordinates = planned.get(name, row.coordinates if row is not None else {})
            rows.append(
                {
                    "row": name,
                    **(
                        {"seed": _coordinate(coordinates["seed"])}
                        if "seed" in coordinates
                        else {}
                    ),
                    **point_field(points, name),
                    "readings": readings,
                    "reason": reason,
                    **({"reading_state": state} if state is not None else {}),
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
    scope: QuestionScope,
    others: Mapping,
    chosen: QuestionScope,
    keys: Mapping,
    other_keys: Mapping,
) -> tuple[list[Object], list[str], list[str]]:
    """Pair only readings of an identical question, typed point and coverage."""
    right = {
        other_keys[row["row"]]: row for variant in other for row in variant["rows"]
    }
    paired = []
    reasons: dict[str, None] = {}
    shared_absences: dict[str, None] = {}
    visited = set()
    missing = "Some points have no matching reading"
    for variant in own:
        for row in variant["rows"]:
            point = keys[row["row"]]
            visited.add(point)
            match = right.get(point)
            if match is None:
                reasons[row["reason"] or missing] = None
                continue
            if not row["readings"] or not match["readings"]:
                gap = row.get("reading_state")
                if gap and gap == match.get("reading_state"):
                    shared_absences[gap["message"]] = None
                    continue
                for item in (row, match):
                    if not item["readings"]:
                        reasons[item["reason"] or missing] = None
                continue
            if not same_point(ready, scope, row["row"], others, chosen, match["row"]):
                reasons["The questions have different definitions at some points"] = (
                    None
                )
                continue
            facts = (
                scope_facts(ready[row["row"]], scope),
                scope_facts(others[match["row"]], chosen),
            )
            if (
                failure_difference(*facts)
                or different_samples(*facts)
                or facts[0].get("seeds") != facts[1].get("seeds")
                or facts[0].get("sample_sizes") != facts[1].get("sample_sizes")
            ):
                reasons["The cases have different identities"] = None
                continue
            if why := demand_difference(*facts):
                reasons[why] = None
            identity = ("study", "state", "basis")
            second_bases = set()
            for left in row["readings"]:
                matched_basis = False
                for index, beside in enumerate(match["readings"]):
                    if any(left.get(key) != beside.get(key) for key in identity):
                        continue
                    matched_basis = True
                    second_bases.add(index)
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
                    first_values = {
                        key
                        for key, value in left["values"].items()
                        if value is not None
                    }
                    second_values = {
                        key
                        for key, value in beside["values"].items()
                        if value is not None
                    }
                    if (first_values ^ second_values) == {"convergence"}:
                        lacking = beside if "convergence" in first_values else left
                        reasons[lacking["convergence_reason"]] = None
                    elif first_values != second_values or not first_values:
                        reasons[missing] = None
                    measured = first_values & second_values
                    shared = [
                        key
                        for key in left["values"]
                        if key in measured
                        and left["values"][key]["unit"] == beside["values"][key]["unit"]
                    ]
                    if any(
                        left["values"][key]["unit"] != beside["values"][key]["unit"]
                        for key in measured
                    ):
                        reasons["Some readings use different units"] = None
                    if shared:
                        paired.append(
                            {
                                "variant": variant["label"],
                                "row": row["row"],
                                "other_row": match["row"],
                                **({"point": row["point"]} if "point" in row else {}),
                                "seed": row.get("seed"),
                                "other_seed": match.get("seed"),
                                "own": left,
                                "other": beside,
                                "keys": shared,
                                "rounding": demand_rounding(*facts),
                            }
                        )
                if not matched_basis:
                    reasons[missing] = None
            if len(second_bases) != len(match["readings"]):
                reasons[missing] = None
    if right.keys() - visited:
        reasons[missing] = None
    return paired, list(reasons), list(shared_absences)


def _selection_names(model: Model, inventory: Object) -> Object:
    """Names of the selectable elements, shared by all questions of a record."""
    from ._link_label import link_label
    from ._place_names import PlaceNames, demand_labels
    from ._screen_groups import distinct_labels
    from .topology import topology

    kinds = inventory.keys() & {"nodes", "physical", "links", "demands"}
    if not kinds:
        return {}
    network = topology(model)
    places = PlaceNames(network)

    def node(address: str) -> str:
        return places.nodes[address].text or address

    names: Object = {}
    if "nodes" in kinds:
        names["nodes"] = {
            address: called.text
            for address, called in places.nodes.items()
            if called.text
        }
    if "physical" in kinds:
        names["physical"] = {
            address: called.text
            for address, called in places.places.items()
            if called.text
        }
    if "links" in kinds:
        links = model.links
        labels = network._link_labels
        a, b = links.column("end_a"), links.column("end_b")
        named = {}
        for row, address in enumerate(links.addresses):
            first, last = a.value_at(row), b.value_at(row)
            said = unquote(address)
            if isinstance(first, str) and isinstance(last, str):
                member = labels.member(address, first, last)
                ends = (node(first), node(last))
                if member is not None:
                    said = link_label(address, ends, member=unquote(member))
                elif labels.parallel(first, last):
                    said = link_label(said, ends, form="object")
            named[links.identity(row)] = said
        names["links"] = distinct_labels(named)
    if "demands" in kinds:
        demands = {
            (key, 0): (item.sources, item.destinations)
            for key, item in network.demands.items()
        }
        additional = demand_labels(demands)
        named = {}
        for (address, part), (sources, destinations) in demands.items():
            if not sources or not destinations:
                named[address] = unquote(address)
                continue
            said = f"{', '.join(map(node, sources))} → {', '.join(map(node, destinations))}"
            if label := additional.get((address, part)):
                said = f"{said} ({unquote(label)})"
            named[address] = said
        names["demands"] = distinct_labels(named)
    return names
