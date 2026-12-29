"""The variants of a study side by side, with their curves and what loses traffic."""

from __future__ import annotations

from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import pairwise
from json import dumps, loads
from typing import TYPE_CHECKING, Any

from ._combined import PartReading, ReadingGap, combine_readings
from ._comparison import ScalarReading, _effect, compared_metrics
from ._losses import Participation, WeightedLoss
from ._run_course import NEEDS_RECOVERY
from ._screen_data import (
    Object,
    Observation,
    Reading,
    ScreenRow,
    _reading_reason,
    _stop_reason,
    runs_view,
    time_part,
)
from ._screen_groups import (
    caption,
    cause_address,
    cause_label,
    combinations,
    failed_part,
    failure_label_fields,
    failure_rule_labels,
    object_key,
)
from ._screen_questions import (
    QuestionScope,
    counted_states,
    reading_state,
    record_issues,
    scope_facts,
)
from .metrics.catalog import _level
from .metrics.distributions import common_points, curve_edge, middle_value
from .results import Quantity
from .run_record import STATUSES

if TYPE_CHECKING:
    from ._screen_study import ScreenStudy

_Key = tuple[type, Any]
_Curve = Sequence[Sequence[float]]
_ProfileBar = tuple[tuple[str, ...], Fraction, Fraction, Fraction | None]

_STEPS = 1000
_SOURCES = 20
_DIFFERENT_LIMITS = "The shares were counted against different limits."
_DIFFERENT_QUESTIONS = "The questions have different types."
_DIFFERENT_BASES = "The readings use different probability bases."
_OFFERED_DIFFERS = "Offered traffic differs"
_MOST_SOURCES = 1000


@dataclass(frozen=True, slots=True)
class _Row:
    row: str
    coordinates: Mapping[str, Any]


def _typed(value: Any) -> _Key:
    return type(value), value


def _absent(
    study: ScreenStudy, planned: str, row: ScreenRow | None, name: str
) -> ScalarReading:
    """Why a planned row has no numbers."""
    from ._screen_questions import missing_reading

    return ScalarReading(None, reason=missing_reading(study, planned, row, name))


# The curves


def _delivered(curve: _Curve, cases: float) -> float:
    """What at least this share of the cases delivers. The steps fall in ``cases``."""
    low, high = 0, len(curve) - 1
    while low < high:
        middle = (low + high + 1) // 2
        if curve[middle][1] >= cases:
            low = middle
        else:
            high = middle - 1
    return curve[low][0]


def _ending(curve: _Curve, edge: float) -> list[Sequence[float]]:
    """The steps of a curve up to ``edge``, where it has the value of that level."""
    # The first step is that of all cases, so some step reaches the edge.
    last = max(at for at, step in enumerate(curve) if step[1] >= edge)
    return [[curve[last][0], edge], *curve[last + 1 :]]


def _band(curves: Sequence[_Curve]) -> list[list[float]]:
    """The median of several curves and their range, wherever one of them steps.

    A step ``[cases, low, median, high]`` holds from the step before to ``cases``.
    """
    steps: list[list[float]] = []
    for cases in sorted({share for curve in curves for _, share in curve}):
        found = [_delivered(curve, cases) for curve in curves]
        values = [min(found), float(middle_value(found)), max(found)]
        if steps and steps[-1][1:] == values:
            steps[-1][0] = cases
        else:
            steps.append([cases, *values])
    return steps


def _thin(
    steps: Sequence[list[float]], limit: int, levels: Iterable[float]
) -> tuple[list[list[float]], float]:
    """Leave out small steps, and say how far the curve can now be from its place.

    A jump greater than that stays where it is. So do the values at ``levels``.
    """
    if len(steps) <= limit:
        return list(steps), 0.0
    exact = {
        next((at for at, step in enumerate(steps) if step[0] >= level), len(steps) - 1)
        for level in levels
    }
    error = 3 * (steps[0][3] - steps[-1][1]) / limit
    kept, first = [], steps[0]
    for at, (step, after) in enumerate(pairwise(steps)):
        apart = max(a - b for a, b in zip(first[1:], after[1:], strict=True))
        if at in exact or at + 1 in exact or apart > error:
            kept.append(step)
            first = after
    return [*kept, steps[-1]], error


def _availability(
    groups: Mapping[_Key, Sequence[_Row]],
    points: Mapping[str, Any],
    ready: Mapping[str, ScreenRow],
    levels: Sequence[float],
    limit: int,
) -> list[Object] | None:
    """The curve of each variant over the points that every variant measured.

    It ends at the edge of the drawing with the value that the table has there.
    """
    edge = curve_edge(levels)
    curves = {
        key: {
            points[row.row]: row.row
            for row in rows
            if (found := ready.get(row.row)) is not None
            and found.availability is not None
        }
        for key, rows in groups.items()
    }
    if not any(curves.values()):
        return None
    shared = common_points(curves.values())
    result = []
    for key, found in curves.items():
        used = [row for point, row in found.items() if point in shared]
        series = [
            _ending(curve, edge)
            for row in used
            if (curve := ready[row].availability) is not None
        ]
        steps, error = _thin(_band(series), limit, levels) if series else ([], 0.0)
        result.append(
            {
                "variant": key[1],
                "runs": runs_view(len(used), len(groups[key])),
                "steps": steps,
                "error": error,
                "used_rows": used,
            }
        )
    return result


# What loses traffic


def _traffic_share_limit(
    study: ScreenStudy, question: str, revisions: set[str]
) -> Object | None:
    """The limit of the lost share of all traffic, if these records state the same one."""
    stated = [
        row.question_facts[question]["traffic_share_limits"]
        for row in study.rows
        if row.revision in revisions
    ]
    if any(limits != stated[0] for limits in stated) or len(stated[0]) != 1:
        return None
    return stated[0][0]


def _sources(
    study: ScreenStudy,
    selection: Object,
    rows: Sequence[Observation],
    planned: int,
    limit: int,
) -> Object | None:
    """The loss of one variant by failed elements, over all its cases together.

    An element has the whole loss of each case in which it failed, so the shares
    can add up to more than one. ``alone`` is the part in which nothing else failed.
    The weight without an answer is ``unanswered``, and then the loss is a lower bound.
    """
    from ._screen_study import _group_facts, _jump, _share

    facts = _group_facts(study, list(rows))
    used = set()
    whole, losing, loss = Participation(), Participation(), WeightedLoss()
    # By the kinds of failure, the offered and lost rates and the part without a path.
    profile: dict[_ProfileBar, Fraction] = defaultdict(Fraction)
    labels: dict[_ProfileBar, dict[str, set[str]]] = defaultdict(
        lambda: defaultdict(set)
    )
    rules = {row.revision: row.failure_kind_facts for row in study.rows}
    path = no_failure = unknown = unanswered = Fraction()
    known_cases = missing_cases = 0
    path_known = True
    parts: dict[str, dict[str, Object]] = defaultdict(dict)
    worst: dict[str, tuple[Fraction, Observation]] = {}
    unit = None
    for row in rows:
        reading, offer = row.readings.get("loss"), row.readings.get("offered_rate")
        lost = None if reading is None else reading.value
        offered = None if offer is None else offer.value
        if not row.weight:
            continue
        if reading is None or lost is None or offered is None:
            unanswered += row.weight
            missing_cases += 1
            continue
        known_cases += 1
        unit = reading.unit
        loss.add(row.weight, offered, lost)
        used.add(row.ref.record_revision)
        if not lost:
            continue
        by_path = row.readings.get("path")
        no_path = None if by_path is None else by_path.value
        if no_path is None:
            path_known = False
        else:
            path += row.weight * no_path
        if row.cause_weights is None:
            unknown += row.weight * lost
            profile[(), offered, lost, no_path] += row.weight
            continue
        for indices, _, combination, weight in combinations(row):
            kinds = tuple(sorted({cause["failure"] for cause in combination.values()}))
            bar = (kinds, offered, lost, no_path)
            profile[bar] += weight
            for name, label in failure_rule_labels(
                (row.causes[i] for i in indices), rules.get(row.ref.record_revision, {})
            ).items():
                labels[bar][name].add(label)
            if not combination:
                no_failure += weight * lost
            failed = set()
            for key, cause in combination.items():
                part = failed_part(cause, facts.get(key))
                parts[part].setdefault(key, cause)
                failed.add(part)
                if part not in worst or lost > worst[part][0]:
                    worst[part] = lost, row
            whole.add(failed, weight * lost)
            losing.add(failed, weight)
    total = sum((row.weight for row in rows), Fraction())
    if not loss.offered:
        return (
            {
                **_reading_reason("no-offered-traffic"),
                "rows": [],
                "runs": runs_view(len(used), planned),
            }
            if used and not unanswered
            else None
        )
    all_lost = Fraction(loss.lost)

    def entry(part: str, amount: Fraction | int) -> Object:
        groups = parts[part]
        key, cause = next(iter(groups.items()))
        group, (_, case) = facts.get(key), worst[part]
        named: list[Object] = [
            {"key": "failure_group", "op": "eq", "value": name} for name in groups
        ]
        return {
            "key": key,
            "label": cause_label(cause) if group is None else caption(group),
            "address": cause_address(cause)
            if group is None or len(group["members"]) == 1
            else None,
            "failed_count": 1 if group is None else len(group["members"]),
            "map_refs": list(
                {
                    object_key(member["ref"]): member["ref"]
                    for name in groups
                    for member in facts.get(name, {}).get("members", {}).values()
                    if member["ref"] is not None
                }.values()
            ),
            "share": _share(Fraction(amount), all_lost),
            "alone": _share(Fraction(whole.alone.get(part, 0)), all_lost),
            "cases": _share(Fraction(losing.whole[part]), total),
            "worst": {"value": _lost_share(case), "ref": case.ref.view()},
            "table_query": _jump(
                study.snapshot,
                selection,
                list(rows),
                named if len(named) == 1 else [{"any": named}],
            ),
        }

    ranked = sorted(whole.whole.items(), key=lambda item: (-item[1], item[0]))
    loss_profile = None
    if profile and len(profile) <= 512 and all(not row.ref.timed for row in rows):
        mean = Fraction(loss.offered) / (total - unanswered)
        loss_profile = {
            "answered": _share(total - unanswered, total),
            "unanswered": _share(unanswered, total),
            # Of the traffic of the cases with an answer.
            "total": _share(all_lost, Fraction(loss.offered)),
            "limit": _traffic_share_limit(study, rows[0].ref.question, used),
            "bars": [
                {
                    "kinds": kinds,
                    **failure_label_fields(
                        kinds,
                        {
                            name: " / ".join(sorted(names))
                            for name, names in labels.get(
                                (kinds, offered, lost, no_path), {}
                            ).items()
                        },
                    ),
                    "width": _share(weight, total),
                    "height": _share(lost, offered),
                    "path": None if no_path is None else _share(no_path, offered),
                    "offered": Reading(offered, unit).view(),
                    # How often the loss of this traffic counts in the mean loss.
                    "traffic_ratio": Reading(offered / mean).view(),
                }
                for (kinds, offered, lost, no_path), weight in sorted(
                    profile.items(),
                    key=lambda pair: (pair[0][0], -pair[0][2] / pair[0][1], pair[0][1]),
                )
            ],
        }
    return {
        "runs": runs_view(len(used), planned),
        "offered": Reading(Fraction(loss.offered) / total, unit).view(),
        "lost": Reading(all_lost / total, unit).view(),
        "lost_share": _share(all_lost, Fraction(loss.offered)),
        "unanswered": _share(unanswered, total),
        "case_coverage": {"used": known_cases, "total": known_cases + missing_cases},
        "no_failure": _share(no_failure, all_lost),
        "unknown": _share(unknown, all_lost),
        "path": _share(path, all_lost) if path_known else None,
        "count": len(ranked),
        "rows": [entry(*item) for item in ranked[:limit]],
        "profile": loss_profile,
        "table_query": _jump(study.snapshot, selection, list(rows), []),
    }


_TIME_METRICS = (
    "loss_after",
    "loss_during",
    "loss_simulated",
    "loss_at_end",
    "convergence",
    "loss",
    "peak_loss",
    "time_with_loss",
)


def _timed_failure(entry: Observation) -> bool:
    return (
        entry.ref.timed
        and not entry.healthy
        and bool(entry.weight)
        and entry.basis == "run"
    )


def _timed_source(row: Observation) -> Object:
    return {
        "case_ref": row.ref.view(),
        **({"several_events": True} if row.several_events else {}),
    }


def _time_overview(
    rows: Sequence[Observation],
    planned: int,
    unavailable: Sequence[ReadingGap] = (),
) -> Object:
    """Read maxima with their coverage, and rank the cases by each loss that is known."""
    complete = []
    stopped: Object = {}
    for row in rows:
        stop = row.time_stop
        if stop is None:
            complete.append(row)
        else:
            key = dumps(stop, sort_keys=True)
            group = stopped.setdefault(
                key,
                {
                    **stop,
                    **_stop_reason(stop["reason"]),
                    "count": 0,
                    **_timed_source(row),
                },
            )
            group["count"] += 1

    total = len(complete)
    series = {}
    metrics = {}
    worst = None
    for key in _TIME_METRICS:
        parts = []
        reasons: Counter[str] = Counter()
        for row in rows:
            part, reason = time_part(row, key)
            parts.append(part)
            if reason is not None:
                reasons[reason] += 1
        units = {
            part.value.unit if isinstance(part.value, Quantity) else None
            for part in parts
            if part.value is not None
        }
        if len(units) > 1:
            reasons["mixed-units"] = sum(part.value is not None for part in parts)
            parts = [
                PartReading(None, ReadingGap("not_recorded", "mixed-units"))
                if part.value is not None
                else part
                for part in parts
            ]
        # A missing run can hide any number of failures. It affects the bound,
        # but must not add a failure to the coverage shown next to the value.
        maximum = combine_readings(
            "largest", [*parts, *(PartReading(None, gap) for gap in unavailable)]
        )
        recorded = [
            (part.value.amount if isinstance(part.value, Quantity) else part.value, row)
            for row, part in zip(rows, parts, strict=True)
            if part.gap is None and part.value is not None
        ]
        metrics[key] = {
            **maximum.view(),
            "failure_total": maximum.total - len(unavailable),
            "recorded": maximum.known,
            "positive": sum(value > 0 for value, _ in recorded),
            "reasons": dict(reasons),
            "omissions": [
                {**_reading_reason(reason), "count": count}
                for reason, count in reasons.items()
            ],
        }
        if "routes-not-recorded" in reasons:
            metrics[key]["needs"] = NEEDS_RECOVERY
        if maximum.position is not None:
            metrics[key].update(_timed_source(rows[maximum.position]))
        if key == "loss" and recorded:
            worst = max(recorded, key=lambda one: one[0])[1]
        if key in ("loss_after", "loss_during"):
            ordered = sorted((value for value, _ in recorded), reverse=True)
            # Keep the largest value in each group of adjacent ranks for the plot.
            stride = max(1, (len(ordered) + 511) // 512)
            series[key] = [
                [min(i + stride, len(ordered)) / len(rows), float(ordered[i])]
                for i in range(0, len(ordered), stride)
            ]
    return {
        "failures": total,
        "stopped": list(stopped.values()),
        "metrics": metrics,
        "worst": None
        if worst is None
        else {
            **_timed_source(worst),
            "readings": {
                key: worst.readings.get(
                    key, Reading(None, reason="not-recorded")
                ).view()
                for key in ("peak_loss", "time_with_loss")
            },
        },
        "series": series,
        "runs": runs_view(len({row.ref.record_revision for row in complete}), planned),
    }


def _run_gap(study: ScreenStudy, row: str, record: ScreenRow | None) -> ReadingGap:
    """Why a run of the plan gives no reading at all."""
    unavailable = study.unavailable.get(row) or {}
    reason = unavailable.get("reason")
    if reason == "record-not-published" or study.running and reason is None:
        return ReadingGap("not_run")
    return ReadingGap(
        "not_recorded", unavailable.get("message") or (record and record.unread)
    )


def _excused_part(entry: Observation, key: str) -> PartReading:
    """The traffic that one case or run excuses, or why that is not known."""
    reading = entry.readings.get(key)
    if reading is None or reading.value is None:
        gap = "calculation_failed" if entry.failure else "not_recorded"
        return PartReading(None, entry.time_gap or ReadingGap(gap))
    assert reading.unit is not None
    return PartReading(Quantity(reading.value, reading.unit), entry.time_gap)


def _most_excused(
    study: ScreenStudy,
    groups: Mapping[_Key, Sequence[_Row]],
    addresses: Mapping[_Key, Any],
    ready: Mapping[str, ScreenRow],
    scope: QuestionScope | None,
) -> Object | None:
    """The most traffic that one case of each variant excuses, and that of each run.

    None if no case is known to excuse any. A run without a reading leaves the largest
    value of its variant a lower bound, or unknown if the others excuse nothing.
    """
    if scope is None:
        return None
    from ._screen_study import _key as text_key

    timed = False
    variants = []
    for key, rows in groups.items():
        found: list[tuple[PartReading, Observation | None]] = []
        points = []
        for row in rows:
            record = ready.get(row.row)
            entries = [
                entry
                for entry in (() if record is None else record.observations)
                if entry.ref.question == scope.question
                and entry.study == scope.study
                and entry.weight
                and entry.basis != "control"
            ]
            timed = timed or any(entry.ref.timed for entry in entries)
            own: list[tuple[PartReading, Observation | None]] = [
                (
                    _excused_part(
                        entry, "excused_volume" if entry.ref.timed else "excused"
                    ),
                    entry,
                )
                for entry in entries
            ] or [(PartReading(None, _run_gap(study, row.row, record)), None)]
            found += own
            most = combine_readings("largest", (part for part, _ in own))
            points.append(
                {
                    "row": row.row,
                    "value": most.view()["value"],
                    "included": most.complete,
                }
            )
        units = {
            part.value.unit for part, _ in found if isinstance(part.value, Quantity)
        }
        if len(units) > 1:
            mixed = PartReading(None, ReadingGap("not_recorded", "mixed-units"))
            found = [(mixed, None) for _ in found]
        largest = combine_readings("largest", (part for part, _ in found))
        source = None if largest.position is None else found[largest.position][1]
        variants.append(
            {
                "variant_key": text_key(addresses[key]),
                **largest.view(),
                **({} if source is None else _timed_source(source)),
                "points": points,
                "runs": runs_view(sum(one["included"] for one in points), len(points)),
            }
        )
    if not any(one["value"] and one["value"]["approx"] for one in variants):
        return None
    return {
        "key": "excused_volume" if timed else "excused",
        **scope.view(),
        "variants": variants,
    }


def _lost_share(row: Observation) -> Object:
    lost, offered = row.readings["loss"].value, row.readings["offered_rate"].value
    assert lost is not None and offered is not None
    return Reading(lost / offered if offered else None).view()


# The study


def _planned(
    study: ScreenStudy, selection: Object, axis: str | None
) -> tuple[dict[_Key, list[_Row]], dict[str, tuple[_Key, Any]], dict[_Key, Any]]:
    """The rows of each variant, the variant and the point of each row, and addresses.

    Without an axis a variant is all coordinates but the seed, and its typed text is
    the key.
    """
    from ._screen_study import _key as text_key

    groups: dict[_Key, list[_Row]] = {}
    keys, addresses = {}, {}
    for name, _, coordinates, variant, _ in study.selected_rows(selection, axis):
        plain = isinstance(variant, (str, bool, int, float, type(None)))
        key = _typed(variant if plain else text_key(variant))
        shared = study.shared(coordinates, axis)
        point = tuple((name, _typed(value)) for name, value in sorted(shared.items()))
        groups.setdefault(key, []).append(_Row(name, coordinates))
        keys[name] = key, point
        addresses.setdefault(key, variant)
    return groups, keys, addresses


def _metrics(
    study: ScreenStudy,
    groups: Mapping[_Key, Sequence[_Row]],
    keys: Mapping[str, tuple[_Key, Any]],
    axis: str | None,
    baseline: _Key | None,
) -> list[Object]:
    from ._view_summary import _paired_amount, _value_texts, is_share, metric_view
    from .study import _STUDY, _levels, _scalar_metrics
    from .study import _metric_question as metric_kind
    from .views import _horizon_text, _unit_text

    report = study.report
    if not report.get("metrics"):
        return []
    names = _scalar_metrics(report["metrics"], _levels(report.get("bw_levels", ())))
    ready = {row.row: row for row in study.rows}
    plan = [row for rows in groups.values() for row in rows]
    readings = {
        row.row: {
            name: found.scalars[name]
            if (found := ready.get(row.row)) is not None and name in found.scalars
            else _absent(study, row.row, found, name)
            for name in names
        }
        for row in plan
    }
    places = {place: name for name, place in keys.items()}
    pairs = [
        (places[baseline, point], name)
        for name, (variant, point) in keys.items()
        if baseline is not None and variant != baseline and (baseline, point) in places
    ]
    formal = (
        axis == report.get("axis")
        and baseline is not None
        and baseline == _typed(report.get("baseline"))
        and len(plan) == len(study.expected)
    )
    declared = {}
    for name, claim in report.get("claims", {}).items() if formal else ():
        aimed = claim["metric"], _typed(claim["variant"])
        declared.setdefault(aimed, (name, claim["normalization"]))
    found = compared_metrics(
        plan,
        keys,
        pairs,
        readings,
        names,
        baseline,
        report.get("significance"),
        declared,
        formal=formal,
    )
    by_variant = defaultdict(list)
    for before, after in pairs:
        by_variant[keys[after][0]].append((before, after))
    views = []
    for metric in found:
        name = metric["metric"]
        kind = metric_kind(name)
        question = report.get(kind)
        facts = (
            {}
            if question is None
            else {
                row.row: ready[row.row].question_facts.get(question, {})
                for row in plan
                if row.row in ready and readings[row.row][name].value is not None
            }
        )
        studies = list(
            dict.fromkeys(
                subject["study"]
                for fact in facts.values()
                if (subject := fact.get("measured_subject")) is not None
            )
        )
        if not studies and _STUDY[kind] in report:
            studies = [report[_STUDY[kind]]]
        limits_by_row = (
            {
                row: {
                    dumps(limit, sort_keys=True): limit
                    for limit in fact.get("measured_limits") or ()
                }
                for row, fact in facts.items()
            }
            if name == "draw_losses.violation_rate"
            else {}
        )
        scopes = {frozenset(limits) for limits in limits_by_row.values()}
        view = {
            **metric_view(metric),
            "question": question,
            "question_type": kind,
            "studies": studies,
            "limits": list(next(iter(limits_by_row.values())).values())
            if len(scopes) == 1
            else [],
            "share": is_share(metric["metric"]),
            "axis": axis,
            "units": [_unit_text(unit) for unit in metric["units"]],
            "horizons": [_horizon_text(horizon) for horizon in metric["horizons"]],
        }
        if name == "draw_losses.worst_lost_ratio":
            view["name"] = "Worst loss share"
            view["explanation"] = (
                "The greatest share of its offered traffic that one case or draw loses."
            )
        elif name.startswith("draw_losses.satisfied_at_"):
            cases = {readings[row.row][name].basis for row in plan} - {None} == {
                "cases"
            }
            population = "cases" if cases else "draws"
            level = _level(name)
            view["name"] = f"Delivery in {level}% of {population}"
            view["explanation"] = (
                f"At least {level}% of {population} deliver this share of their own offered traffic or more. "
                f"{population.capitalize()} that offer nothing do not count."
            )
        points = [point for item in view["variants"] for point in item["points"]]
        known = [point for point in points if point["value"] is not None]
        amounts = [_amount(point["value"]) for point in known]
        texts = _value_texts(view["metric"], amounts)
        for point, text in zip(known, texts, strict=True):
            point["text"] = text
        if view["metric"] == "alpha_star":
            _write_scales(view["variants"], known, ready.values())
        for point in points:
            if point["row"] in limits_by_row:
                point["limits"] = list(limits_by_row[point["row"]].values())
            if not point["included"] and not point.get("reason"):
                reading = _reading_reason("unpaired", scope="comparison")
                point.update(state=reading["state"], reason=reading["message"])
        by_row = {
            row.row: readings[row.row][view["metric"]].paired(row) for row in plan
        }
        for item, original in zip(view["variants"], metric["variants"], strict=True):
            used = sum(point["included"] for point in item["points"])
            item["runs"] = runs_view(used, item["planned"])
            effect = item.get("effect")
            pairs_of_variant = by_variant[_typed(original["variant"])]
            if limits_by_row:
                item["limits"] = list(
                    {
                        key: limit
                        for point in item["points"]
                        if point["included"] or not used
                        for key, limit in limits_by_row.get(point["row"], {}).items()
                    }.values()
                )
                if effect is not None and any(
                    before in limits_by_row
                    and after in limits_by_row
                    and limits_by_row[before].keys() != limits_by_row[after].keys()
                    for before, after in pairs_of_variant
                ):
                    item.pop("effect")
                    item["comparison_reason"] = _DIFFERENT_LIMITS
                    continue
            if effect is not None and effect["normalization"] == "difference":
                ratio = _effect(
                    view["metric"],
                    pairs_of_variant,
                    by_row,
                    "ratio",
                    None,
                    declared=False,
                )
                estimate = (
                    ratio["exact_estimate"]
                    if ratio["exact_estimate"] is not None
                    else ratio["estimate"]
                )
                item["baseline_ratio"] = (
                    None if estimate is None else _paired_amount(estimate, None)
                )
                item["baseline_ratio_pairs"] = ratio["pairs"]
                if "zero_pairs" in ratio:
                    item["baseline_ratio_zeros"] = ratio["zero_pairs"]
            if effect is not None and effect["estimate"] is not None:
                interval = effect["interval"]
                effect.update(
                    _effect_text(
                        view["metric"],
                        effect["normalization"],
                        _amount(effect["estimate"]),
                        None if interval is None else [_amount(a) for a in interval],
                    )
                )
        views.append(view)
    return views


def _write_scales(
    variants: Sequence[Object], points: Sequence[Object], rows: Iterable[ScreenRow]
) -> None:
    """Write healthy scales so that none reads as the next probe of its search."""
    from ._view_summary import scale_quantity

    digits = max(
        (
            entry.readings["scale"].digits or 0
            for row in rows
            for entry in row.observations
            if entry.healthy and "scale" in entry.readings
        ),
        default=0,
    )
    if not digits:
        return
    for point in points:
        point["text"] = scale_quantity(Fraction(_amount(point["value"])), digits)[
            "text"
        ]
    for item in variants:
        if item["median"] is not None and not item["median"].get("status"):
            item["median"] = scale_quantity(Fraction(_amount(item["median"])), digits)
            item["text"] = item["median"]["text"]


def _amount(value: Mapping[str, Any]) -> Fraction | float:
    from netlab_model import read_fraction

    return read_fraction(value["exact"]) if "exact" in value else value["approx"]


def _effect_text(
    metric: str,
    normalization: str,
    estimate: Fraction | float,
    interval: Sequence[Fraction | float] | None = None,
) -> Object:
    """Write an effect as a factor, or as a difference in points of a share.

    ``direction`` is the sign of an effect whose interval leaves out no effect.
    """
    from ._view_summary import _effect_texts, _rounded, is_share

    ratio = normalization != "difference"
    points = not ratio and is_share(metric)
    values = [estimate, *(interval or ())]
    if points:
        values = [100 * value for value in values]
    center = int(ratio)
    direction = None
    if interval is not None:
        above, below = min(values[1:]) > center, max(values[1:]) < center
        direction = 1 if above else -1 if below else 0
    if points and interval is None and 0 < abs(values[0]) < 0.005:
        shown, ends = _rounded(Fraction(values[0]), 2), []
    else:
        shown, *ends = _effect_texts(values, center, direction)
    unit = " pp" if points else ""
    sign = "×" if ratio else "+" if shown[0] not in "-<>" and values[0] else ""
    return {
        "text": f"{sign}{shown}{unit}",
        "interval_text": f"{' to '.join(ends)}{unit}" if ends else None,
        "direction": direction,
    }


# Another run


def _beside(
    metrics: Sequence[Object],
    others: Sequence[Object],
    pairs: Any,
    compare: Any,
    selected: set,
) -> tuple[list[Object], list[str]]:
    """Each metric of another run beside this one, with the difference if it has one.

    Each median describes its own runs. A difference of medians has no paired interval.
    """
    from .metrics.catalog import metric as metric_facts
    from .metrics.paired import paired_effect

    found = {other["metric"]: other for other in others}
    result = []
    differences = []
    for metric in metrics:
        name = metric["metric"]
        if (other := found.get(name)) is None:
            reason = "The other run has no such metric"
            result.append({"metric": name, "reason": reason})
            differences.append(reason)
            continue
        cells = {_cell_key(cell["variant"]): cell for cell in other["variants"]}
        shown = []
        for cell in metric["variants"]:
            match = cells.get(pairs.get(_cell_key(cell["variant"])))
            if match is None:
                reason = other.get("reason", "The other run has no such variant")
                shown.append({"variant": cell["variant"], "reason": reason})
                differences.append(reason)
                continue
            entry = {
                "variant": cell["variant"],
                "shown": _cell_key(match["variant"]) in selected,
                "other": match["variant"],
                "median": match["median"],
                "text": match["text"],
                "runs": match["runs"],
            }
            own_gap = _median_gap(cell, "This run")
            other_gap = _median_gap(match, "The other run")
            incompatible = _incomparable(metric, other)
            shared_gap = (
                bool(own_gap and other_gap)
                and not incompatible
                and (cell["median"] or {}).get("status")
                == (match["median"] or {}).get("status")
                and _point_counts(cell) == _point_counts(match)
            )
            reasons = own_gap or other_gap or incompatible
            compared, offers, roundings = compare(name, cell, match)
            if offers:
                entry["offered"] = offers
            if roundings:
                entry["roundings"] = roundings
            entry["beside"] = not reasons and compared in (None, _OFFERED_DIFFERS)
            if compared:
                reasons.append(compared)
            entry["comparable"] = not reasons
            if not reasons:
                normalization = metric_facts(name).normalization
                before, after = _amount(match["median"]), _amount(cell["median"])
                effect, unusable = paired_effect(
                    after,
                    before,
                    normalization,
                    design_label="this run",
                    baseline_label="the other run",
                )
                if effect is not None:
                    change = (
                        after - before
                        if normalization == "difference"
                        else after / before
                    )
                    entry["difference"] = {
                        "normalization": normalization,
                        "estimate": {"approx": float(change)},
                        **_effect_text(name, normalization, change),
                    }
                elif before != after:
                    entry["comparable"] = False
                    reasons = [item.message for item in unusable]
            if reasons:
                entry["reason"] = " / ".join(reasons)
                entry["reasons"] = reasons
                if entry["shown"]:
                    if not shared_gap:
                        differences.extend(reasons)
                    elif compared:
                        differences.append(compared)
            shown.append(entry)
        result.append(
            {
                "metric": name,
                "label": other["label"],
                "units": other["units"],
                "variants": shown,
            }
        )
    return result, differences


def _cell_key(value: Mapping[str, Any]) -> tuple[str, Any]:
    return value["type"], value["value"]


def _network_rows(
    keys: Mapping, other_keys: Mapping, variants: Mapping, selected: set
) -> Iterable[tuple[str, str]]:
    """Cover both populations in each comparison without pairing cases."""

    def by_variant(addresses: Mapping) -> dict:
        from .views import _coordinate

        found = defaultdict(list)
        for name, ((_, value), point) in addresses.items():
            found[_cell_key(_coordinate(value))].append((point, name))
        return found

    own, other = by_variant(keys), by_variant(other_keys)
    for variant, reference in variants.items():
        if reference not in selected:
            continue
        first, second = own[variant], other[reference]
        own_points, their_points = dict(first), dict(second)
        for point, name in first:
            yield name, their_points.get(point, second[0][1])
        for point, name in second:
            if own_points.get(point) is None or their_points[point] != name:
                yield own_points.get(point, first[0][1]), name


def _median_gap(cell: Object, name: str) -> list[str]:
    median = cell["median"]
    if median is not None and not median.get("status"):
        return []
    missing = dict.fromkeys(
        point["reason"]
        for point in cell["points"]
        if point["value"] is None and point.get("reason")
    )
    return list(missing) or [f"{name} has no finite median"]


def _point_counts(cell: Object) -> Counter[Fraction | float | str | None]:
    """Count even points excluded from the median by another variant."""
    return Counter(
        _amount(value) if (value := point["value"]) is not None else point.get("reason")
        for point in cell["points"]
    )


def _incomparable(metric: Object, other: Object) -> list[str]:
    """Why the measurements of two metrics cannot be compared."""
    if metric["units"] != other["units"]:
        units = " and ".join(
            " or ".join(view["units"]) or "no unit" for view in (metric, other)
        )
        return [f"Different units: {units}"]
    if metric["horizons"] != other["horizons"]:
        horizons = " and ".join(
            " or ".join(view["horizons"]) or "none" for view in (metric, other)
        )
        return [f"Different horizons: {horizons}"]
    return []


def _question_variants(
    study: ScreenStudy,
    groups: Mapping[_Key, Sequence[_Row]],
    axis: str | None,
) -> list[Object]:
    from ._screen_study import _key, screen_variant
    from .views import _coordinate

    names = study.variant_names(axis)
    result = []
    for key, rows in groups.items():
        first = rows[0]
        address = screen_variant(first.row, first.coordinates, axis)
        result.append(
            {
                "variant": _coordinate(key[1]),
                "label": names[_key(address)],
                "names": [row.row for row in rows],
            }
        )
    return result


def _curve_fact(row: ScreenRow, scope: QuestionScope) -> Object:
    return scope_facts(row, scope).get("availability_by_study", {}).get(scope.study, {})


def _placement_reference(
    study: ScreenStudy,
    scope: QuestionScope,
    metrics: Sequence[Object],
    levels: Sequence[float],
) -> ScreenStudy:
    """Read shared placement metrics from a checked answer without a metrics report."""
    from .metrics.bandwidth import survival_rank
    from .study import _levels

    names = {metric["metric"] for metric in metrics}
    probabilities = _levels(levels)
    report = {
        **study.report,
        "placement": scope.question,
        "failure_study": scope.study,
        "metrics": ["bac", "draw_losses"],
        "bw_levels": levels,
    }

    def reading(value: Any, basis: str | None = None) -> ScalarReading:
        return ScalarReading(
            _amount(value) if isinstance(value, Mapping) else value, basis=basis
        )

    def measured(row: ScreenRow) -> ScreenRow:
        facts = _curve_fact(row, scope)
        scalars = {}
        if facts.get("area") is not None:
            scalars["bac.area"] = reading(facts["area"])
            ranks = facts["ranks"]
            for name, probability in probabilities.items():
                index = bisect_left(ranks, survival_rank(ranks[-1], probability) + 1)
                scalars[f"bac.{name}"] = reading(facts["thresholds"][index])
        for key in ("lost_volume_ratio", "loss_probability", "worst_lost_ratio"):
            if facts.get(key) is not None:
                scalars[f"draw_losses.{key}"] = reading(facts[key], facts["loss_basis"])
        return replace(
            row,
            scalars={name: value for name, value in scalars.items() if name in names},
        )

    return replace(study, report=report, rows=tuple(map(measured, study.rows)))


def _question_curves(
    scope: QuestionScope | None,
    groups: Mapping,
    keys: Mapping,
    ready: Mapping,
    levels: Sequence[float],
    steps: int,
) -> list[Object]:
    from .views import _coordinate

    if scope is None:
        return []

    found = {name: _curve_fact(row, scope).get("curve") for name, row in ready.items()}
    # The curve reducer already compares the same measured points of each variant.
    curves = _availability(
        groups,
        {name: point for name, (_, point) in keys.items()},
        {
            name: replace(ready[name], availability=value)
            for name, value in found.items()
            if value is not None
        },
        levels,
        steps,
    )
    return [
        {**curve, "variant": _coordinate(curve["variant"])} for curve in curves or ()
    ]


def _measured_for(metric: Object, scope: QuestionScope | None) -> bool:
    return (
        scope is not None
        and metric["question"] == scope.question
        and (not metric["studies"] or metric["studies"] == [scope.study])
    )


def _answered_scopes(tabs: Sequence[Object]) -> list[QuestionScope]:
    return [
        QuestionScope(tab["question"], tab["study"])
        for tab in tabs
        if tab["status"] == "answered"
    ]


def _price_ratios(price: Object, keys: Mapping, base: _Key | None) -> None:
    """Use the same typed points for the cost and power ratios as for other metrics."""
    from netlab_model import read_fraction

    from ._screen_study import _key

    if base is None:
        return
    amounts = {
        keys[run["row"]]: (
            _key(run["variant"]),
            read_fraction(run["total"]["exact"]),
            run["total"]["unit"],
        )
        for run in price["runs"]
        if run["total"].get("exact") is not None
    }
    ratios: dict[str, list[Fraction]] = defaultdict(list)
    for (variant, point), (key, amount, unit) in amounts.items():
        before = amounts.get((base, point))
        if variant != base and before and before[1] and unit == before[2]:
            ratios[key].append(amount / before[1])
    for variant in price["variants"]:
        if matched := ratios[variant["variant_key"]]:
            variant["baseline_ratio"] = Reading(
                sum(matched, Fraction(0)) / len(matched)
            ).view()


def _other_run(
    study: ScreenStudy,
    other: ScreenStudy,
    metrics: Sequence[Object],
    current: Object,
    groups: Mapping,
    keys: Mapping,
    axis: str | None,
    steps: int,
    requested: QuestionScope | None,
    question_name: str | None,
    variant: str | None,
    seed_keys: Sequence[str],
    network_changes: Callable[[str, str], Object | None] | None,
) -> Object:
    """Read both plans independently and name the points where their answers match."""
    from ._screen_questions import (
        demand_difference,
        demand_rounding,
        describe,
        different_samples,
        failure_difference,
        matching_question,
        pair_readings,
        point_field,
        selections_added,
    )
    from ._screen_study import screen_title
    from .study import _STUDY
    from .views import _coordinate

    other_axis = other.axis(None)
    selection = {"seed_keys": seed_keys}
    theirs, other_keys, _ = _planned(other, selection, other_axis)
    ready = {row.row: row for row in study.rows}
    others = {row.row: row for row in other.rows}
    report = other.report
    scope = QuestionScope.from_view(current)
    own_variants = _question_variants(study, groups, axis)
    all_variants = _question_variants(other, theirs, other_axis)
    same_axis = axis == other_axis
    wanted = _read_variant(variant) if variant else None
    if variant is None and not same_axis and "baseline" in report:
        base = _coordinate(report["baseline"])
        if any(_cell_key(item["variant"]) == _cell_key(base) for item in all_variants):
            wanted = base
    their_variants = [
        item
        for item in all_variants
        if wanted is None or _cell_key(item["variant"]) == _cell_key(wanted)
    ]
    chosen_keys = {
        name: other_keys[name] for item in their_variants for name in item["names"]
    }
    planned = next(
        (
            QuestionScope(name, report.get(_STUDY[kind]))
            for kind in ("placement", "loss_over_time", "max_scale")
            if (name := report.get(kind)) is not None
        ),
        None,
    )
    tabs, _ = _study_questions(other, selection, other_axis)
    choices = _answered_scopes(tabs)
    no_answers = bool(other.expected) and not any(
        facts["status"] == "answered"
        for row in others.values()
        for facts in row.question_facts.values()
    )
    if not choices and no_answers:
        choices = [
            candidate
            for tab in tabs
            if (candidate := QuestionScope.from_view(tab)) is not None
        ]
        if not choices and (pending := scope or planned) is not None:
            choices = [pending]
    preferred = (
        planned
        if planned in choices
        else next(
            (
                candidate
                for candidate in choices
                if planned and candidate.question == planned.question
            ),
            None,
        )
    )
    matching = [
        candidate
        for candidate in choices
        if matching_question(
            ready, scope, keys, others, candidate, chosen_keys, same_axis=same_axis
        )
    ]
    if requested is not None:
        chosen = requested if requested in choices else None
    elif question_name is not None:
        chosen = next(
            (
                candidate
                for candidate in (scope, preferred, *choices)
                if candidate is not None
                and candidate in choices
                and candidate.question == question_name
            ),
            None,
        )
    else:
        chosen = next(
            (candidate for candidate in (scope, preferred) if candidate in matching),
            matching[0] if len(matching) == 1 else None,
        )
        if chosen is None and no_answers and choices:
            chosen = next(
                (candidate for candidate in (scope, preferred) if candidate in choices),
                choices[0],
            )

    def question_type(rows: Mapping, candidate: QuestionScope | None) -> str | None:
        if candidate is None:
            return None
        kinds = {scope_facts(row, candidate).get("type") for row in rows.values()}
        kinds.discard(None)
        return next(iter(kinds)) if len(kinds) == 1 else None

    own_type = question_type(ready, scope)
    their_types = {candidate: question_type(others, candidate) for candidate in choices}
    if requested is None and question_name is None and chosen is None and own_type:
        typed = [
            candidate for candidate in choices if their_types[candidate] == own_type
        ]
        named = [
            candidate
            for candidate in typed
            if scope and scope.question == candidate.question
        ]
        if len(named) == 1:
            chosen = named[0]
        elif len(typed) == 1:
            chosen = typed[0]
    if (
        chosen is None
        and requested is None
        and question_name is None
        and len(choices) == 1
    ):
        chosen = choices[0]
    their_type = their_types.get(chosen) if chosen is not None else None
    compatible = bool(own_type) and own_type == their_type
    scope_reason = (
        _DIFFERENT_QUESTIONS if own_type and their_type and not compatible else None
    )
    selected = {_cell_key(item["variant"]) for item in their_variants}
    their_addresses = {_cell_key(item["variant"]) for item in all_variants}
    pairs = {
        key: key
        for _, value in groups
        if same_axis and (key := _cell_key(_coordinate(value))) in their_addresses
    }
    metric_pairs = pairs
    if len(selected) == 1 and (
        len(all_variants) == 1 or not selected.intersection(pairs)
    ):
        reference = next(iter(selected))
        metric_pairs = {_cell_key(_coordinate(value)): reference for _, value in groups}
    levels = report.get("bw_levels", ())
    reference_study = other
    derived = False
    if (
        chosen is not None
        and not report.get("metrics")
        and compatible
        and own_type == "placement"
    ):
        derived = True
        levels = study.report.get("bw_levels", ())
        reference_study = _placement_reference(other, chosen, metrics, levels)
    other_metrics = [
        metric
        for metric in _metrics(reference_study, theirs, other_keys, other_axis, None)
        if _measured_for(metric, chosen)
        and (
            not derived
            or any(cell["median"] is not None for cell in metric["variants"])
        )
    ]
    reference_readings = {row.row: row for row in reference_study.rows}
    declared_here = bool(other_metrics)

    def compare(
        metric: str, left: Object, right: Object
    ) -> tuple[str | None, list[Object], list[Object]]:
        if scope is None or chosen is None:
            return "The recorded question is unavailable", [], []
        own_points, their_points = (
            {
                addresses[point["row"]][1]: point["row"]
                for point in cell["points"]
                if point["included"]
            }
            for addresses, cell in ((keys, left), (other_keys, right))
        )
        own_rows, their_rows = tuple(own_points.values()), tuple(their_points.values())
        if not own_rows or not their_rows:
            return None, [], []
        if metric == "draw_losses.violation_rate":
            first, second = (
                {
                    dumps(
                        scope_facts(rows[name], question).get("measured_limits"),
                        sort_keys=True,
                    )
                    for name in names
                }
                for rows, names, question in (
                    (ready, own_rows, scope),
                    (others, their_rows, chosen),
                )
            )
            if len(first) != 1 or first != second:
                return _DIFFERENT_LIMITS, [], []
        if metric in {
            "draw_losses.loss_probability",
            "draw_losses.violation_rate",
        } or metric.startswith("draw_losses.satisfied_at_"):
            first, second = (
                {rows[name].scalars[metric].basis for name in names}
                for rows, names in ((ready, own_rows), (reference_readings, their_rows))
            )
            if len(first) != 1 or first != second:
                return _DIFFERENT_BASES, [], []
        if metric.endswith("_per_reliable_delivery") and study.report.get(
            "reliable_bw_level"
        ) != report.get("reliable_bw_level"):
            return "The readings use different reliable bandwidth levels.", [], []
        # Matched coordinates locate offered traffic, not paired estimates. Where
        # coordinates differ, accept additional rows only at a common fixed offer.
        row_pairs = [
            (own_points[point], their_points[point])
            for point in own_points
            if point in their_points
        ]
        if own_points.keys() != their_points.keys():
            row_pairs.extend((name, their_rows[0]) for name in own_rows)
            row_pairs.extend((own_rows[0], name) for name in their_rows)
        offers: list[Object] = []
        roundings: list[Object] = []
        unknown_offer = None
        different_offer = False
        for name, their_name in dict.fromkeys(row_pairs):
            first, second = (
                scope_facts(ready[name], scope),
                scope_facts(others[their_name], chosen),
            )
            reason = demand_difference(first, second)
            rows = {"row": name, "other_row": their_name}
            if found := demand_rounding(first, second):
                roundings.append(rows | found)
            if first.get("demand_reason") or second.get("demand_reason"):
                unknown_offer = unknown_offer or reason
            elif reason:
                different_offer = True
                own_demand, their_demand = first.get("demand"), second.get("demand")
                if own_demand is not None and their_demand is not None:
                    offers.append(
                        rows
                        | {"own": own_demand["total"], "other": their_demand["total"]}
                    )
        depends_on_offered = metric.startswith(
            ("draw_losses.", "time_metrics.")
        ) or metric in {"alpha_star", "delivered"}
        reason = (
            (_OFFERED_DIFFERS if different_offer else unknown_offer)
            if depends_on_offered
            else None
        )
        return reason, offers, roundings

    own = current["descriptions"] or describe(
        study, ready, scope, own_variants, current["row_points"]
    )
    own_selected = [item for item in own if _cell_key(item["variant"]) in selected]
    their_points = other.point_names({}, other_axis)
    descriptions = describe(other, others, chosen, their_variants, their_points)
    declared_pair = current["declared"] and declared_here
    timed = current["timed"]
    paired, reading_differences, shared_absences = (
        pair_readings(
            own_selected,
            [item for item in descriptions if _cell_key(item["variant"]) in pairs],
            ready,
            scope,
            others,
            chosen,
            keys,
            other_keys,
        )
        if scope is not None
        and chosen is not None
        and scope_reason is None
        and same_axis
        and (not declared_pair or timed)
        else ([], [], [])
    )
    timed_series = []
    references = defaultdict(list)
    for address, reference in metric_pairs.items():
        references[reference].append(address)
    if chosen is not None and compatible and timed:
        for item in their_variants:
            address = _cell_key(item["variant"])
            observations = [
                entry
                for name in item["names"]
                if name in others
                for entry in others[name].observations
                if entry.ref.timed
                and entry.basis == "run"
                and entry.weight
                and entry.ref.question == chosen.question
                and entry.study == chosen.study
            ]
            if observations and address in references:
                overview = _time_overview(observations, len(item["names"]))
                timed_series.append(
                    {
                        "variant": item["variant"],
                        "own_variants": [
                            {"type": kind, "value": value}
                            for kind, value in references[address]
                        ],
                        "rows": [
                            {
                                "revision": others[name].revision,
                                **point_field(their_points, name),
                            }
                            for name in item["names"]
                            if name in others
                        ],
                        "series": overview["series"],
                        "convergence": overview["metrics"]["convergence"],
                        "lost_volume": overview["metrics"]["loss"]
                        if address in selected
                        else None,
                        "phases": {
                            key: overview["metrics"][key]
                            for key in (
                                "loss_during",
                                "loss_after",
                                "loss_simulated",
                                "loss_at_end",
                            )
                        },
                    }
                )
    # Beside the curves of this run a curve ends where they do, and alone at its own level.
    own_levels, their_levels = tuple(study.report.get("bw_levels", ())), tuple(levels)
    curves = {
        each: _question_curves(chosen, theirs, other_keys, others, each, steps)
        for each in {own_levels, their_levels}
    }
    own_curves = {
        _cell_key(item["variant"]): item
        for item in current["availability"] or ()
        if item["steps"]
    }
    overlaid, separate = [], []
    for line, alone in zip(curves[own_levels], curves[their_levels], strict=True):
        address = _cell_key(line["variant"])
        if address not in selected:
            continue
        counterpart = next(
            (key for key in references[address] if key in own_curves), None
        )
        if compatible and counterpart is not None:
            overlaid.append(
                {
                    **line,
                    "other_variant": line["variant"],
                    "variant": own_curves[counterpart]["variant"],
                    "own_variants": [
                        {"type": kind, "value": value}
                        for kind, value in references[address]
                    ],
                    "label": next(
                        item["label"]
                        for item in their_variants
                        if _cell_key(item["variant"]) == address
                    ),
                }
            )
        else:
            separate.append(alone)
    differences: dict[str, Object] = {}
    compared: dict[tuple[str, str], Object | None] = {}
    network_status = {"pairs": 0, "pending": 0, "unavailable": 0, "missing": 0}
    offered_differs = False

    def add_difference(entry: Object, left: str, right: str) -> None:
        grouped = differences.setdefault(
            dumps(entry, sort_keys=True), {**entry, "own": [], "other": []}
        )
        grouped["own"].append(left)
        grouped["other"].append(right)

    if scope is not None and chosen is not None:
        row_pairs = _network_rows(keys, other_keys, metric_pairs, selected)
        for name, other_name in dict.fromkeys(row_pairs):
            before, after = ready.get(name), others.get(other_name)
            if (
                study.unavailable.get(name, {}).get("reason") == "record-reading"
                or other.unavailable.get(other_name, {}).get("reason")
                == "record-reading"
            ):
                network_status["pairs"] += 1
                network_status["pending"] += 1
                continue
            if (
                before is None
                or after is None
                or before.model_digest is None
                or after.model_digest is None
            ):
                missing = {
                    side: reading_state(screen, row_name, row, "network model")
                    for side, screen, row_name, row in (
                        ("own", study, name, before),
                        ("other", other, other_name, after),
                    )
                    if row is None or row.model_digest is None
                }
                network_status["pairs"] += 1
                network_status["missing"] += 1
                add_difference(
                    {
                        "network": {"missing": missing},
                        "selection": [],
                        "different_samples": False,
                        "different_seeds": [],
                    },
                    name,
                    other_name,
                )
                continue
            pair = before.model_digest, after.model_digest
            network_status["pairs"] += 1
            if pair not in compared:
                compared[pair] = (
                    network_changes(*pair)
                    if network_changes is not None and pair[0] != pair[1]
                    else {}
                )
            network = compared[pair]
            if network is None:
                network_status["pending"] += 1
            elif "unavailable" in network:
                network_status["unavailable"] += 1
                network = {
                    **network,
                    "reading": _reading_reason(
                        "network-unavailable",
                        scope="comparison",
                        message=network["unavailable"],
                    ),
                }
            first, second = (
                scope_facts(before, scope),
                scope_facts(after, chosen),
            )
            different_offer = not (
                first.get("demand_reason") or second.get("demand_reason")
            ) and bool(demand_difference(first, second))
            offered_differs |= different_offer
            entry = {
                "network": network or {},
                "model_changed": network_changes is None and pair[0] != pair[1],
                "offered_differs": different_offer,
                "failures": failure_difference(first, second),
                "different_samples": different_samples(first, second),
                "sample_sizes": [
                    first.get("sample_sizes", []),
                    second.get("sample_sizes", []),
                ]
                if first.get("sample_sizes", []) != second.get("sample_sizes", [])
                else [],
                "different_seeds": [first.get("seeds", []), second.get("seeds", [])]
                if first.get("seeds") != second.get("seeds")
                else [],
                "selection": selections_added(
                    first.get("definition"),
                    second.get("definition"),
                    names=(
                        before.question_inventory.get("_selection_names", {}),
                        after.question_inventory.get("_selection_names", {}),
                    ),
                ),
            }
            if (
                entry["network"].get("total")
                or "unavailable" in entry["network"]
                or any(
                    entry[field]
                    for field in (
                        "failures",
                        "selection",
                        "different_samples",
                        "different_seeds",
                        "sample_sizes",
                        "offered_differs",
                        "model_changed",
                    )
                )
            ):
                add_difference(entry, name, other_name)
    beside, metric_differences = (
        _beside(
            [metric for metric in metrics if _measured_for(metric, scope)],
            other_metrics,
            metric_pairs,
            compare,
            selected,
        )
        if declared_here and scope_reason is None
        else ([], [])
    )
    offered_differs |= any(
        cell.get("shown")
        and (cell.get("offered") or _OFFERED_DIFFERS in cell.get("reasons", ()))
        for metric in beside
        for cell in metric.get("variants", ())
    )
    cells = [
        cell
        for metric in beside
        for cell in metric.get("variants", ())
        if cell.get("shown") is not False
    ]
    comparison_reasons = dict.fromkeys([*reading_differences, *metric_differences])
    if scope_reason:
        comparison_reasons[scope_reason] = None
    reading_comparison = (
        _reading_reason(
            "missing-pairs"
            if paired or any(cell.get("comparable") for cell in cells)
            else "no-usable-pairs",
            scope="study-readings",
            message="\n".join(comparison_reasons),
        )
        if comparison_reasons
        else None
    )
    chosen_unanswered = chosen is not None and not any(
        scope_facts(row, chosen).get("status") == "answered"
        for name in chosen_keys
        if (row := others.get(name)) is not None
    )
    answer_states = (
        counted_states(
            reading_state(
                other,
                name,
                row,
                "reading for this question",
                scope_facts(row, chosen) if row is not None and chosen else None,
            )
            for name in chosen_keys
            for row in (others.get(name),)
        )
        if no_answers or chosen_unanswered
        else []
    )
    return {
        "snapshot": other.snapshot,
        "title": screen_title(
            report, chosen.question if chosen else None, other.expected
        ),
        "progress": other.progress,
        "seeds": _seeds(other, other_axis),
        "axis": other_axis,
        "questions": list(dict.fromkeys(candidate.question for candidate in choices)),
        "matching": list(dict.fromkeys(candidate.question for candidate in matching)),
        "scopes": [candidate.view() for candidate in choices],
        "matching_scopes": [candidate.view() for candidate in matching],
        "no_answers": no_answers,
        "answer_states": answer_states,
        **(chosen.view() if chosen is not None else {"question": None, "study": None}),
        "scope_reason": scope_reason,
        "offered_differs": offered_differs,
        "declared": declared_here,
        "variants": all_variants,
        "selected_variant": wanted,
        "descriptions": descriptions if not declared_here else [],
        "paired": [] if declared_pair else paired,
        "reading_notes": list(dict.fromkeys([*reading_differences, *shared_absences])),
        "reading_comparison": reading_comparison,
        "timed_series": timed_series,
        "network_differences": list(differences.values()),
        "network_comparison": network_status,
        "paired_variants": [
            item["variant"]
            for item in own_variants
            if scope_reason is None and _cell_key(item["variant"]) in pairs
        ],
        "metrics": beside,
        "declared_metrics": other_metrics if declared_here else [],
        "availability": overlaid,
        "separate_availability": separate,
        "bw_levels": list(levels),
        "reliable_level": report.get("reliable_bw_level"),
    }


def _read_variant(text: str) -> Object:
    """Read a variant that an address names as the JSON pair of its type and value.

    A browser writes 50.0 as 50, so only what the text says can be compared.
    """
    from .views import _coordinate, decode_coordinate

    try:
        pair = loads(text)
    except ValueError:
        pair = None
    if not isinstance(pair, list) or len(pair) != 2:
        raise ValueError("A variant of the other run needs its type and its value")
    return _coordinate(decode_coordinate({"type": pair[0], "value": pair[1]}))


def _questions(study: ScreenStudy) -> list[Object]:
    """The questions whose cases can be read together, with the failures they are asked under.

    Those under failures come first, as the first stands where no other is chosen.
    """
    asked = dict.fromkeys(
        (entry.ref.question, entry.study)
        for row in study.rows
        for entry in row.observations
        if not entry.ref.timed
    )
    return [
        {"question": question, "study": failures}
        for question, failures in sorted(asked, key=lambda pair: pair[1] is None)
    ]


def _study_questions(
    study: ScreenStudy, selection: Object, axis: str | None
) -> tuple[list[Object], Object | None]:
    """Keep authored order and choose the first question with a recorded loss."""
    from ._question_choice import first_question

    answered: dict[tuple[str, str | None], Object] = {}
    asked: dict[str, Object] = {}
    for _, row, *_ in study.selected_rows(selection, axis):
        if row is None:
            continue
        for name in row.questions:
            if name not in asked:
                facts = {"status": "unanswered", **row.question_facts.get(name, {})}
                explanation = reading_state(
                    study, row.row, row, "reading for this question", facts
                )
                asked[name] = dict(
                    question=name,
                    study=None,
                    panel=None,
                    status="unanswered",
                    state=explanation["state"],
                    message=explanation["message"],
                    reason=facts.get("reason") or explanation["message"],
                )
        for entry in row.observations:
            if entry.basis == "control":
                continue
            name = entry.ref.question
            facts = row.question_facts.get(name, {})
            kind = facts.get("type")
            panel = (
                "growth"
                if kind == "max_scale" or "scale" in entry.readings
                else "time"
                if entry.ref.timed
                else "placement"
            )
            item = answered.setdefault(
                (name, entry.study),
                dict(
                    question=name,
                    study=entry.study,
                    panel=panel,
                    status="answered",
                    loss=Reading(None),
                    lost_traffic=False,
                    has_failures_or_works=False,
                    **{k: facts[k] for k in ("scaled_by",) if k in facts},
                ),
            )
            item["has_failures_or_works"] |= bool(entry.causes or entry.state)
            if not entry.weight or panel == "growth":
                continue
            if entry.ref.timed:
                share = entry.readings.get("loss_share", Reading(None))
            else:
                delivery = entry.readings.get("delivery", Reading(None)).value
                share = Reading(None if delivery is None else 1 - delivery)
            loss = entry.readings.get("loss", Reading(None)).value
            recorded = entry.readings.get("recorded_loss", Reading(None)).value
            item["lost_traffic"] |= any(
                value is not None and value > 0
                for value in (share.value, loss, recorded)
            )
            current = item["loss"]
            if share.value is not None and (
                current.value is None or share.value > current.value
            ):
                item.update(loss=share, case_ref=entry.ref.view())
            elif current.value is None and current.reason is None and share.reason:
                item["loss"] = share
    by_name: dict[str, list[Object]] = defaultdict(list)
    for (name, _), item in answered.items():
        by_name[name].append({**item, "loss": item["loss"].view()})
    for name in by_name:
        asked.setdefault(name, {})
    tabs = [
        item for name, missing in asked.items() for item in by_name.get(name, [missing])
    ]
    default = first_question(
        [item for item in tabs if item["status"] == "answered"],
        loses=lambda item: item["lost_traffic"],
        has_failures_or_works=lambda item: item["has_failures_or_works"],
    )
    return tabs, default


def _seeds(study: ScreenStudy, axis: str | None) -> list[Object]:
    """The seeds of the plan, also of the rows that have no record yet."""
    from ._screen_study import _key
    from .views import _coordinate

    seeds = {
        _key(coordinates["seed"]): coordinates["seed"]
        for _, _, coordinates, _, _ in study.selected_rows({}, axis)
        if "seed" in coordinates
    }
    return [{**_coordinate(seed), "key": key} for key, seed in seeds.items()]


def variants_view(
    study: ScreenStudy,
    *,
    other: ScreenStudy | None = None,
    answer_question: str | None = None,
    other_question: str | None = None,
    other_scope: Object | None = None,
    other_variant: str | None = None,
    snapshot: str | None = None,
    axis: str | None = None,
    baseline: Mapping[str, Any] | None = None,
    coordinates: Mapping[str, Sequence[Any]] | None = None,
    coordinate_values: Object | None = None,
    seed_keys: Sequence[str] = (),
    question: str | None = None,
    failures: str | None = None,
    pair: Object | None = None,
    cost_normalization: str | None = None,
    use_study_question: bool = False,
    steps: int = _STEPS,
    sources: int = _SOURCES,
    network_changes: Callable[[str, str], Object | None] | None = None,
) -> Object:
    """Set the variants of a study side by side.

    ``metrics`` has the numbers of ``netlab compare``: the median of each variant
    over the points that all variants measured, each point or the reason why it is
    left out, and the effect on the baseline. ``baseline`` is a typed coordinate as
    the answer has it. An effect on another baseline than the plan's is post hoc.

    ``availability`` has the share of the healthy delivery that at least each share
    of the cases delivers, in up to about ``steps`` steps. It ends at the highest level
    of the plan below 1, or at 0.999 if that is higher. ``sources`` divides the
    lost traffic of each variant among the failed elements, and names the ``sources``
    elements with the largest shares.

    ``question`` with its ``failures`` is one of the ``questions`` of the answer, whose
    cases the losses are read from. Left out, it is that of the plan, or else the first.
    ``metrics`` read the measures of the plan. ``seed_keys`` keeps the rows with one of these
    seeds, by the ``key`` in ``seeds`` of the answer, in every part of the answer and also in
    ``other``.

    ``pair`` names the variants ``before`` and ``after`` that ``extra_capacity``
    compares, in the same form as ``baseline``. Left out, ``before`` is the baseline and
    ``after`` the first other variant.

    ``other`` is another run. ``other_variant`` selects one of its variants by the JSON
    pair of its type and value, such as ``["str","wide"]`` or ``["int","50"]``, and an empty
    text selects all. ``selected_variant`` of the answer names it. ``other_scope`` selects its question and failure
    study together, as listed in ``other.scopes``. Its selected variants have their own
    readings. Matching metrics show each run's own estimate and, where meaningful,
    the change between the estimates without a paired interval. Networks, failure
    laws and samples may differ. Units, horizons, limits, bandwidth levels and
    probability bases must be compatible. Loss differences require the same
    offered traffic. Case-wise pairing still requires the same cases.
    ``run_status`` counts published outcomes and missing files across the study
    snapshot, regardless of the coordinate selection. ``records_unavailable``
    counts rows without a checked record by reason, including missing files.
    ``study_questions`` keeps authored order. ``default_study_question`` identifies
    the first measured loss, or the first answered question about failures or works.
    ``use_study_question`` scopes the overview to the open question and uses that
    default when no explicit question was requested.
    The denominator is the offered traffic of the same case or full timed run.
    ``cost_normalization`` selects total equipment figures or those per unit of
    healthy delivery. Equipment counts are physical quantities in either view.
    """
    from ._screen_capacity import capacity_view
    from ._screen_cost import cost_view
    from ._screen_losses import losses_block
    from ._screen_offers import apply_offers, bottleneck_view
    from ._screen_questions import describe, point_field
    from ._screen_questions import names as question_names
    from ._screen_study import (
        StudyPoints,
        _key,
        only_variant,
        screen_title,
        variant_names,
    )
    from .views import _coordinate, decode_coordinate

    study.verify(snapshot)
    if type(steps) is not int or steps < 10:
        raise ValueError("Choose at least 10 steps for a curve")
    if type(sources) is not int or not 0 < sources <= _MOST_SOURCES:
        raise ValueError(f"Choose from 1 to {_MOST_SOURCES} failed elements")
    report = study.report
    axis = study.axis(axis)
    rows_asked: Object = {
        "coordinates": dict(coordinates or {}),
        "seed_keys": list(seed_keys),
    }
    if coordinate_values:
        rows_asked["coordinate_values"] = dict(coordinate_values)
    # Every part of the answer has the same rows, so none adds a baseline to them.
    study = replace(study, baseline_beside=False)
    selection = dict(rows_asked)
    groups, keys, addresses = _planned(study, selection, axis)
    if seed_keys and not groups:
        raise study.missing("The study has no row with these seeds")
    base: _Key | None = None
    if axis is not None and baseline is not None:
        base = _typed(decode_coordinate(baseline))
        if base not in groups:
            raise study.missing("The study has no such variant for a baseline")
    elif axis == report.get("axis") and "baseline" in report:
        planned = _typed(report["baseline"])
        base = planned if planned in groups else None
    if base is not None:
        groups = {base: groups[base], **groups}
    asked = {
        side: _typed(decode_coordinate(value)) for side, value in (pair or {}).items()
    }
    if asked.keys() - {"before", "after"} or any(
        k not in groups for k in asked.values()
    ):
        raise study.missing("The study has no such variants to compare")
    # The baseline of the page is the first of the pair, and nothing compares with itself.
    before = asked.get("before", base)
    if before is None:
        before = next((key for key in groups if key != asked.get("after")), None)
    after = asked.get("after")
    if after is None or after == before:
        after = next((key for key in groups if key != before), None)
    pair = (
        None
        if before is None or after is None
        else {"before": addresses[before], "after": addresses[after]}
    )
    questions = _questions(study)
    study_questions, default_study_question = _study_questions(study, rows_asked, axis)
    choices = _answered_scopes(study_questions)
    selected_rows = [row for rows in groups.values() for row in rows]
    ready = {row.row: row for row in study.rows}
    missing_selection = bool(selected_rows) and not any(
        (record := ready.get(row.row)) is not None and record.identity is not None
        for row in selected_rows
    )
    if missing_selection:
        known, default_study_question = _study_questions(study, {}, axis)
        study_questions = [
            {
                **{key: item[key] for key in ("question", "study", "panel")},
                "status": "unavailable",
                "has_failures_or_works": item["has_failures_or_works"],
            }
            if item["status"] == "answered"
            else item
            for item in known
        ]
        choices = _answered_scopes(known)
    chosen = (
        QuestionScope.from_view(questions[0])
        if questions and "metrics" not in report
        else None
    )
    if "placement" in report:
        chosen = QuestionScope(report["placement"], report.get("failure_study"))
        if "failure_study" not in report:
            placed = [
                candidate
                for candidate in choices
                if candidate.question == chosen.question
            ]
            if len(placed) == 1:
                (chosen,) = placed
    # Keep the plan's placement for the comparison outside the Study page.
    planned_scope = chosen
    planned = {**selection, **(chosen.view() if chosen is not None else {})}
    if use_study_question and default_study_question is not None:
        chosen = next(
            (
                candidate
                for candidate in choices
                if candidate.question == answer_question
            ),
            QuestionScope.from_view(default_study_question),
        )
    if question is not None:
        chosen = QuestionScope(question, failures)
        # A record that is still to be read can have it.
        if (
            chosen not in choices
            and chosen.view() not in questions
            and chosen != planned_scope
            and not study.running
        ):
            raise ValueError("The study has no such question under these failures")
    if chosen is not None:
        selection.update(chosen.view())
    points = StudyPoints(
        {
            row.row: study.shared(row.coordinates, axis)
            for rows in groups.values()
            for row in rows
        }
    )

    offered = {
        _key(address): {"key": address, "baseline": key == base}
        for key, address in addresses.items()
    }
    load_comparison = apply_offers(
        study,
        offered,
        selection if use_study_question else planned,
        axis,
        (),
        fallback_to_plan=not use_study_question,
    )
    names = study.variant_names(axis)
    row_points = study.point_names(rows_asked, axis)
    variants, divided, timed_overview = [], [], []
    for key, rows in groups.items():
        value, address = key[1], addresses[key]
        records = [ready.get(row.row) for row in rows]
        observed: dict[str, list[Observation]] = defaultdict(list)
        timed = []
        for record in records:
            for entry in () if record is None else record.observations:
                if entry.ref.question != selection.get(
                    "question"
                ) or entry.study != selection.get("study", entry.study):
                    continue
                if not entry.ref.timed:
                    observed[entry.weight_kind].append(entry)
                elif _timed_failure(entry):
                    timed.append(entry)
        if timed:
            unavailable = []
            for row, record in zip(rows, records, strict=True):
                if record is not None and record.unread is None:
                    continue
                unavailable.append(_run_gap(study, row.row, record))
            timed_overview.append(
                {
                    "variant_key": _key(address),
                    **_time_overview(timed, len(rows), unavailable),
                    "unavailable_runs": len(unavailable),
                    "run_omissions": [
                        {**gap.view(), "count": count}
                        for gap, count in Counter(unavailable).items()
                    ],
                    "not_run": sum(gap.kind == "not_run" for gap in unavailable),
                }
            )
        narrowed = only_variant(selection, address)
        found = (
            _sources(study, narrowed, next(iter(observed.values())), len(rows), sources)
            if len(observed) == 1
            else None
        )
        if found is not None:
            divided.append({"variant": _coordinate(value), **found})
        variants.append(
            {
                "variant": _coordinate(value),
                "variant_key": _key(address),
                "label": names[_key(address)],
                "baseline": key == base,
                # A record that could not be read has no identity, and no revision here.
                "rows": [
                    {
                        "row": row.row,
                        **(
                            {"seed": _coordinate(row.coordinates["seed"])}
                            if "seed" in row.coordinates
                            else {}
                        ),
                        **point_field(row_points, row.row),
                        "status": None if record is None else record.status,
                        "revision": record.revision
                        if record is not None and record.identity is not None
                        else None,
                        "issues": record_issues(study, row.row, record),
                        "warnings": [] if record is None else list(record.warnings),
                    }
                    for row, record in zip(rows, records, strict=True)
                ],
                "healthy_load": offered[_key(address)].get("healthy_load"),
            }
        )
    cost_selection = dict(rows_asked if cost_normalization == "total" else selection)
    if cost_normalization is not None:
        cost_selection["cost_normalization"] = cost_normalization
    prices = {
        metric: cost_view(
            study,
            {**cost_selection, "cost_metric": metric},
            points,
            inventory=cost_normalization is not None,
        )
        for metric in ("capex", "power")
    }
    if cost_normalization == "total":
        open_scope = chosen
        if (
            question is None
            and answer_question is not None
            and not any(candidate.question == answer_question for candidate in choices)
        ):
            open_scope = None
        rate_scope = planned_scope if "placement" in report else chosen
        for metric, price in prices.items():
            _price_ratios(price, keys, base)
            if use_study_question and (open_scope is None or open_scope != rate_scope):
                continue
            normalized = cost_view(
                study,
                {
                    **selection,
                    "cost_metric": metric,
                    "cost_normalization": "healthy_delivery",
                },
                points,
                totals_only=not use_study_question,
            )
            price["per_rate"] = normalized["variants"]
            if use_study_question and rate_scope is not None:
                by_row = {run["row"]: run["total"] for run in normalized["runs"]}
                for run in price["runs"]:
                    if (rate := by_row.get(run["row"])) is not None:
                        run["per_rate"] = {**rate, **rate_scope.view()}
    metrics = _metrics(study, groups, keys, axis, base)
    overview_questions = question_names(ready)
    declared = bool(report.get("metrics"))
    overview_question = (
        planned.get("question")
        or report.get("loss_over_time")
        or report.get("max_scale")
        if declared
        else answer_question
        if answer_question in overview_questions
        else selection.get("question") or next(iter(overview_questions), None)
    )
    overview_scope = next(
        (
            candidate
            for candidate in (planned_scope if declared else chosen, *choices)
            if candidate is not None and candidate.question == overview_question
        ),
        QuestionScope(overview_question, None)
        if overview_question is not None
        else None,
    )
    growth_question = None
    if use_study_question:
        overview_scope = chosen
        overview_question = chosen.question if chosen is not None else None
        kind = next(
            (
                row.question_facts[overview_question]["type"]
                for row in ready.values()
                if overview_question in row.question_facts
            ),
            None,
        )
        if kind == "max_scale":
            growth_question = overview_question

        declared = any(_measured_for(metric, overview_scope) for metric in metrics)
        metrics = [
            metric
            for metric in metrics
            if _measured_for(metric, overview_scope)
            or kind != "max_scale"
            and metric["question_type"] != kind
            and not metric["metric"].startswith("cost_power.")
        ]
    levels = report.get("bw_levels", ())
    if declared and not use_study_question and other is None:
        curves = _availability(
            groups,
            {name: point for name, (_, point) in keys.items()},
            ready,
            levels,
            steps,
        )
        for curve in curves or ():
            curve["variant"] = _coordinate(curve["variant"])
    else:
        curves = _question_curves(overview_scope, groups, keys, ready, levels, steps)
    current = {
        **(
            overview_scope.view()
            if overview_scope is not None
            else {"question": None, "study": None}
        ),
        "declared": declared,
        "descriptions": describe(
            study,
            ready,
            overview_scope,
            _question_variants(study, groups, axis),
            row_points,
        ),
        "availability": curves,
    }
    run_status = Counter(row.status for row in study.rows if row.identity is not None)
    records_unavailable = counted_states(
        reading_state(study, name, row, "record")
        for name in study.expected
        for row in (ready.get(name),)
        if row is None or row.identity is None
    )
    return {
        "snapshot": study.snapshot,
        "title": screen_title(report, planned.get("question"), study.expected),
        "source": study.source,
        "progress": study.progress,
        "run_status": {
            **{name: run_status[name] for name in STATUSES},
            "missing": sum(
                state["count"]
                for state in records_unavailable
                if state["reason"] == "record-missing"
            ),
        },
        "records_unavailable": records_unavailable,
        "axes": [
            {
                **item,
                "values": [
                    # Values that look alike, such as 1 and "1", have their types in the name.
                    {**_coordinate(value), "label": label}
                    for value, label in zip(
                        item["values"],
                        variant_names(item["values"]).values(),
                        strict=True,
                    )
                ],
            }
            for item in study.axes
        ],
        "seeds": _seeds(study, axis),
        "axis": axis,
        "point_label": points.label,
        "point_count": points.total,
        "question": selection.get("question", report.get("loss_over_time")),
        "study": selection.get("study"),
        "questions": questions,
        "study_questions": study_questions,
        "missing_selection": len(selected_rows)
        if missing_selection and not study.running
        else 0,
        "default_study_question": None
        if default_study_question is None
        else {key: default_study_question[key] for key in ("question", "study")},
        "variants": variants,
        "metrics": metrics,
        "bw_levels": list(report.get("bw_levels", ())),
        "reliable_level": report.get("reliable_bw_level"),
        "availability": current["availability"],
        "descriptive": {
            **current,
            "questions": overview_questions,
            "scopes": [candidate.view() for candidate in choices],
        },
        "sources": divided,
        "timed_overview": timed_overview,
        "excused": _most_excused(study, groups, addresses, ready, overview_scope),
        "draw_losses": losses_block(study, selection, axis, points)
        if "question" in selection
        else None,
        "load_comparison": load_comparison,
        "bottleneck": bottleneck_view(
            study, rows_asked, axis, question=growth_question
        ),
        "extra_capacity": capacity_view(
            study, planned, axis, pair, all_variants=growth_question is not None
        )
        if growth_question is None
        or report.get("max_scale", growth_question) == growth_question
        else None,
        "cost": prices
        if any(price["status"] == "ready" for price in prices.values())
        else None,
        "other": None
        if other is None
        else _other_run(
            study,
            other,
            metrics,
            {**current, "timed": bool(timed_overview), "row_points": row_points},
            groups,
            keys,
            axis,
            steps,
            QuestionScope.from_view(other_scope) if other_scope is not None else None,
            other_question,
            other_variant,
            seed_keys,
            network_changes,
        ),
    }
