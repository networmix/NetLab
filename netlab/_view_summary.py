"""The short answer of a run or a comparison, as numbers and as lines of text.

Each line is written from the numbers beside it, so every client that shows
either one shows the same answer.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from fractions import Fraction
from statistics import median
from typing import TYPE_CHECKING, Any

from .views import (
    _case_ref,
    _cause_preview,
    _claim_view,
    _coordinate,
    _exact,
    _fields,
    _integer,
    _loss_view,
    _number,
    _paired_amount,
    _telling_run,
    _time_ref,
    json_value,
)

if TYPE_CHECKING:
    from .jobs import ModelJob
    from .metrics.model import StaticStudy
    from .results import Case, Delay, Outcome, Run, TimeRun
    from .study import StudyReport

_LEVEL = 0.9
_PHASES = {"healthy": "healthy", "failure": "failures"}


# Numbers in text


def _brief(value: Fraction | float, digits: int = 6) -> str:
    """Round to some significant digits, but never inside the whole part."""
    whole = len(str(abs(int(value)))) if abs(value) >= 1 else 0
    if whole > 15:
        return f"{float(value):.{digits}g}"
    if not whole:
        return f"{float(value):.{digits}g}"
    text = f"{float(value):.{max(digits - whole, 0)}f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def _share(value: Fraction | float, places: int = 3, scale: int = 1) -> str:
    """Round a share, with more places if it would read as all or nothing."""
    exact = Fraction(value)
    for count in range(places, 16):
        text = f"{float(exact * scale):.{count}f}"
        if exact in (0, 1) or Fraction(text) not in (0, scale):
            return text
    return f"{float(exact * scale):.3g}"


def _percent(value: Fraction) -> str:
    return f"{_share(value, 0, 100)}%"


# Names


def _element_text(element: Mapping[str, Any]) -> str:
    """Format a public element such as a link and its endpoints."""
    (kind, name), *details = element.items()
    text = f"{kind} {name}"
    for key, value in details:
        text += (
            f" between {value[0]} and {value[1]}"
            if key == "ends"
            else f" {key} {value}"
        )
    return text


def _cause_names(causes: Iterable[Mapping]) -> list[str]:
    return [f"{_element_text(cause['element'])} {cause['effect']}" for cause in causes]


def _causes_text(case: Case) -> str:
    return ", ".join(_cause_names(case.causes)) or "no failure"


def _study_label(
    name: str | None, state: Sequence[tuple[str, str, str | Mapping[str, Any]]]
) -> str:
    tasks = ", ".join(
        f"{task} of " + (target if isinstance(target, str) else _element_text(target))
        for task, _, target in state
    )
    label = (f" under {name}" if name else "") + (f" during {tasks}" if tasks else "")
    return label or " with no maintenance"


def row_label(row: str | None, coordinates: Mapping[str, object]) -> str:
    """Name a row and its place in the study."""
    places = [f"{name}={value}" for name, value in coordinates.items()]
    return " ".join([row or "run", *places])


# Placement


def _total(rates: Mapping) -> Fraction:
    return sum((rate.amount for rate in rates.values()), Fraction(0))


def _delivery(case: Case) -> dict:
    """What one case offered, delivered and lost over all its demands."""
    offered, delivered = _total(case.offered), _total(case.delivered)
    lost, unit = offered - delivered, case.rate_unit
    return {
        "offered": _exact(offered, unit),
        "delivered": _exact(delivered, unit),
        "lost": _exact(lost, unit),
        "lost_share": _exact(lost / offered) if offered else None,
    }


def _amount(value: Mapping) -> Fraction:
    return Fraction(value["exact"])


def _delivered_text(reading: Mapping) -> str:
    offered, delivered = _amount(reading["offered"]), _amount(reading["delivered"])
    of = f" of {_brief(offered)}" if offered != delivered else ""
    return f"{_brief(delivered)}{of} {reading['delivered']['unit']}"


def _verdict_text(study: StaticStudy) -> str:
    judged, broken = study.judged_cases, study.violated_cases
    verdict = "violated" if broken else "held"
    if study.iterations is not None:
        draws = study.iterations
        lost = sum(case.weight for case in broken)
        if (broken and broken[0].index == 0) or not draws:
            if not draws:
                count = "0 draws"
            elif lost:
                count = f"{lost} of {draws} draws violated"
            else:
                count = f"all {draws} draws held"
            return f"{verdict} in the healthy reference ({count})"
        return f"{verdict} in {lost if broken else draws} of {draws} draws"
    if len(judged) == 1:
        return verdict
    count = len(broken) if broken else len(judged)
    return f"{verdict} in {count} of {len(judged)} cases"


def _delay_text(case: Case, offset: int, delay: Delay) -> str:
    assert delay.within is not None and delay.offered is not None
    group = "" if delay.key is None else f" for {delay.key}"
    return (
        f" (worst: case {offset}, {_causes_text(case)}; "
        f"{delay.within.amount} of {delay.offered.amount} {delay.offered.unit}{group} "
        f"within {delay.limit.amount} {delay.limit.unit})"
    )


def _placement_study(
    outcome: Outcome, study: StaticStudy, offsets: Mapping[int, int]
) -> tuple[dict, str]:
    from .metrics.model import _placement_availability

    reference, *_ = judged = study.judged_cases
    view: dict = {
        **_fields(study, "name", "state"),
        "iterations": _integer(study.iterations),
        "judged_case_count": len(judged),
        "violated": None,
        "worst_delay": None,
        "healthy": None,
        "worst": None,
        "unanswered_case_count": sum(case.failure is not None for case in judged),
        "bandwidth_shares": [],
        "area": None,
    }
    parts = []
    if outcome.verdict is not None:
        text = _verdict_text(study)
        broken = study.violated_cases
        view["violated"] = {
            "case_count": len(broken),
            "weight": _exact(Fraction(sum(case.weight for case in broken))),
        }
        case, delay = study.worst_delay_case, study.worst_delay
        if len(judged) > 1 and case is not None and delay is not None:
            view["worst_delay"] = {
                "ref": _case_ref(case, offsets[id(case)]),
                **_fields(delay, "key", "limit", "within", "offered"),
            }
            text += _delay_text(case, offsets[id(case)], delay)
        parts.append(text)
    if reference.failure is None:
        view["healthy"] = healthy = _delivery(reference)
        parts.append(f"healthy {_delivered_text(healthy)}")
    else:
        parts.append(f"no healthy delivery: {reference.failure.message}")
    if study.name is None:
        return view, " · ".join(parts)

    weighted = [case for case in judged if case.weight > 0]
    answered = [case for case in weighted if case.failure is None]
    if answered:
        case = max(answered, key=lambda case: _total(case.offered) - _delivered(case))
        causes, omitted = _cause_preview(case.causes)
        offset = offsets[id(case)]
        view["worst"] = worst = {
            "ref": _case_ref(case, offset),
            **_delivery(case),
            "weight": _exact(Fraction(case.weight)),
            "weight_kind": case.weight_kind,
            "causes": causes,
            "causes_omitted": omitted,
        }
        if _amount(worst["lost"]):
            known = "worst" if len(answered) == len(weighted) else "worst answered"
            lost = _percent(_amount(worst["lost_share"]))
            parts.append(
                f"{known} {_brief(_amount(worst['delivered']))} "
                f"(lost {lost}), case {offset}"
            )
        else:
            answer = "" if len(answered) == len(weighted) else "answered "
            line = f"no {answer}case loses traffic"
            if any(_total(case.excused) for case in answered):
                line += " (that of failed sites is excused)"
            parts.append(line)
    try:
        curve, _, area, _ = _placement_availability(judged, curve=True)
    except ValueError as error:
        view["unavailable"] = str(error)
        parts.append(f"no BAC: {error}")
    else:
        assert curve is not None
        share = curve._bw_at(_LEVEL)
        view["bandwidth_shares"] = [{"probability": _LEVEL, "share": json_value(share)}]
        view["area"] = _exact(area)
        parts.append(f"BW@{_LEVEL * 100:g} {_share(share)}")
        parts.append(f"BAC {_share(area)}")
    return view, " · ".join(parts)


def _delivered(case: Case) -> Fraction:
    return _total(case.delivered)


def _placement(outcome: Outcome) -> dict:
    offsets = {id(case): offset for offset, case in enumerate(outcome.cases)}
    studies, text = [], []
    several = len(outcome.static_studies) > 1
    for study in outcome.static_studies:
        view, line = _placement_study(outcome, study, offsets)
        studies.append(view)
        label = _study_label(study.name, study.state).strip()
        text.append(f"{label}: {line}" if several else line)
    return {"studies": studies, "text": text}


# Maximum scale and flow


def _scale_text(worst: Case | None) -> str:
    if worst is None:
        return "every multiple fits"
    scale, stop = worst.scale, worst.stop_reason
    if scale is None:
        limit = f" ({stop})" if stop in ("up_to", "offer_range") else ""
        return f"no scale fits{limit}"
    if stop in ("up_to", "offer_range"):
        return f"scale at least {_number(scale)} ({stop})"
    return f"scale {_number(scale)}"


def _scale_view(case: Case | None, offsets: Mapping[int, int]) -> dict | None:
    if case is None:
        return None
    return {
        "ref": _case_ref(case, offsets[id(case)]),
        "factor": json_value(case.scale),
        **_fields(case, "bound", "stop_reason"),
    }


def _scale(outcome: Outcome) -> dict:
    from .metrics.model import worst_scale_case

    offsets = {id(case): offset for offset, case in enumerate(outcome.cases)}
    studies = outcome.static_studies
    worst = worst_scale_case(studies)
    several = len(studies) > 1
    line = _scale_text(worst)
    if worst is not None and (
        several or any(len(study.judged_cases) > 1 for study in studies)
    ):
        line += f" (worst: case {offsets[id(worst)]}"
        if several:
            line += _study_label(worst.study, worst.state)
        line += f", {_causes_text(worst)})"
    text = [line]
    if several:
        text.extend(
            f"{_study_label(study.name, study.state).strip()}: "
            f"{_scale_text(study.worst_scale_case)}"
            for study in studies
        )
    return {
        "worst": _scale_view(worst, offsets),
        "studies": [
            {
                **_fields(study, "name", "state"),
                "worst": _scale_view(study.worst_scale_case, offsets),
            }
            for study in studies
        ],
        "text": text,
    }


def _least_flow(case: Case) -> Any:
    return min((pair.flow for pair in case.pairs), key=lambda flow: flow.amount)


def _flow(outcome: Outcome) -> dict:
    offsets = {id(case): offset for offset, case in enumerate(outcome.cases)}
    several = len(outcome.static_studies) > 1
    studies, text = [], []
    for study in outcome.static_studies:
        reference, *_ = judged = study.judged_cases
        count = len(reference.pairs) if reference.failure is None else 0
        view: dict = {**_fields(study, "name", "state"), "pair_count": count}
        view.update(healthy=None, worst=None)
        parts = []
        if count:
            view["healthy"] = json_value(_least_flow(reference))
            flow = _least_flow(reference)
            parts.append(f"healthy {_brief(flow.amount)} {flow.unit}")
        elif reference.failure is not None:
            parts.append(f"no healthy flow: {reference.failure.message}")
        answered = [
            case
            for case in judged
            if case.weight > 0 and case.failure is None and case.pairs
        ]
        if study.name is not None and answered:
            case = min(answered, key=lambda case: _least_flow(case).amount)
            flow, offset = _least_flow(case), offsets[id(case)]
            view["worst"] = {"ref": _case_ref(case, offset), "flow": json_value(flow)}
            parts.append(f"worst {_brief(flow.amount)}, case {offset}")
        line = " · ".join(parts) or "no pairs"
        if count > 1:
            line = f"least of {count} pairs: {line}"
        if several:
            line = f"{_study_label(study.name, study.state).strip()}: {line}"
        studies.append(view)
        text.append(line)
    return {"studies": studies, "text": text}


# Loss over time


def loss_text(run: TimeRun) -> str:
    """State the loss of one time run and what it covers."""
    end, time = run.covered[1].amount, run.time_unit
    if run.lost is None or not end:
        return f"nothing covered, {run.status}"
    lost = run.lost.amount
    text = f"lost {_number(lost)} {run.rate_unit}·{time}" if lost else "no loss"
    if not run.complete:
        horizon = _number(run.horizon.amount)
        return f"{text} by {_number(end)} of {horizon} {time}, then {run.status}"
    if run.convergence is None:
        return f"{text} by {_number(end)} {time}, no stable interval"
    stable = f", stable from {_number(run.convergence.amount)} {time}"
    return text + (stable if lost else "")


def _time_causes(run: TimeRun) -> list[str]:
    """Name what failed at the start of the run and during it."""
    causes = list(run.causes)
    for event in run.events:
        if event["kind"] == "outage_start":
            causes.append(event["cause"]["cause"])
        elif event["kind"] == "failed" and event["instant"].amount:
            causes.append({"element": event["element"], "effect": "down"})
    return list(dict.fromkeys(_cause_names(causes)))


def loss_places(run: TimeRun) -> Iterator[str]:
    """List the greatest losses of a run by place, cause and priority."""
    loads, lost = run.loads, run.lost
    if loads.limit is not None:
        limit = f"{loads.limit.value} {loads.limit.unit}"
        yield f"places unknown: load series exceeded {limit} and were not recorded"
        return
    if loads.status == "not_requested" or lost is None or not lost.amount:
        return
    loss = _loss_view(run)
    if loss["value"] is None:
        yield "places unknown: the answer does not give them"
        return
    if not loss["complete"]:
        yield f"places unknown: they add up to {loss['volume']}"
        return
    for row in loss["value"]:
        yield "{text}: {volume}, {cause}, priority {priority}".format_map(row)
    if loss["rest"]["count"]:
        yield "{count} more not shown: {volume}".format_map(loss["rest"])


def _time(outcome: Outcome) -> dict:
    """Describe the run that tells the answer, and name it among several."""
    studies = outcome.time_studies
    places = {
        id(run): (study_index, run_index)
        for study_index, study in enumerate(studies)
        for run_index, run in enumerate(study.runs)
    }
    runs = [run for study in studies for run in study.runs if run.weight]
    run = _telling_run(runs)
    if run is None:
        return {"shown": None, "text": ["no answer: 0 draws"]}
    stopped = [run for run in runs if not run.complete]
    line = loss_text(run)
    if len(runs) > 1 and line != "no loss":
        label = (
            f"{len(stopped)} of {len(runs)} runs incomplete, first"
            if stopped
            else "worst"
        )
        draw = "" if run.occurrence is None else f" draw {run.occurrence}"
        if len(studies) > 1:
            draw += _study_label(run.study, (run.task,) if run.task else ())
        names = _time_causes(run)
        more = f" and {len(names) - 3} more" if len(names) > 3 else ""
        causes = ", ".join(names[:3]) + more or "no failure"
        line += f" ({label}: case {run.index}{draw}, {causes})"
    if not run.complete:
        line = f"no answer: {line}"
    if any(seed is not None for seed in outcome.failure_seeds):
        seeds = ", ".join(
            "exact" if seed is None else str(seed) for seed in outcome.failure_seeds
        )
        line += f" [draw seeds: {seeds}]"
    return {
        "shown": {
            "ref": _time_ref(outcome, run, *places[id(run)]),
            **_fields(run, "status", "complete", "covered", "horizon"),
            **_fields(run, "lost", "convergence"),
        },
        "loss": None if run.loads.status == "not_requested" else _loss_view(run),
        "run_count": len(runs),
        "incomplete_run_count": len(stopped),
        "text": [line, *loss_places(run)],
    }


# A run


def _refusal(source: Run | Outcome) -> str:
    reason = (source.reason or "no reason recorded").replace("\n", "; ")
    return f"{source.status.replace('_', ' ')}: {reason}"


def _question(outcome: Outcome) -> dict:
    header = _fields(outcome, "name", "type", "status", "reason")
    if outcome.status != "answered":
        return {**header, "text": [_refusal(outcome)]}
    readers = {
        "placement": _placement,
        "max_scale": _scale,
        "max_flow": _flow,
        "loss_over_time": _time,
    }
    return {**header, **readers[outcome.type](outcome)}


def run_summary(run: Run) -> dict:
    return {
        **_fields(run, "row", "status", "reason"),
        "coordinates": {
            name: _coordinate(value) for name, value in run.coordinates.items()
        },
        "questions": [_question(run[name]) for name in run],
        "text": [
            row_label(run.row, run.coordinates),
            *([] if run.status == "completed" else [f"  {_refusal(run)}"]),
        ],
    }


# A comparison


def _unit_text(unit: str | tuple[str, str]) -> str:
    return "·".join(unit) if isinstance(unit, tuple) else unit


def _reading_unit(readings: dict, metric: str) -> str | tuple[str, str] | None:
    """The unit of one row's reading. A model names no currency for its CAPEX."""
    from .study import _scalar_unit

    kind, _, part = metric.partition(".")
    if part.startswith("cost_per_") and readings[kind].get("value") is not None:
        return f"CAPEX/({readings[kind]['value']['rate_unit']})"
    return _scalar_unit(readings, metric)


def _metric_label(metric: str, unit: str | tuple[str, str] | None) -> str:
    kind, _, part = metric.partition(".")
    suffix = "" if unit is None else f", {_unit_text(unit)}"
    if kind == "delivered":
        return f"healthy delivery{suffix}"
    if kind == "alpha_star":
        return "healthy scale"
    if kind == "bac":
        level = part.removeprefix("bw_at_").replace("_", ".")
        return "BAC" if part == "area" else f"BW@{level}"
    if kind == "cost_power":
        # The unit is an amount over a rate, such as W/(Gb/s).
        amount, _, basis = part.partition("_per_")
        name = {"cost": "CAPEX", "power": "W"}[amount]
        rate = "" if unit is None else _unit_text(unit).partition("/")[2].strip("()")
        return f"{name} per {rate and f'{rate} of '}{basis.replace('_', ' ')}"
    if kind == "latency_stretch":
        phase, _, name = part.partition("_")
        return f"stretch {name}, {_PHASES[phase]}"
    return f"{part.replace('_', ' ')}{suffix}"


def _value_text(metric: str, value: Fraction | float) -> str:
    if metric.startswith("bac."):
        return _share(value, 4)
    return _brief(value, 6 if metric == "delivered" else 4)


def _medians(
    metric: str,
    groups: Mapping[tuple, Sequence[ModelJob]],
    readings: Mapping[str, dict],
    levels: dict[str, float],
) -> dict:
    from .metrics.paired import Unavailable
    from .study import _scalar

    kind = metric.partition(".")[0]
    rows = [job.row for jobs in groups.values() for job in jobs]
    units = list(dict.fromkeys(_reading_unit(readings[row], metric) for row in rows))
    stated = [unit for unit in units if unit is not None]
    unit = stated[0] if len(stated) == 1 else None
    view: dict = {
        "metric": metric,
        "label": _metric_label(metric, unit),
        "post_hoc": any(readings[row][kind].get("post_hoc", False) for row in rows),
        "variants": [],
    }
    if len(stated) > 1:
        names = ", ".join(map(_unit_text, stated))
        view["reason"] = f"rows use different units: {names}"
        return view
    for (_, variant), jobs in groups.items():
        values = [
            _scalar(readings[job.row], metric, levels, job.row, job.coordinates)
            for job in jobs
        ]
        known: list[Any] = [
            value for value in values if not isinstance(value, Unavailable)
        ]
        middle = median(known) if known else None
        item = {
            "variant": _coordinate(variant),
            "median": None if middle is None else _paired_amount(middle, unit),
            "count": len(known),
            "planned": len(jobs),
            "text": "none" if middle is None else _value_text(metric, middle),
        }
        if len(known) < len(jobs):
            item["text"] += f" ({len(known)} of {len(jobs)})"
            item["reason"] = next(
                value.reason for value in values if isinstance(value, Unavailable)
            )
        view["variants"].append(item)
    return view


def _claim_text(name: str, claim: Mapping, label: str) -> str:
    variant, estimate = claim["variant"]["value"], claim.get("estimate")
    text = f"{name}: {variant} {label}"
    if estimate is not None:
        ratio = claim["normalization"] != "difference"
        shown = f"×{_brief(estimate, 4)}" if ratio else f"{estimate:+.4g}"
        text += f" {shown}"
        low, high = claim.get("ci_low"), claim.get("ci_high")
        if low is not None and high is not None:
            level = _brief(100 * (1 - claim["significance"]), 4)
            text += f", {level}% interval {_brief(low, 4)} to {_brief(high, 4)}"
    text += (
        f", {claim['n']} pair{'' if claim['n'] == 1 else 's'}: {claim['conclusion']}"
    )
    if claim.get("p_adj") is not None:
        text += f", adjusted p {claim['p_adj']:.2g}"
    if claim.get("reason"):
        text += f" ({claim['reason']})"
    return text


def comparison_summary(
    result: Mapping, *, rows: Iterable[ModelJob], report: StudyReport
) -> dict:
    from .study import _comparison_grid, _scalar_metrics, _validate

    plan, keys, _, _ = _comparison_grid(rows, report)
    levels = _validate(report)[1]
    groups: dict[tuple, list[ModelJob]] = {}
    baseline = next(
        variant
        for variant, _ in keys.values()
        if variant == (type(report.get("baseline")), report.get("baseline"))
    )
    groups[baseline] = []
    for job in plan:
        groups.setdefault(keys[job.row][0], []).append(job)
    metrics = [
        _medians(metric, groups, result["rows"], levels)
        for metric in _scalar_metrics(report["metrics"], levels)
    ]
    labels = {item["metric"]: item["label"] for item in metrics}
    claims = {}
    for name, claim in result["claims"].items():
        view = _claim_view(claim, report.get("claims", {})[name]["variant"])
        view["text"] = _claim_text(name, view, labels[claim["metric"]])
        claims[name] = view
    return {
        "axis": report.get("axis"),
        "baseline": _coordinate(baseline[1]),
        "variants": [_coordinate(variant) for _, variant in groups],
        "pairs_per_variant": len(groups[baseline]),
        "metrics": metrics,
        "claims": claims,
    }


# Lines


def _table(rows: Sequence[Sequence[str]]) -> list[str]:
    widths = [max(map(len, column)) for column in zip(*rows, strict=True)]
    return [
        "  "
        + "  ".join(
            cell.ljust(width) for cell, width in zip(row, widths, strict=True)
        ).rstrip()
        for row in rows
    ]


def _comparison_lines(summary: Mapping) -> list[str]:
    count = summary["pairs_per_variant"]
    names = [str(variant["value"]) for variant in summary["variants"]]
    whole = [item for item in summary["metrics"] if "reason" not in item]
    lines = _table(
        [
            [f"median, {count} pair{'' if count == 1 else 's'}", *names],
            *(
                [item["label"], *(cell["text"] for cell in item["variants"])]
                for item in whole
            ),
        ]
    )
    for item in summary["metrics"]:
        if "reason" in item:
            lines.append(f"  {item['label']}: no median, {item['reason']}")
        lines.extend(
            f"  {item['label']}, {cell['variant']['value']}: "
            f"{cell['count']} of {cell['planned']} rows have a value. {cell['reason']}"
            for cell in item["variants"]
            if "reason" in cell
        )
    if late := [item["label"] for item in summary["metrics"] if item["post_hoc"]]:
        lines.append(f"  chosen after the run: {'; '.join(late)}")
    if summary["claims"]:
        lines.extend(f"  {claim['text']}" for claim in summary["claims"].values())
    else:
        lines.append("  descriptive: no claims were declared")
    return lines


def summary_lines(summary: Mapping) -> list[str]:
    if "questions" not in summary:
        return _comparison_lines(summary)
    lines = list(summary["text"])
    width = max((len(item["name"]) for item in summary["questions"]), default=0)
    for item in summary["questions"]:
        name = item["name"]
        for text in item["text"]:
            lines.append(f"  {name:{width}}  {text}")
            name = ""
    return lines


# One case or time run


def case_lines(outcome: Outcome, offset: int) -> list[str]:
    """Describe one static case: its size, its answer and what failed."""
    case = outcome.cases[offset]
    weight = Fraction(case.weight)
    size = (
        f"{weight} of {case.iterations} draws"
        if case.weight_kind == "occurrences"
        else f"chance {_brief(weight)}"
    )
    lines = [
        f"{outcome.name} case {offset}{_study_label(case.study, case.state)}, {size}"
    ]
    if case.failure is not None:
        lines.append(f"  no answer: {case.failure.message}")
    elif case.kind == "max_scale":
        lines.append(f"  {_scale_text(case)}")
    elif case.kind == "max_flow":
        lines.extend(
            f"  {', '.join(pair.sources)} to {', '.join(pair.destinations)}: "
            f"{_brief(pair.flow.amount)} {pair.flow.unit}"
            for pair in case.pairs
        )
    else:
        reading = _delivery(case)
        text = f"delivered {_delivered_text(reading)}"
        if _amount(reading["lost"]):
            text += f" (lost {_percent(_amount(reading['lost_share']))})"
        lines.append(f"  {text}")
    lines.extend(f"  {name}" for name in _cause_names(case.causes) or ["no failure"])
    return lines


def time_run_lines(outcome: Outcome, study_index: int, run_index: int) -> list[str]:
    """Describe one time run: its loss, where it was lost and what failed."""
    run = outcome.time_studies[study_index].runs[run_index]
    draw = "" if run.occurrence is None else f" draw {run.occurrence}"
    label = _study_label(run.study, (run.task,) if run.task else ())
    return [
        f"{outcome.name} case {run.index}{draw}{label}",
        *(f"  {text}" for text in (loss_text(run), *loss_places(run))),
        *(f"  {name}" for name in _time_causes(run) or ["no failure"]),
    ]
