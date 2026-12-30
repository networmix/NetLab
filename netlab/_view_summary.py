"""The short answer of a run or a comparison, as numbers and as lines of text.

Each line is written from the numbers beside it, so every client that shows
either one shows the same answer.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Container, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from decimal import Context, Decimal
from fractions import Fraction
from math import inf
from typing import TYPE_CHECKING, Any

from ._combined import CombinedReading, PartReading, answered_cases, combine_readings
from ._comparison import row_reason
from ._limits import delay_percentile, limit_label, limit_unit
from ._run_course import convergence_reason
from ._scale_stop import scale_stop, scale_stop_text
from ._time_work import element_name
from ._view_work import (
    campaigns_view,
    finish_line,
    finish_parts,
    health_view,
    work_lines,
    work_view,
)
from .views import (
    _case_ref,
    _cause_preview,
    _claim_views,
    _coordinate,
    _exact,
    _fields,
    _horizon_text,
    _integer,
    _items,
    _loss_view,
    _metric_values,
    _number,
    _pair_difference,
    _paired_amount,
    _reading,
    _telling_run,
    _time_ref,
    _time_text,
    _unit_text,
    json_value,
)

if TYPE_CHECKING:
    from netlab_model import QuestionLimit

    from .jobs import ModelJob
    from .metrics.losses import ClassLosses, EventShare, LimitLosses, PlacementLosses
    from .metrics.model import StaticStudy
    from .results import (
        Case,
        Delay,
        LspPlan,
        Outcome,
        Quantity,
        Run,
        TimeRun,
        _StateTask,
    )
    from .study import StudyReport

_LEVEL = 0.9
_SEARCH_LIMITS = ("up_to", "offer_range")
_ROWS = 5
"""The most demands, tunnel events and tunnels of one event in a summary."""


# Numbers in text


def _rounded(value: Fraction, digits: int) -> str:
    """Round to some significant digits, but never inside the whole part."""
    from netlab_model import fraction_text

    whole = len(fraction_text(abs(value.numerator) // value.denominator))
    context = Context(prec=max(digits, whole) if whole < 16 else digits)
    number = context.divide(Decimal(value.numerator), Decimal(value.denominator))
    number = number.normalize(context)
    return f"{number:{'f' if -5 < number.adjusted() < 16 else 'e'}}"


def _fixed(value: Fraction, places: int) -> str:
    """Round a number of at least zero to some decimal places."""
    from netlab_model import fraction_text

    whole, part = divmod(round(value * 10**places), 10**places)
    text = fraction_text(whole)
    return f"{text}.{fraction_text(part).zfill(places)}" if places else text


def _exact_bound_text(value: Fraction) -> str:
    """Keep the evidence exact in a text answer without structured quantities."""
    from netlab_model import fraction_text, number_display

    shown = number_display(value)
    return shown.text if shown.exact else fraction_text(value)


def _ranks(values: Iterable[Fraction]) -> list[int]:
    values = list(values)
    ranks = {value: rank for rank, value in enumerate(sorted(set(values)))}
    return [ranks[value] for value in values]


def _in_order(
    values: Iterable[Fraction | float],
    digits: int,
    write: Callable[[Fraction, int], str] = _rounded,
    read: Callable[[str], Fraction] | None = None,
) -> list[str]:
    """Round numbers that a reader compares, and keep their order and equality.

    All of them get as many digits as it takes for the texts to read in the order
    of the exact numbers. ``read`` gives the number that a text stands for.
    """
    from netlab_model import read_fraction

    parse = read_fraction if read is None else read
    exact = [Fraction(value) for value in values]
    ranks = _ranks(exact)
    while True:
        texts = [write(value, digits) for value in exact]
        if _ranks(map(parse, texts)) == ranks:
            return texts
        digits += 1


def scale_digits(scale: Fraction, refused: Fraction | None) -> int:
    """The digits that tell a scale that fits from the next probe, which does not.

    If the search refused none, nothing above the scale is known to fit, so its text
    is exact within 12 digits.
    """
    if refused is None:
        exact = (n for n in range(4, 12) if Fraction(_rounded(scale, n)) == scale)
        return next(exact, 12)
    digits = 4
    while _rounded(scale, digits) == _rounded(refused, digits):
        digits += 1
    return digits


def scale_quantity(scale: Fraction, digits: int) -> dict:
    """A scale with the text that every page and answer shows for it."""
    from .views import _exact

    return {**_exact(scale), "text": _rounded(scale, digits)}


def _shares(
    values: Sequence[Fraction | float], places: int = 3, whole: int = 1
) -> list[str]:
    """Round shares, and never write one as all or nothing unless it is."""
    return _in_order([*values, 0, whole], places, _fixed)[: len(values)]


def _part_text(value: Fraction, digits: int) -> str:
    """Write a part in percent, and never as all or nothing unless it is."""
    return f"{_in_order([100 * value, 0, 100], digits)[0]}%"


def _percent(value: Fraction) -> str:
    return f"{_shares([100 * value], 0, 100)[0]}%"


# Names


def _element_text(element: Mapping[str, Any]) -> str:
    """Format a public element such as a link and its endpoints."""
    text = " ".join(map(str, element_name(element)))
    for key in ("from", "to"):
        if key in element:
            text += f" {key} {element[key]}"
    if "ends" in element:
        text += f" between {' and '.join(element['ends'])}"
    return text


def _cause_names(causes: Iterable[Mapping]) -> list[str]:
    return [f"{_element_text(cause['element'])} {cause['effect']}" for cause in causes]


def _causes_text(names: Sequence[str], omitted: int) -> str:
    """Write the causes that the fields list, and count those they leave out."""
    if not omitted:
        return ", ".join(names) or "no failure"
    return f"{', '.join(names)} and {omitted} more" if names else f"{omitted} causes"


def _case_causes(case: Case, view: Mapping, *, labelled: bool = False) -> str:
    """Name the causes of a case that its view lists.

    Without a cause it is named by its work, unless the text is ``labelled`` with it.
    """
    if not case.causes:
        names = _state_names(case)
        if not names and not labelled:
            return calm_label(case.state)
        return _causes_text(names[:3], len(names[3:]))
    names = _cause_names(case.causes[: len(view["causes"])])
    return _causes_text(names, view["causes_omitted"])


def _state_names(case: Case) -> list[str]:
    """Name what a case has out of service when it records no causes.

    A replayed table gives the state of its network and not what led to it.
    """
    from ._case_facts import _effects

    states = [("down", case.down), ("drop", case.drop)]
    if not case.state:
        states += [(f"{kind} drain", held) for kind, held in case.drained.items()]
    names = [
        f"{_element_text(element)} {effect}"
        for effect, held in states
        for element in _effects(held)
    ]
    return names + [
        f"{_element_text(lost['link'])} {lost['down']} circuits down on {lost['carrier']}"
        for lost in case.circuits
    ]


def state_text(state: Sequence[_StateTask]) -> str:
    """Name the planned work that goes on in a state."""
    return ", ".join(
        f"{task} of "
        + (target if isinstance(target, str) else _element_text(target))
        + (f" ({effect[0]})" if effect else "")
        for task, _, target, *effect in state
    )


def _study_label(name: str | None, state: Sequence[_StateTask]) -> str:
    tasks = state_text(state)
    label = (f" under {name}" if name else "") + (f" during {tasks}" if tasks else "")
    return label or " with no maintenance"


def calm_label(state: Sequence[_StateTask]) -> str:
    """Name a network in which nothing failed. Planned work can still take part of it down."""
    return _study_label(None, state).strip() if state else "no failure"


def calm_name(*states: Sequence[_StateTask]) -> str:
    """``calm_label`` as a heading. Cases of several states have each of their names."""
    names = list(dict.fromkeys(map(calm_label, states or ((),))))
    label = _causes_text(names[:3], len(names[3:]))
    return label[0].upper() + label[1:]


def _time_run_label(run: TimeRun) -> str:
    """Name what a time run fails under. Its planned work belongs to the question."""
    if run.study is None and run.task is None:
        return ""
    return _study_label(run.study, (run.task,) if run.task else ())


def row_label(row: str | None, coordinates: Mapping[str, object]) -> str:
    """Name a row and its place in the study."""

    def said(value: object) -> str:
        """A text that reads as a number, as true or as null stands in quotes."""
        try:
            json.loads(value if isinstance(value, str) else "-")
        except ValueError:
            return str(value)
        return f'"{value}"'

    places = [f"{name}={said(value)}" for name, value in coordinates.items()]
    return " ".join([row or "run", *places])


# Placement


def placement_excused(study: StaticStudy) -> tuple[Case, Fraction] | None:
    """The first answered case with the greatest positive excused rate and weight."""
    largest = max(
        (
            (case, case._total("excused"))
            for case in study.judged_cases
            if case.weight > 0 and case.failure is None
        ),
        key=lambda item: item[1],
        default=None,
    )
    return largest if largest and largest[1] > 0 else None


def scale_excused(study: StaticStudy) -> tuple[Case, Fraction] | None:
    """The first case with the greatest positive excused rate at a scale of 1, and weight."""
    largest = max(
        (
            (case, case.offer.excused.amount)
            for case in study.judged_cases
            if case.weight > 0
        ),
        key=lambda item: item[1],
        default=None,
    )
    return largest if largest and largest[1] > 0 else None


def _excused_view(case: Case, bound: str = "exact") -> dict:
    """The rate that a case excuses, and what its demands would send without failures."""
    if case.kind == "max_scale":
        offer = case.offer
        excused, offered = offer.excused.amount, offer.offered.amount
    else:
        excused, offered = case._total("excused"), case._total("offered")
    whole = offered + excused
    return {
        "value": _exact(excused, case.rate_unit),
        "of": _exact(whole, case.rate_unit),
        "bound": bound,
    }


def _excused_text(view: Mapping) -> str:
    return _excused_amount(view["value"], view["bound"], view["of"])


def _excused_amount(
    value: Mapping, bound: str | None = None, whole: Mapping | None = None
) -> str:
    amount = _amount(value)
    shown = _exact_bound_text(amount) if bound == "at_least" else _number(amount)
    prefix = "at least " if bound == "at_least" else ""
    unit = value["unit"]
    of = "" if whole is None else f" of {_number(_amount(whole))}"
    return f"{prefix}{shown}{of} {_unit_text(tuple(unit) if isinstance(unit, list) else unit)}"


def _delivery(case: Case) -> dict:
    """What one case offered, delivered and lost over all its demands."""
    return delivery_view(
        case._total("offered"), case._total("delivered"), case.rate_unit
    )


def delivery_view(offered: Fraction, delivered: Fraction, unit: str) -> dict:
    lost = offered - delivered
    return {
        "offered": _exact(offered, unit),
        "delivered": _exact(delivered, unit),
        "lost": _exact(lost, unit),
        "lost_share": _exact(lost / offered) if offered else None,
    }


def _amount(value: Mapping) -> Fraction:
    from netlab_model import read_fraction

    return read_fraction(value["exact"])


def _delivery_texts(readings: Sequence[Mapping]) -> list[tuple[str, str]]:
    """Write what each case delivered and offered, comparable over all cases."""
    amounts = [
        _amount(reading[name])
        for reading in readings
        for name in ("delivered", "offered")
    ]
    texts = iter(_in_order(amounts, 6))
    return list(zip(texts, texts, strict=True))


def _delivered_text(reading: Mapping, delivered: str, offered: str) -> str:
    of = f" of {offered}" if _amount(reading["lost"]) else ""
    return f"{delivered}{of} {reading['delivered']['unit']}"


def delivery_lines(readings: Sequence[Mapping]) -> list[str]:
    """Write what cases, sites or demands that stand in one list delivered."""
    lines = []
    for reading, texts in zip(readings, _delivery_texts(readings), strict=True):
        line = f"delivered {_delivered_text(reading, *texts)}"
        if _amount(reading["lost"]):
            line += f" (lost {_percent(_amount(reading['lost_share']))})"
        lines.append(line)
    return lines


def loss_cause(path: Fraction, capacity: Fraction, unit: str) -> str | None:
    """Say why traffic was lost: for lack of a path, of capacity, or how much for each."""
    if path and capacity:
        first, second = _in_order([path, capacity], 6)
        return f"{first} {unit} without a path, {second} {unit} for lack of capacity"
    return "no path" if path else "not enough capacity" if capacity else None


def _broken_views(outcome: Outcome, study: StaticStudy) -> list[dict]:
    """Each limit that some case of the study breaks."""
    limits, views = outcome._limits, []
    percentile = delay_percentile(study.judged_cases[0].model, outcome.name)
    for bound, key in dict.fromkeys(
        (row["bound"], row.get("key")) for row in study._violations
    ):
        time = study.judged_cases[0].time_unit
        unit = limit_unit(bound, outcome.rate_unit, time)
        views.append(limit_view(limits[bound, key], unit, percentile))
    return views


def _placement_reference_label(case: Case, *, labelled: bool = False) -> str:
    """What the text calls the case that the others are compared with.

    A state of planned work gives its name, or is the control of a text ``labelled``
    with that name.
    """
    if case.state:
        return "control" if labelled else calm_label(case.state)
    if case.kind == "placement" and (
        case.failure is not None or case.state or _lost(case)
    ):
        return "control"
    return "healthy"


def _calm_fact(label: str) -> str:
    """The same for a fact, whose name says it after the reading."""
    return "without failures" if label in ("control", "healthy") else label


def _no_reference(label: str, what: str, reason: str) -> str:
    """Say why the reference case has no reading."""
    told = f"{label} {what}" if label in ("control", "healthy") else f"{what} {label}"
    return f"no {told}: {reason}"


def _verdict_text(study: StaticStudy, *, labelled: bool = False) -> str:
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
            label = _placement_reference_label(judged[0], labelled=labelled)
            place = {"control": "in the control", "healthy": "in the healthy reference"}
            return f"{verdict} {place.get(label, label)} ({count})"
        return f"{verdict} in {lost if broken else draws} of {draws} draws"
    if len(judged) == 1:
        return verdict
    count = len(broken) if broken else len(judged)
    return f"{verdict} in {count} of {len(judged)} cases"


def _verdict_facts(study: StaticStudy, label: str | None) -> list[dict]:
    """The verdict of a study with the number of its cases or draws that it is about."""
    judged, broken = study.judged_cases, study.violated_cases
    verdict = "Violated" if broken else "Held"
    if study.iterations is None:
        found = len(broken) if broken else len(judged)
        cases = _count(found, len(judged), "cases") if len(judged) > 1 else None
        return [_fact(label, verdict, count=cases)]
    lost = int(sum(case.weight for case in broken))
    if not study.iterations or (broken and broken[0].index == 0):
        named = study.state and label is None
        verdict += f" {calm_label(study.state) if named else 'without failures'}"
    if not study.iterations:
        return [_fact(label, verdict, count=_count(None, 0, "draws"))]
    found = lost if broken else study.iterations
    return [_fact(label, verdict, count=_count(found, study.iterations, "draws"))]


def _limit_facts(view: Mapping) -> list[dict]:
    """What a limit allows, and how much of the traffic has to arrive within a delay."""
    chosen = f" for {view['demands']}" if view["demands"] else ""
    limit = view["limit"]
    text = _limit_amount(_amount(limit), limit["unit"])
    facts = [_fact(f"{view['bound']}{chosen}", {**limit, "text": text})]
    if view["delay_percentile"] is not None:
        percent = _amount(view["delay_percentile"])
        needed = _written(percent / 100, f"{_number(percent)}%")
        bound = "exact" if percent == 100 else "at_least"
        facts.append(_fact("Needed in time", needed, bound=bound))
    return facts


def _limits_text(outcome: Outcome, study: StaticStudy) -> str:
    """Whether a study keeps its limits, and which of them it breaks."""
    text = _verdict_text(study, labelled=len(outcome.static_studies) > 1)
    if not study.violated_cases:
        return text
    return f"{text}: {', '.join(map(limit_text, _broken_views(outcome, study)))}"


def _in_time_text(
    within: Fraction | tuple[Fraction, Fraction],
    offered: Fraction,
    unit: str,
) -> str:
    from netlab_model import fraction_text

    endpoints = within if isinstance(within, tuple) else (within,)
    amount = " to ".join(fraction_text(end) for end in endpoints)
    return f"{amount} of {fraction_text(offered)} {unit}"


def _delay_reading_text(delay: Delay, unit: str) -> str:
    from netlab_model import fraction_text

    assert delay.within is not None and delay.offered is not None
    group = "" if delay.demands is None else f" for {delay.demands}"
    if isinstance(delay.within, tuple):
        low, high = delay.within
        amount = low.amount, high.amount
    else:
        amount = delay.within.amount
    return (
        f"{_in_time_text(amount, delay.offered.amount, unit)}{group} "
        f"within {fraction_text(delay.limit.amount)} {delay.limit.unit}"
    )


def _delay_text(
    study: StaticStudy, view: Mapping, held: bool, *, labelled: bool
) -> str:
    case, delay = study.worst_delay_case, study.worst_delay
    assert case is not None and delay is not None
    said = _delay_reading_text(delay, case.rate_unit)
    # A broken limit is named with this share already.
    percent = delay_percentile(case.model, case.question)
    if held and percent != 100:
        said += f", at least {_number(percent)}% needed"
    if len(study.judged_cases) == 1:
        return f" · {said}"
    causes = _case_causes(case, view, labelled=labelled)
    known = "worst" if _answered(study) is None else "worst answered"
    if isinstance(study.least_delay_share, tuple):
        known = "delay bound"
    return f" ({known}: case {view['ref']['offset']}, {causes}; {said})"


def _fact(
    label: str | None,
    value: Mapping | Sequence[Mapping] | str | int | None = None,
    *,
    metric: str | None = None,
    bound: str | None = None,
    of: Mapping | None = None,
    share: Mapping | None = None,
    count: Mapping | None = None,
    interval: Mapping | None = None,
    at: Mapping | None = None,
    case: Mapping | None = None,
    message: str | None = None,
) -> dict:
    """A value of an answer with its name, for a page that writes it in its own way.

    ``metric`` is the metric that the value belongs to, whose name then is the label.
    ``value`` is a number with its unit, or the state that stands for it. ``of`` is the
    whole that it is a part of, ``share`` that part of the whole, ``count`` the cases or draws behind it, and ``interval``
    the interval of its probability with the level. ``at`` is a number that the label
    names, ``case`` the case or run that has the value, and ``message`` explains it.
    """
    return {
        "label": label,
        "metric": metric,
        "value": value,
        "bound": bound,
        "of": of,
        "share": share,
        "count": count,
        "interval": interval,
        "at": at,
        "case": case,
        "message": message,
    }


def _count(count: int | None, total: int | None, kind: str) -> dict:
    """So many of a ``total``, or only one of the two. ``kind`` is what is counted."""
    return {"count": json_value(count), "total": json_value(total), "kind": kind}


def _answered(study: StaticStudy) -> dict | None:
    """How many cases have an answer, if some that have a weight have none.

    A largest or least value over the others is only a bound then.
    """
    from ._failure_list import case_reading

    judged = study.judged_cases
    if all(case.failure is None for case in judged):
        return None
    known, total = answered_cases((case.weight, case_reading(case)) for case in judged)
    return None if known == total else _count(known, total, "cases answered")


def _answered_text(some: Mapping) -> str:
    return f"{some['count']} of {some['total']} {some['kind']}"


def _written(value: Fraction, text: str, unit: str | None = None) -> dict:
    """A number whose text a page takes over, because it is no share or volume."""
    return {**_exact(value, unit), "text": text}


def _case_place(case: Case, offset: int, study: int | None) -> dict:
    """The number of a case in the answer, and where a page finds it.

    Without a ``study`` nothing opens the case, as those of a ``max_flow`` question.
    """
    position = None if study is None else case.index
    return {"number": offset, "study": study, "case": position, "run": None}


def _study_of(case: Case, studies: Sequence[StaticStudy]) -> int:
    return next(
        place
        for place, study in enumerate(studies)
        if any(one is case for one in study.judged_cases)
    )


@dataclass(frozen=True)
class _AnswerLine:
    """A line of an answer in words, and its ``facts`` for a page that shows no lines.

    ``more`` has the lines that follow it and belong to the same facts.
    """

    text: str
    name: str | None = None
    capitalize: bool = True
    facts: Sequence[dict] = ()
    more: Sequence[str] = ()

    def plain(self) -> list[str]:
        first = f"{self.name}: {self.text}" if self.name is not None else self.text
        return [first, *self.more]

    def screen(self) -> dict:
        return {
            "text": " · ".join([self.text, *self.more]),
            "name": self.name,
            "capitalize": self.capitalize,
            "facts": list(self.facts),
        }


def _draw_losses(
    outcome: Outcome, study: StaticStudy, report: Mapping
) -> tuple[dict | None, list[_AnswerLine]]:
    from .metrics.losses import study_losses

    try:
        losses = study_losses(outcome, study, report.get("significance"))
    except ValueError as error:
        # The line of a study with listed cases gives this reason already.
        facts = [_fact(None, "Not calculated", metric="loss_probability")]
        line = _AnswerLine(f"no shares of draws: {error}", facts=facts)
        text = [line] if study.iterations else []
        return {"unavailable": str(error)}, text
    if losses is None:
        return None, []
    view = losses_view(losses, report.get("bw_levels") or (_LEVEL,))
    if losses.basis == "cases":
        # That line also says it all if there is one case or none loses.
        several = len(study.judged_cases) > 1
        rates = [losses.classes[0].loss_probability, losses.violation_rate]
        if not several or not any(rate is not None and rate.share for rate in rates):
            return view, []
    return view, [
        _AnswerLine(
            row["text"],
            capitalize=kind == "classes",
            facts=_class_facts(row, losses.significance)
            if kind == "classes"
            else [
                *_limit_facts(row),
                _fact(
                    "Violated",
                    _plain_share(row["violation_rate"]),
                    **_share_facts(row["violation_rate"], losses.significance),
                ),
            ],
        )
        for kind in ("classes", "limits")
        for row in view[kind]
    ]


def _share_facts(view: Mapping, significance: float | None) -> dict:
    """What stands behind a share of draws. An exact chance has nothing of this."""
    from netlab_model import read_fraction

    if view["basis"] == "cases":
        return {}
    interval = None
    if view["interval"] is not None and significance is not None:
        level = 1 - read_fraction(str(significance))
        interval = {
            **{
                side: {"exact": None, "approx": view["interval"][side], "unit": None}
                for side in ("low", "high")
            },
            "level": _written(level, confidence_text(significance)),
        }
    count = _count(view["count"], view["draws"], "draws")
    return {"count": count, "interval": interval}


def _class_facts(view: Mapping, significance: float | None) -> list[dict]:
    share = view["loss_probability"]
    draws = share["basis"] == "draws"
    all_draws = _count(None, share["draws"], "draws") if draws else None
    facts = [
        _fact(
            None,
            _plain_share(share),
            metric="loss_probability",
            **_share_facts(share, significance),
        )
    ]
    if _amount(share):
        if view["lost_volume_ratio"] is not None:
            volume = view["lost_volume_ratio"]
            facts.append(
                _fact(None, volume, metric="lost_volume_ratio", count=all_draws)
            )
        at = "in {} of draws" if draws else "with chance {}"
        offering = (
            _count(None, view["offering_draws"], "draws with demand") if draws else None
        )
        facts += [
            _fact(
                f"Delivered {at.format(level_text(row['probability']))}",
                row["share"],
                bound="at_least",
                count=offering,
                at=_level(row["probability"]),
            )
            for row in view["satisfied_demand"]
            if row["share"] is not None
        ]
    if view["priority"] is not None:
        facts = [
            _fact("Priority", view["priority"]),
            *facts,
            *_bandwidth_facts(view, all_draws),
        ]
    return facts


def _plain_share(view: Mapping) -> dict:
    return {name: view[name] for name in ("exact", "approx", "unit")}


def _level(probability: float) -> dict:
    from netlab_model import read_fraction

    return _written(read_fraction(str(probability)), level_text(probability))


def _bandwidth_facts(view: Mapping, count: Mapping | None) -> list[dict]:
    from .metrics.model import DRAWN_DEMAND

    if view.get("area") is None:
        why = view.get("unavailable")
        if why in (None, DRAWN_DEMAND):
            return []
        return [_fact("BAC", "Not calculated", message=why)]
    share = view["bandwidth_shares"][0]["share"]
    return [
        _fact(f"BW@{_LEVEL * 100:g}", share, count=count, at=_level(_LEVEL)),
        _fact("BAC", view["area"], count=count),
    ]


def _placement_facts(
    outcome: Outcome, study: StaticStudy, view: Mapping, place: int
) -> list[dict]:
    """The limits, what arrives without failures, the largest loss, and the curve.

    ``place`` is the place of the study in the answer. The case with the largest loss
    need not deliver the least, since the demand can vary, nor have the least in time.
    So each such case has a name of its own, and its other numbers follow it.
    """

    def case(ref: Mapping) -> dict:
        found = {"number": ref["offset"], "study": place, "case": ref["index"]}
        return {**found, "run": None}

    def lost(reading: Mapping) -> Mapping | str:
        return reading["lost_share"] or "No traffic"

    def whole(reading: Mapping) -> Mapping | None:
        return reading["offered"] if _amount(reading["lost"]) else None

    facts, some = [], _answered(study)
    judged = study.judged_cases
    if view["verdict"] is not None:
        facts += _verdict_facts(study, "Limits")
        for limit in _broken_views(outcome, study):
            facts += _limit_facts(limit)
    if (delay := view["worst_delay"]) is not None:
        named = {
            **delay,
            "bound": "max_delay",
            "delay_percentile": _exact(_needed_in_time(study), "%"),
        }
        facts += [one for one in _limit_facts(named) if one not in facts]
        chosen = f" for {delay['demands']}" if delay["demands"] else ""
        within, offered = delay["within"], delay["offered"]
        if len(judged) > 1:
            least = study.least_delay_share
            assert least is not None
            bounded = isinstance(least, tuple)
            if isinstance(least, tuple) and some:
                share = _exact(least[1])
            elif isinstance(least, tuple):
                share = [
                    _written(end, text)
                    for end, text in zip(least, _percents(least), strict=True)
                ]
            else:
                share = _exact(least)
            facts += [
                # A case without an answer can have less in time.
                _fact(
                    f"Least in time{'' if bounded else chosen}",
                    share,
                    bound="at_most" if some else None if bounded else "exact",
                    count=some,
                    case=case(delay["ref"]),
                ),
                _fact("In time in this case", within, of=offered),
            ]
        else:
            facts.append(_fact(f"Delivered in time{chosen}", within, of=offered))
    if "healthy_reason" in view:
        facts.append(_fact(None, "Not calculated", metric="loss_healthy"))
    elif (healthy := view["healthy"]) is not None and judged:
        several = len(outcome.static_studies) > 1
        label = _placement_reference_label(judged[0], labelled=several)
        said = {"control": "in the control", "healthy": "without failures"}
        metric = "loss_works" if study.state else "loss_healthy"
        facts += [
            _fact(
                f"Delivered {said.get(label, label)}",
                healthy["delivered"],
                of=whole(healthy),
            ),
            _fact(None, lost(healthy), metric=metric),
        ]
    if (worst := view["worst"]) is not None:
        # A case without an answer can lose more.
        known, largest = view["complete"], "Largest loss"
        if view["loses_traffic"]:
            facts += [
                _fact(
                    largest,
                    worst["lost"],
                    share=worst["lost_share"],
                    bound="exact" if known else "at_least",
                    count=None if known else some,
                    case=case(worst["ref"]),
                ),
                _fact(
                    "Delivered in this case", worst["delivered"], of=worst["offered"]
                ),
            ]
        else:
            value = worst["lost"] if known else "Not calculated"
            facts.append(_fact(largest, value, count=None if known else some))
    elif view["complete"] is False:
        facts.append(_fact("Largest loss", "Not calculated", count=some))
    if (excused := view["largest_excused"]) is not None:
        facts.append(
            _fact(
                None,
                excused["value"],
                of=excused["of"],
                metric="largest_excused",
                bound=excused["bound"],
                count=some,
                case=case(excused["ref"]),
            )
        )
    draws = study.iterations
    return [
        *facts,
        *_bandwidth_facts(
            view, None if draws is None else _count(None, draws, "draws")
        ),
    ]


def _needed_in_time(study: StaticStudy) -> Fraction:
    reference = study.judged_cases[0]
    return delay_percentile(reference.model, reference.question)


def _placement_cases(
    study: StaticStudy,
) -> tuple[bool, list[Case], list[Case], Case | None]:
    from .results import _takes_nothing

    reference, *_ = judged = study.judged_cases
    healthy = _takes_nothing(reference._study, reference.index)
    weighted = [case for case in judged if case.weight > 0]
    answered = [case for case in weighted if case.failure is None]
    worst = (
        max(answered, key=_lost, default=None)
        if study.name is not None or not healthy
        else None
    )
    return healthy, weighted, answered, worst


def _placement_study(
    outcome: Outcome, study: StaticStudy, offsets: Mapping[int, int]
) -> tuple[dict, str]:
    from ._draws import draws_demand
    from .metrics.model import DRAWN_DEMAND, _placement_availability

    reference, *_ = judged = study.judged_cases
    healthy_state, weighted, answered, case = _placement_cases(study)
    view: dict = {
        **_fields(study, "name", "state"),
        "iterations": _integer(study.iterations),
        "judged_case_count": len(judged),
        "verdict": None,
        "violated": None,
        "worst_delay": None,
        "healthy": None,
        "worst": None,
        "complete": None,
        "loses_traffic": None,
        "excuses_traffic": None,
        "largest_excused": None,
        "unanswered_case_count": sum(case.failure is not None for case in judged),
        "bandwidth_shares": [],
        "area": None,
    }
    parts = []
    several = len(outcome.static_studies) > 1
    if outcome.verdict is not None:
        text = _limits_text(outcome, study)
        broken = study.violated_cases
        view["verdict"] = "violated" if broken else "held"
        view["violated"] = {
            "healthy_reference": healthy_state
            and bool(broken)
            and broken[0].index == 0,
            "case_count": len(broken),
            "weight": _exact(Fraction(sum(case.weight for case in broken))),
        }
        delayed, delay = study.worst_delay_case, study.worst_delay
        if delayed is not None and delay is not None:
            causes, omitted = _cause_preview(delayed.causes)
            view["worst_delay"] = worst_delay = {
                "ref": _case_ref(delayed, offsets[id(delayed)]),
                "causes": causes,
                "causes_omitted": omitted,
                **_fields(delay, "key", "demands", "limit", "within", "offered"),
            }
            text += _delay_text(study, worst_delay, not broken, labelled=several)
        parts.append(text)
    named = study.name is not None
    label = _placement_reference_label(reference, labelled=several)
    # A replayed table can come from a network with failures.
    counts = named or not healthy_state
    worst = None if case is None else _delivery(case)
    if reference.failure is not None:
        compared = [] if worst is None else [worst]
        view["healthy_reason"] = reason = reference.failure.message
        parts.append(_no_reference(label, "delivery", reason))
    elif healthy_state:
        view["healthy"] = healthy = _delivery(reference)
        compared = [healthy] if worst is None else [healthy, worst]
        text = _delivery_texts(compared)[0]
        parts.append(f"{label} {_delivered_text(healthy, *text)}")
    else:
        compared = [] if worst is None else [worst]
    if not counts:
        if reference.failure is None and reference._total("excused"):
            view["excuses_traffic"] = True
            view["largest_excused"] = largest = {
                "ref": _case_ref(reference, offsets[id(reference)]),
                **_excused_view(reference),
            }
            parts.append(f"{_excused_text(largest)} excused")
        return view, " · ".join(parts)

    if case is not None and worst is not None:
        causes, omitted = _cause_preview(case.causes)
        offset = offsets[id(case)]
        view["worst"] = {
            "ref": _case_ref(case, offset),
            **worst,
            "weight": _exact(Fraction(case.weight)),
            "weight_kind": case.weight_kind,
            "causes": causes,
            "causes_omitted": omitted,
        }
        # The worst case is known only when every case that counts has an answer.
        view["complete"] = complete = len(answered) == len(weighted)
        view["loses_traffic"] = loses = _amount(worst["lost"]) > 0
        excused = placement_excused(study)
        view["excuses_traffic"] = excused is not None
        if loses:
            known = "worst" if complete else "worst answered"
            lost = _percent(_amount(worst["lost_share"]))
            shown, _ = _delivery_texts(compared)[-1]
            parts.append(f"{known} {shown} (lost {lost}), case {offset}")
        else:
            answer = "" if complete else "answered "
            offered = "" if excused is None else "offered "
            parts.append(f"no {answer}case loses {offered}traffic")
        if excused is not None:
            other, _ = excused
            offset = offsets[id(other)]
            view["largest_excused"] = largest = {
                "ref": _case_ref(other, offset),
                **_excused_view(other, "exact" if complete else "at_least"),
            }
            parts.append(f"most excused {_excused_text(largest)}, case {offset}")
    elif named and (some := _answered(study)) is not None:
        # The healthy delivery alone would read as the whole answer.
        view["complete"] = False
        parts.append(_answered_text(some))
    if not named:
        return view, " · ".join(parts)
    if draws_demand(reference):
        # The lines of the draws compare each with its own offer.
        view["unavailable"] = DRAWN_DEMAND
        return view, " · ".join(parts)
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
        parts.append(f"BW@{_LEVEL * 100:g} {_shares([share])[0]}")
        parts.append(f"BAC {_shares([area])[0]}")
    return view, " · ".join(parts)


def _percents(values: Sequence[Fraction | float]) -> list[str]:
    """Write shares that a reader compares as percents, and keep them apart."""
    texts = _shares([100 * value for value in values], 1, 100)
    return [
        f"{100 * int(value) if value in (0, 1) else text}%"
        for value, text in zip(values, texts, strict=True)
    ]


def confidence_text(significance: float) -> str:
    from netlab_model import read_fraction

    return _part_text(1 - read_fraction(str(significance)), 4)


def share_parts(view: Mapping, significance: float | None) -> tuple[str, str | None]:
    """Write a share of draws, and its interval if the author stated a significance."""
    interval = view["interval"]
    if interval is None or significance is None:
        return _percents([_amount(view)])[0], None
    share, low, high = _percents([_amount(view), interval["low"], interval["high"]])
    return share, f"{low} to {high}"


def share_text(view: Mapping, significance: float | None) -> str:
    share, interval = share_parts(view, significance)
    if view["basis"] == "cases":
        return f"with chance {share}"
    if interval is None or significance is None:
        return f"in {share} of draws"
    return f"in {share} of draws ({confidence_text(significance)} interval {interval})"


def share_view(share: EventShare) -> dict:
    """Give a share with its counts, which a share of exact chances does not have."""
    from .metrics.losses import CaseShare

    if isinstance(share, CaseShare):
        counts = {"basis": "cases", "count": None, "draws": None}
        return {**counts, **_exact(share.share), "interval": None}
    interval = share.interval
    return {
        "basis": "draws",
        "count": share.count,
        "draws": share.draws,
        **_exact(share.share),
        "interval": None
        if interval is None
        else dict(zip(("low", "high"), interval, strict=True)),
    }


def limit_view(limit: QuestionLimit, unit: str | None, percentile: Fraction) -> dict:
    """``percentile`` is the question's own. It has a meaning for a limit of the delay."""
    delay = limit.bound == "max_delay"
    return {
        "bound": limit.bound,
        "key": limit.key,
        "demands": limit_label(limit),
        "limit": _exact(Fraction(limit.limit), unit),
        "delay_percentile": _exact(percentile, "%") if delay else None,
    }


def _limit_amount(value: Fraction, unit: str | None) -> str:
    return f"{_number(value)} {unit}" if unit else f"{_number(100 * value)}%"


def limit_text(view: Mapping) -> str:
    """Name a limit by its field, its threshold and what it selects.

    The threshold is written in full, so that close limits read differently. A limit
    of the delay also says how much of the traffic has to arrive within it.
    """
    amount = _limit_amount(_amount(view["limit"]), view["limit"]["unit"])
    chosen = view["demands"]
    if view["delay_percentile"] is not None:
        percent = _amount(view["delay_percentile"])
        least = "" if percent == 100 else "at least "
        chosen = f"{least}{_number(percent)}% of {chosen or 'the traffic'}"
    return f"{view['bound']} {amount}{f' for {chosen}' if chosen else ''}"


def beside_limit(value: Fraction, limit: Fraction, unit: str | None) -> str:
    """Write what a case has, with the digits that tell it from the limit.

    A value at the limit reads as the limit does, which is written in full.
    """
    if value == limit:
        return _limit_amount(value, unit)
    if unit:
        return f"{_in_order([value, limit], 6)[0]} {unit}"
    return f"{_in_order([100 * value, 100 * limit, 0, 100], 6)[0]}%"


def level_text(probability: float) -> str:
    from netlab_model import read_fraction

    return _part_text(read_fraction(str(probability)), 4)


def _class_text(view: Mapping, significance: float | None) -> str:
    who = "" if view["priority"] is None else f"priority {view['priority']}: "
    text = f"{who}traffic lost {share_text(view['loss_probability'], significance)}"
    losing = _amount(view["loss_probability"]) > 0
    if losing and view["lost_volume_ratio"] is not None:
        volume = _percents([_amount(view["lost_volume_ratio"])])[0]
        text += f", {volume} of the offered volume"
    satisfied = [row for row in view["satisfied_demand"] if row["share"] is not None]
    if losing and satisfied:
        shares = _percents([_amount(row["share"]) for row in satisfied])
        (first, *others) = (
            (level_text(row["probability"]), share)
            for row, share in zip(satisfied, shares, strict=True)
        )
        text += (
            f" · {first[0]} of draws with positive demand deliver at least "
            f"{first[1]} of their demand"
            if view["loss_probability"]["basis"] == "draws"
            else f" · cases with positive demand deliver at least {first[1]} of it with "
            f"chance {first[0]}"
        )
        text += "".join(f", {level} at least {share}" for level, share in others)
    if view["priority"] is not None and view["area"] is not None:
        share = _shares([view["bandwidth_shares"][0]["share"]["approx"]])[0]
        text += f" · BW@{_LEVEL * 100:g} {share}"
        text += f" · BAC {_shares([_amount(view['area'])])[0]}"
    return text


def losses_view(losses: PlacementLosses, levels: Iterable[float]) -> dict:
    """Give how often and how much the draws lose, for each priority and limit.

    ``levels`` are the shares of the draws whose satisfied demand the view states.
    """

    def group(row: ClassLosses) -> dict:
        known = [found for found in row.satisfied_demand.values() if found is not None]
        view: dict = {
            "priority": row.priority,
            "demand_count": len(row.demands),
            "loss_probability": share_view(row.loss_probability),
            "lost_volume_ratio": None
            if row.lost_volume_ratio is None
            else _exact(row.lost_volume_ratio),
            "satisfied_demand": [
                {
                    "probability": level,
                    "share": None if share is None else _exact(share),
                }
                for level in levels
                for share in [row.satisfied_at(level)]
            ],
            "least_satisfied_demand": None if not known else _exact(min(known)),
            # The draws in which the class offers traffic, for the satisfied demand.
            "offering_draws": None
            if losses.basis == "cases" or row._satisfied is None
            else row._satisfied.draw_count,
            "area": None if row.area is None else _exact(row.area),
            "bandwidth_shares": []
            if row.bandwidth is None
            else [
                {
                    "probability": _LEVEL,
                    "share": json_value(row.bandwidth._bw_at(_LEVEL)),
                }
            ],
        }
        return {**view, "text": _class_text(view, losses.significance)}

    def limit(row: LimitLosses) -> dict:
        view = {
            **limit_view(row.limit, row.unit, losses.delay_percentile),
            "covers": None if row.demands is None else list(row.demands),
            "violation_rate": share_view(row.violation_rate),
        }
        rate = share_text(view["violation_rate"], losses.significance)
        return {**view, "text": f"{limit_text(view)} broken {rate}"}

    rate = losses.violation_rate
    return {
        "basis": losses.basis,
        "draws": losses.draws,
        "significance": losses.significance,
        "classes": [group(row) for row in losses.classes],
        "limits": [limit(row) for row in losses.limits],
        "violation_rate": None if rate is None else share_view(rate),
    }


def _drawn_kinds(scales: Sequence[Mapping]) -> dict[tuple, list[str]]:
    kinds: dict[tuple, list[str]] = {}
    for scale in scales:
        kinds.setdefault((scale["distribution"], scale["sigma"]), []).append(
            scale["address"]
        )
    return kinds


def drawn_text(scales: Sequence[Mapping]) -> str | None:
    """Say which demand is uncertain, and how much."""
    parts = []
    for (distribution, sigma), names in _drawn_kinds(scales).items():
        who = ", ".join(names) if len(names) <= 3 else f"{len(names)} records"
        parts.append(f"{who} {distribution}, sigma {_number(sigma)}")
    return "; ".join(parts) or None


def _drawn_facts(scales: Sequence[Mapping]) -> list[dict]:
    facts = []
    for (distribution, sigma), names in _drawn_kinds(scales).items():
        named = len(names) <= 3
        who = ", ".join(names) if named else "Uncertain demands"
        count = None if named else _count(len(names), None, "records")
        value = _written(sigma, _number(sigma))
        facts.append(_fact(f"{who} {distribution}, sigma", value, count=count))
    return facts


def _drawn_view(scales: Sequence[Mapping]) -> list[dict]:
    return [{**scale, "sigma": _exact(scale["sigma"])} for scale in scales]


def _lost(case: Case) -> Fraction:
    return case._total("offered") - case._total("delivered")


def _plan_gap(plan: LspPlan) -> Fraction:
    return plan.pair_requested.amount - plan.pair_planned.amount


def _short_plans(study: StaticStudy, offsets: Mapping[int, int]) -> dict:
    """The mesh demands whose LSPs are planned with less than was asked for.

    They are those of the case with the largest gap of one plan.
    """
    judged = study.judged_cases
    answered = [case for case in judged if case.failure is None and case._has_lsp_plans]
    kept = [(case, plans) for case in answered if (plans := case.lsp_plans)]
    view: dict = {
        "recorded": bool(kept) if answered else None,
        "case_count": 0,
        "ref": None,
        "count": 0,
        "largest": [],
        "text": None,
    }
    if answered and not kept:
        view["text"] = (
            "plans of the LSPs not recorded: StaticSelection(plan=True) in outputs "
            "shows those below demand"
        )
    rows = [
        (case, short)
        for case, plans in kept
        if (short := [plan for plan in plans if _plan_gap(plan) > 0])
    ]
    if not rows:
        return view
    case, short = max(rows, key=lambda row: max(map(_plan_gap, row[1])))
    short.sort(key=_plan_gap, reverse=True)
    plan = short[0]
    planned, asked = _in_order(
        [plan.pair_planned.amount, plan.pair_requested.amount], 6
    )
    text = (
        f"plan below demand: {plan.demand}, {', '.join(plan.sources)} to "
        f"{plan.destination}, {planned} of {asked} {case.rate_unit} for the pair, "
        f"{plan.lsps_up} of {plan.lsps} LSPs up"
    )
    offset = offsets[id(case)]
    if len(judged) > 1:
        text += f", case {offset}"
    if (some := _answered(study)) is not None:
        text += f", {_answered_text(some)}"
    if len(short) > 1:
        text += f" (largest gap of {len(short)})"
    return {
        **view,
        "case_count": len(rows),
        "ref": _case_ref(case, offset),
        "count": len(short),
        "largest": [
            {
                **_fields(plan, "demand", "destination", "lsps", "lsps_up"),
                "sources": list(plan.sources),
                "pair_requested": _exact(plan.pair_requested.amount, case.rate_unit),
                "pair_planned": _exact(plan.pair_planned.amount, case.rate_unit),
            }
            for plan in short[:_ROWS]
        ],
        "text": text,
    }


def _plan_facts(study: StaticStudy, short: Mapping, place: int) -> list[dict]:
    """The plans of the case with the largest gap among those with an answer."""
    if not short["recorded"]:
        return [_fact("LSP plans", "Not recorded")]
    plan, ref = short["largest"][0], short["ref"]
    found = {"number": ref["offset"], "study": place, "case": ref["index"], "run": None}
    several = len(study.judged_cases) > 1
    here = " in this case" if several else ""
    return [
        _fact(
            "LSP plans below demand",
            short["count"],
            count=_answered(study),
            case=found if several else None,
        ),
        _fact(
            f"Planned{here} for {plan['demand']}",
            plan["pair_planned"],
            of=plan["pair_requested"],
        ),
        _fact(f"Up{here}", count=_count(plan["lsps_up"], plan["lsps"], "LSPs")),
    ]


def _placement_studies(
    outcome: Outcome, report: Mapping
) -> Iterator[tuple[dict, str | None, list[_AnswerLine]]]:
    """Each study with its label, if the question has several, and its answer."""
    offsets = {id(case): offset for offset, case in enumerate(outcome.cases)}
    several = len(outcome.static_studies) > 1
    for place, study in enumerate(outcome.static_studies):
        view, line = _placement_study(outcome, study, offsets)
        label = _study_label(study.name, study.state).strip() if several else None
        view["draw_losses"], lines = _draw_losses(outcome, study, report)
        view["short_plans"] = short = _short_plans(study, offsets)
        answer = [
            _AnswerLine(line, facts=_placement_facts(outcome, study, view, place))
        ]
        if short["text"]:
            facts = _plan_facts(study, short, place)
            answer.append(_AnswerLine(short["text"], facts=facts))
        yield view, label, [*answer, *lines]


def _placement(outcome: Outcome, report: Mapping) -> dict:
    studies, text = [], []
    for view, label, lines in _placement_studies(outcome, report):
        studies.append(view)
        text.extend(
            f"{label}: {said}" if label else said
            for line in lines
            for said in line.plain()
        )
    drawn = drawn_text(outcome.drawn_scales)
    if drawn is not None:
        text.append(f"uncertain demand: {drawn}")
    return {
        "drawn_scales": _drawn_view(outcome.drawn_scales),
        "studies": studies,
        "text": text,
    }


# Maximum scale and flow


def _fit(worst: Case | None) -> str:
    """What the search established: which multiples of the offer fit."""
    if worst is None or worst.stop_reason == "unbounded":
        return "every_multiple"
    if worst.scale is None:
        return "none"
    return "at_least" if worst.stop_reason in _SEARCH_LIMITS else "largest"


def _scale_text(worst: Case | None) -> str:
    fit = _fit(worst)
    if worst is None:
        return "every multiple fits"
    if worst.scale is None:
        return scale_stop_text(worst, local=False)
    limit = f" ({worst.stop_reason})" if worst.stop_reason in _SEARCH_LIMITS else ""
    least = "at least " if fit == "at_least" else ""
    from ._bottleneck import case_scale_digits

    shown = (
        _exact_bound_text(worst.scale)
        if fit == "at_least"
        else scale_quantity(worst.scale, case_scale_digits(worst))["text"]
    )
    return f"scale {least}{shown}{limit}"


def _scale_view(case: Case | None, offsets: Mapping[int, int]) -> dict:
    view: dict = {"fit": _fit(case), "worst": None}
    if case is not None:
        causes, omitted = _cause_preview(case.causes)
        view["worst"] = {
            "ref": _case_ref(case, offsets[id(case)]),
            "factor": json_value(case.scale),
            **_fields(case, "bound", "stop_reason"),
            "causes": causes,
            "causes_omitted": omitted,
        }
    return view


_NO_BOUNDARY = {
    "one-place": "the network stands in one place",
    "no-boundary-found": "no boundary with mandatory traffic was found",
    "demands-unavailable": "the record does not give the demands",
    "boundaries-ruled-out": "no boundary between places rules out the next step",
}


def boundary_name(boundary: Mapping) -> str:
    """Name a side of a boundary by its place with the most capacity across.

    A side of two places is named by both.
    """
    count = boundary["place_count"]
    if count <= 2:
        name = " and ".join(boundary["places"])
    else:
        name = f"{boundary['places'][0]} and {count - 1} more places"
    return f"{name}, {boundary['direction']}"


def bottleneck_lines(view: Mapping) -> list[str]:
    """Say what holds the healthy scale, or how far the closest boundary found is."""

    def amount(value: Mapping) -> Fraction:
        from netlab_model import read_fraction

        return read_fraction(value["exact"])

    boundary = view["boundary"]
    if boundary is None:
        return [f"bottleneck not established: {_NO_BOUNDARY[view['reason']]}"]
    unit, name = boundary["capacity"]["unit"], boundary_name(boundary)
    if view["status"] == "established":
        corridors = boundary["corridor_count"]
        capacity, needed = _in_order(
            map(amount, (boundary["capacity"], boundary["needed_next"])), 6
        )
        return [
            f"bottleneck proof: {name}, {corridors} corridor{'s' if corridors != 1 else ''}",
            f"{capacity} {unit} of capacity, {needed} needed at "
            f"{view['next_scale']['text']}",
        ]
    reason = view["reason"]
    crossing = []
    if boundary["needed"] is not None:
        crossing = [boundary["needed"], *filter(None, [boundary["load"]])]
    capacity, *crossed = _in_order(map(amount, [boundary["capacity"], *crossing]), 6)
    lines = [
        "bottleneck not established" + (f": {_NO_BOUNDARY[reason]}" if reason else ""),
        f"nearest: {name}: {capacity} {unit} of "
        f"capacity allow {boundary['limit']['text']}",
    ]
    if crossed:
        needed, *load = crossed
        lines.append(
            f"at {view['scale']['text']}: {needed} {unit} must cross"
            + "".join(f", {text} {unit} cross" for text in load)
        )
    return lines


def _boundary_facts(view: Mapping) -> list[dict]:
    """The same as ``bottleneck_lines``: names with values, for a page."""
    from netlab_model import read_fraction

    boundary, established = view["boundary"], view["status"] == "established"
    why = None if view["reason"] is None else f"{_NO_BOUNDARY[view['reason']]}."
    unknown = _fact(
        "Bottleneck",
        "Not established",
        message=why and f"{why[0].upper()}{why[1:]}",
    )
    if boundary is None:
        return [unknown]
    needed = boundary["needed_next" if established else "needed"]
    load = None if established or needed is None else boundary["load"]
    unit = boundary["capacity"]["unit"]
    amounts = [
        read_fraction(one["exact"])
        for one in (boundary["capacity"], needed, load)
        if one is not None
    ]
    # Their texts have as many digits as tell the capacity from what has to cross.
    capacity, *crossing = (
        _written(amount, f"{text} {unit}", unit)
        for amount, text in zip(amounts, _in_order(amounts, 6), strict=True)
    )
    name = boundary_name(boundary)
    at = view["next_scale" if established else "scale"]
    if established:
        facts = [
            _fact(
                "Boundary proving the limit",
                name,
                count=_count(boundary["corridor_count"], None, "corridors"),
            ),
            _fact("Capacity", capacity),
        ]
    else:
        facts = [
            unknown,
            _fact("Nearest boundary", name),
            _fact("Capacity", capacity),
            _fact(
                "Scale across the boundary",
                boundary["limit"],
                bound="at_most",
                message="The largest step of the scale at which the traffic that has to "
                "cross the boundary fits its capacity; other links can allow less.",
            ),
        ]
    return [
        *facts,
        *(
            _fact(f"{label} at scale {at['text']}", amount, at=at)
            for label, amount in zip(("Needed", "Load"), crossing, strict=False)
        ),
    ]


def bottleneck_facts(view: Mapping) -> list[dict]:
    """The facts of a bottleneck with their values as text, for the page of a case."""

    def text(fact: Mapping) -> str:
        value = fact["value"]
        said = value if isinstance(value, str) else value["text"]
        return f"up to {said}" if fact["bound"] == "at_most" else said

    return [
        {"label": fact["label"], "value": text(fact), "message": fact["message"]}
        for fact in _boundary_facts(view)
    ]


def _span(values: Mapping) -> str:
    """Write the least and the greatest of several numbers, or the one they share."""
    from netlab_model import read_fraction

    texts = _in_order(
        [read_fraction(values[side]["exact"]) for side in ("low", "high")], 6
    )
    return " to ".join(dict.fromkeys(texts))


def held_rows_text(group: Mapping) -> str:
    """Say how many rows of a study one boundary holds, and at which scales."""
    count, established = len(group["rows"]), group["established"]
    text = f"{group['name']}: limit {_span(group['limit'])} in {count} row"
    text += "" if count == 1 else "s"
    if established == count:
        return text
    if not established:
        return f"{text}, not established"
    return f"{text}, established in {established}"


def _unbounded_cases(study: StaticStudy) -> dict[str, tuple[Case, int]]:
    """One example and a count for each reason a case has no upper limit."""
    found: dict[str, tuple[Case, int]] = {}
    for case in study.judged_cases:
        if case.failure is None and case.stop_reason == "unbounded":
            reason = scale_stop(case)
            first, count = found.get(reason, (case, 0))
            found[reason] = first, count + 1
    return found


def _unbounded_notes(
    cases: Mapping[str, tuple[Case, int]],
    offsets: Mapping[int, int],
    study: int,
    label: str = "",
) -> list[_AnswerLine]:
    from ._screen_data import _reading_reason

    notes = []
    for _, (case, count) in sorted(cases.items(), reverse=True):
        if count == 1:
            causes, omitted = _cause_preview(case.causes)
            named = _case_causes(
                case,
                {"causes": causes, "causes_omitted": omitted},
                labelled=bool(label),
            )
            subject = f"case {offsets[id(case)]}{label}, {named}"
            counted: dict = {"case": _case_place(case, offsets[id(case)], study)}
        else:
            subject = f"{count} cases{label}"
            counted = {"count": _count(count, None, "cases")}
        reason = scale_stop_text(case, local=False)
        state = _reading_reason(scale_stop(case))["state"]
        notes.append(
            _AnswerLine(
                f"{subject}: {reason[0].lower()}{reason[1:]}",
                facts=[_fact(f"Scale{label}", state, **counted)],
            )
        )
    return notes


def _scale_excused(
    studies: Sequence[StaticStudy], offsets: Mapping[int, int]
) -> tuple[dict | None, list[_AnswerLine]]:
    """The case that excuses the most, since a scale of less traffic says less."""
    found = [one for study in studies if (one := scale_excused(study)) is not None]
    if not found:
        return None, []
    case, _ = max(found, key=lambda item: item[1])
    offset = offsets[id(case)]
    view = {"ref": _case_ref(case, offset), **_excused_view(case)}
    place = None
    if len(studies) == 1 and len(studies[0].judged_cases) == 1:
        text = f"{_excused_text(view)} excused at scale 1"
    else:
        label = _study_label(case.study, case.state) if len(studies) > 1 else ""
        place = _case_place(case, offset, _study_of(case, studies))
        text = f"most excused {_excused_text(view)} at scale 1, case {offset}{label}"
    fact = _fact(
        "Most traffic excused at scale 1", view["value"], of=view["of"], case=place
    )
    return view, [_AnswerLine(text, facts=[fact])]


def _scale_fact(label: str, case: Case | None, place: Mapping | None = None) -> dict:
    """The scale of a case. ``place`` names the case if it is one of several."""
    from ._bottleneck import case_scale_digits
    from ._screen_data import _reading_reason

    if case is None or case.scale is None:
        reason = "scale-unbounded" if case is None else scale_stop(case)
        return _fact(label, _reading_reason(reason)["state"], case=place)
    if _fit(case) == "at_least":
        least = _written(case.scale, _exact_bound_text(case.scale))
        return _fact(label, least, bound="at_least", case=place)
    scale = scale_quantity(case.scale, case_scale_digits(case))
    return _fact(label, scale, case=place)


def _scale(outcome: Outcome) -> dict:
    view, lines = _scale_parts(outcome)
    return {**view, "text": [said for line in lines for said in line.plain()]}


def _scale_parts(outcome: Outcome) -> tuple[dict, list[_AnswerLine]]:
    from ._bottleneck import healthy_bottleneck
    from .metrics.model import worst_scale_case

    offsets = {id(case): offset for offset, case in enumerate(outcome.cases)}
    studies = outcome.static_studies
    worst = worst_scale_case(studies)
    several = len(studies) > 1
    unbounded = [_unbounded_cases(study) for study in studies]
    line = _scale_text(worst)
    drawn = drawn_text(outcome.drawn_scales)
    if drawn is not None:
        line += " of the mean demand"
    view = _scale_view(worst, offsets)
    place = None
    if worst is not None and (
        several or any(len(study.judged_cases) > 1 for study in studies)
    ):
        place = _case_place(worst, offsets[id(worst)], _study_of(worst, studies))
        line += f" (worst: case {offsets[id(worst)]}"
        if several:
            line += _study_label(worst.study, worst.state)
        line += f", {_case_causes(worst, view['worst'], labelled=several)})"
    fact = _scale_fact("Largest scale", worst, place)
    text = (
        [_AnswerLine(line, facts=[fact])]
        if worst is not None or not any(unbounded)
        else []
    )
    held = None
    if (found := healthy_bottleneck(outcome)) is not None:
        healthy, held = found
        held["ref"] = _case_ref(healthy, offsets[id(healthy)])
        first, *others = bottleneck_lines(held)
        if healthy is worst:
            facts = [fact, *_boundary_facts(held)]
            text = [_AnswerLine(f"{line} · {first}", facts=facts, more=others)]
        else:
            label = _placement_reference_label(healthy, labelled=several)
            facts = [
                _scale_fact(f"Largest scale {_calm_fact(label)}", healthy),
                *_boundary_facts(held),
            ]
            said = f"{label} {_scale_text(healthy)} · {first}"
            text.append(_AnswerLine(said, facts=facts, more=others))
    for index, (study, cases) in enumerate(zip(studies, unbounded, strict=True)):
        label = _study_label(study.name, study.state) if several else ""
        if several and (study.worst_scale_case is not None or not cases):
            name, found_case = label.strip(), study.worst_scale_case
            facts = [_scale_fact("Largest scale", found_case)]
            said = _scale_text(found_case)
            text.append(_AnswerLine(said, name=name, capitalize=False, facts=facts))
        text.extend(_unbounded_notes(cases, offsets, index, label))
    excused, lines = _scale_excused(studies, offsets)
    text.extend(lines)
    if drawn is not None:
        said = f"uncertain demand, taken at its mean: {drawn}"
        text.append(_AnswerLine(said, facts=_drawn_facts(outcome.drawn_scales)))
    return {
        **view,
        "drawn_scales": _drawn_view(outcome.drawn_scales),
        "largest_excused": excused,
        "bottleneck": held,
        "studies": [
            {
                **_fields(study, "name", "state"),
                **_scale_view(study.worst_scale_case, offsets),
            }
            for study in studies
        ],
    }, text


def _least_flow(case: Case) -> Any:
    return min((pair.flow for pair in case.pairs), key=lambda flow: flow.amount)


def _flow(outcome: Outcome) -> dict:
    view, lines = _flow_parts(outcome)
    return {**view, "text": [said for line in lines for said in line.plain()]}


def _flow_parts(outcome: Outcome) -> tuple[dict, list[_AnswerLine]]:
    offsets = {id(case): offset for offset, case in enumerate(outcome.cases)}
    several = len(outcome.static_studies) > 1
    studies, text = [], []
    for study in outcome.static_studies:
        reference, *_ = judged = study.judged_cases
        count = len(reference.pairs) if reference.failure is None else 0
        view: dict = {**_fields(study, "name", "state"), "pair_count": count}
        view.update(healthy=None, worst=None)
        parts, facts = [], []
        flow = "Least flow" if count > 1 else "Flow"
        label = _placement_reference_label(reference, labelled=several)
        answered = [
            case
            for case in judged
            if case.weight > 0 and case.failure is None and case.pairs
        ]
        flows = [_least_flow(reference)] if count else []
        case = None
        if study.name is not None and answered:
            case = min(answered, key=lambda case: _least_flow(case).amount)
            flows.append(_least_flow(case))
        shown = _in_order([flow.amount for flow in flows], 6)
        if count:
            view["healthy"] = json_value(flows[0])
            parts.append(f"{label} {shown[0]} {flows[0].unit}")
            pairs = _count(count, None, "pairs") if count > 1 else None
            facts.append(
                _fact(f"{flow} {_calm_fact(label)}", view["healthy"], count=pairs)
            )
        elif reference.failure is not None:
            view["healthy_reason"] = reason = reference.failure.message
            parts.append(_no_reference(label, "flow", reason))
            facts.append(_fact(f"{flow} {_calm_fact(label)}", "Not calculated"))
        view["complete"] = complete = not any(
            case.failure for case in judged if case.weight > 0
        )
        if case is not None:
            ref = _case_ref(case, offsets[id(case)])
            view["worst"] = {"ref": ref, "flow": json_value(flows[-1])}
            known = "worst" if complete else "worst answered"
            parts.append(f"{known} {shown[-1]}, case {ref['offset']}")
            # A case without an answer can carry less.
            facts.append(
                _fact(
                    f"{flow} in the worst case",
                    view["worst"]["flow"],
                    bound="exact" if complete else "at_most",
                    count=None if complete else _answered(study),
                    case=_case_place(case, ref["offset"], None),
                )
            )
        elif study.name is not None and not complete:
            # The healthy flow alone would read as the whole answer.
            some = _answered(study)
            assert some is not None
            parts.append(_answered_text(some))
            facts.append(
                _fact(f"{flow} in the worst case", "Not calculated", count=some)
            )
        line = " · ".join(parts) or "no pairs"
        facts = facts or [_fact(flow, "No pairs")]
        if count > 1:
            line = f"least of {count} pairs: {line}"
        name = _study_label(study.name, study.state).strip() if several else None
        studies.append(view)
        text.append(_AnswerLine(line, name=name, facts=facts))
    return {"studies": studies}, text


# Loss over time


def _loss_state(run: TimeRun) -> dict[str, bool | None]:
    """What one time run established about its loss.

    Whether traffic was offered or excused is None without the recorded delivery.
    """
    from netlab_model import read_fraction

    covered = run.lost is not None and run.covered[1].amount > 0
    rows = run._row.get("delivery") if covered else None
    offers, excuses = (
        None if rows is None else any(read_fraction(row[name]) for row in rows)
        for name in ("offered", "excused")
    )
    return {
        "covers_time": covered,
        "loses_traffic": covered and run.lost is not None and run.lost.amount > 0,
        "offers_traffic": offers,
        "excuses_traffic": excuses,
        "stable": run.stable_from is not None,
    }


_NO_LOSS = "no loss"
_ALL_EXCUSED = "no loss, all traffic excused"
_NO_OFFER = "no traffic offered"


def timed_excused(
    runs: Iterable[TimeRun],
) -> tuple[TimeRun, Quantity, str] | None:
    """The greatest measured excused volume, in order of positive-weight runs."""
    largest = None
    complete = True
    for run in runs:
        if run.weight <= 0:
            continue
        volume = run.excused_volume
        complete &= run.complete and volume is not None
        if volume is not None and volume.amount > (largest[1].amount if largest else 0):
            largest = run, volume
    return None if largest is None else (*largest, "exact" if complete else "at_least")


def loss_text(run: TimeRun) -> str:
    """State the loss of one time run, including any measured excused volume."""
    volume = run.excused_volume
    return _loss_line(
        run, _loss_state(run), None if volume is None or not volume.amount else volume
    )


def _loss_line(
    run: TimeRun, state: dict[str, bool | None], excused: Quantity | None = None
) -> str:
    end, time = run.covered[1].amount, run.time_unit
    if run.lost is None or not state["covers_time"]:
        return f"nothing covered, {run.status}"
    loses = state["loses_traffic"]
    lost = f"lost {_number(run.lost.amount)} {_unit_text((run.rate_unit, time))}"
    text = lost
    if not loses:
        text = _NO_LOSS
        if state["offers_traffic"] is False:
            text = _ALL_EXCUSED if state["excuses_traffic"] else _NO_OFFER
    if excused is not None:
        all_traffic = text == _ALL_EXCUSED
        if all_traffic:
            text = _NO_LOSS
        amount = _excused_amount(json_value(excused))
        text += f" · {amount} excused" + (" (all traffic)" if all_traffic else "")
    if not run.complete:
        horizon = _time_text(run.horizon.amount, time)
        reached = _time_text(end, time)
        if horizon == f"{_number(run.horizon.amount)} {time}":
            reached = _number(end)
        return f"{text} by {reached} of {horizon}, then {run.status}"
    if run.stable_from is None:
        return f"{text} by {_time_text(end, time)}, no stable interval"
    stable = f", stable from {_time_text(run.stable_from.amount, time)}"
    return text + (stable if loses else "")


def _loss_facts(run: TimeRun, place: Mapping | None) -> list[dict]:
    """The lost volume of a run, and since when it was stable or where it stopped.

    ``place`` names the run if it is one of several, and the loss is the largest one if
    all of them are complete.
    """
    here = "" if place is None else " in this case"
    state, end = _loss_state(run), json_value(run.covered[1])
    if run.lost is None or not state["covers_time"]:
        return [_fact(None, "Not calculated", metric="lost_volume", case=place)]
    if state["loses_traffic"]:
        bound = "exact" if run.complete else "at_least"
        lost = _fact(None, json_value(run.lost), metric="lost_volume", bound=bound)
        if place is not None and run.complete:
            lost |= {"label": "Largest lost volume", "metric": None}
    elif not run.complete:
        # What the run would have lost later is not known.
        lost = _fact(None, "Not reached", metric="lost_volume")
    else:
        nothing = state["offers_traffic"] is False and not state["excuses_traffic"]
        said = "No traffic" if nothing else "No loss"
        lost = _fact(None, said, metric="lost_volume")
    facts = [{**lost, "case": place}]
    if not run.complete:
        facts.append(_fact(f"Stopped{here} at", end, of=json_value(run.horizon)))
    elif run.stable_from is None:
        facts += [
            _fact(f"Simulated{here} until", end),
            _fact(f"Stable{here} from", "Not reached"),
        ]
    elif state["loses_traffic"]:
        facts.append(_fact(f"Stable{here} from", json_value(run.stable_from)))
    return facts


def _loss_time_facts(
    view: Mapping, complete: bool, place: Mapping | None
) -> list[dict]:
    """How long one run lost traffic. ``place`` names it if it is one of several."""
    here = "" if place is None else " in this case"
    bound = "exact" if complete else "at_least"
    if view["kind"] != "all":
        return [
            _fact("Demands with loss", view["demand_count"], case=place),
            _fact(f"Longest loss{here}, {view['demand']}", view["time"], bound=bound),
        ]
    facts = [_fact(None, view["time"], metric="loss_time", bound=bound, case=place)]
    if view["most"] is not None:
        facts.append(_fact(f"Highest loss{here}", view["most"], bound=bound))
    return facts


def bounded(found: CombinedReading) -> dict | None:
    """A reading as JSON, with ``bound`` if its true value can only be larger."""
    if found.value is None:
        return None
    bound = {"bound": found.bound} if found.bound == "at_least" else {}
    return json_value(found.value) | bound


def convergence_view(run: TimeRun) -> dict:
    """The time of convergence of a run, and why it is unknown or only a bound."""
    part = run.convergence
    return {
        "convergence": bounded(combine_readings("largest", [part])),
        "convergence_reason": convergence_reason(
            () if part.gap is None else [part.gap]
        ),
    }


def loss_time(run: TimeRun) -> dict | None:
    """How long traffic was lost, and the greatest rate at which it was.

    The rate needs the recorded delivery. Without it several demands give only how
    long one of them was short, since nothing says which shortages coincide.
    """
    if not _loss_state(run)["loses_traffic"]:
        return None
    unit = run.time_unit
    # What a run lost after it stopped is not known.
    until = "" if run.complete else " until then"
    if run.delivery is not None:
        steps: dict[Fraction, Fraction] = {}
        for row in run.delivery:
            lost = sum((rate.amount for rate in row.loss.values()), Fraction(0))
            if lost:
                start, stop = (end.amount for end in row.interval)
                steps[start] = steps.get(start, Fraction(0)) + lost
                steps[stop] = steps.get(stop, Fraction(0)) - lost
        time = rate = most = Fraction(0)
        since = Fraction(0)
        for at in sorted(steps):
            time += at - since if rate else 0
            rate, since = rate + steps[at], at
            most = max(most, rate)
        return {
            "kind": "all",
            "demand": None,
            "demand_count": None,
            "time": _exact(time, unit),
            "most": _exact(most, run.rate_unit),
            "text": f"lost for {_time_text(time, unit)}{until}, "
            f"at most {_number(most)} {run.rate_unit}",
        }
    short = {name: value for name, value in run.short_time.items() if value.amount}
    if not short:
        return None
    name, longest = max(short.items(), key=lambda item: item[1].amount)
    time_text = _time_text(longest.amount, unit)
    if len(short) == 1:
        text = f"lost for {time_text}{until}"
    else:
        text = (
            f"{len(short)} demands lost traffic{until}, {name} the longest: {time_text}"
        )
    return {
        "kind": "all" if len(short) == 1 else "longest_demand",
        "demand": name,
        "demand_count": len(short),
        "time": _exact(longest.amount, unit),
        "most": None,
        "text": text,
    }


def _time_causes(run: TimeRun) -> list[str]:
    """Name what failed at the start of the run and during it."""
    from ._time_failures import time_causes

    return list(dict.fromkeys(_cause_names(time_causes(run._row))))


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


# Tunnels


def _instant_text(instant: Any) -> str:
    return _time_text(instant.amount, instant.unit)


def _controller_text(clock: Mapping[str, Any]) -> str:
    """Tell when a controller reads, and the word that the question wrote for it."""
    period, phase = _instant_text(clock["period"]), _instant_text(clock["phase"])
    word = "" if clock["mode"] == "given" else f" (controller_phase: {clock['mode']})"
    return f"period {period}, first read {phase}{word}"


def _tunnel_text(tunnel: Mapping[str, Any]) -> str:
    """Name a tunnel of a time event by its mesh, ends, path and LSPs."""
    path = ", ".join(link["link"] for link in tunnel["links"])
    lsps = ("LSP " if len(tunnel["lsps"]) == 1 else "LSPs ") + ", ".join(
        map(str, tunnel["lsps"])
    )
    ends = f"{tunnel['head']} to {tunnel['tail']}"
    return f"{tunnel['mesh']} {ends} over {path} ({lsps})"


def tunnel_texts(event: Mapping[str, Any]) -> dict:
    """The tunnels of one time event as text, or nothing if it has none."""
    texts: dict[str, Any] = {
        name: [_tunnel_text(tunnel) for tunnel in event[name]]
        for name in ("removed", "added")
        if name in event
    }
    if tunnel := (event.get("element") or {}).get("tunnel"):
        texts["tunnel"] = _tunnel_text(tunnel)
    return {"text": texts} if texts else {}


def _demand_losses(run: TimeRun) -> dict:
    """List the demands that lost the most, and sum up the others that lost."""
    unit = (run.rate_unit, run.time_unit)

    def loss(name: str, volume: Fraction) -> dict:
        text = f"{name}: lost {_number(volume)} {_unit_text(unit)}"
        return {"lost": _exact(volume, unit), "text": text}

    rows = [(name, lost.amount) for name, lost in run.lost_by_demand.items()]
    rows = sorted((row for row in rows if row[1]), key=lambda row: -row[1])
    rest = rows[_ROWS:]
    volume = sum((volume for _, volume in rest), Fraction(0))
    return {
        "value": [{"demand": name, **loss(name, lost)} for name, lost in rows[:_ROWS]],
        "rest": {"count": len(rest), **loss(f"{len(rest)} more demands", volume)},
    }


def _tunnel_events(run: TimeRun) -> dict:
    """List what broke tunnels and the cycles that replaced them, the first five."""
    steps: dict[tuple, dict] = {}
    for event in run.events:
        kind, instant = event["kind"], event["instant"]
        if kind == "tunnel_down":
            key = (instant.amount, _element_text(event["cause"]))
            step = steps.setdefault(key, {"cause": event["cause"], "broken": []})
            step["broken"].append(_tunnel_text(event["element"]["tunnel"]))
        elif kind == "tunnels_installed":
            domain = event["element"]["domain"]
            step = steps[instant.amount, domain, event["cycle"]] = {
                "domain": domain,
                "cycle": event["cycle"],
                "read": event["read"],
                "removed_count": len(event["removed"]),
                "added_count": len(event["added"]),
            }
        else:
            continue
        step.update(kind=kind, instant=instant)
    count = max(len(steps) - _ROWS, 0)
    return {
        "value": [_tunnel_event(step) for step in list(steps.values())[:_ROWS]],
        "rest": {"count": count, "text": f"{count} more tunnel events not shown"},
    }


def _tunnel_event(step: dict) -> dict:
    instant = step["instant"]
    if step["kind"] == "tunnel_down":
        shown, count = step["broken"][:_ROWS], len(step["broken"][_ROWS:])
        step = step | {"broken": shown, "broken_omitted": count}
        text = f"{_element_text(step['cause'])} broke {'; '.join(shown)}"
        text += f" and {count} more" if count else ""
    else:
        text = (
            "cycle {cycle} of {domain}, read at {at}, "
            "removed {removed_count} tunnels and added {added_count}"
        ).format_map(step | {"at": _instant_text(step["read"])})
    return {**json_value(step), "text": f"{_instant_text(instant)}: {text}"}


def tunnels_view(run: TimeRun) -> dict | None:
    """Tell what a run with a controller lost by demand, and which tunnels changed.

    ``demands`` and ``events`` list the first rows in ``value`` and count the
    others in ``rest``. The answer is None for a run without meshes.
    """
    clock = run.controller
    if clock is None:
        return None
    return {
        "controller": {**json_value(clock), "text": _controller_text(clock)},
        "demands": _demand_losses(run),
        "events": _tunnel_events(run),
    }


def _tunnel_lines(view: Mapping | None) -> Iterator[str]:
    if view is None:
        return
    yield from _listed(view["demands"])
    yield f"controller: {view['controller']['text']}"
    yield from _listed(view["events"])


def _listed(part: Mapping) -> Iterator[str]:
    yield from (row["text"] for row in part["value"])
    if part["rest"]["count"]:
        yield part["rest"]["text"]


def _more_lost(one: TimeRun, other: TimeRun) -> bool:
    """Whether a run is known to have lost more than another one."""
    if one.lost is None:
        return False
    return other.lost is None or one.lost.amount > other.lost.amount


def _reported_time(
    outcome: Outcome, studies: Container[str | None] | None = None
) -> tuple[TimeRun | None, int, int]:
    runs = _weighted_runs(outcome, studies)
    return _telling_run(runs), sum(not run.complete for run in runs), len(runs)


def _weighted_runs(
    outcome: Outcome, studies: Container[str | None] | None = None
) -> list[TimeRun]:
    return [
        run
        for study in outcome.time_studies
        if studies is None or study.name in studies
        for run in study.runs
        if run.weight > 0
    ]


def answer_readings(
    outcome: Outcome, *, studies: Container[str | None] | None = None
) -> list[dict]:
    """Read the descriptive traffic measurements that NetLab reports for a question.

    Each entry names its study and basis (healthy, worst, first incomplete, or
    most excused) and carries exact quantities. None means a quantity was unavailable. Timed
    entries also give the measured interval, horizon, and whether it is complete.
    A question without an answer gives an empty list. No solve is performed.
    """
    if outcome.status != "answered":
        return []
    if outcome.type == "loss_over_time":
        run, stopped, _ = _reported_time(outcome, studies)
        if run is None:
            return []
        state = _loss_state(run)
        loss = loss_time(run)
        zero = state["covers_time"] and not state["loses_traffic"]
        lasted = convergence_view(run)
        readings = [
            {
                "study": run.study,
                "state": [] if run.task is None else [json_value(run.task)],
                "basis": "first_incomplete" if stopped else "worst",
                "case": run.index,
                "complete": run.complete,
                **_fields(run, "covered", "horizon"),
                "values": {
                    "lost_volume": json_value(run.lost)
                    if state["covers_time"]
                    else None,
                    "worst_loss": _exact(Fraction(0), run.rate_unit)
                    if zero
                    else loss and loss["most"],
                    "time_with_loss": (
                        _exact(Fraction(0), run.time_unit)
                        if zero
                        else loss["time"]
                        if loss and loss["kind"] == "all"
                        else None
                    ),
                    "convergence": lasted["convergence"],
                    "stable_from": json_value(run.stable_from),
                },
                "convergence_reason": lasted["convergence_reason"],
            }
        ]
        if (excused := timed_excused(_weighted_runs(outcome, studies))) is not None:
            other, volume, bound = excused
            readings.append(
                {
                    "study": other.study,
                    "state": [] if other.task is None else [json_value(other.task)],
                    "basis": "most_excused",
                    "case": other.index,
                    "complete": other.complete,
                    **_fields(other, "covered", "horizon"),
                    "values": {
                        "excused_volume": {**json_value(volume), "bound": bound}
                    },
                }
            )
        return readings
    if outcome.type == "max_flow":
        return [
            {
                "study": study["name"],
                "state": study["state"],
                "basis": basis,
                "complete": study["complete"],
                "values": {"flow": item["flow"] if basis == "worst" else item},
            }
            for study in _flow(outcome)["studies"]
            for basis in ("healthy", "worst")
            if (item := study[basis]) is not None
        ]
    if outcome.type == "max_scale":
        answers = []
        offsets = {id(case): offset for offset, case in enumerate(outcome.cases)}
        for place, study in enumerate(outcome.static_studies):
            if studies is not None and study.name not in studies:
                continue
            case = study.worst_scale_case
            unbounded = _unbounded_cases(study)
            notes = [_scale_text(case)] if case is not None or not unbounded else []
            lines = _unbounded_notes(unbounded, offsets, place)
            notes.extend(line.text for line in lines)
            fit = _fit(case or next(iter(unbounded.values()), (None, 0))[0])
            answers.append(
                {
                    "study": study.name,
                    **_fields(study, "state"),
                    "basis": "worst",
                    "case": None if case is None else case.index,
                    "complete": fit in {"largest", "every_multiple"},
                    "note": " · ".join(notes),
                    "values": {
                        "scale": None
                        if case is None or case.scale is None
                        else _exact(case.scale)
                    },
                }
            )
            if (most := scale_excused(study)) is not None:
                answers.append(_excused_reading(study, *most, complete=True))
        return answers
    if outcome.type not in {"placement", "replay"}:
        return []
    result = []
    for study in outcome.static_studies:
        if not study.judged_cases:
            continue
        healthy, judged, answered, worst = _placement_cases(study)
        reference = study.judged_cases[0]
        entries = (
            (
                "healthy",
                reference if healthy and reference.failure is None else None,
                True,
            ),
            ("worst", worst, len(judged) == len(answered)),
        )
        for basis, case, complete in entries:
            if case is not None:
                result.append(
                    {
                        "study": study.name,
                        **_fields(study, "state"),
                        "basis": basis,
                        "case": case.index,
                        "complete": complete,
                        "values": {
                            key: value
                            for key, value in _delivery(case).items()
                            if key in {"offered", "delivered", "lost"}
                        },
                    }
                )
        if (excused := placement_excused(study)) is not None:
            complete = len(judged) == len(answered)
            result.append(_excused_reading(study, *excused, complete=complete))
    return result


def _excused_reading(
    study: StaticStudy, case: Case, amount: Fraction, *, complete: bool
) -> dict:
    return {
        "study": study.name,
        **_fields(study, "state"),
        "basis": "most_excused",
        "case": case.index,
        "complete": complete,
        "values": {
            "excused": {
                **_exact(amount, case.rate_unit),
                "bound": "exact" if complete else "at_least",
            }
        },
    }


def _time(outcome: Outcome) -> dict:
    view, answer, details = _time_parts(outcome)
    return {
        **view,
        "text": [*(said for line in answer for said in line.plain()), *details],
    }


def _time_parts(outcome: Outcome) -> tuple[dict, list[_AnswerLine], list[str]]:
    """Describe the run that tells the answer, and name it among several.

    The lines of the answer say what is lost and when the work ends. The details follow.
    """
    studies = outcome.time_studies
    places = {
        id(run): (study_index, run_index)
        for study_index, study in enumerate(studies)
        for run_index, run in enumerate(study.runs)
    }
    run, stopped, count = _reported_time(outcome)
    if run is None:
        none = _AnswerLine(
            "no answer: 0 draws",
            facts=[
                _fact(
                    None,
                    "Not calculated",
                    metric="lost_volume",
                    count=_count(None, 0, "draws"),
                )
            ],
        )
        return {"shown": None, "run_count": 0}, [none], []
    state, names = _loss_state(run), _time_causes(run)
    line = _loss_line(run, state)
    causes, omitted = names[:3], len(names[3:])
    role = "first_incomplete" if stopped else "worst"

    def place(one: TimeRun) -> dict:
        study_index, run_index = places[id(one)]
        return {
            "number": one.index,
            "study": study_index,
            "case": None,
            "run": run_index,
        }

    def named(one: TimeRun) -> str:
        """Name one of several runs by its case and by what failed."""
        draw = "" if one.occurrence is None else f" draw {one.occurrence}"
        if len(studies) > 1:
            draw += _time_run_label(one)
        failed = _time_causes(one)
        if not failed and one.task and len(studies) == 1:
            failed = [calm_label((one.task,))]
        return f"case {one.index}{draw}, {_causes_text(failed[:3], len(failed[3:]))}"

    weighted = _weighted_runs(outcome)
    largest = combine_readings(
        "largest", [PartReading(r.lost, r.gap) for r in weighted]
    )
    facts = _loss_facts(run, None)
    if line in (_NO_LOSS, _ALL_EXCUSED, _NO_OFFER):
        # No run lost traffic, so the line speaks for all of them.
        if any(_loss_line(one, _loss_state(one)) != line for one in weighted):
            line = _NO_LOSS
            facts = [_fact(None, "No loss", metric="lost_volume")]
    elif count > 1:
        facts = _loss_facts(run, place(run))
        if run.occurrence is not None:
            facts.append(_fact("Draw", json_value(run.occurrence)))
        if stopped:
            facts.append(_fact("Not finished", count=_count(stopped, count, "runs")))
        label = (
            f"{stopped} of {count} runs incomplete, first"
            if role == "first_incomplete"
            else "worst"
        )
        line += f" ({label}: {named(run)})"
    excused = None
    if (found_excused := timed_excused(weighted)) is not None:
        other, volume, bound = found_excused
        value = json_value(volume)
        if count == 1:
            line = _loss_line(run, state, volume)
        else:
            all_excused = line.startswith(_ALL_EXCUSED)
            all_in_witness = all_excused and (line == _ALL_EXCUSED or other is run)
            if all_excused:
                line = _NO_LOSS + line[len(_ALL_EXCUSED) :]
            all_traffic = "all traffic, " if all_in_witness else ""
            line += (
                f" · most excused {_excused_amount(value, bound)} "
                f"({all_traffic}{named(other)})"
            )
            if all_excused and not all_in_witness:
                whose = "first incomplete run" if stopped else "reported run"
                line += f" · all traffic excused in the {whose}"
        excused = {
            "ref": _time_ref(outcome, other, *places[id(other)]),
            "value": value,
            "bound": bound,
        }
        facts.append(
            _fact(
                None,
                value,
                metric="largest_excused_volume" if count > 1 else "excused_volume",
                bound=bound,
                case=place(other) if count > 1 else None,
            )
        )
    if not run.complete:
        line = f"no answer: {line}"
    if any(seed is not None for seed in outcome.failure_seeds):
        seeds = ", ".join(
            "exact" if seed is None else str(seed) for seed in outcome.failure_seeds
        )
        line += f" [draw seeds: {seeds}]"
        facts += [
            _fact("Draw seed", "Exact" if seed is None else json_value(seed))
            for seed in outcome.failure_seeds
        ]
    worst = None if largest.position is None else weighted[largest.position]
    known = []
    if stopped and worst is not None and _more_lost(worst, run):
        assert worst.lost is not None
        amount = f"{_exact_bound_text(worst.lost.amount)} {_unit_text(worst.lost.unit)}"
        fact = _fact(
            "Largest lost volume",
            json_value(worst.lost),
            bound="at_least",
            case=place(worst),
        )
        said = f"the worst run lost at least {amount} ({named(worst)})"
        drawn = (
            []
            if worst.occurrence is None
            else [_fact("Draw", json_value(worst.occurrence))]
        )
        known = [_AnswerLine(said, facts=[fact, *drawn])]
    tunnels = tunnels_view(run)
    work, health = work_view(run), health_view(run)
    campaigns = campaigns_view(run)
    lost_for = loss_time(run)
    finishes = [
        ({"study": study.name, **found[0]}, found[1])
        for study in studies
        if (found := finish_parts(study)) is not None
    ]
    view = {
        "shown": {
            "ref": _time_ref(outcome, run, *places[id(run)]),
            "role": role,
            **state,
            **_fields(run, "status", "complete", "covered", "horizon"),
            **_fields(run, "lost", "stable_from"),
            **convergence_view(run),
            "causes": causes,
            "causes_omitted": omitted,
        },
        "loss_time": lost_for,
        "largest_excused": excused,
        "largest_loss": {
            **{k: v for k, v in largest.view().items() if k != "position"},
            "ref": None
            if worst is None
            else _time_ref(outcome, worst, *places[id(worst)]),
        },
        "finish": [item for item, _ in finishes],
        "tunnels": tunnels,
        "work": work,
        "health": health,
        "campaigns": campaigns,
        "loss": None if run.loads.status == "not_requested" else _loss_view(run),
        "loss_limit": (
            None
            if run.loads.limit is None
            else _fields(run.loads.limit, "reason", "value", "unit")
        ),
        "draw_seeds": [_integer(seed) for seed in outcome.failure_seeds],
        "run_count": count,
        "incomplete_run_count": stopped,
    }
    answer = [
        _AnswerLine(line, facts=facts),
        *(
            [
                _AnswerLine(
                    lost_for["text"],
                    facts=_loss_time_facts(
                        lost_for, run.complete, place(run) if count > 1 else None
                    ),
                )
            ]
            if lost_for
            else []
        ),
        *known,
        *(
            _AnswerLine(
                item["text"],
                name=(item["study"] or None) if len(finishes) > 1 else None,
                capitalize=False,
                facts=found,
            )
            for item, found in finishes
        ),
    ]
    details = [
        *work_lines(run, work, health, campaigns),
        *_tunnel_lines(tunnels),
        *loss_places(run),
    ]
    return view, answer, details


# A run


def _refusal(source: Run | Outcome) -> str:
    reason = (source.reason or "no reason recorded").replace("\n", "; ")
    return f"{source.status.replace('_', ' ')}: {reason}"


def _question(outcome: Outcome, report: Mapping) -> dict:
    header = _fields(outcome, "name", "type", "status", "reason")
    if outcome.status != "answered":
        return {**header, "text": [_refusal(outcome)]}
    if outcome.type == "placement":
        return {**header, **_placement(outcome, report)}
    readers = {
        "max_scale": _scale,
        "max_flow": _flow,
        "loss_over_time": _time,
    }
    return {**header, **readers[outcome.type](outcome)}


def broken_limits(outcome: Outcome) -> list[dict]:
    """The lines about limits that the answer breaks, each with its study if several."""
    lines: list[tuple[str | None, str, list[dict]]] = []
    several = len(outcome.static_studies or outcome.time_studies) > 1
    if outcome.type == "placement" and outcome.verdict is not None:
        for study in outcome.static_studies:
            if study.violated_cases:
                label = _study_label(study.name, study.state).strip()
                facts = _verdict_facts(study, None)
                for view in _broken_views(outcome, study):
                    facts += _limit_facts(view)
                lines.append((label, _limits_text(outcome, study), facts))
    for study in outcome.time_studies if outcome.type == "loss_over_time" else ():
        # Whether a run that stopped early would have met it is not known.
        if (found := finish_parts(study)) is not None and any(
            found[0]["runs"][name] for name in ("late", "unfinished", "closed")
        ):
            lines.append((study.name, found[0]["text"], found[1]))
    return [
        _AnswerLine(
            text,
            name=(name or None) if several else None,
            capitalize=False,
            facts=facts,
        ).screen()
        for name, text, facts in lines
    ]


def answer_text(outcome: Outcome, report: Mapping) -> dict:
    """The answer of a question in words, and that of each study of a placement.

    The lines are those of `summary_view`, without the tables of a run over time.
    """
    if outcome.type == "placement":
        drawn = drawn_text(outcome.drawn_scales)
        return {
            "text": [
                _AnswerLine(
                    f"uncertain demand: {drawn}",
                    facts=_drawn_facts(outcome.drawn_scales),
                ).screen()
            ]
            if drawn
            else [],
            "studies": [
                {
                    "label": _AnswerLine(label).screen() if label else None,
                    "text": [line.screen() for line in lines],
                }
                for _, label, lines in _placement_studies(outcome, report)
            ],
        }
    if outcome.type == "loss_over_time":
        _, text, _ = _time_parts(outcome)
    else:
        parts = _scale_parts if outcome.type == "max_scale" else _flow_parts
        _, text = parts(outcome)
    return {"text": [line.screen() for line in text], "studies": []}


def _gate_only(run: Run) -> list[str]:
    """The questions that a run of all questions left to a gate."""
    if run.names or run.model is None or run.status != "completed":
        return []
    from ._planned import gate_only_questions

    return [name for name in gate_only_questions(run.model) if name not in run]


def run_summary(run: Run, report: Mapping) -> dict:
    left = _gate_only(run)
    return {
        **_fields(run, "row", "status", "reason"),
        "coordinates": {
            name: _coordinate(value) for name, value in run.coordinates.items()
        },
        "questions": [_question(run[name], report) for name in run],
        "gate_only": left,
        "text": [
            row_label(run.row, run.coordinates),
            *([] if run.status == "completed" else [f"  {_refusal(run)}"]),
            *(
                [
                    f"  left to the gate: {', '.join(left)}, "
                    "with demand that changes with time"
                ]
                if left
                else []
            ),
        ],
    }


# The load that compared rows offer


def load_text(load: Mapping, states: Iterable[Sequence[_StateTask]] = ()) -> str:
    """Write what the rows of one variant offer and deliver without failures.

    ``states`` has the planned work of each row. A work that all of them have names the
    network, which is not whole then.
    """
    names = {calm_label(state) if state else "" for state in states}
    name = (names.pop() if len(names) == 1 else "") or "without failures"
    offered, delivered = load["offered"], load["delivered"]
    if offered is None or delivered is None:
        return f"load {name} unavailable: the rows use different units"
    unit = offered["low"]["unit"]
    if load["delivered_in_full"]:
        return f"{name}: {_span(offered)} {unit} offered and delivered"
    return f"{name}: {_span(offered)} {unit} offered, {_span(delivered)} delivered"


def _variant_name(variant: object) -> str:
    if isinstance(variant, Mapping):
        return " ".join(f"{key}={value}" for key, value in variant.items())
    return str(variant)


def load_comparison_text(view: Mapping) -> str:
    """Say whether compared rows offer one load, with the first loads that differ."""
    from netlab_model import read_fraction

    total, different, unknown = (
        view["pairs"][key] for key in ("total", "different", "unknown")
    )
    of = f"of {total} pair{'' if total == 1 else 's'}"
    missing = f"offered loads unknown in {unknown} {of}"
    if view["status"] == "same_total":
        return "the same total offered load in every pair; the demands may still differ"
    if view["status"] == "unknown":
        return missing
    example = view["examples"][0]
    values = [item["value"] for item in example["offered"]]
    amounts = _in_order([read_fraction(value["exact"]) for value in values], 6)
    loads = ", ".join(
        f"{_variant_name(item['variant'])} {amount} {value['unit']}"
        for item, value, amount in zip(example["offered"], values, amounts, strict=True)
    )
    where = " ".join(f"{key}={value}" for key, value in example["coordinates"].items())
    return (
        f"at different offered loads in {different} {of}: {loads}"
        + (f" at {where}" if where else "")
        + (f"; {missing}" if unknown else "")
    )


# A comparison


def _metric_label(name: str, label: str, unit: str | tuple[str, str] | None) -> str:
    if unit is None or name.startswith("latency_stretch."):
        return label
    if name.startswith("cost_power."):
        # The unit is an amount over a rate, such as W/(Gb/s).
        rate = _unit_text(unit).partition("/")[2].strip("()")
        return label.replace(" per ", f" per {rate} of ")
    return f"{label}, {_unit_text(unit)}"


def is_share(metric: str) -> bool:
    """Whether a metric is a share of traffic, of cases or of tasks."""
    return metric.startswith(("bac.", "draw_losses.")) or metric in (
        "campaigns.finished",
        "campaigns.closed",
        "finish_by.in_time",
        "finish_by.left",
    )


def _value_texts(metric: str, values: Sequence[Fraction | float]) -> list[str]:
    if is_share(metric):
        return _shares(values, 4)
    return _in_order(values, 6 if metric == "delivered" else 4)


def _pooled_draws(
    metric: str,
    jobs: Sequence[ModelJob],
    readings: Mapping[str, dict],
    significance: float | None,
) -> dict | None:
    """Count the draws of rows that differ only by their seed as one sample.

    Rows of different points estimate different probabilities, and rows with one
    seed repeat the same draws, so neither are added up.
    """
    from .metrics.losses import draw_share

    kind, _, part = metric.partition(".")
    if kind != "draw_losses" or part not in ("loss_probability", "violation_rate"):
        return None
    others = [name for name in jobs[0].coordinates if name != "seed"]
    if any(len({str(job.coordinates[name]) for job in jobs}) > 1 for name in others):
        return None
    found = [readings[job.row][kind].get("value") for job in jobs]
    if (
        None in found
        or any(value["losses"].draws is None for value in found)
        or len({value["seed"] for value in found}) < len(found)
    ):
        return None
    shares = [
        value["losses"].violation_rate
        if part == "violation_rate"
        else value["losses"].classes[0].loss_probability
        for value in found
    ]
    if None in shares:
        return None
    pooled = draw_share(
        sum(share.count for share in shares),
        sum(share.draws for share in shares),
        significance,
    )
    view = share_view(pooled)
    return {**view, "text": share_text(view, significance)}


def _medians(
    found: Mapping,
    groups: Mapping[tuple, Sequence[ModelJob]],
    pairs: Sequence[tuple[str, str]],
    readings: Mapping[str, dict],
    values: dict,
    significance: float | None,
) -> dict:
    """Write one metric of a comparison with its usable pairs and pooled draws."""
    metric = found["metric"]
    usable = sum(
        _pair_difference(
            (base, *values[base][metric]), (variant, *values[variant][metric])
        )[0]
        is not None
        for base, variant in pairs
    )
    draws = [
        _pooled_draws(metric, jobs, readings, significance) for jobs in groups.values()
    ]
    return {
        **metric_view(found, draws),
        "pairs": {"usable": usable, "planned": len(pairs)},
    }


def metric_view(found: Mapping, draws: Sequence[dict | None] = ()) -> dict:
    """Write one metric of a comparison, with a cell for each variant."""
    metric = found["metric"]
    units, horizons = found["units"], found["horizons"]
    unit = units[0] if len(units) == 1 else None
    view: dict = {
        "metric": metric,
        "label": _metric_label(metric, found["label"], unit),
        "better": found["better"],
        "post_hoc": found["post_hoc"],
        "variants": [],
    }
    if len(units) > 1:
        names = ", ".join(map(_unit_text, units))
        view["reason"] = f"rows use different units: {names}"
        return view
    if len(horizons) > 1:
        names = ", ".join(map(_horizon_text, horizons))
        view["reason"] = f"rows observe different horizons: {names}"
        return view
    view["common_points"] = found["common_points"]
    if not found["common_points"]:
        view["reason"] = (
            "no point has a value for every variant. See the pairs in --json"
        )
    finite: list[tuple[dict, Fraction | float]] = []
    for at, entry in enumerate(found["variants"]):
        points = entry["points"]
        missing, unbounded = (
            [
                row_reason(point["row"], point["coordinates"], point["reason"])
                for point in points
                if point["value"] == value
            ]
            for value in (None, inf)
        )
        item: dict = {
            "variant": _coordinate(entry["variant"]),
            "median": None,
            "count": len(points) - len(missing),
            "unbounded_count": len(unbounded),
            "planned": len(points),
            "text": "none",
            "notes": [],
            "points": [_point_view(point, unit) for point in points],
        }
        if "effect" in entry:
            item["effect"] = _effect_facts(entry["effect"], unit)
        pooled = draws[at] if draws else None
        if pooled is not None:
            item["draws"] = pooled
            item["notes"].append(f"{pooled['text']}, {pooled['draws']} draws")
        middle = entry["median"]
        if middle == inf:
            item["median"] = _reading("unbounded", reason=unbounded[0])
            item["text"] = "unbounded"
        elif middle is not None:
            item["median"] = _paired_amount(middle, unit)
            finite.append((item, middle))
        if missing:
            item["notes"].append(
                f"{item['count']} of {len(points)} rows have a value. {missing[0]}"
            )
        if unbounded:
            count = len(unbounded)
            item["notes"].append(
                f"{count} of {len(points)} rows {'is' if count == 1 else 'are'} "
                f"unbounded. {unbounded[0]}"
            )
        view["variants"].append(item)
    # The variants of one metric stand side by side.
    texts = _value_texts(metric, [middle for _, middle in finite])
    for (item, _), text in zip(finite, texts, strict=True):
        item["text"] = text
    for item in view["variants"]:
        if not item["count"]:
            item["text"] += f" (0 of {item['planned']})"
    return view


def _point_view(point: Mapping, unit: str | tuple[str, str] | None) -> dict:
    value = point["value"]
    return {
        "row": point["row"],
        "coordinates": [
            {"name": name, **_coordinate(coordinate)}
            for name, coordinate in point["coordinates"].items()
        ],
        "value": None if value in (None, inf) else _paired_amount(value, unit),
        "included": point["included"],
        **_items(point, "reason"),
    }


def _effect_facts(effect: Mapping, unit: str | tuple[str, str] | None) -> dict:
    """Give an effect in the unit of the metric if it is a difference."""
    unit = unit if effect["normalization"] == "difference" else None
    exact = effect["exact_estimate"]
    estimate = effect["estimate"] if exact is None else exact
    return {
        **_items(effect, "normalization", "pairs", "claim", "post_hoc", "significance"),
        "unusable": json_value(effect["unusable"]),
        **_items(effect, "zero_pairs"),
        "estimate": None if estimate is None else _paired_amount(estimate, unit),
        "interval": None
        if effect["ci_low"] is None
        else [_paired_amount(effect[side], unit) for side in ("ci_low", "ci_high")],
    }


def _write_times(item: dict, label: str) -> None:
    """Write the medians of a time as in the answers, if one is long or rounded.

    A median next to a deadline must not read as the deadline.
    """
    from netlab_model import read_fraction

    cells = [
        cell
        for cell in item["variants"]
        if cell["median"] is not None and cell["median"].get("unit") in ("s", "ms")
    ]
    if not cells or not all("exact" in cell["median"] for cell in cells):
        return
    unit = cells[0]["median"]["unit"]
    texts = [_time_text(read_fraction(cell["median"]["exact"]), unit) for cell in cells]
    if all(text == f"{c['text']} {unit}" for text, c in zip(texts, cells, strict=True)):
        return
    item["label"] = label
    for cell, text in zip(cells, texts, strict=True):
        cell["text"] = text


def _effect_texts(
    values: Sequence[Fraction | float], center: int, side: float | None
) -> list[str]:
    """Round an effect and its limits, and keep them apart from no effect.

    ``side`` is the sign of a tested effect whose interval excludes no effect.
    A float limit can still equal the center, and the text then says which side.
    """
    texts = _in_order([*values, center], 4)[: len(values)]
    if not side:
        return texts
    above = side > 0
    return [
        text
        if (value > center if above else value < center)
        else f"{'>' if above else '<'}{center}"
        for text, value in zip(texts, values, strict=True)
    ]


def _claim_text(name: str, claim: Mapping, label: str) -> str:
    from netlab_model import read_fraction

    text = f"{name}: {claim['variant']['value']} {label}"
    # The interval's level states alpha exactly, so p gets as many digits.
    written = Decimal(str(claim["significance"])).normalize()
    digits = len(written.as_tuple().digits)
    estimate, alpha = claim.get("estimate"), claim["significance"]
    if "exact_estimate" in claim:
        estimate = _amount(claim["exact_estimate"])
    if estimate is not None:
        ratio = claim["normalization"] != "difference"
        # An equivalence p-value says nothing about which side of no effect.
        p = None if claim.get("equivalence_margin") is not None else claim.get("p")
        side = claim.get("t_stat") if p is not None and p < alpha else None
        limits = [claim.get("ci_low"), claim.get("ci_high")]
        values = [estimate, *(limit for limit in limits if limit is not None)]
        shown, *interval = _effect_texts(values, int(ratio), side)
        sign = "+" if not ratio and shown[0] not in "-<>" else ""
        text += f" {'×' if ratio else sign}{shown}"
        if len(interval) == 2:
            places = digits - written.adjusted()
            level = _rounded(100 * (1 - read_fraction(written)), places)
            text += f", {level}% interval {' to '.join(interval)}"
    usable, planned = claim["usable"], claim["planned"]
    count = str(planned) if usable == planned else f"{usable} of {planned}"
    text += f", {count} pair{'' if planned == 1 else 's'}: {claim['conclusion']}"
    if claim.get("p_adj") is not None:
        p_adj, _ = _in_order([claim["p_adj"], alpha], max(2, digits))
        text += f", adjusted p {p_adj}"
    if claim.get("reason"):
        text += f" ({claim['reason']})"
    if claim.get("post_hoc"):
        text += " (post hoc: no study plan declared it before the run)"
    return text


def _healthy_loads(result: Mapping, groups: Mapping[tuple, Sequence[ModelJob]]) -> dict:
    """What each variant's rows offer and deliver with nothing failed."""
    from ._offers import load_ranges

    if "healthy_loads" not in result:
        return {}
    variants = []
    for (_, variant), jobs in groups.items():
        loads = [
            load
            for job in jobs
            if (load := result["healthy_loads"][job.row]) is not None
        ]
        variants.append(
            {
                "variant": _coordinate(variant),
                "count": len(loads),
                "planned": len(jobs),
                **load_ranges(loads),
            }
        )
    return {"healthy_load": variants}


def _added_capacity(
    result: Mapping,
    groups: Iterable[tuple],
    keys: Mapping[str, tuple],
    pairs: Iterable[tuple[str, str]],
) -> dict:
    """What each variant adds to the baseline, over its pairs."""
    from ._added_capacity import summarize_pairs
    from .views import json_value

    if "added_capacity" not in result:
        return {}
    found: dict[tuple, list] = {variant: [] for variant in groups}
    for pair in pairs:
        found[keys[pair[1]][0]].append(result["added_capacity"][pair])
    return {
        "added_capacity": [
            {
                "variant": _coordinate(variant[1]),
                **json_value(summarize_pairs(added)),
            }
            for variant, added in found.items()
            if added
        ]
    }


def _compared_offers(
    result: Mapping,
    plan: Iterable[ModelJob],
    pairs: Iterable[tuple[str, str]],
    report: StudyReport,
) -> dict | None:
    from ._offers import compare_offers

    if "healthy_loads" not in result:
        return None
    axis = report.get("axis")
    assert axis is not None
    coordinates = {job.row: job.coordinates for job in plan}
    loads = result["healthy_loads"]
    return compare_offers(
        (
            {key: value for key, value in coordinates[pair[0]].items() if key != axis},
            [
                (
                    coordinates[row][axis],
                    None if loads[row] is None else loads[row]["offered"],
                )
                for row in pair
            ],
        )
        for pair in pairs
    )


def _compared_draws(
    result: Mapping,
    plan: Iterable[ModelJob],
    pairs: Iterable[tuple[str, str]],
    report: StudyReport,
) -> dict | None:
    from ._draws import summarize_draws

    if "draw_differences" not in result:
        return None
    axis = report.get("axis")
    assert axis is not None
    coordinates = {job.row: job.coordinates for job in plan}
    chosen = set(pairs)
    return summarize_draws(
        (
            {key: value for key, value in coordinates[pair[0]].items() if key != axis},
            [coordinates[row][axis] for row in pair],
            difference,
        )
        for pair, difference in zip(
            result["pairs"], result["draw_differences"], strict=True
        )
        if pair in chosen
    )


def _draws_differ(view: Mapping | None) -> bool:
    return view is not None and bool(view["examples"])


def comparison_summary(
    result: Mapping, *, rows: Iterable[ModelJob], report: StudyReport
) -> dict:
    from .study import _comparison_grid, _scalar_metrics, _validate

    plan, keys, pairs, claim_pairs = _comparison_grid(rows, report)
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
    scalars = _scalar_metrics(report.get("metrics", ()), levels)
    values = _metric_values(plan, result["rows"], scalars, levels)
    metrics = [
        _medians(
            found,
            groups,
            pairs,
            result["rows"],
            values,
            report.get("significance"),
        )
        for found in result["metrics"]
    ]
    names = {found["metric"]: found["label"] for found in result["metrics"]}
    labels = {item["metric"]: item["label"] for item in metrics}
    for item in metrics:
        _write_times(item, names[item["metric"]])
    claims = _claim_views(result, report, claim_pairs, values)
    for name, view in claims.items():
        view["text"] = _claim_text(name, view, labels[view["metric"]])
        if view["metric"].startswith("bac."):
            compared = _compared_offers(result, plan, claim_pairs[name], report)
            if compared is not None:
                view["load_comparison"] = compared
                if compared["status"] != "same_total":
                    view["text"] += f"; {compared['text']}"
        if view["metric"].startswith(("bac.", "draw_losses.")):
            draws = _compared_draws(result, plan, claim_pairs[name], report)
            if draws is not None:
                view["draw_comparison"] = draws
                if _draws_differ(draws):
                    view["text"] += f"; {draws['text']}"
    return {
        "axis": report.get("axis"),
        "baseline": _coordinate(baseline[1]),
        "variants": [_coordinate(variant) for _, variant in groups],
        "pairs_per_variant": len(groups[baseline]),
        **_items(result, "same_model_rows"),
        "metrics": metrics,
        **_healthy_loads(result, groups),
        **(
            {"load_comparison": _compared_offers(result, plan, pairs, report)}
            if "healthy_loads" in result
            else {}
        ),
        **(
            {"draw_comparison": draws}
            if (draws := _compared_draws(result, plan, pairs, report)) is not None
            else {}
        ),
        **_added_capacity(result, groups, keys, pairs),
        "claims": claims,
        "descriptive": all("post_hoc" in claim for claim in claims.values()),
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


def _same_model_lines(summary: Mapping) -> list[str]:
    return [
        f"Same model: {', '.join(group)}"
        for group in summary.get("same_model_rows", ())
    ]


def _load_rows(variants: Sequence[Mapping]) -> list[list[str]]:
    """Write the healthy load of each variant: a range where its rows differ."""

    def row(label: str, name: str) -> list[str]:
        from netlab_model import read_fraction

        ranges = [item[name] for item in variants]
        ends = [view[side] for view in ranges if view for side in ("low", "high")]
        units = list(dict.fromkeys(end["unit"] for end in ends))
        texts = iter(_in_order([read_fraction(end["exact"]) for end in ends], 6))
        cells = []
        for item, view in zip(variants, ranges, strict=True):
            cell = "none"
            if view is not None:
                cell = " to ".join(dict.fromkeys((next(texts), next(texts))))
                if len(units) > 1:
                    cell += f" {view['low']['unit']}"
            if "planned" in item and item["count"] < item["planned"]:
                cell += f" ({item['count']} of {item['planned']})"
            cells.append(cell)
        return [f"{label}, {units[0]}" if len(units) == 1 else label, *cells]

    if all(item["delivered_in_full"] is not False for item in variants):
        return [row("offered and delivered without failures", "offered")]
    return [row(f"{name} without failures", name) for name in ("offered", "delivered")]


ADDED_LABELS = {
    "added_capex": "added CAPEX",
    "added_limit": "added limit",
    "added_mean_delivery": "added mean delivery",
    "capex_per_added_limit": "CAPEX per {rate} of added limit",
    "capex_per_added_mean_delivery": "CAPEX per {rate} of added mean delivery",
    "reconnected_lines": "earlier lines reconnected",
}


PRICED_ONLY = "only the equipment that the author priced"

NO_PRICES = "the models state no prices of equipment"

PLAIN_STATUSES = {
    "no gain",
    "worse",
    "saves",
    "no added cost",
    "no prices",
    "no answer",
}
"""The cells of the table that need no note."""


def offered_text(entries: Iterable[Mapping]) -> str:
    """The load of a mean delivery, which its gain and its price depend on."""
    loads = [load for entry in entries for load in entry.get("offered", ())]
    if not loads or len({load["unit"] for load in loads}) > 1:
        return " at the planned demand"
    texts = _in_order(sorted(_amount(load) for load in loads), 6)
    return (
        f" at the planned {' to '.join(dict.fromkeys((texts[0], texts[-1])))} "
        + (loads[0]["unit"])
    )


def added_rate(summaries: Iterable[Mapping]) -> str:
    """The unit of rate that the prices are for."""
    units = {
        item[field]["median"]["unit"]
        for item in summaries
        for field in ("added_limit", "added_mean_delivery")
        if item[field]["median"] is not None
    }
    return units.pop() if len(units) == 1 else "rate unit"


def unpriced(entry: Mapping) -> bool:
    """Whether every pair with an answer has no price of equipment on either side."""
    found = entry["excluded"].keys()
    return not entry["count"] and "no prices" in found <= {"no prices", "no answer"}


def left_out(entry: Mapping) -> str:
    """Count the pairs without a value by what they have instead."""
    return ", ".join(f"{n} {status}" for status, n in entry["excluded"].items())


def _added_lines(summary: Mapping) -> list[str]:
    """Write what the extra capacity buys, with a price if the equipment has one."""
    from ._added_capacity import says_something

    variants = summary.get("added_capacity", ())
    if not says_something(variants):
        return []
    rows, notes = [], []
    told: set[tuple] = set()
    rate = added_rate(variants)
    for field, text in ADDED_LABELS.items():
        label = text.format(rate=rate)
        found = [item[field] for item in variants]
        known = [item["median"] for item in found if item["median"] is not None]
        units = {median["unit"] for median in known} - {None}
        texts = iter(_in_order([_amount(median) for median in known], 4))
        cells = []
        for item, entry in zip(variants, found, strict=True):
            excluded, name = entry["excluded"], item["variant"]["value"]
            if entry["median"] is None:
                cell = next(iter(excluded)) if len(excluded) == 1 else "none"
            else:
                cell = next(texts)
                if field == "reconnected_lines":
                    cell = " to ".join(dict.fromkeys(map(str, entry["range"])))
                elif field == "added_capex" and cell.startswith("-"):
                    cell = f"saves {cell[1:]}"
                if len(units) > 1 and entry["median"]["unit"]:
                    cell += f" {entry['median']['unit']}"
            if 0 < entry["count"] < entry["planned"]:
                cell += f" ({entry['count']} of {entry['planned']})"
            cells.append(cell)
            # A price left out for the reason of its cost or gain needs no second note.
            reasons = [text for text in entry["reasons"] if (name, text) not in told]
            told.update((name, text) for text in reasons)
            if reasons and (entry["count"] or excluded.keys() - PLAIN_STATUSES):
                notes.append(
                    f"  {label}, {name}: "
                    + ". ".join(filter(None, (left_out(entry), "; ".join(reasons))))
                )
        if len(units) == 1:
            label += f", {units.pop()},"
        if field.endswith("mean_delivery"):
            label += offered_text(item["added_mean_delivery"] for item in variants)
        rows.append([label.removesuffix(","), *cells])
    names = [str(item["variant"]["value"]) for item in variants]
    head = f"extra capacity against {summary['baseline']['value']}"
    return [
        *_table([[head, *names], *rows]),
        f"  {NO_PRICES}"
        if all(unpriced(item["added_capex"]) for item in variants)
        else f"  CAPEX counts {PRICED_ONLY}",
        *notes,
    ]


def _comparison_lines(summary: Mapping) -> list[str]:
    count = summary["pairs_per_variant"]
    names = [str(variant["value"]) for variant in summary["variants"]]
    whole = [item for item in summary["metrics"] if item["variants"]]
    shares = [item["metric"].startswith("bac.") for item in whole]
    # The load goes with the shares that depend on it.
    first = shares.index(True) if True in shares else len(whole)
    partial = any(
        item["pairs"]["usable"] < item["pairs"]["planned"]
        for item in summary["metrics"]
    )

    def label(item: Mapping) -> str:
        if not partial:
            return item["label"]
        pairs = item["pairs"]
        noun = "pair" if pairs["planned"] == 1 else "pairs"
        text = (
            f"{item['label']} ({pairs['usable']} of {pairs['planned']} {noun} usable)"
        )
        if "common_points" in item:
            points = item["common_points"]
            text += f", {points} common point{'' if points == 1 else 's'}"
            if points < count:
                text += f", {count - points} excluded"
        return text

    rows = [
        [label(item), *(cell["text"] for cell in item["variants"])] for item in whole
    ]
    if "healthy_load" in summary:
        rows[first:first] = _load_rows(summary["healthy_load"])
    header = "median" if partial else f"median, {count} pair{'' if count == 1 else 's'}"
    lines = _table([[header, *names], *rows])
    if True in shares:
        lines.append(
            "  BAC and BW@: count the failures asked about, by weight, not time"
        )
    compared = summary.get("load_comparison")
    if compared is not None and compared["status"] != "same_total":
        subject = "BAC and BW@: " if True in shares else ""
        lines.append(f"  {subject}{compared['text']}")
    if _draws_differ(drawn := summary.get("draw_comparison")):
        assert drawn is not None
        lines.append(f"  {drawn['text']}")
    lines.extend(_added_lines(summary))
    for item in summary["metrics"]:
        if "reason" in item:
            name = item["label"] if item["variants"] else label(item)
            lines.append(f"  {name}: no median, {item['reason']}")
        lines.extend(
            f"  {item['label']}, {cell['variant']['value']}: {note}"
            for cell in item["variants"]
            for note in cell["notes"]
        )
    if late := [item["label"] for item in summary["metrics"] if item["post_hoc"]]:
        lines.append(f"  chosen after the run: {'; '.join(late)}")
    if summary["claims"]:
        lines.extend(f"  {claim['text']}" for claim in summary["claims"].values())
    else:
        lines.append("  descriptive: no claims were declared")
    lines.extend(_same_model_lines(summary))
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


def size_text(case: Case) -> str:
    """How much of its study one static case stands for."""
    weight = Fraction(case.weight)
    if case.weight_kind == "occurrences":
        return f"{weight} of {case.iterations} draws"
    return f"chance {_in_order([weight, 1], 6)[0]}"


def answer_lines(case: Case) -> list[str]:
    """Give the answer of one static case; a flow has a line for each pair."""
    if case.failure is not None:
        return [f"no answer: {case.failure.message}"]
    if case.kind == "max_scale":
        line = _scale_text(case)
        if case.offer.excused.amount:
            line += f" · {_excused_text(_excused_view(case))} excused at scale 1"
        return [line]
    if case.kind == "max_flow":
        flows = _in_order([pair.flow.amount for pair in case.pairs], 6)
        return [
            f"{', '.join(pair.sources)} to {', '.join(pair.destinations)}: "
            f"{flow} {pair.flow.unit}"
            for pair, flow in zip(case.pairs, flows, strict=True)
        ]
    (line,) = delivery_lines([_delivery(case)])
    if case._total("excused"):
        line += f" · {_excused_text(_excused_view(case))} excused"
    return [line]


def case_lines(outcome: Outcome, offset: int) -> list[str]:
    """Describe one static case: its size, its answer and what failed."""
    case = outcome.cases[offset]
    label = _study_label(case.study, case.state)
    lines = answer_lines(case)
    if case.has_delay_reading:
        lines.extend(
            _delay_reading_text(delay, case.rate_unit)
            for delay in case.delay_within
            if isinstance(delay.within, tuple)
        )
    return [
        f"{outcome.name} case {offset}{label}, {size_text(case)}",
        *(f"  {line}" for line in lines),
        *(
            f"  {name}"
            for name in _cause_names(case.causes)
            or _state_names(case)
            or ([] if case.state else ["no failure"])
        ),
    ]


def time_run_lines(outcome: Outcome, study_index: int, run_index: int) -> list[str]:
    """Describe one time run: its loss, its work, and what failed."""
    run = outcome.time_studies[study_index].runs[run_index]
    draw = "" if run.occurrence is None else f" draw {run.occurrence}"
    label = _time_run_label(run)
    texts = [loss_text(run)]
    if (lost_for := loss_time(run)) is not None:
        texts.append(lost_for["text"])
    if (finish := run.finish) is not None:
        texts.append(finish_line(finish))
    views = work_view(run), health_view(run), campaigns_view(run)
    texts.extend(work_lines(run, *views, whole=True))
    texts.extend(_tunnel_lines(tunnels_view(run)))
    texts.extend(loss_places(run))
    return [
        f"{outcome.name} case {run.index}{draw}{label}",
        *(f"  {text}" for text in texts),
        *(
            f"  {name}"
            for name in _time_causes(run) or ([] if run.task else ["no failure"])
        ),
    ]
