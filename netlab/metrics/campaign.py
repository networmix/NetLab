"""What the campaigns of a time study came to, over all its runs."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING

from ..results import Quantity

if TYPE_CHECKING:
    from ..results import TimeRun, TimeStudy

CAMPAIGN_METRICS_VERSION = "1"


@dataclass(frozen=True)
class CampaignMetrics:
    """One campaign and the values of one field over the weighted runs of a study.

    ``finished`` and ``closed`` are the shares of runs that ended so, and
    ``time_to_finish`` is the mean from the start of the campaign. The affected
    targets are the different ones that were unhealthy with its values.
    ``mean_mixed`` is the time with more than one value of the field at once.
    ``reasons`` says why a reading is None.
    """

    finished: Fraction
    closed: Fraction
    time_to_finish: Quantity | None
    mean_affected: Fraction
    most_affected: Fraction
    mean_sick: Quantity
    most_values: Fraction | None
    mean_mixed: Quantity | None
    reasons: Mapping[str, str]


CAMPAIGN_FIELDS = tuple(CampaignMetrics.__annotations__)[:-1]


def partial_window(run: TimeRun) -> str | None:
    """Say why a run does not cover its whole window, or None if it does."""
    start, end = run.covered
    if run.status == "incomplete_baseline":
        reason = f"Case {run.index} has an incomplete baseline"
    elif start.amount != 0 or end != run.horizon:
        reason = f"Case {run.index} covers only part of its observation window"
    else:
        return None
    return f"{reason} ({run.reason})" if run.reason else reason


def named(kind: str, names: list[str], name: str | None) -> str:
    if name is None and len(names) == 1:
        return names[0]
    if name in names:
        return name
    known = ", ".join(names)
    if name is not None:
        raise ValueError(f"The question has no {kind} {name!r}, only {known}")
    raise ValueError(f"Name one {kind} of the question: {known}")


def length(periods: Iterable[tuple[Quantity, Quantity]]) -> Fraction:
    return sum((stop.amount - start.amount for start, stop in periods), Fraction(0))


def weighted_runs(
    study: TimeStudy,
) -> tuple[list[TimeRun], Callable[[Iterable[Fraction | int]], Fraction]]:
    """Give the runs that count and the mean over them, one amount for each run.

    Refuse a study in which one of them does not cover its whole window.
    """
    runs = [run for run in study.runs if run.weight]
    if not runs:
        raise ValueError("Time study has no positive case weight")
    for run in runs:
        if reason := partial_window(run):
            raise ValueError(reason)
    whole = sum((Fraction(run.weight) for run in runs), Fraction(0))

    def mean(amounts: Iterable[Fraction | int]) -> Fraction:
        weighted = (r.weight * a for r, a in zip(runs, amounts, strict=True))
        return sum(weighted, Fraction(0)) / whole

    return runs, mean


def campaign_metrics(
    study: TimeStudy, campaign: str | None = None, field: str | None = None
) -> CampaignMetrics:
    """Reduce the runs of a study to the readings of one campaign and one field.

    Name the campaign or the field if the question has several. Every weighted
    run must cover its whole window.
    """
    runs, mean = weighted_runs(study)
    if not runs[0].campaigns:
        raise ValueError("The question has no campaign")
    campaign = named("campaign", [c.campaign for c in runs[0].campaigns], campaign)
    courses = [
        next(c for c in run.campaigns or () if c.campaign == campaign) for run in runs
    ]
    unit = runs[0].time_unit

    reasons = {}
    times = []
    for run, course in zip(runs, courses, strict=True):
        if course.outcome != "finished" or course.finished is None:
            state = course.outcome.replace("_", " ")
            reasons["time_to_finish"] = f"Case {run.index} left the campaign {state}"
            break
        times.append(course.finished.amount - course.stages[0].start.amount)
    affected = [c.affected[-1][1] if c.affected else 0 for c in courses]

    most = mixed = None
    fields = [item.field for item in runs[0].values or ()]
    if field is None and len(fields) != 1:
        reason = f"The campaigns set several fields, name one of {', '.join(fields)}"
        reasons.update(most_values=reason, mean_mixed=reason)
    else:
        field = named("field", fields, field)
        values = [next(v for v in r.values or () if v.field == field) for r in runs]
        most = Fraction(max(item.most for item in values))
        several = (
            length(step.interval for step in item.steps if len(step.counts) > 1)
            for item in values
        )
        mixed = Quantity(mean(several), unit)
    return CampaignMetrics(
        finished=mean(course.outcome == "finished" for course in courses),
        closed=mean(course.outcome == "closed" for course in courses),
        time_to_finish=None if len(times) < len(runs) else Quantity(mean(times), unit),
        mean_affected=mean(affected),
        most_affected=Fraction(max(affected)),
        mean_sick=Quantity(
            mean(length(span.interval for span in c.sick) for c in courses), unit
        ),
        most_values=most,
        mean_mixed=mixed,
        reasons=reasons,
    )
