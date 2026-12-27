"""What maintenance and health policies came to in a time study, over all its runs."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING

from .._time_work import covered_time, unhealthy_time
from ..results import Quantity
from .campaign import length, named, weighted_runs

if TYPE_CHECKING:
    from .._time_work import TaskWork
    from ..results import TimeStudy

MAINTENANCE_METRICS_VERSION = "2"
HEALTH_METRICS_VERSION = "1"
FINISH_METRICS_VERSION = "1"


@dataclass(frozen=True)
class MaintenanceMetrics:
    """The work of one plan over the weighted runs of a study.

    ``mean_left`` counts the tasks that never started or did not finish.
    ``mean_end`` is when the last task ended, and has a value only if every run
    finished all of them. ``mean_waited`` adds the waits of all tasks.
    ``max_concurrent`` is the greatest number of tasks under way at the same
    instant in a weighted run. A visit ends just before its right boundary.
    ``reasons`` says why a reading is None.
    """

    mean_done: Fraction
    mean_left: Fraction
    mean_interrupted: Fraction
    mean_end: Quantity | None
    mean_waited: Quantity
    max_concurrent: int
    reasons: Mapping[str, str]


@dataclass(frozen=True)
class HealthMetrics:
    """The groups of one health policy over the weighted runs of a study.

    ``mean_broken`` counts the groups that broke the policy at some time.
    ``mean_unhealthy`` and ``mean_drained`` are the time in which at least one
    group broke it, and in which automation drained at least one.
    """

    mean_broken: Fraction
    mean_unhealthy: Quantity
    mean_drained: Quantity


@dataclass(frozen=True)
class FinishMetrics:
    """How the weighted runs of a study stood against ``finish_by``.

    ``in_time`` is the share of runs whose work was over by then. ``left`` is the
    share that left work or closed a campaign, so nothing says how late they are.
    ``mean_late`` and ``most_late`` count a run in time as zero, and have a value
    only if ``left`` is zero. ``reasons`` says why a reading is None.
    """

    in_time: Fraction
    left: Fraction
    mean_late: Quantity | None
    most_late: Quantity | None
    reasons: Mapping[str, str]


FINISH_FIELDS = tuple(FinishMetrics.__annotations__)[:-1]
MAINTENANCE_FIELDS = tuple(MaintenanceMetrics.__annotations__)[:-1]
HEALTH_FIELDS = tuple(HealthMetrics.__annotations__)


def _peak_work(tasks: Iterable[TaskWork]) -> int:
    changes: Counter[Fraction] = Counter()
    for task in tasks:
        for visit in task.visits:
            if visit.interval is not None:
                start, end = visit.interval
                changes[start.amount] += 1
                changes[end.amount] -= 1
    concurrent = peak = 0
    for instant in sorted(changes):
        concurrent += changes[instant]
        peak = max(peak, concurrent)
    return peak


def maintenance_metrics(
    study: TimeStudy, plan: str | None = None
) -> MaintenanceMetrics:
    """Reduce the runs of a study to the readings of one maintenance plan.

    Name the plan if the question has several. Every weighted run must cover its
    whole window.
    """
    runs, mean = weighted_runs(study)
    if not runs[0].plans:
        raise ValueError("The question has no maintenance plan")
    plan = named("maintenance plan", [p.plan for p in runs[0].plans], plan)
    unit = runs[0].time_unit
    reasons = {}
    rows, ends, waited, interrupted = [], [], [], []
    max_concurrent = 0
    for run in runs:
        row = next(p for p in run.plans or () if p.plan == plan)
        left = row.not_started + row.not_finished
        if row.end is None:
            state = f"left {left} tasks of {plan}" if left else f"had no work of {plan}"
            reasons.setdefault("mean_end", f"Case {run.index} {state}")
        else:
            ends.append(row.end.amount)
        tasks = [task for task in run.tasks or () if task.plan == plan]
        rows.append((row.done, left))
        waited.append(length(w.interval for task in tasks for w in task.waits))
        interrupted.append(sum(len(task.interrupted) for task in tasks))
        max_concurrent = max(max_concurrent, _peak_work(tasks))
    return MaintenanceMetrics(
        mean_done=mean(done for done, _ in rows),
        mean_left=mean(left for _, left in rows),
        mean_interrupted=mean(interrupted),
        mean_end=None if reasons else Quantity(mean(ends), unit),
        mean_waited=Quantity(mean(waited), unit),
        max_concurrent=max_concurrent,
        reasons=reasons,
    )


def finish_metrics(study: TimeStudy) -> FinishMetrics:
    """Reduce the runs of a study to how they met the question's ``finish_by``.

    Every weighted run must cover its whole window.
    """
    runs, mean = weighted_runs(study)
    found = [finish for run in runs if (finish := run.finish) is not None]
    if not found:
        raise ValueError("The question has no finish_by")
    late = [item.late for item in found if item.late is not None]
    reasons: dict[str, str] = {}
    average = most = None
    if len(late) == len(runs):
        average = Quantity(mean(item.amount for item in late), runs[0].time_unit)
        most = max(late, key=lambda item: item.amount)
    else:
        case, item = next(
            (r.index, f) for r, f in zip(runs, found, strict=True) if f.late is None
        )
        state = "closed a campaign" if item.status == "closed" else "left work"
        reasons.update(
            dict.fromkeys(("mean_late", "most_late"), f"Case {case} {state}")
        )
    return FinishMetrics(
        in_time=mean(item.status == "in_time" for item in found),
        left=mean(item.end is None for item in found),
        mean_late=average,
        most_late=most,
        reasons=reasons,
    )


def health_metrics(study: TimeStudy, policy: str | None = None) -> HealthMetrics:
    """Reduce the runs of a study to the readings of one health policy.

    Name the policy if the question has several. Every weighted run must cover
    its whole window.
    """
    runs, mean = weighted_runs(study)
    if not runs[0].health:
        raise ValueError("The question has no health policy")
    policies = list(dict.fromkeys(group.policy for group in runs[0].health))
    policy = named("health policy", policies, policy)
    unit = runs[0].time_unit
    groups = [[g for g in run.health or () if g.policy == policy] for run in runs]
    return HealthMetrics(
        mean_broken=mean(sum(bool(g.unhealthy) for g in row) for row in groups),
        mean_unhealthy=Quantity(mean(map(unhealthy_time, groups)), unit),
        mean_drained=Quantity(
            mean(
                covered_time(
                    (start.amount, stop.amount)
                    for group in row
                    for start, stop in (span.interval for span in group.drains)
                )
                for row in groups
            ),
            unit,
        ),
    )
