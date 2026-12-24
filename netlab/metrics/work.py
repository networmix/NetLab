"""What maintenance and health policies came to in a time study, over all its runs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING

from .._time_work import covered_time, unhealthy_time
from ..results import Quantity
from .campaign import length, named, weighted_runs

if TYPE_CHECKING:
    from ..results import TimeStudy

MAINTENANCE_METRICS_VERSION = "1"
HEALTH_METRICS_VERSION = "1"


@dataclass(frozen=True)
class MaintenanceMetrics:
    """The work of one plan over the weighted runs of a study.

    ``mean_left`` counts the tasks that never started or did not finish.
    ``mean_end`` is when the last task ended, and has a value only if every run
    finished all of them. ``mean_waited`` adds the waits of all tasks.
    ``reasons`` says why a reading is None.
    """

    mean_done: Fraction
    mean_left: Fraction
    mean_interrupted: Fraction
    mean_end: Quantity | None
    mean_waited: Quantity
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


MAINTENANCE_FIELDS = tuple(MaintenanceMetrics.__annotations__)[:-1]
HEALTH_FIELDS = tuple(HealthMetrics.__annotations__)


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
    return MaintenanceMetrics(
        mean_done=mean(done for done, _ in rows),
        mean_left=mean(left for _, left in rows),
        mean_interrupted=mean(interrupted),
        mean_end=None if reasons else Quantity(mean(ends), unit),
        mean_waited=Quantity(mean(waited), unit),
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
