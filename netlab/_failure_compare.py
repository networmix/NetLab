"""The failures of one run beside the same failures of another."""

from __future__ import annotations

from fractions import Fraction
from functools import cached_property
from typing import TYPE_CHECKING, Any, cast

from ._diff import _PACKAGE_WARNINGS, compare_projected, project
from ._diff_answers import (
    INCOMPLETE,
    _key,
    answer_pairs,
    placed_key,
    timed_key,
    timed_largest,
)
from ._failure_case import Failures
from ._failure_list import (
    Failure,
    FailureList,
    _time_lists,
    combined,
    gather,
    has_loss,
    reading_view,
)
from ._traffic import rounding_view
from .topology import topology

if TYPE_CHECKING:
    from .results import Run

Object = dict[str, Any]

# What a list calls a reading, and what the comparison of the answers calls it.
_PLACED = {
    "after": "largest.lost_share",
    "healthy": "healthy.lost_share",
    "excused": "largest.excused",
    "stretch": "largest.path_stretch",
    "fullest": "largest.utilization",
}
_TIMED = {
    "during": "largest.during.lost_share",
    "convergence": "largest.convergence",
}
_CASE = {"after": "lost_share", "stretch": "path_stretch", "fullest": "utilization"}
_RUN = {"during": "during.lost_share", "convergence": "convergence"}
# The loss at the end of a run answers for the failure where no placement does.
_END, _RUN_END = "largest.end.lost_share", "end.lost_share"


Timed = tuple[str, int]
"""A question over time and the position of its study."""


def _taken(metrics: Object, names: dict[str, str]) -> Object:
    return {name: metrics[key] for name, key in names.items() if key in metrics}


def _alike(x: Object, y: Object) -> bool:
    """Whether two cases with one name are one failure. Two draws can differ in it."""
    return bool(x and y) and x["causes"] == y["causes"]


class _Compared:
    """The answers of two runs, paired, and the lists of failures of each run."""

    def __init__(self, before: Run, after: Run) -> None:
        left, right = project(before), project(after)
        self.answered = bool(left["answers"] and right["answers"])
        self.group = compare_projected(left, right)
        self.before, self.after = before, after
        self.pairs = {
            (question, study, state): (match, pair)
            for (question, _, study, state), match, pair in answer_pairs(left, right)
        }
        self.warnings = {
            (one["question"], one["study"], _key(one["state"])): one["warnings"]
            for one in self.group["pairs"][0]["answers"]
        }
        self.others = {
            (one.question, one.name, _key(one.state or [])): one
            for one in gather(after)
            if one.type != "loss_over_time"
        }
        self.time_lists: dict[Timed, FailureList] = {}

    @cached_property
    def after_reader(self) -> Failures:
        assert self.after.model is not None
        return Failures(self.after, topology(self.after.model))

    def timed(self, source: Timed) -> tuple:
        """The key of a study over time of the first run."""
        question, index = source
        study = self.before[question].time_studies[index]
        return question, study.name, _key(study.task or [])

    def other_time(self, match: tuple) -> list[Failure]:
        """The runs of the study of the second run with this key."""
        question, _, name, state = match
        if question not in tuple(self.after):
            return []
        outcome = self.after[question]
        for index, study in enumerate(outcome.time_studies):
            if (study.name, _key(study.task or [])) == (name, state):
                key = (question, index)
                if key not in self.time_lists:
                    self.time_lists.update(
                        ((question, one.study), one)
                        for one in _time_lists(question, outcome)
                    )
                listed = self.time_lists.get(key)
                return [] if listed is None else list(listed.failures)
        return []

    def same_runs(self, rows: list[Failure]) -> list[Failure]:
        """The runs of the second run with these failures, if no list of its has them."""
        names = {timed_key(one.timed) for one in rows if one.timed is not None}
        return [
            one
            for source in _sources(rows)
            for one in self.other_time(self.pairs[self.timed(source)][0])
            if one.timed is not None and timed_key(one.timed) in names
        ]

    def largest(
        self, rows: list[Failure], others: list[Failure], names: dict[str, str]
    ) -> Object:
        """The largest readings over time of one list, from its own runs on each side."""
        sources, theirs = _sources(rows), _sources(others)
        if not sources:
            return {}
        match, pair = self.pairs[self.timed(sources[0])]
        metrics = pair.metrics(timed_largest(rows), timed_largest(others))
        several = len(sources) > 1 or len(theirs) > 1
        if several or (theirs and self.key_after(theirs[0]) != match):
            # The runs answer different questions, so no reason of one pair holds.
            for item in metrics.values():
                item.update(delta=None, reason="different time questions")
        return _taken(metrics, names)

    def key_after(self, source: Timed) -> tuple:
        question, index = source
        study = self.after[question].time_studies[index]
        return question, "loss_over_time", study.name, _key(study.task or [])

    def case(self, key: tuple, name: str | None, names: dict[str, str]) -> Object:
        """The readings of one failure beside those of the same failure."""
        _, pair = self.pairs[key]
        x = {} if name is None else pair.before["cases"].get(name, {})
        if not x:
            return {}
        y = pair.after["cases"].get(name, {})
        if y and not _alike(x, y):
            return _taken(pair.case(x, {}, "different failures in this draw"), names)
        return _taken(pair.case(x, y), names)


def _sources(rows: list[Failure]) -> list[Timed]:
    found = [(one.timed.question, one.timed.study) for one in rows if one.timed]
    return list(dict.fromkeys(found))


def _loss_key(*values: Fraction | None) -> tuple[int, Fraction]:
    highest = max((value for value in values if value is not None), default=Fraction(0))
    return (0 if highest else 1 if None in values else 2), -highest


def _loss_of(failure: Failure | None) -> Fraction | None:
    reading = None if failure is None else failure.part("after")
    return None if reading is None else cast(Fraction | None, reading.value)


def _list(listed: FailureList, compared: _Compared) -> Object:
    over_time = listed.type == "loss_over_time"
    rows = list(listed.failures)
    key = (
        compared.timed((listed.question, listed.study))
        if over_time
        else (listed.question, listed.name, _key(listed.state or []))
    )
    match, pair = compared.pairs[key]
    other = None
    if over_time:
        metrics, others, placed = {}, compared.other_time(match), []
    else:
        whole = pair.metrics(pair.before["metrics"], pair.after["metrics"])
        metrics = _taken(whole, _PLACED)
        other = compared.others.get((match[0], *match[2:]))
        others = [] if other is None else list(other.failures)
        placed = [one for one in others if not one.healthy]
        if not _sources(others):
            others = compared.same_runs(rows)
    rounding = pair.rounding
    for source in _sources(rows):
        rounding = rounding or compared.pairs[compared.timed(source)][1].rounding
    end = "after" if over_time else "simulated"
    metrics |= compared.largest(rows, others, _TIMED | {end: _END})
    # What the second run says itself. The comparison has only what both of them know.
    failed = [one for one in others if not one.healthy]
    theirs = {}

    def largest(label: str, cases: list[Failure], phase: str) -> None:
        reading = combined(cases, [phase])
        theirs[label] = reading.view()
        if not reading.value:
            return
        tied = [
            one
            for one in cases
            if (part := one.part(phase)) is not None and part.value == reading.value
        ]
        at = tied[0]
        scope = other
        if at.timed is not None:
            scope = compared.time_lists.get((at.timed.question, at.timed.study), scope)
        if scope is not None:
            theirs[label]["at_case"] = compared.after_reader._case_name(scope, at) | {
                "tied": len(tied) - 1
            }

    if over_time or placed:
        largest("after", failed if over_time else placed, "after")
    if placed:
        largest("fullest", placed, "utilization")
    if _sources(failed):
        for name in ("during", "convergence"):
            largest(name, failed, name)
        if not over_time:
            # Without a placement, the runs have it as the loss after convergence.
            last = "simulated" if failed[0].static is not None else "after"
            largest("simulated", failed, last)
    twins = {timed_key(one.timed): one for one in others if one.timed is not None}
    same = {placed_key(one.case): one for one in placed if one.case is not None}
    found, known = [], set()
    loss_order = {}
    show_losses = has_loss(rows) or has_loss(placed) or has_loss(others)
    for one in rows:
        row: Object = {"case": one.position}
        twin = None
        if one.case is not None:
            known.add(name := placed_key(one.case))
            row |= compared.case(key, name, _CASE)
            sides = (side["cases"].get(name, {}) for side in (pair.before, pair.after))
            if name in same and _alike(*sides):
                twin = same[name]
                part = twin.part("utilization")
                row["their_fullest"] = None if part is None else reading_view(part)
        if one.timed is not None:
            name = timed_key(one.timed)
            if over_time:
                known.add(name)
            source = compared.timed((one.timed.question, one.timed.study))
            row |= compared.case(source, name, _RUN | {end: _RUN_END})
            if over_time and name is not None and name in twins:
                twin = twins[name]
        if twin is not None and (part := twin.part("after")) is not None:
            row["their_after"] = reading_view(part)
        if show_losses:
            loss_order[one.position] = _loss_key(_loss_of(one), _loss_of(twin))
        found.append(row)
    left, right = pair.before["cases"], pair.after["cases"]
    places = {key: index for index, key in enumerate(sorted(set(loss_order.values())))}
    return {
        "question": listed.question,
        "study": listed.study,
        "after_study": match[2],
        "reason": pair.reason,
        "unanswered": pair.unanswered,
        "rounding": rounding and rounding_view(rounding),
        "warnings": compared.warnings[key],
        "metrics": metrics,
        "theirs": theirs,
        "show_losses": show_losses,
        "loss_order": {case: places[key] for case, key in loss_order.items()},
        "stopped": {
            side: sum(
                one.timed is not None and one.timed.run.gap is not None for one in each
            )
            for side, each in (("before", rows), ("after", others))
        }
        if pair.reason == INCOMPLETE
        else None,
        "rows": found,
        "added": sum(
            name in right
            and not (name in known and _alike(left.get(name, {}), right[name]))
            for name in pair.cases
        ),
    }


def compared_failures(before: Run, after: Run) -> Object:
    compared = _Compared(before, after)
    # Warnings explain why two answers may differ, so there have to be two.
    warnings = compared.group["pairs"][0]["warnings"] if compared.answered else []
    return {
        "changes": compared.group["changes"],
        "warnings": warnings,
        "warning_states": {
            message: state
            for state, message in _PACKAGE_WARNINGS.values()
            if message in warnings
        },
        "lists": [_list(listed, compared) for listed in gather(before)],
    }
