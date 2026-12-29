"""The failures that a record answers about, each with its loss, the greatest first."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction
from functools import cached_property
from itertools import islice
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, cast

from netlab_model import fraction_text

from ._combined import CombinedReading, PartReading, ReadingGap, combine_readings
from ._demand_columns import demand_column
from ._question_traffic import FailureKey, case_failures, run_failure, same_traffic
from ._run_course import (
    NEEDS_DELIVERY,
    NEEDS_RECOVERY,
    ConvergenceSpan,
    convergence_gap,
    convergence_reading,
    explained,
    last_change,
    routing_periods,
    spans_without_recovery,
)
from ._screen_data import _p99 as path_stretch
from ._view_moment import steps
from .metrics.model import _published as published
from .results import Quantity, _takes_nothing

if TYPE_CHECKING:
    from ._run_course import ConvergencePeriod
    from .results import Case, Fullest, Leaf, Outcome, Run, TimeRun
    from .topology import Topology


STRETCH_SHARE = 0.99
"""The share of delivered traffic whose path stretch a row states."""

_KINDS = {"link": "link", "wire": "link", "node": "node"}
_NONE = ("no_traffic", "no_change", "no_delay", "no_time", "interrupted")
"""The gaps of a reading that has nothing to measure."""


class Loss(NamedTuple):
    """The traffic of the whole network at once, without that of failed nodes."""

    offered: Fraction
    lost: Fraction
    excused: Fraction
    start: Fraction | None = None
    end: Fraction | None = None
    """The interval of a run over time with this loss. A placement has none."""

    def within(self, start: Fraction, end: Fraction) -> Loss:
        return Loss(self.offered, self.lost, self.excused, start, end)

    @property
    def share(self) -> Fraction:
        return self.lost / self.offered if self.offered else Fraction(0)

    @property
    def reading(self) -> PartReading:
        """The share that is lost. Without offered traffic there is none."""
        if not self.offered:
            return PartReading(None, ReadingGap("no_traffic"))
        return PartReading(self.share)

    def view(self) -> dict:
        return {
            "offered": float(self.offered),
            "lost": float(self.lost),
            "share": float(self.share),
            "excused": float(self.excused),
            "interval": None
            if self.start is None or self.end is None
            else {"start": float(self.start), "end": float(self.end)},
        }


def instant(value: Fraction) -> str:
    """A time as text that keeps it exact, such as ``12`` or ``1/3``."""
    return fraction_text(value)


@dataclass(eq=False)
class Followed:
    """One run of a time question, or the part of it around one event.

    It is kept because each reading of a run makes a new object.
    """

    question: str
    study: int
    position: int
    run: TimeRun
    period: ConvergencePeriod | None = None
    span: ConvergenceSpan | None = None
    """The part of a run without its route changes, in place of a period."""

    def __post_init__(self) -> None:
        run, period, span = self.run, self.period, self.span
        self.steps = steps(run)
        if span is not None:
            self.start, self.end = span.start, span.end
        else:
            bounds = run.covered if period is None else (period.start, period.end)
            self.start, self.end = (bound.amount for bound in bounds)
        self.traffic = [
            (
                max(row.start.amount, self.start),
                min(row.end.amount, self.end),
                Loss(
                    row.offered.amount,
                    sum((one.amount for one in row.loss.values()), Fraction(0)),
                    row.excused.amount,
                ),
                {why: one.amount for why, one in row.loss.items()},
            )
            for row in run.traffic or ()
            if row.start.amount < self.end and row.end.amount > self.start
        ]
        settled = run.stable_from if period is None else period.settled
        self.settled = None if settled is None else settled.amount
        self.spans: tuple[ConvergenceSpan, ...] = ()
        """The parts between the causes, if the run did not record its route changes."""
        self._longest: PartReading | None = None
        if run.recovery is None and self.start < self.end:
            self.spans, self._longest = spans_without_recovery(run)
        if span is not None:
            self.settled = span.settled
        elif period is None and settled is not None and last_change(run) is None:
            # The run was quiet from its last event, and its routes maybe before that.
            if windows := routing_periods(run, run.recovery):
                self.settled = windows[-1].settled
            elif self.spans and (rest := self.spans[-1].settled) is not None:
                self.settled = rest

    @property
    def is_part(self) -> bool:
        """Whether this is one part of the run, and not all of it."""
        return self.period is not None or self.span is not None

    @property
    def events(self) -> tuple[int, ...]:
        """Places in ``TimeRun.events`` of the events that began this part."""
        part = self.period or self.span
        return () if part is None else part.events

    @property
    def unproven(self) -> ReadingGap | None:
        """Why the losses of this part are unknown, if its bounds are not proven.

        Without the route changes of the run, an event can belong to the part before.
        """
        if self.span is None or self.span.proven:
            return None
        return ReadingGap("not_recorded", NEEDS_RECOVERY)

    @property
    def has_after(self) -> bool:
        """Whether the period includes any time with settled routes."""
        return self.settled is not None and self.settled < self.end

    @property
    def recorded(self) -> bool:
        return self.run.traffic is not None

    @property
    def one_state(self) -> bool:
        """Whether the same elements are down from the start of the run to its end."""
        return len(self.steps) == 1

    @property
    def during(self) -> Loss | None:
        """The greatest loss at any moment while routes still changed, with its interval."""
        stop = self.end if self.settled is None else self.settled
        rows = [row for row in self.traffic if row[0] < stop]
        if not rows:
            return None
        worst = max(range(len(rows)), key=lambda i: rows[i][2].share)
        loss, last = rows[worst][2], worst
        while last + 1 < len(rows) and rows[last + 1][2] == loss:
            last += 1
        return loss.within(rows[worst][0], min(rows[last][1], stop))

    @property
    def after(self) -> Loss | None:
        """The loss at the end, if routes have stopped changing by then, with its interval.

        None too if the next event came as soon as the routes were at rest.
        """
        if self.settled is None or self.settled >= self.end or not self.traffic:
            return None
        first, loss = len(self.traffic) - 1, self.traffic[-1][2]
        while first and self.traffic[first - 1][2] == loss:
            first -= 1
        start = max(self.traffic[first][0], self.settled)
        return loss.within(start, self.traffic[-1][1])

    def offers_as_first(self, when: Fraction | None = None) -> bool | None:
        """Whether every demand offers at the end, or then, what it does at the start.

        None if the run did not record what they offer.
        """
        rows = self.run.delivery
        if not rows:
            return None
        if when is None:
            when = max(row.interval[0].amount for row in rows)

        def offered(at: Fraction) -> dict[tuple[str, int], Fraction]:
            return {
                (row.demand, row.expansion): row.offered.amount
                for row in rows
                if row.interval[0].amount <= at < row.interval[1].amount
                and row.offered.amount
            }

        return offered(when) == offered(self.run.covered[0].amount)

    @property
    def unsettled(self) -> ReadingGap | None:
        """Why the run does not say when its routes came to rest, or None if it does."""
        if self.settled is not None:
            return None
        if self.span is not None:
            return self.span.reading.gap
        return convergence_gap(self.run, self.end)

    @property
    def without_time(self) -> ReadingGap:
        """Why this part has no time during convergence, if its routes were at rest."""
        gap = self.convergence.gap
        if gap is not None and gap.kind == "no_delay":
            return gap
        return ReadingGap("no_change")

    @property
    def loss_during(self) -> PartReading:
        """The greatest share lost while routes still changed."""
        if not self.recorded:
            return PartReading(None, ReadingGap("not_recorded", NEEDS_DELIVERY))
        if self.unproven is not None:
            return PartReading(None, self.unproven)
        if (loss := self.during) is None:
            return PartReading(None, self.unsettled or self.without_time)
        stop = self.end if self.settled is None else self.settled
        if not any(row[2].offered for row in self.traffic if row[0] < stop):
            return PartReading(None, ReadingGap("no_traffic"))
        gap = self.unsettled
        return PartReading(
            loss.share, gap if gap is None or gap.kind != "interrupted" else None
        )

    @property
    def loss_after(self) -> PartReading:
        """The share lost at the end, after routes have stopped changing."""
        if (gap := self.unsettled) is not None:
            return PartReading(None, gap)
        assert self.settled is not None
        if self.settled >= self.end:
            # The next event came as soon as the routes were at rest.
            return PartReading(None, ReadingGap("no_time"))
        if (loss := self.after) is None:
            return PartReading(None, ReadingGap("not_recorded", NEEDS_DELIVERY))
        return loss.reading

    @property
    def volume(self) -> PartReading:
        """All that the network lost. A run that ended before convergence lost more."""
        if not self.recorded:
            return PartReading(None, ReadingGap("not_recorded", NEEDS_DELIVERY))
        if self.unproven is not None:
            return PartReading(None, self.unproven)
        lost = sum(
            ((end - start) * loss.lost for start, end, loss, _ in self.traffic),
            Fraction(0),
        )
        gap = self.unsettled
        return PartReading(
            lost, self._cut if gap is None or gap.kind == "interrupted" else gap
        )

    @property
    def _cut(self) -> ReadingGap | None:
        """The end of a stopped run, if this part reaches to it."""
        return self.run.gap if self.end == self.run.covered[1].amount else None

    def over_periods(
        self,
        shares: list[Fraction],
        recorded: bool,
        empty: Literal["no_change", "no_time"],
    ) -> PartReading:
        """The greatest of the shares that the periods of convergence of the run lost.

        ``empty`` says why a run that came to rest has no time of this phase.
        """
        if not recorded or not self.recorded:
            return PartReading(None, ReadingGap("not_recorded", NEEDS_DELIVERY))
        if self.traffic and not any(row[2].offered for row in self.traffic):
            return PartReading(None, ReadingGap("no_traffic"))
        gap = self.unsettled
        if shares:
            return PartReading(max(shares), gap)
        if empty == "no_change":
            return PartReading(None, gap or self.without_time)
        return PartReading(None, gap or ReadingGap(empty))

    @property
    def convergence(self) -> PartReading:
        """The longest time from an event until the last change of a route it caused."""
        return explained(self._lasted, self.run)

    @property
    def _lasted(self) -> PartReading:
        if self.span is not None:
            return self.span.reading
        if self.period is not None:
            return self.period.convergence(self.run)
        unit = self.run.time_unit
        if windows := routing_periods(self.run, self.run.recovery):
            lasted = [one.lasted for one in windows if one.settled is not None]
            longest = max((one for one in lasted if one is not None), default=None)
            return convergence_reading(
                None if longest is None else Quantity(longest, unit), self.unsettled
            )
        if self._longest is not None:
            return self._longest
        return PartReading(None, self.unsettled or ReadingGap("not_recorded"))


@dataclass(eq=False)
class Failure:
    """One failure: its answer without time, its run over time, or both."""

    position: int
    causes: Sequence[Mapping]
    healthy: bool
    case: Case | None = None
    static: Loss | None = None
    timed: Followed | None = None
    others: list[Followed] = field(default_factory=list)
    """The other runs with the same elements down."""
    sets: dict[FailureKey, bool] = field(default_factory=dict)
    """Each set of causes that alone leads to a static case, and whether a run has it."""
    by_run: bool = False
    """Whether ``timed`` is the run that somebody named, and not one chosen here."""
    stretch: Fraction | None = None
    """The path stretch that 99% of the delivered traffic stays within, if recorded."""

    @property
    def runs(self) -> tuple[Followed, ...]:
        """All runs over time that followed this failure."""
        return () if self.timed is None else (self.timed, *self.others)

    @property
    def simulated_whole(self) -> bool:
        """Whether runs over time followed every set of causes of the failure."""
        return self.timed is not None and all(self.sets.values())

    def answered_by(self, run: Followed) -> Failure:
        """This failure as one of its runs has it."""
        others = [each for each in self.runs if each is not run]
        return replace(self, timed=run, others=others, by_run=True)

    @property
    def demand_factors(self) -> Mapping | None:
        """The share of its mean that each drawn demand offers. None if none is drawn."""
        if self.case is not None:
            return self.case._case.get("demand_factors")
        return None if self.timed is None else self.timed.run._row.get("demand_factors")

    @property
    def draw(self) -> int | None:
        """The number of the draw of the demand. None if the demand has its mean."""
        if self.demand_factors is None:
            return None
        if self.case is not None:
            trace = self.case._case.get("trace")
            return None if trace is None else trace["draw"]
        assert self.timed is not None
        return self.timed.run.occurrence

    @property
    def leaves(self) -> tuple[Leaf, ...]:
        """What each flow of the case offers and delivers."""
        assert self.case is not None
        if self.case._kind == "max_scale":
            if self.case.failure is not None or self.case.scale is None:
                return ()
            return self.case._recorded_leaves()
        return self.case.leaves

    @property
    def refusal(self) -> str | None:
        """The recorded reason that the static calculation has no answer."""
        failure = None if self.case is None or self.by_run else self.case.failure
        return None if failure is None else failure.message

    @property
    def after(self) -> Loss | None:
        """The loss of the case itself. Only without a placement a run answers for it."""
        if self.static is not None or self.timed is None or self.refusal is not None:
            return self.static
        return self.timed.after

    @property
    def simulated(self) -> Loss | None:
        """The loss at the end of the run that stands beside a placement."""
        if self.timed is None or (self.static is None and self.refusal is None):
            return None
        return self.timed.after

    @property
    def during(self) -> Loss | None:
        return None if self.timed is None else self.timed.during

    @property
    def loss_recorded(self) -> bool | None:
        """Whether the run kept its loss over time. None without a run.

        It tells a loss that nobody recorded from a run whose routes never changed.
        """
        return None if self.timed is None else self.timed.recorded

    def part(self, name: str) -> PartReading | None:
        """One reading of the failure, or None if nothing asks for it.

        It is the share lost ``after`` or ``during`` convergence or at the end of the
        run (``simulated``), the time of ``convergence``, the ``peak`` of the shares, or
        the ``utilization`` of the fullest link of its placement.
        """
        if name == "utilization":
            return None if self.case is None else utilization(self.case)
        if name == "after":
            if self.static is not None:
                return self.static.reading
            if (refusal := self.refusal) is not None:
                return _refused(refusal)
            if self.timed is None:
                return PartReading(None, ReadingGap("not_recorded"))
            return self.timed.loss_after
        if name == "peak":
            found = combined([self], ("after", "during", "simulated"))
            unknown = [
                gap
                for gap, _ in found.gaps
                if found.total == 0 or gap.kind not in _NONE
            ]
            return PartReading(
                cast(Fraction | None, found.value), unknown[0] if unknown else None
            )
        if name == "simulated" and self.static is None and self.refusal is None:
            return None
        if self.timed is None:
            return PartReading(None, ReadingGap("not_run"))
        part = {
            "during": self.timed.loss_during,
            "simulated": self.timed.loss_after,
            "convergence": self.timed.convergence,
        }[name]
        if part.gap is None and not self.by_run and not self.simulated_whole:
            # Another set of its causes has no run, and can lose more.
            return PartReading(part.value, ReadingGap("not_run"))
        return part


def has_loss(failures: Iterable[Failure]) -> bool:
    """Whether any case or run of a list lost traffic."""
    for one in failures:
        if any(loss and loss.lost for loss in (one.after, one.during, one.simulated)):
            return True
        # A run without its loss over time still says how much it lost.
        volume = None if one.timed is None else one.timed.run.lost
        if volume is not None and volume.amount > 0:
            return True
    return False


def case_fullest(case: Case | None) -> Fullest | None:
    """The fullest link direction of a placement, if it is recorded."""
    return None if case is None or not case.has_fullest else case.fullest


def _refused(refusal: str) -> PartReading:
    return PartReading(None, ReadingGap("calculation_failed", refusal))


def case_reading(case: Case) -> PartReading:
    """What a case answers: the share that it loses, or the least of its flows.

    A summary counts the cases with an answer by it, as a list does by its rows.
    """
    if case.failure is not None:
        return _refused(case.failure.message)
    if case.kind == "max_flow":
        flows = [pair.flow for pair in case.pairs]
        if not flows:
            return PartReading(None, ReadingGap("no_traffic"))
        return PartReading(min(flows, key=lambda flow: flow.amount))
    offered, delivered = (
        sum((rate.amount for rate in rates.values()), Fraction(0))
        for rates in (case.offered, case.delivered)
    )
    return Loss(offered, offered - delivered, Fraction(0)).reading


def utilization(case: Case) -> PartReading | None:
    """The share of its capacity that the fullest link of a placement has in use.

    It is None if the case leaves no link any capacity.
    """
    if case.failure is not None:
        return _refused(case.failure.message)
    if not case.has_fullest:
        return PartReading(None, ReadingGap("not_recorded"))
    return None if case.fullest is None else PartReading(case.fullest.share)


def reading_view(part: PartReading) -> dict:
    """One reading as a row has it: a value, whether it is a bound, and what lacks."""
    found = combine_readings("largest", [part])
    view = found.view()
    return {
        "value": view["value"],
        "bound": found.bound,
        "gap": view["gaps"][0] if view["gaps"] else None,
    }


def combined(failures: Iterable[Failure], names: Sequence[str]) -> CombinedReading:
    """The largest of these readings of some failures.

    A question that nobody followed over time leaves no reading over time unknown.
    """
    failures = list(failures)
    timed = any(one.timed is not None for one in failures)
    return combine_readings(
        "largest",
        [
            part
            for one in failures
            for name in names
            if (timed or name in ("after", "peak", "utilization"))
            and (part := one.part(name)) is not None
        ],
    )


@dataclass(eq=False)
class FailureList:
    """The failures of one study of one question, in the order of their loss."""

    question: str
    study: int
    name: str | None
    type: str
    state: Sequence[Any]
    rate_unit: str
    healthy: Failure | None
    rows: list[Failure]
    time_questions: list[str] = field(default_factory=list)
    time_unit: str | None = None

    @property
    def failures(self) -> Iterable[Failure]:
        return (*([] if self.healthy is None else [self.healthy]), *self.rows)

    @property
    def several_events(self) -> bool:
        """Whether a row is a run with a history of events in place of one failure."""
        return any(one.timed and not one.timed.one_state for one in self.rows)

    @cached_property
    def varies(self) -> str:
        """What tells the cases apart: ``failure``, ``demand`` or both."""
        if all(one.demand_factors is None for one in self.rows):
            return "failure"
        failed = any(one.causes for one in self.rows)
        return "demand_and_failure" if failed else "demand"

    def at(self, position: int) -> Failure:
        found = next((one for one in self.failures if one.position == position), None)
        if found is None:
            raise ValueError(
                f"{self.question}: study {self.study} has no case {position}"
            )
        return found


def _static_loss(row: Mapping, q: Fraction) -> tuple[Loss, int] | None:
    """What a case loses, and the units that it delivers."""
    if "demands" not in row:
        return None
    offered, delivered, excused = (
        sum(demand_column(cast(dict, row), name))
        for name in ("offered", "delivered", "excused")
    )
    return Loss(offered * q, (offered - delivered) * q, excused * q), delivered


def _static_lists(
    question: str, outcome: Outcome, references: Sequence[int | None] | None
) -> list[tuple[FailureList, dict]]:
    answer = outcome._inner
    assert answer is not None and outcome.q is not None
    cases, found = iter(outcome.cases), []
    for index, study in enumerate(answer["result"]["studies"]):
        rows, failing = [], {}
        for position, row in enumerate(study["cases"]):
            whole = position == 0 and _takes_nothing(study)
            one = Failure(position, row["causes"], whole, case := next(cases))
            if (lost := _static_loss(row, outcome.q)) is not None:
                one.static, delivered = lost
                if references is not None:
                    one.stretch = path_stretch(row, references, delivered).value
            rows.append(one)
            for failure in case_failures(case):
                failing.setdefault(failure, one)
                one.sets[failure] = False
            if whole:
                failing[None, ()] = one
        healthy = rows.pop(0) if rows and rows[0].healthy else None
        listed = FailureList(
            question,
            index,
            study["name"],
            outcome.type,
            study["state"],
            answer["rate_unit"],
            healthy,
            rows,
        )
        found.append((listed, failing))
    return found


def largest_scales(
    question: str, outcome: Outcome
) -> list[tuple[FailureList, Case, Fraction]]:
    """Each study of a ``max_scale`` answer in which a scale fits, with that scale."""
    if (outcome.type, outcome.status) != ("max_scale", "answered"):
        return []
    return [
        (listed, one.case, scale)
        for listed, _ in _static_lists(question, outcome, None)
        if (one := listed.healthy)
        and one.case
        and (scale := one.case.scale) is not None
    ]


def largest_scale(
    run: Run, question: str, study: int, *, addressed: bool = False
) -> FailureList | None:
    """The cases of a scale study, restricted to the healthy case for the default address."""
    outcome = run.get(question)
    if outcome is None or (outcome.type, outcome.status) != ("max_scale", "answered"):
        return None
    lists = [listed for listed, _ in _static_lists(question, outcome, None)]
    if not 0 <= study < len(lists):
        raise ValueError(f"{question} has no study {study}")
    listed = lists[study]
    if not addressed:
        listed.rows = []
        if listed.healthy is None:
            raise ValueError(f"{question}: study {study} has no case without failures")
    for one in listed.failures:
        if one.case is None or one.case.failure is not None or one.case.scale is None:
            continue
        leaves = one.leaves
        offered = sum((leaf.offered.amount for leaf in leaves), Fraction(0))
        delivered = sum((leaf.delivered.amount for leaf in leaves), Fraction(0))
        one.static = Loss(offered, offered - delivered, Fraction(0))
    return listed


def _time_lists(question: str, outcome: Outcome) -> list[FailureList]:
    found = []
    for index, study in enumerate(outcome.time_studies):
        rows = [
            Failure(
                position,
                run._row["case"]["causes"],
                run.control,
                timed=Followed(question, index, position, run),
            )
            for position, run in enumerate(study.runs)
        ]
        healthy = next((one for one in rows if one.healthy), None)
        if rows:
            run = study.runs[0]
            found.append(
                FailureList(
                    question,
                    index,
                    study.name,
                    outcome.type,
                    (),
                    run.rate_unit,
                    healthy,
                    [one for one in rows if one is not healthy],
                    [question],
                    run.time_unit,
                )
            )
    return found


def _join(listed: FailureList, failing: dict, timed: FailureList) -> bool:
    """Give the cases of a placement the runs over time with the same failures.

    The two questions offer the same by their definitions. Tells whether every run has
    found its case. The others need a list of their own.
    """
    pairs, complete = [], True
    for one in timed.failures:
        assert one.timed is not None
        if not one.timed.one_state:
            return False
        failure = run_failure(one.timed.run, one.timed.steps[0].causes)
        if (twin := failing.get(failure)) is None:
            complete = False
            continue
        pairs.append((twin, one.timed, failure))
    # Any two questions have the network without failures in common, and it joins nothing.
    if all(twin.healthy for twin, _, _ in pairs):
        return False
    # So do two that draw the same demand, one of them also failures.
    if not complete and all(
        twin.draw is not None and not twin.causes
        for twin, _, _ in pairs
        if not twin.healthy
    ):
        return False
    for twin, followed, failure in pairs:
        twin.sets[failure] = True
        if twin.timed is None:
            twin.timed = followed
        else:
            twin.others.append(followed)
    if timed.question not in listed.time_questions:
        listed.time_questions.append(timed.question)
    listed.time_unit = timed.time_unit
    return complete


def _choose_runs(listed: FailureList) -> None:
    """Take for each static case the run that says the most, if several followed it.

    That is one whose routes came to rest, that recorded its loss, or else that has the
    failure policy of the case. Otherwise the first question of the record answers.
    """
    names = {
        (one.question, one.study): one.run.study
        for failure in listed.failures
        for one in failure.runs
    }
    for one in listed.failures:
        if one.others:
            one.timed, *one.others = sorted(
                one.runs,
                key=lambda run: (
                    run.settled is None,
                    not run.recorded,
                    names[run.question, run.study] != listed.name,
                ),
            )


def gather(run: Run) -> list[FailureList]:
    """List the failures of all answered questions that say what is lost."""
    # The cost of the shortest path of each demand without failures, if it was kept.
    references = {
        question["name"]: (question.get("observation") or {}).get("reference_cost")
        for question in published(run)["questions"]
    }
    static: list[tuple[FailureList, dict]] = []
    timed: list[FailureList] = []
    for question in run:
        outcome = run[question]
        if outcome.status != "answered":
            continue
        if outcome.type == "loss_over_time":
            timed.extend(_time_lists(question, outcome))
        elif outcome.type == "placement":
            static.extend(_static_lists(question, outcome, references[question]))
    model, apart = run.model, []
    for listed in timed:
        # Each placement with the failures of this run is answered by it, not the first.
        joined = [
            _join(one, failing, listed)
            for one, failing in static
            if model is not None and same_traffic(model, one.question, listed.question)
        ]
        if not any(joined):
            apart.append(listed)
    for one, _ in static:
        _choose_runs(one)
    return [*(one for one, _ in static), *apart]


def following(
    lists: Sequence[FailureList], question: object, study: object
) -> list[FailureList]:
    """The lists, first those named as this study: several can have its runs."""
    names = {
        each.run.study
        for listed in lists
        for one in listed.failures
        for each in one.runs
        if (each.question, each.study) == (question, study)
    }
    return sorted(lists, key=lambda one: one.name not in names)


def placed_losses(
    lists: Sequence[FailureList], question: str, study: int
) -> dict[int, Loss]:
    """The loss after convergence that a placement gives for the runs of a time study.

    It is by the position of the run, and only for those whose failure has a placement.
    """
    found: dict[int, Loss] = {}
    for listed in following(lists, question, study):
        for one in listed.failures:
            if one.static is None:
                continue
            for each in one.runs:
                if (each.question, each.study) == (question, study):
                    found.setdefault(each.position, one.static)
    return found


def parallel_pairs(topology: Topology) -> frozenset[frozenset[str]]:
    """The pairs of nodes that several links join."""
    joined = Counter(frozenset(key[1:]) for key in topology.wires)
    return frozenset(pair for pair, links in joined.items() if links > 1)


def cause_view(
    cause: Mapping, topology: Topology, parallel: Collection[frozenset[str]]
) -> dict:
    """What failed: its kind, address and, for a link, its two nodes.

    ``parallel`` has the pairs of nodes that do not name one link.
    """
    element = cause["element"]
    (kind, address), *_ = element.items()
    ends = None
    if kind == "physical":
        place = topology.physical.get(address)
        kind = "cable" if place is not None and place.ends else "place"
    elif _KINDS.get(kind) == "link":
        kind = "link"
        ends = element.get("ends")
        if ends is None and "from" in element and "to" in element:
            ends = element["from"], element["to"]
        if ends is None:
            wires = [key[1:] for key in topology.wires if key[0] == address]
            ends = wires[0] if len(wires) == 1 else None
    return {
        "kind": _KINDS.get(kind, kind),
        "address": address,
        "ends": None if ends is None else list(ends),
        "parallel": ends is not None and frozenset(ends) in parallel,
        "effect": cause["effect"],
    }


def kind_of(rows: Sequence[Sequence[Mapping]]) -> str | None:
    """The kind of element that fails in all these failures, one in each."""
    if any(len(causes) != 1 for causes in rows):
        return None
    kinds = {cause["kind"] for causes in rows for cause in causes}
    return next(iter(kinds)) if len(kinds) == 1 else None


def direction_view(
    direction: tuple[str, str, str | None], topology: Topology
) -> dict[str, str]:
    """Name a direction of a link by its link and both nodes."""
    link, sender, receiver = direction
    if receiver is None:
        receiver = next(
            b if a == sender else a
            for name, a, b in topology.wires
            if name == link and sender in (a, b)
        )
    return {"link": link, "from": sender, "to": receiver}


def fullest_view(found: Fullest | None, topology: Topology) -> dict | None:
    """The link direction with the greatest share of its remaining capacity in use."""
    if found is None:
        return None
    direction, names = direction_view(found.direction, topology), topology._link_labels
    ends = direction["from"], direction["to"]
    return {
        **direction,
        # Two nodes do not name one of several links between them.
        "label": names.label(direction["link"], ends)
        if names.parallel(*ends)
        else None,
        "load": float(found.load.amount),
        "capacity": float(found.capacity.amount),
        "share": float(found.share),
        "ties": found.ties,
    }


def name_key(causes: Sequence[Mapping]) -> str:
    return " + ".join(
        " ".join(
            [*(cause["ends"] or ()), str(cause["address"])]
            if cause["parallel"] or not cause["ends"]
            else cause["ends"]
        )
        for cause in causes
    )


def order(
    rows: list[Failure],
    names: Mapping[int, str],
    share: Callable[[Failure], float] | None,
) -> None:
    """Put the greatest loss first. Without any loss, the fullest link decides.

    A failure of unknown loss stands before those that lose nothing.
    """

    def key(one: Failure) -> tuple:
        after, during = one.after, one.during
        return (
            1 if after is None else 0 if after.share > 0 else 2,
            0 if after is None else -after.share,
            0 if during is None else -during.share,
            0 if share is None else -share(one),
            names[one.position],
            one.position,
        )

    rows.sort(key=key)


def messages(outcome: Outcome, most: int = 20) -> list[str]:
    """Why a question has no answer."""
    said = [issue.get("message") or issue["rule"] for issue in outcome.issues]
    if outcome.reason is not None:
        said.insert(0, outcome.reason)
    return list(islice(dict.fromkeys(said), most))
