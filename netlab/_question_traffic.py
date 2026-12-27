"""What a question offers by its definition, to tell whether two questions ask alike.

Equal sums, factors or failed elements do not make two questions one: another demand
can have the same rate, and another seed the same factor. So the definitions are
compared, and what they do not establish is not taken as equal.

This holds for questions that a record answers by themselves. The gate of a maintenance
asks a question again on the state of a run and draws from a stream of its own. So one
definition and seed give other numbers there, and such an answer is never compared here.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING

from ._draws import cause_key
from .results import _cause_weights

if TYPE_CHECKING:
    from netlab_model import Model

    from .results import Case, TimeRun

FailureKey = tuple[int | None, tuple[str, ...]]
"""The draw of the demand, if it is drawn, and the elements that failed together."""


@dataclass(frozen=True, slots=True)
class Traffic:
    """The traffic of a question at the time of its failure.

    Within one model the rows of ``demands`` have their ends, rates, priorities and
    modes. ``at`` is None for a demand that does not change with time.
    """

    demands: frozenset[int]
    exclude: str
    at: Fraction | None
    draws: tuple[tuple[str, ...], int] | None


def stated(model: Model, question: str, field: str) -> object | None:
    """The value that a question states for a field, or None."""
    from netlab_model import State

    table = model.questions
    row = table.row(question)
    column = table.get_column(field)
    if column is None or column.state[row] != State.STATED:
        return None
    return column.value_at(row)


def traffic_of(model: Model, question: str) -> Traffic | None:
    """What a placement or a question over time offers when its failure begins.

    None if something else than its demands and failures shapes the answer: a scale, a
    given forwarding table or maintenance.
    """
    from netlab_model import Refused, model_number, planned_demands

    kind = stated(model, question, "type")
    if kind not in ("placement", "loss_over_time"):
        return None
    if any(
        stated(model, question, field) is not None
        for field in ("forwarding", "maintenance", "campaigns")
    ):
        return None
    if (stated(model, question, "scale") or 1) != 1:
        return None
    try:
        demands = planned_demands(model, question).demands
    except Refused:
        return None
    changes = demands.profiles is not None and demands.profiles.temporal
    at = Fraction(0)
    if kind == "placement" and changes:
        written = stated(model, question, "at")
        if not isinstance(written, (int, float, Fraction)):
            return None
        at = Fraction(model_number(written))
    draws = None
    if demands.drawn_scales:
        seed = stated(model, question, "seed")
        if not isinstance(seed, int):
            return None
        draws = tuple(sorted(one.address for one in demands.drawn_scales)), seed
    return Traffic(
        frozenset(map(int, demands.rows)),
        repr(stated(model, question, "exclude")),
        at if changes else None,
        draws,
    )


def same_traffic(model: Model, question: str, other: str) -> bool:
    """Whether two questions of a model offer the same when their failure begins.

    Both are answered by themselves in one record. The answer that a gate gets for a
    question is not that of the question.
    """
    mine = traffic_of(model, question)
    return mine is not None and mine == traffic_of(model, other)


def traffic_share(
    model: Model, question: str
) -> Callable[[Mapping[str, object]], Fraction] | None:
    """How much a draw offers against the mean of all demands, from its factors.

    The planned rates are exact. A record rounds each demand up to its quantum.
    """
    from netlab_model import Refused, planned_demands, read_fraction

    try:
        planned = planned_demands(model, question)
    except Refused:
        return None
    demands, rates = planned.demands, defaultdict(Fraction)
    for i, drawn in enumerate(demands.drawn_by):
        names = tuple(demands.drawn_scales[k].address for k in drawn)
        rates[names] += Fraction(planned.rates[i])
    total = sum(rates.values(), Fraction(0))
    if not total:
        return None

    def share(factors: Mapping[str, object]) -> Fraction:
        offered = Fraction(0)
        for names, rate in rates.items():
            for name in names:
                factor = factors[name]
                rate *= read_fraction(
                    factor if isinstance(factor, Fraction) else str(factor)
                )
            offered += rate
        return offered / total

    return share


def case_failures(case: Case) -> list[FailureKey]:
    """What fails in a case. Each of several sets of causes alone leads to it.

    An empty set is the network without failures.
    """
    factors, trace = case._case.get("demand_factors"), case._case.get("trace")
    draw = None if factors is None or trace is None else trace["draw"]
    sets: Iterable[Iterable[Mapping]] = [
        [case.causes[i] for i in found] for found, _ in _cause_weights(case._case)
    ]
    return [(draw, cause_key(causes)) for causes in sets or [case.causes]]


def run_failure(run: TimeRun, causes: Iterable[Mapping]) -> FailureKey:
    """What a run over time is, if ``causes`` fail at its start and stay down."""
    draw = None if "demand_factors" not in run._row else run.occurrence
    return draw, cause_key(causes)
