"""Read the planned demand of a question and identify those asked only by gates."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from fractions import Fraction
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from netlab_model import Model

    from .results import Case


def gate_only_questions(model: Model) -> tuple[str, ...]:
    """The questions of maintenance gates that have no answer without an instant.

    A gate asks its questions at the times of a run. One whose demand changes with
    time is refused alone, although nothing is wrong with it.
    """
    from netlab_model import Refused, State, TimeCaseResolver, ask

    gates = model.maintenance.get_column("gate")
    if gates is None:
        return ()
    groups = tuple(
        f"{name.removeprefix('/')}/"
        for row, state in enumerate(gates.state)
        if state == State.STATED
        for name in cast("tuple[str, ...]", gates.value_at(row))
    )
    is_group = model.questions.column("is_group")
    found = []
    for row, name in enumerate(model.questions.addresses):
        if not name.startswith(groups) or is_group.value_at(row):
            continue
        try:
            ask(model, name)
        except Refused:
            try:
                ask(model, name, base=TimeCaseResolver(model).resolve(()), at=0)
            except Refused:
                continue
            found.append(name)
    return tuple(found)


def run_order(model: Model, names: Sequence[str]) -> tuple[str, ...]:
    """The questions that a run answers, in order. Without names it takes them all.

    It then leaves out those that only a gate can ask, if any other is left.
    """
    from netlab_model import question_order

    order = question_order(model, names)
    if names or not (apart := gate_only_questions(model)):
        return order
    rest = tuple(name for name in order if name not in apart)
    return question_order(model, rest) if rest else order


class _UnavailableDemand(ValueError):
    """The saved answer has no case from which to read the planned demand."""


def demand_reference(cases: Sequence[Case]) -> Case:
    """Read the common demand leaves from a case that saved its placement."""
    if not cases:
        raise _UnavailableDemand("The study has no cases")
    first = cases[0]
    if first.kind == "replay":
        # A replay takes its offered traffic from its own saved table.
        if first.failure is None:
            return first
    else:
        # A question uses the same demand leaves in every case of its study.
        for case in cases:
            if case._live is not None and case.kind == "placement":
                if case.failure is None:
                    return case
            elif "rows" in case._case:
                return case
    if (failure := first.failure) is not None:
        raise _UnavailableDemand(f"Case {first.index} failed: {failure.message}")
    raise _UnavailableDemand("No case recorded its demand rows")


def demand_ends(case: Case) -> dict[str, set[tuple[tuple[str, ...], ...]]]:
    """The senders and the receivers of every flow of each demand."""
    found: dict[str, set[tuple[tuple[str, ...], ...]]] = defaultdict(set)
    if case.kind == "replay" or (case._live is not None and case.kind == "placement"):
        for leaf in case.leaves:
            found[leaf.demand].add((leaf.sources, leaf.destinations))
    else:
        for row in case._case["rows"]:
            ends = tuple(row["sources"]), tuple(row["destinations"])
            found[row["demand"]].add(ends)
    return found


def planned_rates(case: Case) -> Callable[[int], Fraction]:
    """The exact rate of each demand row of a static question, at the question's time.

    It is the rate at the mean of an uncertain scale, before the question's own
    ``scale``, exclusions and rounding. A replayed table has the rate that it offers.
    """
    table = case.model.demands
    if case.kind == "replay":
        offered = case.offered
        return lambda row: offered[table.addresses[row]].amount

    from netlab_model import planned_demands

    planned = planned_demands(case.model, case.question)
    rates = dict(
        zip(map(int, planned.demands.rows), map(Fraction, planned.rates), strict=True)
    )
    return rates.__getitem__
