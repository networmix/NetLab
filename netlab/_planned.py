"""The demand that a question plans, read from its model.

The column ``scale`` of a demand has a constant scale, or the mean of an uncertain
one. A mean that changes with time counts as 1 there, since only a question gives the
time. So a static question with ``at`` and a time question are read through their
request.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from fractions import Fraction
from typing import TYPE_CHECKING, Any, cast

from ._limits import question_setting

if TYPE_CHECKING:
    from netlab_model import Answer, Model, Request

    from .results import Case


def _exact(value: Any) -> Fraction:
    # Model reads a written float by its shortest round-tripping decimal.
    return Fraction(repr(value) if isinstance(value, float) else value)


def planned_request(model: Model, question: str) -> Request:
    """Ask a question for its demand alone.

    A question that takes its ``scale`` from another one gets 1 for it, so read no
    scaled amount here.
    """
    from netlab_model import Answer, MissingInput, ask

    answers: dict[str, Answer] = {}
    while True:
        try:
            return ask(model, question, answers=answers)
        except MissingInput as error:
            for name in error.names:
                answers[name] = Answer(
                    name,
                    "",
                    Fraction(1),
                    (),
                    None,
                    (),
                    scalar=1,
                    request=planned_request(model, name),
                    view_digest="",
                    document_digest="",
                )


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


def demand_ends(case: Case) -> dict[str, set[tuple[tuple[str, ...], ...]]]:
    """The senders and the receivers of every flow of each demand."""
    found: dict[str, set[tuple[tuple[str, ...], ...]]] = defaultdict(set)
    if case.kind == "replay":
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

    def stated(field: str, row: int) -> Fraction:
        fact = table.effective_at(field, row)
        return Fraction(1) if fact is None else _exact(fact[0])

    if question_setting(case.model, case.question, "at") is None:
        return lambda row: stated("rate", row) * stated("scale", row)
    demands = (
        case._live.request
        if case._live is not None
        else planned_request(case.model, case.question)
    ).demands
    scales = dict(zip(map(int, demands.rows), demands.scale, strict=True))
    return lambda row: stated("rate", row) * Fraction(scales[row])
