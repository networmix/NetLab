"""Read the planned demand of a question and identify those asked only by gates."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from fractions import Fraction
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from netlab_model import DemandTree, Model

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


Flow = tuple[list[str], list[str], tuple[tuple[int, int], ...]]
"""The senders and the receivers of a flow, and its place in each split of its demand:
which part of how many. A split into one part is no split."""


def demand_flows(
    model: Model, question: str, q: Fraction | None = None
) -> dict[int, list[Flow]]:
    """The flows of each demand row of a question after its groups are opened.

    They are those before exclusions and failures, in the order of the splits. A demand
    that has no flow offers nothing. ``q`` is the quantum of an answer, for a question
    that takes its scale from another one.
    """
    from netlab_model import Answer, MissingInput, Refused, ask

    answers = {}
    try:
        while True:
            try:
                request = ask(model, question, answers=answers)
                break
            except MissingInput as error:
                if q is None or answers:
                    raise _UnavailableDemand(str(error)) from None
                # No split depends on the scale, so 1 can stand for the one found.
                for name in error.names:
                    answers[name] = Answer(
                        name,
                        "",
                        q,
                        (),
                        None,
                        (),
                        scalar=Fraction(1),
                        request=ask(model, name),
                        view_digest="",
                        document_digest="",
                    )
    except Refused as error:
        raise _UnavailableDemand(str(error)) from None
    names = model.nodes.addresses
    return {
        int(row): [
            (
                sorted(str(names[end]) for end in sources),
                sorted(str(names[end]) for end in targets),
                path,
            )
            for sources, targets, path in _open(tree)
        ]
        for row, tree in zip(request.demands.rows, request.demand_trees, strict=True)
    }


def _open(
    tree: DemandTree, path: tuple[tuple[int, int], ...] = ()
) -> Iterable[tuple[tuple[int, ...], tuple[int, ...], tuple[tuple[int, int], ...]]]:
    from netlab_model import DemandFlow, DemandSplit

    if isinstance(tree, DemandSplit):
        count = len(tree.children)
        for index, child in enumerate(tree.children):
            yield from _open(child, (*path, (index, count)) if count > 1 else path)
    elif isinstance(tree, DemandFlow):
        yield tree.sources, tree.targets, path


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
