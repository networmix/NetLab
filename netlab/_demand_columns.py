"""Read what the demands of static cases offer, receive and lose, by whole columns.

In a recorded placement a case shares every column that does not differ from that of
the control of its study. Read the demands of several cases with a reader from here:
it evaluates the columns of the control once for all the cases that share them.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Sequence
from fractions import Fraction
from operator import is_
from typing import TYPE_CHECKING, Any, Literal, TypeVar

if TYPE_CHECKING:
    from netlab_model import Model

    from .results import Case

Object = dict[str, Any]
DemandName = Literal["offered", "delivered", "excused", "lost_capacity", "lost_path"]
T = TypeVar("T")


def demand_rows(model: Model, names: Iterable[str]) -> list[int]:
    """The rows of recorded demands in the model.

    A record has the exact names of its model, so none is read as a pattern.
    """
    rows = {name: row for row, name in enumerate(model.demands.addresses)}
    return [rows[name] for name in names]


def demand_sums(
    groups: Sequence[Collection[str] | None],
) -> Callable[[Sequence[str], Sequence[int | Fraction]], list[int | Fraction]]:
    """Add up a column over each group of demands. The group ``None`` has them all.

    The cases of a study name their demands with one list, so the places of a group
    are looked up once.
    """
    known: Sequence[str] | None = None
    places: list[list[int] | None] = []

    def sums(
        names: Sequence[str], column: Sequence[int | Fraction]
    ) -> list[int | Fraction]:
        nonlocal known, places
        if names is not known:
            at = {name: place for place, name in enumerate(names)}
            places = [
                None if group is None else [at[name] for name in group]
                for group in groups
            ]
            known = names
        return [
            sum(column if group is None else map(column.__getitem__, group))
            for group in places
        ]

    return sums


def demand_names(study: Object, case: Object) -> Sequence[str]:
    """The demands of a recorded case, in the order of its columns."""
    if "registry" in study:
        return study["registry"]["demands"]
    return [row["demand"] for row in case["demands"]]


def demand_column(case: Object, name: DemandName) -> Sequence[int]:
    """The units of each demand of a recorded case. It is the column of the record."""
    rows, field = case["demands"], f"{name}_units"
    if isinstance(rows, list):
        return [row[field] for row in rows]
    return rows.column(field)


def column_reader(
    study: Object, read: Callable[..., T], *names: DemandName
) -> Callable[[Object], T]:
    """Read the named columns of the cases of one recorded study.

    ``read`` gets the names of the demands and then the columns. Cases that share all
    these columns with the control get the same object, so do not change it.
    """
    return _shared_reader(
        study,
        lambda case: [demand_column(case, name) for name in names],
        lambda case, *columns: read(demand_names(study, case), *columns),
    )


def _shared_reader(
    study: Object,
    columns_of: Callable[[Object], list[Sequence[int]]],
    read: Callable[..., T],
) -> Callable[[Object], T]:
    control = study["cases"][0]
    common: list[Sequence[int]] = []
    if "registry" in study and "demands" in control:
        common = columns_of(control)
    made: list[T] = []

    def reading(case: Object) -> T:
        columns = columns_of(case)
        shared = bool(common) and all(map(is_, columns, common))
        if shared and made:
            return made[0]
        found = read(case, *columns)
        if shared:
            made.append(found)
        return found

    return reading


def demand_reader(read: Callable[..., T], *names: DemandName) -> Callable[[Case], T]:
    """Read the named columns of cases of any studies, as ``column_reader`` does.

    ``read`` gets first the rate of one unit of the columns. A result that is not
    recorded has rates in its columns.
    """
    studies: dict[int, tuple[Object, Callable[[Object], T]]] = {}

    def reading(case: Case) -> T:
        case._check_demands(*names)
        if case._live is not None:
            columns = [case._live_rates(name) for name in names]
            return read(Fraction(1), case._live.demands, *columns)
        study = case._study
        if id(study) not in studies:
            quantum = case._rate(1).amount

            def rates(*columns: Any) -> T:
                return read(quantum, *columns)

            # The entry holds the study, so no other one takes its identity.
            studies[id(study)] = study, column_reader(study, rates, *names)
        return studies[id(study)][1](case._case)

    return reading


def leaf_reader(study: Object, read: Callable[..., T]) -> Callable[[Object], T]:
    """Read what the leaves of the cases of one recorded placement offer and receive.

    ``read`` gets the leaves of the registry and then the two columns, in units. Cases
    share its result as those of ``column_reader`` do.
    """
    leaves = study["registry"]["leaves"]

    def columns(case: Object) -> list[Sequence[int]]:
        rows = case["rows"]
        return [
            rows.column("offered_units"),
            rows.column("delivered_units", delivery=True),
        ]

    return _shared_reader(study, columns, lambda _, *columns: read(leaves, *columns))
