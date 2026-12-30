"""The limits of a question in one case: what breaks them, and which demands are late."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from fractions import Fraction
from typing import TYPE_CHECKING, Any

from ._limits import delay_percentile, limit_unit
from ._place_names import demand_labels
from ._screen_loads import solved_again
from ._view_summary import _in_order, beside_limit, limit_text, limit_view
from .views import _exact

if TYPE_CHECKING:
    from .results import Case, Delay, Leaf, Outcome, Quantity, Run

_LATE = 100


def limits_view(
    run: Run, outcome: Outcome, study: int, case: Case, late: bool
) -> dict | None:
    """Each limit of the question with its value in the case, or None without a limit.

    ``verdict`` is None for a case that the question does not judge, as one without a
    weight. ``value`` is what the case has, with a ``text`` that reads on the same side
    of the limit as the exact number. It is None for a kept limit of the utilization.
    A limit of the delay has the share in time there, and always ``within`` and
    ``offered``, the traffic in time and all of it, and ``late`` the demands that it
    leaves out. If the record cannot tell them, they are
    None. For exact counts, ``can_find_late`` allows ``late`` to solve the case again.
    A bounded count and share give the two endpoints. They do not identify late demands.
    """
    stated = outcome._limits
    if not stated or case.failure is not None:
        return None
    broken = {
        (row["bound"], row.get("key")): row
        for row in outcome.violations
        if (row["study"], row["state"], row["case"])
        == (case.study, case.state, case.index)
    }
    delays = {}
    if case.has_delay_reading:
        delays = {delay.key: delay for delay in case.delay_within}
    solved = None
    percentile = delay_percentile(case.model, case.question)
    rows = []
    for (bound, key), limit in stated.items():
        unit = limit_unit(bound, outcome.rate_unit, case.time_unit)
        named = limit_view(limit, unit, percentile)
        row: dict[str, Any] = {
            "text": limit_text(named),
            "limit": named["limit"],
            "bound": bound,
            "broken": (bound, key) in broken,
            "value": None,
        }
        delay = delays.get(key) if bound == "max_delay" else None
        if delay is not None:
            found = None
            if not isinstance(delay.within, tuple):
                leaves = _covered(run, limit.rows, case)
                found = _known_late(delay, leaves)
                if found is None and late:
                    solved = solved or _in_time(run, outcome, study, case)
                    found = _late(leaves, solved, Fraction(limit.limit))
            row |= _delay_row(delay, found, percentile / 100)
            if row["late"]:
                labels = demand_labels(
                    {
                        (one.demand, one.expansion): (one.sources, one.destinations)
                        for one in case.leaves
                    }
                )
                for one in row["late"]["rows"]:
                    one["label"] = labels.get(tuple(one["leaf"]))
        else:
            value = broken[bound, key]["value"] if row["broken"] else None
            if value is None and limit.rows is not None:
                value = _lost(case, bound, limit.rows)
            if value is not None:
                row["value"] = _beside(value, Fraction(limit.limit), unit)
        rows.append(row)
    judged = outcome.verdict is not None and (case.index == 0 or case.weight > 0)
    return {
        "verdict": ("violated" if broken else "held") if judged else None,
        "rows": rows,
    }


def _beside(value: Fraction, limit: Fraction, unit: str | None) -> dict:
    return {**_exact(value, unit), "text": beside_limit(value, limit, unit)}


def _lost(case: Case, bound: str, rows: Iterable[int]) -> Fraction:
    """What the demands of a limit lose in the case, in the measure of the limit."""
    names = [case.model.demands.addresses[place] for place in rows]

    def total(rates: Mapping[str, Quantity]) -> Fraction:
        return sum((Fraction(rates[name].amount) for name in names), Fraction())

    if bound == "max_excused":
        return total(case.excused)
    offered = total(case.offered)
    lost = offered - total(case.delivered)
    if bound == "max_loss":
        return lost
    return lost / offered if offered else Fraction()


def _covered(run: Run, chosen: Iterable[int] | None, case: Case) -> list[Leaf]:
    leaves = [leaf for leaf in case.leaves if leaf.offered.amount]
    if chosen is None:
        return leaves
    assert run.model is not None
    names = {run.model.demands.addresses[place] for place in chosen}
    return [leaf for leaf in leaves if leaf.demand in names]


def _known_late(delay: Delay, leaves: list[Leaf]) -> list[tuple[Leaf, Fraction]] | None:
    """The late demands, if all traffic of the group is in time, or none, or it is one flow."""
    if isinstance(delay.within, tuple):
        return None
    if delay.within is None or delay.offered is None:
        return []
    missing = delay.offered.amount - delay.within.amount
    if not missing:
        return []
    if not delay.within.amount or len(leaves) == 1:
        return [(leaf, min(leaf.offered.amount, missing)) for leaf in leaves]
    return None


def _in_time(
    run: Run, outcome: Outcome, study: int, case: Case
) -> dict[tuple[str, int], list[tuple[Fraction, Fraction]]]:
    """The delay and the rate of what each flow of the case delivers."""
    answer = outcome._inner
    assert answer is not None
    solved, _ = solved_again(run, answer, study, case.index, delay_distribution=True)
    names = [row["demand"] for row in case._case["demands"]]
    bins = defaultdict(list)
    readings = solved.studies[0].output("delay_distribution", int(case.index != 0))
    assert isinstance(readings, tuple)
    for reading in readings:
        for part in reading.value.bins:
            bins[names[reading.position], reading.expansion].append(
                (Fraction(part.delay), part.delivered_units * solved.q)
            )
    return bins


def _late(
    leaves: list[Leaf],
    delivered: Mapping[tuple[str, int], list[tuple[Fraction, Fraction]]],
    limit: Fraction,
) -> list[tuple[Leaf, Fraction]]:
    found = []
    for leaf in leaves:
        parts = delivered.get((leaf.demand, leaf.expansion), ())
        in_time = sum((rate for delay, rate in parts if delay <= limit), Fraction())
        if missing := leaf.offered.amount - in_time:
            found.append((leaf, missing))
    return found


def _delay_row(
    delay: Delay, late: list[tuple[Leaf, Fraction]] | None, least: Fraction
) -> dict:
    if delay.within is None or delay.offered is None:
        refusal = delay.refusal or {}
        return {"within": None, "offered": None, "reason": refusal.get("message")}
    unit = delay.offered.unit
    within, share = delay.within, delay.share
    bounded = isinstance(within, tuple)
    if isinstance(share, tuple):
        digits = _in_order([*(100 * end for end in share), 100 * least, 0, 100], 6)
        value = [
            {**_exact(end), "text": f"{text}%"}
            for end, text in zip(share, digits[:2], strict=True)
        ]
    else:
        value = _beside(share, least, None) if share is not None else None
    view: dict[str, Any] = {
        "value": value,
        "within": (
            [_exact(end.amount, unit) for end in within]
            if isinstance(within, tuple)
            else _exact(within.amount, unit)
        ),
        "offered": _exact(delay.offered.amount, unit),
        "late": None,
        "can_find_late": late is None and not bounded,
    }
    if late is not None:
        late = sorted(late, key=lambda one: -one[1])
        view["late"] = {
            "total": len(late),
            "rows": [
                {
                    "leaf": [leaf.demand, leaf.expansion],
                    "from": list(leaf.sources),
                    "to": list(leaf.destinations),
                    "offered": _exact(leaf.offered.amount, unit),
                    "late": _exact(rate, unit),
                }
                for leaf, rate in late[:_LATE]
            ],
        }
    return view
