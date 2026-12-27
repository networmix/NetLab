"""What the demands of a question offered, as one key for each demand.

Two answers compare only if they carried the same traffic. A demand rounds up once to
whole units of the quantum and then divides over its flows, where the first flows get
the rest. So two models with equal rates and pairs can still offer different traffic.
All comparisons take the keys of this module: equal keys mean equal traffic.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from math import gcd, prod
from typing import TYPE_CHECKING, Any

from ._planned import Flow, demand_flows, planned_rates

if TYPE_CHECKING:
    from netlab_model import Model, PlannedDemands

    from .results import Case, Outcome

Steps = list[tuple[Any, Fraction]]
"""The moments at which the mean of a demand changes, each with its factor."""


@dataclass(frozen=True, slots=True)
class Traffic:
    """What one demand offered. ``rate`` is exact, before it is rounded.

    ``ends`` digests its flows and ``key`` also what each of them got. ``drawn`` names
    the uncertain scales that multiply the demand.
    """

    ends: str
    key: str
    priority: str
    rate: Fraction
    drawn: tuple


def _digest(value: object) -> str:
    return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:32]


def traffic_key(traffic: Iterable[Traffic], *, priorities: bool = True) -> str:
    """One key for all demands together, whatever their names and their order.

    Without ``priorities`` it says only what was offered, and not who goes first.
    """
    return _digest(
        sorted([one.key, one.priority if priorities else None] for one in traffic)
    )


def stated_quantum(model: Model) -> Fraction | None:
    """The quantum that the model states, or None if each answer chooses its own."""
    from netlab_model import Stated, model_number

    stated: Any = model.units.resolution
    if not isinstance(stated, Stated) or stated.value == "auto":
        return None
    return Fraction(model_number(stated.value))


def _ends(flows: Iterable[Flow]) -> list:
    return sorted([sources, targets] for sources, targets, _ in flows)


def _split_key(
    flows: Iterable[Flow],
    rate: Fraction,
    q: Fraction | None,
    steps: object = None,
) -> str:
    """The key of a demand whose amount changes, or whose quantum is not stated.

    With equal splits in an equal order any amount divides in the same way. A quantum
    that an answer chose for itself is its precision, and no part of the traffic.
    """
    from netlab_model import fraction_text

    return _digest(
        [
            "split",
            sorted(flows),
            fraction_text(rate),
            None if q is None else fraction_text(q),
            steps,
        ]
    )


def static_traffic(
    outcome: Outcome, case: Case, *, authored: bool = False, factor: int = 1
) -> dict[str, Traffic]:
    """What each demand of a placement, a replay or a scale search offered, by name.

    ``case`` is the one that `demand_reference` finds. The offers of a placement are
    those of its record. With ``authored`` a scale that another question found is a
    result of the run and stays out of the traffic. ``factor`` converts the rates.
    """
    from netlab_model import fraction_text

    model = case.model
    table = model.demands
    offered: dict[str, dict[tuple, Fraction]] = defaultdict(
        lambda: defaultdict(Fraction)
    )
    if case.kind != "max_scale":
        for leaf in case.leaves:
            ends = tuple(sorted(leaf.sources)), tuple(sorted(leaf.destinations))
            offered[leaf.demand][ends] += Fraction(leaf.offered.amount) * factor
    flows: Mapping[str, list[Flow]] = {}
    if case.kind != "replay":
        names = table.addresses
        opened = demand_flows(model, case.question, case._rate(1).amount)
        flows = {names[row]: found for row, found in opened.items() if found}
    scales = [
        (scale["address"], set(scale["demands"])) for scale in outcome.drawn_scales
    ]
    planned, stated = planned_rates(case), stated_quantum(model)
    searched = case.kind == "max_scale"
    found_scale = not searched and isinstance(
        model.questions.value("scale", model.questions.row(outcome.name)), str
    )
    applied = Fraction(1)
    if case.kind == "placement" and not (authored and found_scale):
        applied = Fraction(outcome._applied_scale)
    traffic = {}
    names = sorted(flows or offered)
    for name, row in zip(names, map(int, table.rows(names)), strict=True):
        priority = str(table.value("priority", row))
        rate = Fraction(planned(row)) * factor
        drawn = tuple(address for address, demands in scales if name in demands)
        amounts = offered[name]
        if case.kind == "replay":
            ends = sorted([list(a), list(b)] for a, b in amounts)
            moving, exact = False, True
        else:
            ends = _ends(flows[name])
            moving = bool(searched or drawn or (authored and found_scale))
            # An exact split is the same with every finer quantum.
            exact = not moving and all(
                amounts.get((tuple(sources), tuple(targets))) == rate * applied * share
                for sources, targets, share in _shares(flows[name])
            )
        if moving or (stated is None and not exact):
            key = _split_key(flows[name], rate * applied, stated)
        else:
            pairs = sorted(
                [*pair, fraction_text(x)] for pair, x in amounts.items() if x
            )
            key = _digest(["offered", pairs])
        traffic[name] = Traffic(_digest(ends), key, priority, rate, drawn)
    return traffic


def _shares(flows: Iterable[Flow]) -> Iterable[tuple[list[str], list[str], Fraction]]:
    for sources, targets, path in flows:
        yield sources, targets, Fraction(1, prod(count for _, count in path))


def time_traffic(model: Model, question: str, factor: int = 1) -> list[Traffic]:
    """What each demand of a time question offers from the start to the horizon.

    ``factor`` converts the rates. The rate is that at the start.
    """
    from netlab_model import model_number, planned_demands

    planned = planned_demands(model, question)
    demands, stated = planned.demands, stated_quantum(model)
    opened, courses = demand_flows(model, question), _mean_courses(planned)
    found = []
    for i, row in enumerate(demands.rows):
        if not (flows := opened[int(row)]):
            continue
        rate = Fraction(model_number(demands.rate.value_at(i)))
        rate *= Fraction(demands.scale[i]) * factor
        priority = str(demands.priority.value_at(i))
        drawn = tuple(demands.drawn_by[i]) if demands.drawn_by else ()
        steps: Steps = [(0, Fraction(1))]
        if courses:
            assert demands.profiles is not None
            steps = courses[demands.profiles.means_by[i]]
        if drawn or stated is None:
            course = [[str(at), str(rate * value)] for at, value in steps]
            key = _split_key(flows, rate, stated, course)
        else:
            levels = _levels(flows, rate, steps, stated * factor)
            key = _digest(["offered", _ends(flows), levels])
        found.append(
            Traffic(_digest(_ends(flows)), key, priority, rate * steps[0][1], drawn)
        )
    return found


def _levels(flows: list[Flow], rate: Fraction, steps: Steps, q: Fraction) -> list:
    """What the flows get, in the order of their ends, whenever that changes.

    An amount is a whole number of the greatest unit that all amounts of its moment
    share, so the quantum itself does not show.
    """
    paths = [path for _, _, path in sorted(flows, key=lambda flow: flow[:2])]
    units, one = (rate / q).as_integer_ratio()
    levels: list = []
    known: dict[int, list] = {}
    for at, value in steps:
        # The offer rounds up once, before it is divided.
        whole = -(-units * value.numerator // (one * value.denominator))
        if (level := known.get(whole)) is None:
            shares = [_share(path, whole) for path in paths]
            common = gcd(*shares)
            level = known[whole] = [
                str(common * q),
                [share // common for share in shares] if common else [],
            ]
        if not levels or levels[-1][1] is not level:
            levels.append((str(at), level))
    return levels


def _share(path: tuple[tuple[int, int], ...], units: int) -> int:
    for index, count in path:
        units = units // count + (index < units % count)
    return units


def _mean_courses(planned: PlannedDemands) -> dict[tuple[int, ...], Steps]:
    """How the mean of a demand changes, by the profiles that it follows together.

    The result is empty if no mean changes.
    """
    profiles = planned.demands.profiles
    if profiles is None or not profiles.means:
        return {}
    clock = planned.timeline
    assert clock is not None
    courses: dict[tuple[int, ...], Steps] = {held: [] for held in profiles.means_by}
    at = 0
    while at is not None:
        factors = profiles.mean_factors(at)
        for held, steps in courses.items():
            value = prod((Fraction(factors[k]) for k in held), start=Fraction(1))
            if not steps or steps[-1][1] != value:
                steps.append((at, value))
        at = clock.next_change(at)
    return courses
