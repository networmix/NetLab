"""What the demands of a question offered, and how two answers differ in it.

Two answers compare only if they carried the same traffic. A demand rounds up once to
whole units of the quantum and then divides over its flows, where the first flows get
the rest. So two models with equal rates and pairs can still offer different traffic.
All comparisons take the offers of this module. Equal keys mean equal traffic. With
equal splits only another quantum tells two offers apart. `rounding` names the quanta.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from itertools import groupby
from math import ceil, gcd, prod
from typing import TYPE_CHECKING, Any

from ._demand_columns import demand_rows
from ._planned import Flow, demand_flows, planned_rates

if TYPE_CHECKING:
    from netlab_model import Model, PlannedDemands

    from .results import Case, Outcome

Steps = list[tuple[Any, Fraction]]
"""The moments at which the mean of a demand changes, each with its factor."""

Offer = dict[str, Any]
"""What the demands of one question offered together, as plain data.

``key`` digests the traffic and ``split`` what it was before it was rounded. A question
that draws its demand has a list of both, one for each draw. ``quantum`` is that of the
answer, and ``units`` counts the quanta that each flow got: for each demand a list of
runs [flows, quanta]. It is None if the amounts change.
"""


@dataclass(frozen=True, slots=True)
class Traffic:
    """What one demand offered. ``rate`` is exact, before it is rounded.

    ``ends`` digests its flows and ``key`` also what each of them got. ``split`` has
    the rate and the order of the splits in place of the amounts, and ``units`` the
    whole quanta of each flow, if they are the same all the time. ``drawn`` names the
    uncertain scales that multiply the demand.
    """

    ends: str
    key: str
    split: str
    priority: str
    rate: Fraction
    drawn: tuple
    units: tuple[int, ...] | None = None


def _digest(value: object) -> str:
    return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:32]


def traffic_key(traffic: Iterable[Traffic], *, priorities: bool = True) -> str:
    """One key for all demands together, whatever their names and their order.

    Without ``priorities`` it says only what was offered, and not who goes first.
    """
    return _digest(
        sorted([one.key, one.priority if priorities else None] for one in traffic)
    )


def split_key(traffic: Iterable[Traffic], *, priorities: bool = True) -> str:
    """Like `traffic_key`, but of the traffic before it is rounded."""
    return _digest(
        sorted([one.split, one.priority if priorities else None] for one in traffic)
    )


def offer(
    traffic: Iterable[Traffic],
    q: Fraction | None,
    unit: Any,
    *,
    priorities: bool = True,
    factor: int = 1,
) -> Offer:
    """What all demands offered together in an answer with the quantum ``q``."""
    from netlab_model import fraction_text

    found = sorted(traffic, key=lambda one: (one.split, one.priority))
    whole = [one.units for one in found if one.units is not None]
    return {
        "key": traffic_key(found, priorities=priorities),
        "split": split_key(found, priorities=priorities),
        "quantum": None if q is None else fraction_text(q),
        "unit": unit,
        "factor": factor,
        "units": [
            [[len(list(run)), units] for units, run in groupby(one)] for one in whole
        ]
        if len(whole) == len(found)
        else None,
    }


def rounding(before: Offer | None, after: Offer | None) -> dict[str, Any] | None:
    """How two answers rounded one traffic by different quanta, or None.

    ``quantum`` has the quantum of each answer. ``moved`` is the traffic that went to
    other pairs, or None if the amounts change, as in the search of a scale. It does
    not bound what the rounding changed in the answers: a quantum also rounds the
    capacities and how a flow divides over its paths, so equal offers can differ in it.
    """
    from .results import Quantity

    if before is None or after is None:
        return None
    if before["quantum"] is None or after["quantum"] is None:
        return None
    offers = before, after
    first, second = (Fraction(one["quantum"]) * one["factor"] for one in offers)
    alike = before["key"] == after["key"]
    if first == second or not (alike or before["split"] == after["split"]):
        return None
    amount = Fraction() if alike else None
    if not alike and before["units"] is not None and after["units"] is not None:
        pairs = zip(before["units"], after["units"], strict=True)
        amount = sum((_moved(a, b, first, second) for a, b in pairs), Fraction())
    return {
        "quantum": [Quantity(Fraction(one["quantum"]), one["unit"]) for one in offers],
        "moved": None
        if amount is None
        else Quantity(amount / before["factor"], before["unit"]),
    }


def _moved(before: list, after: list, first: Fraction, second: Fraction) -> Fraction:
    """What some flows of a demand lost to others. A greater sum has moved nothing."""
    gained = lost = Fraction()
    left, right = iter(before), iter(after)
    count = other = 0
    a = b = 0
    while True:
        if not count:
            count, a = next(left, (0, 0))
        if not other:
            other, b = next(right, (0, 0))
        if not (both := min(count, other)):
            return min(gained, lost)
        change = b * second - a * first
        if change > 0:
            gained += both * change
        else:
            lost -= both * change
        count, other = count - both, other - both


def rounding_view(found: Mapping[str, Any]) -> dict[str, Any]:
    """A rounding as JSON data, with its text."""
    from .views import json_value

    return {**json_value(found), "text": rounding_text(found)}


def quanta_text(view: Mapping[str, Any]) -> str:
    """The quantum of each answer, from a rounding as JSON data."""
    from .views import _unit_text

    first, second = view["quantum"]
    exact = [one["exact"].removesuffix("/1") for one in (first, second)]
    return f"{exact[0]} and {exact[1]} {_unit_text(first['unit'])}"


def rounding_text(found: Mapping[str, Any]) -> str:
    """Say by how much two answers rounded, and how much traffic that moved."""
    from netlab_model import display_number

    from .views import _unit_text, json_value

    text = f"amounts rounded by {quanta_text(json_value(found))}"
    if (moved := found["moved"]) is None:
        return text
    amount = f"{display_number(moved.amount)} {_unit_text(moved.unit)}"
    return f"{text}, which moved {amount} to other pairs"


def _ends(flows: Iterable[Flow]) -> list:
    return sorted([sources, targets] for sources, targets, _ in flows)


def _split_key(flows: Iterable[Flow], rate: Fraction, *more: object) -> str:
    """The key of a demand before it is rounded.

    With equal splits in an equal order any amount divides in the same way.
    """
    from netlab_model import fraction_text

    return _digest(["split", sorted(flows), fraction_text(rate), *more])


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
    planned, q = planned_rates(case), case._rate(1).amount * factor
    searched = case.kind == "max_scale"
    found_scale = not searched and isinstance(
        model.questions.value("scale", model.questions.row(outcome.name)), str
    )
    applied = Fraction(1)
    if case.kind == "placement" and not (authored and found_scale):
        applied = Fraction(outcome._applied_scale)
    traffic = {}
    names = sorted(flows or offered)
    for name, row in zip(names, demand_rows(model, names), strict=True):
        priority = str(table.value("priority", row))
        rate = Fraction(planned(row)) * factor
        drawn = tuple(address for address, demands in scales if name in demands)
        amounts, units = offered[name], None
        pairs = sorted([*pair, fraction_text(x)] for pair, x in amounts.items() if x)
        key = _digest(["offered", pairs])
        if case.kind == "replay":
            ends = sorted([list(a), list(b)] for a, b in amounts)
            split = key
        else:
            ends = _ends(flows[name])
            if searched or drawn or (authored and found_scale):
                split = _split_key(flows[name], rate * applied)
                key = _digest(["scaled", split, fraction_text(q)])
            else:
                order = dict.fromkeys(
                    (tuple(sources), tuple(targets))
                    for sources, targets, _ in flows[name]
                )
                units = tuple(int(amounts[pair] / q) for pair in order)
                # A case can offer less than its demand asks for, as if an end failed.
                whole = ceil(rate * applied / q)
                silent = [
                    [sources, targets]
                    for sources, targets, path in flows[name]
                    if _share(path, whole)
                    and not amounts[tuple(sources), tuple(targets)]
                ]
                split = _split_key(flows[name], rate * applied, silent)
        traffic[name] = Traffic(_digest(ends), key, split, priority, rate, drawn, units)
    return traffic


def time_traffic(
    model: Model, question: str, q: Fraction, factor: int = 1
) -> list[Traffic]:
    """What each demand of a time question offers from the start to the horizon.

    ``q`` is the quantum of the answer. ``factor`` converts the rates and the quantum.
    The rate is that at the start.
    """
    from netlab_model import fraction_text, model_number, planned_demands

    planned = planned_demands(model, question)
    demands = planned.demands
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
        course = [[str(at), str(rate * value)] for at, value in steps]
        split, units = _split_key(flows, rate, course), None
        if drawn:
            key = _digest(["scaled", split, fraction_text(q * factor)])
        else:
            levels = _levels(flows, rate, steps, q * factor)
            key = _digest(["offered", _ends(flows), levels])
            if len(steps) == 1:
                whole = ceil(rate * steps[0][1] / (q * factor))
                units = tuple(_share(path, whole) for _, _, path in flows)
        ends, start = _digest(_ends(flows)), rate * steps[0][1]
        found.append(Traffic(ends, key, split, priority, start, drawn, units))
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
