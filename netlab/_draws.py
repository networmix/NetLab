"""Whether two rows drew the same demand and the same failures.

An equal mean, seed and number of draws do not make two samples one: a changed
sigma, address, rate or rule changes the amounts, and other equipment changes the
failures. So the draws themselves are compared, each with the one of its number.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from math import prod
from typing import TYPE_CHECKING, Any

from ._planned import _UnavailableDemand, demand_ends, demand_reference, planned_rates

if TYPE_CHECKING:
    from netlab_model import DemandTree, Model, PlannedDemands

    from .results import Case, Outcome, TimeRun

Demand = str | Sequence[str]
"""The digest that every draw of a study offers, or if demand is drawn, one for each
draw in order. A sample of one draw is still a list."""

_EXAMPLES = 20
"""The most differing pairs that one comparison lists."""


def _digest(value: object) -> str:
    return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:32]


def cause_key(causes: Iterable[Mapping[str, Any]]) -> tuple[str, ...]:
    """The failed elements and effects of a draw, whatever its records are named.

    An element that several records fail at once is there once.
    """
    return tuple(
        sorted(
            {
                json.dumps(
                    {key: value for key, value in cause.items() if key != "failure"},
                    sort_keys=True,
                )
                for cause in causes
            }
        )
    )


def failure_draws(
    causes: Sequence[Mapping[str, Any]],
    combinations: Sequence[tuple[tuple[int, ...], Fraction]] | None,
) -> Iterable[tuple[str, ...]]:
    """Expand each recorded combination by its own occurrence count."""
    if combinations is None:
        raise ValueError("A drawn placement must record its cause weights")
    for indices, count in combinations:
        key = cause_key(causes[i] for i in indices)
        for _ in range(int(count)):
            yield key


def draws_demand(case: Case) -> bool:
    """Whether each draw of the case's study is a case with a demand of its own."""
    return "demand_factors" in case._case


@dataclass(frozen=True, slots=True)
class Draws:
    """What each draw of one study offers and fails.

    ``causes`` lists the draws in order if their demand is drawn. Otherwise draws
    with one outcome are one case, and the order is not known.
    """

    count: int
    demand: Demand
    causes: tuple[tuple[str, ...], ...]


def demand_draws(
    outcome: Outcome, cases: Sequence[Case], *, authored: bool = False
) -> Demand:
    """The digest of each draw's demand. Equal digests mean equal demand."""
    reference = demand_reference(cases)
    offers = _offers(outcome, reference, authored=authored)
    parts: dict[tuple, str] = {}

    def part(keys: tuple[tuple[str, ...], ...]) -> str:
        if keys not in parts:
            parts[keys] = _digest(
                sorted((offer for key in keys for offer in offers[key]), key=str)
            )
        return parts[keys]

    def draw(case: Case) -> str:
        from netlab_model import fraction_text, read_fraction

        factors = case._case.get("demand_factors", {})
        # Demands with one factor form one part, whichever record states it.
        equal: dict[Fraction, list[tuple[str, ...]]] = defaultdict(list)
        for key in offers:
            product = Fraction(1)
            for address in key:
                product *= read_fraction(factors[address])
            equal[product].append(key)
        return _digest(
            sorted(
                [fraction_text(factor), part(tuple(keys))]
                for factor, keys in equal.items()
            )
        )

    if draws_demand(cases[0]):
        return [draw(case) for case in cases if case.weight]
    return draw(reference)


def run_demand(
    model: Model, question: str, runs: Sequence[TimeRun], seed: int | None
) -> Demand:
    """The digest of what each weighted run of a time study offers over its horizon.

    A demand is what `time_offers` says of it, and what draws its factor. A run records the factor at its start. A later one also follows from
    the seed, the draw and the address that states it. Runs with one demand need no
    more than to differ from drawn ones.
    """
    weighted = [run for run in runs if run.weight]
    if not weighted or "demand_factors" not in weighted[0]._row:
        return "one demand"
    from netlab_model import fraction_text, planned_demands

    scales = planned_demands(model, question).demands.drawn_scales
    offers = defaultdict(list)
    for drawn, demand in time_offers(model, question):
        offers[drawn].append(demand)
    groups = {drawn: _digest(sorted(x, key=str)) for drawn, x in offers.items()}

    def offer(factors: Mapping[str, Any], *draw: int | None) -> str:
        from netlab_model import read_fraction

        found = []
        for drawn, demand in groups.items():
            product, later = Fraction(1), []
            for scale in (scales[k] for k in drawn):
                product *= read_fraction(factors[scale.address])
                if scale.spread or scale.redraw:
                    law = str(scale.spread), str(scale.redraw)
                    later.append([scale.address, *law, *draw])
            found.append([demand, fraction_text(product), later])
        return _digest(sorted(found, key=str))

    return [offer(r._row["demand_factors"], seed, r.occurrence) for r in weighted]


def time_offers(
    model: Model, question: str, factor: int = 1
) -> list[tuple[tuple[int, ...], list]]:
    """What each demand of a time question offers, and which scales draw it.

    A demand is its flows after its groups are opened, each with its ends and exact
    rate, then its priority and how its mean changes. ``factor`` converts the rates.
    """
    from netlab_model import Refused, ask, fraction_text, model_number, planned_demands

    planned = planned_demands(model, question)
    try:
        request = ask(model, question)
    except Refused as error:
        raise _UnavailableDemand(str(error)) from None
    trees = dict(zip(request.demands.rows, request.demand_trees, strict=True))
    demands, names = planned.demands, model.nodes.addresses
    courses, found = _mean_courses(planned), []
    for i, row in enumerate(demands.rows):
        rate = Fraction(model_number(demands.rate.value_at(i))) * factor
        rate *= Fraction(demands.scale[i])
        steps: list = []
        if courses:
            assert demands.profiles is not None
            level, steps = courses[demands.profiles.means_by[i]]
            rate *= level
        flows = [
            [
                *(sorted(str(names[end]) for end in side) for side in ends),
                fraction_text(rate * share),
            ]
            for ends, share in _flow_shares(trees[row])
        ]
        drawn = demands.drawn_by[i] if demands.drawn_by else ()
        found.append((drawn, [sorted(flows), str(demands.priority.value_at(i)), steps]))
    return found


def _flow_shares(
    tree: DemandTree, share: Fraction = Fraction(1)
) -> Iterable[tuple[tuple[tuple[int, ...], tuple[int, ...]], Fraction]]:
    """The ends of each flow of a demand, and its share of the demand's rate."""
    from netlab_model import DemandFlow, DemandSplit

    if isinstance(tree, DemandSplit):
        for child in tree.children:
            yield from _flow_shares(child, share / len(tree.children))
    elif isinstance(tree, DemandFlow):
        yield (tree.sources, tree.targets), share
    else:
        yield ((), ()), share


def planned_matrix(
    model: Model, question: str, q: Fraction | None
) -> tuple[str, Fraction]:
    """The digest of what a time question offers, and the sum of its rates at the start.

    Rounding to ``q`` is a part of the offer if it can change a flow.
    """
    from netlab_model import fraction_text, planned_demands

    offers = time_offers(model, question)
    rounded = q is not None and any(
        drawn or steps or any(Fraction(rate) % q for *_, rate in flows)
        for drawn, (flows, _, steps) in offers
    )
    matrix = sorted((offer for _, offer in offers), key=str)
    total = sum(map(Fraction, planned_demands(model, question).rates), Fraction(0))
    return _digest([matrix, fraction_text(q) if q and rounded else None]), total


def _mean_courses(
    planned: PlannedDemands,
) -> dict[tuple[int, ...], tuple[Fraction, list[str]]]:
    """How the mean of a demand changes, by the profiles that it follows together.

    Each has its first level above zero, and a digest of the steps as shares of it. A
    constant mean has no steps. The result is empty if no mean changes.
    """
    from netlab_model import fraction_text

    profiles = planned.demands.profiles
    if profiles is None or not profiles.means:
        return {}
    clock = planned.timeline
    assert clock is not None
    courses: dict[tuple[int, ...], list[tuple[Any, Fraction]]] = {
        held: [] for held in profiles.means_by
    }
    at = 0
    while at is not None:
        factors = profiles.mean_factors(at)
        for held, steps in courses.items():
            value = prod((Fraction(factors[k]) for k in held), start=Fraction(1))
            if not steps or steps[-1][1] != value:
                steps.append((at, value))
        at = clock.next_change(at)
    found = {}
    for held, steps in courses.items():
        level = next((value for _, value in steps if value), Fraction(0))
        shares = (
            [[fraction_text(at), fraction_text(value / level)] for at, value in steps]
            if level
            else []
        )
        found[held] = level, [_digest(shares)] if len(shares) > 1 else []
    return found


def _differing_demand(before: Demand, after: Demand, draws: int) -> int:
    """How many of the first ``draws`` draws offer different demand."""
    old, new = (
        [demand] * draws if isinstance(demand, str) else demand[:draws]
        for demand in (before, after)
    )
    return sum(first != second for first, second in zip(old, new, strict=True))


def demand_difference(
    before: tuple[Demand, int] | None, after: tuple[Demand, int] | None
) -> str | None:
    """Why the means of two rows with drawn demand belong to different traffic.

    Each row gives its demand and its number of draws, or None without draws. The
    answer is None if every draw of one row has its equal in the other, or if no
    demand is drawn.
    """
    if all(row is None or isinstance(row[0], str) for row in (before, after)):
        return None
    if before is None or after is None:
        return "drawn demand on one side only"
    (old, count), (new, other) = before, after
    shared = min(count, other)
    if different := _differing_demand(old, new, shared):
        return f"different demand in {different} of {shared} draws"
    return None if count == other else f"{count} and {other} draws of demand"


def _offers(
    outcome: Outcome, case: Case, *, authored: bool = False
) -> dict[tuple[str, ...], list]:
    """The demands of a study, by the uncertain scales that multiply them.

    Each has its ends, its priority and its exact rate at the mean scale, before
    exclusions and rounding. A demand's name is left out.
    """
    from netlab_model import fraction_text

    scales = [
        (scale["address"], set(scale["demands"])) for scale in outcome.drawn_scales
    ]
    model = case.model
    table = model.demands
    flows = demand_ends(case)
    names = sorted(flows)

    planned = planned_rates(case)
    found = defaultdict(list)
    for name, row in zip(names, map(int, table.rows(names)), strict=True):
        rate = planned(row)
        if not authored and case.kind != "replay":
            rate *= outcome._applied_scale
        priority = table.value("priority", row)
        drawn_by = tuple(address for address, drawn in scales if name in drawn)
        found[drawn_by].append([sorted(flows[name]), priority, fraction_text(rate)])
    return {key: sorted(offers, key=str) for key, offers in found.items()}


def read_draws(outcome: Outcome, cases: Sequence[Case]) -> Draws | None:
    """Read the draws of one study from its judged cases, or None without draws."""
    if not cases or cases[0].kind != "placement" or not (count := cases[0].iterations):
        return None
    from .results import _cause_weights

    try:
        demand = demand_draws(outcome, cases)
    except _UnavailableDemand:
        return None
    return Draws(
        count,
        demand,
        tuple(
            key
            for case in cases
            if case.weight
            for key in failure_draws(case._case["causes"], _cause_weights(case._case))
        ),
    )


@dataclass(frozen=True, slots=True)
class DrawDifference:
    """How many draws of two rows differ, out of the ``draws`` that both have.

    ``demand`` counts the draws that offer different traffic. ``failures`` counts
    those in which equipment that fails in both rows fails in one of them only.
    ``unshared`` counts the others that fail equipment which only one of the rows
    ever fails. ``unpaired`` counts the draws that only the longer sample has.
    """

    draws: int
    demand: int
    failures: int
    unshared: int
    unpaired: int


def compare_draws(before: Draws | None, after: Draws | None) -> DrawDifference | None:
    """Compare two samples draw by draw, or return None if one row has no draws.

    Where the order of the draws is not known, their failures are matched by the
    number of times that each outcome was drawn.
    """
    if before is None or after is None:
        return None
    draws = min(before.count, after.count)
    demand = _differing_demand(before.demand, after.demand, draws)
    shared = {c for key in before.causes for c in key} & {
        c for key in after.causes for c in key
    }

    def common(key: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(cause for cause in key if cause in shared)

    if not isinstance(before.demand, str) and not isinstance(after.demand, str):
        pairs = list(zip(before.causes, after.causes, strict=False))
        same = sum(a == b for a, b in pairs)
        alike = sum(common(a) == common(b) for a, b in pairs)
    else:
        same = (Counter(before.causes) & Counter(after.causes)).total()
        alike = (
            Counter(map(common, before.causes)) & Counter(map(common, after.causes))
        ).total()
    unpaired = abs(before.count - after.count)
    return DrawDifference(draws, demand, draws - alike, alike - same, unpaired)


def draws_text(view: Mapping[str, Any]) -> str:
    """Say in how many pairs the draws differ, with the first pair that does."""
    from ._view_summary import _variant_name

    total = view["pairs"]["total"]
    of = f"of {total} pair{'' if total == 1 else 's'}"
    parts = []
    labels = {
        "demand": ("different_demand", "different demand draws"),
        "failures": ("different_failures", "different failures draws"),
        "unpaired": ("unpaired_draws", "draws of one row only"),
    }
    for name, (key, label) in labels.items():
        if not (count := view["pairs"][key]):
            continue
        example = next(item for item in view["examples"] if item[name])
        where = " ".join(f"{k}={v}" for k, v in example["coordinates"].items())
        rows = " and ".join(map(_variant_name, example["variants"]))
        draws = example["draws"] + (example["unpaired"] if name == "unpaired" else 0)
        parts.append(
            f"{label} in {count} {of}: {example[name]} of {draws} draws between {rows}"
            + (f" at {where}" if where else "")
        )
    return "; ".join(parts) or "the same demand draws in every pair"


def summarize_draws(
    pairs: Iterable[tuple[dict[str, Any], Sequence[Any], DrawDifference | None]],
) -> dict[str, Any] | None:
    """Count the pairs whose draws differ; None if no pair has draws on both sides."""
    found = [(where, names, item) for where, names, item in pairs if item is not None]
    if not found:
        return None
    examples: list[dict[str, Any]] = []
    kinds: set[str] = set()
    for where, names, item in found:
        differs = {
            name for name in ("demand", "failures", "unpaired") if getattr(item, name)
        }
        # Each kind of difference keeps an example, past the limit too.
        if differs and (len(examples) < _EXAMPLES or differs - kinds):
            kinds |= differs
            examples.append(
                {
                    "coordinates": where,
                    "variants": list(names),
                    "draws": item.draws,
                    "demand": item.demand,
                    "failures": item.failures,
                    "unshared_failures": item.unshared,
                    "unpaired": item.unpaired,
                }
            )
    view = {
        "pairs": {
            "total": len(found),
            "different_demand": sum(item.demand > 0 for *_, item in found),
            "different_failures": sum(item.failures > 0 for *_, item in found),
            "unshared_failures": sum(item.unshared > 0 for *_, item in found),
            "unpaired_draws": sum(item.unpaired > 0 for *_, item in found),
        },
        "examples": examples,
    }
    return {**view, "text": draws_text(view)}
