"""Whether two rows drew the same demand and the same failures.

An equal mean, seed and number of draws do not make two samples one: a changed
sigma, address, rate or rule changes the amounts, and other equipment changes the
failures. So the draws themselves are compared, each with the one of its number.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Any

from ._planned import _UnavailableDemand, demand_reference
from ._traffic import (
    Offer,
    Traffic,
    _digest,
    offer,
    rounding,
    rounding_view,
    split_key,
    static_traffic,
    time_traffic,
    traffic_key,
)

if TYPE_CHECKING:
    from netlab_model import Model

    from .results import Case, Outcome, TimeStudy

_Digest = Callable[[Iterable[Traffic]], str]
"""The key of some demands, of their traffic or of what it was before rounding."""

_EXAMPLES = 20
"""The most differing pairs that one comparison lists."""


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
    demand: Offer
    causes: tuple[tuple[str, ...], ...]


def demand_draws(
    outcome: Outcome, cases: Sequence[Case], *, authored: bool = False
) -> Offer:
    """What every draw of a study offers. If demand is drawn, the keys are lists with
    one for each draw in order, also for a sample of one draw."""
    reference = demand_reference(cases)
    traffic = static_traffic(outcome, reference, authored=authored).values()
    whole = offer(traffic, outcome.q, reference.rate_unit)
    if not draws_demand(cases[0]):
        return whole
    offers = defaultdict(list)
    for one in traffic:
        offers[one.drawn].append(one)
    parts: dict[tuple, str] = {}

    def part(keys: tuple[tuple[str, ...], ...], digest: _Digest) -> str:
        if (keys, digest) not in parts:
            found = [one for key in keys for one in offers[key]]
            parts[keys, digest] = digest(found)
        return parts[keys, digest]

    def draw(case: Case, digest: _Digest) -> str:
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
                [fraction_text(factor), part(tuple(keys), digest)]
                for factor, keys in equal.items()
            )
        )

    drawn = [case for case in cases if case.weight]
    return whole | {
        "key": [draw(case, traffic_key) for case in drawn],
        "split": [draw(case, split_key) for case in drawn],
        "units": None,
    }


def run_demand(outcome: Outcome, model: Model, study: TimeStudy) -> Offer:
    """What each weighted run of a time study offers over its horizon.

    A demand is its traffic at the mean and what draws its factor. A run records
    the factor at its start. A later one also follows from the seed, the draw and the
    address that states it. Runs with one demand need no more than to differ from drawn
    ones.
    """
    weighted = [run for run in study.runs if run.weight]
    if not weighted or "demand_factors" not in weighted[0]._row:
        return offer((), None, None) | {"key": "one demand", "split": "one demand"}
    from netlab_model import fraction_text, planned_demands

    assert outcome.q is not None
    scales = planned_demands(model, outcome.name).demands.drawn_scales
    traffic = time_traffic(model, outcome.name, outcome.q)
    offers = defaultdict(list)
    for one in traffic:
        offers[one.drawn].append(one)

    def digests(digest: _Digest) -> list[str]:
        groups = {drawn: digest(found) for drawn, found in offers.items()}
        return [
            run_offer(groups, r._row["demand_factors"], study.seed, r.occurrence)
            for r in weighted
        ]

    def run_offer(
        groups: Mapping[tuple, str], factors: Mapping[str, Any], *draw: int | None
    ) -> str:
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

    return offer(traffic, outcome.q, outcome.rate_unit) | {
        "key": digests(traffic_key),
        "split": digests(split_key),
        "units": None,
    }


def draws_one_demand(demand: Offer) -> bool:
    """Whether all draws offer the same, because no demand is drawn."""
    return isinstance(demand["key"], str)


def draw_offers(demand: Offer, draws: int) -> list[Offer]:
    """What each of the first ``draws`` draws offers."""
    if draws_one_demand(demand):
        return [demand] * draws
    keys, splits = demand["key"][:draws], demand["split"][:draws]
    return [
        demand | {"key": key, "split": split}
        for key, split in zip(keys, splits, strict=True)
    ]


def _differing_demand(
    before: Offer, after: Offer, draws: int
) -> tuple[int, int, dict[str, Any] | None]:
    """How many of the first ``draws`` draws offer different demand, and how many the
    same demand that was rounded in another way, with the rounding of the first."""
    if before["key"] == after["key"] and draws_one_demand(before):
        return 0, 0, None
    differ, rounded, example = 0, 0, None
    pairs = zip(draw_offers(before, draws), draw_offers(after, draws), strict=True)
    for old, new in pairs:
        if old["key"] == new["key"]:
            continue
        if found := rounding(old, new):
            rounded, example = rounded + 1, example or found
        else:
            differ += 1
    return differ, rounded, example


def demand_rounding(
    before: tuple[Offer, int] | None, after: tuple[Offer, int] | None
) -> dict[str, Any] | None:
    """How two rows rounded the demand of their draws, if they differ in nothing else."""
    if before is None or after is None or demand_difference(before, after):
        return None
    return _differing_demand(before[0], after[0], min(before[1], after[1]))[2]


def demand_difference(
    before: tuple[Offer, int] | None, after: tuple[Offer, int] | None
) -> str | None:
    """Why the means of two rows with drawn demand belong to different traffic.

    Each row gives its demand and its number of draws, or None without draws. The
    answer is None if every draw of one row has its equal in the other, or if no
    demand is drawn.
    """
    if all(row is None or draws_one_demand(row[0]) for row in (before, after)):
        return None
    if before is None or after is None:
        return "drawn demand on one side only"
    (old, count), (new, other) = before, after
    shared = min(count, other)
    if different := _differing_demand(old, new, shared)[0]:
        return f"different demand in {different} of {shared} draws"
    return None if count == other else f"{count} and {other} draws of demand"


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

    ``demand`` counts the draws that offer different traffic, and ``rounded`` those
    that offer the same with another ``rounding``. ``failures`` counts
    those in which equipment that fails in both rows fails in one of them only.
    ``unshared`` counts the others that fail equipment which only one of the rows
    ever fails. ``unpaired`` counts the draws that only the longer sample has.
    """

    draws: int
    demand: int
    failures: int
    unshared: int
    unpaired: int
    rounded: int = 0
    rounding: dict[str, Any] | None = None


def compare_draws(before: Draws | None, after: Draws | None) -> DrawDifference | None:
    """Compare two samples draw by draw, or return None if one row has no draws.

    Where the order of the draws is not known, their failures are matched by the
    number of times that each outcome was drawn.
    """
    if before is None or after is None:
        return None
    draws = min(before.count, after.count)
    demand, rounded, how = _differing_demand(before.demand, after.demand, draws)
    shared = {c for key in before.causes for c in key} & {
        c for key in after.causes for c in key
    }

    def common(key: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(cause for cause in key if cause in shared)

    if not draws_one_demand(before.demand) and not draws_one_demand(after.demand):
        pairs = list(zip(before.causes, after.causes, strict=False))
        same = sum(a == b for a, b in pairs)
        alike = sum(common(a) == common(b) for a, b in pairs)
    else:
        same = (Counter(before.causes) & Counter(after.causes)).total()
        alike = (
            Counter(map(common, before.causes)) & Counter(map(common, after.causes))
        ).total()
    unpaired = abs(before.count - after.count)
    return DrawDifference(
        draws, demand, draws - alike, alike - same, unpaired, rounded, how
    )


def draws_text(view: Mapping[str, Any]) -> str:
    """Say in how many pairs the draws differ, with the first pair that does."""
    from ._view_summary import _variant_name

    total = view["pairs"]["total"]
    of = f"of {total} pair{'' if total == 1 else 's'}"
    parts = []
    labels = {
        "demand": ("different_demand", "different demand draws"),
        "rounded": ("rounded_demand", "demand draws with another rounding"),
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
            + (f" ({example['rounding']['text']})" if name == "rounded" else "")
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
            name
            for name in ("demand", "rounded", "failures", "unpaired")
            if getattr(item, name)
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
                    "rounded": item.rounded,
                    "rounding": item.rounding and rounding_view(item.rounding),
                    "failures": item.failures,
                    "unshared_failures": item.unshared,
                    "unpaired": item.unpaired,
                }
            )
    view = {
        "pairs": {
            "total": len(found),
            "different_demand": sum(item.demand > 0 for *_, item in found),
            "rounded_demand": sum(item.rounded > 0 for *_, item in found),
            "different_failures": sum(item.failures > 0 for *_, item in found),
            "unshared_failures": sum(item.unshared > 0 for *_, item in found),
            "unpaired_draws": sum(item.unpaired > 0 for *_, item in found),
        },
        "examples": examples,
    }
    return {**view, "text": draws_text(view)}
