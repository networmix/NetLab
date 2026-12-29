"""What the extra capacity of one design buys over another, and at what price.

``capacity_facts`` reads one record. ``added_capacity`` compares the facts of two
records of one pair. The facts are plain JSON data with exact amounts as text, so
a comparison and the Study screen read the same ones.

A price divides two differences. It stands only where both rows answer one
question about one demand and the gain is more than the search can tell apart.
Everywhere else a status takes its place.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from fractions import Fraction
from hashlib import sha256
from typing import TYPE_CHECKING, Any, cast

from netlab_model import QUESTION_LIMITS, display_number, fraction_text, read_fraction

from ._demand_columns import demand_rows
from ._draws import demand_difference, demand_draws, demand_rounding
from ._failure_laws import law_difference, read_law
from ._planned import demand_reference
from ._traffic import offer, rounding, rounding_text, static_traffic
from .metrics.distributions import middle_value
from .metrics.model import (
    _case_groups,
    _study_index,
    _UnavailableReading,
    equipment_totals,
    mean_delivery,
)
from .results import Quantity, _takes_nothing

if TYPE_CHECKING:
    from netlab_model import Model

    from .results import Case, Outcome, Run

Object = dict[str, Any]

GAINS = ("added_limit", "added_mean_delivery")
PRICES = {
    "capex_per_added_limit": "added_limit",
    "capex_per_added_mean_delivery": "added_mean_delivery",
}
FIELDS = ("added_capex", *GAINS, *PRICES, "reconnected_lines")

_SETTINGS = (
    "iterations",
    "seed",
    "exclude",
    "forwarding",
    "maintenance",
    *QUESTION_LIMITS,
    "delay_percentile",
    "up_to",
)
"""The settings of a question, other than its demands and grid, that change its answer."""


class _NotAsked(ValueError):
    """The record has no question of the kind this reading uses."""


class _NoPrices(ValueError):
    """The model prices none of its equipment, so a gain has no price."""


# One record


def _digest(value: object) -> str:
    return sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def _settings(model: Model, question: str) -> Object:
    from .jobs import _plain

    table = model.questions
    row = table.row(question)
    return {field: _plain(table.value(field, row)) for field in _SETTINGS}


def _demands(model: Model, outcome: Outcome, case: Case) -> Object:
    """The planned rate of each demand of a case with a digest of its traffic, as it
    was offered and before it was rounded, and the offer of all together."""
    table = model.demands
    traffic = static_traffic(outcome, case)
    found = {}
    for name, row in zip(traffic, demand_rows(model, traffic), strict=True):
        one, exclude = traffic[name], table.value("exclude", row)
        found[name] = [
            fraction_text(one.rate),
            *(_digest([k, one.priority, exclude])[:16] for k in (one.key, one.split)),
        ]
    whole = offer(traffic.values(), outcome.q, outcome.rate_unit)
    return {"demands": found, "offer": whole}


def _question(run: Run, name: str | None, kind: str) -> Outcome:
    """The named question, or the only one of its kind."""
    if name is not None:
        outcome = run.get(name)
        if outcome is not None and outcome.type == kind:
            return outcome
        raise _NotAsked(f"the run did not ask {name!r} as a {kind} question")
    found = [outcome for outcome in run.values() if outcome.type == kind]
    if not found:
        raise _NotAsked(f"the study has no {kind} question")
    if len(found) > 1:
        names = ", ".join(outcome.name for outcome in found)
        raise _UnavailableReading(f"name one {kind} question in the report: {names}")
    return found[0]


def _answered(outcome: Outcome) -> Outcome:
    if outcome.status != "answered":
        raise _UnavailableReading(
            outcome.reason or f"question {outcome.name!r} is {outcome.status}"
        )
    return outcome


def _limit(run: Run, model: Model, report: Mapping[str, Any]) -> Object:
    """The greatest scale of the network with nothing failed, and its grid step."""
    from ._bottleneck import _next_scale

    outcome = _answered(_question(run, report.get("max_scale"), "max_scale"))
    case = next(
        (case for case in outcome.cases if case.index == 0 and not case.state), None
    )
    if case is None or not _takes_nothing(case._study):
        raise _UnavailableReading(f"question {outcome.name!r} has no healthy case")
    if case.failure is not None:
        raise _UnavailableReading(case.failure.message)
    if case.scale is None or case.stop_reason != "resolution":
        raise _UnavailableReading(
            f"the search of {outcome.name!r} found no greatest scale "
            f"({case.stop_reason})"
        )
    settings = _settings(model, outcome.name)
    return {
        "question": outcome.name,
        "value": fraction_text(case.scale),
        "step": fraction_text(_next_scale(case, case.scale) - case.scale),
        "unit": outcome.rate_unit,
        **_demands(model, outcome, case),
        "settings": settings,
    }


def _planned_placement(
    run: Run, model: Model, report: Mapping[str, Any]
) -> tuple[Outcome, str | None]:
    """The placement at the planned demand, scale 1, and the failure study to read.

    The placement of the report, if it is one. Otherwise the only one that draws
    from the same failure study.
    """
    study = report.get("failure_study")
    table = model.questions

    def laws(name: str) -> tuple[str, ...]:
        """The failure studies of a question, which may write one as text."""
        written = cast(Any, table.value("failures", table.row(name))) or ()
        return (written,) if isinstance(written, str) else tuple(written)

    placements = [outcome for outcome in run.values() if outcome.type == "placement"]
    planned = {
        outcome.name: laws(outcome.name)
        for outcome in placements
        if table.value("scale", table.row(outcome.name)) in (None, 1)
    }
    if study is not None:
        planned = {name: found for name, found in planned.items() if study in found}
    else:
        planned = {name: found for name, found in planned.items() if found}
    if (name := report.get("placement")) in planned:
        return run[name], study
    if not planned:
        missing = _UnavailableReading if placements else _NotAsked
        raise missing(
            "no placement at the planned demand (scale: 1)"
            + ("" if study is None else f" under failure study {study!r}")
        )
    if len(planned) > 1:
        raise _UnavailableReading(
            "several placements at the planned demand: " + ", ".join(sorted(planned))
        )
    return run[next(iter(planned))], study


def _delivery(run: Run, model: Model, report: Mapping[str, Any]) -> Object:
    """The delivery at the planned demand, averaged over the weighted outcomes."""
    outcome, wanted = _planned_placement(run, model, report)
    _answered(outcome)
    groups = tuple(_case_groups(outcome.cases))
    cases = groups[
        _study_index(outcome.name, [group[0].study for group in groups], wanted)
    ]
    study = cases[0].study
    if study is None:
        raise _UnavailableReading(f"question {outcome.name!r} has no failure study")
    settings = _settings(model, outcome.name)
    delivery = mean_delivery(cases)
    return {
        "question": outcome.name,
        "study": study,
        "value": fraction_text(delivery.amount),
        "unit": delivery.unit,
        **_demands(model, outcome, demand_reference(cases)),
        "settings": settings,
        "law": read_law(model, study),
        "draws": None
        if not cases[0].iterations
        else {
            "count": cases[0].iterations,
            "demand": demand_draws(outcome, cases),
        },
    }


def _capex(run: Run, model: Model) -> Object:
    components = model.components
    if all(components.value("capex", i) is None for i in range(len(components))):
        raise _NoPrices("the model states no prices of equipment")
    return {"value": fraction_text(equipment_totals(run).capex)}


def _lines(model: Model) -> Object:
    """How many lines join each pair of nodes, and the place of each node."""
    from ._bottleneck import _places

    links, names = model.links, model.nodes.addresses
    rows = range(len(links))
    ends = [
        links.effective(field).value.decode(rows)
        for field in ("forwards", "end_a", "end_b")
    ]
    pairs = Counter(
        tuple(sorted((cast(str, a), cast(str, b))))
        for forwards, a, b in zip(*ends, strict=True)
        if forwards
    )
    places, sites, _ = _places(model)
    nodes = {names[row]: list(sites[place]) for row, place in places.items()}
    index = {name: i for i, name in enumerate(nodes)}
    return {
        "nodes": [[name, place] for name, place in nodes.items()],
        "pairs": [[index[a], index[b], count] for (a, b), count in pairs.items()],
    }


def capacity_facts(
    run: Run, report: Mapping[str, Any], *, classify_unasked: bool = False
) -> Object | None:
    """Read what a comparison of two designs needs from one published record."""
    model = run.model
    if run.status != "completed" or model is None:
        return None

    def read(source: Any, *arguments: Any) -> Object:
        try:
            return source(run, model, *arguments)
        except (ValueError, OverflowError) as error:
            view: Object = {"reason": f"row {run.row!r}: {error}"}
            if isinstance(error, _NoPrices):
                view["status"] = "no prices"
            elif classify_unasked and isinstance(error, _NotAsked):
                view["status"] = "not asked"
            return view

    return {
        "row": run.row,
        "capex": read(_capex),
        "limit": read(_limit, report),
        "delivery": read(_delivery, report),
        "lines": _lines(model),
    }


# Two records


def _established(value: Any) -> Object:
    return {"status": "established", "value": value}


def _missing(*facts: Mapping[str, Any]) -> Object | None:
    found = [fact for fact in facts if "reason" in fact]
    if not found:
        return None
    if all(fact.get("status") == "not asked" for fact in facts):
        return {
            "status": "not asked",
            "reason": ". ".join(fact["reason"] for fact in found),
        }
    if all(fact.get("status") == "no prices" for fact in facts):
        return {"status": "no prices", "reason": "neither row prices its equipment"}
    return {
        "status": "not established",
        "reason": ". ".join(fact["reason"] for fact in found),
    }


def _different_demand(before: Mapping, after: Mapping, rounded: bool) -> str | None:
    """Say which demands two rows do not share. An equal sum is not one demand.

    With ``rounded`` the rows only use different quanta.
    """

    def alike(name: str) -> bool:
        if name not in before or name not in after:
            return False
        (rate, key, split), (other_rate, other_key, other_split) = (
            before[name],
            after[name],
        )
        same = key == other_key or (rounded and split == other_split)
        return rate == other_rate and same

    names = [name for name in sorted(before.keys() | after.keys()) if not alike(name)]
    if not names:
        return None
    name = names[0]
    old, new = before.get(name), after.get(name)
    if old is None or new is None:
        how = "is in one row only"
    elif old[0] != new[0]:
        how = f"is {_number(old[0])} and {_number(new[0])}"
    else:
        how = "has other ends, splits, priority or exclusions"
    more = f", and {len(names) - 1} more" if len(names) > 1 else ""
    return f"the rows carry different demand: {name!r} {how}{more}"


def _number(text: str) -> str:
    return display_number(read_fraction(text))


def _incomparable(kind: str, before: Object, after: Object) -> str | None:
    if before["unit"] != after["unit"]:
        return f"the rows use different units: {before['unit']} and {after['unit']}"
    rounded = rounding(before["offer"], after["offer"]) is not None
    if reason := _different_demand(before["demands"], after["demands"], rounded):
        return reason
    if before["question"] != after["question"]:
        return (
            f"the rows answer different questions: {before['question']!r} and "
            f"{after['question']!r}"
        )
    if kind == "limit" and before["step"] != after["step"]:
        return (
            "the searches use different grids: steps of "
            f"{_number(before['step'])} and {_number(after['step'])}"
        )
    changed = [
        field
        for field, value in before["settings"].items()
        if value != after["settings"][field]
    ]
    if changed:
        return (
            f"question {before['question']!r} has other settings: {', '.join(changed)}"
        )
    return None


def _gain(kind: str, before: Object, after: Object) -> Object:
    """The change of the limit, or of the mean delivery, in the unit of the rates."""
    if (missing := _missing(before, after)) is not None:
        return missing
    if (reason := _incomparable(kind, before, after)) is not None:
        return {"status": "not comparable", "reason": reason}
    reason, rounded = None, rounding(before["offer"], after["offer"])
    if kind == "delivery":
        old, new = (
            draws and (draws["demand"], draws["count"])
            for draws in (before["draws"], after["draws"])
        )
        if difference := demand_difference(old, new):
            reason = f"the rows have {difference}"
            return {"status": "not comparable", "reason": reason}
        rounded = rounded or demand_rounding(old, new)
    if kind == "delivery" and (
        difference := law_difference(before["law"], after["law"])
    ):
        reason = f"the rows draw failures from different laws: {difference}"
        # A design with other elements still delivers more or less, for no price.
        if before["law"]["elements"] == after["law"]["elements"]:
            return {"status": "not comparable", "reason": reason}
    change = read_fraction(after["value"]) - read_fraction(before["value"])
    if kind == "limit":
        change *= _offered(before)
    gain = _established(Quantity(change, before["unit"]))
    if kind == "delivery":
        gain["offered"] = Quantity(_offered(before), before["unit"])
    gain |= {"rounding": rounded} if rounded else {}
    return gain | ({"reason": reason} if reason else {})


def _offered(facts: Object) -> Fraction:
    return sum(
        (read_fraction(rate) for rate, *_ in facts["demands"].values()), Fraction()
    )


def _price(capex: Object, gain: Object, within_step: bool) -> Object:
    """The added CAPEX for each added unit of rate, or why there is no such number."""
    if gain["status"] == "not asked":
        return gain
    if gain["status"] == "not comparable" or (
        gain["status"] == "established" and "reason" in gain
    ):
        return {"status": "not comparable", "reason": gain["reason"]}
    for part in (capex, gain):
        if part["status"] != "established":
            return part
    cost, amount = capex["value"], gain["value"].amount
    if cost < 0:
        return {"status": "saves", "reason": "the equipment costs less"}
    if "rounding" in gain:
        # A price says that the capacity bought the gain, and rounding can give one too.
        return {
            "status": "not established",
            "reason": f"{rounding_text(gain['rounding'])}; one stated "
            "units.resolution in both rows gives a price",
        }
    if amount < 0:
        return {"status": "worse", "reason": "the gain is negative"}
    if not amount:
        return {"status": "no gain", "reason": "the gain is zero"}
    if within_step:
        return {
            "status": "one grid step",
            "reason": "the limit grew by one step of the search, so the true gain "
            "can be anywhere from nothing to two steps",
        }
    if not cost:
        return {
            "status": "no added cost",
            "reason": "the priced equipment costs the same",
        }
    price = _established(cost / amount)
    return price | ({"offered": gain["offered"]} if "offered" in gain else {})


def _reconnected(before: Object, after: Object) -> Object:
    """Earlier lines that now join another pair of nodes of the same two places.

    Lines count by their pair of nodes, whatever their names. A place pair that
    has fewer lines than before lost the rest of them; those are not reconnected.
    """
    old, new = dict(before["nodes"]), dict(after["nodes"])

    def lines(facts: Object) -> Counter[tuple[str, str]]:
        names = [name for name, _ in facts["nodes"]]
        return Counter({(names[a], names[b]): n for a, b, n in facts["pairs"]})

    def by_place(pairs: Mapping, nodes: Mapping) -> Counter[tuple]:
        found: Counter[tuple] = Counter()
        for (a, b), count in pairs.items():
            found[tuple(sorted((tuple(nodes[a]), tuple(nodes[b]))))] += count
        return found

    first, second = lines(before), lines(after)
    gone, come = first - second, second - first
    unknown = sorted({node for pair in gone for node in pair} - new.keys())
    if unknown:
        return {
            "status": "not established",
            "reason": f"the later variant has no node {unknown[0]!r}, where an earlier "
            "line ends",
        }
    left, right = by_place(gone, old), by_place(come, new)
    return _established(sum(min(n, right[place]) for place, n in left.items()))


def added_capacity(before: Object | None, after: Object | None) -> Object:
    """What the later design adds to the earlier one, field by field."""
    if before is None or after is None:
        missing = {"status": "no answer", "reason": "a row has no answer"}
        return dict.fromkeys(FIELDS, missing)
    costs = before["capex"], after["capex"]
    capex = _missing(*costs) or _established(
        read_fraction(costs[1]["value"]) - read_fraction(costs[0]["value"])
    )
    view: Object = {"added_capex": capex}
    for name, kind in zip(GAINS, ("limit", "delivery"), strict=True):
        view[name] = _gain(kind, before[kind], after[kind])
    within = view["added_limit"]["status"] == "established" and read_fraction(
        after["limit"]["value"]
    ) - read_fraction(before["limit"]["value"]) <= read_fraction(
        before["limit"]["step"]
    )
    for name, gain in PRICES.items():
        view[name] = _price(capex, view[gain], within and gain == "added_limit")
    view["reconnected_lines"] = _reconnected(before["lines"], after["lines"])
    return view


# Several pairs


def summarize_pairs(pairs: Sequence[Mapping[str, Any]]) -> Object:
    """The median of each field over the pairs that have it, and what the rest say.

    A price is the median of the pairs' prices. The quotient of two medians would
    belong to no pair.
    """
    view = {}
    for field in FIELDS:
        found = [pair[field] for pair in pairs]
        known = [item["value"] for item in found if item["status"] == "established"]
        units = {value.unit for value in known if isinstance(value, Quantity)}
        excluded = Counter(
            item["status"] for item in found if item["status"] != "established"
        )
        reasons = dict.fromkeys(item["reason"] for item in found if "reason" in item)
        rounded = [item["rounding"] for item in found if "rounding" in item]
        reasons |= dict.fromkeys(map(rounding_text, rounded))
        entry: Object = {
            "count": len(known),
            "planned": len(found),
            "excluded": dict(sorted(excluded.items())),
            "reasons": list(reasons),
            "median": None,
            **({"roundings": rounded} if rounded else {}),
        }
        if known and len(units) < 2:
            amounts = [
                value.amount if isinstance(value, Quantity) else read_fraction(value)
                for value in known
            ]
            middle = cast(Fraction, middle_value(amounts))
            unit = next(iter(units), None)
            entry["median"] = Quantity(middle, unit) if unit else middle
            if field == "reconnected_lines":
                entry["range"] = [int(min(amounts)), int(max(amounts))]
        offered = [item["offered"] for item in found if "offered" in item]
        if len({load.unit for load in offered}) == 1:
            entry["offered"] = [
                Quantity(pick(load.amount for load in offered), offered[0].unit)
                for pick in (min, max)
            ]
        view[field] = entry
    return view


def says_something(summaries: Iterable[Mapping[str, Any]]) -> bool:
    """Whether some pair has a gain, or some row a price of its equipment."""
    return any(
        any(pair[field]["count"] for field in ("added_capex", *GAINS))
        or pair["added_capex"]["excluded"].keys() - {"no prices", "no answer"}
        for pair in summaries
    )
