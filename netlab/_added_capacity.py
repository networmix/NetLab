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
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from fractions import Fraction
from hashlib import sha256
from typing import TYPE_CHECKING, Any, cast

from .failure_law import _length_unit
from .metrics.cost_rates import middle_value
from .metrics.model import (
    _case_groups,
    _published,
    _study_index,
    _UnavailableReading,
    equipment_totals,
    mean_delivery,
)
from .results import Quantity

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
    "max_loss",
    "max_utilization",
    "max_delay",
    "delay_percentile",
    "up_to",
)
"""The settings of a question, other than its demands and grid, that change its answer."""


class _NoPrices(ValueError):
    """The model prices none of its equipment, so a gain has no price."""


# One record


def _digest(value: object) -> str:
    return sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def _setting(model: Model, question: str, field: str) -> Any:
    from .jobs import _plain

    table = model.questions
    fact = table.effective_at(field, int(table.rows([question])[0]))
    return None if fact is None else _plain(fact[0])


def _demands(model: Model, case: Case) -> dict[str, list[str]]:
    """The planned rate of each demand of a case, and a digest of the rest of it."""
    table = model.demands
    flows: dict[str, set[tuple]] = defaultdict(set)
    for row in case._case["rows"]:
        flows[row["demand"]].add((tuple(row["sources"]), tuple(row["destinations"])))
    names = sorted(flows)

    def value(field: str, row: int) -> Any:
        fact = table.effective_at(field, row)
        return None if fact is None else fact[0]

    def exact(number: Any) -> Fraction:
        return Fraction(repr(number) if isinstance(number, float) else number)

    found = {}
    for name, row in zip(names, map(int, table.rows(names)), strict=True):
        scale = value("scale", row)
        rate = exact(value("rate", row)) * exact(1 if scale is None else scale)
        rest = [sorted(flows[name]), *(value(f, row) for f in ("priority", "exclude"))]
        found[name] = [str(rate), _digest(rest)[:16]]
    return found


def _question(run: Run, name: str | None, kind: str) -> Outcome:
    """The named question, or the only one of its kind."""
    if name is not None:
        return run[name]
    found = [outcome for outcome in run.values() if outcome.type == kind]
    if not found:
        raise _UnavailableReading(f"the study has no {kind} question")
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
    if case is None or case.causes:
        raise _UnavailableReading(f"question {outcome.name!r} has no healthy case")
    if case.failure is not None:
        raise _UnavailableReading(case.failure.message)
    if case.scale is None or case.stop_reason != "resolution":
        raise _UnavailableReading(
            f"the search of {outcome.name!r} found no greatest scale "
            f"({case.stop_reason})"
        )
    settings = {field: _setting(model, outcome.name, field) for field in _SETTINGS}
    return {
        "question": outcome.name,
        "value": str(case.scale),
        "step": str(_next_scale(case, case.scale) - case.scale),
        "unit": outcome.rate_unit,
        "demands": _demands(model, case),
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

    def laws(name: str) -> tuple[str, ...]:
        """The failure studies of a question, which may write one as text."""
        written = _setting(model, name, "failures") or ()
        return (written,) if isinstance(written, str) else tuple(written)

    planned = {
        outcome.name: laws(outcome.name)
        for outcome in run.values()
        if outcome.type == "placement"
        and _setting(model, outcome.name, "scale") in (None, 1)
    }
    if study is not None:
        planned = {name: found for name, found in planned.items() if study in found}
    else:
        planned = {name: found for name, found in planned.items() if found}
    if (name := report.get("placement")) in planned:
        return run[name], study
    if not planned:
        raise _UnavailableReading(
            "no placement at the planned demand (scale: 1)"
            + ("" if study is None else f" under failure study {study!r}")
        )
    if len(planned) > 1:
        raise _UnavailableReading(
            "several placements at the planned demand: " + ", ".join(sorted(planned))
        )
    return run[next(iter(planned))], study


_SELECTION = (
    "nodes",
    "links",
    "physical",
    "domains",
    "match",
    "from",
    "any",
    "probability",
    "weight_by",
)
"""The fields of a failure set that say what it fails, other than its effect."""


def _in_force(value: Any, names: Mapping[str, Any]) -> Any:
    """A written value with its variables replaced, in one form for equal values."""
    if isinstance(value, str) and "$" in value:
        if value[1:] in names and value[0] == "$":
            return _in_force(names[value[1:]], names)
        return re.sub(
            r"\$([^/.\[\]$*~,\s]+)",
            lambda found: str(names.get(found[1], found[0])),
            value,
        )
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return {"number": str(Fraction(repr(value)))}
    if isinstance(value, Mapping):
        return {key: _in_force(item, names) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        items = [_in_force(item, names) for item in value]
        return items[0] if len(items) == 1 else items
    return value


def _written_failure(document: Mapping[str, Any], address: str) -> Mapping[str, Any]:
    """The failure record at an address, as the model document writes it."""
    body: Mapping[str, Any] = document
    for step in address.split("/"):
        held = body.get("failures", {})
        # A counted record is written once, under the name before its index.
        found = [held[key] for key in (step.partition("[")[0], step) if key in held]
        if not found:
            raise _UnavailableReading(
                f"the model document does not write failure {address!r} by its address"
            )
        body = {key: value for part in found for key, value in part.items()}
    return body


def _law(run: Run, model: Model, study: str) -> Object:
    """The rule by which a failure study draws, whatever elements the design has."""
    from netlab_model import failure_policy, model_document

    document = cast("Mapping[str, Any]", model_document(model))
    names = document.get("vars") or {}
    written = _written_failure(document, study)
    length = _length_unit(model)

    def selection(body: Mapping[str, Any], *without: str) -> Object:
        fields = {
            field: _in_force(body[field], names)
            for field in _SELECTION
            if field in body and field not in without
        }
        # A length is a number in the model's own unit.
        return fields | ({"unit": length} if "length" in json.dumps(fields) else {})

    recorded = _published(run)["provenance"].get("failure_laws", {}).get(study)
    if recorded is not None:
        modes = []
        # The last mode fails nothing: it fills the weights up to the common total.
        for mode, body in zip(recorded["modes"], written["modes"][:-1], strict=False):
            view = {"name": mode["name"], "pool": mode["pool_size"]}
            if body["failures"]:
                (chosen,) = body["failures"]
                view["take"] = mode["take"]
                view["selection"] = _digest(selection(chosen, "any"))
                if "weight_by" not in chosen:
                    each = Fraction(mode["weight"]) / mode["pool_size"]
                    view["weight_of_each"] = str(each)
            modes.append(view)
        rates = [recorded["rates_sha256"], str(recorded["common_total"])]
        return {"digest": _digest(rates), "modes": modes}

    def failure(body: Mapping[str, Any], effect: str) -> Object:
        return selection(body) | {"effect": body.get("effect", effect)}

    if "modes" not in written:
        return {"digest": _digest(failure(written, "down"))}
    resolved = failure_policy(model, study)
    total = sum((Fraction(mode.weight) for mode in resolved), Fraction())
    home = study.rpartition("/")[0]

    def named(address: str) -> Mapping[str, Any]:
        address = _in_force(address, names)
        inside = home and not address.startswith("/")
        return _written_failure(
            document, f"{home}/{address}" if inside else address.removeprefix("/")
        )

    modes = [
        [
            str(Fraction(mode.weight) / total),
            [
                failure(named(item) if isinstance(item, str) else item, mode.effect)
                for item in body["failures"]
            ],
        ]
        for mode, body in zip(resolved, written["modes"], strict=True)
    ]
    table = model.failures
    expand = table.effective_at("expand_groups", int(table.rows([study])[0]))
    return {"digest": _digest([modes, bool(expand and expand[0])])}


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
    settings = {field: _setting(model, outcome.name, field) for field in _SETTINGS}
    return {
        "question": outcome.name,
        "study": study,
        "value": str(mean_delivery(cases)),
        "unit": outcome.rate_unit,
        "demands": _demands(model, cases[0]),
        "settings": settings,
        "law": _law(run, model, study),
    }


def _capex(run: Run, model: Model) -> Object:
    components = model.components
    if all(components.effective_at("capex", i) is None for i in range(len(components))):
        raise _NoPrices("the model states no prices of equipment")
    return {"value": str(equipment_totals(run).capex)}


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


def capacity_facts(run: Run, report: Mapping[str, Any]) -> Object | None:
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
    if all(fact.get("status") == "no prices" for fact in facts):
        return {"status": "no prices", "reason": "neither row prices its equipment"}
    return {
        "status": "not established",
        "reason": ". ".join(fact["reason"] for fact in found),
    }


def _different_demand(before: Mapping, after: Mapping) -> str | None:
    """Say which demands two rows do not share. An equal sum is not one demand."""
    names = [
        name
        for name in sorted(before.keys() | after.keys())
        if before.get(name) != after.get(name)
    ]
    if not names:
        return None
    name = names[0]
    old, new = before.get(name), after.get(name)
    if old is None or new is None:
        how = "is in one row only"
    elif old[0] != new[0]:
        how = f"is {_number(old[0])} and {_number(new[0])}"
    else:
        how = "has other ends, priority or exclusions"
    more = f", and {len(names) - 1} more" if len(names) > 1 else ""
    return f"the rows carry different demand: {name!r} {how}{more}"


def _number(text: str) -> str:
    value = Fraction(text)
    return str(value) if value.denominator == 1 else f"{float(value):g}"


def _different_laws(before: Object, after: Object) -> bool:
    """Whether one law cannot have written the draws of both rows.

    A built law follows each design: a mode takes fewer elements where its pool
    has fewer, and none where it has none.
    """
    old, new = before.get("modes"), after.get("modes")
    if before["digest"] != after["digest"] or (old is None) != (new is None):
        return True
    if old is None or new is None:
        return False
    if [mode["name"] for mode in old] != [mode["name"] for mode in new]:
        return True
    for pair in zip(old, new, strict=True):
        if any("take" not in mode for mode in pair):
            continue
        less, more = sorted(pair, key=lambda mode: mode["take"])
        if less["take"] < more["take"] and less["take"] < less["pool"]:
            return True
        if any(less.get(f) != more.get(f) for f in ("selection", "weight_of_each")):
            return True
    return False


def _unrecorded_mode(before: Object, after: Object) -> str | None:
    """The mode that one row alone has elements for, so its rule is unknown there."""
    pairs = zip(before.get("modes", ()), after.get("modes", ()), strict=True)
    for pair in pairs:
        if len({"take" in mode for mode in pair}) == 2:
            return pair[0]["name"]
    return None


def _incomparable(kind: str, before: Object, after: Object) -> str | None:
    if before["unit"] != after["unit"]:
        return f"the rows use different units: {before['unit']} and {after['unit']}"
    if (reason := _different_demand(before["demands"], after["demands"])) is not None:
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
    if kind == "delivery" and (
        before["study"] != after["study"]
        or _different_laws(before["law"], after["law"])
    ):
        return "the rows draw failures from different laws"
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
    if kind == "delivery" and (mode := _unrecorded_mode(before["law"], after["law"])):
        return {
            "status": "not established",
            "reason": f"failure mode {mode!r} finds nothing to fail in one row, and "
            "the record does not keep what it looked for there",
        }
    change = Fraction(after["value"]) - Fraction(before["value"])
    if kind == "limit":
        change *= _offered(before)
    gain = _established(Quantity(change, before["unit"]))
    if kind == "delivery":
        gain["offered"] = Quantity(_offered(before), before["unit"])
    return gain


def _offered(facts: Object) -> Fraction:
    return sum((Fraction(rate) for rate, _ in facts["demands"].values()), Fraction())


def _price(capex: Object, gain: Object, within_step: bool) -> Object:
    """The added CAPEX for each added unit of rate, or why there is no such number."""
    if gain["status"] == "not comparable":
        return gain
    for part in (capex, gain):
        if part["status"] != "established":
            return part
    cost, amount = capex["value"], gain["value"].amount
    if cost < 0:
        return {"status": "saves", "reason": "the equipment costs less"}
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
            "reason": f"the later design has no node {unknown[0]!r}, where an earlier "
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
        Fraction(costs[1]["value"]) - Fraction(costs[0]["value"])
    )
    view: Object = {"added_capex": capex}
    for name, kind in zip(GAINS, ("limit", "delivery"), strict=True):
        view[name] = _gain(kind, before[kind], after[kind])
    within = view["added_limit"]["status"] == "established" and Fraction(
        after["limit"]["value"]
    ) - Fraction(before["limit"]["value"]) <= Fraction(before["limit"]["step"])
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
        entry: Object = {
            "count": len(known),
            "planned": len(found),
            "excluded": dict(sorted(excluded.items())),
            "reasons": list(reasons),
            "median": None,
        }
        if known and len(units) < 2:
            amounts = [
                value.amount if isinstance(value, Quantity) else Fraction(value)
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
