"""Readings of a run in the form in which two runs can be compared."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from fractions import Fraction
from functools import cached_property
from hashlib import sha256
from typing import Any

from ._combined import CombinedReading, PartReading, ReadingGap, combine_readings
from ._demand_columns import demand_reader
from ._draws import (
    demand_difference,
    demand_draws,
    demand_rounding,
    draw_offers,
    draws_demand,
    draws_one_demand,
    run_demand,
)
from ._failure_laws import (
    element,
    failure_spread,
    named_sets,
    one_cause,
    read_value_failures,
    same_spread,
    value_failure_difference,
    value_failure_rows,
)
from ._failure_list import (
    _NONE,
    Failure,
    Followed,
    Loss,
    _time_lists,
    case_reading,
    utilization,
)
from ._planned import _UnavailableDemand
from ._run_course import convergence_reason
from ._screen_data import _p99 as path_stretch
from ._traffic import (
    Offer,
    offer,
    rounding,
    rounding_view,
    static_traffic,
    time_traffic,
)
from ._view_summary import (
    _amount,
    _delivery,
    _lost,
    bounded,
    delivery_view,
    drawn_text,
    limit_text,
)
from .jobs import _plain
from .metrics.campaign import campaign_metrics
from .metrics.model import _placement_availability, _published
from .metrics.work import finish_metrics, health_metrics, maintenance_metrics
from .results import Case, Quantity, Run, TimeRun, TimeStudy, _takes_nothing
from .views import _exact, case_view, json_value

Object = dict[str, Any]


def _key(value: object) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _digest(value: object) -> str:
    return sha256(_key(value).encode()).hexdigest()


def _partial(found: CombinedReading, why: str | None = None) -> Object | None:
    """A reading as `bounded` gives it, with ``why`` it is only a bound.

    If the reason is given, a reading without a value is the reason alone.
    """
    value = bounded(found)
    if value is None:
        return None if why is None else {"why": why}
    return value | {"why": why or found.reason} if "bound" in value else value


def _quantity_of(side: Object | None) -> Object | None:
    """The quantity of a side without its reason, or None if it has only that."""
    return {k: v for k, v in (side or {}).items() if k != "why"} or None


def reading(
    before: Object | None, after: Object | None, reason: str | None = None
) -> Object:
    """Pair two readings, with their difference or the reason why there is none.

    A side of `_partial` keeps why it is unknown or only a bound under ``incomplete``.
    """
    delta = None
    sides = {"before": before, "after": after}
    incomplete = {
        side: one["why"] for side, one in sides.items() if one and "why" in one
    }
    before, after = map(_quantity_of, sides.values())
    if before is None or after is None:
        unknown = [
            why for side, why in incomplete.items() if not _quantity_of(sides[side])
        ]
        reason = "; ".join(dict.fromkeys(unknown)) or reason
    if before is None or after is None:
        reason = reason or "reading unavailable"
    elif before["unit"] != after["unit"]:
        reason = "different units"
    elif "bound" in before or "bound" in after:
        reason = reason or "a lower bound has no difference"
    elif not reason:
        delta = _exact(_amount(after) - _amount(before), after["unit"])
    pair = dict(before=before, after=after, delta=delta, reason=reason)
    return pair | {"incomplete": incomplete} if incomplete else pair


def _cause(cause):
    return {k: v for k, v in cause.items() if k != "failure"}


def _case_key(case: Case | TimeRun) -> str:
    # A cause without an effect does not tell the healthy network from itself.
    if isinstance(case, Case) and case.index == 0 and _takes_nothing(case._study):
        return _key([])
    # Ordering of draws and failure declarations can change across publications.
    return _key(sorted(map(_cause, case.causes), key=_key))


INCOMPLETE = "incomplete time window"
"""The reason if a run of one of the answers stopped before its horizon."""

_FAILURE_SOURCES = {
    "failures": "different failure selections",
    "outages": "different outage schedules",
    "random_failures": "different random failure selections",
    "value_failures": "different failures by value",
}
_CLOCKS = ("time_to_failure", "time_to_repair")


def _duration(table, row, field):
    """Resolve the default distribution even when a process never fired."""
    from netlab_model import fraction_text, model_number

    value = table.value(field, row)
    return {
        "distribution": value.get("distribution", "exponential"),
        **{
            k: fraction_text(model_number(v))
            for k, v in value.items()
            if k != "distribution"
        },
    }


def _failure_inputs(model, question, study, details, time=None):
    """Record each source on the same inventory, including unselected members."""
    from netlab_model import FailureEffects, select

    tables = model.tables()
    inventory: dict[tuple, Object] = {
        element(model, section, row): {}
        for section in ("nodes", "links", "physical", "domains")
        for row in range(len(tables[section]))
    }
    effects = FailureEffects(model)
    sources = {field: [] for field in _FAILURE_SOURCES}
    if study:
        for choice in effects.choices(question, study, include_zero=True):
            sources["failures"].append((choice.section, choice.row))
            target = inventory[element(model, choice.section, choice.row)]
            # The set is a part of the cause. The name of the whole law is not.
            place = choice.cause["failure"].removeprefix(study)
            cause = _key(_cause(choice.cause) | {"set": place})
            target.setdefault("failures", set()).add(cause)
        details["candidates"] = dict(
            inventory=_digest(sorted(inventory)),
            selected=_digest(
                sorted(
                    c
                    for values in inventory.values()
                    for c in values.get("failures", ())
                )
            ),
        )

    if "outages" in details:
        for outage in details["outages"]:
            choice = effects.resolve(outage["cause"])
            if choice is None:
                raise ValueError(f"Unresolved outage in {question!r}")
            sources["outages"].append((choice.section, choice.row))
            target = inventory[element(model, choice.section, choice.row)]
            outage["cause"] = _cause(choice.cause)
            target.setdefault("outages", []).append(_key(outage))
        details["outages"].sort(key=_key)
        for target in inventory.values():
            if "outages" in target:
                target["outages"].sort()

        row = model.questions.row(question)
        selection = model.questions.value("random_failures", row)
        if selection is not None:
            pool = select(model, _plain(selection))
            processes = []
            for index in pool.rows:
                sources["random_failures"].append((pool.kind, int(index)))
                key = element(model, pool.kind, int(index))
                clocks = {
                    field: _duration(tables[pool.kind], int(index), field)
                    for field in _CLOCKS
                }
                inventory[key].update(random_failures=True, **clocks)
                processes.append(dict(kind=key[0], member=key[1], **clocks))
            details["random_failures"] = sorted(processes, key=_key)
    expanded = False
    if time is not None:
        sources["value_failures"] = value_failure_rows(time.value_sources)
        expanded = any(source.expand_groups for source in time.value_sources)
    together = any(chosen for field, chosen in sources.items() if field != "failures")
    if study and not together:
        together = not one_cause(model, study)
    for field, chosen in sources.items():
        # Only a failure policy can expand its groups.
        expand = {"failures": effects.expands(study), "value_failures": expanded}
        for key, entry in failure_spread(
            model, chosen, expand.get(field, False), together
        ).items():
            inventory[key].setdefault("spread", {})[field] = entry
    return inventory


def _outages(model, time, unit) -> list[Object]:
    """Read the declared outages: what fails, how, and in which exact interval.

    The events of a run are no evidence of them, because it can stop before they start.
    """
    names = {"nodes": "node", "physical": "physical", "domains": "domain"}
    tables, horizon = model.tables(), Fraction(time.horizon)
    found = []
    for fault in time.outages:
        interval = [Quantity(Fraction(at), unit) for at in (fault.start, fault.end)]
        if interval[0].amount >= horizon:
            continue
        for effect, (failure, kind, row) in fault.causes:
            if kind != "links":
                target = {names[kind]: tables[kind].addresses[row]}
            elif isinstance(row, int):
                target = model.links.reference(row)
            else:  # One direction of the link.
                target = model.links.reference(row.selected.link, row.selected.from_)
            cause = {"failure": failure, "effect": effect, "element": target}
            found.append(dict(cause=cause, interval=json_value(interval)))
    return found


def _lost_by_demand(
    unit: Fraction,
    names: Sequence[str],
    offered: Sequence[int | Fraction],
    delivered: Sequence[int | Fraction],
) -> dict[str, Fraction]:
    return {
        name: unit * (offer - delivery)
        for name, offer, delivery in zip(names, offered, delivered, strict=True)
    }


def _delivery_metrics(result: Object, prefix: str, values: Object | None) -> None:
    if values:
        for name in ("offered", "delivered", "lost", "lost_share"):
            result[f"{prefix}.{name}"] = values[name]


def _largest(metrics: Object, name: str, parts: Iterable[PartReading]) -> None:
    value = _partial(combine_readings("largest", parts))
    if value is not None:
        metrics[f"largest.{name}"] = value


def _share(loss: Loss) -> PartReading:
    if not loss.offered:
        return PartReading(None, ReadingGap("no_traffic"))
    return PartReading(loss.share)


def _placed_loss(case: Case) -> Loss | None:
    if case.failure is not None:
        return None
    return Loss(case._total("offered"), _lost(case), case._total("excused"))


def _failure_metrics(
    item: Object, cases: list[Case], costs: list[int | None] | None, unit: str
) -> dict[int, Object]:
    """Read each failure of a placement, and the largest reading over all of them.

    ``costs`` has the least healthy path cost of each flow, if the run recorded it.
    """
    metrics, found = item["metrics"], {}
    losses = [_placed_loss(case) for case in cases]
    stretches = [
        None
        if costs is None or loss is None
        else path_stretch(case._case, costs, loss.offered > loss.lost).value
        for case, loss in zip(cases, losses, strict=True)
    ]
    # A case without an answer can have more of everything than the others.
    unknown = [
        PartReading(None, ReadingGap("calculation_failed", case.failure.message))
        for case in cases
        if case.failure is not None
    ]
    answered = [loss for loss in losses if loss is not None]
    _largest(metrics, "lost_share", [*map(_share, answered), *unknown])
    _largest(
        metrics,
        "excused",
        [
            PartReading(Quantity(loss.excused, unit))
            if loss is not None
            else case_reading(case)
            for case, loss in zip(cases, losses, strict=True)
            if case.weight > 0
        ],
    )
    _largest(
        metrics,
        "path_stretch",
        [*(PartReading(one) for one in stretches if one is not None), *unknown],
    )
    filled = {
        id(case): part for case in cases if (part := utilization(case)) is not None
    }
    if answered and filled:
        full = combine_readings("largest", filled.values())
        metrics["largest.utilization"] = _partial(full, full.reason)
    for case, loss, stretch in zip(cases, losses, stretches, strict=True):
        values: Object = {}
        if loss is not None:
            values["excused"] = _exact(loss.excused, unit)
        if stretch is not None:
            values["path_stretch"] = _exact(stretch)
        if loss is not None and (part := filled.get(id(case))) is not None:
            values["utilization"] = _partial(
                combine_readings("largest", [part]), part.gap and str(part.gap)
            )
        found[id(case)] = values
    return found


_MOMENTS = {"during": "during", "after": "end"}
"""What a run over time says of its loss, and how a comparison calls it.

``Followed.loss_<name>`` has the share with what is unknown of it."""


def timed_largest(rows: Iterable[Failure]) -> Object:
    """The largest readings of the runs over time that these failures have."""
    runs = [(one.healthy, one.timed) for one in rows if one.timed is not None]
    metrics: Object = {}
    if not runs:
        return metrics
    failed = [timed for healthy, timed in runs if not healthy]
    losses = [getattr(timed, name) for _, timed in runs for name in _MOMENTS]
    run = runs[0][1].run
    offered = [loss.offered for loss in losses if loss is not None]
    if offered:
        metrics["offered"] = _exact(max(offered), run.rate_unit)
    for name, moment in _MOMENTS.items():
        _largest(
            metrics,
            f"{moment}.lost_share",
            [getattr(timed, f"loss_{name}") for timed in failed],
        )
    _largest(metrics, "convergence", [timed.convergence for timed in failed])
    return metrics


def _convergence(name: str, runs: Iterable[Followed]) -> Object:
    """The longest time from an event until the routes were at rest.

    It has the reason if some run does not know it, and is left out if none took time.
    """
    found = combine_readings("largest", (one.convergence for one in runs))
    if not found.total:
        return {}
    unknown = (gap for gap, _ in found.gaps if gap.kind not in _NONE)
    return {name: _partial(found, convergence_reason(unknown))}


def _timed_cases(
    item: Object, rows: list[Failure], study: TimeStudy, demand: Offer | None
) -> None:
    """Read the loss while routes change and at the end, run by run.

    A draw of the demand goes by its number. Any other run goes by what fails, if no
    other run of the study has the same.
    """

    def view(timed: Followed, name: str, moment: str) -> Object:
        loss: Loss | None = getattr(timed, name)
        if loss is None:
            return {}
        values = delivery_view(loss.offered, loss.offered - loss.lost, unit)
        gap = getattr(timed, f"loss_{name}").gap
        if gap is not None and loss.offered:
            # A larger loss may follow, so what arrived here is no lowest value.
            values["delivered"] = None
            for key, value in (
                ("lost", Quantity(loss.lost, unit)),
                ("lost_share", loss.share),
            ):
                values[key] = _partial(
                    combine_readings("largest", [PartReading(value, gap)])
                )
        return {f"{moment}.{key}": value for key, value in values.items()}

    unit = study.runs[0].rate_unit
    weighted = [run.occurrence for run in study.runs if run.weight]
    offers: dict[int | None, Offer] = {}
    if demand is not None and not draws_one_demand(demand):
        offers = dict(zip(weighted, draw_offers(demand, len(weighted)), strict=True))
    seen = Counter(timed_key(one.timed) for one in rows if one.timed is not None)
    for one in rows:
        assert one.timed is not None
        run, key = one.timed.run, timed_key(one.timed)
        if not run.weight or key is None:
            continue
        if seen[key] > 1:
            item["ambiguous"].add(key)
            continue
        drawn = one.draw is not None
        item["cases"][key] = {
            "causes": json.loads(_case_key(run)),
            "draw": run.occurrence if drawn else None,
            "complete": run.complete,
            **({"demand": offers[run.occurrence]} if drawn else {}),
            **{
                each: value
                for name, moment in _MOMENTS.items()
                for each, value in view(one.timed, name, moment).items()
            },
            **_convergence("convergence", [one.timed]),
        }


def timed_key(one: Followed) -> str | None:
    """What names a run in both answers. None if it has a history of events."""
    if not one.one_state:
        return None
    if "demand_factors" in one.run._row:
        return _key(one.run.occurrence)
    return _case_key(one.run)


def placed_key(case: Case) -> str:
    """What names a case of a placement in both answers.

    With drawn demand each draw is a case. Several draws can fail alike and still
    offer different traffic, so its number names it.
    """
    return _key(case.index) if draws_demand(case) else _case_key(case)


def _placed_failures(outcome) -> list[list[Case]]:
    """The cases of each study of a placement, without that of the healthy network."""
    studies: list[list[Case]] = []
    for case in outcome.cases:
        if case.index == 0:
            studies.append([])
        if case.index or not _takes_nothing(case._study):
            studies[-1].append(case)
    return studies


def _placement(
    item: Object, view: Object, cases, levels, costs, outcome, failed: list[Case]
) -> None:
    metrics = item["metrics"]
    details = item["details"]
    lost_by_demand = demand_reader(_lost_by_demand, "offered", "delivered")
    if cases[0].failure is None:
        _static_matrix(item, outcome, cases[0])
        if view["name"] is None:
            item["losses"] = lost_by_demand(cases[0])
    _delivery_metrics(metrics, "healthy", view["healthy"])
    _delivery_metrics(metrics, "worst", view["worst"])
    if view["worst"] and not view["complete"]:
        lost = Quantity(_amount(metrics["worst.lost"]), cases[0].rate_unit)
        parts = PartReading(lost), PartReading(None, ReadingGap("not_run"))
        # The rest describes the worst answered case, which need not be the worst one.
        for name in ("offered", "delivered", "lost_share"):
            metrics.pop(f"worst.{name}", None)
        metrics["worst.lost"] = _partial(combine_readings("largest", parts))
    references = (outcome._observation or {}).get("reference_cost")
    failures = _failure_metrics(item, failed, references, cases[0].rate_unit)
    healthy = metrics.get("healthy.delivered")
    if healthy and _amount(healthy) and healthy["unit"] == "Gb/s" and costs:
        for name, value in costs["totals"].items():
            metrics[f"{name}/Gb/s"] = _exact(
                value / _amount(healthy),
                "W/(Gb/s)" if name == "power" else "cost/(Gb/s)",
            )
    for field in ("verdict", "healthy_reason", "unavailable", "complete"):
        if view.get(field) is not None:
            details[field] = view[field]
    if view["healthy"] and cases[0].kind == "placement":
        for loss in ("lost_capacity", "lost_path"):
            metrics[f"healthy.{loss}"] = _exact(
                cases[0]._total(loss), cases[0].rate_unit
            )
    if view["name"] is None and not details["draws"]:
        return
    if view["name"] is not None:
        metrics["BAC"] = view["area"]
    for entry in view["bandwidth_shares"]:
        metrics[f"BW@{entry['probability'] * 100:g}"] = entry["share"]
    if view["area"] and levels:
        curve, *_ = _placement_availability(cases, curve=True)
        assert curve is not None
        for level in levels:
            metrics[f"BW@{level * 100:g}"] = json_value(curve._bw_at(level))
    if (losses := view["draw_losses"]) and "unavailable" not in losses:
        _draw_metrics(metrics, losses)
    complete = view["complete"]
    if drawn := draws_demand(cases[0]):
        details["uncertain_demand"] = drawn_text(outcome.drawn_scales)
        complete = all(case.failure is None for case in cases if case.weight)
        details["complete"] = complete
    offers: Iterable[Offer] = ()
    if details["draws"]:
        try:
            demand = demand_draws(outcome, cases)
        except _UnavailableDemand as error:
            item["demand_reason"] = f"Offered demand is unknown: {error}"
        else:
            item["demand_draws"] = demand, details["draws"]
            offers = draw_offers(demand, sum(case.weight > 0 for case in cases))
    each = iter(offers)
    if drawn:
        item["weights"] = _distribution(cases, details["draws"])
    # Cases with one delivery share its losses by demand.
    shared: dict[int, tuple[dict[str, Fraction], list[Fraction | int]]] = {}
    total = delivered = lost = Fraction(0)
    for case in cases:
        if not case.weight:
            continue
        key = placed_key(case)
        data = _weight(case, details["draws"])
        data["causes"] = json.loads(_case_key(case))
        data["draw"] = None
        if drawn:
            data |= {"draw": case.index, "demand": next(each, None)}
        if case.failure is None:
            data.update(_delivery(case))
            data["losses"] = losses = lost_by_demand(case)
            data.update(failures.get(id(case), {}))
            shared.setdefault(id(losses), (losses, []))[1].append(case.weight)
            delivered += _amount(data["delivered"]) * case.weight
            lost += _amount(data["lost"]) * case.weight
            total += case.weight
        else:
            data["failure"] = case.failure.message
        if key in item["cases"]:
            raise ValueError(f"Ambiguous failure cases in {case.question!r}: {key}")
        item["cases"][key] = data
    if total and complete:
        weighted: dict[str, Fraction] = defaultdict(Fraction)
        for losses, weights in shared.values():
            weight = sum(weights)
            for name, amount in losses.items():
                weighted[name] += amount * weight
        item["losses"] = {name: amount / total for name, amount in weighted.items()}
        metrics["mean.delivered"] = _exact(delivered / total, cases[0].rate_unit)
        metrics["mean.lost"] = _exact(lost / total, cases[0].rate_unit)


def _draw_metrics(metrics: Object, losses: Object) -> None:
    """Read how often and how much the draws lose, by priority and by limit."""
    for row in losses["classes"]:
        who = "" if row["priority"] is None else f"priority {row['priority']} "
        metrics[f"{who}loss_probability"] = row["loss_probability"]
        metrics[f"{who}lost_volume_ratio"] = row["lost_volume_ratio"]
    for row in losses["limits"]:
        metrics[f"{limit_text(row)} violation_rate"] = row["violation_rate"]


def _weight(case, draws) -> Object:
    if case.weight_kind == "occurrences":
        return dict(
            count=int(case.weight),
            weight=_exact(Fraction(case.weight) / draws, "share of draws"),
        )
    return dict(weight=_exact(Fraction(case.weight), "chance"))


def _static_matrix(item: Object, outcome, case: Case) -> None:
    """Add what a placement or a scale search offered, or why that is unknown."""
    try:
        traffic = [*static_traffic(outcome, case).values()]
    except _UnavailableDemand as error:
        item["demand_reason"] = f"Offered demand is unknown: {error}"
        return
    if case.kind == "max_scale":
        total = sum((one.rate for one in traffic), Fraction())
    else:
        total = case._total("offered")
    offered = offer(traffic, outcome.q, case.rate_unit, priorities=False)
    item["offer"] = offered
    item["details"]["demand_matrix"] = _demand_matrix(offered, total)


def _demand_matrix(offered: Offer, total: Fraction) -> Object:
    return dict(sha256=offered["key"], total=_exact(total, offered["unit"]))


def _settings(table, name, defaults: Object) -> Object:
    """Read resolved fields without asking or solving the question again."""
    from netlab_model import fraction_text, model_number

    row = table.row(name)
    result = {}
    for field, default in defaults.items():
        fact = table.value(field, row)
        value = _plain(fact) if fact is not None else default
        if type(value) in (float, int):
            value = fraction_text(model_number(value))
        if value is not None:
            result[field] = value
    return result


def _law(model, study) -> Object:
    """The record of a failure study and of the sets that its modes name."""
    fields = dict(any=None, probability=None, effect="down", weight_by=None)
    law = _settings(
        model.failures, study, dict(modes=None, expand_groups=False, **fields)
    )
    if named := named_sets(model, study):
        # The effect of a set in a mode can come from the mode.
        fields["effect"] = None
        law["sets"] = [_settings(model.failures, item, fields) for item in named]
    return law


def answers(run: Run, summary: Object, levels, costs) -> dict[tuple, Object]:
    """Read the numbers of a run and what they rest on, without its model and cases."""
    result = {}
    for question in summary["questions"]:
        _question(result, run, question, levels, costs)
    return result


def _campaign_readings(study: TimeStudy) -> Object:
    """The readings of every campaign and of every field that campaigns set."""
    first = next((run for run in study.runs if run.weight), None)
    if first is None or not first.campaigns:
        return {}
    result = {}
    fields = [item.field for item in first.values or ()]
    shares = ("finished", "closed")
    for course in first.campaigns:
        found = campaign_metrics(study, course.campaign, fields[0])
        for name in (*shares, "time_to_finish", "mean_affected", "most_affected"):
            value = getattr(found, name)
            unit = "share of runs" if name in shares else "targets"
            result[f"campaign {course.campaign}.{name}"] = (
                _exact(value, unit)
                if isinstance(value, Fraction)
                else json_value(value)
            )
        result[f"campaign {course.campaign}.mean_sick"] = json_value(found.mean_sick)
    for field in fields:
        found = campaign_metrics(study, first.campaigns[0].campaign, field)
        assert found.most_values is not None
        result[f"field {field}.most_values"] = _exact(found.most_values, "values")
        result[f"field {field}.mean_mixed"] = json_value(found.mean_mixed)
    return result


def _work_readings(study: TimeStudy) -> Object:
    """The readings of every maintenance plan and of every health policy."""
    from netlab_model import read_fraction

    first = next((run for run in study.runs if run.weight), None)
    if first is None:
        return {}
    policies = dict.fromkeys(group.policy for group in first.health or ())
    found: list[tuple[str, str, Any]] = [
        *(
            [("finish_by", "share of runs", finish_metrics(study))]
            if first.finish is not None
            else []
        ),
        *(
            (f"plan {p.plan}", "tasks", maintenance_metrics(study, p.plan))
            for p in first.plans or ()
        ),
        *(
            (f"policy {policy}", "groups", health_metrics(study, policy))
            for policy in policies
        ),
    ]
    return {
        f"{name}.{part}": _exact(value, "times" if part == "mean_interrupted" else unit)
        if isinstance(value := getattr(readings, part), Fraction)
        else _exact(read_fraction(value))
        if type(value) is int
        else json_value(value)
        for name, unit, readings in found
        for part in type(readings).__annotations__
        if part != "reasons"
    }


def _question(
    result: dict[tuple, Object],
    run: Run,
    question: Object,
    levels,
    costs,
) -> None:
    from netlab_model import fraction_text

    name, kind = question["name"], question["type"]
    outcome = run[name]
    base = dict(status=question["status"], reason=question["reason"])

    def add(study=None, state=None, time=None, **details):
        key = (name, kind, study, _key(state or []))
        if key in result:
            raise ValueError(f"Ambiguous study for {name!r}: {study}")
        inventory = {}
        if (study or "outages" in details) and run.model is not None:
            inventory = _failure_inputs(run.model, name, study, details, time)
        if study and run.model is not None:
            details["failure_law"] = _law(run.model, study)
        entry = {
            "details": {**base, **details},
            "metrics": {},
            "cases": {},
            "ambiguous": set(),
            "units": outcome.rate_unit,
            "inventory": inventory,
            "value_failures": read_value_failures(
                run.model,
                name,
                time,
                _published(run)["provenance"]["model"]["document"],
            )
            if time is not None and run.model is not None
            else None,
        }
        result[key] = entry
        return entry

    if base["status"] != "answered":
        add()
        return
    from netlab_model import ask

    assert run.model is not None
    questions = run.model.questions
    base["quantum"] = "None" if outcome.q is None else fraction_text(outcome.q)
    goal: Object = dict(forwarding=None, exclude=None)
    if kind == "max_scale":
        base["grid"] = _settings(questions, name, dict(resolution=None, up_to=None))
        from netlab_model import QUESTION_LIMITS

        goal.update(dict.fromkeys(QUESTION_LIMITS))
        goal["delay_percentile"] = None
    if kind == "max_flow":
        goal["mode"] = "combine"
    if kind == "loss_over_time":
        goal.update(quiet_time=0, finish_by=None, controller_phase="worst")
    base["goal"] = _settings(questions, name, goal)
    if kind == "loss_over_time":
        # Only a campaign changes a value that a failure can follow.
        row = questions.row(name)
        campaigns, planned = (
            questions.value(field, row) for field in ("campaigns", "outages")
        )
        asked = ask(run.model, name).time if campaigns or planned else None
        time = asked if campaigns else None
        unknown, offered = None, None
        try:
            assert outcome.q is not None
            traffic = time_traffic(run.model, name, outcome.q)
        except _UnavailableDemand as error:
            unknown = f"Offered demand is unknown: {error}"
        else:
            total = sum((one.rate for one in traffic), Fraction())
            offered = offer(traffic, outcome.q, outcome.rate_unit, priorities=False)
            base["demand_matrix"] = _demand_matrix(offered, total)
        lists = {one.study: one for one in _time_lists(name, outcome)}
        for index, timed in enumerate(outcome.time_studies):
            runs = [r for r in timed.runs if r.weight]
            entry = add(
                timed.name,
                timed.task,
                time,
                seed=timed.seed,
                draws=timed.iterations,
                horizon=json_value(runs[0].horizon) if runs else None,
                outages=_outages(run.model, asked, runs[0].time_unit)
                if planned and runs
                else [],
                complete=bool(runs) and all(r.complete for r in runs),
            )
            entry["weights"] = _distribution(runs, timed.iterations)
            entry["offer"] = offered
            demand: Offer | None = None
            if unknown is not None:
                entry["demand_reason"] = unknown
            elif timed.iterations:
                demand = run_demand(outcome, run.model, timed)
                entry["demand_draws"] = demand, timed.iterations
            loss = combine_readings(
                "largest", [PartReading(r.lost, r.gap) for r in runs]
            )
            listed = lists.get(index)
            rows = [] if listed is None else list(listed.failures)
            followed = [one.timed for one in rows if one.timed and one.timed.run.weight]
            entry["metrics"] = {
                "worst.loss": _partial(loss),
                "mean.loss": json_value(timed.weighted_loss),
                **_convergence("largest.convergence", followed),
            }
            if unknown is None and rows:
                entry["metrics"] = timed_largest(rows) | entry["metrics"]
                _timed_cases(entry, rows, timed, demand)
            if entry["details"]["complete"]:
                entry["metrics"].update(_campaign_readings(timed))
                entry["metrics"].update(_work_readings(timed))
            else:
                entry["details"]["reason"] = (
                    f"{loss.total} runs: {loss.reason}" if runs else "no draws"
                )
        return
    offsets = {id(case): i for i, case in enumerate(outcome.cases)}
    failed = (
        _placed_failures(outcome)
        if kind == "placement"
        else [[]] * len(question["studies"])
    )
    for view, static, failures in zip(
        question["studies"], outcome.static_studies, failed, strict=True
    ):
        cases = static.judged_cases
        item = add(
            view["name"], view["state"], seed=static.seed, draws=static.iterations
        )
        details = item["details"]
        if kind == "placement":
            _placement(item, view, cases, levels, costs, outcome, failures)
        elif kind == "max_scale":
            worst = view["worst"] or {}
            _static_matrix(item, outcome, cases[0])
            details.update(
                fit=view["fit"],
                stop_reason=worst.get("stop_reason"),
                bound=worst.get("bound"),
            )
            item["metrics"]["scale"] = worst.get("factor")
            item["weights"] = _distribution(cases, static.iterations)
        elif kind == "max_flow":
            for case in cases:
                data = case_view(outcome, offsets[id(case)])
                key = _case_key(case)
                if key in item["cases"]:
                    raise ValueError(f"Ambiguous flow case in {name!r}: {key}")
                flows = _weight(case, static.iterations)
                flows.update(causes=json.loads(key), draw=None)
                for pair in data["pairs"]["value"] or []:
                    ends = _key([pair["sources"], pair["destinations"]])
                    if ends in flows:
                        raise ValueError(
                            f"Ambiguous flow endpoints in {name!r}: {ends}"
                        )
                    flows[ends] = pair["flow"]
                if case.failure is not None:
                    flows["failure"] = case.failure.message
                item["cases"][key] = flows


def _distribution(cases, draws):
    weights = defaultdict(Fraction)
    for case in cases:
        if case.weight:
            weights[_case_key(case)] += Fraction(case.weight) / (draws or 1)
    return dict(weights)


def _weights(item):
    if "weights" in item:
        return item["weights"]
    return {
        key: _amount(v["weight"])
        for key, v in item["cases"].items()
        if _amount(v["weight"])
    }


def _lacking(run: Object, key: tuple, answer: Object) -> Object | None:
    """What a run lacks to answer a question, or None if it has the answer.

    It is all ``answers``, the ``question``, its ``answer``, or the ``study``, if the
    run answers the question only for other failures or states.
    """
    details = answer["details"]
    if details["status"] == "answered":
        return None
    asked = [one["details"] for k, one in run["answers"].items() if k[:2] == key[:2]]
    if details["status"] == "missing":
        details = next((one for one in asked if one["status"] != "answered"), None)
    if details:
        return {"lacks": "answer", "reason": details["reason"]}
    if asked:
        return {"lacks": "study", "reason": None}
    if run["answers"]:
        return {"lacks": "question", "reason": None}
    return {"lacks": "answers", "reason": run["reason"]}


def _unanswered_text(found: list[Object]) -> str:
    if len(found) > 1:
        return "neither run has an answer to this question"
    (one,) = found
    said = {
        "answers": "has no answers",
        "question": "does not ask this question",
        "answer": "has no answer to this question",
        "study": "answers this question only for other failures or states",
    }[one["lacks"]]
    name = "the first run" if one["run"] == "before" else "the second run"
    why = f": {one['reason'].removesuffix('.')}" if one["reason"] else ""
    return f"{name} {said}{why}"


def _incompatible(a: Object, b: Object) -> str | None:
    left, right = a["details"], b["details"]
    if a["units"] != b["units"]:
        return "different rate units"
    if left.get("horizon") != right.get("horizon"):
        return "different time windows"
    if left.get("failure_law") != right.get("failure_law"):
        return "different failure laws"
    old, new = a["inventory"], b["inventory"]
    shared = old.keys() & new.keys()

    for field, reason in _FAILURE_SOURCES.items():
        if any(old[key].get(field) != new[key].get(field) for key in shared):
            return reason
        if any(
            not same_spread(before[field], after[field], shared)
            for key in shared
            if field in (before := old[key].get("spread", {}))
            and field in (after := new[key].get("spread", {}))
        ):
            return f"{reason}: other elements fail together"
    if why := value_failure_difference(
        a.get("value_failures"), b.get("value_failures")
    ):
        return why
    if left.get("grid") != right.get("grid"):
        return "different search grids"
    if left["goal"] != right["goal"]:
        return "different question objectives"
    if left.get("fit") or right.get("fit"):
        if left.get("fit") != "largest" or right.get("fit") != "largest":
            return "no two finite maximum scales"
        if left.get("demand_matrix") != right.get("demand_matrix") and not rounding(
            a.get("offer"), b.get("offer")
        ):
            return "different demand matrices"
    return None


_CASE_FACTS = {"failure", "count", "losses", "causes", "draw", "demand", "complete"}
"""What a case says of itself beside its metrics."""


def _metrics(
    left: Object,
    right: Object,
    reason: str | None,
    incomplete: bool = False,
    draws: str | None = None,
    *,
    matrix_changed: bool,
    rounded: bool = False,
) -> Object:
    result = {}
    for name in dict.fromkeys((*left, *right)):
        if name in _CASE_FACTS:
            continue
        why = reason
        if not name.startswith("healthy."):
            why = why or draws
            if incomplete and name.startswith(
                ("worst.", "mean.", "largest.", "BW@", "BAC")
            ):
                why = why or "incomplete failure population"
        if name in ("BAC", "capex/Gb/s", "power/Gb/s") or name.startswith("BW@"):
            basis, label = "healthy.delivered", "delivery without failures"
        elif name.endswith("lost_share"):
            # The largest share is over failures of one offer. A replayed table can come
            # from a network that was never healthy, so its worst case has to tell it.
            whole = next(
                (
                    each
                    for each in ("offered", "healthy.offered")
                    if each in left or each in right
                ),
                "worst.offered",
            )
            basis, label = (
                whole
                if name.startswith("largest.")
                else name.removesuffix("lost_share") + "offered",
                "offered traffic",
            )
        else:
            basis, label = None, None
        # A demand rounds up, so another quantum can change what all of them offered.
        if (
            basis
            and (left.get(basis) is None or left.get(basis) != right.get(basis))
            and not (rounded and label == "offered traffic")
        ):
            why = why or f"different or missing {label}"
        if basis and matrix_changed:
            why = why or "different or missing demand matrices"
        item = reading(left.get(name), right.get(name), why)
        if basis:
            item["basis"] = basis
        result[name] = item
    return result


def _matches(left, right):
    """Allow a unique study rename within one question and state."""
    removed = left.keys() - right.keys()
    added = right.keys() - left.keys()

    def signature(key, row):
        name, kind, _, state = key
        details = row["details"]
        return (
            name,
            kind,
            state,
            details.get("failure_law"),
            details.get("candidates"),
            _weights(row),
        )

    for key, row in left.items():
        match = key
        if key in removed and key[2]:
            target = signature(key, row)
            candidates = [k for k in added if k[2] and signature(k, right[k]) == target]
            if (
                len(candidates) == 1
                and sum(signature(k, left[k]) == target for k in removed) == 1
            ):
                match = candidates[0]
                added.remove(match)
        yield key, match
    for key in right:
        if key in added:
            yield key, key


def _losses(left, right, a, b, reason):
    def value(losses, name, row):
        return _exact(losses[name], row["units"]) if name in losses else None

    x, y = left.get("losses", {}), right.get("losses", {})
    return {
        name: reading(value(x, name, a), value(y, name, b), reason)
        for name in sorted(x.keys() | y.keys())
    }


def _own(value: Any) -> Any:
    """A copy that shares nothing its reader could change."""
    if isinstance(value, dict):
        return {key: _own(part) for key, part in value.items()}
    if isinstance(value, list):
        return [_own(part) for part in value]
    return value


def _failure_warnings(a, b):
    if (
        a["details"].get("status") != "answered"
        or b["details"].get("status") != "answered"
    ):
        return
    old, new = a["inventory"], b["inventory"]
    for field in _FAILURE_SOURCES:
        if {k for k, v in old.items() if field in v} != {
            k for k, v in new.items() if field in v
        }:
            yield "Eligible failures changed."
            break
    shared = [
        k
        for k in old.keys() & new.keys()
        if "random_failures" in old[k] and "random_failures" in new[k]
    ]
    changed = [
        field
        for field in _CLOCKS
        if any(old[k][field] != new[k][field] for k in shared)
    ]
    if changed:
        yield (
            f"Changed {', '.join(changed)} may shift random failure weights. "
            "Equal seeds do not guarantee equal failures."
        )


class AnswerPair:
    """The answers of two runs to one question and study, and why they may differ."""

    def __init__(
        self,
        kind: str,
        before: Object,
        after: Object,
        *,
        same_versions: bool,
        unanswered: list[Object],
    ) -> None:
        self.before, self.after = before, after
        self.unanswered = unanswered
        first, second = before["details"], after["details"]
        # Why no case has a difference. A run that stopped early hides only its own.
        self.apart = (
            _unanswered_text(unanswered) if unanswered else _incompatible(before, after)
        )
        if not same_versions:
            self.apart = self.apart or "different metric versions"
        self.unknown = before.get("demand_reason") or after.get("demand_reason")
        self.draws = self.unknown or demand_difference(
            before.get("demand_draws"), after.get("demand_draws")
        )
        self.incomplete = first.get("complete") is False or (
            second.get("complete") is False
        )
        self.reason = self.apart
        if self.incomplete and "horizon" in first:
            self.reason = self.reason or INCOMPLETE
        old, new = before.get("offer"), after.get("offer")
        drawn = before.get("demand_draws"), after.get("demand_draws")
        self.rounding = rounding(old, new) or demand_rounding(*drawn)
        self.matrix_changed = kind in ("placement", "loss_over_time") and (
            old is None
            or new is None
            or (old["key"] != new["key"] and not rounding(old, new))
        )

    def metrics(self, left: Object, right: Object) -> Object:
        """Pair readings over all failures, or over some of them on both sides."""
        return _metrics(
            left,
            right,
            self.reason,
            self.incomplete,
            self.draws,
            matrix_changed=self.matrix_changed,
            rounded=self.rounding is not None,
        )

    @property
    def cases(self) -> list[str]:
        """The names of the cases of both answers that name one case in each."""
        a, b = self.before, self.after
        names = dict.fromkeys((*a["cases"], *b["cases"]))
        return [name for name in names if name not in a["ambiguous"] | b["ambiguous"]]

    def why(self, x: Object, y: Object) -> str | None:
        """Why the readings of two cases with one name have no difference."""
        why = self.apart
        if (x or y)["draw"] is not None:
            why = why or self.unknown
        if x and y:
            old, new = x.get("demand"), y.get("demand")
            if (old and old["key"]) != (new and new["key"]) and not rounding(old, new):
                why = why or "different demand in this draw"
            if x["causes"] != y["causes"]:
                why = why or "different failures in this draw"
            if not (x.get("complete", True) and y.get("complete", True)):
                why = why or INCOMPLETE
        return why

    @cached_property
    def paired(self) -> dict[str, Object]:
        """The paired readings of every case, by its name."""
        a, b = self.before["cases"], self.after["cases"]
        return {
            name: self.case(a.get(name, {}), b.get(name, {})) for name in self.cases
        }

    @property
    def compared(self) -> tuple[int, int]:
        """How many of the cases have a difference in a result, and of how many.

        A difference of 0 counts. That of the weight does not, because it is no result.
        """
        known = sum(
            any(
                one["delta"] is not None
                for name, one in case.items()
                if name != "weight"
            )
            for case in self.paired.values()
        )
        return known, len(self.paired)

    def case(self, x: Object, y: Object, why: str | None = None) -> Object:
        """Pair the readings of one case, or give ``why`` they have no difference."""
        why = why or self.why(x, y)
        return _metrics(
            x,
            y,
            why,
            matrix_changed=self.matrix_changed,
            rounded=self.rounding is not None,
        )


def answer_pairs(
    before: Object, after: Object
) -> Iterable[tuple[tuple, tuple, AnswerPair]]:
    """Pair the answers of two runs, each with its key in both."""
    left, right = before["answers"], after["answers"]
    empty = dict(details={"status": "missing"}, metrics={}, cases={}, ambiguous=set())
    same = before["versions"] == after["versions"]
    for key, match in _matches(left, right):
        a, b = left.get(key, empty), right.get(match, empty)
        unanswered = [
            {"run": name, **lacking}
            for name, run, at, answer in (
                ("before", before, key, a),
                ("after", after, match, b),
            )
            if (lacking := _lacking(run, at, answer))
        ]
        yield (
            key,
            match,
            AnswerPair(key[1], a, b, same_versions=same, unanswered=unanswered),
        )


def compare_answers(before: Object, after: Object) -> list[Object]:
    output = []
    for key, match, pair in answer_pairs(before, after):
        question, kind, study, state = key
        a, b, reason = pair.before, pair.after, pair.reason
        first, second = a["details"], b["details"]
        warnings = []
        if key != match:
            warnings.append(f"Failure law renamed from {study} to {match[2]}.")
        if (
            first.get("quantum")
            and second.get("quantum")
            and first["quantum"] != second["quantum"]
        ):
            warnings.append(
                f"Traffic quantum changed from {first['quantum']} to {second['quantum']}."
            )
        sampled = first.get("draws") or second.get("draws")
        if (
            (study or sampled)
            and first.get("status") == second.get("status") == "answered"
            and _weights(a) != _weights(b)
        ):
            warnings.append(
                "Observed cases or sample weights changed. Equal seeds do not guarantee equal failures."
                if sampled
                else "Failure cases or probability weights changed."
            )
        warnings.extend(_failure_warnings(a, b))
        if sampled:
            warnings.append(
                "Sampling noise is possible. Check equal demand and law with independent repeats."
            )
        cases = []
        # Cases that share their losses on both sides are compared once. Each gets a
        # copy, as a reader of the report may change it.
        compared: dict[tuple[int, int, str | None], Object] = {}
        for identity, metrics in pair.paired.items():
            x, y = a["cases"].get(identity, {}), b["cases"].get(identity, {})
            why = pair.why(x, y)
            key = id(x.get("losses")), id(y.get("losses")), why
            if key not in compared:
                compared[key] = _losses(x, y, a, b, why)
            cases.append(
                dict(
                    draw=(x or y)["draw"],
                    causes=(x or y)["causes"],
                    after_causes=(y or x)["causes"],
                    before_failure=x.get("failure"),
                    after_failure=y.get("failure"),
                    before_count=x.get("count"),
                    after_count=y.get("count"),
                    metrics=metrics,
                    lost_by_demand=_own(compared[key]),
                )
            )
        output.append(
            dict(
                question=question,
                type=kind,
                study=study,
                after_study=match[2],
                state=json.loads(state),
                before=first,
                after=second,
                reason=reason,
                compared_cases=dict(
                    zip(("known", "total"), pair.compared, strict=True)
                ),
                unanswered=pair.unanswered,
                rounding=pair.rounding and rounding_view(pair.rounding),
                metrics=pair.metrics(a["metrics"], b["metrics"]),
                cases=cases,
                lost_by_demand=_losses(a, b, a, b, reason or pair.draws),
                warnings=warnings,
            )
        )
    return output
