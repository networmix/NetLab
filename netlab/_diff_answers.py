"""Readings of a run in the form in which two runs can be compared."""

from __future__ import annotations

import json
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
from typing import Any

from ._draws import demand_difference, demand_draws, draws_demand, run_demand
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
from ._planned import _UnavailableDemand
from ._view_summary import _amount, _total, delivery_view, drawn_text, limit_text
from .jobs import _plain
from .metrics.campaign import campaign_metrics
from .metrics.model import _placement_availability, _published
from .metrics.work import finish_metrics, health_metrics, maintenance_metrics
from .results import Case, Run, TimeRun, TimeStudy, _takes_nothing
from .views import _exact, case_view, json_value

Object = dict[str, Any]


def _key(value: object) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _digest(value: object) -> str:
    return sha256(_key(value).encode()).hexdigest()


def reading(
    before: Object | None, after: Object | None, reason: str | None = None
) -> Object:
    """Pair two readings, with their difference or the reason why there is none."""
    delta = None
    if before is None or after is None:
        reason = reason or "reading unavailable"
    elif before["unit"] != after["unit"]:
        reason = "different units"
    elif not reason:
        delta = _exact(_amount(after) - _amount(before), after["unit"])
    return dict(before=before, after=after, delta=delta, reason=reason)


def _cause(cause):
    return {k: v for k, v in cause.items() if k != "failure"}


def _case_key(case: Case | TimeRun) -> str:
    # A cause without an effect does not tell the healthy network from itself.
    if isinstance(case, Case) and case.index == 0 and _takes_nothing(case._study):
        return _key([])
    # Ordering of draws and failure declarations can change across publications.
    return _key(sorted(map(_cause, case.causes), key=_key))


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


def _outages(run: TimeRun):
    """Use the resolved target, effect and exact interval, independent of set names."""
    return [
        dict(
            cause=event["cause"]["cause"],
            interval=json_value(event["cause"]["interval"]),
        )
        for event in run.events
        if event["kind"] == "outage_start"
    ]


def _delivery(case: Case):
    offered, delivered = case.offered, case.delivered
    losses = {
        name: rate.amount - delivered[name].amount for name, rate in offered.items()
    }
    return delivery_view(_total(offered), _total(delivered), case.rate_unit), losses


def _delivery_metrics(result: Object, prefix: str, values: Object | None) -> None:
    if values:
        for name in ("offered", "delivered", "lost", "lost_share"):
            result[f"{prefix}.{name}"] = values[name]


def _placement(item: Object, view: Object, cases, levels, costs, outcome) -> None:
    metrics = item["metrics"]
    details = item["details"]
    if cases[0].failure is None:
        details["demand_matrix"] = _offered_matrix(cases[0])
        if view["name"] is None:
            _, item["losses"] = _delivery(cases[0])
    _delivery_metrics(metrics, "healthy", view["healthy"])
    _delivery_metrics(metrics, "worst", view["worst"])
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
                _total(getattr(cases[0], loss)), cases[0].rate_unit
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
    digests = ()
    if details["draws"]:
        try:
            digests = demand_draws(outcome, cases)
        except _UnavailableDemand as error:
            item["demand_reason"] = f"Offered demand is unknown: {error}"
    if digests:
        item["demand_draws"] = digests, details["draws"]
    each = iter(digests)
    if drawn:
        item["weights"] = _distribution(cases, details["draws"])
    weighted = defaultdict(Fraction)
    total = delivered = lost = Fraction(0)
    for case in cases:
        if not case.weight:
            continue
        # With drawn demand each draw is a case, and its number names it in both
        # answers. Several draws can fail alike and still offer different traffic.
        key = _key(case.index) if drawn else _case_key(case)
        data = _weight(case, details["draws"])
        data["causes"] = json.loads(_case_key(case))
        data["draw"] = None
        if drawn:
            data |= {"draw": case.index, "demand": next(each, None)}
        if case.failure is None:
            values, losses = _delivery(case)
            data.update(values)
            data["losses"] = losses
            for name, amount in losses.items():
                weighted[name] += amount * case.weight
            delivered += _amount(data["delivered"]) * case.weight
            lost += _amount(data["lost"]) * case.weight
            total += case.weight
        else:
            data["failure"] = case.failure.message
        if key in item["cases"]:
            raise ValueError(f"Ambiguous failure cases in {case.question!r}: {key}")
        item["cases"][key] = data
    if total and complete:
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


def _offered_matrix(case: Case) -> Object:
    """The reference includes the applied scale and rounding of each split."""
    from netlab_model import fraction_text

    flows = defaultdict(list)
    for leaf in case.leaves:
        flows[leaf.demand].append(
            (
                sorted(leaf.sources),
                sorted(leaf.destinations),
                fraction_text(leaf.offered.amount),
            )
        )
    offered = case.offered
    demands = [
        (fraction_text(rate.amount), sorted(flows[name]))
        for name, rate in offered.items()
    ]
    return dict(
        sha256=_digest(sorted(demands)), total=_exact(_total(offered), case.rate_unit)
    )


def _matrix(case: Case) -> dict:
    """Compare effective rates and flow endpoints even after row renumbering."""
    from netlab_model import DemandFlow, DemandSplit

    from ._bottleneck import _demands

    addresses = case.model.nodes.addresses

    def split(tree):
        if isinstance(tree, DemandFlow):
            return [
                sorted(addresses[row] for row in side)
                for side in (tree.sources, tree.targets)
            ]
        if isinstance(tree, DemandSplit):
            return {
                "split": sorted((split(child) for child in tree.children), key=_key)
            }
        return {"unplaced": str(tree.reason)}

    demands = _demands(case)
    return dict(
        sha256=_digest(
            sorted(((str(item.rate), split(item.tree)) for item in demands), key=_key)
        ),
        total=_exact(sum((d.rate for d in demands), Fraction()), case.rate_unit),
    )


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
        campaigns = questions.value("campaigns", questions.row(name))
        time = ask(run.model, name).time if campaigns else None
        for timed in outcome.time_studies:
            runs = [r for r in timed.runs if r.weight]
            entry = add(
                timed.name,
                timed.task,
                time,
                seed=timed.seed,
                draws=timed.iterations,
                horizon=json_value(runs[0].horizon) if runs else None,
                outages=_outages(runs[0]) if runs else [],
                complete=bool(runs) and all(r.complete for r in runs),
            )
            entry["weights"] = _distribution(runs, timed.iterations)
            if timed.iterations:
                entry["demand_draws"] = (
                    run_demand(run.model, name, runs, timed.seed),
                    timed.iterations,
                )
            entry["metrics"] = {
                "worst.loss": json_value(timed.worst_loss),
                "mean.loss": json_value(timed.weighted_loss),
                "largest.convergence": json_value(timed.largest_convergence),
            }
            if entry["details"]["complete"]:
                entry["metrics"].update(_campaign_readings(timed))
                entry["metrics"].update(_work_readings(timed))
            else:
                entry["details"]["reason"] = next(
                    (r.status for r in runs if not r.complete), "no draws"
                )
        return
    offsets = {id(case): i for i, case in enumerate(outcome.cases)}
    for view, static in zip(question["studies"], outcome.static_studies, strict=True):
        cases = static.judged_cases
        item = add(
            view["name"], view["state"], seed=static.seed, draws=static.iterations
        )
        details = item["details"]
        if kind == "placement":
            _placement(item, view, cases, levels, costs, outcome)
        elif kind == "max_scale":
            worst = view["worst"] or {}
            details.update(
                fit=view["fit"],
                stop_reason=worst.get("stop_reason"),
                demand_matrix=_matrix(cases[0]),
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


def _incompatible(a: Object, b: Object) -> str | None:
    left, right = a["details"], b["details"]
    if left.get("status") != "answered" or right.get("status") != "answered":
        return "missing or unanswered question"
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
        if left.get("demand_matrix") != right.get("demand_matrix"):
            return "different demand matrices"
    if "horizon" in left and not (left["complete"] and right["complete"]):
        return "incomplete time window"
    return None


def _metrics(
    left: Object,
    right: Object,
    reason: str | None,
    incomplete: bool = False,
    draws: str | None = None,
    *,
    matrix_changed: bool,
) -> Object:
    result = {}
    for name in dict.fromkeys((*left, *right)):
        if name in ("failure", "count", "losses", "causes", "draw", "demand"):
            continue
        why = reason
        if not name.startswith("healthy."):
            why = why or draws
            if incomplete and name.startswith(("worst.", "mean.", "BW@", "BAC")):
                why = why or "incomplete failure population"
        if name in ("BAC", "capex/Gb/s", "power/Gb/s") or name.startswith("BW@"):
            basis, label = "healthy.delivered", "healthy delivery"
        elif name.endswith("lost_share"):
            basis, label = (
                name.removesuffix("lost_share") + "offered",
                "offered traffic",
            )
        else:
            basis, label = None, None
        if basis and (left.get(basis) is None or left.get(basis) != right.get(basis)):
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


def compare_answers(before: Object, after: Object) -> list[Object]:
    output = []
    left, right = before["answers"], after["answers"]
    empty = dict(details={"status": "missing"}, metrics={}, cases={})
    for key, match in _matches(left, right):
        question, kind, study, state = key
        a, b = left.get(key, empty), right.get(match, empty)
        first, second = a["details"], b["details"]
        reason = _incompatible(a, b)
        if before["versions"] != after["versions"]:
            reason = reason or "different metric versions"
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
        matrix_changed = kind == "placement" and (
            "demand_matrix" not in first
            or first["demand_matrix"] != second.get("demand_matrix")
        )
        draws = (
            a.get("demand_reason")
            or b.get("demand_reason")
            or demand_difference(a.get("demand_draws"), b.get("demand_draws"))
        )
        metrics = _metrics(
            a["metrics"],
            b["metrics"],
            reason,
            first.get("complete") is False or second.get("complete") is False,
            draws,
            matrix_changed=matrix_changed,
        )
        cases = []
        for identity in dict.fromkeys((*a["cases"], *b["cases"])):
            x, y = a["cases"].get(identity, {}), b["cases"].get(identity, {})
            causes = (x or y)["causes"]
            why = reason
            if (x or y)["draw"] is not None:
                why = why or a.get("demand_reason") or b.get("demand_reason")
            for field in ("demand", "causes") if x and y else ():
                if x.get(field) != y.get(field):
                    what = "failures" if field == "causes" else field
                    why = why or f"different {what} in this draw"
            cases.append(
                dict(
                    draw=(x or y)["draw"],
                    causes=causes,
                    after_causes=(y or x)["causes"],
                    before_failure=x.get("failure"),
                    after_failure=y.get("failure"),
                    before_count=x.get("count"),
                    after_count=y.get("count"),
                    metrics=_metrics(x, y, why, matrix_changed=matrix_changed),
                    lost_by_demand=_losses(x, y, a, b, why),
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
                metrics=metrics,
                cases=cases,
                lost_by_demand=_losses(a, b, a, b, reason or draws),
                warnings=warnings,
            )
        )
    return output
