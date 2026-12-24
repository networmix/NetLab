"""Comparable readings from two independently checked publications."""

from __future__ import annotations

import json
from fractions import Fraction
from hashlib import sha256
from typing import Any

from ._view_summary import _amount, _delivery, _total
from .metrics.model import _placement_availability
from .results import Case, Run
from .views import _exact, case_view, json_value

Object = dict[str, Any]


def _key(value: object) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _digest(value: object) -> str:
    return sha256(_key(value).encode()).hexdigest()


def reading(
    before: Object | None, after: Object | None, reason: str | None = None
) -> Object:
    """Subtract exact amounts only after their interpretation has been checked."""
    delta = None
    if before is None or after is None:
        reason = reason or "reading unavailable"
    elif before["unit"] != after["unit"]:
        reason = "different units"
    elif not reason:
        delta = _exact(_amount(after) - _amount(before), after["unit"])
    return dict(before=before, after=after, delta=delta, reason=reason)


def _case_key(case: Case) -> str:
    # Ordering of draws and failure declarations can change across publications.
    return _key(
        sorted(
            [
                {k: v for k, v in cause.items() if k != "failure"}
                for cause in case.causes
            ],
            key=_key,
        )
    )


def _delivery_metrics(result: Object, prefix: str, values: Object | None) -> None:
    if values:
        for name in ("offered", "delivered", "lost", "lost_share"):
            result[f"{prefix}.{name}"] = values[name]


def _placement(item: Object, view: Object, cases, levels, costs) -> None:
    metrics = item["metrics"]
    details = item["details"]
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
    if cases[0].failure is None and cases[0].kind == "placement":
        for loss in ("lost_capacity", "lost_path"):
            metrics[f"healthy.{loss}"] = _exact(
                _total(getattr(cases[0], loss)), cases[0].rate_unit
            )
    if view["name"] is None:
        return
    metrics["BAC"] = view["area"]
    for entry in view["bandwidth_shares"]:
        metrics[f"BW@{entry['probability'] * 100:g}"] = entry["share"]
    if view["area"] and levels:
        curve, *_ = _placement_availability(cases, curve=True)
        assert curve is not None
        for level in levels:
            metrics[f"BW@{level * 100:g}"] = json_value(curve._bw_at(level))
    total = weighted = Fraction(0)
    for case in cases:
        if not case.weight:
            continue
        key = _case_key(case)
        data = {"weight": _exact(Fraction(case.weight), case.weight_kind)}
        if case.failure is None:
            data.update(_delivery(case))
            weighted += _amount(data["delivered"]) * case.weight
            total += case.weight
        else:
            data["failure"] = case.failure.message
        if key in item["cases"]:
            raise ValueError(f"Ambiguous failure cases in {case.question!r}: {key}")
        item["cases"][key] = data
    if total and view["complete"]:
        metrics["mean.delivered"] = _exact(weighted / total, cases[0].rate_unit)


def _matrix(case: Case) -> dict:
    """Compare effective rates and flow endpoints even after row renumbering."""
    from netlab_model import DemandFlow, DemandSplit

    from ._bottleneck import _demands

    addresses = case.model.nodes.addresses

    def split(tree):
        if isinstance(tree, DemandFlow):
            return [
                [addresses[row] for row in side]
                for side in (tree.sources, tree.targets)
            ]
        if isinstance(tree, DemandSplit):
            return {"split": [split(child) for child in tree.children]}
        return {"unplaced": str(tree.reason)}

    demands = _demands(case)
    return dict(
        sha256=_digest([(str(item.rate), split(item.tree)) for item in demands]),
        total=_exact(sum((d.rate for d in demands), Fraction()), case.rate_unit),
    )


def _declaration(document: Object, address: str) -> Object:
    node = document
    for part in address.strip("/").split("/"):
        node = node.get("questions", {}).get(part, {})
    return node


def answers(
    run: Run, summary: Object, document: Object, levels, costs
) -> dict[tuple, Object]:
    """Keep scalar readings, identity and basis. Release model and cases in the reader."""
    result = {}
    for question in summary["questions"]:
        _question(result, run, question, document, levels, costs)
    return result


def _question(
    result: dict[tuple, Object],
    run: Run,
    question: Object,
    document: Object,
    levels,
    costs,
) -> None:
    name, kind = question["name"], question["type"]
    outcome = run[name]
    declaration = _declaration(document, name)
    goal = {
        k: v
        for k, v in declaration.items()
        if k not in ("seed", "iterations", "failures")
    }
    base = dict(status=question["status"], reason=question["reason"])

    def add(study=None, state=None, **details):
        key = (name, kind, study, _key(state or []))
        if key in result:
            raise ValueError(f"Ambiguous study for {name!r}: {study}")
        laws = document.get("failures", {})
        if study in laws:
            laws = laws[study]
        if study and laws:
            details["failure_law"] = laws
        entry = {
            "details": {**base, **details},
            "metrics": {},
            "cases": {},
            "goal": goal,
            "law": [
                declaration.get("failures"),
                laws if study or declaration.get("failures") else None,
            ],
            "units": outcome.rate_unit,
        }
        result[key] = entry
        return entry

    if base["status"] != "answered":
        add()
        return
    if kind == "loss_over_time":
        for timed in outcome.time_studies:
            runs = [r for r in timed.runs if r.weight]
            entry = add(
                timed.name,
                timed.task,
                seed=timed.seed,
                draws=timed.iterations,
                horizon=json_value(runs[0].horizon) if runs else None,
                complete=bool(runs) and all(r.complete for r in runs),
            )
            entry["metrics"] = {
                "worst.loss": json_value(timed.worst_loss),
                "mean.loss": json_value(timed.weighted_loss),
                "largest.convergence": json_value(timed.largest_convergence),
            }
            if not entry["details"]["complete"]:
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
            _placement(item, view, cases, levels, costs)
        elif kind == "max_scale":
            worst = view["worst"] or {}
            details.update(
                fit=view["fit"],
                stop_reason=worst.get("stop_reason"),
                demand_matrix=_matrix(cases[0]),
                bound=worst.get("bound"),
            )
            item["metrics"]["scale"] = worst.get("factor")
        elif kind == "max_flow":
            for case in cases:
                data = case_view(outcome, offsets[id(case)])
                key = _case_key(case)
                if key in item["cases"]:
                    raise ValueError(f"Ambiguous flow case in {name!r}: {key}")
                flows = {}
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


def _incompatible(a: Object, b: Object) -> str | None:
    left, right = a["details"], b["details"]
    if left.get("status") != "answered" or right.get("status") != "answered":
        return "missing or unanswered question"
    if a["units"] != b["units"]:
        return "different rate units"
    if left.get("horizon") != right.get("horizon"):
        return "different time windows"
    if a["law"] != b["law"]:
        return "different failure laws"
    if a["goal"] != b["goal"]:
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
    left: Object, right: Object, reason: str | None, incomplete: bool = False
) -> Object:
    result = {}
    for name in dict.fromkeys((*left, *right)):
        if name == "failure":
            continue
        why = reason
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
        item = reading(left.get(name), right.get(name), why)
        if basis:
            item["basis"] = basis
        result[name] = item
    return result


def compare_answers(
    before: Object, after: Object, network_changed: bool
) -> list[Object]:
    output = []
    left, right = before["answers"], after["answers"]
    empty = dict(details={"status": "missing"}, metrics={}, cases={})
    for key in dict.fromkeys((*left, *right)):
        question, kind, study, state = key
        a, b = left.get(key, empty), right.get(key, empty)
        first, second = a["details"], b["details"]
        reason = _incompatible(a, b)
        if before["versions"] != after["versions"]:
            reason = reason or "different metric versions"
        warnings = []
        if study and network_changed and not reason:
            warnings.append(
                "Failure candidates or weights may have changed. Equal seeds do not guarantee equal failures."
            )
        if first.get("draws") or second.get("draws"):
            warnings.append(
                "Sampling noise is possible. Check equal demand and law with independent repeats."
            )
        metrics = _metrics(
            a["metrics"],
            b["metrics"],
            reason,
            first.get("complete") is False or second.get("complete") is False,
        )
        cases = []
        for identity in dict.fromkeys((*a["cases"], *b["cases"])):
            x, y = a["cases"].get(identity, {}), b["cases"].get(identity, {})
            cases.append(
                dict(
                    causes=json.loads(identity),
                    before_failure=x.get("failure"),
                    after_failure=y.get("failure"),
                    metrics=_metrics(x, y, reason),
                )
            )
        output.append(
            dict(
                question=question,
                type=kind,
                study=study,
                state=json.loads(state),
                before=first,
                after=second,
                reason=reason,
                metrics=metrics,
                cases=cases,
                warnings=warnings,
            )
        )
    return output
