"""Equipment parts with the same exact totals and units as the priced record."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from fractions import Fraction
from typing import TYPE_CHECKING

from ._screen_data import Object, Reading

if TYPE_CHECKING:
    from ._screen_study import ScreenStudy
    from .results import Run


def summarize_cost(run: Run) -> Object | None:
    totals = (run.provenance or {}).get("equipment_totals")
    if run.model is None or totals is None:
        return None
    from netlab_model import model_cost

    from .run_record import priced_totals

    priced = model_cost(run.model)
    if priced_totals(totals) != {"capex": priced.capex, "power": priced.power}:
        raise ValueError(
            f"Equipment parts disagree with the priced record for {run.row!r}"
        )
    labels = {
        "platforms": "Router platforms",
        "optics": "Optics",
        "physical": "Physical",
    }
    return {
        "totals": {"capex": Fraction(priced.capex), "power": Fraction(priced.power)},
        "parts": [
            {
                "item": [part.kind, part.address],
                "label": labels[part.kind]
                if part.address is None
                else f"{labels[part.kind]} · {part.address}",
                "capex": Fraction(part.capex),
                "power": Fraction(part.power),
            }
            for part in priced.parts
        ],
    }


def _cost_runs(study: ScreenStudy, selection: Object) -> Iterator[Object]:
    axis = study.axis(selection.get("axis"))
    rows = {
        row.row: (row, variant, seed)
        for row, variant, seed, _ in study.select(selection, axis)
    }
    question = study.report.get("placement") or selection.get("question")
    default = (
        "healthy_delivery"
        if "cost_power" in study.report.get("metrics", ())
        else "total"
    )
    normal = selection.get("cost_normalization", default)
    if normal not in {"total", "healthy_delivery"}:
        raise ValueError("Choose total or healthy delivery normalization")
    for row, variant, seed in rows.values():
        if row.cost is None:
            continue
        divisor = Reading(Fraction(1))
        if normal == "healthy_delivery":
            divisor = next(
                (
                    reading
                    for observed in row.observations
                    if observed.healthy
                    and observed.ref.question == question
                    and (
                        "state" not in selection or observed.state == selection["state"]
                    )
                    and (reading := observed.readings.get("delivered_rate")) is not None
                ),
                Reading(None),
            )
        unit = divisor.unit if isinstance(divisor.unit, str) else None

        def amount(
            value: Fraction,
            key: str,
            divisor: Reading = divisor,
            unit: str | None = unit,
        ) -> Reading:
            name = None if key == "capex" else "W"
            if not divisor.value:
                return Reading(None, reason="healthy-delivery-unavailable")
            return Reading(
                value / divisor.value, (name or "cost", unit) if unit else name
            )

        yield dict(
            id=row.row,
            row=row.row,
            variant=variant,
            seed=seed,
            parts=[
                {
                    **part,
                    **{key: amount(part[key], key) for key in ("capex", "power")},
                }
                for part in row.cost["parts"]
            ],
            totals={
                key: amount(value, key) for key, value in row.cost["totals"].items()
            },
            table_query={
                "table": "cost",
                "snapshot": study.snapshot,
                "selection": selection,
                "filters": [{"key": "row", "op": "eq", "value": row.row}],
            },
        )


def cost_rows(study: ScreenStudy, selection: Object) -> Iterator[Object]:
    from ._screen_study import _key

    for run in _cost_runs(study, selection):
        for part in run["parts"]:
            yield {
                "id": _key([run["id"], part["item"]]),
                **{key: run[key] for key in ("row", "variant", "seed")},
                **part,
            }


def cost_view(study: ScreenStudy, selection: Object) -> Object:
    from ._screen_study import _key

    metric = selection.get("cost_metric", "capex")
    if metric not in {"capex", "power"}:
        raise ValueError("Choose cost or power")
    runs = list(_cost_runs(study, selection))
    variants: dict[str, list[Object]] = defaultdict(list)
    for run in runs:
        if run["totals"][metric].value is not None:
            variants[_key(run["variant"])].append(run)
    middle = []
    for group in variants.values():
        if len({run["totals"][metric].unit for run in group}) != 1:
            continue
        group.sort(key=lambda run: run["totals"][metric].value)
        lower, upper = group[(len(group) - 1) // 2], group[len(group) // 2]
        low, high = lower["totals"][metric], upper["totals"][metric]
        middle.append(
            dict(
                variant=lower["variant"],
                total=Reading((low.value + high.value) / 2, low.unit).view(),
                bounds=[
                    {"seed": run["seed"], "table_query": run["table_query"]}
                    for run in ((lower,) if lower is upper else (lower, upper))
                ],
            )
        )
    return dict(
        status="ready" if variants else "unavailable",
        **({} if variants else {"reason": "equipment-prices-unavailable"}),
        metric=metric,
        runs=[
            dict(
                variant=run["variant"],
                seed=run["seed"],
                total=run["totals"][metric].view(),
                parts=[
                    dict(
                        key=part["item"], label=part["label"], value=part[metric].view()
                    )
                    for part in run["parts"]
                ],
                table_query=run["table_query"],
            )
            for run in runs
        ],
        variants=middle,
    )
