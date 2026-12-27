"""The cost and power of each kind of equipment, which add up to the record's totals."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Iterator
from fractions import Fraction
from typing import TYPE_CHECKING

from ._screen_data import Object, Reading, runs_view
from .metrics.distributions import common_points

if TYPE_CHECKING:
    from ._screen_study import ScreenStudy, StudyPoints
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
    links = run.model.links
    kinds = defaultdict(set)
    declared = links.effective("attrs.kind").value.decode(range(len(links)))
    for address, kind in zip(links.addresses, declared, strict=True):
        kinds[address].add(kind if isinstance(kind, str) and kind else None)
    by_address = {
        address: next(iter(values))
        for address, values in kinds.items()
        if len(values) == 1
    }
    inventory: dict[tuple[str, str | None], dict[str, Fraction]] = defaultdict(
        lambda: defaultdict(Fraction)
    )
    components = run.model.components.addresses
    for use in priced.installed:
        key = (
            ("platforms", None)
            if use.link is None
            else ("optics", links.addresses[use.link])
        )
        inventory[key][components[use.component]] += Fraction(use.count)
    for use in priced.physical:
        key = "physical", run.model.physical.addresses[use.element]
        inventory[key][components[use.component]] += 1
    return {
        "totals": {"capex": Fraction(priced.capex), "power": Fraction(priced.power)},
        "parts": [
            {
                "item": [part.kind, part.address],
                "label": labels[part.kind]
                if part.address is None
                else f"{labels[part.kind]} · {part.address}",
                "link_kind": by_address.get(part.address)
                if part.kind == "optics"
                else None,
                "capex": Fraction(part.capex),
                "power": Fraction(part.power),
                "components": dict(inventory[part.kind, part.address]),
            }
            for part in priced.parts
        ],
    }


def _coalesce_optics(parts: list[Object], *, inventory: bool) -> list[Object]:
    grouped = {}
    for part in parts:
        kind = part.get("link_kind")
        item = part["item"]
        roster = tuple(sorted(part.get("components", {}))) if inventory else ()
        if kind is not None:
            key = (
                ("optics", "kind", kind, roster) if roster else ("optics", "kind", kind)
            )
            label = f"Optics · {kind}"
            if len(roster) > 1:
                label += f" · {', '.join(roster)}"
        elif roster and item[0] in {"optics", "physical"}:
            key = item[0], "components", roster
            label = f"{item[0].capitalize()} · {', '.join(roster)}"
        else:
            key, label = tuple(item), part["label"]
        if key in grouped:
            for metric in ("capex", "power"):
                grouped[key][metric] += part[metric]
            for name, count in part.get("components", {}).items():
                grouped[key]["components"][name] += count
        else:
            grouped[key] = {
                **part,
                "item": list(key),
                "label": label,
                "components": dict(part.get("components", {})),
            }
    return list(grouped.values())


def _cost_runs(
    study: ScreenStudy,
    selection: Object,
    *,
    group_optics: bool = False,
    inventory: bool = False,
) -> Iterator[Object]:
    from ._screen_study import only_variant

    axis = study.axis(selection.get("axis"))
    rows = {
        row.row: (row, variant, seed)
        for row, variant, seed, _ in study.select(
            selection, axis, baseline=group_optics
        )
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
                        "study" not in selection or observed.study == selection["study"]
                    )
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
                value / divisor.value, f"{name or 'cost'} per {unit}" if unit else name
            )

        parts = row.cost["parts"]
        if group_optics:
            parts = _coalesce_optics(parts, inventory=inventory)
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
                for part in parts
            ],
            totals={
                key: amount(value, key) for key, value in row.cost["totals"].items()
            },
            table_query={
                "table": "cost",
                "snapshot": study.snapshot,
                "selection": {**only_variant(selection, variant), "coordinates": {}}
                if group_optics and study.is_baseline(variant)
                else selection,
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
                **{key: value for key, value in part.items() if key != "components"},
            }


def _inventory(part: Object) -> Object:
    counts = part["components"]
    return {
        "count": Reading(sum(counts.values(), Fraction()) if counts else None).view(),
        "components": [
            {"name": name, "count": Reading(count).view()}
            for name, count in sorted(counts.items())
        ],
    }


def _component_rows(parts: Iterable[Object], metric: str) -> list[Object]:
    counts: dict[str, Fraction] = defaultdict(Fraction)
    prices: dict[str, Fraction] = defaultdict(Fraction)
    shared = set()
    kinds: dict[str, set[str]] = defaultdict(set)
    unit = None
    for part in parts:
        value = part[metric]
        unit = value.unit
        components = part["components"]
        for name, count in components.items():
            counts[name] += count
            kinds[name].add(part["item"][0])
            if len(components) == 1 and value.value is not None:
                prices[name] += value.value
            else:
                shared.add(name)
    return [
        {
            "name": name,
            "kind": next(iter(kinds[name])) if len(kinds[name]) == 1 else None,
            "count": Reading(counts[name]),
            "value": Reading(None, reason="shared-component-price")
            if name in shared
            else Reading(prices[name], unit),
        }
        for name in sorted(counts, key=str.casefold)
    ]


def equipment_rows(study: ScreenStudy, selection: Object) -> list[Object]:
    from ._screen_study import _key

    metric = selection.get("cost_metric", "capex")
    if metric not in {"capex", "power"}:
        raise ValueError("Choose cost or power")
    return [
        {
            **item,
            "id": _key([run["row"], item["name"]]),
            "row": run["row"],
            "variant": run["variant"],
        }
        for run in _cost_runs(study, selection, group_optics=True, inventory=True)
        for item in _component_rows(run["parts"], metric)
    ]


def cost_view(
    study: ScreenStudy,
    selection: Object,
    points: StudyPoints,
    *,
    inventory: bool = False,
    totals_only: bool = False,
) -> Object:
    from ._screen_study import _key

    metric = selection.get("cost_metric", "capex")
    if metric not in {"capex", "power"}:
        raise ValueError("Choose cost or power")
    runs = list(_cost_runs(study, selection, group_optics=True, inventory=inventory))
    planned = study.planned_runs(selection, study.axis(selection.get("axis")))
    variants: dict[str, list[Object]] = defaultdict(list)
    for run in runs:
        if run["totals"][metric].value is not None:
            variants[_key(run["variant"])].append(run)
    shared = common_points(
        (points.keys[run["row"]] for run in group) for group in variants.values()
    )
    middle = []
    for group in variants.values():
        if len({run["totals"][metric].unit for run in group}) != 1:
            continue
        group = [run for run in group if points.keys[run["row"]] in shared]
        if not group:
            continue
        group.sort(key=lambda run: run["totals"][metric].value)
        lower, upper = group[(len(group) - 1) // 2], group[len(group) // 2]
        low, high = lower["totals"][metric], upper["totals"][metric]
        middle.append(
            dict(
                variant=lower["variant"],
                variant_key=_key(lower["variant"]),
                total=Reading((low.value + high.value) / 2, low.unit).view(),
                runs=runs_view(len(group), planned[_key(lower["variant"])]),
                bounds=[
                    {
                        "row": run["row"],
                        "point": points.labels[run["row"]],
                        "table_query": run["table_query"],
                    }
                    for run in ((lower,) if lower is upper else (lower, upper))
                ],
            )
        )
    return dict(
        status="ready" if variants else "unavailable",
        **({} if variants else {"reason": "equipment-prices-unavailable"}),
        metric=metric,
        **(
            {
                "normalization": selection.get(
                    "cost_normalization",
                    "healthy_delivery"
                    if "cost_power" in study.report.get("metrics", ())
                    else "total",
                )
            }
            if inventory
            else {}
        ),
        runs=[
            dict(
                row=run["row"],
                variant=run["variant"],
                point=points.labels[run["row"]],
                total=run["totals"][metric].view(),
                **(
                    {
                        "inventory": [
                            {
                                **item,
                                "count": item["count"].view(),
                                "value": item["value"].view(),
                            }
                            for item in _component_rows(run["parts"], metric)
                        ],
                    }
                    if inventory
                    else {}
                ),
                parts=[
                    dict(
                        key=part["item"],
                        label=part["label"],
                        value=part[metric].view(),
                        **(_inventory(part) if inventory else {}),
                    )
                    for part in run["parts"]
                ],
                table_query=run["table_query"],
            )
            for run in (() if totals_only else runs)
        ],
        common_points=len(shared),
        variants=middle,
    )
