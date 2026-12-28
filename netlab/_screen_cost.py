"""The cost and power of each kind of equipment, which add up to the record's totals."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import replace
from fractions import Fraction
from typing import TYPE_CHECKING, cast

from ._screen_data import Object, Reading, _reading_reason, runs_view
from .metrics.distributions import common_points

if TYPE_CHECKING:
    from netlab_model import CostPart, Model, NumericColumn, ReferenceColumn

    from ._screen_study import ScreenStudy, StudyPoints
    from .results import Run


def _unit_prices(model: Model) -> dict[str, list[Fraction]]:
    """The cost and the power of one piece of each component, with the parts inside it."""
    from netlab_model import State, model_number

    table = model.components
    prices = []
    for key in ("capex", "power"):
        column = cast("NumericColumn | None", table.get_column(key))
        prices.append(
            [
                Fraction(model_number(column.value_at(row)))
                if column is not None and column.state[row] == State.STATED
                else Fraction()
                for row in range(len(table))
            ]
        )
    # A component comes after the one that holds it.
    holders = cast("ReferenceColumn", table.column("holder")).targets
    for row in reversed(range(len(table))):
        if (holder := int(holders[row])) >= 0:
            for values in prices:
                values[holder] += values[row]
    return {
        name: [values[row] for values in prices]
        for row, name in enumerate(table.addresses)
    }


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
    unit = _unit_prices(run.model)

    def shares(part: CostPart) -> Object:
        """Each component of a part with its own price. Together they are the part."""
        counts = inventory[part.kind, part.address]
        whole = [Fraction(part.capex), Fraction(part.power)]
        # A cable can cost by its length, and it is one component.
        own = (
            {name: whole for name in counts}
            if part.kind == "physical"
            else {
                name: [count * price for price in unit[name]]
                for name, count in counts.items()
            }
        )
        if [sum(each) for each in zip(*own.values(), strict=True)] != whole:
            raise ValueError(
                f"Component prices disagree with the priced record for {run.row!r}"
            )
        return {
            name: {"count": count, "capex": own[name][0], "power": own[name][1]}
            for name, count in counts.items()
        }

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
                "components": shares(part),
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
            for name, own in part.get("components", {}).items():
                kept = grouped[key]["components"][name]
                for field in own:
                    kept[field] += own[field]
        else:
            grouped[key] = {
                **part,
                "item": list(key),
                "label": label,
                "components": {
                    name: dict(own) for name, own in part.get("components", {}).items()
                },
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
            if divisor.value is None:
                return Reading(None, reason="healthy-delivery-unavailable")
            if divisor.value == 0:
                return Reading(None, reason="zero-healthy-delivery")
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
                    "components": {
                        name: {
                            "count": own["count"],
                            **{
                                key: amount(own[key], key) for key in ("capex", "power")
                            },
                        }
                        for name, own in part.get("components", {}).items()
                    },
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
    counts = {name: own["count"] for name, own in part["components"].items()}
    return {
        "count": Reading(sum(counts.values(), Fraction()) if counts else None).view(),
        "components": [
            {"name": name, "count": Reading(count).view()}
            for name, count in sorted(counts.items())
        ],
    }


def _component_rows(parts: Iterable[Object], metric: str) -> list[Object]:
    """Each component of the platforms, of the optics of one kind of link and so on."""
    default_unit = "model currency" if metric == "capex" else "W"
    found: dict[tuple[str, str, str], Object] = {}
    for part in parts:
        kind, link_kind = part["item"][0], part.get("link_kind")
        for name, own in part["components"].items():
            key = kind, link_kind or "", name
            value = own[metric]
            if value.unit is None:
                value = replace(value, unit=default_unit)
            if (row := found.get(key)) is None:
                found[key] = {
                    "name": name,
                    "kind": kind,
                    "link_kind": link_kind,
                    "count": Reading(own["count"]),
                    "value": value,
                }
                continue
            row["count"] = Reading(row["count"].value + own["count"])
            if value.value is not None:
                row["value"] = Reading(row["value"].value + value.value, value.unit)
    return [
        found[key]
        for key in sorted(found, key=lambda key: (key[2].casefold(), key[0], key[1]))
    ]


def equipment_rows(study: ScreenStudy, selection: Object) -> list[Object]:
    from ._screen_study import _key

    metric = selection.get("cost_metric", "capex")
    if metric not in {"capex", "power"}:
        raise ValueError("Choose cost or power")
    return [
        {
            **item,
            "id": _key([run["row"], item["kind"], item["link_kind"], item["name"]]),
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
        **({} if variants else _reading_reason("equipment-prices-unavailable")),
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
