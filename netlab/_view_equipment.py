"""Equipment facts and suggestions for the model editor."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from fractions import Fraction
from json import dumps
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from netlab_model import Model, ReferenceColumn, Table


def _literal(value: object) -> str:
    """Write a resolved component value as an inline YAML value."""
    from netlab_model import number_text

    if isinstance(value, Mapping):
        fields = cast(Mapping[str, object], value)
        return (
            "{"
            + ", ".join(
                f"{dumps(name)}: {_literal(item)}" for name, item in fields.items()
            )
            + "}"
        )
    if isinstance(value, (list, tuple)):
        return (
            "["
            + ", ".join(_literal(item) for item in cast(Sequence[object], value))
            + "]"
        )
    if isinstance(value, (int, float, Fraction)) and not isinstance(value, bool):
        return number_text(value)
    return dumps(value)


def fabric_optics_view(model: Model) -> dict:
    """Describe installed optics on fabric links by their directed pair of roles."""
    from netlab_model import installed_equipment

    fabric = model.links.effective("attrs.kind")
    if fabric is None:
        return {"pairs": {}, "components": {}}
    rows = {
        row
        for row, kind in enumerate(fabric.value.decode(range(len(model.links))))
        if kind == "fabric"
    }
    if not rows:
        return {"pairs": {}, "components": {}}
    a = cast("ReferenceColumn", model.links.column("end_a")).targets
    b = cast("ReferenceColumn", model.links.column("end_b")).targets
    pairs: dict[str, set[str]] = defaultdict(set)
    parts = model.components
    components: dict[str, dict[str, str]] = {}
    for use in installed_equipment(model):
        if use.link is None or use.link not in rows:
            continue
        other = int(b[use.link]) if use.node == int(a[use.link]) else int(a[use.link])
        here, there = (
            model.nodes.value("attrs.role", row) for row in (use.node, other)
        )
        if not isinstance(here, str) or not isinstance(there, str):
            continue
        name = parts.addresses[use.component]
        pairs[f"{here}->{there}"].add(name)
        if name in components:
            continue
        values = {
            field: value
            for field in ("capex", "power", "power_max", "attrs")
            if (value := parts.value(field, use.component)) is not None
        }
        components[name] = {
            **{
                field: _literal(values[field])
                for field in ("capex", "power")
                if field in values
            },
            "definition": _literal(values),
        }
    return {
        "pairs": {pair: sorted(names) for pair, names in pairs.items()},
        "components": components,
    }


def _number(table: Table, name: str, row: int) -> int | Fraction | None:
    from netlab_model import model_number

    value = table.value(name, row)
    if isinstance(value, (int, float, Fraction)) and not isinstance(value, bool):
        return model_number(value)
    return None


def platform_advice_view(model: Model) -> list[dict]:
    """List price and role suggestions for installed router platforms."""
    from netlab_model import (
        installed_equipment,
        model_number,
        number_text,
        resolved_network,
    )

    from .results import _issue_place

    parts = model.components
    choices = {
        row: (capacity, sockets, price)
        for row in range(len(parts))
        if (capacity := _number(parts, "attrs.capacity", row)) is not None
        and capacity > 0
        if (sockets := _number(parts, "attrs.ports", row)) is None or sockets > 1
        if (price := _number(parts, "capex", row)) is not None and price > 0
    }
    if not choices and "SpineRouter" not in parts.addresses:
        return []
    uses = installed_equipment(model)
    platforms = {use.node: use for use in uses if use.link is None and use.count > 0}
    if not platforms:
        return []
    ports: dict[int, Fraction] = defaultdict(Fraction)
    for use in uses:
        if use.link is not None:
            ports[use.node] += use.count * (
                _number(parts, "attrs.ports", use.component) or 1
            )
    network = resolved_network(model)
    loads: dict[int, Fraction] = defaultdict(Fraction)
    for row, (left, right) in enumerate(zip(network.a, network.b, strict=True)):
        capacity = max(
            network.capacity.from_a.value_at(row), network.capacity.from_b.value_at(row)
        )
        for end in {int(left), int(right)} & platforms.keys():
            loads[end] += model_number(capacity)
    groups: dict[tuple[str, int], list[int]] = defaultdict(list)
    for node, use in platforms.items():
        role = model.nodes.value("attrs.role", node)
        if isinstance(role, str):
            groups[role, use.component].append(node)
    found = []
    for (role, component), members in groups.items():
        name = parts.addresses[component]
        load = max(loads[node] / platforms[node].count for node in members)
        sockets = max(ports[node] / platforms[node].count for node in members)
        capacity = _number(parts, "attrs.capacity", component)
        price = _number(parts, "capex", component)
        if capacity is not None and load > capacity:
            continue  # The capacity warning already says what is wrong.
        fits = [
            row
            for row, (rate, count, _) in choices.items()
            if row != component and rate >= load and (count is None or count >= sockets)
        ]
        cheaper = min(fits, key=lambda row: choices[row][2], default=None)
        if (
            cheaper is not None
            and price is not None
            and price >= 3 * choices[cheaper][2]
        ):
            code = "platform-price"
            ratio = number_text(Fraction(price) / choices[cheaper][2])
            message = f"{name} costs {ratio} times as much as {parts.addresses[cheaper]}, which fits role {role}."
        elif (
            role == "spine"
            and name != "SpineRouter"
            and "SpineRouter" in parts.addresses
        ):
            code = "platform-name"
            message = f"Role spine uses {name}. Equipment also has SpineRouter."
        else:
            continue
        hardware = model.nodes.effective_at("hardware", members[0])
        place = (
            _issue_place(model.place(hardware[1][0]), code)
            if hardware and hardware[1]
            else None
        )
        found.append({"code": code, "message": message, "place": place})
    return found
