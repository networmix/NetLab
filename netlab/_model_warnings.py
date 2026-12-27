"""Diagnostics for TopoGen's platform capacity convention."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from fractions import Fraction
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from netlab_model import Model, QuantityWarning


def platform_warnings(model: Model) -> Iterator[QuantityWarning]:
    from netlab_model import (
        QuantityWarning,
        installed_equipment,
        model_number,
        resolved_network,
    )

    capacities = model.components.column("attrs.capacity")
    limits = {}
    for component in range(len(model.components)):
        value = model.components.value("attrs.capacity", component)
        if (
            isinstance(value, (int, float, Fraction))
            and not isinstance(value, bool)
            and value >= 0
        ):
            limits[component] = model_number(value)
    if not limits:
        return
    platforms = {
        use.node: (use.component, limits[use.component] * use.count)
        for use in installed_equipment(model)
        if use.link is None and use.component in limits and use.count > 0
    }
    if not platforms:
        return
    network = resolved_network(model)
    wires: dict[int, Fraction] = defaultdict(Fraction)
    for row, (left, right) in enumerate(zip(network.a, network.b, strict=True)):
        amount = max(
            network.capacity.from_a.value_at(row), network.capacity.from_b.value_at(row)
        )
        for end in {int(left), int(right)} & platforms.keys():
            wires[end] += model_number(amount)
    for node, (component, limit) in platforms.items():
        if wires[node] > limit:
            yield QuantityWarning(
                "platform-too-small",
                model.place(int(capacities.place[component])),
                model.nodes.addresses[node],
                wires[node],
                limit,
                network.units.rate,
            )
