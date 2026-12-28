"""Equipment facts for the model editor."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from fractions import Fraction
from json import dumps
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from netlab_model import Model, ReferenceColumn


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
