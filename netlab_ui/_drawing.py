"""The network of a draft, with the parts of the model that an editor names."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from netlab_model import Model, Table

# The times that a simulation reads. An editor changes a stated value in its place.
_NODE_TIMES = ("detection_time", "fib_update_time", "local_repair", "switchover")
_DOMAIN_TIMES = (
    "spf_delay",
    "decision_delay",
    "controller_period",
    "controller_delay",
)


def _value(table: Table, field: str, row: int) -> bool | str | float | None:
    found = table.effective_at(field, row)
    if found is None:
        return None
    value: Any = found[0]
    return value if isinstance(value, (bool, str)) else float(value)


def _stated(model: Model, table: Table, rows: Sequence[int], field: str) -> dict:
    """List the values of a field with their places, the most common value first."""
    found: dict = {}
    without = []
    for row in rows:
        entry = table.effective_at(field, row)
        if entry is None:
            without.append(table.addresses[row])
            continue
        group = found.setdefault(
            entry[1], {"value": _value(table, field, row), "count": 0}
        )
        group["count"] += 1
    for marks, group in found.items():
        group["places"] = [
            {
                "source": place.source,
                "key_path": [
                    key if isinstance(key, str) else {"position": key.position}
                    for key in place.key_path
                ],
            }
            for place in map(model.place, marks)
        ]
    stated = sorted(found.values(), key=lambda group: -group["count"])
    return {"stated": stated, "without": without if stated else []}


def drawing(model: Model) -> dict:
    """Describe a model for drawing and for the forms that change it."""
    from netlab.views import questions_view, topology_view

    view = topology_view(model)
    domains = model.domains
    rows = {name: row for row, name in enumerate(domains.addresses)}
    for domain in view["domains"]:
        row = rows[domain["address"]]
        for field in ("routing", "igp", "admission"):
            domain[field] = _value(domains, f"forwarding.{field}", row)
        domain.update({field: _value(domains, field, row) for field in _DOMAIN_TIMES})
    stones = {name: row for row, name in enumerate(model.physical.addresses)}
    for item in view["physical"]:
        row = stones[item["address"]]
        item["kind"] = _value(model.physical, "attrs.kind", row)
        item["name"] = _value(model.physical, "attrs.name", row)
    nodes = {name: row for row, name in enumerate(model.nodes.addresses)}
    leaves = [nodes[node["address"]] for node in view["nodes"] if node["is_leaf"]]
    return {
        **view,
        "source": model.sources[0].name if model.sources else None,
        "failures": list(model.failures.addresses),
        "questions": questions_view(model),
        "times": {
            **{one: _stated(model, model.nodes, leaves, one) for one in _NODE_TIMES},
            **{
                one: _stated(model, domains, range(len(domains)), one)
                for one in _DOMAIN_TIMES
            },
        },
    }
