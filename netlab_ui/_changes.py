"""What a draft changes in the model of its saved file."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from numbers import Real
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from netlab_model import Model

MAX_CHANGES = 200


def _plain(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, Real):
        return float(value)
    if isinstance(value, Mapping):
        return {str(key): _plain(one) for key, one in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_plain(one) for one in value]
    return str(value)


def model_changes(
    before: Model, after: Model, *, omit_additions: frozenset[str] = frozenset()
) -> dict:
    """List the first changes between two models, with the number of all of them."""
    from netlab_model import changes, model_document

    found = tuple(
        one
        for one in changes(before, after)
        if one.status != "added" or one.kind not in omit_additions
    )
    added_demands = {}
    if any(
        one.kind == "demands" and one.status == "added" for one in found[:MAX_CHANGES]
    ):
        added_demands = model_document(after).get("demands", {})
    return {
        "total": len(found),
        "counts": dict(sorted(Counter(one.kind for one in found).items())),
        "changes": [
            {
                "kind": one.kind,
                "address": one.address,
                "status": one.status,
                "field": one.field,
                "before": _plain(one.before),
                "after": _plain(
                    _demand(added_demands, one.address)
                    if one.kind == "demands" and one.status == "added"
                    else one.after
                ),
            }
            for one in found[:MAX_CHANGES]
        ],
    }


def _demand(demands: Any, address: str) -> dict | None:
    for group in address.split("/")[:-1]:
        demands = demands.get(group, {}).get("demands", {})
    demand = demands.get(address.rsplit("/", 1)[-1])
    if not isinstance(demand, Mapping):
        return None
    return {
        field: demand[field]
        for field in ("source", "destination", "rate")
        if field in demand
    }


def study_changes(before: dict | None, after: dict | None) -> dict | None:
    """Compare the whole batch defined by the file using the evidence saved in the run."""
    from netlab.run_record import _same_typed

    if before is None and after is None:
        return None
    if before is None or after is None:
        return {"declaration": "removed" if after is None else "added"}

    old, new = before["settings"], after["settings"]
    settings = [
        {"field": key, "before": old.get(key), "after": new.get(key)}
        for key in sorted(old.keys() | new.keys())
        if key not in old or key not in new or not _same_typed(old[key], new[key])
    ]
    first, second = before.get("definition"), after.get("definition")
    result: dict[str, Any] = {"settings": settings} if settings else {}
    if first is None or second is None:
        return {**result, "definition_unavailable": True}
    if first["rows"] != second["rows"]:
        result["rows"] = {"before": first["rows"], "after": second["rows"]}
    for key in ("axes", "vars"):
        old, new = dict(first[key]), dict(second[key])
        names = [
            name
            for name in sorted(old.keys() | new.keys())
            if old.get(name) != new.get(name)
        ]
        if names:
            result[key] = names
    old_order, new_order = list(dict(first["axes"])), list(dict(second["axes"]))
    if set(old_order) == set(new_order) and old_order != new_order:
        result["axis_order"] = {"before": old_order, "after": new_order}
    return result or None
