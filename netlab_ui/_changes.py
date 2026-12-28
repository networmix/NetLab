"""What a draft changes in the model of its saved file."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from numbers import Real
from typing import TYPE_CHECKING, Any

from netlab_model import model_number

if TYPE_CHECKING:
    from netlab_model import Change, Model

MAX_CHANGES = 200
_GROUP_NAMES = 3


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
    before: Model,
    after: Model,
    *,
    omit_additions: frozenset[str] = frozenset(),
    group_fields: bool = False,
) -> dict:
    """List changes between models, optionally grouping equal field transitions."""
    from netlab_model import changes, model_document

    found = tuple(
        one
        for one in changes(before, after)
        if one.status != "added" or one.kind not in omit_additions
    )
    rows = _group_fields(found) if group_fields else [(one, 1, []) for one in found]
    rows = rows[:MAX_CHANGES]
    added_demands = {}
    if any(one.kind == "demands" and one.status == "added" for one, _, _ in rows):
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
                **({"count": count, "addresses": addresses} if count > 1 else {}),
            }
            for one, count, addresses in rows
        ],
    }


def network_changes(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict:
    """Count the changes between the `network_facts` of two models by kind, field and status."""
    from netlab_model import changes

    # Equal rows are most of a network, and equal text means equal facts.
    own, other = before["facts"], after["facts"]
    same = {
        kind: {
            address
            for address, row in rows.items()
            if other.get(kind, {}).get(address) == row
        }
        for kind, rows in own.items()
    }
    found = changes(
        *(
            {
                kind: {
                    address: row
                    for address, row in rows.items()
                    if address not in same.get(kind, ())
                }
                for kind, rows in side.items()
            }
            for side in (own, other)
        )
    )
    # A changed link is also a changed member of the record that made it.
    members = {one.address for one in found if one.kind == "link_members"}
    names = {**before["links"], **after["links"]} if members else {}
    links = {
        (
            name if (name := names.get(one.address)) in members else one.address,
            one.status,
            one.field,
        )
        for one in found
        if one.kind == "links"
    }
    found = tuple(
        one
        for one in found
        if one.kind != "link_members"
        or (one.address, one.status, one.field) not in links
    )
    counts: Counter[tuple[str, str, str]] = Counter()
    for one in found:
        if one.field == "attrs" and one.status == "changed":
            old, new = (
                side if isinstance(side, Mapping) else {}
                for side in (one.before, one.after)
            )
            for name in old.keys() | new.keys():
                if old.get(name) != new.get(name):
                    counts[one.kind, f"attrs.{name}", one.status] += 1
        else:
            counts[one.kind, one.field or "", one.status] += 1
    return {
        "total": len(found),
        "fields": [
            {"kind": kind, "field": name, "status": status, "count": count}
            for (kind, name, status), count in sorted(counts.items())
        ],
    }


def _value_key(value: Any) -> object:
    if isinstance(value, Mapping):
        return frozenset(
            (_value_key(key), _value_key(item)) for key, item in value.items()
        )
    if isinstance(value, (tuple, list)):
        return tuple(_value_key(item) for item in value)
    return (
        type(value) is bool,
        model_number(value) if isinstance(value, float) else value,
    )


def _group_fields(found: tuple[Change, ...]) -> list[tuple[Change, int, list[str]]]:
    groups: dict[tuple[object, ...], tuple[Change, int, list[str]]] = {}
    for one in found:
        if one.status == "changed" and one.field is not None:
            key = (
                one.kind,
                one.field,
                _value_key(one.before),
                _value_key(one.after),
            )
        else:
            key = (one.kind, one.address, one.status)
        first, count, addresses = groups.get(key, (one, 0, []))
        if len(addresses) < _GROUP_NAMES:
            addresses.append(one.address)
        groups[key] = (first, count + 1, addresses)
    return list(groups.values())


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
