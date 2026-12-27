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
    omit_kinds: frozenset[str] = frozenset(),
    count_fields: bool = False,
    merge_link_members: bool = False,
) -> dict:
    """List changes between models, optionally grouping equal field transitions."""
    from netlab_model import changes, model_document

    found = tuple(
        one
        for one in changes(before, after)
        if one.kind not in omit_kinds
        and (one.status != "added" or one.kind not in omit_additions)
    )
    if merge_link_members:
        members = {one.address for one in found if one.kind == "link_members"}
        aliases = {
            model.links.identity(row): name
            for model in (before, after)
            if members
            for row, name in enumerate(model.links.addresses)
            if name in members
        }
        links = {
            (aliases.get(one.address, one.address), one.status, one.field)
            for one in found
            if one.kind == "links"
        }
        found = tuple(
            one
            for one in found
            if one.kind != "link_members"
            or (one.address, one.status, one.field) not in links
        )
    rows = _group_fields(found) if group_fields else [(one, 1, []) for one in found]
    if count_fields:
        counts: Counter[tuple[str, str, str]] = Counter()
        for item, count, _ in rows:
            if item.field == "attrs" and item.status == "changed":
                before_attrs = item.before if isinstance(item.before, Mapping) else {}
                after_attrs = item.after if isinstance(item.after, Mapping) else {}
                for name in before_attrs.keys() | after_attrs.keys():
                    if _value_key(before_attrs.get(name)) != _value_key(
                        after_attrs.get(name)
                    ):
                        counts[item.kind, f"attrs.{name}", item.status] += count
            else:
                counts[item.kind, item.field or "", item.status] += count
        return {
            "total": len(found),
            "fields": [
                {"kind": kind, "field": name, "status": status, "count": count}
                for (kind, name, status), count in sorted(counts.items())
            ],
        }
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
