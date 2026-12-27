"""What a draft changes in the model of its saved file."""

from __future__ import annotations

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
    from netlab_model import changes

    found = tuple(
        one
        for one in changes(before, after)
        if one.status != "added" or one.kind not in omit_additions
    )
    return {
        "total": len(found),
        "changes": [
            {
                "kind": one.kind,
                "address": one.address,
                "status": one.status,
                "field": one.field,
                "before": _plain(one.before),
                "after": _plain(one.after),
            }
            for one in found[:MAX_CHANGES]
        ],
    }
