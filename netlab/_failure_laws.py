"""Compare what Model draws the failures of two rows from.

``read_law`` lists the inputs of a failure study in the resolved model as plain JSON
data, and ``law_difference`` compares two such lists. The laws are the same only if
all inputs are. No two ways to write one law are matched with each other.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from hashlib import sha256
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from netlab_model import LinkTable, Model, Table

Object = dict[str, Any]

_KINDS = ("nodes", "links", "physical", "domains")
_SET = ("any", "probability", "match", "weight_by", "from", "effect")
# What a law has, in the order in which a difference is named.
_PARTS = {
    "elements": "different elements can fail",
    "record": "the failure records differ in their modes, selections or settings",
    "weights": "the elements have different weights",
    "groups": "the groups of the failed elements differ",
}


def _digest(value: Any) -> str:
    def plain(item: Any) -> Any:
        return dict(item) if isinstance(item, Mapping) else str(item)

    text = json.dumps(value, sort_keys=True, default=plain)
    return sha256(text.encode()).hexdigest()


def _value(table: Table, field: str, row: int) -> Any:
    fact = table.effective_at(field, row)
    return None if fact is None else fact[0]


def _element(model: Model, kind: str, row: int) -> str:
    """The address of an element. Parallel links share one, so a link has its ends."""
    table = model.tables()[kind]
    if kind == "links":
        return f"links {cast('LinkTable', table).identity(row)}"
    return f"{kind} {table.addresses[row]}"


def _groups(model: Model, picked: Iterable[tuple[str, int]], expand: bool) -> Object:
    """The direct members of each group that a failure can spread through.

    A failed domain fails its members and the domains inside it. If groups expand, a
    direct member fails the domains with a ``failure`` facet. A failed segment fails
    each chain that it is part of.
    """
    domains, physical = model.domains, model.physical
    members = {
        row: {
            (kind, int(member))
            for kind in _KINDS
            for member in domains.relation(kind).targets_at(row)
        }
        for row in range(len(domains))
    }
    inside = domains.relation("contains_domains")
    facets = {row: _value(domains, "failure", row) for row in members}
    seen, pending = set(picked), list(picked)
    while pending:
        item = pending.pop()
        found: set[tuple[str, int]] = set()
        if item[0] == "domains":
            found |= {("domains", int(row)) for row in inside.targets_at(item[1])}
            found |= members[item[1]]
        if expand:
            found |= {
                ("domains", row)
                for row, facet in facets.items()
                if facet is not None and item in members[row]
            }
        pending.extend(found - seen)
        seen |= found
    groups: Object = {
        _element(model, kind, row): [
            facets[row],
            sorted(_element(model, *item) for item in members[row]),
        ]
        for kind, row in seen
        if kind == "domains"
    }
    if any(kind == "physical" for kind, _ in seen):
        segments = physical.relation("segments")
        for row in range(len(physical)):
            if len(chain := segments.targets_at(row)):
                groups[_element(model, "physical", row)] = list(physical.address(chain))
    return groups


def read_law(model: Model, name: str) -> Object:
    """What Model draws the outcomes of a failure study from, as the model resolved it.

    The lines over a failed conduit and the devices in a failed place are not part of
    it: they are the design that the failure meets.
    """
    from netlab_model import failure_policy

    table = model.failures

    def record(address: str) -> tuple[int, Object]:
        (row,) = map(int, table.rows([address]))
        fields = (*_SET, "expand_groups", "modes")
        return row, {field: _value(table, field, row) for field in fields}

    row, own = record(name)
    if own["modes"] is None:
        pools = {kind: table.relation(kind).targets_at(row) for kind in _KINDS}
        sets = [(own, *next(item for item in pools.items() if len(item[1])))]
    else:
        home = name.rpartition("/")[0]

        def written(item: Any) -> Object:
            """A set of a mode, or the set that it names from the group of the policy."""
            if not isinstance(item, str):
                return item
            return record(f"{home}/{item}" if home and item[0] != "/" else item)[1]

        # The policy resolves the elements of a set, but not weight_by and from.
        sets = [
            (written(item), found.members.kind, found.members.rows)
            for mode, policy in zip(
                own["modes"], failure_policy(model, name), strict=True
            )
            for item, found in zip(mode["failures"], policy.failures, strict=True)
        ]

    picked = [[(kind, int(row)) for row in rows] for _, kind, rows in sets]
    elements = [[_element(model, *item) for item in items] for items in picked]
    weights = [
        [_value(model.tables()[kind], field, row) for kind, row in items]
        for (fields, *_), items in zip(sets, picked, strict=True)
        if (field := fields.get("weight_by")) is not None
    ]
    every = {item for items in picked for item in items}
    return {
        "elements": _digest(sorted({name for names in elements for name in names})),
        "record": _digest([own, [fields for fields, *_ in sets], elements]),
        "weights": _digest(weights),
        "groups": _digest(_groups(model, every, bool(own["expand_groups"]))),
    }


def law_difference(before: Object, after: Object) -> str | None:
    """Name the first difference of two laws, or give None if they are the same."""
    changed = (text for part, text in _PARTS.items() if before[part] != after[part])
    return next(changed, None)
