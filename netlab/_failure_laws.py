"""Compare the failure laws of two models by the draws that they make.

``read_law`` reads a failure study from the resolved model into plain JSON data,
and ``law_difference`` compares two of them. Two laws are the same if each draw
picks the same elements with the same probabilities.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from fractions import Fraction
from hashlib import sha256
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from netlab_model import LinkTable, Model, PolicySet, Table

Object = dict[str, Any]

_KINDS = ("nodes", "links", "physical", "domains")


def _key(value: Any) -> str:
    return json.dumps(value, sort_keys=True)


def _digest(value: Any) -> str:
    return sha256(_key(value).encode()).hexdigest()


def _exact(number: Any) -> Fraction:
    return Fraction(repr(number) if isinstance(number, float) else number)


def _value(table: Table, field: str, row: int) -> Any:
    fact = table.effective_at(field, row)
    return None if fact is None else fact[0]


def _element(model: Model, kind: str, row: int, sender: str | None = None) -> str:
    """The address of an element. Parallel links share one, so a link has its ends."""
    table = model.tables()[kind]
    if kind != "links":
        return f"{kind} {table.addresses[row]}"
    links = cast("LinkTable", table)
    ends = sorted(str(_value(links, end, row)) for end in ("end_a", "end_b"))
    text = f"links {links.addresses[row]} ({', '.join(ends)})"
    return text if sender is None else f"{text} from {sender}"


def _rule(
    model: Model, chosen: PolicySet, effect: str, weight_by: str | None, sent: Any
) -> tuple[Object, list[str], list[tuple[str, int]]] | None:
    """A rule over the elements that it can pick, or None if it can pick none."""
    kind, rows = chosen.members.kind, [int(row) for row in chosen.members.rows]
    sender = None
    if sent is not None:
        (node,) = model.nodes.rows([sent])
        sender = model.nodes.addresses[int(node)]
    pick, weights = "all", [Fraction(1)] * len(rows)
    if weight_by is not None:
        found = [_value(model.tables()[kind], weight_by, row) for row in rows]
        weights = [
            _exact(item[sender] if isinstance(item, Mapping) else item)
            for item in found
        ]
        rows = [row for row, weight in zip(rows, weights, strict=True) if weight]
        weights = [weight for weight in weights if weight]
    if chosen.pick is not None and chosen.amount != "all":
        amount = _exact(chosen.amount)
        if not amount:
            return None
        if amount != (len(rows) if chosen.pick == "any" else 1):
            pick = f"{chosen.pick} {amount}"
    elements = [_element(model, kind, row, sender) for row in rows]
    # Only an unequal choice of some elements depends on their weights.
    unequal = pick.startswith("any") and len(set(weights)) > 1
    shares = [str(weight / sum(weights)) if unequal else "" for weight in weights]
    rule = {
        "kind": kind,
        "pick": pick,
        "effect": chosen.effect or effect,
        "size": len(rows),
        "elements": _digest(sorted(zip(elements, shares, strict=True))),
    }
    return rule, elements, [(kind, row) for row in rows]


def _groups(model: Model, picked: Iterable[tuple[str, int]], expand: bool) -> Object:
    """The members of each domain that can fail, as a pick or with a failed member."""
    domains = model.domains
    members = {
        row: {
            (kind, int(member))
            for kind in _KINDS
            for field in (kind, f"contains_{kind}")
            if (relation := domains.get_relation(field)) is not None
            for member in relation.targets_at(row)
        }
        for row in range(len(domains))
    }
    failing = [
        row for row in members if expand and _value(domains, "failure", row) is not None
    ]
    seen, pending = set(picked), list(picked)
    while pending:
        kind, row = pending.pop()
        found = {
            ("domains", group) for group in failing if (kind, row) in members[group]
        }
        if kind == "domains":
            found |= members[row]
        pending.extend(found - seen)
        seen |= found
    return {
        domains.addresses[row]: sorted(_element(model, *item) for item in members[row])
        for kind, row in seen
        if kind == "domains"
    }


def read_law(model: Model, name: str) -> Object:
    """What a failure study can pick, in which share of the draws and with what effect.

    Modes that never come and rules that never pick are left out, equal modes are one,
    and neither names nor the order of modes and rules are kept.
    """
    from netlab_model import PolicySet, Rows, failure_policy

    table = model.failures

    def fields(address: str) -> Object:
        (row,) = table.rows([address])
        names = ("any", "probability", "effect", "weight_by", "from", "modes")
        return {field: _value(table, field, int(row)) for field in names}

    own = fields(name)
    if own["modes"] is None:
        (row,) = table.rows([name])
        relations = {kind: table.get_relation(kind) for kind in _KINDS}
        kind, pool = next(
            (kind, targets)
            for kind, relation in relations.items()
            if relation is not None and len(targets := relation.targets_at(int(row)))
        )
        pick = next(
            (key for key in ("any", "probability") if own[key] is not None), None
        )
        chosen = PolicySet(Rows(kind, pool), pick, pick and own[pick], own["effect"])
        modes = [(Fraction(1), "down", [(chosen, own)])]
    else:
        home = name.rpartition("/")[0]

        def body(item: Any) -> Mapping[str, Any]:
            if not isinstance(item, str):
                return item
            return fields(f"{home}/{item}" if home and item[0] != "/" else item)

        # The policy has the elements of each set, and the table how it weighs them.
        modes = [
            (
                Fraction(mode.weight),
                mode.effect,
                list(zip(mode.failures, map(body, written["failures"]), strict=True)),
            )
            for mode, written in zip(
                failure_policy(model, name), own["modes"], strict=True
            )
        ]

    total = sum(weight for weight, _, _ in modes)
    shares: dict[str, Fraction] = {}
    elements: set[str] = set()
    picked: set[tuple[str, int]] = set()
    for weight, effect, sets in modes:
        if not weight:
            continue
        rules = []
        for chosen, written in sets:
            given = written.get("weight_by"), written.get("from")
            if (found := _rule(model, chosen, effect, *given)) is not None:
                rules.append(found[0])
                elements.update(found[1])
                picked.update(found[2])
        key = _key(sorted(rules, key=_key))
        shares[key] = shares.get(key, Fraction()) + weight / total
    expand = bool(
        own["modes"] and _value(table, "expand_groups", int(table.rows([name])[0]))
    )
    return {
        "elements": _digest(sorted(elements)),
        "groups": _digest(_groups(model, picked, expand)),
        "modes": [
            {"share": str(shares[key]), "rules": json.loads(key)}
            for key in sorted(shares)
        ],
    }


def law_difference(before: Object, after: Object) -> str | None:
    """Name the first difference of two laws, or give None if they are the same."""
    if before == after:
        return None
    if before["elements"] != after["elements"]:
        return "different elements can fail"
    if before["groups"] != after["groups"]:
        return "different groups fail with a failed element"
    texts = [
        # A mode that fails something says more than the rest of the draws.
        next(
            (
                _described(mode)
                for mode in sorted(law["modes"], key=lambda mode: not mode["rules"])
                if mode not in other["modes"]
            ),
            "",
        )
        for law, other in ((before, after), (after, before))
    ]
    if texts[0] == texts[1]:
        return "the same elements fail with other probabilities"
    return " against ".join(filter(None, texts))


def _described(mode: Object) -> str:
    rules = [
        f"{rule['pick']} of {rule['size']} {rule['kind']} ({rule['effect']})"
        for rule in mode["rules"]
    ]
    return f"{' and '.join(rules) or 'no failure'} in {mode['share']} of the draws"
