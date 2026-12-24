"""Compare the failure laws of two models by what they do, not by how they are written.

``read_law`` reads a failure study from the resolved model: variables, rules and
defaults have their values there. Its canonical form is plain JSON data without the
names and the order of modes. ``law_difference`` compares two of them.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from fractions import Fraction
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from netlab_model import Model, PolicyMode, PolicySet

Object = dict[str, Any]

_SECTIONS = ("nodes", "links", "physical", "domains")
_VARIABLE = re.compile(r"\$([^/.\[\]$*~,\s]+)")


def _same_form(value: Any) -> Any:
    """One form for equal selections and conditions. Their lists have no order."""
    if isinstance(value, Mapping):
        return {key: _same_form(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        items = sorted(map(_same_form, value), key=_key)
        return items[0] if len(items) == 1 else items
    if isinstance(value, (int, float, Fraction)) and not isinstance(value, bool):
        if value == int(value):
            return int(value)
        return str(value) if isinstance(value, Fraction) else value
    return value


def _addresses(value: Any) -> Any:
    """A law selects from the root of the model, with or without a slash before it."""
    if isinstance(value, Mapping):
        return {key: _addresses(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_addresses(item) for item in value]
    return value.removeprefix("/") if isinstance(value, str) else value


def _key(value: Any) -> str:
    return json.dumps(value, sort_keys=True)


def _with_variables(value: Any, names: Mapping[str, Any]) -> Any:
    if isinstance(value, str) and "$" in value:
        if value.startswith("$") and value[1:] in names:
            return names[value[1:]]
        return _VARIABLE.sub(lambda name: str(names.get(name[1], name[0])), value)
    if isinstance(value, Mapping):
        return {key: _with_variables(item, names) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_with_variables(item, names) for item in value]
    return value


class _Records:
    """The failure sets of one model by address."""

    def __init__(self, model: Model) -> None:
        from netlab_model import model_document

        self.table = model.failures
        self.document = cast("Mapping[str, Any]", model_document(model))
        self.names = self.document.get("vars") or {}

    def value(self, field: str, address: str) -> Any:
        fact = self.table.effective_at(field, int(self.table.rows([address])[0]))
        return None if fact is None else fact[0]

    def fields(self, address: str) -> Object:
        """What a set selects. The table holds its members, and the document its words."""
        found = {
            field: value
            for field in ("match", "from", "weight_by")
            if (value := self.value(field, address)) is not None
        }
        body: Mapping[str, Any] = self.document
        for step in address.split("/"):
            held = body.get("failures", {})
            # A counted record is written once, under the name before its index.
            parts = [held[key] for key in (step.partition("[")[0], step) if key in held]
            if not parts:
                raise ValueError(
                    f"the model document does not write failure {address!r} by its address"
                )
            body = {key: value for part in parts for key, value in part.items()}
        if "expand" in body:
            # The members of an expanded record can select by their own values.
            found["member"] = address
        (section,) = (key for key in _SECTIONS if key in body)
        return found | {section: _with_variables(body[section], self.names)}


def _pick(kind: str | None, amount: Any) -> Any:
    """How many of the selected elements fail, or none of them if it is a zero."""
    if kind is None or amount == "all":
        return "all"
    number = Fraction(repr(amount) if isinstance(amount, float) else amount)
    if kind == "probability" and number in (0, 1):
        return "all" if number else None
    return {kind: _same_form(number)}


def _rule(model: Model, fields: Mapping[str, Any], pick: Any, effect: str) -> Object:
    (section,) = (key for key in _SECTIONS if key in fields)
    rule = {
        "section": section,
        "select": _same_form(_addresses(fields[section])),
        "pick": pick,
        "effect": effect,
        **{
            field: _same_form(fields[field])
            for field in ("match", "from", "weight_by", "member")
            if field in fields
        },
    }
    # A condition compares numbers in the units of its own model.
    condition = json.dumps(rule.get("match"))
    units = {
        name: _unit(model, unit)
        for name, unit in (("length", "length"), ("capacity", "rate"))
        if name in condition
    }
    return rule | ({"units": units} if units else {})


def _unit(model: Model, name: str) -> str | None:
    from netlab_model import Stated

    unit = getattr(model.units, name)
    if isinstance(unit, Stated):
        return str(unit.value)
    return "km" if name == "length" else None


def _measure(model: Model, chosen: PolicySet, fields: Mapping[str, Any]) -> Any:
    """The number of elements that a pick chooses from, or their total weight."""
    rows = chosen.members.rows
    if (field := fields.get("weight_by")) is None:
        return Fraction(len(rows)), ""
    if "from" in fields:
        return None
    table = model.tables()[chosen.members.kind]
    values = [table.effective_at(field, int(row)) for row in rows]
    amounts = [None if value is None else value[0] for value in values]
    if not all(isinstance(amount, (int, float, Fraction)) for amount in amounts):
        return None
    total = sum((Fraction(str(amount)) for amount in amounts), Fraction())
    return total, f" per {_unit(model, 'length')}" if "length" in field else ""


def read_law(model: Model, name: str) -> Object:
    """The canonical form of a failure study: what fails in which share of the draws.

    ``share`` is the relative weight of a mode. ``per_element`` divides it by the
    number, or the total weight, of the elements that a fixed pick chooses from.
    """
    from netlab_model import failure_policy

    records = _Records(model)
    written = records.value("modes", name)
    if written is None:
        kind = next(
            (
                key
                for key in ("any", "probability")
                if records.value(key, name) is not None
            ),
            None,
        )
        pick = _pick(kind, None if kind is None else records.value(kind, name))
        effect = records.value("effect", name) or "down"
        rules = [_rule(model, records.fields(name), pick, effect)] if pick else []
        return {"expand_groups": False, "modes": [{"rules": rules, "share": "1"}]}

    resolved = failure_policy(model, name)
    total = sum((Fraction(mode.weight) for mode in resolved), Fraction())
    home = name.rpartition("/")[0]

    def fields(item: Any) -> Mapping[str, Any]:
        if not isinstance(item, str):
            return item
        inside = home and not item.startswith("/")
        return records.fields(f"{home}/{item}" if inside else item.removeprefix("/"))

    modes: dict[str, Object] = {}
    for mode, body in zip(resolved, written, strict=True):
        if not mode.weight:
            continue
        found = _mode(model, mode, [fields(item) for item in body["failures"]], total)
        held = modes.setdefault(_key(found["rules"]), found)
        if held is not found:
            for field in ("share", "per_element"):
                if field in held:
                    held[field] = str(Fraction(held[field]) + Fraction(found[field]))
    return {
        "expand_groups": bool(records.value("expand_groups", name)),
        "modes": [modes[key] for key in sorted(modes)],
    }


def _mode(
    model: Model, mode: PolicyMode, sets: list[Mapping[str, Any]], total: Fraction
) -> Object:
    share = Fraction(mode.weight) / total
    rules = []
    for chosen, fields in zip(mode.failures, sets, strict=True):
        if (pick := _pick(chosen.pick, chosen.amount)) is not None:
            rules.append(_rule(model, fields, pick, chosen.effect or mode.effect))
    view: Object = {"rules": sorted(rules, key=_key), "share": str(share)}
    if len(mode.failures) == 1 and rules and "any" in rules[0]["pick"]:
        measure = _measure(model, mode.failures[0], sets[0])
        if measure is not None and measure[0]:
            view["per_element"] = str(share / measure[0])
            if measure[1]:
                view["per"] = measure[1]
    return view


def law_difference(before: Object, after: Object) -> str | None:
    """Name the first difference of two laws in canonical form, or give None.

    Two laws are the same in one of two readings. Either each mode has the same share
    of the draws, whatever number of elements it chooses from, or each element fails
    in the same share of the draws, so that a design with more of them has more
    failures. In both readings a draw stands for the same thing in the two models.
    """
    if before["expand_groups"] != after["expand_groups"]:
        return "only one of them also fails the groups of a failed element"
    old, new = (
        {_key(mode["rules"]): mode for mode in law["modes"]} for law in (before, after)
    )
    if _shares(old) == _shares(new) or _rates(old) == _rates(new):
        return None
    alone = [
        f"only the {which} fails {_described(mode['rules'])}"
        for which, modes, others in (("first", old, new), ("second", new, old))
        for key, mode in modes.items()
        if key not in others and mode["rules"]
    ]
    if alone:
        # One of each side: a changed mode is alone on both.
        first = [text for text in alone if text.startswith("only the first")]
        second = [text for text in alone if text.startswith("only the second")]
        return ", ".join([*first[:1], *second[:1]])
    shares = _shares(old), _shares(new)
    # A mode that fails something comes before the draws without a failure.
    changed = [key for key in shares[0] if shares[0][key] != shares[1].get(key)]
    key = next((key for key in changed if old[key]["rules"]), changed[0])
    return (
        f"they fail {_described(old[key]['rules'])} in {shares[0][key]} and "
        f"{shares[1].get(key, 0)} of the draws"
    )


def _shares(modes: Mapping[str, Object]) -> dict[str, str]:
    return {key: mode["share"] for key, mode in modes.items()}


def _rates(modes: Mapping[str, Object]) -> dict[str, tuple]:
    """How often one element fails. The draws without a failure are the rest."""
    return {
        key: (mode.get("per_element", mode["share"]), mode.get("per"))
        for key, mode in modes.items()
        if mode["rules"]
    }


def _described(rules: Iterable[Mapping[str, Any]]) -> str:
    texts = []
    for rule in rules:
        pick = rule["pick"]
        if pick == "all":
            text = "all"
        else:
            ((kind, amount),) = pick.items()
            text = f"{kind} {amount}"
        text += f" of {rule['section']} {_written(rule['select'])}"
        for field in ("match", "from", "weight_by"):
            if field in rule:
                text += f", {field} {_written(rule[field])}"
        texts.append(f"{text} ({rule['effect']})")
    return " and ".join(texts) or "nothing"


def _written(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value)
