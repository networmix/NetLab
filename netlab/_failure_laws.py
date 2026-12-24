"""Compare what Model draws the failures of two rows from.

``failure_spread`` says which elements fail together. ``read_law`` lists all inputs of
a failure study in the resolved model as plain JSON data, and ``law_difference`` compares two such lists.
The laws are the same only if all inputs are, on the physical elements that both
networks have. No two ways to write one law are matched with each other.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Set
from hashlib import sha256
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from netlab_model import LinkTable, Model, Table, TimeRequest

Object = dict[str, Any]
Source = tuple[str, int]
Element = tuple[str, str]

_KINDS = ("nodes", "links", "physical", "domains")
_SET = ("any", "probability", "match", "weight_by", "from", "effect")
# What a law has, in the order in which a difference is named.
_PARTS = {
    "elements": "different elements can fail",
    "record": "the failure records differ in their modes, selections or settings",
    "weights": "the elements have different weights",
    "groups": "other elements fail together with the failed ones",
}


def _digest(value: Any) -> str:
    def plain(item: Any) -> Any:
        return dict(item) if isinstance(item, Mapping) else str(item)

    text = json.dumps(value, sort_keys=True, default=plain)
    return sha256(text.encode()).hexdigest()


def _value(table: Table, field: str, row: int) -> Any:
    fact = table.effective_at(field, row)
    return None if fact is None else fact[0]


def element(model: Model, kind: str, row: int) -> Element:
    """The address of an element. Parallel links share one, so a link has its ends."""
    table = model.tables()[kind]
    if kind == "links":
        return kind, cast("LinkTable", table).identity(row)
    return kind, table.addresses[row]


class _Domains:
    """The elements that fail with a picked one through domains, by the rules of Model."""

    def __init__(self, model: Model, expand: bool) -> None:
        from netlab_model import ReferenceColumn

        domains = model.domains
        self.expand = expand
        self.contained = {kind: domains.relation(f"contains_{kind}") for kind in _KINDS}
        # The failure domains of each direct member. A held domain is one of them.
        self.groups: dict[Source, list[Source]] = defaultdict(list)
        holders = cast(ReferenceColumn, domains.column("holder")).targets
        for row in range(len(domains)) if expand else ():
            holder = int(holders[row])
            if holder >= 0 and _value(domains, "failure", holder) is not None:
                self.groups["domains", row].append(("domains", holder))
            if _value(domains, "failure", row) is not None:
                for kind in _KINDS:
                    for member in domains.relation(kind).targets_at(row):
                        self.groups[kind, int(member)].append(("domains", row))

    def fail(self, source: Source) -> set[Source]:
        fallen, pending = {source}, [source]
        while pending:
            kind, row = pending.pop()
            found = set(self.groups.get((kind, row), ()))
            if kind == "domains":
                for inner, relation in self.contained.items():
                    found |= {(inner, int(item)) for item in relation.targets_at(row)}
            pending.extend(found - fallen)
            fallen |= found
        return fallen


class _Carriers:
    """The physical elements that fail with others, by the rules of Model."""

    def __init__(self, model: Model) -> None:
        from netlab_model import ReferenceColumn, State

        physical = model.physical
        ends = cast(Any, physical.effective("ends").value)
        self.parents = cast(ReferenceColumn, physical.column("holder")).targets
        segments = physical.relation("segments")
        # What fails with an element: what it holds or ends, and the chains over it.
        self.next: dict[int, set[int]] = defaultdict(set)
        # A carrier that holds carriers fails when all of them have failed.
        self.holders: dict[int, set[int]] = defaultdict(set)
        for row in range(len(physical)):
            parent = int(self.parents[row])
            for above in (parent, int(ends.first[row]), int(ends.second[row])):
                if above >= 0:
                    self.next[above].add(row)
            for segment in segments.targets_at(row):
                self.next[int(segment)].add(row)
            if parent >= 0 and ends.state[row] == State.STATED:
                if ends.state[parent] != State.ABSENT:
                    self.holders[parent].add(row)

    def fail(self, rows: Iterable[int]) -> tuple[set[int], set[int]]:
        """All that fails with these, and the holders that lose only a part."""
        fallen, pending = set(rows), list(rows)
        lost: dict[int, int] = defaultdict(int)
        while pending:
            row = pending.pop()
            found = set(self.next.get(row, ()))
            holder = int(self.parents[row])
            if row in self.holders.get(holder, ()):
                lost[holder] += 1
                if lost[holder] == len(self.holders[holder]):
                    found.add(holder)
            pending.extend(found - fallen)
            fallen |= found
        return fallen, lost.keys() - fallen


def failure_spread(
    model: Model, sources: Iterable[Source], expand: bool, together: bool = True
) -> dict[Element, Object]:
    """What fails with each of these elements before the design is asked.

    ``group`` lists the elements that fail with it through domains, and ``fallen`` all
    physical elements that then fail. ``holders`` has the carriers that lose only some
    of the carriers they hold: each fails when all of its ``carriers`` have failed, and
    ``fallen`` with it. So the entries of several elements also say what fails when
    these fail ``together``. Otherwise ``holders`` is empty. The lines over a failed conduit and the devices in a failed
    place are the design. They are not listed.
    """
    domains, carriers = _Domains(model, expand), None
    partial: dict[int, tuple[Object, set[int]]] = {}

    def names(rows: Iterable[int]) -> frozenset[Element]:
        return frozenset(element(model, "physical", row) for row in rows)

    found: dict[Element, Object] = {}
    for source in dict.fromkeys(sources):
        group = domains.fail(source)
        fallen, holders = set[int](), dict[Element, Object]()
        if rows := {row for kind, row in group if kind == "physical"}:
            carriers = carriers or _Carriers(model)
            fallen, pending = carriers.fail(rows)
            seen: set[int] = set()
            while pending and together:
                row = pending.pop()
                seen.add(row)
                if row not in partial:
                    also, further = carriers.fail([row])
                    held = names(carriers.holders[row])
                    partial[row] = {"carriers": held, "fallen": names(also)}, further
                entry, further = partial[row]
                holders[element(model, "physical", row)] = entry
                pending |= further - seen
        found[element(model, *source)] = {
            "group": frozenset(
                element(model, *item) for item in group if item[0] != "domains"
            ),
            "fallen": names(fallen),
            "holders": holders,
        }
    return found


def same_spread(before: Object, after: Object, shared: Set[Element]) -> bool:
    """Whether an element fails the same ``shared`` equipment in two networks."""

    def seen(entry: Object) -> tuple[Any, ...]:
        holders = {
            holder: (part["carriers"], part["fallen"] & shared)
            for holder, part in entry["holders"].items()
        }
        return (
            entry["group"] & shared,
            entry["fallen"] & shared,
            {
                holder: part
                for holder, part in holders.items()
                if holder in shared or part[1]
            },
        )

    return seen(before) == seen(after)


def _causes(model: Model, spread: Mapping[Element, Object]) -> dict[str, str]:
    """For each physical element, a digest of all that fails it, alone or together.

    Two networks can so be compared later on the elements that both have.
    """
    found: dict[str, list[Any]] = defaultdict(list)
    held: dict[Element, Object] = {}
    for source, entry in spread.items():
        for _, name in entry["fallen"]:
            found[name].append(["with", source])
        held |= entry["holders"]
    for holder, part in held.items():
        found[holder[1]].append(["holds", sorted(part["carriers"])])
        for _, name in part["fallen"]:
            found[name].append(["after", holder])
    return {
        name: _digest(sorted(found[name], key=_digest)) if name in found else ""
        for name in model.physical.addresses
    }


def named_sets(model: Model, name: str) -> list[str]:
    """The addresses of the sets that the modes of a policy name, in their order."""
    (row,) = model.failures.rows([name])
    home = name.rpartition("/")[0]
    return [
        f"{home}/{item}" if home and item[0] != "/" else item
        for mode in _value(model.failures, "modes", int(row)) or ()
        for item in mode["failures"]
        if isinstance(item, str)
    ]


def one_cause(model: Model, name: str) -> bool:
    """Whether each outcome of a failure study has at most one failed element."""
    from netlab_model import failure_policy

    table = model.failures
    (row,) = map(int, table.rows([name]))
    if _value(table, "modes", row) is None:
        size = sum(len(table.relation(kind).targets_at(row)) for kind in _KINDS)
        return size <= 1 or _value(table, "any", row) == 1
    return all(
        len(mode.failures) <= 1
        and all(
            len(item.members.rows) <= 1 or (item.pick == "any" and item.amount == 1)
            for item in mode.failures
        )
        for mode in failure_policy(model, name)
    )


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
        named = iter(named_sets(model, name))
        # The policy resolves the elements of a set, but not weight_by and from.
        sets = [
            (
                record(next(named))[1] if isinstance(item, str) else item,
                found.members.kind,
                found.members.rows,
            )
            for mode, policy in zip(
                own["modes"], failure_policy(model, name), strict=True
            )
            for item, found in zip(mode["failures"], policy.failures, strict=True)
        ]

    picked = [[(kind, int(row)) for row in rows] for _, kind, rows in sets]
    elements = [[element(model, *item) for item in items] for items in picked]
    weights = [
        [_value(model.tables()[kind], field, row) for kind, row in items]
        for (fields, *_), items in zip(sets, picked, strict=True)
        if (field := fields.get("weight_by")) is not None
    ]
    every = [item for items in picked for item in items]
    spread = failure_spread(model, every, bool(own["expand_groups"]))
    groups = [(source, sorted(entry["group"])) for source, entry in spread.items()]
    return {
        "elements": _digest(sorted({name for names in elements for name in names})),
        "record": _digest([own, [fields for fields, *_ in sets], elements]),
        "weights": _digest(weights),
        "groups": _digest(sorted(groups)),
        "physical": _causes(model, spread),
    }


def law_difference(before: Object, after: Object) -> str | None:
    """Name the first difference of two laws, or give None if they are the same."""
    for part, text in _PARTS.items():
        if before[part] != after[part]:
            return text
    old, new = before["physical"], after["physical"]
    if any(old[name] != new[name] for name in old.keys() & new.keys()):
        return _PARTS["groups"]
    return None


def value_failure_rows(time: TimeRequest) -> list[Source]:
    """The elements that the values of campaigns can break."""
    return [
        (kind, row if isinstance(row, int) else row.selected.link)
        for source in time.value_sources
        for _, (_, kind, row) in source.causes()
    ]


def _failed_way(model: Model, picked: Any) -> list[str]:
    """The effect of a picked cause, with the sending end if one way fails."""
    effect, (_, _, row) = picked
    if isinstance(row, int):
        return [str(effect)]
    link, end = row.selected.link, row.selected.from_
    ends = cast(Any, model.links.column("end_b" if end else "end_a"))
    return [str(effect), model.nodes.addresses[int(ends.targets[link])]]


def _written_failures(model: Model) -> str:
    """The failures section of a model with the variables that it reads."""
    from netlab_model import model_document

    document = cast(Mapping[str, Any], model_document(model))
    values = document.get("vars") or {}
    text = json.dumps(document.get("failures"), sort_keys=True, default=str)
    read: dict[str, str] = {}
    pending = [text]
    while pending:
        for name in re.findall(r"\$\{?(\w+)", pending.pop()):
            if name in values and name not in read:
                read[name] = json.dumps(values[name], sort_keys=True, default=str)
                pending.append(read[name])
    return json.dumps([text, read], sort_keys=True)


def read_value_failures(model: Model, time: TimeRequest) -> Object | None:
    """The failures that follow the values of campaigns, or None without any.

    ``sources`` has, for each item of ``outages``, when its failures begin and end
    and, for each value that breaks something, the odds and the elements. A model
    knows them only for the ``elements`` that its campaigns select and for the
    ``values`` that they can have. ``written`` has the declarations themselves.
    """
    if not time.value_sources:
        return None
    values = {
        f"{field.name}={json.dumps(form, sort_keys=True, default=dict)}"
        for field in time.fields
        for form in field.forms
    }
    sources = []
    for source in time.value_sources:
        cases = {}
        for case in source.cases:
            if not values.issuperset(case.label):
                raise ValueError(f"Unknown values {case.label} of {source.name!r}")
            cases[case.label] = [
                (
                    str(bound),
                    [
                        {
                            "count": pick.count,
                            "members": {
                                source.names[target]: (
                                    _failed_way(model, cause),
                                    str(odds),
                                )
                                for target, cause, odds in zip(
                                    pick.targets,
                                    pick.causes,
                                    pick.weights
                                    if pick.chances == ()
                                    else pick.chances,
                                    strict=True,
                                )
                            },
                        }
                        for pick in picks
                    ],
                )
                for bound, picks in zip(case.bounds, case.modes, strict=True)
            ]
        form = [str(item) for item in (source.form.start, source.form.after)]
        sources.append(
            {
                "form": [*form, str(source.form.lasts), source.expand_groups],
                "cases": cases,
            }
        )
    return {
        "sources": sources,
        "elements": set(time.value_sources[0].names),
        "values": values,
        "written": _written_failures(model),
    }


def same_value_failures(before: Object | None, after: Object | None) -> bool:
    """Whether the same values break the same elements with the same odds.

    A campaign that reaches further, or sets another value, may meet a failure that
    the other model cannot tell of. Then the declarations must also be the same.
    """
    if before is None or after is None:
        return before is after
    known = {part: before[part] & after[part] for part in ("elements", "values")}
    whole = all(before[part] == after[part] for part in known)
    if not whole and before["written"] != after["written"]:
        return False

    def seen(entry: Object) -> list[str]:
        found = []
        for source in entry["sources"]:
            cases = []
            for label, modes in source["cases"].items():
                kept = [
                    (
                        bound,
                        [
                            (pick["count"], sorted(members.items()))
                            for pick in picks
                            # A pick of some elements depends on all of them.
                            if (
                                members := {
                                    name: odds
                                    for name, odds in pick["members"].items()
                                    if pick["count"] is not None
                                    or name in known["elements"]
                                }
                            )
                        ],
                    )
                    for bound, picks in modes
                ]
                if known["values"].issuperset(label) and any(p for _, p in kept):
                    cases.append((label, kept))
            found.append(json.dumps([source["form"], sorted(cases, key=str)]))
        return sorted(found)

    return seen(before) == seen(after)
