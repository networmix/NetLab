"""Compare what Model draws the failures of two rows from.

``failure_spread`` says which elements fail together. ``read_law`` lists all inputs of
a failure study in the resolved model as plain JSON data, and ``law_difference``
compares two such lists. The laws are the same only if all inputs are. No two ways to
write one law are matched with each other.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable, Mapping
from hashlib import sha256
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from netlab_model import LinkTable, Model, Table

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
    """The elements that fail with a picked one through domains."""

    def __init__(self, model: Model, expand: bool) -> None:
        domains = model.domains
        self.expand = expand
        self.contained = {
            kind: domains.relation(f"contains_{kind}")
            for kind in _KINDS
            if kind != "domains"
        }
        self.members: dict[Source, list[Source]] = {}
        self.groups: dict[Source, list[Source]] = defaultdict(list)
        for row in range(len(domains)) if expand else ():
            if _value(domains, "failure", row) is not None:
                group = "domains", row
                self.members[group] = [
                    (kind, int(member))
                    for kind in _KINDS
                    for member in domains.relation(kind).targets_at(row)
                ]
                for member in self.members[group]:
                    self.groups[member].append(group)

    def fail(self, source: Source) -> set[Source]:
        kind, row = source
        fallen = {source}
        if kind == "domains":
            for inner, relation in self.contained.items():
                fallen |= {(inner, int(member)) for member in relation.targets_at(row)}
        pending = list(fallen) if self.expand else []
        while pending:
            item = pending.pop()
            found = {*self.groups.get(item, ()), *self.members.get(item, ())} - fallen
            pending.extend(found)
            fallen |= found
        return fallen


class _Carriers:
    """The physical elements that fail with others through chains and carriers.

    What an element holds and which carriers end at a place are followed, but not
    listed: they are the design that the failure meets.
    """

    def __init__(self, model: Model) -> None:
        from netlab_model import ReferenceColumn, State

        physical = model.physical
        ends = cast(Any, physical.effective("ends").value)
        self.parents = cast(ReferenceColumn, physical.column("holder")).targets
        segments = physical.relation("segments")
        self.chains: dict[int, list[int]] = defaultdict(list)
        self.below: dict[int, list[int]] = defaultdict(list)
        # A carrier that holds carriers fails when all of them have failed.
        self.holders: dict[int, set[int]] = defaultdict(set)
        for row in range(len(physical)):
            parent = int(self.parents[row])
            for above in (parent, int(ends.first[row]), int(ends.second[row])):
                if above >= 0:
                    self.below[above].append(row)
            for segment in segments.targets_at(row):
                self.chains[int(segment)].append(row)
            if parent >= 0 and ends.state[row] == State.STATED:
                if ends.state[parent] != State.ABSENT:
                    self.holders[parent].add(row)

    def fail(self, rows: Iterable[int]) -> tuple[set[int], set[int]]:
        """The chains and holders that fail with these, and the holders that lose a part."""
        fallen, listed, pending = set(rows), set[int](), list(rows)
        lost: dict[int, int] = defaultdict(int)
        while pending:
            row = pending.pop()
            chains = self.chains.get(row, ())
            found = {*self.below.get(row, ()), *chains}
            listed.update(chains)
            holder = int(self.parents[row])
            if row in self.holders.get(holder, ()):
                lost[holder] += 1
                if lost[holder] == len(self.holders[holder]):
                    found.add(holder)
                    listed.add(holder)
            pending.extend(found - fallen)
            fallen |= found
        return listed, lost.keys() - fallen


def failure_spread(
    model: Model, sources: Iterable[Source], expand: bool
) -> dict[Element, Object]:
    """What fails together with each of these elements, whatever the design is.

    ``fails`` lists the elements that fail with it through domains, chains of segments
    and carriers. ``holders`` has the carriers that lose only some of the carriers they
    hold: each fails when all of its ``carriers`` have failed, and ``fails`` with it.
    The lines over a failed conduit and the devices in a failed place are not listed.
    """
    domains, carriers = _Domains(model, expand), None
    partial: dict[int, tuple[Object, set[int]]] = {}

    def names(kind: str, rows: Iterable[int]) -> frozenset[Element]:
        return frozenset(element(model, kind, row) for row in rows)

    found: dict[Element, Object] = {}
    for source in dict.fromkeys(sources):
        fallen = domains.fail(source)
        holders: dict[Element, Object] = {}
        if rows := {row for kind, row in fallen if kind == "physical"}:
            carriers = carriers or _Carriers(model)
            listed, pending = carriers.fail(rows)
            fallen |= {("physical", row) for row in listed}
            seen: set[int] = set()
            while pending:
                row = pending.pop()
                seen.add(row)
                if row not in partial:
                    listed, further = carriers.fail([row])
                    partial[row] = (
                        {
                            "carriers": names("physical", carriers.holders[row]),
                            "fails": names("physical", listed - {row}),
                        },
                        further,
                    )
                entry, further = partial[row]
                holders[element(model, "physical", row)] = entry
                pending |= further - seen
        found[element(model, *source)] = {
            "fails": frozenset(
                element(model, *item)
                for item in fallen - {source}
                if item[0] != "domains"
            ),
            "holders": holders,
        }
    return found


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
    return {
        "elements": _digest(sorted({name for names in elements for name in names})),
        "record": _digest([own, [fields for fields, *_ in sets], elements]),
        "weights": _digest(weights),
        "groups": _digest(
            sorted(
                (
                    source,
                    sorted(entry["fails"]),
                    sorted(
                        (holder, sorted(part["carriers"]), sorted(part["fails"]))
                        for holder, part in entry["holders"].items()
                    ),
                )
                for source, entry in spread.items()
            )
        ),
    }


def law_difference(before: Object, after: Object) -> str | None:
    """Name the first difference of two laws, or give None if they are the same."""
    changed = (text for part, text in _PARTS.items() if before[part] != after[part])
    return next(changed, None)
