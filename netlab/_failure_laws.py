"""Compare what Model draws the failures of two rows from.

``failure_spread`` says which elements fail together. ``read_law`` lists all inputs of
a failure study in the resolved model as plain JSON data, and ``law_difference`` compares two such lists.
The laws are the same only if all inputs are, on the physical elements that both
networks have. No two ways to write one law are matched with each other.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable, Mapping, Set
from fractions import Fraction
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


def _draws(model: Model, time: TimeRequest, shared: Set[Element] | None) -> list[str]:
    """What the failures by value are drawn from, as one record without names or order.

    An entry is one independent draw: at which values it is made, when its failures
    begin and end, and the outcomes with their probabilities. An outcome lists the
    elements that fail, each with its own chance, or ``count`` picked among some. Two
    items of ``outages`` with one policy share its draws, so they share its entries.
    Of the elements that fail each by itself, only ``shared`` ones count if given.
    """

    def outcome(picks: Any) -> list[Any]:
        found = []
        for pick in picks:
            names = [
                element(model, kind, row if isinstance(row, int) else row.selected.link)
                for _, (_, kind, row) in pick.causes
            ]
            ways = [_failed_way(model, cause) for cause in pick.causes]
            if pick.count is not None and not pick.certain:
                most = max(pick.weights)
                odds = [weight - most for weight in pick.weights]
                members = sorted(zip(names, ways, odds, strict=True))
                found.append(["pick", pick.count, members])
                continue
            chances = pick.chances or [int(pick.count > 0)] * len(names)
            found += [
                ["each", str(chance), name, way]
                for name, way, chance in zip(names, ways, chances, strict=True)
                if chance and (shared is None or name in shared)
            ]
        return sorted(found, key=json.dumps)

    policies: dict[str, list[Any]] = defaultdict(list)
    for source in time.value_sources:
        policies[source.name].append(source)
    record = []
    for sources in policies.values():
        times = [
            (
                item.form.drawn,
                [str(item.form.start), str(item.form.after), str(item.form.lasts)],
            )
            for item in sources
        ]
        for case in sources[0].cases:
            modes: dict[str, Fraction] = defaultdict(Fraction)
            for low, high, picks in zip(
                (0, *case.bounds), case.bounds, case.modes, strict=False
            ):
                modes[json.dumps(outcome(picks))] += (high - low) / case.bounds[-1]
            # With one mode, each of its picks is a draw of its own.
            alone = [json.loads(text) for text in modes] if len(modes) == 1 else []
            laws = [[["1", [pick]]] for picks in alone for pick in picks]
            if not alone:
                laws = [sorted([str(p), json.loads(text)] for text, p in modes.items())]
            for law in laws:
                (_, picks), *others = law
                certain = not others and picks[0][:2] == ["each", "1"]
                # What nothing draws is the same whichever policy states it.
                apart = [[form] for drawn, form in times if certain and not drawn]
                joint = sorted(form for drawn, form in times if drawn or not certain)
                record += [
                    [sorted(case.label), sources[0].expand_groups, forms, law]
                    for forms in (*apart, joint)
                    if forms
                ]
    return sorted(json.dumps(entry) for entry in record)


def _elements(model: Model, kinds: Iterable[str]) -> set[Element]:
    return {
        element(model, kind, row)
        for kind in kinds
        for row in range(len(model.tables()[kind]))
    }


def read_value_failures(model: Model, name: str, time: TimeRequest) -> Object | None:
    """The failures that follow the values of campaigns, or None without any.

    ``draws`` has them for what the campaigns of the question ``name`` can reach:
    ``reach`` lists the elements and values of each kind and field. A model knows no
    more, so its document allows to ask for what the campaigns of another one reach.
    ``elements`` has all elements of the kinds that the campaigns change.
    """
    from netlab_model import model_document

    if not time.value_sources:
        return None
    reach: dict[tuple[str, str], tuple[set[str], set[str]]] = {}
    for campaign in time.campaigns:
        for target in campaign.targets:
            kind, row = time.targets[target].kind, time.targets[target].row
            for i, value in campaign.set:
                field = time.fields[i]
                elements, values = reach.setdefault((kind, field.name), (set(), set()))
                elements.add(model.tables()[kind].addresses[row])
                values.add(json.dumps(field.values[value], default=_plain))
    return {
        "question": name,
        "horizon": float(time.horizon),
        "reach": reach,
        "elements": _elements(model, {kind for kind, _ in reach}),
        "draws": _draws(model, time, None),
        "model": json.dumps(model_document(model), default=_plain),
    }


def _plain(value: Any) -> Any:
    return dict(value) if isinstance(value, Mapping) else float(value)


def _asked(
    entry: Object, reach: Mapping[tuple[str, str], Any]
) -> tuple[Model, TimeRequest]:
    """Ask a question as if its campaigns could reach all of ``reach``."""
    from netlab_model import ask, build_model

    document = json.loads(entry["model"])
    tables = build_model(document).tables()
    known = {kind: set(tables[kind].addresses) for kind, _ in reach}
    steps = max(len(values) for _, values in reach.values())
    plan = "every-value"
    document.setdefault("maintenance", {})[plan] = {"duration": 1, "phases": []}
    # The own campaigns stay, since other questions can name them.
    campaigns = {
        f"{plan}-{i}-{step}": {
            "select": {kind: sorted(found)},
            "set": {field: json.loads(value)},
            "start": entry["horizon"] * step / 2 ** steps.bit_length(),
            "via": [plan],
            "stages": [{"first": "100%", "order": ["name"]}],
        }
        for i, ((kind, field), (elements, values)) in enumerate(sorted(reach.items()))
        if (found := elements & known[kind])
        for step, value in enumerate(sorted(values))
    }
    question = document
    for part in entry["question"].split("/"):
        question = question["questions"][part]
    question["campaigns"] = list(campaigns)
    document["campaigns"] |= campaigns
    model = build_model(document)
    time = ask(model, entry["question"]).time
    assert time is not None
    return model, time


_OTHER_VALUES = "different failures by value"


def _draw_difference(before: Iterable[str], after: Iterable[str]) -> str | None:
    """Name the difference of two records of draws.

    Elements that fail each by itself have one record. A pick or modes can give the
    same odds in several ways, and these are not matched with each other.
    """
    before, after = list(before), list(after)
    if before == after:
        return None
    for entry in {*before} ^ {*after}:
        *_, law = json.loads(entry)
        if len(law) > 1 or any(item[0] == "pick" for _, picks in law for item in picks):
            return (
                "the sets that pick elements or the modes of failures by value are "
                "written in another way, and equal odds are not recognized"
            )
    return _OTHER_VALUES


def _same_groups(*asked: tuple[Model, TimeRequest]) -> bool:
    """Whether what the values can break takes the same equipment with it.

    An element that only one network has must take nothing that both have.
    """
    every = [_elements(model, _KINDS) for model, _ in asked]
    shared = every[0] & every[1]
    old, new = (
        failure_spread(
            model,
            value_failure_rows(time),
            any(source.expand_groups for source in time.value_sources),
        )
        for model, time in asked
    )
    alone: Object = {"group": frozenset(), "fallen": frozenset(), "holders": {}}
    return all(
        same_spread(old.get(name, alone), new.get(name, alone), shared)
        for name in old.keys() | new.keys()
    )


def value_failure_difference(before: Object | None, after: Object | None) -> str | None:
    """Say why two runs do not have the same failures by value, or give None.

    If the campaigns reach other elements or set other values, Model is asked for the
    failures of both models at all of them. An element that one network does not have
    is no difference, unless it changes the odds of the others or fails with them.
    """
    if before is None or after is None:
        return None if before is after else _OTHER_VALUES
    if all(before[part] == after[part] for part in ("reach", "elements")):
        # The caller compares the groups, since both runs know the same elements.
        return _draw_difference(before["draws"], after["draws"])
    from netlab_model import Refused

    def picks(entry: Object) -> list[str]:
        return [draw for draw in entry["draws"] if '["pick", ' in draw]

    # Among other elements, a pick has other odds for each.
    if why := _draw_difference(picks(before), picks(after)):
        return why
    reach = {
        key: tuple(a | b for a, b in zip(*found, strict=True))
        for key in before["reach"].keys() | after["reach"].keys()
        if (found := [e["reach"].get(key, (set(), set())) for e in (before, after)])
    }
    try:
        asked = [_asked(entry, reach) for entry in (before, after)]
    except Refused as error:
        return f"failures by value cannot be compared: {error.refusals[0].message}"
    kinds = {kind for kind, _ in reach}
    old, new = (_elements(model, kinds) for model, _ in asked)
    first, second = (_draws(*item, old & new) for item in asked)
    if why := _draw_difference(first, second):
        return why
    if not _same_groups(*asked):
        return f"{_OTHER_VALUES}: other elements fail together"
    return None
