"""Group the causes of failures by what each does to the network of the model."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from fractions import Fraction
from functools import cached_property
from hashlib import sha256
from json import dumps
from re import search
from typing import TYPE_CHECKING, Any, TypeVar, cast

from ._link_label import LinkLabels

if TYPE_CHECKING:
    from netlab_model import FailureAction, FailureChoice, Model

    from ._screen_data import Object, Observation
    from ._view_graph import WireKey


_Loss = tuple[Fraction, Fraction]
_LabelKey = TypeVar("_LabelKey")


def distinct_labels(labels: Mapping[_LabelKey, str]) -> dict[_LabelKey, str]:
    """Give each identity a unique label, reserving every literal caption."""
    used = set(labels.values())
    counts = Counter(labels.values())
    suffixes: dict[str, int] = defaultdict(int)
    names = {}
    for key, label in labels.items():
        name = label
        if counts[label] > 1:
            while name in used:
                suffixes[label] += 1
                name = f"{label} ({suffixes[label]})"
            used.add(name)
        names[key] = name
    return names


def object_key(value: object) -> str:
    return dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def cause_address(cause: Object) -> str:
    address = cause["element"]
    if isinstance(address, dict):
        pieces = [value for value in address.values() if isinstance(value, str)]
        if "ends" in address:
            pieces.extend(address["ends"])
        element = " · ".join(pieces)
    else:
        element = str(address)
    return element


def cause_label(cause: Object) -> str:
    return cause_address(cause) or "Unnamed element"


def failed_elements(causes: Iterable[Object]) -> str:
    """What fails, such as "3 links", for failures that have no name of their own."""
    words = {"node": "node", "link": "link", "physical": "physical element"}
    found = Counter(
        next((words[key] for key in words if key in cause["element"]), "element")
        for cause in causes
    )
    return " + ".join(
        f"{count} {word}{'' if count == 1 else 's'}"
        for word, count in sorted(found.items())
    )


def inline_rule(name: str) -> bool:
    return search(r"/modes/\[\d+\]/failures/\[\d+\]$", name) is not None


def failure_rule_labels(
    causes: Iterable[Object], facts: Mapping[str, tuple[str, str, bool]]
) -> dict[str, str]:
    """Name recorded inline rules by their given name or the elements they fail."""
    by_rule: dict[str, dict[str, Object]] = defaultdict(dict)
    for cause in causes:
        name = cause["failure"]
        if inline_rule(name):
            by_rule[name][object_key(cause["element"])] = cause
    labels = {}
    for name, members in by_rule.items():
        fact = facts.get(name)
        labels[name] = (
            fact[0] if fact and fact[2] else failed_elements(members.values())
        )
    return labels


def failure_label_fields(kinds: Sequence[str], labels: Mapping[str, str]) -> Object:
    """The words to show for a case and the rule addresses for an explanation."""
    if not labels:
        return {}
    return {
        "failure_label": ", ".join(
            dict.fromkeys(labels.get(name, name) for name in kinds)
        ),
        "failure_address": ", ".join(sorted(labels)),
    }


def member_label(member: Object) -> str:
    return member.get("label") or cause_label(member["cause"])


def _place_labels(addresses: Sequence[str]) -> dict[str, str]:
    from ._map import labels

    return dict(zip(addresses, labels(addresses), strict=True))


def _pair_label(a: str, b: str, names: dict[str, str]) -> str:
    shown = (names[a], names[b])
    if a != b and shown[0] == shown[1]:
        shown = a, b
    return " – ".join(sorted(shown))


def _selection_label(value: object, *, conjunction: str = "or") -> str:
    if isinstance(value, Mapping):
        return " and ".join(_selection_label(v) for v in value.values())
    if isinstance(value, (tuple, list)):
        choices = [_selection_label(v) for v in value]
        if len(choices) > 1:
            return f"{', '.join(choices[:-1])} {conjunction} {choices[-1]}"
        return "".join(choices)
    return str(value)


def failure_kind_facts(model: Model | None) -> dict[str, tuple[str, str, bool]]:
    """Read inline rule labels from the checked effective failure table."""
    from netlab_model import State

    if model is None:
        return {}
    facts = {}
    table = model.failures
    selectors = ("nodes", "links", "physical", "domains")
    modes = table.column("modes")
    for row, address in enumerate(table.addresses):
        if modes.state[row] != State.STATED:
            continue
        for index, mode in enumerate(
            cast("Sequence[Mapping[str, Any]]", modes.value_at(row))
        ):
            for position, rule in enumerate(mode["failures"]):
                if not isinstance(rule, Mapping):
                    continue
                path = f"{address}/modes/[{index}]/failures/[{position}]"
                name = rule.get("name") or mode.get("name")
                match = rule.get("match")
                selector = next((key for key in selectors if key in rule), None)
                select_all = rule.get("any") == "all"
                if name:
                    label = _selection_label(name)
                elif match:
                    criteria = _selection_label(match)
                    label = f"all matching {criteria}" if select_all else criteria
                elif selector:
                    targets = rule[selector]
                    conjunction = "and" if select_all else "or"
                    target_label = _selection_label(targets, conjunction=conjunction)
                    label = f"{selector} {target_label}"
                    if select_all and not (
                        isinstance(targets, (tuple, list)) and len(targets) > 1
                    ):
                        label = f"all {label}"
                else:
                    label = path
                pick = next(
                    (
                        f"{key} {rule[key]}"
                        for key in ("any", "probability")
                        if key in rule and not (key == "any" and select_all)
                    ),
                    "",
                )
                facts[path] = label, pick, bool(name)
    return facts


def failure_kind_labels(
    recorded: Sequence[Mapping[str, tuple[str, str, bool]]],
    kinds: set[str],
) -> dict[str, str]:
    facts: dict[str, set[tuple[str, str, bool]]] = defaultdict(set)
    for row in recorded:
        for path, fact in row.items():
            facts[path].add(fact)
    labels, counts = {}, {}
    duplicates: dict[str, list[str]] = defaultdict(list)
    for path in sorted(kinds | facts.keys()):
        fallback = "Unnamed failure" if inline_rule(path) else path
        options = facts.get(path, {(fallback, "", True)})
        count = " or ".join(sorted({pick for _, pick, _ in options if pick}))
        selectors = " / ".join(
            sorted(
                {
                    fallback if label == path and not named else label
                    for label, _, named in options
                }
            )
        )
        numbered = count and not any(named for _, _, named in options)
        labels[path] = f"{selectors}, {count}" if numbered else selectors
        counts[path] = "" if numbered else count
        duplicates[labels[path]].append(path)
    for paths in duplicates.values():
        if len({counts[path] for path in paths}) > 1:
            for path in paths:
                if counts[path]:
                    labels[path] += f", {counts[path]}"
    return distinct_labels(labels)


def combination_groups(row: Observation, indices: tuple[int, ...]) -> dict[str, Object]:
    if row.group_keys:
        return {row.group_keys[i]: row.causes[i] for i in indices}
    return {object_key(row.causes[i]): row.causes[i] for i in indices}


def combinations(
    row: Observation,
) -> Iterator[tuple[tuple[int, ...], list[str], dict[str, Object], Fraction]]:
    """Each recorded combination: its causes, their failures and groups, its weight."""
    for indices, weight in row.cause_weights or ():
        failures = sorted({row.causes[i]["failure"] for i in indices})
        yield indices, failures, combination_groups(row, indices), weight


def member_length(members: Object) -> Fraction | None:
    from netlab_model import read_fraction

    lengths = [member["length_km"] for member in members.values()]
    if not lengths or None in lengths:
        return None
    return sum(map(read_fraction, lengths), Fraction())


def failed_part(cause: Object, group: Object | None) -> str:
    """What a failure takes down, whichever rule of the model took it down.

    A group belongs to one rule. An element can fail by itself in one rule and
    together with others in another.
    """
    element = cause["element"]
    if group is None or not (group["nodes"] or group["wires"]):
        return object_key(element)
    ends = (
        [element.get(key) for key in ("from", "to")]
        if isinstance(element, dict)
        else []
    )
    return object_key([cause["effect"], ends, group["nodes"], group["wires"]])


def size_note(
    sizes: Sequence[int],
    length: Fraction | None,
    failed: int = 0,
    *,
    varies: bool = False,
) -> str:
    """Say how large a group is and how much of it failed, as far as it is known."""
    parts = []
    if sizes:
        few, many = min(sizes), max(sizes)
        count = f"{few}" if few == many and not varies else f"{few} to {many}"
        parts.append(f"{count} element{'' if many == 1 else 's'}")
    if length is not None:
        digits = 0 if length >= 100 else 1 if length >= 10 else 2
        parts.append(f"{float(length):.{digits}f} km")
    if failed:
        parts.append(f"{failed} failed")
    return ", ".join(parts)


def caption(group: Object) -> str:
    members = group["members"]
    if len(members) == 1:
        (member,) = members.values()
        if member.get("direct", True) or not group["places"]:
            return member_label(member)
    names = group["places"]
    if not names:
        return failed_elements(member["cause"] for member in members.values())
    suffix = f" and {len(names) - 3} more" if len(names) > 3 else ""
    return ", ".join(names[:3]) + suffix


def group_id(action: object) -> str:
    return "failure-group:" + sha256(object_key(action).encode()).hexdigest()


def _identity(cause: Mapping[str, object], action: FailureAction | None) -> str:
    if action is None or not (action.nodes or action.links):
        return group_id(("singleton", dict(cause)))
    links = [
        (name, left, right, str(a), str(b)) for name, left, right, a, b in action.links
    ]
    return group_id((cause["failure"], action.effect, action.nodes, links))


class FailureGroups:
    """Put recorded causes into groups by their failure, effect, nodes and links."""

    def __init__(self, model: Model | None) -> None:
        from netlab_model import FailureEffects

        self.model = model
        self.effects = FailureEffects(model) if model is not None else None
        self.groups: dict[str, Object] = {}
        self.cache: dict[tuple[str, bool], str] = {}
        self._locations: dict[int, tuple[tuple[str, str], ...]] = {}
        self._wires: dict[int, WireKey] = {}
        self._wire_labels: dict[
            int,
            tuple[tuple[tuple[str, str], tuple[str, str]], _Loss],
        ] = {}

    @cached_property
    def _labels(self) -> LinkLabels:
        return LinkLabels(self.model)

    def expands(self, study: str | None) -> bool:
        return self.effects is not None and self.effects.expands(study)

    def _wire(self, row: int) -> WireKey:
        assert self.model is not None and self.effects is not None
        if row not in self._wires:
            left, right = self.effects.ends(row)
            self._wires[row] = (
                self.model.links.addresses[row],
                self.model.nodes.addresses[left],
                self.model.nodes.addresses[right],
            )
        return self._wires[row]

    def _places(self, node: int) -> tuple[tuple[str, str], ...]:
        if node not in self._locations:
            from netlab_model import ReferenceColumn

            assert self.model is not None
            model = self.model
            location = cast(ReferenceColumn, model.nodes.effective("location").value)
            places: list[tuple[str, str]] = []
            for kind, table, row in (
                ("physical", model.physical, int(location.targets[node])),
                ("node", model.nodes, node),
            ):
                parents = cast(ReferenceColumn, table.column("holder")).targets
                lineage = []
                while row >= 0:
                    lineage.append((kind, table.addresses[row]))
                    row = int(parents[row])
                if kind == "node":
                    lineage = lineage[:-1]
                places.extend(reversed(lineage))
            places.append(("node", model.nodes.addresses[node]))
            self._locations[node] = tuple(places)
        return self._locations[node]

    def _pair(self, row: int) -> tuple[tuple[str, str], tuple[str, str]]:
        assert self.effects is not None
        left, right = (self._places(node) for node in self.effects.ends(row))
        for a, b in zip(left, right, strict=False):
            if a[1] != b[1]:
                return (a, b) if a < b else (b, a)
        a, b = left[-1], right[-1]
        return (a, b) if a <= b else (b, a)

    def _describe(
        self, nodes: tuple[str, ...], affected: dict[int, tuple[Fraction, Fraction]]
    ) -> list[str]:
        if self.effects is None:
            return []
        capacities: dict[tuple[tuple[str, str], tuple[str, str]], Fraction] = (
            defaultdict(Fraction)
        )
        for row, loss in affected.items():
            if row not in self._wire_labels:
                left, right = self.effects.capacities(row)
                self._wire_labels[row] = (
                    self._pair(row),
                    (Fraction(left), Fraction(right)),
                )
            ends, (left, right) = self._wire_labels[row]
            capacities[ends] += loss[0] * left + loss[1] * right
        if not capacities:
            return list(_place_labels(nodes).values())
        names = sorted({place[1] for ends in capacities for place in ends})
        shown = _place_labels(names)
        return [
            _pair_label(a[1], b[1], shown)
            for a, b in sorted(capacities, key=lambda ends: (-capacities[ends], ends))
        ]

    def _member(self, cause: Object, choice: FailureChoice | None) -> Object:
        from netlab_model import fraction_text

        member = {"cause": cause, "ref": None, "length_km": None}
        if choice is None:
            return member
        assert self.model is not None
        model, section, row = self.model, choice.section, choice.row
        if section == "links":
            member["ref"] = (
                {"kind": "wire", "id": list(self._wire(row))}
                if model.links.column("forwards").value_at(row)
                else {"kind": "link", "id": model.links.addresses[row]}
            )
            name, left, right = self._wire(row)
            label = self._labels.label(name, (left, right))
            if label == name and not self._labels.blocked(left, right):
                (_, a), (_, b) = self._pair(row)
                label = _pair_label(a, b, _place_labels([a, b]))
                if self._labels.parallel(left, right):
                    label = f"{label} · {name}"
            member["label"] = label
            member["direct"] = True
        elif section in {"nodes", "physical"}:
            member["ref"] = {
                "kind": "node" if section == "nodes" else section,
                "id": model.tables()[section].addresses[row],
            }
            if section == "physical":
                from netlab_model import model_number

                length = model.physical.value("length", row)
                if length is not None:
                    value = Fraction(model_number(cast(Any, length)))
                    if model.units.effective_length == "m":
                        value /= 1000
                    member["length_km"] = fraction_text(value)
                member["direct"] = False
            else:
                member["direct"] = bool(model.nodes.column("is_leaf").value_at(row))
        else:
            member["direct"] = False
        return member

    def describe_causes(self, causes: Sequence[Object], study: str | None) -> list[str]:
        """Name recorded causes using the same captions as Failures involved."""
        expand = self.expands(study)
        groups = [self.add(cause, expand=expand) for cause in causes]
        result = []
        for cause, key in zip(causes, groups, strict=True):
            element = cause["element"]
            effect = "drops traffic" if cause["effect"] == "drop" else "down"
            if "from" in element:
                effect += f" from {element['from']}"
                if "to" in element:
                    effect += f" to {element['to']}"
            result.append(f"{caption(self.groups[key])} {effect}")
        return result

    def add(self, cause: Object, *, expand: bool) -> str:
        item_key = object_key(cause)
        if (item_key, expand) in self.cache:
            return self.cache[item_key, expand]
        choice = (
            None
            if self.effects is None
            else self.effects.resolve(cause, expand_groups=expand)
        )
        action = None if choice is None else choice.action
        group = _identity(cause, action)
        if group not in self.groups:
            addresses: list[str] = []
            affected: dict[int, _Loss] = {}
            if action is not None and self.model is not None:
                addresses = [
                    self.model.nodes.addresses[row] for row in action.node_rows
                ]
                affected = {row: (left, right) for row, left, right in action.wire_rows}
            self.groups[group] = {
                "places": self._describe(tuple(addresses), affected),
                "nodes": addresses,
                "wires": sorted(list(self._wire(row)) for row in affected),
                "members": {},
            }
        self.groups[group]["members"][item_key] = self._member(cause, choice)
        self.cache[item_key, expand] = group
        return group

    def complete(
        self,
        key: str,
        group: Object,
        question: str,
        study: str | None,
        observed: Object,
    ) -> Object:
        """Add the elements that could fail like the observed ones of a group."""
        result = dict(observed)
        if self.effects is None or not (group["wires"] or group["nodes"]):
            return result
        cause = next(iter(group["members"].values()))["cause"]
        for choice in self.effects.choices(
            question, study, like=cause, include_zero=True
        ):
            raw = dict(choice.cause)
            if _identity(raw, choice.action) != key:
                continue
            item_key = object_key(raw)
            if item_key not in result:
                member = self._member(raw, choice)
                # The record supplies the direct flag for observed causes only.
                member.pop("direct", None)
                result[item_key] = member
        return result


def population_stats(members: dict[str, str | None]) -> list[object]:
    from netlab_model import fraction_text, read_fraction

    length = (
        fraction_text(sum(map(read_fraction, lengths), Fraction()))
        if members
        and len(lengths := [v for v in members.values() if v is not None])
        == len(members)
        else None
    )
    return [len(members), length, sha256(object_key(members).encode()).hexdigest()]


def failure_populations(
    model: Model | None,
    groups: Object,
    contexts: dict[tuple[str, str | None], set[str]],
) -> Object:
    """Classify each declared root once per plan, then retain compact population facts."""
    if model is None:
        return {}
    resolver = FailureGroups(model)
    effects = resolver.effects
    assert effects is not None
    members: dict[str, dict[str, dict[str, str | None]]] = {}
    for (question, study), seen in contexts.items():
        context = object_key([question, study])
        population = members[context] = {
            key: {
                name: part["length_km"] for name, part in groups[key]["members"].items()
            }
            for key in seen
            if key in groups
        }
        identities: dict[tuple[str, FailureAction], str] = {}
        for choice in effects.choices(question, study, include_zero=True):
            raw = dict(choice.cause)
            action = choice.action
            if action.nodes or action.links:
                identity = (raw["failure"], action)
                key = identities.get(identity)
                if key is None:
                    key = identities[identity] = _identity(raw, action)
            else:
                key = _identity(raw, action)
            item_key = object_key(raw)
            values = population.setdefault(key, {})
            if item_key not in values:
                values[item_key] = (
                    resolver._member(raw, choice)["length_km"]
                    if choice.section == "physical"
                    else None
                )
    results = {
        context: {key: population_stats(values) for key, values in by_group.items()}
        for context, by_group in members.items()
    }
    by_key: dict[str, list[str]] = defaultdict(list)
    for context, populations in results.items():
        for key in populations:
            by_key[key].append(context)
    differing = {
        key: {context: members[context][key] for context in present}
        for key, present in by_key.items()
        if len(present) > 1
        and len({results[context][key][2] for context in present}) > 1
    }
    return {"contexts": results, "overlaps": differing}
