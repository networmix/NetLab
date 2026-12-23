"""Model-derived identities for the independent network action of each cause."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from fractions import Fraction
from functools import cached_property
from hashlib import sha256
from json import dumps
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import unquote

if TYPE_CHECKING:
    from netlab_model import Model
    from netlab_model._consequences import Consequences, Picked
    from netlab_model._link_directions import LinkDirections, SelectedDirections

    from ._screen_data import Object, Observation
    from ._view_graph import WireKey


_Loss = tuple[Fraction, Fraction]
_Action = tuple[tuple[int, ...], dict[int, _Loss]]
_ONE = Fraction(1)
_ZERO = Fraction()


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
    return unquote(cause_address(cause)) or "Unnamed element"


def member_label(member: Object) -> str:
    return member.get("label") or cause_label(member["cause"])


def _place_labels(addresses: Sequence[str]) -> dict[str, str]:
    from ._map import labels

    return dict(zip(addresses, labels([unquote(a) for a in addresses]), strict=True))


def _pair_label(a: str, b: str, names: dict[str, str]) -> str:
    shown = (names[a], names[b])
    if a != b and shown[0] == shown[1]:
        shown = unquote(a), unquote(b)
    return " – ".join(sorted(shown))


def _selection_label(value: object) -> str:
    if isinstance(value, Mapping):
        return " and ".join(_selection_label(v) for v in value.values())
    if isinstance(value, (tuple, list)):
        choices = [_selection_label(v) for v in value]
        if len(choices) > 1:
            return f"{', '.join(choices[:-1])} or {choices[-1]}"
        return "".join(choices)
    return unquote(str(value))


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
                label = (
                    _selection_label(name)
                    if name
                    else _selection_label(match)
                    if match
                    else f"{selector} {_selection_label(rule[selector])}"
                    if selector
                    else unquote(path)
                )
                pick = next(
                    (
                        f"{key} {rule[key]}"
                        for key in ("any", "probability")
                        if key in rule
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
        options = facts.get(path, {(unquote(path), "", True)})
        count = " or ".join(sorted({pick for _, pick, _ in options if pick}))
        selectors = " / ".join(sorted({label for label, _, _ in options}))
        numbered = count and not any(named for _, _, named in options)
        labels[path] = f"{selectors}, {count}" if numbered else selectors
        counts[path] = "" if numbered else count
        duplicates[labels[path]].append(path)
    for paths in duplicates.values():
        if len({counts[path] for path in paths}) > 1:
            for path in paths:
                if counts[path]:
                    labels[path] += f", {counts[path]}"
    repeated = Counter(labels.values())
    for path, label in labels.items():
        if repeated[label] > 1:
            labels[path] = f"{label} · {path}"
    return labels


def combination_groups(row: Observation, indices: tuple[int, ...]) -> dict[str, Object]:
    if row.group_keys:
        return {row.group_keys[i]: row.causes[i] for i in indices}
    return {object_key(row.causes[i]): row.causes[i] for i in indices}


def attribution_weights(
    row: Observation,
) -> tuple[tuple[tuple[int, ...], Fraction], ...] | None:
    if row.cause_weights is not None:
        return row.cause_weights
    # A legacy answer lists the union of causes in each case. With one draw
    # that union is exact. A non-healthy case with just one group can only
    # contain nonempty combinations from that group.
    if row.causes and (
        (row.weight_kind == "occurrences" and row.weight == 1)
        or (not row.healthy and len(set(row.group_keys)) == 1)
    ):
        return ((tuple(range(len(row.causes))), row.weight),)
    return None


def member_length(members: Object) -> Fraction | None:
    lengths = [member["length_km"] for member in members.values()]
    if not lengths or None in lengths:
        return None
    return sum(map(Fraction, lengths), Fraction())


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
        return next(iter(members.values()))["cause"]["failure"]
    suffix = f" and {len(names) - 3} more" if len(names) > 3 else ""
    return ", ".join(names[:3]) + suffix


def group_id(action: object) -> str:
    return "failure-group:" + sha256(object_key(action).encode()).hexdigest()


def _whole_holders(
    effects: dict[int, _Loss],
    parent_of: Callable[[int], int],
    children: Mapping[int, Sequence[int]],
    align: Callable[[int, int, _Loss], _Loss | None] | None = None,
) -> dict[int, _Loss]:
    """Promote uniform effects up the holding tree until no whole holder is left."""
    remaining = dict(effects)
    pending = {parent for child in effects if (parent := parent_of(child)) >= 0}
    while pending:
        parent = pending.pop()
        siblings = children[parent]
        if any(child not in remaining for child in siblings):
            continue
        aligned = [
            remaining[child]
            if align is None
            else align(parent, child, remaining[child])
            for child in siblings
        ]
        loss = aligned[0]
        if loss is None or any(other != loss for other in aligned[1:]):
            continue
        for child in siblings:
            del remaining[child]
        remaining[parent] = loss
        above = parent_of(parent)
        if above >= 0:
            pending.add(above)
    return remaining


class FailureGroups:
    """Resolve each distinct recorded cause against the checked effective Model."""

    def __init__(self, model: Model | None) -> None:
        self.model = model
        self.groups: dict[str, Object] = {}
        self.cache: dict[tuple[str, bool], str] = {}
        self.policies: dict[str, bool] = {}
        self._physical_actions: dict[tuple[str, tuple[int, ...]], _Action] = {}
        self._action_keys: dict[
            tuple[
                str,
                str | None,
                tuple[int, ...],
                tuple[tuple[int, _Loss], ...],
            ],
            str,
        ] = {}
        self._locations: dict[int, tuple[tuple[str, str], ...]] = {}
        self._wires: dict[int, WireKey] = {}
        self._wire_labels: dict[
            int,
            tuple[tuple[tuple[str, str], tuple[str, str]], tuple[Fraction, Fraction]],
        ] = {}

    @cached_property
    def consequences(self) -> Consequences:
        from netlab_model._consequences import Consequences

        assert self.model is not None
        return Consequences(self.model)

    @cached_property
    def directions(self) -> LinkDirections:
        from netlab_model._link_directions import LinkDirections

        assert self.model is not None
        return LinkDirections(self.model.links, self.model.nodes)

    @cached_property
    def selected_directions(self) -> SelectedDirections:
        from netlab_model._link_directions import SelectedDirections

        assert self.model is not None
        return SelectedDirections(self.model.links, self.model.nodes)

    @cached_property
    def _node_parents(self):
        from netlab_model import ReferenceColumn

        assert self.model is not None
        return cast(ReferenceColumn, self.model.nodes.column("holder")).targets

    @cached_property
    def _wire_parents(self):
        from netlab_model import NumericColumn

        assert self.model is not None
        return cast(NumericColumn, self.model.links.column("held_by")).ints

    def _align_loss(self, holder: int, child: int, loss: _Loss) -> _Loss | None:
        from netlab_model import Place, Refused

        if loss[0] == loss[1]:
            return loss
        try:
            reversed_ends = self.directions.align(
                holder, child, Place("<failure group>")
            )
        except Refused:
            return None
        return (loss[1], loss[0]) if reversed_ends else loss

    def expands(self, study: str | None) -> bool:
        if study is None or self.model is None:
            return False
        if study not in self.policies:
            from netlab_model import Refused, State

            failures = self.model.failures
            try:
                rows = failures.rows(study)
            except Refused:
                self.policies[study] = False
            else:
                flag = failures.column("expand_groups")
                self.policies[study] = len(rows) == 1 and (
                    flag.state[int(rows[0])] == State.STATED
                    and bool(flag.value_at(int(rows[0])))
                )
        return self.policies[study]

    def _wire(self, row: int) -> WireKey:
        assert self.model is not None
        if row not in self._wires:
            self._wires[row] = (
                self.model.links.addresses[row],
                *self.directions.names(row),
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
        left, right = (self._places(node) for node in self.directions.rows(row))
        for a, b in zip(left, right, strict=False):
            if a[1] != b[1]:
                return (a, b) if a < b else (b, a)
        a, b = left[-1], right[-1]
        return (a, b) if a <= b else (b, a)

    def _describe(
        self, nodes: tuple[str, ...], affected: dict[int, tuple[Fraction, Fraction]]
    ) -> list[str]:
        from netlab_model._link_directions import pair

        if self.model is None:
            return []
        capacities: dict[tuple[tuple[str, str], tuple[str, str]], Fraction] = (
            defaultdict(Fraction)
        )
        for row, loss in affected.items():
            if row not in self._wire_labels:
                capacity = self.model.links.effective_at("capacity", row)
                left, right = (
                    pair(capacity[0], self.directions.names(row))
                    if capacity
                    else (1, 1)
                )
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

    def _identity(
        self,
        cause: Object,
        nodes: tuple[int, ...],
        affected: dict[int, _Loss],
    ) -> str:
        if not nodes and not affected:
            return group_id(("singleton", cause))
        signature = (
            cause["failure"],
            cause.get("effect"),
            nodes,
            tuple(affected.items()),
        )
        saved = self._action_keys.get(signature)
        if saved is not None:
            return saved
        assert self.model is not None
        devices = _whole_holders(
            {
                node: (_ONE, _ONE)
                for node in nodes
                if node not in self.consequences.children
            },
            lambda row: int(self._node_parents[row]),
            self.consequences.children,
        )
        held = _whole_holders(
            affected,
            lambda row: int(self._wire_parents[row]),
            self.consequences.held_links,
            self._align_loss,
        )
        action = []
        for row, loss in held.items():
            address, a, b = self._wire(row)
            rates = loss if a <= b else loss[::-1]
            action.append((address, min(a, b), max(a, b), *map(str, rates)))
        hosts = sorted(self.model.nodes.addresses[node] for node in devices)
        key = group_id((cause["failure"], cause.get("effect"), hosts, sorted(action)))
        self._action_keys[signature] = key
        return key

    def add(self, cause: Object, *, expand: bool) -> str:
        item_key = object_key(cause)
        if (item_key, expand) in self.cache:
            return self.cache[item_key, expand]
        nodes: tuple[int, ...] = ()
        affected: dict[int, _Loss] = {}
        member = {"cause": cause, "ref": None, "length_km": None}
        if self.model is not None:
            nodes, affected = self._action(cause, member, expand)
        key = self._identity(cause, nodes, affected)
        if key not in self.groups:
            addresses = (
                [self.model.nodes.addresses[node] for node in nodes]
                if self.model is not None
                else []
            )
            self.groups[key] = {
                "places": self._describe(tuple(addresses), affected),
                "nodes": addresses,
                "wires": sorted(list(self._wire(row)) for row in affected),
                "members": {},
            }
        self.groups[key]["members"][item_key] = member
        self.cache[item_key, expand] = key
        return key

    def _action(self, cause: Object, member: Object, expand: bool) -> _Action:
        from netlab_model import Refused
        from netlab_model._link_directions import DirectedFailure
        from netlab_model._records import Entry, Place

        assert self.model is not None
        model, element = self.model, cause["element"]
        effect = cause.get("effect")
        if not isinstance(element, dict) or effect not in {"down", "drop"}:
            return (), {}
        tables = {
            "node": "nodes",
            "physical": "physical",
            "domain": "domains",
            "link": "links",
        }
        kind = next((name for name in tables if name in element), None)
        if kind is None:
            return (), {}
        section = tables[kind]
        try:
            if kind == "link" and "ends" in element:
                rows = model.links.link_rows([(element["link"], *element["ends"])])
            elif kind == "link" and "to" in element:
                rows = model.links.link_rows(
                    [(element["link"], element["from"], element["to"])]
                )
            else:
                rows = model.tables()[section].rows(element[kind])
        except Refused:
            return (), {}
        if len(rows) != 1:
            return (), {}
        row = int(rows[0])
        target: int | DirectedFailure = row
        if kind == "link" and "from" in element:
            sender = element["from"]
            target = self.selected_directions.resolve(
                rows, Entry(sender, Place("<checked failure cause>")), sender
            )[row]
        self._member_address(member, section, row)
        member["direct"] = section == "links" or (
            section == "nodes" and not self.consequences.children.get(row)
        )
        return self._resolved((effect, (cause["failure"], section, target)), expand)

    def _member_address(self, member: Object, section: str, row: int) -> None:
        assert self.model is not None
        model = self.model
        if section == "links":
            member["ref"] = {"kind": "wire", "id": list(self._wire(row))}
            (_, a), (_, b) = self._pair(row)
            member["label"] = _pair_label(a, b, _place_labels([a, b]))
        elif section in {"nodes", "physical"}:
            member["ref"] = {
                "kind": "node" if section == "nodes" else section,
                "id": model.tables()[section].addresses[row],
            }
            if section == "physical":
                length = model.physical.effective_at("length", row)
                if length is not None:
                    value = cast(Any, length[0])
                    amount = Fraction(str(value) if isinstance(value, float) else value)
                    if getattr(model.units.length, "value", "km") == "m":
                        amount /= 1000
                    member["length_km"] = str(amount)

    def _resolved(self, picked: Picked, expand: bool) -> _Action:
        from netlab_model import Refused

        assert self.model is not None
        model = self.model
        effect, (_, section, target) = picked
        physical = (
            target
            if section == "physical" and isinstance(target, int) and not expand
            else None
        )
        family = self._physical_class(physical) if physical is not None else None
        if (
            family is not None
            and (saved := self._physical_actions.get((effect, family))) is not None
        ):
            return saved
        try:
            consequences = self.consequences.resolve((picked,), expand)
        except Refused:
            # A drop can be valid in a simultaneous case where a down
            # already removed every partially affected wire.
            return (), {}
        nodes = consequences.nodes if effect == "down" else consequences.drop_nodes
        full = consequences.links if effect == "down" else consequences.drop_links
        edges = consequences.edges if effect == "down" else consequences.drop_edges
        wires = self.consequences.forwarding_links(full)
        affected = {wire: (_ONE, _ONE) for wire in wires}
        losses: dict[int, int] = defaultdict(int)
        for wire, _, count in consequences.circuits:
            if self.consequences.forwards[wire]:
                losses[wire] += count
        for wire, count in losses.items():
            total = sum(group.count for group in model.links.circuit_carriers(wire))
            share = Fraction(count, total)
            affected[wire] = share, share
        for wire, sender in edges:
            if wire not in wires:
                left, right = affected.get(wire, (_ZERO, _ZERO))
                affected[wire] = (
                    (_ONE, right)
                    if sender == self.directions.rows(wire)[0]
                    else (left, _ONE)
                )
        action = nodes, affected
        if (
            physical is not None
            and (family := self._physical_class(physical)) is not None
        ):
            self._physical_actions[effect, family] = action
        return action

    def _inverse(self, group: Object, section: str) -> set[int] | None:
        """Find a superset of roots that can have one of the group's Model effects."""
        from netlab_model import ReferenceColumn, Refused
        from netlab_model._consequences import _PhysicalConsequences

        assert self.model is not None
        model = self.model
        nodes = set()
        for address in group.get("nodes", ()):
            try:
                nodes.update(map(int, model.nodes.rows(address)))
            except Refused:
                return set()
        pending = list(nodes)
        while pending:
            parent = int(self._node_parents[pending.pop()])
            if parent >= 0 and parent not in nodes:
                nodes.add(parent)
                pending.append(parent)
        if section == "nodes":
            return nodes
        wires = set()
        if group["wires"]:
            try:
                # Any equal action must affect this wire even when it also affects others.
                wires.update(
                    map(int, model.links.link_rows([tuple(group["wires"][0])]))
                )
            except Refused:
                return set()
        parents_by_wire = {
            child: holder
            for holder, children in self.consequences.held_links.items()
            for child in children
        }
        pending = list(wires)
        while pending:
            parent = parents_by_wire.get(pending.pop())
            if parent is not None and parent not in wires:
                pending.append(parent)
                wires.add(parent)
        if section == "links":
            # A node can have been taken down by a physical root or a domain only.
            return set() if nodes else wires
        physical = self.consequences.physical
        if physical is None:
            physical = self.consequences.physical = _PhysicalConsequences(model)
        locations = cast(
            ReferenceColumn, model.nodes.effective("location").value
        ).targets
        roots = {int(locations[node]) for node in nodes if locations[node] >= 0}
        for wire in wires:
            roots.update(map(int, physical.runs.targets_at(wire)))
        pending = list(roots)
        segments = model.physical.relation("segments")
        while pending:
            row = pending.pop()
            before = (
                int(physical.parents[row]),
                int(physical.ends.first[row]),
                int(physical.ends.second[row]),
                *map(int, segments.targets_at(row)),
                *(
                    child
                    for child in physical.children.get(row, ())
                    if row in physical.course_children and physical.has_ends[child]
                ),
            )
            for candidate in before:
                if candidate >= 0 and candidate not in roots:
                    roots.add(candidate)
                    pending.append(candidate)
        return roots

    def _physical_class(self, row: int) -> tuple[int, ...] | None:
        # A leaf with no direct effect can only act through its courses. Roots
        # of this form with the same courses send the same pending rows to Model.
        physical = self.consequences.physical
        if physical is None or (
            row in physical.children
            or row in physical.end_a
            or row in physical.end_b
            or row in physical.devices
            or row in physical.wires
            or int(physical.parents[row]) in physical.course_children
        ):
            return None
        courses = physical.courses.get(row)
        return tuple(courses) if courses else None

    def complete(
        self,
        key: str,
        group: Object,
        question: str,
        study: str | None,
        observed: Object,
    ) -> Object:
        """Read the declared population for an action, including unobserved elements."""
        from netlab_model import Refused
        from netlab_model._answers import _Projector
        from netlab_model._studies import _chosen, plans

        if self.model is None or not (group["wires"] or group.get("nodes")):
            return dict(observed)
        model = self.model
        try:
            rows = model.questions.rows(question)
        except Refused:
            return dict(observed)
        if len(rows) != 1:
            return dict(observed)
        planned = plans(
            model.failures, model._failure_records, "questions", int(rows[0])
        )
        kinds = {
            (member["cause"]["failure"], member["cause"].get("effect"))
            for member in group["members"].values()
        }
        result = dict(observed)
        projector = _Projector(model)
        for plan in planned:
            if plan.name != study:
                continue
            inverse: dict[str, set[int] | None] = {}
            matches: dict[tuple[str, str, tuple[int, ...]], bool] = {}
            for mode in plan.modes:
                for item in mode.sets:
                    pick = item.pick
                    effect = pick.effect or mode.effect
                    if (item.name, effect) not in kinds or not mode.weight:
                        continue
                    section = pick.kind
                    if section not in inverse:
                        inverse[section] = (
                            None
                            if plan.expand_groups or section == "domains"
                            else self._inverse(group, section)
                        )
                    candidates = inverse[section]
                    positions = (
                        index
                        for index, row in enumerate(pick.pool)
                        if candidates is None or int(row) in candidates
                    )
                    for position in positions:
                        (picked,) = _chosen(item, (position,), mode.effect)
                        row = int(pick.pool[position])
                        raw = projector.cause(picked)
                        item_key = object_key(raw)
                        if item_key in result:
                            continue
                        family = (
                            self._physical_class(row)
                            if section == "physical" and not plan.expand_groups
                            else None
                        )
                        tag = (
                            (item.name, effect, family) if family is not None else None
                        )
                        found = matches.get(tag) if tag is not None else None
                        if found is None:
                            found = (
                                self._identity(
                                    raw, *self._resolved(picked, plan.expand_groups)
                                )
                                == key
                            )
                            if tag is not None:
                                matches[tag] = found
                        if found:
                            member = {"cause": raw, "ref": None, "length_km": None}
                            self._member_address(member, section, row)
                            result[item_key] = member
        return result


def population_stats(members: dict[str, str | None]) -> list[object]:
    length = (
        str(sum(map(Fraction, lengths), Fraction()))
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
    from netlab_model._answers import _Projector
    from netlab_model._studies import plans

    if model is None:
        return {}
    resolver = FailureGroups(model)
    projector = _Projector(model)
    members: dict[str, dict[str, dict[str, str | None]]] = {}
    planned = {}
    for (question, study), seen in contexts.items():
        context = object_key([question, study])
        population = members[context] = {
            key: {
                name: part["length_km"] for name, part in groups[key]["members"].items()
            }
            for key in seen
            if key in groups
        }
        if question not in planned:
            (row,) = model.questions.rows(question)
            planned[question] = plans(
                model.failures, model._failure_records, "questions", int(row)
            )
        for plan in planned[question]:
            if plan.name != study:
                continue
            classified: dict[tuple[str, str, tuple[int, ...]], str] = {}
            for mode in plan.modes:
                if not mode.weight:
                    continue
                for item in mode.sets:
                    pick = item.pick
                    effect = pick.effect or mode.effect
                    section = pick.kind
                    for row in map(int, pick.pool):
                        target = row if pick.directed is None else pick.directed[row]
                        selection = effect, (item.name, section, target)
                        raw = projector.cause(selection)
                        family = (
                            resolver._physical_class(row)
                            if section == "physical" and not plan.expand_groups
                            else None
                        )
                        tag = (
                            (item.name, effect, family) if family is not None else None
                        )
                        key = classified.get(tag) if tag is not None else None
                        if key is None:
                            key = resolver._identity(
                                raw, *resolver._resolved(selection, plan.expand_groups)
                            )
                            if tag is not None:
                                classified[tag] = key
                        item_key = object_key(raw)
                        values = population.setdefault(key, {})
                        if item_key not in values:
                            member: Object = {"length_km": None}
                            if section == "physical":
                                resolver._member_address(member, section, row)
                            values[item_key] = member["length_km"]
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
