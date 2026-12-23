"""Model-derived identities for the independent network action of each cause."""

from __future__ import annotations

from collections import defaultdict
from fractions import Fraction
from functools import cached_property
from hashlib import sha256
from json import dumps
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from netlab_model import Model
    from netlab_model._consequences import Consequences
    from netlab_model._link_directions import LinkDirections, SelectedDirections

    from ._screen_data import Object, Observation
    from ._view_graph import WireKey


def object_key(value: object) -> str:
    return dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def cause_label(cause: Object) -> str:
    address = cause["element"]
    if isinstance(address, dict):
        pieces = [value for value in address.values() if isinstance(value, str)]
        if "ends" in address:
            pieces.extend(address["ends"])
        element = " · ".join(pieces)
    else:
        element = str(address)
    return f"{cause['failure']} · {element}" if element else cause["failure"]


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


def caption(group: Object) -> str:
    members = group["members"]
    if len(members) == 1:
        return cause_label(next(iter(members.values()))["cause"])
    names = group["places"]
    if not names:
        return next(iter(members.values()))["cause"]["failure"]
    suffix = f" and {len(names) - 3} more" if len(names) > 3 else ""
    return ", ".join(names[:3]) + suffix


def group_id(action: object) -> str:
    return "failure-group:" + sha256(object_key(action).encode()).hexdigest()


class FailureGroups:
    """Resolve each distinct recorded cause against the checked effective Model."""

    def __init__(self, model: Model | None) -> None:
        self.model = model
        self.groups: dict[str, Object] = {}
        self.cache: dict[tuple[str, bool], str] = {}
        self.policies: dict[str, bool] = {}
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
            if a != b:
                return (a, b) if a < b else (b, a)
        a, b = left[-1], right[-1]
        return (a, b) if a <= b else (b, a)

    def _describe(
        self, nodes: tuple[str, ...], affected: dict[int, tuple[Fraction, Fraction]]
    ) -> list[str]:
        from netlab_model._link_directions import pair

        from ._map import labels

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
            return list(nodes)
        names = sorted({place[1] for ends in capacities for place in ends})
        shown = dict(zip(names, labels(names), strict=True))
        return [
            " – ".join(sorted((shown[a[1]], shown[b[1]])))
            for a, b in sorted(capacities, key=lambda ends: (-capacities[ends], ends))
        ]

    def add(self, cause: Object, *, expand: bool) -> str:
        item_key = object_key(cause)
        if (item_key, expand) in self.cache:
            return self.cache[item_key, expand]
        nodes: tuple[str, ...] = ()
        affected: dict[int, tuple[Fraction, Fraction]] = {}
        member = {"cause": cause, "ref": None, "length_km": None}
        if self.model is not None:
            nodes, affected = self._action(cause, member, expand)
        action = []
        for row, loss in affected.items():
            address, a, b = self._wire(row)
            rates = loss if a <= b else loss[::-1]
            action.append((address, min(a, b), max(a, b), *map(str, rates)))
        key = group_id(
            (cause["failure"], cause.get("effect"), nodes, sorted(action))
            if nodes or action
            else ("singleton", cause)
        )
        if key not in self.groups:
            self.groups[key] = {
                "places": self._describe(nodes, affected),
                "wires": sorted(list(self._wire(row)) for row in affected),
                "members": {},
            }
        self.groups[key]["members"][item_key] = member
        self.cache[item_key, expand] = key
        return key

    def _action(
        self, cause: Object, member: Object, expand: bool
    ) -> tuple[tuple[str, ...], dict[int, tuple[Fraction, Fraction]]]:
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
        if kind == "link":
            member["ref"] = {"kind": "wire", "id": list(self._wire(row))}
            if "from" in element:
                sender = element["from"]
                target = self.selected_directions.resolve(
                    rows, Entry(sender, Place("<checked failure cause>")), sender
                )[row]
        elif kind in {"node", "physical"}:
            member["ref"] = {"kind": kind, "id": model.tables()[section].addresses[row]}
            if kind == "physical":
                length = model.physical.effective_at("length", row)
                if length is not None:
                    value = cast(Any, length[0])
                    amount = Fraction(str(value) if isinstance(value, float) else value)
                    if getattr(model.units.length, "value", "km") == "m":
                        amount /= 1000
                    member["length_km"] = str(amount)

        try:
            consequences = self.consequences.resolve(
                ((effect, (cause["failure"], section, target)),), expand
            )
        except Refused:
            # A drop can be valid in a simultaneous case where a down
            # already removed every partially affected wire.
            return (), {}
        nodes = consequences.nodes if effect == "down" else consequences.drop_nodes
        full = consequences.links if effect == "down" else consequences.drop_links
        edges = consequences.edges if effect == "down" else consequences.drop_edges
        wires = self.consequences.forwarding_links(full)
        affected = {wire: (Fraction(1), Fraction(1)) for wire in wires}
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
                left, right = affected.get(wire, (Fraction(), Fraction()))
                affected[wire] = (
                    (Fraction(1), right)
                    if sender == self.directions.rows(wire)[0]
                    else (left, Fraction(1))
                )
        return tuple(sorted(model.nodes.addresses[node] for node in nodes)), affected
