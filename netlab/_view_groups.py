"""Group frames and parallel wires from the model's declared families."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from fractions import Fraction
from typing import TYPE_CHECKING, cast

from .results import Quantity

if TYPE_CHECKING:
    from ._view_graph import CaseState, Frame, WireKey
    from .topology import Topology, _WireTable

# The branch holder, or the holder and the family pattern, and the node's site.
GroupKey = tuple[str | None, str | None, str | None]
_KEY_FIELDS = ("holder", "family", "site")


def group_json(key: GroupKey | None) -> dict | None:
    return None if key is None else dict(zip(_KEY_FIELDS, key, strict=True))


def _pair(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a <= b else (b, a)


class Groups:
    """Group keys of leaf nodes and the model's parallel wires and carriers.

    A leaf node's key is its nearest holder that is itself a family member,
    otherwise its own family of two or more members within its holder, and
    its site in either case. Families come from the model's tables, never
    from address text.
    """

    def __init__(self, base: Topology) -> None:
        from netlab_model import CoordinateKind

        table = cast("_WireTable", base.wires).model.nodes
        coordinates = table.coordinates
        families = table.families
        family = cast("list[int]", coordinates.family.tolist())
        member = cast(
            "list[bool]",
            (coordinates.coord_kind != CoordinateKind.NONE).any(axis=1).tolist(),
        )
        sizes = Counter(family)
        rows = {address: row for row, address in enumerate(table.addresses)}
        branches: dict[str, str | None] = {}

        def branch(holder: str | None) -> str | None:
            """Find the nearest holder that is a family member, once per holder."""
            path = []
            while holder is not None and holder not in branches:
                if member[rows[holder]]:
                    branches[holder] = holder
                    break
                path.append(holder)
                holder = base.nodes[holder].holder
            found = None if holder is None else branches[holder]
            branches.update(dict.fromkeys(path, found))
            return found

        self.key: dict[str, GroupKey] = {}
        for address, node in base.nodes.items():
            if not node.is_leaf:
                continue
            holder = branch(node.holder)
            row = rows[address]
            if holder is not None:
                self.key[address] = holder, None, node.site
            elif sizes[family[row]] > 1:
                pattern = families[family[row]].pattern
                self.key[address] = node.holder, pattern, node.site
        self.members = Counter(self.key.values())

        wires: dict[tuple[str, str], list[WireKey]] = {}
        for key in base.wires:
            wires.setdefault(_pair(key[1], key[2]), []).append(key)
        self.wires = {
            pair: tuple(keys) for pair, keys in wires.items() if len(keys) > 1
        }
        carriers: dict[tuple[str, str], list[str]] = {}
        for address, item in base.physical.items():
            if item.ends is not None:
                carriers.setdefault(_pair(*item.ends), []).append(address)
        self.carriers = {
            pair: tuple(items) for pair, items in carriers.items() if len(items) > 1
        }

    def parse(self, value: object) -> GroupKey:
        """Read a group key from JSON; only keys of this model are accepted."""
        if not isinstance(value, Mapping) or set(value) != set(_KEY_FIELDS):
            raise ValueError("A group key needs holder, family and site")
        key = cast(GroupKey, tuple(value[name] for name in _KEY_FIELDS))
        if not all(part is None or isinstance(part, str) for part in key):
            raise ValueError("Group key parts must be text or null")
        if key not in self.members:
            raise ValueError("Group is absent from the checked topology")
        return key

    def frame(
        self,
        base: Topology,
        frame: Frame,
        state: CaseState | None,
        loads: Mapping | None,
    ) -> tuple[list[dict], list[dict], dict[str, list[dict]]]:
        """Summarize a frame's groups, parallels and node links to other groups.

        Member and parallel totals count the whole model. Every other count
        describes the frame's shown nodes and wires. Without a case, the case
        counts are null. ``loads`` are the selected scope's direction loads;
        without them ``loaded`` is null. A group's components are those of
        the shown logical graph, failed wires included, that hold its members.
        """
        visible = frame.visible

        def shown(kind: str, table: Iterable) -> Iterable:
            return table if visible is None else visible[kind]

        def states(wires: list[WireKey]) -> dict:
            if state is None:
                return {"down": None, "partial": None}
            return {
                "down": sum(wire in state.down for wire in wires),
                "partial": sum(wire in state.partial for wire in wires),
            }

        loaded: dict[WireKey, None] = {}

        def counts(wires: list[WireKey]) -> dict:
            view = {"wires": len(wires), **states(wires)}
            if state is None:
                view.update(affected=None, causes=None)
            else:
                named = state.cause_refs
                view["affected"] = sum(
                    ("wire", wire) in state.affected for wire in wires
                )
                view["causes"] = sum(("wire", wire) in named for wire in wires)
            view["loaded"] = (
                None if loads is None else sum(wire in loaded for wire in wires)
            )
            return view

        # One union-find over the shown logical graph gives every group's components.
        parent: dict[str, str] = {}

        def root(node: str) -> str:
            parent.setdefault(node, node)
            while parent[node] != node:
                grandparent = parent[parent[node]]
                parent[node] = grandparent
                node = grandparent
            return node

        # Shown members, wires inside, and wires to each other group or node.
        groups: dict[GroupKey, tuple[list[str], list[WireKey], dict]] = {}
        for address in shown("node", base.nodes):
            key = self.key.get(address)
            if key is not None:
                groups.setdefault(key, ([], [], {}))[0].append(cast(str, address))
        # Each node's wires to every group other than its own.
        links: dict[str, dict[GroupKey, list[WireKey]]] = {}
        logical: dict[tuple[str, str], list[WireKey]] = {}
        for wire in shown("wire", base.wires):
            ends = wire[1:]
            parent[root(ends[0])] = root(ends[1])
            if loads is not None and any(
                loads[direction.load_key].amount
                for direction in base.wire_summary(wire).directions
            ):
                loaded[wire] = None
            keys = [self.key.get(end) for end in ends]
            if keys[0] is not None and keys[0] == keys[1]:
                groups[keys[0]][1].append(wire)
            else:
                for side, key in enumerate(keys):
                    other = keys[1 - side]
                    if key is not None:
                        target = other or ("node", ends[1 - side])
                        groups[key][2].setdefault(target, []).append(wire)
                    if other is not None:
                        links.setdefault(ends[side], {}).setdefault(other, []).append(
                            wire
                        )
            pair = _pair(*ends)
            if pair in self.wires:
                logical.setdefault(pair, []).append(wire)

        def members(key: GroupKey, present: list[str]) -> dict:
            view: dict[str, int | None] = {
                "total": self.members[key],
                "shown": len(present),
            }
            if state is None:
                view.update(down=None, causes=None)
            else:
                named = state.cause_refs
                view["down"] = sum(node in state.nodes_down for node in present)
                view["causes"] = sum(("node", node) in named for node in present)
            return view

        group_views = [
            {
                "key": group_json(key),
                "label": key[0] if key[1] is None else key[1],
                "members": members(key, present),
                "components": len({root(node) for node in present}),
                "inside": counts(inside),
                "between": [
                    {
                        "key": group_json(cast(GroupKey, other))
                        if len(other) == 3
                        else {"kind": "node", "id": other[1]},
                        **counts(wires),
                    }
                    for other, wires in between.items()
                ],
            }
            for key, (present, inside, between) in groups.items()
        ]
        node_links = {
            address: [
                {"key": group_json(key), **counts(wires)}
                for key, wires in others.items()
            ]
            for address, others in links.items()
        }
        parallels = []
        for pair, wires in logical.items():
            model_wires = self.wires[pair]
            ends = model_wires[0][1:]
            directions = [
                direction
                for wire in wires
                for direction in base.wire_summary(wire).directions
            ]
            amounts = dict.fromkeys(ends, Fraction(0))
            for direction in directions:
                amounts[direction.identity[1]] += direction.capacity.amount
            unit = directions[0].capacity.unit
            parallels.append(
                {
                    "layer": "logical",
                    "ends": list(ends),
                    "wires": {"total": len(model_wires), "shown": len(wires)},
                    **states(wires),
                    "capacity": {
                        "complete": len(wires) == len(model_wires),
                        "senders": [
                            {"sender": sender, "amount": Quantity(amount, unit)}
                            for sender, amount in amounts.items()
                        ],
                    },
                }
            )
        physical: dict[tuple[str, str], int] = {}
        for address in shown("physical", base.physical):
            ends = base.physical[address].ends
            pair = None if ends is None else _pair(*ends)
            if pair in self.carriers:
                physical[pair] = physical.get(pair, 0) + 1
        for pair, count in physical.items():
            carriers = self.carriers[pair]
            # The model gives no carrier state, so neither count is inferred.
            parallels.append(
                {
                    "layer": "physical",
                    "ends": list(cast("tuple", base.physical[carriers[0]].ends)),
                    "wires": {"total": len(carriers), "shown": count},
                    "down": None,
                    "partial": None,
                }
            )
        return group_views, parallels, node_links

    def estimate(self, base: Topology, strings: Callable[[Iterable], int]) -> int:
        """Bound the encoded groups, parallels and node keys of the full frame."""

        from netlab_model import fraction_text

        def key_size(key: GroupKey) -> int:
            return 48 + strings(key)

        # A full frame has at most 1024 objects, so a count has at most four
        # digits, as long as "null". Each field below is its name, separators
        # and four characters.
        # A node's key field and its between list, then each group's key,
        # label, five member and component counts and six inside counts.
        size = sum(16 + key_size(self.key[address]) for address in self.key)
        size += 27 * len(base.nodes)
        size += sum(288 + 2 * key_size(key) for key in self.members)
        for wire in base.wires:
            ends = wire[1:]
            keys = [self.key.get(end) for end in ends]
            for side, key in enumerate(keys):
                other = keys[1 - side]
                if key is not None:
                    # An entry of the group's between list with six counts.
                    size += 112 + (
                        32 + strings((ends[1 - side],))
                        if other is None
                        else key_size(other)
                    )
                if other is not None and other != key:
                    # The node's entry towards the other group, with six counts.
                    size += 112 + key_size(other)
        for wires in self.wires.values():
            # Ends, two senders with their exact sums, counts and the flag.
            size += 384 + 2 * strings(wires[0][1:])
            for wire in wires:
                for direction in base.wire_summary(wire).directions:
                    amount = direction.capacity.amount
                    # A sum's digits are within those of its terms.
                    size += (
                        len(fraction_text(abs(amount.numerator)))
                        + 2 * len(fraction_text(amount.denominator))
                        + 2
                    )
        size += sum(128 + strings(pair) for pair in self.carriers)
        return size
