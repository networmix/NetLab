"""Small slices of the public, checked topology."""

from __future__ import annotations

from collections.abc import (
    Callable,
    Collection,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
    Set,
)
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property
from itertools import chain
from json.encoder import encode_basestring_ascii
from typing import TYPE_CHECKING, Any, cast

from ._view_attributes import Attributes
from ._view_groups import Groups

if TYPE_CHECKING:
    from ._view_sites import SiteMap
    from .results import Case
    from .topology import CaseEffects, Topology, _WireTable

WireKey = tuple[str, str, str]
Address = str | WireKey
Ref = tuple[str, Address]
_PLURAL = {
    "physical": "physical",
    "node": "nodes",
    "wire": "wires",
    "demand": "demands",
}
_BUDGET = {"physical": 18, "node": 18, "wire": 24, "demand": 8}
_FULL_TOPOLOGY_BUDGET = 3 * 1024**2
_FULL_INCIDENCE = 8192
_EFFECTS = ("down", "drop", "hard_drain", "soft_drain")
_WORDS = {
    "down": "down",
    "drop": "drops traffic",
    "hard_drain": "drained, carries nothing",
    "soft_drain": "drained, the last choice",
}


def ref_json(ref: Ref) -> dict:
    kind, address = ref
    return {
        "kind": kind,
        "id": list(address) if isinstance(address, tuple) else address,
    }


def cause_target(element: Mapping, base: Topology) -> tuple[Ref | None, WireKey | None]:
    """Name the one node, physical object or wire of a cause, and its direction.

    A link that only holds others is no object of the topology, so it gives None.
    """
    for kind in ("node", "physical"):
        if kind in element:
            return (kind, element[kind]), None
    if "link" not in element:
        return None, None
    # The wire table owns the translation from Model link references.
    wires = cast("_WireTable", base.wires)
    if "from" not in element:
        target = wires.forwarding_target(element)
        return None if target is None else ("wire", target), None
    if "to" not in element and wires.forwarding_target(element) is None:
        return None, None
    direction = wires.direction_id(element)
    link, sender, receiver = direction
    wire = direction if direction in wires else (link, receiver, sender)
    return ("wire", wire), direction


@dataclass(frozen=True, slots=True)
class Frame:
    """The objects of one bounded answer: the full topology or a neighborhood."""

    focus: Ref | None
    visible: Mapping[str, Mapping[Address, None]] | None

    @property
    def mode(self) -> str:
        return "full" if self.visible is None else "neighborhood"

    def shows(self, kind: str, address: Address) -> bool:
        return self.visible is None or address in self.visible[kind]


class CaseState:
    """Per-wire and per-node consequences of one case, read once per overlay."""

    def __init__(self, base: Topology, overlay: Topology) -> None:
        self._base = base
        effects = cast("CaseEffects", overlay.effects)
        sides: dict[WireKey, tuple[dict[str, None], dict[str, None]]] = {}

        def mark(key: WireKey, positions: Iterable[int], kind: str) -> None:
            entry = sides.setdefault(key, ({}, {}))
            for position in positions:
                entry[position][kind] = None

        nodes: dict[str, None] = {}
        for kind in _EFFECTS:
            targets = getattr(effects, kind)
            nodes.update(dict.fromkeys(targets.nodes))
            for key in targets.wires:
                mark(key, (0, 1), kind)
            for link, sender, receiver in targets.directions:
                forward = link, sender, receiver
                if forward in base.wires:
                    mark(forward, (0,), kind)
                else:
                    mark((link, receiver, sender), (1,), kind)
        self.directions = {
            key: (tuple(first), tuple(second)) for key, (first, second) in sides.items()
        }
        self.losses: dict[WireKey, list[tuple[str, int]]] = {}
        for loss in effects.circuit_losses:
            self.losses.setdefault(loss.wire, []).append((loss.carrier, loss.down))
        self.nodes_down = dict.fromkeys(effects.down.nodes)
        drained = (*effects.hard_drain.nodes, *effects.soft_drain.nodes)
        self.nodes_drained = dict.fromkeys(drained)
        self.causes = cast("Case", overlay.case).causes
        # What campaigns have given links by now. Only a moment of a run has it.
        self.capacities: dict[WireKey, Fraction] = {}
        for link, amount in getattr(overlay.case, "link_capacities", ()):
            ends = set(link.get("ends", ()))
            self.capacities.update(
                (key, amount)
                for key in base.wires
                if key[0] == link["link"] and (not ends or ends == set(key[1:]))
            )
        self.physical_down = dict.fromkeys(
            cause["element"]["physical"]
            for cause in self.causes
            if cause["effect"] == "down" and "physical" in cause["element"]
        )
        self.down: dict[WireKey, None] = {}
        self.partial: dict[WireKey, None] = {}
        for key in base.wires:
            if key in self.directions:
                state = self.state(key)
                if state != "up":
                    (self.down if state == "down" else self.partial)[key] = None
        self.affected: set[Ref] = {("wire", key) for key in self.directions}
        self.affected.update(("node", key) for key in nodes)
        self.affected.update(("wire", key) for key in self.losses)
        self.affected.update(
            ("physical", carrier)
            for losses in self.losses.values()
            for carrier, _ in losses
        )
        self.affected.update(
            ("physical", cause["element"]["physical"])
            for cause in self.causes
            if "physical" in cause["element"]
        )

    @cached_property
    def cause_refs(self) -> dict[Ref, None]:
        """The objects that the full cause list names; a direction names its wire."""
        targets = (
            cause_target(cause["element"], self._base)[0] for cause in self.causes
        )
        return dict.fromkeys(ref for ref in targets if ref is not None)

    def state(self, key: WireKey) -> str:
        """Report down, partial or up by the down effect on each direction."""
        down = ["down" in side for side in self.directions.get(key, ((), ()))]
        return "down" if all(down) else "partial" if any(down) else "up"

    def words(self, ref: Ref) -> list[str]:
        """Say what the case did to an object, for each direction if they differ."""
        kind, key = ref
        if kind != "wire":
            down = self.nodes_down if kind == "node" else self.physical_down
            return ["down"] if kind in ("node", "physical") and key in down else []
        _, a, b = key
        sides = self.directions.get(cast("WireKey", key), ((), ()))
        if set(sides[0]) == set(sides[1]):
            words = [_WORDS[effect] for effect in sides[0]]
        else:
            words = [
                f"{_WORDS[effect]} from {start} to {end}"
                for side, (start, end) in zip(sides, ((a, b), (b, a)), strict=True)
                for effect in side
            ]
        circuits = sum(down for _, down in self.losses.get(cast("WireKey", key), ()))
        if circuits:
            words.append(f"{circuits} circuit{'' if circuits == 1 else 's'} down")
        return words

    def outage(self, key: WireKey) -> bool:
        return key in self.down or key in self.partial

    def counts(self, frame: Frame) -> dict[str, dict[str, int]]:
        def count(kind: str, keys: Iterable[Address]) -> dict[str, int]:
            total = shown = 0
            for key in keys:
                total += 1
                shown += frame.shows(kind, key)
            return {"total": total, "shown": shown, "outside": total - shown}

        return {
            "down": count("wire", self.down),
            "partial": count("wire", self.partial),
            "circuit_loss": count("wire", self.losses),
            "nodes_down": count("node", self.nodes_down),
        }


def _spread(start: str, reached: Callable[[str], Iterable[str]]) -> dict[str, None]:
    """What can be reached from an address, step by step, and the address itself."""
    found, pending = {start: None}, [start]
    while pending:
        for name in reached(pending.pop()):
            if name not in found:
                found[name] = None
                pending.append(name)
    return found


class Graph:
    """Reusable structural lookup and one related collection for paging."""

    def __init__(self, base: Topology) -> None:
        self.base = base
        self.tables: dict[str, Mapping] = {
            "physical": base.physical,
            "node": base.nodes,
            "wire": base.wires,
            "demand": base.demands,
        }
        self.counts = {_PLURAL[kind]: len(table) for kind, table in self.tables.items()}
        self._over: dict[str, tuple[WireKey, ...]] = {}
        self.small = self._small()
        self._focus: Ref | None = None
        self._related: tuple[Ref, ...] = ()
        self._state: tuple[Topology, CaseState] | None = None

    @cached_property
    def attributes(self) -> Attributes:
        """Read the attribute convention of the whole model once."""
        return Attributes(self.base)

    @cached_property
    def groups(self) -> Groups:
        """Read the group keys and parallel wires of the whole model once."""
        return Groups(self.base)

    @cached_property
    def sites(self) -> SiteMap:
        """Read the sites of the whole model, their map and its routes once."""
        from ._view_sites import SiteMap

        return SiteMap(self)

    def _small(self) -> bool:
        if sum(self.counts.values()) > 1024:
            return False
        if any(
            len(part) > 128
            for _, key in self.refs("all")
            for part in ((key,) if isinstance(key, str) else key)
        ):
            return False
        return (
            all(
                len(node.wires) + len(node.demands) <= 96
                for node in self.base.nodes.values()
            )
            and all(
                len(item.children) + len(item.segments) + len(item.segment_of) <= 96
                for item in self.base.physical.values()
            )
            and all(
                len(item.sources) + len(item.destinations) <= 96
                for item in self.base.demands.values()
            )
            and all(
                len(self.base.wire_summary(key).carriers) <= 64
                for key in self.base.wires
            )
            and self._incidence()
            and self._estimated_encoded_size() <= _FULL_TOPOLOGY_BUDGET
        )

    def _incidence(self) -> bool:
        """Keep each physical object's reverse wire list if their total is bounded."""
        # The full form lists the wires over each physical object and its contents.
        total = 0
        over = {}
        for address in self.base.physical:
            wires = over[address] = self.base.wires_over(address)
            total += len(wires)
            if total > _FULL_INCIDENCE:
                return False
        self._over = over
        return True

    def _estimated_encoded_size(self) -> int:
        """Bound the full form by its escaped address repetitions."""
        lengths: dict[str, int] = {}

        def strings(addresses: Iterable[str | None]) -> int:
            size = 0
            for address in addresses:
                if address is None:
                    size += 5
                    continue
                encoded = lengths.get(address)
                if encoded is None:
                    encoded = lengths[address] = (
                        len(encode_basestring_ascii(address)) + 1
                    )
                size += encoded
            return size

        size = 4096
        identities = {key: strings(key) + 2 for key in self.base.wires}
        for key, identity in identities.items():
            wire = self.base.wire_summary(key)
            # Identity, incidence in up to two nodes, two directions, their load
            # keys, and up to twelve effect entries. The constant covers the
            # exact values, the state and the direction effects.
            size += 19 * identity + 1280
            # A carrier, its circuit loss on the wire and in the case effects.
            size += sum(
                3 * (64 + strings((carrier.address,))) + identity
                for carrier in wire.carriers
            )
        size += sum(identities[key] for wires in self._over.values() for key in wires)
        attributes = self.attributes

        def location(found: tuple | None) -> int:
            # Two numbers of at most 24 characters, their names and the source.
            return 0 if found is None else 96 + strings((found[2],))

        for node in self.base.nodes.values():
            tier = attributes.tier.get(node.address)
            # The node can be listed in each of the four effect kinds.
            size += (
                288
                + len(str(tier))
                + 2
                + location(attributes.nodes.get(node.address))
                + strings(
                    chain(
                        (node.address,) * 5,
                        (node.site, node.holder, attributes.role.get(node.address)),
                        node.demands,
                    )
                )
            )
        size += self.groups.estimate(self.base, strings)
        for item in self.base.physical.values():
            # The address can repeat as a cut physical object.
            size += (
                416
                + location(attributes.places[item.address])
                + strings(
                    chain(
                        (item.address, item.address, item.holder),
                        item.ends or (),
                        item.children,
                        item.segments,
                        item.segment_of,
                        item.nodes,
                    )
                )
            )
        for demand in self.base.demands.values():
            size += 192 + strings(
                chain(
                    (demand.address, demand.holder), demand.sources, demand.destinations
                )
            )
        return size

    def focus(self, value: object) -> Ref | None:
        if value is None:
            return None
        if not isinstance(value, Mapping) or set(value) != {"kind", "id"}:
            raise ValueError("A focus needs kind and id")
        kind, address = value["kind"], value["id"]
        if not isinstance(kind, str) or kind not in self.tables:
            raise ValueError("Unknown object kind")
        if kind == "wire":
            if (
                not isinstance(address, (list, tuple))
                or len(address) != 3
                or not all(isinstance(part, str) and part for part in address)
            ):
                raise ValueError("A wire ID needs its address and both endpoints")
            address = tuple(address)
        elif not isinstance(address, str) or not address:
            raise ValueError("An object ID needs a canonical address")
        if address not in self.tables[kind]:
            raise ValueError("Object is absent from the checked topology")
        return kind, address

    def focus_details(self, ref: Ref | None) -> dict[str, int]:
        if ref is None:
            return {}
        kind, address = ref
        if kind == "physical":
            return {"segments": len(self.base.physical[cast(str, address)].segments)}
        if kind == "wire":
            return {
                "carriers": len(self.base.wire_summary(cast(WireKey, address)).carriers)
            }
        return {}

    def refs(self, kind: str) -> Iterator[Ref]:
        tables = self.tables.items() if kind == "all" else ((kind, self.tables[kind]),)
        for tag, table in tables:
            yield from ((tag, key) for key in table)

    def endpoints(self, ref: Ref) -> Iterable[str]:
        kind, address = ref
        if kind == "wire":
            return cast(WireKey, address)[1:]
        name = cast(str, address)
        if kind == "demand":
            demand = self.base.demands[name]
            return (*demand.sources, *demand.destinations)
        if kind == "physical":
            return self.base.physical[name].ends or ()
        return ()

    def _related_to(self, ref: Ref) -> Iterator[Ref]:
        kind, address = ref
        if kind == "node":
            node = self.base.nodes[cast(str, address)]
            if node.site is not None:
                yield "physical", node.site
            yield from (("wire", key) for key in node.wires)
            yield from (("demand", key) for key in node.demands)
        elif kind == "wire":
            wire = cast(WireKey, address)
            yield from (("node", key) for key in wire[1:])
            yield from (("physical", key) for key in self.base.physical_for(wire))
        elif kind == "physical":
            name = cast(str, address)
            item = self.base.physical[name]
            yield from (("node", key) for key in item.nodes)
            for keys in (
                item.ends or (),
                item.segments,
                item.segment_of,
                item.children,
            ):
                yield from (("physical", key) for key in keys)
            if item.holder is not None:
                yield "physical", item.holder
            yield from (("wire", key) for key in self.base.wires_over(name))
        else:
            yield from (("node", key) for key in self.endpoints(ref))

    def related(self, focus: Ref) -> tuple[Ref, ...]:
        if focus != self._focus:
            self._related = tuple(
                ref for ref in dict.fromkeys(self._related_to(focus)) if ref != focus
            )
            self._focus = focus
        return self._related

    def in_model_order(self, refs: Iterable[Ref]) -> Iterator[Ref]:
        """Yield references by table, then in each table's model order."""
        wanted: dict[str, set[Address]] = {}
        for kind, address in refs:
            wanted.setdefault(kind, set()).add(address)
        for kind, table in self.tables.items():
            chosen = wanted.get(kind, set())
            if len(chosen) == 1:
                yield kind, next(iter(chosen))
            elif chosen:
                yield from ((kind, key) for key in table if key in chosen)

    def wires_over(self, address: str) -> tuple[WireKey, ...]:
        over = self._over.get(address)
        if over is not None:
            return over
        if self._focus == ("physical", address):
            return tuple(
                cast(WireKey, key) for kind, key in self._related if kind == "wire"
            )
        return self.base.wires_over(address)

    @cached_property
    def _ending(self) -> dict[str, list[str]]:
        """The elements that end at each place."""
        found: dict[str, list[str]] = {}
        for address, item in self.base.physical.items():
            for end in item.ends or ():
                found.setdefault(end, []).append(address)
        return found

    @cached_property
    def _held(self) -> dict[str, list[str]]:
        """The nodes that each node holds."""
        found: dict[str, list[str]] = {}
        for address, node in self.base.nodes.items():
            if node.holder is not None:
                found.setdefault(node.holder, []).append(address)
        return found

    def _reach(self, ref: Ref) -> tuple[Collection[str], Collection[str]]:
        """The nodes at an object, and the physical objects that lead over it."""
        kind, address = ref
        if kind == "node":
            held = _spread(cast(str, address), lambda name: self._held.get(name, ()))
            return held, ()
        if kind != "physical":
            raise ValueError("Links pass a node or a physical object")
        physical = self.base.physical

        def reached(name: str) -> Iterable[str]:
            item = physical[name]
            return (*item.children, *item.segment_of, *self._ending.get(name, ()))

        met = _spread(cast(str, address), reached)
        return [node for name in met for node in physical[name].nodes], met

    def marks(
        self, view: Mapping[str, Any], refs: Sequence[Ref], wires: Set[WireKey]
    ) -> dict[str, list]:
        """Where some objects with one effect on the network stand in a view of sites.

        ``wires`` are the links that they take down or reduce. ``routes``,
        ``sites`` and ``lines`` are positions in the view, and ``insets`` has
        the positions of the bundles of each inset. A route is marked when one
        of the objects lies on it, a line when it has one of the links.
        """
        # Objects with one effect reach the same nodes.
        first = next((ref for ref in refs if ref[0] != "wire"), None)
        nodes = () if first is None else self._reach(first)[0]
        return self.sites.marks(view, refs, wires, nodes)

    def through(self, ref: Ref) -> dict[WireKey, Fraction]:
        """The wires that pass a node or a physical object, with the share that does.

        A wire passes a place if one of its nodes stands there or an element of
        its route ends there. Of a wire in circuits only those routed over an
        element pass it. The wires are in model order.
        """
        base = self.base
        nodes, met = self._reach(ref)
        shares = {key: Fraction(1) for name in nodes for key in base.nodes[name].wires}
        for key in {key for name in met for key in base.wires_on(name)} - shares.keys():
            carriers = base.wire_summary(key).carriers
            passing = sum(
                part.circuits or 0 for part in carriers if part.address in met
            )
            total = sum(part.circuits or 0 for part in carriers)
            shares[key] = Fraction(passing, total) if total else Fraction(1)
        if len(shares) < 2:
            return shares
        return {key: shares[key] for key in base.wires if key in shares}

    def state(self, topology: Topology) -> CaseState | None:
        """Read the case consequences once for the current overlay."""
        if topology.effects is None:
            return None
        if self._state is None or self._state[0] is not topology:
            self._state = topology, CaseState(self.base, topology)
        return self._state[1]

    def frame(self, focus: Ref | None, *, full: bool, state: CaseState | None) -> Frame:
        """Choose the full topology or a neighborhood around the focus."""
        if full:
            return Frame(focus, None)
        priorities: Iterable[Ref] = ()
        if focus is None:
            focus = self._initial_focus(state)
            if state is not None:
                priorities = chain(
                    (("node", key) for key in state.nodes_down),
                    (
                        ("physical", key)
                        for key in state.physical_down
                        if key in self.base.physical
                    ),
                    (("wire", key) for key in self.base.wires if state.outage(key)),
                )
        return Frame(focus, self.neighborhood(focus, priorities))

    def _initial_focus(self, state: CaseState | None) -> Ref | None:
        if state is not None:
            for cause in state.causes:
                element = cause["element"]
                if element.get("physical") in self.base.physical:
                    return "physical", element["physical"]
                if element.get("node") in self.base.nodes:
                    return "node", element["node"]
            for wire in self.base.wires:
                if state.outage(wire):
                    return "wire", wire
        for demand in self.base.demands.values():
            if demand.sources:
                return "node", demand.sources[0]
            if demand.destinations:
                return "node", demand.destinations[0]
        return next(self.refs("all"), None)

    def neighborhood(
        self, focus: Ref | None, priorities: Iterable[Ref] = ()
    ) -> dict[str, dict[Address, None]]:
        visible: dict[str, dict[Address, None]] = {kind: {} for kind in _PLURAL}

        def add(kind: str, keys: Iterable[Address]) -> bool:
            group = visible[kind]
            additions = dict.fromkeys(key for key in keys if key not in group)
            if len(group) + len(additions) > _BUDGET[kind]:
                return False
            group.update(additions)
            return True

        if focus is None:
            return visible
        related = self.related(focus)
        if focus[0] == "physical":
            related = tuple(ref for ref in related if ref[0] == "wire") + tuple(
                ref for ref in related if ref[0] != "wire"
            )
        candidates = chain((focus,), priorities, related)
        for kind, address in candidates:
            if len(visible[kind]) >= _BUDGET[kind]:
                continue
            if kind == "wire":
                if not add("node", cast(WireKey, address)[1:]):
                    continue
            if kind == "physical":
                ends = self.base.physical[cast(str, address)].ends or ()
                add(kind, (address, *ends))
            else:
                add(kind, (address,))
        for address in tuple(visible["node"]):
            node = self.base.nodes[cast(str, address)]
            if node.site is not None:
                add("physical", (node.site,))
        for address in visible["wire"]:
            for carrier in self.base.wire_summary(cast(WireKey, address)).carriers:
                if len(visible["physical"]) >= _BUDGET["physical"]:
                    break
                item = self.base.physical[carrier.address]
                add("physical", (item.address, *(item.ends or ())))
        return visible
