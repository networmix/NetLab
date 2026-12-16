"""Small slices of the public, checked topology."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from itertools import chain
from json.encoder import encode_basestring_ascii
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from .topology import Targets, Topology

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


def ref_json(ref: Ref) -> dict:
    kind, address = ref
    return {
        "kind": kind,
        "id": list(address) if isinstance(address, tuple) else address,
    }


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
        self.small = self._small()
        self._focus: Ref | None = None
        self._related: tuple[Ref, ...] = ()

    def _small(self) -> bool:
        if sum(self.counts.values()) > 1024:
            return False
        # The unbounded form includes every physical area's reverse incidence.
        if self.counts["physical"] * self.counts["wires"] > 8192:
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
            and self._estimated_encoded_size() <= _FULL_TOPOLOGY_BUDGET
        )

    def _estimated_encoded_size(self) -> int:
        """Charge escaped address repetitions without expanding reverse incidence."""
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
        physical_count = self.counts["physical"]
        for key in self.base.wires:
            wire = self.base.wire_summary(key)
            # Identity, incidence in up to two nodes, two directions and their load keys.
            # A physical reverse list can contain each wire once.
            size += (7 + physical_count) * (strings(key) + 2) + 1024
            size += sum(64 + strings((carrier.address,)) for carrier in wire.carriers)
        for node in self.base.nodes.values():
            size += 256 + strings(
                chain((node.address, node.site, node.holder), node.demands)
            )
        for item in self.base.physical.values():
            size += 384 + strings(
                chain(
                    (item.address, item.holder),
                    item.ends or (),
                    item.children,
                    item.segments,
                    item.segment_of,
                    item.nodes,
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

    def wires_over(self, address: str) -> Iterable[WireKey]:
        if self._focus == ("physical", address):
            return (cast(WireKey, key) for kind, key in self._related if kind == "wire")
        return self.base.wires_over(address)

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

    def _effect_wires(self, targets: Targets) -> set[WireKey]:
        wires = set(targets.wires)
        for link, sender, receiver in targets.directions:
            forward = link, sender, receiver
            wires.add(
                forward if forward in self.base.wires else (link, receiver, sender)
            )
        return wires

    def affected(self, topology: Topology) -> tuple[set[Ref], set[WireKey]]:
        effects = topology.effects
        if effects is None:
            return set(), set()
        down = self._effect_wires(effects.down)
        refs: set[Ref] = {("wire", key) for key in down}
        refs.update(("node", key) for key in effects.down.nodes)
        for targets in (effects.drop, effects.hard_drain, effects.soft_drain):
            refs.update(("wire", key) for key in self._effect_wires(targets))
            refs.update(("node", key) for key in targets.nodes)
        refs.update(("wire", loss.wire) for loss in effects.circuit_losses)
        refs.update(("physical", loss.carrier) for loss in effects.circuit_losses)
        if topology.case is not None:
            refs.update(
                ("physical", cause["element"]["physical"])
                for cause in topology.case.causes
                if "physical" in cause["element"]
            )
        return refs, down
