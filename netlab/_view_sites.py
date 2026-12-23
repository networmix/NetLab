"""The whole network by site: where it stands and what one case did to it."""

from __future__ import annotations

from collections.abc import Collection, Iterable, Sequence
from fractions import Fraction
from typing import TYPE_CHECKING, Any, TypeVar

from ._view_attributes import geo_location
from ._view_cases import link_name
from ._view_graph import ref_json
from ._view_summary import answer_lines, delivery_lines, delivery_view
from .views import _case_ref

if TYPE_CHECKING:
    from ._view_graph import CaseState, Graph
    from .results import Case
    from .topology import WireID

_T = TypeVar("_T")
# The object a site stands for: a physical place, or a node without one.
Site = tuple[str, str]
Pair = tuple[Site, Site]

_MAX_SITES = 1000
_MAX_LINES = 1000
_MAX_OBJECTS = 8
_MAX_LOSSES = 32
# What a case can do to a wire, the strongest first.
_STATES = {
    "down": "down",
    "partial": "down in one direction",
    "circuit_loss": "with circuits down",
    "drained": "drained",
}


def _count(number: int, noun: str) -> str:
    return f"{number} {noun}{'' if number == 1 else 's'}"


def _wire_state(state: CaseState, key: WireID) -> str:
    reached = state.state(key)
    if reached != "up":
        return reached
    if key in state.losses:
        return "circuit_loss"
    return "drained" if key in state.directions else "up"


def _keep(items: Collection[_T], limit: int, first: Collection[_T]) -> list[_T]:
    """Bound a list and keep its order; what the case reached is dropped last."""
    if len(items) <= limit:
        return list(items)
    kept = set(sorted(items, key=lambda item: item not in first)[:limit])
    return [item for item in items if item in kept]


class SiteMap:
    """Sites, their location and the wires between them, read once for a model."""

    def __init__(self, graph: Graph) -> None:
        base, attributes = graph.base, graph.attributes
        self._demands = base.demands
        self._site: dict[str, Site] = {}
        self._nodes: dict[Site, list[str]] = {}
        for address, node in base.nodes.items():
            if node.is_leaf:
                site = (
                    ("node", node.holder or address)
                    if node.site is None
                    else ("physical", node.site)
                )
                self._site[address] = site
                self._nodes.setdefault(site, []).append(address)
        places = {"physical": attributes.places, "node": attributes.nodes}
        self._place = {
            site: geo_location(places[site[0]], site[1]) for site in self._nodes
        }
        order = {site: index for index, site in enumerate(self._nodes)}
        self._inside: dict[Site, list[WireID]] = {}
        self._between: dict[Pair, list[WireID]] = {}
        for key in base.wires:
            a, b = sorted((self._site[end] for end in key[1:]), key=order.__getitem__)
            if a == b:
                self._inside.setdefault(a, []).append(key)
            else:
                self._between.setdefault((a, b), []).append(key)

    def view(self, case: Case, offset: int, state: CaseState) -> dict:
        losses, rates = self._delivery(case)
        reached = {
            pair
            for pair, wires in self._between.items()
            if any(_wire_state(state, key) != "up" for key in wires)
        }
        hurt = {site for pair in reached for site in pair}
        hurt.update(site for site, reading in rates.items() if reading[0] != reading[1])
        sites = _keep(self._nodes, _MAX_SITES, hurt)
        position = {site: index for index, site in enumerate(sites)}
        pairs = [pair for pair in self._between if position.keys() >= set(pair)]
        lines = _keep(pairs, _MAX_LINES, reached)
        wires = [
            key
            for keys in (*self._between.values(), *self._inside.values())
            for key in keys
        ]
        return {
            "ref": _case_ref(case, offset),
            "layout": "map" if any(self._place.values()) else "plain",
            "text": [
                *answer_lines(case)[:1],
                self._wires_text(wires, state),
                f"{_count(len(self._nodes), 'site')} and "
                f"{_count(len(self._between), 'connection')} between them",
            ],
            "sites": [
                self._site_view(site, rates.get(site), case.rate_unit, state)
                for site in sites
            ],
            "lines": [
                {
                    "ends": [position[site] for site in pair],
                    **self._line_view(self._between[pair], state),
                }
                for pair in lines
            ],
            "omitted": {
                "sites": len(self._nodes) - len(sites),
                "lines": len(self._between) - len(lines),
            },
            "losses": losses,
        }

    def _names(self, nodes: Iterable[str]) -> list[str]:
        """Name the sites of a demand's ends, or an end that has none."""
        sites = (self._site.get(node, ("node", node)) for node in nodes)
        return list(dict.fromkeys(address for _, address in sites))

    def _delivery(self, case: Case) -> tuple[dict | None, dict[Site, list[Fraction]]]:
        """List the demands that lose traffic, and add up the demands of each site."""
        rates: dict[Site, list[Fraction]] = {}
        if case.failure is not None or case.kind in ("max_scale", "max_flow"):
            return None, rates
        lost = {}
        delivered = case.delivered
        for name, rate in case.offered.items():
            offer, arrived = rate.amount, delivered[name].amount
            if offer > arrived:
                lost[name] = delivery_view(offer, arrived, case.rate_unit)
            demand = self._demands[name]
            ends = (*demand.sources, *demand.destinations)
            for site in dict.fromkeys(
                self._site[end] for end in ends if end in self._site
            ):
                total = rates.setdefault(site, [Fraction(0), Fraction(0)])
                total[0] += offer
                total[1] += arrived
        ranked = sorted(lost, key=lambda name: -Fraction(lost[name]["lost"]["exact"]))
        shown = ranked[:_MAX_LOSSES]
        texts = delivery_lines([lost[name] for name in shown])
        items = [
            {
                "demand": name,
                "from": self._names(self._demands[name].sources),
                "to": self._names(self._demands[name].destinations),
                "delivery": lost[name],
                "text": text,
            }
            for name, text in zip(shown, texts, strict=True)
        ]
        total = _count(len(case.offered), "demand")
        text = f"{len(lost)} of {total} lose{'s' if len(lost) == 1 else ''} traffic"
        if not lost:
            text = "no demand loses traffic"
        return {"total": len(lost), "text": text, "items": items}, rates

    def _site_view(
        self, site: Site, rates: Sequence[Fraction] | None, unit: str, state: CaseState
    ) -> dict[str, Any]:
        nodes, inside = self._nodes[site], self._inside.get(site, [])
        down = [address for address in nodes if address in state.nodes_down]
        delivery = None if rates is None else delivery_view(rates[0], rates[1], unit)
        text = [_count(len(nodes), "node") + (f", {len(down)} down" if down else "")]
        if inside:
            text.append(f"{self._wires_text(inside, state)}, inside the site")
        if delivery is not None:
            text.append(f"demands that end here: {delivery_lines([delivery])[0]}")
        ordered = [*down, *(address for address in nodes if address not in down)]
        return {
            "ref": ref_json(site),
            "name": site[1],
            "location": self._place[site],
            "state": "down" if len(down) == len(nodes) else "reduced" if down else "up",
            "loses_traffic": rates is not None and rates[0] > rates[1],
            "delivery": delivery,
            "text": text,
            "objects": [
                {
                    "ref": ref_json(("node", address)),
                    "name": address,
                    "state": "down" if address in state.nodes_down else "up",
                    "text": "down" if address in state.nodes_down else None,
                }
                for address in ordered[:_MAX_OBJECTS]
            ],
            "objects_omitted": max(len(nodes) - _MAX_OBJECTS, 0),
        }

    def _line_view(self, wires: Sequence[WireID], state: CaseState) -> dict[str, Any]:
        states = {key: _wire_state(state, key) for key in wires}
        ranks = [*_STATES, "up"]
        ordered = sorted(wires, key=lambda key: ranks.index(states[key]))
        reached = [value for value in states.values() if value != "up"]
        whole = all(value == "down" for value in states.values())
        return {
            "state": "down" if whole else "reduced" if reached else "up",
            "text": [self._wires_text(wires, state)],
            "objects": [
                {
                    "ref": ref_json(("wire", key)),
                    "name": f"{link_name(key[0])} · {key[1]} ↔ {key[2]}",
                    "state": states[key],
                    "text": _STATES.get(states[key]),
                }
                for key in ordered[:_MAX_OBJECTS]
            ],
            "objects_omitted": max(len(wires) - _MAX_OBJECTS, 0),
        }

    @staticmethod
    def _wires_text(wires: Collection[WireID], state: CaseState) -> str:
        reached = [_wire_state(state, key) for key in wires]
        parts = [
            f"{reached.count(name)} {label}"
            for name, label in _STATES.items()
            if name in reached
        ]
        return ", ".join([_count(len(wires), "link"), *parts])
