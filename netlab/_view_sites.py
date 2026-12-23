"""The whole network by site: where it stands and what one case did to it."""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from fractions import Fraction
from typing import TYPE_CHECKING, Any, TypeVar, cast

from ._map import labels, vectors
from ._view_cases import link_name
from ._view_graph import cause_target, ref_json
from ._view_map import MAX_ROUTES, Geography, NetworkMap, Position
from ._view_summary import answer_lines, delivery_lines, delivery_view
from .views import _case_ref

if TYPE_CHECKING:
    from ._geography import Point
    from ._view_graph import CaseState, Graph, Ref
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
_MAX_BREAKS = 64
# What a case can do to a wire, the strongest first.
_STATES = {
    "down": "down",
    "partial": "down in one direction",
    "circuit_loss": "with circuits down",
    "drained": "drained",
}


def _count(number: int, noun: str) -> str:
    return f"{number} {noun}{'' if number == 1 else 's'}"


def _wire_name(key: WireID) -> str:
    link, *ends = key
    return f"{link_name(link)} · {' ↔ '.join(ends)}"


def _wire_state(state: CaseState | None, key: WireID) -> str:
    if state is None:
        return "up"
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
        base = graph.base
        self._base, self._demands = base, base.demands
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
        order = {site: index for index, site in enumerate(self._nodes)}
        self._inside: dict[Site, list[WireID]] = {}
        self._between: dict[Pair, list[WireID]] = {}
        for key in base.wires:
            a, b = sorted((self._site[end] for end in key[1:]), key=order.__getitem__)
            if a == b:
                self._inside.setdefault(a, []).append(key)
            else:
                self._between.setdefault((a, b), []).append(key)

        self._locate(graph)

    def _locate(self, graph: Graph) -> None:
        """Put sites on the map; those at one point make up a city."""
        geography = Geography(graph)
        self._place: dict[Site, Position | None] = {
            site: geography.place(site[1])
            if site[0] == "physical"
            else geography.node(site[1])
            for site in self._nodes
        }
        cities: dict[tuple[float, float], list[Site]] = {}
        for site, place in self._place.items():
            if place is not None:
                latitude, longitude = place.point
                key = round(latitude, 6), round(longitude, 6)
                cities.setdefault(key, []).append(site)
        self._cities = list(cities.values())
        self._city = {
            site: index for index, sites in enumerate(self._cities) for site in sites
        }
        self._map: NetworkMap | None = None
        if not cities:
            return
        points = [self._point(sites[0]) for sites in self._cities]
        stands = vectors(points)
        wires = {
            key: (points[self._city[a]], points[self._city[b]])
            for (a, b), keys in self._between.items()
            if a in self._city and b in self._city and self._city[a] != self._city[b]
            for key in keys
        }
        named = [site[1] for site in self._nodes if site[0] == "physical"]
        self._map = NetworkMap(geography, wires, stands, named, graph)
        names = [self._city_name(sites) for sites in self._cities]
        self._city_views = [
            {"name": name, "label": label, "x": x, "y": y}
            for name, label, (x, y) in zip(
                names,
                labels(names),
                self._map.plane.project(stands).round(3).tolist(),
                strict=True,
            )
        ]

    def _point(self, site: Site) -> Point:
        place = self._place[site]
        assert place is not None
        return place.point

    def _city_name(self, sites: Sequence[Site]) -> str:
        """Name a city by the place that states its coordinates, if there is one."""
        for site in sites:
            place = self._place[site]
            assert place is not None
            if place.source in ("stated", "inherited"):
                return place.inherited_from or site[1]
        return sites[0][1]

    def map_view(self) -> dict[str, Any]:
        """Return what does not change with a case: outline, routes and counts."""
        if self._map is None:
            return {"layout": "plain"}
        return {"layout": "map", **self._map.view()}

    def view(self, case: Case, offset: int, state: CaseState) -> dict:
        """Return the network with what one case took down and lost."""
        losses, rates = self._delivery(case)
        breaks, omitted = self._breaks(state)
        return {
            "ref": _case_ref(case, offset),
            **self._view(state, rates, case.rate_unit, answer_lines(case)[:1]),
            "routes": self._routes(state),
            "breaks": breaks,
            "breaks_omitted": omitted,
            "losses": losses,
        }

    def plain_view(self) -> dict:
        """Return the network by itself, before any case."""
        return {
            "ref": None,
            **self._view(None, {}, "", []),
            "routes": [],
            "breaks": [],
            "breaks_omitted": 0,
            "losses": None,
        }

    def _view(
        self,
        state: CaseState | None,
        rates: Mapping[Site, Sequence[Fraction]],
        unit: str,
        answer: list[str],
    ) -> dict[str, Any]:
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
            "text": [
                *answer,
                self._wires_text(wires, state),
                f"{_count(len(self._nodes), 'site')} and "
                f"{_count(len(self._between), 'connection')} between them",
            ],
            "cities": self._city_views if self._map is not None else [],
            "sites": [
                self._site_view(site, rates.get(site), unit, state) for site in sites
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
        }

    def _routes(self, state: CaseState) -> list[dict]:
        """List the routes whose links the case reached, with the capacity it took."""
        if self._map is None:
            return []
        reached: dict[int, dict[WireID, Fraction]] = {}
        for key in dict.fromkeys((*state.directions, *state.losses)):
            for index in self._map.over.get(key, ()):
                if index < MAX_ROUTES and _wire_state(state, key) != "up":
                    share = self._map.routes[index].wires[key]
                    reached.setdefault(index, {})[key] = share
        return [
            {
                "route": index,
                "text": self._wires_text(self._map.routes[index].wires, state),
                "down": float(
                    self._map.capacity(
                        {k: v for k, v in wires.items() if state.state(k) == "down"}
                    )
                ),
            }
            for index, wires in sorted(reached.items())
        ]

    def _breaks(self, state: CaseState) -> tuple[list[dict], int]:
        """Say where each thing that failed by itself stands.

        ``city`` is set for a site, a node, or a link inside a city.
        """
        if self._map is None:
            return [], 0
        failed: dict[Ref, None] = {}
        for cause in state.causes:
            if cause["effect"] == "down":
                ref, _ = cause_target(cause["element"], self._base)
                if ref is not None:
                    failed[ref] = None
        breaks = []
        for ref in failed:
            kind, key = ref
            if kind == "wire":
                name = _wire_name(cast("WireID", key))
                paths = self._map.wire_paths(cast("WireID", key))
                sites = [self._site[node] for node in key[1:]]
            else:
                name = cast(str, key)
                paths = self._map.physical_paths(name) if kind == "physical" else []
                sites = [self._site[name] if kind == "node" else (kind, name)]
            cities = {self._city.get(site) for site in sites}
            city = cities.pop() if len(cities) == 1 else None
            if paths or city is not None:
                breaks.append(
                    {
                        "ref": ref_json(ref),
                        "name": name,
                        "paths": paths,
                        "city": city,
                    }
                )
        shown = breaks[:_MAX_BREAKS]
        return shown, len(failed) - len(shown)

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
        self,
        site: Site,
        rates: Sequence[Fraction] | None,
        unit: str,
        state: CaseState | None,
    ) -> dict[str, Any]:
        nodes, inside = self._nodes[site], self._inside.get(site, [])
        failed = {} if state is None else state.nodes_down
        down = [address for address in nodes if address in failed]
        place = self._place[site]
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
            "city": self._city.get(site),
            "source": None if place is None else place.source,
            "state": "down" if len(down) == len(nodes) else "reduced" if down else "up",
            "loses_traffic": rates is not None and rates[0] > rates[1],
            "delivery": delivery,
            "text": text,
            "objects": [
                {
                    "ref": ref_json(("node", address)),
                    "name": address,
                    "state": "down" if address in failed else "up",
                    "text": "down" if address in failed else None,
                }
                for address in ordered[:_MAX_OBJECTS]
            ],
            "objects_omitted": max(len(nodes) - _MAX_OBJECTS, 0),
        }

    def _line_view(
        self, wires: Sequence[WireID], state: CaseState | None
    ) -> dict[str, Any]:
        over = {} if self._map is None else self._map.over
        states = {key: _wire_state(state, key) for key in wires}
        ranks = [*_STATES, "up"]
        ordered = sorted(wires, key=lambda key: ranks.index(states[key]))
        reached = [value for value in states.values() if value != "up"]
        whole = all(value == "down" for value in states.values())
        return {
            "state": "down" if whole else "reduced" if reached else "up",
            "text": [self._wires_text(wires, state)],
            "routes": sorted(
                {i for key in wires for i in over.get(key, ()) if i < MAX_ROUTES}
            ),
            "objects": [
                {
                    "ref": ref_json(("wire", key)),
                    "name": _wire_name(key),
                    "state": states[key],
                    "text": _STATES.get(states[key]),
                }
                for key in ordered[:_MAX_OBJECTS]
            ],
            "objects_omitted": max(len(wires) - _MAX_OBJECTS, 0),
        }

    @staticmethod
    def _wires_text(wires: Collection[WireID], state: CaseState | None) -> str:
        reached = [_wire_state(state, key) for key in wires]
        parts = [
            f"{reached.count(name)} {label}"
            for name, label in _STATES.items()
            if name in reached
        ]
        return ", ".join([_count(len(wires), "link"), *parts])
