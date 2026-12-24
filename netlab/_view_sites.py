"""The whole network by site: where it stands and what one case did to it."""

from __future__ import annotations

from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence, Set
from fractions import Fraction
from typing import TYPE_CHECKING, Any, TypeVar, cast

from ._geography import one_name
from ._map import labels, vectors
from ._view_cases import link_name
from ._view_graph import cause_target, ref_json
from ._view_map import MAX_ROUTES, Geography, NetworkMap, Position
from ._view_rows import rows
from ._view_summary import (
    _delivery,
    _lost,
    answer_lines,
    delivery_lines,
    delivery_view,
    loss_cause,
)
from .views import _case_ref, _exact

if TYPE_CHECKING:
    from netlab_model import FailureEffects

    from ._geography import Point
    from ._view_graph import CaseState, Graph, Ref
    from .results import Case
    from .topology import WireID, _WireTable

_T = TypeVar("_T")
# The object a site stands for: a physical place, or a node without one.
Site = tuple[str, str]
Pair = tuple[Site, Site]
# What was offered and what was delivered.
Rates = tuple[Fraction, Fraction]
_NONE: Rates = (Fraction(0), Fraction(0))

_MAX_SITES = 1000
_MAX_LINES = 1000
_MAX_NAMED = 3
_MAX_OBJECTS = 8
_MAX_LOSSES = 32
_MAX_BREAKS = 64
_MAX_INSETS = 4
_MAX_OPENED = 12
_MAX_PARTS = 64
_MAX_BUNDLES = 256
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


def _delivers(case: Case) -> bool:
    return case.failure is None and case.kind in ("placement", "replay")


def _drained_text(nodes: Sequence[str]) -> str:
    """Name the first nodes that maintenance keeps traffic away from."""
    more = len(nodes) - _MAX_NAMED
    names = ", ".join(nodes[:_MAX_NAMED]) + (f" and {more} more" if more > 0 else "")
    return f"drained: {names}"


def _short_names(names: Sequence[str]) -> list[str]:
    """Leave out the path that several names share."""
    if len(names) < 2:
        return list(names)
    paths = [name.split("/") for name in names]
    shared = 0
    while len({tuple(path[: shared + 1]) for path in paths}) == 1:
        shared += 1
    return ["/".join(path[shared:]) or path[-1] for path in paths]


def _keep(
    items: Collection[_T],
    limit: int,
    first: Collection[_T],
    second: Collection[_T] = (),
) -> list[_T]:
    """Bound a list and keep its order; ``first`` is dropped last, ``second`` before it."""
    if len(items) <= limit:
        return list(items)
    kept = set(
        sorted(items, key=lambda item: (item not in first, item not in second))[:limit]
    )
    return [item for item in items if item in kept]


def city_groups(places: Mapping[Site, Position | None]) -> list[list[Site]]:
    """Put sites that stand at one point together; the rest are in no city."""
    cities: dict[tuple[float, float], list[Site]] = {}
    for site, place in places.items():
        if place is not None:
            latitude, longitude = place.point
            key = one_name((round(latitude, 6), round(longitude, 6)))
            cities.setdefault(key, []).append(site)
    return list(cities.values())


def city_site(sites: Sequence[Site], places: Mapping[Site, Position | None]) -> Site:
    """The site that stands for a city: the one that states its coordinates, if any."""
    for site in sites:
        place = places[site]
        assert place is not None
        if place.source in ("stated", "inherited"):
            inherited = place.inherited_from
            return site if inherited is None else ("physical", inherited)
    return sites[0]


class Received:
    """What one case offered to each receiver and delivered there, each flow once.

    ``spots`` are cities by their position, and sites outside every city. What
    goes to several sites of a spot at once is also in ``within``. A flow to
    several spots at once is in ``several`` alone.
    """

    def __init__(self) -> None:
        self.sites: dict[Site, Rates] = {}
        self.spots: dict[int | Site, Rates] = {}
        self.within: dict[int | Site, Rates] = {}
        self.several: Rates = _NONE

    def add(self, sites: set[Site], spots: set[int | Site], rates: Rates) -> None:
        def with_these(total: Rates) -> Rates:
            return total[0] + rates[0], total[1] + rates[1]

        if len(sites) == 1:
            (site,) = sites
            self.sites[site] = with_these(self.sites.get(site, _NONE))
        if len(spots) == 1:
            (spot,) = spots
            self.spots[spot] = with_these(self.spots.get(spot, _NONE))
            if len(sites) > 1:
                self.within[spot] = with_these(self.within.get(spot, _NONE))
        else:
            self.several = with_these(self.several)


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
        self._order = {site: index for index, site in enumerate(self._nodes)}
        self._inside: dict[Site, list[WireID]] = {}
        self._between: dict[Pair, list[WireID]] = {}
        for key in base.wires:
            place = self.sites_of(("wire", key))
            if len(place) == 1:
                self._inside.setdefault(place[0], []).append(key)
            else:
                a, b = place
                self._between.setdefault((a, b), []).append(key)

        self._rows: dict[frozenset[str], dict[Site, tuple[int | None, int | None]]] = {}
        self._capacities: dict[WireID, Fraction] = {}
        units = cast("_WireTable", base.wires).model.units
        self._unit = getattr(units.rate, "value", "")
        self._ends: dict[tuple[str, ...], tuple[set[Site], set[int | Site]]] = {}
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
        self._cities = city_groups(self._place)
        self._city = {
            site: index for index, sites in enumerate(self._cities) for site in sites
        }
        self._map: NetworkMap | None = None
        if not self._cities:
            return
        points = [self._point(sites[0]) for sites in self._cities]
        stands = vectors(points)
        wires = {
            key: (points[self._city[a]], points[self._city[b]])
            for (a, b), keys in self._between.items()
            if a in self._city and b in self._city and self._city[a] != self._city[b]
            for key in keys
        }
        self._map = NetworkMap(geography, wires, stands, self._nodes, graph)
        named = [city_site(sites, self._place) for sites in self._cities]
        names = [address for _, address in named]
        # A name can be that of another place too: the site tells them apart.
        self._city_views = [
            {"name": name, "label": label, "site": ref_json(site), "x": x, "y": y}
            for site, name, label, (x, y) in zip(
                named,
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

    def wires_of(self, route: object) -> Collection[WireID]:
        """The links that follow a route, by its position on the map."""
        routes = [] if self._map is None else self._map.routes
        if type(route) is not int or not 0 <= route < len(routes):
            raise ValueError(f"A route is its position among the map's {len(routes)}")
        return routes[route].wires

    def sites_of(self, ref: Ref) -> list[Site]:
        """The site of a node, or the sites that a link joins, in the order of the map."""
        kind, address = ref
        nodes = {"node": (address,), "wire": address[1:]}.get(kind, ())
        sites = {self._site[node] for node in nodes if node in self._site}
        return sorted(sites, key=self._order.__getitem__)

    def objects_of(self, sites: Sequence[Site]) -> Iterator[Ref]:
        """The nodes of a site and the links inside it, or the links between two."""
        for site in sites:
            if site not in self._nodes:
                raise ValueError(f"The network has no site {site[1]!r}")
        if len(sites) == 1:
            yield from (("node", address) for address in self._nodes[sites[0]])
            wires = self._inside.get(sites[0], [])
        else:
            a, b = sites
            wires = [*self._between.get((a, b), []), *self._between.get((b, a), [])]
        yield from (("wire", key) for key in wires)

    def passing(
        self, wires: Mapping[WireID, Fraction], state: CaseState | None
    ) -> dict[str, Any]:
        """Count links and add up the shares of their capacity."""
        shares = (share * self._capacity([key], state) for key, share in wires.items())
        return {
            "text": self._wires_text(wires, state),
            "capacity": float(sum(shares, Fraction(0))),
            "unit": self._unit,
        }

    def wires_drawn(self, view: Mapping[str, Any]) -> dict[str, list]:
        """The links behind each line, route and inner bundle of a view."""
        routes = () if self._map is None else self._map.routes[:MAX_ROUTES]
        insets = []
        for inset in view["insets"]:
            place = inset["ref"]["id"]
            parts = [
                (part["ref"]["kind"], part["ref"]["id"]) for part in inset["parts"]
            ]
            joined = self._between if inset["ref"]["kind"] == "city" else {}
            if not joined:
                for key in self._inside.get((inset["ref"]["kind"], place), ()):
                    a, b = sorted(key[1:])
                    joined.setdefault((("node", a), ("node", b)), []).append(key)
            pairs = [[parts[end] for end in item["ends"]] for item in inset["bundles"]]
            insets.append([joined[a, b] for a, b in pairs])
        sites = [(site["ref"]["kind"], site["ref"]["id"]) for site in view["sites"]]
        return {
            "lines": [
                self._between[sites[a], sites[b]]
                for a, b in (line["ends"] for line in view["lines"])
            ],
            "routes": [list(route.wires) for route in routes],
            "insets": insets,
        }

    def marks(
        self,
        view: Mapping[str, Any],
        refs: Iterable[Ref],
        wires: Set[WireID],
        nodes: Iterable[str],
    ) -> dict[str, list]:
        """The positions in a view of some objects, their links and their nodes."""
        routes: set[int] = set()
        for kind, address in refs if self._map is not None else ():
            assert self._map is not None
            if kind == "physical":
                routes |= self._map.routes_over(cast(str, address))
            elif kind == "wire":
                routes.update(self._map.over.get(cast("WireID", address), ()))
        stand = {self._site[node] for node in nodes if node in self._site}
        drawn = self.wires_drawn(view)

        def passing(items: Sequence[Collection[WireID]]) -> list[int]:
            return [i for i, keys in enumerate(items) if not wires.isdisjoint(keys)]

        return {
            "routes": sorted(index for index in routes if index < MAX_ROUTES),
            "sites": [
                index
                for index, site in enumerate(view["sites"])
                if (site["ref"]["kind"], site["ref"]["id"]) in stand
            ],
            "lines": passing(drawn["lines"]),
            "insets": [passing(inset) for inset in drawn["insets"]],
        }

    def map_view(self) -> dict[str, Any]:
        """Return what does not change with a case: outline, routes and counts."""
        if self._map is None:
            return {"layout": "plain"}
        return {"layout": "map", **self._map.view()}

    def view(
        self,
        case: Case,
        offset: int,
        state: CaseState,
        scale: Fraction,
        demand: str | None = None,
        opened: object = None,
    ) -> dict:
        """Return the network with what one case took down and lost.

        ``scale`` is the ``largest_loss`` of the run.
        """
        asked = self._ends_of_all(case.offered if _delivers(case) else self._demands)
        received = self._received(case)
        losses = received and self._losses(case, received, scale)
        breaks, omitted = self._breaks(case, state)
        return {
            "ref": _case_ref(case, offset),
            **self._view(
                state, received, losses, case.rate_unit, answer_lines(case)[:1], asked
            ),
            "routes": self._routes(state),
            "route_capacities": self._route_capacities(state),
            "breaks": breaks,
            "breaks_omitted": omitted,
            "losses": losses,
            "demand": self._followed(demand),
            **self._insets(state, received, asked, demand, opened),
        }

    def plain_view(self, demand: str | None = None, opened: object = None) -> dict:
        """Return the network by itself, before any case."""
        asked = self._ends_of_all(self._demands)
        return {
            "ref": None,
            **self._view(None, None, None, "", [], asked),
            "routes": [],
            "route_capacities": {},
            "breaks": [],
            "breaks_omitted": 0,
            "losses": None,
            "demand": self._followed(demand),
            **self._insets(None, None, asked, demand, opened),
        }

    def _followed(self, demand: str | None) -> dict | None:
        if demand is None:
            return None
        if demand not in self._demands:
            raise ValueError(f"The network has no demand {demand!r}")
        return {"name": demand, **self.ends_of([demand])[demand]}

    def _view(
        self,
        state: CaseState | None,
        received: Received | None,
        losses: Mapping | None,
        unit: str,
        answer: list[str],
        asked: frozenset[str],
    ) -> dict[str, Any]:
        reached = {
            pair
            for pair, wires in self._between.items()
            if any(_wire_state(state, key) != "up" for key in wires)
        }
        hurt = {site for pair in reached for site in pair}
        rates = {} if received is None else received.sites
        hurt.update(site for site, (offer, arrived) in rates.items() if offer > arrived)
        if losses is not None:
            for item in losses["items"]:
                hurt |= self._stand(self._demands[item["demand"]].sources)[0]
        if received is not None and received.several[0] > received.several[1]:
            line = delivery_lines([delivery_view(*received.several, unit)])[0]
            answer = [*answer, f"demands to several cities at once: {line}"]
        drawn = self._drawn(asked)
        ends = {self._site.get(node, ("node", node)) for node in asked}
        sites = _keep(drawn, _MAX_SITES, hurt, ends)
        position = {site: index for index, site in enumerate(sites)}
        between = {
            pair: wires for pair, wires in self._between.items() if pair[0] in drawn
        }
        pairs = [pair for pair in between if position.keys() >= set(pair)]
        leaving = {pair for pair in pairs if not ends.isdisjoint(pair)}
        lines = _keep(pairs, _MAX_LINES, reached, leaving)
        inside = [self._inside[site] for site in drawn if site in self._inside]
        wires = [key for keys in (*between.values(), *inside) for key in keys]
        links = self._wires_text(wires, state)
        if state is not None and state.nodes_drained:
            links += f", {_drained_text(tuple(state.nodes_drained))}"
        apart = len(self._nodes) - len(drawn)
        return {
            "text": [
                *answer,
                links,
                f"{_count(len(drawn), 'site')} and "
                f"{_count(len(between), 'connection')} between them",
                *(
                    [f"{_count(apart, 'site')} of other networks, without its demands"]
                    if apart
                    else []
                ),
            ],
            "unit": self._unit,
            "cities": self._cities_view(received, unit),
            "sites": [
                {
                    **self._site_view(site, rates.get(site), unit, state),
                    "network": drawn[site][0],
                    "row": drawn[site][1],
                }
                for site in sites
            ],
            "lines": [
                {
                    "ends": [position[site] for site in pair],
                    **self._line_view(self._between[pair], state),
                    "capacity": None
                    if self._map
                    else float(self._capacity(self._between[pair], state)),
                }
                for pair in lines
            ],
            "omitted": {
                "sites": len(drawn) - len(sites),
                "lines": len(between) - len(lines),
            },
        }

    def _cities_view(self, received: Received | None, unit: str) -> list[dict]:
        cities = []
        for index, view in enumerate([] if self._map is None else self._city_views):
            rates = within = None
            if received is not None:
                rates, within = received.spots.get(index), received.within.get(index)
            city = {**view, **self._received_view(rates, unit, "city")}
            city["several"] = None
            if within is not None:
                city["several"] = delivery_view(*within, unit)
                line = delivery_lines([city["several"]])[0]
                city["text"].append(
                    f"of these, to several of its sites at once: {line}"
                )
            cities.append(city)
        return cities

    @staticmethod
    def _received_view(rates: Rates | None, unit: str, place: str) -> dict[str, Any]:
        """Return what a place received of the demands to it, and the text of it."""
        if rates is None:
            return {"delivery": None, "text": []}
        delivery = delivery_view(*rates, unit)
        line = delivery_lines([delivery])[0]
        return {"delivery": delivery, "text": [f"demands to this {place}: {line}"]}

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
                        {k: v for k, v in wires.items() if state.state(k) == "down"},
                        state.capacities,
                    )
                ),
            }
            for index, wires in sorted(reached.items())
        ]

    def _route_capacities(self, state: CaseState) -> dict[int, float]:
        """The capacity of each route with a link that campaigns gave another one."""
        if self._map is None:
            return {}
        changed = {
            index
            for key in state.capacities
            for index in self._map.over.get(key, ())
            if index < MAX_ROUTES
        }
        return {
            index: float(
                self._map.capacity(self._map.routes[index].wires, state.capacities)
            )
            for index in sorted(changed)
        }

    def _breaks(self, case: Case, state: CaseState) -> tuple[list[dict], int]:
        """Say where each thing that failed by itself stands.

        ``city`` is set for a site, a node, or a link inside a city.
        """
        failed: dict[Ref, None] = {}
        effects: FailureEffects | None = None
        model = cast("_WireTable", self._base.wires).model
        for cause in state.causes:
            if cause["effect"] != "down":
                continue
            element = cause["element"]
            ref, _ = cause_target(element, self._base)
            if ref is not None:
                if self._map is not None:
                    failed[ref] = None
            elif "link" in element:
                if effects is None:
                    from netlab_model import FailureEffects

                    effects = FailureEffects(model)
                choice = effects.resolve(
                    cause, expand_groups=effects.expands(case.study)
                )
                if choice is None:
                    continue
                for row, _, _ in choice.action.wire_rows:
                    a, b = effects.ends(row)
                    key = (
                        model.links.addresses[row],
                        model.nodes.addresses[a],
                        model.nodes.addresses[b],
                    )
                    if state.outage(key):
                        failed["wire", key] = None
        if self._map is None:
            return [], len(failed)
        breaks = []
        for ref in failed:
            kind, key = ref
            if kind == "wire":
                name = _wire_name(cast("WireID", key))
                paths = self._map.wire_paths(cast("WireID", key))
                sites = [self._site[node] for node in key[1:]]
            elif kind == "node":
                name = cast(str, key)
                paths = []
                sites = self.sites_of(ref)
                if not sites and (place := self._base.nodes[name].site) is not None:
                    sites = [("physical", place)]
            else:
                name = cast(str, key)
                paths = self._map.physical_paths(name)
                sites = [(kind, name)]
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

    def ends_of(self, demands: Iterable[str]) -> dict[str, dict[str, list[dict]]]:
        """List the sites where each of some demands starts and ends."""
        ends = {}
        for name in demands:
            demand = self._demands.get(name)
            if demand is None:
                raise ValueError(f"The run has no demand {name!r}")
            ends[name] = {
                "from": self._ends_view(demand.sources),
                "to": self._ends_view(demand.destinations),
            }
        return ends

    def _ends_view(self, nodes: Iterable[str]) -> list[dict]:
        """List the sites of a demand's ends, or an end that has none."""
        sites = dict.fromkeys(self._site.get(node, ("node", node)) for node in nodes)
        return [
            {
                "ref": ref_json(site),
                "name": site[1],
                "label": site[1]
                if (city := self._city.get(site)) is None
                else self._city_views[city]["label"],
            }
            for site in sites
        ]

    def _stand(self, nodes: tuple[str, ...]) -> tuple[set[Site], set[int | Site]]:
        """The sites of some nodes, and their cities or the sites outside a city."""
        found = self._ends.get(nodes)
        if found is None:
            sites = {self._site.get(node, ("node", node)) for node in nodes}
            spots = {self._city.get(site, site) for site in sites}
            found = self._ends[nodes] = sites, spots
        return found

    def _flows(self, case: Case) -> Iterator[tuple[tuple[str, ...], Rates]]:
        """List what a case offered and delivered, as finely as the sites need it."""
        delivered, split = case.delivered, set()
        for name, rate in case.offered.items():
            ends = self._demands[name].destinations
            if len(self._stand(ends)[0]) == 1:
                yield ends, (rate.amount, delivered[name].amount)
            else:
                split.add(name)
        if split:
            for leaf in case.leaves:
                if leaf.demand in split:
                    rates = leaf.offered.amount, leaf.delivered.amount
                    yield leaf.destinations, rates

    def _received(self, case: Case) -> Received | None:
        if not _delivers(case):
            return None
        received = Received()
        for ends, rates in self._flows(case):
            received.add(*self._stand(ends), rates)
        return received

    def largest_loss(self, cases: Iterable[Case]) -> Fraction:
        """The most that one city, or one site outside a city, loses in any case."""
        ranked = [(_lost(case), case) for case in cases if _delivers(case)]
        ranked.sort(key=lambda row: -row[0])
        most = Fraction(0)
        for lost, case in ranked:
            # No receiver loses more than the whole case.
            if lost <= most:
                break
            received = cast(Received, self._received(case))
            for offered, delivered in received.spots.values():
                most = max(most, offered - delivered)
        return most

    def _losses(self, case: Case, received: Received, scale: Fraction) -> dict:
        """List the demands that lose traffic, the greatest loss first."""
        unit, offered, delivered = case.rate_unit, case.offered, case.delivered
        lost = {
            name: rate.amount - delivered[name].amount
            for name, rate in offered.items()
            if rate.amount > delivered[name].amount
        }
        # A replayed table says how much was lost, but not for lack of what.
        known = case.kind == "placement"
        by_path = case.lost_path if known else {}
        by_capacity = case.lost_capacity if known else {}

        def causes(names: Iterable[str]) -> dict[str, Any]:
            if not known:
                return {"lost_path": None, "lost_capacity": None, "cause": None}
            path = sum((by_path[name].amount for name in names), Fraction(0))
            room = sum((by_capacity[name].amount for name in names), Fraction(0))
            return {
                "lost_path": _exact(path, unit),
                "lost_capacity": _exact(room, unit),
                "cause": loss_cause(path, room, unit),
            }

        shown = sorted(lost, key=lambda name: -lost[name])[:_MAX_LOSSES]
        views = [
            delivery_view(offered[name].amount, delivered[name].amount, unit)
            for name in shown
        ]
        items = [
            {
                "demand": name,
                **self.ends_of([name])[name],
                "delivery": delivery,
                **causes([name]),
                "text": text,
            }
            for name, delivery, text in zip(
                shown, views, delivery_lines(views), strict=True
            )
        ]
        total = _count(len(offered), "demand")
        text = f"{len(lost)} of {total} lose{'s' if len(lost) == 1 else ''} traffic"
        whole = causes(tuple(lost))
        if whole["cause"]:
            text += f": {whole['cause']}"
        return {
            "total": len(lost),
            "text": text if lost else "no demand loses traffic",
            "delivery": _delivery(case),
            **whole,
            "several": delivery_view(*received.several, unit)
            if received.several[0]
            else None,
            "scale": _exact(scale, unit),
            "items": items,
        }

    def _site_view(
        self,
        site: Site,
        rates: Rates | None,
        unit: str,
        state: CaseState | None,
    ) -> dict[str, Any]:
        nodes, inside = self._nodes[site], self._inside.get(site, [])
        failed = {} if state is None else state.nodes_down
        down = [address for address in nodes if address in failed]
        place = self._place[site]
        received = self._received_view(rates, unit, "site")
        text = [_count(len(nodes), "node") + (f", {len(down)} down" if down else "")]
        drains = () if state is None else state.nodes_drained
        drained = [address for address in nodes if address in drains]
        if drained:
            text[0] += f", {_drained_text(drained)}"
        if inside:
            text.append(f"{self._wires_text(inside, state)}, inside the site")
        text += received["text"]
        ordered = [*down, *(address for address in nodes if address not in down)]
        return {
            "ref": ref_json(site),
            "name": site[1],
            "city": self._city.get(site),
            "source": None if place is None else place.source,
            "state": "down" if len(down) == len(nodes) else "reduced" if down else "up",
            "loses_traffic": rates is not None and rates[0] > rates[1],
            **received,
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
            "links": len(wires),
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

    def _capacity(self, wires: Iterable[WireID], state: CaseState | None) -> Fraction:
        """What some links carry each way; of two directions, the larger."""
        total = Fraction(0)
        for key in wires:
            if state is not None and key in state.capacities:
                total += state.capacities[key]
                continue
            if key not in self._capacities:
                sides = self._base.wire_summary(key).directions
                self._capacities[key] = max(side.capacity.amount for side in sides)
            total += self._capacities[key]
        return total

    def _drawn(
        self, asked: frozenset[str]
    ) -> Mapping[Site, tuple[int | None, int | None]]:
        """The sites to draw, each with its network and row if there is no map.

        Of several networks these are the ones that the demands of a case use.
        """
        if asked not in self._rows:
            order = self._order
            if self._map is not None:
                self._rows[asked] = dict.fromkeys(order, (None, None))
            else:
                pairs = [(order[a], order[b]) for a, b in self._between]
                ends = {order[self._site[node]] for node in asked}
                stand = rows(len(order), pairs, ends)
                used = {stand[end][0] for end in ends}
                self._rows[asked] = {
                    site: at
                    for site, at in zip(self._nodes, stand, strict=True)
                    if not used or at[0] in used
                }
        return self._rows[asked]

    def _ends_of_all(self, demands: Iterable[str]) -> frozenset[str]:
        """The nodes where some demands start or end."""
        return frozenset(
            node
            for name in demands
            for ends in (self._demands[name].sources, self._demands[name].destinations)
            for node in ends
        )

    def _place_of(self, site: Site) -> Site | int:
        """The city around a site, if there are other sites in it, or the site."""
        city = self._city.get(site)
        return site if city is None or len(self._cities[city]) == 1 else city

    def _insets(
        self,
        state: CaseState | None,
        received: Received | None,
        asked: frozenset[str],
        demand: str | None,
        opened: object,
    ) -> dict[str, Any]:
        """Show the inside of some cities and sites.

        Without a choice these are the places with a failure inside, the
        greatest loss first, and sites that no link leaves.
        """
        failed: dict[Site | int, None] = {}
        down = () if state is None else state.nodes_down
        touched = () if state is None else (*state.directions, *state.losses)
        for node in down:
            if node in self._site:
                failed[self._place_of(self._site[node])] = None
        for key in dict.fromkeys(touched):
            if _wire_state(state, key) != "up":
                a, b = (self._place_of(self._site[end]) for end in key[1:])
                if a == b:
                    failed[a] = None
        # A place that is down as a whole says so by itself.
        drawn = self._drawn(asked)
        inside = [
            place
            for place in failed
            if self._sites_in(place)[0] in drawn
            and any(
                node not in down
                for site in self._sites_in(place)
                for node in self._nodes[site]
            )
        ]
        spots = {} if received is None else received.spots

        def lost(place: Site | int) -> Fraction:
            spot = place if isinstance(place, int) else self._city.get(place, place)
            offered, delivered = spots.get(spot, _NONE)
            return offered - delivered

        inside.sort(key=lambda place: -lost(place))
        if opened is None:
            chosen = inside[:_MAX_INSETS]
            if self._map is None and not self._between:
                alone = (site for site in drawn if len(self._nodes[site]) > 1)
                chosen = list(dict.fromkeys((*chosen, *alone)))[:_MAX_INSETS]
        else:
            chosen = self._chosen(opened)
        ends = None if demand is None else self._demands[demand]
        return {
            "insets": [self._inset(place, state, asked, ends) for place in chosen],
            "insets_total": len(inside),
        }

    def _sites_in(self, place: Site | int) -> Sequence[Site]:
        return self._cities[place] if isinstance(place, int) else [place]

    def _chosen(self, opened: object) -> list[Site | int]:
        """Read the places that a request opens."""
        if not isinstance(opened, (list, tuple)) or len(opened) > _MAX_OPENED:
            raise ValueError(f"opened lists at most {_MAX_OPENED} cities or sites")
        chosen: dict[Site | int, None] = {}
        for ref in opened:
            kind, at = (
                (ref.get("kind"), ref.get("id"))
                if isinstance(ref, dict)
                else (None, ref)
            )
            if kind == "city" and type(at) is int and 0 <= at < len(self._cities):
                chosen[at] = None
            elif isinstance(at, str) and (site := (str(kind), at)) in self._nodes:
                chosen[site] = None
            else:
                raise ValueError(f"The network has no {kind} {at!r} to open")
        return list(chosen)

    def _inset(
        self,
        place: Site | int,
        state: CaseState | None,
        asked: frozenset[str],
        demand: Any,
    ) -> dict:
        """Show the sites of a city, or the nodes of a site, and the links inside."""
        members: list[Any]
        joined: dict[tuple[Any, Any], list[WireID]] = {}
        inner = [
            key for site in self._sites_in(place) for key in self._inside.get(site, ())
        ]
        if isinstance(place, int):
            members = self._cities[place]
            joined = {
                pair: wires
                for pair, wires in self._between.items()
                if self._city.get(pair[0]) == self._city.get(pair[1]) == place
            }
            inner += [key for keys in joined.values() for key in keys]
            nodes = {site: self._nodes[site] for site in members}
            views = {site: self._site_view(site, None, "", state) for site in members}
            names = [site[1] for site in members]
            name = self._city_views[place]["name"]
        else:
            members = self._nodes[place]
            for key in inner:
                a, b = sorted(key[1:])
                joined.setdefault((a, b), []).append(key)
            nodes = {node: [node] for node in members}
            down = () if state is None else state.nodes_down
            views = {
                node: {
                    "ref": ref_json(("node", node)),
                    "name": node,
                    "state": "down" if node in down else "up",
                    "text": ["down"] if node in down else [],
                }
                for node in members
            }
            names, name = members, place[1]
        hurt = {
            pair
            for pair, keys in joined.items()
            if any(_wire_state(state, key) != "up" for key in keys)
        }
        ends = (
            []
            if demand is None
            else [("from", {*demand.sources}), ("to", {*demand.destinations})]
        )
        first = {member for pair in hurt for member in pair}
        first.update(member for member in members if views[member]["state"] != "up")
        first.update(
            m for m in members for _, at in ends if not at.isdisjoint(nodes[m])
        )
        shown = _keep(members, _MAX_PARTS, first)
        position = {member: index for index, member in enumerate(shown)}
        pairs = [pair for pair in joined if position.keys() >= set(pair)]
        bundles = _keep(pairs, _MAX_BUNDLES, hurt)
        stand = rows(
            len(shown),
            [(position[a], position[b]) for a, b in bundles],
            {position[m] for m in shown if not asked.isdisjoint(nodes[m])},
        )
        short = dict(zip(members, _short_names(names), strict=True))
        return {
            "ref": {"kind": "city", "id": place}
            if isinstance(place, int)
            else ref_json(place),
            "city": place if isinstance(place, int) else self._city.get(place),
            "name": name,
            "label": self._city_views[place]["label"]
            if isinstance(place, int)
            else name,
            "text": [self._wires_text(inner, state)] if inner else [],
            "parts": [
                {
                    **{
                        key: views[member][key]
                        for key in ("ref", "name", "state", "text")
                    },
                    "label": short[member],
                    "nodes": len(nodes[member]),
                    "ends": [
                        end for end, at in ends if not at.isdisjoint(nodes[member])
                    ],
                    "network": network,
                    "row": row,
                }
                for member, (network, row) in zip(shown, stand, strict=True)
            ],
            "bundles": [
                {
                    "ends": [position[a], position[b]],
                    **self._line_view(joined[a, b], state),
                    "capacity": float(self._capacity(joined[a, b], state)),
                }
                for a, b in bundles
            ],
            "omitted": {
                "parts": len(members) - len(shown),
                "bundles": len(joined) - len(bundles),
            },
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
