"""The boundary that holds a healthy network, against hand counts and enumeration."""

import json
import random
from collections import defaultdict
from fractions import Fraction
from itertools import combinations

import netlab_model as nm
import pytest
import yaml

import netlab
from netlab import ModelJob, compare, read_run, readings, run_jobs
from netlab._bottleneck import (
    _Crossing,
    _leaving,
    _places,
    _Search,
    bottleneck,
    corridor_wires,
)
from netlab._map import labels
from netlab._offers import compare_offers, load_ranges
from netlab._view_graph import Graph, ref_json
from netlab._view_sites import SiteMap, city_site
from netlab._view_summary import (
    _load_rows,
    bottleneck_facts,
    boundary_name,
    load_text,
)
from netlab.results import Quantity
from netlab.topology import topology
from netlab.views import (
    ScreenStudy,
    comparison_report,
    screen_summary,
    study_view,
    summary_text,
    summary_view,
)


def _document(links, demands, *, resolution=0.5, routing="shortest_paths", **changes):
    """A network of single-node places. ``links`` maps two names to capacities."""
    nodes = sorted({end for ends in links for end in ends[:2]})
    question = {"type": "max_scale", "demands": list(demands), "resolution": resolution}
    forwarding = {"routing": routing}
    if routing == "centralized_te":
        forwarding |= {"admission": "controlled", "source_allocation": "optimized"}
    return {
        "units": {"rate": "Gb/s", "resolution": 1},
        "network": {
            "nodes": {name: {} for name in nodes},
            "links": {
                "-".join(ends): {
                    "ends": list(ends[:2]),
                    "capacity": dict(zip(ends, capacity, strict=False))
                    if isinstance(capacity, tuple)
                    else capacity,
                }
                for ends, capacity in links.items()
            },
        },
        "domains": {"net": {"nodes": "**", "forwarding": forwarding}},
        "demands": demands,
        "questions": {"most": question | changes},
    }


def _solve(document, name="most"):
    model = nm.build_model(nm.read_document(yaml.safe_dump(document), name="m.yaml"))
    return netlab.run(model)[name]


def _bottleneck(document, name="most"):
    return bottleneck(_solve(document, name).cases[0])


def _text(document):
    model = nm.build_model(nm.read_document(yaml.safe_dump(document), name="m.yaml"))
    (question,) = summary_view(netlab.run(model))["questions"]
    return question["text"]


def _numbers(view, *names):
    boundary = view["boundary"]
    return tuple(
        Fraction((boundary if name in boundary else view)[name]["exact"])
        for name in names
    )


# Hand counts


def test_each_direction_of_a_boundary_has_its_own_capacity():
    # 8 units leave A at scale 1 over 20; 5 enter it over 9, so 2 does not fit.
    demands = {
        "out": {"source": "A", "destination": "B", "rate": 8},
        "back": {"source": "B", "destination": "A", "rate": 5},
    }
    document = _document({("A", "B"): (20, 9)}, demands)
    view = _bottleneck(document)
    assert (view["status"], view["boundary"]["direction"]) == ("established", "out")
    # Into A is out of B, and one boundary has one name.
    assert view["boundary"]["places"] == ["B"]
    assert _numbers(view, "scale", "next_scale", "capacity", "limit") == (
        Fraction(3, 2),
        2,
        9,
        Fraction(3, 2),
    )
    assert _numbers(view, "needed", "needed_next") == (8, 10)
    assert _text(document) == [
        "scale 1.5 · bottleneck proof: B, out, 1 corridor",
        "9 Gb/s of capacity, 10 needed at 2",
    ]


def test_a_group_crosses_only_when_every_choice_is_across():
    links = {("A", "B"): 4, ("B", "C"): 100, ("A", "D"): 100}
    combined = {
        "source": ["A", "D"],
        "destination": ["B", "C"],
        "mode": "combine",
        "rate": 3,
    }
    # Both sources stand on one side of A-B, and both destinations on the other.
    view = _bottleneck(_document(links, {"d": combined}, routing="centralized_te"))
    assert view["status"] == "established"
    assert _numbers(view, "capacity", "needed_next") == (4, 5)
    # C can also be served from B, so nothing has to cross A-B.
    served = combined | {"source": ["A", "B"], "destination": "C"}
    view = _bottleneck(_document(links, {"d": served}, routing="centralized_te"))
    assert {"A", "D"} != set(view["boundary"]["places"])
    assert _numbers(view, "capacity") == (100,)


def test_text_calls_a_boundary_that_proves_the_limit_a_proof():
    links = {
        ("A", "B"): (17, 13),
        ("B", "C"): (22, 6),
        ("B", "D"): (4, 1),
        ("B", "E"): (23, 14),
        ("E", "F"): (10, 26),
    }
    demands = {
        name: {
            "source": list(source),
            "destination": list(target),
            "mode": "combine",
            "rate": rate,
        }
        for name, source, target, rate in (
            ("one", "CE", "B", 8),
            ("two", "BDA", "EFC", 3),
            ("three", "ADE", "C", 7),
        )
    }
    document = _document(links, demands, resolution=1, routing="centralized_te")
    view = _bottleneck(document)
    # C, D, E, F can send 21 to A, B. C, E, F can send only 20 to A, B, D.
    # Both cuts have to carry 24 at scale 3, so either proves the same limit.
    assert _numbers(view, "scale", "next_scale", "capacity", "needed_next") == (
        2,
        3,
        21,
        24,
    )
    assert _text(document)[0] == "scale 2 · bottleneck proof: B and A, in, 3 corridors"
    assert bottleneck_facts(view)[0]["label"] == "Boundary proving the limit"


def test_every_scale_is_rounded_over_the_flows_again():
    # 3 divides into 2 for B and 1 for C; 6 into 3 and 3, which A-B still carries.
    demand = {"source": "A", "destination": ["B", "C"], "mode": "pairwise", "rate": 3}
    links = {("A", "B"): 3, ("A", "C"): 6}
    view = _bottleneck(_document(links, {"d": demand}))
    assert _numbers(view, "scale", "next_scale", "limit") == (2, Fraction(5, 2), 2)
    assert _numbers(view, "needed", "capacity", "needed_next") == (3, 3, 4)
    assert (view["status"], view["boundary"]["places"]) == ("established", ["B"])


def test_every_demand_rounds_up_to_its_own_units():
    # At 2.5 the exact 2.5 fits in 3, but each demand needs 2 whole units.
    demands = {
        f"d{priority}": {
            "source": "A",
            "destination": "B",
            "rate": 0.5,
            "priority": priority,
        }
        for priority in (0, 1)
    }
    view = _bottleneck(_document({("A", "B"): 3}, demands))
    assert view["status"] == "established"
    assert _numbers(view, "scale", "quantum") == (2, 1)
    assert _numbers(view, "needed", "capacity", "needed_next") == (2, 3, 4)


def test_excused_traffic_does_not_have_to_cross():
    demands = {
        "up": {"source": "A", "destination": "B", "rate": 2},
        "gone": {"source": "A", "destination": "C", "rate": 4},
    }
    links = {("A", "B"): 7, ("B", "C"): 100}
    healthy = _document(links, demands)
    assert _numbers(_bottleneck(healthy), "scale", "needed_next") == (1, 9)
    down = healthy | {"network": json.loads(json.dumps(healthy["network"]))}
    down["failures"] = {"site": {"nodes": "C"}}
    down["questions"] = {
        "most": healthy["questions"]["most"] | {"failures": "site"},
    }
    lost = _solve(down).cases[1]
    # Without the traffic to C, 3.5 times 2 fits and 4 times 2 does not.
    assert lost.causes and lost.scale == Fraction(7, 2)
    assert _numbers(bottleneck(lost), "needed", "needed_next") == (7, 8)


@pytest.mark.parametrize(
    ("changes", "reason"), [({"up_to": 2}, "up_to"), ({}, "unbounded")]
)
def test_a_search_that_nothing_stopped_names_no_bottleneck(changes, reason):
    rate = 1 if reason == "up_to" else 0
    demand = {"source": "A", "destination": "B", "rate": rate}
    outcome = _solve(
        _document({("A", "B"): 100}, {"d": demand}, **changes)
        if reason == "up_to"
        else _document(
            {("A", "B"): 1},
            {"d": demand, "e": demand | {"rate": 1}},
        )
        | {
            "failures": {"end": {"nodes": "B"}},
            "questions": {
                "most": {
                    "type": "max_scale",
                    "demands": ["d", "e"],
                    "resolution": 0.5,
                    "failures": "end",
                }
            },
        }
    )
    case = outcome.cases[0 if reason == "up_to" else 1]
    assert case.stop_reason == reason
    assert bottleneck(case) is None


def test_traffic_inside_one_place_needs_no_boundary():
    document = _document(
        {("A", "B"): 5}, {"d": {"source": "A", "destination": "B", "rate": 3}}
    )
    document["physical"] = {"hall": {"attrs": {"lat": 40, "lon": -74}}}
    for node in document["network"]["nodes"].values():
        node["location"] = "/hall"
    view = _bottleneck(document)
    assert (view["reason"], view["boundary"]) == ("one-place", None)
    document["network"]["nodes"]["C"] = {}
    document["network"]["links"]["far"] = {"ends": ["A", "C"], "capacity": 5}
    assert _bottleneck(document)["reason"] == "no-boundary-found"
    assert _text(document) == [
        "scale 1.5 · bottleneck not established: "
        "no boundary with mandatory traffic was found"
    ]


def test_a_group_is_found_though_its_way_out_has_the_most_room():
    # Everything leaves {A, B} for {C, D} over A-C and B-D, the widest links.
    links = {("A", "B"): 1, ("A", "C"): 9, ("B", "D"): 9, ("C", "D"): 1}
    links |= {("a", "A"): 2, ("b", "B"): 2}
    demand = {
        "source": ["a", "b"],
        "destination": ["C", "D"],
        "mode": "combine",
        "rate": 4,
    }
    document = _document(links, {"d": demand}, resolution=0.1, routing="centralized_te")
    document["physical"] = {name: {} for name in "ABCD"}
    nodes = document["network"]["nodes"]
    for name in "ABCDab":
        nodes[name] = {"location": f"/{name.upper()}"}
    view = _bottleneck(document)
    boundary = view["boundary"]
    assert (sorted(boundary["places"]), boundary["direction"]) == (["A", "B"], "out")
    assert _numbers(view, "capacity", "needed", "limit") == (18, 4, Fraction(9, 2))


def test_equal_split_that_wastes_a_corridor_proves_nothing():
    # Equal shares of 9 fill A-C at 4 while A-B still has room for 11 more.
    links = {("A", "B"): 16, ("B", "D"): 16, ("A", "C"): 4, ("C", "D"): 4}
    demand = {"source": "A", "destination": "D", "rate": 2}
    document = _document(links, {"d": demand})
    view = _bottleneck(document)
    assert view["status"] == "not_established"
    assert _numbers(view, "scale", "limit") == (Fraction(9, 2), 10)
    assert _text(document) == [
        "scale 4.5 · bottleneck not established: "
        "no boundary between places rules out the next step",
        "nearest: A, out: 20 Gb/s of capacity allow 10",
        "at 4.5: 9 Gb/s must cross",
    ]
    # A page gives the 10 as a bound of this boundary, not as a scale that fits.
    facts = {one["label"]: one for one in bottleneck_facts(view)}
    across = facts["Scale across the boundary"]
    assert across["value"] == "up to 10"
    assert "other links can allow less" in across["message"]
    assert facts["Needed at scale 4.5"]["value"] == "9 Gb/s"


def test_the_scale_across_a_boundary_is_a_step_of_the_search():
    # The 20 of the boundary hold 6 2/3 times the 3 of the demand, and the steps are 0.5.
    links = {("A", "B"): 16, ("B", "D"): 16, ("A", "C"): 4, ("C", "D"): 4}
    demand = {"source": "A", "destination": "D", "rate": 3}
    view = _bottleneck(_document(links, {"d": demand}))
    facts = {one["label"]: one for one in bottleneck_facts(view)}
    across = facts["Scale across the boundary"]
    assert across["value"] == "up to 6.5"
    assert across["message"].startswith("The largest step of the scale at which ")


def test_a_network_too_large_for_the_exact_search_stays_open(monkeypatch):
    # No link alone has room for the 10 that the equal split cannot deliver at 5.
    links = {("A", "B"): 6, ("B", "D"): 6, ("A", "C"): 4, ("C", "D"): 4}
    demand = {"source": "A", "destination": "D", "rate": 2}
    document = _document(links, {"d": demand})
    whole = _bottleneck(document)
    assert whole["reason"] == "boundaries-ruled-out"
    monkeypatch.setattr("netlab._bottleneck._MOST_PAIRS", 0)
    assert _bottleneck(document) == whole | {"reason": None}
    assert _text(document)[0] == "scale 4.5 · bottleneck not established"


def test_the_nearest_boundary_is_the_one_that_lacks_the_most():
    # The equal split stops at 4. Both D and E are full at 10. At 20 D asks 40 of
    # 20 and E 11 of 6, but at 11, the first step that stops them, 22 and 7.
    links = {("A", "B"): 16, ("B", "D"): 16, ("A", "C"): 4, ("C", "D"): 4}
    links |= {("A", "E"): 6}
    demands = {
        "d": {"source": "A", "destination": "D", "rate": 2},
        "e": {"source": "A", "destination": "E", "rate": 0.55},
    }
    case = _solve(_document(links, demands, resolution=1)).cases[0]
    view = bottleneck(case)
    assert view["status"] == "not_established"
    boundary = view["boundary"]
    assert (boundary["places"], boundary["direction"]) == (["E"], "in")
    assert _numbers(view, "scale", "limit") == (4, 10)
    # The place comes first in the ends, whichever way the traffic goes.
    (one,) = corridor_wires(case, boundary, topology(case.model).wires)
    assert (one["ends"], one["from"], one["to"]) == (["E", "A"], "A", "E")
    assert [link for link, *_ in one["wires"]] == ["A-E"]


_WIDE = 5 * 10**15


@pytest.mark.parametrize(
    ("rooms", "extra", "place"),
    [
        # Both sides need 12e15 at 3. One unit of room more hides in a float.
        (((_WIDE, _WIDE + 1), (_WIDE, _WIDE)), 0, "B"),
        (((_WIDE, _WIDE), (_WIDE, _WIDE + 1)), 0, "A"),
        (((_WIDE, _WIDE), (_WIDE, _WIDE)), 0, "A"),
        # A quarter of a unit rounds up to one more that has to leave B.
        (((_WIDE, 7 * _WIDE // 10), (_WIDE, 7 * _WIDE // 10)), 0.25, "B"),
    ],
)
def test_the_nearest_boundary_is_chosen_by_whole_units(rooms, extra, place):
    # A link inside C stops the network at 1.
    links = {("C", "c"): 1}
    demands = {"local": {"source": "C", "destination": "c", "rate": 1}}
    for name, room in zip("AB", rooms, strict=True):
        links |= {(name, "C", str(at)): units for at, units in enumerate(room)}
        demands[name] = {"source": name, "destination": "C", "rate": 4 * 10**15}
    if extra:
        demands["extra"] = {"source": "B", "destination": "C", "rate": extra}
    document = _document(links, demands, resolution=1)
    document["physical"] = {name: {} for name in "ABC"}
    for name, node in document["network"]["nodes"].items():
        node["location"] = f"/{name.upper()}"
    view = _bottleneck(document)
    assert (view["status"], view["boundary"]["places"]) == ("not_established", [place])
    assert _numbers(view, "scale", "limit") == (1, 2)


@pytest.mark.parametrize(("rooms", "place"), [((2, 1), "B"), ((1, 2), "A")])
def test_the_bottleneck_is_chosen_by_whole_units(rooms, place):
    links = {
        (name, "C"): 2**53 + 2 + room for name, room in zip("AB", rooms, strict=True)
    }
    demands = {
        name: {"source": name, "destination": "C", "rate": 2**53 + 2} for name in "AB"
    }
    view = _bottleneck(_document(links, demands, resolution=1))
    assert (view["status"], view["boundary"]["places"]) == ("established", [place])


@pytest.mark.parametrize("unit", [1, 2**53, 2**62, 2**70])
def test_sums_of_any_size_keep_every_unit(unit):
    links = _crossings([([0], [2], 5 * unit + 1), ([1], [2], 5 * unit)], 0)
    single = [([0], [2], 6 * unit), ([1], [2], 6 * unit)]
    group = [([0], [1, 2], 6 * unit), ([1], [0, 2], 6 * unit)]
    assert _Search(3, links).quick(_crossings(single)) == {1}
    assert _Search(3, links).quick(_crossings(group)) == {1}


def test_no_scale_that_fits_can_still_have_a_bottleneck():
    demand = {"source": "A", "destination": "B", "rate": 9}
    document = _document({("A", "B"): 4}, {"d": demand})
    view = _bottleneck(document)
    assert (view["status"], view["scale"]) == ("established", None)
    assert view["boundary"]["needed"] is None
    assert _text(document) == [
        "No scale fits at this resolution · bottleneck proof: A, out, 1 corridor",
        "4 Gb/s of capacity, 5 needed at 0.5",
    ]


# Enumeration


def _oracle(document, scale):
    """What leaves every side at a scale, by placing that offer, and its capacity."""
    placed = document | {
        "demands": {
            name: demand | {"rate": float(Fraction(str(demand["rate"])) * scale)}
            for name, demand in document["demands"].items()
        },
        "questions": {
            "placed": {"type": "placement", "demands": list(document["demands"])}
        },
    }
    leaves = _solve(placed, "placed").cases[0].leaves
    links = document["network"]["links"].values()
    nodes = sorted(document["network"]["nodes"])
    return {
        frozenset(side): (
            sum(
                leaf.offered.amount
                for leaf in leaves
                if side.issuperset(leaf.sources) and side.isdisjoint(leaf.destinations)
            ),
            sum(
                link["capacity"][end]
                for link in links
                for end, other in (link["ends"], link["ends"][::-1])
                if end in side and other not in side
            ),
        )
        for size in range(1, len(nodes))
        for side in map(set, combinations(nodes, size))
    }


def _random_document(rng, routing):
    names = "ABCDEF"[: rng.randint(3, 6)]
    pairs = list(combinations(names, 2))
    chain = [(a, b) for a, b in zip(names, names[1:], strict=False)]
    chosen = {*chain, *rng.sample(pairs, rng.randint(0, len(pairs) // 2))}
    links = {pair: (rng.randint(2, 12), rng.randint(2, 12)) for pair in sorted(chosen)}
    demands = {}
    for index in range(rng.randint(1, 4)):
        ends = rng.sample(names, rng.randint(2, 3))
        cut = rng.randint(1, len(ends) - 1)
        demands[f"d{index}"] = {
            "source": ends[:cut],
            "destination": ends[cut:],
            "mode": rng.choice(["combine", "pairwise"]),
            "rate": rng.choice([0.5, 1, 1.5, 2, 3]),
            "priority": rng.randint(0, 2),
        }
    return _document(links, demands, routing=routing)


@pytest.mark.parametrize("seed", range(60))
def test_an_established_boundary_stops_every_routing(seed):
    rng = random.Random(seed)
    document = _random_document(rng, "shortest_paths")
    case = _solve(document).cases[0]
    view = bottleneck(case)
    assert view is not None and view["boundary"] is not None
    following = Fraction(view["next_scale"]["exact"])
    sides = _oracle(document, following)
    boundary = view["boundary"]
    side = frozenset(boundary["places"])
    if boundary["direction"] == "in":
        side = frozenset(document["network"]["nodes"]) - side
    need, capacity = sides[side]
    assert _numbers(view, "needed_next", "capacity") == (need, capacity)
    assert (view["status"] == "established") == (need > capacity)
    if view["status"] == "established":
        assert all(
            need <= capacity
            for need, capacity in _oracle(document, case.scale or 0).values()
        )
        free = _random_document(random.Random(seed), "centralized_te")
        best = _solve(free).cases[0].scale
        assert best is None or best < following
    else:
        # The limit of a boundary is its last step that still fits.
        limit = Fraction(boundary["limit"]["exact"])
        assert limit >= following
        # No other side stops the network sooner.
        assert all(
            need <= capacity for need, capacity in _oracle(document, limit).values()
        )
        for step, fits in ((limit, True), (limit + Fraction(1, 2), False)):
            need, capacity = _oracle(document, step)[side]
            assert (need <= capacity) is fits


def test_the_search_finds_most_boundaries_that_exist():
    found = existing = 0
    for seed in range(60):
        document = _random_document(random.Random(seed), "shortest_paths")
        view = _bottleneck(document)
        sides = _oracle(document, Fraction(view["next_scale"]["exact"]))
        existing += any(need > capacity for need, capacity in sides.values())
        found += view["status"] == "established"
    assert existing >= 20
    assert found == existing


def _grouped_network(rng):
    """Capacities by direction, and demands from any of some places to any of others."""
    count = rng.randint(4, 9)
    pairs = {(rng.randrange(place), place) for place in range(1, count)}
    share = rng.choice((0, 0.15, 0.4))
    pairs |= {pair for pair in combinations(range(count), 2) if rng.random() < share}
    capacity = {
        ends: rng.randint(1, 30)
        for pair in sorted(pairs)
        for ends in (pair, pair[::-1])
    }
    demands = []
    for _ in range(rng.randint(1, 4)):
        size = rng.randint(1, min(3, count - 1))
        ends = rng.sample(range(count), size + rng.randint(1, min(3, count - size)))
        demands.append((ends[:size], ends[size:], rng.randint(1, 12)))
    return count, capacity, demands


def _flows_that_stop(count, capacity, demands):
    """The flows at the first scale that some side stops, and at the one before.

    There the search has the fewest sides to find.
    """
    sides = [
        (
            sum(capacity[a, b] for a, b in capacity if a in side and b not in side),
            sum(
                rate
                for ends, to, rate in demands
                if side.issuperset(ends) and side.isdisjoint(to)
            ),
        )
        for size in range(1, count)
        for side in map(set, combinations(range(count), size))
    ]
    first = min(units // rate for units, rate in sides if rate) + 1
    return [
        [
            _Crossing(tuple(ends), tuple(to), (rate * scale,))
            for ends, to, rate in demands
        ]
        for scale in (first, first - 1)
    ]


@pytest.mark.parametrize("names", ["given", "shuffled"])
def test_the_search_finds_what_stops_groups_of_places(names):
    for seed in range(500):
        rng = random.Random(seed)
        count, capacity, demands = _grouped_network(rng)
        if names == "shuffled":
            other = rng.sample(range(count), count)
            capacity = {
                (other[a], other[b]): units for (a, b), units in capacity.items()
            }
            demands = [
                ([other[place] for place in ends], [other[place] for place in to], rate)
                for ends, to, rate in demands
            ]
        stopped, fitting = _flows_that_stop(count, capacity, demands)
        links = [
            _Crossing((a,), (b,), (units, 0)) for (a, b), units in capacity.items()
        ]
        search = _Search(count, links)
        side, none = search.exact(stopped)
        assert side is not None and not none, seed
        assert _leaving(stopped, side, 1)[0] > _leaving(links, side, 2)[0], seed
        assert search.find(stopped)[0] is not None, seed
        # Nothing stops the step before, and the search is sure of that.
        assert search.find(fitting) == (None, True), seed


def _crossings(items, *load):
    return [
        _Crossing(tuple(ends), tuple(to), (units, *load)) for ends, to, units in items
    ]


@pytest.mark.parametrize("inner", [0, 1])
def test_places_that_nothing_can_separate_do_not_count_as_work(inner):
    # 40 places around A exchange traffic over links with room for all of it, in
    # more pairs than the exact search takes. {A, C} is short for {B, D} at 502.
    around = range(4, 44)
    links = [(0, 1, 1), (0, 2, 2), (1, 3, 2), (2, 3, 500)]
    links += [(0, place, 100_000) for place in around]
    both = _crossings(
        (
            (ends, to, units)
            for a, b, units in links
            for ends, to in (([a], [b]), ([b], [a]))
        ),
        0,
    )
    pairs = [([a], [b], inner) for a in around for b in around if a != b]
    search = _Search(44, both)
    side, none = search.exact(_crossings([*pairs, ([0, 2], [1, 3], 502)]))
    assert (side & {0, 1, 2, 3}, none) == ({0, 2}, False)
    assert search.exact(_crossings([*pairs, ([0, 2], [1, 3], 501)]))[1]


def test_a_wide_link_joins_its_ends_only_with_room_both_ways():
    links = _crossings([([0], [1], 100), ([1], [0], 1)], 0)
    side, _ = _Search(2, links).exact(_crossings([([1], [0], 2)]))
    assert side == {1}


def test_a_better_side_that_was_found_stays():
    # At 0.9 only two sides are short: {A, C, D} with 22 for 25 and {A, C, F} with
    # 13 for 14. The first is the one that lacks the most also at 0.7.
    links = {
        ("A", "B"): 5,
        ("A", "D"): 7,
        ("B", "C"): 1,
        ("B", "E"): (12, 4),
        ("C", "F"): 6,
        ("D", "E"): (10, 8),
    }
    demands = {
        name: {"source": ends, "destination": to, "mode": "combine", "rate": rate}
        for name, ends, to, rate in (
            ("d0", ["F", "E", "B"], ["A", "C"], 13),
            ("d1", ["F", "C", "D"], ["A", "E", "B"], 2),
            ("d2", ["C", "A", "D"], ["B", "F"], 12),
            ("d3", ["A", "C"], ["B", "E"], 15),
        )
    }
    view = _bottleneck(
        _document(links, demands, resolution=0.1, routing="centralized_te")
    )
    assert sorted(view["boundary"]["places"]) == ["A", "C", "D"]
    assert _numbers(view, "capacity", "limit") == (22, Fraction(4, 5))


# Places and records

_CITIES = {
    "physical": {
        "city": {"attrs": {"lat": 40, "lon": -74}, "physical": {"a": {}, "b": {}}},
        "far": {"attrs": {"lat": 48, "lon": -122}},
        "near": {"attrs": {"lat": 40.0000001, "lon": -74}},
    },
    "network": {
        "nodes": {
            "a": {"count": 2, "location": "/city/a"},
            "b": {"location": "/city/b"},
            "c": {"location": "/near"},
            "f": {"location": "/far"},
            "m": {"location": "/far"},
        },
        "links": {
            "ab": {"ends": ["a", "b"], "capacity": 100},
            "bc": {"ends": ["b", "c"], "capacity": 100},
            "bf": {"ends": ["b", "f"], "capacity": 100},
            "fm": {"ends": ["f", "m"], "capacity": 100},
        },
    },
    "units": {"rate": "Gb/s"},
}


@pytest.mark.parametrize("change", ["stated", "estimated", "node", "none"])
def test_places_are_those_of_the_map(change):
    document = json.loads(json.dumps(_CITIES))
    if change == "estimated":
        document["physical"]["depot"] = {}
        document["network"]["nodes"]["d"] = {"location": "/depot"}
        document["network"]["links"]["bd"] = {"ends": ["b", "d"], "capacity": 100}
    elif change == "node":
        document["network"]["nodes"]["free"] = {"attrs": {"lat": 48, "lon": -122}}
        document["network"]["links"]["bx"] = {"ends": ["b", "free"], "capacity": 100}
    elif change == "none":
        for item in document["physical"].values():
            item.pop("attrs")
    model = nm.build_model(nm.read_document(yaml.safe_dump(document), name="m.yaml"))
    places, standing, names = _places(model)
    groups = defaultdict(set)
    for row, place in places.items():
        groups[place].add(model.nodes.addresses[row])
    sites = SiteMap(Graph(topology(model)))
    cities = defaultdict(set)
    for site, nodes in sites._nodes.items():
        cities[sites._city.get(site, site)].update(nodes)
    assert sorted(map(sorted, groups.values())) == sorted(map(sorted, cities.values()))
    shown = labels([city_site(group, sites._place)[1] for group in sites._cities])
    assert names[: len(shown)] == shown
    assert len(names) == len(groups)
    # The map and the boundary know a city by one site.
    assert [ref_json(site) for site in standing[: len(shown)]] == [
        city["site"] for city in getattr(sites, "_city_views", ())
    ]


def test_places_with_one_address_stay_apart():
    # Node A stands nowhere, and node B stands in the physical place A.
    views = []
    for ends in ("AB", "BA"):
        demand = {"source": ends[0], "destination": ends[1], "rate": 2}
        document = _document({("A", "B"): (4, 7)}, {"d": demand})
        document["physical"] = {"A": {}}
        document["network"]["nodes"]["B"] = {"location": "/A"}
        views.append(_bottleneck(document)["boundary"])
    there, back = views
    assert there["id"] != back["id"]
    assert (there["places"], back["places"]) == (["A (node)"], ["A (physical)"])
    assert there["corridors"][0]["ends"] == ["A (node)", "A (physical)"]
    assert back["corridors"][0]["ends"] == ["A (physical)", "A (node)"]


def test_a_drawing_gets_all_nodes_and_links_of_a_boundary():
    # The tables name 64 corridors. A leaves by 70, and "in" stands in its place.
    links = {("A", f"b{at}"): 1 for at in range(70)}
    links |= {(f"b{at}", f"b{at + 1}"): 1000 for at in range(69)}
    links[("A", "in")] = 1000
    demand = {"source": "A", "destination": "b0", "rate": 40}
    document = _document(links, {"d": demand}, routing="centralized_te")
    document["physical"] = {"west": {}}
    for name in ("A", "in"):
        document["network"]["nodes"][name] = {"location": "/west"}
    case = _solve(document).cases[0]
    wires = topology(case.model).wires
    held = bottleneck(case)["boundary"]
    drawn = bottleneck(case, wires)["boundary"]
    assert (held["places"], held["corridor_count"]) == (["west"], 70)
    assert len(drawn["corridors"]) == 64
    assert sorted(drawn.pop("nodes")) == ["A", "in"]
    assert {link for link, *_ in drawn.pop("wires")} == {f"A-b{at}" for at in range(70)}
    assert drawn == held


def test_one_boundary_has_one_identity_whichever_half_the_search_joined():
    ids = set()
    for joined in (("A", "B"), ("C", "D")):
        links = {("A", "B"): 20, ("C", "D"): 20, ("A", "C"): 4, ("B", "D"): 4}
        # A half is a group only if its own link has more room than the others.
        links[joined] = 90
        demands = {
            "ac": {"source": "A", "destination": "C", "rate": 1},
            "bd": {"source": "B", "destination": "D", "rate": 1},
        }
        view = _bottleneck(_document(links, demands))["boundary"]
        assert (sorted(view["places"]), view["direction"]) == (["A", "B"], "out")
        ids.add(view["id"])
    assert len(ids) == 1


_REPORT = {
    "metrics": ["bac"],
    "axis": "design",
    "baseline": "old",
    "placement": "placed",
    "failure_study": "one",
    "bw_levels": [0.9],
}
_CLAIMS = {
    "claims": {
        name: {"metric": "bac.area", "normalization": "difference", "variant": name}
        for name in ("new", "same")
    },
    "family": "per_metric",
    "significance": 0.05,
}


@pytest.fixture(scope="module")
def batch(tmp_path_factory):
    """Rows of two designs whose offers have equal medians and differ by seed."""
    folder = tmp_path_factory.mktemp("offers")
    jobs = []
    for design, rates in (("old", (10, 20)), ("new", (20, 10)), ("same", (10, 20))):
        for seed, rate in enumerate(rates, 1):
            demand = {"source": "A", "destination": "B", "rate": rate}
            document = _document({("A", "B"): 25, ("A", "C"): 9}, {"d": demand})
            document["failures"] = {"one": {"links": "A-B", "any": 1}}
            document["questions"]["placed"] = {
                "type": "placement",
                "demands": "d",
                "failures": "one",
            }
            name = f"{design}-{seed}"
            source, path = folder / f"{name}.yaml", folder / f"{name}.run.json"
            source.write_text(yaml.safe_dump(document), encoding="utf-8")
            jobs.append(
                ModelJob(
                    name,
                    source,
                    path,
                    workers=1,
                    coordinates={"design": design, "seed": seed},
                    **readings(_REPORT | _CLAIMS),
                )
            )
    return run_jobs(jobs, report=_REPORT | _CLAIMS)


@pytest.fixture(scope="module")
def studies(batch):
    return {job.row: job.output for job in batch.study.rows}


def _study(studies, *names, **changes):
    summaries = [
        json.loads(json.dumps(screen_summary(read_run(studies[name]))))
        for name in names or studies
    ]
    return ScreenStudy.from_summaries(summaries, report=_REPORT | changes)


def test_a_study_joins_the_rows_that_one_boundary_holds(studies):
    view = study_view(_study(studies), selection={})["bottleneck"]
    assert view["unnamed"] == []
    (group,) = view["boundaries"]
    assert (group["name"], group["established"], len(group["rows"])) == ("B, in", 6, 6)
    assert group["text"] == "B, in: limit 1 to 2.5 in 6 rows"
    first = group["rows"][0]
    assert (first["row"], first["variant"]) == ("old-1", "old")
    assert first["text"] == [
        "bottleneck proof: B, in, 1 corridor",
        "25 Gb/s of capacity, 30 needed at 3",
    ]


def test_a_study_row_links_the_healthy_case_of_its_bottleneck(tmp_path):
    document = _document(
        {("A", "B"): 10, ("A", "C"): 10, ("B", "C"): 10},
        {"d": {"source": "A", "destination": "B", "rate": 4}},
    )
    document["failures"] = {
        "all": {"links": "*", "any": 1},
        "one": {"links": "A-B", "any": 1},
    }
    document["questions"]["most"]["failures"] = ["all", "one"]
    source, path = tmp_path / "m.yaml", tmp_path / "m.run.json"
    source.write_text(yaml.safe_dump(document), encoding="utf-8")
    run_jobs((ModelJob("m", source, path, workers=1),))
    summary = json.loads(json.dumps(screen_summary(read_run(path))))
    view = study_view(ScreenStudy.from_summaries([summary]), selection={})
    (group,) = view["bottleneck"]["boundaries"]
    ref = group["rows"][0]["ref"]
    healthy = next(entry for entry in summary["observations"] if entry["healthy"])
    revision, question, study, index, _ = healthy["ref"]
    assert ref == {
        "record_revision": revision,
        "question": question,
        "study_index": study,
        "case_index": index,
    }


@pytest.mark.parametrize(
    ("places", "name"),
    [
        (["A"], "A, out"),
        (["A", "D"], "A and D, out"),
        (["A", "D", "E"], "A and 2 more places, out"),
    ],
)
def test_a_side_of_two_places_is_named_by_both(places, name):
    boundary = {"places": places, "place_count": len(places), "direction": "out"}
    assert boundary_name(boundary) == name


def test_offers_are_compared_pair_by_pair(studies):
    answer = study_view(_study(studies), selection={})
    old, new, same = answer["variants"]
    # The medians of the offers agree, and no pair does.
    assert old["healthy_load"]["text"] == new["healthy_load"]["text"]
    assert new["healthy_load"]["text"] == (
        "without failures: 10 to 20 Gb/s offered and delivered"
    )
    assert "load_comparison" not in old
    assert new["load_comparison"]["pairs"] == {
        "total": 2,
        "different": 2,
        "unknown": 0,
    }
    assert new["load_comparison"]["text"] == (
        "at different offered loads in 2 of 2 pairs: old 10 Gb/s, new 20 Gb/s at seed=1"
    )
    assert same["load_comparison"]["status"] == "same_total"
    assert answer["load_comparison"]["status"] == "different"
    only = study_view(_study(studies), selection={"variants": ["same"]})
    assert only["load_comparison"]["status"] == "same_total"


def test_the_healthy_load_is_shown_even_when_it_weighs_nothing(studies):
    run = read_run(studies["old-1"])
    healthy = run["placed"].cases[0]
    assert healthy.weight == 0 and healthy.index == 0
    answer = study_view(_study(studies, "old-1"), selection={})
    load = answer["variants"][0]["healthy_load"]
    assert load["offered"]["low"]["exact"] == load["delivered"]["low"]["exact"]
    assert load["offered"]["low"]["exact"] == "10/1"


def test_a_pair_without_a_reading_leaves_the_comparison_unknown(studies):
    names = ["old-1", "same-1", "old-2", "same-2"]
    summaries = [
        json.loads(json.dumps(screen_summary(read_run(studies[name]))))
        for name in names[:3]
    ]
    coordinates = {name: {"design": name[:-2], "seed": int(name[-1])} for name in names}

    def compared(running):
        study = ScreenStudy.from_summaries(
            summaries,
            expected=names,
            report=_REPORT | {"coordinates": coordinates},
            running=running,
        )
        return study_view(study, selection={})["variants"][1]["load_comparison"]

    assert compared(False)["text"] == "offered loads unknown in 1 of 2 pairs"
    assert compared(True)["pairs"] == {"total": 1, "different": 0, "unknown": 0}


def test_a_row_in_another_unit_does_not_hide_loads_that_differ():
    def compared(*offers):
        return compare_offers(
            [
                (
                    {"seed": 1},
                    [
                        (
                            f"v{index}",
                            amount and Quantity(Fraction(amount[0]), amount[1]),
                        )
                        for index, amount in enumerate(offers)
                    ],
                )
            ]
        )

    ten, twenty, small = (10, "Gb/s"), (20, "Gb/s"), (10, "Mb/s")
    view = compared(ten, twenty, small)
    assert view["status"] == "different"
    assert view["pairs"] == {"total": 1, "different": 1, "unknown": 1}
    assert view["text"] == (
        "at different offered loads in 1 of 1 pair: v0 10 Gb/s, v1 20 Gb/s at seed=1; "
        "offered loads unknown in 1 of 1 pair"
    )
    assert compared(ten, None, twenty)["text"] == view["text"].replace("v1", "v2")
    assert compared(ten, small)["status"] == "unknown"
    assert compared(ten, ten, small)["status"] == "unknown"
    assert compared(ten, ten)["status"] == "same_total"


def test_equal_ranges_do_not_say_that_every_row_delivers_its_offer():
    def load(offered, delivered):
        return {
            "offered": Quantity(Fraction(offered), "Gb/s"),
            "delivered": Quantity(Fraction(delivered), "Gb/s"),
        }

    short = load_ranges([load(10, 10), load(20, 12), load(30, 30)])
    assert (
        load_text(short)
        == "without failures: 10 to 30 Gb/s offered, 10 to 30 delivered"
    )
    assert [row[0] for row in _load_rows([short])] == [
        "offered without failures, Gb/s",
        "delivered without failures, Gb/s",
    ]
    full = load_ranges([load(10, 10), load(30, 30)])
    assert load_text(full) == "without failures: 10 to 30 Gb/s offered and delivered"


def test_a_claim_about_reliability_names_the_different_loads(studies):
    study = _study(studies, **_CLAIMS)
    new, same = study_view(study, selection={})["claims"]
    assert new["load_comparison"]["status"] == "different"
    assert "At different offered loads in 2 of 2 pairs: new 20 Gb/s" in new["text"]
    assert "offered load" not in same["text"]


def test_a_comparison_shows_the_healthy_loads_and_where_they_differ(batch, studies):
    plan = batch.study
    result = compare(plan, batch)
    from_files = compare(plan, list(studies.values()))
    assert from_files["healthy_loads"] == result["healthy_loads"]
    data = json.loads(json.dumps(comparison_report(result, plan=plan)))
    assert [pair["offered_load"] for pair in data["pairs"]] == [
        "different",
        "different",
        "same_total",
        "same_total",
    ]
    assert data["rows"][0]["healthy_load"]["offered"]["exact"] == "10/1"
    summary = data["summary"]
    assert summary["load_comparison"]["pairs"] == {
        "total": 4,
        "different": 2,
        "unknown": 0,
    }
    lines = summary_text(summary).splitlines()
    assert lines[0].split() == ["median,", "2", "pairs", "old", "new", "same"]
    assert lines[1].split("  ", 2)[1:] == [
        "offered and delivered without failures, Gb/s",
        "10 to 20  10 to 20  10 to 20",
    ]
    assert lines[2].startswith("  BAC ")
    assert lines[4].endswith("count the failures asked about, by weight, not time")
    assert lines[5] == (
        "  BAC and BW@: at different offered loads in 2 of 4 pairs: "
        "old 10 Gb/s, new 20 Gb/s at seed=1"
    )


def test_a_compared_claim_names_the_loads_of_its_own_pairs(batch):
    plan = batch.study
    result = compare(plan, batch)
    claims = summary_view(result, rows=plan.rows, report=plan.report)["claims"]
    assert claims["new"]["load_comparison"]["status"] == "different"
    assert claims["new"]["text"].endswith(
        "; at different offered loads in 2 of 2 pairs: "
        "old 10 Gb/s, new 20 Gb/s at seed=1"
    )
    assert "offered" not in claims["same"]["text"]


def test_loads_in_a_table_show_a_missing_reading_and_a_shortfall():
    def load(low, high, unit="Gb/s"):
        return {
            side: {"exact": f"{value}/1", "unit": unit}
            for side, value in (("low", low), ("high", high))
        }

    full = {"delivered_in_full": True}
    short = {
        "offered": load(10, 20),
        "delivered": load(9, 20),
        "delivered_in_full": False,
    }
    missing = {"offered": None, "delivered": None, "delivered_in_full": None}
    assert _load_rows([short, missing]) == [
        ["offered without failures, Gb/s", "10 to 20", "none"],
        ["delivered without failures, Gb/s", "9 to 20", "none"],
    ]
    mixed = full | dict.fromkeys(("offered", "delivered"), load(1, 1, "Tb/s"))
    whole = full | dict.fromkeys(("offered", "delivered"), load(10, 10))
    assert _load_rows([whole, mixed]) == [
        ["offered and delivered without failures", "10 Gb/s", "1 Tb/s"]
    ]


_SQUARE = {("A", "C"): 4, ("B", "D"): 4, ("A", "B"): 3, ("C", "D"): 3}


@pytest.mark.parametrize(
    ("links", "demands", "routing"),
    [
        (
            {("A", "B"): 5, ("B", "C"): 7},
            [("A", ["B", "C"], "pairwise", 3)],
            "shortest_paths",
        ),
        # Joining by capacity alone would put A with C and hide {A, B}.
        (
            _SQUARE,
            [
                (*ends, "pairwise", 4 if ends in ("AC", "BD") else 1)
                for ends in ("AC", "BD", "AB", "CD")
            ],
            "shortest_paths",
        ),
        (
            _SQUARE,
            [(["A", "B"], ["C", "D"], "combine", 8)],
            "centralized_te",
        ),
        # The sources A and C have hardly any capacity between them, so joining
        # places by capacity never puts them on one side.
        (
            {
                ("A", "B"): 1,
                ("A", "C"): 2,
                ("A", "D"): 2,
                ("B", "D"): 2,
                ("C", "B"): 11,
                ("C", "D"): 14,
            },
            [(["A", "C"], ["B", "D"], "combine", 28)],
            "centralized_te",
        ),
        (
            {("A", "B"): 1, ("A", "C"): 2, ("B", "D"): 2, ("C", "D"): 500},
            [(["A", "C"], ["B", "D"], "combine", 501)],
            "centralized_te",
        ),
        # Only the side {A, B, E, F} is short. No move of one place leads to it.
        *(
            (
                {
                    ("A", "B"): 5,
                    ("C", "D"): 5,
                    ("E", "F"): 5,
                    ("G", "H"): 5,
                    ("A", "C"): middle,
                    ("A", "E"): 1,
                    ("C", "G"): 1,
                },
                [(["A", "B"], ["C", "D"], "combine", middle)],
                "centralized_te",
            )
            for middle in (1, 2)
        ),
    ],
)
def test_a_reopened_record_names_the_same_boundary(tmp_path, links, demands, routing):
    document = _document(
        links,
        {
            f"d{index}": {
                "source": source,
                "destination": destination,
                "mode": mode,
                "rate": rate,
            }
            for index, (source, destination, mode, rate) in enumerate(demands)
        },
        resolution=0.1,
        routing=routing,
    )
    live = _bottleneck(document)
    assert live["status"] == "established"
    source, path = tmp_path / "m.yaml", tmp_path / "m.run.json"
    source.write_text(yaml.safe_dump(document), encoding="utf-8")
    run_jobs((ModelJob("m", source, path, workers=1),))
    outcome = read_run(path)["most"]
    view = bottleneck(outcome.cases[0])
    # Only a record keeps the loads, so only it says how much is in use.
    assert _numbers(view, "load") == _numbers(view, "needed")
    assert live["boundary"]["load"] is None
    for item in (view, live):
        for entry in (item["boundary"], *item["boundary"]["corridors"]):
            entry.pop("load")
    assert view == live
