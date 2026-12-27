"""The map under a network: projection, simplified lines, routes and failures."""

import json
from fractions import Fraction
from functools import partial
from math import cos, pi, radians

import numpy as np
import pytest

from netlab import ModelJob, read_run, run_jobs
from netlab import _view_map as map_module
from netlab._geography import EARTH_KM, distance_km
from netlab._map import Plane, bend, labels, outline, simplified, vectors
from netlab._view_graph import Graph
from netlab._view_map import Geography
from netlab.topology import topology
from netlab.views import (
    RunExplorer,
    objects,
    preview_sites,
    preview_topology_view,
    world_outline,
)


def _plane(*places):
    return Plane(vectors(places))


# Projection


def test_the_plane_keeps_local_directions_and_equatorial_scale():
    plane = _plane((40, -100), (40, -100))
    assert plane.center == (pytest.approx(40), pytest.approx(-100))
    north, east = plane.project(vectors([(40.01, -100), (40, -99.99)]))
    step = radians(0.01) * EARTH_KM
    assert north == pytest.approx([0, -step / cos(radians(40))], rel=1e-3, abs=1e-6)
    assert east == pytest.approx([step, 0], rel=1e-3, abs=1e-6)
    far = plane.project(vectors([(45, -60), (39, -60)]))
    assert far[0, 0] == pytest.approx(far[1, 0])


def test_the_plane_keeps_shapes_far_from_its_center():
    plane = _plane((0, 0))
    corner, north, east = plane.project(vectors([(60, 20), (60.001, 20), (60, 20.002)]))
    up, across = north - corner, east - corner
    # At 60 degrees everything is twice as large, in both directions.
    step = radians(0.001) * EARTH_KM * 2
    assert up == pytest.approx([0, -step], rel=1e-3, abs=1e-6)
    assert across == pytest.approx([step, 0], rel=1e-3, abs=1e-6)


def test_the_plane_joins_both_sides_of_the_date_line():
    plane = _plane((0, 179), (0, -179))
    assert abs(plane.center[1]) == pytest.approx(180)
    west, east = plane.project(vectors([(0, 179), (0, -179)]))
    assert east[0] - west[0] == pytest.approx(2 * radians(1) * EARTH_KM, rel=1e-4)


def test_places_all_around_the_globe_still_have_a_plane():
    plane = _plane((0, 0), (0, 90), (0, 180), (0, -90))
    points = plane.project(vectors([(0, 0), (0, 180)]))
    assert np.isfinite(points).all()
    assert abs(points[:, 0]).max() <= plane.around / 2
    pole = plane.project(vectors([(90, 0), (-90, 0)]))
    assert np.isfinite(pole).all() and pole[0, 1] < points[0, 1] < pole[1, 1]


def test_the_map_ends_in_the_widest_gap_between_places():
    # New York, London and Tokyo: nothing stands between Tokyo and New York.
    plane = _plane((41, -74), (51, 0), (36, 140))
    assert plane.center[1] == pytest.approx(33)
    x = plane.project(vectors([(41, -74), (51, 0), (36, 140)]))[:, 0]
    assert (np.diff(x) > 0).all()


def test_a_line_over_the_side_of_the_map_has_two_parts():
    plane = _plane((41, -74), (51, 0), (36, 140))
    side = plane.around / 2
    left, right = plane.lines(vectors([(41, -74), (36, 140)]))
    assert left[-1] == pytest.approx([-side, right[0, 1]])
    assert right[0, 0] == pytest.approx(side)
    assert max(abs(np.diff(part[:, 0])).max() for part in (left, right)) < 1000
    assert len(plane.lines(vectors([(41, -74), (51, 0)]))) == 1


def test_high_latitudes_stay_distinct():
    plane = _plane((86, 10), (89, 10))
    low, high, pole = plane.project(vectors([(86, 10), (89, 10), (90, 10)]))
    assert low[0] == high[0] == pole[0]
    assert pole[1] < high[1] < low[1]
    # The great circle between the two 89° sites reaches about 89.293°.
    plane = _plane((89, -45), (89, 45))
    (path,) = plane.lines(vectors([(89, -45), (89, 45)]))
    middle = plane.project(vectors([(89.29286, 0)]))[0]
    assert path[:, 1].min() == pytest.approx(middle[1], abs=15)


def test_an_arc_through_a_pole_follows_two_meridians():
    plane = _plane((88, -60), (89, 120))
    up, down = plane.lines(vectors([(88, -60), (89, 120)]))
    assert np.ptp(up[:, 0]) == np.ptp(down[:, 0]) == 0
    assert up[0, 1] > up[-1, 1] == down[0, 1] < down[-1, 1]


@pytest.mark.parametrize("hemisphere", [1, -1])
def test_a_near_polar_arc_keeps_its_extreme_and_follows_the_projected_curve(hemisphere):
    from math import asinh, atan2, tan

    from netlab_model import build_model

    places = [(hemisphere * 80, 0), (hemisphere * 81, 179.99)]
    plane = _plane(*places)
    endpoints = vectors(places)
    normal = np.cross(*endpoints)
    latitude = atan2(np.hypot(*normal[:2]), abs(normal[2]))
    height = hemisphere * EARTH_KM * asinh(tan(latitude))
    (path,) = plane.lines(endpoints)
    assert max(hemisphere * (plane.equator_y - path[:, 1])) == pytest.approx(
        hemisphere * height, abs=1e-4
    )
    assert np.abs(np.diff(path[:, 0])).max() < 1000
    model = build_model(
        {
            "network": {
                "nodes": {
                    name: {"attrs": {"lat": lat, "lon": lon}}
                    for name, (lat, lon) in zip(("A", "B"), places, strict=True)
                },
                "links": {"wire": {"ends": ["A", "B"], "capacity": 10}},
            }
        }
    )
    view = preview_topology_view(model)["sites"]["map"]
    (route,) = view["routes"]
    (projected,) = route["paths"]
    extreme_y = plane.equator_y - height
    assert (min if hemisphere == 1 else max)(projected[1::2]) == pytest.approx(
        extreme_y, abs=0.1
    )
    assert view["extent"][1] < extreme_y < view["extent"][3]


# Lines


def test_a_simplified_line_strays_less_than_the_detail():
    x = np.linspace(0, 1000, 2000)
    line = np.column_stack((x, 40 * np.sin(x / 1000 * 4 * pi)))
    short = simplified(line, 2.0)
    assert 4 < len(short) < 40
    assert (short[0] == line[0]).all() and (short[-1] == line[-1]).all()
    assert abs(np.interp(line[:, 0], *short.T) - line[:, 1]).max() < 2.2
    assert len(simplified(line, 100.0)) == 2
    assert len(simplified(line[:1], 1.0)) == 1


def test_a_loop_keeps_its_farthest_point():
    line = np.array([(0, 0), (5, 1), (9, 0), (5, -1), (0, 0)], float)
    assert simplified(line, 3.0).tolist() == [[0, 0], [9, 0], [0, 0]]


def test_a_long_line_follows_the_great_circle():
    line = bend(vectors([(50, 0), (50, 90)]))
    assert len(line) > 50
    assert np.linalg.norm(line, axis=1) == pytest.approx(1)
    # Halfway, the great circle runs well to the north of the parallel.
    assert np.degrees(np.arcsin(line[:, 2].max())) == pytest.approx(59.3, abs=0.2)
    near = vectors([(50, 0), (50.1, 0)])
    assert bend(near) is near


# Outline


def test_the_outline_of_the_world_closes_its_rings_at_every_level():
    world = world_outline()
    assert json.loads(json.dumps(world)) == world
    for lines in (world["land"], world["states"]):
        points = [point for line in lines for point in line]
        assert all(abs(x) <= 180 and abs(y) <= 90 and n >= 0 for x, y, n in points)
    land = world["land"]
    for least in (0, 40, 80):
        lines = [[point for point in line if point[2] >= least] for line in land]
        for ring in world["rings"]:
            parts = [lines[n] if n >= 0 else lines[~n][::-1] for n in ring]
            for one, following in zip(parts, parts[1:] + parts[:1], strict=True):
                assert one[-1] == following[0]


def test_the_outline_of_the_world_has_land_where_a_city_is():
    world = world_outline()
    land = world["land"]

    def inside(longitude, latitude):
        crossed = 0
        for ring in world["rings"]:
            line = [p for n in ring for p in (land[n] if n >= 0 else land[~n][::-1])]
            for (ax, ay, _), (bx, by, _) in zip(line, line[1:], strict=False):
                if (ay > latitude) != (by > latitude):
                    at = ax + (latitude - ay) / (by - ay) * (bx - ax)
                    crossed += at > longitude
        return crossed % 2 == 1

    assert inside(-104.99, 39.74)  # Denver
    assert inside(133.88, -23.70)  # Alice Springs
    assert not inside(-40, 40)  # The Atlantic


def test_the_outline_is_the_land_around_the_network():
    plane = _plane((39, -98))
    frame = (-2500, -1700, 2500, 1700)
    coarse, fine = (outline(plane, frame, size) for size in (10, 2))
    assert 0 < sum(map(len, coarse["land"])) < sum(map(len, fine["land"]))
    assert coarse["states"]
    # Texas borders Oklahoma where the 100th meridian meets the Red River.
    corner = plane.project(vectors([(34.56, -100)]))[0]
    nearest = min(np.hypot(*(arc - corner).T).min() for arc in fine["states"])
    assert nearest < 15


@pytest.mark.parametrize("center", [(0, -140), (-35, -65)])
def test_land_at_the_other_side_of_the_globe_does_not_cover_the_map(center):
    # Kenya and China lie opposite these points.
    plane = _plane(center)
    x, y = plane.project(vectors([center]))[0]
    around = []
    for ring in outline(plane, (-100, -100, 100, 100), 1)["land"]:
        turns = np.diff(np.unwrap(np.arctan2(ring[:, 1] - y, ring[:, 0] - x)))
        around.append(abs(turns.sum()) > pi)
    # The first point is at sea; the second is inside Argentina alone.
    assert sum(around) == (center[0] != 0)


def test_the_outline_of_the_globe_stays_within_its_sides():
    plane = _plane((41, -74), (51, 0), (36, 140))
    side = plane.around / 2
    drawn = outline(plane, (-3 * side, -3 * side, 3 * side, 3 * side), 30)
    places = [(-84.5, 33 - 170), (-84.5, 33), (-84.5, 33 + 170), (62, 100), (20, -150)]
    inside = []
    for x, y in plane.project(vectors(places)):
        turns = [
            np.diff(np.unwrap(np.arctan2(ring[:, 1] - y, ring[:, 0] - x)))
            for ring in (np.vstack((ring, ring[:1])) for ring in drawn["land"])
        ]
        inside.append(any(abs(turn.sum()) > pi for turn in turns))
    # Antarctica fills the bottom from side to side; the last place is at sea.
    assert inside == [True, True, True, True, False]
    assert all(
        abs(line[:, 0]).max() <= side for line in (*drawn["land"], *drawn["states"])
    )
    # No border runs across the whole map.
    lines = [*drawn["land"], *drawn["states"]]
    steps = [abs(np.diff(line[:, 0])).max() for line in lines if line[:, 1].max() < 0]
    assert max(steps) < side / 2


# Names


def test_generated_names_read_as_cities():
    names = ["metro-new-york-jersey-city-newark-63217", "metro-st-louis-77770"]
    assert labels(names) == ["New York…", "St Louis"]
    twins = ["metro-portland-1", "metro-portland-2"]
    assert labels(twins) == ["Portland 1", "Portland 2"]
    assert labels(["Paris", "metro-st-louis-77770"]) == [
        "Paris",
        "metro-st-louis-77770",
    ]
    assert labels([]) == []


# Places of a model

ROUTES = """\
units: {{rate: Gb/s, length: {unit}, time: ms}}
physical:
  a: {{attrs: {{lat: 0, lon: 0}}, physical: {{room: {{}}}}}}
  b: {{attrs: {{lat: 0, lon: 8}}}}
  x: {{physical: {{hut: {{}}}}}}
  y: {{}}
  t: {{}}
  far: {{}}
  ax: {{ends: [a, x], {first}}}
  xy: {{ends: [x, y], {second}}}
  yb: {{ends: [y, b], {third}}}
  yt: {{ends: [y, t], length: 5}}
  whole: {{ends: [a, b], segments: [ax, xy, yb]{total}}}
network: {{nodes: {{n: {{location: /a}}}}}}
"""


def _geography(model_from, **parts):
    values = {"unit": "km", "first": "length: 1", "second": "length: 1"}
    values |= {"third": "length: 2", "total": ""} | parts
    return Geography(Graph(topology(model_from(ROUTES.format(**values)))))


@pytest.fixture
def model_from():
    from netlab_model import build_model, read_document

    return lambda text: build_model(read_document(text, name="map.yaml"))


def test_a_place_says_what_it_rests_on(model_from):
    geography = _geography(model_from)
    places = {name: geography.place(name) for name in ("a", "a/room", "x/hut", "t")}
    assert {name: place.source for name, place in places.items()} == {
        "a": "stated",
        "a/room": "inherited",
        "x/hut": "estimated",
        "t": "unplaced",
    }
    assert places["a/room"].inherited_from == "a"
    # x stands at 1 of 4 on the way, and t hangs from y at 2 of 4.
    assert places["x/hut"].point == pytest.approx((0, 2))
    assert places["t"].point == pytest.approx((0, 4))
    assert geography.place("far") is None
    counts = geography.counts([("physical", "a/room"), ("physical", "far")])
    assert counts == {"stated": 2, "inherited": 1, "estimated": 2, "unplaced": 2}


@pytest.mark.parametrize(
    ("parts", "x", "assumed"),
    [
        # The chain's total leaves 6 of 8 for the piece without a length.
        ({"third": "attrs: {}", "total": ", length: 8"}, 1, 1),
        # Two pieces share what is left of 9 equally.
        (
            {"first": "attrs: {}", "second": "attrs: {}", "third": "length: 1"}
            | {"total": ", length: 9"},
            8 * 4 / 9,
            2,
        ),
        # Nothing states a length, so all pieces are equal.
        (dict.fromkeys(("first", "second", "third"), "attrs: {}"), 8 / 3, 3),
        # A delay of 6 at 2 per km is 3 km.
        ({"first": "delay: 6, delay_per_length: 2", "third": "length: 4"}, 3, 0),
    ],
)
def test_a_missing_length_comes_from_the_chain_or_the_delay(
    model_from, parts, x, assumed
):
    geography = _geography(model_from, **parts)
    # The branch at y shifts it by some 100 m, as forks are means of chords.
    assert geography.place("x").point == pytest.approx((0, x), abs=0.002)
    assert geography.assumed == assumed


def test_a_route_shorter_than_its_distance_is_a_conflict(model_from):
    parts = {"first": "length: 300", "second": "length: 300", "third": "length: 300"}
    assert not _geography(model_from, **parts).conflicts
    (conflict,) = _geography(model_from, unit="m", **parts).conflicts
    assert conflict["name"] == "whole"
    assert conflict["length_km"] == pytest.approx(0.9)
    assert conflict["distance_km"] == pytest.approx(distance_km((0, 0), (0, 8)))
    assert conflict["text"].startswith("whole: length 0.9 km, but its ends are 889.")


# a and b are 8 degrees apart; the elements between them follow.
BETWEEN = """\
units: {{rate: Gb/s, length: {unit}, time: ms}}
physical:
  a: {{attrs: {{lat: 0, lon: 0}}}}
  b: {{attrs: {{lat: 0, lon: 8}}}}
  x: {{}}
  y: {{}}
{elements}
network: {{nodes: {{n: {{location: /a}}, m: {{location: /x}}, r: {{location: /b}}}}}}
"""


@pytest.fixture
def between(model_from):
    def read(*elements, unit="km"):
        rows = "\n".join(f"  {row}" for row in elements)
        return model_from(BETWEEN.format(unit=unit, elements=rows))

    return read


def _places(model):
    geography = Geography(Graph(topology(model)))
    return geography, {name: geography.place(name) for name in "xy"}


def _sources(view):
    return {site["name"]: site["source"] for site in view["sites"]}


@pytest.mark.parametrize(
    "duct",
    [
        "length: 600, physical: {f: {}}",
        # Only what lies in the duct says how long both are.
        "physical: {f: {length: 600}}",
    ],
)
def test_a_chain_leads_through_an_element_inside_another(between, duct):
    model = between(
        f"duct: {{ends: [a, x], {duct}}}",
        "xb: {ends: [x, b], length: 1800}",
        "whole: {ends: [a, b], segments: [duct/f, xb]}",
    )
    geography, places = _places(model)
    assert places["x"].point == pytest.approx((0, 2))
    assert not geography.conflicts
    view = preview_topology_view(model)["sites"]
    assert _sources(view) == {"a": "stated", "x": "estimated", "b": "stated"}


def test_an_element_with_segments_keeps_its_own_course_inside_another(between):
    geography, _ = _places(
        between(
            "duct: {ends: [a, x], physical: {f: {segments: [/ay, /yx]}}}",
            "ay: {ends: [a, y], length: 200}",
            "yx: {ends: [y, x], length: 400}",
            "xb: {ends: [x, b], length: 1800}",
            "whole: {ends: [a, b], segments: [duct/f, xb]}",
        )
    )
    steps = [("ay", "a", "y"), ("yx", "y", "x"), ("xb", "x", "b")]
    assert geography.course("whole") == steps
    assert geography.course("duct/f") == steps[:2]


def test_a_duct_follows_the_chain_inside_it(between):
    _, places = _places(
        between(
            "duct: {ends: [a, x], length: 600, physical: {f: {segments: [/ay, /yx]}}}",
            "ay: {ends: [a, y], length: 200}",
            "yx: {ends: [y, x], length: 400}",
            "xb: {ends: [x, b], length: 1800}",
            "whole: {ends: [a, b], segments: [duct/f, xb]}",
        )
    )
    assert places["x"].point == pytest.approx((0, 2))
    assert places["y"].point == pytest.approx((0, 2 / 3))


@pytest.mark.parametrize(
    "ay", ["length: 600, physical: {f: {}}", "physical: {f: {length: 600}}"]
)
def test_a_chain_is_as_long_as_what_it_holds(between, ay):
    _, places = _places(
        between(
            "ax: {ends: [a, x], length: 300}",
            "xy: {ends: [x, y]}",
            "yb: {ends: [y, b]}",
            f"ay: {{ends: [a, y], segments: [ax, xy], {ay}}}",
            "ab: {ends: [a, b], segments: [ay/f, yb], length: 1200}",
        )
    )
    assert places["x"].point == pytest.approx((0, 2))
    assert places["y"].point == pytest.approx((0, 4))


@pytest.mark.parametrize(
    "chains",
    [
        ["whole: {ends: [a, b], segments: [yb, xy, ax]}"],
        [
            "ay: {ends: [a, y], segments: [ax, xy]}",
            "whole: {ends: [a, b], segments: [yb, ay]}",
        ],
    ],
)
def test_a_course_leads_from_joint_to_joint(between, chains):
    geography, _ = _places(
        between(
            "ax: {ends: [x, a], length: 1}",
            "xy: {ends: [x, y], length: 1}",
            "yb: {ends: [b, y], length: 1}",
            *chains,
        )
    )
    steps = [("yb", "b", "y"), ("xy", "y", "x"), ("ax", "x", "a")]
    assert geography.course("whole") == steps


@pytest.mark.parametrize(("left", "right"), [("left", "right"), ("right", "left")])
def test_lengths_of_overlapping_chains_are_met_together(between, left, right):
    _, places = _places(
        between(
            "ax: {ends: [a, x]}",
            "xy: {ends: [x, y]}",
            "yb: {ends: [y, b]}",
            f"{left}: {{ends: [a, y], segments: [ax, xy], length: 600}}",
            f"{right}: {{ends: [x, b], segments: [xy, yb], length: 1000}}",
            "whole: {ends: [a, b], segments: [ax, xy, yb], length: 1200}",
        )
    )
    # Only 200, 400 and 600 km give all three sums.
    assert places["x"].point == pytest.approx((0, 4 / 3))
    assert places["y"].point == pytest.approx((0, 4))


@pytest.mark.parametrize(
    ("xy", "holder", "chain", "x", "y"),
    [
        # What remains to the holder is 400 km, whatever the chain inside says.
        ("attrs: {}", "length: 600", "length: 400,", 4 / 3, 4),
        ("attrs: {}", "length: 400", "length: 600,", 1.6, 3.2),
        ("attrs: {}", "delay: 6, delay_per_length: 0.01", "", 4 / 3, 4),
        # The measured parts, 200 and 400 km, follow the holder in proportion.
        ("length: 400", "length: 400", "", 16 / 15, 3.2),
        ("length: 400", "length: 900", "", 1.6, 4.8),
    ],
)
def test_a_holder_comes_before_what_is_inside(between, xy, holder, chain, x, y):
    _, places = _places(
        between(
            "ax: {ends: [a, x], length: 200}",
            f"xy: {{ends: [x, y], {xy}}}",
            "yb: {ends: [y, b], length: 600}",
            f"ay: {{ends: [a, y], {holder}, "
            f"physical: {{f: {{{chain} segments: [/ax, /xy]}}}}}}",
            "whole: {ends: [a, b], segments: [ay, yb]}",
        )
    )
    assert places["x"].point == pytest.approx((0, x))
    assert places["y"].point == pytest.approx((0, y))
    assert {place.source for place in places.values()} == {"estimated"}


@pytest.mark.parametrize("name", ["cy", "zy"])
def test_rounded_parts_fill_what_holds_them(between, name):
    # The parts miss the 1000 km around them by the 0.1 km that they were rounded.
    _, places = _places(
        between(
            f"{name}: {{ends: [a, b], length: 1000, "
            "physical: {f: {segments: [/ax, /xy, /yb]}}}",
            "ax: {ends: [a, x], length: 500}",
            "xy: {ends: [x, y], length: 200}",
            "yb: {ends: [y, b], length: 299.9}",
        )
    )
    assert places["x"].point == pytest.approx((0, 8 * 500 / 999.9))
    assert places["y"].point == pytest.approx((0, 8 * 700 / 999.9))


@pytest.mark.parametrize("inner", ["cy", "zy"])
def test_parts_follow_what_holds_them_level_by_level(between, inner):
    _, places = _places(
        between(
            "ax: {ends: [a, x], length: 100}",
            "xy: {ends: [x, y], length: 300}",
            "yb: {ends: [y, b], length: 500}",
            f"{inner}: {{ends: [a, y], length: 600, "
            "physical: {f: {segments: [/ax, /xy]}}}",
            "whole: {ends: [a, b], length: 2200, "
            "physical: {f: {segments: [/ay, /yb]}}}",
            f"ay: {{ends: [a, y], segments: [{inner}]}}",
        )
    )
    # 600 and 500 km fill 2200 as 1200 and 1000, and 100 and 300 fill 1200.
    assert places["x"].point == pytest.approx((0, 8 * 300 / 2200))
    assert places["y"].point == pytest.approx((0, 8 * 1200 / 2200))


def test_parts_of_two_chains_at_once_follow_both(between):
    _, places = _places(
        between(
            "ax: {ends: [a, x], length: 700}",
            "xy: {ends: [x, y], length: 300}",
            "yb: {ends: [y, b], length: 499}",
            "ay: {ends: [a, y], length: 1000, physical: {f: {segments: [/ax, /xy]}}}",
            "xb: {ends: [x, b], length: 800, physical: {f: {segments: [/xy, /yb]}}}",
        )
    )
    # Each length changes by its share of what the chains around it miss: the
    # 300 km in both and the 499 km of one fill 800 km, and 700 km give way.
    longer = Fraction(1) / (499 + 300 - Fraction(300 * 300, 1000))
    xy = 300 + 300 * longer * (1 - Fraction(300, 1000))
    ax = 1000 - xy
    whole = 1000 + 800 - xy
    assert places["x"].point == pytest.approx((0, float(8 * ax / whole)))
    assert places["y"].point == pytest.approx((0, float(8 * 1000 / whole)))


@pytest.mark.parametrize("name", ["cy", "zy"])
def test_lengths_that_contradict_each_other_are_left_out_together(between, name):
    # 600 and 700 km between the same places: neither counts under any name.
    _, places = _places(
        between(
            "ax: {ends: [a, x], length: 300}",
            "xy: {ends: [x, y]}",
            "yb: {ends: [y, b]}",
            "one: {ends: [x, b], segments: [xy, yb], length: 600}",
            f"{name}: {{ends: [x, b], segments: [xy, yb], length: 700}}",
        )
    )
    assert places["x"].point == pytest.approx((0, 8 / 3))
    assert places["y"].point == pytest.approx((0, 16 / 3))
    assert places["y"].source == "estimated"


@pytest.mark.parametrize("name", ["J", "L", "N"])
@pytest.mark.parametrize(
    ("last", "x", "y"),
    [("600.0000003", 8 / 7, 32 / 7), ("600.000001", 8 / 3, 16 / 3)],
)
def test_lengths_count_as_equal_by_all_that_they_differ(between, name, last, x, y):
    # A billionth of 600 km is 6e-7 km, and the length in the middle is that near.
    _, places = _places(
        between(
            "ax: {ends: [a, x], length: 100}",
            "xy: {ends: [x, y]}",
            "yb: {ends: [y, b]}",
            "K: {ends: [x, b], segments: [xy, yb], length: 600}",
            f"{name}: {{ends: [x, b], segments: [xy, yb], length: 600.0000005}}",
            f"M: {{ends: [x, b], segments: [xy, yb], length: {last}}}",
        )
    )
    assert places["x"].point == pytest.approx((0, x))
    assert places["y"].point == pytest.approx((0, y))


@pytest.mark.parametrize("name", ["J", "L", "N"])
@pytest.mark.parametrize(("last", "y"), [("500.000001", 4), ("500.0000010001", 16 / 3)])
def test_lengths_a_billionth_of_the_longest_apart_are_equal(between, name, last, y):
    # The longest length is 1000 km, so a millionth of a km is just near enough.
    _, places = _places(
        between(
            "ax: {ends: [a, x]}",
            "xy: {ends: [x, y]}",
            "yb: {ends: [y, b]}",
            "ab: {ends: [a, b], segments: [ax, xy, yb], length: 1000}",
            "K: {ends: [a, y], segments: [ax, xy], length: 500}",
            f"{name}: {{ends: [a, y], segments: [ax, xy], length: 500.0000005}}",
            f"M: {{ends: [a, y], segments: [ax, xy], length: {last}}}",
        )
    )
    assert places["y"].point == pytest.approx((0, y))


@pytest.mark.parametrize("wrong", [1000, 3400])
def test_a_length_that_is_left_out_says_nothing_of_the_usual_one(between, wrong):
    _, places = _places(
        between(
            "z: {}",
            "ax: {ends: [a, x]}",
            "xy: {ends: [x, y]}",
            "yz: {ends: [y, z]}",
            "zb: {ends: [z, b]}",
            "J: {ends: [a, y], segments: [ax, xy], length: 600}",
            "K: {ends: [x, z], segments: [xy, yz], length: 1000}",
            "L: {ends: [y, b], segments: [yz, zb], length: 600}",
            f"M: {{ends: [y, b], segments: [yz, zb], length: {wrong}}}",
        )
    )
    # The usual length is 400 km, so the four are 200, 400, 600 and 400 km long.
    assert places["x"].point == pytest.approx((0, 1))
    assert places["y"].point == pytest.approx((0, 3))


def test_parts_without_a_delay_share_the_length_around_them(between):
    none = "delay: 0, delay_per_length: 1"
    _, places = _places(
        between(
            f"ax: {{ends: [a, x], {none}}}",
            f"xy: {{ends: [x, y], {none}}}",
            "yb: {ends: [y, b], length: 600}",
            "ay: {ends: [a, y], segments: [ax, xy], length: 600}",
        )
    )
    assert places["x"].point == pytest.approx((0, 2))
    assert places["y"].point == pytest.approx((0, 4))


def test_an_element_that_holds_several_chains_follows_none_of_them(between):
    elements = (
        "ax: {ends: [a, x], length: 200}",
        "xb: {ends: [x, b], length: 600}",
        "ay: {ends: [a, y], length: 600}",
        "yb: {ends: [y, b], length: 200}",
    )
    held = "c: {segments: [/ax, /xb]}, d: {segments: [/ay, /yb]}"
    geography, places = _places(
        between(*elements, f"ab: {{ends: [a, b], physical: {{{held}}}}}")
    )
    assert geography.course("ab") == [("ab", "a", "b")]
    assert places["x"].point == pytest.approx((0, 2))


@pytest.mark.parametrize("spur", [1, 10000])
def test_a_dead_end_says_nothing_of_the_usual_length(between, spur):
    _, places = _places(
        between(
            "ax: {ends: [a, x], length: 400}",
            "xb: {ends: [x, b]}",
            f"xy: {{ends: [x, y], length: {spur}}}",
        )
    )
    assert places["x"].point == pytest.approx((0, 4))
    assert places["y"].source == "unplaced"


def test_what_a_chain_leaves_over_can_be_nothing(between):
    _, places = _places(
        between(
            "ax: {ends: [a, x], length: 1000}",
            "xb: {ends: [x, b]}",
            "whole: {ends: [a, b], segments: [ax, xb], length: 1000}",
        )
    )
    assert places["x"].point == pytest.approx((0, 8))


@pytest.mark.parametrize("inner", ["length: 600", "delay: 6, delay_per_length: 0.01"])
# The model lists elements by name, so the names give either order.
@pytest.mark.parametrize("outer", ["ab", "whole"])
def test_a_chain_inside_a_chain_shares_what_it_has_left_first(between, inner, outer):
    _, places = _places(
        between(
            "ax: {ends: [a, x], length: 300}",
            "xy: {ends: [x, y]}",
            "yb: {ends: [y, b]}",
            f"ay: {{ends: [a, y], segments: [ax, xy], {inner}}}",
            f"{outer}: {{ends: [a, b], segments: [ay, yb], length: 1200}}",
        )
    )
    assert places["x"].point == pytest.approx((0, 2))
    assert places["y"].point == pytest.approx((0, 4))


def test_a_chain_without_a_length_waits_for_the_one_around_it(between):
    _, places = _places(
        between(
            "ax: {ends: [a, x]}",
            "xy: {ends: [x, y]}",
            "yb: {ends: [y, b]}",
            "ay: {ends: [a, y], segments: [ax, xy]}",
            "whole: {ends: [a, b], segments: [ay, yb]}",
        )
    )
    assert places["x"].point == pytest.approx((0, 8 / 3))
    assert places["y"].point == pytest.approx((0, 16 / 3))


@pytest.mark.parametrize("unit", ["km", "m"])
@pytest.mark.parametrize(
    "elements",
    [
        ["ab: {ends: [a, b], delay: 2, delay_per_length: 2}"],
        [
            "ax: {ends: [a, x], delay: 1, delay_per_length: 2}",
            "xb: {ends: [x, b], delay: 1, delay_per_length: 2}",
            "ab: {ends: [a, b], segments: [ax, xb]}",
        ],
    ],
)
def test_a_length_from_a_delay_can_be_a_conflict(between, elements, unit):
    geography, _ = _places(between(*elements, unit=unit))
    (conflict,) = geography.conflicts
    assert conflict["name"] == "ab"
    assert conflict["length_km"] == pytest.approx(1 if unit == "km" else 0.001)
    assert conflict["distance_km"] == pytest.approx(889.56, abs=0.01)


def test_one_wrong_length_is_one_conflict(between):
    inside = "{f: {}, g: {length: 2}}"
    geography, _ = _places(
        between(f"ab: {{ends: [a, b], length: 1, physical: {inside}}}")
    )
    assert [row["name"] for row in geography.conflicts] == ["ab", "ab/g"]


# Edges of the globe


def _view_between(model_from, first, second, more=""):
    text = f"""\
units: {{length: km}}
physical:
  a: {{attrs: {{lat: {first[0]}, lon: {first[1]}}}}}
  b: {{attrs: {{lat: {second[0]}, lon: {second[1]}}}}}
  x: {{}}
  ax: {{ends: [a, x], length: 5000}}
  xb: {{ends: [x, b], length: 15000}}
{more}
network:
  nodes: {{a: {{location: /a}}, x: {{location: /x}}, b: {{location: /b}}}}
"""
    return preview_topology_view(model_from(text))["sites"]


@pytest.mark.parametrize(
    ("first", "second"), [((0, 180), (0, -180)), ((90, 10), (90, -70))]
)
def test_a_place_has_one_position_however_it_is_written(model_from, first, second):
    view = _view_between(model_from, first, second)
    # A loop from a place to itself has no direction.
    assert _sources(view) == {"a": "stated", "b": "stated", "x": "unplaced"}
    assert len(view["cities"]) == 1
    assert not view["map"]["conflicts"]["total"]


@pytest.mark.parametrize(
    ("first", "second"), [((0, 0), (0, 180)), ((37.1, 20.3), (-37.1, -159.7))]
)
@pytest.mark.parametrize("more", ["", "  y: {}\n  xy: {ends: [x, y], length: 30}"])
def test_opposite_places_have_no_way_between_them(model_from, first, second, more):
    view = _view_between(model_from, first, second, more)
    assert _sources(view) == {"a": "stated", "b": "stated", "x": "unplaced"}
    assert view["map"]["points"] == {
        "stated": 2,
        "inherited": 0,
        "estimated": 0,
        "unplaced": 2 if more else 1,
    }


def test_sites_without_a_physical_place_are_counted(model_from):
    text = """\
network:
  nodes:
    a: {attrs: {lat: 10, lon: 1}}
    b: {attrs: {lat: 20, lon: 2}}
    c: {}
"""
    drawn = preview_topology_view(model_from(text))["sites"]["map"]
    assert drawn["points"] == {
        "stated": 2,
        "inherited": 0,
        "estimated": 0,
        "unplaced": 1,
    }
    assert drawn["text"] == ["Points: 2 with coordinates, 1 without a place"]


# Routes and failures of a run

# Two routes leave a together and part at the junction j.
SHARED = """\
units: {rate: Gb/s}
physical:
  a: {attrs: {lat: 40, lon: -100}, physical: {one: {}, two: {}}}
  b: {attrs: {lat: 44, lon: -90}}
  c: {attrs: {lat: 36, lon: -90}}
  j: {}
  aj: {ends: [a, j], length: 500}
  jb: {ends: [j, b], length: 700}
  jc: {ends: [j, c], length: 700}
  ab: {ends: [a, b], segments: [aj, jb]}
  ac: {ends: [a, c], segments: [aj, jc]}
network:
  nodes:
    a: {location: /a/one}
    z: {location: /a/two}
    b: {location: /b}
    c: {location: /c}
  links:
    ab: {ends: [a, b], capacity: 100, via: ab}
    ac: {ends: [a, c], capacity: 300, via: ac}
    bc: {ends: [b, c], capacity: 50}
    az: {ends: [a, z], capacity: 10}
domains:
  net: {nodes: '**', forwarding: {routing: shortest_paths}}
demands:
  d: {source: a, destination: b, rate: 10}
failures:
  cut: {physical: [aj, jb], any: 1}
  link: {links: [bc, az], any: 1}
  node: {nodes: [z, c], any: 1}
questions:
  q: {type: placement, demands: d, failures: [cut, link, node]}
"""


def test_site_capacities_use_the_effective_rate_unit(model_from):
    for units, expected in (("", "Gb/s"), ("units: {rate: Mb/s}", "Mb/s")):
        model = model_from(SHARED.replace("units: {rate: Gb/s}", units))
        assert preview_topology_view(model)["sites"]["unit"] == expected


@pytest.fixture(scope="module")
def shared(tmp_path_factory):
    folder = tmp_path_factory.mktemp("map")
    source, path = folder / "map.yaml", folder / "map.run.json"
    source.write_text(SHARED, encoding="utf-8")
    run_jobs((ModelJob("map", source, path, workers=1),))
    return RunExplorer(read_run(path))


def _case(shared, name):
    for row in shared.case_rows("q", order="case")["items"]:
        if row["names"] == [name]:
            return shared.sites("q", row["ref"]["offset"])
    raise AssertionError(name)


def _link_sets(shared):
    """The routes of the map by the names of their connections."""
    view = shared.sites("q", 0, with_map=True)
    names = [site["name"] for site in view["sites"]]
    over = {}
    for line in view["lines"]:
        for route in line["routes"]:
            ends = "".join(names[end][0] for end in line["ends"])
            over.setdefault(route, set()).add(ends)
    return {frozenset(ends): view["map"]["routes"][i] for i, ends in over.items()}


def test_a_shared_stretch_is_one_route(shared):
    routes = _link_sets(shared)
    assert set(routes) == {
        frozenset({"ab", "ac"}),
        frozenset({"ab"}),
        frozenset({"ac"}),
        frozenset({"bc"}),
    }
    common = routes[frozenset({"ab", "ac"})]
    assert (common["links"], common["capacity"]) == (2, 400)
    # The stretches meet at the junction, wherever it is.
    (stem,) = common["paths"]
    for end in ("ab", "ac"):
        (branch,) = routes[frozenset({end})]["paths"]
        assert branch[:2] == stem[-2:]


def test_marks_cover_the_stretch_of_a_failed_element(shared):
    view = shared.sites("q", 0, with_map=True)
    graph = shared._graph
    names = [site["name"] for site in view["sites"]]

    def marked(*refs, wires=None):
        found = graph.marks(view, refs, wires or set(graph.through(refs[0])))
        lines = {
            "".join(names[end][0] for end in view["lines"][i]["ends"])
            for i in found["lines"]
        }
        routes = [view["map"]["routes"][i]["capacity"] for i in found["routes"]]
        return lines, sorted(routes), [names[i] for i in found["sites"]]

    assert marked(("physical", "aj")) == ({"ab", "ac"}, [400], [])
    assert marked(("physical", "jb")) == ({"ab"}, [100], [])
    # A whole route covers its stretches, whatever else runs there.
    assert marked(("physical", "ab")) == ({"ab"}, [100, 400], [])
    (wire,) = (key for key in graph.base.wires if key[0] == "bc")
    assert marked(("wire", wire), wires={wire}) == ({"bc"}, [50], [])
    assert marked(("node", "c")) == ({"ac", "bc"}, [], ["c"])


def test_the_map_is_the_same_for_every_case(shared):
    first, second = (shared.sites("q", i, with_map=True) for i in (0, 1))
    assert first["map"] == second["map"]
    assert "map" not in shared.sites("q", 1)
    counts = first["map"]["points"]
    assert counts == {"stated": 3, "inherited": 2, "estimated": 1, "unplaced": 0}
    assert first["map"]["text"] == [
        "Points: 3 with coordinates, 2 at the coordinates of the place around them, "
        "1 estimated from lengths"
    ]
    assert first["map"]["outline"]["land"]


def test_a_cut_is_drawn_where_it_is(shared):
    view = _case(shared, "aj")
    ((cut,), paths) = view["breaks"], _link_sets(shared)
    assert (cut["name"], cut["city"]) == ("aj", None)
    assert cut["ref"] == {"kind": "physical", "id": "aj"}
    # Only the damaged stretch, while all routes of its links lost capacity.
    assert cut["paths"] == paths[frozenset({"ab", "ac"})]["paths"]
    assert sorted(route["down"] for route in view["routes"]) == [100, 300, 400]

    view = _case(shared, "jb")
    assert view["breaks"][0]["paths"] == paths[frozenset({"ab"})]["paths"]
    assert sorted(route["down"] for route in view["routes"]) == [100, 100]


def test_a_failed_link_or_node_stands_on_its_route_or_city(shared):
    (link,) = _case(shared, "bc")["breaks"]
    assert link["paths"] == _link_sets(shared)[frozenset({"bc"})]["paths"]
    assert link["city"] is None
    view = _case(shared, "az")
    (inside,) = view["breaks"]
    assert (inside["paths"], view["cities"][inside["city"]]["name"]) == ([], "a")
    view = _case(shared, "c")
    (node,) = view["breaks"]
    assert view["cities"][node["city"]]["name"] == "c"


def _pages(read, limit=1):
    """All rows of a list that is read in pages."""
    rows, total = [], 1
    while len(rows) < total:
        page = read(offset=len(rows), limit=limit)
        total = page["total"]
        rows += page["items"]
    return rows


def test_a_route_lists_all_its_links_in_pages(shared):
    view = shared.sites("q", 0, with_map=True)
    for index, route in enumerate(view["map"]["routes"]):
        rows = _pages(partial(shared.objects, "q", 0, route=index))
        assert len(rows) == route["links"]
        over = {name for name, *_ in (row["ref"]["id"] for row in rows)}
        lines = [line for line in view["lines"] if index in line["routes"]]
        assert over == {
            item["name"].split()[0] for ln in lines for item in ln["objects"]
        }
    common = next(i for i, r in enumerate(view["map"]["routes"]) if r["links"] == 2)
    # The filters combine, and the rows tell what the case did to each link.
    (offset,) = [
        row["ref"]["offset"]
        for row in shared.case_rows("q", order="case")["items"]
        if row["names"] == ["jb"]
    ]
    down = shared.objects("q", offset, route=common, down=True)["items"]
    assert [row["ref"]["id"][0] for row in down] == ["ab"]
    assert down[0]["effects"] == [["down"], ["down"]]
    whole = shared.objects("q", offset, route=common)["items"]
    assert [row["effects"] for row in whole] == [[["down"], ["down"]], [[], []]]
    for wrong in (-1, len(view["map"]["routes"]), True, "0"):
        with pytest.raises(ValueError, match="route"):
            shared.objects("q", 0, route=wrong)


def test_sites_list_their_nodes_and_links_in_pages(shared):
    one, two, b = ({"kind": "physical", "id": name} for name in ("a/one", "a/two", "b"))

    def ids(*sites, **options):
        rows = _pages(
            lambda **page: shared.objects("q", 0, sites=sites, **options, **page)
        )
        return [row["ref"]["id"] for row in rows]

    assert ids(one) == ["a"]
    assert ids(one, b) == ids(b, one) == [["ab", "a", "b"]]
    assert ids(one, two, kind="wire") == [["az", "a", "z"]]
    assert shared.objects("q", 0, sites=[two, b]) == {
        "offset": 0,
        "total": 0,
        "items": [],
    }
    for wrong in (
        [],
        [one, two, b],
        [one, one],
        [{"kind": "node", "id": "a"}],
        "a/one",
    ):
        with pytest.raises(ValueError, match="site"):
            shared.objects("q", 0, sites=wrong)


def test_a_route_says_what_its_place_rests_on(shared, model_from):
    routes = _link_sets(shared)
    assert {tuple(sorted(ends)): route["source"] for ends, route in routes.items()} == {
        # The junction is estimated, and nothing says how the link bc runs.
        ("ab", "ac"): "estimated",
        ("ab",): "estimated",
        ("ac",): "estimated",
        ("bc",): "straight",
    }
    text = """\
physical:
  a: {attrs: {lat: 0, lon: 0}}
  b: {attrs: {lat: 0, lon: 9}}
  ab: {ends: [a, b], length: 1500}
network:
  nodes: {a: {location: /a}, b: {location: /b}}
  links: {ab: {ends: [a, b], capacity: 1, via: ab}}
"""
    model = model_from(text)
    (route,) = preview_topology_view(model)["sites"]["map"]["routes"]
    assert route["source"] == "stated"
    assert objects(model, route=0)["total"] == 1


def test_routes_beyond_the_limit_are_counted(shared, monkeypatch):
    monkeypatch.setattr(map_module, "MAX_ROUTES", 2)
    drawn = shared.sites("q", 0, with_map=True)["map"]
    assert (len(drawn["routes"]), drawn["routes_omitted"]) == (2, 2)


def test_a_preview_shows_the_network_without_a_case(model_from):
    view = preview_topology_view(model_from(SHARED))["sites"]
    assert view["ref"] is view["losses"] is None
    assert view["breaks"] == view["routes"] == []
    assert {site["state"] for site in view["sites"]} == {"up"}
    assert len(view["map"]["routes"]) == 4
    focus = {"kind": "node", "id": "a"}
    assert preview_topology_view(model_from(SHARED), focus=focus)["sites"] is None


def test_a_model_without_coordinates_has_no_map(model_from):
    text = SHARED.replace("attrs: {lat", "attrs: {x")
    view = preview_topology_view(model_from(text))["sites"]
    assert view["map"] == {"layout": "plain"}
    assert view["cities"] == []
    assert {site["city"] for site in view["sites"]} == {None}


def test_one_city_has_a_scale_but_no_outline(model_from):
    text = """\
physical:
  town: {attrs: {lat: 52, lon: 5}, physical: {a: {}, b: {}}}
network:
  nodes: {a: {location: /town/a}, b: {location: /town/b}}
  links: {ab: {ends: [a, b], capacity: 1}}
"""
    drawn = preview_topology_view(model_from(text))["sites"]["map"]
    assert drawn["outline"] is None
    west, north, east, south = drawn["extent"]
    assert east - west == south - north == 20


def test_a_preview_opens_places_and_follows_a_demand(model_from):
    model = model_from(SHARED)
    plain = preview_topology_view(model)["sites"]
    assert plain["insets"] == [] and plain["demand"] is None
    assert preview_sites(model) == plain
    (city,) = [i for i, city in enumerate(plain["cities"]) if city["name"] == "a"]
    drawn = preview_sites(model, demand="d", opened=[{"kind": "city", "id": city}])
    (inset,) = drawn["insets"]
    assert {part["name"] for part in inset["parts"]} == {"a/one", "a/two"}
    assert {item["state"] for item in (*inset["parts"], *inset["bundles"])} == {"up"}
    assert [drawn["demand"][end][0]["name"] for end in ("from", "to")] == ["a/one", "b"]
    with pytest.raises(ValueError, match="no demand 'x'"):
        preview_sites(model, demand="x")
    with pytest.raises(ValueError, match="no node 'x' to open"):
        preview_sites(model, opened=[{"kind": "node", "id": "x"}])


def test_a_location_names_the_ends_of_a_line_as_the_line_does(model_from):
    view = preview_topology_view(model_from(SHARED))
    stands = {
        location["ref"]["id"][0]: location["sites"]
        for location in view["locations"]
        if location["ref"]["kind"] == "wire"
    }
    assert [ref["id"] for ref in stands["az"]] == ["a/one", "a/two"]
    refs = [site["ref"] for site in view["sites"]["sites"]]
    lines = [[refs[end] for end in line["ends"]] for line in view["sites"]["lines"]]
    assert sorted(map(str, stands.values())) == sorted(map(str, lines))


PASSED = """\
units: {rate: Gb/s}
physical:
  west: {physical: {hall: {}}}
  east: {}
  hut: {}
  far: {}
  path: {ends: [west, east], physical: {rail: {count: 2}}}
  near: {ends: [west, hut]}
  last: {ends: [hut, east]}
  joint: {ends: [west, east], segments: [near, last]}
network:
  nodes: {w: {location: /west/hall}, e: {location: /east}, f: {location: /far}}
  links:
    main: {ends: [w, e], capacity: 100, via: 'path/rail[1]'}
    spare: {ends: [w, e], capacity: 90, via: {'path/rail[2]': 2, joint: 1}}
    tail: {ends: [w, f], capacity: 5}
domains: {net: {nodes: '**', forwarding: {routing: shortest_paths}}}
"""


def test_links_pass_what_carries_them_and_the_places_on_their_way(model_from):
    model = model_from(PASSED)

    def passing(kind, address):
        ref = {"kind": kind, "id": address}
        listed = objects(model, through=ref)
        names = [item["ref"]["id"][0] for item in listed["items"]]
        assert listed["through"]["text"].startswith(f"{listed['total']} link")
        assert listed["through"]["unit"] == "Gb/s"
        return names, listed["through"]["capacity"]

    assert passing("node", "w") == (["main", "spare", "tail"], 195)
    assert passing("physical", "path/rail[2]") == (["spare"], 60)
    assert passing("physical", "path") == (["main", "spare"], 160)
    assert passing("physical", "near") == (["spare"], 30)
    # No node stands in the hut; the building holds the hall of its node.
    assert passing("physical", "hut") == (["spare"], 30)
    assert passing("physical", "west") == (["main", "spare", "tail"], 195)
    assert passing("physical", "far") == (["tail"], 5)

    assert "through" not in objects(model)
    with pytest.raises(ValueError, match="Links pass a node or a physical object"):
        objects(model, through=objects(model, kind="wire")["items"][0]["ref"])


@pytest.mark.parametrize(
    ("sender", "text"),
    [
        ({}, "4 links, 4 down"),
        ({"from": "a"}, "4 links, 4 down in one direction"),
    ],
)
def test_a_case_opens_when_a_cause_names_a_bundle(tmp_path, sender, text):
    router = {"nodes": {"r": {"count": 2}}}
    document = {
        "physical": {
            "P": {"attrs": {"lat": 40, "lon": -100}},
            "Q": {"attrs": {"lat": 41, "lon": -90}},
        },
        "network": {
            "nodes": {
                "a": {"location": "P", **router},
                "b": {"location": "Q", **router},
            },
            "links": {
                "ab": {
                    "ends": ["a", "b"],
                    "links": {"wire": {"ends": ["a/r", "b/r"], "capacity": 5}},
                }
            },
        },
        "domains": {
            "net": {"nodes": "**", "forwarding": {"routing": "shortest_paths"}}
        },
        "demands": {"d": {"source": "a/r[1]", "destination": "b/r[1]", "rate": 1}},
        "failures": {"cut": {"links": "ab", **sender}},
        "questions": {"q": {"type": "placement", "demands": "d", "failures": "cut"}},
    }
    path = tmp_path / "bundle.run.json"
    run_jobs([ModelJob("bundle", document, path)])
    explorer = RunExplorer(read_run(path))
    (cause,) = explorer.case("q", 1)["causes"]
    assert cause["element"] == {"kind": "link", "address": "ab"} | sender
    # The bundle is no object of its own. Its four wires are what failed.
    assert cause["ref"] is None and cause["direction"] is None
    assert explorer.objects("q", 1)["total"]
    (line,) = explorer.sites("q", 1, with_map=True)["lines"]
    assert line["text"] == [text]
