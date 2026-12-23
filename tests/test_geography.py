"""Places estimated from lengths and known coordinates, checked by numbers."""

from math import atan, degrees, pi, radians, tan

import numpy as np
import pytest

from netlab._geography import (
    EARTH_KM,
    along,
    distance_km,
    estimate,
    point,
    vector,
)

DENVER, CHICAGO = (39.74, -104.99), (41.88, -87.63)
LONDON, NEW_YORK = (51.5, -0.12), (40.7, -74.0)


def _away(found, expected):
    return distance_km(found.point, expected)


def test_a_distance_is_the_great_circle():
    assert distance_km((0, 0), (0, 90)) == pytest.approx(6371.0088 * radians(90))
    assert distance_km(DENVER, CHICAGO) == pytest.approx(1475, abs=5)
    assert distance_km(DENVER, DENVER) == 0


@pytest.mark.parametrize("ends", [(DENVER, CHICAGO), (LONDON, NEW_YORK)])
def test_a_point_stands_at_its_share_of_the_length(ends):
    a, b = ends
    # The lengths need not match the distance: only their shares count.
    found = estimate({"a": a, "b": b}, [("a", "x", 300), ("x", "b", 900)]).get("x")
    whole = distance_km(a, b)
    assert found.fixed
    assert distance_km(a, found.point) == pytest.approx(whole / 4)
    assert distance_km(found.point, b) == pytest.approx(3 * whole / 4)


def test_a_fork_of_three_routes_has_one_place():
    known = {"n": (10.0, 0.0), "s": (-10.0, 0.0), "e": (0.0, 10.0)}
    edges = [("n", "x", 5), ("x", "s", 5), ("x", "m", 4), ("m", "e", 1)]
    found = estimate(known, edges)
    # Three equal pulls: by symmetry on the equator, at a third of the eastern one.
    assert found.get("x").fixed
    east = degrees(atan(tan(radians(10)) / 3))
    assert found.get("x").point == (
        pytest.approx(0, abs=1e-9),
        pytest.approx(east),
    )
    # m stands on the way from the fork to the east, at 4 of 5.
    ends = [np.array(vector(end)) for end in (found.get("x").point, known["e"])]
    expected = point(along(*ends, np.array(0.8)))
    assert _away(found.get("m"), expected) < 1e-6


def test_a_closer_end_pulls_a_fork_more():
    known = {"n": (10.0, 0.0), "s": (-10.0, 0.0), "e": (0.0, 10.0)}
    found = estimate(known, [("n", "x", 1), ("x", "s", 100), ("x", "e", 100)]).get("x")
    assert distance_km(found.point, known["n"]) < 60


def test_the_date_line_is_no_edge():
    found = estimate(
        {"a": (0.0, 170.0), "b": (0.0, -170.0)}, [("a", "x", 1), ("x", "b", 3)]
    ).get("x")
    assert found.point == (pytest.approx(0, abs=1e-9), pytest.approx(175))


@pytest.mark.parametrize("share", [0.25, 0.75])
def test_all_but_opposite_ends_still_have_an_arc(share):
    # The arc is 10 cm short of half the globe and runs over the pole.
    gap = degrees(1e-4 / EARTH_KM)
    found = estimate(
        {"a": (0.0, 0.0), "b": (gap, 180.0)},
        [("a", "x", share), ("x", "b", 1 - share)],
    ).get("x")
    assert found.fixed
    assert distance_km((0.0, 0.0), found.point) == pytest.approx(
        share * EARTH_KM * pi, rel=1e-6
    )


def test_one_known_end_gives_no_direction():
    found = estimate({"a": DENVER}, [("a", "x", 100), ("x", "y", 100)])
    assert [found.get(name).fixed for name in "xy"] == [False, False]
    assert _away(found.get("x"), DENVER) < 1e-6
    assert estimate({"a": DENVER}, [("x", "y", 1)]).get("x") is None


def test_a_branch_hangs_from_the_route_that_has_a_place():
    edges = [("a", "x", 1), ("x", "b", 1), ("x", "t", 5)]
    # A loop at the end of the branch leads nowhere else either.
    edges += [("t", "u", 1), ("u", "v", 1), ("v", "t", 1)]
    found = estimate({"a": DENVER, "b": CHICAGO}, edges)
    assert found.get("x").fixed
    for name in "tuv":
        assert not found.get(name).fixed
        assert _away(found.get(name), found.get("x").point) < 1e-6


def test_two_known_points_at_one_place_give_no_direction():
    found = estimate({"a": DENVER, "b": DENVER}, [("a", "x", 1), ("x", "b", 1)]).get(
        "x"
    )
    assert not found.fixed and _away(found, DENVER) < 1e-6


def test_a_long_chain_and_a_zero_length_are_placed():
    names = ["a", *(f"p{i}" for i in range(5000)), "b"]
    edges = [
        (x, y, 0 if y == "p10" else 1) for x, y in zip(names, names[1:], strict=False)
    ]
    found = estimate({"a": DENVER, "b": CHICAGO}, edges)
    assert _away(found.get("p9"), found.get("p10").point) < 1e-3
    whole = distance_km(DENVER, CHICAGO)
    assert distance_km(DENVER, found.get("p2500").point) == pytest.approx(
        whole / 2, rel=1e-3
    )
