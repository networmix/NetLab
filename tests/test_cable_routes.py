from fractions import Fraction

import pytest
from netlab_model import build_model

from netlab import Quantity, cable_routes
from netlab._geography import EARTH_KM


def test_routes_prefer_stated_lengths_and_keep_length_evidence():
    written = {
        "units": {"length": "m"},
        "physical": {
            "A": {"attrs.lat": 0, "attrs.lon": 0},
            "B": {},
            "C": {"attrs.lat": 0, "attrs.lon": 1},
            "D": {},
            "E": {},
            "ab": {"ends": ["A", "B"], "length": 0},
            "bc": {"ends": ["B", "C"], "length": 200000},
            "ac": {"ends": ["A", "C"]},
            "ad": {"ends": ["A", "D"]},
            "dc": {"ends": ["D", "C"], "length": 1500},
            "chain": {"segments": ["ab", "bc"]},
        },
    }
    model = build_model(written)
    stated, estimate = cable_routes(model, "A", "C")
    assert stated.cables == ("ab", "bc")
    assert stated.through == ("B",)
    assert stated.length == Quantity(Fraction(200000), "m")
    assert stated.estimated == stated.unknown == ()
    assert estimate.cables == estimate.estimated == ("ac",)
    assert estimate.length is not None
    assert estimate.length.unit == "m"
    assert float(estimate.length.amount) == pytest.approx(EARTH_KM * 1000 * 0.017453293)
    del written["physical"]["ac"]
    _, unknown = cable_routes(build_model(written), "A", "C")
    assert unknown.cables == ("ad", "dc")
    assert unknown.unknown == ("ad",)
    assert unknown.length is None
    assert cable_routes(model, "C", "A", limit=1)[0].cables == ("bc", "ab")
    assert cable_routes(model, "A", "E") == ()
    assert cable_routes(model, "A", "A") == ()
    with pytest.raises(KeyError):
        cable_routes(model, "A", "no such place")
    with pytest.raises(ValueError, match="carrier"):
        cable_routes(model, "A", "chain")


def test_routes_report_shared_cables_and_match_ends_inside_places():
    model = build_model(
        {
            "physical": {
                "A": {"physical": {"out": {}}},
                "B": {},
                "C": {},
                "D": {},
                "ab": {"ends": ["A/out", "B"], "length": 10},
                "bc": {"ends": ["B", "C"], "length": 20},
                "bd": {"ends": ["B", "D"], "length": 12},
                "dc": {"ends": ["D", "C"], "length": 18},
            }
        }
    )
    primary, alternative = cable_routes(model, "A", "C")
    assert primary.cables == ("ab", "bc")
    assert alternative.cables == ("ab", "bd", "dc")
    assert primary.shared == ((), ("ab",))
    assert alternative.shared == (("ab",), ())


@pytest.mark.parametrize("detour", [False, True])
def test_routes_cross_overlapping_end_sets_in_both_directions(detour):
    physical = {
        "R": {"physical": {"a": {}, "b": {}}},
        "X": {},
        "wire": {"ends": ["R", "R/b"], "length": 4},
    }
    if detour:
        physical.update(
            ax={"ends": ["R/a", "X"], "length": 10},
            bx={"ends": ["R/b", "X"], "length": 20},
        )
    model = build_model({"units": {"length": "m"}, "physical": physical})
    for source, target, alternative in (
        ("R/a", "R/b", ("ax", "bx")),
        ("R/b", "R/a", ("bx", "ax")),
    ):
        routes = cable_routes(model, source, target)
        assert [route.length.amount for route in routes] == ([4, 30] if detour else [4])
        assert routes[0].cables == ("wire",)
        if detour:
            assert routes[1].cables == alternative
            assert routes[1].through == ("X",)


def test_contained_place_terminal_path_still_uses_a_cable():
    model = build_model(
        {
            "physical": {
                "R": {"physical": {"a": {}, "b": {}}},
                "wire": {"ends": ["R/a", "R/b"], "length": 0},
            }
        }
    )
    assert cable_routes(model, "R", "R/b")[0].cables == ("wire",)
    assert cable_routes(model, "R/b", "R")[0].cables == ("wire",)
