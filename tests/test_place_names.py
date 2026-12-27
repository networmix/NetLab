"""A node is called by the city where the record puts it."""

import pytest
from netlab_model import build_model

from netlab._place_names import PlaceNames
from netlab.topology import topology


def _names(physical, nodes):
    model = build_model({"physical": physical, "network": {"nodes": nodes}})
    return PlaceNames(topology(model))


def _place(title=None, **inside):
    place = {"physical": inside} if inside else {}
    return place if title is None else place | {"attrs": {"name": title}}


def _pop(place=None, count=1):
    place = {} if place is None else {"location": f"/{place}"}
    return {"nodes": {"pop": {"count": count} | place}}


def _texts(table):
    return {address: one.text for address, one in table.items() if "/" in address}


def test_the_address_of_another_city_decides_nothing():
    physical = {"hub": _place("Reno"), "Reno": _place("Austin")}
    straight = _names(physical, {"hub": _pop("hub", 2), "Reno": _pop("Reno")})
    assert _texts(straight.nodes) == {
        "hub/pop[1]": "Reno: pop[1]",
        "hub/pop[2]": "Reno: pop[2]",
        "Reno/pop[1]": "Austin: pop[1]",
    }
    # The same addresses, and the nodes stand in the other city.
    swapped = _names(physical, {"hub": _pop("Reno", 2), "Reno": _pop("hub")})
    assert _texts(swapped.nodes) == {
        "hub/pop[1]": "Austin: hub/pop[1]",
        "hub/pop[2]": "Austin: hub/pop[2]",
        "Reno/pop[1]": "Reno: Reno/pop[1]",
    }
    assert swapped.has(["austin", "hub/pop[2]"], "hub/pop[2]")
    assert not straight.has(["austin"], "hub/pop[2]")
    assert straight.places["hub"].text == "Reno"


def test_a_node_without_a_place_of_its_own_stands_where_its_parents_do():
    physical = {"metro": _place("Two--Rivers", hall=_place()), "Reno": _place("Reno")}
    group = {"location": "/metro", "nodes": {"a": {}, "b": {"location": "/metro/hall"}}}
    found = _names(physical, {"site": group, "Reno": _pop()})
    assert _texts(found.nodes) == {
        "site/a": "Two–Rivers: site/a",
        "site/b": "Two–Rivers: site/b",
        "Reno/pop[1]": None,  # The record does not say where it stands.
    }
    assert found.nodes["site/b"][:2] == ("metro/hall", "metro")
    assert found.places["metro/hall"].text == "Two–Rivers: hall"


@pytest.mark.parametrize("second", ["Twin", "Tw--in"])
def test_cities_with_one_name_keep_addresses_and_are_found_by_it(second):
    first = second.replace("--", "–")
    physical = {"hub": _place(first), "end": _place(second)}
    found = _names(physical, {"hub": _pop("hub"), "end": _pop("end")})
    assert not any(one.text for one in (*found.nodes.values(), *found.places.values()))
    assert all(found.has([first.casefold()], f"{city}/pop[1]") for city in physical)


def test_a_name_that_would_stand_for_two_things_is_not_used():
    # Both would be "Reno: pop[1]".
    nodes = {"hub": _pop("hub"), "pop": {"count": 1, "location": "/hub"}}
    found = _names({"hub": _place("Reno")}, nodes)
    assert [found.nodes[one].text for one in ("hub/pop[1]", "pop[1]")] == [None, None]
    # The address of another place is what that place is called.
    places = _names({"hub": _place("Reno"), "Reno": _place()}, {}).places
    assert [places[one].text for one in ("hub", "Reno")] == [None, None]


@pytest.mark.parametrize("title", [5, " "])
def test_a_title_that_says_nothing_is_no_name(title):
    found = _names({"hub": _place(title)}, {"hub": _pop("hub")})
    assert found.nodes["hub/pop[1]"] == ("hub", None, None)
