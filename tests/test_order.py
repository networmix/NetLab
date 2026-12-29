import json

from netlab._order import by_address, by_number, by_value


def test_numbers_in_names_are_ordered_as_numbers():
    names = ["9", "10", "9" * 5000, "r", "r02", "r2", "r2a", "r10", "s-2", "s-10"]
    assert sorted(reversed(names), key=by_number) == names


def test_row_addresses_of_any_kind_have_one_order():
    def address(*parts):
        return json.dumps(parts, separators=(",", ":"))

    addresses = [
        "[broken",
        "s-2",
        "s-10",
        address(None, "a"),
        address(True, "a"),
        address(2.5, "a"),
        address(10, "a"),
        address("s-2", "q", None, 1),
        address("s-2", "q", 0, 9),
        address("s-2", "q", 0, 10),
        address("s-10", "q", 0, 1),
        address(address("s-2", "q", 0, 9), "d10"),
        address(address("s-2", "q", 0, 10), "d9"),
        address({"link": "a"}),
        "[]",
    ]
    assert sorted(reversed(addresses), key=by_address) == addresses


def test_a_list_of_names_stands_before_an_empty_one():
    names = [["r2"], ["r2", "r3"], ["r10"], []]
    assert sorted(reversed(names), key=by_value) == names
