"""The rows of a drawing without a map."""

from netlab._view_rows import rows


def test_a_row_counts_the_links_from_the_nearest_end_of_a_demand():
    links = [(0, 2), (1, 2), (2, 3)]
    assert rows(4, links, {0, 1}) == [(0, 0), (0, 0), (0, 1), (0, 2)]


def test_a_network_that_would_stand_in_one_row_has_none():
    ring = [(0, 1), (1, 2), (2, 0)]
    assert rows(3, ring, {0, 1, 2}) == [(0, None)] * 3
    assert rows(3, ring, set()) == [(0, None)] * 3


def test_networks_without_a_link_between_them_are_told_apart():
    assert rows(4, [(0, 1), (2, 3)], {0, 3}) == [(0, 0), (0, 1), (1, 1), (1, 0)]
