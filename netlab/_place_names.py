"""What nodes and places are called by the names of the places that hold them."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, NamedTuple, cast

if TYPE_CHECKING:
    from .topology import Topology, _WireTable


class Called(NamedTuple):
    """A node or a place, as a screen writes it and as a search finds it."""

    site: str | None  # The place where a node stands, or the place itself.
    city: str | None  # The nearest place with a name that holds it.
    text: str | None  # Its name, or None where only the address is clear.


class PlaceNames:
    """The names in one network.

    A node is called by the city where the record puts it, whatever its address
    begins with. It keeps its address if no place around it has a name, if two
    places share that name, or if something else would be written the same way.
    """

    def __init__(self, topology: Topology) -> None:
        physical = cast("_WireTable", topology.wires).model.physical
        places = topology.physical
        self.titles: dict[str, str] = {}
        for row, (address, item) in enumerate(places.items()):
            title = physical.effective_at("attrs.name", row)
            if item.ends is None and not item.segments and title:
                if isinstance(title[0], str) and title[0].strip():
                    self.titles[address] = title[0]
        shared = Counter(map(_dashed, self.titles.values()))

        def city(place: str | None) -> str | None:
            while place is not None and place not in self.titles:
                place = places[place].holder
            return place

        def called(address: str, site: str | None) -> Called:
            found = city(site)
            if found is None:
                return Called(site, None, None)
            title = _dashed(self.titles[found])
            if shared[title] > 1:
                return Called(site, found, None)
            if address == found:
                return Called(site, found, title)
            return Called(site, found, f"{title}: {address.removeprefix(f'{found}/')}")

        self.nodes = _distinct(
            {
                address: called(address, node.site)
                for address, node in topology.nodes.items()
            }
        )
        self.places = _distinct(
            {address: called(address, address) for address in places}
        )

    def has(self, words: Iterable[str], node: str) -> bool:
        """Whether the address and the names of a node have all the words."""
        said = self.searched(node)
        return all(word in said for word in words)

    def searched(self, node: str) -> str:
        """Where a search looks for a node: its address, its place and their names."""
        site, city, text = self.nodes[node]
        title = None if city is None else self.titles[city]
        dashed = None if title is None else _dashed(title)
        return " ".join(filter(None, (node, site, title, dashed, text))).casefold()


def _dashed(title: str) -> str:
    """A name as screens write it, where two hyphens are a dash."""
    return title.replace("--", "–")


def _distinct(found: Mapping[str, Called]) -> dict[str, Called]:
    """The same, with addresses instead of the texts that would stand for two things."""
    names = dict(found)
    while True:
        count = Counter(one.text or address for address, one in names.items())
        unclear = [
            address
            for address, one in names.items()
            if one.text is not None and count[one.text] > 1
        ]
        if not unclear:
            return names
        for address in unclear:
            site, city, _ = names[address]
            names[address] = Called(site, city, None)
