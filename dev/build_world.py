"""Build the outline of the world that maps draw under a network.

Reads two public-domain layers of Natural Earth (naturalearthdata.com) at
1:50,000,000 and writes ``netlab/world.npz``:

    python dev/build_world.py ne_50m_admin_0_countries_lakes.geojson \\
        ne_50m_admin_1_states_provinces_lakes.geojson

A border that two areas share is one arc, so simplifying it keeps both sides
together. Every point has a level, the size of the detail that it adds.
"""

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from netlab._geography import EARTH_KM
from netlab._map import LEVEL_STEP, STEPS_PER_DEGREE, significance

OUTPUT = Path(__file__).parents[1] / "netlab/world.npz"
Ring = list[tuple[int, int]]


def read_rings(path: str) -> list[Ring]:
    """Read every ring in steps of a grid, without repeated points."""
    rings = []
    for feature in json.loads(Path(path).read_text(encoding="utf-8"))["features"]:
        shape = feature["geometry"]
        polygons = shape["coordinates"]
        if shape["type"] == "Polygon":
            polygons = [polygons]
        for part in (ring for polygon in polygons for ring in polygon):
            grid = np.rint(np.array(part)[:, :2] * STEPS_PER_DEGREE).astype(int)
            points = [tuple(row) for row in grid.tolist()]
            ring = [a for a, b in zip(points, points[1:], strict=False) if a != b]
            if len(ring) >= 3:
                rings.append(ring)
    return rings


def cut(rings: list[Ring]) -> tuple[list[Ring], list[list[int]], list[int]]:
    """Cut rings into arcs where their neighbors change, and count each arc's use.

    A ring lists arc numbers; ``~n`` is arc n read backwards.
    """
    around: dict[tuple[int, int], frozenset] = {}
    forks = set()
    for ring in rings:
        for before, at, after in zip(
            ring[-1:] + ring, ring, ring[1:] + ring[:1], strict=False
        ):
            pair = frozenset((before, after))
            if around.setdefault(at, pair) != pair:
                forks.add(at)
    arcs: list[Ring] = []
    numbers: dict[tuple, int] = {}
    uses: list[int] = []
    lists = []
    for ring in rings:
        starts = [i for i, at in enumerate(ring) if at in forks]
        # A ring without a fork starts at its least point, so that its twin matches.
        starts = starts or [ring.index(min(ring))]
        turned = ring[starts[0] :] + ring[: starts[0] + 1]
        stops = [i - starts[0] for i in starts] + [len(ring)]
        listed = []
        for start, stop in zip(stops, stops[1:], strict=False):
            arc = turned[start : stop + 1]
            key, back = tuple(arc), tuple(reversed(arc))
            if back in numbers:
                number = ~numbers[back]
            else:
                number = numbers.setdefault(key, len(arcs))
                if number == len(arcs):
                    arcs.append(arc)
                    uses.append(0)
            uses[number if number >= 0 else ~number] += 1
            listed.append(number)
        lists.append(listed)
    return arcs, lists, uses


def levels(arc: Ring) -> np.ndarray:
    """The detail in km that each point adds, on a logarithmic scale."""
    degrees = np.array(arc) / STEPS_PER_DEGREE
    km = np.radians(degrees) * EARTH_KM
    km[:, 0] *= np.cos(np.radians(degrees[:, 1].mean()))
    size = significance(km)
    steps = np.log2(np.clip(size, 0.25, 4096) / 0.25) / LEVEL_STEP
    return np.where(np.isinf(size), 255, np.clip(np.floor(steps), 0, 254)).astype("u1")


def pack(arcs: list[Ring], name: str) -> dict[str, np.ndarray]:
    grid = np.array([at for arc in arcs for at in arc])
    lengths = [len(arc) for arc in arcs]
    return {
        f"{name}_points": grid.astype("i2"),
        f"{name}_levels": np.concatenate([levels(arc) for arc in arcs]),
        f"{name}_lengths": np.array(lengths, "i4"),
    }


def main(countries: str, states: str) -> None:
    land, rings, _ = cut(read_rings(countries))
    inner, _, uses = cut(read_rings(states))
    # The outer edge of the states repeats the countries less exactly.
    inner = [arc for arc, count in zip(inner, uses, strict=True) if count == 2]
    arrays: dict[str, Any] = {**pack(land, "land"), **pack(inner, "state")}
    arrays["rings"] = np.array([number for ring in rings for number in ring], "i4")
    arrays["ring_lengths"] = np.array([len(ring) for ring in rings], "i4")
    np.savez_compressed(OUTPUT, **arrays)
    points = sum(map(len, land)) + sum(map(len, inner))
    print(f"{len(land)} land arcs, {len(inner)} state arcs, {points} points")
    print(f"{OUTPUT}: {OUTPUT.stat().st_size} bytes")


if __name__ == "__main__":
    main(*sys.argv[1:])
