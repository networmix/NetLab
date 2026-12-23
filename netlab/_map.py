"""An equal-area map of a network: projection, simplified lines and outlines."""

from __future__ import annotations

import re
from collections.abc import Sequence
from functools import lru_cache
from importlib.resources import files
from math import cos, inf, log2, pi, radians, sin, sqrt
from typing import TYPE_CHECKING

from ._geography import EARTH_KM, along, point, vector

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import ArrayLike

# The grid and the scale of detail in the packaged outline.
STEPS_PER_DEGREE = 90
LEVEL_STEP = 1 / 8
_LEVEL_KM = 0.25
# A line longer than this gets points between its ends, to follow the globe.
_BEND_KM = 100
# A name up to the first length stays whole; a longer one is cut to the second.
_WHOLE, _CUT = 18, 12


class Plane:
    """Lambert's azimuthal equal-area projection, in km to the east and south."""

    def __init__(self, places: np.ndarray) -> None:
        """Center the plane on places given as unit vectors."""
        middle = places.sum(axis=0)
        # Places spread evenly over the globe have no middle; any will do.
        self.center = point((middle if middle.any() else places[0]).tolist())

        north, west = map(radians, self.center)
        self._axes = (
            (-sin(west), cos(west), 0),
            (sin(north) * cos(west), sin(north) * sin(west), -cos(north)),
            vector(self.center),
        )

    def project(self, vectors: np.ndarray) -> np.ndarray:
        """Turn unit vectors into km to the east and south of the center."""
        import numpy as np

        east, south, facing = (vectors @ np.array(self._axes).T).T
        # The point opposite the center becomes the rim; keep it finite.
        scale = EARTH_KM * np.sqrt(2 / np.maximum(1 + facing, 1e-6))
        return np.column_stack((scale * east, scale * south))


def significance(line: np.ndarray, least: float = 0) -> np.ndarray:
    """Measure the detail that each point of a line adds.

    This is the distance at which the Douglas-Peucker method would keep the
    point, so ``line[significance(line) >= size]`` strays less than ``size``
    from the line. Both ends are infinite. Detail below ``least`` reads zero.
    """
    import numpy as np

    sizes = np.zeros(len(line))
    sizes[[0, -1]] = inf
    pending = [(0, len(line) - 1, inf)]
    while pending:
        first, last, limit = pending.pop()
        if last - first < 2:
            continue
        start, along = line[first], line[last] - line[first]
        rest = line[first + 1 : last] - start
        length = float(along @ along)
        share = np.clip(rest @ along / length, 0, 1) if length else np.zeros(len(rest))
        away = np.hypot(*(rest - share[:, None] * along).T)
        at = int(away.argmax())
        size = min(float(away[at]), limit)
        if size < least:
            continue
        middle = first + 1 + at
        sizes[middle] = size
        pending += [(first, middle, size), (middle, last, size)]
    return sizes


def simplified(line: np.ndarray, size: float) -> np.ndarray:
    return line[significance(line, size) >= size]


def bend(line: np.ndarray) -> np.ndarray:
    """Add points to a line of unit vectors so that long parts follow the globe."""
    import numpy as np

    steps = np.linalg.norm(np.diff(line, axis=0), axis=1) * EARTH_KM
    parts = (steps // _BEND_KM).astype(int) + 1
    if len(line) < 2 or parts.max() == 1:
        return line
    start = np.repeat(np.arange(len(parts)), parts)
    done = np.arange(len(start)) - np.repeat(np.cumsum(parts) - parts, parts)
    added = along(line[start], line[start + 1], done / parts[start])
    return np.concatenate([added, line[-1:]])


def vectors(points: ArrayLike) -> np.ndarray:
    """Turn rows of latitude and longitude into unit vectors."""
    import numpy as np

    latitude, longitude = np.radians(np.asarray(points, float).reshape(-1, 2)).T
    across = np.cos(latitude)
    return np.column_stack(
        (across * np.cos(longitude), across * np.sin(longitude), np.sin(latitude))
    )


@lru_cache(maxsize=1)
def _world() -> dict[str, np.ndarray]:
    """Read Natural Earth's outline of countries and states, once."""
    import numpy as np

    with files("netlab").joinpath("world.npz").open("rb") as file:
        with np.load(file) as data:
            return {name: data[name] for name in data.files}


def _arcs(
    plane: Plane, layer: str, size: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project the points of a layer that matter, with the bounds of each arc."""
    import numpy as np

    world = _world()
    level = log2(max(size, _LEVEL_KM) / _LEVEL_KM) / LEVEL_STEP
    kept = world[f"{layer}_levels"] >= level
    ends = np.cumsum(world[f"{layer}_lengths"])
    counts = np.concatenate(([0], np.cumsum(kept)))
    points = world[f"{layer}_points"][kept] / STEPS_PER_DEGREE
    line = plane.project(vectors(points[:, ::-1]))
    return line, counts[np.concatenate(([0], ends[:-1]))], counts[ends]


def _meets(line: np.ndarray, frame: Sequence[float]) -> bool:
    west, north, east, south = frame
    left, top = line.min(axis=0)
    right, bottom = line.max(axis=0)
    return left <= east and right >= west and top <= south and bottom >= north


def _wraps(ring: np.ndarray) -> bool:
    """Whether a ring holds the point opposite the center, seen from inside out.

    Such land lies all around the rim, and its outline would enclose the map.
    """
    import numpy as np

    if np.hypot(*ring.T).min() < EARTH_KM * sqrt(2):
        return False
    turns = np.diff(np.unwrap(np.arctan2(ring[:, 1], ring[:, 0])))
    return abs(float(turns.sum())) > pi


def outline(plane: Plane, frame: Sequence[float], size: float) -> dict[str, list]:
    """Draw the land and the inner borders that meet a frame, to a given detail."""
    import numpy as np

    world = _world()
    line, first, last = _arcs(plane, "land", size)
    land, at = [], 0
    for count in world["ring_lengths"].tolist():
        numbers = world["rings"][at : at + count].tolist()
        at += count
        ring = np.concatenate(
            [
                line[first[n] : last[n]] if n >= 0 else line[first[~n] : last[~n]][::-1]
                for n in numbers
            ]
        )
        if len(ring) > 3 and _meets(ring, frame) and not _wraps(ring):
            land.append(ring)
    line, first, last = _arcs(plane, "state", size)
    states = [
        arc
        for start, stop in zip(first.tolist(), last.tolist(), strict=True)
        if _meets(arc := line[start:stop], frame)
    ]
    return {"land": land, "states": states}


def _shortened(words: Sequence[str]) -> str:
    whole = " ".join(words)
    if len(whole) <= _WHOLE:
        return whole
    text = words[0]
    for word in words[1:]:
        if len(f"{text} {word}") > _CUT:
            break
        text = f"{text} {word}"
    return f"{text}…"


def labels(names: Sequence[str]) -> list[str]:
    """Name places for a map: ``metro-new-york-63217`` as New York.

    This applies only where every name is words joined by hyphens with a
    number behind them. The first word goes if all names share it. A long name
    keeps its first words, and a name that would repeat keeps its number.
    """
    if not names or not all(
        re.fullmatch(r"[a-z]+(-[a-z]+)*-\d+", name) for name in names
    ):
        return list(names)
    words = [name.split("-") for name in names]
    if len({parts[0] for parts in words}) == 1 and all(len(p) > 2 for p in words):
        words = [parts[1:] for parts in words]
    texts = [_shortened([word.title() for word in parts[:-1]]) for parts in words]
    return [
        text if texts.count(text) == 1 else f"{text} {parts[-1]}"
        for text, parts in zip(texts, words, strict=True)
    ]
