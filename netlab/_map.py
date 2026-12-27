"""A map of a network: projection, simplified lines and outlines."""

from __future__ import annotations

import re
from collections.abc import Sequence
from functools import lru_cache
from importlib.resources import files
from math import asinh, ceil, floor, inf, pi, radians, tan
from typing import TYPE_CHECKING

from ._geography import EARTH_KM, along

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import ArrayLike

# The grid and the scale of detail in the packaged outline.
STEPS_PER_DEGREE = 90
LEVEL_STEP = 1 / 8
_LEVEL_KM = 0.25
# A line longer than this gets points between its ends, to follow the globe.
_BEND_KM = 100
# The maximum chord error used to subdivide a great circle in projection km.
_BEND_ERROR_KM = 2
# Mercator is singular at the poles. Use the nearest latitude below 90°
# representable in radians for the finite drawing of either pole.
_POLE = pi / 2 - 2**-52
# A name up to the first length stays whole; a longer one is cut to the second.
_WHOLE, _CUT = 18, 12


class Plane:
    """Mercator's projection, in km to the east and south of the center.

    The scale is true at the equator. It grows toward the poles,
    so lengths and areas are not equal over the map.
    """

    around = 2 * pi * EARTH_KM

    def __init__(self, places: np.ndarray) -> None:
        """Center the plane on places given as unit vectors."""
        import numpy as np

        x, y, z = places.T
        north = np.arctan2(z, np.hypot(x, y))
        west = np.sort(np.degrees(np.arctan2(y, x)))
        # The map ends in the widest gap between the places.
        gaps = np.diff(west, append=west[0] + 360)
        first = int(gaps.argmax()) + 1
        middle = west[first % len(west)] + (360 - gaps.max()) / 2
        latitude = float(np.clip((north.min() + north.max()) / 2, -_POLE, _POLE))
        self.center = float(np.degrees(latitude)), float((middle + 180) % 360 - 180)
        self.equator_y = EARTH_KM * asinh(tan(latitude))

    def project(self, vectors: np.ndarray) -> np.ndarray:
        """Turn unit vectors into km to the east and south of the center."""
        import numpy as np

        x, y, z = vectors.T
        turn = np.arctan2(y, x) - radians(self.center[1])
        east = (turn + pi) % (2 * pi) - pi
        north = np.clip(np.arctan2(z, np.hypot(x, y)), -_POLE, _POLE)
        return np.column_stack(
            (EARTH_KM * east, self.equator_y - EARTH_KM * np.arcsinh(np.tan(north)))
        )

    def lines(self, vectors: np.ndarray) -> list[np.ndarray]:
        """Project the shorter great-circle arcs between the given vectors."""
        import numpy as np

        x, y, z = vectors.T
        meridian = np.arctan2(y, x)
        # A great circle through a pole approaches and leaves on opposite
        # meridians. There is no horizontal segment on the Mercator plane.
        polar = np.isclose(abs(np.diff(meridian)), pi, rtol=0, atol=1e-14)
        polar &= abs(z[:-1] + z[1:]) > 1e-14
        if not polar.any():
            return self.split(self._curve(vectors))

        parts, start, entry = [], 0, np.empty((0, 2))
        for at in np.flatnonzero(polar):
            segment = self.split(self._curve(vectors[start : at + 1]))
            segment[0] = np.vstack((entry, segment[0]))
            before, after = self.project(vectors[at : at + 2])
            pole_y = self.equator_y - EARTH_KM * asinh(
                tan(np.copysign(_POLE, z[at] + z[at + 1]))
            )
            segment[-1] = np.vstack((segment[-1], (before[0], pole_y)))
            parts.extend(segment)
            entry = np.array([[after[0], pole_y]])
            start = at + 1
        segment = self.split(self._curve(vectors[start:]))
        segment[0] = np.vstack((entry, segment[0]))
        return parts + segment

    def _curve(self, vectors: np.ndarray) -> np.ndarray:
        """Keep the extremal latitudes and subdivide as needed on the plane."""
        import numpy as np

        points = bend(_with_extremes(vectors))
        line = self.project(points)
        if len(points) < 2:
            return line
        active = np.arange(len(points) - 1)
        # The longitudes here are local to each chord. The seam is split later.
        for _ in range(32):
            left, right = points[active], points[active + 1]
            middle = along(left, right, np.full(len(active), 0.5))
            shown = self.project(middle)
            start = line[active]
            chord = line[active + 1] - start
            sample = shown - start
            for delta in (chord, sample):
                delta[:, 0] = (
                    delta[:, 0] + self.around / 2
                ) % self.around - self.around / 2
            away = _chord_error(sample, chord) > _BEND_ERROR_KM
            if not away.any():
                break
            cuts = active[away]
            points = np.insert(points, cuts + 1, middle[away], axis=0)
            line = np.insert(line, cuts + 1, shown[away], axis=0)
            left = cuts + np.arange(len(cuts))
            active = np.column_stack((left, left + 1)).ravel()
        return line

    def split(self, line: np.ndarray) -> list[np.ndarray]:
        """Split a projected line where it leaves one side for the other."""
        import numpy as np

        if not len(line):
            return []
        parts, start, entry = [], 0, line[:0]
        for at in np.flatnonzero(abs(np.diff(line[:, 0])) > self.around / 2):
            before, after = line[at], line[at + 1]
            side = self.around / 2 if before[0] > 0 else -self.around / 2
            ahead = after[0] + 2 * side - before[0]
            share = (side - before[0]) / ahead if ahead else 0
            level = before[1] + share * (after[1] - before[1])
            parts.append(np.vstack((entry, line[start : at + 1], (side, level))))
            entry = np.array([[-side, level]])
            start = at + 1
        return [*parts, np.vstack((entry, line[start:]))] if parts else [line]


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
    # A short arc near a pole can cover many degrees of longitude.
    azimuth = np.arctan2(line[:, 1], line[:, 0])
    turn = np.abs((np.diff(azimuth) + pi) % (2 * pi) - pi)
    parts = np.maximum(steps / _BEND_KM, turn / radians(2)).astype(int) + 1
    if len(line) < 2 or parts.max() == 1:
        return line
    start = np.repeat(np.arange(len(parts)), parts)
    done = np.arange(len(start)) - np.repeat(np.cumsum(parts) - parts, parts)
    added = along(line[start], line[start + 1], done / parts[start])
    return np.concatenate([added, line[-1:]])


def _with_extremes(line: np.ndarray) -> np.ndarray:
    """Insert the point nearest a pole when it lies inside a shorter arc."""
    import numpy as np

    start, end = line[:-1], line[1:]
    normal = np.cross(start, end)
    sine = np.linalg.norm(normal, axis=1)
    cosine = (start * end).sum(axis=1)
    angle = np.arctan2(sine, cosine)
    tangent = np.cross(normal, start)
    at = np.arctan2(tangent[:, 2], sine * start[:, 2]) % pi
    horizontal = np.hypot(normal[:, 0], normal[:, 1])
    inside = (sine > 1e-14) & (horizontal > 0) & (at > 0) & (at < angle)
    cuts = np.flatnonzero(inside)
    if not len(cuts):
        return line
    # Project the pole onto the great-circle plane. This avoids subtracting
    # nearly equal vectors when the extreme is very close to the pole.
    x, y, z = normal[cuts].T
    across = horizontal[cuts]
    sign = np.sign(
        start[cuts, 2] * np.cos(at[cuts])
        + (tangent[cuts, 2] / sine[cuts]) * np.sin(at[cuts])
    )
    extreme = np.column_stack((-z * (x / across), -z * (y / across), across))
    extreme *= (sign / sine[cuts])[:, None]
    return np.insert(line, cuts + 1, extreme, axis=0)


def _chord_error(samples: np.ndarray, chords: np.ndarray) -> np.ndarray:
    """Distances of samples from the finite chords, all relative to their starts."""
    import numpy as np

    squared = (chords * chords).sum(axis=1)
    share = np.divide(
        (samples * chords).sum(axis=1),
        squared,
        out=np.zeros_like(squared),
        where=squared > 0,
    )
    return np.hypot(*(samples - np.clip(share, 0, 1)[:, None] * chords).T)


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
    # The map grows toward the poles, and so does the detail that shows.
    north = np.radians(world[f"{layer}_points"][:, 1] / STEPS_PER_DEGREE)
    seen = size * np.cos(north)
    level = np.log2(np.maximum(seen, _LEVEL_KM) / _LEVEL_KM) / LEVEL_STEP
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


def _copies(line: np.ndarray, plane: Plane, frame: Sequence[float]) -> list[np.ndarray]:
    """A line made whole across the sides of the map, wherever it meets the frame."""

    left, right = line[:, 0].min(), line[:, 0].max()
    first = ceil((frame[0] - right) / plane.around)
    last = floor((frame[2] - left) / plane.around)
    copies = [line + (turn * plane.around, 0) for turn in range(first, last + 1)]
    return [copy for copy in copies if _meets(copy, frame)]


def _closed(ring: np.ndarray, plane: Plane) -> np.ndarray:
    """Close land that lies all around a pole along the edge of the map."""
    import numpy as np

    line = np.unwrap(ring[:, 0], period=plane.around)
    if abs(line[-1] - line[0]) < plane.around / 2:
        return np.column_stack((line, ring[:, 1]))
    pole = 90 if ring[:, 1].mean() < plane.equator_y else -90
    edge = plane.project(vectors([(pole, plane.center[1])]))[0, 1]
    # The side lines run along the same meridian, one turn apart.
    turns = [line[-1], line[0]]
    return np.concatenate(
        (
            np.column_stack((line, ring[:, 1])),
            np.column_stack((turns, np.full(2, edge))),
        )
    )


def _clip_ring(ring: np.ndarray, side: float) -> np.ndarray:
    """Clip a land ring at the two meridians delimiting the map sheet."""
    import numpy as np

    for edge, sign in ((-side, -1), (side, 1)):
        before = np.roll(ring, 1, axis=0)
        inside = sign * ring[:, 0] <= side
        crosses = inside != np.roll(inside, 1)
        if crosses.any():
            a, b = before[crosses], ring[crosses]
            share = (edge - a[:, 0]) / (b[:, 0] - a[:, 0])
            steps = np.empty((len(ring), 2, 2))
            steps[:, 1] = ring
            steps[crosses, 0] = np.column_stack(
                (np.full(len(a), edge), a[:, 1] + share * (b[:, 1] - a[:, 1]))
            )
            ring = steps[np.column_stack((crosses, inside))]
        else:
            ring = ring[inside]
    return ring


def outline(plane: Plane, frame: Sequence[float], size: float) -> dict[str, list]:
    """Draw the land and the inner borders that meet a frame, to a given detail."""
    import numpy as np

    world = _world()
    west, north, east, south = frame
    side = plane.around / 2
    frame = max(west, -side), north, min(east, side), south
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
        if len(ring) > 3:
            land.extend(
                clipped
                for copy in _copies(_closed(ring, plane), plane, frame)
                if len(clipped := _clip_ring(copy, side)) > 2
            )
    line, first, last = _arcs(plane, "state", size)
    states = [
        part
        for start, stop in zip(first.tolist(), last.tolist(), strict=True)
        for part in plane.split(line[start:stop])
        if _meets(part, frame)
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
