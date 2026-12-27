"""Places on the sphere: distances, and points estimated between known ones."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from math import asin, atan2, cos, degrees, dist, fsum, hypot, isnan, radians, sin, sqrt
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

EARTH_KM = 6371.0088
# Chord on the unit sphere for a distance of one kilometre over the ground.
MAP_GROUP_CHORD = 2 * sin(1 / (2 * EARTH_KM))
# The shortest element in the estimate, in the unit of its lengths.
_SHORT = 1e-6
# Two unit vectors closer than this, some millimeters, count as one direction.
_NO_ARC = 1e-9

Point = tuple[float, float]
Vector = tuple[float, float, float]
Edge = tuple[str, str, float]


def vector(point: Point) -> Vector:
    latitude, longitude = radians(point[0]), radians(point[1])
    across = cos(latitude)
    return across * cos(longitude), across * sin(longitude), sin(latitude)


def point(value: Sequence[float]) -> Point:
    x, y, z = value
    return degrees(atan2(z, hypot(x, y))), degrees(atan2(y, x))


def distance_km(a: Point, b: Point) -> float:
    """Length of the great circle between two points."""
    p, q = vector(a), vector(b)
    chord = sqrt(sum((s - t) ** 2 for s, t in zip(p, q, strict=True)))
    return 2 * EARTH_KM * asin(min(chord / 2, 1.0))


def one_name(point: Point) -> Point:
    """Write a place in one way: both sides of the date line, or any side of a pole."""
    latitude, longitude = point
    if abs(latitude) == 90:
        return latitude, 0.0
    return latitude, 180.0 if longitude == -180 else longitude


def map_group_point(members: Sequence[Point | None]) -> Point | None:
    """The spherical center when every member is known and every pair is close."""
    counts: Counter[Point] = Counter()
    for member in members:
        if member is None:
            return None
        counts[member] += 1
    places = sorted(counts)
    if len(places) < 2:
        return places[0] if places else None
    directions = [vector(place) for place in places]
    weighted = [
        tuple(axis * counts[place] for axis in direction)
        for place, direction in zip(places, directions, strict=True)
    ]
    center = [fsum(axis) for axis in zip(*weighted, strict=True)]
    length = hypot(*center)
    if not length:
        return None
    unit = [axis / length for axis in center]
    radius = max(dist(unit, v) for v in directions)
    # A spherical cap this small is convex. If all pairs are close, the center
    # is also close to each member. Points within half the limit pass directly.
    # Near either bound, use the direct pair test to avoid rounding at the edge.
    if radius > MAP_GROUP_CHORD + 1e-12 or (
        radius >= MAP_GROUP_CHORD / 2 - 1e-12
        and any(dist(a, b) >= MAP_GROUP_CHORD for a, b in combinations(directions, 2))
    ):
        return None
    return one_name(point(center))


def _opposite(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Whether points lie across the globe, so that no arc between them is shorter."""
    import numpy as np

    return np.linalg.norm(a + b, axis=-1) < _NO_ARC


def along(a: np.ndarray, b: np.ndarray, share: np.ndarray) -> np.ndarray:
    """The unit vectors at a share of the way from a to b on the great circle."""
    import numpy as np

    whole = np.linalg.norm(np.cross(a, b), axis=-1)
    angle = np.arctan2(whole, (a * b).sum(axis=-1))
    # Ends that all but coincide, or lie across the globe, have no arc between them.
    none = whole < _NO_ARC
    whole = np.where(none, 1, whole)
    first = np.where(none, 1, np.sin((1 - share) * angle) / whole)
    second = np.where(none, 0, np.sin(share * angle) / whole)
    return first[..., None] * a + second[..., None] * b


@dataclass(frozen=True, slots=True)
class Estimate:
    """A place found for a point.

    Without ``fixed`` its direction is unknown, because only one known point or
    two opposite ones lead to it. Then ``point`` is one of these, or the last
    point placed on the way to it.
    """

    point: Point
    fixed: bool


@dataclass(slots=True)
class _Way:
    """A path between two points, with what lies along it and how far."""

    a: int
    b: int
    length: float
    inside: list[tuple[int, float]]


def _joined(a: int, b: int, parts: Sequence[tuple[_Way, bool]]) -> _Way:
    """Make one way of others that follow one another, some of them backwards."""
    if len(parts) == 1 and parts[0][1]:
        return parts[0][0]
    length, inside = 0.0, []
    for way, forward in parts:
        if length:
            inside.append((way.a if forward else way.b, length))
        if forward:
            inside += [(at, length + passed) for at, passed in way.inside]
        else:
            back = length + way.length
            inside += [(at, back - passed) for at, passed in reversed(way.inside)]
        length += way.length
    return _Way(a, b, length, inside)


def _join(
    links: Sequence[Sequence[tuple[int, int]]],
    lengths: Sequence[float],
    known: int,
) -> list[_Way]:
    """Join elements that meet at points where nothing else ends."""
    walked = [False] * len(lengths)
    ways = []
    for start, incident in enumerate(links):
        if start >= known and len(incident) == 2:
            continue
        for edge, at in incident:
            if walked[edge]:
                continue
            walked[edge] = True
            total, inside = lengths[edge], []
            while at >= known and len(links[at]) == 2:
                inside.append((at, total))
                first, second = links[at]
                edge, at = second if walked[first[0]] else first
                walked[edge] = True
                total += lengths[edge]
            ways.append(_Way(start, at, total, inside))
    return ways


def _between(ways: Sequence[_Way], known: int) -> list[bool]:
    """Tell which ways are on some path between two different known points.

    With one more vertex joined to every known point, these are the ways in one
    biconnected component with that vertex.
    """
    root = -1
    found = [False] * len(ways)
    links: dict[int, list[tuple[int, int]]] = {root: []}
    ends = [(item.a, item.b) for item in ways]
    ends += [(root, vertex) for vertex in range(known)]
    for edge, (a, b) in enumerate(ends):
        if a != b:
            links.setdefault(a, []).append((edge, b))
            links.setdefault(b, []).append((edge, a))
    depth, low, time = {root: 0}, {root: 0}, 1
    passed: list[int] = []
    stack = [(root, -1, iter(links[root]))]
    while stack:
        vertex, arrival, rest = stack[-1]
        for edge, other in rest:
            if edge == arrival:
                continue
            if other not in depth:
                depth[other] = low[other] = time
                time += 1
                passed.append(edge)
                stack.append((other, edge, iter(links[other])))
                break
            if depth[other] < depth[vertex]:
                passed.append(edge)
                low[vertex] = min(low[vertex], depth[other])
        else:
            stack.pop()
            if not stack:
                break
            parent = stack[-1][0]
            low[parent] = min(low[parent], low[vertex])
            if low[vertex] >= depth[parent]:
                block = []
                while not block or block[-1] != arrival:
                    block.append(passed.pop())
                if parent == root:
                    for edge in block:
                        if edge < len(ways):
                            found[edge] = True
    return found


# A way so far: its length, its first end and the ways that it is made of.
_Course = tuple[float, int, list[tuple[_Way, bool]]]


def _reduce(ways: Iterable[_Way], known: int) -> tuple[list[_Way], list[_Way]]:
    """Leave the shortest way between two points, and join what then has no fork.

    Also returns the longer ways in the order that they were left out. The ends
    of one can lie along a way that remains or that was left out after it.
    """
    near: dict[int, dict[int, _Course]] = {}
    longer: list[tuple[int, int, _Course]] = []

    def add(a: int, b: int, run: _Course) -> None:
        other = near.setdefault(a, {}).get(b)
        if other is not None:
            run, over = (other, run) if other[0] <= run[0] else (run, other)
            longer.append((a, b, over))
        near[a][b] = run
        near.setdefault(b, {})[a] = run

    def leaving(start: int, run: _Course) -> list[tuple[_Way, bool]]:
        if run[1] == start:
            return run[2]
        return [(way, not forward) for way, forward in reversed(run[2])]

    def whole(a: int, b: int, run: _Course) -> _Way:
        return _joined(a, b, leaving(a, run))

    for way in ways:
        add(way.a, way.b, (way.length, way.a, [(way, True)]))
    pending = [at for at, met in near.items() if at >= known and len(met) == 2]
    while pending:
        vertex = pending.pop()
        if len(near.get(vertex, ())) != 2:
            continue
        (a, first), (b, second) = near.pop(vertex).items()
        del near[a][vertex], near[b][vertex]
        parts = [*leaving(a, first), *leaving(vertex, second)]
        add(a, b, (first[0] + second[0], a, parts))
        # A parallel way that went out can leave its end without a fork.
        pending += [end for end in (a, b) if end >= known and len(near[end]) == 2]
    shortest = [
        whole(a, b, run) for a, met in near.items() for b, run in met.items() if a < b
    ]
    return shortest, [whole(*item) for item in longer]


def _forks(
    anchors: np.ndarray, ways: Sequence[_Way], count: int
) -> tuple[np.ndarray, np.ndarray]:
    """Place the forks, each at the mean of its neighbors weighted by 1/length.

    Also marks the points whose place is defined. A mean without a direction
    has none, and neither has a fork that only two opposite points lead to.
    Such a fork stands at one of the known points that lead to it.
    """
    import numpy as np
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse.linalg import splu

    known = len(anchors)
    places = np.full((count, 3), np.nan)
    places[:known] = anchors
    defined = np.zeros(count, dtype=bool)
    defined[:known] = True
    a, b = np.array([(way.a, way.b) for way in ways], dtype=int).reshape(-1, 2).T
    ends = np.unique(np.concatenate([a, b]))
    free = ends[ends >= known]
    if not len(free):
        return places, defined
    weight = np.array([1 / way.length for way in ways])
    joined = coo_matrix((weight, (a, b)), (count, count)).tocsr()
    joined = (joined + joined.T).tocsr()
    matrix = (diags(joined.sum(axis=1).A1) - joined).tocsr()[free]
    pull = -(matrix[:, :known] @ anchors)
    found = splu(matrix[:, free].tocsc()).solve(pull)
    size = np.linalg.norm(found, axis=1)
    _, part = connected_components(joined[free][:, free], directed=False)
    leads: dict[int, set[int]] = {}
    reach = coo_matrix(joined[free][:, :known])
    for number, end in zip(part[reach.row].tolist(), reach.col.tolist(), strict=True):
        leads.setdefault(number, set()).add(end)
    astray = np.zeros(len(leads), dtype=bool)
    for number, ends in leads.items():
        astray[number] = len(ends) == 2 and _opposite(*anchors[list(ends)])
    lost = (size < _NO_ARC) | astray[part]
    first = np.array([min(leads[number]) for number in range(len(leads))])
    size[lost] = 1
    places[free] = np.where(lost[:, None], anchors[first[part]], found / size[:, None])
    defined[free] = ~lost
    return places, defined


def _fill(places: np.ndarray, defined: np.ndarray, ways: Sequence[_Way]) -> None:
    """Place what lies along each way at its share of the length.

    A way between opposite points, or from a point without a defined place, has
    no such share. What lies along it stands at an end with a defined place.
    """
    import numpy as np

    long = [way for way in ways if way.inside]
    if not long:
        return
    inside = [step for way in long for step in way.inside]
    vertex = np.array([number for number, _ in inside])
    passed = np.array([length for _, length in inside])
    a, b = np.array([(way.a, way.b) for way in long]).T
    sure = defined[a] & defined[b] & ~_opposite(places[a], places[b])
    # Without a share, all stands at the start, whatever the offsets.
    a, b = np.where(defined[a], a, b), np.where(defined[a], b, a)
    whole = np.where(sure, [way.length for way in long], np.inf)
    item = np.repeat(np.arange(len(long)), [len(way.inside) for way in long])
    places[vertex] = along(places[a[item]], places[b[item]], passed / whole[item])
    defined[vertex] = sure[item]


def _fill_longer(
    places: np.ndarray,
    defined: np.ndarray,
    ways: Sequence[_Way],
    longer: Sequence[_Way],
) -> None:
    """Place what lies along all ways, each after its ends."""
    after = {vertex: 1 for way in ways for vertex, _ in way.inside}
    levels: list[list[_Way]] = [list(ways)]
    for way in reversed(longer):
        level = max(after.get(way.a, 0), after.get(way.b, 0))
        if level == len(levels):
            levels.append([])
        levels[level].append(way)
        after.update((vertex, level + 1) for vertex, _ in way.inside)
    for level in levels:
        _fill(places, defined, level)


def _hang(places: np.ndarray, ways: Sequence[_Way]) -> None:
    """Give what no known point lies behind the place that it hangs from."""
    from numpy import isnan as missing

    near: dict[int, list[_Way]] = {}
    for way in ways:
        near.setdefault(way.a, []).append(way)
        near.setdefault(way.b, []).append(way)
    placed = ~missing(places[:, 0])
    reached = [vertex for vertex in near if placed[vertex]]
    root = {vertex: vertex for vertex in reached}
    for vertex in reached:
        for way in near[vertex]:
            for at in (*(at for at, _ in way.inside), way.a, way.b):
                if at not in root and not placed[at]:
                    root[at] = root[vertex]
                    if at in near:
                        reached.append(at)
    places[list(root)] = places[list(root.values())]


class Estimates:
    """The places found for points, by name."""

    def __init__(
        self, numbers: Mapping[str, int], vectors: np.ndarray, fixed: Sequence[bool]
    ) -> None:
        self._numbers, self.vectors, self._fixed = numbers, vectors, fixed

    def number(self, name: str) -> int | None:
        """The row of a point in ``vectors``, or None if it has no place."""
        number = self._numbers.get(name)
        if number is None or isnan(self.vectors[number, 0]):
            return None
        return number

    def fixed(self, name: str) -> bool:
        return self._fixed[self._numbers[name]]

    def get(self, name: str) -> Estimate | None:
        number = self.number(name)
        if number is None:
            return None
        return Estimate(point(self.vectors[number].tolist()), self._fixed[number])


def _read(
    known: Mapping[str, Point], pairs: Iterable[tuple[str, str]]
) -> tuple[dict[Point, int], dict[str, int], list[tuple[int, int]]]:
    """Number the known places, then the other points that elements join."""
    vertices: dict[Point, int] = {}
    # Known points at one place are one point: a loop between them has no direction.
    for place in known.values():
        vertices.setdefault(one_name(place), len(vertices))
    numbers = {name: vertices[one_name(place)] for name, place in known.items()}
    count, found = len(vertices), []
    for a, b in pairs:
        first, second = numbers.get(a), numbers.get(b)
        if first is None:
            first = numbers[a] = count
            count += 1
            second = first if a == b else second
        if second is None:
            second = numbers[b] = count
            count += 1
        found.append((first, second))
    return vertices, numbers, found


def _count(vertices: Mapping[Point, int], pairs: Iterable[tuple[int, int]]) -> int:
    return max(len(vertices) - 1, *map(max, pairs), -1) + 1


def leading(known: Mapping[str, Point], pairs: Iterable[tuple[str, str]]) -> list[bool]:
    """Tell which elements are on a way between two different known places."""
    vertices, _, joints = _read(known, pairs)
    ways = [_Way(a, b, 0.0, []) for a, b in joints]
    return _between(ways, len(vertices))


def estimate(known: Mapping[str, Point], edges: Sequence[Edge]) -> Estimates:
    """Place the points that elements of a given length join to known ones.

    A point on a way between two known points stands at its share of the
    length, along the great circle. Of several ways between the same two
    points, the shortest counts. A fork, where three or more ways then meet,
    stands at the mean of their other ends, each weighted by 1/length.

    A point that is on no such way keeps the place it hangs from and moves
    nothing. A way between opposite points of the globe has no direction, so
    what lies along it has no defined place either. A point that no known one
    leads to is left out.
    """
    import numpy as np

    vertices, numbers, pairs = _read(known, ((a, b) for a, b, _ in edges))
    links: list[list[tuple[int, int]]] = [[] for _ in range(_count(vertices, pairs))]
    for number, (first, second) in enumerate(pairs):
        if first != second:
            links[first].append((number, second))
            links[second].append((number, first))
    lengths = [max(length, _SHORT) for _, _, length in edges]

    known_count, count = len(vertices), len(links)
    ways = _join(links, lengths, known_count)
    marks = _between(ways, known_count)
    leading = [way for way, mark in zip(ways, marks, strict=True) if mark]
    shortest, longer = _reduce(leading, known_count)
    anchors = np.array([vector(place) for place in vertices]).reshape(-1, 3)
    vectors, defined = _forks(anchors, shortest, count)
    _fill_longer(vectors, defined, shortest, longer)
    _hang(vectors, [way for way, mark in zip(ways, marks, strict=True) if not mark])
    return Estimates(numbers, vectors, defined.tolist())
