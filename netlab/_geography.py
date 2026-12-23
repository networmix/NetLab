"""Places on the sphere: distances, and points estimated between known ones."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from math import asin, atan2, cos, degrees, hypot, isnan, radians, sin, sqrt
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

EARTH_KM = 6371.0088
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

    Without ``fixed`` its direction is unknown, because only one known point
    leads to it. Then ``point`` is that known point, or the last one placed
    on the way to it.
    """

    point: Point
    fixed: bool


@dataclass(slots=True)
class _Stretch:
    """A path between two forks or known points, with what lies along it."""

    a: int
    b: int
    length: float
    inside: list[tuple[int, float]]
    fixed: bool = False


def _stretches(
    links: Sequence[Sequence[tuple[int, int]]],
    lengths: Sequence[float],
    known: int,
) -> list[_Stretch]:
    """Join elements that meet at points where nothing else ends."""
    walked = [False] * len(lengths)
    stretches = []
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
            stretches.append(_Stretch(start, at, total, inside))
    return stretches


def _mark_fixed(stretches: Sequence[_Stretch], known: int, count: int) -> None:
    """Mark the stretches on some path between two different known points.

    With one more vertex joined to every known point, these are the stretches
    in one biconnected component with that vertex.
    """
    root = count
    links: list[list[tuple[int, int]]] = [[] for _ in range(count + 1)]
    ends = [(item.a, item.b) for item in stretches]
    ends += [(root, vertex) for vertex in range(known)]
    for edge, (a, b) in enumerate(ends):
        if a != b:
            links[a].append((edge, b))
            links[b].append((edge, a))
    depth, low = [-1] * (count + 1), [0] * (count + 1)
    depth[root], time = 0, 1
    passed: list[int] = []
    stack = [(root, -1, iter(links[root]))]
    while stack:
        vertex, arrival, rest = stack[-1]
        for edge, other in rest:
            if edge == arrival:
                continue
            if depth[other] < 0:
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
                        if edge < len(stretches):
                            stretches[edge].fixed = True


def _forks(
    anchors: np.ndarray, stretches: Sequence[_Stretch], count: int
) -> np.ndarray:
    """Place the forks, each at the mean of its neighbors weighted by 1/length."""
    import numpy as np
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse.linalg import splu

    known = len(anchors)
    places = np.full((count, 3), np.nan)
    places[:known] = anchors
    edges = [item for item in stretches if item.a != item.b]
    if not edges or count == known:
        return places
    a, b = np.array([(item.a, item.b) for item in edges]).T
    weight = np.array([1 / item.length for item in edges])
    joined = coo_matrix((weight, (a, b)), (count, count)).tocsr()
    joined = joined + joined.T
    _, part = connected_components(joined, directed=False)
    reached = np.isin(part, part[:known])
    free = np.flatnonzero(reached[known:]) + known
    if len(free):
        matrix = (diags(joined.sum(axis=1).A1) - joined).tocsr()
        pull = -(matrix[free][:, :known] @ anchors)
        places[free] = splu(matrix[free][:, free].tocsc()).solve(pull)
        size = np.linalg.norm(places[free], axis=1)
        # Known points opposite each other on the globe cancel out.
        size[size < _NO_ARC] = np.nan
        places[free] /= size[:, None]
    return places


def _fill(places: np.ndarray, stretches: Sequence[_Stretch]) -> None:
    """Place what lies along each stretch at its share of the way.

    A stretch between opposite points has no such way and loses its mark.
    """
    import numpy as np

    long = [item for item in stretches if item.inside]
    if not long:
        return
    inside = [step for item in long for step in item.inside]
    vertex = np.array([number for number, _ in inside])
    passed = np.array([length for _, length in inside])
    ends = np.array([(item.a, item.b) for item in long])
    for number in np.flatnonzero(_opposite(*places[ends.T])):
        long[number].fixed = False
    whole = np.array([item.length if item.fixed else np.inf for item in long])
    item = np.repeat(np.arange(len(long)), [len(item.inside) for item in long])
    start, end = places[ends[item, 0]], places[ends[item, 1]]
    places[vertex] = along(start, end, passed / whole[item])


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


def estimate(known: Mapping[str, Point], edges: Iterable[Edge]) -> Estimates:
    """Place the points that elements of a given length join to known ones.

    A point on a path between two known points stands at its share of the
    length, along the great circle. Paths that meet at a fork share one place
    for it. A point that no such path passes keeps the place it hangs from,
    and so does one between known points on opposite sides of the globe. A
    point that no known one leads to is left out.
    """
    import numpy as np

    vertices: dict[Point, int] = {}
    # Known points at one place are one point: a loop between them has no direction.
    for place in known.values():
        vertices.setdefault(one_name(place), len(vertices))
    numbers = {name: vertices[one_name(place)] for name, place in known.items()}
    links: list[list[tuple[int, int]]] = [[] for _ in vertices]
    lengths: list[float] = []
    for a, b, length in edges:
        first, second = numbers.get(a), numbers.get(b)
        if first is None:
            first = numbers[a] = len(links)
            links.append([])
        if second is None:
            second = first if a == b else len(links)
            if a != b:
                numbers[b] = second
                links.append([])
        if first != second:
            number = len(lengths)
            links[first].append((number, second))
            links[second].append((number, first))
            lengths.append(length if length > _SHORT else _SHORT)

    stretches = _stretches(links, lengths, len(vertices))
    _mark_fixed(stretches, len(vertices), len(links))
    anchors = np.array([vector(place) for place in vertices]).reshape(-1, 3)
    vectors = _forks(anchors, stretches, len(links))
    _fill(vectors, stretches)
    fixed = [False] * len(links)
    for item in stretches:
        if item.fixed:
            fixed[item.a] = fixed[item.b] = True
            for vertex, _ in item.inside:
                fixed[vertex] = True
    return Estimates(numbers, vectors, fixed)
