"""Where the places of a model stand, worked out from the document by the rule alone.

The rule is the list under "Places on the map" in ``docs/python.md``. This
reading of it is short and slow, shares nothing with the package and takes
physical elements only: each has two ends, of its own or of its holder.
"""

from fractions import Fraction
from math import acos, asin, atan2, cos, degrees, hypot, radians, sin, sqrt

import numpy as np
from scipy.optimize import nnls

EARTH_KM = 6371.0088
SHORTEST = 1e-6


def _xyz(place):
    lat, lon = map(radians, place)
    return cos(lat) * cos(lon), cos(lat) * sin(lon), sin(lat)


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def _mix(p, a, q, b):
    return tuple(p * x + q * y for x, y in zip(a, b, strict=True))


def _unit(a):
    size = sqrt(_dot(a, a))
    return None if size < 1e-9 else tuple(x / size for x in a)


def _opposite(a, b):
    return sum((x + y) ** 2 for x, y in zip(a, b, strict=True)) < 1e-18


def kilometers(a, b):
    a, b = _xyz(a), _xyz(b)
    return (
        2
        * EARTH_KM
        * asin(sqrt(sum((x - y) ** 2 for x, y in zip(a, b, strict=False))) / 2)
    )


class Rule:
    """The places of one document of physical objects."""

    def __init__(self, physical, unit="km"):
        self.unit_km = {"km": 1, "m": 0.001}[unit]
        self.items = {}
        self._flatten(physical, None)
        self.items = dict(sorted(self.items.items()))
        self.elements = [at for at in self.items if self.ends(at)]
        self.courses = {at: self._course(at) for at in self.elements}
        self.lines = self._lengths()
        self.ends_used = {end for at in self.lines for end in self.ends(at)}
        self._solve()

    def _flatten(self, objects, holder):
        for name, body in objects.items():
            address = name if holder is None else f"{holder}/{name}"
            self.items[address] = {**body, "holder": holder}
            self._flatten(body.get("physical", {}), address)

    def _outward(self, address):
        while address is not None:
            yield address
            address = self.items[address]["holder"]

    def ends(self, address):
        for at in self._outward(address):
            if "ends" in self.items[at]:
                return tuple(self.items[at]["ends"])
        return None

    def coordinates(self, address):
        for at in self._outward(address):
            if "lat" in self.items[at].get("attrs", {}):
                attrs = self.items[at]["attrs"]
                return attrs["lat"], attrs["lon"]
        return None

    # Courses and lengths

    def _outermost(self, address):
        return [at for at in self._outward(address) if self.ends(at)][-1]

    def _course(self, address):
        """The element whose course another one follows."""
        for at in self._outward(address):
            if self.items[at].get("segments"):
                return at
        outer = self._outermost(address)
        inside = [
            at
            for at in self.elements
            if self.items[at].get("segments") and outer in self._outward(at)
        ]
        return inside[0] if inside else outer

    def lines_of(self, chain):
        """Unfold a chain into the elements that have no segments."""
        found = []
        for at in (at.lstrip("/") for at in self.items[chain]["segments"]):
            course = self.courses[at]
            found += (
                self.lines_of(course)
                if self.items[course].get("segments")
                else [course]
            )
        return found

    def _delay_length(self, address):
        if "delay" not in self.items[address]:
            return None
        for at in self._outward(address):
            if (rate := self.items[at].get("delay_per_length")) is not None:
                return Fraction(self.items[address]["delay"]) / Fraction(rate)
        return None

    def _said(self, course):
        """What the elements of a course say of its length, a length before a delay."""
        inside = [at for at in self.elements if self.courses[at] == course]
        for rank, read in enumerate((self._length, self._delay_length)):
            around = [at for at in self._outward(course) if self.ends(at)]
            for at in reversed(around):
                if read(at) is not None:
                    return rank, float(read(at))
            said = [
                float(read(at))
                for at in inside
                if read(at) is not None
                and not any(
                    self.ends(holder) and read(holder) is not None
                    for holder in list(self._outward(at))[1:]
                )
            ]
            if said:
                return rank, min(said)
        return None

    def _length(self, address):
        return self.items[address].get("length")

    def _straight(self, address):
        a, b = map(self.coordinates, self.ends(address))
        return None if a is None or b is None else kilometers(a, b) / self.unit_km

    def _lengths(self):
        """Give each element without segments the length that all measurements allow."""
        courses = list(dict.fromkeys(self.courses.values()))
        chains = {
            at: frozenset(self.lines_of(at))
            for at in courses
            if self.items[at].get("segments")
        }
        self.lines = [at for at in courses if at not in chains]
        paths = {at: frozenset([at]) for at in self.lines} | chains
        self.length = dict.fromkeys(self.lines, 0.0)
        self.met = []
        said = {at: self._said(at) for at in courses}
        for at, path in paths.items():
            same = [said[other] for other in paths if paths[other] == path]
            said[at] = min((found for found in same if found), default=None)
        for rank in 0, 1:
            self._meet(
                (paths[at], found[1])
                for at, found in said.items()
                if found and found[0] == rank
            )
        ways = {at: self._straight(at) for at in courses if said[at] is None}
        ways = {at: way for at, way in ways.items() if way is not None}
        said |= {at: (2, way) for at, way in ways.items() if at not in chains}
        self._meet((paths[at], way) for at, way in ways.items() if at not in chains)
        known = self._settled(said)
        self._meet(
            [
                (paths[at], way)
                for at, way in ways.items()
                if at in chains
                and not paths[at] <= known.keys()
                and way > sum(known[line] for line in paths[at] & known.keys())
            ]
        )
        known = self._settled(said)
        opened = [at for at in self.lines if said[at] is None]
        if opened:
            usual = self._usual(known, [(paths[at], said[at]) for at in chains])
            rows = [frozenset([at]) for at in opened]
            self._nearest(rows, [usual] * len(rows), [1.0] * len(rows))
        return self.length

    def _meet(self, measures):
        """Meet lengths, those of a path before those of paths inside it."""
        measures = list(dict(measures).items())

        def level(path):
            return max(
                (1 + level(other) for other, _ in measures if other > path), default=0
            )

        levels = [level(path) for path, _ in measures]
        for depth in sorted(set(levels)):
            now = [m for m, at in zip(measures, levels, strict=True) if at == depth]
            rows, goals = [path for path, _ in now], [length for _, length in now]
            self._nearest(rows, goals, [1 / max(goal, SHORTEST) for goal in goals])

    def _row(self, path):
        return [float(at in path) for at in self.lines]

    def _nearest(self, paths, goals, weights):
        """Least squares without negative lengths, with all that is met kept so."""
        rows = np.array([self._row(path) for path in paths])
        root = np.sqrt(weights) / np.sqrt(max(weights))
        goals = np.array(goals)
        if self.met:
            kept = np.array([self._row(path) for path in self.met])
            totals = kept @ np.array([self.length[at] for at in self.lines])
            rows = np.vstack([kept * 1e6, rows * root[:, None]])
            goals = np.concatenate([totals * 1e6, goals * root])
        else:
            rows, goals = rows * root[:, None], goals * root
        size = max(goals.max(), 1.0)
        found, _ = nnls(rows, goals / size, maxiter=10000)
        self.length = dict(zip(self.lines, (found * size).tolist(), strict=True))
        self.met += paths

    def _settled(self, said):
        """The lengths that follow from what is met.

        Elements without a length that everything met treats alike share equally.
        """
        if not self.met:
            return {}
        rows = np.array([self._row(path) for path in self.met])
        follows = np.linalg.pinv(rows, rcond=1e-10) @ rows
        found = {}
        for at in self.lines:
            alike = {at}
            if said[at] is None:
                alike = {
                    line
                    for line in self.lines
                    if said[line] is None
                    and all((at in path) == (line in path) for path in self.met)
                }
            row = np.array(self._row(alike))
            if np.abs(row @ follows - row).max() < 1e-8:
                found[at] = sum(self.length[line] for line in alike) / len(alike)
        return found

    def _usual(self, known, chains):
        """The mean length on the ways between known places."""
        self.ends_used = {end for at in self.lines for end in self.ends(at)}
        joints = {at: tuple(map(self.point, self.ends(at))) for at in self.lines}
        edges = [(a, b, at) for at, (a, b) in joints.items() if a != b]
        starts = {p for a, b, _ in edges for p in (a, b) if p[0] == "known"}
        on = {at for _, _, at in self._leading(edges, starts)}
        lengths = [known[at] for at in known.keys() & on]
        if lengths:
            return sum(lengths) / len(lengths)
        said = [(found[1], len(path)) for path, found in chains if found and path & on]
        return sum(s for s, _ in said) / sum(n for _, n in said) if said else 1.0

    # Places

    def point(self, place):
        """The point that a place stands at: known, or the outermost end around it."""
        if (at := self.coordinates(place)) is not None:
            return "known", *(round(value, 9) for value in _xyz(at))
        around = [at for at in self._outward(place) if at in self.ends_used]
        return around[-1] if around else None

    def _solve(self):
        edges = []
        for at, length in self.lines.items():
            a, b = map(self.point, self.ends(at))
            if a != b:
                edges.append((a, b, max(float(length), SHORTEST), []))
        self.at = {p: p[1:] for a, b, *_ in edges for p in (a, b) if p[0] == "known"}
        self.at = {p: _unit(v) for p, v in self.at.items()}
        self.sure = set(self.at)
        ways, dropped = self._reduced(self._leading(edges, self.at))
        self._place_forks(ways)
        self._place_inside(ways)
        for way in reversed(dropped):
            self._place_inside([way])
        moved = True
        while moved:
            moved = False
            for a, b, *_ in edges:
                for p, q in ((a, b), (b, a)):
                    if p in self.at and q not in self.at:
                        self.at[q] = self.at[p]
                        moved = True

    def _leading(self, edges, starts):
        """The elements on some path between two different known points."""
        found = set()

        def walk(start, at, seen, path):
            for number, (a, b, *_) in enumerate(edges):
                if at not in (a, b) or number in path:
                    continue
                onward = b if at == a else a
                if onward in seen:
                    continue
                if onward[0] == "known":
                    found.update([*path, number])
                else:
                    walk(start, onward, seen | {onward}, [*path, number])

        for point in starts:
            walk(point, point, {point}, [])
        return [edges[number] for number in sorted(found)]

    def _reduced(self, ways):
        """Drop longer parallel ways and join ways at points without a fork."""
        ways, dropped = list(ways), []
        while True:
            pairs = [
                (x, y)
                for i, x in enumerate(ways)
                for y in ways[i + 1 :]
                if {x[0], x[1]} == {y[0], y[1]}
            ]
            if pairs:
                over = max(pairs[0], key=lambda way: way[2])
                ways = [way for way in ways if way is not over]
                dropped.append(over)
                continue
            free = {p for way in ways for p in way[:2]} - set(self.at)
            passed = [p for p in free if sum(p in way[:2] for way in ways) == 2]
            if not passed:
                return ways, dropped
            p = passed[0]
            first, second = (way for way in ways if p in way[:2])
            ways = [way for way in ways if p not in way[:2]]
            (a, _, one, before), (b, _, two, after) = (
                way if way[1] == p else self._turned(way) for way in (first, second)
            )
            whole = one + two
            after = [(q, whole - passed) for q, passed in after]
            ways.append((a, b, whole, [*before, (p, one), *after]))

    @staticmethod
    def _turned(way):
        a, b, length, inside = way
        return b, a, length, [(p, length - passed) for p, passed in inside]

    def _place_forks(self, ways):
        free = list(
            dict.fromkeys(p for way in ways for p in way[:2] if p not in self.at)
        )
        if not free:
            return
        matrix, pull = np.zeros((len(free),) * 2), np.zeros((len(free), 3))
        for a, b, length, _ in ways:
            for p, q in ((a, b), (b, a)):
                if p in free:
                    matrix[free.index(p), free.index(p)] += 1 / length
                    if q in free:
                        matrix[free.index(p), free.index(q)] -= 1 / length
                    else:
                        pull[free.index(p)] += np.array(self.at[q]) / length
        found = np.linalg.solve(matrix, pull)
        near = {p: {p} for p in free}
        for _ in free:
            for a, b, *_ in ways:
                for p, q in ((a, b), (b, a)):
                    if p in near:
                        near[p] |= near.get(q, {q})
        known = {p: sorted(q for q in near[p] if q in self.sure) for p in free}
        for p, place in zip(free, found, strict=True):
            place, ends = _unit(place), known[p]
            if place and not (len(ends) == 2 and _opposite(*map(self.at.get, ends))):
                self.at[p] = place
                self.sure.add(p)
            else:
                self.at[p] = self.at[ends[0]]

    def _place_inside(self, ways):
        for a, b, length, inside in ways:
            x, y = self.at[a], self.at[b]
            if not {a, b} <= self.sure or _opposite(x, y):
                for p, _ in inside:
                    self.at[p] = x if a in self.sure else y
                continue
            angle = acos(max(-1.0, min(1.0, _dot(x, y))))
            side = _unit(_mix(1, y, -cos(angle), x))
            for p, passed in inside:
                turn = angle * passed / length
                self.at[p] = x if side is None else _mix(cos(turn), x, sin(turn), side)
                self.sure.add(p)

    def place(self, address):
        """What a place rests on, and its latitude and longitude if it is defined."""
        if (known := self.coordinates(address)) is not None:
            return "known", known
        point = self.point(address)
        if point not in self.sure:
            return "unplaced", None
        x, y, z = self.at[point]
        return "estimated", (degrees(atan2(z, hypot(x, y))), degrees(atan2(y, x)))
