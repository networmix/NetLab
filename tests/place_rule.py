"""Where the places of a model stand, worked out from the document by the rule alone.

The rule is the list under "Places on the map" in ``docs/python.md``. This
reading of it is short and slow, shares nothing with the package and takes
physical elements only: each has two ends, of its own or of its holder.
"""

from fractions import Fraction
from math import acos, asin, atan2, cos, degrees, hypot, radians, sin, sqrt

import numpy as np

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
        lengths = self._lengths()
        self.lines = {
            at: length
            for at, length in lengths.items()
            if not self.items[at].get("segments")
        }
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

    def _stated(self, course):
        """What the elements of a course say of its length."""
        same = [at for at in self.elements if self.courses[at] == course]
        same.sort(key=lambda at: len(list(self._outward(at))))
        for read in (lambda at: self.items[at].get("length"), self._delay_length):
            said = [(at, value) for at in same if (value := read(at)) is not None]
            if said and said[0][0] == same[0]:
                return Fraction(said[0][1])
            if said:
                return min(Fraction(value) for _, value in said)
        return None

    def _straight(self, address):
        a, b = map(self.coordinates, self.ends(address))
        return (
            None
            if a is None or b is None
            else Fraction(kilometers(a, b) / self.unit_km)
        )

    def _lengths(self):
        courses = list(dict.fromkeys(self.courses.values()))
        length = {at: self._stated(at) for at in courses}
        chains = [at for at in courses if self.items[at].get("segments")]
        lines = [at for at in courses if at not in chains]
        for at in lines:
            if length[at] is None:
                length[at] = self._straight(at)
        for basis in ("stated", "straight", "mean"):
            passed = set()
            while True:
                waiting = []
                for order, chain in enumerate(chains):
                    parts = self.lines_of(chain)
                    left = [at for at in parts if length[at] is None]
                    whole = {
                        "stated": length[chain],
                        "straight": self._straight(chain),
                        "mean": 0,
                    }[basis]
                    if left and whole is not None and chain not in passed:
                        waiting.append((len(left), len(parts), order, whole))
                if not waiting:
                    break
                _, _, order, whole = min(waiting)
                parts = self.lines_of(chains[order])
                left = [at for at in parts if length[at] is None]
                known = [length[at] for at in parts if length[at] is not None]
                share = max(whole - sum(known), 0) / Fraction(len(left))
                if basis == "straight" and share == 0:
                    share = None
                if basis == "mean":
                    share = sum(known) / len(known) if known else None
                if share is None:
                    passed.add(chains[order])
                    continue
                for at in left:
                    length[at] = share
        known = [length[at] for at in lines if length[at] is not None]
        usual = sum(known) / len(known) if known else Fraction(1)
        return length | {at: usual for at in lines if length[at] is None}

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
        ways, dropped = self._reduced(self._leading(edges))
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

    def _leading(self, edges):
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

        for point in [p for p in self.at]:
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
