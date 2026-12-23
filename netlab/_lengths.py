"""Lengths of elements from what is measured along the chains that they form."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    import numpy as np

# How much more an earlier measurement weighs than the ones after it.
_FIRST = 1e6
# The least length that a measurement is weighed by.
_LEAST = 1e-6


class Known(NamedTuple):
    """A length, and how much it counts: a lower rank comes first."""

    length: float
    rank: int


@dataclass(frozen=True, slots=True)
class Chain:
    """Elements end to end, their length together if known, and the straight way."""

    elements: Sequence[str]
    known: Known | None
    straight: float | None


class _Part(NamedTuple):
    """Elements in the same chains, all with a known length or all without one."""

    elements: list[str]
    rank: int | None
    length: float


class _Course:
    """Chains that share elements, and so are measured together."""

    def __init__(self, chains: Sequence[Chain], parts: Mapping[tuple, _Part]) -> None:
        import numpy as np

        self.chains, self.parts = chains, list(parts.values())
        self.within = np.array(
            [
                [index in signature for signature, _ in parts]
                for index in range(len(chains))
            ]
        ).astype(float)
        self.totals = np.zeros(len(self.parts))
        self._met = np.zeros((0, len(self.parts)))

    def _level(self, chains: Sequence[int]) -> tuple[dict[int, int], np.ndarray]:
        """Count what holds each chain, and each part: a longer course goes first."""
        import numpy as np

        levels: dict[int, int] = {}
        for index in sorted(chains, key=lambda index: -self.within[index].sum()):
            row = self.within[index]
            around = [
                level + 1
                for other, level in levels.items()
                if (self.within[other] >= row).all()
                and (self.within[other] > row).any()
            ]
            levels[index] = max(around, default=0)
        parts = np.zeros(len(self.parts), dtype=int)
        for index, level in levels.items():
            inside = self.within[index] > 0
            parts[inside] = np.maximum(parts[inside], level + 1)
        return levels, parts

    def _meet(self, rows: np.ndarray, goals: np.ndarray, weights: np.ndarray) -> None:
        """Come as near to the goals as what is met already allows."""
        import numpy as np
        from scipy.optimize import lsq_linear

        root = np.sqrt(weights)[:, None]
        scale = float(max(goals.max(), self.totals.max(), _LEAST))
        first = _FIRST * root.max()
        found = lsq_linear(
            np.vstack([first * self._met, root * rows]),
            np.concatenate([first * (self._met @ self.totals), root[:, 0] * goals])
            / scale,
            bounds=(0, np.inf),
            method="bvls",
            tol=1e-15,
        )
        self.totals = np.maximum(found.x, 0) * scale
        self._met = np.vstack([self._met, rows])

    def _meet_rank(
        self, chains: Mapping[int, float], parts: Mapping[int, float]
    ) -> None:
        """Meet lengths of one rank, those of longer courses before those inside."""
        import numpy as np

        levels, inside = self._level(list(chains))
        goals: dict[int, list[tuple[np.ndarray, float]]] = {}
        for index, length in chains.items():
            goals.setdefault(levels[index], []).append((self.within[index], length))
        for index, length in parts.items():
            row = np.eye(len(self.parts))[index]
            goals.setdefault(int(inside[index]), []).append((row, length))
        for level in sorted(goals):
            rows, lengths = zip(*goals[level], strict=True)
            goal = np.array(lengths)
            self._meet(np.array(rows), goal, 1 / np.maximum(goal, _LEAST))

    def settled(self) -> list[float | None]:
        """Find the parts whose length together follows from the measurements.

        Those without a known length that all measurements treat alike share
        theirs equally among their elements.
        """
        import numpy as np
        from scipy.linalg import null_space

        if not len(self._met):
            return [None] * len(self.parts)
        free = null_space(self._met, rcond=1e-9)
        alike: dict[object, list[int]] = {}
        for index, part in enumerate(self.parts):
            key = index if part.rank is not None else self._met[:, index].tobytes()
            alike.setdefault(key, []).append(index)
        found: list[float | None] = [None] * len(self.parts)
        for same in alike.values():
            if np.linalg.norm(free[same].sum(axis=0)) < 1e-9:
                count = sum(len(self.parts[index].elements) for index in same)
                each = float(self.totals[same].sum()) / count
                for index in same:
                    found[index] = each * len(self.parts[index].elements)
        return found

    def measure(self) -> None:
        """Meet all known lengths, then the straight ways that leave some room."""
        import numpy as np

        ranks = {chain.known.rank for chain in self.chains if chain.known}
        ranks |= {part.rank for part in self.parts if part.rank is not None}
        for rank in sorted(ranks):
            chains = {
                index: chain.known.length
                for index, chain in enumerate(self.chains)
                if chain.known and chain.known.rank == rank
            }
            parts = {
                i: part.length for i, part in enumerate(self.parts) if part.rank == rank
            }
            self._meet_rank(chains, parts)
        settled = self.settled()
        straight = {}
        for index, chain in enumerate(self.chains):
            known = [settled[part] for part in np.flatnonzero(self.within[index])]
            if chain.known or chain.straight is None or None not in known:
                continue
            if chain.straight > sum(length or 0.0 for length in known):
                straight[index] = chain.straight
        if straight:
            self._meet_rank(straight, {})

    def even_out(self, usual: float) -> None:
        """Give the parts that are still open lengths as near to the usual as can be."""
        import numpy as np

        open_ = [i for i, part in enumerate(self.parts) if part.rank is None]
        if open_:
            count = np.array([len(self.parts[i].elements) for i in open_])
            self._meet(np.eye(len(self.parts))[open_], count * usual, 1 / count)


def _paths(
    elements: Mapping[str, Known | None], chains: Sequence[Chain]
) -> tuple[dict[str, Known | None], list[Chain]]:
    """Keep one length for the same elements: of the first rank, the shortest."""
    single, paths = dict(elements), {}
    for chain in chains:
        path, known = frozenset(chain.elements), chain.known
        if len(path) == 1:
            (at,) = path
            single[at] = _first(single[at], known)
        elif (other := paths.get(path)) is None:
            paths[path] = chain
        elif known is not None:
            paths[path] = replace(other, known=_first(other.known, known))
    return single, list(paths.values())


def _first(a: Known | None, b: Known | None) -> Known | None:
    known = [(item.rank, item.length) for item in (a, b) if item is not None]
    return Known(min(known)[1], min(known)[0]) if known else None


def _courses(
    elements: Mapping[str, Known | None], chains: Sequence[Chain]
) -> Iterable[_Course]:
    """Sort elements by the chains that they are in, and chains by shared elements."""
    chains = [
        chain
        for chain in chains
        if chain.known or any(elements[at] is None for at in chain.elements)
    ]
    signatures: dict[str, tuple[int, ...]] = {}
    for index, chain in enumerate(chains):
        for at in chain.elements:
            signatures[at] = (*signatures.get(at, ()), index)
    first = list(range(len(chains)))

    def root(index: int) -> int:
        while first[index] != index:
            first[index] = index = first[first[index]]
        return index

    for signature in set(signatures.values()):
        for index in signature:
            first[root(index)] = root(signature[0])
    members: dict[int, dict[int, int]] = {}
    for index in range(len(chains)):
        group = members.setdefault(root(index), {})
        group[index] = len(group)
    parts: dict[int, dict[tuple, _Part]] = {number: {} for number in members}
    for at, signature in signatures.items():
        number, known = root(signature[0]), elements[at]
        local = tuple(members[number][index] for index in signature)
        rank = None if known is None else known.rank
        found = parts[number].get((local, rank))
        before = ([], rank, 0.0) if found is None else found
        before[0].append(at)
        length = before[2] + (0.0 if known is None else known.length)
        parts[number][local, rank] = _Part(before[0], rank, length)
    for number, group in members.items():
        yield _Course([chains[index] for index in group], parts[number])


def lengths(
    elements: Mapping[str, Known | None],
    chains: Sequence[Chain],
    usual: Callable[[Mapping[str, float]], float],
) -> dict[str, float]:
    """Find the length of every element.

    A known length says how far apart two points of a course are, so all of
    them are met together. If they disagree, a lower rank comes before a higher
    one, and a chain before what it leads through, which stretches or shrinks
    in proportion. Chains that only overlap give way to one another.

    A chain without a length then takes that of the straight way, if this is
    longer than what is known in it. What still is open comes as near to the
    usual length as the chains allow. ``usual`` is asked for it only then, with
    the lengths found so far.
    """
    elements, chains = _paths(elements, chains)
    found = {at: known.length for at, known in elements.items() if known is not None}
    courses = list(_courses(elements, chains))
    for course in courses:
        course.measure()
        for part, total in zip(course.parts, course.settled(), strict=True):
            for at in part.elements:
                if total is None:
                    found.pop(at, None)
                elif part.rank is None:
                    found[at] = total / len(part.elements)
                elif part.length:
                    found[at] = found[at] * total / part.length
    if len(found) == len(elements):
        return found
    length = usual(found)
    for course in courses:
        course.even_out(length)
        for part, total in zip(course.parts, course.totals.tolist(), strict=True):
            if part.rank is None:
                found.update((at, total / len(part.elements)) for at in part.elements)
    return {at: found.get(at, length) for at in elements}
