"""Lengths of elements from what is measured along the chains that they form."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import NamedTuple

from netlab_model import read_fraction

# A sum of parts that is zero: the coefficient of each part, and of one under _ONE.
_Sum = dict[int, Fraction]
_ONE = -1
# How far apart lengths may be that agree, as a share of the longest: no more than
# numbers rounded to a computer's precision are.
_CLOSE = 1e-9


class Known(NamedTuple):
    """A length, and how much it counts: a lower rank comes first."""

    length: Fraction
    rank: int


@dataclass(frozen=True, slots=True)
class Chain:
    """Elements end to end, their length together if known, and the straight way."""

    elements: Sequence[str]
    known: Known | None
    straight: Fraction | None


class _Part(NamedTuple):
    """One element with a known length, or all without one in the same chains."""

    elements: list[str]
    known: Known | None


class _Measure(NamedTuple):
    """The length of some parts together, said by a chain or by themselves."""

    path: frozenset[int]
    length: Fraction
    chain: Chain | None


# Parts that all measures treat alike, and their length together if it is known.
_Room = list[tuple[frozenset[int], Fraction | None]]


class _Sums:
    """Independent sums. Each has a part that no later sum contains."""

    def __init__(self) -> None:
        self.rows: dict[int, tuple[int, _Sum]] = {}

    def rest(self, row: Mapping[int, Fraction]) -> _Sum:
        """Take out of a sum all that follows from these."""
        row = dict(row)
        while own := [at for at in row if at in self.rows]:
            at = min(own, key=lambda at: self.rows[at][0])
            share = row[at]
            for other, value in self.rows[at][1].items():
                left = row.get(other, 0) - share * value
                if left:
                    row[other] = Fraction(left)
                else:
                    row.pop(other, None)
        return row

    def add(self, row: Mapping[int, Fraction], at: int) -> None:
        """Keep a sum that ``rest`` returned, by one of its parts."""
        share = row[at]
        scaled = {other: value / share for other, value in row.items()}
        self.rows[at] = len(self.rows), scaled


class _Groups:
    """Numbers in groups that can be joined."""

    def __init__(self) -> None:
        self._up: dict[int, int] = {}

    def of(self, item: int) -> int:
        while (up := self._up.get(item, item)) != item:
            self._up[item] = item = self._up.get(up, up)
        return item

    def join(self, items: Iterable[int]) -> None:
        first, *others = items
        for item in others:
            self._up[self.of(item)] = self.of(first)


class _Course:
    """Chains that share elements, and so are measured together."""

    def __init__(self, chains: Sequence[Chain], parts: Mapping[tuple, _Part]) -> None:
        self.chains, self.parts = chains, list(parts.values())
        self.within = [
            frozenset(
                at for at, (signature, _) in enumerate(parts) if index in signature
            )
            for index in range(len(chains))
        ]
        self.met: list[_Measure] = []
        self._sums = _Sums()
        self._room: _Room | None = [(frozenset(range(len(self.parts))), None)]

    def _agreed(self, now: Sequence[_Measure]) -> list[_Measure]:
        """Make measures agree with each other, then with those met before.

        Those that contradict each other are left out. Those that contradict only
        what is met change in proportion.
        """
        longest = max((item.length for item in (*self.met, *now)), default=0)
        now = _reconciled(now, _Sums(), read_fraction(str(_CLOSE)) * longest)
        return _reconciled(now, self._sums, None)

    def _possible(self, measures: Sequence[_Measure]) -> bool:
        """Whether lengths that are not negative have all these sums."""
        import numpy as np
        from scipy.optimize import nnls

        parts = set().union(*(item.path for item in measures))
        number = {at: index for index, at in enumerate(parts)}
        rows = np.zeros((len(measures), len(parts)))
        for row, item in zip(rows, measures, strict=True):
            row[[number[at] for at in item.path]] = 1
        most = max(item.length for item in measures) or 1
        goals = np.array([float(item.length / most) for item in measures])
        return bool(nnls(rows, goals)[1] <= _CLOSE * len(measures))

    def _impossible(self, now: Sequence[_Measure]) -> set[int]:
        """Find the measures that would make some length negative.

        These are the ones that do so by themselves, or else all that do so
        together and are tied by shared parts.
        """
        if not now:
            return set()
        ties = _Groups()
        for item in (*self.met, *now):
            ties.join(item.path)
        met: dict[int, list[_Measure]] = {}
        groups: dict[int, list[int]] = {}
        for item in self.met:
            met.setdefault(ties.of(min(item.path)), []).append(item)
        for index, item in enumerate(now):
            groups.setdefault(ties.of(min(item.path)), []).append(index)
        wrong: set[int] = set()
        for group, members in groups.items():
            before = met.get(group, [])
            if not self._possible([*before, *(now[i] for i in members)]):
                alone = {i for i in members if not self._possible([*before, now[i]])}
                wrong |= alone or {*members}
        return wrong

    def _meet(self, measured: Sequence[_Measure]) -> None:
        """Meet lengths of one rank, those of longer courses before those inside."""
        chains = {item.path for item in measured if item.chain is not None}
        levels: dict[frozenset[int], int] = {}
        for path in sorted(chains, key=len, reverse=True):
            around = (level + 1 for other, level in levels.items() if other > path)
            levels[path] = max(around, default=0)
        ranked: dict[int, list[_Measure]] = {}
        for item in measured:
            if item.chain is not None:
                level = levels[item.path]
            else:
                around = (at + 1 for path, at in levels.items() if path >= item.path)
                level = max(around, default=0)
            ranked.setdefault(level, []).append(item)
        for level in sorted(ranked):
            now = self._agreed(ranked[level])
            if (room := _filled(self._room, now)) is None:
                for _ in range(2):
                    refused = self._impossible(now)
                    now = [item for i, item in enumerate(now) if i not in refused]
                room = _filled(self._room, now)
            self._room = room
            for item in now:
                self.met.append(item)
                rest = self._sums.rest(_sum(item.path, item.length))
                at = next((at for at in rest if at >= 0), None)
                if at is not None:
                    self._sums.add(rest, at)

    def settled(self) -> list[Fraction | None]:
        """Find the parts whose length follows from what is met.

        Those that everything met treats alike share theirs equally, unless
        each has its own.
        """
        alike: dict[object, list[int]] = {}
        for index in range(len(self.parts)):
            over = tuple(i for i, item in enumerate(self.met) if index in item.path)
            alike.setdefault(over, []).append(index)
        found: list[Fraction | None] = [None] * len(self.parts)
        for same in alike.values():
            rest = self._sums.rest(dict.fromkeys(same, Fraction(1)))
            if rest.keys() <= {_ONE}:
                count = sum(len(self.parts[index].elements) for index in same)
                each = rest.get(_ONE, Fraction(0)) / count
                for index in same:
                    found[index] = each * len(self.parts[index].elements)
        return found

    def measure(self) -> None:
        """Meet all known lengths, then the straight ways that leave some room."""
        measured: dict[int, list[_Measure]] = {}
        for path, chain in zip(self.within, self.chains, strict=True):
            if chain.known:
                item = _Measure(path, chain.known.length, chain)
                measured.setdefault(chain.known.rank, []).append(item)
        for index, part in enumerate(self.parts):
            if part.known:
                item = _Measure(frozenset([index]), part.known.length, None)
                measured.setdefault(part.known.rank, []).append(item)
        for rank in sorted(measured):
            self._meet(measured[rank])
        settled = self.settled()
        straight = []
        for path, chain in zip(self.within, self.chains, strict=True):
            known = [settled[part] for part in path]
            if chain.known or chain.straight is None or None not in known:
                continue
            if chain.straight > sum(length or 0 for length in known):
                straight.append(_Measure(path, chain.straight, chain))
        self._meet(straight)

    def even_out(self, usual: float) -> list[float]:
        """Give all parts lengths that are as near to the usual as the sums allow."""
        import numpy as np
        from scipy.linalg import null_space
        from scipy.optimize import nnls

        count = np.array([len(part.elements) for part in self.parts], dtype=float)
        if not self._sums.rows:
            return (count * usual).tolist()
        rows = np.zeros((len(self._sums.rows), len(count)))
        goals = np.zeros(len(rows))
        for index, (_, row) in enumerate(self._sums.rows.values()):
            for at, value in row.items():
                if at == _ONE:
                    goals[index] = -float(value)
                else:
                    rows[index, at] = float(value)
        size = float(max(np.abs(goals).max(), usual, _CLOSE))
        wide, goals, usual = np.sqrt(count), goals / size, usual / size
        rows = rows * wide
        # Of all lengths with these sums, the nearest to the usual ones.
        away = np.linalg.lstsq(rows, goals - rows @ (wide * usual), rcond=None)[0]
        if (away + wide * usual).min() < -_CLOSE:
            # The nearest of those that are not negative.
            free = null_space(rows)
            least = -wide * usual - away - _CLOSE
            pull = np.vstack([free.T, least])
            aim = np.zeros(len(pull))
            aim[-1] = 1
            left = pull @ nnls(pull, aim)[0] - aim
            away = away - free @ (left[:-1] / left[-1])
        return (np.maximum(away + wide * usual, 0) * wide * size).tolist()


def _filled(room: _Room | None, measures: Sequence[_Measure]) -> _Room | None:
    """Fit measures, each into parts that all earlier ones treat alike.

    If this works, some lengths that are not negative have all these sums. If it
    does not, they may still exist.
    """
    if room is None:
        return None
    room = [*room]
    for path, length, _ in measures:
        at = next((at for at, (same, _) in enumerate(room) if path <= same), None)
        if at is None:
            return None
        same, most = room.pop(at)
        others, left = same - path, None if most is None else most - length
        if length < 0 or left is not None and (left < 0 or left and not others):
            return None
        room.append((path, length))
        if others:
            room.append((others, left))
    return room


def _reconciled(
    now: Sequence[_Measure], before: _Sums, close: Fraction | None
) -> list[_Measure]:
    """Change measures so that they agree with each other and with sums before them.

    Sums depend on one another in minimal sets, and measures tied by such sets
    change together. If they cannot agree, or only by changes further apart than
    ``close``, all of them are left out.
    """
    # What several measures say alike counts once.
    said: dict[tuple[frozenset[int], Fraction], int] = {}
    numbers = [said.setdefault(item[:2], -2 - len(said)) for item in now]
    found, ties = _Sums(), _Groups()
    loops: list[tuple[int, _Sum, Fraction]] = []
    # Each row carries its number, below _ONE, to tell what it is made of.
    for (path, length), number in said.items():
        row = before.rest(_sum(path, length))
        rest = found.rest({**row, number: Fraction(1)})
        at = next((at for at in rest if at >= 0), None)
        if at is None:
            error = rest.pop(_ONE, Fraction(0))
            loops.append((number, rest, error))
            ties.join(rest)
        else:
            found.add(rest, at)
    groups: dict[int, list[tuple[int, _Sum, Fraction]]] = {}
    for item in loops:
        groups.setdefault(ties.of(item[0]), []).append(item)
    lengths = {number: length for (_, length), number in said.items()}
    refused = set()
    for group, members in groups.items():
        if any(error for *_, error in members):
            changed = _closed(members, lengths, close)
            if changed is None:
                refused.add(group)
            else:
                lengths |= changed
    return [
        _Measure(item.path, lengths[number], item.chain)
        for number, item in zip(numbers, now, strict=True)
        if ties.of(number) not in refused
    ]


def _closed(
    loops: Sequence[tuple[int, _Sum, Fraction]],
    lengths: Mapping[int, Fraction],
    close: Fraction | None,
) -> dict[int, Fraction] | None:
    """Change lengths as little as loops of sums need to close.

    Each loop has a length that no other one takes, and says how often it takes
    each length and by how much it falls short. The longer a length, the more it
    changes, so parts that miss a whole change in proportion. The answer does not
    depend on which loops describe a group. It is None if some length would be
    below zero. With ``close`` all change alike, and it is None if the changes are
    further apart than that.
    """
    import numpy as np

    if close is not None and all(
        len(loop) == 2 and not sum(loop.values()) for _, loop, _ in loops
    ):
        # Lengths of one path: they meet at their mean.
        alike = {at: lengths[at] for _, loop, _ in loops for at in loop}
        if max(alike.values()) - min(alike.values()) > close:
            return None
        return dict.fromkeys(alike, sum(alike.values(), Fraction(0)) / len(alike))
    number = {
        at: index for index, at in enumerate({at for _, x, _ in loops for at in x})
    }
    most = max(max(lengths[at] for at in number), *(abs(miss) for *_, miss in loops))
    rows = np.zeros((len(loops), len(number)))
    for row, (_, loop, _) in zip(rows, loops, strict=True):
        row[[number[at] for at in loop]] = [float(value) for value in loop.values()]
    goals = np.array([float(miss / most) for *_, miss in loops])
    share = np.ones(len(number))
    if close is None:
        share = np.sqrt([float(lengths[at] / most) for at in number])
    least = share * np.linalg.lstsq(rows * share, goals, rcond=1e-12)[0]
    if np.abs(rows @ least - goals).max() > _CLOSE:
        # Only lengths of zero, which have no proportion.
        return None
    if close is not None and np.ptp([0, *least]) > close / most:
        return None
    moves = {at: Fraction(least[index]) * most for at, index in number.items()}
    # Close each loop exactly.
    for own, loop, miss in loops:
        moves[own] += miss - sum(value * moves[at] for at, value in loop.items())
    changed = {at: lengths[at] + move for at, move in moves.items()}
    return None if min(changed.values()) < -Fraction(_CLOSE) * most else changed


def _sum(path: Iterable[int], length: Fraction) -> _Sum:
    row = dict.fromkeys(path, Fraction(1))
    return {**row, _ONE: -length} if length else row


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
        for at in dict.fromkeys(chain.elements):
            signatures[at] = (*signatures.get(at, ()), index)
    ties = _Groups()
    for signature in set(signatures.values()):
        ties.join(signature)
    members: dict[int, dict[int, int]] = {}
    for index in range(len(chains)):
        group = members.setdefault(ties.of(index), {})
        group[index] = len(group)
    parts: dict[int, dict[tuple, _Part]] = {number: {} for number in members}
    for at, signature in signatures.items():
        number, known = ties.of(signature[0]), elements[at]
        local = tuple(members[number][index] for index in signature)
        same = local, None if known is None else at
        parts[number].setdefault(same, _Part([], known)).elements.append(at)
    for number, group in members.items():
        yield _Course([chains[index] for index in group], parts[number])


def lengths(
    elements: Mapping[str, Known | None],
    chains: Sequence[Chain],
    usual: Callable[[Mapping[str, float], Sequence[tuple[Fraction, Chain]]], float],
) -> dict[str, float]:
    """Find the length of every element.

    A known length says how far apart two points of a course are, so all of
    them are met together, exactly. A lower rank comes before a higher one, and
    a chain before what it leads through. Lengths of one standing that contradict
    each other are left out. Those that contradict only what comes before them
    change in proportion.

    A chain without a length then takes that of the straight way, if this is
    longer than what is known in it. What still is open comes as near to the
    usual length as the chains allow. ``usual`` is asked for it only then, with
    the lengths found so far and those met of whole chains.
    """
    found = {
        at: float(known.length) for at, known in elements.items() if known is not None
    }
    courses = list(_courses(elements, chains))
    open_: list[tuple[_Course, list[int]]] = []
    for course in courses:
        course.measure()
        left = []
        for index, total in enumerate(course.settled()):
            part = course.parts[index]
            if total is None:
                left.append(index)
            for at in part.elements:
                if total is None:
                    found.pop(at, None)
                else:
                    found[at] = max(float(total / len(part.elements)), 0.0)
        if left:
            open_.append((course, left))
    if len(found) == len(elements):
        return found
    met = [item for course in courses for item in course.met]
    length = usual(found, [(item.length, item.chain) for item in met if item.chain])
    for course, left in open_:
        totals = course.even_out(length)
        for index in left:
            part = course.parts[index]
            found.update(
                (at, totals[index] / len(part.elements)) for at in part.elements
            )
    return {at: found.get(at, length) for at in elements}
