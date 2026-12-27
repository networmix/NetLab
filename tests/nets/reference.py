"""What fails and what is lost, counted from the written document.

This is a second reading of docs/language.md of NetLab-Model, for the small documents
of ``networks``. It imports nothing from the packages under test. It knows only the
forms that the generator writes and stops on any other with ``Unread``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from copy import deepcopy
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import combinations, permutations, product
from math import prod
from typing import Any, TypeVar

Object = dict[str, Any]
T = TypeVar("T")
Element = tuple[str, str]
KINDS = ("nodes", "links", "physical", "domains")


class Unread(ValueError):
    """The document has a form that this reading does not know."""


@dataclass(frozen=True, order=True)
class Pick:
    """One element that a set fails. ``sender`` limits a line to one direction."""

    name: str
    kind: str
    address: str
    effect: str = "down"
    sender: str | None = None

    @property
    def cause(self) -> tuple[str, str]:
        """The set and the element, as answers name them."""
        suffix = "" if self.sender is None else f" from {self.sender}"
        return self.name, self.address + suffix


Outcome = tuple[frozenset[Pick], Fraction]


@dataclass(frozen=True)
class State:
    """The elements that are down, and those that are up and discard traffic."""

    nodes: frozenset[str] = frozenset()
    links: frozenset[str] = frozenset()
    edges: frozenset[tuple[str, str]] = frozenset()
    drop_nodes: frozenset[str] = frozenset()
    drop_links: frozenset[str] = frozenset()
    drop_edges: frozenset[tuple[str, str]] = frozenset()


@dataclass
class _Fallen:
    physical: set[str] = field(default_factory=set)
    nodes: set[str] = field(default_factory=set)
    links: set[str] = field(default_factory=set)
    edges: set[tuple[str, str]] = field(default_factory=set)


def _known(record: Object, *names: str) -> Object:
    if extra := record.keys() - set(names):
        raise Unread(f"unknown fields {sorted(extra)}")
    return record


def _names(value: Any) -> list[str]:
    return [value] if isinstance(value, str) else list(value)


def _number(value: Any) -> Fraction:
    return Fraction(str(value))


def read(kind: Callable[[Object], T], document: Object) -> T:
    """Count from a document, or refuse one that lost a part while it was made small."""
    try:
        return kind(document)
    except Unread:
        raise
    except (KeyError, TypeError, AttributeError, ValueError) as error:
        raise Unread(f"a part is missing: {error!r}") from error


_STILL = {"detection_time": 0, "fib_update_time": 0}
_STILL |= {"local_repair": False, "switchover": False}
_NET = {
    "nodes": "**",
    "spf_delay": 0,
    "forwarding": {"routing": "shortest_paths", "admission": "none"},
}
_ASKED = {"type": "placement", "failures": "cut", "demands": "**"}


def _assumed(document: Object) -> None:
    """Refuse a document without the facts that the count takes for granted.

    Another unit rounds other shares, and a router with delays loses traffic for longer,
    so a document that lost one of these while it was made small shows nothing.
    """
    timed = document["questions"]["timed"]
    ((_, demand),) = document["demands"].items()
    facts = [
        document["units"] == {"rate": "Gb/s", "resolution": 1, "time": "s"},
        document["domains"]["net"] == _NET,
        document["questions"]["placed"] == _ASKED,
        (timed["type"], timed["demands"]) == ("loss_over_time", "**"),
        timed.get("failures", "cut") == "cut",
        demand == {"source": "a", "destination": "b", "rate": demand["rate"]},
        *(_STILL.items() <= x.items() for x in document["network"]["nodes"].values()),
    ]
    if not all(facts):
        raise Unread("another unit, question, demand or clock")


class Network:
    def __init__(self, document: Object) -> None:
        self.document = document = deepcopy(document)
        _assumed(document)
        network = _known(document["network"], "nodes", "links")
        self.nodes: Object = network["nodes"]
        self.links: Object = {}
        for name, link in network["links"].items():
            self.links[name] = _known(
                link,
                *("ends", "capacity", "metric", "via", "attrs.risk"),
                *("time_to_failure", "time_to_repair"),
            )
        self.physical: dict[str, Object] = {}
        self.children: dict[str, list[str]] = {}
        self._hold(document.get("physical", {}), "")
        self.domains: dict[str, Object] = {}
        self._group(document["domains"], "")
        for rule in document.get("rules", ()):
            _known(rule, "nodes", "links", "physical", "set")
            (kind,) = rule.keys() - {"set"}
            for name in self.select(kind, rule[kind]):
                record = self.element(kind, name)
                for key, value in rule["set"].items():
                    record.setdefault(key, value)

    def _hold(self, held: Object, parent: str) -> None:
        for name, record in held.items():
            address = parent + name
            fields = ("ends", "segments", "physical", "attrs.risk")
            _known(record, *fields, "time_to_failure", "time_to_repair")
            self.physical[address] = {k: v for k, v in record.items() if k != fields[2]}
            if "ends" in record:
                # A name inside a holder is written from the root.
                if parent and any(end[0] != "/" for end in record["ends"]):
                    raise Unread(f"relative ends of {address}")
                ends = [end.removeprefix("/") for end in record["ends"]]
                self.physical[address]["ends"] = ends
            inner = record.get("physical", {})
            self.children[address] = [f"{address}/{name}" for name in inner]
            self._hold(inner, address + "/")

    def _group(self, held: Object, parent: str) -> None:
        for name, record in held.items():
            _known(record, *KINDS, "failure", "forwarding", "spf_delay")
            self.domains[parent + name] = record
            if isinstance(inner := record.get("domains", {}), dict):
                self._group(inner, f"{parent}{name}/")

    def element(self, kind: str, address: str) -> Object:
        found = getattr(self, kind).get(address)
        if found is None:
            raise Unread(f"no {kind} {address}")
        return found

    def select(self, kind: str, selection: Any, match: Object | None = None) -> Any:
        """The addresses of a list, or of ``**`` for lines and nodes."""
        names = _names(selection)
        if selection == "**" and kind in ("nodes", "links"):
            names = getattr(self, kind)
        found = [
            name
            for name in sorted(set(names))
            if all(
                self.element(kind, name).get(key) == value
                for key, value in (match or {}).items()
            )
        ]
        if not found:
            raise Unread(f"{selection} selects nothing")
        return found

    # Consequences

    def _members(self, name: str) -> list[Element]:
        """The direct members of a domain. One that it holds or names is among them."""
        record = self.domains[name]
        inner = record.get("domains", {})
        if isinstance(inner, dict):
            held = [f"{name}/{item}" for item in inner]
        else:
            held = self.select("domains", inner)
        return [("domains", item) for item in held] + [
            (kind, item)
            for kind in ("nodes", "links", "physical")
            if kind in record
            for item in self.select(kind, record[kind])
        ]

    def _contained(self, name: str) -> Iterator[Element]:
        """Its members, those of the domains among them, and what they all hold."""
        for kind, item in self._members(name):
            yield kind, item
            if kind == "domains":
                yield from self._contained(item)
            elif kind == "physical":
                inside = item + "/"
                yield from ((kind, x) for x in self.physical if x.startswith(inside))

    def _picked(self, picks: Iterable[Pick], expand: bool) -> set[Element]:
        """The picked elements and their groups, before shared fate adds to them.

        A group fails when a direct member does, and always with all that it contains.
        """
        found: set[Element] = set()
        for pick in picks:
            found.add((pick.kind, pick.address))
            if pick.kind == "domains":
                found.update(self._contained(pick.address))
        groups = {
            name: self._members(name)
            for name, record in self.domains.items()
            if "failure" in record
        }
        while expand:
            size = len(found)
            for name, members in groups.items():
                if not found.isdisjoint(members):
                    found |= {("domains", name), *self._contained(name)}
            if len(found) == size:
                break
        return found

    def fallen_physical(self, picked: Iterable[str]) -> set[str]:
        """All physical elements that fail with these, by the rules of shared fate."""
        found = set(picked)
        while True:
            size = len(found)
            for name, record in self.physical.items():
                holder = name.rpartition("/")[0]
                carriers = [c for c in self.children[name] if self._joins(c)]
                if (
                    holder in found
                    or found.intersection(record.get("ends", ()))
                    or found.intersection(record.get("segments", ()))
                    or (self._joins(name) and carriers and found.issuperset(carriers))
                ):
                    found.add(name)
            if len(found) == size:
                return found

    def _joins(self, name: str) -> bool:
        """Whether an element is a carrier: ends are its own, its chain's or its holder's."""
        record, holder = self.physical[name], name.rpartition("/")[0]
        if "ends" in record or "segments" in record:
            return True
        return bool(holder) and self._joins(holder)

    def _fall(self, groups: Iterable[tuple[Iterable[Pick], bool]]) -> _Fallen:
        found, picked = _Fallen(), set[Element]()
        for picks, expand in groups:
            whole = [pick for pick in picks if pick.sender is None]
            picked |= self._picked(whole, expand)
            found.edges |= {
                (pick.address, pick.sender) for pick in picks if pick.sender is not None
            }
        found.physical = self.fallen_physical(
            name for kind, name in picked if kind == "physical"
        )
        found.nodes = {name for kind, name in picked if kind == "nodes"}
        found.links = {name for kind, name in picked if kind == "links"}
        for name, node in self.nodes.items():
            place = node.get("location")
            while place:
                if place in found.physical:
                    found.nodes.add(name)
                place = place.rpartition("/")[0]
        for name, link in self.links.items():
            if link.get("via") in found.physical:
                found.links.add(name)
        return found

    def _touching(self, nodes: Iterable[str]) -> set[str]:
        found = set(nodes)
        return {name for name, link in self.links.items() if found & set(link["ends"])}

    def state(self, groups: Iterable[tuple[Iterable[Pick], bool]]) -> State:
        """Resolve causes that act together. Down wins over drop on one element."""
        groups = [(list(picks), expand) for picks, expand in groups]

        def fall(effect: str) -> _Fallen:
            return self._fall(
                ([pick for pick in picks if pick.effect == effect], expand)
                for picks, expand in groups
            )

        down, drop = fall("down"), fall("drop")
        links = down.links | self._touching(down.nodes)
        drop_links = drop.links - links
        edges = {edge for edge in down.edges if edge[0] not in links}
        return State(
            frozenset(down.nodes),
            frozenset(links),
            frozenset(edges),
            frozenset(drop.nodes - down.nodes),
            frozenset(drop_links),
            frozenset(
                edge
                for edge in drop.edges - edges
                if edge[0] not in links and edge[0] not in drop_links
            ),
        )

    # The law

    def _set(self, name: str, record: Object, effect: str) -> list[Outcome]:
        """Every outcome of one failure set with its exact chance."""
        fields = ("match", "from", "any", "probability", "weight_by", "effect")
        _known(record, *KINDS, *fields)
        ((kind, selection),) = [(k, record[k]) for k in KINDS if k in record]
        pool = [
            Pick(name, kind, item, record.get("effect", effect), record.get("from"))
            for item in self.select(kind, selection, record.get("match", {}))
        ]
        if "probability" in record:
            chance = _number(record["probability"])
            found = []
            for failed in product((False, True), repeat=len(pool)):
                picks = frozenset(p for p, f in zip(pool, failed, strict=True) if f)
                found.append((picks, prod(chance if f else 1 - chance for f in failed)))
            return [(picks, Fraction(each)) for picks, each in found if each]
        count = record.get("any", "all" if len(pool) == 1 else None)
        if count is None:
            raise Unread(f"{name} has no pick")
        if count == "all":
            return [(frozenset(pool), Fraction(1))]
        if "weight_by" not in record:
            chosen = list(combinations(pool, count))
            return [(frozenset(picks), Fraction(1, len(chosen))) for picks in chosen]
        weights = {
            pick: _number(self.element(kind, pick.address)[record["weight_by"]])
            for pick in pool
        }
        if sum(map(bool, weights.values())) < count:
            raise Unread(f"{name} has too few weights")
        chances: dict[frozenset[Pick], Fraction] = {}
        for order in permutations([pick for pick in pool if weights[pick]], count):
            left, chance = sum(weights.values()), Fraction(1)
            for pick in order:
                chance *= weights[pick] / left
                left -= weights[pick]
            chances[frozenset(order)] = chances.get(frozenset(order), 0) + chance
        return list(chances.items())

    def law(self, name: str) -> list[Outcome]:
        """The outcomes of a set or a policy. Its sets fail together in a mode."""
        record = self.document["failures"][name]
        if "modes" not in record:
            return self._set(name, record, "down")
        _known(record, "modes", "expand_groups")
        total = sum(_number(mode["weight"]) for mode in record["modes"])
        found: dict[frozenset[Pick], Fraction] = {}
        for i, mode in enumerate(record["modes"]):
            _known(mode, "weight", "failures", "effect")
            if not mode["weight"]:
                continue
            sets = []
            for j, item in enumerate(mode["failures"]):
                label = f"{name}/modes/[{i}]/failures/[{j}]"
                if isinstance(item, str):
                    label, item = item, self.document["failures"][item]
                sets.append(self._set(label, item, mode.get("effect", "down")))
            for chosen in product(*sets):
                picks = frozenset().union(*(picks for picks, _ in chosen))
                chance = _number(mode["weight"]) / total
                chance *= prod(each for _, each in chosen)
                found[picks] = found.get(picks, Fraction(0)) + chance
        return list(found.items())

    def expands(self, name: str) -> bool:
        return self.document["failures"][name].get("expand_groups", False)

    # Traffic from a to b: the direct lines, or the one path over m when all are gone.

    def rate(self) -> Fraction:
        ((_, demand),) = self.document["demands"].items()
        return _number(demand["rate"])

    def lost(self, state: State) -> Fraction:
        """The lost rate of the demand. Equal lines share it equally, in whole units."""
        rate = self.rate()

        def usable(name: str, sender: str) -> bool:
            return name not in state.links and (name, sender) not in state.edges

        def passes(name: str, sender: str) -> bool:
            dropped = name in state.drop_links or (name, sender) in state.drop_edges
            return not dropped

        def ends(link: Object) -> set[str]:
            return set(link["ends"])

        direct = [
            name
            for name, link in self.links.items()
            if ends(link) == {"a", "b"} and usable(name, "a")
        ]
        capacity = {n: _number(link["capacity"]) for n, link in self.links.items()}
        if {"a", "b"} & (state.nodes | state.drop_nodes):
            raise Unread("a failed end of the demand")
        if direct:
            if any(self.links[name].get("metric", 1) != 1 for name in direct):
                raise Unread("direct lines that are not equal")
            share = rate / len(direct)
            if share.denominator != 1:
                raise Unread("a share that is rounded")
            passed = [min(share, capacity[n]) for n in direct if passes(n, "a")]
            return rate - sum(passed, Fraction(0))
        first = [n for n, link in self.links.items() if ends(link) == {"a", "m"}]
        second = [n for n, link in self.links.items() if ends(link) == {"m", "b"}]
        if len(first) > 1 or len(second) > 1:
            raise Unread("several lines on the other path")
        if not first or not second:
            return rate
        hops = [(first[0], "a"), (second[0], "m")]
        if not all(usable(*hop) for hop in hops) or "m" in state.drop_nodes:
            return rate
        if not all(passes(*hop) for hop in hops):
            return rate
        return rate - min(rate, *(capacity[name] for name, _ in hops))

    # Time

    def outages(self, question: Object) -> list[tuple[Fraction, Fraction, list[Pick]]]:
        found = []
        for row in question.get("outages", ()):
            _known(row, "failures", "start", "end")
            ((picks, _),) = self.law(row["failures"])
            end = _number(row.get("end", question["horizon"]))
            found.append((_number(row["start"]), end, sorted(picks)))
        return found

    def processes(self, question: Object) -> list[tuple[Fraction, Fraction, Pick]]:
        """Each fault of the elements that fail and are repaired by a constant clock."""
        horizon, found = _number(question["horizon"]), []
        drawn = _known(question.get("random_failures", {}), *KINDS[:3], "match")
        for kind in drawn.keys() - {"match"}:
            for name in self.select(kind, drawn[kind], drawn.get("match", {})):
                record = self.element(kind, name)
                up, down = (
                    _constant(record[field])
                    for field in ("time_to_failure", "time_to_repair")
                )
                start = up
                while start < horizon:
                    if down:
                        pick = Pick("random", kind, name)
                        found.append((start, start + down, pick))
                    start += down + up
        return found

    def timeline(
        self, question: Object, initial: Iterable[Pick], known: Any = None
    ) -> list[tuple[Fraction, Fraction, State]]:
        """The states of one run. ``known`` keeps only the causes on these elements."""

        def keep(picks: Iterable[Pick]) -> list[Pick]:
            return [p for p in picks if known is None or (p.kind, p.address) in known]

        held = keep(initial), self._expands_initial(question)
        return [
            (start, end, self.state([held, *((keep(p), False) for p in active)]))
            for start, end, active in self._active(question)
        ]

    def _active(
        self, question: Object
    ) -> list[tuple[Fraction, Fraction, list[Iterable[Pick]]]]:
        """What the outages and the random failures hold down, step by step."""
        horizon = _number(question["horizon"])
        spans = [(s, e, list(picks)) for s, e, picks in self.outages(question)]
        spans += [(s, e, [pick]) for s, e, pick in self.processes(question)]
        moments = {Fraction(0), horizon}
        moments |= {t for s, e, _ in spans for t in (s, e) if t < horizon}
        cuts = sorted(moments)
        return [
            (start, end, [picks for s, e, picks in spans if s <= start < e])
            for start, end in zip(cuts, cuts[1:], strict=False)
        ]

    def one_failure(self, question: Object) -> bool:
        """Whether a run without random failures has the same causes all the time."""
        steps = {
            frozenset(pick for picks in active for pick in picks)
            for _, _, active in self._active(question)
        }
        return len(steps) == 1

    def _expands_initial(self, question: Object) -> bool:
        return "failures" in question and self.expands(question["failures"])

    def lost_in_time(self, question: Object, initial: Iterable[Pick]) -> Fraction:
        return sum(
            (
                self.lost(state) * (end - start)
                for start, end, state in self.timeline(question, initial)
            ),
            Fraction(0),
        )


def _constant(value: Object) -> Fraction:
    if value.get("distribution") != "constant":
        raise Unread("a random clock")
    return _number(value["mean"])
