"""The answers of the packages against the count from the document."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Iterable
from fractions import Fraction
from itertools import combinations
from typing import Any

import netlab_model

import netlab
from netlab import _diff_answers
from netlab._failure_laws import element, failure_spread, law_difference, read_law
from netlab.views import summary_view

from .reference import Network, Object, Pick, State

CLOCKS = "may shift random failure weights"
CHANCES = "probability weights changed"


class Mismatch(Exception):
    """A check that failed. Shrinking keeps ``check`` the same."""

    def __init__(self, check: str, **facts: Any) -> None:
        super().__init__(check, facts)
        self.check, self.facts = check, facts


def _equal(check: str, found: Any, expected: Any, **where: Any) -> None:
    if found != expected:
        raise Mismatch(check, found=found, expected=expected, **where)


def _chances(items: Iterable[tuple[Any, Fraction]]) -> dict[Any, Fraction]:
    found: dict[Any, Fraction] = {}
    for key, chance in items:
        if chance:
            found[key] = found.get(key, Fraction(0)) + chance
    return found


class Answered:
    """One document: its answers, and what the reference counts from it."""

    def __init__(self, document: Object) -> None:
        self.document, self.network = document, Network(document)
        self.model = netlab_model.build_model(document)
        self.run = netlab.run(self.model, workers=1)
        summary = summary_view(self.run)
        # The comparison of folders reads this from each saved run.
        self.row = {
            "answers": _diff_answers.answers(self.run, summary, (), None),
            "versions": {},
        }
        # A saved summary keeps the law as JSON.
        self.law = json.loads(json.dumps(read_law(self.model, "cut")))
        self.outcomes = self.network.law("cut")
        self.expand = self.network.expands("cut")
        self.timed = document["questions"]["timed"]

    # Model

    def _state(self, cases: Any, case: int) -> State:
        model = self.model

        def names(kind: str) -> frozenset[str]:
            table = model.links if kind.endswith("links") else model.nodes
            return frozenset(table.address(getattr(cases, kind).targets_at(case)))

        def edges(rows: Any) -> frozenset[tuple[str, str]]:
            links, nodes = model.links.addresses, model.nodes.addresses
            return frozenset((links[link], nodes[sender]) for link, sender in rows)

        return State(
            names("nodes"),
            names("links"),
            edges(cases.edges[case]),
            names("drop_nodes"),
            names("drop_links"),
            edges(cases.drop_edges[case]),
        )

    def check_outcomes(self) -> None:
        """Model draws the same outcomes with the same chances."""
        cases = netlab_model.ask(self.model, "placed").studies[0].cases
        assert cases.chances is not None
        found = _chances(
            (self._state(cases, i), chance) for i, chance in enumerate(cases.chances)
        )
        expected = _chances(
            (self.network.state([(picks, self.expand)]), chance)
            for picks, chance in self.outcomes
        )
        _equal("outcomes", found, expected)

    # The reading of the law

    def check_spread(self) -> None:
        """The reading of shared fate says what one, two or more elements fail."""
        model, network = self.model, self.network
        pool = {
            element(model, kind, row): (kind, row)
            for kind in ("physical", "domains")
            for row in range(len(model.tables()[kind]))
        }
        chosen = [frozenset([name]) for name in pool]
        chosen += map(frozenset, combinations(sorted(pool), 2))
        chosen += [
            found
            for picks, _ in self.outcomes
            if (found := frozenset((p.kind, p.address) for p in picks)) <= pool.keys()
        ]
        for expand in {False, self.expand}:
            read = failure_spread(model, pool.values(), expand)
            for names in chosen:
                picks = [Pick("cut", *name) for name in names]
                picked = network._picked(picks, expand)
                fallen = network.fallen_physical(n for k, n in picked if k in _PHYSICAL)
                where = {"picked": sorted(names), "expand": expand}
                _equal("spread", _joint(read, names), fallen, **where)

    # The solvers

    def check_losses(self) -> None:
        """The loss of every case and of every time run is what the lines leave."""
        expected = _chances(
            (self.network.lost(self.network.state([(picks, self.expand)])), chance)
            for picks, chance in self.outcomes
        )
        found = _chances(
            (_rate(case.offered) - _rate(case.delivered), Fraction(case.weight))
            for case in self.run["placed"].cases
        )
        _equal("placed loss", found, expected)

        outcome, initial = self.run["timed"], {frozenset[Any](): frozenset[Pick]()}
        if outcome.status != "answered":
            raise Mismatch("timed answer", reason=str(outcome.reason))
        if "failures" in self.timed:
            initial |= {
                frozenset(pick.cause for pick in picks): picks
                for picks, _ in self.outcomes
            }
        sets = {name for causes in initial for name, _ in causes}
        for run in outcome.time_studies[0].runs:
            causes = frozenset(
                _cause(cause) for cause in run.causes if cause["failure"] in sets
            )
            if not run.weight:
                continue
            if causes not in initial:
                raise Mismatch("timed cause", causes=causes)
            expected_loss = self.network.lost_in_time(self.timed, initial[causes])
            found_loss = None if run.lost is None else run.lost.amount
            _equal("timed loss", found_loss, expected_loss, causes=causes)

    # Comparison

    def known(self) -> set[tuple[str, str]]:
        kinds = ("nodes", "links", "physical", "domains")
        return {(kind, name) for kind in kinds for name in getattr(self.network, kind)}

    def causes(self, known: set[tuple[str, str]]) -> Object:
        """The joint causes on elements that both networks have, with their chances."""
        found: Object = {}
        for picks, chance in self.outcomes:
            if chance and all((p.kind, p.address) in known for p in picks):
                key = frozenset(pick.cause for pick in picks)
                found[key] = picks, chance
        return found

    def asked(self, timed: bool) -> Object:
        return self.document["questions"]["timed" if timed else "placed"]

    def effect(self, picks: Iterable[Pick], timed: bool, known: Any) -> Any:
        """What fails, and in time when. Moments that change nothing are not told."""
        if not timed:
            return _seen(self.network.state([(picks, self.expand)]), known)
        found: list[Any] = []
        for start, _, state in self.network.timeline(self.timed, picks, known):
            seen = _seen(state, known)
            if not found or found[-1][1] != seen:
                found.append((start, seen))
        return tuple(found)


_PHYSICAL = ("physical",)


def _rate(amounts: Any) -> Fraction:
    return sum((rate.amount for rate in amounts.values()), Fraction(0))


def _cause(cause: Any) -> tuple[str, str]:
    where = dict(cause["element"])
    sender = where.pop("from", None)
    (name,) = where.values()
    return cause["failure"], name if sender is None else f"{name} from {sender}"


def _joint(read: Object, names: Iterable[tuple[str, str]]) -> set[str]:
    """What the entries of the elements fail together, by the two rules they state."""
    entries = [read[name] for name in names]
    fallen = frozenset().union(*(entry["fallen"] for entry in entries))
    holders = {key: part for entry in entries for key, part in entry["holders"].items()}
    while ready := [
        key
        for key, part in holders.items()
        if key not in fallen and part["carriers"] <= fallen
    ]:
        fallen = fallen.union(*(holders[key]["fallen"] for key in ready))
    return {name for _, name in fallen}


def _seen(state: State, known: set[tuple[str, str]]) -> tuple[Any, ...]:
    """The part of a state on equipment that both networks have."""
    lines = {name for kind, name in known if kind == "links"}
    return (
        state.nodes,
        state.links & lines,
        frozenset(edge for edge in state.edges if edge[0] in lines),
        state.drop_nodes,
        state.drop_links & lines,
        frozenset(edge for edge in state.drop_edges if edge[0] in lines),
    )


def _apart(before: Answered, after: Answered, timed: bool) -> bool:
    """Whether one cause fails different shared equipment in the two networks."""
    known = before.known() & after.known()
    asked = [("failures" in x.asked(timed)) for x in (before, after)]
    if asked[0] != asked[1]:
        return True
    old, new = before.causes(known), after.causes(known)
    if not asked[0]:
        old = new = {frozenset(): (frozenset(), Fraction(1))}
    return any(
        before.effect(old[key][0], timed, known)
        != after.effect(new[key][0], timed, known)
        for key in old.keys() & new.keys()
    )


def _reweighed(before: Answered, after: Answered) -> bool:
    """Whether a joint cause has another chance."""
    known = before.known() & after.known()
    old, new = before.causes(known), after.causes(known)
    return {k: v[1] for k, v in old.items()} != {k: v[1] for k, v in new.items()}


def _shifted(before: Answered, after: Answered, timed: bool) -> bool:
    """Whether an answer sees other chances.

    Causes that do the same as each other, in both networks, are one case of an
    answer, so chances that move between them change nothing.
    """
    known = before.known() & after.known()
    old, new = before.causes(known), after.causes(known)
    moved: Counter[Any] = Counter()
    for key in old.keys() | new.keys():
        was, now = old.get(key), new.get(key)
        seen = (
            before.effect((was or now)[0], timed, before.known()),
            after.effect((now or was)[0], timed, after.known()),
        )
        moved[seen] += (now[1] if now else 0) - (was[1] if was else 0)
    return any(moved.values())


def check_pair(before: Answered, after: Answered) -> list[str]:
    """No comparison takes two different failures for one. Return what is compared."""
    compared = []
    apart, reweighed = _apart(before, after, False), _reweighed(before, after)
    if law_difference(before.law, after.law) is None:
        compared.append("price")
        if apart or reweighed:
            raise Mismatch("price", apart=apart, reweighed=reweighed)
    for answer in _diff_answers.compare_answers(before.row, after.row):
        if answer["reason"] is not None:
            continue
        name, warnings = answer["question"], " ".join(answer["warnings"])
        compared.append(name)
        timed = name == "timed"
        if timed and CLOCKS in warnings:
            continue
        if _apart(before, after, True) if timed else apart:
            raise Mismatch(f"{name} diff")
        law = "failures" in before.asked(timed)
        drawn = timed and "iterations" in before.timed
        silent = reweighed and CHANCES not in warnings
        if law and silent and not drawn and _shifted(before, after, timed):
            raise Mismatch(f"{name} chances", warnings=answer["warnings"])
    return compared


def check_rewriting(before: Answered, after: Answered) -> None:
    """The same network in other words is compared, and nothing differs."""
    _equal("rewritten law", law_difference(before.law, after.law), None)
    for answer in _diff_answers.compare_answers(before.row, after.row):
        _equal("rewritten reason", answer["reason"], None, question=answer["question"])
        for name, metric in answer["metrics"].items():
            _equal("rewritten value", metric["after"], metric["before"], metric=name)


def check_failures(case: Object) -> Object:
    """All checks of one case. Shrinking removes documents from it."""
    document = Answered(case["document"])
    document.check_outcomes()
    document.check_spread()
    document.check_losses()
    compared: list[str] = []
    if "edited" in case:
        edited = Answered(case["edited"])
        edited.check_losses()
        compared = check_pair(document, edited)
    if "rewritten" in case:
        check_rewriting(document, Answered(case["rewritten"]))
    return {"compared": compared, "outcomes": len(document.outcomes)}


CHECKS: dict[str, Callable[[Object], Object]] = {"failures": check_failures}
