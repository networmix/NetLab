"""The answers of the packages against the count from the document."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from fractions import Fraction
from itertools import combinations
from typing import Any

import netlab_model

import netlab
from netlab import _diff_answers
from netlab._failure_laws import element, failure_spread, law_difference, read_law
from netlab.views import summary_view

from .reference import KINDS, Network, Object, Pick, State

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


def _named(picks: Iterable[Pick]) -> frozenset[tuple[str, str, str]]:
    return frozenset((*pick.cause, pick.effect) for pick in picks)


def _causes(causes: Iterable[Any]) -> frozenset[tuple[str, str, str]]:
    return frozenset((*_cause(cause), cause["effect"]) for cause in causes)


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
        # The mean loss of each question, once it is checked.
        self.means: dict[str, Fraction] = {}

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

    def check_cases(self) -> None:
        """Each joint cause has its chance, fails what it should and loses that much."""
        cases = netlab_model.ask(self.model, "placed").studies[0].cases
        found: Object = {}
        for case in self.run["placed"].cases:
            state = self._state(cases, case.index)
            lost = _rate(case.offered) - _rate(case.delivered)
            _equal("rate", _rate(case.offered), self.network.rate())
            causes = [(_causes(each), weight) for each, weight in case.cause_weights]
            _equal("case weight", sum(w for _, w in causes), case.weight)
            if not case.causes:
                _equal("healthy", (state, lost), (State(), self.network.lost(State())))
            for each, weight in causes:
                if weight:
                    _equal("one case of a cause", each in found, False, causes=each)
                    found[each] = weight, state, lost
        expected = {}
        for picks, chance in self.outcomes:
            if chance:
                state = self.network.state([(picks, self.expand)])
                expected[_named(picks)] = chance, state, self.network.lost(state)
        for i, name in enumerate(("chances", "outcomes", "placed loss")):
            _equal(name, *({k: v[i] for k, v in x.items()} for x in (found, expected)))
        self.means["placed"] = sum(
            (chance * lost for chance, _, lost in expected.values()), Fraction(0)
        )

    # The reading of the law

    def check_spread(self) -> None:
        """The reading of shared fate says what one, two or more elements fail."""
        model, network = self.model, self.network
        rows, names = {}, {}
        for kind in KINDS:
            table = model.tables()[kind]
            for row in range(len(table)):
                rows[kind, table.addresses[row]] = kind, row
                names[kind, table.addresses[row]] = element(model, kind, row)
        # A line or a node that no domain names fails alone.
        members = {item for name in network.domains for item in network._members(name)}
        pool = sorted(
            x for x in rows if x[0] in ("physical", "domains") or x in members
        )
        chosen = [(name,) for name in rows]
        chosen += combinations(pool, 2)
        for held in network.children.values():
            chosen += combinations([("physical", name) for name in held], 3)
        chosen += [tuple((p.kind, p.address) for p in x) for x, _ in self.outcomes]
        for expand in (False, True):
            read = failure_spread(model, rows.values(), expand)
            for some in chosen:
                where = {"picked": sorted(some), "expand": expand}
                picked = network._picked([Pick("cut", *name) for name in some], expand)
                fallen = network.fallen_physical(
                    n for k, n in picked if k == "physical"
                )
                _equal(
                    "spread", _joint(read, [names[x] for x in some]), fallen, **where
                )
                group = {names[item] for item in picked if item[0] != "domains"}
                found = frozenset().union(*(read[names[x]]["group"] for x in some))
                _equal("group", found, group, **where)

    # Time

    def check_runs(self) -> None:
        """Each run in time has its weight and loses what its states lose."""
        outcome, chances = self.run["timed"], {frozenset[Any](): Fraction(1)}
        initial: Object = {frozenset(): frozenset()}
        if outcome.status != "answered":
            raise Mismatch("timed answer", reason=str(outcome.reason))
        if "failures" in self.timed:
            asked = [(picks, chance) for picks, chance in self.outcomes if chance]
            chances = {_named(picks): chance for picks, chance in asked}
            initial |= {_named(picks): picks for picks, _ in asked}
        sets = {name for causes in initial for name, *_ in causes}
        (study,) = outcome.time_studies
        weights: Counter[Any] = Counter()
        losses = []
        for run in study.runs:
            causes = _causes(x for x in run.causes if x["failure"] in sets)
            if causes not in initial:
                raise Mismatch("timed cause", causes=causes)
            # The control run draws nothing: it has the outages alone.
            question = {**self.timed}
            if run.control:
                _equal("control", (run.weight, causes), (0, frozenset()))
                question.pop("random_failures", None)
            expected = self.network.lost_in_time(question, initial[causes])
            found = None if run.lost is None else run.lost.amount
            _equal("timed loss", found, expected, causes=causes)
            if run.weight:
                weights[causes] += run.weight
                losses.append((run.weight, expected))
        draws = self.timed.get("iterations")
        _equal("draws", study.iterations, draws)
        if draws is None:
            _equal("timed weights", dict(weights), chances)
        else:
            _equal("drawn causes", weights.keys() - chances.keys(), set())
            _equal("timed weights", sum(weights.values()), draws)
        total = sum(weight for weight, _ in losses)
        mean = sum((weight * lost for weight, lost in losses), Fraction(0)) / total
        _equal("mean timed loss", study.weighted_loss.amount, mean)
        _equal("worst", study.worst_loss.amount, max(lost for _, lost in losses))
        self.means["timed"] = mean

    def check(self) -> None:
        self.check_cases()
        self.check_runs()

    # Comparison

    def known(self) -> set[tuple[str, str]]:
        return {(kind, name) for kind in KINDS for name in getattr(self.network, kind)}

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

    def studies(self) -> set[tuple[str, str]]:
        """Each question with the failures that it asks about."""
        questions = self.document["questions"].items()
        return {(name, str(asked.get("failures"))) for name, asked in questions}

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


def _amount(value: Object | None) -> Fraction | None:
    return None if value is None else Fraction(value["exact"])


def _readings(value: Any) -> Iterator[Object]:
    """Every pair of values that a comparison shows, wherever it stands."""
    if isinstance(value, dict) and value.keys() >= {"before", "after", "delta"}:
        yield value
    elif isinstance(value, (dict, list)):
        for item in value.values() if isinstance(value, dict) else value:
            yield from _readings(item)


def _compared(before: Answered, after: Answered) -> Iterator[Object]:
    """The answers side by side. A refused pair has no difference in any reading."""
    answers = _diff_answers.compare_answers(before.row, after.row)
    studies = [x.studies() for x in (before, after)]
    rows = sorted((x["question"], str(x["study"])) for x in answers)
    _equal("compared questions", rows, sorted(studies[0] | studies[1]))
    for answer in answers:
        name, reason = answer["question"], answer["reason"]
        where = {"question": name, "reason": reason}
        there = [(name, str(answer["study"])) in each for each in studies]
        if not all(there):
            _equal("a study of one side is compared", reason is None, False, **where)
        parts = [answer[part] for part in ("metrics", "cases", "lost_by_demand")]
        for item in _readings(parts):
            old, new, delta = (_amount(item[x]) for x in ("before", "after", "delta"))
            if reason is not None or old is None or new is None:
                _equal("difference without a comparison", delta, None, **where)
            elif item["reason"] is None:
                _equal("difference", delta, new - old, **where)
        mean = answer["metrics"]["mean.lost" if name == "placed" else "mean.loss"]
        found = [_amount(mean[x]) for x in ("before", "after")]
        means = [x.means[name] for x in (before, after)]
        expected = [m if own else None for m, own in zip(means, there, strict=True)]
        _equal("mean", found, expected, **where)
        yield answer


def check_pair(before: Answered, after: Answered) -> list[str]:
    """No comparison takes two different failures for one. Return what is compared."""
    compared = []
    apart, reweighed = _apart(before, after, False), _reweighed(before, after)
    if law_difference(before.law, after.law) is None:
        compared.append("price")
        if apart or reweighed:
            raise Mismatch("price", apart=apart, reweighed=reweighed)
    for answer in _compared(before, after):
        if answer["reason"] is not None:
            continue
        name, warnings = answer["question"], " ".join(answer["warnings"])
        compared.append(name)
        timed = name == "timed"
        if timed and CLOCKS in warnings:
            continue
        if _apart(before, after, True) if timed else apart:
            raise Mismatch("different failures", question=name)
        law = "failures" in before.asked(timed)
        drawn = timed and "iterations" in before.timed
        silent = reweighed and CHANCES not in warnings
        if law and silent and not drawn and _shifted(before, after, timed):
            raise Mismatch("other chances", question=name, warnings=answer["warnings"])
    return compared


def check_rewriting(before: Answered, after: Answered) -> None:
    """The same network in other words is compared, and nothing differs."""
    _equal("rewritten law", law_difference(before.law, after.law), None)
    for answer in _compared(before, after):
        where = {"question": answer["question"], "reason": answer["reason"]}
        _equal("rewritten reason", answer["reason"], None, **where)
        for name, metric in answer["metrics"].items():
            _equal("rewritten value", metric["after"], metric["before"], metric=name)


def check_failures(case: Object) -> Object:
    """All checks of one case. Shrinking removes documents from it."""
    document = Answered(case["document"])
    document.check()
    document.check_spread()
    compared: list[str] = []
    if "edited" in case:
        edited = Answered(case["edited"])
        edited.check()
        compared = check_pair(document, edited)
    if "rewritten" in case:
        other = Answered(case["rewritten"])
        other.check()
        check_rewriting(document, other)
    return {"compared": compared, "outcomes": len(document.outcomes)}


CHECKS: dict[str, Callable[[Object], Object]] = {"failures": check_failures}
