"""The answers of the packages against the count from the document."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Iterator
from fractions import Fraction
from itertools import combinations
from typing import Any

import netlab_model

import netlab
from netlab import _diff_answers
from netlab._failure_laws import element, failure_spread, law_difference, read_law
from netlab.views import summary_view

from .reference import KINDS, Network, Object, Pick, State, read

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
        self.document, self.network = document, read(Network, document)
        self.model = netlab_model.build_model(document)
        # A saved run keeps the same of its runs over time.
        kept = netlab.TimeSelection(delivery=True, recovery=True)
        self.run = netlab.run(self.model, workers=1, time_outputs=kept)
        # Both questions have to be valid before either answer says anything.
        for name in ("placed", "timed"):
            if (outcome := self.run[name]).status != "answered":
                raise Mismatch("answer", question=name, error=str(outcome.reason))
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
        self._count()
        # What a comparison has to show of each question, once it is checked.
        self.means: dict[str, Fraction] = {}
        self.cases: Object = {}
        self.followed, self.repeated = set[Any](), set[Any]()

    def _count(self) -> None:
        """Count all that is expected first, so a document that cannot be counted is
        refused before one of its answers is called wrong."""
        network, timed = self.network, self.timed
        self.expected: Object = {}
        for picks, chance in self.outcomes:
            if chance:
                state = network.state([(picks, self.expand)])
                self.expected[_named(picks)] = chance, state, network.lost(state)
        # The control run draws nothing: it has the outages alone.
        control = {k: v for k, v in timed.items() if k != "random_failures"}
        initial: Object = {frozenset(): frozenset()}
        if "failures" in timed:
            initial |= {
                _named(picks): picks for picks, chance in self.outcomes if chance
            }
        self.lost_in_time = {
            causes: network.lost_in_time(timed, picks)
            for causes, picks in initial.items()
        }
        self.lost_in_control = network.lost_in_time(control, ())
        # Such a run is one failure from start to end.
        self.one_failure = {
            causes: network.one_failure(timed, picks)
            for causes, picks in initial.items()
        }
        self.out_at_start = _named(
            pick
            for start, _, picks in network.outages(timed)
            if not start
            for pick in picks
        )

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
        for i, case in enumerate(self.run["placed"].cases):
            _equal("case number", case.index, i)
            state = self._state(cases, case.index)
            _equal("answered state", _shown(case), state, causes=_causes(case.causes))
            lost = _rate(case.offered) - _rate(case.delivered)
            _equal("rate", _rate(case.offered), self.network.rate())
            causes = [(_causes(each), weight) for each, weight in case.cause_weights]
            _equal("case weight", sum(w for _, w in causes), case.weight)
            if case.weight:
                # What takes nothing down is the healthy network, whatever caused it.
                whole = state == State()
                self.cases[() if whole else _identity(case.causes)] = {
                    "weight": Fraction(case.weight),
                    "offered": _rate(case.offered),
                    "delivered": _rate(case.delivered),
                    "lost": lost,
                    "lost_share": lost / self.network.rate(),
                }
            if not case.causes:
                _equal("healthy", (state, lost), (State(), self.network.lost(State())))
            for each, weight in causes:
                if weight:
                    _equal("one case of a cause", each in found, False, causes=each)
                    found[each] = weight, state, lost
        expected = self.expected
        for i, name in enumerate(("chances", "outcomes", "placed loss")):
            _equal(name, *({k: v[i] for k, v in x.items()} for x in (found, expected)))
        self.means["placed"] = mean = sum(
            (chance * lost for chance, _, lost in expected.values()), Fraction(0)
        )
        # The readings that a comparison takes from these cases.
        rate, healthy = self.network.rate(), self.network.lost(State())
        readings = {
            "healthy.lost": healthy,
            "worst.lost": max(lost for _, _, lost in expected.values()),
            "mean.lost": mean,
            "mean.delivered": rate - mean,
        }
        if healthy < rate:
            readings["BAC"] = sum(
                chance * min(Fraction(1), (rate - lost) / (rate - healthy))
                for chance, _, lost in expected.values()
            )
        self._check_readings("placed", readings)

    def _check_readings(self, name: str, expected: Object) -> None:
        (row,) = (row for key, row in self.row["answers"].items() if key[0] == name)
        found = {key: _amount(row["metrics"].get(key)) for key in expected}
        _equal("reading", found, expected, question=name)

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

    def _failure_of(self, run: Any) -> frozenset[tuple[str, str, str]]:
        """What failed for the whole run. An outage from the start can name it too."""
        shown = _causes(run.causes)
        failed = {
            _cause({"failure": event["cause"]["failure"], "element": event["element"]})
            for event in run.events
            if event["kind"] == "failed"
            and not event["instant"].amount
            and event["cause"]["kind"] == "case"
        }
        fits = [
            causes
            for causes in self.lost_in_time
            if causes | self.out_at_start == shown
            and {(name, where) for name, where, _ in causes} == failed
        ]
        if len(fits) != 1:
            raise Mismatch("timed cause", causes=shown, failed=failed)
        return fits[0]

    def check_runs(self) -> None:
        """Each run in time has its weight and loses what its states lose."""
        outcome, chances = self.run["timed"], {frozenset[Any](): Fraction(1)}
        if "failures" in self.timed:
            chances = {causes: chance for causes, (chance, *_) in self.expected.items()}
        (study,) = outcome.time_studies
        weights: Counter[Any] = Counter()
        losses, numbers, alone = [], [], []
        draws, horizon = self.timed.get("iterations"), self.timed["horizon"]
        # The generated models have constant demand. Without a failure clock,
        # Model counts repeated draws of the same initial case in one run.
        separate = draws is not None and "random_failures" in self.timed
        for run in study.runs:
            causes = self._failure_of(run)
            expected = self.lost_in_time[causes]
            if run.control:
                _equal("control", (run.weight, causes), (0, frozenset()))
                expected = self.lost_in_control
            if self.one_failure[causes]:
                alone.append((_identity(run.causes), run.weight))
            found = None if run.lost is None else run.lost.amount
            _equal("timed loss", found, expected, causes=causes)
            _equal("whole run", (run.complete, run.horizon.amount), (True, horizon))
            if run.weight:
                weights[causes] += run.weight
                losses.append((run.weight, expected))
                numbers.append(run.occurrence if separate else run.index)
                if separate:
                    _equal("weight of a draw", run.weight, 1)
                elif draws is not None:
                    _equal("aggregated run", (run.occurrence, run.weight.denominator), (None, 1))
        _equal("draws", study.iterations, draws)
        _equal("one control run", sum(run.control for run in study.runs) <= 1, True)
        expected = range(draws) if separate else dict.fromkeys(numbers)
        _equal("numbers of runs", sorted(numbers), sorted(expected))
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
        # A comparison names a run by what fails, if nothing else happens in it.
        named = Counter(name for name, _ in alone)
        self.repeated = {name for name, count in named.items() if count > 1}
        self.followed = {name for name, weight in alone if weight} - self.repeated
        worst = max(lost for _, lost in losses)
        self._check_readings("timed", {"mean.loss": mean, "worst.loss": worst})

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


def _identity(causes: Iterable[Any]) -> tuple[tuple[str, str], ...]:
    """The causes of a case without the names of the sets that chose them.

    One element that two sets chose is there twice.
    """
    found = []
    for cause in causes:
        where = " ".join(f"{k} {v}" for k, v in sorted(cause["element"].items()))
        found.append((cause["effect"], where))
    return tuple(sorted(found))


def _shown(case: Any) -> State:
    """What a case of the answer says that it takes down and drops."""
    parts = []
    for held in (case.down, case.drop):
        parts.append(frozenset(held["nodes"]))
        parts.append(frozenset(row["link"] for row in held["links"]))
        parts.append(frozenset((row["link"], row["from"]) for row in held["edges"]))
    return State(*parts)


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
    if isinstance(value, dict) and value.keys() >= {"before", "after"}:
        _equal("parts of a reading", {"delta", "reason"} - value.keys(), set())
        yield value
    elif isinstance(value, (dict, list)):
        for item in value.values() if isinstance(value, dict) else value:
            yield from _readings(item)


def _compared(before: Answered, after: Answered) -> Iterator[Object]:
    """The answers side by side. A refused pair has no difference in any reading."""
    answers = _diff_answers.compare_answers(before.row, after.row)
    sides = [before, after]
    studies = [x.studies() for x in sides]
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
            if reason is not None or None in (old, new) or item["reason"] is not None:
                _equal("difference without a comparison", delta, None, **where)
            else:
                _equal("difference", delta, new - old, **where)
        mean = answer["metrics"]["mean.lost" if name == "placed" else "mean.loss"]
        found = [_amount(mean[x]) for x in ("before", "after")]
        means = [x.means[name] for x in (before, after)]
        expected = [m if own else None for m, own in zip(means, there, strict=True)]
        _equal("mean", found, expected, **where)
        _check_rows(
            answer, [x if own else None for x, own in zip(sides, there, strict=True)]
        )
        yield answer


_CASE_READINGS = ("weight", "offered", "delivered", "lost", "lost_share")


def _check_followed(cases: list[Object], sides: list[Answered | None]) -> None:
    """A comparison has each run over time that its failure names, on its own side."""
    repeated = set[Any]().union(*(x.repeated for x in sides if x))
    names = set[Any]().union(*(x.followed for x in sides if x)) - repeated
    expected = {
        name: [x.network.rate() if x and name in x.followed else None for x in sides]
        for name in names
    }
    # Even a complete run with no route changes has traffic offered at its end.
    found = {
        _identity(case["causes"]): [
            _amount(case["metrics"].get("end.offered", {}).get(side))
            for side in ("before", "after")
        ]
        for case in cases
    }
    _equal("compared runs", found, expected)
    _equal("one row of a run", len(cases), len(expected))


def _check_rows(answer: Object, sides: list[Answered | None]) -> None:
    """A comparison has every reading, case and demand of the two answers."""
    name = answer["question"]

    def shown(readings: Object, names: Iterable[str]) -> Object:
        return {
            key: [_amount(readings[key][x]) for x in ("before", "after")]
            for key in names
            if key in readings
        }

    rows = [x.row["answers"] if x else {} for x in sides]
    metrics = [
        next((r["metrics"] for key, r in row.items() if key[0] == name), {})
        for row in rows
    ]
    names = metrics[0].keys() | metrics[1].keys()
    expected = {key: [_amount(x.get(key)) for x in metrics] for key in names}
    found = shown(answer["metrics"], answer["metrics"])
    _equal("compared readings", found, expected, question=name)

    placed = name == "placed"
    cases = [x.cases if x else {} for x in sides]
    means = [x.means[name] if x else None for x in sides]
    losses = shown(answer["lost_by_demand"], answer["lost_by_demand"])
    _equal("compared demands", losses, {"d": means} if placed else {}, question=name)
    if not placed:
        # A random failure is no cause, and it may change nothing more in the network.
        if not any(x and x.timed.get("random_failures") for x in sides):
            _check_followed(answer["cases"], sides)
        return
    found = {}
    for case in answer["cases"]:
        values = shown(case["metrics"], _CASE_READINGS)
        _equal(
            "demands of a case",
            shown(case["lost_by_demand"], "d"),
            {"d": values["lost"]},
        )
        found[_identity(case["causes"])] = values
    expected = {
        key: {
            part: [x[key][part] if key in x else None for x in cases]
            for part in _CASE_READINGS
        }
        for key in cases[0].keys() | cases[1].keys()
    }
    _equal("compared cases", found, expected, question=name)
    _equal("one row of a case", len(answer["cases"]), len(expected), question=name)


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
        for item in _readings([answer["metrics"], answer["cases"]]):
            old, new, delta = (_amount(item[x]) for x in ("before", "after", "delta"))
            _equal("rewritten value", new, old, **where)
            _equal("rewritten difference", delta, None if old is None else 0, **where)


def check_failures(case: Object) -> Object:
    """All checks of one case. Shrinking removes documents from it."""
    # Every document is counted before the first comparison.
    names = [name for name in ("document", "edited", "rewritten") if name in case]
    answered = {name: Answered(case[name]) for name in names}
    document = answered["document"]
    document.check()
    document.check_spread()
    compared: list[str] = []
    if (edited := answered.get("edited")) is not None:
        edited.check()
        compared = check_pair(document, edited)
    if (other := answered.get("rewritten")) is not None:
        other.check()
        check_rewriting(document, other)
    return {"compared": compared, "outcomes": len(document.outcomes)}
