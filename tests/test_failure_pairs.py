"""Equal readings of two networks mean equal failures, for every cause and together."""

from __future__ import annotations

import json
import random
from fractions import Fraction

import pytest

from netlab import _diff_answers
from netlab._failure_laws import element, failure_spread, law_difference, read_law

from .failure_pairs import beside, document, edited, network

netlab_model = pytest.importorskip("netlab_model")


class _Read:
    """A network as both comparisons read it, and what Model fails in it."""

    def __init__(self, source):
        self.model = model = netlab_model.build_model(source)
        details = {"status": "answered"}
        inventory = _diff_answers._failure_inputs(model, "placed", "cut", details)
        details |= {"goal": None, "failure_law": _diff_answers._law(model, "cut")}
        self.answer = {"details": details, "units": "Gb/s", "inventory": inventory}
        # A saved summary keeps the law as JSON.
        self.law = json.loads(json.dumps(read_law(model, "cut")))
        cases = netlab_model.ask(model, "placed").studies[0].cases
        names = model.links.addresses
        self.causes, self.outcomes = {}, {}
        for i, weights in enumerate(cases.cause_weights):
            chance = cases.chances[i]
            failed = {names[int(row)] for row in cases.links.targets_at(i)} - {"new"}
            total = sum(weight for _, weight in weights)
            for chosen, weight in weights:
                # The address of a set and of its element, whatever order they have.
                cause = frozenset(cases.causes[i][j] for j in chosen)
                found = self.causes.setdefault(cause, [failed, Fraction(0)])
                found[1] += chance * Fraction(weight, total) if total else 0
            key = frozenset(failed)
            self.outcomes[key] = self.outcomes.get(key, 0) + chance
        self.outcomes = {key: chance for key, chance in self.outcomes.items() if chance}


def wrong(before, after):
    """The comparisons that take two different failures for one."""
    found = []
    shared = before.causes.keys() & after.causes.keys()
    apart = any(before.causes[key][0] != after.causes[key][0] for key in shared)
    if law_difference(before.law, after.law) is None:
        if apart or before.outcomes != after.outcomes:
            found.append("price")
    if _diff_answers._incompatible(before.answer, after.answer) is None:
        equal = before.answer["inventory"].keys() == after.answer["inventory"].keys()
        if apart or (equal and before.outcomes != after.outcomes):
            found.append("diff")
    return found


def pairs(seed):
    """A network and three edits of it that Model accepts."""
    rng = random.Random(seed)
    base = network(rng)
    try:
        before = _Read(document(base, base))
    except netlab_model.Refused:
        return
    for _ in range(3):
        kinds, parts = edited(rng, base)
        try:
            yield kinds, parts, before, _Read(document(parts, base))
        except netlab_model.Refused:
            continue


def _joint(read, sources):
    """What the entries of the sources fail together, by the two rules they state."""
    entries = [read[source] for source in sources]
    fallen = frozenset().union(*(entry["fallen"] for entry in entries))
    holders = {key: part for entry in entries for key, part in entry["holders"].items()}
    while ready := [
        key
        for key, part in holders.items()
        if key not in fallen and part["carriers"] <= fallen
    ]:
        fallen = fallen.union(*(holders[key]["fallen"] for key in ready))
    return {name for _, name in fallen}


def _spread(seed):
    """Compare the reading with Model for each element, two of them and three."""
    from netlab_model._consequences import Consequences

    rng = random.Random(seed)
    parts = network(rng)
    try:
        model = netlab_model.build_model(document(parts, parts))
    except netlab_model.Refused:
        return 0, 0
    consequences, tables = Consequences(model), model.tables()
    pool = [
        (kind, row)
        for kind in ("physical", "domains", "links")
        for row in range(len(tables[kind]))
    ]
    checked = joint = 0
    for expand in (False, True):
        read = failure_spread(model, pool, expand)
        keys = {source: element(model, *source) for source in pool}
        chosen = [[source] for source in pool]
        chosen += [rng.sample(pool, count) for count in (2, 2, 3, 3)]
        for _ in range(4):
            near = beside(rng, parts["physical"])
            if rng.random() < 0.4:
                near = ["west/x/1", "west/x/2", "west/y"]
            rows = model.physical.rows(rng.sample(near, min(len(near), 3)))
            chosen.append([("physical", int(row)) for row in rows])
        for sources in chosen:
            effect = consequences._expand([("cut", *s) for s in sources], expand)
            expected = set(model.physical.address(sorted(effect.physical)))
            names = [keys[source] for source in sources]
            assert _joint(read, names) == expected, (sources, expand)
            checked += 1
            joint += expected != {n for k in names for _, n in read[k]["fallen"]}
    return checked, joint


@pytest.mark.parametrize("part", range(8))
def test_the_reading_fails_what_model_fails(part):
    counts = [_spread(seed) for seed in range(part * 50, part * 50 + 50)]
    # Some of the failures need several elements together.
    assert sum(joint for _, joint in counts) > 10
    assert sum(checked for checked, _ in counts) > 1000


@pytest.mark.parametrize("part", range(8))
def test_no_comparison_takes_another_failure_for_the_same(part):
    compared = 0
    for seed in range(part * 50, part * 50 + 50):
        for kinds, _, before, after in pairs(seed):
            assert not wrong(before, after), (seed, kinds)
            compared += 1
    assert compared == 150
