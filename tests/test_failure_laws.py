"""Failure laws compare by what they do, and a price needs one law on both sides."""

from __future__ import annotations

import itertools
import random
from copy import deepcopy
from fractions import Fraction

import pytest

from netlab import ModelJob, compare, read_run, readings, run_jobs
from netlab._failure_laws import law_difference, read_law
from netlab.failure_law import Rate, build_failure_policies
from netlab.views import ScreenStudy, screen_report, study_view

netlab_model = pytest.importorskip("netlab_model")

REPORT = {
    "metrics": ["alpha_star"],
    "max_scale": "limit",
    "placement": "at-plan",
    "failure_study": "cuts",
    "axis": "choice",
    "baseline": "before",
}
PRICE = "capex_per_added_mean_delivery"


def _design(capex=100, capacity=5, law=None, **plan):
    """A direct line and a detour of 10 with a higher metric, for a demand of 12.

    The law cuts the direct line in one outcome of four. The delivery is then 10, and
    the capacity of the direct line otherwise.
    """
    return {
        "units": {"rate": "Gb/s", "resolution": 1},
        "components": {"chassis": {"capex": capex, "power": 0, "power_max": 0}},
        "network": {
            "nodes": {
                "A": {"hardware": {"component": "chassis", "count": 1}},
                "B": {},
                "C": {},
            },
            "links": {
                "direct": {"ends": ["A", "B"], "capacity": capacity, "metric": 1},
                "upper": {"ends": ["A", "C"], "capacity": 10, "metric": 4},
                "lower": {"ends": ["C", "B"], "capacity": 10, "metric": 4},
            },
        },
        "domains": {
            "internet": {"nodes": "**", "forwarding": {"routing": "shortest_paths"}}
        },
        "demands": {"shipment": {"source": "A", "destination": "B", "rate": 12}},
        "failures": {"cuts": law or _policy()},
        "questions": {
            "limit": {"type": "max_scale", "demands": "**", "resolution": 0.25},
            "at-plan": {
                "type": "placement",
                "demands": "**",
                "scale": 1,
                "failures": "cuts",
                **plan,
            },
        },
    }


def _policy(fail=1, stand=3, mode=None, **changes):
    cut = {"links": "direct", "any": 1} | changes
    return {
        "modes": [
            {"weight": fail, "failures": [cut], **(mode or {})},
            {"weight": stand, "failures": []},
        ]
    }


def _added(folder, before, after, laws=None):
    """What the comparison and the Study screen say of the two designs."""
    jobs = [
        ModelJob(
            name,
            document,
            folder / f"{name}.run.json",
            coordinates={"choice": name, "seed": 11},
            workers=1,
            failure_laws={"cuts": laws[i]} if laws else {},
            **readings(REPORT),
        )
        for i, (name, document) in enumerate((("before", before), ("after", after)))
    ]
    batch = run_jobs(jobs, report=REPORT)
    assert {run.status for run in batch.values()} == {"completed"}
    runs = [read_run(job.output) for job in jobs]
    found = compare(batch.study, {run.row: run for run in runs})["added_capacity"]
    pair = found["before", "after"]
    report = screen_report(
        REPORT, coordinates={job.row: job.coordinates for job in jobs}
    )
    shown = study_view(ScreenStudy.from_runs(runs, report=report), selection={})
    for field in shown["extra_capacity"]["fields"]:
        item = pair[field["key"]]
        if item["status"] != "established":
            assert field["text"] == item["status"]
        elif field["value"] is not None:
            value = item["value"]
            amount = getattr(value, "amount", value)
            assert Fraction(field["value"]["exact"]) == amount
    return pair


def _built(documents, modes, together=True):
    """Give each design the policy that one failure law writes for it."""
    models = [netlab_model.build_model(document) for document in documents]
    rates = {name: Rate(1, "reference") for each in modes for name in each}
    if together:
        laws = build_failure_policies(dict(enumerate(models)), modes[0], rates)
    else:
        laws = {
            i: build_failure_policies({i: model}, modes[i], rates)[i]
            for i, model in enumerate(models)
        }
    for i, document in enumerate(documents):
        document["failures"]["cuts"] = laws[i].policy
    return laws


# The line carries 5 before and 9 after for 24 more. It stands in 3 outcomes of 4, so
# the mean grows by 3 and the price is 8.
SAME = {
    "as it is": ({}, {}, 8),
    "reversed modes": ({}, {"law": {"modes": _policy()["modes"][::-1]}}, 8),
    "weights in another scale": (
        {"law": _policy(0.3, 0.7)},
        {"law": _policy(3, 7)},
        Fraction(60, 7),
    ),
    "a split mode": (
        {"law": _policy(2, 6)},
        {"law": {"modes": [*_policy()["modes"], *_policy()["modes"]]}},
        8,
    ),
    "a mode that never comes": (
        {},
        {
            "law": {
                "modes": [
                    *_policy()["modes"],
                    {"weight": 0, "failures": [{"links": "upper", "any": 1}]},
                ]
            }
        },
        8,
    ),
    "a variable for a value": (
        {"law": _policy(fail="$risk"), "vars": {"risk": 1, "other": 1}},
        {"law": _policy(), "vars": {"risk": 5, "other": 2}},
        8,
    ),
    "a condition in other words": (
        {"law": _policy(links="*", match={"metric": "$near"}), "vars": {"near": 1}},
        {"law": _policy(links="*", match={"metric": [1.0]}), "vars": {"near": 4}},
        8,
    ),
    "a condition on a tag of a rule": (
        {"law": _policy(links="*", match={"attrs.risk": 1})},
        {"law": _policy(links="*", match={"attrs.risk": 1})},
        8,
    ),
    "an effect of the mode": (
        {"law": _policy(effect="drop")},
        {"law": _policy(mode={"effect": "$fault"}), "vars": {"fault": "drop"}},
        # A dropped line loses its traffic: 3/4 of the 4 more that it carries.
        8,
    ),
    "a set in a group": (
        {"law": _policy()},
        {"law": {"modes": [{"weight": 1, "failures": ["/group/outer/cut"]}, _policy()["modes"][1]]}},
        8,
    ),
}  # fmt: skip
DIFFERENT = {
    "effect by a variable": (
        {"law": _policy(effect="$fault"), "vars": {"fault": "drop"}},
        {"law": _policy(effect="$fault"), "vars": {"fault": "down"}},
        "(drop) in 1/4 of the draws against all of 1 links (down)",
    ),
    "effect": (
        {"law": _policy(effect="drop")},
        {},
        "(drop) in 1/4 of the draws against all of 1 links (down)",
    ),
    "effect of the mode": (
        {"law": _policy(mode={"effect": "drop"})},
        {},
        "(drop) in 1/4 of the draws against all of 1 links (down)",
    ),
    "weight": (
        {},
        {"law": _policy(fail=2)},
        "in 1/4 of the draws against all of 1 links (down) in 2/5",
    ),
    "weight by a variable": (
        {"law": _policy(fail="$risk"), "vars": {"risk": 1}},
        {"law": _policy(fail="$risk"), "vars": {"risk": 2}},
        "in 1/4 of the draws against all of 1 links (down) in 2/5",
    ),
    "selection": ({}, {"law": _policy(links="upper")}, "different elements can fail"),
    "condition by a variable": (
        {"law": _policy(links="*", match={"metric": "$m"}), "vars": {"m": 4}},
        {"law": _policy(links="*", match={"metric": "$m"}), "vars": {"m": 1}},
        "different elements can fail",
    ),
    "count": (
        {"law": _policy(links="*")},
        {"law": _policy(links="*", any=2)},
        "any 1 of 3 links (down) in 1/4 of the draws against any 2 of 3 links",
    ),
    "groups": (
        {"law": _policy(links="upper") | {"expand_groups": True}},
        {"law": _policy(links="upper")},
        "different groups fail",
    ),
    "weights of the elements": (
        {"law": _policy(links="*", match={"metric": 4}, weight_by="attrs.near")},
        {"law": _policy(links="*", match={"metric": 4}, weight_by="attrs.far")},
        "other probabilities",
    ),
}


def _documents(old, new):
    pair = []
    for changes, size in ((old, {}), (new, {"capex": 124, "capacity": 9})):
        document = _design(**size, law=changes.get("law"))
        document["vars"] = changes.get("vars", {})
        document["rules"] = [
            {"links": "direct", "set": {"attrs.risk": 1}},
            {"links": "upper", "set": {"attrs.near": 1, "attrs.far": 3}},
            {"links": "lower", "set": {"attrs.near": 2, "attrs.far": 1}},
        ]
        together = {"links": ["upper", "direct"], "failure": {}}
        document["domains"]["together"] = together
        cut = {"cut": {"links": "direct", "any": 1}}
        document["failures"]["group"] = {"failures": {"outer": {"failures": cut}}}
        pair.append(document)
    return deepcopy(pair)


@pytest.mark.parametrize("name", SAME)
def test_one_law_in_other_words_keeps_the_price(tmp_path, name):
    old, new, price = SAME[name]
    pair = _added(tmp_path, *_documents(old, new))
    assert (pair[PRICE]["status"], pair[PRICE]["value"]) == ("established", price)


@pytest.mark.parametrize("name", DIFFERENT)
def test_another_law_has_no_price_and_names_the_difference(tmp_path, name):
    old, new, reason = DIFFERENT[name]
    pair = _added(tmp_path, *_documents(old, new))
    assert pair[PRICE]["status"] == "not comparable"
    assert "different laws" in pair[PRICE]["reason"]
    assert reason in pair[PRICE]["reason"]


def test_a_rule_that_turns_the_groups_off_changes_a_built_law(tmp_path):
    documents = [_design(), _design(124)]
    for i, document in enumerate(documents):
        document["domains"]["together"] = {"links": ["upper", "direct"], "failure": {}}
        rule = {"failures": "cuts", "set": {"expand_groups": not i}}
        document["rules"] = [rule]
    laws = _built(documents, [{"cut": {"links": "upper", "any": 1}}])
    assert laws[0] == laws[1]
    for given in (laws, None):
        pair = _added(tmp_path / str(given is None), *documents, given)
        assert pair[PRICE]["status"] == "not comparable"


def test_the_names_and_the_order_of_built_modes_are_not_the_law(tmp_path):
    cut = {"links": "direct", "any": 1}
    detour = {"links": "upper", "any": 1}
    documents = [_design(), _design(124, 9)]
    laws = _built(documents, [{"line": detour}, {"outage": detour}], together=False)
    # The line always stands: 4 more for 24.
    assert _added(tmp_path / "names", *documents, laws)[PRICE]["value"] == 6
    documents = [_design(), _design(124, 9)]
    modes = [{"a": cut, "b": detour}, {"b": detour, "a": cut}]
    laws = _built(documents, modes, together=False)
    # The line stands in one outcome of two.
    assert _added(tmp_path / "order", *documents, laws)[PRICE]["value"] == 12


def test_built_laws_that_fail_other_lines_have_no_price(tmp_path):
    documents = [_design(), _design(200)]
    modes = [{"cut": {"links": name, "any": 1}} for name in ("upper", "direct")]
    laws = _built(documents, modes, together=False)
    assert laws[0].rates_sha256 == laws[1].rates_sha256
    assert laws[0].common_total == laws[1].common_total
    pair = _added(tmp_path, *documents, laws)
    assert pair[PRICE]["status"] == "not comparable"


@pytest.mark.parametrize("recorded", [True, False])
def test_a_design_with_more_lines_that_fail_has_gains_and_no_price(tmp_path, recorded):
    documents = [_design(), _design(124, 9)]
    documents[1]["network"]["links"]["spare"] = {
        "ends": ["A", "B"],
        "capacity": 10,
        "metric": 12,
    }
    laws = _built(documents, [{"line": {"links": "*", "any": 1}}])
    pair = _added(tmp_path, *documents, laws if recorded else None)
    # 1/4 * 10 + 3/4 * 5 before and 1/4 * 10 + 3/4 * 9 after.
    assert pair["added_mean_delivery"]["value"].amount == 3
    assert pair[PRICE]["status"] == "not comparable"
    for field in ("added_mean_delivery", PRICE):
        assert "different elements can fail" in pair[field]["reason"]
    # The limit does not depend on failures: 6 Gb/s more for 24.
    assert pair[LIMIT]["value"] == 4


LIMIT = "capex_per_added_limit"
STATUSES = {
    "one step of the search": ((124, 6), "one grid step", "established"),
    "nothing gained": ((124, 5), "no gain", "no gain"),
    "saved": ((70, 9), "saves", "saves"),
    "for nothing": ((100, 9), "no added cost", "no added cost"),
}


@pytest.mark.parametrize("name", STATUSES)
def test_a_status_stands_for_each_missing_price(tmp_path, name):
    size, limit, delivery = STATUSES[name]
    pair = _added(tmp_path, _design(), _design(*size))
    assert (pair[LIMIT]["status"], pair[PRICE]["status"]) == (limit, delivery)


def test_a_smaller_line_and_another_end_have_no_price(tmp_path):
    worse = _added(tmp_path / "worse", _design(100, 9), _design(124, 5))
    assert (worse[LIMIT]["status"], worse[PRICE]["status"]) == ("worse", "worse")
    moved = _design(124, 9)
    moved["demands"]["shipment"]["destination"] = "C"
    other = _added(tmp_path / "moved", _design(), moved)
    assert (other[LIMIT]["status"], other[PRICE]["status"]) == ("not comparable",) * 2


def test_designs_without_prices_keep_both_gains(tmp_path):
    documents = _design(), _design(124, 9)
    for document in documents:
        del document["components"], document["network"]["nodes"]["A"]["hardware"]
    pair = _added(tmp_path, *documents)
    # The grid is 3 Gb/s: at the limit the line of 5 carries 3, and that of 9 all 9.
    assert pair["added_limit"]["value"].amount == 6
    assert pair["added_mean_delivery"]["value"].amount == 3
    assert pair[LIMIT]["status"] == pair[PRICE]["status"] == "no prices"


def test_a_set_reads_the_same_by_its_name_and_in_its_mode():
    model = _design()
    cut = {"links": ["direct", "upper"], "any": 1, "from": "A", "weight_by": "metric"}
    model["failures"] |= {
        "named": cut,
        "inline": {"modes": [{"weight": 2, "failures": [cut]}]},
        "by_name": {"modes": [{"weight": 1, "failures": ["named"]}]},
        "whole": {"links": "direct"},
        "sure": {"links": "direct", "probability": 1},
        "never": {"links": "direct", "probability": 0},
    }
    built = netlab_model.build_model(model)
    laws = {name: read_law(built, name) for name in model["failures"]}
    assert law_difference(laws["named"], laws["inline"]) is None
    assert law_difference(laws["named"], laws["by_name"]) is None
    assert law_difference(laws["whole"], laws["sure"]) is None
    assert law_difference(laws["whole"], laws["never"])
    assert law_difference(laws["whole"], laws["named"]) == "different elements can fail"
    del cut["from"]
    without = netlab_model.build_model(model)
    assert law_difference(laws["named"], read_law(without, "named"))


def test_members_of_one_record_with_their_own_lines_are_two_laws():
    model = _design()
    model["failures"]["cut"] = {
        "expand": {"vars": [{"line": ["direct", "upper"]}]},
        "links": "$line",
        "any": 1,
    }
    built = netlab_model.build_model(model)
    direct, upper = (read_law(built, f"cut[{line}]") for line in ("direct", "upper"))
    assert law_difference(direct, upper)
    assert law_difference(direct, direct) is None


def test_draws_of_one_law_need_one_seed_and_number(tmp_path):
    def status(name, old, new):
        pair = _added(tmp_path / name, _design(**old), _design(124, 9, **new))
        return pair[PRICE]["status"]

    draws = {"iterations": 17, "seed": 23}
    assert status("one", draws, draws) == "established"
    assert status("seed", draws, draws | {"seed": 24}) == "not comparable"
    assert status("number", draws, draws | {"iterations": 19}) == "not comparable"
    assert status("exact", {}, draws) == "not comparable"
    backwards = {"law": {"modes": _policy()["modes"][::-1]}}
    assert status("order", draws, draws | backwards) == "established"


def _lines(weights, any_=1, share=Fraction(1), rules=(), weighted=True):
    """Lines l0, l1 and so on with these weights. Only l0 joins the demand's sites."""
    cut = {"links": "**", "any": any_} | ({"weight_by": "metric"} if weighted else {})
    fail = {"weight": share.numerator, "failures": [cut, *rules]}
    rest = {"weight": share.denominator - share.numerator, "failures": []}
    document = _design(law={"modes": [fail, rest]})
    document["network"]["nodes"]["D"] = {}
    document["network"]["links"] = {
        f"l{i}": {"ends": ["C", "D"] if i else ["A", "B"], "metric": w, "capacity": 10}
        for i, w in enumerate(weights)
    }
    return document


def _read(document, name="cuts"):
    return read_law(netlab_model.build_model(document), name)


def _outcomes(document):
    """What is down or dropped after each failure, and how often, from the solver."""
    model = netlab_model.build_model(document)
    cases = netlab_model.ask(model, "at-plan").studies[0].cases
    found = {}
    for i, chance in enumerate(cases.chances):
        failed = tuple(
            tuple(sorted(table.addresses[int(row)] for row in relation.targets_at(i)))
            for table, relation in (
                (model.nodes, cases.nodes),
                (model.links, cases.links),
                (model.nodes, cases.drop_nodes),
                (model.links, cases.drop_links),
            )
        )
        found[failed] = found.get(failed, 0) + chance
    return {failed: chance for failed, chance in found.items() if chance}


def _drawn(weights, count, share):
    """The same for lines, by drawing one after another without replacement."""
    found = {(): 1 - share}
    for order in itertools.permutations(range(len(weights)), count):
        chance, left = share, sum(weights)
        for i in order:
            chance, left = chance * Fraction(weights[i], left), left - weights[i]
        lines = tuple(sorted(f"l{i}" for i in order))
        found[lines] = found.get(lines, 0) + chance
    return {lines: chance for lines, chance in found.items() if chance}


NEVER = {"links": "l1", "probability": 0}


@pytest.mark.parametrize("seed", range(100))
def test_laws_of_lines_are_one_exactly_if_their_outcomes_are(seed):
    rng = random.Random(seed)
    kind = ("other line", "scaled", "rates", "never", "share", "swapped")[seed % 6]
    count = 2 if kind == "rates" else 1
    before = [rng.randint(1, 7) for _ in range(rng.randint(2, 4))]
    shares = [Fraction(rng.randint(1, 6), 6)] * 2
    after, weighted = list(before), True
    if kind in ("other line", "rates"):
        after.append(rng.randint(1, 6))
    if kind == "rates":
        shares[0] *= Fraction(sum(before), sum(after))
    if kind == "scaled":
        after = [3 * weight for weight in before]
    if kind == "never":
        weighted = False
        before = after = [1] * len(before)
        shares[1] /= rng.choice([1, len(before)])
    if kind == "share":
        shares[1] /= 2
    if kind == "swapped":
        after.reverse()
    documents = [
        _lines(before, count, shares[0], weighted=weighted),
        _lines(after, count, shares[1], [NEVER] * (kind == "never"), weighted),
    ]
    outcomes = [
        _drawn(before, count, shares[0]),
        _drawn(after, count, shares[1]),
    ]
    for document, expected in zip(documents, outcomes, strict=True):
        solved = {failed[1]: chance for failed, chance in _outcomes(document).items()}
        assert solved == expected
    difference = law_difference(*map(_read, documents))
    assert (difference is None) == (outcomes[0] == outcomes[1]), difference


def test_a_smaller_chance_beside_a_rule_that_never_picks_has_no_price(tmp_path):
    before = _lines([1, 1], share=Fraction(1, 2), weighted=False)
    after = _lines([1, 1], share=Fraction(1, 4), rules=[NEVER], weighted=False)
    after["components"]["chassis"]["capex"] = 124
    # The line of the demand fails in 1/4 and then in 1/8 of the outcomes.
    assert _added(tmp_path, before, after)[PRICE]["status"] == "not comparable"


def test_two_weighted_picks_of_three_lines_are_not_those_of_two(tmp_path):
    before = _lines([1, 9], 2, Fraction(10, 11))
    after = _lines([1, 9, 1], 2)
    pair = _added(tmp_path, before, after)
    assert pair[PRICE]["status"] == "not comparable"
    assert "different elements can fail" in pair[PRICE]["reason"]


def test_modes_that_differ_by_a_rule_that_never_picks_are_one():
    document = _lines([1, 1], share=Fraction(1, 2), weighted=False)
    once = _read(document)
    modes = document["failures"]["cuts"]["modes"]
    more = {"weight": 1, "failures": [*modes[0]["failures"], NEVER]}
    for order in ([more, *modes], [modes[0], more, modes[1]]):
        document["failures"]["cuts"]["modes"] = [*order, {"weight": 1, "failures": []}]
        assert law_difference(once, _read(document)) is None


def _family(line, capex, capacity=5):
    document = _design(capex, capacity)
    document["failures"] = {
        "fam": {
            "expand": {"vars": [{"line": [line]}]},
            "failures": {"cut": {"links": "$line", "any": 1}},
        },
        "cuts": {"modes": [{"weight": 1, "failures": [f"fam[{line}]/cut"]}]},
    }
    return document


def _range(capex, capacity):
    document = _design(capex, capacity)
    document["failures"] = {
        "fam": {"count": 2},
        "fam[1..2]": {"links": "upper", "any": 1},
        "cuts": {"modes": [{"weight": 1, "failures": ["fam[1]"]}]},
    }
    return document


def test_a_set_of_a_family_selects_the_lines_of_its_member(tmp_path):
    other = _added(tmp_path / "other", _family("upper", 100), _family("direct", 124))
    assert other[PRICE]["status"] == "not comparable"
    same = _added(tmp_path / "same", _family("upper", 100), _family("upper", 124, 9))
    # The direct line always stands: 4 more for 24.
    assert same[PRICE]["value"] == 6
    ranges = _added(tmp_path / "range", _range(100, 5), _range(124, 9))
    assert ranges[PRICE]["value"] == 6


def test_one_law_built_for_two_sizes_has_no_price(tmp_path):
    for together in (True, False):
        documents = [_lines([1], weighted=False), _lines([1, 1], weighted=False)]
        modes = [{"link": {"links": "**", "any": 1}}] * 2
        laws = _built(documents, modes, together=together)
        pair = _added(tmp_path / str(together), *documents, laws)
        assert pair[PRICE]["status"] == "not comparable"


def test_a_mode_without_elements_in_one_design_is_not_in_its_law(tmp_path):
    spare = {"nodes": "**", "match": {"attrs.kind": "spare"}, "any": 1}
    modes = [{"line": {"links": "direct", "any": 1}, "spare": spare}]
    documents = [_design(), _design(124, 9)]
    documents[1]["network"]["nodes"]["D"] = {"attrs.kind": "spare"}
    laws = _built(documents, modes)
    assert (
        _added(tmp_path / "one", *documents, laws)[PRICE]["status"] == "not comparable"
    )
    documents = [_design(), _design(124, 9)]
    laws = _built(documents, modes)
    # With no spare in either, the line always fails and the detour carries the same.
    assert _added(tmp_path / "none", *documents, laws)[PRICE]["status"] == "no gain"


def test_a_direction_is_its_sender_and_a_missing_effect_is_down():
    def law(sender, effect):
        cut = {"links": "direct", "any": 1, "weight_by": "metric", "from": sender}
        return _read(_design(law=_policy(**cut, **effect)))

    down = law("A", {})
    assert law_difference(down, law("/A", {"effect": "down"})) is None
    assert law_difference(down, law("A", {"effect": "drop"}))
    assert law_difference(down, law("B", {})) == "different elements can fail"


def test_a_link_is_the_same_only_between_the_same_devices():
    document, turned, moved = _design(), _design(), _design()
    turned["network"]["links"]["direct"]["ends"] = ["B", "A"]
    moved["network"]["links"]["direct"]["ends"] = ["A", "C"]
    assert law_difference(_read(document), _read(turned)) is None
    assert (
        law_difference(_read(document), _read(moved)) == "different elements can fail"
    )


def test_a_group_with_other_members_is_another_law():
    def law(*links, expand=True, pick=None):
        document = _design(law=_policy(links="upper") | {"expand_groups": expand})
        document["domains"]["together"] = {"links": list(links), "failure": {}}
        if pick:
            document["failures"]["cuts"] = {pick: "together", "any": 1}
        return _read(document)

    group = law("upper", "direct")
    assert law_difference(group, law("direct", "upper")) is None
    assert law_difference(group, law("upper", "lower"))
    assert law_difference(group, law("upper", "direct", expand=False))
    # A group that no failed element is in changes nothing.
    assert law_difference(law("lower"), law("lower", expand=False)) is None
    picked = law("upper", "direct", pick="domains")
    assert law_difference(picked, law("upper", "lower", pick="domains"))


def _some_law(rng):
    """A random law of one to three modes, with one or two sets in each."""

    def cut():
        section, names = rng.choice([("links", LINKS), ("nodes", ("A", "B", "C"))])
        chosen = rng.sample(names, rng.randint(1, 3))
        body = {section: chosen}
        if rng.random() < 0.5:
            body["any"] = rng.randint(1, len(chosen))
        else:
            body["probability"] = rng.choice([0, 0.125, 0.25, 1])
        if section == "links" and rng.random() < 0.3 and "any" in body:
            body["weight_by"] = "metric"
        if rng.random() < 0.4:
            body["effect"] = rng.choice(["drop", "down"])
        return body

    modes = [
        {
            "weight": rng.choice([1, 2, 3, 0.5]),
            "failures": [cut() for _ in range(rng.randint(1, 2))],
        }
        for _ in range(rng.randint(1, 3))
    ]
    law = {"modes": [*modes, {"weight": 4, "failures": []}]}
    return law | ({"expand_groups": True} if rng.random() < 0.3 else {})


LINKS = ("direct", "upper", "lower")


def _reworded(rng, law):
    """The same law in another order and scale, with variables for its values."""
    law, variables = deepcopy(law), {}

    def variable(value):
        name = f"v{len(variables)}"
        variables[name] = value
        return f"${name}"

    scale = rng.choice([1, 2, 4])
    for mode in law["modes"]:
        mode["weight"] = variable(mode["weight"] * scale)
        effects = {body.get("effect", "down") for body in mode["failures"]}
        for body in mode["failures"]:
            for field in ("any", "probability", "effect"):
                if field in body and rng.random() < 0.7:
                    body[field] = variable(body[field])
            section = "links" if "links" in body else "nodes"
            rng.shuffle(body[section])
            body[section] = [f"/{name}" for name in body[section]]
        if len(effects) == 1 and mode["failures"] and rng.random() < 0.5:
            for body in mode["failures"]:
                body.pop("effect", None)
            mode["effect"] = variable(effects.pop())
        rng.shuffle(mode["failures"])
    law["modes"].append({"weight": 0, "failures": [{"links": "*", "any": 1}]})
    rng.shuffle(law["modes"])
    return law, variables


def _changes(law):
    """Laws with another effect, selection, weight or pick in the first mode."""

    def changed(change):
        other = deepcopy(law)
        change(other["modes"][0], other["modes"][0]["failures"][0])
        return other

    def effect(mode, body):
        body["effect"] = "down" if body.get("effect") == "drop" else "drop"

    def select(mode, body):
        section, others = ("nodes", "ABC") if "links" in body else ("links", LINKS)
        for field in ("links", "nodes", "weight_by"):
            body.pop(field, None)
        body[section] = list(others)

    def weight(mode, body):
        mode["weight"] += 1

    def pick(mode, body):
        for field in ("any", "weight_by"):
            body.pop(field, None)
        body["probability"] = 0.375

    yield from map(changed, (effect, select, weight, pick))
    yield deepcopy(law) | {"expand_groups": not law.get("expand_groups", False)}


def _with_group(law, variables=None):
    document = _design(law=law)
    document["vars"] = variables or {}
    document["domains"]["together"] = {"links": ["upper", "lower"], "failure": {}}
    return document


@pytest.mark.parametrize("seed", range(40))
def test_one_law_always_has_one_set_of_outcomes(seed):
    rng = random.Random(seed)
    law = _some_law(rng)
    document = _with_group(law)
    read, outcomes = _read(document), _outcomes(document)
    same = _with_group(*_reworded(rng, law))
    assert law_difference(read, _read(same)) is None
    assert _outcomes(same) == outcomes
    for other in map(_with_group, _changes(law)):
        if _outcomes(other) != outcomes:
            assert law_difference(read, _read(other))
