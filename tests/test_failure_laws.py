"""A price of the mean delivery needs one failure law, input by input, on both sides."""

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


def _added(folder, before, after, laws=None, recipes=((), ())):
    """What the comparison and the Study screen say of the two designs."""
    study = REPORT | ({"shared_through": None} if any(recipes) else {})
    jobs = [
        ModelJob(
            name,
            document,
            folder / f"{name}.run.json",
            coordinates={"choice": name, "seed": 11},
            workers=1,
            failure_laws={"cuts": laws[i]} if laws else {},
            recipe=recipes[i],
            **readings(study),
        )
        for i, (name, document) in enumerate((("before", before), ("after", after)))
    ]
    batch = run_jobs(jobs, report=study)
    assert {run.status for run in batch.values()} == {"completed"}
    runs = [read_run(job.output) for job in jobs]
    found = compare(batch.study, {run.row: run for run in runs})["added_capacity"]
    pair = found["before", "after"]
    report = screen_report(
        study, coordinates={job.row: job.coordinates for job in jobs}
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
    "a variable for a value": (
        {"law": _policy(fail="$risk"), "vars": {"risk": 1, "other": 1}},
        {"law": _policy(), "vars": {"risk": 5, "other": 2}},
        8,
    ),
    "a condition on a tag of a rule": (
        {"law": _policy(links="*", match={"attrs.risk": 1})},
        {"law": _policy(links="*", match={"attrs.risk": 1})},
        8,
    ),
    "a set in a group": (
        {"law": {"modes": [{"weight": 1, "failures": ["/group/outer/cut"]}]}},
        {"law": {"modes": [{"weight": 1, "failures": ["/group/outer/cut"]}]}},
        None,
    ),
    "weights of the elements": (
        {"law": _policy(links="*", match={"metric": 4}, weight_by="attrs.near")},
        {"law": _policy(links="*", match={"metric": 4}, weight_by="attrs.near")},
        # The direct line always stands: 4 more for 24.
        6,
    ),
}
RECORD = "the failure records differ"
ELEMENTS = "different elements can fail"
# The first ones would draw the same outcomes, but are written in another way.
DIFFERENT = {
    "reversed modes": ({}, {"law": {"modes": _policy()["modes"][::-1]}}, RECORD),
    "weights in another scale": (
        {"law": _policy(0.3, 0.7)},
        {"law": _policy(3, 7)},
        RECORD,
    ),
    "a split mode": (
        {"law": _policy(2, 6)},
        {"law": {"modes": [*_policy()["modes"], *_policy()["modes"]]}},
        RECORD,
    ),
    "a condition in other words": (
        {"law": _policy(links="*", match={"metric": 1})},
        {"law": _policy()},
        RECORD,
    ),
    "effect by a variable": (
        {"law": _policy(effect="$fault"), "vars": {"fault": "drop"}},
        {"law": _policy(effect="$fault"), "vars": {"fault": "down"}},
        RECORD,
    ),
    "effect": ({"law": _policy(effect="drop")}, {}, RECORD),
    "effect of the mode": ({"law": _policy(mode={"effect": "drop"})}, {}, RECORD),
    "weight": ({}, {"law": _policy(fail=2)}, RECORD),
    "weight by a variable": (
        {"law": _policy(fail="$risk"), "vars": {"risk": 1}},
        {"law": _policy(fail="$risk"), "vars": {"risk": 2}},
        RECORD,
    ),
    "selection": ({}, {"law": _policy(links="upper")}, ELEMENTS),
    "condition by a variable": (
        {"law": _policy(links="*", match={"metric": "$m"}), "vars": {"m": 4}},
        {"law": _policy(links="*", match={"metric": "$m"}), "vars": {"m": 1}},
        ELEMENTS,
    ),
    "count": ({"law": _policy(links="*")}, {"law": _policy(links="*", any=2)}, RECORD),
    "groups": (
        {"law": _policy(links="upper") | {"expand_groups": True}},
        {"law": _policy(links="upper")},
        RECORD,
    ),
    # The wider line is also likelier to fail.
    "weights of the elements": (
        {"law": _policy(links="*", weight_by="capacity")},
        {"law": _policy(links="*", weight_by="capacity")},
        "the elements have different weights",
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
    if price is None:
        # The line always fails, so the detour carries the same.
        assert pair[PRICE]["status"] == "no gain"
    else:
        assert pair[PRICE]["value"] == price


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


def test_the_names_of_built_modes_are_not_in_the_law_and_their_order_is(tmp_path):
    cut = {"links": "direct", "any": 1}
    detour = {"links": "upper", "any": 1}
    documents = [_design(), _design(124, 9)]
    laws = _built(documents, [{"line": detour}, {"outage": detour}], together=False)
    # The line always stands: 4 more for 24.
    assert _added(tmp_path / "names", *documents, laws)[PRICE]["value"] == 6
    documents = [_design(), _design(124, 9)]
    modes = [{"a": cut, "b": detour}, {"b": detour, "a": cut}]
    laws = _built(documents, modes, together=False)
    order = _added(tmp_path / "order", *documents, laws)
    assert RECORD in order[PRICE]["reason"]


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
        assert ELEMENTS in pair[field]["reason"]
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


def test_a_named_set_brings_its_own_fields_into_the_policy():
    def law(**changes):
        cut = {"links": ["upper", "lower"], "any": 1, "from": "C"} | changes
        model = _design()
        modes = [{"weight": 1, "failures": ["cut"]}]
        inner = {"cut": cut, "cuts": {"modes": modes}}
        model["failures"] = {"group": {"failures": inner}}
        model["questions"]["at-plan"]["failures"] = "group/cuts"
        return _read(model, "group/cuts")

    assert law_difference(law(), law()) is None
    assert law_difference(law(), law(weight_by="metric"))
    assert law_difference(law(), law(effect="drop"))
    whole = law()
    del (cut := {"links": ["upper", "lower"], "any": 1})["any"]
    assert law_difference(whole, law(**cut, any="all"))


def test_a_set_and_the_policy_of_that_set_are_two_records():
    model = _design()
    cut = {"links": "direct", "any": 1}
    model["failures"] |= {"named": cut, "sure": {"links": "direct", "probability": 1}}
    built = netlab_model.build_model(model)
    laws = {name: read_law(built, name) for name in ("cuts", "named", "sure")}
    assert law_difference(laws["named"], laws["named"]) is None
    for first, second in itertools.combinations(laws.values(), 2):
        assert law_difference(first, second).startswith(RECORD)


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
    assert status("order", draws, draws | backwards) == "not comparable"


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
def test_one_law_of_lines_has_one_set_of_outcomes(seed):
    rng = random.Random(seed)
    kind = ("same", "line", "scaled", "rates", "never", "share", "swapped")[seed % 7]
    count = 2 if kind == "rates" else 1
    before = [rng.randint(1, 7) for _ in range(rng.randint(2, 4))]
    shares = [Fraction(rng.randint(1, 6), 6)] * 2
    after, weighted = list(before), True
    if kind in ("line", "rates"):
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
    assert (difference is None) == (documents[0] == documents[1]), difference
    if difference is None:
        assert outcomes[0] == outcomes[1]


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
    assert ELEMENTS in pair[PRICE]["reason"]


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


def test_a_direction_is_in_the_law():
    def law(sender):
        cut = {"links": "direct", "any": 1, "weight_by": "metric", "from": sender}
        return _read(_design(law=_policy(**cut)))

    assert law_difference(law("A"), law("A")) is None
    assert law_difference(law("A"), law("B")).startswith(RECORD)


def test_a_link_is_the_same_only_between_the_same_devices():
    document, moved = _design(), _design()
    moved["network"]["links"]["direct"]["ends"] = ["A", "C"]
    assert law_difference(_read(document), _read(document)) is None
    assert law_difference(_read(document), _read(moved)) == ELEMENTS


def test_a_group_with_other_members_is_another_law():
    def law(*links, expand=True, pick=None, facet=True):
        document = _design(law=_policy(links="upper") | {"expand_groups": expand})
        group = {"links": list(links)} | ({"failure": {}} if facet else {})
        document["domains"]["together"] = group
        if pick:
            document["failures"]["cuts"] = {pick: "together", "any": 1}
        return _read(document)

    group = law("upper", "direct")
    assert law_difference(group, law("direct", "upper")) is None
    for other in (law("upper", "lower"), law("upper", "direct", facet=False)):
        reason = "other elements fail together with the failed ones"
        assert law_difference(group, other) == reason
    # A group that no failed element is in is not in the law, nor one that stays.
    assert law_difference(law("lower"), law("direct")) is None
    still = [law("upper", name, expand=False) for name in ("lower", "direct")]
    assert law_difference(*still) is None
    picked = law("upper", "direct", pick="domains")
    assert law_difference(picked, law("upper", "lower", pick="domains"))


def _grouped(capex, domains, modes, expand):
    """A line of the demand and an idle one, and domains that can fail them."""
    document = _design(capex, 10, {"modes": modes, "expand_groups": expand})
    document["network"]["nodes"]["D"] = {}
    document["network"]["links"] = {
        "main": {"ends": ["A", "B"], "capacity": 10},
        "idle": {"ends": ["C", "D"], "capacity": 10},
    }
    document["demands"]["shipment"]["rate"] = 10
    document["domains"] |= domains
    return document


def test_each_input_of_the_draw_is_in_the_law():
    def differ(modes, *groups):
        """Laws of two sets of domains, and whether other lines fail."""
        documents = [_grouped(100, group, modes, True) for group in groups]
        assert _outcomes(documents[0]) != _outcomes(documents[1])
        return law_difference(*map(_read, documents))

    idle = {"weight": 1, "failures": [{"links": "idle", "any": 1}]}
    whole = {"weight": 1, "failures": [{"domains": "outer", "any": 1}]}
    # The inner group is in the first mode. In the second, its facet lets it spread.
    inner = [{"links": ["main", "idle"]} | facet for facet in ({}, {"failure": {}})]
    nested = [{"outer": {"domains": {"inner": group}}} for group in inner]
    assert differ([whole, idle], *nested)
    # The picked group fails its member, which fails the next group.
    outer = {"outer": {"links": "idle"}}
    others = [{"next": {"failure": {}, "links": links}} for links in ("*", "idle")]
    assert differ([whole], *(outer | other for other in others))
    # A wider line is likelier to be picked.
    law = _policy(links="*", weight_by="capacity")
    wide = [_design(capacity=size, law=law) for size in (5, 9)]
    assert law_difference(*map(_read, wide)) == "the elements have different weights"


def test_a_failure_that_spreads_in_another_way_has_no_price(tmp_path):
    idle, inner = {"links": "idle", "any": 1}, {"inner": {"links": "idle"}}
    modes = [{"weight": 1, "failures": [idle]}]
    # The line fails with the idle one only if both are direct members of the group.
    documents = [
        _grouped(
            capex,
            {"group": {"failure": {}, "domains": inner, "links": links}},
            modes,
            True,
        )
        for capex, links in ((100, ["main", "idle"]), (130, ["main"]))
    ]
    assert [len(_failed_lines(document)) for document in documents] == [2, 1]
    nested = _added(tmp_path / "nested", *documents)
    # The group of the first mode is in both laws. Only the second mode spreads.
    group = {"group": {"failure": {}, "links": ["main", "idle"]}}
    modes = [*modes, {"weight": 1, "failures": [{"domains": "group", "any": 1}]}]
    documents = [
        _grouped(100, group, modes, True),
        _grouped(130, group, modes, False),
    ]
    flag = _added(tmp_path / "flag", *documents)
    for pair in (nested, flag):
        for field in (PRICE, "added_mean_delivery"):
            assert pair[field]["status"] == "not comparable"


@pytest.mark.parametrize("named", [False, True], ids=["held", "named"])
def test_what_lies_in_a_group_that_fails_is_in_the_law(named):
    def design(line):
        """The line fails its group, and with it what the domain in the group has."""
        group = {"failure": {}, "links": "main"}
        inner = {"links": line}
        domains = {"group": group | {"domains": ["inner"]}, "inner": inner}
        if not named:
            domains = {"group": group | {"domains": {"inner": inner}}}
        modes = [{"weight": 1, "failures": [{"links": "main", "any": 1}]}]
        return _grouped(100, domains, modes, True)

    documents = [design("idle"), design("main")]
    assert [len(_failed_lines(document)) for document in documents] == [2, 1]
    assert "fail together" in law_difference(*map(_read, documents))


def _failed_lines(document):
    ((nodes, lines, *_), _) = max(_outcomes(document).items(), key=lambda item: item[1])
    return lines


def _cut(kind, capex, early):
    """A line in a conduit that is always cut, or a device in a place that fails."""
    document = _design(capex, 10, {"physical": "cut", "any": 1})
    document["physical"] = {name: {} for name in ("west", "east", "hall", "annex")}
    for name in ("cut", "other"):
        conduit = {"ends": ["west", "east"], "length": 1}
        document["physical"][name] = conduit
    nodes = document["network"]["nodes"]
    del nodes["C"]
    nodes["A"]["location"], nodes["B"]["location"] = "west", "east"
    line = {"ends": ["A", "B"], "capacity": 10}
    links = {"main": line | {"via": "cut"}}
    if kind == "another route" and not early:
        links["main"]["via"] = "other"
    if kind == "one more line" and not early:
        links["more"] = line | {"via": "other"}
    if kind == "another place":
        document["failures"]["cuts"] = {"physical": "hall", "any": 1}
        nodes["M"] = {"location": "hall" if early else "annex"}
        links = {
            "near": {"ends": ["A", "M"], "capacity": 10},
            "far": {"ends": ["M", "B"], "capacity": 10},
        }
    document["network"]["links"] = links
    document["demands"]["shipment"]["rate"] = 10
    return document


@pytest.mark.parametrize("kind", ["another route", "one more line", "another place"])
def test_a_design_that_avoids_the_same_failure_has_a_price(tmp_path, kind):
    pair = _added(tmp_path, _cut(kind, 100, True), _cut(kind, 130, False))
    # Nothing arrives before, and all 10 after for 30 more.
    assert pair["added_mean_delivery"]["value"].amount == 10
    assert pair[PRICE]["value"] == 3


def test_a_recipe_that_raises_a_line_keeps_the_law(tmp_path):
    recipes = [
        ({"augment": {"links": [{"match": {"ends": ["A", "B"]}, "factor": factor}]}},)
        for factor in (5, 10)
    ]
    law = _policy(links="*", weight_by="metric")
    documents = [_design(100, 1, law) for _ in recipes]
    pair = _added(tmp_path, *documents, recipes=recipes)
    # The line fails in 1/4 * 1/9 of the outcomes and carries 5 more in the others.
    # Another law would not be comparable. Here only the priced equipment is the same.
    assert pair["added_mean_delivery"]["value"].amount == Fraction(35 * 5, 36)
    assert pair[PRICE]["status"] == "no added cost"


def test_the_segments_of_a_chain_are_in_the_law_and_what_it_holds_is_not():
    def law(segments, held=()):
        document = _cut("one more line", 100, True)
        document["physical"]["chain"] = {
            "ends": ["west", "east"],
            "segments": segments,
            "physical": {name: {"ends": ["/west", "/east"]} for name in held},
        }
        return _read(document)

    chain = law(["cut"])
    assert law_difference(chain, law(["cut"], ["port1", "port2"])) is None
    assert law_difference(chain, law(["other"]))


def _road(capex, carriers, picks="road/s1", chain=("road",)):
    """The line of the demand over a chain, and a road that holds carriers."""
    document = _cut("another route", capex, True)
    document["physical"] = {
        "west": {},
        "east": {},
        "road": {"ends": ["west", "east"], "physical": dict.fromkeys(carriers, {})},
        "rail": {"ends": ["west", "east"]},
        "duct": {"segments": list(chain)},
    }
    document["network"]["links"]["main"]["via"] = "duct"
    modes = [{"weight": 1, "failures": [{"physical": picks, "any": "all"}]}]
    document["failures"]["cuts"] = {"modes": modes}
    return document


def test_a_second_carrier_that_keeps_the_road_up_is_another_law(tmp_path):
    # The road falls with its only carrier. With two of them it stays, and so does
    # the line: 10 more for 30 would be a price of 3 for another failure.
    documents = _road(100, ["s1"]), _road(130, ["s1", "s2"])
    assert [_failed_lines(document) for document in documents] == [("main",), ()]
    pair = _added(tmp_path, *documents)
    for field in (PRICE, "added_mean_delivery"):
        assert pair[field]["status"] == "not comparable"
        assert "fail together" in pair[field]["reason"]


def test_what_two_carriers_fail_together_is_in_the_law():
    # Neither carrier fails the road alone. Both do, and the chain over it.
    both = ["road/s1", "road/s2"]
    chained = _road(100, ["s1", "s2"], both)
    apart = _road(100, ["s1", "s2"], both, ["rail"])
    third = _road(100, ["s1", "s2", "s3"], both)
    found = [_failed_lines(document) for document in (chained, apart, third)]
    assert found == [("main",), (), ()]
    for other in (apart, third):
        assert law_difference(_read(chained), _read(other))
    # A carrier in a conduit that no failure reaches is the design.
    free = _road(100, ["s1", "s2"], both)
    free["physical"]["rail"]["physical"] = {"s9": {}}
    assert law_difference(_read(chained), _read(free)) is None


@pytest.mark.parametrize("picks", [["west/x", "road/s1"], ["west/x"]])
def test_a_cable_that_ends_in_another_place_is_another_law(tmp_path, picks):
    # The road falls if the failed place ends the carriers that do not fail by
    # themselves. The lines and the devices stay where they are.
    def design(capex, places):
        document = _road(capex, places, picks)
        document["physical"]["west"] = {"physical": {"x": {}, "y": {}}}
        for name, place in places.items():
            ends = [f"/west/{place}", "/east"]
            document["physical"]["road"]["physical"][name] = {"ends": ends}
        return document

    first = {"s1": "y", "s2": "x"} if len(picks) == 2 else {"s1": "x"}
    other = {"s1": "x", "s2": "y"} if len(picks) == 2 else {"s1": "y"}
    documents = design(100, first), design(130, other)
    assert [_failed_lines(document) for document in documents] == [("main",), ()]
    pair = _added(tmp_path, *documents)
    for field in (PRICE, "added_mean_delivery"):
        assert "fail together" in pair[field]["reason"]


@pytest.mark.parametrize("seed", range(100))
def test_one_law_of_nested_groups_has_one_set_of_outcomes(seed):
    rng = random.Random(seed)

    def groups():
        def group(depth):
            found = {"links": rng.sample(["main", "idle"], rng.randint(1, 2))}
            if rng.random() < 0.6:
                found["failure"] = {}
            if depth and rng.random() < 0.7:
                found["domains"] = {"inner": group(depth - 1)}
            return found

        return {"one": group(2), "two": group(1)}

    def modes():
        picks = [{"links": "idle", "any": 1}, {"domains": "one", "any": 1}]
        chosen = rng.sample(picks, rng.randint(1, 2))
        return [{"weight": 1, "failures": [pick]} for pick in chosen]

    base = [groups(), modes(), rng.random() < 0.7]
    read, outcomes = (f(_grouped(100, *base)) for f in (_read, _outcomes))
    assert law_difference(read, _read(_grouped(130, *deepcopy(base)))) is None
    for i, other in enumerate((groups, groups, groups, modes)):
        changed = list(base)
        changed[i // 3] = other()
        document = _grouped(130, *changed)
        if law_difference(read, _read(document)) is None:
            assert _outcomes(document) == outcomes
    turned = _grouped(130, *base[:2], not base[2])
    assert law_difference(read, _read(turned))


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


def _with_variables(rng, law):
    """The same law with variables for some of its values."""
    law, variables = deepcopy(law), {}

    def variable(value):
        name = f"v{len(variables)}"
        variables[name] = value
        return f"${name}"

    for mode in law["modes"]:
        mode["weight"] = variable(mode["weight"])
        for body in mode["failures"]:
            for field in ("any", "probability", "effect"):
                if field in body and rng.random() < 0.7:
                    body[field] = variable(body[field])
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
    same = _with_group(*_with_variables(rng, law))
    assert law_difference(read, _read(same)) is None
    assert _outcomes(same) == outcomes
    for other in map(_with_group, _changes(law)):
        assert law_difference(read, _read(other))
