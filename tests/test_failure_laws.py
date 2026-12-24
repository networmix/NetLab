"""Failure laws compare by what they do, and a price needs one law on both sides."""

from __future__ import annotations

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
        "(drop), only the second",
    ),
    "effect": ({"law": _policy(effect="drop")}, {}, "(drop), only the second"),
    "effect of the mode": (
        {"law": _policy(mode={"effect": "drop"})},
        {},
        "(drop), only the second",
    ),
    "weight": ({}, {"law": _policy(fail=2)}, "in 1/4 and 2/5 of the draws"),
    "weight by a variable": (
        {"law": _policy(fail="$risk"), "vars": {"risk": 1}},
        {"law": _policy(fail="$risk"), "vars": {"risk": 2}},
        "in 1/4 and 2/5 of the draws",
    ),
    "selection": ({}, {"law": _policy(links="upper")}, "any 1 of links upper"),
    "condition by a variable": (
        {"law": _policy(links="*", match={"metric": "$m"}), "vars": {"m": 4}},
        {"law": _policy(links="*", match={"metric": "$m"}), "vars": {"m": 1}},
        'match {"metric": 4}',
    ),
    "count": (
        {"law": _policy(links="*")},
        {"law": _policy(links="*", any=2)},
        "only the second fails any 2 of links *",
    ),
    "groups": (
        {"law": _policy() | {"expand_groups": True}},
        {},
        "also fails the groups",
    ),
}


def _documents(old, new):
    pair = []
    for changes, size in ((old, {}), (new, {"capex": 124, "capacity": 9})):
        document = _design(**size, law=changes.get("law"))
        document["vars"] = changes.get("vars", {})
        document["rules"] = [{"links": "direct", "set": {"attrs.risk": 1}}]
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
def test_each_line_fails_as_often_in_a_design_with_more_of_them(tmp_path, recorded):
    documents = [_design(), _design(124, 9)]
    documents[1]["network"]["links"]["spare"] = {
        "ends": ["A", "B"],
        "capacity": 10,
        "metric": 12,
    }
    laws = _built(documents, [{"line": {"links": "*", "any": 1}}])
    weights = [[mode["weight"] for mode in laws[i].policy["modes"]] for i in (0, 1)]
    assert weights == [[3, 1], [4, 0]]
    pair = _added(tmp_path, *documents, laws if recorded else None)
    # Each line fails in one draw of four. Only the direct one changes the delivery:
    # 1/4 * 10 + 3/4 * 5 before and 1/4 * 10 + 3/4 * 9 after.
    assert pair["added_mean_delivery"]["value"].amount == 3
    assert pair[PRICE]["value"] == 8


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


def _law(law, variables=None):
    document = _design(law=law)
    document["vars"] = variables or {}
    document["domains"]["together"] = {"links": ["upper", "lower"], "failure": {}}
    return read_law(netlab_model.build_model(document), "cuts")


def _some_law(rng):
    """A random law of one to four modes, with one or two sets in each."""

    def cut():
        section, names = rng.choice(
            [("links", ["direct", "upper", "lower"]), ("nodes", ["A", "B", "C"])]
        )
        chosen = rng.sample(names, rng.randint(1, 3))
        body = {section: chosen}
        if rng.random() < 0.5:
            body["any"] = rng.randint(1, len(chosen))
        else:
            body["probability"] = rng.choice([0.125, 0.25, 0.5])
        if section == "links" and rng.random() < 0.3:
            body["match"] = {"metric": [1, 4]}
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
            if "match" in body:
                body["match"] = {"metric": [4.0, variable(1)]}
        if len(effects) == 1 and mode["failures"] and rng.random() < 0.5:
            for body in mode["failures"]:
                body.pop("effect", None)
            mode["effect"] = variable(effects.pop())
        rng.shuffle(mode["failures"])
    rng.shuffle(law["modes"])
    return law, variables


def _changes(law):
    """One law per kind of change of the first mode, or of the groups."""

    def changed(change):
        other = deepcopy(law)
        change(other["modes"][0], other["modes"][0]["failures"][0])
        return other

    def effect(mode, body):
        body["effect"] = "down" if body.get("effect") == "drop" else "drop"

    def select(mode, body):
        body.pop("match", None)
        section, others = ("nodes", "ABC") if "links" in body else ("links", LINKS)
        body.pop("links", None)
        body.pop("nodes", None)
        body[section] = list(others)

    def weight(mode, body):
        mode["weight"] += 1

    def pick(mode, body):
        body.pop("any", None)
        body["probability"] = 0.375

    yield from map(changed, (effect, select, weight, pick))
    yield deepcopy(law) | {"expand_groups": not law.get("expand_groups", False)}


LINKS = ("direct", "upper", "lower")


@pytest.mark.parametrize("seed", range(40))
def test_words_never_change_a_law_and_what_it_does_always_does(seed):
    rng = random.Random(seed)
    law = _some_law(rng)
    read = _law(law)
    same = _law(*_reworded(rng, law))
    assert law_difference(read, same) is None
    assert read == same or read["modes"] == same["modes"]
    for other in _changes(law):
        difference = law_difference(read, _law(other))
        assert difference, other
        assert law_difference(_law(other), read)
