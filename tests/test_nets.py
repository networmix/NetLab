"""Random networks give what a second count from the document gives."""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
from functools import partial
from pathlib import Path

import pytest

from netlab import _bottleneck, _diff_answers, results

from . import nets
from .nets import explore, limits, networks
from .nets.cuts import Cuts
from .nets.fields import language, not_written, written
from .nets.limit_checks import Limited
from .nets.reference import Network
from .nets.shrink import _candidates, shrink
from .nets.worker import Worker, _result

nm = pytest.importorskip("netlab_model")


@pytest.mark.parametrize(
    ("first_seed", "minimum"),
    # Each pair of batches requires at least 15 comparisons of each kind.
    # Exchange the batches starting at 20 and 240 so every local floor has
    # room below the observed counts. The same 320 seeds are run.
    [
        (0, 10),
        (240, 5),
        (40, 7),
        (60, 8),
        (80, 8),
        (100, 7),
        (120, 8),
        (140, 7),
        (160, 7),
        (180, 8),
        (200, 7),
        (220, 8),
        (20, 8),
        (260, 7),
        (280, 8),
        (300, 7),
    ],
)
def test_failures_and_time_agree_with_the_count(first_seed, minimum, tmp_path):
    found = explore("failures", first_seed, 20, 100, tmp_path, shorten=True)

    assert found.failure is None, json.dumps(found.failure, indent=2)
    assert found.counts["ok"] == 20
    for name in ("price", "placed", "timed"):
        assert found.counts[f"compared {name}"] >= minimum, found.counts


@pytest.mark.parametrize("part", range(4))
def test_the_largest_scale_and_its_boundary_agree_with_the_cuts(part, tmp_path):
    found = explore("limits", part * 100, 100, 100, tmp_path, shorten=True)

    assert found.failure is None, json.dumps(found.failure, indent=2)
    assert found.counts["ok"] == 100
    for name in ("established", "ruled out"):
        assert found.counts[f"compared {name}"] >= 40


def test_saved_runs_are_compared_as_the_search_compares_them(tmp_path):
    from netlab import ModelJob, diff, run_jobs
    from netlab._diff_answers import compare_answers

    from .nets.checks import Answered

    case = networks.failures(random.Random(5))
    jobs, rows = [], []
    for name in ("document", "edited"):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "model.json").write_text(json.dumps(case[name]))
        output = folder / f"{name}.run.json"
        jobs.append(ModelJob(name, folder / "model.json", output, workers=1))
        rows.append(Answered(case[name]).row)
    run_jobs(jobs, processes=1)

    (group,) = diff(tmp_path / "document", tmp_path / "edited")["groups"]

    assert group["pairs"][0]["answers"] == compare_answers(*rows)


@pytest.mark.timeout(120)
def test_every_field_is_written_or_has_a_reason():
    found = set[str]()
    for seed in range(500):
        case = networks.failures(random.Random(seed))
        for name in ("document", "edited", "rewritten"):
            found |= written(case[name])
        found |= written(limits.limits(random.Random(seed))["document"])
    reasons = not_written()

    assert language() - found == reasons.keys()


def test_the_documents_stay_in_their_limits():
    sizes = networks.LIMITS
    for seed in range(300):
        case = networks.failures(random.Random(seed))
        for name in ("document", "edited", "rewritten"):
            document = case[name]
            network, question = Network(document), document["questions"]["timed"]
            assert len(network.nodes) <= sizes["nodes"]
            assert len(network.links) <= sizes["links"]
            assert len(network.physical) <= sizes["physical"]
            assert len(network.law("cut")) <= sizes["outcomes"]
            assert question["horizon"] <= sizes["horizon"]
            assert question.get("iterations", 0) <= sizes["iterations"]


def test_the_networks_with_limits_stay_in_theirs():
    for seed in range(300):
        case = limits.limits(random.Random(seed))
        for name in ("document", "renamed"):
            document = case[name]
            assert len(document["network"]["nodes"]) <= limits.LIMITS["nodes"]
            assert len(document["network"]["links"]) <= limits.LIMITS["links"]
            assert len(document["demands"]) <= limits.LIMITS["demands"]


# A road of two carriers falls when both fall. Weights 3 and 1 choose the one that is
# down all the time, and an outage takes the second from 2 to 6.
OVERLAP = {
    "units": {"rate": "Gb/s", "resolution": 1, "time": "s"},
    "network": {
        "nodes": {
            name: {
                **{"location": place, "detection_time": 0, "fib_update_time": 0},
                **{"local_repair": False, "switchover": False},
            }
            for name, place in (("a", "west"), ("b", "east"))
        },
        "links": {"main": {"ends": ["a", "b"], "capacity": 10, "via": "duct"}},
    },
    "physical": {
        "west": {},
        "east": {},
        "road": {
            "ends": ["west", "east"],
            "physical": {
                "s1": {"ends": ["/west", "/east"], "attrs.risk": 3},
                "s2": {"ends": ["/west", "/east"], "attrs.risk": 1},
            },
        },
        "duct": {"segments": ["road"]},
    },
    "domains": {
        "net": {
            "nodes": "**",
            "spf_delay": 0,
            "forwarding": {"routing": "shortest_paths", "admission": "none"},
        }
    },
    "demands": {"d": {"source": "a", "destination": "b", "rate": 10}},
    "failures": {
        "one": {
            "physical": ["road/s1", "road/s2"],
            "any": 1,
            "weight_by": "attrs.risk",
        },
        "fixed": {"physical": ["road/s2"], "any": "all"},
        "cut": {"modes": [{"weight": 1, "failures": ["one"]}]},
    },
    "questions": {
        "placed": {"type": "placement", "demands": "**", "failures": "cut"},
        "timed": {
            **{"type": "loss_over_time", "demands": "**", "horizon": 10},
            "failures": "cut",
            "outages": [{"failures": "fixed", "start": 2, "end": 6}],
        },
    },
}


def test_the_count_by_hand_of_two_failures_that_overlap_in_time():
    network = Network(OVERLAP)
    losses = {
        next(iter(picks)).address: (chance, network.lost_in_time(OVERLAP_TIME, picks))
        for picks, chance in network.law("cut")
    }

    # With s1 down the road falls for four seconds: 10 x 4. With s2 it never falls.
    assert {k: (str(c), str(v)) for k, (c, v) in losses.items()} == {
        "road/s1": ("3/4", "40"),
        "road/s2": ("1/4", "0"),
    }
    with Worker("failures") as worker:
        assert worker.run({"document": OVERLAP})["status"] == "ok"


OVERLAP_TIME = OVERLAP["questions"]["timed"]


def test_the_count_accepts_repeated_draws_without_a_failure_clock():
    document = deepcopy(OVERLAP)
    document["failures"]["one"] = {"physical": "road/s1"}
    document["questions"]["timed"].update(iterations=3, seed=1)
    result = _result("failures", {"document": document})
    assert result["status"] == "ok", result


def test_a_chance_that_moves_between_equal_failures_needs_no_warning():
    from netlab._diff_answers import compare_answers

    from .nets.checks import Answered, check_pair

    def warnings(together):
        """Both carriers become equally likely: 3/4 and 1/4 before, 1/2 each after."""
        case = deepcopy(OVERLAP)
        del case["questions"]["timed"]["outages"]
        case["physical"]["duct"]["segments"] = ["road/s1"]
        if together:
            for name, risk in (("g1", 3), ("g2", 1)):
                case["domains"][name] = {
                    "physical": ["road/s1", "road/s2"],
                    "attrs.risk": risk,
                }
            case["failures"]["one"] = {
                "domains": ["g1", "g2"],
                "any": 1,
                "weight_by": "attrs.risk",
            }
        edited = deepcopy(case)
        target = (
            edited["domains"]["g1"]
            if together
            else edited["physical"]["road"]["physical"]["s1"]
        )
        target["attrs.risk"] = 1
        before, after = Answered(case), Answered(edited)
        before.check()
        after.check()
        assert "placed" in check_pair(before, after)
        rows = compare_answers(before.row, after.row)
        return next(row["warnings"] for row in rows if row["question"] == "placed")

    # Both domains fail the same carriers. A failure of one carrier differs from the other.
    assert warnings(True) == []
    assert any("probability weights changed" in text for text in warnings(False))


# Two places send 4e15 each into C and have 1e16 and 1e16 + 1 of room, so B, with one
# unit less, is the nearest boundary. A line inside C stops the network at 1.
_WIDE = 5 * 10**15
NEAREST = {
    "units": {"rate": "Gb/s", "resolution": 1},
    "physical": {"A": {}, "B": {}, "C": {}},
    "network": {
        "nodes": {
            name: {"location": place}
            for name, place in {"a": "A", "b": "B", "x": "C", "y": "C"}.items()
        },
        "links": {
            "a1": {"ends": ["a", "x"], "capacity": _WIDE},
            "a2": {"ends": ["a", "x"], "capacity": _WIDE + 1},
            "b1": {"ends": ["b", "x"], "capacity": _WIDE},
            "b2": {"ends": ["b", "x"], "capacity": _WIDE},
            "inside": {"ends": ["x", "y"], "capacity": 1},
        },
    },
    "domains": {"net": {"nodes": "**", "forwarding": {"routing": "shortest_paths"}}},
    "demands": {
        "a": {"source": ["a"], "destination": ["x"], "rate": 4 * 10**15},
        "b": {"source": ["b"], "destination": ["x"], "rate": 4 * 10**15},
        "local": {"source": ["x"], "destination": ["y"], "rate": 1},
    },
    "questions": {
        "most": {"type": "max_scale", "demands": "**", "resolution": 1},
        "flow": {"type": "max_flow", "source": ["a"], "destination": ["b"]},
    },
}


def test_the_cuts_by_hand_of_a_network_that_one_unit_decides():
    cuts = Cuts(NEAREST)
    a, b = (cuts.within([place]) for place in "AB")

    assert (cuts.room(a), cuts.room(b)) == (10**16 + 1, 10**16)
    assert cuts.needed(b, Fraction(2)) == 8 * 10**15
    # 8e15 fits in 1e16 at 2, and 12e15 does not at 3.
    assert (cuts.last(a, Fraction(1)), cuts.last(b, Fraction(1))) == (2, 2)
    # Only the line inside C reaches y.
    assert cuts.last(frozenset("abx"), Fraction(1)) == 1
    assert cuts.last(cuts.within(["C"]), Fraction(1)) is None
    # From a everything goes through x to b.
    assert cuts.largest_flow(["a"], ["b"]) == 10**16
    assert Limited(NEAREST).check() == "ruled out"


def test_the_units_of_a_demand_by_hand():
    document = deepcopy(NEAREST)
    pairs = {"source": ["b", "a"], "destination": ["y", "x"], "mode": "pairwise"}
    document["demands"] = {"d": pairs | {"rate": 1.5, "scale": 1.5}}

    offers = Cuts(document).offers(Fraction(2))

    # 1.5 x 1.5 x 2 = 4.5 rounds up to 5: the first of the four pairs gets the rest.
    assert [(*map(min, (s, t)), units) for s, t, units in offers] == [
        ("a", "x", 2),
        ("a", "y", 1),
        ("b", "x", 1),
        ("b", "y", 1),
    ]


def _shares_in_floats(monkeypatch):
    """The numbers of units are rounded as one unit in 1e16 is."""
    monkeypatch.setattr(_bottleneck, "_kind", lambda *_: float)


def _rounded_down(monkeypatch):
    monkeypatch.setattr(_bottleneck, "ceil", math.floor)


def _never_exact(monkeypatch):
    """The quick search alone, which proves nothing."""
    monkeypatch.setattr(_bottleneck._Search, "exact", lambda *_: (None, False))


def _smaller_flow(monkeypatch):
    pairs = results.Case.pairs.fget

    def less(case):
        (pair,) = pairs(case)
        value = pair.flow
        if value.amount < 10**15:
            return (pair,)
        return (replace(pair, flow=replace(value, amount=value.amount - 1)),)

    monkeypatch.setattr(results.Case, "pairs", property(less))


def _zero_for_none(monkeypatch):
    scale = results.Case.scale.fget
    monkeypatch.setattr(
        results.Case, "scale", property(lambda case: scale(case) or Fraction(0))
    )


def _changed_flow(monkeypatch, change):
    pairs = results.Case.pairs.fget
    monkeypatch.setattr(
        results.Case, "pairs", property(lambda case: tuple(map(change, pairs(case))))
    )


def _opposite_flow(monkeypatch):
    _changed_flow(
        monkeypatch,
        lambda pair: replace(
            pair, sources=pair.destinations, destinations=pair.sources
        ),
    )


def _flow_in_other_units(monkeypatch):
    _changed_flow(
        monkeypatch, lambda pair: replace(pair, flow=replace(pair.flow, unit="Mb/s"))
    )


def _changed_boundary(monkeypatch, change):
    bottleneck = _bottleneck.bottleneck

    def changed(case):
        view = deepcopy(bottleneck(case))
        if view is not None:
            change(view)
        return view

    monkeypatch.setattr(_bottleneck, "bottleneck", changed)


def _established_nothing(monkeypatch):
    def change(view):
        if view["reason"] == "no-boundary-found":
            view["status"] = "established"

    _changed_boundary(monkeypatch, change)


def _reason_beside_a_boundary(monkeypatch):
    def change(view):
        if view["status"] == "established":
            view["reason"] = "boundaries-ruled-out"

    _changed_boundary(monkeypatch, change)


def _turned_corridors(monkeypatch):
    def change(view):
        for corridor in (view["boundary"] or {"corridors": []})["corridors"]:
            corridor["ends"].reverse()
            corridor["refs"].reverse()

    _changed_boundary(monkeypatch, change)


def _swapped_corridors(monkeypatch):
    """Two corridors show the capacity of each other, so their sum is right."""

    def change(view):
        if view["boundary"] and len(rows := view["boundary"]["corridors"]) > 1:
            first, second = rows[0], rows[1]
            first["capacity"], second["capacity"] = (
                second["capacity"],
                first["capacity"],
            )

    _changed_boundary(monkeypatch, change)


@pytest.mark.parametrize(
    ("broken", "check"),
    [
        (_shares_in_floats, "a place with a smaller share"),
        (_rounded_down, "needed"),
        (_never_exact, "left open"),
        (_smaller_flow, "largest flow"),
        (_zero_for_none, "no scale is not zero"),
        (_opposite_flow, "ends of the flow"),
        (_flow_in_other_units, "largest flow"),
        (_established_nothing, "nothing to name"),
        (_reason_beside_a_boundary, "status and reason"),
        (_turned_corridors, "corridors"),
        (_swapped_corridors, "corridors"),
    ],
)
def test_the_search_sees_a_wrong_limit(monkeypatch, broken, check):
    broken(monkeypatch)

    assert _first_wrong(400, "limits") == check


# The one shortest path from a to b has room for 2. A longer one over c has more, so no
# cut refutes the scale 2, at which the demand asks for 3.
DETOUR = {
    "units": {"rate": "Gb/s", "resolution": 1},
    "network": {
        "nodes": {"a": {}, "b": {}, "c": {}},
        "links": {
            "ab": {"ends": ["a", "b"], "capacity": 2},
            "ac": {"ends": ["a", "c"], "capacity": 9},
            "cb": {"ends": ["c", "b"], "capacity": 9},
        },
    },
    "domains": {"net": {"nodes": "**", "forwarding": {"routing": "shortest_paths"}}},
    "demands": {"d": {"source": ["a"], "destination": ["b"], "rate": 1.5}},
    "questions": {
        "most": {"type": "max_scale", "demands": "**", "resolution": 1},
        "flow": {"type": "max_flow", "source": ["a"], "destination": ["b"]},
    },
}


def test_the_shortest_paths_by_hand():
    cuts = Cuts(DETOUR)
    # The lines are ab, ba, ac, ca, cb and bc.
    assert cuts.shortest(Fraction(1)) == ([2, 0, 0, 0, 0, 0], True)
    assert cuts.shortest(Fraction(2)) == ([3, 0, 0, 0, 0, 0], True)
    # Two equal lines from a to c share a flow, and only cb carries all of it.
    document = deepcopy(DETOUR)
    lines = document["network"]["links"]
    lines["ab"]["metric"], lines["ac2"] = 3, dict(lines["ac"])
    assert Cuts(document).shortest(Fraction(2)) == ([0, 0, 0, 0, 3, 0, 0, 0], False)


@pytest.mark.parametrize("steps", [1, -1])
@pytest.mark.parametrize("paths", [True, False], ids=["paths", "placement"])
def test_a_scale_that_no_cut_refutes_is_seen(monkeypatch, steps, paths):
    """By the shortest paths, and without them by what a placement delivers."""
    document = deepcopy(DETOUR)
    if steps < 0:
        document["network"]["links"]["ab"]["capacity"] = 3
    assert _result("limits", {"document": document})["status"] == "ok"
    scale = results.Case.scale.fget
    monkeypatch.setattr(
        results.Case, "scale", property(lambda case: scale(case) + steps)
    )
    if paths:
        monkeypatch.setattr(Limited, "check_delivery", lambda *_: None)
    else:
        monkeypatch.setattr(Cuts, "fits", lambda *_: True)
        monkeypatch.setattr(Cuts, "shortest", lambda *_: ([], False))

    expected = {
        (1, True): "scale over the shortest paths",
        (-1, True): "the next step fits its paths",
    }.get((steps, paths), "all is delivered")
    assert _result("limits", {"document": document})["check"] == expected


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("part", ["failures", "limits"])
@pytest.mark.timeout(120)
def test_no_change_that_shortens_a_case_blames_a_right_answer(part, seed):
    """A small case is invalid, or its answers are right: nothing was broken here."""
    rng, counts = random.Random(seed), Counter()
    case = networks.PARTS[part](random.Random(f"{part}:{seed}"))
    for _ in range(36):
        smaller = deepcopy(case)
        try:
            rng.choice(list(_candidates(case)))(smaller)
            networks.follow(smaller)
        except (KeyError, TypeError, AttributeError, ValueError):
            continue
        result = _result(part, smaller)
        counts[result["status"]] += 1
        # NetLab refuses a question that lost what it needs.
        assert result["status"] != "failed" or result["check"] == "answer", result
        if result["status"] == "ok":
            case = smaller
        if counts.total() == 12:
            break
    assert counts.total() == 12
    assert counts["ok"] >= 4


def test_a_loss_that_shares_round_is_not_blamed_on_netlab(monkeypatch, tmp_path):
    """One unit less, only at the full rate. A smaller rate would be split unevenly."""
    rate = 2
    document = deepcopy(OVERLAP)
    document["demands"]["d"]["rate"] = rate
    main = document["network"]["links"]["main"]
    document["network"]["links"]["parallel"] = deepcopy(main)
    monkeypatch.setitem(networks.PARTS, "failures", lambda _: {"document": document})
    delivered = results.Case.delivered.fget

    def less(case):
        found = delivered(case)
        if case.weight and case.offered["d"].amount == rate:
            if amount := found["d"].amount:
                return {"d": replace(found["d"], amount=amount - 1)}
        return found

    monkeypatch.setattr(results.Case, "delivered", property(less))
    monkeypatch.setattr(nets, "Worker", _Here)
    rounded = deepcopy(document)
    rounded["demands"]["d"]["rate"] = 1
    assert _result("failures", {"document": rounded}) == {
        "status": "refused",
        "check": "a share that is rounded",
    }
    found = explore("failures", 2, 1, 100, tmp_path, shorten=True).failure

    assert found["check"] == found["shortened"]["check"] == "placed loss"
    case = json.loads(Path(found["case"]).read_text())
    assert case["document"]["units"]["resolution"] == 1
    assert case["document"] != document
    monkeypatch.undo()
    assert _result("failures", case)["status"] == "ok"


def _first_wrong(cases, part="failures"):
    """The first of these cases that the checks refuse, and the check that did."""
    for seed in range(cases):
        case = networks.PARTS[part](random.Random(f"{part}:{seed}"))
        if (result := _result(part, case))["status"] != "ok":
            return result["check"]
    return None


def _swapped_losses(monkeypatch):
    """Of equally likely cases each shows the delivery of the next."""
    delivered = results.Case.delivered.fget

    def swapped(case):
        chances = [Fraction(x["chance"]) for x in case._study["cases"]]
        same = [i for i, x in enumerate(chances) if x and x == chances[case.index]]
        if len(same) > 1:
            place = same.index(case.index) + 1
            case = replace(case, _index=same[place % len(same)])
        return delivered(case)

    monkeypatch.setattr(results.Case, "delivered", property(swapped))


def _swapped_weights(monkeypatch):
    weight = results.TimeRun.weight.fget
    other = {Fraction(3, 4): Fraction(1, 4), Fraction(1, 4): Fraction(3, 4)}

    def swapped(run):
        return other.get(weight(run), weight(run))

    monkeypatch.setattr(results.TimeRun, "weight", property(swapped))


def _less_loss(monkeypatch):
    """One unit of the traffic lost in time is not told."""
    lost = results.TimeRun.lost.fget

    def less(run):
        value = lost(run)
        return replace(value, amount=value.amount - 1) if value.amount else value

    monkeypatch.setattr(results.TimeRun, "lost", property(less))


def _turned_difference(monkeypatch):
    reading = _diff_answers.reading

    def turned(before, after, reason=None):
        delta = reading(after, before, reason)["delta"]
        return reading(before, after, reason) | {"delta": delta}

    monkeypatch.setattr(_diff_answers, "reading", turned)


def _refused_difference(monkeypatch):
    """The refusal of a comparison leaves the difference in place."""
    reading = _diff_answers.reading

    def kept(before, after, reason=None):
        return reading(before, after) | {"reason": reason}

    monkeypatch.setattr(_diff_answers, "reading", kept)


def _other_modes(monkeypatch, **fields):
    build = nm.build_model

    def changed(document, *args, **options):
        other = deepcopy(document)
        for mode in other["failures"]["cut"]["modes"]:
            mode.update({name: value(mode) for name, value in fields.items()})
        return build(other, *args, **options)

    monkeypatch.setattr(nm, "build_model", changed)


def _no_drop(monkeypatch):
    _other_modes(monkeypatch, effect=lambda mode: "down")


def _equal_modes(monkeypatch):
    _other_modes(monkeypatch, weight=lambda mode: int(mode["weight"] > 0))


def _empty_domain_failure(monkeypatch):
    """A selected domain fails without taking its members down."""
    shared = nm.FailureEffects.shared

    def alone(self, elements):
        return shared(self, (item for item in elements if item[0] != "domains"))

    monkeypatch.setattr(nm.FailureEffects, "shared", alone)


def _hidden_drops(monkeypatch):
    """An answer does not tell which lines discard traffic."""
    case = results.Case._case.fget

    def without(self):
        data = case(self)
        return data | {"drop": data["drop"] | {"links": []}}

    monkeypatch.setattr(results.Case, "_case", property(without))


def _joined_draws(monkeypatch):
    """Equal draws become one run with their weight."""
    study_of = results._time_study

    def joined(*args, **options):
        study = study_of(*args, **options)
        control = [run for run in study.runs if not run.weight]
        drawn = [run for run in study.runs if run.weight]
        if study.iterations != 3 or len({run.index for run in drawn}) != 1:
            return study
        row = drawn[0]._row
        one = replace(drawn[0], _row=row | {"case": row["case"] | {"count": 3}})
        return replace(study, runs=(*control, one))

    monkeypatch.setattr(results, "_time_study", joined)


def _changed_answers(monkeypatch, change):
    compare = _diff_answers.compare_answers
    monkeypatch.setattr(
        _diff_answers,
        "compare_answers",
        lambda *args: [row | change(row) for row in compare(*args)],
    )


def _no_cases(monkeypatch):
    _changed_answers(monkeypatch, lambda row: {"cases": []})


def _changed_share(monkeypatch, change):
    def changed(row):
        first, *others = row["cases"] or [None]
        if first is None or "lost_share" not in first["metrics"]:
            return {}
        metrics = change(dict(first["metrics"]))
        return {"cases": [first | {"metrics": metrics}, *others]}

    _changed_answers(monkeypatch, changed)


def _no_share(monkeypatch):
    """The first case does not say which share of its traffic it loses."""
    _changed_share(
        monkeypatch, lambda x: {k: v for k, v in x.items() if k != "lost_share"}
    )


def _share_of_nothing(monkeypatch):
    """Both sides lose traffic, and the share says none."""
    zero = {"exact": "0"}
    share = {"before": zero, "after": zero, "delta": zero, "reason": None}
    _changed_share(monkeypatch, lambda x: x | {"lost_share": share})


def _no_demands(monkeypatch):
    _changed_answers(monkeypatch, lambda row: {"lost_by_demand": {}})


def _no_mean(monkeypatch):
    def fewer(row):
        names = row["metrics"].keys() - {"mean.delivered"}
        return {"metrics": {name: row["metrics"][name] for name in names}}

    _changed_answers(monkeypatch, fewer)


def _silent_difference(monkeypatch):
    """A difference that is not zero is left out of the reading."""
    reading = _diff_answers.reading

    def silent(*args):
        found = reading(*args)
        if found["delta"] and Fraction(found["delta"]["exact"]):
            del found["delta"]
        return found

    monkeypatch.setattr(_diff_answers, "reading", silent)


@pytest.mark.parametrize(
    ("broken", "check", "seed"),
    # Witnesses from Random(f"failures:{seed}") for seeds 0 through 99,
    # with one planted mistake at a time.
    [
        (_swapped_losses, "placed loss", 0),
        (_swapped_weights, "timed weights", 0),
        (_less_loss, "timed loss", 0),
        (_turned_difference, "difference", 42),
        (_refused_difference, "difference without a comparison", 0),
        (_no_drop, "chances", 0),
        (_equal_modes, "chances", 0),
        (_empty_domain_failure, "spread", 0),
        (_hidden_drops, "answered state", 0),
        (_joined_draws, "weight of a draw", 1),
        (_no_cases, "compared cases", 0),
        (_no_share, "compared cases", 0),
        (_share_of_nothing, "compared cases", 0),
        (_no_demands, "compared demands", 0),
        (_no_mean, "compared readings", 0),
        (_silent_difference, "parts of a reading", 42),
    ],
)
def test_the_search_sees_an_answer_that_is_wrong_in_one_place(
    monkeypatch, broken, check, seed
):
    case = networks.failures(random.Random(f"failures:{seed}"))
    assert _result("failures", deepcopy(case))["status"] == "ok"

    broken(monkeypatch)
    found = _result("failures", case)
    assert (found["status"], found.get("check")) == ("failed", check), found


class _Here:
    """The checks in this process, where the packages are broken."""

    def __init__(self, part):
        self.run = partial(_result, part)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass


def _shortening_case(rng):
    """Keep the geography and two outage schedules around a small working path."""
    original = networks.failures(rng)
    document = original["document"]
    network = document["network"]
    nodes = network["nodes"]
    nodes["n"] = {key: value for key, value in nodes["m"].items() if key != "location"}
    network["links"] = {
        name: network["links"][name] | {"capacity": 2} for name in ("in", "out")
    }
    document["demands"]["d"]["rate"] = 2
    document["domains"] = {"net": document["domains"]["net"]}
    document["failures"] = {
        "three": {"nodes": ["m"]},
        "four": {"nodes": ["n"]},
        "cut": {"modes": [{"weight": 1, "failures": []}]},
    }
    timed = document["questions"]["timed"]
    document["questions"]["timed"] = {
        key: timed[key] for key in ("type", "demands", "horizon", "outages")
    }
    case = {"document": document, "rewritten": {}, "writing": original["writing"]}
    networks.follow(case)
    return case


@pytest.mark.parametrize("seed", [0, 4])
def test_a_shortened_case_still_shows_the_first_error(monkeypatch, tmp_path, seed):
    incompatible = _diff_answers._incompatible

    def refused(before, after):
        """Two outages at different times are never compared."""
        outages = before["details"].get("outages", ())
        if len({str(outage["interval"]) for outage in outages}) > 1:
            return "several outages"
        return incompatible(before, after)

    monkeypatch.setattr(_diff_answers, "_incompatible", refused)
    monkeypatch.setitem(networks.PARTS, "failures", _shortening_case)
    monkeypatch.setattr(nets, "Worker", _Here)
    found = explore("failures", seed, 1, 100, tmp_path, shorten=True).failure

    assert found is not None, "the two outages must fail the rewrite check"
    assert (found["check"], found["facts"]["reason"]) == (
        "rewritten reason",
        "'several outages'",
    )
    assert (found["shortened"]["check"], found["shortened"]["facts"]["reason"]) == (
        found["check"],
        found["facts"]["reason"],
    )
    case = json.loads(Path(found["case"]).read_text())
    full = json.loads(Path(found["case"]).with_suffix(".full.json").read_text())
    assert len(json.dumps(case)) < len(json.dumps(full)) / 3
    assert len(case["document"]["questions"]["timed"]["outages"]) == 2
    monkeypatch.undo()
    # The rewritten network is still the same one: a comparison that works takes both.
    assert _result("failures", case)["status"] == "ok"


HALF_A_LINE = """
import sys, time
print("{", end="", flush=True)
time.sleep(30)
"""
A_LATE_ANSWER = """
import time
input()
time.sleep(0.1)
print('{"status": "ok"}', flush=True)
time.sleep(30)
"""
A_CHILD_THAT_STAYS = """
import subprocess, sys, time
held = "import sys, time; sys.stdin.read(1); x = bytearray(80 << 20); time.sleep(30)"
child = subprocess.Popen([sys.executable, "-c", held], stdin=subprocess.PIPE)
print(child.pid, file=open(sys.argv[1], "w"), flush=True)
# The worker is stopped as soon as the child holds its memory, so its pid is written first.
child.stdin.write(b"1")
child.stdin.flush()
time.sleep(30)
"""


def test_a_worker_that_writes_half_an_answer_is_stopped_in_time():
    with Worker("failures", seconds=0.5) as worker:
        worker._start(sys.executable, "-c", HALF_A_LINE)
        start = time.monotonic()
        assert worker._answer(0.5) == {"status": "stopped", "check": "time over 0.5 s"}
        assert time.monotonic() - start < 5


def test_an_answer_after_the_deadline_is_late(monkeypatch):
    with Worker("failures", seconds=0.02) as worker:
        worker._start(sys.executable, "-c", A_LATE_ANSWER)
        time.sleep(1)  # The interpreter has started.
        start = time.monotonic()
        assert worker.run({}) == {"status": "stopped", "check": "time over 0.02 s"}
        # It does not wait for the answer, which takes 0.1 s.
        assert time.monotonic() - start < 0.09
    # A line that was there at once, but that took too long to read, is late too.
    with Worker("failures", seconds=0.02) as worker:
        worker._start(sys.executable, "-c", 'input(); print("{}", flush=True); input()')
        time.sleep(1)
        read = os.read

        def slow(*args):
            time.sleep(0.05)
            return read(*args)

        monkeypatch.setattr(os, "read", slow)
        assert worker.run({})["status"] == "stopped"


@pytest.mark.parametrize("limit", ["time", "memory"])
def test_what_a_worker_starts_is_counted_and_stopped_with_it(tmp_path, limit):
    path = tmp_path / "pid"
    seconds, memory = (2, 1 << 30) if limit == "time" else (30, 80 << 20)
    with Worker("failures", memory=memory) as worker:
        worker._start(sys.executable, "-c", A_CHILD_THAT_STAYS, str(path))
        # The worker alone holds much less than its child.
        assert worker._answer(seconds)["check"].startswith(f"{limit} over")
    child = int(path.read_text())
    for _ in range(100):
        if not _alive(child):
            break
        time.sleep(0.05)
    assert not _alive(child)


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_a_case_over_its_time_or_memory_is_stopped_and_the_next_one_runs():
    case = {"document": OVERLAP}
    with Worker("failures", seconds=0) as worker:
        assert worker.run(case) == {"status": "stopped", "check": "time over 0 s"}
        worker.seconds = 20
        assert worker.run(case)["status"] == "ok"
    with Worker("failures", seconds=0.5) as worker:
        worker._start()
        worker.memory = 1
        assert worker.run(case) == {
            "status": "stopped",
            "check": "memory over 1 bytes",
        }


def test_shrinking_keeps_what_the_failure_needs():
    # The real search starts from a rate of this size.
    many = 360360
    case = {
        "document": {
            "links": {"a": {"capacity": many}, "b": {"capacity": 9}},
            "x": [1],
        },
        "edited": {"links": {"a": {"capacity": many + 1}}},
    }
    tries = 0

    def fails(found):
        nonlocal tries
        tries += 1
        assert tries < 1000, "a number is halved, not counted down"
        links = found["document"].get("links", {})
        return links.get("a", {}).get("capacity", 0) > 6

    assert shrink(case, fails) == {"document": {"links": {"a": {"capacity": 7}}}}
