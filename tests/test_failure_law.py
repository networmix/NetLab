"""Hand-derived failure laws checked through NetLab-Model's own case sampler."""

from __future__ import annotations

from copy import deepcopy
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import pytest
import yaml

from netlab.failure_law import ModeRecord, Rate, build_failure_policies

model = pytest.importorskip("netlab_model")


def _policies(designs, *arguments, **options):
    """Build each design document once and write the row's policies."""
    built = {name: model.build_model(doc) for name, doc in designs.items()}
    return build_failure_policies(built, *arguments, **options)


def _link(a, b, capacity=6400, **extra):
    return {"ends": [a, b], "capacity": capacity, **extra}


def _stub(fabric):
    cable = {"ends": ["/M/D", "/M/P"], "attrs.kind": "metro_cable"}
    pop = {}
    if fabric:
        devices = {
            "leaf": {"count": 2, "attrs.device_budget": 1},
            "spine": {"count": 2, "attrs.device_budget": 3},
        }
        cable["physical"] = {
            "f": {"count": 8, "attrs.kind": "port", "ends": ["/M/D", "/M/P"]}
        }
        ports = [f"M/cable/f[{i}]" for i in range(1, 9)]
        junction = {
            f"w{i}": _link(
                "D/r",
                f"P/leaf[{i}]",
                3200,
                via=dict.fromkeys(ports[(i - 1) * 4 : i * 4], 1),
            )
            for i in (1, 2)
        }
        wires = {f"w{i}": _link(f"P/leaf[{i}]", "T/r", 3200) for i in (1, 2)}
        fabric_links = {
            f"fab{i}{j}": _link(
                f"P/leaf[{i}]", f"P/spine[{j}]", 3200, **{"attrs.kind": "fabric"}
            )
            for i in (1, 2)
            for j in (1, 2)
        }
    else:
        devices = {"core": {"attrs.device_budget": 8}}
        pop["physical"] = {"card": {"count": 2, "attrs.kind": "card"}}
        cable["physical"] = {
            f"f{j}": {
                "count": 4,
                "attrs.kind": "port",
                "ends": ["/M/D", f"/M/P/card[{j}]"],
            }
            for j in (1, 2)
        }
        ports = [f"M/cable/f{j}[{i}]" for j in (1, 2) for i in range(1, 5)]
        junction = {"w1": _link("D/r", "P/core", via=dict.fromkeys(ports, 1))}
        wires = {"w1": _link("P/core", "T/r")}
        fabric_links = {}
    return {
        "units": {"resolution": 1},
        "physical": {
            "M": {"physical": {"D": {}, "P": pop, "cable": cable}},
            "T": {},
            "s1": {"ends": ["M/P", "T"], "length": 10, "attrs.kind": "segment"},
            "s2": {"ends": ["M/P", "T"], "length": 30, "attrs.kind": "segment"},
        },
        "network": {
            "nodes": {
                "D": {"location": "M/D", "nodes": {"r": {}}},
                "P": {"location": "M/P", "nodes": devices},
                "T": {"location": "T", "nodes": {"r": {}}},
            },
            "links": {
                "D-P": {"ends": ["D", "P"], "links": junction},
                "P-T-1": {"ends": ["P", "T"], "via": "s1", "links": wires},
                "P-T-2": {"ends": ["P", "T"], "via": "s2", "links": wires},
                **fabric_links,
            },
        },
        "domains": {
            "net": {"nodes": "**", "forwarding": {"routing": "shortest_paths"}}
        },
        "demands": {"d": {"source": "D/r", "destination": "T/r", "rate": 6400}},
    }


_STUB_MODES = {
    "segment": {
        "physical": "**",
        "match": {"attrs.kind": "segment"},
        "weight_by": "length",
        "any": 1,
    },
    "cable": {"physical": "**", "match": {"attrs.kind": "metro_cable"}, "any": 1},
    "port": {"physical": "**", "match": {"attrs.kind": "port"}, "any": 1},
    "device": {"nodes": "P/**", "any": 1},
    "card": {"physical": "**", "match": {"attrs.kind": "card"}, "any": 1},
    "fabric": {"links": "**", "match": {"attrs.kind": "fabric"}, "any": 4},
}
_STUB_RATES = {
    "segment": Rate(1, "test rate per kilometre"),
    "cable": Rate(5, "test rate per cable"),
    "port": Rate(1, "test rate per port"),
    "device": Rate(10, "test rate per device"),
    "card": Rate(3, "test rate per card"),
    "fabric": Rate(2, "test rate per fabric link"),
}


@pytest.fixture
def stub_row():
    docs = {"router": _stub(False), "fabric": _stub(True)}
    return docs, _policies(
        docs, _STUB_MODES, _STUB_RATES, common_modes=("segment", "cable")
    )


def _request(doc, policy, *, seed=None):
    question = {"type": "placement", "demands": "d", "failures": ["mix"]}
    if seed is not None:
        question.update(iterations=400, seed=seed)
    doc = {**doc, "failures": {"mix": policy}, "questions": {"q": question}}
    return model.ask(model.build_model(doc), "q")


def _chance_by_cause(request):
    cases = request.studies[0].cases
    return {
        tuple(
            element for _, element in model.cause_labels(request.model, causes)
        ): chance
        for causes, chance in zip(cases.causes, cases.chances, strict=True)
    }


def test_stub_weights_and_records(stub_row):
    # 40 km, 1 cable, 8 ports and respectively (1, 2, 0), (4, 0, 4)
    # devices, cards and fabric links. 69 and 101 leave remainders 32 and 0.
    _, policies = stub_row
    assert list(policies) == ["router", "fabric"]
    for design, expected in {
        "router": [
            ("segment", 2, 40, 1),
            ("cable", 1, 5, 1),
            ("port", 8, 8, 1),
            ("device", 1, 10, 1),
            ("card", 2, 6, 1),
            ("fabric", 0, 0, 0),
            (None, 0, 32, 0),
        ],
        "fabric": [
            ("segment", 2, 40, 1),
            ("cable", 1, 5, 1),
            ("port", 8, 8, 1),
            ("device", 4, 40, 1),
            ("card", 0, 0, 0),
            ("fabric", 4, 8, 4),
            (None, 0, 0, 0),
        ],
    }.items():
        result = policies[design]
        assert result.common_total == 101
        assert result.multiplier == 1
        assert not hasattr(result, "seed")
        assert result.modes == tuple(ModeRecord(*mode) for mode in expected)
        assert result.policy == {
            "modes": [
                {"weight": weight, "failures": [_STUB_MODES[name]] if take else []}
                for name, _, weight, take in expected
            ]
        }


def test_stub_exact_geography_and_failed_per_design_control(stub_row):
    # First mode is 40/101, split 10:30. Cable is 5/101.
    # Dropping the router's healthy weight of 32 produces the wrong 10/69.
    docs, policies = stub_row
    geo = {
        ("s1",): Fraction(10, 101),
        ("s2",): Fraction(30, 101),
        ("M/cable",): Fraction(5, 101),
    }
    for design, healthy in (("router", Fraction(32, 101)), ("fabric", 0)):
        result = _chance_by_cause(_request(docs[design], policies[design].policy))
        assert {k: result[k] for k in geo} == geo
        assert result[()] == healthy
        devices = [
            chance
            for names, chance in result.items()
            if len(names) == 1 and names[0].startswith("P/")
        ]
        ports = [
            chance
            for names, chance in result.items()
            if len(names) == 1 and names[0].startswith("M/cable/")
        ]
        assert devices == [Fraction(10, 101)] * (1 if design == "router" else 4)
        assert ports == [Fraction(1, 101)] * 8

    control = {"modes": policies["router"].policy["modes"][:-1]}
    assert _chance_by_cause(_request(docs["router"], control))[("s1",)] == Fraction(
        10, 69
    )


def test_stub_shared_draws(stub_row):
    # Seed each draw with the compact JSON bytes of [11, i]. The first three
    # intervals end at 40/101, 45/101 and 53/101. The segment race uses rates 10 and 30.
    docs, policies = stub_row
    expected = {"s2": (103, 0), "s1": (42, 4), "M/cable": (19, 17)}
    for design, result in policies.items():
        request = _request(docs[design], result.policy, seed=11)
        cases = request.studies[0].cases
        observed = {}
        ports = 0
        for causes, count, trace in zip(
            cases.causes, cases.occurrences, cases.traces, strict=True
        ):
            if len(causes) != 1:
                continue
            ((_, element),) = model.cause_labels(request.model, causes)
            if element in expected:
                observed[element] = (count, trace[0])
            if element.startswith("M/cable/"):
                ports += count
        assert observed == expected
        assert ports == 47
        assert sum(cases.occurrences) == 400


def _diamond(three=False):
    return {
        "units": {"resolution": 1},
        "network": {
            "nodes": {n: {} for n in "ABCD"},
            "links": {
                "ab": _link("A", "B", 11),
                "bd": _link("B", "D", 11),
                "ac": _link("A", "C", 11),
                "cd": _link("C", "D", 11, **({"attrs.kind": "third"} if three else {})),
            },
        },
        "domains": {
            "net": {"nodes": "**", "forwarding": {"routing": "shortest_paths"}}
        },
        "demands": {"d": {"source": "A", "destination": "D", "rate": 10}},
    }


def test_short_and_empty_pool_witness():
    # 30+60+0 vs 30+60+10. The missing mode has zero mass. A distinct healthy
    # remainder has mass 10/100. Dropping that remainder gives 30/90, 60/90.
    docs = {"small": _diamond(), "large": _diamond(three=True)}
    modes = {
        "first": {"links": "bd", "any": 1},
        "second": {"links": "ac", "any": 1},
        "third": {"links": "**", "match": {"attrs.kind": "third"}, "any": 1},
    }
    rates = {
        name: Rate(w, "example") for name, w in zip(modes, (30, 60, 10), strict=True)
    }
    result = _policies(docs, modes, rates)["small"]
    written = result.policy["modes"]
    assert written[2:] == [
        {"weight": 0, "failures": []},
        {"weight": 10, "failures": []},
    ]
    assert _chance_by_cause(_request(docs["small"], result.policy)) == {
        ("bd",): Fraction(3, 10),
        ("ac",): Fraction(6, 10),
        (): Fraction(1, 10),
    }
    assert _chance_by_cause(_request(docs["small"], {"modes": written[:-1]})) == {
        ("bd",): Fraction(1, 3),
        ("ac",): Fraction(2, 3),
        (): 0,
    }

    # Asking for four out of exactly these three must take all three.
    selection = {"links": ["ab", "bd", "ac"], "any": 4}
    short = _policies(
        {"short": _diamond()},
        {"short": selection},
        {"short": Rate(2, "example")},
    )["short"]
    assert short.modes[0] == ModeRecord("short", 3, 6, 3)
    assert short.policy["modes"][0]["failures"] == [{**selection, "any": 3}]
    assert _chance_by_cause(_request(_diamond(), short.policy)) == {
        ("ab", "ac", "bd"): 1,
        (): 0,
    }


def test_count_uses_failure_set_members_not_plain_selection():
    doc = _stub(False)
    assert len(model.select(model.build_model(doc), {"nodes": "P/**"}).rows) == 2
    # P is a holder. P/core is the one device, so the mode weighs 1 × 10.
    result = _policies(
        {"router": doc},
        {"device": {"nodes": "P/**", "any": 1}},
        {"device": Rate(10, "example")},
    )["router"]
    assert result.modes[0] == ModeRecord("device", 1, 10, 1)


def test_one_design_and_zero_remainder():
    # A single pool member at rate 7 sets its own total, so the final mode is
    # present with zero weight. YAML round-trips the policy without Python tags.
    doc = _diamond()
    result = _policies(
        {"one": doc},
        {"wire": {"links": "ab", "any": 1}},
        {"wire": Rate(7, "example")},
    )["one"]
    assert result.common_total == 7
    assert result.modes == (ModeRecord("wire", 1, 7, 1), ModeRecord(None, 0, 0, 0))
    assert result.policy == {
        "modes": [
            {"weight": 7, "failures": [{"links": "ab", "any": 1}]},
            {"weight": 0, "failures": []},
        ]
    }
    assert _chance_by_cause(
        _request(doc, yaml.safe_load(yaml.safe_dump(result.policy)))
    ) == {("ab",): 1, (): 0}


def test_entirely_empty_design_uses_common_remainder():
    # The first design has no third link. Only the other design supplies weight 10.
    modes = {"third": {"links": "**", "match": {"attrs.kind": "third"}, "any": 1}}
    rates = {"third": Rate(10, "example")}
    docs = {"empty": _diamond(), "large": _diamond(three=True)}
    result = _policies(docs, modes, rates)["empty"]
    assert result.common_total == 10
    assert result.modes == (ModeRecord("third", 0, 0, 0), ModeRecord(None, 0, 10, 0))
    assert _chance_by_cause(_request(docs["empty"], result.policy)) == {(): 1}
    with pytest.raises(
        ValueError, match="^A failure law needs a positive common total$"
    ):
        _policies({"empty": docs["empty"]}, modes, rates)


def test_rate_and_repair_time_use_exact_decimal_values():
    # .1 × .2 = .02, .3 × .2 = .06, total .08. Thus chances 1/4 and 3/4.
    doc = _diamond()
    modes = {"a": {"links": "ab", "any": 1}, "b": {"links": "bd", "any": 1}}
    rates = {"a": Rate(0.1, "example", 0.2), "b": Rate(0.3, "example", 0.2)}
    result = _policies({"one": doc}, modes, rates)["one"]
    assert result.common_total == Fraction(2, 25)
    # Neither weight is exact in binary64. Multiply both by 50 before writing.
    assert result.multiplier == 50
    assert [mode["weight"] for mode in result.policy["modes"]] == [1, 3, 0]
    assert result.modes == (
        ModeRecord("a", 1, Fraction(1, 50), 1),
        ModeRecord("b", 1, Fraction(3, 50), 1),
        ModeRecord(None, 0, 0, 0),
    )
    assert _chance_by_cause(_request(doc, result.policy)) == {
        ("ab",): Fraction(1, 4),
        ("bd",): Fraction(3, 4),
        (): 0,
    }


@pytest.mark.parametrize(
    ("rates", "message"),
    [
        (None, "A failure law needs a table of sourced rates"),
        ({}, "A failure law needs a table of sourced rates"),
        (
            [("wire", Rate(1, "example"))],
            "A failure law needs a table of sourced rates",
        ),
        ({"other": Rate(1, "example")}, "Missing rate for 'wire'"),
        ({"wire": True}, "Rate for 'wire' must be a Rate"),
        ({"wire": Rate(1, "  ")}, "Rate for 'wire' needs a source"),
        (
            {"wire": Rate(True, "example")},
            "Frequency for 'wire' must be a finite nonnegative number",
        ),
        (
            {"wire": Rate(float("inf"), "example")},
            "Frequency for 'wire' must be a finite nonnegative number",
        ),
        (
            {"wire": Rate(1, "example", -1)},
            "Repair time for 'wire' must be a finite nonnegative number",
        ),
    ],
)
def test_refusals_do_not_substitute_rates(rates, message):
    docs, modes = {"one": _diamond()}, {"wire": {"links": "ab", "any": 1}}
    assert _policies(docs, modes, {"wire": Rate(1, "example")})["one"].common_total == 1
    with pytest.raises(ValueError) as error:
        _policies(docs, modes, rates)
    assert str(error.value) == message


def test_rates_argument_is_required():
    designs = {"one": model.build_model(_diamond())}
    modes = {"wire": {"links": "ab", "any": 1}}
    assert build_failure_policies(designs, modes, {"wire": Rate(1, "example")})
    with pytest.raises(TypeError, match="rates"):
        build_failure_policies(designs, modes)


def test_unknown_address_is_not_an_empty_match():
    docs = {"one": _diamond()}
    modes = {
        "wire": {"links": "ab", "any": 1},
        "bad": {"links": "misspelled", "any": 1},
    }
    rates = {"wire": Rate(1, "example"), "bad": Rate(1, "example")}
    assert _policies(docs, {"wire": modes["wire"]}, rates)["one"].common_total == 1
    with pytest.raises(model.Refused) as error:
        _policies(docs, modes, rates)
    assert [issue.rule for issue in error.value.refusals] == ["name-does-not-resolve"]
    assert error.value.refusals[0].elements == ("misspelled",)


def test_existing_failure_records_and_input_values_are_unchanged():
    doc = _diamond()
    doc["failures"] = {"failure-law-pools": {"links": "ab"}}
    modes = {"wire": {"links": ["ab", "bd"], "any": 1}}
    before = deepcopy((doc, modes))
    result = _policies({"one": doc}, modes, {"wire": Rate(3, "example")})["one"]
    assert result.common_total == 6  # Two wires at 3 each, only one taken.
    result.policy["modes"][0]["failures"][0]["links"].append("ac")
    assert (doc, modes) == before


def test_nonempty_zero_rate_keeps_its_pool_and_zero_weight():
    # One wire has rate zero and the other 7, so only the second can be drawn.
    doc = _diamond()
    modes = {"a": {"links": "ab", "any": 1}, "b": {"links": "bd", "any": 1}}
    rates = {"a": Rate(0, "example"), "b": Rate(7, "example")}
    result = _policies({"one": doc}, modes, rates)["one"]
    assert result.common_total == 7
    assert result.modes[0] == ModeRecord("a", 1, 0, 1)
    assert result.policy["modes"][0] == {"weight": 0, "failures": [modes["a"]]}
    assert _chance_by_cause(_request(doc, result.policy)) == {("bd",): 1, (): 0}


def test_zero_length_segment_has_no_share():
    # Lengths 0 and 30 give a two-element pool and weight 30, all on s2.
    doc = _stub(False)
    doc["physical"]["s1"]["length"] = 0
    modes = {"segment": _STUB_MODES["segment"]}
    rates = {"segment": _STUB_RATES["segment"]}
    result = _policies({"router": doc}, modes, rates)["router"]
    assert result.modes[0] == ModeRecord("segment", 2, 30, 1)
    assert _chance_by_cause(_request(doc, result.policy)) == {("s2",): 1, (): 0}

    doc["physical"]["s2"]["length"] = 0
    result = _policies({"zero": doc, "router": _stub(False)}, modes, rates)["zero"]
    assert result.modes[0] == ModeRecord("segment", 2, 0, 0)
    assert result.policy["modes"][0] == {"weight": 0, "failures": []}
    assert _chance_by_cause(_request(doc, result.policy)) == {(): 1}


def test_length_weights_use_the_model_length_unit():
    # 10 and 30 km at 1 per km, plus one cable at 5: 45. Stated in metres, the
    # same lengths take a rate per metre, 1/1000, for the same law.
    km, metres = _stub(False), _stub(False)
    km["units"]["length"] = "km"
    metres["units"]["length"] = "m"
    metres["physical"]["s1"]["length"] = 10_000
    metres["physical"]["s2"]["length"] = 30_000
    modes = {name: _STUB_MODES[name] for name in ("segment", "cable")}
    per_metre = {
        **_STUB_RATES,
        "segment": Rate(Fraction(1, 1000), "test rate per metre"),
    }
    by_km = _policies({"km": km}, modes, _STUB_RATES)["km"]
    by_m = _policies({"m": metres}, modes, per_metre)["m"]
    assert by_km.modes[0] == by_m.modes[0] == ModeRecord("segment", 2, 40, 1)
    assert (by_km.policy, by_km.common_total) == (by_m.policy, 45)
    for doc, result in ((km, by_km), (metres, by_m)):
        assert _chance_by_cause(_request(doc, result.policy)) == {
            ("s1",): Fraction(2, 9),
            ("s2",): Fraction(2, 3),
            ("M/cable",): Fraction(1, 9),
            (): 0,
        }
    # One rate per kilometre cannot weigh a design stated in metres.
    with pytest.raises(
        ValueError,
        match="Design 'm' states lengths in m, 'km' in km: length-weighted modes "
        "need one length unit",
    ):
        _policies({"km": km, "m": metres}, modes, _STUB_RATES)
    # Without a length-weighted mode the length unit does not matter.
    cables = {"cable": _STUB_MODES["cable"]}
    row = _policies({"km": km, "m": metres}, cables, _STUB_RATES)
    assert row["km"].policy == row["m"].policy


def test_repair_times_in_days_and_hours_have_same_chances():
    # .024/day × .125 days = .001/hour × 3 hours = .003.
    doc = _diamond()
    modes = {"a": {"links": "ab", "any": 1}, "b": {"links": "bd", "any": 1}}
    for rate in (
        Rate(0.024, "example per day", 0.125),
        Rate(0.001, "example per hour", 3),
    ):
        result = _policies({"one": doc}, modes, dict.fromkeys(modes, rate))["one"]
        assert result.common_total == Fraction(3, 500)
        assert [mode.weight for mode in result.modes] == [Fraction(3, 1000)] * 2 + [0]
        assert _chance_by_cause(_request(doc, result.policy)) == {
            ("ab",): Fraction(1, 2),
            ("bd",): Fraction(1, 2),
            (): 0,
        }


def test_partial_repair_table_names_all_modes_without_a_time():
    doc = _diamond()
    modes = {
        "known": {"links": "ab", "any": 1},
        "wire": {"links": "bd", "any": 1},
        "empty": {"links": "**", "match": {"attrs.kind": "third"}, "any": 1},
    }
    rates = dict.fromkeys(modes, Rate(0.024, "example per day"))
    assert _policies({"one": doc}, modes, rates)["one"].common_total == Fraction(6, 125)
    # A known zero-hour repair is still a stated time, so the table is partial.
    rates["known"] = Rate(0.024, "example per day", 0)
    with pytest.raises(ValueError) as error:
        _policies({"one": doc}, modes, rates)
    assert str(error.value) == "Repair times missing for modes: 'wire', 'empty'"


def test_common_segments_reject_swapped_lengths():
    docs = {"router": _stub(False), "fabric": _stub(True)}
    common_modes = ("segment", "cable")
    _policies(docs, _STUB_MODES, _STUB_RATES, common_modes=common_modes)
    # The pool has the same names, count and total length 40, but s1 changed.
    docs["fabric"]["physical"]["s1"]["length"] = 30
    docs["fabric"]["physical"]["s2"]["length"] = 10
    with pytest.raises(ValueError) as error:
        _policies(docs, _STUB_MODES, _STUB_RATES, common_modes=common_modes)
    assert str(error.value) == (
        "Common mode 'segment' differs at draw position 1 between 'router' and 'fabric': "
        "'s1' (weight 10) != 's1' (weight 30)"
    )


def test_common_pools_check_identities_and_report_the_first_missing_member():
    docs = {"left": _diamond(), "right": _diamond()}
    modes = {"wires": {"links": "**", "match": {"attrs.kind": "shared"}, "any": 1}}
    rates = {"wires": Rate(1, "example")}
    docs["left"]["network"]["links"]["ab"]["attrs.kind"] = "shared"
    docs["right"]["network"]["links"]["ac"]["attrs.kind"] = "shared"
    with pytest.raises(ValueError) as error:
        _policies(docs, modes, rates, common_modes=("wires",))
    assert str(error.value) == (
        "Common mode 'wires' differs at draw position 1 between 'left' and 'right': "
        "'ab (A, B)' (weight 1) != 'ac (A, C)' (weight 1)"
    )
    del docs["right"]["network"]["links"]["ac"]["attrs.kind"]
    with pytest.raises(ValueError) as error:
        _policies(docs, modes, rates, common_modes=("wires",))
    assert str(error.value).endswith("'ab (A, B)' (weight 1) != no member")


@pytest.mark.parametrize(
    ("common_modes", "message"),
    [
        (("unknown",), "Unknown common modes: 'unknown'"),
        (("cable",), "Put the common modes first in the law's mode order"),
    ],
)
def test_common_mode_names_must_form_a_leading_set(common_modes, message):
    docs = {"router": _stub(False)}
    with pytest.raises(ValueError) as error:
        _policies(docs, _STUB_MODES, _STUB_RATES, common_modes=common_modes)
    assert str(error.value) == message


@pytest.mark.parametrize(
    ("rate", "multiplier", "written"),
    [
        (Fraction(1, 3), 3, [1, 3, 0]),
        (Fraction(1, 2), 1, [0.5, 1, 0]),
        # Exact in binary64, but Model reads 5.960464477539063e-08 as a decimal.
        (Fraction(1, 2**24), 2**24, [1, 2**24, 0]),
    ],
)
def test_written_weights_preserve_exact_case_chances(rate, multiplier, written):
    doc = _diamond()
    modes = {"a": {"links": "ab", "any": 1}, "b": {"links": "bd", "any": 1}}
    rates = {"a": Rate(rate, "example per year"), "b": Rate(1, "example per year")}
    result = _policies({"one": doc}, modes, rates)["one"]
    assert _chance_by_cause(_request(doc, result.policy)) == {
        ("ab",): rate / (rate + 1),
        ("bd",): 1 / (rate + 1),
        (): 0,
    }
    assert result.common_total == rate + 1
    assert result.multiplier == multiplier
    assert [mode.weight for mode in result.modes] == [rate, 1, 0]
    assert [mode["weight"] for mode in result.policy["modes"]] == written


def test_one_exact_multiplier_includes_the_second_designs_remainder():
    # 1/3 + 2/3 = 1 for the first design. The second has only rate 1/2,
    # with a healthy remainder of 1/2. All weights must use the same factor 6.
    docs = {"first": _diamond(), "second": _diamond(three=True)}
    for name in ("ab", "bd"):
        docs["first"]["network"]["links"][name]["attrs.kind"] = name
    modes = {
        name: {"links": "**", "match": {"attrs.kind": kind}, "any": 1}
        for name, kind in (("a", "ab"), ("b", "bd"), ("c", "third"))
    }
    rates = {
        name: Rate(rate, "example")
        for name, rate in (
            ("a", Fraction(1, 3)),
            ("b", Fraction(2, 3)),
            ("c", Fraction(1, 2)),
        )
    }
    result = _policies(docs, modes, rates)
    for design, weights in (("first", [2, 4, 0, 0]), ("second", [0, 0, 3, 3])):
        assert result[design].multiplier == 6
        assert result[design].common_total == 1
        assert [m["weight"] for m in result[design].policy["modes"]] == weights
        assert all(type(m["weight"]) is int for m in result[design].policy["modes"])
    assert result["second"].modes[-1] == ModeRecord(None, 0, Fraction(1, 2), 0)
    assert _chance_by_cause(_request(docs["second"], result["second"].policy)) == {
        ("cd",): Fraction(1, 2),
        (): Fraction(1, 2),
    }


def test_decimal_road_rate_builds_at_the_exact_scale():
    # 0.1 + 0.2 km, each at 0.12345678901234567 per km.
    doc = _stub(False)
    doc["physical"]["s1"]["length"] = 0.1
    doc["physical"]["s2"]["length"] = 0.2
    modes = {name: _STUB_MODES[name] for name in ("segment", "cable")}
    rates = {
        "segment": Rate(Decimal("0.12345678901234567"), "example per km"),
        "cable": Rate(1, "example"),
    }
    result = _policies({"one": doc}, modes, rates)["one"]
    s1 = 12345678901234567
    unit = 10**18
    assert result.multiplier == unit
    assert result.modes[0].weight == Fraction(3 * s1, unit)
    assert result.common_total == Fraction(unit + 3 * s1, unit)
    assert _chance_by_cause(_request(doc, result.policy)) == {
        ("s1",): Fraction(s1, unit + 3 * s1),
        ("s2",): Fraction(2 * s1, unit + 3 * s1),
        ("M/cable",): Fraction(unit, unit + 3 * s1),
        (): 0,
    }


def test_documented_example(capsys):
    # One and two devices at 5 each: the common total is 10.
    doc = Path(__file__).resolve().parents[1] / "docs" / "failure_law.md"
    code = doc.read_text().split("```python\n", 1)[1].split("```", 1)[0]
    exec(code, {})
    assert capsys.readouterr().out == "[5, 5]\n[10, 0]\n"


def test_law_reads_the_given_models_without_building(monkeypatch):
    docs = {"router": _stub(False), "fabric": _stub(True)}
    built = {name: model.build_model(doc) for name, doc in docs.items()}

    def refuse(*_arguments, **_options):
        pytest.fail("the failure law built a model")

    monkeypatch.setattr(model, "build_model", refuse)
    row = build_failure_policies(built, _STUB_MODES, _STUB_RATES)
    monkeypatch.undo()
    assert row == _policies(docs, _STUB_MODES, _STUB_RATES)


def test_law_refuses_a_design_document():
    doc = _stub(False)
    with pytest.raises(TypeError) as error:
        build_failure_policies({"router": doc}, _STUB_MODES, _STUB_RATES)
    assert str(error.value) == "Design 'router' must be a Model, got dict"
