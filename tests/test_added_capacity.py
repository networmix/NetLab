"""What the extra capacity of a variant buys, against hand counts."""

import json
from fractions import Fraction
from itertools import product

import pytest

from netlab import ModelJob, compare, read_run, readings, run_jobs
from netlab._added_capacity import summarize_pairs
from netlab.metrics.model import mean_delivery
from netlab.results import Quantity
from netlab.views import (
    ScreenStudy,
    check_screen_request,
    comparison_report,
    run_view,
    screen_report,
    screen_summary,
    study_view,
    summary_text,
    summary_view,
)

REPORT = {
    "metrics": ["alpha_star"],
    "max_scale": "most",
    "placement": "plan",
    "failure_study": "cuts",
    "axis": "design",
    "baseline": "now",
}


def _design(
    capacity,
    *,
    detour=0,
    capex=100,
    rates=(10,),
    resolution=0.5,
    law=None,
    lines=None,
    **plan,
):
    """Two sites with a direct line and, if asked, a detour with a higher metric.

    ``rates`` are the demands from A to B. The failure law cuts the direct line in
    one draw of two unless ``law`` gives another one.
    """
    links = {"ab": {"ends": ["A", "B"], "capacity": capacity, "metric": 1}}
    nodes = {"A": {}, "B": {}}
    if detour:
        nodes["C"] = {}
        for name, ends in (("ac", ["A", "C"]), ("cb", ["C", "B"])):
            links[name] = {"ends": ends, "capacity": detour, "metric": 5}
    nodes["A"]["hardware"] = {"component": "Box", "count": 1}
    law = law or {
        "modes": [
            {"weight": 1, "failures": [{"links": "ab", "any": 1}]},
            {"weight": 1, "failures": []},
        ]
    }
    return {
        "units": {"rate": "Gb/s", "resolution": 1},
        "components": {"Box": {"capex": capex, "power": 1, "power_max": 1}},
        "network": {"nodes": nodes, "links": lines or links},
        "domains": {
            "net": {"nodes": "**", "forwarding": {"routing": "shortest_paths"}}
        },
        "demands": {
            f"d{i}": {"source": "A", "destination": "B", "rate": rate}
            for i, rate in enumerate(rates)
        },
        "failures": {"cuts": law},
        "questions": {
            "most": {"type": "max_scale", "demands": "**", "resolution": resolution},
            "plan": {
                "type": "placement",
                "demands": "**",
                "failures": "cuts",
                "iterations": 40,
                "seed": 7,
            }
            | plan,
        },
    }


def _compare(tmp_path, designs, report=REPORT):
    """Run and compare designs, given by variant or by variant and seed."""
    keyed = {
        key if isinstance(key, tuple) else (key, 1): document
        for key, document in designs.items()
    }
    jobs = [
        ModelJob(
            f"{variant}-{seed}",
            document,
            tmp_path / f"{variant}-{seed}.run.json",
            coordinates={"design": variant, "seed": seed},
            workers=1,
            **readings(report),
        )
        for (variant, seed), document in keyed.items()
    ]
    batch = run_jobs(jobs, processes=4, report=report)
    return compare(batch.study, batch), batch


def _pair(tmp_path, before, after, report=REPORT):
    result, _ = _compare(tmp_path, {"now": before, "wide": after}, report)
    return result["added_capacity"]["now-1", "wide-1"]


def _pairs(tmp_path, pairs):
    """Compare many pairs in one run. Each pair takes a seed of its own."""
    designs = {
        (variant, seed): document
        for seed, pair in enumerate(pairs)
        for variant, document in zip(("now", "wide"), pair, strict=True)
    }
    added = _compare(tmp_path, designs)[0]["added_capacity"]
    return [added[f"now-{seed}", f"wide-{seed}"] for seed in range(len(pairs))]


def _status(pair, *fields):
    return [pair[field]["status"] for field in fields]


def test_a_wider_line_has_a_price_for_the_limit_and_for_the_mean_delivery(tmp_path):
    # The limit goes from 0.5 to 2 of 10 Gb/s. Half of the draws deliver 5, then 10.
    law = {"modes": [{"weight": 1, "failures": []}]}
    pair = _pair(tmp_path, _design(5, law=law), _design(20, capex=400, law=law))
    assert pair["added_capex"] == {"status": "established", "value": 300}
    assert pair["added_limit"]["value"] == Quantity(Fraction(15), "Gb/s")
    assert pair["added_mean_delivery"]["value"] == Quantity(Fraction(5), "Gb/s")
    assert pair["capex_per_added_limit"]["value"] == 20
    assert pair["capex_per_added_mean_delivery"]["value"] == 60
    assert pair["reconnected_lines"]["value"] == 0


def test_the_mean_keeps_a_detour_that_carries_more_than_the_healthy_path(tmp_path):
    # Every draw cuts the line of 5 and moves 10 to the detour. Availability caps
    # that at 1, so availability times the healthy delivery would give 5.
    law = {"modes": [{"weight": 1, "failures": [{"links": "ab", "any": 1}]}]}
    before = _design(5, detour=1, law=law)
    after = _design(5, detour=10, law=law, capex=145)
    report = REPORT | {"metrics": ["bac", "alpha_star"], "bw_levels": [0.9]}
    result, batch = _compare(tmp_path, {"now": before, "wide": after}, report)
    wide = next(job for job in batch.plan if job.row == "wide-1")
    assert mean_delivery(read_run(wide.output)["plan"].cases) == Quantity(
        Fraction(10), "Gb/s"
    )
    reading = result["rows"]["wide-1"]["bac"]["value"]
    assert reading["area"] * float(reading["healthy"]) == 5
    pair = result["added_capacity"]["now-1", "wide-1"]
    # 1 Gb/s over the first detour, 10 over the second.
    assert pair["added_mean_delivery"]["value"].amount == 9
    assert pair["capex_per_added_mean_delivery"]["value"] == 5
    # The healthy network did not change.
    assert pair["capex_per_added_limit"]["status"] == "no gain"


def test_one_step_of_the_search_has_a_gain_and_no_price(tmp_path):
    one, two = _pairs(
        tmp_path, [(_design(10), _design(rate, capex=200)) for rate in (15, 20)]
    )
    assert one["added_limit"]["value"].amount == 5
    assert one["capex_per_added_limit"]["status"] == "one grid step"
    assert two["capex_per_added_limit"]["value"] == 10


def test_a_status_takes_the_place_of_a_price(tmp_path):
    cases = [
        (20, 200, 0, ["no gain", "no gain"]),
        (5, 200, -15, ["worse", "worse"]),
        (40, 50, 20, ["saves", "saves"]),
        (5, 50, -15, ["saves", "saves"]),
        (40, 100, 20, ["no added cost", "no gain"]),
    ]
    found = _pairs(
        tmp_path,
        [(_design(20), _design(rate, capex=capex)) for rate, capex, *_ in cases],
    )
    for pair, (_, capex, limit, prices) in zip(found, cases, strict=True):
        assert pair["added_capex"]["value"] == capex - 100
        assert pair["added_limit"]["value"].amount == limit
        assert (
            _status(pair, "capex_per_added_limit", "capex_per_added_mean_delivery")
            == prices
        )


def test_an_equal_sum_of_other_demands_is_not_comparable(tmp_path):
    pair = _pair(
        tmp_path,
        _design(10, rates=(4, 6)),
        _design(20, rates=(6, 4), capex=200),
    )
    fields = ("added_limit", "added_mean_delivery", *list(pair)[3:5])
    assert _status(pair, *fields) == ["not comparable"] * 4
    assert pair["added_limit"]["reason"] == (
        "the rows carry different demand: 'd0' is 4 and 6, and 1 more"
    )
    assert pair["added_capex"]["value"] == 100


OTHER_LAW = {
    "modes": [
        {"weight": 3, "failures": [{"links": "ab", "any": 1}]},
        {"weight": 1, "failures": []},
    ]
}


def _star(rate, sites, *, capex=100, resolution=1, capacity=8):
    """A sends ``rate`` to the sites of B, C and D over a line to each."""
    design = _design(2, rates=(rate,), capex=capex, resolution=0.125)
    design["units"]["resolution"] = resolution
    links = design["network"]["links"]
    for name, site in zip("BCD", sites, strict=True):
        design["network"]["nodes"].setdefault(name, {})["attrs"] = {"site": site}
        links[f"a{name}".lower()] = {
            "ends": ["A", name],
            "capacity": 2 if name == "B" else capacity,
            "metric": 1,
        }
    design["demands"]["d0"].update(
        destination={"nodes": ["B", "C", "D"], "group_by": "attrs.site"},
        mode="pairwise",
    )
    return design


def test_another_split_of_one_rate_adds_no_capacity(tmp_path):
    fields = ("added_limit", "added_mean_delivery", "capex_per_added_limit")
    fields += ("capex_per_added_mean_delivery",)
    shares, priced, quarters, wider = _pairs(
        tmp_path,
        [
            # 4, 2, 2 and 2, 2, 4
            (_star(8, (1, 2, 2)), _star(8, (1, 1, 2), capex=400)),
            # Only the names of the sites differ, but the first one gets the rest of 5:
            # 3, 1, 1 and 2, 2, 1. Nothing was added.
            (_star(5, (1, 2, 2)), _star(5, (3, 1, 1), capex=400)),
            # Quarters divide 5 as it is planned, and not at each scale of the search.
            (
                _star(5, (1, 2, 2), resolution=0.25),
                _star(5, (3, 1, 1), resolution=0.25, capacity=16),
            ),
            # The sites keep their order, so equal splits get equal rests.
            (_star(5, (1, 2, 2)), _star(5, (2, 3, 3), capex=400, capacity=16)),
        ],
    )
    for pair in (shares, priced):
        assert _status(pair, *fields) == ["not comparable"] * 4
        assert pair["added_limit"]["reason"] == (
            "the rows carry different demand: 'd0' has other ends, splits, priority or "
            "exclusions"
        )
    assert _status(quarters, *fields[:2]) == ["not comparable", "established"]
    assert _status(wider, *fields[:2]) == ["established"] * 2


def test_a_gain_with_another_rounding_has_no_price(tmp_path):
    fields = ("added_limit", "added_mean_delivery")
    prices = ("capex_per_added_limit", "capex_per_added_mean_delivery")
    sites = (1, 2, 3)
    rounded, equal = _pairs(
        tmp_path,
        [
            # Quarters and wholes divide 5 in different ways: 1.75, 1.75, 1.5 and 2, 2, 1.
            (
                _star(5, sites, resolution=0.25),
                _star(5, sites, resolution=1, capex=400, capacity=16),
            ),
            (_star(5, sites), _star(5, sites, capex=400, capacity=16)),
        ],
    )
    assert _status(rounded, *fields) == ["established"] * 2
    assert _status(rounded, *prices) == ["not established"] * 2
    assert "rounded by 1/4 and 1 Gb/s" in rounded[prices[0]]["reason"]
    assert "units.resolution" in rounded[prices[0]]["reason"]
    assert rounded["added_mean_delivery"]["rounding"]["moved"].amount == Fraction(1, 2)
    assert "rounding" not in equal["added_limit"]
    summary = summarize_pairs([rounded])
    assert summary["added_limit"]["median"] is not None
    assert "amounts rounded by 1/4 and 1 Gb/s" in summary["added_limit"]["reasons"]


def test_equal_offers_have_no_price_if_the_quanta_differ(tmp_path):
    def star(q, spare=2, capex=100, rate=12, lines=(2, 8, 8)):
        """Lines of A to three sites, and one to E that gets no traffic."""
        design = _star(rate, (1, 2, 3), resolution=q, capex=capex, capacity=8)
        links = design["network"]["links"]
        for name, capacity in zip(("ab", "ac", "ad"), lines, strict=True):
            links[name]["capacity"] = capacity
        design["network"]["nodes"]["E"] = {}
        links["ae"] = {"ends": ["A", "E"], "capacity": spare, "metric": 1}
        return design

    def parallel(q, spare=1, capex=100):
        """One pair over three equal paths, of which the middle one is full."""
        design = star(q, spare, capex)
        links = design["network"]["links"]
        for name, capacity in zip(("ab", "ac", "ad"), (8, 3, 8), strict=True):
            links[name] = {"ends": ["A", "B"], "capacity": capacity, "metric": 1}
        design["demands"] = {"d0": {"source": "A", "destination": "B", "rate": 10}}
        design["domains"]["net"]["forwarding"]["admission"] = "none"
        return design

    step = 1 / 8192
    pairs = _pairs(
        tmp_path,
        [
            # Nothing but the quantum differs, and it alone delivers one unit more.
            (parallel(step), parallel(2 * step)),
            (parallel("auto"), parallel("auto", spare=2, capex=400)),
            (parallel(step), parallel(step, spare=2, capex=400)),
            # Four whole Gb/s go to each site, and the line to B really grows.
            (star(1 / 4), star(1 / 2, capex=400, lines=(4, 8, 8))),
        ],
    )
    only, auto, same, gain = pairs
    prices = ("capex_per_added_limit", "capex_per_added_mean_delivery")
    for pair in (only, auto, gain):
        added = pair["added_mean_delivery"]
        assert added["value"].amount > 0
        assert added["rounding"]["moved"].amount == 0
        assert pair[prices[1]]["status"] == "not established"
        assert "units.resolution" in pair[prices[1]]["reason"]
    for pair in (auto, gain):
        assert pair[prices[0]]["status"] == "not established"
    assert only["added_mean_delivery"]["value"] == auto["added_mean_delivery"]["value"]
    assert _status(same, *prices) == ["no gain"] * 2
    assert "rounding" not in same["added_mean_delivery"]


def test_other_grids_laws_and_draws_are_not_comparable(tmp_path):
    cases = [
        ({"resolution": 0.25}, "steps of 0.5 and 0.25", None),
        ({"law": OTHER_LAW}, None, "different laws"),
        ({"iterations": 80}, None, "other settings: iterations"),
        ({"seed": 8}, None, "other settings: seed"),
    ]
    found = _pairs(
        tmp_path,
        [(_design(10), _design(30, capex=200, **change)) for change, *_ in cases],
    )
    for pair, (_, *reasons) in zip(found, cases, strict=True):
        for field, reason in zip(
            ("added_limit", "added_mean_delivery"), reasons, strict=True
        ):
            if reason is None:
                assert pair[field]["status"] == "established"
            else:
                assert pair[field]["status"] == "not comparable"
                assert reason in pair[field]["reason"]


def _exact(document, draws):
    """Take the outcomes of the failure law one by one, or draw them."""
    question = document["questions"]["plan"]
    del question["iterations"], question["seed"]
    question.update(draws)
    return document


def test_a_mean_delivery_needs_the_planned_demand(tmp_path):
    # The study places its traffic at the limit, which grows with the network.
    pair = _pair(tmp_path, _design(10, scale="most"), _design(30, scale="most"))
    assert pair["added_mean_delivery"]["status"] == "not established"
    assert "no placement at the planned demand" in pair["added_mean_delivery"]["reason"]
    # A question of its own gives it, whichever placement the report reads.
    designs = [_design(10, scale="most"), _design(30, capex=200, scale="most")]
    for document in designs:
        questions = document["questions"]
        questions["at_plan"] = questions["plan"] | {"scale": 1}
    pair = _pair(tmp_path / "own", *designs)
    assert pair["added_mean_delivery"]["offered"] == Quantity(Fraction(10), "Gb/s")
    # 10 Gb/s when the line stands, both before and after.
    assert pair["added_mean_delivery"]["value"].amount == 0


def test_a_missing_price_is_named(tmp_path):
    after = _design(30)
    del after["components"]["Box"]["power_max"]
    pair = _pair(tmp_path, _design(10), after)
    assert (
        _status(pair, "added_capex", "capex_per_added_limit") == ["not established"] * 2
    )
    assert "power_max on Box" in pair["added_capex"]["reason"]
    assert pair["added_limit"]["value"].amount == 20


def _lines(*pairs, places="ab"):
    """Sites with two devices each, joined by the named lines of 10 Gb/s."""
    nodes = {place.upper(): {"nodes": {str(i): {} for i in (1, 2)}} for place in places}
    links = {
        f"line{i}": {
            "ends": [f"{end[0].upper()}/{end[1]}" for end in pair.split("-")],
            "capacity": 10,
        }
        for i, pair in enumerate(pairs)
    }
    return nodes, links


def _wired(nodes, links):
    document = _design(10)
    nodes["A"]["nodes"]["1"]["hardware"] = {"component": "Box", "count": 1}
    document["network"] = {"nodes": nodes, "links": links}
    document["failures"]["cuts"]["modes"][0]["failures"][0]["links"] = "line0"
    document["demands"] = {"d0": {"source": "A/1", "destination": "B/1", "rate": 1}}
    return document


def test_reconnected_lines_count_by_their_devices(tmp_path):
    cases = [
        # The names of the lines are not their identity.
        (["a1-b1", "a2-b2"], ["a2-b2", "b1-a1"], 0),
        # One more line, and one earlier line on another device.
        (["a1-b1", "a1-b1"], ["a1-b1", "a1-b2", "a2-b2"], 1),
        # A line that is gone was not reconnected.
        (["a1-b1", "a1-b1"], ["a1-b1"], 0),
        # A line to another place is a new one.
        (["a1-b1", "a2-c1"], ["a1-b1", "a1-b2"], 0),
    ]
    found = _pairs(
        tmp_path,
        [
            tuple(_wired(*_lines(*lines, places="abc")) for lines in case[:2])
            for case in cases
        ],
    )
    for pair, (*_, count) in zip(found, cases, strict=True):
        assert pair["reconnected_lines"] == {"status": "established", "value": count}


def test_reconnected_lines_are_unknown_on_other_devices(tmp_path):
    before, after = _lines("a1-b1", "a2-b2"), _lines("a1-b1", "a1-b1")
    del after[0]["A"]["nodes"]["2"]
    pair = _pair(tmp_path, _wired(*before), _wired(*after))
    assert pair["reconnected_lines"] == {
        "status": "not established",
        "reason": "the later variant has no node 'A/2', where an earlier line ends",
    }


def test_several_seeds_give_the_median_price_of_the_pairs_that_have_one(tmp_path):
    # Added CAPEX and limit by seed: (30, 10), (300, 20), (50, 0), (20, -5), (90, 5).
    after = {1: (20, 130), 2: (30, 400), 3: (10, 150), 4: (5, 120), 5: (15, 190)}
    designs = {
        (variant, seed): _design(10)
        if variant == "now"
        else _design(capacity, capex=capex)
        for variant, (seed, (capacity, capex)) in product(
            ("now", "wide"), after.items()
        )
    }
    result, batch = _compare(tmp_path, designs)
    summary = summary_view(result, rows=batch.plan, report=batch.study.report)
    (wide,) = summary["added_capacity"]
    price = wide["capex_per_added_limit"]
    # The prices are 3 and 15. The quotient of the medians would be 50 / 5.
    assert price["median"]["exact"] == "9/1"
    assert (price["count"], price["planned"]) == (2, 5)
    assert price["excluded"] == {"no gain": 1, "one grid step": 1, "worse": 1}
    assert wide["added_capex"]["median"]["exact"] == "50/1"
    text = summary_text(summary)
    assert "extra capacity against now" in text
    assert "only the equipment that the author priced" in text
    assert "CAPEX per Gb/s of added limit" in text and "9 (2 of 5)" in text
    assert "1 no gain, 1 one grid step, 1 worse" in text
    assert "added mean delivery, Gb/s, at the planned 10 Gb/s" in text


def test_a_report_gives_the_fields_of_every_pair(tmp_path):
    result, batch = _compare(
        tmp_path, {"now": _design(10), "wide": _design(30, capex=200)}
    )
    data = comparison_report(result, plan=batch.study)
    (pair,) = data["pairs"]
    assert pair["added_limit"]["value"] == {
        "exact": "20/1",
        "approx": 20.0,
        "unit": "Gb/s",
    }
    assert pair["capex_per_added_limit"]["value"]["exact"] == "5/1"
    reopened = {job.row: read_run(job.output) for job in batch.plan}
    again = compare(batch.study, reopened)
    assert again["added_capacity"] == result["added_capacity"]


def _unpriced(*designs):
    """The same designs, whose models state no prices."""
    for document in designs:
        del document["components"], document["network"]["nodes"]["A"]["hardware"]
    return designs


def test_a_study_without_prices_keeps_its_gains(tmp_path):
    before, after = _unpriced(_design(10, rates=(20,)), _design(30, rates=(20,)))
    before, after = _exact(before, {}), _exact(after, {})
    result, batch = _compare(tmp_path, {"now": before, "wide": after})
    pair = result["added_capacity"]["now-1", "wide-1"]
    prices = ("capex_per_added_limit", "capex_per_added_mean_delivery")
    assert _status(pair, "added_capex", *prices) == ["no prices"] * 3
    assert pair["added_limit"]["value"].amount == 20
    summary = summary_view(result, rows=batch.plan, report=batch.study.report)
    text = summary_text(summary)
    table = text[text.index("extra capacity") :].splitlines()
    # The line stands in one of two outcomes: 10 / 2 before and 20 / 2 after.
    assert [line.split("  ")[-1].strip() for line in table[1:7]] == [
        "no prices",
        "20",
        "5",
        "no prices",
        "no prices",
        "0",
    ]
    assert table[7] == "  the models state no prices of equipment"
    assert "CAPEX counts" not in text


def test_a_price_in_one_design_only_is_no_price_of_the_change(tmp_path):
    before, after = _design(10), _design(30)
    del before["components"], before["network"]["nodes"]["A"]["hardware"]
    result, batch = _compare(tmp_path, {"now": before, "wide": after})
    pair = result["added_capacity"]["now-1", "wide-1"]
    assert pair["added_capex"]["status"] == "not established"
    summary = summary_view(result, rows=batch.plan, report=batch.study.report)
    assert "the model states no prices of equipment" in summary_text(summary)


def test_a_refused_row_has_no_answer(tmp_path):
    after = _design(30)
    after["network"]["links"]["ab"]["ends"] = ["A", "X"]
    result, batch = _compare(tmp_path, {"now": _design(10), "wide": after})
    pair = result["added_capacity"]["now-1", "wide-1"]
    assert {pair[field]["status"] for field in pair} == {"no answer"}
    summary = summary_view(result, rows=batch.plan, report=batch.study.report)
    assert "extra capacity" not in summary_text(summary)


def test_a_run_keeps_the_links_that_a_recipe_raised(tmp_path):
    job = ModelJob(
        "raised",
        _design(10),
        tmp_path / "raised.run.json",
        recipe=(
            {"augment": {"links": [{"match": {"ends": ["A", "B"]}, "factor": 3}]}},
        ),
        workers=1,
    )
    run_jobs([job])
    run = read_run(job.output)
    assert run.status == "completed", run.issues
    limit = run["most"].cases[0].scale
    assert limit == 3
    steps = run_view(run, detail=True)["provenance"]["build"]["steps"]
    (raised,) = [step for step in steps if step["name"] == "augment"]
    assert raised["augmented_links"] == {"ab": {"before": 10, "after": 30}}


def test_a_run_keeps_the_links_that_one_device_takes_whole(tmp_path):
    routers = {"count": 2, "attrs": {"edge": True, "role": "core"}}
    job = ModelJob(
        "wired",
        {
            "network": {
                "nodes": {site: {"attrs.role": "pop"} for site in "AB"},
                "links": {
                    name: {
                        "ends": ["A", "B"],
                        "capacity": rate,
                        "metric": 1,
                        "attrs.kind": "inter_metro_corridor",
                    }
                    for name, rate in (("thin", 100), ("wide", 200))
                },
            },
            "blueprints": {"pair": {"nodes": {"r": routers}}},
        },
        tmp_path / "wired.run.json",
        recipe=({"wiring": {"pop": "pair", "wire_capacity": 100}},),
        workers=1,
    )
    run_jobs([job])
    run = read_run(job.output)
    assert run.status == "completed", run.issues
    (step,) = run_view(run, detail=True)["provenance"]["build"]["steps"]
    # The two wires of the other link end on both devices of each site.
    (link,) = step["single_device_links"]
    assert link == "thin"
    devices = step["single_device_links"][link]
    assert devices.keys() == {"A", "B"}
    assert all(device.startswith(f"{site}/r") for site, device in devices.items())


def _screen(result_batch, **request):
    _, batch = result_batch
    study = batch.study
    report = screen_report(
        study.report, coordinates={row.row: row.coordinates for row in batch.plan}
    )
    runs = [read_run(job.output) for job in batch.plan]
    screen = ScreenStudy.from_runs(runs, report=report)
    packed = ScreenStudy.from_summaries(
        [json.loads(json.dumps(screen_summary(run, report=report))) for run in runs],
        report=report,
    )
    request = check_screen_request("study", {"selection": {}, **request})
    answer = study_view(screen, **request)["extra_capacity"]
    # A summary that went through the cache gives the same answer.
    assert study_view(packed, **request)["extra_capacity"] == answer
    return answer


def _shown(answer):
    return {
        item["key"]: item["text"] or float(Fraction(item["value"]["exact"]))
        for item in answer["fields"]
    }


def test_study_compares_the_baseline_or_any_two_variants(tmp_path):
    compared = _compare(
        tmp_path,
        {
            "now": _design(10),
            "wide": _design(30, capex=200),
            "wider": _design(35, capex=300),
        },
    )
    answer = _screen(compared)
    assert (answer["before"], answer["after"]) == ("now", "wide")
    assert _shown(answer) == {
        "added_capex": 100,
        "added_limit": 20,
        "added_mean_delivery": 0,
        "capex_per_added_limit": 5,
        "capex_per_added_mean_delivery": "no gain",
        "reconnected_lines": "0",
    }
    cost, _, delivery, *_ = answer["fields"]
    assert cost["notes"] == ["only the equipment that the author priced"]
    assert delivery["notes"] == []
    assert [load["exact"] for load in delivery["planned"]] == ["10/1", "10/1"]
    (row,) = answer["rows"]
    assert (row["before"]["scale"]["exact"], row["after"]["scale"]["exact"]) == (
        "1/1",
        "3/1",
    )
    assert row["before"]["held"] == "A, out"

    step = _screen(compared, pair={"before": "wide", "after": "wider"})
    assert (step["before"], step["after"]) == ("wide", "wider")
    assert _shown(step)["added_limit"] == 5
    assert _shown(step)["capex_per_added_limit"] == "one grid step"
    # A variant that the selection left out is not compared.
    gone = _screen(compared, pair={"before": "wide", "after": "narrow"})
    assert (gone["before"], gone["after"]) == ("now", "wide")


def test_study_omits_growth_fields_when_no_limit_was_asked(tmp_path):
    designs = {"now": _design(10), "wide": _design(30)}
    for design in designs.values():
        del design["questions"]["most"]
    report = {key: value for key, value in REPORT.items() if key != "max_scale"}
    report.update(metrics=["bac"], bw_levels=[0.95])
    answer = _screen(_compare(tmp_path, designs, report))
    fields = _shown(answer)
    assert "added_mean_delivery" in fields
    assert "added_limit" not in fields
    assert "capex_per_added_limit" not in fields


@pytest.mark.parametrize(
    ("asked", "refused"), [("now", True), ("wide", True), ("wide", False)]
)
def test_study_keeps_a_limit_when_only_one_variant_asked(tmp_path, asked, refused):
    designs = {"now": _design(10), "wide": _design(30)}
    unasked = "wide" if asked == "now" else "now"
    del designs[unasked]["questions"]["most"]
    if refused:
        del designs[asked]["questions"]["most"]["resolution"]
    report = {key: value for key, value in REPORT.items() if key != "max_scale"}
    report.update(metrics=["bac"], bw_levels=[0.95])
    compared = _compare(tmp_path, designs, report)
    run = next(
        read_run(job.output) for job in compared[1].plan if job.row == f"{asked}-1"
    )
    assert run["most"].status == ("refused" if refused else "answered")
    answer = _screen(compared)
    assert _shown(answer)["added_limit"] == "not established"
    (limit,) = [item for item in answer["fields"] if item["key"] == "added_limit"]
    assert any("has no max_scale question" in note for note in limit["notes"])
    if refused:
        assert any("resolution" in note for note in limit["notes"])


def test_study_keeps_a_limit_that_the_search_did_not_establish(tmp_path):
    designs = {"now": _design(10), "wide": _design(30)}
    designs["wide"]["questions"]["most"]["up_to"] = 2
    answer = _screen(_compare(tmp_path, designs))
    assert _shown(answer)["added_limit"] == "not established"


def test_study_counts_the_seeds_that_have_no_price(tmp_path):
    after = {1: (20, 130), 2: (30, 400), 3: (10, 150)}
    designs = {("now", seed): _design(10) for seed in after}
    for seed, (capacity, capex) in after.items():
        designs["wide", seed] = _design(capacity, capex=capex)
    answer = _screen(_compare(tmp_path, designs))
    price = next(
        item for item in answer["fields"] if item["key"] == "capex_per_added_limit"
    )
    # 3 and 15 by seed; the third seed gains nothing.
    assert price["value"]["exact"] == "9/1"
    assert price["notes"] == ["median of 2 of 3 pairs", "left out: 1 no gain"]
    assert [row["coordinates"] for row in answer["rows"]] == [
        {"seed": 1},
        {"seed": 2},
        {"seed": 3},
    ]


def test_study_waits_for_both_rows_of_a_pair(tmp_path):
    designs = {
        (variant, seed): _design(rate, capex=capex)
        for variant, rate, capex in (("now", 10, 100), ("wide", 30, 200))
        for seed in (1, 2)
    }
    _, batch = _compare(tmp_path, designs)
    jobs = {job.row: job for job in batch.plan}
    report = screen_report(
        batch.study.report,
        coordinates={name: job.coordinates for name, job in jobs.items()},
    )
    running = ScreenStudy.from_runs(
        [read_run(jobs[name].output) for name in ("now-1", "wide-1", "now-2")],
        expected=list(jobs),
        report=report,
        running=True,
    )
    answer = study_view(running, selection={})["extra_capacity"]
    assert [row["coordinates"] for row in answer["rows"]] == [{"seed": 1}]
    assert _shown(answer)["capex_per_added_limit"] == 5


def test_study_keeps_the_gains_of_a_model_without_prices(tmp_path):
    now, wide = _unpriced(_design(10), _design(30))
    answer = _screen(_compare(tmp_path, {"now": now, "wide": wide}))
    assert _shown(answer) == {
        "added_capex": "no prices",
        "added_limit": 20,
        "added_mean_delivery": 0,
        "capex_per_added_limit": "no prices",
        "capex_per_added_mean_delivery": "no prices",
        "reconnected_lines": "0",
    }
    assert answer["fields"][0]["notes"] == ["the models state no prices of equipment"]
    assert len(answer["rows"]) == 1
