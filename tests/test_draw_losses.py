"""How often and how much the draws of a placement lose, against counts by hand."""

from __future__ import annotations

import json
from collections import defaultdict
from fractions import Fraction
from math import ceil, comb

import netlab_model as nm
import pytest

import netlab
from netlab import ModelJob, compare, read_run, readings, run_jobs
from netlab._draws import DrawDifference, Draws, compare_draws
from netlab._screen_study import ScreenStudy, study_view
from netlab.metrics.losses import draw_share, placement_losses
from netlab.metrics.model import _UnavailableReading, placement_bandwidth
from netlab.views import screen_summary, summary_text, summary_view

DRAWS = 40


def _model(
    sigma=0.5, seed=3, capacity=100, spare=0, iterations=DRAWS, gold=60, **question
):
    """One link, and beside it ``spare`` more, carry gold first and then bulk."""
    links = {"main": {"ends": ["A", "B"], "capacity": capacity}}
    if spare:
        links["spare"] = {"ends": ["A", "B"], "capacity": spare}
    scale = {"mean": 1, "distribution": "lognormal", "sigma": sigma}
    return {
        "units": {"rate": "Gb/s", "resolution": 2**-10},
        "network": {"nodes": {"A": {}, "B": {}}, "links": links},
        "domains": {
            "net": {"nodes": "**", "forwarding": {"routing": "shortest_paths"}}
        },
        "demands": {
            "gold": {"source": "A", "destination": "B", "rate": gold, "priority": 0},
            "bulk": {"source": "A", "destination": "B", "rate": 30, "priority": 1},
        },
        "rules": [{"demands": "**", "set": {"scale": scale}}] if sigma else [],
        "failures": {
            "cut": {
                "modes": [
                    {"weight": 3, "failures": []},
                    {"weight": 1, "failures": [{"links": "**", "any": 1}]},
                ]
            }
        },
        "questions": {
            "asked": {
                "type": "placement",
                "demands": ["gold", "bulk"],
                "failures": "cut",
                "iterations": iterations,
                "seed": seed,
                **question,
            }
        },
    }


def _run(tmp_path, name="row", **changes):
    job = ModelJob(name, _model(**changes), tmp_path / f"{name}.run.json", workers=1)
    assert run_jobs([job])[name].status == "completed"
    return job.output


def _by_hand(path, capacity=100):
    """Fill the link with gold and then bulk, from the factors of each saved draw."""
    record = json.loads(path.read_text())
    (answer,) = record["questions"][0]["observation"]["document"]["answers"]
    q = Fraction(answer["q"])
    found = []
    for case in answer["result"]["studies"][0]["cases"]:
        if not case["occurrences"]:
            continue
        room = Fraction(0 if case["causes"] else capacity)
        amounts = {}
        for name, rate in (("gold", 60), ("bulk", 30)):
            factor = Fraction(case["demand_factors"][name])
            offered = ceil(rate * factor / q) * q
            delivered = min(offered, room)
            room -= delivered
            amounts[name] = offered, delivered
        found.append(amounts)
    return found


def test_the_shares_of_draws_match_a_link_filled_by_hand(tmp_path):
    limits = [{"demands": "gold", "limit": 0.1}, {"demands": "bulk", "limit": 0.5}]
    path = _run(tmp_path, max_loss_ratio=limits)
    cases = _by_hand(path)
    assert len(cases) == DRAWS
    losses = placement_losses(read_run(path), "asked")
    assert losses is not None and losses.draws == DRAWS
    assert [item.priority for item in losses.classes] == [None, 0, 1]
    for item, names in zip(
        losses.classes, (("gold", "bulk"), ("gold",), ("bulk",)), strict=True
    ):
        offered = [sum(case[name][0] for name in names) for case in cases]
        delivered = [sum(case[name][1] for name in names) for case in cases]
        pairs = list(zip(offered, delivered, strict=True))
        assert set(item.demands) == set(names)
        assert item.loss_probability.count == sum(y < x for x, y in pairs)
        assert 0 < item.loss_probability.count < DRAWS
        assert item.loss_probability.interval is None
        assert item.lost_volume_ratio == 1 - Fraction(sum(delivered), sum(offered))
        shares = sorted((y / x for x, y in pairs), reverse=True)
        assert sorted(item.satisfied_demand.values(), reverse=True) == shares
        # Of 40 draws, 36 deliver at least the 36th greatest share.
        assert item.satisfied_at(0.9) == shares[35]
        # A draw that asks for less than the mean is no loss of availability.
        assert (item.area, item.bandwidth) == (None, None)
    broken = [
        {i for i, case in enumerate(cases) if 1 - case[name][1] / case[name][0] > limit}
        for name, limit in (("gold", Fraction(1, 10)), ("bulk", Fraction(1, 2)))
    ]
    assert [row.violation_rate.count for row in losses.limits] == [*map(len, broken)]
    assert [row.demands for row in losses.limits] == [("gold",), ("bulk",)]
    assert losses.violation_rate.count == len(broken[0] | broken[1])


def test_the_healthy_case_stays_out_of_the_shares(tmp_path):
    # At the mean the link of 80 loses 10 of 90. With a sigma this small a draw
    # that fails nothing loses as well, and the healthy case is not a 41st draw.
    path = _run(tmp_path, sigma=0.001, capacity=80, max_loss_ratio=0.5)
    record = read_run(path)
    losses = placement_losses(record, "asked")
    whole = losses.classes[0]
    assert (whole.loss_probability.count, whole.loss_probability.draws) == (40, 40)
    assert len(whole.satisfied_demand) == 40 and 0 not in whole.satisfied_demand
    cut = sum(bool(case.causes) for case in record["asked"].cases if case.weight)
    assert losses.violation_rate.share == Fraction(cut, 40)
    (question,) = summary_view(record)["questions"]
    assert question["studies"][0]["healthy"]["lost"]["exact"] == "10/1"


def test_constant_demand_counts_each_case_by_its_draws(tmp_path):
    # Nothing is lost unless the link is cut, and then everything is.
    path = _run(tmp_path, sigma=None)
    record = read_run(path)
    cases = [case for case in record["asked"].cases if case.weight]
    assert len(cases) == 2
    cut = sum(case.weight for case in cases if case.causes)
    losses = placement_losses(record, "asked")
    for item in losses.classes:
        assert item.loss_probability.count == cut
        assert item.lost_volume_ratio == Fraction(cut, 40)
    assert losses.limits == () and losses.violation_rate is None


def _tail(count, draws, chance):
    """The chance of ``count`` or more events in ``draws``."""
    return sum(
        comb(draws, k) * chance**k * (1 - chance) ** (draws - k)
        for k in range(count, draws + 1)
    )


@pytest.mark.parametrize(("count", "draws"), [(1, 40), (25, 400), (39, 40)])
def test_an_interval_leaves_half_the_significance_on_each_side(count, draws):
    low, high = draw_share(count, draws, 0.05).interval
    assert _tail(count, draws, low) == pytest.approx(0.025, rel=1e-6)
    assert 1 - _tail(count + 1, draws, high) == pytest.approx(0.025, rel=1e-6)


def test_an_interval_without_an_event_is_one_sided_at_zero():
    # (1 - high) ** 40 = 0.025.
    low, high = draw_share(0, 40, 0.05).interval
    assert low == 0 and high == pytest.approx(1 - 0.025 ** (1 / 40))
    low, high = draw_share(40, 40, 0.05).interval
    assert high == 1 and low == pytest.approx(0.025 ** (1 / 40))


@pytest.mark.parametrize("significance", [0, 1, True, "0.05"])
def test_a_significance_lies_between_zero_and_one(tmp_path, significance):
    run = netlab.run(nm.build_model(_model(iterations=2)), workers=1)
    with pytest.raises(ValueError, match="significance must be between zero and one"):
        placement_losses(run, "asked", significance=significance)


def test_a_draw_without_an_answer_leaves_no_share(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from netlab.results import Case

    record = read_run(_run(tmp_path, iterations=5))
    failed = property(
        lambda case: SimpleNamespace(message="no route") if case.index == 4 else None
    )
    monkeypatch.setattr(Case, "failure", failed)
    with pytest.raises(_UnavailableReading, match="Case 4 failed: no route"):
        placement_losses(record, "asked")


def test_text_and_json_say_the_same_with_the_words_of_the_author(tmp_path):
    limits = [
        {"demands": {"match": {"priority": {"<=": 0}}}, "limit": 0.1},
        {"demands": "bulk", "limit": 0.5},
    ]
    path = _run(tmp_path, max_loss_ratio=limits)
    run = read_run(path)
    plain, stated = (
        summary_view(run, report=report)
        for report in (None, {"metrics": ["draw_losses"], "significance": 0.1})
    )
    assert "interval" not in summary_text(plain)
    text = summary_text(stated)
    (question,) = stated["questions"]
    view = question["studies"][0]["draw_losses"]
    assert (view["draws"], view["significance"]) == (40, 0.1)
    rows = [*view["classes"], *view["limits"]]
    assert all(row["text"] in text for row in rows)
    count = view["classes"][0]["loss_probability"]["count"]
    assert f"traffic lost in {100 * count / 40:.1f}% of draws (90% interval" in text
    assert "max_loss_ratio 10% for priority <= 0 broken in" in text
    assert "max_loss_ratio 50% for bulk broken in" in text
    assert "priority 1: traffic lost in" in text
    assert "uncertain demand: gold, bulk lognormal, sigma 0.5" in text
    assert [row["covers"] for row in view["limits"]] == [["gold"], ["bulk"]]


def _study(tmp_path, variants, seeds=(3, 4), *, axis="variant", **report):
    """One row for each variant and seed, with the readings of the draws."""
    report = {
        "metrics": ["bac", "draw_losses"],
        "bw_levels": [0.9],
        "placement": "asked",
        "failure_study": "cut",
        "axis": axis,
        "baseline": next(iter(variants)),
        **report,
    }
    jobs = [
        ModelJob(
            f"{name}-{seed}",
            _model(seed=seed, **change),
            tmp_path / f"{name}-{seed}.run.json",
            coordinates={axis: name, "seed": seed},
            workers=1,
            **readings(report),
        )
        for name, change in variants.items()
        for seed in seeds
    ]
    result = compare(jobs, run_jobs(jobs), report=report)
    return result, summary_view(result, rows=jobs, report=report)


def test_a_sweep_gives_the_shares_by_variant_and_pools_the_seeds(tmp_path):
    result, view = _study(
        tmp_path, {"calm": {"sigma": 0.1}, "wild": {"sigma": 0.8}}, significance=0.05
    )
    table = {item["metric"]: item for item in view["metrics"]}
    assert "draw_losses.satisfied_at_90" in table
    for name, cell in zip(
        ("calm", "wild"), table["draw_losses.loss_probability"]["variants"], strict=True
    ):
        counts = [
            result["rows"][f"{name}-{seed}"]["draw_losses"]["value"]["losses"]
            .classes[0]
            .loss_probability.count
            for seed in (3, 4)
        ]
        assert (cell["draws"]["count"], cell["draws"]["draws"]) == (sum(counts), 80)
        share = draw_share(sum(counts), 80, 0.05)
        assert tuple(cell["draws"]["interval"].values()) == share.interval
    # The question states no limit, so no share of draws can break one.
    assert "reason" in table["draw_losses.violation_rate"]
    reasons = result["rows"]["calm-3"]["draw_losses"]["reasons"]
    assert reasons == {"violation_rate": "Question 'asked' states no limit"}


def test_drawn_demand_has_no_availability_against_the_healthy_delivery(tmp_path):
    # The link carries every draw, so no draw loses anything. A draw below the
    # mean would still count as a loss of availability.
    report = {"metrics": ["bac", "cost_power", "delivered", "draw_losses"]}
    result, view = _study(
        tmp_path,
        {"base": {"capacity": 10**6}, "wider": {"capacity": 2 * 10**6}},
        (3,),
        reliable_bw_level=0.9,
        **report,
    )
    row = result["rows"]["base-3"]
    assert row["bac"]["status"] == "not established"
    assert "the demand is drawn" in row["bac"]["reason"]
    assert row["delivered"]["value"]["amount"] == 90
    cost = row["cost_power"]
    assert cost["value"]["cost_per_healthy_delivery"] is not None
    assert cost["value"]["cost_per_reliable_delivery"] is None
    assert "the demand is drawn" in cost["reason"]
    table = {item["metric"]: item for item in view["metrics"]}
    assert "reason" in table["bac.area"]
    run = read_run(tmp_path / "base-3.run.json")
    assert placement_bandwidth(run, "asked", probabilities=[0.9]) is None
    (question,) = summary_view(run)["questions"]
    (study,) = question["studies"]
    assert (study["area"], study["bandwidth_shares"]) == (None, [])
    assert all(item["area"] is None for item in study["draw_losses"]["classes"])
    assert "BAC" not in summary_text(summary_view(run))


def test_the_levels_of_the_satisfied_demand_come_from_the_report(tmp_path):
    path = _run(tmp_path)
    shares = sorted(
        (
            Fraction(sum(y for _, y in case.values()), sum(x for x, _ in case.values()))
            for case in _by_hand(path)
        ),
        reverse=True,
    )
    run = read_run(path)
    # Of 40 draws, half are 20 and 90 % are 36.
    for report, levels in (
        ({}, {0.9: shares[35]}),
        ({"bw_levels": [0.5, 0.9]}, {0.5: shares[19], 0.9: shares[35]}),
    ):
        view = summary_view(run, report={"metrics": ["draw_losses"], **report})
        whole = view["questions"][0]["studies"][0]["draw_losses"]["classes"][0]
        assert {
            row["probability"]: Fraction(row["share"]["exact"])
            for row in whole["satisfied_demand"]
        } == levels
        for level in levels:
            assert f"{100 * level:g}%" in whole["text"]
        summary = json.loads(json.dumps(screen_summary(run, report=report)))
        study = ScreenStudy.from_summaries([summary], report=report)
        block = study_view(study, selection={})["draw_losses"]
        cells = block["rows"][0]["classes"][0]["cells"]
        assert {
            float(key.partition(":")[2]): Fraction(cell["value"]["exact"])
            for key, cell in cells.items()
            if key.startswith("satisfied:")
        } == levels


def test_a_draw_that_asks_for_nothing_has_no_part_in_the_satisfied_demand(tmp_path):
    # The failure takes A, the source of all traffic, so its draws offer nothing.
    model = _model(capacity=80)
    model["failures"]["cut"]["modes"][1]["failures"] = [{"nodes": "A"}]
    job = ModelJob("row", model, tmp_path / "row.run.json", workers=1)
    assert run_jobs([job])["row"].status == "completed"
    run = read_run(job.output)
    whole = placement_losses(run, "asked").classes[0]
    offers = [
        sum(rate.amount for rate in case.offered.values())
        for case in run["asked"].cases
        if case.weight
    ]
    shares = sorted((min(1, Fraction(80, x)) for x in offers if x), reverse=True)
    assert 0 < len(shares) < 40
    assert whole.satisfied_at(0.9) == shares[ceil(Fraction(9, 10) * len(shares)) - 1]
    text = summary_text(summary_view(run))
    assert "90% of draws with positive demand deliver at least" in text


def test_a_longer_sample_is_no_different_demand(tmp_path):
    variants = {"short": {"iterations": 5}, "long": {"iterations": 9}}
    _, view = _study(tmp_path, variants, (3,))
    drawn = view["draw_comparison"]
    assert drawn["pairs"] == {
        "total": 1,
        "different_demand": 0,
        "rounded_demand": 0,
        "different_failures": 0,
        "unshared_failures": 0,
        "unpaired_draws": 1,
    }
    assert drawn["text"] == (
        "draws of one row only in 1 of 1 pair: 4 of 9 draws between short and long "
        "at seed=3"
    )


def test_compare_says_which_draws_offer_other_demand(tmp_path):
    variants = {
        "base": {},
        "wider": {"capacity": 120},
        "wilder": {"sigma": 0.6},
        "heavier": {"gold": 61},
    }
    _, view = _study(tmp_path, variants, seeds=(3,))
    drawn = view["draw_comparison"]
    assert drawn["pairs"]["total"] == 3
    # A wider link meets the same draws. The others have the same seed and number
    # of draws, and wilder has the same mean, but every draw offers other traffic.
    assert {
        example["variants"][1]: (example["demand"], example["failures"])
        for example in drawn["examples"]
    } == {"wilder": (40, 0), "heavier": (40, 0)}
    text = summary_text(view)
    assert "different demand draws in 2 of 3 pairs: 40 of 40 draws" in text


def test_other_demand_puts_no_number_on_added_capacity(tmp_path):
    _, view = _study(
        tmp_path,
        {"base": {}, "wider": {"capacity": 120}, "wilder": {"sigma": 0.6}},
        (3,),
    )
    wider, wilder = (
        item["added_mean_delivery"] for item in view["added_capacity"][-2:]
    )
    assert wider["median"] is not None and wilder["median"] is None
    assert wilder["reasons"] == ["the rows have different demand in 40 of 40 draws"]


def _draws(demand, causes, quantum="1"):
    offer = dict(key=demand, split=demand, quantum=quantum, unit="Gb/s", factor=1)
    return Draws(len(causes), {**offer, "units": None}, tuple(map(tuple, causes)))


@pytest.mark.parametrize(
    ("before", "after", "expected"),
    [
        # The same failures in another order: draws 1 and 2 no longer pair.
        (
            _draws([*"abc"], ["x", "y", ""]),
            _draws([*"abc"], ["y", "x", ""]),
            (3, 0, 2, 0, 0),
        ),
        # Without an order only the number of each outcome can be compared.
        (
            _draws("a", ["x", "y", ""]),
            _draws("a", ["y", "x", ""]),
            (3, 0, 0, 0, 0),
        ),
        (
            _draws("a", ["x", "x", "y"]),
            _draws("a", ["x", "y", "y"]),
            (3, 0, 1, 0, 0),
        ),
        # Only the later design has z, so its failure is no change of a shared one.
        (
            _draws([*"abc"], ["x", "", ""]),
            _draws([*"abc"], ["x", "z", ""]),
            (3, 0, 0, 1, 0),
        ),
        (
            _draws([*"abc"], ["", "", ""]),
            _draws([*"abd"], ["", "", ""]),
            (3, 1, 0, 0, 0),
        ),
        # One digest for every draw, against one for each.
        (_draws("a", ["", ""]), _draws([*"ab"], ["", ""]), (2, 1, 0, 0, 0)),
        # A sample of one draw is drawn demand as well.
        (_draws(["a"], [""]), _draws(["b"], [""]), (1, 1, 0, 0, 0)),
        # The third draw has no pair. It differs from nothing.
        (_draws([*"ab"], ["", "x"]), _draws([*"abc"], ["", "x", "x"]), (2, 0, 0, 0, 1)),
        (_draws("a", ["", "x"]), _draws("a", ["", "x", "x"]), (2, 0, 0, 0, 1)),
    ],
)
def test_draws_are_compared_by_their_number(before, after, expected):
    assert compare_draws(before, after) == DrawDifference(*expected)


def test_merged_cases_count_each_failure_combination_in_both_comparisons(tmp_path):
    report = dict(
        metrics=["draw_losses"],
        bw_levels=[0.9],
        placement="asked",
        failure_study="mix",
        axis="variant",
        baseline="a",
    )
    jobs = []
    for name, seed in (("a", 3), ("b", 4)):
        model = _model(sigma=0, iterations=8, seed=seed, failures="mix")
        model["physical"] = {"spare": {}}
        model["failures"] = {
            "F": {"physical": "spare"},
            "mix": {
                "modes": [
                    {"weight": 1, "failures": []},
                    {"weight": 1, "failures": ["F"]},
                ]
            },
        }
        jobs.append(
            ModelJob(
                name,
                model,
                tmp_path / f"{name}.json",
                workers=1,
                coordinates={"variant": name},
                **readings(report),
            )
        )
    batch = run_jobs(jobs)
    for name, count in (("a", 3), ("b", 6)):
        (case,) = batch[name]["asked"].cases
        assert [(bool(c), w) for c, w in case.cause_weights] == [
            (False, 8 - count),
            (True, count),
        ]
    result = compare(jobs, batch, report=report)
    assert result["draw_differences"] == (DrawDifference(8, 0, 3, 0, 0),)
    study = ScreenStudy.from_summaries(
        [screen_summary(batch[job.row]) for job in jobs], report=report
    )
    notes = study_view(study, selection={})["draw_losses"]["notes"]
    assert any("3 of 8 draws between a and b" in note for note in notes)


def test_each_limit_counts_the_draws_that_it_judges(tmp_path):
    # The first two differ only in the threshold, the last two in what they select.
    limits = {3: ("gold", 0.1), 4: ("gold", 0.9), 5: ("bulk", 0.9)}
    summaries, coordinates, broken = [], {}, {}
    for seed, (demands, limit) in limits.items():
        path = _run(
            tmp_path,
            f"asked-{seed}",
            sigma=0.5,
            seed=seed,
            max_loss_ratio=[{"demands": demands, "limit": limit}],
        )
        run = read_run(path)
        (one,) = placement_losses(run, "asked").limits
        broken[seed] = one.violation_rate.count
        coordinates[f"asked-{seed}"] = {"sigma": 0.5, "seed": seed}
        summaries.append(json.loads(json.dumps(screen_summary(run))))
    study = ScreenStudy.from_summaries(
        summaries, report={"axis": "sigma", "coordinates": coordinates}
    )
    block = study_view(study, selection={})["draw_losses"]
    assert [item["text"] for item in block["limits"]] == [
        "max_loss_ratio 10% for gold",
        "max_loss_ratio 90% for gold",
        "max_loss_ratio 90% for bulk",
    ]
    (row,) = block["rows"]
    cells = [row["limits"][item["key"]] for item in block["limits"]]
    assert [cell["value"]["count"] for cell in cells] == list(broken.values())
    assert [cell["value"]["draws"] for cell in cells] == [40, 40, 40]
    assert all(
        cell["note"].endswith("40 of 120 draws have this limit") for cell in cells
    )
    assert broken[3] > broken[4]


def test_the_study_screen_gives_the_same_counts(tmp_path):
    limits = [{"demands": "gold", "limit": 0.1}, {"demands": "bulk", "limit": 0.5}]
    report = {"axis": "sigma", "baseline": 0.5, "significance": 0.05}
    summaries, found, coordinates = [], defaultdict(list), {}
    for sigma in (0.5, 0.6):
        for seed in (3, 4):
            name = f"{sigma}-{seed}"
            path = _run(tmp_path, name, sigma=sigma, seed=seed, max_loss_ratio=limits)
            run = read_run(path)
            found[sigma].append(placement_losses(run, "asked"))
            coordinates[name] = {"sigma": sigma, "seed": seed}
            summaries.append(json.loads(json.dumps(screen_summary(run))))
    study = ScreenStudy.from_summaries(
        summaries, report={**report, "coordinates": coordinates}
    )
    view = study_view(study, selection={})
    block = view["draw_losses"]
    assert block["priorities"] == [None, 0, 1]
    # The curve and the failures are not split by priority, so they say whose loss it is.
    distribution = view["distribution"]
    assert distribution["past"]["label"] == "Draws losing traffic, all demands"
    assert (
        distribution["label"] == "Delivery as a share of offered traffic, all demands"
    )
    pooled = {
        item["variant"]: Fraction(item["past"]["share"]["exact"])
        for item in distribution["series"]
        if item["seed"] is None
    }
    for row in block["rows"]:
        shares = {
            item["priority"]: Fraction(item["cells"]["losing"]["value"]["exact"])
            for item in row["classes"]
        }
        assert shares[0] < shares[None] == pooled[row["variant"]]
    assert [(item["text"], item["priorities"]) for item in block["limits"]] == [
        ("max_loss_ratio 10% for gold", [None, 0]),
        ("max_loss_ratio 50% for bulk", [None, 1]),
    ]
    for row in block["rows"]:
        first, second = found[row["variant"]]
        pairs = zip(row["classes"], first.classes, second.classes, strict=True)
        for shown, a, b in pairs:
            count = a.loss_probability.count + b.loss_probability.count
            share = draw_share(count, 80, 0.05)
            cell = shown["cells"]["losing"]
            assert cell["value"]["count"] == count
            assert tuple(cell["value"]["interval"].values()) == share.interval
            middle = (a.lost_volume_ratio + b.lost_volume_ratio) / 2
            volume = Fraction(shown["cells"]["volume"]["value"]["exact"])
            assert volume == middle
        for name, a, b in zip(
            block["limits"], first.limits, second.limits, strict=True
        ):
            count = a.violation_rate.count + b.violation_rate.count
            assert row["limits"][name["key"]]["value"]["count"] == count
    assert any("40 of 40 draws between 0.5 and 0.6" in note for note in block["notes"])
    assert block["notes"][0] == "Uncertain demand: gold, bulk lognormal, sigma 0.5, 0.6"
    demand, comparison = block["findings"]
    assert demand == block["notes"][0]
    assert "40 of 40 draws between 0.5 and 0.6" in comparison
    assert not block["explanations"]
    assert block["sample"] == {"draws": 80, "confidence": "95%"}
    # Only the first seed remains in common. Its volume is the median, while
    # the probabilities still count every draw of each variant.
    partial = ScreenStudy.from_summaries(
        summaries[:-1], report={**report, "coordinates": coordinates}
    )
    lines = study_view(partial, selection={})["draw_losses"]["rows"]
    for row in lines:
        first = found[row["variant"]][0]
        for shown, expected in zip(row["classes"], first.classes, strict=True):
            cells = shown["cells"]
            assert (
                Fraction(cells["volume"]["value"]["exact"])
                == expected.lost_volume_ratio
            )
            assert cells["volume"]["note"] == "1 of 2 seeds · 1 excluded"
            assert cells["losing"]["value"]["draws"] == (
                80 if row["variant"] == 0.5 else 40
            )
    # Two capacities in one row of the table are two questions, not one sample.
    for name, capacity in zip(coordinates, (1, 2, 1, 2), strict=True):
        coordinates[name]["capacity"] = capacity
    mixed = ScreenStudy.from_summaries(
        summaries, report={**report, "coordinates": coordinates}
    )
    view = study_view(mixed, selection={})
    # No pair of variants has a price, a scale or a comparable delivery.
    assert view["extra_capacity"] is None
    (delivered,) = [item for item in view["metrics"] if item["key"] == "area"]
    assert delivered["label"] == "Delivered under failures and uncertain demand"
    assert delivered["note"] == "mean by draws, median of points"
    rows = view["draw_losses"]["rows"]
    assert {row["reason"] for row in rows} == {"choose one value of capacity"}

    for point in coordinates.values():
        point["capacity"] = 1
    fixed = ScreenStudy.from_summaries(
        summaries[:-1], report={**report, "coordinates": coordinates}
    )
    for row in study_view(fixed, selection={})["draw_losses"]["rows"]:
        for item in row["classes"]:
            assert item["cells"]["volume"]["note"] == "1 of 2 points · 1 excluded"
