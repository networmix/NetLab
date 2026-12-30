"""The variants of a study side by side, against its comparison and counts by hand."""

from __future__ import annotations

import json
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from random import Random

import pytest

from netlab import (
    ModelJob,
    Quantity,
    ReadingGap,
    TimeSelection,
    compare,
    losses,
    read_run,
    readings,
    run_jobs,
)
from netlab._comparison import ScalarReading, _effect, curve_facts
from netlab._screen_data import CaseRef, Observation, Reading
from netlab._screen_questions import QuestionScope
from netlab._screen_study import ScreenStudy, _steps, study_view
from netlab._screen_variants import (
    _band,
    _beside,
    _ending,
    _most_excused,
    _Row,
    _thin,
    _time_overview,
)
from netlab.metrics.bandwidth import _availability
from netlab.metrics.distributions import curve_edge
from netlab.views import (
    screen_report,
    screen_summary,
    summary_view,
    table_view,
    variants_view,
)

F = Fraction
METRICS = ["bac", "delivered", "draw_losses", "alpha_star"]


def test_zero_baseline_disables_the_ratio_and_keeps_the_difference():
    pairs = [("a", "x"), ("b", "y"), ("c", "z")]
    values = {"a": F(0), "x": F(1), "b": F(0), "y": F(0), "c": F(4), "z": F(2)}
    ratio = _effect("loss", pairs, values, "ratio", None, declared=True)
    assert ratio["exact_estimate"] is None
    assert ratio["pairs"] == {"usable": 1, "planned": 3}
    assert ratio["zero_pairs"] == {"both": 1, "baseline": 1}
    difference = _effect("loss", pairs, values, "difference", None, declared=True)
    assert difference["exact_estimate"] == F(-1, 3)
    assert difference["pairs"] == {"usable": 3, "planned": 3}
    ratio = _effect("loss", pairs[1:], values, "ratio", None, declared=True)
    assert ratio["exact_estimate"] == F(1, 2)
    assert ratio["zero_pairs"] == {"both": 1, "baseline": 0}


class _Record:
    """The parts of a read record that the excused row uses."""

    unread = None

    def __init__(self, *observations):
        self.observations = observations


class _Study:
    unavailable, running = {}, False


def _excusing(run, index, amount, *, weight=1, timed=False, basis="case", gap=None):
    key = "excused_volume" if timed else "excused"
    unit = ("Gb/s", "s") if timed else "Gb/s"
    known = {} if amount is None else {key: Reading(F(amount), unit)}
    return Observation(
        CaseRef(run, "ask", 0, index, timed),
        "fail",
        [],
        "chance",
        F(weight),
        known,
        False,
        (),
        None,
        basis=basis,
        time_gap=gap,
    )


_ASKED = QuestionScope("ask", "fail")


def _excused_rows(records, scope=_ASKED):
    """The view for variants whose runs are given by name, with their addresses."""
    groups = {
        (str, name): [_Row(run, {}) for run in runs] for name, runs in records.items()
    }
    ready = {
        run: record
        for runs in records.values()
        for run, record in runs.items()
        if record is not None
    }
    addresses = {key: key[1] for key in groups}
    return _most_excused(_Study(), groups, addresses, ready, scope)


@pytest.mark.parametrize("timed", [False, True])
def test_the_most_excused_traffic_is_the_largest_of_a_variant_with_its_case(timed):
    def one(*args, **more):
        return _excusing(*args, timed=timed, **more)

    # A case that cannot happen, the run without failures and another question do not count.
    apart = replace(one("a1", 8, 900), ref=CaseRef("a1", "other", 0, 8, timed))
    calm = one("a1", 9, 900, basis="control")
    first = _Record(one("a1", 1, 5), one("a1", 2, 30), one("a1", 3, 90, weight=0))
    first.observations += (apart, calm)
    found = _excused_rows(
        {
            "a": {"a1": first, "a2": _Record(one("a2", 4, 40), one("a2", 5, 10))},
            "b": {"b1": _Record(one("b1", 1, 0)), "b2": _Record(one("b2", 1, 0))},
            "c": {"c1": _Record(one("c1", 1, None)), "c2": _Record(one("c2", 1, 0))},
            "d": {"d1": _Record(one("d1", 1, 7)), "d2": None},
        }
    )
    assert found["key"] == ("excused_volume" if timed else "excused")
    most, none, unknown, bound = found["variants"]
    index = "run_index" if timed else "case_index"
    assert (most["value"]["approx"], most["bound"]) == (40, "exact")
    assert (most["case_ref"]["record_revision"], most["case_ref"][index]) == ("a2", 4)
    assert [point["value"]["approx"] for point in most["points"]] == [30, 40]
    # Nothing excused is 0. What was not recorded is not, and leaves only a lower bound.
    assert (none["value"]["approx"], none["bound"]) == (0, "exact")
    assert unknown["value"] is None
    assert [gap["kind"] for gap in unknown["gaps"]] == ["not_recorded"]
    assert (bound["value"]["approx"], bound["bound"]) == (7, "at_least")
    assert bound["runs"] == {"used": 1, "planned": 2}


def test_a_study_that_excuses_nothing_has_no_row_of_excused_traffic():
    nothing = {"a": {"a1": _Record(_excusing("a1", 1, 0))}}
    unknown = {"b": {"b1": _Record(_excusing("b1", 1, None)), "b2": None}}
    assert _excused_rows(nothing | unknown) is None
    assert _excused_rows(nothing, None) is None


def test_timed_maxima_give_only_positive_bounds_for_incomplete_reads():
    def row(index, readings, gap=None):
        return Observation(
            CaseRef("record", "timed", 0, index, True),
            "failures",
            [],
            "chance",
            F(1, 3),
            readings,
            False,
            (),
            None,
            time_gap=gap,
        )

    stop = ReadingGap(
        "stopped",
        "budget_exceeded",
        (Quantity(F(0), "s"), Quantity(F(1), "s")),
        Quantity(F(10), "s"),
    )
    rate = "Gb/s"
    volume = (rate, "s")
    rows = [
        row(1, {"loss": Reading(F(1), volume), "peak_loss": Reading(F(0), rate)}),
        row(2, {"loss": Reading(F(0), volume), "peak_loss": Reading(F(0), rate)}),
        row(3, {"recorded_loss": Reading(F(2), volume)}, stop),
    ]
    metrics = _time_overview(rows, 1)["metrics"]
    peak, loss = metrics["peak_loss"], metrics["loss"]
    assert (peak["value"], peak["bound"], peak["known"], peak["total"]) == (
        None,
        None,
        2,
        3,
    )
    assert (loss["value"]["exact"], loss["bound"], loss["case_ref"]["run_index"]) == (
        "2/1",
        "at_least",
        3,
    )
    assert loss["gaps"] == [{**stop.view(), "count": 1}]
    missing = ReadingGap("not_run")
    loss = _time_overview(rows[:2], 2, [missing])["metrics"]["loss"]
    assert (
        loss["value"]["exact"],
        loss["bound"],
        loss["known"],
        loss["failure_total"],
    ) == (
        "1/1",
        "at_least",
        2,
        2,
    )
    assert loss["gaps"] == [{**missing.view(), "count": 1}]
    assert loss["gaps"][0]["message"] == "This was not simulated."

    mixed = _time_overview(
        [rows[0], row(4, {"loss": Reading(F(1), ("Mb/s", "s"))})], 1
    )["metrics"]["loss"]
    assert mixed["value"] is None
    (gap,) = mixed["gaps"]
    assert (gap["state"], gap["message"], gap["count"]) == (
        "Different units",
        "The readings use different units.",
        2,
    )


def linked_study(
    folder,
    *,
    unit="Gb/s",
    scale=1,
    rates=(10, 8),
    variants=None,
    extra_growth=False,
    **changes,
):
    """Two links carry the demand. Down are x in 30% of time, y in 10%, both in 10%."""
    report = {
        "metrics": METRICS,
        "placement": "placed",
        "failure_study": "f",
        "max_scale": "growth",
        "axis": "design",
        "baseline": "thin",
        "bw_levels": [0.5, 0.9],
        **changes,
    }
    folder.mkdir()
    modes = [(5, []), (3, ["x"]), (1, ["y"]), (1, ["x", "y"])]
    jobs = []
    for rate in rates:
        for design, (x, y) in (variants or {"thin": (6, 4), "wide": (10, 10)}).items():
            document = {
                "units": {"rate": unit, "resolution": 1},
                "network": {
                    "nodes": {"A": {}, "T": {}},
                    "links": {
                        name: {"ends": ["A", "T"], "capacity": capacity * scale}
                        for name, capacity in (("x", x), ("y", y))
                    },
                },
                "domains": {
                    "wan": {
                        "nodes": "**",
                        "forwarding": {
                            "routing": "centralized_te",
                            "admission": "controlled",
                        },
                    }
                },
                "demands": {
                    "d": {"source": "A", "destination": "T", "rate": rate * scale}
                },
                "failures": {
                    "f": {
                        "modes": [
                            {"weight": w, "failures": [{"links": n} for n in down]}
                            for w, down in modes
                        ]
                    }
                },
                "questions": {
                    "placed": {"type": "placement", "demands": "**", "failures": "f"},
                    "growth": {
                        "type": "max_scale",
                        "demands": "**",
                        "resolution": 0.01,
                    },
                },
            }
            if extra_growth:
                document["questions"]["growth-loose"] = {
                    **document["questions"]["growth"],
                    "resolution": 0.1,
                }
            name = f"{design}-{rate}"
            jobs.append(
                ModelJob(
                    name,
                    document,
                    folder / f"{name}.run.json",
                    coordinates={"load": rate, "design": design},
                    workers=1,
                    **readings(report),
                )
            )
    return jobs, run_jobs(jobs, report=report)


def _screen(plan, jobs):
    """The study as a workspace reads it, from summaries that were JSON."""
    report = screen_report(
        plan.report, coordinates={row.row: dict(row.coordinates) for row in plan.rows}
    )
    return ScreenStudy.from_summaries(
        [
            json.loads(json.dumps(screen_summary(read_run(job.output), report=report)))
            for job in jobs
        ],
        expected=[row.row for row in plan.rows],
        report=report,
    )


@pytest.fixture(scope="module")
def solved(tmp_path_factory):
    folder = tmp_path_factory.mktemp("variants")
    jobs, batch = linked_study(folder / "gigabit")
    return jobs, batch, _screen(batch.study, jobs)


def _coordinate(name):
    return {"type": "str", "value": name}


def _metric(view, name):
    (found,) = [one for one in view["metrics"] if one["metric"] == name]
    return found


def _exact(value):
    return Fraction(value["exact"])


@pytest.mark.parametrize("reference", ["cross", "copy", "one"])
def test_missing_medians_compare_all_points(solved, reference):
    *_, study = solved
    metric = "cost_power.cost_per_reliable_delivery"
    report = {
        **study.report,
        "metrics": ["bac", "cost_power"],
        "reliable_bw_level": 0.99,
    }
    reason = "no reliable delivery at level 0.99"

    def readings(measured, rows):
        return ScreenStudy.from_rows(
            [
                replace(
                    row,
                    scalars={
                        **row.scalars,
                        metric: ScalarReading(
                            F(5) if row.row in measured else None,
                            reason=None if row.row in measured else reason,
                        ),
                    },
                )
                for row in rows
            ],
            report=report,
        )

    measured = set() if reference == "one" else {"thin-10", "wide-8"}
    own = readings(measured, study.rows)
    if reference == "copy":
        other = readings(measured, study.rows)
    else:
        rows = study.rows
        if reference == "one":
            rows = tuple(row for row in rows if row.coordinates["load"] == 10)
        other = readings(set(), rows)
    view = variants_view(own, other=other)["other"]
    assert all(
        cell["median"] is None and cell["reasons"] == [reason]
        for cell in _metric(view, metric)["variants"]
    )
    if reference == "copy":
        assert view["reading_comparison"] is None
    else:
        comparison = view["reading_comparison"]
        assert comparison is not None
        assert comparison["state"] == "Readings partly compared"
        assert reason in comparison["message"]


@pytest.mark.parametrize("kind", ["zero", "unbounded"])
def test_equal_medians_do_not_add_a_comparison_warning(kind):
    variant = _coordinate("one")
    key = ("str", "one")
    is_zero = kind == "zero"
    median = {"exact": "0/1", "approx": 0} if is_zero else {"status": "unbounded"}
    metric = {
        "metric": "cost_power.cost_per_reliable_delivery" if is_zero else "alpha_star",
        "label": "Metric",
        "units": [],
        "horizons": [],
        "variants": [
            {
                "variant": variant,
                "text": "0" if is_zero else "unbounded",
                "median": median,
                "runs": {"used": 1, "planned": 1},
                "points": [
                    {"value": median if is_zero else None, "reason": None},
                ],
            },
        ],
    }
    result, reasons = _beside(
        [metric], [metric], {key: key}, lambda *_: (None, [], []), {key}
    )
    assert reasons == []
    (cell,) = result[0]["variants"]
    if is_zero:
        assert cell["beside"] and cell["comparable"]
    assert "difference" not in cell


@pytest.mark.parametrize("baseline", ["thin", "wide"])
def test_every_number_is_the_one_of_compare(solved, baseline):
    _, batch, study = solved
    report = {**batch.study.report, "baseline": baseline}
    printed = summary_view(
        compare(batch.study, batch, report=report), rows=batch.study.rows, report=report
    )
    view = variants_view(study, baseline=_coordinate(baseline))
    assert [one["metric"] for one in view["metrics"]] == [
        one["metric"] for one in printed["metrics"]
    ]
    values = 0
    for told, shown in zip(printed["metrics"], view["metrics"], strict=True):
        assert told["label"] == shown["label"]
        for a, b in zip(told["variants"], shown["variants"], strict=True):
            assert (a["variant"], a["text"]) == (b["variant"], b["text"])
            # The page also has the text of a scale, which compare has in its line.
            told_median, median = a["median"], b["median"]
            if median is not None and "text" in median:
                assert median["text"] in a["text"]
                median = {key: median[key] for key in told_median}
            assert told_median == median
            assert [p["value"] for p in a["points"]] == [
                p["value"] for p in b["points"]
            ]
            assert ("effect" in a) == ("effect" in b)
            for key in ("estimate", "interval", "pairs", "post_hoc"):
                assert a.get("effect", {}).get(key) == b.get("effect", {}).get(key)
            values += b["median"] is not None
    assert values >= 8
    assert [one["label"] for one in view["variants"] if one["baseline"]] == [baseline]


def test_the_loss_is_divided_as_losses_divides_it(solved):
    jobs, batch, study = solved
    view = variants_view(study)
    thin, wide = view["sources"]
    # A demand of 10 loses 6 without x, 4 without y and 10 without both. One of 8
    # loses 4, 2 and 8. The chances are 30%, 10% and 10%.
    x, y, both = F(3) * (6 + 4), F(1) * (4 + 2), F(1) * (10 + 8)
    whole = x + y + both
    assert _exact(thin["lost_share"]) == whole / (10 * 18)
    rows = {row["address"]: row for row in thin["rows"]}
    assert len(rows) == thin["count"] == 2
    found = sorted((_exact(r["share"]), _exact(r["alone"])) for r in rows.values())
    assert found == [((y + both) / whole, y / whole), ((x + both) / whole, x / whole)]
    # Wide links lose traffic only when both are down.
    assert [(_exact(r["share"]), _exact(r["alone"])) for r in wide["rows"]] == [
        (1, 0),
        (1, 0),
    ]
    assert _exact(thin["rows"][0]["worst"]["value"]) == 1

    # losses() reads one record, and its rows for both demands add up to the same.
    parts = [
        losses(batch[job.row]["placed"].static_studies[0], by="element")
        for job in jobs
        if job.coordinates["design"] == "thin"
    ]
    amounts: dict[str, Fraction] = {}
    for part in parts:
        for row in part.rows:
            amounts[str(row.key)] = amounts.get(str(row.key), 0) + row.lost.amount
    total = sum(part.lost.amount for part in parts)
    assert sorted(one / total for one in amounts.values()) == [s for s, _ in found]

    short = variants_view(study, sources=1)["sources"][0]
    assert (short["count"], short["rows"]) == (2, thin["rows"][:1])
    for wrong in (0, 1001, True):
        with pytest.raises(ValueError, match="failed elements"):
            variants_view(study, sources=wrong)


def test_a_bar_of_the_loss_is_a_share_of_the_traffic_of_its_own_case(solved):
    *_, study = solved
    thin, wide = (one["profile"] for one in variants_view(study)["sources"])
    # The demand of 10 loses 6, 4 and 10, and the demand of 8 loses 4, 2 and 8.
    assert sorted(
        (_exact(bar["offered"]), _exact(bar["height"])) for bar in thin["bars"]
    ) == [
        *((8, height) for height in (F(1, 4), F(1, 2), 1)),
        *((10, height) for height in (F(2, 5), F(3, 5), 1)),
    ]
    for profile in (thin, wide):
        # Every loss counts in the mean by the traffic that its case offered.
        assert all(
            _exact(bar["traffic_ratio"]) == _exact(bar["offered"]) / 9
            for bar in profile["bars"]
        )
        assert sum(
            _exact(bar["width"]) * _exact(bar["height"]) * _exact(bar["traffic_ratio"])
            for bar in profile["bars"]
        ) == _exact(profile["total"])


def _profile(folder, name, model):
    job = ModelJob(name, model, folder / f"{name}.run.json", workers=1)
    run_jobs([job])
    study = ScreenStudy.from_summaries([screen_summary(read_run(job.output))])
    (source,) = variants_view(study)["sources"]
    return source["profile"]


@pytest.mark.parametrize(
    ("limits", "expected"),
    [
        ({}, None),
        ({"max_loss_ratio": 0.3}, F(3, 10)),
        ({"max_loss_ratio": [{"demands": "d", "limit": 0.3}]}, None),
    ],
)
def test_a_study_of_listed_failures_has_the_limit_of_its_question(
    tmp_path, limits, expected
):
    jobs, _ = linked_study(tmp_path / "study", rates=(10,))
    model = json.loads(json.dumps(jobs[0].model))
    model["questions"] = {"placed": {**model["questions"]["placed"], **limits}}
    assert "iterations" not in model["questions"]["placed"]
    limit = _profile(tmp_path, "row", model)["limit"]
    assert (limit and _exact(limit["value"])) == expected
    if limit:
        assert limit["text"] == "max_loss_ratio 30%"


def test_the_loss_beside_a_case_without_an_answer_is_of_the_answered_cases(tmp_path):
    # The two routes cross and load e0 and e3 by each other's losses. Whole, e0 loses 1 of 3,
    # and with one of its two cables cut the losses have no answer.
    ends = {
        "e0": ("n0", "n1", 2),
        "e1": ("n1", "n2", 1000),
        "e2": ("n1", "n5", 1000),
        "e3": ("n2", "n3", 2),
        "e4": ("n3", "n0", 1000),
        "e5": ("n3", "n5", 1000),
        "e6": ("n4", "n0", 1000),
        "e7": ("n4", "n2", 1000),
    }
    routes = {
        "one": {"nodes": ["n4", "n0", "n1", "n2", "n3", "n5"], "weight": 1},
        "two": {"nodes": ["n4", "n2", "n3", "n0", "n1", "n5"], "weight": 2},
    }
    forwarding = {"admission": "none", "routing": "pinned", "routes": routes}
    failed = [
        {"weight": 1, "failures": []},
        {"weight": 1, "failures": [{"physical": "first"}]},
    ]
    cables = {"first": {"ends": ["A", "B"]}, "second": {"ends": ["A", "B"]}}
    places = {"n0": {"location": "A"}, "n1": {"location": "B"}}
    model = {
        "units": {"rate": "Gb/s", "resolution": 1},
        "physical": {"A": {}, "B": {}, **cables},
        "network": {
            "nodes": {f"n{i}": places.get(f"n{i}", {}) for i in range(6)},
            "links": {
                name: {"ends": [a, b], "capacity": capacity}
                for name, (a, b, capacity) in ends.items()
            },
        },
        "domains": {"net": {"nodes": "**", "forwarding": forwarding}},
        "demands": {"d": {"source": "n4", "destination": "n5", "rate": 3}},
        "failures": {"cut": {"modes": failed}},
        "questions": {
            "placed": {"type": "placement", "demands": "d", "failures": "cut"}
        },
    }
    model["network"]["links"]["e0"]["via"] = {"first": 1, "second": 1}
    profile = _profile(tmp_path, "row", model)
    (bar,) = profile["bars"]
    assert (_exact(bar["height"]), _exact(bar["width"])) == (F(1, 3), F(1, 2))
    assert _exact(profile["total"]) == F(1, 3)
    assert _exact(profile["answered"]) == _exact(profile["unanswered"]) == F(1, 2)


def test_a_curve_steps_where_the_delivery_does(solved):
    *_, study = solved
    thin, wide = variants_view(study)["availability"]
    assert (thin["runs"], thin["error"]) == ({"used": 2, "planned": 2}, 0)
    # Of 10 are left 10, 6, 4 and 0, and of 8 are left 8, 6, 4 and 0.
    expected = [
        [0.5, 1, 1, 1],
        [0.6, 0.6, 0.675, 0.75],
        [0.9, 0.4, 0.45, 0.5],
        [0.999, 0, 0, 0],
    ]
    assert thin["steps"] == [pytest.approx(step) for step in expected]
    assert wide["steps"] == [
        pytest.approx([0.9, 1, 1, 1]),
        pytest.approx([0.999, 0, 0, 0]),
    ]


def test_a_curve_and_the_table_agree_at_every_level(solved):
    *_, study = solved
    view = variants_view(study)
    assert view["bw_levels"] == [0.5, 0.9]
    for level in view["bw_levels"]:
        cells = _metric(view, f"bac.bw_at_{100 * level:g}")["variants"]
        for line, cell in zip(view["availability"], cells, strict=True):
            assert line["variant"] == cell["variant"]
            held = next(step for step in line["steps"] if step[0] >= level)
            assert held[2] == pytest.approx(cell["median"]["approx"])


@pytest.mark.parametrize("level", [0.999, 0.99, 0.9999])
@pytest.mark.parametrize("tiny", [0, F(1, 10**12), F(1, 10**17), F(1, 10**40)])
@pytest.mark.parametrize("side", [-1, 1])
def test_a_curve_ends_with_the_reading_of_the_table(level, tiny, side):
    """The share of the cases that deliver 80% lies on the level or next to it."""
    share = F(str(level)) + side * tiny
    rest = share.denominator - share.numerator
    curve = _availability([(F(8, 10), share.numerator), (F(1, 10), rest)])
    facts = curve_facts({"bac": {"value": {"curve": curve}}})
    table = float(curve.bw_at(level))
    assert table == (0.1 if side * tiny < 0 else 0.8)
    assert next(low for low, cases in reversed(facts) if cases >= level) == table
    (*_, last) = _band([_ending(facts, curve_edge([level]))])
    if level >= 0.999:
        assert last == [level, table, table, table]


def test_a_curve_beside_another_run_ends_where_its_curves_do(solved):
    *_, study = solved
    finer = replace(study, report={**study.report, "bw_levels": [0.5, 0.9, 0.9999]})
    for own, other, edge in ((study, finer, 0.999), (finer, study, 0.9999)):
        view = variants_view(own, other=other)
        lines = [*view["availability"], *view["other"]["availability"]]
        assert len(lines) == 4
        assert {line["steps"][-1][0] for line in lines} == {edge}


@pytest.mark.parametrize("levels", [[], [0.5], [0.9999], [1.0]])
def test_a_curve_of_few_cases_ends_below_all_cases(solved, levels):
    """The scale of nines has no place for all cases, so no curve may end there."""
    *_, whole = solved
    edge = 0.9999 if levels == [0.9999] else 0.999
    names = whole.expected
    cases = {
        "all equal": (2, dict.fromkeys(names, [[1.0, 1.0]])),
        "one case that loses all": (2, dict.fromkeys(names, [[0.0, 1.0]])),
        "known for one run": (1, {names[0]: [[0.4, 1.0], [1.0, 0.5]]}),
        "unknown": (0, {}),
    }
    for case, (curves, known) in cases.items():
        study = replace(
            whole,
            report={**whole.report, "bw_levels": levels},
            rows=tuple(
                replace(row, availability=known.get(row.row)) for row in whole.rows
            ),
        )
        lines = [one["steps"] for one in variants_view(study)["availability"] or ()]
        drawn = [steps for steps in lines if steps]
        assert len(drawn) == curves, case
        assert all(steps[-1][0] == edge for steps in drawn), case
        assert all(0 < cases <= edge for steps in drawn for cases, *_ in steps), case


def test_a_distribution_goes_from_the_best_case_to_the_edge():
    # Of ten cases one has 2, three have 5 and six have 9.
    weights = {F(2): F(1), F(5): F(3), F(9): F(6)}
    assert _steps(weights, True) == [[0.6, 9], [0.9, 5], [0.999, 2]]
    assert _steps(weights, False) == [[0.1, 2], [0.4, 5], [0.999, 9]]
    assert _steps({F(5): F(1, 3)}, True) == [[0.999, 5]]
    assert _steps({}, True) == []
    # A case beyond the edge has no step, however close to the edge it begins.
    tiny = F(1, 10**30)
    for before, last in ((F(999, 1000), 9), (F(999, 1000) - tiny, 2)):
        assert _steps({F(9): before, F(2): 1 - before}, True)[-1] == [0.999, last]


@pytest.mark.parametrize("seed", range(5))
def test_a_thinned_curve_keeps_its_jumps_and_levels(seed):
    chance, levels, limit = Random(seed), (0.9, 0.99), 40
    drops = [chance.random() / 1000 for _ in range(1998)] + [0.3, 0.2]
    chance.shuffle(drops)
    top, steps = sum(drops), []
    for at, drop in enumerate(drops):
        top -= drop
        steps.append([(at + 1) / len(drops), top, top, top])
    kept, error = _thin(steps, limit, levels)
    assert len(kept) <= limit and 0 < error < 0.2

    def at(curve, share):
        return next(step for step in curve if step[0] >= share)[2]

    for cases, _, value, _ in steps:
        assert abs(at(kept, cases) - value) <= error
    for level in levels:
        assert at(kept, level) == at(steps, level)
    # A great fall is at its own share of the cases, and has its whole height.
    for (cases, *_, before), (_, _, after, _) in zip(steps, steps[1:], strict=False):
        if before - after > error:
            assert [step[2] for step in kept if step[0] == cases] == [before]
    assert _thin(steps, len(steps), levels) == (steps, 0)


def test_only_the_declared_baseline_has_an_interval(tmp_path):
    claims = {
        "more": {"variant": "wide", "metric": "bac.area", "normalization": "difference"}
    }
    jobs, batch = linked_study(
        tmp_path / "claimed", claims=claims, family=["more"], significance=0.05
    )
    study = _screen(batch.study, jobs)
    for baseline, name, declared in (("thin", "wide", True), ("wide", "thin", False)):
        area = _metric(variants_view(study, baseline=_coordinate(baseline)), "bac.area")
        (effect,) = [
            one["effect"] for one in area["variants"] if one["variant"]["value"] == name
        ]
        assert effect["post_hoc"] is not declared
        assert (effect["interval"] is not None) is declared


def test_a_run_that_is_missing_is_named_with_its_reason(solved):
    jobs, batch, _ = solved
    study = _screen(batch.study, jobs[:-1])
    view = variants_view(study)
    area = _metric(view, "bac.area")
    points = {p["row"]: p for one in area["variants"] for p in one["points"]}
    assert points["wide-8"]["reason"] == "This run has no record yet"
    # Its pair has a number that stays out too, so that the medians are of one load.
    assert (points["thin-8"]["included"], points["thin-8"]["value"] is None) == (
        False,
        False,
    )
    assert points["thin-8"]["reason"] == "Another variant has no value at this point"
    assert [
        [p["row"] for p in one["points"] if p["included"]] for one in area["variants"]
    ] == [["thin-10"], ["wide-10"]]


@pytest.mark.parametrize(
    "status", ["refused", "timeout", "failed", "not_answered", "missing"]
)
def test_run_status_includes_every_state_outside_selected_coordinates(solved, status):
    _, _, study = solved
    rows = [
        replace(row, status=status, observations=()) if row.row == "wide-8" else row
        for row in study.rows
        if status != "missing" or row.row != "wide-8"
    ]
    unavailable = (
        {
            "wide-8": {
                "reason": "record-missing",
                "message": "Record not found at wide-8.run.json.",
                "args": {},
            }
        }
        if status == "missing"
        else {}
    )
    study = ScreenStudy.from_rows(
        rows, expected=study.expected, report=study.report, unavailable=unavailable
    )
    view = variants_view(study, coordinates={"load": [10]})
    visible = [row for variant in view["variants"] for row in variant["rows"]]
    assert {row["row"] for row in visible} == {"thin-10", "wide-10"}
    assert view["run_status"] == {
        "completed": 3,
        **{
            name: int(name == status)
            for name in ("refused", "timeout", "failed", "not_answered", "missing")
        },
    }


def test_runs_without_a_common_point_say_what_is_missing(solved):
    jobs, batch, _ = solved
    # thin-10 and wide-8 stay, so no point has a value for both.
    view = variants_view(_screen(batch.study, [jobs[0], jobs[3]]))
    reasons = {
        point["row"]: point["reason"]
        for one in _metric(view, "bac.area")["variants"]
        for point in one["points"]
    }
    assert reasons == {
        "thin-10": "Another variant has no value at this point",
        "wide-8": "Another variant has no value at this point",
        "wide-10": "This run has no record yet",
        "thin-8": "This run has no record yet",
    }


def test_the_added_capacity_is_of_the_asked_variants(tmp_path):
    variants = {"thin": (6, 4), "wide": (10, 10), "ring": (8, 8)}
    jobs, batch = linked_study(tmp_path / "three", rates=(10,), variants=variants)
    study = _screen(batch.study, jobs)

    def sides(**options):
        found = variants_view(study, **options)["extra_capacity"]
        return found["before"], found["after"]

    assert sides() == ("thin", "wide")
    assert sides(pair={"after": _coordinate("ring")}) == ("thin", "ring")
    chosen = {"before": _coordinate("ring"), "after": _coordinate("wide")}
    assert sides(pair=chosen) == ("ring", "wide")
    # Another baseline is the first of the pair at once, and never both of them.
    wide = _coordinate("wide")
    assert sides(baseline=wide) == ("wide", "thin")
    assert sides(baseline=wide, pair={"after": wide}) == ("wide", "thin")
    assert sides(baseline=wide, pair={"after": _coordinate("ring")}) == ("wide", "ring")
    with pytest.raises(ValueError, match="no such variants"):
        sides(pair={"after": _coordinate("star")})


def test_growth_has_its_own_overview(tmp_path):
    jobs, batch = linked_study(tmp_path / "growth", rates=(10,), extra_growth=True)
    study = _screen(batch.study, jobs)
    placed = variants_view(
        study, question="placed", failures="f", use_study_question=True
    )
    growth = _metric(placed, "alpha_star")
    assert growth["question"] == "growth"
    assert growth["question_type"] == "max_scale"
    assert placed["availability"]

    opened = variants_view(study, question="growth", use_study_question=True)
    assert opened["descriptive"]["question"] == "growth"
    assert opened["descriptive"]["declared"]
    assert opened["metrics"] == [growth]
    assert opened["availability"] == []

    loose = variants_view(study, question="growth-loose", use_study_question=True)
    assert loose["descriptive"]["question"] == "growth-loose"
    assert loose["descriptive"]["descriptions"]
    assert loose["metrics"] == []
    assert loose["extra_capacity"] is None
    assert {
        item["question"]
        for item in loose["bottleneck"]["boundaries"] + loose["bottleneck"]["unnamed"]
    } == {"growth-loose"}


def _parts(view, cases):
    """The keys of the variants in every part of a study's page."""
    pair = view["extra_capacity"]
    rows = [
        *view["bottleneck"]["unnamed"],
        *(row for group in view["bottleneck"]["boundaries"] for row in group["rows"]),
    ]
    return [
        {one["variant_key"] for one in view["variants"]},
        {pair["before_key"], pair["after_key"]},
        {row["variant_key"] for row in rows},
        {one["variant_key"] for one in cases["distribution"]["series"]},
        {one["variant_key"] for one in cases["failure_kinds"]},
    ]


def test_a_variant_has_one_key_in_every_answer(tmp_path):
    # JSON does not tell 10.0 from 10 in a browser, so the key is a text.
    variants = {10.0: (6, 4), 20.5: (10, 10)}
    jobs, batch = linked_study(
        tmp_path / "numbers", rates=(10,), variants=variants, baseline=10.0
    )
    study = _screen(batch.study, jobs)
    view = variants_view(study)
    cases = study_view(study, selection={"question": "placed", "study": "f"})
    assert _parts(view, cases) == [{"10.0", "20.5"}] * 5


def test_a_study_without_metrics_shows_what_its_records_have(solved):
    jobs, _, whole = solved
    settings = {"coordinates": whole.report["coordinates"]}
    study = ScreenStudy.from_summaries(
        [screen_summary(read_run(job.output), report=settings) for job in jobs],
        expected=whole.expected,
        report=settings,
    )
    view = variants_view(study)
    assert view["metrics"] == [] and view["axis"] is None
    assert not any(one["baseline"] for one in view["variants"])
    # Every record answers one question under failures, so there is nothing to choose.
    assert (view["question"], view["study"]) == ("placed", "f")
    cases = study_view(study, selection={"question": "placed", "study": "f"})
    parts = _parts(view, cases)
    assert parts[3] == parts[0] and len(parts[0]) == len(whole.rows)


def test_a_choice_of_the_seed_holds_in_every_part(solved):
    jobs, _, whole = solved
    big = 2**60 + 1
    coordinates = {
        name: {"seed": seed, "design": given["design"]}
        for (name, given), seed in zip(
            whole.report["coordinates"].items(), (1, 1, big, big), strict=True
        )
    }
    report = {**whole.report, "coordinates": coordinates}
    study = ScreenStudy.from_summaries(
        [screen_summary(read_run(job.output), report=report) for job in jobs],
        expected=whole.expected,
        report=report,
    )
    every = variants_view(study)
    assert [one["key"] for one in every["seeds"]] == ["1", str(big)]
    view = variants_view(study, other=study, seed_keys=[str(big)])
    rows = [name for name, given in coordinates.items() if given["seed"] == big]
    chosen = [row for one in view["variants"] for row in one["rows"]]
    assert [row["row"] for row in chosen] == rows
    assert all(row["seed"] == {"type": "int", "value": str(big)} for row in chosen)
    for metric in view["metrics"]:
        assert {len(one["points"]) for one in metric["variants"]} == {1}
    for metric in view["other"]["metrics"]:
        assert {one["runs"]["planned"] for one in metric["variants"]} == {1}
    held = view["bottleneck"]
    entries = [r for group in held["boundaries"] for r in group["rows"]]
    assert {one["row"] for one in (*entries, *held["unnamed"])} == set(rows)
    for one in view["sources"]:
        assert one["runs"] == {"used": 1, "planned": 1}
    # The links to the tables keep the choice.
    query = view["sources"][0]["table_query"]
    assert {row["row"] for row in table_view(study, **query)["rows"]} == {rows[0]}
    with pytest.raises(ValueError, match="no row with these seeds"):
        variants_view(study, seed_keys=["2"])


def test_one_record_offers_its_questions(tmp_path):
    jobs, _ = linked_study(tmp_path / "study", rates=(10,))
    model = json.loads(json.dumps(jobs[0].model))
    model["failures"]["none"] = {"links": "x", "any": 1}
    placed = model["questions"]["placed"]
    model["questions"] = {"placed": placed, "other": {**placed, "failures": "none"}}
    job = ModelJob("row", model, tmp_path / "row.run.json", workers=1)
    run_jobs([job])
    study = ScreenStudy.from_summaries([screen_summary(read_run(job.output))])
    view = variants_view(study)
    placed = {"question": "placed", "study": "f"}
    other = {"question": "other", "study": "none"}
    assert view["questions"] == [placed, other] or view["questions"] == [other, placed]
    first = view["questions"][0]
    assert {key: view[key] for key in first} == first and view["sources"]
    for asked in (placed, other):
        view = variants_view(study, question=asked["question"], failures=asked["study"])
        assert {key: view[key] for key in asked} == asked
        query = view["sources"][0]["table_query"]["selection"]
        assert {key: query[key] for key in asked} == asked
    with pytest.raises(ValueError, match="no such question"):
        variants_view(study, question="placed", failures="none")


def test_a_question_over_drawn_demand_stands_beside_one_under_failures(tmp_path):
    jobs, _ = linked_study(tmp_path / "study", rates=(10,))
    model = json.loads(json.dumps(jobs[0].model))
    scale = {"mean": 1, "distribution": "lognormal", "sigma": 0.25}
    model["rules"] = [{"demands": "**", "set": {"scale": scale}}]
    model["domains"]["wan"]["forwarding"]["traffic_matrix"] = "measured"
    drawn = {"type": "placement", "demands": "**", "iterations": 19, "seed": 2}
    model["questions"] = {"plain": drawn, "both": {**drawn, "failures": "f"}}
    job = ModelJob("row", model, tmp_path / "row.run.json", workers=1)
    record = run_jobs([job])["row"]
    study = ScreenStudy.from_summaries([screen_summary(read_run(job.output))])
    view = variants_view(study)
    assert view["question"] == "both"
    assert view["questions"] == [
        {"question": "both", "study": "f"},
        {"question": "plain", "study": None},
    ]
    plain = variants_view(study, question="plain")
    assert (plain["question"], plain["study"]) == ("plain", None)
    # A link can ask before the record is read.
    unread = ScreenStudy.from_summaries([], expected=("row",), running=True)
    assert variants_view(unread, question="plain")["question"] == "plain"
    (row,) = plain["draw_losses"]["rows"]
    cases = record["plain"].static_studies[0].judged_cases
    lost = sum(case.delivered["d"] != case.offered["d"] for case in cases)
    assert _exact(row["classes"][0]["cells"]["losing"]["value"]) == F(lost, 19)


def test_descriptive_comparison_uses_the_same_question_and_typed_points(solved):
    jobs, _, whole = solved
    coordinates = {
        row: {**point, "seed": 2**60 + point["load"]}
        for row, point in whole.report["coordinates"].items()
    }
    settings = {"coordinates": coordinates, "axis": "design"}
    study = ScreenStudy.from_summaries(
        [screen_summary(read_run(job.output), report=settings) for job in jobs],
        expected=whole.expected,
        report=settings,
    )
    answer = variants_view(study, other=study)["other"]
    assert answer["question"] == "placed"
    assert answer["matching"] == ["placed"]
    assert {pair["row"] for pair in answer["paired"]} == set(whole.expected)
    assert all(pair["own"] == pair["other"] for pair in answer["paired"])
    for pair in answer["paired"]:
        assert (
            pair["seed"]
            == pair["other_seed"]
            == {
                "type": "int",
                "value": str(coordinates[pair["row"]]["seed"]),
            }
        )
    assert not answer["reading_notes"]
    assert answer["availability"] and not answer["separate_availability"]

    another = variants_view(study, other=study, other_question="growth")["other"]
    assert another["question"] == "growth" and not another["paired"]
    row = another["descriptions"][0]["rows"][0]
    assert row["seed"] == {"type": "int", "value": str(coordinates[row["row"]]["seed"])}
    assert row["readings"][0]["values"]["scale"]["exact"]
    assert (
        variants_view(study, other=study, other_question="")["other"]["question"]
        is None
    )


def test_a_single_other_question_needs_no_picker_even_for_a_different_type(solved):
    _, _, whole = solved
    other = ScreenStudy.from_rows(
        [
            replace(
                row,
                questions=("growth",),
                question_facts={"growth": row.question_facts["growth"]},
                observations=tuple(
                    case for case in row.observations if case.ref.question == "growth"
                ),
            )
            for row in whole.rows
        ],
        report={key: value for key, value in whole.report.items() if key != "metrics"},
    )
    answer = variants_view(whole, question="placed", failures="f", other=other)["other"]
    assert answer["scopes"] == [{"question": "growth", "study": None}]
    assert answer["question"] == "growth"
    assert answer["descriptions"]
    assert answer["scope_reason"] and not answer["paired"]
    assert answer["reading_comparison"]["state"] == "Readings not compared"
    assert answer["scope_reason"] in answer["reading_comparison"]["message"]


@pytest.mark.parametrize(
    "change, reason",
    [
        ("disjoint", None),
        ("rewired", None),
        ("groups", "Offered traffic differs"),
        ("ends", "Offered traffic differs"),
        ("rate", "Offered traffic differs"),
        ("shares", "Offered traffic differs"),
        ("substitution", None),
        ("added_selection", None),
        ("rules", None),
        ("extra", None),
        ("sampled", None),
    ],
)
def test_study_checks_resolved_failures_and_demand(tmp_path, change, reason):
    from copy import deepcopy

    report = {
        "metrics": ["delivered"],
        "placement": "placed",
        "failure_study": "f",
    }
    doc = {
        "units": {"resolution": 1},
        "network": {
            "nodes": {
                "A": {"attrs": {"g": "one"}},
                "B": {"attrs": {"g": "one"}},
                "T": {},
            },
            "links": {
                "x": {"ends": ["A", "T"], "capacity": 4},
                "y": {"ends": ["B", "T"], "capacity": 6},
            },
        },
        "domains": {
            "wan": {
                "nodes": "**",
                "forwarding": {"routing": "centralized_te", "admission": "controlled"},
            }
        },
        "demands": {
            "d": {
                "source": {"nodes": ["A", "B"], "group_by": "attrs.g"},
                "destination": "T",
                "rate": 6,
                "mode": "combine",
            }
        },
        "failures": {"f": {"links": "x"}},
        "questions": {
            "placed": {"type": "placement", "demands": "**", "failures": "f"}
        },
    }
    updated = deepcopy(doc)
    if change == "disjoint":
        updated["network"]["links"]["u"] = updated["network"]["links"].pop("x")
        updated["failures"]["f"]["links"] = "u"
    elif change == "rewired":
        updated["network"]["links"]["x"]["ends"] = ["A", "B"]
    elif change == "groups":
        updated["network"]["nodes"]["B"]["attrs"]["g"] = "two"
    elif change == "ends":
        doc["demands"]["d"]["source"] = updated["demands"]["d"]["source"] = {
            "nodes": "**",
            "match": {"attrs.g": "one"},
        }
        updated["network"]["nodes"]["C"] = {"attrs": {"g": "one"}}
    elif change == "rate":
        updated["demands"]["d"]["rate"] = 4
    elif change == "shares":
        # Each group sends 3. B is alone in one model, and A in the other.
        for model, group in ((doc, "one"), (updated, "two")):
            model["network"]["nodes"]["B"]["attrs"]["g"] = "two"
            model["network"]["nodes"]["C"] = {"attrs": {"g": group}}
            model["network"]["links"]["z"] = {"ends": ["C", "T"], "capacity": 2}
            model["demands"]["d"]["source"]["nodes"] = ["A", "B", "C"]
            model["demands"]["d"]["mode"] = "pairwise"
    elif change == "substitution":
        for model, count in ((doc, 1), (updated, 2)):
            model["vars"] = {"down": count}
            model["failures"]["f"] = {"links": "**", "any": "$down"}
    elif change == "added_selection":
        doc["failures"]["f"]["any"] = 1
        updated["failures"]["f"] = {"links": ["x", "y"], "any": 1}
    elif change == "rules":
        for model, capacity in ((doc, 4), (updated, 7)):
            for link in model["network"]["links"].values():
                link.pop("capacity")
            model["rules"] = [{"links": "**", "set": {"capacity": capacity}}]
    else:
        for model in (doc, updated):
            model["failures"]["f"] = {"links": "**", "any": 1}
            if change == "sampled":
                model["questions"]["placed"].update(iterations=6, seed=7)
        updated["network"]["links"]["w"] = {"ends": ["A", "B"], "capacity": 2}
    pair = []
    for label, model in (("first", doc), ("second", updated)):
        job = ModelJob(
            "same", model, tmp_path / f"{label}.run.json", workers=1, **readings(report)
        )
        run_jobs([job])
        run = read_run(job.output)
        assert run.status == "completed", run.issues
        assert run["placed"].status == "answered", run["placed"].issues
        settings = screen_report(report)
        pair.append(
            ScreenStudy.from_summaries(
                [screen_summary(run, report=settings)], report=settings
            )
        )
    other = variants_view(pair[0], other=pair[1], other_question="placed")["other"]
    (metric,) = other["metrics"]
    (cell,) = metric["variants"]
    assert cell.get("reason") == reason
    assert cell["beside"]
    assert ("difference" in cell) is (reason is None)
    if change in {"disjoint", "rewired", "substitution"}:
        assert not other["matching"]
    if change in {"groups", "ends", "rate", "shares"}:
        (offers,) = cell["offered"]
        assert offers["own"]["approx"] == 6
        assert offers["other"]["approx"] == (4 if change == "rate" else 6)
    if change in {"extra", "sampled"}:
        (network,) = other["network_differences"]
        assert network["different_samples"] is (change == "sampled")
        (selection,) = network["selection"]
        assert selection["action"] == "fails" and selection["count"] == 1
        assert selection["side"] == "other" and selection["addresses"][0].startswith(
            "w"
        )


def test_study_comparison_reply_does_not_grow_with_the_link_selection(solved):
    from netlab_ui._editor_reply import editor_json

    *_, study = solved

    def reply(count):
        addresses = [f"wire-{index:04d}" for index in range(count)]
        rows = []
        for row in study.rows:
            facts = row.question_facts["placed"]
            definition = facts["definition"]
            selected = {
                **definition["selected"],
                "failure:extra": {
                    "kind": "links",
                    "members": dict.fromkeys(addresses, True),
                },
            }
            rows.append(
                replace(
                    row,
                    question_facts={
                        **row.question_facts,
                        "placed": {
                            **facts,
                            "definition": {**definition, "selected": selected},
                        },
                    },
                    question_inventory={
                        **row.question_inventory,
                        "_selection_names": {
                            "links": {
                                address: f"Named {address}" for address in addresses
                            }
                        },
                    },
                )
            )
        other = ScreenStudy.from_rows(rows, report=study.report)
        return variants_view(study, other=other)

    small, large = reply(10), reply(1200)
    # Only the decimal count is wider. The spellings and addresses stay paired.
    assert len(editor_json(large)) == len(editor_json(small)) + 2
    (difference,) = large["other"]["network_differences"]
    (selection,) = difference["selection"]
    assert selection == {
        "side": "other",
        "action": "fails",
        "kind": "links",
        "count": 1200,
        "addresses": [f"wire-{index:04d}" for index in range(3)],
        "labels": [f"Named wire-{index:04d}" for index in range(3)],
    }


@pytest.mark.parametrize(
    "changed", ["duration", "require", "horizon", "health", "restore"]
)
def test_timed_campaign_compares_the_policies_it_uses(tmp_path, changed):
    import yaml

    source = Path(__file__).parent / "data/models/release.yaml"
    studies = []
    amounts = []
    for label in ("first", "second"):
        document = yaml.safe_load(source.read_text())
        if label == "second":
            if changed == "duration":
                document["maintenance"]["install"]["duration"] = 25
            elif changed == "require":
                document["maintenance"]["install"]["require"] = {"min_up": "100%"}
            elif changed == "horizon":
                document["questions"]["timed"]["horizon"] = 220
            elif changed == "health":
                document["health"]["watch"]["counts"] = ["maintenance"]
            else:
                document["maintenance"]["undo"]["duration"] = 15
        job = ModelJob("same", document, tmp_path / f"{label}.run.json", workers=1)
        run_jobs([job])
        run = read_run(job.output)
        assert run.status == "completed", run.issues
        assert run["timed"].status == "answered", run["timed"].issues
        amounts.append(run["timed"].time_studies[0].worst_loss.amount)
        studies.append(ScreenStudy.from_summaries([screen_summary(run)]))
    same = variants_view(studies[0], other=studies[0])["other"]
    assert same["question"] == "timed" and same["paired"]
    if changed == "health":
        assert amounts == [40, 160]
    compared = variants_view(studies[0], other=studies[1], other_question="timed")[
        "other"
    ]
    assert compared["question"] == "timed"
    assert not compared["matching"] and not compared["paired"]


def _published_pair(tmp_path, documents, report=None, **options):
    settings = screen_report(report or {})
    jobs = [
        ModelJob("same", document, tmp_path / f"{i}.run.json", workers=1, **options)
        for i, document in enumerate(documents)
    ]
    for job in jobs:
        run_jobs([job])
    runs = [read_run(job.output) for job in jobs]
    return runs, [
        ScreenStudy.from_summaries(
            [screen_summary(run, report=settings)], report=settings
        )
        for run in runs
    ]


def test_what_a_failed_domain_holds_changes_the_readings(tmp_path):
    from copy import deepcopy

    from netlab._failure_laws import law_difference, read_law
    from tests.test_failure_laws import _design

    law = {
        "modes": [
            {"weight": 1, "failures": [{"domains": "together"}]},
            {"weight": 3, "failures": []},
        ]
    }
    first = _design(law=law)
    first["domains"]["together"] = {"links": ["upper", "direct"], "failure": {}}
    second = deepcopy(first)
    second["domains"]["together"]["links"] = ["upper"]
    runs, (own, beside) = _published_pair(tmp_path, (first, second))
    question = "at-plan"
    lost = [
        max(
            case.offered["shipment"].amount - case.delivered["shipment"].amount
            for case in run[question].static_studies[0].judged_cases
        )
        for run in runs
    ]
    assert lost[0] > lost[1]
    compared = variants_view(
        own, answer_question=question, other=beside, other_question=question
    )["other"]
    # The readings are shown side by side, but the gain has no price.
    assert compared["matching"] == [question] and compared["paired"]
    assert law_difference(*(read_law(run.model, "cuts") for run in runs)) == (
        "other elements fail together with the failed ones"
    )


def test_gate_reads_the_limits_of_its_named_questions(tmp_path):
    from copy import deepcopy

    import yaml

    first = yaml.safe_load(
        (Path(__file__).parent / "data/models/gated_upgrade.yaml").read_text()
    )
    second = deepcopy(first)
    second["questions"]["operating"]["questions"]["one-more"]["max_loss"][0][
        "limit"
    ] = 8
    runs, (own, beside) = _published_pair(tmp_path, (first, second))
    assert all(run["timed"].status == "answered" for run in runs)
    compare = variants_view(
        own, answer_question="timed", other=beside, other_question="timed"
    )["other"]
    assert not compare["matching"] and not compare["paired"]


def test_forwarding_reads_the_question_that_scales_its_source(tmp_path):
    import yaml

    source = Path(__file__).parent / "data/models/placement_diamond.yaml"
    documents = [yaml.safe_load(source.read_text()) for _ in range(2)]
    for model, resolution in zip(documents, (0.1, 0.2), strict=True):
        model["questions"] = {
            "group": {
                "questions": {
                    "growth": {
                        "type": "max_scale",
                        "demands": "d",
                        "up_to": 1,
                        "resolution": resolution,
                    },
                    "source": {"type": "placement", "demands": "d", "scale": "growth"},
                    "replay": {
                        "type": "placement",
                        "demands": "d",
                        "scale": 1,
                        "forwarding": {"from": "source"},
                    },
                }
            },
        }
    runs, (own, beside) = _published_pair(tmp_path, documents)
    name = "group/replay"
    assert all(run[name].status == "answered" for run in runs)
    asked = {one["question"]: one for one in variants_view(own)["study_questions"]}
    assert {name: one.get("scaled_by") for name, one in asked.items()} == {
        "group/growth": None,
        "group/source": "growth",
        "group/replay": None,
    }
    other = variants_view(own, answer_question=name, other=beside, other_question=name)[
        "other"
    ]
    assert not other["matching"] and not other["paired"]


@pytest.mark.parametrize("rate", [8, 10])
def test_growth_compares_the_offered_rate_before_growth(tmp_path, rate):
    from copy import deepcopy

    import yaml

    from tests.test_screen_views import STATIC

    first = yaml.safe_load(STATIC)
    first.pop("study")
    first["questions"] = {
        "growth": {"type": "max_scale", "demands": "**", "resolution": 0.01}
    }
    second = deepcopy(first)
    (demand,) = first["demands"]
    first["demands"][demand]["rate"] = 10
    second["demands"][demand]["rate"] = rate
    link = next(iter(second["network"]["links"]))
    if rate == 10:
        second["network"]["links"][link]["capacity"] += 5
    report = {"metrics": ["alpha_star"], "max_scale": "growth"}
    _, (own, beside) = _published_pair(tmp_path, (first, second), report)
    (metric,) = variants_view(own, other=beside)["other"]["metrics"]
    (cell,) = metric["variants"]
    assert cell["comparable"] is (rate == 10)
    if rate == 8:
        (offer,) = cell["offered"]
        assert (offer["own"]["approx"], offer["other"]["approx"]) == (10, 8)


def test_a_timed_out_comparison_row_keeps_its_reason(tmp_path):
    import yaml

    from tests.test_screen_views import STATIC

    document = yaml.safe_load(STATIC)
    document.pop("study")
    _, (own,) = _published_pair(tmp_path, [document])
    timeout = tmp_path / "timeout"
    timeout.mkdir()
    (run,), (beside,) = _published_pair(timeout, [document], timeout=0.0005)
    assert run.status == "timeout", run.issues
    other = variants_view(own, other=beside)["other"]
    (row,) = other["descriptions"][0]["rows"]
    assert row["readings"] == []
    assert "0.0005 s limit" in row["reason"]
    assert row["reading_state"]["state"] == "Run timed out"
    assert other["answer_states"] == [{**row["reading_state"], "count": 1}]
    assert other["reading_notes"] == [row["reason"]]


def test_growth_readings_count_cases_without_a_limit(tmp_path):
    source = tmp_path / "scale.yaml"
    source.write_text(
        """\
units: {rate: Gb/s}
network:
  nodes: {A: {}, B: {}, C: {}}
  links:
    ab: {ends: [A, B], capacity: 10}
    ac: {ends: [A, C], capacity: 4}
    cb: {ends: [C, B], capacity: 4}
domains: {net: {nodes: '**', forwarding: {routing: shortest_paths, admission: controlled}}}
demands: {east: {source: A, destination: B, rate: 1}}
failures: {node: {nodes: '**', any: 1}}
questions: {grow: {type: max_scale, demands: '*', failures: node, resolution: 0.01}}
"""
    )
    job = ModelJob("grow", source, tmp_path / "grow.run.json", workers=1)
    run = run_jobs([job])[job.row]
    study = ScreenStudy.from_runs([run])
    view = variants_view(
        study, question="grow", failures="node", use_study_question=True
    )
    (variant,) = view["descriptive"]["descriptions"]
    (row,) = variant["rows"]
    reading, excused = row["readings"]
    assert excused["values"]["excused"]["exact"] == "1/1"
    assert reading["values"]["scale"]["exact"] == "10/1"
    assert reading["unbounded_cases"] == 2
    assert "every scale is feasible" in reading["note"]


def test_study_names_both_seeds_when_its_draws_differ(tmp_path):
    import yaml

    from tests.test_screen_views import STATIC

    documents = [yaml.safe_load(STATIC) for _ in range(2)]
    for seed, doc in enumerate(documents, 1):
        doc.pop("study")
        doc["questions"]["placed"].update(iterations=6, seed=seed)
    _, (own, beside) = _published_pair(tmp_path, documents)
    other = variants_view(own, other=beside)["other"]
    (diff,) = other["network_differences"]
    assert diff["different_seeds"] == [[1], [2]]
    assert not diff["different_samples"]


def test_changed_demand_keeps_the_two_availability_curves(tmp_path):
    import yaml

    from tests.test_screen_views import STATIC

    documents = [yaml.safe_load(STATIC) for _ in range(2)]
    for doc in documents:
        doc.pop("study")
    documents[1]["demands"]["d"]["rate"] = 8
    _, (own, beside) = _published_pair(tmp_path, documents)
    same = variants_view(own, other=own)["other"]
    assert same["availability"] and not same["separate_availability"]
    changed = variants_view(own, other=beside)["other"]
    assert changed["matching"] == ["placed"]
    assert changed["availability"] and not changed["separate_availability"]
    assert changed["offered_differs"]


def _recalled(solved, variants, axis=None):
    """The four rows of the solved study as if their plan had these coordinates."""
    jobs, _, whole = solved
    settings = {
        **{k: v for k, v in whole.report.items() if k not in {"axis", "baseline"}},
        "coordinates": dict(zip(whole.expected, variants, strict=True)),
        **({"axis": axis} if axis else {}),
    }
    return ScreenStudy.from_summaries(
        [screen_summary(read_run(job.output), report=settings) for job in jobs],
        expected=whole.expected,
        report=settings,
    )


@pytest.mark.parametrize(
    "kind", ["type", "axis", "point_definition", "units", "partial"]
)
def test_descriptive_pairs_require_exact_points_and_readings(solved, kind):
    jobs, _, original = solved
    report = {"coordinates": original.report["coordinates"], "axis": "design"}
    summaries = [screen_summary(read_run(job.output), report=report) for job in jobs]
    left = ScreenStudy.from_summaries(summaries, report=report)
    right = json.loads(json.dumps(summaries))
    settings = {**report, "coordinates": dict(report["coordinates"])}
    target = right[0]["row"]
    facts = right[0]["question_facts"]["placed"]
    if kind == "type":
        settings["coordinates"][target] = {
            **settings["coordinates"][target],
            "load": str(settings["coordinates"][target]["load"]),
        }
        right[0]["coordinates"] = settings["coordinates"][target]
    elif kind == "axis":
        settings["axis"] = "renamed_design"
        for one in right:
            coordinates = dict(one["coordinates"])
            coordinates["renamed_design"] = coordinates.pop("design")
            one["coordinates"] = settings["coordinates"][one["row"]] = coordinates
    elif kind == "point_definition":
        facts["definition"]["options"]["iterations"] = 2
    elif kind == "units":
        for reading in facts["readings"]:
            for quantity in reading["values"].values():
                quantity["unit"] = "Mb/s"
    else:
        for reading in facts["readings"]:
            reading["complete"] = False
    beside = ScreenStudy.from_summaries(right, report=settings)
    view = variants_view(left, other=beside)["other"]
    expected = set() if kind == "axis" else set(original.expected) - {target}
    assert {pair["row"] for pair in view["paired"]} == expected
    if kind in {"units", "partial"}:
        assert view["reading_notes"]
        assert view["reading_comparison"]["state"] == "Readings partly compared"
        assert view["reading_notes"][0] in view["reading_comparison"]["message"]


def test_a_curve_and_its_overlay_each_report_their_points(solved):
    jobs, plan, whole = solved
    partial = _screen(plan.study, [job for job in jobs if job.row != "thin-8"])
    view = variants_view(whole, other=partial)["other"]
    assert [line["runs"]["used"] for line in view["availability"]] == [1, 1]
    assert view["separate_availability"] == []


def test_choosing_the_second_variant_keeps_all_matches(solved):
    *_, study = solved
    whole = variants_view(study, other=study)["other"]
    chosen = variants_view(study, other=study, other_variant='["str","wide"]')["other"]
    assert chosen["paired_variants"] == whole["paired_variants"]
    assert [line["variant"] for line in chosen["availability"]] == [_coordinate("wide")]
    for metric in chosen["metrics"]:
        assert [line["shown"] for line in metric["variants"]] == [False, True]


def test_a_curve_names_every_variant_that_it_stands_beside(solved, tmp_path):
    *_, study = solved
    both = [_coordinate("thin"), _coordinate("wide")]
    matched = variants_view(study, other=study)["other"]["availability"]
    assert [line["own_variants"] for line in matched] == [[one] for one in both]
    jobs, batch = linked_study(
        tmp_path / "names", variants={"old": (6, 4), "new": (10, 10)}, baseline="old"
    )
    renamed = _screen(batch.study, jobs)
    view = variants_view(study, other=renamed, other_variant='["str","new"]')
    (line,) = view["other"]["availability"]
    assert line["own_variants"] == both


@pytest.mark.parametrize("names", [(50, 100), (0.5, 1.5), (False, True), ("50", 100)])
def test_a_reference_curve_names_variants_with_their_types(solved, names):
    study = _recalled(
        solved,
        [{"size": name, "seed": seed} for name in names for seed in (1, 2)],
        "size",
    )
    view = variants_view(study, other=study)
    lines = view["other"]["availability"]
    assert [line["own_variants"] for line in lines] == [
        [one["variant"]] for one in view["variants"]
    ]


def _sent(value):
    """What a browser sends back: it reads 20.0 as 20."""
    whole = json.dumps(value)
    return json.loads(
        whole, parse_float=lambda s: int(float(s)) if float(s) % 1 == 0 else float(s)
    )


@pytest.mark.parametrize(
    "names",
    [(50.0, 100.0), (50, 50.0), (1e22, 0.5), (-0.0, 1), (1, True), ("50.0", 50.0)],
)
def test_the_variant_of_the_other_run_is_chosen_by_type_and_value(solved, names):
    study = _recalled(
        solved,
        [{"size": name, "seed": seed} for name in names for seed in (1, 2)],
        "size",
    )
    for one in variants_view(study)["variants"]:
        # A browser writes 50.0 as 50, and Python does not.
        asked = [one["variant"]["type"], one["variant"]["value"]]
        for text in (json.dumps(asked), json.dumps(_sent(asked))):
            other = variants_view(study, other=study, other_variant=text)["other"]
            assert other["selected_variant"] == one["variant"]
            assert [line["variant"] for line in other["availability"]] == [
                one["variant"]
            ], text


def test_a_variant_of_the_other_run_needs_its_type(solved):
    *_, study = solved
    for text in ("thin", '["thin"]', '["int",50]', '{"type":"str"}'):
        with pytest.raises(ValueError):
            variants_view(study, other=study, other_variant=text)
    every = variants_view(study, other=study, other_variant="")["other"]
    assert every["selected_variant"] is None and len(every["availability"]) == 2


def test_study_selects_an_exact_value_on_a_second_axis(solved):
    big = 2**60 + 1
    study = _recalled(
        solved,
        [
            {"design": design, "load": load}
            for design in ("thin", "wide")
            for load in (float(big), big)
        ],
        "design",
    )
    coordinate_values = {"load": {"type": "int", "value": str(big)}}
    view = variants_view(
        study,
        other=study,
        baseline=_coordinate("thin"),
        coordinate_values=coordinate_values,
    )
    assert [one["label"] for one in view["variants"]] == ["thin", "wide"]
    rows = [r["row"] for one in view["variants"] for r in one["rows"]]
    assert set(rows) == set(study.expected[1::2])
    for row in view["sources"]:
        assert row["runs"] == {"used": 1, "planned": 1}
        assert row["table_query"]["selection"]["coordinate_values"] == coordinate_values
        assert {
            r["row"] for r in table_view(study, **row["table_query"])["rows"]
        } <= set(rows)
    selection = {
        "question": "placed",
        "study": "f",
        "coordinate_values": coordinate_values,
    }
    cases = study_view(study, selection=selection)
    assert cases["variants"]
    for row in cases["failure_kinds"]:
        query = row["table_query"]
        assert query["selection"]["coordinate_values"] == coordinate_values
        assert {r["row"] for r in table_view(study, **query)["rows"]} <= set(rows)

    swapped = variants_view(
        study, axis="load", coordinate_values={"design": _coordinate("wide")}
    )
    assert len(swapped["variants"]) == 2
    assert {r["row"] for one in swapped["variants"] for r in one["rows"]} == set(
        study.expected[2:]
    )


@pytest.mark.parametrize(
    ("axis", "variants", "names"),
    [
        (
            "design",
            [{"design": one} for one in (20, "20", 20.0, True)],
            ["20 (number)", "20 (text)", "20.0", "True"],
        ),
        (
            None,
            [
                {"left": "a", "right": "b · right c"},
                {"left": "a · right b", "right": "c"},
                {"left": 1, "right": "c"},
                {"left": "d", "right": "c"},
            ],
            [
                'left "a" · right "b · right c"',
                'left "a · right b" · right "c"',
                "left 1 · right c",
                "left d · right c",
            ],
        ),
    ],
)
def test_variants_with_one_label_stay_apart(solved, axis, variants, names):
    study = _recalled(solved, variants, axis)
    chosen = {"question": "placed", "study": "f"}
    view, cases = variants_view(study), study_view(study, selection=chosen)
    assert [one["label"] for one in view["variants"]] == names
    assert [one["label"] for one in cases["variants"]] == names
    keys = [one["variant_key"] for one in view["variants"]]
    assert len(set(keys)) == 4 and _parts(view, cases)[3] == set(keys)
    # Every link leads to the rows of its own variant, also after a browser read it.
    rows = dict(zip(keys, study.expected, strict=True))
    for cell in cases["failure_kinds"]:
        table = table_view(study, **_sent(cell["table_query"]), include_axes=True)
        (row,) = {one["case_ref"]["record_revision"] for one in table["rows"]}
        found = next(one for one in study.rows if one.row == rows[cell["variant_key"]])
        assert row == found.revision
        focus = {key: cell[key] for key in ("variant_key", "weight_kind", "kinds")}
        opened = study_view(study, selection=chosen, focus=_sent(focus))
        assert opened["participants"]["focus"]["variant_key"] == cell["variant_key"]


def test_a_table_keeps_coordinates_with_one_label_apart(solved):
    variants = [{"design": one} for one in (20, "20", 20.0, True)]
    study = _recalled(solved, variants, "design")
    asked = {"selection": {"question": "placed", "study": "f"}, "table": "cases"}
    column = "coordinate:design"
    grouped = table_view(study, **asked, group_by=[column], include_axes=True)
    labels = {one["id"]: one.get("labels", {}).get(column) for one in grouped["rows"]}
    assert labels == {
        "[20]": "20 (number)",
        '["20"]': "20 (text)",
        "[20.0]": "20.0",
        "[true]": None,
    }
    for one in grouped["rows"]:
        opened = table_view(study, **_sent(one["table_query"]))
        assert opened["matched"] == 4
    pivoted = table_view(
        study,
        **asked,
        group_by=["kind"],
        pivot=column,
        value="delivery",
        include_axes=True,
    )
    assert {one["label"].partition(" · ")[2] for one in pivoted["columns"][1:]} == {
        "20 (number)",
        "20 (text)",
        "20.0",
        "True",
    }


def test_a_study_in_time_names_its_question(tmp_path):
    pytest.importorskip("netlab_sim.frontend")
    report = {"metrics": ["time_metrics"], "loss_over_time": "timed"}
    job = ModelJob(
        "time",
        Path(__file__).parent / "data/models/timed_outage.yaml",
        tmp_path / "time.json",
        names=("timed",),
        workers=1,
        **readings(report),
    )
    run_jobs([job])
    settings = screen_report(report)
    summary = screen_summary(read_run(job.output), report=settings)
    view = variants_view(ScreenStudy.from_summaries([summary], report=settings))
    assert (view["question"], view["study"]) == ("timed", None)
    (worst,) = _metric(view, "time_metrics.worst_loss")["variants"]
    assert worst["median"]["approx"] == 4 and view["sources"] == []

    # The plan still asks the same timed question when a whole seed is absent.
    report = {
        **settings,
        "coordinates": {"time": {"seed": 1}, "absent": {"seed": 2}},
    }
    summary = screen_summary(read_run(job.output), report=report)
    missing = ScreenStudy.from_summaries(
        [summary], report=report, expected=("time", "absent")
    )
    scope = {"question": "timed", "use_study_question": True}
    unavailable = variants_view(missing, **scope, seed_keys=["2"])
    assert unavailable["missing_selection"] == 1
    assert unavailable["study_questions"][0]["status"] == "unavailable"
    assert "loss" not in unavailable["study_questions"][0]
    assert unavailable["timed_overview"] == []
    with pytest.raises(ValueError, match="no such question under these failures"):
        variants_view(missing, **scope, failures="unknown", seed_keys=["2"])
    recovered = variants_view(missing, **scope, seed_keys=["1"])
    assert recovered["missing_selection"] == 0
    assert recovered["timed_overview"]


def test_study_snapshot_accepts_the_time_selection_of_a_published_plan():
    time_outputs = TimeSelection(delivery=True, loads=True)
    report = {"time_outputs": time_outputs}
    typed = ScreenStudy.from_runs([], report=report)
    plain = ScreenStudy.from_runs([], report={"time_outputs": dict(time_outputs)})
    assert typed.snapshot == plain.snapshot


def test_another_run_differs_only_where_its_numbers_compare(solved, tmp_path):
    *_, study = solved

    def beside(name, **options):
        jobs, batch = linked_study(tmp_path / name, **options)
        other = variants_view(study, other=_screen(batch.study, jobs))["other"]
        return {one["metric"]: one for one in other["metrics"]}

    mega = beside("megabit", unit="Mb/s", scale=1000)
    assert mega["delivered"]["units"] == ["Mb/s"]
    for cell in mega["delivered"]["variants"]:
        assert cell["reason"] == "Different units: Gb/s and Mb/s"
        assert not cell["beside"] and "difference" not in cell
        assert cell["median"]["approx"] == 9000
    for cell in mega["bac.area"]["variants"]:
        assert cell["difference"]["estimate"] == {"approx": 0}

    fewer = beside("fewer", rates=(10,), variants={"thin": (6, 4), "ring": (8, 8)})
    thin, wide = fewer["bac.area"]["variants"]
    assert thin["runs"] == {"used": 1, "planned": 1}
    assert thin["difference"]["estimate"]["approx"] == pytest.approx(
        _metric(variants_view(study), "bac.area")["variants"][0]["median"]["approx"]
        - thin["median"]["approx"]
    )
    assert wide["reason"] == "The other run has no such variant"

    # 5% and 15% of each demand of 10 come back with links of 8 and 5.
    better = beside("better", variants={"thin": (8, 5), "wide": (10, 10)})
    thin, wide = better["bac.area"]["variants"]
    here = _metric(variants_view(study), "bac.area")["variants"][0]["median"]
    change = here["approx"] - thin["median"]["approx"]
    assert thin["difference"]["estimate"]["approx"] == pytest.approx(change)
    assert change < 0 and wide["difference"]["estimate"]["approx"] == 0


def test_each_number_counts_its_own_runs(tmp_path):
    # Of the four runs the second one of "wide" is not ready. Metrics compare over
    # shared points, and the offered and the lost traffic belong to one variant.
    jobs, batch = linked_study(tmp_path / "study")
    study = _screen(batch.study, [job for job in jobs if job.row != "wide-8"])
    view = variants_view(study)
    for found, used in (
        (_metric(view, "delivered")["variants"], [1, 1]),
        ([one["healthy_load"] for one in view["variants"]], [2, 1]),
        (view["sources"], [2, 1]),
        (view["availability"], [1, 1]),
    ):
        assert [one["runs"] for one in found] == [
            {"used": count, "planned": 2} for count in used
        ]


def test_other_question_can_read_placement_metrics_without_a_report(tmp_path):
    import yaml

    from tests.test_screen_views import STATIC

    left = yaml.safe_load(STATIC)
    right = yaml.safe_load(STATIC)
    for document in (left, right):
        document.pop("study")
        document["failures"]["cable"]["any"] = 1
    left["questions"]["placed"].update(iterations=12, seed=7)
    right["questions"]["fit"] = right["questions"].pop("placed")
    right["demands"]["d"]["rate"] = 8
    runs, _ = _published_pair(tmp_path, [left, right])
    report = {
        "metrics": ["bac", "draw_losses"],
        "placement": "placed",
        "failure_study": "cable",
        "bw_levels": [0.99],
    }
    own = ScreenStudy.from_runs(runs[:1], report=report)
    other = ScreenStudy.from_runs(runs[1:])
    result = variants_view(own, other=other)["other"]
    assert result["question"] == "fit"
    assert result["offered_differs"]
    cells = {
        metric["metric"]: metric["variants"][0]
        for metric in result["metrics"]
        if "variants" in metric
    }
    assert cells["bac.bw_at_99"]["median"]["approx"] == 0
    assert cells["draw_losses.lost_volume_ratio"]["median"]["approx"] == 1
    assert cells["draw_losses.lost_volume_ratio"]["beside"]
    assert "difference" not in cells["draw_losses.lost_volume_ratio"]
    assert cells["draw_losses.loss_probability"]["reason"] == (
        "The readings use different probability bases."
    )
    assert not cells["draw_losses.loss_probability"]["beside"]
    assert result["availability"] and not result["paired"]
