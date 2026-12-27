"""The variants of a study side by side, against its comparison and counts by hand."""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path
from random import Random

import pytest

from netlab import ModelJob, compare, losses, read_run, readings, run_jobs
from netlab._screen_study import ScreenStudy, study_view
from netlab._screen_variants import _thin
from netlab.views import screen_report, screen_summary, summary_view, variants_view

F = Fraction
METRICS = ["bac", "delivered", "draw_losses", "alpha_star"]


def linked_study(
    folder, *, unit="Gb/s", scale=1, rates=(10, 8), variants=None, **changes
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
            assert a["median"] == b["median"]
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


def test_a_curve_steps_where_the_delivery_does(solved):
    *_, study = solved
    thin, wide = variants_view(study)["availability"]
    assert (thin["runs"], thin["error"]) == ({"used": 2, "planned": 2}, 0)
    # Of 10 are left 10, 6, 4 and 0, and of 8 are left 8, 6, 4 and 0.
    expected = [
        [0.5, 1, 1, 1],
        [0.6, 0.6, 0.675, 0.75],
        [0.9, 0.4, 0.45, 0.5],
        [1, 0, 0, 0],
    ]
    assert thin["steps"] == [pytest.approx(step) for step in expected]
    assert wide["steps"] == [pytest.approx([0.9, 1, 1, 1]), pytest.approx([1, 0, 0, 0])]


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


def _names(view, cases):
    """The names of the variants in every part of a study's page."""
    pair = view["extra_capacity"]
    rows = [
        *view["bottleneck"]["unnamed"],
        *(row for group in view["bottleneck"]["boundaries"] for row in group["rows"]),
    ]
    return [
        {one["label"] for one in view["variants"]},
        {pair["before_label"], pair["after_label"]},
        {row["variant_label"] for row in rows},
        {one["variant_label"] for one in cases["distribution"]["series"]},
        {one["variant_label"] for one in cases["failure_kinds"]},
    ]


def test_a_variant_has_one_name_in_every_answer(tmp_path):
    # JSON does not tell 10.0 from 10, so a reader cannot name the variant itself.
    variants = {10.0: (6, 4), 20.5: (10, 10)}
    jobs, batch = linked_study(
        tmp_path / "numbers", rates=(10,), variants=variants, baseline=10.0
    )
    study = _screen(batch.study, jobs)
    view = variants_view(study)
    cases = study_view(study, selection={"question": "placed", "study": "f"})
    assert _names(view, cases) == [{"10.0", "20.5"}] * 5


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
    names = {one["label"] for one in view["variants"]}
    assert len(names) == len(whole.rows)
    assert _names(view, cases)[3] == names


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
        assert "difference" not in cell and cell["median"]["approx"] == 9000
    for cell in mega["bac.area"]["variants"]:
        assert cell["difference"]["estimate"] == {"approx": 0}

    fewer = beside("fewer", rates=(10,), variants={"thin": (6, 4), "ring": (8, 8)})
    thin, wide = fewer["bac.area"]["variants"]
    assert thin["reason"] == "Different points: 2 and 1, 1 the same"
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
