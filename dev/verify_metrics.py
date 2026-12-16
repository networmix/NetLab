"""Check fresh model job records and metrics against the two-path cut bound."""

from __future__ import annotations

import argparse
import json
from fractions import Fraction
from math import isclose, sqrt
from pathlib import Path
from random import Random
from statistics import mean, median, stdev
from typing import TYPE_CHECKING

from ngraph import Outputs

from netlab import ModelJob, check_row, read_run, run_jobs
from netlab.artifacts import write_json_atomic
from netlab.metrics.bandwidth import DeliveryObservation, bandwidth_availability
from netlab.metrics.cost_rates import (
    COST_POWER_RATES_VERSION,
    CostPowerObservation,
    cost_power_rates,
)
from netlab.metrics.model import (
    BANDWIDTH_AVAILABILITY_VERSION,
    equipment_totals,
    max_scale_factor,
    placement_bandwidth,
)

if TYPE_CHECKING:
    from netlab.results import Case, Run

LINKS = ("ab", "bd", "ac", "cd")
PROBABILITIES = tuple(Fraction(value) for value in (".9", ".95", ".99", ".999"))


def diamond(long_capacity: int = 3) -> dict:
    return {
        "units": {"resolution": 1},
        "network": {
            "nodes": {name: {"hardware": {"component": "router"}} for name in "ABCD"},
            "links": {
                name: {
                    "ends": list(name.upper()),
                    "capacity": cap,
                    "metric": metric,
                    "hardware": {"component": "optic"},
                }
                for name, cap, metric in zip(
                    LINKS,
                    (5, 5, long_capacity, long_capacity),
                    (1, 1, 2, 2),
                    strict=True,
                )
            },
        },
        "components": {
            "router": {"capex": 100, "power": 10, "power_max": 10},
            "optic": {"capex": 2, "power": 1, "power_max": 1},
        },
        "domains": {
            "net": {
                "nodes": "**",
                "forwarding": {
                    "routing": "centralized_te",
                    "admission": "controlled",
                    "source_allocation": "optimized",
                },
            }
        },
        "demands": {
            "d": {"source": "A", "destination": "D", "rate": 5 + long_capacity}
        },
        "questions": {
            "placement": {"type": "placement", "demands": "**"},
            "capacity": {"type": "max_flow", "source": "A", "destination": "D"},
        },
    }


def with_modes(document: dict, modes: list[dict], **settings) -> dict:
    document["failures"] = {"trial": {"modes": modes}}
    for question in document["questions"].values():
        question.update(failures=["trial"], **settings)
    return document


def _mode(weight: int, *links: str) -> dict:
    return {"weight": weight, "failures": [{"links": link} for link in links]}


def _job(
    output: Path,
    row: str,
    document: dict,
    *,
    metrics=None,
    price_equipment=False,
    **coordinates,
) -> ModelJob:
    return ModelJob(
        row,
        document,
        output / f"{row}.run.json",
        workers=1,
        timeout=10,
        coordinates=coordinates,
        outputs=Outputs(cost_distribution=True),
        metrics={"bandwidth_availability": BANDWIDTH_AVAILABILITY_VERSION}
        if metrics is None
        else metrics,
        price_equipment=price_equipment,
    )


def _read(job: ModelJob, completed: Run) -> Run:
    record = read_run(job.output)
    check_row(job, record)
    assert record.status == completed.status == "completed", (
        f"{job.row} did not publish a completed answer"
    )
    assert record.duration == completed.duration and tuple(record) == tuple(completed)
    assert record.duration is not None
    for name in record:
        outcome = record[name]
        original = completed[name]
        assert outcome.status == "answered", (job.row, name, outcome.reason)
        assert (
            outcome.status == original.status and outcome.duration == original.duration
        )
        assert outcome.evidence == original.evidence
        assert outcome.duration is not None and 0 <= outcome.duration <= record.duration
    return record


def _down(case: Case) -> frozenset[str]:
    return frozenset(target["link"] for target in case.down.get("links", ()))


def _rate(case: Case, *, capacity: bool) -> Fraction:
    if capacity:
        (pair,) = case.pairs
        assert pair.flow.unit == "Gb/s"
        return pair.flow.amount
    amounts = case.delivered.values()
    assert all(value.unit == "Gb/s" for value in amounts)
    return sum((value.amount for value in amounts), Fraction())


def _volumes(record: Run, question: str) -> dict[frozenset[str], Fraction]:
    outcome = record[question]
    assert outcome.rate_unit == "Gb/s"
    return {
        _down(case): _rate(case, capacity=outcome.type == "max_flow")
        for case in outcome.cases
    }


def _cost(record: Run) -> tuple[float, float]:
    totals = equipment_totals(record)
    capex, power = totals.capex, totals.power
    # Four routers and two optics per wire, including installed hardware on a cut wire.
    assert capex == 4 * 100 + 8 * 2 and power == 4 * 10 + 8
    return float(capex), float(power)


def verify_subsets(output: Path) -> dict:
    cuts = [
        tuple(link for i, link in enumerate(LINKS) if mask & (1 << i))
        for mask in range(16)
    ]
    job = _job(
        output,
        "weighted-cuts",
        with_modes(diamond(), [_mode(mask + 1, *cut) for mask, cut in enumerate(cuts)]),
        price_equipment=True,
    )
    record = _read(job, run_jobs([job])[job.row])
    expected = {
        frozenset(cut): (0 if mask & 3 else 5) + (0 if mask & 12 else 3)
        for mask, cut in enumerate(cuts)
    }
    assert _volumes(record, "placement") == expected
    assert _volumes(record, "capacity") == expected
    for question in ("placement", "capacity"):
        assert {_down(case): case.weight for case in record[question].cases} == {
            frozenset(cut): Fraction(mask + 1, 136) for mask, cut in enumerate(cuts)
        }
    area = placement_bandwidth(record, "placement", probabilities=PROBABILITIES)
    assert area is not None and area.healthy == 8 and area.draws is None
    # Short path has total weight 1+5+9+13=28, long path 1+2+3+4=10.
    assert area.area == 5 / 32 and not any(area.bandwidth_shares.values())
    expanded = bandwidth_availability(
        (
            DeliveryObservation(float(expected[frozenset(cut)]))
            for mask, cut in enumerate(cuts)
            for _ in range(mask + 1)
        ),
        8,
    )
    assert (
        expanded is not None
        and expanded.draw_count == 136
        and expanded.event_area == area.area
    )
    _cost(record)
    return {"cuts": len(cuts), "weight": 136, "area": float(area.area)}


def verify_scale(output: Path) -> dict:
    doc = diamond()
    doc["units"]["resolution"] = 1 / 4096
    doc["failures"] = {"cut-short": {"links": "bd"}}
    doc["questions"] = {
        "bound": {
            "type": "max_scale",
            "resolution": 0.125,
            "demands": "d",
            "failures": ["cut-short"],
        }
    }
    job = ModelJob("scale", doc, output / "scale.run.json", workers=1)
    record = _read(job, run_jobs((job,))[job.row])
    outcome = record["bound"]
    # Check the emitted search history separately from the public scale reading.
    wire = json.loads(job.output.read_text(encoding="utf-8"))
    (question,) = wire["questions"]
    (answer,) = question["observation"]["document"]["answers"]
    (study,) = answer["result"]["studies"]
    # An 8-unit offer fits both paths at scale 1, but only 3 units survive
    # a cut to the 5-unit route. Both limits lie on the grid of 1/8.
    for case, evidence in zip(outcome.cases, study["cases"], strict=True):
        capacity = {frozenset(): 8, frozenset({"bd"}): 3}[_down(case)]
        probe = evidence["history"][evidence["best_probe"]]
        assert case.scale == Fraction(capacity, 8)
        assert case.stop_reason == "resolution"
        assert probe["outcome"] == "feasible"
        assert Fraction(answer["q"]) * probe["totals"]["delivered_units"] == capacity
    result = max_scale_factor(record, "bound")
    assert result == Fraction(3, 8)
    return {"scale": str(result)}


def verify_variants(output: Path) -> dict:
    priority = with_modes(diamond(), [_mode(1, "ab")])
    priority["demands"] = {
        "first": {"source": "A", "destination": "D", "rate": 5, "priority": 0},
        "last": {"source": "A", "destination": "D", "rate": 3, "priority": 1},
    }
    grouped = diamond()
    grouped["demands"]["d"]["source"] = ["B", "C"]
    grouped["demands"]["d"]["mode"] = "pairwise"
    # Keep one path per source. Otherwise C can detour through A and B.
    del grouped["network"]["links"]["ab"], grouped["network"]["links"]["ac"]
    combined = diamond()
    combined["demands"]["d"]["mode"] = "combine"
    combined = with_modes(combined, [_mode(1, "ab")])
    both = with_modes(diamond(), [_mode(1, "ab")])
    both["demands"]["reverse"] = {"source": "D", "destination": "A", "rate": 8}
    disconnected = with_modes(diamond(), [_mode(1, *LINKS)])
    jobs = [
        _job(output, name, doc)
        for name, doc in (
            ("priorities", priority),
            ("pairwise", grouped),
            ("combine", combined),
            ("bidirectional", both),
            ("baseline-only", diamond()),
            ("disconnected", disconnected),
        )
    ]
    returned = run_jobs(jobs, processes=2)
    records = {job.row: _read(job, returned[job.row]) for job in jobs}
    # After cutting the short path, the first demand fills the three-unit path.
    case = records["priorities"]["placement"].cases[1]
    assert {key: value.amount for key, value in case.delivered.items()} == {
        "first": 3,
        "last": 0,
    }
    (case,) = records["pairwise"]["placement"].cases
    # One total of 8 is split evenly. B and C can deliver 4 and 3, not 8 each.
    assert case.offered["d"].amount == 8
    assert {leaf.sources: leaf.delivered.amount for leaf in case.leaves} == {
        ("B",): 4,
        ("C",): 3,
    }
    assert _volumes(records["combine"], "placement")[frozenset({"ab"})] == 3
    assert _volumes(records["bidirectional"], "placement")[frozenset({"ab"})] == 6
    (case,) = records["baseline-only"]["placement"].cases
    assert case.delivered["d"].amount == 8
    assert (
        placement_bandwidth(records["baseline-only"], "placement", probabilities=())
        is None
    )
    all_down = frozenset(LINKS)
    assert _volumes(records["disconnected"], "placement")[all_down] == 0
    assert _volumes(records["disconnected"], "capacity")[all_down] == 0
    return {"variants": list(records)}


def verify_seeds(output: Path) -> dict:
    from netlab.metrics.paired import PAIRED_COMPARISON_VERSION, paired_comparison

    metrics = {
        "bandwidth_availability": BANDWIDTH_AVAILABILITY_VERSION,
        "cost_power_rates": COST_POWER_RATES_VERSION,
        "paired_comparison": PAIRED_COMPARISON_VERSION,
    }
    jobs, expected = [], {}
    for design, long in (("baseline", 3), ("upgraded", 6), ("lean", 2)):
        for index, seed in enumerate(range(101, 106)):
            count = 9 + index * 10
            row = f"{design}-{seed}"
            doc = with_modes(
                diamond(long),
                [_mode(1, link) for link in LINKS],
                iterations=count,
                seed=seed,
            )
            jobs.append(
                _job(
                    output,
                    row,
                    doc,
                    metrics=metrics,
                    price_equipment=True,
                    design=design,
                    seed=seed,
                )
            )
            # Four equally wide intervals, one per single-link cut. Pick the
            # interval directly from the stated stream for each occurrence.
            draws = (
                Random(json.dumps([seed, draw], separators=(",", ":")).encode("utf-8"))
                for draw in range(count)
            )
            lost_links = [int(4 * rng.random()) for rng in draws]
            expected[design, seed] = (
                5 + long,
                [long if i < 2 else 5 for i in lost_links],
                [lost_links.count(i) for i in range(4)],
            )
    completed = run_jobs(jobs, processes=2)
    areas: dict[str, dict[int, float]] = {}
    expected_areas: dict[str, dict[int, Fraction]] = {}
    for job in jobs:
        record = _read(job, completed[job.row])
        design, seed = record.coordinates["design"], record.coordinates["seed"]
        assert isinstance(design, str) and type(seed) is int
        healthy, samples, counts = expected[design, seed]
        long = healthy - 5
        expected_weights = {
            frozenset({link}): n for link, n in zip(LINKS, counts, strict=True) if n
        }
        for question in ("placement", "capacity"):
            outcome = record[question]
            remaining = {**expected_weights, frozenset(): 0}
            for case in outcome.cases:
                cut = _down(case)
                assert cut in remaining and case.weight == remaining.pop(cut)
                want = healthy if not cut else long if cut & {"ab", "bd"} else 5
                actual = _rate(case, capacity=outcome.type == "max_flow")
                assert actual == want, (
                    f"{job.row} {question} cut {sorted(cut)}: expected {want}, got {actual}"
                )
            assert not remaining, f"{job.row} {question}: missing cuts {remaining}"
        report = placement_bandwidth(record, "placement", probabilities=PROBABILITIES)
        assert (
            report is not None
            and report.healthy == healthy
            and report.draws == len(samples)
        )
        exact = Fraction(sum(samples), len(samples) * healthy)
        assert report.area == exact
        for p, share in report.bandwidth_shares.items():
            guaranteed = max(
                v
                for v in set(samples)
                if Fraction(sum(x >= v for x in samples), len(samples)) >= p
            )
            assert share == guaranteed / healthy
        costs = cost_power_rates(
            [
                CostPowerObservation(
                    *_cost(record),
                    healthy,
                    report.bandwidth_shares[Fraction(999, 1000)],
                )
            ]
        )
        assert (
            costs.cost_per_healthy_delivery is not None
            and costs.power_per_reliable_delivery is not None
        )
        assert isclose(costs.cost_per_healthy_delivery, 416 / healthy, rel_tol=1e-14)
        assert isclose(
            costs.power_per_reliable_delivery, 48 / min(samples), rel_tol=1e-14
        )
        areas.setdefault(design, {})[seed] = float(report.area)
        expected_areas.setdefault(design, {})[seed] = exact
    paired = paired_comparison(
        areas["upgraded"], areas["baseline"], normalization="difference", alpha=0.05
    )
    deltas = [
        expected_areas["upgraded"][seed] - expected_areas["baseline"][seed]
        for seed in range(101, 106)
    ]
    statistic = float(mean(deltas)) * sqrt(5) / stdev(deltas)
    # For 4 degrees of freedom the t density integrates to (3u - u³)/4
    # above the midpoint, where u=|t|/sqrt(t²+4).
    u = abs(statistic) / sqrt(statistic**2 + 4)
    assert paired["n"] == 5 and paired["status"] == "tested"
    assert isclose(paired["mean_diff"], float(mean(deltas)), rel_tol=1e-12)
    assert isclose(paired["t_stat"], statistic, rel_tol=1e-12)
    assert isclose(paired["p"], 1 - (3 * u - u**3) / 2, rel_tol=1e-12)
    for design, seed_areas in areas.items():
        assert isclose(
            median(seed_areas.values()),
            float(median(expected_areas[design].values())),
            rel_tol=1e-14,
        )
    return {
        "seeds": 5,
        "designs": list(areas),
        "metrics": metrics,
        "paired": {
            **paired,
            "metric": "paired_comparison",
            "version": metrics["paired_comparison"],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    summary = {}
    for name, verify in (
        ("subsets", verify_subsets),
        ("scale", verify_scale),
        ("variants", verify_variants),
        ("seeds", verify_seeds),
    ):
        summary[name] = verify(output)
        print(f"{name}: {json.dumps(summary[name])}", flush=True)
    write_json_atomic(output / "verification.json", summary)
    print(
        "Verified fresh records for 16 weighted cut subsets, case scale limits, "
        "six variants and five paired seeds."
    )


if __name__ == "__main__":
    main()
