"""Model studies through the public NetLab and TopoGen APIs."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from math import copysign
from pathlib import Path
from typing import TYPE_CHECKING

import netlab_model as nm
import netlab_topogen as tg
import pytest
import yaml

import netlab
from dev import verify_metrics
from netlab import ModelJob, StaticSelection, read_run, run_jobs
from netlab.artifacts import fingerprint
from netlab.jobs import _publish
from netlab.metrics.model import placement_bandwidth, scale_worst_case
from netlab.run_record import _seal_record
from netlab.study import _check_run
from tests.record_samples import (
    answer_of,
    cases_of,
    measured_column,
    viewed_cases_of,
    with_wheel_identities,
)

if TYPE_CHECKING:
    from netlab.results import Run

FORWARDING = {
    "routing": "centralized_te",
    "admission": "controlled",
    "source_allocation": "optimized",
}


def _wire(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _record_file(path: Path, payload: dict) -> Run:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return read_run(path)


def _timed_out(path: Path, *, built: bool = False) -> Run:
    row = _wire(path)
    for field in ("provenance", "requested_questions", "reuse_refusal"):
        row.pop(field, None)
    if not built:
        row.pop("build", None)
    row.update(
        status="timeout",
        questions=[],
        issues=[
            {"rule": "timeout", "message": "Solve deadline exceeded", "elements": []}
        ],
    )
    return _seal_record(row)


def _diamond(tmp_path, report):
    settings = netlab.readings(report)
    document = yaml.safe_load(
        (Path(__file__).parent / "data/models/placement_diamond.yaml").read_text()
    )
    document["vars"] = {"bd-cap": 5}
    document["network"]["links"]["bd"]["capacity"] = "$bd-cap"
    for link in ("ac", "cd"):
        document["network"]["links"][link]["metric"] = 2
    document["demands"]["d"]["rate"] = 20
    document["domains"]["net"]["forwarding"] = FORWARDING
    model = nm.build_model(document)
    return [
        ModelJob(
            str(cap),
            yaml.safe_load(nm.write_model(model.with_vars({"bd-cap": cap}))),
            tmp_path / f"{cap}.json",
            coordinates={"bd-cap": cap},
            names=("healthy", "cut"),
            workers=1,
            **settings,
        )
        for cap in (5, 11)
    ]


_RATES = (
    "cost_per_healthy_delivery",
    "power_per_healthy_delivery",
    "cost_per_reliable_delivery",
    "power_per_reliable_delivery",
)


def _diamond_report():
    return {
        "metrics": ["delivered", "latency_stretch"],
        "placement": "healthy",
        "axis": "bd-cap",
        "baseline": 5,
        "claims": {
            "more": {"variant": 11, "metric": "delivered", "normalization": "ratio"},
            "stretch": {
                "variant": 11,
                "metric": "latency_stretch.healthy_WES",
                "normalization": "ratio",
            },
        },
        "family": ["more", "stretch"],
        "significance": 0.05,
    }


def test_cost_diamond(tmp_path):
    report = _diamond_report()
    rows = _diamond(tmp_path, report)
    records = run_jobs(rows, processes=2)
    result = netlab.compare(rows, records, report=report)
    assert result["pairs"] == (("5", "11"),)
    assert result["rows"] == {
        name: netlab.measure(record, report=report) for name, record in records.items()
    }
    # A to D: A-B-D costs 1+1 and is the reference, A-C-D costs 2+2 (stretch 2).
    # B-D capacity 5 puts 5 units at stretch 1 and 11 at 2; capacity 11 puts
    # 11 at 1 and 9 at 2. WES is the share at stretch 2.
    for row, expected, p50, wes in zip(
        rows, (16, 20), (2, 1), (Fraction(11, 16), Fraction(9, 20)), strict=True
    ):
        record = _wire(row.output)
        assert (
            records[row.row].outputs
            == record["settings"]["outputs"]
            == {
                "cost_distribution": True,
                "reference_cost": True,
            }
        )
        assert _reference(record, "healthy") == [2]
        (placed,) = viewed_cases_of(record, "healthy")[0]["rows"]
        assert placed["cost_distribution"]["kind"] == "delivered_by_path_cost"
        delivery = result["rows"][row.row]["delivered"]
        assert delivery == {
            "status": "established",
            "value": {"amount": Fraction(expected), "rate_unit": "Gb/s"},
        }
        stretch = result["rows"][row.row]["latency_stretch"]
        assert stretch["status"] == "established"
        value = stretch["value"]
        # One healthy case: the failure median is that case.
        for phase in ("healthy", "failure"):
            assert value[f"{phase}_p50"] == p50
            assert value[f"{phase}_p99"] == 2
            assert value[f"{phase}_WES"] == pytest.approx(float(wes))
            assert value[f"{phase}_best_path_share"] == pytest.approx(float(1 - wes))
    more = result["claims"]["more"]
    assert (more["n"], more["estimate"], more["p"], more["p_adj"]) == (
        1,
        1.25,
        None,
        None,
    )
    stretch = result["claims"]["stretch"]
    assert stretch["n"] == 1 and "one matched pair" in stretch["reason"]
    assert more["effect_unit"] is None
    difference = {
        **report,
        "claims": {
            **report["claims"],
            "more": {**report["claims"]["more"], "normalization": "difference"},
        },
    }
    claims = netlab.compare(rows, records, report=difference)["claims"]
    assert claims["more"]["effect_unit"] == "Gb/s"
    # (9/20) / (11/16) = 36/55.
    assert stretch["estimate"] == pytest.approx(36 / 55)
    assert netlab.readings(
        {**report, "outputs": StaticSelection(cost_distribution=True)}
    ) == (netlab.readings(report))


def _stretch_diamond(**changes):
    """A to D over A-B-D costs 1+1, over A-C-D 1+2; every link carries 10."""
    metrics = {"ab": 1, "bd": 1, "ac": 1, "cd": 2}
    document = {
        "units": {"resolution": 1},
        "network": {
            "nodes": {name: {} for name in "ABCD"},
            "links": {
                name: {"ends": list(name.upper()), "capacity": 10, "metric": metric}
                for name, metric in metrics.items()
            },
        },
        "domains": {"net": {"nodes": "**", "forwarding": FORWARDING}},
        "demands": {"d": {"source": "A", "destination": "D", "rate": 15}},
        "questions": {"placed": {"type": "placement", "demands": "**"}},
    }
    for key, value in changes.items():
        document[key] = {**document.get(key, {}), **value}
    return document


def _stretch_report(**changes):
    return {"metrics": ["latency_stretch"], "placement": "placed", **changes}


def _stretch_row(tmp_path, report, document, name="base"):
    return ModelJob(
        name,
        document,
        tmp_path / f"{name}.json",
        coordinates={"choice": name},
        workers=1,
        **netlab.readings(report),
    )


def _stretch(tmp_path, report, document):
    job = _stretch_row(tmp_path, report, document)
    record = run_jobs([job])["base"]
    return _wire(job.output), netlab.measure(record, report=report)["latency_stretch"]


def _stretch_pair(tmp_path, report, document):
    """The same document twice, for a claim between identical rows."""
    return [_stretch_row(tmp_path, report, document, name) for name in ("base", "same")]


def test_latency_failure_median_uses_case_weights(tmp_path):
    # Chances 1/4 healthy, 1/2 B-D down, 1/4 A-C down. Healthy: 10 at stretch 1
    # and 5 at 3/2 (cost 3 / 2). B-D down: 10 at 3/2. A-C down: 10 at 1.
    # Weighted medians over counts 1, 2, 1: p50 of 1, 3/2, 3/2, 1 is 5/4;
    # WES of 1/6, 1/2, 1/2, 0 is (1/6 + 1/2)/2 = 1/3. Unweighted: 1 and 1/6.
    document = _stretch_diamond(
        failures={
            "trial": {
                "modes": [
                    {"weight": 1, "failures": []},
                    {"weight": 2, "failures": [{"links": "bd"}]},
                    {"weight": 1, "failures": [{"links": "ac"}]},
                ]
            }
        },
        questions={
            "placed": {"type": "placement", "demands": "**", "failures": ["trial"]}
        },
    )
    report = _stretch_report(
        axis="choice",
        baseline="base",
        claims={
            "tail": {
                "variant": "same",
                "metric": "latency_stretch.failure_p50",
                "normalization": "ratio",
            }
        },
        family=["tail"],
        significance=0.05,
        failure_study="trial",
    )
    rows = _stretch_pair(tmp_path, report, document)
    records = run_jobs(rows)
    result = netlab.compare(rows, records, report=report)
    stretch = result["rows"]["base"]["latency_stretch"]
    assert stretch["status"] == "established", stretch.get("reason")
    expected = {
        "healthy_p50": 1,
        "healthy_p95": 3 / 2,
        "healthy_p99": 3 / 2,
        "healthy_WES": 1 / 6,
        "healthy_SLO_1_2": 2 / 3,
        "healthy_SLO_1_5": 1,
        "healthy_best_path_share": 2 / 3,
        "failure_p50": 5 / 4,
        "failure_p95": 3 / 2,
        "failure_p99": 3 / 2,
        "failure_WES": 1 / 3,
        "failure_SLO_1_2": 1 / 3,
        "failure_SLO_1_5": 1,
        "failure_best_path_share": 1 / 3,
    }
    # The reading names its one reference.
    value = dict(stretch["value"])
    assert value.pop("reference") == "least_healthy_path_cost"
    assert value == pytest.approx(expected)
    assert "reason" not in stretch
    assert result["claims"]["tail"]["estimate"] == 1


def test_latency_reference_is_the_shortest_path_not_the_cheapest_used(tmp_path):
    # e (B to D, placed first) fills B-D, so d reaches D only over A-C-D at
    # cost 3. Against the shortest A to D cost 2, d's 10 units have stretch
    # 3/2 and e's 10 units over B-D have 1: p99 3/2, WES 10/20 * 1/2 = 1/4.
    # The cheapest cost d used (3) would give stretch 1 everywhere.
    document = _stretch_diamond(
        demands={
            "e": {"source": "B", "destination": "D", "rate": 10, "priority": 0},
            "d": {"source": "A", "destination": "D", "rate": 15, "priority": 1},
        }
    )
    record, stretch = _stretch(tmp_path, _stretch_report(), document)
    rows = viewed_cases_of(record, "placed")[0]["rows"]
    assert [(row["demand"], row["sources"], row["destinations"]) for row in rows] == [
        ("e", ["B"], ["D"]),
        ("d", ["A"], ["D"]),
    ]
    assert _reference(record, "placed") == [1, 2]
    assert stretch["status"] == "established", stretch.get("reason")
    value = stretch["value"]
    assert (value["healthy_p50"], value["healthy_p99"]) == (1, 3 / 2)
    assert value["healthy_WES"] == pytest.approx(1 / 4)
    assert value["healthy_best_path_share"] == pytest.approx(1 / 2)


@pytest.mark.parametrize("drain", ["hard", "soft", "last_resort"])
def test_latency_under_maintenance_drains(tmp_path, drain):
    # A hard drain of B leaves A-C-D: 10 units at cost 3 against the
    # undrained reference 2. A soft drain with a metric adds it to path costs;
    # a last-resort soft drain keeps the costs and fills A-C-D first.
    soft = "last_resort" if drain == "last_resort" else {"metric": 100}
    document = _stretch_diamond(
        domains={
            "net": {
                "nodes": "**",
                "forwarding": FORWARDING,
                "drain": {"soft": soft, "hard": "exclude"},
            }
        },
        questions={
            "placed": {
                "type": "placement",
                "demands": "**",
                "maintenance": {"upgrade": {"any": 1}},
            }
        },
    )
    mode = "hard" if drain == "hard" else "soft"
    document["maintenance"] = {
        "upgrade": {"select": {"nodes": ["B"]}, "phases": [{"drain": mode}]}
    }
    record, stretch = _stretch(tmp_path, _stretch_report(), document)
    assert _reference(record, "placed") == [2]
    if drain == "hard":
        assert stretch["status"] == "established", stretch.get("reason")
        value = stretch["value"]
        assert value["healthy_p50"] == value["healthy_p99"] == 3 / 2
        assert value["healthy_WES"] == 1 / 2
        assert value["healthy_best_path_share"] == 0
    else:
        (row,) = viewed_cases_of(record, "placed")[0]["rows"]
        bins = row["cost_distribution"]["bins"]
        # With a metric, A-B-D costs 1 + (1 + 100) with B's outgoing directions
        # raised. As a last resort, B carries only the 5 units A-C-D cannot.
        assert [(b["physical_path_cost"], b["delivered_units"]) for b in bins] == (
            [(3, 10), (102, 5)] if drain == "soft" else [(2, 5), (3, 10)]
        )
        assert stretch == {
            "status": "not established",
            "reason": "Latency stretch is not established under a soft drain",
        }


def test_a_damaged_soft_drain_group_is_not_an_empty_one(tmp_path):
    # B is soft-drained, so latency is not established. A soft-drain group
    # changed after the run, even to an empty list, must not read as nothing
    # drained: the record check refuses the record.
    document = _stretch_diamond(
        domains={
            "net": {
                "nodes": "**",
                "forwarding": FORWARDING,
                "drain": {"soft": {"metric": 100}, "hard": "exclude"},
            }
        },
        questions={
            "placed": {
                "type": "placement",
                "demands": "**",
                "maintenance": {"upgrade": {"any": 1}},
            }
        },
    )
    document["maintenance"] = {
        "upgrade": {"select": {"nodes": ["B"]}, "phases": [{"drain": "soft"}]}
    }
    report = _stretch_report(
        metrics=["latency_stretch", "delivered"], axis="choice", baseline="base"
    )
    rows = _stretch_pair(tmp_path, report, document)
    records = run_jobs(rows)
    values = netlab.measure(records["same"], report=report)
    assert values == {
        "latency_stretch": {
            "status": "not established",
            "reason": "Latency stretch is not established under a soft drain",
        },
        "delivered": {
            "status": "established",
            "value": {"amount": 15, "rate_unit": "Gb/s"},
        },
    }
    wire = _wire(rows[1].output)
    (study,) = answer_of(wire, "placed")["result"]["studies"]
    assert study["drained"]["soft"] == {"nodes": ["B"], "links": [], "edges": []}
    message = re.escape("Record 'same': Question 'placed': ")
    for damage in (
        lambda soft: soft.pop("nodes"),
        lambda soft: soft.update(nodes=None),
        lambda soft: soft.update(nodes={}),
        lambda soft: soft.update(nodes=[]),
        lambda soft: soft.pop("links"),
    ):
        damaged = deepcopy(wire)
        damage(answer_of(damaged, "placed")["result"]["studies"][0]["drained"]["soft"])
        with pytest.raises(ValueError, match=message):
            _record_file(tmp_path / "damaged.json", damaged)


def test_latency_counts_physical_links_not_the_pool_ingress(tmp_path):
    # A counted optimized mesh feeds A1 and A2 from one synthetic head. The
    # analysis-graph cost 2 counts that ingress; the 16 units cross one
    # physical link of metric 1, the shortest path from either source.
    document = {
        "units": {"resolution": 1},
        "network": {
            "nodes": {"A1": {}, "A2": {}, "T": {}},
            "links": {
                "a1t": {"ends": ["A1", "T"], "capacity": 10, "metric": 1},
                "a2t": {"ends": ["A2", "T"], "capacity": 6, "metric": 1},
            },
        },
        "domains": {
            "net": {
                "nodes": "**",
                "forwarding": {"routing": "shortest_paths"},
                "meshes": {
                    "gold": {"demands": "d", "count": 16, "routing": "centralized_te"}
                },
            }
        },
        "demands": {
            "d": {
                "source": ["A1", "A2"],
                "destination": "T",
                "rate": 16,
                "mode": "combine",
            }
        },
        "questions": {"placed": {"type": "placement", "demands": "**"}},
    }
    record, stretch = _stretch(tmp_path, _stretch_report(), document)
    (row,) = viewed_cases_of(record, "placed")[0]["rows"]
    assert [
        (b["cost"], b["physical_path_cost"], b["delivered_units"])
        for b in row["cost_distribution"]["bins"]
    ] == [(2, 1, 16)]
    assert _reference(record, "placed") == [1]
    assert stretch["status"] == "established", stretch.get("reason")
    assert stretch["value"]["healthy_p99"] == 1
    assert stretch["value"]["healthy_best_path_share"] == 1


def test_latency_reference_honours_transit(tmp_path):
    # B's domain bars transit, so the healthy network forwards A to D only
    # over A-C-D: reference 3. Its 10 units cost 3: stretch 1 everywhere.
    document = _stretch_diamond(
        domains={
            "net": {"nodes": ["A", "C", "D"], "forwarding": FORWARDING},
            "barred": {"nodes": "B", "transit": False},
        }
    )
    record, stretch = _stretch(tmp_path, _stretch_report(), document)
    (row,) = viewed_cases_of(record, "placed")[0]["rows"]
    bins = [
        (b["physical_path_cost"], b["delivered_units"])
        for b in row["cost_distribution"]["bins"]
    ]
    assert (_reference(record, "placed"), bins) == ([3], [(3, 10)])
    assert stretch["status"] == "established", stretch.get("reason")
    value = stretch["value"]
    assert (value["healthy_p99"], value["healthy_WES"]) == (1, 0)
    assert value["healthy_best_path_share"] == 1


def test_latency_healthy_values_stay_when_no_weighted_case_delivers(tmp_path):
    # The only failure mode cuts A-B and A-C, so case 0 has chance 0 and the
    # one weighted case delivers nothing. The healthy control still has 10
    # units at stretch 1 and 5 at 3/2: p50 1, p99 3/2, WES 5/15 * 1/2 = 1/6.
    document = _stretch_diamond(
        failures={
            "cut": {
                "modes": [{"weight": 1, "failures": [{"links": "ab"}, {"links": "ac"}]}]
            }
        },
        questions={
            "placed": {"type": "placement", "demands": "**", "failures": ["cut"]}
        },
    )
    report = _stretch_report(
        axis="choice",
        baseline="base",
        claims={
            "healthy": {
                "variant": "same",
                "metric": "latency_stretch.healthy_p99",
                "normalization": "ratio",
            },
            "failure": {
                "variant": "same",
                "metric": "latency_stretch.failure_p99",
                "normalization": "ratio",
            },
        },
        family=["healthy", "failure"],
        significance=0.05,
        failure_study="cut",
    )
    rows = _stretch_pair(tmp_path, report, document)
    records = run_jobs(rows)
    cases = records["base"]["placed"].cases
    assert [case.weight for case in cases] == [0, 1]
    result = netlab.compare(rows, records, report=report)
    stretch = result["rows"]["base"]["latency_stretch"]
    assert stretch["status"] == "established", stretch.get("reason")
    healthy = {
        "p50": 1,
        "p95": 3 / 2,
        "p99": 3 / 2,
        "WES": 1 / 6,
        "SLO_1_2": 2 / 3,
        "SLO_1_5": 1,
        "best_path_share": 2 / 3,
    }
    assert stretch["value"] == {
        **{f"healthy_{name}": pytest.approx(v) for name, v in healthy.items()},
        **{f"failure_{name}": None for name in healthy},
        "reference": "least_healthy_path_cost",
    }
    assert stretch["reason"] == "No weighted case of the study delivers traffic"
    assert result["claims"]["healthy"]["estimate"] == 1
    assert result["claims"]["failure"]["estimate"] is None


@pytest.mark.parametrize("stored", [4, 1])
def test_latency_reads_only_the_sealed_reference(tmp_path, stored):
    # The worker sealed reference 2 with its digest. A stored 4 would give
    # stretch below 1; a stored 1 gives plausible values at or above 1.
    record, _ = _stretch(tmp_path, _stretch_report(), _stretch_diamond())
    changed = deepcopy(record)
    assert _reference(changed, "placed") == [2]
    _named(changed, "placed")["observation"]["reference_cost"] = [stored]
    # The record check refuses the changed reference before any reading.
    with pytest.raises(ValueError) as refused:
        _record_file(tmp_path / "damaged.json", changed)
    assert str(refused.value).endswith(
        "Record 'base': "
        "Question 'placed': observation.reference_cost is missing or invalid"
    )


@pytest.mark.parametrize("rate", [15, 10])
def test_latency_compares_large_integer_costs_exactly(tmp_path, rate):
    # A-B-D costs 1,500,000,001 and A-C-D one more. At rate 15, 10 units take
    # the shortest path and 5 the longer: best share 10/15, WES 5/15 times
    # 1/1,500,000,001. At rate 10 all units take the shortest path.
    document = _stretch_diamond(
        demands={"d": {"source": "A", "destination": "D", "rate": rate}}
    )
    for link in ("ab", "ac"):
        document["network"]["links"][link]["metric"] = 1_500_000_000
    record, stretch = _stretch(tmp_path, _stretch_report(), document)
    assert _reference(record, "placed") == [1_500_000_001]
    assert stretch["status"] == "established", stretch.get("reason")
    value = stretch["value"]
    if rate == 15:
        assert value["healthy_best_path_share"] == 2 / 3
        assert value["healthy_WES"] == float(Fraction(1, 3 * 1_500_000_001))
        assert value["healthy_p99"] == float(Fraction(1_500_000_002, 1_500_000_001))
    else:
        assert value["healthy_best_path_share"] == 1
        assert (value["healthy_WES"], value["healthy_p99"]) == (0, 1)


def test_latency_reads_only_conserved_path_costs(tmp_path):
    # The record also holds a max_flow question, whose capacity reading is a
    # marginal curve. Latency reads only the placement's path costs.
    report = _stretch_report(placement="placement")
    # Demand 8 from A to D: 5 over A-B-D at cost 2, 3 over A-C-D at cost 4.
    record, stretch = _stretch(tmp_path, report, verify_metrics.diamond())
    (pair,) = cases_of(record, "capacity")[0]["pairs"]
    assert pair["cost_distribution"]["kind"] == "marginal_curve"
    # The max_flow question keeps no reference costs: they are the placement's.
    assert "reference_cost" not in _named(record, "capacity")["observation"]
    assert stretch["status"] == "established", stretch.get("reason")
    # 3 of 8 units at stretch 4/2.
    assert stretch["value"]["healthy_WES"] == pytest.approx(3 / 8)
    # A placement row's bins in the capacity curve's form, or carrying 4 of
    # the 5 units its row delivers over A-B-D, are refused by the module's
    # check of the document, even with the answer's fingerprint recomputed.
    for damage, message in (
        ("kind", "cost_distribution"),
        ("volume", "cost_distribution"),
    ):
        for resealed in (False, True):
            changed = deepcopy(record)
            placement = _named(changed, "placement")
            (value,) = measured_column(
                answer_of(changed, "placement"), "leaf.cost_distribution", 0
            )
            if damage == "kind":
                value["kind"] = "marginal_curve"
            else:
                assert value["bins"][0]["delivered_units"] == 5
                value["bins"][0]["delivered_units"] = 4
            if resealed:
                placement["expected"]["answer_sha256"] = fingerprint(
                    placement["observation"]["document"]
                )
            with pytest.raises(ValueError) as refused:
                _record_file(tmp_path / "damaged.json", changed)
            assert (
                "Record 'base': Question 'placement': "
                "answers /answers/0/result/studies/0/cases/0/"
            ) in str(refused.value), (damage, resealed, str(refused.value))
            assert message in str(refused.value)


def test_missing_reading_is_a_preflight_error(tmp_path):
    report = {"metrics": ["bac"], "placement": "cut", "bw_levels": [0.9, 0.99]}

    def run(study):
        job = _diamond(tmp_path, study)[0]
        return netlab.measure(run_jobs([job])[job.row], report=study)

    with pytest.raises(ValueError, match="bac.*failure_study"):
        run(report)
    assert list(tmp_path.iterdir()) == []
    bac = run({**report, "failure_study": "cut-bd"})["bac"]
    assert bac["status"] == "established"
    assert bac["value"]["bandwidth_shares"] == {0.9: 11 / 16, 0.99: 11 / 16}


@pytest.mark.timeout(120)
def test_comparison_requires_record_coordinates_and_reading_settings(tmp_path):
    report = _diamond_report()
    rows = _diamond(tmp_path, report)
    records = run_jobs(rows)
    assert (
        netlab.compare(rows, records, report=report)["claims"]["more"]["estimate"]
        == 1.25
    )
    variant = rows[1]
    with pytest.raises(ValueError, match="'11'.*planned row identity and coordinates"):
        netlab.check_row(replace(variant, coordinates={"bd-cap": 11.0}), records["11"])
    with pytest.raises(ValueError, match="published Run"):
        netlab.compare(rows, {**records, "11": _wire(variant.output)}, report=report)

    unplanned = replace(variant, output=tmp_path / "without-report.json", metrics={})
    without_report = run_jobs([unplanned])["11"]
    assert without_report.status == "completed", without_report.issues
    with pytest.raises(ValueError, match="other metric versions"):
        netlab.compare(rows, {**records, "11": without_report}, report=report)
    # A plan asks each record for the readings it declared. Ordinary rows that
    # hold the data are compared, and their claims are post hoc.
    selected = netlab.readings(report)
    with pytest.raises(
        ValueError, match=r"'11' was run for metrics \{\}, the report asks for .*paired"
    ):
        _check_run(without_report, report, selected, formal=True)
    late = netlab.compare(
        [rows[0], unplanned], {**records, "11": without_report}, report=report
    )
    assert late["claims"]["more"]["estimate"] == 1.25
    assert late["claims"]["more"]["post_hoc"] is True
    for flags in ({"residual": True}, {"reference_cost": False}):
        changed_job = replace(
            variant,
            output=tmp_path / "changed-settings.json",
            outputs=StaticSelection(**{**variant.outputs, **flags}),
        )
        changed = run_jobs([changed_job], overwrite=True)["11"]
        assert changed.status == "completed", changed.issues
        with pytest.raises(ValueError, match="'11' was run with other settings"):
            netlab.compare(rows, {**records, "11": changed}, report=report)
        with pytest.raises(
            ValueError, match="'11' was not run with the report's readings"
        ):
            _check_run(changed, report, selected, formal=True)
        # A record that is also not its planned row is named for that first.
        moved = replace(changed_job, coordinates={"bd-cap": 11.0})
        with pytest.raises(ValueError, match="'11'.*planned row identity"):
            netlab.check_row(moved, changed)


TOY_GEOGRAPHY = """\
physical:
  A: {attrs.kind: metro, attrs.radius: 10, attrs.lat: 40, attrs.lon: -80}
  B: {attrs.kind: metro, attrs.radius: 10, attrs.lat: 41, attrs.lon: -81}
  C: {attrs.kind: metro, attrs.radius: 10, attrs.lat: 42, attrs.lon: -82}
  X: {}
  s-ax: {ends: [A, X], length: 100, attrs.kind: segment}
  s-xb: {ends: [X, B], length: 300, attrs.kind: segment}
  s-xc: {ends: [X, C], length: 400, attrs.kind: segment}
  s-bc: {ends: [B, C], length: 500, attrs.kind: segment}
  ab: {ends: [A, B], segments: [s-ax, s-xb]}
  ac: {ends: [A, C], segments: [s-ax, s-xc]}
  bc: {ends: [B, C], segments: [s-bc]}
"""


def _analysis(model):
    return nm.build_model(
        {
            **nm.model_document(model),
            "domains": {"net": {"nodes": "**", "forwarding": FORWARDING}},
            "failures": {
                "one-device": {
                    "nodes": "A/pop[1]/**",
                    "match": {"attrs.edge": True},
                    "any": 1,
                }
            },
            "questions": {
                "most": {"type": "max_scale", "resolution": 0.01, "demands": "**"},
                "placed": {
                    "type": "placement",
                    "demands": "**",
                    "scale": 5,
                    "failures": ["one-device"],
                },
            },
        }
    )


@pytest.mark.timeout(120)
def test_toy_pairs_shared_sizing(tmp_path):
    report = {
        "metrics": ["alpha_star", "bac", "cost_power", "latency_stretch"],
        "axis": "design",
        "baseline": "SingleRouter",
        "placement": "placed",
        "max_scale": "most",
        "failure_study": "one-device",
        "bw_levels": [0.9, 0.99, 0.999],
        "reliable_bw_level": 0.99,
        "shared_through": "sizing",
        "claims": {
            "availability": {
                "variant": "Clos",
                "metric": "bac.bw_at_99_9",
                "normalization": "difference",
            }
        },
        "family": ["availability"],
        "significance": 0.05,
    }
    settings = netlab.readings(report)
    path = tmp_path / "toy.geo.yaml"
    path.write_text(TOY_GEOGRAPHY)
    steps = {
        name: getattr(tg, name)
        for name in (
            "geography",
            "sites",
            "site_links",
            "traffic",
            "sizing",
            "wiring",
            "equipment",
        )
    }
    steps["analysis"] = tg.Step(_analysis, writes=("domains", "failures", "questions"))
    sites, common = tg.run(
        [
            {"geography": {"file": path}},
            {"sites": {"pops": 2, "dc_at": ["A", "B"]}},
            {
                "site_links": {
                    "intra_metro": 1600,
                    "dc_to_pop": 1600,
                    "inter_metro_corridor": 800,
                }
            },
        ],
        steps=steps,
        start=nm.build_model(
            {
                "blueprints": {
                    "toy_clos": {
                        "nodes": {
                            "leaf": {"count": 2, "attrs.edge": True},
                            "spine": {"count": 2, "attrs.edge": False},
                        },
                        "links": {
                            "fabric": {
                                "ends": ["leaf", "spine"],
                                "capacity": 1600,
                                "attrs.kind": "fabric",
                            }
                        },
                    }
                },
                "components": {"Chassis": {"capex": 100, "power": 10, "power_max": 12}},
            }
        ),
    )
    assert len(nm.model_document(sites)["network"]["links"]) == 13

    def size(seed, headroom=1.3):
        return tg.run(
            [
                {
                    "traffic": {
                        "model": "random_hose",
                        "seed": seed,
                        # 1 MW per DC at 600 Gb/s per MW.
                        "dc_power": {"A/dc": 1_000_000, "B/dc": 1_000_000},
                        "rate_per_power": 0.0006,
                    }
                },
                {"sizing": {"headroom": headroom}},
            ],
            steps=steps,
            start=sites,
        )

    def row(seed, design, sized, mid):
        pop = {"SingleRouter": "single_router", "Clos": "toy_clos"}[design]
        model, tail = tg.run(
            [
                {"wiring": {"pop": pop, "at": ["A", "B"]}},
                {"equipment": {"platforms": {"core": "Chassis"}}},
                {"analysis": {}},
            ],
            steps=steps,
            start=sized,
        )
        resolved = nm.resolved_network(model)
        expected = {"SingleRouter": (8, 13), "Clos": (20, 41)}[design]
        assert (len(resolved.leaves), len(resolved.link_rows)) == expected
        name = f"{design}-{seed}"
        return ModelJob(
            name,
            nm.model_document(model),
            tmp_path / f"{name}.json",
            workers=1,
            **settings,
            coordinates={"design": design, "seed": seed},
            build_steps=common + mid + tail,
        )

    rows = [
        row(seed, design, *size_result)
        for seed in (11, 12)
        for size_result in [size(seed)]
        for design in ("SingleRouter", "Clos")
    ]
    records = run_jobs(rows, processes=2)
    for planned in rows:
        record = records[planned.row]
        assert record.status == "completed", record.issues
        assert record.build["steps"] == planned.build_steps
        assert (
            "Prebuilt steps do not record the producer installation"
            in record.reuse_refusal
        )
    result = netlab.compare(rows, dict(reversed(list(records.items()))), report=report)
    assert result["pairs"] == (
        ("SingleRouter-11", "Clos-11"),
        ("SingleRouter-12", "Clos-12"),
    )
    assert result["rows"] == {
        name: netlab.measure(record, report=report) for name, record in records.items()
    }
    for record in result["rows"].values():
        assert record["alpha_star"]["status"] == "established"
        assert record["bac"]["status"] == "established"
        assert set(record["bac"]["value"]["bandwidth_shares"]) == {0.9, 0.99, 0.999}
        assert record["cost_power"]["status"] == "established"
        assert record["latency_stretch"]["status"] == "established"
    inference = result["claims"]["availability"]
    assert (inference["n"], inference["status"], inference["p"]) == (
        2,
        "zero spread",
        None,
    )
    for seed in (11, 12):
        for design, delivered, capex, power in (
            ("SingleRouter", 3200, 600, 60),
            ("Clos", 4800, 200, 20),
        ):
            value = result["rows"][f"{design}-{seed}"]
            # The healthy network carries 3200 Gb/s each way at its limit.
            scale = value["alpha_star"]["value"]
            assert 0 < Fraction(16, 3) - scale < Fraction(1, 100)
            bac = value["bac"]["value"]
            assert bac["healthy"] == 6000
            assert bac["rate_unit"] == "Gb/s"
            assert bac["area"] == pytest.approx(delivered / 6000)
            assert bac["curve"].event_shares == (1.0,)
            assert bac["bandwidth_shares"] == {
                p: Fraction(delivered, 6000) for p in (0.9, 0.99, 0.999)
            }
            cost = value["cost_power"]["value"]
            assert (cost["rate_unit"], cost["reliable_bw_level"]) == ("Gb/s", 0.99)
            assert {key: cost[key] for key in _RATES} == pytest.approx(
                {
                    "cost_per_healthy_delivery": capex / 6000,
                    "power_per_healthy_delivery": power / 6000,
                    "cost_per_reliable_delivery": capex / delivered,
                    "power_per_reliable_delivery": power / delivered,
                }
            )

    planted = replace(
        row(11, "Clos", *size(11, headroom=10)), output=tmp_path / "planted.json"
    )
    changed = run_jobs([planted])[planted.row]
    assert changed.status == "completed", changed.issues
    changed_records = {**records, planted.row: changed}
    with pytest.raises(ValueError, match="'Clos-11'.*its planned row"):
        netlab.compare(
            rows, changed_records, report={**report, "shared_through": "traffic"}
        )
    changed_rows = [planted if job.row == planted.row else job for job in rows]
    with pytest.raises(ValueError, match="SingleRouter-11.*Clos-11.*sizing"):
        netlab.compare(changed_rows, changed_records, report=report)

    original = _wire(planted.output)
    malformed = deepcopy(original)
    malformed["build"]["steps"][0]["output_digest"] = "missing"
    with pytest.raises(ValueError, match="geography.*missing.*not a SHA-256 digest"):
        _record_file(tmp_path / "malformed.json", malformed)

    edited = deepcopy(original)
    model_evidence = edited["provenance"]["model"]
    doc = yaml.safe_load(model_evidence["document"])
    doc["questions"]["placed"]["scale"] = 4
    document = nm.write_model(nm.build_model(doc))
    model_evidence.update(
        document=document, sha256="sha256:" + sha256(document.encode()).hexdigest()
    )
    with pytest.raises(ValueError, match="output_digest does not match the model"):
        _record_file(tmp_path / "edited.json", edited)

    no_boundary = {
        key: value for key, value in report.items() if key != "shared_through"
    }
    with pytest.raises(
        ValueError, match="Generated rows require an explicit shared_through boundary"
    ):
        netlab.compare(rows, records, report=no_boundary)

    # Pipeline timeouts can retain a build record; prebuilt timeouts cannot.
    for built in (False, True):
        late_record = _timed_out(rows[-1].output, built=built)
        incomplete = netlab.compare(
            rows, {**records, "Clos-12": late_record}, report=report
        )
        assert incomplete["pairs"] == result["pairs"]
        assert incomplete["rows"]["SingleRouter-12"]["bac"]["status"] == "established"
        assert all(
            metric == {"status": "not established", "reason": "Solve deadline exceeded"}
            for metric in incomplete["rows"]["Clos-12"].values()
        )
        claim = incomplete["claims"]["availability"]
        assert (claim["status"], claim["n"], claim["p"], claim["estimate"]) == (
            "not established",
            2,
            None,
            None,
        )

    extra_axis = [
        replace(job, coordinates={**job.coordinates, "traffic": job.row != "Clos-11"})
        for job in rows
    ]
    with pytest.raises(ValueError, match="counterpart"):
        netlab.compare(extra_axis, records, report=report)

    baseline = rows[0]
    broken = deepcopy(baseline.build_steps)
    broken[-1]["output_digest"] = "sha256:" + "a" * 64
    refused = run_jobs([replace(baseline, build_steps=broken)], overwrite=True)[
        baseline.row
    ]
    assert refused.status == "refused" and not refused
    assert (
        "record[7]['analysis']: output_digest does not match the model"
        == refused.issues[0]["message"]
    )
    duplicate = run_jobs(
        [replace(baseline, recipe=({"analysis": {}},))], steps=steps, overwrite=True
    )[baseline.row]
    assert duplicate.status == "refused"
    assert "cannot combine a recipe with build_steps" in duplicate.reason


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"metrics": ["unlisted"]}, "Unknown metric 'unlisted'"),
        ({"outputs": ["unlisted"]}, "expected StaticSelection"),
        ({"outputs": {"reference_cost": True}}, "expected StaticSelection"),
        (
            {"outputs": StaticSelection(forwarding=True)},
            "unsupported job outputs: forwarding",
        ),
        ({"metrics": ["alpha_star"]}, "alpha_star.*max_scale"),
        (
            {
                "metrics": ["cost_power"],
                "failure_study": "cut-bd",
                "claims": {},
                "family": [],
            },
            "cost_power.*reliable_bw_level",
        ),
        ({"family": ["more", "more", "stretch"]}, "family.*distinct"),
        ({"family": ["more"]}, "family.*each named claim"),
        ({"bw_levels": [0.99, 0.99]}, "Duplicate BW level"),
        ({"bw_levels": [0]}, r"BW levels.*\(0, 1\]"),
        ({"reliable_bw_level": 1.01}, r"reliable_bw_level.*\(0, 1\]"),
        (
            {
                "metrics": ["latency_stretch"],
                "placement": None,
                "claims": {},
                "family": [],
            },
            "latency_stretch.*placement",
        ),
        (
            {
                "claims": {
                    "stretch": {
                        "variant": 11,
                        "metric": "latency_stretch",
                        "normalization": "ratio",
                    }
                },
                "family": ["stretch"],
            },
            "no selected scalar reading 'latency_stretch'",
        ),
    ],
)
def test_invalid_report(change, error):
    report = _diamond_report()
    assert dict(netlab.readings(report)["outputs"]) == {
        "cost_distribution": True,
        "reference_cost": True,
    }
    with pytest.raises(ValueError, match=error):
        netlab.readings({**report, **change})


def test_a_report_without_a_comparison_only_reads():
    only = {"metrics": ["delivered"], "placement": "healthy"}
    compared = {**only, "axis": "bd-cap", "baseline": 5}
    assert (
        netlab.readings(only)
        == netlab.readings(compared)
        == netlab.readings({**compared, "claims": {}, "family": []})
    )
    for change, error in (
        ({"axis": "bd-cap"}, "axis and its baseline together"),
        ({"baseline": 5}, "axis and its baseline together"),
        ({"claims": {}}, "without an axis and a baseline cannot name claims"),
        ({"family": "per_metric"}, "without an axis and a baseline cannot name family"),
        ({"shared_through": "sizing"}, "cannot name shared_through"),
        ({"claims": {}, "family": []}, "cannot name claims, family"),
    ):
        with pytest.raises(ValueError, match=error):
            netlab.readings({**only, **change})
    claim = {"more": {"variant": 11, "metric": "delivered", "normalization": "ratio"}}
    with pytest.raises(ValueError, match="family.*each named claim"):
        netlab.readings({**compared, "claims": claim})


@pytest.mark.parametrize("margin", [0, -0.05, float("nan"), float("inf")])
def test_equivalence_margin_must_be_named_and_positive(margin):
    report = _diamond_report()
    claim = report["claims"]["more"]
    claim["equivalence_margin"] = 0.05
    assert netlab.readings(report)["metrics"]["paired"] == "3"
    claim["equivalence_margin"] = margin
    with pytest.raises(ValueError, match="more.*positive finite equivalence margin"):
        netlab.readings(report)


def _one_link_document(capacity):
    return {
        "units": {"resolution": 0.5},
        "network": {
            "nodes": {"A": {}, "B": {}},
            "links": {"ab": {"ends": ["A", "B"], "capacity": capacity}},
        },
        "domains": {"net": {"nodes": "**", "forwarding": FORWARDING}},
        "demands": {"d": {"source": "A", "destination": "B", "rate": 100}},
        "questions": {"placed": {"type": "placement", "demands": "d"}},
    }


def _scaled_link(capacity):
    """One link A-B and a demand of 10, placed and scaled."""
    document = _one_link_document(capacity)
    document["units"]["resolution"] = 1
    document["demands"]["d"]["rate"] = 10
    document["questions"]["most"] = {
        "type": "max_scale",
        "resolution": 0.01,
        "demands": "d",
    }
    return document


def test_measure_reads_one_row(tmp_path):
    # Capacity 5 carries 5 of the demand's 10 Gb/s, and the whole demand fits
    # at scale 5/10. Capacity 10 carries all 10, at scale 1.
    report = {
        "metrics": ["delivered", "alpha_star"],
        "placement": "placed",
        "max_scale": "most",
    }
    jobs = [
        ModelJob(
            str(capacity),
            _scaled_link(capacity),
            tmp_path / f"{capacity}.json",
            workers=1,
            **netlab.readings(report),
        )
        for capacity in (5, 10)
    ]
    records = run_jobs(jobs)
    for name, delivered, scale in (("5", 5, Fraction(1, 2)), ("10", 10, 1)):
        assert netlab.measure(records[name], report=report) == {
            "delivered": {
                "status": "established",
                "value": {"amount": delivered, "rate_unit": "Gb/s"},
            },
            "alpha_star": {"status": "established", "value": scale},
        }
    record = records["5"]
    subset = {"metrics": ["delivered"], "placement": "placed"}
    expected_delivery = {
        "delivered": {
            "status": "established",
            "value": {"amount": Fraction(5), "rate_unit": "Gb/s"},
        }
    }
    assert netlab.measure(record, report=subset) == expected_delivery
    # The result follows the report's order of metrics.
    for metrics in (["delivered", "alpha_star"], ["alpha_star", "delivered"]):
        values = netlab.measure(record, report={**report, "metrics": metrics})
        assert list(values) == metrics
    assert netlab.measure(read_run(jobs[0].output), report=report) == netlab.measure(
        record, report=report
    )
    with pytest.raises(ValueError, match="comparison needs the report's axis and"):
        netlab.compare(jobs, records, report=report)

    late = _timed_out(jobs[0].output)
    assert netlab.measure(late, report=report) == dict.fromkeys(
        report["metrics"],
        {"status": "not established", "reason": "Solve deadline exceeded"},
    )
    claimed = {
        **report,
        "axis": "capacity",
        "baseline": 5,
        "claims": {
            "more": {"variant": 10, "metric": "delivered", "normalization": "ratio"}
        },
        "family": ["more"],
        "significance": 0.05,
    }
    extra = replace(
        jobs[0],
        outputs=StaticSelection(edge_flows=True),
        metrics={**netlab.readings(claimed)["metrics"], "alpha_star": "9"},
    )
    extra_record = run_jobs([extra], overwrite=True)["5"]
    assert netlab.measure(extra_record, report=subset) == expected_delivery
    assert (
        netlab.measure(record, report=claimed)["delivered"]
        == expected_delivery["delivered"]
    )
    live = netlab.run(nm.build_model(_scaled_link(5)), names=("placed",), workers=1)
    assert netlab.measure(live, report=subset) == expected_delivery
    with pytest.raises(ValueError, match="published Run"):
        netlab.check_row(jobs[0], live)
    for result, other, error in (
        ({}, {**report, "metrics": ["unlisted"]}, "Unknown metric 'unlisted'"),
        (record, {"metrics": ["alpha_star"]}, "alpha_star.*max_scale"),
        ({}, report, "published Run"),
        ([record], report, "published Run"),
        (
            record,
            {**report, "outputs": StaticSelection(edge_flows=True)},
            "Record '5' was not run with the report's readings: it has no "
            "outputs edge_flows.*Run the row again with the options from readings",
        ),
    ):
        with pytest.raises(ValueError, match=error):
            netlab.measure(result, report=other)
    # A metric or a version that the run did not name is read and marked.
    values = netlab.measure(record, report=report)
    assert netlab.measure(extra_record, report=report) == {
        **values,
        "alpha_star": {**values["alpha_star"], "post_hoc": True},
    }
    # Path costs exist only on request. The other metrics stay readable.
    wider = {**report, "metrics": [*report["metrics"], "latency_stretch"]}
    late = netlab.measure(record, report=wider)
    assert {metric: late[metric] for metric in values} == values
    assert late["latency_stretch"]["status"] == "not established"
    assert "cost_distribution, reference_cost" in late["latency_stretch"]["reason"]
    assert "readings(report)" in late["latency_stretch"]["reason"]


def test_an_ordinary_record_gives_every_metric_its_answers_hold(tmp_path):
    report = {
        "metrics": ["delivered", "alpha_star", "bac", "cost_power"],
        "placement": "placed",
        "max_scale": "most",
        "failure_study": "mix",
        "bw_levels": [0.5],
        "reliable_bw_level": 0.99,
    }
    document = _priced_parallel_paths(30)
    document["questions"]["most"] = {
        "type": "max_scale",
        "resolution": 0.01,
        "demands": "d",
    }
    declared = ModelJob(
        "declared", document, tmp_path / "a.json", workers=1, **netlab.readings(report)
    )
    ordinary = ModelJob("ordinary", document, tmp_path / "b.json", workers=1)
    records = run_jobs([declared, ordinary])
    expected = netlab.measure(records["declared"], report=report)
    assert all(value["status"] == "established" for value in expected.values())
    late = netlab.measure(read_run(ordinary.output), report=report)
    assert late == {name: {**v, "post_hoc": True} for name, v in expected.items()}
    live = netlab.run(nm.build_model(document), workers=1)
    assert netlab.measure(live, report=report) == expected


def test_metrics_chosen_after_the_run_compare_without_claims(tmp_path):
    report = {
        "metrics": ["delivered"],
        "placement": "placed",
        "axis": "capacity",
        "baseline": 5,
    }
    jobs = [
        ModelJob(
            str(capacity),
            _scaled_link(capacity),
            tmp_path / f"{capacity}.json",
            coordinates={"capacity": capacity},
            workers=1,
        )
        for capacity in (5, 10)
    ]
    records = run_jobs(jobs)
    result = netlab.compare(jobs, records, report=report)
    assert result["claims"] == {}
    assert result["rows"] == {
        name: {
            "delivered": {
                "status": "established",
                "value": {"amount": int(name), "rate_unit": "Gb/s"},
                "post_hoc": True,
            }
        }
        for name in ("5", "10")
    }
    claimed = {
        **report,
        "claims": {
            "more": {"variant": 10, "metric": "delivered", "normalization": "ratio"}
        },
        "family": ["more"],
        "significance": 0.05,
    }
    late = netlab.compare(jobs, records, report=claimed)["claims"]["more"]
    assert (late["estimate"], late["post_hoc"]) == (2, True)
    # The records still have to be the planned rows.
    with pytest.raises(ValueError, match="another model than its planned row"):
        netlab.compare(
            [replace(jobs[0], model=_scaled_link(6)), jobs[1]], records, report=report
        )


def test_one_damaged_field_stays_in_its_metric(tmp_path):
    report = {
        "metrics": ["delivered", "alpha_star", "bac", "cost_power", "latency_stretch"],
        "placement": "placed",
        "max_scale": "most",
        "failure_study": "mix",
        "bw_levels": [0.5],
        "reliable_bw_level": 0.99,
    }
    document = _priced_parallel_paths(30)
    document["questions"]["most"] = {
        "type": "max_scale",
        "resolution": 0.01,
        "demands": "d",
    }
    job = ModelJob(
        "row", document, tmp_path / "row.json", workers=1, **netlab.readings(report)
    )
    record = run_jobs([job])["row"]
    values = netlab.measure(record, report=report)
    assert list(values) == report["metrics"]
    assert all(value["status"] == "established" for value in values.values())

    def totals(record):
        return record["provenance"]["equipment_totals"]

    def price(field, value):
        return (
            f"provenance.equipment_totals.{field} is not an exact nonnegative "
            f"number: {value!r}"
        )

    # Without the worker's totals, the prices come from the recorded model.
    wire = _wire(job.output)
    missing = deepcopy(wire)
    del missing["provenance"]["equipment_totals"]
    assert netlab.measure(_seal_record(missing), report=report) == values

    # An invalid stated price breaks the envelope even after recomputing its seal.
    whole = "provenance.equipment_totals must give capex and power"
    for damage, detail in (
        (lambda r: totals(r).pop("capex"), whole),
        (lambda r: totals(r).update(capex=None), price("capex", None)),
        (lambda r: totals(r).update(capex="unknown"), price("capex", "unknown")),
        (lambda r: totals(r).update(capex=True), price("capex", True)),
        (lambda r: totals(r).update(power=False), price("power", False)),
        (lambda r: totals(r).update(power="1/0"), price("power", "1/0")),
    ):
        damaged = deepcopy(wire)
        damage(damaged)
        damaged["content_sha256"] = fingerprint(
            {k: v for k, v in damaged.items() if k != "content_sha256"}
        )
        with pytest.raises(ValueError, match=re.escape(detail)):
            _record_file(tmp_path / "damaged.json", damaged)
    for damage in (
        lambda drained: drained.pop("soft"),
        lambda drained: drained.update(soft=None),
        lambda drained: drained["soft"].pop("nodes"),
        lambda drained: drained["soft"].update(edges={}),
        lambda drained: drained["hard"].update(nodes=["A"]),
    ):
        damaged = deepcopy(wire)
        damage(answer_of(damaged, "placed")["result"]["studies"][0]["drained"])
        with pytest.raises(ValueError, match="Record 'row': Question 'placed':"):
            _record_file(tmp_path / "damaged.json", damaged)


def _named(record, name):
    return next(q for q in record["questions"] if q["name"] == name)


def _reference(record, name):
    """The least healthy path cost of each placement row the question kept."""
    return _named(record, name)["observation"]["reference_cost"]


def test_a_record_the_check_refuses_is_an_error_naming_it(tmp_path):
    # The record check of netlab.metrics.model runs before any reading. A
    # question the runner refused or could not answer passes it and has no
    # reading; a changed record fails it.
    report = {
        "metrics": ["delivered", "alpha_star"],
        "placement": "placed",
        "max_scale": "most",
    }
    # A max_scale question without demands is refused, and a placement scaled
    # by it is not answered.
    unanswered = _scaled_link(5)
    unanswered["questions"]["most"] = {"type": "max_scale", "resolution": 0.01}
    unanswered["questions"]["placed"]["scale"] = "most"
    jobs = [
        ModelJob(
            name,
            document,
            tmp_path / f"{name}.json",
            workers=1,
            **netlab.readings(report),
        )
        for name, document in (("5", _scaled_link(5)), ("unanswered", unanswered))
    ]
    records = run_jobs(jobs)
    partial = records["unanswered"]
    assert partial.status == "completed"
    assert {q: partial[q].status for q in partial} == {
        "placed": "not_answered",
        "most": "refused",
    }
    assert partial["placed"].missing_inputs == ("most",)
    assert partial["most"].issues[0]["rule"] == "presence"
    assert "most" in partial["placed"].reason
    assert "must state demands" in partial["most"].reason
    assert netlab.measure(partial, report=report) == {
        "delivered": {"status": "not established", "reason": partial["placed"].reason},
        "alpha_star": {"status": "not established", "reason": partial["most"].reason},
    }
    with pytest.raises(
        ValueError, match="Question '/most' is not a placement question"
    ):
        netlab.measure(partial, report={**report, "placement": "/most"})

    wire = _wire(jobs[0].output)
    digest = deepcopy(wire)
    _named(digest, "placed")["expected"]["answer_sha256"] = "0" * 64
    unbalanced = deepcopy(wire)
    placed = answer_of(unbalanced, "placed")
    assert measured_column(placed, "demand.delivered_units", 0) == [5]
    measured_column(placed, "demand.lost_capacity_units", 0)[0] = 1
    unreadable = deepcopy(wire)
    del _named(unreadable, "most")["observation"]["kind"]
    unlisted = {
        key: value for key, value in wire.items() if key != "requested_questions"
    }
    for changed, reason in (
        (digest, "Question 'placed': .*answer_sha256"),
        (unbalanced, "Question 'placed': .*offered_units must be the sum"),
        (unreadable, "Question 'most': observation.kind"),
        (unlisted, "requested_questions"),
        (
            {key: value for key, value in wire.items() if key != "status"},
            "status is missing or invalid",
        ),
        ({**wire, "status": None}, "status is missing or invalid"),
        ({**wire, "status": "Completed"}, "status is missing or invalid"),
        (
            {**wire, "schema": "netlab-run/0"},
            "expected a netlab-run/10 record",
        ),
        ({**wire, "settings": None}, "settings"),
        ({**wire, "provenance": None}, "provenance"),
    ):
        with pytest.raises(ValueError, match=f"Record '5': {reason}"):
            _record_file(tmp_path / "rejected.json", changed)


def test_refused_question_rejects_an_impossible_named_study(tmp_path, monkeypatch):
    model = _scaled_link(0.9)
    model["failures"] = {"cut": {"links": "ab", "any": 1}}
    model["questions"]["healthy"] = dict(model["questions"]["placed"])
    model["questions"]["placed"]["failures"] = "cut"
    report = {"metrics": ["delivered"], "placement": "/placed"}
    job = ModelJob(
        "refused",
        model,
        tmp_path / "refused.json",
        names=("placed", "healthy"),
        workers=1,
        **netlab.readings(report),
    )
    run_jobs([job])
    record = read_run(job.output)
    assert record["placed"].status == record["healthy"].status == "refused"
    reason = record["placed"].reason
    assert "below one unit of the quantum" in reason

    def ask_again(*args, **kwargs):
        pytest.fail("Reading a refusal should not build the request again")

    monkeypatch.setattr(nm, "ask", ask_again)
    unavailable = {"delivered": {"status": "not established", "reason": reason}}
    assert netlab.measure(record, report=report) == unavailable
    assert (
        netlab.measure(record, report={**report, "failure_study": "cut"}) == unavailable
    )
    with pytest.raises(ValueError, match="Question 'placed' has no study 'typo'"):
        netlab.measure(record, report={**report, "failure_study": "typo"})
    with pytest.raises(ValueError, match="Question 'healthy' has no study 'cut'"):
        netlab.measure(
            record, report={**report, "placement": "healthy", "failure_study": "cut"}
        )


def test_compare_checks_each_record_once_before_reading_any(tmp_path, monkeypatch):
    report = {
        "metrics": ["delivered", "alpha_star"],
        "placement": "placed",
        "max_scale": "most",
        "axis": "capacity",
        "baseline": 5,
        "claims": {
            "more": {"variant": 10, "metric": "delivered", "normalization": "ratio"}
        },
        "family": ["more"],
        "significance": 0.05,
    }
    jobs = [
        ModelJob(
            str(capacity),
            _scaled_link(capacity),
            tmp_path / f"{capacity}.json",
            coordinates={"capacity": capacity},
            workers=1,
            **netlab.readings(report),
        )
        for capacity in (5, 10)
    ]
    records = run_jobs(jobs)
    supplied = dict(records)
    events = []
    check, measurement = netlab.study.check_row, netlab.study._measurement

    def checked(job, record):
        events.append(("check", record.row))
        check(job, record)
        if record.row == "10":
            supplied["10"] = records["5"]

    def measured(record, *args):
        events.append(("read", record.row))
        return measurement(record, *args)

    def decode_again(*args, **kwargs):
        pytest.fail("A study must use already validated answers")

    monkeypatch.setattr(netlab.study, "check_row", checked)
    monkeypatch.setattr(netlab.study, "_measurement", measured)
    monkeypatch.setattr(nm, "build_answers", decode_again)
    result = netlab.compare(jobs, supplied, report=report)
    assert result["claims"]["more"]["estimate"] == 2
    assert events == [
        ("check", "5"),
        ("check", "10"),
        *[("read", row) for row in ("5", "10") for _ in report["metrics"]],
    ]
    with pytest.raises(ValueError, match="'10'.*planned row identity"):
        netlab.compare(jobs, supplied, report=report)
    events.clear()
    netlab.measure(records["10"], report=report)
    assert events == [("read", "10"), ("read", "10")]

    # A valid run for a different model stops comparison before any reading.
    events.clear()
    with pytest.raises(ValueError, match="Record '10' was run on another model"):
        netlab.compare(
            [jobs[0], replace(jobs[1], model=jobs[0].model)], records, report=report
        )
    assert events == [("check", "5"), ("check", "10")]


def test_alpha_star_is_only_a_lower_bound_where_the_search_stops_at_up_to(tmp_path):
    # The variant's grid ends at 1/2, below the scale that fits.
    doc = _one_link_document(5)
    modes = [
        (),
        ("l1",),
        ("l2",),
        ("l3",),
        ("l4",),
        ("l5",),
        ("l1", "l2"),
        ("l2", "l3"),
        ("l3", "l4"),
        ("l4", "l5"),
    ]
    doc["units"]["resolution"] = 1
    doc["network"]["links"] = {
        f"l{i}": {"ends": ["A", "B"], "capacity": cap}
        for i, cap in enumerate((5, 10, 20, 40, 25), 1)
    }
    doc["failures"] = {
        "ten": {
            "modes": [
                {"weight": 1, "failures": [{"links": link} for link in mode]}
                for mode in modes
            ]
        }
    }
    doc["questions"]["placed"]["failures"] = ["ten"]
    doc["questions"]["most"] = {"type": "max_scale", "resolution": 0.01, "demands": "d"}
    report = {
        "metrics": ["alpha_star"],
        "max_scale": "most",
        "axis": "choice",
        "baseline": "base",
        "claims": {
            "scale": {"variant": "v", "metric": "alpha_star", "normalization": "ratio"}
        },
        "family": ["scale"],
        "significance": 0.05,
    }
    capped = deepcopy(doc)
    capped["questions"]["most"]["up_to"] = 0.5
    rows = [
        ModelJob(
            name,
            document,
            tmp_path / f"{name}.json",
            coordinates={"choice": name},
            names=("most",),
            workers=1,
            **netlab.readings(report),
        )
        for name, document in (("base", doc), ("v", capped))
    ]
    records = run_jobs(rows)
    result = netlab.compare(rows, records, report=report)
    assert result["rows"]["base"]["alpha_star"] == {"status": "established", "value": 1}
    case = records["v"]["most"].cases[0]
    assert (case.stop_reason, case.scale) == ("up_to", Fraction(1, 2))
    assert scale_worst_case(records["v"], "/most").scale == Fraction(1, 2)
    assert result["rows"]["v"]["alpha_star"] == {
        "status": "not established",
        "reason": "Question 'most' scale search stopped at up_to; 1/2 is only a lower bound",
    }
    claim = result["claims"]["scale"]
    assert (claim["status"], claim["n"], claim["estimate"], claim["p"]) == (
        "not established",
        1,
        None,
        None,
    )


def test_alpha_star_is_not_established_where_every_scale_fits(tmp_path):
    # With a zero rate every multiple fits: without up_to, NetLab-Model refuses it.
    doc = _one_link_document(5)
    doc["demands"]["d"]["rate"] = 0
    doc["questions"]["most"] = {"type": "max_scale", "resolution": 0.01, "demands": "d"}
    report = {"metrics": ["alpha_star"], "max_scale": "most"}
    job = ModelJob(
        "base",
        doc,
        tmp_path / "base.json",
        names=("most",),
        workers=1,
        **netlab.readings(report),
    )
    record = run_jobs([job])["base"]
    (refusal,) = record["most"].issues
    assert refusal["message"].endswith(
        "so there is no largest scale; write up_to to bound it"
    )
    assert netlab.measure(record, report=report)["alpha_star"] == {
        "status": "not established",
        "reason": record["most"].reason,
    }


def test_healthy_alpha_star_and_worst_scale_are_distinct(tmp_path):
    model = _one_link_document(100)
    model["network"]["links"]["spare"] = deepcopy(model["network"]["links"]["ab"])
    model["demands"]["d"]["rate"] = 80
    model["failures"] = {"one": {"links": "**", "any": 1}}
    model["questions"]["most"] = {
        "type": "max_scale",
        "demands": "d",
        "resolution": 0.25,
        "failures": "one",
    }
    report = {"metrics": ["alpha_star"], "max_scale": "/most", "max_scale_study": "one"}
    job = ModelJob(
        "scale",
        model,
        tmp_path / "scale.json",
        names="/most",
        workers=1,
        **netlab.readings(report),
    )
    record = run_jobs([job])[job.row]
    assert netlab.measure(record, report=report)["alpha_star"] == {
        "status": "established",
        "value": Fraction(5, 2),
    }
    worst = scale_worst_case(record, "/most")
    assert (worst.scale, worst.stop_reason, worst.case) == (
        Fraction(5, 4),
        "resolution",
        1,
    )
    assert worst.causes == [
        {"failure": "one", "effect": "down", "element": {"link": "ab"}}
    ]
    worst.causes[0]["element"]["link"] = "spare"
    worst.state.append(["changed", "nodes", "A"])
    again = scale_worst_case(record, "most")
    assert again.state == [] and again.causes[0]["element"] == {"link": "ab"}


def test_membership_binds_targets_even_when_their_dependency_order_agrees(tmp_path):
    model = _scaled_link(5)
    model["questions"]["placed"]["scale"] = "most"
    job = ModelJob(
        "scaled", model, tmp_path / "scaled.json", names="/placed", workers=1
    )
    record = run_jobs([job])[job.row]
    assert tuple(record) == ("most", "placed")
    netlab.check_row(job, record)
    netlab.check_row(replace(job, names="**/placed"), record)
    for selection in ((), ("most", "placed")):
        with pytest.raises(ValueError, match="another question selection"):
            netlab.check_row(replace(job, names=selection), record)
    with pytest.raises(ValueError, match="other settings than its planned row"):
        netlab.check_row(replace(job, workers=2), record)
    with pytest.raises(ValueError, match="other settings than its planned row"):
        netlab.check_row(replace(job, timeout=1), record)
    with pytest.raises(ValueError, match="expected StaticSelection"):
        netlab.check_row(replace(job, outputs={"cost_distribution": True}), record)


def test_plain_membership_binds_the_original_model_path_and_bytes(tmp_path):
    source = tmp_path / "model.yaml"
    source.write_text(yaml.safe_dump(_scaled_link(5)))
    job = ModelJob("file", source, tmp_path / "run.json", workers=1)
    record = run_jobs([job])[job.row]
    netlab.check_row(job, record)
    copied = tmp_path / "copied.yaml"
    copied.write_bytes(source.read_bytes())
    with pytest.raises(ValueError, match="input files do not match"):
        netlab.check_row(replace(job, model=copied), record)
    source.write_bytes(copied.read_bytes() + b"# same effective model\n")
    reopened = read_run(job.output)
    assert reopened["placed"].cases[0].delivered["d"].amount == 5
    with pytest.raises(ValueError, match="input files do not match"):
        netlab.check_row(job, reopened)


def test_timed_membership_binds_typed_capture_settings(tmp_path):
    from netlab import TimeSelection

    model = Path(__file__).parent / "data/models/timed_outage.yaml"
    options = TimeSelection(delivery=True, tables_at=(Fraction(5, 2),))
    job = ModelJob(
        "timed", model, tmp_path / "timed.json", workers=1, time_outputs=options
    )
    record = run_jobs([job])[job.row]
    reopened = read_run(job.output)
    for run in (record, reopened):
        netlab.check_row(job, run)
        (study,) = run["timed"].time_studies
        assert study.worst_loss.amount == Fraction(4)
        assert study.worst_loss.unit == ("Gb/s", "s")
        assert study.runs[0].stable_from.amount == Fraction(3)
        assert study.runs[0].stable_from.unit == "s"
        changed = replace(
            job, time_outputs=TimeSelection(delivery=True, tables_at=(2,))
        )
        with pytest.raises(ValueError, match="other settings than its planned row"):
            netlab.check_row(changed, run)


@pytest.mark.timeout(120)
def test_claims_use_full_pair_grid_and_named_holm_family(tmp_path):
    signal = {"variant": 1, "metric": "delivered", "normalization": "ratio"}
    report = {
        "metrics": ["delivered", "latency_stretch"],
        "placement": "placed",
        "axis": "choice",
        "baseline": True,
        "claims": {
            "difference": signal,
            "par": {**signal, "equivalence_margin": 0.05},
            "narrow": {**signal, "equivalence_margin": 0.04},
            "stretch": {**signal, "metric": "latency_stretch.healthy_p99"},
        },
        "family": ["difference", "par", "narrow", "stretch"],
        "significance": 0.05,
    }
    settings = netlab.readings(report)
    rows = [
        ModelJob(
            name,
            _one_link_document(cap),
            tmp_path / f"{name}.json",
            coordinates={"choice": choice, "batch": None, "replica": seed},
            workers=1,
            **settings,
        )
        for seed in range(1, 6)
        for choice, name, cap in [
            (True, f"b{seed}", 50),
            (1, f"v{seed}", 50 + seed / 2),
        ]
    ]
    records = run_jobs(rows, processes=2, report=report)
    result = netlab.compare(records.study, records)
    assert result["pairs"] == tuple((f"b{i}", f"v{i}") for i in range(1, 6))
    assert result["rows"]["v1"]["delivered"]["value"]["amount"] == Fraction(101, 2)
    comparison = result["claims"]
    diff = comparison["difference"]
    assert (diff["n"], diff["estimate"], diff["t_stat"], diff["p"]) == pytest.approx(
        (5, 1.03, 4.242640687, 0.01323559956)
    )
    assert diff["p_adj"] == pytest.approx(4 * diff["p"])
    assert diff["conclusion"] == "no difference shown"
    assert comparison["stretch"]["p_adj"] is None

    by_metric = netlab.compare(
        rows, records, report={**report, "family": "per_metric"}
    )["claims"]
    # Another family than the declared one gives estimates, not a test.
    assert by_metric["difference"]["estimate"] == diff["estimate"]
    assert (by_metric["difference"]["p"], by_metric["difference"]["p_adj"]) == (
        None,
        None,
    )
    assert by_metric["difference"]["conclusion"] == "descriptive"
    assert by_metric["difference"]["post_hoc"] and "post_hoc" not in diff
    assert comparison["par"]["p"] < 0.05 < comparison["narrow"]["p"]
    assert comparison["narrow"]["p"] == pytest.approx(0.11509982054)

    # A row that did not complete leaves its pair without a reading.
    variant = next(job for job in rows if job.row == "v2")
    late = _timed_out(variant.output)
    missing = netlab.compare(rows, {**records, "v2": late}, report=report)["claims"][
        "difference"
    ]
    assert missing["n"] == 5 and missing["p"] is None
    assert "b2" in missing["unusable_seeds"]
    assert "row 'v2'" in missing["unusable_seeds"]
    assert "'replica': 2" in missing["unusable_seeds"]
    assert "row 'v2'" in missing["reason"]
    damaged = _wire(variant.output)
    del cases_of(damaged, "placed")[0]["readings"]["demand.delivered_units"]
    with pytest.raises(
        ValueError,
        match=r"Record 'v2': Question 'placed': answers .*/readings/demand\.delivered_units",
    ):
        _record_file(tmp_path / "damaged.json", damaged)
    with pytest.raises(ValueError, match="missing.*v2"):
        netlab.compare(
            rows, {k: v for k, v in records.items() if k != "v2"}, report=report
        )
    with pytest.raises(ValueError, match="v2.*identity"):
        netlab.compare(rows, {**records, "v2": records["b2"]}, report=report)
    with pytest.raises(ValueError, match="Duplicate coordinate point"):
        netlab.compare(
            [*rows, replace(rows[1], row="duplicate")], records, report=report
        )


@pytest.mark.timeout(120)
@pytest.mark.parametrize(
    ("example", "printed"), [(0, "2.0"), (1, "5 1/2"), (2, "10 20")]
)
def test_study_documentation_example(tmp_path, example, printed):
    root = Path(__file__).resolve().parents[1]
    examples = (root / "docs/studies.md").read_text().split("```python\n")[1:]
    assert len(examples) == 3
    script = tmp_path / "study_example.py"
    script.write_text(examples[example].split("```", 1)[0], encoding="utf-8")
    temp = tmp_path / "temp"
    temp.mkdir()
    temp_link = tmp_path / "temp-link"
    temp_link.symlink_to(temp, target_is_directory=True)
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            "import runpy, sys; sys.path.insert(0, sys.argv[1]); runpy.run_path(sys.argv[2], run_name='__main__')",
            str(root),
            str(script),
        ],
        cwd=root,
        env={**os.environ, "TMPDIR": str(temp_link)},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == printed


def test_delivery_claim_rejects_mixed_rate_units(tmp_path):
    report = _diamond_report()
    rows = _diamond(tmp_path, report)
    gbps, mbps = _one_link_document(60), _one_link_document(60_000)
    mbps["units"] = {"rate": "Mb/s", "resolution": 512}
    mbps["demands"]["d"]["rate"] = 100_000
    rows = [
        replace(row, model=doc, names=("placed",))
        for row, doc in zip(rows, (gbps, mbps), strict=True)
    ]
    report["placement"] = "placed"
    records = run_jobs(rows)
    assert {r["placed"].rate_unit for r in records.values()} == {
        "Gb/s",
        "Mb/s",
    }
    with pytest.raises(
        ValueError,
        match="Claim 'more' compares rows in different rate units: "
        "Gb/s in row '5', Mb/s in row '11'",
    ):
        netlab.compare(rows, records, report=report)
    control = [rows[0], replace(rows[1], model=gbps)]
    assert (
        netlab.compare(control, run_jobs(control, overwrite=True), report=report)[
            "claims"
        ]["more"]["estimate"]
        == 1
    )


def _priced_parallel_paths(middle, weights=(2, 1, 1), *, mask_last=False):
    doc = _one_link_document(20)
    doc["network"]["nodes"]["A"]["hardware"] = {"component": "router"}
    doc["components"] = {"router": {"capex": 1000, "power": 200, "power_max": 200}}
    doc["network"]["links"].update(
        {
            "mid": {"ends": ["A", "B"], "capacity": middle},
            "last": {"ends": ["A", "B"], "capacity": 50},
        }
    )
    doc["questions"]["placed"]["failures"] = ["mix"]
    worst = ("ab", "mid", "last") if mask_last else ("ab", "mid")
    doc["failures"] = {
        "mix": {
            "modes": [
                {"weight": weight, "failures": [{"links": link} for link in failures]}
                for weight, failures in zip(weights, ((), ("ab",), worst), strict=True)
            ]
        }
    }
    return doc


def test_report_named_levels_use_distinct_draw_ranks(tmp_path, monkeypatch):
    report = {
        "metrics": ["bac", "cost_power"],
        "axis": "choice",
        "baseline": "base",
        "placement": "placed",
        "failure_study": "mix",
        "bw_levels": [0.5, 0.75, 0.99],
        "reliable_bw_level": 0.99,
        "claims": {
            "middle": {
                "variant": "variant",
                "metric": "bac.bw_at_75",
                "normalization": "difference",
            },
            "tail": {
                "variant": "variant",
                "metric": "bac.bw_at_99",
                "normalization": "difference",
            },
        },
        "family": ["middle", "tail"],
        "significance": 0.05,
    }

    rows = [
        ModelJob(
            name,
            _priced_parallel_paths(mid),
            tmp_path / f"{name}.json",
            coordinates={"choice": name},
            workers=1,
            **netlab.readings(report),
        )
        for name, mid in (("base", 30), ("variant", 35))
    ]
    records = run_jobs(rows)
    for record in records.values():
        assert record.status == "completed", record.issues
    # Each call prepares the report's levels once, for every row it reads.
    prepared = []
    levels = netlab.study._levels
    monkeypatch.setattr(
        netlab.study, "_levels", lambda values: prepared.append(1) or levels(values)
    )
    out = netlab.compare(rows, records, report=report)
    assert len(prepared) == 1
    assert out["rows"]["base"] == netlab.measure(records["base"], report=report)
    assert len(prepared) == 2
    base = out["rows"]["base"]
    bac = base["bac"]["value"]
    # The reference is 100; the four weighted draws deliver 100, 100, 80 and 50.
    assert bac["area"] == pytest.approx((1 + 1 + 0.8 + 0.5) / 4)
    assert bac["bandwidth_shares"] == {
        0.5: 1,
        0.75: Fraction(4, 5),
        0.99: Fraction(1, 2),
    }
    assert bac["curve"].event_shares == (1, 0.75, 0.5)
    assert base["cost_power"]["value"] == {
        "cost_per_healthy_delivery": 10,
        "power_per_healthy_delivery": 2,
        "cost_per_reliable_delivery": 20,
        "power_per_reliable_delivery": 4,
        "rate_unit": "Gb/s",
        "reliable_bw_level": 0.99,
    }
    assert out["rows"]["variant"]["bac"]["value"]["bandwidth_shares"] == {
        0.5: 1,
        0.75: Fraction(17, 20),
        0.99: Fraction(1, 2),
    }
    assert out["claims"]["middle"]["estimate"] == pytest.approx(0.05)
    assert out["claims"]["tail"]["estimate"] == 0


def test_bandwidth_claim_uses_exact_ranked_shares_before_rounding(tmp_path):
    count = 2**28
    expected = (Fraction(count, 2 * count + 1), Fraction(count + 1, 2 * count + 3))
    assert float(expected[0]) == float(expected[1])
    report = {
        "metrics": ["bac"],
        "placement": "placed",
        "failure_study": "cut",
        "bw_levels": [1],
        "axis": "offer",
        "baseline": expected[0].denominator,
        "claims": {
            "share": {
                "variant": expected[1].denominator,
                "metric": "bac.bw_at_100",
                "normalization": "difference",
            },
        },
        "family": ["share"],
        "significance": 0.05,
    }
    jobs = []
    for share in expected:
        remaining, offer = share.numerator, share.denominator
        model = _scaled_link(remaining)
        model["network"]["links"]["cut-me"] = {
            "ends": ["A", "B"],
            "capacity": offer - remaining,
        }
        model["demands"]["d"]["rate"] = offer
        model["failures"] = {"cut": {"links": "cut-me", "any": 1}}
        model["questions"]["placed"]["failures"] = "cut"
        jobs.append(
            ModelJob(
                str(offer),
                model,
                tmp_path / f"{offer}.json",
                names=("placed",),
                coordinates={"offer": offer},
                workers=1,
                **netlab.readings(report),
            )
        )
    batch = run_jobs(jobs)
    result = netlab.compare(jobs, batch, report=report)
    for job, share in zip(jobs, expected, strict=True):
        value = result["rows"][job.row]["bac"]["value"]
        assert value["bandwidth_shares"] == {1: share}
        assert value["curve"].thresholds == (float(share),)
    effect = Fraction(1, (2 * count + 1) * (2 * count + 3))
    assert result["claims"]["share"]["exact_estimate"] == effect
    assert result["claims"]["share"]["estimate"] == float(effect) > 0
    assert result["claims"]["share"]["effect_unit"] is None


def test_study_bac_reports_only_sampled_draw_counts(tmp_path):
    model = _priced_parallel_paths(30, weights=(997, 2, 1))
    model["questions"]["sampled"] = {
        **model["questions"]["placed"],
        "iterations": 4,
        "seed": 6,
    }
    report = {
        "metrics": ["bac"],
        "placement": "placed",
        "failure_study": "mix",
        "bw_levels": [1],
    }
    job = ModelJob(
        "both", model, tmp_path / "both.json", workers=1, **netlab.readings(report)
    )
    saved = run_jobs([job])[job.row]
    for question, draws, ranked_count in (("placed", None, 1000), ("sampled", 4, 4)):
        measured = netlab.measure(saved, report={**report, "placement": question})
        value = measured["bac"]["value"]
        assert value["draws"] == draws
        assert value["curve"].draw_count == ranked_count
        bandwidth = placement_bandwidth(saved, question, study="mix", probabilities=())
        assert bandwidth is not None and bandwidth.draws == draws


def test_reliable_cost_uses_the_report_level(tmp_path):
    report = {
        "metrics": ["cost_power"],
        "axis": "choice",
        "baseline": "base",
        "placement": "placed",
        "failure_study": "mix",
        "reliable_bw_level": 0.999,
        "claims": {
            "reliable": {
                "variant": "v",
                "metric": "cost_power.cost_per_reliable_delivery",
                "normalization": "ratio",
            }
        },
        "family": ["reliable"],
        "significance": 0.05,
    }
    at_99 = {**report, "reliable_bw_level": 0.99}
    # Of 1000 equally weighted draws, 2 deliver 50, 9 deliver 80, 989
    # deliver 100. BW@99.9 is the 2nd smallest, BW@99 the 11th smallest.
    # The variant's worst two draws are fully masked, so BW@99.9 is 0.
    rows = [
        ModelJob(
            name,
            _priced_parallel_paths(30, (989, 9, 2), mask_last=mask),
            tmp_path / f"{name}.json",
            coordinates={"choice": name},
            workers=1,
            **netlab.readings(report),
        )
        for name, mask in (("base", False), ("v", True))
    ]
    records = run_jobs(rows)
    tail = netlab.compare(rows, records, report=report)
    cost = tail["rows"]["base"]["cost_power"]["value"]
    assert (
        cost["cost_per_reliable_delivery"],
        cost["power_per_reliable_delivery"],
    ) == (
        20,
        4,
    )
    variant = tail["rows"]["v"]["cost_power"]
    assert variant["value"]["cost_per_reliable_delivery"] == float("inf")
    assert variant["reason"] == "no reliable delivery at level 0.999"
    assert tail["claims"]["reliable"]["unusable_seeds"] == (
        "seed base: v has no value (row 'v' {'choice': 'v'}: no reliable delivery at level 0.999)"
    )
    assert tail["claims"]["reliable"]["p"] is None
    shorter = netlab.compare(rows, records, report=at_99)
    cost = shorter["rows"]["base"]["cost_power"]["value"]
    assert (
        cost["cost_per_reliable_delivery"],
        cost["power_per_reliable_delivery"],
    ) == (
        12.5,
        2.5,
    )
    assert shorter["claims"]["reliable"]["estimate"] == 1


def test_compare_refuses_a_record_of_another_model(tmp_path):
    # The plan changed row 11's demand after it ran. Its record is intact and
    # passes its own checks, but it answers the old model and is refused.
    report = _diamond_report()
    rows = _diamond(tmp_path, report)
    records = run_jobs(rows)
    for row in rows:
        netlab.check_row(row, records[row.row])
    changed = deepcopy(rows[1].model)
    changed["demands"]["d"]["rate"] = 15
    stale = [rows[0], replace(rows[1], model=changed)]
    message = "Record '11' was run on another model than its planned row"
    with pytest.raises(ValueError, match=message):
        netlab.check_row(stale[1], records["11"])
    with pytest.raises(ValueError, match=message):
        netlab.compare(stale, records, report=report)


def test_planned_table_inputs_bind_files_mappings_and_whole_outcomes(tmp_path):
    document = _stretch_diamond()
    document["network"]["links"] = {
        link: {"ends": list(link.upper()), "capacity": 11}
        for link in ("ab", "bc", "cd", "ac")
    }
    document["demands"]["d"]["rate"] = 10
    document["failures"] = {"single": {"links": "**", "any": 1}}
    document["questions"] = {
        "send": {
            "type": "placement",
            "demands": "d",
            "failures": "single",
            "forwarding": {"table": "snap"},
        }
    }
    digest = nm.view_digest(nm.build_model(document))

    def table(nodes):
        rules = [
            {
                "node": source,
                "domain": "net",
                "destination": "D",
                "next_hops": [{"link": (source + target).lower()}],
            }
            for source, target in zip(nodes[:-1], nodes[1:], strict=True)
        ]
        rules.append(
            {"node": "D", "domain": "net", "destination": "D", "action": "receive"}
        )
        return {
            "results": {
                "snap": {
                    "model": {"digest": digest, "producer": "hand"},
                    "forwarding": rules,
                }
            }
        }

    first, second = table("ABCD"), table("ACD")
    source = tmp_path / "table.yaml"
    source.write_text(yaml.safe_dump(first))
    original = source.read_bytes()
    report = {
        "metrics": ["bac"],
        "placement": "/send",
        "failure_study": "single",
        "bw_levels": [1],
    }
    rows = [
        ModelJob(
            name,
            document,
            tmp_path / f"{name}.json",
            results=sources,
            workers=1,
            **netlab.readings(report),
        )
        for name, sources in (("A", (first,)), ("B", (second,)), ("file", (source, {})))
    ]
    runs = run_jobs(rows)
    # The fixed paths survive one and two of the four equally likely cuts.
    for row, expected in zip(
        rows, (Fraction(1, 4), Fraction(1, 2), Fraction(1, 4)), strict=True
    ):
        for record in (runs[row.row], read_run(row.output)):
            netlab.check_row(row, record)
            measured = placement_bandwidth(record, "/send", probabilities=(1,))
            assert type(measured.area) is Fraction and measured.area == expected
            value = netlab.measure(record, report=report)["bac"]["value"]
            assert type(value["area"]) is Fraction and value["area"] == expected
            assert type(value["curve"].event_area) is float

    first_job, second_job, file_job = rows
    with pytest.raises(ValueError, match="forwarding tables do not match"):
        netlab.check_row(replace(first_job, results=(second,)), runs["A"])
    producer = deepcopy(first)
    producer["results"]["snap"]["model"]["producer"] = "other"
    with pytest.raises(ValueError, match="forwarding tables do not match"):
        netlab.check_row(replace(first_job, results=(producer,)), runs["A"])
    offered = deepcopy(first)
    offered["results"]["snap"]["offers"] = {
        "q": 1,
        "rows": [
            {"demand": "d", "expansion": 0, "sources": [{"node": "A", "units": 9}]}
        ],
    }
    with pytest.raises(ValueError, match="forwarding tables do not match"):
        netlab.check_row(replace(first_job, results=(offered,)), runs["A"])
    omitted = {"results": {}}
    with pytest.raises(ValueError, match="forwarding tables do not match"):
        netlab.check_row(replace(first_job, results=(omitted,)), runs["A"])
    extra = deepcopy(first)
    extra["results"]["unused"] = deepcopy(extra["results"]["snap"])
    with pytest.raises(ValueError, match="forwarding tables do not match"):
        netlab.check_row(replace(first_job, results=(extra,)), runs["A"])
    with pytest.raises(ValueError, match="input files do not match"):
        netlab.check_row(replace(file_job, results=({}, source)), runs["file"])
    with pytest.raises(ValueError, match="different number of external results inputs"):
        netlab.check_row(replace(file_job, results=(source,)), runs["file"])
    for edited in (
        yaml.safe_dump(second).encode(),
        original + b"# same table, new bytes\n",
    ):
        source.write_bytes(edited)
        reopened = read_run(file_job.output)
        with pytest.raises(ValueError, match="input files do not match"):
            netlab.check_row(file_job, reopened)
    source.write_bytes(original)
    netlab.check_row(file_job, read_run(file_job.output))

    saved_a, saved_b = _wire(first_job.output), _wire(second_job.output)
    assert (
        saved_a["questions"][0]["expected"]["answer_sha256"]
        != saved_b["questions"][0]["expected"]["answer_sha256"]
    )
    installed = with_wheel_identities(saved_b)
    unidentified = deepcopy(installed)
    identity = unidentified["provenance"]["packages"]["netlab"]
    del identity["record_sha256"]
    identity["reuse_refusal"] = "no installed RECORD"

    for label, payload, reusable in (
        ("keyed", installed, True),
        ("unkeyed", unidentified, False),
    ):
        job = replace(second_job, output=tmp_path / f"B-{label}.json")
        written = _publish(job, payload)
        intact = read_run(job.output)
        netlab.check_row(job, intact)
        assert (written.reuse_key is not None) is reusable
        assert intact.reuse_key == written.reuse_key
        assert placement_bandwidth(intact, "/send", probabilities=()).area == Fraction(
            1, 2
        )

        # A's complete outcome brings its original inner hash. B keeps its
        # input provenance, reuse key and whole-record seal.
        swapped = {**_wire(job.output), "questions": saved_a["questions"]}
        with pytest.raises(
            ValueError, match="Record 'B': content_sha256 does not match"
        ):
            _record_file(tmp_path / f"swapped-{label}.json", swapped)

    stale = deepcopy(saved_b)
    stale["provenance"]["tables"][0]["content"]["offers"] = offered["results"]["snap"][
        "offers"
    ]
    with pytest.raises(
        ValueError,
        match=r"provenance.tables\[0\].content does not match content_sha256",
    ):
        _record_file(tmp_path / "stale.json", stale)


def _wan_capacity(model, *, capacity, marker):
    document = nm.model_document(model)
    for link in ("wan1", "wan2"):
        document["network"]["links"][link]["capacity"] = capacity
    return nm.build_model(document)


@pytest.mark.timeout(120)
def test_recipe_comparison_binds_start_prefix_and_actual_file_reads(tmp_path):
    start = tmp_path / "start.yaml"
    start.write_bytes(
        (Path(__file__).parents[1] / "experiments/two_site/network.yaml").read_bytes()
    )
    marker = tmp_path / "marker.txt"
    marker.write_text("input\n")
    identical_marker = tmp_path / "other.txt"
    identical_marker.write_bytes(marker.read_bytes())
    set_wan = tg.Step(_wan_capacity, files=("marker",), writes=("network.links",))
    report = {
        "metrics": ["delivered"],
        "placement": "fit",
        "failure_study": "one-wan",
        "axis": "wan",
        "baseline": 10,
        "shared_through": None,
    }

    def recipe(capacity, path=marker):
        return ({"wan": {"capacity": capacity, "marker": path}},)

    jobs = [
        ModelJob(
            name,
            start,
            tmp_path / f"{name}.json",
            recipe=recipe(capacity),
            coordinates={"wan": capacity},
            workers=1,
            **netlab.readings(report),
        )
        for name, capacity in (("base", 10), ("other", 20))
    ]
    batch = run_jobs(jobs, steps={"wan": set_wan})
    base, other = batch.plan
    result = netlab.compare(batch.plan, batch, report=report)
    assert [result["rows"][name]["delivered"]["value"]["amount"] for name in batch] == [
        10,
        20,
    ]
    for name in batch:
        assert [c.delivered["d"].amount for c in batch[name]["fit"].cases] == [
            result["rows"][name]["delivered"]["value"]["amount"]
        ] * 3
    named = {**report, "shared_through": "wan"}
    with pytest.raises(ValueError, match="shared steps differ through 'wan'"):
        netlab.compare(batch.plan, batch, report=named)
    missing = {key: value for key, value in report.items() if key != "shared_through"}
    with pytest.raises(ValueError, match="require an explicit shared_through"):
        netlab.compare(batch.plan, batch, report=missing)

    same = replace(jobs[1], recipe=recipe(10), output=tmp_path / "same.json")
    matching = run_jobs([same], steps={"wan": set_wan})
    assert netlab.compare([base, *matching.plan], {**batch, **matching}, report=named)[
        "pairs"
    ] == (("base", "other"),)
    duplicate = run_jobs(
        [replace(same, recipe=recipe(10) * 2)], steps={"wan": set_wan}, overwrite=True
    )
    with pytest.raises(ValueError, match="exactly one build step named 'wan'"):
        netlab.compare([base, *duplicate.plan], {**batch, **duplicate}, report=named)

    start2 = tmp_path / "other-start.yaml"
    changed = yaml.safe_load(start.read_text())
    changed["network"]["links"]["wan1"]["capacity"] = 15
    start2.write_text(yaml.safe_dump(changed, sort_keys=False))
    variant = replace(
        jobs[1], model=start2, recipe=recipe(10), output=tmp_path / "changed.json"
    )
    overwritten = run_jobs([variant], steps={"wan": set_wan})
    assert (
        base.build_steps[-1]["output_digest"]
        == overwritten.plan[0].build_steps[-1]["output_digest"]
    )
    with pytest.raises(ValueError, match="initial model digests differ"):
        netlab.compare(
            [base, *overwritten.plan], {**batch, **overwritten}, report=report
        )

    for source in (start, marker):
        original = source.read_bytes()
        source.write_bytes(original + b"# changed bytes\n")
        with pytest.raises(
            ValueError, match=rf"{re.escape(source.name)} changed since preparation"
        ):
            netlab.check_row(other, read_run(jobs[1].output))
        source.write_bytes(original)
        netlab.check_row(other, batch["other"])
    moved = run_jobs(
        [
            replace(
                jobs[1],
                recipe=recipe(20, identical_marker),
                output=tmp_path / "moved.json",
            )
        ],
        steps={"wan": set_wan},
    )
    assert moved.plan[0].build_steps == other.build_steps
    with pytest.raises(ValueError, match="build input files do not match"):
        netlab.check_row(moved.plan[0], batch["other"])
    wrong_binding = deepcopy(other.build_input_files)
    next(entry for entry in wrong_binding if entry["kind"] == "step")["parameter"] = (
        "renamed"
    )
    with pytest.raises(
        ValueError, match="step bindings do not match build.steps input_digests"
    ):
        netlab.check_row(
            replace(other, build_input_files=wrong_binding), batch["other"]
        )


@pytest.mark.parametrize("kind", ["plain", "generated", "mixed"])
def test_study_checks_shared_boundary_before_events_or_publication(tmp_path, kind):
    report = {
        "metrics": ["delivered"],
        "placement": "placed",
        "axis": "design",
        "baseline": 0,
    }
    if kind != "plain":
        model = (
            Path(__file__).resolve().parents[1] / "experiments/two_site/network.yaml"
        )
        marker = tmp_path / "marker.txt"
        marker.write_text("input\n")
        options = {"recipe": ({"wan": {"capacity": 10, "marker": marker}},)}
        report.update(placement="fit", failure_study="one-wan")
        error = "Generated rows require an explicit shared_through boundary"
        if kind == "mixed":
            report["shared_through"] = None
            error = "cannot pair a plain and a generated row"
    else:
        model = _one_link_document(10)
        options = {}
        report["shared_through"] = None
        error = "Plain rows do not have a shared_through build boundary"
    rows = [
        ModelJob(
            str(index),
            model,
            tmp_path / f"{index}.run.json",
            workers=1,
            coordinates={"design": index},
            **(options if kind != "mixed" or index == 0 else {}),
            **netlab.readings(report),
        )
        for index in range(2)
    ]
    for row in rows:
        row.output.write_bytes(b"previous publication\n")
    events = []
    set_wan = tg.Step(_wan_capacity, files=("marker",), writes=("network.links",))
    with pytest.raises(ValueError, match=error):
        run_jobs(
            rows,
            steps={"wan": set_wan},
            report=report,
            on_event=events.append,
            overwrite=True,
        )
    assert events == []
    assert [row.output.read_bytes() for row in rows] == [b"previous publication\n"] * 2
    if kind == "mixed":
        refused = replace(rows[1], workers=0)
        batch = run_jobs(
            [rows[0], refused], steps={"wan": set_wan}, report=report, overwrite=True
        )
        assert [run.status for run in batch.values()] == ["completed", "refused"]
        result = netlab.compare(batch.study, batch)
        assert result["pairs"] == (("0", "1"),)
        assert result["rows"]["1"]["delivered"]["status"] == "not established"


@pytest.mark.parametrize(
    ("generated_trials", "boundary", "refused", "error"),
    [
        ((), False, False, None),
        ((0, 1), True, False, None),
        ((1,), True, False, "Plain rows do not have a shared_through build boundary"),
        (
            (1,),
            False,
            False,
            "Generated rows require an explicit shared_through boundary",
        ),
        ((0,), False, True, None),
    ],
    ids=[
        "plain",
        "generated",
        "mixed-with-boundary",
        "mixed-without-boundary",
        "refused-generated",
    ],
)
def test_study_checks_one_shared_boundary_across_all_pairs(
    tmp_path, generated_trials, boundary, refused, error
):
    report = {
        "metrics": ["delivered"],
        "placement": "placed",
        "axis": "design",
        "baseline": "a",
        "claims": {
            "gain": {
                "variant": "b",
                "metric": "delivered",
                "normalization": "difference",
            }
        },
        "family": ["gain"],
        "significance": 0.05,
    }
    if boundary:
        report["shared_through"] = None
    rows = [
        ModelJob(
            f"{design}{trial}",
            _scaled_link(5),
            tmp_path / f"{design}{trial}.run.json",
            coordinates={"design": design, "trial": trial},
            recipe=({"identity": {}},) if trial in generated_trials else (),
            workers=0 if refused and (design, trial) == ("b", 0) else 1,
            **netlab.readings(report),
        )
        for trial in (0, 1)
        for design in ("a", "b")
    ]
    previous = b"previous publication\n"
    for row in rows:
        row.output.write_bytes(previous)
    events = []
    steps = {"identity": tg.Step(_identity)}
    if error is not None:
        with pytest.raises(ValueError, match=error):
            run_jobs(
                rows, steps=steps, report=report, on_event=events.append, overwrite=True
            )
        assert events == []
        assert [row.output.read_bytes() for row in rows] == [previous] * 4
        return

    batch = run_jobs(
        rows, steps=steps, report=report, on_event=events.append, overwrite=True
    )
    path = tmp_path / "plan.json"
    digest = netlab.write_plan(path, batch.study)
    plan = netlab.read_plan(path, expected_sha256=digest)
    records = {row.row: read_run(row.output) for row in rows}
    assert plan.receipts == {
        name: record.content_sha256 for name, record in records.items()
    }
    result = netlab.compare(plan, records)
    assert result["pairs"] == (("a0", "b0"), ("a1", "b1"))
    gain = result["claims"]["gain"]
    if refused:
        assert gain["estimate"] is None and "workers" in gain["reason"]
        changed = _wire(rows[1].output)
        changed["issues"][0]["message"] += " (changed)"
        with pytest.raises(ValueError, match="'b0'.*receipt"):
            netlab.compare(plan, {**records, "b0": _seal_record(changed)})
    else:
        assert gain["exact_estimate"] == 0


def test_log_ratio_interval_out_of_range_serializes_after_reopening(tmp_path, capsys):
    from netlab.cli import main
    from netlab.views import comparison_view

    report = {
        "metrics": ["delivered"],
        "placement": "placed",
        "axis": "capacity",
        "baseline": 8,
        "claims": {
            "gain": {"variant": 80, "metric": "delivered", "normalization": "log_ratio"}
        },
        "family": ["gain"],
        "significance": 0.001,
    }
    jobs = []
    for offer in (8, 80):
        for capacity in (8, 80):
            name = f"offer{offer}-cap{capacity}"
            model = _one_link_document(capacity)
            model["demands"]["d"]["rate"] = offer
            jobs.append(
                ModelJob(
                    name,
                    model,
                    tmp_path / f"{name}.run.json",
                    workers=1,
                    coordinates={"offer": offer, "capacity": capacity},
                    **netlab.readings(report),
                )
            )
    batch = run_jobs(jobs, report=report)
    plan_path = tmp_path / "plan.json"
    digest = netlab.write_plan(plan_path, batch.study)
    plan = netlab.read_plan(plan_path, expected_sha256=digest)
    records = {job.row: read_run(job.output) for job in jobs}
    result = netlab.compare(plan, records)
    claim = result["claims"]["gain"]
    assert claim["estimate"] == pytest.approx(10**0.5) and claim["p"] == pytest.approx(
        0.5
    )
    assert claim["status"] == "tested" and claim["conclusion"] == "no difference shown"
    assert 0 < claim["ci_low"] and claim["ci_high"] is None
    assert "upper confidence limit" in claim["reason"]

    projected = comparison_view(result, plan=plan)
    json.dumps(projected, allow_nan=False)
    capsys.readouterr()
    main(
        [
            "compare",
            str(plan_path),
            *(str(job.output) for job in reversed(jobs)),
            "--jobs",
            "2",
            "--plan-sha256",
            digest,
            "--json",
        ]
    )
    captured = capsys.readouterr()
    assert captured.err == ""
    reply = json.loads(captured.out)
    summary = reply["data"].pop("summary")
    assert reply["ok"] and reply["data"] == projected
    # A claim with one finite limit prints no interval.
    assert "interval" not in summary["claims"]["gain"]["text"].split(" (")[0]


@pytest.mark.parametrize("field", ["build_steps", "recipe"])
def test_study_isolates_a_malformed_build_field_with_ambiguous_truth(tmp_path, field):
    import numpy as np

    report = {
        "metrics": ["delivered"],
        "placement": "placed",
        "axis": "design",
        "baseline": 0,
    }
    first = ModelJob(
        "healthy",
        _scaled_link(5),
        tmp_path / "healthy.run.json",
        workers=1,
        coordinates={"design": 0},
        **netlab.readings(report),
    )
    bad = replace(
        first,
        row="bad",
        output=tmp_path / "bad.run.json",
        coordinates={"design": 1},
        **{field: np.array([1, 2])},
    )
    batch = run_jobs([first, bad], report=report)
    assert batch["healthy"]["placed"].cases[0].delivered["d"].amount == 5
    assert batch["bad"].status == "refused"
    assert batch["bad"].issues[0]["rule"] == "process-input"
    assert read_run(bad.output).content_sha256 == batch["bad"].content_sha256
    with pytest.raises(ValueError, match=rf"unrepresentable.*bad.*{field}"):
        netlab.compare(batch.study, batch)


@pytest.mark.timeout(120)
def test_reopened_study_keeps_a_refused_prebuilt_row(tmp_path):
    start = Path(__file__).resolve().parents[1] / "experiments/two_site/network.yaml"
    marker = tmp_path / "marker.txt"
    marker.write_text("input\n")
    source_files = (start, marker)
    original = ModelJob(
        "build",
        start,
        tmp_path / "build.run.json",
        workers=1,
        recipe=({"wan": {"capacity": 10, "marker": marker}},),
    )
    set_wan = tg.Step(_wan_capacity, files=("marker",), writes=("network.links",))
    built = run_jobs([original], steps={"wan": set_wan}, inputs=source_files)
    assert built["build"].status == "completed", built["build"].issues
    (prebuilt,) = built.plan
    assert prebuilt.build_steps and prebuilt.build_input_files and not prebuilt.recipe

    report = {
        "metrics": ["delivered"],
        "placement": "fit",
        "failure_study": "one-wan",
        "shared_through": None,
        "axis": "choice",
        "baseline": "first",
        "significance": 0.05,
        "claims": {
            "gain": {
                "variant": "second",
                "metric": "delivered",
                "normalization": "difference",
            },
        },
        "family": ["gain"],
    }
    settings = netlab.readings(report)
    for problem in ("missing", "workers", "none"):
        folder = tmp_path / problem
        folder.mkdir()
        table = folder / "optional-results.yaml"
        if problem != "missing":
            table.write_text("{}\n")
        grants = (*source_files, table)
        rows = [
            replace(
                prebuilt,
                row=name,
                output=folder / f"{name}.run.json",
                coordinates={"choice": name},
                results=(table,) if name == "second" else (),
                workers=0 if name == "second" and problem == "workers" else 1,
                **settings,
            )
            for name in ("first", "second")
        ]
        batch = run_jobs(rows, report=report, inputs=grants)
        path = folder / "plan.json"
        digest = netlab.write_plan(path, batch.study)
        plan = netlab.read_plan(path, inputs=grants, expected_sha256=digest)
        runs = {job.row: read_run(job.output) for job in rows}
        first, second = runs.values()
        assert first.status == "completed" and first.build is not None
        assert plan.receipts == {name: run.content_sha256 for name, run in runs.items()}
        assert all(job.build_steps == prebuilt.build_steps for job in plan.rows)
        result = netlab.compare(plan, runs)
        assert result["pairs"] == (("first", "second"),)
        gain = result["claims"]["gain"]
        if problem != "none":
            assert second.status == "refused" and second.build is None
            assert result["rows"]["second"]["delivered"]["status"] == "not established"
            assert gain["estimate"] is None and gain["p"] is None
            if problem == "missing":
                assert second.issues[0]["rule"] == "read-error" and not table.exists()
                assert table.name in gain["reason"]
            else:
                assert second.issues[0]["rule"] == "process-input" and table.is_file()
                assert plan.rows[1].workers == 0 and "workers" in gain["reason"]
            marker.write_text("changed\n")
            with pytest.raises(
                ValueError, match=r"marker\.txt changed since preparation"
            ):
                netlab.check_row(plan.rows[1], second)
            marker.write_text("input\n")
        else:
            assert second.status == "completed" and second.build is not None
            assert gain["exact_estimate"] == 0 and gain["p"] is None
            without_build = _wire(rows[1].output)
            del without_build["build"]
            stripped = _seal_record(without_build)
            with pytest.raises(ValueError, match="no completed build evidence"):
                netlab.check_row(plan.rows[1], stripped)

    # Failed settings can leave both normalized rows without build steps at
    # preflight. The declared cohort still consists of two prebuilt rows.
    all_refused = [
        replace(
            prebuilt,
            row=name,
            output=tmp_path / f"refused-{name}.run.json",
            coordinates={"choice": name},
            workers=0,
            **settings,
        )
        for name in ("first", "second")
    ]
    batch = run_jobs(all_refused, report=report, inputs=source_files)
    assert all(run.status == "refused" and run.build is None for run in batch.values())
    path = tmp_path / "refusals.json"
    digest = netlab.write_plan(path, batch.study)
    plan = netlab.read_plan(path, inputs=source_files, expected_sha256=digest)
    gain = netlab.compare(plan, batch)["claims"]["gain"]
    assert gain["estimate"] is None and "workers" in gain["reason"]


def test_cost_rates_keep_the_rate_unit_of_their_row(tmp_path):
    # One network in Gb/s and in Mb/s: healthy delivery 100 Gb/s, BW@99 half
    # of it. CAPEX 1000 and power 200 give 10 and 2 per Gb/s of healthy
    # delivery and 20 and 4 per Gb/s of reliable delivery; per Mb/s each is a
    # thousandth. A claim cannot compare rates in two units.
    report = {
        "metrics": ["cost_power"],
        "axis": "unit",
        "baseline": "Gb/s",
        "placement": "placed",
        "failure_study": "mix",
        "reliable_bw_level": 0.99,
        "claims": {
            "cost": {
                "variant": "Mb/s",
                "metric": "cost_power.cost_per_healthy_delivery",
                "normalization": "ratio",
            }
        },
        "family": ["cost"],
        "significance": 0.05,
    }
    gbps = _priced_parallel_paths(30)
    mbps = deepcopy(gbps)
    mbps["units"] = {"rate": "Mb/s", "resolution": 1}
    for link in mbps["network"]["links"].values():
        link["capacity"] *= 1000
    mbps["demands"]["d"]["rate"] *= 1000
    rows = [
        ModelJob(
            name,
            document,
            tmp_path / f"{name}.json",
            coordinates={"unit": unit},
            workers=1,
            **netlab.readings(report),
        )
        for name, unit, document in (("gbps", "Gb/s", gbps), ("mbps", "Mb/s", mbps))
    ]
    records = run_jobs(rows)
    for name, unit, scale in (("gbps", "Gb/s", 1), ("mbps", "Mb/s", 1000)):
        value = netlab.measure(records[name], report=report)["cost_power"]["value"]
        assert (value["rate_unit"], value["reliable_bw_level"]) == (unit, 0.99)
        assert {key: value[key] * scale for key in _RATES} == pytest.approx(
            {
                "cost_per_healthy_delivery": 10,
                "power_per_healthy_delivery": 2,
                "cost_per_reliable_delivery": 20,
                "power_per_reliable_delivery": 4,
            }
        )
    with pytest.raises(ValueError, match="Claim 'cost' compares rows in different"):
        netlab.compare(rows, records, report=report)


def test_every_claim_compares_rows_in_one_rate_unit(tmp_path):
    # The same network in Gb/s and in Mb/s. Shares, scales and stretches have
    # no unit, but each is read from an answer in its row's rate unit: a claim
    # over the two rows is refused before any value is read, also when one
    # row's value is missing.
    claims = {
        "area": "bac.area",
        "level": "bac.bw_at_99",
        "scale": "alpha_star",
        "stretch": "latency_stretch.healthy_p50",
        "amount": "delivered",
        "cost": "cost_power.cost_per_healthy_delivery",
    }
    report = {
        "metrics": ["delivered", "alpha_star", "bac", "cost_power", "latency_stretch"],
        "axis": "unit",
        "baseline": "Gb/s",
        "placement": "placed",
        "failure_study": "mix",
        "max_scale": "most",
        "bw_levels": [0.99],
        "reliable_bw_level": 0.99,
    }
    gbps = _priced_parallel_paths(30)
    gbps["questions"]["most"] = {
        "type": "max_scale",
        "resolution": 0.01,
        "demands": "d",
    }
    mbps = deepcopy(gbps)
    mbps["units"] = {"rate": "Mb/s", "resolution": 1}
    for link in mbps["network"]["links"].values():
        link["capacity"] *= 1000
    mbps["demands"]["d"]["rate"] *= 1000

    def claimed(name):
        claim = {"variant": "Mb/s", "metric": claims[name], "normalization": "ratio"}
        return {
            **report,
            "claims": {name: claim},
            "family": [name],
            "significance": 0.05,
        }

    def rows(variant):
        return [
            ModelJob(
                name,
                document,
                tmp_path / f"{name}.json",
                coordinates={"unit": unit},
                workers=1,
                **netlab.readings(claimed("area")),
            )
            for name, unit, document in (
                ("gbps", "Gb/s", gbps),
                ("mbps", "Mb/s", variant),
            )
        ]

    mixed = rows(mbps)
    records = run_jobs(mixed)
    unpriced = _wire(mixed[1].output)
    del unpriced["provenance"]["equipment_totals"]
    for name in claims:
        one = claimed(name)
        for recorded in (
            records,
            {**records, "mbps": _seal_record(deepcopy(unpriced))},
        ):
            with pytest.raises(
                ValueError,
                match=f"Claim '{name}' compares rows in different rate units: "
                "Gb/s in row 'gbps', Mb/s in row 'mbps'",
            ):
                netlab.compare(mixed, recorded, report=one)
    same = rows(gbps)
    result = netlab.compare(
        same, run_jobs(same, overwrite=True), report=claimed("area")
    )
    assert result["claims"]["area"]["estimate"] == 1


def test_a_report_with_claims_names_their_significance():
    report = _diamond_report()
    del report["significance"]
    with pytest.raises(
        ValueError, match="A report with claims names their significance level"
    ):
        netlab.readings(report)
    for level in (0, 1, True, "0.05"):
        with pytest.raises(ValueError, match="significance"):
            netlab.readings({**report, "significance": level})
    # Without claims it is the level of the intervals around shares of draws.
    only = {"metrics": ["delivered"], "placement": "healthy"}
    assert netlab.readings({**only, "significance": 0.05}) == netlab.readings(only)


def _identity(model, *, enabled=True):
    """A recipe step that returns its model; a worker can receive it."""
    return model


@pytest.mark.timeout(120)
def test_check_row_checks_the_planned_row_on_its_own(tmp_path):
    # Rows 5 and 11 differ in B-D capacity. Each check below reads only the
    # plan's row: a record that carries a build is still bound to its row's
    # model, and a declared step keeps its parameters' types.
    report = _diamond_report()
    rows = _diamond(tmp_path, report)
    five, eleven = rows
    message = "Record '5' was run on another model than its planned row"
    steps = {"identity": tg.Step(_identity)}
    # The recipe ran row 11's model under row 5's name and coordinates.
    raw = replace(five, model=eleven.model, recipe=({"identity": {}},))
    batch = run_jobs([raw], steps=steps)
    built = batch["5"]
    assert built.status == "completed" and built.build["steps"]
    netlab.check_row(batch.plan[0], built)
    with pytest.raises(ValueError, match="requires an effective plan"):
        netlab.check_row(raw, built)
    with pytest.raises(ValueError, match=message):
        netlab.check_row(five, built)
    model, trace = tg.run(
        [{"identity": {"enabled": True}}],
        steps=steps,
        start=nm.build_model(eleven.model),
    )
    prebuilt = replace(five, model=nm.model_document(model), build_steps=trace)
    record = run_jobs([prebuilt], overwrite=True)["5"]
    netlab.check_row(prebuilt, record)
    with pytest.raises(ValueError, match=message):
        netlab.check_row(five, record)
    # True and 1 are different parameters.
    for enabled in (1, 1.0):
        declared = [dict(trace[0], parameters={"enabled": enabled})]
        with pytest.raises(ValueError, match="'5' was built by other steps"):
            netlab.check_row(replace(prebuilt, build_steps=declared), record)

    # Two planned lines of capacity 5 whose records both ran capacity 11
    # share their steps through `identity`; each is still its own row's.
    both = run_jobs(
        [
            replace(five, model=eleven.model, recipe=({"identity": {}},)),
            replace(eleven, recipe=({"identity": {}},)),
        ],
        steps=steps,
        overwrite=True,
    )
    planned = [five, replace(eleven, model=five.model)]
    with pytest.raises(ValueError, match=message):
        netlab.compare(planned, both, report={**report, "shared_through": "identity"})


def _weighted(model, *, weights):
    """A recipe step with a nested parameter; it returns its model."""
    return model


def test_check_row_compares_parameter_keys_by_type(tmp_path):
    # TopoGen records weights {"1": 5}. A plan whose key is 1 (or True, 1.0)
    # declares another step: JSON would write that key as "1", so it must not
    # match the recorded "1". Values keep their types too (1, True and 1.0),
    # at every level, inside lists included.
    report = _diamond_report()
    five = _diamond(tmp_path, report)[0]
    steps = {"weighted": tg.Step(_weighted)}

    def innermost(declared):
        weights = declared[0]["parameters"]["weights"]
        while "1" not in weights:
            weights = weights["a"] if isinstance(weights, dict) else weights[0]
        return weights

    for weights in ({"1": 5}, {"a": {"1": 1}}, {"a": [{"1": 1}]}):
        model, trace = tg.run(
            [{"weighted": {"weights": weights}}],
            steps=steps,
            start=nm.build_model(five.model),
        )
        row = replace(five, model=nm.model_document(model), build_steps=trace)
        record = run_jobs([row], overwrite=True)["5"]
        on_disk = read_run(row.output)
        for read in (record, on_disk):
            netlab.check_row(row, read)
        value = innermost(trace)["1"]
        others = [float(value)] + ([True] if value == 1 else [])
        changes = [("key", key) for key in (1, True, 1.0, "2")]
        changes += [("value", other) for other in others]
        for part, new in changes:
            declared = deepcopy(trace)
            changed = innermost(declared)
            if part == "key":
                changed[new] = changed.pop("1")
            else:
                changed["1"] = new
            for read in (record, on_disk):
                message = (
                    "parameters have a key that is not text"
                    if part == "key" and type(new) is not str
                    else "'5' was built by other steps"
                )
                with pytest.raises(ValueError, match=message):
                    netlab.check_row(replace(row, build_steps=declared), read)

    # A plan with a key that is not text is refused before it runs: its
    # record could not repeat it.
    declared = deepcopy(trace)
    declared[0]["parameters"]["weights"] = {1: 5}
    refused = run_jobs([replace(row, build_steps=declared)], overwrite=True)["5"]
    assert refused.status == "refused"
    assert "parameters have a key that is not text" in refused.reason


def test_check_row_distinguishes_signed_float_zero_in_step_parameters(tmp_path):
    base = _diamond(tmp_path, _diamond_report())[0]
    steps = {"weighted": tg.Step(_weighted)}
    plans, records = [], []
    for label, signed in (("minus", -0.0), ("plus", 0.0)):
        model, trace = tg.run(
            [{"weighted": {"weights": {"reserve": [signed]}}}],
            steps=steps,
            start=nm.build_model(base.model),
        )
        plan = replace(
            base,
            model=nm.model_document(model),
            build_steps=trace,
            output=tmp_path / f"{label}.json",
        )
        run_jobs([plan])
        record = read_run(plan.output)
        assert record.status == "completed", record.issues
        stored = record.build["steps"][0]["parameters"]["weights"]["reserve"][0]
        assert type(stored) is float and copysign(1, stored) == copysign(1, signed)
        netlab.check_row(plan, record)
        plans.append(plan)
        records.append(record)

    assert (
        plans[0].build_steps[0]["output_digest"]
        == plans[1].build_steps[0]["output_digest"]
    )
    for plan, record in zip(plans, reversed(records), strict=True):
        with pytest.raises(
            ValueError, match="was built by other steps than its planned row"
        ):
            netlab.check_row(plan, record)


def test_check_row_compares_each_model_digest(tmp_path):
    report = _diamond_report()
    rows = _diamond(tmp_path, report)
    record = run_jobs(rows[:1])["5"]
    netlab.check_row(rows[0], record)
    wire = _wire(rows[0].output)
    digest_only = deepcopy(wire)
    digest_only["provenance"]["model"]["sha256"] = "sha256:" + "0" * 64
    document_only = deepcopy(wire)
    document_only["provenance"]["model"]["document"] += "\n"
    for changed in (digest_only, document_only):
        with pytest.raises(
            ValueError,
            match=r"Record '5': provenance.model.document.*provenance.model.sha256",
        ):
            _record_file(tmp_path / "damaged.json", changed)


def test_reading_constructs_only_the_selected_published_study(tmp_path, monkeypatch):
    from netlab import results as result_values

    model = _scaled_link(5)
    model["failures"] = {
        "partial": {"links": "ab", "probability": 0.25},
        "cut": {"links": "ab", "any": 1},
    }
    model["questions"]["placed"]["failures"] = ["partial", "cut"]
    report = {"metrics": ["delivered"], "placement": "placed", "failure_study": "cut"}
    job = ModelJob(
        "both",
        model,
        tmp_path / "both.json",
        names="placed",
        workers=1,
        **netlab.readings(report),
    )
    run_jobs([job])
    record = read_run(job.output)
    assert [case.study for case in record["placed"].cases] == [
        "partial",
        "partial",
        "cut",
        "cut",
    ]

    construct = result_values.Case
    seen = []

    def track(*args, **kwargs):
        case = construct(*args, **kwargs)
        seen.append((case.study, case.index))
        return case

    monkeypatch.setattr(result_values, "Case", track)
    assert netlab.measure(record, report=report)["delivered"] == {
        "status": "established",
        "value": {"amount": Fraction(5), "rate_unit": "Gb/s"},
    }
    assert seen == [("cut", 0), ("cut", 1)]
    seen.clear()
    assert placement_bandwidth(
        record, "placed", study="partial", probabilities=()
    ).area == Fraction(3, 4)
    assert seen == [("partial", 0), ("partial", 1)]


def test_a_max_scale_reading_is_read_in_its_named_study(tmp_path):
    # Both questions ask for studies 'partial' and 'cut'. A report names the
    # study of each question; the placement's name does not choose the scale's.
    document = _scaled_link(5)
    document["failures"] = {
        "partial": {"links": "ab", "probability": 0.25},
        "cut": {"links": "ab", "any": 1},
    }
    for question in ("placed", "most"):
        document["questions"][question]["failures"] = ["partial", "cut"]
    report = {
        "metrics": ["alpha_star"],
        "max_scale": "most",
        "placement": "placed",
        "failure_study": "partial",
    }
    row = ModelJob(
        "x", document, tmp_path / "x.json", workers=1, **netlab.readings(report)
    )
    record = run_jobs([row])["x"]
    with pytest.raises(
        ValueError, match="Question 'most' has studies 'partial', 'cut'; name the one"
    ):
        netlab.measure(record, report=report)
    for study in ("partial", "cut"):
        named = {**report, "max_scale_study": study}
        assert netlab.measure(record, report=named)["alpha_star"] == {
            "status": "established",
            "value": Fraction(1, 2),
        }
    with pytest.raises(ValueError, match="Question 'most' has no study 'drawn'"):
        netlab.measure(record, report={**report, "max_scale_study": "drawn"})
    alone = {"metrics": ["delivered"], "placement": "placed", "max_scale_study": "cut"}
    with pytest.raises(
        ValueError, match="max_scale_study names a study of the 'max_scale'"
    ):
        netlab.readings(alone)


def test_a_record_of_another_form_has_no_key_and_fails_the_check(tmp_path):
    five = _diamond(tmp_path, _diamond_report())[0]
    steps = {"identity": tg.Step(_identity)}
    direct = replace(five, output=tmp_path / "direct.json")
    built = replace(five, recipe=({"identity": {}},))
    run_jobs([direct])
    run_jobs([built], steps=steps)
    for job in (direct, built):
        intact = with_wheel_identities(_wire(job.output))
        sealed = _seal_record(intact)
        assert (
            sealed.reuse_key
            and _record_file(job.output, intact).reuse_key == sealed.reuse_key
        )

    def renamed(owner, field):
        owner[f"{field}_s"] = owner.pop(field)

    changes = [
        (lambda r: renamed(r, "duration"), "record.duration"),
        (lambda r: renamed(r["settings"], "timeout"), "settings.*invalid fields"),
        (lambda r: renamed(r["questions"][0], "duration"), "'cut'.*duration"),
        (lambda r: r.update(duration=True), "record.duration"),
    ]
    build_changes = [
        (lambda r: renamed(r["build"], "timeout"), "build.timeout"),
        (lambda r: renamed(r["build"], "duration"), "build.duration"),
    ]
    for job, cases in ((direct, changes), (built, changes + build_changes)):
        for change, field in cases:
            old = _wire(job.output)
            change(old)
            with pytest.raises(ValueError, match=field):
                _record_file(tmp_path / "old.json", old)
    for schema in ("netlab-run/0", None):
        foreign = _wire(direct.output)
        foreign["schema"] = schema
        if schema is None:
            del foreign["schema"]
        with pytest.raises(
            ValueError,
            match="Record '5': expected a netlab-run/10 record",
        ):
            _record_file(tmp_path / "foreign.json", foreign)


def test_step_timings_are_recorded_for_steps_netlab_runs_and_not_checked(tmp_path):
    # A generated step carries duration. Changing duration does not change
    # membership or the key, though it does change the whole-record seal.
    five = _diamond(tmp_path, _diamond_report())[0]
    steps = {"identity": tg.Step(_identity)}
    batch = run_jobs([replace(five, recipe=({"identity": {}},))], steps=steps)
    raw = with_wheel_identities(_wire(five.output))
    assert [type(step["duration"]) for step in raw["build"]["steps"]] == [float]
    built = _seal_record(raw)
    assert built.reuse_key
    netlab.check_row(batch.plan[0], built)
    untimed = deepcopy(raw)
    del untimed["build"]["steps"][0]["duration"]
    resealed = _seal_record(untimed)
    assert resealed.reuse_key == built.reuse_key
    assert raw["content_sha256"] != untimed["content_sha256"]
    netlab.check_row(batch.plan[0], resealed)

    model, trace = tg.run(
        [{"identity": {}}], steps=steps, start=nm.build_model(five.model)
    )
    plan = replace(five, model=nm.model_document(model), build_steps=trace)
    prebuilt = run_jobs([plan], overwrite=True)["5"]
    assert prebuilt.reuse_key is None
    assert all("duration" not in step for step in prebuilt.build["steps"])
    netlab.check_row(plan, read_run(plan.output))


def test_violation_rows_are_selected_by_study_and_state_only():
    from tests.test_delay_bound import _drained

    model = nm.build_model(
        _drained(
            {
                "groups": {
                    "type": "placement",
                    "demands": "gold",
                    "max_delay": [
                        {"demands": "gold", "limit": 10},
                        {"demands": "gold/ny-chi", "limit": 7},
                        {"demands": "gold/ny-small", "limit": 13},
                    ],
                    "delay_percentile": 95,
                }
            }
        )
    )
    outcome = netlab.run(model, workers=1)["groups"]
    # Each of the two drains chooses between the same two failure sets.
    # With Cleveland drained, both the parent and one child break delay bounds.
    expected = [
        ("cle-once", "cle", (0, 1)),
        ("pit-once", "cle", (0, 1)),
        ("cle-once", "pit", (1,)),
        ("pit-once", "pit", ()),
    ]
    assert [
        (
            study.name,
            study.state[0][2],
            tuple(case.index for case in study.violated_cases),
        )
        for study in outcome.static_studies
    ] == expected
    first = outcome.static_studies[0]
    assert len(first.violations) > len(first.violated_cases) == 2
    assert [case.weight for case in first.violated_cases] == [0, 1]
