"""Model studies through the public NetLab and TopoGen APIs."""

import json
import os
import re
import subprocess
import sys
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

import netlab_model as nm
import netlab_topogen as tg
import pytest
import yaml

import netlab
from dev import verify_metrics
from netlab.artifacts import fingerprint
from netlab.jobs import ModelJob, run_jobs
from netlab.pipeline import run_pipeline
from tests.record_samples import answer_of, cases_of

FORWARDING = {
    "routing": "centralized_te",
    "admission": "controlled",
    "source_allocation": "optimized",
}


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
        record = records[row.row]
        assert json.loads(row.output.read_text()) == record
        assert record["settings"]["outputs"] == {
            "cost_distribution": True,
            "reference_cost": True,
        }
        assert _reference(record, "healthy") == [2]
        (placed,) = cases_of(record, "healthy")[0]["rows"]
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
    assert stretch["n"] == 1 and "reason" not in stretch
    # (9/20) / (11/16) = 36/55.
    assert stretch["estimate"] == pytest.approx(36 / 55)
    assert netlab.readings({**report, "outputs": ["cost_distribution"]}) == (
        netlab.readings(report)
    )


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
    record = run_jobs([_stretch_row(tmp_path, report, document)])["base"]
    return record, netlab.measure(record, report=report)["latency_stretch"]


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
    rows = cases_of(record, "placed")[0]["rows"]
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
    document["maintenance"] = {"upgrade": {"select": {"nodes": ["B"]}, "drain": mode}}
    record, stretch = _stretch(tmp_path, _stretch_report(), document)
    assert _reference(record, "placed") == [2]
    if drain == "hard":
        assert stretch["status"] == "established", stretch.get("reason")
        value = stretch["value"]
        assert value["healthy_p50"] == value["healthy_p99"] == 3 / 2
        assert value["healthy_WES"] == 1 / 2
        assert value["healthy_best_path_share"] == 0
    else:
        (row,) = cases_of(record, "placed")[0]["rows"]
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
    document["maintenance"] = {"upgrade": {"select": {"nodes": ["B"]}, "drain": "soft"}}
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
    (study,) = answer_of(records["same"], "placed")["result"]["studies"]
    assert study["drained"]["soft"] == {"nodes": ["B"], "links": [], "edges": []}
    message = re.escape("Record 'same' fails the record check: Question 'placed': ")
    for damage in (
        lambda soft: soft.pop("nodes"),
        lambda soft: soft.update(nodes=None),
        lambda soft: soft.update(nodes={}),
        lambda soft: soft.update(nodes=[]),
        lambda soft: soft.pop("links"),
    ):
        damaged = deepcopy(records["same"])
        damage(answer_of(damaged, "placed")["result"]["studies"][0]["drained"]["soft"])
        with pytest.raises(ValueError, match=message):
            netlab.measure(damaged, report=report)
        with pytest.raises(ValueError, match=message):
            netlab.compare(rows, {**records, "same": damaged}, report=report)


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
    (row,) = cases_of(record, "placed")[0]["rows"]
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
    (row,) = cases_of(record, "placed")[0]["rows"]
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
    cases = cases_of(records["base"], "placed")
    assert [case["chance"] for case in cases] == [0, 1]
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
        netlab.measure(changed, report=_stretch_report())
    assert str(refused.value) == (
        "Record 'base' fails the record check: "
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
            (row,) = cases_of(changed, "placement")[0]["rows"]
            value = row["cost_distribution"]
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
                netlab.measure(changed, report=report)
            assert str(refused.value).startswith(
                "Record 'base' fails the record check: Question 'placement': "
                "answers /answers/0/result/studies/0/cases/0/rows/0/"
            ), (damage, resealed, str(refused.value))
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


def test_comparison_requires_record_coordinates_and_reading_settings(tmp_path):
    report = _diamond_report()
    rows = _diamond(tmp_path, report)
    records = run_jobs(rows)
    assert (
        netlab.compare(rows, records, report=report)["claims"]["more"]["estimate"]
        == 1.25
    )
    wrong_coordinates = {**records["11"], "coordinates": {"bd-cap": 5}}
    with pytest.raises(ValueError, match="'11'.*planned row identity and coordinates"):
        netlab.compare(rows, {**records, "11": wrong_coordinates}, report=report)
    other_schema = {**records["11"], "schema": "netlab-run/0"}
    with pytest.raises(ValueError, match="Record '11' is not a netlab-run/2 record"):
        netlab.compare(rows, {**records, "11": other_schema}, report=report)

    variant = rows[1]
    without_report = run_jobs([replace(variant, metrics={})])["11"]
    assert without_report["status"] == "completed", without_report["issues"]
    with pytest.raises(
        ValueError, match=r"'11' was run for metrics \{\}, the report asks for .*paired"
    ):
        netlab.compare(rows, {**records, "11": without_report}, report=report)
    extra_output = run_jobs(
        [replace(variant, outputs={**variant.outputs, "residual": True})]
    )["11"]
    without_paths = run_jobs(
        [replace(variant, outputs={**variant.outputs, "reference_cost": False})]
    )["11"]
    for changed in (extra_output, without_paths):
        assert changed["status"] == "completed", changed["issues"]
        with pytest.raises(
            ValueError, match="'11' was not run with the report's readings"
        ):
            netlab.compare(rows, {**records, "11": changed}, report=report)
        # A record that is also not its planned row is named for that first.
        moved = {**changed, "coordinates": {"bd-cap": 5}}
        with pytest.raises(ValueError, match="'11'.*planned row identity"):
            netlab.compare(rows, {**records, "11": moved}, report=report)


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
                        "model": "hose",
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
        assert record["status"] == "completed", record["issues"]
        assert record["build"]["steps"] == planned.build_steps
        assert (
            "Prebuilt steps do not record the producer installation"
            in record["reuse_refusal"]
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
                p: delivered / 6000 for p in (0.9, 0.99, 0.999)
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

    planted = row(11, "Clos", *size(11, headroom=10))
    changed = run_jobs([planted])[planted.row]
    assert changed["status"] == "completed", changed["issues"]
    changed_records = {**records, planted.row: changed}
    with pytest.raises(
        ValueError, match="'Clos-11' was built by other steps than its planned row"
    ):
        netlab.compare(
            rows, changed_records, report={**report, "shared_through": "traffic"}
        )
    changed_rows = [planted if job.row == planted.row else job for job in rows]
    with pytest.raises(ValueError, match="SingleRouter-11.*Clos-11.*sizing"):
        netlab.compare(changed_rows, changed_records, report=report)

    malformed = deepcopy(records)
    malformed["Clos-11"]["build"]["steps"][0]["output_digest"] = "missing"
    malformed_rows = [
        replace(job, build_steps=malformed[job.row]["build"]["steps"]) for job in rows
    ]
    with pytest.raises(ValueError, match="SingleRouter-11.*Clos-11.*geography"):
        netlab.compare(malformed_rows, malformed, report=report)

    edited = deepcopy(records)
    model_evidence = edited["Clos-11"]["provenance"]["model"]
    doc = yaml.safe_load(model_evidence["document"])
    doc["questions"]["placed"]["scale"] = 4
    document = nm.write_model(nm.build_model(doc))
    model_evidence.update(
        document=document, sha256="sha256:" + sha256(document.encode()).hexdigest()
    )
    with pytest.raises(
        ValueError, match="'Clos-11' was run on another model than its planned row"
    ):
        netlab.compare(rows, edited, report=report)

    no_boundary = {
        key: value for key, value in report.items() if key != "shared_through"
    }
    with pytest.raises(
        ValueError, match="Generated rows require a shared_through step"
    ):
        netlab.compare(rows, records, report=no_boundary)

    late = deepcopy(records["Clos-12"])
    del late["provenance"]
    late.update(status="timeout", questions=[])
    # Pipeline timeouts can retain a build record; prebuilt timeouts cannot.
    for late_record in (
        late,
        {key: value for key, value in late.items() if key != "build"},
    ):
        incomplete = netlab.compare(
            rows, {**records, "Clos-12": late_record}, report=report
        )
        assert incomplete["pairs"] == result["pairs"]
        assert incomplete["rows"]["SingleRouter-12"]["bac"]["status"] == "established"
        assert all(
            metric == {"status": "not established", "reason": "Row status is timeout"}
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
    refused = run_jobs([replace(baseline, build_steps=broken)])[baseline.row]
    assert refused["status"] == "refused" and refused["questions"] == []
    assert "does not match the model document" in refused["issues"][0]["message"]
    duplicate = run_pipeline([(baseline, [{"analysis": {}}])], steps=steps)[
        baseline.row
    ]
    assert duplicate["status"] == "refused"
    assert "both a recipe and build_steps" in duplicate["issues"][0]["message"]


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"metrics": ["unlisted"]}, "Unknown metric 'unlisted'"),
        ({"outputs": ["unlisted"]}, "Unknown engine reading 'unlisted'"),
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
    assert netlab.readings(report)["outputs"] == {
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
    assert netlab.readings(report)["metrics"]["paired"] == "2"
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
    # The result follows the report's order of metrics.
    for metrics in (["delivered", "alpha_star"], ["alpha_star", "delivered"]):
        values = netlab.measure(record, report={**report, "metrics": metrics})
        assert list(values) == metrics
    assert json.loads(jobs[0].output.read_text()) == record
    with pytest.raises(ValueError, match="comparison needs the report's axis and"):
        netlab.compare(jobs, records, report=report)

    # A row that did not complete has no reading, and says so for each metric.
    late = {key: value for key, value in record.items() if key != "provenance"}
    late.update(status="timeout", questions=[])
    assert netlab.measure(late, report=report) == dict.fromkeys(
        report["metrics"],
        {"status": "not established", "reason": "Row status is timeout"},
    )

    # An input that is not this report's run is an error naming the input.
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
    for changed, other, error in (
        (record, {**report, "metrics": ["unlisted"]}, "Unknown metric 'unlisted'"),
        (record, {"metrics": ["alpha_star"]}, "alpha_star.*max_scale"),
        ({}, report, "The record is not a netlab-run/2 record"),
        ([record], report, "The record is not a netlab-run/2 record"),
        (
            {**record, "schema": "netlab-run/0"},
            report,
            "Record '5' is not a netlab-run/2 record",
        ),
        (
            record,
            {**report, "metrics": [*report["metrics"], "latency_stretch"]},
            "Record '5' was not run with the report's readings",
        ),
        (
            {**record, "settings": {**record["settings"], "price_equipment": True}},
            report,
            "Record '5' was not run with the report's readings",
        ),
        (record, claimed, r"Record '5' was run for metrics .*asks for .*paired"),
        (
            record,
            {"metrics": ["delivered"], "placement": "placed"},
            r"Record '5' was run for metrics .*alpha_star.*asks for \{'delivered': '1'\}",
        ),
        (
            {**record, "settings": None},
            report,
            "Record '5' was not run with the report's readings",
        ),
        (
            {**record, "provenance": None},
            report,
            "Record '5' was run for metrics None, the report asks for",
        ),
    ):
        with pytest.raises(ValueError, match=error):
            netlab.measure(changed, report=other)

    # With several faults at once, the first in the contract's order is named.
    versions = netlab.readings(report)["metrics"]
    for changed, other, error in (
        (
            {**record, "schema": "netlab-run/0", "settings": None},
            {**report, "metrics": ["unlisted"]},
            "Unknown metric 'unlisted': no reading declared",
        ),
        (
            {"schema": "netlab-run/0", "settings": None, "provenance": None},
            report,
            "The record is not a netlab-run/2 record",
        ),
        (
            {**record, "schema": "netlab-run/0", "settings": None, "provenance": None},
            report,
            "Record '5' is not a netlab-run/2 record",
        ),
        (
            {**record, "settings": None, "provenance": None},
            report,
            "Record '5' was not run with the report's readings",
        ),
        (
            {
                **record,
                "settings": {**record["settings"], "price_equipment": True},
                "provenance": {**record["provenance"], "metrics": {}},
            },
            report,
            "Record '5' was not run with the report's readings",
        ),
        (
            {**record, "provenance": None},
            report,
            f"Record '5' was run for metrics None, the report asks for {versions}",
        ),
    ):
        with pytest.raises(ValueError) as refused:
            netlab.measure(changed, report=other)
        assert str(refused.value) == error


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

    # A damaged price, read only by cost_power, damages only that reading,
    # and the reason names the field. A boolean is not a price.
    whole = "provenance.equipment_totals must give capex and power"
    for damage, detail in (
        (lambda r: totals(r).pop("capex"), whole),
        (lambda r: totals(r).update(capex=None), price("capex", None)),
        (lambda r: totals(r).update(capex="unknown"), price("capex", "unknown")),
        (lambda r: totals(r).update(capex=True), price("capex", True)),
        (lambda r: totals(r).update(power=False), price("power", False)),
        (lambda r: totals(r).update(power="1/0"), price("power", "1/0")),
    ):
        damaged = deepcopy(record)
        damage(damaged)
        assert netlab.measure(damaged, report=report) == {
            **values,
            "cost_power": {"status": "not established", "reason": detail},
        }
    # The drained elements are part of the answer the record seals: a changed
    # group is an error of the whole record, not a reading with nothing drained.
    for damage in (
        lambda drained: drained.pop("soft"),
        lambda drained: drained.update(soft=None),
        lambda drained: drained["soft"].pop("nodes"),
        lambda drained: drained["soft"].update(edges={}),
        lambda drained: drained["hard"].update(nodes=["A"]),
    ):
        damaged = deepcopy(record)
        damage(answer_of(damaged, "placed")["result"]["studies"][0]["drained"])
        with pytest.raises(ValueError, match="^Record '.*' fails the record check: "):
            netlab.measure(damaged, report=report)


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
    assert partial["status"] == "completed"
    assert {q["name"]: q["status"] for q in partial["questions"]} == {
        "placed": "not_answered",
        "most": "refused",
    }
    assert netlab.measure(partial, report=report) == {
        "delivered": {
            "status": "not established",
            "reason": "Question 'placed' is not answered",
        },
        "alpha_star": {
            "status": "not established",
            "reason": "Question 'most' is refused",
        },
    }

    record = records["5"]
    digest = deepcopy(record)
    (demand,) = cases_of(digest, "placed")[0]["demands"]
    assert demand["delivered_units"] == 5
    demand["lost_capacity_units"] = 1
    unreadable = deepcopy(record)
    del _named(unreadable, "most")["observation"]["kind"]
    unlisted = {
        key: value for key, value in record.items() if key != "requested_questions"
    }
    for changed, reason in (
        (
            digest,
            "Question 'placed': observation.document does not match "
            "expected.answer_sha256",
        ),
        (unreadable, "Question 'most': observation.kind is missing or invalid"),
        (unlisted, "Published question list does not match the requested questions"),
    ):
        with pytest.raises(ValueError) as refused:
            netlab.measure(changed, report=report)
        assert str(refused.value) == f"Record '5' fails the record check: {reason}"

    # A changed record without a run status does not pass as a row without
    # answers; an explicit timeout keeps its result.
    unstated = {key: value for key, value in digest.items() if key != "status"}
    for changed in (
        unstated,
        {**digest, "status": None},
        {**digest, "status": "Completed"},
    ):
        with pytest.raises(ValueError) as refused:
            netlab.measure(changed, report=report)
        assert str(refused.value) == "Record '5' status is missing or invalid"
    assert netlab.measure({**digest, "status": "timeout"}, report=report) == (
        dict.fromkeys(
            report["metrics"],
            {"status": "not established", "reason": "Row status is timeout"},
        )
    )

    # The record check follows the checks of the record's run.
    versions = netlab.readings(report)["metrics"]
    for changed, error in (
        (
            {**unstated, "schema": "netlab-run/0"},
            "Record '5' is not a netlab-run/2 record",
        ),
        (
            {**unstated, "settings": None},
            "Record '5' status is missing or invalid",
        ),
        (
            {**digest, "schema": "netlab-run/0"},
            "Record '5' is not a netlab-run/2 record",
        ),
        (
            {**digest, "settings": {**digest["settings"], "price_equipment": True}},
            "Record '5' was not run with the report's readings",
        ),
        (
            {**digest, "provenance": {**digest["provenance"], "metrics": {}}},
            f"Record '5' was run for metrics {{}}, the report asks for {versions}",
        ),
    ):
        with pytest.raises(ValueError) as refused:
            netlab.measure(changed, report=report)
        assert str(refused.value) == error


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
    events = []
    check, measurement = netlab.study._checked, netlab.study._measurement

    def checked(record):
        events.append(("check", record["row"]))
        return check(record)

    def measured(record, *args):
        events.append(("read", record["row"]))
        return measurement(record, *args)

    monkeypatch.setattr(netlab.study, "_checked", checked)
    monkeypatch.setattr(netlab.study, "_measurement", measured)
    netlab.compare(jobs, records, report=report)
    assert events == [
        ("check", "5"),
        ("check", "10"),
        *[("read", row) for row in ("5", "10") for _ in report["metrics"]],
    ]
    events.clear()
    netlab.measure(records["10"], report=report)
    assert events == [("check", "10"), ("read", "10"), ("read", "10")]

    # A changed row stops the comparison before any reading, and is named.
    damaged = deepcopy(records["10"])
    answer_of(damaged, "placed")["units_report"]["mode"] = "auto"
    events.clear()
    with pytest.raises(ValueError) as refused:
        netlab.compare(jobs, {**records, "10": damaged}, report=report)
    assert str(refused.value) == (
        "Record '10' fails the record check: Question 'placed': "
        "observation.document does not match expected.answer_sha256"
    )
    assert events == [("check", "5"), ("check", "10")]

    # So does the same row without a run status, before its record check.
    unstated = {key: value for key, value in damaged.items() if key != "status"}
    events.clear()
    with pytest.raises(ValueError) as refused:
        netlab.compare(jobs, {**records, "10": unstated}, report=report)
    assert str(refused.value) == "Record '10' status is missing or invalid"
    assert events == [("check", "5")]


def _healthy_scale_case(record: dict) -> dict:
    (outcome,) = record["questions"]
    (answer,) = outcome["observation"]["document"]["answers"]
    return answer["result"]["studies"][0]["cases"][0]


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
    case = _healthy_scale_case(records["v"])
    assert (case["stop_reason"], case["scale"]) == ("up_to", "1/2")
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
    ((refusal,),) = [q["issues"] for q in record["questions"]]
    assert refusal["message"].endswith(
        "so there is no largest scale; write up_to to bound it"
    )
    assert netlab.measure(record, report=report)["alpha_star"] == {
        "status": "not established",
        "reason": "Question 'most' is refused",
    }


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
    records = run_jobs(rows, processes=2)
    result = netlab.compare(rows, records, report=report)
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
    assert by_metric["difference"]["p_adj"] == pytest.approx(3 * diff["p"])
    assert by_metric["difference"]["conclusion"] == "difference shown"
    assert comparison["par"]["p"] < 0.05 < comparison["narrow"]["p"]
    assert comparison["narrow"]["p"] == pytest.approx(0.11509982054)

    # A row that did not complete leaves its pair without a reading.
    late = {key: value for key, value in records["v2"].items() if key != "provenance"}
    late.update(status="timeout", questions=[])
    missing = netlab.compare(rows, {**records, "v2": late}, report=report)
    missing = missing["claims"]["difference"]
    assert missing["n"] == 5 and missing["p"] is None
    assert "b2" in missing["unusable_seeds"]
    # A completed row whose reading changed without its digest is refused.
    damaged = deepcopy(records)
    cases_of(damaged["v2"], "placed")[0]["demands"][0].pop("delivered_units")
    with pytest.raises(ValueError) as refused:
        netlab.compare(rows, damaged, report=report)
    assert str(refused.value).startswith(
        "Record 'v2' fails the record check: Question 'placed': "
        "answers /answers/0/result/studies/0/cases/0/demands/0"
    )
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


@pytest.mark.parametrize(("example", "printed"), [(0, "2.0"), (1, "5 1/2")])
def test_study_documentation_example(tmp_path, example, printed):
    root = Path(__file__).resolve().parents[1]
    examples = (root / "docs/studies.md").read_text().split("```python\n")[1:]
    assert len(examples) == 2
    script = tmp_path / "study_example.py"
    script.write_text(examples[example].split("```", 1)[0], encoding="utf-8")
    temp = tmp_path / "temp"
    temp.mkdir()
    temp_link = tmp_path / "temp-link"
    temp_link.symlink_to(temp, target_is_directory=True)
    result = subprocess.run(
        [sys.executable, "-I", "-B", str(script)],
        env={**os.environ, "TMPDIR": str(temp_link)},
        capture_output=True,
        text=True,
        timeout=15,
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
    assert {answer_of(r, "placed")["rate_unit"] for r in records.values()} == {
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
        netlab.compare(control, run_jobs(control), report=report)["claims"]["more"][
            "estimate"
        ]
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
        assert record["status"] == "completed", record["issues"]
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
    assert bac["bandwidth_shares"] == {0.5: 1.0, 0.75: 0.8, 0.99: 0.5}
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
        0.5: 1.0,
        0.75: 0.85,
        0.99: 0.5,
    }
    assert out["claims"]["middle"]["estimate"] == pytest.approx(0.05)
    assert out["claims"]["tail"]["estimate"] == 0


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
        "seed base: v has no value (no reliable delivery at level 0.999)"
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
    unpriced = deepcopy(records)
    unpriced["mbps"]["provenance"]["equipment_totals"]["capex"] = True
    for name in claims:
        one = claimed(name)
        for recorded in (records, unpriced):
            with pytest.raises(
                ValueError,
                match=f"Claim '{name}' compares rows in different rate units: "
                "Gb/s in row 'gbps', Mb/s in row 'mbps'",
            ):
                netlab.compare(mixed, recorded, report=one)
    same = rows(gbps)
    result = netlab.compare(same, run_jobs(same), report=claimed("area"))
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
    only = {
        "metrics": ["delivered"],
        "placement": "healthy",
        "axis": "a",
        "baseline": 1,
    }
    with pytest.raises(ValueError, match="cannot name a significance"):
        netlab.readings({**only, "significance": 0.05})


def _identity(model, *, enabled=True):
    """A recipe step that returns its model; a worker can receive it."""
    return model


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
    built = run_pipeline(
        [(replace(five, model=eleven.model), [{"identity": {}}])], steps=steps
    )["5"]
    assert built["status"] == "completed" and built["build"]["steps"]
    with pytest.raises(ValueError, match=message):
        netlab.check_row(five, built)
    model, trace = tg.run(
        [{"identity": {"enabled": True}}],
        steps=steps,
        start=nm.build_model(eleven.model),
    )
    prebuilt = replace(five, model=nm.model_document(model), build_steps=trace)
    record = run_jobs([prebuilt])["5"]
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
    both = run_pipeline(
        [
            (replace(five, model=eleven.model), [{"identity": {}}]),
            (eleven, [{"identity": {}}]),
        ],
        steps=steps,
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
        record = run_jobs([row])["5"]
        on_disk = json.loads(row.output.read_text(encoding="utf-8"))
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
                with pytest.raises(ValueError, match="'5' was built by other steps"):
                    netlab.check_row(replace(row, build_steps=declared), read)

    # Keys are compared by type even where Python's == merges them: a record
    # whose key is True is not the plan's key 1.
    def keyed(steps, key):
        changed = deepcopy(steps)
        changed[0]["parameters"]["weights"] = {"a": [{key: 1}]}
        return changed

    recorded = deepcopy(record)
    recorded["build"]["steps"] = keyed(record["build"]["steps"], True)
    for key, accepted in ((1, False), (1.0, False), (True, True)):
        declared = keyed(trace, key)
        if accepted:
            netlab.check_row(replace(row, build_steps=declared), recorded)
        else:
            with pytest.raises(ValueError, match="'5' was built by other steps"):
                netlab.check_row(replace(row, build_steps=declared), recorded)
    # A plan with a key that is not text is refused before it runs: its
    # record could not repeat it.
    declared = deepcopy(trace)
    declared[0]["parameters"]["weights"] = {1: 5}
    refused = run_jobs([replace(row, build_steps=declared)])["5"]
    assert refused["status"] == "refused"
    assert "parameters have a key that is not text" in json.dumps(refused)


def test_check_row_compares_each_model_digest(tmp_path):
    report = _diamond_report()
    rows = _diamond(tmp_path, report)
    record = run_jobs(rows[:1])["5"]
    netlab.check_row(rows[0], record)
    message = "Record '5' was run on another model than its planned row"
    digest_only = deepcopy(record)
    digest_only["provenance"]["model"]["sha256"] = "sha256:" + "0" * 64
    document_only = deepcopy(record)
    document_only["provenance"]["model"]["document"] += "\n"
    for changed in (digest_only, document_only):
        with pytest.raises(ValueError, match=message):
            netlab.check_row(rows[0], changed)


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
    # Durations and timeouts under any other name (here the former `_s`
    # names) leave the record without its current form: no key, no reading.
    from netlab.run_record import check_observations, run_key
    from tests.record_samples import with_wheel_identities

    report = _diamond_report()
    five = _diamond(tmp_path, report)[0]
    steps = {"identity": tg.Step(_identity)}
    direct = run_jobs([five])["5"]
    built = run_pipeline([(five, [{"identity": {}}])], steps=steps)["5"]
    for record in (direct, built):
        assert run_key(with_wheel_identities(record))

    def renamed(owner, field):
        owner[f"{field}_s"] = owner.pop(field)

    changes = [
        (lambda r: renamed(r, "duration"), "Record duration"),
        (lambda r: renamed(r["settings"], "timeout"), "Record settings.timeout"),
        (lambda r: renamed(r["questions"][0], "duration"), "'cut' duration"),
        (lambda r: r.update(duration=True), "Record duration"),
    ]
    built_changes = [
        (lambda r: renamed(r["build"], "timeout"), "Record build.timeout"),
        (lambda r: renamed(r["build"], "duration"), "Record build.duration"),
    ]
    for record, cases in ((direct, changes), (built, changes + built_changes)):
        for change, field in cases:
            old = with_wheel_identities(record)
            change(old)
            with pytest.raises(ValueError, match=f"{field} is missing or invalid"):
                check_observations(old)
            assert run_key(old) is None
            with pytest.raises(ValueError, match=f"{field} is missing or invalid"):
                netlab.measure(old, report=report)
    # The record check itself refuses a foreign or missing schema, and with
    # it every caller: the key and the readers.
    for schema in ("netlab-run/0", None):
        foreign = with_wheel_identities(direct)
        foreign["schema"] = schema
        if schema is None:
            del foreign["schema"]
        for check in (
            check_observations,
            lambda r: check_observations(r, complete=False),
            lambda r: netlab.measure(r, report=report),
        ):
            with pytest.raises(ValueError, match="Record '5' is not a netlab-run/2"):
                check(foreign)
        assert run_key(foreign) is None


def test_step_timings_are_recorded_for_steps_netlab_runs_and_not_checked(tmp_path):
    # As the changelog says: steps that NetLab runs record `duration`,
    # prebuilt steps have none, and the record check does not read them.
    from netlab.run_record import check_observations, run_key
    from tests.record_samples import with_wheel_identities

    five = _diamond(tmp_path, _diamond_report())[0]
    steps = {"identity": tg.Step(_identity)}
    built = with_wheel_identities(
        run_pipeline([(five, [{"identity": {}}])], steps=steps)["5"]
    )
    assert [type(step["duration"]) for step in built["build"]["steps"]] == [float]
    key = run_key(built)
    assert key
    untimed = deepcopy(built)
    del untimed["build"]["steps"][0]["duration"]
    check_observations(untimed)
    assert run_key(untimed) == key
    model, trace = tg.run(
        [{"identity": {}}], steps=steps, start=nm.build_model(five.model)
    )
    prebuilt = run_jobs(
        [replace(five, model=nm.model_document(model), build_steps=trace)]
    )["5"]
    assert all("duration" not in step for step in prebuilt["build"]["steps"])
    check_observations(prebuilt)


def test_the_reading_type_alias_is_gone():
    import netlab.metrics.path_stretch as path_stretch

    assert not hasattr(path_stretch, "Reading")


def test_violation_rows_are_selected_by_study_and_state_only():
    from netlab.cli import _verdict_text

    drained = [["upgrade", "nodes", "A"]]
    rows = [
        {"study": "s", "state": [], "bound": "max_loss", "case": 1},
        {"study": "s", "state": [], "bound": "max_delay", "case": 2},
        {"study": "s", "state": drained, "bound": "max_loss", "case": 3},
        {"study": "t", "state": [], "bound": "max_loss", "case": 4},
    ]
    judged = [{"index": index} for index in range(5)]
    study = {"name": "s", "state": [], "kind": "exact"}
    # Cases 3 and 4 break bounds of another maintenance state and study.
    answer = {"violations": rows}
    assert _verdict_text(answer, study, judged) == "violated in 2 of 5 cases"
    during = {**study, "state": drained}
    assert _verdict_text(answer, during, judged) == "violated in 1 of 5 cases"
