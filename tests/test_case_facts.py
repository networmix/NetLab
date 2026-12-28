"""Checked case evidence remains reachable without a full view or graph."""

import json
from pathlib import Path

import pytest
import yaml

from netlab import ModelJob, StaticSelection, _case_facts, read_run, run_jobs, views
from netlab._screen_study import ScreenStudy
from netlab.artifacts import fingerprint
from netlab.jobs import _publish
from netlab.views import facts
from tests.record_samples import cases_of

_MODELS = Path(__file__).parent / "data/models"


def _rate(value):
    return {"exact": f"{value}/1", "approx": value, "unit": "Gb/s"}


@pytest.fixture(scope="module")
def records(tmp_path_factory):
    directory = tmp_path_factory.mktemp("case-facts")
    diamond = yaml.safe_load((_MODELS / "placement_diamond.yaml").read_text())
    diamond["demands"]["d"].update(destination=["B", "C"], mode="pairwise")
    diamond["questions"]["split"] = {"type": "placement", "demands": "d"}

    maintained = yaml.safe_load((_MODELS / "placement_diamond.yaml").read_text())
    maintained["domains"]["net"]["drain"] = {"hard": "exclude"}
    maintained["network"]["links"]["cd"]["capacity"] = 5
    maintained["demands"]["extra"] = {**maintained["demands"]["d"], "rate": 2}
    maintained["maintenance"] = {
        "service": {"select": {"nodes": ["B", "C"]}, "phases": [{"drain": "hard"}]}
    }
    maintained["questions"]["maintained"] = {
        "type": "placement",
        "demands": ["d", "extra"],
        "failures": ["cut-bd"],
        "maintenance": {"service": {"any": 1}},
        "max_loss": [{"demands": "d", "limit": 0}, {"demands": "extra", "limit": 0}],
    }

    jobs = (
        ModelJob(
            "split",
            diamond,
            directory / "split.json",
            names=("split",),
            outputs=StaticSelection(loads=True),
            workers=1,
        ),
        ModelJob(
            "maintenance",
            maintained,
            directory / "maintenance.json",
            names=("maintained",),
            workers=1,
        ),
        ModelJob(
            "failover",
            _MODELS / "failover.yaml",
            directory / "failover.json",
            names=("flow_cut", "under_cut", "margin_m3"),
            workers=1,
        ),
    )
    run_jobs(jobs)
    return {job.row: read_run(job.output) for job in jobs}


def test_demand_leaves_and_load_directions_are_independently_pageable(
    records, monkeypatch
):
    def forbidden(*args, **kwargs):
        pytest.fail("A fact page constructed a full case or topology view")

    monkeypatch.setattr(views, "case_view", forbidden)
    monkeypatch.setattr(views, "topology_view", forbidden)
    outcome = records["split"]["split"]
    assert facts(outcome, 0, section="demand_readings") == {
        "offset": 0,
        "total": 1,
        "items": [
            {
                "demand": "d",
                "offered": _rate(10),
                "delivered": _rate(10),
                "excused": _rate(0),
                "lost_capacity": {"status": "observed", "value": _rate(0)},
                "lost_path": {"status": "observed", "value": _rate(0)},
            }
        ],
    }
    assert facts(outcome, 0, section="leaves", offset=1, limit=1) == {
        "offset": 1,
        "total": 2,
        "items": [
            {
                "demand": "d",
                "expansion": 1,
                "sources": ["A"],
                "destinations": ["C"],
                "delivered": _rate(5),
            }
        ],
    }
    assert facts(outcome, 0, section="leaves", offset=2) == {
        "offset": 2,
        "total": 2,
        "items": [],
    }
    scope = {"kind": "domain", "address": "net"}
    assert facts(outcome, 0, section="load_scopes") == {
        "offset": 0,
        "total": 1,
        "items": [{"scope": scope, "nonzero": 2}],
    }

    def share(text, approx):
        value = {"exact": text, "approx": approx, "unit": None}
        return {
            "status": "observed",
            "value": value,
            "basis": "in_force",
            "scope": scope,
        }

    assert facts(outcome, 0, section="load_directions", limit=2) == {
        "offset": 0,
        "total": 8,
        "items": [
            {
                "direction": ["ab", "A", "B"],
                "wire": ["ab", "A", "B"],
                "amount": _rate(5),
                "capacity": _rate(11),
                "configured": _rate(11),
                "utilization": share("5/11", 5 / 11),
            },
            {
                "direction": ["ab", "B", "A"],
                "wire": ["ab", "A", "B"],
                "amount": _rate(0),
                "capacity": _rate(11),
                "configured": _rate(11),
                "utilization": share("0/1", 0.0),
            },
        ],
    }


def test_violations_only_match_the_selected_study_state_and_local_index(records):
    outcome = records["maintenance"]["maintained"]
    assert facts(outcome, 3, section="causes") == {
        "offset": 0,
        "total": 1,
        "items": [
            {
                "failure": "cut-bd",
                "effect": "down",
                "element": {"kind": "link", "address": "bd"},
                "ref": {"kind": "wire", "id": ["bd", "B", "D"]},
                "direction": None,
            }
        ],
    }
    assert facts(outcome, 3, section="drained")["items"] == [
        {"drain": "hard", "kind": "node", "address": "C"}
    ]
    first = facts(outcome, 3, section="violations", limit=1)
    second = facts(outcome, 3, section="violations", offset=1, limit=1)
    assert first["total"] == second["total"] == 2
    assert {row["value"]["exact"] for row in first["items"] + second["items"]} == {
        "10/1",
        "2/1",
    }
    for row in first["items"] + second["items"]:
        assert (row["study"], row["state"], row["case"]) == (
            "cut-bd",
            [["service", "nodes", "C"]],
            1,
        )
        assert row["bound"] == "max_loss" and row["limit"] == _rate(0)
    other = facts(outcome, 1, section="violations")
    assert other["items"] and all(
        row["state"] == [["service", "nodes", "B"]] for row in other["items"]
    )


def test_pair_zero_and_selected_loads_remain_distinct(records):
    assert facts(
        records["failover"]["flow_cut"], 1, section="pairs", offset=1, limit=1
    ) == {
        "offset": 1,
        "total": 3,
        "items": [{"sources": ["M2/r"], "destinations": ["B/r"], "flow": _rate(0)}],
    }
    outcome = records["failover"]["under_cut"]
    assert facts(outcome, 1, section="down")["items"] == [
        {"kind": "link", "address": "m2"}
    ]
    directions = facts(outcome, 1, section="load_directions")
    assert directions["total"] == 6
    assert any(line["amount"] == _rate(0) for line in directions["items"])
    assert views.case_view(outcome, 1)["loads"]["status"] == "observed"
    assert facts(outcome, 1, section="delay_within")["items"] == []


def test_circuit_loss_delay_and_directional_drop_are_pageable(tmp_path):
    model = yaml.safe_load("""
units: {time: ms, resolution: 0.5}
physical:
  West: {}
  East: {}
  red: {ends: [West, East], delay: 1.5}
  blue: {ends: [West, East], delay: 1.5}
network:
  nodes: {A: {location: West}, C: {location: East}}
  links:
    wire: {ends: [A, C], capacity: {A: 9, C: 6}, via: {red: 2, blue: 1}}
domains:
  net: {nodes: '**', forwarding: {routing: shortest_paths}}
demands:
  d: {source: A, destination: C, rate: 4}
failures:
  partial: {physical: red}
  drop: {links: wire, from: A, effect: drop}
questions:
  partial: {type: placement, demands: d, failures: partial, max_delay: 2}
  dropped: {type: placement, demands: d, failures: drop}
""")
    job = ModelJob("effects", model, tmp_path / "effects.json", workers=1)
    run_jobs((job,))
    result = read_run(job.output)
    partial = result["partial"]
    assert facts(partial, 1, section="circuits")["items"] == [
        {"link": {"link": "wire"}, "carrier": "red", "down": 2}
    ]
    assert facts(partial, 1, section="delay_within")["items"] == [
        {
            "key": None,
            "demands": None,
            "limit": {"exact": "2/1", "approx": 2, "unit": "ms"},
            "within": _rate(3),
            "delivered": _rate(3),
            "offered": _rate(4),
            "share": {"exact": "3/4", "approx": 0.75, "unit": None},
            "refusal": None,
        }
    ]
    assert facts(result["dropped"], 1, section="drop")["items"] == [
        {"kind": "link", "address": "wire", "from": "A"}
    ]


def test_failed_case_preserves_causes_without_fabricating_readings(tmp_path):
    model = yaml.safe_load((_MODELS / "timed_outage.yaml").read_text())
    model["questions"]["static"]["failures"] = ["cut"]
    job = ModelJob(
        "failed", model, tmp_path / "failed.json", names=("static",), workers=1
    )
    run_jobs((job,))
    record = json.loads(job.output.read_text())
    (question,) = record["questions"]
    wire = cases_of(record, "static")
    kept = ("index", "down", "drop", "circuits", "causes", "cause_weights", "chance")
    wire[1] = {
        **{field: wire[1][field] for field in kept},
        "failed": {
            "kind": "reaction",
            "message": "No stable forwarding",
            "in_source": True,
        },
    }
    question["expected"]["answer_sha256"] = fingerprint(
        question["observation"]["document"]
    )
    _publish(job, record)
    run = read_run(job.output)
    outcome = run["static"]
    assert facts(outcome, 1, section="causes")["items"] == [
        {
            "failure": "cut",
            "effect": "down",
            "element": {"kind": "link", "address": "wire"},
            "ref": {"kind": "wire", "id": ["wire", "A", "B"]},
            "direction": None,
        }
    ]
    for section in ("demand_readings", "leaves", "load_scopes", "delay_within"):
        assert facts(outcome, 1, section=section) == {
            "offset": 0,
            "total": 0,
            "items": [],
        }
    assert views.case_view(outcome, 1)["demands"]["status"] == "refused"
    scope = {"kind": "domain", "address": "net"}
    for view in (
        views.case_view(outcome, 1, scope=scope),
        views.case_view(outcome, 1, include_topology=True, scope=scope),
    ):
        assert view["loads"]["status"] == "refused"

    study = ScreenStudy.from_runs([run])
    selection = {"question": "static", "study": "cut"}
    result = views.study_view(study, selection=selection)
    assert result["status"] == "partial"
    (series,) = result["distribution"]["series"]
    assert series["unmeasured_share"]["exact"] == "1/1"
    assert series["past"]["share"]["reason"] == "no-measured-draws"
    assert (
        series["past"]["unmeasured_weight"]["exact"] == series["total_weight"]["exact"]
    )
    assert not series["points"]

    cases = views.table_view(study, selection=selection)
    assert (
        cases["status"] == "partial"
        and cases["summary"]["lost"]["status"] == "unavailable"
    )
    assert cases["missing"] == [
        {
            "row": run.row,
            "reason": "solver-refused",
            "state": "Not calculated",
            "message": "No stable forwarding",
            "cases": 1,
        }
    ]
    healthy, failed = sorted(cases["rows"], key=lambda row: row["case"])
    assert healthy["lost"]["exact"] == "0/1"
    assert failed["lost"]["reason"] == "solver-refused"
    case = views.case_screen_view(
        study, ref=failed["case_ref"], load=lambda _: run, map=False
    )
    assert case["statement"]["text"] == "No stable forwarding"
    assert case["statement"]["lost"]["reason"] == "solver-refused"
    assert case["losses"]["status"] == "unavailable"
    assert case["losses"]["text"] == "Demand loss measurements are unavailable."
    assert case["losses"]["rows"] == [] and case["losses"]["total"] == 0
    demands = views.table_view(study, selection=selection, table="demands")
    assert demands["status"] == "partial"
    assert demands["summary"]["loss"]["status"] == "unavailable"
    assert all(row["case_ref"] != failed["case_ref"] for row in demands["rows"])


@pytest.mark.parametrize("question", ("flow_cut", "margin_m3"))
def test_capacity_questions_without_placement_do_not_report_zero_loss(
    records, question
):
    run = records["failover"]
    selection = {"question": question}
    study = ScreenStudy.from_runs([run])
    table = views.table_view(study, selection=selection)
    assert table["rows"]
    assert all(
        row["lost"]["reason"] == "placement-unavailable" for row in table["rows"]
    )
    assert table["summary"]["lost"]["status"] == "unavailable"
    if question == "margin_m3":
        assert any("exact" in row["scale"] for row in table["rows"])
    for row in table["rows"]:
        case = views.case_screen_view(
            study, ref=row["case_ref"], load=lambda _: run, map=False
        )
        assert case["statement"]["lost"]["reason"] == "placement-unavailable"
        assert case["losses"]["status"] == "unavailable"
        assert case["losses"]["text"] == "Demand loss measurements are unavailable."
    distribution = views.study_view(study, selection=selection, metric="loss")[
        "distribution"
    ]
    assert distribution["series"]
    assert all(not series["points"] for series in distribution["series"])
    assert all(
        series["past"]["share"]["status"] == "unavailable"
        for series in distribution["series"]
    )


@pytest.mark.parametrize(
    ("case_index", "options", "message"),
    [
        (True, {"section": "leaves"}, "Case offset"),
        (-1, {"section": "leaves"}, "Case offset"),
        (0, {"section": ["leaves"]}, "section"),
        (0, {"section": "leaves", "offset": True}, "offset"),
        (0, {"section": "leaves", "offset": -1}, "offset"),
        (0, {"section": "leaves", "offset": 3}, "offset"),
        (0, {"section": "leaves", "limit": True}, "limit"),
        (0, {"section": "leaves", "limit": 65}, "limit"),
    ],
)
def test_invalid_fact_page_selectors(records, case_index, options, message):
    with pytest.raises(ValueError, match=message):
        facts(records["split"]["split"], case_index, **options)


def test_reply_budget_shortens_the_page_or_refuses_its_first_item(records, monkeypatch):
    outcome = records["split"]["split"]
    first = facts(outcome, 0, section="leaves", limit=1)
    budget = len(_http_bytes(first))
    monkeypatch.setattr(_case_facts, "_PAGE_BYTES", budget)
    assert facts(outcome, 0, section="leaves", limit=2) == first
    monkeypatch.setattr(_case_facts, "_PAGE_BYTES", budget - 1)
    with pytest.raises(ValueError, match="leaves item at offset 0 exceeds"):
        facts(outcome, 0, section="leaves", limit=2)


def _http_bytes(value):
    return json.dumps(value, allow_nan=False, separators=(",", ":")).encode("utf-8")


def test_unicode_fact_page_fits_the_compact_ascii_transport(monkeypatch):
    text = '東京🛰 "quoted" \\ tab\t line\n control\x01' * 24
    rows = [{"message": text, "position": position} for position in range(3)]
    first = {"offset": 0, "total": 3, "items": rows[:1]}
    second = {"offset": 1, "total": 3, "items": rows[1:2]}
    budget = len(_http_bytes(first))
    monkeypatch.setattr(_case_facts, "_PAGE_BYTES", budget)

    def page(offset):
        return _case_facts._page(rows, dict, section="test", offset=offset, limit=3)

    assert page(0) == first
    assert page(1) == second
    assert len(_http_bytes(first)) == _case_facts._json_size(first, budget)
    monkeypatch.setattr(_case_facts, "_PAGE_BYTES", budget - 1)
    with pytest.raises(ValueError, match="test item at offset 0 exceeds"):
        page(0)

    two = {**first, "items": rows[:2]}
    monkeypatch.setattr(_case_facts, "_PAGE_BYTES", len(_http_bytes(two)))
    assert page(0) == two
