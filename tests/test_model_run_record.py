"""One witness for each way a plausible run record can describe the wrong result."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
from importlib.metadata import version
from math import ceil

import netlab_model as nm
import pytest
import yaml
from ngraph.frontend import run

import netlab
from netlab.artifacts import fingerprint
from netlab.cli import _answer_line
from netlab.failure_law import Rate, build_failure_policies
from netlab.jobs import ModelJob, _publish, _snapshots, run_jobs
from netlab.metrics.model import WorstCase, max_scale_factor, scale_worst_case
from netlab.pipeline import run_pipeline
from netlab.run_record import run_key
from netlab.simulation import run_model
from tests.record_samples import with_wheel_identities
from tests.test_failure_law import _STUB_MODES, _STUB_RATES, _stub
from tests.test_jobs import _deliveries, _snap
from tests.test_run_model import DIAMOND


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


@pytest.mark.parametrize("drain", ["hard", "soft"])
def test_published_study_names_maintenance_tasks_and_drains_by_address(tmp_path, drain):
    doc = yaml.safe_load(DIAMOND.read_text())
    doc["domains"]["net"]["drain"] = {"hard": "exclude", "soft": {"metric": 100}}
    doc["network"]["links"]["fan"] = {"ends": ["B", ["C", "D"]], "capacity": 11}
    select = {"links": "fan"}
    if drain == "soft":
        select["from"] = "B"
    doc["maintenance"] = {"upgrade": {"select": select, "drain": drain}}
    doc["questions"]["maintained"] = {
        "type": "placement",
        "demands": "d",
        "maintenance": {"upgrade": {"any": 1}},
    }
    job = ModelJob(
        "drained", doc, tmp_path / "drained.json", names="maintained", workers=1
    )
    run_jobs((job,))
    record = json.loads(job.output.read_text())
    assert record["status"] == "completed", record["issues"]
    (question,) = record["questions"]
    empty = {"nodes": [], "links": [], "edges": []}
    expected = []
    for peer in ("C", "D"):
        if drain == "hard":
            target = {"link": "fan", "ends": ["B", peer]}
            targets = {**empty, "links": [target]}
        else:
            target = {"link": "fan", "from": "B", "to": peer}
            targets = {**empty, "edges": [target]}
        expected.append(
            (
                [["upgrade", "links", target]],
                {"hard": empty, "soft": empty, drain: targets},
            )
        )
    (answer,) = question["observation"]["document"]["answers"]
    assert [
        (study["state"], study["drained"]) for study in answer["result"]["studies"]
    ] == expected


def test_snap_content_prevents_reusing_zero_for_ten(tmp_path):
    doc = yaml.safe_load(DIAMOND.read_text())
    doc["questions"]["replay"] = {
        "type": "placement",
        "demands": "d",
        "failures": ["cut-bd"],
        "forwarding": {"table": "snap"},
    }
    left = _snap(nm.build_model(doc))
    right = deepcopy(left)
    right_forwarding = right["results"]["snap"]["forwarding"]
    right_forwarding[0]["next_hops"] = [{"link": "ac"}]
    right_forwarding[1].update(node="C", next_hops=[{"link": "cd"}])
    job = ModelJob("same", doc, tmp_path / "left.json", names=("replay",), workers=1)
    other = replace(job, output=tmp_path / "right.json")
    a = run_jobs([replace(job, results=(left,))])["same"]
    b = run_jobs([replace(other, results=(right,))])["same"]
    # Each complete path has capacity 11, above the offer of 10. Only A-C-D
    # survives the cut. Replay does not choose a new next hop for the A-B-D table.
    assert _deliveries(a, "replay") == [10, 0]
    assert _deliveries(b, "replay") == [10, 10]
    assert a["provenance"]["model"] == b["provenance"]["model"]
    tables = [record["provenance"]["tables"][0] for record in (a, b)]
    for table, doc in zip(tables, (left, right), strict=True):
        assert table == {
            "name": "snap",
            "input": 0,
            "view_digest": doc["results"]["snap"]["model"]["digest"],
            "producer": "hand",
            "case": None,
            "captures": [],
            "content_sha256": _hash(
                {"forwarding": doc["results"]["snap"]["forwarding"], "offers": None}
            ),
            "content": {
                "forwarding": doc["results"]["snap"]["forwarding"],
                "offers": None,
            },
        }
    assert tables[0]["content_sha256"] != tables[1]["content_sha256"]
    # Replay from the publication, without the original model or table documents.
    saved = tmp_path / "effective.yaml"
    saved.write_text(a["provenance"]["model"]["document"], encoding="utf-8")
    (table,) = a["provenance"]["tables"]
    reconstructed = {
        "results": {
            table["name"]: {
                "model": {
                    "digest": table["view_digest"],
                    "producer": table["producer"],
                },
                "forwarding": table["content"]["forwarding"],
            }
        }
    }
    replay = ModelJob(
        a["row"],
        saved,
        tmp_path / "replay.json",
        results=(reconstructed,),
        names=tuple(a["settings"]["names"]),
        workers=a["settings"]["workers"],
    )
    repeated = run_jobs([replay])[replay.row]
    assert _deliveries(repeated, "replay") == [10, 0]
    assert a["questions"][0]["observation"] == repeated["questions"][0]["observation"]
    a, b = (
        _publish(job, with_wheel_identities(a)),
        _publish(other, with_wheel_identities(b)),
    )
    assert a["reuse_key"] and b["reuse_key"] and a["reuse_key"] != b["reuse_key"]
    assert json.loads(job.output.read_text(encoding="utf-8")) == a
    assert json.loads(other.output.read_text(encoding="utf-8")) == b

    def without_table_content(record):
        # Abbreviated, deliberately wrong key on these otherwise identical runs.
        stripped = deepcopy(record)
        table = stripped["provenance"]["tables"][0]
        table["content_sha256"] = tables[0]["content_sha256"]
        table["content"] = tables[0]["content"]
        return run_key(stripped)

    bad_cache = {without_table_content(a): a}
    wrongly_reused = bad_cache[without_table_content(b)]
    assert _deliveries(wrongly_reused, "replay")[1] == 0 != _deliveries(b, "replay")[1]


@pytest.fixture
def scale_job(tmp_path):
    doc = {
        "units": {"resolution": 1 / 128},
        "network": {
            "nodes": {"A": {}, "D": {}},
            "links": {
                "large": {"ends": ["A", "D"], "capacity": 6},
                "small": {"ends": ["A", "D"], "capacity": 4},
            },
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
        "demands": {"d": {"source": "A", "destination": "D", "rate": 4}},
        "failures": {
            "cut-small": {"links": "small"},
            "cut-large": {"links": "large"},
            "cut-all": {"links": ["large", "small"], "any": 2},
        },
        "questions": {
            "most": {
                "type": "max_scale",
                "resolution": 0.01,
                "demands": "d",
                "failures": ["cut-small", "cut-large"],
            },
            "none": {
                "type": "max_scale",
                "resolution": 0.01,
                "demands": "d",
                "failures": ["cut-all"],
            },
        },
    }
    return ModelJob("bounds", doc, tmp_path / "row.json", workers=1)


def _answer(record: dict, name: str) -> dict:
    """The question's answer, as the module projects it into the record."""
    (outcome,) = [q for q in record["questions"] if q["name"] == name]
    (answer,) = outcome["observation"]["document"]["answers"]
    return answer


def _cases(answer: dict) -> list[dict]:
    return [case for study in answer["result"]["studies"] for case in study["cases"]]


def test_model_job_records_each_max_scale_search_on_the_question_grid(scale_job):
    record = run_jobs([scale_job])[scale_job.row]
    assert record["status"] == "completed", record["issues"]
    assert json.loads(scale_job.output.read_text(encoding="utf-8")) == record
    assert [(q["name"], q["status"]) for q in record["questions"]] == [
        ("most", "answered"),
        ("none", "answered"),
    ]
    most, none = _answer(record, "most"), _answer(record, "none")

    def cut(failure, link):
        return {"failure": failure, "effect": "down", "element": {"link": link}}

    assert [
        (study["name"], [case["causes"] for case in study["cases"]])
        for study in most["result"]["studies"] + none["result"]["studies"]
    ] == [
        ("cut-small", [[], [cut("cut-small", "small")]]),
        ("cut-large", [[], [cut("cut-large", "large")]]),
        ("cut-all", [[], [cut("cut-all", "large"), cut("cut-all", "small")]]),
    ]
    # Offer 4 on links 6 and 4, on the grid of 1/100: the capacities 6+4, 6
    # and 4 fit the scales 5/2, 3/2 and 1; with both links down none fits.
    assert [(case["scale"], case["stop_reason"]) for case in _cases(most)] == [
        ("5/2", "resolution"),
        ("3/2", "resolution"),
        ("5/2", "resolution"),
        (1, "resolution"),
    ]
    assert [(case["scale"], case["stop_reason"]) for case in _cases(none)] == [
        ("5/2", "resolution"),
        (None, "resolution"),
    ]
    assert (most["result"]["scale"], none["result"]["scale"]) == (1, None)

    healthy = _cases(most)[0]
    assert healthy["best_probe"] == 1
    assert [(p["index"], p["scale"], p["outcome"]) for p in healthy["history"]] == [
        (0, "251/100", "infeasible"),
        (1, "5/2", "feasible"),
    ]
    # The next step proves the factor: at 251/100 the offer 10.04 rounds up to
    # 1286 units of 1/128, and the links carry 1280.
    assert healthy["history"][0]["totals"] == {
        "reference_request_units": 1286,
        "delivered_units": 1280,
        "unadmitted_units": 6,
        "source_drop_units": 0,
        "edge_drop_units": 0,
        "reference_shortfall_units": 6,
        "delivery_ratio": "640/643",
        "feasible": False,
    }
    no_scale = _cases(none)[1]
    assert no_scale["best_probe"] is None
    smallest = no_scale["history"][-1]
    # The smallest step asks 4/100, which rounds up to 6 units; nothing is carried.
    assert (smallest["scale"], smallest["outcome"]) == ("1/100", "infeasible")
    assert (
        smallest["totals"]["reference_request_units"],
        smallest["totals"]["delivered_units"],
    ) == (6, 0)


def test_any_change_to_the_search_evidence_stops_reuse(scale_job):
    record = with_wheel_identities(run_jobs([scale_job])[scale_job.row])
    assert run_key(record)

    def changed(change, *, reseal: bool) -> dict:
        copy = deepcopy(record)
        question = copy["questions"][0]
        change(_cases(_answer(copy, "most"))[1])
        if reseal:
            document = question["observation"]["document"]
            question["expected"]["answer_sha256"] = fingerprint(document)
        return copy

    proved = (
        lambda case: case.update(scale=2),
        lambda case: case.update(best_probe=0),
        lambda case: case["history"].pop(),
        lambda case: case["history"][-1]["totals"].update(delivered_units=0),
    )
    for edit in proved:
        # Resealed, NetLab-Model refuses a search that does not prove its factor.
        assert run_key(changed(edit, reseal=True)) is None
    for edit in (
        *proved,
        lambda case: case.update(stop_reason="up_to"),
        lambda case: case["history"][0]["totals"].update(delivered_units=1),
    ):
        # Unsealed, the request digest no longer matches the document.
        assert run_key(changed(edit, reseal=False)) is None


def test_a_scale_prerequisite_is_searched_on_its_question_grid(tmp_path):
    doc = {
        "units": {"resolution": 1 / 4096},
        "network": {
            "nodes": {"A": {}, "B": {}},
            "links": {"ab": {"ends": ["A", "B"], "capacity": 7}},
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
        "demands": {"d": {"source": "A", "destination": "B", "rate": 5}},
        "questions": {
            "bound": {"type": "max_scale", "resolution": 0.01, "demands": "d"},
            "placed": {"type": "placement", "demands": "d", "scale": "bound"},
        },
    }
    coarse = deepcopy(doc)
    coarse["questions"]["bound"]["resolution"] = 0.03
    # Rate 5 on capacity 7 fits 7/5: on the grid of 1/100 that is the factor,
    # on the grid of 3/100 the largest multiple below it is 69/50.
    cases = (("fine", doc, Fraction(7, 5)), ("coarse", coarse, Fraction(69, 50)))
    jobs = [
        ModelJob(row, document, tmp_path / f"{row}.json", names=("placed",), workers=1)
        for row, document, _ in cases
    ]
    records = run_jobs(jobs)
    for row, document, scale in cases:
        model = nm.build_model(document)
        request = nm.ask(model, "bound")
        direct = nm.attach(model, request, run(request, workers=1))
        assert direct.scalar == scale
        record = records[row]
        assert json.loads((tmp_path / f"{row}.json").read_bytes()) == record
        assert [q["name"] for q in record["questions"]] == ["bound", "placed"]
        bound, placed = _answer(record, "bound"), _answer(record, "placed")
        assert Fraction(bound["result"]["scale"]) == scale
        (healthy,) = _cases(bound)
        assert healthy["stop_reason"] == "resolution"
        best = healthy["history"][healthy["best_probe"]]
        assert (Fraction(best["scale"]), best["outcome"]) == (scale, "feasible")
        # The placement offers 5 x scale, rounded up to whole units of 1/4096.
        (case,) = _cases(placed)
        (demand,) = case["demands"]
        offered = ceil(5 * scale * 4096)
        assert (demand["offered_units"], demand["delivered_units"]) == (
            offered,
            offered,
        )
    saved = records["coarse"]
    path = tmp_path / "effective.yaml"
    path.write_text(saved["provenance"]["model"]["document"], encoding="utf-8")
    replay = ModelJob(
        saved["row"],
        path,
        tmp_path / "replay.json",
        names=tuple(saved["settings"]["names"]),
        workers=saved["settings"]["workers"],
    )
    repeated = run_jobs([replay])[replay.row]
    assert [q["observation"] for q in saved["questions"]] == [
        q["observation"] for q in repeated["questions"]
    ]


def test_a_search_that_stops_at_up_to_keeps_its_last_step(scale_job):
    document = deepcopy(scale_job.model)
    document["questions"]["most"]["up_to"] = 2
    record = run_jobs([replace(scale_job, model=document)])[scale_job.row]
    healthy = _cases(_answer(record, "most"))[0]
    # The healthy links carry 10 of the offer 4 x 5/2, but the grid ends at 2.
    assert (healthy["scale"], healthy["stop_reason"]) == (2, "up_to")
    ((probe,),) = [healthy["history"]]
    assert (probe["scale"], probe["outcome"], probe["totals"]["delivered_units"]) == (
        2,
        "feasible",
        8 * 128,
    )


def test_a_search_records_an_offer_out_of_range_without_a_feasible_step(scale_job):
    document = deepcopy(scale_job.model)
    document["questions"]["most"]["resolution"] = 1e30
    record = run_jobs([replace(scale_job, model=document)])[scale_job.row]
    healthy = _cases(_answer(record, "most"))[0]
    (probe,) = healthy["history"]
    assert (healthy["scale"], healthy["stop_reason"], healthy["best_probe"]) == (
        None,
        "offer_range",
        None,
    )
    assert (probe["outcome"], probe["totals"]) == ("range", None)
    refusal = probe["range_refusal"]
    assert refusal["reason"] == "amount"
    assert Fraction(refusal["value"]) == 4 * 10**30
    assert refusal["units"] == 4 * 10**30 * 128
    assert run_key(with_wheel_identities(record))


def _open_scale(tmp_path, **report) -> dict:
    """A scale question whose case without D excuses its only demand, A to D."""
    doc = {
        "network": {
            "nodes": {"A": {}, "B": {}, "D": {}},
            "links": {
                "ad": {"ends": ["A", "D"], "capacity": 6},
                "ab": {"ends": ["A", "B"], "capacity": 4},
            },
        },
        "domains": {
            "net": {"nodes": "**", "forwarding": {"routing": "shortest_paths"}}
        },
        "demands": {"d": {"source": "A", "destination": "D", "rate": 4}},
        "failures": {"lose-d": {"nodes": "D"}, "lose-ab": {"links": "ab"}},
        "questions": {
            "most": {
                "type": "max_scale",
                "resolution": 0.01,
                "demands": "d",
                "failures": ["lose-d", "lose-ab"],
            }
        },
    }
    settings = netlab.readings(report) if report else {}
    job = ModelJob("open", doc, tmp_path / "open.json", workers=1, **settings)
    record = run_jobs([job])["open"]
    assert record["status"] == "completed", record["issues"]
    return record


def test_a_case_where_every_multiple_fits_sets_no_limit(tmp_path):
    record = _open_scale(tmp_path)
    answer = _answer(record, "most")
    lost = answer["result"]["studies"][0]["cases"][1]
    # Without D nothing is asked, so every multiple fits: no scale, no bound.
    assert [lost[key] for key in ("scale", "stop_reason", "bound", "best_probe")] == [
        None,
        "unbounded",
        None,
        None,
    ]
    assert lost["history"] == []
    # Link ad carries 6 of the offer 4: the limited cases fit 3/2.
    assert answer["result"]["scale"] == "3/2"
    assert scale_worst_case(record, "most") == WorstCase(
        "lose-d", [], 0, [], Fraction(3, 2)
    )
    assert max_scale_factor(record, "most") == Fraction(3, 2)
    assert _answer_line(record, record["questions"][0]) == (
        "scale 3/2 (worst: case 0 under lose-d, no failure); "
        "scale 3/2 under lose-d; scale 3/2 under lose-ab"
    )


def test_a_healthy_case_where_every_multiple_fits_has_no_alpha_star(tmp_path):
    report = {
        "metrics": ["alpha_star"],
        "max_scale": "most",
        "max_scale_study": "lose-d",
    }
    record = _open_scale(tmp_path, **report)
    assert netlab.measure(record, report=report)["alpha_star"] == {
        "status": "established",
        "value": Fraction(3, 2),
    }
    # NetLab-Model's document check has no model, so it accepts a healthy case
    # in which every multiple fits; only the demands' rates rule it out.
    (outcome,) = record["questions"]
    document = outcome["observation"]["document"]
    healthy = document["answers"][0]["result"]["studies"][0]["cases"][0]
    del healthy["rows"], healthy["totals"]
    healthy.update(
        scale=None, stop_reason="unbounded", bound=None, best_probe=None, history=[]
    )
    outcome["expected"]["answer_sha256"] = fingerprint(document)
    assert netlab.measure(record, report=report)["alpha_star"] == {
        "status": "not established",
        "reason": "Question 'most' healthy case fits every multiple of its grid; "
        "it has no largest scale",
    }
    # The study then sets no limit; the other study's healthy case is the worst.
    assert _answer_line(record, outcome) == (
        "scale 3/2 (worst: case 0 under lose-ab, no failure); "
        "every multiple fits under lose-d; scale 3/2 under lose-ab"
    )


def test_diamond_search_finds_exact_healthy_bound_and_places_it():
    doc = yaml.safe_load(DIAMOND.read_bytes())
    # Keep an over-capacity probe from rounding back down to 22 units.
    doc["units"]["resolution"] = 1 / 4096
    doc["questions"].update(
        bound={"type": "max_scale", "resolution": 0.01, "demands": "d"},
        scaled={"type": "placement", "demands": "d", "scale": "bound"},
    )
    bound, scaled = run_model(nm.build_model(doc), names="scaled", workers=1).questions
    # Two independent paths carry 11 each for a base offer of 10.
    assert bound.answer.scalar == Fraction(11, 5)
    assert scaled.answer.studies[0].value("delivered", 0) == [22]


def test_timed_snapshot_records_original_case_and_moment(tmp_path):
    doc = _snap(nm.read_model(DIAMOND))
    doc["results"]["snap"]["case"] = {"down": ["ac"]}
    table = nm.build_results(doc)
    job = ModelJob(
        "same", DIAMOND, tmp_path / "row.json", names=("healthy",), workers=1
    )
    original = with_wheel_identities(run_jobs([job])[job.row])
    ids = []
    for moment in (Fraction(3, 2), Fraction(5, 2)):
        study = nm.TimeRunResult(
            context={"case": 3},
            run={"time_unit": "ms"},
            loss=(),
            downtime=(),
            peak=None,
            convergence={},
            events=(),
            tables_at=({"instant": moment, "table": "/snap"},),
        )
        (captured,) = _snapshots(table.results, replace(table, time_runs=(study,)), 0)
        assert captured["case"] == {"down": ["ac"]}
        assert captured["captures"] == [
            {"context": {"case": 3}, "moment": str(moment), "time_unit": "ms"}
        ]
        assert captured["producer"] == "hand"
        record = deepcopy(original)
        record["provenance"]["tables"] = [captured]
        ids.append(run_key(record))
    assert None not in ids and ids[0] != ids[1]


def test_stub_rate_table_and_common_total_survive_publication(tmp_path):
    designs = {"router": _stub(False), "fabric": _stub(True)}
    inputs = (_STUB_RATES, {**_STUB_RATES, "cable": Rate(7, "test rate per cable")})
    job = ModelJob("stub", {}, tmp_path / "stub.json", names=("placement",), workers=1)
    records = []
    for index, rates in enumerate(inputs):
        laws = build_failure_policies(
            {name: nm.build_model(doc) for name, doc in designs.items()},
            _STUB_MODES,
            rates,
            common_modes=("segment", "cable"),
        )
        law = laws["router"]
        doc = {
            **designs["router"],
            "failures": {"mix": law.policy},
            "questions": {
                "placement": {
                    "type": "placement",
                    "demands": "d",
                    "failures": ["mix"],
                    "iterations": 2,
                    "seed": 11,
                },
            },
        }
        output = job.output.with_name(f"stub-{index}.json")
        record = run_jobs(
            [replace(job, model=doc, output=output, failure_laws={"mix": law})]
        )[job.row]
        assert json.loads(output.read_text()) == record
        records.append(record)
        # Cable rate 5 or 7, segment lengths 10+30, eight ports, one device,
        # two cards, and no fabric. Only the peer reaches 101 or 103.
        cable = 5 if index == 0 else 7
        expected = [
            ("segment", 2, 40, 1),
            ("cable", 1, cable, 1),
            ("port", 8, 8, 1),
            ("device", 1, 10, 1),
            ("card", 2, 6, 1),
            ("fabric", 0, 0, 0),
            (None, 0, 32, 0),
        ]
        assert record["status"] == "completed", record["issues"]
        assert record["provenance"]["failure_laws"]["mix"] == {
            "common_total": str(96 + cable),
            "multiplier": 1,
            "rates_sha256": _hash(
                {
                    name: {
                        "frequency": str(row.frequency),
                        "source": row.source,
                        "repair_time": None,
                    }
                    for name, row in rates.items()
                }
            ),
            "modes": [
                dict(name=name, pool_size=pool, weight=str(weight), take=take)
                for name, pool, weight, take in expected
            ],
        }
        assert record["questions"][0]["failure_seeds"] == [11]
    a, b = (with_wheel_identities(record) for record in records)
    assert run_key(a) and run_key(b) and run_key(a) != run_key(b)
    changed = deepcopy(a)
    changed["provenance"]["failure_laws"]["mix"]["rates_sha256"] = b["provenance"][
        "failure_laws"
    ]["mix"]["rates_sha256"]
    assert run_key(a) != run_key(changed)


def _add_capacity(model, *, delta, adjustment):
    doc = nm.model_document(model)
    doc["network"]["links"]["ab"]["capacity"] += delta + int(adjustment)
    return nm.build_model(doc)


def test_build_record_hashes_effective_document_and_preserves_steps(tmp_path):
    from netlab_topogen import Step

    doc = {
        "network": {
            "nodes": {"A": {}, "B": {}},
            "links": {"ab": {"ends": ["A", "B"], "capacity": 5}},
        },
        "units": {"resolution": 1},
        "questions": {
            "capacity": {"type": "max_flow", "source": "A", "destination": "B"}
        },
    }
    source = tmp_path / "source.yaml"
    source.write_text(yaml.safe_dump(doc))
    adjustment = tmp_path / "adjustment.txt"
    adjustment.write_bytes(b"2\n")
    job = ModelJob(
        "more",
        source,
        tmp_path / "more.json",
        coordinates={"design": "larger", "seed": 7},
        metrics={"capacity": "1"},
    )
    record = run_pipeline(
        [(job, [{"add": {"delta": 1, "adjustment": adjustment}}])],
        steps={
            "add": Step(_add_capacity, writes=("network.links",), files=("adjustment",))
        },
    )[job.row]
    assert json.loads(job.output.read_text()) == record
    assert record["coordinates"] == {"design": "larger", "seed": 7}
    assert record["provenance"]["metrics"] == {"capacity": "1"}
    packages = record["provenance"]["packages"]
    assert set(packages) == {
        "netlab",
        "netlab-model",
        "ngraph",
        "netgraph-core",
        "netlab-topogen",
    }
    for package, identity in packages.items():
        assert identity["version"] == version(package)
        assert identity.get("reuse_refusal") or len(identity["record_sha256"]) == 64
    model = record["provenance"]["model"]
    assert (
        model["sha256"]
        == "sha256:" + hashlib.sha256(model["document"].encode()).hexdigest()
    )
    assert yaml.safe_load(model["document"])["network"]["links"]["ab"]["capacity"] == 8
    assert model["view_digest"] != nm.view_digest(nm.read_model(source))
    assert record["build"]["input_files"] == [
        {
            "kind": "model",
            "path": str(source),
            "sha256": "sha256:" + hashlib.sha256(source.read_bytes()).hexdigest(),
        }
    ]
    (step,) = record["build"]["steps"]
    assert step["name"] == "add" and step["parameters"] == {"delta": 1}
    assert step["input_digests"] == {
        "adjustment": "sha256:" + hashlib.sha256(b"2\n").hexdigest()
    }
    assert step["output_digest"] == model["sha256"]
    assert (
        step["input_digest"]
        == "sha256:"
        + hashlib.sha256(nm.write_model(nm.read_model(source)).encode()).hexdigest()
    )
    (question,) = record["questions"]
    (case,) = _cases(_answer(record, question["name"]))
    assert [pair["result"]["delivered_units"] for pair in case["pairs"]] == [8]
    assert 0 <= step["duration"] <= record["build"]["duration"]
    assert 0 <= question["duration"] <= record["duration"]
    record = _publish(job, with_wheel_identities(record))
    key = record["reuse_key"]
    assert json.loads(job.output.read_text(encoding="utf-8")) == record
    changed = deepcopy(record)
    changed["build"]["steps"][0]["duration"] = 3
    changed["questions"][0]["duration"] = 5
    assert run_key(changed) == key
    changed["settings"]["workers"] += 1
    assert run_key(changed) != key


def test_record_keys_hash_file_contents_and_require_known_package_identity(tmp_path):
    source = tmp_path / "source.yaml"
    source.write_bytes(DIAMOND.read_bytes())
    job = ModelJob("same", source, tmp_path / "row.json", names=("healthy",), workers=1)
    before = run_jobs([job])[job.row]
    source.write_bytes(source.read_bytes() + b"# Same model, different bytes.\n")
    after = run_jobs([job])[job.row]
    assert _deliveries(before, "healthy") == _deliveries(after, "healthy") == [10]
    a, b = before["provenance"], after["provenance"]
    assert a["model"] == b["model"]
    assert b["input_files"] == [
        {
            "kind": "model",
            "path": str(source),
            "sha256": "sha256:" + hashlib.sha256(source.read_bytes()).hexdigest(),
        }
    ]
    before, after = with_wheel_identities(before), with_wheel_identities(after)
    assert run_key(before) and run_key(after) and run_key(before) != run_key(after)
    changed = deepcopy(after)
    changed["provenance"]["packages"]["ngraph"]["record_sha256"] = "1" * 64
    assert run_key(changed) != run_key(after)
    changed["provenance"]["packages"]["ngraph"]["record_sha256"] = None
    assert run_key(changed) is None


def test_reuse_key_rejects_modified_and_partial_records(tmp_path):
    job = ModelJob("row", DIAMOND, tmp_path / "row.json", names=("stale",), workers=1)
    record = run_jobs([job])[job.row]
    record = _publish(job, with_wheel_identities(record))
    key = record["reuse_key"]
    assert key and _deliveries(record, "stale") == [10, 5]
    _, cut = _cases(_answer(record, "stale"))
    cut["demands"][0]["delivered_units"] = 0
    assert run_key(record) is None
    cut["demands"][0]["delivered_units"] = 5
    assert run_key(record) == key
    cut.pop("rows")
    assert run_key(record) is None


def test_legacy_static_case_does_not_pass_the_reuse_checks(tmp_path):
    job = ModelJob("row", DIAMOND, tmp_path / "row.json", names=("stale",), workers=1)
    record = with_wheel_identities(run_jobs([job])[job.row])
    assert run_key(record)
    _, case = _cases(_answer(record, "stale"))
    case.pop("drop")
    case.pop("circuits")
    case.update(
        down={"nodes": [], "links": [2], "drop_nodes": [], "drop_links": []},
        down_edges=[],
        drop_edges=[],
        down_circuits=[],
        causes=[["cut-bd", "bd"]],
    )
    assert run_key(record) is None


def test_unknown_selection_is_a_located_refusal_in_both_records(tmp_path):
    model = nm.read_model(DIAMOND)
    typed = run_model(model, names="absent")
    assert typed.questions == () and typed.refusals
    (refused,) = typed.refusals
    job = ModelJob("no", DIAMOND, tmp_path / "no.json", names=("absent",), workers=1)
    record = run_jobs([job])[job.row]
    assert record["status"] == "refused" and record["reuse_key"] is None
    assert record["issues"][0]["rule"] == refused.rule
    assert "absent" in record["issues"][0]["message"]
    assert record["issues"][0]["places"]
