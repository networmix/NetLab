"""One witness for each way a plausible run record can describe the wrong result."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
from importlib.metadata import version
from math import ceil
from pathlib import Path

import netlab_model as nm
import pytest
import yaml
from ngraph.frontend import run

import netlab
from netlab import PublicationError, StaticSelection, read_run
from netlab.artifacts import fingerprint
from netlab.failure_law import Rate, build_failure_policies
from netlab.jobs import ModelJob, _publish, _snapshots, run_jobs
from netlab.metrics.model import WorstCase, max_scale_factor, scale_worst_case
from netlab.results import _issue
from tests.record_samples import answer_text, with_wheel_identities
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
    doc["maintenance"] = {"upgrade": {"select": select, "phases": [{"drain": drain}]}}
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
    run_jobs([replace(job, results=(left,))])
    run_jobs([replace(other, results=(right,))])
    a = json.loads(job.output.read_text())
    b = json.loads(other.output.read_text())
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
    run_jobs([replay])
    repeated = json.loads(replay.output.read_text())
    assert _deliveries(repeated, "replay") == [10, 0]
    assert a["questions"][0]["observation"] == repeated["questions"][0]["observation"]
    first, second = (
        _publish(job, with_wheel_identities(a)),
        _publish(other, with_wheel_identities(b)),
    )
    assert first.reuse_key and second.reuse_key and first.reuse_key != second.reuse_key
    assert read_run(job.output).reuse_key == first.reuse_key
    assert read_run(other.output).reuse_key == second.reuse_key

    changed = json.loads(other.output.read_text())
    changed["provenance"]["tables"][0]["content"] = tables[0]["content"]
    other.output.write_text(json.dumps(changed))
    with pytest.raises(
        ValueError,
        match=r"provenance.tables\[0\].content does not match content_sha256",
    ):
        read_run(other.output)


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
    result = run_jobs([scale_job])[scale_job.row]
    record = json.loads(scale_job.output.read_text())
    assert result.status == record["status"] == "completed", result.issues
    assert list(result) == ["most", "none"]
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
    run_jobs([scale_job])
    eligible = with_wheel_identities(json.loads(scale_job.output.read_text()))
    assert _publish(scale_job, eligible).reuse_key
    record = json.loads(scale_job.output.read_text())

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
        scale_job.output.write_text(json.dumps(changed(edit, reseal=True)))
        with pytest.raises(ValueError, match="Question 'most': answers "):
            read_run(scale_job.output)
    for edit in (
        *proved,
        lambda case: case.update(stop_reason="up_to"),
        lambda case: case["history"][0]["totals"].update(delivered_units=1),
    ):
        # Unsealed, the request digest no longer matches the document.
        scale_job.output.write_text(json.dumps(changed(edit, reseal=False)))
        with pytest.raises(
            ValueError, match="Question 'most': (answers |observation.document)"
        ):
            read_run(scale_job.output)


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
        record = json.loads((tmp_path / f"{row}.json").read_bytes())
        assert list(records[row]) == ["bound", "placed"]
        assert [q["name"] for q in record["questions"]] == ["bound", "placed"]
        bound, placed = _answer(record, "bound"), _answer(record, "placed")
        assert Fraction(bound["result"]["scale"]) == scale
        (healthy,) = _cases(bound)
        assert healthy["stop_reason"] == "resolution"
        best = healthy["history"][healthy["best_probe"]]
        assert (Fraction(best["scale"]), best["outcome"]) == (scale, "feasible")
        # The placement offers 5 x scale, rounded up to whole units of 1/4096.
        (case,) = _cases(placed)
        (demand,) = nm.unfold_case(placed, 0, case["index"])["demands"]
        offered = ceil(5 * scale * 4096)
        assert (demand["offered_units"], demand["delivered_units"]) == (
            offered,
            offered,
        )
    saved = json.loads((tmp_path / "coarse.json").read_text())
    path = tmp_path / "effective.yaml"
    path.write_text(saved["provenance"]["model"]["document"], encoding="utf-8")
    replay = ModelJob(
        saved["row"],
        path,
        tmp_path / "replay.json",
        names=tuple(saved["settings"]["names"]),
        workers=saved["settings"]["workers"],
    )
    run_jobs([replay])
    repeated = json.loads(replay.output.read_text())
    assert [q["observation"] for q in saved["questions"]] == [
        q["observation"] for q in repeated["questions"]
    ]


def test_a_search_that_stops_at_up_to_keeps_its_last_step(scale_job):
    document = deepcopy(scale_job.model)
    document["questions"]["most"]["up_to"] = 2
    run_jobs([replace(scale_job, model=document)])
    record = json.loads(scale_job.output.read_text())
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
    run_jobs([replace(scale_job, model=document)])
    record = json.loads(scale_job.output.read_text())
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
    assert _publish(scale_job, with_wheel_identities(record)).reuse_key
    reopened = read_run(scale_job.output)
    case = reopened["most"].cases[0]
    reason = "The offer exceeds the supported range before a feasible scale is found"
    with pytest.raises(ValueError, match=reason):
        reopened.loads_of(case)
    assert (
        netlab.measure(
            reopened,
            report={
                "metrics": ["alpha_star"],
                "max_scale": "most",
                "max_scale_study": "cut-small",
            },
        )["alpha_star"]["reason"]
        == reason
    )


def _open_scale_model():
    """A scale question whose case without D excuses its only demand, A to D."""
    return {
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


def _open_scale(tmp_path, **report):
    doc = _open_scale_model()
    settings = netlab.readings(report) if report else {}
    job = ModelJob("open", doc, tmp_path / "open.json", workers=1, **settings)
    record = run_jobs([job])["open"]
    assert record.status == "completed", record.issues
    return record


def _mixed_scale_model():
    model = _open_scale_model()
    model["network"]["links"]["ad"].update(capacity=2, metric=3)
    model["network"]["links"]["ab"]["metric"] = 1
    model["network"]["links"]["bd"] = {
        "ends": ["B", "D"],
        "capacity": 4,
        "metric": 1,
    }
    model["failures"] = {"either": {"nodes": ["B", "D"], "any": 1}}
    model["questions"]["most"]["failures"] = "either"
    return model


def test_unbounded_failure_leaves_the_worst_finite_loads_and_names_its_case(tmp_path):
    from netlab.views import ScreenStudy, study_view

    job = ModelJob(
        "mixed", _mixed_scale_model(), tmp_path / "mixed.run.json", workers=1
    )
    run_jobs([job])
    record = read_run(job.output)
    healthy, limited, unbounded = record["most"].cases
    assert (healthy.scale, limited.scale, unbounded.scale) == (1, Fraction(1, 2), None)
    assert limited.has_loads
    assert unbounded.stop_reason == "unbounded"
    assert (
        "case 2, node D down: every scale is feasible, no demand is left under it"
        in answer_text(record, "most")
    )
    study = ScreenStudy.from_runs([record])
    result = study_view(study, selection={"question": "most", "study": "either"})
    (variant,) = result["variants"]
    scale = variant["values"]["scale"]
    assert scale["value"]["exact"] == "1/2"
    (point,) = scale["case_coverage"]
    assert (point["used"], point["total"], point["weight_share"]["exact"]) == (
        1,
        2,
        "1/2",
    )


def test_scale_case_before_address_keeps_its_own_traffic_and_failure(tmp_path):
    from netlab.views import RunExplorer

    job = ModelJob(
        "mixed", _mixed_scale_model(), tmp_path / "mixed.run.json", workers=1
    )
    run_jobs([job])
    explorer = RunExplorer(read_run(job.output))

    moment = explorer.failure_moment("most", case=1, at="before")
    (destination,) = moment["nodes"]
    assert (destination["node"], destination["offered"]) == ("D", 2)

    for case in (1, 2):
        assert not explorer.failure("most", case=case)["has_before"]
        assert explorer.failure("most", case=case)["reference"] is None
        before = explorer.failure_moment("most", case=case, at="before", loads=True)
        after = explorer.failure_moment("most", case=case, at="after", loads=True)
        assert before == after
        assert after["reference"] is None

    healthy = explorer.failure("most")
    assert healthy["is_healthy"]
    assert healthy["scale"]["factor"]["exact"] == "1/1"
    assert not healthy["has_before"]
    reference = explorer.failure_moment("most", at="before", loads=True)
    (destination,) = reference["nodes"]
    assert (destination["node"], destination["offered"]) == ("D", 4)
    assert reference["loads"]


def test_a_case_where_every_multiple_fits_sets_no_limit(tmp_path):
    record = _open_scale(tmp_path)
    answer = _answer(json.loads((tmp_path / "open.json").read_text()), "most")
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
        "lose-d", [], 0, [], Fraction(3, 2), "resolution"
    )
    assert max_scale_factor(record, "most") == Fraction(3, 2)
    assert answer_text(record, "most") == [
        "scale 1.5 (worst: case 0 under lose-d, no failure) · "
        "bottleneck proof: D, in, 1 corridor",
        "6 Gb/s of capacity, 6.04004 needed at 1.51",
        "under lose-d: scale 1.5",
        "case 1 under lose-d, node D down: every scale is feasible, no demand is left under it",
        "under lose-ab: scale 1.5",
    ]


def test_unbounded_scale_has_a_reason_and_opens_its_case(tmp_path):
    import csv
    from io import StringIO

    from netlab.views import (
        RunExplorer,
        ScreenStudy,
        case_screen_view,
        case_view,
        table_view,
    )

    record = _open_scale(tmp_path)
    (lost,) = (case for case in record["most"].cases if case.stop_reason == "unbounded")
    reason = "Every scale is feasible for this case: no demand is left under it"
    with pytest.raises(ValueError, match=reason):
        record.loads_of(lost)
    with pytest.raises(ValueError, match=reason):
        _ = lost.loads
    sdk_scale = case_view(record["most"], 1)["scale"]["value"]
    assert (sdk_scale["factor"], sdk_scale["text"]) == (None, reason)
    (reading,) = netlab.answer_readings(record["most"], studies={"lose-d"})
    assert (
        "case 1, node D down: every scale is feasible, no demand is left under it"
        in reading["note"]
    )
    explorer = RunExplorer(record)
    failure = explorer.failure("most", study=0, case=1)
    assert failure["case"] == 1
    assert failure["scale"]["factor"] is None
    assert failure["scale"]["text"] == reason
    study = ScreenStudy.from_runs([record])
    for loads in (False, True):
        cli = case_screen_view(
            study,
            ref={
                "record_revision": record.content_sha256,
                "question": "most",
                "study_index": 0,
                "case_index": 1,
            },
            load=lambda _: record,
            loads=loads,
        )
        assert cli["loads"]["message"] == reason
        view = explorer.failure_moment("most", study=0, case=1, at="after", loads=loads)
        assert not view["can_compute_loads"]
        assert view["no_loads_reason"] == failure["scale"]["stop"]
        assert view["no_loads_reason"]["message"] == reason
    selection = {"question": "most", "study": "lose-d", "state": []}
    table = table_view(study, selection=selection, table="cases")
    (case,) = (row for row in table["rows"] if row["case"] == 1)
    assert case["scale"]["message"] == reason
    assert "exact" not in case["scale"]
    exported = table_view(study, selection=selection, table="cases", format="csv")
    assert isinstance(exported, str)
    (row,) = (row for row in csv.DictReader(StringIO(exported)) if row["case"] == "1")
    assert (row["scale"], row["scale reason"]) == ("", reason)


def test_unbounded_scales_do_not_supply_a_point_to_the_median(tmp_path):
    from netlab.views import ScreenStudy, study_view

    jobs = []
    for seed, capacity in enumerate((6, 8, 10)):
        model = _open_scale_model()
        model["network"]["links"]["ad"]["capacity"] = capacity
        model["failures"]["lose-d"] = (
            {
                "modes": [
                    {"weight": 1, "failures": [{"nodes": "B"}]},
                    {"weight": 3, "failures": [{"nodes": "D"}]},
                ]
            }
            if seed < 2
            else {"nodes": "D"}
        )
        jobs.append(
            ModelJob(
                f"seed-{seed}",
                model,
                tmp_path / f"{seed}.run.json",
                workers=1,
                coordinates={"design": "one", "seed": seed},
            )
        )
    run_jobs(jobs)
    study = ScreenStudy.from_runs(
        [read_run(job.output) for job in jobs], report={"axis": "design"}
    )
    selection = {"question": "most", "study": "lose-d", "state": []}
    view = study_view(study, selection=selection)
    (variant,) = view["variants"]
    scale = variant["values"]["scale"]
    assert scale["value"]["exact"] == "7/4"
    assert (scale["points"]["used"], scale["points"]["total"]) == (2, 3)
    assert [
        (point["used"], point["total"], point["weight_share"]["exact"])
        for point in scale["case_coverage"]
    ] == [(1, 2, "1/4"), (1, 2, "1/4"), (0, 1, "0/1")]

    without_d = study_view(study, selection={**selection, "seeds": [2]})
    (variant,) = without_d["variants"]
    scale = variant["values"]["scale"]["value"]
    assert "exact" not in scale
    assert (
        scale["message"]
        == "Every scale is feasible for this case: no demand is left under it"
    )


def test_a_gate_can_use_the_measured_limit_as_a_literal(tmp_path):
    from netlab.simulation import _make_gate

    GateRequest = pytest.importorskip("netlab_sim.frontend").GateRequest
    document = _open_scale_model()
    document["units"] = {"time": "s"}
    document["rules"] = [
        {"nodes": "**", "set": {"detection_time": 0, "fib_update_time": 0}}
    ]
    domain = document["domains"]["net"]
    domain["spf_delay"] = 0
    domain["forwarding"]["admission"] = "none"
    document["maintenance"] = {
        "swap": {
            "duration": 4,
            "phases": [{"effect": "down"}],
            "max_parallel": 1,
            "gate": ["safe"],
        },
    }
    document["campaigns"] = {
        "up": {
            "select": {"links": "ab"},
            "set": {"capacity": 10},
            "start": 0,
            "stages": [{"first": "100%", "order": ["name"]}],
            "via": ["swap"],
        },
    }
    document["questions"].update(
        safe={
            "questions": {
                "fits": {
                    "type": "placement",
                    "demands": "d",
                    "scale": "/most",
                    "max_loss": 0,
                }
            }
        },
        timed={
            "type": "loss_over_time",
            "demands": "d",
            "horizon": 100,
            "campaigns": ["up"],
        },
    )
    with pytest.raises(nm.Refused, match="scale from another question"):
        nm.build_model(document)
    record = _open_scale(tmp_path)
    factor = max_scale_factor(record, "most")
    assert factor == Fraction(3, 2)
    document["questions"]["safe"]["questions"]["fits"]["scale"] = float(factor)
    model = nm.build_model(document)
    timed = nm.ask(model, "timed")
    (plan,) = timed.time.maintenance
    (task,) = plan.tasks
    (row,) = map(int, model.links.rows(("ad",)))
    gate = _make_gate(timed, {}, answers={}, results=None, workers=1)

    def losses(capacity):
        state = nm.TimeCaseResolver(model).resolve(
            (), tasks=((task, 0),), capacities=((row, capacity),)
        )
        at = Fraction(0)
        checks = gate(GateRequest(plan.gate, at, state, (), task, ((at, state),)))
        return [v["value"] for check in checks for v in check["violations"]]

    assert losses(6) == []
    assert losses(4) == [2]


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
    path = tmp_path / "open.json"
    wire = json.loads(path.read_text())
    (outcome,) = wire["questions"]
    document = outcome["observation"]["document"]
    healthy = document["answers"][0]["result"]["studies"][0]["cases"][0]
    del healthy["rows"], healthy["totals"], healthy["scopes"]
    healthy.update(
        scale=None,
        stop_reason="unbounded",
        bound=None,
        best_probe=None,
        history=[],
    )
    outcome["expected"]["answer_sha256"] = fingerprint(document)
    del wire["content_sha256"]
    wire["content_sha256"] = fingerprint(wire)
    path.write_text(json.dumps(wire))
    record = read_run(path)
    assert netlab.measure(record, report=report)["alpha_star"] == {
        "status": "not established",
        "reason": "The search found no upper limit",
    }
    # The study then sets no limit; the other study's healthy case is the worst.
    offset = len([c for c in record["most"].cases if c.study == "lose-d"])
    assert answer_text(record, "most") == [
        f"scale 1.5 (worst: case {offset} under lose-ab, no failure)",
        "case 0 under lose-d, no failure: the search found no upper limit",
        "case 1 under lose-d, node D down: every scale is feasible, no demand is left under it",
        "under lose-ab: scale 1.5",
    ]


def test_diamond_search_finds_exact_healthy_bound_and_places_it():
    doc = yaml.safe_load(DIAMOND.read_bytes())
    # Keep an over-capacity probe from rounding back down to 22 units.
    doc["units"]["resolution"] = 1 / 4096
    doc["questions"].update(
        bound={"type": "max_scale", "resolution": 0.01, "demands": "d"},
        scaled={"type": "placement", "demands": "d", "scale": "bound"},
    )
    result = netlab.run(nm.build_model(doc), names="/scaled", workers=1)
    assert tuple(result) == ("bound", "scaled")
    bound, scaled = result["bound"], result["scaled"]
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
    run_jobs([job])
    original = with_wheel_identities(json.loads(job.output.read_text()))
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
        record["provenance"]["results_count"] = 1
        record["provenance"]["tables"] = [captured]
        ids.append(_publish(job, record).reuse_key)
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
        result = run_jobs(
            [replace(job, model=doc, output=output, failure_laws={"mix": law})]
        )[job.row]
        record = json.loads(output.read_text())
        assert result.status == record["status"]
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
    keys = [_publish(job, record).reuse_key for record in (deepcopy(a), deepcopy(b))]
    assert all(keys) and keys[0] != keys[1]
    changed = deepcopy(a)
    changed["provenance"]["failure_laws"]["mix"]["rates_sha256"] = b["provenance"][
        "failure_laws"
    ]["mix"]["rates_sha256"]
    assert keys[0] != _publish(job, changed).reuse_key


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
        recipe=({"add": {"delta": 1, "adjustment": adjustment}},),
    )
    result = run_jobs(
        [job],
        steps={
            "add": Step(_add_capacity, writes=("network.links",), files=("adjustment",))
        },
    )[job.row]
    record = json.loads(job.output.read_text())
    assert result.coordinates == record["coordinates"]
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
        },
        {
            "kind": "step",
            "path": str(adjustment),
            "step": 0,
            "parameter": "adjustment",
            "sha256": "sha256:" + hashlib.sha256(adjustment.read_bytes()).hexdigest(),
        },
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
        + hashlib.sha256(
            nm.write_model(nm.read_model(source), compact=True).encode()
        ).hexdigest()
    )
    (question,) = record["questions"]
    (case,) = _cases(_answer(record, question["name"]))
    assert [pair["result"]["delivered_units"] for pair in case["pairs"]] == [8]
    assert 0 <= step["duration"] <= record["build"]["duration"]
    assert 0 <= question["duration"] <= record["duration"]
    installed = _publish(job, with_wheel_identities(record))
    key = installed.reuse_key
    assert key and read_run(job.output).reuse_key == key
    previous = job.output.read_bytes()
    for damage, problem in (
        ("steps", "missing build steps"),
        ("binding", "step bindings"),
    ):
        invalid = json.loads(previous)
        if damage == "steps":
            invalid["build"]["steps"] = []
        else:
            invalid["build"]["input_files"][1]["sha256"] = "sha256:" + "0" * 64
        with pytest.raises(ValueError, match=problem):
            _publish(job, invalid)
        assert job.output.read_bytes() == previous
    changed = json.loads(job.output.read_text())
    changed["build"]["steps"][0]["duration"] = 3
    changed["questions"][0]["duration"] = 5
    assert _publish(job, changed).reuse_key == key
    changed["settings"]["workers"] += 1
    assert _publish(job, changed).reuse_key == key
    changed["settings"]["timeout"] = 60
    assert _publish(job, changed).reuse_key != key


def test_record_keys_hash_file_contents_and_require_known_package_identity(tmp_path):
    source = tmp_path / "source.yaml"
    source.write_bytes(DIAMOND.read_bytes())
    job = ModelJob("same", source, tmp_path / "row.json", names=("healthy",), workers=1)
    run_jobs([job])
    before = json.loads(job.output.read_text())
    source.write_bytes(source.read_bytes() + b"# Same model, different bytes.\n")
    run_jobs([job], overwrite=True)
    after = json.loads(job.output.read_text())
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
    first, second = (_publish(job, item).reuse_key for item in (before, after))
    assert first and second and first != second
    changed = deepcopy(after)
    changed["provenance"]["packages"]["ngraph"]["record_sha256"] = "1" * 64
    assert _publish(job, changed).reuse_key != second
    changed["provenance"]["packages"]["ngraph"]["record_sha256"] = None
    assert _publish(job, changed).reuse_key is None


def test_the_number_of_threads_does_not_change_the_reuse_key(tmp_path):
    job = ModelJob("row", DIAMOND, tmp_path / "row.json", names=("stale",))
    keys = {}
    for workers, timeout in ((1, None), (3, None), (3, 60)):
        run_jobs([replace(job, workers=workers, timeout=timeout)], overwrite=True)
        record = with_wheel_identities(json.loads(job.output.read_text()))
        keys[workers, timeout] = _publish(job, record).reuse_key
        assert read_run(job.output).workers == workers
    assert keys[1, None] and keys[1, None] == keys[3, None] != keys[3, 60]


def test_reuse_key_rejects_modified_and_partial_records(tmp_path):
    job = ModelJob("row", DIAMOND, tmp_path / "row.json", names=("stale",), workers=1)
    run_jobs([job])
    raw = json.loads(job.output.read_text())
    key = _publish(job, with_wheel_identities(raw)).reuse_key
    previous = job.output.read_bytes()
    record = json.loads(previous)
    assert key and _deliveries(record, "stale") == [10, 5]
    _, cut = _cases(_answer(record, "stale"))
    cut["readings"]["demand.delivered_units"]["values"][0] = 0
    job.output.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Question 'stale': answers "):
        read_run(job.output)
    cut["readings"]["demand.delivered_units"]["values"][0] = 5
    job.output.write_text(json.dumps(record))
    assert read_run(job.output).reuse_key == key
    cut["readings"].pop("leaf.offered_units")
    job.output.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Question 'stale': answers "):
        read_run(job.output)
    refused = run_jobs([replace(job, names="absent")], overwrite=True)[job.row]
    assert refused.status == "refused" and refused.reuse_key is None
    assert read_run(job.output).status == "refused"
    assert job.output.read_bytes() != previous


def test_incomplete_static_case_does_not_pass_the_reuse_checks(tmp_path):
    job = ModelJob("row", DIAMOND, tmp_path / "row.json", names=("stale",), workers=1)
    run_jobs([job])
    record = with_wheel_identities(json.loads(job.output.read_text()))
    assert _publish(job, record).reuse_key
    _, case = _cases(_answer(record, "stale"))
    case.pop("drop")
    job.output.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Question 'stale': answers "):
        read_run(job.output)


def test_unknown_selection_is_a_located_refusal_in_both_records(tmp_path):
    model = nm.read_model(DIAMOND)
    typed = netlab.run(model, names="absent")
    assert list(typed) == [] and typed.issues
    (refused,) = typed.issues
    job = ModelJob("no", DIAMOND, tmp_path / "no.json", names=("absent",), workers=1)
    record = run_jobs([job])[job.row]
    assert record.status == "refused" and record.reuse_key is None
    assert record.issues[0]["rule"] == refused["rule"]
    assert "absent" in record.issues[0]["message"]
    assert record.issues[0]["places"]


def _write_resealed(path, record):
    record.pop("content_sha256", None)
    record["reuse_key"] = None
    record["content_sha256"] = _hash(record)
    path.write_text(json.dumps(record))


@pytest.mark.parametrize("invalid_key", [True, False])
def test_invalid_boolean_model_key_refuses_only_its_row(tmp_path, invalid_key):
    authored = tmp_path / "bad.yaml"
    doc = yaml.safe_load(DIAMOND.read_text())
    inline = {**doc, "questions": {**doc["questions"], invalid_key: {}}}
    text = yaml.safe_dump(inline, sort_keys=False)
    authored.write_text(text)
    line_number, line = next(
        (number, line)
        for number, line in enumerate(text.splitlines(), start=1)
        if line.startswith(f"  {str(invalid_key).lower()}:")
    )
    jobs = tuple(
        ModelJob(name, source, tmp_path / f"{name}.json", names="healthy", workers=1)
        for name, source in (
            ("bad-file", authored),
            ("bad-inline", inline),
            ("good", DIAMOND),
        )
    )
    batch = run_jobs(jobs, processes=2)
    for job in jobs[:2]:
        run = read_run(job.output)
        assert run.status == batch[job.row].status == "refused"
        assert run.issues == batch[job.row].issues
        (issue,) = run.issues
        assert issue["rule"] == "invalid-name" and str(invalid_key) in issue["message"]
        (place,) = issue["places"]
        assert place["key_path"][:-1] == ["questions"]
        assert place["key_path"][-1] is invalid_key
        assert batch[job.row].issues[0]["places"][0]["key_path"][-1] is invalid_key
        if job.row == "bad-file":
            assert place["source"] == str(authored)
            assert (place["line"], place["column"]) == (
                line_number,
                line.index("{") + 1,
            )
    for result in (batch["good"], read_run(jobs[-1].output)):
        assert result["healthy"].cases[0].delivered["d"].amount == 10


def test_nested_boolean_keys_keep_the_full_invalid_yaml_path(tmp_path):
    authored = tmp_path / "nested.yaml"
    authored.write_text("questions:\n  true:\n    false: {}\n")
    job = ModelJob("nested", authored, tmp_path / "nested.json", workers=1)
    batch = run_jobs((job,))
    run = read_run(job.output)
    assert run.status == "refused" and run.issues == batch["nested"].issues
    (inner_issue,) = [issue for issue in run.issues if "False" in issue["message"]]
    (nested,) = inner_issue["places"]
    assert nested["line"] == 3
    field, outer, inner = nested["key_path"]
    assert field == "questions" and outer is True and inner is False


@pytest.mark.parametrize(
    ("rule", "unsupported"),
    [
        ("address", True),
        ("address", False),
        ("invalid-name", None),
        ("invalid-name", float("inf")),
        ("invalid-name", nm.Index(-1)),
    ],
)
def test_diagnostic_keeps_only_the_representable_path_prefix(rule, unsupported):
    place = nm.Place(
        "input.yaml", 3, 5, ("model", 1, 1.5, nm.Index(2), unsupported, "leaf")
    )
    issue = _issue(nm.Refusal(rule, "Invalid key in the document", (place,)))
    assert issue["places"] == [
        {
            "source": "input.yaml",
            "line": 3,
            "column": 5,
            "key_path": ["model", 1, 1.5, {"position": 2}],
        }
    ]


def test_resealed_partial_record_checks_places_and_provenance(tmp_path):
    job = ModelJob("no", DIAMOND, tmp_path / "no.json", names="absent", workers=1)
    run_jobs((job,))
    saved = json.loads(job.output.read_text())
    assert read_run(job.output).input_files[0]["path"] == str(DIAMOND)
    candidate = tmp_path / "candidate.json"
    for rule, fields in (
        ("address", {"column": -4}),
        ("address", {"key_path": [{"position": -1}]}),
        ("address", {"key_path": [True]}),
        ("address", {"key_path": [False, "leaf"]}),
        ("invalid-name", {"key_path": [{"position": True}]}),
    ):
        broken = deepcopy(saved)
        broken["issues"][0]["rule"] = rule
        broken["issues"][0]["places"][0].update(fields)
        _write_resealed(candidate, broken)
        with pytest.raises(ValueError, match=r"issues\[0\]"):
            read_run(candidate)
    broken = deepcopy(saved)
    broken["provenance"]["input_files"] = 1
    _write_resealed(candidate, broken)
    with pytest.raises(ValueError, match="provenance.input_files"):
        read_run(candidate)
    reduced = deepcopy(saved)
    del reduced["provenance"]
    _write_resealed(candidate, reduced)
    with pytest.raises(ValueError, match="source header does not match"):
        read_run(candidate)
    reduced["source"] = None
    _write_resealed(candidate, reduced)
    assert read_run(candidate).input_files == ()


def test_resealed_record_requires_requested_readings_at_their_actual_locations(
    tmp_path,
):
    job = ModelJob(
        "readings",
        DIAMOND,
        tmp_path / "readings.json",
        names="healthy",
        workers=1,
        outputs=StaticSelection(
            loads=True,
            residual=True,
            edge_reservations=True,
            min_cut=True,
            plan=True,
            by_source=True,
            by_tunnel=True,
            drops_by_edge=True,
        ),
    )
    run_jobs((job,))
    assert read_run(job.output)["healthy"].cases[0].delivered["d"].amount == 10
    saved = json.loads(job.output.read_text())
    candidate = tmp_path / "candidate.json"
    for field in (
        "case.residual",
        "leaf.residual",
        "leaf.min_cut",
        "leaf.edge_reservations",
        "delivery.plan",
        "delivery.by_source",
        "delivery.by_tunnel",
        "delivery.edge_drops",
        "loads",
    ):
        broken = deepcopy(saved)
        (question,) = broken["questions"]
        document = question["observation"]["document"]
        owner = document["answers"][0]["result"]["studies"][0]["cases"][0]
        if field == "loads":
            del owner["scopes"][0]["loads"]
        else:
            owner["readings"][field] = {"unavailable": "not_recorded"}
        question["expected"]["answer_sha256"] = _hash(document)
        _write_resealed(candidate, broken)
        with pytest.raises(ValueError, match=field.rpartition(".")[2]):
            read_run(candidate)
    broken = deepcopy(saved)
    del broken["settings"]["outputs"]["plan"]
    _write_resealed(candidate, broken)
    with pytest.raises(ValueError, match="plan"):
        read_run(candidate)
    previous = job.output.read_bytes()
    with pytest.raises(PublicationError, match="plan"):
        _publish(job, broken)
    assert job.output.read_bytes() == previous


def test_same_path_replacement_breaks_plan_binding_but_preserves_the_saved_run(
    tmp_path,
):
    model = yaml.safe_load(DIAMOND.read_text())
    model["questions"]["send"] = {
        "type": "placement",
        "demands": "d",
        "failures": "cut-bd",
        "forwarding": {"table": "snap"},
    }
    left = _snap(nm.build_model(model))
    right = deepcopy(left)
    forwarding = right["results"]["snap"]["forwarding"]
    forwarding[0]["next_hops"] = [{"link": "ac"}]
    forwarding[1].update(node="C", next_hops=[{"link": "cd"}])
    path = tmp_path / "snap.yaml"
    old = ModelJob(
        "same", model, tmp_path / "old.json", names="/send", results=(path,), workers=1
    )
    new = replace(old, output=tmp_path / "new.json")
    path.write_text(yaml.safe_dump(left))
    before = run_jobs([old])[old.row]
    netlab.check_row(old, before)
    assert [case.delivered["d"].amount for case in before["send"].cases] == [10, 0]
    path.write_text(yaml.safe_dump(right))
    after = run_jobs([new])[new.row]
    netlab.check_row(new, after)
    with pytest.raises(ValueError, match="(input|table|source|results)"):
        netlab.check_row(new, before)
    assert [case.delivered["d"].amount for case in after["send"].cases] == [10, 10]
    path.unlink()
    assert read_run(old.output)["/send"].cases[1].delivered["d"].amount == 0
    script = """
import sys
sys.path[:0] = sys.argv[2:]
from netlab import read_run
run = read_run(sys.argv[1])
assert run['/send'].cases[1].delivered['d'].amount == 0
assert not {'ngraph.frontend', 'netlab_sim.frontend'} & sys.modules.keys()
"""
    opened = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            script,
            str(old.output),
            str(Path(netlab.__file__).resolve().parents[1]),
            str(Path(nm.__file__).resolve().parents[1]),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert opened.returncode == 0, opened.stderr

    old_wire, new_wire = (json.loads(job.output.read_text()) for job in (old, new))
    new_wire["questions"] = old_wire["questions"]
    new.output.write_text(json.dumps(new_wire))
    with pytest.raises(ValueError, match="content_sha256"):
        read_run(new.output)


def test_replay_demand_must_equal_its_grouped_pairs(tmp_path):
    model = yaml.safe_load(DIAMOND.read_text())
    model["demands"]["d"].update(source=["B", "C"], mode="pairwise")
    model["questions"]["replay"] = {
        "type": "placement",
        "demands": "d",
        "failures": "cut-bd",
        "forwarding": {"table": "snap"},
    }
    table = _snap(nm.build_model(model))
    forwarding = table["results"]["snap"]["forwarding"]
    forwarding.insert(2, {**forwarding[1], "node": "C", "next_hops": [{"link": "cd"}]})
    job = ModelJob(
        "group",
        model,
        tmp_path / "group.json",
        names="replay",
        results=(table,),
        workers=1,
    )
    result = run_jobs([job])[job.row]
    healthy, cut = read_run(job.output)["replay"].cases
    assert [leaf.delivered.amount for leaf in healthy.leaves] == [5, 5]
    assert [leaf.delivered.amount for leaf in cut.leaves] == [0, 5]
    assert (
        healthy.delivered["d"].amount
        == result["replay"].cases[0].delivered["d"].amount
        == 10
    )
    record = json.loads(job.output.read_text())
    (question,) = record["questions"]
    document = question["observation"]["document"]
    pair = document["answers"][0]["result"]["studies"][0]["cases"][0]["pairs"][0]
    # Keep the pair balanced. Only its sum with its sibling contradicts the demand.
    pair["dropped_units"] += pair["delivered_units"]
    pair["delivered_units"] = 0
    question["expected"]["answer_sha256"] = fingerprint(document)
    with pytest.raises(ValueError, match="delivered units disagree with the pairs"):
        nm.build_answers(document)
    previous = job.output.read_bytes()
    problem = "Question 'replay': .*delivered units disagree with the pairs"
    with pytest.raises(ValueError, match=problem):
        _publish(job, deepcopy(record))
    assert job.output.read_bytes() == previous
    job.output.write_text(json.dumps(record))
    with pytest.raises(ValueError, match=problem):
        read_run(job.output)


@pytest.mark.parametrize(
    ("names", "expected"),
    [
        ("/night/grow", ("night/grow",)),
        ("**/grow", ("night/grow",)),
        ("*", None),
        ("/night", None),
        ("missing", None),
        ("night/*", None),
    ],
)
def test_saved_question_selection_uses_model_addresses(tmp_path, names, expected):
    job = ModelJob(
        "group",
        DIAMOND.with_name("question_group.yaml"),
        tmp_path / "group.json",
        names=names,
        workers=1,
    )
    result = run_jobs([job])[job.row]
    opened = read_run(job.output)
    assert opened.names == (names,)
    if expected is None:
        assert result.status == opened.status == "refused"
        assert not tuple(opened) and opened.issues
    else:
        assert result.status == opened.status == "completed"
        assert tuple(opened) == expected
        assert opened[names].cases[0].scale == 2


def test_scale_links_reject_an_intact_answer_from_another_run(tmp_path):
    from netlab import StaticSelection

    jobs = []
    for row, cap, quantum in (("one", 1, 1), ("two", 2, "auto"), ("half", 2, 0.5)):
        model = yaml.safe_load(DIAMOND.read_text())
        model["units"]["resolution"] = quantum
        model["questions"].update(
            most={"type": "max_scale", "demands": "d", "resolution": 0.1, "up_to": cap},
            scaled={"type": "placement", "demands": "d", "scale": "most"},
            kept={
                "type": "placement",
                "demands": "d",
                "scale": 1,
                "forwarding": {"from": "scaled"},
            },
        )
        jobs.append(
            ModelJob(
                row,
                model,
                tmp_path / f"{row}.json",
                names=("/scaled", "kept"),
                workers=1,
                outputs=StaticSelection(edge_flows=True),
            )
        )
    batch = run_jobs(jobs)
    for row, cap in (("one", 1), ("two", 2), ("half", 2)):
        result = batch[row]
        assert tuple(result) == ("most", "kept", "scaled")
        assert result["most"].cases[0].scale == cap
        assert result["scaled"].cases[0].delivered["d"].amount == 10 * cap
        assert result["scaled"].q == result["most"].q
    assert batch["two"]["scaled"].q != batch["half"]["scaled"].q
    assert answer_text(batch["two"], "most") == ["scale at least 2 (up_to)"]
    assert batch["one"]["kept"].status == "answered"
    assert batch["two"]["kept"].status == "refused"
    originals = {job.row: json.loads(job.output.read_text()) for job in jobs}
    proof = replace(jobs[1], output=tmp_path / "transfer.json")
    for row, name, problem in (
        ("one", "scaled", "result.scale expected effective scale 2"),
        ("one", "kept", "forwarding.from .*uses scale 2, expected 1"),
        ("half", "scaled", "document q must match rate quantum"),
    ):
        damaged = deepcopy(originals["two"])
        index = damaged["requested_questions"].index(name)
        damaged["questions"][index] = originals[row]["questions"][index]
        with pytest.raises(ValueError, match=problem):
            _publish(proof, deepcopy(damaged))
        assert not proof.output.exists()
        proof.output.write_text(json.dumps(damaged))
        with pytest.raises(ValueError, match=problem):
            read_run(proof.output)
        proof.output.unlink()


def test_missing_scale_names_and_outcome_order_are_bound_to_selection(tmp_path):
    model = yaml.safe_load(DIAMOND.read_text())
    model["questions"].update(
        most={"type": "max_scale", "demands": "d", "resolution": 0.01},
        scaled={"type": "placement", "demands": "d", "scale": "most"},
    )
    job = ModelJob(
        "partial",
        model,
        tmp_path / "partial.json",
        names=("/scaled", "healthy"),
        workers=1,
    )
    run_jobs([job])
    original = json.loads(job.output.read_text())
    _, search, dependent = original["questions"]
    search.update(
        status="refused",
        observation=None,
        expected=None,
        issues=[
            {
                "rule": "placement-refused",
                "message": "The scale search could not run",
                "elements": ["most"],
                "places": [],
                "missing_rule": None,
            }
        ],
    )
    dependent.update(
        status="not_answered", observation=None, expected=None, missing_inputs=["most"]
    )
    published = replace(job, output=tmp_path / "refused.json")
    _publish(published, original)
    result = read_run(published.output)
    assert result["healthy"].cases[0].delivered["d"].amount == 10
    assert result["scaled"].missing_inputs == ("most",)
    wrong_missing = deepcopy(original)
    wrong_missing["questions"][-1]["missing_inputs"] = ["healthy"]
    job.output.write_text(json.dumps(wrong_missing))
    with pytest.raises(
        ValueError, match="missing_inputs must report unavailable prerequisite 'most'"
    ):
        read_run(job.output)
    for order in ((0, 2), (0, 2, 1), (0, 1, 2, 0)):
        damaged = deepcopy(original)
        damaged["questions"] = [original["questions"][index] for index in order]
        damaged["requested_questions"] = [
            question["name"] for question in damaged["questions"]
        ]
        job.output.write_text(json.dumps(damaged))
        with pytest.raises(ValueError, match="must match model order"):
            read_run(job.output)


def test_publishing_a_search_keeps_only_selected_probes_by_default(
    scale_job, monkeypatch
):
    from netlab import _screen_loads
    from netlab.jobs import _run_job

    def unexpected_replay(*args):
        pytest.fail("The search already computed its best placement")

    monkeypatch.setattr(_screen_loads, "_collect", unexpected_replay)
    doc = deepcopy(scale_job.model)
    doc["failures"]["either"] = {"links": ["large", "small"], "any": 1}
    doc["questions"]["most"]["failures"] = ["either"]
    record = _run_job(replace(scale_job, model=doc))
    cases = _cases(_answer(record, "most"))
    assert {case["scale"]: "scopes" in case for case in cases} == {
        "5/2": True,
        "3/2": False,
        1: True,
    }


def test_live_scale_loads_are_kept_at_the_best_probe(scale_job):
    model = nm.build_model(scale_job.model)
    live = netlab.run(model, workers=1, outputs=StaticSelection(loads=True))
    healthy, limited = live["none"].cases
    assert healthy.has_loads
    assert healthy.loads[("domain", "net")][("large", "A", None)].amount == 6
    assert not limited.has_loads
    with pytest.raises(ValueError, match="No scale fits at this resolution"):
        _ = limited.loads
    assert not netlab.run(model, workers=1)["most"].cases[0].has_loads


def test_explicit_scale_loads_at_the_best_placement(scale_job):
    job = replace(scale_job, outputs=StaticSelection(loads=True))
    run_jobs([job])
    record = json.loads(job.output.read_text())
    assert record["settings"]["outputs"]["loads"] is True
    reopened = read_run(job.output)
    healthy, limited = _cases(_answer(record, "none"))
    assert healthy["scale"] == "5/2"
    assert healthy["scopes"] == [
        {
            "scope": {"kind": "domain", "address": "net"},
            "loads": {
                "large": {"A": 6, "D": 0},
                "small": {"A": 4, "D": 0},
            },
        },
    ]
    assert limited["scale"] is None
    assert "scopes" not in limited and "selected_loads" not in limited
    first, last = reopened["none"].cases
    assert (
        first.has_loads
        and first.loads[("domain", "net")][("large", "A", None)].amount == 6
    )
    assert not last.has_loads
    with pytest.raises(ValueError, match="No scale fits at this resolution"):
        _ = last.loads
