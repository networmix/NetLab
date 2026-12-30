"""Study drill-downs use the same checked readings through each screen."""

import csv
import json
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from io import StringIO
from pathlib import Path

import pytest
import yaml
from netlab_model import read_fraction

from netlab import ModelJob, TimeSelection, read_run, readings, run_jobs
from netlab._place_names import PlaceNames
from netlab._screen_case import _cause_statement
from netlab._screen_claims import _ratio_texts
from netlab._screen_data import (
    Reading,
    _time_loss_share,
    demand_address,
    pack_summary,
    unpack_summary,
)
from netlab._screen_study import ScreenConflict, ScreenRecordConflict, ScreenStudy
from netlab._screen_table import Column, _summary
from netlab._view_topology import record_links
from netlab.jobs import _publish, _run_job
from netlab.study_file import read_study_file
from netlab.topology import topology
from netlab.views import (
    RunExplorer,
    case_screen_view,
    screen_summary,
    study_view,
    table_view,
    variants_view,
)

MODEL = Path(__file__).parent / "data/models/timed_loads.yaml"
EXAMPLES = Path(__file__).parents[1] / "docs/examples/study"

STATIC = """
units: {rate: Gb/s, resolution: 1}
network:
  nodes: {A: {}, B: {}}
  links: {ab: {ends: [A, B], capacity: 10}}
domains:
  wan:
    nodes: '**'
    forwarding: {routing: centralized_te, admission: controlled, source_allocation: optimized}
demands: {d: {source: A, destination: B, rate: 10}}
failures: {cable: {links: ab}}
questions: {placed: {type: placement, demands: d, failures: [cable]}}
study: {}
"""


def row_counts(variant):
    return {key: variant["rows"][key] for key in ("ready", "total")}


def publish_study(root):
    source = root / "study.yaml"
    source.write_text(STATIC)
    plan_input = read_study_file(source, output_dir=root)
    (planned,) = plan_input.jobs
    job = replace(planned, workers=1)
    assert _publish(job, _run_job(job)).status == "completed"
    return source, job.output, read_run(job.output)


@pytest.fixture
def checked(tmp_path):
    source, _, run = publish_study(tmp_path)
    study = ScreenStudy.from_runs([run], report={"bw_levels": [0.95]})
    selection = {"question": "placed", "study": "cable", "state": []}
    return source, run, study, selection


def test_the_distribution_of_one_run_ends_below_all_cases(checked):
    *_, study, selection = checked
    (row,) = study.rows
    unread = {
        name: Reading(None, reason="not-recorded")
        for name in row.observations[-1].readings
    }
    partly = replace(
        row,
        observations=(
            *row.observations[:-1],
            replace(row.observations[-1], readings=unread),
        ),
    )
    drawn = 0
    for rows in ((row,), (partly,)):
        one = ScreenStudy.from_rows(list(rows))
        for metric in study_view(one, selection=selection)["metrics"]:
            answer = study_view(one, selection=selection, metric=metric["distribution"])
            for series in answer["distribution"]["series"]:
                assert bool(series["steps"]) == bool(series["points"])
                drawn += bool(series["steps"])
                assert not series["steps"] or series["steps"][-1][0] == 0.999
    assert drawn


def test_study_case_summary_keeps_typed_causes_and_exact_weights(checked):
    _, run, study, selection = checked
    (original,) = study.rows
    failed = original.observations[-1]
    same = {"link": "ab", "ends": ["A", "B"]}
    cable = {"failure": "one-cable", "effect": "down", "element": same}
    link = {**cable, "failure": "one-link"}
    row = replace(
        original,
        observations=(
            replace(
                failed,
                weight_kind="occurrences",
                weight=Fraction(4),
                causes=(cable, link),
                group_keys=(),
                cause_weights=(((0,), Fraction(2)), ((1,), Fraction(2))),
            ),
            replace(
                failed,
                weight_kind="occurrences",
                weight=Fraction(2),
                causes=(cable,),
                group_keys=(),
                cause_weights=(((0,), Fraction(2)),),
            ),
        ),
    )
    study = ScreenStudy.from_rows([row])
    query = {"selection": selection, "table": "case_summary", "limit": 1}
    first = table_view(study, **query)
    second = table_view(study, **query, cursor=first["next"])
    assert first["total"] == second["total"] == 2
    assert second["next"] is None
    cases = first["rows"] + second["rows"]
    assert [(item["kind"], item["occurrences"]["exact"]) for item in cases] == [
        ("one-cable", "4/1"),
        ("one-link", "2/1"),
    ]
    assert {item["total_occurrences"]["exact"] for item in cases} == {"6/1"}
    assert {item["loss_share"]["exact"] for item in cases} == {"1/1"}
    anonymous = "mix/modes/[3]/failures/[0]"
    causes = tuple(
        {
            "failure": anonymous,
            "effect": "down",
            "element": {"link": name, "ends": ["A", "B"]},
        }
        for name in ("left", "middle", "right")
    )
    observation = replace(
        failed,
        causes=causes,
        group_keys=(),
        cause_weights=(((0, 1, 2), failed.weight),),
    )
    unlabeled = ScreenStudy.from_rows([replace(row, observations=(observation,))])
    (unlabeled_case,) = table_view(unlabeled, **query)["rows"]
    assert unlabeled_case["failure_label"] == "3 links"
    assert unlabeled_case["failure_address"] == anonymous
    info = case_screen_view(
        study, ref=cases[0]["case_ref"], load=lambda _: run, map=False
    )
    assert info["statement"]["lost"]["exact"] == "10/1"
    filters = [{"key": "kind", "op": "contains", "value": "link"}]
    filtered = table_view(study, **query, filters=filters)
    summary = table_view(study, **query, filters=filters, format="csv")
    (line,) = csv.DictReader(StringIO(summary))
    assert line["kind"] == filtered["rows"][0]["kind"] == "one-link"
    assert line["occurrences"] == "2"


def test_study_cases_exports_multiple_exact_elements_in_stable_order(checked):
    _, _, study, selection = checked
    (row,) = study.rows
    failed = row.observations[-1]
    wire = {"link": "ab", "from": "B", "to": "A", "ends": ["A", "B"]}
    causes = (
        {"element": wire, "effect": "drop", "failure": "wire"},
        {"element": {"node": "B"}, "effect": "down", "failure": "node"},
    )
    for recorded in (causes, causes[::-1]):
        saved = replace(
            failed,
            causes=recorded,
            group_keys=(),
            cause_weights=(((0, 1), failed.weight),),
        )
        chosen = ScreenStudy.from_rows([replace(row, observations=(saved,))])
        exported = table_view(
            chosen, selection=selection, table="case_summary", format="csv"
        )
        (line,) = csv.DictReader(StringIO(exported))
        assert json.loads(line["failed_elements"]) == [
            {"effect": "down", "element": {"node": "B"}},
            {"effect": "drop", "element": wire},
        ]


def test_study_cases_names_the_excused_case_independently_of_the_loss(checked):
    *_, study, selection = checked
    (original,) = study.rows
    loss = original.observations[-1]

    def draw(index, excused, weight=1):
        return replace(
            loss,
            ref=replace(loss.ref, index=index),
            weight=Fraction(weight),
            cause_weights=(((0,), Fraction(weight)),),
            readings={
                **loss.readings,
                "delivery": Reading(Fraction(1)),
                "excused": Reading(Fraction(excused), "Gb/s"),
            },
        )

    witness = draw(19, 40)
    row = replace(
        original, observations=(loss, witness, draw(20, 40), draw(21, 100, 0))
    )
    study = ScreenStudy.from_rows([row])
    query = {"selection": selection, "table": "case_summary"}
    result = table_view(study, **query)
    (joined,) = result["rows"]
    assert result["has_excused"]
    assert joined["case_ref"] == loss.ref.view()
    assert joined["loss_share"]["exact"] == "1/1"
    assert joined["excused_case_ref"] == witness.ref.view()
    assert joined["excused"]["exact"] == "40/1"
    (line,) = csv.DictReader(StringIO(table_view(study, **query, format="csv")))
    assert line["excused_in_one_case (Gb/s)"] == "40"
    assert line["excused_case"] == "19"
    assert line["excused_row"] == original.row


def test_study_demand_probability_counts_healthy_traffic(checked):
    _, _, study, selection = checked
    (row,) = study.rows
    healthy, failed = row.observations
    row = replace(
        row,
        coordinates={**row.coordinates, "seed": 13},
        observations=(
            replace(healthy, weight=Fraction(3), weight_kind="occurrences"),
            replace(failed, weight=Fraction(1), weight_kind="occurrences"),
        ),
    )
    study = ScreenStudy.from_summaries([pack_summary(row)])
    page = table_view(study, selection=selection, table="demand_summary")
    assert "variant" not in {column["key"] for column in page["columns"]}
    (demand,) = page["rows"]
    assert demand["demand"] == "d"
    assert demand["offered"]["exact"] == "10/1"
    assert demand["loss_probability"]["exact"] == "1/4"
    assert demand["most"]["exact"] == "10/1"
    assert demand["loss"]["exact"] == "5/2"
    assert demand["most_case_ref"] == failed.ref.view()
    assert demand["most_case"]["seed"] == 13
    assert demand["most_case"]["offered"]["exact"] == "10/1"
    assert table_view(study, **demand["table_query"])["total"] == 2
    assert demand["label"] is None


def test_demand_tables_account_for_refused_cases(tmp_path, checked):
    model = Path(__file__).parent / "data/demand_cases_refused.yaml"
    record = tmp_path / "partial.run.json"
    result = run_jobs((ModelJob("partial", model, record, workers=1),))
    assert result["partial"].status == "completed"
    study = ScreenStudy.from_runs([read_run(record)])
    selection = {"question": "fit", "study": "some"}
    options = dict(selection=selection)
    filters = [{"key": "demand", "op": "eq", "value": "one"}]
    coverage = {"used": 3, "total": 5, "label": "3 of 5 rows recorded"}

    raw = table_view(study, table="demands", filters=filters, **options)
    assert raw["row_coverage"] == coverage
    assert {row["case_ref"]["case_index"] for row in raw["rows"]} == {0, 3, 4}
    healthy = next(row for row in raw["rows"] if row["case_ref"]["case_index"] == 0)
    assert healthy["kind"] == "No failure"
    assert healthy["weight"]["exact"] == "0/1"
    assert all("bound" not in row["most"] for row in raw["rows"])
    inline = [row for row in raw["rows"] if row is not healthy]
    assert {row["failure_label"] for row in inline} == {"1 link"}
    assert {row["failure_address"] for row in inline} == {
        "some/modes/[1]/failures/[0]",
        "some/modes/[2]/failures/[0]",
    }
    (source,) = variants_view(study, question="fit", failures="some")["sources"]
    assert {
        (bar["failure_address"], bar["failure_label"])
        for bar in source["profile"]["bars"]
        if bar.get("failure_address")
    } == {(row["failure_address"], "1 link") for row in inline}
    assert (
        table_view(study, table="demands", limit=1, **options)["row_coverage"]
        == coverage
    )

    fixed = table_view(study, table="demand_summary", filters=filters, **options)
    (one,) = fixed["rows"]
    assert one["most"]["exact"] == "6/1"
    assert one["most"]["bound"] == "at_least"
    assert one["most"]["coverage"] == {
        "used": 2,
        "total": 4,
        "label": "2 of 4 cases answered",
    }
    assert one["loss"]["status"] == "unavailable"

    grouped = table_view(
        study, table="demands", group_by=["demand"], filters=filters, **options
    )
    (one,) = grouped["rows"]
    assert one["most"]["exact"] == "6/1"
    assert one["most"]["bound"] == "at_least"
    assert one["most"]["coverage"] == coverage
    assert one["loss"]["exact"] == "3/1"
    assert one["loss"]["coverage"] == coverage
    assert "bound" not in one["loss"]
    opened = table_view(study, **one["table_query"])
    assert opened["row_coverage"] == coverage
    assert opened["summary"]["most"] == one["most"]
    assert opened["summary"]["loss"] == one["loss"]

    groups = table_view(
        study, table="demands", group_by=["kind"], filters=filters, **options
    )
    healthy = next(row for row in groups["rows"] if row["kind"] == "No failure")
    assert "bound" not in healthy["most"]
    pivot = table_view(
        study,
        table="demands",
        group_by=["demand"],
        pivot="kind",
        value="most",
        filters=filters,
        **options,
    )
    (row,) = pivot["rows"]
    for column in pivot["columns"]:
        if "pivot" not in column:
            continue
        opened = table_view(
            study, **{**row["table_query"], "filters": [*filters, *column["filters"]]}
        )
        assert row[column["key"]] == opened["summary"]["most"]
    all_refused = ScreenStudy.from_rows(
        [
            replace(
                row,
                observations=tuple(obs for obs in row.observations if obs.failure),
            )
            for row in study.rows
        ]
    )
    empty = table_view(all_refused, table="demand_summary", **options)
    assert empty["rows"] == []
    assert empty["row_coverage"]["label"] == "0 of 2 cases answered"

    refused = table_view(
        study,
        table="demands",
        filters=[*filters, {"key": "case", "op": "eq", "value": 1}],
        **options,
    )
    assert refused["rows"] == []
    assert refused["row_coverage"] == {
        "used": 0,
        "total": 1,
        "label": "0 of 1 row recorded",
    }

    raw_csv = table_view(
        study, table="demands", format="csv", filters=filters, **options
    )
    assert {row["rows recorded"] for row in csv.DictReader(StringIO(raw_csv))} == {
        "3 of 5 rows recorded"
    }
    _, _, complete, other_selection = checked
    for table, grouping in (
        ("demand_summary", {}),
        ("demands", {"group_by": ["demand"]}),
    ):
        partial_csv = table_view(
            study, table=table, format="csv", filters=filters, **options, **grouping
        )
        complete_csv = table_view(
            complete, table=table, format="csv", selection=other_selection, **grouping
        )
        incomplete = csv.DictReader(StringIO(partial_csv))
        exact = csv.DictReader(StringIO(complete_csv))
        assert incomplete.fieldnames == exact.fieldnames
        if grouping:
            assert {
                "offered complete",
                "offered reason",
                "delivered complete",
                "delivered reason",
            } <= set(exact.fieldnames)
        (one,) = incomplete
        assert one["most (Gb/s)"] == "6"
        assert one["most complete"] == one["loss complete"] == "false"
        if grouping:
            assert one["loss (Gb/s)"] == "3"
            assert one["most reason"] == one["loss reason"] == "3 of 5 rows recorded"
        else:
            assert one["most reason"] == "2 of 4 cases answered"
        (one,) = exact
        assert one["most complete"] == one["loss complete"] == "true"


def test_study_demands_tells_a_missing_demand_apart_from_an_unanswered_case(checked):
    _, _, study, selection = checked
    (row,) = study.rows
    row = replace(row, coordinates={"design": "Cedar", "seed": 11})
    missing = replace(
        row,
        row="seed-12",
        coordinates={"design": "Cedar", "seed": 12},
        demand_readings={
            key: (unit, quantum, [])
            for key, (unit, quantum, _) in row.demand_readings.items()
        },
    )
    study = ScreenStudy.from_rows([row, missing], report={"axis": "design"})
    options = dict(selection=selection, table="demand_summary")
    (demand,) = table_view(study, **options)["rows"]
    assert demand["most"]["exact"] == "10/1"
    assert demand["most"]["coverage"]["used"] == demand["most"]["coverage"]["total"]
    assert "bound" not in demand["most"]
    assert demand["loss"]["recording"]["label"] == "1 of 2 runs"
    (exported,) = csv.DictReader(StringIO(table_view(study, format="csv", **options)))
    assert exported["most complete"] == "true"
    assert exported["most reason"] == ""


def test_study_tells_demands_with_the_same_ends_apart(checked):
    _, _, study, selection = checked
    (row,) = study.rows
    readings = {
        key: (unit, quantum, [*rows, *(["more", *one[1:]] for one in rows)])
        for key, (unit, quantum, rows) in row.demand_readings.items()
    }
    study = ScreenStudy.from_rows([replace(row, demand_readings=readings)])
    page = table_view(study, selection=selection, table="demand_summary")
    assert {(one["demand"], one["label"]) for one in page["rows"]} == {
        ("d", "d"),
        ("more", "more"),
    }


def test_study_summaries_keep_typed_designs_separate(tmp_path):
    source = STATIC.replace("study: {}\n", "")
    plain = yaml.safe_load(source)
    protected = yaml.safe_load(source)
    protected["network"]["links"]["backup"] = {"ends": ["A", "B"], "capacity": 10}
    runs = []
    for name, design, model in (("plain", 1, plain), ("protected", "1", protected)):
        job = ModelJob(
            name,
            model,
            tmp_path / f"{name}.run.json",
            coordinates={"design": design},
            workers=1,
        )
        run = _publish(job, _run_job(job))
        assert run.status == "completed", run.issues
        runs.append(read_run(job.output))

    study = ScreenStudy.from_runs(runs, report={"axis": "design"})
    selection = {"question": "placed", "study": "cable", "state": []}
    tables = {}
    for table in ("case_summary", "demand_summary"):
        options = {"table": table, "selection": selection}
        tables[table] = page = table_view(study, **options)
        assert page["axis"] == "design"
        assert ("variant", "Variant") in {
            (column["key"], column["label"]) for column in page["columns"]
        }
        exported = list(
            csv.DictReader(StringIO(table_view(study, **options, format="csv")))
        )
        assert [row["variant"] for row in exported] == [
            row["variant_label"] for row in page["rows"]
        ]
        assert len({row["variant"] for row in exported}) == 2
        assert len({row["id"] for row in page["rows"]}) == len(page["rows"])

    losses = {}
    for row in tables["case_summary"]["rows"]:
        design = row["variant"]
        loss = Fraction(row["loss_share"]["exact"])
        losses[design] = max(losses.get(design, Fraction()), loss)
    assert losses == {1: Fraction(1), "1": Fraction(0)}
    assert {row["variant"]: row["name"] for row in tables["case_summary"]["rows"]} == {
        1: "A – B",
        "1": "A – B · ab",
    }

    page = tables["demand_summary"]
    assert page["total"] == 2
    demands = {row["variant"]: row for row in page["rows"]}
    assert demands[1]["most"]["exact"] == "10/1"
    assert Fraction(demands[1]["loss_probability"]["exact"]) > 0
    assert Fraction(demands[1]["loss"]["exact"]) > 0
    for key in ("most", "loss_probability", "loss"):
        assert demands["1"][key]["exact"] == "0/1"
    for demand in demands.values():
        assert demand["demand"] == "d"
        assert (demand["runs"]["used"], demand["runs"]["planned"]) == (1, 1)
        details = table_view(study, **demand["table_query"])
        assert {row["variant_label"] for row in details["rows"]} == {
            demand["variant_label"]
        }


def test_study_summary_csv_keeps_question_coordinates_and_contributing_runs(checked):
    _, _, study, selection = checked
    (row,) = study.rows
    points = {
        row.row: {"design": "Cedar", "seed": 11},
        "cedar-12": {"design": "Cedar", "seed": 12},
        "cedar-13": {"design": "Cedar", "seed": 13},
        "oak-12": {"design": "Oak", "seed": 12, "lane": "backup"},
    }
    study = ScreenStudy.from_rows(
        [
            replace(row, row=name, coordinates=points[name])
            for name in (row.row, "cedar-12")
        ],
        expected=list(points),
        report={"axis": "design", "coordinates": points},
        running=True,
    )
    provenance = {
        "question": "placed",
        "study": "cable",
        "coordinate:design": "Cedar",
        "coordinate:seed": "12",
        "coordinate:lane": "",
        "runs": "1",
    }

    for table in ("case_summary", "demand_summary"):
        for chosen, fields in (
            ({"seeds": [12]}, provenance),
            ({}, {**provenance, "coordinate:seed": "", "runs": "2"}),
            ({"seeds": [12], "variants": ["Oak"]}, None),
        ):
            options = {"table": table, "selection": {**selection, **chosen}}
            csv_rows = csv.DictReader(
                StringIO(table_view(study, **options, format="csv"))
            )
            header = csv_rows.fieldnames
            start = header.index("variant") + 1
            assert header[start : start + len(provenance)] == list(provenance)
            assert "limit" not in header
            exported = list(csv_rows)
            if fields is None:
                assert exported == []
            else:
                assert exported
                assert all(
                    {key: item[key] for key in fields} == fields for item in exported
                )
                assert all(
                    f"{metric} (Gb/s)" in header
                    for metric in (
                        ("path", "lost")
                        if table == "case_summary"
                        else ("offered", "most", "loss")
                    )
                )
                name_key = "name" if table == "case_summary" else "demand"
                empty = csv.DictReader(
                    StringIO(
                        table_view(
                            study,
                            **options,
                            filters=[{"key": name_key, "text": "No such item"}],
                            format="csv",
                        )
                    )
                )
                assert empty.fieldnames == header
                assert list(empty) == []


def test_study_questions_use_their_own_offered_traffic(checked):
    _, _, study, _ = checked
    (row,) = study.rows
    failed = row.observations[-1]
    leaf = {"demand": "d", "expansion": 0}
    timed = dict(
        run={"horizon": 20},
        loss=[{"leaf": leaf}],
        delivery=[
            {"leaf": leaf, "interval": [0, 10], "offered": "80"},
            {"leaf": leaf, "interval": [10, 20], "offered": "20"},
        ],
    )
    timed_share = _time_loss_share(timed, Fraction(300))
    assert timed_share.value == Fraction(3, 10)
    timed["delivery"].pop()
    assert _time_loss_share(timed, Fraction(300)).reason == "incomplete-horizon"
    study = ScreenStudy.from_rows(
        [
            replace(
                row,
                questions=("growth", "placed", "works", "unanswered"),
                question_facts={"unanswered": {"reason": "Missing work inputs"}},
                observations=(
                    replace(
                        failed,
                        ref=replace(failed.ref, question="growth"),
                        readings={"scale": Reading(Fraction(5))},
                    ),
                    replace(
                        failed,
                        readings={
                            "delivery": Reading(Fraction(4, 5)),
                            "loss": Reading(Fraction(2000), "Gb/s"),
                        },
                    ),
                    replace(
                        failed,
                        ref=replace(failed.ref, question="works", timed=True),
                        basis="run",
                        study=None,
                        readings={"loss_share": timed_share},
                    ),
                ),
            ),
        ]
    )
    answer = variants_view(study, use_study_question=True)
    growth, placed, works, unanswered = answer["study_questions"]
    assert [(item["question"], item["panel"]) for item in (growth, placed, works)] == [
        ("growth", "growth"),
        ("placed", "placement"),
        ("works", "time"),
    ]
    assert answer["default_study_question"] == {
        "question": "placed",
        "study": placed["study"],
    }
    assert answer["question"] == "placed"
    assert [item["loss"]["exact"] for item in (works, placed)] == ["3/10", "1/5"]
    assert unanswered["reason"] == "Missing work inputs"
    explicit = variants_view(study, question="works", use_study_question=True)
    assert explicit["question"] == "works"


def test_timed_study_reports_recorded_loss_without_a_loss_share(checked):
    _, _, study, _ = checked
    (row,) = study.rows
    healthy = replace(
        row.observations[0],
        weight=Fraction(1),
        readings={"delivery": Reading(Fraction(1))},
    )
    timed = replace(
        healthy,
        ref=replace(healthy.ref, question="works", timed=True),
        basis="run",
        study=None,
        readings={
            "loss_share": Reading(None, reason="not-recorded"),
            "loss": Reading(Fraction(9), ("Gb/s", "s")),
        },
    )
    study = ScreenStudy.from_rows(
        [replace(row, questions=("placed", "works"), observations=(healthy, timed))]
    )
    answer = variants_view(study, use_study_question=True)
    placed, works = answer["study_questions"]
    assert placed["loss"]["exact"] == "0/1"
    assert works["lost_traffic"]
    assert works["loss"]["reason"] == "not-recorded"
    assert answer["default_study_question"] == {"question": "works", "study": None}
    page = table_view(study, selection={"question": "works"}, table="demand_summary")
    assert page["status"] == "unavailable"
    assert page["reason"] == "placement-required"

    def distribute(offered):
        zero = replace(
            timed,
            readings={
                "loss": Reading(Fraction(), ("Gb/s", "s")),
                "loss_share": Reading(Fraction())
                if offered
                else Reading(None, reason="no-offered-traffic"),
            },
        )
        chosen = ScreenStudy.from_rows([replace(row, observations=(zero,))])
        answer = study_view(chosen, selection={"question": "works"}, metric="loss")
        (series,) = answer["distribution"]["series"]
        return series

    no_traffic = distribute(False)
    assert not no_traffic["points"] and no_traffic["no_traffic_share"]["exact"] == "1/1"
    assert no_traffic["past"]["share"]["reason"] == "no-weight"
    measured_zero = distribute(True)
    assert measured_zero["points"][0]["value"]["exact"] == "0/1"
    assert measured_zero["past"]["share"]["exact"] == "0/1"


def test_case_explains_why_a_scale_search_has_no_loads(tmp_path):
    doc = yaml.safe_load(STATIC)
    doc.pop("study")
    doc["questions"] = {
        "most": {
            "type": "max_scale",
            "demands": "d",
            "failures": ["cable"],
            "resolution": 0.1,
        }
    }
    job = ModelJob("scale", doc, tmp_path / "scale.run.json", workers=1)
    run = run_jobs([job])[job.row]
    study = ScreenStudy.from_runs([run])
    ref = {
        "record_revision": run.content_sha256,
        "question": "most",
        "study_index": 0,
        "case_index": 1,
    }
    for replay in (False, True):
        screen = case_screen_view(study, ref=ref, load=lambda _: run, loads=replay)
        assert screen["loads"]["state"] == "No feasible scale"
        assert screen["loads"]["message"] == "No scale fits at this resolution"
    cases = table_view(
        study,
        selection={"question": "most"},
        table="cases",
        include_axes=True,
        group_by=["kind"],
        filters=[{"key": "case", "op": "eq", "value": 1}],
    )
    (failed,) = cases["rows"]
    assert "scale" in {column["key"] for column in cases["columns"]}
    assert failed["scale"]["reason"] == "no-feasible-scale"
    assert failed["scale"]["recording"]["label"] == "0 of 1 case"


def test_only_the_healthy_case_of_a_scale_names_its_bottleneck(tmp_path):
    document = yaml.safe_load(STATIC)
    document.pop("study")
    document["network"]["links"]["ab2"] = {"ends": ["A", "B"], "capacity": 5}
    document["questions"]["most"] = {
        "type": "max_scale",
        "demands": "d",
        "failures": ["cable"],
        "resolution": 0.1,
    }
    source = tmp_path / "scale.yaml"
    source.write_text(yaml.safe_dump(document))
    job = ModelJob("scale", source, tmp_path / "scale.run.json", workers=1)
    run_jobs((job,))
    run = read_run(job.output)
    study = ScreenStudy.from_runs([run])

    def case(question, index, **options):
        ref = {
            "record_revision": run.content_sha256,
            "question": question,
            "study_index": 0,
            "case_index": index,
        }
        return case_screen_view(study, ref=ref, load=lambda _: run, **options)

    held = case("most", 0)["bottleneck"]
    assert (held["name"], held["status"]) == ("A, out", "established")
    assert held["text"] == [
        "bottleneck proof: A, out, 1 corridor",
        "15 Gb/s of capacity, 16 needed at 1.6",
    ]
    (corridor,) = held["boundary"]["corridors"]
    assert (corridor["ends"], corridor["load"]["exact"]) == (["A", "B"], "15/1")
    directions = RunExplorer(run).failure("most")["scale"]["bottleneck"]["boundary"][
        "corridors"
    ][0]["links"]
    assert {
        row["wire"]: (
            row["from"],
            row["to"],
            row["capacity"]["exact"],
            row["load"]["exact"],
        )
        for row in directions
    } == {
        "ab": ("A", "B", "10/1", "10/1"),
        "ab2": ("A", "B", "5/1", "5/1"),
    }
    assert case("most", 0, map=False)["bottleneck"] == held
    for other in (("most", 1), ("placed", 0)):
        assert "bottleneck" not in case(*other, map=False)


@pytest.mark.parametrize(
    ("capacities", "fails", "scale", "note"),
    [
        # Their mean, 1.7, is a scale that no row reaches.
        ([15, 16, 20], False, "8/5", "median of seeds"),
        ([16, 18, 24], True, "9/10", "mean, median of seeds"),
        ([16], True, "4/5", "mean by probability"),
        ([15], False, "3/2", "Largest feasible demand multiplier"),
    ],
)
def test_the_scale_of_a_variant_says_what_it_is_of_its_seeds(
    tmp_path, capacities, fails, scale, note
):
    jobs = []
    for seed, capacity in enumerate(capacities):
        document = yaml.safe_load(STATIC)
        document.pop("study")
        network = document["network"]
        network["links"] = {
            name: {"ends": ["A", "B"], "capacity": capacity // (2 if fails else 1)}
            for name in (("ab", "ab2") if fails else ("ab",))
        }
        document["failures"] = {"half": {"links": "*", "any": 1}}
        document["questions"] = {
            "most": {"type": "max_scale", "demands": "d", "resolution": 0.1}
            | ({"failures": ["half"]} if fails else {})
        }
        source = tmp_path / f"{seed}.yaml"
        source.write_text(yaml.safe_dump(document))
        jobs.append(
            ModelJob(
                f"row-{seed}",
                source,
                tmp_path / f"{seed}.run.json",
                workers=1,
                coordinates={"design": "one", "seed": seed},
            )
        )
    run_jobs(tuple(jobs))
    study = ScreenStudy.from_runs(
        [read_run(job.output) for job in jobs], report={"axis": "design"}
    )
    answer = study_view(study, selection={"question": "most"})
    (variant,) = answer["variants"]
    (metric,) = (item for item in answer["metrics"] if item["key"] == "scale")
    assert variant["values"]["scale"]["value"]["exact"] == scale
    assert metric["note"] == note


@pytest.mark.parametrize(
    ("capacities", "note"), [([15, 16, 20], "median of seeds"), ([15], "")]
)
def test_the_healthy_scale_beside_another_question_says_it_pools_seeds(
    tmp_path, capacities, note
):
    document = yaml.safe_load(STATIC)
    del document["failures"]
    document["network"]["links"] = {"ab": {"ends": ["A", "B"], "capacity": "$cap"}}
    document["questions"] = {
        "placed": {"type": "placement", "demands": "d"},
        "most": {"type": "max_scale", "demands": "d", "resolution": 0.1},
    }
    document["study"] = {
        "vars": {
            "seed": {
                f"s{i}": {"cap": capacity} for i, capacity in enumerate(capacities)
            },
            "design": {"one": {"size": 1}, "two": {"size": 2}},
        },
        "metrics": ["alpha_star"],
        "baseline": {"design": "one"},
    }
    document["physical"] = {"x": {"attrs.size": "$size"}}
    source = tmp_path / "scales.yaml"
    source.write_text(yaml.safe_dump(document))
    file = read_study_file(source, output_dir=tmp_path)
    jobs = tuple(file.jobs)
    run_jobs(jobs)
    study = ScreenStudy.from_runs(
        [read_run(job.output) for job in jobs],
        report=file.report_for(file.preview(jobs[0])),
    )
    # The scale comes from the plan, so it also stands where the question has no case.
    for selection in ({"question": "placed"}, {"question": "most", "study": "none"}):
        answer = study_view(study, selection=selection)
        (metric,) = (item for item in answer["metrics"] if item["key"] == "alpha_star")
        assert (metric["label"], metric["note"]) == ("Scale α*", note)
        for variant in answer["variants"]:
            value = variant["values"]["alpha_star"]["value"]["exact"]
            assert value == ("8/5" if note else "3/2")


def test_a_scale_stands_once_when_the_question_has_only_the_healthy_case(tmp_path):
    document = yaml.safe_load(STATIC)
    document.pop("study")
    document["questions"] = {
        "most": {"type": "max_scale", "demands": "d", "resolution": 0.1},
    }
    source = tmp_path / "scale.yaml"
    source.write_text(yaml.safe_dump(document))
    job = ModelJob("scale", source, tmp_path / "scale.run.json", workers=1)
    run_jobs((job,))
    study = ScreenStudy.from_runs(
        [read_run(job.output)], report={"metrics": ["alpha_star"], "max_scale": "most"}
    )
    answer = study_view(study, selection={"question": "most"})
    (scale,) = answer["metrics"]
    assert (scale["key"], scale["label"]) == ("alpha_star", "Scale α*")
    assert scale["distribution"] == answer["distribution"]["metric"]


@pytest.mark.parametrize("dimension", ["seed", "load"])
def test_study_medians_compare_only_shared_points(tmp_path, dimension):
    # Only point 2 is shared. At the other points each design delivers a different share.
    jobs = []
    for design, point, capacity in (
        ("old", 2, 4),
        ("old", 3, 8),
        ("new", 1, 2),
        ("new", 2, 6),
    ):
        doc = yaml.safe_load(STATIC)
        doc.pop("study")
        doc.pop("failures")
        doc["components"] = {
            "box": {"capex": capacity, "power": capacity, "power_max": capacity}
        }
        doc["network"]["nodes"]["A"]["hardware"] = {"component": "box"}
        doc["network"]["links"]["ab"]["capacity"] = capacity
        doc["questions"] = {
            "placed": {"type": "placement", "demands": "d"},
            "most": {"type": "max_scale", "demands": "d", "resolution": 0.1},
        }
        name = f"{design}-{point}"
        jobs.append(
            ModelJob(
                name,
                doc,
                tmp_path / f"{name}.json",
                workers=1,
                price_equipment=True,
                coordinates={"design": design, dimension: point},
            )
        )
    runs = run_jobs(jobs)
    study = ScreenStudy.from_runs(
        [runs[job.row] for job in jobs],
        report={
            "axis": "design",
            "baseline": "old",
            "metrics": ["alpha_star"],
            "max_scale": "most",
        },
    )
    for question, column in (("placed", "area"), ("most", "scale")):
        answer = study_view(study, selection={"question": question})
        label = "seeds" if dimension == "seed" else "points"
        notes = {metric["key"]: metric["note"] for metric in answer["metrics"]}
        for key in ("alpha_star", "capex", "power"):
            assert notes[key] == f"median of {label}"
        if column == "area":
            assert notes[column] == f"mean, median of {label}"
        for item in answer["variants"]:
            cap = 4 if item["key"] == "old" else 6
            for name in (column, "alpha_star", "power", "capex"):
                cell = item["values"][name]
                expected = Fraction(cap, 10) if name in (column, "alpha_star") else cap
                assert Fraction(cell["value"]["exact"]) == expected
                assert cell["points"] == {
                    "used": 1,
                    "total": 3,
                    "note": f"1 of 3 {label} · 2 excluded",
                }
        for item in answer["cost"]["variants"]:
            (bound,) = item["bounds"]
            assert bound["row"] == f"{item['variant']}-2"
            assert bound["point"] == f"{dimension} 2"
        disjoint = study_view(
            study, selection={"question": question, "coordinates": {dimension: [1, 3]}}
        )
        for item in disjoint["variants"]:
            for name in (column, "alpha_star", "capex", "power"):
                assert item["values"][name]["value"]["reason"] == "no-common-points"


def test_source_and_exact_table_links_survive_summary_transport(checked):
    source, run, study, selection = checked
    (row,) = study.rows
    wire = json.loads(json.dumps(pack_summary(row)))
    assert unpack_summary(wire) == row
    answer = study_view(study, selection=selection)
    expected_source = {
        "id": None,
        "name": source.name,
        "sha256": f"sha256:{sha256(source.read_bytes()).hexdigest()}",
    }
    assert answer["source"] == expected_source
    (series,) = answer["distribution"]["series"]
    assert series["points"][0]["value"]["exact"] == "0/1"
    assert series["points"][0]["curve_share"]["exact"] == "1/1"
    assert all(
        point.keys() == {"value", "weight", "curve_share"} for point in series["points"]
    )
    assert series["steps"] == [[0.999, 0.0]]
    assert series["past"]["share"]["exact"] == "1/1"
    failures = answer["failure_kinds"]
    assert [(entry["kinds"], entry["share"]["exact"]) for entry in failures] == [
        (["cable"], "1/1")
    ]
    table = table_view(study, **failures[0]["table_query"])
    assert table["source"] == expected_source
    assert table["summary"]["weight"] == failures[0]["weight"]
    (case,) = table["rows"]
    result = case_screen_view(
        study,
        ref=case["case_ref"],
        snapshot=table["snapshot"],
        load=lambda _: run,
        map=False,
    )
    assert result["source"] == expected_source
    assert result["statement"]["lost"]["exact"] == "10/1"
    assert result["losses"]["rows"][0]["reason"] == "no path"
    assert result["cases"]["rows"][0]["label"] == "No failure"
    assert result["cases"]["largest"] == case["case_ref"]
    assert "map" not in result and "loads" not in result
    healthy = case_screen_view(
        study, ref=result["cases"]["rows"][0]["ref"], load=lambda _: run, map=False
    )
    assert healthy["statement"]["text"] == "No traffic is lost"
    assert healthy["losses"]["text"] == "No demand loses traffic"
    reopened = table_view(study, **result["cases"]["table_query"])
    assert case["case_ref"] in [row["case_ref"] for row in reopened["rows"]]
    no_threshold = study_view(study, selection=selection, limits=[])
    assert no_threshold["limits"] == []
    precise = study_view(
        study,
        selection=selection,
        limits=[{"metric": "delivery", "op": "ge", "exact": "1/3", "unit": None}],
    )
    assert precise["limits"][0]["input"] == "100/3"
    assert precise["limits"][0]["label"] == "Cases delivering ≥ 33.3333%"
    past = precise["distribution"]["past"]["label"]
    assert past == "Cases delivering < 33.3333%"
    assert no_threshold["distribution"]["past"]["label"] == "Cases losing traffic"
    assert (
        study_view(
            ScreenStudy.from_rows([replace(row, source=None)]), selection=selection
        )["source"]
        is None
    )

    result = variants_view(
        study, question=selection["question"], failures=selection["study"]
    )
    (source,) = result["sources"]
    profile = source["profile"]
    assert sum(
        Fraction(bar["width"]["exact"]) * Fraction(bar["height"]["exact"])
        for bar in profile["bars"]
    ) == Fraction(profile["total"]["exact"])
    (bar,) = profile["bars"]
    assert bar["kinds"] == ("cable",)
    assert bar["path"]["exact"] == bar["height"]["exact"]


def test_columns_separate_labels_from_reducers_on_pivot_and_csv(checked):
    _, _, study, selection = checked
    page = table_view(study, selection=selection, limit=1)
    lost = next(column for column in page["columns"] if column["key"] == "lost")
    assert (lost["label"], lost["summary_label"]) == (
        "Lost",
        "weighted mean by case probabilities",
    )
    assert (
        next(column for column in page["columns"] if column["key"] == "weight")[
            "summary_label"
        ]
        == "sum of case probabilities"
    )
    pivot = table_view(study, selection=selection, pivot="kind", value="lost")
    assert all(
        column["summary_label"] == "weighted mean by case probabilities"
        for column in pivot["columns"]
    )
    assert {column["pivot"]["value"] for column in pivot["columns"]} == {
        "No failure",
        "cable",
    }
    assert all(
        json.loads(column["key"]) == ["lost", column["pivot"]["value"]]
        for column in pivot["columns"]
    )
    values = {
        column["pivot"]["value"]: pivot["rows"][0][column["key"]]
        for column in pivot["columns"]
    }
    assert values["cable"]["exact"] == "10/1"
    assert "exact" not in values["No failure"]  # Zero probability in this study.
    pivot_csv = table_view(
        study, selection=selection, pivot="kind", value="lost", format="csv"
    )
    (exported,) = csv.DictReader(StringIO(pivot_csv))
    for column in pivot["columns"]:
        assert exported[f"{column['key']} statistic"] == column["summary_label"]
    csv_text = table_view(study, selection=selection, format="csv")
    heading, *rows = csv.reader(StringIO(csv_text))
    assert rows[1][heading.index("lost (Gb/s)")] == "10"
    assert len(rows) == page["total"] == 2
    second = table_view(study, selection=selection, cursor=page["next"], limit=1)
    assert second["rows"][0]["id"] != page["rows"][0]["id"]
    with pytest.raises(ScreenConflict):
        table_view(
            study, selection=selection, cursor=page["next"], sort=[{"key": "lost"}]
        )


@pytest.mark.parametrize(("key", "text"), [("case", "1"), ("affected", "ab")])
def test_tables_filter_by_displayed_case_and_failed_elements(checked, key, text):
    _, _, study, selection = checked
    query = dict(
        include_axes=True,
        table="cases",
        selection=selection,
        filters=[{"key": key, "text": text}],
    )
    table = table_view(study, **query)
    assert [row["case"] for row in table["rows"]] == [1]
    assert [
        row["case"]
        for row in csv.DictReader(StringIO(table_view(study, **query, format="csv")))
    ] == ["1"]


def test_tables_failure_name_uses_the_same_weight_as_the_typed_link(checked):
    _, _, study, selection = checked
    (original,) = study.rows
    failed = original.observations[-1]
    cable = {**failed.causes[0], "failure": "one-cable"}
    link = {**cable, "failure": "one-link"}
    mixed = replace(
        failed,
        causes=(cable, link),
        group_keys=(),
        weight_kind="occurrences",
        weight=Fraction(26),
        cause_weights=(((0,), Fraction(17)), ((1,), Fraction(9))),
    )
    study = ScreenStudy.from_rows([replace(original, observations=(mixed,))])
    request = dict(
        table="demands", include_axes=True, selection=selection, group_by=["demand"]
    )
    for condition in (
        {"text": "one-cable"},
        {"text": "cable"},
        {"op": "eq", "value": "one-cable"},
    ):
        query = {**request, "filters": [{"key": "kind", **condition}]}
        (row,) = table_view(study, **query)["rows"]
        assert row["weight"]["exact"] == "17/1"
        (exported,) = csv.DictReader(StringIO(table_view(study, **query, format="csv")))
        assert exported["weight"] == "17"
    # This caption describes alternative causes of the case, rather than a recorded combination.
    caption = {"key": "kind", "text": "one-cable + one-link"}
    (row,) = table_view(study, **request, filters=[caption])["rows"]
    assert row["weight"]["exact"] == "26/1"


@pytest.mark.parametrize("table", ["cases", "demands"])
@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("one-link", [("one-link + two-links", 2)]),
        ("two-links", [("one-link + two-links", 2), ("two-links", 3)]),
        ("one-link + two-links", [("one-link + two-links", 2)]),
    ],
)
def test_tables_filter_rules_that_acted_together(checked, table, name, expected):
    _, _, study, selection = checked
    (original,) = study.rows
    failed = original.observations[-1]
    cause = failed.causes[0]
    mixed = replace(
        failed,
        causes=(
            {**cause, "failure": "one-link"},
            {**cause, "failure": "two-links"},
        ),
        group_keys=(),
        weight_kind="occurrences",
        weight=Fraction(5),
        cause_weights=(((0, 1), Fraction(2)), ((1,), Fraction(3))),
    )
    study = ScreenStudy.from_rows([replace(original, observations=(mixed,))])
    request = dict(
        table=table, selection=selection, filters=[{"key": "kind", "text": name}]
    )
    for include_axes in (False, True):
        query = {**request, "include_axes": include_axes}
        rows = table_view(study, **query)["rows"]
        assert (
            sorted((row["kind"], Fraction(row["weight"]["exact"])) for row in rows)
            == expected
        )
        exported = csv.DictReader(StringIO(table_view(study, **query, format="csv")))
        assert (
            sorted((row["kind"], Fraction(row["weight"])) for row in exported)
            == expected
        )


@pytest.mark.parametrize(
    ("key", "text", "wanted"),
    [
        ("loss", "0", "all-delivered"),
        ("loss", "0.0", "all-delivered"),
        ("delivery", "0%", "none-delivered"),
        ("delivery", "100%", "all-delivered"),
    ],
)
def test_tables_filter_exact_zero_and_one_hundred_percent(checked, key, text, wanted):
    _, _, study, selection = checked
    (original,) = study.rows
    observation = original.observations[0]
    readings = [
        ("all-delivered", "0", "1"),
        ("almost-all", "0.03125", "0.997"),
        ("none-delivered", "10", "0"),
        ("almost-none", "9", "0.0003125"),
    ]
    study = ScreenStudy.from_rows(
        [
            replace(
                original,
                row=name,
                observations=(
                    replace(
                        observation,
                        readings={
                            **observation.readings,
                            "loss": Reading(Fraction(loss), "Gb/s"),
                            "delivery": Reading(Fraction(delivery)),
                        },
                    ),
                ),
            )
            for name, loss, delivery in readings
        ]
    )
    page = table_view(
        study,
        table="cases",
        selection=selection,
        include_axes=True,
        filters=[{"key": key, "text": text}],
    )
    assert [row["row"] for row in page["rows"]] == [wanted]


@pytest.mark.parametrize(
    ("key", "text", "message"),
    [
        ("delivery", "abc", "enter a numeric filter value"),
        ("case", "> x", "enter an integer"),
        ("loss", "10 Mb/s", "different units"),
    ],
)
def test_tables_report_invalid_filter_input(checked, key, text, message):
    _, _, study, selection = checked
    for format in ("json", "csv"):
        with pytest.raises(ValueError, match=message):
            table_view(
                study,
                table="cases",
                include_axes=True,
                selection=selection,
                filters=[{"key": key, "text": text}],
                format=format,
            )


def test_tables_number_filters_use_the_typed_precision_and_exact_operators(checked):
    _, _, study, selection = checked
    (original,) = study.rows
    (observation, *_) = original.observations
    rates = {
        "lower": "0.2485",
        "middle": "0.24933",
        "upper": "0.2495",
        "tiny": "0.000000001",
        "near-all": "0.999999999",
    }
    volume = ("Gb/s", "ms")
    amounts = {
        "lower": Reading(Fraction("8.82449"), volume),
        "middle": Reading(Fraction("1234.49"), volume),
        "upper": Reading(Fraction("8.8245"), volume),
        "tiny": Reading(Fraction("6.999"), volume, bound="at_least"),
        "near-all": Reading(None, reason="not-recorded"),
    }
    study = ScreenStudy.from_rows(
        [
            replace(
                original,
                row=name,
                observations=(
                    replace(
                        observation,
                        readings={
                            **observation.readings,
                            "delivery": Reading(Fraction(rate)),
                            "loss": amounts[name],
                        },
                    ),
                ),
            )
            for name, rate in rates.items()
        ]
    )

    def finds(key, text):
        response = table_view(
            study,
            table="cases",
            include_axes=True,
            selection=selection,
            filters=[{"key": key, "text": text}],
        )
        return {row["row"] for row in response["rows"]}

    assert finds("delivery", "24.9%") == {"lower", "middle"}
    assert finds("delivery", "24.933%") == {"middle"}
    assert finds("delivery", "=24.9%") == set()
    assert finds("delivery", "≥24.95%") == {"upper", "near-all"}
    assert finds("delivery", "<0.000001%") == {"tiny"}
    assert finds("delivery", ">99.999999%") == {"near-all"}
    assert finds("loss", "8.824 Mb") == {"lower"}
    assert finds("loss", "1,234") == {"middle"}
    assert finds("loss", "at least 6") == finds("loss", "6") == {"tiny"}
    assert finds("loss", "7") == set()
    assert (
        finds("loss", "Not recorded") == finds("loss", "not-recorded") == {"near-all"}
    )


def test_demand_mean_counts_only_runs_with_a_weighted_reading():
    column = Column("offered", "Offered", "metric", "mean_per_run")
    rows = [
        {
            "row": run,
            "offered": Reading(Fraction(offered), "Gb/s"),
            "weight": Reading(Fraction(weight)),
            "weight_kind": "occurrences",
        }
        for run, offered, weight in [("a", 6, 3), ("b", 5, 1), ("c", 99, 0)]
    ]
    average = _summary(rows, [column], run_count=6)["offered"]
    assert average.value == Fraction(11, 2)
    assert average.recording_label() == "2 of 6 runs"
    zero = {**rows[1], "offered": Reading(Fraction(0), "Gb/s")}
    average = _summary([rows[0], zero], [column], run_count=6)["offered"]
    assert average.value == 3
    assert average.recording_label() == "2 of 6 runs"


def test_table_aggregates_report_incomplete_readings(checked):
    _, _, study, selection = checked
    (row,) = study.rows

    def variant(name, amounts):
        return replace(
            row,
            row=name,
            coordinates={"design": name},
            observations=tuple(
                replace(
                    item,
                    readings={
                        **item.readings,
                        "p99": Reading(
                            Fraction(amount) if amount is not None else None,
                            reason="not-recorded" if amount is None else None,
                        ),
                    },
                )
                for item, amount in zip(row.observations, amounts, strict=True)
            ),
        )

    study = ScreenStudy.from_rows(
        [variant("Partial", (0, None)), variant("Empty", (None, None))]
    )
    request = dict(include_axes=True, selection=selection, table="cases")
    plain = table_view(study, **request)
    assert plain["summary"]["p99"]["exact"] == "0/1"
    assert plain["summary"]["p99"]["recording"] == {"recorded": 1, "total": 4}

    grouping = {"group_by": ["coordinate:design"]}
    grouped = table_view(study, **request, **grouping)
    assert "scale" not in {column["key"] for column in grouped["columns"]}
    values = {row["coordinate:design"]: row["p99"] for row in grouped["rows"]}
    assert values["Partial"]["recording"] == {"recorded": 1, "total": 2}
    assert values["Empty"]["recording"] == {"recorded": 0, "total": 2}
    assert values["Empty"]["state"] == "Not recorded"
    assert (
        values["Empty"]["message"]
        == "The selected records do not contain this reading."
    )
    assert "exact" not in values["Empty"]

    for dimensions in (grouping, {"pivot": "coordinate:design", "value": "p99"}):
        exported = table_view(study, **request, **dimensions, format="csv")
        assert "1 of 2 recorded" in exported and "0 of 2 recorded" in exported
        assert "Not recorded" in exported
        assert all(
            not name.startswith("scale")
            for name in next(csv.reader(StringIO(exported)))
        )


def test_table_distinguishes_unrecorded_inapplicable_and_undefined_readings(checked):
    _, _, study, selection = checked
    (row,) = study.rows
    values = {
        "Measured": Reading(Fraction(3, 2)),
        "Unrecorded": Reading(None, reason="not-recorded"),
        "Inapplicable": Reading(None, reason="placement-unavailable"),
        "Undefined": Reading(None, reason="no-delivered-paths"),
    }
    groups = []
    for name, value in values.items():
        groups.append(
            replace(
                row,
                row=name,
                coordinates={"state": name, "design": "Together"},
                observations=(
                    replace(
                        row.observations[0],
                        readings={**row.observations[0].readings, "p99": value},
                    ),
                ),
            )
        )
    study = ScreenStudy.from_rows(groups)
    request = dict(include_axes=True, selection=selection, table="cases")
    plain = table_view(study, **request)
    raw = {item["coordinate:state"]: item["p99"] for item in plain["rows"]}
    assert raw["Unrecorded"]["reason"] == "not-recorded"
    assert raw["Inapplicable"]["reason"] == "placement-unavailable"
    assert raw["Undefined"]["reason"] == "no-delivered-paths"
    assert raw["Unrecorded"]["state"] == "Not recorded"
    assert raw["Inapplicable"]["state"] == "Not calculated"
    assert raw["Undefined"]["state"] == "No delivered paths"

    def assert_partial(value):
        assert value["exact"] == "3/2"
        assert value["recording"]["recorded"] == 1
        assert value["recording"]["total"] == 3
        assert value["recording"]["label"] == "1 of 3 cases"
        assert value["recording"]["reasons"] == {
            "not-recorded": 1,
            "no-delivered-paths": 1,
        }
        assert "No traffic reached a destination" in value["recording"]["message"]
        assert "Not recorded" in value["recording"]["message"]
        assert {
            item["reason"]: (item["state"], item["message"])
            for item in value["recording"]["omissions"]
        } == {
            "not-recorded": (
                "Not recorded",
                "The selected records do not contain this reading.",
            ),
            "no-delivered-paths": (
                "No delivered paths",
                "No traffic reached a destination.",
            ),
        }

    assert_partial(plain["summary"]["p99"])
    grouping = {"group_by": ["coordinate:design"]}
    grouped = table_view(study, **request, **grouping)
    assert_partial(grouped["rows"][0]["p99"])
    separate = table_view(study, **request, group_by=["coordinate:state"])
    by_state = {row["coordinate:state"]: row["p99"] for row in separate["rows"]}
    assert by_state["Inapplicable"] == raw["Inapplicable"]
    assert by_state["Unrecorded"]["reason"] == "not-recorded"
    assert by_state["Unrecorded"]["recording"] == {"recorded": 0, "total": 1}
    assert by_state["Undefined"]["reason"] == "no-delivered-paths"
    assert by_state["Undefined"]["recording"]["label"] == "0 of 1 case"

    pivoting = {"pivot": "coordinate:design", "value": "p99"}
    pivot = table_view(study, **request, **pivoting)
    (column,) = pivot["columns"]
    assert_partial(pivot["rows"][0][column["key"]])

    def records(**options):
        return list(
            csv.DictReader(
                StringIO(table_view(study, **request, **options, format="csv"))
            )
        )

    csv_rows = {row["coordinate:state"]: row for row in records()}
    assert csv_rows["Unrecorded"]["p99"] == "Not recorded"
    assert (
        csv_rows["Inapplicable"]["p99"] == csv_rows["Inapplicable"]["p99 reason"] == ""
    )
    assert csv_rows["Undefined"]["p99"] == ""
    assert csv_rows["Undefined"]["p99 reason"] == "No traffic reached a destination."
    for (record,), key in (
        (records(**grouping), "p99"),
        (records(**pivoting), column["key"]),
    ):
        assert record[key] == "1.5"
        assert record[f"{key} recording"] == "1 of 3 cases"
        assert "No traffic reached a destination" in record[f"{key} reason"]
        assert "Not recorded" in record[f"{key} reason"]


def test_table_refuses_a_mixed_unit_filter_and_exports_row_units(checked):
    _, _, study, selection = checked
    (row,) = study.rows

    def with_unit(name, unit, value):
        return replace(
            row,
            row=name,
            coordinates={"design": name},
            observations=tuple(
                replace(
                    item,
                    readings={**item.readings, "loss": Reading(Fraction(value), unit)},
                )
                for item in row.observations
            ),
        )

    study = ScreenStudy.from_rows(
        [with_unit("G", "Gb/s", 5), with_unit("M", "Mb/s", 5000)]
    )
    request = dict(include_axes=True, selection=selection, table="cases")
    for clause in (
        {"key": "loss", "text": ">0"},
        {"key": "loss", "op": "gt", "value": {"exact": "0", "unit": None}},
    ):
        with pytest.raises(ValueError, match="different units"):
            table_view(study, **request, filters=[clause])
    exported = table_view(study, **request, format="csv")
    rows = list(csv.DictReader(StringIO(exported)))
    assert {(row["loss (mixed units)"], row["loss unit"]) for row in rows} == {
        ("5", "Gb/s"),
        ("5000", "Mb/s"),
    }
    grouped = table_view(study, **request, group_by=["kind"])
    assert any(column["key"] == "loss" for column in grouped["columns"])
    assert {row["loss"]["reason"] for row in grouped["rows"]} == {"mixed-units"}


def test_csv_exports_decimal_half_with_units_and_json_preserves_the_fraction(tmp_path):
    source = tmp_path / "half.yaml"
    source.write_text(
        STATIC.replace("capacity: 10", "capacity: 5").replace("study: {}\n", "")
    )
    job = ModelJob("half", source, tmp_path / "half.run.json", workers=1)
    run = _publish(job, _run_job(job))
    study = ScreenStudy.from_runs([run])
    request = {"selection": {"question": "placed"}, "table": "cases"}
    table = table_view(study, **request)
    (healthy,) = (row for row in table["rows"] if row["healthy"])
    assert healthy["delivery"]["exact"] == "1/2"
    assert healthy["lost"]["exact"] == "5/1"
    rows = list(csv.DictReader(StringIO(table_view(study, format="csv", **request))))
    (healthy_csv,) = (row for row in rows if row["case"] == str(healthy["case"]))
    assert healthy_csv["delivery"] == "0.5"
    assert healthy_csv["lost (Gb/s)"] == "5"


def test_study_and_tables_accept_a_long_exact_threshold(checked):
    _, _, study, selection = checked
    (row,) = study.rows
    # The value and threshold have the same float but fall on different sides.
    denominator = 10**6000 + 1
    amount = Fraction(denominator - 1, 2 * denominator)
    exact = "1" + "0" * 6000 + "/2" + "0" * 5999 + "2"
    observations = tuple(
        replace(item, readings={**item.readings, "delivery": Reading(amount)})
        for item in row.observations
    )
    study = ScreenStudy.from_rows([replace(row, observations=observations)])
    limit = {"metric": "delivery", "op": "ge", "exact": exact, "unit": None}
    answer = study_view(study, selection=selection, limits=[limit])
    (offered,) = answer["limits"]
    assert read_fraction(offered["exact"]) == amount
    assert read_fraction(offered["input"]) == 100 * amount
    options = dict(selection=selection, table="cases", group_by=["variant"])
    for bound, matched in ((exact, True), ("1/2", False)):
        filters = [
            {"key": "delivery", "op": "ge", "value": {"exact": bound, "unit": None}}
        ]
        found = table_view(study, **options, filters=filters)
        assert bool(found["rows"]) == matched
        if matched:
            (grouped,) = found["rows"]
            assert read_fraction(grouped["delivery"]["exact"]) == amount
            data = table_view(study, **options, filters=filters, format="csv")
            (exported,) = list(csv.DictReader(StringIO(data)))
            assert exported["delivery"] == "0.5"


def test_table_axes_keep_typed_coordinates_and_metric_names_separate(checked):
    _, _, study, selection = checked
    (row,) = study.rows
    row = replace(
        row,
        observations=tuple(
            replace(
                item, readings={**item.readings, "p99": Reading(Fraction(case + 2))}
            )
            for case, item in enumerate(row.observations)
        ),
    )
    point = {"loss": "east", "seed": 11}
    other = {"loss": "west", "seed": "11"}
    study = ScreenStudy.from_rows(
        [replace(row, coordinates=point), replace(row, row="other", coordinates=other)],
        expected=[row.row, "other", "missing"],
        report={"coordinates": {row.row: point, "other": other, "missing": point}},
    )
    options = dict(include_axes=True, selection=selection, table="cases")
    filters = [{"key": "coordinate:seed", "text": "=11"}]
    sort = [{"key": "loss", "order": "desc"}]
    page = table_view(study, **options, filters=filters, sort=sort, limit=1)
    assert page["columns"][0]["key"] == "case"
    fields = {column["key"]: column for column in page["available_columns"]}
    assert not fields.keys() & {"seed", "variant", "lost"}
    assert fields["coordinate:seed"]["choices"] == [
        {"value": 11, "typed": "11", "label": "11 (number)", "rows": 2},
        {"value": "11", "typed": '"11"', "label": "11 (text)", "rows": 2},
    ]
    assert fields["coordinate:loss"]["label"] == "loss (axis)"
    assert not fields["scale"]["available"]
    assert "scale" not in {column["key"] for column in page["columns"]}
    assert (page["matched"], page["available"], page["missing_count"]) == (2, 4, 1)
    second = table_view(
        study, **options, filters=filters, sort=sort, limit=1, cursor=page["next"]
    )
    assert page["offset"] == 0 and second["offset"] == 1 and second["previous"]
    exported = list(
        csv.DictReader(
            StringIO(
                table_view(study, **options, filters=filters, sort=sort, format="csv")
            )
        )
    )
    for data, exported_row in zip(
        [*page["rows"], *second["rows"]], exported, strict=True
    ):
        assert data["coordinate:loss"] == exported_row["coordinate:loss"] == "east"
        assert data["coordinate:seed"] == 11
        assert data["loss"]["approx"] == float(exported_row["loss (Gb/s)"])
    grouped = table_view(
        study,
        **options,
        group_by=["coordinate:loss"],
        pivot="coordinate:seed",
        value="p99",
    )
    measures = [column for column in grouped["columns"] if column["kind"] == "metric"]
    assert {column["summary_label"] for column in measures} == {"maximum across cases"}
    assert {type(column["pivot"]["value"]) for column in measures} == {int, str}
    assert all(
        json.loads(column["key"]) == ["p99", column["pivot"]["value"]]
        for column in measures
    )
    pivot_options = dict(
        options,
        group_by=["coordinate:loss"],
        pivot="coordinate:seed",
        value="p99",
    )
    sort = [{"key": '["p99","11"]', "order": "desc"}]
    assert table_view(study, **pivot_options, sort=sort)["sort"] == sort
    with pytest.raises(ValueError, match="Choose a visible table column"):
        table_view(study, **pivot_options, sort=[{"key": 'p99:"11"', "order": "desc"}])
    assert {
        row[column["key"]]["exact"]
        for row in grouped["rows"]
        for column in measures
        if row.get(column["key"], {}).get("exact")
    } == {"3/1"}


@pytest.mark.parametrize(("design", "typed"), [(0, "0"), (20.0, "20.0")])
def test_grouped_table_link_keeps_one_copy_of_an_existing_filter(
    checked, design, typed
):
    _, _, original, selection = checked
    study = ScreenStudy.from_rows(
        [replace(original.rows[0], coordinates={"design": design})]
    )
    grouped = table_view(
        study,
        selection=selection,
        include_axes=True,
        filters=[
            {"key": "coordinate:design", "text": f"={typed}"},
            {"key": "case", "op": "ge", "value": 0},
        ],
        group_by=["coordinate:design", "kind"],
    )
    assert len(grouped["rows"]) == 2
    for row in grouped["rows"]:
        opened = table_view(study, **row["table_query"])
        assert opened["filters"][0]["typed"] == typed
        assert [(f["key"], f["op"], f["value"]) for f in opened["filters"]] == [
            ("coordinate:design", "eq", design),
            ("case", "ge", 0),
            ("kind", "eq", row["kind"]),
        ]
        assert opened["total"] == 1
        assert opened["summary"]["loss"] == row["loss"]


def test_table_cells_keep_their_reducers_when_opened(checked):
    _, run, checked_study, selection = checked
    original = checked_study.rows[0]
    with_extra = {
        case: (unit, quantum, (*demands, ("extra", "A", "B", 6, 0)))
        for case, (unit, quantum, demands) in original.demand_readings.items()
    }
    coordinates = [(7, 11), (7, 12), (10, 11), (10, 12), (10, 13)]
    study = ScreenStudy.from_rows(
        [
            replace(
                original,
                row=f"c{capacity}s{seed}",
                coordinates={"capacity": capacity, "seed": seed},
                demand_readings=with_extra
                if (capacity, seed) == (7, 11)
                else original.demand_readings,
                cost={
                    "totals": {"capex": Fraction(capacity), "power": Fraction(seed)},
                    "parts": [
                        {
                            "item": ["platforms", None],
                            "label": "Router platforms",
                            "capex": Fraction(capacity),
                            "power": Fraction(seed),
                        }
                    ],
                },
            )
            for capacity, seed in coordinates
        ]
    )
    options = dict(include_axes=True, selection=selection, load=lambda _: run)
    group = ["coordinate:capacity"]

    def cells(answer, pivot_metric=None):
        compared = set()
        for row in answer["rows"]:
            for column in answer["columns"]:
                key = column["key"]
                if column["kind"] != "metric" or not row.get(key, {}).get("exact"):
                    continue
                query = row["table_query"]
                filters = [*query["filters"], *column.get("filters", [])]
                opened = table_view(
                    study, **{**query, "filters": filters}, load=lambda _: run
                )
                metric = pivot_metric or key
                assert row[key] == opened["summary"][metric], (
                    answer["table"],
                    filters,
                    key,
                )
                compared.add(metric)
        return compared

    for tab in ("cases", "runs", "demands", "link_loads", "cost"):
        metrics = cells(table_view(study, **options, table=tab, group_by=group))
        assert metrics, tab
        for metric in sorted(metrics):
            assert cells(
                table_view(
                    study,
                    **options,
                    table=tab,
                    group_by=group,
                    pivot="coordinate:seed",
                    value=metric,
                ),
                pivot_metric=metric,
            ) == {metric}, (tab, metric)

    grouped = table_view(study, **options, table="demands", group_by=[*group, "demand"])
    (extra,) = [row for row in grouped["rows"] if row["demand"] == "extra"]
    assert extra["offered"]["exact"] == "6/1"
    assert extra["offered"]["recording"]["label"] == "1 of 2 runs"
    opened = table_view(study, **extra["table_query"], load=lambda _: run)
    assert opened["summary"]["offered"] == extra["offered"]
    assert (opened["summary"]["present_runs"], opened["summary"]["selected_runs"]) == (
        1,
        2,
    )


def test_case_sentence_rounds_without_changing_loss_amounts():
    from netlab._screen_case import _static_losses

    offered = 462154 * 32
    lost = 849277
    healthy = {
        "demand": "d",
        "offered_units": offered,
        "delivered_units": offered,
        "lost_path_units": 0,
        "lost_capacity_units": 0,
        "excused_units": 0,
    }
    affected = {
        **healthy,
        "delivered_units": offered - lost,
        "lost_capacity_units": lost,
    }
    statement, _, _ = _static_losses(
        {"q": "1/32", "rate_unit": "Gb/s", "result": {"kind": "placement"}},
        {
            "state": [],
            "drained": {"hard": {}, "soft": {}},
            "cases": [
                {"down": {}, "drop": {}, "circuits": [], "demands": [healthy]},
                {
                    "down": {"links": ["l"]},
                    "drop": {},
                    "circuits": [],
                    "demands": [affected],
                },
            ],
        },
        1,
        None,
    )
    assert statement["text"] == "26\u202f540 of 462\u202f154 Gb/s lost (6%)"
    assert statement["details"] == ["Not enough capacity 26\u202f540"]
    assert statement["lost"]["exact"] == "849277/32"


def test_paged_link_loads_match_the_complete_table(tmp_path):
    jobs = []
    snapshots = {}
    directions = [
        (name, a, b) for name in ("z%70", "a") for a, b in (("A", "B"), ("B", "A"))
    ]
    capacities = [["20", "0", None, "8"], ["10", "0", "4", "8"]]
    wide = "1/1" + "0" * 4_399 + "1"
    amounts = [{"0": wide, "1": "0", "2": "2"}, {"0": "3", "2": "4", "3": "9"}]
    units = {"first": "Gb/s", "second": "Tb/s"}
    for row, unit in units.items():
        model = yaml.safe_load(STATIC)
        model.pop("study")
        model["units"]["rate"] = unit
        jobs.append(ModelJob(row, model, tmp_path / f"{row}.run.json", workers=1))
    batch = run_jobs(jobs)
    runs = {job.row: batch[job.row] for job in jobs}
    records = {run.content_sha256: run for run in runs.values()}
    for run in records.values():
        assert run.status == "completed", run.issues
        snapshots[run.content_sha256] = {
            "directions": directions,
            "capacities": capacities,
            "members": {},
            "cases": {
                demand_address("placed", 0, index): (units[run.row], index, values)
                for index, values in enumerate(amounts)
            },
        }

    def compare(study, filters):
        options = dict(
            table="link_loads",
            selection={"question": "placed"},
            include_axes=True,
            load=records.__getitem__,
            loads=lambda revisions: {ref: snapshots[ref] for ref in revisions},
        )
        # A disjunction takes the complete calculation path, even with one
        # alternative. Both forms select exactly the same directions.
        complete = table_view(
            study,
            **options,
            filters=[{"any": [item]} for item in filters]
            or [{"any": [{"key": "case", "op": "ge", "value": 0}]}],
            limit=500,
        )
        cursor = None
        for offset in range(0, complete["total"], 3):
            page = table_view(study, **options, filters=filters, cursor=cursor, limit=3)
            assert page["offset"] == offset
            assert page["rows"] == complete["rows"][offset : offset + 3]
            for key in ("available", "matched", "total", "summary"):
                assert page[key] == complete[key]
            cursor = page["next"]
        assert cursor is None
        return complete

    one = ScreenStudy.from_runs([runs["first"]])
    full = compare(one, [])
    assert full["total"] == 8
    assert full["summary"]["load"]["exact"] == "9/1"
    assert full["summary"]["capacity"]["exact"] == "20/1"
    assert full["summary"]["utilization"]["exact"] == "9/8"
    (wide_row,) = (
        row
        for row in full["rows"]
        if (row["case"], row["link"], row["from"]) == (0, "z%70", "A")
    )
    assert wide_row["load"]["exact"] == wide
    filtered = compare(one, [{"key": "link", "op": "eq", "value": "z%70"}])
    assert filtered["total"] == 4
    assert [row["link"] for row in filtered["rows"]] == ["z%70"] * 4
    mixed = compare(ScreenStudy.from_runs(runs.values()), [])
    assert mixed["total"] == 16
    assert mixed["summary"]["load"]["reason"] == "mixed-units"
    assert mixed["summary"]["capacity"]["reason"] == "mixed-units"
    assert mixed["summary"]["utilization"]["exact"] == "9/8"


def test_tables_order_the_numbers_in_names_as_numbers(tmp_path):
    model = yaml.safe_load(STATIC)
    model.pop("study")
    names = [f"r{i}" for i in range(1, 12)]
    model["network"]["links"] = {
        name: {"ends": ["A", "B"], "capacity": 10} for name in names
    }
    model["demands"] = {
        name: {"source": "A", "destination": "B", "rate": 1} for name in names
    }
    model["questions"]["placed"]["demands"] = "*"
    model["failures"] = {"cable": {"links": "*", "any": 1}}
    jobs = [
        ModelJob(f"s-{i}", model, tmp_path / f"s-{i}.run.json", workers=1)
        for i in (10, 2, 1)
    ]
    batch = run_jobs(jobs)
    runs = [batch[job.row] for job in jobs]
    assert [run.status for run in runs] == ["completed"] * 3, runs[0].issues
    study = ScreenStudy.from_runs(runs)
    options = dict(
        selection={"question": "placed"},
        limit=500,
        load=lambda ref: next(run for run in runs if run.content_sha256 == ref),
    )
    records = ["s-1", "s-2", "s-10"]
    cases = [(row, case) for row in records for case in range(len(names) + 1)]

    rows = table_view(study, table="cases", **options)["rows"]
    assert [(row["row"], row["case"]) for row in rows] == cases
    exported = table_view(study, table="cases", format="csv", **options)
    lines = list(csv.DictReader(StringIO(exported)))
    assert [int(line["case"]) for line in lines] == [case for _, case in cases]

    # A page of demands or link loads has a path of its own to the same order.
    whole = [{"any": [{"key": "case", "op": "ge", "value": 0}]}]
    for table, key, order in (
        ("demands", "demand", names),
        ("link_loads", "link", [name for name in names for _ in range(2)]),
    ):
        expected = [(row, case, name) for row, case in cases for name in order]
        for filters in ([], whole):
            view = table_view(study, table=table, filters=filters, **options)
            shown = [(row["row"], row["case"], row[key]) for row in view["rows"]]
            assert shown == expected[: len(shown)] and len(shown) > 300

    one = [{"key": "case", "op": "eq", "value": 0}]
    for order, wanted in (("asc", names), ("desc", names[::-1])):
        view = table_view(
            ScreenStudy.from_runs(runs[:1]),
            table="demands",
            filters=one,
            sort=[{"key": "demand", "order": order}],
            **options,
        )
        assert [row["demand"] for row in view["rows"]] == wanted


def test_parallel_links_keep_distinct_labels_in_link_loads(tmp_path):
    model = yaml.safe_load(STATIC)
    model.pop("study")
    model.pop("failures")
    model["questions"]["placed"].pop("failures")
    model["network"]["nodes"].update(C={}, D={})
    model["network"]["links"] = {
        name: {"ends": ["A", "B"], "capacity": 10}
        for name in ("1", "link:A:B:1", "link:A:B:2")
    }
    model["network"]["links"].update(
        {
            "link:C:D:1": {"ends": ["C", "D"], "capacity": 10},
            "link:C:D:2": {"ends": ["C", "D"], "capacity": 10},
        }
    )
    job = ModelJob("runs", model, tmp_path / "parallel.run.json", workers=1)
    run = run_jobs((job,))[job.row]
    assert run.status == "completed", run.issues
    view = table_view(
        ScreenStudy.from_runs([run]),
        table="link_loads",
        selection={"question": "placed"},
        filters=[{"key": "case", "op": "eq", "value": 0}],
        load=lambda _: run,
    )
    labels = {
        row["link"]: row.get("labels", {}).get("link", row["link"])
        for row in view["rows"]
        if row["from"] in {"A", "C"}
    }
    assert labels == {
        "1": "1",
        "link:A:B:1": "link:A:B:1",
        "link:A:B:2": "link:A:B:2",
        "link:C:D:1": "1 · C ↔ D",
        "link:C:D:2": "2 · C ↔ D",
    }
    assert run.model is not None
    network = topology(run.model)
    inventory = record_links(network, PlaceNames(network), "", 0)
    assert {row[0]: row[-1] for row in inventory["rows"]} == labels


def test_replayed_loads_match_recorded_directions(tmp_path, monkeypatch):
    from netlab import _screen_loads

    with monkeypatch.context() as without_loads:
        without_loads.setattr(
            _screen_loads, "placement_load_selection", lambda request: None
        )
        old_dir = tmp_path / "old"
        old_dir.mkdir()
        _, _, old = publish_study(old_dir)

    def not_recomputed(*args, **kwargs):
        pytest.fail("The run or table repeated a placement to obtain its loads")

    with monkeypatch.context() as without_replay:
        without_replay.setattr(_screen_loads, "_collect", not_recomputed)
        _, output, new = publish_study(tmp_path)

    raw = json.loads(output.read_text())
    (question,) = raw["questions"]
    (answer,) = question["observation"]["document"]["answers"]
    (study,) = answer["result"]["studies"]
    control, failed = study["cases"]
    assert study["selected_cases"] == [0, 1]
    (control_scopes,) = control["readings"]["case.selected_loads"]["values"]
    (failed_scopes,) = failed["readings"]["case.selected_loads"]["values"]
    assert [scope["loads"] for scope in control_scopes] == [{"ab": {"A": 10}}]
    assert [scope["loads"] for scope in failed_scopes] == [{}]
    assert [
        scope["nonzero_directions"] for scope in (*control_scopes, *failed_scopes)
    ] == [1, 0]

    for run, source in ((old, "recomputed"), (new, "recorded")):
        study = ScreenStudy.from_runs([run])
        selection = {"question": "placed", "study": "cable", "state": []}
        cases = table_view(study, selection=selection)["rows"]
        chosen = next(row["case_ref"] for row in cases if row["healthy"])

        options = dict(
            selection=selection,
            table="link_loads",
            load=lambda _, record=run: record,
            include_axes=True,
        )
        with monkeypatch.context() as without_replay:
            without_replay.setattr(_screen_loads, "_collect", not_recomputed)
            cross_case = table_view(study, **options)
        assert [row["case"] for row in cross_case["rows"]] == [0, 0, 1, 1]
        assert [row["capacity"]["exact"] for row in cross_case["rows"]] == [
            "10/1",
            "10/1",
            "0/1",
            "0/1",
        ]
        if source == "recomputed":
            assert all(
                row["load"]["state"] == "Not recorded" for row in cross_case["rows"]
            )
            assert {col["key"] for col in cross_case["columns"]} >= {"load", "capacity"}
            csv_rows = list(
                csv.DictReader(StringIO(table_view(study, **options, format="csv")))
            )
            assert {row["load (Gb/s)"] for row in csv_rows} == {"Not recorded"}
        else:
            assert [row["load"]["exact"] for row in cross_case["rows"]] == [
                "10/1",
                "0/1",
                "0/1",
                "0/1",
            ]
            grouped = table_view(study, **options, group_by=["link"])
            (largest,) = grouped["rows"]
            assert largest["load"]["exact"] == "10/1"
            failed = table_view(
                study,
                **options,
                filters=[{"key": "link", "text": "=ab"}, {"key": "case", "text": "=1"}],
            )
            assert [row["case"] for row in failed["rows"]] == [1, 1]
        answer = case_screen_view(
            study, ref=chosen, load=lambda _, record=run: record, loads=True
        )
        loads = answer["loads"]
        assert loads["source"] == source
        table = table_view(
            study, **loads["table_query"], load=lambda _, record=run: record
        )
        assert all(row["case_ref"] == chosen for row in table["rows"])
        assert {
            (row["link"], row["from"], row["load"]["exact"]) for row in table["rows"]
        } == {("ab", "A", "10/1"), ("ab", "B", "0/1")}


def test_timed_case_integrates_the_displayed_loss(tmp_path):
    job = ModelJob(
        "timed",
        MODEL,
        tmp_path / "time.run.json",
        workers=1,
        time_outputs=TimeSelection(delivery=True, loads=True),
    )
    run = run_jobs([job])[job.row]
    study = ScreenStudy.from_runs([run])
    (failed,) = [
        row for row in study.rows[0].observations if row.ref.timed and not row.healthy
    ]
    case = case_screen_view(study, ref=failed.ref.view(), load=lambda _: run, map=False)
    duration_loss = [
        (
            Fraction(row["stop"]["exact"]) - Fraction(row["start"]["exact"]),
            Fraction(row["lost"]["exact"]),
        )
        for row in case["timeline"]["intervals"]
    ]
    assert duration_loss == [(50, 5), (50, 0)]
    assert (
        sum(duration * loss for duration, loss in duration_loss)
        == Fraction(case["statement"]["lost"]["exact"])
        == 250
    )
    assert case["source"] == {
        "id": None,
        "name": MODEL.name,
        "sha256": f"sha256:{sha256(MODEL.read_bytes()).hexdigest()}",
    }
    overview = variants_view(
        study, question="timed", failures=failed.study, use_study_question=True
    )
    (variant,) = overview["timed_overview"]
    assert variant["failures"] == 1
    assert variant["metrics"]["loss"]["value"]["exact"] == "250/1"
    assert variant["metrics"]["loss"]["bound"] == "exact"
    assert variant["metrics"]["loss_during"]["positive"] == 1
    assert variant["metrics"]["loss_after"]["positive"] == 0
    assert variant["series"]["loss_after"] == [[1, 0]]
    assert variant["metrics"]["loss"]["case_ref"] == failed.ref.view()
    assert variant["worst"]["case_ref"] == failed.ref.view()
    assert variant["worst"]["readings"]["time_with_loss"]["exact"] == "50/1"
    unavailable = {
        "missing": {
            "reason": "record-missing",
            "message": "Record not found at missing.json.",
            "args": {},
        },
        "reading": {
            "reason": "record-reading",
            "message": "The published record is still being read.",
            "args": {},
        },
    }
    planned = ScreenStudy.from_rows(
        study.rows,
        expected=(run.row, *unavailable),
        report={
            "axis": "design",
            "coordinates": {
                name: {"design": "Plan", "seed": seed}
                for seed, name in enumerate((run.row, *unavailable), 1)
            },
        },
        unavailable=unavailable,
    )
    (partial,) = variants_view(
        planned, question="timed", failures=failed.study, use_study_question=True
    )["timed_overview"]
    gaps = partial["metrics"]["loss"]["gaps"]
    assert {(gap["state"], gap["message"], gap["count"]) for gap in gaps} == {
        ("Not recorded", item["message"], 1) for item in unavailable.values()
    }
    table = table_view(study, selection={"question": "timed"}, table="runs")
    tabs = {item["key"]: item for item in table["tables"]}
    assert not tabs["demands"]["available"] and not tabs["link_loads"]["available"]


def test_study_calls_a_loss_after_convergence_what_the_case_does(tmp_path):
    """A placement answers for it, and the end of the run has a name of its own."""
    declared = yaml.safe_load(MODEL.read_text())
    declared["demands"]["d"] |= {"rate": 12, "scale": {"values": [1, 2], "every": 60}}
    declared["questions"]["static"] |= {"failures": ["cut"], "at": 0}
    both = tmp_path / "both.yaml"
    both.write_text(yaml.safe_dump(declared))
    del declared["questions"]["static"]
    alone = tmp_path / "alone.yaml"
    alone.write_text(yaml.safe_dump(declared))
    found = {}
    for source in (both, alone):
        job = ModelJob(
            source.stem,
            source,
            tmp_path / f"{source.stem}.run.json",
            workers=1,
            time_outputs=TimeSelection(delivery=True),
        )
        run = run_jobs([job])[job.row]
        study = ScreenStudy.from_summaries(
            [json.loads(json.dumps(screen_summary(run)))]
        )
        (failed,) = [
            row
            for row in study.rows[0].observations
            if row.ref.timed and not row.healthy
        ]
        overview = variants_view(
            study, question="timed", failures=failed.study, use_study_question=True
        )
        metrics = overview["timed_overview"][0]["metrics"]
        keys = "loss_after", "loss_simulated", "loss_at_end"
        shown = [metrics[key]["value"]["approx"] for key in keys]
        text = table_view(
            study, selection={"question": "timed"}, table="case_summary", format="csv"
        )
        row = next(
            row for row in csv.DictReader(StringIO(text)) if row["failed_elements"]
        )
        assert [float(Fraction(row[key])) for key in keys] == shown
        ref = metrics["loss_after"]["case_ref"]
        case = RunExplorer(run).failure("timed", run=ref["run_index"])["row"]
        assert case["readings"]["after"]["value"]["approx"] == shown[0]
        if case["simulated"]:
            assert case["readings"]["simulated"]["value"]["approx"] == shown[1]
        found[source.stem] = shown
    # B-D fails: C has room for 11 of the 12 at first, and of the 24 after 60 ms.
    late = pytest.approx(13 / 24)
    assert found == {"both": [pytest.approx(1 / 12), late, late], "alone": [late] * 3}


def test_a_timed_case_without_traffic_has_no_share_of_loss(tmp_path):
    source = tmp_path / "empty.yaml"
    text = MODEL.read_text()
    assert text.count("rate: 10}") == 1
    source.write_text(text.replace("rate: 10}", "rate: 0}"))
    job = ModelJob(
        "empty",
        source,
        tmp_path / "empty.run.json",
        workers=1,
        time_outputs=TimeSelection(delivery=True),
    )
    study = ScreenStudy.from_runs([_publish(job, _run_job(job))])
    table = table_view(study, selection={"question": "timed"}, table="case_summary")
    labels = {column["key"]: column["label"] for column in table["columns"]}
    assert labels["loss_simulated"] == "Lost traffic at simulation end"
    assert labels["loss_at_end"] == "Final loss, even without convergence"
    text = table_view(
        study, selection={"question": "timed"}, table="case_summary", format="csv"
    )
    (row,) = csv.DictReader(StringIO(text))
    for name in (
        "loss_share",
        "loss_during",
        "loss_after",
        "loss_simulated",
        "loss_at_end",
    ):
        assert (row[name], row[f"{name} reason"]) == ("", "No traffic was offered.")


def test_a_stopped_run_keeps_the_loss_that_its_placement_gives(tmp_path, monkeypatch):
    """The end of the run is unknown, and the network after convergence is not."""
    from netlab_sim import frontend

    solve = frontend.run
    monkeypatch.setattr(
        frontend, "run", lambda *args, **kwargs: solve(*args, event_budget=6, **kwargs)
    )
    declared = yaml.safe_load(MODEL.read_text())
    declared["demands"]["d"]["rate"] = 12
    declared["questions"]["static"]["failures"] = ["cut"]
    source = tmp_path / "stopped.yaml"
    source.write_text(yaml.safe_dump(declared))
    job = ModelJob(
        "stopped",
        source,
        tmp_path / "stopped.run.json",
        workers=1,
        time_outputs=TimeSelection(delivery=True),
    )
    run = _publish(job, _run_job(job))
    study = ScreenStudy.from_summaries([json.loads(json.dumps(screen_summary(run)))])
    (failed,) = [
        row for row in study.rows[0].observations if row.ref.timed and not row.healthy
    ]
    assert failed.time_stop is not None
    (variant,) = variants_view(
        study, question="timed", failures=failed.study, use_study_question=True
    )["timed_overview"]
    after = variant["metrics"]["loss_after"]
    # B-D fails, and C has room for 11 of the 12.
    assert (after["value"]["exact"], after["bound"], after["gaps"]) == (
        "1/12",
        "exact",
        [],
    )
    assert variant["series"]["loss_after"] == [[1, pytest.approx(1 / 12)]]
    case = RunExplorer(run).failure("timed", run=failed.ref.index)["row"]
    assert case["readings"]["after"]["value"] == after["value"]
    (stop,) = variant["stopped"]
    assert stop["count"] == 1
    assert (stop["state"], stop["message"]) == (
        "Not reached",
        "Not reached before the end of the run: budget exceeded.",
    )
    cases = table_view(study, selection={"question": "timed"}, table="case_summary")
    (case_stop,) = [
        row["time_status_detail"] for row in cases["rows"] if row.get("time_status")
    ]
    assert case_stop == {key: stop[key] for key in ("reason", "state", "message")}
    for key in ("loss_during", "loss_simulated", "loss_at_end"):
        reading = variant["metrics"][key]
        assert reading["value"] is None and reading["gaps"][0]["kind"] == "stopped"
    text = table_view(
        study, selection={"question": "timed"}, table="case_summary", format="csv"
    )
    (row,) = [row for row in csv.DictReader(StringIO(text)) if row["failed_elements"]]
    assert (
        float(row["loss_after"]) == after["value"]["approx"]
        and row["time_status"] == "budget_exceeded"
    )
    for key in ("loss_simulated", "loss_at_end"):
        assert not row[key] and row[f"{key} reason"]


def test_incomplete_timed_case_bounds_the_volume_but_does_not_rank(
    tmp_path, monkeypatch
):
    from netlab_sim import frontend

    solve = frontend.run
    monkeypatch.setattr(
        frontend, "run", lambda *args, **kwargs: solve(*args, event_budget=6, **kwargs)
    )
    job = ModelJob(
        "stopped",
        MODEL,
        tmp_path / "time.run.json",
        workers=1,
        time_outputs=TimeSelection(delivery=True, loads=True),
    )
    run = _publish(job, _run_job(job))
    study = ScreenStudy.from_summaries([json.loads(json.dumps(screen_summary(run)))])
    (failed,) = [
        row for row in study.rows[0].observations if row.ref.timed and not row.healthy
    ]
    assert failed.time_stop is not None
    overview = variants_view(
        study, question="timed", failures=failed.study, use_study_question=True
    )
    (variant,) = overview["timed_overview"]
    assert variant["failures"] == 0 and not any(variant["series"].values())
    assert variant["metrics"]["loss"]["bound"] == "at_least"
    assert variant["metrics"]["loss"]["value"]["exact"] == "250/1"
    assert variant["metrics"]["loss"]["known"] == 0
    assert variant["metrics"]["loss"]["total"] == 1
    assert variant["metrics"]["peak_loss"]["value"] is None
    (stopped,) = variant["stopped"]
    assert stopped["reason"] == "budget_exceeded"
    assert (
        stopped["start"]["approx"],
        stopped["end"]["approx"],
        stopped["horizon"]["approx"],
    ) == (0, 50, 100)
    assert stopped["case_ref"] == failed.ref.view()
    export = table_view(
        study, selection={"question": "timed"}, table="case_summary", format="csv"
    )
    (case,) = [row for row in csv.DictReader(StringIO(export)) if row["time_status"]]
    assert case["time_status"] == "budget_exceeded"
    assert case["complete"] == "False" and case["loss_bound"] == "at_least"
    assert (
        not case["loss_during"] and not case["loss_after"] and not case["loss_at_end"]
    )

    # The recorded amount establishes a strict exceedance only below the bound.
    for threshold, proven in ((100, True), (250, False)):
        answer = study_view(
            study,
            selection={"question": "timed", "study": failed.study},
            metric="loss",
            limits=[
                {
                    "metric": "loss",
                    "op": "le",
                    "exact": f"{threshold}/1",
                    "unit": failed.readings["loss"].unit,
                }
            ],
        )
        (series,) = answer["distribution"]["series"]
        assert answer["distribution"]["curve"] == "loss_bounds"
        assert answer["distribution"]["past"]["label_template"] == (
            "Cases with loss > {amount}"
        )
        bounds = {
            point["value"]["exact"]: (point["lower"]["exact"], point["upper"]["exact"])
            for point in series["points"]
        }
        assert bounds["0/1"] == ("0/1", "0/1")
        assert bounds["100/1" if proven else "250/1"] == (
            "0/1",
            "0/1" if proven else "1/1",
        )
        assert bounds["250/1"] == ("0/1", "1/1")
        assert series["runs"] == {"used": 0, "planned": 1}
        past = series["past"]
        assert past["runs"] == {"used": int(proven), "planned": 1}
        assert past["weight"]["approx"] == int(proven)
        assert past["unmeasured_weight"]["approx"] == int(not proven)
        (group,) = answer["failure_kinds"]
        (participant,) = answer["participants"]["rows"]
        if proven:
            assert (
                group["share"]["exact"] == participant["past_share"]["exact"] == "1/1"
            )
        else:
            assert (
                group["share"]["reason"]
                == participant["past_share"]["reason"]
                == "threshold-undecided"
            )
        matched = table_view(study, **group["table_query"])
        assert isinstance(matched, dict)
        matches = matched["rows"]
        if proven:
            assert matches[0]["recorded_loss"]["exact"] == "250/1"
        assert [row["case_ref"] for row in matches] == (
            [failed.ref.view()] if proven else []
        )


def test_timed_runs_start_with_the_greatest_loss(tmp_path):
    model = yaml.safe_load(MODEL.with_name("drawn_time.yaml").read_text())
    del model["questions"]["timed"]["iterations"]
    del model["questions"]["timed"]["seed"]
    model["demands"]["gold"].update(source="B", destination="C")
    source = tmp_path / "drawn_time.yaml"
    source.write_text(yaml.safe_dump(model))
    job = ModelJob("drawn", source, tmp_path / "drawn.run.json", workers=1)
    run = run_jobs([job])[job.row]
    study = ScreenStudy.from_runs([run])
    answer = study_view(study, selection={"question": "timed"})
    request = {"selection": answer["selection"]}

    first = table_view(study, **request, limit=1)
    second = table_view(study, **request, limit=1, cursor=first["next"])
    assert first["table"] == "runs"
    assert [
        (row["case_ref"]["run_index"], row["loss"]["exact"])
        for row in first["rows"] + second["rows"]
    ] == [(2, "8/1"), (1, "0/1")]
    assert first["sort"] == [{"key": "loss", "order": "desc"}]
    assert second["next"] is None
    # Each run follows one failure, so the page of a case shows it.
    assert not any("several_events" in row for row in first["rows"] + second["rows"])

    exported = csv.DictReader(StringIO(table_view(study, **request, format="csv")))
    assert [row["loss (Gb)"] for row in exported] == ["8", "0"]
    ascending = table_view(
        study, **request, table="runs", sort=[{"key": "loss", "order": "asc"}]
    )
    assert [row["case_ref"]["run_index"] for row in ascending["rows"]] == [1, 2]


def test_each_row_says_whether_its_own_run_has_several_events(tmp_path):
    source = tmp_path / "blend.yaml"
    source.write_text("""
units: {time: s, rate: Gb/s, resolution: 1}
network:
  nodes:
    A: {detection_time: 0, fib_update_time: 0, local_repair: false}
    B: {detection_time: 0, fib_update_time: 0, local_repair: false}
  links: {ab: {ends: [A, B], capacity: 10, delay: 0}}
domains:
  net: {nodes: '**', spf_delay: 0, forwarding: {routing: shortest_paths, admission: none}}
demands: {d: {source: A, destination: B, rate: 8}}
failures: {cut: {links: ab}}
questions:
  timed:
    type: loss_over_time
    demands: d
    horizon: 30
    outages: [{failures: cut, start: 0, end: $end}]
study: {vars: {design: {lasting: {end: 100}, repaired: {end: 12}}}}
""")
    jobs = read_study_file(source, output_dir=tmp_path).jobs
    runs = [
        _publish(job, _run_job(job)) for job in (replace(j, workers=1) for j in jobs)
    ]
    study = ScreenStudy.from_runs(runs)
    for table in ("runs", "case_summary"):
        rows = table_view(study, selection={"question": "timed"}, table=table)["rows"]
        assert {
            (row["variant_label"], row.get("several_events", False)) for row in rows
        } == {("design lasting", False), ("design repaired", True)}

    overview = variants_view(study, question="timed", use_study_question=True)
    labels = {row["variant_key"]: row["label"] for row in overview["variants"]}
    for reading in (lambda row: row["metrics"]["loss"], lambda row: row["worst"]):
        assert {
            (labels[row["variant_key"]], reading(row).get("several_events", False))
            for row in overview["timed_overview"]
        } == {("design lasting", False), ("design repaired", True)}


def test_failure_combination_is_distinct_from_participant_exposure(tmp_path):
    source = MODEL.with_name("placement_diamond.yaml")
    doc = yaml.safe_load(source.read_text())
    doc["network"]["links"]["ab"]["capacity"] = 5
    doc["failures"] = {
        "F": {"links": "bd"},
        "G": {"links": "cd"},
        "H": {"links": "bd"},
        "mix": {
            "modes": [
                {"weight": weight, "failures": kinds}
                for weight, kinds in (
                    (1, ["F"]),
                    (2, ["G"]),
                    (3, ["F", "G"]),
                    (4, ["H"]),
                )
            ],
        },
    }
    doc["questions"] = {
        "probe": {"type": "placement", "demands": "d", "failures": "mix"}
    }
    job = ModelJob(
        "design", doc, tmp_path / "mix.run.json", workers=1, coordinates={"seed": 1}
    )
    run = _publish(job, _run_job(job))
    study = ScreenStudy.from_runs([run])
    selection = {"question": "probe", "study": "mix", "state": []}
    answer = study_view(
        study,
        selection=selection,
        limits=[
            {"metric": "delivery", "op": "ge", "exact": "1/2"},
        ],
    )
    participant = next(
        row for row in answer["participants"]["rows"] if row["cause"]["failure"] == "G"
    )
    assert participant["with_others"]["exact"] == "3/10"
    assert participant["exposed"]["exact"] == "1/2"
    assert participant["past_share"]["exact"] == "3/5"
    expected_weights = {
        "No failure": "0/1",
        "F": "1/10",
        "G": "1/5",
        "F + G": "3/10",
        "H": "2/5",
    }
    for grouping in ([], ["kind"]):
        table = table_view(study, selection=selection, group_by=grouping)
        assert table["total"] == len(expected_weights)
        assert {
            row["kind"]: row["weight"]["exact"] for row in table["rows"]
        } == expected_weights
    regular = table_view(study, selection=selection)["rows"]
    assert len({row["id"] for row in regular}) == len(regular)
    alternatives = {row["kind"]: row for row in regular}
    assert alternatives["F"]["case_ref"] == alternatives["H"]["case_ref"]
    filtered = table_view(
        study, selection=selection, filters=[{"key": "kind", "text": "= H"}]
    )
    assert filtered["rows"] == [alternatives["H"]]
    runs = table_view(study, selection=selection, table="runs")
    assert runs["rows"][0]["weight"]["exact"] == "1/1"
    assert runs["rows"][0]["loss"]["exact"] == "4/1"
    (ready,) = study.rows
    refused = replace(
        ready, row="refused", coordinates={"seed": 2}, status="refused", observations=()
    )
    partial = ScreenStudy.from_rows([ready, refused])
    assert table_view(partial, selection=selection, table="runs")["status"] == "partial"
    request = dict(
        selection=selection,
        group_by=["variant"],
        filters=[{"key": "delivery", "text": ">101"}],
    )
    for dimensions in ({}, {"pivot": "seed", "value": "delivery"}):
        filtered = table_view(study, **request, **dimensions)
        assert filtered["matched"] == filtered["total"] == 0
        assert filtered["summary"]["present_runs"] == 0
        csv_text = table_view(study, **request, **dimensions, format="csv")
        assert len(list(csv.reader(StringIO(csv_text)))) == 1


def test_exposure_counts_only_combinations_with_the_selected_failure(tmp_path):
    doc = yaml.safe_load(STATIC)
    doc.pop("study")
    doc["network"] = {
        "nodes": {"A": {}, "B": {}, "C": {}},
        "links": {
            "left": {"ends": ["A", "C"], "capacity": 10},
            "right": {"ends": ["C", "B"], "capacity": 10},
        },
    }
    doc["failures"] = {
        "F": {"links": "left"},
        "G": {"links": "right"},
        "H": {"links": ["left", "right"], "any": "all"},
        "mix": {
            "modes": [
                {"weight": 1, "failures": ["F"]},
                {"weight": 2, "failures": ["F", "G"]},
                {"weight": 3, "failures": ["H"]},
            ],
        },
    }
    doc["questions"]["placed"]["failures"] = ["mix"]
    job = ModelJob("combined", doc, tmp_path / "combined.run.json", workers=1)
    run = _publish(job, _run_job(job))
    assert run.status == "completed", run.issues
    study = ScreenStudy.from_runs([run])
    query = dict(
        selection={"question": "placed", "study": "mix"},
        focus={"variant": "combined", "kinds": ["F"]},
    )
    (known,) = study_view(study, **query)["participants"]["rows"]
    assert known["exposed"]["exact"] == "1/2"
    assert known["past_share"]["exact"] == "1/3"


def test_study_checks_coordinate_points_before_aggregating_runs_and_summaries(tmp_path):
    doc = yaml.safe_load(STATIC)
    doc.pop("study")

    def publish(name, demand, coordinates):
        model = {**doc, "demands": {"d": {**doc["demands"]["d"], "rate": demand}}}
        job = ModelJob(
            name,
            model,
            tmp_path / f"{name}-{demand}.run.json",
            workers=1,
            coordinates=coordinates,
        )
        return _publish(job, _run_job(job))

    left = publish("left", 10, {"design": "A", "seed": 1})
    conflicting = publish("right", 12, {"seed": 1, "design": "A"})
    replicate = publish("repeat", 10, {"seed": 2, "design": "A"})
    revised = publish("left", 12, {"design": "A", "seed": 1})
    bare = publish("bare", 10, {})
    another_bare = publish("another-bare", 12, {})
    for build in (
        ScreenStudy.from_runs,
        lambda runs: ScreenStudy.from_summaries(map(screen_summary, runs)),
    ):
        with pytest.raises(
            ScreenRecordConflict, match=r"'left'.*'right'.*same coordinates"
        ):
            build([left, conflicting])
        with pytest.raises(
            ScreenRecordConflict, match=r"'left'.*'left'.*same row name"
        ):
            build([left, revised])
        assert build([left, left, replicate]) == build([left, replicate])
        study = build([left, replicate])
        (variant,) = study_view(study, selection={"question": "placed"})["variants"]
        assert row_counts(variant) == {"ready": 2, "total": 2}
        independent = build([bare, another_bare])
        assert [
            row["key"] for row in study_view(independent, selection={})["variants"]
        ] == ["bare", "another-bare"]


def test_study_refuses_different_declared_sources_at_disjoint_points(checked):
    _, _, study, _ = checked
    (left,) = study.rows
    assert left.source is not None
    right = replace(
        left,
        row="another",
        revision="later",
        coordinates={"design": "other"},
        source={**left.source, "path": "another.yaml", "sha256": "sha256:" + "1" * 64},
    )
    packed = [pack_summary(row) for row in (left, right)]
    with pytest.raises(
        ScreenRecordConflict, match=r"another.yaml.*declared study.*--plan"
    ):
        ScreenStudy.from_summaries(packed, plan_receipts={left.row: left.revision})
    receipts = {row.row: row.revision for row in (left, right)}
    assert ScreenStudy.from_summaries(packed, plan_receipts=receipts).rows == (
        left,
        right,
    )


@pytest.fixture(params=["runs", "summaries"])
def build_screen_study(request):
    if request.param == "runs":
        return ScreenStudy.from_runs

    def from_summaries(runs, **options):
        summaries = json.loads(json.dumps([screen_summary(run) for run in runs]))
        return ScreenStudy.from_summaries(summaries, **options)

    return from_summaries


def test_study_compares_sealed_recipe_inputs_by_content(
    tmp_path, monkeypatch, build_screen_study
):
    monkeypatch.chdir(tmp_path)
    model, extra = STATIC.strip().split("\ndemands:", 1)
    part = "demands:" + extra.split("\nstudy:", 1)[0] + "\n"
    source = tmp_path / "study.yaml"
    source.write_text(
        model.replace("capacity: 10", "capacity: $cap, metric: $seed")
        + "\nrecipe: [{add: {file: inputs.yaml}}]\n"
        "study: {vars: {design: {A: {cap: 10}, B: {cap: 8}}, seed: [1, 2]}}\n"
    )
    inputs = tmp_path / "inputs.yaml"
    inputs.write_text(part)

    def publish(path, index, label):
        output = tmp_path / label
        output.mkdir()
        job = replace(
            list(read_study_file(path.relative_to(tmp_path), output_dir=output).jobs)[
                index
            ],
            workers=1,
        )
        run = run_jobs([job])[job.row]
        assert run.build is not None and run.build["input_files"]
        assert run.status == "completed", run.issues
        return run

    first = publish(source, 0, "first")
    moved = tmp_path / "moved"
    moved.mkdir()
    (moved / source.name).write_bytes(source.read_bytes())
    (moved / inputs.name).write_bytes(inputs.read_bytes())
    replica = publish(moved / source.name, 1, "copy")
    assert build_screen_study([first, replica]).progress["ready"] == 2

    (moved / inputs.name).write_text(part.replace("rate: 10", "rate: 12"))
    changed = publish(moved / source.name, 3, "changed")
    for report in ({}, {"axis": "design"}, {"axis": "seed"}):
        with pytest.raises(
            ScreenRecordConflict, match=r"different sealed inputs.*inputs.yaml"
        ):
            build_screen_study([first, changed], report=report)

    (tmp_path / "second.yaml").write_text(part.replace("rate: 10", "rate: 14"))
    source.write_text(
        model + "\nrecipe: [{add: {file: $src}}]\n"
        "study: {vars: {src: [./inputs.yaml, second.yaml]}}\n"
    )
    choices = [publish(source, i, f"choice-{i}") for i in range(2)]
    for run, filename in zip(choices, ("./inputs.yaml", "second.yaml"), strict=True):
        assert run.build["input_files"][0]["written_path"] == filename
        assert run.build["input_files"][0]["path"] == str(tmp_path / filename)
    study = build_screen_study(choices)
    answer = study_view(study, selection={"question": "placed", "axis": "src"})
    assert [row["key"] for row in answer["variants"]] == [
        "./inputs.yaml",
        "second.yaml",
    ]
    table = table_view(
        study,
        selection={"question": "placed", "coordinates": {"src": ["./inputs.yaml"]}},
        table="cases",
        group_by=["kind"],
    )
    assert table["rows"]

    first_summary, second_summary = [screen_summary(run) for run in choices]
    second_summary["identity"]["inputs"][0].pop("written_path")
    receipts = {
        summary["row"]: summary["revision"]
        for summary in (first_summary, second_summary)
    }
    for summaries in (
        [second_summary],
        [first_summary, second_summary],
        [second_summary, first_summary],
    ):
        for proof in (None, receipts):
            with pytest.raises(ScreenRecordConflict, match="incomplete"):
                ScreenStudy.from_summaries(summaries, plan_receipts=proof)


@pytest.mark.parametrize(
    "alias", ["sub/../inputs.yaml", "link.yaml", "dir/inputs.yaml"]
)
def test_study_refuses_changed_step_input_through_an_alias(tmp_path, alias):
    source = tmp_path / "study.yaml"
    model, extra = STATIC.strip().split("\ndemands:", 1)
    source.write_text(
        model
        + "\nrecipe: [{add: {file: $src}}]\n"
        + f"study: {{vars: {{src: [inputs.yaml, {alias}]}}}}\n"
    )
    inputs = tmp_path / "inputs.yaml"
    (tmp_path / "sub").mkdir()
    (tmp_path / "link.yaml").symlink_to(inputs.name)
    (tmp_path / "dir").symlink_to(".", target_is_directory=True)
    fragment = "demands:" + extra.split("\nstudy:", 1)[0] + "\n"

    def publish(index, demand):
        inputs.write_text(fragment.replace("rate: 10", f"rate: {demand}"))
        output = tmp_path / f"version-{index}"
        output.mkdir()
        job = list(read_study_file(source, output_dir=output).jobs)[index]
        run = run_jobs([replace(job, workers=1)])[job.row]
        assert run.status == "completed", run.issues
        return run

    first, second = publish(0, 12), publish(1, 16)
    for pair in ((first, second), (second, first)):
        with pytest.raises(ScreenRecordConflict, match=r"different sealed inputs"):
            ScreenStudy.from_runs(pair, report={"axis": "src"})
    assert second.build is not None
    (fact,) = second.build["input_files"]
    assert fact["path"] == str(inputs.resolve())
    assert fact["written_path"] == alias


def test_declared_set_requires_receipts_for_every_publication(
    tmp_path, build_screen_study
):
    source = tmp_path / "stated.yaml"
    source.write_text(
        STATIC.replace("capacity: 10", "capacity: $cap, metric: $seed").replace(
            "study: {}", "study: {vars: {design: {A: {cap: 10}}, seed: [1]}}"
        )
    )
    (job,) = read_study_file(source, output_dir=tmp_path).jobs
    job = replace(job, workers=1)
    declared = _publish(job, _run_job(job))
    assert declared.status == "completed", declared.issues
    doc = yaml.safe_load(STATIC)
    doc.pop("study")

    def standalone(name, design, seed):
        job = ModelJob(
            name,
            doc,
            tmp_path / f"{name}.run.json",
            workers=1,
            coordinates={"design": design, "seed": seed},
        )
        return _publish(job, _run_job(job))

    standalone_a = standalone("independent", "A", 2)
    standalone_b = standalone("different", "B", 3)
    records = [declared, standalone_a]
    receipts = {run.row: run.content_sha256 for run in records}
    with pytest.raises(
        ScreenRecordConflict, match=r"only one belongs to a declared study.*--plan"
    ):
        build_screen_study(
            records, plan_receipts={declared.row: declared.content_sha256}
        )
    assert build_screen_study(records, plan_receipts=receipts).progress["ready"] == 2
    with pytest.raises(
        ScreenRecordConflict, match=r"only one belongs to a declared study"
    ):
        build_screen_study([declared, standalone_b])
    study = build_screen_study([standalone_a, standalone("replica", "A", 4)])
    (variant,) = study_view(study, selection={"question": "placed"})["variants"]
    assert row_counts(variant) == {"ready": 2, "total": 2}


def test_explicit_axis_separates_row_names_through_case_and_table(
    tmp_path, build_screen_study
):
    model = yaml.safe_load(STATIC)
    model.pop("study")

    def publish(name, coordinates):
        job = ModelJob(
            name,
            model,
            tmp_path / f"{name}.run.json",
            workers=1,
            coordinates=coordinates,
        )
        return _publish(job, _run_job(job))

    bare, variant = publish("A", {}), publish("design-A", {"design": "A"})
    study = build_screen_study([bare, variant])
    selection = {"question": "placed", "axis": "design"}
    answer = study_view(study, selection=selection)
    assert [item["key"] for item in answer["variants"]] == [["row", "A"], "A"]
    runs = {run.content_sha256: run for run in (bare, variant)}
    for item in answer["variants"]:
        assert row_counts(item) == {"ready": 1, "total": 1}
        selected = {**selection, "variants": [item["key"]]}
        table = table_view(study, selection=selected)
        assert table["rows"]
        for row in table["rows"]:
            assert row["variant"] == item["key"]
            case = case_screen_view(
                study,
                ref=row["case_ref"],
                axis="design",
                load=runs.__getitem__,
                map=False,
            )
            assert case["variant"] == item["key"]
            back = table_view(study, **case["cases"]["table_query"])
            assert {entry["id"] for entry in back["rows"]} == {
                entry["id"] for entry in table["rows"]
            }
    pivot = table_view(
        study, selection=selection, group_by=["kind"], pivot="variant", value="loss"
    )
    assert [col["pivot"]["value"] for col in pivot["columns"] if "pivot" in col] == [
        ["row", "A"],
        "A",
    ]


def test_same_point_allows_disjoint_questions_on_one_effective_model(
    tmp_path, build_screen_study
):
    model = yaml.safe_load(STATIC)
    model.pop("study")
    model["questions"]["other"] = model["questions"]["placed"].copy()

    def publish(row, name, model, cap=10):
        job = ModelJob(
            row,
            model,
            tmp_path / f"{row}.run.json",
            names=(name,),
            coordinates={"cap": cap},
            workers=1,
        )
        return _publish(job, _run_job(job))

    first = publish("first", "placed", model)
    second = publish("second", "other", model)
    same_question = publish("repeat", "placed", model)
    changed_model = {**model, "demands": {"d": {**model["demands"]["d"], "rate": 12}}}
    changed = publish("changed", "other", changed_model)
    study = build_screen_study([first, second, first])
    assert [row.row for row in study.rows] == ["first", "second"]
    for question, run in (("placed", first), ("other", second)):
        table = table_view(study, selection={"question": question})
        assert {row["case_ref"]["record_revision"] for row in table["rows"]} == {
            run.content_sha256
        }
    with pytest.raises(
        ScreenRecordConflict, match=r"overlapping requested questions placed"
    ):
        build_screen_study([first, second, same_question])
    with pytest.raises(ScreenRecordConflict, match=r"different effective models"):
        build_screen_study([first, changed])

    base = publish("baseline", "placed", model, cap=8)
    paired = build_screen_study(
        [base, first, second], report={"axis": "cap", "baseline": 8}
    )
    answer = study_view(paired, selection={"question": "placed"})
    candidate = next(item for item in answer["variants"] if item["key"] == 10)
    loss = candidate["values"]["loss"]
    assert loss["ratio"]["approx"] == pytest.approx(1.0)
    assert loss["pairs"] == {"used": 1, "total": 1, "missing": 0}
    # The record that answers the other question does not hide the offered load.
    for runs in ([base, first, second], [second, first, base]):
        study = build_screen_study(runs, report={"axis": "cap", "baseline": 8})
        answer = study_view(study, selection={"question": "placed"})
        candidate = next(item for item in answer["variants"] if item["key"] == 10)
        assert candidate["healthy_load"]["rows"] == 1
        for compared in (answer["load_comparison"], candidate["load_comparison"]):
            assert compared["status"] == "same_total"
            assert compared["pairs"] == {"total": 1, "different": 0, "unknown": 0}


def test_summary_marks_empty_loads_as_measured(checked):
    _, run, _, _ = checked
    case = run["placed"].cases[-1]
    assert case.has_loads
    assert not any(
        amount.amount for loads in case.loads.values() for amount in loads.values()
    )
    assert screen_summary(run)["observations"][-1]["has_loads"] is True


def test_incomplete_summary_is_refused_and_misses_the_cache(
    checked, tmp_path, monkeypatch
):
    from netlab import _screen_cache

    _, run, _, _ = checked
    monkeypatch.setattr(_screen_cache, "_cache_root", lambda: tmp_path)
    digest = "a" * 64
    fresh = {**screen_summary(run), "_file_sha256": digest}
    assert fresh["observations"][0]["has_loads"]
    for field in (
        "identity",
        "source",
        "failure_wires",
        "draw_losses",
        "demand_readings",
        "has_loads",
    ):
        data = json.loads(json.dumps(fresh))
        del (data["observations"][0] if field == "has_loads" else data)[field]
        _screen_cache.write_summary(digest, {}, data)
        assert _screen_cache.read_summary(digest, {}) is None, field
        with pytest.raises(ScreenRecordConflict, match=r"Reread the \.run\.json"):
            ScreenStudy.from_summaries([data])
    assert ScreenStudy.from_summaries([fresh]).rows == ScreenStudy.from_runs([run]).rows


def test_study_weights_use_full_selected_weight_and_keep_units_separate(tmp_path):
    runs = []
    for seed, iterations in [(1, None), (2, None), (3, 7)]:
        doc = yaml.safe_load(STATIC)
        doc.pop("study")
        if iterations:
            doc["questions"]["placed"].update(iterations=iterations, seed=seed)
        job = ModelJob(
            f"V-{seed}",
            doc,
            tmp_path / f"V-{seed}.run.json",
            workers=1,
            coordinates={"design": "V", "seed": seed},
        )
        run = _publish(job, _run_job(job))
        assert run.status == "completed", run.issues
        runs.append(run)
    study = ScreenStudy.from_runs(runs, report={"axis": "design", "bw_levels": [0.95]})
    selection = {"question": "placed", "study": "cable"}
    answer = study_view(study, selection=selection)
    assert answer["participants"]["focus"]["weight_kind"] == "chance"
    for kind, raw in [("chance", "2/1"), ("occurrences", "7/1")]:
        focused = study_view(
            study, selection=selection, focus={"variant": "V", "weight_kind": kind}
        )
        section = focused["participants"]
        (row,) = section["rows"]
        assert section["weight"]["exact"] == section["total_weight"]["exact"] == raw
        assert section["share"]["exact"] == row["shares"]["past"]["exact"] == "1/1"
        for request in (
            section["table_query"],
            row["table_query"],
            next(
                series["past"]["table_query"]
                for series in focused["distribution"]["series"]
                if series["seed"] is None and series["weight_kind"] == kind
            ),
        ):
            table = table_view(study, **request)
            assert table["summary"]["weight"]["exact"] == raw
            assert {entry["weight_kind"] for entry in table["rows"]} == {kind}
        assert row["members_query"]["focus"]["weight_kind"] == kind
    (variant,) = answer["variants"]
    assert variant["values"]["loss"]["value"]["reason"] == "mixed-weight-kinds"
    assert set(variant["values_by_weight_kind"]) == {"chance", "occurrences"}
    grouped = table_view(study, selection=selection, group_by=["weight_kind"])
    assert {row["weight_kind"]: row["weight"]["exact"] for row in grouped["rows"]} == {
        "chance": "2/1",
        "occurrences": "7/1",
    }
    assert grouped["summary"]["weight"]["reason"] == "mixed-weight-kinds"

    renamed = ScreenStudy.from_rows(
        [
            replace(
                row,
                coordinates={
                    "seed": row.coordinates["seed"],
                    "weight_kind": "draws" if row.coordinates["seed"] == 3 else "exact",
                    "row": "user row",
                    "id": "user ID",
                    "case_ref": "user case",
                    "_has_loads": "user loads",
                    "_failure_groups": "user groups",
                    "coordinates": "user coordinate",
                },
            )
            for row in study.rows
        ],
        report={"axis": "weight_kind"},
    )
    cells = study_view(renamed, selection=selection)["failure_kinds"]
    for cell in cells:
        page = table_view(renamed, **cell["table_query"])
        assert page["summary"]["weight"] == cell["weight"]
        for item in page["rows"]:
            assert item["weight_kind"] == cell["weight_kind"]
            assert item["coordinates"]["weight_kind"] == item["variant"]
            assert item["coordinates"]["coordinates"] == "user coordinate"
            assert item["row"] != "user row"
            assert item["id"] != "user ID"
            assert item["case_ref"]["question"] == "placed"
    grouped = table_view(
        renamed,
        selection=selection,
        group_by=["seed"],
        sort=[{"key": "weight", "order": "desc"}],
    )
    assert [row["weight_kind"] for row in grouped["rows"]] == [
        "chance",
        "chance",
        "occurrences",
    ]
    pivoted = table_view(
        renamed,
        selection=selection,
        group_by=["kind"],
        pivot="variant",
        value="weight",
    )
    keys = {
        col["pivot"]["value"]: col["key"]
        for col in pivoted["columns"]
        if "pivot" in col
    }
    cut = next(row for row in pivoted["rows"] if row["kind"] == "cable")
    assert cut["weight_kinds"] == {
        keys["exact"]: "chance",
        keys["draws"]: "occurrences",
    }


def test_study_cost_coalesces_optics_by_authored_kind(tmp_path):
    doc = yaml.safe_load(STATIC)
    doc.pop("study")
    doc["components"] = {
        "box": {"capex": 5, "power": 2, "power_max": 2},
        "optic": {"capex": 3, "power": 1, "power_max": 1},
    }
    for node in doc["network"]["nodes"].values():
        node["hardware"] = {"component": "box"}
    link = doc["network"]["links"]["ab"]
    link.update({"attrs.kind": "metro", "hardware": {"component": "optic"}})
    doc["network"]["links"]["second"] = dict(link)
    job = ModelJob(
        "price", doc, tmp_path / "price.run.json", workers=1, price_equipment=True
    )
    run = _publish(job, _run_job(job))
    study = ScreenStudy.from_runs(
        [run], report={"placement": "placed", "metrics": ["cost_power"]}
    )
    answer = study_view(study, selection={})
    (cost,) = answer["cost"]["runs"]
    assert cost["total"]["unit"] == "cost per Gb/s"
    assert {part["label"]: part["value"]["exact"] for part in cost["parts"]} == {
        "Router platforms": "1/1",
        "Optics · metro": "6/5",
    }
    assert cost["total"]["exact"] == "11/5"
    table = table_view(study, **cost["table_query"])
    assert {
        tuple(row["item"]) for row in table["rows"] if row["link_kind"] == "metro"
    } == {
        ("optics", "ab"),
        ("optics", "second"),
    }
    transported = ScreenStudy.from_summaries([pack_summary(study.rows[0])])
    equipment = variants_view(transported, cost_normalization="total")["cost"]["capex"]
    assert equipment["normalization"] == "total"
    (priced,) = equipment["runs"]
    assert priced["total"]["exact"] == "22/1"
    assert {part["label"]: part["count"]["exact"] for part in priced["parts"]} == {
        "Router platforms": "2/1",
        "Optics · metro": "4/1",
    }
    assert {
        part["name"]: (part["count"]["exact"], part["value"]["exact"])
        for part in priced["inventory"]
    } == {"box": ("2/1", "10/1"), "optic": ("4/1", "12/1")}
    assert equipment["per_rate"][0]["total"]["exact"] == "11/5"
    assert equipment["per_rate"][0]["total"]["unit"] == "cost per Gb/s"
    query = {**priced["table_query"], "table": "equipment_summary"}
    assert table_view(transported, **query)["rows"][0]["count"]["exact"] == "2/1"
    for metric, filename, heading, amounts in (
        ("capex", "equipment_cost", "cost (model currency)", ["10", "12"]),
        ("power", "equipment_power", "power (W)", ["4", "4"]),
    ):
        metadata = {}
        request = {**query, "selection": {**query["selection"], "cost_metric": metric}}
        data = table_view(transported, **request, format="csv", csv_metadata=metadata)
        assert metadata["filename_stem"] == filename
        exported = list(csv.DictReader(StringIO(data)))
        assert [row["name"] for row in exported] == ["box", "optic"]
        assert [row[heading] for row in exported] == amounts


def test_equipment_prices_each_component_and_the_rows_are_the_total(tmp_path):
    doc = yaml.safe_load(STATIC)
    doc.pop("study")
    doc["components"] = {
        "box": {
            "capex": 5,
            "power": 2,
            "power_max": 2,
            "components": {"card": {"capex": 2, "power": 1, "power_max": 1}},
        },
        "small": {"capex": 4, "power": 1, "power_max": 1},
        "optic": {"capex": 3, "power": 1, "power_max": 1},
        "wide": {"capex": 11, "power": 7, "power_max": 7},
    }
    nodes, links = doc["network"]["nodes"], doc["network"]["links"]
    nodes["A"]["hardware"] = {"component": "box"}
    nodes["B"]["hardware"] = {"component": "small", "count": 3}
    # Each end of these links has another optic, so a link has one price for two parts.
    ends = {"A": {"component": "optic"}, "B": {"component": "wide"}}
    links["ab"].update({"attrs.kind": "metro", "hardware": ends})
    links["other"] = {**links["ab"], "attrs.kind": "fabric"}
    links["plain"] = {
        "ends": ["A", "B"],
        "capacity": 10,
        "hardware": {"component": "optic"},
    }
    job = ModelJob(
        "price", doc, tmp_path / "price.run.json", workers=1, price_equipment=True
    )
    run = _publish(job, _run_job(job))
    study = ScreenStudy.from_runs(
        [run], report={"placement": "placed", "metrics": ["cost_power"]}
    )
    study = ScreenStudy.from_summaries([pack_summary(study.rows[0])])
    cost = variants_view(study, cost_normalization="total")["cost"]
    (priced,) = cost["capex"]["runs"]
    rows = {
        (row["kind"], row["link_kind"], row["name"]): row["value"]["exact"]
        for row in priced["inventory"]
    }
    assert rows == {
        ("platforms", None, "box"): "7/1",
        ("platforms", None, "small"): "12/1",
        ("optics", "metro", "optic"): "3/1",
        ("optics", "metro", "wide"): "11/1",
        ("optics", "fabric", "optic"): "3/1",
        ("optics", "fabric", "wide"): "11/1",
        ("optics", None, "optic"): "6/1",
    }
    for metric in ("capex", "power"):
        (priced,) = cost[metric]["runs"]
        values = [read_fraction(row["value"]["exact"]) for row in priced["inventory"]]
        assert sum(values) == read_fraction(priced["total"]["exact"])
    query = {**priced["table_query"], "table": "equipment_summary"}
    shown = table_view(study, **query)["rows"]
    assert len({row["id"] for row in shown}) == len(rows)
    exported = csv.DictReader(StringIO(table_view(study, **query, format="csv")))
    assert {(row["name"], row["link_kind"]) for row in exported} == {
        (name, kind or "") for _, kind, name in rows
    }


def test_author_claim_intervals_and_selection_use_planned_pairs(tmp_path):
    report = {
        "metrics": ["bac"],
        "axis": "design",
        "baseline": "old",
        "placement": "probe",
        "failure_study": "G",
        "bw_levels": [0.95],
        "claims": {
            "delivery": {
                "variant": "new",
                "metric": "bac.area",
                "normalization": "log_ratio",
            }
        },
        "family": "per_metric",
        "significance": 0.05,
    }
    results = []
    for seed, base, candidate in ((1, 5, 7), (2, 6, 8)):
        for variant, capacity in (("old", base), ("new", candidate)):
            doc = yaml.safe_load(MODEL.with_name("placement_diamond.yaml").read_text())
            doc["network"]["links"]["ab"]["capacity"] = capacity
            doc["network"]["links"]["cd"]["capacity"] = 2
            doc["failures"] = {"G": {"links": "cd"}}
            doc["questions"] = {
                "probe": {"type": "placement", "demands": "d", "failures": "G"}
            }
            name = f"{variant}-{seed}"
            job = ModelJob(
                name,
                doc,
                tmp_path / f"{name}.run.json",
                workers=1,
                coordinates={"design": variant, "seed": seed},
                **readings(report),
            )
            results.append(_publish(job, _run_job(job)))
    study = ScreenStudy.from_runs(results, report=report)
    all_pairs = study_view(study, selection={})
    (claim,) = all_pairs["claims"]
    expected = ((7 / 5) * (7 / 6)) ** 0.5
    assert claim["ratio"]["approx"] == pytest.approx(expected)
    assert claim["pairs"] == {"used": 2, "total": 2, "missing": 0}
    assert claim["status"] == "tested" and not claim["post_hoc"]
    assert (
        claim["interval"]["low"]["approx"]
        < expected
        < claim["interval"]["high"]["approx"]
    )
    assert "2 of 2 pairs usable" in claim["text"]
    area = all_pairs["variants"][1]["values"]["area"]
    assert area["pairs"] == claim["pairs"]
    # Every cell has its ratio, and only the claim has an interval.
    assert area["effect"] == "×1.366" and "interval" not in area
    assert "comparison" not in area
    assert "comparison" not in all_pairs["variants"][0]["values"]["area"]
    assert area["ratio"]["approx"] == pytest.approx(((7 / 5) * (8 / 6)) ** 0.5)
    without_claims = ScreenStudy.from_rows(study.rows, report={**report, "claims": {}})
    assert (
        study_view(without_claims, selection={})["variants"][1]["values"]["area"][
            "ratio"
        ]
        == area["ratio"]
    )
    filtered = study_view(study, selection={"seeds": [1]})
    assert [row_counts(row) for row in filtered["variants"]] == [
        {"ready": 1, "total": 1},
        {"ready": 1, "total": 1},
    ]
    (single,) = filtered["claims"]
    assert single["status"] == "not established"
    assert single["pairs"] == {"used": 1, "total": 2, "missing": 1}
    assert single["ratio"]["approx"] == pytest.approx(7 / 5)
    assert "interval" not in single
    filtered_variant = filtered["variants"][1]
    area = filtered_variant["values"]["area"]
    assert area["ratio"]["approx"] == pytest.approx(7 / 5)
    assert area["comparison"] == {
        "reason": "missing-pairs",
        "state": "Partial comparison",
        "message": "Some planned pairs are unavailable.",
    }
    assert area["comparison"]["message"]
    assert area == filtered_variant["values_by_weight_kind"]["chance"]["area"]
    old1, new1, old2, new2 = study.rows
    absent = ScreenStudy.from_rows(
        [old1, new1, old2],
        expected=[row.row for row in study.rows],
        report={
            **report,
            "coordinates": {row.row: row.coordinates for row in study.rows},
        },
    )
    candidate = study_view(absent, selection={})["variants"][1]
    assert (candidate["status"], row_counts(candidate)) == (
        "partial",
        {"ready": 1, "total": 2},
    )
    assert candidate["values"]["area"]["comparison"]["reason"] == "missing-pairs"
    reading = study_view(replace(absent, running=True), selection={})
    assert "comparison" not in reading["variants"][1]["values"]["area"]
    assert not reading["claims"]
    refused = replace(
        new2,
        status="refused",
        observations=(),
        issues=({"message": "Run was refused."},),
    )
    with_refusal = ScreenStudy.from_rows([old1, new1, old2, refused], report=report)
    limited = study_view(with_refusal, selection={"coordinates": {"seed": [1]}})
    assert limited["status"] == "ready"
    assert (limited["variants"][1]["status"], row_counts(limited["variants"][1])) == (
        "completed",
        {"ready": 1, "total": 1},
    )
    ready_table = table_view(with_refusal, selection=limited["selection"])
    assert ready_table["status"] == "ready" and not ready_table["missing"]
    absent_table = table_view(absent, selection={})
    assert absent_table["status"] == "partial"
    assert absent_table["missing"] == [
        {
            "row": new2.row,
            "reason": "record-unavailable",
            "state": "Not recorded",
            "message": "Published record is unavailable.",
        }
    ]
    refused_table = table_view(with_refusal, selection={})
    assert refused_table["status"] == "partial"
    assert refused_table["missing"] == [
        {
            "row": new2.row,
            "reason": "record-refused",
            "state": "Refused",
            "message": "Run was refused.",
        }
    ]


def test_study_waits_for_each_holm_family(checked):
    _, _, study, _ = checked
    (sample,) = study.rows
    rows = [
        replace(
            sample,
            row=f"{variant}-{seed}",
            coordinates={"design": variant, "seed": seed},
            observations=(),
            plan_readings={
                metric: {"exact": str(value), "unit": "Gb/s", "post_hoc": False}
                for metric in ("delivered", "loss.overall")
            },
        )
        for variant, values in (
            ("V", [10] * 4),
            ("W", [11, 12, 13, 14]),
            ("X", [11, 12, 12, 12]),
        )
        for seed, value in enumerate(values, 1)
    ]
    report = {
        "axis": "design",
        "baseline": "V",
        "significance": 0.05,
        "family": "per_metric",
        "claims": {
            name: {"variant": variant, "metric": metric, "normalization": "difference"}
            for name, variant, metric in (
                ("gainW", "W", "delivered"),
                ("gainX", "X", "delivered"),
                ("separate", "W", "loss.overall"),
            )
        },
        "coordinates": {row.row: row.coordinates for row in rows},
    }
    selection = {"variants": ["W"]}

    def snapshot(size, report, *, running=True, selection=selection):
        current = ScreenStudy.from_rows(
            rows[:size],
            expected=[row.row for row in rows],
            report=report,
            running=running,
        )
        return study_view(current, selection=selection)["claims"]

    for size in (8, 11):
        assert [row["name"] for row in snapshot(size, report)] == ["separate"]
    gain, _, _ = snapshot(12, report)
    assert gain["name"] == "gainW" and gain["conclusion"] == "difference shown"
    assert gain["p_adj"] == pytest.approx(0.03046629166)
    assert snapshot(11, report, running=False)[0]["p_adj"] == pytest.approx(
        2 * gain["p_adj"]
    )
    explicit = {**report, "family": list(report["claims"])}
    assert not snapshot(11, explicit)
    assert len(snapshot(12, explicit)) == 3
    assert {
        row["status"] for row in snapshot(11, report, selection={"seeds": [1]})
    } == {"not established"}


def test_parallel_failure_group_labels_are_shared_by_rows_pivots_and_csv(tmp_path):
    doc = yaml.safe_load(STATIC)
    doc.pop("study")
    doc["network"]["links"] = {
        "%70": {"ends": ["A", "B"], "capacity": 25},
        "p": {"ends": ["A", "B"], "capacity": 55},
    }
    doc["demands"]["d"]["rate"] = 80
    doc["failures"]["cable"] = {"links": "**", "any": 1}
    job = ModelJob("parallel", doc, tmp_path / "parallel.run.json", workers=1)
    run = _publish(job, _run_job(job))
    assert run.status == "completed", run.issues
    study = ScreenStudy.from_runs([run])
    request = {"selection": {"question": "placed", "study": "cable"}}
    labels = {"A – B · %70": "11/16", "A – B · p": "5/16"}
    cases = {**request, "table": "case_summary"}
    visible = table_view(study, **cases)
    assert {row["name"] for row in visible["rows"]} == labels.keys()
    for order in ("asc", "desc"):
        exported = table_view(
            study, **cases, format="csv", sort=[{"key": "lost", "order": order}]
        )
        csv_rows = list(csv.DictReader(StringIO(exported)))
        assert [row["lost (Gb/s)"] for row in csv_rows] == (
            ["25", "55"] if order == "asc" else ["55", "25"]
        )
        assert {
            json.loads(row["failed_elements"])[0]["element"]["link"]: row["lost (Gb/s)"]
            for row in csv_rows
        } == {"%70": "25", "p": "55"}
        assert {row["name"] for row in csv_rows} == labels.keys()
        assert all(
            json.loads(row["failed_elements"])[0]["effect"] == "down"
            for row in csv_rows
        )
    by_group = {**request, "group_by": ["failure_group"]}
    grouped = table_view(study, **by_group)
    rows = {
        row["failure_group_label"]: row
        for row in grouped["rows"]
        if row["failure_group"]
    }
    assert {label: row["delivery"]["exact"] for label, row in rows.items()} == labels
    csv_rows = csv.DictReader(StringIO(table_view(study, **by_group, format="csv")))
    assert {
        row["failure_group"] for row in csv_rows if row["failure_group"]
    } == labels.keys()
    pivot = {**request, "pivot": "failure_group", "value": "delivery"}
    headers = {
        column["label"]
        for column in table_view(study, **pivot)["columns"]
        if column["pivot"]["value"] is not None
    }
    assert headers == {f"Delivery · {label}" for label in labels}
    headings = next(csv.reader(StringIO(table_view(study, **pivot, format="csv"))))
    assert headers <= set(headings)
    assert len(headings) == len(set(headings))
    for label, row in rows.items():
        named = table_view(
            study, **by_group, filters=[{"key": "failure_group", "text": label}]
        )
        assert [item["failure_group"] for item in named["rows"]] == [
            row["failure_group"]
        ]
        by_key = table_view(study, **row["table_query"])
        assert [item["failure_group_label"] for item in by_key["rows"]] == [label]


def test_single_case_redirect_and_authored_timed_outage(tmp_path):
    jobs = (
        replace(job, workers=1)
        for job in read_study_file(EXAMPLES / "capacity.yaml", output_dir=tmp_path).jobs
    )
    runs = [_publish(job, _run_job(job)) for job in jobs]
    assert study_view(ScreenStudy.from_runs(runs), selection={})["open_case"] is None
    singleton = study_view(ScreenStudy.from_runs(runs[:1]), selection={})
    assert singleton["open_case"]["question"] == "placed"
    assert singleton["title"] == runs[0].row

    job = ModelJob(
        "repair",
        EXAMPLES / "repair.yaml",
        tmp_path / "repair.run.json",
        workers=1,
        coordinates={"spare": 1},
    )
    run = _publish(job, _run_job(job))
    study = ScreenStudy.from_runs([run])
    answer = study_view(study, selection={"question": "timed"})
    assert answer["open_case"] is None
    table = table_view(study, selection=answer["selection"])
    assert table["table"] == "runs" and table["rows"]
    # An outage that ends is a history of events, also after the summary is packed.
    assert all(row["several_events"] for row in table["rows"])
    kept = unpack_summary(json.loads(json.dumps(pack_summary(study.rows[0]))))
    assert kept.observations == study.rows[0].observations
    assert not {tab["key"]: tab["available"] for tab in table["tables"]}["demands"]
    (failure,) = answer["failure_kinds"]
    assert failure["kinds"] == ["cut"]
    assert failure["weight"]["exact"] == "1/1"
    (participant,) = answer["participants"]["rows"]
    assert participant["label"] == "A – B"
    assert participant["address"] == "wire"
    (member,) = study_view(study, **participant["members_query"])["failure_members"][
        "rows"
    ]
    assert member["label"] == participant["label"]
    assert member["address"] == participant["address"]
    (listed,) = table_view(study, **failure["table_query"])["rows"]
    assert participant["worst"]["case_ref"] == listed["case_ref"]
    case = case_screen_view(
        study, ref=participant["worst"]["case_ref"], load=lambda _: run, map=False
    )
    assert not case["healthy"] and case["statement"]["lost"]["exact"] == "4/1"
    assert case["statement"]["text"] == "4 Gb lost over the measured window"
    assert case["losses"]["rows"][0]["lost"]["unit"] == "Gb"
    assert case["variant_label"] == answer["variants"][0]["label"] == "spare 1"
    assert case["timed"] and case["timeline"]["interval"] == 1
    selected = case["timeline"]["intervals"][1]
    assert (selected["start"]["exact"], selected["stop"]["exact"]) == ("1/1", "3/1")
    assert (selected["offered"]["exact"], selected["delivered"]["exact"]) == (
        "2/1",
        "0/1",
    )
    assert [event["kind"] for event in case["timeline"]["events"]] == [
        "outage_start",
        "outage_end",
    ]
    assert "timeline_message" not in case


def test_demand_table_reads_summary_before_pagination(checked):
    _, _, study, selection = checked
    page = table_view(study, selection=selection, table="demands", limit=1)
    assert page["total"] == 2
    (row,) = page["rows"]
    assert (row["demand"], row["from"], row["to"]) == ("d", "A", "B")
    assert page["summary"]["loss"]["exact"] == "10/1"
    assert (
        table_view(study, selection=selection, table="demands", cursor=page["next"])[
            "rows"
        ][0]["loss"]["exact"]
        == "10/1"
    )
    packed = study.rows[0]
    changed = {
        key: (
            unit,
            quantum,
            [
                *demands,
                *(
                    [[r'more "d"', sender, receiver, offer + 3, delivered]]
                    if offer
                    else []
                ),
            ],
        )
        for key, (unit, quantum, demands) in packed.demand_readings.items()
        for _, sender, receiver, offer, delivered in demands
    }
    expanded = ScreenStudy.from_rows([replace(packed, demand_readings=changed)])
    request = dict(selection=selection, table="demands", limit=2)
    compact = table_view(expanded, **request)
    generic = table_view(
        expanded, **request, filters=[{"key": "weight", "text": ">=0"}]
    )
    assert compact["next"] and generic["next"]
    for key in ("total", "matched", "available", "columns", "summary", "rows"):
        assert compact[key] == generic[key], key
    assert (
        table_view(expanded, **request, cursor=compact["next"])["rows"]
        == (
            table_view(
                expanded, **request, cursor=generic["next"], filters=generic["filters"]
            )["rows"]
        )
    )


def test_failure_groups_preserve_exact_draws_and_model_actions(tmp_path):
    from netlab_model import build_model

    from netlab._screen_groups import FailureGroups, size_note

    source = tmp_path / "groups.yaml"
    source.write_text("""
units: {rate: Gb/s, resolution: 1, length: km}
physical:
  west: {}
  middle: {}
  east: {}
  first: {ends: [west, middle], length: 2}
  second: {ends: [middle, east], length: 3}
  path: {ends: [west, east], segments: [first, second]}
  other: {ends: [west, east], length: 7}
  unused-a: {}
  unused-b: {}
network:
  nodes: {a: {location: west}, b: {location: east}}
  links:
    main: {ends: [a, b], capacity: 6, via: path}
    spare: {ends: [a, b], capacity: 6, via: {path: 1, other: 2}}
domains:
  both-links: {links: '**', failure: {}}
  net:
    nodes: '**'
    forwarding: {routing: centralized_te, admission: controlled, source_allocation: optimized}
demands: {d: {source: a, destination: b, rate: 12}}
failures:
  cut: {physical: [first, second, other], any: 2}
  single: {physical: [first, second], any: 1}
questions:
  placed: {type: placement, demands: d, failures: [cut]}
  sampled: {type: placement, demands: d, failures: [single], iterations: 1, seed: 1}
""")
    job = ModelJob(
        "tiny",
        source,
        tmp_path / "groups.run.json",
        workers=1,
        coordinates={"design": "tiny", "seed": 1},
    )
    run = _publish(job, _run_job(job))
    assert run.status == "completed", run.issues
    study = ScreenStudy.from_runs([run], report={"bw_levels": [0.95]})
    answer = study_view(study, selection={"question": "placed", "study": "cut"})
    assert answer["participants"]["weight"]["exact"] == "1/1"
    one, two = answer["participants"]["rows"]
    assert (one["failed_count"], one["member_count"], one["length"], one["label"]) == (
        2,
        None,
        None,
        "east – west",
    )
    for entry, past, alone, together in (
        (one, "1/1", "1/3", "2/3"),
        (two, "2/3", "0/1", "2/3"),
    ):
        for query, exact in (
            ("table_query", past),
            ("alone_query", alone),
            ("with_others_query", together),
            ("exposed_query", past),
        ):
            table = table_view(study, **entry[query])
            weight = table["summary"]["weight"].get("exact", "0/1")
            assert weight == exact
            assert all(row["failure_group"] == entry["key"] for row in table["rows"])

    grouped = table_view(
        study, selection=answer["selection"], group_by=["failure_group"]
    )
    assert grouped["summary"]["weight"]["exact"] == "1/1"
    assert {
        row["failure_group"]: row["weight"].get("exact")
        for row in grouped["rows"]
        if row["failure_group"] is not None
    } == {one["key"]: "1/1", two["key"]: "2/3"}

    # A filter shows the name of its group, and a name or a part of it is a filter.
    chosen = table_view(study, **one["table_query"])
    shown = {item["key"]: item["text"] for item in chosen["filters"] if "key" in item}
    label = next(
        row["failure_group_label"]
        for row in grouped["rows"]
        if row["failure_group"] == one["key"]
    )
    assert shown["failure_group"] == f"= {label}"
    assert label == "east – west · first, second"
    exact = table_view(
        study,
        selection=answer["selection"],
        group_by=["failure_group"],
        filters=[{"key": "failure_group", "text": f"={label}"}],
    )
    assert [row["failure_group"] for row in exact["rows"]] == [one["key"]]
    for text in ("east – west", "WEST"):
        named = table_view(
            study,
            selection=answer["selection"],
            group_by=["failure_group"],
            filters=[{"key": "failure_group", "text": text}],
        )
        assert {row["failure_group"] for row in named["rows"]} == {
            one["key"],
            two["key"],
        }
        assert named["columns"][0]["key"] == "failure_group"
        for row in named["rows"]:
            behind = table_view(study, **row["table_query"])
            assert behind["summary"]["weight"] == row["weight"]

    query = one["members_query"]
    first = study_view(study, **{**query, "page": {**query["page"], "limit": 1}})
    first = first["failure_members"]
    second = study_view(
        study, **{**query, "page": {**query["page"], "cursor": first["next"]}}
    )
    assert first["rows"][0]["cause"]["element"] == {"physical": "first"}
    whole = study_view(study, **one["composition_query"])["failure_composition"]
    assert (whole["member_count"], whole["length"]["exact"]) == (2, "5/1")
    assert "length" not in first
    assert second["failure_members"]["rows"][0]["cause"]["element"] == {
        "physical": "second"
    }
    case = case_screen_view(
        study, load=lambda _: run, map=False, **one["worst"]["case_query"]
    )
    assert case["failure_group"]["key"] == one["key"]
    assert case["failure_group"]["failed_members"] == [
        {"kind": "physical", "id": "first"},
        {"kind": "physical", "id": "second"},
    ]
    drawn = case_screen_view(study, load=lambda _: run, **one["worst"]["case_query"])
    marks = drawn["failure_group"]["marks"]
    assert marks == {"routes": [], "sites": [], "lines": [0], "insets": []}

    sampled = study_view(study, selection={"question": "sampled", "study": "single"})
    (sampled_group,) = sampled["participants"]["rows"]
    assert sampled_group["failed_count"] == 1
    page = study_view(study, **sampled_group["members_query"])["failure_members"]
    composition = study_view(study, **sampled_group["composition_query"])[
        "failure_composition"
    ]
    assert sampled_group["label"] == "east – west"
    assert (
        len(page["rows"]),
        composition["member_count"],
        composition["length"]["exact"],
    ) == (
        1,
        2,
        "5/1",
    )
    opened = case_screen_view(
        study, load=lambda _: run, map=False, **sampled_group["worst"]["case_query"]
    )["failure_group"]
    assert (
        len(opened["members"]),
        len(opened["failed_members"]),
        opened["length"],
    ) == (2, 1, composition["length"])
    assert [entry["note"] for entry in (one, whole, case["failure_group"])] == [
        "2 failed",
        "2 elements, 5.00 km, 2 failed",
        "2 elements, 5.00 km",
    ]
    assert (sampled_group["note"], composition["note"], opened["note"]) == (
        None,
        "2 elements, 5.00 km, 1 failed",
        "2 elements, 5.00 km",
    )
    assert size_note([4, 6], None, 1) == "4 to 6 elements, 1 failed"

    changed = tmp_path / "changed.yaml"
    changed.write_text(source.read_text().replace("length: 2", "length: 4"))
    changed_job = ModelJob(
        "tiny-2",
        changed,
        tmp_path / "changed.run.json",
        workers=1,
        coordinates={"design": "tiny", "seed": 2},
    )
    changed_run = _publish(changed_job, _run_job(changed_job))
    cohort = ScreenStudy.from_runs([run, changed_run], report={"bw_levels": [0.95]})
    sampled = study_view(cohort, selection={"question": "sampled", "study": "single"})
    (sampled_group,) = sampled["participants"]["rows"]
    page = study_view(cohort, **sampled_group["composition_query"])[
        "failure_composition"
    ]
    assert (page["member_count"], page["member_count_range"], page["length"]) == (
        None,
        [2, 2],
        None,
    )

    groups = FailureGroups(run.model)

    def physical(name):
        return {"failure": "probe", "effect": "down", "element": {"physical": name}}

    one, two = (groups.add(physical(name)) for name in ("first", "other"))
    assert one != two
    node = groups.add({"failure": "probe", "effect": "down", "element": {"node": "a"}})
    wire_only = groups.add(
        {"failure": "probe", "effect": "down", "element": {"domain": "both-links"}}
    )
    assert groups.groups[node]["wires"] == groups.groups[wire_only]["wires"]
    assert node != wire_only

    smaller = yaml.safe_load(source.read_text())
    del smaller["network"]["links"]["main"]
    circuits = FailureGroups(build_model(smaller))
    small_loss, large_loss = (
        circuits.add(physical(name)) for name in ("first", "other")
    )
    assert circuits.groups[small_loss]["wires"] == circuits.groups[large_loss]["wires"]
    assert small_loss != large_loss
    assert circuits.add(physical("unused-a")) != circuits.add(physical("unused-b"))
    drop = groups.add(
        {"failure": "probe", "effect": "drop", "element": {"link": "main"}}
    )
    down = groups.add(
        {"failure": "probe", "effect": "down", "element": {"link": "main"}}
    )
    assert drop != down


def test_study_groups_whole_links_across_seeds_and_composes_present_models(tmp_path):
    runs = []
    for seed, holder, count in ((1, "road", 2), (2, "road", 3), (3, "remote", 2)):
        doc = yaml.safe_load(STATIC)
        doc.pop("study")
        doc["network"]["links"] = {
            holder: {
                "ends": ["A", "B"],
                "links": {f"lane{i}": {"capacity": 4} for i in range(1, count + 1)},
            }
        }
        doc["failures"]["cable"] = {"links": [holder, f"{holder}/lane1"], "any": 1}
        job = ModelJob(
            f"seed-{seed}",
            doc,
            tmp_path / f"seed-{seed}.run.json",
            workers=1,
            coordinates={"design": "W", "seed": seed},
        )
        run = _publish(job, _run_job(job))
        assert run.status == "completed", run.issues
        runs.append(run)

    study = ScreenStudy.from_runs(runs, report={"axis": "design"})
    answer = study_view(study, selection={"question": "placed", "study": "cable"})
    groups = {
        row["cause"]["element"]["link"]: row for row in answer["participants"]["rows"]
    }
    assert groups["road"]["past"]["exact"] == "1/1"
    assert groups["road/lane1"]["past"]["exact"] == "1/1"
    assert groups["remote"]["past"]["exact"] == "1/2"
    assert len({groups[name]["key"] for name in ("road", "road/lane1", "remote")}) == 3
    assert sum(Fraction(row["past"]["exact"]) for row in groups.values()) == 3
    whole = groups["road"]
    composition = study_view(study, **whole["composition_query"])["failure_composition"]
    assert (composition["member_count"], composition["member_count_range"]) == (1, None)
    assert composition["note"] == "1 element, 1 failed, present in 2 of 3 seeds"
    table = table_view(study, **whole["table_query"])
    assert table["summary"]["weight"]["exact"] == "1/1"
    case = case_screen_view(
        study,
        load=lambda receipt: next(run for run in runs if run.content_sha256 == receipt),
        map=False,
        **whole["worst"]["case_query"],
    )
    assert case["failure_group"]["key"] == whole["key"]
    assert len(case["failure_group"]["wires"]) == 2


@pytest.mark.parametrize(
    ("indices", "expected"),
    [
        ([(0,), (1,)], "North down or South down"),
        ([(0, 1)], "North down and South down"),
        ([(0,), (0, 1)], "North down or North down and South down"),
        (None, "Recorded causes include North down, South down"),
    ],
)
def test_case_cause_statement(indices, expected):
    weights = (
        None
        if indices is None
        else [(combination, Fraction(1)) for combination in indices]
    )
    statement = _cause_statement(["North down", "South down"], ["a", "b"], weights)
    assert statement["cause_text"] == expected
    if weights is None:
        assert all(item["weight"] is None for item in statement["causes"])


def test_case_cause_statement_names_a_single_timed_cause():
    assert _cause_statement(["North down"], ["a"], None) == {
        "cause_text": "North down",
        "causes": [{"text": "North down", "addresses": [["a"]], "weight": None}],
    }


def test_case_cause_statement_combines_equal_captions_and_ranks_by_exact_weight():
    statement = _cause_statement(
        ["North down", "South down", "North down", "East down", "West down"],
        ["trunk", "b", "trunk/bundle", "d", "e"],
        [
            ((0,), Fraction(1, 6)),
            ((0, 1), Fraction(1, 4)),
            ((1,), Fraction(1, 12)),
            ((2,), Fraction(1, 3)),
            ((3,), Fraction(1, 12)),
            ((4,), Fraction(1, 12)),
        ],
    )
    assert statement["cause_text"] == (
        "North down or North down and South down or East down or 2 others"
    )
    assert [
        (item["text"], item["weight"]["exact"], item["addresses"])
        for item in statement["causes"]
    ] == [
        ("North down", "1/2", [["trunk"], ["trunk/bundle"]]),
        ("North down and South down", "1/4", [["trunk", "b"]]),
        ("East down", "1/12", [["d"]]),
        ("South down", "1/12", [["b"]]),
        ("West down", "1/12", [["e"]]),
    ]


def test_case_links_from_study_and_tables_open_every_failure_target(
    tmp_path, monkeypatch
):
    from netlab._screen_request import check_request
    from netlab.views import RunExplorer

    model = yaml.safe_load("""
units: {rate: Gb/s, resolution: 1}
physical:
  West:
    attrs: {lat: 40, lon: -100}
    physical:
      site: {attrs: {lat: 40, lon: -100}}
  East: {attrs: {lat: 41, lon: -90}}
  South: {attrs: {lat: 35, lon: -100}}
network:
  nodes:
    A: {location: West/site, nodes: {r: {count: 2}}}
    B: {location: East, nodes: {r: {count: 2}}}
    C: {location: South}
  links:
    feed: {ends: [C, 'A/r[1]'], capacity: 4}
    trunk:
      ends: [A, B]
      links:
        bundle:
          links:
            lane: {ends: [A/r, B/r], capacity: 4}
    spare: {ends: ['A/r[1]', 'B/r[1]'], capacity: 1}
domains:
  all-links: {links: '**', failure: {}}
  net: {nodes: '**', forwarding: {routing: shortest_paths}}
demands: {d: {source: C, destination: 'B/r[1]', rate: 1}}
failures:
  node-holder: {nodes: A}
  link-holder: {links: [trunk, trunk/bundle], any: 1}
  physical-holder: {physical: West}
  domain: {domains: all-links}
  single: {links: spare}
  qualified: {links: trunk/bundle/lane, any: 1}
  direction: {links: spare, from: 'A/r[1]'}
  bundle-direction: {links: trunk/bundle, from: A}
  drop: {links: spare, from: 'A/r[1]', effect: drop}
questions:
  q: {type: placement, demands: d, failures: [node-holder, link-holder, physical-holder, domain, single, qualified, direction, bundle-direction, drop]}
""")
    job = ModelJob("targets", model, tmp_path / "targets.run.json", workers=1)
    run = _publish(job, _run_job(job))
    assert run.status == "completed", run.issues
    study = ScreenStudy.from_runs([run])
    explorer = RunExplorer(run)
    diagnostic = [{"metric": "delivery", "op": "gt", "exact": "1/1", "unit": None}]
    by_study = {}
    addresses_by_study = {}
    bundle_request = None

    def open_case(request, kind):
        result = case_screen_view(study, load=lambda _: run, **request)
        drawing, group = result["map"], result["failure_group"]
        assert drawing["map"]["layout"] == "map"
        assert group["key"] == request["failure_group"]
        assert any(group["marks"].values())
        causes = result["statement"]["causes"]
        by_study.setdefault(kind, set()).add(result["statement"]["cause_text"])
        addresses_by_study.setdefault(kind, set()).update(
            address
            for cause in causes
            for combination in cause["addresses"]
            for address in combination
        )
        if kind in {"link-holder", "bundle-direction"}:
            assert group["wires"]
            assert len(group["marks"]["routes"]) == 1
            assert all(member["kind"] == "link" for member in group["members"])
            assert {tuple(mark["ref"]["id"]) for mark in drawing["breaks"]} == {
                tuple(wire) for wire in group["wires"]
            }
            assert drawing["breaks_omitted"] == 0
        page = check_request(
            "case",
            {**request, "map": False, "page": {"block": "objects", "failed": True}},
        )
        failed = case_screen_view(study, load=lambda _: run, **page)["objects"]
        if kind in {"direction", "bundle-direction"}:
            assert all("down from A" in cause["text"] for cause in causes)
            assert failed["total"] == len(group["wires"])
            assert all(row["state"] == "partial" for row in failed["rows"])
            assert all("down from A" in row["text"][0] for row in failed["rows"])
            offset = result["map"]["ref"]["offset"]
            assert explorer.objects("q", offset, down=True)["total"] == 0
        elif kind == "link-holder":
            assert failed["total"] == len(group["wires"])
            assert all(row["state"] == "down" for row in failed["rows"])
        elif kind == "drop":
            assert failed["total"] == 0

    for kind in model["failures"]:
        answer = study_view(
            study, selection={"question": "q", "study": kind}, limits=diagnostic
        )
        for cell in answer["failure_kinds"]:
            if not cell["kinds"]:
                continue
            focused = study_view(
                study,
                selection=answer["selection"],
                limits=diagnostic,
                focus={key: cell[key] for key in ("variant", "kinds", "weight_kind")},
            )
            for group in focused["participants"]["rows"]:
                request = group["worst"]["case_query"]
                open_case(request, kind)
                if kind == "link-holder":
                    bundle_request = request
                table = table_view(study, **group["table_query"])
                assert table["rows"] and table["next"] is None
                for row in table["rows"]:
                    open_case(
                        dict(
                            snapshot=table["snapshot"],
                            ref=row["case_ref"],
                            demand=row.get("demand"),
                            failure_group=row["failure_group"],
                        ),
                        kind,
                    )
    assert by_study.keys() == model["failures"].keys()
    assert by_study["link-holder"] == {
        "East – West · trunk down",
        "East – West · trunk/bundle down",
    }
    assert addresses_by_study["link-holder"] == {"trunk", "trunk/bundle"}
    assert all("(West)" not in text for text in by_study["physical-holder"])
    assert all("(all-links)" not in text for text in by_study["domain"])
    assert by_study["single"] == {"East – West · spare down"}
    assert by_study["qualified"] == {
        "East – West down",
        "East – West · trunk/bundle/lane down",
    }
    assert len(addresses_by_study["qualified"]) == 4
    assert all(
        address.startswith("trunk/bundle/lane · A/r[")
        for address in addresses_by_study["qualified"]
    )
    assert by_study["drop"] == {"East – West · spare drops traffic from A/r[1]"}

    assert bundle_request is not None
    monkeypatch.setattr("netlab._view_sites._MAX_BREAKS", 1)
    result = case_screen_view(study, load=lambda _: run, **bundle_request)
    assert len(result["map"]["breaks"]) == 1
    assert result["map"]["breaks_omitted"] == 3


def test_composition_keeps_a_declared_link_on_a_zero_probability_seed(tmp_path):
    runs = []
    for seed, probability in ((1, 1), (2, 0)):
        doc = yaml.safe_load(STATIC)
        doc.pop("study")
        doc["failures"]["cable"]["probability"] = probability
        job = ModelJob(
            f"seed-{seed}",
            doc,
            tmp_path / f"seed-{seed}.run.json",
            workers=1,
            coordinates={"design": "W", "seed": seed},
        )
        run = _publish(job, _run_job(job))
        assert run.status == "completed", run.issues
        runs.append(run)

    study = ScreenStudy.from_runs(runs, report={"axis": "design"})
    result = study_view(study, selection={"question": "placed", "study": "cable"})
    (group,) = result["participants"]["rows"]
    assert group["past"]["exact"] == "1/1"
    composition = study_view(study, **group["composition_query"])["failure_composition"]
    assert composition["member_count"] == 1
    assert composition["note"] == "1 element, 1 failed"


def test_failure_kinds_use_checked_inline_selectors_and_keep_paths(tmp_path):
    doc = yaml.safe_load(STATIC)
    doc.pop("study")
    doc["network"]["links"] = {
        side: {"ends": ["A", "B"], "capacity": 5, "attrs": {"side": side}}
        for side in ("east", "west")
    }
    selector = {"links": "**", "match": {"attrs.side": ["east", "west"]}}
    doc["failures"]["cable"] = {
        "modes": [
            {"weight": 1, "failures": [{**selector, "any": 1}]},
            {"weight": 1, "failures": [{**selector, "any": 2}]},
            {"weight": 1, "failures": [{**selector, "any": 1}, {"links": "west"}]},
        ]
    }
    job = ModelJob("modes", doc, tmp_path / "modes.run.json", workers=1)
    run = _publish(job, _run_job(job))
    assert run.status == "completed", run.issues
    study = ScreenStudy.from_runs([run])
    answer = study_view(study, selection={"question": "placed", "study": "cable"})
    prefix = "cable/modes/"
    cells = {tuple(cell["kinds"]): cell for cell in answer["failure_kinds"]}
    expected = {
        (prefix + "[0]/failures/[0]",): "east or west, any 1 (1)",
        (prefix + "[1]/failures/[0]",): "east or west, any 2",
        (
            prefix + "[2]/failures/[0]",
            prefix + "[2]/failures/[1]",
        ): "east or west, any 1 (2) + links west",
    }
    assert {keys: cell["label"] for keys, cell in cells.items()} == expected
    for keys, cell in cells.items():
        assert cell["failure_address"] == ", ".join(keys)
        table = table_view(study, **cell["table_query"])
        assert all(tuple(row["failure_kinds"]) == keys for row in table["rows"])


@pytest.mark.parametrize(
    ("selector", "label"),
    [
        ({"links": ["ab", "bc"]}, "links ab and bc"),
        ({"links": "**"}, "all links **"),
        (
            {"links": "**", "match": {"attrs.side": ["east", "west"]}},
            "all matching east or west",
        ),
    ],
)
def test_failure_kind_label_for_all_selected_elements(tmp_path, selector, label):
    doc = yaml.safe_load(STATIC)
    doc.pop("study")
    doc["network"]["links"] = {
        name: {"ends": ["A", "B"], "capacity": 5, "attrs": {"side": side}}
        for name, side in (("ab", "east"), ("bc", "west"))
    }
    doc["failures"]["cable"] = {
        "modes": [{"weight": 1, "failures": [{**selector, "any": "all"}]}]
    }
    job = ModelJob("all", doc, tmp_path / "all.run.json", workers=1)
    assert _publish(job, _run_job(job)).status == "completed"
    study = ScreenStudy.from_runs([read_run(job.output)])
    result = study_view(study, selection={"question": "placed", "study": "cable"})
    (cell,) = result["failure_kinds"]
    assert cell["kinds"] == ["cable/modes/[0]/failures/[0]"]
    assert cell["label"] == label


def test_node_holders_use_the_outermost_whole_node_across_models():
    from netlab_model import build_model

    from netlab._screen_groups import FailureGroups

    signatures = []
    for count in (2, 3):
        model = build_model(
            {
                "network": {
                    "nodes": {
                        "site": {
                            "nodes": {
                                "rack": {"nodes": {f"r{i}": {} for i in range(count)}},
                            }
                        }
                    }
                }
            }
        )
        resolver = FailureGroups(model)
        candidates = [
            resolver.add(
                {"failure": "probe", "element": {"node": address}, "effect": "down"}
            )
            for address in ("site", "site/rack", "site/rack/r0")
        ]
        assert candidates[0] == candidates[1] != candidates[2]
        signatures.append(candidates[0])
    assert len(set(signatures)) == 1


def test_a_cause_takes_down_what_it_names():
    from netlab_model import build_model

    from netlab._screen_groups import FailureGroups
    from tests.test_failure_laws import _design

    document = _design(
        law={
            "modes": [
                {"weight": 1, "failures": [{"domains": "duct"}]},
                {"weight": 1, "failures": [{"links": "direct"}]},
            ]
        }
    )
    document["domains"]["duct"] = {"links": ["direct", "upper"], "failure": {}}
    groups = FailureGroups(build_model(document))
    lines = {}
    for i, element in enumerate(({"domain": "duct"}, {"link": "direct"})):
        cause = {"failure": f"cuts/modes/[{i}]/failures/[0]", "effect": "down"}
        key = groups.add(cause | {"element": element})
        lines[i] = [name for name, *_ in groups.groups[key]["wires"]]
    # A port fails alone, also when its line runs in the duct.
    assert lines == {0: ["direct", "upper"], 1: ["direct"]}


def test_a_ratio_near_one_keeps_its_side():
    found = dict(ci_low=1.000141, ci_high=1.000269, p=0.0155, t_stat=41.0)
    assert _ratio_texts(1.000205, found, 0.05) == ["1.0002", "1.0001", "1.0003"]


def test_failures_without_places_are_named_by_what_fails():
    from netlab._screen_groups import caption, failed_elements

    causes = [
        {"failure": "f/modes/[0]/failures/[0]", "effect": "down", "element": element}
        for element in ({"physical": "a"}, {"physical": "b"}, {"link": "c"})
    ]
    assert failed_elements(causes) == "1 link + 2 physical elements"
    members = {
        name: {"cause": cause} for name, cause in zip("ab", causes, strict=False)
    }
    assert caption({"places": [], "members": members}) == "2 physical elements"
