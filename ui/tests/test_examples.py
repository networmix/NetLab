"""Packaged examples exercise the public model and evidence APIs."""

import builtins
from fractions import Fraction
from pathlib import Path

import pytest
from netlab_model import read_model, write_model

from netlab import (
    Quantity,
    StaticSelection,
    TimeSelection,
    check_row,
    compare,
    preview,
    read_run,
    run,
    run_jobs,
)
from netlab_ui.examples import EXAMPLES, make_example


def test_shared_duct_is_a_fresh_editable_study(tmp_path):
    example = make_example("shared", tmp_path)
    assert example.selection == {
        "row": "shared",
        "question": "duct-cut",
        "case_index": 1,
    }
    assert [job.row for job in example.jobs] == ["shared", "upgraded", "rerouted"]
    assert example.inputs == tuple(tmp_path / f"{job.row}.yaml" for job in example.jobs)
    assert tuple(job.model for job in example.jobs) == example.inputs
    for job in example.jobs:
        assert isinstance(job.outputs, StaticSelection)
        assert job.outputs == {"loads": True}
    assert {path.name for path in tmp_path.iterdir()} == {
        "shared.yaml",
        "upgraded.yaml",
        "rerouted.yaml",
    }
    assert example.report is not None
    run_jobs(example.jobs, processes=1)
    records = {job.row: read_run(job.output) for job in example.jobs}
    for path, job, capacity, route, down, delivered in zip(
        example.inputs,
        example.jobs,
        (100, 200, 100),
        ("south-route", "south-route", "bypass"),
        (("a", "b"), ("a", "b"), ("a",)),
        (0, 0, 80),
        strict=True,
    ):
        model = read_model(path)
        assert model.vars == {"link-capacity": capacity, "south-via": route}
        record = records[job.row]
        check_row(job, record)
        assert record.status == "completed"
        assert record["duct-cut"].verdict == ("violated" if delivered == 0 else "held")
        healthy, cut = record["duct-cut"].cases
        assert (healthy.delivered["sync"].amount, cut.delivered["sync"].amount) == (
            80,
            delivered,
        )
        assert (cut.offered["sync"].amount, cut.excused["sync"].amount) == (80, 0)
        assert cut.delivered["sync"].unit == "Gb/s"
        assert cut.causes == (
            {"failure": "duct-down", "effect": "down", "element": {"physical": "duct"}},
        )
        assert tuple(link["link"] for link in cut.down["links"]) == down
        assert {
            link: rate.amount
            for (link, end, _), rate in healthy.loads[("domain", "wan")].items()
            if end == "DC1"
        } == {"a": 40, "b": 40}
        assert record["single-link"].cases[1].delivered["sync"].amount == 80
    result = compare(example.jobs, records, report=example.report)
    assert result["pairs"] == (("shared", "upgraded"), ("shared", "rerouted"))
    assert [row["delivered"]["value"]["amount"] for row in result["rows"].values()] == [
        Fraction(80),
        Fraction(80),
        Fraction(80),
    ]
    assert [row["bac"]["value"]["area"] for row in result["rows"].values()] == [0, 0, 1]


def test_catalog_and_fresh_directories(tmp_path):
    assert EXAMPLES == {
        "shared": "Shared duct",
        "static-timed-cut": "Static and timed cut",
        "timed": "Timed outage",
        "maintenance": "Maintenance gate",
        "backbone": "Two-plane backbone",
        "recipe": "Metro fibre recipe",
        "fabric": "Leaf–spine fabric",
    }
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="Unknown example"):
        make_example("missing", empty)
    assert list(empty.iterdir()) == []

    original = make_example("shared", empty)
    original.inputs[0].write_text("# A user edit\n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty directory"):
        make_example("shared", empty)
    assert original.inputs[0].read_text(encoding="utf-8") == "# A user edit\n"

    other = tmp_path / "other"
    other.mkdir()
    fresh = make_example("shared", other)
    assert read_model(fresh.inputs[0]).vars["link-capacity"] == 100
    assert not any(job.output.exists() for job in fresh.jobs)


def test_failed_copy_removes_only_its_created_inputs(tmp_path, monkeypatch):
    original_open = Path.open

    def fail_second_file(path, mode="r", *args, **kwargs):
        if mode == "xb" and path.name == "upgraded.yaml":
            raise PermissionError("test write refusal")
        return original_open(path, mode, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", fail_second_file)
        with pytest.raises(PermissionError, match="test write refusal"):
            make_example("shared", tmp_path)
    assert list(tmp_path.iterdir()) == []
    assert len(make_example("shared", tmp_path).jobs) == 3


@pytest.mark.parametrize(
    ("name", "captures"),
    [("timed", (Fraction(1, 2), 3)), ("static-timed-cut", ())],
)
def test_time_example_can_be_prepared_without_sim(
    tmp_path, monkeypatch, name, captures
):
    original_import = builtins.__import__
    attempts = []

    def without_sim(name, *args, **kwargs):
        if name.startswith("netlab_sim"):
            attempts.append(name)
            raise ModuleNotFoundError("NetLab-Sim is unavailable", name="netlab_sim")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_sim)
    example = make_example(name, tmp_path)
    models = [
        preview(job, source=path.read_bytes())
        for job, path in zip(example.jobs, example.inputs, strict=True)
    ]
    assert attempts == []
    for job, model in zip(example.jobs, models, strict=True):
        assert isinstance(job.time_outputs, TimeSelection)
        assert job.time_outputs.delivery
        assert job.time_outputs.tables_at == captures
        outcome = run(model, names=job.names, workers=1, time_outputs=job.time_outputs)
        assert outcome.status == "refused"
        (issue,) = outcome.issues
        assert issue["rule"] == "missing-sim"
        assert "message" in issue
        assert "install" in issue["message"]


def test_static_timed_cut_sources_can_be_edited_and_reopened(tmp_path):
    example = make_example("static-timed-cut", tmp_path)
    assert example.report is None
    assert example.selection == {
        "row": "shared",
        "question": "duct-cut",
        "case_index": 1,
    }
    assert example.inputs == (
        tmp_path / "static-timed-cut.yaml",
        tmp_path / "rerouted.yaml",
    )
    assert tuple(job.model for job in example.jobs) == example.inputs
    assert tuple(job.row for job in example.jobs) == ("shared", "rerouted")
    shared, rerouted = (
        preview(job, source=path.read_bytes())
        for job, path in zip(example.jobs, example.inputs, strict=True)
    )
    assert shared.vars["south-via"] == "south-route"
    assert rerouted.vars["south-via"] == "bypass"
    assert write_model(rerouted.with_vars({"south-via": "south-route"})) == write_model(
        shared
    )

    original = example.inputs[0].read_bytes()
    edited = original.replace(b"south-via: south-route", b"south-via: bypass")
    assert write_model(preview(example.jobs[0], source=edited)) == write_model(rerouted)
    example.inputs[0].write_bytes(edited)
    fresh_dir = tmp_path / "fresh"
    fresh_dir.mkdir()
    fresh = make_example("static-timed-cut", fresh_dir)
    assert fresh.inputs[0].read_bytes() == original
    assert example.inputs[0].read_bytes() == edited
    assert fresh.inputs[1].read_bytes() == example.inputs[1].read_bytes()


def test_static_timed_cut_records_static_and_timed_delivery(tmp_path):
    example = make_example("static-timed-cut", tmp_path)
    run_jobs(example.jobs, processes=1)
    edges = (0, 1, Fraction(11, 10), Fraction(5, 4), 3, Fraction(63, 20), 4)
    intervals = tuple(zip(edges[:-1], edges[1:], strict=True))
    cause = {"failure": "duct-down", "effect": "down", "element": {"physical": "duct"}}
    for job, links, static, rates, losses in zip(
        example.jobs,
        (({"link": "a"}, {"link": "b"}), ({"link": "a"},)),
        (0, 80),
        ((80, 0, 0, 0, 0, 80), (80, 40, 40, 80, 80, 80)),
        ((172, 160), (10, 10)),
        strict=True,
    ):
        record = read_run(job.output)
        check_row(job, record)
        assert record.status == "completed"
        assert record.time_outputs == TimeSelection(delivery=True, tables_at=())
        assert tuple(record) == ("duct-cut", "duct-timeline")
        placement, timeline = record["duct-cut"], record["duct-timeline"]
        assert placement.status == timeline.status == "answered"
        assert placement.verdict == ("violated" if static == 0 else "held")
        healthy, cut = placement.cases
        assert healthy.delivered == {"sync": Quantity(Fraction(80), "Gb/s")}
        assert (cut.study, cut.state, cut.index) == ("duct-down", (), 1)
        assert cut.offered == {"sync": Quantity(Fraction(80), "Gb/s")}
        assert cut.excused == {"sync": Quantity(Fraction(0), "Gb/s")}
        assert cut.delivered == {"sync": Quantity(Fraction(static), "Gb/s")}
        assert cut.causes == (cause,)
        assert cut.down["links"] == links
        (leaf,) = cut.leaves
        assert (leaf.demand, leaf.expansion, leaf.sources, leaf.destinations) == (
            "sync",
            0,
            ("DC1",),
            ("DC2",),
        )

        (study,) = timeline.time_studies
        (realization,) = study.runs
        assert (
            realization.complete and realization.causes == () and realization.index == 0
        )
        assert realization.tables_at is None
        assert realization.covered == (
            Quantity(Fraction(0), "s"),
            Quantity(Fraction(4), "s"),
        )
        start, end = realization.events
        outage = (Quantity(Fraction(1), "s"), Quantity(Fraction(3), "s"))
        for event, kind, instant, down in (
            (start, "outage_start", outage[0], links),
            (end, "outage_end", outage[1], ()),
        ):
            assert (event["kind"], event["instant"]) == (kind, instant)
            assert event["cause"]["cause"] == cause
            assert event["cause"]["interval"] == outage
            assert event["change"]["down"] == {"nodes": (), "links": down, "edges": ()}

        delivery = realization.delivery
        assert delivery is not None
        for sample, (lo, hi), rate in zip(delivery, intervals, rates, strict=True):
            assert sample.interval == (
                Quantity(Fraction(lo), "s"),
                Quantity(Fraction(hi), "s"),
            )
            assert (sample.demand, sample.expansion) == ("sync", 0)
            assert sample.offered == Quantity(Fraction(80), "Gb/s")
            assert sample.excused == Quantity(Fraction(0), "Gb/s")
            assert sample.delivered == Quantity(Fraction(rate), "Gb/s")
        assert (
            realization.lost
            == study.worst_loss
            == Quantity(Fraction(losses[0]), ("Gb/s", "s"))
        )
        assert (
            sum(
                max(
                    0,
                    min(sample.interval[1].amount, 3)
                    - max(sample.interval[0].amount, 1),
                )
                * sum(q.amount for q in sample.loss.values())
                for sample in delivery
            )
            == losses[1]
        )


@pytest.mark.parametrize(
    ("name", "source", "expected_loss", "tables"),
    [
        ("timed", "timed_outage.yaml", 4, (Fraction(1, 2), 3)),
        ("maintenance", "gated_upgrade.yaml", 0, ()),
    ],
)
def test_time_examples_publish_timing_and_gates(
    tmp_path, name, source, expected_loss, tables
):
    example = make_example(name, tmp_path)
    assert example.report is None
    assert example.selection == {"row": name, "question": "timed", "case_index": None}
    assert example.inputs == (tmp_path / source,)
    (job,) = example.jobs
    assert isinstance(job.time_outputs, TimeSelection)
    assert job.time_outputs.delivery
    assert job.time_outputs.tables_at == tables
    assert tuple(map(type, job.time_outputs.tables_at)) == tuple(map(type, tables))
    run_jobs(example.jobs, processes=1)
    checked = read_run(job.output)
    assert isinstance(checked.time_outputs, TimeSelection)
    assert checked.time_outputs == job.time_outputs
    assert tuple(map(type, checked.time_outputs.tables_at)) == tuple(map(type, tables))
    check_row(job, checked)
    answer = checked["timed"]
    assert answer.cases == ()
    (study,) = answer.time_studies
    (realization,) = study.runs
    assert study.worst_loss is not None
    assert (study.worst_loss.amount, study.worst_loss.unit) == (
        expected_loss,
        ("Gb/s", "s"),
    )
    if name == "timed":
        captures = realization.tables_at
        assert captures is not None
        assert tuple(table.instant.amount for table in captures) == tables
        assert all(table.status == "recorded" and table.table for table in captures)
        assert tuple(q.amount for q in realization.covered) == (0, 4)
        assert study.largest_convergence is not None
        assert study.largest_convergence.amount == 3
        assert realization.delivery is not None
        assert [
            (tuple(q.amount for q in obs.interval), obs.delivered.amount)
            for obs in realization.delivery
        ] == [((0, 1), 2), ((1, 3), 0), ((3, 4), 2)]
    else:
        assert realization.tables_at is None
        assert tuple(q.amount for q in realization.covered) == (0, 200)
        assert [
            (event["element"]["task"][-1], event["instant"].amount)
            for event in realization.events
            if event["kind"] == "task_start"
        ] == [
            ("B", 0),
            ("C", 60),
            ("E", 120),
        ]
        (wait, *_) = [
            event for event in realization.events if event["kind"] == "task_wait"
        ]
        assert wait["reason"]["kind"] == "gate"
        assert wait["reason"]["checks"][0]["question"] == "operating/one-more"


def test_backbone_one_pair_cannot_establish_the_claim(tmp_path):
    example = make_example("backbone", tmp_path)
    assert example.selection == {
        "row": "path-b-50",
        "question": "placed",
        "case_index": 3,
    }
    assert example.inputs == tuple(
        tmp_path / f"path-b-{value}.yaml" for value in (50, 100)
    )
    assert tuple(job.model for job in example.jobs) == example.inputs
    assert example.report is not None
    assert (example.report.get("axis"), example.report.get("baseline")) == (
        "path-b",
        50,
    )
    run_jobs(example.jobs, processes=1)
    records = {job.row: read_run(job.output) for job in example.jobs}
    result = compare(example.jobs, records, report=example.report)
    assert result["pairs"] == (("path-b-50", "path-b-100"),)
    claim = result["claims"]["higher-scale"]
    assert (claim["conclusion"], claim["n"], claim["p"]) == ("not established", 1, None)
    for job, scale, offered, delivered in zip(
        example.jobs,
        (3, 4),
        (600, 800),
        ((400, 300, 500), (600, 400, 700)),
        strict=True,
    ):
        assert result["rows"][job.row]["alpha_star"]["value"] == scale
        answer = records[job.row]["placed"]
        assert (answer.cases[3].study, answer.cases[3].index) == ("one-plane", 1)
        for offset, rate in zip((1, 3, 5), delivered, strict=True):
            case = answer.cases[offset]
            assert sum(q.amount for q in case.offered.values()) == offered
            assert sum(q.amount for q in case.delivered.values()) == rate
            assert {q.unit for q in case.delivered.values()} == {"Gb/s"}
        (cause,) = answer.cases[5].causes
        assert cause["element"] == {"link": "wan-a1", "from": "bb-a1"}

    path = example.inputs[1]
    path.write_text(
        path.read_text(encoding="utf-8") + "\n# A later edit\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="input files|source|bytes"):
        compare(example.jobs, records, report=example.report)


def test_local_recipe_uses_the_edited_geography(tmp_path):
    example = make_example("recipe", tmp_path)
    assert example.selection == {"row": "metro", "question": "latency", "case_index": 0}
    assert example.report is None
    recipe, geography = example.inputs
    (job,) = example.jobs
    assert job.recipe == recipe == tmp_path / "metro.recipe.yaml"
    assert geography == tmp_path / "metros.yaml"
    for length, verdict, within in ((100, "held", 8), (400, "violated", 0)):
        if length == 400:
            text = geography.read_text(encoding="utf-8")
            geography.write_text(
                text.replace("length: 100", "length: 400"), encoding="utf-8"
            )
        batch = run_jobs(example.jobs, processes=1, build_timeout=15)
        checked = read_run(job.output)
        (effective,) = batch.plan
        check_row(effective, checked)
        assert checked.build is not None
        assert [step["name"] for step in checked.build["steps"]] == ["geography"]
        assert checked["latency"].verdict == verdict
        (case,) = checked["latency"].cases
        assert case.delivered["transfer"].amount == 8
        (delay,) = case.delay_within
        assert (delay.limit.amount, delay.limit.unit) == (1, "ms")
        assert delay.within is not None
        assert delay.within.amount == within


def test_leaf_spine_keeps_replication_after_one_spine_cut(tmp_path):
    example = make_example("fabric", tmp_path)
    assert example.report is None
    assert example.selection == {
        "row": "fabric",
        "question": "replication",
        "case_index": 1,
    }
    (path,) = example.inputs
    model = read_model(path)
    assert (len(model.nodes), len(model.links)) == (72, 512)
    (job,) = example.jobs
    run_jobs(example.jobs, processes=1)
    result = read_run(job.output)
    check_row(job, result)
    healthy, cut = result["replication"].cases
    assert cut.causes == (
        {"failure": "spine-cut", "effect": "down", "element": {"node": "spine[1]"}},
    )
    assert (
        healthy.delivered["replication"].amount
        == cut.delivered["replication"].amount
        == 80
    )
