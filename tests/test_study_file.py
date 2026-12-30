"""One set of model semantics at the start and inside a recipe."""

import json
import textwrap
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest
from netlab_model import (
    Index,
    Refused,
    build_model,
    changes,
    read_document,
    view_digest,
    write_model,
)
from netlab_topogen import Step
from netlab_topogen import run as build

import netlab.jobs as jobs_module
import netlab.study_file as study_file_module
from netlab import (
    InputError,
    PublicationError,
    compare,
    machine,
    read_plan,
    read_run,
    readings,
    run,
    run_jobs,
    study_changes,
)
from netlab.cli import main
from netlab.study_file import read_study_file
from netlab.views import RunExplorer, summary_text

EXAMPLES = Path(__file__).parents[1] / "docs/examples/study"


def study(tmp_path, text, **kwargs):
    source = tmp_path / "input.yaml"
    source.write_text(text)
    return read_study_file(source, output_dir=tmp_path, **kwargs)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("two-nodes", [10]),
        ("capacity", [8, 10, 12]),
        ("inline", [8, 10, 8, 15]),
    ],
)
def test_examples_return_delivered_values(tmp_path, name, expected):
    file = read_study_file(EXAMPLES / f"{name}.yaml", output_dir=tmp_path)
    delivered = []
    for job in file.jobs:
        model = file.preview(job)
        if file.settings:
            report = file.report_for(model)
            assert report["placement"] == "placed"
            assert job.metrics == readings(report)["metrics"]
        result = run(model, workers=1)["placed"]
        assert result.status == "answered"
        delivered.extend(result.answer.studies[0].leaf_value("delivered", 0))
    assert delivered == expected


def test_repair(tmp_path):
    pytest.importorskip("netlab_sim")
    file = read_study_file(EXAMPLES / "repair.yaml", output_dir=tmp_path)
    (job,) = file.jobs
    timed = run(file.preview(job), workers=1)["timed"]
    assert timed.status == "answered"
    (answer,) = timed.answer.studies
    assert answer.value("lost", 0) == 4
    assert answer.value("stable_from", 0) == 3


def test_plain_file_keeps_original_variables(tmp_path):
    file = study(tmp_path, "vars: {unused: 10}")
    (job,) = file.jobs
    assert job.model == tmp_path / "input.yaml"
    assert file.preview(job).vars == {"unused": 10}
    assert file.sha256 == "sha256:" + sha256(job.model.read_bytes()).hexdigest()


def test_study_changes_uses_the_whole_study_saved_with_one_row(tmp_path):
    text = (EXAMPLES / "capacity.yaml").read_text()
    jobs = tuple(replace(job, workers=1) for job in study(tmp_path, text).jobs)
    job = jobs[0]
    run_jobs(jobs)
    record = read_run(job.output)
    assert study_changes(record, job) is None
    assert study_changes(record, None) == {"declaration": "removed"}
    assert study_changes(None, job) == {"declaration": "added"}

    changed = text.replace("[8, 10, 16]", "[8, 1]").replace(
        "baseline: {cap: 8}", "baseline: {cap: 1}\n  outputs: {loads: true}"
    )
    current = study(tmp_path, changed)
    expected = {
        "axes": ["cap"],
        "rows": {"before": 3, "after": 2},
        "settings": [
            {"field": "baseline", "before": 8, "after": 1},
            {"field": "outputs", "before": None, "after": {"loads": True}},
        ],
    }
    assert study_changes(record, current) == expected
    assert study_changes(record, next(current.jobs)) == expected
    with_model_edit = study(tmp_path, text.replace("rate: 12", "rate: 14"))
    assert study_changes(record, with_model_edit) is None
    previewed = with_model_edit.preview(next(with_model_edit.jobs))
    assert any(
        (one.kind, one.address, one.field, one.before, one.after)
        == ("demands", "d", "rate", 12, 14)
        for one in changes(record.model, previewed)
    )
    saved = RunExplorer(record).recorded_study()
    assert study_changes(saved, current) == expected
    from netlab.run_record import _content_digest

    wire = json.loads(job.output.read_bytes())
    del wire["study"]["definition"]
    wire["content_sha256"] = _content_digest(wire)
    job.output.write_text(json.dumps(wire))
    with pytest.raises(ValueError, match="invalid study source or coordinates"):
        read_run(job.output)


def test_product_defaults_and_parameters_are_separate_from_start(tmp_path):
    file = study(
        tmp_path,
        """
vars: {cuts: [], x: 7}
network: {nodes: {n: {attrs.num: $x}}}
recipe:
  - sample:
      vars: [$seed, $cuts, '$$seed', 'file-$seed']
      $seed: $x
study:
  vars:
    seed: [1, true, 1.5, '1']
    design:
      Small: {}
      Large: {cuts: [{links: '**'}]}
""",
        steps={"sample": Step(lambda model, **kwargs: model)},
    )
    jobs = list(file.jobs)
    assert len({j.output for j in jobs}) == 8
    for i, job in enumerate(jobs):
        seed = [1, True, 1.5, "1"][i // 2]
        assert job.coordinates == {"seed": seed, "design": ["Small", "Large"][i % 2]}
        assert type(job.coordinates["seed"]) is type(seed)
        assert job.model == {"network": {"nodes": {"n": {"attrs.num": 7}}}}
        params = job.recipe[0]["sample"]
        assert params["vars"] == [
            seed,
            [{"links": "**"}] if i % 2 else [],
            "$seed",
            "file-$seed",
        ]
        assert type(params["vars"][0]) is type(seed)
        assert params["$seed"] == 7


def test_file_input_bound_after_substitution(tmp_path):
    source = tmp_path / "input.yaml"
    section = tmp_path / "part.yaml"
    section.write_text("vars: {k: 2}\nphysical: {p: {count: $k}}")
    text = (
        "vars: {k: 9}\nrecipe: [{add: {file: $src}}]\nstudy: {vars: {src: [part.yaml]}}"
    )
    denied = study(tmp_path, text, inputs=[source])
    with pytest.raises(Refused, match="part.yaml") as refusal:
        list(denied.jobs)
    assert refusal.value.refusals[0].places[0].key_path == (
        "recipe",
        Index(0),
        "add",
        "file",
    )
    file = study(tmp_path, text, inputs=[source, section])
    (job,) = file.jobs
    assert job.recipe == ({"add": {"file": str(section)}},)
    assert len(file.preview(job).physical) == 2
    _, trace = build(job.recipe, steps=file.steps)
    assert trace[0]["input_digests"] == {
        "file": "sha256:" + sha256(section.read_bytes()).hexdigest()
    }


LOCAL = "network: {nodes: {a: {}, b1: {}, b2: {}}, links: {l: {expand: {vars: [{k: [b1, b2]}]}, ends: [a, $k], capacity: 1}}}"
PATTERN = "network: {nodes: {a: {}, b: {count: 2}}, links: {l: {ends: [a, 'b[$k]'], capacity: $cap}}}"


@pytest.mark.parametrize(
    ("fragment", "variables", "expected"),
    [
        (LOCAL, "{}", ["l[b1] (a, b1)", "l[b2] (a, b2)"]),
        (PATTERN, "{k: [2], cap: [7]}", ["l (a, b[2])"]),
    ],
)
def test_same_model_in_root_and_add(tmp_path, fragment, variables, expected):
    documents = []
    for body in (fragment, "recipe: [{add: {" + fragment + "}}]"):
        file = study(
            tmp_path, body + "\nvars: {unused: 11}\nstudy: {vars: " + variables + "}"
        )
        (job,) = file.jobs
        model = file.preview(job)
        assert [model.links.identity(i) for i in range(len(model.links))] == expected
        documents.append(write_model(model, compact=True))
        if job.recipe:
            assert job.model == {}
            _, trace = build(job.recipe, steps=file.steps)
            assert trace[0]["parameters"] == job.recipe[0]["add"]
            assert "unused" not in repr(trace[0]["parameters"])
    assert documents[0] == documents[1]


def test_conflict_in_root_and_add_names_both_sites(tmp_path):
    for body in (LOCAL, "recipe: [{add: {" + LOCAL + "}}]"):
        file = study(tmp_path, body + "\nstudy: {vars: {k: [b1]}}")
        with pytest.raises(Refused, match="k=b1") as caught:
            list(file.jobs)
        issue = caught.value.refusals[0]
        assert issue.rule == "binding-conflict"
        assert [p.line for p in issue.places] == [1, 2]
        assert issue.places[1].key_path == ("study", "vars", "k", Index(0))


def test_address_variable_is_introduced_once(tmp_path):
    file = study(
        tmp_path,
        PATTERN
        + """
recipe:
  - add:
      demands: {d: {source: a, destination: 'b[$k]', rate: 1}}
study: {vars: {k: [1, 2], cap: [7]}}
""",
    )
    for job in file.jobs:
        assert "vars" not in job.recipe[0]["add"]
        assert file.preview(job).vars == {"k": job.coordinates["k"]}


def test_add_duplicate_maps_both_declarations_to_source(tmp_path):
    file = study(tmp_path, "physical: {x: {}}\nrecipe:\n  - add: {physical: {x: {}}}")
    with pytest.raises(InputError) as caught:
        file.preview(next(file.jobs))
    (issue,) = caught.value.issues
    assert issue["rule"] == "stated-twice"
    assert [(p["source"], p["line"]) for p in issue["places"]] == [
        (str(tmp_path / "input.yaml"), 1),
        (str(tmp_path / "input.yaml"), 3),
    ]


def test_select_question_and_study_by_resolved_failure_rows(tmp_path):
    base = (EXAMPLES / "two-nodes.yaml").read_text()
    base = (
        base.split("questions:")[0]
        + """failures: {x: {links: ab}, y: {nodes: A}}
questions:
  plain: {type: placement, demands: d}
  loaded: {type: placement, demands: d, failures: [x]}
study: {metrics: [bac], bw_levels: [0.9]}
"""
    )
    file = study(tmp_path, base)
    report = file.report_for(file.preview(next(file.jobs)))
    assert report["placement"] == "loaded" and report["failure_study"] == "x"
    for text, field in [
        (base.replace("[x]", "[x, y]"), "failure_study"),
        (base.replace("[bac], bw_levels: [0.9]", "[delivered]"), "placement"),
    ]:
        ambiguous = study(tmp_path, text)
        with pytest.raises(Refused, match=field) as exc:
            ambiguous.report_for(ambiguous.preview(next(ambiguous.jobs)))
        assert exc.value.refusals[0].places[0].line == len(text.splitlines())


@pytest.mark.parametrize(
    ("kind", "metric"), [("placement", "delivered"), ("max_scale", "alpha_star")]
)
def test_an_ambiguous_question_is_refused_with_the_field_that_selects_it(
    tmp_path, kind, metric
):
    base = (EXAMPLES / "two-nodes.yaml").read_text().split("questions:")[0]
    base += f"""questions:
  one: {{type: {kind}, demands: d}}
  two: {{type: {kind}, demands: d}}
"""
    file = study(tmp_path, base + f"study: {{metrics: [{metric}]}}")
    with pytest.raises(Refused) as exc:
        file.report_for(file.preview(next(file.jobs)))
    assert (
        f"Select one {kind} question from ['one', 'two'] in study: {{{kind}: ...}}"
    ) in str(exc.value)
    file = study(tmp_path, base + f"study: {{metrics: [{metric}], {kind}: one}}")
    assert file.report_for(file.preview(next(file.jobs)))[kind] == "one"


def test_settings_claims_and_retained_data(tmp_path):
    file = study(
        tmp_path,
        """
recipe: [{add: {physical: {a: {attrs.seed: $seed}}}}]
study:
  vars: {seed: [1, 2]}
  baseline: {seed: 1}
  metrics: [bac, latency_stretch, cost_power]
  bw_levels: [0.9]
  reliable_bw_level: 0.99
  shared_through: add
  claims: {delta: {variant: 2, metric: bac.bw_at_90, normalization: difference}}
  family: per_metric
  significance: 0.05
""",
    )
    settings = file.settings
    assert (settings["axis"], settings["baseline"], settings["shared_through"]) == (
        "seed",
        1,
        "add",
    )
    assert settings["claims"]["delta"]["variant"] == 2
    assert settings["bw_levels"] == [0.9] and settings["reliable_bw_level"] == 0.99
    assert next(file.jobs).outputs["cost_distribution"] is True


@pytest.mark.parametrize(
    ("text", "key"),
    [
        ("model: {}\nrecipe: [{add: {}}]", "model"),
        ("recipe: []", "recipe"),
        ("recipe: {}", "recipe"),
        ("recipe: [1]", Index(0)),
        ("recipe: [{unknown: {}}]", "unknown"),
        ("recipe: [{add: 1}]", "add"),
        ("recipe: [{add: {}, wiring: {}}]", Index(0)),
        ("recipe: [{add: {file: 1}}]", "file"),
        ("recipe: [{add: {file: x, physical: {}}}]", "file"),
        ("recipe: [{wiring: {pop: $missing}}]", "pop"),
        ("recipe: [{add: {unknown: {}}}]", "unknown"),
        ("vars: {x: 1}\nrecipe: [{add: {vars: {x: 2}}}]", "x"),
        ("vars: {x: $x}\nstudy: {}", "x"),
        ("physical: {a: {count: -1}}\nstudy: {}", "count"),
        ("study: 2", "study"),
        ("study: {axis: x}", "axis"),
        ("study: {typo: [1]}", "typo"),
        ("study: {vars: 1}", "vars"),
        ("study: {vars: {k: []}}", "k"),
        ("study: {vars: {k: {}}}", "k"),
        ("study: {vars: {k: [1, 1]}}", Index(1)),
        ("study: {vars: {k: [[2]]}}", Index(0)),
        ("study: {vars: {k: [.inf]}}", Index(0)),
        ("study: {vars: {k: [1], k: [2]}}", "k"),
        ("study: {vars: {bad.name: [1]}}", "bad.name"),
        ("study: {vars: {k: [1], d: {B: {k: 2}}}}", "k"),
        ("study: {vars: {d: {A: {k: 1}, B: {}}}}", "B"),
        ("study: {vars: {d: {A: []}}}", "A"),
        ("study: {vars: {d: {A: {x.y: 3}}}}", "x.y"),
        ("study: {metrics: [missing]}", "metrics"),
        ("study: {bw_levels: [0.9, 0.9]}", "bw_levels"),
        ("study: {reliable_bw_level: 0}", "reliable_bw_level"),
        ("study: {shared_through: absent}", "shared_through"),
        ("study: {baseline: {}}", "baseline"),
        ("study: {vars: {k: [1, 2]}, baseline: {k: true}}", "k"),
        ("study: {metrics: [delivered], claims: {x: {}}}", "claims"),
        ("study: {outputs: {bad: true}}", "outputs"),
        ("study: {placement: 4}", "placement"),
    ],
)
def test_file_refusals(tmp_path, text, key):
    with pytest.raises(Refused) as exc:
        list(study(tmp_path, text).jobs)
    places = [p for issue in exc.value.refusals for p in issue.places]
    assert any(
        p.source == str(tmp_path / "input.yaml")
        and p.line > 0
        and p.column > 0
        and p.key_path
        and p.key_path[-1] == key
        for p in places
    ), exc.value


def test_external_add_is_a_row_input(tmp_path):
    from netlab import write_plan

    base, questions = (EXAMPLES / "two-nodes.yaml").read_text().split("questions:")
    path = tmp_path / "questions.yaml"
    path.write_text("questions:" + questions)
    file = study(
        tmp_path,
        base + "recipe: [{add: {file: questions.yaml}}]\nstudy: {metrics: [delivered]}",
    )
    (job,) = file.jobs
    batch = run_jobs([job], steps=file.steps)
    assert batch[job.row]["placed"].status == "answered"
    (fact,) = read_run(job.output).build["input_files"]
    assert fact == {
        "kind": "step",
        "parameter": "file",
        "step": 0,
        "path": str(path),
        "written_path": "questions.yaml",
        "sha256": "sha256:" + sha256(path.read_bytes()).hexdigest(),
    }

    plan = tmp_path / "study.json"
    write_plan(plan, batch.study)
    assert read_plan(plan).rows[0].build_input_files == (fact,)
    data = json.loads(plan.read_bytes())
    for item in data["rows"][0]["files"]:
        if item["kind"] == "step":
            del item["written_path"]
    plan.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="written_path"):
        read_plan(plan)
    record = json.loads(job.output.read_bytes())
    del record["build"]["input_files"][0]["written_path"]
    job.output.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="written_path"):
        read_run(job.output)


def test_missing_variant_and_unplanned_baseline_name_the_coordinate(tmp_path):
    with pytest.raises(Refused, match="design=Small.*cap"):
        study(tmp_path, "study: {vars: {design: {Large: {cap: 9}, Small: {}}}}")
    with pytest.raises(Refused, match="seed=13"):
        study(tmp_path, "study: {vars: {seed: [11, 12]}, baseline: {seed: 13}}")
    with pytest.raises(Refused, match="seed=13") as caught:
        study(
            tmp_path,
            """
study:
  vars: {seed: [11,12]}
  baseline: {seed: 11}
  metrics: [delivered]
  claims: {diff: {metric: delivered, variant: 13, normalization: difference}}
  family: per_metric
  significance: 0.05
""",
        )
    assert caught.value.refusals[0].places[0].key_path == (
        "study",
        "claims",
        "diff",
        "variant",
    )


def test_late_variable_does_not_change_prefix(tmp_path):
    file = study(
        tmp_path,
        """
vars: {cuts: []}
recipe:
  - add: {network: {nodes: {a: {}, b: {}}, links: {ab: {ends: [a, b], capacity: 7}}}}
  - add:
      failures:
        mix: {modes: [{weight: 1, failures: $cuts, effect: down}]}
study:
  vars:
    design:
      Small: {}
      Large: {cuts: [{links: ab, any: 1}]}
""",
    )
    a, b = file.jobs
    assert a.model == b.model == {}
    first, second = (build(j.recipe, steps=file.steps)[1] for j in (a, b))
    assert first[0] == second[0]
    assert first[1]["input_digest"] == second[1]["input_digest"]
    assert first[1]["output_digest"] != second[1]["output_digest"]
    assert first[1]["parameters"]["failures"]["mix"]["modes"][0]["failures"] == []


def test_row_refusal_names_variant_and_file(tmp_path):
    file = study(
        tmp_path,
        """
study:
  vars: {design: {Small: {file_name: main.yaml}, Large: {file_name: 17}}}
recipe:
  - add: {file: $file_name}
""",
    )
    rows = file.jobs
    assert next(rows).coordinates == {"design": "Small"}
    with pytest.raises(Refused, match="design=Large") as caught:
        next(rows)
    assert caught.value.refusals[0].places[0].key_path == (
        "recipe",
        Index(0),
        "add",
        "file",
    )


@pytest.mark.parametrize(
    ("field", "value"), [("family", "[unknown]"), ("significance", "0")]
)
def test_claim_setting_is_located(tmp_path, field, value):
    settings = {"family": "per_metric", "significance": "0.05", field: value}
    with pytest.raises(Refused) as exc:
        study(
            tmp_path,
            """
study:
  vars: {cap: [1,2]}
  baseline: {cap: 1}
  metrics: [delivered]
  claims: {diff: {metric: delivered, variant: 2, normalization: difference}}
  family: %s
  significance: %s
"""
            % (settings["family"], settings["significance"]),
        )
    assert ("study", field) in {
        place.key_path for place in exc.value.refusals[0].places
    }


def test_select_timed_question_and_refuse_access_to_source(tmp_path):
    text = (EXAMPLES / "repair.yaml").read_text() + "\nstudy: {metrics: [time_metrics]}"
    file = study(tmp_path, text)
    assert file.report_for(file.preview(next(file.jobs)))["loss_over_time"] == "timed"
    with pytest.raises(Refused) as denied:
        study(tmp_path, text, inputs=[])
    assert denied.value.refusals[0].places[0].source == str(tmp_path / "input.yaml")


def test_bad_yaml_names_file_and_position(tmp_path):
    with pytest.raises(Refused) as exc:
        study(tmp_path, "study: [")
    place = exc.value.refusals[0].places[0]
    assert place.source == str(tmp_path / "input.yaml")
    assert place.line == 1 and place.column > 0


def test_preview_preserves_coordinate_and_external_places(tmp_path):
    part = tmp_path / "part.yaml"
    part.write_text("physical:\n  a: {}")
    file = study(
        tmp_path,
        """study: {vars: {design: {Small: {}}, powered: [true]}}
recipe:
  - add: {file: part.yaml}
  - add: {physical: {a: {attrs.powered: $powered}}}
""",
    )
    with pytest.raises(InputError, match="design=Small, powered=true") as caught:
        file.preview(next(file.jobs))
    (issue,) = caught.value.issues
    assert [(p["source"], p["line"]) for p in issue["places"]] == [
        (str(part), 2),
        (str(tmp_path / "input.yaml"), 4),
    ]


def test_step_requirement_and_file_limit_name_the_source(tmp_path):
    file = study(tmp_path, "recipe:\n  - wiring: {}")
    with pytest.raises(InputError) as caught:
        file.preview(next(file.jobs))
    place = caught.value.issues[0]["places"][0]
    assert (place["source"], place["line"]) == (str(tmp_path / "input.yaml"), 2)
    with pytest.raises(Refused) as exc:
        study(tmp_path, "network: {}", input_max_bytes=4)
    assert exc.value.refusals[0].places[0].source == str(tmp_path / "input.yaml")


@pytest.mark.parametrize("field", ["placement", "failure_study"])
def test_explicit_report_name_must_match_model(tmp_path, field):
    base = (EXAMPLES / "two-nodes.yaml").read_text()
    file = study(tmp_path, base + f"study:\n  metrics: [delivered]\n  {field}: missing")
    with pytest.raises(Refused, match="missing") as exc:
        file.report_for(file.preview(next(file.jobs)))
    assert exc.value.refusals[0].places[0].key_path == ("study", field)


def test_claim_comparing_baseline_to_itself_identifies_design(tmp_path):
    with pytest.raises(Refused, match="design=Small") as exc:
        study(
            tmp_path,
            """study:
  vars: {design: {Small: {}, Large: {}}}
  metrics: [delivered]
  baseline: {design: Small}
  claims: {diff: {metric: delivered, variant: Small, normalization: difference}}
  family: per_metric
  significance: 0.05
""",
        )
    assert exc.value.refusals[0].places[0].key_path == ("study", "claims")


def _invoke(capsys, command, source, *args):
    main([command, str(source), *map(str, args), "--json"])
    return json.loads(capsys.readouterr().out)["data"]


@pytest.mark.timeout(120)
def test_same_document_for_check_build_run_and_plan_import(tmp_path, capsys):
    source = tmp_path / "experiment"
    source.write_text(
        (EXAMPLES / "two-nodes.yaml").read_text()
        + """
recipe: [{add: {physical: {x: {attrs.seed: $seed}}}}]
study:
  vars: {seed: [11,12], design: {A: {}, B: {}}}
  metrics: [delivered]
  baseline: {design: A}
  shared_through: add
"""
    )
    checked = _invoke(capsys, "check", source)
    coords = [{"seed": s, "design": d} for s in (11, 12) for d in ("A", "B")]
    assert [row["coordinates"] for row in checked["rows"]] == coords
    for cmd in ("build", "run"):
        result = _invoke(capsys, cmd, source, "--output-dir", tmp_path / cmd)
        assert len(result["rows"]) == 4 and result["comparison"]
        metadata = result["plan"]
        path = Path(metadata["path"])
        plan = read_plan(path, inputs=[source], expected_sha256=metadata["sha256"])
        assert [row.coordinates for row in plan.rows] == coords
        assert plan.report["placement"] == "placed"
        assert compare(plan, {row.row: read_run(row.output) for row in plan.rows})
    for key in ("files", "coordinates", "steps"):
        document = json.loads(path.read_bytes())
        row = document["rows"][0]
        if key == "files":
            row[key] = []
        elif key == "coordinates":
            row["job"][key]["seed"] = 12
        else:
            row[key]["trace"][0]["parameters"]["physical"] = {}
        edited = tmp_path / "edited.json"
        edited.write_text(json.dumps(document))
        with pytest.raises(ValueError):
            read_plan(edited)
    source.write_text(source.read_text() + "\n")
    assert len(read_plan(path).rows) == 4
    with pytest.raises(ValueError, match="changed since preparation"):
        read_plan(path, inputs=[source], expected_sha256=metadata["sha256"])


@pytest.mark.timeout(120)
def test_separate_plans_and_unpaired_readings_in_one_directory(tmp_path, capsys):
    folder = tmp_path / "inputs"
    folder.mkdir()
    for example in ("inline", "capacity"):
        (folder / f"{example}.yaml").write_bytes(
            (EXAMPLES / f"{example}.yaml").read_bytes()
        )
    data = _invoke(capsys, "run", folder, "--output-dir", tmp_path)
    assert len(data["rows"]) == 7
    paired, unpaired = data["studies"]
    assert paired["comparison"] and "comparison" not in unpaired
    assert all(
        r["readings"]["delivered"]["status"] == "established" for r in data["rows"][3:]
    )
    record = json.loads((tmp_path / "capacity-1.run.json").read_bytes())
    source = folder / "capacity.yaml"
    assert record["study"]["coordinates"] == {"cap": 8}
    assert record["provenance"]["input_files"] == [
        {
            "kind": "study",
            "path": str(source),
            "sha256": "sha256:" + sha256(source.read_bytes()).hexdigest(),
        }
    ]


def test_a_study_without_metrics_leaves_its_plan(tmp_path, capsys):
    source = tmp_path / "loads.yaml"
    source.write_text(
        (EXAMPLES / "capacity.yaml").read_text().split("  metrics:")[0]
        + "  baseline: {cap: 8}\n"
    )
    data = _invoke(capsys, "run", source, "--output-dir", tmp_path / "out")
    assert data["plan"]["metrics"] == [] and "comparison" not in data
    plan = read_plan(
        data["plan"]["path"], inputs=[source], expected_sha256=data["plan"]["sha256"]
    )
    assert plan.report == {"axis": "cap", "baseline": 8}
    assert [row.coordinates for row in plan.rows] == [{"cap": n} for n in (8, 10, 16)]
    records = {row.row: read_run(row.output) for row in plan.rows}
    assert plan.receipts == {name: run.content_sha256 for name, run in records.items()}

    with pytest.raises(ValueError, match="declares no metrics to compare"):
        compare(plan, records)
    # A comparison that is chosen later says so.
    report = {**plan.report, "metrics": ["delivered"], "placement": "placed"}
    result = compare(plan, records, report=report)
    assert all(pair["post_hoc"] for pair in result["claims"].values())
    assert {row["delivered"]["status"] for row in result["rows"].values()} == {
        "established"
    }


def test_python_leaves_the_same_plan_and_a_single_recipe_leaves_none(tmp_path):
    source = tmp_path / "loads.yaml"
    text = (EXAMPLES / "capacity.yaml").read_text()
    source.write_text(text.split("  metrics:")[0])
    batch = run_jobs(read_study_file(source, output_dir=tmp_path).jobs)
    assert batch.study is not None and batch.study.report == {}
    assert batch.study.receipts.keys() == batch.keys()

    # Without a study there is one row and nothing that ties it to others.
    source.write_text(
        (EXAMPLES / "two-nodes.yaml").read_text()
        + "recipe: [{add: {physical: {x: {attrs.seed: 1}}}}]\n"
    )
    single = read_study_file(source, output_dir=tmp_path / "single").jobs
    assert run_jobs(single).study is None


def test_study_plan_cannot_replace_a_step_input(tmp_path, capsys):
    source = tmp_path / "example.yaml"
    source.write_text(
        (EXAMPLES / "two-nodes.yaml").read_text()
        + """
recipe: [{add: {file: example.plan.json}}]
study: {metrics: [delivered]}
"""
    )
    other = tmp_path / "example.plan.json"
    original = '{"physical":{"p":{}}}'
    other.write_text(original)
    with pytest.raises(SystemExit) as exc:
        _invoke(capsys, "run", source, "--output-dir", tmp_path)
    assert exc.value.code == 2
    assert "example.plan.json" in capsys.readouterr().err
    assert other.read_text() == original
    assert not list(tmp_path.glob("*.run.json"))


def test_source_change_after_solve_preserves_old_output(tmp_path):
    file = study(tmp_path, (EXAMPLES / "two-nodes.yaml").read_text() + "study: {}")
    job = next(file.jobs)
    source = tmp_path / "input.yaml"
    job.output.write_text("previous")

    def replace_source(event):
        if event.kind == "finished" and event.stage == "solve":
            source.write_text("study: {}")

    with pytest.raises(PublicationError, match="changed"):
        run_jobs([job], inputs=[source], on_event=replace_source, overwrite=True)
    assert job.output.read_text() == "previous"


@pytest.mark.timeout(120)
def test_replay_one_prepared_study_row_retains_start_and_steps(tmp_path):
    file = study(tmp_path, (EXAMPLES / "inline.yaml").read_text())
    batch = run_jobs(list(file.jobs))
    job = batch.study.rows[2]
    single = run_jobs([job], overwrite=True)
    assert single[job.row].status == "completed"
    assert single[job.row]["placed"].cases[0].delivered["d"].amount == 8


def test_prefix_preserves_external_locations_when_staged(tmp_path):
    part = tmp_path / "part.yaml"
    part.write_text("physical:\n  a: {}")
    source = tmp_path / "input.yaml"
    file = study(
        tmp_path,
        """study: {vars: {seed: [1,2,3]}}
recipe:
  - add: {file: part.yaml}
  - add: {physical: {a: {attrs.seed: $seed}}}
""",
        inputs=[source, part],
    )
    batch = run_jobs(list(file.jobs), processes=1, inputs=[source, part])
    for job in file.jobs:
        run = batch[job.row]
        assert run.status == "refused"
        (issue,) = run.issues
        assert [(p["source"], p["line"]) for p in issue["places"]] == [
            (str(part), 2),
            (str(source), 4),
        ]


def test_overlay_uses_authorized_disk_revision_and_edited_bytes(tmp_path):
    source = tmp_path / "input.yaml"
    source.write_text("invalid: [")
    revision = sha256(source.read_bytes()).hexdigest()
    edited = (EXAMPLES / "inline.yaml").read_bytes()
    file = read_study_file(
        source, output_dir=tmp_path, inputs={source: revision}, source=edited
    )
    assert file.sha256 == "sha256:" + sha256(edited).hexdigest()
    assert file.preview(next(file.jobs)).questions.addresses[0] == "placed"
    source.write_text("changed")
    with pytest.raises(Refused, match="changed"):
        read_study_file(
            source, output_dir=tmp_path, inputs={source: revision}, source=edited
        )


def test_generated_comparison_requires_explicit_boundary(tmp_path):
    with pytest.raises(Refused, match="design=A.*shared_through") as caught:
        study(
            tmp_path,
            """recipe: [{add: {physical: {x: {}}}}]
study:
  vars: {design: {A: {}, B: {}}}
  metrics: [delivered]
  baseline: {design: A}
""",
        )
    assert caught.value.refusals[0].places[0].line == 5


def test_cli_comparison_uses_the_authored_claim_and_pinned_plan(tmp_path, capsys):
    source = tmp_path / "pairs.yaml"
    start = (EXAMPLES / "capacity.yaml").read_text().split("study:")[0]
    source.write_text(
        start
        + """physical: {x: {attrs.seed: $seed}}
study:
  vars: {seed: [11,12,13], cap: [8,10]}
  metrics: [delivered]
  baseline: {cap: 8}
  claims: {gain: {variant: 10, metric: delivered, normalization: difference}}
  family: [gain]
  significance: 0.05
"""
    )
    data = _invoke(capsys, "run", source, "--output-dir", tmp_path, "--jobs", 2)
    saved = data["plan"]
    plan = read_plan(saved["path"], inputs=[source], expected_sha256=saved["sha256"])
    assert plan.report["baseline"] == 8
    assert plan.report["axis"] == "cap"
    assert list(plan.report["metrics"]) == ["delivered"]
    assert plan.report["claims"]["gain"]["variant"] == 10
    files = [job.output for job in reversed(plan.rows)]
    compared = _invoke(
        capsys,
        "compare",
        saved["path"],
        *files,
        "--plan-sha256",
        saved["sha256"],
        "--input",
        source,
        "--jobs",
        2,
    )
    assert compared == {**data["comparison"], "summary": data["summary"]}
    assert len(compared["pairs"]) == 3
    assert all("gain" in pair["claims"] for pair in compared["pairs"])
    gain = compare(plan, files)["claims"]["gain"]
    assert gain["estimate"] == 2
    assert not gain.get("post_hoc", False)


@pytest.mark.parametrize("directory", [False, True])
def test_comparison_error_keeps_each_plan_answers_and_refusal(
    tmp_path, capsys, directory
):
    folder = tmp_path / "inputs"
    folder.mkdir()
    sources = [folder / "first.yaml"]
    if directory:
        sources.append(folder / "second.yaml")
    for source in sources:
        source.write_text(
            (EXAMPLES / "repair.yaml").read_text().split("demands:")[0]
            + """failures: {cut: {links: wire}}
recipe:
  - add:
      demands: {gold: {source: $src, destination: B, rate: 2}}
      questions:
        timed:
          type: loss_over_time
          demands: gold
          horizon: $h
          outages: [{failures: cut, start: 1, end: 3}]
study:
  vars:
    design:
      a: {h: 4, src: A}
      b: {h: 5, src: A}
      c: {h: 4, src: Z}
  shared_through: start
  metrics: [time_metrics]
  baseline: {design: a}
  claims: {gain: {metric: time_metrics.worst_loss, variant: b, normalization: difference}}
  family: [gain]
  significance: 0.05
"""
        )
    with pytest.raises(SystemExit) as failure:
        main(
            [
                "run",
                str(folder if directory else sources[0]),
                "--output-dir",
                str(tmp_path),
                "--json",
            ]
        )
    assert failure.value.code == 1
    reply = json.loads(capsys.readouterr().out)
    assert not reply["ok"]
    data = reply["data"]
    studies = data["studies"] if directory else [data]
    assert len(data["rows"]) == 3 * len(sources)
    for source, study in zip(sources, studies, strict=True):
        assert "comparison" not in study and "summary" not in study
        plan = study["plan"]
        path = tmp_path / f"{source.stem}.plan.json"
        assert Path(plan["path"]) == path
        assert sha256(path.read_bytes()).hexdigest() == plan["sha256"]
        rows = [r for r in data["rows"] if r["row"].startswith(source.stem)]
        assert [r["status"] for r in rows] == ["completed", "completed", "refused"]
        assert all(
            r["summary"]["questions"][0]["status"] == "answered" for r in rows[:2]
        )
        refusal, error = [i for i in reply["issues"] if i["source"] == str(source)]
        assert "'Z' names no record" in refusal["message"]
        assert error["rule"] == "comparison"
        assert "different observation horizons" in error["message"]


def test_missing_record_keeps_the_other_answers_without_a_table(
    tmp_path, capsys, monkeypatch
):
    def remove_first(plan, batch, **kwargs):
        plan.publications[0].rename(tmp_path / "held.run.json")
        return compare(plan, batch, **kwargs)

    monkeypatch.setattr("netlab.study.compare", remove_first)
    with pytest.raises(SystemExit) as failure:
        main(
            [
                "run",
                str(EXAMPLES / "capacity.yaml"),
                "--output-dir",
                str(tmp_path),
                "--json",
            ]
        )
    assert failure.value.code == 2  # A validation error alone, no refusal.
    reply = json.loads(capsys.readouterr().out)
    data = reply["data"]
    assert "comparison" not in data and "summary" not in data
    assert Path(data["plan"]["path"]).is_file()
    assert [row["row"] for row in data["rows"]] == ["capacity-2", "capacity-3"]
    assert any(issue.get("row") == "capacity-1" for issue in reply["issues"])


def test_run_gives_the_same_answers_whatever_the_machine_has_free(
    tmp_path, monkeypatch, capsys
):
    source = EXAMPLES / "capacity.yaml"
    replies = []
    for processors, free, line in (
        (8, 64, "2 at a time, then up to 3 as memory allows (7 processors and 32 GiB"),
        (8, 2, "1 at a time, then up to 3 as memory allows (7 processors and 1 GiB"),
        (1, 64, "1 at a time (1 processor and 32 GiB to share)"),
    ):
        monkeypatch.setattr(machine, "available_processors", lambda n=processors: n)
        monkeypatch.setattr(machine, "available_memory", lambda n=free: n * 1024**3)
        folder = tmp_path / f"{processors}-{free}"
        main(["run", str(source), "--output-dir", str(folder), "--json"])
        out, err = capsys.readouterr()
        assert f"rows: {line}" in err
        data = json.loads(out)["data"]
        replies.append(([row["row"] for row in data["rows"]], data["comparison"]))
    assert replies[0] == replies[1] == replies[2]
    main(["run", str(source), "--output-dir", str(tmp_path / "n"), "--jobs", "2"])
    assert "at a time" not in capsys.readouterr().err


def _stated(row):
    """What a printed row has whatever the time and the place of its run."""
    return row["row"], row["status"], row["coordinates"], row["summary"]


@pytest.mark.parametrize("shared", [False, True])
def test_a_shortage_of_memory_puts_rows_back_and_changes_no_answer(
    tmp_path, monkeypatch, capsys, shared
):
    source = EXAMPLES / "capacity.yaml"
    if shared:
        source = tmp_path / "study.yaml"
        source.write_text(_generated() + "  shared_through: start\n")
    monkeypatch.setattr(machine, "available_processors", lambda: 8)
    monkeypatch.setattr(machine, "available_memory", lambda: 128 * 1024**3)
    monkeypatch.setattr(jobs_module, "_MEMORY_CHECK_SECONDS", 0)
    replies, plans = [], []
    for free in (1, -1):
        # Two looks let the second and the third row start.
        looks = iter([1, 1])
        monkeypatch.setattr(
            jobs_module, "available_memory", lambda n=free, ahead=looks: next(ahead, n)
        )
        folder = tmp_path / f"free{free}"
        main(["run", str(source), "--output-dir", str(folder), "--json"])
        out, err = capsys.readouterr()
        stopped = err.count("stopped because free memory ran out, will start again")
        data = json.loads(out)["data"]
        # Every check stops one row until one is left, which always goes on.
        assert stopped == (0 if free > 0 else len(data["rows"]) - 1)
        assert {row["status"] for row in data["rows"]} == {"completed"}
        replies.append((list(map(_stated, data["rows"])), data["comparison"]))
        plan = json.loads(next(folder.glob("*.plan.json")).read_text())
        plans.append([row["effective"] for row in plan["rows"]])
        assert not list(folder.glob("*.spool*"))
    assert replies[0] == replies[1]
    assert plans[0] == plans[1]


def test_rows_that_are_built_twice_are_still_compared_with_their_pairs(
    tmp_path, monkeypatch
):
    text = (
        (EXAMPLES / "two-nodes.yaml").read_text()
        + """
recipe: [{add: {physical: {x: {attrs.seed: $seed}}}}]
study:
  vars: {seed: [11, 12], design: {A: {}, B: {}}}
  metrics: [delivered]
  baseline: {design: A}
  shared_through: add
"""
    )
    file = study(tmp_path, text)
    built = []

    def observe(event):
        if (event.kind, event.stage) == ("finished", "build"):
            built.append(event.row)

    monkeypatch.setattr(jobs_module, "_MEMORY_CHECK_SECONDS", 0)
    monkeypatch.setattr(jobs_module, "available_memory", lambda: -(len(built) == 4))
    rows = list(file.jobs)
    batch = run_jobs(
        rows,
        processes=machine.Limits(4, 4, 8, 2**40),
        report=file.settings,
        on_event=observe,
    )
    assert len(rows) == 4 and len(built) > 4
    assert {run.status for run in batch.values()} == {"completed"}


def test_the_number_of_readers_does_not_change_the_refusal(tmp_path, capsys):
    source = EXAMPLES / "capacity.yaml"
    main(["run", str(source), "--output-dir", str(tmp_path / "a"), "--json"])
    plan = json.loads(capsys.readouterr().out)["data"]["plan"]
    first, second, third = sorted((tmp_path / "a").glob("*.run.json"))
    compared = ["compare", plan["path"], *map(str, (first, second, third))]
    compared += ["--plan-sha256", plan["sha256"], "--input", str(source)]
    folders = ["diff", str(tmp_path / "a"), str(tmp_path / "a")]
    records = ["diff", str(first), str(second)]
    first.write_text("{}")
    second.write_text("[]")
    # `diff` looks for both named records before it reads one.
    for command, present, named in (
        (compared, True, first),
        (folders, True, first),
        (records, True, first),
        (compared, False, first),
        (records, False, second),
    ):
        if not present:
            second.unlink(missing_ok=True)
        errors = set()
        for jobs in ([], ["--jobs", "1"], ["--jobs", "3"]):
            with pytest.raises(SystemExit) as refused:
                main([*command, *jobs])
            assert refused.value.code == 2
            errors.add(capsys.readouterr().err)
        (error,) = errors
        assert [one.name for one in (first, second) if one.name in error] == [
            named.name
        ]


def test_a_variant_that_is_built_again_before_its_base_is_one_pair(monkeypatch):
    checked = []

    def check(traces, pairs, boundary):
        checked.append([(base, name, traces[name]) for base, name in pairs])

    monkeypatch.setattr(study_file_module, "_check_shared_evidence", check)
    pairs = study_file_module._FilePairs(
        {"axis": "design", "baseline": "A", "shared_through": "add"}
    )
    base, variant = (
        SimpleNamespace(row=name, coordinates={"design": name}) for name in "AB"
    )
    pairs.check(variant, "first")
    pairs.check(variant, "second")
    pairs.check(base, "base")
    assert checked == [[("A", "B", "second")]]


def test_compare_reads_several_records_at_once_by_default(
    tmp_path, monkeypatch, capsys
):
    import netlab.study as study_module

    source = EXAMPLES / "capacity.yaml"
    main(["run", str(source), "--output-dir", str(tmp_path), "--json"])
    plan = json.loads(capsys.readouterr().out)["data"]["plan"]
    records = sorted(map(str, tmp_path.glob("*.run.json")))
    asked = ["compare", plan["path"], *records, "--plan-sha256", plan["sha256"]]
    asked += ["--input", str(source), "--json"]
    sizes, replies = [], []
    queue = study_module.TaskQueue

    def counted(workers, **options):
        sizes.append(workers)
        return queue(workers, **options)

    monkeypatch.setattr(study_module, "TaskQueue", counted)
    monkeypatch.setattr(machine, "available_processors", lambda: 8)
    for free, jobs in ((64, []), (4, []), (1, []), (1, ["--jobs", "2"])):
        monkeypatch.setattr(machine, "available_memory", lambda n=free: n * 1024**3)
        main([*asked, *jobs])
        replies.append(capsys.readouterr().out)
    assert sizes == [3, 2, 1, 2]
    assert len(set(replies)) == 1


def test_cli_refused_question_keeps_the_other_metrics_and_pairs(tmp_path, capsys):
    source = tmp_path / "study.yaml"
    source.write_text(
        (EXAMPLES / "capacity.yaml")
        .read_text()
        .split("questions:")[0]
        .replace("$cap", "8")
        + """questions:
  placed: {type: placement, demands: d}
  most: $q
study:
  vars:
    design:
      a: {q: {type: max_scale, resolution: 0.1, demands: d}}
      b: {q: {type: max_scale, resolution: 0.2, demands: d}}
      c: {q: {type: max_scale, resolution: 0.1}}
  metrics: [delivered, alpha_star]
  baseline: {design: a}
  claims: {gain: {metric: alpha_star, variant: c, normalization: difference}}
  family: [gain]
  significance: 0.05
"""
    )
    args = ["run", str(source), "--output-dir", str(tmp_path), "--jobs", "2"]
    with pytest.raises(SystemExit) as failure:
        main(args)
    assert failure.value.code == 1
    text = capsys.readouterr()
    assert "must state demands" in text.err
    assert "delivery without failures, Gb/s (2 of 2 pairs usable)" in text.out
    assert "scale without failures (1 of 2 pairs usable)" in text.out
    assert "none (0 of 1)" in text.out and "not established" in text.out
    args[3] = str(tmp_path / "machine")

    with pytest.raises(SystemExit) as failure:
        main([*args, "--json"])
    assert failure.value.code == 1
    reply = json.loads(capsys.readouterr().out)
    assert not reply["ok"] and "must state demands" in reply["issues"][0]["message"]
    data = reply["data"]
    saved = data["plan"]
    compared = _invoke(
        capsys,
        "compare",
        saved["path"],
        *(row["output"] for row in data["rows"]),
        "--plan-sha256",
        saved["sha256"],
        "--input",
        source,
    )
    assert compared == {**data["comparison"], "summary": data["summary"]}
    delivery, scale = data["summary"]["metrics"]
    assert delivery["pairs"] == {"usable": 2, "planned": 2}
    assert scale["pairs"] == {"usable": 1, "planned": 2}
    assert scale["common_points"] == 1
    assert [v["text"] for v in scale["variants"]] == ["0.6", "0.6", "none (0 of 1)"]
    assert scale["variants"][2]["median"] is None
    good, gap = compared["pairs"]
    assert good["metrics"]["alpha_star"]["delta"]["exact"] == "0/1"
    assert gap["metrics"]["delivered"]["usable"]
    assert gap["metrics"]["alpha_star"]["delta"] is None
    assert compared["claims"]["gain"]["conclusion"] == "not established"


@pytest.mark.parametrize(
    ("refused", "counts", "usable", "medians"),
    [
        ([6], [3, 2], [True, True, False], ["300", "300"]),
        ([1, 4], [2, 2], [False, False, True], ["900", "990"]),
        ([1, 3, 6], [1, 2], [False, False, False], ["none", "none"]),
        ([1, 2, 3, 4, 5, 6], [], [], []),
    ],
)
def test_cli_counts_matched_pairs_not_available_rows(
    tmp_path, capsys, monkeypatch, refused, counts, usable, medians
):
    source = tmp_path / "rows.yaml"
    source.write_text(
        (EXAMPLES / "capacity.yaml")
        .read_text()
        .split("study:")[0]
        .replace("rate: 12", "rate: $rate")
        + """study:
  vars: {rate: [100, 500, 990], cap: [900, 1000]}
  metrics: [delivered]
  baseline: {cap: 900}
  claims: {gain: {metric: delivered, variant: 1000, normalization: difference}}
  family: [gain]
  significance: 0.05
"""
    )
    names = [f"rows-{i}" for i in refused]

    def refuse(rows, **kwargs):
        return run_jobs(
            [replace(job, workers=0) if job.row in names else job for job in rows],
            **kwargs,
        )

    monkeypatch.setattr("netlab.jobs.run_jobs", refuse)
    with pytest.raises(SystemExit) as failure:
        main(["run", str(source), "--output-dir", str(tmp_path), "--json"])
    assert failure.value.code == 1
    response = json.loads(capsys.readouterr().out)
    assert not response["ok"]
    data = response["data"]
    assert len(data["rows"]) == 6
    assert [row["row"] for row in data["rows"] if row["status"] == "refused"] == names
    if not counts:
        assert "comparison" not in data and "summary" not in data
        return
    (delivery,) = data["summary"]["metrics"]
    assert [v["count"] for v in delivery["variants"]] == counts
    assert [v["text"] for v in delivery["variants"]] == medians
    assert delivery["pairs"] == {"usable": sum(usable), "planned": 3}
    assert delivery["common_points"] == sum(usable)
    text = summary_text(data["summary"])
    assert f"{sum(usable)} of 3 pairs: not established" in text
    assert data["comparison"]["claims"]["gain"]["conclusion"] == "not established"
    assert [
        p["metrics"]["delivered"]["usable"] for p in data["comparison"]["pairs"]
    ] == usable
    if refused == [6]:
        assert "2 common points, 1 excluded" in text
        assert text.count("100 to 500 (2 of 3)") == 2


def _refusal(capsys, command, source, *args):
    with pytest.raises(SystemExit) as exc:
        main([command, str(source), *map(str, args), "--json"])
    assert exc.value.code == 2
    return json.loads(capsys.readouterr().out)["issues"][0]


@pytest.mark.parametrize("command", ["check", "run", "build"])
def test_unused_axis_before_build(tmp_path, capsys, command):
    source = tmp_path / "input.yaml"
    source.write_text("""vars: {cap: 5, extra: 7}
recipe: [{add: {physical: {a: {attrs.num: $cap}}}}]
study:
  vars: {cpa: [1, 2]}
""")
    args = [] if command == "check" else ["--output-dir", tmp_path]
    issue = _refusal(capsys, command, source, *args)
    assert "$cpa" in issue["message"]
    assert issue["places"][0]["key_path"] == ["study", "vars", "cpa"]
    assert not list(tmp_path.glob("*.run.json"))


def test_unused_variant_assignment(tmp_path):
    text = """vars: {k: 1, extra: 7}
network: {nodes: {a: {}, b: {count: 2}}, links: {l: {ends: [a, 'b[1]'], capacity: $cap}}}
study:
  vars:
    design:
      A: {cap: 7}
      B: {cap: 8, k: 2}
"""
    with pytest.raises(Refused, match=r"\$k") as caught:
        list(study(tmp_path, text).jobs)
    assert "design=B" in str(caught.value)
    assert caught.value.refusals[0].places[0].key_path == (
        "study",
        "vars",
        "design",
        "B",
        "k",
    )
    assert len(list(study(tmp_path, text.replace("b[1]", "b[$k]")).jobs)) == 2


def test_unused_escaped_step_variable(tmp_path):
    with pytest.raises(Refused, match=r"\$seed"):
        list(
            study(
                tmp_path,
                """recipe: [{sample: {$seed: ['$$seed', 'file-$seed']}}]
study: {vars: {seed: [1, 2]}}
""",
                steps={"sample": Step(lambda model, **kwargs: model)},
            ).jobs
        )


def test_repeated_numeric_coordinate(tmp_path):
    with pytest.raises(Refused, match="Repeated coordinate") as exc:
        list(study(tmp_path, "study: {vars: {cap: [8, 8.0]}}").jobs)
    assert len(exc.value.refusals[0].places) == 2


@pytest.mark.parametrize(
    "field", ["metrics: [delivered], bw_levels: [0.9]", "bw_levels: []"]
)
def test_unused_levels(tmp_path, field):
    with pytest.raises(Refused) as exc:
        list(study(tmp_path, "study: {" + field + "}").jobs)
    assert exc.value.refusals[0].places[0].key_path == ("study", "bw_levels")


def test_add_rule_points_to_original_field(tmp_path):
    file = study(
        tmp_path,
        """units: {rate: Gb/s}
network:
  nodes: {A: {}, B: {}}
  links: {ab: {ends: [A, B], capacity: 10}}
recipe:
  - add:
      rules:
        - {links: ab, set: {capacity: 7}}
""",
    )
    with pytest.raises(InputError) as caught:
        file.preview(next(file.jobs))
    assert [p["line"] for p in caught.value.issues[0]["places"]] == [4, 8]


def test_rule_conflict_with_previous_add(tmp_path):
    file = study(
        tmp_path,
        """network: {nodes: {A: {}, B: {}}}
recipe:
  - add:
      network:
        links: {ab: {ends: [A, B], capacity: 10}}
  - add:
      rules:
        - {links: ab, set: {capacity: 7}}
""",
    )
    with pytest.raises(InputError) as caught:
        file.preview(next(file.jobs))
    assert [p["line"] for p in caught.value.issues[0]["places"]] == [5, 8]


def test_external_vars_message(tmp_path):
    part = tmp_path / "part.yaml"
    part.write_text("network: {links: {ab: {ends: [A, B], capacity: $cap}}}")
    text = """vars: {cap: 5}
network: {nodes: {A: {}, B: {}}}
recipe: [{add: {file: part.yaml}}]
"""
    file = study(tmp_path, text)
    with pytest.raises(InputError, match="own `vars`") as caught:
        file.preview(next(file.jobs))
    assert caught.value.issues[0]["places"][0]["source"] == str(part)
    with pytest.raises(Refused, match="own `vars`"):
        list(study(tmp_path, text + "study: {vars: {cap: [1, 2]}}").jobs)


def _generated(varied_start=False):
    start, settings = (EXAMPLES / "capacity.yaml").read_text().split("study:")
    links = "  links: {ab: {ends: [A, B], capacity: $cap}}"
    if varied_start:
        step = "physical: {x: {}}"
    else:
        start = start.replace(links, "")
        step = "network: {" + links + "}"
    return start + "recipe: [{add: {" + step + "}}]\nstudy:" + settings


def test_only_start_shared(tmp_path, capsys):
    source = tmp_path / "pairs.yaml"
    source.write_text(_generated())
    assert "shared_through: start" in _refusal(capsys, "check", source)["message"]
    source.write_text(_generated() + "  shared_through: start\n")
    data = _invoke(capsys, "run", source, "--output-dir", tmp_path, "--jobs", 2)
    plan = read_plan(
        data["plan"]["path"], inputs=[source], expected_sha256=data["plan"]["sha256"]
    )
    assert plan.report["shared_through"] is None
    results = compare(plan, {row.row: read_run(row.output) for row in plan.rows})
    assert [v["delivered"]["value"]["amount"] for v in results["rows"].values()] == [
        8,
        10,
        12,
    ]


@pytest.mark.parametrize("varied_start", [False, True])
def test_shared_boundary_at_second_build(tmp_path, capsys, varied_start):
    source = tmp_path / "pairs.yaml"
    source.write_text(_generated(varied_start) + "  shared_through: add\n")
    for cmd in ("check", "run", "build"):
        args = (
            ["--deadline", 15]
            if cmd == "check"
            else ["--jobs", 1, "--output-dir", tmp_path / cmd]
        )
        with pytest.raises(SystemExit) as exc:
            main([cmd, str(source), *map(str, args), "--json"])
        assert exc.value.code == 2
        reply = json.loads(capsys.readouterr().out)
        issue = reply["issues"][0]
        assert issue["places"][0]["key_path"] == ["study", "shared_through"]
        for label in ("pairs-1", "pairs-2", "start" if varied_start else "add"):
            assert label in issue["message"]
        if cmd != "check":
            assert [r["row"] for r in reply["data"]["rows"]] == ["pairs-1"]
            assert read_run(tmp_path / cmd / "pairs-1.run.json").status == "completed"
            assert [p.name for p in (tmp_path / cmd).glob("*.run.json")] == [
                "pairs-1.run.json"
            ]
            plan = read_plan(tmp_path / cmd / "pairs.plan.json")
            assert list(plan.receipts) == ["pairs-1"]


def test_without_metrics_a_boundary_waits_for_the_comparison(tmp_path, capsys):
    source = tmp_path / "pairs.yaml"
    text = _generated() + "  shared_through: add\n"
    source.write_text(text.replace("  metrics: [delivered]\n", ""))
    _invoke(capsys, "check", source, "--deadline", 15)
    data = _invoke(capsys, "run", source, "--output-dir", tmp_path / "out")
    plan = read_plan(
        data["plan"]["path"], inputs=[source], expected_sha256=data["plan"]["sha256"]
    )
    assert plan.report["shared_through"] == "add"
    report = {**plan.report, "metrics": ["delivered"], "placement": "placed"}
    records = {row.row: read_run(row.output) for row in plan.rows}
    with pytest.raises(ValueError, match="'add'"):
        compare(plan, records, report=report)


@pytest.mark.parametrize("baseline", ["A", "C"])
def test_late_mismatch_stops_at_first_ready_pair(tmp_path, baseline):
    text = (
        _generated()
        .replace(
            "cap: [8, 10, 16]",
            "design: {A: {cap: 8}, B: {cap: 8}, C: {cap: 10}, D: {cap: 12}}",
        )
        .replace("baseline: {cap: 8}", f"baseline: {{design: {baseline}}}")
    )
    file = study(tmp_path, text + "  shared_through: add\n")
    jobs = list(file.jobs)
    events = []
    with pytest.raises(Refused, match="input-.*input-.*'add'") as caught:
        run_jobs(jobs, processes=1, on_event=events.append)
    assert caught.value.refusals[0].places[0].key_path == ("study", "shared_through")
    assert [e.row for e in events if e.kind == "finished" and e.stage == "build"] == [
        "input-1",
        "input-2",
        "input-3",
    ]
    assert [e.row for e in events if e.kind == "published"] == ["input-1", "input-2"]
    assert not any(e.stage == "solve" and e.row == "input-3" for e in events)
    for job in jobs[:2]:
        assert read_run(job.output).status == "completed"
    assert not any(job.output.exists() for job in jobs[2:])


def _await_first_row(model, *, cap, first):
    from time import monotonic, sleep

    if cap == 10:
        deadline = monotonic() + 20
        while not Path(first).exists():
            if monotonic() >= deadline:
                raise ValueError("the first solve was blocked by the second build")
            sleep(0.01)
    return model


def test_solve_overlaps_another_build(tmp_path):
    from netlab_topogen import add

    first = tmp_path / "input-1.run.json"
    text = _generated().replace(
        "}]\nstudy:",
        "}, {observe: {cap: $cap, first: '" + str(first) + "'}}]\nstudy:",
    )
    file = study(
        tmp_path,
        text + "  shared_through: start\n",
        steps={"add": add, "observe": Step(_await_first_row)},
    )
    events = []
    batch = run_jobs(file.jobs, steps=file.steps, processes=2, on_event=events.append)
    assert all(batch[j.row].status == "completed" for j in file.jobs)
    order = [(e.row, e.kind, e.stage) for e in events]
    assert order.index(("input-1", "published", None)) < order.index(
        ("input-3", "finished", "build")
    )


@pytest.mark.timeout(120)
def test_same_model_groups_and_summary(tmp_path, capsys):
    from netlab.views import summary_text

    source = tmp_path / "pairs.yaml"
    text = (
        (EXAMPLES / "capacity.yaml")
        .read_text()
        .replace(
            "cap: [8, 10, 16]",
            "design: {A: {cap: 8}, B: {cap: 16}, C: {cap: 8}, D: {cap: 17}}",
        )
        .replace("baseline: {cap: 8}", "baseline: {design: A}")
    )
    source.write_text(text)
    result = _invoke(capsys, "run", source, "--output-dir", tmp_path)
    # B and D deliver the same amount, but their models are different.
    groups = [["pairs-1", "pairs-3"]]
    assert _invoke(capsys, "check", source)["same_model_rows"] == groups
    assert (
        result["comparison"]["same_model_rows"]
        == result["summary"]["same_model_rows"]
        == groups
    )
    assert "Same model: pairs-1, pairs-3" in summary_text(result["summary"])
    plan = read_plan(
        result["plan"]["path"],
        inputs=[source],
        expected_sha256=result["plan"]["sha256"],
    )
    assert (
        compare(plan, {row.row: read_run(row.output) for row in plan.rows})[
            "same_model_rows"
        ]
        == groups
    )
    source.write_text(text.split("  metrics:")[0])
    assert (
        _invoke(capsys, "run", source, "--output-dir", tmp_path / "second")[
            "same_model_rows"
        ]
        == groups
    )


def test_axis_typo_before_start_validation(tmp_path):
    text = (EXAMPLES / "capacity.yaml").read_text().replace("cap:", "cpa:")
    with pytest.raises(Refused, match=r"\$cpa") as caught:
        next(study(tmp_path, text).jobs)
    assert caught.value.refusals[0].places[0].key_path == ("study", "vars", "cpa")


def test_first_difference_before_named_step(tmp_path):
    from netlab_topogen import add

    text = _generated().replace(
        "}]\nstudy:", "}, {finish: {physical: {x: {}}}}]\nstudy:"
    )
    file = study(
        tmp_path, text + "  shared_through: finish\n", steps={"add": add, "finish": add}
    )
    with pytest.raises(Refused, match="through 'finish'.*step 1.*'add'"):
        run_jobs(file.jobs, steps=file.steps)
    assert [p.name for p in tmp_path.glob("*.run.json")] == ["input-1.run.json"]


@pytest.mark.parametrize(
    ("recipe", "boundary", "message"),
    [
        ("[{add: {}}]", "sizing", r"shared_through.*'sizing'.*no step"),
        ("[{add: {}}, {add: {}}]", "{step: add}", r"shared_through.*'add'.*2 steps"),
    ],
)
def test_shared_through_names_missing_or_duplicate_step(
    tmp_path, recipe, boundary, message
):
    with pytest.raises(Refused, match=message) as caught:
        study(tmp_path, f"recipe: {recipe}\nstudy: {{shared_through: {boundary}}}\n")
    assert caught.value.refusals[0].places[0].key_path == ("study", "shared_through")


def test_literal_step_named_start(tmp_path):
    from netlab_topogen import add

    text = _generated().replace("add:", "start:")
    steps = {"start": add}
    for boundary, expected in (("start", None), ("{step: start}", "start")):
        file = study(tmp_path, text + f"  shared_through: {boundary}\n", steps=steps)
        assert file.settings["shared_through"] == expected


@pytest.mark.parametrize("external", [False, True])
@pytest.mark.parametrize(
    "forwarding",
    [
        """
      routing: shortest_paths
      admission: none
      allocation: weighted
      edge_weights: w
      weights: {w: {entries: [{router: S, link: sa, value: 3}, {router: S, link: sb, value: 0}]}}
""",
        """
      routing: open_r
      admission: none
""",
    ],
    ids=["weights", "open_r"],
)
def test_added_domain_equals_the_written_one(tmp_path, forwarding, external):
    start = """units: {time: ms, resolution: 1}
network:
  nodes: {S: {}, A: {}, B: {}, T: {}}
  links:
    sa: {ends: [S, A], capacity: 10, metric: 1, delay: 1}
    sb: {ends: [S, B], capacity: 10, metric: 1, delay: 1}
    at: {ends: [A, T], capacity: 10, metric: 1, delay: 1}
    bt: {ends: [B, T], capacity: 10, metric: 1, delay: 1}
"""
    late = f"""domains:
  net:
    nodes: '**'
    forwarding: {forwarding}
    meshes:
      gold: {{demands: gold, count: 2, routing: centralized_te, admission: none}}
demands:
  gold: {{source: S, destination: T, rate: 6}}
  rest: {{source: S, destination: T, rate: 8}}
questions:
  gold: {{type: placement, demands: gold}}
  rest: {{type: placement, demands: rest}}
"""
    if external:
        (tmp_path / "late.yaml").write_text(late)
        step = "  - add: {file: late.yaml}\n"
    else:
        step = "  - add:\n" + textwrap.indent(late, "      ")
    file = study(tmp_path, start + "recipe:\n" + step)
    (job,) = file.jobs
    added = file.preview(job)
    written = build_model(read_document((start + late).encode(), name="written.yaml"))
    assert view_digest(added) == view_digest(written)
    results = [run(model, workers=1) for model in (added, written)]
    for name in ("gold", "rest"):
        first, second = (result[name].answer.studies[0] for result in results)
        assert first.leaf_value("delivered", 0) == second.leaf_value("delivered", 0)


def test_a_study_file_selects_a_campaign(tmp_path):
    text = (EXAMPLES / "repair.yaml").read_text()
    file = study(tmp_path, text + "\nstudy: {metrics: [campaigns], campaign: sw}")
    report = file.report_for(file.preview(next(file.jobs)))
    assert (report["loss_over_time"], report["campaign"]) == ("timed", "sw")
    with pytest.raises(Refused) as exc:
        study(tmp_path, text + "\nstudy: {metrics: [time_metrics], campaign: sw}")
    refusal = exc.value.refusals[0]
    assert refusal.places[0].key_path == ("study", "campaign")
    assert "requires the campaigns metric" in str(exc.value)
