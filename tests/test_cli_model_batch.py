"""Published CLI rows, with small model and TopoGen inputs."""

import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from errno import ENOENT
from pathlib import Path

import pytest
import yaml
from netlab_model import read_model

import netlab
from netlab import ModelJob, StaticSelection, read_run, run_jobs
from netlab.cli import main
from netlab.jobs import _run_job
from netlab.pipeline import _build_document
from tests.record_samples import answer_of, units, viewed_cases_of

ROOT = Path(__file__).resolve().parents[1]
DIAMOND = ROOT / "tests" / "data" / "models" / "placement_diamond.yaml"
GEOGRAPHY = "physical: {A: {attrs.kind: metro}}\n"
RECIPE = DIAMOND.read_text() + "recipe:\n  - geography: {file: metro.map}\n"
INLINE_RECIPE = "recipe:\n  - geography: {file: metro.map}\n"


def _cli(cwd, *args):
    return subprocess.run(
        [sys.executable, "-m", "netlab.cli", *map(str, args)],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=60,
    )


def _read(path):
    record = json.loads(path.read_text())
    assert record["schema"] == "netlab-run/10"
    return record


def _healthy(record):
    assert record["status"] == "completed", record["issues"]
    (case,) = viewed_cases_of(record, "healthy")
    # One surviving A-D path can carry the full 10-unit offer.
    assert units(case) == [10]


def test_cli_publishes_and_reads_an_absolute_question_selector(tmp_path):
    model = yaml.safe_load(DIAMOND.read_text())
    model["questions"] = {"send": model["questions"]["healthy"]}
    source = tmp_path / "diamond.yaml"
    source.write_text(yaml.safe_dump(model))
    assert (
        _cli(
            tmp_path, "run", source, "--question", "/send", "--output-dir", "out"
        ).returncode
        == 0
    )
    path = tmp_path / "out/diamond.run.json"
    wire = _read(path)
    assert wire["settings"]["names"] == ["/send"]
    assert wire["requested_questions"] == ["send"]
    result = read_run(path)
    assert list(result) == ["send"]
    (healthy,) = result["/send"].cases
    assert healthy.delivered["d"].amount == 10


@pytest.mark.parametrize("machine", [False, True])
def test_run_reports_fatal_build_mismatch(tmp_path, monkeypatch, capsys, machine):
    from netlab_model import BuildMismatch

    import netlab.jobs as jobs

    message = "model build mismatch in compact JSON"

    def mismatch(*args, **kwargs):
        raise BuildMismatch(message)

    monkeypatch.setattr(jobs, "run_jobs", mismatch)
    out = tmp_path / "out"
    args = ["run", str(DIAMOND), "--output-dir", str(out)]
    if machine:
        args.append("--json")
    with pytest.raises(SystemExit) as failure:
        main(args)
    assert failure.value.code == 1
    output = capsys.readouterr()
    assert message in output.err and "Traceback" not in output.err
    assert not list(out.glob("*.run.json"))
    if machine:
        reply = json.loads(output.out)
        assert reply["command"] == "run" and not reply["ok"]
        assert reply["issues"][0]["rule"] == "execution"
        assert reply["issues"][0]["message"] == message
    else:
        assert not output.out


def test_cli_reports_a_publication_error_and_keeps_previous_bytes(
    tmp_path, monkeypatch, capsys
):
    import netlab.jobs as jobs

    out = tmp_path / "out"
    arguments = ["run", str(DIAMOND), "--question", "healthy", "--output-dir", str(out)]
    main(arguments)
    path = out / "placement_diamond.run.json"
    previous = path.read_bytes()
    assert read_run(path)["healthy"].cases[0].delivered["d"].amount == 10
    capsys.readouterr()
    publish = jobs._publish

    def another_row(job, worker, **kwargs):
        worker.record["row"] = "another"
        return publish(job, worker, **kwargs)

    next_output = tmp_path / "next"
    arguments[-1] = str(next_output)
    monkeypatch.setattr(jobs, "_publish", another_row)
    with pytest.raises(SystemExit) as failure:
        main(arguments)
    assert failure.value.code == 1
    assert "does not match its row and coordinates" in capsys.readouterr().err
    assert not (next_output / path.name).exists()
    assert path.read_bytes() == previous


def test_machine_publication_failure_reports_only_committed_rows(
    tmp_path, monkeypatch, capsys
):
    import netlab.jobs as jobs

    sources = tmp_path / "sources"
    sources.mkdir()
    out = tmp_path / "out"
    out.mkdir()
    for row in ("a-good", "b-fails"):
        (sources / f"{row}.yaml").write_bytes(DIAMOND.read_bytes())
    old = out / "b-fails.run.json"

    publish = jobs._publish

    def fail_second(job, worker, **kwargs):
        if job.row == "b-fails":
            old.write_bytes(b"previous output")
            raise OSError("injected replacement failure")
        return publish(job, worker, **kwargs)

    monkeypatch.setattr(jobs, "_publish", fail_second)
    with pytest.raises(SystemExit) as failure:
        main(["run", str(sources), "--output-dir", str(out), "--jobs", "1", "--json"])
    assert failure.value.code == 1
    captured = capsys.readouterr()
    body = json.loads(captured.out)
    assert body["ok"] is False
    assert body["data"]["rows"] == [
        {"row": "a-good", "status": "completed", "output": str(out / "a-good.run.json")}
    ]
    assert "injected replacement failure" in captured.err
    _healthy(_read(out / "a-good.run.json"))
    assert old.read_bytes() == b"previous output"


@pytest.mark.parametrize(
    ("change", "exit_code"),
    [
        ("bytes", 1),
        ("symlink", 1),
        ("output-hardlink", 1),
        ("output-recreated", 1),
        ("output-early-hardlink", 2),
        ("missing-grant", 2),
    ],
)
def test_machine_build_keeps_partial_publication_after_refusal(
    tmp_path, monkeypatch, capsys, change, exit_code
):
    import netlab.jobs as jobs

    recipes = tmp_path / "recipes"
    recipes.mkdir()
    out = tmp_path / "out"
    out.mkdir()
    source = tmp_path / "start.yaml"
    source.write_bytes(DIAMOND.read_bytes())
    for row in ("a", "b"):
        (recipes / f"{row}.map").write_text(GEOGRAPHY)
        (recipes / f"{row}.yaml").write_text(
            source.read_text() + f"recipe:\n  - geography: {{file: {row}.map}}\n"
        )
    dependency = recipes / "b.map"
    old = out / "b.run.json"
    previous = b"previous output"
    if not change.startswith("output-"):
        old = tmp_path / "previous.run.json"
    if change not in {"output-hardlink", "output-recreated"}:
        old.write_bytes(previous)
    backup = tmp_path / "backup.run.json"
    if change == "output-early-hardlink":
        os.link(old, backup)
    events = []
    run_batch = jobs.run_jobs

    def observe_batch(*args, on_event, **kwargs):
        def observe(event):
            on_event(event)
            events.append(event)
            if (event.row, event.kind, event.stage) == ("b", "finished", "solve"):
                assert event.status == "completed"
                if change in {"output-hardlink", "output-recreated"}:
                    old.write_bytes(previous)
                if change == "symlink":
                    moved = dependency.rename(recipes / "moved.map")
                    dependency.symlink_to(moved.name)
                elif change == "bytes":
                    dependency.write_text(GEOGRAPHY + "# changed after solve\n")
                elif change == "output-hardlink":
                    os.link(old, backup)
                elif change == "output-recreated":
                    old.rename(backup)
                    old.write_bytes(backup.read_bytes())

        return run_batch(*args, on_event=observe, **kwargs)

    monkeypatch.setattr(jobs, "run_jobs", observe_batch)
    argv = [
        "build",
        str(recipes),
        "--output-dir",
        str(out),
        "--json",
        "--jobs",
        "1",
        "--input",
        str(source),
        "--input",
        str(recipes / "a.map"),
    ]
    if change != "missing-grant":
        argv.extend(("--input", str(dependency)))
    with pytest.raises(SystemExit) as failure:
        main(argv)
    captured = capsys.readouterr()
    body = json.loads(captured.out)
    assert (body["schema"], body["command"], body["ok"]) == (
        "netlab-cli/1",
        "build",
        False,
    )
    (issue,) = body["issues"]
    affected = old.name if change.startswith("output-") else str(dependency)
    assert affected in issue["message"]
    assert affected in captured.err
    assert old.read_bytes() == previous
    if change.startswith("output-"):
        assert backup.read_bytes() == previous
        assert old.samefile(backup) == (change != "output-recreated")
    assert not list(out.glob(".netlab-*"))

    committed = out / "a.run.json"
    assert failure.value.code == exit_code
    if exit_code == 2:
        assert (
            issue["rule"]
            == ("input-access" if change == "missing-grant" else "validation")
            and body["data"] is None
        )
        assert not events and not committed.exists()
    else:
        assert issue["rule"] == "publication"
        assert body["data"]["rows"] == [
            {"row": "a", "status": "completed", "output": str(committed)}
        ]
        assert [(e.row, e.status) for e in events if e.kind == "published"] == [
            ("a", "completed")
        ]
        assert read_run(committed)["healthy"].cases[0].delivered["d"].amount == 10


def _recipes(root):
    (root / "models").mkdir()
    (root / "models/good.yaml").write_bytes(DIAMOND.read_bytes())
    folder = root / "recipes"
    folder.mkdir()
    (folder / "metro.map").write_text(GEOGRAPHY)
    (folder / "metro.yaml").write_text(RECIPE)
    return folder


def _inline_model(text):
    return text.rstrip() + "\n" + INLINE_RECIPE


def _check_geography(record, *, steps=1):
    assert record["status"] == record["build"]["status"] == "completed"
    digest = "sha256:" + hashlib.sha256(GEOGRAPHY.encode()).hexdigest()
    assert [(s["name"], s["input_digests"]) for s in record["build"]["steps"]] == [
        ("geography", {"file": digest})
    ] * steps
    written = yaml.safe_load(record["provenance"]["model"]["document"])
    assert written["physical"]["A"]["attrs"]["kind"] == "metro"


def _shell(cwd, script):
    env = {
        **os.environ,
        "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}",
    }
    return subprocess.run(
        ["bash", "-eu"],
        cwd=cwd,
        env=env,
        input=script,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_readme_duct_cut_quickstart(tmp_path):
    examples = (ROOT / "README.md").read_text(encoding="utf-8")
    _, model, variants = re.findall(r"```bash\n(.*?)```", examples, re.DOTALL)
    cli_output, python_output = re.findall(r"```text\n(.*?)```", examples, re.DOTALL)
    result = _shell(tmp_path, model + variants)
    assert result.returncode == 0, result.stderr
    assert result.stdout == cli_output

    shared = read_model(tmp_path / "plans/shared.yaml")
    question = netlab.run(
        shared, names=("duct-cut",), outputs=StaticSelection(loads=True)
    )["duct-cut"]
    assert question.status == "answered"
    (study,) = question.answer.studies
    healthy_loads = study.load_rows(0, range(len(shared.links)))
    assert {load.link: load.value for load in healthy_loads if load.from_ == "DC1"} == {
        "a": 40,
        "b": 40,
    }

    # One 100 Gb/s path can carry all 80 Gb/s. A cut to the shared duct
    # removes both paths even at 200 Gb/s, while the bypass leaves b up.
    for design, capacity, duct_links, duct_delivery in (
        ("shared", 100, [{"link": "a"}, {"link": "b"}], 0),
        ("upgraded", 200, [{"link": "a"}, {"link": "b"}], 0),
        ("rerouted", 100, [{"link": "a"}], 80),
    ):
        record = _read(tmp_path / f"records/{design}.run.json")
        assert record["status"] == "completed", record["issues"]
        model_document = yaml.safe_load(record["provenance"]["model"]["document"])
        links = model_document["network"]["links"]
        assert {
            name: link["capacity"] for name, link in links.items()
        } == dict.fromkeys(("a", "b", "c", "d"), capacity)
        for question, down, delivered in (
            ("single-link", [{"link": "a"}], 80),
            ("duct-cut", duct_links, duct_delivery),
        ):
            answer = answer_of(record, question)
            assert (answer["q"], answer["rate_unit"]) == (1, "Gb/s")
            healthy, failed = viewed_cases_of(record, question)
            assert (healthy["index"], failed["index"]) == (0, 1)
            assert healthy["down"]["links"] == []
            assert failed["down"]["links"] == down
            assert units(healthy) == [80]
            assert units(failed) == [delivered]
            loaded = read_model(tmp_path / f"plans/{design}.yaml")
            live = netlab.run(loaded, names=question)[question]
            saved = read_run(tmp_path / f"records/{design}.run.json")[question]
            assert tuple(case.delivered["sync"] for case in live.cases) == tuple(
                case.delivered["sync"] for case in saved.cases
            )

    (code,) = re.findall(r"```python\n(.*?)```", examples, re.DOTALL)
    (tmp_path / "delivery.py").write_text(code, encoding="utf-8")
    result = _shell(tmp_path, "python delivery.py")
    assert result.returncode == 0, result.stderr
    assert result.stdout == python_output


@pytest.fixture(scope="module")
def cli_guide_examples():
    examples = (ROOT / "docs/cli.md").read_text(encoding="utf-8")
    run = re.findall(r"```bash\n(.*?)```", examples, re.DOTALL)[0]
    # These examples are followed by the lines they print.
    shown = re.findall(r"```bash\n([^`]*)```\n\n```text\n(.*?)```", examples, re.DOTALL)
    assert len(shown) == 5
    return [(run, None), *shown]


@pytest.mark.parametrize(
    "example", range(6), ids=["batch", "failover", "timed", "study", "table", "case"]
)
def test_cli_guide_run_examples(tmp_path, cli_guide_examples, example):
    shutil.copytree(DIAMOND.parent, tmp_path / "tests/data/models")
    shutil.copytree(ROOT / "docs/examples", tmp_path / "docs/examples")
    script, output = cli_guide_examples[example]
    result = _shell(tmp_path, script)
    if output is not None:
        assert result.returncode == 0, result.stderr
        assert result.stdout == output
        return

    assert result.returncode == 1, result.stderr
    assert "bad: link 'ab' capacity must be a nonnegative number" in result.stderr
    out = tmp_path / "build/cli/records"
    healthy = _read(out / "good.run.json")
    _healthy(healthy)
    assert healthy["settings"]["names"] == ["/healthy"]
    bad = _read(out / "bad.run.json")
    assert bad["status"] == "refused" and bad["issues"][0]["rule"] == "range"


def test_cli_guide_build_example_runs_on_its_own(tmp_path):
    examples = (ROOT / "docs/cli.md").read_text(encoding="utf-8")
    guide = examples.split("## Build and run generated models\n", 1)[1]
    build = re.findall(r"```bash\n(.*?)```", guide, re.DOTALL)[0]
    fixture = tmp_path / DIAMOND.relative_to(ROOT)
    fixture.parent.mkdir(parents=True)
    shutil.copyfile(DIAMOND, fixture)
    result = _shell(tmp_path, build)
    assert result.returncode == 0, result.stderr
    metro = _read(tmp_path / "build/cli/records/metro.run.json")
    _check_geography(metro)
    _healthy(metro)
    (code,) = re.findall(r"```python\n(.*?)```", examples, re.DOTALL)
    (tmp_path / "built.py").write_text(code)
    result = _shell(tmp_path, "python built.py")
    assert result.returncode == 0, result.stderr
    assert result.stdout == "10 Gb/s\n"


@pytest.mark.parametrize("command", ["run", "build"])
def test_delay_bound_and_other_answers_are_published(tmp_path, command):
    source = tmp_path / "model.yaml"
    source.write_text(
        DIAMOND.read_text()
        .replace("capacity: 11", "capacity: 11, delay: 1")
        .replace(
            "questions:\n",
            "questions:\n  delay: {type: placement, demands: d, max_delay: 2}\n",
        )
    )
    if command == "build":
        (tmp_path / "metro.map").write_text(GEOGRAPHY)
        source.write_text(
            source.read_text() + "recipe:\n  - geography: {file: metro.map}\n"
        )
    result = _cli(tmp_path, command, source, "--output-dir", "out")
    assert result.returncode == 0, result.stderr
    assert (
        "  delay    held · 10 of 10 Gb/s within 2 s · healthy 10 Gb/s"
        in result.stdout.splitlines()
    )
    record = _read(tmp_path / "out" / "model.run.json")
    _healthy(record)
    (delayed,) = (q for q in record["questions"] if q["name"] == "delay")
    assert delayed["status"] == "answered" and not delayed["issues"]
    assert answer_of(record, delayed["name"])["verdict"] == "held"


def test_directory_models_keep_good_and_refused_rows_and_allow_outputs_inside(tmp_path):
    models = tmp_path / "model inputs"
    models.mkdir()
    (models / "good.json").write_text(json.dumps(yaml.safe_load(DIAMOND.read_text())))
    invalid = models / "bad.yaml"
    invalid.write_text(DIAMOND.read_text().replace("capacity: 11", "capacity: -1", 1))
    (models / "ignored.plan.json").write_text("{}")
    (models / "nested").mkdir()
    (models / "nested" / "ignored.yml").write_text("invalid YAML [")
    args = (
        "run",
        models.name,
        "--question",
        "healthy",
        "--jobs",
        "2",
        "--deadline",
        "15",
        "--output-dir",
        models.name,
    )

    run = _cli(tmp_path, *args)
    assert run.returncode == 1, run.stderr
    bad_name, refusal, *rest = run.stdout.splitlines()
    assert bad_name == "bad"
    assert refusal.startswith("  refused: link 'ab' capacity must be")
    assert rest == [
        "  model inputs/bad.run.json",
        "good",
        "  healthy  healthy 10 Gb/s",
        "  model inputs/good.run.json",
    ]
    assert "bad: link 'ab' capacity must be a nonnegative number" in run.stderr
    bad = _read(models / "bad.run.json")
    assert bad["status"] == "refused" and bad["questions"] == []
    (issue,) = bad["issues"]
    assert issue["rule"] == "range"
    assert issue["places"][0]["source"] == "model inputs/bad.yaml"
    assert issue["places"][0]["key_path"] == ["network", "links", "ab", "capacity"]
    good = _read(models / "good.run.json")
    assert good["settings"]["timeout"] == 15
    assert [q["name"] for q in good["questions"]] == ["healthy"]
    _healthy(good)

    invalid.write_bytes(DIAMOND.read_bytes())
    assert _cli(tmp_path, *args).returncode == 2
    assert _read(models / "bad.run.json") == bad
    rerun = _cli(tmp_path, *args[:-2])
    assert rerun.returncode == 0, rerun.stderr
    assert rerun.stdout.count("  healthy  healthy 10 Gb/s\n") == 2
    _healthy(_read(tmp_path / "results/model inputs-1/bad.run.json"))
    assert sorted(p.name for p in models.glob("*.run.json")) == [
        "bad.run.json",
        "good.run.json",
    ]


def test_recipe_file_and_directory_publish_effective_models_and_failures(tmp_path):
    folder = _recipes(tmp_path)
    single = _cli(
        tmp_path,
        "build",
        "recipes/metro.yaml",
        "--output-dir",
        "records/build-one",
        "--deadline",
        "15",
    )
    assert single.returncode == 0, single.stderr
    title, *_, path = single.stdout.splitlines()
    assert (title, path) == ("metro", "  records/build-one/metro.run.json")
    out = tmp_path / "records/build-one"
    assert sorted(p.name for p in out.iterdir()) == ["metro.run.json"]
    record = _read(out / "metro.run.json")
    _check_geography(record)
    _healthy(record)
    assert {q["name"] for q in record["questions"]} == {"cut", "healthy", "stale"}
    assert record["build"]["timeout"] == record["settings"]["timeout"] == 15

    (folder / "missing.yml").write_text(RECIPE.replace("metro.map", "missing.yaml"))
    (folder / "broken.yml").write_text("recipe: [\n")
    (folder / "shape.yml").write_text("recipe: []\n")
    run = _cli(
        tmp_path,
        "build",
        "recipes",
        "--jobs",
        "2",
        "--deadline",
        "15",
        "--output-dir",
        "records/build",
    )
    assert run.returncode == 1, run.stderr
    assert re.findall(r"^  (\S+\.run\.json)$", run.stdout, re.MULTILINE) == [
        f"records/build/{row}.run.json"
        for row in ("broken", "metro", "missing", "shape")
    ]
    out = tmp_path / "records/build"
    assert sorted(p.name for p in out.iterdir()) == [
        "broken.run.json",
        "metro.run.json",
        "missing.run.json",
        "shape.run.json",
    ]
    _healthy(_read(out / "metro.run.json"))
    for row, rule, path, step in (
        ("broken", "invalid-yaml", "broken.yml", None),
        ("missing", "read-error", "missing.yaml", "geography"),
        ("shape", "invalid-recipe", "shape.yml", None),
    ):
        refusal = _read(out / f"{row}.run.json")
        assert refusal["status"] == refusal["build"]["status"] == "refused"
        assert refusal["build"]["step"] == step
        assert refusal["questions"] == []
        (issue,) = refusal["issues"]
        assert issue["rule"] == rule
        assert Path(tmp_path / issue["places"][0]["source"]) == folder / path
        assert issue["places"][0]["line"] == (2 if row == "broken" else 1)
        assert f"{row}: " in run.stderr and path in run.stderr


def test_recipe_starts_can_be_inline_or_empty(tmp_path):
    folder = _recipes(tmp_path)
    (folder / "inline.yml").write_text(
        yaml.safe_dump(
            {
                **yaml.safe_load(DIAMOND.read_text()),
                "recipe": [{"geography": {"file": "metro.map"}}],
            }
        )
    )
    (folder / "empty.yml").write_text(
        "recipe:\n  - geography: {file: metro.map}\n  - geography: {file: metro.map}\n"
    )
    run = _cli(tmp_path, "build", "recipes", "--output-dir", "out")
    assert run.returncode == 0, run.stderr
    inline = _read(tmp_path / "out/inline.run.json")
    _check_geography(inline)
    _healthy(inline)
    empty = _read(tmp_path / "out/empty.run.json")
    _check_geography(empty, steps=2)
    assert empty["questions"] == []


def test_inline_recipe_uses_the_model_yaml_rules(tmp_path):
    folder = _recipes(tmp_path)
    text = DIAMOND.read_text()
    cases = {
        "duplicate": (
            text.replace("capacity: 11}", "capacity: 11, capacity: 0}", 1),
            "duplicate-key",
        ),
        "ambiguous": (text.replace("rate: 10", "rate: 1:30", 1), "type"),
    }
    for row, (model, _) in cases.items():
        (tmp_path / "models" / f"{row}.yaml").write_text(model)
        (folder / f"{row}.yml").write_text(_inline_model(model))
    for name, recipe in (
        ("duplicate_start", "units: {}\nunits: {}\n" + INLINE_RECIPE),
        (
            "duplicate_parameter",
            "recipe: [{geography: {file: metro.map, file: metro.map}}]\n",
        ),
    ):
        (folder / f"{name}.yml").write_text(recipe)
    run = _cli(tmp_path, "run", "models", "--output-dir", "runs")
    build = _cli(tmp_path, "build", "recipes", "--output-dir", "builds")
    assert run.returncode == build.returncode == 1, (run.stderr, build.stderr)
    _healthy(_read(tmp_path / "builds/metro.run.json"))
    for row, (_, rule) in cases.items():
        authored = _read(tmp_path / "runs" / f"{row}.run.json")
        inline = _read(tmp_path / "builds" / f"{row}.run.json")
        assert authored["status"] == inline["status"] == "refused"
        (left,) = authored["issues"]
        (right,) = inline["issues"]
        assert right["rule"] == left["rule"] == rule
        assert right["message"] == left["message"]
        assert right["places"]
        for original, embedded in zip(left["places"], right["places"], strict=True):
            assert embedded == {
                "source": f"recipes/{row}.yml",
                "line": original["line"],
                "column": original["column"],
                "key_path": original["key_path"],
            }
    for row, line, key_path in (
        ("duplicate_start", 2, ["units"]),
        ("duplicate_parameter", 1, ["recipe", {"position": 0}, "geography", "file"]),
    ):
        inline = _read(tmp_path / "builds" / f"{row}.run.json")
        assert inline["status"] == "refused"
        (issue,) = inline["issues"]
        assert issue["rule"] == "duplicate-key"
        assert issue["places"][-1]["source"] == f"recipes/{row}.yml"
        assert issue["places"][-1]["line"] == line
        assert all(place["key_path"] == key_path for place in issue["places"])


def test_inline_model_refusals_keep_recipe_locations(tmp_path):
    folder = _recipes(tmp_path)
    model = DIAMOND.read_text()
    (folder / "negative.yml").write_text(
        _inline_model(model.replace("capacity: 11", "capacity: -1", 1))
    )
    (folder / "question.yml").write_text(
        _inline_model(model + "  bad: {type: placement}\n")
    )
    run = _cli(tmp_path, "build", "recipes", "--output-dir", "out")
    assert run.returncode == 1, run.stderr
    negative = _read(tmp_path / "out/negative.run.json")
    assert negative["status"] == negative["build"]["status"] == "refused"
    (issue,) = negative["issues"]
    assert issue["rule"] == "range"
    assert issue["places"] == [
        {
            "source": "recipes/negative.yml",
            "line": 5,
            "column": 34,
            "key_path": ["network", "links", "ab", "capacity"],
        }
    ]
    record = _read(tmp_path / "out/question.run.json")
    _healthy(record)
    (bad,) = (q for q in record["questions"] if q["name"] == "bad")
    assert bad["status"] == "refused"
    (issue,) = bad["issues"]
    assert issue["places"] == [
        {
            "source": "recipes/question.yml",
            "line": 21,
            "column": 8,
            "key_path": ["questions", "bad"],
        }
    ]
    digest = hashlib.sha256((folder / "question.yml").read_bytes()).hexdigest()
    assert record["provenance"]["input_files"] == [
        {
            "kind": "study",
            "path": "recipes/question.yml",
            "sha256": f"sha256:{digest}",
        }
    ]
    assert record["build"]["input_files"] == [
        {
            "kind": "step",
            "step": 0,
            "parameter": "file",
            "path": str(folder / "metro.map"),
            "written_path": "metro.map",
            "sha256": "sha256:" + hashlib.sha256(GEOGRAPHY.encode()).hexdigest(),
        },
    ]


def test_bad_recipe_fields_have_file_locations(tmp_path):
    folder = _recipes(tmp_path)
    (folder / "unknown.yml").write_text(INLINE_RECIPE + "extra: 3\n")
    (folder / "start.yml").write_text("typos: 9\n" + INLINE_RECIPE)
    (folder / "inline.yml").write_text("recipe:\n  - add: {netwrok: {}}\n")
    run = _cli(tmp_path, "build", "recipes", "--output-dir", "out")
    assert run.returncode == 1, run.stderr
    (issue,) = _read(tmp_path / "out/inline.run.json")["issues"]
    assert issue["rule"] == "unknown-key"
    assert issue["message"].startswith("unknown option 'netwrok'. Step 'add' accepts ")
    assert "network" in issue["message"]
    assert issue["places"] == [
        {
            "source": "recipes/inline.yml",
            "line": 2,
            "column": 20,
            "key_path": ["recipe", {"position": 0}, "add", "netwrok"],
        }
    ]
    for row, field, line in (("unknown", "extra", 3), ("start", "typos", 1)):
        record = _read(tmp_path / "out" / f"{row}.run.json")
        assert record["status"] == "refused"
        (issue,) = record["issues"]
        assert issue["rule"] == "unknown-key"
        assert issue["places"] == [
            {
                "source": f"recipes/{row}.yml",
                "line": line,
                "column": 8,
                "key_path": [field],
            }
        ]


def test_bad_recipe_entries_are_located_refusals(tmp_path):
    folder = _recipes(tmp_path)
    cases = {
        "unknown": (
            "- geograhpy: {file: metro.map}",
            0,
            "geograhpy",
            "no step definition",
        ),
        "scalar": ("- geography", 0, None, "mapping"),
        "multiple": (
            "- {geography: {file: metro.map}, sites: {}}",
            0,
            None,
            "geography, sites",
        ),
        "parameters": ("- geography: 1", 0, "geography", "parameter mapping"),
        "first": (
            "- geography: {file: metro.map, extra: 1}\n- geography: {file: metro.map}",
            0,
            "geography",
            "unknown option 'extra'. Step 'geography' accepts file.",
        ),
        "extra": (
            "- geography: {file: metro.map}\n- geography: {file: metro.map, extra: 1}",
            1,
            "geography",
            "unknown option 'extra'. Step 'geography' accepts file.",
        ),
        "wrong_type": ("- geography: {file: 3}", 0, "geography", "requires a path"),
        "prerequisite": (
            "- sites: {pops: 1, dc_at: []}",
            0,
            "sites",
            "missing required section",
        ),
        "value": (
            "- geography: {file: metro.map}\n- sites: {pops: -1, dc_at: []}",
            1,
            "sites",
            "pops must be a nonnegative integer",
        ),
    }
    for row, (entries, _, _, _) in cases.items():
        (folder / f"{row}.yml").write_text(f"recipe:\n{entries}\n")
    response = _cli(tmp_path, "build", "recipes", "--jobs", "2", "--output-dir", "out")
    assert response.returncode == 1, response.stderr
    _healthy(_read(tmp_path / "out/metro.run.json"))
    for row, (_, index, step, detail) in cases.items():
        record = _read(tmp_path / "out" / f"{row}.run.json")
        assert record["status"] == record["build"]["status"] == "refused", record
        assert record["questions"] == []
        (issue,) = record["issues"]
        assert issue["rule"] == "invalid-recipe"
        assert f"entry {index + 1}" in issue["message"] and detail in issue["message"]
        key_path = ["recipe", {"position": index}]
        if step is not None:
            assert step in issue["message"]
            key_path.append(step)
        if row == "wrong_type":
            key_path.append("file")
        assert [(place["source"], place["key_path"]) for place in issue["places"]] == [
            (f"recipes/{row}.yml", key_path)
        ]
        assert [(place["line"], place["column"]) for place in issue["places"]] == [
            (
                index + 2,
                21
                if row == "wrong_type"
                else {"geograhpy": 14, "geography": 14, "sites": 10, None: 3}[step],
            )
        ]
        assert f"{row}:" in response.stderr


def _broken_step(model):
    raise RuntimeError("generator fault")


def _undeclared_write(model):
    import netlab_model as nm

    return nm.build_model({**nm.model_document(model), "physical": {"A": {}}})


def _plain_document(model):
    import netlab_model as nm

    return nm.model_document(model)


def test_recipe_file_does_not_disguise_generator_faults(tmp_path):
    from netlab_topogen import Step

    steps = {
        "broken": Step(_broken_step),
        "writes": Step(_undeclared_write),
        "document": Step(_plain_document),
    }
    rows = []
    for name in steps:
        recipe = tmp_path / f"{name}.yml"
        recipe.write_text(f"recipe: [{{{name}: {{}}}}]\n")
        rows.append(ModelJob(name, {}, tmp_path / f"{name}.run.json", recipe=recipe))
    records = run_jobs(rows, steps=steps)
    for name, rule in (
        ("broken", "RuntimeError"),
        ("writes", "ValueError"),
        ("document", "TypeError"),
    ):
        record = _read(tmp_path / f"{name}.run.json")
        assert records[name].status == record["status"]
        assert record["status"] == record["build"]["status"] == "failed"
        assert record["build"]["step"] == name
        assert record["issues"][0]["rule"] == rule


def _bad_value(model):
    raise ValueError("bad value")


def test_a_later_entry_is_located_from_the_failed_recipe_position(tmp_path):
    # The second entry fails: inside its step, the entry is refused at its
    # place; after its step returned, the generator's postcondition failure
    # stays a failure.
    from netlab_topogen import Step

    from netlab.pipeline import builtin_steps

    (tmp_path / "metro.map").write_text(GEOGRAPHY)
    steps = {
        **builtin_steps(),
        "bad": Step(_bad_value),
        "writes": Step(_undeclared_write),
    }
    rows = []
    for name in ("bad", "writes"):
        recipe = tmp_path / f"{name}.yml"
        recipe.write_text(
            f"recipe:\n  - geography: {{file: metro.map}}\n  - {name}: {{}}\n"
        )
        rows.append(ModelJob(name, {}, tmp_path / f"{name}.run.json", recipe=recipe))
    records = run_jobs(rows, steps=steps)
    refused = _read(rows[0].output)
    assert records["bad"].issues == tuple(refused["issues"])
    assert refused["status"] == refused["build"]["status"] == "refused"
    assert refused["build"]["step"] == "bad"
    (issue,) = refused["issues"]
    assert (issue["rule"], issue["message"]) == (
        "invalid-recipe",
        "Recipe entry 2, step 'bad': bad value",
    )
    assert [(p["key_path"], p["line"]) for p in issue["places"]] == [
        (["recipe", {"position": 1}, "bad"], 3)
    ]
    failed = _read(rows[1].output)
    assert records["writes"].status == failed["status"]
    assert failed["status"] == failed["build"]["status"] == "failed"
    assert failed["build"]["step"] == "writes"
    assert failed["issues"][0]["rule"] == "ValueError"
    assert "undeclared write to section 'physical'" in failed["issues"][0]["message"]


def _refusing_model(model):
    import netlab_model as nm

    return nm.build_model({**nm.model_document(model), "units": {"resolution": -1}})


def test_a_build_records_the_bytes_its_model_was_built_from(tmp_path, monkeypatch):
    # An editor replaces the start file after NetLab read it: the build and
    # the digest it records both come from that one read.
    import netlab_model
    from netlab_topogen import Step

    path = tmp_path / "start.yaml"
    before = DIAMOND.read_bytes()
    after = before.replace(b"rate: 10", b"rate: 7")
    assert after != before
    path.write_bytes(before)
    written = netlab_model.model_document

    def replaced(model):
        path.write_bytes(after)
        return written(model)

    monkeypatch.setattr(netlab_model, "model_document", replaced)
    job = ModelJob("edit", path, tmp_path / "edit.json", workers=1)
    document, error, _, _, info = _build_document(
        job, ({"copy": {}},), {"copy": Step(lambda model: model)}, ()
    )
    assert error is None, error
    assert path.read_bytes() == after
    assert document["demands"]["d"]["rate"] == 10
    (start,) = info["input_files"]
    assert start["sha256"] == "sha256:" + hashlib.sha256(before).hexdigest()


def test_a_build_passes_the_authored_start_on_without_rebuilding(tmp_path, monkeypatch):
    # The build reads the start file once into a model; the recipe's steps
    # receive that model and a step that keeps it builds nothing.
    import netlab_model
    from netlab_topogen import Step

    original = netlab_model.build_model
    built = []

    def counted(*arguments, **options):
        built.append(True)
        return original(*arguments, **options)

    monkeypatch.setattr(netlab_model, "build_model", counted)
    job = ModelJob("keep", DIAMOND, tmp_path / "keep.json", workers=1)
    document, error, _, _, _ = _build_document(
        job, ({"keep": {}},), {"keep": Step(lambda model: model)}, ()
    )
    assert error is None, error
    assert document == netlab_model.model_document(netlab_model.read_model(DIAMOND))
    assert len(built) == 1


def test_pipeline_passes_a_recipe_parameter_named_model(tmp_path):
    from netlab_model import build_model, model_document
    from netlab_topogen import Step

    def choose(start, /, *, model):
        assert model == "uniform"
        return build_model({**model_document(start), "physical": {"A": {}}})

    job = ModelJob("choose", DIAMOND, tmp_path / "choose.json", workers=1)
    document, error, _, _, evidence = _build_document(
        job,
        ({"choose": {"model": "uniform"}},),
        {"choose": Step(choose, writes=("physical",))},
        (),
    )
    assert error is None, error
    assert document["physical"] == {"A": {}}
    assert evidence["steps"][0]["parameters"] == {"model": "uniform"}


def test_a_missing_recipe_file_refuses_its_own_row(tmp_path):
    valid = ModelJob(
        "valid", DIAMOND, tmp_path / "valid.json", names="healthy", workers=1
    )
    absent = tmp_path / "absent.yaml"
    missing = ModelJob(
        "missing", {}, tmp_path / "missing.json", workers=1, recipe=absent
    )
    records = run_jobs([valid, missing], steps={})
    assert records["valid"].status == "completed"
    refused = records["missing"]
    assert refused.status == "refused"
    (issue,) = refused.issues
    assert issue["rule"] == "read-error"
    assert issue["places"] == [
        {"source": str(absent), "line": 1, "column": 1, "key_path": []}
    ]
    _healthy(_read(valid.output))
    assert read_run(missing.output).issues == refused.issues


def _unchanged(model):
    return model


def test_a_missing_start_model_refuses_its_own_row(tmp_path):
    from netlab_topogen import Step

    absent = tmp_path / "absent.yaml"
    recipe = ({"copy": {}},)
    rows = [
        ModelJob("sound", DIAMOND, tmp_path / "sound.json", workers=1, recipe=recipe),
        ModelJob("path", absent, tmp_path / "path.json", workers=1, recipe=recipe),
    ]
    records = run_jobs(rows, steps={"copy": Step(_unchanged)})
    assert records["sound"].status == "completed"
    for job in rows[1:]:
        refused = _read(job.output)
        assert records[job.row].status == refused["status"]
        assert refused["status"] == refused["build"]["status"] == "refused"
        assert refused["build"]["step"] is None
        (issue,) = refused["issues"]
        assert issue["rule"] == "read-error"
        assert (
            issue["message"] == f"cannot read document {absent}: {os.strerror(ENOENT)}"
        )
        assert issue["places"] == [
            {"source": str(absent), "line": 1, "column": 1, "key_path": []}
        ]
    for job in rows:
        assert read_run(job.output).issues == records[job.row].issues


def test_a_refusal_inside_a_later_step_keeps_its_places_and_names_the_entry(
    tmp_path,
):
    # The second entry's step builds a model that NetLab-Model refuses: the
    # refusal keeps its own places and gains the recipe entry that ran it.
    from netlab_topogen import Step

    from netlab.pipeline import builtin_steps

    (tmp_path / "metro.map").write_text(GEOGRAPHY)
    recipe = tmp_path / "refusing.yml"
    recipe.write_text("recipe:\n  - geography: {file: metro.map}\n  - refusing: {}\n")
    job = ModelJob("refusing", {}, tmp_path / "refusing.run.json", recipe=recipe)
    steps = {**builtin_steps(), "refusing": Step(_refusing_model)}
    run_jobs([job], steps=steps)
    record = _read(job.output)
    assert record["status"] == record["build"]["status"] == "refused"
    assert record["build"]["step"] == "refusing"
    (issue,) = record["issues"]
    assert issue["rule"] == "range"
    assert issue["places"] == [
        {
            "source": "<records#1>",
            "line": 0,
            "column": 0,
            "key_path": ["units", "resolution"],
        },
        {
            "source": str(recipe),
            "line": 3,
            "column": 15,
            "key_path": ["recipe", {"position": 1}, "refusing"],
        },
    ]


def test_refused_geography_result_keeps_the_model_place_and_names_the_entry(tmp_path):
    from netlab_topogen import geography

    (tmp_path / "metro.map").write_text("physical: {B: {}}\n")
    recipe = tmp_path / "geo.yml"
    recipe.write_text(
        "physical: {A: {}}\nnetwork: {nodes: {a: {location: A}}}\n"
        "recipe:\n  - geography: {file: metro.map}\n"
    )
    job = ModelJob("geo", {}, tmp_path / "geo.run.json", recipe=recipe)
    run_jobs([job], steps={"geography": geography})
    record = _read(job.output)
    assert record["status"] == record["build"]["status"] == "refused"
    assert record["build"]["step"] == "geography"
    (issue,) = record["issues"]
    assert issue["rule"] == "name-does-not-resolve"
    assert issue["places"] == [
        {
            "source": str(recipe),
            "line": 2,
            "column": 33,
            "key_path": ["network", "nodes", "a", "location"],
        },
        {
            "source": str(recipe),
            "line": 4,
            "column": 16,
            "key_path": ["recipe", {"position": 0}, "geography"],
        },
    ]


def test_refusal_after_a_step_returns_keeps_all_places_and_names_the_entry(
    tmp_path, monkeypatch
):
    import netlab_model as nm
    from netlab_topogen import Step

    result = nm.build_model({"physical": {"A": {}, "B": {}}})
    model_places = (
        nm.Place("result.yml", 2, 6, ("physical", "A")),
        nm.Place("result.yml", 3, 6, ("physical", "B")),
    )
    original = nm.model_document

    def document(model):
        if model is result:
            raise nm.Refused((nm.Refusal("test", "cannot read result", model_places),))
        return original(model)

    monkeypatch.setattr(nm, "model_document", document)
    source = tmp_path / "start.yaml"
    source.write_text("physical: {A: {}}")
    job = ModelJob("edit", source, tmp_path / "edit.run.json")
    recipe = nm.read_document(b"recipe:\n  - edit: {}\n", name="edit.yml")
    _, record, step, _, _ = _build_document(
        job,
        ({"edit": {}},),
        {"edit": Step(lambda model: result, writes=("physical",))},
        (),
        recipe,
    )
    assert step == "edit" and record["status"] == "refused"
    (issue,) = record["issues"]
    assert issue["places"] == [
        {"source": "result.yml", "line": 2, "column": 6, "key_path": ["physical", "A"]},
        {"source": "result.yml", "line": 3, "column": 6, "key_path": ["physical", "B"]},
        {
            "source": "edit.yml",
            "line": 2,
            "column": 11,
            "key_path": ["recipe", {"position": 0}, "edit"],
        },
    ]


@pytest.mark.parametrize(
    ("command", "first", "second"),
    [
        ("run", "same.yml", "same.yaml"),
        ("build", "same.yml", "same.yaml"),
    ],
)
def test_empty_directory_and_duplicate_stems_are_usage_errors(
    tmp_path, monkeypatch, capsys, command, first, second
):
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "inputs"
    folder.mkdir()
    args = [command, "inputs", "--output-dir", "out"]
    with pytest.raises(SystemExit) as empty:
        main(args)
    assert empty.value.code == 2
    assert "No " in capsys.readouterr().err
    for name in (first, second):
        (folder / name).write_text(DIAMOND.read_text() if command == "run" else RECIPE)
    if command == "build":
        (folder / "broken.yml").write_text("recipe: [\n")
    with pytest.raises(SystemExit) as duplicate:
        main(args)
    assert duplicate.value.code == 2
    assert "duplicate row name: 'same'" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("command", ["run", "build"])
@pytest.mark.parametrize("kind", ["directory", "fifo"])
def test_nonregular_output_is_a_plan_error(tmp_path, command, kind):
    if command == "build":
        folder = _recipes(tmp_path)
        (folder / "zz.yaml").write_text(RECIPE)
    else:
        folder = tmp_path / "models"
        folder.mkdir()
        for row in ("aa", "zz"):
            (folder / f"{row}.yaml").write_bytes(DIAMOND.read_bytes())
    out = tmp_path / "out"
    out.mkdir()
    bad = out / "zz.run.json"
    if kind == "directory":
        bad.mkdir()
    else:
        os.mkfifo(bad)
    before = bad.lstat()
    run = _cli(tmp_path, command, folder.name, "--output-dir", "out")
    assert run.returncode == 2, run.stderr
    assert "not a regular file" in run.stderr and bad.name in run.stderr
    assert list(out.iterdir()) == [bad]
    assert bad.lstat() == before


@pytest.mark.parametrize("source", ["recipe", "model", "step"])
def test_build_preflights_output_aliases_to_inputs(
    tmp_path, monkeypatch, capsys, source
):
    folder = _recipes(tmp_path)
    paths = {
        "recipe": folder / "metro.yaml",
        "model": tmp_path / "models/good.yaml",
        "step": folder / "metro.map",
    }
    if source == "model":
        paths[source] = folder / "start.yaml"
        paths[source].write_bytes(DIAMOND.read_bytes())
    original = paths[source].read_bytes()
    output = tmp_path / "metro.run.json"
    os.link(paths[source], output)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as collision:
        main(["build", "recipes", "--output-dir", "."])
    assert collision.value.code == 2
    assert "Output overlaps" in capsys.readouterr().err
    assert output.samefile(paths[source])
    assert output.read_bytes() == original


def test_inspect_names_the_option_that_fits_the_question(tmp_path, capsys):
    document = yaml.safe_load(Path("tests/data/models/timed_loads.yaml").read_text())
    document["questions"]["flow"] = {"type": "placement", "demands": "**"}
    source, record = tmp_path / "both.yaml", tmp_path / "both.run.json"
    source.write_text(yaml.safe_dump(document), encoding="utf-8")
    main(["run", str(source), "--output-dir", str(tmp_path)])
    saved = netlab.read_run(record).time_outputs
    assert saved.delivery and saved.recovery
    assert saved.loads is False and saved.tables_at == ()
    capsys.readouterr()
    for question, option, advice in (
        ("timed", ["--case", "0"], "Use --timeline"),
        ("flow", ["--timeline", "0", "0"], "Use --case"),
    ):
        with pytest.raises(SystemExit) as rejected:
            main(["inspect", str(record), "--question", question, *option])
        assert rejected.value.code == 2
        message = capsys.readouterr().err
        assert "loss_over_time question" in message and advice in message


@pytest.mark.parametrize(
    ("flags", "delivery", "recovery"),
    [
        (["--no-recovery"], True, False),
        (["--no-delivery", "--recovery"], False, True),
        (["--no-delivery", "--no-recovery"], False, False),
    ],
)
def test_run_can_keep_less_from_a_time_question(tmp_path, flags, delivery, recovery):
    source = Path("tests/data/models/timed_outage.yaml")
    main(
        [
            "run",
            str(source),
            "--output-dir",
            str(tmp_path),
            "--question",
            "timed",
            *flags,
        ]
    )
    record = netlab.read_run(tmp_path / "timed_outage.run.json")
    assert record.time_outputs.delivery is delivery
    assert record.time_outputs.recovery is recovery
    (study,) = record["timed"].time_studies
    assert study.worst_loss.amount == 4


@pytest.mark.parametrize("kind", ["model", "recipe", "study"])
@pytest.mark.parametrize(
    ("flags", "model_flags", "recipe_flags"),
    [
        ([], (True, True, True), (True, True, True)),
        (["--delivery"], (True, True, True), (True, True, True)),
        (["--no-delivery"], (False, True, True), (False, True, True)),
        (["--recovery"], (True, True, True), (True, True, True)),
        (["--no-recovery"], (True, False, True), (True, False, True)),
        (["--delivery", "--recovery"], (True, True, True), (True, True, True)),
        (["--delivery", "--no-recovery"], (True, False, True), (True, False, True)),
        (["--no-delivery", "--recovery"], (False, True, True), (False, True, True)),
        (
            ["--no-delivery", "--no-recovery"],
            (False, False, True),
            (False, False, True),
        ),
        (["--loads"], (True, True, True), (True, False, False)),
        (["--loads", "--delivery"], (True, True, True), (True, False, False)),
        (["--loads", "--no-delivery"], None, None),
        (["--loads", "--recovery"], (True, True, True), (True, True, False)),
        (["--loads", "--no-recovery"], (True, False, True), (True, False, False)),
        (
            ["--loads", "--delivery", "--recovery"],
            (True, True, True),
            (True, True, False),
        ),
        (
            ["--loads", "--delivery", "--no-recovery"],
            (True, False, True),
            (True, False, False),
        ),
        (["--loads", "--no-delivery", "--recovery"], None, None),
        (["--loads", "--no-delivery", "--no-recovery"], None, None),
        (["--delivery", "--no-delivery"], (False, True, True), (False, True, True)),
        (["--no-delivery", "--delivery"], (True, True, True), (True, True, True)),
        (["--recovery", "--no-recovery"], (True, False, True), (True, False, True)),
        (["--no-recovery", "--recovery"], (True, True, True), (True, True, True)),
    ],
)
def test_run_combines_time_options(
    tmp_path, capsys, kind, flags, model_flags, recipe_flags
):
    document = yaml.safe_load(Path("tests/data/models/drawn_time.yaml").read_text())
    if kind == "recipe":
        document["recipe"] = [{"add": {"physical": {"marker": {}}}}]
    if kind == "study":
        document["study"] = {"time_outputs": {"tables_at": [1], "recovery": True}}
    source = tmp_path / "timed.yaml"
    source.write_text(yaml.safe_dump(document), encoding="utf-8")
    command = ["run", str(source), "--output-dir", str(tmp_path), "--jobs", "1", *flags]
    record = tmp_path / "timed.run.json"
    loads = "--loads" in flags
    if loads and "--no-delivery" in flags:
        message = "--loads records delivery and cannot be used with --no-delivery"
    elif kind == "study" and any(flag != "--loads" for flag in flags):
        message = "set delivery and recovery in study.time_outputs"
    else:
        message = None
    if message:
        with pytest.raises(SystemExit) as refused:
            main(command)
        assert refused.value.code == 2
        assert message in capsys.readouterr().err
        assert not record.exists()
        return

    main(command)
    if kind == "study":
        expected = netlab.TimeSelection(
            loads=loads, delivery=loads, recovery=True, tables_at=[1]
        )
    else:
        delivery, recovery, fullest = model_flags if kind == "model" else recipe_flags
        expected = netlab.TimeSelection(
            loads=loads, delivery=delivery, recovery=recovery, fullest=fullest
        )
    assert netlab.read_run(record).time_outputs == expected


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        (["--jobs", "0"], "--jobs requires a positive integer"),
        (["--jobs", "1.5"], "invalid int value"),
        (["--deadline", "0"], "--deadline requires a finite positive number"),
        (["--deadline", "-1"], "--deadline requires a finite positive number"),
        (["--deadline", "inf"], "--deadline requires a finite positive number"),
        (["--deadline", "nan"], "--deadline requires a finite positive number"),
        (["--deadline", "long"], "invalid float value"),
        (["--max-rows", "0"], "--max-rows requires a positive integer"),
        (["--seeds", "3"], "--seeds requires a single model file"),
    ],
)
def test_run_rejects_bad_options_before_publishing(tmp_path, capsys, flags, message):
    (tmp_path / "good.yaml").write_bytes(DIAMOND.read_bytes())
    with pytest.raises(SystemExit) as rejected:
        main(["run", str(tmp_path), "--output-dir", str(tmp_path / "out"), *flags])
    assert rejected.value.code == 2
    assert message in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_build_rejects_seeds(tmp_path, capsys):
    folder = _recipes(tmp_path)
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as rejected:
        main(["build", str(folder), "--output-dir", str(out), "--seeds", "3"])
    assert rejected.value.code == 2
    assert "unrecognized arguments: --seeds" in capsys.readouterr().err
    assert not out.exists()


def _block(job):
    if job.row == "a-late":
        job.output.with_suffix(".started").touch()
        time.sleep(60)
        job.output.with_suffix(".finished").touch()


def _slow_job(job, **kwargs):
    _block(job)
    return _run_job(job, **kwargs)


def _slow_build(job, *args, **kwargs):
    _block(job)
    return _build_document(job, *args, **kwargs)


@pytest.mark.timeout(120)
@pytest.mark.parametrize("command", ["run", "build"])
def test_deadline_is_per_task_and_other_row_publishes(
    tmp_path, monkeypatch, capsys, command
):
    import netlab.jobs as jobs
    import netlab.pipeline as pipeline

    if command == "build":
        folder = _recipes(tmp_path)
        (folder / "metro.yaml").rename(folder / "z-fast.yaml")
        (folder / "a-late.yml").write_text(RECIPE)
        monkeypatch.setattr(pipeline, "_build_document", _slow_build)
    else:
        folder = tmp_path / "models"
        folder.mkdir()
        for row in ("a-late", "z-fast"):
            (folder / f"{row}.yaml").write_bytes(DIAMOND.read_bytes())
        monkeypatch.setattr(jobs, "_run_job", _slow_job)
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(SystemExit) as status:
        main(
            [
                command,
                str(folder),
                "--output-dir",
                str(out),
                "--jobs",
                "2",
                "--deadline",
                "10",
            ]
        )
    assert status.value.code == 1
    _healthy(_read(out / "z-fast.run.json"))
    late = _read(out / "a-late.run.json")
    stage = "Build" if command == "build" else "Row"
    assert late["issues"] == [
        {
            "rule": "timeout",
            "message": f"{stage} exceeded its 10 s limit",
            "args": {"step": stage, "seconds": 10},
        }
    ]
    assert late["status"] == "timeout"
    assert late["settings"]["timeout"] == 10
    if command == "build":
        assert late["build"]["status"] == "timeout"
        assert late["build"]["timeout"] == 10
    assert (out / "a-late.run.started").exists()
    assert not (out / "a-late.run.finished").exists()
    assert "a-late: " in capsys.readouterr().err


@pytest.mark.timeout(120)
@pytest.mark.parametrize("machine", [False, True])
def test_interrupt_keeps_only_already_published_records(tmp_path, machine):
    folder = tmp_path / "models"
    folder.mkdir()
    for row in ("a-late", "z-fast"):
        (folder / f"{row}.yaml").write_bytes(DIAMOND.read_bytes())
    out = tmp_path / "out"
    previous = _cli(tmp_path, "run", folder / "a-late.yaml", "--output-dir", "previous")
    assert previous.returncode == 0, previous.stderr
    late = tmp_path / "previous/a-late.run.json"
    out.mkdir()
    before_late = late.read_bytes()
    fast = out / "z-fast.run.json"
    started = out / "a-late.run.started"
    confirmed = out / "z-fast.published"
    script = """\
import sys
from pathlib import Path
import netlab.jobs as jobs
from netlab.cli import main
from tests.test_cli_model_batch import _slow_job

run_jobs = jobs.run_jobs
jobs._run_job = _slow_job
confirmed = Path(sys.argv.pop(1))

def track(*args, on_event=None, **kwargs):
    def observe(event):
        if on_event is not None:
            on_event(event)
        if event.kind == "published" and event.row == "z-fast":
            confirmed.touch()
    return run_jobs(*args, on_event=observe, **kwargs)

jobs.run_jobs = track
main()
"""
    with subprocess.Popen(
        [
            sys.executable,
            "-c",
            script,
            str(confirmed),
            "run",
            str(folder),
            "--output-dir",
            str(out),
            "--jobs",
            "2",
            *(("--json",) if machine else ()),
        ],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ) as process:
        try:
            limit = time.monotonic() + 40
            while not (confirmed.exists() and started.exists()):
                assert process.poll() is None
                assert time.monotonic() < limit, (
                    "rows did not start and publish independently"
                )
                time.sleep(0.01)
            _healthy(_read(fast))
            before_fast = fast.read_bytes()
            process.send_signal(signal.SIGINT)
            stdout, stderr = process.communicate(timeout=20)
        finally:
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
                try:
                    process.communicate(timeout=20)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.communicate(timeout=20)
    assert process.returncode == 130, stderr
    if machine:
        body = json.loads(stdout)
        assert body["schema"] == "netlab-cli/1" and body["ok"] is False
        assert body["data"]["rows"] == [
            {"row": "z-fast", "status": "completed", "output": str(fast)}
        ]
    else:
        assert stdout == ""
    *progress, last = stderr.splitlines()
    assert last == "Interrupted"
    assert any(
        line.startswith("[2/2] z-fast · record completed · ") for line in progress
    )
    assert fast.read_bytes() == before_fast
    assert late.read_bytes() == before_late
    assert not (out / late.name).exists()
    assert not (out / "a-late.run.finished").exists()
    assert not list(out.glob(".netlab-*"))


def test_seeds_write_one_model_per_seed_reseeding_drawn_time_questions(tmp_path):
    # Without any engine: each seed's row model is the authored model with
    # the selected drawn time questions' seed rewritten, and nothing else.
    from netlab_model import model_document, read_model, write_model

    from netlab.pipeline import InputError, preview

    doc = yaml.safe_load((ROOT / "tests/data/models/drawn_time.yaml").read_text())
    doc["questions"].update(
        exact={"type": "loss_over_time", "demands": "gold", "horizon": 4},
        static={
            "type": "placement",
            "demands": "gold",
            "failures": ["one-link"],
            "iterations": 4,
            "seed": 9,
        },
        other={**doc["questions"]["timed"], "failures": ["one-link"], "seed": 5},
    )
    path = tmp_path / "mixed.yaml"
    path.write_text(yaml.safe_dump(doc), encoding="utf-8")
    authored = read_model(path)
    for seed in (0, 3, 4, 2**53 + 1):
        prepared = preview(
            ModelJob(f"seed{seed}", path, tmp_path / "unused", time_seed=seed)
        )
        questions = model_document(prepared)["questions"]
        assert (questions["timed"]["seed"], questions["other"]["seed"]) == (seed, seed)
        assert questions["static"]["seed"] == 9 and "seed" not in questions["exact"]
        expected = authored.with_seed("timed", seed).with_seed("other", seed)
        assert write_model(prepared) == write_model(expected)
    # A selection reseeds only the questions it names.
    only = model_document(
        preview(
            ModelJob(
                "only",
                path,
                tmp_path / "unused",
                names=("timed", "static"),
                time_seed=3,
            )
        )
    )
    assert (only["questions"]["timed"]["seed"], only["questions"]["other"]["seed"]) == (
        3,
        5,
    )
    with pytest.raises(InputError, match="drawn time question"):
        preview(
            ModelJob(
                "exact",
                path,
                tmp_path / "unused",
                names=("exact", "static"),
                time_seed=3,
            )
        )
    out = tmp_path / "out"
    with pytest.raises(SystemExit):
        main(
            [
                "run",
                str(path),
                "--question",
                "exact",
                "--seeds",
                "3",
                "--output-dir",
                str(out),
            ]
        )
    assert not out.exists()


@pytest.mark.parametrize("link", ["symlink", "hardlink"])
def test_seeded_output_alias_never_replaces_authored_input(tmp_path, link):
    authored = (ROOT / "tests/data/models/drawn_time.yaml").read_bytes()
    second = tmp_path / "alias__seed4.run.json"
    second.write_bytes(authored)
    source = tmp_path / "alias.yaml"
    if link == "symlink":
        source.symlink_to(second.name)
    else:
        os.link(second, source)
    first = tmp_path / "alias__seed3.run.json"
    first.write_bytes(b"previous output")
    before = source.lstat()
    result = _cli(
        tmp_path, "run", source.name, "--seeds", 3, 4, "--output-dir", ".", "--json"
    )
    assert result.returncode == 2, result.stderr
    assert json.loads(result.stdout)["data"] is None
    assert "overlaps" in result.stderr
    after = source.lstat()
    assert (after.st_ino, after.st_mode) == (before.st_ino, before.st_mode)
    assert source.samefile(second)
    assert source.read_bytes() == second.read_bytes() == authored
    assert first.read_bytes() == b"previous output"
