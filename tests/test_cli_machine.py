"""The CLI envelope and checked observations available to machine clients."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from netlab import ModelJob, read_run, readings, run_jobs
from netlab.cli import main
from netlab.pipeline import InputError
from netlab.plan import write_plan
from netlab.study_file import read_study_file
from netlab.views import run_view

MODELS = Path(__file__).parent / "data/models"
DIAMOND = MODELS / "placement_diamond.yaml"


def _call(cwd, status, command, *args, env=None):
    result = subprocess.run(
        [sys.executable, "-B", "-m", "netlab.cli", *map(str, args)],
        cwd=cwd,
        capture_output=True,
        timeout=60,
        env=env,
    )
    assert result.returncode == status, result.stderr.decode()
    envelope = json.loads(result.stdout.decode("utf-8"))
    assert set(envelope) == {"schema", "command", "ok", "data", "issues"}
    assert envelope["schema"] == "netlab-cli/1"
    assert envelope["command"] == command
    assert envelope["ok"] is (status == 0)
    if status:
        assert result.stderr and b"Traceback" not in result.stderr
        assert envelope["issues"]
    return envelope


@pytest.mark.parametrize(
    ("command", "args"),
    [
        (None, ("--json",)),
        (None, ("invented", "--json")),
        ("run", ("run", "--json")),
        (
            "run",
            ("--json", "run", "model.yaml", "--output-dir", "out", "--jobs", "1.5"),
        ),
        (
            "build",
            ("build", "a.recipe.yml", "--output-dir", "out", "--seeds", "3", "--json"),
        ),
        ("check", ("check", "a.yaml", "--deadline", "nan", "--json")),
        ("inspect", ("inspect", "a.json", "--case", "1", "--json")),
        ("compare", ("compare", "plan.json", "run.json", "--json")),
        ("ui", ("ui", "--no-browser", "selected.yaml", "--json")),
        ("ui", ("--json", "ui", "--unknown")),
    ],
)
def test_invalid_arguments_still_emit_one_envelope(tmp_path, command, args):
    answer = _call(tmp_path, 2, command, *args)
    assert answer["data"] is None
    assert answer["issues"][0]["rule"] == "usage"
    assert not list(tmp_path.iterdir())


def test_logging_error_and_help_keep_stdout_machine_readable(tmp_path):
    env = {**os.environ, "NETLAB_LOG_LEVEL": "EROR"}
    answer = _call(tmp_path, 2, "check", "--json", "check", DIAMOND, env=env)
    assert "NETLAB_LOG_LEVEL" in answer["issues"][0]["message"]
    answer = _call(tmp_path, 0, "inspect", "inspect", "--help", "--json")
    assert "--case" in answer["data"]["help"] and not answer["issues"]
    answer = _call(tmp_path, 0, "ui", "--json", "ui", "--help")
    assert "--no-browser" in answer["data"]["help"] and not answer["issues"]


@pytest.mark.parametrize("seeds", [(), ("-1",), ("3", "3")])
def test_invalid_seeds_fail_before_publication(tmp_path, seeds):
    answer = _call(
        tmp_path,
        2,
        "run",
        "run",
        MODELS / "drawn_time.yaml",
        "--output-dir",
        "out",
        "--seeds",
        *seeds,
        "--json",
    )
    assert answer["data"] is None
    assert not (tmp_path / "out").exists()


def test_preview_timeout_is_an_execution_error(monkeypatch, capsys):
    import netlab.pipeline as pipeline

    def timeout(*args, **kwargs):
        raise InputError(
            ({"rule": "timeout", "message": "Preview exceeded its limit"},)
        )

    monkeypatch.setattr(pipeline, "preview", timeout)
    with pytest.raises(SystemExit) as failure:
        main(["check", str(DIAMOND), "--deadline", "2", "--json"])
    assert failure.value.code == 1
    captured = capsys.readouterr()
    answer = json.loads(captured.out)
    assert answer["ok"] is False
    assert answer["issues"][0]["rule"] == "timeout"
    assert "Preview exceeded its limit" in captured.err


def test_check_lists_questions_in_run_order_with_their_types(tmp_path, capsys):
    # alpha needs the scale of night/grow, so run order differs from the
    # written order and from address order, and every type is distinct.
    source = tmp_path / "ordered.yaml"
    source.write_text(
        """\
network:
  nodes: {A: {}, B: {}}
  links: {ab: {ends: [A, B], capacity: 10}}
domains:
  net: {nodes: '**', forwarding: {routing: shortest_paths}}
demands:
  base: {source: A, destination: B, rate: 5}
questions:
  zeta: {type: max_flow, source: A, destination: B}
  alpha: {type: placement, demands: base, scale: night/grow}
  night:
    questions:
      grow: {type: max_scale, resolution: 0.01, demands: base}
""",
        encoding="utf-8",
    )
    expected = [
        {"name": "night/grow", "type": "max_scale"},
        {"name": "alpha", "type": "placement"},
        {"name": "zeta", "type": "max_flow"},
    ]
    main(["check", str(source), "--json"])
    assert json.loads(capsys.readouterr().out)["data"]["questions"] == expected
    main(["check", str(source)])
    assert capsys.readouterr().out.splitlines() == [
        f"Checked {source}",
        "night/grow: max_scale",
        "alpha: placement",
        "zeta: max_flow",
    ]


def test_check_warns_about_a_name_that_no_row_has(tmp_path, capsys):
    source = tmp_path / "designs.yaml"
    source.write_text(
        """
components: {Router: {capex: 10}}
network:
  nodes: {A: {attrs.role: pop}, B: {attrs.role: pop}}
  links: {ab: {ends: [A, B], capacity: 1, attrs.kind: inter_metro_corridor}}
domains: {net: {nodes: '**', forwarding: {routing: shortest_paths}}}
recipe:
  - wiring: {pop: $pop}
  - equipment:
      platforms: {cor: Router, core: Router, leaf: Router, spine: Router}
      unused: allow
study: {vars: {pop: [single_router, clos_l16_s4]}}
""",
        encoding="utf-8",
    )
    # A single router has no leaves and spines. The Clos has no cores.
    message = (
        "recipe[1] equipment: platforms names 'cor', which matches nothing in any row"
    )
    main(["check", str(source)])
    assert capsys.readouterr().err == f"Warning: {message}\n"
    main(["check", str(source), "--json"])
    entry = {"step": 1, "option": "platforms", "name": "cor", "message": message}
    data = json.loads(capsys.readouterr().out)["data"]
    assert data["unused_names"] == [entry]

    source.write_text(source.read_text().replace("cor: Router, ", ""))
    main(["check", str(source), "--json"])
    assert "unused_names" not in json.loads(capsys.readouterr().out)["data"]

    source.write_text(
        source.read_text().replace("[single_router, clos_l16_s4]", "[clos_l16_s4]")
    )
    main(["check", str(source)])
    assert capsys.readouterr().err == (
        "Warning: recipe[1] equipment: platforms names 'core', which matches nothing "
        "in the model\n"
    )


def test_a_controller_after_sizing_needs_a_stated_division(tmp_path, capsys):
    source = tmp_path / "controller.yaml"
    source.write_text(
        """
physical: {A: {attrs.kind: metro}, B: {attrs.kind: metro}}
network:
  nodes:
    A: {location: A, attrs.role: pop}
    B: {location: B, attrs.role: pop}
  links:
    ab: {ends: [A, B], metric: 1, capacity: 1, attrs.kind: inter_metro_corridor}
demands: {default: {demands: {d: {source: A, destination: B, rate: 1}}}}
recipe:
  - sizing: {}
  - add:
      domains:
        net:
          nodes: '**'
          forwarding: {routing: centralized_te, admission: controlled}
""",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit):
        main(["check", str(source), "--json"])
    (issue,) = json.loads(capsys.readouterr().out)["issues"]
    assert "domain 'net' has routing 'centralized_te'" in issue["message"]
    assert "split_over_pops: even" in issue["message"]

    # The check comes after the last step. It still refuses the entry in the file.
    with pytest.raises(InputError) as refused:
        file = read_study_file(source, output_dir=tmp_path)
        file.preview(next(iter(file.jobs)))
    (issue,) = refused.value.issues
    assert "domain 'net' has routing 'centralized_te'" in issue["message"]
    assert issue["places"][-1]["source"] == str(source)
    assert issue["places"][-1]["key_path"][:1] == ["recipe"]
    with pytest.raises(SystemExit):
        main(["run", str(source), "--output-dir", str(tmp_path / "refused")])
    (record,) = (tmp_path / "refused").rglob("*.run.json")
    assert read_run(record).status == "refused"

    source.write_text(
        source.read_text().replace("sizing: {}", "sizing: {split_over_pops: $split}")
        + "study: {vars: {split: [even, by_metric]}}\n"
    )
    main(["run", str(source), "--output-dir", str(tmp_path / "out")])
    found = {}
    for run in map(read_run, (tmp_path / "out").rglob("*.run.json")):
        steps = run_view(run, detail=True)["provenance"]["build"]["steps"]
        found[run.coordinates["split"]] = steps[0]["assumptions"]
    assert found == {s: {"split_over_pops": s} for s in ("even", "by_metric")}


def test_preview_build_and_case_inspection_share_checked_values(tmp_path):
    source = tmp_path / "сеть.yaml"
    source.write_bytes(DIAMOND.read_bytes())
    step = tmp_path / "metro.yaml"
    step.write_text("physical: {A: {attrs.kind: metro}}\n", encoding="utf-8")
    recipe = tmp_path / "metro.yml"
    recipe.write_text(
        source.read_text() + "recipe:\n  - geography: {file: metro.yaml}\n",
        encoding="utf-8",
    )
    plain = _call(tmp_path, 0, "check", "check", source, "--json")
    assert "healthy" in {q["name"] for q in plain["data"]["questions"]}
    grants = ("--input", source, "--input", step)
    for permitted, missing in (((), step), (grants[:2], step)):
        refused = _call(tmp_path, 2, "check", "check", recipe, *permitted, "--json")
        assert refused["data"] is None
        issue = refused["issues"][0]
        assert issue["rule"] == "input-access"
        assert issue["places"][-1]["source"] == str(missing)
    checked = _call(tmp_path, 0, "check", "check", recipe, *grants, "--json")
    assert "healthy" in {q["name"] for q in checked["data"]["questions"]}
    nodes = checked["data"]["topology"]["nodes"]
    assert {node["address"] for node in nodes} >= {"A", "D"}
    assert sorted(tmp_path.iterdir()) == sorted((source, step, recipe))
    out = tmp_path / "out"
    built = _call(
        tmp_path,
        0,
        "build",
        "--json",
        "-v",
        "build",
        recipe,
        *grants,
        "--output-dir",
        out,
    )
    (row,) = built["data"]["rows"]
    path = out / "metro.run.json"
    assert (row["row"], row["status"], row["output"]) == (
        "metro",
        "completed",
        str(path),
    )
    selected = _call(
        tmp_path,
        0,
        "inspect",
        "inspect",
        path,
        "--question",
        "/healthy",
        "--case",
        0,
        "--json",
    )["data"]
    assert selected["content_sha256"] == row["content_sha256"]
    (demand,) = selected["case"]["demands"]["value"]
    assert demand["delivered"] == {"exact": "10/1", "approx": 10, "unit": "Gb/s"}


def test_refused_run_and_invalid_artifact_have_different_exit_status(tmp_path):
    source = tmp_path / "invalid.yaml"
    source.write_text(DIAMOND.read_text().replace("capacity: 11", "capacity: -1", 1))
    failed = _call(
        tmp_path, 1, "run", "run", source, "--output-dir", tmp_path, "--json"
    )
    (row,) = failed["data"]["rows"]
    assert row["status"] == "refused"
    assert failed["issues"][0]["places"][0]["source"] == str(source)
    path = tmp_path / "invalid.run.json"
    opened = _call(tmp_path, 0, "inspect", "inspect", path, "--json")
    assert opened["data"]["content_sha256"] == row["content_sha256"]
    assert opened["data"]["status"] == "refused"
    (tmp_path / "--json").write_bytes(path.read_bytes())
    literal = subprocess.run(
        [sys.executable, "-B", "-m", "netlab.cli", "--json", "inspect", "--", "--json"],
        cwd=tmp_path,
        capture_output=True,
        timeout=60,
    )
    assert literal.returncode == 0, literal.stderr
    assert json.loads(literal.stdout)["data"]["status"] == "refused"
    path.write_text('{"schema":"netlab-run/8"}')
    assert _call(tmp_path, 2, "inspect", "inspect", path, "--json")["data"] is None


@pytest.mark.timeout(120)
def test_compare_uses_independent_pin_and_rejects_duplicate_rows(tmp_path):
    sources = [tmp_path / f"{row}.yaml" for row in ("baseline", "variant")]
    template = DIAMOND.read_text()
    sources[0].write_text(template, encoding="utf-8")
    sources[1].write_text(template.replace("rate: 10", "rate: 11"), encoding="utf-8")
    report = {
        "metrics": ["delivered"],
        "placement": "healthy",
        "axis": "design",
        "baseline": "baseline",
        "claims": {
            "gain": {
                "variant": "variant",
                "metric": "delivered",
                "normalization": "difference",
            }
        },
        "family": ["gain"],
        "significance": 0.05,
    }
    jobs = [
        ModelJob(
            source.stem,
            source,
            source.with_suffix(".run.json"),
            coordinates={"design": source.stem, "replica": 2**53 + 1},
            **readings(report),
        )
        for source in sources
    ]
    batch = run_jobs(jobs, report=report)
    assert batch.study is not None
    plan = tmp_path / "study.json"
    digest = write_plan(plan, batch.study)
    assert digest == hashlib.sha256(plan.read_bytes()).hexdigest()
    left, right = (job.output for job in jobs)
    options = (
        "--json",
        "--plan-sha256",
        digest,
        "--input",
        sources[0],
        "--input",
        sources[1],
    )
    checked = _call(tmp_path, 0, "compare", "compare", plan, right, left, *options)
    rows = checked["data"]["rows"]
    assert [row["row"] for row in rows] == ["baseline", "variant"]
    assert checked["data"]["rows"][0]["coordinates"]["replica"] == {
        "type": "int",
        "value": "9007199254740993",
    }
    claim = checked["data"]["claims"]["gain"]
    assert (claim["estimate"], claim["p"], claim["p_adj"]) == (1, None, None)
    duplicate = _call(tmp_path, 2, "compare", "compare", plan, left, left, *options)
    assert duplicate["data"] is None
    assert "duplicate row name" in duplicate["issues"][0]["message"]
    changed = json.loads(plan.read_bytes())
    changed["report"]["placement"] = "cut"
    plan.write_text(json.dumps(changed), encoding="utf-8")
    unpinned = _call(tmp_path, 2, "compare", "compare", plan, left, right, *options)
    assert unpinned["data"] is None
