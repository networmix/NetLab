"""The public surface: what NetLab exposes, how it names it and what it refuses."""

import ast
import importlib
import json
import logging
import re
import sys
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from types import SimpleNamespace

import pytest

import netlab.autoresearch.cli as research_cli
from netlab import ModelJob, artifacts, pipeline, read_run, run_jobs
from netlab.artifacts import package_versions
from netlab.cli import main
from netlab.log_config import configure_from_env, set_global_log_level
from netlab.metrics.bandwidth import DeliveryObservation, bandwidth_availability

DIAMOND = Path(__file__).parent / "data/models/placement_diamond.yaml"


@pytest.mark.parametrize(
    ("module", "name"),
    [
        ("netlab.log_config", "get_logger"),
        ("netlab.artifacts", "ensure_run_identity"),
        ("netlab.artifacts", "cache_path"),
        ("netlab.artifacts", "cache_matches"),
        ("netlab.artifacts", "record_cache"),
        ("netlab.visualize", "GraphVisualizer.render_svg_split"),
        ("netlab.visualize", "GraphVisualizer.split_disconnected_components"),
        ("netlab.visualize", "layout_column"),
        ("netlab.visualize", "layout_grid"),
        ("netlab.visualize", "merge_layouts"),
        ("netlab.run_record", "lookup_run_record"),
        ("netlab.run_record", "check_observations"),
        ("netlab.pipeline", "run_pipeline"),
        ("netlab.simulation", "run_model"),
        ("netlab.metrics.bandwidth", "area_gain_by_mode"),
        ("netlab.metrics.bandwidth", "bandwidth_share"),
        ("netlab.metrics.model", "bound_availability"),
        ("netlab.metrics.model", "delay_within"),
        ("netlab.metrics.model", "delay_worst_case"),
        ("netlab.metrics.model", "scale_at_probability"),
        ("netlab.metrics.model", "disconnected_pairs"),
        ("netlab.metrics.paired", "paired_t"),
        ("netlab.metrics.cost_rates", "cost_power_per_gigabit"),
    ],
)
def test_uncalled_utilities_are_gone(module, name):
    owner, _, attribute = name.rpartition(".")
    target = importlib.import_module(module)
    for part in filter(None, owner.split(".")):
        target = getattr(target, part)
    assert not hasattr(target, attribute)


def test_availability_has_no_time_share_basis():
    # One of the two draws delivers all 10 units. The event share at
    # full delivery is 1/2, regardless of how long each outage lasts.
    draws = [DeliveryObservation(0), DeliveryObservation(10)]
    curve = bandwidth_availability(draws, 10)
    assert (curve.event_shares, curve.bw_at(0.5)) == ((1.0, 0.5), 1.0)
    for removed in ("at", "basis", "weight_total"):
        assert not hasattr(curve, removed)
    with pytest.raises(TypeError, match="weight_total"):
        bandwidth_availability(draws, 10, weight_total=False)  # type: ignore[call-arg]


@pytest.mark.parametrize("level", ["EROR", "", True, 1.5, None])
def test_a_log_level_that_is_not_one_is_refused(level):
    with pytest.raises(ValueError, match="log level"):
        set_global_log_level(level)  # type: ignore[arg-type]


def test_every_standard_level_name_and_its_number_set_the_same_level():
    netlab = logging.getLogger("netlab")
    level = netlab.level
    try:
        for name in ("CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG", "NOTSET"):
            for given in (name, name.lower(), getattr(logging, name)):
                set_global_log_level(given)
                assert netlab.level == getattr(logging, name)
    finally:
        netlab.setLevel(level)


def test_the_environment_log_level_is_refused_by_its_name(
    monkeypatch, capsys, tmp_path
):
    monkeypatch.setenv("NETLAB_LOG_LEVEL", "EROR")
    with pytest.raises(ValueError, match="NETLAB_LOG_LEVEL 'EROR' is not one of"):
        configure_from_env()
    with pytest.raises(SystemExit):
        main(["run", str(DIAMOND), "--output-dir", str(tmp_path)])
    assert not any(tmp_path.iterdir())
    assert "NETLAB_LOG_LEVEL 'EROR' is not one of" in capsys.readouterr().err
    netlab = logging.getLogger("netlab")
    level = netlab.level
    try:
        monkeypatch.setenv("NETLAB_LOG_LEVEL", "warning")
        configure_from_env()
        assert netlab.level == logging.WARNING
    finally:
        netlab.setLevel(level)


def test_research_commands_reach_their_handlers_directly(monkeypatch, tmp_path):
    called = []

    def handler(args):
        called.append(args)

    monkeypatch.setattr(research_cli, "autoresearch_init", handler)
    main(["autoresearch", "init", str(DIAMOND), "--output", str(tmp_path / "p")])
    (args,) = called
    assert args.func is handler


class _Installed:
    """A distribution's metadata with a version and no install source."""

    def __init__(self, version: str) -> None:
        self.version = version

    def read_text(self, name: str) -> None:
        return None


def _installed(monkeypatch, versions: dict[str, str]) -> None:
    def distribution(name: str) -> _Installed:
        if name not in versions:
            raise PackageNotFoundError(name)
        return _Installed(versions[name])

    monkeypatch.setattr(artifacts, "distribution", distribution)


def test_resume_identities_follow_the_installed_simulator(monkeypatch, tmp_path):
    from netlab.autoresearch.experiment_log import ExperimentLog
    from netlab.autoresearch.project import bind_log

    base = {
        "netlab": "1",
        "netlab-model": "2",
        "netlab-topogen": "3",
        "ngraph": "4",
        "netgraph-core": "5",
    }
    _installed(monkeypatch, base)
    assert package_versions() == {name: {"version": v} for name, v in base.items()}
    _installed(monkeypatch, {**base, "netlab-sim": "0.2"})
    assert package_versions()["netlab-sim"] == {"version": "0.2"}
    # A research log begun with one Sim continues only with that Sim.
    log, project = ExperimentLog(tmp_path), SimpleNamespace(inputs={}, config={})
    bind_log(log, project, {})  # type: ignore[arg-type]
    bind_log(log, project, {})  # type: ignore[arg-type]
    for sim, change in (("0.3", "0.2 -> 0.3"), (None, "0.2 -> not installed")):
        _installed(monkeypatch, base if sim is None else {**base, "netlab-sim": sim})
        with pytest.raises(ValueError, match=f"netlab-sim {re.escape(change)}"):
            bind_log(log, project, {})  # type: ignore[arg-type]


def test_model_questions_reads_the_start_once_and_uses_the_returned_model(monkeypatch):
    import netlab_model as nm
    import netlab_topogen

    read_model = nm.read_model
    result = nm.build_model({"questions": {"planned": {"type": "placement"}}})
    opened = []

    def read(path):
        model = read_model(path)
        opened.append((path, model))
        return model

    def unexpected_build(*args, **kwargs):
        pytest.fail("the question probe rebuilt a validated model")

    def run(recipe, *, steps, start):
        assert opened and start is opened[0][1]
        return result, []

    monkeypatch.setattr(nm, "read_model", read)
    monkeypatch.setattr(nm, "build_model", unexpected_build)
    monkeypatch.setattr(netlab_topogen, "run", run)
    assert pipeline._model_questions(
        DIAMOND, ({"step": {}},), {}, selectors=("/planned",)
    ) == {"/planned": "placement"}
    assert [path for path, _ in opened] == [DIAMOND]


@pytest.mark.parametrize("from_file", [False, True], ids=["mapping", "file"])
@pytest.mark.parametrize("entry_point", ["build", "questions"])
def test_recipe_releases_the_start_model_after_replacing_it(
    tmp_path, from_file, entry_point
):
    import netlab_model as nm
    from netlab_topogen import Step

    start = DIAMOND if from_file else nm.model_document(nm.read_model(DIAMOND))
    initial = []
    counts = []

    def change(model, /, *, capacity):
        if not initial:
            initial.append(model)
        document = nm.model_document(model)
        document["network"]["links"]["ab"]["capacity"] = capacity
        return nm.build_model(document)

    def observe(model):
        # Keep one test-owned reference and compare its count after the caller
        # returns. This also works when public columns return fresh views.
        counts.append(sys.getrefcount(initial[0]))
        assert nm.model_document(model)["network"]["links"]["ab"]["capacity"] == 30
        return model

    steps = {
        "change": Step(change, writes=("network.links",)),
        "observe": Step(observe),
    }
    recipe = (
        {"change": {"capacity": 20}},
        {"change": {"capacity": 30}},
        {"observe": {}},
    )
    if entry_point == "questions":
        assert pipeline._model_questions(start, recipe, steps) == {
            "healthy": "placement",
            "cut": "placement",
            "stale": "placement",
        }
    else:
        job = ModelJob("life", start, tmp_path / "life.json")
        document, error, *_ = pipeline._build_document(job, recipe, steps, ())
        assert error is None
        assert document["network"]["links"]["ab"]["capacity"] == 30
    assert counts == [sys.getrefcount(initial[0])]


def _private_members() -> frozenset[str]:
    """Each private member name of NetLab-Model's types and of objects it builds."""
    import netlab_model as nm

    model = nm.read_model(DIAMOND)
    objects = [
        model,
        model.links,
        model.questions,
        nm.read_document(DIAMOND.read_bytes(), name=str(DIAMOND)),
    ]
    owners = [
        owner
        for owner in vars(nm).values()
        if isinstance(owner, type) and owner.__module__.startswith("netlab_model")
    ]
    names = {
        name
        for owner in owners
        for name in (
            *vars(owner),
            *getattr(owner, "__annotations__", {}),
            *getattr(owner, "__slots__", ()),
        )
    }
    names.update(name for item in objects for name in dir(item))
    return frozenset(
        name for name in names if name.startswith("_") and not name.startswith("__")
    )


def _private_uses(source: str, members: frozenset[str]) -> list[int]:
    """Lines that import a private part of NetLab-Model or Core, or read a private member."""
    packages = ("netlab_model", "netgraph_core", "_netgraph_core")

    def private(module: str) -> bool:
        parts = module.split(".")
        return parts[0] in packages and any(part.startswith("_") for part in parts)

    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom) and node.module:
            if private(node.module) or (
                node.module.split(".")[0] in packages
                and any(alias.name.startswith("_") for alias in node.names)
            ):
                found.append(node.lineno)
        elif isinstance(node, ast.Import):
            if any(private(alias.name) for alias in node.names):
                found.append(node.lineno)
        elif (
            isinstance(node, ast.Attribute)
            and node.attr in members
            and not (
                isinstance(node.value, ast.Name) and node.value.id in ("self", "cls")
            )
        ):
            found.append(node.lineno)
    return found


_PRIVATE_TEXT = re.compile(r"netlab_model\._|_netgraph_core|reportPrivateUsage")


def test_netlab_reads_no_private_part_of_the_module_or_core():
    # The model's sources, places and failure policies, the results' sources
    # and Core's files are public operations; no NetLab file reaches past them.
    members = _private_members()
    for probe in (
        "from netlab_model import _model",
        "from netlab_model._model import Model",
        "import netlab_model._model",
        "import _netgraph_core",
        "plans = model._maintenance_plans",
        "rows = table._model",
    ):
        assert _private_uses(probe, members) == [1], probe
    assert _private_uses("self._model = model", members) == []
    # Any spelling of a private NetLab-Model module, also in shell-embedded
    # Python, which the parse above does not reach.
    for line in (
        "read_view = netlab_model._view.view_digest",
        "from netlab_model._view import view_digest",
        "import _netgraph_core",
        "# pyright: reportPrivateUsage=false",
    ):
        assert _PRIVATE_TEXT.search(line), line
    root = Path(__file__).resolve().parents[1]
    files = [
        *(root / "netlab").rglob("*.py"),
        *(root / "experiments").rglob("*.py"),
        *(root / "dev").glob("*.py"),
    ]
    found = [
        f"{path.relative_to(root)}:{number}"
        for path in files
        for number in _private_uses(path.read_text(), members)
    ]
    found += [
        f"{path.relative_to(root)}:{number}"
        for path in (*files, root / "dev/check_ngraph_integration.sh")
        for number, line in enumerate(path.read_text().splitlines(), 1)
        if _PRIVATE_TEXT.search(line)
    ]
    assert found == []


def test_core_files_come_from_core_and_a_foreign_file_is_refused(monkeypatch):
    import netgraph_core

    from netlab import artifacts

    modules = ("netgraph_core",)
    package, extension = netgraph_core.import_files()
    files = artifacts._import_files("netgraph-core", modules)
    assert files == [(package, (package.parent,)), (extension, ())]
    identity = artifacts._installed_identity("netgraph-core", modules)
    assert identity["record_sha256"] and "reuse_refusal" not in identity
    foreign = Path(artifacts.__file__).resolve()
    monkeypatch.setattr(netgraph_core, "import_files", lambda: (package, foreign))
    identity = artifacts._installed_identity("netgraph-core", modules)
    assert identity["reuse_refusal"] == f"{foreign}: missing from RECORD"


def test_a_record_names_no_unit_in_its_fields(tmp_path):
    job = ModelJob(
        "row", DIAMOND, tmp_path / "row.json", names=("healthy",), workers=1, timeout=60
    )
    returned = run_jobs([job])["row"]
    checked = read_run(job.output)
    assert checked.status == returned.status == "completed", checked.issues
    assert checked["healthy"].cases[0].delivered["d"].amount == 10
    record = json.loads(job.output.read_text(encoding="utf-8"))
    keys = set()

    def walk(value):
        if isinstance(value, dict):
            keys.update(value)
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(record)
    assert not {key for key in keys if key.endswith(("_s", "_ms", "_km", "gbps"))}
    assert record["settings"]["timeout"] == 60
    assert record["duration"] >= record["questions"][0]["duration"] >= 0
