"""The public surface: what NetLab exposes, how it names it and what it refuses."""

import ast
import json
import logging
import re
import sys
from importlib import import_module
from pathlib import Path

import pytest

from netlab import ModelJob, pipeline, read_run, run_jobs
from netlab.cli import main
from netlab.log_config import configure_from_env, set_global_log_level
from netlab.metrics.bandwidth import DeliveryObservation, bandwidth_availability

DIAMOND = Path(__file__).parent / "data/models/placement_diamond.yaml"


def test_availability_counts_each_draw_once():
    # One of the two draws delivers all 10 units. The event share at
    # full delivery is 1/2, regardless of how long each outage lasts.
    draws = [DeliveryObservation(0), DeliveryObservation(10)]
    curve = bandwidth_availability(draws, 10)
    assert (curve.event_shares, curve.bw_at(0.5)) == ((1.0, 0.5), 1.0)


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


@pytest.mark.parametrize("from_file", [False, True], ids=["mapping", "file"])
def test_recipe_releases_the_start_model_after_replacing_it(tmp_path, from_file):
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
    job = ModelJob("life", start, tmp_path / "life.json")
    document, error, *_ = pipeline._build_document(job, recipe, steps, ())
    assert error is None, error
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
    """Lines that import a private part of a dependency, or read a private member."""
    packages = (
        "netlab_model",
        "netgraph_core",
        "_netgraph_core",
        "netlab_topogen",
        "ngraph",
        "netlab_sim",
    )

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


_PRIVATE_TEXT = re.compile(
    r"(?:netlab_model|netlab_topogen|netlab_sim|ngraph|netgraph_core)\._|_netgraph_core|reportPrivateUsage"
)


def test_netlab_reads_no_private_part_of_dependencies():
    # The model's sources, places and failure policies, the results' sources
    # and Core's files are public operations; no NetLab file reaches past them.
    members = _private_members()
    for probe in (
        "from netlab_model import _model",
        "from netlab_model._model import Model",
        "import netlab_model._model",
        "from netlab_topogen._recipe import run",
        "import ngraph._engine",
        "from netlab_sim import _private",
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


def _closed_uses(source: str) -> list[int]:
    """Lines of one file that take from NetLab or its packages what is not public.

    A private attribute passes only if the file itself defines the name, whatever
    object it is read from. A name that is put together at run time is not seen, nor
    is a name without an underscore that is read as an attribute of a module.
    """
    packages = ("netlab", "netlab_model", "netlab_topogen", "netlab_sim", "ngraph")
    packages += ("netgraph_core", "_netgraph_core")
    nodes = list(ast.walk(ast.parse(source)))
    own = {"_exit"}  # of os
    own |= {node.name for node in nodes if isinstance(node, ast.FunctionDef)}
    for node in nodes:
        match node:
            case ast.Name(id=name, ctx=ast.Store()):
                own.add(name)
            case ast.Attribute(ast.Name("self"), name, ast.Store()):
                own.add(name)

    def closed(module: str, name: str = "") -> bool:
        if module.split(".")[0] not in packages:
            return False
        if "._" in f".{module}.{name}":
            return True
        public = getattr(import_module(module), "__all__", None)
        return bool(name) and public is not None and name not in public

    def private(name: str) -> bool:
        return name.startswith("_") and not name.endswith("__") and name not in own

    def taken(node: ast.AST) -> bool:
        match node:
            case ast.ImportFrom(module=str(module), names=names, level=0):
                return any(closed(module, one.name) for one in names)
            case ast.Import(names):
                parts = [one.name.rpartition(".") for one in names]
                return any(closed(a or b, b if a else "") for a, _, b in parts)
            case ast.Call(ast.Name("import_module"), [ast.Constant(str(module))]):
                return closed(module)
            case ast.Call(ast.Name("getattr"), [_, ast.Constant(str(name)), *_]):
                return private(name)
            case ast.Attribute(attr=name):
                return private(name)
        return False

    return [node.lineno for node in nodes if taken(node)]


def test_the_local_ui_takes_only_public_names():
    for probe in (
        "from netlab import _diff",
        "from netlab._diff import diff",
        "from netlab.views import _exact as show",
        "from netlab import run_record",
        "import netlab._diff",
        "import netlab.run_record as records",
        'views = import_module("netlab._diff")',
        "rows = run._record",
        'rows = getattr(run, "_record", None)',
        "import _netgraph_core",
    ):
        assert _closed_uses(probe) == [1], probe
    for probe in (
        "from netlab import read_run",
        "self._rows = own._rows",
        "class State:\n    _count = 2\n    def count(self): return self._count",
    ):
        assert _closed_uses(probe) == [], probe
    root = Path(__file__).resolve().parents[1]
    files = sorted((root / "netlab_ui").rglob("*.py"))
    assert (
        files
        and [
            f"{path.relative_to(root)}:{line}"
            for path in files
            for line in _closed_uses(path.read_text())
        ]
        == []
    )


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
