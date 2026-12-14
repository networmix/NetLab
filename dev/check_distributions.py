"""Check the built NetLab distributions from an isolated wheel installation."""

import argparse
import ast
import json
import os
import subprocess
import sys
import sysconfig
from collections.abc import Iterator
from importlib import import_module
from importlib.metadata import PackageNotFoundError, distribution
from importlib.util import find_spec
from pathlib import Path
from tarfile import open as open_tar
from tempfile import TemporaryDirectory
from zipfile import ZipFile

CHECKOUT = Path(__file__).resolve().parents[1]
MODELS = CHECKOUT / "tests/data/models"
UI_PACKAGE = Path("ui/netlab_ui")


def package_inventory(directory: Path) -> set[str]:
    inventory = set()
    for path in directory.rglob("*"):
        relative = path.relative_to(directory)
        if (
            "__pycache__" in relative.parts
            or path.suffix in {".pyc", ".pyo"}
            or path.name == ".DS_Store"
        ):
            continue
        if path.is_file():
            inventory.add(relative.as_posix())
    assert inventory, f"No package files in {directory}"
    return inventory


def check_archives(dist: Path) -> None:
    packages = (
        (Path("netlab"), "cli.py", {"ui", "netlab_ui"}),
        (UI_PACKAGE, "__main__.py", {"netlab"}),
    )
    for directory, entrypoint, foreign in packages:
        package = directory.name
        expected = package_inventory(CHECKOUT / directory)
        required = {"__init__.py", entrypoint}
        assert required <= expected, (directory, sorted(required - expected))
        if directory == UI_PACKAGE:
            for group in ("static/", "examples/"):
                assert any(name.startswith(group) for name in expected), (
                    f"No package files in {directory}/{group}"
                )

        (wheel,) = dist.glob(f"{package}-*.whl")
        (sdist,) = dist.glob(f"{package}-*.tar.gz")
        with ZipFile(wheel) as archive:
            wheel_members = [
                (entry.filename, entry.is_dir()) for entry in archive.infolist()
            ]
        with open_tar(sdist) as archive:
            source_members = [
                (entry.name.partition("/")[2], entry.isdir()) for entry in archive
            ]

        prefix = package + "/"
        for path, members in ((wheel, wheel_members), (sdist, source_members)):
            leaked = sorted(
                name for name, _ in members if name.split("/", 1)[0] in foreign
            )
            assert not leaked, (path, leaked)
            actual = {
                name.removeprefix(prefix)
                for name, is_dir in members
                if not is_dir and name.startswith(prefix)
            }
            assert actual == expected, (
                f"{path}: missing {sorted(expected - actual)}, "
                f"unexpected {sorted(actual - expected)}"
            )


def check_installed(name: str, package: str, dist: Path) -> None:
    (wheel,) = dist.glob(f"{package}-*.whl")
    installed = distribution(name)
    source = json.loads(installed.read_text("direct_url.json") or "{}")
    assert source.get("url") == wheel.as_uri() and "archive_info" in source, source
    spec = find_spec(package)
    assert spec is not None and spec.origin is not None, package
    origin = Path(spec.origin).resolve()
    assert origin.is_relative_to(Path(sys.prefix).resolve()), origin
    installed_init = installed.locate_file(f"{package}/__init__.py")
    assert isinstance(installed_init, Path), installed_init
    assert origin == installed_init.resolve(), origin


def literal_import(node: ast.AST) -> str | None:
    if not isinstance(node, ast.Call) or not node.args:
        return None
    name = node.func.id if isinstance(node.func, ast.Name) else None
    if isinstance(node.func, ast.Attribute):
        name = node.func.attr
    argument = node.args[0]
    if name in {"import_module", "__import__"} and isinstance(argument, ast.Constant):
        return argument.value if isinstance(argument.value, str) else None
    return None


def module_references(path: Path, *, ui: bool) -> Iterator[tuple[int, str, str | None]]:
    """Find imports and qualified names used through module aliases."""
    nodes = list(ast.walk(ast.parse(path.read_bytes(), filename=str(path))))
    aliases: dict[str, str] = {}
    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                aliases[alias.asname or root] = alias.name if alias.asname else root
                yield node.lineno, alias.name, None
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            for alias in node.names:
                if (node.module, alias.name) == ("netlab", "views"):
                    aliases[alias.asname or alias.name] = "netlab.views"
                yield node.lineno, node.module, alias.name
        elif isinstance(node, ast.Assign) and (module := literal_import(node.value)):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    aliases[target.id] = module
        elif isinstance(node, ast.Call) and (module := literal_import(node)):
            yield node.lineno, module, None

    for node in nodes:
        if not isinstance(node, ast.Attribute):
            continue
        if ui and node.attr == "_record" and isinstance(node.ctx, ast.Load):
            raise AssertionError(f"{path}:{node.lineno}: use public Run accessors")
        module = literal_import(node.value)
        if isinstance(node.value, ast.Name):
            module = aliases.get(node.value.id)
        elif isinstance(node.value, ast.Attribute) and node.value.attr == "views":
            owner = node.value.value
            if isinstance(owner, ast.Name) and aliases.get(owner.id) == "netlab":
                module = "netlab.views"
        if module:
            yield node.lineno, module, node.attr


def check_public_boundary() -> None:
    sdk = import_module("netlab")
    model = import_module("netlab_model")
    views = import_module("netlab.views")
    public = {
        "netlab": {*sdk.__all__, "views"},
        "netlab_model": set(model.__all__),
        "netlab.views": {name for name in vars(views) if not name.startswith("_")},
    }
    packages = (("netlab", "netlab"), ("netlab-ui", "netlab_ui"))
    for distribution_name, package in packages:
        installed = distribution(distribution_name)
        files = installed.files
        assert files, f"No installed file inventory for {distribution_name}"
        for file in files:
            if file.parts[0] != package or file.suffix != ".py":
                continue
            references = module_references(
                Path(file.locate()), ui=package == "netlab_ui"
            )
            for line, module, member in references:
                root = module.split(".", 1)[0]
                reference = f"{module}.{member}" if member else module
                location = f"{file}:{line}: {reference}"
                if package == "netlab":
                    assert root != "netlab_ui", location
                elif module in public:
                    assert member is None or member in public[module], location
                elif root in sys.stdlib_module_names:
                    assert (module, member) != ("sys", "path"), location
                else:
                    assert root == "netlab_ui", location


def command(
    script: str, *args: str, cwd: Path, expected: int = 0
) -> subprocess.CompletedProcess[str]:
    executable = Path(sysconfig.get_path("scripts")) / script
    env = os.environ.copy()
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONPATH", None)
    result = subprocess.run(
        [str(executable), *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == expected, (result.args, result.stdout, result.stderr)
    return result


def check_run(work: Path, model: str, question: str, *, missing_sim: bool = False):
    result = command(
        "netlab",
        "run",
        str(MODELS / f"{model}.yaml"),
        "--question",
        question,
        "--output-dir",
        "out",
        cwd=work,
        expected=1 if missing_sim else 0,
    )
    if missing_sim:
        assert "netlab[sim]" in result.stderr, result.stderr

    from netlab import read_run

    output = work / "out"
    files = set(output.iterdir())
    record = read_run(output / f"{model}.run.json")
    assert set(output.iterdir()) == files, "Reopening created output files"
    eager = {
        "ngraph.frontend",
        "netgraph_core",
        "netlab_sim.frontend",
        "netlab_topogen",
        "netlab.visualize",
    }.intersection(sys.modules)
    assert not eager, f"Read-only process imported {sorted(eager)}"
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("core", "ui", "sim"))
    parser.add_argument("dist", type=Path)
    args = parser.parse_args()
    dist = args.dist.resolve()

    check_installed("netlab", "netlab", dist)
    for name in ("networkx", "cairosvg"):
        assert find_spec(name) is None, f"Unexpected rendering dependency: {name}"
    if args.stage != "sim":
        assert find_spec("netlab_sim") is None, "Simulator was installed by default"

    with TemporaryDirectory() as directory:
        work = Path(directory)
        if args.stage == "core":
            check_archives(dist)
            try:
                distribution("netlab-ui")
            except PackageNotFoundError:
                pass
            else:
                raise AssertionError("Core installed the NetLab UI distribution")
            assert find_spec("netlab_ui") is None, "Core installed the UI package"
            assert not (Path(sysconfig.get_path("scripts")) / "netlab-ui").exists()
            completed = check_run(work, "placement_diamond", "healthy")
            assert completed.status == "completed", completed.issues
            (case,) = completed["healthy"].cases
            delivered = case.delivered["d"]
            assert (delivered.amount, delivered.unit) == (10, "Gb/s"), delivered
            refused = check_run(work, "timed_outage", "timed", missing_sim=True)
            assert refused.status == "refused", refused.issues
            assert [issue["rule"] for issue in refused.issues] == ["missing-sim"]
        else:
            check_installed("netlab-ui", "netlab_ui", dist)
            if args.stage == "ui":
                check_public_boundary()
                installed = distribution("netlab-ui")
                for name in package_inventory(CHECKOUT / UI_PACKAGE):
                    installed_file = installed.locate_file(f"{UI_PACKAGE.name}/{name}")
                    assert isinstance(installed_file, Path), name
                    assert installed_file.is_file(), name
                help_text = command("netlab-ui", "--help", cwd=work).stdout
                assert "usage: netlab-ui" in help_text, help_text
                assets = import_module("netlab_ui.server").load_assets()
                mime, icon = assets["/static/netlab.svg"]
                assert mime == "image/svg+xml" and icon
            else:
                assert find_spec("netlab_sim") is not None, "UI sim extra omitted Sim"
                completed = check_run(work, "timed_outage", "timed")
                assert completed.status == "completed", completed.issues
                (study,) = completed["timed"].time_studies
                (timed,) = study.runs
                assert tuple((t.amount, t.unit) for t in timed.covered) == (
                    (0, "s"),
                    (4, "s"),
                )
                lost, convergence = timed.lost, timed.convergence
                assert lost is not None
                assert (lost.amount, lost.unit) == (4, ("Gb/s", "s")), lost
                assert convergence is not None
                assert (convergence.amount, convergence.unit) == (3, "s"), convergence
    print(f"Verified installed distributions ({args.stage})")


if __name__ == "__main__":
    main()
