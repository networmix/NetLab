"""Check the NetLab archives and isolated wheel installation."""

import argparse
import ast
import json
import os
import subprocess
import sys
import sysconfig
from collections.abc import Iterator
from importlib import import_module
from importlib.metadata import Distribution, PackageNotFoundError, distribution
from importlib.util import find_spec
from inspect import Parameter, signature
from pathlib import Path
from tarfile import open as open_tar
from tempfile import TemporaryDirectory
from zipfile import ZipFile

CHECKOUT = Path(__file__).resolve().parents[1]
MODELS = CHECKOUT / "tests/data/models"
LICENSES = (
    "LICENSE",
    "ui/cities/LICENSE.txt",
    "ui/editor/licenses/THIRD-PARTY.txt",
)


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


def check_archives(wheel: Path, sdist: Path) -> None:
    with ZipFile(wheel) as binary, open_tar(sdist) as source:
        wheel_members = {
            entry.filename for entry in binary.infolist() if not entry.is_dir()
        }
        source_members = {
            entry.name.partition("/")[2]: entry for entry in source if entry.isfile()
        }
        assert not any(name.startswith("ui/") for name in wheel_members)
        assert not any(
            name.startswith(("tests/", "ui/tests/")) for name in source_members
        )
        assert "ui/pyproject.toml" not in source_members
        for path, members in ((wheel, wheel_members), (sdist, source_members)):
            retired = sorted(
                name for name in members if name.startswith("netlab_ui/static/next/")
            )
            assert not retired, f"{path}: retired UI assets {retired}"

        for package, launcher in (("netlab", "cli.py"), ("netlab_ui", "_launch.py")):
            expected = package_inventory(CHECKOUT / package)
            required = {"__init__.py", launcher}
            assert required <= expected, (package, sorted(required - expected))
            if package == "netlab_ui":
                for group in ("static/", "examples/"):
                    assert any(name.startswith(group) for name in expected), (
                        f"No package files in {package}/{group}"
                    )
            prefix = package + "/"
            for path, members in ((wheel, wheel_members), (sdist, source_members)):
                actual = {
                    name.removeprefix(prefix)
                    for name in members
                    if name.startswith(prefix)
                }
                assert actual == expected, (
                    f"{path}: missing {sorted(expected - actual)}, "
                    f"unexpected {sorted(actual - expected)}"
                )

        (metadata,) = (
            name for name in wheel_members if name.endswith(".dist-info/METADATA")
        )
        metadata_prefix = metadata.removesuffix("METADATA")
        package_prefixes = ("netlab/", "netlab_ui/")
        extra = sorted(
            name
            for name in wheel_members
            if not name.startswith((*package_prefixes, metadata_prefix))
        )
        assert not extra, f"{wheel}: unexpected files {extra}"
        license_prefix = metadata_prefix + "licenses/"
        assert {
            name.removeprefix(license_prefix)
            for name in wheel_members
            if name.startswith(license_prefix)
        } == set(LICENSES)

        for name in wheel_members:
            if name.startswith((*package_prefixes, license_prefix)):
                relative = name.removeprefix(license_prefix)
                expected_bytes = (CHECKOUT / relative).read_bytes()
                assert binary.read(name) == expected_bytes, (wheel, name)
                file = source.extractfile(source_members[relative])
                assert file is not None, (sdist, relative)
                with file:
                    assert file.read() == expected_bytes, (sdist, relative)


def check_installed(installed: Distribution, wheel: Path) -> None:
    source = json.loads(installed.read_text("direct_url.json") or "{}")
    assert source.get("url") == wheel.as_uri() and "archive_info" in source, source
    files = {file.as_posix() for file in installed.files or ()}
    for package in ("netlab", "netlab_ui"):
        spec = find_spec(package)
        assert spec is not None and spec.origin is not None, package
        origin = Path(spec.origin).resolve()
        assert origin.is_relative_to(Path(sys.prefix).resolve()), origin
        member = f"{package}/__init__.py"
        assert member in files, member
        assert origin == Path(str(installed.locate_file(member))).resolve(), origin
    scripts = {
        ep.name: ep.value
        for ep in installed.entry_points
        if ep.group == "console_scripts"
    }
    assert scripts == {"netlab": "netlab.cli:main"}, scripts
    try:
        distribution("netlab-ui")
    except PackageNotFoundError:
        pass
    else:
        raise AssertionError("Found a separate NetLab UI distribution")
    assert not list(Path(sysconfig.get_path("scripts")).glob("netlab-ui*"))


def check_installed_ui_files(installed: Distribution) -> None:
    assert set(installed.metadata.get_all("License-File") or ()) == set(LICENSES)
    files = {file.as_posix(): file for file in installed.files or ()}
    (metadata,) = (name for name in files if name.endswith(".dist-info/METADATA"))
    license_prefix = metadata.removesuffix("METADATA") + "licenses/"
    for name in package_inventory(CHECKOUT / "netlab_ui"):
        path = Path(str(files[f"netlab_ui/{name}"].locate()))
        assert path.read_bytes() == (CHECKOUT / "netlab_ui" / name).read_bytes(), path
    for name in LICENSES:
        path = Path(str(files[license_prefix + name].locate()))
        assert path.read_bytes() == (CHECKOUT / name).read_bytes(), path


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


def check_public_boundary(installed: Distribution) -> None:
    sdk = import_module("netlab")
    model = import_module("netlab_model")
    topogen = import_module("netlab_topogen")
    views = import_module("netlab.views")
    public = {
        "netlab": {*sdk.__all__, "views"},
        "netlab_model": set(model.__all__),
        "netlab_topogen": set(topogen.__all__),
        "netlab.artifacts": {"publication_staging_directory"},
        "netlab.study_file": {"recipe_input_names"},
        "netlab.views": {name for name in vars(views) if not name.startswith("_")},
    }
    files = installed.files
    assert files, "No installed NetLab file inventory"
    for file in files:
        package = file.parts[0]
        if package not in {"netlab", "netlab_ui"} or file.suffix != ".py":
            continue
        for line, module, member in module_references(
            Path(file.locate()), ui=package == "netlab_ui"
        ):
            root = module.split(".", 1)[0]
            reference = f"{module}.{member}" if member else module
            location = f"{file}:{line}: {reference}"
            if package == "netlab":
                assert root != "netlab_ui" or (file.as_posix(), module, member) == (
                    "netlab/cli.py",
                    "netlab_ui._launch",
                    "launch",
                ), location
            elif module in public:
                assert member is None or member in public[module], location
            elif root in sys.stdlib_module_names:
                assert (module, member) != ("sys", "path"), location
            else:
                assert root == "netlab_ui", location


def check_workspace_sdk() -> None:
    from netlab import JobEvent, preview, read_plan, run_jobs, write_plan
    from netlab.views import RunExplorer, plan_view, preview_topology_view, run_view

    assert all(
        callable(view)
        for view in (RunExplorer, plan_view, preview_topology_view, run_view)
    )
    for operation, required in (
        (preview, {"input_max_bytes"}),
        (run_jobs, {"input_max_bytes", "output_parent", "overwrite"}),
        (read_plan, {"input_max_bytes", "expected_sha256"}),
        (write_plan, {"output_parent", "overwrite"}),
    ):
        accepted = {
            parameter.name
            for parameter in signature(operation).parameters.values()
            if parameter.kind
            in (Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY)
        }
        assert required <= accepted, (operation.__name__, sorted(required - accepted))
    assert hasattr(JobEvent, "content_sha256")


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
    parser.add_argument("stage", choices=("archives", "default", "sim"))
    parser.add_argument("dist", type=Path)
    args = parser.parse_args()
    dist = args.dist.resolve()
    (wheel,) = dist.glob("*.whl")
    (sdist,) = dist.glob("*.tar.gz")
    assert wheel.name.startswith("netlab-") and sdist.name.startswith("netlab-")

    if args.stage in ("archives", "default"):
        check_archives(wheel, sdist)
        if args.stage == "archives":
            print(f"Checked archive contents: {wheel.name}, {sdist.name}")
            return

    installed = distribution("netlab")
    check_installed(installed, wheel)
    for name in ("networkx", "cairosvg"):
        assert find_spec(name) is None, f"Unexpected rendering dependency: {name}"

    with TemporaryDirectory() as directory:
        work = Path(directory)
        if args.stage == "default":
            assert find_spec("netlab_sim") is None, "Simulator was installed by default"
            completed = check_run(work, "placement_diamond", "healthy")
            assert completed.status == "completed", completed.issues
            (case,) = completed["healthy"].cases
            delivered = case.delivered["d"]
            assert (delivered.amount, delivered.unit) == (10, "Gb/s"), delivered
            refused = check_run(work, "timed_outage", "timed", missing_sim=True)
            assert refused.status == "refused", refused.issues
            assert [issue["rule"] for issue in refused.issues] == ["missing-sim"]
            check_public_boundary(installed)
            check_workspace_sdk()
            check_installed_ui_files(installed)
            help_text = command("netlab", "ui", "--help", cwd=work).stdout
            assert "usage: netlab ui" in help_text and "--no-browser" in help_text, (
                help_text
            )
            refused_ui = command(
                "netlab", "ui", "--no-browser", "missing.yaml", cwd=work, expected=1
            )
            assert not refused_ui.stdout and "unavailable" in refused_ui.stderr, (
                refused_ui
            )
            assets = import_module("netlab_ui.server").load_assets()
            mime, icon = assets["/static/netlab.svg"]
            assert mime == "image/svg+xml" and icon
        else:
            assert find_spec("netlab_sim") is not None, "Sim extra omitted Sim"
            completed = check_run(work, "timed_outage", "timed")
            assert completed.status == "completed", completed.issues
            (study,) = completed["timed"].time_studies
            (timed,) = study.runs
            assert tuple((t.amount, t.unit) for t in timed.covered) == (
                (0, "s"),
                (4, "s"),
            )
            lost, stable = timed.lost, timed.stable_from
            assert lost is not None
            assert (lost.amount, lost.unit) == (4, ("Gb/s", "s")), lost
            assert stable is not None
            assert (stable.amount, stable.unit) == (3, "s"), stable
    print(f"Verified installed NetLab distribution ({args.stage})")


if __name__ == "__main__":
    main()
