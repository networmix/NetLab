"""Verify imports outside the checkout against the wheels chosen for this run."""

import sys
from importlib import import_module
from importlib.metadata import distribution
from pathlib import Path
from zipfile import ZipFile


def check(packages: Path, name: str, *modules: str) -> str:
    pattern = name.replace("-", "_") + "-*.whl"
    (wheel,) = (packages / "wheels").glob(pattern)
    if name == "netlab" or (packages.parent / name).is_dir():
        source = "dist" if name == "netlab" else "local"
        (built,) = (packages / source).glob(pattern)
        if built.read_bytes() != wheel.read_bytes():
            raise ValueError(f"{wheel} differs from {built}")

    installed = distribution(name)
    root = Path(str(installed.locate_file(""))).resolve()
    if not root.is_relative_to(Path(sys.prefix).resolve()):
        raise ValueError(f"{name} installed outside the environment at {root}")
    with ZipFile(wheel) as archive:
        members = set(archive.namelist())
        if name == "netgraph-core":
            import netgraph_core

            package, extension = netgraph_core.import_files()
            paths = [package, extension]
        else:
            paths = [Path(str(import_module(module).__file__)) for module in modules]
        for path in paths:
            path = path.resolve()
            if path.relative_to(root).as_posix() not in members:
                raise ValueError(f"{path} does not belong to {wheel}")
        # A same-version installation can have the right __init__ and wrong code.
        for member in members:
            if member.endswith((".py", ".so", ".dylib", ".dist-info/METADATA")):
                if (root / member).read_bytes() != archive.read(member):
                    raise ValueError(f"{member} differs from {wheel}")
    return f"{name}={installed.version}"


if __name__ == "__main__":
    packages = Path(sys.argv[1])
    print(
        check(packages, "netlab", "netlab", "netlab_ui"),
        check(packages, "netlab-model", "netlab_model"),
        check(packages, "netlab-topogen", "netlab_topogen"),
        check(packages, "ngraph", "ngraph"),
        check(packages, "netlab-sim", "netlab_sim", "netlab_sim.frontend"),
        check(packages, "netgraph-core"),
    )
