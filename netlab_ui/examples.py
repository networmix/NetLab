"""Prepare editable copies of the packaged example inputs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from importlib.resources import files
from pathlib import Path
from typing import TypedDict

from netlab import ModelJob, StaticSelection, StudyReport, TimeSelection, readings

EXAMPLES = {
    "shared": "Shared duct",
    "static-timed-cut": "Static and timed cut",
    "timed": "Timed outage",
    "maintenance": "Maintenance gate",
    "backbone": "Two-plane backbone",
    "recipe": "Metro fibre recipe",
    "fabric": "Leaf–spine fabric",
}


class ExampleSelection(TypedDict):
    row: str
    question: str
    case_index: int | None


@dataclass(frozen=True)
class Example:
    """Source grants, planned jobs, and the first result to display."""

    jobs: tuple[ModelJob, ...]
    report: StudyReport | None
    selection: ExampleSelection
    inputs: tuple[Path, ...]


def _resource(name: str) -> bytes:
    return files("netlab_ui").joinpath("examples", name).read_bytes()


def _variants(
    name: str, changes: Mapping[str, Mapping[str, object]]
) -> dict[str, bytes]:
    """Keep the original authored copy and write standalone model variants."""
    from netlab_model import build_model, read_document, write_model

    source = _resource(name)
    model = build_model(read_document(source, name=name))
    return {
        name: source,
        **{
            filename: write_model(model.with_vars(variables)).encode("utf-8")
            for filename, variables in changes.items()
        },
    }


def _write_inputs(directory: Path, sources: Mapping[str, bytes]) -> tuple[Path, ...]:
    created: list[Path] = []
    try:
        for name, data in sources.items():
            path = directory / name
            with path.open("xb") as file:
                created.append(path)
                file.write(data)
    except OSError:
        for path in created:
            path.unlink()
        raise
    return tuple(created)


def _study(
    directory: Path,
    sources: Mapping[str, bytes],
    report: StudyReport,
    coordinates: tuple[str | int, ...],
    selection: ExampleSelection,
) -> Example:
    axis = report.get("axis")
    assert axis is not None
    settings = readings(report)
    inputs = _write_inputs(directory, sources)
    jobs = tuple(
        ModelJob(
            path.stem,
            path,
            directory / f"{path.stem}.run.json",
            workers=1,
            coordinates={axis: coordinate},
            **settings,
        )
        for path, coordinate in zip(inputs, coordinates, strict=True)
    )
    return Example(jobs, report, selection, inputs)


def _shared(directory: Path) -> Example:
    sources = _variants(
        "shared.yaml",
        {
            "upgraded.yaml": {"link-capacity": 200},
            "rerouted.yaml": {"south-via": "bypass"},
        },
    )
    report: StudyReport = {
        "metrics": ["delivered", "bac"],
        "placement": "duct-cut",
        "failure_study": "duct-down",
        "bw_levels": [1],
        "axis": "design",
        "baseline": "shared",
        "claims": {
            "gain": {
                "variant": "rerouted",
                "metric": "bac.area",
                "normalization": "difference",
            }
        },
        "family": ["gain"],
        "significance": 0.05,
        "outputs": StaticSelection(loads=True),
    }
    return _study(
        directory,
        sources,
        report,
        ("shared", "upgraded", "rerouted"),
        {"row": "shared", "question": "duct-cut", "case_index": 1},
    )


def _static_timed_cut(directory: Path) -> Example:
    inputs = _write_inputs(
        directory,
        _variants("static-timed-cut.yaml", {"rerouted.yaml": {"south-via": "bypass"}}),
    )
    jobs = tuple(
        ModelJob(
            row,
            path,
            directory / f"{row}.run.json",
            workers=1,
            time_outputs=TimeSelection(delivery=True),
        )
        for row, path in zip(("shared", "rerouted"), inputs, strict=True)
    )
    return Example(
        jobs, None, {"row": "shared", "question": "duct-cut", "case_index": 1}, inputs
    )


def _backbone(directory: Path) -> Example:
    report: StudyReport = {
        "metrics": ["alpha_star"],
        "max_scale": "scale",
        "axis": "path-b",
        "baseline": 50,
        "claims": {
            "higher-scale": {
                "variant": 100,
                "metric": "alpha_star",
                "normalization": "ratio",
            }
        },
        "family": ["higher-scale"],
        "significance": 0.05,
    }
    return _study(
        directory,
        _variants("path-b-50.yaml", {"path-b-100.yaml": {"path-b": 100}}),
        report,
        (50, 100),
        {"row": "path-b-50", "question": "placed", "case_index": 3},
    )


def _time(name: str, directory: Path) -> Example:
    captures = (Fraction(1, 2), 3) if name == "timed" else ()
    filename = "timed_outage.yaml" if name == "timed" else "gated_upgrade.yaml"
    (source,) = _write_inputs(directory, {filename: _resource(filename)})
    job = ModelJob(
        name,
        source,
        directory / f"{name}.run.json",
        workers=1,
        names="/timed",
        time_outputs=TimeSelection(delivery=True, tables_at=captures),
    )
    return Example(
        (job,), None, {"row": name, "question": "timed", "case_index": None}, (source,)
    )


def make_example(name: str, directory: Path) -> Example:
    """Prepare an example in a fresh empty directory for the caller to run."""
    if name not in EXAMPLES:
        raise ValueError(f"Unknown example {name!r}")
    if directory.is_symlink() or not directory.is_dir() or any(directory.iterdir()):
        raise ValueError("An example needs a new empty directory")

    if name == "shared":
        return _shared(directory)
    if name == "static-timed-cut":
        return _static_timed_cut(directory)
    if name == "backbone":
        return _backbone(directory)
    if name in ("timed", "maintenance"):
        return _time(name, directory)
    if name == "recipe":
        inputs = _write_inputs(
            directory,
            {name: _resource(name) for name in ("metro.recipe.yaml", "metros.yaml")},
        )
        job = ModelJob(
            "metro", {}, directory / "metro.run.json", workers=1, recipe=inputs[0]
        )
        return Example(
            (job,),
            None,
            {"row": "metro", "question": "latency", "case_index": 0},
            inputs,
        )

    (source,) = _write_inputs(directory, {"fabric.yaml": _resource("fabric.yaml")})
    job = ModelJob("fabric", source, directory / "fabric.run.json", workers=1)
    return Example(
        (job,),
        None,
        {"row": "fabric", "question": "replication", "case_index": 1},
        (source,),
    )
