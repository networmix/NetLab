"""Run every value of one template parameter, or every pair of values of two."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import product
from pathlib import Path
from typing import Any

from .experiment_log import ExperimentLog, LogEntry
from .hypothesis import Hypothesis
from .project import (
    SCORED,
    Project,
    bind_log,
    candidate_inputs,
    check_project,
    check_reuse,
    default_params,
    load_project,
    make_candidate,
    now_iso,
    run_candidates,
    score_entry,
)


def sweep_values(project: Project, name: str) -> list[Any]:
    """The values a sweep takes: enum values, or an int range by its whole step."""
    spec = project.template.params.get(name)
    if spec is None:
        raise ValueError(f"{name!r} is not a template parameter")
    if spec.type == "enum":
        return list(spec.values or [])
    if spec.type == "int" and spec.range is not None:
        low, high = spec.range
        return list(range(int(low), int(high) + 1, int(spec.step or 1)))
    raise ValueError(
        f"Parameter {name}: a sweep needs enum values or an int range; give enum values"
    )


def run_sweep(
    project_dir: Path,
    output_dir: Path,
    params: Sequence[str],
    *,
    timeout: float | None = None,
    workers: int | None = None,
    processes: int = 1,
) -> list[LogEntry]:
    """Run each point once and return the latest entry of every point in order.

    One parameter is a one-side sweep: its values with the other parameters at
    their defaults. Two parameters are a cross-side sweep: every pair of their
    values, the first parameter varying slowest. A point is run again only if
    its latest entry did not score (a crash or a timeout); the sweep directory
    is bound to the project inputs and the parameter names.
    """
    names = list(params)
    if len(names) not in (1, 2) or len(set(names)) != len(names):
        raise ValueError("A sweep takes one parameter or two different parameters")
    project = load_project(Path(project_dir))
    check_project(project, timeout=timeout)
    defaults = default_params(project)
    grid = [sweep_values(project, name) for name in names]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log = ExperimentLog(output_dir)
    bind_log(log, project, {"sweep": names})
    latest = {entry.exp_id: entry for entry in log.load()}
    check_reuse(project, (e for e in latest.values() if e.status in SCORED))
    points = [
        (
            f"point_{index:03d}",
            Hypothesis(
                {**defaults, **dict(zip(names, values, strict=True))}, project.template
            ),
        )
        for index, values in enumerate(product(*grid), start=1)
    ]
    rows = []
    inputs: dict[str, dict[str, str]] = {}
    for point, hypothesis in points:
        if point in latest and latest[point].status in SCORED:
            continue
        try:
            errors = hypothesis.validate()
            if errors:
                raise ValueError("; ".join(errors))
            candidate = make_candidate(project, hypothesis.params)
            # Digest the inputs before the run, so a file edited later differs.
            inputs[point] = candidate_inputs(project, candidate)
            rows.append((point, hypothesis.params, candidate))
        except Exception as error:
            entry = LogEntry(
                exp_id=point,
                params=hypothesis.params,
                params_hash=hypothesis.params_hash,
                status="generation_error",
                metrics=None,
                objective_score=None,
                error_detail=str(error),
                execution_time_s=None,
                seed=None,
                timestamp=now_iso(),
            )
            log.append(entry)
            latest[point] = entry
    if rows:
        records = run_candidates(
            project,
            rows,
            output_dir / "results",
            timeout=timeout,
            workers=workers,
            processes=processes,
        )
        hypotheses = dict(points)
        for point, _, candidate in rows:
            entry = score_entry(
                project,
                point,
                hypotheses[point],
                records[point],
                None,
                inputs[point],
                candidate,
            )
            log.append(entry)
            latest[point] = entry
    return [latest[point] for point, _ in points]
