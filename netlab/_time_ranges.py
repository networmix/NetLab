"""Transfer run ranges within one checked, file-backed time question."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

from .artifacts import run_packages
from .run_record import PublicationError, _digest, _row_limit

if TYPE_CHECKING:
    from netlab_model import Model, Request
    from netlab_sim.frontend import RunRange, TimeRuns

    from .jobs import ModelJob, _InvalidPublication, _SealedJob
    from .run_record import _CheckedModel

_Bounds = tuple[int, int]


@dataclass(frozen=True, slots=True)
class _Attempt:
    id: str
    question: str
    source: str
    source_digest: str
    document_digest: str
    packages: dict


@dataclass(frozen=True, slots=True)
class _Part:
    attempt: _Attempt
    runs: RunRange

    def check(self, attempt: _Attempt, bounds: _Bounds) -> None:
        if self.attempt != attempt or (self.runs.start, self.runs.stop) != bounds:
            raise PublicationError("Time run range does not match its row preparation")


@dataclass(frozen=True, slots=True)
class _Probe:
    first: _Part
    source_bytes: bytes
    count: int
    prepare_seconds: float

    def remaining(self, places: int) -> tuple[_Bounds, ...]:
        remaining = self.count - self.first.runs.stop
        if not remaining or self.first.runs.refused:
            return ()
        cold, warm = self.first.runs.seconds
        # A new process prepares the same question and warms its own network.
        # Charge one additional preparation for startup and transferring the data.
        startup = 2 * self.prepare_seconds + max(0.0, cold - warm)
        serial = remaining * warm
        best = serial
        runs_per_place = (remaining,)
        for n in range(2, min(places, remaining) + 1):
            # Leave more runs with the process that is already warm.
            others = max(
                0,
                min(
                    (remaining - 1) // (n - 1),
                    round((remaining - startup / max(warm, 1e-9)) / n),
                ),
            )
            if not others:
                continue
            primary = remaining - (n - 1) * others
            cost = max(primary * warm, startup + others * warm)
            if cost < best and serial - cost > startup:
                best = cost
                runs_per_place = (primary, *((others,) * (n - 1)))
        bounds = []
        start = self.first.runs.stop
        for size in runs_per_place:
            bounds.append((start, start + size))
            start += size
        return tuple(bounds)


@dataclass(slots=True)
class _Prepared:
    model: _CheckedModel
    files: list[dict]
    request: Request
    runs: TimeRuns
    attempt: _Attempt
    question_started: float


# Each queue slot has one process, kept through the row's final solve.
_prepared: _Prepared | None = None


def _can_split(job: ModelJob) -> bool:
    return (
        isinstance(job.model, Path)
        and not job.libraries
        and not job.results
        and not job.build_steps
        and not job.failure_laws
        and job.time_seed is None
        and (job._inputs is None or job._inputs.model_evidence is None)
    )


def _question(model: Model, job: ModelJob) -> Request | None:
    from netlab_model import ask, version_mismatch

    from ._planned import run_order

    names = (job.names,) if isinstance(job.names, str) else job.names
    ordered = run_order(model, names)
    if len(ordered) != 1:
        return None
    (name,) = ordered
    if model.questions.value("type", model.questions.row(name)) != "loss_over_time":
        return None
    if version_mismatch("netlab", "netlab_sim") is not None:
        return None
    return ask(model, name)


def _runs(request: Request, job: ModelJob) -> TimeRuns:
    from netlab_sim.frontend import TimeRuns

    from .simulation import _make_controller, _make_gate, _sim_outputs

    return TimeRuns(
        request,
        outputs=_sim_outputs(job.time_outputs),
        gate=_make_gate(request, {}, answers={}, results=None, workers=job.workers),
        controller=_make_controller(request),
        repeatable_controller=True,
    )


def _probe_time(
    job: ModelJob, attempt_id: str, serial_workers: int | None, *, sample_runs: int = 2
) -> _Probe | _SealedJob | _InvalidPublication:
    from netlab_model import MissingInput, Refused

    from .inputs import _AccessError
    from .jobs import _prepare_model, _run_job, _solve_and_seal, _time_defaults
    from .run_record import _CheckedModel

    global _prepared
    _prepared = None
    start = perf_counter()
    checked = None
    files = None
    try:
        model, document, files = _prepare_model(job)
        checked = _CheckedModel(document, job.max_rows, model)
        job = _time_defaults(job, model)
        question_started = perf_counter()
        request = _question(model, job)
        if (
            request is not None
            and (runs := _runs(request, job)).count >= 2 * sample_runs
        ):
            (source,) = model.sources
            assert source.data is not None
            attempt = _Attempt(
                attempt_id,
                request.question,
                source.name,
                files[0]["sha256"],
                _digest(document.encode()),
                run_packages(built=False, timed=True),
            )
            prepare_seconds = perf_counter() - start
            first = _Part(attempt, runs.run_range(0, sample_runs))
            _prepared = _Prepared(
                checked, files, request, runs, attempt, question_started
            )
            return _Probe(first, source.data, runs.count, prepare_seconds)
    except (MissingInput, OSError, Refused, ValueError, _AccessError):
        # The ordinary solve owns the source and question diagnostics.
        pass

    def solve(job: ModelJob):
        return _run_job(job, checked=checked, source_files=files)

    return _solve_and_seal(
        replace(job, workers=serial_workers),
        solve,
        None,
        None,
        None,
        None,
        row_started=start,
    )


def _time_range(
    job: ModelJob,
    attempt: _Attempt,
    source_bytes: bytes | None,
    count: int,
    bounds: _Bounds,
) -> _Part:
    if source_bytes is None:
        if _prepared is None or _prepared.attempt != attempt:
            raise PublicationError("Time run preparation is absent from its worker")
        runs = _prepared.runs
    else:
        from netlab_model import build_model, read_document, write_model

        from .jobs import _time_defaults

        if (
            _digest(source_bytes) != attempt.source_digest
            or run_packages(built=False, timed=True) != attempt.packages
        ):
            raise PublicationError("Time run inputs or package identities changed")
        model = build_model(
            read_document(source_bytes, name=attempt.source),
            **_row_limit(job.max_rows),
        )
        if (
            _digest(write_model(model, compact=True).encode())
            != attempt.document_digest
        ):
            raise PublicationError("Time run model differs from its row preparation")
        request = _question(model, job)
        if request is None or request.question != attempt.question:
            raise PublicationError("Time run question differs from its row preparation")
        runs = _runs(request, _time_defaults(job, model))
    if runs.count != count:
        raise PublicationError("Time run count differs from its row preparation")
    return _Part(attempt, runs.run_range(*bounds))


def _finish_time(
    job: ModelJob,
    attempt: _Attempt,
    parts: tuple[_Part, ...],
    started: float,
    paused: float = 0.0,
) -> _SealedJob | _InvalidPublication:
    from .jobs import _run_job, _solve_and_seal

    global _prepared
    prepared, _prepared = _prepared, None
    if prepared is None or prepared.attempt != attempt:
        raise PublicationError("Time run preparation is absent from its worker")
    if run_packages(built=False, timed=True) != attempt.packages:
        raise PublicationError("Time run package identities changed before assembly")
    position = 0
    for part in parts:
        part.check(attempt, (position, part.runs.stop))
        position = part.runs.stop

    def solve(job: ModelJob):
        return _run_job(
            job,
            checked=prepared.model,
            source_files=prepared.files,
            prepared_time=(
                prepared.request,
                lambda: prepared.runs.assemble(tuple(part.runs for part in parts)),
                prepared.question_started + paused,
            ),
        )

    return _solve_and_seal(
        job, solve, None, None, None, None, row_started=started + paused
    )
