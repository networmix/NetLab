"""Propose, build, run and score research candidates, resuming from the log."""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Optional

import yaml

from netlab.artifacts import write_text_atomic

from .backend import LLMBackend, SeededMockBackend
from .experiment_log import SCORED_STATUSES, ExperimentLog, LogEntry, exact_score
from .hypothesis import Hypothesis
from .memory import ResearchMemory
from .project import (
    Project,
    bind_log,
    candidate_inputs,
    check_project,
    check_reuse,
    make_candidate,
    now_iso,
    run_candidates,
    score_entry,
)
from .prompt import (
    ParseError,
    build_hypothesis_prompt,
    build_reflection_prompt,
    parse_hypothesis_response,
    render_memory_section,
)

logger = logging.getLogger(__name__)

_REUSABLE = frozenset({"success", "cached"})
_MEMORY_FILES = ("insights.jsonl", "dead_ends.jsonl", "strategy.md")
# Which reflection was applied last, and the memory before one that started.
_REFLECTION_STATE = "reflection.json"


@dataclass
class RunConfig:
    """A run of a loaded project; the seeded mock answers from that project."""

    project: Project
    backend: LLMBackend | SeededMockBackend
    max_experiments: int = 50
    timeout_s: float | None = 600
    workers: int | None = None
    circuit_breaker_threshold: int = 5
    reflection_interval: int = 5


class AutoResearchRunner:
    """Run the research loop on a project directory.

    Everything a proposal depends on (history, best entry, reflection
    schedule, memory) is rebuilt from the project directory, so running N
    experiments and then M more proposes the same candidates as N + M at once.
    """

    def __init__(self, config: RunConfig) -> None:
        for name in ("circuit_breaker_threshold", "reflection_interval"):
            if getattr(config, name) < 1:
                raise ValueError(f"{name} must be positive")
        if config.max_experiments < 0:
            raise ValueError("max_experiments must be nonnegative")
        if config.timeout_s is not None and not 0 < config.timeout_s < math.inf:
            raise ValueError("timeout_s must be a finite positive number or None")
        self._config = config
        self._project = config.project
        if isinstance(config.backend, SeededMockBackend):
            SeededMockBackend.check(self._project)
        check_project(self._project, timeout=config.timeout_s)
        self._dir = self._project.directory
        self._log = ExperimentLog(self._dir)
        bind_log(
            self._log,
            self._project,
            {"reflection_interval": config.reflection_interval},
        )
        self._check_reuse()
        self._memory_dir = self._dir / "memory"
        self._memory_dir.mkdir(parents=True, exist_ok=True)
        self._memory = ResearchMemory(self._memory_dir)
        self._memory.load()
        self._status = "initialized"

    @property
    def status(self) -> str:
        """``completed`` or ``circuit_breaker`` after a run."""
        return self._status

    def run(self) -> None:
        """Run up to ``max_experiments`` more experiments."""
        self._status = "running"
        # Inputs may change between calls on one runner: check every time.
        self._check_reuse()
        best = self._resume()
        seen = {e.params_hash: e for e in self._log.load() if e.status in _REUSABLE}
        for _ in range(self._config.max_experiments):
            failures = self._log.consecutive_failures()
            if failures >= self._config.circuit_breaker_threshold:
                self._status = "circuit_breaker"
                logger.warning(
                    "Circuit breaker tripped after %d consecutive failures", failures
                )
                return
            self._finish_pending_reflection()
            entry = self._experiment(self._log.next_experiment_id(), best, seen)
            self._log.append(entry)
            if entry.status in _REUSABLE:
                seen.setdefault(entry.params_hash, entry)
            if entry.status not in ("success", "infeasible"):
                continue
            entries = self._log.load()
            best, due = _replay(entries, self._config.reflection_interval)
            if best is not None and best.exp_id == entry.exp_id:
                self._write_best(best)
            if due and due[-1] == entry.exp_id:
                self._reflect(entries, best)
        self._status = "completed"

    def _check_reuse(self) -> None:
        """Refuse a log whose scored entries were scored on other inputs."""
        check_reuse(
            self._project,
            (e for e in self._log.load() if e.status in SCORED_STATUSES),
        )

    def _resume(self) -> Optional[LogEntry]:
        """Rebuild the best file from the log and return the best entry."""
        best, _ = _replay(self._log.load(), self._config.reflection_interval)
        if best is None:
            (self._dir / "best_hypothesis.yml").unlink(missing_ok=True)
        else:
            self._write_best(best)
        return best

    def _finish_pending_reflection(self) -> None:
        """Apply a reflection that was due but not applied, before a proposal.

        It was cut short or its notes could not be saved; it starts again from
        the notes it started from, in a live runner and after a restart alike.
        """
        entries = self._log.load()
        _, due = _replay(entries, self._config.reflection_interval)
        state = self._reflection_state()
        if not due or due[-1] == state["applied"]:
            return
        pending = due[-1]
        if state["pending"] == pending:
            self._restore_memory(state["before"])
        upto = next(i for i, e in enumerate(entries) if e.exp_id == pending) + 1
        best_then, _ = _replay(entries[:upto], self._config.reflection_interval)
        self._reflect(entries[:upto], best_then, last_try=True)

    def _experiment(
        self, exp_id: str, best: Optional[LogEntry], seen: dict[str, LogEntry]
    ) -> LogEntry:
        system, user = build_hypothesis_prompt(
            program_md=self._project.program,
            template=self._project.template,
            history=self._log.windowed_history(),
            memory_section=render_memory_section(self._memory),
            best=best,
        )
        params: dict = {}
        try:
            response = self._generate(user, system)
            params = parse_hypothesis_response(response)
        except ParseError as error:
            return self._error(exp_id, "parse_error", str(error))
        except Exception as error:
            return self._error(exp_id, "backend_error", str(error))
        hypothesis = Hypothesis(params, self._project.template)
        errors = hypothesis.validate()
        if errors:
            return self._error(exp_id, "invalid_hypothesis", "; ".join(errors), params)
        if (cached := seen.get(hypothesis.params_hash)) is not None:
            return LogEntry(
                exp_id=exp_id,
                params=hypothesis.params,
                params_hash=hypothesis.params_hash,
                status="cached",
                metrics=cached.metrics,
                objective_score=cached.objective_score,
                error_detail=None,
                execution_time_s=None,
                seed=self._project.seed,
                timestamp=now_iso(),
                exact_score=cached.exact_score,
                inputs=cached.inputs,
            )
        try:
            candidate = make_candidate(self._project, hypothesis.params)
            # Digest the inputs before the run, so a file edited later differs.
            inputs = candidate_inputs(self._project, candidate)
        except Exception as error:
            return self._error(
                exp_id, "generation_error", str(error), params, hypothesis.params_hash
            )
        records = run_candidates(
            self._project,
            [(exp_id, hypothesis.params, candidate)],
            self._dir / "results",
            timeout=self._config.timeout_s,
            workers=self._config.workers,
        )
        return score_entry(
            self._project,
            exp_id,
            hypothesis,
            records[exp_id],
            self._project.seed,
            inputs,
            candidate,
        )

    def _reflect(
        self,
        entries: Sequence[LogEntry],
        best: Optional[LogEntry],
        *,
        last_try: bool = False,
    ) -> None:
        """Update the memory after the last of ``entries``.

        The memory before the update is kept until the update is recorded as
        applied, so an interrupted update starts again from the same notes. A
        backend or parse failure is logged and counts as applied. Notes that
        cannot be saved are restored to the prior memory and the update stays
        due, to be applied before the next proposal; if that retry
        (``last_try``) cannot save them either, the run stops with the update
        still due.
        """
        exp_id = entries[-1].exp_id
        applied = self._reflection_state()["applied"]
        before = self._memory_snapshot()
        self._write_reflection_state(applied, exp_id, before)
        try:
            recent = list(entries[-self._config.reflection_interval :])
            system, user = build_reflection_prompt(
                recent_entries=recent, memory=self._memory, best=best
            )
            response = self._generate(user, system)
            problem = self._memory.parse_reflection_output(response, self._log)
            if problem:
                logger.warning("Reflection parse issues: %s", problem)
        except Exception as error:
            logger.warning("Reflection failed (non-fatal): %s", error)
            self._restore_memory(before)
            self._write_reflection_state(exp_id, None, None)
            return
        try:
            self._memory.save()
        except OSError as error:
            self._restore_memory(before)
            if last_try:
                where = error.filename or self._memory_dir
                raise OSError(
                    f"Research notes could not be saved to {where}: "
                    f"{error.strerror or error}; the update for {exp_id} stays "
                    "due and is applied before the next proposal"
                ) from error
            logger.warning("Notes not saved; the update stays due: %s", error)
            return
        self._write_reflection_state(exp_id, None, None)

    def _generate(self, prompt: str, system: str) -> str:
        """The backend's answer; the seeded mock is given the run's project."""
        backend = self._config.backend
        if isinstance(backend, SeededMockBackend):
            return backend.generate(self._project, prompt, system)
        return backend.generate(prompt, system)

    def _reflection_state(self) -> dict:
        path = self._memory_dir / _REFLECTION_STATE
        if not path.exists():
            return {"applied": None, "pending": None, "before": None}
        return json.loads(path.read_text(encoding="utf-8"))

    def _write_reflection_state(
        self, applied: str | None, pending: str | None, before: dict | None
    ) -> None:
        write_text_atomic(
            self._memory_dir / _REFLECTION_STATE,
            json.dumps({"applied": applied, "pending": pending, "before": before}),
        )

    def _memory_snapshot(self) -> dict[str, str | None]:
        paths = {name: self._memory_dir / name for name in _MEMORY_FILES}
        return {
            name: path.read_text(encoding="utf-8") if path.exists() else None
            for name, path in paths.items()
        }

    def _restore_memory(self, before: dict[str, str | None]) -> None:
        for name in _MEMORY_FILES:
            path = self._memory_dir / name
            text = before[name]
            if text is None:
                path.unlink(missing_ok=True)
            else:
                write_text_atomic(path, text)
        self._memory.load()

    def _error(
        self,
        exp_id: str,
        status: str,
        detail: str,
        params: Optional[dict] = None,
        params_hash: str = "",
    ) -> LogEntry:
        return LogEntry(
            exp_id=exp_id,
            params=params or {},
            params_hash=params_hash,
            status=status,
            metrics=None,
            objective_score=None,
            error_detail=detail,
            execution_time_s=None,
            seed=self._project.seed,
            timestamp=now_iso(),
        )

    def _write_best(self, entry: LogEntry) -> None:
        write_text_atomic(
            self._dir / "best_hypothesis.yml",
            yaml.safe_dump(
                {
                    "exp_id": entry.exp_id,
                    "params": entry.params,
                    "objective_score": entry.objective_score,
                    "metrics": entry.metrics,
                },
                default_flow_style=False,
            ),
        )


def _replay(
    entries: Sequence[LogEntry], interval: int
) -> tuple[Optional[LogEntry], list[str]]:
    """The best entry and the entries a reflection followed, from the log alone.

    A success becomes the best only with a greater exact score, so the earliest
    of equal scores stays. A reflection follows every ``interval``-th scored
    entry (success or infeasible) and every entry that replaced a best.
    """
    best: Optional[LogEntry] = None
    due: list[str] = []
    scored = 0
    for entry in entries:
        if entry.status not in ("success", "infeasible"):
            continue
        scored += 1
        superseded = False
        if entry.status == "success" and (
            best is None or exact_score(entry) > exact_score(best)
        ):
            superseded = best is not None
            best = entry
        if superseded or scored % interval == 0:
            due.append(entry.exp_id)
    return best, due
