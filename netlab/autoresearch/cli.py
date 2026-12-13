"""Command handlers for ``netlab autoresearch``; each calls one Python operation."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import NoReturn

from .backend import (
    DEFAULT_CLAUDE_MODEL,
    DEFAULT_CODEX_MODEL,
    DEFAULT_OPENAI_MODEL,
    ClaudeCLIBackend,
    CodexCLIBackend,
    LLMBackend,
    OpenAICompatibleBackend,
    SeededMockBackend,
)
from .experiment_log import ExperimentLog, LogEntry
from .project import load_project


def _fail(message: str) -> NoReturn:
    print(message, file=sys.stderr)
    sys.exit(1)


def build_backend(args: argparse.Namespace) -> LLMBackend | SeededMockBackend:
    """Construct the backend named by ``--backend``."""
    name = args.backend
    if name == "mock":
        return SeededMockBackend()
    if name == "claude-cli":
        model = args.model or os.environ.get("CLAUDE_MODEL", DEFAULT_CLAUDE_MODEL)
        return ClaudeCLIBackend(model=model, command=args.backend_bin)
    if name == "codex-cli":
        model = args.model or os.environ.get("CODEX_MODEL", DEFAULT_CODEX_MODEL)
        return CodexCLIBackend(model=model, command=args.backend_bin)
    base_url = args.openai_base_url or os.environ.get(
        "OPENAI_BASE_URL", "https://api.openai.com"
    )
    model = args.model or os.environ.get("OPENAI_MODEL", DEFAULT_OPENAI_MODEL)
    return OpenAICompatibleBackend(
        base_url=base_url, model=model, api_key=os.environ.get("OPENAI_API_KEY", "")
    )


def autoresearch_init(args: argparse.Namespace) -> None:
    from .project import init_project

    try:
        output = init_project(args.base_model, args.output, question=args.question)
    except (ValueError, OSError) as error:
        _fail(str(error))
    print(f"Autoresearch project initialized at: {output}")


def autoresearch_run(args: argparse.Namespace) -> None:
    from .runner import AutoResearchRunner, RunConfig

    if not Path(args.project_dir).is_dir():
        _fail(f"Project directory does not exist: {args.project_dir}")
    try:
        runner = AutoResearchRunner(
            RunConfig(
                project=load_project(Path(args.project_dir)),
                backend=build_backend(args),
                max_experiments=args.max_experiments,
                timeout_s=args.timeout,
                workers=args.workers,
            )
        )
    except (ValueError, OSError) as error:
        _fail(f"Project validation failed: {error}")
    log = ExperimentLog(Path(args.project_dir))
    before = len(log.load())
    runner.run()
    print_entries(log.load()[before:])
    if runner.status == "circuit_breaker":
        _fail("Run halted: circuit breaker tripped (too many consecutive failures).")
    print(f"Run completed. Status: {runner.status}")


def print_entries(entries: list[LogEntry]) -> None:
    """One line per point: its values, status and score or reason."""
    for entry in entries:
        values = ", ".join(f"{k}={v}" for k, v in entry.params.items())
        outcome = (
            f"score={entry.objective_score:g}"
            if entry.objective_score is not None
            else ""
        )
        detail = entry.error_detail or ""
        print(f"{entry.exp_id}  {values}  {entry.status}  {outcome}  {detail}".rstrip())


def autoresearch_sweep(args: argparse.Namespace, params: list[str]) -> None:
    from .sweep import run_sweep

    try:
        entries = run_sweep(
            args.project_dir,
            args.output,
            params,
            timeout=args.timeout,
            workers=args.workers,
            processes=args.processes,
        )
    except (ValueError, OSError) as error:
        _fail(str(error))
    print_entries(entries)
