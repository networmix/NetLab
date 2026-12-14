"""Store experiment records in JSONL and format history for research prompts."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, fields
from fractions import Fraction
from pathlib import Path
from typing import Any, Optional

from netlab.artifacts import write_text_atomic

from ._documents import (
    Kind,
    check_fields,
    is_number,
    is_text,
    map_of,
    one_of,
    or_null,
    read_json,
)

VALID_STATUSES = frozenset(
    {
        "success",
        "cached",
        "parse_error",
        "invalid_hypothesis",
        "generation_error",
        "crash",
        "timeout_no_result",
        "validation_error",
        "backend_error",
        "infeasible",
        "circuit_breaker",
    }
)


# Statuses whose entry carries a score: its exact score, display score and metrics.
SCORED_STATUSES = frozenset({"success", "infeasible", "cached"})


@dataclass
class LogEntry:
    exp_id: str  # "exp_001"
    params: dict[str, Any]
    params_hash: str
    status: str  # one of VALID_STATUSES
    metrics: Optional[dict[str, float]]  # None unless the objective scored the entry
    objective_score: Optional[float]  # for display; ranking reads exact_score
    error_detail: Optional[str]
    execution_time_s: Optional[float]
    seed: Optional[int]  # the project's proposal seed; None for a sweep
    timestamp: str  # ISO 8601
    exact_score: Optional[str] = None  # the exact score as a fraction, "n/d" or "n"
    inputs: Optional[dict[str, str]] = None  # digests of what the candidate's run read


def _scalar(value: object) -> bool:
    return is_text(value) or isinstance(value, bool) or is_number(value)


def _fraction(value: object) -> bool:
    if not is_text(value):
        return False
    try:
        Fraction(str(value))
    except (ValueError, ZeroDivisionError):
        return False
    return True


# Every field of a row, in LogEntry's order; nulls only where an entry may lack it.
_TYPES: dict[str, Kind] = {
    "exp_id": ("text", is_text),
    "params": map_of(("numbers, text or flags", _scalar)),
    "params_hash": ("text", is_text),
    "status": ("a known status", lambda v: is_text(v) and v in VALID_STATUSES),
    "metrics": or_null(map_of(("finite numbers", is_number))),
    "objective_score": or_null(("a finite number", is_number)),
    "error_detail": or_null(("text", is_text)),
    "execution_time_s": or_null(("a finite number", is_number)),
    "seed": or_null(("an integer", lambda v: type(v) is int)),
    "timestamp": ("text", is_text),
    "exact_score": or_null(("a fraction", _fraction)),
    "inputs": or_null(map_of(("text", is_text))),
}
assert list(_TYPES) == [item.name for item in fields(LogEntry)]

_METADATA: dict[str, Kind] = {
    "_type": one_of("metadata"),
    "config_hash": ("text", is_text),
    # Each package is checked by _PACKAGE, naming the package.
    "packages": map_of(("packages", lambda _: True)),
}
_PACKAGE: dict[str, Kind] = {
    "version": ("text", is_text),
    "source": or_null(("text", is_text)),
    "content": or_null(("text", is_text)),
}


def check_row(record: object) -> LogEntry:
    """The entry a log row holds; refuse a row of another shape, naming the field.

    It checks a row read and a row about to be appended alike. Every field is
    present, map keys are text, floats are finite and parameter values are
    numbers, text or flags. A success, infeasible or cached entry has its
    exact score, display score and metrics; any other entry has none of them.
    """
    record = check_fields(record, _TYPES, _TYPES, "a row")
    scored = record["status"] in SCORED_STATUSES
    for name in ("exact_score", "objective_score", "metrics"):
        if (record[name] is not None) != scored:
            state = "needs" if scored else "takes no"
            raise ValueError(f"a {record['status']} entry {state} {name}")
    return LogEntry(**record)


class ExperimentLog:
    """Store experiment records with atomic writes; refuse a damaged log.

    The first line may hold the log's metadata; every other line is one entry.
    Reading and appending refuse a line that is not exactly that, naming the
    file and line, and never change the file's bytes. A record is checked
    before it is written by the same check that reads it.
    """

    def __init__(self, project_dir: Path) -> None:
        self.project_dir = Path(project_dir)
        self._log_path = self.project_dir / "experiment_log.jsonl"
        self._results_dir = self.project_dir / "results"

    def append(self, entry: LogEntry) -> None:
        """Append an entry by writing a temporary file and replacing the log."""
        try:
            record = asdict(entry)
            check_row(record)
        except ValueError as error:
            raise ValueError(f"{entry.exp_id} cannot be logged: {error}") from None
        self._append_record(record)

    def _append_record(self, record: dict) -> None:
        text, _, _ = self._read()
        line = json.dumps(record, separators=(",", ":"), allow_nan=False)
        write_text_atomic(self._log_path, text + line + "\n")

    def _read(self) -> tuple[str, Optional[dict], list[LogEntry]]:
        """The log's text, metadata and entries; refuse any damaged line."""
        if not self._log_path.exists():
            return "", None, []
        data = self._log_path.read_bytes()
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError as error:
            number = data.count(b"\n", 0, error.start) + 1
            raise ValueError(
                f"{self._log_path} line {number}: not UTF-8 text: {error}"
            ) from None
        if text and not text.endswith("\n"):
            number = text.count("\n") + 1
            raise ValueError(
                f"{self._log_path} line {number}: the last line is not complete"
            )
        metadata = None
        entries: list[LogEntry] = []
        for number, line in enumerate(text.splitlines(), start=1):
            try:
                record = read_json(line)
                if isinstance(record, dict) and "_type" in record:
                    if number != 1:
                        raise ValueError("metadata belongs on the first line")
                    metadata = _check_metadata(record)
                else:
                    entries.append(check_row(record))
            except ValueError as error:
                raise ValueError(f"{self._log_path} line {number}: {error}") from None
        return text, metadata, entries

    def load(self) -> list[LogEntry]:
        """Read the entries; refuse a damaged log, naming the file and line."""
        return self._read()[2]

    def next_experiment_id(self) -> str:
        """Allocate monotonically across logged entries and published records.

        A record published by an interrupted experiment keeps its number.
        """
        names = [entry.exp_id for entry in self.load()]
        if self._results_dir.exists():
            names.extend(
                p.name.removesuffix(".run.json")
                for p in self._results_dir.glob("*.run.json")
            )
        pattern = re.compile(r"^exp_(\d+)$")
        numbers = [
            int(match.group(1)) for name in names if (match := pattern.fullmatch(name))
        ]
        return f"exp_{max(numbers, default=0) + 1:03d}"

    def best_entry(self) -> Optional[LogEntry]:
        """Return the success or cached entry with the greatest exact score.

        Of equal scores the earliest entry is kept.
        """
        scoreable = [e for e in self.load() if _ranked(e)]
        return max(scoreable, key=exact_score, default=None)

    def windowed_history(
        self, last_n: int = 10, top_n: int = 5, max_chars: int = 16000
    ) -> str:
        """Summarize the best and recent experiments within a character budget."""
        entries = self.load()
        if not entries:
            return "No experiments run yet."

        scoreable = [e for e in entries if _ranked(e)]
        summary_parts = [f"Total experiments: {len(entries)}"]
        if scoreable:
            scores: list[float] = [
                e.objective_score for e in scoreable if e.objective_score is not None
            ]
            summary_parts.append(f"Scoreable: {len(scoreable)}")
            summary_parts.append(f"Min score: {min(scores):.4f}")
            summary_parts.append(f"Max score: {max(scores):.4f}")
            summary_parts.append(f"Mean score: {sum(scores) / len(scores):.4f}")

        summary_line = "Summary: " + ", ".join(summary_parts)

        top_entries = sorted(scoreable, key=exact_score, reverse=True)[:top_n]

        recent_entries = entries[-last_n:]

        sections: list[str] = []
        sections.append(summary_line)
        sections.append("")

        if top_entries:
            sections.append(f"Top {min(top_n, len(top_entries))} experiments by score:")
            for e in top_entries:
                sections.append(_format_entry_brief(e))
            sections.append("")

        sections.append(f"Last {min(last_n, len(recent_entries))} experiments:")
        for e in recent_entries:
            sections.append(_format_entry_brief(e))

        result = "\n".join(sections)

        if len(result) <= max_chars:
            return result

        return _truncated_history(summary_line, top_entries, entries, last_n, max_chars)

    def config_hash(self) -> Optional[str]:
        """Hash stored in log metadata. None if no metadata line found."""
        metadata = self.metadata()
        return None if metadata is None else metadata["config_hash"]

    def metadata(self) -> Optional[dict]:
        """The log's metadata line, or None."""
        return self._read()[1]

    def write_config_hash(
        self, config_hash: str, packages: Optional[dict] = None
    ) -> None:
        """Start the log with a metadata line: the config hash and package identities."""
        if self._read()[0]:
            raise ValueError(
                f"{self._log_path} already has lines; metadata comes first"
            )
        record: dict[str, Any] = {"_type": "metadata", "config_hash": config_hash}
        if packages is not None:
            record["packages"] = packages
        try:
            _check_metadata(record)
        except ValueError as error:
            raise ValueError(f"The log metadata cannot be written: {error}") from None
        self._append_record(record)

    def consecutive_failures(self) -> int:
        """Count of consecutive non-success entries from the tail."""
        entries = self.load()
        count = 0
        for entry in reversed(entries):
            if entry.status not in {"success", "cached"}:
                count += 1
            else:
                break
        return count


def _check_metadata(record: dict) -> dict:
    """The metadata line: its config hash and each package's version, source, content.

    It checks metadata read and metadata about to be written alike.
    """
    try:
        check_fields(record, _METADATA, ("_type", "config_hash"), "metadata")
    except ValueError as error:
        raise ValueError(f"metadata: {error}") from None
    for name, package in record.get("packages", {}).items():
        try:
            check_fields(package, _PACKAGE, _PACKAGE, "a package")
        except ValueError as error:
            raise ValueError(f"metadata package {name}: {error}") from None
    return record


def exact_score(entry: LogEntry) -> Fraction:
    """The exact score of a scored entry; floats only display it."""
    if entry.exact_score is None:
        raise ValueError(f"{entry.exp_id}: a {entry.status} entry has no exact_score")
    return Fraction(entry.exact_score)


def _ranked(entry: LogEntry) -> bool:
    """Success and cached rows rank on their exact scores."""
    return entry.status in {"success", "cached"}


def _format_entry_brief(entry: LogEntry) -> str:
    """Format a log entry as a single concise line."""
    parts = [f"  {entry.exp_id}: status={entry.status}"]
    if entry.objective_score is not None:
        parts.append(f"score={entry.objective_score:.4f}")
    if entry.params:
        params_str = ", ".join(f"{k}={v}" for k, v in sorted(entry.params.items()))
        parts.append("params={" + params_str + "}")
    if entry.error_detail:
        detail = entry.error_detail
        if len(detail) > 100:
            detail = detail[:97] + "..."
        parts.append(f"error={detail!r}")
    # Run times stay in the log but not in prompts: equal runs send equal prompts.
    return ", ".join(parts)


def _truncated_history(
    summary_line: str,
    top_entries: list[LogEntry],
    all_entries: list[LogEntry],
    last_n: int,
    max_chars: int,
) -> str:
    """Reduce top and recent entries to fit the character budget.

    Keep the summary and best entry when the budget allows.
    """
    max_recent = min(last_n, len(all_entries))
    max_top = len(top_entries)

    # Try reducing top count first, then recent count
    for t in range(max_top, -1, -1):
        for n in range(max_recent, 0, -1):
            sections: list[str] = [summary_line, ""]
            current_top = top_entries[:t]

            if current_top:
                sections.append(f"Top {len(current_top)} experiments by score:")
                for e in current_top:
                    sections.append(_format_entry_brief(e))
                sections.append("")

            recent = all_entries[-n:]
            sections.append(f"Last {len(recent)} experiments:")
            for e in recent:
                sections.append(_format_entry_brief(e))

            result = "\n".join(sections)
            if len(result) <= max_chars:
                return result

    # Absolute minimum: summary + best only
    sections = [summary_line]
    if top_entries:
        sections.append("")
        sections.append("Best: " + _format_entry_brief(top_entries[0]))
    return "\n".join(sections)[:max_chars]
