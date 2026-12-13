"""Store research insights, rejected approaches, and strategy between experiments."""

from __future__ import annotations

import json
import logging
import re
import uuid
from dataclasses import MISSING, asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Optional

from netlab.artifacts import write_text_atomic
from netlab.autoresearch.experiment_log import ExperimentLog

from ._documents import Kind, check_fields, is_text, is_texts, one_of, read_json

logger = logging.getLogger(__name__)

MAX_ACTIVE_INSIGHTS = 20
MAX_DEAD_ENDS = 15
MAX_STRATEGY_LINES = 30
MIN_EVIDENCE_FOR = 2

VALID_CONFIDENCE_LEVELS = ("tentative", "moderate", "strong")
VALID_STATUSES = ("active", "retired", "contradicted")
VALID_FAILURE_TYPES = ("crash", "timeout", "infeasible", "poor_score", "other")


def _compute_confidence(n_evidence_for: int) -> str:
    """Derive confidence level from evidence count."""
    if n_evidence_for >= 5:
        return "strong"
    if n_evidence_for >= 4:
        return "moderate"
    return "tentative"


def _should_flag(evidence_for: list[str], evidence_against: list[str]) -> bool:
    """True when contradiction ratio >= 0.5."""
    if not evidence_for:
        return False
    return len(evidence_against) / len(evidence_for) >= 0.5


@dataclass
class Insight:
    id: str
    created_at_exp: int
    updated_at_exp: int
    claim: str
    evidence_for: list[str] = field(default_factory=list)
    evidence_against: list[str] = field(default_factory=list)
    confidence: str = "tentative"
    status: str = "active"
    flagged_for_revision: bool = False


@dataclass
class DeadEnd:
    id: str
    exp_ids: list[str] = field(default_factory=list)
    params_summary: str = ""
    failure_type: str = "other"
    reason: str = ""
    lesson: str = ""


_EXP_IDS: Kind = ("a list of experiment ids", is_texts)
_INSIGHT: dict[str, Kind] = {
    "id": ("text", is_text),
    "created_at_exp": ("an integer", lambda v: type(v) is int),
    "updated_at_exp": ("an integer", lambda v: type(v) is int),
    "claim": ("text", is_text),
    "evidence_for": _EXP_IDS,
    "evidence_against": _EXP_IDS,
    "confidence": one_of(*VALID_CONFIDENCE_LEVELS),
    "status": one_of(*VALID_STATUSES),
    "flagged_for_revision": ("a flag", lambda v: isinstance(v, bool)),
}
_DEAD_END: dict[str, Kind] = {
    "id": ("text", is_text),
    "exp_ids": _EXP_IDS,
    "params_summary": ("text", is_text),
    "failure_type": ("text", is_text),
    "reason": ("text", is_text),
    "lesson": ("text", is_text),
}


_KINDS: dict[type, dict[str, Kind]] = {Insight: _INSIGHT, DeadEnd: _DEAD_END}


def check_note(record: object, note: type) -> dict[str, Any]:
    """The fields of a note of this kind; refuse a note of another shape.

    It checks a note read and a note about to be added or saved alike: a JSON
    object of the note's fields, each of its kind. A refusal names the field.
    """
    required = [
        item.name
        for item in fields(note)
        if item.default is MISSING and item.default_factory is MISSING
    ]
    return check_fields(record, _KINDS[note], required, "a note")


class ResearchMemory:
    """Persistent research memory backed by JSONL and markdown files.

    Storage layout inside memory_dir:
        insights.jsonl   -- one Insight per line
        dead_ends.jsonl  -- one DeadEnd per line
        strategy.md      -- plain text, <= 30 lines
    """

    def __init__(self, memory_dir: Path) -> None:
        self._dir = Path(memory_dir)
        self._insights: list[Insight] = []
        self._dead_ends: list[DeadEnd] = []
        self._strategy: str = ""

    def load(self) -> None:
        """Load all memory files from disk. Missing files are treated as empty.

        A damaged notes file is refused with its file and line, never skipped.
        """
        self._dir.mkdir(parents=True, exist_ok=True)

        self._insights = self._load_jsonl(self._dir / "insights.jsonl", Insight)
        self._dead_ends = self._load_jsonl(self._dir / "dead_ends.jsonl", DeadEnd)

        strategy_path = self._dir / "strategy.md"
        if strategy_path.exists():
            self._strategy = strategy_path.read_text(encoding="utf-8")
        else:
            self._strategy = ""

    def save(self) -> None:
        """Write all memory to disk; refuse a note of another shape before any write.

        Notes are objects their holders may change, so each is checked again
        here, as it will be read.
        """
        texts = {
            "insights.jsonl": self._jsonl(self._insights),
            "dead_ends.jsonl": self._jsonl(self._dead_ends),
        }
        self._dir.mkdir(parents=True, exist_ok=True)
        for name, text in texts.items():
            write_text_atomic(self._dir / name, text)
        write_text_atomic(self._dir / "strategy.md", self._strategy)

    @staticmethod
    def _jsonl(items: list) -> str:
        lines = []
        for item in items:
            record = asdict(item)
            try:
                check_note(record, type(item))
            except ValueError as error:
                kind = type(item).__name__
                raise ValueError(
                    f"Notes not saved: {kind} {record['id']!r}: {error}"
                ) from None
            lines.append(json.dumps(record, separators=(",", ":"), allow_nan=False))
        return "\n".join(lines) + "\n" if lines else ""

    @staticmethod
    def _load_jsonl(path: Path, note: type) -> list:
        """Read one note per line; refuse a damaged file, naming the file and line.

        A note is a JSON object of the note's fields, each written once and of
        its kind.
        """
        if not path.exists():
            return []
        items = []
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
            try:
                record = check_note(read_json(line), note)
            except ValueError as exc:
                raise ValueError(f"{path} line {i + 1}: {exc}") from None
            items.append(note(**record))
        return items

    @property
    def active_insights(self) -> list[Insight]:
        return [ins for ins in self._insights if ins.status == "active"]

    def add_insight(self, insight: Insight, log: ExperimentLog) -> Optional[str]:
        """Add an insight; return an error message on rejection, otherwise None.

        An insight of another shape is refused with ValueError, naming the
        field. Require two supporting experiments, known experiment IDs, and
        fewer than 20 active insights.
        """
        check_note(asdict(insight), Insight)
        if len(insight.evidence_for) < MIN_EVIDENCE_FOR:
            return (
                f"Insight rejected: minimum {MIN_EVIDENCE_FOR} evidence_for required, "
                f"got {len(insight.evidence_for)}"
            )

        if len(self.active_insights) >= MAX_ACTIVE_INSIGHTS:
            return f"Insight rejected: active insight limit of {MAX_ACTIVE_INSIGHTS} reached"

        entries = log.load()
        valid_ids = {e.exp_id for e in entries}
        all_cited = set(insight.evidence_for) | set(insight.evidence_against)
        invalid = all_cited - valid_ids
        if invalid:
            return (
                f"Insight rejected: experiment IDs not found in log: {sorted(invalid)}"
            )

        insight.confidence = _compute_confidence(len(insight.evidence_for))
        insight.flagged_for_revision = _should_flag(
            insight.evidence_for, insight.evidence_against
        )

        self._insights.append(insight)
        return None

    def update_insight(self, insight_id: str, updates: dict) -> None:
        """Update an insight and recalculate its confidence and revision flag."""
        for ins in self._insights:
            if ins.id == insight_id:
                for key in updates:
                    if key not in {
                        "claim",
                        "evidence_for",
                        "evidence_against",
                        "status",
                        "updated_at_exp",
                    }:
                        raise ValueError(f"Cannot update insight field {key!r}")
                check_note(asdict(replace(ins, **updates)), Insight)
                for key, value in updates.items():
                    setattr(ins, key, value)
                ins.confidence = _compute_confidence(len(ins.evidence_for))
                ins.flagged_for_revision = _should_flag(
                    ins.evidence_for, ins.evidence_against
                )
                return
        logger.warning("Insight %s not found for update", insight_id)

    def retire_insight(self, insight_id: str) -> None:
        """Set an insight's status to 'retired'."""
        for ins in self._insights:
            if ins.id == insight_id:
                ins.status = "retired"
                return
        logger.warning("Insight %s not found for retirement", insight_id)

    @property
    def dead_ends(self) -> list[DeadEnd]:
        return list(self._dead_ends)

    def add_dead_end(self, dead_end: DeadEnd) -> None:
        """Add a dead end. Deduplicates by lesson; enforces sliding window of 15.

        A dead end of another shape is refused with ValueError, naming the field.
        """
        check_note(asdict(dead_end), DeadEnd)
        # Deduplicate: merge exp_ids into existing entry with same lesson
        for existing in self._dead_ends:
            if existing.lesson == dead_end.lesson:
                for eid in dead_end.exp_ids:
                    if eid not in existing.exp_ids:
                        existing.exp_ids.append(eid)
                return

        self._dead_ends.append(dead_end)

        if len(self._dead_ends) > MAX_DEAD_ENDS:
            self._dead_ends = self._dead_ends[-MAX_DEAD_ENDS:]

    @property
    def strategy(self) -> str:
        return self._strategy

    def update_strategy(self, text: str) -> None:
        """Overwrite strategy. Truncates to 30 lines."""
        lines = text.splitlines()
        if len(lines) > MAX_STRATEGY_LINES:
            lines = lines[:MAX_STRATEGY_LINES]
        self._strategy = "\n".join(lines)

    def parse_reflection_output(
        self, response: str, log: ExperimentLog
    ) -> Optional[str]:
        """Parse LLM reflection output, validate, and apply updates.

        Expected format:
            ```json
            {
              "insights": [...],
              "dead_ends": [...],
              "retire_insights": [...]
            }
            ```

            STRATEGY:
            Free-text strategy content...

        Returns error string on failure, None on success.
        """
        json_match = re.search(r"```json\s*\n(.*?)```", response, re.DOTALL)
        if not json_match:
            return "Reflection parse failed: no ```json``` block found"

        json_text = json_match.group(1).strip()
        try:
            data = read_json(json_text)
        except ValueError as exc:
            return f"Reflection parse failed: invalid JSON: {exc}"

        if not isinstance(data, dict):
            return f"Reflection parse failed: expected JSON object, got {type(data).__name__}"

        errors: list[str] = []

        for insight_id in data.get("retire_insights", []):
            self.retire_insight(insight_id)

        exp_counter = max((ins.created_at_exp for ins in self._insights), default=0)

        for ins_data in data.get("insights", []):
            if not isinstance(ins_data, dict):
                errors.append(f"Skipped non-dict insight: {ins_data!r}")
                continue

            claim = ins_data.get("claim", "")
            if claim == "":
                errors.append("Skipped insight with empty claim")
                continue

            insight = Insight(
                id=f"insight_{uuid.uuid4().hex[:8]}",
                created_at_exp=exp_counter + 1,
                updated_at_exp=exp_counter + 1,
                claim=claim,
                evidence_for=ins_data.get("evidence_for", []),
                evidence_against=ins_data.get("evidence_against", []),
            )
            try:
                err = self.add_insight(insight, log)
            except ValueError as error:
                errors.append(f"Skipped insight: {error}")
                continue
            exp_counter += 1
            if err:
                errors.append(err)

        for de_data in data.get("dead_ends", []):
            if not isinstance(de_data, dict):
                errors.append(f"Skipped non-dict dead_end: {de_data!r}")
                continue

            written = {
                name: de_data[name]
                for name in (
                    "exp_ids",
                    "params_summary",
                    "failure_type",
                    "reason",
                    "lesson",
                )
                if name in de_data
            }
            dead_end = DeadEnd(id=f"deadend_{uuid.uuid4().hex[:8]}", **written)
            try:
                self.add_dead_end(dead_end)
            except ValueError as error:
                errors.append(f"Skipped dead end: {error}")

        # Extract strategy (everything after "STRATEGY:" outside JSON block)
        strategy_match = re.search(r"STRATEGY:\s*\n(.*)", response, re.DOTALL)
        if strategy_match:
            strategy_text = strategy_match.group(1).strip()
            self.update_strategy(strategy_text)

        if errors:
            return "; ".join(errors)
        return None
