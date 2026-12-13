"""Tests for research memory storage, evidence rules, and prompt rendering."""

from __future__ import annotations

from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

import pytest

from netlab.autoresearch.experiment_log import ExperimentLog, LogEntry
from netlab.autoresearch.memory import (
    DeadEnd,
    Insight,
    ResearchMemory,
)


def _make_entry(
    exp_id: str = "exp_001",
    params: dict | None = None,
    params_hash: str = "abc123",
    status: str = "success",
    metrics: dict | None = None,
    objective_score: float | None = 0.5,
    seed: int = 42,
) -> LogEntry:
    return LogEntry(
        exp_id=exp_id,
        params=params or {"x": 1},
        params_hash=params_hash,
        status=status,
        metrics=metrics or ({"m": 0.5} if status == "success" else None),
        objective_score=objective_score,
        error_detail=None,
        execution_time_s=1.0,
        seed=seed,
        timestamp=datetime.now(timezone.utc).isoformat(),
        exact_score=None
        if objective_score is None
        else str(Fraction(str(objective_score))),
    )


def _make_log(tmp_path: Path, n: int = 10) -> ExperimentLog:
    """Create an ExperimentLog with n entries (exp_001 .. exp_NNN)."""
    log = ExperimentLog(tmp_path)
    for i in range(1, n + 1):
        log.append(
            _make_entry(
                exp_id=f"exp_{i:03d}",
                params_hash=f"h{i}",
                objective_score=i * 0.1,
            )
        )
    return log


def _make_insight(
    insight_id: str = "ins_001",
    evidence_for: list[str] | None = None,
    evidence_against: list[str] | None = None,
    claim: str = "Test claim",
) -> Insight:
    return Insight(
        id=insight_id,
        created_at_exp=1,
        updated_at_exp=1,
        claim=claim,
        evidence_for=evidence_for or ["exp_001", "exp_002"],
        evidence_against=evidence_against or [],
    )


class TestInsightMinEvidence:
    def test_rejected_with_1_evidence(self, tmp_path: Path) -> None:
        """add_insight with 1 evidence_for is rejected."""
        log = _make_log(tmp_path)
        mem = ResearchMemory(tmp_path / "memory")

        ins = _make_insight(evidence_for=["exp_001"])
        err = mem.add_insight(ins, log)

        assert err is not None
        assert "minimum 2" in err
        assert len(mem.active_insights) == 0


class TestInsightAccepted:
    def test_accepted_with_2_evidence(self, tmp_path: Path) -> None:
        """add_insight with 2 evidence_for is accepted; confidence == tentative."""
        log = _make_log(tmp_path)
        mem = ResearchMemory(tmp_path / "memory")

        ins = _make_insight(evidence_for=["exp_001", "exp_002"])
        err = mem.add_insight(ins, log)

        assert err is None
        assert len(mem.active_insights) == 1
        assert mem.active_insights[0].confidence == "tentative"


class TestConfidenceUpgrade:
    def test_moderate_at_4_evidence(self, tmp_path: Path) -> None:
        """Adding a 3rd and 4th experiment upgrades confidence to moderate."""
        log = _make_log(tmp_path)
        mem = ResearchMemory(tmp_path / "memory")

        ins = _make_insight(evidence_for=["exp_001", "exp_002"])
        mem.add_insight(ins, log)

        # Add 3rd experiment -> still tentative (2-3 = tentative)
        mem.update_insight(
            "ins_001",
            {"evidence_for": ["exp_001", "exp_002", "exp_003"], "updated_at_exp": 3},
        )
        assert mem.active_insights[0].confidence == "tentative"

        # Add 4th experiment -> moderate
        mem.update_insight(
            "ins_001",
            {
                "evidence_for": ["exp_001", "exp_002", "exp_003", "exp_004"],
                "updated_at_exp": 4,
            },
        )
        assert mem.active_insights[0].confidence == "moderate"


class TestConfidenceStrong:
    def test_strong_at_5_evidence(self, tmp_path: Path) -> None:
        """Adding a 5th experiment upgrades confidence to strong."""
        log = _make_log(tmp_path)
        mem = ResearchMemory(tmp_path / "memory")

        ins = _make_insight(
            evidence_for=["exp_001", "exp_002", "exp_003", "exp_004", "exp_005"]
        )
        mem.add_insight(ins, log)

        assert mem.active_insights[0].confidence == "strong"


class TestInsightLimit:
    def test_21st_insight_rejected(self, tmp_path: Path) -> None:
        """Attempting to add 21st active insight is rejected."""
        log = _make_log(tmp_path, n=50)
        mem = ResearchMemory(tmp_path / "memory")

        for i in range(1, 21):
            ins = _make_insight(
                insight_id=f"ins_{i:03d}",
                evidence_for=[f"exp_{2 * i - 1:03d}", f"exp_{2 * i:03d}"],
                claim=f"Claim {i}",
            )
            err = mem.add_insight(ins, log)
            assert err is None, f"Insight {i} should have been accepted: {err}"

        assert len(mem.active_insights) == 20

        ins21 = _make_insight(
            insight_id="ins_021",
            evidence_for=["exp_041", "exp_042"],
            claim="Claim 21",
        )
        err = mem.add_insight(ins21, log)
        assert err is not None
        assert "limit" in err.lower()
        assert len(mem.active_insights) == 20


class TestRetireAndAdd:
    def test_retire_frees_slot(self, tmp_path: Path) -> None:
        """Retire 1 insight, then add a new one => 20 active, retired has status."""
        log = _make_log(tmp_path, n=50)
        mem = ResearchMemory(tmp_path / "memory")

        for i in range(1, 21):
            ins = _make_insight(
                insight_id=f"ins_{i:03d}",
                evidence_for=[f"exp_{2 * i - 1:03d}", f"exp_{2 * i:03d}"],
                claim=f"Claim {i}",
            )
            mem.add_insight(ins, log)

        assert len(mem.active_insights) == 20

        mem.retire_insight("ins_001")
        assert len(mem.active_insights) == 19

        retired = [ins for ins in mem._insights if ins.id == "ins_001"]
        assert len(retired) == 1
        assert retired[0].status == "retired"

        new_ins = _make_insight(
            insight_id="ins_new",
            evidence_for=["exp_041", "exp_042"],
            claim="New claim",
        )
        err = mem.add_insight(new_ins, log)
        assert err is None
        assert len(mem.active_insights) == 20


class TestContradictionFlag:
    def test_flagged_at_half_ratio(self, tmp_path: Path) -> None:
        """evidence_for: 4, evidence_against: 2 => ratio 0.5 => flagged."""
        log = _make_log(tmp_path)
        mem = ResearchMemory(tmp_path / "memory")

        ins = _make_insight(
            evidence_for=["exp_001", "exp_002", "exp_003", "exp_004"],
            evidence_against=["exp_005", "exp_006"],
        )
        mem.add_insight(ins, log)

        assert mem.active_insights[0].flagged_for_revision is True

    def test_not_flagged_below_half(self, tmp_path: Path) -> None:
        """evidence_for: 4, evidence_against: 1 => ratio 0.25 => not flagged."""
        log = _make_log(tmp_path)
        mem = ResearchMemory(tmp_path / "memory")

        ins = _make_insight(
            evidence_for=["exp_001", "exp_002", "exp_003", "exp_004"],
            evidence_against=["exp_005"],
        )
        mem.add_insight(ins, log)

        assert mem.active_insights[0].flagged_for_revision is False


class TestDeadEndDedup:
    def test_same_lesson_merges(self, tmp_path: Path) -> None:
        """Two dead ends with same lesson => 1 entry with both exp_ids."""
        mem = ResearchMemory(tmp_path / "memory")

        de1 = DeadEnd(
            id="de_001",
            exp_ids=["exp_001"],
            params_summary="x=1",
            failure_type="crash",
            reason="OOM",
            lesson="X causes OOM",
        )
        de2 = DeadEnd(
            id="de_002",
            exp_ids=["exp_002"],
            params_summary="x=2",
            failure_type="crash",
            reason="OOM again",
            lesson="X causes OOM",
        )

        mem.add_dead_end(de1)
        mem.add_dead_end(de2)

        assert len(mem.dead_ends) == 1
        assert "exp_001" in mem.dead_ends[0].exp_ids
        assert "exp_002" in mem.dead_ends[0].exp_ids


class TestDeadEndWindow:
    def test_16_dead_ends_keeps_15(self, tmp_path: Path) -> None:
        """Adding 16 dead ends with different lessons => 15 kept, oldest dropped."""
        mem = ResearchMemory(tmp_path / "memory")

        for i in range(1, 17):
            de = DeadEnd(
                id=f"de_{i:03d}",
                exp_ids=[f"exp_{i:03d}"],
                params_summary=f"x={i}",
                failure_type="crash",
                reason=f"Reason {i}",
                lesson=f"Lesson {i}",
            )
            mem.add_dead_end(de)

        assert len(mem.dead_ends) == 15
        # Oldest (lesson "Lesson 1") should be dropped
        lessons = {de.lesson for de in mem.dead_ends}
        assert "Lesson 1" not in lessons
        assert "Lesson 16" in lessons


class TestStrategyLineLimit:
    def test_40_lines_truncated_to_30(self, tmp_path: Path) -> None:
        """Writing 40-line strategy => stored <= 30 lines."""
        mem = ResearchMemory(tmp_path / "memory")

        text = "\n".join(f"Line {i}" for i in range(1, 41))
        mem.update_strategy(text)

        stored_lines = mem.strategy.splitlines()
        assert len(stored_lines) <= 30
        assert stored_lines[0] == "Line 1"
        assert stored_lines[-1] == "Line 30"


class TestInvalidExpId:
    def test_nonexistent_exp_rejected(self, tmp_path: Path) -> None:
        """Insight citing exp_999 not in log is rejected."""
        log = _make_log(tmp_path, n=5)
        mem = ResearchMemory(tmp_path / "memory")

        ins = _make_insight(evidence_for=["exp_001", "exp_999"])
        err = mem.add_insight(ins, log)

        assert err is not None
        assert "exp_999" in err
        assert len(mem.active_insights) == 0


class TestReflectionParse:
    def test_valid_reflection(self, tmp_path: Path) -> None:
        """Valid JSON + strategy markdown parsed correctly."""
        log = _make_log(tmp_path)
        mem = ResearchMemory(tmp_path / "memory")

        response = (
            "Here are my reflections:\n\n"
            "```json\n"
            "{\n"
            '  "insights": [\n'
            "    {\n"
            '      "claim": "Higher x improves score",\n'
            '      "evidence_for": ["exp_001", "exp_002"],\n'
            '      "evidence_against": []\n'
            "    }\n"
            "  ],\n"
            '  "dead_ends": [\n'
            "    {\n"
            '      "params_summary": "x=100",\n'
            '      "failure_type": "crash",\n'
            '      "reason": "OOM",\n'
            '      "lesson": "Keep x below 50"\n'
            "    }\n"
            "  ],\n"
            '  "retire_insights": []\n'
            "}\n"
            "```\n\n"
            "STRATEGY:\n"
            "Focus on exploring x in range 10-50.\n"
            "Avoid values above 50.\n"
        )

        err = mem.parse_reflection_output(response, log)

        assert err is None
        assert len(mem.active_insights) == 1
        assert mem.active_insights[0].claim == "Higher x improves score"
        assert mem.active_insights[0].confidence == "tentative"
        assert len(mem.dead_ends) == 1
        assert mem.dead_ends[0].lesson == "Keep x below 50"
        assert "exploring x" in mem.strategy

    def test_malformed_output_returns_error(self, tmp_path: Path) -> None:
        """Malformed reflection output returns error string."""
        log = _make_log(tmp_path)
        mem = ResearchMemory(tmp_path / "memory")

        response = "This is just some text with no JSON block at all."
        err = mem.parse_reflection_output(response, log)

        assert err is not None
        assert "parse failed" in err.lower()

    def test_invalid_json_returns_error(self, tmp_path: Path) -> None:
        """Invalid JSON inside fenced block returns error."""
        log = _make_log(tmp_path)
        mem = ResearchMemory(tmp_path / "memory")

        response = "```json\n{broken json\n```\n"
        err = mem.parse_reflection_output(response, log)

        assert err is not None
        assert "invalid JSON" in err

    def test_reflection_notes_of_another_shape_are_skipped(self, tmp_path: Path):
        """A note is applied only with each field of its kind, written once."""
        log = _make_log(tmp_path, n=5)
        mem = ResearchMemory(tmp_path / "memory")
        response = (
            '```json\n{"insights": [{"claim": "a", "evidence_for": "exp_001"}],'
            ' "dead_ends": [{"exp_ids": "exp_002", "lesson": "b"}]}\n```\n'
        )
        err = mem.parse_reflection_output(response, log)
        assert err == (
            "Skipped insight: evidence_for must be a list of experiment ids, "
            "not 'exp_001'; Skipped dead end: exp_ids must be a list of "
            "experiment ids, not 'exp_002'"
        )
        assert mem.active_insights == [] and mem.dead_ends == []
        twice = '```json\n{"insights": [{"claim": "a", "claim": "b"}]}\n```\n'
        err = mem.parse_reflection_output(twice, log)
        assert err == (
            "Reflection parse failed: invalid JSON: field 'claim' is written twice"
        )

    def test_reflection_invalid_exp_id(self, tmp_path: Path) -> None:
        """Reflection citing nonexistent exp_id produces error for that insight."""
        log = _make_log(tmp_path, n=5)
        mem = ResearchMemory(tmp_path / "memory")

        response = (
            "```json\n"
            "{\n"
            '  "insights": [\n'
            "    {\n"
            '      "claim": "Some claim",\n'
            '      "evidence_for": ["exp_001", "exp_999"],\n'
            '      "evidence_against": []\n'
            "    }\n"
            "  ],\n"
            '  "dead_ends": [],\n'
            '  "retire_insights": []\n'
            "}\n"
            "```\n"
        )

        err = mem.parse_reflection_output(response, log)
        assert err is not None
        assert "exp_999" in err
        assert len(mem.active_insights) == 0


class TestLoadEmpty:
    def test_empty_dir(self, tmp_path: Path) -> None:
        """Empty memory dir => all collections empty, no errors."""
        mem_dir = tmp_path / "memory"
        mem_dir.mkdir()

        mem = ResearchMemory(mem_dir)
        mem.load()

        assert mem.active_insights == []
        assert mem.dead_ends == []
        assert mem.strategy == ""

    def test_nonexistent_dir(self, tmp_path: Path) -> None:
        """Non-existent memory dir => created on load, all empty."""
        mem_dir = tmp_path / "memory_new"

        mem = ResearchMemory(mem_dir)
        mem.load()

        assert mem_dir.exists()
        assert mem.active_insights == []
        assert mem.dead_ends == []
        assert mem.strategy == ""


@pytest.mark.parametrize(
    ("name", "line", "reason"),
    [
        ("insights.jsonl", "{truncated", "Expecting property name"),
        ("insights.jsonl", "[]", "a note is a JSON object"),
        ("dead_ends.jsonl", '{"id": "d1", "colour": "red"}', "unknown field colour"),
        ("dead_ends.jsonl", "", "Expecting value"),
        # Valid JSON of another shape: each field is written once, of its kind.
        (
            "insights.jsonl",
            '{"id":"i","created_at_exp":1,"updated_at_exp":1,"claim":"avoid",'
            '"claim":"choose","evidence_for":["exp_001"]}',
            "field 'claim' is written twice",
        ),
        (
            "insights.jsonl",
            '{"id":"i","created_at_exp":1,"updated_at_exp":1,"claim":"a",'
            '"evidence_for":"exp_001"}',
            "evidence_for must be a list of experiment ids, not 'exp_001'",
        ),
        (
            "insights.jsonl",
            '{"id":"i","created_at_exp":1,"updated_at_exp":1,"claim":"a",'
            '"evidence_for":null}',
            "evidence_for must be a list of experiment ids, not None",
        ),
        (
            "insights.jsonl",
            '{"id":"i","created_at_exp":1,"updated_at_exp":1,"claim":"a",'
            '"status":"gone"}',
            "status must be one of active, retired, contradicted",
        ),
        ("insights.jsonl", '{"id":"i","created_at_exp":1}', "no field updated_at_exp"),
        ("dead_ends.jsonl", '{"id":"d1","exp_ids":"exp_001"}', "exp_ids must be a"),
        ("dead_ends.jsonl", '{"id":"d1","lesson":{"a":1,"a":2}}', "'a' is written"),
    ],
)
def test_damaged_notes_are_refused_with_file_and_line(tmp_path, name, line, reason):
    mem_dir = tmp_path / "memory"
    mem = ResearchMemory(mem_dir)
    mem.load()
    mem.add_dead_end(DeadEnd(id="d0", lesson="keep"))
    mem.save()
    path = mem_dir / name
    damaged = path.read_bytes() + line.encode() + b"\n"
    path.write_bytes(damaged)
    second = 2 if name == "dead_ends.jsonl" else 1
    with pytest.raises(ValueError, match=rf"{name} line {second}: .*{reason}"):
        ResearchMemory(mem_dir).load()
    assert path.read_bytes() == damaged


@pytest.mark.parametrize(
    ("add", "message"),
    [
        (
            lambda mem, log: mem.add_dead_end(
                DeadEnd("d", exp_ids="exp_001", lesson="skip")
            ),
            "exp_ids must be a list of experiment ids, not 'exp_001'",
        ),
        (
            lambda mem, log: mem.add_dead_end(DeadEnd("d", lesson=float("nan"))),
            "lesson must be text, not nan",
        ),
        (
            lambda mem, log: mem.add_insight(
                Insight("i", 1, 1, "avoid", ["exp_001", "exp_002"], status="gone"),
                log,
            ),
            "status must be one of active, retired, contradicted, not 'gone'",
        ),
        (
            lambda mem, log: mem.add_insight(
                Insight("i", 1, 1, "avoid", "exp_001"),
                log,
            ),
            "evidence_for must be a list of experiment ids, not 'exp_001'",
        ),
        (
            lambda mem, log: mem.update_insight("kept", {"evidence_for": None}),
            "evidence_for must be a list of experiment ids, not None",
        ),
    ],
)
def test_a_note_of_another_shape_is_not_added(tmp_path, add, message):
    """The note check that reads the notes runs before a note is added."""
    log = _make_log(tmp_path, n=2)
    mem_dir = tmp_path / "memory"
    mem = ResearchMemory(mem_dir)
    mem.load()
    kept = _make_insight(insight_id="kept")
    assert mem.add_insight(kept, log) is None
    mem.save()
    before = {p.name: p.read_bytes() for p in mem_dir.iterdir()}
    with pytest.raises(ValueError, match=message):
        add(mem, log)
    assert mem.active_insights == [kept] and mem.dead_ends == []
    mem.save()
    assert {p.name: p.read_bytes() for p in mem_dir.iterdir()} == before
    ResearchMemory(mem_dir).load()


def test_notes_changed_in_place_are_not_saved(tmp_path):
    """Notes are objects their holders may change: save checks each before any write."""
    log = _make_log(tmp_path, n=2)
    mem_dir = tmp_path / "memory"
    mem = ResearchMemory(mem_dir)
    mem.load()
    insight = _make_insight(insight_id="i")
    assert mem.add_insight(insight, log) is None
    mem.add_dead_end(DeadEnd("d", exp_ids=["exp_001"], lesson="skip"))
    mem.save()
    before = {p.name: p.read_bytes() for p in mem_dir.iterdir()}
    mem.update_strategy("changed")
    mem.dead_ends[0].exp_ids = "exp_001"
    with pytest.raises(
        ValueError,
        match="Notes not saved: DeadEnd 'd': exp_ids must be a list of experiment ids",
    ):
        mem.save()
    assert {p.name: p.read_bytes() for p in mem_dir.iterdir()} == before
    reread = ResearchMemory(mem_dir)
    reread.load()
    assert reread.active_insights == [insight]


class TestRoundTrip:
    def test_save_and_reload(self, tmp_path: Path) -> None:
        """Save 3 insights + 5 dead_ends + strategy, reload => all match."""
        log = _make_log(tmp_path, n=20)
        mem_dir = tmp_path / "memory"
        mem = ResearchMemory(mem_dir)

        for i in range(1, 4):
            ins = _make_insight(
                insight_id=f"ins_{i:03d}",
                evidence_for=[f"exp_{2 * i - 1:03d}", f"exp_{2 * i:03d}"],
                claim=f"Claim {i}",
            )
            err = mem.add_insight(ins, log)
            assert err is None

        for i in range(1, 6):
            de = DeadEnd(
                id=f"de_{i:03d}",
                exp_ids=[f"exp_{i:03d}"],
                params_summary=f"x={i}",
                failure_type="crash",
                reason=f"Reason {i}",
                lesson=f"Lesson {i}",
            )
            mem.add_dead_end(de)

        mem.update_strategy("Focus on parameter x.\nAvoid y > 10.")

        mem.save()

        mem2 = ResearchMemory(mem_dir)
        mem2.load()

        assert len(mem2.active_insights) == 3
        for i, ins in enumerate(mem2.active_insights, start=1):
            assert ins.id == f"ins_{i:03d}"
            assert ins.claim == f"Claim {i}"
            assert ins.confidence == "tentative"
            assert ins.status == "active"

        assert len(mem2.dead_ends) == 5
        for i, de in enumerate(mem2.dead_ends, start=1):
            assert de.lesson == f"Lesson {i}"

        assert mem2.strategy == "Focus on parameter x.\nAvoid y > 10."


class TestProtocolCompliance:
    """Verify ResearchMemory satisfies the ResearchMemoryLike protocol from prompt.py."""

    def test_satisfies_protocol(self, tmp_path: Path) -> None:
        from netlab.autoresearch.prompt import (
            DeadEndLike,
            InsightLike,
            ResearchMemoryLike,
        )

        log = _make_log(tmp_path)
        mem_dir = tmp_path / "memory"
        mem = ResearchMemory(mem_dir)

        assert isinstance(mem, ResearchMemoryLike)

        ins = _make_insight()
        mem.add_insight(ins, log)
        assert isinstance(mem.active_insights[0], InsightLike)

        de = DeadEnd(
            id="de_001",
            exp_ids=["exp_001"],
            params_summary="x=1",
            failure_type="crash",
            reason="OOM",
            lesson="Avoid x=1",
        )
        mem.add_dead_end(de)
        assert isinstance(mem.dead_ends[0], DeadEndLike)

    def test_render_memory_section(self, tmp_path: Path) -> None:
        """render_memory_section works with a real ResearchMemory."""
        from netlab.autoresearch.prompt import render_memory_section

        log = _make_log(tmp_path)
        mem_dir = tmp_path / "memory"
        mem = ResearchMemory(mem_dir)

        assert render_memory_section(mem) == ""

        ins = _make_insight(claim="Higher x is better")
        mem.add_insight(ins, log)
        mem.update_strategy("Try x > 5.")

        result = render_memory_section(mem)
        assert "Higher x is better" in result
        assert "Try x > 5." in result
        assert "Research Notes" in result
