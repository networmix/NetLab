"""Tests for experiment log persistence, recovery, and prompt history."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

import pytest

from netlab.autoresearch.experiment_log import (
    SCORED_STATUSES,
    ExperimentLog,
    LogEntry,
)


def _make_entry(
    exp_id: str = "exp_001",
    params: dict | None = None,
    params_hash: str = "abc123",
    status: str = "success",
    metrics: dict | None = None,
    objective_score: float | None = 0.5,
    error_detail: str | None = None,
    execution_time_s: float | None = 1.0,
    seed: int = 42,
    timestamp: str | None = None,
) -> LogEntry:
    # Only a scored entry carries a score and metrics.
    scored = status in SCORED_STATUSES
    objective_score = objective_score if scored else None
    return LogEntry(
        exp_id=exp_id,
        params=params or {"x": 1},
        params_hash=params_hash,
        status=status,
        metrics=(metrics or {"m": 0.5}) if scored else None,
        objective_score=objective_score,
        error_detail=error_detail,
        execution_time_s=execution_time_s,
        seed=seed,
        timestamp=timestamp or datetime.now(timezone.utc).isoformat(),
        # The exact score these tests mean is the decimal they write.
        exact_score=None
        if objective_score is None
        else str(Fraction(str(objective_score))),
    )


class TestAppendAndRead:
    def test_append_and_read_five_entries(self, tmp_path: Path) -> None:
        """Append 5 entries, read — len == 5, field-by-field match."""
        log = ExperimentLog(tmp_path)
        written: list[LogEntry] = []
        for i in range(1, 6):
            entry = _make_entry(
                exp_id=f"exp_{i:03d}",
                params={"x": i},
                params_hash=f"hash_{i}",
                objective_score=i * 0.1,
                seed=i,
            )
            log.append(entry)
            written.append(entry)

        loaded = log.load()
        assert len(loaded) == 5

        for w, r in zip(written, loaded, strict=False):
            assert r.exp_id == w.exp_id
            assert r.params == w.params
            assert r.params_hash == w.params_hash
            assert r.status == w.status
            assert r.metrics == w.metrics
            assert r.objective_score == w.objective_score
            assert r.error_detail == w.error_detail
            assert r.execution_time_s == w.execution_time_s
            assert r.seed == w.seed
            assert r.timestamp == w.timestamp


class TestAtomicWrite:
    def test_no_tmp_file_persists(self, tmp_path: Path) -> None:
        """After append, no .tmp file remains."""
        log = ExperimentLog(tmp_path)
        log.append(_make_entry())

        files = list(tmp_path.iterdir())
        tmp_files = [f for f in files if f.suffix == ".tmp"]
        assert tmp_files == [], f"Temp files should not persist: {tmp_files}"
        assert (tmp_path / "experiment_log.jsonl").exists()


_GONE = object()
_TWICE = '"exact_score": "1", "exact_score": "99"'


def _row(**changes: object) -> str:
    """A log row of the default entry with fields changed, or removed with _GONE."""
    row = {**_make_entry().__dict__, **changes}
    return json.dumps({k: v for k, v in row.items() if v is not _GONE})


@pytest.mark.parametrize(
    ("tail", "message"),
    [
        (b"this is 30 bytes of garbage!!!\n", r"line 2: Expecting value"),
        (b'{"exp_id":', r"the last line is not complete"),
        (b"\n", r"line 2: Expecting value"),
        (b"[1, 2]\n", r"line 2: a row is a JSON object"),
        (_row(exact_score=_GONE).encode() + b"\n", r"line 2: no field exact_score"),
        (_row(colour="red").encode() + b"\n", r"line 2: unknown field colour"),
        (_row(status="done").encode() + b"\n", r"line 2: status must be a known"),
        (_row(seed="7").encode() + b"\n", r"line 2: seed must be an integer"),
        (_row(seed=True).encode() + b"\n", r"line 2: seed must be an integer"),
        (_row(exact_score="1/0").encode() + b"\n", r"line 2: exact_score must be a"),
        (_row(metrics=None).encode() + b"\n", r"line 2: a success entry needs metrics"),
        (
            _row(status="crash").encode() + b"\n",
            r"line 2: a crash entry takes no exact_score",
        ),
        (
            b'{"_type": "metadata", "config_hash": "h"}\n',
            r"line 2: metadata belongs on the first line",
        ),
        (b"\xff\n", r"line 2: not UTF-8 text"),
        (b"\n" + _row().encode() + b"\xff\n", r"line 3: not UTF-8 text"),
        (b'\n{"exp_id":', r"line 3: the last line is not complete"),
        # A member written twice has no single value, at any depth.
        (
            _row(exact_score="1").replace('"exact_score": "1"', _TWICE).encode()
            + b"\n",
            r"line 2: field 'exact_score' is written twice",
        ),
        (
            _row().replace('"m": 0.5', '"m": 0.5, "m": 2').encode() + b"\n",
            r"line 2: field 'm' is written twice",
        ),
        (_row(status=[]).encode() + b"\n", r"line 2: status must be a known"),
        # A number that is not finite is refused by the field that holds it.
        (
            _row().replace('"objective_score": 0.5', '"objective_score": NaN').encode()
            + b"\n",
            r"line 2: objective_score must be a finite number or null, not nan",
        ),
        (
            _row().replace('"m": 0.5', '"m": 1e999').encode() + b"\n",
            r"line 2: metrics must be a map from text to finite numbers or null, "
            r"not \{'m': inf\}",
        ),
        (
            _row(execution_time_s=-1e999).encode() + b"\n",
            r"line 2: execution_time_s must be a finite number or null, not -inf",
        ),
        (
            _row(params={"x": [1]}).encode() + b"\n",
            r"line 2: params must be a map from text to numbers, text or flags",
        ),
        (
            _row(metrics={"m": True}).encode() + b"\n",
            r"line 2: metrics must be a map from text to finite numbers or null",
        ),
    ],
)
def test_a_damaged_log_is_refused_and_left_as_it_is(tmp_path, tail, message):
    """Reading and appending name the file and line; the bytes stay as found."""
    log = ExperimentLog(tmp_path)
    log.append(_make_entry(exp_id="exp_001"))
    path = tmp_path / "experiment_log.jsonl"
    damaged = path.read_bytes() + tail
    path.write_bytes(damaged)
    for action in (log.load, lambda: log.append(_make_entry(exp_id="exp_002"))):
        with pytest.raises(ValueError, match=message) as error:
            action()
        assert str(path) in str(error.value)
        assert path.read_bytes() == damaged


@pytest.mark.parametrize(
    ("packages", "message"),
    [
        ([1], r"line 1: metadata: packages must be a map from text to packages"),
        ({"netlab": [1]}, r"line 1: metadata package netlab: a package is a JSON"),
        ({"netlab": {"version": 1}}, r"line 1: metadata package netlab: no field"),
        (
            {"netlab": {"version": 1, "source": None, "content": None}},
            r"line 1: metadata package netlab: version must be text",
        ),
    ],
)
def test_metadata_of_another_shape_is_refused(tmp_path, packages, message):
    path = tmp_path / "experiment_log.jsonl"
    line = {"_type": "metadata", "config_hash": "123", "packages": packages}
    damaged = (json.dumps(line) + "\n").encode()
    path.write_bytes(damaged)
    log = ExperimentLog(tmp_path)
    for action in (log.metadata, lambda: log.append(_make_entry())):
        with pytest.raises(ValueError, match=message):
            action()
        assert path.read_bytes() == damaged


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"status": "crash"}, "a crash entry"),
        ({"objective_score": float("nan")}, "objective_score must be a finite number"),
        ({"metrics": {"m": float("inf")}}, "metrics must be a map from text to finite"),
        ({"params": {"x": [1]}}, "params must be a map from text to numbers, text or"),
        # Keys that JSON would write as the same text: never written.
        ({"inputs": {1: "A", "1": "B"}}, "inputs must be a map from text to text"),
        ({"params": {1: 1, "1": 2}}, "params must be a map from text to numbers"),
        ({"metrics": {1: 1, "1": 2}}, "metrics must be a map from text to finite"),
        ({"params": {1: 1}}, "params must be a map from text to numbers"),
    ],
)
def test_an_entry_of_another_shape_is_not_logged(tmp_path, changes, message):
    """The row check that reads a log runs before an entry is written."""
    log = ExperimentLog(tmp_path)
    log.append(_make_entry(exp_id="exp_001"))
    path = tmp_path / "experiment_log.jsonl"
    before = path.read_bytes()
    entry = LogEntry(**{**_make_entry(exp_id="exp_002").__dict__, **changes})
    with pytest.raises(ValueError, match=f"exp_002 cannot be logged: {message}"):
        log.append(entry)
    assert path.read_bytes() == before
    assert [e.exp_id for e in log.load()] == ["exp_001"]


def test_an_integer_parameter_of_any_size_is_logged_and_read_back(tmp_path):
    """An integer is checked as an integer: 10**309 is never made a float."""
    log = ExperimentLog(tmp_path)
    entry = _make_entry(status="invalid_hypothesis", params={"a_links": 10**309})
    log.append(entry)
    assert log.load() == [entry]


@pytest.mark.parametrize(
    ("packages", "message"),
    [
        ({"ngraph": {"version": "1"}}, "metadata package ngraph: no field source"),
        ({1: {"version": "1", "source": None, "content": None}}, "packages must be a"),
        (
            {"ngraph": {"version": "1", "source": None, "content": 1}},
            "metadata package ngraph: content must be text or null, not 1",
        ),
    ],
)
def test_metadata_of_another_shape_is_not_written(tmp_path, packages, message):
    """The metadata check that reads a log runs before the metadata is written."""
    log = ExperimentLog(tmp_path)
    with pytest.raises(ValueError, match=f"metadata cannot be written: .*{message}"):
        log.write_config_hash("h", packages)
    assert not (tmp_path / "experiment_log.jsonl").exists()
    package = {"version": "1", "source": None, "content": None}
    log.write_config_hash("h", {"ngraph": package})
    assert log.metadata() == {
        "_type": "metadata",
        "config_hash": "h",
        "packages": {"ngraph": package},
    }


def test_metadata_starts_the_log(tmp_path):
    log = ExperimentLog(tmp_path)
    log.append(_make_entry())
    with pytest.raises(ValueError, match="already has lines; metadata comes first"):
        log.write_config_hash("h")


class TestCounterDerivation:
    def test_counter_from_published_records(self, tmp_path: Path) -> None:
        """Records exp_001..exp_010 => next_experiment_id == 'exp_011'."""
        results_dir = tmp_path / "results"
        results_dir.mkdir()
        for i in range(1, 11):
            (results_dir / f"exp_{i:03d}.run.json").write_text("{}")

        log = ExperimentLog(tmp_path)
        assert log.next_experiment_id() == "exp_011"

    def test_counter_from_empty(self, tmp_path: Path) -> None:
        """No records in results/ => next_experiment_id == 'exp_001'."""
        log = ExperimentLog(tmp_path)
        assert log.next_experiment_id() == "exp_001"

    def test_counter_ignores_other_files(self, tmp_path: Path) -> None:
        """Only exp_<number>.run.json files count."""
        results_dir = tmp_path / "results"
        results_dir.mkdir()
        (results_dir / "exp_005.run.json").write_text("{}")
        (results_dir / "exp_007").mkdir()
        (results_dir / "exp_008.json").write_text("{}")
        (results_dir / "other.run.json").write_text("{}")
        (results_dir / "exp_notanumber.run.json").write_text("{}")

        log = ExperimentLog(tmp_path)
        assert log.next_experiment_id() == "exp_006"


class TestBestDerivation:
    def test_best_entry_maximize(self, tmp_path: Path) -> None:
        """10 entries with known scores; best_entry picks score=0.9."""
        log = ExperimentLog(tmp_path)
        scores = [0.1, 0.5, 0.9, 0.3, 0.2, 0.7, 0.4, 0.6, 0.8, 0.05]
        for i, score in enumerate(scores, start=1):
            log.append(
                _make_entry(
                    exp_id=f"exp_{i:03d}",
                    objective_score=score,
                    params_hash=f"h{i}",
                )
            )

        best = log.best_entry()
        assert best is not None
        assert best.exp_id == "exp_003"
        assert best.objective_score == 0.9

    def test_best_entry_minimize(self, tmp_path: Path) -> None:
        """Minimized values are stored as negative scores; -0.1 ranks above -0.9."""
        log = ExperimentLog(tmp_path)
        scores = [-0.9, -0.1, -0.5]
        for i, score in enumerate(scores, start=1):
            log.append(
                _make_entry(
                    exp_id=f"exp_{i:03d}",
                    objective_score=score,
                    params_hash=f"h{i}",
                )
            )

        best = log.best_entry()
        assert best is not None
        assert best.exp_id == "exp_002"
        assert best.objective_score == -0.1

    def test_best_entry_no_scoreable(self, tmp_path: Path) -> None:
        """All entries have None score => best_entry returns None."""
        log = ExperimentLog(tmp_path)
        log.append(_make_entry(status="crash", objective_score=None, metrics=None))
        assert log.best_entry() is None


class TestHistoryWindowing:
    def test_windowed_history_25_entries(self, tmp_path: Path) -> None:
        """25 entries: result has last 10, top 5, summary with stats."""
        log = ExperimentLog(tmp_path)
        for i in range(1, 26):
            log.append(
                _make_entry(
                    exp_id=f"exp_{i:03d}",
                    objective_score=i * 0.04,  # 0.04..1.0
                    params={"x": i},
                    params_hash=f"h{i}",
                )
            )

        result = log.windowed_history(last_n=10, top_n=5)

        for i in range(16, 26):
            assert f"exp_{i:03d}" in result, f"Missing recent entry exp_{i:03d}"

        for i in range(21, 26):
            assert f"exp_{i:03d}" in result, f"Missing top entry exp_{i:03d}"

        assert "Total experiments: 25" in result
        assert "Min score:" in result
        assert "Max score:" in result
        assert "Mean score:" in result

    def test_char_budget(self, tmp_path: Path) -> None:
        """25 entries, budget=500 chars: fits in budget, has recent + best."""
        log = ExperimentLog(tmp_path)
        for i in range(1, 26):
            log.append(
                _make_entry(
                    exp_id=f"exp_{i:03d}",
                    objective_score=i * 0.04,
                    params={"x": i},
                    params_hash=f"h{i}",
                )
            )

        result = log.windowed_history(last_n=10, top_n=5, max_chars=500)
        assert len(result) <= 500

        assert "exp_025" in result

        recent_count = sum(1 for i in range(16, 26) if f"exp_{i:03d}" in result)
        tail_count = sum(1 for i in range(23, 26) if f"exp_{i:03d}" in result)
        assert recent_count >= 3 or tail_count >= 3, (
            f"Expected at least 3 recent entries, found {recent_count} recent, "
            f"{tail_count} from tail"
        )

    def test_empty_log(self, tmp_path: Path) -> None:
        """Empty log => descriptive message, no crash."""
        log = ExperimentLog(tmp_path)
        result = log.windowed_history()
        assert "No experiments" in result


class TestConfigHash:
    def test_config_hash_stored_and_retrieved(self, tmp_path: Path) -> None:
        """Write config hash, retrieve it, compare to a different hash."""
        log = ExperimentLog(tmp_path)
        log.write_config_hash("abc123")

        stored = log.config_hash()
        assert stored == "abc123"

        current_hash = "def456"
        config_changed = stored != current_hash
        assert config_changed is True

    def test_config_hash_none_when_empty(self, tmp_path: Path) -> None:
        """No entries => config_hash returns None."""
        log = ExperimentLog(tmp_path)
        assert log.config_hash() is None

    def test_config_hash_none_without_metadata(self, tmp_path: Path) -> None:
        """Entries exist but no metadata line => config_hash returns None."""
        log = ExperimentLog(tmp_path)
        log.append(_make_entry())
        assert log.config_hash() is None

    def test_config_hash_same_means_no_change(self, tmp_path: Path) -> None:
        """When stored hash matches current, no change detected."""
        log = ExperimentLog(tmp_path)
        log.write_config_hash("abc123")

        stored = log.config_hash()
        current_hash = "abc123"
        assert stored == current_hash


class TestEmptyLog:
    def test_read_nonexistent_file(self, tmp_path: Path) -> None:
        """Read from nonexistent file => empty list, no error."""
        log = ExperimentLog(tmp_path)
        entries = log.load()
        assert len(entries) == 0
        assert entries == []


class TestConsecutiveFailures:
    def test_all_success(self, tmp_path: Path) -> None:
        log = ExperimentLog(tmp_path)
        for i in range(3):
            log.append(_make_entry(exp_id=f"exp_{i:03d}", status="success"))
        assert log.consecutive_failures() == 0

    def test_trailing_failures(self, tmp_path: Path) -> None:
        log = ExperimentLog(tmp_path)
        log.append(_make_entry(exp_id="exp_001", status="success"))
        log.append(
            _make_entry(
                exp_id="exp_002",
                status="parse_error",
                objective_score=None,
                metrics=None,
            )
        )
        log.append(
            _make_entry(
                exp_id="exp_003",
                status="crash",
                objective_score=None,
                metrics=None,
            )
        )
        assert log.consecutive_failures() == 2

    def test_all_failures(self, tmp_path: Path) -> None:
        log = ExperimentLog(tmp_path)
        for i in range(5):
            log.append(
                _make_entry(
                    exp_id=f"exp_{i:03d}",
                    status="parse_error",
                    objective_score=None,
                    metrics=None,
                )
            )
        assert log.consecutive_failures() == 5

    def test_empty_log(self, tmp_path: Path) -> None:
        log = ExperimentLog(tmp_path)
        assert log.consecutive_failures() == 0

    def test_failure_then_success_resets(self, tmp_path: Path) -> None:
        log = ExperimentLog(tmp_path)
        log.append(
            _make_entry(
                exp_id="exp_001",
                status="crash",
                objective_score=None,
                metrics=None,
            )
        )
        log.append(_make_entry(exp_id="exp_002", status="success"))
        assert log.consecutive_failures() == 0


def test_cached_success_does_not_trip_circuit_breaker(tmp_path):
    log = ExperimentLog(tmp_path)
    log.append(_make_entry(status="cached"))
    assert log.consecutive_failures() == 0


def test_ids_include_logged_attempts_without_result_directories(tmp_path):
    log = ExperimentLog(tmp_path)
    log.append(_make_entry(exp_id="exp_009", status="parse_error"))
    assert log.next_experiment_id() == "exp_010"


def test_history_leaves_run_times_out_of_prompts(tmp_path):
    log = ExperimentLog(tmp_path)
    log.append(_make_entry(exp_id="exp_001", execution_time_s=1.0))
    first = log.windowed_history()
    other = ExperimentLog(tmp_path / "other")
    other.append(_make_entry(exp_id="exp_001", execution_time_s=7.5))
    assert other.windowed_history() == first
    assert "exp_001: status=success" in first
    assert [e.execution_time_s for e in other.load()] == [7.5]


def test_a_row_without_an_exact_score_is_an_explicit_error(tmp_path: Path) -> None:
    log = ExperimentLog(tmp_path)
    log.append(_make_entry(exp_id="exp_001", objective_score=3.0))
    row = json.loads((tmp_path / "experiment_log.jsonl").read_text().splitlines()[-1])
    del row["exact_score"]
    (tmp_path / "experiment_log.jsonl").write_text(json.dumps(row) + "\n")
    for read in (log.best_entry, log.windowed_history):
        with pytest.raises(ValueError, match="line 1: no field exact_score"):
            read()
