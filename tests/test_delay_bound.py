"""Delay bounds kept in model-job records and read back, each against a hand-derived value.

In ``delay_bound.yaml`` New York sends 80 to Chicago. The routes take 6.5 ms
(Cleveland, metric 20), 6.8 ms (Pittsburgh, 30) and 12.5 ms (Atlanta, 30),
and each first cable fails with chance 1/50 in ``cable-cut``. The eight cases
are, with their chance out of 125000 and the units delivered within 10 ms:

| case | cables cut | chance | route taken | within 10 ms |
| 0 | none | 117649 | Cleveland | 80 |
| 1 | Atlanta | 2401 | Cleveland | 80 |
| 2 | Atlanta, Cleveland | 49 | Pittsburgh | 80 |
| 3 | all three | 1 | none: nothing delivered | 0 |
| 4 | Atlanta, Pittsburgh | 49 | Cleveland | 80 |
| 5 | Cleveland | 2401 | Pittsburgh and Atlanta, 40 each | 40 |
| 6 | Cleveland, Pittsburgh | 49 | Atlanta | 0 |
| 7 | Pittsburgh | 2401 | Cleveland | 80 |

At ``delay_percentile: 95`` a case breaks the bound when more than 1/20 of
the 80 offered is late or lost: cases 3, 5 and 6.
"""

from __future__ import annotations

import re
from copy import deepcopy
from fractions import Fraction
from pathlib import Path
from unittest.mock import Mock, patch

import netlab_model as nm
import pytest
import yaml

import netlab
from netlab import ModelJob, read_run, run_jobs
from netlab.artifacts import fingerprint
from netlab.metrics.model import (
    equipment_totals,
    max_scale_factor,
    placement_bandwidth,
    scale_worst_case,
)
from netlab.results import Case, Delay, Quantity, Run
from netlab.run_record import _content_digest, _seal_record
from netlab.views import summary_text, summary_view
from tests.record_samples import (
    answer_of,
    answer_text,
    measured_column,
    verdicts,
    viewed_cases_of,
    with_wheel_identities,
)
from tests.test_study import _diamond, _record_file, _wire

MODEL = Path(__file__).parent / "data/models/delay_bound.yaml"
DIAMOND = Path(__file__).parent / "data/models/placement_diamond.yaml"
WITHIN = [80, 80, 80, 0, 80, 40, 0, 80]
CHANCES = [117649, 2401, 49, 1, 49, 2401, 49, 2401]


def _completed(record: Run) -> Run:
    assert record.status == "completed", record.issues
    return record


def _delays(
    record: Run, question: str, study: int = 0
) -> list[tuple[Case, Delay]] | None:
    if record.status != "completed":
        return None
    outcome = record[question]
    if outcome.status != "answered":
        return None
    return [
        (case, delay)
        for case in outcome.static_studies[study].judged_cases
        if case.has_delay_bounds and case.failure is None
        for delay in case.delay_within
    ]


def _worst(record: Run, question: str, study: int = 0) -> tuple[Case, Delay] | None:
    if record.status != "completed":
        return None
    studies = record[question].static_studies
    if studies:
        selected = studies[study]
        if selected.worst_delay is not None:
            assert selected.worst_delay_case is not None
            return selected.worst_delay_case, selected.worst_delay
    return None


@pytest.fixture(scope="module")
def delay_job(tmp_path_factory):
    out = tmp_path_factory.mktemp("delay")
    job = ModelJob("delay", MODEL, out / "delay.json", workers=1)
    _completed(run_jobs([job])["delay"])
    return job


@pytest.fixture(scope="module")
def record(delay_job):
    return read_run(delay_job.output)


@pytest.fixture(scope="module")
def delay_wire(delay_job):
    return _wire(delay_job.output)


def test_the_record_keeps_a_digest_for_its_delay_document(delay_wire):
    outcome = _outcome(delay_wire, "ny-chi-10ms")
    assert set(outcome["expected"]) == {"kind", "answer_sha256"}
    assert outcome["expected"] == {
        "kind": "placement",
        "answer_sha256": fingerprint(outcome["observation"]["document"]),
    }


def _slow_and_fast():
    # A to B over `slow` (metric 1, 5 ms) or `fast` (metric 2, 1 ms). With
    # `any: 1` the case with nothing failed has no weight: all 100 take
    # `slow`, none within 2 ms. With `slow` cut (all the weight), all take
    # `fast`, all within 2 ms.
    return {
        "units": {"time": "ms", "resolution": 1},
        "network": {
            "nodes": {"A": {}, "B": {}},
            "links": {
                "slow": {"ends": ["A", "B"], "capacity": 100, "metric": 1, "delay": 5},
                "fast": {"ends": ["A", "B"], "capacity": 100, "metric": 2, "delay": 1},
            },
        },
        "domains": {
            "net": {"nodes": "**", "forwarding": {"routing": "shortest_paths"}}
        },
        "demands": {"d": {"source": "A", "destination": "B", "rate": 100}},
        "failures": {"cut-slow": {"links": "slow", "any": 1}},
        "questions": {
            "fast": {
                "type": "placement",
                "demands": "d",
                "failures": "cut-slow",
                "max_delay": 2,
                "delay_percentile": 95,
            }
        },
    }


def _merge_then_split():
    # S sends 3 to T over `st` (1 ms). With `st` cut (chance 1/2), equal
    # splitting sends 2 over A (1 ms) and 1 over B (3 ms) into M, then 2 over
    # C (+2 ms) and 1 over D (+5 ms). The link loads fit 2 units within 4 ms
    # (A then C) or 1, so the engine refuses the count and the module gives
    # no verdict.
    links = {
        "sa": ("S", "A", 2, 1),
        "sb": ("S", "B", 1, 3),
        "am": ("A", "M", 2, 0),
        "bm": ("B", "M", 1, 0),
        "mc": ("M", "C", 2, 2),
        "md": ("M", "D", 1, 5),
        "ct": ("C", "T", 2, 0),
        "dt": ("D", "T", 1, 0),
        "st": ("S", "T", 3, 1),
    }
    return {
        "units": {"time": "ms", "resolution": 1},
        "network": {
            "nodes": {node: {} for a, b, _, _ in links.values() for node in (a, b)},
            "links": {
                name: {
                    "ends": [a, b],
                    "capacity": capacity,
                    "metric": 1,
                    "delay": delay,
                }
                for name, (a, b, capacity, delay) in links.items()
            },
        },
        "domains": {
            "net": {
                "nodes": "**",
                "forwarding": {
                    "routing": "shortest_paths",
                    "allocation": "equal",
                    "admission": "controlled",
                },
            }
        },
        "demands": {"d": {"source": "S", "destination": "T", "rate": 3}},
        "failures": {"cut": {"links": "st", "probability": 0.5}},
        "questions": {
            "refused": {
                "type": "placement",
                "demands": "d",
                "failures": "cut",
                "max_delay": 4,
                "delay_percentile": 50,
            }
        },
    }


@pytest.fixture(scope="module")
def small_jobs(tmp_path_factory):
    out = tmp_path_factory.mktemp("small")
    # Without a stated resolution NetGraph picks its own quantum.
    auto = yaml.safe_load(MODEL.read_text())
    del auto["units"]["resolution"]
    # A down with chance 1/2: its traffic is excused and nothing is offered.
    # With A up, all 100 take `slow` (5 ms), within 6 ms.
    source_down = _slow_and_fast()
    source_down["failures"] = {"a-down": {"nodes": "A", "probability": 0.5}}
    source_down["questions"]["fast"].update(failures="a-down", max_delay=6)
    jobs = [
        ModelJob("fast", _slow_and_fast(), out / "fast.json", workers=1),
        ModelJob("source_down", source_down, out / "down.json", workers=1),
        ModelJob("refused", _merge_then_split(), out / "refused.json", workers=1),
        ModelJob("auto", auto, out / "auto.json", names=("ny-chi-10ms",), workers=1),
        ModelJob("invalid", auto, out / "invalid.json", names=("absent",), workers=1),
    ]
    return jobs


@pytest.fixture(scope="module")
def small(small_jobs):
    return run_jobs(small_jobs)


def _outcome(record: dict, question: str) -> dict:
    (outcome,) = [q for q in record["questions"] if q["name"] == question]
    return outcome


def _cases(record: dict, question: str, study: int = 0) -> list[dict]:
    return answer_of(record, question)["result"]["studies"][study]["cases"]


# What the answer keeps


def test_the_answer_keeps_the_stated_bounds_and_groups(delay_wire):
    record = delay_wire
    result = answer_of(record, "mixed")["result"]
    assert result["delay_bounds"] == [{"key": 0, "limit": 10, "demands": ["ny-chi"]}]
    assert (result["delay_percentile"], result["time_unit"]) == (95, "ms")
    # A single number bounds all demands: one group without a key.
    assert answer_of(record, "two_sets")["result"]["delay_bounds"] == [
        {"key": None, "limit": 10, "demands": ["ny-chi"]}
    ]
    for question in ("loss_only", "utilization_only"):
        answer = answer_of(record, question)
        # No case breaks either bound; the questions differ by the model's
        # statement of their bounds, not by their answers.
        assert (answer["verdict"], answer["violations"]) == ("held", [])
        assert "delay_bounds" not in answer["result"]
        assert all(
            "delay_within" not in case for case in viewed_cases_of(record, question)
        )


def test_each_case_keeps_the_module_counts(delay_wire):
    record = delay_wire
    cases = viewed_cases_of(record, "ny-chi-10ms")
    assert [Fraction(case["chance"]) * 125000 for case in cases] == CHANCES
    assert [case["delay_within"] for case in cases] == [
        [
            {
                "key": 0,
                "within": within,
                "delivered": 0 if case == 3 else 80,
                "offered": 80,
            }
        ]
        for case, within in enumerate(WITHIN)
    ]
    # Each case breaking the bound is a violation row, its late share the value.
    assert [
        (row["case"], row["bound"], row["value"], row["limit"])
        for row in answer_of(record, "ny-chi-10ms")["violations"]
    ] == [
        (3, "max_delay", 1, "1/20"),
        (5, "max_delay", "1/2", "1/20"),
        (6, "max_delay", 1, "1/20"),
    ]


def test_an_empty_loss_list_states_no_bound(delay_wire):
    record = delay_wire
    # `max_loss: []` names no demands: the module judges the delay bound only.
    answer = answer_of(record, "empty_loss")
    assert {row["bound"] for row in answer["violations"]} == {"max_delay"}
    # A question without any bound has no verdict at all.
    only = answer_of(record, "empty_only")
    assert not {"verdict", "violations"} & only.keys()
    assert _seal_record(with_wheel_identities(record)).reuse_key


# Readings


def test_share_within_the_bound_per_case(record):
    cases = _delays(record, "ny-chi-10ms")
    assert [delay.share for _, delay in cases] == [1, 1, 1, 0, 1, Fraction(1, 2), 0, 1]
    case, delay = cases[5]
    assert (case.study, case.state, case.index) == ("cable-cut", (), 5)
    assert case.causes == (
        {
            "failure": "cable-cut",
            "effect": "down",
            "element": {"physical": "NYC-CLE"},
        },
    )
    assert delay == Delay(
        0,
        "ny-chi",
        Quantity(Fraction(10), "ms"),
        Quantity(Fraction(40), "Gb/s"),
        Quantity(Fraction(80), "Gb/s"),
        Quantity(Fraction(80), "Gb/s"),
    )


def test_worst_case_is_the_first_least_share(record):
    # Cases 3 and 6 both deliver none within 10 ms; case 3 comes first.
    case, worst = _worst(record, "ny-chi-10ms")
    assert case.index == 3
    assert worst.within == worst.delivered == Quantity(Fraction(0), "Gb/s")
    assert worst.offered == Quantity(Fraction(80), "Gb/s") and worst.share == 0
    # No route takes 6 ms or less: every case has share 0 and case 0 wins.
    case, worst = _worst(record, "ny-chi-6ms")
    assert (case.index, worst.share, worst.limit) == (0, 0, Quantity(Fraction(6), "ms"))


def test_drawn_share_of_the_delay_bound(record, delay_wire):
    # Seed 6 draws nothing cut 13 times, Cleveland twice (40 of 80 within)
    # and Pittsburgh once (all 80 within): 14 of 16 draws hold.
    cases = _cases(delay_wire, "drawn")
    assert [case["occurrences"] for case in cases] == [13, 2, 1]
    assert [[c["element"] for c in case["causes"]] for case in cases] == [
        [],
        [{"physical": "NYC-CLE"}],
        [{"physical": "NYC-PIT"}],
    ]
    assert [delay.share for _, delay in _delays(record, "drawn")] == [
        1,
        Fraction(1, 2),
        1,
    ]


def test_no_draws_has_no_share_but_its_reference_is_read(record):
    (reference,) = _delays(record, "no_draws")
    case, delay = reference
    assert (case.index, delay.share) == (0, 1)
    assert _worst(record, "no_draws") == reference


def test_studies_are_read_one_at_a_time_and_ties_go_to_the_first(record):
    # A single bound of 10 ms over all demands. Cutting Cleveland leaves 40
    # of 80 within; cutting Pittsburgh leaves all 80. Each `any: 1` gives its
    # case with nothing cut no weight.
    cle, pit = (_delays(record, "two_sets", study=i) for i in (0, 1))
    assert [(c.study, c.index, delay.key, delay.share) for c, delay in cle] == [
        ("cle-once", 0, None, 1),
        ("cle-once", 1, None, Fraction(1, 2)),
    ]
    assert [(c.study, c.index, delay.share) for c, delay in pit] == [
        ("pit-once", 0, 1),
        ("pit-once", 1, 1),
    ]
    assert _worst(record, "two_sets") == cle[1]
    assert _worst(record, "two_sets", study=1) == pit[0]


def test_weight_zero_reference_is_read_and_adds_nothing(small):
    record = _completed(small["fast"])
    (reference, before), (cut, after) = _delays(record, "fast")
    assert (reference.index, before.within.amount, before.offered.amount) == (0, 0, 100)
    assert (cut.index, after.within.amount, after.offered.amount) == (1, 100, 100)
    assert _worst(record, "fast") == (reference, before)
    assert record["fast"].verdict == "violated"


def test_a_case_offering_nothing_holds_and_sets_no_worst(small, small_jobs):
    record = _completed(small["source_down"])
    (up, healthy), (_, failed) = _delays(record, "fast")
    hundred, zero = Quantity(Fraction(100), "Gb/s"), Quantity(Fraction(0), "Gb/s")
    assert (healthy.within, healthy.delivered, healthy.offered) == (hundred,) * 3
    assert (failed.within, failed.delivered, failed.offered) == (zero,) * 3
    assert healthy.share == 1 and failed.share is None
    assert record["fast"].verdict == "held"
    assert _worst(record, "fast") == (up, healthy)
    assert answer_text(record, "fast") == [
        "held in 2 of 2 cases (worst: case 0, no failure; 100 of 100 Gb/s within 6 ms, "
        "at least 95% needed)"
        " · healthy 100 Gb/s"
        " · no case loses offered traffic · most excused 100 of 100 Gb/s, case 1"
        " · BW@90 0.000 · BAC 0.500"
    ]
    assert _seal_record(with_wheel_identities(_wire(small_jobs[1].output))).reuse_key


def test_delay_view_converts_a_finer_quantum_to_rates(small):
    # Without a stated resolution the quantum is finer than 1 Gb/s; the counts
    # are in its units and the verdict line converts them to the rate unit.
    record = _completed(small["auto"])
    q = record["ny-chi-10ms"].q
    assert q < 1
    cases = _delays(record, "ny-chi-10ms")
    assert [delay.within.amount for _, delay in cases] == WITHIN
    assert [delay.offered.amount for _, delay in cases] == [80] * 8
    assert cases[5][1].share == Fraction(1, 2)
    verdict, *_ = verdicts(record, "ny-chi-10ms")
    assert verdict.endswith("; 0 of 80 Gb/s for ny-chi within 10 ms)")


def test_typed_delay_quantities_convert_counts_once(tmp_path):
    model = _slow_and_fast()
    model["units"]["resolution"] = 0.5
    model["network"]["links"]["fast"]["capacity"] = 3
    model["demands"]["d"]["rate"] = 5
    model["questions"]["fast"]["max_delay"] = 1
    job = ModelJob("delay", model, tmp_path / "delay.json", workers=1)
    result = run_jobs([job])[job.row]
    reopened = read_run(job.output)
    counts = viewed_cases_of(_wire(job.output), "fast")[1]["delay_within"][0]
    assert (counts["within"], counts["delivered"], counts["offered"]) == (6, 6, 10)
    for run in (result, reopened):
        healthy, cut = run["/fast"].cases
        (reference,) = healthy.delay_within
        (delay,) = cut.delay_within
        assert healthy.weight == 0 and reference.share == 0
        assert delay.limit == Quantity(Fraction(1), "ms")
        assert delay.within == delay.delivered == Quantity(Fraction(3), "Gb/s")
        assert delay.offered == Quantity(Fraction(5), "Gb/s")
        assert delay.share == Fraction(3, 5)


def test_delay_readings_refuse_what_they_cannot_read(record):
    (study,) = record["loss_only"].static_studies
    assert study.worst_delay is None and study.worst_delay_case is None
    with pytest.raises(ValueError, match="no delay bound was measured"):
        _ = study.judged_cases[0].delay_within


def test_no_answer_and_a_refused_question_give_none(record, small):
    refused = small["refused"]
    outcome = _completed(refused)["refused"]
    assert outcome.status == "refused" and outcome.evidence is None
    (issue,) = outcome.issues
    assert issue["rule"] == "engine-refused"
    assert "case 1, demand 'd': ambiguous: node 'M'" in issue["message"]
    unanswered = small["invalid"]
    assert unanswered.status == "refused"
    for row, question in ((refused, "refused"), (unanswered, "ny-chi-10ms")):
        assert _delays(row, question) is None
        assert _worst(row, question) is None


# Overlapping groups under maintenance


def _drained(questions: dict) -> dict:
    """The model with demand group ``gold`` (80 + 20 Gb/s) and Pittsburgh or Cleveland drained.

    Each question asks under the two failure sets, cle-once and pit-once.
    """
    model = yaml.safe_load(MODEL.read_text())
    leaves = {
        **model["demands"],
        "ny-small": {"source": "ny", "destination": "chi", "rate": 20},
    }
    model["demands"] = {"gold": {"demands": leaves}}
    model["domains"]["net"]["drain"] = {"hard": "exclude"}
    model["maintenance"] = {
        "upgrade": {"select": {"nodes": ["pit", "cle"]}, "phases": [{"drain": "hard"}]}
    }
    studies = {
        "failures": ["cle-once", "pit-once"],
        "maintenance": {"upgrade": {"any": 1}},
    }
    model["questions"] = {
        name: {**question, **studies} for name, question in questions.items()
    }
    return model


@pytest.fixture(scope="module")
def groups_job(tmp_path_factory):
    # A parent group of 100 Gb/s and its two children (80 and 20), each with
    # its own limit, under two drains of the same two failure studies.
    model = _drained(
        {
            "groups": {
                "type": "placement",
                "demands": "gold",
                "max_delay": [
                    {"demands": "gold", "limit": 10},
                    {"demands": "gold/ny-chi", "limit": 7},
                    {"demands": "gold/ny-small", "limit": 13},
                ],
                "delay_percentile": 95,
            }
        }
    )
    out = tmp_path_factory.mktemp("groups")
    report = {
        "metrics": ["delivered"],
        "placement": "groups",
        "failure_study": "cle-once",
    }
    job = ModelJob(
        "groups", model, out / "groups.json", workers=1, **netlab.readings(report)
    )
    _completed(run_jobs([job])["groups"])
    return job


@pytest.fixture(scope="module")
def groups(groups_job):
    return read_run(groups_job.output)


@pytest.fixture(scope="module")
def groups_wire(groups_job):
    return _wire(groups_job.output)


def test_each_group_keeps_its_own_counts(groups, groups_wire):
    names = ["gold", "gold/ny-chi", "gold/ny-small"]
    answer = answer_of(groups_wire, "groups")
    assert [g["key"] for g in answer["result"]["delay_bounds"]] == [0, 1, 2]
    # Cleveland drained: both demands split equally over Pittsburgh (6.8 ms)
    # and Atlanta (12.5 ms). Within 10 ms the parent keeps 40 + 10 of 100,
    # within 7 ms ny-chi keeps 40 of 80, within 13 ms ny-small keeps 20 of 20.
    # Cutting Pittsburgh leaves Atlanta alone. Pittsburgh drained: all on
    # Cleveland (6.5 ms) until it is cut, then all on Atlanta.
    split, atlanta, cleveland = (50, 40, 20), (0, 0, 20), (100, 80, 20)
    wanted = {
        ("cle-once", "cle"): [split, split],
        ("pit-once", "cle"): [split, atlanta],
        ("cle-once", "pit"): [cleveland, atlanta],
        ("pit-once", "pit"): [cleveland, cleveland],
    }
    for index, study in enumerate(answer["result"]["studies"]):
        (((_, _, node),),) = (study["state"],)
        expected = [
            (case, key, name, within, offered)
            for case, counts in enumerate(wanted[(study["name"], node)])
            for key, (name, within, offered) in enumerate(
                zip(names, counts, (100, 80, 20), strict=True)
            )
        ]
        found = _delays(groups, "groups", study=index)
        assert [
            (
                case.index,
                delay.key,
                delay.demands,
                delay.within.amount,
                delay.offered.amount,
            )
            for case, delay in found
        ] == expected
        assert all(delay.delivered == delay.offered for _, delay in found)


def test_the_worst_case_is_the_first_least_share(groups):
    # Shares of 0 tie in the parent and ny-chi: the first group wins.
    case, worst = _worst(groups, "groups", study=1)
    assert (case.study, case.state, case.index, worst.demands) == (
        "pit-once",
        (("upgrade", "nodes", "cle"),),
        1,
        "gold",
    )
    assert (worst.within.amount, worst.offered.amount, worst.limit.amount) == (
        0,
        100,
        10,
    )
    # Within one case the parent and ny-chi tie at 1/2: the parent comes first.
    case, first = _worst(groups, "groups", study=0)
    assert (case.index, first.demands, first.within.amount, first.offered.amount) == (
        0,
        "gold",
        50,
        100,
    )
    # Each study's line names the same case and group, by the case's position
    # in the whole answer.
    judged = [line for line in verdicts(groups, "groups") if "(worst: " in line]
    broken = "max_delay 10 ms for at least 95% of gold, max_delay 7 ms for at least 95% of gold/ny-chi"
    assert judged == [
        "under cle-once during upgrade of cle: violated in 2 of 2 cases: "
        f"{broken} "
        "(worst: case 0, no failure; 50 of 100 Gb/s for gold within 10 ms)",
        "under pit-once during upgrade of cle: violated in 2 of 2 cases: "
        f"{broken} "
        "(worst: case 3, physical NYC-PIT down; 0 of 100 Gb/s for gold within 10 ms)",
        "under cle-once during upgrade of pit: violated in 1 of 2 cases: "
        f"{broken} "
        "(worst: case 5, physical NYC-CLE down; 0 of 100 Gb/s for gold within 10 ms)",
        "under pit-once during upgrade of pit: held in 2 of 2 cases "
        "(worst: case 6, no failure; 100 of 100 Gb/s for gold within 10 ms, at least 95% needed)",
    ]


def test_study_name_alone_cannot_choose_a_maintenance_state(groups):
    cases = [
        case
        for case in groups["groups"].cases
        if case.study == "pit-once" and case.index == 1
    ]
    assert [case.state for case in cases] == [
        (("upgrade", "nodes", "cle"),),
        (("upgrade", "nodes", "pit"),),
    ]
    assert [case.delay_within[0].share for case in cases] == [0, 1]
    with pytest.raises(
        ValueError, match="study 'pit-once' in several maintenance states"
    ):
        placement_bandwidth(groups, "groups", study="pit-once", probabilities=())
    with pytest.raises(
        ValueError, match="study 'pit-once' in several maintenance states"
    ):
        netlab.measure(
            groups,
            report={
                "metrics": ["delivered"],
                "placement": "groups",
                "failure_study": "pit-once",
            },
        )


# The record check


def _refused(tmp_path, record: dict, question: str, message: str) -> None:
    """No reading can open the damaged record, even when it names another question."""
    pattern = re.escape(f"Question {question!r}: ") + message
    with pytest.raises(ValueError, match=pattern):
        _record_file(tmp_path / "damaged.json", record)


def _case(answer: dict, index: int, study: int = 0) -> dict:
    return answer["result"]["studies"][study]["cases"][index]


def _row_in_another_study(answer: dict) -> None:
    answer["violations"].append({**answer["violations"][0], "study": "never-asked"})


_UNSEALED = "observation.document does not match expected.answer_sha256"


@pytest.mark.parametrize(
    ("question", "change", "message"),
    [
        # Counts that cannot hold: 81 of 80 within, or a group that does not
        # sum its demands.
        (
            "ny-chi-10ms",
            lambda a: measured_column(a, "case.delay_within", 5)[0][0].update(
                within=81
            ),
            "delay counts need 0 <= within <= delivered <= offered",
        ),
        (
            "ny-chi-10ms",
            lambda a: measured_column(a, "case.delay_within", 5)[0][0].update(
                delivered=79
            ),
            "delay delivered units disagree with the demands",
        ),
        (
            "ny-chi-10ms",
            lambda a: measured_column(a, "demand.delivered_units", 5).__setitem__(
                0, 79
            ),
            "delivered units disagree with the leaves",
        ),
        # 41 of 80 within still breaks the bound, but by another share.
        (
            "ny-chi-10ms",
            lambda a: measured_column(a, "case.delay_within", 5)[0][0].update(
                within=41
            ),
            "delay violations disagree with the measured delay counts",
        ),
        # The verdict or the violation rows disagree with the counts.
        (
            "ny-chi-10ms",
            lambda a: a.update(verdict="held"),
            "breaks must agree with the verdict",
        ),
        (
            "loss_only",
            lambda a: a.update(verdict="violated"),
            "breaks must agree with the verdict",
        ),
        (
            "ny-chi-10ms",
            lambda a: a["violations"].pop(1),
            "delay violations disagree with the measured delay counts",
        ),
        (
            "ny-chi-10ms",
            lambda a: a["violations"][1].update(limit="1/10"),
            "delay violations disagree with the measured delay counts",
        ),
        (
            "ny-chi-10ms",
            lambda a: a["violations"][0].update(case=8),
            "violation must name a measured case of this answer",
        ),
        (
            "ny-chi-10ms",
            _row_in_another_study,
            "violation must name a measured case of this answer",
        ),
        (
            "ny-chi-10ms",
            lambda a: a.pop("verdict"),
            "required field when 'violations' is present",
        ),
        (
            "ny-chi-10ms",
            lambda a: _case(a, 5)["readings"].update(
                {"case.delay_within": {"unavailable": "not_recorded"}}
            ),
            "a delay bound needs a reading for each judged case",
        ),
        (
            "ny-chi-10ms",
            lambda a: _case(a, 5).update(index=9),
            "expected case index 5",
        ),
        # Valid in isolation, but different from the unit and the limit of the model.
        (
            "ny-chi-10ms",
            lambda a: a["result"].update(time_unit="s"),
            "must be 'ms', by question 'ny-chi-10ms'",
        ),
        (
            "ny-chi-10ms",
            lambda a: a["result"]["delay_bounds"][0].update(limit=11),
            "item 0 of max_delay is not the one that question 'ny-chi-10ms' has",
        ),
        # Consistent on their own, but not the answer the run published.
        (
            "empty_only",
            lambda a: a.update(verdict="held", violations=[]),
            _UNSEALED,
        ),
    ],
)
def test_a_changed_answer_is_refused_by_every_reading(
    delay_wire, question, change, message, tmp_path
):
    changed = deepcopy(delay_wire)
    change(answer_of(changed, question))
    _refused(tmp_path, changed, question, f"(answers .*: )?{re.escape(message)}")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (
            lambda a: measured_column(a, "case.delay_within", 5)[0][0].update(
                within=81
            ),
            "delay counts need 0 <= within <= delivered <= offered",
        ),
        (
            lambda a: a["violations"].pop(1),
            "delay violations disagree with the measured delay counts",
        ),
        (lambda a: a.update(verdict="held"), "breaks must agree with the verdict"),
    ],
)
def test_a_resealed_answer_still_meets_the_module_check(
    delay_wire, change, message, tmp_path
):
    # The fingerprint is recomputed after the change: NetLab-Model's check of
    # the document still refuses counts, rows and verdict that disagree.
    changed = deepcopy(delay_wire)
    outcome = _outcome(changed, "ny-chi-10ms")
    change(answer_of(changed, "ny-chi-10ms"))
    outcome["expected"]["answer_sha256"] = fingerprint(
        outcome["observation"]["document"]
    )
    _refused(tmp_path, changed, "ny-chi-10ms", f"answers .*: {re.escape(message)}")


@pytest.mark.parametrize(
    ("field", "amount", "message"),
    [
        ("delivered", 90, "delay delivered units disagree with the demands"),
        ("offered", 110, "delay offered units disagree with the demands"),
    ],
)
def test_group_totals_are_the_sums_over_their_demands(
    groups_wire, field, amount, message, tmp_path
):
    # The parent group sums both demands (80 + 20), each field on its own.
    changed = deepcopy(groups_wire)
    measured_column(answer_of(changed, "groups"), "case.delay_within", 0)[0][0][
        field
    ] = amount
    _refused(
        tmp_path, changed, "groups", f"answers .*/delay_within/0/{field}: {message}"
    )


def test_each_study_keeps_its_own_maintenance_state(groups_wire, tmp_path):
    changed = deepcopy(groups_wire)
    studies = answer_of(changed, "groups")["result"]["studies"]
    # Study 3 (pit-once, Pittsburgh drained) takes study 1's Cleveland drain.
    studies[3]["state"] = deepcopy(studies[1]["state"])
    _refused(tmp_path, changed, "groups", "answers .*: duplicate study and plan state")


# Validate once on open and keep all selected answers checked.


@pytest.fixture(scope="module")
def kinds(tmp_path_factory):
    model = _drained(
        {
            "scale": {"type": "max_scale", "resolution": 0.01, "demands": "gold"},
            "flow": {"type": "max_flow", "source": "ny", "destination": "chi"},
        }
    )
    out = tmp_path_factory.mktemp("kinds")
    job = ModelJob("kinds", model, out / "kinds.json", workers=1)
    _completed(run_jobs([job])["kinds"])
    return job


def test_each_answer_is_checked_once_at_open(kinds, groups_job):
    visits = Mock(wraps=nm.build_answers)
    with patch.object(nm, "build_answers", visits):
        row = read_run(kinds.output)
        assert tuple(row) == ("flow", "scale")
        assert visits.call_count == 2
        worst = scale_worst_case(row, "scale")
        assert worst.scale == max_scale_factor(row, "scale")
        assert answer_text(row, "scale")[0].startswith("scale ")
        assert row["flow"].cases[0].pairs
        assert summary_text(summary_view(row))
        assert visits.call_count == 2
        groups = read_run(groups_job.output)
        assert visits.call_count == 3
        assert _delays(groups, "groups")
        assert groups["groups"].cases[0].delay_within
        assert answer_text(groups, "groups")
        assert visits.call_count == 3


def test_open_checks_answers_a_reading_does_not_use(delay_wire, kinds, tmp_path):
    changed = deepcopy(delay_wire)
    measured_column(answer_of(changed, "loss_only"), "demand.delivered_units", 5)[0] = 0
    _refused(tmp_path, changed, "loss_only", "answers ")
    original = _wire(kinds.output)
    changed = deepcopy(original)
    studies = answer_of(changed, "flow")["result"]["studies"]
    studies[3]["state"] = deepcopy(studies[1]["state"])
    _refused(tmp_path, changed, "flow", "answers ")
    changed = deepcopy(original)
    del _outcome(changed, "flow")["observation"]["document"]
    _refused(
        tmp_path,
        changed,
        "flow",
        re.escape("observation.document is missing or invalid"),
    )
    for field in ("requested_questions", "packages"):
        changed = deepcopy(original)
        if field == "packages":
            del changed["provenance"][field]
        else:
            del changed[field]
        with pytest.raises(ValueError, match=field):
            _record_file(tmp_path / "damaged.json", changed)


@pytest.mark.parametrize("question", ["loss_only", "empty_only"])
def test_the_bandwidth_reading_checks_the_record(
    record, delay_wire, question, tmp_path
):
    assert placement_bandwidth(record, question, probabilities=()).area == Fraction(
        124999, 125000
    )
    changed = deepcopy(delay_wire)
    answer = answer_of(changed, question)
    measured_column(answer, "demand.delivered_units", 5)[0] = 0
    measured_column(answer, "delivery.delivered_units", 5)[0] = 0
    _refused(tmp_path, changed, question, "")


# Refused and unanswered questions


@pytest.fixture(scope="module")
def partial(tmp_path_factory):
    # The delay question is refused (see `_merge_then_split`), and so is a
    # max-scale question without demands; a placement scaled by it is not
    # answered. A loss bound and a max-flow question are answered.
    model = _merge_then_split()
    model["questions"]["loss"] = {
        "type": "placement",
        "demands": "d",
        "failures": "cut",
        "max_loss": 3,
    }
    model["questions"]["flow"] = {
        "type": "max_flow",
        "source": "S",
        "destination": "T",
        "failures": "cut",
    }
    model["questions"]["most"] = {"type": "max_scale", "resolution": 0.01}
    model["questions"]["scaled"] = {
        "type": "placement",
        "demands": "d",
        "scale": "most",
    }
    out = tmp_path_factory.mktemp("partial")
    job = ModelJob("partial", model, out / "partial.json", workers=1)
    return job, _completed(run_jobs([job])["partial"])


def test_a_refused_question_reads_as_none_beside_answered_ones(partial, capsys):
    job, record = partial
    shapes = {
        name: (record[name].status, record[name].evidence, record[name].missing_inputs)
        for name in record
        if record[name].status != "answered"
    }
    assert shapes == {
        "most": ("refused", None, ()),
        "refused": ("refused", None, ()),
        "scaled": ("not_answered", None, ("most",)),
    }
    assert record["refused"].issues and record["most"].issues
    assert record["scaled"].issues == ()
    assert record.reuse_key is None
    for name in ("refused", "scaled"):
        assert not record[name].cases
        assert placement_bandwidth(record, name, probabilities=()) is None
        assert not answer_text(record, name)[0].startswith("healthy")
    assert _delays(record, "refused") is None
    assert max_scale_factor(record, "most") is None
    assert answer_text(record, "most")[0].startswith("refused: ")
    assert answer_text(record, "scaled") == ["not answered: Missing inputs: most"]
    # Both the direct route and the two detours deliver all three units.
    assert placement_bandwidth(record, "loss", probabilities=()).area == Fraction(1)
    assert record["flow"].cases[0].pairs
    assert "healthy " in answer_text(record, "loss")[0]


_ISSUES = [{"rule": "engine-refused", "message": "m", "elements": []}]


def test_a_model_without_questions_has_nothing_to_read(tmp_path):
    # Its record completes and prices its equipment, but is not reused.
    model = _slow_and_fast()
    del model["questions"]
    job = ModelJob(
        "empty", model, tmp_path / "empty.json", workers=1, price_equipment=True
    )
    record = _completed(run_jobs([job])["empty"])
    assert record.names == () and tuple(record) == ()
    assert _seal_record(with_wheel_identities(_wire(job.output))).reuse_key is None
    assert equipment_totals(record) is not None
    assert summary_text(summary_view(record)) == "empty"
    for field in ("questions", "requested_questions"):
        with pytest.raises(ValueError, match=field):
            _record_file(tmp_path / "damaged.json", {**_wire(job.output), field: {}})


@pytest.mark.parametrize(
    ("question", "change", "field"),
    [
        # A refusal without a rule, and one that is not an issue at all.
        ("refused", lambda q: q.update(issues=[{}]), "issues[0]"),
        ("refused", lambda q: q.update(issues=[None]), "issues[0]"),
        # A message or a place the command cannot print.
        (
            "refused",
            lambda q: q.update(issues=[{**q["issues"][0], "message": None}]),
            "issues[0]",
        ),
        (
            "refused",
            lambda q: q.update(issues=[{**q["issues"][0], "places": [{}]}]),
            "issues[0]",
        ),
        # A missing input that is not a name.
        ("scaled", lambda q: q.update(missing_inputs=[None]), "missing_inputs[0]"),
        ("scaled", lambda q: q.update(missing_inputs=[1]), "missing_inputs[0]"),
        # A status that is not a string, and a deleted reason field.
        ("refused", lambda q: q.update(status=[]), "status"),
        ("refused", lambda q: q.pop("issues"), "issues"),
        ("scaled", lambda q: q.pop("missing_inputs"), "missing_inputs"),
        ("refused", lambda q: q.pop("expected"), "expected"),
    ],
)
def test_a_refusal_reason_must_be_readable(partial, question, change, field, tmp_path):
    job, record = partial
    assert record[question].reason
    changed = _wire(job.output)
    change(_outcome(changed, question))
    _refused(tmp_path, changed, question, re.escape(field))


def test_a_named_question_must_be_published(tmp_path):
    # A model with a selected question cannot reopen as an empty result.
    job = ModelJob("diamond", DIAMOND, tmp_path / "diamond.json", names=("cut",))
    record = _completed(run_jobs([job])["diamond"])
    assert record.names == tuple(record) == ("cut",)
    changed = _wire(job.output)
    changed["questions"] = changed["requested_questions"] = []
    with pytest.raises(
        ValueError, match="requested_questions and questions must match model order"
    ):
        _record_file(tmp_path / "damaged.json", changed)


def test_a_record_names_each_question_once(partial, tmp_path):
    job, _ = partial
    changed = _wire(job.output)
    changed["questions"].append(deepcopy(_outcome(changed, "loss")))
    changed["requested_questions"].append("loss")
    with pytest.raises(
        ValueError, match="requested_questions and questions must match model order"
    ):
        _record_file(tmp_path / "damaged.json", changed)


def _answers_of(question: dict) -> list[dict]:
    return question["observation"]["document"]["answers"]


@pytest.mark.parametrize(
    ("question", "change", "message"),
    [
        # A status the runner never writes, or none.
        ("loss", lambda q: q.update(status="answred"), "status is missing or invalid"),
        ("loss", lambda q: q.update(status=None), "status is missing or invalid"),
        ("loss", lambda q: q.pop("status"), "status is missing or invalid"),
        # A status that contradicts the answer attached to it.
        (
            "loss",
            lambda q: q.update(status="refused", issues=_ISSUES),
            "status does not match the attached answer",
        ),
        (
            "flow",
            lambda q: q.update(status="not_answered", missing_inputs=["x"]),
            "status does not match the attached answer",
        ),
        (
            "refused",
            lambda q: q.update(expected={"kind": "placement"}),
            "status does not match the attached answer",
        ),
        # A refusal without its reason, or not answered with a refusal.
        ("refused", lambda q: q.update(issues=[]), "issues is missing or invalid"),
        ("refused", lambda q: q.update(issues=None), "issues is missing or invalid"),
        (
            "refused",
            lambda q: q.update(missing_inputs=["x"]),
            "missing_inputs is missing or invalid",
        ),
        (
            "refused",
            lambda q: q.update(status="not_answered"),
            "missing_inputs is missing or invalid",
        ),
        ("scaled", lambda q: q.update(missing_inputs=[]), "missing_inputs is missing"),
        ("scaled", lambda q: q.update(issues=_ISSUES), "issues is missing or invalid"),
        (
            "scaled",
            lambda q: q.update(observation={"kind": "placement"}),
            "status does not match the attached answer",
        ),
        # An answered question with refusals, without an answer or a request.
        (
            "loss",
            lambda q: q.update(issues=_ISSUES),
            "status does not match issues or missing_inputs",
        ),
        (
            "loss",
            lambda q: q.update(observation=None),
            "observation is missing or invalid",
        ),
        ("flow", lambda q: q.pop("expected"), "expected is missing or invalid"),
        ("flow", lambda q: q.update(expected=None), "expected is missing or invalid"),
        # A study without its cases, or an answer to another question.
        (
            "loss",
            lambda q: _answers_of(q)[0]["result"]["studies"][0].pop("cases"),
            "answers /answers/0/result/studies/0",
        ),
        (
            "flow",
            lambda q: _answers_of(q)[0].update(question="loss"),
            "answers /answers/0/type: the question of the model has another type",
        ),
    ],
)
def test_only_a_genuine_refusal_is_skipped(
    partial, question, change, message, tmp_path
):
    job, _ = partial
    changed = _wire(job.output)
    change(_outcome(changed, question))
    _refused(tmp_path, changed, question, ".*" + re.escape(message))


# The command


def test_the_record_checks_a_lone_reference_before_its_verdict(
    record, delay_wire, tmp_path
):
    # The zero-draw study prints no worst case. Its reference still has evidence.
    assert verdicts(record, "no_draws") == ["held in the healthy reference (0 draws)"]
    changed = deepcopy(delay_wire)
    measured_column(answer_of(changed, "no_draws"), "case.delay_within", 0)[0][0][
        "within"
    ] = 79
    _refused(tmp_path, changed, "no_draws", re.escape(_UNSEALED))


def test_a_record_checks_questions_without_a_verdict(kinds, tmp_path):
    diamond = ModelJob(
        "diamond", DIAMOND, tmp_path / "diamond.json", names=("cut",), workers=1
    )
    flow_job = ModelJob(
        "flow", kinds.model, tmp_path / "flow.json", names=("flow",), workers=1
    )
    jobs = (diamond, flow_job)
    run_jobs(jobs)
    unbounded, flow = (_wire(job.output) for job in jobs)
    measured_column(answer_of(unbounded, "cut"), "demand.delivered_units", 0)[0] = 9
    _cases(flow, "flow")[0]["pairs"][0]["result"]["delivered_units"] = None
    for row, name in ((unbounded, "cut"), (flow, "flow")):
        _refused(tmp_path, row, name, "answers /answers/0/result/studies/0")


def test_verdict_line_names_the_worst_delay_case(record):
    assert verdicts(record, "ny-chi-10ms") == [
        "violated in 3 of 8 cases: max_delay 10 ms for at least 95% of ny-chi "
        "(worst: case 3, physical NYC-ATL down, "
        "physical NYC-CLE down, physical NYC-PIT down; 0 of 80 Gb/s for ny-chi "
        "within 10 ms)",
        # Of 125000, all cables are down in 1 case, and the short way in 2451.
        "traffic lost with chance 0.001%, 0.001% of the offered volume",
        "max_delay 10 ms for at least 95% of ny-chi broken with chance 2.0%",
    ]
    assert verdicts(record, "drawn") == [
        "violated in 2 of 16 draws: max_delay 10 ms for at least 95% of ny-chi "
        "(worst: case 1, physical NYC-CLE down; "
        "40 of 80 Gb/s for ny-chi within 10 ms)",
        "traffic lost in 0% of draws",
        "max_delay 10 ms for at least 95% of ny-chi broken in 12.5% of draws",
    ]
    assert verdicts(record, "two_sets") == [
        "under cle-once: violated in 1 of 2 cases: max_delay 10 ms for at least 95% of "
        "the traffic (worst: case 1, physical NYC-CLE down; 40 of 80 Gb/s within 10 ms)",
        "under cle-once: traffic lost with chance 0%",
        "under cle-once: max_delay 10 ms for at least 95% of the traffic broken with chance 100%",
        "under pit-once: held in 2 of 2 cases (worst: case 2, no failure; "
        "80 of 80 Gb/s within 10 ms, at least 95% needed)",
    ]
    # One judged case: the verdict alone, as for a maximum scale.
    assert verdicts(record, "no_draws") == ["held in the healthy reference (0 draws)"]
    assert verdicts(record, "loss_only")[0] == "held in 8 of 8 cases"


def test_compare_refuses_a_row_the_record_check_refuses(tmp_path):
    report = {
        "metrics": ["delivered", "bac"],
        "placement": "cut",
        "failure_study": "cut-bd",
        "bw_levels": [0.95],
        "axis": "bd-cap",
        "baseline": 5,
        "claims": {
            "more": {"variant": 11, "metric": "delivered", "normalization": "ratio"}
        },
        "family": ["more"],
        "significance": 0.05,
    }
    rows = _diamond(tmp_path, report)
    records = run_jobs(rows)
    assert netlab.compare(rows, records, report=report)["pairs"] == (("5", "11"),)
    damaged = _wire(rows[1].output)
    measured_column(answer_of(damaged, "cut"), "demand.delivered_units", 0)[0] = 5
    with pytest.raises(
        ValueError,
        match="Record '11': Question 'cut': answers /answers/0/result/studies/0/cases/0",
    ):
        _record_file(tmp_path / "damaged.json", damaged)


def test_published_limit_must_match_the_position_in_the_model(tmp_path):
    from netlab.metrics.losses import placement_losses

    job = ModelJob("row", MODEL, tmp_path / "row.json", names=("drawn",), workers=1)
    run_jobs([job])
    losses = placement_losses(read_run(job.output), "drawn")
    (measured,) = losses.limits
    assert measured.violation_rate == losses.violation_rate
    assert (measured.violation_rate.count, measured.violation_rate.draws) == (2, 16)

    # A scalar covering the entire roster is valid in isolation, but the
    # question declares a list with one item, numbered zero.
    record = _wire(job.output)
    (question,) = record["questions"]
    document = question["observation"]["document"]
    (answer,) = document["answers"]
    result = answer["result"]
    result["delay_bounds"][0]["key"] = None
    for study in result["studies"]:
        for case in study["cases"]:
            reading = case["readings"]["case.delay_within"]
            if reading != "control":
                reading["values"][0][0]["key"] = None
    for witness in answer["violations"]:
        del witness["key"]
    nm.build_answers(document)
    question["expected"]["answer_sha256"] = fingerprint(document)
    with pytest.raises(ValueError, match="max_delay"):
        _seal_record(record)


def test_checked_delay_bounds_keep_both_endpoints(delay_wire, tmp_path):
    changed = deepcopy(delay_wire)
    question = "ny-chi-10ms"
    answer = answer_of(changed, question)
    counts = measured_column(answer, "case.delay_within", 5)[0][0]
    counts["within"] = [39, 41]
    row = next(row for row in answer["violations"] if row["case"] == 5)
    row["value"] = ["39/80", "41/80"]
    outcome = _outcome(changed, question)
    outcome["expected"]["answer_sha256"] = fingerprint(
        outcome["observation"]["document"]
    )
    changed["content_sha256"] = _content_digest(changed)
    record = _record_file(tmp_path / "bounded.json", changed)
    case = record[question].cases[5]
    (delay,) = case.delay_within
    assert delay.within == (
        Quantity(Fraction(39), "Gb/s"),
        Quantity(Fraction(41), "Gb/s"),
    )
    assert delay.share == (Fraction(39, 80), Fraction(41, 80))
    row = next(row for row in record[question].violations if row["case"] == 5)
    assert row["value"] == (Fraction(39, 80), Fraction(41, 80))


@pytest.mark.parametrize(("percentile", "verdict"), [(30, "held"), (70, "violated")])
def test_bounded_delay_in_readers_and_exports(tmp_path, capsys, percentile, verdict):
    from csv import DictReader
    from io import StringIO

    from netlab._case_limits import limits_view
    from netlab.cli import main
    from netlab.views import ScreenStudy, case_view, screen_summary, table_view

    model = _merge_then_split()
    model["questions"]["refused"]["delay_percentile"] = percentile
    job = ModelJob("delay", model, tmp_path / "delay.json", workers=1)
    result = run_jobs([job])["delay"]
    reopened = read_run(job.output)
    for record in (result, reopened):
        outcome = record["refused"]
        assert outcome.verdict == verdict
        case = outcome.cases[1]
        (delay,) = case.delay_within
        share = Fraction(1, 3), Fraction(2, 3)
        assert delay.share == outcome.static_studies[0].least_delay_share == share
        assert [row["value"] for row in outcome.violations] == (
            [share] if verdict == "violated" else []
        )
        (limit,) = limits_view(record, outcome, 0, case, late=True)["rows"]
        assert [part["exact"] for part in limit["within"]] == ["1/1", "2/1"]
        assert [part["exact"] for part in limit["value"]] == ["1/3", "2/3"]
        assert limit["late"] is None and not limit["can_find_late"]
        view = case_view(outcome, 1)
        if verdict == "violated":
            (violation,) = view["violations"]
            assert [part["exact"] for part in violation["value"]] == ["1/3", "2/3"]
        assert "1 to 2 of 3 Gb/s within 4 ms" in answer_text(record, "refused")[0]
    main(["inspect", str(job.output), "--question", "refused", "--case", "1"])
    assert "1 to 2 of 3 Gb/s within 4 ms" in capsys.readouterr().out
    study = ScreenStudy.from_summaries([screen_summary(reopened)])
    query = {"selection": {"question": "refused"}, "table": "cases"}
    table = table_view(study, **query)
    row = next(row for row in table["rows"] if row["case"] == 1)
    assert row["in_time"] == "1 to 2 of 3 Gb/s within 4 ms"
    exported = DictReader(StringIO(table_view(study, **query, format="csv")))
    assert (
        next(row for row in exported if row["case"] == "1")["in_time"] == row["in_time"]
    )


def test_least_timely_share_can_take_its_endpoints_from_different_cases():
    from types import SimpleNamespace

    from netlab.metrics.model import _worst_delay

    limit, offered = Quantity(Fraction(3), "ms"), Quantity(Fraction(10), "Gb/s")

    def case(low, high):
        within = Quantity(Fraction(low), "Gb/s"), Quantity(Fraction(high), "Gb/s")
        delay = Delay(None, None, limit, within, offered, offered)
        return SimpleNamespace(
            has_delay_bounds=True, failure=None, delay_within=(delay,)
        )

    first, second = case(5, 8), case(6, 7)
    for cases in ((first, second), (second, first)):
        found, delay, least = _worst_delay(cases)
        assert found is second and delay is second.delay_within[0]
        assert least == (Fraction(1, 2), Fraction(7, 10))
