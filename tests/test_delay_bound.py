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
from netlab.artifacts import fingerprint
from netlab.cli import _answer_line, _show_jobs
from netlab.jobs import ModelJob, run_jobs
from netlab.metrics import model as metrics_model
from netlab.metrics.model import (
    DelayCase,
    equipment_totals,
    max_scale_factor,
    placement_bandwidth,
    scale_worst_case,
)
from netlab.run_record import check_observations, run_key
from tests.record_samples import answer_of, with_wheel_identities
from tests.test_study import _diamond

MODEL = Path(__file__).parent / "data/models/delay_bound.yaml"
DIAMOND = Path(__file__).parent / "data/models/placement_diamond.yaml"
WITHIN = [80, 80, 80, 0, 80, 40, 0, 80]
CHANCES = [117649, 2401, 49, 1, 49, 2401, 49, 2401]


def _completed(record: dict) -> dict:
    assert record["status"] == "completed", record["issues"]
    return record


def _bounded(record: dict, question: str) -> dict | None:
    answer = metrics_model._answered(record, question, "placement")
    if answer is not None and "delay_bounds" not in answer["result"]:
        raise ValueError(f"Question {question!r} states no max_delay bound")
    return answer


def _delays(record: dict, question: str, study: int = 0) -> list[DelayCase] | None:
    """One study's delay counts per judged case and group, as the verdict line reads them."""
    answer = _bounded(record, question)
    if answer is None:
        return None
    selected = answer["result"]["studies"][study]
    return metrics_model._delay_cases(answer, selected, metrics_model._judged(selected))


def _worst(record: dict, question: str, study: int | None = None) -> DelayCase | None:
    """The judged case and group with the least share, as the verdict line reads it."""
    answer = _bounded(record, question)
    if answer is None:
        return None
    studies = answer["result"]["studies"]
    selected_studies = studies if study is None else (studies[study],)
    return metrics_model._least(
        case
        for selected in selected_studies
        for case in metrics_model._delay_cases(
            answer, selected, metrics_model._judged(selected)
        )
    )


@pytest.fixture(scope="module")
def record(tmp_path_factory):
    out = tmp_path_factory.mktemp("delay")
    job = ModelJob("delay", MODEL, out / "delay.json", workers=1)
    return _completed(run_jobs([job])["delay"])


def test_the_metrics_guide_names_the_digest_a_delay_record_keeps(record):
    (outcome,) = [q for q in record["questions"] if q["name"] == "ny-chi-10ms"]
    assert set(outcome["expected"]) == {"kind", "answer_sha256"}
    guide = (Path(__file__).resolve().parents[1] / "metrics.md").read_text()
    paragraph = guide.split("The run record keeps what the module states.", 1)[1]
    paragraph = paragraph.split("\n\n", 1)[0]
    # Each digest the guide describes is one the record keeps.
    digests = [
        sentence
        for sentence in re.split(r"(?<=\.)\s+", paragraph)
        if "digest" in sentence
    ]
    named = [re.findall(r"`expected\.(\w+)`", sentence) for sentence in digests]
    assert digests and all(named)
    assert {field for fields in named for field in fields} <= set(outcome["expected"])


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
            }
        },
    }


@pytest.fixture(scope="module")
def small(tmp_path_factory):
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
    ]
    return run_jobs(jobs)


def _outcome(record: dict, question: str) -> dict:
    (outcome,) = [q for q in record["questions"] if q["name"] == question]
    return outcome


def _cases(record: dict, question: str, study: int = 0) -> list[dict]:
    return answer_of(record, question)["result"]["studies"][study]["cases"]


# What the answer keeps


def test_the_answer_keeps_the_stated_bounds_and_groups(record):
    result = answer_of(record, "mixed")["result"]
    assert result["delay_bounds"] == [
        {"key": "ny-chi", "limit": 10, "demands": ["ny-chi"]}
    ]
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
        assert all("delay_within" not in case for case in _cases(record, question))


def test_each_case_keeps_the_module_counts(record):
    cases = _cases(record, "ny-chi-10ms")
    assert [Fraction(case["chance"]) * 125000 for case in cases] == CHANCES
    assert [case["delay_within"] for case in cases] == [
        [
            {
                "key": "ny-chi",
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


def test_an_empty_loss_map_states_no_bound(record):
    # `max_loss: {}` names no demands: the module judges the delay bound only.
    answer = answer_of(record, "empty_loss")
    assert {row["bound"] for row in answer["violations"]} == {"max_delay"}
    # A question without any bound has no verdict at all.
    only = answer_of(record, "empty_only")
    assert not {"verdict", "violations"} & only.keys()
    assert run_key(with_wheel_identities(record))


# Readings


def test_share_within_the_bound_per_case(record):
    cases = _delays(record, "ny-chi-10ms")
    assert [case.share for case in cases] == [1, 1, 1, 0, 1, Fraction(1, 2), 0, 1]
    assert cases[5] == DelayCase(
        "cable-cut",
        [],
        5,
        [
            {
                "failure": "cable-cut",
                "effect": "down",
                "element": {"physical": "NYC-CLE"},
            }
        ],
        "ny-chi",
        Fraction(10),
        40,
        80,
        80,
    )


def test_worst_case_is_the_first_least_share(record):
    # Cases 3 and 6 both deliver none within 10 ms; case 3 comes first.
    worst = _worst(record, "ny-chi-10ms")
    assert (worst.case, worst.within, worst.delivered, worst.offered) == (3, 0, 0, 80)
    assert worst.share == 0
    # No route takes 6 ms or less: every case has share 0 and case 0 wins.
    worst = _worst(record, "ny-chi-6ms")
    assert (worst.case, worst.share, worst.limit) == (0, 0, 6)


def test_drawn_share_of_the_delay_bound(record):
    # Seed 6 draws nothing cut 13 times, Cleveland twice (40 of 80 within)
    # and Pittsburgh once (all 80 within): 14 of 16 draws hold.
    cases = _cases(record, "drawn")
    assert [case["occurrences"] for case in cases] == [13, 2, 1]
    assert [[c["element"] for c in case["causes"]] for case in cases] == [
        [],
        [{"physical": "NYC-CLE"}],
        [{"physical": "NYC-PIT"}],
    ]
    assert [case.share for case in _delays(record, "drawn")] == [
        1,
        Fraction(1, 2),
        1,
    ]


def test_no_draws_has_no_share_but_its_reference_is_read(record):
    (reference,) = _delays(record, "no_draws")
    assert (reference.case, reference.share) == (0, 1)
    assert _worst(record, "no_draws") == reference


def test_studies_are_read_one_at_a_time_and_ties_go_to_the_first(record):
    # A single bound of 10 ms over all demands. Cutting Cleveland leaves 40
    # of 80 within; cutting Pittsburgh leaves all 80. Each `any: 1` gives its
    # case with nothing cut no weight.
    cle, pit = (_delays(record, "two_sets", study=i) for i in (0, 1))
    assert [(c.study, c.case, c.key, c.share) for c in cle] == [
        ("cle-once", 0, None, 1),
        ("cle-once", 1, None, Fraction(1, 2)),
    ]
    assert [(c.study, c.case, c.share) for c in pit] == [
        ("pit-once", 0, 1),
        ("pit-once", 1, 1),
    ]
    assert _worst(record, "two_sets") == cle[1]
    assert _worst(record, "two_sets", study=1) == pit[0]


def test_weight_zero_reference_is_read_and_adds_nothing(small):
    record = _completed(small["fast"])
    reference, cut = _delays(record, "fast")
    assert (reference.case, reference.within, reference.offered) == (0, 0, 100)
    assert (cut.case, cut.within, cut.offered) == (1, 100, 100)
    assert _worst(record, "fast") == reference
    assert answer_of(record, "fast")["verdict"] == "violated"


def test_a_case_offering_nothing_holds_and_sets_no_worst(small):
    record = _completed(small["source_down"])
    up, down = _delays(record, "fast")
    assert (up.within, up.delivered, up.offered, up.share) == (100, 100, 100, 1)
    assert (down.within, down.delivered, down.offered, down.share) == (0, 0, 0, None)
    assert answer_of(record, "fast")["verdict"] == "held"
    assert _worst(record, "fast") == up
    assert _answer_line(record, _outcome(record, "fast")) == (
        "held in 2 of 2 cases (worst: case 0, no failure; 100 of 100 Gb/s within 6 ms)"
    )
    assert run_key(with_wheel_identities(record))


def test_counts_are_whole_units_of_the_quantum(small):
    # Without a stated resolution the quantum is finer than 1 Gb/s; the counts
    # are in its units and the verdict line converts them to the rate unit.
    record = _completed(small["auto"])
    q = Fraction(answer_of(record, "ny-chi-10ms")["q"])
    assert q < 1
    cases = _delays(record, "ny-chi-10ms")
    assert [case.within * q for case in cases] == WITHIN
    assert [case.offered * q for case in cases] == [80] * 8
    assert cases[5].share == Fraction(1, 2)
    assert _answer_line(record, _outcome(record, "ny-chi-10ms")).endswith(
        "; 0 of 80 Gb/s for ny-chi within 10 ms)"
    )


def test_delay_readings_refuse_what_they_cannot_read(record):
    for reading in (_delays, _worst):
        with pytest.raises(ValueError, match="'loss_only' states no max_delay bound"):
            reading(record, "loss_only")
        with pytest.raises(ValueError, match="has no question 'absent'"):
            reading(record, "absent")


def test_no_answer_and_a_refused_question_give_none(record, small):
    refused = small["refused"]
    outcome = _outcome(_completed(refused), "refused")
    assert outcome["status"] == "refused" and outcome["observation"] is None
    (issue,) = outcome["issues"]
    assert issue["rule"] == "engine-refused"
    assert "case 1, demand 'd': ambiguous: node 'M'" in issue["message"]
    unanswered = {**record, "status": "refused"}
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
        "upgrade": {"select": {"nodes": ["pit", "cle"]}, "drain": "hard"}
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
def groups(tmp_path_factory):
    # A parent group of 100 Gb/s and its two children (80 and 20), each with
    # its own limit, under two drains of the same two failure studies.
    model = _drained(
        {
            "groups": {
                "type": "placement",
                "demands": "gold",
                "max_delay": {"gold/ny-small": 13, "gold/ny-chi": 7, "gold": 10},
                "delay_percentile": 95,
            }
        }
    )
    out = tmp_path_factory.mktemp("groups")
    job = ModelJob("groups", model, out / "groups.json", workers=1)
    return run_jobs([job])["groups"]


def test_each_group_keeps_its_own_counts(groups):
    keys = ["gold", "gold/ny-chi", "gold/ny-small"]
    answer = answer_of(groups, "groups")
    assert [g["key"] for g in answer["result"]["delay_bounds"]] == keys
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
            (case, key, within, offered)
            for case, counts in enumerate(wanted[(study["name"], node)])
            for key, within, offered in zip(keys, counts, (100, 80, 20), strict=True)
        ]
        found = _delays(groups, "groups", study=index)
        assert [(c.case, c.key, c.within, c.offered) for c in found] == expected
        assert all(c.delivered == c.offered for c in found)


def test_the_worst_case_is_the_first_least_share(groups):
    # Shares of 0 tie in the parent and ny-chi, in two studies: the first
    # study in order, and its first group, wins.
    worst = _worst(groups, "groups")
    assert (worst.study, worst.state, worst.case, worst.key) == (
        "pit-once",
        [["upgrade", "nodes", "cle"]],
        1,
        "gold",
    )
    assert (worst.within, worst.offered, worst.limit) == (0, 100, 10)
    # Within one case the parent and ny-chi tie at 1/2: the parent comes first.
    first = _worst(groups, "groups", study=0)
    assert (first.case, first.key, first.within, first.offered) == (0, "gold", 50, 100)
    # The verdict line names the same case and group in each study.
    assert _answer_line(groups, _outcome(groups, "groups")) == "; ".join(
        [
            "violated in 2 of 2 cases (worst: case 0, no failure; 50 of 100 Gb/s "
            "for gold within 10 ms) under cle-once during upgrade of cle",
            "violated in 2 of 2 cases (worst: case 1, physical NYC-PIT down; "
            "0 of 100 Gb/s for gold within 10 ms) under pit-once during upgrade of cle",
            "violated in 1 of 2 cases (worst: case 1, physical NYC-CLE down; "
            "0 of 100 Gb/s for gold within 10 ms) under cle-once during upgrade of pit",
            "held in 2 of 2 cases (worst: case 0, no failure; 100 of 100 Gb/s "
            "for gold within 10 ms) under pit-once during upgrade of pit",
        ]
    )


# The record check


def _refused(record: dict, question: str, message: str) -> None:
    """The record check, the four readings and the verdict line all refuse the record."""
    assert run_key(record) is None
    pattern = re.escape(f"Question {question!r}: ") + message
    for read in (
        lambda: check_observations(record),
        lambda: _delays(record, question),
        lambda: _worst(record, question),
        lambda: placement_bandwidth(record, question, probabilities=()),
        lambda: _answer_line(record, _outcome(record, question)),
    ):
        with pytest.raises(ValueError, match=pattern):
            read()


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
            lambda a: _case(a, 5)["delay_within"][0].update(within=81),
            "delay counts need 0 <= within <= delivered <= offered",
        ),
        (
            "ny-chi-10ms",
            lambda a: _case(a, 5)["delay_within"][0].update(delivered=79),
            "delay delivered units disagree with the demands",
        ),
        (
            "ny-chi-10ms",
            lambda a: _case(a, 5)["demands"][0].update(delivered_units=79),
            "delivered units disagree with the leaves",
        ),
        # 41 of 80 within still breaks the bound, but by another share.
        (
            "ny-chi-10ms",
            lambda a: _case(a, 5)["delay_within"][0].update(within=41),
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
            lambda a: _case(a, 5).pop("delay_within"),
            "a delay bound needs a reading for each judged case",
        ),
        (
            "ny-chi-10ms",
            lambda a: _case(a, 5).update(index=9),
            "expected case index 5",
        ),
        # Consistent on their own, but not the answer the run published.
        (
            "ny-chi-10ms",
            lambda a: a["result"]["delay_bounds"][0].update(limit=11),
            _UNSEALED,
        ),
        ("ny-chi-10ms", lambda a: a["result"].update(time_unit="s"), _UNSEALED),
        (
            "empty_only",
            lambda a: a.update(verdict="held", violations=[]),
            _UNSEALED,
        ),
    ],
)
def test_a_changed_answer_is_refused_by_every_reading(
    record, question, change, message
):
    changed = with_wheel_identities(record)
    change(answer_of(changed, question))
    _refused(changed, question, f"(answers .*: )?{re.escape(message)}")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (
            lambda a: _case(a, 5)["delay_within"][0].update(within=81),
            "delay counts need 0 <= within <= delivered <= offered",
        ),
        (
            lambda a: a["violations"].pop(1),
            "delay violations disagree with the measured delay counts",
        ),
        (lambda a: a.update(verdict="held"), "breaks must agree with the verdict"),
    ],
)
def test_a_resealed_answer_still_meets_the_module_check(record, change, message):
    # The fingerprint is recomputed after the change: NetLab-Model's check of
    # the document still refuses counts, rows and verdict that disagree.
    changed = with_wheel_identities(record)
    outcome = _outcome(changed, "ny-chi-10ms")
    change(answer_of(changed, "ny-chi-10ms"))
    outcome["expected"]["answer_sha256"] = fingerprint(
        outcome["observation"]["document"]
    )
    _refused(changed, "ny-chi-10ms", f"answers .*: {re.escape(message)}")


@pytest.mark.parametrize(
    ("field", "amount", "message"),
    [
        ("delivered", 90, "delay delivered units disagree with the demands"),
        ("offered", 110, "delay offered units disagree with the demands"),
    ],
)
def test_group_totals_are_the_sums_over_their_demands(groups, field, amount, message):
    # The parent group sums both demands (80 + 20), each field on its own.
    changed = with_wheel_identities(groups)
    _case(answer_of(changed, "groups"), 0)["delay_within"][0][field] = amount
    _refused(changed, "groups", f"answers .*/delay_within/0/{field}: {message}")


def test_each_study_keeps_its_own_maintenance_state(groups):
    changed = with_wheel_identities(groups)
    studies = answer_of(changed, "groups")["result"]["studies"]
    # Study 3 (pit-once, Pittsburgh drained) takes study 1's Cleveland drain.
    studies[3]["state"] = deepcopy(studies[1]["state"])
    _refused(changed, "groups", "answers .*: duplicate study and plan state")


# Each reading checks the record once


_KIND_READINGS = {
    "scale": (
        lambda record: scale_worst_case(record, "scale"),
        lambda record: max_scale_factor(record, "scale"),
    ),
    "flow": (lambda record: metrics_model._checked(record),),
}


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
    return _completed(run_jobs([job])["kinds"])


def test_each_reading_checks_each_answer_once(kinds, groups, tmp_path, capsys):
    # The record check validates each answer; the readings, the line and the
    # command read what it validated instead of checking it again.
    row = deepcopy(kinds)
    row["questions"] = [_outcome(row, "scale")]
    row["requested_questions"] = ["scale"]
    assert len(answer_of(row, "scale")["result"]["studies"]) == 4
    job = ModelJob("scale", MODEL, tmp_path / "scale.json")
    visits = Mock(wraps=nm.build_answers)
    with patch.object(nm, "build_answers", visits):
        for read in (
            *_KIND_READINGS["scale"],
            lambda record: _answer_line(record, _outcome(record, "scale")),
            lambda record: _show_jobs([job], {"scale": record}, identify_rows=False),
            lambda _: _delays(groups, "groups"),
            lambda _: _answer_line(groups, _outcome(groups, "groups")),
        ):
            visits.reset_mock()
            read(row)
            assert visits.call_count == 1
        # With a max-flow question beside it, the command checks each once.
        visits.reset_mock()
        _show_jobs([job], {"scale": kinds}, identify_rows=False)
        assert visits.call_count == 2
    assert capsys.readouterr().out.startswith(f"{job.output}\nscale: ")


def test_every_reading_runs_the_record_check(record, kinds):
    # A change to one question stops the readings of every other question.
    changed = with_wheel_identities(record)
    _case(answer_of(changed, "loss_only"), 5)["demands"][0]["delivered_units"] = 0
    message = re.escape("Question 'loss_only': answers ")
    for read in (
        lambda: placement_bandwidth(changed, "empty_only", probabilities=()),
        lambda: _delays(changed, "ny-chi-10ms"),
        lambda: _worst(changed, "drawn"),
        lambda: _answer_line(changed, _outcome(changed, "utilization_only")),
    ):
        with pytest.raises(ValueError, match=message):
            read()
    changed = with_wheel_identities(kinds)
    studies = answer_of(changed, "flow")["result"]["studies"]
    studies[3]["state"] = deepcopy(studies[1]["state"])
    message = re.escape("Question 'flow': answers ")
    for read in _KIND_READINGS["scale"]:
        with pytest.raises(ValueError, match=message):
            read(changed)
    # A priced row's totals are read only from a record that passes its check.
    changed["provenance"]["equipment_totals"] = {"capex": "1", "power": "1"}
    with pytest.raises(ValueError, match=message):
        equipment_totals(changed)
    # A record without its question list is refused with the check's error.
    del changed["requested_questions"]
    with pytest.raises(ValueError, match="Published question list does not match"):
        equipment_totals(changed)
    # A missing field of a question's record is named by question and path.
    changed = with_wheel_identities(kinds)
    del _outcome(changed, "flow")["observation"]["document"]
    for read in (*_KIND_READINGS["scale"], equipment_totals):
        with pytest.raises(
            ValueError,
            match="^Question 'flow': observation.document is missing or invalid$",
        ):
            read(changed)
    # A record the check cannot read is an error of the readings too.
    changed = with_wheel_identities(kinds)
    del changed["provenance"]["packages"]
    for read in (*_KIND_READINGS["scale"], equipment_totals):
        with pytest.raises(
            ValueError, match="'kinds' fails the record check: KeyError"
        ):
            read(changed)


@pytest.mark.parametrize("question", ["loss_only", "empty_only"])
def test_the_bandwidth_reading_checks_the_record(record, question):
    changed = with_wheel_identities(record)
    assert placement_bandwidth(changed, question, probabilities=()).area == Fraction(
        124999, 125000
    )
    # Case 5's delivered changed from 80 to 0, demand and leaf together.
    case = _case(answer_of(changed, question), 5)
    case["demands"][0]["delivered_units"] = 0
    case["rows"][0]["result"]["delivered_units"] = 0
    assert run_key(changed) is None
    with pytest.raises(ValueError, match=re.escape(f"Question {question!r}: ")):
        placement_bandwidth(changed, question, probabilities=())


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


def _partial_readings(record: dict) -> list:
    """The readings of the refused question, then those of the answered ones."""

    def line(name: str) -> str | None:
        return _answer_line(
            record, next(q for q in record["questions"] if q["name"] == name)
        )

    return [
        lambda: _delays(record, "refused"),
        lambda: placement_bandwidth(record, "refused", probabilities=()),
        lambda: line("refused"),
        lambda: max_scale_factor(record, "most"),
        lambda: line("most"),
        lambda: placement_bandwidth(record, "scaled", probabilities=()),
        lambda: line("scaled"),
        lambda: placement_bandwidth(record, "loss", probabilities=()),
        lambda: line("loss"),
        lambda: metrics_model._checked(record),
    ]


def test_a_refused_question_reads_as_none_beside_answered_ones(partial, capsys):
    job, record = partial
    shapes = {
        q["name"]: (q["status"], q["expected"], q["observation"], q["missing_inputs"])
        for q in record["questions"]
        if q["status"] != "answered"
    }
    assert shapes == {
        "most": ("refused", None, None, []),
        "refused": ("refused", None, None, []),
        "scaled": ("not_answered", None, None, ["most"]),
    }
    assert _outcome(record, "refused")["issues"] and _outcome(record, "most")["issues"]
    assert _outcome(record, "scaled")["issues"] == []
    with pytest.raises(ValueError, match="Question 'most' is incomplete"):
        check_observations(record)
    assert run_key(record) is None
    assert set(check_observations(record, complete=False)) == {"loss", "flow"}
    readings = [read() for read in _partial_readings(record)]
    assert readings[:7] == [None] * 7
    assert all(reading is not None for reading in readings[7:])
    # The command prints the answered question's line and each refusal.
    with pytest.raises(SystemExit):
        _show_jobs([job], {"partial": record}, identify_rows=False)
    out, err = capsys.readouterr()
    assert [line.split(":")[0] for line in out.splitlines()[1:]] == ["loss"]
    assert [line.split(":")[0] for line in err.splitlines()] == [
        "most",
        "refused",
        "scaled",
    ]


_ISSUES = [{"rule": "engine-refused", "message": "m", "elements": []}]


def test_a_model_without_questions_has_nothing_to_read(tmp_path):
    # Its record completes and prices its equipment, but is not reused.
    model = _slow_and_fast()
    del model["questions"]
    job = ModelJob(
        "empty", model, tmp_path / "empty.json", workers=1, price_equipment=True
    )
    record = _completed(run_jobs([job])["empty"])
    assert record["settings"]["names"] == []
    assert record["questions"] == record["requested_questions"] == []
    message = "Published question list does not match the requested questions"
    with pytest.raises(ValueError, match=message):
        check_observations(record)
    assert run_key(with_wheel_identities(record)) is None
    assert check_observations(record, complete=False) == {}
    assert equipment_totals(record) is not None
    _show_jobs([job], {"empty": record}, identify_rows=False)
    # The question lists are lists, even when empty.
    for field in ("questions", "requested_questions"):
        with pytest.raises(ValueError, match=message):
            check_observations({**record, field: {}}, complete=False)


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
def test_a_refusal_reason_must_be_readable(partial, capsys, question, change, field):
    job, record = partial
    changed = deepcopy(record)
    change(_outcome(changed, question))
    message = f"Question {question!r}: {field} is missing or invalid"
    with pytest.raises(ValueError, match=re.escape(message)):
        check_observations(changed, complete=False)
    # The answered sibling is not read, and the command prints the error.
    with pytest.raises(ValueError, match=re.escape(message)):
        placement_bandwidth(changed, "loss", probabilities=())
    with pytest.raises(SystemExit):
        _show_jobs([job], {"partial": changed}, identify_rows=False)
    assert capsys.readouterr() == (f"{job.output}\n", f"{message}\n")


def test_a_named_question_must_be_published(tmp_path, capsys):
    # The row selects `cut`; a record that lost both question lists is not
    # a model without questions.
    job = ModelJob("diamond", DIAMOND, tmp_path / "diamond.json", names=("cut",))
    record = _completed(run_jobs([job])["diamond"])
    assert record["settings"]["names"] == record["requested_questions"] == ["cut"]
    changed = deepcopy(record)
    changed["questions"] = changed["requested_questions"] = []
    message = "Published question list does not match the requested questions"
    with pytest.raises(ValueError, match=message):
        check_observations(changed, complete=False)
    with pytest.raises(ValueError, match=message):
        placement_bandwidth(changed, "cut", probabilities=())
    with pytest.raises(SystemExit):
        _show_jobs([job], {"diamond": changed}, identify_rows=False)
    assert capsys.readouterr() == (f"{job.output}\n", f"{message}\n")


def test_a_record_names_each_question_once(partial):
    # Each reading finds its question by name: a second "loss" is refused.
    _, record = partial
    changed = deepcopy(record)
    changed["questions"].append(deepcopy(_outcome(changed, "loss")))
    changed["requested_questions"].append("loss")
    message = "Published question list does not match the requested questions"
    for read in (
        lambda: check_observations(changed, complete=False),
        *_partial_readings(changed),
    ):
        with pytest.raises(ValueError, match=message):
            read()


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
        ("loss", lambda q: q.update(issues=_ISSUES), "is incomplete"),
        ("loss", lambda q: q.update(observation=None), "is incomplete"),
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
            "observation.document does not hold one max_flow answer to this question",
        ),
    ],
)
def test_only_a_genuine_refusal_is_skipped(partial, capsys, question, change, message):
    job, record = partial
    changed = deepcopy(record)
    change(_outcome(changed, question))
    pattern = re.escape(f"Question {question!r}") + ".*" + re.escape(message)
    with pytest.raises(ValueError, match=pattern):
        check_observations(changed, complete=False)
    # Every reading of every question refuses the row, not only the changed one.
    for read in _partial_readings(changed):
        with pytest.raises(ValueError, match=pattern):
            read()
    with pytest.raises(SystemExit):
        _show_jobs([job], {"partial": changed}, identify_rows=False)
    out, err = capsys.readouterr()
    assert out == f"{job.output}\n"
    assert re.match(pattern, err)


# The command


def test_the_cli_checks_a_lone_reference_before_its_verdict(record, tmp_path, capsys):
    # The zero-draw study prints no worst case; its reference is still checked.
    # 79 of 80 within still holds the bound: only the fingerprint tells.
    changed = deepcopy(record)
    _cases(changed, "no_draws")[0]["delay_within"][0]["within"] = 79
    message = f"Question 'no_draws': {_UNSEALED}"
    with pytest.raises(ValueError, match=re.escape(message)):
        _answer_line(changed, _outcome(changed, "no_draws"))
    changed["questions"] = [_outcome(changed, "no_draws")]
    changed["requested_questions"] = ["no_draws"]
    job = ModelJob("delay", MODEL, tmp_path / "delay.json")
    with pytest.raises(SystemExit):
        _show_jobs([job], {"delay": changed}, identify_rows=False)
    out, err = capsys.readouterr()
    assert "held" not in out
    assert err.startswith(message)


def test_the_cli_checks_a_row_without_answer_lines(kinds, tmp_path, capsys):
    # An unbounded placement and a max-flow question print no line of their
    # own; the command still checks their record before it reports success.
    diamond = ModelJob(
        "diamond", DIAMOND, tmp_path / "diamond.json", names=("cut",), workers=1
    )
    unbounded = _completed(run_jobs([diamond])["diamond"])
    flow_job = ModelJob("flow", MODEL, tmp_path / "flow.json")
    flow = deepcopy(kinds)
    flow["questions"] = [_outcome(flow, "flow")]
    flow["requested_questions"] = ["flow"]
    for job, row in ((diamond, unbounded), (flow_job, flow)):
        _show_jobs([job], {job.row: row}, identify_rows=False)
        assert capsys.readouterr() == (f"{job.output}\n", "")
    _cases(unbounded, "cut")[0]["demands"][0]["delivered_units"] = 9
    _cases(flow, "flow")[0]["pairs"][0]["result"]["delivered_units"] = None
    for job, row, message in (
        (diamond, unbounded, "Question 'cut': answers /answers/0/result/studies/0"),
        (flow_job, flow, "Question 'flow': answers /answers/0/result/studies/0"),
    ):
        with pytest.raises(SystemExit):
            _show_jobs([job], {job.row: row}, identify_rows=False)
        out, err = capsys.readouterr()
        assert out == f"{job.output}\n"
        assert err.startswith(message)


def test_verdict_line_names_the_worst_delay_case(record):
    assert _answer_line(record, _outcome(record, "ny-chi-10ms")) == (
        "violated in 3 of 8 cases (worst: case 3, physical NYC-ATL down, "
        "physical NYC-CLE down, physical NYC-PIT down; 0 of 80 Gb/s for ny-chi "
        "within 10 ms)"
    )
    assert _answer_line(record, _outcome(record, "drawn")) == (
        "violated in 2 of 16 draws (worst: case 1, physical NYC-CLE down; "
        "40 of 80 Gb/s for ny-chi within 10 ms)"
    )
    assert _answer_line(record, _outcome(record, "two_sets")) == (
        "violated in 1 of 2 cases (worst: case 1, physical NYC-CLE down; "
        "40 of 80 Gb/s within 10 ms) under cle-once; "
        "held in 2 of 2 cases (worst: case 0, no failure; "
        "80 of 80 Gb/s within 10 ms) under pit-once"
    )
    # One judged case: the verdict alone, as for a maximum scale.
    assert _answer_line(record, _outcome(record, "no_draws")) == (
        "held in the healthy reference (0 draws)"
    )
    assert _answer_line(record, _outcome(record, "loss_only")) == "held in 8 of 8 cases"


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
    damaged = deepcopy(records["11"])
    # The healthy case's delivered amount changed after the run.
    _cases(damaged, "cut")[0]["demands"][0]["delivered_units"] = 5
    message = "Question 'cut': answers /answers/0/result/studies/0/cases/0"
    with pytest.raises(ValueError, match=re.escape(message)):
        check_observations(damaged, complete=False)
    # compare refuses the row, as the record check does, and names it.
    with pytest.raises(
        ValueError,
        match=re.escape(f"Record '11' fails the record check: {message}"),
    ):
        netlab.compare(rows, {**records, "11": damaged}, report=report)
