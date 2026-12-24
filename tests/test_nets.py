"""Random networks give what a second count from the document gives."""

from __future__ import annotations

import json
import os
import random
import sys
import time
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
from functools import partial
from pathlib import Path

import pytest

from netlab import _diff_answers, _failure_laws, results

from . import nets
from .nets import explore, networks
from .nets.fields import language, not_written, written
from .nets.reference import Network
from .nets.shrink import shrink
from .nets.worker import Worker, _result

pytest.importorskip("netlab_model")


@pytest.mark.parametrize("part", range(8))
def test_failures_and_time_agree_with_the_count(part, tmp_path):
    found = explore("failures", part * 40, 40, 100, tmp_path, shorten=True)

    assert found.failure is None, json.dumps(found.failure, indent=2)
    assert found.counts["ok"] == 40
    # The edits leave enough comparisons to be wrong about.
    for name in ("price", "placed", "timed"):
        assert found.counts[f"compared {name}"] >= 15


def test_saved_runs_are_compared_as_the_search_compares_them(tmp_path):
    from netlab import ModelJob, diff, run_jobs
    from netlab._diff_answers import compare_answers

    from .nets.checks import Answered

    case = networks.failures(random.Random(5))
    jobs, rows = [], []
    for name in ("document", "edited"):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "model.json").write_text(json.dumps(case[name]))
        output = folder / f"{name}.run.json"
        jobs.append(ModelJob(name, folder / "model.json", output, workers=1))
        rows.append(Answered(case[name]).row)
    run_jobs(jobs, processes=1)

    (group,) = diff(tmp_path / "document", tmp_path / "edited")["groups"]

    assert group["pairs"][0]["answers"] == compare_answers(*rows)


def test_every_field_is_written_or_has_a_reason():
    found = set[str]()
    for seed in range(500):
        case = networks.failures(random.Random(seed))
        for name in ("document", "edited", "rewritten"):
            found |= written(case[name])
    reasons = not_written()

    assert language() - found == reasons.keys()


def test_the_documents_stay_in_their_limits():
    limits = networks.LIMITS
    for seed in range(300):
        case = networks.failures(random.Random(seed))
        for name in ("document", "edited", "rewritten"):
            document = case[name]
            network, question = Network(document), document["questions"]["timed"]
            assert len(network.nodes) <= limits["nodes"]
            assert len(network.links) <= limits["links"]
            assert len(network.physical) <= limits["physical"]
            assert len(network.law("cut")) <= limits["outcomes"]
            assert question["horizon"] <= limits["horizon"]
            assert question.get("iterations", 0) <= limits["iterations"]


# A road of two carriers falls when both fall. Weights 3 and 1 choose the one that is
# down all the time, and an outage takes the second from 2 to 6.
OVERLAP = {
    "units": {"rate": "Gb/s", "resolution": 1, "time": "s"},
    "network": {
        "nodes": {
            name: {
                **{"location": place, "detection_time": 0, "fib_update_time": 0},
                **{"local_repair": False, "switchover": False},
            }
            for name, place in (("a", "west"), ("b", "east"))
        },
        "links": {"main": {"ends": ["a", "b"], "capacity": 10, "via": "duct"}},
    },
    "physical": {
        "west": {},
        "east": {},
        "road": {
            "ends": ["west", "east"],
            "physical": {
                "s1": {"ends": ["/west", "/east"], "attrs.risk": 3},
                "s2": {"ends": ["/west", "/east"], "attrs.risk": 1},
            },
        },
        "duct": {"segments": ["road"]},
    },
    "domains": {
        "net": {
            "nodes": "**",
            "spf_delay": 0,
            "forwarding": {"routing": "shortest_paths", "admission": "none"},
        }
    },
    "demands": {"d": {"source": "a", "destination": "b", "rate": 10}},
    "failures": {
        "one": {
            "physical": ["road/s1", "road/s2"],
            "any": 1,
            "weight_by": "attrs.risk",
        },
        "fixed": {"physical": ["road/s2"], "any": "all"},
        "cut": {"modes": [{"weight": 1, "failures": ["one"]}]},
    },
    "questions": {
        "placed": {"type": "placement", "demands": "**", "failures": "cut"},
        "timed": {
            **{"type": "loss_over_time", "demands": "**", "horizon": 10},
            "failures": "cut",
            "outages": [{"failures": "fixed", "start": 2, "end": 6}],
        },
    },
}


def test_the_count_by_hand_of_two_failures_that_overlap_in_time():
    network = Network(OVERLAP)
    losses = {
        next(iter(picks)).address: (chance, network.lost_in_time(OVERLAP_TIME, picks))
        for picks, chance in network.law("cut")
    }

    # With s1 down the road falls for four seconds: 10 x 4. With s2 it never falls.
    assert {k: (str(c), str(v)) for k, (c, v) in losses.items()} == {
        "road/s1": ("3/4", "40"),
        "road/s2": ("1/4", "0"),
    }
    with Worker("failures") as worker:
        assert worker.run({"document": OVERLAP})["status"] == "ok"


OVERLAP_TIME = OVERLAP["questions"]["timed"]


def test_a_chance_that_moves_between_equal_failures_needs_no_warning():
    from netlab._diff_answers import compare_answers

    from .nets.checks import Answered, check_pair

    def warnings(together):
        """Both carriers become equally likely: 3/4 and 1/4 before, 1/2 each after."""
        case = deepcopy(OVERLAP)
        del case["questions"]["timed"]["outages"]
        case["physical"]["duct"]["segments"] = ["road/s1"]
        group = {"failure": {}, "physical": ["road/s1", "road/s2"]}
        case["domains"]["group"] = group
        case["failures"]["cut"]["expand_groups"] = together
        edited = deepcopy(case)
        edited["physical"]["road"]["physical"]["s1"]["attrs.risk"] = 1
        before, after = Answered(case), Answered(edited)
        before.check()
        after.check()
        assert "placed" in check_pair(before, after)
        rows = compare_answers(before.row, after.row)
        return next(row["warnings"] for row in rows if row["question"] == "placed")

    # The line is on the first carrier. In one group either takes the other with it.
    assert warnings(True) == []
    assert any("probability weights changed" in text for text in warnings(False))


def _first_wrong(cases, only=None):
    """The first of these cases that the checks refuse, and the check that did."""
    for seed in range(cases):
        case = networks.failures(random.Random(f"failures:{seed}"))
        if only is None or only(case):
            result = _result("failures", case)
            if result["status"] != "ok":
                return result["check"]
    return None


def _swapped_losses(monkeypatch):
    """Two equally likely cases show the delivery of each other."""
    delivered = results.Case.delivered.fget

    def swapped(case):
        half = Fraction(1, 2)
        if [Fraction(x["chance"]) for x in case._study["cases"]] == [half, half]:
            case = replace(case, _index=1 - case.index)
        return delivered(case)

    monkeypatch.setattr(results.Case, "delivered", property(swapped))


def _swapped_weights(monkeypatch):
    weight = results.TimeRun.weight.fget
    other = {Fraction(3, 4): Fraction(1, 4), Fraction(1, 4): Fraction(3, 4)}

    def swapped(run):
        return other.get(weight(run), weight(run))

    monkeypatch.setattr(results.TimeRun, "weight", property(swapped))


def _less_loss(monkeypatch):
    """One unit of the traffic lost in time is not told."""
    lost = results.TimeRun.lost.fget

    def less(run):
        value = lost(run)
        return replace(value, amount=value.amount - 1) if value.amount else value

    monkeypatch.setattr(results.TimeRun, "lost", property(less))


def _turned_difference(monkeypatch):
    reading = _diff_answers.reading

    def turned(before, after, reason=None):
        delta = reading(after, before, reason)["delta"]
        return reading(before, after, reason) | {"delta": delta}

    monkeypatch.setattr(_diff_answers, "reading", turned)


def _refused_difference(monkeypatch):
    """The refusal of a comparison leaves the difference in place."""
    reading = _diff_answers.reading

    def kept(before, after, reason=None):
        return reading(before, after) | {"reason": reason}

    monkeypatch.setattr(_diff_answers, "reading", kept)


def _other_modes(monkeypatch, **fields):
    from netlab_model import _failures

    policy = _failures.FailureReader.policy

    def changed(self, *args, **options):
        found = policy(self, *args, **options)
        modes = (
            replace(mode, **{name: value(mode) for name, value in fields.items()})
            for mode in found.modes
        )
        return replace(found, modes=tuple(modes))

    monkeypatch.setattr(_failures.FailureReader, "policy", changed)


def _no_drop(monkeypatch):
    _other_modes(monkeypatch, effect=lambda mode: "down")


def _equal_modes(monkeypatch):
    _other_modes(monkeypatch, weight=lambda mode: int(mode.weight > 0))


def _line_in_two_groups(monkeypatch):
    """A line in several groups takes none of them down."""
    fail = _failure_laws._Domains.fail

    def alone(self, source):
        several = source[0] == "links" and len(self.groups.get(source, ())) > 1
        return {source} if several else fail(self, source)

    monkeypatch.setattr(_failure_laws._Domains, "fail", alone)


@pytest.mark.parametrize(
    ("broken", "check"),
    [
        (_swapped_losses, "placed loss"),
        (_swapped_weights, "timed weights"),
        (_less_loss, "timed loss"),
        (_turned_difference, "difference"),
        (_refused_difference, "difference without a comparison"),
        (_no_drop, "chances"),
        (_equal_modes, "chances"),
        (_line_in_two_groups, "spread"),
    ],
)
def test_the_search_sees_an_answer_that_is_wrong_in_one_place(
    monkeypatch, broken, check
):
    broken(monkeypatch)

    assert _first_wrong(100) == check


def test_a_shortened_case_still_shows_the_first_error(monkeypatch, tmp_path):
    incompatible = _diff_answers._incompatible

    def refused(before, after):
        """Two outages at different times are never compared."""
        outages = before["details"].get("outages", ())
        if len({str(outage["interval"]) for outage in outages}) > 1:
            return "several outages"
        return incompatible(before, after)

    monkeypatch.setattr(_diff_answers, "_incompatible", refused)

    class Here:
        """The checks in this process, where the comparison is broken."""

        def __init__(self, part):
            self.run = partial(_result, part)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

    monkeypatch.setattr(nets, "Worker", Here)
    found = explore("failures", 0, 40, 100, tmp_path, shorten=True).failure

    assert (found["check"], found["facts"]["reason"]) == (
        "rewritten reason",
        "'several outages'",
    )
    assert found["shortened"]["facts"]["reason"] == found["facts"]["reason"]
    case = json.loads(Path(found["case"]).read_text())
    full = json.loads(Path(found["case"]).with_suffix(".full.json").read_text())
    assert len(json.dumps(case)) < len(json.dumps(full)) / 3
    assert len(case["document"]["questions"]["timed"]["outages"]) == 2
    monkeypatch.undo()
    # The rewritten network is still the same one: a comparison that works takes both.
    assert _result("failures", case)["status"] == "ok"


HALF_A_LINE = """
import sys, time
print("{", end="", flush=True)
time.sleep(30)
"""
A_CHILD_THAT_STAYS = """
import subprocess, sys, time
held = "x = bytearray(80 << 20); import time; print(1, flush=True); time.sleep(30)"
child = subprocess.Popen([sys.executable, "-c", held], stdout=subprocess.PIPE)
child.stdout.readline()
print(child.pid, file=open(sys.argv[1], "w"), flush=True)
time.sleep(30)
"""


def test_a_worker_that_writes_half_an_answer_is_stopped_in_time():
    with Worker("failures", seconds=0.5) as worker:
        worker._start(sys.executable, "-c", HALF_A_LINE)
        start = time.monotonic()
        assert worker._answer(0.5) == {"status": "stopped", "check": "time over 0.5 s"}
        assert time.monotonic() - start < 5


@pytest.mark.parametrize("limit", ["time", "memory"])
def test_what_a_worker_starts_is_counted_and_stopped_with_it(tmp_path, limit):
    path = tmp_path / "pid"
    seconds, memory = (2, 1 << 30) if limit == "time" else (30, 80 << 20)
    with Worker("failures", memory=memory) as worker:
        worker._start(sys.executable, "-c", A_CHILD_THAT_STAYS, str(path))
        # The worker alone holds much less than its child.
        assert worker._answer(seconds)["check"].startswith(f"{limit} over")
    child = int(path.read_text())
    for _ in range(100):
        if not _alive(child):
            break
        time.sleep(0.05)
    assert not _alive(child)


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_a_case_over_its_time_or_memory_is_stopped_and_the_next_one_runs():
    case = {"document": OVERLAP}
    with Worker("failures", seconds=0) as worker:
        assert worker.run(case) == {"status": "stopped", "check": "time over 0 s"}
        worker.seconds = 20
        assert worker.run(case)["status"] == "ok"
    with Worker("failures", seconds=0.5) as worker:
        worker._start()
        worker.memory = 1
        assert worker.run(case) == {
            "status": "stopped",
            "check": "memory over 1 bytes",
        }


def test_shrinking_keeps_what_the_failure_needs():
    case = {
        "document": {"links": {"a": {"capacity": 40}, "b": {"capacity": 9}}, "x": [1]},
        "edited": {"links": {"a": {"capacity": 41}}},
    }

    def fails(found):
        links = found["document"].get("links", {})
        return links.get("a", {}).get("capacity", 0) > 6

    assert shrink(case, fails) == {"document": {"links": {"a": {"capacity": 7}}}}
