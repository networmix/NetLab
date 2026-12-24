"""Random networks give what a second count from the document gives."""

from __future__ import annotations

import json
import random
from copy import deepcopy

import pytest

from .nets import explore, networks
from .nets.fields import language, not_written, written
from .nets.reference import Network
from .nets.shrink import shrink
from .nets.worker import Worker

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
        assert "placed" in check_pair(before, after)
        rows = compare_answers(before.row, after.row)
        return next(row["warnings"] for row in rows if row["question"] == "placed")

    # The line is on the first carrier. In one group either takes the other with it.
    assert warnings(True) == []
    assert any("probability weights changed" in text for text in warnings(False))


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
