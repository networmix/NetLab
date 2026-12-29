"""Questions on domains that route by BGP."""

import json

import netlab_model as nm
import pytest
import yaml

from netlab import ModelJob, TimeSelection, read_run, run, run_jobs
from tests.record_samples import answer_text, cases_of
from tests.test_loss_line import MODELS


def test_ibgp_over_an_igp_loops_until_the_far_router_moves():
    # E1 loses its link at 0 and reports it at 10 ms. It decides at 15 ms and
    # sends 80 Gb/s to E2 through R from 45 ms. R hears at 17 ms, decides at
    # 22 ms and stops sending the traffic back to E1 at 52 ms.
    model = nm.read_model(MODELS / "bgp_exits.yaml")
    result = run(model, workers=1, time_outputs=TimeSelection(loads=True))
    assert answer_text(result, "timed") == [
        "lost 4160 Mb, stable from 52 ms",
        "lost for 52 ms",
        "out E1-X from E1 to X: 3600 Mb, down, priority 0",
        "in R-E1 from E1 to R: 560 Mb, loop, priority 0",
    ]


def test_a_gate_over_bgp_checks_the_settled_routes_below_the_work():
    document = yaml.safe_load((MODELS / "bgp_fabric.yaml").read_text())
    document["domains"]["dc"]["drain"] = {"soft": {"as_path_prepend": 1}}
    work = {
        "select": {"nodes": "spine[1]"},
        "phases": [{"drain": "soft"}],
        "duration": 9,
        "order": [],
    }
    document["maintenance"] = {"work": work | {"gate": ["gate"]}}
    fits = {
        "type": "placement",
        "demands": "web",
        "max_loss": [{"demands": "web", "limit": 0}],
    }
    timed = {"type": "loss_over_time", "demands": "web", "horizon": 99}
    document["questions"] = {
        "gate": {"questions": {"fits": fits}},
        "timed": timed | {"maintenance": ["work"]},
    }
    # The other spine has room for all 60.
    result = run(nm.build_model(document), workers=1)
    assert result["gate/fits"].status == "answered"
    assert answer_text(result, "timed")[:2] == [
        "no loss",
        "work: 1 done, ended at 9 ms",
    ]
    # Links of 50 on both sides of it have not.
    document["network"]["links"]["up"]["capacity"] = 50
    result = run(nm.build_model(document), workers=1)
    assert result["gate/fits"].status == "answered"
    assert "work: 0 done, 1 not started" in answer_text(result, "timed")


@pytest.mark.parametrize(("link", "lost"), [("pm-pn", 10), ("qm-qn", 11)])
def test_work_does_not_start_where_the_loss_depends_on_earlier_outages(link, lost):
    document = yaml.safe_load((MODELS / "bgp_two_orders.yaml").read_text())
    document["failures"]["outage"]["links"] = link
    result = run(nm.build_model(document), workers=1)
    assert result["safe/check"].status == "refused"
    assert "can depend on what happened before" in result["safe/check"].reason
    assert "work: 0 done, 1 not started" in answer_text(result, "timed")
    # The gate must not take the lower loss for granted.
    del document["maintenance"]["work"]["gate"]
    result = run(
        nm.build_model(document),
        workers=1,
        time_outputs=TimeSelection(delivery=True),
    )
    (timed,) = result["timed"].answer.studies[0].runs
    before = [
        row
        for row in timed.delivery
        if row["interval"][0] <= 299999 < row["interval"][1]
    ]
    assert sum(sum(row["loss"].values()) for row in before) == lost


def test_settled_failure_is_published_with_its_reason(tmp_path):
    document = yaml.safe_load((MODELS / "bgp_two_orders.yaml").read_text())
    del document["maintenance"]
    document["questions"] = {
        "placed": {"type": "placement", "demands": "**", "failures": "outage"}
    }
    job = ModelJob("bgp", document, tmp_path / "bgp.run.json", workers=1)
    solved = run_jobs((job,))[job.row]
    outcome = read_run(job.output)["placed"]
    current = solved["placed"].cases[0].failure
    (control, _) = cases_of(json.loads(job.output.read_text()), "placed")
    assert current is not None
    assert outcome.cases[0].failure == current
    assert "can depend on what happened before" in control["failed"]["message"]
    assert control["readings"]
    assert all(
        value == {"unavailable": "failed"} for value in control["readings"].values()
    )
