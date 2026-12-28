"""Questions on domains that route by BGP."""

import netlab_model as nm
import yaml

from netlab import TimeSelection, run
from tests.record_samples import answer_text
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
