"""Questions on domains that route by BGP."""

import json

import netlab_model as nm
import pytest
import yaml

from netlab import ModelJob, TimeSelection, read_run, run, run_jobs, warnings
from netlab.cli import main
from netlab.run_record import _content_digest
from netlab.study_file import read_study_file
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


_SITES = """vars: {accepted: 0, policy: all}
units: {rate: Gb/s}
network:
  nodes:
    S: {asn: 65100, allowas_in: $accepted, ebgp_export: $policy}
    T: {asn: 65100, allowas_in: $accepted, ebgp_export: $policy}
    P: {asn: 65001}
  links:
    in: {ends: [S, P], capacity: 100}
    out: {ends: [P, T], capacity: 100}
domains:
  wan:
    nodes: '**'
    forwarding: {routing: bgp, admission: none}
    drain: {soft: {as_path_prepend: 2}}
demands:
  there: {source: S, destination: T, rate: 80}
  back: {source: T, destination: S, rate: 80}
maintenance:
  work: {select: {nodes: T}, phases: [{drain: soft}], duration: 9}
questions:
  calm: {type: placement, demands: '**'}
  drained: {type: placement, demands: '**', maintenance: {work: {any: 1}}}
"""


def test_a_route_with_the_own_as_number_is_a_warning_of_check_and_run(tmp_path, capsys):
    source = tmp_path / "sites.yaml"
    source.write_text(_SITES)
    (seen,) = warnings(nm.read_model(source))
    place = seen.pop("place")
    assert place["key_path"] == ["network", "nodes", "T", "allowas_in"]
    lead = f"{source}:{place['line']}:{place['column']}: "
    assert seen.pop("message") == (
        lead + "Node 'T' has no route to 'S'. The AS path from 'P', 65001 65100, has "
        "the AS number of 'T' once, and its allowas_in is 0. The same leaves 1 more pair "
        "of a node and a destination without a route"
    )
    assert seen == {
        "code": "own-as-refused",
        "record": "T",
        "neighbour": "P",
        "destination": "S",
        "as_path": [65001, 65100],
        "asn": 65100,
        "occurrences": 1,
        "allowas_in": 0,
        "others": 1,
    }
    # With 1 the sites reach each other until the drain repeats the number of T.
    source.write_text(_SITES.replace("accepted: 0", "accepted: 1"))
    (drained,) = warnings(nm.read_model(source), include_place=False)
    assert drained["message"] == (
        "During work of T, node 'S' has no route to 'T'. The AS path from 'P', 65001 "
        "65100 65100 65100, has the AS number of 'S' 3 times, and its allowas_in is 1"
    )
    main(["check", str(source), "--json"])
    (checked,) = json.loads(capsys.readouterr().out)["data"]["warnings"]
    main(["run", str(source), "--output-dir", str(tmp_path), "--json"])
    (row,) = json.loads(capsys.readouterr().out)["data"]["rows"]
    output = tmp_path / "sites.run.json"
    assert row["warnings"] == [checked] == list(read_run(output).warnings)
    source.write_text(_SITES.replace("accepted: 0", "accepted: 3"))
    assert not warnings(nm.read_model(source))

    record = json.loads(output.read_text())
    ((stored,), kept) = record["provenance"]["model"]["warnings"], dict(checked)
    assert "message" not in stored and stored["during"] == "work of T" and kept
    for wrong in (
        {"occurrences": 2},
        {"allowas_in": 3},
        {"as_path": "65001"},
        {"others": -1},
        {"during": ""},
        {"more": 1},
    ):
        record["provenance"]["model"]["warnings"] = [stored | wrong]
        record["content_sha256"] = _content_digest(record)
        output.write_text(json.dumps(record))
        with pytest.raises(ValueError, match=r"provenance\.model\.warnings"):
            read_run(output)


def test_a_work_over_time_alone_gives_the_warning(tmp_path, capsys):
    document = yaml.safe_load(_SITES)
    document["vars"]["accepted"] = 1
    document["units"] |= {"time": "ms", "resolution": 1}
    document["rules"] = [
        {"nodes": "**", "set": {"detection_time": 10, "fib_update_time": 20}},
        {"links": "**", "set": {"delay": 1}},
        {"nodes": "**", "set": {"local_repair": True, "switchover": False}},
    ]
    document["domains"]["wan"]["decision_delay"] = 10
    timed = {"type": "loss_over_time", "demands": "there", "horizon": 9000}
    document["questions"] = {"timed": timed | {"maintenance": ["work"]}}
    document["maintenance"]["work"]["duration"] = 90000
    source = tmp_path / "sites.yaml"
    source.write_text(yaml.safe_dump(document, sort_keys=False))
    main(["check", str(source), "--json"])
    (checked,) = json.loads(capsys.readouterr().out)["data"]["warnings"]
    assert "During work of T, node 'S' has no route to 'T'" in checked["message"]
    main(["run", str(source), "--output-dir", str(tmp_path)])
    assert list(read_run(tmp_path / "sites.run.json").warnings) == [checked]


def test_a_study_compares_the_policies_of_the_sites(tmp_path):
    source = tmp_path / "study.yaml"
    source.write_text(
        _SITES
        + """study:
  vars: {accepted: [0, 1, 3], policy: [all, own]}
"""
    )
    file = read_study_file(source, output_dir=tmp_path)
    delivered = {}
    for job in file.jobs:
        result = run(file.preview(job), workers=1)
        delivered[job.coordinates["accepted"], job.coordinates["policy"]] = [
            sum(result[name].answer.studies[0].leaf_value("delivered", 0))
            for name in ("calm", "drained")
        ]
    # `own` changes nothing here, as no site is on the way between two others.
    assert delivered == {
        (accepted, policy): amounts
        for accepted, amounts in {0: [0, 0], 1: [160, 80], 3: [160, 160]}.items()
        for policy in ("all", "own")
    }
