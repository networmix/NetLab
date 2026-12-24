"""Campaigns that give links another capacity, as a gate and the Case screen read it.

The answer of a campaign over an attribute stands in for one over `capacity`: its
recorded fields and events get that name. The network and the work are real.
"""

from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import netlab_model as nm
import pytest
import yaml

import netlab
from netlab._screen_case import _interval_readings
from netlab._view_moment import steps
from netlab.results import TimeSelection
from netlab.simulation import _state_key

RELEASE = Path(__file__).parent / "data/models/release.yaml"


def test_a_gate_tells_apart_states_with_other_capacities():
    # The work is over in both, so the capacity is all that differs.
    empty = {"causes": (), "tasks": (), "reactions": ()}
    keys = {
        _state_key(SimpleNamespace(**empty, capacities=capacities))
        for capacities in ((), ((3, 20),), ((3, 40),), ((4, 20),))
    }
    assert len(keys) == 4


@pytest.fixture(scope="module")
def replaced():
    """Four links of 10 get 20, one after another, each under a hard drain for 20 s."""
    pytest.importorskip("netlab_sim.frontend")
    doc = yaml.safe_load(RELEASE.read_text())
    del doc["failures"], doc["health"]
    del doc["questions"]["timed"]["outages"]
    doc["network"]["links"]["up"]["attrs"] = {"nominal": 10}
    doc["maintenance"]["install"]["phases"] = [{"drain": "hard"}]
    campaign = doc["campaigns"]["release"]
    del campaign["healthy"], campaign["rollback"]
    campaign.update(select={"links": "up"}, set={"attrs.nominal": 20})
    selection = TimeSelection(loads=True)
    result = netlab.run(
        nm.build_model(doc), names="timed", workers=1, time_outputs=selection
    )
    (run,) = result["timed"].time_studies[0].runs
    row = deepcopy(run._row)
    for event in row["events"]:
        if "set" in event:
            event["set"] = {"capacity": event["set"]["attrs.nominal"]}
    fields = [{**field, "field": "capacity"} for field in run._fields]
    return result, replace(run, _row=row, _fields=fields)


def test_a_step_has_the_capacities_of_finished_work(replaced):
    _, run = replaced
    found = {
        (step.start, tuple(int(amount) for _, amount in step.capacities))
        for step in steps(run)
    }
    # The pilot is held for 60 s after its work, and then one link follows another.
    assert found == {
        (0, (10, 10, 10, 10)),
        (20, (20, 10, 10, 10)),
        (80, (20, 10, 10, 10)),
        (100, (20, 20, 10, 10)),
        (120, (20, 20, 20, 10)),
        (140, (20, 20, 20, 20)),
    }


def test_the_screen_asks_with_the_capacities_of_each_step(replaced, monkeypatch):
    result, run = replaced
    asked = []

    def capacities(model, case, q, capacities):
        asked.append((case.links, capacities))
        return [(Fraction(1), Fraction(1))] * len(nm.resolved_network(model).link_rows)

    monkeypatch.setattr("ngraph.frontend.available_capacities", capacities)
    _interval_readings(result.model, result["timed"].q, run, Fraction(0), Fraction(200))
    rows = [row for row, _ in asked[0][1]]
    assert rows == sorted(rows) and len(set(rows)) == 4
    # Only the steps under a drain ask. Each link has 20 once its own work is over.
    assert [[int(amount) for _, amount in given] for _, given in asked] == [
        [10, 10, 10, 10],
        [20, 10, 10, 10],
        [20, 20, 10, 10],
        [20, 20, 20, 10],
    ]
    assert [links for links, _ in asked] == [(row,) for row in rows]
