"""Cases that share columns with the control are read once, and every reader agrees."""

import json
from copy import deepcopy
from fractions import Fraction

import pytest
from netlab_model import read_model

from netlab import ModelJob, diff, losses, read_run, run, run_jobs
from netlab._demand_columns import demand_reader
from netlab.views import ScreenStudy, screen_summary

MODEL = """\
units: {rate: Gb/s, resolution: 0.5}
network:
  nodes: {a: {}, b: {}, c: {}}
  links:
    used: {ends: [a, b], capacity: 4}
    spare: {ends: [a, b], capacity: 1, metric: 9}
    idle: {ends: [b, c], capacity: 1}
    idle2: {ends: [b, c], capacity: 1}
domains:
  net: {nodes: '**', forwarding: {routing: shortest_paths}}
demands:
  first: {source: a, destination: b, rate: 3, priority: 0}
  second: {source: a, destination: b, rate: 1.5, priority: 1}
failures:
  one: {links: '**', any: 1}
questions:
  q: {type: placement, demands: '**', failures: one}
"""


@pytest.fixture
def outcomes(tmp_path):
    source = tmp_path / "shared.yaml"
    source.write_text(MODEL)
    path = tmp_path / "shared.run.json"
    run_jobs((ModelJob("shared", source, path, workers=1),))
    return read_run(path)["q"], run(read_model(source))["q"]


def test_cases_that_share_the_columns_of_the_control_are_read_once(outcomes):
    recorded, live = outcomes
    calls = []

    def lost(unit, names, offered, delivered):
        calls.append(names)
        return {
            name: unit * (offer - delivery)
            for name, offer, delivery in zip(names, offered, delivered, strict=True)
        }

    read = demand_reader(lost, "offered", "delivered")
    found = [read(case) for case in recorded.cases]
    # Of the healthy network and four links, only the loss of one changes delivery.
    changed = [losses for losses in found if losses is not found[0]]
    assert len(found) == 5 and len(changed) == 1 and len(calls) == 2
    for cases in (recorded.cases, live.cases):
        for case, losses_by_demand in zip(cases, found, strict=True):
            offered, delivered = case.offered, case.delivered
            assert read(case) == losses_by_demand
            assert losses_by_demand == {
                name: offered[name].amount - delivered[name].amount for name in offered
            }
            assert case._total("offered") - case._total("delivered") == sum(
                losses_by_demand.values(), Fraction(0)
            )


@pytest.mark.parametrize("by", ("demand", "priority", "reason", "source", "node"))
def test_a_shared_delivery_weighs_as_much_as_its_cases(outcomes, by):
    recorded, live = (losses(one.static_studies[0], by=by) for one in outcomes)
    assert repr(recorded).split("rows=")[0] == repr(live).split("rows=")[0]
    assert [
        (row.key, row.lost, row.alone, row.offered, row.loss_weight, row.present_weight)
        for row in recorded.rows
    ] == [
        (row.key, row.lost, row.alone, row.offered, row.loss_weight, row.present_weight)
        for row in live.rows
    ]
    assert recorded.lost.amount > 0
    assert [row.worst.index for row in recorded.rows] == [
        row.worst.index for row in live.rows
    ]


def _changeable(value):
    """Every dictionary and list inside a public result."""
    if isinstance(value, dict | list):
        yield value
    if isinstance(value, dict | list | tuple):
        for part in value.values() if isinstance(value, dict) else value:
            yield from _changeable(part)


def test_an_edit_of_one_case_leaves_its_neighbours_alone(outcomes, tmp_path):
    path = tmp_path / "shared.run.json"
    (question,) = diff(path, path)["groups"][0]["pairs"][0]["answers"]
    first, *others = (case["lost_by_demand"] for case in question["cases"])
    kept = deepcopy(others)
    assert first in others
    for part in [*_changeable(first)]:
        part.clear()
    assert others == kept


def test_the_demand_rows_that_cases_share_cannot_be_changed(outcomes, tmp_path):
    recorded = read_run(tmp_path / "shared.run.json")
    summary = screen_summary(recorded)
    studies = (
        ScreenStudy.from_runs([recorded]),
        ScreenStudy.from_summaries([json.loads(json.dumps(summary))]),
    )
    assert studies[0].rows == studies[1].rows
    columns = summary["demand_readings"]["columns"]
    assert len({tuple(column) for column in columns}) == len(columns)
    for cases in (s.rows[0].demand_readings for s in studies):
        own = list(cases.values())
        assert len({id(entry) for entry in own}) == len(own) == 5
        assert not [part for *_, rows in own for part in _changeable(rows)]
