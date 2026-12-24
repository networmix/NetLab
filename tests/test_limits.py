"""Limits over chosen demands, from the question to every place that names them."""

from __future__ import annotations

from fractions import Fraction

import netlab_model as nm
import pytest

import netlab
from netlab._limits import selection_text
from netlab.views import case_view

URGENT = {"match": {"priority": {"<=": 1}}}


@pytest.mark.parametrize(
    ("selection", "text"),
    [
        ("tm/gold", "tm/gold"),
        (("gold", "bulk"), "gold, bulk"),
        (URGENT, "priority <= 1"),
        ({"demands": "tm/**", **URGENT}, "tm/** with priority <= 1"),
        (
            {"match": {"priority": 0, "attrs.class": {"not": ["bulk", "web"]}}},
            "priority = 0 and not (attrs.class in bulk, web)",
        ),
        (
            {"match": [{"source": "A"}, {"attrs.gold": {"exists": True}}]},
            "source = A or attrs.gold exists",
        ),
        ({"match": {"rate": {">": 1, "<=": 5}}}, "rate > 1 and rate <= 5"),
    ],
)
def test_a_selection_reads_as_its_author_wrote_it(selection, text):
    assert selection_text(selection) == text


def _two_classes(**bounds):
    """One link of 100 carries 80 of priority 0, then 40 of priority 1."""
    return nm.build_model(
        {
            "units": {"rate": "Gb/s", "resolution": 1},
            "network": {
                "nodes": {"A": {}, "B": {}},
                "links": {"ab": {"ends": ["A", "B"], "capacity": 100}},
            },
            "domains": {
                "net": {"nodes": "**", "forwarding": {"routing": "shortest_paths"}}
            },
            "demands": {
                "gold": {"source": "A", "destination": "B", "rate": 80, "priority": 0},
                "bulk": {"source": "A", "destination": "B", "rate": 40, "priority": 1},
            },
            "questions": {
                "asked": {"type": "placement", "demands": ["gold", "bulk"], **bounds}
            },
        }
    )


def test_excused_traffic_is_a_rate_and_counts_in_each_draw(tmp_path):
    from netlab.metrics.losses import placement_losses

    doc = nm.model_document(_two_classes(max_excused=0))
    doc["failures"] = {"cut": {"nodes": "A"}}
    doc["questions"]["asked"].update(failures="cut", iterations=2, seed=3)
    job = netlab.ModelJob("row", doc, tmp_path / "row.json", workers=1)
    netlab.run_jobs([job])
    for result in (
        netlab.run(nm.build_model(doc), workers=1),
        netlab.read_run(job.output),
    ):
        stats = placement_losses(result, "asked")
        assert stats.violation_rate.count == 2
        (limit,) = stats.limits
        assert limit.unit == "Gb/s" and limit.violation_rate == stats.violation_rate
        view = case_view(result["asked"], 1)
        (witness,) = view["violations"]
        assert witness["value"]["exact"] == "120/1"
        assert (
            witness["value"]["unit"]
            == view["targets"]["max_excused"][0]["limit"]["unit"]
            == "Gb/s"
        )


def test_a_limit_of_the_lost_share_names_its_demands():
    # Gold loses nothing. Bulk loses 20 of its 40, half of what it offers.
    limits = [
        {"demands": {"match": {"priority": {"<=": 0}}}, "limit": 0.01},
        {"demands": "bulk", "limit": 0.2},
    ]
    outcome = netlab.run(_two_classes(max_loss_ratio=limits), workers=1)["asked"]
    assert outcome.violations == (
        {
            "state": (),
            "study": None,
            "case": 0,
            "bound": "max_loss_ratio",
            "key": 1,
            "demands": "bulk",
            "value": Fraction(1, 2),
            "limit": Fraction(1, 5),
        },
    )
    view = case_view(outcome, 0)
    assert [
        (row["key"], row["demands"], row["limit"]["exact"])
        for row in view["targets"]["max_loss_ratio"]
    ] == [(0, "priority <= 0", "1/100"), (1, "bulk", "1/5")]
    (broken,) = view["violations"]
    assert (broken["demands"], broken["value"]["exact"]) == ("bulk", "1/2")
