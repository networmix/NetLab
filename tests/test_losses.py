"""The loss of a study divided among those that take part, against counts by hand."""

from __future__ import annotations

import sys
from fractions import Fraction

import pytest
from netlab_model import build_model

from netlab import ModelJob, losses, measure, read_run, run, run_jobs
from netlab._screen_study import ScreenStudy, study_view
from netlab.metrics.losses import CaseShare, placement_losses
from netlab.views import summary_text, summary_view, table_view

F = Fraction
LINK, CABLE = {"link": "a"}, {"physical": "duct"}


def _document(mode="pairwise", failures=None, demands=None, **question):
    """A and B each send 8 to T over a link of 10. The link of A has a cable."""
    if failures is None:
        failures = {
            "modes": [
                {"weight": 1, "failures": [{"links": "a", "any": 1}]},
                {"weight": 3, "failures": [{"physical": "duct", "any": 1}]},
            ]
        }
    nodes = {name: {"location": name, "asn": 65000 + i} for i, name in enumerate("ABT")}
    demand = {
        "source": {"nodes": ["A", "B"]},
        "destination": "T",
        "mode": mode,
        "rate": 16,
    }
    return {
        "units": {"resolution": 1, "rate": "Gb/s"},
        "physical": {
            "A": {},
            "B": {},
            "T": {},
            "duct": {"ends": ["A", "T"], "length": 10},
        },
        "network": {
            "nodes": nodes,
            "links": {
                "a": {"ends": ["A", "T"], "capacity": 10, "via": "duct"},
                "b": {"ends": ["B", "T"], "capacity": 10},
            },
        },
        "domains": {
            "wan": {
                "nodes": "**",
                "forwarding": {"routing": "shortest_paths", "admission": "none"},
            }
        },
        "demands": demands or {"d": demand},
        "failures": {"f": failures},
        "questions": {
            "q": {"type": "placement", "demands": "**", "failures": "f", **question}
        },
    }


TWO = {
    "gold": {"source": "A", "destination": "T", "rate": 8, "priority": 0},
    "bulk": {"source": "B", "destination": "T", "rate": 8, "priority": 1},
}


def _solve(document):
    outcome = run(build_model(document), workers=1)["q"]
    assert outcome.status == "answered", outcome.issues
    (study,) = outcome.static_studies
    return study


def _saved(document, tmp_path):
    job = ModelJob("row", document, tmp_path / "row.run.json", workers=1)
    assert run_jobs([job])["row"].status == "completed"
    return read_run(job.output)


def _rows(breakdown):
    return [(row.key, row.lost.amount, row.alone.amount) for row in breakdown.rows]


def test_long_exact_weights_can_be_printed(capsys):
    document = _document()
    large = 10**700
    small, big = document["failures"]["f"]["modes"]
    small["weight"], big["weight"] = large, 2 * large + 1
    limit = sys.get_int_max_str_digits()
    try:
        sys.set_int_max_str_digits(640)
        found = losses(_solve(document), by="element")
        print(found)
    finally:
        sys.set_int_max_str_digits(limit)
    assert found.rows[0].loss_weight == F(2 * large + 1, 3 * large + 1)
    assert "loss_weight=about 0.666666666667" in capsys.readouterr().out


def test_one_case_with_two_causes_is_divided_by_the_chance_of_each(tmp_path):
    # The link fails by itself with 1/4 and with its cable with 3/4. The network is
    # the same, so both are one case, which loses the 8 of A and nothing of B.
    document = _document()
    (saved,) = _saved(document, tmp_path)["q"].static_studies
    for study in (_solve(document), saved):
        found = losses(study, by="element")
        assert _rows(found) == [(CABLE, 6, 6), (LINK, 2, 2)]
        assert (found.basis, found.total_weight, found.lost.unit) == (
            "cases",
            1,
            "Gb/s",
        )
        assert (found.lost.amount, found.offered.amount, found.loss_weight) == (
            8,
            16,
            1,
        )
        assert [
            (r.loss_weight, r.alone_weight, r.present_weight) for r in found.rows
        ] == [
            (F(3, 4),) * 3,
            (F(1, 4),) * 3,
        ]
        assert [(r.worst.index, r.worst_lost.amount) for r in found.rows] == [
            (1, 8)
        ] * 2
        assert _rows(losses(study, by="failure")) == [
            ("f/modes/[1]/failures/[0]", 6, 6),
            ("f/modes/[0]/failures/[0]", 2, 2),
        ]
        assert _rows(losses(study, by="source")) == [("A", 8, 8)]
        assert _rows(losses(study, by="destination")) == [("T", 8, 8)]
        assert _rows(losses(study, by="node")) == [("A", 8, 0), ("T", 8, 0)]
        assert _rows(losses(study, by="as")) == [(65000, 8, 0), (65002, 8, 0)]
        (path,) = losses(study, by="reason").rows
        assert (path.key, path.lost.amount, path.present_weight) == ("path", 8, None)


def test_senders_that_share_one_flow_leave_the_loss_of_each_unknown():
    # Both send into one flow of 16, and the link of B carries 10 of it.
    study = _solve(_document("combine"))
    assert _rows(losses(study, by="source")) == [("A", 6, 0), ("B", 6, 0)]
    assert _rows(losses(study, by="reason")) == [("capacity", 6, 6)]


def test_elements_that_fail_together_both_have_the_whole_loss():
    # Each link fails by itself with 1/2: nothing, a, b or both, each with 1/4.
    failures = {"links": "**", "probability": 0.5}
    study = _solve(_document(failures=failures, demands=TWO))
    found = losses(study, by="element")
    assert found.lost.amount == F(8 + 8 + 16, 4)
    assert _rows(found) == [({"link": "a"}, 6, 2), ({"link": "b"}, 6, 2)]
    assert [(r.loss_weight, r.alone_weight) for r in found.rows] == [
        (F(1, 2), F(1, 4))
    ] * 2
    assert [r.worst_lost.amount for r in found.rows] == [16, 16]
    # One rule took down both, so it is the only one behind every loss.
    assert [(r.lost, r.alone) for r in losses(study, by="failure").rows] == [
        (found.lost, found.lost)
    ]
    assert _rows(losses(study, by="priority")) == [(0, 4, 4), (1, 4, 4)]

    gold = losses(study, by="element", where={"demand": "gold"})
    assert (gold.lost.amount, _rows(gold)) == (4, [(LINK, 4, 2), ({"link": "b"}, 2, 0)])
    behind = losses(study, by="demand", where={"element": LINK})
    assert (behind.lost.amount, _rows(behind)) == (
        6,
        [("gold", 4, 4), ("bulk", 2, 2)],
    )
    # Only the case without both links loses more than half of the traffic.
    deep = losses(study, by="element", beyond=0.5)
    assert (deep.lost.amount, _rows(deep)) == (
        4,
        [({"link": "a"}, 4, 0), ({"link": "b"}, 4, 0)],
    )
    assert [r.present_weight for r in deep.rows] == [F(1, 2)] * 2


def test_values_that_never_meet_leave_no_loss():
    study = _solve(_document(demands=TWO))
    cable, link = losses(study, by="failure").rows
    assert (cable.lost.amount, link.lost.amount) == (6, 2)
    apart = [
        {"demand": "gold", "source": "B"},
        {"element": LINK, "failure": cable.key},
    ]
    for one in apart:
        for where in (one, dict(reversed(one.items()))):
            for by in ("demand", "element"):
                found = losses(study, by=by, where=where)
                assert (found.lost.amount, found.loss_weight, found.rows) == (0, 0, ())
            # A value that no case has is still named, whatever stands beside it.
            for name in where:
                with pytest.raises(ValueError, match=f"no case has the {name} 'x'"):
                    losses(study, by="demand", where={**where, name: "x"})


def test_a_loss_without_a_failure_has_no_row():
    demands = {"d": {"source": "A", "destination": "T", "rate": 12}}
    study = _solve(
        _document(failures={"links": "b", "probability": 0.5}, demands=demands)
    )
    found = losses(study, by="element")
    assert (found.lost.amount, found.no_failure.amount) == (2, 1)
    assert _rows(found) == [({"link": "b"}, 1, 1)]
    assert found.unknown.amount == 0


def test_a_cause_that_is_not_recorded_is_not_no_failure(monkeypatch):
    study = _solve(_document())
    for case in study.judged_cases:
        facts = case._case
        monkeypatch.setitem(facts, "causes", [])
        if facts["cause_weights"]:
            monkeypatch.setitem(facts, "cause_weights", [{"causes": [], "weight": "1"}])
    found = losses(study, by="element")
    assert (found.rows, found.lost.amount) == ((), 8)
    assert (found.unknown.amount, found.no_failure.amount) == (8, 0)
    (source,) = losses(study, by="source").rows
    assert (source.key, source.lost.amount, source.present_weight) == ("A", 8, 1)


def test_draws_are_counted_and_study_tables_and_losses_agree(tmp_path):
    failures = {"links": "**", "probability": 0.5}
    record = _saved(
        _document(failures=failures, demands=TWO, iterations=40, seed=5), tmp_path
    )
    (study,) = record["q"].static_studies
    found = losses(study, by="element")
    assert (found.basis, found.total_weight) == ("draws", 40)
    assert type(found.loss_weight) is int and 0 < found.loss_weight < 40

    whole = placement_losses(record, "q").classes[0]
    assert found.loss_weight == whole.loss_probability.count
    assert found.lost.amount / found.offered.amount == whole.lost_volume_ratio

    screen = ScreenStudy.from_runs([record])
    selection = {"question": "q", "study": "f", "state": []}
    (cell,) = [
        cell
        for cell in study_view(screen, selection=selection)["failure_kinds"]
        if cell["kinds"]
    ]
    focus = {key: cell[key] for key in ("variant", "kinds", "weight_kind")}
    parts = study_view(screen, selection=selection, focus=focus)["participants"]["rows"]
    table = table_view(
        screen, selection=selection, group_by=["failure_group"], value="lost"
    )["rows"]
    groups = {row["failure_group"]: row for row in table}
    assert len(parts) == len(found.rows) == 2

    def exact(value):
        return F(value["exact"])

    for row in found.rows:
        (part,) = [part for part in parts if part["cause"]["element"] == row.key]
        assert (exact(part["past"]), exact(part["alone"]), exact(part["exposed"])) == (
            row.loss_weight,
            row.alone_weight,
            row.present_weight,
        )
        group = groups[part["key"]]
        assert exact(group["weight"]) == row.present_weight
        assert exact(group["weight"]) * exact(group["lost"]) / 40 == row.lost.amount


def test_listed_failures_count_by_their_chances(tmp_path):
    # Links of 10, 8 and 6 carry 20, and one of them is down, each with 1/3. That
    # loses 6, 4 or 2. A limit of 15% is broken by a loss of 30% and of 20%.
    document = {
        "units": {"resolution": 1, "rate": "Gb/s"},
        "network": {
            "nodes": {"A": {}, "T": {}},
            "links": {
                name: {"ends": ["A", "T"], "capacity": capacity}
                for name, capacity in (("a", 10), ("b", 8), ("c", 6))
            },
        },
        "domains": {
            "wan": {
                "nodes": "**",
                "forwarding": {"routing": "centralized_te", "admission": "controlled"},
            }
        },
        "demands": {"d": {"source": "A", "destination": "T", "rate": 20}},
        "failures": {"f": {"links": "**", "any": 1}},
        "questions": {
            "q": {
                "type": "placement",
                "demands": "**",
                "failures": "f",
                "max_loss_ratio": 0.15,
            }
        },
    }
    record = _saved(document, tmp_path)
    found = placement_losses(record, "q", significance=0.05)
    whole = found.classes[0]
    assert (found.basis, found.draws) == ("cases", None)
    assert whole.loss_probability.share == 1
    assert whole.lost_volume_ratio == F(12, 60)
    assert whole.worst_lost_ratio == F(6, 20)
    assert found.violation_rate.share == F(2, 3)
    # Two of three cases deliver at least 80%, and all of them 70%.
    assert (whole.satisfied_at(0.6), whole.satisfied_at(0.9)) == (F(4, 5), F(7, 10))
    # Nothing was sampled: there is a chance, and no number of draws or interval.
    assert whole.loss_probability == CaseShare(F(1))
    assert found.violation_rate == CaseShare(F(2, 3))

    # One verdict of four counts the healthy network. The chances stand below it.
    summary = summary_view(record)
    (study,) = summary["questions"][0]["studies"]
    assert study["draw_losses"]["violation_rate"]["exact"] == "2/3"
    assert study["draw_losses"]["violation_rate"]["draws"] is None
    lines = summary_text(summary)
    assert "violated in 2 of 4 cases" in lines
    assert (
        "traffic lost with chance 100%, 20.0% of the offered volume · cases with "
        "positive demand deliver at least 70.0% of it with chance 90%" in lines
    )
    assert "max_loss_ratio 15% broken with chance 66.7%" in lines

    report = {"metrics": ["draw_losses"], "placement": "q", "bw_levels": [0.9]}
    value = measure(record, report=report)["draw_losses"]["value"]
    assert (value["worst_lost_ratio"], value["violation_rate"]) == (F(3, 10), F(2, 3))
    assert _rows(losses(record["q"].static_studies[0], by="element")) == [
        ({"link": "a"}, 2, 2),
        ({"link": "b"}, F(4, 3), F(4, 3)),
        ({"link": "c"}, F(2, 3), F(2, 3)),
    ]


def test_the_chance_of_one_listed_failure_is_printed(tmp_path):
    # The only failure has the whole weight, and the verdict counts the healthy
    # network beside it.
    document = {
        "units": {"resolution": 1, "rate": "Gb/s"},
        "network": {
            "nodes": {"A": {}, "T": {}},
            "links": {
                name: {"ends": ["A", "T"], "capacity": 10} for name in ("a", "b")
            },
        },
        "domains": {
            "wan": {
                "nodes": "**",
                "forwarding": {"routing": "centralized_te", "admission": "controlled"},
            }
        },
        "failures": {"f": {"links": "a", "any": 1}},
        "demands": {"d": {"source": "A", "destination": "T", "rate": 20}},
        "questions": {
            "q": {
                "type": "placement",
                "demands": "**",
                "failures": "f",
                "max_loss_ratio": 0.15,
            }
        },
    }
    lines = summary_text(summary_view(_saved(document, tmp_path)))
    assert "violated in 1 of 2 cases" in lines
    assert "traffic lost with chance 100%, 50.0% of the offered volume" in lines
    assert "max_loss_ratio 15% broken with chance 100%" in lines


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"by": "color"}, "'color' is not one of element"),
        ({"by": "demand", "where": {"kind": 1}}, "'kind' is not one of"),
        ({"by": "demand", "beyond": 1}, "beyond: expected a share"),
        ({"by": "demand", "where": {"demand": "e"}}, "no case has the demand 'e'"),
        ({"by": "demand", "where": {"as": "65000"}}, "no case has the as '65000'"),
        ({"by": "reason", "where": {"source": "A"}}, "known by demand"),
        ({"by": "demand", "where": {"reason": "fire"}}, "capacity, path"),
    ],
)
def test_a_division_that_cannot_be_read_is_refused(options, message):
    with pytest.raises(ValueError, match=message):
        losses(_solve(_document()), **options)
