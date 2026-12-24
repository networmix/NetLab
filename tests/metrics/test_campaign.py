"""Readings of a campaign over the draws of a study, counted by hand.

Three draws finish and one is closed. The campaign starts at 10.

- The three finish at 100, after 90 s, with two versions at once on [40, 100).
- The closed one is unhealthy on [30, 50), first with one target and then with
  another, and has two versions on [40, 60) and three on [60, 90).
"""

from fractions import Fraction

import pytest

from netlab.metrics.campaign import campaign_metrics
from netlab.results import Quantity, TimeRun, TimeStudy

GOOD = {
    "campaign": "sw",
    "stages": [{"stage": 0, "start": 10}],
    "sick": [],
    "affected": [],
    "displaced": [],
    "finished": 100,
    "outcome": "finished",
    "end": 100,
}
BAD = {
    **GOOD,
    "sick": [[30, 40, 1, 2], [40, 50, 1, 2]],
    "affected": [[30, 1], [40, 2]],
    "finished": None,
    "outcome": "closed",
    "end": 80,
}


def _steps(*spans):
    return [
        {
            "start": start,
            "stop": stop,
            "counts": [{"value": i, "count": 1} for i in range(kinds)],
        }
        for start, stop, kinds in spans
    ]


MIXED = {"field": "v", "steps": _steps((0, 40, 1), (40, 100, 2), (100, 120, 1))}
MIXED |= {"most": 2, "most_time": 60}
THREE = {
    "field": "v",
    "steps": _steps((0, 40, 1), (40, 60, 2), (60, 90, 3), (90, 120, 1)),
}
THREE |= {"most": 3, "most_time": 30}


def _study(*draws, covered=120, status="deadline_exceeded"):
    runs = tuple(
        TimeRun(
            {
                "context": {"case": i},
                "case": {"count": count},
                "run": {
                    "status": status,
                    "covered": [0, covered],
                    "horizon": 120,
                    "time_unit": "s",
                    "rate_unit": "Gb/s",
                },
                "events": [],
                "campaigns": campaigns,
                "values": values,
            },
            None,
            _campaigns=[
                {"campaign": c["campaign"], "stages": 1, "targets": 2}
                for c in campaigns
            ],
        )
        for i, (count, campaigns, values) in enumerate(draws)
    )
    return TimeStudy(1, 4, runs, None, None, None)


def _s(amount):
    return Quantity(Fraction(amount), "s")


def test_readings_weigh_every_draw():
    # A case without weight, such as the baseline, does not count.
    study = _study((3, [GOOD], [MIXED]), (1, [BAD], [THREE]), (0, [BAD], [THREE]))
    found = campaign_metrics(study)
    assert (found.finished, found.closed) == (Fraction(3, 4), Fraction(1, 4))
    assert (found.mean_affected, found.most_affected) == (Fraction(1, 2), 2)
    # 20 s in one draw of four. (3 * 60 + 50) / 4 with more than one version.
    assert (found.mean_sick, found.mean_mixed) == (_s(5), _s(Fraction(115, 2)))
    assert found.most_values == 3
    # The mean of only the draws that finished would favour the worse campaign.
    assert found.time_to_finish is None
    assert found.reasons == {"time_to_finish": "Case 1 left the campaign closed"}


def test_the_time_to_finish_starts_with_the_campaign():
    later = {**GOOD, "finished": 110, "end": 110}
    found = campaign_metrics(_study((3, [GOOD], [MIXED]), (1, [later], [MIXED])))
    # (3 * 90 + 100) / 4
    assert found.time_to_finish == _s(Fraction(185, 2))
    assert (found.finished, found.reasons) == (1, {})


def test_several_campaigns_or_fields_need_a_name():
    other = {**GOOD, "campaign": "os"}
    study = _study((1, [GOOD, other], [MIXED, {**THREE, "field": "w"}]))
    with pytest.raises(ValueError, match="Name one campaign of the question: sw, os"):
        campaign_metrics(study)
    with pytest.raises(ValueError, match="no campaign 'x', only sw, os"):
        campaign_metrics(study, "x")
    found = campaign_metrics(study, "os")
    assert found.most_values is found.mean_mixed is None
    assert "name one of v, w" in found.reasons["mean_mixed"]
    assert campaign_metrics(study, "os", "w").most_values == 3


@pytest.mark.parametrize(
    ("study", "reason"),
    [
        (_study((1, [GOOD], [MIXED]), covered=110), "covers only part"),
        (_study((1, [GOOD], [MIXED]), status="incomplete_baseline"), "baseline"),
        (_study((0, [GOOD], [MIXED])), "no positive case weight"),
        (_study((1, [], [])), "no campaign"),
    ],
)
def test_a_study_that_cannot_be_judged_says_why(study, reason):
    with pytest.raises(ValueError, match=reason):
        campaign_metrics(study)
