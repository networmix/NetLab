"""The map of a run in time follows its recorded events, delivery and loads."""

from fractions import Fraction
from pathlib import Path

import pytest
import yaml

from netlab import ModelJob, TimeSelection, read_run, run_jobs
from netlab._screen_case import record_case_view
from netlab.cli import main
from netlab.views import RunExplorer

pytest.importorskip("netlab_sim")
_MODELS = Path(__file__).parent / "data/models"
_AT_ONCE = {"detection_time": 0, "fib_update_time": 0}


def _publish(folder, model, *, delivery=True, **outputs):
    path = folder / "moment.run.json"
    outputs = TimeSelection(delivery=delivery, **outputs)
    job = ModelJob("moment", model, path, workers=1, time_outputs=outputs)
    result = run_jobs((job,))[job.row]
    assert result.status == "completed", result.issues
    return read_run(path)


def _shown(run, question, position=0, **options):
    ref = {
        "record_revision": run.content_sha256,
        "question": question,
        "study_index": 0,
        "run_index": position,
    }
    if "interval" in options:
        ref["interval"] = options.pop("interval")
    return record_case_view(
        run,
        RunExplorer(run),
        ref=ref,
        snapshot="s",
        title="t",
        variant="v",
        **options,
    )


def _states(view):
    names = [site["name"] for site in view["sites"]]
    return {
        " ".join(names[end] for end in line["ends"]): line["state"]
        for line in view["lines"]
    }


@pytest.fixture(scope="module")
def loaded(tmp_path_factory):
    """B-D is down from the start; routers move the traffic to A-C-D after 50 ms."""
    model = yaml.safe_load((_MODELS / "timed_loads.yaml").read_text())
    return _publish(tmp_path_factory.mktemp("moment"), model, loads=True)


def _failed_run(run):
    runs = run["timed"].time_studies[0].runs
    (position,) = (i for i, item in enumerate(runs) if item.causes)
    return position, runs[position]


def test_each_line_has_the_recorded_load_of_its_fullest_direction(loaded):
    position, timed = _failed_run(loaded)
    first = _shown(loaded, "timed", position)
    count = len(first["timeline"]["intervals"])
    assert count > 1
    steps = set()
    for interval in range(count):
        view = _shown(loaded, "timed", position, interval=interval)
        shown = view["timeline"]["intervals"][interval]
        start = Fraction(shown["start"]["exact"])
        names = [site["name"] for site in view["map"]["sites"]]
        loads = view["loads"]
        assert loads["source"] == "recorded"
        for line, load in zip(view["map"]["lines"], loads["lines"], strict=True):
            a, b = (names[end] for end in line["ends"])
            both = [
                timed.loads.at(f"{a}-{b}", *ends, start) for ends in ((a, b), (b, a))
            ]
            values = [
                item.value.amount / item.capacity.amount
                for item in both
                if item.capacity and item.capacity.amount
            ]
            if not values:
                assert load["utilization"] is load["step"] is None
                assert load["reason"] == "zero_capacity"
                continue
            assert Fraction(load["utilization"]["exact"]) == max(values)
            assert load["step"] == min(int(4 * max(values)), 4)
            steps.add(load["step"])
    # Half of the demand on each of two paths, then all of it on one.
    assert steps == {0, 1, 3}


def test_a_failure_before_the_start_is_down_on_the_map(loaded):
    position, _ = _failed_run(loaded)
    view = _shown(loaded, "timed", position, interval=0)["map"]
    assert _states(view) == {"A B": "up", "A C": "up", "B D": "down", "C D": "up"}
    healthy = _shown(loaded, "timed", 1 - position, interval=0)["map"]
    assert set(_states(healthy).values()) == {"up"}


def test_the_command_records_the_loss_that_the_time_axis_shows(tmp_path):
    model = _MODELS / "timed_loads.yaml"
    main(["run", str(model), "--loads", "--output-dir", str(tmp_path)])
    run = read_run(tmp_path / "timed_loads.run.json")
    position, _ = _failed_run(run)
    view = _shown(run, "timed", position)
    assert "timeline_message" not in view
    # B sends 5 Gb/s to the failed link until its new route at 50 ms.
    assert [
        (part["period"], part["lost"]["exact"])
        for part in view["timeline"]["intervals"]
    ] == [("[0, 50) ms", "5/1"), ("[50, 100) ms", "0/1")]


def test_the_map_follows_the_events_between_intervals(tmp_path):
    model = yaml.safe_load((_MODELS / "timed_outage.yaml").read_text())
    run = _publish(tmp_path, model)
    seen = []
    for interval in range(3):
        answer = _shown(run, "timed", interval=interval, loads=True)
        (state,) = _states(answer["map"]).values()
        lost = answer["map"]["losses"]["delivery"]["lost"]["exact"]
        assert lost == answer["timeline"]["intervals"][interval]["lost"]["exact"]
        seen.append((answer["timeline"]["intervals"][interval]["period"], state))
        assert answer["map"]["losses"]["scale"]["exact"] == "2/1"
        assert answer["loads"]["source"] == "unavailable"
        assert (
            answer["loads"]["message"] == "Link loads were not requested for this run."
        )
    assert seen == [("[0, 1) s", "up"), ("[1, 3) s", "down"), ("[3, 4) s", "up")]


def test_missing_delivery_leaves_the_recorded_total_and_explains_the_missing_map(
    tmp_path,
):
    model = yaml.safe_load((_MODELS / "timed_outage.yaml").read_text())
    run = _publish(tmp_path, model, delivery=False)
    view = _shown(run, "timed")
    assert view["statement"]["lost"]["exact"] == "4/1"
    assert view["timeline"]["unit"] == "s"
    assert view["timeline"]["interval"] is None
    assert not view["timeline"]["intervals"]
    assert [
        (event["kind"], event["instant"]["exact"], event["text"])
        for event in view["timeline"]["events"]
    ] == [
        ("outage_start", "1/1", "A – B down"),
        ("outage_end", "3/1", "A – B up"),
    ]
    message = (
        "Delivery over time was not recorded for this run. "
        "`netlab run --loads` records it."
    )
    assert view["timeline_message"] == message
    assert view["map"] == {"status": "unavailable", "message": message}
    assert view["loads"] == {
        "source": "unavailable",
        "reason": "time-loads-unavailable",
        "state": "Not recorded",
        "message": message,
    }


def test_the_map_marks_unknown_forwarding_when_loss_continues_after_repair(tmp_path):
    model = yaml.safe_load((_MODELS / "timed_outage.yaml").read_text())
    model["network"]["nodes"]["A"]["fib_update_time"] = 0.5
    run = _publish(tmp_path, model)
    timeline = _shown(run, "timed")["timeline"]
    recovered = [
        _shown(run, "timed", interval=index)
        for index, row in enumerate(timeline["intervals"])
        if Fraction(row["start"]["exact"]) >= 3 and Fraction(row["lost"]["exact"]) > 0
    ]
    assert recovered
    for view in recovered:
        assert set(_states(view["map"]).values()) == {"up"}
        assert (
            "Forwarding updates by router were not recorded" in view["map"]["text"][1]
        )


def test_objects_of_an_interval_have_its_state(tmp_path):
    model = yaml.safe_load((_MODELS / "timed_outage.yaml").read_text())
    run = _publish(tmp_path, model)
    page = {"block": "objects", "down": True}
    found = [
        _shown(run, "timed", interval=interval, page=page)["objects"]["total"]
        for interval in range(3)
    ]
    assert found == [0, 1, 0]
    page = {"block": "objects", "through": {"kind": "node", "id": "A"}}
    passing = _shown(run, "timed", interval=1, page=page)["objects"]
    assert passing["through"]["text"] == "1 link, 1 down"


def test_a_change_of_state_without_a_change_of_rate_starts_an_interval(tmp_path):
    """The demand does not use the link that fails."""
    model = yaml.safe_load((_MODELS / "timed_outage.yaml").read_text())
    model["network"]["nodes"]["spare"] = _AT_ONCE
    model["network"]["links"]["aside"] = {"ends": ["A", "spare"], "capacity": 1}
    model["failures"]["cut"] = {"links": "aside"}
    run = _publish(tmp_path, model)
    answers = [_shown(run, "timed", interval=index) for index in range(3)]
    assert [item["period"] for item in answers[0]["timeline"]["intervals"]] == [
        "[0, 1) s",
        "[1, 3) s",
        "[3, 4) s",
    ]
    assert [_states(answer["map"])["A spare"] for answer in answers] == [
        "up",
        "down",
        "up",
    ]


def test_a_demand_to_several_places_loses_at_the_one_cut_off(tmp_path):
    model = yaml.safe_load((_MODELS / "timed_outage.yaml").read_text())
    model["network"]["nodes"]["C"] = _AT_ONCE
    model["network"]["links"]["other"] = {"ends": ["A", "C"], "capacity": 100}
    model["demands"]["gold"].update(destination=["B", "C"], mode="pairwise")
    run = _publish(tmp_path, model)
    view = _shown(run, "timed", interval=1)["map"]
    lost = {
        site["name"]: Fraction(site["delivery"]["lost"]["exact"])
        for site in view["sites"]
        if site["delivery"]
    }
    assert lost["B"] > 0
    assert lost["C"] == 0


def test_the_map_names_the_node_under_maintenance(tmp_path):
    model = yaml.safe_load((_MODELS / "gated_upgrade.yaml").read_text())
    run = _publish(tmp_path, model)
    said = [
        _shown(run, "timed", interval=index)["map"]["text"][1] for index in range(4)
    ]
    assert said == [
        "6 links, drained: B",
        "6 links, drained: C",
        "6 links, drained: E",
        "6 links",
    ]
