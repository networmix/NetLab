"""The healthy case is the network with nothing down, whatever its case lists as causes."""

from fractions import Fraction

import netlab_model as nm
import pytest
import yaml

from netlab import ModelJob, compare, diff, measure, read_run, readings, run_jobs
from netlab._added_capacity import capacity_facts
from netlab.views import ScreenStudy, case_screen_view, summary_view, table_view
from tests.test_jobs import DIAMOND, _snap

METRICS = ("alpha_star", "delivered", "bac", "cost_power")
REPORT = {
    "metrics": list(METRICS),
    "placement": "plan",
    "max_scale": "most",
    "failure_study": "cuts",
    "bw_levels": [0.9],
    "reliable_bw_level": 0.9,
}


def _two_ducts(*modes):
    """A link of 100 in ``used``, and ``empty`` that carries nothing. 60 are offered."""
    ends = {"ends": ["X", "Y"], "length": 2}
    return {
        "units": {"rate": "Gb/s", "resolution": 1},
        "components": {"box": {"capex": 30, "power": 6, "power_max": 6}},
        "physical": {"X": {}, "Y": {}, "used": ends, "empty": dict(ends)},
        "network": {
            "nodes": {
                "A": {"location": "X", "hardware": {"component": "box"}},
                "B": {"location": "Y"},
            },
            "links": {"ab": {"ends": ["A", "B"], "via": "used", "capacity": 100}},
        },
        "domains": {
            "net": {"nodes": "**", "forwarding": {"routing": "shortest_paths"}}
        },
        "demands": {"d": {"source": "A", "destination": "B", "rate": 60}},
        "failures": {
            "cuts": {
                "modes": [
                    {"weight": weight, "failures": [{"physical": name} for name in cut]}
                    for weight, cut in modes
                ]
            }
        },
        "questions": {
            "plan": {"type": "placement", "demands": "d", "failures": ["cuts"]},
            "most": {
                "type": "max_scale",
                "demands": "d",
                "failures": ["cuts"],
                "resolution": 0.1,
            },
        },
    }


# A cut of the empty duct changes nothing, so both laws describe one set of networks.
MERGED = _two_ducts((97, ()), (1, ("used",)), (2, ("empty",)))
PLAIN = _two_ducts((99, ()), (1, ("used",)))


def _record(directory, name, document, **settings):
    path = directory / f"{name}.run.json"
    run_jobs([ModelJob(name, document, path, workers=1, **settings)])
    return read_run(path)


@pytest.fixture(scope="module")
def merged(tmp_path_factory):
    return _record(tmp_path_factory.mktemp("merged"), "row", MERGED, **readings(REPORT))


@pytest.fixture(scope="module")
def plain(tmp_path_factory):
    return _record(tmp_path_factory.mktemp("plain"), "row", PLAIN, **readings(REPORT))


def test_a_cut_without_effect_leaves_every_metric(merged, plain):
    case = merged["plan"].cases[0]
    # The case keeps both ways to reach this network, with 97% and 2%.
    assert [cause["element"] for cause in case.causes] == [{"physical": "empty"}]
    assert [weight for _, weight in case.cause_weights] == [
        Fraction(97, 100),
        Fraction(2, 100),
    ]
    values = measure(merged, report=REPORT)
    assert {name: values[name]["status"] for name in METRICS} == dict.fromkeys(
        METRICS, "established"
    )
    # 100 / 60 = 1.66 is 1.6 on a grid of 0.1.
    assert values["alpha_star"]["value"] == Fraction(16, 10)
    assert values["delivered"]["value"]["amount"] == 60
    assert values["bac"]["value"]["area"] == Fraction(99, 100)
    assert values == measure(plain, report=REPORT)


def _report_over_designs():
    return {
        **REPORT,
        "metrics": ["alpha_star", "bac"],
        "axis": "design",
        "baseline": "now",
    }


def _with_link(document, **link):
    links = {**document["network"]["links"], **link}
    return {**document, "network": {**document["network"], "links": links}}


def test_a_comparison_reads_the_healthy_load_and_added_capacity(tmp_path):
    report = _report_over_designs()
    more = {"ends": ["A", "B"], "via": "used", "capacity": 200}
    designs = {"now": MERGED, "more": _with_link(MERGED, ab=more)}
    jobs = [
        ModelJob(
            name,
            document,
            tmp_path / f"{name}.run.json",
            coordinates={"design": name},
            workers=1,
            **readings(report),
        )
        for name, document in designs.items()
    ]
    batch = run_jobs(jobs, report=report)
    result = compare(batch.study, batch)
    loads = result["healthy_loads"]
    assert set(loads) == set(designs)
    for load in loads.values():
        assert {name: rate.amount for name, rate in load.items()} == {
            "offered": 60,
            "delivered": 60,
        }
    limits = {name: capacity_facts(batch[name], report) for name in designs}
    # The grid step is 0.1: 100 / 60 is 1.6 and 200 / 60 is 3.3.
    assert {name: facts["limit"]["value"] for name, facts in limits.items()} == {
        "now": "8/5",
        "more": "33/10",
    }


def test_diff_pairs_the_healthy_network_with_itself(tmp_path):
    # Another link makes the cut of the empty duct a case of its own.
    other = {"ends": ["A", "B"], "via": "empty", "capacity": 100}
    for name, document in (("a", MERGED), ("b", _with_link(MERGED, cd=other))):
        (tmp_path / name).mkdir()
        _record(tmp_path / name, "row", document)
    (group,) = diff(tmp_path / "a", tmp_path / "b")["groups"]
    (pair,) = group["pairs"]
    (answer,) = [item for item in pair["answers"] if item["question"] == "plan"]
    weights = {
        "+".join(cause["element"]["physical"] for cause in case["causes"]): [
            value and value["exact"]
            for side in ("before", "after")
            for value in [case["metrics"]["weight"][side]]
        ]
        for case in answer["cases"]
    }
    assert weights == {
        "": ["99/100", "97/100"],
        "used": ["1/100", "1/100"],
        "empty": [None, "1/50"],
    }


@pytest.fixture(scope="module")
def replayed(tmp_path_factory):
    """A placement on tables that were recorded while the second path was down."""
    directory = tmp_path_factory.mktemp("replayed")
    document = yaml.safe_load(DIAMOND.read_text())
    document["questions"] = {
        "plan": {
            "type": "placement",
            "demands": "d",
            "forwarding": {"table": "snap"},
        }
    }
    table = _snap(nm.build_model(document))
    table["results"]["snap"]["case"] = {"down": ["bd"]}
    return _record(directory, "row", document, results=(table,))


def test_a_replay_of_a_network_with_failures_is_not_healthy(replayed):
    (case,) = replayed["plan"].cases
    assert (case.causes, case.down["links"]) == ((), ({"link": "bd"},))
    report = {"metrics": ["delivered"], "placement": "plan"}
    value = measure(replayed, report=report)["delivered"]
    assert value["status"] == "not established"
    (question,) = summary_view(replayed)["questions"]
    (view,) = question["studies"]
    assert view["healthy"] is None
    # The tables send all 10 over the link that is down.
    assert view["worst"]["lost"]["exact"] == "10/1"
    assert question["text"] == ["worst 0 (lost 100%), case 0"]
    study = ScreenStudy.from_runs([replayed])
    (row,) = table_view(study, selection={"question": "plan"})["rows"]
    assert not row["healthy"]
    screen = case_screen_view(study, ref=row["case_ref"], load=lambda _: replayed)
    assert not screen["healthy"]
    assert [item["label"] for item in screen["cases"]["rows"]] == ["Case 0"]


def test_the_screens_keep_the_merged_case_healthy(merged):
    study = ScreenStudy.from_runs([merged])
    selection = {"question": "plan", "study": "cuts", "state": []}
    rows = table_view(study, selection=selection)["rows"]
    assert {row["case_ref"]["case_index"]: row["healthy"] for row in rows} == {
        0: True,
        1: False,
    }
    chosen = next(row["case_ref"] for row in rows if row["healthy"])
    screen = case_screen_view(study, ref=chosen, load=lambda _: merged)
    assert screen["healthy"]
