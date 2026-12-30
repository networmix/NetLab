"""Traffic whose own end is down is named wherever the answer says that nothing is lost."""

import csv
import json
from io import StringIO
from pathlib import Path

import netlab_model as nm
import pytest

import netlab
from netlab import cli
from netlab._screen_study import ScreenStudy
from netlab.views import case_screen_view, summary_view, table_view

MODEL = {
    "units": {"rate": "Gb/s", "time": "ms", "resolution": 1},
    "network": {
        "nodes": {"A": {}, "B": {}, "C": {}},
        "links": {
            "ab": {"ends": ["A", "B"], "capacity": 100},
            "ac": {"ends": ["A", "C"], "capacity": 60},
        },
    },
    "domains": {
        "net": {
            "nodes": "**",
            "forwarding": {"routing": "shortest_paths", "admission": "none"},
        }
    },
    "demands": {
        "b": {"source": "A", "destination": "B", "rate": 80},
        "c": {"source": "A", "destination": "C", "rate": 40},
    },
    "failures": {"site": {"nodes": "B"}, "link": {"links": "ab"}},
    "maintenance": {
        "work": {
            "select": {"nodes": "B"},
            "phases": [{"effect": "down"}],
            "duration": 10,
        }
    },
    "questions": {
        "link": {"type": "placement", "demands": "**", "failures": "link"},
        "site": {"type": "placement", "demands": "**", "failures": "site"},
        "work": {
            "type": "placement",
            "demands": "**",
            "maintenance": {"work": {"any": 1}},
        },
        "grow": {
            "type": "max_scale",
            "demands": "**",
            "failures": "site",
            "resolution": 0.25,
        },
        "grow_in_work": {
            "type": "max_scale",
            "demands": "**",
            "maintenance": {"work": {"any": 1}},
            "resolution": 0.25,
        },
    },
}


@pytest.fixture(scope="module")
def record(tmp_path_factory):
    folder: Path = tmp_path_factory.mktemp("excused")
    (folder / "net.yaml").write_text(json.dumps(MODEL))
    cli.main(["run", str(folder / "net.yaml"), "--output-dir", str(folder)])
    return folder / "net.run.json"


def said(capsys, *arguments):
    capsys.readouterr()
    cli.main(list(map(str, arguments)))
    return [line.strip() for line in capsys.readouterr().out.splitlines()]


def test_inspect_names_excused_traffic_beside_no_loss(record, capsys):
    lines = [line for line in said(capsys, "inspect", record) if "chance" not in line]
    link, site, work = (
        next(line for line in lines if line.startswith(f"{name} "))
        for name in ("link", "site", "work")
    )
    assert "worst 40 (lost 67%), case 1 · BW" in link and "excused" not in link
    assert "no case loses offered traffic · most excused 80 of 120 Gb/s, case 1" in site
    assert work.endswith("during work of B 40 Gb/s · 80 of 120 Gb/s excused")
    for question, case, line in (
        ("site", 0, "delivered 120 Gb/s"),
        ("site", 1, "delivered 40 Gb/s · 80 of 120 Gb/s excused"),
        ("work", 0, "delivered 40 Gb/s · 80 of 120 Gb/s excused"),
    ):
        shown = said(capsys, "inspect", record, "--question", question, "--case", case)
        assert shown[1] == line


def test_the_summary_has_a_field_for_the_excused_rate_under_work():
    run = netlab.run(nm.build_model(MODEL), names="work")
    (study,) = summary_view(run)["questions"][0]["studies"]
    largest = study["largest_excused"]
    assert study["excuses_traffic"] is True
    assert [largest[name]["exact"] for name in ("value", "of")] == ["80/1", "120/1"]
    assert (largest["ref"]["offset"], largest["bound"]) == (0, "exact")


def test_the_tables_and_their_csv_have_a_column_for_excused_traffic(record):
    study = ScreenStudy.from_runs([netlab.read_run(record)])
    chosen = {"question": "site"}
    text = table_view(study, selection=chosen, table="cases", format="csv")
    rows = list(csv.DictReader(StringIO(text)))
    column = next(name for name in rows[0] if name.startswith("excused"))
    assert [float(row[column]) for row in rows] == [0, 80]


def test_the_case_screen_does_not_say_that_nothing_is_lost(record):
    run = netlab.read_run(record)
    study = ScreenStudy.from_runs([run])
    table = table_view(
        study, selection={"question": "site"}, table="cases", load=lambda _: run
    )
    ref = table["rows"][-1]["case_ref"]
    screen = case_screen_view(study, ref=ref, load=lambda _: run, map=False)
    statement = screen["statement"]
    assert statement["text"] == "No offered traffic is lost"
    assert statement["details"][0] == "Excused 80 Gb/s"


def test_a_maximum_scale_names_the_traffic_that_its_cases_excuse(record, capsys):
    """Without B the case only has to carry 40, so its scale of 1.5 is no better."""
    lines = said(capsys, "inspect", record)
    at = next(i for i, line in enumerate(lines) if line.startswith("grow "))
    assert "scale 1.25 (worst: case 0, no failure)" in lines[at]
    assert "most excused 80 of 120 Gb/s at scale 1, case 1" in lines[at:]
    assert "80 of 120 Gb/s excused at scale 1" in lines
    for case, line in (
        (0, "scale 1.25"),
        (1, "scale 1.5 · 80 of 120 Gb/s excused at scale 1"),
    ):
        shown = said(capsys, "inspect", record, "--question", "grow", "--case", case)
        assert shown[1] == line


def test_the_tables_and_their_csv_have_the_excused_traffic_of_a_scale(record):
    study = ScreenStudy.from_runs([netlab.read_run(record)])
    text = table_view(
        study, selection={"question": "grow"}, table="cases", format="csv"
    )
    rows = list(csv.DictReader(StringIO(text)))
    assert [(row["scale"], float(row["excused (Gb/s)"])) for row in rows] == [
        ("1.25", 0),
        ("1.5", 80),
    ]


@pytest.mark.parametrize("live", (True, False))
def test_python_has_the_offer_of_each_case_of_a_scale(record, live):
    run = (
        netlab.run(nm.build_model(MODEL), names="grow")
        if live
        else netlab.read_run(record)
    )
    outcome = run["grow"]
    offers = [(case.offer.offered, case.offer.excused) for case in outcome.cases]
    assert offers == [
        (netlab.Quantity(120, "Gb/s"), netlab.Quantity(0, "Gb/s")),
        (netlab.Quantity(40, "Gb/s"), netlab.Quantity(80, "Gb/s")),
    ]
    worst, excused = netlab.answer_readings(outcome)
    assert worst["basis"] == "worst" and worst["values"]["scale"]["exact"] == "5/4"
    assert (excused["basis"], excused["case"]) == ("most_excused", 1)
    assert excused["values"]["excused"]["exact"] == "80/1"
    with pytest.raises(ValueError, match="inapplicable to placement"):
        _ = netlab.run(nm.build_model(MODEL), names="site")["site"].cases[0].offer
