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
    _, link, *_, site, work = (
        line for line in said(capsys, "inspect", record) if "chance" not in line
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
