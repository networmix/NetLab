"""A number of one run names every coordinate in which the runs of its page differ."""

import csv
import json
from io import StringIO

import pytest

from netlab._screen_study import point_labels
from netlab.cli import main

MODEL = """\
units: {rate: Gb/s, resolution: 1}
components:
  Box: {capex: 50, power: 5, power_max: 10}
  Port: {capex: 7, power: 4, power_max: 6}
network:
  nodes:
    a: {hardware: {component: Box}}
    b: {hardware: {component: Box}}
    c: {hardware: {component: Box}}
  links:
    ab: {ends: [a, b], capacity: $width, hardware: {component: Port}}
    ac: {ends: [a, c], capacity: 10, hardware: {component: Port}}
    cb: {ends: [c, b], capacity: 10, hardware: {component: Port}}
domains: {net: {nodes: '**', forwarding: {routing: shortest_paths, admission: none}}}
demands: {d: {source: a, destination: b, rate: $rate}}
vars: {n: 1, rate: 9, width: 10}
failures: {fail: {any: $n, links: '**'}}
questions: {q: {type: placement, demands: '**', failures: fail}}
study:
  vars:
    cut: {one: {n: 1}, two: {n: 2}}
    load: {normal: {rate: 9}, high: {rate: 14}}
    width: WIDTHS
  baseline: {cut: one}
  metrics: [bac, cost_power]
  placement: q
  bw_levels: [0.9]
  reliable_bw_level: 0.9
"""


@pytest.fixture(scope="module", params=["[10]", "[10, 20]"], ids=["two", "three"])
def study(request, tmp_path_factory):
    folder = tmp_path_factory.mktemp("axes")
    source = folder / "axes.yaml"
    source.write_text(MODEL.replace("WIDTHS", request.param), encoding="utf-8")
    main(["run", str(source), "--output-dir", str(folder / "out")])
    points = [
        point
        for load in ("load normal", "load high")
        for point in (
            [load]
            if request.param == "[10]"
            else [f"{load} · width 10", f"{load} · width 20"]
        )
    ]
    return folder, points


@pytest.fixture
def ask(study, capsys):
    folder, _ = study

    def answer(screen, **request):
        asked = folder / "request.json"
        asked.write_text(json.dumps(request), encoding="utf-8")
        records = sorted(map(str, (folder / "out").glob("*.run.json")))
        plan = str(folder / "out/axes.plan.json")
        capsys.readouterr()
        command = ["screens", screen, *records, "--plan", plan]
        main([*command, "--request", str(asked)])
        printed = capsys.readouterr().out
        if request.get("format") == "csv":
            return list(csv.DictReader(StringIO(printed)))
        return json.loads(printed)

    return answer


CHOSEN = {"question": "q", "study": "fail"}


def test_the_runs_of_a_variant_are_told_apart(study, ask):
    _, points = study
    view = ask("variants")
    assert [one["label"] for one in view["variants"]] == ["one", "two"]
    for part in (view["variants"], view["descriptive"]["descriptions"]):
        for variant in part:
            assert [row["point"] for row in variant["rows"]] == points
    # Each reading stands under the traffic of its own run.
    for variant in view["descriptive"]["descriptions"]:
        for row in variant["rows"]:
            (offered,) = {
                reading["values"]["offered"]["exact"] for reading in row["readings"]
            }
            assert offered == ("14/1" if "load high" in row["point"] else "9/1")
    # A coordinate that the page has chosen is the same for every run.
    chosen = {"load": {"type": "str", "value": "high"}}
    narrowed = ask("variants", coordinate_values=chosen)["variants"]
    assert [[row.get("point") for row in one["rows"]] for one in narrowed] == [
        [point.removeprefix("load high · ") for point in points if "high" in point]
        if len(points) == 4
        else [None]
    ] * 2
    # Without an axis the variant has all coordinates, and nothing is left to say.
    whole = ask("variants", axis="load")
    assert all(
        "cut " in row["point"] for one in whole["variants"] for row in one["rows"]
    )


def test_the_largest_loss_names_its_run(study, ask):
    _, points = study
    asked = {"selection": CHOSEN, "include_axes": True}
    cases = ask("table", table="case_summary", **asked)
    assert cases["point_label"] == "points"
    assert {row["point"] for row in cases["rows"]} <= set(points)
    for row in cases["rows"]:
        if row["variant"] == "one":
            assert "load high" in row["point"], row
    # The selected variant does not change the names, so a link to its list keeps them.
    one = ask(
        "table",
        table="case_summary",
        include_axes=True,
        selection={**CHOSEN, "variant_keys": ['"one"']},
    )
    assert [row["point"] for row in one["rows"]] == [
        row["point"] for row in cases["rows"] if row["variant"] == "one"
    ]
    demands = ask("table", table="demand_summary", **asked)
    assert all("load high" in row["point"] for row in demands["rows"])
    single = ask("table", table="demands", **asked)
    assert {row["point"] for row in single["rows"]} == set(points)


def test_a_record_finds_its_run_in_the_study(study, ask, capsys):
    folder, points = study
    asked = {"table": "runs", "include_axes": True, "limit": 1}
    runs = ask("table", selection=CHOSEN, table="runs", include_axes=True)
    assert runs["axis"] == "cut" and len(runs["rows"]) == 2 * len(points)
    for row in runs["rows"]:
        records = [row["case_ref"]["record_revision"]]
        found = ask("table", selection={**CHOSEN, "records": records}, **asked)
        (one,) = found["rows"]
        # The choice of one record does not make its coordinates common to all runs.
        assert (one["row"], one["variant_label"], one["point"]) == (
            row["row"],
            row["variant_label"],
            row["point"],
        )
    # Its variants along another axis have other names.
    selection = {**CHOSEN, "records": records, "axis": "load"}
    other = ask("table", selection=selection, **asked)
    assert (other["axis"], other["rows"][0]["variant_label"]) == ("load", "high")
    assert other["rows"][0]["point"].startswith("cut two")
    with pytest.raises(SystemExit):
        ask("table", selection={**CHOSEN, "records": ["another"]}, **asked)
    assert "The study does not have this record" in capsys.readouterr().err


def test_csv_names_the_run_of_the_largest_loss_and_of_each_bill(study, ask):
    _, points = study
    asked = {"selection": CHOSEN, "include_axes": True, "format": "csv"}
    for table, column in (("case_summary", "loss_share"), ("demand_summary", "most")):
        shown = ask("table", table=table, selection=CHOSEN, include_axes=True)["rows"]
        rows = ask("table", table=table, **asked)
        assert [row[f"{column} point"] for row in rows] == [
            row["point"] for row in shown
        ]
    bills = ask("table", table="equipment_summary", **asked)
    boxes = {row["row"]: row for row in bills if row["name"] == "Box"}
    # The rows are in the order of the plan.
    assert [
        (row["variant"], row["coordinate:load"], row["coordinate:width"])
        for _, row in sorted(boxes.items())
    ] == [
        (
            cut,
            "high" if "high" in point else "normal",
            point[-2:] if "width" in point else "10",
        )
        for cut in ("one", "two")
        for point in points
    ]


@pytest.mark.parametrize(
    ("points", "labels"),
    [
        ([{"load": 1, "seed": 1}, {"load": 1, "seed": 2}], ["seed 1", "seed 2"]),
        ([{"load": 1}, {"load": 1}], ["", ""]),
        ([], []),
        # Values that look alike show their types, and a name decides nothing.
        ([{"load": 1}, {"load": "1"}], ["load 1", 'load "1"']),
        ([{"load": 1}, {"load": True}], ["load 1", "load True"]),
        ([{"point": "a"}, {"point": "b"}], ["point a", "point b"]),
        ([{"load": 1, "width": 2}, {"load": 1}], ["width 2", "width –"]),
    ],
)
def test_a_point_is_named_by_what_differs(points, labels):
    rows = {f"r{i}": point for i, point in enumerate(points)}
    assert list(point_labels(rows).values()) == labels
