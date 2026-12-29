"""A number of one run names every coordinate in which the runs of its page differ."""

import csv
import json
from io import StringIO

import pytest

from netlab import ModelJob, read_run, readings, run_jobs
from netlab._screen_study import point_labels, points_word, variant_names
from netlab.cli import main
from netlab.views import ScreenStudy, study_view, table_view, variants_view

MODEL = """\
units: {rate: Gb/s, time: s, resolution: 1}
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
rules:
  - {nodes: '**', set: {detection_time: 1, fib_update_time: 1, local_repair: false}}
domains:
  net:
    nodes: '**'
    spf_delay: 10
    forwarding: {routing: shortest_paths, admission: none}
demands: {d: {source: a, destination: b, rate: $rate}}
vars: {n: 1, rate: 9, width: 10}
failures: {fail: {any: $n, links: '**'}}
questions:
  q: {type: placement, demands: '**', failures: fail}
  timed: {type: loss_over_time, demands: '**', failures: fail, horizon: 60}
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
        (
            [{"load": 1, "seed": 1}, {"load": 2, "seed": 1}, {"load": 2, "seed": 2}],
            ["load 1 · seed 1", "load 2 · seed 1", "load 2 · seed 2"],
        ),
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


@pytest.mark.parametrize(
    ("points", "word"),
    [
        ([{"seed": 1}, {"seed": 2}], "seeds"),
        # A coordinate that the page has chosen does not make the seeds into points.
        ([{"load": 1, "seed": 1}, {"load": 1, "seed": 2}], "seeds"),
        ([{"load": 1, "seed": 1}, {"load": 2, "seed": 1}], "points"),
    ],
)
def test_a_number_of_all_runs_says_what_they_are(points, word):
    assert points_word(points) == word


SEEDS = (
    MODEL.replace("failures: fail}", "failures: fail, iterations: 5, seed: $seed}")
    .replace("width: 10}\n", "width: 10, seed: 1}\n", 1)
    .replace("    width: WIDTHS\n", "    seed: [1, 2]\n")
)


@pytest.fixture(scope="module")
def seeded(tmp_path_factory):
    folder = tmp_path_factory.mktemp("seeds")
    (folder / "axes.yaml").write_text(SEEDS, encoding="utf-8")
    main(["run", str(folder / "axes.yaml"), "--output-dir", str(folder / "out")])
    return [read_run(path) for path in sorted((folder / "out").glob("*.run.json"))]


def screen(runs, coordinates=None, expected=None):
    coordinates = coordinates or {run.row: dict(run.coordinates) for run in runs}
    report = {"axis": "cut", "baseline": "one", "coordinates": coordinates}
    return ScreenStudy.from_runs(runs, expected=expected or coordinates, report=report)


def test_the_run_of_a_largest_loss_is_named_with_its_seed(seeded):
    study = screen(seeded)
    points = study.point_names({}, "cut")
    assert len(set(points.values())) == 4 and all(
        "seed" in one for one in points.values()
    )
    of_revision = {row.revision: points[row.row] for row in study.rows}
    for table, ref, column in (
        ("case_summary", "case_ref", "loss_share point"),
        ("demand_summary", "most_case_ref", "most point"),
    ):
        asked = {"selection": CHOSEN, "table": table}
        shown = table_view(study, **asked)["rows"]
        assert shown
        for row in shown:
            assert row["point"] == of_revision[row[ref]["record_revision"]]
        exported = csv.DictReader(StringIO(table_view(study, **asked, format="csv")))
        assert [row[column] for row in exported] == [row["point"] for row in shown]
    # Loss reads the names of the runs of the variant.
    for one in variants_view(study)["variants"]:
        assert {row["revision"]: row["point"] for row in one["rows"]}.items() <= (
            of_revision.items()
        )


def test_a_case_says_how_many_runs_of_its_variant_answered(seeded):
    whole = screen(seeded)
    asked = {"selection": CHOSEN, "table": "case_summary"}
    assert {
        (row["runs"], row["runs_planned"]) for row in table_view(whole, **asked)["rows"]
    } == {(4, 4)}
    names = [row.row for row in whole.rows]
    coordinates = {run.row: dict(run.coordinates) for run in seeded}
    (lost,) = [
        name
        for name, one in coordinates.items()
        if one == {"cut": "one", "load": "high", "seed": 2}
    ]
    part = screen(
        [run for run in seeded if run.row != lost], coordinates, expected=names
    )
    found = table_view(part, **asked)
    assert {
        (row["variant"], row["runs"], row["runs_planned"]) for row in found["rows"]
    } == {("one", 3, 4), ("two", 4, 4)}
    # The seeds of one page are planned on their own.
    high = {**CHOSEN, "coordinates": {"load": ["high"]}}
    slice_ = table_view(part, selection=high, table="case_summary")["rows"]
    assert {(row["variant"], row["runs"], row["runs_planned"]) for row in slice_} == {
        ("one", 1, 2),
        ("two", 2, 2),
    }
    seed = table_view(
        part, selection={**CHOSEN, "seed_keys": ["1"]}, table="case_summary"
    )
    assert {(row["runs"], row["runs_planned"]) for row in seed["rows"]} == {(2, 2)}


@pytest.mark.parametrize(
    ("values", "names"),
    [
        ([1, 2, "a"], ["1", "2", "a"]),
        ([1, "1"], ["1 (number)", "1 (text)"]),
        # The type is added to one value, and the result is the text of another one.
        ([1, "1", "1 (number)"], ["1 (number)", "1 (text)", "1 (number) (text)"]),
        (
            [1, "1", "1 (number)", "1 (number) (text)"],
            ["1 (number)", "1 (text)", "1 (number) (text)", "1 (number) (text) (text)"],
        ),
        ([True, "True", 1], ["True (true or false)", "True (text)", "1"]),
    ],
)
def test_different_values_of_a_plan_have_different_names(values, names):
    for order in (1, -1):
        found = variant_names(values[::order])
        assert list(found.values()) == names[::order]
        assert len(set(found.values())) == len(values)


@pytest.fixture(scope="module")
def typed(tmp_path_factory):
    """Real records of a study with the load 1 and the load "1"."""
    folder = tmp_path_factory.mktemp("typed")
    report = {"axis": "cut", "baseline": "one", "metrics": ["bac", "cost_power"]}
    report |= {
        "placement": "q",
        "failure_study": "fail",
        "bw_levels": [0.9],
        "reliable_bw_level": 0.9,
    }
    jobs = []
    for load, rate in ((1, 9), ("1", 14)):
        model = folder / f"model-{rate}.yaml"
        text = MODEL.partition("study:\n")[0]
        model.write_text(text.replace("rate: 9", f"rate: {rate}"), encoding="utf-8")
        for cut in ("one", "two"):
            row = f"typed-{len(jobs) + 1}"
            place = {"cut": cut, "load": load, "size": 5}
            record = folder / f"{row}.run.json"
            jobs.append(
                ModelJob(row, model, record, coordinates=place, **readings(report))
            )
    batch = run_jobs(jobs, report=report)
    assert all(batch[job.row].status == "completed" for job in jobs)
    return screen([read_run(job.output) for job in jobs])


@pytest.mark.parametrize(
    ("question", "asked"),
    [
        *(
            (question, {"table": table})
            for question in ("q", "timed")
            for table in ("case_summary", "equipment_summary", "runs")
        ),
        ("q", {"table": "demand_summary"}),
        ("q", {"table": "cases"}),
        ("q", {"table": "demands"}),
        ("q", {"table": "cases", "group_by": ["coordinate:load", "coordinate:size"]}),
    ],
    ids=str,
)
def test_csv_keeps_a_number_and_a_text_apart(typed, question, asked):
    chosen = {"question": question, "study": "fail", "axis": "cut"}
    if question == "q" and asked["table"].startswith(("case_s", "demand_s")):
        # A row of all runs of a variant has only the coordinates that they share.
        chosen["axis"] = "load"
    text = table_view(typed, selection=chosen, include_axes=True, format="csv", **asked)
    rows = list(csv.DictReader(StringIO(text)))
    assert {row["coordinate:load"] for row in rows} == {"1 (number)", "1 (text)"}
    # Other values stay as they are, so a program still reads numbers.
    assert {row["coordinate:size"] for row in rows} == {"5"}


def test_the_values_of_an_axis_keep_a_number_and_a_text_apart(typed):
    axes = {axis["key"]: axis["values"] for axis in variants_view(typed)["axes"]}
    assert [value["label"] for value in axes["load"]] == ["1 (number)", "1 (text)"]
    assert [value["label"] for value in axes["size"]] == ["5"]


def test_a_csv_with_one_coordinate_as_columns_keeps_the_types(typed):
    text = table_view(
        typed,
        selection=CHOSEN,
        table="cases",
        include_axes=True,
        group_by=["coordinate:cut"],
        pivot="coordinate:load",
        value="delivery",
        format="csv",
    )
    names = next(csv.reader(StringIO(text)))
    assert len(set(names)) == len(names)
    assert any(name.startswith('["delivery",1]') for name in names), names
    assert any(name.startswith('["delivery","1"]') for name in names), names


def test_coordinates_outside_the_baseline_answer_without_it(study):
    folder, points = study
    runs = [read_run(path) for path in sorted((folder / "out").glob("*.run.json"))]
    found = screen(runs)
    view = variants_view(found, coordinates={"cut": ["two"]})
    assert [(one["label"], one["baseline"]) for one in view["variants"]] == [
        ("two", False)
    ]
    assert len(view["variants"][0]["rows"]) == len(points)
    # The same question with one typed value has the same numbers.
    value = {"cut": {"type": "str", "value": "two"}}
    typed = variants_view(found, coordinate_values=value)
    for key in ("variants", "metrics", "extra_capacity", "bottleneck"):
        assert view[key] == typed[key]
    assert variants_view(found, coordinates={"cut": ["none"]})["variants"] == []
    assert study_view(found, selection={**CHOSEN, "coordinates": {"cut": ["two"]}})
