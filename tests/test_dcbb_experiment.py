"""The two backbone designs, checked from solved and reopened records."""

import json
import re
from copy import deepcopy
from dataclasses import replace
from enum import IntEnum
from fractions import Fraction
from pathlib import Path
from xml.etree import ElementTree as ET

import networkx as nx
import numpy as np
import pytest

from experiments.dc_bb_interconnect.drawing import DcBbVisualizer
from experiments.dc_bb_interconnect.study import plan, report
from netlab import read_run, run_jobs
from netlab.artifacts import fingerprint


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    rows = plan(tmp_path_factory.mktemp("dcbb"))
    run_jobs(rows)
    return rows


def _change(rows, directory, change):
    job = replace(rows[0], output=directory / "changed.run.json")
    record = json.loads(rows[0].output.read_text())
    change(record)
    if "schema" in record:
        record.pop("content_sha256")
        record["content_sha256"] = fingerprint(record)
    job.output.write_text(json.dumps(record))
    return [job, rows[1]]


def _placed(record):
    return next(q for q in record["questions"] if q["name"] == "placed")


def _answer(record):
    (answer,) = _placed(record)["observation"]["document"]["answers"]
    return answer


def _cases(record):
    return _answer(record)["result"]["studies"][0]["cases"]


def _resealed(record):
    """Recompute the placement's answer fingerprint after a change, as a forger would."""
    question = _placed(record)
    question["expected"]["answer_sha256"] = fingerprint(
        question["observation"]["document"]
    )


def _healthy_cut(record):
    study = _answer(record)["result"]["studies"][0]
    case, *later = study["cases"]
    # Its loads need the link, and the reader would refuse them first.
    for field in ("case.fullest", "case.selected_loads"):
        for other in later:
            if other["readings"][field] == "control":
                other["readings"][field] = deepcopy(case["readings"][field])
        case["readings"][field] = {"unavailable": "not_recorded"}
    if "selected_cases" in study:
        remaining = [index for index in study.pop("selected_cases") if index != 0]
        if remaining:
            study["selected_cases"] = remaining
    for scope in case["scopes"]:
        scope.pop("loads", None)
    case["down"]["links"].append({"link": "wan-a1"})
    case["causes"].append(
        {"failure": "one-wire", "effect": "down", "element": {"link": "wan-a1"}}
    )
    _resealed(record)


def test_two_designs_use_their_healthy_scale_and_draw_the_recorded_model(
    runs, tmp_path
):
    # The report reads the planned rows' models to bind each record to its
    # row, and draws the topology from the recorded model; it solves nothing.
    data = report(runs)
    assert tuple(data) == ("path-b-50", "path-b-100")
    # Each design has two planes with 100 + b Gb/s in each direction and 100
    # Gb/s base offer per direction. Access never limits. After a directional
    # cut only east loses 100; after cutting both wires of plane 1 each loses
    # half its capacity, irrespective of how much that design could deliver.
    for capacity, scale, ratios, deliveries in (
        (50, 3, (Fraction(2, 3), Fraction(1, 2), Fraction(5, 6)), (400, 300, 500)),
        (100, 4, (Fraction(3, 4), Fraction(1, 2), Fraction(7, 8)), (600, 400, 700)),
    ):
        name = f"path-b-{capacity}"
        design = data[name]
        assert design.scale == scale and design.rate_unit == "Gb/s"
        assert set(design.failures) == {"one-wire", "one-plane", "eastbound-wire"}
        causes = {
            "one-wire": [
                {"failure": "one-wire", "effect": "down", "element": {"link": "wan-a1"}}
            ],
            "one-plane": [
                {
                    "failure": "one-plane",
                    "effect": "down",
                    "element": {"link": f"wan-{side}1"},
                }
                for side in "ab"
            ],
            "eastbound-wire": [
                {
                    "failure": "eastbound-wire",
                    "effect": "down",
                    "element": {"link": "wan-a1", "from": "bb-a1"},
                }
            ],
        }
        for (failure, events), ratio, delivered in zip(
            causes.items(), ratios, deliveries, strict=True
        ):
            reading = design.failures[failure]
            (case,) = reading.cases
            assert reading.weight_kind == "chance"
            assert (case.index, case.weight, case.causes) == (1, 1, events)
            assert (case.offered, case.delivered, case.excused) == (
                scale * 200,
                delivered,
                0,
            )
            assert reading.worst is case
            assert case.delivery_ratio == reading.mean_delivery_ratio == ratio
            east, west = (
                (ratios[0], 1) if failure == "eastbound-wire" else (ratio, ratio)
            )
            assert reading.directional_area == {"east": east, "west": west}
        drawing = design.topology
        assert drawing.backbone_attachment_counts() == dict.fromkeys(
            ("bb-a1", "bb-a2", "bb-b1", "bb-b2"), 1
        )
        assert set(drawing.graph.nodes) == {
            "dc-a",
            "bb-a1",
            "bb-a2",
            "bb-b1",
            "bb-b2",
            "dc-b",
        }
        assert drawing.graph.number_of_edges() == 8
        assert drawing.graph.size(weight="capacity") == 2200 + 2 * capacity
        assert set(drawing.graph["bb-a1"]["bb-b1"]) == {"wan-a1", "wan-b1"}
        path = tmp_path / f"{name}.svg"
        drawing.render_svg(path, png=False)
        svg = ET.parse(path)
        ns = {"s": "http://www.w3.org/2000/svg"}
        edges = svg.findall(".//s:g[@id='links']/s:line", ns)
        assert len(edges) == 8
        # A line overlaid on an identical line does not show two wires.
        points = {
            tuple(edge.attrib[key] for key in ("x1", "y1", "x2", "y2"))
            for edge in edges
        }
        assert len(points) == 8
        assert {
            edge.findtext("s:title", namespaces=ns)
            for edge in edges
            if "stroke-dasharray" in edge.attrib
        } == {"wan-b1", "wan-b2"}
        labels = {text.text for text in svg.findall(".//s:text", ns)}
        assert labels == {
            "DC–BB interconnect",
            "Healthy topology",
            "Site A · DC-1",
            "Site B · DC-1",
            "Plane 1",
            "Plane 2",
            "Site A",
            "Site B",
            "DC access",
            "WAN",
            "Secondary WAN (wan-b)",
        }
        assert len(svg.findall(".//s:g[@id='nodes']/s:circle", ns)) == 6
        assert not path.with_suffix(".png").exists()


def _intersects_box(start, end, bounds, margin):
    t_min, t_max = 0, 1
    for a, b, low, high in zip(start, end, bounds[:2], bounds[2:], strict=True):
        if a == b:
            if not low - margin <= a <= high + margin:
                return False
            continue
        t1, t2 = sorted(((low - margin - a) / (b - a), (high + margin - a) / (b - a)))
        t_min, t_max = max(t_min, t1), min(t_max, t2)
    return t_min <= t_max


def test_drawing_routes_wires_between_uneven_groups(tmp_path):
    graph = nx.MultiGraph()
    graph.add_node("dc/a/1", role="dc", site="A", dc_row_id=2)
    graph.add_node("dc/a/2", role="dc", site="A", dc_row_id=2)
    graph.add_node("dc/b", role="dc", site="B", dc_row_id=11)
    graph.add_node("bb/a/1", role="bb", site="A", bb_plane_id=3)
    graph.add_node("bb/a/2", role="bb", site="A", bb_plane_id=3)
    graph.add_node("bb/b/1", role="bb", site="B", bb_plane_id=3)
    for index in range(2, 13):
        graph.add_node(f"bb/b/{index}", role="bb", site="B", bb_plane_id=3)
    graph.add_node("bb/isolated", role="bb", site="A", bb_plane_id=8)
    graph.add_node("bb/b/other", role="bb", site="B", bb_plane_id=12)
    wires = {
        "access-a": ("dc/a/1", "bb/a/2", "dc_bb"),
        "access-b": ("dc/b", "bb/b/other", "dc_bb"),
        "wan-1": ("bb/a/2", "bb/b/1", "bb_intersite"),
        "wan-cross-plane": ("bb/a/1", "bb/b/other", "bb_intersite"),
    }
    for key, (u, v, kind) in wires.items():
        graph.add_edge(u, v, key=key, link_type=kind)
    output = tmp_path / "uneven.svg"
    drawing = DcBbVisualizer(graph)
    drawing.render_svg(output, png=False)
    root = ET.parse(output)
    ns = {"s": "http://www.w3.org/2000/svg"}
    assert len(root.findall(".//s:g[@id='nodes']/s:circle", ns)) == len(graph)
    boxes = []
    for box in root.findall(".//s:g[@id='boxes']/s:rect", ns):
        x, y, w, h = (float(box.get(key)) for key in ("x", "y", "width", "height"))
        boxes.append((x, y, x + w, y + h))
    edges = {
        edge.findtext("s:title", namespaces=ns): edge
        for edge in root.findall(".//s:g[@id='links']/*", ns)
    }
    assert edges.keys() == wires.keys()
    for name, edge in edges.items():
        if "points" in edge.attrib:
            points = [
                tuple(map(float, p.split(","))) for p in edge.get("points").split()
            ]
        else:
            points = [
                (float(edge.get(x)), float(edge.get(y)))
                for x, y in (("x1", "y1"), ("x2", "y2"))
            ]
        u, v, _ = wires[name]
        assert {points[0], points[-1]} == {drawing.positions[u], drawing.positions[v]}
        obstacles = [
            box
            for box in boxes
            if not any(_intersects_box(p, p, box, 0) for p in (points[0], points[-1]))
        ]
        radius = drawing.style.node_radius
        obstacles.extend(
            (x - radius, y - radius, x + radius, y + radius)
            for node, (x, y) in drawing.positions.items()
            if node not in (u, v)
        )
        for box in obstacles:
            for start, end in zip(points, points[1:], strict=False):
                assert not _intersects_box(
                    start, end, box, float(edge.get("stroke-width")) / 2
                )


@pytest.mark.parametrize("drawn", [False, True])
def test_weights_zero_delivery_and_excused_requests(tmp_path, drawn):
    rows = plan(tmp_path)
    row = rows[0]
    document = deepcopy(row.model)
    document["failures"] = {
        "mix": {
            "modes": [
                {"weight": 1, "failures": []},
                {"weight": 2, "failures": [{"links": "wan-a1", "from": "bb-a1"}]},
                {
                    "weight": 1,
                    "failures": [
                        {"links": ["wan-a1", "wan-a2", "wan-b1", "wan-b2"], "any": 4}
                    ],
                },
            ]
        },
        "endpoint": {"nodes": "dc-a"},
    }
    if not drawn:
        document["failures"]["mixed-endpoint"] = {
            "modes": [
                {"weight": 1, "failures": []},
                {"weight": 1, "failures": [{"nodes": "dc-a"}]},
            ]
        }
    question = document["questions"]["placed"]
    question["failures"] = list(document["failures"])
    if drawn:
        document["failures"]["mix"] = {"links": "wan-a1", "from": "bb-a1"}
        question.update(iterations=12, seed=3)
    rows[0] = replace(row, model=document)
    run_jobs(rows)
    result = report(rows)[row.row].failures
    mix = result["mix"]
    assert mix.weight_kind == ("occurrences" if drawn else "chance")
    # The drawn policy has only one possible draw. The exact policy has
    # masses 1:2:1, including its healthy case with positive weight.
    if drawn:
        (case,) = mix.cases
        assert (case.index, case.delivered, case.weight) == (1, 500, 12)
        assert mix.mean_delivery_ratio == Fraction(5, 6)
        assert mix.directional_area == {"east": Fraction(2, 3), "west": 1}
        assert mix.worst is case
    else:
        assert {case.delivered: case.weight for case in mix.cases} == {
            600: Fraction(1, 4),
            500: Fraction(1, 2),
            0: Fraction(1, 4),
        }
        assert mix.mean_delivery_ratio == Fraction(1, 4) + Fraction(1, 2) * Fraction(
            5, 6
        )
        assert mix.directional_area == {"east": Fraction(7, 12), "west": Fraction(3, 4)}
        assert mix.worst is not None and mix.worst.delivery_ratio == 0
        assert mix.worst.delivered == 0 and mix.worst.offered == 600
    endpoint = result["endpoint"]
    (case,) = endpoint.cases
    assert (case.delivered, case.offered, case.excused, case.delivery_ratio) == (
        0,
        0,
        600,
        None,
    )
    assert endpoint.worst is None and endpoint.mean_delivery_ratio is None
    assert endpoint.directional_area == {"east": 0, "west": 0}

    if not drawn:
        mixed = result["mixed-endpoint"]
        assert [
            (c.weight, c.offered, c.excused, c.delivery_ratio) for c in mixed.cases
        ] == [
            (Fraction(1, 2), 600, 0, 1),
            (Fraction(1, 2), 0, 600, None),
        ]
        assert mixed.worst is mixed.cases[0]
        assert mixed.mean_delivery_ratio is None


def _no_scale(record):
    record["questions"] = [q for q in record["questions"] if q["name"] != "scale"]
    record["requested_questions"].remove("scale")


@pytest.mark.parametrize(
    "change,message",
    [
        (lambda r: r.clear(), "expected a netlab-run/10 record"),
        (lambda r: r.update(status="failed"), "issues"),
        (_healthy_cut, "Study 'one-wire' needs a control without failures"),
        (
            lambda r: _cases(r)[0]["causes"].append(
                {"failure": "one-wire", "effect": "down", "element": {"link": "wan-a1"}}
            ),
            "Question 'placed': ",
        ),
        (lambda r: _cases(r).reverse(), "Question 'placed': "),
        (_no_scale, "requested_questions and questions must match model order"),
        (
            lambda r: r["requested_questions"].remove("placed"),
            "requested_questions and questions must match model order",
        ),
        (
            lambda r: r["coordinates"].update({"path-b": 100}),
            "planned row identity and coordinates",
        ),
        (
            lambda r: r["coordinates"].update({"path-b": 50.0}),
            "Record 'path-b-50' does not match its planned row identity",
        ),
        (lambda r: _cases(r).pop(), "Question 'placed': "),
        (lambda r: _cases(r)[1].update(chance=0), "Question 'placed': "),
        (
            lambda r: r["provenance"]["model"].update(document="{}"),
            "provenance.model",
        ),
        (
            lambda r: r["provenance"]["model"].update(view_digest=""),
            "view_digest",
        ),
    ],
)
def test_report_refuses_an_unusable_record(runs, tmp_path, change, message):
    assert report(runs)[runs[0].row].scale == 3
    with pytest.raises(ValueError, match=message):
        report(_change(runs, tmp_path, change))


def test_report_refuses_a_checked_noncompleted_run(runs, tmp_path):
    row = replace(runs[0], output=tmp_path / "refused.run.json")
    absent = tmp_path / "absent.yaml"
    run_jobs([replace(row, model=absent)])
    result = read_run(row.output)
    assert result.status == "refused" and str(absent) in result.reason
    with pytest.raises(ValueError, match="Expected a completed run"):
        report([row, runs[1]])


def test_report_needs_placement_in_addition_to_the_healthy_scale(runs, tmp_path):
    row = replace(runs[0], names="scale", output=tmp_path / "scale-only.run.json")
    result = run_jobs([row])[row.row]
    assert tuple(result) == ("scale",) and result["scale"].cases[0].scale == 3
    with pytest.raises(ValueError, match="The run has no answer for 'placed'"):
        report([row, runs[1]])


def _under_maintenance(document):
    # Draining bb-a1 leaves its plane's other wire: every study still delivers.
    document["domains"]["net"]["drain"] = {"hard": "exclude"}
    document["maintenance"] = {
        "work": {"select": {"nodes": "bb-a1"}, "phases": [{"drain": "hard"}]}
    }
    document["questions"]["placed"]["maintenance"] = {"work": {"any": 1}}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (
            lambda doc: doc["demands"].__setitem__("north", doc["demands"].pop("east")),
            "Question 'placed' needs the east and west demands",
        ),
        (
            _under_maintenance,
            "needs distinct named failure studies without maintenance",
        ),
    ],
)
def test_report_reads_only_the_planned_question_shape(tmp_path, change, message):
    # A plan whose placement has other directions, or asks under maintenance,
    # is solved and published; the report does not read it.
    rows = plan(tmp_path)
    document = deepcopy(rows[0].model)
    change(document)
    if "north" in document["demands"]:
        for name in ("scale", "placed"):
            document["questions"][name]["demands"] = ["north", "west"]
    rows[0] = replace(rows[0], model=document)
    run_jobs(rows)
    with pytest.raises(ValueError, match=message):
        report(rows)


def test_report_refuses_a_record_of_another_model(runs, tmp_path):
    # The plan's path-b-50 now carries 60 Gb/s on each secondary wire, but the
    # record on disk was run with 50: it is refused, not read as the new plan.
    changed = deepcopy(runs[0].model)
    changed["vars"]["path-b"] = 60
    with pytest.raises(
        ValueError, match="'path-b-50' was run on another model than its planned row"
    ):
        report([replace(runs[0], model=changed), runs[1]])
    # A plan whose model cannot be read is an error naming the file.
    absent = tmp_path / "absent.yaml"
    with pytest.raises(ValueError, match=re.escape("cannot read document: [Errno 2]")):
        report([replace(row, model=absent) for row in runs])


@pytest.mark.parametrize(
    "coordinates", [{"path-b": 100.0}, {"path-b": 100, "spare": float("nan")}]
)
def test_report_compares_planned_coordinates_by_type(runs, coordinates):
    # The row was published with the integer 100; a plan naming 100.0 is
    # another point, and run_jobs refuses a plan with a NaN coordinate.
    planned = [runs[0], replace(runs[1], coordinates=coordinates)]
    with pytest.raises(
        ValueError,
        match="Record 'path-b-100' does not match its planned row identity and coordinates",
    ):
        report(planned)


class _Capacity(IntEnum):
    HIGH = 100


@pytest.mark.parametrize("value", [np.int64(100), _Capacity.HIGH])
def test_report_reads_planned_coordinates_as_run_jobs_publishes_them(
    runs, tmp_path, value
):
    # run_jobs publishes a NumPy integer or an IntEnum 100 as the integer 100,
    # and the report reads the plan that published it.
    row = replace(
        runs[1], coordinates={"path-b": value}, output=tmp_path / "typed.run.json"
    )
    assert run_jobs([row])[row.row].status == "completed"
    (published,) = json.loads(row.output.read_text())["coordinates"].values()
    assert type(published) is int and published == 100
    expected = {name: reading.scale for name, reading in report(runs).items()}
    readings = report([runs[0], row])
    assert {name: reading.scale for name, reading in readings.items()} == expected


def test_report_refuses_two_published_rows_of_one_name(runs, tmp_path):
    # Two plans publish a row named 'trial' each, with other coordinates and scales.
    first, second = (
        replace(row, row="trial", output=tmp_path / f"{index}.run.json")
        for index, row in enumerate(runs)
    )
    for row in (first, second):
        assert run_jobs([row])["trial"].status == "completed"
    for rows in ([first, second], [second, first]):
        with pytest.raises(ValueError, match="Empty or duplicate row name: 'trial'"):
            report(rows)


def test_absent_healthy_direction_and_unattached_backbone_device(tmp_path):
    rows = plan(tmp_path)
    row = rows[0]
    document = deepcopy(row.model)
    document["demands"]["east"]["rate"] = 0
    del document["network"]["links"]["access-a2"]
    rows[0] = replace(row, model=document)
    run_jobs(rows)
    result = report(rows)[row.row]
    # The westbound 100 Gb/s demand can only reach dc-a through the first
    # plane (150 Gb/s). Cutting that plane leaves an up but disconnected end.
    assert result.scale == Fraction(3, 2)
    assert result.failures["one-plane"].directional_area == {"east": None, "west": 0}
    assert result.topology.backbone_attachment_counts() == {
        "bb-a1": 1,
        "bb-a2": 0,
        "bb-b1": 1,
        "bb-b2": 1,
    }


@pytest.mark.parametrize(
    "section,name,label,message",
    [
        ("nodes", "bb-a1", "bb_plane_id", "Node 'bb-a1' has no DC–BB layout labels"),
        ("nodes", "dc-a", None, "Node 'dc-a' has no DC–BB layout labels"),
        ("links", "wan-a1", None, "Link 'wan-a1' has no DC–BB link type"),
        ("links", None, None, "Link 'access-a1' has no DC–BB link type"),
    ],
    ids=("missing-label", "node-without-attrs", "link-without-attrs", "no-link-attrs"),
)
def test_refuses_a_missing_layout_label(tmp_path, section, name, label, message):
    rows = plan(tmp_path)
    row = rows[0]
    document = deepcopy(row.model)
    elements = document["network"][section]
    if name is None:
        for element in elements.values():
            del element["attrs"]
    elif label is None:
        del elements[name]["attrs"]
    else:
        del elements[name]["attrs"][label]
    rows[0] = replace(row, model=document)
    run_jobs(rows)
    with pytest.raises(ValueError, match=message):
        report(rows)


def test_readme_study_example(tmp_path, monkeypatch, capsys):
    from experiments.dc_bb_interconnect import study

    readme = Path(study.__file__).with_name("README.md")
    (example,) = re.findall(r"```python\n(.*?)```", readme.read_text(), re.DOTALL)
    monkeypatch.chdir(tmp_path)
    exec(compile(example, str(readme), "exec"), {"__name__": "__main__"})
    first = capsys.readouterr().out
    exec(compile(example, str(readme), "exec"), {"__name__": "__main__"})
    lines = capsys.readouterr().out.splitlines()
    assert lines == first.splitlines()
    assert [line for line in lines if line.startswith("path-b-")] == [
        "path-b-50 wan-b=50 Gb/s 3 300 Gb/s 1/2",
        "path-b-100 wan-b=100 Gb/s 4 400 Gb/s 1/2",
    ]
    assert sorted(p.name for p in (tmp_path / "build/dc-bb-study").iterdir()) == [
        "path-b-100.run.json",
        "path-b-50.run.json",
        "topology.svg",
    ]
