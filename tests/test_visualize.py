"""The optional renderer writes SVG and PNG without printing to stdout."""

import builtins
import sys
import xml.etree.ElementTree as ET
from struct import unpack
from types import SimpleNamespace

import networkx as nx
import pytest

from netlab.visualize import GraphVisualizer


class TinyVisualizer(GraphVisualizer):
    def layout(self):
        self.positions = {
            "A": (20, 20),
            "B": (40, 20),
            "C": (20, 50),
            "D": (40, 50),
            "isolated": (900, 800),
        }
        self.canvas_width, self.canvas_height = 1000, 900
        return self.positions


@pytest.fixture
def visualizer():
    graph = nx.Graph([("A", "B"), ("C", "D")])
    graph.add_node("isolated")
    return TinyVisualizer(graph)


def test_svg_keeps_isolated_nodes_and_draws_each_edge_once(
    visualizer, tmp_path, monkeypatch, capsys
):
    monkeypatch.setitem(sys.modules, "cairosvg", None)
    output = tmp_path / "nested/graph.svg"
    visualizer.render_svg(output, png=False)
    assert capsys.readouterr().out == ""
    assert not output.with_suffix(".png").exists()
    root = ET.parse(output).getroot()
    namespace = {"s": "http://www.w3.org/2000/svg"}
    links = root.find("s:g[@id='links']", namespace)
    assert links is not None and len(links) == 2
    assert (root.attrib["width"], root.attrib["height"]) == ("1000", "900")
    nodes = root.find("s:g[@id='nodes']", namespace)
    assert nodes is not None and len(nodes) == 5


def test_default_png_doubles_the_canvas(visualizer, tmp_path, capsys):
    output = tmp_path / "graph.svg"
    visualizer.render_svg(output)
    assert capsys.readouterr().out == ""
    with output.with_suffix(".png").open("rb") as png:
        assert png.read(16) == b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
        assert unpack(">II", png.read(8)) == (2000, 1800)


def test_missing_cairosvg_keeps_the_svg(visualizer, tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "cairosvg", None)
    output = tmp_path / "graph.svg"
    with pytest.raises(ImportError, match=r"netlab\[visualization\]"):
        visualizer.render_svg(output)
    assert ET.parse(output).getroot().tag == "{http://www.w3.org/2000/svg}svg"
    assert not output.with_suffix(".png").exists()


def test_missing_native_cairo_keeps_the_svg(visualizer, tmp_path, monkeypatch):
    load = builtins.__import__
    failure = OSError("no library called 'cairo' was found")

    def import_without_cairo(name, *args, **kwargs):
        if name == "cairosvg":
            raise failure
        return load(name, *args, **kwargs)

    output = tmp_path / "graph.svg"
    with monkeypatch.context() as patch:
        patch.setattr(builtins, "__import__", import_without_cairo)
        with pytest.raises(
            ImportError, match=r"native Cairo.*netlab\[visualization\]"
        ) as error:
            visualizer.render_svg(output)
    assert error.value.__cause__ is failure
    assert ET.parse(output).getroot().tag == "{http://www.w3.org/2000/svg}svg"
    assert not output.with_suffix(".png").exists()


def test_png_output_error_propagates(visualizer, tmp_path, monkeypatch):
    failure = OSError("cannot write the PNG")

    def fail_to_write(**kwargs):
        raise failure

    monkeypatch.setitem(sys.modules, "cairosvg", SimpleNamespace(svg2png=fail_to_write))
    output = tmp_path / "graph.svg"
    with pytest.raises(OSError) as error:
        visualizer.render_svg(output)
    assert error.value is failure
