"""The preview and both CLI commands use the same checked quantities."""

import json
from pathlib import Path

import pytest
from netlab_model import read_model

from netlab import read_run, warnings
from netlab.cli import main
from netlab_ui.workspace import open_workspace

_MODEL = """units: {rate: Mb/s}
components: {R: {power: 7, power_max: 6, attrs: {capacity: 99}}}
network:
  nodes: {A: {hardware: {component: R}}, B: {}}
  links: {wire: {ends: [A, B], capacity: {A: 10, B: 100}}}
demands: {flow: {source: A, destination: B, rate: 6, scale: 2}}
"""


@pytest.mark.parametrize("with_question", [False, True])
def test_model_check_run_and_preview_warn_with_same_values(
    tmp_path: Path, capsys, with_question
):
    source = tmp_path / "network.yaml"
    text = _MODEL
    if with_question:
        text += """domains: {transport: {nodes: '**', forwarding: {routing: shortest_paths}}}
questions: {busy: {type: placement, demands: flow}}
"""
    source.write_text(text)
    observed = list(warnings(read_model(source)))
    assert [
        (row["code"], row["amount"], row["limit"], row["unit"]) for row in observed
    ] == [
        ("power-max-below-power", "7", "6", "W"),
        ("traffic-exceeds-links", "12", "10", "Mb/s"),
        ("platform-too-small", "100", "99", "Mb/s"),
    ]
    traffic = observed[1]
    if with_question:
        assert traffic["question"] == "busy"
        assert "question 'busy'" in traffic["message"]
    else:
        assert "question" not in traffic
        assert "all demands are sent together" in traffic["message"]
    main(["check", str(source), "--json"])
    assert json.loads(capsys.readouterr().out)["data"]["warnings"] == observed

    main(["run", str(source), "--output-dir", str(tmp_path / "out"), "--json"])
    assert (
        json.loads(capsys.readouterr().out)["data"]["rows"][0]["warnings"] == observed
    )
    (record,) = (tmp_path / "out").glob("*.run.json")
    assert list(read_run(record).warnings) == observed

    workspace = open_workspace(tmp_path)
    try:
        entry = next(
            item
            for item in workspace.project_view()["files"]
            if item["name"] == source.name
        )
        content = workspace.source({"id": entry["id"]})
        response = workspace.preview_drawing(
            {key: content[key] for key in ("id", "revision", "text")}
        )
    finally:
        workspace.close()
    for actual, expected in zip(response["warnings"], observed, strict=True):
        assert actual["code"] == expected["code"]
        place = actual["place"]
        assert place == expected["place"]
        prefix = f"{place['source']}:{place['line']}:{place['column']}: "
        assert prefix + actual["message"] == expected["message"]
