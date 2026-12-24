"""A refusal about a field that is not written names the record that lacks it."""

from pathlib import Path

import pytest

from netlab import read_run
from netlab.cli import main

pytest.importorskip("netlab_sim")

MODEL = Path(__file__).parent / "data/models/diamond_repair.yaml"
STUDY = "study:\n  vars: {offer: [8, 6]}\n"


def _places(tmp_path, text):
    source = tmp_path / "model.yaml"
    source.write_text(text)
    with pytest.raises(SystemExit):
        main(["run", str(source), "--output-dir", str(tmp_path / "out")])
    found = []
    for path in sorted((tmp_path / "out").glob("*.run.json")):
        (issue,) = read_run(path)["q"].issues
        assert "write local_repair" in issue["message"]
        (place,) = issue["places"]
        assert place["key_path"][-1] == "local_repair"
        source_name = Path(place["source"]).name
        found.append((source_name, place["line"], place["column"]))
    return found


def test_a_study_names_the_same_place_as_its_plain_model(tmp_path, capsys):
    text = MODEL.read_text()
    (line,) = (n for n, row in enumerate(text.splitlines(), 1) if "  A: {" in row)
    column = text.splitlines()[line - 1].index("{") + 1
    plain, study = tmp_path / "plain", tmp_path / "study"
    plain.mkdir()
    study.mkdir()
    assert _places(plain, text) == [("model.yaml", line, column)]
    assert _places(study, text + STUDY) == [("model.yaml", line, column)] * 2
    assert "records#1" not in "".join(capsys.readouterr())


def test_a_record_that_a_step_adds_keeps_its_place(tmp_path):
    text = MODEL.read_text().replace("$offer", "8")
    units, body = text.split("network:\n")
    added = "".join(f"      {row}\n" for row in ("network:\n" + body).splitlines())
    text = f"{units.replace('vars: {offer: 8}', '')}recipe:\n  - add:\n{added}"
    lines = text.splitlines()
    (line,) = (n for n, row in enumerate(lines, 1) if "  A: {" in row)
    assert _places(tmp_path, text) == [
        ("model.yaml", line, lines[line - 1].index("{") + 1)
    ]
