"""The page on uncertain demand: its model, its output and its sums by hand."""

from __future__ import annotations

import json
from math import erfc, log, sqrt
from pathlib import Path

import pytest
import yaml

from netlab import read_run
from netlab.cli import main
from netlab.metrics.losses import placement_losses

ROOT = Path(__file__).parents[1]
PAGE = (ROOT / "docs/uncertain_demand.md").read_text(encoding="utf-8")
MODEL = ROOT / "tests/data/models/uncertain_demand.yaml"


def _run(source, output, capsys):
    main(["run", str(source), "--output-dir", str(output)])
    return capsys.readouterr().out


def _below(value):
    return erfc(-value / sqrt(2)) / 2


def test_the_page_shows_its_model_and_its_output(tmp_path, capsys):
    text = _run(MODEL, tmp_path, capsys)
    written = yaml.safe_load(MODEL.read_text())
    (shown,) = (block.split("```")[0] for block in PAGE.split("```yaml\n")[1:])
    for section, content in yaml.safe_load(shown).items():
        assert written[section] == content
    blocks = [block.split("```")[0] for block in PAGE.split("```text\n")[1:]]
    assert len(blocks) == 2 and all(block in text for block in blocks)


@pytest.mark.parametrize("sigma", [0.2, 0.3])
def test_the_shares_follow_the_lognormal_law(tmp_path, capsys, sigma):
    source = tmp_path / "model.yaml"
    source.write_text(MODEL.read_text().replace("sigma: 0.2", f"sigma: {sigma}"))
    _run(source, tmp_path, capsys)
    for row, capacity in enumerate((100, 120), 1):
        record = read_run(tmp_path / f"model-{row}.run.json")
        losses = placement_losses(record, "risk", significance=0.001)
        found = losses.classes[0]
        edge = (log(capacity / 80) + sigma**2 / 2) / sigma
        low, high = found.loss_probability.interval
        assert low < _below(-edge) < high
        volume = _below(sigma - edge) - capacity / 80 * _below(-edge)
        assert float(found.lost_volume_ratio) == pytest.approx(volume, abs=0.004)


def test_every_field_of_uncertain_demand_can_be_an_axis(tmp_path, capsys):
    document = yaml.safe_load(MODEL.read_text())
    axes = {
        "sigma": [0.1, 0.3],
        "mean": [1, 1.1],
        "headroom": [1, 1.5],
        "matrix": ["forecast", "measured"],
        "ratio": [0.01, 0.2],
    }
    document["vars"] |= {name: values[0] for name, values in axes.items()}
    document["demands"]["traffic"]["scale"] = {
        "mean": "$mean",
        "distribution": "lognormal",
        "sigma": "$sigma",
    }
    document["domains"]["backbone"]["forwarding"]["traffic_matrix"] = "$matrix"
    document["questions"]["risk"] |= {"max_loss_ratio": "$ratio", "iterations": 5}
    for name, values in axes.items():
        changed = document | {
            "study": {
                "vars": {name: values},
                "baseline": {name: values[0]},
                "metrics": ["draw_losses"],
            }
        }
        if name == "matrix":
            # Only a forecast has a headroom.
            changed = json.loads(json.dumps(changed))
            del changed["domains"]["backbone"]["forwarding"]["headroom"]
            del changed["vars"]["headroom"]
        source = tmp_path / f"{name}.yaml"
        source.write_text(yaml.safe_dump(changed, sort_keys=False))
        _run(source, tmp_path, capsys)
        for row, value in enumerate(values, 1):
            run = read_run(tmp_path / f"{name}-{row}.run.json")
            assert run.coordinates[name] == value
            model = run.model
            scale = run["risk"].drawn_scales[0]
            found = {
                "sigma": float(scale["sigma"]),
                "mean": float(run["risk"].cases[0].offered["traffic"].amount) / 80,
                "headroom": _forwarding(model).get("headroom"),
                "matrix": _forwarding(model)["traffic_matrix"],
                "ratio": float(placement_losses(run, "risk").limits[0].limit.value),
            }
            assert found[name] == pytest.approx(value)


def _forwarding(model):
    return model.domains.effective_at("forwarding", 0)[0]
