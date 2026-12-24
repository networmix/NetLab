"""Equivalent ways of writing a change must have the same effect on a comparison."""

import json
import os
from copy import deepcopy
from fractions import Fraction

import pytest

from netlab import diff
from netlab.cli import main


def _model():
    return {
        "units": {"rate": "Gb/s", "resolution": 1},
        "network": {
            "nodes": {"a": {}, "b": {}},
            "links": {
                "ab": {"ends": ["a", "b"], "capacity": 10},
                "cd": {"ends": ["a", "b"], "capacity": 10},
            },
        },
        "domains": {
            "net": {
                "nodes": "**",
                "forwarding": {"routing": "shortest_paths", "admission": "none"},
            }
        },
        "demands": {"d": {"source": "a", "destination": "b", "rate": 16}},
        "failures": {"cut": {"links": "**", "any": 1}},
        "questions": {
            "placed": {"type": "placement", "demands": "**", "failures": "cut"},
            "most": {"type": "max_scale", "demands": "**", "resolution": 0.01},
        },
    }


def _compare(tmp_path, before, after):
    source = tmp_path / "test.json"
    for name, model in (("a", before), ("b", after)):
        source.write_text(json.dumps(model))
        main(["run", str(source), "--output-dir", str(tmp_path / name)])
    source.unlink()
    (group,) = diff(tmp_path / "a", tmp_path / "b")["groups"]
    (pair,) = group["pairs"]
    return group, pair, {item["question"]: item for item in pair["answers"]}


def test_recipe_start_and_steps(tmp_path):
    a = _model()
    a["physical"] = {"site": {"attrs.region": "west"}}
    a["rules"] = [{"links": "cd", "set": {"metric": 1}}]
    a["demands"]["d"]["rate"] = 20
    a["recipe"] = [{"add": {key: a.pop(key) for key in ["demands", "questions"]}}]
    a["study"] = {"metrics": ["delivered"]}
    b = deepcopy(a)
    b["rules"][0]["set"]["metric"] = 5
    b["network"]["nodes"]["a"]["attrs.role"] = "core"
    b["physical"]["site"]["attrs.region"] = "east"
    group, _, answers = _compare(tmp_path, a, b)
    assert (
        answers["placed"]["metrics"]["healthy.delivered"]["delta"]["exact"] == "-10/1"
    )
    paths = [edit["path"] for edit in group["changes"]]
    assert ["rules", 0, "set", "metric"] in paths
    assert ["network", "nodes", "a", "attrs.role"] in paths
    assert ["physical", "site", "attrs.region"] in paths


def test_equal_total_cannot_justify_a_share_delta(tmp_path):
    a = _model()
    a["demands"]["e"] = {"source": "b", "destination": "a", "rate": 4}
    b = deepcopy(a)
    for demand in b["demands"].values():
        demand["rate"] = 10
    _, _, answers = _compare(tmp_path, a, b)
    metrics = answers["placed"]["metrics"]
    assert metrics["BAC"]["before"]["exact"] == "7/10"
    assert metrics["BAC"]["after"]["exact"] == "1/1"
    for key in ("BAC", "BW@90", "worst.lost_share", "healthy.lost_share"):
        assert metrics[key]["delta"] is None and "matri" in metrics[key]["reason"]
    for case in answers["placed"]["cases"]:
        assert case["metrics"]["lost_share"]["delta"] is None
    assert metrics["mean.delivered"]["delta"]["exact"] == "6/1"
    assert answers["most"]["metrics"]["scale"]["delta"] is None


@pytest.mark.parametrize("spelling", ["literal", "rule", "variable"])
def test_resolved_search_grid(tmp_path, spelling):
    def model(grid):
        d = _model()
        q = d["questions"]["most"]
        if spelling == "rule":
            del q["resolution"]
            d["rules"] = [{"questions": "most", "set": {"resolution": grid}}]
        elif spelling == "variable":
            q["resolution"] = "$step"
            d["vars"] = {"step": grid}
        else:
            q["resolution"] = grid
        return d

    _, _, answers = _compare(tmp_path, model(0.01), model(0.5))
    scale = answers["most"]["metrics"]["scale"]
    assert [scale[k]["exact"] for k in ("before", "after")] == ["5/4", "1/1"]
    assert scale["delta"] is None and "grid" in scale["reason"]


@pytest.mark.parametrize("spelling", ["literal", "rule", "variable"])
def test_effective_probabilities_even_when_the_network_text_is_unchanged(
    tmp_path, spelling
):
    def model(risk):
        d = _model()
        d["network"]["links"]["cd"]["capacity"] = 16
        d["failures"]["cut"]["weight_by"] = "attrs.risk"
        d["network"]["links"]["ab"]["attrs.risk"] = 1
        cd = d["network"]["links"]["cd"]
        if spelling == "rule":
            d["rules"] = [{"links": "cd", "set": {"attrs.risk": risk}}]
        elif spelling == "variable":
            d["vars"] = {"risk": risk}
            cd["attrs.risk"] = "$risk"
        else:
            cd["attrs.risk"] = risk
        return d

    _, _, answers = _compare(tmp_path, model(1), model(3))
    answer = answers["placed"]
    assert answer["metrics"]["BAC"]["delta"]["exact"] == "-3/32"
    assert all(
        c["metrics"]["delivered"]["delta"]["exact"] == "0/1" for c in answer["cases"]
    )
    assert "weights" in " ".join(answer["warnings"])


def test_numeric_spelling_and_order_are_not_edits(tmp_path):
    a = _model()
    a["demands"]["e"] = {"source": "b", "destination": "a", "rate": 3}
    b = deepcopy(a)
    b["network"]["links"]["ab"]["capacity"] = 10.0
    b["demands"]["d"]["rate"] = 16.0
    for target, key in (
        (b, "demands"),
        (b["network"], "nodes"),
        (b["network"], "links"),
    ):
        target[key] = dict(reversed(target[key].items()))
    group, pair, answers = _compare(tmp_path, a, b)
    assert not pair["equipment"] and not group["changes"]
    assert not answers["placed"]["warnings"]
    assert answers["most"]["metrics"]["scale"]["delta"]["exact"] == "0/1"


def test_sampled_weights_are_frequencies(tmp_path):
    a = _model()
    a["questions"]["placed"].update(iterations=100, seed=1)
    b = deepcopy(a)
    b["questions"]["placed"]["iterations"] = 400
    _, _, answers = _compare(tmp_path, a, b)
    cases = answers["placed"]["cases"]
    for side in ("before", "after"):
        assert sum(Fraction(c["metrics"]["weight"][side]["exact"]) for c in cases) == 1
    for c in cases:
        weight = c["metrics"]["weight"]
        assert weight["before"]["unit"] == "share of draws"
        assert abs(Fraction(weight["delta"]["exact"])) <= 1


def test_bound_does_not_change_delivery_and_law_rename_is_visible(tmp_path):
    a = _model()
    b = deepcopy(a)
    b["questions"]["placed"].update(max_loss=0.1, failures="other")
    b["failures"] = {"other": b["failures"]["cut"]}
    _, pair, answers = _compare(tmp_path, a, b)
    assert len(pair["answers"]) == 2
    assert answers["placed"]["metrics"]["healthy.delivered"]["delta"]["exact"] == "0/1"
    assert "renamed" in " ".join(answers["placed"]["warnings"])


def test_traffic_quantum_explained(tmp_path):
    a = _model()
    b = deepcopy(a)
    b["units"]["resolution"] = 8
    _, _, answers = _compare(tmp_path, a, b)
    assert all("quantum" in " ".join(v["warnings"]) for v in answers.values())


def test_no_solve_in_a_read_only_directory(tmp_path, monkeypatch, capsys):
    source = tmp_path / "test.json"
    source.write_text(json.dumps(_model()))
    folder = tmp_path / "read-only"
    folder.mkdir(mode=0o500)
    try:
        if os.access(folder, os.W_OK):
            pytest.skip("This user can write even in a read-only directory")
        monkeypatch.setattr(
            "netlab.jobs.run_jobs", lambda *a, **kw: pytest.fail("solving")
        )
        with pytest.raises(SystemExit) as exc:
            main(["run", str(source), "--output-dir", str(folder)])
        assert exc.value.code == 2
        assert str(folder) in capsys.readouterr().err
    finally:
        folder.chmod(0o700)


def test_unpriced_refusal_is_not_a_package_change(tmp_path):
    a = _model()
    b = deepcopy(a)
    b["network"]["links"]["ab"]["capacity"] = -1
    source = tmp_path / "test.json"
    source.write_text(json.dumps(a))
    main(["run", str(source), "--output-dir", str(tmp_path / "a")])
    source.write_text(json.dumps(b))
    with pytest.raises(SystemExit) as exc:
        main(["run", str(source), "--output-dir", str(tmp_path / "b")])
    assert exc.value.code == 1
    group = diff(tmp_path / "a", tmp_path / "b")["groups"][0]
    assert all(edit["path"][0] != "packages" for edit in group["changes"])
    assert "builds changed" not in " ".join(group["pairs"][0]["warnings"])


def test_largest_case_changes_are_shown_first(tmp_path, capsys):
    a = _model()
    a["failures"]["cut"] = {"links": "**", "any": 1}
    links = a["network"]["links"]
    for i in range(5):
        links[f"z{i}"] = {"ends": ["a", "b"], "capacity": 10}
    b = deepcopy(a)
    b["network"]["links"]["z4"]["capacity"] = 20
    b["demands"]["d"]["rate"] = 84
    _, _, answers = _compare(tmp_path, a, b)
    capsys.readouterr()
    main(["diff", str(tmp_path / "a"), str(tmp_path / "b")])
    text = capsys.readouterr().out
    assert len(answers["placed"]["cases"]) == 7
    assert text.count("    case ") == 3
    assert (
        text.index("worst.lost ") < text.index("    case ") < text.index("Details for")
    )
    assert '"z4"' in next(
        line for line in text.splitlines() if line.startswith("    case ")
    )
    # Each surviving link takes 14. With z4 down, six links lose 4 each.
    # With any other link down, five links lose 4 each and z4 loses nothing.
    assert answers["placed"]["metrics"]["mean.lost"]["delta"]["exact"] == "144/7"
    assert answers["placed"]["metrics"]["worst.lost"]["delta"]["exact"] == "24/1"
    assert "4 more" in text and "--json" in text
    assert "mean.lost" in text and "worst.lost" in text
    assert "demand_matrix=" not in text and "failure_law=" not in text


def test_split_demand_uses_saved_scale_and_flows(tmp_path):
    a = _model()
    a["network"]["nodes"]["c"] = {}
    a["network"]["links"]["ac"] = {"ends": ["a", "c"], "capacity": 10}
    a["demands"]["d"].update(destination=["b", "c"], mode="pairwise", rate=20)
    a["questions"]["most"]["resolution"] = 0.1
    a["questions"]["placed"]["scale"] = "most"
    b = deepcopy(a)
    b["network"]["links"]["ac"]["capacity"] = 20
    _, _, answers = _compare(tmp_path, a, b)
    answer = answers["placed"]
    assert answer["metrics"]["healthy.delivered"]["delta"]["exact"] == "20/1"
    assert answer["metrics"]["BAC"]["delta"] is None
    assert answer["before"]["demand_matrix"]["total"]["exact"] == "20/1"
    assert answer["after"]["demand_matrix"]["total"]["exact"] == "40/1"


def test_recipe_without_plan_explains_unavailable_source(tmp_path):
    a = _model()
    a["recipe"] = [{"add": {key: a.pop(key) for key in ["demands", "questions"]}}]
    b = deepcopy(a)
    b["network"]["links"]["cd"]["metric"] = 5
    _, pair, answers = _compare(tmp_path, a, b)
    assert answers["placed"]["metrics"]["healthy.delivered"]["delta"]["exact"] == "-6/1"
    assert "Initial model" in " ".join(pair["warnings"])
    assert "no source edit" in " ".join(pair["warnings"])


def test_timed_case_weights_change_too(tmp_path):
    a = _model()
    pytest.importorskip("netlab_sim")
    a["units"]["time"] = "s"
    a["domains"]["net"]["spf_delay"] = 1
    for node in a["network"]["nodes"].values():
        node.update(
            detection_time=1, fib_update_time=0, local_repair=False, switchover=False
        )
    a["questions"]["timed"] = {
        "type": "loss_over_time",
        "demands": "d",
        "failures": "cut",
        "horizon": 10,
    }
    a["failures"]["cut"]["weight_by"] = "capacity"
    b = deepcopy(a)
    b["network"]["links"]["cd"]["capacity"] = 30
    _, _, answers = _compare(tmp_path, a, b)
    assert "weights" in " ".join(answers["timed"]["warnings"])


def test_different_eligible_links_on_the_same_network(tmp_path):
    a = _model()
    a["network"]["links"]["cd"]["capacity"] = 16
    a["failures"]["cut"]["links"] = "ab"
    b = deepcopy(a)
    b["failures"]["cut"]["links"] = "cd"
    _, _, answers = _compare(tmp_path, a, b)
    bac = answers["placed"]["metrics"]["BAC"]
    assert [bac[s]["exact"] for s in ("before", "after")] == ["1/1", "5/8"]
    assert bac["delta"] is None and "failure" in bac["reason"]
