"""Equivalent ways of writing a change must have the same effect on a comparison."""

import json
import os
from copy import deepcopy
from fractions import Fraction

import pytest

from netlab import ModelJob, diff, run_jobs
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


def test_selection_on_shared_links_survives_inventory_changes(tmp_path):
    a = _model()
    a["network"]["links"]["cd"]["capacity"] = 14
    b = deepcopy(a)
    b["network"]["nodes"]["c"] = {}
    b["failures"]["cut"]["links"] = "ab"
    _, _, answers = _compare(tmp_path, a, b)
    lost = answers["placed"]["metrics"]["worst.lost"]
    assert [lost[s]["exact"] for s in ("before", "after")] == ["6/1", "2/1"]
    assert lost["delta"] is None and "failure" in lost["reason"]


@pytest.mark.parametrize("change", ["end", "second", "target"])
def test_changed_outages_do_not_create_time_deltas(tmp_path, change):
    pytest.importorskip("netlab_sim")
    a = _model()
    a["units"]["time"] = "s"
    a["domains"]["net"]["spf_delay"] = 0
    for node in a["network"]["nodes"].values():
        node.update(
            detection_time=0, fib_update_time=0, local_repair=False, switchover=False
        )
    a["failures"]["cut"] = {"links": "ab"}
    a["questions"] = {
        "timed": {
            "type": "loss_over_time",
            "demands": "d",
            "horizon": 10,
            "outages": [{"failures": "cut", "start": 1, "end": 3}],
        }
    }
    b = deepcopy(a)
    outages = b["questions"]["timed"]["outages"]
    if change == "end":
        outages[0]["end"] = 7
    elif change == "second":
        b["failures"]["cut2"] = {"links": "cd"}
        outages.append({"failures": "cut2", "start": 4, "end": 6})
    else:
        b["failures"]["cut"]["links"] = "cd"
    _, _, answers = _compare(tmp_path, a, b)
    loss = answers["timed"]["metrics"]["mean.loss"]
    assert loss["before"]["exact"] == "12/1"
    assert (
        loss["after"]["exact"]
        == {"end": "36/1", "second": "24/1", "target": "12/1"}[change]
    )
    assert loss["delta"] is None and "outage" in loss["reason"]


@pytest.mark.parametrize("bound", [True, False])
def test_priority_swap_names_the_losing_demand(tmp_path, bound):
    from netlab._diff_text import diff_text

    a = _model()
    a["domains"]["net"]["forwarding"] = {
        "routing": "centralized_te",
        "admission": "controlled",
    }
    a["demands"]["d"].update(rate=10, priority=0)
    a["demands"]["e"] = dict(a["demands"]["d"], rate=6, priority=1)
    if bound:
        a["questions"]["placed"]["max_loss"] = [{"demands": "d", "limit": 0}]
    b = deepcopy(a)
    b["demands"]["d"]["priority"], b["demands"]["e"]["priority"] = 1, 0
    group, _, answers = _compare(tmp_path, a, b)
    answer = answers["placed"]
    for key in ("mean.lost", "worst.lost", "BAC", "BW@90"):
        assert answer["metrics"][key]["delta"]["exact"] == "0/1"
    assert answers["most"]["metrics"]["scale"]["delta"]["exact"] == "0/1"
    text = diff_text(dict(groups=[group], added=[], removed=[])).split("Cases for")[0]
    if bound:
        assert "verdict held → violated" in text
    assert "demand d" in text and "demand e" in text
    for item in (answer, *answer["cases"]):
        loss = item["lost_by_demand"]
        assert loss["d"]["delta"]["exact"] == "6/1"
        assert loss["e"]["delta"]["exact"] == "-6/1"


def test_offer_change_precedes_loss_summary(tmp_path):
    from netlab._diff_text import diff_text

    a = _model()
    b = deepcopy(a)
    b["demands"]["d"]["rate"] = 19
    group, _, _ = _compare(tmp_path, a, b)
    text = diff_text(dict(groups=[group], added=[], removed=[]))
    assert text.index("healthy.offered  16 Gb/s → 19 Gb/s") < text.index("mean.lost")


@pytest.mark.parametrize("section", ["vars", "network"])
def test_unrelated_edit_cannot_mask_an_unexplained_change(
    tmp_path, monkeypatch, section
):
    from netlab import _diff

    pair = _diff._pair

    def obscure_edit(before, after):
        after["document"] = deepcopy(before["document"])
        if section == "vars":
            after["document"]["vars"] = {"note": 1}
        else:
            after["document"]["network"]["nodes"]["a"]["attrs.note"] = 1
        return pair(before, after)

    monkeypatch.setattr(_diff, "_pair", obscure_edit)
    a = _model()
    b = deepcopy(a)
    b["network"]["links"]["cd"]["capacity"] = 14
    group, result, _ = _compare(tmp_path, a, b)
    assert any(e["path"][0] == section for e in group["changes"])
    assert "no source edit" in " ".join(result["warnings"])


def test_numeric_spelling_does_not_make_another_edit_unexplained(tmp_path):
    a = _model()
    b = deepcopy(a)
    b["network"]["links"]["cd"]["capacity"] = 10.0
    b["demands"]["d"]["rate"] = 12
    _, pair, _ = _compare(tmp_path, a, b)
    assert "no source edit" not in " ".join(pair["warnings"])


def _timed_model():
    pytest.importorskip("netlab_sim")
    a = _model()
    a["units"]["time"] = "s"
    a["domains"]["net"]["spf_delay"] = 0
    for node in a["network"]["nodes"].values():
        node.update(
            detection_time=0, fib_update_time=0, local_repair=False, switchover=False
        )
    a["failures"]["one"] = {"links": "ab"}
    a["questions"] = {
        "timed": {"type": "loss_over_time", "demands": "d", "horizon": 10}
    }
    return a


def _processes():
    a = _timed_model()
    for link in a["network"]["links"].values():
        link.update(time_to_failure={"mean": 5}, time_to_repair={"mean": 2})
    a["questions"]["timed"].update(
        random_failures={"links": "**"}, iterations=5, seed=2
    )
    return a


@pytest.mark.parametrize("with_other_sources", [False, True])
def test_random_selection_on_shared_links(tmp_path, with_other_sources):
    a = _processes()
    if with_other_sources:
        a["questions"]["timed"].update(
            failures="cut", outages=[dict(failures="one", start=1, end=3)]
        )
    b = deepcopy(a)
    b["questions"]["timed"]["random_failures"] = {"links": "ab"}
    b["network"]["nodes"]["c"] = dict(
        detection_time=0, fib_update_time=0, local_repair=False, switchover=False
    )
    _, _, answers = _compare(tmp_path, a, b)
    timed = answers["timed"]
    assert "random" in (timed["reason"] or "")
    assert all(v["delta"] is None for v in timed["metrics"].values())


@pytest.mark.parametrize("change", ["selection", "time_to_failure", "time_to_repair"])
def test_idle_process_uses_resolved_selection_and_clocks(tmp_path, change):
    a = _processes()
    for link in a["network"]["links"].values():
        link["time_to_failure"] = {"mean": 50, "distribution": "constant"}
        link["attrs.fault"] = True
    a["questions"]["timed"]["random_failures"]["match"] = {"attrs.fault": True}
    b = deepcopy(a)
    ab = b["network"]["links"]["ab"]
    if change == "selection":
        ab["attrs.fault"] = False
    else:
        ab[change]["mean"] = 60
    _, _, answers = _compare(tmp_path, a, b)
    timed = answers["timed"]
    loss = timed["metrics"]["mean.loss"]
    assert loss["before"]["exact"] == loss["after"]["exact"] == "0/1"
    if change == "selection":
        assert loss["delta"] is None and "random" in loss["reason"]
    else:
        assert loss["delta"]["exact"] == "0/1"
        assert any(change in w and "weights" in w for w in timed["warnings"])


def test_random_process_on_new_equipment_is_comparable(tmp_path):
    a = _processes()
    b = deepcopy(a)
    links = b["network"]["links"]
    links["extra"] = deepcopy(links["ab"])
    links["cd"]["time_to_failure"]["distribution"] = "exponential"
    _, _, answers = _compare(tmp_path, a, b)
    timed = answers["timed"]
    assert timed["metrics"]["mean.loss"]["delta"] is not None
    assert any("Eligible" in w for w in timed["warnings"])
    assert not any("time_to_failure" in w for w in timed["warnings"])


def test_whole_trunk_outage_keeps_the_same_schedule_on_shared_links(tmp_path):
    a = _timed_model()
    a["network"]["links"]["cd"].update(count=2, capacity=4)
    a["failures"]["all"] = {"links": "cd", "any": "all"}
    a["questions"]["timed"]["outages"] = [dict(failures="all", start=1, end=3)]
    b = deepcopy(a)
    b["network"]["links"]["cd"]["count"] = 3
    _, _, answers = _compare(tmp_path, a, b)
    timed = answers["timed"]
    assert timed["metrics"]["mean.loss"]["delta"] is not None
    assert any("Eligible" in w for w in timed["warnings"])


@pytest.mark.parametrize("source", ["set", "policy", "initial", "domain"])
def test_initial_failure_sources_use_the_shared_inventory(tmp_path, source):
    a = _timed_model() if source == "initial" else _model()
    if source == "domain":
        for name in ("ab", "cd"):
            a["domains"]["group_" + name] = {"links": name, "failure": {}}
        a["failures"]["cut"] = {"domains": "**", "any": 1}
    if source == "policy":
        a["failures"]["mix"] = {
            "modes": [{"weight": 1, "failures": ["cut"]}, {"weight": 1, "failures": []}]
        }
        a["questions"]["placed"]["failures"] = "mix"
    if source == "initial":
        a["questions"]["timed"]["failures"] = "cut"
    b = deepcopy(a)
    b["failures"]["cut"] = (
        {"domains": "group_ab", "any": 1}
        if source == "domain"
        else {"links": "ab", "any": 1}
    )
    b["network"]["links"]["extra"] = deepcopy(b["network"]["links"]["ab"])
    _, _, answers = _compare(tmp_path, a, b)
    answer = answers["timed" if source == "initial" else "placed"]
    assert "failure" in (answer["reason"] or "")
    assert all(v["delta"] is None for v in answer["metrics"].values())


def _uncertain(capacity=100, sigma=0.5):
    """One link whose demand is drawn, and which one draw in four cuts."""
    return {
        "network": {
            "nodes": {"A": {}, "B": {}},
            "links": {"main": {"ends": ["A", "B"], "capacity": capacity}},
        },
        "domains": {
            "net": {"nodes": "**", "forwarding": {"routing": "shortest_paths"}}
        },
        "demands": {
            "tm": {
                "source": "A",
                "destination": "B",
                "rate": 90,
                "scale": {"mean": 1, "distribution": "lognormal", "sigma": sigma},
            }
        },
        "failures": {
            "cut": {
                "modes": [
                    {"weight": 3, "failures": []},
                    {"weight": 1, "failures": [{"links": "**", "any": 1}]},
                ]
            }
        },
        "questions": {
            "asked": {
                "type": "placement",
                "demands": "**",
                "failures": "cut",
                "iterations": 40,
                "seed": 3,
            }
        },
    }


def test_drawn_demand_is_compared_draw_by_draw(tmp_path):
    def answer(name, **changes):
        folder = tmp_path / name
        folder.mkdir()
        job = ModelJob("row", _uncertain(**changes), folder / "row.run.json", workers=1)
        assert run_jobs([job])["row"].status == "completed"
        return folder

    base, wider, wilder = (
        answer("base"),
        answer("wider", capacity=120),
        answer("wilder", sigma=0.6),
    )
    (pair,) = diff(base, wider)["groups"][0]["pairs"]
    (same,) = pair["answers"]
    # Several draws fail alike, and each keeps its own demand and number.
    assert [case["draw"] for case in same["cases"]] == list(range(1, 41))
    assert {str(case["causes"]) for case in same["cases"]} != {"[]"}
    for case in same["cases"]:
        offered = Fraction(case["metrics"]["offered"]["before"]["exact"])
        assert case["metrics"]["offered"]["delta"]["exact"] == "0/1"
        room = [0, 0] if case["causes"] else [100, 120]
        lost = [max(Fraction(0), offered - amount) for amount in room]
        assert Fraction(case["metrics"]["lost"]["delta"]["exact"]) == lost[1] - lost[0]
    assert same["metrics"]["loss_probability"]["delta"] is not None

    (pair,) = diff(base, wilder)["groups"][0]["pairs"]
    (other,) = pair["answers"]
    reason = "different demand in 40 of 40 draws"
    for name, item in other["metrics"].items():
        if name.startswith("healthy."):
            assert item["reason"] is None, name
        else:
            assert (item["delta"], item["reason"]) == (None, reason), name
    assert other["lost_by_demand"]["tm"]["reason"] == reason
    assert all(
        item["reason"] == reason
        for case in other["cases"]
        for item in case["metrics"].values()
    )
