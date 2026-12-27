"""The status of a checked record does not depend on a drawable network."""

from dataclasses import replace

import pytest

from netlab import ModelJob, read_run, run_jobs
from netlab.views import RunExplorer, screen_summary


@pytest.mark.parametrize("status", ["refused", "timeout", "completed"])
def test_record_status_survives_without_cases(tmp_path, status):
    source = tmp_path / "model.yaml"
    capacity = -1 if status == "refused" else 10
    source.write_text(
        f"network:\n  nodes: {{A: {{}}, B: {{}}}}\n  links:\n"
        f"    ab: {{ends: [A, B], capacity: {capacity}}}\n"
    )
    path = tmp_path / "model.run.json"
    timeout = 0.00001 if status == "timeout" else None
    run_jobs((ModelJob("row", source, path, workers=1, timeout=timeout),))
    run = read_run(path)
    assert run.status == status
    explorer = RunExplorer(run)
    view = explorer.failures(question="unavailable")
    assert view["list"] is None and view["questions"] == []
    notice = view["notice"]
    assert notice == explorer.record_status()["notice"] == screen_summary(run)["notice"]
    assert notice["status"] == status
    assert notice["empty"]
    assert notice["no_questions"] == (status == "completed")
    if status == "refused":
        assert (
            notice["issues"][0]["message"]
            == "link 'ab' capacity must be a nonnegative number"
        )
        assert notice["issues"][0]["places"][0]["line"] == 4
    elif status == "timeout":
        assert notice["issues"][0]["message"] == "Row exceeded its 1e-05 s limit"
    else:
        assert notice["issues"] == []
        assert notice["source"] == str(source)


def test_record_with_model_questions_but_no_outcomes_has_no_notice(tmp_path):
    source = tmp_path / "model.yaml"
    source.write_text(
        "network:\n  nodes: {a: {}, b: {}}\n  links:\n"
        "    ab: {ends: [a, b], capacity: 10}\n"
        "domains:\n  all: {nodes: '**', forwarding: {routing: shortest_paths}}\n"
        "demands:\n  load: {source: a, destination: b, rate: 1}\n"
        "questions:\n  placed: {type: placement, demands: load}\n"
    )
    path = tmp_path / "model.run.json"
    run_jobs((ModelJob("row", source, path, workers=1),))
    run = read_run(path)
    assert run.status == "completed" and run["placed"].status == "answered"
    without_outcomes = replace(run, _outcomes={})
    assert RunExplorer(without_outcomes).failures()["notice"] is None
    assert screen_summary(without_outcomes)["notice"] is None


@pytest.fixture
def refused_time_question(tmp_path):
    source = tmp_path / "model.yaml"
    source.write_text(
        "units: {rate: Gb/s, time: s}\n"
        "network:\n  nodes: {a: {}, b: {}}\n  links:\n"
        "    ab: {ends: [a, b], capacity: 10, delay: 0}\n"
        "domains:\n  all: {nodes: '**', forwarding: {routing: shortest_paths}}\n"
        "demands:\n  load: {source: a, destination: b, rate: 1}\n"
        "questions:\n"
        "  placed: {type: placement, demands: load}\n"
        "  moving: {type: loss_over_time, demands: load, failures: loss, horizon: 20}\n"
        "failures:\n  loss: {links: ab}\n"
    )
    path = tmp_path / "model.run.json"
    run_jobs((ModelJob("row", source, path, workers=1),))
    run = read_run(path)
    assert run.status == "completed" and run["placed"].status == "answered"
    assert run["moving"].status == "refused"
    return run


def test_run_screen_reports_the_reason_for_a_selected_question(refused_time_question):
    view = RunExplorer(refused_time_question).time_screen(question="moving")
    assert view["question_notice"]["name"] == "moving"
    assert view["question_notice"]["status"] == "refused"
    assert any(
        "Write detection_time on 'a'" in reason
        for reason in view["question_notice"]["messages"]
    )


def test_run_screen_opens_the_refusal_when_no_timed_question_was_answered(
    refused_time_question,
):
    explorer = RunExplorer(refused_time_question)
    assert explorer.time_screen() == explorer.time_screen(question="moving")
    assert explorer.time_screen()["question_notice"]["status"] == "refused"
    assert "question_notice" not in explorer.time_screen(question="placed")
