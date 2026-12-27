"""A screen request names its wrong field, in the command and in the workspace."""

import json

import pytest

from netlab import _screen_cache
from netlab.cli import main
from netlab.views import (
    RunExplorer,
    ScreenConflict,
    ScreenStudy,
    case_screen_view,
    check_screen_request,
    failure_population_view,
    prepare_case_screen,
    screen_summary,
    study_view,
    table_view,
)
from tests.test_screen_views import publish_study

REF = {"record_revision": "r", "question": "q", "study_index": 0, "case_index": 0}
RUN = {"record_revision": "r", "question": "q", "study_index": 0, "run_index": 0}


@pytest.fixture(autouse=True)
def cache_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(_screen_cache, "_cache_root", lambda: tmp_path / "cache")


def one(key, value):
    return {"selection": {}, key: value}


WRONG = [
    ("study", [], "The request: expected an object"),
    ("study", {}, "selection: missing required field"),
    ("table", {}, "selection: missing required field"),
    ("case", {}, "ref: missing required field"),
    ("study", one("pair", {"before": "a"}), "pair.after: missing required field"),
    ("study", {"selecton": {}}, "selecton: unknown field. Did you mean selection?"),
    ("table", one("colour", 1), "colour: unknown field. Known fields: selection,"),
    ("table", one("two words\u001b", 1), '"two words\\u001b": unknown field.'),
    ("study", {"selection": []}, "selection: expected an object"),
    (
        "study",
        {"selection": {"questoin": "q"}},
        "selection.questoin: unknown field. Did you mean question?",
    ),
    ("table", {"selection": {"question": 5}}, "selection.question: expected text"),
    ("table", {"selection": {"seeds": 1}}, "selection.seeds: expected a list"),
    (
        "study",
        {"selection": {"coordinates": {"cap": 8}}},
        "selection.coordinates.cap: expected a list",
    ),
    ("study", one("limit", True), "limit: expected a whole number"),
    (
        "study",
        one("limits", [{"metric": "loss", "op": "ge", "exact": 0.9}]),
        "limits[0].exact: expected text",
    ),
    ("study", one("focus", {}), "focus.variant_key: missing required field"),
    ("study", one("page", {"group": "g"}), "page.block: missing required field"),
    ("table", one("format", "xml"), "format: expected one of json, csv"),
    ("table", one("limit", "5"), "limit: expected a whole number"),
    ("table", one("filters", {}), "filters: expected a list"),
    ("table", one("filters", [{"op": "eq"}]), "filters[0].key: missing required"),
    (
        "table",
        one("filters", [{"any": [{"key": "loss", "operator": "eq"}]}]),
        "filters[0].any[0].operator: unknown field.",
    ),
    ("table", one("sort", ["loss"]), "sort[0]: expected an object"),
    ("table", one("group_by", "kind"), "group_by: expected a list"),
    ("table", one("load_ref", {}), "load_ref.record_revision: missing required"),
    ("case", {"ref": {**REF, "case_index": "1"}}, "ref.case_index: expected a whole"),
    ("case", {"ref": {**REF, "run_index": 0}}, "ref: give either case_index or"),
    ("case", {"ref": REF, "map": 1}, "map: expected true or false"),
    ("case", {"ref": REF, "opened": ["DC1"]}, "opened[0]: expected an object"),
    ("case", {"ref": REF, "load": True}, "load: unknown field. Did you mean loads?"),
]


@pytest.mark.parametrize(("screen", "request_", "message"), WRONG)
def test_the_command_names_the_wrong_field(tmp_path, capsys, screen, request_, message):
    path = tmp_path / "request.json"
    path.write_text(json.dumps(request_))
    # The request is refused before any record is opened.
    record = str(tmp_path / "absent.run.json")
    with pytest.raises(SystemExit) as stopped:
        main(["screens", screen, record, "--request", str(path)])
    assert stopped.value.code == 2
    assert f"{path}: {message}" in capsys.readouterr().err


@pytest.fixture(scope="module")
def published(tmp_path_factory):
    _, output, run = publish_study(tmp_path_factory.mktemp("study"))
    return output, run


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"study_index": 9}, "ref.study_index: placed has no study 9"),
        ({"case_index": 9}, "ref.case_index: the study has no case 9"),
        ({"case_index": None, "run_index": 0}, "ref.run_index: the study has no run 0"),
    ],
)
def test_a_reference_to_no_case_is_refused(
    published, tmp_path, capsys, change, message
):
    output, run = published
    ref = {
        "record_revision": run.content_sha256,
        "question": "placed",
        "study_index": 0,
        "case_index": 1,
    }
    ref = {k: v for k, v in {**ref, **change}.items() if v is not None}
    path = tmp_path / "request.json"
    path.write_text(json.dumps({"ref": ref}))
    with pytest.raises(SystemExit) as stopped:
        main(["screens", "case", str(output), "--request", str(path)])
    assert stopped.value.code == 2
    assert message in capsys.readouterr().err


def test_requests_that_an_answer_offers_pass(published):
    _, run = published
    study = ScreenStudy.from_runs([run], report={"bw_levels": [0.95]})
    answer = study_view(study, selection={})
    checked = []

    def offered(value):
        """Check each query of an answer and what the query answers in turn."""
        if isinstance(value, list):
            for item in value:
                offered(item)
        elif isinstance(value, dict):
            for key, item in value.items():
                if key == "table_query":
                    table_view(study, **check_screen_request("table", item))
                elif key in ("members_query", "composition_query"):
                    study_view(study, **check_screen_request("study", item))
                elif key == "case_query":
                    check_screen_request("case", item)
                    case_screen_view(study, load=lambda _: run, **item)
                else:
                    offered(item)
                    continue
                checked.append(key)

    offered(answer)
    assert set(checked) == {
        "table_query",
        "members_query",
        "composition_query",
        "case_query",
    }
    # The parts that an answer repeats can be sent back as they are.
    query = {key: answer[key] for key in ("snapshot", "selection", "limits")}
    query["focus"] = answer["participants"]["focus"]
    assert study_view(study, **check_screen_request("study", query))["limits"]
    table = table_view(
        study, selection={}, filters=[{"any": [{"key": "loss", "text": ">0"}]}]
    )
    query = {key: table[key] for key in ("selection", "filters", "sort", "group_by")}
    again = table_view(study, **check_screen_request("table", {**query, "pivot": None}))
    assert again["rows"] == table["rows"]
    (row,) = table["rows"]
    check_screen_request("case", {"ref": row["case_ref"], "demand": None, "page": None})
    check_screen_request("case", {"ref": {**RUN, "interval": 2}})


def test_screen_summary_can_cross_the_worker_boundary(published):
    _, run = published
    summary = json.loads(json.dumps(screen_summary(run)))
    study = ScreenStudy.from_summaries([summary])
    direct = ScreenStudy.from_runs([run])
    selection = {"question": "placed"}
    answer = study_view(study, selection=selection)
    assert answer == study_view(direct, selection=selection)
    row = answer["participants"]["rows"][0]
    table_query = row["table_query"]
    assert table_view(study, **table_query) == table_view(direct, **table_query)

    request = row["worst"]["case_query"]
    options = prepare_case_screen(
        summary,
        request,
        snapshot=study.snapshot,
        expected=study.expected,
        report=study.report,
    )
    case = RunExplorer(run).case_screen(json.loads(json.dumps(options)))
    assert {**case, "progress": study.progress} == case_screen_view(
        direct, load=lambda _: run, **request
    )

    population = failure_population_view(run, summary)
    for name in ("members_query", "composition_query"):
        page = row[name]
        narrow = ScreenStudy.from_summaries([summary], failure_group=row["key"])
        assert study_view(
            narrow, populations=lambda _: {summary["revision"]: population}, **page
        ) == study_view(direct, **page)


def test_a_case_is_prepared_only_for_its_own_snapshot_and_record(published):
    _, run = published
    summary = screen_summary(run)
    study = ScreenStudy.from_runs([run])
    answer = study_view(study, selection={"question": "placed"})
    request = answer["participants"]["rows"][0]["worst"]["case_query"]
    current = dict(snapshot=study.snapshot, expected=study.expected, report={})
    same = prepare_case_screen(summary, request, **current)
    assert same["snapshot"] == study.snapshot
    assert (
        prepare_case_screen(summary, {**request, "snapshot": None}, **current) == same
    )
    unnamed = {key: value for key, value in request.items() if key != "snapshot"}
    assert prepare_case_screen(summary, unnamed, **current) == same

    renamed = ScreenStudy.from_runs([run], report={"title": "Second"})
    assert renamed.snapshot != study.snapshot
    with pytest.raises(ScreenConflict, match="Study records changed"):
        prepare_case_screen(
            summary, request, **{**current, "snapshot": renamed.snapshot}
        )
    with pytest.raises(ScreenConflict, match="record changed"):
        prepare_case_screen({**summary, "revision": "other"}, request, **current)
