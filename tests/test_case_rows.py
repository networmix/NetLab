"""Pages of cases ordered by loss, with the text of the command line."""

from fractions import Fraction
from pathlib import Path

import pytest

from netlab import ModelJob, read_run, run_jobs
from netlab.cli import main
from netlab.views import RunExplorer, summary_view

MODELS = Path(__file__).parent / "data/models"

# The link address holds its ends in escaped form, as a generated model writes it.
ESCAPED = """\
network:
  nodes: {a: {nodes: {r: {}}}, b: {nodes: {r: {}}}}
  links:
    'link:a%2Fr:b%2Fr':
      ends: [a/r, b/r]
      links: {w1: {ends: [/a/r, /b/r], capacity: 1}}
    'link:a%2Fr:c%2Fr': {ends: [a/r, b/r], capacity: 1}
    plain: {ends: [a/r, b/r], capacity: 1}
    'spine%':
      ends: [a/r, b/r]
      links: {uplink-1: {ends: [/a/r, /b/r], capacity: 1}}
domains:
  net: {nodes: '**', forwarding: {routing: shortest_paths}}
demands:
  d: {source: a/r, destination: b/r, rate: 2}
failures:
  one: {links: '**', any: 1}
questions:
  q: {type: placement, demands: d, failures: one}
"""


def _explorer(tmp_path, source, *names):
    path = tmp_path / "record.run.json"
    run_jobs((ModelJob("record", source, path, names=names, workers=1),))
    return RunExplorer(read_run(path)), path


def _lost(row):
    return Fraction(row["delivery"]["lost"]["exact"])


def test_rows_start_with_the_worst_case_of_the_summary(tmp_path, capsys):
    names = ("under_cut", "exact_links", "sampled_links", "margin_two", "flow_mesh")
    explorer, path = _explorer(tmp_path, MODELS / "failover.yaml", *names)
    summary = summary_view(read_run(path))
    for name in names[:3]:
        page = explorer.case_rows(name)
        assert (page["order"], page["orders"]) == ("loss", ["loss", "case"])
        (study,) = next(q for q in summary["questions"] if q["name"] == name)["studies"]
        first, *_ = page["items"]
        assert first["ref"] == study["worst"]["ref"]
        assert first["delivery"]["lost"] == study["worst"]["lost"]
        assert first["causes"] == study["worst"]["causes"]
        weighted = [row for row in page["items"] if not row["size"].startswith("0 ")]
        assert [_lost(row) for row in weighted] == sorted(
            map(_lost, weighted), reverse=True
        )
        assert sorted(row["ref"]["offset"] for row in page["items"]) == list(
            range(page["total"])
        )
    for name in names:
        for row in explorer.case_rows(name, order="case")["items"]:
            offset = str(row["ref"]["offset"])
            main(["inspect", str(path), "--question", name, "--case", offset])
            title, answer, *_ = capsys.readouterr().out.splitlines()
            assert title.endswith(row["size"])
            if name != "flow_mesh":
                assert answer.strip() == row["text"]
    # A scale or a flow has no loss to order by.
    for name in names[3:]:
        page = explorer.case_rows(name)
        assert (page["order"], page["orders"]) == ("case", ["case"])
        assert all(row["delivery"] is None for row in page["items"])
        with pytest.raises(ValueError, match="have the orders case"):
            explorer.case_rows(name, order="loss")
    assert explorer.case_rows("flow_mesh")["items"][0]["text"].startswith(
        "least of 4 pairs: "
    )
    assert {row["study"] for row in explorer.case_rows("margin_two")["items"]} == {
        "under cut",
        "under one-link",
    }


def test_the_order_is_taken_before_the_pages(tmp_path):
    explorer, _ = _explorer(tmp_path, MODELS / "failover.yaml", "exact_links")
    whole = explorer.case_rows("exact_links")
    pages = [
        explorer.case_rows("exact_links", offset=offset, limit=3)
        for offset in range(0, whole["total"], 3)
    ]
    assert [row for page in pages for row in page["items"]] == whole["items"]
    for position, row in enumerate(whole["items"]):
        page = explorer.case_rows(
            "exact_links", case_index=row["ref"]["offset"], limit=3
        )
        assert page == pages[position // 3]
    for options, message in (
        ({"order": "size"}, "orders loss, case"),
        ({"case_index": whole["total"]}, "zero-based offset"),
        ({"case_index": True}, "zero-based offset"),
        ({"case_index": 1, "offset": 3}, "not both"),
        ({"offset": whole["total"]}, "zero-based offset"),
        ({"limit": 65}, "limit"),
    ):
        with pytest.raises(ValueError, match=message):
            explorer.case_rows("exact_links", **options)


def test_an_escaped_link_address_gives_way_to_the_ends(tmp_path):
    from netlab._screen_data import screen_summary

    source = tmp_path / "escaped.yaml"
    source.write_text(ESCAPED, encoding="utf-8")
    explorer, path = _explorer(tmp_path, source, "q")
    names = [row["names"] for row in explorer.case_rows("q", order="case")["items"]]
    assert names == [
        [],
        ["w1 · a/r ↔ b/r"],
        ["link:a%2Fr:c%2Fr"],
        ["plain"],
        ["spine%/uplink-1"],
    ]
    objects = explorer.objects("q", 0, kind="wire")["items"]
    labels = {row["ref"]["id"][0]: row["label"] for row in objects}
    assert labels["link:a%2Fr:b%2Fr/w1"] == "w1 · a/r ↔ b/r"
    assert labels["spine%/uplink-1"] == "spine%/uplink-1 (a/r ↔ b/r)"
    rows = explorer.record_links(query="w1 a/r ↔ b/r")["rows"]
    assert rows == [("link:a%2Fr:b%2Fr/w1", "a/r", "b/r", 1, 1, "w1 · a/r ↔ b/r")]
    inventory = screen_summary(read_run(path))["question_inventory"]["_selection_names"]
    assert inventory["links"]["link:a%2Fr:b%2Fr/w1 (a/r, b/r)"] == "w1 · a/r ↔ b/r"
    assert inventory["demands"]["d"] == "a/r → b/r"
