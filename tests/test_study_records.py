"""A study keeps failed publications attached to their planned coordinates."""

import shutil
from pathlib import Path

import pytest

from netlab import (
    ModelJob,
    compare,
    read_plan,
    read_study,
    readings,
    run_jobs,
    write_plan,
)

_MODEL = {
    "network": {
        "nodes": {"A": {}, "B": {}},
        "links": {"ab": {"ends": ["A", "B"], "capacity": 10}},
    },
    "domains": {"net": {"nodes": "**", "forwarding": {"routing": "shortest_paths"}}},
    "demands": {"d": {"source": "A", "destination": "B", "rate": 12}},
    "questions": {"q": {"type": "placement", "demands": "d"}},
}
_REPORT = {
    "metrics": ["delivered"],
    "placement": "q",
    "axis": "choice",
    "baseline": "a",
}


@pytest.fixture
def study(tmp_path):
    folder = tmp_path / "study"
    folder.mkdir()
    rows = [
        ModelJob(
            name,
            _MODEL,
            folder / f"{name}.run.json",
            coordinates={"choice": name[0], "seed": int(name[1])},
            workers=1,
            **readings(_REPORT),
        )
        for name in ("a1", "b1", "a2", "b2", "a3", "b3")
    ]
    batch = run_jobs(rows, report=_REPORT)
    plan_path = folder / "plan.json"
    digest = write_plan(plan_path, batch.study)
    return plan_path, digest


def test_study_keeps_missing_foreign_damaged_and_version_distinct(study):
    plan_path, digest = study
    folder = plan_path.parent
    moved = folder.parent / "copied"
    shutil.copytree(folder, moved)
    (moved / "b1.run.json").unlink()
    shutil.copyfile(moved / "a1.run.json", moved / "a2.run.json")
    (moved / "b2.run.json").write_text('{"schema":"netlab-run/10",')
    (moved / "a3.run.json").write_text('{"schema":"other-record/1"}')
    for source in (moved, moved / "plan.json"):
        observed = read_study(source)
        assert [
            (row.row, row.status, row.issue and row.issue["rule"])
            for row in observed.rows
        ] == [
            ("a1", "ready", None),
            ("b1", "missing", "record-missing"),
            ("a2", "refused", "record-foreign"),
            ("b2", "refused", "record-damaged"),
            ("a3", "refused", "not-a-record"),
            ("b3", "ready", None),
        ]
        assert observed.rows[2].coordinates == {"choice": "a", "seed": 2}
        assert all(row.reason for row in observed.rows[1:5])
        assert observed.rows[0].revision == observed.plan.receipts["a1"]
    imported = read_plan(plan_path, expected_sha256=digest)
    assert all(row.status == "missing" for row in read_study(imported).rows)
    assert all(
        row.status == "ready"
        for row in read_study(imported, records=sorted(folder.glob("*.run.json"))).rows
    )
    for selection in ({}, [], ()):
        assert all(
            row.status == "missing"
            for row in read_study(plan_path, records=selection).rows
        )


def test_study_accepts_renames_and_keeps_unassigned_and_duplicate_files(study):
    plan_path, _ = study
    folder = plan_path.parent
    moved = folder / "renamed.run.json"
    (folder / "a1.run.json").rename(moved)
    for source in (folder, plan_path):
        discovered = read_study(source)
        assert all(row.status == "ready" for row in discovered.rows)
        assert discovered.rows[0].path == moved
        assert discovered.unassigned == ()
    bad = folder / "damaged.run.json"
    bad.write_text('{"schema":"netlab-run/10",')
    found = read_study(plan_path, records=[moved, bad])
    assert found.rows[0].path == moved
    assert found.rows[0].status == "ready"
    assert found.rows[1].status == "missing"
    assert found.unassigned[0].issue["rule"] == "record-damaged"
    claimed = read_study(plan_path, records={"b1": bad})
    assert claimed.rows[1].issue["rule"] == "record-damaged"
    copied = folder / "duplicate.run.json"
    shutil.copyfile(moved, copied)
    for source in ([copied, moved, bad], [str(copied), str(moved), str(bad)]):
        found = read_study(source)
        assert [row.issue["rule"] for row in found.rows] == [
            "record-ambiguous",
            "record-ambiguous",
            "record-damaged",
        ]
    absent = read_study([Path(folder / "missing.run.json")]).rows[0]
    assert absent.status == "missing"


def test_a_folder_without_a_plan_lists_run_10_after_run_2(tmp_path):
    for name in ("s-10", "s-2", "s-1"):
        (tmp_path / f"{name}.run.json").write_text("{")
    found = read_study(tmp_path)
    assert [row.path.name for row in found.rows] == [
        "s-1.run.json",
        "s-2.run.json",
        "s-10.run.json",
    ]


def test_compare_study_excludes_only_unavailable_pairs(study):
    plan_path, digest = study
    folder = plan_path.parent
    paths = sorted(folder.glob("*.run.json"))
    plan = read_plan(plan_path, expected_sha256=digest)
    full = compare(plan, paths)
    assert compare(read_study(plan, records=paths)) == full
    assert compare(read_study(paths), report=_REPORT)["rows"] == full["rows"]
    (folder / "b1.run.json").unlink()
    (folder / "b2.run.json").write_text('{"schema":"netlab-run/10",')

    opened = read_study(plan_path)
    result = compare(opened, processes=2)
    assert result["rows"]["b1"]["delivered"]["reason"] == opened.rows[1].reason
    assert result["rows"]["b2"]["delivered"]["reason"] == opened.rows[3].reason
    baseline, other = result["metrics"][0]["variants"]
    assert [row["included"] for row in baseline["points"]] == [False, False, True]
    assert [row["included"] for row in other["points"]] == [False, False, True]
    assert other["effect"]["pairs"] == {"usable": 1, "planned": 3}
    assert other["effect"]["post_hoc"] is True
    assert other["effect"]["ci_low"] is None

    replacement = folder.parent / "replacement.run.json"
    changed = {
        **_MODEL,
        "demands": {"d": {"source": "A", "destination": "B", "rate": 3}},
    }
    run_jobs(
        [ModelJob("b3", changed, replacement, coordinates={"choice": "b", "seed": 3})]
    )
    shutil.copyfile(replacement, folder / "b3.run.json")
    with pytest.raises(ValueError, match="the publication changed"):
        compare(opened)

    with pytest.raises(ValueError):
        compare(
            plan,
            [path for path in paths if path.name not in ("b1.run.json", "b2.run.json")],
        )


def test_compare_study_rechecks_the_row_at_each_path(study):
    plan_path, digest = study
    folder = plan_path.parent
    paths = {
        path.name.removesuffix(".run.json"): path
        for path in sorted(folder.glob("*.run.json"))
    }
    pinned = read_plan(plan_path, expected_sha256=digest)
    inventories = [
        read_study(plan_path, records=paths),
        read_study(pinned, records=paths),
        read_study(list(paths.values())),
    ]
    first, second = paths["a2"], paths["b2"]
    first_bytes, second_bytes = first.read_bytes(), second.read_bytes()
    first.write_bytes(second_bytes)
    second.write_bytes(first_bytes)
    for inventory in inventories:
        report = _REPORT if inventory.plan is None else None
        with pytest.raises(
            ValueError, match=r"a2\.run\.json: expected row 'a2', found 'b2'"
        ):
            compare(inventory, report=report, processes=2)
