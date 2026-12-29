"""Verify the publication inventory of a study."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

from ._order import by_number
from .plan import StudyPlan, read_plan
from .results import Issue
from .run_record import RecordError, read_run

if TYPE_CHECKING:
    from .jobs import Coordinate


_Path = str | Path
_Records = Sequence[_Path] | Mapping[str, _Path]


@dataclass(frozen=True, slots=True)
class StudyRecord:
    """A row and the outcome of checking its publication.

    `revision` is the content digest of a checked record. Refusals include a
    structured `issue`, with `reason` as its display text.
    """

    row: str | None
    coordinates: Mapping[str, Coordinate]
    path: Path | None
    status: Literal["ready", "missing", "refused"]
    revision: str | None = None
    run_status: str | None = None
    issue: Issue | None = None

    @property
    def reason(self) -> str | None:
        return (
            None
            if self.issue is None
            else self.issue.get("message", self.issue["rule"])
        )


@dataclass(frozen=True, slots=True)
class StudyRecords:
    """Checked rows in plan order, or in file order if there is no plan.

    `unassigned` contains supplied publications that could not be tied to a
    planned row. Open a ready row's path with `read_run` and compare the
    returned run's digest to `revision` if opening it again.
    """

    rows: tuple[StudyRecord, ...]
    plan: StudyPlan | None = None
    unassigned: tuple[StudyRecord, ...] = ()


def _in_order(paths: Collection[Path]) -> list[Path]:
    return sorted(paths, key=lambda path: by_number(str(path)))


def _read(path: Path, *, sibling: bool) -> StudyRecord:
    row = StudyRecord(None, MappingProxyType({}), path, "ready")
    try:
        if sibling and path.is_symlink():
            return _refuse(
                row,
                "record-unreadable",
                f"{path}: inferred publications must be files, not symbolic links",
            )
        record = read_run(path)
    except FileNotFoundError:
        return _missing(row)
    except RecordError as error:
        return replace(row, status="refused", issue=error.issue)
    except RecursionError as error:
        return _refuse(row, "record-damaged", f"{path}: {error}")
    except OSError as error:
        return _refuse(row, "record-unreadable", str(error))
    row = replace(
        row,
        row=record.row,
        coordinates=MappingProxyType(dict(record.coordinates)),
        revision=record.content_sha256,
        run_status=record.status,
    )
    if record.status != "completed":
        return _refuse(
            row, f"run-{record.status}", record.reason or f"{path}: run {record.status}"
        )
    return row


def _refuse(row: StudyRecord, rule: str, message: str) -> StudyRecord:
    return replace(row, status="refused", issue={"rule": rule, "message": message})


def _missing(row: StudyRecord) -> StudyRecord:
    location = row.path if row.path is not None else f"Row {row.row!r}"
    return replace(
        row,
        status="missing",
        issue={
            "rule": "record-missing",
            "message": f"{location}: no publication was found",
        },
    )


def _inventory(
    plan: StudyPlan | None, records: _Records | None, folder: Path | None
) -> StudyRecords:
    rows = {} if plan is None else {job.row: job for job in plan.rows}
    receipts = {} if plan is None else plan.receipts
    if folder is not None:
        paths = {name: folder / Path(job.output).name for name, job in rows.items()}
    elif plan is not None:
        paths = dict(zip(rows, plan.publications, strict=True))
    else:
        paths = {}
    names: dict[str, list[str]] = defaultdict(list)
    for name, path in paths.items():
        names[path.name].append(name)

    sibling = records is None and folder is not None
    choices: Sequence[tuple[str | None, _Path]]
    if isinstance(records, Mapping):
        choices = tuple(records.items())
    elif records is not None:
        choices = tuple((None, path) for path in records)
    else:
        authored = plan is not None and plan._destinations is not None
        discovered = set(paths.values()) if sibling or authored else set()
        if folder is not None:
            discovered.update(folder.glob("*.run.json"))
        choices = tuple((None, path) for path in _in_order(discovered))

    absolute = {name: path.absolute() for name, path in paths.items()}
    counts = Counter(absolute.values())
    exact = {path: name for name, path in absolute.items() if counts[path] == 1}
    observed: dict[str, list[StudyRecord]] = defaultdict(list)
    unassigned = []
    standalone = []
    for explicit, given in choices:
        path = Path(given).absolute()
        found = _read(path, sibling=sibling)
        if records is None and found.status == "missing":
            continue
        if plan is None:
            standalone.append(found)
            if found.row is not None:
                observed[found.row].append(found)
            continue
        matching = names.get(path.name, [])
        target = explicit if explicit is not None else exact.get(path)
        if target is None:
            target = matching[0] if len(matching) == 1 else found.row
        if target not in rows:
            if found.revision is not None:
                found = _refuse(
                    found,
                    "record-foreign",
                    f"{path}: no planned row matches {target!r}",
                )
            unassigned.append(found)
            continue
        if found.revision is not None and target not in receipts:
            found = _refuse(
                found,
                "record-not-published",
                f"{path}: the plan has no publication receipt for row {target!r}",
            )
        elif found.revision is not None and (
            found.row != target or found.revision != receipts[target]
        ):
            found = _refuse(
                found,
                "record-foreign",
                f"{path}: publication does not match the receipt of row {target!r}",
            )
        observed[target].append(found)

    if plan is None:
        return StudyRecords(
            tuple(
                _refuse(
                    row,
                    "record-ambiguous",
                    f"More than one publication names row {row.row!r}",
                )
                if row.row is not None and len(observed[row.row]) > 1
                else row
                for row in standalone
            )
        )

    planned = []
    for name, job in rows.items():
        candidates = observed[name]
        base = StudyRecord(
            name, MappingProxyType(dict(job.coordinates)), paths.get(name), "missing"
        )
        if len(candidates) == 1:
            found = candidates[0]
            row = replace(found, row=name, coordinates=base.coordinates)
        elif candidates:
            row = _refuse(
                base,
                "record-ambiguous",
                f"More than one publication was supplied for row {name!r}",
            )
            unassigned.extend(candidates)
        else:
            row = _missing(base)
        planned.append(row)
    return StudyRecords(tuple(planned), plan, tuple(unassigned))


def read_study(
    source: StudyPlan | _Path | Sequence[_Path],
    *,
    records: _Records | None = None,
    inputs: Collection[Path] | Mapping[Path, str] = (),
) -> StudyRecords:
    """Open a plan, a folder or an explicit sequence of publication paths.

    A folder may contain one `plan.json` or `*.plan.json`. With a plan file,
    look for publications alongside it. `records` can replace that discovery
    with an explicit row-to-path mapping or sequence of paths, including an
    empty collection to select no publications. For a sequence, match an
    expected output name first, then the verified row name. A
    `StudyPlan` made by `run_jobs` can use its original publication paths.
    `inputs` passes approved original inputs to `read_plan` for a plan file.
    """
    if isinstance(records, (str, bytes)):
        raise TypeError("records must be a sequence of paths or a mapping by row")
    if isinstance(source, StudyPlan):
        if inputs:
            raise ValueError("authorize inputs when opening the StudyPlan")
        return _inventory(source, records, None)
    if isinstance(source, (str, Path)):
        path = Path(source).absolute()
        if path.is_dir():
            plans = sorted(
                {
                    candidate
                    for candidate in (path / "plan.json", *path.glob("*.plan.json"))
                    if candidate.is_file()
                }
            )
            if len(plans) > 1:
                raise ValueError(
                    f"{path}: more than one study plan, choose the plan file"
                )
            if not plans and inputs:
                raise ValueError(f"{path}: no study plan to bind the supplied inputs")
            return _inventory(
                read_plan(plans[0], inputs=inputs) if plans else None, records, path
            )
        return _inventory(read_plan(path, inputs=inputs), records, path.parent)
    if records is not None or inputs:
        raise ValueError("give records or inputs with a study plan or folder")
    return _inventory(None, source, None)
