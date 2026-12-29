"""Compare two run records, or the records of two folders paired by coordinates."""

from __future__ import annotations

import json
import os
import shutil
import stat
from collections import Counter, defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

from ._diff_answers import Object, _digest, _key, answers, compare_answers, reading
from ._order import by_number
from ._screen_cost import summarize_cost
from ._screen_data import screen_record_identity, screen_source_fact
from ._screen_study import check_screen_records
from .inputs import _parent
from .metrics.model import _published
from .plan import _read_document, _read_plan
from .results import Run
from .run_record import _read_checked, _same_typed
from .study import _check_comparison_cancelled
from .tasks import TaskQueue
from .views import _exact, summary_view


@contextmanager
def _snapshot(
    path: Path, parent: tuple[int, int], staging: str | None = None
) -> Iterator[Path]:
    """Copy one regular file, and never a link, for readers that need a path."""
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with _parent(path) as (directory, _, tail):
        info = os.fstat(directory)
        if len(tail) != 1 or (info.st_dev, info.st_ino) != parent:
            raise ValueError(f"{path}: results directory changed")
        if not stat.S_ISREG(
            os.stat(path.name, dir_fd=directory, follow_symlinks=False).st_mode
        ):
            raise ValueError(f"{path}: expected a regular file")
        descriptor = os.open(path.name, flags, dir_fd=directory)
    with os.fdopen(descriptor, "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError(f"{path}: expected a regular file")
        with TemporaryDirectory(prefix="netlab-diff-", dir=staging) as folder:
            target = Path(folder) / path.name
            with target.open("xb") as output:
                shutil.copyfileobj(stream, output)
            yield target


def _parameters(value):
    """Preserve typed recipe keys in JSON, including paths to external inputs."""
    if isinstance(value, Path):
        return {"path": str(value)}
    if isinstance(value, list):
        return [_parameters(item) for item in value]
    if isinstance(value, dict):
        if not all(isinstance(k, str) for k in value):
            return {"map": [[k, _parameters(v)] for k, v in value.items()]}
        return {k: _parameters(v) for k, v in value.items()}
    return value


def _plans(
    folder: Path, paths: list[Path], parent: tuple[int, int]
) -> tuple[Object, set[str]]:
    """What the plans say of each record, and the records that they do not have yet."""
    expected: Object = {}
    unpublished = set()
    for path in paths:
        with _snapshot(path, parent) as copy:
            plan = _read_plan(path, copy=copy)
        rows = plan._study_plan_document["rows"]
        receipts = plan.receipts
        for job, stored in zip(plan.rows, rows, strict=True):
            name = job.output.name
            if name in expected or not name.endswith(".run.json"):
                raise ValueError(
                    f"{folder}: duplicate or invalid planned record {name}"
                )
            if job.row not in receipts:
                unpublished.add(name)
                continue
            expected[name] = dict(
                plan=path.name,
                planned=len(rows),
                row=job.row,
                study=job._study,
                coordinates=dict(job.coordinates),
                receipt=receipts[job.row],
                model=plan._row_evidence(job.row)[0],
                report=plan._study_plan_document["report"],
                start=_read_document(stored["job"]["model"], paths=True),
                recipe=_read_document(stored["job"]["recipe"], paths=True),
            )
    return expected, unpublished


def _equipment(run: Run, costs: Object | None) -> Object:
    from netlab_model import (
        FailureEffects,
        fraction_text,
        installed_equipment,
        model_number,
    )

    result: Object = {}
    if run.model is None:
        return result
    unit = run.model.units.effective_rate
    inventory: dict[str, Fraction] = defaultdict(Fraction)
    for installed in installed_equipment(run.model):
        name = run.model.components.addresses[installed.component]
        inventory[name] += Fraction(installed.count)
    for name, count in inventory.items():
        result[f"installed {name}"] = _exact(count, "components")

    links = run.model.links
    totals: Counter = Counter()
    kinds = links.effective("attrs.kind").value.decode(range(len(links)))
    effects = FailureEffects(run.model)
    forwarding = links.column("forwards")
    capacities: dict[str, Fraction] = defaultdict(Fraction)
    for i, kind in enumerate(kinds):
        if not forwarding.value_at(i):
            continue
        label = kind if isinstance(kind, str) and kind else "(unclassified)"
        forward, reverse = effects.capacities(i)
        forward, reverse = (
            Fraction(model_number(forward)),
            Fraction(model_number(reverse)),
        )
        if forward == reverse:
            rates = fraction_text(forward)
            capacities[label] += forward
        else:
            rates = f"{fraction_text(forward)}/{fraction_text(reverse)}"
            capacities[f"{label} end_a"] += forward
            capacities[f"{label} end_b"] += reverse
        totals[(label, rates)] += 1
    for (kind, rate), count in totals.items():
        result[f"{kind} · {rate} {unit} links"] = _exact(Fraction(count), "links")
    for label, amount in capacities.items():
        result[f"{label} capacity"] = _exact(amount, unit)
    result["forwarding links"] = _exact(Fraction(sum(totals.values())), "links")
    if costs:
        for metric, value in costs["totals"].items():
            result[metric] = _exact(value, "W" if metric == "power" else None)
        parts: dict[tuple, Fraction] = defaultdict(Fraction)
        for part in costs["parts"]:
            kind = part["item"][0]
            parts[(kind, part["link_kind"])] += part["capex"]
        for (kind, item), price in parts.items():
            label = f"{kind} · {item}" if item else kind
            result[f"{label} capex"] = _exact(price)
    return result


def _read_row(
    path: Path,
    expected: Object | None,
    parent: tuple[int, int],
    staging: str,
    *,
    named: bool = True,
) -> Object:
    """Read a record of a folder, or with ``named`` off one that somebody chose."""
    with _snapshot(path, parent, staging) as copy:
        run = _read_checked(path, copy.open("rb"))
    record = _published(run)
    provenance = record.get("provenance", {})
    model = provenance.get("model")
    study = record.get("study")
    if expected:
        if run.content_sha256 != expected["receipt"]:
            raise ValueError(f"{path}: wrong publication receipt")
        if run.row != expected["row"] or not _same_typed(
            record["coordinates"], expected["coordinates"]
        ):
            raise ValueError(f"{path}: wrong planned row or coordinates")
        if not _same_typed(study, expected["study"]):
            raise ValueError(f"{path}: wrong planned study")
        if expected["model"] != (
            (model["sha256"], model["view_digest"]) if model else None
        ):
            raise ValueError(f"{path}: wrong planned model")
    elif named and path.name != f"{run.row}.run.json":
        raise ValueError(f"{path}: unexpected filename for {run.row!r}")
    return _project(run, expected)


def _project(run: Run, expected: Object | None) -> Object:
    """Take from a run what a comparison needs, without its model and cases."""
    record = _published(run)
    provenance = record.get("provenance", {})
    model = provenance.get("model")
    study = record.get("study")
    source = screen_source_fact(run) or dict(
        kind="standalone", path=run.row, sha256=None
    )
    identity = screen_record_identity(run)
    summary = summary_view(run)
    report = expected["report"] if expected else (study or {}).get("settings", {})
    document = json.loads(model["document"]) if model else {}
    costs = summarize_cost(run)
    projected = answers(run, summary, report.get("bw_levels", ()), costs)
    equipment = _equipment(run, costs)
    warnings = []
    if not model:
        warnings.append("Effective model unavailable.")
    source_complete = bool(model)
    if record.get("build"):
        # The effective model includes generated wires and rules. Only the
        # submitted job records which fields were present before the first step.
        start = expected and expected["start"]
        recipe = expected and expected["recipe"]
        document = {}
        if isinstance(start, dict):
            document = {key: _parameters(value) for key, value in start.items()}
        else:
            source_complete = False
            warnings.append("Initial model unavailable. Its edits are not shown.")
        if isinstance(recipe, list) and recipe:
            document["recipe"] = _parameters(recipe)
        else:
            source_complete = False
            warnings.append("Recipe steps unavailable. Their edits are not shown.")
    files = {
        f.get("written_path") or f["path"]: f["sha256"]
        for f in identity["inputs"]
        if f["kind"] != "model"
    }
    packages = {
        key: [pkg.get("version"), pkg.get("record_sha256")]
        for key, pkg in provenance.get("packages", {}).items()
    }
    versions = {key: provenance.get(key) for key in ("metrics", "time_metrics_version")}
    return dict(
        row=run.row,
        revision=run.content_sha256,
        coordinates=record["coordinates"],
        source=source,
        identity=identity,
        status=run.status,
        reason=run.reason,
        answers=projected,
        plan=expected and expected["plan"],
        planned=expected and expected["planned"],
        report=report,
        versions=versions,
        document=document,
        # Check each projected source against its own saved evidence. Numeric
        # spelling differences between runs are handled separately by _changes.
        source_digest=_digest(document) if source_complete else None,
        view=model and model["view_digest"],
        equipment=equipment,
        rate_unit=run.model.units.effective_rate if run.model is not None else None,
        packages=packages,
        files=files,
        warnings=warnings,
    )


def _point(coordinates: Object) -> tuple:
    # Python equates True with 1. Only integers and floats share a coordinate type.
    return tuple(
        sorted(
            (k, "number" if type(v) in (int, float) else type(v).__name__, v)
            for k, v in coordinates.items()
        )
    )


def _record(path: Path, queue: TaskQueue, cancel: Event | None, staging: str) -> Object:
    """Read one record as the only row of its source, whatever its coordinates."""
    if not path.name.endswith(".run.json"):
        raise ValueError(
            f"{path}: not a run record. Compare two folders of results or two "
            "*.run.json files"
        )
    info = path.parent.stat()
    parent = info.st_dev, info.st_ino
    future = queue.submit(_read_row, path, None, parent, staging, named=False)
    while cancel is not None and not future.done():
        _check_comparison_cancelled(cancel)
        cancel.wait(0.05)
    row = future.result()
    return {Path(row["source"]["path"]).name: _alone(row)}


def _alone(row: Object) -> Object:
    return dict(
        rows={(): row},
        info=dict(
            source=row["source"],
            report=row["report"],
            plan=None,
            planned=None,
            count=1,
            unfinished=False,
        ),
    )


def _folder(
    folder: Path, queue: TaskQueue, cancel: Event | None, staging: str
) -> Object:
    from pebble import ProcessExpired

    info = folder.stat()
    parent = info.st_dev, info.st_ino
    entries = sorted(folder.iterdir(), key=lambda entry: by_number(entry.name))
    plans, unpublished = _plans(
        folder,
        [p for p in entries if p.name.endswith(".plan.json") or p.name == "plan.json"],
        parent,
    )
    records = {
        p.name: p
        for p in entries
        if p.name.endswith(".run.json") and p.name not in unpublished
    }
    if missing := plans.keys() - records.keys():
        raise ValueError(f"{folder}: missing planned records {sorted(missing)}")
    if not records:
        raise ValueError(f"{folder}: no records")
    pending = {}
    for name in dict.fromkeys((*plans, *records)):
        _check_comparison_cancelled(cancel)
        pending[name] = queue.submit(
            _read_row, records[name], plans.get(name), parent, staging
        )
    grouped = defaultdict(list)
    written = {}
    for name, future in pending.items():
        if cancel is not None:
            while not future.done():
                _check_comparison_cancelled(cancel)
                cancel.wait(0.05)
        try:
            row = future.result()
        except ProcessExpired as error:
            raise ValueError(f"{records[name]}: reader process died") from error
        if row["row"] in written:
            raise ValueError(f"{folder}: duplicate row {row['row']!r}")
        written[row["row"]] = name
        grouped[row["source"]["path"]].append(row)
    result = {}
    for path, rows in grouped.items():
        filename = Path(path).name
        if filename in result:
            raise ValueError(f"{folder}: ambiguous source filename {filename}")
        first = rows[0]
        plan = next((r["plan"] for r in rows if r["plan"] is not None), None)
        if outside := [written[r["row"]] for r in rows if r["plan"] != plan]:
            raise ValueError(
                f"{folder}: records of {path} outside the plan {plan}: "
                + ", ".join(outside)
            )
        if first["plan"] is None:
            check_screen_records(rows)
            files: Object = {}
            for row in rows:
                if row["source"] != first["source"]:
                    raise ValueError(f"{folder}: different versions of {path}")
                for fact in row["identity"]["inputs"]:
                    if files.setdefault(fact["path"], fact["sha256"]) != fact["sha256"]:
                        raise ValueError(
                            f"{folder}: different versions of {fact['path']}"
                        )
        indexed = {_point(row["coordinates"]): row for row in rows}
        if len(indexed) != len(rows):
            raise ValueError(f"{folder}: duplicate coordinates in {path}")
        result[filename] = dict(
            rows=indexed,
            info=dict(
                source=first["source"],
                report=first["report"],
                plan=first["plan"],
                planned=first["planned"],
                count=len(rows),
                unfinished=len(rows) < first["planned"]
                if first["plan"] is not None
                else first["identity"]["kind"] == "study"
                and bool(first["report"] or first["coordinates"]),
            ),
        )
    return result


def _changes(a, b, path=()) -> Iterator[Object]:
    from netlab_model import model_number

    if (
        type(a) in (int, float)
        and type(b) in (int, float)
        and model_number(a) == model_number(b)
    ):
        return
    if _same_typed(a, b):
        return
    if isinstance(a, dict) and isinstance(b, dict):
        for key in dict.fromkeys((*a, *b)):
            if key not in a or key not in b:
                yield dict(
                    path=[*path, key],
                    before=a.get(key),
                    after=b.get(key),
                    change="added" if key in b else "removed",
                )
            else:
                yield from _changes(a[key], b[key], (*path, key))
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            yield from _changes(x, y, (*path, i))
    else:
        yield dict(path=list(path), before=a, after=b, change="changed")


def _header(row: Object) -> Object:
    return {k: row[k] for k in ("row", "coordinates", "status", "reason")}


_PACKAGE_WARNINGS = {
    key: (state, f"{state}. The cause of the shift is uncertain.")
    for key, state in {
        "changed": "Package builds changed",
        "unknown": "Unknown package build",
    }.items()
}


def _pair(a: Object, b: Object) -> Object:
    warnings = list(dict.fromkeys([*a["warnings"], *b["warnings"]]))
    packages = a["packages"].keys() & b["packages"].keys()
    changed = [
        key
        for key in sorted(packages)
        if any(
            x and y and x != y
            for x, y in zip(a["packages"][key], b["packages"][key], strict=True)
        )
    ]
    if changed:
        warnings.append(_PACKAGE_WARNINGS["changed"][1])
    if any(
        not row["packages"] or any(not v[1] for v in row["packages"].values())
        for row in (a, b)
    ):
        warnings.append(_PACKAGE_WARNINGS["unknown"][1])
    edits = (
        list(_changes(a["document"], b["document"]))
        if a["document"] and b["document"]
        else []
    )
    edits.extend(_changes(a["files"], b["files"], ("inputs",)))
    if (
        a["view"]
        and b["view"]
        and (
            not edits
            or any(row["source_digest"] != _digest(row["document"]) for row in (a, b))
        )
        and (
            a["view"] != b["view"]
            or a["answers"] != b["answers"]
            or a["equipment"] != b["equipment"]
        )
    ):
        warnings.append(
            "Effective model or answers changed. At least one change has no source edit identified."
        )
    if a["view"] and b["view"]:
        edits.extend(_changes(a["versions"], b["versions"], ("versions",)))
    for package in changed:
        edits.extend(
            _changes(
                a["packages"][package], b["packages"][package], ("packages", package)
            )
        )
    left, right = a["equipment"], b["equipment"]
    equipment = {}
    for key in dict.fromkeys((*left, *right)):
        old, new = left.get(key), right.get(key)
        if old == new:
            continue
        # A complete inventory enumerates every installed component and
        # forwarding link. Only a missing count in such an inventory is zero.
        unit = (old or new)["unit"]
        if (
            unit == "links"
            and a["rate_unit"] is not None
            and b["rate_unit"] is not None
            and a["rate_unit"] != b["rate_unit"]
            and key != "forwarding links"
        ):
            equipment[key] = reading(old, new, "different rate units")
            continue
        if left and right and unit in ("components", "links"):
            old = old or _exact(Fraction(0), unit)
            new = new or _exact(Fraction(0), unit)
        equipment[key] = reading(old, new)
    return dict(
        coordinates=a["coordinates"],
        before=_header(a),
        after=_header(b),
        changes=edits,
        equipment=equipment,
        warnings=warnings,
        answers=compare_answers(a, b),
    )


def _group(a: Object, b: Object, cancel: Event | None) -> Object:
    left, right = a["rows"], b["rows"]
    pairs = []
    coverage: dict[tuple, int] = {}
    for point in left:
        _check_comparison_cancelled(cancel)
        if point in right:
            pair = _pair(left[point], right[point])
            pairs.append(pair)
            for answer in pair["answers"]:
                for metric, value in answer["metrics"].items():
                    key = (
                        answer["question"],
                        answer["type"],
                        answer["study"],
                        _key(answer["state"]),
                        metric,
                    )
                    coverage[key] = coverage.get(key, 0) + int(
                        value["delta"] is not None
                    )
    common = []
    if pairs:
        shared = set.intersection(
            *[{_key(edit) for edit in p["changes"]} for p in pairs]
        )
        common = [e for e in pairs[0]["changes"] if _key(e) in shared]
        for pair in pairs:
            pair["changes"] = [e for e in pair["changes"] if _key(e) not in shared]
    return dict(
        before=a["info"],
        after=b["info"],
        changes=common,
        pairs=pairs,
        removed=[_header(left[p]) for p in left if p not in right],
        added=[_header(right[p]) for p in right if p not in left],
        coverage=[
            dict(
                question=name,
                type=kind,
                study=study,
                state=json.loads(state),
                metric=metric,
                usable=count,
                paired=len(pairs),
            )
            for (name, kind, study, state, metric), count in coverage.items()
        ],
    )


def project(run: Run) -> Object:
    """What `diff` reads of the record of an open run."""
    return _project(run, None)


def compare_projected(before: Object, after: Object) -> Object:
    """Compare two runs as `diff` compares their records: the group of the two."""
    return _group(_alone(before), _alone(after), None)


def diff(
    before: str | Path,
    after: str | Path,
    *,
    processes: int = 1,
    cancel: Event | None = None,
) -> dict:
    """Compare saved answers, without consulting original inputs.

    Two folders are compared at matching coordinates. Two records, also two rows of
    one study, are compared with each other.
    """
    if type(processes) is not int or processes < 1:
        raise ValueError("processes must be a positive integer")
    _check_comparison_cancelled(cancel)
    first, second = (Path(side).resolve(strict=True) for side in (before, after))
    if first.is_dir() != second.is_dir():
        folder, file = (first, second) if first.is_dir() else (second, first)
        raise ValueError(
            f"{folder} is a folder and {file} is a file. Compare two folders of "
            "results or two *.run.json files"
        )
    read = _folder if first.is_dir() else _record
    with (
        TemporaryDirectory(prefix="netlab-diff-") as staging,
        TaskQueue(processes) as queue,
    ):
        left = read(first, queue, cancel, staging)
        right = read(second, queue, cancel, staging)
    _check_comparison_cancelled(cancel)
    if len(left) == len(right) == 1:
        matches = [(next(iter(left)), next(iter(right)))]
    else:
        matches = [(name, name) for name in left if name in right]
    return dict(
        groups=[_group(left.pop(x), right.pop(y), cancel) for x, y in matches],
        removed=[r["info"] for r in left.values()],
        added=[r["info"] for r in right.values()],
    )
