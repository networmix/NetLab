"""One set of table predicates and reducers for Python, JSON and CSV."""

from __future__ import annotations

import csv
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from io import StringIO
from statistics import median
from typing import Any

from ._screen_data import DISPLAY, METRICS, Object, Reading
from ._screen_study import (
    OPERATORS,
    ScreenConflict,
    ScreenStudy,
    _key,
)
from .results import Run

LoadRun = Callable[[str], Run]


@dataclass(frozen=True, slots=True)
class Column:
    key: str
    label: str
    kind: str = "dimension"
    aggregate: str | None = None
    display: str | None = None
    pivot: Object | None = None
    groupable: bool = True

    def view(self, rows: Sequence[Object]) -> Object:
        units = {
            _key(value.unit): value.unit
            for row in rows
            if isinstance(value := row.get(self.key), Reading)
            and value.value is not None
        }
        return dict(
            key=self.key,
            label=self.label,
            kind=self.kind,
            unit=next(iter(units.values())) if len(units) == 1 else None,
            aggregate=self.aggregate,
            **(
                {"groupable": False}
                if self.kind == "dimension" and not self.groupable
                else {}
            ),
            display=self.display
            or DISPLAY.get(self.key, "number" if self.kind == "metric" else None),
            **(
                {
                    "pivot": self.pivot,
                    "filters": [
                        dict(key=self.pivot["key"], op="eq", value=self.pivot["value"])
                    ],
                }
                if self.pivot is not None
                else {}
            ),
        )


_DIMENSIONS = (
    Column("variant", "Variant"),
    Column("seed", "Seed"),
    Column("kind", "Failure"),
    Column("failed", "Failed", groupable=False),
    Column("case", "Case", groupable=False),
)
_WEIGHT = Column("weight", "Weight", "metric", "sum")
_METRICS = tuple(
    Column(key, label, "metric", "max" if key == "p99" else "weighted_mean")
    for key, label in METRICS.items()
)
_COLUMNS = {
    "cases": (
        *_DIMENSIONS,
        _WEIGHT,
        *_METRICS,
        Column("lost", "Lost, mean", "metric", "weighted_mean"),
        Column("path", "No path, mean", "metric", "weighted_mean"),
    ),
    "runs": (
        *_DIMENSIONS[:2],
        _WEIGHT,
        Column("offered", "Offered", "metric", "mean"),
        Column("area", "Delivered, mean", "metric", "mean", "percent"),
        Column("loss", "Loss", "metric", "weighted_mean"),
        Column("capex", "CAPEX", "metric", "mean"),
        Column("nodes", "Nodes", "metric", "mean"),
    ),
    "demands": (
        *_DIMENSIONS,
        Column("demand", "Demand"),
        Column("from", "From"),
        Column("to", "To"),
        Column("hit", "Draws with loss", "metric", "sum"),
        Column("most", "Most lost", "metric", "max"),
        Column("seen", "Runs with it", "metric", "count"),
        _WEIGHT,
        *(
            Column(key, label, "metric", "mean_per_run")
            for key, label in (
                ("offered", "Offered"),
                ("delivered", "Delivered"),
                ("loss", "Loss"),
            )
        ),
    ),
    "link_loads": (
        *_DIMENSIONS,
        Column("link", "Link"),
        Column("scope", "Scope"),
        Column("from", "From"),
        Column("to", "To"),
        Column("load", "Load", "metric", "median"),
    ),
    "cost": (
        _DIMENSIONS[0],
        _DIMENSIONS[1],
        Column("item", "Part"),
        Column("capex", "Cost", "metric", "median"),
        Column("power", "Power", "metric", "median"),
    ),
}


_TABLES = {
    "cases": "Cases",
    "demands": "Demands",
    "runs": "Runs",
    "link_loads": "Link loads",
    "cost": "Equipment cost and power",
}


def _parse_filters(
    filters: Sequence[Object], columns: Sequence[Object]
) -> list[Object]:
    fields = {column["key"]: column for column in columns}
    fields.update(
        row={"label": "Run"},
        healthy={"label": "Healthy"},
        failure_kinds={"label": "Failure"},
        weight_kind={"label": "Weight type"},
    )
    operators = [
        ("<=", "le"),
        (">=", "ge"),
        ("!=", "ne"),
        ("=", "eq"),
        ("<", "lt"),
        (">", "gt"),
    ]
    parsed = []
    for item in filters:
        if "any" in item:
            nested = _parse_filters(item["any"], columns)
            parsed.append(
                {"any": nested, "text": " or ".join(part["text"] for part in nested)}
            )
            continue
        key = item.get("key")
        if key not in fields:
            raise ValueError(f"{key}: unknown table column")
        if "text" not in item or "op" in item:
            if item.get("op") not in (*OPERATORS, "contains") or "value" not in item:
                raise ValueError(f"{key}: choose a known operator and value")
            value = item["value"]
            shown = _filter_text(value, fields[key].get("display"))
            text = item.get("text") or _operator_text(item["op"], shown)
            parsed.append({**item, "text": text, "label": fields[key]["label"]})
            continue
        if not isinstance(item["text"], str) or not item["text"].strip():
            raise ValueError(f"{key}: enter a filter value")
        original = item["text"]
        text = original.strip()
        op = next(
            (
                (operator, text[len(prefix) :].strip())
                for prefix, operator in operators
                if text.startswith(prefix)
            ),
            None,
        )
        column = fields[key]
        if column.get("kind") == "metric":
            operator, text = op or ("eq", text)
            try:
                suffixed = text.endswith("%")
                value = Fraction(text.removesuffix("%").removesuffix("×").strip())
                if column["display"] == "percent" or suffixed:
                    value /= 100
            except (ValueError, ZeroDivisionError) as error:
                raise ValueError(f"{key}: enter a numeric filter value") from error
            parsed.append(
                dict(
                    key=key,
                    op=operator,
                    text=original,
                    label=column["label"],
                    value={"exact": str(value), "unit": column["unit"]},
                )
            )
        else:
            operator, text = op or ("contains", text)
            if key in {"seed", "case"} and (operator != "contains"):
                try:
                    text = int(text)
                except ValueError as error:
                    raise ValueError(f"{key}: enter an integer") from error
            parsed.append(
                dict(
                    key=key,
                    op=operator,
                    value=text,
                    text=original,
                    label=column["label"],
                )
            )
    return parsed


def _filter_text(value: Any, display: str | None) -> str:
    if isinstance(value, dict) and "exact" in value:
        from .views import _number

        amount = Fraction(value["exact"])
        return (
            _number(amount * 100) + "%"
            if display == "percent"
            else _number(amount) + ("×" if display == "ratio" else "")
        )
    if value is None:
        return "Cause not recorded"
    if isinstance(value, list):
        return " + ".join(map(str, value)) or "No failure"
    return str(value)


def _operator_text(op: str, value: str) -> str:
    mark = {
        "eq": "=",
        "ne": "≠",
        "lt": "<",
        "le": "≤",
        "gt": ">",
        "ge": "≥",
        "contains": "",
    }
    return f"{mark[op]} {value}".strip()


def _predicate(row: Object, expression: Mapping[str, Any]) -> bool:
    if "any" in expression:
        return any(_predicate(row, clause) for clause in expression["any"])
    key, op, expected = expression["key"], expression["op"], expression["value"]
    if key not in row:
        return False
    actual = row[key]
    if op == "contains":
        return (
            isinstance(actual, str)
            and isinstance(expected, str)
            and expected.casefold() in actual.casefold()
        )
    if isinstance(actual, Reading):
        if actual.value is None:
            return False
        if not isinstance(expected, dict) or not isinstance(expected.get("exact"), str):
            raise ValueError(f"{key} needs an exact filter value and unit")
        unit = (
            tuple(expected["unit"])
            if isinstance(expected.get("unit"), list)
            else expected.get("unit")
        )
        if actual.unit != unit:
            return False
        return OPERATORS[op](actual.value, Fraction(expected["exact"]))
    if op in ("eq", "ne"):
        return OPERATORS[op](_key(actual), _key(expected))
    if type(actual) is not type(expected) or not isinstance(actual, (int, float, str)):
        raise ValueError(f"{key} needs a comparable filter value")
    return OPERATORS[op](actual, expected)


def _special_filters(filters: Sequence[Object]) -> bool:
    return any(
        "any" in item
        and _special_filters(item["any"])
        or item.get("key") == "failure_kinds"
        for item in filters
    )


def _base_rows(
    study: ScreenStudy, selection: Object, table: str, *, split: bool
) -> Iterable[Object]:
    for row, variant, seed, observation in study.select(
        selection, study.axis(selection.get("axis"))
    ):
        ref = observation.ref
        if (
            ref.timed and table in {"cases", "demands", "link_loads"}
        ) or observation.basis == "control":
            continue
        row_id = _key([row.row, ref.question, ref.study_index, ref.index])
        base = dict(
            id=row_id,
            variant=variant,
            seed=seed,
            case=ref.index,
            case_ref=ref.view(),
            row=row.row,
            healthy=observation.healthy,
            weight_kind=observation.weight_kind,
            weight=Reading(observation.weight),
        )
        base.update(row.coordinates)
        base["variant"] = variant
        base["failed"] = observation.failure
        base["kind"] = (
            " + ".join(sorted({cause["failure"] for cause in observation.causes}))
            or "No failure"
        )
        base["lost"] = observation.readings.get("loss", Reading(None))
        base["path"] = observation.readings.get("path", Reading(None))
        base["offered"] = observation.readings.get("offered_rate", Reading(None))
        base["nodes"] = (
            Reading(Fraction(row.nodes)) if row.nodes is not None else Reading(None)
        )
        for key in METRICS:
            base[key] = observation.readings.get(key, Reading(None))
        if not split:
            yield base
            continue
        if observation.cause_weights is None:
            yield {**base, "failure_kinds": None}
            continue
        for indices, weight in observation.cause_weights:
            kinds = sorted({observation.causes[index]["failure"] for index in indices})
            yield {
                **base,
                "id": _key([row_id, indices]),
                "failure_kinds": kinds,
                "kind": " + ".join(kinds) or "No failure",
                "weight": Reading(weight),
            }


def _record_case(load: LoadRun, ref: Mapping[str, Any]) -> tuple[Run, Object, Object]:
    run = load(ref["record_revision"])
    if run.content_sha256 != ref["record_revision"]:
        raise ScreenConflict("The selected record changed")
    answer = run[ref["question"]]._inner
    if answer is None:
        raise ValueError("Selected question has no checked readings")
    study = answer["result"]["studies"][ref["study_index"]]
    if "run_index" in ref:
        return run, answer, study["runs"][ref["run_index"]]
    return run, answer, study["cases"][ref["case_index"]]


def _expand(
    sources: Iterable[Object],
    table: str,
    load: LoadRun,
    *,
    replay_loads: bool = False,
) -> Iterable[Object]:
    for base in sources:
        run, answer, case = _record_case(load, base["case_ref"])
        unit, quantum = answer["rate_unit"], Fraction(answer["q"])
        if table == "demands":
            endpoints: dict[str, tuple[set[str], set[str]]] = defaultdict(
                lambda: (set(), set())
            )
            for leaf in case.get("rows", ()):
                left, right = endpoints[leaf["demand"]]
                left.update(leaf["sources"])
                right.update(leaf["destinations"])
            for demand in case.get("demands", ()):
                name = demand["demand"]
                offered = demand["offered_units"] * quantum
                delivered = demand["delivered_units"] * quantum
                yield {
                    **base,
                    "id": _key([base["id"], name]),
                    "demand": name,
                    "from": ", ".join(sorted(endpoints[name][0])),
                    "to": ", ".join(sorted(endpoints[name][1])),
                    "hit": base["weight"]
                    if offered > delivered
                    else Reading(Fraction()),
                    "most": Reading(offered - delivered, unit),
                    "seen": Reading(Fraction(1)),
                    "offered": Reading(offered, unit),
                    "delivered": Reading(delivered, unit),
                    "loss": Reading(offered - delivered, unit),
                }
        else:
            from ._screen_loads import case_loads, load_readings

            if replay_loads and "case_index" in base["case_ref"]:
                ref = base["case_ref"]
                measured = case_loads(
                    run, answer, ref["study_index"], ref["case_index"]
                )
                case = {"selected_loads": measured.get("scopes", ())}
            for reading in load_readings(case):
                key = _key(
                    [
                        base["id"],
                        reading["scope"],
                        reading["link"],
                        reading["from"],
                        reading["to"],
                    ]
                )
                yield {
                    **base,
                    **reading,
                    "id": key,
                    "load": Reading(Fraction(reading["load"]), unit),
                }


def _run_rows(
    bases: list[Object], study: ScreenStudy, selection: Object
) -> list[Object]:
    from ._screen_cost import _cost_runs

    readings = {
        row["row"]: row["totals"]["capex"] for row in _cost_runs(study, selection)
    }
    by_run = defaultdict(list)
    result = []
    for row in bases:
        if "run_index" in row["case_ref"]:
            result.append(row)
        else:
            by_run[row["row"]].append(row)
    for name, group in by_run.items():
        first = group[0]
        healthy = next((row for row in group if row["healthy"]), first)
        area = _summary(
            group, (Column("delivery", "Delivery", "metric", "weighted_mean"),), 1
        )["delivery"]
        result.append(
            {
                **first,
                "id": name,
                "case_ref": healthy["case_ref"],
                "offered": healthy["offered"],
                "area": area,
                "capex": readings.get(
                    name, Reading(None, reason="equipment-prices-unavailable")
                ),
            }
        )
    return result


def _summary(
    rows: Sequence[Object], columns: Sequence[Column], run_count: int
) -> Object:
    output: Object = {
        "present_runs": len({row.get("row") for row in rows}),
        "selected_runs": run_count,
    }
    for column in columns:
        if column.kind != "metric":
            continue
        readings = [
            (reading, row)
            for row in rows
            if isinstance(reading := row.get(column.key), Reading)
            and reading.value is not None
        ]
        if not readings:
            output[column.key] = Reading(None)
            continue
        units = {reading.unit for reading, _ in readings}
        if len(units) != 1:
            output[column.key] = Reading(None, reason="mixed-units")
            continue
        unit = next(iter(units))
        values = [reading.value for reading, _ in readings]
        if column.aggregate == "sum":
            value = (
                None
                if len({row.get("weight_kind") for _, row in readings}) > 1
                else sum(values)
            )
        elif column.aggregate == "max":
            value = max(values)
        elif column.aggregate == "mean":
            value = sum(values) / len(values)
        elif column.aggregate == "count":
            value = Fraction(len({row["row"] for _, row in readings}))
        elif column.aggregate == "weighted_mean":
            weight_kinds = {row["weight_kind"] for _, row in readings}
            weight = sum(row["weight"].value for _, row in readings)
            value = (
                sum(reading.value * row["weight"].value for reading, row in readings)
                / weight
                if len(weight_kinds) == 1 and weight
                else None
            )
        elif column.aggregate == "mean_per_run":
            by_run: dict[str, list[Object]] = defaultdict(list)
            for _, row in readings:
                by_run[row["row"]].append(row)
            values_by_run = []
            for group in by_run.values():
                weight = sum(row["weight"].value for row in group)
                values_by_run.append(
                    sum(row[column.key].value * row["weight"].value for row in group)
                    / weight
                    if weight
                    else Fraction()
                )
            value = sum(values_by_run) / run_count if run_count else None
        else:
            value = median(values)
        output[column.key] = Reading(value, unit)
    return output


def _wire(row: Mapping[str, Any]) -> Object:
    return {
        key: value.view() if isinstance(value, Reading) else value
        for key, value in row.items()
    }


def _aggregate(
    rows: list[Object],
    columns: Sequence[Column],
    group_by: Sequence[str],
    pivot: str | None,
    value: str | None,
    sources: list[Object],
    query: Object,
) -> tuple[list[Object], Sequence[Column]]:
    dimensions = {
        column.key
        for column in columns
        if column.kind == "dimension" and column.groupable
    }
    if not set(group_by) <= dimensions or (
        pivot is not None and pivot not in dimensions - set(group_by)
    ):
        raise ValueError("Group and pivot by dimensions of the table")
    groups: dict[str, list[Object]] = defaultdict(list)
    for row in rows:
        groups[_key([row.get(key) for key in group_by])].append(row)
    run_dimensions = dimensions - {
        "demand",
        "kind",
        "case",
        "link",
        "scope",
        "from",
        "to",
        "item",
    }
    groups_of_runs: dict[tuple[str, ...], set[str]] = defaultdict(set)
    rollup = [key for key in group_by if key in run_dimensions]
    if pivot in run_dimensions:
        rollup.append(pivot)
    for row in sources:
        groups_of_runs[tuple(_key(row.get(key)) for key in rollup)].add(row["row"])

    def prefix(key: str, group: list[Object]) -> Object:
        values = {field: group[0].get(field) for field in group_by}
        return {
            **values,
            "id": key,
            "table_query": {
                **query,
                "filters": [
                    *query["filters"],
                    *[
                        dict(key=field, op="eq", value=value)
                        for field, value in values.items()
                    ],
                ],
            },
        }

    def run_count(group: list[Object]) -> int:
        return len(groups_of_runs[tuple(_key(group[0].get(key)) for key in rollup)])

    if pivot is None:
        return [
            {
                **prefix(key, group),
                **_summary(group, columns, run_count(group)),
            }
            for key, group in groups.items()
        ], tuple(c for c in columns if c.kind == "metric" or c.key in group_by)
    categories = {_key(row.get(pivot)): row.get(pivot) for row in rows}
    metric = next(
        (col for col in columns if col.kind == "metric" and col.key == value), None
    )
    if metric is None:
        raise ValueError("A pivot needs one value column")
    pivot_columns = [
        Column(
            f"{metric.key}:{key}",
            f"{metric.label} · {category}",
            "metric",
            metric.aggregate,
            DISPLAY.get(metric.key, "number"),
            pivot={"key": pivot, "value": category},
        )
        for key, category in categories.items()
    ]
    result = []
    for key, group in groups.items():
        by_pivot: dict[str, list[Object]] = defaultdict(list)
        for row in group:
            by_pivot[_key(row.get(pivot))].append(row)
        values = {
            f"{metric.key}:{category}": _summary(
                category_rows, (metric,), run_count(category_rows)
            )[metric.key]
            for category, category_rows in by_pivot.items()
        }
        result.append({**prefix(key, group), **values})

    return result, (*[c for c in columns if c.key in group_by], *pivot_columns)


def _csv(rows: list[Object], columns: Sequence[Column]) -> str:
    file = StringIO(newline="")
    writer = csv.writer(file)
    writer.writerow([column.key for column in columns])
    for row in rows:
        values = []
        for column in columns:
            value = row.get(column.key)
            if isinstance(value, Reading):
                value = None if value.value is None else value.view()["exact"]
            if isinstance(value, (list, dict)):
                value = _key(value)
            values.append(value)
        writer.writerow(values)
    return file.getvalue()


def _sort_value(value: object) -> tuple[bool, Any]:
    if isinstance(value, Reading):
        return value.value is None, ("reading", _key(value.unit), value.value)
    if type(value) in {int, float}:
        return False, ("number", value)
    if isinstance(value, str):
        return False, ("text", value)
    return value is None, ("other", _key(value))


def table_view(
    study: ScreenStudy,
    *,
    selection: Object,
    table: str = "cases",
    snapshot: str | None = None,
    filters: Sequence[Object] = (),
    sort: Sequence[Object] = (),
    group_by: Sequence[str] = (),
    pivot: str | None = None,
    value: str | None = None,
    cursor: str | None = None,
    limit: int = 50,
    format: str = "json",
    load_ref: Object | None = None,
    load: LoadRun | None = None,
) -> Object | str:
    """Filter, reduce and then page a table of observations in one snapshot."""
    study.verify(snapshot)
    snapshot = study.snapshot
    if table not in _COLUMNS or type(limit) is not int or not 1 <= limit <= 500:
        raise ValueError("Choose a known table and page size from 1 to 500")
    if format not in {"json", "csv"}:
        raise ValueError("Use JSON or CSV table format")
    axis = study.axis(selection.get("axis"))
    columns = _COLUMNS[table]
    if axis is not None and axis != "variant":
        columns = (Column(axis, axis.replace("_", " ").capitalize()), *columns)
    bases = list(_base_rows(study, selection, table, split=_special_filters(filters)))
    if load_ref is not None:
        if table != "link_loads" or not isinstance(load_ref, dict):
            raise ValueError(
                "A load reference needs a selected case and the link loads table"
            )
        bases = [row for row in bases if row["case_ref"] == load_ref]
        if not bases:
            raise ScreenConflict("The selected case changed")
    selected_runs = len({row["row"] for row in bases})
    if table in {"demands", "link_loads"}:
        if load is None:
            raise ValueError(f"The {table} table needs checked records")
        sources = _expand(bases, table, load, replay_loads=load_ref is not None)
    elif table == "cost":
        from ._screen_cost import cost_rows

        sources = cost_rows(study, selection)
    elif table == "runs":
        sources = _run_rows(bases, study, selection)
    else:
        sources = iter(bases)
    raw_rows = list(sources)
    available_columns = [column.view(raw_rows) for column in columns]
    filters = _parse_filters(filters, available_columns)
    metric_columns = {column.key for column in columns if column.kind == "metric"}
    post = [item for item in filters if group_by and item.get("key") in metric_columns]
    pre = [item for item in filters if item not in post]
    rows = [
        row
        for row in raw_rows
        if all(_predicate(row, expression) for expression in pre)
    ]
    available, matched = len(raw_rows), len(rows)
    summary = _summary(rows, columns, selected_runs)
    query = dict(snapshot=snapshot, selection=selection, table=table, filters=pre)
    if load_ref is not None:
        query["load_ref"] = load_ref
    value = value or next(
        (column.key for column in columns if column.kind == "metric"), None
    )
    if group_by or pivot is not None:
        rows, columns = _aggregate(rows, columns, group_by, pivot, value, bases, query)
    if pivot is None:
        rows = [
            row
            for row in rows
            if all(_predicate(row, expression) for expression in post)
        ]
    rows.sort(key=lambda row: row["id"])
    keys = {column.key for column in columns}
    for item in reversed(sort):
        key, order = item["key"], item.get("order", "asc")
        if key not in keys or order not in ("asc", "desc"):
            raise ValueError("Choose a visible column and asc or desc sort")
        rows.sort(key=lambda row: _sort_value(row.get(key)), reverse=order == "desc")
        rows.sort(key=lambda row: _sort_value(row.get(key))[0])
    if format == "csv":
        return _csv(rows, columns)
    tag = sha256(
        _key(
            [
                snapshot,
                table,
                selection,
                filters,
                sort,
                group_by,
                pivot,
                value,
                load_ref,
            ]
        ).encode()
    ).hexdigest()
    offset = 0
    if cursor:
        mark, _, number = cursor.partition(":")
        if (
            mark != tag
            or not number.isascii()
            or not number.isdecimal()
            or len(number) > 12
        ):
            raise ScreenConflict("This cursor belongs to another table selection")
        offset = int(number)
    stop = offset + limit
    status = "partial" if len(study.rows) != len(study.expected) else "ready"
    timed = any(
        observation.ref.timed
        for _, _, _, observation in study.select(
            selection, study.axis(selection.get("axis"))
        )
    )
    tables = [
        dict(
            key=key,
            label=label,
            available=enabled,
            **({} if enabled else {"reason": "readings-unavailable"}),
        )
        for key, label in _TABLES.items()
        for enabled in (
            key == table
            and available > 0
            or (
                not timed
                if key == "cases"
                else bool(study.rows)
                if key == "runs"
                else any(row.cost is not None for row in study.rows)
                if key == "cost"
                else load is not None
            ),
        )
    ]
    return dict(
        status=status,
        title=study.report.get("title") or selection.get("question") or "Study",
        snapshot=snapshot,
        selection=selection,
        group_by=list(group_by),
        pivot=pivot,
        value=value,
        sort=list(sort),
        table=table,
        tables=tables,
        available_columns=available_columns,
        filters=filters,
        matched=matched,
        available=available,
        columns=[column.view(rows) for column in columns],
        rows=[_wire(row) for row in rows[offset:stop]],
        summary=_wire(summary),
        total=len(rows),
        next=f"{tag}:{stop}" if stop < len(rows) else None,
    )
