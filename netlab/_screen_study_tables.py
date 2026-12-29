"""Checked, fixed summaries for the Cases and Demands tabs of Study."""

from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction
from hashlib import sha256
from itertools import groupby
from typing import Any

from ._combined import PartReading, ReadingGap, answered_cases
from ._screen_cost import equipment_rows
from ._screen_data import (
    Coverage,
    Object,
    Reading,
    Unit,
    _reading_reason,
    _stop_reason,
    runs_view,
)
from ._screen_groups import failure_label_fields
from ._screen_study import (
    ScreenStudy,
    _key,
    only_variant,
    page_start,
    point_labels,
    points_word,
)
from ._screen_table import (
    _COORDINATE,
    Column,
    DemandCase,
    LoadRun,
    _base_rows,
    _csv,
    _demand_cases,
    _demand_rows,
    _equal_to,
    _loss_bars,
    _parse_filters,
    _predicate,
    _sort_value,
    _wire,
    coordinate_names,
    table_runs,
)

_CASES = (
    Column("name", "Failed elements"),
    Column("variant", "Variant"),
    Column("kind", "Failure"),
    Column("weight_kind", "Probability or count"),
    Column("occurrences", "Occurrences", "metric"),
    Column("total_occurrences", "Total occurrences", "metric"),
    Column("chance", "Chance", "metric", display="percent"),
    Column("path", "No path", "metric"),
    Column("path_share", "No path", "metric", display="percent"),
    Column("loss_share", "Loss", "metric", display="percent"),
    Column("lost", "Lost traffic", "metric"),
)
_DEMANDS = (
    Column("demand", "Demand"),
    Column("variant", "Variant"),
    Column("from", "From"),
    Column("to", "To"),
    Column("offered", "Offered", "metric"),
    Column("loss_probability", "Loss probability", "metric", display="percent"),
    Column("most", "Most lost", "metric"),
    Column("loss", "Average lost", "metric"),
)
_EQUIPMENT = (
    Column("row", "Run"),
    Column("variant", "Variant"),
    Column("name", "Part"),
    Column("link_kind", "Kind of link"),
    Column("count", "Count", "metric"),
    Column("value", "Total for this part", "metric"),
)


def _keep_most_excused(item: Object, row: Object) -> None:
    reading = row["excused"]
    current = item["excused"]
    if not reading.value or current.reason == "mixed-units":
        return
    if current.value and current.unit != reading.unit:
        item.update(
            excused=Reading(None, reason="mixed-units"),
            excused_case_ref=None,
            excused_row=None,
        )
    elif not current.value or reading.value > current.value:
        item.update(
            excused=reading, excused_case_ref=row["case_ref"], excused_row=row["row"]
        )


def _cases(study: ScreenStudy, selection: Object) -> list[Object]:
    groups: dict[str, Object] = {}
    totals: dict[tuple[str, str, str | None], Fraction] = defaultdict(Fraction)
    runs: dict[tuple[str, str, str | None], set[str]] = defaultdict(set)

    def population(row: Object) -> tuple[str, str, str | None]:
        timed = "run_index" in row["case_ref"]
        return _key(row["variant"]), row["weight_kind"], row["row"] if timed else None

    for row in _base_rows(
        study,
        selection,
        "case_summary",
        split=True,
        grouped_failures=False,
        case_readings=None,
    ):
        weight = row["weight"].value
        if not weight:
            continue
        variant = _key(row["variant"])
        kind = row["weight_kind"]
        key = population(row)
        totals[key] += weight
        runs[key].add(row["row"])
        loss = row["loss_share"]
        if loss.value is None:
            loss = row["lost"]
        path, offered = row["path"], row["offered"]
        row["path_share"] = (
            Reading(path.value / offered.value)
            if path.value is not None and offered.value and path.unit == offered.unit
            else Reading(None)
        )
        failed = row.pop("failed_set", None)
        if not failed and not row["failure_kinds"]:
            # Without a failure the planned work alone tells two networks apart.
            failed = [row["kind"]]
        timed = "run_index" in row["case_ref"]
        identity = _key(
            [
                variant,
                kind,
                failed,
                row["id"] if timed or failed is None or loss.value is None else None,
                loss.unit,
            ]
        )
        labels = row.get("kind_labels", {})
        if identity not in groups:
            groups[identity] = {
                **row,
                "id": identity,
                "case_count": 1,
                "name": row.get("name") or row["kind"],
            }
            if not timed and row["excused"].value:
                groups[identity].update(
                    excused_case_ref=row["case_ref"], excused_row=row["row"]
                )
            continue
        item = groups[identity]
        if not timed:
            _keep_most_excused(item, row)
        item["weight"] = Reading(item["weight"].value + weight)
        item["kind_labels"].update(labels)
        item["case_count"] += 1
        kinds = sorted(set(item["failure_kinds"]) | set(row["failure_kinds"]))
        item["failure_kinds"], item["kind"] = kinds, ", ".join(kinds) or item["kind"]
        typed = {_key(cause): cause for cause in (*item["causes"], *row["causes"])}
        item["causes"] = [typed[key] for key in sorted(typed)]
        current = (
            item["loss_share"].value
            if item["loss_share"].value is not None
            else item["lost"].value
        )
        # All draws count, and the loss and linked Case refer to the same worst draw.
        if loss.value is not None and (current is None or loss.value > current):
            for field in (
                "case_ref",
                "case",
                "row",
                "seed",
                "coordinates",
                "offered",
                "lost",
                "path",
                "path_share",
                "loss_share",
            ):
                item[field] = row[field]

    for item in groups.values():
        labels = item.pop("kind_labels", {})
        if labels:
            item.update(failure_label_fields(item["failure_kinds"], labels))
        weight = item["weight"]
        key = population(item)
        total = Reading(totals[key])
        item["runs"] = len(runs[key])
        if item["weight_kind"] == "occurrences":
            item.update(
                occurrences=weight,
                total_occurrences=total,
                chance=Reading(None),
            )
        else:
            item.update(
                occurrences=Reading(None),
                total_occurrences=Reading(None),
                chance=Reading(weight.value / total.value),
            )
    return list(groups.values())


@dataclass
class _Demand:
    offered: Fraction = Fraction()
    loss: Fraction = Fraction()
    hits: Fraction = Fraction()
    weight: Fraction = Fraction()
    worst: Object | None = None
    references: set[tuple[str, str]] = field(default_factory=set)
    units: set[Unit] = field(default_factory=set)
    kinds: set[str] = field(default_factory=set)

    def peak(self, row: Object | None) -> None:
        if (
            row is not None
            and row["most"].value is not None
            and (self.worst is None or row["most"].value > self.worst["most"].value)
        ):
            self.worst = row


def _run_demands(cases: Iterable[DemandCase]) -> dict[str, _Demand]:
    """Add up what each demand offers and loses over the weighted cases of one run.

    Cases that share one delivery, as those that do not differ from the control do,
    are added as one with all their weight.
    """
    alike: dict[tuple, tuple[DemandCase, list[Fraction]]] = {}
    for case in cases:
        base, unit, quantum, demands = case
        key = id(demands), unit, quantum, base["weight_kind"]
        alike.setdefault(key, (case, []))[1].append(base["weight"].value)
    found: dict[str, _Demand] = defaultdict(_Demand)
    peaks: dict[str, tuple[Fraction, DemandCase, Sequence[Any]]] = {}
    for case, weights in alike.values():
        base, unit, quantum, demands = case
        weight = sum(weights, Fraction())
        rate = weight * quantum
        for entry in demands:
            name, sender, receiver, offer, delivery = entry
            lost = offer - delivery
            demand = found[name]
            demand.weight += weight
            demand.offered += offer * rate
            if lost:
                demand.loss += lost * rate
            if lost > 0:
                demand.hits += weight
            most = lost * quantum
            if name not in peaks or most > peaks[name][0]:
                peaks[name] = most, case, entry
            demand.units.add(unit)
            demand.kinds.add(base["weight_kind"])
            demand.references.add((sender, receiver))
    for name, (_, (base, unit, quantum, _), entry) in peaks.items():
        (found[name].worst,) = _demand_rows([(base, unit, quantum, [entry])])
    return found


def _demands(
    study: ScreenStudy, selection: Object, load: LoadRun | None
) -> tuple[list[Object], Coverage | None]:
    totals: dict[str, Fraction] = defaultdict(Fraction)
    run_variants: dict[str, str] = {}
    variants: Object = {}
    readings: dict[str, list[tuple[Fraction, PartReading]]] = defaultdict(list)
    answered = PartReading(0)
    refused = PartReading(None, ReadingGap("calculation_failed"))

    def weighted_cases() -> Iterator[Object]:
        for case in _base_rows(
            study,
            selection,
            "demands",
            split=False,
            grouped_failures=False,
            case_readings=None,
        ):
            if weight := case["weight"].value:
                name = case["row"]
                totals[name] += weight
                if name not in run_variants:
                    variant = case["variant"]
                    key = _key(variant)
                    run_variants[name] = key
                    variants[key] = variant
                readings[run_variants[name]].append(
                    (weight, refused if case["failed"] else answered)
                )
                yield case

    grouped: dict[tuple[str, str], _Demand] = defaultdict(_Demand)
    measured = _demand_cases(weighted_cases(), study, load)
    for row_name, run_cases in groupby(measured, key=lambda case: case[0]["row"]):
        demands = _run_demands(run_cases)
        variant_key = run_variants[row_name]
        total = totals[row_name]
        for name, run in demands.items():
            group = grouped[variant_key, name]
            group.units.update(run.units)
            group.kinds.update(run.kinds)
            group.references.update(run.references)
            group.peak(run.worst)
            # A missing leaf can mean a missing measurement. Count a run only
            # when all its positive-weight cases measured this demand.
            if run.weight != total:
                continue
            group.offered += run.offered / total
            group.loss += run.loss / total
            group.hits += run.hits / total
            group.weight += 1

    runs = Counter(run_variants.values())
    coverage = {
        key: Coverage(*answered_cases(parts), "case") for key, parts in readings.items()
    }
    # Demands of a variant with the same ends are told apart by their names.
    pairs = Counter(
        (key, pair)
        for (key, _), group in grouped.items()
        for pair in group.references
        if len(group.references) == 1
    )
    rows = [
        _demand_view(
            name,
            variants[key],
            group,
            runs[key],
            coverage[key],
            study.snapshot,
            selection,
        )
        | {
            "label": name
            if any(pairs[key, pair] > 1 for pair in group.references)
            else None
        }
        for (key, name), group in grouped.items()
    ]
    total = sum(item.total for item in coverage.values())
    all_refused = total and all(item.used == 0 for item in coverage.values())
    return rows, Coverage(0, total, "case") if all_refused else None


def _demand_view(
    name: str,
    variant: object,
    group: _Demand,
    runs: int,
    coverage: Coverage,
    snapshot: str,
    selection: Object,
) -> Object:
    unit = next(iter(group.units)) if len(group.units) == 1 else None
    mixed_units = len(group.units) > 1
    mixed_kinds = len(group.kinds) > 1
    used = int(group.weight)
    count = (used, runs) if used != runs else None

    def mean(amount: Fraction, unit: Unit, reason: str | None = None) -> Reading:
        return Reading(
            amount / used if used and reason is None else None,
            unit,
            reason or (None if used else "no-measured-draws"),
            recording=count,
            recording_unit="runs",
        )

    sender, receiver = (
        next(iter(group.references)) if len(group.references) == 1 else (None, None)
    )
    reason = (
        "mixed-units" if mixed_units else "mixed-weight-kinds" if mixed_kinds else None
    )
    worst = None if mixed_units else group.worst
    most = (
        worst["most"]
        if worst is not None
        else Reading(None, reason="mixed-units" if mixed_units else None)
    )
    if worst is not None:
        most = replace(
            most, coverage=coverage, bound=None if coverage.complete else "at_least"
        )
    return {
        "id": _key([variant, name]),
        "demand": name,
        "variant": variant,
        "from": sender,
        "to": receiver,
        "offered": mean(group.offered, unit, reason),
        "loss_probability": mean(
            group.hits, None, "mixed-weight-kinds" if mixed_kinds else None
        ),
        "most": most,
        "most_case_ref": None if worst is None else worst["case_ref"],
        "most_case": None
        if worst is None
        else {
            "affected": worst["affected"],
            "kind": worst["kind"],
            "failure_label": worst.get("failure_label"),
            "seed": worst["seed"],
            "row": worst["row"],
            "offered": worst["offered"].view(),
        },
        "loss": mean(group.loss, unit, reason),
        "runs": runs_view(used, runs),
        "table_query": {
            "table": "demands",
            "snapshot": snapshot,
            "selection": only_variant(selection, variant),
            "filters": [_equal_to("demand", name)],
        },
    }


def _csv_coordinates(
    study: ScreenStudy, selection: Object, axis: str | None
) -> tuple[tuple[Column, ...], dict[str, Object]]:
    names = tuple(study.coordinate_names(axis))
    values: dict[str, dict[str, Object]] = defaultdict(lambda: defaultdict(dict))
    for _, _, coordinates, variant, _ in study.selected_rows(selection, axis):
        point = values[_key(variant)]
        for name in names:
            value = coordinates.get(name)
            point[name][_key(value)] = value
    return tuple(Column(_COORDINATE + name, name) for name in names), {
        variant: {
            _COORDINATE + name: next(iter(choices.values()))
            for name, choices in point.items()
            if len(choices) == 1
        }
        for variant, point in values.items()
    }


def _source_row(row: Object) -> str:
    """The run that a row shows, or that its largest loss is of. Empty without one."""
    return row["row"] if "row" in row else (row["most_case"] or {}).get("row", "")


def _failed_elements(causes: Sequence[Object]) -> list[Object]:
    elements = (
        {"element": cause["element"], "effect": cause["effect"]} for cause in causes
    )
    distinct = {_key(element): element for element in elements}
    return [distinct[key] for key in sorted(distinct)]


def study_table(
    study: ScreenStudy,
    selection: Object,
    table: str,
    filters: Sequence[Object],
    sort: Sequence[Object],
    cursor: str | None,
    limit: int,
    format: str,
    load: LoadRun | None,
    csv_missing: list[Object] | None,
) -> str | Object:
    if type(limit) is not int or not 1 <= limit <= 500:
        raise ValueError("Choose a page size from 1 to 500")
    if format not in {"json", "csv"}:
        raise ValueError("Use JSON or CSV table format")
    selection, options = study.observation_selection(selection)
    axis = study.axis(selection.get("axis"))
    timed = False
    coverage = None
    if table == "case_summary":
        rows = _cases(study, selection)
        layout, default_order = _CASES, ("loss_share", "desc")
        timed = any("run_index" in row["case_ref"] for row in rows)
        if timed:
            layout += (
                Column("excused_volume", "Excused volume", "metric"),
                Column("row", "Run"),
                Column("seed", "Seed"),
                Column(
                    "loss_during",
                    "Lost during convergence",
                    "metric",
                    display="percent",
                ),
                Column(
                    "loss_after", "Lost after convergence", "metric", display="percent"
                ),
                Column(
                    "loss_simulated",
                    "Lost traffic at simulation end",
                    "metric",
                    display="percent",
                ),
                Column(
                    "loss_at_end",
                    "Final loss, even without convergence",
                    "metric",
                    display="percent",
                ),
                Column("complete", "Complete"),
                Column("loss_bound", "Loss bound"),
                Column("time_status", "Reason"),
                Column("time_coverage", "Covered start / end / horizon"),
            )
        else:
            layout += (Column("excused", "Most traffic excused in one case", "metric"),)
    elif table == "demand_summary":
        rows, coverage = _demands(study, selection, load)
        layout, default_order = _DEMANDS, ("loss", "desc")
    else:
        rows, layout, default_order = (
            equipment_rows(study, selection),
            _EQUIPMENT,
            ("name", "asc"),
        )
    variants = study.variant_names(axis)
    points = study.points(selection, axis)
    point_names = point_labels(points)
    planned_runs = study.planned_runs(selection, axis, baseline=False)
    columns = tuple(
        column for column in layout if column.key != "variant" or len(variants) > 1
    )
    fields = [column.view(rows) for column in columns]
    keys = {column.key for column in columns}
    if any(
        item.get("key") not in keys or item.get("order", "asc") not in {"asc", "desc"}
        for item in sort
    ):
        raise ValueError("Choose a column and sort order in this study table")
    key, direction = default_order
    order = list(sort) or [{"key": key, "order": direction}]
    filter_fields = (
        [*fields, {"key": "failure_label", "label": "Kind of failure"}]
        if table == "case_summary"
        else fields
    )
    asked = _parse_filters(study, filters, filter_fields)
    source_rows = rows
    available = len(source_rows)
    rows = [
        row for row in source_rows if all(_predicate(row, clause) for clause in asked)
    ]
    for item in reversed(order):
        key = item["key"]
        rows.sort(
            key=lambda row: _sort_value(row.get(key)),
            reverse=item.get("order") == "desc",
        )
        rows.sort(key=lambda row: _sort_value(row.get(key))[0])
        if timed and key in {"lost", "loss_share"}:
            rows.sort(key=lambda row: row.get("complete") is False)

    runs = table_runs(study, selection)
    partial = runs["used"] < runs["planned"]
    if format == "csv":
        if partial and csv_missing is not None:
            csv_missing.append(
                {
                    "row": "Study",
                    "reason": "records-incomplete",
                    "message": f"The table has {runs['used']} of {runs['planned']} runs.",
                }
            )
        exported = [{**row, "variant": variants[_key(row["variant"])]} for row in rows]
        fixed_header = table != "equipment_summary"
        if fixed_header:
            axes, coordinates = _csv_coordinates(study, selection, axis)
            if timed:
                axes = tuple(
                    column for column in axes if column.key != _COORDINATE + "seed"
                )
            identifiers = (
                (Column("failed_elements", "Exact failed elements"),)
                if table == "case_summary"
                else ()
            )
            columns = (
                layout[0],
                *identifiers,
                layout[1],
                Column("question", "Question"),
                Column("study", "Failure study"),
                *axes,
                Column("runs", "Runs"),
                *layout[2:],
            )
            if table == "case_summary" and not timed:
                columns += (
                    Column("excused_case", "Case with most traffic excused"),
                    Column("excused_row", "Run with most traffic excused"),
                )
            question = selection.get("question")
            failures = {
                option["study"] for option in options if option["question"] == question
            }
            failure_study = selection.get(
                "study", next(iter(failures)) if len(failures) == 1 else None
            )
            # The largest loss is of one run, where the variant has several.
            largest = "most" if table == "demand_summary" else "loss_share"
            if not timed:
                columns += (Column(f"{largest} point", ""),)
            for row, item in zip(rows, exported, strict=True):
                if not timed:
                    item[f"{largest} point"] = point_names.get(_source_row(row)) or None
                variant = _key(row["variant"])
                item.update(
                    coordinates.get(variant, {}),
                    question=question,
                    study=failure_study,
                    runs=row["runs"]
                    if table == "case_summary"
                    else row["runs"]["used"],
                )
                if timed and "run_index" in row["case_ref"]:
                    item.update(
                        {
                            column.key: row["coordinates"].get(
                                column.key.removeprefix(_COORDINATE)
                            )
                            for column in axes
                        }
                    )
                if (
                    table == "case_summary"
                    and (causes := row.get("causes")) is not None
                ):
                    item["failed_elements"] = _failed_elements(causes)
                if ref := row.get("excused_case_ref"):
                    item["excused_case"] = ref["case_index"]
        else:
            metric = "power" if selection.get("cost_metric") == "power" else "cost"
            planned = {
                name: entry for name, _, entry, _, _ in study.selected_rows({}, axis)
            }
            names = dict.fromkeys(name for entry in planned.values() for name in entry)
            columns = (
                *layout[:2],
                *(Column(_COORDINATE + name, name) for name in names),
                *layout[2:-1],
                Column(metric, layout[-1].label, "metric"),
            )
            for item in exported:
                item[metric] = item["value"]
                item.update(
                    {
                        _COORDINATE + name: value
                        for name, value in planned[item["row"]].items()
                    }
                )
        return _csv(
            exported,
            columns,
            source_rows if fixed_header else rows,
            None,
            fixed_header=fixed_header,
            demand_metrics=table == "demand_summary",
            coordinates=coordinate_names(study, axis),
            column_names={
                "value": "power" if selection.get("cost_metric") == "power" else "cost",
            }
            if table == "equipment_summary"
            else {"excused": "excused_in_one_case"}
            if table == "case_summary"
            else None,
        )
    tag = sha256(
        _key([study.snapshot, selection, table, filters, order]).encode()
    ).hexdigest()
    offset = page_start(
        cursor or None, tag, "This cursor belongs to another table selection"
    )
    stop = offset + limit
    page = rows[offset:stop]
    horizons = {row.get("loss_horizon") for row in rows} if timed else set()
    horizon = next(iter(horizons)) if len(horizons) == 1 else None
    excused_column = "excused_volume" if timed else "excused"
    has_excused = table == "case_summary" and any(
        reading.value or reading.reason == "mixed-units"
        for row in rows
        if (reading := row.get(excused_column)) is not None
    )
    if table in {"case_summary", "demand_summary"}:
        _loss_bars(page, rows, "loss_share" if table == "case_summary" else "loss")
    if available or table == "case_summary":
        reason = {}
    elif coverage:
        reason = dict(_reading_reason("solver-refused"))
    elif table == "demand_summary" and any(
        obs.ref.timed for *_, obs in study.select(selection, axis)
    ):
        reason = dict(_reading_reason("placement-required"))
    else:
        reason = dict(_reading_reason("readings-unavailable", scope="table"))

    def wire(row: Object) -> Object:
        result = {
            **_wire(row, {"variant": variants}),
            "variant_key": _key(row["variant"]),
        }
        if point := point_names.get(_source_row(row)):
            result["point"] = point
        if (source := row.get("excused_row")) and (point := point_names.get(source)):
            result["excused_point"] = point
        if table == "case_summary":
            result["runs_planned"] = planned_runs[_key(row["variant"])]
        if stop := row.get("time_stop"):
            result["time_status_detail"] = _stop_reason(stop["reason"])
        elif row.get("time_status") and (reading := row.get("lost")) and reading.reason:
            result["time_status_detail"] = _reading_reason(reading.reason)
        return result

    return dict(
        table=table,
        snapshot=study.snapshot,
        selection=selection,
        axis=axis,
        # What the rows of one variant are, for a number that all of them give together.
        point_label=points_word(points.values()),
        progress=study.progress,
        status="partial" if partial else "ready" if available else "unavailable",
        runs=runs,
        columns=fields,
        **({"has_excused": has_excused} if table == "case_summary" else {}),
        sort=order,
        filters=asked,
        available=available,
        rows=[wire(row) for row in page],
        total=len(rows),
        offset=offset,
        previous=f"{tag}:{max(0, offset - limit)}" if offset else None,
        next=f"{tag}:{stop}" if stop < len(rows) else None,
        **({"loss_horizon": horizon.view()} if horizon else {}),
        **({"row_coverage": coverage.view()} if coverage else {}),
        **reason,
    )
