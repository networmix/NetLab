"""The Tables screen: filters, sums and pages of rows, for Python, JSON and CSV."""

from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache, partial
from hashlib import sha256
from io import StringIO
from itertools import chain, repeat
from statistics import median
from typing import Any, cast

from ._combined import PartReading, ReadingGap, combine_readings
from ._link_label import link_label
from ._order import by_address, by_number, by_value
from ._screen_data import (
    _READING_REASONS,
    DISPLAY,
    METRICS,
    Coverage,
    Object,
    Observation,
    Reading,
    Unit,
    _reading_reason,
    demand_address,
    demand_units,
    runs_view,
    time_part,
)
from ._screen_groups import (
    caption,
    cause_address,
    cause_label,
    combination_groups,
    combinations,
    distinct_labels,
    failure_label_fields,
    failure_rule_labels,
)
from ._screen_study import (
    OPERATORS,
    ScreenConflict,
    ScreenStudy,
    _compare_reading,
    _group_facts,
    _key,
    _loss_reading,
    page_start,
    screen_title,
    variant_label,
    variant_names,
)
from .results import Quantity, Run

LoadRun = Callable[[str], Run]
Loads = Callable[[set[str]], Mapping[str, Object]]
DemandCase = tuple[Object, Unit, Fraction, Sequence[Sequence[Any]]]
_COORDINATE = "coordinate:"
_FILTER_CHOICES = 20
_FILTER_DECIMAL = re.compile(
    r"[+-]?(?:\d+(?:\.(\d*))?|\.(\d+))(?:[eE]([+-]?\d+))?[%×]?"
)
_FILTER_STATES = {
    "–",
    *(reason.casefold() for reason in _READING_REASONS),
    *(state.casefold() for state, _ in _READING_REASONS.values()),
}
_EARLY_COLUMNS = ("case", "row", "delivery", "area", "loss", "p99", "scale")


def _run_dimension(key: str) -> bool:
    return key.startswith(_COORDINATE) or key in {
        "row",
        "seed",
        "variant",
        "weight_kind",
    }


_SUMMARY_STATES = {
    "count": "Count",
    "sum": "Sum",
    "max": "Maximum",
    "mean": "Mean",
    "weighted_mean": "Weighted mean",
    "mean_per_run": "Mean across runs",
    "median": "Median",
}


def _summary_label(aggregate: str, kinds: set[str | None]) -> str | None:
    bases: dict[frozenset[str | None], str] = {
        frozenset({"chance"}): "case probabilities",
        frozenset({"occurrences"}): "draw counts",
    }
    basis = bases.get(frozenset(kinds), "case probabilities or draw counts")
    return {
        "count": "count of runs",
        "sum": f"sum of {basis}",
        "max": "maximum",
        "mean": "arithmetic mean across run rows",
        "weighted_mean": f"weighted mean by {basis}",
        "mean_per_run": f"mean across runs, weighted within each run by {basis}",
        "median": "median across rows",
    }.get(aggregate)


def _units_in(rows: Sequence[Object], key: str) -> set[Unit]:
    return {
        reading.unit
        for row in rows
        if isinstance(reading := row.get(key), Reading)
        and (reading.value is not None or reading.unit is not None)
    }


@dataclass(frozen=True, slots=True)
class Column:
    key: str
    label: str
    kind: str = "dimension"
    aggregate: str | None = None
    display: str | None = None
    pivot: Object | None = None
    groupable: bool = True
    source_metric: str | None = None

    def view(self, rows: Sequence[Object]) -> Object:
        units = _units_in(rows, self.key)
        p99 = (self.source_metric or self.key) == "p99"
        if p99:
            reducer = "maximum across cases"
        elif self.aggregate:
            kinds = {row.get("weight_kind") for row in rows}
            reducer = _summary_label(self.aggregate, kinds)
        else:
            reducer = None
        return dict(
            key=self.key,
            label=self.label,
            kind=self.kind,
            unit=next(iter(units)) if len(units) == 1 else None,
            aggregate=self.aggregate,
            summary_label=reducer,
            summary_state=_SUMMARY_STATES.get("max" if p99 else self.aggregate or ""),
            **({"mixed_units": True} if len(units) > 1 else {}),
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
                    "filters": [_equal_to(self.pivot["key"], self.pivot["value"])],
                }
                if self.pivot is not None
                else {}
            ),
        )


_DIMENSIONS = (
    Column("variant", "Variant"),
    Column("seed", "Seed"),
    Column("kind", "Failure"),
    Column("failed", "Error", groupable=False),
    Column("case", "Case", groupable=False),
    Column("affected", "Failed elements", groupable=False),
)
_FAILURE_GROUP = Column("failure_group", "Failure group")
_WEIGHT_KIND = Column("weight_kind", "Probability or count")
_WEIGHT = Column("weight", "Weight", "metric", "sum")
_WEIGHT_COLUMNS = {"weight", "hit"}
_DEMAND_DIMENSIONS = {"demand", "from", "to"}
_METRICS = tuple(
    Column(key, label, "metric", "max" if key == "p99" else "weighted_mean")
    for key, label in METRICS.items()
)
_COLUMNS = {
    "cases": (
        *_DIMENSIONS,
        _WEIGHT,
        *_METRICS,
        Column("lost", "Lost", "metric", "weighted_mean"),
        Column("path", "No path", "metric", "weighted_mean"),
        Column("excused", "Excused traffic", "metric", "weighted_mean"),
    ),
    "runs": (
        *_DIMENSIONS[:2],
        _WEIGHT,
        Column("offered", "Offered", "metric", "mean"),
        Column("area", "Delivered", "metric", "mean", "percent"),
        Column("loss", "Loss", "metric", "weighted_mean"),
        Column("capex", "CAPEX", "metric", "mean"),
        Column("nodes", "Nodes", "metric", "mean"),
    ),
    "demands": (
        *_DIMENSIONS,
        Column("demand", "Demand"),
        Column("from", "From"),
        Column("to", "To"),
        Column("hit", "Cases with lost traffic", "metric", "sum"),
        Column("most", "Most lost", "metric", "max"),
        Column("seen", "Runs", "metric", "count"),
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
        Column("from", "From"),
        Column("to", "To"),
        Column("load", "Load", "metric", "max"),
        Column("capacity", "Open capacity", "metric", "max"),
        Column("utilization", "Utilization", "metric", "max", "percent"),
    ),
    "cost": (
        _DIMENSIONS[0],
        _DIMENSIONS[1],
        Column("item", "Part"),
        Column("link_kind", "Link kind"),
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


def _equal_to(key: str, value: Any) -> Object:
    """A filter for one value. A coordinate has its type as text: JSON loses 20.0."""
    clause: Object = dict(key=key, op="eq", value=value)
    if key == "variant" or key.startswith(_COORDINATE):
        clause["typed"] = _key(value)
    return clause


def _parse_filters(
    study: ScreenStudy,
    filters: Sequence[Object],
    columns: Sequence[Object],
    *,
    cell_text: bool = False,
) -> list[Object]:
    from netlab_model import fraction_text, read_fraction

    fields = {column["key"]: column for column in columns}
    fields.update(
        row={"label": "Run"},
        healthy={"label": "Without failures"},
        failure_kinds={"label": "Failure"},
        weight_kind={"label": _WEIGHT_KIND.label},
        failure_group_alone={"label": "Failure group alone"},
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
            nested = _parse_filters(study, item["any"], columns, cell_text=cell_text)
            parsed.append(
                {"any": nested, "text": " or ".join(part["text"] for part in nested)}
            )
            continue
        key = item.get("key")
        if not isinstance(key, str) or key not in fields:
            raise study.missing(f"{key}: unknown table column")
        if "typed" in item:
            try:
                item = {**item, "value": json.loads(item["typed"])}
            except ValueError as error:
                raise ValueError(f"{key}: typed needs the JSON of a value") from error
        column = fields[key]
        if column.get("mixed_units"):
            raise ValueError(
                f"{column['label']}: cannot filter readings with different units"
            )
        if "text" not in item or "op" in item:
            if item.get("op") not in (*OPERATORS, "contains") or "value" not in item:
                raise ValueError(f"{key}: choose a known operator and value")
            value = item["value"]
            shown = _filter_text(value, column.get("display"))
            text = item.get("text") or _operator_text(item["op"], shown)
            parsed.append({**item, "text": text, "label": column["label"]})
            continue
        if not isinstance(item["text"], str) or not item["text"].strip():
            raise ValueError(f"{key}: enter a filter value")
        original = item["text"]
        text = original.strip()
        if cell_text and key != "failure_group":
            if (key == "variant" or key.startswith(_COORDINATE)) and text.startswith(
                "="
            ):
                try:
                    value = json.loads(text[1:].strip())
                except ValueError:
                    pass
                else:
                    parsed.append(
                        {
                            **_equal_to(key, value),
                            "text": original,
                            "label": column["label"],
                        }
                    )
                    continue
            parsed.append({"key": key, "text": original, "label": column["label"]})
            continue
        if cell_text and text in {"–", "=–", "= –"}:
            parsed.append({**item, "op": "eq", "value": None, "label": column["label"]})
            continue
        op = next(
            (
                (operator, text[len(prefix) :].strip())
                for prefix, operator in operators
                if text.startswith(prefix)
            ),
            None,
        )
        if column.get("kind") == "metric":
            operator, text = op or ("eq", text)
            try:
                suffixed = text.endswith("%")
                value = read_fraction(text.removesuffix("%").removesuffix("×").strip())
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
                    value={"exact": fraction_text(value), "unit": column["unit"]},
                )
            )
        else:
            operator, text = op or ("contains", text)
            if key.startswith(_COORDINATE):
                try:
                    text = json.loads(text)
                except ValueError:
                    pass
                else:
                    operator = op[0] if op else "eq"
            elif key in {"seed", "case"} and (operator != "contains"):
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
                    **(
                        {"typed": _key(text)}
                        if key == "variant" or key.startswith(_COORDINATE)
                        else {}
                    ),
                )
            )
    return parsed


def _filter_text(value: Any, display: str | None) -> str:
    from netlab_model import read_fraction

    if isinstance(value, dict) and "exact" in value:
        from .views import _number

        amount = read_fraction(value["exact"])
        return (
            _number(amount * 100) + "%"
            if display == "percent"
            else _number(amount) + ("×" if display == "ratio" else "")
        )
    if value is None:
        return "Cause not recorded"
    if isinstance(value, list):
        return " + ".join(map(str, value)) or "Nothing failed"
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


def _group_labels(rows: Sequence[Object], facts: Object) -> dict[str, str]:
    labels = {
        key: label for row in rows for key, label in row["_failure_groups"].items()
    }
    labels.update({key: caption(facts[key]) for key in labels.keys() & facts.keys()})
    counts = Counter(labels.values())
    for key, label in labels.items():
        if counts[label] == 1 or key not in facts:
            continue
        members = facts[key]["members"]
        addresses = set()
        for member in members.values():
            cause = member["cause"]
            element = cause["element"]
            addresses.add(
                element["link"]
                if isinstance(element, dict) and "link" in element
                else cause_address(cause)
            )
        labels[key] = f"{label} · {', '.join(sorted(addresses))}"
    return distinct_labels(dict(sorted(labels.items())))


def _label_group_filters(filters: Sequence[Object], names: Mapping[str, str]) -> None:
    for item in filters:
        if "any" in item:
            _label_group_filters(item["any"], names)
            item["text"] = " or ".join(part["text"] for part in item["any"])
        elif item.get("key") == "failure_group" and isinstance(
            value := item["value"], str
        ):
            if value in names:
                item["text"] = _operator_text(item["op"], names[value])
            elif item["op"] == "contains":
                exact = [
                    key
                    for key, label in names.items()
                    if label.casefold() == value.casefold()
                ]
                if len(exact) == 1:
                    item.update(
                        op="eq",
                        value=exact[0],
                        text=_operator_text("eq", names[exact[0]]),
                    )


def _names_group(expression: Mapping[str, Any], key: str, label: str) -> bool:
    """Whether a filter means a group, by its key, its label or a part of it."""
    value = expression["value"]
    if expression["op"] == "contains":
        return value.casefold() in label.casefold()
    return value in (key, label)


def _predicate(
    row: Object,
    expression: Mapping[str, Any],
    *,
    shown: Callable[[Object, Mapping[str, Any]], bool] | None = None,
) -> bool:
    from netlab_model import read_fraction

    if "any" in expression:
        return any(_predicate(row, clause, shown=shown) for clause in expression["any"])
    if shown is not None and "op" not in expression:
        return shown(row, expression)
    key, op, expected = expression["key"], expression["op"], expression["value"]
    if key not in row:
        return False
    actual = row[key]
    if key == "failure_group":
        if op not in {"eq", "ne", "contains"}:
            raise ValueError("Choose =, ≠ or a substring for a failure group")
        groups = row["_failure_groups"]
        has_group = (
            any(_names_group(expression, *group) for group in groups.items())
            if isinstance(expected, str)
            else (expected is None and not groups)
        )
        return has_group if op != "ne" else not has_group
    if op == "contains":
        return (
            isinstance(actual, str)
            and isinstance(expected, str)
            and expected.casefold() in actual.casefold()
        )
    lower_bound = isinstance(actual, Reading) and actual.bound == "at_least"
    if key == "loss" and "_loss_reading" in row:
        actual, lower_bound = row["_loss_reading"]
        if actual is None:
            return False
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
            raise ValueError(
                f"{expression.get('label', key)}: the filter and reading use different units"
            )
        return (
            _compare_reading(
                actual.value,
                op,
                read_fraction(expected["exact"]),
                lower_bound=lower_bound,
            )
            is True
        )
    if op in ("eq", "ne"):
        return OPERATORS[op](_key(actual), _key(expected))
    if type(actual) is not type(expected) or not isinstance(actual, (int, float, str)):
        raise ValueError(f"{key} needs a comparable filter value")
    return OPERATORS[op](actual, expected)


def _cell_name(value: Any) -> str:
    if value is None:
        return "–"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, list):
        return ", ".join(map(_cell_name, value)) or "–"
    return str(value)


def _table_cell_text(
    row: Mapping[str, Any], column: Object, names: Mapping[str, Mapping[str, str]]
) -> str:
    key = column["key"]
    value = row.get(key)
    if key in names and (label := names[key].get(_key(value))) is not None:
        return label
    return _cell_name(value)


def _shown_matcher(
    study: ScreenStudy,
    columns: Sequence[Object],
    names: Mapping[str, Mapping[str, str]],
    filters: Sequence[Object],
) -> Callable[[Object, Mapping[str, Any]], bool]:
    from netlab_model import read_fraction

    from .views import _unit_text

    fields = {column["key"]: column for column in columns}

    @lru_cache(maxsize=256)
    def parse(key: str, text: str) -> Object:
        (clause,) = _parse_filters(study, [{"key": key, "text": text}], columns)
        return clause

    @lru_cache(maxsize=256)
    def reading_filter(
        key: str, original: str, unit: Unit
    ) -> tuple[Object, tuple[Fraction, Fraction] | None, bool]:
        text = original.replace("−", "-").replace(",", "").replace(" ", "")
        if unit is not None:
            text = text.removesuffix(f" {_unit_text(unit)}")
        text = text.replace("≤", "<=").replace("≥", ">=").replace("≠", "!=")
        minimum = text.casefold().startswith("at least ")
        if minimum:
            text = text[len("at least ") :].strip()
        try:
            clause = parse(key, text)
        except ValueError as error:
            parts = text.lstrip("<>!= ").split(maxsplit=1)
            if (
                len(parts) == 2
                and _FILTER_DECIMAL.fullmatch(parts[0])
                and not parts[1].startswith(("/", "%", "×"))
            ):
                raise ValueError(
                    f"{fields[key]['label']}: the filter and reading use different units"
                ) from error
            raise
        exact = {**clause, "value": {**clause["value"], "unit": unit}}
        precision = _FILTER_DECIMAL.fullmatch(text.replace("_", ""))
        if precision is None:
            return exact, None, minimum
        center = read_fraction(exact["value"]["exact"])
        percent = fields[key]["display"] == "percent" or text.endswith("%")
        # Zero and a full share describe exact endpoints, independent of written precision.
        if center == 0 or (percent and center == 1):
            return exact, (center, Fraction(0)), minimum
        whole_places, fraction_places, exponent = precision.groups()
        power = int(exponent or "0") - len(whole_places or fraction_places or "")
        if percent:
            power -= 2
        step = Fraction(10) ** power
        return exact, (center, step), minimum

    def dimension_text(key: str, text: str) -> str:
        if key == "case" and not text.startswith(("<", ">", "!", "=")):
            return f"={text}"
        return text

    for expression in _filter_leaves(filters):
        if "op" in expression:
            continue
        key, text = expression["key"], expression["text"].strip()
        column = fields.get(key, {})
        if column.get("kind") == "metric":
            if text.casefold() not in _FILTER_STATES:
                reading_filter(key, text, column["unit"])
        elif key in {"seed", "case"} and text.removeprefix("=").strip() != "–":
            parse(key, dimension_text(key, text))

    def matches(row: Object, expression: Mapping[str, Any]) -> bool:
        key, text = expression["key"], expression["text"].strip()
        column = fields.get(key, {"key": key})
        actual = row.get(key)
        if column.get("kind") == "metric":
            if actual is None:
                return text == "–"
            if actual.value is None:
                reason = actual.reason or "reading-unavailable"
                return text.casefold() in {
                    reason,
                    _reading_reason(reason)["state"].casefold(),
                }
            if text.casefold() in _FILTER_STATES:
                return False
            clause, rounded, minimum = reading_filter(key, text, actual.unit)
            if minimum and actual.bound != "at_least":
                return False
            if rounded is None:
                return _predicate(row, clause)
            center, step = rounded
            if not step:
                return actual.value == center
            if actual.bound == "at_least":
                return center <= actual.value < center + step
            half = step / 2
            # Rounding to nearest takes a tie away from zero.
            distance = actual.value - center
            return abs(distance) < half or (
                abs(distance) == half and distance * center < 0
            )
        display = _table_cell_text(row, column, names).casefold()
        if text.casefold() == display:
            return True
        if text.startswith("=") and text[1:].strip().casefold() == display:
            return True
        if not text.startswith(("<", ">", "!", "=")):
            if isinstance(actual, (str, dict)) and text.casefold() in display:
                return True
        if key in {"seed", "case"} and text.removeprefix("=").strip() == "–":
            return False
        return _predicate(row, parse(key, dimension_text(key, text)))

    return matches


def _filter_leaves(filters: Sequence[Object]) -> Iterable[Object]:
    for item in filters:
        if "any" in item:
            yield from _filter_leaves(item["any"])
        else:
            yield item


def _named_failure_filters(
    filters: Sequence[Object], observations: Iterable[Observation]
) -> Sequence[Object]:
    def text_name(item: Object) -> str:
        text = item.get("text")
        return (
            text.strip()
            if item.get("key") == "kind" and "op" not in item and isinstance(text, str)
            else ""
        )

    searches = {
        text.casefold() for item in _filter_leaves(filters) if (text := text_name(item))
    }
    if not searches:
        return filters
    # A combined caption can also describe alternatives. Only recorded combinations
    # pick the cause filter. Each rule name is already part of its combination text.
    names = {
        " + ".join(kinds).casefold()
        for observation in observations
        if observation.causes
        for _, kinds, _, _ in combinations(observation)
    }
    matching = {text for text in searches if any(text in name for name in names)}

    def typed(item: Object) -> Object:
        if "any" in item:
            return {**item, "any": [typed(part) for part in item["any"]]}
        text = text_name(item)
        if text.casefold() in matching:
            return {**item, "op": "contains", "value": text}
        return item

    return [typed(item) for item in filters]


def _special_filters(filters: Sequence[Object], *, cell_text: bool = False) -> bool:
    return any(
        "any" in item
        and _special_filters(item["any"], cell_text=cell_text)
        or item.get("key") in {"failure_kinds", "failure_group", "failure_group_alone"}
        or item.get("key") == "kind"
        and (not cell_text or "op" in item or item.get("text", "").startswith("="))
        for item in filters
    )


def _affected(causes: Sequence[Object]) -> list[str]:
    addresses = set()
    for cause in causes:
        element = cause["element"]
        if isinstance(element, str):
            addresses.add(element)
        else:
            addresses.update(
                value for value in element.values() if isinstance(value, str)
            )
    return sorted(addresses, key=by_number)


def _base_rows(
    study: ScreenStudy,
    selection: Object,
    table: str,
    *,
    split: bool,
    grouped_failures: bool,
    case_readings: set[str] | None,
) -> Iterable[Object]:
    from netlab_model import fraction_text, read_fraction

    from ._view_summary import calm_name

    for row, variant, seed, observation in study.select(
        selection, study.axis(selection.get("axis"))
    ):
        ref = observation.ref
        if (
            ref.timed and table in {"cases", "demands", "link_loads"}
        ) or observation.basis == "control":
            continue
        if case_readings is not None:
            case_readings.update(observation.readings)
        address = [row.row, ref.question, ref.study_index, ref.index]
        row_id = _key(address)
        base: Object = dict(
            id=row_id,
            variant=variant,
            seed=seed,
            case=ref.index,
            case_ref=ref.view(),
            row=row.row,
            healthy=observation.healthy,
            weight_kind=observation.weight_kind,
            weight=Reading(observation.weight),
            coordinates=dict(row.coordinates),
        )
        if observation.several_events:
            base["several_events"] = True
        base["failed"] = observation.failure
        base["affected"] = _affected(observation.causes)
        kinds = sorted({cause["failure"] for cause in observation.causes})
        base["kind"] = " + ".join(kinds) or (
            calm_name(observation.state)
            if observation.healthy or observation.cause_weights is not None
            else "Cause not recorded"
        )
        unavailable = Reading(
            None,
            reason="solver-refused"
            if observation.failure
            else None
            if ref.timed or "loss" in observation.readings
            else "placement-unavailable",
        )
        base["lost"] = observation.readings.get("loss", unavailable)
        base["path"] = observation.readings.get("path", unavailable)
        base["offered"] = observation.readings.get("offered_rate", unavailable)
        base["nodes"] = (
            Reading(Fraction(row.nodes)) if row.nodes is not None else Reading(None)
        )
        if "max_concurrent" in observation.readings:
            base["max_concurrent"] = observation.readings["max_concurrent"]
        unavailable_metric = (
            unavailable
            if observation.failure
            else Reading(None, reason="placement-unavailable")
        )
        for key in METRICS:
            base[key] = observation.readings.get(key, unavailable_metric)
        if ref.timed and table in {"runs", "case_summary"}:
            loss, lower_bound = _loss_reading(observation)
            base["_loss_reading"] = loss, lower_bound
            if table == "runs" and lower_bound:
                base["recorded_loss"] = loss
        if table == "cases" and observation.in_time is not None:
            base["in_time"] = observation.in_time
        if table in {"cases", "case_summary"}:
            key = "excused_volume" if ref.timed else "excused"
            base[key] = observation.readings.get(key, unavailable)
        if table == "case_summary":
            delivery = base["delivery"]
            base["loss_share"] = (
                observation.readings.get("loss_share", Reading(None))
                if ref.timed
                else Reading(1 - delivery.value)
                if delivery.value is not None
                else delivery
            )
            if ref.timed:
                if horizon := base["loss"].horizon:
                    amount, unit = horizon.split(maxsplit=1)
                    base["loss_horizon"] = Reading(read_fraction(amount), unit)
                part, reason = time_part(observation, "loss")
                measured = combine_readings("sum", [part])
                base["complete"] = measured.complete
                base["loss_bound"] = measured.bound
                volume = measured.value
                if isinstance(volume, Quantity):
                    base["lost"] = Reading(volume.amount, volume.unit)
                elif reason is not None:
                    base["lost"] = Reading(None, reason=reason)
                base.update(
                    (key, observation.readings[key])
                    for key in (
                        "loss_during",
                        "loss_after",
                        "loss_simulated",
                        "loss_at_end",
                    )
                    if key in observation.readings
                )
                if (stop := observation.time_stop) is not None:
                    base["time_status"] = stop["reason"]
                    base["time_stop"] = stop
                    base["time_coverage"] = " / ".join(
                        f"{fraction_text(read_fraction(stop[key]['exact']))} {stop[key]['unit']}"
                        for key in ("start", "end", "horizon")
                    )
                elif reason is not None:
                    base["time_status"] = base["lost"].omission_message() or str(
                        part.gap
                    )
        if table == "demands" and not grouped_failures:
            groups = combination_groups(
                observation, tuple(range(len(observation.causes)))
            )
            if len(groups) == 1:
                base["failure_group"] = next(iter(groups))
            if not split:
                base.update(
                    failure_label_fields(
                        kinds,
                        failure_rule_labels(observation.causes, row.failure_kind_facts),
                    )
                )
        if not split:
            yield base
            continue
        if grouped_failures:
            base.update(
                failure_group=None, _failure_groups={}, failure_group_alone=None
            )
        weights = observation.cause_weights
        if weights is None:
            yield {**base, "kind": "Cause not recorded", "failure_kinds": None}
            continue
        if not weights:
            yield {**base, "failure_kinds": []}
            continue
        for indices, kinds, combination, weight in combinations(observation):
            causes = [observation.causes[index] for index in indices]
            group_fields: Object = {}
            if table == "case_summary":
                group_fields["kind_labels"] = failure_rule_labels(
                    causes, row.failure_kind_facts
                )
            elif table == "demands" and not grouped_failures:
                group_fields.update(
                    failure_label_fields(
                        kinds, failure_rule_labels(causes, row.failure_kind_facts)
                    )
                )
            if grouped_failures:
                group_fields = {
                    "failure_group": next(iter(combination))
                    if len(combination) == 1
                    else None,
                    "_failure_groups": {
                        key: cause_label(cause) for key, cause in combination.items()
                    },
                    "failure_group_alone": len(combination) == 1
                    if combination
                    else None,
                }
            yield {
                **base,
                **group_fields,
                "id": _key([*address, indices]) if len(weights) > 1 else row_id,
                "failure_kinds": kinds,
                "kind": " + ".join(kinds) or calm_name(observation.state),
                "affected": _affected(causes),
                "weight": Reading(weight),
                **(
                    {
                        "causes": sorted(causes, key=_key),
                        "failed_set": sorted(
                            {
                                _key([cause["effect"], kind, member])
                                for key, cause in combination.items()
                                for group in (row.failure_groups.get(key, {}),)
                                for kind, members in (
                                    ("node", group.get("nodes", ())),
                                    ("wire", group.get("wires", ())),
                                    (
                                        "element",
                                        ()
                                        if group.get("nodes") or group.get("wires")
                                        else (cause,),
                                    ),
                                )
                                for member in members
                            }
                        ),
                        "name": " + ".join(
                            caption(row.failure_groups[key])
                            if key in row.failure_groups
                            else cause_label(cause)
                            for key, cause in sorted(combination.items())
                        ),
                    }
                    if table == "case_summary"
                    else {}
                ),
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


def _demand_cases(
    bases: Iterable[Object], study: ScreenStudy, load: LoadRun | None
) -> Iterable[DemandCase]:
    published = {row.row: row.demand_readings for row in study.rows}
    readers: dict[tuple[str, str, int], Callable[[Object], Sequence[Any]]] = {}
    for base in bases:
        if base["failed"]:
            continue
        ref = base["case_ref"]
        saved = published[base["row"]]
        if saved is not None:
            unit, quantity, demands = saved[
                demand_address(ref["question"], ref["study_index"], ref["case_index"])
            ]
        else:
            if load is None:
                raise ValueError("The demands table needs checked records")
            _, answer, case = _record_case(load, ref)
            place = ref["record_revision"], ref["question"], ref["study_index"]
            if place not in readers:
                readers[place] = demand_units(answer["result"]["studies"][place[2]])
            unit, quantity, demands = (
                answer["rate_unit"],
                answer["q"],
                readers[place](case),
            )
        if demands:
            yield base, unit, Fraction(quantity), demands


def _demand_rows(cases: Iterable[DemandCase]) -> Iterable[Object]:
    unseen_loss = Reading(Fraction())
    seen = Reading(Fraction(1))
    for base, unit, quantum, demands in cases:
        for name, sender, receiver, offer, delivery in demands:
            offered, delivered = offer * quantum, delivery * quantum
            loss = Reading(offered - delivered, unit)
            yield {
                **base,
                "id": _key([base["id"], name]),
                "demand": name,
                "from": sender,
                "to": receiver,
                "hit": base["weight"] if offered > delivered else unseen_loss,
                "most": loss,
                "seen": seen,
                "offered": Reading(offered, unit),
                "delivered": Reading(delivered, unit),
                "loss": loss,
            }


def _demand_case_totals(cases: Iterable[DemandCase]) -> Iterable[Object]:
    """Add up the demands of each case, which all have the weight of the case."""
    for base, unit, quantum, demands in cases:
        count = len(demands)
        weight = base["weight"].value
        offered = delivered = hit = 0
        most = demands[0][3] - demands[0][4]
        for _, _, _, offer, delivery in demands:
            loss = offer - delivery
            offered += offer
            delivered += delivery
            hit += loss > 0
            most = max(most, loss)
        yield {
            **base,
            "hit": Reading(weight * hit),
            "most": Reading(most * quantum, unit),
            "seen": Reading(Fraction(1)),
            "weight": Reading(weight * count),
            "offered": Reading(offered * quantum / count, unit),
            "delivered": Reading(delivered * quantum / count, unit),
            "loss": Reading((offered - delivered) * quantum / count, unit),
        }


def _demand_page(cases: Sequence[DemandCase], offset: int, limit: int) -> list[Object]:
    # Row IDs are JSON pairs of the case ID and demand name. Skip whole cases
    # in that order, then expand only the demands returned on this page.
    selected = []
    for base, unit, quantum, demands in sorted(
        cases, key=lambda case: by_address(case[0]["id"])
    ):
        if offset >= len(demands):
            offset -= len(demands)
            continue
        page = sorted(demands, key=lambda demand: by_address(demand[0]))[
            offset : offset + limit
        ]
        selected.extend(_demand_rows([(base, unit, quantum, page)]))
        limit -= len(page)
        if not limit:
            break
        offset = 0
    return selected


@dataclass(frozen=True, slots=True)
class _LoadCase:
    base: Object
    revision: str
    directions: Sequence[Sequence[str]]
    capacities: Sequence[Sequence[str | None]]
    unit: Unit
    state: int
    amounts: Mapping[str, str]
    members: Mapping[str, str]
    covered: bool

    def row(self, position: int) -> Object:
        from netlab_model import read_fraction

        link, sender, receiver = self.directions[position]
        amount = self.amounts.get(str(position))
        capacity = self.capacities[self.state][position]
        rate = (
            read_fraction(amount)
            if amount is not None
            else Fraction(0)
            if self.covered
            else None
        )
        left = read_fraction(capacity) if capacity is not None else None
        if left == 0:
            utilization = Reading(None, reason="closed-link")
        elif rate is None or left is None:
            utilization = Reading(None, reason="not-recorded")
        else:
            utilization = Reading(rate / left)
        return {
            **self.base,
            "id": _key([self.base["id"], link, sender, receiver]),
            "link": link,
            "from": sender,
            "to": receiver,
            "_link_member": self.members.get(str(position // 2)),
            "load": Reading(
                rate, self.unit, reason="not-recorded" if rate is None else None
            ),
            "capacity": Reading(left, self.unit),
            "utilization": utilization,
        }


def _load_cases(
    sources: Sequence[Object], load: LoadRun, loads: Loads | None, *, replay: bool
) -> Iterable[_LoadCase]:
    from ._screen_loads import link_load_snapshot

    revisions = {base["case_ref"]["record_revision"] for base in sources}
    if loads is not None and not replay and revisions:
        records = loads(revisions)
    else:

        def checked(revision: str, ref: Object | None = None) -> Object:
            run = load(revision)
            if run.content_sha256 != revision:
                raise ScreenConflict("The selected record changed")
            return link_load_snapshot(run, ref)

        if replay and sources:
            ref = sources[0]["case_ref"]
            records = {ref["record_revision"]: checked(ref["record_revision"], ref)}
        else:
            records = {revision: checked(revision) for revision in revisions}
    for base in sources:
        ref = base["case_ref"]
        revision = ref["record_revision"]
        record = records[revision]
        address = demand_address(ref["question"], ref["study_index"], ref["case_index"])
        entry = record["cases"].get(address)
        if entry is not None and record["directions"]:
            unit, state, amounts, *coverage = entry
            yield _LoadCase(
                base,
                revision,
                record["directions"],
                record["capacities"],
                unit,
                state,
                amounts,
                record["members"],
                bool(coverage and coverage[0]),
            )


def _load_rows(
    cases: Iterable[_LoadCase], positions: Mapping[str, Sequence[int]] | None = None
) -> Iterable[Object]:
    rows = (
        case.row(position)
        for case in cases
        for position in (
            range(len(case.directions))
            if positions is None
            else positions[case.revision]
        )
    )
    for order, row in enumerate(rows):
        row["_load_order"] = order
        yield row


@dataclass(frozen=True, slots=True)
class _LoadSelection:
    """Matching cases and the direction positions they share within a record."""

    cases: Sequence[_LoadCase]
    positions: Mapping[str, Sequence[int]]

    def counts(self) -> Counter[str]:
        counts: Counter[str] = Counter()
        for case in self.cases:
            counts[case.base["row"]] += len(self.positions[case.revision])
        return counts

    def witnesses(self) -> list[Object]:
        # Column metadata needs units and whether a value is present. One
        # witness per case suffices because the dimensions repeat on each link.
        present: dict[tuple[str, int], bool] = {}
        result = []
        for case in self.cases:
            revision, state = case.revision, case.state
            positions = self.positions[revision]
            key = revision, state
            if key not in present:
                capacity = case.capacities[state]
                present[key] = any(capacity[pos] is not None for pos in positions)
            has_load = case.covered or (
                bool(case.amounts)
                and (
                    isinstance(positions, range)
                    or any(str(pos) in case.amounts for pos in positions)
                )
            )
            link, sender, receiver = case.directions[positions[0]]
            result.append(
                {
                    **case.base,
                    "link": link,
                    "from": sender,
                    "to": receiver,
                    "load": Reading(
                        Fraction(0) if has_load else None,
                        case.unit,
                        reason=None if has_load else "not-recorded",
                    ),
                    "capacity": Reading(
                        Fraction(0) if present[key] else None, case.unit
                    ),
                    "utilization": Reading(None, reason="not-recorded"),
                }
            )
        return result

    def ordered_positions(self) -> dict[str, list[int]]:
        ordered: dict[str, list[int]] = {}
        for case in self.cases:
            if case.revision not in ordered:
                ordered[case.revision] = sorted(
                    self.positions[case.revision],
                    key=lambda pos: tuple(map(by_address, case.directions[pos])),
                )
        return ordered

    def page(
        self, offset: int, limit: int, ordered: Mapping[str, Sequence[int]]
    ) -> list[Object]:
        # Row IDs are JSON tuples with the encoded case ID first.
        result = []
        for case in sorted(self.cases, key=lambda case: by_address(case.base["id"])):
            positions = ordered[case.revision]
            if offset >= len(positions):
                offset -= len(positions)
                continue
            page = positions[offset : offset + limit]
            result.extend(case.row(pos) for pos in page)
            limit -= len(page)
            if not limit:
                break
            offset = 0
        return result


def _select_loads(source: _LoadSelection, filters: Sequence[Object]) -> _LoadSelection:
    by_case = [item for item in filters if item["key"] != "link"]
    by_link = [item for item in filters if item["key"] == "link"]
    positions: dict[str, Sequence[int]] = {}
    cases = []
    for case in source.cases:
        if not all(_predicate(case.base, item) for item in by_case):
            continue
        revision = case.revision
        if revision not in positions:
            available = source.positions[revision]
            positions[revision] = (
                [
                    pos
                    for pos in available
                    if all(
                        _predicate({"link": case.directions[pos][0]}, item)
                        for item in by_link
                    )
                ]
                if by_link
                else available
            )
        if positions[revision]:
            cases.append(case)
    return _LoadSelection(cases, positions)


def _load_maximum(
    value: Fraction | None,
    units: set[Unit],
    recorded: int,
    missing: int,
    *,
    evidence: str | None = None,
    empty_reason: str | None = None,
    omission: bool = False,
) -> Reading:
    return Reading(
        value if len(units) < 2 else None,
        next(iter(units)) if len(units) == 1 else None,
        reason=(
            "mixed-units"
            if value is not None and len(units) > 1
            else empty_reason
            if value is None
            else None
        ),
        recording=(recorded, recorded + missing) if missing else None,
        evidence=evidence,
        omissions=(("reading-unavailable", missing),) if missing and omission else (),
    )


def _load_summary(
    chosen: _LoadSelection,
    witnesses: Sequence[Object],
    selected_runs: int,
) -> Object:
    from netlab_model import read_fraction

    # Count the measured zeroes from coverage and parse each capacity state once.
    # Only nonzero directions can raise the maxima above zero.
    exact = lru_cache(maxsize=4096)(read_fraction)
    positions = {
        revision: frozenset(indices) for revision, indices in chosen.positions.items()
    }
    capacity_states: dict[
        tuple[str, int], tuple[int, int, Fraction | None, int | None]
    ] = {}
    capacity_units: set[Unit] = set()
    load_units: set[Unit] = set()
    total = closed = capacity_count = load_count = utilization_count = 0
    capacity_max = load_max = utilization_max = None
    peak: tuple[_LoadCase, int] | None = None
    # Cases follow the plan. Direction positions follow the model even when
    # the sparse amounts arrive in a different order.
    for case in chosen.cases:
        revision, state = case.revision, case.state
        selected = positions[revision]
        capacities = case.capacities[state]
        key = revision, state
        if key not in capacity_states:
            counts = Counter(capacities[pos] for pos in selected)
            recorded = len(selected) - counts.pop(None, 0)
            zero = sum(count for text, count in counts.items() if not exact(text))
            maximum = max((exact(text) for text in counts), default=None)
            first_open = min(
                (
                    pos
                    for pos in selected
                    if (text := capacities[pos]) is not None and exact(text)
                ),
                default=None,
            )
            capacity_states[key] = recorded, zero, maximum, first_open
        recorded, zero, maximum, first_open = capacity_states[key]
        total += len(selected)
        closed += zero
        capacity_count += recorded
        if maximum is not None:
            capacity_units.add(case.unit)
            if capacity_max is None or maximum > capacity_max:
                capacity_max = maximum

        if case.covered:
            load_count += len(selected)
            load_units.add(case.unit)
            if load_max is None:
                load_max = Fraction(0)
            utilization_count += recorded - zero
            if peak is None and first_open is not None:
                peak = case, first_open
                utilization_max = Fraction(0)

        if len(case.amounts) <= len(selected):
            amounts = ((int(pos), value) for pos, value in case.amounts.items())
        else:
            amounts = (
                (pos, value)
                for pos in selected
                if (value := case.amounts.get(str(pos))) is not None
            )
        for pos, text in amounts:
            if pos not in selected:
                continue
            load = exact(text)
            if not case.covered:
                load_count += 1
                load_units.add(case.unit)
            if load_max is None or load > load_max:
                load_max = load
            capacity = capacities[pos]
            if capacity is None or not (left := exact(capacity)):
                continue
            if not case.covered:
                utilization_count += 1
            ratio = load / left
            if (
                peak is None
                or utilization_max is None
                or ratio > utilization_max
                or (ratio == utilization_max and peak[0] is case and pos < peak[1])
            ):
                utilization_max = ratio
                peak = case, pos

    present_runs = len({case.base["row"] for case in chosen.cases})
    utilization_missing = total - closed - utilization_count
    return {
        "present_runs": present_runs,
        "selected_runs": selected_runs,
        "load": _load_maximum(
            load_max,
            load_units if load_count else _units_in(witnesses, "load"),
            load_count,
            total - load_count,
            empty_reason="not-recorded" if total else None,
        ),
        "capacity": _load_maximum(
            capacity_max,
            capacity_units if capacity_count else _units_in(witnesses, "capacity"),
            capacity_count,
            total - capacity_count,
            empty_reason="reading-unavailable" if total else None,
            omission=True,
        ),
        "utilization": _load_maximum(
            utilization_max,
            {None} if utilization_count else set(),
            utilization_count,
            utilization_missing,
            evidence=_utilization_evidence(peak[0].row(peak[1]), present_runs > 1)
            if peak
            else None,
            empty_reason="not-recorded"
            if utilization_missing
            else "closed-link"
            if closed
            else None,
        ),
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
            by_run[row["row"], row["weight_kind"]].append(row)
    by_name = Counter(name for name, _ in by_run)
    for (name, kind), group in by_run.items():
        first = group[0]
        healthy = next((row for row in group if row["healthy"]), first)
        totals = _summary(
            group,
            (
                _WEIGHT,
                Column("delivery", "Delivery", "metric", "weighted_mean"),
                Column("loss", "Loss", "metric", "weighted_mean"),
            ),
            1,
        )
        result.append(
            {
                **first,
                "id": _key([name, kind]) if by_name[name] > 1 else name,
                "case_ref": healthy["case_ref"],
                "offered": healthy["offered"],
                "weight": totals["weight"],
                "area": totals["delivery"],
                "loss": totals["loss"],
                "capex": readings.get(
                    name, Reading(None, reason="equipment-prices-unavailable")
                ),
            }
        )
    return result


def _utilization_evidence(row: Object, multiple_runs: bool) -> str:
    from .views import _number, _unit_text

    load, capacity = row["load"], row["capacity"]
    case = f"Case {row['case']}"
    if multiple_runs:
        case = f"{row['row']} · {case}"
    direction = link_label(
        row["link"],
        (row["from"], row["to"]),
        form="direction",
        member=row.get("_link_member"),
    )
    amount = (
        f"{_number(load.value)} of {_number(capacity.value)} {_unit_text(load.unit)}"
    )
    return " · ".join((case, direction, amount))


def _demand_case_count(rows: Iterable[Object]) -> int:
    # A source case can contribute more than one demand or failure combination.
    return len(
        {
            (row["row"], ref["question"], ref["study_index"], ref["case_index"])
            for row in rows
            for ref in (row["case_ref"],)
        }
    )


def _demand_row_coverage(rows: Iterable[Object], missing: int) -> Coverage:
    used = _demand_case_count(rows)
    return Coverage(used, used + missing, "row")


def _possible_demand_case(
    row: Object, expression: Object, predicate: Callable[[Object, Object], bool]
) -> bool:
    if "any" in expression:
        return any(
            _possible_demand_case(row, clause, predicate)
            for clause in expression["any"]
        )
    key = expression["key"]
    # Without a solver answer we can test the case's dimensions and weight.
    # A demand's name, ends and readings could still have matched the filter.
    value = row.get(key)
    if key in _DEMAND_DIMENSIONS or key != "weight" and isinstance(value, Reading):
        return True
    if key not in row:
        return key in {"hit", "most", "seen", "delivered"}
    return predicate(row, expression)


def _summary(
    rows: Sequence[Object],
    columns: Sequence[Column],
    run_count: int,
    coverage: Coverage | None = None,
) -> Object:
    output: Object = {
        "present_runs": len({row.get("row") for row in rows}),
        "selected_runs": run_count,
    }
    partial = coverage is not None and not coverage.complete
    for column in columns:
        if column.kind != "metric":
            continue
        readings = []
        missing: Counter[str] = Counter()
        excluded: set[str] = set()
        for row in rows:
            reading = row.get(column.key)
            if not isinstance(reading, Reading):
                missing["reading-unavailable"] += 1
            elif reading.value is not None:
                readings.append((reading.unit, reading.value, row))
            elif reading.inapplicable:
                assert reading.reason is not None
                excluded.add(reading.reason)
            else:
                missing[reading.reason or "reading-unavailable"] += 1
        per_run = column.aggregate == "mean_per_run"
        recording = (
            (len(readings), len(readings) + sum(missing.values())) if missing else None
        )
        omissions = (
            tuple(sorted(missing.items())) if missing.keys() != {"not-recorded"} else ()
        )
        if not readings:
            if per_run:
                recording = (0, run_count)
            units = _units_in(rows, column.key)
            reasons = missing or excluded
            reason = None
            if len(reasons) == 1:
                reason = next(iter(reasons))
            elif reasons:
                reason = "readings-unavailable" if missing else "inapplicable"
            output[column.key] = Reading(
                None,
                next(iter(units)) if len(units) == 1 else None,
                reason=reason,
                recording=recording,
                omissions=omissions,
                recording_unit="runs" if per_run else None,
            )
            continue
        units = {unit for unit, _, _ in readings}
        if len(units) != 1:
            output[column.key] = Reading(
                None, reason="mixed-units", recording=recording, omissions=omissions
            )
            continue
        if (
            column.aggregate in {"sum", "weighted_mean", "mean_per_run"}
            and len({row.get("weight_kind") for _, _, row in readings}) > 1
        ):
            output[column.key] = Reading(
                None,
                reason="mixed-weight-kinds",
                recording=recording,
                omissions=omissions,
            )
            continue
        unit = next(iter(units))
        values = [amount for _, amount, _ in readings]
        value: Fraction | None
        evidence = None
        if column.aggregate == "sum":
            value = sum(values, Fraction())
        elif column.aggregate == "max":
            value = max(values)
            if column.key == "utilization":
                peak = min(
                    (row for _, amount, row in readings if amount == value),
                    key=lambda row: row["_load_order"],
                )
                evidence = _utilization_evidence(peak, output["present_runs"] > 1)
        elif column.aggregate == "mean":
            value = sum(values, Fraction()) / len(values)
        elif column.aggregate == "count":
            value = Fraction(len({row["row"] for _, _, row in readings}))
        elif column.aggregate == "weighted_mean":
            weights: list[Fraction] = [row["weight"].value for _, _, row in readings]
            weight = sum(weights, Fraction())
            value = (
                sum(
                    (
                        amount * part
                        for amount, part in zip(values, weights, strict=True)
                    ),
                    Fraction(),
                )
                / weight
                if weight
                else None
            )
        elif column.aggregate == "mean_per_run":
            by_run: dict[str, list[tuple[Fraction, Fraction]]] = defaultdict(list)
            for _, amount, row in readings:
                by_run[row["row"]].append((amount, row["weight"].value))
            values_by_run: list[Fraction] = []
            for group in by_run.values():
                weight = sum((row_weight for _, row_weight in group), Fraction())
                if weight:
                    values_by_run.append(
                        sum(
                            (amount * row_weight for amount, row_weight in group),
                            Fraction(),
                        )
                        / weight
                    )
            known = combine_readings(
                "mean",
                chain(
                    map(PartReading, values_by_run),
                    repeat(
                        PartReading(None, ReadingGap("not_recorded")),
                        run_count - len(values_by_run),
                    ),
                ),
            )
            value = cast(Fraction | None, known.value)
            recording = known.known, known.total
        else:
            value = median(values)
        output[column.key] = Reading(
            value,
            unit,
            recording=recording,
            evidence=evidence,
            omissions=omissions,
            digits=max(
                (row[column.key].digits or 0 for _, _, row in readings), default=0
            )
            or None,
            recording_unit="runs" if per_run else None,
            coverage=coverage
            if column.key == "most" or (column.key == "loss" and partial)
            else None,
            bound="at_least" if partial and column.key == "most" else None,
        )
    return output


def _loss_bars(
    page: Sequence[Object],
    rows: Iterable[Object],
    key: str,
    *,
    largest: str | None = None,
) -> None:
    """Use the same per-unit scale for every page of the filtered rows."""
    maxima: dict[Unit, Fraction] = {}
    for row in rows:
        value = row.get(largest or key)
        if isinstance(value, Reading) and value.value:
            maxima[value.unit] = max(maxima.get(value.unit, Fraction()), value.value)
    for row in page:
        value = row.get(key)
        if isinstance(value, Reading) and value.value and maxima.get(value.unit):
            row["loss_bar"] = float(value.value / maxima[value.unit])


def _wire(row: Mapping[str, Any], names: Mapping[str, Mapping[str, str]]) -> Object:
    """A row for the page. ``labels`` has the coordinates that JSON cannot tell apart."""
    result = {
        key: value.view() if isinstance(value, Reading) else value
        for key, value in row.items()
        if key
        not in {
            "_failure_groups",
            "failure_group_alone",
            "_load_order",
            "_link_member",
            "_loss_reading",
        }
    }
    if "variant" in row:
        result["variant_label"] = names["variant"][_key(row["variant"])]
    labels = {}
    if (
        "link" in row
        and isinstance(row.get("from"), str)
        and isinstance(row.get("to"), str)
    ):
        title = link_label(
            row["link"], (row["from"], row["to"]), member=row.get("_link_member")
        )
        if title != row["link"]:
            labels["link"] = title
    for key, value in row.items():
        if key == "variant" or key not in names:
            continue
        name = names[key].get(_key(value))
        if name is not None and (type(value) is float or name != variant_label(value)):
            labels[key] = name
    return {**result, "labels": labels} if labels else result


def _weight_kind(rows: Sequence[Object]) -> str | None:
    kinds = {row.get("weight_kind") for row in rows}
    return next(iter(kinds)) if len(kinds) == 1 else None


def _aggregate(
    study: ScreenStudy,
    rows: list[Object],
    columns: Sequence[Column],
    group_by: Sequence[str],
    pivot: str | None,
    value: str | None,
    sources: list[Object],
    query: Object,
    post: Sequence[Object],
    unanswered_cases: Sequence[Object],
    predicate: Callable[[Object, Object], bool],
) -> tuple[list[Object], Sequence[Column], list[Object]]:
    dimensions = {
        column.key
        for column in columns
        if column.kind == "dimension" and column.groupable
    }
    if pivot is not None and pivot in group_by:
        raise ValueError("Group and pivot by dimensions of the table")
    if not set(group_by) <= dimensions or (
        pivot is not None and pivot not in dimensions
    ):
        raise study.missing("Group and pivot by dimensions of the table")
    groups: dict[str, list[Object]] = defaultdict(list)
    for row in rows:
        groups[_key([row.get(key) for key in group_by])].append(row)
    run_dimensions = {key for key in dimensions if _run_dimension(key)}
    groups_of_runs: dict[tuple[str, ...], set[str]] = defaultdict(set)
    runs_by_pivot: dict[tuple[str, ...], set[str]] = defaultdict(set)
    rollup = [key for key in group_by if key in run_dimensions]
    for row in sources:
        key = tuple(_key(row.get(key)) for key in rollup)
        groups_of_runs[key].add(row["row"])
        if pivot in run_dimensions:
            runs_by_pivot[(*key, _key(row.get(pivot)))].add(row["row"])
    existing_equalities = {
        (item["key"], _key(item["value"]))
        for item in query["filters"]
        if item.get("op") == "eq"
    }

    def prefix(key: str, group: list[Object]) -> Object:
        values = {field: group[0].get(field) for field in group_by}
        kind = _weight_kind(group)
        return {
            **({"weight_kind": kind} if kind is not None else {}),
            **values,
            **(
                {"failure_group_label": group[0].get("failure_group_label")}
                if "failure_group" in group_by
                else {}
            ),
            "id": key,
            "table_query": {
                **query,
                "filters": [
                    *query["filters"],
                    *[
                        _equal_to(field, value)
                        for field, value in values.items()
                        if (field, _key(value)) not in existing_equalities
                    ],
                ],
            },
        }

    def run_count(group: list[Object], *, category: str | None = None) -> int:
        key = tuple(_key(group[0].get(key)) for key in rollup)
        if category is not None and pivot in run_dimensions:
            return len(runs_by_pivot[(*key, category)])
        return len(groups_of_runs[key])

    def coverage_by(fields: Sequence[str]) -> Callable[[list[Object]], Coverage | None]:
        if query["table"] != "demands":
            return lambda group: None
        known = [key for key in fields if key not in _DEMAND_DIMENSIONS]

        def address(row: Object) -> tuple[str, ...]:
            return tuple(_key(row.get(key)) for key in known)

        cases: dict[tuple[str, ...], list[Object]] = defaultdict(list)
        for row in unanswered_cases:
            cases[address(row)].append(row)
        counts = {key: _demand_case_count(group) for key, group in cases.items()}
        return lambda group: _demand_row_coverage(
            group, counts.get(address(group[0]), 0)
        )

    coverage = coverage_by(group_by)
    matched, kept = [], []
    for key, group in groups.items():
        row = prefix(key, group)
        if post or pivot is None:
            row.update(_summary(group, columns, run_count(group), coverage(group)))
        if all(predicate(row, expression) for expression in post):
            matched.extend(group)
            kept.append((key, group, row))
    if pivot is None:
        return (
            [row for _, _, row in kept],
            tuple(c for c in columns if c.kind == "metric" or c.key in group_by),
            matched,
        )
    categories = {_key(row.get(pivot)): row.get(pivot) for row in rows}
    labels = (
        {_key(row.get("failure_group")): row.get("failure_group_label") for row in rows}
        if pivot == "failure_group"
        else {}
    )
    if pivot == "variant" or pivot.startswith(_COORDINATE):
        labels = variant_names(categories.values())
    metric = next(
        (col for col in columns if col.kind == "metric" and col.key == value), None
    )
    if metric is None:
        raise study.missing("A pivot needs one value column")
    pivot_keys = {
        key: _key([metric.key, category]) for key, category in categories.items()
    }
    pivot_labels = distinct_labels(
        {
            key: f"{metric.label} · {labels.get(key) or variant_label(category)}"
            for key, category in categories.items()
        }
    )
    pivot_columns = [
        Column(
            pivot_keys[key],
            pivot_labels[key],
            "metric",
            metric.aggregate,
            metric.display or DISPLAY.get(metric.key, "number"),
            pivot={"key": pivot, "value": category},
            source_metric=metric.key,
        )
        for key, category in categories.items()
    ]
    coverage = coverage_by([*group_by, pivot])
    result = []
    for key, group, _ in kept:
        by_pivot: dict[str, list[Object]] = defaultdict(list)
        for row in group:
            by_pivot[_key(row.get(pivot))].append(row)
        values = {
            pivot_keys[category]: _summary(
                category_rows,
                (metric,),
                run_count(category_rows, category=category),
                coverage(category_rows),
            )[metric.key]
            for category, category_rows in by_pivot.items()
        }
        row = {**prefix(key, group), **values}
        if metric.key in _WEIGHT_COLUMNS:
            row["weight_kinds"] = {
                pivot_keys[category]: kind
                for category, category_rows in by_pivot.items()
                if (kind := _weight_kind(category_rows)) is not None
            }
        result.append(row)

    return result, (*[c for c in columns if c.key in group_by], *pivot_columns), matched


def _csv_number(value: Fraction | None) -> str | None:
    if value is None:
        return None
    try:
        mantissa, marker, exponent = repr(float(value)).partition("e")
    except OverflowError:
        return None
    return f"{mantissa}e{int(exponent)}" if marker else mantissa.removesuffix(".0")


def coordinate_names(study: ScreenStudy, axis: str | None) -> dict[str, dict[str, str]]:
    """The names of the planned values in each column of a coordinate."""
    return {
        _COORDINATE + name: names
        for name, names in study.coordinate_names(axis).items()
    }


def _csv(
    rows: list[Object],
    columns: Sequence[Column],
    source_rows: list[Object],
    value_key: str | None,
    *,
    fixed_header: bool = False,
    grouped: bool = False,
    column_names: Mapping[str, str] | None = None,
    demand_metrics: bool = False,
    row_coverage: Coverage | None = None,
    coordinates: Mapping[str, Mapping[str, str]],
) -> str:
    """Write the rows. ``coordinates`` names the planned values of each such column.

    The rows have the values themselves, so every table tells a number from a text here.
    """
    from .views import _unit_text

    file = StringIO(newline="")
    writer = csv.writer(file)

    header_rows = source_rows if fixed_header else rows
    headings = []
    layout = []
    for column in columns:
        source_key = (value_key or column.key) if column.pivot else column.key
        units = _units_in(header_rows, column.key) or _units_in(source_rows, source_key)
        unit = next(iter(units)) if len(units) == 1 else None
        suffix = (
            " (mixed units)"
            if len(units) > 1
            else f" ({_unit_text(unit)})"
            if unit is not None
            else ""
        )
        heading = (
            column.label
            if column.pivot and column.pivot["key"] == "failure_group"
            else (column_names or {}).get(column.key, column.key)
        )
        extra = []
        statistic = column.view(rows)["summary_label"] if grouped else None
        if statistic is not None:
            extra.append("statistic")
        if len(units) > 1:
            extra.append("unit")
        demand_summary = demand_metrics and column.kind == "metric"
        if (
            demand_summary
            and (
                column.aggregate == "mean_per_run"
                or fixed_header
                and source_key != "most"
            )
        ) or any(
            isinstance(reading := row.get(column.key), Reading) and reading.recording
            for row in header_rows
        ):
            extra.append("recording")
        if (
            demand_summary
            and (fixed_header or source_key in {"offered", "delivered", "most", "loss"})
        ) or any(
            isinstance(reading := row.get(column.key), Reading)
            and _csv_reading_reason(reading) is not None
            for row in header_rows
        ):
            extra.extend(("complete", "reason"))
        if any(
            isinstance(reading := row.get(column.key), Reading) and reading.evidence
            for row in header_rows
        ):
            extra.append("evidence")
        headings.extend([heading + suffix, *(f"{heading} {label}" for label in extra)])
        layout.append((column, extra, statistic))
    if row_coverage is not None:
        headings.append("rows recorded")
    writer.writerow(distinct_labels(dict(enumerate(headings))).values())
    for row in rows:
        values = []
        for column, extra, statistic in layout:
            value = (
                row.get("failure_group_label") or row.get(column.key)
                if column.key == "failure_group"
                else row.get(column.key)
            )
            if column.key in coordinates:
                value = coordinates[column.key].get(_key(value), value)
            if isinstance(value, Reading):
                reading = value
                value = (
                    "Not recorded"
                    if reading.reason == "not-recorded"
                    else "Mixed units"
                    if reading.reason == "mixed-units"
                    else _csv_number(reading.value)
                )
                fields = {
                    "unit": _unit_text(reading.unit)
                    if reading.unit is not None
                    else "unitless"
                    if reading.value is not None
                    else None,
                    "recording": reading.recording_label(),
                    "complete": str(
                        reading.value is not None
                        and _csv_reading_reason(reading) is None
                    ).lower()
                    if "complete" in extra
                    else None,
                    "reason": _csv_reading_reason(reading)
                    if "reason" in extra
                    else None,
                    "evidence": reading.evidence,
                }
            else:
                fields = {}
            fields["statistic"] = statistic
            if isinstance(value, (list, dict)):
                value = _key(value)
            values.extend([value, *(fields.get(field) for field in extra)])
        if row_coverage is not None:
            values.append(row_coverage.label)
        writer.writerow(values)
    return file.getvalue()


def _csv_reading_reason(reading: Reading) -> str | None:
    if reading.reason in ("closed-link", "zero-healthy-delivery"):
        from ._screen_data import _reading_message

        return _reading_message(reading.reason)
    if (reason := reading.omission_message()) is not None:
        return reason
    if reading.coverage and not reading.coverage.complete:
        return reading.coverage.label
    if reading.bound == "at_least":
        if reading.reason == "incomplete-horizon":
            return "The run stopped before its horizon"
        return "Some selected cases have no reading"
    if reading.recording and reading.recording[0] < reading.recording[1]:
        return reading.recording_label()
    return None


def _sort_value(value: object) -> tuple[bool, Any]:
    if isinstance(value, Reading):
        return value.value is None, ("reading", _key(value.unit), value.value)
    if type(value) in {int, float}:
        return False, ("number", value)
    if isinstance(value, str):
        return False, ("text", by_number(value))
    return value is None, ("other", by_value(value))


def table_runs(study: ScreenStudy, selection: Object) -> Object:
    """How many of the runs that a selection plans have a completed record."""
    rows = [
        row
        for _, row, *_ in study.selected_rows(
            selection, study.axis(selection.get("axis"))
        )
    ]
    ready = sum(row is not None and row.status == "completed" for row in rows)
    return runs_view(ready, len(rows))


def _missing_readings(
    study: ScreenStudy, selection: Object, axis: str | None, bases: list[Object]
) -> list[Object]:
    missing: list[Object] = []
    for name, row, _, _, _ in study.selected_rows(selection, axis):
        if row is None:
            code = "record-pending" if study.running else "record-unavailable"
            missing.append({"row": name, **_reading_reason(code)})
        elif row.status != "completed":
            code = "record-refused" if row.status == "refused" else "record-incomplete"
            message = next(
                (issue["message"] for issue in row.issues if issue.get("message")),
                "The record lacks a completed result.",
            )
            missing.append({"row": row.row, **_reading_reason(code, message=message)})
    failures = {
        (row["row"], _key(row["case_ref"])): row["failed"]
        for row in bases
        if row["failed"]
    }
    counts = Counter((row, message) for (row, _), message in failures.items())
    return missing + [
        dict(row=row, cases=count, **_reading_reason("solver-refused", message=message))
        for (row, message), count in counts.items()
    ]


def _column_has_values(column: Column, rows: Sequence[Object]) -> bool:
    if column.kind == "metric":
        return any(
            isinstance(value := row.get(column.key), Reading)
            and (
                value.value is not None
                or value.reason in {"closed-link", "mixed-units"}
                or (
                    value.reason not in {None, "reading-unavailable"}
                    and not value.inapplicable
                )
            )
            for row in rows
        )
    return any(row.get(column.key) is not None for row in rows)


def _axis_fields(
    coordinates: Mapping[str, Object],
    counts: Mapping[str, int],
    names: Mapping[str, Mapping[str, str]],
) -> Object:
    fields: Object = {}
    for row, count in counts.items():
        for key, value in coordinates.get(row, {}).items():
            field = fields.setdefault(key, {"numeric": True, "choices": {}})
            field["numeric"] &= type(value) in {int, float}
            seen = field["choices"]
            if seen is None:
                continue
            typed = _key(value)
            choice = seen.setdefault(
                typed,
                {
                    "value": value,
                    "typed": typed,
                    "label": names[key][typed],
                    "rows": 0,
                },
            )
            choice["rows"] += count
            if len(seen) > _FILTER_CHOICES:
                field["choices"] = None
    return {
        key: {"numeric": field["numeric"], "choices": list(field["choices"].values())}
        if field["choices"] is not None
        else {"numeric": field["numeric"]}
        for key, field in fields.items()
    }


def table_view(
    study: ScreenStudy,
    *,
    selection: Object,
    table: str | None = None,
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
    include_axes: bool = False,
    load: LoadRun | None = None,
    loads: Loads | None = None,
    csv_missing: list[Object] | None = None,
    csv_metadata: Object | None = None,
) -> Object | str:
    """Filter, reduce and then page a table of observations in one snapshot.

    With ``include_axes``, give each study coordinate its own column and include
    the report's question choices and the total count of missing readings.
    ``case_summary`` groups typed cause sets with identical loss readings.
    ``demand_summary`` reports a demand's weighted readings and its worst case.
    Both summaries filter, sort and export the same rows they paginate.
    ``csv_missing`` receives missing readings without adding them to the CSV.
    ``csv_metadata`` receives the name of the table used for the export.
    ``loads`` gives cached link load snapshots by record revision.
    """
    study.verify(snapshot)
    snapshot = study.snapshot
    if table in {"case_summary", "demand_summary", "equipment_summary"}:
        from ._screen_study_tables import study_table

        if group_by or pivot is not None or value is not None or load_ref is not None:
            raise ValueError("Study summaries have fixed columns and groups")
        if format == "csv" and csv_metadata is not None:
            csv_metadata["table"] = table
            if table == "equipment_summary":
                metric = selection.get("cost_metric", "capex")
                csv_metadata["filename_stem"] = (
                    "equipment_power" if metric == "power" else "equipment_cost"
                )
        return study_table(
            study,
            selection,
            table,
            filters,
            sort,
            cursor,
            limit,
            format,
            load,
            csv_missing,
        )
    selection, choices = (
        study.observation_selection(selection) if include_axes else (selection, [])
    )
    axis = study.axis(selection.get("axis"))
    timed = any(
        observation.ref.timed for _, _, _, observation in study.select(selection, axis)
    )
    if table is None:
        table = "runs" if timed else "cases"
    if table not in _COLUMNS or type(limit) is not int or not 1 <= limit <= 500:
        raise ValueError("Choose a known table and page size from 1 to 500")
    if format not in {"json", "csv"}:
        raise ValueError("Use JSON or CSV table format")
    columns = _COLUMNS[table]
    cell_text = include_axes and table in {"cases", "demands", "runs"}
    if cell_text:
        filters = _named_failure_filters(
            filters,
            (observation for _, _, _, observation in study.select(selection, axis)),
        )
    failure_dimensions = {*group_by, pivot}

    def filter_keys(items: Sequence[Object]) -> set[str]:
        return {
            key
            for item in _filter_leaves(items)
            if isinstance(key := item.get("key"), str)
        }

    group_filters = filter_keys(filters) & {"failure_group", "failure_group_alone"}
    grouped_failures = "failure_group" in failure_dimensions or bool(group_filters)
    if table in {"runs", "cases", "demands"}:
        place = 1 + max(
            i for i, item in enumerate(columns) if item.key in {"seed", "kind"}
        )
        columns = (*columns[:place], _FAILURE_GROUP, *columns[place:])
    if include_axes and table == "runs":
        columns = (*columns, Column("row", "Run"))
    if not include_axes and axis is not None and axis != "variant":
        columns = tuple(
            Column("variant", axis.replace("_", " ").capitalize())
            if column.key == "variant"
            else column
            for column in columns
        )
    split = (
        table == "cases"
        or grouped_failures
        or "kind" in group_by
        or pivot == "kind"
        or _special_filters(filters, cell_text=cell_text)
    )
    case_readings: set[str] | None = (
        set() if table == "cases" and (group_by or pivot is not None) else None
    )
    bases = list(
        _base_rows(
            study,
            selection,
            table,
            split=split,
            grouped_failures=grouped_failures,
            case_readings=case_readings,
        )
    )
    if table == "cases" and any("in_time" in row for row in bases):
        columns = (*columns, Column("in_time", "In time", groupable=False))
    if table == "runs" and any("recorded_loss" in row for row in bases):
        columns = (
            *columns,
            Column("recorded_loss", "Recorded loss (minimum)", "metric", "max"),
        )
    if table == "runs" and any("max_concurrent" in row for row in bases):
        columns = (
            *columns,
            Column("max_concurrent", "Maximum simultaneous tasks", "metric", "max"),
        )
    coordinate_values: dict[str, Object] = {}
    called = {"variant": study.variant_names(axis)}
    if include_axes:
        planned = {
            name: coordinates
            for name, _, coordinates, _, _ in study.selected_rows(selection, axis)
        }
        names = dict.fromkeys(key for entry in planned.values() for key in entry)
        coordinate_values = {
            row: {_COORDINATE + key: value for key, value in entry.items()}
            for row, entry in planned.items()
        }
        # The names do not depend on the selection, so a link keeps them.
        called.update(
            {
                key: values
                for key, values in coordinate_names(study, axis).items()
                if key.removeprefix(_COORDINATE) in names
            }
        )
        repeated = {"lost"}
        if "seed" in names:
            repeated.add("seed")
        variant_axes = set(names) - {"seed"} if axis is None else {axis}
        if len(variant_axes) == 1 and all(
            variant_axes <= entry.keys() for entry in planned.values()
        ):
            repeated.add("variant")
        # Keep a separate key even when an axis is named like a metric or a row field.
        service_names = {
            column.label.casefold() for column in columns if column.key not in repeated
        }
        coordinates = tuple(
            Column(
                _COORDINATE + name,
                f"{name} (axis)" if name.casefold() in service_names else name,
            )
            for name in names
        )
        # Keep the source case and its readings in view even with many study axes.
        by_key = {column.key: column for column in columns}
        columns = (
            *(by_key[key] for key in _EARLY_COLUMNS if key in by_key),
            *coordinates,
            *(
                column
                for column in columns
                if column.key not in repeated | set(_EARLY_COLUMNS)
            ),
        )
        for entry in bases:
            entry.update(coordinate_values[entry["row"]])
    if load_ref is not None:
        if table != "link_loads" or not isinstance(load_ref, dict):
            raise ValueError(
                "A load reference needs a selected case and the link loads table"
            )
        bases = [row for row in bases if row["case_ref"] == load_ref]
        if not bases:
            message = "The selected case changed"
            if any(
                row.revision == load_ref.get("record_revision") for row in study.rows
            ):
                raise ScreenConflict(message)
            raise study.missing(message, ScreenConflict)
    missing = _missing_readings(
        study, selection, axis, bases if table != "cost" else []
    )
    demand_cases = None
    unanswered_cases = []
    load_selection = None
    if table == "demands":
        unanswered_cases = [row for row in bases if row["failed"]]
        bases = [row for row in bases if row["loss"].value is not None]
        cases = _demand_cases(bases, study, load)
        if format == "json" and not (filters or sort or group_by or pivot is not None):
            demand_cases = list(cases)
            sources = _demand_case_totals(demand_cases)
        else:
            sources = _demand_rows(cases)
    elif table == "link_loads":
        if load is None and bases:
            raise ValueError("The link loads table needs checked records")
        load_cases = (
            _load_cases(bases, load, loads, replay=load_ref is not None)
            if load is not None
            else iter(())
        )
        if (
            format == "json"
            and not grouped_failures
            and not split
            and all(
                item.get("key") in {"case", "variant", "link"} and "any" not in item
                for item in filters
            )
        ):
            cases = list(load_cases)
            if len({case.base["id"] for case in cases}) == len(cases):
                load_selection = _LoadSelection(
                    cases,
                    {case.revision: range(len(case.directions)) for case in cases},
                )
                sources = iter(load_selection.witnesses())
            else:
                sources = _load_rows(cases)
        else:
            sources = _load_rows(load_cases)
    elif table == "cost":
        from ._screen_cost import cost_rows

        sources = (
            {**entry, **coordinate_values.get(entry["row"], {})}
            for entry in cost_rows(study, selection)
        )
    elif table == "runs" and not grouped_failures:
        sources = _run_rows(bases, study, selection)
    else:
        sources = iter(bases)
    measured_bases = (
        [row for row in bases if row["weight"].value] if table == "demands" else bases
    )
    raw_rows = list(sources)
    if table != "cost" and (
        "weight_kind" in failure_dimensions
        or len({row["weight_kind"] for row in raw_rows}) > 1
    ):
        place = next(
            (i for i, item in enumerate(columns) if item == _WEIGHT), len(columns)
        )
        columns = (*columns[:place], _WEIGHT_KIND, *columns[place:])
    if not any(row.get("failed") for row in raw_rows):
        columns = tuple(column for column in columns if column.key != "failed")
    filter_columns = columns
    available_columns = [column.view(raw_rows) for column in filter_columns]
    fields = {column["key"]: column for column in available_columns}
    filters = _parse_filters(study, filters, available_columns, cell_text=cell_text)
    predicate = partial(
        _predicate,
        shown=_shown_matcher(study, available_columns, called, filters)
        if cell_text
        else None,
    )
    if not grouped_failures:
        columns = tuple(column for column in columns if column.key != "failure_group")
    if grouped_failures:
        observations = [entry for _, _, _, entry in study.select(selection, axis)]
        names = _group_labels(
            [*raw_rows, *unanswered_cases], _group_facts(study, observations)
        )
        for entry in chain(raw_rows, unanswered_cases):
            groups = entry["_failure_groups"]
            groups.update({key: names[key] for key in groups})
        _label_group_filters(filters, names)
    metric_columns = {column.key for column in columns if column.kind == "metric"}
    post = [
        item
        for item in filters
        if (group_by or pivot is not None) and item.get("key") in metric_columns
    ]
    pre = [item for item in filters if item not in post]
    run_filters = [
        item
        for item in pre
        if (keys := filter_keys([item])) and all(map(_run_dimension, keys))
    ]
    if run_filters:
        measured_bases = [
            row
            for row in measured_bases
            if all(predicate(row, item) for item in run_filters)
        ]
    selected_runs = len({row["row"] for row in measured_bases})
    load_counts = None
    page_loads = None
    if load_selection is not None:
        load_counts = load_selection.counts()
        chosen_loads = _select_loads(load_selection, pre)
        if not (group_by or pivot is not None or sort):
            page_loads = chosen_loads
            rows = chosen_loads.witnesses() if pre else raw_rows
        else:
            rows = list(_load_rows(chosen_loads.cases, chosen_loads.positions))
        available = sum(load_counts.values())
    else:
        rows = [
            row
            for row in raw_rows
            if all(predicate(row, expression) for expression in pre)
        ]
        available = (
            len(raw_rows)
            if demand_cases is None
            else sum(len(demands) for _, _, _, demands in demand_cases)
        )
    if case_readings is not None and raw_rows:
        # A question can give an unavailable reading. A missing key comes from a
        # question that does not publish this metric in any of the selected cases.
        unsupported = (METRICS.keys() | {"path"}) - case_readings
        if "loss" in unsupported:
            unsupported.add("lost")
        columns = tuple(column for column in columns if column.key not in unsupported)
    source_columns = columns
    matched = rows
    chosen = [
        item
        for item in pre
        if item.get("key") == "failure_group"
        and item["op"] in {"eq", "contains"}
        and isinstance(item["value"], str)
    ]

    def groups_of(entry: Object) -> list[tuple[str, str]]:
        """The groups of a combination that the filters mean."""
        return [
            group
            for group in entry["_failure_groups"].items()
            if all(_names_group(item, *group) for item in chosen)
        ]

    def label_groups(entries: list[Object]) -> list[Object]:
        if "failure_group" in failure_dimensions:
            return [
                {**entry, "failure_group": key, "failure_group_label": label}
                for entry in entries
                for key, label in (groups_of(entry) or [(None, None)])
            ]
        if chosen:
            return [
                {
                    **entry,
                    "failure_group": found[0][0],
                    "failure_group_label": found[0][1],
                }
                if len(found := groups_of(entry)) == 1
                else entry
                for entry in entries
            ]
        return entries

    rows = label_groups(rows)
    unanswered_cases = label_groups(
        [
            row
            for row in unanswered_cases
            if all(
                _possible_demand_case(row, expression, predicate) for expression in pre
            )
        ]
    )
    query: Object = dict(
        snapshot=snapshot, selection=selection, table=table, filters=pre
    )
    if include_axes:
        query["include_axes"] = True
    if load_ref is not None:
        query["load_ref"] = load_ref
    value = value or next(
        (
            column.key
            for column in columns
            if column.kind == "metric"
            and (not include_axes or _column_has_values(column, raw_rows))
        ),
        None,
    )
    if group_by or pivot is not None:
        rows, columns, matched = _aggregate(
            study,
            rows,
            columns,
            group_by,
            pivot,
            value,
            measured_bases,
            query,
            post,
            unanswered_cases,
            predicate,
        )
        if "failure_group" in failure_dimensions:
            matched = list({entry["id"]: entry for entry in matched}.values())
    elif (
        not sort
        and table == "runs"
        and timed
        and all("run_index" in row["case_ref"] for row in raw_rows)
    ):
        sort = ({"key": "loss", "order": "desc"},)
    rows.sort(key=lambda row: by_address(row["id"]))
    by_key = {column.key: column for column in columns}
    for item in reversed(sort):
        key, order = item["key"], item.get("order", "asc")
        message = (
            "Choose a visible table column and an ascending or descending sort order."
        )
        if order not in ("asc", "desc"):
            raise ValueError(message)
        if key not in by_key:
            raise study.missing(message)
        rows.sort(key=lambda row: _sort_value(row.get(key)), reverse=order == "desc")
        if key in _WEIGHT_COLUMNS:
            rows.sort(key=lambda row: row.get("weight_kind") or "")
        elif by_key[key].pivot is not None and value in _WEIGHT_COLUMNS:
            rows.sort(key=lambda row: row.get("weight_kinds", {}).get(key, ""))
        rows.sort(key=lambda row: _sort_value(row.get(key))[0])
    axes: Object = {}
    if include_axes:
        counts = (
            Counter(row["row"] for row in raw_rows)
            if demand_cases is None
            else Counter()
        )
        if load_counts is not None:
            counts = load_counts
        if demand_cases is not None:
            for base, _, _, demands in demand_cases:
                counts[base["row"]] += len(demands)
        axes = _axis_fields(coordinate_values, counts, called)
        demand_dimensions = _DEMAND_DIMENSIONS if demand_cases else set()
        selectable = {*demand_dimensions, "failure_group"}
        available_columns = [
            {
                **field,
                **axes.get(column.key, {}),
                "available": column.key in selectable
                or _column_has_values(column, raw_rows),
            }
            for column, field in zip(filter_columns, available_columns, strict=True)
        ]
        if rows:
            columns = tuple(
                column
                for column in columns
                if column.key in demand_dimensions or _column_has_values(column, rows)
            )
    grouped = bool(group_by or pivot is not None)
    coverage = (
        _demand_row_coverage(matched, _demand_case_count(unanswered_cases))
        if table == "demands"
        else None
    )
    row_coverage = None if grouped else coverage
    if format == "csv":
        if csv_missing is not None:
            csv_missing.extend(missing)
        if csv_metadata is not None:
            csv_metadata["table"] = table
        return _csv(
            rows,
            columns,
            raw_rows,
            value,
            grouped=grouped,
            demand_metrics=table == "demands" and grouped,
            row_coverage=row_coverage,
            coordinates=coordinate_names(study, axis),
        )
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
                include_axes,
            ]
        ).encode()
    ).hexdigest()
    offset = page_start(
        cursor or None, tag, "This cursor belongs to another table selection"
    )
    stop = offset + limit
    if page_loads is not None:
        ordered = page_loads.ordered_positions()
        page = page_loads.page(offset, limit, ordered)
        total = matched_count = sum(page_loads.counts().values())
        summary = _load_summary(page_loads, matched, selected_runs)
    else:
        if demand_cases is None:
            page, total, matched_count = rows[offset:stop], len(rows), len(matched)
        else:
            page = _demand_page(demand_cases, offset, limit)
            total = matched_count = available
        summary = _summary(matched, source_columns, selected_runs, coverage)
    if table == "demands" and include_axes and not (group_by or pivot is not None):
        _loss_bars(
            page, matched, "loss", largest="most" if demand_cases is not None else None
        )
    status = "partial" if missing else "ready"
    has_demands = load is not None or any(
        row.demand_readings is not None for row in study.rows
    )
    tables = [
        dict(
            key=key,
            label=label,
            available=enabled,
            **(
                {}
                if enabled
                else _reading_reason(
                    "readings-unavailable",
                    message=f"{label} are unavailable for the selected cases.",
                )
            ),
        )
        for key, label in _TABLES.items()
        for enabled in (
            (available > 0)
            if key == table and key in {"demands", "link_loads"}
            else (
                not timed
                if key == "cases"
                else bool(study.rows)
                if key == "runs"
                else any(row.cost is not None for row in study.rows)
                if key == "cost"
                else (has_demands and not timed)
                if key == "demands"
                else load is not None and bool(bases) and not timed
            ),
        )
    ]

    points = study.point_names(selection, axis) if include_axes else {}

    def wire(row: Object) -> Object:
        result = _wire(row, called)
        if point := points.get(row.get("row", "")):
            result["point"] = point
        if cell_text:
            result["cell_text"] = {
                column.key: _table_cell_text(row, field, called)
                for column in columns
                if column.kind == "dimension"
                and (field := fields.get(column.key)) is not None
                and column.key != "failure_group"
            }
        return result

    weight_kind = _weight_kind(matched or raw_rows)
    demand_weights = (
        {
            "occurrences": {"hit": "Draws with loss", "weight": "Draws"},
            "chance": {
                "hit": "Probability weight with loss",
                "weight": "Probability weight",
            },
        }.get(weight_kind or "", {"hit": "Weight of cases with loss"})
        if include_axes and table == "demands"
        else {}
    )

    def table_label(column: Column) -> Object:
        label = demand_weights.get(column.source_metric or column.key)
        if label is None:
            return {}
        _, separator, category = column.label.partition(" · ")
        return {"display_label": label + separator + category}

    return dict(
        status=status,
        title=screen_title(study.report, selection.get("question"), study.expected),
        snapshot=snapshot,
        source=study.source,
        progress=study.progress,
        selection=selection,
        group_by=list(group_by),
        pivot=pivot,
        value=value,
        sort=list(sort),
        table=table,
        tables=tables,
        available_columns=available_columns,
        filters=filters,
        matched=matched_count,
        **({"row_coverage": row_coverage.view()} if row_coverage is not None else {}),
        runs=table_runs(study, selection),
        missing=missing[:25] if include_axes else missing,
        **(
            dict(
                axis=axis,
                choices=choices,
                missing_count=sum(entry.get("cases", 1) for entry in missing),
                missing_omitted=sum(entry.get("cases", 1) for entry in missing[25:]),
                offset=offset,
                previous=f"{tag}:{max(0, offset - limit)}" if offset else None,
            )
            if include_axes
            else {}
        ),
        **(
            {
                "reason": "no-link-directions",
                "state": "No link directions",
                "message": "No link directions are available for the selected cases.",
            }
            if table == "link_loads" and not available
            else {}
        ),
        available=available,
        columns=[
            {
                **column.view(rows),
                **table_label(column),
                **(
                    {"numeric": True}
                    if include_axes and axes.get(column.key, {}).get("numeric")
                    else {}
                ),
            }
            for column in columns
        ],
        rows=[wire(row) for row in page],
        summary=_wire(summary, called),
        total=total,
        next=f"{tag}:{stop}" if stop < total else None,
    )
