"""Bounded pages of evidence from the selected checked case."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from json import JSONEncoder
from typing import TYPE_CHECKING, TypeVar

from .views import _causes, _element, _fields, _items, _select, _witness, json_value

if TYPE_CHECKING:
    from .results import Outcome

_T = TypeVar("_T")
_SECTIONS = frozenset(
    {
        "causes",
        "down",
        "drop",
        "drained",
        "violations",
        "circuits",
        "demand_readings",
        "leaves",
        "load_scopes",
        "load_directions",
        "delay_within",
        "pairs",
    }
)
# Leave room for the inspection worker's response envelope.
_PAGE_BYTES = 4 * 1024**2 - 1024
# Match the inspection and HTTP encoders: compact JSON with ASCII escaping.
_ENCODER = JSONEncoder(allow_nan=False, separators=(",", ":"))


def _json_size(value: object, limit: int) -> int:
    amount = 0
    for chunk in _ENCODER.iterencode(value):
        amount += len(chunk)
        if amount > limit:
            break
    return amount


def _page(
    rows: Iterable[_T],
    render: Callable[[_T], dict],
    *,
    section: str,
    offset: int,
    limit: int,
) -> dict:
    total = 0
    selected = []
    for total, row in enumerate(rows, start=1):
        if offset < total <= offset + limit:
            selected.append(row)
    if offset > total:
        raise ValueError(f"{section} offset must be between zero and {total}")

    items: list[dict] = []
    page = {"offset": offset, "total": total, "items": items}
    remaining = _PAGE_BYTES - _json_size(page, _PAGE_BYTES)
    for row in selected:
        item = render(row)
        separator = len(_ENCODER.item_separator) if items else 0
        size = _json_size(item, remaining - separator) + separator
        if size > remaining:
            if not items:
                raise ValueError(
                    f"{section} item at offset {offset} exceeds the response size limit"
                )
            break
        items.append(item)
        remaining -= size
    return page


def _effects(elements: Mapping) -> Iterator[Mapping]:
    yield from ({"node": address} for address in elements["nodes"])
    yield from elements["links"]
    yield from elements["edges"]


def _scope(key: tuple[str, str]) -> dict[str, str]:
    kind, address = key
    return {"kind": kind, "address": address}


def fact_page(
    outcome: Outcome,
    case_index: int,
    *,
    section: str,
    offset: int = 0,
    limit: int = 32,
) -> dict:
    """Read one bounded section of evidence for a case in outcome order."""
    if not isinstance(section, str) or section not in _SECTIONS:
        raise ValueError("Unknown case evidence section")
    if type(offset) is not int or offset < 0:
        raise ValueError("Case evidence offset must be a nonnegative integer")
    if type(limit) is not int or not 1 <= limit <= 64:
        raise ValueError("Case evidence limit must be between 1 and 64")
    case = _select(outcome.cases, case_index, "Case offset")

    def page(rows: Iterable[_T], render: Callable[[_T], dict]) -> dict:
        return _page(rows, render, section=section, offset=offset, limit=limit)

    if section == "causes":
        return page(case.causes, lambda row: _causes((row,))[0])
    if section in ("down", "drop"):
        return page(_effects(case.down if section == "down" else case.drop), _element)
    if section == "drained":
        drained = (
            (kind, element)
            for kind, targets in case.drained.items()
            for element in _effects(targets)
        )
        return page(drained, lambda row: {"drain": row[0], **_element(row[1])})
    if section == "violations":
        coordinate = (case.study, case.state, case.index)
        witnesses = (
            row
            for row in outcome.violations
            if (row["study"], row["state"], row["case"]) == coordinate
        )
        return page(
            witnesses,
            lambda row: {
                **_witness(row, case.rate_unit),
                **_items(row, "study", "state", "case"),
            },
        )
    if section == "circuits":
        return page(case.circuits, json_value)
    if case.failure is None:
        if case.kind in ("placement", "replay"):
            if section == "demand_readings":
                delivered, excused = case.delivered, case.excused
                return page(
                    case.offered.items(),
                    lambda row: {
                        "demand": row[0],
                        "offered": json_value(row[1]),
                        "delivered": json_value(delivered[row[0]]),
                        "excused": json_value(excused[row[0]]),
                    },
                )
            if section == "leaves":
                return page(
                    case.leaves,
                    lambda row: _fields(
                        row,
                        "demand",
                        "expansion",
                        "sources",
                        "destinations",
                        "delivered",
                    ),
                )
            if section == "delay_within" and case.has_delay_reading:
                return page(
                    case.delay_within,
                    lambda row: _fields(
                        row,
                        "key",
                        "limit",
                        "within",
                        "delivered",
                        "offered",
                        "share",
                        "refusal",
                    ),
                )
        if case.has_loads and section in ("load_scopes", "load_directions"):
            loads = case.loads
            if section == "load_scopes":
                return page(
                    loads.items(),
                    lambda row: {
                        "scope": _scope(row[0]),
                        "direction_count": len(row[1]),
                    },
                )
            directions = (
                (scope, key, amount)
                for scope, values in loads.items()
                for key, amount in values.items()
            )
            return page(
                directions,
                lambda row: {
                    "scope": _scope(row[0]),
                    "load_key": list(row[1]),
                    "amount": json_value(row[2]),
                },
            )
        if section == "pairs" and case.kind == "max_flow":
            return page(
                case.pairs, lambda row: _fields(row, "sources", "destinations", "flow")
            )
    return page((), dict)
