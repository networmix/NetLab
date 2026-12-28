"""Bounded pages of model routes and checked case evidence, and directional loads."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from json import JSONEncoder
from typing import TYPE_CHECKING, TypeVar, cast

from .views import (
    _case_choice,
    _causes,
    _demand_rows,
    _element,
    _encoded_size,
    _exact,
    _fields,
    _items,
    _reading,
    _select,
    _witness,
    json_value,
)

if TYPE_CHECKING:
    from ._view_graph import Frame, Graph, WireKey
    from .results import Case, Outcome, Quantity
    from .topology import DirectionSummary, Topology, WireSummary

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
_ROUTE_SECTIONS = {
    "segments": "physical",
    "carriers": "wire",
    "carried_wires": "physical",
}
_SCOPE_PREVIEW = 16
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


def scope_key(value: object) -> tuple[str, str] | None:
    """Read a forwarding scope selector; the case's own loads decide if it exists."""
    if value is None:
        return None
    if (
        not isinstance(value, Mapping)
        or set(value) != {"kind", "address"}
        or value["kind"] not in ("domain", "mesh")
        or not isinstance(value["address"], str)
    ):
        raise ValueError("A load scope needs kind domain or mesh and a text address")
    return value["kind"], value["address"]


def _known_scope(loads: Mapping, scope: tuple[str, str] | None) -> None:
    if scope is not None and scope not in loads:
        raise ValueError("The case has no such load scope")


def load_row(
    scope: tuple[str, str],
    wire: WireSummary,
    direction: DirectionSummary,
    amount: Quantity,
    capacity: Quantity,
) -> dict:
    """Name a direction's load in one scope and its share of the capacity left."""
    from ._screen_data import _reading_reason

    share = (
        _reading("observed", _exact(amount.amount / capacity.amount))
        if capacity.amount
        else _reading("unavailable") | _reading_reason("zero_capacity")
    )
    return {
        "direction": list(direction.identity),
        "wire": list(wire.identity),
        "amount": json_value(amount),
        "capacity": json_value(capacity),
        "configured": json_value(direction.capacity),
        "utilization": {**share, "basis": "in_force", "scope": _scope(scope)},
    }


def _directions(
    topology: Topology, frame: Frame | None
) -> list[tuple[int, WireSummary, DirectionSummary]]:
    """List shown directions in model order with their positions in a scope page."""
    rows = []
    for position, key in enumerate(topology.wires):
        if frame is None or frame.shows("wire", key):
            wire = topology.wire_summary(key)
            rows.extend(
                (2 * position + side, wire, direction)
                for side, direction in enumerate(wire.directions)
            )
    return rows


def load_reading(
    case: Case,
    topology: Topology,
    frame: Frame | None,
    scope: tuple[str, str] | None,
    budget: int | None,
    focus: dict | None = None,
) -> dict:
    """Read one scope's loads on the shown wires and the scopes to choose from.

    A single scope is selected without asking, and scopes are never added
    together. Within a byte budget, at most 16 scopes and the directions that
    fit are included. The rest continue on the named evidence page; the scope
    page repeats the frame's ``focus`` to count the same directions.
    """
    loads = case.loads
    _known_scope(loads, scope)
    keys = tuple(loads)
    if scope is None and len(keys) == 1:
        (scope,) = keys
    shown = _directions(topology, frame)
    selected = None if scope is None else _scope(scope)

    def view(
        items: list[dict],
        rows: list[dict],
        next_scope: int | None,
        next_row: int | None,
    ) -> dict:
        return {
            "status": "observed",
            "scope": selected,
            "scopes": {
                "total": len(keys),
                "not_received": len(keys) - len(items),
                "continuation": None
                if next_scope is None
                else {"section": "load_scopes", "focus": focus, "offset": next_scope},
                "items": items,
            },
            "coverage": None
            if scope is None
            else {
                "shown": len(shown),
                "received": len(rows),
                "not_received": len(shown) - len(rows),
            },
            "continuation": None
            if next_row is None
            else {"section": "load_directions", "scope": selected, "offset": next_row},
            "value": None if scope is None else rows,
        }

    remaining = budget
    if remaining is not None:
        # Reserve the widest counts and offsets that the final reading can carry.
        skeleton = view([], [], len(keys), 2 * len(topology.wires))
        remaining -= cast(int, _encoded_size(skeleton, 2**62))
        if scope is not None:
            remaining -= len(str(len(shown))) - 1

    def fit(items: Iterable[dict]) -> list[dict]:
        nonlocal remaining
        result: list[dict] = []
        for item in items:
            if remaining is not None:
                size = _encoded_size(item, remaining - bool(result))
                if size is None:
                    break
                remaining -= size + bool(result)
            result.append(item)
        return result

    listed = fit(
        {
            "scope": _scope(key),
            "nonzero": sum(
                bool(loads[key][direction.load_key].amount) for _, _, direction in shown
            ),
        }
        for key in (keys if budget is None else keys[:_SCOPE_PREVIEW])
    )
    rows: list[dict] = []
    if scope is not None:
        amounts, left = loads[scope], case.open_capacities
        rows = fit(
            load_row(
                scope,
                wire,
                direction,
                amounts[direction.load_key],
                left[direction.load_key],
            )
            for _, wire, direction in shown
        )
    return view(
        listed,
        rows,
        len(listed) if len(listed) < len(keys) else None,
        shown[len(rows)][0] if scope is not None and len(rows) < len(shown) else None,
    )


def fact_page(
    graph: Graph,
    outcome: Outcome | None,
    case_index: int | None,
    overlay: Topology | None,
    *,
    section: object,
    focus: object = None,
    scope: object = None,
    offset: object = 0,
    limit: object = 32,
) -> dict:
    """Read one bounded page of a model's routes or of a case's evidence."""
    if not isinstance(section, str) or (
        section not in _SECTIONS and section not in _ROUTE_SECTIONS
    ):
        raise ValueError("Unknown case evidence section")
    if type(offset) is not int or offset < 0:
        raise ValueError("Case evidence offset must be a nonnegative integer")
    if type(limit) is not int or not 1 <= limit <= 64:
        raise ValueError("Case evidence limit must be between 1 and 64")
    selected = scope_key(scope)
    if selected is not None and section != "load_directions":
        raise ValueError("Only directional load pages accept a scope")

    def page(rows: Iterable[_T], render: Callable[[_T], dict]) -> dict:
        return _page(rows, render, section=section, offset=offset, limit=limit)

    if section in _ROUTE_SECTIONS:
        expected = _ROUTE_SECTIONS[section]
        ref = graph.focus(focus)
        if ref is None or ref[0] != expected:
            raise ValueError(f"{section} requires a {expected} focus")
        if section == "segments":
            # A route lists each pass over a segment, including repeats.
            return page(
                graph.base.physical[cast(str, ref[1])].segments,
                lambda address: {"address": address},
            )
        if section == "carried_wires":
            carriers, wires = graph.base._wires_over(cast(str, ref[1]))

            def covered(wire: WireKey) -> dict:
                options = graph.base.wire_summary(wire).carriers
                return {
                    "wire": list(wire),
                    "whole": all(carrier.address in carriers for carrier in options),
                }

            found = page(wires, covered)
            found["rated_capacity"] = json_value(
                graph.base._carried_capacity(carriers, wires)
            )
            return found
        return page(
            graph.base.wire_summary(cast("WireKey", ref[1])).carriers,
            lambda carrier: {"address": carrier.address, "circuits": carrier.circuits},
        )
    if focus is not None and section != "load_scopes":
        raise ValueError("Only route, carrier and load scope pages accept focus")
    if outcome is None or overlay is None:
        raise ValueError("A model has route and carrier pages only")
    case = _select(outcome.cases, case_index, "Case offset")
    framed = graph.focus(focus)

    if section == "causes":
        return page(case.causes, lambda row: _causes((row,), graph.base)[0])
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
                return page(case.offered, _demand_rows(case))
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
                        "demands",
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
                # Count the directions of the frame that the case view shows.
                frame, _, _ = _case_choice(
                    outcome,
                    case,
                    cast(int, case_index),
                    graph,
                    overlay,
                    framed,
                )
                shown = _directions(graph.base, frame)
                return page(
                    loads.items(),
                    lambda row: {
                        "scope": _scope(row[0]),
                        "nonzero": sum(
                            bool(row[1][direction.load_key].amount)
                            for _, _, direction in shown
                        ),
                    },
                )
            _known_scope(loads, selected)
            shown = _directions(graph.base, None)
            scopes = tuple(loads) if selected is None else (selected,)
            left = case.open_capacities
            rows = (
                (key, wire, direction) for key in scopes for _, wire, direction in shown
            )
            return page(
                rows,
                lambda row: load_row(
                    row[0],
                    row[1],
                    row[2],
                    loads[row[0]][row[2].load_key],
                    left[row[2].load_key],
                ),
            )
        if section == "pairs" and case.kind == "max_flow":
            return page(
                case.pairs, lambda row: _fields(row, "sources", "destinations", "flow")
            )
    return page((), dict)
