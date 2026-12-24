"""The cases of one question as rows: what failed, what arrived and their order."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import TYPE_CHECKING, Any

from ._time_work import element_name
from ._view_summary import (
    _delivery,
    _in_order,
    _least_flow,
    _study_label,
    _total,
    answer_lines,
    delivery_lines,
    size_text,
)
from .views import _PAGE_BYTES, _case_ref, _cause_preview, _check_page, _encoded_size

if TYPE_CHECKING:
    from netlab_model import Model

    from .results import Case, Outcome

Ends = Mapping[str, Sequence[tuple[str, str]]]


def link_ends(model: Model) -> Ends:
    """The endpoint pairs of each link, one for every wire it stands for."""
    from netlab_model import resolved_network

    network = resolved_network(model)
    names, nodes = model.links.addresses, model.nodes.addresses
    ends: dict[str, list[tuple[str, str]]] = {}
    for row, a, b in zip(network.link_rows, network.a, network.b, strict=True):
        ends.setdefault(names[int(row)], []).append((nodes[int(a)], nodes[int(b)]))
    return ends


def link_name(link: str) -> str:
    """Shorten a generated link address, which repeats its ends in escaped form."""
    return link.rsplit("/", 1)[-1] if "%" in link else link


def _cause_name(cause: Mapping, ends: Ends) -> str:
    """Name what failed. An escaped link address gives way to the link's ends."""
    element = cause["element"]
    name = str(element_name(element)[1])
    if "link" in element:
        pairs = ends.get(name, ())
        pair = element.get("ends") or (pairs[0] if len(pairs) == 1 else None)
        short = link_name(name)
        if "from" in element:
            sender, receiver = element["from"], element.get("to")
            if receiver is None and pair is not None:
                receiver = pair[1] if pair[0] == sender else pair[0]
            name = f"{short} · from {sender}"
            if receiver is not None:
                name = f"{short} · {sender} → {receiver}"
        elif pair is not None and ("ends" in element or short != name):
            name = f"{short} · {pair[0]} ↔ {pair[1]}"
    effect = cause["effect"]
    return name if effect == "down" else f"{name} {effect.replace('_', ' ')}"


def _answer_text(case: Case) -> str:
    """Give the answer in one line; of several flows, the least."""
    lines = answer_lines(case)
    if len(lines) > 1:
        flow = _least_flow(case)
        return (
            f"least of {len(lines)} pairs: {_in_order([flow.amount], 6)[0]} {flow.unit}"
        )
    return lines[0] if lines else "no pairs"


class CaseRows:
    """The rows of one outcome, and the orders in which they can be read."""

    def __init__(self, outcome: Outcome) -> None:
        self._outcome = outcome
        self._cases = cases = outcome.cases
        self._ends = link_ends(cases[0].model) if cases else {}
        self._several = len(outcome.static_studies) > 1
        self._orders: dict[str, Sequence[int]] = {"case": range(len(cases))}
        if outcome.type == "placement":
            self._orders = {"loss": self._by_loss(), **self._orders}

    def _by_loss(self) -> list[int]:
        """Order as the summary judges: the first row is its worst case.

        Answered cases that count come first, then those without weight, then
        those without an answer. Equal losses keep the case order.
        """

        def key(offset: int) -> tuple[bool, bool, Fraction]:
            case = self._cases[offset]
            if case.failure is not None:
                return True, not case.weight, Fraction(0)
            return False, not case.weight, _total(case.delivered) - _total(case.offered)

        return sorted(range(len(self._cases)), key=key)

    def _row(self, offset: int, delivery: dict | None, text: str) -> dict:
        case = self._cases[offset]
        causes, omitted = _cause_preview(case.causes)
        row = {
            "ref": _case_ref(case, offset),
            "causes": causes,
            "names": [
                _cause_name(cause, self._ends) for cause in case.causes[: len(causes)]
            ],
            "study": (
                _study_label(case.study, case.state).strip() if self._several else None
            ),
            "size": size_text(case),
            "delivery": delivery,
            "text": text,
        }
        if omitted:
            row["causes_omitted"] = omitted
        return row

    def _rows(self, offsets: Sequence[int]) -> list[dict]:
        placed = {
            offset: _delivery(self._cases[offset])
            for offset in offsets
            if self._outcome.type == "placement" and self._cases[offset].failure is None
        }
        texts = dict(zip(placed, delivery_lines(list(placed.values())), strict=True))
        rows: list[dict] = []
        budget = _PAGE_BYTES - 2
        for offset in offsets:
            text = texts.get(offset) or _answer_text(self._cases[offset])
            row = self._row(offset, placed.get(offset), text)
            size = _encoded_size(row, budget - bool(rows))
            if size is None:
                if rows:
                    break
                raise ValueError("The case identity exceeds the response size limit")
            budget -= size + bool(rows)
            rows.append(row)
        return rows

    def page(
        self, order: str | None, case_index: int | None, offset: int, limit: int
    ) -> dict[str, Any]:
        _check_page(offset, limit)
        if order is None:
            order = next(iter(self._orders))
        if order not in self._orders:
            known = ", ".join(self._orders)
            raise ValueError(f"The cases of this question have the orders {known}")
        offsets, total = self._orders[order], len(self._cases)
        position = offset
        if case_index is not None:
            if type(case_index) is not int or not 0 <= case_index < total:
                raise ValueError(
                    f"Case offset must be a zero-based offset into {total} entries"
                )
            if offset:
                raise ValueError("Give the offset of a page or a case, not both")
            position = offsets.index(case_index)
            offset = position - position % limit
        elif offset and offset >= total:
            raise ValueError(
                f"Page offset must be a zero-based offset into {total} entries"
            )
        rows = self._rows(offsets[offset : offset + limit])
        if case_index is not None and position >= offset + len(rows):
            offset = position
            rows = self._rows(offsets[offset : offset + limit])
        return {
            "order": order,
            "orders": list(self._orders),
            "offset": offset,
            "total": total,
            "items": rows,
        }
