"""Diagnose a scale search that has no finite case placement."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .results import Case

_MESSAGES = {
    "scale-no-demand": "Every scale is feasible for this case: no demand is left under it",
    "scale-unbounded": "The search found no upper limit",
    "no-feasible-scale": "No scale fits at this resolution",
    "scale-offer-range": "The offer exceeds the supported range before a feasible scale is found",
}


def scale_message(reason: str) -> str | None:
    return _MESSAGES.get(reason)


def scale_stop(case: Case) -> str:
    """The recorded reason for a scale search without a best probe."""
    stop = case.stop_reason
    if stop == "unbounded":
        return "scale-no-demand" if _nothing_to_offer(case) else "scale-unbounded"
    return "scale-offer-range" if stop == "offer_range" else "no-feasible-scale"


def scale_stop_text(case: Case, *, local: bool = True) -> str:
    reason = scale_stop(case)
    if not local and reason == "scale-no-demand":
        return "Every scale is feasible, no demand is left under it"
    return _MESSAGES[reason]


def _nothing_to_offer(case: Case) -> bool:
    from netlab_model import flow_excused

    from ._planned import _open

    request = None if case._scale_source is None else case._scale_source()
    if request is None:
        return False
    down = frozenset(map(int, request.model.nodes.rows(case.down["nodes"])))
    amounts = request.case_amounts(case._scale_study, case.index)
    return not any(
        amount > 0
        and any(
            not flow_excused(sources, targets, down)
            for sources, targets, _ in _open(tree)
        )
        for amount, tree in zip(amounts, request.demand_trees, strict=True)
    )
