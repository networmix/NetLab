"""The largest scale, what holds it and the largest flow, against every cut."""

from __future__ import annotations

from fractions import Fraction
from typing import Any

import netlab_model

import netlab
from netlab._bottleneck import healthy_bottleneck

from .checks import Mismatch, _equal
from .cuts import Cuts, Side
from .reference import Object, _number

ERROR = Fraction(1, 10**5)
"""The part of all traffic within which the exact search may leave a cut open."""


def _exact(value: Object | None) -> Fraction | None:
    return None if value is None else Fraction(value["exact"])


class Limited:
    """One document: its answers and its cuts."""

    def __init__(self, document: Object) -> None:
        self.cuts, self.asked = Cuts(document), document["questions"]
        run = netlab.run(netlab_model.build_model(document), workers=1)
        self.most, self.flow = run["most"], run["flow"]
        for outcome in (self.most, self.flow):
            if outcome.status != "answered":
                raise Mismatch("answer", reason=str(outcome.reason))
        self.step = _number(self.asked["most"]["resolution"])
        ((self.case,),) = (self.most.cases,)
        self.steps = (self.case.scale or Fraction(0)) / self.step
        self.routing = document["domains"]["net"]["forwarding"]["routing"]

    def check_flow(self) -> None:
        """The largest flow is the smallest cut."""
        ((case,),) = (self.flow.cases,)
        ends = (self.asked["flow"][end] for end in ("source", "destination"))
        expected = self.cuts.largest_flow(*ends) * self.cuts.quantum
        (pair,) = case.pairs
        _equal("largest flow", pair.flow.amount, expected)

    def check_scale(self) -> None:
        """No routing passes a cut, and one pooled demand on any paths reaches it."""
        cuts, asked = self.cuts, self.asked["most"]
        _equal("whole steps", self.steps.denominator, 1)
        lasts = [cuts.last(side, self.step) for side in cuts.sides(places=False)]
        last = Fraction(min(x for x in lasts if x is not None))
        if "up_to" in asked:
            last = min(last, _number(asked["up_to"]) / self.step)
        if self.steps > last:
            raise Mismatch("scale over a cut", found=self.steps, expected=last)
        if (
            self.routing == "centralized_te"
            and sum(len(d.pairs) for d in cuts.demands) == 1
        ):
            _equal("scale of one demand", self.steps, last)

    def check_boundary(self) -> str:
        """What the answer says of the boundary is true, and what is true it says."""
        cuts, found = self.cuts, healthy_bottleneck(self.most)
        if found is None:
            bound = self.asked["most"].get("up_to")
            _equal("no word on the limit", self.case.scale, _number(bound or 0))
            return "up to"
        view = found[1]
        now, after = int(self.steps), int(self.steps) + 1
        _equal("next", _exact(view["next_scale"]), after * self.step)
        _equal("scale", _exact(view["scale"]), self.case.scale)
        crossed = {s: cuts.last(s, self.step) for s in cuts.sides(places=True)}
        lasts = {side: last for side, last in crossed.items() if last is not None}
        if view["reason"] in ("one-place", "no-boundary-found"):
            # Without places to separate there is nothing to name.
            _equal(view["reason"], (lasts, view["boundary"]), ({}, None))
            return view["reason"]
        scale = after * self.step
        spare = min(cuts.room(side) - cuts.needed(side, scale) for side in lasts)
        total = sum(units for *_, units in cuts.offers(scale))
        established = view["status"] == "established"
        if view["reason"] is None and not established:
            # Large sums can leave a cut open, but only one that is almost full.
            if abs(spare) > 2 * ERROR * total + 1:
                raise Mismatch("left open", spare=spare, total=total)
            answer = "open"
        else:
            _equal("established", established, spare < 0)
            answer = "established" if established else "ruled out"
        self._check_side(view["boundary"], lasts, now, answer == "open")
        return answer

    def _check_side(
        self, boundary: Object, lasts: dict[Side, int], now: int, is_open: bool
    ) -> None:
        cuts, step = self.cuts, self.step
        side = cuts.within(ref["id"] for ref in boundary["refs"])
        if boundary["direction"] == "in":
            side = cuts.nodes - side
        room, rate = cuts.room(side), cuts.quantum
        _equal("capacity", _exact(boundary["capacity"]), room * rate)
        needed = None if self.case.scale is None else cuts.needed(side, now * step)
        _equal("needed", _exact(boundary["needed"]), needed and needed * rate)
        following = cuts.needed(side, (now + 1) * step) * rate
        _equal("needed next", _exact(boundary["needed_next"]), following)
        _equal("limit", _exact(boundary["limit"]), lasts[side] * step)
        corridors = boundary["corridors"]
        capacity = sum(Fraction(x["capacity"]["exact"]) for x in corridors)
        _equal("corridors", capacity, room * rate)
        if (load := _exact(boundary["load"])) is not None:
            if not (needed or 0) * rate <= load <= room * rate:
                raise Mismatch("load", load=load, needed=needed, room=room)
        if not is_open:
            _equal("nearest", lasts[side], min(lasts.values()))
        # The search always tries every place alone, in both directions.
        over = (lasts[side] + 1) * step

        def share(one: Side) -> Fraction:
            return Fraction(cuts.room(one), cuts.needed(one, over))

        for place in cuts.places:
            inside = cuts.within([place])
            for one in (inside, cuts.nodes - inside):
                if lasts.get(one, lasts[side] + 1) <= lasts[side]:
                    if share(one) < share(side):
                        raise Mismatch("a place with a smaller share", place=place)

    def check(self) -> str:
        self.check_flow()
        self.check_scale()
        return self.check_boundary()


def check_limits(case: Object) -> Object:
    """All checks of one case. Shrinking removes documents from it."""
    first = Limited(case["document"])
    seen = [first.check()]
    if "renamed" in case:
        # Another order of equal paths can give another scale, and both are right.
        second = Limited(case["renamed"])
        seen.append(second.check())
        _equal("flow of other names", *(_flow(x) for x in (second, first)))
        if first.steps != second.steps:
            seen.append("other scale by names")
    return {"compared": seen}


def _flow(limited: Limited) -> Any:
    ((case,),) = (limited.flow.cases,)
    return [pair.flow.amount for pair in case.pairs]
