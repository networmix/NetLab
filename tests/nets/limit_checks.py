"""The largest scale, what holds it and the largest flow, against every cut."""

from __future__ import annotations

from collections import Counter
from fractions import Fraction
from typing import Any

import netlab_model

import netlab
from netlab._bottleneck import healthy_bottleneck

from .checks import Mismatch, _equal
from .cuts import Cuts, Side
from .reference import Object, _names, _number, read

ERROR = Fraction(1, 10**5)
"""The part of all traffic within which the exact search may leave a cut open."""


SAID = {
    ("established", None),
    ("not_established", "boundaries-ruled-out"),
    ("not_established", None),
}
"""Each status with its reason, where there is a boundary to name."""


def _exact(value: Object | None, unit: str | None = None) -> Fraction | None:
    if value is None:
        return None
    _equal("unit", value["unit"], unit)
    return Fraction(value["exact"])


def _rate(value: Object | None) -> Fraction | None:
    return _exact(value, "Gb/s")


class Limited:
    """One document: its answers and its cuts."""

    def __init__(self, document: Object) -> None:
        self.document = document
        self.cuts, self.asked = read(Cuts, document), document["questions"]
        run = netlab.run(netlab_model.build_model(document), workers=1)
        self.most, self.flow = run["most"], run["flow"]
        for outcome in (self.most, self.flow):
            if outcome.status != "answered":
                raise Mismatch("answer", error=str(outcome.reason))
        self.step = _number(self.asked["most"]["resolution"])
        ((self.case,),) = (self.most.cases,)
        self.steps = (self.case.scale or Fraction(0)) / self.step
        self.routing = document["domains"]["net"]["forwarding"]["routing"]

    def check_flow(self) -> None:
        """The largest flow is the smallest cut."""
        ((case,),) = (self.flow.cases,)
        ends = [_names(self.asked["flow"][end]) for end in ("source", "destination")]
        expected = self.cuts.largest_flow(*ends) * self.cuts.quantum
        (pair,) = case.pairs
        found = [sorted(pair.sources), sorted(pair.destinations)]
        _equal("ends of the flow", found, [sorted(set(names)) for names in ends])
        _equal("largest flow", (pair.flow.amount, pair.flow.unit), (expected, "Gb/s"))

    def check_scale(self) -> None:
        """No routing passes a cut, and one pooled demand on any paths reaches it."""
        cuts, asked = self.cuts, self.asked["most"]
        _equal("whole steps", self.steps.denominator, 1)
        if self.case.scale is not None:
            _equal("no scale is not zero", self.case.scale > 0, True)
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
        if self.routing == "shortest_paths":
            carried, whole = cuts.shortest(self.steps * self.step)
            if self.steps and not cuts.fits(carried):
                raise Mismatch("scale over the shortest paths", found=self.steps)
            if whole and self.steps < last:
                more, _ = cuts.shortest((self.steps + 1) * self.step)
                _equal("the next step fits its paths", cuts.fits(more), False)
        self.check_delivery(self.steps < last)

    def check_delivery(self, more: bool) -> None:
        """A placement delivers all at the scale, and not at the next step.

        NetLab places the traffic itself here, but in another question than the one
        that has found the scale.
        """
        asked = {"at": self.steps * self.step, "next": (self.steps + 1) * self.step}
        if not self.steps:
            del asked["at"]
        if "up_to" in self.asked["most"] and not more:
            del asked["next"]
        # A number that is written shorter than it is would ask for another scale.
        written = {
            k: int(x) if x.denominator == 1 else float(x) for k, x in asked.items()
        }
        written = {k: x for k, x in written.items() if _number(x) == asked[k]}
        if not written:
            return
        questions = {
            name: {"type": "placement", "demands": "**", "scale": scale}
            for name, scale in written.items()
        }
        document = self.document | {"questions": questions}
        run = netlab.run(netlab_model.build_model(document), workers=1)
        for name in questions:
            (case,) = run[name].cases
            offered = sum(rate.amount for rate in case.offered.values())
            units = sum(units for *_, units in self.cuts.offers(asked[name]))
            _equal("offered", offered, units * self.cuts.quantum, step=name)
            _equal("all is delivered", case.delivered == case.offered, name == "at")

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
        _equal("quantum", _rate(view["quantum"]), cuts.quantum)
        crossed = {s: cuts.last(s, self.step) for s in cuts.sides(places=True)}
        lasts = {side: last for side, last in crossed.items() if last is not None}
        said = view["status"], view["reason"]
        if not lasts:
            # Without places to separate there is nothing to name.
            reason = "one-place" if len(cuts.places) == 1 else "no-boundary-found"
            expected = ("not_established", reason), None
            _equal("nothing to name", (said, view["boundary"]), expected)
            return reason
        _equal("status and reason", said in SAID, True, said=said)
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
        inside = [ref["id"] for ref in boundary["refs"]]
        side = cuts.within(inside)
        _equal("places", boundary["places"], inside)
        _equal("number of places", boundary["place_count"], len(set(inside)))
        _equal("direction", boundary["direction"] in ("in", "out"), True)
        if inwards := boundary["direction"] == "in":
            side = cuts.nodes - side
        room, rate = cuts.room(side), cuts.quantum
        _equal("capacity", _rate(boundary["capacity"]), room * rate)
        needed = None if self.case.scale is None else cuts.needed(side, now * step)
        _equal("needed", _rate(boundary["needed"]), needed and needed * rate)
        following = cuts.needed(side, (now + 1) * step) * rate
        _equal("needed next", _rate(boundary["needed_next"]), following)
        _equal("limit", _exact(boundary["limit"]), lasts[side] * step)
        load = _rate(boundary["load"])
        if load is not None:
            if not (needed or 0) * rate <= load <= room * rate:
                raise Mismatch("load", load=load, needed=needed, room=room)
        self._check_corridors(boundary, set(inside), inwards, load)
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

    def _check_corridors(
        self, boundary: Object, inside: set[str], inwards: bool, load: Fraction | None
    ) -> None:
        """Each corridor has its place inside first, and what its lines carry together."""
        place, rate = self.cuts.place, self.cuts.quantum
        expected: Counter[tuple[str, str]] = Counter()
        for start, end, units in self.cuts.lines:
            # The lines out of a boundary, or into it, by the direction that it has.
            ends = (place[end], place[start]) if inwards else (place[start], place[end])
            if ends[0] in inside and ends[1] not in inside:
                expected[ends] += units
        found, loads = {}, []
        for corridor in boundary["corridors"]:
            ends = tuple(ref["id"] for ref in corridor["refs"])
            _equal("ends of a corridor", tuple(corridor["ends"]), ends)
            found[ends] = _rate(corridor["capacity"])
            loads.append(_rate(corridor["load"]))
        _equal("corridors", found, {k: units * rate for k, units in expected.items()})
        _equal("number of corridors", boundary["corridor_count"], len(expected))
        _equal("one row of a corridor", len(loads), len(expected))
        if load is None:
            _equal("load of a corridor", set(loads) - {None}, set())
        else:
            _equal("load of the corridors", sum(loads), load)

    def check(self) -> str:
        self.check_flow()
        self.check_scale()
        return self.check_boundary()


def check_limits(case: Object) -> Object:
    """All checks of one case. Shrinking removes documents from it."""
    first, *others = (Limited(case[x]) for x in ("document", "renamed") if x in case)
    seen = [first.check()]
    for second in others:
        # Another order of equal paths can give another scale, and both are right.
        seen.append(second.check())
        _equal("flow of other names", *(_flow(x) for x in (second, first)))
        if first.steps != second.steps:
            seen.append("other scale by names")
    return {"compared": seen}


def _flow(limited: Limited) -> Any:
    ((case,),) = (limited.flow.cases,)
    return [pair.flow.amount for pair in case.pairs]
