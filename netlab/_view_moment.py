"""The network at one moment of a run in time, read like a static case."""

from __future__ import annotations

import json
from bisect import bisect_right
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import groupby, pairwise
from typing import TYPE_CHECKING, Any, NamedTuple, cast

from netlab_model import read_fraction

from ._time_work import field_value
from .results import Quantity, Run, TimeDelivery, TimeRun
from .topology import _case_effects

if TYPE_CHECKING:
    from .results import Case
    from .topology import Topology, _WireTable

_NOTHING: Mapping[str, tuple] = {"nodes": (), "links": (), "edges": ()}
_FIELDS = ("down", "drop", "circuits", "drained")


class Step(NamedTuple):
    """What holds from ``start`` until the next step: causes and consequences."""

    start: Fraction
    causes: tuple[Mapping[str, Any], ...]
    consequences: Mapping[str, Any]
    # The links whose capacity campaigns set, each with its configured capacity.
    capacities: tuple[tuple[Mapping[str, Any], Fraction], ...] = ()


def _link(name: Any) -> Mapping[str, Any]:
    return name if isinstance(name, Mapping) else {"link": name}


def _key(value: object) -> str:
    return json.dumps(value, sort_keys=True)


def _lasting(run: TimeRun) -> list[str]:
    """The first causes that the failure of the run holds to its end.

    The first case names each cause once, also one that an outage from the start holds
    as well, or alone. Every element that the failure picked has a ``failed`` event at 0.
    It names the set and the element, but not the effect.
    """
    causes = run._row["case"]["causes"]
    start = [e for e in run._row["events"] if not read_fraction(e["instant"])]
    outages = {
        _key(event["cause"]["cause"])
        for event in start
        if event["kind"] == "outage_start"
    }
    picked = {
        (event["cause"]["failure"], _key(event["element"]))
        for event in start
        if event["kind"] == "failed" and event["cause"]["kind"] == "case"
    }
    lasting = [cause for cause in causes if _key(cause) not in outages]
    # What only the failure can explain has its event. The others are left for the rest.
    picked -= {(cause["failure"], _key(cause["element"])) for cause in lasting}
    lasting += [
        cause
        for cause in causes
        if _key(cause) in outages
        and (cause["failure"], _key(cause["element"])) in picked
    ]
    return [_key(cause) for cause in lasting]


def steps(run: TimeRun) -> list[Step]:
    """Follow the events of a run; those of one instant take effect together."""
    first = run._row["case"]
    held = {name: first[name] for name in _FIELDS if name in first}
    held.setdefault("drained", {"soft": _NOTHING, "hard": _NOTHING})
    named = {_key(cause): cause for cause in first["causes"]}
    active = Counter(_lasting(run))
    nominal = {
        json.dumps(name, sort_keys=True): (
            _link(name),
            read_fraction(field_value(form)),
        )
        for field in run._set_fields
        if field["field"] == "capacity"
        for form in field["initial"]
        for _, name in form["targets"]
    }
    found = [
        Step(Fraction(0), tuple(first["causes"]), dict(held), (*nominal.values(),))
    ]
    for at, batch in groupby(run._row["events"], key=lambda row: row["instant"]):
        for event in batch:
            if event["kind"] in ("outage_start", "outage_end"):
                cause = event["cause"]["cause"]
                key = _key(cause)
                named[key] = cause
                active[key] += 1 if event["kind"] == "outage_start" else -1
            held.update(event.get("change", {}))
            if event["kind"] == "task_end" and "capacity" in event.get("set", {}):
                name = event["element"]["task"][2]
                value = read_fraction(field_value(event["set"]["capacity"]))
                nominal[json.dumps(name, sort_keys=True)] = _link(name), value
        causes = tuple(cause for key, cause in named.items() if active[key] > 0)
        step = Step(read_fraction(at), causes, dict(held), (*nominal.values(),))
        if step[1:] != found[-1][1:]:
            if step.start == found[-1].start:
                found.pop()
            found.append(step)
    return found


class _Leaf(NamedTuple):
    demand: str
    destinations: tuple[str, ...]
    offered: Quantity
    delivered: Quantity


@dataclass(frozen=True)
class Moment:
    """What a drawing reads of a case, for one interval of a run in time."""

    question: str
    study: str | None
    index: int
    rate_unit: str
    step: Step
    rows: Sequence[TimeDelivery]
    # The receivers of an expansion of a demand, asked only if they matter.
    receivers: Callable[[str, int], tuple[str, ...]]
    # Why each demand lost traffic is not known as it is for a placement.
    kind = "replay"
    failure = None
    state = ()

    @property
    def causes(self) -> tuple[Mapping[str, Any], ...]:
        return self.step.causes

    @property
    def link_capacities(self) -> tuple[tuple[Mapping[str, Any], Fraction], ...]:
        """The links whose capacity campaigns set, each with the one it has now."""
        return self.step.capacities

    def __getattr__(self, name: str) -> Any:
        if name in _FIELDS:
            return self.step.consequences[name]
        raise AttributeError(name)

    def _rates(self, name: str) -> dict[str, Quantity]:
        total: dict[str, Fraction] = {}
        for row in self.rows:
            amount = getattr(row, name).amount
            total[row.demand] = total.get(row.demand, Fraction(0)) + amount
        return {key: Quantity(value, self.rate_unit) for key, value in total.items()}

    def _total(self, name: str) -> Fraction:
        """The rate of all demands together, as a case gives it."""
        return sum((getattr(row, name).amount for row in self.rows), Fraction(0))

    @property
    def offered(self) -> dict[str, Quantity]:
        return self._rates("offered")

    @property
    def delivered(self) -> dict[str, Quantity]:
        return self._rates("delivered")

    @property
    def leaves(self) -> tuple[_Leaf, ...]:
        return tuple(
            _Leaf(
                row.demand,
                self.receivers(row.demand, row.expansion),
                row.offered,
                row.delivered,
            )
            for row in self.rows
        )

    def overlay(self, base: Topology) -> Topology:
        """Put what holds at this moment over the topology of the model."""
        case = cast("Case", self)
        effects = _case_effects(case, cast("_WireTable", base.wires))
        return replace(base, case=case, effects=effects)


class Moments:
    """The moments of one run: between them neither the state nor a rate changes."""

    def __init__(self, run: Run, question: str, timed: TimeRun) -> None:
        self._run, self._question, self._timed = run, question, timed
        self._steps = steps(timed)
        self._delivery = sorted(
            timed.delivery or (), key=lambda row: row.interval[0].amount
        )
        self.largest_loss = Fraction(0)
        self._last: tuple[Fraction, Moment] | None = None
        self._ends: dict[tuple[str, int], tuple[str, ...]] | None = None

    def _receivers(self, demand: str, expansion: int) -> tuple[str, ...]:
        if self._ends is None:
            from netlab_model import ask

            model = self._run.model
            assert model is not None
            request = ask(model, self._question)
            nodes = model.nodes.addresses
            names = [model.demands.addresses[int(row)] for row in request.demands.rows]
            self._ends = {
                (names[leaf.demand], leaf.expansion): tuple(
                    nodes[node] for node in leaf.destination
                )
                for leaf in request.leaves
            }
        return self._ends[demand, expansion]

    def _moment(self, step: Step, rows: Sequence[TimeDelivery]) -> Moment:
        return Moment(
            self._question,
            self._timed.study,
            self._timed.index,
            self._timed.rate_unit,
            step,
            rows,
            self._receivers,
        )

    def at(self, instant: Fraction) -> Moment:
        """The moment that holds at an instant."""
        if self._last is None or self._last[0] != instant:
            place = bisect_right(self._steps, instant, key=lambda step: step.start) - 1
            rows = [
                row
                for row in self._delivery
                if row.interval[0].amount <= instant < row.interval[1].amount
            ]
            self._last = instant, self._moment(self._steps[place], rows)
        return self._last[1]

    def all(self) -> Iterator[Moment]:
        """Every moment with another rate than the one before it."""
        bounds = sorted({at.amount for row in self._delivery for at in row.interval})
        starting: dict[Fraction, list[TimeDelivery]] = {}
        for row in self._delivery:
            starting.setdefault(row.interval[0].amount, []).append(row)
        held: list[TimeDelivery] = []
        for start, _ in pairwise(bounds):
            held = [row for row in held if row.interval[1].amount > start]
            held += starting.get(start, [])
            yield self._moment(self._steps[0], held)
