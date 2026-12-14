"""Named run outcomes and exact observations from attached or published answers."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field, fields
from fractions import Fraction
from functools import cached_property
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, cast

if TYPE_CHECKING:
    from netlab_model import (
        Answer,
        ForwardingFailure,
        Model,
        Refusal,
        Request,
        Results,
        ResultStudy,
        Study,
    )
    from netlab_model import (
        TimeStudy as ModelTimeStudy,
    )

    from .jobs import ModelJob

_Data = dict[str, Any]
_Amount = int | str | Fraction
_OutcomeStatus = Literal["answered", "refused", "not_answered"]
_Task = tuple[str, str, str | Mapping[str, Any]]
_Direction = tuple[str, str, str | None]


@dataclass(frozen=True, slots=True)
class Quantity:
    """An exact physical amount in the declared rate, time or rate × time unit."""

    amount: Fraction
    unit: str | tuple[str, str]


@dataclass(frozen=True, slots=True)
class Leaf:
    """Delivery for one expansion of a named demand."""

    demand: str
    expansion: int
    sources: tuple[str, ...]
    destinations: tuple[str, ...]
    delivered: Quantity


@dataclass(frozen=True, slots=True)
class Pair:
    """The capacity of one independently measured pair of endpoint groups."""

    sources: tuple[str, ...]
    destinations: tuple[str, ...]
    flow: Quantity


@dataclass(frozen=True, slots=True)
class Delay:
    """Measured delivery within a group's limit, or the group's refusal."""

    key: str | None
    limit: Quantity
    within: Quantity | None = None
    delivered: Quantity | None = None
    offered: Quantity | None = None
    refusal: Mapping[str, Any] | None = None

    @property
    def share(self) -> Fraction | None:
        if self.within is not None and self.offered is not None and self.offered.amount:
            return self.within.amount / self.offered.amount
        return None


@dataclass(frozen=True, slots=True)
class _Search:
    stop_reason: str
    bound: Fraction | None
    best_probe: int | None


def _search_facts(
    studies: tuple[ResultStudy, ...],
) -> tuple[tuple[_Search | None, ...], ...]:
    return tuple(
        tuple(
            _Search(search.stop_reason, _fraction(search.bound), search.best_probe)
            if item is not None and (search := item.search) is not None
            else None
            for item in study.evidence or ()
        )
        for study in studies
    )


def _fraction(value: _Amount | None) -> Fraction | None:
    return None if value is None else Fraction(value)


def _facts(value: Any) -> Any:
    """Detach structured observation facts, preserving their order."""
    if isinstance(value, Mapping):
        return {key: _facts(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return tuple(_facts(item) for item in value)
    return value


def _issue(refusal: Refusal) -> _Data:
    from netlab_model import Index

    return {
        "rule": refusal.rule,
        "message": refusal.message,
        "elements": list(refusal.elements),
        "missing_rule": refusal.missing_rule,
        "places": [
            {
                "source": place.source,
                "line": place.line,
                "column": place.column,
                "key_path": [
                    {"position": step.position} if isinstance(step, Index) else step
                    for step in place.key_path
                ],
            }
            for place in refusal.places
        ],
    }


def _reason(issues: tuple[_Data, ...], missing: tuple[str, ...] = ()) -> str | None:
    if missing:
        return "Missing inputs: " + ", ".join(missing)
    if issues:
        return "\n".join(
            issue.get("message")
            or (
                "Missing inputs: " + ", ".join(issue["names"])
                if issue.get("names")
                else issue["rule"]
            )
            for issue in issues
        )
    return None


def _resolve(model: Model, selector: str) -> str:
    """Return one resolved question, independent of prerequisite ordering."""
    from netlab_model import question_order

    question_order(model, (selector,))
    (row,) = model.questions.rows((selector,))
    return model.questions.addresses[int(row)]


def _output_flags(outputs: object) -> dict[str, bool]:
    """Get enabled static flags from the sole public option type."""
    if outputs is None:
        return {}
    from ngraph import Outputs

    if not isinstance(outputs, Outputs):
        raise ValueError(f"outputs: expected ngraph.Outputs, got {outputs!r}")
    enabled = {}
    for option in fields(Outputs):
        value = getattr(outputs, option.name)
        if type(value) is not bool:
            raise ValueError(
                f"outputs.{option.name}: expected True or False, got {value!r}"
            )
        if value:
            enabled[option.name] = True
    return enabled


def _time_selection(options: Mapping[str, Any]) -> _Data:
    return {
        "delivery": options["delivery"],
        "tables_at": tuple(Fraction(value) for value in options["tables_at"]),
    }


@dataclass(frozen=True)
class _LiveStudy:
    study: Study
    request: Request
    demands: tuple[str, ...]
    search: tuple[_Search | None, ...] = ()

    @cached_property
    def facts(self) -> _Data:
        from netlab_model import project_study

        return cast(_Data, project_study(self.study))


@dataclass(frozen=True, slots=True, eq=False)
class Case:
    """One static case, addressed by study name, plan state and case index."""

    _saved_study: _Data | None = field(repr=False)
    _index: int = field(repr=False)
    _kind: str = field(repr=False)
    _unit: str = field(repr=False)
    _q: Fraction = field(repr=False)
    _time_unit: str | None = field(repr=False)
    _has_loads: bool = field(repr=False)
    _live: _LiveStudy | None = field(default=None, repr=False)
    _delay_bounds: tuple[tuple[str | None, Fraction], ...] = field(
        default=(), repr=False
    )

    @property
    def _study(self) -> _Data:
        if self._live is not None:
            return self._live.facts
        assert self._saved_study is not None
        return self._saved_study

    @property
    def _case(self) -> _Data:
        return self._study["cases"][self._index]

    @property
    def study(self) -> str | None:
        if self._live is not None:
            return self._live.study.name
        return self._study["name"]

    @property
    def state(self) -> tuple[_Task, ...]:
        return _facts(self._study["state"])

    @property
    def drained(self) -> _Data:
        return _facts(self._study["drained"])

    @property
    def index(self) -> int:
        return self._index

    @property
    def causes(self) -> tuple[_Data, ...]:
        return _facts(self._case["causes"])

    @property
    def down(self) -> _Data:
        return _facts(self._case["down"])

    @property
    def drop(self) -> _Data:
        return _facts(self._case["drop"])

    @property
    def circuits(self) -> tuple[_Data, ...]:
        return _facts(self._case["circuits"])

    @property
    def trace(self) -> _Data | None:
        return _facts(self._case.get("trace"))

    @property
    def seed(self) -> int | None:
        return self._study.get("seed")

    @property
    def iterations(self) -> int | None:
        return self._study.get("iterations")

    @property
    def weight(self) -> Fraction | int:
        if self.weight_kind == "occurrences":
            return self._case["occurrences"]
        return Fraction(self._case["chance"])

    @property
    def weight_kind(self) -> Literal["chance", "occurrences"]:
        return "occurrences" if self._study["kind"] == "drawn" else "chance"

    @property
    def failure(self) -> ForwardingFailure | None:
        if self._live is not None:
            return self._live.study.failure(self.index)
        if (failure := self._case.get("failed")) is None:
            return None
        from netlab_model import ForwardingFailure

        return ForwardingFailure(**failure)

    def _error(self, name: str, reason: str) -> ValueError:
        return ValueError(
            f"Study {self.study!r}, case {self.index} in state {self.state!r}: "
            f"{name} is unavailable: {reason}"
        )

    def _check(self, name: str, *kinds: str) -> None:
        if (failure := self.failure) is not None:
            raise self._error(name, failure.message)
        if self._kind not in kinds:
            raise self._error(name, f"inapplicable to {self._kind}")

    def _rate(self, counts: int) -> Quantity:
        return Quantity(self._q * int(counts), self._unit)

    def _demand_rates(
        self, name: Literal["offered", "delivered", "excused"]
    ) -> dict[str, Quantity]:
        self._check(name, "placement", "replay")
        if self._live is None:
            return {
                row["demand"]: self._rate(row[f"{name}_units"])
                for row in self._case["demands"]
            }
        values = self._live.study.value(name, self.index)
        return {
            demand: Quantity(Fraction(amount), self._unit)
            for demand, amount in zip(self._live.demands, values, strict=True)
        }

    @property
    def offered(self) -> dict[str, Quantity]:
        return self._demand_rates("offered")

    @property
    def delivered(self) -> dict[str, Quantity]:
        return self._demand_rates("delivered")

    @property
    def excused(self) -> dict[str, Quantity]:
        return self._demand_rates("excused")

    @property
    def table(self) -> str | None:
        self._check("table", "placement", "replay")
        if self._kind != "replay":
            return None
        if self._live is not None:
            return self._live.study.table(self.index)
        return self._case["table"]

    @property
    def leaves(self) -> tuple[Leaf, ...]:
        self._check("leaves", "placement", "replay")
        if self._live is not None:
            nodes = self._live.request.model.nodes.addresses
            return tuple(
                Leaf(
                    row.demand,
                    row.leaf.expansion,
                    tuple(nodes[i] for i in row.leaf.source),
                    tuple(nodes[i] for i in row.leaf.destination),
                    self._rate(row.units["delivered"]),
                )
                for row in self._live.study.delivery(self.index)
            )
        if self._kind == "placement":
            return tuple(
                Leaf(
                    row["demand"],
                    row["expansion"],
                    tuple(row["sources"]),
                    tuple(row["destinations"]),
                    self._rate(row["result"]["delivered_units"]),
                )
                for row in self._case["rows"]
            )
        ordinals: Counter[str] = Counter()
        leaves = []
        for row in self._case["pairs"]:
            name = row["demand"]
            leaves.append(
                Leaf(
                    name,
                    ordinals[name],
                    tuple(row["sources"]),
                    tuple(row["targets"]),
                    self._rate(row["delivered_units"]),
                )
            )
            ordinals[name] += 1
        return tuple(leaves)

    @property
    def pairs(self) -> tuple[Pair, ...]:
        self._check("pairs", "max_flow")
        if self._live is not None:
            study = self._live.study
            return tuple(
                Pair(sources, targets, Quantity(Fraction(flow), self._unit))
                for (sources, targets), flow in zip(
                    study.pairs, study.value("flow", self.index), strict=True
                )
            )
        return tuple(
            Pair(
                tuple(row["sources"]),
                tuple(row["destinations"]),
                self._rate(row["result"]["delivered_units"]),
            )
            for row in self._case["pairs"]
        )

    @property
    def scale(self) -> Fraction | None:
        self._check("scale", "max_scale")
        if self._live is not None:
            return _fraction(self._live.study.value("scale", self.index))
        return _fraction(self._case["scale"])

    def _search(self, name: str) -> _Search:
        self._check(name, "max_scale")
        if self._live is None:
            return _Search(
                self._case["stop_reason"],
                _fraction(self._case["bound"]),
                self._case["best_probe"],
            )
        search = self._live.search[self.index]
        assert search is not None
        return search

    @property
    def stop_reason(self) -> str:
        return self._search("stop_reason").stop_reason

    @property
    def bound(self) -> Fraction | None:
        return self._search("bound").bound

    @property
    def best_probe(self) -> int | None:
        return self._search("best_probe").best_probe

    @property
    def delay_within(self) -> tuple[Delay, ...]:
        self._check("delay_within", "placement", "replay")
        if self._live is None:
            groups = self._case.get("delay_within")
        else:
            from netlab_model import DelayWithin

            native = self._live.study.delay_within(self.index)
            groups = (
                None
                if native is None
                else [
                    {
                        "within": group.within,
                        "delivered": group.delivered,
                        "offered": group.offered,
                    }
                    if isinstance(group, DelayWithin)
                    else {
                        "kind": group.kind,
                        "demand": group.demand,
                        "message": group.message,
                    }
                    for group in native
                ]
            )
        if groups is None:
            raise self._error("delay_within", "no delay bound was measured")
        assert self._time_unit is not None
        readings = []
        for group, (key, limit) in zip(groups, self._delay_bounds, strict=True):
            quantity = Quantity(limit, self._time_unit)
            if "within" in group:
                readings.append(
                    Delay(
                        key,
                        quantity,
                        self._rate(group["within"]),
                        self._rate(group["delivered"]),
                        self._rate(group["offered"]),
                    )
                )
            else:
                position = group["demand"]
                demand = (
                    self._case["demands"][position]["demand"]
                    if self._live is None
                    else self._live.demands[position]
                )
                readings.append(
                    Delay(
                        key,
                        quantity,
                        refusal={
                            "kind": group["kind"],
                            "demand": demand,
                            "message": group["message"],
                        },
                    )
                )
        return tuple(readings)

    @property
    def loads(self) -> dict[tuple[str, str], dict[_Direction, Quantity]]:
        self._check("loads", "placement")
        if not self._has_loads:
            raise self._error("loads", "not requested")
        if self._live is not None:
            return _live_loads(self._live, self.index, self._unit)
        loads = {}
        for row in self._case["scopes"]:
            scope = row["scope"]
            directions = {}
            for link, values in row["loads"].items():
                if isinstance(values, dict):
                    directions.update(
                        ((link, sender, None), Quantity(Fraction(amount), self._unit))
                        for sender, amount in values.items()
                    )
                else:
                    directions.update(
                        (
                            (link, direction["from"], direction["to"]),
                            Quantity(Fraction(direction["value"]), self._unit),
                        )
                        for direction in values
                    )
            loads[(scope["kind"], scope["address"])] = directions
        return loads


def _live_loads(
    live: _LiveStudy, index: int, unit: str
) -> dict[tuple[str, str], dict[_Direction, Quantity]]:
    request = live.request
    model, network = request.model, request.network
    names, nodes = model.links.addresses, model.nodes.addresses
    multiplicity = Counter(names)
    rows = tuple(map(int, network.link_rows))
    directions = []
    for wire, a, b in zip(rows, map(int, network.a), map(int, network.b), strict=True):
        link, left, right = names[wire], nodes[a], nodes[b]
        multiple = multiplicity[link] > 1
        directions.append(
            (
                (a, (link, left, right if multiple else None)),
                (b, (link, right, left if multiple else None)),
            )
        )
    return {
        scope: {
            direction: Quantity(Fraction(values[sender]), unit)
            for pair, values in zip(
                directions, live.study.loads(index, rows, scope=scope), strict=True
            )
            for sender, direction in pair
        }
        for scope in live.study.scopes
    }


@dataclass(frozen=True, slots=True)
class TimeDelivery:
    demand: str
    expansion: int
    interval: tuple[Quantity, Quantity]
    offered: Quantity
    delivered: Quantity
    excused: Quantity
    loss: Mapping[str, Quantity]


@dataclass(frozen=True, slots=True)
class TableCapture:
    instant: Quantity
    status: str
    table: str | None
    reason: str | Mapping[str, Any] | None


def _period(period: Sequence[_Amount], unit: str) -> tuple[Quantity, Quantity]:
    start, end = period
    return Quantity(Fraction(start), unit), Quantity(Fraction(end), unit)


@dataclass(frozen=True, slots=True, eq=False)
class TimeRun:
    """One exact or sampled time run, including incomplete covered intervals."""

    _row: _Data = field(repr=False)

    @property
    def study(self) -> str | None:
        return self._row["context"].get("study")

    @property
    def task(self) -> _Task | None:
        return _facts(self._row["context"].get("task"))

    @property
    def index(self) -> int:
        return self._row["context"]["case"]

    @property
    def occurrence(self) -> int | None:
        return self._row["context"].get("occurrence")

    @property
    def control(self) -> bool:
        return self._row["context"].get("control", False)

    @property
    def causes(self) -> tuple[_Data, ...]:
        return _facts(self._row["case"]["causes"])

    @property
    def weight(self) -> Fraction | int:
        case = self._row["case"]
        return Fraction(case["chance"]) if "chance" in case else case["count"]

    @property
    def weight_kind(self) -> Literal["chance", "occurrences"]:
        return "chance" if "chance" in self._row["case"] else "occurrences"

    @property
    def status(self) -> str:
        return self._row["run"]["status"]

    @property
    def reason(self) -> str | _Data | None:
        return _facts(self._row["run"].get("reason"))

    @property
    def covered(self) -> tuple[Quantity, Quantity]:
        run = self._row["run"]
        return _period(run["covered"], run["time_unit"])

    @property
    def horizon(self) -> Quantity:
        run = self._row["run"]
        return Quantity(Fraction(run["horizon"]), run["time_unit"])

    @property
    def lost(self) -> Quantity | None:
        from .metrics.time import _covered_loss

        value = _covered_loss(self._row)
        run = self._row["run"]
        return (
            None
            if value is None
            else Quantity(value, (run["rate_unit"], run["time_unit"]))
        )

    @property
    def convergence(self) -> Quantity | None:
        start = self._row["convergence"].get("start")
        return (
            None
            if start is None
            else Quantity(Fraction(start), self._row["run"]["time_unit"])
        )

    @property
    def delivery(self) -> tuple[TimeDelivery, ...] | None:
        rows = self._row.get("delivery")
        if rows is None:
            return None
        run = self._row["run"]
        unit = run["rate_unit"]
        return tuple(
            TimeDelivery(
                row["leaf"]["demand"],
                row["leaf"]["expansion"],
                _period(row["interval"], run["time_unit"]),
                Quantity(Fraction(row["offered"]), unit),
                Quantity(Fraction(row["delivered"]), unit),
                Quantity(Fraction(row["excused"]), unit),
                {
                    reason: Quantity(Fraction(amount), unit)
                    for reason, amount in row["loss"].items()
                },
            )
            for row in rows
        )

    @property
    def tables_at(self) -> tuple[TableCapture, ...] | None:
        captures = self._row.get("tables_at")
        if captures is None:
            return None
        unit = self._row["run"]["time_unit"]
        return tuple(
            TableCapture(
                Quantity(Fraction(row["instant"]), unit),
                row["status"],
                row.get("table"),
                _facts(row.get("reason")),
            )
            for row in captures
        )

    @property
    def events(self) -> tuple[_Data, ...]:
        unit = self._row["run"]["time_unit"]
        events = []
        for source in self._row["events"]:
            event = _facts(source)
            event["instant"] = Quantity(Fraction(source["instant"]), unit)
            cause = event.get("cause")
            if isinstance(cause, dict) and "interval" in cause:
                cause["interval"] = _period(cause["interval"], unit)
            events.append(event)
        return tuple(events)


@dataclass(frozen=True, slots=True)
class TimeStudy:
    """A time study's runs and its estimates over the weighted population."""

    seed: int | None
    iterations: int | None
    runs: tuple[TimeRun, ...]
    worst_loss: Quantity | None
    weighted_loss: Quantity | None
    largest_convergence: Quantity | None


def _time_study(
    study: _Data,
    *,
    worst_loss: _Amount | None,
    weighted_loss: _Amount | None,
    largest_convergence: _Amount | None,
) -> TimeStudy:
    runs = tuple(TimeRun(row) for row in study["runs"])
    if not runs:
        return TimeStudy(
            study.get("seed"), study.get("iterations"), runs, None, None, None
        )
    first = study["runs"][0]["run"]
    time = first["time_unit"]
    volume = (first["rate_unit"], time)
    return TimeStudy(
        study.get("seed"),
        study.get("iterations"),
        runs,
        None if worst_loss is None else Quantity(Fraction(worst_loss), volume),
        None if weighted_loss is None else Quantity(Fraction(weighted_loss), volume),
        None
        if largest_convergence is None
        else Quantity(Fraction(largest_convergence), time),
    )


def _violation_edge(request: Request, edge: tuple[int, int]) -> _Data:
    model = request.model
    wire, source = edge
    addresses = model.links.addresses
    name = addresses[wire]
    direction = {"link": name, "from": model.nodes.addresses[source]}
    if sum(other == name for other in addresses) > 1:
        ends = tuple(
            model.links.column(field).value_at(wire) for field in ("end_a", "end_b")
        )
        direction["to"] = cast(
            str, ends[1] if ends[0] == direction["from"] else ends[0]
        )
    return direction


@dataclass(frozen=True, slots=True, eq=False)
class Outcome:
    """One named Model question's answer or reason why it has none."""

    name: str
    type: str
    status: _OutcomeStatus
    duration: float | None
    answer: Answer[Study | ModelTimeStudy] | None = field(default=None, repr=False)
    missing_inputs: tuple[str, ...] = ()
    failure_seeds: tuple[int | None, ...] = ()
    _issues: tuple[_Data, ...] = field(default=(), repr=False)
    _observation: _Data | None = field(default=None, repr=False)
    _inner: _Data | None = field(default=None, repr=False)
    _search: tuple[tuple[_Search | None, ...], ...] = field(default=(), repr=False)
    _has_loads: bool = field(default=False, repr=False)

    @property
    def issues(self) -> tuple[_Data, ...]:
        return deepcopy(self._issues)

    @property
    def reason(self) -> str | None:
        return _reason(self._issues, self.missing_inputs)

    @property
    def evidence(self) -> _Data | None:
        return deepcopy(self._observation)

    @property
    def rate_unit(self) -> str | None:
        if self.answer is not None:
            return self.answer.rate_unit
        return None if self._inner is None else self._inner["rate_unit"]

    @property
    def q(self) -> Fraction | None:
        if self.answer is not None:
            return self.answer.q
        return None if self._inner is None else Fraction(self._inner["q"])

    @property
    def verdict(self) -> str | None:
        if self.answer is not None:
            return self.answer.verdict
        return None if self._inner is None else self._inner.get("verdict")

    @property
    def violations(self) -> tuple[_Data, ...]:
        if self._inner is not None:
            return tuple(
                {
                    **_facts(row),
                    "value": Fraction(row["value"]),
                    "limit": Fraction(row["limit"]),
                }
                for row in self._inner.get("violations", ())
            )
        answer = self.answer
        if answer is None or not answer.violating:
            return ()

        request = answer.request
        assert request is not None
        violations = []
        for witness in answer.violating:
            row = {
                "state": _facts(witness.state),
                "study": witness.study,
                "case": witness.case,
                "bound": witness.bound,
                "value": Fraction(witness.value),
                "limit": Fraction(witness.limit),
            }
            if witness.demands is not None:
                row["demands"] = witness.demands
            if witness.edge is not None:
                row["edge"] = _violation_edge(request, witness.edge)
            violations.append(row)
        return tuple(violations)

    def _published_cases(self, index: int | None = None) -> tuple[Case, ...]:
        """Read the checked cases of one study, or all studies in order."""
        q, unit = self.q, self.rate_unit
        assert self._inner is not None and q is not None and unit is not None
        result = self._inner["result"]
        studies = result["studies"]
        bounds = tuple(
            (group["key"], Fraction(group["limit"]))
            for group in result.get("delay_bounds", ())
        )
        return tuple(
            Case(
                study,
                case["index"],
                result["kind"],
                unit,
                q,
                result.get("time_unit"),
                self._has_loads,
                _delay_bounds=bounds,
            )
            for study in (studies if index is None else (studies[index],))
            for case in study["cases"]
        )

    @property
    def cases(self) -> tuple[Case, ...]:
        if self.status != "answered" or self.type == "loss_over_time":
            return ()
        if self._inner is not None:
            return self._published_cases()

        q, unit = self.q, self.rate_unit
        assert q is not None and unit is not None
        answer = self.answer
        assert answer is not None and answer.request is not None
        request = answer.request
        kind = "replay" if request.replays else self.type
        demands = tuple(request.model.demands.address(request.demands.rows))
        bounds = tuple(
            (bound.key, Fraction(bound.limit)) for bound in request.delay_bounds
        )
        cases = []
        for index, study in enumerate(cast("tuple[Study, ...]", answer.studies)):
            live = _LiveStudy(
                study, request, demands, self._search[index] if self._search else ()
            )
            cases.extend(
                Case(
                    None,
                    case_index,
                    kind,
                    unit,
                    q,
                    request.network.units.time,
                    self._has_loads,
                    live,
                    _delay_bounds=bounds,
                )
                for case_index in range(len(study.cases.causes))
            )
        return tuple(cases)

    @property
    def time_studies(self) -> tuple[TimeStudy, ...]:
        if self.status != "answered" or self.type != "loss_over_time":
            return ()
        if self._inner is not None:
            assert self._observation is not None
            return tuple(
                _time_study(study, **metrics)
                for study, metrics in zip(
                    self._inner["result"]["studies"],
                    self._observation["time_metrics"],
                    strict=True,
                )
            )

        from importlib.metadata import version

        from netlab_model import project_answers

        from .metrics.time import _study_metrics

        answer = self.answer
        assert answer is not None and answer.request is not None
        document = project_answers(
            answer.request.model,
            (answer,),
            versions={"netlab-sim": version("netlab-sim")},
        )
        (inner,) = document["answers"]
        studies = []
        for study in inner["result"]["studies"]:
            metrics = _study_metrics(study)
            studies.append(
                _time_study(
                    study,
                    worst_loss=metrics.worst_loss,
                    weighted_loss=metrics.weighted_loss,
                    largest_convergence=metrics.largest_convergence,
                )
            )
        return tuple(studies)


@dataclass(frozen=True, slots=True, eq=False)
class Run(Mapping[str, Outcome]):
    """The effective Model, execution diagnostics and outcomes in Model order."""

    model: Model | None
    names: tuple[str, ...]
    workers: int | None
    status: str
    duration: float | None
    row: str | None = None
    timeout: float | None = None
    reuse_key: str | None = None
    reuse_refusal: str | None = None
    results: Results | tuple[Results, ...] | None = field(default=None, repr=False)
    _outcomes: dict[str, Outcome] = field(default_factory=dict, repr=False)
    _issues: tuple[_Data, ...] = field(default=(), repr=False)
    _outputs: dict[str, bool] | None = field(default_factory=dict, repr=False)
    _time_outputs: _Data | None = field(default=None, repr=False)
    _record: _Data | None = field(default=None, repr=False)
    _answers: dict[str, _Data] = field(default_factory=dict, repr=False)

    def __iter__(self) -> Iterator[str]:
        return iter(self._outcomes)

    def __len__(self) -> int:
        return len(self._outcomes)

    def __getitem__(self, selector: str) -> Outcome:
        if self.model is None:
            raise KeyError(selector)
        if selector in self._outcomes:
            return self._outcomes[selector]
        name = _resolve(self.model, selector)
        return self._outcomes[name]

    @property
    def issues(self) -> tuple[_Data, ...]:
        return deepcopy(self._issues)

    @property
    def reason(self) -> str | None:
        return _reason(self._issues)

    @property
    def outputs(self) -> dict[str, bool] | None:
        return None if self._outputs is None else self._outputs.copy()

    @property
    def time_outputs(self) -> _Data | None:
        return None if self._time_outputs is None else self._time_outputs.copy()

    @property
    def coordinates(self) -> _Data:
        return {} if self._record is None else deepcopy(self._record["coordinates"])

    @property
    def build(self) -> _Data | None:
        return None if self._record is None else deepcopy(self._record.get("build"))

    @property
    def input_files(self) -> tuple[_Data, ...]:
        if self._record is None:
            return ()
        return deepcopy(
            tuple(self._record.get("provenance", {}).get("input_files", ()))
        )


@dataclass(frozen=True, slots=True, eq=False)
class Batch(Mapping[str, Run]):
    """Published runs and an independent plan in submission order."""

    _runs: Mapping[str, Run] = field(repr=False)
    _plan: tuple[ModelJob, ...] = field(repr=False)

    def __init__(self, runs: dict[str, Run], plan: tuple[ModelJob, ...]) -> None:
        ordered = {job.row: runs[job.row] for job in plan}
        if len(ordered) != len(runs) or len(ordered) != len(plan):
            raise ValueError("Batch runs must match the plan's distinct rows")
        object.__setattr__(self, "_runs", MappingProxyType(ordered))
        object.__setattr__(self, "_plan", plan)

    @property
    def plan(self) -> tuple[ModelJob, ...]:
        return deepcopy(self._plan)

    def __getitem__(self, name: str) -> Run:
        return self._runs[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._runs)

    def __len__(self) -> int:
        return len(self._runs)


def _from_record(record: _Data, model: Model | None) -> Run:
    """Adopt the checked payload and index its existing answer objects."""
    settings = record["settings"]
    outputs = settings["outputs"]
    time_outputs = settings.get("time_outputs")
    answers = {}
    outcomes = {}
    if model is not None and record["questions"]:
        column = model.questions.column("type")
        rows = {name: index for index, name in enumerate(model.questions.addresses)}
        for item in record["questions"]:
            name = item["name"]
            observation = item["observation"]
            inner = None
            if observation is not None:
                (inner,) = observation["document"]["answers"]
                answers[name] = inner
            outcomes[name] = Outcome(
                name,
                cast(str, column.value_at(rows[name])),
                item["status"],
                item["duration"],
                missing_inputs=tuple(item["missing_inputs"]),
                failure_seeds=tuple(item["failure_seeds"]),
                _issues=tuple(item["issues"]),
                _observation=observation,
                _inner=inner,
                _has_loads=bool(outputs and outputs.get("loads")),
            )
    return Run(
        model,
        tuple(settings["names"] or ()),
        settings["workers"],
        record["status"],
        record["duration"],
        row=record["row"],
        timeout=settings["timeout"],
        reuse_key=record.get("reuse_key"),
        reuse_refusal=record.get("reuse_refusal"),
        _outcomes=outcomes,
        _issues=tuple(record["issues"]),
        _outputs=outputs,
        _time_outputs=None if time_outputs is None else _time_selection(time_outputs),
        _record=record,
        _answers=answers,
    )
