"""Named run outcomes and exact observations from attached or published answers."""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field, replace
from fractions import Fraction
from functools import cached_property, partial
from json import dumps
from math import isfinite
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    Never,
    NotRequired,
    TypedDict,
    TypeGuard,
    TypeVar,
    cast,
    overload,
)

from ._demand_columns import DemandName, demand_column, demand_names
from ._limits import limit_label, limits_by_key, named_gate, named_violation

if TYPE_CHECKING:
    from pathlib import Path

    from netlab_model import (
        ActionTargets,
        Answer,
        CaseRows,
        ForwardingFailure,
        LoadSizeLimit,
        Model,
        QuestionLimit,
        Refusal,
        Refused,
        Request,
        RequestNetwork,
        Results,
        Study,
    )
    from netlab_model import (
        Place as ModelPlace,
    )
    from netlab_model import (
        TimeStudy as ModelTimeStudy,
    )

    from ._combined import PartReading, ReadingGap
    from ._recovery import Recovery
    from ._run_course import ConvergencePeriod, TrafficPeriod
    from ._screen_data import ScreenReason
    from ._time_work import (
        CampaignCourse,
        FieldValues,
        GroupHealth,
        PlanWork,
        RunFinish,
        TaskWork,
    )
    from .jobs import ModelJob
    from .metrics.model import StaticStudy
    from .plan import StudyPlan
    from .study import _FileReadings

_Data = dict[str, Any]
_Amount = int | str | Fraction
_OutcomeStatus = Literal["answered", "refused", "not_answered"]
_CaseKind = Literal["placement", "replay", "max_scale", "max_flow"]
_Task = tuple[str, str, str | Mapping[str, Any]]
_StateTask = _Task | tuple[str, str, str | Mapping[str, Any], str]
_Direction = tuple[str, str, str | None]
_DelayBound = tuple["int | None", "str | None", Fraction]
_Offset = int | float | Fraction
_Loads = bool | tuple[str, ...]
_Default = TypeVar("_Default")


class _Position(TypedDict):
    position: int


_PathStep = str | int | float | bool | _Position


class Place(TypedDict):
    """Where a diagnostic points to in a source.

    ``key_path`` leads to the field. A key that is not a valid name can be a
    boolean there.
    """

    source: str
    line: int
    column: int
    key_path: list[_PathStep]


class Issue(TypedDict):
    """One diagnostic attached to a run or question."""

    rule: str
    message: NotRequired[str]
    elements: NotRequired[list[str]]
    missing_rule: NotRequired[str | None]
    names: NotRequired[list[str]]
    places: NotRequired[list[Place]]
    args: NotRequired[dict[str, str | int | float | None]]
    causes: NotRequired[list[dict]]
    requested: NotRequired[object]
    applied: NotRequired[None]


@dataclass(frozen=True, slots=True)
class Quantity:
    """An exact physical amount in the declared rate, time or rate × time unit."""

    amount: Fraction
    unit: str | tuple[str, str]

    def __repr__(self) -> str:
        from netlab_model import display_number

        return f"Quantity(amount={display_number(self.amount)}, unit={self.unit!r})"


@dataclass(frozen=True, slots=True)
class Leaf:
    """Delivery for one expansion of a named demand.

    ``offered`` is zero when all its sources or all its destinations failed,
    because the case excuses it.
    """

    demand: str
    expansion: int
    sources: tuple[str, ...]
    destinations: tuple[str, ...]
    delivered: Quantity
    offered: Quantity


@dataclass(frozen=True, slots=True)
class Pair:
    """The capacity of one independently measured pair of endpoint groups."""

    sources: tuple[str, ...]
    destinations: tuple[str, ...]
    flow: Quantity


@dataclass(frozen=True, slots=True)
class ScaleOffer:
    """What the demands of a ``max_scale`` case ask at a scale of 1.

    The scale multiplies ``offered``. ``excused`` is the rate of the traffic whose
    sources or destinations have all failed.
    """

    offered: Quantity
    excused: Quantity


@dataclass(frozen=True, slots=True)
class Delay:
    """Measured delivery within a group's limit, or the group's refusal.

    ``key`` is the place of the limit in the question's list and ``demands`` says
    what it selects. Both are None for a single number, which covers every demand.
    A pair in `within` or `share` gives the proven lower and upper bounds.
    """

    key: int | None
    demands: str | None
    limit: Quantity
    within: Quantity | tuple[Quantity, Quantity] | None = None
    delivered: Quantity | None = None
    offered: Quantity | None = None
    refusal: Mapping[str, Any] | None = None

    @property
    def share(self) -> Fraction | tuple[Fraction, Fraction] | None:
        if self.within is None or self.offered is None or not self.offered.amount:
            return None
        offered = self.offered.amount
        if isinstance(self.within, tuple):
            lower, upper = self.within
            return lower.amount / offered, upper.amount / offered
        return self.within.amount / offered


def _fraction(value: _Amount | None) -> Fraction | None:
    from netlab_model import read_fraction

    return None if value is None else read_fraction(value)


def _facts(value: Any) -> Any:
    """Detach structured observation facts, preserving their order."""
    if isinstance(value, Mapping):
        return {key: _facts(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return tuple(_facts(item) for item in value)
    return value


def _cause_weights(case: _Data) -> tuple[tuple[tuple[int, ...], Fraction], ...]:
    """Read each combination of a static case's causes, by position, and its weight."""
    from netlab_model import read_fraction

    rows = case["cause_weights"]
    return tuple((tuple(row["causes"]), read_fraction(row["weight"])) for row in rows)


def _causes_known(case: _Data, whole: bool) -> bool:
    # A table can replay a failure or drain without saying what caused it.
    return whole or bool(case["causes"])


def _takes_nothing(study: _Data, index: int = 0) -> bool:
    """Whether a static case has nothing out of service but what named work takes.

    Causes do not tell. A failure of an element that carries nothing leaves the
    network whole, and its case merges with the healthy one. A replayed table can
    come from a network with failures or drains, and its case has no causes.
    Named work drains elements or takes them down in every case of its state. The
    first case has this work alone and is the reference of the state.
    """
    case = study["cases"][index]
    if study["state"]:
        alone = study["cases"][0]
        return all(case[key] == alone[key] for key in ("circuits", "down", "drop"))
    if case["circuits"] or any(any(case[key].values()) for key in ("down", "drop")):
        return False
    return not any(any(kind.values()) for kind in study["drained"].values())


def _read_only(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType({key: _read_only(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(map(_read_only, value))
    return value


def _path_step(value: object, *, rule: str) -> TypeGuard[_PathStep]:
    if type(value) is bool:
        return rule == "invalid-name"
    if type(value) in (str, int):
        return True
    if type(value) is float:
        return isfinite(value)
    return (
        isinstance(value, dict)
        and value.keys() == {"position"}
        and type(value["position"]) is int
        and value["position"] >= 0
    )


def _issue_place(place: ModelPlace, rule: str) -> Place:
    from netlab_model import Index

    path: list[_PathStep] = []
    for step in place.key_path:
        encoded = {"position": step.position} if isinstance(step, Index) else step
        if not _path_step(encoded, rule=rule):
            # A refusal can point at an invalid key. Keep the enclosing path
            # and the original source position, while its message names the key.
            break
        path.append(encoded)
    return {
        "source": place.source,
        "line": place.line,
        "column": place.column,
        "key_path": path,
    }


def _issue(refusal: Refusal) -> Issue:
    issue: Issue = {
        "rule": refusal.rule,
        "message": refusal.message,
        "elements": list(refusal.elements),
        "missing_rule": refusal.missing_rule,
        "places": [_issue_place(place, refusal.rule) for place in refusal.places],
    }
    if refusal.args:
        issue["args"] = dict(refusal.args)
    return issue


def _refusal_issues(error: Refused) -> tuple[Issue, ...]:
    """The issues of a refusal, with the failure of the run that NetLab-Sim refused.

    A missing fact is told by its place alone, whichever run needs it first.
    """
    issues = tuple(map(_issue, error.refusals))
    causes = [
        {
            **cause,
            "element": {
                kind: list(name) if isinstance(name, tuple) else name
                for kind, name in cause["element"].items()
            },
        }
        for cause in getattr(error, "causes", ())
    ]
    for issue in issues:
        if causes and issue["rule"] != "missing-fact":
            issue["causes"] = causes
    return issues


def _warning_records(
    model: Model, locate: Callable[[ModelPlace], ModelPlace]
) -> list[_Data]:
    from netlab_model import (
        QuantityWarning,
        UnreadField,
        UnroutedLinkWarning,
        number_text,
    )

    from ._model_warnings import RefusedRouteWarning, platform_warnings, route_warnings

    records = []
    for warning in (
        *model.warnings,
        *platform_warnings(model),
        *route_warnings(model),
    ):
        warning = replace(warning, place=locate(warning.place))
        if isinstance(warning, UnroutedLinkWarning):
            row = {
                "code": warning.code,
                "place": _issue_place(warning.place, warning.code),
                "record": warning.record,
            }
            if warning.count > 1:
                row.update(count=warning.count, examples=list(warning.examples))
            records.append(row)
            continue
        if isinstance(warning, UnreadField):
            records.append(
                {
                    "code": warning.code,
                    "place": _issue_place(warning.place, warning.code),
                    "record": warning.record,
                    "field": warning.field,
                    "others": warning.others,
                    "needs": list(warning.needs),
                }
            )
            continue
        if isinstance(warning, QuantityWarning):
            row = {
                "code": warning.code,
                "place": _issue_place(warning.place, warning.code),
                "record": warning.record,
                "amount": number_text(warning.amount),
                "limit": number_text(warning.limit),
                "unit": warning.unit,
            }
            if warning.question is not None:
                row["question"] = warning.question
            records.append(row)
            continue
        if isinstance(warning, RefusedRouteWarning):
            row = {
                "code": warning.code,
                "place": _issue_place(warning.place, warning.code),
                "record": warning.record,
                "neighbour": warning.neighbour,
                "destination": warning.destination,
                "as_path": list(warning.as_path),
                "asn": warning.asn,
                "occurrences": warning.occurrences,
                "allowas_in": warning.allowas_in,
                "others": warning.others,
            }
            if warning.during is not None:
                row["during"] = warning.during
            records.append(row)
            continue
        records.append(
            {
                "code": warning.code,
                "place": _issue_place(warning.place, warning.code),
                "record": warning.record,
                "variables": list(warning.variables),
                "instances": warning.instances,
                "ends": [
                    {
                        "end": end.end,
                        "unmatched": end.unmatched,
                        "total": end.total,
                        "examples": list(end.examples),
                    }
                    for end in warning.ends
                ],
            }
        )
    return records


def _warning_message(record: _Data, *, include_place: bool = True) -> str:
    from netlab_model import (
        Index,
        Place,
        QuantityWarning,
        UnpairedEnd,
        UnpairedLinkEnds,
        UnreadField,
        UnroutedLinkWarning,
        read_fraction,
    )

    from ._model_warnings import RefusedRouteWarning

    place = record["place"]
    location = Place(
        place["source"],
        place["line"],
        place["column"],
        tuple(
            Index(step["position"]) if isinstance(step, dict) else step
            for step in place["key_path"]
        ),
    )
    warning: (
        QuantityWarning
        | UnpairedLinkEnds
        | UnreadField
        | RefusedRouteWarning
        | UnroutedLinkWarning
    )
    if record["code"] == "unpaired-link-ends":
        ends = tuple(
            UnpairedEnd(
                end["end"], end["unmatched"], end["total"], tuple(end["examples"])
            )
            for end in record["ends"]
        )
        warning = UnpairedLinkEnds(
            location,
            record["record"],
            tuple(record["variables"]),
            record["instances"],
            ends,
        )
    elif record["code"] == RefusedRouteWarning.code:
        facts = {
            key: value for key, value in record.items() if key not in ("code", "place")
        }
        warning = RefusedRouteWarning(
            place=location, **{**facts, "as_path": tuple(record["as_path"])}
        )
    elif record["code"] == UnroutedLinkWarning.code:
        warning = UnroutedLinkWarning(
            location,
            record["record"],
            record.get("count", 1),
            tuple(record.get("examples", ())),
        )
    elif record["code"] == UnreadField.code:
        warning = UnreadField(
            location,
            record["record"],
            record["field"],
            record["others"],
            tuple(record["needs"]),
        )
    else:
        warning = QuantityWarning(
            record["code"],
            location,
            record["record"],
            read_fraction(record["amount"]),
            read_fraction(record["limit"]),
            record["unit"],
            question=record.get("question"),
        )
    return str(warning) if include_place else warning.message


def warnings(model: Model, *, include_place: bool = True) -> tuple[_Data, ...]:
    """Return model warnings, with their location in the message by default."""
    return tuple(
        {**row, "message": _warning_message(row, include_place=include_place)}
        for row in _warning_records(model, lambda place: place)
    )


def _rejected_field(issue: Issue, row: str) -> str | None:
    places = issue.get("places", [])
    if issue["rule"] == "process-input" and len(places) == 1:
        place = places[0]
        path = place["key_path"]
        if place["source"] == f"<job:{row}>" and path and isinstance(path[0], str):
            return path[0]
    return None


def _reason(issues: tuple[Issue, ...], missing: tuple[str, ...] = ()) -> str | None:
    if missing:
        return "Missing inputs: " + ", ".join(missing)
    if issues:
        return "\n".join(
            issue.get("message")
            or (
                "Missing inputs: " + ", ".join(names)
                if (names := issue.get("names"))
                else issue["rule"]
            )
            for issue in issues
        )
    return None


def _resolve(model: Model, selector: str) -> str:
    """Return one resolved question, independent of prerequisite ordering."""
    from netlab_model import question_order

    question_order(model, (selector,))
    return model.questions.addresses[model.questions.row(selector)]


class _OutputError(ValueError):
    def __init__(self, message: str, *path: str | int) -> None:
        super().__init__(message)
        self.path = path


@dataclass(frozen=True, slots=True, eq=False, init=False)
class StaticSelection(Mapping[str, bool]):
    """The extra NetGraph readings to keep with static answers, given as flags.

    A job record cannot hold ``calls``, ``cost``, ``delay_distribution`` and
    ``forwarding``. Only an in-process run gives these.
    """

    _enabled: tuple[str, ...] = field(repr=False)

    def __init__(self, **flags: bool) -> None:
        from .run_record import OUTPUTS

        known = OUTPUTS | {"calls", "cost", "delay_distribution", "forwarding"}
        for name, enabled in flags.items():
            if name not in known:
                raise _OutputError(f"outputs.{name}: unknown flag", name)
            if type(enabled) is not bool:
                raise _OutputError(
                    f"outputs.{name}: expected True or False, got {enabled!r}", name
                )
        object.__setattr__(self, "_enabled", tuple(k for k, v in flags.items() if v))

    def __getitem__(self, name: str) -> bool:
        if name not in self._enabled:
            raise KeyError(name)
        return True

    def __iter__(self) -> Iterator[str]:
        return iter(self._enabled)

    def __len__(self) -> int:
        return len(self._enabled)


def _read_offset(value: object, name: str) -> Fraction:
    """Read an instant that is given as a number in the run's time unit."""
    from netlab_model import read_fraction

    if type(value) not in (int, float, Fraction) or (
        type(value) is float and not isfinite(value)
    ):
        raise ValueError(f"{name}: expected a finite number, got {value!r}")
    return read_fraction(cast(_Offset, value))


@dataclass(frozen=True, slots=True, eq=False, init=False)
class TimeSelection(Mapping[str, bool | tuple[_Offset, ...] | tuple[str, ...]]):
    """What a time run keeps: its delivery, forwarding tables and link loads.

    ``delivery`` keeps what each demand delivers over time. ``tables_at`` lists the
    instants at which the forwarding tables are captured. ``loads`` selects the links
    whose traffic and capacity a run keeps: True for every link, or a tuple of link
    addresses. The mapping names it only when set. Its addresses are checked against
    the model when a time question is asked. ``recovery`` keeps changes in
    forwarding and the steps that caused them. ``fullest`` keeps the link direction with
    the greatest share of its capacity in use, for each interval between changes.
    """

    delivery: bool
    tables_at: tuple[_Offset, ...]
    loads: _Loads
    recovery: bool
    fullest: bool

    def __init__(
        self,
        *,
        delivery: bool = False,
        tables_at: Sequence[_Offset] = (),
        loads: _Loads = False,
        recovery: bool = False,
        fullest: bool = False,
    ) -> None:
        flags = {"delivery": delivery, "recovery": recovery, "fullest": fullest}
        for name, flag in flags.items():
            if type(flag) is not bool:
                raise _OutputError(f"time_outputs.{name}: expected a boolean", name)
        if not isinstance(tables_at, Sequence) or isinstance(
            tables_at, (str, bytes, bytearray)
        ):
            raise _OutputError(
                "time_outputs.tables_at: expected an ordered sequence", "tables_at"
            )
        offsets = tuple(tables_at)
        for index, value in enumerate(offsets):
            if type(value) not in (int, float, Fraction) or (
                type(value) is float and not isfinite(value)
            ):
                raise _OutputError(
                    f"time_outputs.tables_at[{index}]: expected a finite number",
                    "tables_at",
                    index,
                )
        if isinstance(loads, tuple) and all(isinstance(name, str) for name in loads):
            loads = tuple(map(str.__str__, loads))
        elif type(loads) is not bool:
            raise _OutputError(
                "time_outputs.loads: expected a boolean or a tuple of link addresses",
                "loads",
            )
        object.__setattr__(self, "delivery", delivery)
        object.__setattr__(self, "tables_at", offsets)
        object.__setattr__(self, "loads", loads)
        object.__setattr__(self, "recovery", recovery)
        object.__setattr__(self, "fullest", fullest)

    def __getitem__(self, key: str) -> bool | tuple[_Offset, ...] | tuple[str, ...]:
        if key not in tuple(self):
            raise KeyError(key)
        return getattr(self, key)

    def __iter__(self) -> Iterator[str]:
        yield from ("delivery", "tables_at")
        if self.loads is not False:
            yield "loads"
        if self.recovery:
            yield "recovery"
        if self.fullest:
            yield "fullest"

    def __len__(self) -> int:
        return 2 + (self.loads is not False) + self.recovery + self.fullest


def _normalize_static_outputs(
    value: object, *, publish: bool = False
) -> StaticSelection:
    if value is None:
        selection = StaticSelection()
    elif isinstance(value, StaticSelection):
        selection = value
    else:
        raise ValueError(f"outputs: expected StaticSelection, got {value!r}")
    if publish:
        from .run_record import OUTPUTS

        if unsupported := sorted(selection.keys() - OUTPUTS):
            raise _OutputError(
                f"unsupported job outputs: {', '.join(unsupported)}", unsupported[0]
            )
    return selection


def _normalize_time_outputs(value: object) -> TimeSelection | None:
    if value is None or isinstance(value, TimeSelection):
        return value

    raise ValueError(f"time_outputs: expected TimeSelection, got {value!r}")


def _time_settings(time: TimeSelection | None) -> _Data | None:
    from netlab_model import fraction_text

    if time is None:
        return None
    return {
        "delivery": time.delivery,
        "tables_at": [
            fraction_text(value) if type(value) is Fraction else value
            for value in time.tables_at
        ],
        **({} if time.loads is False else {"loads": _written_loads(time.loads)}),
        **({"recovery": True} if time.recovery else {}),
        **({"fullest": True} if time.fullest else {}),
    }


def _written_loads(loads: _Loads) -> bool | list[str]:
    return list(loads) if isinstance(loads, tuple) else loads


def _read_loads(value: object, where: str) -> _Loads:
    """Read a written load selection. Collection that is off is never written."""
    if value is True:
        return True
    if not isinstance(value, list) or any(type(name) is not str for name in value):
        raise ValueError(f"{where} must be true or an array of link addresses")
    return tuple(value)


def _read_static_settings(value: object, *, publish: bool = True) -> StaticSelection:
    if not isinstance(value, dict) or any(
        type(key) is not str or flag is not True for key, flag in value.items()
    ):
        raise ValueError("settings.outputs must contain only enabled flags")
    try:
        return _normalize_static_outputs(StaticSelection(**value), publish=publish)
    except ValueError as error:
        raise ValueError(f"settings.outputs: {error}") from error


def _read_time_settings(value: object) -> TimeSelection:
    from netlab_model import fraction_text, read_fraction

    if not isinstance(value, dict) or value.keys() - {
        "loads",
        "recovery",
        "fullest",
    } != {
        "delivery",
        "tables_at",
    }:
        raise ValueError("settings.time_outputs must give delivery and tables_at")
    if not isinstance(value["tables_at"], list):
        raise ValueError("settings.time_outputs.tables_at must be an array")
    offsets = []
    for index, offset in enumerate(value["tables_at"]):
        if type(offset) not in (int, float, str):
            raise ValueError(
                f"settings.time_outputs.tables_at[{index}] has an invalid type"
            )
        if type(offset) is str:
            try:
                fraction = read_fraction(offset)
            except (ValueError, ZeroDivisionError) as error:
                raise ValueError(
                    f"settings.time_outputs.tables_at[{index}] is not a fraction"
                ) from error
            if fraction_text(fraction) != offset:
                raise ValueError(
                    f"settings.time_outputs.tables_at[{index}] must be a canonical fraction"
                )
            offset = fraction
        offsets.append(offset)
    return TimeSelection(
        delivery=value["delivery"],
        recovery=value.get("recovery", False),
        fullest=value.get("fullest", False),
        tables_at=offsets,
        loads=_read_loads(value["loads"], "settings.time_outputs.loads")
        if "loads" in value
        else False,
    )


@dataclass(frozen=True)
class _LiveStudy:
    study: Study
    request: Request
    demands: tuple[str, ...]

    @cached_property
    def facts(self) -> _Data:
        from netlab_model import project_study

        return cast(_Data, project_study(self.study))


@dataclass(frozen=True, slots=True)
class CaseRef:
    """Address of an observation within a checked record.

    Study and index are zero-based positions. State holds the canonical JSON
    of each recorded task, keeping coordinate types distinct.
    """

    record_revision: str
    question: str
    study: int
    state: tuple[str, ...]
    kind: Literal["placement", "replay", "max_scale", "max_flow", "time"]
    index: int


class CaseCause(TypedDict):
    failure: str
    effect: str
    element: dict[str, Any]


@dataclass(frozen=True, slots=True)
class RemovedElements:
    nodes: tuple[str, ...]
    links: tuple[tuple[str, ...], ...]
    edges: tuple[_Direction, ...]


@dataclass(frozen=True, slots=True)
class Removed:
    down: RemovedElements
    drop: RemovedElements
    circuits: tuple[tuple[tuple[str, ...], str, int], ...]


@dataclass(frozen=True, slots=True)
class Fullest:
    direction: _Direction
    load: Quantity
    capacity: Quantity
    share: Fraction
    ties: int


def _ref_state(tasks: Sequence[Any]) -> tuple[str, ...]:
    return tuple(dumps(task, sort_keys=True, separators=(",", ":")) for task in tasks)


@dataclass(frozen=True, slots=True)
class LspPlan:
    """What the LSPs of a mesh from one head to one tail are planned with.

    `demand` is one of the demands on them. `pair_requested` and `pair_planned`
    are the totals for all demands on the pair.
    """

    demand: str
    expansion: int
    sources: tuple[str, ...]
    destination: str
    pair_requested: Quantity
    pair_planned: Quantity
    lsps: int
    lsps_up: int


def _scope_loads(
    scopes: Sequence[_Data], unit: str
) -> dict[tuple[str, str], dict[_Direction, Quantity]]:
    from netlab_model import read_fraction

    loads = {}
    for row in scopes:
        scope = row["scope"]
        directions = {}
        for link, values in row["loads"].items():
            if isinstance(values, dict):
                directions.update(
                    ((link, sender, None), Quantity(read_fraction(amount), unit))
                    for sender, amount in values.items()
                )
            else:
                directions.update(
                    (
                        (link, direction["from"], direction["to"]),
                        Quantity(read_fraction(direction["value"]), unit),
                    )
                    for direction in values
                )
        loads[(scope["kind"], scope["address"])] = directions
    return loads


@dataclass(frozen=True, slots=True, eq=False)
class Case:
    """One static case, addressed by study name, plan state and case index."""

    model: Model = field(kw_only=True, repr=False)
    question: str = field(kw_only=True)
    _saved_study: _Data | None = field(repr=False)
    _index: int = field(repr=False)
    _kind: _CaseKind = field(repr=False)
    _unit: str = field(repr=False)
    _q: Fraction = field(repr=False)
    _time_unit: str | None = field(repr=False)
    _has_loads: bool = field(repr=False)
    _live: _LiveStudy | None = field(default=None, repr=False)
    _delay_bounds: tuple[_DelayBound, ...] = field(default=(), repr=False)
    _ref: CaseRef | None = field(default=None, repr=False, kw_only=True)

    @property
    def ref(self) -> CaseRef | None:
        """Address in its checked record, if the case has been published."""
        return self._ref

    @property
    def kind(self) -> _CaseKind:
        return self._kind

    @property
    def rate_unit(self) -> str:
        return self._unit

    @property
    def time_unit(self) -> str | None:
        return self._time_unit

    @property
    def has_loads(self) -> bool:
        if self._live is None and "selected_loads" in self._case:
            return isinstance(self._case["selected_loads"], list)
        if self.kind not in {"placement", "max_scale"} or self.failure is not None:
            return False
        if self._live is None:
            return any("loads" in scope for scope in self._case.get("scopes", ()))
        return self._has_loads and (self.kind == "placement" or self.scale is not None)

    @property
    def has_fullest(self) -> bool:
        """Whether ``fullest`` is known. An answer of another engine can leave it out."""
        if self.kind == "max_scale":
            return self.has_loads
        if self.kind not in {"placement", "replay"} or self.failure is not None:
            return False
        return self._live is not None or "fullest" in self._case

    @property
    def _has_lsp_plans(self) -> bool:
        """Whether a mesh forwards a demand of the question, and `plan` can describe it.

        Over BGP a demand takes LSPs in several AS, and no plan is its own.
        """
        if self._live is not None:
            meshes = [name for kind, name in self._live.study.scopes if kind == "mesh"]
        else:
            scopes = (row["scope"] for row in self._case.get("scopes", ()))
            meshes = [row["address"] for row in scopes if row["kind"] == "mesh"]
        domains = self.model.domains
        forwarding = (
            domains.value("forwarding", domains.row(mesh.rpartition("/")[0]))
            for mesh in meshes
        )
        return any(
            not isinstance(value, Mapping) or value.get("routing") != "bgp"
            for value in forwarding
        )

    @property
    def has_delay_bounds(self) -> bool:
        return bool(self._delay_bounds)

    @property
    def has_delay_reading(self) -> bool:
        """Whether this case carries delay groups for its declared bounds."""
        if not self.has_delay_bounds:
            return False
        if self._live is not None:
            return self._live.study.delay_within(self.index) is not None
        return "delay_within" in self._case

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
    def state(self) -> tuple[_StateTask, ...]:
        return _facts(self._study["state"])

    @property
    def drained(self) -> _Data:
        return _facts(self._study["drained"])

    @property
    def index(self) -> int:
        return self._index

    @property
    def causes(self) -> tuple[CaseCause, ...]:
        """The failure, effect and structured element of each recorded cause."""
        return _facts(self._case["causes"])

    @property
    def causes_known(self) -> bool:
        """Whether the recorded cause sets account for this network state."""
        return _causes_known(self._case, _takes_nothing(self._study, self.index))

    @property
    def cause_weights(
        self,
    ) -> tuple[tuple[tuple[_Data, ...], Fraction | int], ...]:
        """Each set of causes that happened together, with its exact weight.

        The weights read as `weight` does and add up to it: probabilities, or
        counts out of the `iterations` draws. An empty set names no cause. Check
        `causes_known` before assigning its weight to no failure. A replayed
        table may have links down without recording why.
        """
        weights = _cause_weights(self._case)
        causes = self._case["causes"]
        drawn = self.weight_kind == "occurrences"
        return tuple(
            (
                tuple(_facts(causes[i]) for i in indices),
                int(weight) if drawn else weight,
            )
            for indices, weight in weights
        )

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
    def removed(self) -> Removed:
        """Exact comparable removal facts, independent of failure names and order."""

        def link(reference: _Data) -> tuple[str, ...]:
            return (reference["link"], *sorted(reference.get("ends", ())))

        def elements(held: _Data) -> RemovedElements:
            return RemovedElements(
                tuple(sorted(held["nodes"])),
                tuple(sorted(map(link, held["links"]))),
                tuple(
                    sorted(
                        (
                            (edge["link"], edge["from"], edge.get("to"))
                            for edge in held["edges"]
                        ),
                        key=lambda edge: (edge[0], edge[1], edge[2] or ""),
                    )
                ),
            )

        return Removed(
            elements(self._case["down"]),
            elements(self._case["drop"]),
            tuple(
                sorted(
                    (link(row["link"]), row["carrier"], row["down"])
                    for row in self._case["circuits"]
                )
            ),
        )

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
        from netlab_model import read_fraction

        if self.weight_kind == "occurrences":
            return self._case["occurrences"]
        return read_fraction(self._case["chance"])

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

    def _check_demands(self, *names: DemandName) -> None:
        for name in names:
            known = () if name.startswith("lost_") else ("replay",)
            self._check(name, "placement", *known)

    def _live_rates(self, name: DemandName) -> list[Fraction]:
        from netlab_model import read_fraction

        assert self._live is not None
        return list(map(read_fraction, self._live.study.value(name, self.index)))

    def _demand_rates(self, name: DemandName) -> dict[str, Quantity]:
        self._check_demands(name)
        if self._live is not None:
            names, rates = self._live.demands, self._live_rates(name)
        else:
            names = demand_names(self._study, self._case)
            rates = [self._q * units for units in demand_column(self._case, name)]
        return {
            demand: Quantity(rate, self._unit)
            for demand, rate in zip(names, rates, strict=True)
        }

    def _total(self, name: DemandName) -> Fraction:
        """The rate of all demands together."""
        self._check_demands(name)
        if self._live is not None:
            return sum(self._live_rates(name), Fraction(0))
        return self._q * sum(demand_column(self._case, name))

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
    def lost_capacity(self) -> dict[str, Quantity]:
        """Read each placement demand's rate lost to insufficient capacity."""
        return self._demand_rates("lost_capacity")

    @property
    def lost_path(self) -> dict[str, Quantity]:
        """Read each placement demand's rate lost for lack of a forwarding path."""
        return self._demand_rates("lost_path")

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
                    self._rate(row.units["offered"]),
                )
                for row in self._live.study.delivery(self.index)
            )
        if self._kind == "placement":
            return self._recorded_leaves()
        ordinals: Counter[str] = Counter()
        leaves = []
        for row in self._case["pairs"]:
            name = row["demand"]
            leaves.append(
                Leaf(
                    name,
                    ordinals[name],
                    tuple(row["sources"]),
                    tuple(row["destinations"]),
                    self._rate(row["delivered_units"]),
                    self._rate(row["offered_units"]),
                )
            )
            ordinals[name] += 1
        return tuple(leaves)

    def _recorded_leaves(self) -> tuple[Leaf, ...]:
        """The leaves in the record of a placement, or of a scale search where it fits."""
        return tuple(
            Leaf(
                row["demand"],
                row["expansion"],
                tuple(row["sources"]),
                tuple(row["destinations"]),
                self._rate(row["result"]["delivered_units"]),
                self._rate(row["offered_units"]),
            )
            for row in self._case["rows"]
        )

    @property
    def lsp_plans(self) -> tuple[LspPlan, ...]:
        """The plan of each mesh demand, if the run kept `plan`."""
        self._check("lsp_plans", "placement")
        if self._live is None:
            kept = self._case["rows"]
            rows = [
                (row["demand"], row["expansion"], pair)
                for row in (kept if kept.column("plan", delivery=True) else ())
                if (plan := row["result"].get("plan")) is not None
                # A demand outside the meshes has a reason in place of its pairs.
                for pair in plan.get("pairs", ())
            ]
            return tuple(
                LspPlan(
                    demand,
                    expansion,
                    tuple(pair["head"].get("sources") or (pair["head"]["node"],)),
                    pair["tail"],
                    self._rate(pair["design_demand_units"]),
                    self._rate(pair["bandwidth_units"]),
                    pair["tunnel_count"],
                    pair["tunnels_up"],
                )
                for demand, expansion, pair in rows
            )
        from netlab_model import TunnelPlan

        nodes = self._live.request.model.nodes.addresses
        kept = self._live.study.output("plan", self.index)
        return tuple(
            LspPlan(
                self._live.demands[row.position],
                row.expansion or 0,
                tuple(
                    nodes[i]
                    for i in pair.head.sources or (pair.head.node,)
                    if i is not None
                ),
                nodes[pair.tail],
                self._rate(pair.design_demand),
                self._rate(pair.bandwidth),
                pair.tunnel_count,
                pair.tunnels_up,
            )
            for row in (kept if isinstance(kept, tuple) else ())
            if isinstance(row.value, TunnelPlan)
            for pair in row.value.pairs
        )

    @property
    def pairs(self) -> tuple[Pair, ...]:
        from netlab_model import read_fraction

        self._check("pairs", "max_flow")
        if self._live is not None:
            study = self._live.study
            return tuple(
                Pair(sources, targets, Quantity(read_fraction(flow), self._unit))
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

    @property
    def offer(self) -> ScaleOffer:
        """The rates that this case offers and excuses, also if it has no answer."""
        from netlab_model import read_fraction

        if self._kind != "max_scale":
            raise self._error("offer", f"inapplicable to {self._kind}")
        if self._live is not None:
            found = self._live.study.offer(self.index)
            offered, excused = found.offered, found.excused
        else:
            offered, excused = (
                self._case["offer"][name] for name in ("offered", "excused")
            )
        return ScaleOffer(
            Quantity(read_fraction(offered), self._unit),
            Quantity(read_fraction(excused), self._unit),
        )

    def _search(self, name: Literal["stop_reason", "bound", "best_probe"]) -> Any:
        self._check(name, "max_scale")
        if self._live is None:
            return self._case[name]
        search = self._live.study.search(self.index)
        assert search is not None
        return getattr(search, name)

    @property
    def stop_reason(self) -> str:
        return self._search("stop_reason")

    @property
    def bound(self) -> Fraction | None:
        return _fraction(self._search("bound"))

    @property
    def best_probe(self) -> int | None:
        return self._search("best_probe")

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
        for group, (key, chosen, limit) in zip(groups, self._delay_bounds, strict=True):
            quantity = Quantity(limit, self._time_unit)
            if "within" in group:
                within = group["within"]
                if isinstance(within, (list, tuple)):
                    lower, upper = within
                    reading = self._rate(lower), self._rate(upper)
                else:
                    reading = self._rate(within)
                readings.append(
                    Delay(
                        key,
                        chosen,
                        quantity,
                        reading,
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
                        chosen,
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
        self._check("loads", "placement", "max_scale")
        selected = self._case.get("selected_loads") if self._live is None else None
        if isinstance(selected, dict):
            raise self._error("loads", selected["unavailable"])
        if not self.has_loads:
            if self.kind == "max_scale" and self.scale is None:
                from ._scale_stop import scale_stop_text

                raise self._error("loads", scale_stop_text(self))
            reason = "not requested" if self.kind == "placement" else "not retained"
            raise self._error("loads", reason)
        if self._live is not None:
            return _live_loads(self._live, self.index, self._unit)
        rows = self._case["scopes"] if selected is None else selected
        loads = _scope_loads(rows, self._unit)
        if selected is not None:
            from netlab_model import resolved_network

            zero = Quantity(Fraction(0), self._unit)
            wires = _load_directions(self.model, resolved_network(self.model))
            for scope, readings in loads.items():
                loads[scope] = {
                    direction: readings.get(direction, zero)
                    for pair in wires
                    for _, direction in pair
                }
        return loads

    @property
    def open_capacities(self) -> dict[_Direction, Quantity]:
        """Read the capacity that the case leaves in each link direction.

        The keys are those of one scope of ``loads``. ``max_utilization`` is
        judged by this capacity: live circuits keep their share, rounded down
        to whole units of the answer's quantum. A direction that failed, drops
        its traffic or is hard-drained has zero.
        """
        self._check("open_capacities", "placement", "max_scale")
        held = {**self._case, "drained": self._study["drained"]}
        return _capacities(self.model, held, self._q, self._unit)

    @property
    def fullest(self) -> Fullest | None:
        """The direction with the greatest share of its open capacity in use.

        Every computed placement has it, also without ``loads``. A search needs the
        loads of the case. It is None if no direction has capacity. Among equal shares
        the first in address order stands for the case, and ``ties`` counts the others.
        """
        from netlab_model import address_order, read_fraction

        self._check("fullest", "placement", "replay", "max_scale")
        if self.kind == "max_scale":
            loads: defaultdict[_Direction, Fraction] = defaultdict(Fraction)
            for scope in self.loads.values():
                for direction, amount in scope.items():
                    loads[direction] += amount.amount
            capacities = {
                key: capacity
                for key, capacity in self.open_capacities.items()
                if capacity.amount
            }
            if not capacities:
                return None
            shares = {key: loads[key] / capacities[key].amount for key in capacities}
            most = max(shares.values())
            tied = [key for key, share in shares.items() if share == most]
            direction = min(
                tied,
                key=lambda one: tuple(map(address_order, (*one[:2], one[2] or ""))),
            )
            load = Quantity(read_fraction(loads[direction]), self._unit)
            return Fullest(direction, load, capacities[direction], most, len(tied) - 1)
        if self._live is not None:
            found = self._live.study.fullest(self.index)
            if found is None:
                return None
            link, sender = found.edge
            wire = self._live.request.model.links.reference(link, sender)
            units, ties = (found.load, found.capacity), found.ties
        else:
            if "fullest" not in self._case:
                raise self._error("fullest", "not recorded")
            wire = self._case["fullest"]
            if wire is None:
                return None
            units = wire["load_units"], wire["capacity_units"]
            ties = wire["ties"]
        load, capacity = map(self._rate, units)
        direction = cast(_Direction, (wire["link"], wire["from"], wire.get("to")))
        return Fullest(direction, load, capacity, load.amount / capacity.amount, ties)


def _capacities(
    model: Model, held: Mapping[str, Any], q: Fraction, unit: str
) -> dict[_Direction, Quantity]:
    """Read what the recorded failures, drops and hard drain leave to traffic."""
    from netlab_model import read_fraction, resolved_network

    network = resolved_network(model)
    left = _remaining(model, network, held, q)
    directions = _load_directions(model, network)
    return {
        key: Quantity(read_fraction(amount), unit)
        for pair, amounts in zip(directions, left, strict=True)
        for (_, key), amount in zip(pair, amounts, strict=True)
    }


def _without_capacity(
    model: Model,
    held: Mapping[str, Any],
    q: Fraction,
    capacities: Iterable[tuple[Mapping[str, Any], Fraction]],
) -> set[tuple[str, str, str]]:
    """Name the directions, as link, sender and receiver, that a state leaves none.

    ``capacities`` are those of whole links that campaigns set, as configured then.
    """
    from netlab_model import resolved_network

    network, names, nodes = (
        resolved_network(model),
        model.links.addresses,
        model.nodes.addresses,
    )
    closed = set()
    nominal = tuple(sorted((_link_row(model, link), c) for link, c in capacities))
    left = _remaining(model, network, held, q, nominal)
    for i, pair in enumerate(left):
        if all(pair):
            continue
        link = names[int(network.link_rows[i])]
        ends = nodes[int(network.a[i])], nodes[int(network.b[i])]
        for amount, (sender, receiver) in zip(pair, (ends, ends[::-1]), strict=True):
            if not amount:
                closed.add((link, sender, receiver))
    return closed


def _link_row(model: Model, reference: Mapping[str, Any]) -> int:
    link, links = reference["link"], model.links
    if "ends" in reference:
        return int(links.link_rows([(link, *reference["ends"])])[0])
    return links.row(link)


def _remaining(
    model: Model,
    network: RequestNetwork,
    held: Mapping[str, Any],
    q: Fraction,
    capacities: Iterable[tuple[int, Fraction]] = (),
) -> tuple[tuple[int | Fraction, int | Fraction], ...]:
    from netlab_model import open_capacities

    case, drained = _case_rows(model, held)
    return open_capacities(
        model, network, case, q, drained=drained, capacities=capacities
    )


def _case_rows(model: Model, held: Mapping[str, Any]) -> tuple[CaseRows, ActionTargets]:
    """Resolve the recorded failures and hard drain to the rows Model takes."""
    from netlab_model import ActionTargets, CaseRows

    nodes = model.nodes
    link_row = partial(_link_row, model)

    def edge(reference: _Data) -> tuple[int, int]:
        sender, receiver = reference["from"], reference.get("to")
        ends = {} if receiver is None else {"ends": (sender, receiver)}
        row = link_row({"link": reference["link"], **ends})
        return row, nodes.row(sender)

    def rows(record: _Data) -> ActionTargets:
        return ActionTargets(
            tuple(map(nodes.row, record["nodes"])),
            tuple(map(link_row, record["links"])),
            tuple(map(edge, record["edges"])),
        )

    failed, dropped = rows(held["down"]), rows(held["drop"])
    case = CaseRows(
        nodes=failed.nodes,
        links=failed.links,
        edges=failed.edges,
        circuits=tuple(
            (
                link_row(row["link"]),
                model.physical.row(row["carrier"]),
                row["down"],
            )
            for row in held["circuits"]
        ),
        drop_nodes=dropped.nodes,
        drop_links=dropped.links,
        drop_edges=dropped.edges,
    )
    return case, rows(held["drained"]["hard"])


def _load_directions(
    model: Model, network: RequestNetwork
) -> list[tuple[tuple[int, _Direction], tuple[int, _Direction]]]:
    """Name both directions of each forwarding link by its sending node's row."""
    names, nodes = model.links.addresses, model.nodes.addresses
    directions = []
    for wire, a, b in zip(
        map(int, network.link_rows),
        map(int, network.a),
        map(int, network.b),
        strict=True,
    ):
        link, left, right = names[wire], nodes[a], nodes[b]
        multiple = "ends" in model.links.reference(wire)
        directions.append(
            (
                (a, (link, left, right if multiple else None)),
                (b, (link, right, left if multiple else None)),
            )
        )
    return directions


def _live_loads(
    live: _LiveStudy, index: int, unit: str
) -> dict[tuple[str, str], dict[_Direction, Quantity]]:
    from netlab_model import read_fraction

    network = live.request.network
    rows = tuple(map(int, network.link_rows))
    directions = _load_directions(live.request.model, network)
    return {
        scope: {
            direction: Quantity(read_fraction(values[sender]), unit)
            for pair, values in zip(
                directions, live.study.loads(index, rows, scope=scope), strict=True
            )
            for sender, direction in pair
        }
        for scope in live.study.scopes
    }


def _refuse_write(*_: object, **__: object) -> Never:
    raise TypeError("The recorded loss is read only")


class _LossByReason(dict[str, Quantity]):
    """A dictionary to read only. Its copies and its pickled form are again such."""

    __slots__ = ()
    __setitem__ = __delitem__ = __ior__ = cast(Any, _refuse_write)
    clear = pop = popitem = setdefault = update = cast(Any, _refuse_write)

    def __reduce__(self) -> tuple:
        return _LossByReason, (dict(self),)


@dataclass(frozen=True, slots=True)
class TimeDelivery:
    """What one expansion of a demand offered and delivered in one interval."""

    demand: str
    expansion: int
    interval: tuple[Quantity, Quantity]
    offered: Quantity
    delivered: Quantity
    excused: Quantity
    loss: Mapping[str, Quantity]


@dataclass(frozen=True, slots=True)
class TimeFullest:
    """The fullest link direction of one interval, or None if none has any capacity."""

    interval: tuple[Quantity, Quantity]
    fullest: Fullest | None


@dataclass(frozen=True, slots=True)
class TableCapture:
    """A forwarding table captured at an instant, or the reason why there is none."""

    instant: Quantity
    status: str
    table: str | None
    reason: str | Mapping[str, Any] | None


def _period(period: Sequence[_Amount], unit: str) -> tuple[Quantity, Quantity]:
    from netlab_model import read_fraction

    start, end = period
    return Quantity(read_fraction(start), unit), Quantity(read_fraction(end), unit)


_LoadKey = tuple[str, str, str]
_LoadStatus = Literal["observed", "not_requested", "size_limit", "unknown"]


@dataclass(frozen=True, slots=True)
class LoadPeriod:
    """One link direction's traffic and capacity, constant over the interval.

    The interval includes its start and excludes its end.
    """

    interval: tuple[Quantity, Quantity]
    value: Quantity
    capacity: Quantity


@dataclass(frozen=True, slots=True)
class LoadLoss:
    """The traffic lost at one place for one cause and demand priority.

    ``side`` is ``out`` or ``in`` for a ``(link, from, to)`` direction, at its
    sender or its receiver, and ``at`` for traffic a router originated itself.
    ``place`` is that direction or the router's address. ``intervals`` holds
    each period and the rate lost in it.
    """

    side: Literal["out", "in", "at"]
    place: _LoadKey | str
    cause: str
    priority: int
    intervals: tuple[tuple[tuple[Quantity, Quantity], Quantity], ...]

    @property
    def volume(self) -> Fraction:
        return sum(
            (
                rate.amount * (end.amount - start.amount)
                for (start, end), rate in self.intervals
            ),
            Fraction(0),
        )


@dataclass(frozen=True, slots=True)
class LoadReading:
    """One link direction's load at one offset, or why there is none.

    ``status`` is ``observed``, ``not_selected``, ``outside_coverage`` or the
    status of the run's loads. ``reason`` says why an observed direction has no
    utilization (``zero_capacity``) or why the run stopped before the offset.
    ``in_loop`` says that the scope lost traffic to a forwarding loop then. It
    does not say that this direction was in the loop.
    """

    status: str
    value: Quantity | None = None
    capacity: Quantity | None = None
    in_loop: bool | None = None
    covered: tuple[Quantity, Quantity] | None = None
    reason: str | Mapping[str, Any] | None = None

    @property
    def utilization(self) -> Fraction | None:
        if self.value is None or self.capacity is None or not self.capacity.amount:
            return None
        return self.value.amount / self.capacity.amount


@dataclass(frozen=True, slots=True)
class _LoadSource:
    """What a study's runs share about their loads."""

    status: _LoadStatus
    scope: tuple[str, str] | None = None
    positions: Mapping[_LoadKey, int] = field(default_factory=dict)
    limit: LoadSizeLimit | None = None


def _load_source(study: _Data, limit: LoadSizeLimit | None) -> _LoadSource:
    if "scopes" not in study:
        return _LoadSource(
            "not_requested" if limit is None else "size_limit", limit=limit
        )
    (roster,) = study["scopes"]
    return _LoadSource(
        "observed",
        (roster["scope"]["kind"], roster["scope"]["address"]),
        {
            (key["link"], key["from"], key["to"]): position
            for position, key in enumerate(roster["directions"])
        },
    )


@dataclass(frozen=True, slots=True, eq=False)
class TimeLoads:
    """The traffic and capacity of a run's selected link directions.

    ``status`` is ``observed``, ``not_requested``, ``size_limit`` or
    ``unknown``. Only ``observed`` has a scope and directions. ``size_limit``
    has the exceeded ``limit``.
    """

    _row: _Data = field(repr=False)
    _source: _LoadSource = field(repr=False)

    @property
    def status(self) -> _LoadStatus:
        return self._source.status

    @property
    def limit(self) -> LoadSizeLimit | None:
        return self._source.limit

    @property
    def scope(self) -> tuple[str, str] | None:
        return self._source.scope

    @property
    def directions(self) -> dict[_LoadKey, tuple[LoadPeriod, ...]]:
        """The covered periods of each ``(link, from, to)``, in address order."""
        return {
            key: self._periods(position)
            for key, position in self._source.positions.items()
        }

    def _periods(self, position: int) -> tuple[LoadPeriod, ...]:
        from netlab_model import read_fraction

        run = self._row["run"]
        rate, time = run["rate_unit"], run["time_unit"]
        return tuple(
            LoadPeriod(
                _period((start, end), time),
                Quantity(read_fraction(value), rate),
                Quantity(read_fraction(capacity), rate),
            )
            for start, end, value, capacity in self._series(position)
        )

    def _series(self, position: int) -> list[list[_Amount]]:
        return self._row["loads"][0]["directions"][position]["intervals"]

    @property
    def loop_intervals(self) -> tuple[tuple[Quantity, Quantity], ...]:
        """When the scope lost traffic to a forwarding loop."""
        if self.status != "observed":
            return ()
        time = self._row["run"]["time_unit"]
        return tuple(
            _period(period, time) for period in self._row["loads"][0]["loop_intervals"]
        )

    @property
    def loss(self) -> tuple[LoadLoss, ...] | None:
        """Where the run lost traffic, or None if its answer does not say.

        It covers the selected directions and every router. A place without a row
        lost nothing in the covered window.
        """
        from netlab_model import read_fraction

        if self.status != "observed":
            return None
        rows = self._row["loads"][0]["loss"]
        if rows is None:
            return None
        run, keys = self._row["run"], tuple(self._source.positions)
        found = []
        for row in rows:
            side = "out" if "out" in row else "in" if "in" in row else "at"
            place = row[side] if side == "at" else keys[row[side]]
            intervals = tuple(
                (
                    _period((start, end), run["time_unit"]),
                    Quantity(read_fraction(rate), run["rate_unit"]),
                )
                for start, end, rate in row["intervals"]
            )
            found.append(
                LoadLoss(side, place, row["cause"], row["priority"], intervals)
            )
        return tuple(found)

    def at(self, link: str, from_: str, to: str, offset: _Offset) -> LoadReading:
        """Read one direction at an offset in the run's time unit.

        Events at the offset have taken effect.
        """
        from netlab_model import read_fraction

        instant = _read_offset(offset, "offset")
        if self.status != "observed":
            return LoadReading(self.status)
        position = self._source.positions.get((link, from_, to))
        if position is None:
            return LoadReading("not_selected")
        run = self._row["run"]
        covered = tuple(map(read_fraction, run["covered"]))
        if not covered[0] <= instant < covered[1]:
            return LoadReading(
                "outside_coverage",
                covered=_period(run["covered"], run["time_unit"]),
                reason=_facts(run.get("reason", run["status"])),
            )
        series = self._row["loads"][0]
        rows = self._series(position)
        index = bisect_right(rows, instant, key=lambda row: read_fraction(row[0])) - 1
        _, _, value, capacity = rows[index]
        return LoadReading(
            "observed",
            Quantity(read_fraction(value), run["rate_unit"]),
            Quantity(read_fraction(capacity), run["rate_unit"]),
            in_loop=any(
                read_fraction(start) <= instant < read_fraction(end)
                for start, end in series["loop_intervals"]
            ),
            reason=None if read_fraction(capacity) else "zero_capacity",
        )


@dataclass(frozen=True, slots=True, eq=False)
class TimeRun:
    """One run of a time question, for an exact case or for one draw.

    A run can stop before its horizon. ``covered`` is the period it measured, and
    ``complete`` says whether that is the whole window. ``delivery``, ``fullest``,
    ``traffic`` and ``recovery`` are read once and kept. Threads that ask for one of them first at the
    same time can get separate, equal objects.
    """

    _row: _Data = field(repr=False)
    _owner_model: Model = field(repr=False)
    _loads: _LoadSource = field(default=_LoadSource("unknown"), repr=False)
    _campaigns: Sequence[_Data] = field(default=(), repr=False)
    _set_fields: Sequence[_Data] = field(default=(), repr=False)
    _finish_by: _Amount | None = field(default=None, repr=False)
    _ref: CaseRef | None = field(default=None, repr=False, kw_only=True)
    _rate_quantum: Fraction | None = field(default=None, repr=False, kw_only=True)
    # What has been read of the long rows, by property.
    _kept: dict[str, Any] = field(default_factory=dict, init=False, repr=False)

    def _keep(self, name: str, read: Callable[[TimeRun], Any]) -> Any:
        if name not in self._kept:
            self._kept[name] = read(self)
        return self._kept[name]

    @property
    def ref(self) -> CaseRef | None:
        """Address in its checked record, if this time run was published."""
        return self._ref

    @property
    def rate_unit(self) -> str:
        return self._row["run"]["rate_unit"]

    @property
    def time_unit(self) -> str:
        return self._row["run"]["time_unit"]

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
        from netlab_model import read_fraction

        case = self._row["case"]
        return read_fraction(case["chance"]) if "chance" in case else case["count"]

    @property
    def weight_kind(self) -> Literal["chance", "occurrences"]:
        return "chance" if "chance" in self._row["case"] else "occurrences"

    @property
    def status(self) -> str:
        return self._row["run"]["status"]

    @property
    def reason(self) -> str | _Data | None:
        return named_gate(_facts(self._row["run"].get("reason")), self._owner_model)

    @property
    def covered(self) -> tuple[Quantity, Quantity]:
        run = self._row["run"]
        return _period(run["covered"], run["time_unit"])

    @property
    def horizon(self) -> Quantity:
        from netlab_model import read_fraction

        run = self._row["run"]
        return Quantity(read_fraction(run["horizon"]), run["time_unit"])

    @property
    def complete(self) -> bool:
        """Whether the run reached its stated horizon with a usable window."""
        from .run_record import _complete_time_window

        return _complete_time_window(self._row)

    @property
    def gap(self) -> ReadingGap | None:
        """Why the run does not answer for its whole window, or None if it does."""
        from ._combined import ReadingGap

        if self.complete:
            return None
        return ReadingGap("stopped", self.status, self.covered, self.horizon)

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
    def lost_by_demand(self) -> Mapping[str, Quantity]:
        """Each demand's loss over the covered period, all its expansions together."""
        from netlab_model import read_fraction

        run = self._row["run"]
        volumes: dict[str, Fraction] = {}
        for leaf in self._row["loss"]:
            if leaf["period"] == run["covered"]:
                name = leaf["leaf"]["demand"]
                volumes[name] = volumes.get(name, read_fraction(0)) + read_fraction(
                    leaf["volume"]
                )
        unit = (run["rate_unit"], run["time_unit"])
        return {name: Quantity(volume, unit) for name, volume in volumes.items()}

    @property
    def short_time(self) -> Mapping[str, Quantity]:
        """How long each demand lost traffic in the covered period."""
        from netlab_model import read_fraction

        run = self._row["run"]
        return {
            entry["demand"]: Quantity(
                read_fraction(entry["duration"]), run["time_unit"]
            )
            for entry in self._row.get("downtime", ())
            if entry["period"] == run["covered"]
        }

    @property
    def controller(self) -> Mapping[str, Quantity | str] | None:
        """The clock of the controller of tunnels, or None for a run without meshes.

        ``period`` is the time between its reads, ``phase`` the first read after
        zero and ``delay`` the time until routers have the answer. ``mode`` says how
        the question chose the phase: ``worst``, ``mean`` or ``given`` for a number.
        """
        from netlab_model import read_fraction

        clock = self._row["run"].get("controller")
        if clock is None:
            return None
        return {
            name: value
            if name == "mode"
            else Quantity(read_fraction(value), self.time_unit)
            for name, value in clock.items()
        }

    @property
    def convergence(self) -> PartReading:
        """The longest time from an event until the last change of a route it caused.

        A run that stopped early gives a lower bound. With several events the time can
        need the ``recovery`` of the run. A gap says what is missing.
        """
        from ._failure_list import Followed

        question = self._row["context"]["question"]
        return self._keep(
            "convergence", lambda run: Followed(question, 0, 0, run).convergence
        )

    @property
    def stable_from(self) -> Quantity | None:
        """The start of the final stable interval, or None if the run has none."""
        from netlab_model import read_fraction

        start = self._row["convergence"].get("stable_from")
        return (
            None
            if start is None
            else Quantity(read_fraction(start), self._row["run"]["time_unit"])
        )

    @property
    def leaves(self) -> tuple[tuple[str, int], ...]:
        """Each demand expansion the run's loss rows register, in record order.

        NetLab-Model registers every leaf with delivery rows here as well.
        """
        return tuple(
            dict.fromkeys(
                (row["leaf"]["demand"], row["leaf"]["expansion"])
                for row in self._row["loss"]
            )
        )

    @property
    def excused_volume(self) -> Quantity | None:
        """Traffic excused while the run was measured. None without measured delivery."""
        return self._keep("excused_volume", TimeRun._excused_volume)

    def _excused_volume(self) -> Quantity | None:
        start, end = (quantity.amount for quantity in self.covered)
        return self._excused_between(start, end)

    def _excused_between(self, start: Fraction, end: Fraction) -> Quantity | None:
        from netlab_model import read_fraction

        rows = self._row.get("delivery")
        if rows is None or start >= end:
            return None
        amount = Fraction(0)
        for row in rows:
            if not (rate := read_fraction(row["excused"])):
                continue
            left, right = map(read_fraction, row["interval"])
            duration = min(right, end) - max(left, start)
            if duration > 0:
                amount += rate * duration
        return Quantity(amount, (self.rate_unit, self.time_unit))

    @property
    def delivery(self) -> tuple[TimeDelivery, ...] | None:
        return self._keep("delivery", TimeRun._delivery)

    def _delivery(self) -> tuple[TimeDelivery, ...] | None:
        from netlab_model import read_fraction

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
                Quantity(read_fraction(row["offered"]), unit),
                Quantity(read_fraction(row["delivered"]), unit),
                Quantity(read_fraction(row["excused"]), unit),
                _LossByReason(
                    (reason, Quantity(read_fraction(amount), unit))
                    for reason, amount in row["loss"].items()
                ),
            )
            for row in rows
        )

    @property
    def fullest(self) -> tuple[TimeFullest, ...] | None:
        """The direction with the greatest share of its capacity in use, over time.

        The intervals follow one another through the covered period. Among equal shares
        the first in address order stands for the interval, and ``ties`` counts the
        others. It is None if the run did not record it.
        """
        return self._keep("fullest", TimeRun._fullest)

    def _fullest(self) -> tuple[TimeFullest, ...] | None:
        from netlab_model import read_fraction

        rows = self._row.get("fullest")
        if rows is None:
            return None

        def reading(row: _Data) -> Fullest | None:
            if "direction" not in row:
                return None
            wire = row["direction"]
            load, capacity = (
                Quantity(read_fraction(row[name]), self.rate_unit)
                for name in ("load", "capacity")
            )
            direction = cast(_Direction, (wire["link"], wire["from"], wire.get("to")))
            share = Fraction(load.amount) / capacity.amount
            return Fullest(direction, load, capacity, share, row["ties"])

        return tuple(
            TimeFullest(_period(row["interval"], self.time_unit), reading(row))
            for row in rows
        )

    @property
    def recovery(self) -> Recovery | None:
        """Initial forwarding tables and their changes, when captured."""
        from ._recovery import recovery

        return self._keep("recovery", recovery)

    @property
    def traffic(self) -> tuple[TrafficPeriod, ...] | None:
        """Rates over the whole network, when delivery was captured."""
        from ._run_course import traffic

        return self._keep("traffic", traffic)

    @property
    def convergence_periods(self) -> tuple[ConvergencePeriod, ...] | None:
        """Cut the covered run at events that begin a new convergence period."""
        from ._run_course import convergence_periods

        return convergence_periods(self)

    @property
    def tables_at(self) -> tuple[TableCapture, ...] | None:
        from netlab_model import read_fraction

        captures = self._row.get("tables_at")
        if captures is None:
            return None
        unit = self._row["run"]["time_unit"]
        return tuple(
            TableCapture(
                Quantity(read_fraction(row["instant"]), unit),
                row["status"],
                row.get("table"),
                _facts(row.get("reason")),
            )
            for row in captures
        )

    @property
    def plans(self) -> tuple[PlanWork, ...] | None:
        """What each maintenance plan finished.

        None without maintenance, or without a baseline.
        """
        from ._time_work import plan_work

        return plan_work(self._row)

    @property
    def tasks(self) -> tuple[TaskWork, ...] | None:
        """When each maintenance task worked and what it waited for."""
        from ._time_work import task_work

        return task_work(self._row, self._owner_model)

    @property
    def finish(self) -> RunFinish | None:
        """Whether all work was over by the question's ``finish_by``.

        None without a deadline.
        """
        from ._time_work import run_finish

        return run_finish(self._row, self._finish_by)

    @property
    def campaigns(self) -> tuple[CampaignCourse, ...] | None:
        """The stages of each campaign, when it was sick and how it ended.

        None without campaigns, or without a baseline.
        """
        from ._time_work import campaign_courses

        return campaign_courses(self._row, self._campaigns)

    @property
    def values(self) -> tuple[FieldValues, ...] | None:
        """How many targets had each value of the fields that campaigns change."""
        from ._time_work import field_values

        return field_values(self._row)

    @property
    def health(self) -> tuple[GroupHealth, ...] | None:
        """When each group broke its health policy and when automation drained it.

        None without a health policy, or without a baseline.
        """
        from ._time_work import group_health

        return group_health(self._row, self._owner_model)

    @property
    def loads(self) -> TimeLoads:
        """The selected link directions' loads, or why the run has none."""
        return TimeLoads(self._row, self._loads)

    @property
    def events(self) -> tuple[_Data, ...]:
        from netlab_model import read_fraction

        unit = self._row["run"]["time_unit"]
        events = []
        for source in self._row["events"]:
            event = _facts(source)
            event["instant"] = Quantity(read_fraction(source["instant"]), unit)
            cause = event.get("cause")
            if isinstance(cause, dict) and "interval" in cause:
                cause["interval"] = _period(cause["interval"], unit)
            if "read" in event:
                event["read"] = Quantity(read_fraction(source["read"]), unit)
            if "reason" in event:
                event["reason"] = named_gate(event["reason"], self._owner_model)
            events.append(event)
        return tuple(events)


@dataclass(frozen=True, slots=True)
class TimeStudy:
    """A time study's runs and its estimates over the weighted population.

    ``largest_convergence`` is the longest time from an event until the last change of
    a route that it caused, or None if some run does not say it.
    """

    seed: int | None
    iterations: int | None
    runs: tuple[TimeRun, ...]
    worst_loss: Quantity | None
    weighted_loss: Quantity | None
    largest_convergence: Quantity | None
    name: str | None = None
    _task: _Task | None = field(default=None, repr=False)

    @property
    def in_time_bounds(self) -> tuple[Fraction, Fraction] | None:
        """The least and the largest share of runs that can have met ``finish_by``.

        They differ if a run stopped before it, and are None without a deadline.
        """
        met = open_ = total = Fraction(0)
        for run in self.runs:
            if not run.weight:
                continue
            if (finish := run.finish) is None:
                return None
            weight = Fraction(run.weight)
            total += weight
            met += weight * (finish.status == "in_time")
            open_ += weight * (finish.status == "stopped")
        return (met / total, (met + open_) / total) if total else None

    @property
    def in_time(self) -> Fraction | None:
        """The share of runs that met ``finish_by``, or None if it is not known."""
        if (bounds := self.in_time_bounds) is None or bounds[0] != bounds[1]:
            return None
        return bounds[0]

    @property
    def task(self) -> _Task | None:
        return _facts(self._task)


def _time_study(
    result: _Data,
    study: _Data,
    model: Model,
    limit: LoadSizeLimit | None,
    *,
    worst_loss: _Amount | None,
    weighted_loss: _Amount | None,
    largest_convergence: _Amount | None,
    revision: str | None = None,
    study_index: int = 0,
    q: Fraction | None = None,
) -> TimeStudy:
    from netlab_model import read_fraction

    source = _load_source(study, limit)
    stated = (
        result.get("campaigns", ()),
        result.get("fields", ()),
        result.get("finish_by"),
    )
    runs = tuple(
        TimeRun(
            row,
            model,
            source,
            *stated,
            _rate_quantum=q,
            _ref=None
            if revision is None
            else CaseRef(
                revision,
                row["context"]["question"],
                study_index,
                _ref_state((row["context"]["task"],))
                if "task" in row["context"]
                else (),
                "time",
                index,
            ),
        )
        for index, row in enumerate(study["runs"])
    )
    if not runs:
        return TimeStudy(
            study.get("seed"), study.get("iterations"), runs, None, None, None
        )
    first = runs[0]
    time = first.time_unit
    volume = (first.rate_unit, time)
    name, task = first.study, first.task
    return TimeStudy(
        study.get("seed"),
        study.get("iterations"),
        runs,
        None if worst_loss is None else Quantity(read_fraction(worst_loss), volume),
        None
        if weighted_loss is None
        else Quantity(read_fraction(weighted_loss), volume),
        None
        if largest_convergence is None
        else Quantity(read_fraction(largest_convergence), time),
        name if all(run.study == name for run in runs) else None,
        task if all(run.task == task for run in runs) else None,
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


@dataclass(frozen=True, eq=False)
class Outcome:
    """One named Model question's answer or reason why it has none."""

    name: str
    type: str
    status: _OutcomeStatus
    duration: float | None
    answer: Answer[Study | ModelTimeStudy] | None = field(default=None, repr=False)
    missing_inputs: tuple[str, ...] = ()
    failure_seeds: tuple[int | None, ...] = ()
    _issues: tuple[Issue, ...] = field(default=(), repr=False)
    _observation: _Data | None = field(default=None, repr=False)
    _inner: _Data | None = field(default=None, repr=False)
    _has_loads: bool = field(default=False, repr=False)
    _model: Model | None = field(default=None, repr=False)
    _time_unit: str | None = field(default=None, repr=False)
    _load_limit: LoadSizeLimit | None = field(default=None, repr=False)
    _record_revision: str | None = field(default=None, repr=False)
    # The checked document of an answer in time that this process solved.
    _timed: _Data | None = field(default=None, repr=False)

    @property
    def issues(self) -> tuple[Issue, ...]:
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
        from netlab_model import read_fraction

        if self.answer is not None:
            return self.answer.q
        return None if self._inner is None else read_fraction(self._inner["q"])

    @property
    def verdict(self) -> str | None:
        if self.answer is not None:
            return self.answer.verdict
        return None if self._inner is None else self._inner.get("verdict")

    @property
    def _limits(self) -> dict[tuple[str, int | None], QuestionLimit]:
        """The limits that the question states, by their bound and place in its list."""
        model = self._model
        if self.answer is not None:
            request = self.answer.request
            assert request is not None
            model = request.model
        assert model is not None
        return limits_by_key(model, self.name)

    @property
    def violations(self) -> tuple[_Data, ...]:
        """Each broken limit of each judged case.

        A limit from the question's list has ``key``, its place there, and
        ``demands``, which says what it selects.
        """
        from netlab_model import read_fraction

        def value(number: Any) -> Fraction | tuple[Fraction, Fraction]:
            if isinstance(number, (list, tuple)):
                lower, upper = number
                return read_fraction(lower), read_fraction(upper)
            return read_fraction(number)

        if self._inner is not None:
            assert self._model is not None
            if not self._inner.get("violations"):
                return ()
            limits = self._limits
            return tuple(
                {
                    **named_violation(_facts(row), limits),
                    "value": value(row["value"]),
                    "limit": read_fraction(row["limit"]),
                }
                for row in self._inner.get("violations", ())
            )
        answer = self.answer
        if answer is None or not answer.violating:
            return ()

        request = answer.request
        assert request is not None
        limits = self._limits
        violations = []
        for witness in answer.violating:
            row = {
                "state": _facts(witness.state),
                "study": witness.study,
                "case": witness.case,
                "bound": witness.bound,
                "value": value(witness.value),
                "limit": Fraction(witness.limit),
            }
            if witness.key is not None:
                row["key"] = witness.key
            if witness.edge is not None:
                row["edge"] = _violation_edge(request, witness.edge)
            violations.append(named_violation(row, limits))
        return tuple(violations)

    @property
    def _applied_scale(self) -> Fraction:
        """The factor of the question's ``scale``, also when another question gave it."""
        from netlab_model import read_fraction

        if self._inner is not None:
            return read_fraction(self._inner["result"]["scale"])
        assert self.answer is not None and self.answer.request is not None
        return Fraction(self.answer.request.scale)

    @cached_property
    def drawn_scales(self) -> tuple[_Data, ...]:
        """The uncertain scales of the question's demands, and what each multiplies.

        Each has the ``address`` of the demand or set that states it, its
        ``distribution``, its ``sigma`` and the ``demands`` it multiplies. A
        maximum scale uses their means.
        """
        from netlab_model import read_fraction

        if self.status != "answered" or self.type == "loss_over_time":
            return ()
        if self._inner is not None:
            rows = self._inner["result"].get("drawn_scales", ())
            return tuple({**row, "sigma": read_fraction(row["sigma"])} for row in rows)
        assert self.answer is not None and self.answer.request is not None
        request = self.answer.request
        names = request.demand_names
        return tuple(
            {
                "address": scale.address,
                "distribution": "lognormal",
                "sigma": Fraction(scale.sigma),
                "demands": [
                    name
                    for name, drawn_by in zip(
                        names, request.demands.drawn_by, strict=True
                    )
                    if index in drawn_by
                ],
            }
            for index, scale in enumerate(request.demands.drawn_scales)
        )

    def _delay_bounds(self, model: Model) -> tuple[_DelayBound, ...]:
        from netlab_model import question_limits

        return tuple(
            (item.key, limit_label(item), Fraction(item.limit))
            for item in question_limits(model, self.name)
            if item.bound == "max_delay"
        )

    def _published_cases(self, index: int | None = None) -> tuple[Case, ...]:
        """Read the checked cases of one study, or all studies in order."""
        q, unit = self.q, self.rate_unit
        assert self._inner is not None and q is not None and unit is not None
        assert self._model is not None
        result = self._inner["result"]
        studies = result["studies"]
        bounds = self._delay_bounds(self._model) if "delay_bounds" in result else ()
        revision = self._record_revision
        return tuple(
            Case(
                study,
                case["index"],
                result["kind"],
                unit,
                q,
                self._time_unit,
                self._has_loads,
                _delay_bounds=bounds,
                _ref=None
                if revision is None
                else CaseRef(
                    revision,
                    self.name,
                    study_index,
                    state,
                    result["kind"],
                    case["index"],
                ),
                model=self._model,
                question=self.name,
            )
            for study_index, study in (
                enumerate(studies) if index is None else ((index, studies[index]),)
            )
            for state in (_ref_state(study["state"]),)
            for case in study["cases"]
        )

    @cached_property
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
        kind = "replay" if request.replays else cast(_CaseKind, self.type)
        demands = request.demand_names
        bounds = self._delay_bounds(request.model) if request.delay_bounds else ()
        cases = []
        for study in cast("tuple[Study, ...]", answer.studies):
            live = _LiveStudy(study, request, demands)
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
                    model=request.model,
                    question=self.name,
                )
                for case_index in range(len(study.cases.causes))
            )
        return tuple(cases)

    @cached_property
    def static_studies(self) -> tuple[StaticStudy, ...]:
        if self.status != "answered" or self.type == "loss_over_time":
            return ()
        from .metrics.model import _static_studies

        return _static_studies(self)

    @cached_property
    def time_studies(self) -> tuple[TimeStudy, ...]:
        if self.status != "answered" or self.type != "loss_over_time":
            return ()
        if self._inner is not None:
            assert self._observation is not None and self._model is not None
            return tuple(
                _time_study(
                    self._inner["result"],
                    study,
                    self._model,
                    self._load_limit,
                    revision=self._record_revision,
                    study_index=index,
                    q=self.q,
                    **metrics,
                )
                for index, (study, metrics) in enumerate(
                    zip(
                        self._inner["result"]["studies"],
                        self._observation["time_metrics"],
                        strict=True,
                    )
                )
            )

        from .metrics.time import _study_metrics

        answer, document = self.answer, self._timed
        assert answer is not None and answer.request is not None
        assert document is not None
        (inner,) = document["answers"]
        studies = []
        for study in inner["result"]["studies"]:
            metrics = _study_metrics(inner["result"], study)
            studies.append(
                _time_study(
                    inner["result"],
                    study,
                    answer.request.model,
                    answer.load_size_limit,
                    worst_loss=metrics.worst_loss,
                    weighted_loss=metrics.weighted_loss,
                    largest_convergence=metrics.largest_convergence,
                    q=self.q,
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
    _issues: tuple[Issue, ...] = field(default=(), repr=False)
    _outputs: StaticSelection | None = field(
        default_factory=StaticSelection, repr=False
    )
    _time_outputs: TimeSelection | None = field(default=None, repr=False)
    _record: _Data | None = field(default=None, repr=False)
    _answers: dict[str, _Data] = field(default_factory=dict, repr=False)

    def __iter__(self) -> Iterator[str]:
        return iter(self._outcomes)

    def __len__(self) -> int:
        return len(self._outcomes)

    def __getitem__(self, selector: str) -> Outcome:
        if self.model is None:
            raise KeyError(selector)
        name = self._find(self.model, selector)
        return self._outcomes[name]

    def _find(self, model: Model, selector: str) -> str:
        if isinstance(selector, str) and selector in self._outcomes:
            return selector
        return _resolve(model, selector)

    @overload
    def get(self, key: object, default: None = None) -> Outcome | None: ...

    @overload
    def get(self, key: object, default: _Default) -> Outcome | _Default: ...

    def get(
        self, key: object, default: _Default | None = None
    ) -> Outcome | _Default | None:
        if self.model is None or not isinstance(key, str):
            return default
        from netlab_model import Refused

        try:
            name = self._find(self.model, key)
        except Refused:
            return default
        return self._outcomes.get(name, default)

    def __contains__(self, key: object) -> bool:
        return self.get(key) is not None

    def case(self, ref: CaseRef) -> Case | TimeRun:
        """Resolve a case or time-run reference from this record."""
        if not isinstance(ref, CaseRef) or ref.record_revision != self.content_sha256:
            raise ValueError("The case reference belongs to another record revision")
        outcome = self._outcomes.get(ref.question)
        if (
            outcome is not None
            and outcome._inner is not None
            and type(ref.study) is int
            and type(ref.index) is int
            and ref.study >= 0
            and ref.index >= 0
            and (ref.kind == "time") == (outcome.type == "loss_over_time")
        ):
            try:
                if ref.kind == "time":
                    row = outcome.time_studies[ref.study].runs[ref.index]
                else:
                    studies = outcome._inner["result"]["studies"]
                    if ref.index >= len(studies[ref.study]["cases"]):
                        raise IndexError
                    offset = sum(len(study["cases"]) for study in studies[: ref.study])
                    row = outcome.cases[offset + ref.index]
            except IndexError:
                pass
            else:
                if row.ref == ref:
                    return row
        raise ValueError("The case reference was not found in this record")

    def loads_of(self, case: Case) -> dict[tuple[str, str], dict[_Direction, Quantity]]:
        """Read a case's loads or recompute them from this checked record."""
        saved = self._saved_answer(case)
        if case.has_loads or saved is None:
            return case.loads

        from ._screen_loads import case_loads

        loads = case_loads(self, *saved)
        if loads["source"] == "unavailable":
            raise case._error("loads", loads["message"])
        return _scope_loads(loads["scopes"], loads["unit"])

    def _saved_answer(self, case: Case) -> tuple[_Data, int, int] | None:
        """The answer of a saved case, with the places of its study and of the case."""
        outcome = self.get(case.question) if isinstance(case, Case) else None
        if outcome is None or case not in outcome.cases:
            raise ValueError("The case belongs to another run")
        if case._live is not None:
            return None
        answer = outcome._inner
        assert answer is not None
        study = next(
            index
            for index, row in enumerate(answer["result"]["studies"])
            if row is case._saved_study
        )
        return answer, study, case.index

    def _why_no_loads(self, case: Case) -> ScreenReason | None:
        """Why ``loads_of`` refuses this case, as far as that is known before solving it."""
        from ._screen_data import _reading_reason
        from ._screen_loads import kept_loads

        saved = self._saved_answer(case)
        if saved is None:
            try:
                self.loads_of(case)
            except ValueError as error:
                return _reading_reason("loads-calculation-failed", message=str(error))
            return None
        why = kept_loads(self, *saved, selected=case)
        if why is None or why["source"] != "unavailable":
            return None
        return {
            "reason": why["reason"],
            "state": why["state"],
            "message": why["message"],
        }

    @property
    def warnings(self) -> tuple[_Data, ...]:
        """Warnings recorded when this run's effective model was built."""
        if self._record is None:
            if self.model is None:
                return ()
            rows = _warning_records(self.model, lambda place: place)
        else:
            rows = (
                self._record.get("provenance", {}).get("model", {}).get("warnings", ())
            )
        return tuple(
            {**deepcopy(row), "message": _warning_message(row)} for row in rows
        )

    @property
    def issues(self) -> tuple[Issue, ...]:
        return deepcopy(self._issues)

    @property
    def reason(self) -> str | None:
        return _reason(self._issues)

    @property
    def outputs(self) -> StaticSelection | None:
        return self._outputs

    @property
    def time_outputs(self) -> TimeSelection | None:
        return self._time_outputs

    @property
    def content_sha256(self) -> str | None:
        return None if self._record is None else self._record["content_sha256"]

    @property
    def model_text(self) -> str | None:
        """The exact UTF-8 source of the run, when retained in its record."""
        from .run_record import _model_text

        return (
            None
            if self._record is None
            else _model_text(self._record.get("provenance", {}))
        )

    @property
    def provenance(self) -> Mapping[str, object] | None:
        """Recorded provenance metadata, without the embedded model and table bodies."""
        if self._record is None or "provenance" not in self._record:
            return None
        facts = self._record["provenance"]
        public = {
            key: facts[key]
            for key in (
                "input_files",
                "results_count",
                "packages",
                "metrics",
                "failure_laws",
                "equipment_totals",
                "time_captures",
                "time_metrics_version",
                "loads",
            )
            if key in facts
        }
        if "model" in facts:
            public["model"] = {
                key: facts["model"][key] for key in ("sha256", "view_digest")
            }
        if "tables" in facts:
            public["tables"] = [
                {
                    key: table[key]
                    for key in (
                        "name",
                        "input",
                        "view_digest",
                        "producer",
                        "case",
                        "captures",
                        "content_sha256",
                    )
                }
                for table in facts["tables"]
            ]
        return _read_only(public)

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


@dataclass(frozen=True, slots=True)
class _PublishedRow:
    path: Path
    row: str
    status: str
    content_sha256: str
    file_sha256: str
    file_size: int
    projection: dict | None = None
    readings: _FileReadings | None = None
    written_path: Path | None = None

    def open(self) -> Run:
        from .run_record import _read_published

        return _read_published(
            self.path, self.row, self.content_sha256, fallback=self.written_path
        )

    def unchanged(self) -> bool:
        """Whether the file still has the bytes that the worker wrote."""
        from hashlib import file_digest

        try:
            with self.path.open("rb") as stream:
                return file_digest(stream, "sha256").hexdigest() == self.file_sha256
        except OSError:
            return False


@dataclass(frozen=True, slots=True, eq=False)
class Batch(Mapping[str, Run]):
    """The published runs of a batch by row name, in the order they were submitted.

    ``plan`` has the jobs as they were run. ``study`` is the plan of a declared
    study, or None if the batch was run without a report. ``plan_sha256`` is the
    digest of its file, if ``run_jobs`` was given a path for it.
    """

    _runs: Mapping[str, Run | _PublishedRow] = field(repr=False)
    _plan: tuple[ModelJob, ...] = field(repr=False)
    study: StudyPlan | None
    plan_sha256: str | None
    _generated: frozenset[str] = field(repr=False)

    def __init__(
        self,
        runs: Mapping[str, Run | _PublishedRow],
        plan: tuple[ModelJob, ...],
        *,
        study: StudyPlan | None = None,
        plan_sha256: str | None = None,
        generated: frozenset[str] = frozenset(),
    ) -> None:
        order = tuple(job.row for job in plan)
        if (
            set(order) != runs.keys()
            or len(order) != len(runs)
            or any(name != run.row for name, run in runs.items())
        ):
            raise ValueError("Batch runs must match the plan's distinct rows")
        object.__setattr__(
            self, "_runs", MappingProxyType({name: runs[name] for name in order})
        )
        object.__setattr__(self, "_plan", deepcopy(plan))
        object.__setattr__(self, "study", study)
        object.__setattr__(self, "plan_sha256", plan_sha256)
        object.__setattr__(self, "_generated", generated)

    @property
    def plan(self) -> tuple[ModelJob, ...]:
        from netlab_model import model_document

        rows = deepcopy(self._plan)
        return tuple(
            replace(job, model=model_document(model))
            if job.row in self._generated and (model := self[job.row].model) is not None
            else job
            for job in rows
        )

    def _files(self) -> dict[str, _PublishedRow]:
        """The published rows, without opening their records."""
        return {
            name: run
            for name, run in self._runs.items()
            if isinstance(run, _PublishedRow)
        }

    def __getitem__(self, name: str) -> Run:
        run = self._runs[name]
        return run.open() if isinstance(run, _PublishedRow) else run

    def __iter__(self) -> Iterator[str]:
        return iter(self._runs)

    def __len__(self) -> int:
        return len(self._runs)


def _from_record(
    record: _Data,
    model: Model | None,
    outputs: StaticSelection | None,
    time_outputs: TimeSelection | None,
) -> Run:
    """Adopt the checked payload and index its existing answer objects."""
    settings = record["settings"]
    answers = {}
    outcomes = {}
    limits = record.get("provenance", {}).get("loads", {}).get("questions", {})
    if model is not None and record["questions"]:
        from netlab_model import LoadSizeLimit, answer_view

        time_unit = model.units.effective_time
        column = model.questions.column("type")
        rows = {name: index for index, name in enumerate(model.questions.addresses)}
        for item in record["questions"]:
            name = item["name"]
            observation = item["observation"]
            inner = None
            if observation is not None:
                (stored,) = observation["document"]["answers"]
                inner = answer_view(stored)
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
                _model=model,
                _time_unit=time_unit,
                _record_revision=record["content_sha256"],
                _load_limit=None
                if name not in limits
                else LoadSizeLimit(
                    *(limits[name][key] for key in ("name", "value", "unit", "context"))
                ),
            )
    rejected = record.get("rejected_settings", {})
    issues: list[Issue] = list(record["issues"])
    if rejected:
        for index, issue in enumerate(issues):
            field = _rejected_field(issue, record["row"])
            if field in rejected:
                attributed = issue.copy()
                attributed["requested"] = rejected[field]["requested"]
                attributed["applied"] = None
                issues[index] = attributed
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
        _issues=tuple(issues),
        _outputs=outputs,
        _time_outputs=time_outputs,
        _record=record,
        _answers=answers,
    )
