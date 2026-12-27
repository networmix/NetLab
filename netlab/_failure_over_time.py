"""Write the time question for one static failure case."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import ceil, isfinite
from typing import TYPE_CHECKING, Any, NoReturn, cast

from netlab_model import (
    Change,
    Refusal,
    Refused,
    State,
    ask,
    build_model,
    model_document,
)

if TYPE_CHECKING:
    from netlab_model import Model, Number, Request, Table


@dataclass(frozen=True, slots=True)
class QuestionTime:
    """One timing fact that applies to the question, in the model's time unit."""

    field: str
    target: str
    value: Number | None
    unit: str
    stated: bool


@dataclass(frozen=True, slots=True)
class TimeQuestion:
    """The question to open or the additions that create it.

    Each addition uses `Change.kind` for the YAML section, `address` for the
    key and `after` for the value. `times` includes the selected horizon.
    """

    question: str
    exists: bool
    changes: tuple[Change, ...]
    times: tuple[QuestionTime, ...]


def _refuse(rule: str, message: str, *elements: str) -> NoReturn:
    raise Refused((Refusal(rule, message, elements=elements),))


def _one_failure(cause: Mapping[str, object], model: Model) -> dict:
    element, effect = cause.get("element"), cause.get("effect")
    if not isinstance(element, Mapping) or effect not in ("down", "drop"):
        _refuse("invalid-failure", "Use one effect and its element from Case.causes")
    kinds = {
        "node": "nodes",
        "link": "links",
        "physical": "physical",
        "domain": "domains",
    }
    fields = kinds.keys() & element.keys()
    if len(fields) != 1:
        _refuse(
            "invalid-failure", "Name exactly one node, link, physical element or domain"
        )
    kind = next(iter(fields))
    name = element[kind]
    table = model.tables()[kinds[kind]]
    if not isinstance(name, str) or name not in table.addresses:
        _refuse("unknown-element", f"No {kind} matches {name!r}")
    failure: dict[str, Any] = {kinds[kind]: name, "effect": effect}
    if kind == "link":
        rows = model.links.rows((name,))
        if "from" in element:
            if effect == "down":
                _refuse(
                    "not-implemented",
                    f"{name}: Sim cannot report a directional down fault",
                    name,
                )
            sender, receiver = element["from"], element.get("to")
            if not isinstance(sender, str) or sender not in model.nodes.addresses:
                _refuse("unknown-element", f"No sending node matches {sender!r}")
            failure["from"] = sender
            if receiver is not None:
                if (
                    not isinstance(receiver, str)
                    or receiver not in model.nodes.addresses
                ):
                    _refuse(
                        "unknown-element", f"No receiving node matches {receiver!r}"
                    )
                failure["match"] = {"ends": [sender, receiver]}
            elif len(rows) != 1:
                _refuse(
                    "ambiguous-failure", f"Name the receiving end of {name!r}", name
                )
        elif "ends" in element:
            ends = element["ends"]
            if (
                not isinstance(ends, (list, tuple))
                or len(ends) != 2
                or any(not isinstance(end, str) for end in ends)
            ):
                _refuse("invalid-failure", f"Name both ends of {name!r}", name)
            failure["match"] = {"ends": list(ends)}
        elif len(rows) != 1:
            _refuse("ambiguous-failure", f"Name both ends of {name!r}", name)
    return failure


def _free_name(section: Mapping[str, object], prefix: str) -> str:
    name, number = prefix, 1
    while name in section:
        number += 1
        name = f"{prefix}-{number}"
    return name


def _failure_key(request: Request) -> frozenset | None:
    time = request.time
    assert time is not None
    if time.outages or time.processes or time.maintenance or time.campaigns:
        return None
    runs = [
        run for study in request.studies for run in study.time_runs if not run.control
    ]
    if len(runs) != 1:
        return None
    return frozenset(
        (effect, kind, target) for effect, (_, kind, target) in runs[0].initial.causes
    )


def _stated(table: Table, row: int, field: str) -> bool:
    column = table.get_column(field)
    return column is not None and column.state[row] == State.STATED


def _times(request: Request) -> tuple[QuestionTime, ...]:
    model, time = request.model, request.time
    assert time is not None
    values = []

    def put(field: str, target: str, value: Number | None, stated: bool = True) -> None:
        values.append(QuestionTime(field, target, value, time.unit, stated))

    question_row = model.questions.row(request.question)
    put(
        "quiet_time",
        request.question,
        time.quiet_time,
        _stated(model.questions, question_row, "quiet_time"),
    )
    for row, name in enumerate(model.nodes.addresses):
        for field in ("detection_time", "fib_update_time"):
            if _stated(model.nodes, row, field):
                put(
                    field, name, cast("Number", model.nodes.column(field).value_at(row))
                )
            else:
                put(field, name, None, False)
    for domain in request.network.routing_domains:
        row = domain.row
        name = model.domains.addresses[row]
        for field in ("spf_delay", "decision_delay"):
            if _stated(model.domains, row, field):
                put(
                    field,
                    name,
                    cast("Number", model.domains.column(field).value_at(row)),
                )
        policies = request.forwarding_models
        if request.controller is not None:
            policies = (*policies, request.controller.forwarding)
        if any(
            policy.domain == row
            and (policy.routing == "open_r" or policy.options.get("igp") == "open_r")
            for policy in policies
        ):
            try:
                from netlab_sim.frontend import open_r_timers
            except ImportError as error:
                raise Refused(
                    (
                        Refusal(
                            "missing-sim",
                            "Install NetLab-Sim to read the Open/R timers",
                        ),
                    )
                ) from error
            for field, value in open_r_timers(request, row).items():
                put(field, name, value, _stated(model.domains, row, field))
    if (controller := request.controller) is not None:
        name = model.domains.addresses[controller.domain]
        put(
            "controller_period",
            name,
            controller.period,
            _stated(model.domains, controller.domain, "controller_period"),
        )
        put(
            "controller_delay",
            name,
            controller.delay,
            _stated(model.domains, controller.domain, "controller_delay"),
        )
        put(
            "controller_phase",
            request.question,
            controller.phase,
            _stated(model.questions, question_row, "controller_phase"),
        )
    return tuple(values)


def _default_horizon(request: Request, times: tuple[QuestionTime, ...]) -> int:
    maxima: dict[str, Fraction] = {}
    for fact in times:
        if fact.value is not None:
            maxima[fact.field] = max(
                maxima.get(fact.field, Fraction(0)), Fraction(fact.value)
            )
    delay = request.network.delay
    known = max(
        (
            column.value_at(row)
            for column in (delay.from_a, delay.from_b)
            for row, state in enumerate(column.state)
            if state == State.STATED
        ),
        default=0,
    )
    propagation = max(0, len(request.model.nodes) - 1) * Fraction(known)
    second = 1000 if request.model.units.effective_time == "ms" else 1
    return max(second, ceil(2 * (sum(maxima.values()) + propagation)))


def _validate_time(request: Request) -> None:
    if request.network.units.resolution == "auto":
        _refuse(
            "not-implemented",
            "NetLab-Sim needs an explicit units.resolution",
            request.question,
        )
    if len(request.network.routing_domains) > 1:
        _refuse(
            "not-implemented",
            "NetLab-Sim supports one routing domain",
            request.question,
        )
    if request.demands.drawn_scales or request.demands.profiles:
        _refuse(
            "not-implemented",
            "A fixed static case needs constant, undrawn demand",
            request.question,
        )
    if request.controller is not None and any(
        policy.admission != "none"
        for policy in (*request.forwarding_models, request.controller.forwarding)
    ):
        _refuse(
            "not-implemented",
            "NetLab-Sim requires admission: none for meshes",
            request.question,
        )


def failure_over_time(
    model: Model,
    question: str,
    causes: Sequence[Mapping[str, object]],
    *,
    horizon: Number | None = None,
) -> TimeQuestion:
    """Prepare additions for one timed failure from a static placement.

    Pass one simultaneous set of causes in the form returned by `Case.causes`.
    When the case combines several distinct cause sets, pick one entry of
    `Case.cause_weights`. Every supplied cause takes effect at time zero. If the
    file already asks this question, return its name with no changes.

    The horizon is in the model's time unit. By default use twice the sum of
    the largest timing fact per field and one traversal of the longest possible
    simple path at the maximum propagation delay, with a one-second minimum.
    This sets a finite observation window. The actual run reports convergence.
    Unsupported requests raise `netlab_model.Refused`.
    """
    if horizon is not None and (
        type(horizon) not in (int, float, Fraction)
        or (isinstance(horizon, float) and not isfinite(horizon))
        or horizon <= 0
    ):
        _refuse("range", "The horizon must be a positive finite time")
    if not causes or any(not isinstance(cause, Mapping) for cause in causes):
        _refuse("invalid-failure", "Choose at least one failure of the case")
    if (
        not isinstance(question, str)
        or question.removeprefix("/") not in model.questions.addresses
    ):
        _refuse("invalid-question", f"No question named {question!r}")
    question = question.removeprefix("/")
    row = model.questions.row(question)
    table = model.questions
    if table.column("type").value_at(row) != "placement":
        _refuse(
            "not-implemented",
            "A time question can follow a computed placement",
            question,
        )
    for field in ("forwarding", "maintenance", "at"):
        if _stated(table, row, field):
            _refuse(
                "not-implemented", f"Cannot reproduce placement with {field}", question
            )
    if _stated(table, row, "scale") and table.column("scale").value_at(row) != 1:
        _refuse(
            "not-implemented", "A time question has no placement scale field", question
        )

    document: dict = model_document(model)
    questions, failures = (
        document.setdefault("questions", {}),
        document.setdefault("failures", {}),
    )
    wanted = tuple(map(int, table.relation("demands").targets_at(row)))
    demand_names = model.demands.address(wanted)
    failure_name = _free_name(failures, f"{question}-case")
    question_name = _free_name(questions, f"{question}-over-time")
    members = [_one_failure(cause, model) for cause in causes]
    failure = {"modes": [{"weight": 1, "failures": members}]}
    timed = {
        "type": "loss_over_time",
        "demands": demand_names,
        "failures": failure_name,
        "horizon": horizon if horizon is not None else 1,
    }
    failures[failure_name], questions[question_name] = failure, timed
    prepared = ask(build_model(document), question_name)
    _validate_time(prepared)
    expected = _failure_key(prepared)
    if not expected or len(expected) != len(members):
        _refuse(
            "ambiguous-failure",
            "The supplied elements do not identify one exact set of failures",
        )
    for other in table.addresses:
        if table.column("type").value_at(table.row(other)) != "loss_over_time":
            continue
        try:
            old = ask(model, other)
        except Refused:
            continue
        assert old.time is not None
        if (
            set(map(int, old.demands.rows)) == set(wanted)
            and _failure_key(old) == expected
            and (horizon is None or old.time.horizon == horizon)
        ):
            _validate_time(old)
            times = _times(old)
            return TimeQuestion(
                other,
                True,
                (),
                (
                    *times,
                    QuestionTime(
                        "horizon", other, old.time.horizon, old.time.unit, True
                    ),
                ),
            )

    times = _times(prepared)
    if horizon is None:
        # An absent propagation reading contributes no estimate. Ask uses the
        # model's own delay checks when the selected routing protocol needs it.
        timed["horizon"] = _default_horizon(prepared, times)
        ask(build_model(document), question_name)
    changes = (
        Change("failures", failure_name, "added", after=failure),
        Change("questions", question_name, "added", after=timed),
    )
    return TimeQuestion(
        question_name,
        False,
        changes,
        (
            *times,
            QuestionTime(
                "horizon",
                question_name,
                timed["horizon"],
                model.units.effective_time,
                horizon is not None,
            ),
        ),
    )
