"""Write the question that follows the failures of a placement over time."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import (
    Callable,
    Collection,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from dataclasses import dataclass, replace
from fractions import Fraction
from math import ceil, isfinite
from typing import TYPE_CHECKING, Any, NoReturn, cast

from ._question_traffic import same_traffic
from ._written import Path, names_in_use, own_record, record, statement, value_at
from .simulation import _make_controller

if TYPE_CHECKING:
    from netlab_model import (
        Change,
        Model,
        Number,
        Picked,
        ReferenceColumn,
        Request,
        Table,
        TimedFault,
    )

NO_TIME_QUESTION = "no-time-question"
"""The rule by which a placement is refused that no question over time can follow.

Every other refusal is about the model, such as a time that it does not state.
"""

_NOT_IN_NAMES = re.compile(r"[\s/.\[\]$*~,]+")


@dataclass(frozen=True, slots=True)
class QuestionTime:
    """One timing fact that applies to the question, in the model's time unit."""

    field: str
    target: str
    value: int | float | None
    unit: str
    stated: bool
    required: bool = False


@dataclass(frozen=True, slots=True)
class TimeQuestion:
    """The question to open or the additions that create it.

    Each change uses `Change.kind` for the YAML section, `address` for the
    record as the document writes it, the optional `field` for a field, and
    `after` for the value. `paths` has the key path of each change in the
    document. A record such as `net[$p]` can stand for several elements.

    A change with `after=None` is a field to fill in before saving. Each element
    that it stands for has a timing fact with `required=True`. `times` includes
    the selected horizon.

    `runs` counts the failures that the question follows, each in a run of its
    own. Each failure study adds one run without failures.

    `convergence` is an upper bound on the time until forwarding is stable
    when only detection, shortest-path computation and FIB installation apply
    and their timings are all known.
    """

    question: str
    exists: bool
    changes: tuple[Change, ...]
    paths: tuple[Path, ...]
    times: tuple[QuestionTime, ...]
    runs: int
    convergence: int | float | None = None


def _refuse(rule: str, message: str, *elements: str) -> NoReturn:
    from netlab_model import Refusal, Refused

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


def check_placement(
    model: Model, question: str, causes: Sequence[Mapping[str, object]]
) -> None:
    """Refuse a case that has no counterpart over time, whatever the model states.

    NetLab-Model knows this from the question and the causes, which
    `failure_members` has checked, and no other model is built.
    """
    picks = [
        (
            cast(Any, cause["effect"]),
            (str(cause.get("failure", "")), "domains", model.domains.row(domain)),
        )
        for cause in causes
        if (domain := cast(Mapping, cause["element"]).get("domain")) is not None
    ]
    _check_followed(model, question, picks)


def _check_followed(model: Model, question: str, picks: Iterable[Picked]) -> None:
    from netlab_model import Refused, time_question_refusal

    if (reason := time_question_refusal(model, question, picks)) is not None:
        raise Refused((replace(reason, rule=NO_TIME_QUESTION),))


def failure_members(model: Model, causes: Sequence[Mapping[str, object]]) -> list[dict]:
    """The failures that take down the causes of one case, as a file writes them."""
    members: list[dict] = []
    for cause in causes:
        member = _one_failure(cause, model)
        if member not in members:
            members.append(member)
    return members


def _free_name(section: Mapping[str, object], prefix: str) -> str:
    name, number = prefix, 1
    while name in section:
        number += 1
        name = f"{prefix}-{number}"
    return name


def _write(document: dict, path: Path, value: object) -> None:
    *records, last = path
    for key in records:
        document = document.setdefault(key, {})
    document[last] = value


def _copied(model: Model, document: dict, row: int, field: str) -> Any:
    """A field of a question as the file writes it, for a question beside it.

    None if the text has a meaning only where it stands, as one with the number of a
    group member has.
    """
    value = statement(model, document, model.questions, row, field)
    known = document.get("vars", {}).keys()
    return value if known >= set(names_in_use(value)) else None


def _named_demands(model: Model, wanted: Collection[int]) -> str | list[str]:
    """The fewest sets and demands that hold just these demands, by their addresses."""
    table = model.demands
    holders = cast("ReferenceColumn", table.column("holder")).targets.tolist()
    inside: dict[int, list[int]] = {}
    for row, above in enumerate(holders):
        if above >= 0:
            inside.setdefault(above, []).append(row)

    def whole(row: int) -> bool:
        return row in wanted or (row in inside and all(map(whole, inside[row])))

    def named(row: int) -> Iterator[str]:
        if whole(row):
            yield table.addresses[row]
        else:
            for one in inside.get(row, ()):
                yield from named(one)

    names = [
        name for row, above in enumerate(holders) if above < 0 for name in named(row)
    ]
    return names[0] if len(names) == 1 else names


def _missing_spf(model: Model) -> tuple[frozenset[str], list[Path]]:
    """The routing domains without an SPF delay, and the records to write it in.

    A record that stands for several domains gets the delay if none of them has one.
    Otherwise each domain without it gets a record of its own, because a second
    statement for the others would be refused.
    """
    from netlab_model import resolved_network

    table = model.domains
    missing = {}
    for domain in resolved_network(model).routing_domains:
        forwarding = table.value("forwarding", domain.row)
        if isinstance(forwarding, Mapping) and (
            forwarding.get("routing") == "bgp" and not forwarding.get("igp")
        ):
            continue
        if not _stated(table, domain.row, "spf_delay"):
            missing[domain.row] = record(model, table, domain.row, "nodes")
    shared = {
        record(model, table, row, "nodes")
        for row in range(len(table))
        if row not in missing
    }
    names = {row: str(table.addresses[row]) for row in missing}
    paths = (
        own_record("domains", names[row]) if path is None or path in shared else path
        for row, path in missing.items()
    )
    return frozenset(names.values()), list(dict.fromkeys(paths))


def _plain_number(value: Number) -> int | float:
    from netlab_model import read_fraction

    exact = read_fraction(value)
    return exact.numerator if exact.denominator == 1 else float(value)


def _faults(request: Request) -> tuple[TimedFault, ...]:
    """What fails at time zero, for each run with a failure of its own.

    Empty if anything else happens during the runs.
    """
    time = request.time
    assert time is not None
    if time.outages or time.processes or time.maintenance or time.campaigns:
        return ()
    return tuple(
        run.initial
        for study in request.studies
        for run in study.time_runs
        if run.initial.causes
    )


def _together(picks: Iterable[Picked]) -> frozenset:
    """What fails together, whichever failure of the model names it."""
    return frozenset((effect, kind, target) for effect, (_, kind, target) in picks)


def _followed(request: Request) -> list[Counter[frozenset]]:
    """The failures of each policy of a question over time, by the number of runs."""
    if not _faults(request):
        return []
    return [
        Counter(
            _together(run.initial.causes)
            for run in study.time_runs
            if run.initial.causes
        )
        for study in request.studies
    ]


def _same_runs(one: list[Counter[frozenset]], other: list[Counter[frozenset]]) -> bool:
    """Whether two questions simulate the same policy by policy, in any order."""

    def policies(laws: list[Counter[frozenset]]) -> Counter[frozenset]:
        return Counter(frozenset(law.items()) for law in laws)

    return policies(one) == policies(other)


def _static_sets(model: Model, question: str) -> tuple[list[set], tuple[Picked, ...]]:
    """The failures of each policy of a placement, and all that fails in them."""
    from netlab_model import ask

    laws, picks = [], {}
    for study in ask(model, question).studies:
        cases, sets = study.cases, set()
        laws.append(sets)
        for causes, weights in zip(cases.causes, cases.cause_weights, strict=True):
            picks.update(dict.fromkeys(causes))
            sets.update(_together(causes[i] for i in chosen) for chosen, _ in weights)
        sets.discard(frozenset())
    return laws, tuple(picks)


def _stated(table: Table, row: int, field: str) -> bool:
    from netlab_model import State

    column = table.get_column(field)
    return column is not None and bool(column.state[row] == State.STATED)


def _times(
    request: Request, *, missing_spf: Collection[str]
) -> tuple[QuestionTime, ...]:
    from netlab_model import Refused, State

    model, time = request.model, request.time
    assert time is not None
    values = []

    def put(
        field: str,
        target: str,
        value: Number | None,
        stated: bool = True,
        *,
        required: bool = False,
    ) -> None:
        number = None if value is None else _plain_number(value)
        values.append(QuestionTime(field, target, number, time.unit, stated, required))

    question_row = model.questions.row(request.question)
    put(
        "quiet_time",
        request.question,
        time.quiet_time,
        _stated(model.questions, question_row, "quiet_time"),
    )
    for row in map(int, request.network.leaves):
        name = model.nodes.addresses[row]
        for field in ("detection_time", "fib_update_time"):
            if _stated(model.nodes, row, field):
                put(
                    field, name, cast("Number", model.nodes.column(field).value_at(row))
                )
            else:
                put(field, name, None, False)
    policies = request.forwarding_models
    if request.controller is not None:
        policies = (*policies, request.controller.forwarding)
    open_r = False
    for domain in request.network.routing_domains:
        row = domain.row
        name = model.domains.addresses[row]
        for field in ("spf_delay", "decision_delay"):
            if field == "spf_delay" and name in missing_spf:
                put(field, name, None, False, required=True)
            elif _stated(model.domains, row, field):
                put(
                    field,
                    name,
                    cast("Number", model.domains.column(field).value_at(row)),
                )
            elif field == "spf_delay" or request.bgp is not None:
                put(field, name, None, False)
        if not any(
            policy.domain == row
            and (policy.routing == "open_r" or policy.options.get("igp") == "open_r")
            for policy in policies
        ):
            continue
        open_r = True
        try:
            from netlab_sim.frontend import open_r_timers

            timers = open_r_timers(request, row)
        except (ImportError, Refused):
            # Report the written facts even if Sim cannot supply defaults.
            timers = time.open_r_timers(model, row)
        for field, value in timers.items():
            put(field, name, value, _stated(model.domains, row, field))
    if open_r or request.bgp is not None:
        network = request.network
        for pos, row in enumerate(map(int, network.link_rows)):
            name = model.links.identity(row)
            for sender, column in (
                (network.a[pos], network.delay.from_a),
                (network.b[pos], network.delay.from_b),
            ):
                known = bool(column.state[pos] == State.STATED)
                put(
                    "delay",
                    f"{name} from {model.nodes.addresses[int(sender)]}",
                    column.value_at(pos) if known else None,
                    known,
                )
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


def _components(nodes: Sequence[int], edges: Sequence[tuple[int, int]]) -> int:
    neighbours: dict[int, list[int]] = {node: [] for node in nodes}
    for a, b in edges:
        neighbours[a].append(b)
        neighbours[b].append(a)
    remaining = set(neighbours)
    count = 0
    while remaining:
        count += 1
        pending = [remaining.pop()]
        while pending:
            for other in neighbours[pending.pop()]:
                if other in remaining:
                    remaining.remove(other)
                    pending.append(other)
    return count


def _open_r_window(request: Request, maxima: Mapping[str, Fraction]) -> Fraction:
    from netlab_model import TimeCaseResolver

    resolver = TimeCaseResolver(request.model)
    return max(
        _fault_window(request, maxima, resolver.resolve((fault,)).failures)
        for fault in _faults(request)
    )


def _fault_window(
    request: Request, maxima: Mapping[str, Fraction], failed: Any
) -> Fraction:
    from netlab_model import State, case_capacities

    model, network = request.model, request.network
    remaining = case_capacities(model, network, failed.circuits)
    broken = set(failed.links)
    broken.update(row for row, capacities in remaining.items() if not any(capacities))
    down = set(failed.nodes)
    igp_links = None if request.bgp is None else set(request.bgp.igp_links)
    nodes = tuple(map(int, network.leaves))
    leaves = set(nodes)
    intact, after = [], []
    reporting = set()
    for row, a, b in zip(network.link_rows, network.a, network.b, strict=True):
        if igp_links is not None and row not in igp_links:
            continue
        ends = (int(a), int(b))
        if not leaves.issuperset(ends):
            continue
        intact.append(ends)
        if row in broken or down.intersection(ends):
            reporting.update(set(ends) - down)
        else:
            after.append(ends)
    if not reporting:
        return Fraction(0)
    detection = model.nodes.get_column("detection_time")
    carrier = (
        max(
            (
                Fraction(cast("Number", detection.value_at(node)))
                for node in reporting
                if detection.state[node] == State.STATED
            ),
            default=Fraction(0),
        )
        if detection is not None
        else Fraction(0)
    )
    # The local port reports the cut even if a peer expires its hold earlier.
    loss_notice = carrier + maxima["link_down_delay"]
    spf = maxima.get("spf_delay", Fraction(0))
    decision = max(spf, maxima.get("debounce_max", Fraction(0))) if spf else spf
    withdrawal = (
        maxima.get("route_delete_delay", Fraction(0))
        if _components(nodes, after) > _components(nodes, intact)
        else 0
    )
    return loss_notice + decision + withdrawal


def _known_convergence(times: tuple[QuestionTime, ...]) -> int | float | None:
    """Bound the three consecutive stages by their largest applicable times."""
    from netlab_model import model_number

    known = {"detection_time", "spf_delay", "fib_update_time"}
    if {fact.field for fact in times} != known | {"quiet_time"}:
        # Another protocol has more steps, and only the simulator orders them.
        return None
    maxima: dict[str, int | Fraction] = {}
    for fact in times:
        if fact.field in known:
            if fact.value is None:
                return None
            maxima[fact.field] = max(
                maxima.get(fact.field, Fraction(0)), model_number(fact.value)
            )
    return _plain_number(sum(maxima.values(), Fraction(0)))


def _default_horizon(request: Request, times: tuple[QuestionTime, ...]) -> int:
    maxima: dict[str, Fraction] = {}
    for fact in times:
        if fact.value is not None:
            maxima[fact.field] = max(
                maxima.get(fact.field, Fraction(0)), Fraction(fact.value)
            )
    propagation = max(0, len(request.network.leaves) - 1) * maxima.get("delay", 0)
    ordinary = sum(
        maxima.get(field, Fraction(0))
        for field in (
            "fib_update_time",
            "controller_phase",
            "controller_period",
            "controller_delay",
        )
    )
    if "link_down_delay" in maxima:
        routing = _open_r_window(request, maxima)
    else:
        routing = maxima.get("detection_time", 0) + maxima.get("spf_delay", 0)
    if (bgp := request.bgp) is not None:
        # Asking a question over time has refused a domain without this delay.
        # A path has each AS number once, and once more for each time that a router of
        # the AS accepts its own. News can go round until no such path is left.
        passes: dict[int, int] = {}
        for node, asn in bgp.asn.items():
            passes[asn] = max(passes.get(asn, 1), 1 + bgp.allowas_in[node])
        propagation = maxima.get("delay", 0) * (
            sum(passes[asn] for asn in bgp.asn.values()) - 1
        )
        if "link_down_delay" in maxima:
            routing = max(routing, maxima.get("detection_time", 0))
        routing += max(1, sum(passes.values()) - 1) * maxima["decision_delay"]
    second = 1000 if request.model.units.effective_time == "ms" else 1
    quiet = maxima.get("quiet_time", 0)
    return max(second, ceil(2 * (ordinary + routing + propagation) + quiet))


def failure_over_time(
    model: Model,
    question: str,
    causes: Sequence[Mapping[str, object]] | None = None,
    *,
    horizon: Number | None = None,
) -> TimeQuestion:
    """Prepare additions that follow the failures of a static placement over time.

    Without `causes`, the question follows every failure of the placement, each in
    a run of its own. It names the same records of `failures` and has the same
    draws, so `RunExplorer.failures` finds the run of each static case.

    For one failure, pass one simultaneous set of causes in the form returned by
    `Case.causes`. When the case combines several distinct cause sets, pick one
    entry of `Case.cause_weights`. Every failure takes effect at time zero. If the
    file already asks this question, return its name with no changes.

    The horizon is in the model's time unit. Its default allows time for
    propagation, routing, forwarding and any controller, with a one-second
    minimum. The actual run reports convergence. A missing required SPF delay
    is marked for the caller to fill in. Use `check_failure_over_time` to check
    a new question in NetLab-Sim before saving.
    """
    from netlab_model import Change, Refused, ask, build_model, model_document

    from .jobs import _plain

    if horizon is not None and (
        type(horizon) not in (int, float, Fraction)
        or (isinstance(horizon, float) and not isfinite(horizon))
        or horizon <= 0
    ):
        _refuse("range", "The horizon must be a positive finite time")
    if causes is not None and (
        not causes or any(not isinstance(cause, Mapping) for cause in causes)
    ):
        _refuse(
            "invalid-failure",
            "Choose a failed case and use Case.causes or one cause set from Case.cause_weights",
        )
    if (
        not isinstance(question, str)
        or question.removeprefix("/") not in model.questions.addresses
    ):
        _refuse("invalid-question", f"No question named {question!r}")
    question = question.removeprefix("/")
    members = None if causes is None else failure_members(model, causes)
    check_placement(model, question, causes or ())
    expected: list[set] = []
    if causes is None:
        expected, picks = _static_sets(model, question)
        _check_followed(model, question, picks)
        if not any(expected):
            _refuse(
                "invalid-failure",
                f"{question} has no failures. Set failures on {question!r} to a set "
                "with at least one failure, or choose another placement with failures",
                question,
            )

    row = model.questions.row(question)
    table = model.questions
    document: dict = model_document(model)
    questions, failures = (
        document.setdefault("questions", {}),
        document.setdefault("failures", {}),
    )
    wanted = set(map(int, table.relation("demands").targets_at(row)))
    demands = _copied(model, document, row, "demands")
    if demands is None:
        demands = _named_demands(model, wanted)
    if not demands:
        _refuse(
            "invalid-question",
            f"Write which demands {question!r} places, then follow it over time",
            question,
        )
    prefix = "-".join(filter(None, _NOT_IN_NAMES.split(question)))
    question_name = _free_name(questions, f"{prefix}-over-time")
    changes: list[Change] = []
    if members is None:
        chosen = {}
        for field in ("failures", "iterations", "seed"):
            value = _copied(model, document, row, field)
            if value is None:
                value = _plain(table.value(field, row))
            if value is not None:
                chosen[field] = value
    else:
        failure_name = _free_name(failures, f"{prefix}-case")
        failure = {"modes": [{"weight": 1, "failures": members}]}
        failures[failure_name] = failure
        changes.append(Change("failures", failure_name, "added", after=failure))
        chosen = {"failures": failure_name}
    written_horizon = None if horizon is None else _plain_number(horizon)
    timed = {
        "type": "loss_over_time",
        "demands": demands,
        **chosen,
        "horizon": written_horizon if written_horizon is not None else 1,
    }
    questions[question_name] = timed
    changes.append(Change("questions", question_name, "added", after=timed))
    paths: list[Path] = [(change.kind, change.address) for change in changes]
    missing_spf, spf_records = _missing_spf(model)
    for path in spf_records:
        address = "/".join(path[1::2])
        changes.append(Change("domains", address, "changed", field="spf_delay"))
        paths.append((*path, "spf_delay"))
        _write(document, paths[-1], 0)
    prepared = ask(build_model(document), question_name)
    assert prepared.time is not None
    if set(map(int, prepared.demands.rows)) != wanted:
        _refuse(
            "invalid-question",
            f"The written demand selection of {question!r} did not give the same "
            "demands. Name the demands explicitly in the placement and try again",
            question,
        )
    followed = _followed(prepared)
    if members is not None and [len(one) for law in followed for one in law] != [
        len(members)
    ]:
        _refuse(
            "ambiguous-failure",
            "The supplied elements do not identify one exact set of failures. "
            "Use the full element addresses from Case.causes or one set from Case.cause_weights",
        )
    if members is None and [set(law) for law in followed] != expected:
        _refuse(
            "invalid-question",
            f"The question over time did not give the same failures as {question!r}. "
            "Check the placement's failures selection, or choose one failed case",
            question,
        )
    # Model binds the SPF timer when asking an Open/R question. Use the same
    # temporary defaults to recognize a written question with a missing timer.
    lookup = prepared.model if missing_spf else model
    for other in table.addresses:
        other_row = table.row(other)
        if (
            not _stated(table, other_row, "type")
            or table.column("type").value_at(other_row) != "loss_over_time"
        ):
            continue
        try:
            old = ask(lookup, other)
        except Refused:
            continue
        assert old.time is not None
        if (
            same_traffic(lookup, question, other)
            and _same_runs(_followed(old), followed)
            and (horizon is None or old.time.horizon == prepared.time.horizon)
        ):
            times = _times(old, missing_spf=missing_spf)
            return TimeQuestion(
                other,
                True,
                (),
                (),
                (
                    *times,
                    QuestionTime(
                        "horizon",
                        other,
                        _plain_number(old.time.horizon),
                        old.time.unit,
                        True,
                    ),
                ),
                len(_faults(old)),
                _known_convergence(times),
            )

    times = _times(prepared, missing_spf=missing_spf)
    if horizon is None:
        # An absent propagation reading contributes no estimate. Ask uses the
        # model's own delay checks when the selected routing protocol needs it.
        timed["horizon"] = _default_horizon(prepared, times)
    return TimeQuestion(
        question_name,
        False,
        tuple(changes),
        tuple(paths),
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
        len(_faults(prepared)),
        _known_convergence(times),
    )


_CHECKED_TOGETHER = 16
"""Runs that share one preparation of the network between two calls of ``progress``."""


def _parts(request: Request) -> Iterator[tuple[Request, int]]:
    """A question over time in parts, each with the number of failures in it."""
    if request.demands.profiles is not None or request.demands.drawn_scales:
        # Demand that is drawn or changes belongs to the number of a run.
        yield request, sum(sum(law.values()) for law in _followed(request))
        return
    for study in request.studies:
        for first in range(0, len(study.time_runs), _CHECKED_TOGETHER):
            runs = study.time_runs[first : first + _CHECKED_TOGETHER]
            yield (
                replace(request, studies=(replace(study, time_runs=runs),)),
                sum(bool(run.initial.causes) for run in runs),
            )


def check_failure_over_time(
    model: Model,
    proposal: TimeQuestion,
    *,
    progress: Callable[[int, int], object] | None = None,
) -> None:
    """Check a proposal in NetLab-Sim, including transient forwarding.

    Pass the model used to make the proposal. For a new question, a required
    SPF delay left blank uses zero only during this check. Once the person
    fills it in, prepare and check the proposal against the edited draft
    before saving. An existing question is checked as the model has it,
    because other edits can make the simulator refuse it. It is refused while
    a required SPF delay is blank. A refusal is raised as
    `netlab_model.Refused`. If a run was refused after its failure had begun,
    the message names it and `causes` of the exception has its elements. The
    actual run reports whether forwarding settled within the horizon.

    `progress(checked, total)` is called before the first failure and after
    every few of them. An exception that it raises ends the check.

    The check uses the effective model supplied by the caller. Comparing it with
    a published answer requires that record's input revisions and the source
    bytes and input revisions chosen for the proposed run.
    """
    from netlab_model import ask, build_model, model_document
    from netlab_sim.frontend import check_request

    document: dict = model_document(model)
    for edit, path in zip(proposal.changes, proposal.paths, strict=True):
        if edit.field is None and value_at(document, path) is not None:
            _refuse(
                "invalid-question",
                "Prepare new changes for the edited model",
                edit.address,
            )
        filled = edit.field is None or edit.after is not None
        _write(document, path, edit.after if filled else 0)
    request = ask(build_model(document), proposal.question)
    controller = _make_controller(request) if request.controller is not None else None
    parts, checked = list(_parts(request)), 0
    total = sum(failures for _, failures in parts)
    for part, failures in parts:
        if progress is not None:
            progress(checked, total)
        check_request(part, controller=controller, repeatable_controller=True)
        checked += failures
    if progress is not None:
        progress(checked, total)
