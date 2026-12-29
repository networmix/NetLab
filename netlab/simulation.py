"""Run NetLab-Model questions in-process through their selected engines."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence, Set
from dataclasses import replace
from time import perf_counter
from typing import TYPE_CHECKING, TypeAlias, cast

from .results import (
    Issue,
    Outcome,
    Run,
    StaticSelection,
    TimeSelection,
    _issue,
    _normalize_static_outputs,
    _normalize_time_outputs,
    _refusal_issues,
)

if TYPE_CHECKING:
    from fractions import Fraction

    from netlab_model import (
        Answer,
        EffectiveTimeCase,
        GateRefusal,
        GateResult,
        GateViolations,
        Model,
        Refused,
        Request,
        Result,
        Results,
        Study,
        TimeStudy,
        Tunnel,
    )
    from netlab_sim.frontend import ControllerRequest, GateRequest
    from netlab_sim.frontend import Outputs as TimeOutputs


def _state_key(case: EffectiveTimeCase) -> tuple:
    """Keep the faults, task actions and reaction phases of a forecast state.

    Equal consequences are not enough. A cut rail can leave every link up and
    still decide what the next cut takes down. Finished work leaves no task, but
    the capacity that it gave a link stays. For a task, Model adds its
    target to the failures when down and applies its drain otherwise. The
    phase start only sets the forecast instant, supplied on each cache hit.
    What the state offers at that instant is a key of its own.
    """
    return (
        tuple((fault.causes, fault.expand_groups) for fault in case.causes),
        tuple(
            (task.cause, task.phases[phase].down, task.phases[phase].drain)
            for task, phase in case.tasks
            # Work without phases changes nothing in the network.
            if task.phases
        ),
        tuple((group.cause, phase) for group, phase in case.reactions),
        case.capacities,
    )


_Found: TypeAlias = "GateViolations | GateRefusal | None"
_Solved: TypeAlias = "dict[tuple, GateViolations | None]"


def _offers(request: Request) -> tuple:
    """The exact offers a static question places, by study and by case if they differ."""
    return tuple(
        tuple(
            request.case_amounts(i, j)
            for j in range(len(study.demand_factors) if study.demand_factors else 1)
        )
        for i, study in enumerate(request.studies)
    )


def _make_gate(
    timed: Request,
    solved: _Solved,
    *,
    answers: Mapping[str, Answer[Study | TimeStudy]],
    results: Results | Sequence[Results] | None,
    workers: int | None,
) -> Callable[[GateRequest], GateResult]:
    from netlab_model import (
        Refused,
        ask,
        attach,
        gate_refusal_reason,
        gate_violations,
    )
    from ngraph.frontend import run

    assert timed.time is not None
    model, horizon = timed.model, timed.time.horizon
    # A forecast passes the same states again for each candidate and each start.
    # The offers of a question keep until its next boundary. After it, a state is
    # asked again, and solved again only if the offers are new to it.
    asked: dict[tuple, _Found] = {}

    def check(name: str, at: Fraction, case: EffectiveTimeCase, state: tuple) -> _Found:
        try:
            request = ask(
                model,
                name,
                answers=answers,
                results=results,
                base=case,
                at=at,
                # A forecast can end at the horizon, where no later offer exists.
                before=at == horizon,
            )
            key = (name, *state, _offers(request))
            if key not in solved:
                answer = attach(model, request, run(request, workers=workers))
                violated = answer.verdict == "violated"
                solved[key] = gate_violations(answer) if violated else None
            return solved[key]
        except Refused as error:
            return gate_refusal_reason(name, error)

    def gate(call: GateRequest) -> GateResult:
        """Give each blocking question with the first forecast state it blocks."""
        checks: list[GateViolations | GateRefusal] = []
        for name in call.questions:
            for at, case in call.states:
                state = _state_key(case)
                until = timed.next_gate_change((name,), at)
                key = (name, *state, until)
                if key not in asked:
                    asked[key] = check(name, at, case, state)
                if (found := asked[key]) is not None:
                    checks.append(cast("GateViolations", {**found, "at": at}))
                    break
        return tuple(checks)

    return gate


def _make_controller(
    request: Request,
) -> Callable[[ControllerRequest], Sequence[Tunnel]]:
    """Place the tunnels of a time question's meshes with NetGraph.

    The answer depends only on the topology and the offers of the call, as
    `repeatable_controller` declares to NetLab-Sim.
    """
    from ngraph.frontend import place_tunnels

    def controller(call: ControllerRequest) -> Sequence[Tunnel]:
        return place_tunnels(request, call.topology, call.offers)

    return controller


def run(
    model: Model,
    *,
    names: str | Iterable[str] = (),
    results: Results | Sequence[Results] | None = None,
    workers: int | None = None,
    outputs: StaticSelection | None = None,
    time_outputs: TimeSelection | None = None,
) -> Run:
    """Answer selected model questions in-process and index them by address.

    Without ``names`` it answers all but those that only a maintenance ``gate`` can
    ask, because their demand changes with time and they state no ``at``.
    Each question is asked as its model states it: a drawn study draws with
    the seed the model writes, and a scale search keeps to the question's
    ``resolution`` and ``up_to``. For another draw, ask a model made with
    ``model.with_seed(question, seed)``. ``outputs`` apply to every static
    question, except ``reference_cost``, which only a computed placement keeps.
    Use ``outputs`` for NetGraph diagnostics such as ``forwarding`` and
    ``time_outputs`` for NetLab-Sim delivery intervals, table captures and
    link loads.
    """
    return _run_questions(
        model,
        names=names,
        results=results,
        workers=workers,
        outputs=outputs,
        time_outputs=time_outputs,
        publish=False,
    )


def _time_document_error(name: str, error: Exception) -> Refused:
    from netlab_model import Refusal, Refused

    return Refused((Refusal("invalid-time-run", str(error), elements=(name,)),))


def _check_time_document(
    model: Model,
    answer: Answer[TimeStudy],
    document: dict,
    selection: TimeSelection | None,
) -> None:
    import netlab_model as model_api

    from .run_record import _check_time_outputs

    request = answer.request
    assert request is not None
    try:
        check_prepared = getattr(model_api, "check_prepared_time_answer", None)
        if check_prepared is None:
            model_api.build_answers(document, model=model)
        else:
            check_prepared(request, document)
        _check_time_outputs({"name": answer.question}, document, selection)
        selected = request.network.bind_loads(
            False if selection is None else selection.loads
        )
        limited = answer.load_size_limit is not None
        if any(
            study.scopes != (None if limited else selected) for study in answer.studies
        ) or (limited and selected is None):
            raise ValueError("load series do not match the selected link directions")
    except model_api.Refused:
        raise
    except (ValueError, TypeError, LookupError) as error:
        raise _time_document_error(answer.question, error) from error


_PreparedTime: TypeAlias = "tuple[Request, Callable[[], Result[TimeStudy]], float]"


def _sim_outputs(selection: TimeSelection | None) -> TimeOutputs | None:
    if selection is None:
        return None
    from netlab_sim.frontend import Outputs

    return Outputs(
        delivery=selection.delivery,
        tables_at=selection.tables_at,
        loads=selection.loads,
        recovery=selection.recovery,
        fullest=selection.fullest,
    )


def _run_questions(
    model: Model,
    *,
    names: str | Iterable[str],
    results: Results | Sequence[Results] | None,
    workers: int | None,
    outputs: StaticSelection | None,
    time_outputs: TimeSelection | None,
    publish: bool,
    time_documents: dict[str, dict] | None = None,
    prepared_time: _PreparedTime | None = None,
) -> Run:
    """Answer selected questions; ``publish`` asks NetGraph for publication evidence.

    A published job needs the evidence NetLab-Model projects its answers
    document from. A question that cannot publish a requested reading is
    refused at that output.
    """
    from importlib.metadata import version

    from netlab_model import (
        MissingInput,
        Model,
        Place,
        Refusal,
        Refused,
        Results,
        ask,
        attach,
        version_mismatch,
    )

    from ._planned import run_order

    start = perf_counter()
    if not isinstance(model, Model):
        raise ValueError(
            f"model: expected a NetLab-Model Model, got {type(model).__name__}"
        )
    if workers is not None and (type(workers) is not int or workers < 1):
        raise ValueError(
            f"workers: expected a positive integer or None, got {workers!r}"
        )
    if isinstance(names, str):
        selected = (names,)
    elif isinstance(names, (Mapping, Set, bytes, bytearray)):
        raise ValueError("names: expected a selector or ordered iterable of selectors")
    else:
        try:
            selected = tuple(names)
        except TypeError as error:
            raise ValueError(
                "names: expected a selector or ordered iterable of selectors"
            ) from error
    for index, name in enumerate(selected):
        if not isinstance(name, str):
            raise ValueError(f"names[{index}]: expected a text selector")
    if results is None or isinstance(results, Results):
        recorded = results
    else:
        if not isinstance(results, Sequence) or isinstance(
            results, (str, bytes, bytearray)
        ):
            raise ValueError("results: expected Results or a sequence of Results")
        recorded = tuple(results)
        for index, item in enumerate(recorded):
            if not isinstance(item, Results):
                raise ValueError(f"results[{index}]: expected NetLab-Model Results")
    flags = _normalize_static_outputs(outputs)
    time_selection = _normalize_time_outputs(time_outputs)
    answers: dict[str, Answer[Study | TimeStudy]] = {}
    outcomes: dict[str, Outcome] = {}
    run_time = None
    time_readings: TimeOutputs | None = None
    try:
        ordered = run_order(model, selected)
        kinds = model.questions.column("type")
        selected_types = (
            tuple(
                (int(row), kinds.value_at(int(row)))
                for row in model.questions.rows(ordered)
            )
            if ordered
            else ()
        )
        question_types = {
            model.questions.addresses[row]: kind for row, kind in selected_types
        }
        first_time = next(
            (row for row, kind in selected_types if kind == "loss_over_time"), None
        )
        if first_time is not None:
            name = model.questions.addresses[first_time]
            place = model.place(int(kinds.place[first_time]))
            if mismatch := version_mismatch("netlab", "netlab_sim"):
                needed, installed = mismatch.needed, mismatch.installed
                raise Refused(
                    (
                        Refusal(
                            "sim-version",
                            f"Question {name!r} requires NetLab-Sim {needed}, and "
                            f"{installed} is installed. Run `pip install -U netlab`",
                            places=(place,),
                            elements=(name,),
                        ),
                    )
                )
            from netlab_sim.frontend import run as run_time

            time_readings = _sim_outputs(time_selection)
        elif time_selection is not None:
            raise Refused(
                (
                    Refusal(
                        "unused-time-outputs",
                        "Delivery and loads over time come only from a loss_over_time "
                        "question, and none is selected. Select one, or leave out --loads "
                        "(time_outputs in Python and in a study file)",
                    ),
                )
            )
    except Refused as exc:
        return Run(
            model,
            selected,
            workers,
            "refused",
            perf_counter() - start,
            results=recorded,
            _issues=tuple(map(_issue, exc.refusals)),
            _outputs=flags,
            _time_outputs=time_selection,
        )
    from ngraph import InputError, Outputs
    from ngraph.frontend import run as run_static

    from ._screen_loads import placement_load_selection

    readings = Outputs(**flags)
    solved: _Solved = {}
    for name in ordered:
        question_start = perf_counter()
        answer = document = None
        failure_seeds: tuple[int | None, ...] = ()
        issues: tuple[Issue, ...] = ()
        missing_inputs: tuple[str, ...] = ()
        try:
            ready = (
                prepared_time
                if prepared_time is not None and prepared_time[0].question == name
                else None
            )
            request = (
                ready[0]
                if ready
                else ask(model, name, answers=answers, results=recorded)
            )
            if ready:
                question_start = ready[2]
            failure_seeds = tuple(study.seed for study in request.studies)
            if request.solver == "netlab-sim":
                from importlib.metadata import version

                import netlab_model as model_api

                assert run_time is not None
                try:
                    if ready:
                        timed = ready[1]()
                    else:
                        timed = run_time(
                            request,
                            outputs=time_readings,
                            gate=_make_gate(
                                request,
                                solved,
                                answers=answers,
                                results=recorded,
                                workers=workers,
                            ),
                            controller=_make_controller(request),
                            repeatable_controller=True,
                        )
                    versions = {"netlab-sim": version("netlab-sim")}
                    prepare = getattr(model_api, "prepare_time_answer", None)
                    if prepare is None:
                        attached = attach(model, request, timed)
                        document = model_api.project_answers(
                            model, (attached,), versions=versions, check=False
                        )
                    else:
                        attached, document = prepare(request, timed, versions=versions)
                    if time_documents is None:
                        _check_time_document(model, attached, document, time_selection)
                except (Refused, MissingInput):
                    raise
                except (ValueError, TypeError, LookupError) as error:
                    raise _time_document_error(name, error) from error
                if time_documents is not None:
                    time_documents[name] = document
                answer = attached
            else:
                # The least healthy path cost belongs to a computed placement.
                kept = readings
                if readings.reference_cost and (
                    request.type != "placement" or request.replays
                ):
                    kept = replace(readings, reference_cost=False)
                if publish and request.type == "max_scale" and not kept.loads:
                    # Publication keeps only the reference and worst cases by default.
                    kept = replace(kept, loads=True)
                try:
                    # The evidence lets NetLab-Model project the answer for publication.
                    static = (
                        run_static(
                            request,
                            workers=workers,
                            outputs=kept,
                            evidence=True,
                            load_selection=placement_load_selection(request)
                            if request.type == "placement"
                            and not request.replays
                            and not kept.loads
                            else None,
                        )
                        if publish
                        else run_static(request, workers=workers, outputs=kept)
                    )
                except InputError as error:
                    if not publish or error.path[:1] != ("outputs",):
                        raise
                    # A reading this question cannot publish refuses it alone.
                    place = Place("<outputs>", key_path=tuple(map(str, error.path)))
                    raise Refused(
                        (
                            Refusal(
                                "unpublishable-output",
                                f"Question {name!r}: {error}",
                                places=(place,),
                                elements=(name,),
                            ),
                        )
                    ) from error
                answer = attach(model, request, static)
        except Refused as exc:
            status, issues = "refused", _refusal_issues(exc)
        except MissingInput as exc:
            status, missing_inputs = "not_answered", exc.names
        else:
            status = "answered"
            answers[name] = answer
        outcomes[name] = Outcome(
            name,
            cast(str, question_types[name]),
            status,
            perf_counter() - question_start,
            answer=answer,
            missing_inputs=missing_inputs,
            failure_seeds=failure_seeds,
            _issues=issues,
            _has_loads=readings.loads
            or (readings.edge_flows and question_types[name] == "placement"),
            _timed=document
            if time_documents is None and status == "answered"
            else None,
        )
    return Run(
        model,
        selected,
        workers,
        "completed",
        perf_counter() - start,
        results=recorded,
        _outcomes=outcomes,
        _outputs=flags,
        _time_outputs=time_selection,
    )
