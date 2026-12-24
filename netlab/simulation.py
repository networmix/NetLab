"""Run NetLab-Model questions in-process through their selected engines."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping, Sequence, Set
from dataclasses import replace
from importlib.metadata import Distribution, PackageNotFoundError, distribution
from importlib.util import find_spec
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, TypeAlias, cast

from .results import (
    Outcome,
    Run,
    StaticSelection,
    TimeSelection,
    _issue,
    _keeps_loads,
    _normalize_static_outputs,
    _normalize_time_outputs,
    _search_facts,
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
        Refusal,
        Request,
        Results,
        Study,
        TimeStudy,
        Tunnel,
    )
    from netlab_sim.frontend import ControllerRequest, GateRequest
    from netlab_sim.frontend import Outputs as TimeOutputs
    from ngraph import Outputs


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
    """Place the tunnels of a time question's meshes with NetGraph."""
    from ngraph.frontend import place_tunnels

    def controller(call: ControllerRequest) -> Sequence[Tunnel]:
        return place_tunnels(request, call.topology, call.offers)

    return controller


def _release(version: str) -> tuple[int, ...]:
    """The numbers of a version. A build made before a release counts as the release."""
    return tuple(map(int, re.findall(r"\d+", version)[:3]))


def _pip_installed(module: str) -> Distribution | None:
    """The wheel that Python loads a package from, None for a source tree."""
    try:
        wheel = distribution(module.replace("_", "-"))
    except PackageNotFoundError:
        return None
    spec = find_spec(module)
    file = Path(str(wheel.locate_file(f"{module}/__init__.py")))
    if wheel.read_text("RECORD") is None or spec is None or spec.origin is None:
        return None
    return wheel if Path(spec.origin).resolve() == file.resolve() else None


def _sim_mismatch() -> tuple[str, str] | None:
    """The versions of NetLab-Sim that NetLab needs and the installed one, if it is not one of them.

    NetLab-Sim is optional, so pip keeps an earlier one when it updates NetLab
    alone, and `pip check` does not report it. The bounds are those of the `sim`
    extra in the metadata of the installed NetLab.
    """
    netlab, sim = _pip_installed("netlab"), _pip_installed("netlab_sim")
    if netlab is None or sim is None:
        return None
    for needed in netlab.requires or ():
        if needed.startswith("netlab-sim"):
            bounds = dict(re.findall(r"(>=|<)([\d.]+)", needed))
            low, high = bounds[">="], bounds["<"]
            if not _release(low) <= _release(sim.version) < _release(high):
                return f">={low},<{high}", sim.version
    return None


def run(
    model: Model,
    *,
    names: str | Iterable[str] = (),
    results: Results | Sequence[Results] | None = None,
    workers: int | None = None,
    outputs: Outputs | StaticSelection | None = None,
    time_outputs: TimeOutputs | TimeSelection | None = None,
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


def _run_questions(
    model: Model,
    *,
    names: str | Iterable[str],
    results: Results | Sequence[Results] | None,
    workers: int | None,
    outputs: Outputs | StaticSelection | None,
    time_outputs: TimeOutputs | TimeSelection | None,
    publish: bool,
) -> Run:
    """Answer selected questions; ``publish`` asks NetGraph for publication evidence.

    A published job needs the evidence NetLab-Model projects its answers
    document from. Scale search loads are measured at the established scale
    when that answer is projected for publication. A question that cannot
    publish another requested reading is refused at that output.
    """
    from netlab_model import (
        MissingInput,
        Model,
        Place,
        Refusal,
        Refused,
        Results,
        ask,
        attach,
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
            if mismatch := _sim_mismatch():
                needed, installed = mismatch
                raise Refused(
                    (
                        Refusal(
                            "sim-version",
                            f"Question {name!r} requires NetLab-Sim {needed}, and "
                            f"{installed} is installed. Run `pip install 'netlab[sim]'`",
                            places=(place,),
                            elements=(name,),
                        ),
                    )
                )
            try:
                from netlab_sim.frontend import Outputs as SimOutputs
                from netlab_sim.frontend import run as run_time
            except ModuleNotFoundError as error:
                if error.name != "netlab_sim":
                    raise
                raise Refused(
                    (
                        Refusal(
                            "missing-sim",
                            f"Question {name!r} requires NetLab-Sim. Run `pip install 'netlab[sim]'`",
                            places=(place,),
                            elements=(name,),
                        ),
                    )
                ) from error
            if time_selection is not None:
                time_readings = SimOutputs(
                    delivery=time_selection.delivery,
                    tables_at=time_selection.tables_at,
                    loads=time_selection.loads,
                )
        elif time_selection is not None:
            raise Refused(
                (
                    Refusal(
                        "unused-time-outputs",
                        "time_outputs requires a selected time question",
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

    readings = Outputs(**flags)
    solved: _Solved = {}
    for name in ordered:
        question_start = perf_counter()
        answer = None
        failure_seeds: tuple[int | None, ...] = ()
        refusals: tuple[Refusal, ...] = ()
        missing_inputs: tuple[str, ...] = ()
        search = ()
        try:
            request = ask(model, name, answers=answers, results=recorded)
            failure_seeds = tuple(study.seed for study in request.studies)
            if request.solver == "netlab-sim":
                assert run_time is not None
                try:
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
                    )
                except (Refused, MissingInput):
                    raise
                except ValueError as error:
                    raise Refused(
                        (Refusal("invalid-time-run", str(error), elements=(name,)),)
                    ) from error
                answer = attach(model, request, timed)
            else:
                # The least healthy path cost belongs to a computed placement.
                kept = readings
                if readings.reference_cost and (
                    request.type != "placement" or request.replays
                ):
                    kept = replace(readings, reference_cost=False)
                if publish and request.type == "max_scale" and kept.loads:
                    # Preserve the job's selection. Publication collects loads
                    # at each verified best placement after the search.
                    kept = replace(kept, loads=False)
                try:
                    # The evidence lets NetLab-Model project the answer for publication.
                    static = (
                        run_static(
                            request, workers=workers, outputs=kept, evidence=True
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
                if request.type == "max_scale":
                    search = _search_facts(static.studies)
                answer = attach(model, request, static)
        except Refused as exc:
            status, refusals = "refused", exc.refusals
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
            _issues=tuple(map(_issue, refusals)),
            _search=search,
            _has_loads=_keeps_loads(flags),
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
