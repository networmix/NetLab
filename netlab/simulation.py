"""Run NetLab-Model questions in-process through their selected engines."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from time import perf_counter
from typing import TYPE_CHECKING, Literal

from .run_record import QuestionRecord, RunRecord

if TYPE_CHECKING:
    from netlab_model import (
        Answer,
        GateRefusal,
        GateResult,
        GateViolations,
        Model,
        Refusal,
        Results,
        Study,
        TimeStudy,
    )
    from netlab_sim.frontend import GateRequest
    from netlab_sim.frontend import Outputs as TimeOutputs
    from ngraph import Outputs


def _make_gate(
    model: Model,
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

    def gate(call: GateRequest) -> GateResult:
        checks: list[GateViolations | GateRefusal] = []
        for name in call.questions:
            try:
                request = ask(
                    model,
                    name,
                    answers=answers,
                    results=results,
                    base=call.candidate_case,
                )
                answer = attach(model, request, run(request, workers=workers))
                if answer.verdict == "violated":
                    checks.append(gate_violations(answer))
            except Refused as error:
                checks.append(gate_refusal_reason(name, error))
        return tuple(checks)

    return gate


def run_model(
    model: Model,
    *,
    names: Iterable[str] = (),
    results: Results | Sequence[Results] | None = None,
    workers: int | None = None,
    outputs: Outputs | None = None,
    time_outputs: TimeOutputs | None = None,
) -> RunRecord:
    """Answer selected model questions in-process without publishing artifacts.

    Each question is asked as its model states it: a drawn study draws with
    the seed the model writes, and a scale search keeps to the question's
    ``resolution`` and ``up_to``. For another draw, ask a model made with
    ``model.with_seed(question, seed)``. ``outputs`` apply to every static
    question, except ``reference_cost``, which only a computed placement keeps.
    NetGraph answers in its ordinary mode: each answer keeps the readings
    asked, engine diagnostics such as ``forwarding`` included, and nothing
    else.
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
    names: Iterable[str],
    results: Results | Sequence[Results] | None,
    workers: int | None,
    outputs: Outputs | None,
    time_outputs: TimeOutputs | None,
    publish: bool,
) -> RunRecord:
    """Answer selected questions; ``publish`` asks NetGraph for publication evidence.

    A published job needs the evidence NetLab-Model projects its answers
    document from. There a question that cannot publish a requested reading
    (such as ``loads`` for a scale search, whose best placement publishes
    ``edge_flows``) is refused at that output, rule ``unpublishable-output``,
    and the others are answered.
    """
    from netlab_model import (
        MissingInput,
        Place,
        Refusal,
        Refused,
        Results,
        ask,
        attach,
        question_order,
    )
    from ngraph import InputError, Outputs
    from ngraph.frontend import run as run_static

    start = perf_counter()
    selected = (names,) if isinstance(names, str) else tuple(names)
    recorded = (
        results if results is None or isinstance(results, Results) else tuple(results)
    )
    readings = Outputs() if outputs is None else outputs
    answers: dict[str, Answer[Study | TimeStudy]] = {}
    questions: list[QuestionRecord] = []
    run_time = None
    try:
        ordered = question_order(model, selected)
        kinds = model.questions.column("type")
        selected_types = tuple(
            (int(row), kinds.value_at(int(row)))
            for row in model.questions.rows(ordered)
        )
        first_time = next(
            (row for row, kind in selected_types if kind == "loss_over_time"), None
        )
        if first_time is not None:
            try:
                from netlab_sim.frontend import run as run_time
            except ModuleNotFoundError as error:
                if error.name != "netlab_sim":
                    raise
                name = model.questions.addresses[first_time]
                raise Refused(
                    (
                        Refusal(
                            "missing-sim",
                            f"Question {name!r} requires NetLab-Sim. Run `pip install 'netlab[sim]'`",
                            places=(model.place(int(kinds.place[first_time])),),
                            elements=(name,),
                        ),
                    )
                ) from error
        elif time_outputs is not None:
            raise Refused(
                (
                    Refusal(
                        "unused-time-outputs",
                        "time_outputs requires a selected time question",
                    ),
                )
            )
    except Refused as exc:
        return RunRecord(
            model,
            selected,
            recorded,
            workers,
            readings,
            (),
            perf_counter() - start,
            exc.refusals,
            time_outputs=time_outputs,
        )
    gate = (
        None
        if run_time is None
        else _make_gate(model, answers=answers, results=recorded, workers=workers)
    )
    for name in ordered:
        question_start = perf_counter()
        answer = None
        failure_seeds: tuple[int | None, ...] = ()
        refusals: tuple[Refusal, ...] = ()
        missing_inputs: tuple[str, ...] = ()
        status: Literal["answered", "refused", "not_answered"]
        try:
            request = ask(model, name, answers=answers, results=recorded)
            failure_seeds = tuple(study.seed for study in request.studies)
            if request.solver == "netlab-sim":
                assert run_time is not None
                try:
                    timed = run_time(request, outputs=time_outputs, gate=gate)
                except (Refused, MissingInput):
                    raise
                except ValueError as error:
                    raise Refused(
                        (Refusal("invalid-time-run", str(error), elements=(name,)),)
                    ) from error
                answer = attach(model, request, timed)
            else:
                # The least healthy path cost belongs to a computed placement.
                kept = (
                    readings
                    if request.type == "placement" and not request.replays
                    else replace(readings, reference_cost=False)
                )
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
                answer = attach(model, request, static)
        except Refused as exc:
            status, refusals = "refused", exc.refusals
        except MissingInput as exc:
            status, missing_inputs = "not_answered", exc.names
        else:
            status = "answered"
            answers[name] = answer
        questions.append(
            QuestionRecord(
                name,
                status,
                perf_counter() - question_start,
                answer=answer,
                refusals=refusals,
                missing_inputs=missing_inputs,
                failure_seeds=failure_seeds,
            )
        )
    return RunRecord(
        model,
        selected,
        recorded,
        workers,
        readings,
        tuple(questions),
        perf_counter() - start,
        requested_questions=ordered,
        time_outputs=time_outputs,
    )
