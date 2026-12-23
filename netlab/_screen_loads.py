"""Measure directional loads for selected static cases and check their replay."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import replace
from fractions import Fraction
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from netlab_model import Request

    from ._screen_data import Object
    from .results import Run

_AMOUNTS = (
    "offered_units",
    "delivered_units",
    "lost_capacity_units",
    "lost_path_units",
    "excused_units",
)
_TOTALS = (
    "reference_request_units",
    "delivered_units",
    "unadmitted_units",
    "source_drop_units",
    "edge_drop_units",
    "reference_shortfall_units",
)
_LEAF = (
    "requested_units",
    "offered_units",
    "admitted_units",
    "delivered_units",
    "unadmitted_units",
    "source_drop_units",
    "edge_drop_units",
    "termination",
)


def _weight(case: Object) -> Fraction:
    return Fraction(case.get("occurrences", case.get("chance", 0)))


def _loss(case: Object) -> int:
    return sum(row["offered_units"] - row["delivered_units"] for row in case["demands"])


def _selection(kind: str, cases: list[Object], all_cases: bool) -> list[int]:
    reference = cases[0]
    if kind == "placement":
        measured = [case for case in cases if "demands" in case]
        if all_cases:
            return [case["index"] for case in measured]
        candidates = [case for case in measured if case is reference or _weight(case)]
        worst = max(map(_loss, candidates), default=0)
        return [
            case["index"]
            for case in candidates
            if case is reference or worst > 0 and _loss(case) == worst
        ]
    if kind == "max_scale":
        feasible = [case for case in cases if case.get("scale") is not None]
        if all_cases:
            return [case["index"] for case in feasible]
        if reference.get("scale") is None:
            return []
        eligible = [case for case in cases[1:] if _weight(case) and "scale" in case]
        if any(case["scale"] is None for case in eligible):
            return [0]
        worst = min(
            (Fraction(case["scale"]) for case in eligible),
            default=Fraction(reference["scale"]),
        )
        if worst >= Fraction(reference["scale"]):
            return [0]
        return [
            0,
            *(case["index"] for case in eligible if Fraction(case["scale"]) == worst),
        ]
    return []


def _one_case(request: Request, study_index: int, index: int) -> Request:
    from netlab_model._consequences import pack_cases
    from netlab_model._table_studies import case_rows

    study = request.studies[study_index]
    cases = study.cases
    # Keep the reference at offset zero because the placement pipeline uses it
    # for its healthy state and installed forwarding.
    indices = (0,) if index == 0 else (0, index)

    def chosen(values):
        return tuple(values[i] for i in indices) if values else values

    selected = pack_cases(
        [case_rows(cases, i) for i in indices],
        chosen(cases.causes),
        chances=chosen(cases.chances),
        occurrences=chosen(cases.occurrences),
        traces=chosen(cases.traces),
        cause_rows=chosen(cases.cause_rows),
        trace_rows=chosen(cases.trace_rows),
        cause_weights=chosen(cases.cause_weights),
    )
    replays = (chosen(request.replays[study_index]),) if request.replays else ()
    return replace(request, studies=(replace(study, cases=selected),), replays=replays)


def _amounts(row: Object, fields: Sequence[str], q: Fraction) -> tuple:
    return tuple(
        row[key] * q if key.endswith("_units") and row[key] is not None else row[key]
        for key in fields
    )


def _agreement(
    old: Object, new: Object, old_q: Fraction, new_q: Fraction, scale: bool
) -> bool:
    if any(old[key] != new[key] for key in ("down", "drop", "circuits", "causes")):
        return False

    def leaves(case, q):
        return [
            (
                row["demand"],
                row["expansion"],
                row["sources"],
                row["destinations"],
                _amounts(row["result"], _LEAF, q),
            )
            for row in case["rows"]
        ]

    if "rows" not in new or leaves(old, old_q) != leaves(new, new_q):
        return False
    if scale:
        return _amounts(old["totals"], _TOTALS, old_q) == _amounts(
            new["totals"], _TOTALS, new_q
        )
    return {
        row["demand"]: _amounts(row, _AMOUNTS, old_q) for row in old["demands"]
    } == {row["demand"]: _amounts(row, _AMOUNTS, new_q) for row in new["demands"]}


def _collect(
    request: Request, answer: Object, study_index: int, index: int
) -> list[Object]:
    from netlab_model import attach
    from netlab_model._answers import _encode, _Projector
    from ngraph import Outputs
    from ngraph.frontend import run

    selected = _one_case(request, study_index, index)
    case = answer["result"]["studies"][study_index]["cases"][index]
    search = request.type == "max_scale"
    if search:
        if case.get("scale") is None:
            raise ValueError("The case has no feasible scale")
        selected = replace(selected, type="placement", scale=Fraction(case["scale"]))
    if selected.replays or "failed" in case:
        raise ValueError("The selected case has no computed placement to replay")
    result = run(selected, workers=1, outputs=Outputs(loads=True), evidence=True)
    modeled = attach(request.model, selected, result)
    # This view of a subset is used only for comparison and loads. It is not
    # itself the published answer to the original study.
    encoded = _encode(_Projector(request.model).answer(selected, modeled, ()))
    recomputed = encoded["result"]["studies"][0]["cases"][-1]
    if encoded["rate_unit"] != answer["rate_unit"] or not _agreement(
        case, recomputed, Fraction(answer["q"]), Fraction(encoded["q"]), search
    ):
        raise ValueError("Replay disagrees with the recorded placement")
    return [
        dict(scope=row["scope"], loads=row["loads"]) for row in recomputed["scopes"]
    ]


def keep_selected_loads(
    request: Request, answer: Object, *, all_cases: bool = False
) -> None:
    from netlab_model import Refused
    from ngraph import InputError

    kind = answer["result"]["kind"]
    if kind not in {"placement", "max_scale"}:
        return
    for study_index, study in enumerate(answer["result"]["studies"]):
        cases = study["cases"]
        if all_cases and kind == "max_scale":
            for case in cases:
                if case.get("scale") is None:
                    case["selected_loads"] = {
                        "unavailable": case.get("failed", {}).get(
                            "message",
                            "The search found no feasible scale for this case",
                        )
                    }
        for index in _selection(kind, cases, all_cases):
            case = cases[index]
            if any("loads" in scope for scope in case.get("scopes", ())):
                continue
            try:
                case["selected_loads"] = _collect(request, answer, study_index, index)
            except (Refused, InputError, ValueError) as error:
                case["selected_loads"] = {"unavailable": str(error)}


def load_readings(case: Object) -> Iterator[Object]:
    """Iterate existing scoped load readings in their recorded traffic unit."""
    scopes = case.get("selected_loads", case.get("scopes", ()))
    if isinstance(scopes, dict):
        return
    for scope in scopes:
        for link, values in scope.get("loads", {}).items():
            if isinstance(values, dict):
                values = [
                    {"from": sender, "to": None, "value": amount}
                    for sender, amount in values.items()
                ]
            for value in values:
                yield {
                    "scope": scope["scope"],
                    "link": link,
                    "from": value["from"],
                    "to": value["to"],
                    "load": value["value"],
                }


def _request(record: Run, name: str) -> Request:
    from netlab_model import Answer, MissingInput, ask

    model = record.model
    if model is None:
        raise ValueError("Record has no checked effective model")
    answers = {}

    def prepare(question):
        while True:
            try:
                return ask(model, question, answers=answers, results=record.results)
            except MissingInput as error:
                for needed in error.names:
                    prior = record.get(needed)
                    if (
                        prior is None
                        or prior._inner is None
                        or prior.type != "max_scale"
                        or needed in answers
                    ):
                        raise ValueError(
                            "The recorded scale dependency is unavailable"
                        ) from error
                    published = prior._inner
                    scale = published["result"]["scale"]
                    if scale is None:
                        raise ValueError(
                            "The recorded scale dependency has no feasible scale"
                        ) from error
                    request = prepare(needed)
                    provenance = record._record["provenance"]["model"]
                    answers[needed] = Answer(
                        needed,
                        published["rate_unit"],
                        Fraction(published["q"]),
                        (),
                        None,
                        (),
                        scalar=Fraction(scale),
                        request=request,
                        view_digest=provenance["view_digest"],
                        document_digest=provenance["sha256"],
                    )

    return prepare(name)


def case_loads(
    record: Run, answer: Object, study_index: int, index: int, *, replay: bool = True
) -> Object:
    """Get exact direction loads at the stored placement or report the replay refusal."""
    from netlab_model import Refused
    from ngraph import InputError

    case = answer["result"]["studies"][study_index]["cases"][index]
    recorded = case.get("selected_loads")
    if isinstance(recorded, dict):
        return {"source": "unavailable", "reason": recorded["unavailable"]}
    unit = answer["rate_unit"]
    if recorded is not None or any("loads" in row for row in case.get("scopes", ())):
        return {
            "source": "recorded",
            "unit": unit,
            "scopes": recorded
            if recorded is not None
            else [
                {"scope": row["scope"], "loads": row["loads"]}
                for row in case["scopes"]
                if "loads" in row
            ],
        }
    if answer["result"]["kind"] not in {"placement", "max_scale"}:
        return {"source": "unavailable", "reason": "case-has-no-placement"}
    if not replay:
        return {
            "source": "unavailable",
            "reason": "loads-unpublished",
            "message": "Link loads can be recomputed for this case.",
        }
    try:
        scopes = _collect(
            _request(record, answer["question"]), answer, study_index, index
        )
    except (Refused, InputError, ValueError) as error:
        return {"source": "unavailable", "reason": str(error)}
    return {"source": "recomputed", "unit": unit, "scopes": scopes}
