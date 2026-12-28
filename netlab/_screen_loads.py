"""The link loads of static cases: as recorded, or from solving a case again."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from fractions import Fraction
from typing import TYPE_CHECKING, Any

from netlab_model import fraction_text, read_fraction

from .results import _load_directions, _remaining

if TYPE_CHECKING:
    from netlab_model import Answer, Request

    from ._screen_data import Object
    from .results import Case, Run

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
    return read_fraction(
        case["occurrences"] if "occurrences" in case else case["chance"]
    )


def _loss(case: Object) -> int:
    return sum(row["offered_units"] - row["delivered_units"] for row in case["demands"])


def _selection(kind: str, cases: list[Object]) -> list[int]:
    reference = cases[0]
    if kind == "placement":
        measured = [case for case in cases if "demands" in case]
        candidates = [case for case in measured if case is reference or _weight(case)]
        worst = max(map(_loss, candidates), default=0)
        return [
            case["index"]
            for case in candidates
            if case is reference or worst > 0 and _loss(case) == worst
        ]
    if kind == "max_scale":
        if reference.get("scale") is None:
            return []
        eligible = [
            case
            for case in cases[1:]
            if _weight(case)
            and "scale" in case
            and case.get("stop_reason") != "unbounded"
        ]
        if any(case["scale"] is None for case in eligible):
            return [0]
        worst = min(
            (read_fraction(case["scale"]) for case in eligible),
            default=read_fraction(reference["scale"]),
        )
        if worst >= read_fraction(reference["scale"]):
            return [0]
        return [
            0,
            *(
                case["index"]
                for case in eligible
                if read_fraction(case["scale"]) == worst
            ),
        ]
    return []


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


def _solve(
    request: Request, answer: Object, study_index: int, index: int, **outputs: bool
) -> tuple[Answer, Object]:
    """Solve a case again and check that its placement is the recorded one."""
    from netlab_model import attach, project_placement_case
    from ngraph import Outputs
    from ngraph.frontend import run

    selected = request.for_case(study_index, index)
    case = answer["result"]["studies"][study_index]["cases"][index]
    search = request.type == "max_scale"
    if search:
        selected = replace(
            selected, type="placement", scale=read_fraction(case["scale"])
        )
    if selected.replays or "failed" in case:
        raise ValueError("The selected case has no computed placement to replay")
    result = run(selected, workers=1, outputs=Outputs(**outputs), evidence=True)
    modeled = attach(request.model, selected, result)
    recomputed = project_placement_case(modeled, 0, int(index != 0))
    if modeled.rate_unit != answer["rate_unit"] or not _agreement(
        case, recomputed, read_fraction(answer["q"]), modeled.q, search
    ):
        raise ValueError("Replay disagrees with the recorded placement")
    return modeled, recomputed


def solved_again(
    run: Run, answer: Object, study_index: int, index: int, **outputs: bool
) -> tuple[Answer, Object]:
    """Solve a case of a record again with further readings."""
    return _solve(
        _request(run, answer["question"]), answer, study_index, index, **outputs
    )


def _collect(
    request: Request, answer: Object, study_index: int, index: int
) -> list[Object]:
    _, recomputed = _solve(request, answer, study_index, index, loads=True)
    return [
        dict(scope=row["scope"], loads=row["loads"]) for row in recomputed["scopes"]
    ]


def keep_selected_loads(request: Request, answer: Object) -> None:
    from netlab_model import Refused
    from ngraph import InputError

    kind = answer["result"]["kind"]
    if kind not in {"placement", "max_scale"}:
        return
    retained = False
    for study_index, study in enumerate(answer["result"]["studies"]):
        cases = study["cases"]
        selected = _selection(kind, cases)
        if kind == "max_scale":
            keep = set(selected)
            for case in cases:
                if case["index"] not in keep:
                    case.pop("scopes", None)
                elif case.get("scopes"):
                    retained = True
            continue
        for index in selected:
            case = cases[index]
            if any("loads" in scope for scope in case.get("scopes", ())):
                continue
            try:
                case["selected_loads"] = _collect(request, answer, study_index, index)
            except (Refused, InputError, ValueError) as error:
                case["selected_loads"] = {"unavailable": str(error)}
    if kind == "max_scale" and not retained:
        answer.pop("load_basis", None)


def link_load_snapshot(run: Run, ref: Mapping[str, Any] | None = None) -> Object:
    """Pack checked case loads and the capacities left by their recorded states.

    One capacity vector serves all cases with the same consequences and quantum.
    A case outside the recorded load selection has an empty load map. Only an
    explicit case reference allows replay.
    """
    from netlab_model import Refused, resolved_network

    from ._link_label import LinkLabels
    from ._screen_data import demand_address
    from ._screen_study import _key

    model = run.model
    if model is None:
        return {"cases": {}}
    network = resolved_network(model)
    pairs = _load_directions(model, network)
    directions = [
        (link, sender, other[1])
        for (_, first), (_, second) in pairs
        for (link, sender, _), other in ((first, second), (second, first))
    ]
    labels = LinkLabels(model)
    members = {
        str(index): member
        for index, (link, sender, receiver) in enumerate(directions[::2])
        if (member := labels.member(link, sender, receiver)) is not None
    }
    positions = {
        key: str(index)
        for index, key in enumerate(key for pair in pairs for _, key in pair)
    }
    states: dict[str, int] = {}
    capacities: list[list[str | None]] = []
    cases: Object = {}
    questions = run if ref is None else (ref["question"],)
    for name in questions:
        answer = run[name]._inner
        if answer is None or answer["result"]["kind"] not in {"placement", "max_scale"}:
            continue
        studies = answer["result"]["studies"]
        study_indices = range(len(studies)) if ref is None else (ref["study_index"],)
        for index in study_indices:
            study = studies[index]
            entries = study["cases"]
            numbers = range(len(entries)) if ref is None else (ref["case_index"],)
            for number in numbers:
                case = entries[number]
                held = {key: case[key] for key in ("down", "drop", "circuits")}
                held["drained"] = study["drained"]
                state = _key([answer["q"], held])
                if state not in states:
                    states[state] = len(capacities)
                    try:
                        left = _remaining(
                            model, network, held, read_fraction(answer["q"])
                        )
                    except Refused:
                        capacities.append([None] * len(directions))
                    else:
                        capacities.append(
                            [fraction_text(amount) for side in left for amount in side]
                        )
                readings = case
                if ref is not None:
                    measured = case_loads(run, answer, index, number)
                    readings = {"selected_loads": measured.get("scopes", ())}
                totals: dict[str, Fraction] = defaultdict(Fraction)
                for row in load_readings(readings):
                    key = row["link"], row["from"], row["to"]
                    totals[positions[key]] += read_fraction(row["load"])
                cases[demand_address(name, index, number)] = (
                    answer["rate_unit"],
                    states[state],
                    {
                        position: fraction_text(value)
                        for position, value in totals.items()
                    },
                )
    return {
        "cases": cases,
        "directions": directions,
        "capacities": capacities,
        "members": members,
    }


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

    from .metrics.model import _published

    model = record.model
    if model is None:
        raise ValueError("Record has no checked effective model")
    answers: dict[str, Answer] = {}

    def prepare(question: str) -> Request:
        while True:
            try:
                return ask(model, question, answers=answers, results=record.results)
            except MissingInput as error:
                for needed in error.names:
                    prior = record.get(needed)
                    if (
                        prior is None
                        or (published := prior._inner) is None
                        or prior.type != "max_scale"
                        or needed in answers
                    ):
                        raise ValueError(
                            "The recorded scale dependency is unavailable"
                        ) from error
                    scale = published["result"]["scale"]
                    if scale is None:
                        raise ValueError(
                            "The recorded scale dependency has no feasible scale"
                        ) from error
                    request = prepare(needed)
                    provenance = _published(record)["provenance"]["model"]
                    answers[needed] = Answer(
                        needed,
                        published["rate_unit"],
                        read_fraction(published["q"]),
                        (),
                        None,
                        (),
                        scalar=read_fraction(scale),
                        request=request,
                        view_digest=provenance["view_digest"],
                        document_digest=provenance["sha256"],
                    )

    return prepare(name)


def kept_loads(
    record: Run,
    answer: Object,
    study_index: int,
    index: int,
    *,
    selected: Case | None = None,
) -> Object | None:
    """Read the link loads that a record has for a case, or why there can be none.

    None if the record has none and solving the case again can give them.
    """
    case = answer["result"]["studies"][study_index]["cases"][index]
    recorded = case.get("selected_loads")
    if isinstance(recorded, dict):
        return {
            "source": "unavailable",
            "reason": recorded["unavailable"],
            "message": recorded["unavailable"],
        }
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
    kind = answer["result"]["kind"]
    if "failed" in case:
        reason = "case-has-no-result"
        message = "Link loads are not available: this case has no result."
    elif kind == "replay":
        reason = "given-forwarding-table"
        message = "Link loads are not available for a given forwarding table."
    elif kind == "max_scale" and case.get("scale") is None:
        from ._scale_stop import scale_message, scale_stop

        if selected is None:
            offset = sum(
                len(study["cases"])
                for study in answer["result"]["studies"][:study_index]
            )
            selected = record[answer["question"]].cases[offset + index]
        reason = scale_stop(selected)
        message = scale_message(reason)
    elif kind not in {"placement", "max_scale"}:
        reason = "case-has-no-placement"
        message = (
            "Link loads are unavailable because this case has no computed placement."
        )
    else:
        return None
    return {"source": "unavailable", "reason": reason, "message": message}


def case_loads(
    record: Run, answer: Object, study_index: int, index: int, *, replay: bool = True
) -> Object:
    """Read the link loads of a case, or solve it again if the record has none.

    If that is refused or does not match the record, say so instead.
    """
    from netlab_model import Refused
    from ngraph import InputError

    kept = kept_loads(record, answer, study_index, index)
    if kept is not None:
        return kept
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
        return {"source": "unavailable", "reason": str(error), "message": str(error)}
    return {"source": "recomputed", "unit": answer["rate_unit"], "scopes": scopes}
