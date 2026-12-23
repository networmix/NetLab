"""Proof of a portable case selection and its recorded time comparison."""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter
from fractions import Fraction
from itertools import groupby, islice
from re import fullmatch
from typing import TYPE_CHECKING, NamedTuple, cast

from .results import TimeRun, _facts
from .run_record import _same_typed
from .views import (
    _PAGE_BYTES,
    _case_ref,
    _encoded_size,
    _exact,
    _fields,
    _rational_text,
    json_value,
)

if TYPE_CHECKING:
    from netlab_model import Model, TimeRequest

    from .results import Case, Outcome, Quantity, Run, TimeDelivery
    from .views import RunExplorer

_CONTEXT = "row content_sha256 case_question case"
_PERIOD_LIMIT = 16_384
_SEARCH_LIMIT = 256
_INSTANT_LIMIT = 128
_INSTANT_LENGTH = f"An instant and its reduced fraction must each fit in {_INSTANT_LIMIT} characters including the unit."
_RATES = ("offered", "delivered", "excused")
_COMPUTED = {"complete", "no_route", "exhausted", "no_active_weight"}
_REASONS = {
    "no_time": "This publication has no time question.",
    "no_observation": "No comparable recorded observation matches the selection.",
    "candidate_budget": "Too many observations. Choose an instant or flow, or open Timeline.",
    "instant_budget": f"A recorded observation needs an instant longer than {_INSTANT_LIMIT} characters in reduced fractional form including the unit. Specify an instant or open Timeline.",
    "unsupported_case": "Comparison needs a complete deterministic down placement without maintenance or a prior table.",
    "unsupported_conditions": "The time run has unsupported failures, maintenance or forwarding.",
    "unproved_schedule": "The recorded causes or state differ from the fixed outage schedule.",
    "different_conditions": "Effective time settings, units or selected demands differ.",
    "different_flows": "Comparison needs the same selected demands with one expansion each.",
    "different_offers": "Offers or excused rates differ in the matching regime.",
    "incomplete_run": "The time run does not cover its complete horizon.",
    "delivery_not_requested": "Delivery was not recorded for this time run.",
    "incomplete_delivery": "Delivery does not continuously cover every selected flow.",
    "unproved_loss": "Delivery and the recorded loss disagree.",
}


class _Rejected(ValueError):
    def __init__(self, field: str, reason: str) -> None:
        self.field = field
        super().__init__(reason)


class _Unavailable(ValueError):
    def __init__(self, code: str, reason: str | None = None) -> None:
        self.code = code
        super().__init__(reason or _REASONS[code])


def _check(condition: bool, code: str) -> None:
    if not condition:
        raise _Unavailable(code)


def _budget(count: int, limit: int, subject: str) -> None:
    if count > limit:
        raise _Unavailable(
            "search_budget",
            f"The search exceeds the limit of {limit} {subject}. Narrow the selection or open Timeline.",
        )


def _object(value: object, field: str, required: str, optional: str = "") -> dict:
    if not isinstance(value, dict):
        raise _Rejected(field or "selection", "Expected an object.")
    names = set(required.split())
    prefix = f"{field}." if field else ""
    if missing := names - value.keys():
        raise _Rejected(prefix + min(missing), "Field is required.")
    for name in value:
        if name not in names and name not in optional.split():
            raise _Rejected(prefix + str(name), "Unknown field.")
    return value


def _index(value: object, field: str) -> int:
    if type(value) is not int or not 0 <= value < 2**53:
        raise _Rejected(field, "Expected an exactly representable nonnegative integer.")
    return value


def _instant_text(amount: Fraction, unit: str) -> str | None:
    # A recorded boundary can contain more digits than the input parser permits.
    if max(amount.numerator, amount.denominator) >= 10**_INSTANT_LIMIT:
        return None
    text = f"{_rational_text(amount)} {unit}"
    return text if len(text) <= _INSTANT_LIMIT else None


def _instant(value: object, field: str, unit: str | None, *, decimal: bool) -> Fraction:
    number = r"[0-9]+(?:/[0-9]+|\.[0-9]+)?" if decimal else r"[0-9]+/[0-9]+"
    if isinstance(value, str):
        if len(value) > _INSTANT_LIMIT:
            raise _Rejected(field, _INSTANT_LENGTH)
        match = fullmatch(rf"({number}) (s|ms)", value)
        if match and match[2] == unit:
            try:
                amount = Fraction(match[1])
            except ZeroDivisionError:
                pass
            else:
                if _instant_text(amount, match[2]) is None:
                    raise _Rejected(field, _INSTANT_LENGTH)
                return amount
    raise _Rejected(field, f"Expected an exact nonnegative instant in {unit}.")


def _leaf(leaves: tuple, flow: dict):
    for leaf in leaves:
        if (leaf.demand, leaf.expansion) == (flow["demand"], flow["expansion"]):
            return leaf
    raise _Rejected("flow.expansion", "Expansion is absent from the checked case.")


def _static_rates(readings: dict, demand: str) -> dict:
    return {name: json_value(rates[demand]) for name, rates in readings.items()}


def _flow_reading(readings: dict, leaves: tuple, flow: dict) -> dict:
    demand = flow["demand"]
    result = {"demand": demand, **_static_rates(readings, demand)}
    if "expansion" in flow:
        leaf = _leaf(leaves, flow)
        detail = _fields(leaf, "expansion", "sources", "destinations", "delivered")
        result["leaf"] = (
            detail
            if _encoded_size(detail, 4096) is not None
            else {
                **_fields(leaf, "expansion", "delivered"),
                "endpoints_omitted": True,
                "source_count": len(leaf.sources),
                "destination_count": len(leaf.destinations),
            }
        )
    return result


def _selection(explorer: RunExplorer, run: Run, value: object, find: bool) -> tuple:
    time_field = "time_run" if find else "time"
    required = _CONTEXT if find else _CONTEXT + " object view"
    optional = f"flow time_question {time_field}" + (" instant" if find else "")
    request = _object(value, "", required, optional)
    for field in ("row", "content_sha256"):
        if not isinstance(request[field], str) or request[field] != getattr(run, field):
            raise _Rejected(
                field, "Expected the exact identity of the checked publication."
            )
    questions = tuple(run)
    question = request["case_question"]
    if not isinstance(question, str) or not question or question not in questions:
        raise _Rejected("case_question", "Expected an exact checked question name.")
    cases = run[question].cases
    identity = _object(request["case"], "case", "study state index offset")
    offset = _index(identity["offset"], "case.offset")
    if offset >= len(cases):
        raise _Rejected("case.offset", "Offset is absent from the checked question.")
    case = cases[offset]
    _index(identity["index"], "case.index")
    canonical = _case_ref(case, offset)
    for field in ("study", "state", "index"):
        if not _same_typed(identity[field], canonical[field]):
            raise _Rejected(
                f"case.{field}", "Value differs from the case at this offset."
            )
    selection = {name: request[name] for name in _CONTEXT.split()}
    selection["case"] = {name: canonical[name] for name in identity}
    if not find:
        view = _object(request["view"], "view", "layer projection")
        if view["layer"] not in ("logical", "physical"):
            raise _Rejected("view.layer", "Unknown layer.")
        if view["projection"] not in ("plan", "isometric"):
            raise _Rejected("view.projection", "Unknown projection.")
        if isinstance(request["object"], dict) and set(request["object"]) == {
            "holder",
            "family",
            "site",
        }:
            # A group key filters object rows; it never names an object.
            raise ValueError("A group key is not an object and cannot be a focus")
        obj = _object(request["object"], "object", "kind id")
        graph, _ = explorer._topology(case)
        try:
            graph.focus(obj)
        except ValueError as error:
            raise _Rejected("object", str(error)) from None
        selection.update(object=json_value(obj), view=dict(view))

    has_time = time_field in request
    if has_time != ("time_question" in request):
        missing = "time_question" if has_time else time_field
        raise _Rejected(missing, "Both time coordinates are required.")
    time_question = coordinates = instant = None
    if has_time:
        time_question = request["time_question"]
        if (
            not isinstance(time_question, str)
            or not time_question
            or time_question not in questions
            or run[time_question].type != "loss_over_time"
        ):
            raise _Rejected("time_question", "Expected an exact checked time question.")
        fields = "study_index run_index" + ("" if find else " instant")
        time = _object(request[time_field], time_field, fields)
        coordinates = tuple(
            _index(time[key], f"{time_field}.{key}")
            for key in ("study_index", "run_index")
        )
        if not find:
            instant = _instant(
                time["instant"], "time.instant", case.time_unit, decimal=False
            )
    if find and "instant" in request:
        instant = _instant(request["instant"], "instant", case.time_unit, decimal=True)
    if "flow" in request or has_time and not find:
        fields = "demand expansion" if has_time and not find else "demand"
        flow = _object(request.get("flow"), "flow", fields, "expansion")
        demand = flow["demand"]
        if not isinstance(demand, str) or not demand:
            raise _Rejected("flow.demand", "Expected an exact checked demand name.")
        if "expansion" in flow:
            _index(flow["expansion"], "flow.expansion")
        selection["flow"] = dict(flow)
    return case, selection, time_question, coordinates, instant


def _settings(model: Model, question: str, *fields: str) -> dict:
    from netlab_model import State

    table = model.questions
    row = table.addresses.index(question)
    return {
        field: column.value_at(row)
        for field in fields
        if (column := table.get_column(field)) is not None
        and column.state[row] == State.STATED
    }


def _cause_key(cause: dict) -> tuple:
    return cause["failure"], cause["effect"], tuple(sorted(cause["element"].items()))


class _Regime(NamedTuple):
    start: Fraction
    end: Fraction
    matches: bool
    healthy: bool


def _regimes(
    model: Model,
    timed: TimeRun,
    time: TimeRequest,
    causes: Counter,
    expected_down: dict,
) -> list[_Regime]:
    """Verify all scheduled occurrences, then use the end state of each event instant."""
    horizon = timed.horizon.amount
    expected: Counter = Counter()
    initial = set()
    kinds = {"nodes": "node", "links": "link", "physical": "physical"}
    tables = model.tables()
    for fault in time.outages:
        start, end = Fraction(fault.start), Fraction(fault.end)
        for effect, (failure, kind, row) in fault.causes:
            if effect != "down" or kind not in kinds or type(row) is not int:
                raise _Unavailable("unsupported_conditions")
            name = tables[kind].addresses[row]
            element: dict[str, str | tuple] = {kinds[kind]: name}
            if kind == "links" and len(model.links.rows((name,))) > 1:
                element["ends"] = tuple(
                    model.links.column(field).value_at(row)
                    for field in ("end_a", "end_b")
                )
            key = failure, effect, tuple(sorted(element.items()))
            if start == 0:
                initial.add(key)
            if start < horizon:
                expected[key, start, end, "outage_start"] += 1
            if end < horizon:
                expected[key, start, end, "outage_end"] += 1

    source = timed._row["case"]
    _check(set(map(_cause_key, timed.causes)) == initial, "unproved_schedule")
    _check(
        not source["circuits"] and not any(source["drop"].values()),
        "unsupported_conditions",
    )
    active: Counter = Counter()
    unequal = len(causes)
    down = initial_down = _facts(source["down"])
    _check(bool(initial) or not any(down.values()), "unproved_schedule")
    regimes = []
    left = Fraction(0)
    for at, batch in groupby(
        timed.events, key=lambda event: cast("Quantity", event["instant"]).amount
    ):
        deltas: Counter = Counter()
        previous_down = down
        for event in batch:
            kind = event["kind"]
            _check(kind in ("outage_start", "outage_end"), "unsupported_conditions")
            cause = event["cause"]
            key = _cause_key(cause["cause"])
            start, end = (quantity.amount for quantity in cause["interval"])
            occurrence = (key, start, end, kind)
            beginning = kind == "outage_start"
            _check(
                expected[occurrence] > 0
                and at == (start if beginning else end)
                and event["element"] == cause["cause"]["element"],
                "unproved_schedule",
            )
            expected[occurrence] -= 1
            deltas[key] += 1 if beginning else -1
            change = event.get("change", {})
            _check(change.keys() <= {"down"}, "unsupported_conditions")
            down = change.get("down", down)
        _check(at != 0 or down == initial_down, "unproved_schedule")
        if any(deltas.values()) or down != previous_down:
            if left < at:
                regimes.append(
                    _Regime(
                        left,
                        at,
                        unequal == 0 and previous_down == expected_down,
                        not active and not any(previous_down.values()),
                    )
                )
            left = at
        for key, delta in deltas.items():
            before = active[key] != causes[key]
            active[key] += delta
            unequal += int(active[key] != causes[key]) - int(before)
            if not active[key]:
                del active[key]
    _check(not any(expected.values()), "unproved_schedule")
    if left < horizon:
        regimes.append(
            _Regime(
                left,
                horizon,
                unequal == 0 and down == expected_down,
                not active and not any(down.values()),
            )
        )
    return regimes


class _Sample(NamedTuple):
    start: Fraction
    end: Fraction
    row: TimeDelivery
    loss: Fraction


def _observations(timed: TimeRun, offered: dict, excused: dict) -> tuple:
    streams: dict[tuple[str, int], list[_Sample]] = {}
    mismatches = []
    volume = Fraction(0)
    total = timed.lost
    delivery = timed.delivery
    assert delivery is not None
    for row in delivery:
        _check(row.demand in offered and row.expansion == 0, "different_flows")
        start, end = (at.amount for at in row.interval)
        loss = sum((amount.amount for amount in row.loss.values()), Fraction(0))
        _check(loss == row.offered.amount - row.delivered.amount, "unproved_loss")
        streams.setdefault((row.demand, row.expansion), []).append(
            _Sample(start, end, row, loss)
        )
        if (row.offered, row.excused) != (offered[row.demand], excused[row.demand]):
            mismatches.append((start, end))
        volume += (end - start) * loss
    _check(streams.keys() == {(name, 0) for name in offered}, "different_flows")
    horizon = timed.horizon.amount
    for stream in streams.values():
        stream.sort(key=lambda item: item.start)
        last = Fraction(0)
        for start, end, _, _ in stream:
            _check(start == last and start < end, "incomplete_delivery")
            last = end
        _check(last == horizon, "incomplete_delivery")
    _check(total is not None and volume == total.amount, "unproved_loss")
    return streams, sorted(mismatches), total


def _interval(start: Fraction, end: Fraction, unit: str) -> list:
    return [_exact(start, unit), _exact(end, unit)]


def _level(row: TimeDelivery) -> tuple:
    return row.offered, row.delivered, row.excused


def _comparison(
    readings: dict,
    timed: TimeRun,
    streams: dict,
    total: Quantity,
    stream: list[_Sample],
    index: int,
    regime: tuple,
    tail_end: Fraction,
) -> dict:
    left, right = regime
    unit = timed.time_unit
    sample = stream[index].row
    first = last = index
    while (
        first > 0
        and stream[first].start > left
        and _level(stream[first - 1].row) == _level(sample)
    ):
        first -= 1
    while (
        last + 1 < len(stream)
        and stream[last].end < right
        and _level(stream[last + 1].row) == _level(sample)
    ):
        last += 1
    end = min(right, stream[last].end)
    recovery = None
    for following in range(last + 1, len(stream)):
        next_sample = stream[following]
        if next_sample.start >= tail_end:
            break
        row = next_sample.row
        if _level(row) == _level(sample):
            continue
        same_offer = row.offered == sample.offered and row.excused == sample.excused
        if (
            same_offer
            and sample.delivered.amount < row.delivered.amount == row.offered.amount
        ):
            recovery = _fields(row, "interval", *_RATES)
        break

    def loss(streams, start, end):
        value = sum(
            (
                max(0, min(stop, end) - max(begin, start)) * rate
                for items in streams
                for begin, stop, _, rate in items
            ),
            Fraction(0),
        )
        return {
            "interval": _interval(start, end, unit),
            "amount": _exact(value, total.unit),
        }

    delta = sample.delivered.amount - readings["delivered"][sample.demand].amount
    return {
        "static": _static_rates(readings, sample.demand),
        "observed": _fields(sample, *_RATES),
        "delivered_delta": _exact(delta, sample.delivered.unit),
        "level": _interval(max(left, stream[first].start), end, unit),
        "recovery": recovery,
        "loss": {
            "window": {
                "interval": json_value(timed.covered),
                "amount": json_value(total),
            },
            "regime": loss(streams.values(), left, right),
            "after": loss(streams.values(), right, tail_end)
            if right < tail_end
            else None,
            "flow_window": loss((stream,), Fraction(0), timed.horizon.amount),
        },
    }


def _time_rows(outcome: Outcome) -> list:
    # Inspect sizes on the checked document before materializing typed observations.
    return (outcome._inner or {}).get("result", {}).get("studies", [])


def _runs(run: Run, question: str | None, coordinates: tuple | None, field: str):
    if question is not None and coordinates is not None:
        outcome = run[question]
        studies = _time_rows(outcome)
        study, index = coordinates
        if study >= len(studies):
            raise _Rejected(
                f"{field}.study_index", "Study is absent from the time question."
            )
        rows = studies[study]["runs"]
        if index >= len(rows):
            raise _Rejected(f"{field}.run_index", "Run is absent from the time study.")
        return [(outcome, [(study, index, rows[index])])]
    timed = (run[name] for name in run if run[name].type == "loss_over_time")
    outcomes = list(islice(timed, _SEARCH_LIMIT + 1))
    _check(bool(outcomes), "no_time")
    _budget(len(outcomes), _SEARCH_LIMIT, "time questions")
    row_count = 0
    selected = []
    for outcome in outcomes:
        rows = []
        for study_index, study in enumerate(_time_rows(outcome)):
            row_count += len(study["runs"])
            _budget(row_count, _SEARCH_LIMIT, "time runs")
            rows.extend(
                (study_index, index, raw) for index, raw in enumerate(study["runs"])
            )
        selected.append((outcome, rows))
    return selected


def _matches(regimes, streams, mismatches, instant, flow):
    """Only slice compatible regimes and keep separate recorded sample intervals."""
    selected = streams.values() if flow is None else (streams[(flow["demand"], 0)],)
    bad = 0
    for position, (left, right, matches, _) in enumerate(regimes):
        if not matches or instant is not None and not left <= instant < right:
            continue
        while bad < len(mismatches) and mismatches[bad][1] <= left:
            bad += 1
        if bad < len(mismatches) and mismatches[bad][0] < right:
            continue
        following = regimes[position + 1] if position + 1 < len(regimes) else None
        tail_end = (
            following.end if following is not None and following.healthy else right
        )
        for stream in selected:
            at = left if instant is None else instant
            index = bisect_right(stream, at, key=lambda item: item.start) - 1
            while index < len(stream) and stream[index].start < right:
                yield stream, index, (left, right), tail_end
                if instant is not None:
                    break
                index += 1


def _search(
    run: Run,
    case: Case,
    selection: dict,
    readings: dict,
    leaves: tuple,
    question,
    coordinates,
    instant,
) -> dict:
    from netlab_model import Refused, ask

    field = "time" if "object" in selection else "time_run"
    runs = _runs(run, question, coordinates, field)
    settings = _settings(
        case.model, case.question, "forwarding", "maintenance", "scale"
    )
    scale = settings.pop("scale", 1)
    causes = case.causes
    if (
        case.kind != "placement"
        or case.failure
        or settings
        or case.state
        or case.circuits
        or any(case.drop.values())
        or any(any(item.values()) for item in case.drained.values())
        or case.weight_kind != "chance"
        or case.weight != 1
        or not causes
        or any(cause["effect"] != "down" for cause in causes)
        or any(
            row["result"]["termination"] not in _COMPUTED for row in case._case["rows"]
        )
    ):
        raise _Unavailable("unsupported_case")
    offered, delivered, excused = (readings[name] for name in _RATES)
    pairs = {
        (leaf.demand, leaf.expansion): (leaf.sources, leaf.destinations)
        for leaf in leaves
    }
    model = case.model
    expected_causes = Counter(map(_cause_key, causes))
    expected_down = case.down
    question_row = model.questions.addresses.index(case.question)
    declared = model.questions.relation("demands").targets_at(question_row)
    _check(
        bool(offered)
        and {model.demands.addresses[int(row)] for row in declared} == offered.keys()
        and len(leaves) == len(offered)
        and pairs.keys() == {(name, 0) for name in offered}
        and all(leaf.delivered == delivered[leaf.demand] for leaf in leaves),
        "different_flows",
    )
    event_count = delivery_count = 0
    candidates: list[dict] = []
    comparison: dict = {}
    failure = "no_observation"
    for outcome, rows in runs:
        settings = _settings(
            case.model,
            outcome.name,
            "failures",
            "forwarding",
            "maintenance",
            "iterations",
        )
        if settings:
            failure = "unsupported_conditions"
            continue
        request = None
        for study_index, run_index, raw in rows:
            timed = TimeRun(raw)
            horizon = timed.horizon.amount
            if instant is not None and instant >= horizon:
                continue
            try:
                _check(timed.complete, "incomplete_run")
                _check("delivery" in raw, "delivery_not_requested")
                if coordinates is not None:
                    _budget(len(raw["delivery"]), _PERIOD_LIMIT, "delivery intervals")
                _check(
                    timed.task is None
                    and timed.occurrence is None
                    and not timed.control,
                    "unsupported_conditions",
                )
                _check(
                    (timed.rate_unit, timed.time_unit)
                    == (case.rate_unit, case.time_unit),
                    "different_conditions",
                )
                event_count += len(raw["events"])
                _budget(event_count, _PERIOD_LIMIT, "time events")
                if request is None:
                    candidate_request = ask(case.model, outcome.name)
                    time = cast("TimeRequest", candidate_request.time)
                    _check(
                        not time.processes and not time.maintenance,
                        "unsupported_conditions",
                    )
                    demands = tuple(
                        model.demands.addresses[int(row)]
                        for row in candidate_request.demands.rows
                    )
                    _check(
                        isinstance(scale, (int, float, Fraction))
                        and Fraction(str(scale)) == candidate_request.scale
                        and set(demands) == offered.keys(),
                        "different_conditions",
                    )
                    nodes = model.nodes.addresses
                    time_pairs = {
                        (demands[leaf.demand], leaf.expansion): (
                            tuple(nodes[node] for node in leaf.source),
                            tuple(nodes[node] for node in leaf.destination),
                        )
                        for leaf in candidate_request.leaves
                    }
                    _check(time_pairs == pairs, "different_flows")
                    request = candidate_request
                time = cast("TimeRequest", request.time)
                _check(
                    study_index < len(request.studies)
                    and run_index < len(request.studies[study_index].time_runs)
                    and timed.study == request.studies[study_index].name
                    and timed.index
                    == request.studies[study_index].time_runs[run_index].case
                    and timed.weight_kind == "chance"
                    and timed.weight == 1,
                    "unproved_schedule",
                )
                _check(
                    time.unit == timed.time_unit and time.horizon == horizon,
                    "different_conditions",
                )
                regimes = _regimes(model, timed, time, expected_causes, expected_down)
                if not any(
                    match and (instant is None or start <= instant < end)
                    for start, end, match, _ in regimes
                ):
                    continue
                delivery_count += len(raw["delivery"])
                _budget(delivery_count, _PERIOD_LIMIT, "delivery intervals")
                streams, mismatches, total = _observations(timed, offered, excused)
            except Refused:
                failure = "unsupported_conditions"
                continue
            except _Unavailable as error:
                failure = error.code
                if failure == "search_budget":
                    raise
                continue
            unit = timed.time_unit
            for stream, index, regime, tail in _matches(
                regimes, streams, mismatches, instant, selection.get("flow")
            ):
                sample = stream[index]
                at = max(regime[0], sample.start) if instant is None else instant
                stamp = _instant_text(at, unit)
                if stamp is None:
                    raise _Unavailable("instant_budget")
                candidate = {
                    "flow": {
                        "demand": sample.row.demand,
                        "expansion": sample.row.expansion,
                    },
                    "time_question": outcome.name,
                    "time": {
                        "study_index": study_index,
                        "run_index": run_index,
                        "instant": stamp,
                    },
                    "regime": _interval(*regime, unit),
                    "sample": json_value(sample.row.interval),
                }
                candidates.append(candidate)
                _check(len(candidates) <= 64, "candidate_budget")
                if len(candidates) == 1:
                    comparison = _comparison(
                        readings, timed, streams, total, stream, index, regime, tail
                    )
            if mismatches:
                failure = "different_offers"
    _check(bool(candidates), failure)
    if len(candidates) > 1:
        _check(_encoded_size(candidates, _PAGE_BYTES) is not None, "candidate_budget")
        return {"status": "candidates", "candidates": candidates}
    selected = candidates[0]
    selection.update(
        {name: selected[name] for name in ("flow", "time_question", "time")}
    )
    comparison.update(regime=selected["regime"], sample=selected["sample"])
    return {"status": "accepted", "selection": selection, "comparison": comparison}


def _periods(timed: TimeRun) -> list[tuple[Fraction, Fraction, frozenset]]:
    """List the periods of a run with the causes that hold in each."""
    active = Counter(map(_cause_key, timed.causes))
    left, periods = Fraction(0), []
    for at, batch in groupby(
        timed.events, key=lambda event: cast("Quantity", event["instant"]).amount
    ):
        if left < at:
            periods.append((left, at, frozenset(active)))
        left = at
        for event in batch:
            if event["kind"] in ("outage_start", "outage_end"):
                key = _cause_key(event["cause"]["cause"])
                active[key] += 1 if event["kind"] == "outage_start" else -1
        active = +active
    if left < timed.horizon.amount:
        periods.append((left, timed.horizon.amount, frozenset(active)))
    return periods


def static_case(
    run: Run, question: str, study: int, position: int, start: Fraction, stop: Fraction
) -> tuple[str, int, tuple[Fraction, Fraction]] | None:
    """Find a static case of the record with the failure of an interval of a run in time.

    Return its question, its offset there and the period during which the run has the
    same demands, causes and down elements. None if the record has no such case.
    """
    timed = run[question].time_studies[study].runs[position]
    instants: dict[frozenset, Fraction] = {}
    for left, right, causes in _periods(timed):
        if causes and left < stop and start < right:
            instants.setdefault(causes, max(left, start))
    if not instants:
        return None
    for outcome in run.values():
        if outcome.type != "placement":
            continue
        for offset, case in enumerate(outcome.cases):
            instant = instants.get(frozenset(map(_cause_key, case.causes)))
            if instant is None or case.failure or not case.offered:
                continue
            readings = {name: getattr(case, name) for name in _RATES}
            flow = {"demand": next(iter(case.offered)), "expansion": 0}
            try:
                found = _search(
                    run,
                    case,
                    {"flow": flow},
                    readings,
                    case.leaves,
                    question,
                    (study, position),
                    instant,
                )
            except _Unavailable:
                continue
            first, last = found["comparison"]["regime"]
            return (
                outcome.name,
                offset,
                (Fraction(first["exact"]), Fraction(last["exact"])),
            )
    return None


def focus_context(
    explorer: RunExplorer, run: Run, value: object, *, find_time: bool
) -> dict:
    identity = {"content_sha256": run.content_sha256}
    try:
        if type(find_time) is not bool:
            raise _Rejected("find_time", "Expected a Boolean.")
        case, selection, question, coordinates, instant = _selection(
            explorer, run, value, find_time
        )
        compare = find_time or coordinates is not None
        flow = selection.get("flow")
        readings = {}
        if (
            (compare or flow)
            and case.kind in ("placement", "replay")
            and not case.failure
        ):
            readings = {name: getattr(case, name) for name in _RATES}
        if flow and flow["demand"] not in readings.get("offered", {}):
            raise _Rejected("flow.demand", "Demand has no reading in the checked case.")
        expansion = flow and "expansion" in flow
        leaves = case.leaves if readings and (compare or expansion) else ()
        if expansion:
            _leaf(leaves, flow)
        result = (
            _search(
                run, case, selection, readings, leaves, question, coordinates, instant
            )
            if compare
            else {"status": "accepted", "selection": selection}
        )
        if result["status"] == "accepted" and "flow" in selection:
            result["flow_reading"] = _flow_reading(readings, leaves, selection["flow"])
        return {**identity, **result}
    except _Rejected as error:
        return {
            **identity,
            "status": "rejected",
            "code": "invalid_selection",
            "field": error.field,
            "reason": str(error),
        }
    except _Unavailable as error:
        result = (
            {"status": "unavailable"}
            if find_time
            else {"status": "rejected", "field": "time"}
        )
        return {**identity, **result, "code": error.code, "reason": str(error)}
