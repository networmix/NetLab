"""The Case screen: the facts of one case, and its map if asked."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from fractions import Fraction
from hashlib import sha256
from typing import TYPE_CHECKING, Any, NamedTuple, cast

from netlab_model import read_fraction

from ._case_time import static_case
from ._demand_columns import demand_column
from ._screen_data import (
    CaseRef,
    Object,
    Reading,
    _reading_reason,
    screen_source_fact,
    source_view,
)
from ._screen_groups import (
    FailureGroups,
    caption,
    cause_address,
    member_length,
    object_key,
    size_note,
)
from ._screen_loads import case_loads, load_readings
from ._screen_study import ScreenConflict, _key, _quantity, page_start, variant_label
from ._screen_time import (
    _period_text,
    number_text,
    phase_reader,
    time_tracks,
    timeline_facts,
)
from ._time_failures import time_causes
from ._view_moment import steps
from ._view_summary import _part_text, calm_name
from .results import (
    Outcome,
    Quantity,
    Run,
    TimeRun,
    _capacities,
    _cause_weights,
    _causes_known,
    _takes_nothing,
    _without_capacity,
)
from .views import RunExplorer, _number, _replay_loss, _unit_text

if TYPE_CHECKING:
    from netlab_model import Model

    from .results import Case


def _traffic_text(amount: Fraction) -> str:
    if amount < 1000:
        return number_text(amount)
    rounded = int(amount + Fraction(1, 2))
    return f"{rounded:,}".replace(",", "\u202f")


def _percent_text(share: Fraction) -> str:
    percent = 100 * share
    rounded = int(percent + Fraction(1, 2))
    if not rounded and percent:
        return "<1%"
    if rounded == 100 and percent < 100:
        return ">99%"
    return f"{rounded}%"


def _position(
    options: Object, context: str, *, maximum: int = 500
) -> tuple[str, int, int]:
    limit = options.get("limit", min(50, maximum))
    if type(limit) is not int or not 1 <= limit <= maximum:
        raise ValueError(f"Choose a page size from 1 to {maximum}")
    tag = sha256(context.encode()).hexdigest()
    cursor = options.get("cursor")
    if cursor is not None and not isinstance(cursor, str):
        raise ValueError("Choose a case page cursor")
    start = page_start(cursor, tag, "This cursor belongs to another case page")
    return tag, start, limit


def _page(items: Sequence[Object], options: Object, context: str) -> Object:
    tag, start, limit = _position(options, context)
    stop = start + limit
    return dict(
        rows=list(items[start:stop]),
        total=len(items),
        next=f"{tag}:{stop}" if stop < len(items) else None,
    )


def _static_losses(
    answer: Object, study: Object, index: int, demand: str | None
) -> tuple[Object, list[Object], int | None]:
    cases = study["cases"]
    case = cases[index]
    if "demands" not in case:
        failure = case.get("failed")
        unavailable = Reading(
            None, reason="solver-refused" if failure else "placement-unavailable"
        ).view()
        return (
            dict(
                text=failure["message"] if failure else unavailable["message"],
                details=[],
                status="unavailable",
                lost=unavailable,
            ),
            [],
            None,
        )
    quantum = read_fraction(answer["q"])
    unit = answer["rate_unit"]
    reference = cases[0]
    healthy = (
        {
            row["demand"]: row["delivered_units"] * quantum
            for row in reference["demands"]
        }
        if _takes_nothing(study) and "demands" in reference
        else {}
    )
    replay = answer["result"]["kind"] == "replay"

    def split(amounts: Mapping[str, Fraction]) -> Object:
        return {
            key: _replay_loss() if replay else _quantity(amounts[key], unit)
            for key in ("lost_capacity", "lost_path")
        }

    totals: dict[str, Fraction] = defaultdict(Fraction)
    losses = []
    for row in case["demands"]:
        name = row["demand"]
        amounts = {
            field: row[f"{field}_units"] * quantum
            for field in (
                "offered",
                "delivered",
                "lost_capacity",
                "lost_path",
                "excused",
            )
            if not replay or field in ("offered", "delivered", "excused")
        }
        lost = amounts["offered"] - amounts["delivered"]
        for field, amount in amounts.items():
            totals[field] += amount
        if not lost and name != demand:
            continue
        reasons = [
            label
            for field, label in (
                ("lost_path", "no path"),
                ("lost_capacity", "capacity"),
            )
            if not replay and amounts[field]
        ]
        losses.append(
            (
                name != demand,
                -lost,
                name,
                dict(
                    demand=name,
                    healthy_delivery=Reading(
                        healthy.get(name), unit, "healthy-delivery-unavailable"
                    ).view(),
                    actual_delivery=_quantity(amounts["delivered"], unit),
                    **split(amounts),
                    lost=_quantity(lost, unit),
                    reason=" and ".join(reasons) or None,
                ),
            )
        )
    offered, excused = totals["offered"], totals["excused"]
    lost = offered - totals["delivered"]
    if not offered:
        text = "No traffic was offered."
    elif not lost:
        text = "No offered traffic is lost" if excused else "No traffic is lost"
    else:
        text = (
            f"{_traffic_text(lost)} of {_traffic_text(offered)} "
            f"{unit} lost ({_percent_text(lost / offered)})"
        )
    statement = dict(
        text=text,
        details=[
            f"{name} {_traffic_text(totals[key])}"
            for key, name in (
                ("lost_path", "No path"),
                ("lost_capacity", "Not enough capacity"),
            )
            if not replay and totals[key]
        ]
        + ([f"Excused {_traffic_text(excused)} {unit}"] if excused else []),
        lost=_quantity(lost, unit),
        **split(totals),
    )
    return statement, [item[-1] for item in sorted(losses)], len(case["demands"])


def _static_line(
    run: Run, question: str, index: int, position: int, interval: Object
) -> Object | None:
    """Say what the static case with the failure of this interval loses."""
    start, stop = (read_fraction(interval[name]["exact"]) for name in ("start", "stop"))
    found = static_case(run, question, index, position, start, stop)
    if found is None:
        return None
    name, offset, period = found
    answer = run[name]._inner
    assert answer is not None and run.content_sha256 is not None
    study = 0
    studies = answer["result"]["studies"]
    while offset >= len(studies[study]["cases"]):
        offset -= len(studies[study]["cases"])
        study += 1
    statement, _, _ = _static_losses(answer, studies[study], offset, None)
    return dict(
        label=f"{name} · Case {offset}",
        text=f"{statement['text']}, with the same failure as on "
        f"{_period_text(*period, interval['start']['unit'])}",
        ref=CaseRef(run.content_sha256, name, study, offset, False).view(),
    )


def _time_intervals(run: TimeRun, index: int | None) -> Object | None:
    delivery = run.delivery
    if not delivery:
        return None
    changes: dict[Fraction, list[Fraction]] = defaultdict(
        lambda: [Fraction(), Fraction(), Fraction()]
    )
    for row in delivery:
        first, last = row.interval
        for at, sign in ((first.amount, 1), (last.amount, -1)):
            delta = changes[at]
            delta[0] += sign * row.offered.amount
            delta[1] += sign * row.delivered.amount
            delta[2] += sign
    # What is down holds for a whole interval as well as every rate does.
    last = max(changes)
    for step in steps(run):
        if step.start < last:
            changes[step.start]
    boundaries = sorted(changes)
    offered = delivered = present = Fraction()
    intervals = []
    counts = []
    for start, stop in zip(boundaries, boundaries[1:], strict=False):
        offer_change, delivery_change, count_change = changes[start]
        offered += offer_change
        delivered += delivery_change
        present += count_change
        counts.append(present)
        intervals.append(
            dict(
                start=_quantity(start, run.time_unit),
                stop=_quantity(stop, run.time_unit),
                period=_period_text(start, stop, run.time_unit),
                offered=_quantity(offered, run.rate_unit),
                delivered=_quantity(delivered, run.rate_unit),
                lost=_quantity(offered - delivered, run.rate_unit),
            )
        )
    expected = len(run.leaves)
    if not intervals or any(count != expected for count in counts):
        return None
    if index is None:
        index = max(
            range(len(intervals)),
            key=lambda position: read_fraction(intervals[position]["lost"]["exact"]),
        )
    elif not 0 <= index < len(intervals):
        raise ValueError("Choose a measured interval")
    return dict(unit=run.time_unit, interval=index, intervals=intervals)


def _losing(timeline: Object | None) -> list[tuple[Fraction, Fraction]]:
    """The intervals of a timeline that lose traffic."""
    return [
        (read_fraction(item["start"]["exact"]), read_fraction(item["stop"]["exact"]))
        for item in (timeline or {"intervals": ()})["intervals"]
        if read_fraction(item["lost"]["exact"])
    ]


def _bounds(timeline: Object) -> tuple[Fraction, Fraction]:
    """The bounds of the shown interval."""
    shown = timeline["intervals"][timeline["interval"]]
    return read_fraction(shown["start"]["exact"]), read_fraction(shown["stop"]["exact"])


def _reference(ref: Object, revision: str) -> tuple[str, int, int, bool]:
    if not isinstance(ref, dict) or ref.get("record_revision") != revision:
        raise ScreenConflict("The selected record changed")
    timed = "run_index" in ref
    field = "run_index" if timed else "case_index"
    expected = {"record_revision", "question", "study_index", field}
    if timed and "interval" in ref:
        expected.add("interval")
    if (
        ref.keys() != expected
        or not isinstance(ref.get("question"), str)
        or any(
            type(ref[key]) is not int or ref[key] < 0
            for key in expected - {"record_revision", "question"}
        )
    ):
        raise ValueError("Choose a checked case address")
    return ref["question"], ref["study_index"], ref[field], timed


def _unavailable_map(message: str | None) -> Object:
    return dict(status="unavailable", message=message)


def _failure_overlay(
    key: str,
    group: Object,
    members: Object,
    causes: Sequence[Object],
    keys: Sequence[str],
) -> Object:
    failed = {
        object_key(cause)
        for cause, cause_group in zip(causes, keys, strict=True)
        if cause_group == key
    }
    length = member_length(members)
    return dict(
        key=key,
        label=caption({**group, "members": members}),
        address=cause_address(next(iter(members.values()))["cause"])
        if len(members) == 1
        else None,
        member_count=len(members),
        length=None if length is None else _quantity(length, "km"),
        note=size_note([len(members)], length) if len(members) > 1 else None,
        members=[
            member["ref"]
            for _, member in sorted(members.items())
            if member["ref"] is not None
        ],
        failed_members=[
            members[item]["ref"]
            for item in sorted(failed)
            if members[item]["ref"] is not None
        ],
        wires=group["wires"],
    )


def _cause_statement(
    captions: Sequence[str],
    addresses: Sequence[str],
    weights: Sequence[tuple[tuple[int, ...], Fraction]] | None,
    state: Sequence[Any] = (),
) -> Object:
    """Describe the recorded alternatives, preserving their addresses and exact weights."""
    if weights is None:
        causes: list[Object] = [
            dict(text=text, addresses=[[address]], weight=None)
            for text, address in zip(captions, addresses, strict=True)
        ]
        names = ", ".join(dict.fromkeys(captions))
        text = f"Recorded causes include {names}" if len(captions) > 1 else names
        return dict(causes=causes, cause_text=text)

    totals: dict[str, Fraction] = defaultdict(Fraction)
    combinations: dict[str, list[list[str]]] = defaultdict(list)
    for indices, weight in weights:
        label = " and ".join(sorted(captions[i] for i in indices)) or calm_name(state)
        totals[label] += weight
        combinations[label].append([addresses[i] for i in indices])
    ordered = sorted(totals, key=lambda label: (-totals[label], label))
    shown = ordered[:3]
    if len(ordered) > 3:
        rest = len(ordered) - 3
        shown.append(f"{rest} other{'s' if rest > 1 else ''}")
    return dict(
        cause_text=" or ".join(shown),
        causes=[
            dict(
                text=label,
                addresses=combinations[label],
                weight=_quantity(totals[label]),
            )
            for label in ordered
        ],
    )


def record_case_view(
    run: Run,
    explorer: RunExplorer,
    *,
    ref: Object,
    snapshot: str,
    title: str,
    variant: object,
    axis: str | None = None,
    demand: str | None = None,
    map: bool = True,
    opened: Sequence[Object] | None = None,
    page: Object | None = None,
    loads: bool = False,
    failure_group: str | None = None,
    group_context: Object | None = None,
) -> Object:
    """Build the answer of the Case screen from an open run."""
    if (
        type(map) is not bool
        or type(loads) is not bool
        or (demand is not None and not isinstance(demand, str))
    ):
        raise ValueError("Choose case facts, map or load readings")
    if opened is not None and (
        not isinstance(opened, list)
        or not all(isinstance(item, dict) for item in opened)
    ):
        raise ValueError("Choose a list of opened places")
    if run.content_sha256 is None:
        raise ValueError("Choose a checked record")
    question, index, position, timed = _reference(ref, run.content_sha256)
    outcome = run[question]
    answer = outcome._inner
    if answer is None:
        raise ValueError("This question has no checked readings")
    studies = answer["result"]["studies"]
    if index >= len(studies):
        raise ValueError(f"ref.study_index: {question} has no study {index}")
    study = studies[index]
    kind = "run" if timed else "case"
    if position >= len(study.get(f"{kind}s", ())):
        raise ValueError(f"ref.{kind}_index: the study has no {kind} {position}")
    if page is not None and not isinstance(page, dict):
        raise ValueError("Choose a case page object")
    window = {} if page is None else page
    block = window.get("block", "cases")
    # The reference names the record, so other records do not move its pages.
    context = _key([ref, demand, failure_group])
    if block not in {"cases", "losses", "objects"}:
        raise ValueError("Choose cases, losses or objects")
    options = {
        key: value
        for key, value in window.items()
        if key not in {"block", "limit", "cursor"}
    }
    if options and (
        block != "objects"
        or options.keys() - {"sites", "route", "through", "down", "failed", "query"}
    ):
        raise ValueError("Choose a known case page filter")
    common = dict(
        status="ready",
        snapshot=snapshot,
        source=source_view(screen_source_fact(run)),
        title=title,
        variant=variant,
        variant_label=variant_label(variant),
        seed=run.coordinates.get("seed"),
        ref=ref,
        timed=timed,
    )
    current = study[f"{kind}s"][position]
    source_study = current["context"].get("study") if timed else study.get("name")
    causes = ()
    if failure_group is not None or block != "objects":
        causes = time_causes(current) if timed else current["causes"]
    if failure_group is not None:
        if not isinstance(failure_group, str):
            raise ValueError("Choose a failure group key")
        saved = group_context or {}
        group, keys = saved.get("group"), saved.get("keys", ())
        if group is None or failure_group not in keys:
            raise ScreenConflict(
                "The selected failure group does not apply to this case"
            )
        scope = (question, source_study, failure_group)
        cached = explorer._failure_group
        if cached is None or cached[0] != scope:
            members = FailureGroups(run.model).complete(
                failure_group, group, question, source_study, group["members"]
            )
            explorer._failure_group = scope, members
        else:
            members = cached[1]
        common["failure_group"] = _failure_overlay(
            failure_group, group, members, causes, keys
        )
    offset = (
        None
        if timed
        else sum(len(item["cases"]) for item in studies[:index]) + position
    )
    if block == "objects":
        tag, start, limit = _position(
            window, _key([context, block, options]), maximum=64
        )
        if offset is None:
            chosen = outcome.time_studies[index].runs[position]
            timeline = _time_intervals(chosen, ref.get("interval"))
            if timeline is None:
                raise ValueError("This run has no intervals to search")
            found = explorer.objects_at(
                question,
                index,
                position,
                _bounds(timeline)[0],
                offset=start,
                limit=limit,
                **options,
            )
        else:
            found = explorer.objects(
                question, offset, offset=start, limit=limit, **options
            )
        rows = found.get("rows", found.get("items", ()))
        stop = start + len(rows)
        return {
            **common,
            "objects": dict(
                rows=[{**row, "text": row.get("text") or []} for row in rows],
                total=found["total"],
                next=f"{tag}:{stop}" if rows and stop < found["total"] else None,
                **({"through": found["through"]} if "through" in found else {}),
            ),
        }

    timeline = chosen = time_view = None
    if timed:
        runs = outcome.time_studies[index].runs
        chosen = runs[position]
        timeline = _time_intervals(chosen, ref.get("interval"))
        if timeline is not None:
            shown = timeline["intervals"][timeline["interval"]]
            timeline["static"] = _static_line(run, question, index, position, shown)
        time = chosen.time_unit
        unit = _unit_text((chosen.rate_unit, time))
        lost = chosen.lost
        by_demand = chosen.lost_by_demand if lost is not None else {}
        assert run.model is not None
        action = phase_reader(run.model)
        events, details = timeline_facts(chosen, action)
        if timeline is not None or events:
            time_view = {
                **(timeline or dict(unit=time, interval=None, intervals=[])),
                "events": events,
                "tracks": time_tracks(chosen, action, _losing(timeline)),
            }
        loss_rows: list[Object] = [
            dict(demand=name, lost=_quantity(value.amount, unit))
            for name, value in sorted(
                by_demand.items(),
                key=lambda item: (item[0] != demand, -item[1].amount, item[0]),
            )
            if value.amount or name == demand
        ]
        volume = chosen.excused_volume
        excused = Fraction(0) if volume is None else volume.amount
        if excused:
            details = [*details, f"Excused {_traffic_text(excused)} {unit}"]
        if lost is None:
            text = "Loss over the measured window is unavailable."
        elif not lost.amount:
            text = "No offered traffic is lost" if excused else "No traffic is lost"
        else:
            text = f"{_traffic_text(lost.amount)} {unit} lost over the measured window"
        statement: Object = dict(
            text=text,
            details=details,
            lost=Reading(None, reason="loss-unavailable").view()
            if lost is None
            else _quantity(lost.amount, unit),
        )
        if lost is None:
            statement["status"] = "unavailable"
        total_demands = None if lost is None else len(by_demand)
        case_data = [
            (
                not time_causes(row._row),
                row.weight_kind,
                Fraction(row.weight),
                row.lost,
                row.control,
            )
            for row in runs
        ]
        state = [chosen.task] if chosen.task else []
        selection = dict(question=question, study=chosen.study, state=state)
    else:
        cases = study["cases"]
        statement, loss_rows, total_demands = _static_losses(
            answer, study, position, demand
        )
        unit = answer["rate_unit"]
        quantum = read_fraction(answer["q"])
        case_data = []
        for i, row in enumerate(cases):
            kind = "occurrences" if "occurrences" in row else "chance"
            lost = None
            if "demands" in row:
                offered, delivered = (
                    sum(demand_column(row, name)) for name in ("offered", "delivered")
                )
                lost = Quantity((offered - delivered) * quantum, unit)
            healthy = i == 0 and _takes_nothing(study)
            case_data.append((healthy, kind, read_fraction(row[kind]), lost, False))
        state = study["state"]
        selection = dict(question=question, study=study["name"], state=state)
    if causes:
        statement.update(
            _cause_statement(
                FailureGroups(run.model).describe_causes(causes, source_study),
                [cause_address(cause) for cause in causes],
                None if timed else _cause_weights(current),
                state,
            )
        )
    elif not timed and not _causes_known(current, _takes_nothing(study, position)):
        statement["cause_text"] = "Cause not recorded"
    healthy, kind, weight, current_loss, control = case_data[position]
    total_weight = sum(
        (
            amount
            for _, basis, amount, _, baseline in case_data
            if basis == kind and not baseline
        ),
        Fraction(),
    )
    if total_weight and not control:
        frequency = (
            f"{_number(weight)} of {_number(total_weight)} draws"
            if kind == "occurrences"
            else f"{_part_text(weight / total_weight, 3)} probability"
        )
        statement["details"].append(frequency)
    case_refs = [
        CaseRef(run.content_sha256, question, index, i, timed).view()
        for i in range(len(case_data))
    ]
    labels = [
        calm_name(state) if i == 0 and item[0] else f"{'Run' if timed else 'Case'} {i}"
        for i, item in enumerate(case_data)
    ]
    all_cases = [
        dict(
            ref=case_refs[i],
            label=labels[i],
            healthy=is_healthy,
            weight=_quantity(amount),
            lost=Reading(None if lost is None else lost.amount, unit).view(),
        )
        for i, (is_healthy, _, amount, lost, _) in enumerate(case_data)
    ]
    peers = [
        i
        for i, (_, _, _, lost, _) in enumerate(case_data)
        if current_loss is not None and lost == current_loss
    ]
    next_peer = (
        case_refs[peers[(peers.index(position) + 1) % len(peers)]]
        if len(peers) > 1
        else None
    )

    def loss_order(i: int) -> Fraction | int:
        lost = case_data[i][3]
        return -lost.amount if lost is not None else 0

    cases_order = sorted(
        range(len(case_data)),
        key=lambda i: (
            not (i == 0 and case_data[i][0]),
            case_data[i][3] is None,
            loss_order(i),
            i,
        ),
    )
    largest = min(
        (i for i in cases_order if case_data[i][3] is not None),
        key=loss_order,
        default=None,
    )
    cases_page = _page(
        [all_cases[i] for i in cases_order],
        window if block == "cases" else {},
        f"{context}:cases",
    )
    cases_page.update(
        largest=None if largest is None else case_refs[largest],
        table_query=dict(
            snapshot=snapshot,
            table="runs" if timed else "cases",
            selection={**selection, **({"axis": axis} if axis is not None else {})},
            filters=[dict(key="row", op="eq", value=run.row)],
        ),
    )
    losses_page = _page(
        loss_rows, window if block == "losses" else {}, f"{context}:losses"
    )
    names = [row["demand"] for row in losses_page["rows"]]
    if offset is not None and names:
        ends = None
        if not map and explorer._graph is None:
            ends = _text_ends(run, names)
        if ends is None:
            ends = explorer.demand_ends(question, offset, names)
    else:
        ends = _demand_ends(run, names)
    for row in losses_page["rows"]:
        row.update(ends.get(row["demand"], {"from": [], "to": []}))
    count_losing = sum(read_fraction(row["lost"]["exact"]) > 0 for row in loss_rows)
    if total_demands is None:
        losses_page.update(
            status="unavailable", text="Demand loss measurements are unavailable."
        )
    else:
        losses_page["text"] = (
            f"{count_losing} of {total_demands} demands lose traffic"
            if count_losing
            else "No demand loses traffic"
        )
    held = None if offset is None else _held(outcome, offset)
    response = {
        **common,
        **({} if held is None else {"bottleneck": held}),
        "label": labels[position],
        "healthy": healthy,
        "statement": statement,
        "frequency": dict(
            kind=kind, weight=_quantity(weight), total=_quantity(total_weight)
        ),
        "same_loss": dict(total=len(peers), next=next_peer),
        "cases": cases_page,
        "losses": losses_page,
        "timeline": time_view,
    }
    message = None
    if chosen is not None and timeline is None:
        message = response["timeline_message"] = (
            "Delivery over time was not recorded for this run. "
            "`netlab run --loads` records it."
            if chosen._row.get("delivery") is None
            else "The recorded delivery does not cover all demands over time."
        )
    if not map:
        return response
    if offset is not None:
        map_view = explorer.sites(
            question, offset, with_map=True, demand=demand, opened=opened
        )
        measured = case_loads(run, answer, index, position, replay=loads)
        if "scopes" not in measured:
            response["loads"] = measured
        else:
            response["loads"] = {
                "source": measured["source"],
                **_map_loads(
                    explorer,
                    map_view,
                    _case_readings(
                        measured, outcome.cases[offset], read_fraction(answer["q"])
                    ),
                    measured["unit"],
                ),
            }
            response["loads"]["table_query"] = {
                **cases_page["table_query"],
                "table": "link_loads",
                **(
                    {"load_ref": case_refs[position]}
                    if measured["source"] == "recomputed"
                    else {}
                ),
                "filters": [
                    *cases_page["table_query"]["filters"],
                    dict(key="case", op="eq", value=position),
                ],
            }
    elif chosen is None or timeline is None:
        map_view = _unavailable_map(message)
        response["loads"] = {
            "source": "unavailable",
            **_reading_reason("time-loads-unavailable", message=message),
        }
    else:
        start, stop = _bounds(timeline)
        map_view = explorer.sites_at(
            question, index, position, start, demand=demand, opened=opened
        )
        shown = timeline["intervals"][timeline["interval"]]
        if read_fraction(shown["lost"]["exact"]) > 0 and any(
            event["kind"] == "outage_end" and event["instant"].amount <= start
            for event in chosen.events
        ):
            map_view["text"][1] += " · Forwarding updates by router were not recorded"
        if chosen.loads.status == "observed":
            assert run.model is not None and outcome.q is not None
            readings = _interval_readings(run.model, outcome.q, chosen, start, stop)
            response["loads"] = {
                "source": "recorded",
                **_map_loads(explorer, map_view, readings, chosen.rate_unit),
            }
        else:
            response["loads"] = dict(
                source="unavailable",
                **_reading_reason(chosen.loads.status, scope="loads"),
            )
    response["map"] = map_view
    if failure_group is not None and "sites" in map_view:
        response["failure_group"]["marks"] = _marks(
            explorer, map_view, response["failure_group"]
        )
    return response


def _held(outcome: Outcome, offset: int) -> Object | None:
    """What holds this case at its scale, if nothing failed in it."""
    from ._bottleneck import healthy_bottleneck
    from ._view_summary import bottleneck_lines, boundary_name

    if outcome.type != "max_scale":
        return None
    found = healthy_bottleneck(outcome)
    if found is None or found[0] is not outcome.cases[offset]:
        return None
    view = found[1]
    boundary = view["boundary"]
    return {
        **view,
        "name": None if boundary is None else boundary_name(boundary),
        "text": bottleneck_lines(view),
    }


def _marks(explorer: RunExplorer, view: Object, group: Object) -> Object:
    """Where a group of failures stands in the drawing of its case."""
    graph = explorer._graph
    assert graph is not None
    members = group["members"]
    refs = [graph.focus(ref) for ref in members if ref["kind"] != "link"]
    wires = {(address, a, b) for address, a, b in group["wires"]}
    if any(ref["kind"] == "link" for ref in members):
        refs.extend(("wire", wire) for wire in wires)
    return graph.marks(view, [ref for ref in refs if ref is not None], wires)


def _text_ends(run: Run, names: list[str]) -> Mapping[str, Object] | None:
    """Read the first loss page without resolving wires or drawing routes."""
    from netlab_model import ReferenceColumn, State

    from ._geography import one_name
    from ._map import labels
    from ._view_attributes import _degrees
    from ._view_graph import ref_json
    from .topology import _reference as reference

    model = run.model
    if model is None:
        return None
    nodes, places, demands = model.nodes, model.physical, model.demands
    location = cast(ReferenceColumn, nodes.effective("location").value)
    holder, leaf = nodes.column("holder"), nodes.column("is_leaf")
    parent = cast(ReferenceColumn, places.column("holder"))
    lat, lon = places.column("attrs.lat"), places.column("attrs.lon")
    stated = State.STATED
    located = (lat.state == stated).any()
    node_coordinates = (nodes.column("attrs.lat").state == stated).any()
    sites: dict[int, tuple[str, str]] = {}
    cities: dict[tuple[float, float], str] = {}
    points: dict[tuple[str, str], tuple[float, float]] = {}
    # SiteMap labels depend on every city, in first leaf order. A site with
    # estimated coordinates needs the full geography, even off this page.
    for row, address in enumerate(nodes.addresses):
        if not leaf.value_at(row):
            continue
        site = reference(location, row, stated)
        if site is None:
            container = reference(holder, row, stated)
            if node_coordinates or (located and container is not None):
                return None
            sites[row] = ("node", container or address)
            continue
        ref = sites[row] = ("physical", site)
        if not located or ref in points:
            continue
        place = int(location.targets[row])
        while lat.state[place] != stated and lon.state[place] != stated:
            if parent.state[place] != stated:
                return None
            place = int(parent.targets[place])
        if lat.state[place] != stated or lon.state[place] != stated:
            return None
        x, y = lat.value_at(place), lon.value_at(place)
        if not _degrees(90)(x) or not _degrees(180)(y):
            return None
        point = one_name((round(cast(float, x), 6), round(cast(float, y), 6)))
        points[ref] = point
        cities.setdefault(point, places.addresses[place])
    captions = dict(zip(cities, labels(list(cities.values())), strict=True))
    by_site = {ref: captions[point] for ref, point in points.items()}

    def ends(row: int, field: str) -> list[Object]:
        targets = demands.relation(field).targets_at(row)
        refs = dict.fromkeys(
            sites.get(int(i), ("node", nodes.addresses[int(i)])) for i in targets
        )
        return [
            dict(ref=ref_json(ref), name=ref[1], label=by_site.get(ref, ref[1]))
            for ref in refs
        ]

    rows = {name: i for i, name in enumerate(demands.addresses)}
    if any(name not in rows for name in names):
        return None
    return {
        name: {
            "from": ends(rows[name], "source"),
            "to": ends(rows[name], "destination"),
        }
        for name in names
    }


def _demand_ends(run: Run, names: list[str]) -> Mapping[str, Object]:
    if run.model is None or not names:
        return {}
    from .topology import topology

    base = topology(run.model)

    def sites(nodes: Sequence[str]) -> list[Object]:
        refs = dict.fromkeys(
            ("physical", node.site) if node.site else ("node", node.holder or address)
            for address in nodes
            if (node := base.nodes.get(address)) is not None
        )
        return [
            dict(ref=dict(kind=kind, id=address), name=address)
            for kind, address in refs
        ]

    return {
        name: {"from": sites(demand.sources), "to": sites(demand.destinations)}
        for name in names
        if (demand := base.demands.get(name)) is not None
    }


# The shares of its capacity by which a link is drawn; the last is a full link.
_LOAD_STEPS = ("under 25%", "25–50%", "50–75%", "75–100%", "full")
_Direction = tuple[str, str, str | None]


class _Reading(NamedTuple):
    """The load of a direction, the capacity open to it and the physical one.

    ``configured`` is the capacity that a campaign has given the link by then.
    Without one it is that of the model.
    """

    load: Fraction
    capacity: Fraction
    physical: Fraction
    configured: Fraction | None = None

    @property
    def filled(self) -> Fraction:
        """The share of the capacity in use, below any share if none is open."""
        return self.load / self.capacity if self.capacity else Fraction(-1)


def _open_and_physical(
    model: Model, held: Mapping[str, Any], q: Fraction, unit: str
) -> dict[_Direction, tuple[Fraction, Fraction]]:
    """What a state leaves to traffic, and what its live circuits could carry.

    They differ where a hard drain or a drop closes a direction that still works.
    """
    nothing = {"nodes": (), "links": (), "edges": ()}
    left = _capacities(model, held, q, unit)
    working = {**held, "drop": nothing, "drained": {"hard": nothing}}
    closed = any(held["drop"].values()) or any(held["drained"]["hard"].values())
    physical = _capacities(model, working, q, unit) if closed else left
    return {key: (left[key].amount, physical[key].amount) for key in left}


def _case_readings(
    measured: Object, case: Case, q: Fraction
) -> dict[_Direction, _Reading]:
    """The load of each direction over all scopes, and the capacity left to it."""
    loads: dict[_Direction, Fraction] = defaultdict(Fraction)
    for row in load_readings({"selected_loads": measured["scopes"]}):
        loads[row["link"], row["from"], row["to"]] += read_fraction(row["load"])
    held = {name: getattr(case, name) for name in ("down", "drop", "circuits")}
    left = _open_and_physical(
        case.model, {**held, "drained": case.drained}, q, case.rate_unit
    )
    return {key: _Reading(loads[key], *capacity) for key, capacity in left.items()}


def _interval_readings(
    model: Model, q: Fraction, run: TimeRun, start: Fraction, stop: Fraction
) -> dict[_Direction, _Reading]:
    """The load and capacity of each direction where it is fullest in an interval."""
    states = steps(run)
    ends = [*(state.start for state in states[1:]), stop]
    readings: dict[_Direction, _Reading] = {}
    for state, end in zip(states, ends, strict=True):
        first, last = max(start, state.start), min(stop, end)
        if first >= last:
            continue
        held = state.consequences
        # The record has the capacity of the live circuits. NetGraph decides which
        # directions a drop or a hard drain closes to traffic, as in a placement.
        closed = (
            _without_capacity(model, held, q, state.capacities)
            if any(held["drop"].values()) or any(held["drained"]["hard"].values())
            else ()
        )
        nominal: dict[tuple[str, frozenset[str]], Fraction] = {
            (link["link"], frozenset(link.get("ends", ()))): amount
            for link, amount in state.capacities
        }
        for key, periods in run.loads.directions.items():
            link, *ends = key
            # Only links that share an address are recorded with their ends.
            configured = nominal.get(
                (link, frozenset()), nominal.get((link, frozenset(ends)))
            )
            for row in periods:
                if row.interval[0].amount < last and first < row.interval[1].amount:
                    physical = row.capacity.amount
                    capacity = Fraction(0) if key in closed else physical
                    reading = _Reading(row.value.amount, capacity, physical, configured)
                    best = readings.get(key)
                    if best is None or reading.filled > best.filled:
                        readings[key] = reading
    return readings


def _map_loads(
    explorer: RunExplorer,
    view: Object,
    readings: Mapping[_Direction, _Reading],
    unit: str,
) -> Object:
    """Give each line, route and inner bundle the load of its fullest direction."""
    graph = explorer._graph
    assert graph is not None

    def fullest(wires: Sequence) -> Object | None:
        found = []
        for wire in wires:
            for side in graph.base.wire_summary(wire).directions:
                key = side.identity
                reading = readings.get(key, readings.get((*key[:2], None)))
                if reading is None or side.capacity.unit != unit:
                    continue
                load, capacity, physical, configured = reading
                if configured is None:
                    configured = side.capacity.amount
                found.append(
                    (reading.filled, load, capacity, physical, key, configured)
                )
        if not found:
            return None
        share, load, capacity, physical, direction, configured = max(found)
        return dict(
            load=_quantity(load, unit),
            capacity=_quantity(capacity, unit),
            physical=_quantity(physical, unit),
            configured=_quantity(configured, unit),
            **(
                dict(utilization=_quantity(share), step=min(int(4 * share), 4))
                if capacity
                else dict(
                    utilization=None, step=None, **_reading_reason("zero_capacity")
                )
            ),
            direction=list(direction),
        )

    drawn = graph.sites.wires_drawn(view)
    return dict(
        steps=list(_LOAD_STEPS),
        lines=[fullest(wires) for wires in drawn["lines"]],
        routes=[fullest(wires) for wires in drawn["routes"]],
        insets=[[fullest(wires) for wires in inset] for inset in drawn["insets"]],
    )
