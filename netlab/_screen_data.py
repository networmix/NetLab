"""Small working sets for study screens built from checked run revisions."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from fractions import Fraction
from functools import cache
from json import dumps
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from ._screen_groups import FailureGroups, failure_kind_facts, object_key
from ._time_work import element_name
from .metrics.model import _case_paths, _published
from .metrics.path_stretch import case_p99
from .metrics.time import _covered_loss
from .results import Run, _cause_weights, _causes_known, _takes_nothing

if TYPE_CHECKING:
    from netlab_model import FlagColumn

Object = dict[str, Any]
Unit = str | tuple[str, str] | None

METRICS = {
    "delivery": "Delivery",
    "p99": "Path stretch p99",
    "loss": "Loss",
    "scale": "Scale",
}
DISPLAY = {"delivery": "percent", "p99": "ratio", "scale": "ratio"}


@dataclass(frozen=True, slots=True)
class Reading:
    value: Fraction | None
    unit: Unit = None
    reason: str | None = None
    # The time that a total over a run covers, such as "300 s".
    horizon: str | None = None

    def view(self) -> Object:
        from .views import _exact, _replay_loss

        if self.reason == "replay-loss":
            return _replay_loss()

        if self.value is None:
            reason = self.reason or "reading-unavailable"
            messages = {
                "path-costs-unpublished": "The record does not contain healthy reference path costs.",
                "no-delivered-paths": "No traffic reached a destination.",
                "no-offered-traffic": "No traffic was offered.",
                "incomplete-horizon": "The run does not cover the full horizon.",
                "different-horizons": "The runs cover different horizons.",
                "no-common-points": "No point has a reading for every measured variant.",
                "no-feasible-scale": "The search found no feasible scale.",
                "placement-unavailable": "This case has no measured placement.",
                "solver-refused": "The solver did not return a measurement for this case.",
                "no-weight": "The selection has no weighted draws.",
                "no-measured-draws": "No weighted draws have the required measurements.",
                "loss-unavailable": "Loss over the measured window is unavailable.",
                "equipment-prices-unavailable": "This run has no published equipment prices.",
                "cause-weights-unpublished": "These records do not give the weights of each combination of causes.",
                "mixed-weight-kinds": "This selection contains both exact probabilities and counts of draws.",
            }
            return {
                "status": "unavailable",
                "reason": reason,
                "message": messages.get(
                    reason, "The selected records do not give this reading."
                ),
            }
        return _exact(self.value, self.unit)


@dataclass(frozen=True, slots=True)
class CaseRef:
    record_revision: str
    question: str
    study_index: int
    index: int
    timed: bool = False

    def view(self) -> Object:
        return {
            "record_revision": self.record_revision,
            "question": self.question,
            "study_index": self.study_index,
            "run_index" if self.timed else "case_index": self.index,
        }


@dataclass(frozen=True, slots=True)
class Observation:
    ref: CaseRef
    study: str | None
    state: list[Any]
    weight_kind: str
    weight: Fraction
    readings: Mapping[str, Reading]
    healthy: bool
    causes: tuple[Object, ...]
    cause_weights: tuple[tuple[tuple[int, ...], Fraction], ...] | None
    basis: str = "case"
    failure: str | None = None
    has_loads: bool = False
    group_keys: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ScreenRow:
    row: str
    coordinates: Object
    revision: str
    status: str
    issues: list[Object]
    warnings: tuple[Object, ...]
    questions: tuple[str, ...]
    observations: tuple[Observation, ...]
    cost: Object | None = None
    nodes: int | None = None
    source: Object | None = None
    plan_readings: Object = field(default_factory=dict)
    demand_readings: Object | None = None
    failure_groups: Object = field(default_factory=dict)
    failure_kind_facts: dict[str, tuple[str, str, bool]] = field(default_factory=dict)
    identity: Object | None = None
    bottlenecks: list[Object] = field(default_factory=list)
    capacity: Object | None = None
    draw_losses: list[Object] = field(default_factory=list)


def screen_source_fact(run: Run) -> Object | None:
    inputs = run.input_files
    for kind in ("study", "model"):
        for fact in inputs:
            if fact["kind"] == kind:
                return {"kind": kind, "path": fact["path"], "sha256": fact["sha256"]}
    if run.content_sha256 is not None and (study := _published(run).get("study")):
        return {"kind": "study", "path": study["path"], "sha256": study["sha256"]}
    return None


def screen_record_identity(run: Run) -> Object:
    """Extract the sealed facts needed to combine publications on the screens."""
    record = _published(run)
    source = screen_source_fact(run)
    return {
        "kind": source["kind"] if source is not None else "standalone",
        "inputs": [
            dict(fact)
            for fact in (
                *run.input_files,
                *record.get("build", {}).get("input_files", ()),
            )
            if fact["kind"] != "study"
        ],
        "model": record.get("provenance", {}).get("model", {}).get("sha256"),
        "questions": (
            list(questions)
            if (questions := record.get("requested_questions")) is not None
            else None
        ),
    }


def shared_source(facts: Sequence[Object | None]) -> Object | None:
    """Return provenance when the records refer to one checked study revision."""
    first = facts[0] if facts else None
    return first if first is not None and all(fact == first for fact in facts) else None


def source_view(fact: Object | None) -> Object | None:
    if fact is None:
        return None
    return {"id": None, "name": Path(fact["path"]).name, "sha256": fact["sha256"]}


def demand_address(question: str, study: int, case: int) -> str:
    return dumps((question, study, case), ensure_ascii=False, separators=(",", ":"))


def demand_units(case: Object) -> list:
    endpoints: dict[str, tuple[set[str], set[str]]] = defaultdict(
        lambda: (set(), set())
    )
    for leaf in case.get("rows", ()):
        left, right = endpoints[leaf["demand"]]
        left.update(leaf["sources"])
        right.update(leaf["destinations"])
    return [
        [
            name,
            ", ".join(sorted(endpoints[name][0])),
            ", ".join(sorted(endpoints[name][1])),
            demand["offered_units"],
            demand["delivered_units"],
        ]
        for demand in case.get("demands", ())
        for name in (demand["demand"],)
    ]


def _p99(case: Object, references: Sequence[int | None] | None) -> Reading:
    if references is None:
        return Reading(None, reason="path-costs-unpublished")
    shortest: dict[Hashable, int] = {
        leaf: cost for leaf, cost in enumerate(references) if cost
    }
    try:
        value = case_p99(_case_paths(case), shortest)
    except ValueError:
        return Reading(None, reason="path-costs-incomplete")
    return Reading(value, reason="no-delivered-paths" if value is None else None)


def _static(
    answer: Object, observation: Object, ref: CaseRef, study: Object
) -> Observation:
    case = study["cases"][ref.index]
    weight_kind = "occurrences" if "occurrences" in case else "chance"
    weight = Fraction(case[weight_kind])
    reading: dict[str, Reading] = {}
    if "demands" in case:
        offered = sum(row["offered_units"] for row in case["demands"])
        delivered = sum(row["delivered_units"] for row in case["demands"])
        reading = {
            "offered_rate": Reading(
                offered * Fraction(answer["q"]), answer["rate_unit"]
            ),
            "delivered_rate": Reading(
                delivered * Fraction(answer["q"]), answer["rate_unit"]
            ),
            "path": Reading(None, answer["rate_unit"], reason="replay-loss")
            if answer["result"]["kind"] == "replay"
            else Reading(
                sum(row["lost_path_units"] for row in case["demands"])
                * Fraction(answer["q"]),
                answer["rate_unit"],
            ),
            "delivery": Reading(
                Fraction(delivered, offered) if offered else None,
                reason=None if offered else "no-offered-traffic",
            ),
            "loss": Reading(
                (offered - delivered) * Fraction(answer["q"]), answer["rate_unit"]
            ),
            "p99": _p99(case, observation.get("reference_cost")),
        }
    if "scale" in case:
        reading["scale"] = Reading(
            None if case["scale"] is None else Fraction(case["scale"]),
            reason="no-feasible-scale" if case["scale"] is None else None,
        )
    loads = case.get("selected_loads", case.get("scopes", ()))
    # Each draw of an uncertain demand is a case, so the first is not the only whole one.
    whole = _takes_nothing(study, ref.index)
    cause_weights = _cause_weights(case) if _causes_known(case, whole) else None
    return Observation(
        ref,
        study["name"],
        study["state"],
        weight_kind,
        weight,
        reading,
        ref.index == 0 and whole,
        tuple(case["causes"]),
        cause_weights,
        failure=case.get("failed", {}).get("message"),
        has_loads=isinstance(loads, list)
        and any(scope.get("loads") for scope in loads),
    )


def _timed(ref: CaseRef, study: Object) -> Observation:
    row = study["runs"][ref.index]
    run, case, context = row["run"], row["case"], row["context"]
    kind = "chance" if "chance" in case else "occurrences"
    weight = Fraction(case["chance"] if kind == "chance" else case["count"])
    full = run.get("covered") == [0, run["horizon"]]
    amount = _covered_loss(row) if full else None
    observed = {
        "loss": Reading(
            amount,
            (run["rate_unit"], run["time_unit"]),
            "incomplete-horizon" if amount is None else None,
            f"{run['horizon']} {run['time_unit']}",
        )
    }
    causes = time_causes(row)
    groups = ((tuple(range(len(causes))), weight),) if weight else ()
    control = context.get("control", False)
    return Observation(
        ref,
        context.get("study"),
        [context["task"]] if "task" in context else [],
        kind,
        weight,
        observed,
        not causes,
        causes,
        groups,
        "control" if control else "run",
    )


def _drops(event: Object, events: Sequence[Object]) -> bool:
    """Whether a failure leaves its element up and drops the traffic there.

    The change of the state has all that is down and all that drops after it. Events
    of one instant can share it, and then one of them has it for the others.
    """
    element, change = event["element"], event.get("change")
    if change is None:
        at = event["instant"], event["batch"]
        change = next(
            other["change"]
            for other in events
            if (other["instant"], other["position"]) == at and "change" in other
        )
    dropped = change.get("drop", {})
    if "node" in element:
        return element["node"] in dropped.get("nodes", ())
    if "link" in element:
        return element in (*dropped.get("links", ()), *dropped.get("edges", ()))
    # A place or a domain fails its members, and all of them the same way.
    return any(dropped.values()) and "down" not in change


def _failure(event: Object, events: Sequence[Object]) -> Object:
    """The cause that a failure event gives."""
    name, element = event["cause"], event["element"]
    if name == element_name(element)[1]:
        name = "random_failures"
    effect = "drop" if _drops(event, events) else "down"
    return {"failure": name, "effect": effect, "element": element}


def failure_spans(
    row: Object,
) -> list[tuple[Object, Fraction, Fraction | None]]:
    """Each outage and failure of a run with its start and end, or None if it lasts."""
    found: list[tuple[Object, Fraction, Fraction | None]] = []
    active: dict[str, int] = {}
    for event in row["events"]:
        kind = event["kind"]
        if kind not in ("outage_start", "outage_end", "failed", "repaired"):
            continue
        key = dumps([event["element"], event.get("cause")], sort_keys=True)
        at = Fraction(event["instant"])
        if kind in ("outage_end", "repaired"):
            if (place := active.pop(key, None)) is not None:
                found[place] = (*found[place][:2], at)
        elif kind == "failed" or "cause" in event:
            cause = (
                _failure(event, row["events"])
                if kind == "failed"
                else event["cause"]["cause"]
            )
            active[key] = len(found)
            found.append((cause, at, None))
    return found


def time_causes(row: Object) -> tuple[Object, ...]:
    """Every cause of this run: at its start, and each outage or failure after it.

    A failure event has the name of its failure set, such as a defect of the version
    that a campaign installs. A random failure of ``random_failures`` has the address
    of its element there.
    """
    causes = list(row["case"]["causes"])
    known = [(cause["failure"], cause["element"]) for cause in causes]
    for event in row["events"]:
        if event["kind"] == "outage_start" and "cause" in event:
            causes.append(event["cause"]["cause"])
        elif event["kind"] == "failed":
            # The causes at the start of the run also have an event, at time 0.
            if not Fraction(event["instant"]) and (
                (event["cause"], event["element"]) in known
            ):
                continue
            causes.append(_failure(event, row["events"]))
    return tuple({dumps(cause, sort_keys=True): cause for cause in causes}.values())


def summarize(
    run: Run, *, report: Mapping[str, Any] | None = None, keep_demands: bool = True
) -> ScreenRow:
    """Extract screen readings and retain only their published case addresses."""
    from ._added_capacity import capacity_facts
    from ._bottleneck import healthy_bottleneck
    from ._screen_claims import plan_readings
    from ._screen_cost import summarize_cost
    from ._screen_losses import loss_facts
    from .views import issues_view

    doc = _published(run)
    revision = doc["content_sha256"]
    observations = []
    failure_groups = FailureGroups(run.model)
    demands = {} if keep_demands else None
    bottlenecks = []
    issues = issues_view(run.issues)
    for question in doc["questions"]:
        outcome = run.get(question["name"])
        if outcome is not None:
            issues.extend(issues_view(outcome.issues))
            if (
                outcome.type == "max_scale"
                and outcome.status == "answered"
                and (held := healthy_bottleneck(outcome)) is not None
            ):
                case, view = held
                studies = [(each.name, each.state) for each in outcome.static_studies]
                at = studies.index((case.study, case.state))
                ref = CaseRef(revision, outcome.name, at, case.index)
                bottlenecks.append(
                    {"question": outcome.name, "ref": ref.view(), **view}
                )
        observation = question.get("observation")
        if not observation:
            continue
        (answer,) = observation["document"]["answers"]
        for index, study in enumerate(answer["result"]["studies"]):
            timed = "runs" in study
            for i in range(len(study["runs" if timed else "cases"])):
                ref = CaseRef(revision, question["name"], index, i, timed)
                entry = (
                    _timed(ref, study)
                    if timed
                    else _static(answer, observation, ref, study)
                )
                if entry.causes:
                    expand = failure_groups.expands(entry.study)
                    sampled = (
                        {
                            object_key(cause)
                            for cause in study["runs"][i]["case"]["causes"]
                        }
                        if timed and expand
                        else None
                    )
                    entry = replace(
                        entry,
                        group_keys=tuple(
                            failure_groups.add(
                                cause,
                                expand=expand
                                and (sampled is None or object_key(cause) in sampled),
                            )
                            for cause in entry.causes
                        ),
                    )
                observations.append(entry)
                if demands is not None and not timed:
                    demands[demand_address(ref.question, index, i)] = [
                        answer["rate_unit"],
                        answer["q"],
                        demand_units(study["cases"][i]),
                    ]
    return ScreenRow(
        doc["row"],
        doc["coordinates"],
        revision,
        run.status,
        issues,
        run.warnings,
        tuple(run),
        tuple(observations),
        summarize_cost(run),
        None
        if run.model is None
        else int(cast("FlagColumn", run.model.nodes.column("is_leaf")).values.sum()),
        screen_source_fact(run),
        plan_readings(run, report or {}),
        demands,
        failure_groups.groups,
        failure_kind_facts(run.model),
        screen_record_identity(run),
        bottlenecks,
        capacity_facts(run, report or {}),
        loss_facts(run, report or {}),
    )


def _pack_failure_groups(groups: Object) -> tuple[Object, list[list[str]]]:
    index: dict[tuple[str, ...], int] = {}
    packed: Object = {}
    for key, group in groups.items():
        packed[key] = {
            **group,
            "wires": [
                index.setdefault(wire, len(index))
                for identity in group["wires"]
                for wire in (tuple(identity),)
            ],
        }
    return packed, [list(wire) for wire in index]


def unpack_failure_group(group: Object, wires: Sequence[list[str]]) -> Object:
    return {**group, "wires": [wires[index] for index in group["wires"]]}


def pack_summary(row: ScreenRow) -> Object:
    """Transport a compact summary from the record reader to a screen worker."""
    groups, wires = _pack_failure_groups(row.failure_groups)
    return dict(
        row=row.row,
        coordinates=row.coordinates,
        revision=row.revision,
        status=row.status,
        issues=row.issues,
        warnings=list(row.warnings),
        questions=list(row.questions),
        nodes=row.nodes,
        source=row.source,
        identity=row.identity,
        plan_readings=row.plan_readings,
        demand_readings=row.demand_readings,
        failure_groups=groups,
        failure_wires=wires,
        failure_kind_facts=row.failure_kind_facts,
        bottlenecks=row.bottlenecks,
        capacity=row.capacity,
        draw_losses=row.draw_losses,
        observations=[
            dict(
                ref=[
                    entry.ref.record_revision,
                    entry.ref.question,
                    entry.ref.study_index,
                    entry.ref.index,
                    entry.ref.timed,
                ],
                study=entry.study,
                state=entry.state,
                weight_kind=entry.weight_kind,
                weight=str(entry.weight),
                readings={
                    key: [
                        None if item.value is None else str(item.value),
                        item.unit,
                        item.reason,
                        *([] if item.horizon is None else [item.horizon]),
                    ]
                    for key, item in entry.readings.items()
                },
                healthy=entry.healthy,
                causes=list(entry.causes),
                basis=entry.basis,
                failure=entry.failure,
                has_loads=entry.has_loads,
                **({"group_keys": list(entry.group_keys)} if entry.group_keys else {}),
                cause_weights=None
                if entry.cause_weights is None
                else [(index, str(weight)) for index, weight in entry.cause_weights],
            )
            for entry in row.observations
        ],
        cost=None
        if row.cost is None
        else {
            "totals": {key: str(value) for key, value in row.cost["totals"].items()},
            "parts": [
                {**part, "capex": str(part["capex"]), "power": str(part["power"])}
                for part in row.cost["parts"]
            ],
        },
    )


_SUMMARY_FIELDS = {item.name for item in fields(ScreenRow)} | {"failure_wires"}
_OBSERVATION_FIELDS = {item.name for item in fields(Observation)} - {"group_keys"}


def valid_inputs(identity: Object) -> bool:
    from .run_record import _valid_written_path

    inputs = identity.get("inputs")
    return isinstance(inputs, list) and all(
        isinstance(fact, dict)
        and {"kind", "path", "sha256"} <= fact.keys()
        and _valid_written_path(fact, study=identity["kind"] == "study")
        for fact in inputs
    )


def complete_summary(row: Object) -> bool:
    """Check the transport before a cache hit or a partial projection can hide omissions."""
    if not _SUMMARY_FIELDS <= row.keys():
        return False
    identity = row["identity"]
    if (
        not isinstance(identity, dict)
        or not {"kind", "inputs", "model", "questions"} <= identity.keys()
        or not valid_inputs(identity)
    ):
        return False
    source = row["source"]
    kind = identity["kind"]
    if source is None:
        if kind != "standalone":
            return False
    elif (
        not isinstance(source, dict)
        or kind not in ("study", "model")
        or source.get("kind") != kind
    ):
        return False
    return (
        isinstance(row["row"], str)
        and isinstance(row["failure_wires"], list)
        and isinstance(row["observations"], list)
        and all(
            isinstance(item, dict)
            and _OBSERVATION_FIELDS <= item.keys()
            and isinstance(item["has_loads"], bool)
            for item in row["observations"]
        )
    )


def unpack_summary(row: Object, *, group: str | None = None) -> ScreenRow:
    """Restore exact arithmetic from the record reader's summary transport."""
    from ._screen_study import ScreenRecordConflict

    # The workspace can assign a revision to a rejected file even though
    # there is no checked record to summarize.
    if (
        "identity" in row
        and row["identity"] is None
        and row["status"] == "refused"
        and row["observations"] == []
    ):
        return ScreenRow(
            row["row"],
            row["coordinates"],
            row["revision"],
            row["status"],
            row["issues"],
            tuple(row["warnings"]),
            tuple(row["questions"]),
            (),
        )
    if not complete_summary(row):
        raise ScreenRecordConflict(
            f"Summary for {row.get('row')!r} is incomplete. "
            "Reread the .run.json record to regenerate the summary."
        )
    fraction = cache(Fraction)
    wires = row["failure_wires"]
    groups = row["failure_groups"]
    if group is not None:
        groups = {group: groups[group]} if group in groups else {}
    groups = {key: unpack_failure_group(value, wires) for key, value in groups.items()}
    return ScreenRow(
        row["row"],
        row["coordinates"],
        row["revision"],
        row["status"],
        row["issues"],
        tuple(row["warnings"]),
        tuple(row["questions"]),
        tuple(
            Observation(
                CaseRef(*item["ref"]),
                item["study"],
                item["state"],
                item["weight_kind"],
                fraction(item["weight"] if group is None else "0"),
                {}
                if group is not None
                else {
                    key: Reading(
                        None if value is None else fraction(value),
                        tuple(unit) if isinstance(unit, list) else unit,
                        reason,
                        *horizon,
                    )
                    for key, (value, unit, reason, *horizon) in item["readings"].items()
                },
                item["healthy"],
                tuple(item["causes"]) if group is None else (),
                None
                if group is not None or item["cause_weights"] is None
                else tuple(
                    (tuple(indices), fraction(weight))
                    for indices, weight in item["cause_weights"]
                ),
                item["basis"],
                item["failure"],
                item["has_loads"],
                tuple(item.get("group_keys", ())),
            )
            for item in row["observations"]
        ),
        None
        if group is not None or row["cost"] is None
        else {
            "totals": {
                key: fraction(value) for key, value in row["cost"]["totals"].items()
            },
            "parts": [
                {
                    **part,
                    "capex": fraction(part["capex"]),
                    "power": fraction(part["power"]),
                }
                for part in row["cost"]["parts"]
            ],
        },
        row["nodes"],
        row["source"],
        row["plan_readings"],
        row["demand_readings"],
        groups,
        {path: tuple(fact) for path, fact in row["failure_kind_facts"].items()},
        row["identity"],
        [] if group is not None else row["bottlenecks"],
        None if group is not None else row["capacity"],
        [] if group is not None else row["draw_losses"],
    )
