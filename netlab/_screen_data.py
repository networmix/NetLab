"""Small working sets for study screens built from checked run revisions."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from fractions import Fraction
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypedDict, cast

from ._combined import PartReading, ReadingGap
from ._comparison import (
    ScalarReading,
    curve_facts,
    pack_scalar,
    scalar_facts,
    unpack_scalar,
)
from ._demand_columns import column_reader, demand_column
from ._run_course import NEEDS_DELIVERY, NEEDS_RECOVERY
from ._scale_stop import scale_message, scale_stop
from ._screen_groups import FailureGroups, failure_kind_facts, object_key
from ._time_failures import time_causes
from .metrics.model import _case_paths, _published
from .metrics.path_stretch import case_p99
from .metrics.time import _covered_loss
from .results import Quantity, Run, _cause_weights, _causes_known, _takes_nothing

if TYPE_CHECKING:
    from netlab_model import FlagColumn, Model

    from ._failure_list import Loss
    from .results import Case, TimeRun

Object = dict[str, Any]
Unit = str | tuple[str, str] | None

METRICS = {
    "delivery": "Delivery",
    "p99": "Path stretch p99",
    "loss": "Loss",
    "scale": "Scale",
}
DISPLAY = {"delivery": "percent", "p99": "ratio", "scale": "ratio"}


_INAPPLICABLE_READINGS = {
    "replay-loss",
    "closed-link",
    "zero-healthy-delivery",
    "placement-unavailable",
    "inapplicable",
}
_UNRECORDED_READINGS = {
    "not-recorded",
    "path-costs-unpublished",
    "path-costs-incomplete",
    "equipment-prices-unavailable",
}


_NOT_REACHED = "Not reached"
_NOT_RECORDED = "Not recorded"
_NO_TRAFFIC = "No traffic"
_NOT_CALCULATED = "Not calculated"
_NOT_COMPARED = "Not compared"


class ScreenReason(TypedDict):
    """A screen's reason code, short state, and explanation."""

    reason: str
    state: str
    message: str


_READING_REASONS = {
    "path-costs-incomplete": (
        _NOT_RECORDED,
        "The record lacks path costs or reference paths for some delivered traffic.",
    ),
    "inapplicable": (
        "Not applicable",
        "This reading does not apply to the selected cases.",
    ),
    "readings-unavailable": (
        "Not available",
        "The selected cases lack readings for different reasons.",
    ),
    "path-costs-unpublished": (
        _NOT_RECORDED,
        "The record does not contain reference path costs.",
    ),
    "no-delivered-paths": ("No delivered paths", "No traffic reached a destination."),
    "no-offered-traffic": (_NO_TRAFFIC, "No traffic was offered."),
    "incomplete-horizon": (
        _NOT_REACHED,
        "The run does not cover the full horizon.",
    ),
    "did-not-converge": (_NOT_REACHED, "The network did not converge."),
    "no-route-changed": ("No route changed", "No route changed."),
    "no-time-elapsed": ("No time elapsed", "No time elapsed before convergence."),
    "no-time-after-convergence": (
        "No interval",
        "There is no interval after convergence.",
    ),
    "different-case-readings": (
        "Different readings",
        "This reading differs among the cases in this row.",
    ),
    "different-horizons": ("Different horizons", "The runs cover different horizons."),
    "no-common-points": (
        "No common points",
        "No point has a reading for every measured variant.",
    ),
    "not-recorded": (
        _NOT_RECORDED,
        "The selected records do not contain this reading.",
    ),
    "routes-not-recorded": (_NOT_RECORDED, f"{NEEDS_RECOVERY}."),
    "routes-not-simulated": (
        "Not simulated",
        "Forwarding tables come from a loss_over_time question with the same failure.",
    ),
    "loss-places-of-placement": (
        _NOT_RECORDED,
        "A placement does not say where traffic is lost. A loss_over_time question "
        "that keeps its link loads does.",
    ),
    "loss-places-not-recorded": (
        _NOT_RECORDED,
        "Where traffic is lost is recorded with the link loads over time, which this "
        "run did not keep.",
    ),
    "closed-link": (
        "Not applicable",
        "Utilization is undefined at zero open capacity.",
    ),
    "mixed-units": ("Different units", "The readings use different units."),
    "different-units": ("Different units", "The readings use different units."),
    "placement-unavailable": (_NOT_CALCULATED, "This case has no measured placement."),
    "solver-refused": (
        _NOT_CALCULATED,
        "The solver did not return a measurement for this case.",
    ),
    "no-weight": ("No weighted draws", "The selection has no weighted draws."),
    "threshold-undecided": (
        "Undecided",
        "The recorded values do not settle the threshold.",
    ),
    "no-measured-draws": (
        "No measured draws",
        "No weighted draws have the required measurements.",
    ),
    "question-unanswered": ("Not answered", "This question has no recorded answer."),
    "loss-volume-unmeasured": (
        "Not recorded",
        "The exact lost volume is unknown for this share of cases.",
    ),
    "failure-share-unrecorded": (
        _NOT_RECORDED,
        "The available readings do not establish this share.",
    ),
    "series-unmeasured": (
        "No values",
        "This share of cases has no measured value.",
    ),
    "loss-unavailable": (
        _NOT_RECORDED,
        "Loss over the measured window is unavailable.",
    ),
    "equipment-prices-unavailable": (
        _NOT_RECORDED,
        "This run has no published equipment prices.",
    ),
    "cause-weights-unpublished": (
        _NOT_RECORDED,
        "These records do not give the weights of each combination of causes.",
    ),
    "mixed-weight-kinds": (
        "Different weight kinds",
        "This selection contains both exact probabilities and counts of draws.",
    ),
    "replay-loss": (
        "Not applicable",
        "A replay reports admitted, unadmitted and dropped rates.",
    ),
    "scale-no-demand": (_NO_TRAFFIC, None),
    "scale-unbounded": ("Unbounded", None),
    "no-feasible-scale": ("No feasible scale", None),
    "scale-offer-range": ("Offer beyond range", None),
    "reading-unavailable": (
        "Not available",
        "The selected records do not give this reading.",
    ),
    "healthy-delivery-unavailable": (
        _NOT_RECORDED,
        "The selected records do not give the delivery without failures.",
    ),
    "zero-healthy-delivery": (
        "Not applicable",
        "The rate cannot be normalized by a delivery of zero without failures.",
    ),
    "choose-failure-kinds": (
        "No values",
        "No measured draws match this failure selection.",
    ),
    "placement-required": (
        "Not applicable",
        "Demand summaries need static placement results.",
    ),
    "table:readings-unavailable": (
        _NOT_RECORDED,
        "No recorded readings for this selection.",
    ),
    "record-pending": ("Not recorded", "The record has not been published yet."),
    "record-unavailable": ("Not recorded", "Published record is unavailable."),
    "record-refused": ("Refused", "The run was refused."),
    "record-incomplete": ("Incomplete run", "The record lacks a completed result."),
    "loads-unpublished": (
        _NOT_CALCULATED,
        "Link loads can be recomputed for this case.",
    ),
    "loads-calculation-failed": (
        _NOT_CALCULATED,
        "The calculation did not give link loads.",
    ),
    "case-has-no-result": (
        _NOT_CALCULATED,
        "Link loads are not available: this case has no result.",
    ),
    "given-forwarding-table": (
        "Not applicable",
        "Link loads are not available for a given forwarding table.",
    ),
    "case-has-no-placement": (
        _NOT_CALCULATED,
        "Link loads are unavailable because this case has no computed placement.",
    ),
    "time-loads-unavailable": (
        _NOT_RECORDED,
        "The selected time window has no recorded link loads.",
    ),
    "zero_capacity": (
        "Not applicable",
        "Utilization is undefined at zero open capacity.",
    ),
    "loads:not_requested": (
        _NOT_RECORDED,
        "Link loads were not requested for this run.",
    ),
    "loads:size_limit": (
        _NOT_RECORDED,
        "Link loads exceeded the recording size limit.",
    ),
    "loads:unknown": (_NOT_RECORDED, "Link loads were not recorded for this run."),
    "loads:not_selected": (
        _NOT_RECORDED,
        "This direction is outside the recorded load scope.",
    ),
    "comparison:mixed-weight-kinds": (
        _NOT_COMPARED,
        "Compare chance and draw counts separately.",
    ),
    "comparison:no-planned-pairs": (
        _NOT_COMPARED,
        "No rows match the baseline coordinates.",
    ),
    "comparison:reading-unavailable": (
        _NOT_COMPARED,
        "A paired reading is unavailable.",
    ),
    "comparison:different-units": (
        _NOT_COMPARED,
        "Paired readings have different units.",
    ),
    "comparison:different-horizons": (
        _NOT_COMPARED,
        "Paired readings cover different horizons.",
    ),
    "comparison:different-weight-kinds": (
        _NOT_COMPARED,
        "Paired readings use different kinds of weight.",
    ),
    "comparison:ratio-undefined": (
        _NOT_COMPARED,
        "The ratio needs two positive readings.",
    ),
    "comparison:no-usable-pairs": (
        _NOT_COMPARED,
        "No planned pairs have comparable readings.",
    ),
    "comparison:missing-pairs": (
        "Partial comparison",
        "Some planned pairs are unavailable.",
    ),
    "study-readings:no-usable-pairs": (
        "Readings not compared",
        "No planned pairs have comparable readings.",
    ),
    "study-readings:missing-pairs": (
        "Readings partly compared",
        "Some planned pairs are unavailable.",
    ),
    "comparison:comparison-unavailable": (
        _NOT_COMPARED,
        "The paired comparison could not be calculated.",
    ),
    "comparison:unpaired": (
        "Unpaired point",
        "Another variant has no value at this point",
    ),
    "comparison:network-unavailable": (
        _NOT_COMPARED,
        "These networks could not be compared.",
    ),
    "record-foreign": (
        "Different record",
        "The record is not the one that the study saved",
    ),
    "record-missing": ("Record missing", "Record not found"),
    "record-not-published": ("Not finished", "The record has no publication receipt."),
    "record-damaged": ("Unreadable record", "The record cannot be read."),
    "record-reading": ("Reading…", "The published record is still being read."),
    "run-refused": ("Run refused", "The run was refused."),
    "run-timeout": ("Run timed out", "The run timed out."),
    "run-failed": ("Run failed", "The run failed."),
    "question-refused": ("Question refused", "The question was refused."),
    "delivery-not-recorded": (
        _NOT_RECORDED,
        f"{NEEDS_DELIVERY}.",
    ),
    "stopped": (_NOT_REACHED, "Not reached before the end of the run."),
    "not_reached": (_NOT_REACHED, "Not reached before the end of the run."),
    "calculation_failed": (_NOT_CALCULATED, "The calculation gave no result."),
    "no_traffic": (_NO_TRAFFIC, "No traffic was offered."),
    "no_change": ("No route changed", "No route changed."),
    "no_delay": ("No time elapsed", "No time elapsed."),
    "no_time": ("No interval", "There is no time before the next event."),
    "not_in_interval": (
        "Outside interval",
        "This is not in the interval that is shown.",
    ),
    "interrupted": ("Interrupted", "Interrupted by the next event."),
    "not_recorded": (
        _NOT_RECORDED,
        "The selected records do not contain this reading.",
    ),
    "not_run": ("Not simulated", "This was not simulated."),
}


def _reading_reason(
    reason: str, *, scope: str | None = None, message: str | None = None
) -> ScreenReason:
    key = f"{scope}:{reason}" if scope else reason
    try:
        state, explanation = _READING_REASONS[key]
    except KeyError:
        raise ValueError(f"Unknown screen reason: {key!r}") from None
    said = message or explanation or scale_message(reason)
    assert said is not None, f"Screen reason {key!r} lacks an explanation"
    return {"reason": reason, "state": state, "message": said}


def _gap_reason(kind: str, reason: str | None) -> ScreenReason:
    detail = _reading_reason(kind)
    if not reason:
        return detail
    if kind == "not_recorded" and reason == "mixed-units":
        return _reading_reason(reason)
    if reason in _READING_REASONS:
        detail["message"] = _reading_reason(reason)["message"]
    elif kind == "stopped":
        detail["message"] = (
            f"{detail['message'].removesuffix('.')}: {reason.replace('_', ' ')}."
        )
    else:
        suffix = "" if reason.endswith((".", "!", "?")) else "."
        detail["message"] = reason[0].upper() + reason[1:] + suffix
    return detail


# Terminal and CSV captions predate the screen states.
_PRINTED_REASONS = {
    "routes-not-recorded": NEEDS_RECOVERY,
    "did-not-converge": "Did not converge",
    "no-route-changed": "No route changed",
    "no-time-elapsed": "No time elapsed",
    "no-time-after-convergence": "No interval after convergence",
    "not-recorded": "Not recorded",
    "different-units": "The selected records do not give this reading.",
    "healthy-delivery-unavailable": "The selected records do not give this reading.",
    "zero-healthy-delivery": "The selected records do not give this reading.",
}


def _stop_reason(reason: str) -> ScreenReason:
    return {**_gap_reason("stopped", reason), "reason": reason}


def _reading_message(reason: str) -> str:
    return _PRINTED_REASONS.get(reason) or _reading_reason(reason)["message"]


@dataclass(frozen=True, slots=True)
class Coverage:
    used: int
    total: int
    kind: Literal["case", "row"]

    @property
    def complete(self) -> bool:
        return self.used == self.total

    @property
    def label(self) -> str:
        noun = self.kind if self.total == 1 else self.kind + "s"
        status = "answered" if self.kind == "case" else "recorded"
        return f"{self.used} of {self.total} {noun} {status}"

    def view(self) -> Object:
        return {"used": self.used, "total": self.total, "label": self.label}


@dataclass(frozen=True, slots=True)
class Reading:
    value: Fraction | None
    unit: Unit = None
    reason: str | None = None
    # The time that a total over a run covers, such as "300 s".
    horizon: str | None = None
    recording: tuple[int, int] | None = None
    evidence: str | None = None
    omissions: tuple[tuple[str, int], ...] = ()
    # A scale of a search is written with the digits that tell it from the next probe.
    digits: int | None = None
    recording_unit: Literal["runs"] | None = None
    coverage: Coverage | None = None
    bound: Literal["at_least"] | None = None

    @property
    def inapplicable(self) -> bool:
        return self.reason in _INAPPLICABLE_READINGS

    def recording_label(self) -> str | None:
        if self.recording is None:
            return None
        recorded, total = self.recording
        if self.recording_unit == "runs":
            return f"{recorded} of {total} {'run' if total == 1 else 'runs'}"
        ending = (
            "recorded"
            if all(reason in _UNRECORDED_READINGS for reason, _ in self.omissions)
            else "case"
            if total == 1
            else "cases"
        )
        return f"{recorded} of {total} {ending}"

    def omission_message(self) -> str | None:
        if self.omissions:
            return " ".join(
                f"{_reading_message(reason).rstrip('.')} ({count} "
                f"{'case' if count == 1 else 'cases'})."
                for reason, count in self.omissions
            )
        if (
            self.value is None
            and self.reason is not None
            and self.reason not in {"not-recorded", "mixed-units"}
            and not self.inapplicable
        ):
            return _reading_message(self.reason)
        return None

    def view(self) -> Object:
        from .views import _exact, _replay_loss

        if self.reason == "replay-loss":
            return _replay_loss()

        result: Object
        if self.value is not None:
            result = _exact(self.value, self.unit)
            if self.digits is not None:
                from ._view_summary import scale_quantity

                result = scale_quantity(self.value, self.digits)
        else:
            reason = self.reason or "reading-unavailable"
            result = {"status": "unavailable", **_reading_reason(reason)}
        if self.recording is not None:
            recorded, total = self.recording
            recording: Object = {"recorded": recorded, "total": total}
            if self.omissions or self.recording_unit:
                recording["label"] = self.recording_label()
            if self.omissions:
                recording.update(
                    message=self.omission_message(),
                    reasons=dict(self.omissions),
                    omissions=[
                        {**_reading_reason(reason), "count": count}
                        for reason, count in self.omissions
                    ],
                )
            result["recording"] = recording
        if self.coverage is not None:
            result["coverage"] = self.coverage.view()
        if self.bound is not None and self.value is not None:
            result["bound"] = self.bound
        if self.evidence is not None:
            result["evidence"] = self.evidence
        return result


def runs_view(used: int, planned: int) -> Object:
    """Over how many of its planned runs a number stands.

    Every number of the screens that several runs give together has this as ``runs``,
    counted where the number is computed. It can change while more runs are ready.
    """
    return {"used": used, "planned": planned}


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
    # Whether a run of the same study follows several events in place of one failure.
    several_events: bool = False
    time_gap: ReadingGap | None = None
    in_time: str | None = None

    @property
    def time_stop(self) -> Object | None:
        return None if self.time_gap is None else self.time_gap.view()


def _read_time_gap(value: Object | None) -> ReadingGap | None:
    """Restore the gap packed with a checked time observation."""
    if value is None:
        return None

    from netlab_model import read_fraction

    def time(key: str) -> Quantity:
        item = value[key]
        return Quantity(read_fraction(item["exact"]), item["unit"])

    covered = (time("start"), time("end")) if value["start"] is not None else None
    horizon = time("horizon") if value["horizon"] is not None else None
    return ReadingGap("stopped", value["reason"], covered, horizon)


def time_part(row: Observation, key: str) -> tuple[PartReading, str | None]:
    """The known amount of a time observation, with its missing context."""
    gap = row.time_gap
    item = row.readings.get("recorded_loss" if gap and key == "loss" else key)
    if key == "loss_after" and item and item.reason != "incomplete-horizon":
        gap = None  # A placement gives it, so it does not matter where the run stopped.
    offered = row.readings.get("loss_share")
    if key != "convergence" and offered and offered.reason == "no-offered-traffic":
        return PartReading(None, ReadingGap("no_traffic")), "no-offered-traffic"
    if item is not None and item.value is not None:
        value = item.value if item.unit is None else Quantity(item.value, item.unit)
        return PartReading(value, gap), None
    if gap is not None:
        return PartReading(None, gap), None
    reason = item.reason if item and item.reason else "not-recorded"
    if reason == "no-time-after-convergence":
        gap = ReadingGap("no_time")
    elif reason == "no-route-changed":
        gap = ReadingGap("no_change")
    elif reason == "no-time-elapsed":
        gap = ReadingGap("no_delay")
    elif reason == "no-offered-traffic":
        gap = ReadingGap("no_traffic")
    elif reason == "did-not-converge":
        gap = ReadingGap("not_reached", reason)
    else:
        gap = ReadingGap(
            "not_recorded", NEEDS_RECOVERY if reason == "routes-not-recorded" else None
        )
    return PartReading(None, gap), reason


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
    scalars: Mapping[str, ScalarReading] = field(default_factory=dict)
    availability: list[list[float]] | None = None
    unread: str | None = None
    question_facts: Object = field(default_factory=dict)
    question_inventory: Object = field(default_factory=dict)
    model_digest: str | None = None


def screen_source_fact(run: Run) -> Object | None:
    inputs = run.input_files
    for kind in ("study", "model"):
        for fact in inputs:
            if fact["kind"] == kind:
                return {"kind": kind, "path": fact["path"], "sha256": fact["sha256"]}
    if run.content_sha256 is not None and (study := _published(run).get("study")):
        return {"kind": "study", "path": study["path"], "sha256": study["sha256"]}
    return None


def record_notice(run: Run) -> Object | None:
    """The recorded execution status or a model that truly has no questions."""
    from .views import issues_view

    model = run.model
    no_questions = (
        run.status == "completed"
        and model is not None
        and not model.questions.addresses
    )
    if run.status == "completed" and not no_questions:
        return None
    source = next(
        (
            fact["path"]
            for kind in ("model", "recipe")
            for fact in run.input_files
            if fact["kind"] == kind
        ),
        None,
    )
    if source is None and (named := _published(run).get("source")):
        source = named["name"]
    return {
        "status": run.status,
        "empty": model is None or not len(run),
        "no_questions": no_questions,
        "issues": issues_view(run.issues),
        "source": source,
    }


def screen_record_identity(run: Run) -> Object:
    """Read from a record what decides whether it can join others in one study."""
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


def record_header(run: Run) -> Object:
    """What a workspace says of a record before it shows its answers."""
    return {
        "row": run.row,
        "status": run.status,
        "content_sha256": run.content_sha256,
        "coordinates": run.coordinates,
        "source": screen_source_fact(run),
        "identity": screen_record_identity(run),
        "timed": any(
            study.runs for answer in run.values() for study in answer.time_studies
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
    return object_key([question, study, case])


def demand_units(study: Object) -> Callable[[Object], tuple[tuple[Any, ...], ...]]:
    """Read the ends, the offer and the delivery of each demand of a study's cases.

    Cases with the same delivery share the result, so nothing in it can be changed. A replay does not say between which ends its demands go.
    """
    endpoints: dict[str, tuple[set[str], set[str]]] = defaultdict(
        lambda: (set(), set())
    )
    for leaf in study["registry"]["leaves"] if "registry" in study else ():
        left, right = endpoints[leaf["demand"]]
        left.update(leaf["sources"])
        right.update(leaf["destinations"])
    ends = {
        name: tuple(", ".join(sorted(side)) for side in sides)
        for name, sides in endpoints.items()
    }
    named: Sequence[str] | None = None
    sides: list[tuple[str, ...]] = []

    def units(
        names: Sequence[str], offered: Sequence[int], delivered: Sequence[int]
    ) -> tuple[tuple[Any, ...], ...]:
        nonlocal named, sides
        if names is not named:
            found = [ends.get(name, ("", "")) for name in names]
            named, sides = names, [tuple(side) for side in zip(*found, strict=False)]
        return tuple(zip(names, *sides, offered, delivered, strict=True))

    read = column_reader(study, units, "offered", "delivered")
    return lambda case: () if "demands" not in case else read(case)


def _p99(
    case: Object, references: Sequence[int | None] | None, delivered: int
) -> Reading:
    if not delivered:
        return Reading(None, reason="no-delivered-paths")
    if references is None:
        return Reading(None, reason="path-costs-unpublished")
    shortest: dict[Hashable, int] = {
        leaf: cost for leaf, cost in enumerate(references) if cost
    }
    try:
        value = case_p99(_case_paths(case), shortest)
    except ValueError:
        return Reading(None, reason="path-costs-incomplete")
    return Reading(value, reason="path-costs-incomplete" if value is None else None)


def _scale(case: Object, selected: Case) -> Reading:
    from netlab_model import read_fraction

    from ._bottleneck import refused_scale
    from ._view_summary import scale_digits

    if case["scale"] is None:
        return Reading(None, reason=scale_stop(selected))
    scale = read_fraction(case["scale"])
    refused = refused_scale(case["history"], scale)
    return Reading(scale, digits=scale_digits(scale, refused))


def _case_in_time(answer: Object, case: Object) -> str | None:
    """The exact or bounded rate within each recorded delay limit."""
    from netlab_model import fraction_text, read_fraction

    from ._view_summary import _in_time_text

    readings = case.get("delay_within")
    if not readings:
        return None
    unit, quantum = answer["rate_unit"], read_fraction(answer["q"])
    result = answer["result"]
    lines = []
    for group, limit in zip(readings, result["delay_bounds"], strict=True):
        if "within" not in group:
            continue
        count = group["within"]
        if isinstance(count, (list, tuple)):
            lower, upper = count
            within = lower * quantum, upper * quantum
        else:
            within = count * quantum
        amount = _in_time_text(within, group["offered"] * quantum, unit)
        chosen = (
            f" for {', '.join(limit['demands'])}" if limit["key"] is not None else ""
        )
        limit_amount = fraction_text(read_fraction(limit["limit"]))
        lines.append(f"{amount}{chosen} within {limit_amount} {result['time_unit']}")
    return " · ".join(lines) or None


def _static(
    answer: Object,
    observation: Object,
    ref: CaseRef,
    study: Object,
    scale_case: Case | None,
) -> Observation:
    from netlab_model import read_fraction

    case = study["cases"][ref.index]
    weight_kind = "occurrences" if "occurrences" in case else "chance"
    weight = read_fraction(case[weight_kind])
    reading: dict[str, Reading] = {}
    if "demands" in case:
        offered = sum(demand_column(case, "offered"))
        delivered = sum(demand_column(case, "delivered"))
        reading = {
            "offered_rate": Reading(
                offered * read_fraction(answer["q"]), answer["rate_unit"]
            ),
            "delivered_rate": Reading(
                delivered * read_fraction(answer["q"]), answer["rate_unit"]
            ),
            "excused": Reading(
                sum(demand_column(case, "excused")) * read_fraction(answer["q"]),
                answer["rate_unit"],
            ),
            "path": Reading(None, answer["rate_unit"], reason="replay-loss")
            if answer["result"]["kind"] == "replay"
            else Reading(
                sum(demand_column(case, "lost_path")) * read_fraction(answer["q"]),
                answer["rate_unit"],
            ),
            "delivery": Reading(
                Fraction(delivered, offered) if offered else None,
                reason=None if offered else "no-offered-traffic",
            ),
            "loss": Reading(
                (offered - delivered) * read_fraction(answer["q"]), answer["rate_unit"]
            ),
            "p99": _p99(case, observation.get("reference_cost"), delivered),
        }
    if "scale" in case:
        assert scale_case is not None
        reading["scale"] = _scale(case, scale_case)
    has_loads = (
        isinstance(case["selected_loads"], list)
        if "selected_loads" in case
        else any("loads" in scope for scope in case.get("scopes", ()))
    )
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
        has_loads=has_loads,
        in_time=_case_in_time(answer, case),
    )


def _time_loss_share(row: Object, loss: Fraction | None) -> Reading:
    """A full-horizon loss and its own offered volume from the same record."""
    from netlab_model import read_fraction

    if loss is None:
        return Reading(None, reason="incomplete-horizon")
    if "delivery" not in row:
        return Reading(None, reason="not-recorded")
    coverage: dict[tuple[str, int], Fraction] = defaultdict(Fraction)
    offered = Fraction()
    for leaf in row["delivery"]:
        start, stop = map(read_fraction, leaf["interval"])
        duration = stop - start
        key = leaf["leaf"]["demand"], leaf["leaf"]["expansion"]
        coverage[key] += duration
        offered += duration * read_fraction(leaf["offered"])
    horizon = read_fraction(row["run"]["horizon"])
    roster = {
        (leaf["leaf"]["demand"], leaf["leaf"]["expansion"]) for leaf in row["loss"]
    }
    if any(coverage[key] != horizon for key in roster):
        return Reading(None, reason="incomplete-horizon")
    if not offered:
        return Reading(None, reason="no-offered-traffic")
    return Reading(loss / offered)


_CONVERGENCE_GAPS = {
    "no_change": "no-route-changed",
    "no_delay": "no-time-elapsed",
    "not_recorded": "routes-not-recorded",
}


def _convergence(part: PartReading) -> Reading:
    """The convergence time of a complete run, or why it has none."""
    if isinstance(part.value, Quantity) and part.gap is None:
        return Reading(part.value.amount, part.value.unit)
    kind = "" if part.gap is None else part.gap.kind
    return Reading(None, reason=_CONVERGENCE_GAPS.get(kind, "did-not-converge"))


def _timed(
    ref: CaseRef,
    study: Object,
    model: Model,
    timed: TimeRun,
    maintenance_plan: str | None,
    placed: Loss | None,
) -> Observation:
    from netlab_model import read_fraction

    from ._failure_list import Followed

    row = study["runs"][ref.index]
    run, case, context = row["run"], row["case"], row["context"]
    kind = "chance" if "chance" in case else "occurrences"
    weight = read_fraction(case["chance"] if kind == "chance" else case["count"])
    _, end = timed.covered
    gap = timed.gap
    full = gap is None
    reported_loss = _covered_loss(row)
    amount = reported_loss if full else None
    observed = {
        "loss": Reading(
            amount,
            (run["rate_unit"], run["time_unit"]),
            None
            if amount is not None
            else "not-recorded"
            if full
            else "incomplete-horizon",
            f"{run['horizon']} {run['time_unit']}",
        ),
        "loss_share": _time_loss_share(row, amount),
    }
    if (excused := timed.excused_volume) is not None:
        observed["excused_volume"] = Reading(
            excused.amount,
            excused.unit,
            reason=None if full else "incomplete-horizon",
            bound=None if full else "at_least",
        )
    if not full and reported_loss is not None:
        observed["recorded_loss"] = Reading(
            reported_loss, (run["rate_unit"], run["time_unit"])
        )
    plans = tuple(plan["plan"] for plan in row.get("tasks", ()))
    if maintenance_plan is None and len(plans) == 1:
        (maintenance_plan,) = plans
    if maintenance_plan in plans:
        from ._time_work import task_work, work_concurrency

        observed["max_concurrent"] = (
            Reading(
                read_fraction(
                    work_concurrency(
                        task
                        for task in task_work(row, model) or ()
                        if task.plan == maintenance_plan
                    )
                )
            )
            if full
            else Reading(None, reason="incomplete-horizon")
        )
    causes = time_causes(row)
    if weight:
        if not full:
            observed.update(
                dict.fromkeys(
                    (
                        "loss_during",
                        "loss_after",
                        "loss_simulated",
                        "loss_at_end",
                        "convergence",
                        "peak_loss",
                        "time_with_loss",
                    ),
                    Reading(None, reason="incomplete-horizon"),
                )
            )
        else:
            course = Followed(ref.question, ref.study_index, ref.index, timed)
            missing = Reading(None, reason="not-recorded")
            unsettled = Reading(None, reason="did-not-converge")
            simulated = (
                unsettled
                if course.settled is None
                else Reading(None, reason="no-time-after-convergence")
                if course.settled >= end.amount
                else missing
            )
            observed.update(
                loss_during=missing,
                loss_simulated=simulated,
                loss_at_end=missing,
                convergence=_convergence(course.convergence),
                peak_loss=missing,
                time_with_loss=missing,
            )
            if course.recorded:
                if (during := course.during) is not None:
                    stop = course.end if course.settled is None else course.settled
                    offered_during = any(
                        start < stop and traffic.offered
                        for start, _, traffic, _ in course.traffic
                    )
                    observed["loss_during"] = (
                        Reading(during.share)
                        if offered_during
                        else Reading(None, reason="no-offered-traffic")
                    )
                elif course.settled == course.start and course.traffic:
                    still = course.without_time.kind
                    observed["loss_during"] = Reading(
                        None, reason=_CONVERGENCE_GAPS[still]
                    )
                if (after := course.after) is not None and after.start != after.end:
                    observed["loss_simulated"] = (
                        Reading(after.share)
                        if after.offered
                        else Reading(None, reason="no-offered-traffic")
                    )
                if course.traffic and course.traffic[-1][1] == end.amount:
                    last = course.traffic[-1][2]
                    observed["loss_at_end"] = (
                        Reading(last.share)
                        if last.offered
                        else Reading(None, reason="no-offered-traffic")
                    )
                if course.traffic:
                    observed["peak_loss"] = Reading(
                        max(loss.lost for _, _, loss, _ in course.traffic),
                        run["rate_unit"],
                    )
                    observed["time_with_loss"] = Reading(
                        sum(
                            (
                                stop - start
                                for start, stop, loss, _ in course.traffic
                                if loss.lost
                            ),
                            Fraction(),
                        ),
                        run["time_unit"],
                    )
            elif amount == 0:
                observed["peak_loss"] = Reading(Fraction(0), run["rate_unit"])
                observed["time_with_loss"] = Reading(Fraction(0), run["time_unit"])
            else:
                from ._view_summary import loss_time

                measured = loss_time(timed)
                if measured and measured["kind"] == "all":
                    observed["time_with_loss"] = Reading(
                        read_fraction(measured["time"]["exact"]), run["time_unit"]
                    )
            observed["loss_after"] = observed["loss_simulated"]
        if placed is not None:
            # A placement of the same failure answers for the network after convergence,
            # also if the run stopped before.
            observed["loss_after"] = (
                Reading(placed.share)
                if placed.offered
                else Reading(None, reason="no-offered-traffic")
            )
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
        time_gap=gap,
    )


def summarize(run: Run, *, report: Mapping[str, Any] | None = None) -> ScreenRow:
    """Take the readings of the screens from a run, with the address of each case."""
    from ._added_capacity import capacity_facts
    from ._bottleneck import healthy_bottleneck
    from ._failure_list import gather, placed_losses
    from ._question_choice import written_questions
    from ._screen_claims import measured_readings, plan_readings
    from ._screen_cost import summarize_cost
    from ._screen_losses import loss_facts
    from ._screen_questions import question_facts
    from ._view_moment import steps
    from .views import issues_view

    doc = _published(run)
    revision = doc["content_sha256"]
    observations = []
    model = run.model
    failure_groups = FailureGroups(model)
    demands = {}
    bottlenecks = []
    measured, unread = measured_readings(run, report or {})
    kinds = {run[name].type for name in run if run[name].status == "answered"}
    lists = gather(run) if {"placement", "loss_over_time"} <= kinds else []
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
        if not observation or outcome is None or outcome._inner is None:
            continue
        answer = outcome._inner
        scales = iter(outcome.cases) if outcome.type == "max_scale" else iter(())
        for index, study in enumerate(answer["result"]["studies"]):
            timed = "runs" in study
            time_runs = run[question["name"]].time_studies[index].runs if timed else ()
            several = any(len(steps(each)) > 1 for each in time_runs)
            placed = placed_losses(lists, question["name"], index) if timed else {}
            units = None if timed else demand_units(study)
            for i in range(len(study["runs" if timed else "cases"])):
                ref = CaseRef(revision, question["name"], index, i, timed)
                if timed:
                    assert model is not None
                    entry = _timed(
                        ref,
                        study,
                        model,
                        time_runs[i],
                        (report or {}).get("maintenance_plan"),
                        placed.get(i),
                    )
                else:
                    entry = _static(answer, observation, ref, study, next(scales, None))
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
                observations.append(replace(entry, several_events=several))
                if units is not None:
                    demands[demand_address(ref.question, index, i)] = [
                        answer["rate_unit"],
                        answer["q"],
                        units(study["cases"][i]),
                    ]
    return ScreenRow(
        doc["row"],
        doc["coordinates"],
        revision,
        run.status,
        issues,
        run.warnings,
        written_questions(run),
        tuple(observations),
        summarize_cost(run),
        None
        if run.model is None
        else int(cast("FlagColumn", run.model.nodes.column("is_leaf")).values.sum()),
        screen_source_fact(run),
        plan_readings(measured, report or {}),
        demands,
        failure_groups.groups,
        failure_kind_facts(run.model),
        screen_record_identity(run),
        bottlenecks,
        capacity_facts(run, report or {}, classify_unasked=True),
        loss_facts(run, report or {}),
        {} if measured is None else scalar_facts(measured, report or {}),
        None if measured is None else curve_facts(measured),
        unread,
        *question_facts(run, report or {}, measured),
        (doc.get("provenance", {}).get("model") or {}).get("sha256"),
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


def _pack_demands(readings: Object | None) -> Object | None:
    """Write the demands of all cases by columns, each different column once.

    Most cases repeat the names, the ends and the offers of the others.
    """
    if readings is None:
        return None
    columns: dict[tuple[Any, ...], int] = {}
    # Cases with the same delivery share their rows.
    written: dict[int, list[int]] = {}
    cases = {}
    for key, (unit, quantum, demands) in readings.items():
        if id(demands) not in written:
            written[id(demands)] = [
                columns.setdefault(column, len(columns))
                for column in zip(*demands, strict=True)
            ]
        cases[key] = [unit, quantum, written[id(demands)]]
    return {"columns": [list(column) for column in columns], "cases": cases}


def _unpack_demands(packed: Object | None) -> Object | None:
    if packed is None:
        return None
    columns = packed["columns"]
    read: dict[tuple[int, ...], tuple[tuple[Any, ...], ...]] = {}
    cases = {}
    for key, (unit, quantum, places) in packed["cases"].items():
        rows = tuple(places)
        if rows not in read:
            read[rows] = tuple(zip(*(columns[place] for place in rows), strict=True))
        cases[key] = [unit, quantum, read[rows]]
    return cases


def pack_summary(row: ScreenRow) -> Object:
    """Write a summary as compact JSON data, for another process or for the cache."""
    from netlab_model import fraction_text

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
        demand_readings=_pack_demands(row.demand_readings),
        failure_groups=groups,
        failure_wires=wires,
        failure_kind_facts=row.failure_kind_facts,
        bottlenecks=row.bottlenecks,
        capacity=row.capacity,
        draw_losses=row.draw_losses,
        scalars={name: pack_scalar(item) for name, item in row.scalars.items()},
        availability=row.availability,
        unread=row.unread,
        question_facts=row.question_facts,
        question_inventory=row.question_inventory,
        model_digest=row.model_digest,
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
                weight=fraction_text(entry.weight),
                readings={
                    key: [
                        None if item.value is None else fraction_text(item.value),
                        item.unit,
                        item.reason,
                        *(
                            []
                            if item.horizon is None and item.digits is None
                            else [item.horizon, item.digits]
                        ),
                    ]
                    for key, item in entry.readings.items()
                },
                healthy=entry.healthy,
                causes=list(entry.causes),
                basis=entry.basis,
                failure=entry.failure,
                has_loads=entry.has_loads,
                **({"several_events": True} if entry.several_events else {}),
                **({"group_keys": list(entry.group_keys)} if entry.group_keys else {}),
                **({"in_time": entry.in_time} if entry.in_time is not None else {}),
                time_stop=entry.time_stop,
                cause_weights=None
                if entry.cause_weights is None
                else [
                    (index, fraction_text(weight))
                    for index, weight in entry.cause_weights
                ],
            )
            for entry in row.observations
        ],
        cost=None
        if row.cost is None
        else {
            "totals": {
                key: fraction_text(value) for key, value in row.cost["totals"].items()
            },
            "parts": [
                {
                    **part,
                    "capex": fraction_text(part["capex"]),
                    "power": fraction_text(part["power"]),
                    "components": {
                        name: {key: fraction_text(value) for key, value in own.items()}
                        for name, own in part.get("components", {}).items()
                    },
                }
                for part in row.cost["parts"]
            ],
        },
    )


_SUMMARY_FIELDS = {item.name for item in fields(ScreenRow)} | {"failure_wires"}
_OBSERVATION_FIELDS = (
    {item.name for item in fields(Observation)}
    - {"group_keys", "several_events", "time_gap", "in_time"}
) | {"time_stop"}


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
    """Whether a packed summary has all its fields, so that nothing is silently left out."""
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
    """Read a packed summary back, with its exact numbers."""
    from netlab_model import read_fraction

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
    fraction = cache(read_fraction)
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
                        horizon=rest[0] if rest else None,
                        digits=rest[1] if rest else None,
                    )
                    for key, (value, unit, reason, *rest) in item["readings"].items()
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
                item.get("several_events", False),
                _read_time_gap(item.get("time_stop")),
                item.get("in_time"),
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
                    "components": {
                        name: {key: fraction(value) for key, value in own.items()}
                        for name, own in part.get("components", {}).items()
                    },
                }
                for part in row["cost"]["parts"]
            ],
        },
        row["nodes"],
        row["source"],
        row["plan_readings"],
        _unpack_demands(row["demand_readings"]),
        groups,
        {path: tuple(fact) for path, fact in row["failure_kind_facts"].items()},
        row["identity"],
        [] if group is not None else row["bottlenecks"],
        None if group is not None else row["capacity"],
        [] if group is not None else row["draw_losses"],
        {}
        if group is not None
        else {name: unpack_scalar(item) for name, item in row["scalars"].items()},
        None if group is not None else row["availability"],
        row["unread"],
        {} if group is not None else row["question_facts"],
        {} if group is not None else row["question_inventory"],
        row["model_digest"],
    )
