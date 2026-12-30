"""Read scale, delivery, path cost and equipment data from published model jobs."""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from fractions import Fraction
from math import lcm
from typing import TYPE_CHECKING, Any

from .._demand_columns import demand_reader, demand_sums
from .._draws import draws_demand
from ..results import Quantity, _takes_nothing
from ..run_record import priced_totals
from .bandwidth import Availability, _availability
from .path_stretch import PathDraw, PathObservation, latency_stretch

if TYPE_CHECKING:
    from ..results import Case, CaseCause, Delay, Outcome, Run, _StateTask

BANDWIDTH_AVAILABILITY_VERSION = "3"


@dataclass(frozen=True)
class PlacementBandwidth:
    """Availability relative to the healthy delivery, which is given in ``rate_unit``."""

    healthy: Fraction
    rate_unit: str
    area: Fraction  # exact: from the recorded delivery units and case weights
    bandwidth_shares: dict[float | Fraction, float]
    draws: int | None


@dataclass(frozen=True)
class EquipmentTotals:
    """Exact priced totals of the equipment installed in the worker's model."""

    capex: Fraction
    power: Fraction


@dataclass(frozen=True, slots=True)
class StaticStudy:
    """One failure study in one maintenance state: its judged cases and the worst ones."""

    name: str | None
    seed: int | None
    iterations: int | None
    judged_cases: tuple[Case, ...]
    worst_scale_case: Case | None
    worst_delay_case: Case | None
    worst_delay: Delay | None
    _violations: tuple[dict[str, Any], ...] = field(repr=False)
    least_delay_share: Fraction | tuple[Fraction, Fraction] | None = None

    @property
    def state(self) -> tuple[_StateTask, ...]:
        return self.judged_cases[0].state

    @property
    def violations(self) -> tuple[dict[str, Any], ...]:
        return deepcopy(self._violations)

    @property
    def violated_cases(self) -> tuple[Case, ...]:
        """The distinct judged cases that broke one or more bounds."""
        indices = {row["case"] for row in self._violations}
        return tuple(case for case in self.judged_cases if case.index in indices)


@dataclass(frozen=True)
class WorstCase:
    """The judged case of a max_scale question with the least scale."""

    study: str | None
    state: list
    case: int
    causes: list[CaseCause]
    scale: Fraction | None  # None: no scale fits
    stop_reason: str


def _published(record: Run) -> dict:
    from ..results import Run

    if not isinstance(record, Run) or record._record is None:
        raise ValueError("A reading requires a published Run")
    return record._record


class _StudyChoice(ValueError):
    """A reading's study is unnamed among several, or its name selects no single one."""


def _study_index(
    question: str, names: Sequence[str | None], name: str | None, *, timed: bool = False
) -> int:
    """The position of the named study of an answered question.

    Without a name, the question must have one study. A name that studies in
    several maintenance states share selects none of them.
    """
    if name is None:
        if len(names) == 1:
            return 0
        listing = ", ".join(map(repr, names))
        raise _StudyChoice(
            f"Question {question!r} has studies {listing}; name the one to read"
        )
    matches = [i for i, candidate in enumerate(names) if candidate == name]
    if not matches:
        raise _StudyChoice(f"Question {question!r} has no study {name!r}")
    if len(matches) > 1:
        contexts = "tasks" if timed else "maintenance states"
        raise _StudyChoice(
            f"Question {question!r} has study {name!r} in several {contexts}; "
            "a reading takes one"
        )
    return matches[0]


def _outcome(record: Run, question: str, kind: str) -> Outcome:
    """Require a published question of the requested type, even if unanswered."""
    try:
        outcome = record[question]
    except KeyError as error:
        raise ValueError(f"The record has no question {question!r}") from error
    if outcome.type != kind:
        raise ValueError(f"Question {question!r} is not a {kind} question")
    return outcome


def _case_groups(cases: tuple[Case, ...]) -> Iterable[tuple[Case, ...]]:
    """Case indices restart at zero for each study, including each state."""
    start = 0
    for end, case in enumerate(cases):
        if end and case.index == 0:
            yield cases[start:end]
            start = end
    if cases:
        yield cases[start:]


def _scale_key(case: Case) -> tuple[bool, Fraction]:
    scale = case.scale
    return scale is not None, scale if scale is not None else Fraction(0)


def worst_scale_case(studies: Iterable[StaticStudy]) -> Case | None:
    """Select the limiting case in study order, with no fit ordered first."""
    return min(
        (case for study in studies if (case := study.worst_scale_case) is not None),
        key=_scale_key,
        default=None,
    )


def _worst_delay(
    cases: tuple[Case, ...],
) -> tuple[Case | None, Delay | None, Fraction | tuple[Fraction, Fraction] | None]:
    """Find the least share's bounds and the case proving its upper bound."""
    low = high = None
    witness = group = None
    for case in cases:
        if not case.has_delay_bounds or case.failure is not None:
            continue
        for delay in case.delay_within:
            share = delay.share
            if share is None:
                continue
            left, right = share if isinstance(share, tuple) else (share, share)
            low = left if low is None else min(low, left)
            if (
                high is None
                or right < high
                or (
                    right == high
                    and left == right
                    and group is not None
                    and isinstance(group.within, tuple)
                )
            ):
                high, witness, group = right, case, delay
    if low is None or high is None:
        return None, None, None
    return witness, group, low if low == high else (low, high)


def _static_studies(outcome: Outcome) -> tuple[StaticStudy, ...]:
    """Summarize checked or live cases using the same judgement and tie order."""
    violations = outcome.violations
    studies = []
    for cases in _case_groups(outcome.cases):
        first = cases[0]
        name, state = first.study, first.state
        judged = tuple(case for case in cases if case.index == 0 or case.weight > 0)
        scale = None
        if outcome.type == "max_scale":
            scale = min(
                (
                    case
                    for case in judged
                    if case.failure is None and case.stop_reason != "unbounded"
                ),
                key=_scale_key,
                default=None,
            )
        delay_case, delay, least = _worst_delay(judged)
        studies.append(
            StaticStudy(
                name,
                first.seed,
                first.iterations,
                judged,
                scale,
                delay_case,
                delay,
                tuple(
                    row
                    for row in violations
                    if row["study"] == name and row["state"] == state
                ),
                least,
            )
        )
    return tuple(studies)


def scale_worst_case(record: Run, question: str) -> WorstCase | None:
    """Read the judged case of a max_scale question with the least scale.

    A case where no scale fits is the least; a case where every multiple fits
    (stop reason ``unbounded``) sets no limit. The first study, then the first
    case, wins a tie. ``None`` means the row or the question has no answer.
    """
    _published(record)
    if record.status != "completed":
        return None
    outcome = _outcome(record, question, "max_scale")
    if outcome.status != "answered":
        return None
    worst = worst_scale_case(outcome.static_studies)
    if worst is None:
        return None
    return WorstCase(
        worst.study,
        [list(task) for task in worst.state],
        worst.index,
        list(worst.causes),
        worst.scale,
        worst.stop_reason,
    )


def max_scale_factor(record: Run, question: str) -> Fraction | None:
    """Read a maximum-scale answer: the smallest scale over its judged cases.

    ``None`` means the row or the question has no answer, or no scale fits.
    """
    worst = scale_worst_case(record, question)
    return None if worst is None else worst.scale


def equipment_totals(record: Run) -> EquipmentTotals:
    """Read the CAPEX and power (watts) of the equipment in a completed row's model.

    A row priced with ``price_equipment`` keeps the totals its worker wrote.
    Any other row is priced from its recorded model, by the same rule.
    """
    if record.status != "completed" or record.model is None:
        raise ValueError(f"Row {record.row!r} did not complete: {record.reason}")
    totals = (record._record or {}).get("provenance", {}).get("equipment_totals")
    if totals is not None:
        return EquipmentTotals(**priced_totals(totals))
    from netlab_model import model_cost

    cost = model_cost(record.model)
    return EquipmentTotals(Fraction(cost.capex), Fraction(cost.power))


def placement_bandwidth(
    record: Run,
    question: str,
    *,
    study: str | None = None,
    probabilities: Sequence[float | Fraction],
) -> PlacementBandwidth | None:
    """Read one placement study. Zero-weight cases do not affect availability.

    ``study`` names the failure study; without it, the question must have
    one study. ``probabilities`` are the levels whose bandwidth shares the
    reading reports, each in (0, 1]; an empty list or tuple omits the shares. ``None``
    means the row or the question has no answer, the study is the healthy
    reading alone, or it has no established availability.
    """
    if not isinstance(probabilities, (list, tuple)) or any(
        isinstance(level, bool)
        or not isinstance(level, (int, float, Fraction))
        or not 0 < level <= 1
        for level in probabilities
    ):
        raise ValueError("probabilities must be a sequence of levels in (0, 1]")
    _published(record)
    if record.status != "completed":
        return None
    outcome = _outcome(record, question, "placement")
    if outcome.status != "answered":
        return None
    answer = record._answers[outcome.name]
    index = _study_index(
        outcome.name, [item["name"] for item in answer["result"]["studies"]], study
    )
    cases = outcome._published_cases(index)
    try:
        curve, healthy, area, draws = _placement_availability(
            cases, curve=bool(probabilities)
        )
    except _UnavailableReading:
        return None
    assert outcome.rate_unit is not None
    return PlacementBandwidth(
        healthy,
        outcome.rate_unit,
        area,
        {} if curve is None else {p: curve.bw_at(p) for p in probabilities},
        draws,
    )


def _delivery_of(demands: Collection[str] | None) -> Callable[[Case], Fraction]:
    """Read a case's exact total delivered rate over these demands, or over all."""
    if demands is None:
        return lambda case: case._total("delivered")

    sums = demand_sums([demands])

    def total(
        unit: Fraction, names: Sequence[str], delivered: Sequence[int | Fraction]
    ) -> Fraction:
        return unit * sums(names, delivered)[0]

    return demand_reader(total, "delivered")


def _case_counts(study: dict) -> list[int]:
    """Draw counts, or exact chances on a common integer scale."""
    from netlab_model import read_fraction

    if study["kind"] == "drawn":
        return [case["occurrences"] for case in study["cases"]]
    exact = [read_fraction(case["chance"]) for case in study["cases"]]
    multiplier = lcm(*(chance.denominator for chance in exact))
    return [int(chance * multiplier) for chance in exact]


def _healthy(study: dict) -> dict:
    """A study's healthy reference: its first case, which takes nothing down."""
    healthy = study["cases"][0]
    if not _takes_nothing(study):
        raise ValueError("Placement study has no healthy reference")
    return healthy


class _UnavailableReading(ValueError):
    """A valid study without the evidence needed to establish a measurement."""


DRAWN_DEMAND = (
    "the demand is drawn: against the healthy delivery at the mean demand, a draw "
    "that asks for less would count as a loss. draw_losses compares each draw with "
    "its own offer"
)


def reference_name(reference: Case) -> str:
    """What an error calls the case that the others are compared with."""
    from .._view_summary import calm_label

    if reference.state:
        return f"network {calm_label(reference.state)}"
    return "control" if reference.kind == "placement" else "healthy reference"


def _healthy_delivery(reference: Case, demands: Collection[str] | None) -> Fraction:
    label = reference_name(reference)
    if not _takes_nothing(reference._study, reference.index):
        raise ValueError(f"Placement study has no {label}")
    label = label[0].upper() + label[1:]
    if reference.failure is not None:
        raise _UnavailableReading(f"{label} failed: {reference.failure.message}")
    healthy = _delivery_of(demands)(reference)
    if healthy <= 0:
        raise _UnavailableReading(f"{label} delivers no traffic")
    return healthy


def _weighted(cases: Sequence[Case]) -> Iterator[tuple[Case, Fraction]]:
    for case in cases:
        weight = Fraction(case.weight)
        if weight <= 0:
            continue
        if case.failure is not None:
            raise _UnavailableReading(
                f"Case {case.index} failed: {case.failure.message}"
            )
        yield case, weight


def _placement_availability(
    cases: Sequence[Case], *, curve: bool, demands: Collection[str] | None = None
) -> tuple[Availability | None, Fraction, Fraction, int | None]:
    """Reduce one event population against its separately measured reference."""
    reference = cases[0]
    if reference.study is None:
        raise _UnavailableReading("Availability requires a named failure study")
    healthy = _healthy_delivery(reference, demands)
    if draws_demand(reference):
        raise _UnavailableReading(DRAWN_DEMAND)
    total = Fraction(0)
    weighted = Fraction(0)
    multiplier = 1
    draws = []
    delivered = _delivery_of(demands)
    for case, weight in _weighted(cases):
        volume = healthy if case is reference else delivered(case)
        share = min(Fraction(1), volume / healthy)
        total += weight
        weighted += share * weight
        if curve:
            multiplier = lcm(multiplier, weight.denominator)
            draws.append((share, weight))
    if not total:
        raise _UnavailableReading("Failure study has no positively weighted cases")
    display = None
    if curve:
        display = _availability(
            (share, int(weight * multiplier)) for share, weight in draws
        )
    draw_count = int(total) if reference.weight_kind == "occurrences" else None
    return display, healthy, weighted / total, draw_count


def mean_delivery(cases: Sequence[Case]) -> Quantity:
    """The delivered rate averaged over the outcomes of one study by their weights.

    Availability times the healthy delivery is another number: availability caps
    each outcome at the healthy delivery, and a failure can move traffic to a
    path that carries more.
    """
    total = weighted = Fraction(0)
    for case, weight in _weighted(cases):
        total += weight
        weighted += weight * case._total("delivered")
    if not total:
        raise _UnavailableReading("Failure study has no positively weighted cases")
    return Quantity(weighted / total, cases[0].rate_unit)


_STRETCH = ("p50", "p95", "p99", "WES", "SLO_1_2", "SLO_1_5", "best_path_share")


def _case_paths(case: dict) -> list[PathObservation]:
    """Delivered units by physical path cost for each placement row, by row position."""
    paths = []
    for leaf, row in enumerate(case["rows"]):
        delivered = row["result"]["delivered_units"]
        report = row.get("cost_distribution")
        if report is None:
            if delivered:
                raise ValueError(
                    f"Case {case['index']}: row {leaf} delivers without path costs"
                )
            continue
        paths.extend(
            PathObservation(leaf, item["physical_path_cost"], item["delivered_units"])
            for item in report["bins"]
        )
    return paths


def _placement_latency(
    observation: dict, answer: dict, study: int, outputs: Collection[str]
) -> tuple[dict[str, float | None], str | None]:
    """Compare delivered path costs with healthy shortest paths, using case weights.

    Returns the values and, when some are unavailable, the reason.
    """
    if answer["result"]["kind"] != "placement":
        raise ValueError("Latency stretch reads a computed placement, not a replay")
    selected = answer["result"]["studies"][study]
    healthy = _healthy(selected)
    soft = selected["drained"]["soft"]
    if any(soft.values()):
        raise ValueError("Latency stretch is not established under a soft drain")
    references = observation.get("reference_cost")
    if missing := [
        name for name in ("cost_distribution", "reference_cost") if name not in outputs
    ]:
        raise ValueError(
            f"The record has no path costs (outputs {', '.join(missing)}). The solver "
            "keeps these only on request. Run the row again with the options from "
            "readings(report)"
        )
    if references is None:
        raise ValueError("The row kept no reference costs")
    # The record check gives one cost per placement row, in row order.
    shortest = {leaf: cost for leaf, cost in enumerate(references) if cost}
    draws = []
    for case, count in zip(selected["cases"], _case_counts(selected), strict=True):
        if "failed" in case:
            if count:
                raise ValueError(f"Case {case['index']} has no answer")
            continue
        paths = _case_paths(case)
        for path in paths:
            if path.delivered and path.pair not in shortest:
                raise ValueError(
                    f"Case {case['index']}: row {path.pair} delivers without a "
                    "positive shortest path cost"
                )
        draws.append(PathDraw(paths, count))
    stretch = latency_stretch(
        None if "failed" in healthy else draws[0].paths, draws, shortest=shortest
    )
    if stretch.healthy is None:
        raise ValueError("Placement study has no healthy delivery")
    values = {
        f"{phase}_{name}": None if stats is None else float(stats[name])
        for phase, stats in (
            ("healthy", stretch.healthy),
            ("failure", stretch.failures),
        )
        for name in _STRETCH
    }
    # With no weighted case delivering, only the failure values are unavailable.
    reason = (
        "No weighted case of the study delivers traffic"
        if stretch.failures is None
        else None
    )
    return values, reason
