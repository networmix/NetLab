"""Readings of published model observations: verdicts, scales, flows, bandwidth and latency."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import lcm

from ..run_record import check_observations, priced_totals, record_status
from .bandwidth import Availability, DeliveryObservation, bandwidth_availability
from .path_stretch import PathDraw, PathObservation, latency_stretch

BANDWIDTH_AVAILABILITY_VERSION = "3"


@dataclass(frozen=True)
class PlacementBandwidth:
    """Availability normalized to a separate healthy delivery in the recorded unit."""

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


@dataclass(frozen=True)
class DelayCase:
    """One delay bound group in one judged case, in whole units of the answer's q."""

    study: str | None
    state: list
    case: int
    causes: list[dict]
    key: str | None  # the max_delay key; None for one bound over all demands
    limit: Fraction  # in the record's time_unit
    within: int  # delivered over paths whose delay is at most the limit
    delivered: int
    offered: int

    @property
    def share(self) -> Fraction | None:
        """The share of the offered volume within the limit; None when nothing is offered."""
        return Fraction(self.within, self.offered) if self.offered else None


@dataclass(frozen=True)
class WorstCase:
    """The judged case of a max_scale question with the least scale."""

    study: str | None
    state: list
    case: int
    causes: list[dict]
    scale: Fraction | None  # None: no scale fits


# Each answered static question's answer from its answers document, by name.
Checked = dict[str, dict]


def _checked(record: dict) -> Checked | None:
    """The checked answers of a completed record; ``None`` for a row without answers.

    The record must be a run record with a run status. The check is the
    record check without completeness: a question the runner refused or could
    not answer reads as none, and every answered question must pass. It runs
    before any reading looks at the selected question.
    """
    if record_status(record) != "completed":
        return None
    try:
        return check_observations(record, complete=False)
    except (KeyError, TypeError, ZeroDivisionError, AttributeError) as error:
        raise ValueError(
            f"Row {record.get('row')!r} fails the record check: {error!r}"
        ) from error


def _question(record: dict, question: str) -> dict:
    """The record's entry for a question name; a name it does not list is an error."""
    outcome = next(
        (item for item in record["questions"] if item["name"] == question), None
    )
    if outcome is None:
        raise ValueError(f"The record has no question {question!r}")
    return outcome


class _StudyChoice(ValueError):
    """A reading's study is unnamed among several, or its name selects no single one."""


def _study_index(answer: dict, name: str | None) -> int:
    """The position of the named study of an answered question.

    Without a name, the question must have one study. A name that studies in
    several maintenance states share selects none of them.
    """
    studies = answer["result"]["studies"]
    question = answer["question"]
    if name is None:
        if len(studies) == 1:
            return 0
        names = ", ".join(repr(study["name"]) for study in studies)
        raise _StudyChoice(
            f"Question {question!r} has studies {names}; name the one to read"
        )
    matches = [i for i, study in enumerate(studies) if study["name"] == name]
    if not matches:
        raise _StudyChoice(f"Question {question!r} has no study {name!r}")
    if len(matches) > 1:
        states = "; ".join(repr(studies[i]["state"]) for i in matches)
        raise _StudyChoice(
            f"Question {question!r} has study {name!r} in several maintenance "
            f"states ({states}); a reading takes one"
        )
    return matches[0]


@dataclass(frozen=True)
class _Answer:
    """An answered static question and its checked answer."""

    outcome: dict  # the record's entry for the question
    answer: dict  # its answer, from the answers document

    @property
    def studies(self) -> list[dict]:
        return self.answer["result"]["studies"]


def _answered(
    record: dict, question: str, kind: str, checked: Checked | None = None
) -> _Answer | None:
    """The question's checked answer, or ``None`` when the row or question has none.

    The whole record passes the record check first (``checked`` holds its
    result when the caller already ran it).
    """
    if checked is None:
        checked = _checked(record)
        if checked is None:
            return None
    outcome = _question(record, question)
    if outcome["status"] != "answered":
        return None
    answer = checked.get(question)
    if answer is None or answer["type"] != kind:
        raise ValueError(f"Question {question!r} is not a {kind} question")
    return _Answer(outcome, answer)


def _weight(study: dict, case: dict) -> Fraction:
    return Fraction(case["occurrences"] if study["kind"] == "drawn" else case["chance"])


def _judged(study: dict) -> list[dict]:
    """The cases the module judges: the healthy reference and every case with weight."""
    return [
        case
        for case in study["cases"]
        if case["index"] == 0 or _weight(study, case) > 0
    ]


def _delay_cases(answered: _Answer, study: int) -> list[DelayCase]:
    """Each judged case's delay groups in one study, with the counts the module judged."""
    result = answered.answer["result"]
    limits = {
        bound["key"]: Fraction(bound["limit"]) for bound in result["delay_bounds"]
    }
    selected = answered.studies[study]
    return [
        DelayCase(
            selected["name"],
            selected["state"],
            case["index"],
            case["causes"],
            entry["key"],
            limits[entry["key"]],
            entry["within"],
            entry["delivered"],
            entry["offered"],
        )
        for case in _judged(selected)
        for entry in case.get("delay_within", ())
    ]


def _least(cases: Iterable[DelayCase]) -> DelayCase | None:
    """The case with the least share; the first wins a tie and nothing offered sets no limit."""
    worst = least = None
    for case in cases:
        share = case.share
        if share is not None and (least is None or share < least):
            worst, least = case, share
    return worst


@dataclass(frozen=True)
class _Minima:
    """A max_scale question's least scales, from one pass over its cases."""

    worst: WorstCase  # the question's
    # Each study with its least limited case, in study order; None when every
    # judged case of the study fits every multiple.
    studies: list[tuple[dict, WorstCase | None]]
    judged: int  # judged cases, all studies


def _scale_minima(
    record: dict, question: str, checked: Checked | None = None
) -> _Minima | None:
    answered = _answered(record, question, "max_scale", checked)
    if answered is None:
        return None
    least: list[tuple[dict, WorstCase | None]] = []
    judged = 0
    for study in answered.studies:
        worst = None
        for case in _judged(study):
            judged += 1
            if case["stop_reason"] == "unbounded":
                # Every multiple fits: the case sets no limit.
                continue
            scale = None if case["scale"] is None else Fraction(case["scale"])
            if _below(scale, worst):
                worst = WorstCase(
                    study["name"], study["state"], case["index"], case["causes"], scale
                )
        least.append((study, worst))
    limited = [worst for _, worst in least if worst is not None]
    # NetLab-Model refuses a question none of whose judged cases is limited.
    assert limited
    worst = limited[0]
    for candidate in limited[1:]:  # In study order: the first study wins a tie.
        if _below(candidate.scale, worst):
            worst = candidate
    scalar = answered.answer["result"]["scale"]
    if worst.scale != (None if scalar is None else Fraction(scalar)):
        raise ValueError(f"Question {question!r} answer does not match its cases")
    return _Minima(worst, least, judged)


def scale_worst_case(record: dict, question: str) -> WorstCase | None:
    """Read the judged case of a max_scale question with the least scale.

    A case where no scale fits is the least; a case where every multiple fits
    (stop reason ``unbounded``) sets no limit. The first study, then the first
    case, wins a tie. ``None`` means the row or the question has no answer.
    """
    minima = _scale_minima(record, question)
    return None if minima is None else minima.worst


def _below(scale: Fraction | None, worst: WorstCase | None) -> bool:
    """Whether ``scale`` is less than the worst so far; no fit is the least."""
    return worst is None or (
        worst.scale is not None and (scale is None or scale < worst.scale)
    )


def max_scale_factor(record: dict, question: str) -> Fraction | None:
    """Read a maximum-scale answer: the smallest scale over its judged cases.

    ``None`` means the row or the question has no answer, or no scale fits.
    """
    worst = scale_worst_case(record, question)
    return None if worst is None else worst.scale


def equipment_totals(record: dict) -> EquipmentTotals:
    """Read the CAPEX and power (watts) a row priced with ``price_equipment``.

    The row must have completed and its record must pass the record check.
    Each total is the exact number the worker wrote.
    """
    if _checked(record) is None:
        raise ValueError(f"Row {record['row']!r} did not complete")
    totals = record.get("provenance", {}).get("equipment_totals")
    if totals is None:
        raise ValueError(f"Row {record['row']!r} has no priced equipment totals")
    return EquipmentTotals(**priced_totals(totals))


def placement_bandwidth(
    record: dict,
    question: str,
    *,
    study: str | None = None,
    probabilities: Sequence[float | Fraction],
) -> PlacementBandwidth | None:
    """Read one placement study. Zero-weight cases do not affect availability.

    ``study`` names the failure study; without it, the question must have
    one study. ``probabilities`` are the levels whose bandwidth shares the
    reading reports, each in (0, 1]; an empty sequence reads none. The
    record must pass the record check before the question is read. ``None``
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
    answered = _answered(record, question, "placement")
    if answered is None:
        return None
    index = _study_index(answered.answer, study)
    selected = answered.studies[index]
    if selected["name"] is None:
        return None  # The standalone healthy reading is not a failure population.
    measured = _placement_availability(answered.answer, index)
    if measured is None:
        return None
    result, healthy, area = measured
    return PlacementBandwidth(
        healthy,
        answered.answer["rate_unit"],
        area,
        {p: result.bw_at(p) for p in probabilities},
        result.draw_count if selected["kind"] == "drawn" else None,
    )


def _delivered(answer: dict, case: dict) -> Fraction | None:
    """A case's delivered amount over its demands; ``None`` for a failed case."""
    if "failed" in case:
        return None
    units = sum(demand["delivered_units"] for demand in case["demands"])
    return Fraction(answer["q"]) * units


def _case_counts(study: dict) -> list[int]:
    """Draw counts, or exact chances on a common integer scale."""
    if study["kind"] == "drawn":
        return [case["occurrences"] for case in study["cases"]]
    exact = [Fraction(case["chance"]) for case in study["cases"]]
    multiplier = lcm(*(chance.denominator for chance in exact))
    return [int(chance * multiplier) for chance in exact]


def _healthy(study: dict) -> dict:
    """A study's healthy reference: its first case, which takes nothing down."""
    healthy = study["cases"][0]
    if healthy["causes"]:
        raise ValueError("Placement study has no healthy reference")
    return healthy


def _placement_availability(
    answer: dict, study: int
) -> tuple[Availability, Fraction, Fraction] | None:
    """The study's bandwidth availability, its healthy delivery and its exact area."""
    selected = answer["result"]["studies"][study]
    _healthy(selected)
    volumes = [_delivered(answer, case) for case in selected["cases"]]
    healthy = volumes[0]
    if healthy is None or healthy <= 0:
        return None
    counts = _case_counts(selected)
    result = bandwidth_availability(
        (
            DeliveryObservation(None if volume is None else float(volume), count)
            for volume, count in zip(volumes, counts, strict=True)
        ),
        float(healthy),
    )
    if result is None:
        return None
    # The float curve gives the shares; the area is recomputed exactly.
    weighted = [
        (min(Fraction(1), volume / healthy), count)
        for volume, count in zip(volumes, counts, strict=True)
        if count and volume is not None
    ]
    area = sum((share * count for share, count in weighted), Fraction(0)) / sum(
        count for _, count in weighted
    )
    return result, healthy, area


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
    outcome: dict, answer: dict, study: int
) -> tuple[dict[str, float | None], str | None]:
    """Stretch over the study's shortest paths, weighted like bandwidth availability.

    Returns the values and, when some are unavailable, the reason.
    """
    if answer["result"]["kind"] != "placement":
        raise ValueError("Latency stretch reads a computed placement, not a replay")
    selected = answer["result"]["studies"][study]
    healthy = _healthy(selected)
    soft = selected["drained"]["soft"]
    if any(soft.values()):
        raise ValueError("Latency stretch is not established under a soft drain")
    references = outcome["observation"].get("reference_cost")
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
