"""Set the variants of a study side by side, metric by metric."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite
from typing import TYPE_CHECKING, Any, Protocol

from .metrics.catalog import metric as metric_facts
from .metrics.distributions import common_points, middle_value, reached_level

if TYPE_CHECKING:
    from .metrics.paired import Normalization, SeedValue
    from .results import Quantity

_Pairs = Sequence[tuple[str, str]]

_ESTIMATE = ("estimate", "exact_estimate")
_TEST = ("ci_low", "ci_high", "p")


class PlannedRow(Protocol):
    """A row of a study by its name and its place in the grid."""

    @property
    def row(self) -> str: ...
    @property
    def coordinates(self) -> Mapping[str, Any]: ...


@dataclass(frozen=True, slots=True)
class ScalarReading:
    """One number of one row. ``reason`` says why it is missing or unbounded.

    ``basis`` says whether a share of losses counts ``draws`` or ``cases``.
    """

    value: Fraction | float | None
    unit: str | tuple[str, str] | None = None
    horizon: Quantity | None = None
    reason: str | None = None
    post_hoc: bool = False
    basis: str | None = None

    def absence(self) -> str | None:
        """Why the reading is not a number that compares, if it is not one."""
        if isinstance(self.value, Fraction):
            return None
        try:
            finite = self.value is not None and isfinite(float(self.value))
        except OverflowError:
            return "value exceeds the display range"
        return None if finite else self.reason or "reading has no finite value"

    def paired(self, row: PlannedRow) -> SeedValue:
        """The value as one side of a pair, or why it cannot be one."""
        from .metrics.paired import Unavailable

        if (absence := self.absence()) is not None:
            return Unavailable(row_reason(row.row, row.coordinates, absence))
        assert self.value is not None
        return self.value if isinstance(self.value, Fraction) else float(self.value)


def row_reason(row: str, coordinates: Mapping[str, Any], reason: str) -> str:
    """A reason that names its row, for a text about several rows."""
    return f"row {row!r} {dict(coordinates)!r}: {reason}"


def scalar_reading(
    measured: dict[str, dict], metric: str, levels: dict[str, float]
) -> ScalarReading:
    """Take one number from the readings that ``measure`` gives for a row."""
    from .study import _reading_unit, _scalar_value

    kind, _, part = metric.partition(".")
    reading = measured[kind]
    value = reading.get("value")
    return ScalarReading(
        _scalar_value(measured, metric, levels),
        _reading_unit(measured, metric),
        reading.get("horizon"),
        reading.get("reasons", {}).get(part) or reading.get("reason"),
        reading.get("post_hoc", False),
        value["losses"].basis if kind == "draw_losses" and value is not None else None,
    )


def _effect(
    name: str,
    pairs: _Pairs,
    values: Mapping[str, SeedValue],
    normalization: Normalization,
    significance: float | None,
    *,
    declared: bool,
) -> dict[str, Any]:
    """Estimate the effect of one variant on the baseline over its usable pairs.

    Only an effect ``declared`` before the run, with every planned pair, has an
    interval and a p-value.
    """
    from .metrics.paired import paired_comparison, paired_effect

    design, baseline, reasons = {}, {}, []
    both_zero = baseline_zero = 0
    for before, after in pairs:
        effect, unusable = paired_effect(
            values[after],
            values[before],
            normalization,
            design_label=after,
            baseline_label=before,
        )
        if effect is None:
            if len(unusable) == 1 and unusable[0].kind == "zero_denominator":
                if values[after] == 0:
                    both_zero += 1
                else:
                    baseline_zero += 1
            reasons.append(
                {
                    "baseline": before,
                    "variant": after,
                    "reason": "; ".join(item.message for item in unusable),
                }
            )
        else:
            design[after], baseline[after] = values[after], values[before]
    result: dict[str, Any] = {
        "metric": name,
        "normalization": normalization,
        "pairs": {"usable": len(design), "planned": len(pairs)},
        "unusable": tuple(reasons),
        "significance": significance,
        **dict.fromkeys((*_ESTIMATE, *_TEST)),
    }
    if both_zero or baseline_zero:
        result["zero_pairs"] = {"both": both_zero, "baseline": baseline_zero}
    if design and not baseline_zero:
        # The estimate does not depend on the level of the interval.
        found = paired_comparison(
            design,
            baseline,
            normalization=normalization,
            alpha=0.5 if significance is None else significance,
        )
        tested = declared and significance is not None and not reasons
        result.update(
            {
                field: found[field]
                for field in (*_ESTIMATE, *(_TEST if tested else ()))
                if field in found
            }
        )
    return result


def compared_metrics(
    plan: Sequence[PlannedRow],
    keys: Mapping[str, tuple],
    pairs: _Pairs,
    readings: Mapping[str, Mapping[str, ScalarReading]],
    scalars: Sequence[str],
    baseline: tuple[type, Any] | None,
    significance: float | None,
    declared: Mapping[tuple[str, tuple[type, Any]], tuple[str, Normalization]],
    *,
    formal: bool,
) -> tuple[dict[str, Any], ...]:
    """Give each metric with the median and the points of every variant.

    Without a ``baseline`` there are no effects. ``declared`` names the claim of a
    metric and variant, with its normalization.
    Every other effect is ``post_hoc``, and all are if the comparison is not
    ``formal``, that is, declared before the run.
    """

    groups: dict[tuple[type, Any], list[PlannedRow]] = {}
    if baseline is not None:
        groups[baseline] = []
    for job in plan:
        groups.setdefault(keys[job.row][0], []).append(job)
    paired: dict[tuple[type, Any], list[tuple[str, str]]] = defaultdict(list)
    for before, after in pairs:
        paired[keys[after][0]].append((before, after))

    result = []
    for name in scalars:
        facts = metric_facts(name)
        found = {job.row: readings[job.row][name] for job in plan}
        units = dict.fromkeys(r.unit for r in found.values() if r.unit is not None)
        horizons = dict.fromkeys(
            r.horizon for r in found.values() if r.horizon is not None
        )
        # The numbers of rows with different units or horizons do not compare.
        comparable = len(units) < 2 and len(horizons) < 2
        late = any(reading.post_hoc for reading in found.values())
        values = {job.row: found[job.row].paired(job) for job in plan}
        shared = (
            common_points(
                (keys[job.row][1] for job in jobs if found[job.row].value is not None)
                for jobs in groups.values()
            )
            if comparable
            else set()
        )
        label = facts.label
        if {reading.basis for reading in found.values()} - {None} == {"cases"}:
            label = label.replace("draw", "case")
        variants = []
        for variant, jobs in groups.items():
            points, used = [], []
            for job in jobs:
                amount, absence = found[job.row].value, found[job.row].absence()
                included = amount is not None and keys[job.row][1] in shared
                if included:
                    used.append(amount)
                points.append(
                    {
                        "row": job.row,
                        "coordinates": dict(job.coordinates),
                        "value": amount,
                        "included": included,
                        **({} if absence is None else {"reason": absence}),
                    }
                )
            middle = middle_value(used) if used else None
            entry = {
                "variant": variant[1],
                "baseline": variant == baseline,
                "median": middle,
                "points": tuple(points),
            }
            if baseline is not None and variant != baseline and comparable:
                claim, normalization = declared.get(
                    (name, variant), (None, facts.normalization)
                )
                post_hoc = claim is None or late or not formal
                entry["effect"] = {
                    **_effect(
                        name,
                        paired[variant],
                        values,
                        normalization,
                        significance,
                        declared=not post_hoc,
                    ),
                    "claim": claim,
                    "post_hoc": post_hoc,
                }
            variants.append(entry)
        result.append(
            {
                "metric": name,
                "label": label,
                "better": facts.better,
                "units": tuple(units),
                "horizons": tuple(horizons),
                "post_hoc": late,
                "common_points": len(shared),
                "variants": tuple(variants),
            }
        )
    return tuple(result)


# What the summary of a record keeps


def pack_scalar(reading: ScalarReading) -> list[Any]:
    from netlab_model import fraction_text

    value = reading.value
    if isinstance(value, (int, Fraction)):
        text = fraction_text(value)
    else:
        text = None if value is None else str(value)
    return [
        type(value).__name__,
        text,
        reading.unit,
        None
        if reading.horizon is None
        else [fraction_text(reading.horizon.amount), reading.horizon.unit],
        reading.reason,
        reading.post_hoc,
        reading.basis,
    ]


def unpack_scalar(packed: Sequence[Any]) -> ScalarReading:
    from netlab_model import read_fraction

    from .results import Quantity
    from .views import _decimal_integer

    kind, value, unit, horizon, *rest = packed
    numbers = {"int": _decimal_integer, "float": float, "Fraction": read_fraction}
    return ScalarReading(
        None if value is None else numbers[kind](value),
        tuple(unit) if isinstance(unit, list) else unit,
        None if horizon is None else Quantity(read_fraction(horizon[0]), horizon[1]),
        *rest,
    )


def scalar_facts(
    measured: dict[str, dict], report: Mapping[str, Any]
) -> dict[str, ScalarReading]:
    """Every number of the report's metrics that a row measured, or its reason."""
    from .study import _levels, _scalar_metrics

    levels = _levels(report.get("bw_levels", ()))
    names = _scalar_metrics(report.get("metrics", ()), levels)
    return {name: scalar_reading(measured, name, levels) for name in names}


def curve_facts(measured: Mapping[str, dict]) -> list[list[float]] | None:
    """The steps ``[delivered, cases]`` of the availability curve of a row.

    ``cases`` is the highest level at which the row still delivers so much.
    """
    value = measured.get("bac", {}).get("value")
    if value is None:
        return None
    curve = value["curve"]
    total, steps = curve.draw_count, []
    worse = (0, *curve._cumulative_counts[:-1])
    for share, below in zip(curve._rank_thresholds, worse, strict=True):
        delivered = float(share)
        if not steps or steps[-1][0] != delivered:
            steps.append([delivered, reached_level(total - below, total)])
    return steps
