"""Write comparable NetLab-Model failure policies for the designs of a row."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from decimal import Decimal
from fractions import Fraction
from itertools import zip_longest
from math import lcm
from numbers import Integral, Real
from typing import TYPE_CHECKING, TypeAlias

from .artifacts import fingerprint

if TYPE_CHECKING:
    from netlab_model import Model

_Number: TypeAlias = int | float | Decimal | Fraction
_Document: TypeAlias = Mapping[str, object]
_Members: TypeAlias = tuple[tuple[str, Fraction], ...]
_SELECTORS = frozenset({"nodes", "links", "physical", "domains"})
_SET_FIELDS = _SELECTORS | {"any", "match", "from", "weight_by", "effect"}


@dataclass(frozen=True)
class Rate:
    """An event frequency, optionally multiplied by repair time in matching units."""

    frequency: _Number
    source: str
    repair_time: _Number | None = None


@dataclass(frozen=True)
class ModeRecord:
    """The resolved pool size, exact mode weight and number to take."""

    name: str | None
    pool_size: int
    weight: Fraction
    take: int


@dataclass(frozen=True)
class DesignFailurePolicy:
    """A model-language policy and its evidence on the row's shared scale."""

    policy: dict[str, list[dict[str, object]]]
    modes: tuple[ModeRecord, ...]
    common_total: Fraction
    multiplier: int
    rates_sha256: str


def _resolved_law(
    model: Model, name: str, law: DesignFailurePolicy
) -> DesignFailurePolicy:
    """Read weights and sampler pools from the policy as the model resolved it."""
    from netlab_model import failure_policy

    modes = []
    for mode, label in zip(failure_policy(model, name), law.modes, strict=True):
        size = take = 0
        if mode.failures:
            (chosen,) = mode.failures
            size = len(chosen.members.rows)
            amount = chosen.amount
            if (
                chosen.pick != "any"
                or not isinstance(amount, (int, Fraction))
                or amount.denominator != 1
            ):
                raise ValueError(
                    f"Failure law {name!r} does not have a fixed-size draw"
                )
            take = int(amount)
        modes.append(
            ModeRecord(label.name, size, Fraction(mode.weight) / law.multiplier, take)
        )
    return replace(
        law,
        modes=tuple(modes),
        common_total=sum((mode.weight for mode in modes), Fraction()),
    )


@dataclass(frozen=True)
class _Mode:
    name: str
    failure: _Document
    selector: str
    count: int
    length_weighted: bool
    common: bool


@dataclass(frozen=True)
class _Pool:
    size: int
    measure: Fraction
    members: _Members = ()


def _nonnegative(value: object, label: str) -> Fraction:
    if isinstance(value, (Real, Decimal)) and not isinstance(value, bool):
        try:
            number = Fraction(str(value))
        except ValueError:
            pass
        else:
            if number >= 0:
                return number
    raise ValueError(f"{label} must be a finite nonnegative number")


def _intensity(name: str, rate: Rate) -> Fraction:
    if not isinstance(rate.source, str) or not rate.source.strip():
        raise ValueError(f"Rate for {name!r} needs a source")
    frequency = _nonnegative(rate.frequency, f"Frequency for {name!r}")
    if rate.repair_time is None:
        return frequency
    return frequency * _nonnegative(rate.repair_time, f"Repair time for {name!r}")


def _read_mode(name: str, failure: _Document, *, common: bool) -> _Mode:
    selectors = _SELECTORS & failure.keys()
    if len(selectors) != 1 or failure.keys() - _SET_FIELDS:
        raise ValueError(f"Mode {name!r} needs one fixed-size failure set")
    (selector,) = selectors
    count = failure.get("any")
    if isinstance(count, bool) or not isinstance(count, Integral) or count < 1:
        raise ValueError(f"Mode {name!r} needs any: a positive integer")
    length_weighted = "weight_by" in failure
    if length_weighted and (selector, failure["weight_by"], count) != (
        "physical",
        "length",
        1,
    ):
        raise ValueError(f"Mode {name!r} can weight one physical element by length")
    return _Mode(name, failure, selector, int(count), length_weighted, common)


def _length_unit(model: Model) -> str:
    from netlab_model import Stated

    unit = model.units.length
    return str(unit.value) if isinstance(unit, Stated) else "km"


def _pool_facts(model: Model, law: list[_Mode]) -> tuple[list[_Pool], str]:
    """Each mode's pool in one design, and the design's length unit.

    A length-weighted pool measures its members' lengths in that unit.
    """
    from netlab_model import Refused, failure_pool

    unit = _length_unit(model)
    tables = model.tables()
    facts = []
    for mode in law:
        # The pool before any pick: every member the set can choose from.
        selection = {
            key: value
            for key, value in mode.failure.items()
            if key not in ("any", "weight_by")
        }
        try:
            pool = failure_pool(model, selection).rows
        except Refused as error:
            # Only a set that finds nothing is an empty pool; an unknown
            # address, an invalid selector or any other refusal is an error.
            if [issue.rule for issue in error.refusals] != ["selection-finds-nothing"]:
                raise
            facts.append(_Pool(0, Fraction(0)))
            continue
        measure = Fraction(len(pool))
        lengths = []
        if mode.length_weighted:
            for member in pool:
                value = model.physical.effective_at("length", int(member))
                if value is None:
                    address = model.physical.addresses[int(member)]
                    raise ValueError(f"Physical element {address!r} needs length")
                lengths.append(_nonnegative(value[0], "Length"))
            measure = sum(lengths, Fraction(0))
        members = ()
        if mode.common:
            if mode.selector == "links":
                identities = [model.links.identity(int(member)) for member in pool]
            else:
                identities = tables[mode.selector].address(pool)
            weights = lengths if mode.length_weighted else [Fraction(1)] * len(pool)
            members = tuple(zip(identities, weights, strict=True))
        facts.append(_Pool(len(pool), measure, members))
    return facts, unit


def _check_common(
    name: str, baseline: str, design: str, expected: _Members, actual: _Members
) -> None:
    if expected == actual:
        return

    def describe(member: tuple[str, Fraction] | None) -> str:
        return "no member" if member is None else f"{member[0]!r} (weight {member[1]})"

    for position, (left, right) in enumerate(zip_longest(expected, actual), start=1):
        if left != right:
            raise ValueError(
                f"Common mode {name!r} differs at draw position {position} "
                f"between {baseline!r} and {design!r}: {describe(left)} != {describe(right)}"
            )


def _language_weight(weight: Fraction) -> int | float | None:
    if weight.denominator == 1:
        return weight.numerator
    try:
        number = float(weight)
        if Fraction(number) == weight:
            return number
    except (OverflowError, ValueError):
        pass
    return None


def _row_weights(
    records: Mapping[str, tuple[ModeRecord, ...]],
) -> tuple[int, dict[str, list[int | float]]]:
    literal = {
        design: [_language_weight(mode.weight) for mode in row]
        for design, row in records.items()
    }
    if all(weight is not None for row in literal.values() for weight in row):
        return 1, {
            design: [weight for weight in row if weight is not None]
            for design, row in literal.items()
        }
    multiplier = lcm(
        *(mode.weight.denominator for row in records.values() for mode in row)
    )
    return multiplier, {
        design: [int(mode.weight * multiplier) for mode in row]
        for design, row in records.items()
    }


def build_failure_policies(
    designs: Mapping[str, Model],
    modes: Mapping[str, _Document],
    rates: Mapping[str, Rate],
    *,
    common_modes: Collection[str] = (),
) -> dict[str, DesignFailurePolicy]:
    """Write one policy per design and verify the declared common leading modes.

    Each design is a built NetLab-Model ``Model``; the law reads its pools
    without rebuilding it.
    """
    if not isinstance(rates, Mapping) or not rates:
        raise ValueError("A failure law needs a table of sourced rates")
    if not designs or not modes:
        raise ValueError("A failure law needs at least one design and one mode")
    for name in modes:
        if name not in rates:
            raise ValueError(f"Missing rate for {name!r}")
    for name, rate in rates.items():
        if not isinstance(rate, Rate):
            raise ValueError(f"Rate for {name!r} must be a Rate")
    without_repair = [name for name in modes if rates[name].repair_time is None]
    if 0 < len(without_repair) < len(modes):
        missing = ", ".join(map(repr, without_repair))
        raise ValueError(f"Repair times missing for modes: {missing}")
    intensities = {name: _intensity(name, rate) for name, rate in rates.items()}
    rates_sha256 = fingerprint(
        {
            name: {
                "frequency": str(
                    _nonnegative(rate.frequency, f"Frequency for {name!r}")
                ),
                "repair_time": None
                if rate.repair_time is None
                else str(_nonnegative(rate.repair_time, f"Repair time for {name!r}")),
                "source": rate.source,
            }
            for name, rate in rates.items()
        }
    )
    shared = frozenset(common_modes)
    if unlisted := shared - modes.keys():
        raise ValueError(
            f"Unknown common modes: {', '.join(map(repr, sorted(unlisted)))}"
        )
    if shared != set(list(modes)[: len(shared)]):
        raise ValueError("Put the common modes first in the law's mode order")
    law = [
        _read_mode(name, failure, common=name in shared)
        for name, failure in modes.items()
    ]

    from netlab_model import Model

    for design, model in designs.items():
        if not isinstance(model, Model):
            raise TypeError(
                f"Design {design!r} must be a Model, got {type(model).__name__}"
            )
    baseline = next(iter(designs))
    reference: dict[str, _Members] = {}
    records = {}
    length_weighted = any(mode.length_weighted for mode in law)
    lengths = None
    for design, model in designs.items():
        row = []
        pools, unit = _pool_facts(model, law)
        if length_weighted:
            if lengths is None:
                lengths = unit
            elif unit != lengths:
                raise ValueError(
                    f"Design {design!r} states lengths in {unit}, {baseline!r} in "
                    f"{lengths}: length-weighted modes need one length unit"
                )
        for mode, pool in zip(law, pools, strict=True):
            if mode.common:
                if design == baseline:
                    reference[mode.name] = pool.members
                else:
                    _check_common(
                        mode.name, baseline, design, reference[mode.name], pool.members
                    )
            row.append(
                ModeRecord(
                    mode.name,
                    pool.size,
                    pool.measure * intensities[mode.name],
                    min(pool.size, mode.count) if pool.measure else 0,
                )
            )
        records[design] = tuple(row)
    totals = {
        design: sum((mode.weight for mode in row), Fraction(0))
        for design, row in records.items()
    }
    common_total = max(totals.values())
    if not common_total:
        raise ValueError("A failure law needs a positive common total")
    rows = {
        design: (*row, ModeRecord(None, 0, common_total - totals[design], 0))
        for design, row in records.items()
    }
    multiplier, written = _row_weights(rows)
    result = {}
    for design, row in rows.items():
        weights = written[design]
        policy = [
            {
                "weight": weight,
                "failures": [dict(deepcopy(mode.failure), any=record.take)]
                if record.take
                else [],
            }
            for mode, record, weight in zip(law, row[:-1], weights[:-1], strict=True)
        ]
        policy.append({"weight": weights[-1], "failures": []})
        result[design] = DesignFailurePolicy(
            {"modes": policy}, row, common_total, multiplier, rates_sha256
        )
    return result
