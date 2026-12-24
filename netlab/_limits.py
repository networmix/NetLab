"""Name the demands that each limit of a question selects, as its author wrote them."""

from __future__ import annotations

from collections.abc import Mapping
from fractions import Fraction
from functools import cache
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from netlab_model import Model, QuestionLimit


def _test(field: str, condition: Any) -> str:
    if isinstance(condition, (tuple, list)):
        return f"{field} in {', '.join(map(str, condition))}"
    if not isinstance(condition, Mapping):
        return f"{field} = {condition}"
    parts = []
    for operator, value in condition.items():
        if operator == "not":
            parts.append(f"not ({_test(field, value)})")
        elif operator == "exists":
            parts.append(f"{field} {'exists' if value else 'does not exist'}")
        else:
            parts.append(f"{field} {operator} {value}")
    return " and ".join(parts)


def _condition(match: Any) -> str:
    if isinstance(match, (tuple, list)):
        return " or ".join(map(_condition, match))
    return " and ".join(_test(field, value) for field, value in match.items())


def selection_text(selection: Any) -> str:
    """Write a selection of demands in one line, such as ``priority <= 1``."""
    if isinstance(selection, (tuple, list)):
        return ", ".join(map(selection_text, selection))
    if not isinstance(selection, Mapping):
        return str(selection)
    names = selection_text(selection["demands"]) if "demands" in selection else ""
    match = _condition(selection["match"]) if "match" in selection else ""
    return " with ".join(filter(None, (names, match)))


def question_setting(model: Model, question: str, field: str) -> Any:
    """Read one resolved field of a question, or None if nothing states it."""
    table = model.questions
    fact = table.effective_at(field, int(table.rows((question,))[0]))
    return None if fact is None else fact[0]


def limit_label(item: QuestionLimit) -> str | None:
    return None if item.demands is None else selection_text(item.demands)


def limit_unit(bound: str, rate: str | None, time: str | None) -> str | None:
    if bound in ("max_loss", "max_excused"):
        if rate is None:
            raise ValueError("A loss witness requires its rate unit")
        return rate
    return time if bound == "max_delay" else None


def named_violation(
    row: dict, limits: Mapping[tuple[str, int | None], QuestionLimit]
) -> dict:
    """Add the selection that a broken limit of the list states."""
    if "key" not in row:
        return row
    return {**row, "demands": limit_label(limits[row["bound"], row["key"]])}


def limits_by_key(
    model: Model, question: str
) -> dict[tuple[str, int | None], QuestionLimit]:
    from netlab_model import question_limits

    return {(item.bound, item.key): item for item in question_limits(model, question)}


def named_gate(reason: Any, model: Model) -> Any:
    """Name the limits that a maintenance gate found broken."""
    if not isinstance(reason, Mapping) or reason.get("kind") != "gate":
        return reason

    def named(check: dict) -> dict:
        if "violations" not in check:
            return check
        limits = limits_by_key(model, check["question"])
        return {
            **check,
            "violations": [named_violation(row, limits) for row in check["violations"]],
        }

    return {
        **reason,
        "checks": [named(check) for check in reason["checks"]],
    }


def check_answer_limits(model: Model, answer: dict) -> None:
    """Bind an internally valid answer to the limits of the recorded model."""

    @cache
    def limits(name: str):
        return limits_by_key(model, name)

    @cache
    def percentile(name: str) -> Fraction:
        value = question_setting(model, name, "delay_percentile")
        return Fraction(100) if value is None else Fraction(str(value))

    def witnesses(name: str, rows: list[dict]) -> None:
        for row in rows:
            field = row["bound"]
            stated = limits(name).get((field, row.get("key")))
            if stated is None:
                raise ValueError(f"{name!r} has no {field} at this position")
            # A delay witness compares the late share with the allowed share.
            expected = (
                1 - percentile(name) / 100 if field == "max_delay" else stated.limit
            )
            if Fraction(row["limit"]) != expected:
                raise ValueError(
                    f"{field} violation differs from the limit of {name!r}"
                )

    result = answer["result"]
    if answer["type"] == "loss_over_time":
        for study in result["studies"]:
            for run in study["runs"]:
                for entry in (run["run"], *run["events"]):
                    reason = entry.get("reason")
                    if isinstance(reason, dict) and reason.get("kind") == "gate":
                        for check in reason["checks"]:
                            witnesses(check["question"], check.get("violations", []))
        return
    name = answer["question"]
    groups = {(g["bound"], g["key"]): g for g in result.get("loss_bounds", ())}
    groups.update({("max_delay", g["key"]): g for g in result.get("delay_bounds", ())})
    for key, limit in limits(name).items():
        if limit.rows is None:
            continue
        group = groups.pop(key, None)
        if (
            group is None
            or Fraction(group["limit"]) != limit.limit
            or set(group["demands"]) != {model.demands.addresses[i] for i in limit.rows}
        ):
            raise ValueError(
                f"{limit.bound} group {limit.key} differs from question {name!r}"
            )
    if groups:
        raise ValueError(f"Unknown limit {next(iter(groups))} in answer to {name!r}")
    if "delay_percentile" in result and Fraction(
        result["delay_percentile"]
    ) != percentile(name):
        raise ValueError(f"delay_percentile differs from question {name!r}")
    witnesses(name, answer.get("violations", []))
