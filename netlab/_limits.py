"""Name the demands that each limit of a question selects, as its author wrote them."""

from __future__ import annotations

from collections.abc import Mapping
from fractions import Fraction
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


def limit_label(item: QuestionLimit) -> str | None:
    return None if item.demands is None else selection_text(item.demands)


def limit_unit(bound: str, rate: str | None, time: str | None) -> str | None:
    if bound in ("max_loss", "max_excused"):
        if rate is None:
            raise ValueError("A loss witness requires its rate unit")
        return rate
    return time if bound == "max_delay" else None


def delay_percentile(model: Model, question: str) -> Fraction:
    """The percent of the offered traffic that has to arrive within ``max_delay``."""
    from netlab_model import model_number

    table = model.questions
    stated: Any = table.value("delay_percentile", table.row(question))
    return Fraction(100 if stated is None else model_number(stated))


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
