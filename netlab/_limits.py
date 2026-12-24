"""Name the demands that each limit of a question selects, as its author wrote them."""

from __future__ import annotations

from collections.abc import Mapping
from fractions import Fraction
from typing import TYPE_CHECKING, Any, NamedTuple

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


class Limit(NamedTuple):
    """One limit of a question. ``key`` is its place in the written list.

    ``key`` and ``demands`` are None for a single number, which covers every
    demand of the question.
    """

    bound: str
    key: int | None
    demands: str | None
    value: Fraction


def describe_limit(item: QuestionLimit) -> Limit:
    """Keep the text of the selector alongside the exact limit."""
    return Limit(
        item.bound,
        item.key,
        None if item.demands is None else selection_text(item.demands),
        Fraction(item.limit),
    )


def limit_unit(bound: str, rate: str, time: str) -> str | None:
    if bound in ("max_loss", "max_excused"):
        return rate
    return time if bound == "max_delay" else None


def limit_demands(
    model: Model, question: str, bound: str, key: int | str | None
) -> str | None:
    """Name what one limit selects. A single number covers every demand: None.

    An answer from NetLab-Model 0.4 keeps the address itself as the key.
    """
    if key is None or isinstance(key, str):
        return key
    return selection_text(question_setting(model, question, bound)[key]["demands"])


def named_violation(row: dict, model: Model, question: str) -> dict:
    """Add the selection that a broken limit of the list states."""
    if "key" not in row:
        return row
    named = limit_demands(model, question, row["bound"], row["key"])
    return {**row, "demands": named}


def named_gate(reason: Any, model: Model) -> Any:
    """Name the limits that a maintenance gate found broken."""
    if not isinstance(reason, Mapping) or reason.get("kind") != "gate":
        return reason
    return {
        **reason,
        "checks": [
            {
                **check,
                "violations": [
                    named_violation(row, model, check["question"])
                    for row in check["violations"]
                ],
            }
            if "violations" in check
            else check
            for check in reason["checks"]
        ],
    }
