"""Name the demands that each limit of a question selects, as its author wrote them."""

from __future__ import annotations

from collections.abc import Mapping
from fractions import Fraction
from typing import TYPE_CHECKING, Any, NamedTuple

if TYPE_CHECKING:
    from netlab_model import Model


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


def _exact_setting(value: Any) -> Fraction:
    # Model reads a written float by its shortest round-tripping decimal.
    return Fraction(str(value) if isinstance(value, float) else value)


BOUNDS = ("max_loss", "max_loss_ratio", "max_utilization", "max_delay")


def question_limits(model: Model, question: str) -> tuple[Limit, ...]:
    """List the limits that a question states, in the order of BOUNDS and its lists."""
    found = []
    for bound in BOUNDS:
        value = question_setting(model, question, bound)
        if value is None:
            continue
        if isinstance(value, (tuple, list)):
            found.extend(
                Limit(
                    bound,
                    key,
                    selection_text(entry["demands"]),
                    _exact_setting(entry["limit"]),
                )
                for key, entry in enumerate(value)
            )
        else:
            found.append(Limit(bound, None, None, _exact_setting(value)))
    return tuple(found)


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
