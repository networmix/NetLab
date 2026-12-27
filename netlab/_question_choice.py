"""Question order and default selection for Results and Study."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    from .results import Run

Choice = TypeVar("Choice")


def _names(section: Mapping, prefix: str = "") -> Iterable[str]:
    for name, question in section.items():
        address = prefix + name
        yield address
        if isinstance(question, Mapping):
            yield from _names(question.get("questions", {}), f"{address}/")


def written_questions(run: Run) -> tuple[str, ...]:
    """Keep the model's authored order for questions present in the record."""
    from netlab_model import model_document

    if run.model is None:
        return tuple(run)
    section = model_document(run.model).get("questions")
    authored = _names(section) if isinstance(section, Mapping) else ()
    names = tuple(name for name in authored if name in run)
    return tuple(dict.fromkeys((*names, *run)))


def first_question(
    choices: Sequence[Choice],
    *,
    loses: Callable[[Choice], bool],
    has_failures_or_works: Callable[[Choice], bool],
) -> Choice | None:
    """Open the first loss, then the first failure or work, then the first tab."""
    for choice in choices:
        if loses(choice):
            return choice
    return next(
        (choice for choice in choices if has_failures_or_works(choice)),
        choices[0] if choices else None,
    )
