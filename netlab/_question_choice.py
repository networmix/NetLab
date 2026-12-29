"""Question order and default selection for Results and Study."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, TypeVar

from ._written import Path, record

if TYPE_CHECKING:
    from .results import Run

Choice = TypeVar("Choice")


def _records(section: Mapping, home: Path = ()) -> Iterable[Path]:
    for name, question in section.items():
        path = (*home, "questions", name)
        yield path
        if isinstance(question, Mapping):
            yield from _records(question.get("questions", {}), path)


def written_questions(run: Run) -> tuple[str, ...]:
    """Keep the model's authored order for questions present in the record."""
    from netlab_model import model_document

    if (model := run.model) is None:
        return tuple(run)
    section = model_document(model).get("questions")
    authored = _records(section) if isinstance(section, Mapping) else ()
    order = {path: place for place, path in enumerate(authored)}
    table = model.questions

    def place(name: str) -> int:
        path = record(model, table, table.row(name))
        return len(order) if path is None else order.get(path, len(order))

    return tuple(sorted(run, key=place))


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
