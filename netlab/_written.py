"""Where a model document writes what a model has under a built address."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from netlab_model import Model, NumericColumn, Table

Path = tuple[str, ...]

_NAME_IN_USE = re.compile(r"\$([^\s/.\[\]$*~,]+)")
_STEP = re.compile(r"(?:[^/\[]|\[[^\]]*\])+")


def places(model: Model, table: Table, row: int, field: str) -> tuple[tuple, ...]:
    """The key paths of the statements that give a row its field."""
    relation = table.get_relation(field)
    if relation is None:
        found = table.effective_at(field, row)
        marks = () if found is None else found[1]
    else:
        code = int(relation.places[row])
        marks = relation.pool[code] if code >= 0 else ()
    return tuple(place.key_path for place in model.places_at(marks))


def _record(section: str, path: tuple) -> Path | None:
    """The part of a path that leads to a record of a section, through its groups."""
    end = 0
    while path[end : end + 1] == (section,) and len(path) > end + 1:
        end += 2
    return path[:end] or None


def record(
    model: Model, table: Table, row: int, field: str | None = None
) -> Path | None:
    """The record that gives a row its field, or else the one that declares the row.

    A family has several records, as `net` and `net[$p]`. None if only a blueprint
    or a rule writes the row.
    """
    given = () if field is None else places(model, table, row, field)
    mark = int(cast("NumericColumn", table.column("place")).ints[row])
    declared = model.place(mark).key_path
    for path in (*given, declared):
        if (found := _record(table.kind, path)) is not None:
            return found
    return None


def own_record(section: str, address: str) -> Path:
    """The record that says something about one row alone. It may not be written yet."""
    return tuple(key for step in _STEP.findall(address) for key in (section, step))


def value_at(document: Any, path: Iterable) -> Any:
    """The value at a key path of a document, or None."""
    from netlab_model import Index

    for key in path:
        at = key.position if isinstance(key, Index) else key
        try:
            document = document[at]
        except (KeyError, IndexError, TypeError):
            return None
    return document


def _field(section: str, path: tuple, field: str) -> tuple:
    """The part of a path that leads to a whole field, as a selection has parts.

    A record can have the name of a field. A parameter or a column of `expand` that
    gives the value has no field, and its path leads to the value itself.
    """
    # A blueprint has no section around its fields, and a rule has them in `set`.
    end = {"blueprints": 2, "rules": 3, "network": 3}.get(path[0], 2)
    while path[end : end + 1] != (field,):
        if path[end : end + 1] not in ((section,), ("nodes",), ("links",)):
            return path
        end += 2
    return path[: end + 1]


def statement(
    model: Model, document: Mapping, table: Table, row: int, field: str
) -> Any:
    """What the document writes for a field of a row, or None if nothing states it."""
    for path in places(model, table, row, field):
        return value_at(document, _field(table.kind, path, field))
    return None


def names_in_use(value: Any) -> Iterable[str]:
    """The variables that a written value reads."""
    if isinstance(value, str):
        yield from _NAME_IN_USE.findall(value)
    elif isinstance(value, Mapping):
        for pair in value.items():
            yield from names_in_use(pair)
    elif isinstance(value, (list, tuple)):
        for one in value:
            yield from names_in_use(one)
