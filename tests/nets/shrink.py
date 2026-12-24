"""Make a failing case small: remove and reduce while the same check still fails.

A number stays at least one, so that the loss a reader counts by hand is not zero.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from copy import deepcopy
from typing import Any

Object = dict[str, Any]
Path = tuple[Any, ...]
FOLLOW = ("rewritten", "renamed")


def _paths(value: Any, path: Path = ()) -> Iterator[Path]:
    """Every place in a document, the large parts before what they hold."""
    pending = [(path, value)]
    while pending:
        path, value = pending.pop(0)
        if path:
            yield path
        items: Any = ()
        if isinstance(value, dict):
            items = value.items()
        elif isinstance(value, list):
            items = enumerate(value)
        pending.extend(((*path, key), item) for key, item in items)


def _at(value: Any, path: Path) -> Any:
    for key in path:
        value = value[key]
    return value


def _names(case: Object) -> list[str]:
    """The documents to change. The others follow from the first."""
    return [n for n, v in case.items() if isinstance(v, dict) and n not in FOLLOW]


def _candidates(case: Object) -> Iterator[Callable[[Object], None]]:
    """The changes to try. One place is changed in all documents that have it."""
    documents = _names(case)
    for name in [*documents[1:], *(name for name in FOLLOW if name in case)]:
        yield lambda found, name=name: found.pop(name)
    seen = dict.fromkeys(path for name in documents for path in _paths(case[name]))

    def remove(found: Object, path: Path) -> None:
        for name in _names(found):
            try:
                del _at(found[name], path[:-1])[path[-1]]
            except (KeyError, IndexError, TypeError):
                continue

    def reduce(found: Object, path: Path, change: Callable[[int], int]) -> None:
        for name in _names(found):
            try:
                holder = _at(found[name], path[:-1])
                if type(number := holder[path[-1]]) is int and number > 1:
                    holder[path[-1]] = change(number)
            except (KeyError, IndexError, TypeError):
                continue

    for path in seen:
        yield lambda found, path=path: remove(found, path)
    for path in seen:
        yield lambda found, path=path: reduce(found, path, lambda number: number // 2)
        yield lambda found, path=path: reduce(found, path, lambda number: number - 1)


def shrink(
    case: Object,
    fails: Callable[[Object], bool],
    seconds: float = 60.0,
    *,
    follow: Callable[[Object], None] = lambda case: None,
) -> Object:
    """The smallest case found in the time given. ``fails`` tells if it still fails.

    ``follow`` renews what depends on the changed documents, in place.
    """
    end = time.monotonic() + seconds
    changed = True
    while changed:
        changed = False
        for change in list(_candidates(case)):
            if time.monotonic() > end:
                return case
            smaller = deepcopy(case)
            try:
                change(smaller)
                follow(smaller)
            except (KeyError, TypeError, AttributeError, ValueError):
                continue  # No document at all is left to write again.
            if smaller != case and fails(smaller):
                case, changed = smaller, True
    return case
