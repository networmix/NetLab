"""The order of names in a list, with a number in a name taken as a number."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from functools import lru_cache
from typing import Any

_NUMBER = re.compile(r"([0-9]+)")


def by_number(name: str) -> tuple[Any, ...]:
    """Sort ``r2`` before ``r10``. Names that differ only in zeros keep one order."""
    parts: list[Any] = _NUMBER.split(name)
    for i in range(1, len(parts), 2):
        # The length and then the digits order numbers of any size.
        digits = parts[i].lstrip("0")
        parts[i] = len(digits), digits
    return tuple(parts), name


def by_value(value: object) -> tuple[Any, ...]:
    """Sort JSON values of any kind: numbers by size, names with `by_number`."""
    if value is None:
        return (0,)
    if isinstance(value, bool):
        return 1, value
    if isinstance(value, (int, float)):
        return 2, value
    if isinstance(value, str):
        return 3, by_number(value)
    if isinstance(value, Sequence):
        # A row with nothing in its list stands after those with something.
        return 4, not value, tuple(map(by_value, value))
    return 5, json.dumps(value, sort_keys=True, ensure_ascii=False)


@lru_cache(maxsize=4096)
def by_address(address: str) -> tuple[Any, ...]:
    """Sort the ID of a table row, which is a name or a JSON list that can hold IDs."""
    if not address.startswith("["):
        return by_value(address)
    try:
        parts = json.loads(address)
    except ValueError:
        return by_value(address)
    # The same form as that of a list in `by_value`, so that the two can be compared.
    keys = (by_address(one) if isinstance(one, str) else by_value(one) for one in parts)
    return 4, not parts, tuple(keys)
