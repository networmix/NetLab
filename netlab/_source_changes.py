"""Compare the written values in the source files of two models."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any


def model_text_changes(recorded: str | bytes, current: str | bytes) -> list[dict]:
    """Return differences as paths with recorded and current values, in source order.

    A missing item is reported once at its outermost path. The status identifies
    the side that has it. Text with the same written values has no differences.
    """
    from netlab_model import read_document

    from .run_record import _same_typed

    def compare(before: Any, after: Any, path: tuple) -> Iterator[dict]:
        if isinstance(before, Mapping) and isinstance(after, Mapping):
            left = {(type(key), key): value for key, value in before.items()}
            right = {(type(key), key): value for key, value in after.items()}
            for key in dict.fromkeys((*left, *right)):
                yield from item(left, right, key, (*path, key[1]))
        elif (
            isinstance(before, list)
            and isinstance(after, list)
            and all(isinstance(one, Mapping) for one in (*before, *after))
        ):
            yield from compare(dict(enumerate(before)), dict(enumerate(after)), path)
        elif not _same_typed(before, after):
            yield {
                "path": list(path),
                "recorded": before,
                "current": after,
                "status": "changed",
            }

    def item(before: Mapping, after: Mapping, key: Any, path: tuple) -> Iterator[dict]:
        if key in before and key in after:
            yield from compare(before[key], after[key], path)
        else:
            yield {
                "path": list(path),
                "recorded": before.get(key),
                "current": after.get(key),
                "status": "recorded" if key in before else "current",
            }

    if recorded == current:
        return []
    return list(
        compare(
            read_document(recorded, name="recorded model").data(),
            read_document(current, name="current model").data(),
            (),
        )
    )
