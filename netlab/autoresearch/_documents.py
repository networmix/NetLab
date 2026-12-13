"""Read and write research files by the model language's reading rules, with places."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterable, Mapping
from typing import Any

import yaml
from netlab_model import Document, Index, Refusal, Refused, read_document

Key = str | int | float | Index


def refusal(document: Document, message: str, *key_path: Key) -> ValueError:
    """An error for the value at a key path, naming the file place it is written at."""
    return ValueError(f"{message} ({document.place(*key_path)})")


def read_text(text: str) -> Document:
    """Read YAML text whose root is a map, as the model language reads a file.

    A refusal names its line and column in the text; ``text_refusal`` names
    them for a value of the document returned.
    """
    try:
        return read_document(text, name="text")
    except Refused as error:
        raise ValueError("; ".join(map(_in_text, error.refusals))) from None


def text_refusal(document: Document, message: str, *key_path: Key) -> ValueError:
    """An error for the value at a key path of text read by ``read_text``."""
    place = document.place(*key_path)
    return ValueError(f"{message} (line {place.line}, column {place.column})")


def _in_text(issue: Refusal) -> str:
    places = [f"line {p.line}, column {p.column}" for p in issue.places if p.line]
    return f"{issue.message} ({'; '.join(places)})" if places else issue.message


class _Quoted(yaml.SafeDumper):
    """Write every text double-quoted, so no text reads back as another type."""


_Quoted.add_representer(
    str,
    lambda dumper, text: dumper.represent_scalar(
        "tag:yaml.org,2002:str", text, style='"'
    ),
)


def write_yaml(data: object) -> str:
    """YAML text that the model language reads back as ``data``.

    Every text, key or value, is quoted (``'4e1'`` stays text); numbers and
    flags are written plain.
    """
    return yaml.dump(data, Dumper=_Quoted, sort_keys=False, allow_unicode=True)


def read_json(text: str) -> object:
    """Read JSON text; refuse a member repeated at any level.

    A member written twice has no single value, so it is never read as either.
    ``NaN``, ``Infinity`` and a number too large for a float (``1e999``) read
    as floats that are not finite; the field checks refuse them by name.
    """
    return json.loads(text, object_pairs_hook=_members)


Kind = tuple[str, Callable[[object], bool]]


def check_fields(
    record: object, kinds: Mapping[str, Kind], required: Iterable[str], what: str
) -> dict[str, Any]:
    """``record`` if it is a map of these fields, each of its kind; refuse otherwise.

    The same check serves a record read and a record about to be written. A
    refusal names the first field at fault: missing, unknown or of another
    kind.
    """
    if not isinstance(record, dict):
        raise ValueError(f"{what} is a JSON object")
    if not all(map(is_text, record)):
        raise ValueError(f"field names must be text, not {list(record)!r}")
    missing = [name for name in required if name not in record]
    if missing:
        raise ValueError(f"no field {', '.join(missing)}")
    unknown = sorted(record.keys() - kinds.keys())
    if unknown:
        raise ValueError(f"unknown field {', '.join(unknown)}")
    for name, (kind, valid) in kinds.items():
        if name in record and not valid(record[name]):
            raise ValueError(f"{name} must be {kind}, not {record[name]!r}")
    return record


def is_text(value: object) -> bool:
    return isinstance(value, str)


def is_number(value: object) -> bool:
    """An integer of any size or a finite float; not a flag.

    Only a float is tested for finiteness: an integer is never converted.
    """
    return type(value) is int or (type(value) is float and math.isfinite(value))


def is_texts(value: object) -> bool:
    return isinstance(value, list) and all(map(is_text, value))


def map_of(kind: Kind) -> Kind:
    """A map from text keys to values of ``kind``."""
    name, valid = kind
    return f"a map from text to {name}", lambda value: isinstance(value, dict) and all(
        is_text(key) and valid(item) for key, item in value.items()
    )


def one_of(*names: str) -> Kind:
    return f"one of {', '.join(names)}", lambda value: is_text(value) and value in names


def or_null(kind: Kind) -> Kind:
    name, valid = kind
    return f"{name} or null", lambda value: value is None or valid(value)


def _members(pairs: list[tuple[str, object]]) -> dict[str, object]:
    members: dict[str, object] = {}
    for key, value in pairs:
        if key in members:
            raise ValueError(f"field {key!r} is written twice")
        members[key] = value
    return members
