"""How many elements NetLab-Model finds for the selections of a checked model."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from netlab_model import Model, Table

# The fields of each section that select elements. The routers of a domain have their own rule.
_FIELDS = {
    "demands": ("source", "destination"),
    "failures": ("nodes", "links", "physical", "domains"),
    "questions": ("demands", "source", "destination"),
    "health": ("nodes", "links", "domains"),
}
_KINDS = ("nodes", "links", "physical")
# An attribute with more values than this names elements and does not sort them.
_MOST_VALUES = 40


def _sizes(table: Table, row: int, fields: tuple[str, ...]) -> dict[str, int]:
    """The number of rows that each field of a record names in the model."""
    return {
        field: size
        for field in fields
        if (relation := table.get_relation(field)) is not None
        and (size := len(relation.targets_at(row)))
    }


def selection_counts(model: Model) -> dict:
    """Count the elements that the selections of a checked model take.

    The answer has the sections ``domains``, ``demands``, ``failures``, ``questions`` and
    ``health``, the names of their records and the fields, such as
    ``{"demands": {"all-pairs": {"source": 18, "destination": 18}}}``. A count is the
    number of rows that NetLab-Model has for the selection, so six links under one name
    are six. ``nodes`` of a routing domain counts its routers, and is left out if the
    domain also names links or has no routing. ``modes`` of a failure policy has a list
    for each mode, with the size of each of its failure sets in written order. A field
    without a selection is left out, and so are records inside others, such as the
    demands that a step made for a set.
    """
    from netlab_model import failure_policy

    found: dict = {"domains": {}}
    domains = model.domains
    for row, name in enumerate(domains.addresses):
        named = _sizes(domains, row, ("nodes", "links", "routers"))
        if (
            "/" not in name
            and "routers" in named
            and named.keys() == {"nodes", "routers"}
        ):
            found["domains"][name] = {"nodes": named["routers"]}
    for section, fields in _FIELDS.items():
        table: Table = getattr(model, section)
        found[section] = {
            name: sizes
            for row, name in enumerate(table.addresses)
            if "/" not in name and (sizes := _sizes(table, row, fields))
        }
    kinds = model.failures.column("failure_kind")
    for row, name in enumerate(model.failures.addresses):
        if "/" not in name and kinds.value_at(row) == "policy":
            found["failures"][name] = {
                "modes": [
                    [len(one.members.rows) for one in mode.failures]
                    for mode in failure_policy(model, name)
                ]
            }
    return found


def attribute_value_counts(model: Model) -> dict:
    """Count the texts and flags in the attributes of nodes, links and physical elements.

    Each kind has its attributes with their values as ``[value, count]``, the most common
    first. A count is the number of elements that ``match`` keeps of the selection
    ``"**"``, so a node that only holds others is not in it. It says nothing about a
    narrower selection. Numbers are left out, and so are attributes with more than 40
    values.
    """
    from netlab_model import ReferenceColumn, ValueColumn
    from numpy import flatnonzero, ones

    found: dict = {}
    for kind in _KINDS:
        found[kind] = {}
        table: Table = getattr(model, kind)
        attrs = table.get_column("attrs")
        if not isinstance(attrs, ValueColumn):
            continue
        ends = ones(len(table), dtype=bool)
        holders = table.get_column("holder")
        if isinstance(holders, ReferenceColumn):
            ends[holders.targets[holders.targets >= 0]] = False
        codes = attrs.codes[flatnonzero(ends & (attrs.codes >= 0))]
        values: dict[str, Counter] = {}
        for code, count in Counter(codes.tolist()).items():
            written = attrs.pool[code]
            if isinstance(written, Mapping):
                for name, value in written.items():
                    if isinstance(value, (str, bool)):
                        values.setdefault(name, Counter())[value] += count
        found[kind] = {
            name: [[value, count] for value, count in all_.most_common()]
            for name, all_ in values.items()
            if len(all_) <= _MOST_VALUES
        }
    return found
