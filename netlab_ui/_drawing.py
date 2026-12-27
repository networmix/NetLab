"""The network of a draft, with the parts of the model that an editor names."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from fractions import Fraction
from math import fsum, isfinite
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from netlab_model import Model, Table

# The times that a simulation reads. An editor changes a stated value in its place.
_NODE_TIMES = ("detection_time", "fib_update_time", "local_repair", "switchover")
_DOMAIN_TIMES = (
    "spf_delay",
    "decision_delay",
    "controller_period",
    "controller_delay",
)
# What the form of times writes: these and the delays of links.
SIMULATION_TIMES = frozenset({*_NODE_TIMES, *_DOMAIN_TIMES, "delay"})


def _value(table: Table, field: str, row: int) -> bool | str | float | None:
    found = table.effective_at(field, row)
    if found is None:
        return None
    value: Any = found[0]
    return value if isinstance(value, (bool, str)) else float(value)


def _rate_sum(values: Iterable[Fraction | float]) -> float | None:
    try:
        total = fsum(values)
    except OverflowError:
        return None
    return total if isfinite(total) else None


def _stated(
    model: Model,
    names: Mapping[str, str],
    table: Table,
    rows: Sequence[int],
    field: str,
) -> dict:
    """List the values of a field with their places, the most common value first."""
    from netlab_model import Index

    found: dict = {}
    without = []
    for row in rows:
        entry = table.effective_at(field, row)
        if entry is None:
            without.append(table.addresses[row])
            continue
        group = found.setdefault(
            entry[1], {"value": _value(table, field, row), "count": 0}
        )
        group["count"] += 1
    for marks, group in found.items():
        group["places"] = [
            {
                "source": names.get(place.source, place.source),
                "key_path": [
                    {"position": key.position} if isinstance(key, Index) else key
                    for key in place.key_path
                ],
            }
            for place in map(model.place, marks)
        ]
    stated = sorted(found.values(), key=lambda group: -group["count"])
    return {"stated": stated, "without": without if stated else []}


def checked_places(places: list[dict], names: Mapping[str, str]) -> list[dict]:
    """Give places the names of their files, or none if one of the files is not known."""
    if any(place["source"] not in names for place in places):
        return []
    return [{**place, "source": names[place["source"]]} for place in places]


def name_sources(topology: dict, names: Mapping[str, str]) -> None:
    """Give the places of a drawing the names of their files."""
    for kind in ("nodes", "wires", "physical"):
        for item in topology[kind]:
            # Objects of one group share a field, so it is replaced and not changed.
            for field, reading in item["fields"].items():
                bound = {**reading, "places": checked_places(reading["places"], names)}
                if "values_from" in reading:
                    definition = reading["values_from"]
                    places = checked_places(definition["places"], names)
                    bound["values_from"] = {
                        **definition,
                        "places": sorted(
                            places, key=lambda p: (p["source"], p["line"], p["column"])
                        ),
                    }
                item["fields"][field] = bound


def _warnings(model: Model, names: Mapping[str, str]) -> list[dict]:
    """The warnings of a model, each with its place apart from its words."""
    from netlab import warnings

    found = []
    for row in warnings(model, include_place=False):
        place = row["place"]
        source = names.get(place["source"], place["source"])
        found.append(
            {
                "code": row["code"],
                "message": row["message"],
                "place": {**place, "source": source},
            }
        )
    return found


def _fabric_optics(model: Model, roles: Mapping[str, str | None]) -> dict:
    """The optics on links inside a site, by the roles at this end and the other."""
    from netlab_model import ReferenceColumn, installed_equipment

    nodes, links = model.nodes.addresses, model.links
    ends = [
        column.targets
        for side in "ab"
        if isinstance(column := links.column(f"end_{side}"), ReferenceColumn)
    ]
    found: dict[str, set[str]] = {}
    for part in installed_equipment(model):
        if part.link is None or part.node is None:
            continue
        a, b = (nodes[int(side[part.link])] for side in ends)
        here = nodes[part.node]
        there = b if here == a else a
        if a.rpartition("/")[0] != b.rpartition("/")[0]:
            continue
        if roles.get(here) and roles.get(there):
            pair = f"{roles[here]}->{roles[there]}"
            found.setdefault(pair, set()).add(
                model.components.addresses[part.component]
            )
    return {pair: sorted(parts) for pair, parts in found.items()}


def drawing(model: Model, names: Mapping[str, str] | None = None) -> dict:
    """Describe a model for drawing and for the forms that change it.

    `names` has the file of each source that was read from a copy.
    """
    from netlab_model import failure_policy

    from netlab import topology
    from netlab.views import (
        attribute_value_counts,
        json_value,
        questions_view,
        selection_counts,
        short_elements,
        topology_view,
    )

    names = names or {}
    network = topology(model)
    view = topology_view(network)
    if names:
        name_sources(view, names)
    domains = model.domains
    rows = {name: row for row, name in enumerate(domains.addresses)}
    for domain in view["domains"]:
        row = rows[domain["address"]]
        for field in ("routing", "igp", "admission"):
            domain[field] = _value(domains, f"forwarding.{field}", row)
        domain.update({field: _value(domains, field, row) for field in _DOMAIN_TIMES})
    stones = {name: row for row, name in enumerate(model.physical.addresses)}
    for item in view["physical"]:
        row = stones[item["address"]]
        item["kind"] = _value(model.physical, "attrs.kind", row)
        name = _value(model.physical, "attrs.name", row)
        item["name"] = name if isinstance(name, str) else None
        partly = network.wires_partly_over(item["address"]) if item["wires"] else ()
        item["partly"] = [list(wire) for wire in partly]
        item["rated_capacity"] = (
            json_value(network.carried_capacity(item["address"]))
            if item["wires"] and (item["ends"] is not None or item["segments"])
            else None
        )
    lengths = {
        item["address"]: item["fields"]["length"]["places"] for item in view["physical"]
    }
    short = [
        {
            "code": "short-element",
            "message": found["text"],
            "place": next(iter(lengths.get(found["name"], ())), None),
        }
        for found in short_elements(model)
    ]
    demands = {name: row for row, name in enumerate(model.demands.addresses)}
    for item in view["demands"]:
        item["rate"] = _value(model.demands, "rate", demands[item["address"]])
    totals = {
        "nodes": sum(node.is_leaf for node in network.nodes.values()),
        "links": len(network.wires),
        # A wire counts once, with its rated capacity in the first direction.
        "capacity": _rate_sum(
            network.wire_summary(wire).directions[0].capacity.amount
            for wire in network.wires
        ),
        "traffic": _rate_sum(
            found[0]
            for row in demands.values()
            if (found := model.demands.effective_at("rate", row)) is not None
            and isinstance(found[0], (int, float, Fraction))
            and not isinstance(found[0], bool)
        ),
    }
    nodes = {name: row for row, name in enumerate(model.nodes.addresses)}
    leaves = [nodes[node["address"]] for node in view["nodes"] if node["is_leaf"]]
    source = model.sources[0].name if model.sources else None
    failures = model.failures
    kinds = failures.column("failure_kind")
    mode_shares = {}
    for row, name in enumerate(failures.addresses):
        if kinds.value_at(row) == "policy":
            weights = [mode.weight for mode in failure_policy(model, name)]
            total = sum(weights, Fraction())
            mode_shares[name] = [
                json_value(Fraction(weight) / total) for weight in weights
            ]
    return {
        **view,
        "totals": totals,
        "source": source and names.get(source, source),
        "failures": list(model.failures.addresses),
        "mode_shares": mode_shares,
        "selections": selection_counts(model),
        "attributes": attribute_value_counts(model),
        "fabric_optics": _fabric_optics(
            model, {node["address"]: node.get("role") for node in view["nodes"]}
        ),
        "questions": questions_view(model),
        "warnings": [*_warnings(model, names), *short],
        "times": {
            **{
                one: _stated(model, names, model.nodes, leaves, one)
                for one in _NODE_TIMES
            },
            **{
                one: _stated(model, names, domains, range(len(domains)), one)
                for one in _DOMAIN_TIMES
            },
        },
    }
