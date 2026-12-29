"""The network of a draft, with the parts of the model that an editor names."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from fractions import Fraction
from math import fsum, isfinite
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from netlab_model import Model, Place, Table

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


def place_added(nodes: Iterable[dict], added: Mapping[tuple, Place]) -> None:
    """Tell where a recipe or a file that it adds gives nodes the values of their fields.

    The place of a node's own record stays: an editor looks for it in the finished model.
    """
    from netlab_model import Index

    def written(place: dict) -> dict:
        path = tuple(
            Index(key["position"])
            if isinstance(key, dict) and "position" in key
            # A coordinate that is no name is not looked for.
            else None
            if isinstance(key, dict)
            else key
            for key in place["key_path"]
        )
        found = added.get(path)
        if found is None:
            return place
        joined = found.key_path[0] != "recipe"
        return {
            "source": found.source if joined else place["source"],
            "line": found.line,
            "column": found.column,
            "key_path": [
                {"position": key.position} if isinstance(key, Index) else key
                for key in found.key_path
            ],
        }

    for node in nodes:
        for field, reading in node["fields"].items():
            if field != "address":
                places = [written(place) for place in reading["places"]]
                node["fields"][field] = {**reading, "places": places}


def editor_warnings(model: Model, names: Mapping[str, str]) -> list[dict]:
    """The warnings of a model, each with its place apart from its words."""
    from netlab import warnings
    from netlab.views import short_elements

    short = (
        {"code": "short-element", "message": item["text"], "place": item["place"]}
        for item in short_elements(model, include_place=True)
    )
    found = []
    for row in (
        *warnings(model, include_place=False),
        *short,
    ):
        place = row["place"]
        if place is not None:
            place = {**place, "source": names.get(place["source"], place["source"])}
        found.append(
            {
                "code": row["code"],
                "message": row["message"],
                "place": place,
            }
        )
    return found


def capacity_changes(
    before: Sequence[Sequence[str]],
    after: Sequence[Sequence[str]],
    same_unit: bool,
    renamed: Mapping[str, str],
) -> int:
    """Compare rated directions over the full model, independently of its drawing."""

    def address(name: str) -> str:
        prefix = name
        while prefix:
            if prefix in renamed:
                return renamed[prefix] + name[len(prefix) :]
            prefix = prefix.rpartition("/")[0]
        return name

    def amounts(rows: Sequence[Sequence[str]], rename: bool):
        found = {}
        for wire, left, right, forward, reverse in rows:
            if rename:
                parent, sep, key = wire.rpartition("/")
                wire = address(parent) + sep + key
                left, right = address(left), address(right)
            if left > right:
                left, right, forward, reverse = right, left, reverse, forward
            found[wire, left, right] = forward, reverse
        return found

    previous, current = amounts(before, bool(renamed)), amounts(after, False)
    zero = "0", "0"
    return sum(
        previous.get(wire, zero) != current.get(wire, zero)
        or not same_unit
        and current.get(wire, zero) != zero
        for wire in previous.keys() | current.keys()
    )


def drawing(
    model: Model,
    names: Mapping[str, str] | None = None,
    *,
    added: Mapping[tuple, Place] | None = None,
    compare_capacity: bool = False,
) -> dict:
    """Describe a model for drawing and for the forms that change it.

    `names` has the file of each source that was read from a copy. `added` has the places
    of what a recipe added, as `netlab.preview` gives them.
    """
    from netlab_model import failure_policy, fraction_text

    from netlab import topology
    from netlab.views import (
        attribute_value_counts,
        fabric_optics_view,
        json_value,
        questions_view,
        selection_counts,
        topology_view,
    )

    names = names or {}
    network = topology(model)
    view = topology_view(network)
    resolution = getattr(model.units.resolution, "value", None)
    view["units"]["resolution"] = {
        "stated": None if resolution is None else str(resolution)
    }
    if view["omitted"]["nodes"]:
        # A link in the editor needs both ends, even when the topology view is capped.
        visible = {node["address"] for node in view["nodes"]}
        wires = [
            wire
            for wire in view["wires"]
            if wire["identity"][1] in visible and wire["identity"][2] in visible
        ]
        view["omitted"]["wires"] += len(view["wires"]) - len(wires)
        view["wires"] = wires
    if names:
        name_sources(view, names)
    if added:
        place_added(view["nodes"], added)
    domains = model.domains
    rows = {name: row for row, name in enumerate(domains.addresses)}
    for domain in view["domains"]:
        row = rows[domain["address"]]
        for field in ("routing", "igp", "admission"):
            domain[field] = _value(domains, f"forwarding.{field}", row)
        domain.update({field: _value(domains, field, row) for field in _DOMAIN_TIMES})
    policies = [
        field
        for field in ("ebgp_export", "allowas_in")
        if model.nodes.get_column(field) is not None
    ]
    if policies:
        rows = {name: row for row, name in enumerate(model.nodes.addresses)}
        for node in view["nodes"]:
            for field in policies:
                node[field] = _value(model.nodes, field, rows[node["address"]])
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
    demands = {name: row for row, name in enumerate(model.demands.addresses)}
    for item in view["demands"]:
        item["rate"] = _value(model.demands, "rate", demands[item["address"]])
    capacities = []

    def capacity_amounts():
        for wire in network.wires:
            forward, reverse = network.wire_summary(wire).directions
            if compare_capacity:
                capacities.append(
                    (
                        *wire,
                        fraction_text(forward.capacity.amount),
                        fraction_text(reverse.capacity.amount),
                    )
                )
            yield forward.capacity.amount

    totals = {
        "nodes": sum(node.is_leaf for node in network.nodes.values()),
        "links": len(network.wires),
        # A wire counts once, with its rated capacity in the first direction.
        "capacity": _rate_sum(capacity_amounts()),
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
    questions = questions_view(model)
    return {
        **view,
        "totals": totals,
        **({"_capacities": capacities} if compare_capacity else {}),
        "source": source and names.get(source, source),
        "failures": list(model.failures.addresses),
        "mode_shares": mode_shares,
        "selections": selection_counts(model),
        "attributes": attribute_value_counts(model),
        "questions": questions,
        "warnings": editor_warnings(model, names),
        "fabric_optics": fabric_optics_view(model),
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
