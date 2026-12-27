"""Answer the tests of the editing modules: does NetLab accept a text, and which network is it?

Reads one JSON text per line and writes one JSON answer per line. The answer has the
parts of a network that the modules read, with the key path of each declaration. For a
pair of texts, the answer is what NetLab-Model finds changed between their models.
For ``{"draw": text}`` the answer is the view that a map draws, and for
``{"text": text, "source": node, "destination": node}`` it lists cable routes.
"""

import json
import sys
from collections.abc import Mapping
from dataclasses import fields

from netlab_model import Refused, build_model, changes, read_document

from netlab import cable_routes, topology
from netlab.views import topology_view

NODE_TIMES = ("detection_time", "fib_update_time", "local_repair", "switchover")
DOMAIN_TIMES = ("spf_delay", "decision_delay", "controller_period", "controller_delay")


def value(table, field, row):
    found = table.effective_at(field, row)
    if found is None:
        return None
    return found[0] if isinstance(found[0], (bool, str)) else float(found[0])


def path(model, table, row):
    place = model.place(table.effective_at("address", row)[1][0])
    return [step if isinstance(step, str) else str(step) for step in place.key_path]


def stated(model, table, rows, field):
    """Every value of a field with its places and the number of objects that have it."""
    found, without = {}, []
    for row in rows:
        entry = table.effective_at(field, row)
        if entry is None:
            without.append(table.addresses[row])
            continue
        places = [
            [
                step if isinstance(step, str) else step.position
                for step in place.key_path
            ]
            for place in map(model.place, entry[1])
        ]
        item = {"value": value(table, field, row), "paths": places, "count": 0}
        found.setdefault(entry[1], item)["count"] += 1
    groups = sorted(found.values(), key=lambda one: -one["count"])
    return {"stated": groups, "without": without if groups else []}


def members(domains, nodes, row):
    """The nodes that a domain selects."""
    return [
        nodes.addresses[one] for one in domains.get_relation("nodes").targets_at(row)
    ]


def delay(wire):
    amounts = []
    for direction in wire.directions:
        try:
            amount = direction.delay
            amounts.append(None if amount is None else float(amount.amount))
        except Refused:
            amounts.append(None)
    if None in amounts:
        return None
    return amounts[0] if len(set(amounts)) == 1 else amounts


def network(model):
    shape = topology(model)
    nodes, stones, links = model.nodes, model.physical, model.links
    view = {name: [] for name in ("places", "cables", "nodes", "holders", "links")}
    for row, name in enumerate(stones.addresses):
        item, entry = (
            shape.physical[name],
            {"id": name, "path": path(model, stones, row)},
        )
        if item.ends is not None or item.segments:
            length = None if item.length is None else float(item.length.amount)
            entry |= {"ends": list(item.ends or []), "segments": list(item.segments)}
            kind = value(stones, "attrs.kind", row)
            view["cables"].append({**entry, "length": length, "kind": kind})
        else:
            spot = {one: value(stones, f"attrs.{one}", row) for one in ("lat", "lon")}
            view["places"].append({**entry, **spot, "label": None})
    leaves = []
    for row, name in enumerate(nodes.addresses):
        leaf, written = shape.nodes[name].is_leaf, path(model, nodes, row)
        place = shape.nodes[name].site if leaf else value(nodes, "location", row)
        asn = nodes.effective_at("asn", row)
        entry = {"id": name, "path": written, "place": place, "lat": None, "lon": None}
        entry |= {"asn": None if asn is None else int(asn[0])}
        entry["own"] = written[0] == "network" and "/".join(written[2::2]) == name
        view["nodes" if leaf else "holders"].append(entry)
        leaves += [row] if leaf else []
    first = {}
    for row, name in enumerate(links.addresses):
        first.setdefault(name, row)
    for (name, a, b), wire in shape.wires.items():
        view["links"].append(
            {
                "key": f"{name}|{a}|{b}",
                "id": name,
                "a": a,
                "b": b,
                "path": path(model, links, first[name]),
                "capacity": float(wire.directions[0].capacity.amount),
                "delay": delay(wire),
                "over": sorted({carrier.address for carrier in wire.carriers}),
            }
        )
    questions, domains = model.questions, model.domains
    view["demands"] = [{"name": name} for name in model.demands.addresses]
    view["failures"] = list(model.failures.addresses)
    view["questions"] = [
        {"name": name, "type": value(questions, "type", row)}
        for row, name in enumerate(questions.addresses)
    ]
    settings = ("admission", "routing", "igp")
    view["domains"] = [
        {"name": name, "spf_delay": value(domains, "spf_delay", row)}
        | {"nodes": members(domains, nodes, row)}
        | {one: value(domains, f"forwarding.{one}", row) for one in settings}
        for row, name in enumerate(domains.addresses)
    ]
    everywhere = range(len(domains))
    view["times"] = {
        **{one: stated(model, nodes, leaves, one) for one in NODE_TIMES},
        **{one: stated(model, domains, everywhere, one) for one in DOMAIN_TIMES},
    }
    view["units"] = {"time": getattr(model.units.time, "value", None)}
    return view


def built(text):
    return build_model(read_document(text or "{}", name="model.yaml"))


def changed(before, after):
    return [
        {field.name: getattr(change, field.name) for field in fields(change)}
        for change in changes(built(before), built(after))
    ]


def routes(question):
    model = built(question["text"])
    found = cable_routes(model, question["source"], question["destination"])
    return [route.cables for route in found]


def answer(question):
    if isinstance(question, str):
        return network(built(question))
    if isinstance(question, dict) and "source" in question:
        return routes(question)
    if isinstance(question, dict):
        if "draw" in question:
            return topology_view(built(question["draw"]))
        return [
            route.cables
            for route in cable_routes(
                built(question["text"]), question["source"], question["destination"]
            )
        ]
    return changed(*question)


def plain(value):
    return dict(value) if isinstance(value, Mapping) else str(value)


for line in sys.stdin:
    try:
        said = answer(json.loads(line))
    except Refused as error:
        said = {"refused": [one.message for one in error.refusals]}
    print(json.dumps(said, default=plain), flush=True)
