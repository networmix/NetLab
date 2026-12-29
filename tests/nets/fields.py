"""Which fields of the language the documents write, and which they do not."""

from __future__ import annotations

import json
from collections.abc import Iterator
from importlib.resources import files
from typing import Any

Object = dict[str, Any]
Field = tuple[str, ...]
_SCHEMA: Object = json.loads(
    files("netlab_model").joinpath("FIELDS.json").read_text("utf-8")
)

# The fields that no document of any part has, by the reason. A name stands for all
# inside it, and ``=`` names one value of a field.
NOT_WRITTEN = {
    "no question asks for a scaled placement or a bound yet": """
        question.scale question.max_loss question.max_utilization
        question.max_loss_ratio question.max_excused""",
    "the part on planned work": """
        maintenance question.maintenance question.finish_by domain.drain
        domain.max_unavailable health question.outages.notice""",
    "no part writes nodes that need other elements, such as power feeds": "node.requires",
    "no part writes campaigns, or failures that follow their values": """
        campaign question.campaigns question.outages.after question.outages.while
        question.outages.time_to_repair""",
    "the part on traffic": """
        demand.group_mode demand.exclude demand.source.group_by demand.source.match
        demand.destination.group_by demand.destination.match question.exclude
        question.group_mode question.mode=pairwise question.demands.match
        question.source.group_by question.source.match question.destination.group_by
        question.destination.match""",
    "the part on uncertain traffic": """
        demand.scale.distribution demand.scale.mean demand.scale.sigma""",
    "no part writes demand that changes with time": """
        demand.scale.values demand.scale.every demand.scale.period
        demand.scale.start demand.scale.redraw question.at""",
    "recorded tables are not computed": "result question.forwarding",
    "two routings without delays show what fails and what fits": """
        domain.forwarding.allocation
        domain.forwarding.bgp_edge domain.forwarding.edge_weights
        domain.forwarding.forwarding_groups domain.forwarding.headroom
        domain.forwarding.traffic_matrix domain.forwarding.igp
        domain.forwarding.igp_domain domain.forwarding.multipath
        domain.forwarding.parallel_edges domain.forwarding.prefer_headroom
        domain.forwarding.routes domain.forwarding.routing=pinned
        domain.forwarding.routing=wcmp_controller domain.forwarding.routing=open_r
        domain.forwarding.routing=bgp domain.forwarding.routing=distributed_te
        domain.forwarding.scope domain.forwarding.source_allocation=equal
        domain.forwarding.source_allocation=weighted domain.forwarding.supports
        domain.forwarding.tie_break domain.forwarding.weights domain.meshes
        domain.transit domain.adjacency_delay domain.controller_delay
        domain.controller_period domain.debounce_max domain.decision_delay
        domain.fastinit_hello_time domain.hello_time domain.hold_time
        domain.link_down_delay domain.link_up_delay domain.linkflap_initial_backoff
        domain.linkflap_max_backoff domain.route_delete_delay node.asn
        node.ebgp_export node.allowas_in
        question.controller_phase""",
    "the reference does not count a wait for quiet": "question.quiet_time",
    "the reference does not count random times": " ".join(
        f"{kind}.time_to_{event}.{field}"
        for kind in ("node", "link", "physical")
        for event in ("failure", "repair")
        for field in (
            *("distribution=exponential", "distribution=lognormal"),
            *("distribution=weibull", "shape", "sigma"),
        )
    ),
    "the reference does not count rates from other fields": """
        node.time_to_failure.rate link.time_to_failure.rate
        physical.time_to_failure.rate failure.probability=steady_state""",
    "another way to write the same records or selections": """
        any.blueprint any.count any.expand any.params vars blueprint rule.count
        rule.expand rule.match rule.selector.match domain.nodes.match
        domain.links.match domain.physical.match failure.nodes.match
        failure.links.match failure.physical.match failure.domains.match
        question.random_failures.nodes.match question.random_failures.links.match
        question.random_failures.physical.match link.ends.match units.rate=kb/s
        units.rate=Mb/s units.rate=Tb/s units.time=ms""",
    "changes neither failures nor losses here": """
        component node.hardware node.forwards link.hardware link.forwards link.delay
        physical.hardware physical.delay physical.delay_per_length physical.length
        question.max_delay question.delay_percentile units.length units.precision""",
}


def _type(row: Object) -> Object:
    while "use" in row:
        row = {**_SCHEMA["types"][row["use"]], **{k: row[k] for k in row if k != "use"}}
    return row


def _values(row: Object, name: str) -> Iterator[str]:
    if row["con"] == "Scalar" and row["type"] == "enum":
        yield from (f"{name}={value}" for value in row["allowed"])


def _inside(row: Object, name: str, seen: tuple[str, ...] = ()) -> Iterator[str]:
    """The names of all fields inside a value, and the values of a closed choice."""
    if (use := row.get("use", "")) in seen:
        return
    seen, row = (*seen, use) if use else seen, _type(row)
    yield from _values(row, name)
    if row["con"] in ("Record", "Ref", "Sel"):
        for key, value in row.get("fields", row.get("options", {})).items():
            yield f"{name}.{key}"
            yield from _inside(value, f"{name}.{key}", seen)
    elif row["con"] in ("Seq", "Map"):
        yield from _inside(row["item" if row["con"] == "Seq" else "value"], name, seen)
    elif row["con"] == "OneOf":
        for branch in row["alternatives"]:
            yield from _inside(branch["type"], name, seen)


def language() -> set[str]:
    """Every field that the installed Model reads, by kind of record."""
    found = {f"any.{name}" for name in _SCHEMA["generic"]["fields"]}
    for kind, record in _SCHEMA["kinds"].items():
        found.add(kind)
        for name, value in record.get("fields", {}).items():
            found |= {f"{kind}.{name}", *_inside(value, f"{kind}.{name}")}
    return found


def _records(held: Object, inner: str) -> Iterator[Object]:
    for record in held.values():
        yield record
        if isinstance(within := record.get(inner, {}), dict):
            yield from _records(within, inner)


def _spelled(value: Any, name: str, names: set[str]) -> Iterator[str]:
    """The fields of the language in a written value. Names of records are not."""
    if isinstance(value, dict):
        for key, item in value.items():
            known = f"{name}.{key}" in names
            if known:
                yield f"{name}.{key}"
            yield from _spelled(item, f"{name}.{key}" if known else name, names)
    elif isinstance(value, list):
        for item in value:
            yield from _spelled(item, name, names)
    elif f"{name}={value}" in names:
        yield f"{name}={value}"


def written(document: Object) -> set[str]:
    """The fields and the values of closed choices that a document writes."""
    names, found = language(), set[str]()
    network = document["network"]
    sections = {
        "node": network["nodes"].values(),
        "link": network["links"].values(),
        "physical": _records(document.get("physical", {}), "physical"),
        "domain": _records(document["domains"], "domains"),
        "demand": document["demands"].values(),
        "failure": document.get("failures", {}).values(),
        "question": document["questions"].values(),
        "units": [document["units"]],
        "rule": document.get("rules", ()),
    }
    for kind, records in sections.items():
        for record in records:
            found |= {kind, *_spelled(record, kind, names)}
            if kind == "rule":
                found.add("rule.selector")
            if any(key.startswith("attrs.") for key in record):
                found.add("any.attrs")
            # A set inside a mode has the fields of a set.
            for mode in record.get("modes", ()) if kind == "failure" else ():
                for item in mode["failures"]:
                    if isinstance(item, dict):
                        found |= set(_spelled(item, kind, names))
                        found |= set(_spelled(item, "failure.modes.failures", names))
    return found


def not_written() -> dict[str, str]:
    """Each field that ``NOT_WRITTEN`` names, itself or inside another, and why."""
    listed = {
        entry: reason for reason, text in NOT_WRITTEN.items() for entry in text.split()
    }
    found = {}
    for name in language():
        for entry, reason in listed.items():
            if name == entry or name.startswith((entry + ".", entry + "=")):
                found[name] = reason
    if unknown := listed.keys() - found.keys():
        raise ValueError(f"no such fields: {sorted(unknown)}")
    return found
