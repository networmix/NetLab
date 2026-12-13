"""A two-parameter research toy: parallel links to two destinations.

Demand A runs S -> TA over ``a_links`` parallel links and demand B runs
S -> TB over ``b_links``; every link has capacity 10 and both demands ask 10,
so A's largest scale is ``a_links`` and B's is ``b_links``. Each link carries
one 5 W optic at each end, so the priced power is ``10 * (a_links + b_links)``.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, cast

import yaml
from netlab_model import Model, build_model, model_document
from netlab_topogen import Step

from netlab.autoresearch.candidate import Candidate

TE = {
    "routing": "centralized_te",
    "admission": "controlled",
    "source_allocation": "optimized",
}


def two_paths_model(a_links: int, b_links: int) -> dict[str, Any]:
    links = {
        f"{side}{i}": {
            "ends": ["S", f"T{side.upper()}"],
            "capacity": 10,
            "hardware": {"component": "optic"},
        }
        for side, count in (("a", a_links), ("b", b_links))
        for i in range(count)
    }
    return {
        "units": {"resolution": 1 / 64},
        "network": {
            "nodes": {
                n: {"hardware": {"component": "chassis"}} for n in ("S", "TA", "TB")
            },
            "links": links,
        },
        "components": {
            "optic": {"capex": 1, "power": 5, "power_max": 5},
            "chassis": {"capex": 1, "power": 0, "power_max": 0},
        },
        "domains": {"net": {"nodes": "**", "forwarding": TE}},
        "demands": {
            "A": {"source": "S", "destination": "TA", "rate": 10},
            "B": {"source": "S", "destination": "TB", "rate": 10},
        },
        # Records list questions by name, so B's backup_scale comes first and
        # reading "the first max_scale question" would read B.
        "questions": {
            "backup_scale": {"type": "max_scale", "resolution": 0.01, "demands": "B"},
            "transit_scale": {"type": "max_scale", "resolution": 0.01, "demands": "A"},
        },
    }


def two_paths(a_links: int, b_links: int) -> Candidate:
    return Candidate(two_paths_model(a_links, b_links))


def _pause(model: Model, *, seconds: float) -> Model:
    time.sleep(seconds)
    return model


def _same(model: Model) -> Model:
    return model


def _ask_transit(model: Model) -> Model:
    document = cast(dict[str, Any], model_document(model))
    questions = {**document["questions"], "transit_scale": TRANSIT_SCALE}
    return build_model({**document, "questions": questions})


def _from_file(model: Model, *, source: bytes) -> Model:
    return build_model(yaml.safe_load(source))


def _first_route(model: Model, *, routes: dict, source: bytes) -> Model:
    document = cast(dict[str, Any], model_document(model))
    document["network"]["links"]["a0"]["capacity"] = next(iter(routes.values()))
    return build_model(document)


SECTIONS = ("units", "network", "components", "domains", "demands", "questions")
STEPS = {
    "pause": Step(_pause),
    "same": Step(_same),
    "ask_transit": Step(_ask_transit, writes=("questions",)),
    "from_file": Step(_from_file, writes=SECTIONS, files=("source",)),
    "first_route": Step(_first_route, writes=("network.links",), files=("source",)),
}
TRANSIT_SCALE = {"type": "max_scale", "resolution": 0.01, "demands": "A"}


def slow_two_paths(a_links: int, b_links: int) -> Candidate:
    """The same model built by a recipe step, which sleeps 5 s when b_links is 3."""
    seconds = 5 if b_links == 3 else 0
    return Candidate(
        two_paths_model(a_links, b_links), ({"pause": {"seconds": seconds}},)
    )


def _without_transit(a_links: int, b_links: int) -> dict[str, Any]:
    model = two_paths_model(a_links, b_links)
    del model["questions"]["transit_scale"]
    return model


def unchanged_without_transit(a_links: int, b_links: int) -> Candidate:
    """A recipe that leaves the model without the objective's question."""
    return Candidate(_without_transit(a_links, b_links), ({"same": {}},))


def transit_asked_by_recipe(a_links: int, b_links: int) -> Candidate:
    """A recipe step adds the objective's question."""
    return Candidate(_without_transit(a_links, b_links), ({"ask_transit": {}},))


def model_file(a_links: int, b_links: int) -> Candidate:
    """The model file named by TOY_MODEL, whatever the values."""
    return Candidate(Path(os.environ["TOY_MODEL"]))


def recipe_file(a_links: int, b_links: int) -> Candidate:
    """The model a recipe step reads from the file named by TOY_SOURCE."""
    return Candidate(
        two_paths_model(1, 1), ({"from_file": {"source": os.environ["TOY_SOURCE"]}},)
    )


def costly(a_links: int, b_links: int) -> Candidate:
    """CAPEX 3000004 at a_links 1 and about 3000004.00000000004 at a_links 2.

    The model always has one link per side: three chassis of 1000000 and four
    optics of 1 + (a_links - 1) * 1e-11. Both totals round to the same float.
    """
    model = two_paths_model(1, 1)
    model["components"]["chassis"]["capex"] = 1_000_000
    model["components"]["optic"]["capex"] = 1 + (a_links - 1) * 1e-11
    return Candidate(model)


def stalled_two_paths(a_links: int, b_links: int) -> Candidate:
    """Every candidate, the default included, waits 30 s in a recipe step."""
    return Candidate(two_paths_model(a_links, b_links), ({"pause": {"seconds": 30}},))


def routed(a_links: int, b_links: int) -> Candidate:
    """Path A takes the first of two routes, in the order TOY_ROUTES names them.

    The step also reads the file TOY_SOURCE names.
    """
    capacities = {"north": 10, "south": 20}
    routes = {name: capacities[name] for name in os.environ["TOY_ROUTES"].split(",")}
    step = {"routes": routes, "source": os.environ["TOY_SOURCE"]}
    return Candidate(two_paths_model(a_links, b_links), ({"first_route": step},))
