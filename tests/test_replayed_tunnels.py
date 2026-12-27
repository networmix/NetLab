"""A replay gives each LSP the units that its number says.

NetLab-Sim runs no admission control, so the units are counted here. Random networks
carry demands over meshes that admit what fits, and each link fails in turn.
"""

import copy
import random
from collections import defaultdict

import netlab_model as nm
import pytest
from ngraph import Outputs
from ngraph.frontend import run

from tests.test_settled_tunnels import document


def replayed(doc, **facts):
    """What each LSP gets and delivers, by failed link and by demand."""
    doc = copy.deepcopy(doc)
    for node in doc["network"]["nodes"].values():
        node.update(facts)
    model = nm.build_model(doc)
    request = nm.ask(model, "replay")
    result = run(request, outputs=Outputs(by_tunnel=True), workers=1)
    (study,) = nm.attach(model, request, result).studies
    names = model.demands.address(request.demands.rows)
    links = study.cases.links
    cases = range(1 + len(doc["network"]["links"]))
    return {
        "".join(model.links.address(links.targets_at(case))): {
            names[row.position]: row.value for row in study.output("by_tunnel", case)
        }
        for case in cases
    }


def numbered(amounts, lsps, count):
    """The units of each demand on each of the `count` LSPs if `lsps` are in use."""
    rows, unit = [], 0
    for amount in amounts:
        row = [0] * count
        for _ in range(amount if lsps else 0):
            row[lsps[unit % len(lsps)]] += 1
            unit += 1
        rows.append(row)
    return rows


def check(seed, kind):
    draw = random.Random(f"{seed} {kind}")
    doc = document(draw, kind, "shortest_paths")
    (domain,) = doc["domains"].values()
    for policy in (domain["forwarding"], *domain["meshes"].values()):
        policy["admission"] = "controlled"
    doc["failures"] = {"each": {"links": "**", "any": 1, "effect": "down"}}
    placed = {"type": "placement", "demands": "**"}
    doc["questions"] = {
        "base": placed,
        "replay": {**placed, "failures": "each", "forwarding": {"from": "base"}},
    }
    facts = {name: draw.random() < 0.5 for name in ("local_repair", "switchover")}
    still = replayed(doc, local_repair=False, switchover=False)
    moved = replayed(doc, **facts)
    groups = defaultdict(list)
    for mesh, policy in domain["meshes"].items():
        for name in sorted(policy["demands"]):
            demand = doc["demands"][name]
            groups[mesh, demand["source"], demand["destination"]].append(name)
    for (_, head, _), names in groups.items():
        healthy = [still[""][name] for name in names]
        amounts = [sum(lsp.assigned for lsp in row) for row in healthy]
        count = len(healthy[0])
        # An LSP that found no capacity is down from the start.
        laid = [i for i, lsp in enumerate(healthy[0]) if lsp.status == "up"]
        for link, rows in still.items():
            # Nobody reacts. What was admitted fits, so only broken LSPs lose.
            up = [lsp.status == "up" for lsp in rows[names[0]]]
            units = numbered(amounts, laid, count)
            assert [[x.assigned for x in rows[name]] for name in names] == units
            assert [[x.delivered for x in rows[name]] for name in names] == [
                [n if ok else 0 for n, ok in zip(row, up, strict=True)] for row in units
            ]
            near = bool(link) and head in doc["network"]["links"][link]["ends"]
            left = [i for i in range(count) if up[i]]
            if not facts["local_repair" if near else "switchover"] or near and not left:
                # A head whose LSPs all start with the broken link goes on using them.
                left = laid
            assert [[x.assigned for x in moved[link][name]] for name in names] == (
                numbered(amounts, left, count)
            ), (seed, link, facts)


@pytest.mark.parametrize(
    "kind", ["one demand", "several demands", "several meshes", "up to", "everything"]
)
def test_units_follow_the_numbers_of_the_lsps(kind):
    for seed in range(40):
        check(seed, kind)
