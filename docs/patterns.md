# Modelling patterns

The language has no field for some questions about a network, but an additional node or
demand can express them, and others need several features together. This page shows four
such questions. Each section has a complete model, its answer worked out by hand and what the model leaves out.

The first two patterns add a node that stands for no equipment, `Service` or `Records`,
with links to it. In such models, name the real elements in `failures`, because a
selection such as `'**'` also fails the added ones.

## A service at two sites

*Where do the clients go when one site fails, and is there room for them?*

Put a node for the service behind both sites and send the clients' demand to it. The
routing then picks the nearer site.

```bash
cat > sites.yaml <<'YAML'
units: {rate: Gb/s, resolution: 1}
network:
  nodes: {Clients: {}, East: {}, West: {}, Service: {}}
  links:
    to-east: {ends: [Clients, East], capacity: 100}
    to-west: {ends: [Clients, West], capacity: 100, metric: 3}
    at-east: {ends: [East, Service], capacity: {East: 1000, Service: 0}}
    at-west: {ends: [West, Service], capacity: {West: 1000, Service: 0}}
domains:
  net: {nodes: '**', forwarding: {routing: shortest_paths, admission: none}}
demands:
  movable: {source: Clients, destination: Service, rate: 30}
  resident: {source: Clients, destination: West, rate: 80}
failures:
  east-down: {nodes: East}
  both-down: {nodes: [East, West], any: all}
questions:
  one-site: {type: placement, demands: '**', failures: east-down, max_loss: 0}
  no-site: {type: placement, demands: '**', failures: both-down, max_loss: 0}
YAML
netlab run sites.yaml --output-dir build/patterns
```

```text
sites
  no-site   violated in 1 of 2 cases: max_loss 0 Gb/s · healthy 110 Gb/s · worst 0 (lost 100%), case 1 · most excused 80 of 110 Gb/s, case 1 · BW@90 0.000 · BAC 0.000
            traffic lost with chance 100%, 100% of the offered volume · cases with positive demand deliver at least 0% of it with chance 90%
            max_loss 0 Gb/s broken with chance 100%
  one-site  violated in 1 of 2 cases: max_loss 0 Gb/s · healthy 110 Gb/s · worst 100 (lost 9%), case 1 · BW@90 0.909 · BAC 0.909
            traffic lost with chance 100%, 9.1% of the offered volume · cases with positive demand deliver at least 90.9% of it with chance 90%
            max_loss 0 Gb/s broken with chance 100%
  build/patterns/sites.run.json
```

Without a failure the clients use East. When East fails, the link to West would have to
carry 30 + 80 = 110 Gb/s. It takes 100, so 10 Gb/s is lost. When both sites fail, the 30
Gb/s of the service is lost, and the 80 Gb/s for West itself is excused, because its
destination is down.

The links to `Service` have no capacity in the other direction. Otherwise traffic
between the sites could pass through `Service` as if it were a router.

The model moves all clients to the other site as fast as the routing does. It leaves out
cached DNS answers and health checks, which hold some of them back. It also has no
replies. If they matter, add demands from each site to the clients.

## A service that needs a data centre behind its site

*The edge site is up, but it is cut off from the data centres. Does the service still
answer?*

Send the demand to what the service needs and not to the edge site. Here `Records`
stands for the data that both data centres hold.

```bash
cat > lookup.yaml <<'YAML'
units: {rate: Gb/s, resolution: 1}
network:
  nodes: {Users: {}, Edge1: {}, Edge2: {}, DC1: {}, DC2: {}, Records: {}}
  links:
    u1: {ends: [Users, Edge1], capacity: 100}
    u2: {ends: [Users, Edge2], capacity: 100, metric: 3}
    b1: {ends: [Edge1, DC1], capacity: 100}
    b2: {ends: [Edge2, DC2], capacity: 100}
    at-dc1: {ends: [DC1, Records], capacity: {DC1: 1000, Records: 0}}
    at-dc2: {ends: [DC2, Records], capacity: {DC2: 1000, Records: 0}}
domains:
  net: {nodes: '**', forwarding: {routing: shortest_paths, admission: none}}
demands:
  to-edge: {source: Users, destination: Edge1, rate: 30}
  to-records: {source: Users, destination: Records, rate: 30}
failures:
  backbone: {links: [b1, b2], any: all}
questions:
  edge: {type: placement, demands: to-edge, failures: backbone, max_loss: 0}
  service: {type: placement, demands: to-records, failures: backbone, max_loss: 0}
YAML
netlab run lookup.yaml --output-dir build/patterns
```

```text
lookup
  edge     held in 2 of 2 cases · healthy 30 Gb/s · no case loses traffic · BW@90 1.000 · BAC 1.000
  service  violated in 1 of 2 cases: max_loss 0 Gb/s · healthy 30 Gb/s · worst 0 (lost 100%), case 1 · BW@90 0.000 · BAC 0.000
           traffic lost with chance 100%, 100% of the offered volume · cases with positive demand deliver at least 0% of it with chance 90%
           max_loss 0 Gb/s broken with chance 100%
  build/patterns/lookup.run.json
```

With both backbone links down, all 30 Gb/s still reaches `Edge1`, but nothing reaches a
data centre. By the first question the service is healthy, while the second one shows
that it cannot answer.

The destination must not be the data centre itself. If the data centre failed, its
demand would be excused and the bound would hold.

If only `b1` fails, the model sends the users through `Edge2`. This is right if `Edge1`
withdraws the address of the service in that case. If it does not, its users get no
answer, and the model does not show it. The demand also loads the backbone with its full
rate, so give it the rate that really goes on to the data centre.

## Reaching the equipment during an outage

*When a failure fills the network, can the operators' tools still get through?*

Write the traffic of the tools as a small demand beside that of the users, and put a
limit on its own loss. This model asks once with the lowest priority for the tools and
once with the highest. A lower number is served first.

```bash
cat > tools.yaml <<'YAML'
units: {rate: Gb/s, resolution: 1}
network:
  nodes: {A: {}, B: {}}
  links:
    primary: {ends: [A, B], capacity: 100}
    spare: {ends: [A, B], capacity: 100}
domains:
  net: {nodes: '**', forwarding: {routing: shortest_paths, admission: none}}
demands:
  users: {source: A, destination: B, rate: 120, priority: 1}
  tools-last: {source: A, destination: B, rate: 1, priority: 2}
  tools-first: {source: A, destination: B, rate: 1, priority: 0}
failures:
  cut: {links: primary}
questions:
  last: {type: placement, demands: [users, tools-last], failures: cut, max_loss: [{demands: tools-last, limit: 0}]}
  first: {type: placement, demands: [users, tools-first], failures: cut, max_loss: [{demands: tools-first, limit: 0}]}
YAML
netlab run tools.yaml --output-dir build/patterns
```

```text
tools
  first  held in 2 of 2 cases · healthy 121 Gb/s · worst 100 (lost 17%), case 1 · BW@90 0.826 · BAC 0.826
         traffic lost with chance 100%, 17.4% of the offered volume · cases with positive demand deliver at least 82.6% of it with chance 90%
         priority 0: traffic lost with chance 0% · BW@90 1.000 · BAC 1.000
         priority 1: traffic lost with chance 100%, 17.5% of the offered volume · cases with positive demand deliver at least 82.5% of it with chance 90% · BW@90 0.825 · BAC 0.825
         max_loss 0 Gb/s for tools-first broken with chance 0%
  last   violated in 1 of 2 cases: max_loss 0 Gb/s for tools-last · healthy 121 Gb/s · worst 100 (lost 17%), case 1 · BW@90 0.826 · BAC 0.826
         traffic lost with chance 100%, 17.4% of the offered volume · cases with positive demand deliver at least 82.6% of it with chance 90%
         priority 1: traffic lost with chance 100%, 16.7% of the offered volume · cases with positive demand deliver at least 83.3% of it with chance 90% · BW@90 0.833 · BAC 0.833
         priority 2: traffic lost with chance 100%, 100% of the offered volume · cases with positive demand deliver at least 0% of it with chance 90% · BW@90 0.000 · BAC 0.000
         max_loss 0 Gb/s for tools-last broken with chance 100%
  build/patterns/tools.run.json
```

One link with 100 Gb/s remains. In `last` the users take all of it, and the tools get
nothing of their 1 Gb/s. In `first` the tools get their 1 Gb/s and the users 99. Both
questions lose 21 Gb/s in total, so only the limit on the tools tells them apart.

A session also needs the way back, which takes a second demand from B to A. If B itself
fails, its demand is excused and the bound holds, although nobody can reach B. The
answer does not affect how long the outage lasts. If the repair has to wait for the
tools, set the end of the outage yourself.

## Two sites over parallel backbone planes

*One of the planes goes down. How much traffic do the others carry, and what is lost?*

Give each site and each plane an AS number of its own, let BGP divide the traffic of a
site over the planes, and write one demand from site to site. A `centralized_te` mesh on
the same domain lays LSPs inside each plane.

```bash
cat > planes.yaml <<'YAML'
units: {rate: Gb/s, time: ms, resolution: 1}
network:
  nodes:
    S: {asn: 65101, ebgp_export: own}
    T: {asn: 65102, ebgp_export: own}
    plane: {expand: {vars: [{as: [65001, 65002]}, {at: [S, T]}]}, asn: $as}
  links:
    enter: {expand: {vars: [{as: [65001, 65002]}, {at: [S, T]}]}, ends: ['$at', 'plane[$as][$at]'], capacity: 400}
    long: {expand: {vars: [{as: [65001, 65002]}]}, ends: ['plane[$as][S]', 'plane[$as][T]'], capacity: 100}
domains:
  one-plane: {expand: {vars: [{as: [65001, 65002]}]}, nodes: 'plane[$as][*]', failure: {}}
  wan:
    nodes: '**'
    forwarding: {routing: bgp, igp: open_r, admission: none}
    drain: {soft: {metric: 1000, as_path_prepend: 2}}
    meshes: {te: {demands: '**', count: 16, routing: centralized_te, admission: none}}
demands:
  S-T: {source: S, destination: T, rate: 160}
failures:
  plane-down: {domains: 'one-plane[65001]'}
  site-down: {nodes: T}
maintenance:
  work: {select: {domains: 'one-plane[65001]'}, phases: [{drain: soft}], duration: 60000}
questions:
  drained: {type: placement, demands: '**', maintenance: {work: {any: 1}}}
  plane: {type: placement, demands: '**', failures: plane-down}
  site: {type: placement, demands: '**', failures: site-down}
YAML
netlab run planes.yaml --output-dir build/patterns
python - <<'PY'
from netlab_model import read_model

from netlab import StaticSelection, run

result = run(read_model("planes.yaml"), outputs=StaticSelection(loads=True))
for name in ("plane", "drained"):
    for case in result[name].cases:
        loads = case.loads["mesh", "wan/te"]
        sent = {link: int(rate.amount) for (link, at, _), rate in loads.items() if at == "S"}
        print(name, case.index, sent)
PY
```

```text
planes
  drained  during work of one-plane[65001] 100 of 160 Gb/s
  plane    healthy 160 Gb/s · worst 100 (lost 38%), case 1 · BW@90 0.625 · BAC 0.625
           traffic lost with chance 100%, 37.5% of the offered volume · cases with positive demand deliver at least 62.5% of it with chance 90%
  site     healthy 160 Gb/s · no case loses offered traffic · most excused 160 of 160 Gb/s, case 1 · BW@90 0.000 · BAC 0.000
  build/patterns/planes.run.json
plane 0 {'enter[65001][S]': 80, 'enter[65002][S]': 80}
plane 1 {'enter[65001][S]': 0, 'enter[65002][S]': 160}
drained 0 {'enter[65001][S]': 0, 'enter[65002][S]': 160}
```

The two planes share the demand equally. With plane 65001 down, BGP sends all 160 Gb/s
into the other one, which carries 100, so 60 Gb/s is lost. Planned work on the plane does
the same without a failure. The longer AS path of `as_path_prepend` moves the traffic to
the other plane, and the controller there lays its LSPs for all of it. With site T down
nothing counts as lost, because the traffic to it is excused. The last lines give what S
sends into each plane, in case 0 without a failure and in case 1 with it.

An equal split counts in whole units of `resolution`. Of 161 Gb/s one plane gets 81, the
one whose router comes first by address, so a plane with another name can get the odd unit.
See [settled BGP](https://github.com/networmix/NetLab-Model/blob/v0.5.0/docs/language.md#settled-bgp).

If one controller lays the LSPs over all planes, no BGP is needed. Leave out `asn` and
`ebgp_export` on the nodes and write one mesh over the sites and planes:

```yaml
  wan:
    nodes: '**'
    drain: {soft: {metric: 1000}}
    meshes: {te: {demands: '**', count: 16, routing: centralized_te, admission: none, prefer_headroom: true}}
```

The failure of the plane again leaves 100 of 160 Gb/s. The planned work now delivers all
160 Gb/s, because the controller leaves on the drained plane what the other one cannot
take. It can also cross from one plane to another at a site, which separate
controllers cannot.

A demand of 80 Gb/s inside each plane, without the sites, says that the planes are
separate networks. NetLab-Model refuses a question in which a failure or work can take out
an end of such a demand. If the failure of plane 1 is `plane-down` and its routers are
`S` and `T`, the message is:

> Question 'plane' has demands in 2 networks that no link joins, and failures
> 'plane-down' can take down plane[1]/S, an end of demand 'plane[1]/S-T'. No traffic
> moves from one network to another. If they carry the same traffic, as backbone
> planes do, write demands between sites that enter all of them. If they are separate,
> ask about each in its own question, or write max_excused to judge them together

Failures of links are answered in that form, but a plane that loses its only path between
two sites then loses its traffic. With an AS for each plane, or one controller, the site
sends it into the other plane.

The planes have one controller for all, with one period and phase in a time question, but
each AS has a placement of its own. With `ebgp_export: own` a site announces only its own
address, as a data center does that carries no traffic of others. Without it, a third site
could carry traffic from one plane to the other after several failures. If two demands of
the same priority then cross two planes in opposite order, a case can have no result,
because it could settle in more than one state. See [what an AS
announces](https://github.com/networmix/NetLab-Model/blob/v0.5.0/docs/language.md#what-an-as-announces).

All planes can also have one AS number, with `asn: 65001` in place of `asn: $as` on
`plane`. No link joins the planes, so each still has an IGP, iBGP and LSPs of its own, and
the results above stay the same. The difference shows if a third site announces every
route and joins the planes after several failures. The path from one plane to the other
then has 65001 twice. The routers of a plane refuse a route with their own number, so the
traffic is lost, while planes with different numbers carry it. With `allowas_in: 1` on
`plane` they accept the route and carry it too. If a link joins two planes of one number,
they are one AS with one IGP.

Sites with one AS number need `allowas_in: 1` on S and T to reach each other at all. A
soft drain with `as_path_prepend: 2` on a site repeats its number twice more, so during
that work the other sites reach it only with `allowas_in: 3`. `netlab check` warns about
a node that has no route for this reason, without a failure and in the maintenance states
of placements. See [what an AS
accepts](https://github.com/networmix/NetLab-Model/blob/v0.5.0/docs/language.md#what-an-as-accepts).
