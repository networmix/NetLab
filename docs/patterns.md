# Modelling patterns

Some questions have no field of their own in the language, but one more node or
demand answers them. Each pattern gives the question, a complete model, its
answer worked out by hand and what the answer leaves out.

The first two add a node that stands for no equipment, `Service` or `Records`,
and links to it. Name the real elements in `failures`. A selection such as `'**'`
also fails the added ones.

## A service at two sites

*Where do the clients go when one site fails, and is there room for them?*

Put a node for the service behind both sites and send the clients' demand to it.
The routing picks the nearer site.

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
  no-site   violated in 1 of 2 cases · healthy 110 Gb/s · worst 0 (lost 100%), case 1 · BW@90 0.000 · BAC 0.000
  one-site  violated in 1 of 2 cases · healthy 110 Gb/s · worst 100 (lost 9%), case 1 · BW@90 0.909 · BAC 0.909
  build/patterns/sites.run.json
```

Without a failure the clients use East. When East fails, the link to West must
carry 30 + 80 = 110 Gb/s and takes 100, so 10 Gb/s is lost. When both sites
fail, the 30 Gb/s of the service is lost. The 80 Gb/s for West itself is
excused, because its destination is down.

The links to `Service` carry nothing back. With capacity in both directions,
traffic between the sites could pass through `Service` as if it were a router.

**Limits.** All clients move, and as fast as the routing does. A cached DNS
answer or a health check that holds some of them back is not in the model. The
replies are not either: write them as demands from each site.

## A service that needs a data centre behind its site

*The edge site is up, but it is cut off from the data centres. Does the service
still answer?*

Send the demand to what the service needs, not to the edge site. Here `Records`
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
  service  violated in 1 of 2 cases · healthy 30 Gb/s · worst 0 (lost 100%), case 1 · BW@90 0.000 · BAC 0.000
  build/patterns/lookup.run.json
```

With both backbone links down, all 30 Gb/s still reaches `Edge1`, but none of it
reaches a data centre. The first question reports a healthy service, the second
one a dead service.

Do not use the data centre itself as the destination. If it fails, its demand is
excused and the bound holds.

**Limits.** If only `b1` fails, the model sends the users through `Edge2`. That is
right if `Edge1` then withdraws the address of the service. If it does not, its
users get no answer and the model does not show it. The demand also loads the
backbone with its full rate, so write the rate that really goes to the data
centre.

## Reaching the equipment during an outage

*When a failure fills the network, can the operators' tools still get through?*

Write the tools' traffic as a small demand beside the users' traffic, and bound
its own loss. This model asks with the lowest and with the highest priority. A
lower number is served first.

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
  last   violated in 1 of 2 cases · healthy 121 Gb/s · worst 100 (lost 17%), case 1 · BW@90 0.826 · BAC 0.826
  build/patterns/tools.run.json
```

One link remains with 100 Gb/s. In `last` the users take all of it and the tools
get 0 of 1. In `first` the tools get their 1 and the users 99. Both lose 21 Gb/s
in total, so only the bound on the tools tells them apart.

**Limits.** A session also needs the way back: write a second demand from B to A.
If B itself fails, its demand is excused and the bound holds, although nobody can
reach it. The answer does not change the length of the outage. If the repair waits
for the tools, set the end of the outage yourself.
