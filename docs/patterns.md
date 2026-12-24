# Modelling patterns

Some questions have no field of their own in the language, but a small addition
to the network or the demands answers them. Each pattern gives the question, a
complete model, its answer worked out by hand and what the answer leaves out.

Most patterns add a node or a link that stands for no equipment. Name the real
elements in `failures`. A selection such as `'**'` also fails the added ones.

## Demand that is higher by day

*A link is taken out for ten hours from midnight. What does the work cost once
the morning traffic arrives?*

Give the extra daytime demand its own source, and switch that source off for
the night.

```bash
cat > day.yaml <<'YAML'
units: {rate: Gb/s, time: s, resolution: 1}
network:
  nodes: {A: {}, B: {}, Day: {}}
  links:
    ab: {count: 4, ends: [A, B], capacity: 100}
    to-day: {ends: [Day, A], capacity: 1000}
rules:
  - {nodes: '**', set: {detection_time: 0, fib_update_time: 0, local_repair: true}}
domains:
  net:
    nodes: '**'
    spf_delay: 0
    forwarding: {routing: shortest_paths, admission: none}
    drain: {hard: exclude}
demands:
  base: {source: A, destination: B, rate: 192}
  day-extra: {source: Day, destination: B, rate: 128}
failures:
  night: {nodes: Day}
maintenance:
  swap: {select: {links: 'ab[1]'}, drain: hard, duration: 36000}
questions:
  work:
    type: loss_over_time
    demands: '**'
    horizon: 86400
    maintenance: [swap]
    outages: [{failures: night, start: 0, end: 28800}]
YAML
netlab run day.yaml --output-dir build/patterns
```

```text
day
  work  lost 144000 Gb/s·s, stable from 36000 s
  build/patterns/day.run.json
```

At night A sends 192 Gb/s and three links carry 300. From 08:00 to 10:00 the
offer is 192 + 128 = 320 Gb/s, so 20 Gb/s is lost for 7200 s: 144000 Gb.

**Limits.** Write one outage for each night. Keep the three timers at zero. When
`Day` returns, it needs `spf_delay` and its `fib_update_time` to install its
routes, and that shows as a loss every morning that no real network has. A
maintenance `gate` does not look ahead: at midnight it sees the night demand
and admits this work.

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

## A link that loses a small share of packets

*How much traffic does a link lose if it drops 1% of its packets?*

Split the link into two parts of 99 and 1, send 1% of its traffic to the small
part and drop what goes there. Routing does not see a `drop`, so the traffic
stays.

```bash
cat > lossy.yaml <<'YAML'
units: {rate: Gb/s, resolution: 0.25}
network:
  nodes: {A: {}, B: {}}
  links:
    good: {ends: [A, B], capacity: 100}
    worn-rest: {ends: [A, B], capacity: 99}
    worn-part: {ends: [A, B], capacity: 1}
domains:
  net:
    nodes: '**'
    forwarding:
      routing: shortest_paths
      admission: none
      allocation: weighted
      edge_weights: worn
      weights:
        worn:
          entries:
            - {router: A, link: good, value: 100}
            - {router: A, link: worn-rest, value: 99}
            - {router: A, link: worn-part, value: 1}
demands:
  users: {source: A, destination: B, rate: 150}
failures:
  one-percent: {links: worn-part, effect: drop}
questions:
  loss: {type: placement, demands: users, failures: one-percent}
YAML
netlab run lossy.yaml --output-dir build/patterns
```

```text
lossy
  loss  healthy 150 Gb/s · worst 149.25 (lost 0.5%), case 1 · BW@90 0.995 · BAC 0.995
  build/patterns/lossy.run.json
```

Each half of the 150 Gb/s is 75. The worn link loses 1% of its half, 0.75 Gb/s,
and 149.25 arrive.

The weights are necessary. Without them the router splits the traffic equally
over three links and loses traffic even when nothing fails. List every link of
the group on the router at each end that sends over it. Other routers keep the
equal split. Set `units.resolution` well below the loss you expect.

**Limits.** The answer counts lost packets. It does not say what applications
get: TCP slows down far more than 1% on such a link. Do not decide from this
number alone to keep the link in service. The pattern needs `shortest_paths`. A
TE controller chooses the links itself, and the small part no longer gets 1%.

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
  last: {type: placement, demands: [users, tools-last], failures: cut, max_loss: {tools-last: 0}}
  first: {type: placement, demands: [users, tools-first], failures: cut, max_loss: {tools-first: 0}}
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
