# Modelling patterns

The language has no field for some questions about a network, but an additional node or
demand can express them. This page shows three such questions. Each section has a
complete model, its answer worked out by hand and what the model leaves out.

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
  no-site   violated in 1 of 2 cases: max_loss 0 Gb/s · healthy 110 Gb/s · worst 0 (lost 100%), case 1 · most excused 80 Gb/s, case 1 · BW@90 0.000 · BAC 0.000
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
