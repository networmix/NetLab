# NetLab

**To keep 80 Gb/s flowing after a duct cut, should you double link capacity
or separate the fibres?** NetLab runs network models and records what each
design delivers under the failures you specify.

In this example, data centre DC1 sends 80 Gb/s to data centre DC2 through
two points of presence, PoP1 and PoP2. With four 100 Gb/s links, equal-cost
multipath routing (ECMP) sends 40 Gb/s along each path. Links `a` and `b`
share the first 3 km of duct from DC1.

```
    /-- a -- PoP1 -- c --\
DC1                       DC2
    \-- b -- PoP2 -- d --/
```

| Design | Healthy | Link `a` down | Duct cut |
| --- | ---: | ---: | ---: |
| Shared duct, 100 Gb/s per link | 80 Gb/s | 80 Gb/s | 0 Gb/s |
| Shared duct, 200 Gb/s per link | 80 Gb/s | 80 Gb/s | 0 Gb/s |
| Separate routes, 100 Gb/s per link | 80 Gb/s | 80 Gb/s | 80 Gb/s |

Separate the fibres. A cut through the original duct leaves the PoP2
path intact. Either path alone has room for all 80 Gb/s once routing
converges.

## Install

Use Python 3.11–3.13.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install netlab
```

Install `'netlab[sim]'` instead to run questions about loss over time.

NetLab includes the local workspace. Run `netlab ui` to open the duct-cut
example, or follow the [workspace quickstart](https://github.com/networmix/NetLab/blob/v0.11.0/ui/README.md#install-and-open)
to open your project.

If you also use ipSpace's `networklab`, keep it in a separate environment.
Both packages install a `netlab` command.

## Run and build models from the command line

Create the shared-duct model. Its two questions require zero traffic
loss after routing converges.

```bash
mkdir plans
cat > plans/shared.yaml <<'YAML'
units: {rate: Gb/s, length: km, resolution: 1}
physical:
  West: {}
  Junction: {}
  North: {}
  South: {}
  duct: {ends: [West, Junction], length: 3}
  north-tail: {ends: [Junction, North], length: 17}
  south-tail: {ends: [Junction, South], length: 22}
  north-route: {ends: [West, North], segments: [duct, north-tail]}
  south-route: {ends: [West, South], segments: [duct, south-tail]}
  bypass: {ends: [West, South], length: 28}
network:
  nodes:
    DC1: {location: West}
    PoP1: {location: North}
    PoP2: {location: South}
    DC2: {}
  links:
    a: {ends: [DC1, PoP1], capacity: 100, metric: 1, via: north-route}
    b: {ends: [DC1, PoP2], capacity: 100, metric: 1, via: south-route}
    c: {ends: [PoP1, DC2], capacity: 100, metric: 1}
    d: {ends: [PoP2, DC2], capacity: 100, metric: 1}
domains:
  wan: {nodes: '**', forwarding: {routing: shortest_paths, admission: none}}
demands:
  sync: {source: DC1, destination: DC2, rate: 80}
failures:
  a-down: {links: a}
  duct-down: {physical: duct}
questions:
  single-link: {type: placement, demands: sync, failures: a-down, max_loss: 0}
  duct-cut: {type: placement, demands: sync, failures: duct-down, max_loss: 0}
YAML
```

Make two copies of the model. Double each link's capacity in one. In
the other, put link `b` on the separate physical route. Run all three.

```bash
sed 's/capacity: 100/capacity: 200/g' plans/shared.yaml > plans/upgraded.yaml
sed 's/via: south-route/via: bypass/' plans/shared.yaml > plans/rerouted.yaml
netlab run plans --output-dir records
```

```text
rerouted
  duct-cut     held in 2 of 2 cases · healthy 80 Gb/s · no case loses traffic · BW@90 1.000 · BAC 1.000
  single-link  held in 2 of 2 cases · healthy 80 Gb/s · no case loses traffic · BW@90 1.000 · BAC 1.000
  records/rerouted.run.json
shared
  duct-cut     violated in 1 of 2 cases · healthy 80 Gb/s · worst 0 (lost 100%), case 1 · BW@90 0.000 · BAC 0.000
  single-link  held in 2 of 2 cases · healthy 80 Gb/s · no case loses traffic · BW@90 1.000 · BAC 1.000
  records/shared.run.json
upgraded
  duct-cut     violated in 1 of 2 cases · healthy 80 Gb/s · worst 0 (lost 100%), case 1 · BW@90 0.000 · BAC 0.000
  single-link  held in 2 of 2 cases · healthy 80 Gb/s · no case loses traffic · BW@90 1.000 · BAC 1.000
  records/upgraded.run.json
```

NetLab prints each model's name, a line for each question and the record
path. Each question checks two cases. Case 0 is healthy, with all links up.
Case 1 removes link `a` alone (`single-link`) or cuts the duct
(`duct-cut`). `held in 2 of 2 cases` means all 80 Gb/s reached DC2 in
both cases. In the shared and upgraded designs, the duct cut leaves 0 Gb/s
and `violated in 1 of 2 cases` names it as case 1. `BW@90` is the share of
the healthy delivery available with probability 90%, and `BAC` is the
[average share](metrics.md#bandwidth-at-an-availability-level).
The command completes successfully even when a design violates the bound.
Each `.run.json` records the model, the cases and their deliveries. Open
one with `read_run` to read answers by question name.

For repeated runs, omit `--output-dir records`. Each invocation saves its
own directory, starting with `results/plans-1`. With an explicit directory,
choose unused filenames for all records and plans. After editing a model and
running the directory a second time, use
`netlab diff results/plans-1 results/plans-2` to see which answers changed.

Use `netlab build` when you want to generate models from a TopoGen recipe
and run their questions in one command. See the [command-line guide][cli]
for batch inputs, verdicts and recipe examples.

## Read the delivery in Python

Save this as `delivery.py` and run `python delivery.py` in the same directory.
It prints the healthy and duct-cut rates for each model and checks them
against the published runs.

```python
from pathlib import Path

from netlab_model import read_model

from netlab import read_run, run

for design in ("shared", "upgraded", "rerouted"):
    model = read_model(f"plans/{design}.yaml")
    local = run(model, names="/duct-cut")["duct-cut"]
    saved = read_run(Path(f"records/{design}.run.json"))["duct-cut"]
    assert local.status == saved.status == "answered"
    assert local.verdict == saved.verdict
    healthy, after_cut = (case.delivered["sync"] for case in local.cases)
    assert (healthy, after_cut) == tuple(case.delivered["sync"] for case in saved.cases)
    print(f"{design}: {healthy.amount} -> {after_cut.amount} {after_cut.unit}")
```

```text
shared: 80 -> 0 Gb/s
upgraded: 80 -> 0 Gb/s
rerouted: 80 -> 80 Gb/s
```

The same question lookup works on a row returned by `run_jobs`.
Each delivery has an exact `amount` and the model's rate `unit`.

## Next steps

- [Run model jobs in Python][python] to publish records from separate worker processes.
- [Compare designs in a study][studies] with [metrics][metrics] for delivery,
  equipment cost, power and the largest demand multiplier the routing policy can support.
- [Save and reopen a checked comparison](https://github.com/networmix/NetLab/blob/v0.11.0/docs/study_plan.md) with its original
  inputs, published runs and independently retained plan digest.
- [Measure traffic lost before convergence][time] with the optional `netlab[sim]` extra.
- [Plan for a forecast that can be wrong][uncertain]: how often the network loses traffic
  and how much, with the interval of each share.
- [Modelling patterns][patterns] answer questions that have no field of their own: a service
  at two sites, one that needs a data centre, the operators' access during an outage.
- Try [Static and timed cut](https://github.com/networmix/NetLab/blob/v0.11.0/ui/README.md#compare-a-case-with-recorded-delivery)
  in the local workspace to compare a static case with recorded delivery in each
  interval. Running the example requires NetLab-Sim. The base
  installation can open saved results.
- [External-client skill](https://github.com/networmix/NetLab/blob/v0.11.0/skills/netlab/SKILL.md) shows the same public commands
  and Python calls for automation.

[NetLab-Model][model] defines the model and its questions. [NetGraph][graph]
solves placement and capacity questions, [NetLab-TopoGen][topogen] generates
models from recipes, and [NetLab-Sim][sim] simulates changes over time.

## Development

See [developer setup and checks][development], the [model fixtures][fixtures]
and the [run record format][records]. [Changelog][changelog] · [MIT license][license]

[cli]: docs/cli.md
[python]: docs/python.md
[studies]: docs/studies.md
[metrics]: metrics.md
[time]: docs/time_runs.md
[patterns]: docs/patterns.md
[uncertain]: docs/uncertain_demand.md
[model]: https://github.com/networmix/NetLab-Model/blob/v0.4.1/README.md
[graph]: https://github.com/networmix/NetGraph/blob/v0.29.0/README.md
[topogen]: https://github.com/networmix/NetLab-TopoGen/blob/v0.10.1/README.md
[sim]: https://github.com/networmix/NetLab-Sim/blob/v0.3.0/README.md
[development]: docs/development.md
[fixtures]: tests/data/README.md
[records]: dev/ARCHITECTURE.md#run-records
[changelog]: CHANGELOG.md
[license]: LICENSE
