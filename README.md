# NetLab

NetLab runs models of networks and reports how much traffic each design
delivers, both when everything works and under the failures you describe. A
model is a YAML file with the network, the physical routes under it, the
traffic demands and the questions to answer. NetLab keeps the answers of each
run in a file together with the model they came from, and compares designs by
delivery, cost and power. You can work from the command line, in Python or in a
workspace in your browser.

The example on this page compares two ways to protect a connection between two
data centres. DC1 sends 80 Gb/s to DC2 through two points of presence, PoP1 and
PoP2. All four links have 100 Gb/s, and equal-cost multipath routing (ECMP)
sends 40 Gb/s along each path. Links `a` and `b` leave DC1 in the same duct and
share its first 3 km, so one cut can take both down. You could double the
capacity of the links or move `b` to a route of its own.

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

More capacity does not help, because the cut still takes both links. With
separate routes the path through PoP2 survives, and once routing has converged
it has room for all 80 Gb/s.

## Install

NetLab runs on macOS and Linux and requires Python 3.11 or later. CI tests
Python 3.11, 3.12 and 3.13 on Ubuntu and runs the UI checks on both Ubuntu
and macOS with Python 3.12.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install netlab
```

To generate a map from Census data or a traffic matrix by gravity or random hose,
install `'netlab[geography]'` instead.

When upgrading from 0.11, keep the original sources so that you can rebuild saved
models and run the studies again. See the [0.12 migration notes](https://github.com/networmix/NetLab/blob/v0.12.0/CHANGELOG.md#installation-files-and-models)
for the formats that changed.

ipSpace's `networklab` also installs a command called `netlab`. If you use
both, keep them in separate environments.

Run `netlab ui` to open the Shared duct study in your browser and compare its
three designs. The
[workspace guide](https://github.com/networmix/NetLab/blob/v0.12.0/ui/README.md#make-a-model-of-your-own)
explains how to make a model of your own.

## Run and build models from the command line

First write the model of the shared duct. The `physical` section describes the
routes, and `via` puts a link on one of them. The two questions fail link `a`
and the duct in turn, and `max_loss: 0` asks that no traffic is lost once
routing has converged.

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

Derive the other two designs from it, one with twice the capacity on every link
and one with link `b` on the separate route, and run all three.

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
  duct-cut     violated in 1 of 2 cases: max_loss 0 Gb/s · healthy 80 Gb/s · worst 0 (lost 100%), case 1 · BW@90 0.000 · BAC 0.000
               traffic lost with chance 100%, 100% of the offered volume · cases with positive demand deliver at least 0% of it with chance 90%
               max_loss 0 Gb/s broken with chance 100%
  single-link  held in 2 of 2 cases · healthy 80 Gb/s · no case loses traffic · BW@90 1.000 · BAC 1.000
  records/shared.run.json
upgraded
  duct-cut     violated in 1 of 2 cases: max_loss 0 Gb/s · healthy 80 Gb/s · worst 0 (lost 100%), case 1 · BW@90 0.000 · BAC 0.000
               traffic lost with chance 100%, 100% of the offered volume · cases with positive demand deliver at least 0% of it with chance 90%
               max_loss 0 Gb/s broken with chance 100%
  single-link  held in 2 of 2 cases · healthy 80 Gb/s · no case loses traffic · BW@90 1.000 · BAC 1.000
  records/upgraded.run.json
```

Each question has a line with its answer. Both questions check two cases: case 0
is the healthy network, and in case 1 the failure has happened. `held in 2 of 2
cases` means that all 80 Gb/s reached DC2 in both. In the shared and the
upgraded design the duct cut leaves nothing, so `duct-cut` is violated, with
case 1 as the worst.

NetLab divides each case's delivery by the healthy delivery and caps the share
at 1. `BW@90` is the largest share reached in at least 90% of the cases by
weight, and `BAC` is the [weighted mean of the shares](https://github.com/networmix/NetLab/blob/v0.12.0/metrics.md#capacity-and-delivered-bandwidth).
The lines below give the chances of a loss and of a broken bound.
These questions treat the failure as certain, so the numbers describe case 1 alone
and do not say how much of the time the network is up. A violated bound is an answer
like any other, and the command still exits with code 0.

The last line of each block names the run record, a file with the model, its
cases and their deliveries. A run never replaces an existing record: if
`records` already holds one of these names, the command stops before it solves
anything. Without `--output-dir`, every run gets a new directory,
`results/plans-1`, then `results/plans-2` and so on. After you edit a model and
run the directory again, `netlab diff results/plans-1 results/plans-2` shows
which answers changed.

`netlab build` runs a model that a TopoGen recipe generates. The
[command-line guide][cli] covers recipes, the exit codes and the other commands.

## Read the delivery in Python

This script runs the `duct-cut` question again in Python and compares the
answers with the records from the command line. Save it as `delivery.py` beside
`plans` and `records` and run `python delivery.py`.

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

A run gives its answers by question name, whether it was computed here or read
from a file. The delivery of a case is keyed by demand and has an exact `amount`
and the `unit` of rate that the model uses.

## Next steps

- [Run many models in Python][python] in separate worker processes, with a
  record for each.
- [Compare variants in a study][studies] by delivery, equipment cost, power or the
  largest multiple of the demand that they can carry. The [metrics][metrics] page
  defines each number, and a [study plan][plan] lets you check a comparison again
  later against its original inputs.
- [Measure the traffic lost over time][time], from a single failure to
  maintenance and staged releases.
- [Plan for a forecast that can be wrong][uncertain] and find out how often the
  network would lose traffic, and how much.
- [Model a service at two sites][patterns], a service that depends on a data
  centre, or the operators' access during an outage.
- Work in the [local workspace][workspace], where you can edit models, run them
  and see what each failure does to the network.
- Give an AI agent the [NetLab skill][skill], which shows the same commands and
  Python calls.

NetLab is built on four packages that can also be used on their own.
[NetLab-Model][model] defines the language of models and questions,
[NetGraph][graph] answers the questions about placement and capacity,
[NetLab-TopoGen][topogen] generates models from recipes, and
[NetLab-Sim][sim] simulates changes over time and supplies the BGP rules to NetGraph.

## Development

The [development guide][development] explains the setup, the checks and the
release. The [architecture][architecture] page describes how a run is carried out
and what its record holds. See also the [changelog][changelog]. NetLab is
available under the [MIT license][license].

The UI acceptance checks use Chromium and Node.js 22.12 or later on Linux and
macOS. Run them on a clean wheel installation with `make check-installed`.

[cli]: https://github.com/networmix/NetLab/blob/v0.12.0/docs/cli.md
[python]: https://github.com/networmix/NetLab/blob/v0.12.0/docs/python.md#run-model-jobs-in-python
[studies]: https://github.com/networmix/NetLab/blob/v0.12.0/docs/studies.md
[metrics]: https://github.com/networmix/NetLab/blob/v0.12.0/metrics.md
[plan]: https://github.com/networmix/NetLab/blob/v0.12.0/docs/study_plan.md
[time]: https://github.com/networmix/NetLab/blob/v0.12.0/docs/time_runs.md
[uncertain]: https://github.com/networmix/NetLab/blob/v0.12.0/docs/uncertain_demand.md
[patterns]: https://github.com/networmix/NetLab/blob/v0.12.0/docs/patterns.md
[workspace]: https://github.com/networmix/NetLab/blob/v0.12.0/ui/README.md
[skill]: https://github.com/networmix/NetLab/blob/v0.12.0/skills/netlab/SKILL.md
[model]: https://github.com/networmix/NetLab-Model/blob/v0.5.0/README.md
[graph]: https://github.com/networmix/NetGraph/blob/v0.30.0/README.md
[topogen]: https://github.com/networmix/NetLab-TopoGen/blob/v0.11.0/README.md
[sim]: https://github.com/networmix/NetLab-Sim/blob/v0.4.0/README.md
[development]: https://github.com/networmix/NetLab/blob/v0.12.0/docs/development.md
[architecture]: https://github.com/networmix/NetLab/blob/v0.12.0/dev/ARCHITECTURE.md
[changelog]: https://github.com/networmix/NetLab/blob/v0.12.0/CHANGELOG.md
[license]: https://github.com/networmix/NetLab/blob/v0.12.0/LICENSE
