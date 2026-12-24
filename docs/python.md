# Run NetLab models in Python

Use `run` to answer questions in the current Python process, `run_jobs`
to publish independent rows, and `read_run` to open a published file.
Use `preview` to validate inputs or build an effective model before solving.
Read answers by question name. Run the examples
from the NetLab source tree with the [development environment](development.md)
active. Save each example as a Python script.

## Read Study, Tables and Case

The screen functions in `netlab.views` read checked publications, using the
same requests and results as [`netlab screens`](cli.md#export-the-study-tables-and-cases).
Create the record with
`netlab run docs/examples/study/capacity.yaml --output-dir build/cli/capacity`.

```python
from netlab import read_run
from netlab.views import ScreenStudy, check_screen_request, study_view

run = read_run("build/cli/capacity/capacity-1.run.json")
study = ScreenStudy.from_runs([run])
request = check_screen_request("study", {"selection": {"question": "placed"}})
answer = study_view(study, **request)
```

In the answer, `bottleneck` joins the rows that one boundary holds at their
[maximum scale](cli.md#what-holds-the-maximum-scale). Each of its `boundaries`
has the rows with their own scale, limit and corridors.

`extra_capacity` compares two variants by [what the extra capacity
buys](studies.md#what-extra-capacity-buys): the baseline and the first other
variant, or the `before` and `after` of `pair` in the request. It is `None` when no
row has a price of equipment, a limit or a mean delivery at the planned demand.

`healthy_load` of a variant is the traffic that its rows offer and deliver with
nothing failed, even if that case has no weight. Shares such as `BAC` and
`BW@90` of two variants describe one question only at one offered load, so
`load_comparison` compares the loads of rows with the same other coordinates,
pair by pair. Its `status` is `different`, `unknown` when a reading is missing,
or `same_total`. An equal total does not show that the demands are equal. The
answer, each variant beside the baseline and each `bac` claim have their own
`load_comparison`. The text of a claim says `At different offered loads` with
the loads of the first pair that differs.

Pass a table query from Study to `table_view` and a case query to
`case_screen_view`. Both accept a loader that opens a run by its record
revision. Study also takes its failure member and composition queries.
`ScreenConflict` signals that the requested study snapshot or record has
changed.

To transfer screen readings between processes, use `screen_summary(run)`
and pass the resulting JSON data to `ScreenStudy.from_summaries`. Treat
the summary format as version-specific. `screen_report` selects screen
settings and can attach a plan title and row coordinates. Use
`screen_snapshot` to identify a study from the expected row names, the
ready revisions in plan order and those settings.

A server can cache `failure_population_view(run, summary)` and pass the
cached data through `study_view`'s `populations` callback, keyed by record
revision. When one process holds the open record, send it the options
returned by `prepare_case_screen` and read each request through the same
`RunExplorer.case_screen`.

`prepare_study_input` takes a job naming a source file, its permitted input
digests and recipe steps. It returns the expanded jobs together with their
coordinate labels and report settings for a draft preview or batch controller.

## Run a NetLab-Model model in Python

Load a model with NetLab-Model's `read_model` or construct one with
`build_model`. A local run needs neither an output file nor a worker process.

```python
from netlab_model import read_model

from netlab import run

model = read_model("tests/data/models/placement_diamond.yaml")
result = run(model, names="/stale")
stale = result["stale"]
assert stale.status == "answered"
_, cut = stale.cases
delivery = cut.delivered["d"]
print(f"{delivery.amount} {delivery.unit}")  # 5 Gb/s
```

Case 1 cuts one of two equal-cost branches. The kept forwarding still sends
half of the 10 Gb/s offer to that branch, so only 5 Gb/s arrives.

### Select questions

Pass a single selector or a sequence of selectors as `names`. With an
empty selection, NetLab runs all leaf questions. Each selector must resolve
to one leaf under NetLab-Model's address rules. For example, `stale` and
`/stale` identify the same top-level question. Use an address such as
`/night/grow` for a nested question, or a pattern such as `**/grow` when it
has exactly one match. A missing, ambiguous or group selector refuses the
run before solving. NetLab runs required answers first. The model determines
which references need an answer. For example, selecting `stale` alone
uses the forwarding definition of `healthy` and runs only `stale`.

Iterating a `Run` yields canonical question names in execution order.
Use `result[name]` to get an outcome. An invalid selector raises
`netlab_model.Refused`. A valid question absent from the run, or a lookup
on a run without an effective model, raises `KeyError`. Membership and
`get(name, default)` handle these misses and non-text keys.

### Read outcomes and cases

Check `outcome.status` before reading measurements. An `answered`
outcome can have a `held` or `violated` `verdict`. A `refused`
outcome has `issues` with rules, messages and source locations when
available. In an issue's `places`, line and column are one-based (zero
if unknown), and a list position uses `{"position": i}` in `key_path`.
A `not_answered` outcome names its `missing_inputs`, such
as a scale search that was refused. Both expose a display `reason`.
Independent questions can still answer.

For placement, `case.offered`, `case.delivered` and `case.excused` are
keyed by demand address. Each quantity has an exact `Fraction` amount and
a unit. `case.leaves` gives the rates of each expanded flow. `case.pairs`
gives independent source and destination pairs for a maximum-flow answer.
A maximum-scale multiplier is dimensionless. The answer's `q` is the
solver's rate quantum. The quantities already include it. For example, a
79.9 Gb/s bypass at q = 1/2 Gb/s carries 159 quanta after a cut and reads as
159/2 Gb/s. A measured zero is a quantity. A failed case has a `failure`
and reading a measurement from it raises `ValueError`.

Use `case.study` and `case.state` with `case.index`. The same failure
study can run under several maintenance states. A report that requires
one study rejects a name shared by multiple states.
`case.causes` identifies the failures, effects and affected elements.
Read `case.weight` with `case.weight_kind`. The weight is a `Fraction`
probability for `"chance"` or an integer draw count for `"occurrences"`.

Failures with the same consequences share one case, and `case.causes` lists the
causes of all of them. `case.cause_weights` tells them apart. It pairs each set
of causes that happened together with its exact weight, in the unit of
`case.weight`. The weights add up to `case.weight`. For a drawn study they are
counts of draws, so divide by `case.iterations` for a share. An empty set names no cause. Check
`case.causes_known` before counting it as no failure. For example, a replayed
table may have a link down without recording why. Its empty set still carries
the weight of the case. A case that never happens, such as a healthy
case kept only as the reference, has no sets. A failure of an element that
carries nothing changes nothing, so its cause belongs to the healthy case.
`case.down`, `case.drop` and `case.circuits` are empty there, and reports use
that case as the healthy reference. If the
[demand is drawn](uncertain_demand.md), each draw is a case of its own with its
own causes, and the healthy reference is the network at the mean demand.

### Link a case to the physical network

For the [shared-duct example](../README.md#run-and-build-models-from-the-command-line),
get the cut with `read_run("records/shared.run.json")["duct-cut"].cases[1]`.
Pass its model and case to `topology(cut.model, case=cut)`. The overlay
requires the case's own model instance. `wires_over("duct")` follows route
segments and returns the two wire IDs in model order. Wire IDs include
the link address and both endpoints, preserving parallel wires.
Membership in the route describes the structure. Read `effects` and
`cut.causes` for what the cut did and why. Use case demand and direction
readings for offered, delivered, excused or loaded rates when available.
Aggregate link loads describe traffic on each direction. A demand's
individual route cannot be recovered from those totals.

### Set execution options

Pass one or a sequence of prepared NetLab-Model `Results` to a direct
`run` and set the NetGraph thread budget with `workers=`. For static
diagnostics use `StaticSelection(loads=True)`.
For a computed placement, `case.loads` gives physical rates keyed first by
`(kind, address)` of the scope and then by `(link, sender, receiver)`
of the wire. The receiver is `None` when the link and sender identify
the direction. Requesting either `loads` or `edge_flows` keeps these
loads. For `max_scale`, request `loads` to keep the directions of the best
feasible probe of each case. With no feasible scale there are no loads.
By default a published search keeps loads for the reference and the worst
cases. Check `case.has_loads` before reading them. `case.capacities` gives,
under the same wire keys, the capacity that the case leaves in each direction.
It is the number that `max_utilization` is judged by: live circuits keep their
share, rounded down to whole units of the answer's quantum `q`, and a direction
that failed, drops its traffic or is hard-drained has zero. The bound reads the
whole placement, so add the loads of all scopes before you divide. Every record
gives these capacities, also one saved without loads. Use `TimeSelection` for [time outputs](time_runs.md).
The settings take typed selections. Their constructors validate flags,
and `run` and `ModelJob` reject raw dictionaries as output settings.
`Run.outputs` and `Run.time_outputs` expose reusable immutable
selections when present. The live outcome's `answer` holds the attached
model answer, with native diagnostics when supplied.

The model defines the units, scale search and draw settings. The default
rate unit is Gb/s and the default time unit is s. For static questions,
`units.resolution` defaults to `auto` and `units.precision` defaults to
0.001. Set `units.resolution` to fix the rate quantum. Placement and replay
round capacities down and offers up. A direction with positive capacity
smaller than one quantum is refused. A demand's `exclude` and a `max_flow`
question's `exclude` restrict eligible paths. A scale question's own
`resolution` sets its multiplier grid and `up_to` caps the search.
Use `model.with_seed(question, seed)` to change a draw, or pass its
resulting document to a job. See [time runs](time_runs.md) for seed
batches and exact time readings.

## Count the loss of each kind of failure

A kind is one failure rule, as `cause["failure"]` names it. In this triangle a
duct cut and a failure of its link have the same consequences, so one case
holds both. The policy cuts a duct with probability 3/4 and a link with 1/4.

```python
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import yaml

from netlab import ModelJob, read_run, run_jobs
from netlab.views import ScreenStudy, table_view

MODEL = """
physical:
  A: {}
  B: {}
  C: {}
  short: {ends: [A, C], length: 10}
  long: {ends: [A, B], length: 10}
network:
  nodes: {a: {location: A}, b: {location: B}, c: {location: C}}
  links:
    ab: {ends: [a, b], capacity: 10, via: long}
    bc: {ends: [b, c], capacity: 10}
    ac: {ends: [a, c], capacity: 6, via: short}
domains:
  net:
    nodes: '**'
    forwarding: {routing: centralized_te, admission: controlled}
demands: {d: {source: a, destination: c, rate: 14}}
failures:
  mix:
    modes:
      - {weight: 3, failures: [{physical: [short, long], any: 1}]}
      - {weight: 1, failures: [{links: '**', any: 1}]}
questions: {fit: {type: placement, demands: d, failures: mix}}
"""

if __name__ == "__main__":
    job = ModelJob("fit", yaml.safe_load(MODEL), Path("build/fit.run.json"))
    run_jobs([job])
    result = read_run(job.output)

    loss = defaultdict(Fraction)
    for case in result["fit"].cases:
        offered = sum(rate.amount for rate in case.offered.values())
        lost = offered - sum(rate.amount for rate in case.delivered.values())
        for causes, weight in case.cause_weights:
            kinds = {cause["failure"] for cause in causes}
            empty = "No failure" if case.causes_known else "Cause not recorded"
            loss[" + ".join(sorted(kinds)) or empty] += weight * lost
    for kind, amount in loss.items():
        print(kind, amount)
    # mix/modes/[0]/failures/[0] 9/2
    # mix/modes/[1]/failures/[0] 5/3

    table = table_view(
        ScreenStudy.from_runs([result]),
        selection={"question": "fit"},
        table="cases",
        group_by=["kind"],
        value="lost",
    )
    for row in table["rows"]:
        print(row["kind"], row["weight"]["exact"], row["lost"].get("exact"))
    # No failure 0/1 None
    # mix/modes/[0]/failures/[0] 3/4 6/1
    # mix/modes/[1]/failures/[0] 1/4 20/3
```

The first result is the expected loss in Gb/s that each kind contributes. The
sum over all kinds is the expected loss of the study. For a drawn study, divide
it by `case.iterations`. The set `kinds` counts the loss of a combination once,
also if one rule took several elements, as with `any: 2`. A combination of two
kinds is a kind of its own here: how much of its loss belongs to each rule is
not in the answer.

The table is the short way to the same numbers. It gives the weight of each
kind and the mean loss when it happens. Their product is the number above: 3/4
of 6 is 9/2, and 1/4 of 20/3 is 5/3. For a drawn study the weight here is also a
count of draws.

## Run model jobs in Python

`ModelJob` and `run_jobs` run independent rows in spawned processes.
`processes` limits concurrent tasks. `workers` limits threads in each
row's solver. Place script entry points under `if __name__ == "__main__"`
so the workers can import the module safely.

For recipes with shared steps, NetLab groups rows by their longest
shared sequence. With three or more processes it can build several
groups at once while solving finished rows. Each builder keeps its own
checkpoints, so different groups may repeat the same built-in steps.
A shared sequence containing a custom step keeps shared builds on one
worker. If a builder dies, its current row fails and the replacement
rebuilds missing checkpoints from the checked inputs. Published rows
remain available. The batch and plan keep submission order.

```python
from pathlib import Path

from netlab import StaticSelection

from netlab import ModelJob, read_run, run_jobs

if __name__ == "__main__":
    source = Path("tests/data/models/placement_diamond.yaml")
    job = ModelJob(
        "kept",
        source,
        Path("build/kept.run.json"),
        names="/stale",
        workers=1,
        timeout=10,
    )
    diagnostic_job = ModelJob(
        "partial",
        source,
        Path("build/partial.run.json"),
        names=("healthy", "stale"),
        workers=1,
        outputs=StaticSelection(cost_distribution=True),
        timeout=10,
    )
    batch = run_jobs([job, diagnostic_job], processes=2)
    kept = batch["kept"]
    saved = read_run(job.output)
    assert kept.status == saved.status == "completed"
    assert saved["stale"].status == "answered"
    delivery = saved["stale"].cases[1].delivered["d"]
    assert delivery == kept["stale"].cases[1].delivered["d"]
    print(f"{delivery.amount} {delivery.unit}")  # 5 Gb/s

    partial = read_run(diagnostic_job.output)
    assert partial.status == "completed"
    assert partial["healthy"].status == "answered"
    assert partial["stale"].status == "refused"
    assert partial["stale"].issues[0]["rule"] == "engine-refused"
```

A `completed` row can contain an answered question alongside a refusal
or a missing prerequisite. In the example, `healthy` publishes path
costs and kept forwarding in `stale` reports a refusal. A refused,
failed or timed-out row gives its `reason` and has no outcomes. NetLab
publishes each finalized row atomically while other jobs run.

A job takes a model document mapping or a `Path`, and an output `Path`.
Supply libraries and external forwarding sources as ordered tuples of
paths or documents. The worker loads them. Invalid global arguments or
duplicate row names raise before publication. Bad row inputs or settings
publish a refusal with issues and leave independent rows eligible to run.
`batch.plan` contains the effective jobs. Pass `report` before dispatch
to get a [declared study](study_plan.md) in `batch.study`.

Job options use the same typed selections. Set `price_equipment=True`
to keep CAPEX and watts in the record. Set `max_rows` to change the
[row limit](cli.md#raise-the-row-limit) of the row's model builds.
An unsupported publication flag refuses the row. A supported flag can
still refuse one question with `unpublishable-output`. A maximum-scale
search publishes `loads` and `edge_flows` at the scale that it found.

`read_run` checks the whole file and opens it without solving or reading
the original inputs. Use the outcome's `evidence` for published diagnostic
detail, such as the scale probe history. For ordinary rates and verdicts,
read the named outcome and its cases. The public Run also gives provenance,
input files, build facts, content digest and reuse eligibility. See
[run records](../dev/ARCHITECTURE.md#run-records) for the checked fields.

Publishing and reading both check each time run's horizon, quiet time
and precision against the effective model for its question. A valid
partial time run remains readable over its recorded coverage and has
no reuse key.

## Choose how to publish

A batch keeps each published path, its status and receipt. Indexing the batch
opens that row. If the file was removed or replaced, opening the row raises
an error. Keep a `Run` returned by indexing if you need it after replacing
the output file.

`run_jobs` and `write_plan` take a keyword-only boolean `overwrite`.
The default, `False`, publishes only to unused names. Use a fresh
directory for each batch. Explicit `overwrite=True` atomically replaces
an eligible destination and can invalidate an earlier plan's receipts.
Other values raise `ValueError` before work starts.

With `overwrite=False`, NetLab checks all run output names before
dispatch or events, and checks the plan name before writing.
An occupied name, including a file arriving during the write, prevents
that commit and preserves the file already at that path. Publication
requires atomic creation on the destination filesystem. Use real directory
components for exclusive publication. Resolve a trusted temporary directory
with `Path(directory).resolve()` if its name traverses a symbolic link. NetLab refuses
the write where that operation is unsupported. Previously committed
outputs remain available.

## Compare two result directories

After the [two capacity runs](cli.md#compare-two-runs-after-an-edit), save
this script beside `results/`.

```python
from netlab import diff

if __name__ == "__main__":
    report = diff("results/capacity-1", "results/capacity-2")
    for group in report["groups"]:
        for pair in group["pairs"]:
            for answer in pair["answers"]:
                value = answer["metrics"].get("healthy.delivered")
                if value:
                    print(pair["coordinates"], value["delta"] or value["reason"])
```

`diff(before, after, *, processes=1, cancel=None)` returns the same report
as the CLI's JSON `data`. Each process reads a private temporary copy of one
record at a time. Set the supplied `threading.Event` to cancel with
`concurrent.futures.CancelledError`. Keep the main guard for spawned workers.

Top-level `added` and `removed` list unmatched sources. Each entry in
`groups` has the two source descriptions, shared `changes`, unpaired rows
and `pairs` containing row edits, equipment, warnings and answers. Each
answer carries its two statuses, summary `metrics` and per-case readings
where available. A reading has `before`, `after`, `delta` and `reason`.
Exact values are rational strings with a unit. Check for a null delta before
using it. Group `coverage` counts usable summary deltas over matched rows.
For sampled cases, `before_count` and `after_count` retain the counts and
`metrics["weight"]` compares the fractions of all draws. For exact cases the
weight is a probability. Placement `mean.lost` weights each case's absolute
loss. For placement, `answer["lost_by_demand"]` maps demand addresses to
readings of weighted mean loss, or healthy loss without a failure study.
Each compared case also has `lost_by_demand` for that case. Unavailable
losses carry no delta. A unique matching law under a new name has `study`
and `after_study`. For time studies, `before` and `after` include resolved
`outages` and, when configured, `random_failures` with both duration
distributions per selected member. Check `warnings` for changed durations
even when the two loss values have a delta.
No missing answer contributes a zero. The result describes the supplied
publications. Use an independently pinned plan for verification of origin.

## Preview and grant inputs

`preview(job, inputs=files)` returns the effective Model. It can build
a recipe but does not solve questions or publish. A refusal gives
`InputError.issues` with source places where available.

For `preview` and `run_jobs`, use a collection of allowed `Path` values
or a mapping from `Path` to the expected SHA-256 of the selected bytes.
Pass input paths explicitly when limiting a caller's file access.
Restricted reads reject ungranted paths, symbolic links and changed revisions.
For a named model or recipe, `preview(job, inputs=files, source=draft_bytes)`
uses the draft under that source's name and relative path base. The
original and its dependencies still need grants, and any pinned revision
of the original must match.

### Inspect a prepared topology

Use `netlab.views.preview_topology_view(model)` with the model returned by
`preview`. This example previews two isolated nodes.

```python
from pathlib import Path
from netlab import ModelJob, preview
from netlab.views import preview_topology_view

job = ModelJob("draft", {"network": {"nodes": {"A": {}, "B": {}}}}, Path("draft.run.json"))
view = preview_topology_view(preview(job))
print(view["navigation"]["counts"])
# {'physical': 0, 'nodes': 2, 'wires': 0, 'demands': 0}
```

`questions_view(model)` lists the model's questions in run order, each
as `{name, type}`. `netlab check` prints this list, `netlab --json check`
returns it as `data.questions` and the workspace preview as `questions`.

The view is a frame: the whole topology or a bounded neighborhood.
`navigation.mode` is `full` or `neighborhood`. In either mode, `counts`
describes the entire topology and `omitted` counts the objects outside the
returned frame, with keys `physical`, `nodes`, `wires` and `demands`.
The full mode requires at most 1024 objects, at most 8192 links between
physical objects and the wires over them, and an estimated encoding within
3 MiB. Per-object limits also apply, such as at most 96 wires and demands
on a node and 64 carriers on a wire. A neighborhood has at most
18 physical objects, 18 nodes, 24 wires and 8 demands around
`navigation.focus`. Pass `focus={"kind": "node", "id": "A"}` to choose
the center. Without it, a preview centers on the first demand endpoint
or, without demands, on the first object.
Node IDs are addresses. Wire IDs include the link name and both endpoints
in topology order.

In a neighborhood, the lists of a physical object (`children`,
`segments`, `segment_of`, `nodes`, `wires`), a node's `wires` and
`demands`, and a demand's endpoints keep only objects in the frame. A
physical object counts its shortened lists in `omitted`, for example
`{"segments": 3}`. Other references can name objects outside the frame:
`site`, `holder` and `ends`, the first segment of a route with no segment
in the frame, and a wire's carriers, of which it lists at most 16. Wire
delays are `deferred`. `navigation.focus_details` gives the segment count
of a focused physical object or the carrier count of a focused wire. Read
the complete lists with
`facts(model, section="segments", focus=physical_ref)` or
`facts(model, section="carriers", focus=wire_ref)`.

A frame adds fields to the topology form. Nodes get `group`, `role`,
`tier` and `geo_location`. Physical objects get `geo_location`. Wires get
`state` and `circuit_loss`, and their directions get `effects`. These
case fields are null in a preview. The response also has `groups` and
`parallels`. `topology_view(topology(model))` keeps the unbounded form
without the frame fields. `netlab --json check` prints that form.

Without `focus`, the preview also has `sites`: the whole network by site with
its map, as `RunExplorer.sites(question, offset, with_map=True)` returns it for
a case. `ref` and `losses` are `None`, and nothing is down.
`preview_sites(model, demand=name, opened=refs)` returns the same view with the
ends of one demand and the inside of the chosen cities and sites.

#### Role, tier and geographic location

NetLab reads three conventions from model `attrs`. They do not change any
answer. The model language and NetLab-Model treat them as ordinary attributes.

| Key | Where | Accepted value | View field |
|---|---|---|---|
| `attrs.role` | Node | Any string, passed as written. NetLab does not interpret it. | `role` |
| `attrs.tier` | Node | An integer of at least 1. Tier 1 is the top. | `tier` |
| `attrs.lat`, `attrs.lon` | Node or physical object | Both numbers, WGS 84 decimal degrees, latitude from −90 to 90 and longitude from −180 to 180 inclusive | `geo_location` |

Booleans are not numbers here. Text such as `core` or `"1"`, fractions and zero
do not set a tier. A missing or refused value gives `null`. A tier is never
inferred from names, demands or roles.

`geo_location` is `{latitude, longitude, inherited_from}` or `null`. An object's
own pair gives `inherited_from: null`. Without both keys, a node starts at its
`site` and a physical object at its `holder`. The search continues up the
holders to the nearest place that declares coordinates. `inherited_from` is the
address of that place, even when it is outside the view. A single key, a
non-numeric value or an out-of-range value refuses the declaration. Its object
and the objects that would inherit from it get `null`, not an ancestor's pair.

`navigation.attributes` counts the whole model in both modes. `role` and `tier`
count nodes. `geo_location` counts physical objects with an own or inherited
pair. Each count has `available` and `total`. `rejected` lists each refused
declaration once at its source, with `ref`, `field` and `reason`. An absent
optional key is not a refusal.

```python
from netlab_model import build_model
from netlab.views import preview_topology_view

model = build_model({
    "physical": {
        "denver": {"attrs": {"lat": 39.74, "lon": -104.99},
                   "physical": {"pop": {"physical": {"hall": {}}}}},
        "boise": {"attrs": {"lat": 43.6}},
    },
    "network": {"nodes": {
        "leaf": {"location": "denver/pop/hall", "attrs": {"role": "spine", "tier": 1}},
        "edge": {"attrs": {"role": "edge", "tier": "core"}},
    }},
})
view = preview_topology_view(model)
leaf = view["topology"]["nodes"][1]
print(leaf["role"], leaf["tier"], leaf["geo_location"])
# spine 1 {'latitude': 39.74, 'longitude': -104.99, 'inherited_from': 'denver'}
print(view["navigation"]["attributes"]["tier"])
# {'available': 1, 'total': 2}
print([item["field"] for item in view["navigation"]["attributes"]["rejected"]])
# ['attrs.tier', 'attrs.lon']
```

The node named `leaf` has the declared role `spine`.

`locations` gives a `ref`, `sites`, `declaration` and `fields` for each visible
node and wire. `sites` has the site of a node or those that a wire joins. Only wires have field entries, for `via`, `metric` and `capacity`.
Each entry has a `status` and a list of SDK `places`. An `exact` place belongs
to the object's own declaration or field. A `shared` place can affect other
objects. `unknown` indicates that the view lacks a usable place. A place gives
`source`, `line`, `column` and a typed `key_path`. Bind the model's source
name to a checked file and revision before offering navigation or editing.

#### Groups and parallel wires

A frame groups leaf nodes by declared families, never by names. A node's
`group` key is `{holder, family, site}`. If a holder of the node is
itself a member of a `count` or `expand` family, the nearest such holder
gives `holder`, for example `plane-a/pod[1]`, and `family` is null.
Otherwise, a member of a family of two or more nodes gets its holder and
the family pattern, for example `leaf`. `site` is the node's site in both
cases, so one family at two sites forms two groups. Other nodes have
`group: null`.

Each entry in `groups` has the `key`, a `label` (the holder or the family
pattern) and `members` with the model's `total` and the frame's `shown`.
In a case, `members` also counts shown members that are `down` and those
that a cause names (`causes`). `components` counts the connected parts of
the frame's logical graph, over all its shown nodes and wires including
failed ones, that hold the group's shown members. `inside` counts the
frame's wires between members. `between` has one entry per other group or
ungrouped node, with its group key or node reference as `key` and counts
of the frame's wires to it, not the wires themselves. Each node of a frame
has its own `between`, possibly empty, with one such entry per other
group. Every such entry has the number of `wires` and, in a case, the
wires that are `down` or `partial`, that have any consequence (`affected`,
including lost circuits and drops) and that a cause names (`causes`, a
direction naming its wire). `loaded` counts wires with a nonzero load in
either direction in the selected scope and is null without one. All counts
except `members.total` describe only the frame's nodes and wires and read
every cause and direction, also those that the response leaves out. Case
counts are null in a preview.

`parallels` marks ×N. A `logical` entry has two or more model wires
between one pair of nodes. A `physical` entry has two or more physical
objects between one pair of places. At least one of them is in the frame,
and `wires` gives their `total` and `shown` counts. A logical entry sums
the configured capacity of its shown wires for each sender, and
`capacity.complete` is false when some of them are outside the frame.
Physical entries have no state. A group key is not an object. Use it as
`objects(..., group=key)` or in `ends`, not as a `focus`.

## Follow and cancel a batch

`on_event` receives immutable `JobEvent` values serially on the caller's
thread. Each row emits `queued` in submission order. A stage entered by a
worker emits `started`, then `finished` with a stage status. A failed
build never enters solve. A `JobEvent` has `kind`, `row`, `stage`,
`status` and `content_sha256`. After a successful commit, `published`
carries the producer's `Run.content_sha256` for that row, including a
published refusal or a row run without a study report. Other events
carry `None` in that field. A failed commit emits no `published` event.
Existing four-argument event construction still works. Equality and
hashing use the first four fields.

`build_timeout` and a row's `timeout` set separate positive limits in
seconds for build and solve. The clock measures from worker entry to
arrival in the parent, using monotonic time. Queueing and time spent in
the callback after arrival are outside that interval. A watchdog stops
stuck workers on its own check schedule.

Pass a `threading.Event` as `cancel` and set it to stop a batch. Once
cancellation is observed, unpublished rows emit `cancelled` in submission
order and the call raises `concurrent.futures.CancelledError` after
stopping the workers. An interrupted stage ends with the row's
`cancelled` event in place of `finished`. Committed rows remain. If every
row already committed, the batch returns normally. Cancellation is a batch event.
It produces no cancelled run record or partial study plan.

## Read the summary of a run

`summary_view` gives the short answer that `netlab run` and `netlab inspect`
print: the maximum scale and what holds it, the healthy delivery, the worst
case with its loss, BW@90 and BAC, or the loss and the worst run of a time question.
`summary_text` writes it as the same lines.

```python
from netlab import read_run
from netlab.views import summary_text, summary_view

summary = summary_view(read_run("records/shared.run.json"))
print(summary_text(summary))
(study,) = summary["questions"][0]["studies"]
print(study["worst"]["ref"]["offset"], study["worst"]["lost"]["exact"])  # 1 80/1
```

`questions` lists every question in record order, and a placement question
lists every failure study in `studies`. Amounts carry `exact`, `approx`
and `unit`. A number that the answer does not hold is `None`. Each statement
in a line has its own field, so a client never derives one by comparing
numbers. A placement study states `verdict`, `loses_traffic`,
`excuses_traffic` and `complete`, which is false when the worst case is known
only among answered cases. A maximum scale states `fit`: `largest`,
`at_least`, `none` or `every_multiple`. Its `bottleneck` is `None` when no step
of the search stopped the healthy network. Otherwise `status` is `established`
or `not_established`, with `scale`, `next_scale` and the `quantum` of the
rounding. `boundary` gives the `places` of the side, up to 64 of its
`place_count`, its `direction`, `capacity`, the traffic `needed` at the scale
and `needed_next` at the next, the `limit`, the recorded `load` and the
`corridors` with the most capacity. `places` and the `ends` of a corridor are
names to read, and `refs` beside them identify the same places. The `id` of the
boundary is one for the same places and direction in every record. To read `load`
on a live search, pass `outputs=StaticSelection(loads=True)` to `netlab.run`.
Without retained loads the value is `None`. `boundary` is `None` when the search finds no boundary that
traffic has to cross, and `reason` says why. With a `boundary`, `reason` is
`boundaries-ruled-out` when an exact search ruled out every boundary between
places at the next scale, and `None` otherwise. The
[command line guide](cli.md#what-holds-the-maximum-scale) explains the terms.
A time question states `role`,
`covers_time`, `loses_traffic`, `stable` and `complete` in `shown`. On a
[backbone with tunnels](time_runs.md#run-a-backbone-with-tunnels) its `tunnels`
states the controller's clock with `mode`, the loss by demand and the tunnel
events. A comparison is `descriptive` when no study plan declared a claim. For a
comparison, pass the result of `compare` with its `rows` and `report`.
Each metric then has its median by variant with `count` and `planned`
rows, and `claims` holds the claims of the report.

## Explore a checked run

Use `netlab.views.RunExplorer` to navigate a checked `Run`. Keep one
explorer for the run as you change cases, search for objects and inspect
a neighborhood. From the [shared-duct example](../README.md#run-and-build-models-from-the-command-line):

```python
from netlab import read_run
from netlab.views import RunExplorer

explorer = RunExplorer(read_run("records/shared.run.json"))
question = "duct-cut"
cases = explorer.case_rows(question)  # the greatest loss first
offset = cases["items"][0]["ref"]["offset"]
wires = explorer.objects(question, offset, kind="wire", query="DC1")
wire = next(
    item["ref"]
    for item in wires["items"]
    if item["ref"]["id"] == ["a", "DC1", "PoP1"]
)
case = explorer.case(question, offset, focus=wire)
```

`row()` returns the checked row view and marks questions with paged case lists.
`case_rows()` and `objects()` return a page with `offset`, `total` and `items`.
Case offsets are zero-based in the question's full case list.
`case_rows()` returns a page of cases with their answers. A placement starts
with the greatest loss, as `summary_view` judges it, and `order="case"` gives
the record's order. Here `offset` counts rows in that order, and
`case_index=178` gives the page that holds case 178. Each row has `ref`,
`names` of what failed, `size`, `text` and, for an answered placement,
`delivery` with the exact amounts. Use the
returned object reference for `focus`. A wire reference includes the
link address and both endpoints.

`sites(question, offset)` returns the whole network by site for one case. A
site is the physical place of its nodes, and a node without one stands with
its holder. A row of `lines` joins two positions in `sites` and names its links
by their ends. `omitted` counts sites and lines beyond 1000 of each.

Each of `sites` has its `state` and the `delivery` of the demands to it. Each of
`cities`, the points where sites stand, has the same `delivery`, which also
counts flows to several sites of the city at once. A flow counts once, so the
cities, the sites outside a city and `losses.several`, the flows to more than
one of these at once, add up to `losses.delivery`. `several` of a city is the
part that goes to more than one of its sites at once, which none of them counts.

`losses` is `None` without a delivery. Its `items` are up to 32 demands that
lose traffic, the greatest loss first, and `total` counts them all. `from` and
`to` of an item are the sites of its ends with their `ref`. Each item,
and `losses` for all of them, has `lost_path`, what found no path, and
`lost_capacity`, what found a path without room, with `cause` in words. A
replayed table has no causes. `scale` is the most that one city, or a site
outside a city, loses in any case of the run, so that drawings of different
cases can share one scale.

`with_map=True` adds `map`, which is the same for every case of the run. Its
`layout` is `plain` if no place states coordinates. Otherwise it is `map`, on an
equal-area plane in km to the east and south of its center:

- `routes` are the courses of the links. A part that several links share is one
  route with their number in `links` and the sum of their `capacity`, in the
  `unit` of the view. `source`
  says what its place rests on: `stated` coordinates, some place `estimated`
  from lengths or `unplaced`, or `straight` when nothing says how the links run.
  The position of a route in this list is its number in `lines` and in the
  `routes` of a case, the same for every case of the run.
- `points` counts the places by source: `stated`, `inherited` from the place
  around them, `estimated` from lengths, or `unplaced`. A site has the same
  `source`, and its `city` is a position in `cities`.
- `conflicts` lists elements shorter than the distance between their ends, with
  `length_km` and `distance_km`. An element without a length has the one that
  follows from its `delay` and `delay_per_length`. `assumed_lengths` counts
  elements whose length nothing states.

##### Places on the map

A place without coordinates is estimated from the elements that lead to it:

- **Place**: it stands with the outermost place around it that is an end of an
  element, or at the coordinates of a place around it.
- **Course**: an element, what holds it and what it holds follow one course,
  that of the nearest chain (`segments`) around it, or else of the only chain
  inside; an element that holds several follows none of them. A chain unfolds
  through the chains in it.
- **Length of a course**: the outermost element that states a length says it, or
  else the shortest length stated inside. Only where no element of a course
  states one, `delay` divided by `delay_per_length` counts, in the same order.
- **Measured lengths**: a length says how far apart two points of a chain are.
  All of them hold together, so what follows from their sums and differences is
  exact, in whatever order or nesting they are written. Lengths that miss
  agreement by no more than a billionth of the longest, as rounded numbers do,
  move to the nearest that agree. This is judged for all lengths tied to one
  another at once.
- **Order**: a stated length comes before one from a delay, and a longer chain,
  like a holder, before what it leads through.
- **Proportion**: lengths that agree with each other but not with those before
  them change to agree, a longer one by more. Parts that fill a holder keep their
  proportions: 700 and 299.9 km in a holder of 1000 are 700.07 and 299.93. A part
  of several longer courses follows them all.
- **Contradiction**: lengths of the same standing that contradict each other, as
  two for the same way do, are left out with all tied to them by common sums. So
  are lengths that leave one below zero, together with all of that standing that
  share elements with them or with a longer course around them: with 1000 km
  around separate chains of 600, 600 and 50 km and a part of unknown length, all
  three are left out. An element without its own length has a share of the
  remainder, and its place is `estimated`.
- **No length**: an element between two places with coordinates is as long as the
  straight way. So is a chain, if this is longer than what is known in it.
- **Remainder**: elements that share a remainder get equal parts. Where chains
  overlap and none of their lengths follows, sums alone do not say which point
  comes first. The lengths are then as near to the usual one as the sums allow
  and never below zero. The usual length is the mean of those known on the ways
  between places with coordinates, or else of the chains there. A length that is
  left out does not count.
- **Way**: a point on a way between two known places stands at its share of the
  length along the great circle.
- **Fork**: of several ways between the same two points the shortest counts. A
  fork then stands in the direction of the mean of the points around it, each
  weighted by 1/length.
- **Dead end**: a point that no second known place lies behind moves nothing. It
  is `unplaced` and drawn where its branch leaves.
- **No direction**: a way between opposite points of the globe has none, so a
  point is `unplaced` if only two such points lead to it, or if the known places
  around it cancel out.

With the map, `breaks` of a case says where each failed thing stands, and
`routes` which routes lost capacity.

##### Inside a city or a site

`insets` show what stands inside a place: its `parts`, the sites of a city or
the nodes of a site, and the `bundles` of links between them. `opened` names the
places by `ref`, a city as `{"kind": "city", "id": 3}` by its position in
`cities`. Without `opened` these are up to four places with a failure inside,
the greatest loss first; `insets_total` counts them all. `demand` names a demand
whose ends are given in `demand` and marked in the parts, even if it lost
nothing:

```python
view = explorer.sites(question, offset, demand="east", opened=[{"kind": "city", "id": 3}])
```

Without coordinates, sites and parts have a `row`: how many links they are from
the nearest end of a demand, within their `network`. Networks that the demands
of the question do not use are left out and counted in `text`.

The lists of a site, a line and a route are short. `objects()` pages them in
full, with the state of each link and the `effects` on the direction from each
of its `ends`:

```python
view = explorer.sites(question, offset, with_map=True)
over = explorer.objects(question, offset, route=0)
a, b = (view["sites"][end]["ref"] for end in view["lines"][0]["ends"])
between = explorer.objects(question, offset, sites=[a, b])
inside = explorer.objects(question, offset, sites=[a])  # its nodes and links
passing = explorer.objects(question, offset, through=a)
print(passing["through"])  # {"text": "2 links, 1 down", "capacity": 200.0, "unit": "Gb/s"}
```

`through` keeps the links that pass a node, a place or an element of a route. A
link passes a place if one of its nodes stands there or an element of its route
ends there. `capacity` adds up what the links carry each way. Of a link in
circuits only the circuits that pass count.

For a run in time, `sites_at(question, study, run, instant)` returns the same
view with its map. The events up to that instant say what is down or drained,
and the recorded delivery says what arrived. The largest loss within the run
scales the losses. `objects_at` takes the same address and pages the objects
with the state that they have then:

```python
from fractions import Fraction

then = explorer.sites_at("timed", 0, 0, Fraction(3, 2))
down = explorer.objects_at("timed", 0, 0, Fraction(3, 2), down=True)
```

`case()` returns the case readings and a [frame](#inspect-a-prepared-topology)
with `navigation`. A case gets the full mode only if its readings without
load rows also fit in 768 KiB. Without `focus`, a neighborhood centers on
the first cause that names a node or physical object, or on the first
wire whose `state` is `down` or `partial`. It takes nodes with the `down`
effect, physical objects cut by a cause and those wires first. If a
focused wire's delay is deferred, request
`case(..., focus=wire, resolve_delay=True)`. An omitted object can be
found through search or related-object pages. The readings list at most
8 causes within 4096 bytes and 96 rows in each of `down`, `drop`,
`circuits`, `violations`, `demand_readings`, `delay_within` and `pairs`.
`drained` keeps 96 for each drain kind. `leaves` keeps 8 for each listed
demand and drops leaves with more than 64 endpoints. `navigation.omitted`
counts the rest by section. Read them with
`explorer.facts(question, offset, section="demand_readings")`.
The response carries `offset`, `total` and `items`. Increase the offset
by the number of items returned to read the next page.

Each reading has a `status`. `observed` carries a value, and a measured
zero is a value. `not_requested` was not requested from the run,
`unavailable` has no value, `inapplicable` does not apply to the
question or case, and `refused` marks a failed case. A `reason` explains
the status when one is known.

For the full ordered route, call `explorer.facts(question, offset,
section="segments", focus=physical_ref)` with a physical object reference.
For a wire, use `section="carriers", focus=wire` to read its ordered
carriers and their configured circuit counts. Both sections start at
ordinal zero. Segment pages preserve repeated segments. Of the two load
pages, only `load_directions` takes a `scope`, and only `load_scopes`
takes a `focus`, as `segments` and `carriers` do. The `load_scopes`
focus is the argument given to `case()`, `None` included, not
`navigation.focus`, so the page counts the same frame. The reading's
`loads.scopes.continuation` and `loads.continuation` already carry these
arguments and the next offset. The other case sections take neither.

Use `explorer.focus_context(selection)` to check a portable selection against
the open publication. Supply its `row`, `content_sha256`, exact
`case_question`, `case` with `study`, `state`, `index` and `offset`,
and an `object` reference. Supply a `view` with `layer` (`logical` or
`physical`) and `projection` (`plan` or `isometric`). An optional `flow`
names a `demand` and may include its zero-based `expansion`. Include both
`time_question` and `time` to restore a recorded observation. This requires
an exact expansion, zero-based `study_index` and `run_index` in `time`,
and an `instant` such as `"11/10 s"` in the recorded time unit.

Use `focus_context(selection, find_time=True)` with the four publication and
case fields to look for an observation. Add `flow` or an `instant` to narrow
the search. The search instant also accepts decimal text such as `"1.1 s"`.
The input and its reduced fractional form must each fit within 128
characters, including the space and time unit. Search returns the reduced
fraction for reuse. When a recorded candidate's default instant exceeds
this limit, search reports `unavailable` with code `instant_budget`.
To verify a specific choice, supply its `time_question`, its two indices
under `time_run`, and the selected instant and flow.

An `accepted` response includes the confirmed `selection` and, for a
selected demand, its `flow_reading`. A confirmed observation also includes
`comparison` with the exact sample, matching regime, delivery rates, and
loss with explicit interval bounds. Loss units are the recorded rate unit
multiplied by the recorded time unit. A `candidates` response contains the
complete bounded list of choices. A `rejected` response identifies a field
and gives a reason. An `unavailable` search gives a reason when the evidence
or the search budget does not permit a comparison. Comparison requires
complete delivery evidence and matching conditions from a deterministic
down outage, with one recorded expansion per demand. The `regime` marks
the interval of matching conditions. The `sample` retains the recorded
observation's bounds. `loss.after` reports loss only for an immediately
adjacent interval without active causes or failed elements. Without such
an interval, its value is `null`. `recovery` reports the measured return to
full delivery at the same offer and excused rate within the matching regime
or that adjacent interval. `timeline_view` reads the record independently.

When working with typed topology directly, keep `base = topology(model)`
and use `base.with_case(case)` for cases from the same model instance.
`base.wire_summary(wire_id)` provides directional capacities and
metrics. Read `base.wires[wire_id]` when you also need exact delay.

### Read frames and pages without a publication

The module functions `case_view`, `objects` and `facts` read a live `run`
outcome and a zero-based case offset. With `include_topology=True`,
`case_view` returns a frame and takes the `focus`, `scope` and
`resolve_delay` of `RunExplorer.case`. Without it, the readings have no
frame and no preview limits, and load rows cover every direction of the
selected scope. `objects` and `facts` take the keywords of the
matching methods. `objects(model, ...)` and `facts(model, ...)` read a
prepared model, without case filters and case sections. Each call
rebuilds the topology. Keep a `RunExplorer` for repeated reads of a
published run.

```python
from netlab_model import build_model

from netlab import StaticSelection, run
from netlab.views import case_view, facts, objects, preview_topology_view

model = build_model({
    "units": {"rate": "Gb/s", "resolution": 1},
    "network": {
        "nodes": {"leaf": {"count": 100}, "spine": {"count": 2}},
        "links": {
            "up": {"ends": ["leaf", "spine"], "capacity": 100},
            "peer-1": {"ends": ["spine[1]", "spine[2]"], "capacity": 400},
            "peer-2": {"ends": ["spine[1]", "spine[2]"], "capacity": 400},
        },
    },
    "domains": {"net": {"nodes": "**", "forwarding": {"routing": "shortest_paths"}}},
    "demands": {"d": {"source": "leaf[1]", "destination": "leaf[2]", "rate": 30}},
    "failures": {"cut": {"nodes": "spine[1]"}},
    "questions": {"probe": {"type": "placement", "demands": "d", "failures": "cut"}},
})
navigation = preview_topology_view(model)["navigation"]
print(navigation["mode"], navigation["omitted"]["nodes"])  # neighborhood 99
leaf = {"holder": None, "family": "leaf", "site": None}
print(objects(model, group=leaf)["total"])  # 100

outcome = run(model, outputs=StaticSelection(loads=True))["probe"]
view = case_view(outcome, 1, include_topology=True)
print(view["navigation"]["effects"]["down"])
# {'total': 102, 'shown': 18, 'outside': 84}
print([(group["label"], group["members"]) for group in view["groups"]])
# [('spine', {'total': 2, 'shown': 2}), ('leaf', {'total': 100, 'shown': 16})]
(peers,) = view["parallels"]
print(peers["ends"], peers["wires"], peers["down"])
# ['spine[1]', 'spine[2]'] {'total': 2, 'shown': 2} 2
page = objects(outcome, 1, kind="wire", down=True, offset=101, limit=1)
(row,) = page["items"]
print(page["total"], row["label"], row["state"], row["in_frame"])
# 102 up (leaf[100] ↔ spine[1]) down False
print(view["navigation"]["omitted"]["down"], facts(outcome, 1, section="down")["total"])
# 7 103

wire = {"kind": "wire", "id": ["up", "leaf[1]", "spine[2]"]}
loads = case_view(outcome, 1, include_topology=True, focus=wire)["loads"]
load = next(item for item in loads["value"] if item["direction"] == wire["id"])
print(loads["scope"], load["amount"]["exact"], load["utilization"]["value"]["exact"])
# {'kind': 'domain', 'address': 'net'} 30/1 3/10
```

Each spine has 100 leaf wires plus two peer wires, more than a full frame
allows, so both frames are neighborhoods. The leaves form one group of 100
and the spines one of 2. The peers are ×2. Removing `spine[1]` takes down
its 102 wires, and 18 of them are in the frame. `objects` pages the whole
model or case. Its rows give `ref`, `label`, `ends`, the wire `state` in
a case and `in_frame`. The filters `kind`, `query`, `focus`, `group`,
`ends`, `affected` and `down` combine, and `focus` keeps the objects
related to one object. `frame_focus` filters nothing. It names the `focus`
of the frame that `in_frame` refers to, and `None` is the default frame
that a view without `focus` returns. A default neighborhood has an
automatically chosen center. Reading rows never changes a frame. The
case readings list 96 of the 103 down elements, the node and its wires.
The `down` section pages all of them.

A wire's `state` is `down` when both of its directions have the `down`
effect, `partial` when exactly one has it and `up` otherwise.
`directions[].effects` lists `down`, `drop`, `hard_drain` and
`soft_drain`. `circuit_loss` lists `{carrier, circuits}` lost under the
wire. A wire that loses circuits without a down direction stays `up`.
`objects(..., affected=True)` finds it and `down=True` does not.
`navigation.effects` gives `total`, `shown` and `outside` for down and
partial wires, wires with circuit loss and down nodes. Each wire counts
once.

Each cause keeps `failure`, `effect` and `element` and adds `ref`. It
names the node, physical object or wire of the element, or is null, for
example for a domain. A cut of one direction also gives its `direction`.
Use `ref` as a focus or as `objects(..., focus=ref)` to list the objects
related to it.

Only a placement case has loads. Another question kind reads
`inapplicable` and a failed case `refused`. A placement case reads
`not_requested` when its run or job did not request
`StaticSelection(loads=True)` or `edge_flows=True`. A request does not
make every question publish loads: see the publication flags under
[Run model jobs in Python](#run-model-jobs-in-python). A load reading
covers one forwarding scope `{kind, address}`, with kind `domain` or
`mesh`. A case with one scope selects it. With several and no `scope=`,
`value` is null and there are no rows, also without a frame. `scopes`
lists them with the number of nonzero directions in the frame, or in the
model without one. `case_view` never adds scopes together. The Case screen
does, because the link carries them all. The rows cover the directions of the
frame's wires. `direction` is `[link, sender, receiver]` and `wire` is its wire ID. `capacity` is what the
case leaves of the `configured` capacity, as `case.capacities` gives it.
`utilization` is the `amount` divided by `capacity`, `basis: "in_force"`. With
no capacity left it is `unavailable` with reason `zero_capacity`. A link of
41 Gb/s that loses one of two circuits has 20 Gb/s left at a quantum of 1 Gb/s,
so 20 Gb/s fill it. `coverage` counts the shown, received and missing
directions. If the rows do not fit, `continuation` names the next page.
`facts(..., section="load_directions", scope=scope)` pages every direction
of the model in model order. A load is the total on a direction, not a
demand's route. Placement demand rows also read `lost_capacity` and
`lost_path`. For a replay they are `inapplicable`.

A frame response is at most 3 MiB plus 768 KiB, its case readings at most
768 KiB, an object page at most 768 KiB and an evidence page at most
4 MiB minus 1024 bytes. A page `limit` is 1 to 64 rows. A page returns
fewer rows when its bytes run out, and the next offset continues it. A
frame, its readings or a single row that does not fit raises `ValueError`.

### Time runs and comparisons

`timeline_view(outcome, study_index, run_index)` reads one time run, as
`netlab --json inspect --timeline` prints it. `covered` bounds the
observation. `delivery.gaps` lists covered time without a delivery row,
which is not zero delivery. Only `convergence`, the start of a certified
stable interval, states stability. A return to full delivery does not
([time runs](time_runs.md)). A view larger than 3 MiB plus 768 KiB raises
`ValueError`, and the record keeps all evidence.

`loads` says whether the run has
[link loads](time_runs.md#read-the-traffic-on-a-link-over-time). When it
does, `value` gives the scope, the units and the number of directions,
periods and loop intervals. `loss` lists the five
[greatest losses](time_runs.md#see-where-traffic-was-lost), and its `rest` sums
up the others. After a size refusal `limit` gives the exceeded limit. Pass
`list_directions=True` to list every loss and to add `directions`, every
direction that has a series. Pass `direction` as `(link, from, to)` to add
`series` with every period of that direction, its `loss` over time and the
loop intervals of the scope, or the status that explains its absence.
Each period's `utilization` has `basis: "in_force"`: it divides by the
capacity left after failures, as in a placement case. Inside a loop interval the value and its utilization are lower bounds
for a real network, and the capacity is exact. A period can be partly in a
loop interval. Read the two directions of a link with two calls.

`comparison_view(compare(plan, records), plan=plan)` gives what
`netlab --json compare` prints. For each pair and scalar metric it gives
both readings, `delta` as variant minus baseline in the metric unit, and
`usable` with a `reason` code and `message`. Readings in different units
have no `delta`, with reason `unit_mismatch`. Values over time from runs with
different horizons have none either, with reason `horizon_mismatch`. Each claim also gives
`planned` and `usable` pair counts. A record that does not match the plan
refuses the whole comparison.

## Read one study file

Use [read_study_file](study_file.md) for a model with optional recipe and
study sections. `study.jobs` yields ordinary jobs with typed coordinates.
Pass the iterator and `steps=study.steps` to `run_jobs`. Use `batch.study`
to save the plan when the file declares metrics. The source and step inputs
must still match when each worker publishes.

## Compose recipe steps

`run_jobs` uses the built-ins when you omit `steps`. When you supply a
mapping, it is the entire step set. Start with `builtin_steps()` to
combine built-in steps with trusted, importable TopoGen `Step` functions.

Create `build/cli/recipes/metro.yaml` as shown in the
[CLI recipe example](cli.md#build-and-run-generated-models).
Save the following script and run it from the checkout root. It adds
the metro geography and raises link `ab`'s capacity from 11 to 20 Gb/s.
The healthy 10 Gb/s demand still arrives in full.

```python
from pathlib import Path

from netlab_model import Model, build_model, model_document
from netlab_topogen import Step

from netlab import ModelJob, builtin_steps, read_run, run_jobs, topology


def set_wan(model: Model, *, capacity: int) -> Model:
    document = model_document(model)
    document["network"]["links"]["ab"]["capacity"] = capacity
    return build_model(document)


if __name__ == "__main__":
    source = Path("tests/data/models/placement_diamond.yaml")
    geography = Path("build/cli/recipes/metro.yaml")
    output = Path("build/cli/recipes/metro-custom.run.json")
    job = ModelJob(
        "metro-custom",
        source,
        output,
        names="/healthy",
        workers=1,
        recipe=(
            {"geography": {"file": str(geography)}},
            {"set_wan": {"capacity": 20}},
        ),
    )
    steps = {
        **builtin_steps(),
        "set_wan": Step(set_wan, reads=("network.links",), writes=("network.links",)),
    }
    run_jobs([job], steps=steps, inputs=(source, geography))
    (healthy,) = read_run(output)["healthy"].cases
    graph = topology(healthy.model)
    assert "A" in graph.physical
    assert graph.wires["ab", "A", "B"].directions[0].capacity.amount == 20
    delivery = healthy.delivered["d"]
    print(f"{delivery.amount} {delivery.unit}")  # 10 Gb/s
```
