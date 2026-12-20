# Run NetLab models in Python

Use `run` to answer questions in the current Python process, `run_jobs`
to publish independent rows, and `read_run` to open a published file.
Use `preview` to validate inputs or build an effective model before solving.
Read answers by question name. Run the examples
from the NetLab source tree with the [development environment](development.md)
active. Save each example as a Python script.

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
a unit. `case.leaves` identifies the expanded deliveries. `case.pairs`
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
diagnostics use `StaticSelection(loads=True)` or native `ngraph.Outputs`.
For a computed placement, `case.loads` gives physical rates keyed first by
`(kind, address)` of the scope and then by `(link, sender, receiver)`
of the wire. The receiver is `None` when the link and sender identify
the direction. Requesting either `loads` or `edge_flows` keeps these
loads. Check `case.has_loads` before reading them. Use `TimeSelection` or
`netlab_sim.frontend.Outputs` for [time outputs](time_runs.md).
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

## Run model jobs in Python

`ModelJob` and `run_jobs` run independent rows in spawned processes.
`processes` limits concurrent tasks. `workers` limits threads in each
row's solver. Place script entry points under `if __name__ == "__main__"`
so the workers can import the module safely.

```python
from pathlib import Path

from ngraph import Outputs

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
        outputs=Outputs(cost_distribution=True),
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
for CAPEX and watts. An unsupported publication flag refuses the row.
A supported flag can still refuse one question. For example, jobs can
publish `edge_flows` on a maximum-scale search, while `loads` on that
search gives `unpublishable-output`.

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

`run_jobs` and `write_plan` take a keyword-only boolean `overwrite`.
The default, `True`, atomically replaces an existing eligible
destination. Pass `overwrite=False` to publish only to unused names.
For example, use `run_jobs(jobs, overwrite=False)` for a new batch or
`write_plan(path, batch.study, overwrite=False)` for a new plan.
Other values raise `ValueError` before work starts.

With `overwrite=False`, NetLab checks all run output names before
dispatch or events, and checks the plan name before writing.
An occupied name, including a file arriving during the write, prevents
that commit and preserves the file already at that path. Publication
requires atomic creation on the destination filesystem. NetLab refuses
the write where that operation is unsupported. Previously committed
outputs remain available.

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

`navigation.mode` is `full` or `neighborhood`. In either mode, `counts`
describes the entire topology and `omitted` counts the objects outside the
returned view, with keys `physical`, `nodes`, `wires` and `demands`.
The full form returns the same topology as `topology_view(topology(model))`.
A neighborhood has at most 18 physical objects, 18 nodes, 24 wires and
8 demands. `navigation.focus` gives the reference at its center when one
is available. A neighborhood can omit parts of carrier and segment lists
and marks wire delays as `deferred`. Compare full counts and complete
values from the same exact object references. Node IDs are addresses.
Wire IDs include the link name and both endpoints in topology order.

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

The node named `leaf` has the declared role `spine`. The explicit full form
`topology_view(topology(model))` keeps its fields and has none of these.

`locations` gives a `ref`, `declaration` and `fields` for each visible node
and wire. Only wires have field entries, for `via`, `metric` and `capacity`.
Each entry has a `status` and a list of SDK `places`. An `exact` place belongs
to the object's own declaration or field. A `shared` place can affect other
objects. `unknown` indicates that the view lacks a usable place. A place gives
`source`, `line`, `column` and a typed `key_path`. Bind the model's source
name to a checked file and revision before offering navigation or editing.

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

## Explore a checked run

Use `netlab.views.RunExplorer` to navigate a checked `Run`. Keep one
explorer for the run as you change cases, search for objects and inspect
a neighborhood. From the [shared-duct example](../README.md#run-and-build-models-from-the-command-line):

```python
from netlab import read_run
from netlab.views import RunExplorer

explorer = RunExplorer(read_run("records/shared.run.json"))
question = "duct-cut"
cases = explorer.cases(question, offset=1)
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
`cases()` and `objects()` return a page with `offset`, `total` and `items`.
Case offsets are zero-based in the question's full case list. Use the
returned object reference for `focus`. A wire reference includes the
link address and both endpoints.

For large cases, the topology view carries `navigation` with its focus
and omission counts. If a focused wire's delay is deferred, request
`case(..., focus=wire, resolve_delay=True)`. An omitted object can be
found through search or related-object pages. For omitted case evidence,
use `explorer.facts(question, offset, section="demand_readings")`.
Choose a case-evidence section, such as `demand_readings` or `violations`,
from `navigation.omitted`. The response carries `offset`, `total` and
`items`. Increase the offset by the number of items returned to read
the next page. Use the case's reading status to distinguish empty,
unrequested and unavailable observations.

For the full ordered route, call `explorer.facts(question, offset,
section="segments", focus=physical_ref)` with a physical object reference.
For a wire, use `section="carriers", focus=wire` to read its ordered
carriers and their configured circuit counts. Both sections start at
ordinal zero. Segment pages preserve repeated segments. The other
evidence sections use the case alone.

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
or that adjacent interval. The record's Timeline remains available independently.

When working with typed topology directly, keep `base = topology(model)`
and use `base.with_case(case)` for cases from the same model instance.
`base.wire_summary(wire_id)` provides directional capacities and
metrics. Read `base.wires[wire_id]` when you also need exact delay.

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
