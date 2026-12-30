# Run NetLab models in Python

| Function | Purpose |
|---|---|
| `run` | Answer questions in the current process, without a file |
| `run_jobs` | Run many rows in worker processes and save a record for each |
| `read_run` | Open a saved record |
| `read_header` | Read the row, the status and the model file of a record without its answers |
| `preview` | Check the inputs and build the model without solving it |
| `warnings` | List [quantities of a model that look like a slip](#check-quantities) |
| `cable_routes` | Suggest [ways over laid cables](#find-a-way-over-laid-cables) between two places |
| `losses` | Divide the lost traffic [among failures and traffic](#divide-the-loss-among-failures-and-traffic) |
| `failure_over_time` | Follow [one failure of a placement over time](time_runs.md#follow-a-static-failure-over-time) |
| `measure`, `compare` | Read and compare the rows of a [study](studies.md) |
| `read_study` | Open a saved study, also [an incomplete one](study_plan.md#open-an-incomplete-study) |
| `study_changes` | Compare a saved row with [the current file of its study](#read-one-study-file) |
| `diff` | [Compare the results in two directories](#compare-two-result-directories) |

`netlab.views` turns results into plain data for a program or a screen. The examples
need the NetLab source tree with the [development environment](development.md) active.
Unless a section continues a previous example or names a different directory,
save each example as a Python script and run it from the root of the tree.
Use fresh output paths when repeating examples that save records.

## Run a NetLab-Model model in Python

Load a model with NetLab-Model's `read_model`, or build one with `build_model`, and pass
it to `run`:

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

The model sends 10 Gb/s over two equal branches. Case 1 cuts one of them while the
routers keep their old forwarding, so half of the traffic still goes to the cut branch
and only 5 Gb/s arrives.

### Select questions

`names` takes one selector or an ordered iterable of selectors. By default
NetLab runs all questions. If a maintenance `gate` uses questions whose demand
varies with time and which specify no `at`, NetLab leaves them to the gate
unless this would leave no questions to run.

A selector must match exactly one question under the address rules of NetLab-Model.
`stale` and `/stale` are the same question at the top level, `/night/grow`
is a question inside a group, and `**/grow` finds it if it is the only one with this
name. If a selector matches nothing, several questions or a group, the run is refused
before anything is solved.

NetLab also runs the questions whose answers the selected ones need. Not every reference
needs an answer: `stale` uses the forwarding that `healthy` defines, but not its result,
so selecting `stale` runs only `stale`.

Iterating a `Run` gives the full names of the questions in the order in which they ran,
and `result[name]` gives an outcome. An invalid selector raises `netlab_model.Refused`.
A valid question that the run does not have raises `KeyError`, as does any lookup in a
run without a model. `name in result` and `result.get(name, default)` handle these cases
without an error, and also keys that are not text.

### Read outcomes and cases

Look at `outcome.status` before you read numbers:

- `answered`: the question has its cases and, if it states a bound, a `verdict` of
  `held` or `violated`;
- `refused`: `issues` lists the rules and messages, with places in the source where they
  are known. Lines and columns count from 1, and 0 means unknown. In `key_path` a
  position in a list is `{"position": i}`;
- `not_answered`: `missing_inputs` names the answers that it needed, such as a scale
  search that was refused.

The last two also have a `reason` as text. The other questions of the run are not
affected.

For a placement, `case.offered`, `case.delivered` and `case.excused` have a quantity for
each demand address, with an exact `Fraction` as `amount` and a `unit`. `case.leaves`
has the rates of each expanded flow. For a maximum flow, `case.pairs` has each pair of
source and destination. The multiplier of a maximum scale has no unit. `case.offer` of
such a case has the `offered` rate that the scale multiplies and the `excused` rate of
the traffic whose ends failed, both at a scale of 1. A value of zero is a measured
quantity. If a case failed, it has a `failure`, and reading a number of its answer
raises `ValueError`.

The solver works in whole units of the answer's quantum `q`, and the quantities already
include it. With q = 1/2 Gb/s, for example, a link of 79.9 Gb/s carries at most 159
units, which reads as 159/2 Gb/s.

A case is identified by `case.study`, `case.state` and `case.index`, because the same
failure study can run in several maintenance states. A report that needs one study
refuses a name that several states share. `case.weight` is a probability, as a
`Fraction`, if `case.weight_kind` is `"chance"`, and a number of draws if it is
`"occurrences"`.

`case.causes` lists the failures of the case with their effects and elements. Failures
with the same effect on the nodes and links of the network share a case, so it can list
the causes of several. `case.cause_weights` tells them apart: it pairs each set of
causes that happened together with its exact weight, and the weights add up to
`case.weight`. For a drawn study they count draws, so divide by `case.iterations` for a
share. A case that never happens, such as a healthy case that is only the reference, has
no sets.

A failure that affects no node or link, such as a cut of a duct that no link uses,
belongs to the healthy case. `case.down`, `case.drop` and `case.circuits` are empty
there, and reports use this case as the healthy reference. Equal delivery alone does not
make a case healthy. If a backup link without traffic fails, everything still arrives,
but the failure has a case of its own, with the link in `case.down`.

An empty set of causes means no failure only if `case.causes_known` is true. A replayed
table, for example, may have a link down without a record of why, and its empty set
still has the weight of the case.

`case.removed` has what the case takes from the network, without the names of the
failures: the nodes, links and directions that are `down` or `drop` traffic, and the
`circuits` that are lost on a link that stays. Two cases of one model with equal
`removed` have the same elements out of service, whatever the cause.

If the [demand is drawn](uncertain_demand.md), each draw is a case with its own causes,
and the healthy reference is the network at the mean demand.

### Link a case to the physical network

`topology(model, case=case)` shows how a case affects the physical network. For the
[shared-duct example](../README.md#run-and-build-models-from-the-command-line), take the
cut with `cut = read_run("records/shared.run.json")["duct-cut"].cases[1]` and call
`topology(cut.model, case=cut)`. The case must come with its own model object.

`wires_over("duct")` then follows the segments of the routes and returns the two wires
over the duct, in the order of the model. The ID of a wire has the address of the link
and both of its ends, so parallel wires are distinct. The method describes the structure
and not the failure. What the cut did and why is in `effects` and `cut.causes`.
`wires_partly_over("duct")` selects the wires that have other circuits outside the duct.
`carried_capacity("duct")` adds up the capacity of the wires over the duct. It is `None`
if there are none, if one of them also has circuits elsewhere, or if its two directions
have different capacities.

Rates are in the readings of the case, by demand or by direction of a link. The load of
a link is the total of all traffic on it, and the route of a single demand cannot be
recovered from such totals.

### Find a way over laid cables

`cable_routes(model, source, destination, limit=4)` suggests routes between the
addresses of two physical places. It looks for the best route and then for the best one
that avoids each cable of the first in turn, so that a second link can take another way.

Each `CableRoute` has its `cables` in order, the places that it passes in `through`, and
its length in the unit of the model. If a cable has no stated length, the great-circle
distance between its ends stands in, and the cable is listed in `estimated`. If its ends
have no coordinates either, it is listed in `unknown` and the length of the route is
`None`. Routes with the fewest unknown lengths come first, then those with the fewest
estimates, then the shortest. `shared[i]` lists the cables that a route has in common
with route `i`.

`netlab.views.cable_routes_view(model, source=..., destination=...)` returns the same as
data for JSON, with `exact`, `approx` and `unit` for each known length.
`straight_length` is the great-circle distance between the two places, rounded to four
digits, or `None` if one of them has no single point on the map.

### Set execution options

`workers=` sets the solver's worker budget. For a controller placement, see
[when NetGraph can solve cases together](https://github.com/networmix/NetGraph/blob/v0.30.0/docs/reference/questions.md#retain-loads-of-selected-cases).
`results=` takes one NetLab-Model `Results` or a sequence of them, for a model
that reads prepared answers.

`outputs=` and `time_outputs=` ask for more data than the answers need. They take a
`StaticSelection` and a `TimeSelection`, which check their options, and not a plain
dictionary. `Run.outputs` and `Run.time_outputs` return the selection, so you can use it
again. In the current process, `run` keeps the [time outputs](time_runs.md)
you request. Its `outcome.answer` includes any diagnostics from the engine.

For an ordinary model, `run_jobs` with `ModelJob(time_outputs=None)` keeps
delivery, recovery steps and the busiest link direction by utilization in each
interval. Pass `TimeSelection()` for loss readings alone. Declared studies and
recipe builds keep the readings they select.

`StaticSelection(loads=True)` keeps the traffic on every link of a computed placement,
and so does `edge_flows=True`. `case.loads` has the rates first by scope, as `(kind,
address)`, and then by wire, as `(link, sender, receiver)`. The receiver is `None` if
the link and the sender already identify the direction. For a `max_scale` question,
`loads` keeps the loads of each case at the largest scale that fits, and there are none
if the search has no finite factor. With `stop_reason == "unbounded"`, the case sets
no limit. A saved search keeps loads for the reference and the worst cases unless
you ask for more. Check `case.has_loads` before you read them.

`case.open_capacities` has, under the same wire keys, the capacity that the case leaves
in each direction. This is the number by which `max_utilization` is judged. Circuits
that work keep their share, rounded down to whole units of `q`, and a direction that
failed, drops its traffic or is hard-drained has zero. The bound is about the whole
placement, so add the loads of all scopes before you divide. Every record has these
capacities, even if it was saved without loads.

`case.fullest` is the direction with the highest load for its open capacity, with its
exact `load`, `capacity` and `share`. Every case of a computed placement has it, also in
a record without loads. A case of a `max_scale` question needs its loads for it.
Directions without capacity do not take part, and it is `None` if there are no others.
Among directions with the same share it is the first in address order, and `ties` counts
the others. An answer of another engine can leave it out: ask `case.has_fullest`.

The model itself defines the units, the search and the draws. The default units are Gb/s
and s. For static questions `units.resolution` is `auto` and `units.precision` is 0.001
by default, and a fixed `units.resolution` sets the quantum. Placement and replay round
capacities down and offers up, and refuse a direction whose positive capacity is smaller
than one quantum. `exclude` of a demand or of a `max_flow` question restricts the paths.
The `resolution` of a scale question is the step of its search, and `up_to` is its upper
limit. To change the seed of a draw, use `model.with_seed(question, seed)`. A job takes
the result as `model_document(model)`, a function of NetLab-Model.

## Divide the loss among failures and traffic

To plan improvements you may want to know which failures cost the most traffic, or whose
traffic is lost. `losses(study, by=...)` divides the loss of a placement or a replay
among those that take part in it. In the triangle below, a cut of the duct `short` and a
failure of the link `ac` in it have the same consequences, so one case holds both. The
policy cuts a duct with probability 3/4 and takes down a link with 1/4.

```python
from netlab_model import build_model
import yaml

from netlab import losses, run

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

(study,) = run(build_model(yaml.safe_load(MODEL)))["fit"].static_studies

found = losses(study, by="element")
print(found.lost.amount, found.lost.unit)
# 37/6 Gb/s
for row in found.rows:
    print(row.key, row.lost.amount, row.loss_weight, row.worst_lost.amount)
# {'physical': 'long'} 3 3/8 8
# {'physical': 'short'} 3/2 3/8 4
# {'link': 'ab'} 2/3 1/12 8
# {'link': 'bc'} 2/3 1/12 8
# {'link': 'ac'} 1/3 1/12 4

for row in losses(study, by="failure").rows:
    print(row.key, row.lost.amount)
# mix/modes/[0]/failures/[0] 9/2
# mix/modes/[1]/failures/[0] 5/3
```

`lost` is the mean loss over the study. A cut of `long` has the probability 3/8 and
loses 8 Gb/s, which makes 3 Gb/s. If several elements are down together, each of them
has the whole loss, and `alone` is the part that it has without the others. The rows
then add up to more than `found.lost`. To take part in a loss is not to have caused it:
a failure that loses nothing by itself also has the losses of the cases that it shares.

`by` takes these names:

| Name | Who takes part |
| --- | --- |
| `element`, `failure` | what failed, or the failure rule that took it down |
| `demand`, `priority` | the demand that lost the traffic, or its priority |
| `reason` | `capacity` or `path`, as in `lost_capacity` and `lost_path` of a case |
| `source`, `destination`, `node` | the ends of the lost traffic, on one side or on either |
| `as` | the AS numbers of these ends, or None for nodes without one |

A demand between groups of nodes with `mode: pairwise` has a flow for each pair, and the
loss of each is known. If several nodes send into one flow, the answer does not say
whose traffic was lost. Each of them then has the loss of the flow in `lost` and none of
it in `alone`.

`where` keeps the failures and the traffic with the given values. With `where={"source":
"a", "element": {"link": "ab"}}` only the losses of traffic from `a` while `ab` was down
count. A value that no case has is refused, and values that never meet in one case leave
a loss of zero. `beyond=0.01` leaves out the cases that lose 1% of this traffic or less.

Read three more numbers before you rely on the rows. `no_failure` is the loss with
nothing failed. `unknown` is the loss of cases whose cause is not recorded, as in some
replays. `unanswered` is the weight of cases that the solver refused, and if it is not
zero, all losses are lower bounds. `basis` says what the weights count: the exact
chances of the `cases` that the failure rules give, or `draws` out of `total_weight`. A
rule such as `any: 1` gives every element the same chance. If you wrote it only to try
each failure once, the shares describe this list and not how often the network fails.

`table_view` of [`netlab.views`](#read-study-tables-and-case) divides the same losses by
combinations of failures, and `case.cause_weights` has each combination for a
calculation of your own.

## Combine readings when some are unknown

A largest loss over ten runs of which two stopped early is only a lower bound.
`combine_readings(how, parts)` takes one `PartReading` for each run, case or period and
returns a value together with what is missing. `how` is `largest`, `sum`, `count` or
`mean`:

```python
from fractions import Fraction

from netlab import PartReading, Quantity, ReadingGap, combine_readings

at = tuple(Quantity(Fraction(n), "ms") for n in (0, 50))
stopped = ReadingGap("stopped", "budget_exceeded", at, Quantity(Fraction(200), "ms"))
lost = combine_readings(
    "largest",
    [
        PartReading(Fraction(1, 4)),
        PartReading(Fraction(0)),
        PartReading(None, stopped),
        PartReading(None, ReadingGap("no_traffic")),
    ],
)
print(lost.bound, lost.value)  # at_least 1/4
print(lost.known, lost.total)  # 2 3
print(lost.reason)
# 1 stopped at 50 of 200 ms (budget_exceeded); 1 no traffic offered
```

- `stopped`, `not_reached`, `not_recorded`, `not_run` and `calculation_failed` stand
  for an unknown value. `calculation_failed` means the calculation ran and returned no result.
  A largest value, a sum or a count is then `at_least` its `value`. If all that is
  known is 0, this says nothing about the others, and `value` and `bound` are None. `count`
  has the number of readings above 0.
- A stopped run can also have a value: `PartReading(run.lost, run.gap)` is the loss until it
  stopped. It counts for the bound but not as `known`.
- A mean stands on the `known` readings alone. It has a `bound` only if they are all.
- `no_traffic`, `no_change`, `no_delay` and `no_time` mean that there is nothing to
  measure, and `total` leaves them out.
- The readings need one unit and cannot be negative.

`TimeRun.gap` is None for a run that covered its whole window. `view()` gives a reading as
JSON, and `reason` has all gaps in one line for a table or a CSV file.

## Run model jobs in Python

`run_jobs` runs independent rows, each described by a `ModelJob`, in separate
processes and saves a record for each. `processes` limits the total number of worker
processes, one by default. With `processes=shared_limits(len(jobs), time_ranges=True)`
from `netlab.machine`, free memory and processors set the limit and a single row can use
spare processes, as with [`netlab run`](cli.md#published-records-and-exit-codes).
A row from a model file with one independent timed question can share its runs across
these processes if NetLab expects a speedup. Ready rows get first use of free processes.
Short questions stay in one process, as does each row when only one process is allowed
or the automatic scheduler has no reading of free memory. NetLab assembles the runs
in their original order, giving the same answer when the question completes.
NetLab shares the available CPUs among the active workers. Set `ModelJob(workers=...)`
to choose the row's [solver threads](#set-execution-options). The record includes the
applied number, and the plan includes only an explicit setting. Worker processes import
your script, so start the work under `if __name__ == "__main__"`.

```python
from pathlib import Path

from netlab import ModelJob, StaticSelection, read_run, run_jobs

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

A `completed` row can have questions without an answer. In the second job, `healthy`
saves its path costs, and `stale`, which replays kept forwarding and has none, is
refused. A row that was refused, failed or ran out of time has a `reason` and no
outcomes. Each row is saved in one step as soon as it is finished, while the others
still run.

A job takes a model as a mapping or a `Path`, and its output as a `Path`. `libraries`
and `results` are tuples of paths or documents, in order, and the worker loads them. An
invalid argument of the whole call, or two rows with one name, raise an error before
anything is saved. If only the inputs or settings of one row are bad, the row is saved
as refused with its issues, and the others run. `batch.plan` has the jobs as they were
run. If you pass a `report`, or the jobs come from a file that [declares a
study](study_file.md#read-the-results), `batch.study` has the [plan of the
study](study_plan.md).

`price_equipment=True` adds CAPEX and watts to the record, and `max_rows` changes the
[row limit](cli.md#raise-the-row-limit) of the models that the row builds. `outputs`
takes the same selection as `run`. If an option cannot be saved at all, the row is
refused. An option that can be saved may still not apply to one question, which is then
refused with `unpublishable-output`. A maximum-scale search saves `loads` and
`edge_flows` at the scale that it found.

`read_run` checks the whole file and opens it, without solving anything and without the
original inputs. Rates and verdicts are in the outcomes and their cases, and further
details, such as the steps of a scale search, in `Outcome.evidence`. For a published
placement, take the element of `outcome.evidence["document"]["answers"]` and pass it to
`netlab_model.unfold_case(answer, study=0, case=0)` for a detached copy of one case.
For traffic after excusing failed ends, use the outer `offered_units` of each
entry in `case["rows"]`. The [placement format](https://github.com/networmix/NetLab-Model/blob/v0.5.0/docs/placement-answers.md)
explains the nested delivery reading and which zeros the compact record omits.
A `Run` also has the versions and files that
it was made from, the build steps, the digest of
its content and whether it can be reused. [Run
records](../dev/ARCHITECTURE.md#run-records) lists the fields that are checked. For a
time run both the writer and the reader compare the horizon, the quiet time and the
precision with the model. A valid partial time run can be read for the period that it
covers, but has no reuse key.

For a single model, `run.model_text` gives the original text of the file. If
the file declares a study, read it from the plan with `plan.model_text(row)`
for a named row or `plan.model_text()` for a single archived source. For SDK
jobs built from model files, the plan collects the text from the published
records. These accessors return `None` when the source text is unavailable.

`model_text_changes(recorded, current)` accepts text or UTF-8 bytes and returns
the differing written values with their paths. It ignores line endings and
comments.

A file that `read_run` or `read_header` refuses raises `RecordError`, a `ValueError` whose `issue` has
the reason as a code in `rule`:

| `rule` | The file |
|---|---|
| `record-damaged` | is cut short or changed, or its content does not match its digest |
| `not-a-record` | is empty, uses a schema other than `netlab-run/10`, or is something else |

`record_error_files(error)` returns the `Path` locations named by a run or plan
reader's error. It returns an empty tuple when the error has no file location.

Each process builds a row and then solves it. If rows share their first recipe steps,
the process keeps the model after these steps for the rows that still wait, and takes
such a row next. Another process that has nothing else to do repeats the shared steps, so
a step can run [several times](#compose-recipe-steps) in one batch. If a process dies,
its current row fails and a new process repeats the shared steps from the checked inputs.
The batch and the plan keep the order in which you gave the jobs.

## List the records of a folder

`read_header` reads at most the first 64 KiB of a record. Use it to list a
folder without loading the answers.

```python
from pathlib import Path

from netlab import read_header

for path in Path("records").glob("*.run.json"):
    header = read_header(path)
    print(path.name, header.row, header.status, header.source)
```

`header.source_sha256` is the digest of that model file, which tells whether two records are
of the same text. It does not check the rest of the file. Open the record with `read_run` before you use
its answers.

## Choose how to publish

By default `run_jobs` and `write_plan` write only to names that are not in use, so use a
new directory for each batch. `run_jobs` checks all output names and `plan_path` before
it starts any work or sends an event, and `write_plan` checks its name before it writes.
If a file appears at one of the names in the meantime, it is kept and the write fails.
Records that were already saved remain.

Pass `plan_path` to save a declared study's plan before the first record.
NetLab updates the plan as it publishes rows. `batch.plan_sha256` gives the
digest of the finished plan. If the jobs declare no study and you pass no
`report`, NetLab creates no plan file and `batch.plan_sha256` is `None`.

To [reuse answers after a price change](run_record_identity.md#reuse-answers-after-changing-prices),
pass `previous={row: path}`, where `row` is the row name and `path` is a
`pathlib.Path` pointing to its earlier record. NetLab rebuilds the model and
checks the inputs, settings and packages. If it cannot reuse the answers, it
solves the row again.

`overwrite=True` replaces a file in one step. This can make an [earlier
plan](study_plan.md#save-the-study) unusable, because it refers to the old record. Any
other value than a boolean raises `ValueError`.

Without `overwrite` the file system of the destination must be able to create a file
only if it does not exist. If it cannot, the write is refused. The directory of an
output may lead through a symbolic link, but not if you pass `inputs` or
`output_parent`.

A batch keeps the publication path, status and digest of each record. `batch[name]`
opens the record in the directory chosen at the start, even if an output symlink now
points elsewhere. If the file is absent there, it tries the written output path.
In either location the record must match the publication digest.
If you want to replace the file yourself, keep the `Run` that you opened before.

Use `netlab.artifacts.publication_staging_directory(path, output_parent=(device, inode))`
to keep a worker's temporary files on the output filesystem. Pass an unused output path
and the device and inode of its existing parent, obtained from that directory's
`stat()`. The context manager checks the parent, yields a private working directory
beside the output, and removes it when the block exits. Use the usual publication
calls to write the final records.

With `keep_screens=True` the process that solves a row also stores what the Study page of
the [workspace](../ui/README.md) and the first page of the record show, in the user's
cache. The workspace runs its rows so, and these pages do not wait for the records to be
read again.

## Follow and cancel a batch

`run_jobs` calls `on_event` with a `JobEvent` for each step of a row. The calls come one
after another on the thread that called `run_jobs`. Events compare equal when
`kind`, `row`, `stage` and `status` match.

- `queued` comes for every row, in the order of the jobs. It comes again for a row that
  was stopped because free memory ran out and that will start once more, which happens
  only with the limits of `shared_limits`.
- `started` and `finished` surround each stage, `build` or `solve`, and `finished` has
  its status. A row whose build failed has no `solve`.
- `published` follows a successful save, including a refused row. It carries
  `Run.content_sha256` as `content_sha256` and the file's digest and size in bytes
  as `file_sha256` and `file_size`. If you passed a `report` or the file declares
  a study, `report` includes the questions selected for its metrics.
- `cancelled` replaces what is still missing when the batch is cancelled.

To receive a few readings with each `published` event, pass a picklable
`project_run` function to `run_jobs`. It takes a checked `Run` and returns a
dictionary for `event.projection`. Its time falls outside the solve timeout.
An exception from this function ends the batch.

`build_timeout` limits each row's build and `ModelJob(timeout=...)` limits its solve,
both in positive seconds. Time runs from the start in the worker until the result
arrives, excluding the initial queue wait and any time a callback holds up a ready
continuation. A timed question split across processes has one solve deadline for the
row, including preparation, the runs, transfer and assembly of the answer.
NetLab checks for overdue work at intervals and discards late results. Reporting a
timeout can also wait for the parent process to finish decoding a reply.

To stop a batch, pass a `threading.Event` as `cancel` and set it. NetLab stops the
workers, sends `cancelled` for every row that is not saved, in the order of the jobs,
and raises `concurrent.futures.CancelledError`. Saved records remain. A cancelled row
has no record. With `plan_path` a cancelled study keeps [its
plan](study_plan.md#finish-an-interrupted-study). If all rows were already saved, the
batch returns as usual.

## Preview and grant inputs

`preview(job, inputs=files)` checks a job and returns the finished model. It runs the
recipe but solves nothing and saves nothing. If the job is refused, it raises
`InputError`, whose `issues` have the places in the source where they are known.
It can keep completed recipe steps in a local cache as described below.

`inputs` limits the files that a job may read, for `preview` and `run_jobs` alike. It is
a collection of `Path` values, or a mapping from each `Path` to the SHA-256 that its
contents must have. Reading any other file, a symbolic link or a file that has changed
is refused. Without `inputs` there is no limit.

`netlab.study_file.recipe_input_names(source_bytes)` lists the file arguments of
built-in recipe steps, including names resolved from study variables. Resolve the names
against the recipe's directory to prepare an `inputs` grant or the CLI's `--input`
options. The call lists declared names without opening their files.

A model that a recipe built does not itself know the lines of its files. Pass a
dictionary as `places` to get them for what the `add` steps wrote: `preview` fills it
with a `Place` for each path of the model, in the recipe or in the file that a step
names. A value that a later step changed is not there. The dictionary describes one
call: `preview` empties it first, so it is empty after a refusal.

To check text that is not saved yet, pass `source=draft_bytes`. The bytes stand in for
the model or the recipe that the job names, and relative paths in them start from its
directory. The original file and its dependencies still need permission, and if you gave
a digest for the original, it must match.

### Check quantities

`warnings(model)` lists what NetLab accepts but what looks like a slip. `netlab check`,
`netlab run` and the workspace show the same warnings, and a saved run has them in
`run.warnings`. Each has a `code`, a `message` and its `place` in the source. With
`include_place=False` the message does not repeat the place.

Warnings about quantities also have the exact `amount` and `limit` as text and their
`unit`. `traffic-exceeds-links` names the `question` if it is a question that selects
the demands. `platform-too-small` compares the `attrs.capacity` that TopoGen writes for
a platform with the capacity of the links attached to it, each counted by its larger
direction.

`unread-field` names a routing fact that no routing reads, such as the `asn` of a node
that no domain with `routing: bgp` holds, or a `decision_delay` in a domain without
BGP. There is one warning for each `field`. `record` is the first node or domain that
writes it, `others` counts the rest, and `needs` lists what would read it.

`own-as-refused` tells that a node, the `record`, has no route to a `destination` of a
demand under BGP, although nothing has failed. The `neighbour` announced one, but its
`as_path` has the node's own `asn` as many times as `occurrences` says, which is more than
its `allowas_in`. `during` names the planned work in whose state this happens, and is
missing without one. There is one warning for each AS number and limit, and `others` counts
the other pairs of a node and a destination that it stands for. The warning reads the
questions over BGP without their failures, because a loss after one can be intended. A
placement is read in each of its maintenance states, and a question about time with each
work alone. Works that go on together in a run are not checked together.

### Build a recipe prefix and resume it

`preview` can build a part of a recipe and keep completed steps. `upto=2` builds through
the second step, and `upto=0` checks the starting model. `reuse` names a directory in
which the built-in steps leave their results. A later call takes over every step up to
the first one that has changed, by its parameters, its files or the versions of the
packages.

This script builds the first two nodes and reuses them when it adds the third.
Keep the main guard because a timed preview starts a worker process.

```python
from pathlib import Path

from netlab import ModelJob, preview

if __name__ == "__main__":
    steps = tuple({"add": {"network": {"nodes": {name: {}}}}} for name in "ABC")
    job = ModelJob("draft", {}, Path("draft.run.json"), recipe=steps)
    cache = Path("preview-cache")
    prefix = preview(job, upto=2, reuse=cache, build_timeout=600)
    complete = preview(job, reuse=cache, build_timeout=30)
    assert tuple(prefix.nodes.addresses) == ("A", "B")
    assert tuple(complete.nodes.addresses) == ("A", "B", "C")
```

A map from Census data can take minutes. With `reuse`, building an uncached
`geography_from_census` step requires an explicit `upto` and a `build_timeout`
of at most 600 seconds. If it is step 2, the same two calls build the map once
and reuse it when checking the whole recipe.

`on_step` is called in your process with a `PreviewStep`, which has the index, the name
and the status of a step: `started`, `finished` or `reused`. Set the `threading.Event`
passed as `cancel` to stop the build with `concurrent.futures.CancelledError`. Steps
that were completed before a cancellation or a timeout stay in the directory, and a
timeout names the step that was running, if it is known.

### Inspect a prepared topology

`netlab.views.preview_topology_view(model)` describes the network of a model before
anything is solved. This example previews two nodes without links:

```python
from pathlib import Path
from netlab import ModelJob, preview
from netlab.views import preview_topology_view

job = ModelJob("draft", {"network": {"nodes": {"A": {}, "B": {}}}}, Path("draft.run.json"))
view = preview_topology_view(preview(job))
print(view["navigation"]["counts"])
# {'physical': 0, 'nodes': 2, 'wires': 0, 'demands': 0}
```

`questions_view(model)` lists the questions in the order in which they run, each with
its `name` and `type`. `netlab check` prints this list and returns it as
`data.questions`, and the workspace has it as `questions`.

`selection_counts(model)` gives the sizes of the selections that NetLab-Model resolved, and
`attribute_value_counts(model)` lists the texts and flags in the attributes with the number
of elements for each. Both show before a run whether a pattern or a condition finds what
it should:

```python
from netlab_model import build_model, read_document
from netlab.views import attribute_value_counts, selection_counts

model = build_model(read_document("""
network:
  nodes:
    leaf: {count: 4, attrs: {role: leaf}}
    spine: {count: 2, attrs: {role: spine}}
  links:
    fabric: {ends: [leaf, spine], capacity: 100}
failures:
  one-spine: {nodes: "**", match: {attrs.role: spine}, any: 1}
  one-link: {links: fabric, any: 1}
""", name="fabric.yaml"))
print(selection_counts(model)["failures"])
# {'one-link': {'links': 8}, 'one-spine': {'nodes': 2}}
print(attribute_value_counts(model))
# {'nodes': {'role': [['leaf', 4], ['spine', 2]]}, 'links': {}, 'physical': {}}
```

The answer of `selection_counts` has the sections `domains`, `demands`, `failures`,
`questions` and `health`, with the selections that their records state themselves. Records
inside others and the selections of other sections, such as `maintenance`, are left out. A
failure has the number of elements that it draws from, as `failure_pool` of NetLab-Model
finds them: the eight links above have one name, and each can fail by itself. For a mix of
failures, `modes` has a list for each mode, with the size of each of its failure sets. The
`nodes` of a routing domain are its routers. A domain that also names links has no count of
nodes, because its routers then include the ends of those links, and neither has a domain
without routing.

A number in `attribute_value_counts` is a frequency in the whole network. Nodes and links
that hold others are not counted, and neither are the matches of a narrower selection.
Numbers and attributes with more than 40 values are left out, so a value that is not
listed can still be there.

`written_fields(model, "demands", addresses, ["source", "rate"])` gives fields of elements in
the words of the model document, by address. The members of a family share the records of the
file, so a value can have variables, as `'plane[$p]/A'` has. A field that a parameter gives has the
value of the parameter.

The view is a frame, which has either the whole topology or the neighborhood of one
object. `navigation.mode` is `full` or `neighborhood`. In both, `counts` describes the
whole topology and `omitted` the objects that are not in the frame, by `physical`,
`nodes`, `wires` and `demands`.

A frame is full if the topology has at most 1024 objects and 8192 links between physical
objects and the wires over them, and if its estimated size is within 3 MiB. No object
may have too many relations either, for example more than 96 wires and demands on a node
or 64 carriers on a wire. Otherwise the frame is a neighborhood of at most 18 physical
objects, 18 nodes, 24 wires and 8 demands around `navigation.focus`. Choose the center
with `focus={"kind": "node", "id": "A"}`. Without it, a preview takes the first end of a
demand or, if there are no demands, the first object. The ID of a node is its address,
and that of a wire has the link and both ends in the order of the topology.

In a neighborhood, some lists contain only objects of the frame: `children`, `segments`,
`segment_of`, `nodes` and `wires` of a physical object, `wires` and `demands` of a node,
and the ends of a demand. A physical object counts what is missing in `omitted`, for
example `{"segments": 3}`. Other references can lead out of the frame: `site`, `holder`
and `ends`, the first segment of a route that has none in the frame, and the carriers of
a wire, of which at most 16 are listed. The delay of a wire is `deferred`.
`navigation.focus_details` has the number of segments of a physical object in focus, or
of carriers of a wire. The complete lists come from `facts(model, section="segments",
focus=physical_ref)` and `facts(model, section="carriers", focus=wire_ref)`.

A frame has more fields than `topology_view(topology(model))`, the form without limits
that `netlab --json check` prints. Nodes have `group`, `role`, `tier` and
`geo_location`, and physical objects `geo_location`. Wires have `state` and
`circuit_loss`, and their directions `effects`, which belong to a case and are null in a
preview. The response also has `groups` and `parallels`.

`locations` says where each visible node and wire comes from, with `ref`, `sites`,
`declaration` and `fields`. `sites` has the site of a node, or those that a wire joins.
Only wires have `fields`, for `via`, `metric` and `capacity`. Each entry has a list of
`places` and a `status`: `exact` if a place belongs to the declaration or field of the
object itself, `shared` if it can also affect others, and `unknown` if there is no
usable place. A place has `source`, `line`, `column` and a typed `key_path`. Before you
offer to open or edit it, make sure that the source is the file and the version that you
checked.

Without `focus` the preview also has `sites`, the whole network by site with its map, in
the form that [`RunExplorer.sites`](#the-network-by-site) gives with `with_map=True`.
`ref` and `losses` are `None`, and nothing is down. `preview_sites(model, demand=name,
opened=refs)` returns the same with the ends of one demand and the inside of the cities
and sites that you choose.

#### Read a topology for drawing

`topology_view(source)` takes a model, a `Topology` or a static `Case` and returns all
of its objects and relations without the limits of a frame:

- Each value has its unit, and also the unit that the model states. Its status is
  `stated` if it is written at the wire, `default` if a rule of the model gives it, and
  `unknown` if there is none. A direction of a wire has its rated capacity and its
  propagation delay.
- A field that can be edited has its place in the source and the number of other objects
  that take their value from there. If it reads a variable, `values_from` has the
  definition in `vars` and counts what else reads it.
- `map_point` is the point at which a physical place is drawn. These are its own
  coordinates or, if it has none, the spherical center of its members, provided that all
  of them have coordinates and lie within one kilometre of each other. `map_group_chord`
  is this distance as a chord of the unit sphere, for a program that groups nodes
  itself.
- `data_sources` lists each source that the map of the model
  [states](#role-tier-and-geographic-location), once and in alphabetical order, also
  for a part of the network. A program that shows the map gives them as its credits.
- `domains[].nodes` lists the nodes of each domain. `domains[].records` has the key paths of
  the records that write its `nodes`, `forwarding` and `meshes`, since the members of a
  family share records such as `net` and `net[$p]`. A path is null if only a blueprint or a
  rule writes the domain.

`within=(west, south, east, north)` selects a part of the map, also across the
antimeridian if east is less than west. `focus` with the reference of an object selects
its neighborhood. The view then counts the objects and the members of domains that it
leaves out.

`preview_topology_view(model)` has the same fields under `topology`, but its frame of a
large network can defer the delay of a wire. `short_elements(model)` lists the cables
that are shorter than the distance between their ends, which often shows a wrong unit.

#### Role, tier and geographic location

NetLab reads four conventions from the `attrs` of a model to draw it. They do not
change any answer, and for NetLab-Model they are attributes like any other.

| Key | Where | Accepted value | View field |
|---|---|---|---|
| `attrs.role` | Node | Any string, passed as written. NetLab does not interpret it. | `role` |
| `attrs.tier` | Node | An integer of at least 1. Tier 1 is the top. | `tier` |
| `attrs.lat`, `attrs.lon` | Node or physical object | Both numbers, WGS 84 decimal degrees, latitude from −90 to 90 and longitude from −180 to 180 inclusive | `geo_location` |
| `attrs.data_source` | Physical object | A nonempty string with the holder and the name of the data that the map comes from | `data_sources` of the view |

A boolean is not a number here, and neither text such as `core` or `"1"` nor a fraction
or zero sets a tier. A missing or refused value gives `null`. NetLab never guesses a
tier from names, demands or roles.

`geo_location` is `{latitude, longitude, inherited_from}` or `null`. If the object has
its own pair of coordinates, `inherited_from` is null. If it has neither key, NetLab
looks in the `site` of a node, or the `holder` of a physical object, and then further up
to the nearest place with coordinates. `inherited_from` is the address of that place,
even if it is not in the view. A node also has `source`, which is `own` or `place`. A
single key, a value that is not a number or one out of range makes the declaration
invalid. The object, and those that would inherit from it, then have `null` and not the
pair of a place further up.

`navigation.attributes` counts the whole model in both modes, with `available` and
`total` for each field: nodes for `role` and `tier`, and physical objects with an own or
inherited pair for `geo_location`. `rejected` lists each invalid declaration once, with
`ref`, `field` and `reason`. A key that is simply absent is not listed.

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
# spine 1 {'latitude': 39.74, 'longitude': -104.99, 'inherited_from': 'denver', 'source': 'place'}
print(view["navigation"]["attributes"]["tier"])
# {'available': 1, 'total': 2}
print([item["field"] for item in view["navigation"]["attributes"]["rejected"]])
# ['attrs.tier', 'attrs.lon']
```

The node named `leaf` has the role `spine`, because only the attribute counts.

#### Groups and parallel wires

A frame groups similar nodes, so that a screen can draw them as one. The groups follow
the families that the model declares with `count` or `expand` and never the names. The
`group` of a node is `{holder, family, site}`. If something that holds the node belongs
to a family, the nearest such holder is `holder`, for example `plane-a/pod[1]`, and
`family` is null. Otherwise a member of a family of at least two nodes has its holder
and the pattern of the family, for example `leaf`. `site` is the site of the node in
both cases, so a family at two sites forms two groups. All other nodes have `group:
null`.

Each entry of `groups` describes one group within the frame:

| Field | Meaning |
|---|---|
| `key`, `label` | The key, and the holder or the family pattern as text. |
| `members` | `total` in the model and `shown` in the frame. In a case also how many of those shown are `down` or named by a cause (`causes`). |
| `components` | The connected parts of the frame's logical graph that contain the shown members. The graph has all shown nodes and wires, including failed ones. |
| `inside` | The number of wires of the frame between members. |
| `between` | An entry for each other group or ungrouped node, with its group key or node reference as `key` and counts of the wires to it. |

Each node of a frame has its own `between`, with an entry for each other group, which
may be empty. An entry has the number of `wires`. In a case it also has how many of them
are `down` or `partial`, have any consequence (`affected`, which includes lost circuits
and drops) or are named by a cause (`causes`, where a direction stands for its wire).
`loaded` counts the wires with a load in either direction in the selected scope, and is
null without one. Apart from `members.total`, all counts are about the nodes and wires
of the frame. They include every cause and direction, also those that the response
leaves out. The counts of a case are null in a preview.

`parallels` lists what a screen can mark with ×N. A `logical` entry is two or more wires
of the model between the same nodes, and a `physical` entry two or more physical objects
between the same places. At least one of them is in the frame, and `wires` has their
`total` and `shown` numbers. A logical entry adds up the configured capacity of its
shown wires for each sender, and `capacity.complete` is false if some are outside the
frame. A physical entry has no state.

A group key is not an object. Use it in `objects(..., group=key)` or in `ends`, but not
as `focus`.

## Read the summary of a run

`summary_view` gives the short answer that `netlab run` and `netlab inspect` print, as
data, and `summary_text` the lines themselves:

```python
from netlab import read_run
from netlab.views import summary_text, summary_view

summary = summary_view(read_run("records/shared.run.json"))
print(summary_text(summary))
(study,) = summary["questions"][0]["studies"]
print(study["worst"]["ref"]["offset"], study["worst"]["lost"]["exact"])  # 1 80/1
```

`questions` has every question in the order of the record. Amounts have `exact`,
`approx` and `unit`, and a number that the answer does not have is `None`. Everything
that a line says has a field, so a client does not have to work it out from the numbers.

A placement question has an entry in `studies` for each failure study. It states
`verdict`, `loses_traffic`, `excuses_traffic` and `complete`, which is false if some
cases have no answer, so that the worst case is known only among the others. If none of
the cases with a failure has an answer, the line says `0 of 2 cases answered`.

`short_plans` names the demands whose LSPs are planned with less than was asked for.
This is not itself a loss. It is about the case with the largest gap, `ref`, and has up
to five demands with the largest gaps in `largest` and their number in `count`.
`case_count` is the number of cases with such a demand. If some cases have no answer,
the line says how many have one. A run keeps the plans of meshes
only with `outputs=StaticSelection(plan=True)`. Without them `recorded` is false, and
the summary says so. `case.lsp_plans` has an `LspPlan` for each
demand, head and tail. The plan and the summary both use `pair_requested` and
`pair_planned` for the totals of all demands on these LSPs. `lsps` and `lsps_up`
give the number of LSPs and how many are up. See [how a controller lays
LSPs](https://github.com/networmix/NetLab-Model/blob/v0.5.0/docs/language.md#how-a-controller-lays-lsps).

For a `loss_over_time` question `shown` is the run that the line describes, and
`largest_loss` the greatest loss of all runs as a [combined
reading](#combine-readings-when-some-are-unknown), with the run as `ref`. If some runs
stopped early, its `bound` is `at_least`.

A maximum scale states `fit`: `largest`, `at_least`, `none` or `every_multiple`. Its
`bottleneck` is `None` if no step of the search stopped the healthy network. Otherwise
it has the `status` `established` or `not_established`, `scale`, `next_scale` and the
`quantum` of the rounding. Both scales have a `text` with as many digits as tell them
apart. `established` means the boundary proves the next step cannot fit. The search can
stop at a sufficient proof. If the search found a boundary that traffic has to cross,
`boundary` describes it:

| Field | Meaning |
|---|---|
| `places`, `place_count` | The places on the named side, up to 64 of them, and their number. |
| `direction` | Whether the traffic leaves these places or enters them. |
| `capacity`, `needed`, `needed_next` | The capacity across the boundary and what has to cross it at the scale and at the next one. |
| `limit` | The last scale that the boundary allows. |
| `load` | The recorded load across it, or `None` without loads. In a run in the same process, ask for them with `outputs=StaticSelection(loads=True)`. |
| `corridors` | The corridors with the most capacity. |
| `id` | The same for the same places and direction in every record. |

`places` and the `ends` of a corridor are names to read, and `refs` beside them identify
the places. Without a boundary, `reason` says why there is none. With one, `reason` is
`boundaries-ruled-out` if an exact search showed that no boundary between places stops
the next scale, and `None` otherwise. The [command-line
guide](cli.md#what-holds-the-maximum-scale) explains the terms.

A time question states `role`, `covers_time`, `loses_traffic`, `stable` and `complete`
in `shown`. For a [backbone with tunnels](time_runs.md#run-a-backbone-with-tunnels),
`tunnels` has the clock of the controller with its `mode`, the loss by demand and the
events of the tunnels.

For a comparison, pass the result of `compare` with its `rows` and `report`. Each metric
then has the median of each variant, with the number of values in `count` and of rows in
`planned`, and `claims` has the claims. The comparison is `descriptive` if no plan
declared a claim.

## Explore a checked run

`netlab.views.RunExplorer` reads the cases, the objects and the neighborhoods of one
saved run, in pieces that fit on a screen. Keep one explorer while you move between
cases, because it remembers the topology. This example uses the [shared-duct
example](../README.md#run-and-build-models-from-the-command-line):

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

`row()` returns the run as `run_view` does and marks the questions whose cases come in
pages. `case_rows()` and `objects()` return a page with `offset`, `total` and `items`.

`case_rows()` starts with the case that loses the most in a placement, as `summary_view`
judges it, or keeps the order of the record with `order="case"`. Its `offset` counts
rows in this order, and `case_index=178` gives the page with case 178. Each row has
`ref`, the `names` of what failed, `size`, `text` and, for an answered placement,
`delivery` with exact amounts. `ref.offset` is the position of the case among all cases
of the question, from 0, which the other methods take.

Pass a reference from one of these pages as `focus`. That of a wire has the link and
both of its ends.

### List failures and follow one over time

`failures()` lists the failures of a `placement` or `loss_over_time` question with the
greatest loss first, and says what the other questions answered. `failure()` opens one
of them and `failure_moment()` shows the network at one time.

`questions` and `lists`, the lists of failures, keep the order of the model file. If two
lists have the same kind of failure, `apart` says what their questions ask differently,
such as the scale of the demand. Without `question`, `list` is the first one that lost
traffic. If none did, it is the first with failures.

NetLab links a time run to every placement case with the same demand
definitions, draw seed, failed elements and failure time. Two questions can
offer the same total traffic and still differ in what each demand offers.

If several runs match one case, NetLab prefers a run whose routes settled.
It breaks ties by preferring recorded loss, then the case's own failure policy,
then record order. The `time` field of `failure()`
identifies the selected question, study and run. To open a specific run, call
`failure(question, study, run=...)`.

One row then has the loss `during` and `after` convergence:

```python
from pathlib import Path

from netlab import ModelJob, TimeSelection, read_run, run_jobs
from netlab.views import RunExplorer

if __name__ == "__main__":
    job = ModelJob(
        "arpanet",
        Path("tests/data/models/arpanet.yaml"),
        Path("arpanet.run.json"),
        time_outputs=TimeSelection(delivery=True, loads=True, recovery=True),
        workers=1,
    )
    run_jobs([job])
    explorer = RunExplorer(read_run(job.output))
    (row,) = explorer.failures()["list"]["rows"]
    assert round(row["during"]["share"], 3) == 0.309
    assert round(row["after"]["share"], 3) == 0.224
    assert row["settled"] == 12

    time = explorer.failure("loss-one-link", case=row["case"])["time"]
    update = time["last_updates"][0]  # the FIB update that ended a loss last
    view = explorer.failure_moment(
        "loss-one-link",
        case=row["case"],
        at=time["instants"][0]["exact"],
        leaf=update["leaf"],
        node=update["node"],
    )
    assert "blackhole" in [way["outcome"] for way in view["path"]["ways"]]
```

In `time["last_updates"]`, each router counts the demands that needed its update
to recover. NetLab keeps the other updates at that instant and walks the paths
with the router's old table. If any branch still loses its route, the demand
counts here. A full link does not count as a lost route.

If no single update was necessary, NetLab looks for the first router whose
update alone would have restored all paths. It checks routers from the source
outward on the old paths, then on the new ones. If only a combination works,
the first changed router in that order gets the demand. When the old tables
already deliver all traffic, no router gets it. If `time["last_updates_overlap"]`
is true, some demands needed several updates and appear in more than one row.

`time["last_change"]` is the update that ended the convergence, which need not have
helped any demand: its `node`, the destination `to` if it changed only one route, and in
`others` how many more nodes changed at the same time. A run records the routes to nodes
with traffic. If the last change was of another route, `last_change` is `None`.

`text` of a question, and of a study of a placement, is a list of lines. Each has its
words in `text` and, if it begins with a name from the model, that name in `name`.
`capitalize` says whether a page can begin the line with a capital letter, which would
change the spelling of a name. `facts` has the main values of the line for a page that
shows no sentences. Every number of the line is there as a number with its unit. A fact
has these fields, and `None` in those that do not apply:

- `value`: a number, or a state in words such as `No loss`. If it has a `text`, show that.
- `metric` or `label`: the metric that the value belongs to, or else its name.
- `bound`: `exact`, `at_least` or `at_most`, or `None` if the line does not say.
- `of`: the whole that the value is a part of, such as the offered traffic.
- `share`: that part of the whole, beside the amount in `value`.
- `count`: the cases, draws or runs behind the value, as `count` of a `total` and their
  `kind`. One of the two numbers can be `None`. An exact chance has no `count`.
  Beside what is the largest or the least over all cases, of which some have no answer,
  it tells how many have one.
- `interval`: `low` and `high` of a probability from draws and the `level`, or the range
  of a value that is not known exactly, without a `level`.
- `at`: a number that the label names, such as the scale of `Needed at scale 1.25`.
- `case`: the `number` of the case or run that has the value, with its `study` and its
  `case` or `run` as `failure()` takes them. They are `None` if nothing opens the case.
  The facts after it that name `this case` are of the same one.
- `message`: the reason for a value that is missing, or what the value means.

`broken` has the lines about limits that the answer breaks.

`after` of a joined case is the loss of the placement. `simulated` is the loss at the
end of the run, which differs if the demand changes with time. `differs` in the summary
of a list counts the cases for which it does, and `traffic_changes` of a row tells
whether the run ends with other traffic than the placement has. It is `None` if the run
did not record `delivery`. A loss that a run answers has the `interval` in which it held.
If nobody simulated the failure and a question over time can follow it, `failure()` has
`ask`. `failure_over_time()` can still name a time that the model has to state first.

What a run did not record is `None` and never taken from another answer. Without
`delivery`, `row["during"]` and `view["demands"]` are `None` and `row["loss_recorded"]`
is `False`. It is `None` if nobody simulated the failure.

`readings` of a row says how far each number can be trusted. It has the `value`, the
`bound`, which is `at_least` if the run ended too early, and a `gap` with the `kind` of
what is missing. A `value` has `exact`, a fraction as text, `approx`, a number for display,
and `unit`, so that two close readings can be told apart. In `failure()` it also has the
`convergence`, and `time["volume"]` is such a reading. If the next event came as soon as
the routes were at rest, the loss after convergence has the gap `no_time`.

`time["after_at"]` is the exact time of the last change of the network, and `after` the
time from which it is at rest. Both are `None` if no time is left after convergence.
`complete` says whether the run reached its `horizon`.

`reference` in `failure()` is the loss of the same network at the same time without this
failure: `loss` at the end of the part, the share of it as a `reading`, and its `course`
over time. `kind` says where it comes from: `static`, the placement without failures,
`control`, the run without failures, `outages`, `works` or `outages_works`, that run with
the outages and works of the question still in it, or `before`, the state that a later
event of a run found. The last one is there only if the question has no run without
failures. It holds until
something else changes. `until` then has the time `at` and the `kind`: `changed`,
`not_at_rest` if routes were still changing at the event, or `not_reached` if the run
without failures stopped there. It is `None` if the reference is known to the end.
`base` of a row is the loss without the failure at the time of its own loss, and `base`
in the summary of a list is that share if it is the same for all rows. Both have `exact`,
`approx` and `unit` too. In a moment, `reference` has the kind, and `healthy` of a demand
what it receives then.

In `time["flows"]`, `recovery_time` counts from the event that took the route.
If the part ended before the demand had one, `unknown` has the `reason`, its `state` for a
page and the `message` that explains it. The reason is `interrupted` if the next event came
first, or for example `stopped` if the run ended.

In `failure()`, `weight` is the number of draws or the chance of the case among all of
its study, and `same_loss` counts the other failures that lose as much and names the
`next`. If several failures leave the same network, a row has `cause_sets`, in which
each set has the places of the `causes` that failed together.

#### One moment of a failure

`at` is `before`, `after` or an exact time of the run such as `1/3`. A static case has
only the first two. If a run has several events, the time chooses the event, from its
start until the next one begins. Paths and forwarding tables need `recovery`, and the
places where traffic is lost need `loads`. The path of a demand is known only over time.
If a run kept no `loads`, a moment after its convergence has `placement_loads`: the
`question` with the same failure and, if asked with `loads=True`, the `loads` of its
placement. `fullest` names the link direction with the highest utilization at that moment,
and `utilization` has its share or says why there is none. They come from the `fullest`
of the run or from the `loads` of all its links. Without both, a moment after
convergence has those of the placement, like `placement_loads`, as long as the demands
offer what they did when the failure began. If several links join its two nodes, its
`label` tells them apart. `time` of `failure()` has in `instants` every time at which a
recorded rate changes, also if the traffic of the whole network stays the same.

`failure_demands()` finds demands of a failure by words, also those that lose nothing.
Give the `leaf` of a row to `failure_moment()`, and `demands` has this demand as
`chosen`. `list_nodes=True` adds `node_list` with the nodes that match `query` and the
number of all nodes. If several demands of the question have the same ends, the `label`
of each tells it apart. It is `None` for the others. Without a simulation, `loss` of a
demand has `lost_path` and `lost_capacity`, and `reasons` their sums over all demands.
The record splits a loss for a whole demand only, so both amounts are `None` if several
of its parts lose traffic for both reasons.

#### Draws of the demand

If a question draws its demand, its cases are draws. `kind` of the list is then
`demand`, or `demand_and_failure` if some draws also have failures. `draw` of a row has
the `number`, which is `None` for the mean demand, and the `traffic` against the mean,
by the factors before the record rounds the demands. `demand_factors` in `failure()` has
the factor of each drawn demand, those furthest from the mean first.
`failures(query="draw 7")` finds one draw, and so does its title, such as "Draw 7: B –
D". A run over time joins only the placement case with the same draw. `standing` names
the maintenance of a case, or what a replayed table has out of service, because neither
has `causes`.

#### The network at its largest scale

A `max_scale` question has no failures in this list. `scales` of the question names the
largest scale of each `study` in which one fits, with the `name` of its failures and
maintenance. Without `case` and `run`, `failure()` opens its network without failures at
the largest scale that fits: `is_healthy` is true, and `scale` has the `factor`, the
`fit` and the `bottleneck`, whose corridors also name their wires and say where the
traffic goes `from` and `to`. For a drawing its `boundary` also has the `nodes` of all
places on the named side and all `wires` across. Pass `study` and `case` to open a
particular failure case. If the search has no finite result, `scale.factor` is
`None` and `scale.stop` has the `reason`, the short `state` and the `message` of the
recorded stop. The `facts` of the `bottleneck` are its names and values to show, each
with a `label`, a `value` and a `message` that explains the value or is `None`. For a selected failure,
`failure_moment()` gives its own loads and demands at `at="after"` or
`at="before"`. To see the network without failures at its own largest scale,
omit `case` and `run` and use `at="before"`. The record of a scale that does not
fit has only totals.

#### Records without answers and large networks

`record_status()` says in its `notice` why a record has less than you expect, without
reading the network. It is `None` for a completed run whose model has questions.
Otherwise it has the recorded `status`, and the `issues` and the `source` if the record
has them. `no_questions` marks a completed model without questions, and `empty` a record
without a model or answers. `failures()` has the same `notice`, and for an empty record
no `questions` and no `lists`. `time_screen(question=...)`, which reads the loss, the
events and the maintenance of a run over time, has a `question_notice` with the messages
if the question was refused or has no answer. Without `question` it does so for the
first question over time if none has an answer.

`record_map()` has the whole network in a compact form for drawing. Its rows of nodes,
wires, places and cables refer to the addresses in `names` by index. The row of a place
ends with its `attrs.name`, such as the full name of a city, or `None`. `node_names` and
`place_names` have a row for each node and place inside such a city: its address, the
city, and a text that names it by the city, such as `Atlanta, GA: pop[1]`. A node belongs
to the city of its `location` or of its parents, never to one that its address suggests.
The text is `None` if two cities share a name or if it would also fit something else. Use
the address then.

`record_links(query="DC1", offset=0)` pages through the links with their ends and
capacities, and counts the links that match and all of them.

A `query` of `record_links()`, `failure_demands()` or `failure_moment()` finds a node by its
address, by the address of its place, by the `attrs.name` of its city, also if two cities
share it, and by its text in `record_map()`.

### Read a case

`case()` returns the readings of a case and a [frame](#inspect-a-prepared-topology) with
`navigation`. The frame is full only if the readings, apart from the rows of loads, also
fit into 768 KiB. Without `focus`, a neighborhood is centered on the first node or
physical object that a cause names, or on the first wire that is `down` or `partial`. It
first takes the nodes that are down, the physical objects that a cause cuts and those
wires. If the delay of a wire in focus is deferred, ask for it with `case(...,
focus=wire, resolve_delay=True)`. Objects outside the frame can be found with
`objects()`.

Every reading has a `status`:

| Status | Meaning |
|---|---|
| `observed` | The reading has a value, which can be zero. |
| `not_requested` | The run was not asked for it. |
| `unavailable` | There is no value. |
| `inapplicable` | It does not apply to this question or case. |
| `refused` | The case failed. |

A `reason` explains the status if one is known.

The readings list at most 8 causes within 4096 bytes and 96 rows each of `down`, `drop`,
`circuits`, `violations`, `demand_readings`, `delay_within` and `pairs`. `drained` has
up to 96 for each kind of drain. `leaves` has up to 8 for each listed demand, without
those that have more than 64 ends. `navigation.omitted` counts the rest by section, and
`explorer.facts(question, offset, section="demand_readings")` reads them in pages with
`offset`, `total` and `items`. For the next page, add the number of returned items to
the offset.

For a proved range of delivery within a delay limit, `Case.delay_within`
gives two `Quantity` endpoints in `Delay.within` and two exact fractions in
`Delay.share`. Exact readings use a single value. A `max_delay` violation
has the corresponding range of late shares in `value`, in ascending order.
`StaticStudy.least_delay_share` takes the minimum over the healthy reference
and positive-weight cases with a measured share. Its bounds can come from
different cases. `worst_delay_case` and `worst_delay` identify the case and
group that prove the upper bound. [Ties](../metrics.md#delay-within-a-bound)
favor exact readings, then case and group order.

Some sections of `facts` take another argument:

- `segments` needs a physical object as `focus` and returns its whole route in order,
  with repeated segments;
- `carriers` needs a wire as `focus` and returns its carriers in order, with their
  configured numbers of circuits;
- `load_directions` takes a `scope`;
- `load_scopes` takes as `focus` the argument that you gave to `case()`, also if it was
  `None`, and not `navigation.focus`, so that it counts the same frame.

`loads.scopes.continuation` and `loads.continuation` in the readings already have these
arguments and the next offset.

If you work with the topology itself, keep `base = topology(model)` and use
`base.with_case(case)` for cases of the same model object. `base.wire_summary(wire_id)`
has the capacities and metrics in both directions, and `base.wires[wire_id]` also the
exact delay.

### The network by site

`sites(question, offset)` returns the whole network by site for one case. A site is the
physical place of its nodes, and a node without one stands with its holder. A row of
`lines` joins two positions in `sites` and names its links by their ends. `omitted`
counts the sites and lines beyond 1000 of each.

Each of `sites` has its `state` and the `delivery` of the demands to it. `cities` are
the points where sites stand. The `delivery` of a city also counts flows to several of
its sites at once, and its `several` is that part, which none of the sites counts. Every
flow is counted once: the cities, the sites outside a city and `losses.several`, the
flows to more than one of these at once, add up to `losses.delivery`.

`losses` is `None` without a delivery. `items` has up to 32 demands that lose traffic,
the greatest loss first, and `total` counts them all. `from` and `to` of an item are the
sites of its ends with their `ref`. Each item, and `losses` as a whole, has `lost_path`,
the traffic that found no path, and `lost_capacity`, the traffic that found a path
without room, with the `cause` in words. A replayed table has no causes. `scale` is the
most that one city, or a site outside a city, loses in any case of the run, so that
drawings of different cases can share a scale.

`with_map=True` adds `map`, which is the same for every case of the run. Its `layout` is
`plain` if no place states coordinates. Otherwise it is `map`, on a spherical Mercator
plane in projected km east and south of its center. The scale is true at the equator.
The `projection` includes the sphere's `radius_km` and the equator's vertical coordinate
`equator_y`. At vertical coordinate `y`, a local km spans `cosh((equator_y - y) /
radius_km)` projected km. Latitudes above 85° remain distinct. The poles themselves are
drawn at finite endpoints.

The map ends at the sides of the largest gap in longitudes between its places.
Each route follows great-circle arcs between its waypoints. A route going
through the seam has separate paths ending and resuming on opposite edges.
At a pole the two meridians of an arc are drawn separately. Land rings and
inner borders are clipped to the same map sheet.

- `routes` are the courses of the links. A part that several links share is one route,
  with their number in `links` and the sum of their `capacity` in the `unit` of the
  view. `source` says how its place is known: `stated` by coordinates, `estimated` from
  lengths in some place, `unplaced`, or `straight` if nothing says how the links run.
  The position of a route in this list is its number in `lines` and in the `routes` of a
  case.
- `points` counts the places by source: `stated`, `inherited` from the place around
  them, `estimated` from lengths, or `unplaced`. A site has the same `source`, and its
  `city` is a position in `cities`.
- `conflicts` lists the elements that are shorter than the distance between their ends,
  with `length_km` and `distance_km`. An element without a length has the one that
  follows from its `delay` and `delay_per_length`. `assumed_lengths` counts the elements
  whose length nothing states.

With the map, `breaks` of a case says where each failed thing stands, and `routes` which
routes lost capacity.

#### Places on the map

A place without coordinates is estimated from the elements that lead to it, by these
rules:

- A place stands with the outermost place around it that is an end of an element, or at
  the coordinates of a place around it.
- An element, what holds it and what it holds follow one course. It is that of the
  nearest chain (`segments`) around it, or else of the only chain inside. An element
  that holds several chains follows none of them. A chain unfolds through the chains in
  it.
- The length of a course is the one that the outermost element with a length states, or
  else the shortest one stated inside. Only if no element of the course states one,
  `delay` divided by `delay_per_length` counts, in the same order.
- A length says how far apart two points of a chain are. All lengths hold together, so
  what follows from their sums and differences is exact, in whatever order or nesting
  they are written. Lengths that miss agreement by no more than a billionth of the
  longest, as rounded numbers do, move to the nearest that agree. This is judged at once
  for all lengths that are tied to one another.
- A stated length comes before one from a delay, and a longer chain, like a holder,
  before what it leads through.
- Lengths that agree with each other but not with those before them change to agree, a
  longer one by more. Parts that fill a holder keep their proportions: 700 and 299.9 km
  in a holder of 1000 become 700.07 and 299.93. A part of several longer courses follows
  them all.
- Lengths of the same standing that contradict each other, as two for the same way do,
  are left out with all that are tied to them by common sums. So are lengths that leave
  one below zero, together with all of that standing that share elements with them or
  with a longer course around them. With 1000 km around separate chains of 600, 600 and
  50 km and a part of unknown length, all three are left out. An element without its own
  length has a share of the remainder, and its place is `estimated`.
- An element without a length between two places with coordinates is as long as the
  straight way. So is a chain, if this is longer than what is known in it.
- Elements that share a remainder get equal parts. If chains overlap and none of their
  lengths follows, sums alone do not say which point comes first. The lengths are then
  as near to the usual one as the sums allow and never below zero. The usual length is
  the mean of those known on the ways between places with coordinates, or else of the
  chains there. A length that is left out does not count.
- A point on a way between two known places stands at its share of the length along the
  great circle.
- Of several ways between the same two points the shortest counts. A fork then stands in
  the direction of the mean of the points around it, each weighted by 1/length.
- A point that no second known place lies behind moves nothing. It is `unplaced` and
  drawn where its branch leaves.
- A way between opposite points of the globe has no direction, so a point is `unplaced`
  if only two such points lead to it, or if the known places around it cancel out.

#### Inside a city or a site

`insets` show what is inside a place: its `parts`, which are the sites of a city or the
nodes of a site, and the `bundles` of links between them. Name the places in `opened` by
`ref`. That of a city is `{"kind": "city", "id": 3}`, with its position in `cities`.
Without `opened` you get up to four places with a failure inside, the greatest loss
first, and `insets_total` counts them all. With `demand`, the ends of that demand are
given in `demand` and marked in the parts, even if it lost nothing. The next
three blocks form one script using `arpanet.run.json` saved above.

```python
from netlab import read_run
from netlab.views import RunExplorer

explorer = RunExplorer(read_run("arpanet.run.json"))
question, offset = "loss-one-link", 1
view = explorer.sites(question, offset, demand="all-pairs", opened=[{"kind": "city", "id": 3}])
```

Without coordinates, sites and parts have a `row`: the number of links from the nearest
end of a demand, within their `network`. Networks that the demands of the question do
not use are left out and counted in `text`.

The lists of a site, a line and a route are short. `objects()` gives them in full, in
pages, with the state of each link and the `effects` on the direction from each of its
`ends`. `route` takes the number of a route on the map, so it needs a model with
coordinates:

```python
view = explorer.sites(question, offset, with_map=True)
over = explorer.objects(question, offset, route=0)
a, b = (view["sites"][end]["ref"] for end in view["lines"][0]["ends"])
between = explorer.objects(question, offset, sites=[a, b])
inside = explorer.objects(question, offset, sites=[a])  # its nodes and links
passing = explorer.objects(question, offset, through=a)
print(passing["through"])
# {'text': '9 links, 1 down', 'capacity': 450.0, 'unit': 'kb/s'}
```

`through` keeps the links that pass a node, a place or an element of a route. A link
passes a place if one of its nodes stands there or an element of its route ends there.
`capacity` is what these links can carry each way. If a link consists of circuits, only
the circuits that pass count.

A program with a map of its own can draw the same land under it.
`netlab.views.world_outline()` gives the lines of land and states as longitude, latitude
and the size of the detail that each point adds, so that a map can leave out what it is
too small to show.

For a run in time, `sites_at(question, study, run, instant)` returns the same view with
its map. The events up to that instant say what is down or drained, and the recorded
delivery what arrived. The losses are scaled by the largest loss within the run.
`objects_at` takes the same address and gives the objects with the state that they have
then:

```python
from fractions import Fraction

instant = Fraction(3, 2)
then = explorer.sites_at("one-link-in-time", 0, 1, instant)
down = explorer.objects_at("one-link-in-time", 0, 1, instant, down=True)
assert down["total"] == 1
```

### Restore a selection

`explorer.focus_context(selection)` checks a selection that was saved or sent, such as a
link to one demand in one case, against the open record. The selection has the `row`,
the `content_sha256`, the exact `case_question`, a `case` with `study`, `state`, `index`
and `offset`, and an `object` reference. It also has a `view` with `layer` (`logical` or
`physical`) and `projection` (`plan` or `isometric`). An optional `flow` names a
`demand` and can have its `expansion`, counted from 0. To restore an instant of a time
run, add both `time_question` and `time`, with `study_index`, `run_index` and an
`instant` such as `"11/10 s"` in the time unit of the record. This needs an exact
expansion.

`focus_context(selection, find_time=True)` looks for a time run that matches a case. It
needs only the first four fields, and a `flow` or an `instant` narrows the search. The
instant can then also be a decimal, such as `"1.1 s"`, and the answer has it as a
reduced fraction for later use. Both forms must fit into 128 characters, including the
space and the unit. If the default instant of a candidate is longer, the search answers
`unavailable` with the code `instant_budget`. To check one choice, give its
`time_question`, its two indices under `time_run`, and the instant and flow.

The `status` of the answer is one of these:

- `accepted` has the confirmed `selection`, for a demand its `flow_reading`, and for an
  instant a `comparison`;
- `candidates` has the complete list of choices;
- `rejected` names a field and gives the reason;
- `unavailable` gives the reason why the evidence, or the limits of the search, do not
  allow a comparison.

A comparison needs complete delivery data and the same conditions in the case and in the
time run: a fixed outage with the effect `down`, and one recorded expansion for each
demand. It has the exact `sample` with the bounds of the recorded interval, the
`regime`, which is the interval in which the conditions match, the rates, and the loss
with explicit bounds. The unit of the loss is the unit of rate times the unit of time of
the record. `loss.after` is the loss in the interval directly after the regime, if
nothing is failed there, and otherwise `null`. `recovery` says when full delivery
returned at the same offer and excused rate, within the regime or that next interval.
`timeline_view` reads the record without any of this.

### Read frames and pages without a publication

The functions `case_view`, `objects` and `facts` of the module read the outcome of a
`run` in the same process, with the position of a case. `case_view(...,
include_topology=True)` returns a frame and takes `focus`, `scope` and `resolve_delay`
as `RunExplorer.case` does. Without this option the readings have no frame and no limits
for a preview, and the loads cover every direction of the selected scope. `objects` and
`facts` take the same arguments as the methods. Called with a model, as `objects(model,
...)` and `facts(model, ...)`, they have no filters or sections of a case. Every call
builds the topology again, so use a `RunExplorer` to read a saved run many times.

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
for group in view["groups"]:
    print(group["label"], group["members"])
# spine {'total': 2, 'shown': 2, 'down': 1, 'causes': 1}
# leaf {'total': 100, 'shown': 16, 'down': 0, 'causes': 0}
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

Each spine has 100 wires to the leaves and two to its peer, which is more than a full
frame allows, so both frames are neighborhoods. The leaves form a group of 100 and the
spines one of 2, and the peer wires are ×2. Removing `spine[1]` takes down its 102
wires, of which 18 are in the frame. The readings of the case list 96 of the 103
elements that are down, the node and its wires, and the section `down` has all of them.

#### Find objects

`objects` pages through the whole model or case. Its rows have `ref`, `label`, `ends`,
`in_frame` and, in a case, the `state` of a wire. The filters `kind`, `query`, `focus`,
`group`, `ends`, `affected` and `down` can be combined, and `focus` keeps the objects
that are related to one object. `frame_focus` is not a filter. It is the `focus` of the
frame that `in_frame` refers to, and `None` stands for the frame that a view without
`focus` returns. Reading rows never changes a frame.

#### Effects of a case

A wire is `down` if both of its directions have the effect `down`, `partial` if one has
it and otherwise `up`. `directions[].effects` can have `down`, `drop`, `hard_drain` and
`soft_drain`. `circuit_loss` lists the `{carrier, circuits}` lost under the wire. A wire
that loses circuits but has no direction down stays `up`, so `objects(...,
affected=True)` finds it and `down=True` does not. `navigation.effects` has `total`,
`shown` and `outside` for wires that are down or partial, wires with lost circuits and
nodes that are down. Each wire counts once.

Each cause has its `failure`, `effect` and `element`, and a `ref` to the node, physical
object or wire. `ref` is null if there is none, for example for a domain. A cut of one
direction also has its `direction`. Use `ref` as a focus, or in `objects(...,
focus=ref)` to list what is related to it.

#### Loads of a case

For a successful placement case, check `case.has_loads` before reading its
loads. If the record omits them, `case_view` reports `not_requested` under
`loads`. For a failed placement case it reports `refused`. See [link loads in
a record](cli.md#link-loads-in-a-record) for the default selection and how to
get loads for a case outside it.

A reading of loads covers one forwarding scope, `{kind, address}`, with the kind
`domain` or `mesh`. If the case has one scope, it is selected. If it has several and you
give no `scope=`, `value` is null and there are no rows. `scopes` lists them with the
number of directions that carry traffic, in the frame or, without one, in the model.
`case_view` never adds up scopes. The Case screen does, because the link carries them
all.

The rows cover the directions of the wires in the frame. `direction` is `[link, sender,
receiver]`, and `wire` the ID of its wire. `capacity` is what the case leaves of the
`configured` capacity, as in `case.open_capacities`, and `utilization` divides the
`amount` by it, which `basis: "in_force"` says. A link of 41 Gb/s that loses one of two
circuits has 20 Gb/s left at a quantum of 1 Gb/s, so 20 Gb/s fill it. If no capacity is
left, the utilization is `unavailable` with the reason `zero_capacity`. `coverage`
counts the directions that are shown, received and missing. If the rows do not fit,
`continuation` names the next page. `facts(..., section="load_directions", scope=scope)`
has every direction of the model, in its order.

A load is the total on a direction and not the route of a demand. The rows of demands in
a placement also have `lost_capacity` and `lost_path`, which are `inapplicable` for a
replay.

#### Size limits

A response with a frame has at most 3 MiB plus 768 KiB, of which the readings of the
case take at most 768 KiB. A page of objects has at most 768 KiB, and a page of `facts`
at most 4 MiB minus 1024 bytes. `limit` of a page is 1 to 64 rows. If the rows do not
fit, the page has fewer, and the next offset continues it. A frame, its readings or a
single row that does not fit raises `ValueError`.

### Time runs and comparisons

`timeline_view(outcome, study_index, run_index)` reads one [time run](time_runs.md), as
`netlab --json inspect --timeline` prints it. `covered` has the bounds of the observed
period. `delivery.gaps` lists covered time without a row of delivery, which does not
mean that nothing was delivered. `stable_from` is the start of the final stable
interval. `convergence` is the longest time from an event until the last change of a
route that it caused, with `bound` if it is only a lower bound, and `convergence_reason`
says why it is unknown or a bound. A return to full delivery does not show that
forwarding is stable. A view larger than 3 MiB plus 768 KiB raises `ValueError`. The
record still has all of the data.

`loads` says whether the run has [link
loads](time_runs.md#read-the-traffic-on-a-link-over-time). If it does, `value` has the
scope, the units and the number of directions, periods and loop intervals. `loss` lists
the five [greatest losses](time_runs.md#see-where-traffic-was-lost), and its `rest` sums
up the others. If the loads were too large, `limit` has the limit that they exceeded.
`list_directions=True` lists every loss and adds `directions`, every direction that has
a series. With `direction` as `(link, from, to)` you get `series` with every period of
that direction, its `loss` over time and the loop intervals of the scope, or the status
that says why there is none. The other direction of the link takes a second call. The
`utilization` of a period has `basis: "in_force"`, as for a placement. Inside a loop
interval, which can cover a part of a period, the traffic and its utilization are lower
bounds for a real network, while the capacity is exact.

`comparison_view(compare(plan, records), plan=plan)` gives what `netlab --json compare`
prints. For each pair and each metric that is a single number it has both readings,
`delta` as variant minus baseline in the unit of the metric, and `usable`, with a
`reason` code and a `message` if there is no difference. The reason is `unit_mismatch`
for different units and `horizon_mismatch` for time metrics with different horizons.
Each claim has its numbers of `planned` and `usable` pairs. If a record does not match
the plan, the whole comparison is refused.

## Compare two result directories

After the [two capacity runs](cli.md#compare-two-runs-after-an-edit), save this script
beside `results/`:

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

`diff(before, after, *, processes=1, cancel=None)` returns the report that `netlab diff
--json` has in `data`. It starts worker processes, so keep the main guard. Each of them
reads a private temporary copy of one record at a time. To cancel, set the
`threading.Event` that you passed, which raises `concurrent.futures.CancelledError`.

`added` and `removed` at the top list the sources without a partner. Each entry of
`groups` has the two sources, the `changes` that all pairs share, the rows without a
partner and the `pairs`, with the edits, the equipment, the warnings and the answers of
each. `coverage` counts for each metric the pairs that have a difference.

An answer has the status of both sides, `metrics` and, where available, readings by
case. A reading has `before`, `after`, `delta` and `reason`, and exact values are
fractions as text with a unit. A value with `"bound": "at_least"` is only a lower bound,
because a run stopped early, a case has no answer or a run did not record its routing
changes. The reading then has `incomplete` with the reason for `before`, for `after` or
for both, also if that side has no value. Check `delta` before you use it: it is null if
[the two values cannot be subtracted](cli.md#when-there-is-no-difference), and a missing
answer never counts as zero. `compared_cases` counts the cases in which at least one
result has a difference, 0 included, as `known` of `total`. The weight of a case is not a
result.

A `placement` has the largest reading over its failures as `largest.lost_share`,
`largest.excused`, `largest.path_stretch` and `largest.utilization`, the share of its
capacity that the fullest link has in use. A `loss_over_time` question has `largest.during.lost_share`,
the greatest loss at any moment while routes change, and `largest.end.lost_share`, that
at the end of the runs whose routes came to rest. `largest.convergence` is the longest
time from an event until the last change of a route that it caused, and a run in which no
route changed has none. With several events in a run it can need `recovery` in the record.
Its `cases` are the runs with one failure from start to end. They are matched by what
fails, or by the number of the draw if the demand is drawn. A run is left out if another
one of the question fails the same.

Two files that you name are compared whatever they are called. If you have both runs
open, `netlab.views.compared_failures(before, after)` puts the same readings at the
failures that `RunExplorer(before).failures()` lists, by the number of each `case`. The
largest readings are then those of the listed failures on each side, and a draw stands
beside the other only if the same elements fail in both. This example uses the
records from the [shared duct example](../README.md#run-and-build-models-from-the-command-line).

```python
from netlab import read_run
from netlab.views import compared_failures

before, after = (read_run(f"records/{name}.run.json") for name in ("shared", "rerouted"))
for listed in compared_failures(before, after)["lists"]:
    print(listed["question"], listed["metrics"]["after"])
    for row in listed["rows"]:
        print(row["case"], row.get("after"))
```

- `mean.lost` of a placement weights the absolute loss of each case. For sampled cases
  `before_count` and `after_count` have the counts, and `metrics["weight"]` compares the
  shares of all draws. For exact cases the weight is a probability.
- `lost_by_demand` of a placement has the loss of each demand, weighted over the cases,
  or that of the healthy network without a failure study. Each case has its own.
- If a failure law was only renamed, the answer has the old name in `study` and the new
  one in `after_study`.
- For a time study, `before` and `after` have the `outages` and the `random_failures`
  with the two duration distributions of each member. Look in `warnings` for changed
  durations even if the losses have a difference.

The report describes the files that you gave. To verify where they come from, use a
[study plan](study_plan.md) with a digest that you kept separately.

## Read Study, Tables and Case

The functions behind the Study, Tables and Case screens are in `netlab.views`. They take
the same requests and give the same answers as [`netlab
screens`](cli.md#export-the-study-tables-and-cases). Create a record with `netlab run
docs/examples/study/capacity.yaml --output-dir build/cli/capacity` and read it:

```python
from netlab import read_run
from netlab.views import ScreenStudy, check_screen_request, study_view

run = read_run("build/cli/capacity/capacity-1.run.json")
study = ScreenStudy.from_runs([run])
request = check_screen_request("study", {"selection": {"question": "placed"}})
answer = study_view(study, **request)
```

A reading with no value has a short display `state` and a `message` explaining
it. `netlab.views.ScreenReason` describes those fields and the `reason` code.
A reading that uses only part of the selection can have `recording.omissions`,
with a `count`, `state` and `message` for each `reason` that a reading is missing.
Show the state beside the value or in its place and use the message as its explanation.
The view of a `ReadingGap` gives the same `state` and `message`. Its `kind` is the
stable code and its `reason` is the detail from the record, when present.
Timed maxima in `timed_overview` also list their omissions by cause, and stopped
cases give their explanation separately from their measured interval.
The `draw_losses.sample` object gives the common draw count and the confidence
level as `draws` and `confidence`. Either can be `None`.
In `draw_losses`, `explanations` describe why offered demand is unknown, and
`findings` report uncertain demand and comparisons of draws with the baseline.

`bottleneck` in the answer joins the rows that the same boundary holds at their [maximum
scale](cli.md#what-holds-the-maximum-scale). Each of its `boundaries` has the rows with
their own scale, limit and corridors.

`extra_capacity` compares two variants by [what the extra capacity
buys](studies.md#what-extra-capacity-buys). These are the baseline and the first other
variant, or the `before` and `after` of `pair` in the request. It is `None` if no row
has a price of equipment, a limit or a mean delivery at the planned demand.

`healthy_load` of a variant is the traffic that its rows offer and deliver with nothing
failed, even if that case has no weight. `BAC` and `BW@90` of two variants can be
compared only at the same offered load, so `load_comparison` compares the loads of the
rows pair by pair. Its `status` is `different`, `same_total`, or `unknown` if a reading
is missing. An equal total does not show that the demands are equal. The answer, each
variant beside the baseline and each claim about `bac` have their own `load_comparison`,
and the text of such a claim says `At different offered loads` with the loads of the
first pair that differs.

`variants_view(study)` sets the variants side by side with the numbers of
[`compare`](studies.md#claims). Each of its `metrics` has the median of every variant
over the points that all of them measured, the effect on the baseline, and each point
with its value or the `reason` why it is left out. An effect has an interval only if the
study declared it before the run. Each number that the runs of a variant give together
has `runs` with the number of runs `used` for it and of those `planned`, so a study that
is still computed can say what its numbers stand on. `availability` is the share of the
healthy delivery that is left in at least a given share of the cases, as steps `[cases,
low, median, high]` over the rows of a variant. The last step ends at the highest level
of the report below 1, or at 0.999 if that is higher. A long curve is thinned to about `steps`
steps. Its values are then within `error` of the exact ones, a greater jump keeps its
place, and the values at the levels of the report are exact. `sources` divides the lost
traffic among the failed elements as
[`losses`](#divide-the-loss-among-failures-and-traffic) does, over all rows of a
variant. `extra_capacity` says what the capacity of one variant adds to another and at
what cost. `pair` names the two as `before` and `after`. Without `before` it is the
baseline. `other` sets [a second study](#set-a-second-study-beside-the-first) beside it.

The losses, `availability` and `sources` are of one question. `questions` lists those
that the study can show, and `question` with its `failures` chooses one of them. Without
them it is the placement of the plan, or the first of the list if the study names no
metrics. The metrics, the offered loads and the added capacity stay those of the plan.
`seeds` lists the seeds of the plan, each with a `key`, and `seed_keys` keeps the rows
with these seeds in every part of the answer, also in `other`, which has `seeds` of its
own.

`table_view` answers a table request and `case_screen_view` a case request, and an
answer of Study has ready requests for both. The two functions take a `load` function
that opens a run by the digest of its record. `ScreenConflict` means that the snapshot
or a record in the request has changed.

### Set a second study beside the first

To see what a change of the model gives, run the study on both versions and pass the
second one as `other`. Here the second version has a spare link of 2 Gb/s:

```bash
mkdir -p build/cli
sed 's/links: {/links: {spare: {ends: [A, B], capacity: 2}, /' \
  docs/examples/study/capacity.yaml > build/cli/spare.yaml
netlab run docs/examples/study/capacity.yaml --output-dir build/cli/before
netlab run build/cli/spare.yaml --output-dir build/cli/after
```

```python
from netlab import read_run, read_study
from netlab.views import ScreenStudy, variants_view


def opened(path):
    study = read_study(path)
    return ScreenStudy.from_runs(
        [read_run(row.path) for row in study.rows if row.status == "ready"],
        expected=[row.row for row in study.rows],
        report=study.plan.report,
    )


before = opened("build/cli/before/capacity.plan.json")
after = opened("build/cli/after/spare.plan.json")
for metric in variants_view(before, other=after)["other"]["metrics"]:
    for one in metric["variants"]:
        change = one.get("difference", {}).get("text", one.get("reason", ""))
        print(one["variant"]["value"], one["text"], change)
```

```text
8 10 ×0.8
10 12 ×0.8333
16 12 ×1
```

With the spare link the variant of 8 Gb/s delivers 10 Gb/s. The difference is that of
the first study from the second, so 8 of 10 Gb/s is `×0.8`.

With a common axis, each variant uses the reference with the same typed value. A
single reference variant can stand beside several variants. Set `other_variant` to
choose it explicitly, as the JSON pair of its type and value: `["str","wide"]`,
`["int","50"]` or `["float",0.5]`. When the axes differ and the reference plan names a baseline,
that baseline is the initial reference.

A variant has several rows if the study also varies something beside the compared axis.
Each entry of `variants[].rows` and of the `rows` in `descriptive.descriptions` then has a
`point`, the other coordinates in which the rows of the answer differ, with the seed, such as
`load high · seed 2`. Without such a difference there is no `point`.

Each number estimates its own network, failure law and samples. When the metrics
agree, `beside` is true and the second estimate can be shown below the first.
`difference` compares the two medians in the order shown, without a paired confidence
interval. Amounts and durations must use the same units and horizons. Bandwidth
levels and limits must agree, and a share of sampled draws and a probability over
exact cases can have different meanings. With different offered traffic, loss
estimates keep their own values and `difference` is absent. `offered` and
`roundings` describe the offered totals and rounding by row.

The other question is picked by effective definition across corresponding rows of
the selected slice, then by a unique match of name and type, then by a unique match
of type. With different coordinates, matching definitions must be invariant within
each slice. Pass `other_scope` with
`question` and `study` to choose it explicitly. `scopes` lists the choices and
`matching_scopes` lists those with a matching definition. `availability` and
`timed_series` give independent reference curves that can share the scale of the
first study. `own_variants` of such a curve names the variants of the first study that it
stands beside. `separate_availability` gives the curves without a counterpart.
The `paired` descriptive readings still require the same case identities and
compatible coverage.

A plan without declared metrics can supply comparable placement readings from its
checked answers. For a requested bandwidth level, the SDK reads the reference curve
at that same level. Each study's other available descriptive values remain in
`descriptive` or `descriptions`.

Pass `network_changes` to detail network changes by row. It receives two
`model_digest` values and returns a dictionary with the `total` number of changes,
one with a reason under `unavailable`, or `None` if the comparison is pending.
Without it, the SDK can report which resolved models differ. That digest does not
identify which network fields changed.

### The readings of a question

`netlab.answer_readings(outcome)` reads the main quantities of an answer. It needs no
metrics and solves nothing. For the first row of the study above it gives what the
network delivers and loses:

```python
from netlab import answer_readings, read_run

run = read_run("build/cli/before/capacity-1.run.json")
for reading in answer_readings(run["placed"]):
    values = {name: one["exact"] for name, one in reading["values"].items()}
    print(reading["basis"], values)
```

```text
healthy {'offered': '12/1', 'delivered': '8/1', 'lost': '4/1'}
```

Each entry names the failure `study` and its maintenance `state`, and `basis` says what
was read. The `healthy` network and the `worst` case describe delivery or loss.
For a question over time the `first_incomplete` run stands for the worst run if one
stopped early. A `most_excused` entry names the case or run with the greatest
positive excused amount among those with positive weight, using the first in a
tie. `case` is the index of that case or run.
`values` depends on the type of the question:

| Question | `values` |
|---|---|
| `placement`, `replay` | `offered`, `delivered` and `lost` traffic. The `most_excused` entry has the `excused` rate. |
| `max_flow` | `flow`, without a `case` |
| `max_scale` | `scale`, with a `note` that says how the search ended. The `most_excused` entry has the `excused` rate at a scale of 1. |
| `loss_over_time` | `lost_volume`, `worst_loss`, `time_with_loss`, `convergence`, the time from an event until routes stop changing, and `stable_from`, the moment from which they rest, with the `covered` interval, the `horizon` and the `convergence_reason` beside them. The `most_excused` entry has `excused_volume` over its measured time. |

An excused maximum has `bound: "at_least"` if some positive-weight case or run
could have excused more because its reading was missing or incomplete.

Each value has its `unit` and is `None` if the record does not have it. `complete` is
false if some case has no answer, if the run did not cover its window, or if the search
did not establish the largest scale. A question without an answer gives an empty list.

### Build a server on these functions

If one process reads the records and another answers requests, `screen_summary(run)`
gives JSON data for `ScreenStudy.from_summaries`, with the `notice` of
`RunExplorer.record_status()`. Its format can change with the version of NetLab.
`screen_report` selects the settings of the screens and can add the title of a plan and
the coordinates of the rows. `screen_snapshot` identifies a study by the names of the
expected rows, the records that are ready, in the order of the plan, and these settings.

`failure_population_view(run, summary)` can be cached and passed to `study_view` through
its `populations` callback, by the digest of the record. If one process keeps a record
open, send it the options that `prepare_case_screen` returns and answer each request
with the same `RunExplorer.case_screen`.

`prepare_study_input` takes a job that names a source file, the digests of the files
that it may read, and the recipe steps. It returns the jobs of the file and a dictionary
for display, for a preview of a draft or for a program that controls a batch. In the
dictionary, `report` has the settings of the report, and `rows` the `name`, the
`coordinates` and the `label` of each job. The coordinates keep their types, such as the
number 8 in `{"cap": 8}`, and `label` is the text to show, `cap=8`. For a plain model
the jobs and `rows` are `None`.

## Read one study file

[`read_study_file`](study_file.md#read-a-study-file-in-python) reads a model with a
`recipe` or a `study` section. Its `jobs` are ordinary jobs, which you pass to
`run_jobs` with `steps=study.steps`. If the file [declares a
study](study_file.md#read-the-results), `batch.study` has the plan. The file and the
inputs of its steps must not change until the rows are saved.

After a change of the file, `study_changes(recorded, current)` says how its declarations
of the study differ from those with which a row was run: the number of rows, the axes
and their order, the default variables, and settings such as `baseline` and `outputs`.
It is `None` if nothing differs. The record has only fingerprints of the axes and
variables, so the answer names those that changed without their old values.

The network and the demands are compared separately, by the models that NetLab builds
for the same coordinates. After the [two capacity runs](cli.md#compare-two-runs-after-an-edit),
run this script beside `capacity.yaml`. The study settings are unchanged, so the
first line prints `None`. The second shows that the rate of demand `d` rose
from 12 to 16.

```python
from pathlib import Path

from netlab import read_run, study_changes
from netlab.study_file import read_study_file
from netlab_model import changes

recorded = read_run("results/capacity-1/capacity-1.run.json")
current = read_study_file(Path("capacity.yaml"), output_dir=Path("records"))
print(study_changes(recorded, current))
matching = next(job for job in current.jobs if job.coordinates == recorded.coordinates)
print(changes(recorded.model, current.preview(matching)))
```

In place of the run you can pass the data of `RunExplorer.recorded_study()`, in place of
the file one of its jobs, and `None` for a side that declares no study.

## Compose recipe steps

A recipe can use steps of your own beside those of NetLab. A step is a TopoGen `Step`
around a function that workers can import, so use only code that you trust. If you pass
`steps` to `run_jobs`, the mapping is the complete set of steps, so start from
`builtin_steps()` to keep the built-in ones. `netlab.census_available()` checks
whether the running Python can find the modules for `geography_from_census`.
Install them with `pip install 'netlab[geography]'` in that environment.

Write a step as a function of its inputs: the model, the parameters in the recipe and the
files that the step declares. NetLab does not promise how often it calls a step that
several rows share, nor in which process or order. A step that draws random numbers
should take the seed as a parameter. A step that keeps something outside the model, such
as a cache or a log, must expect calls from several processes at once and must return
the same model whether or not an earlier call has left something there. NetLab stops if
rows get different models from the step that a study names in
[`shared_through`](study_file.md#what-two-rows-of-a-recipe-share). Without it the rows
silently differ.

This example first adds the geography of a metro and then raises the capacity of link
`ab` from 11 to 20 Gb/s. Create `build/cli/recipes/metro.yaml` as in the [recipe example
of the command line](cli.md#build-and-run-generated-models), save the script and run it
from the root of the checkout. The healthy demand of 10 Gb/s still arrives in full.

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
