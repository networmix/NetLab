# How NetLab runs model questions

`netlab.run` takes a validated NetLab-Model model.
NetLab-Model orders the selected questions and resolves each request.
NetGraph answers static questions and NetLab-Sim answers
[time questions](../docs/time_runs.md). NetLab-Model attaches each result
before later questions can use it. A refusal keeps its location when
available. An unavailable input is recorded by name. Either can coexist
with successful answers in the same run.

An in-process run writes no files and starts no subprocesses. NetLab keeps
the requested output flags, model, input tables, worker budget, ordered
outcomes and wall times in memory. Use `run` for engine diagnostics
such as `forwarding` that cannot be published in a job record.
See the [Python guide](../docs/python.md#run-a-netlab-model-model-in-python).

## Worker processes

`netlab.tasks.TaskQueue` runs Python callables in a bounded pool of spawned
processes. Each dispatcher thread talks to one worker through a private pipe.
It assigns one task at a time and starts the timeout when the worker
acknowledges receipt. If a worker dies, even during receipt, only that task
fails with Pebble's `ProcessExpired`. The next call starts a fresh worker.
See [job events and cancellation](../docs/python.md#follow-and-cancel-a-batch).

## Model jobs

`netlab.jobs.run_jobs` accepts uniquely named rows with separate publication
paths. It checks outputs against the inputs and other outputs using the
destination filesystem's rules, even for files that do not yet exist. A
destination cannot occupy a directory another destination needs. An
existing output must be a regular file. Restricted reads use anchored
file descriptors and check the selected revision when reading.
`input_max_bytes` bounds source reads when a caller supplies a limit.
For an already selected publication directory, `run_jobs` and `write_plan`
accept `output_parent=(device, inode)`. The workspace passes this identity
and `overwrite=False` for its fresh output directories.

For a given row, supply the model and libraries either as paths or as
document mappings. Use `results=` for recorded-table documents or paths.
NetLab normalizes document inputs before submission. The worker loads the
model and requests publication evidence from NetGraph. NetLab-Model uses
this evidence to write the answers document. NetLab records a refusal
when a question cannot publish a requested reading. For example, `loads`
on a scale search reports `unpublishable-output` at `<outputs>`. Installed
forwarding replay reports `engine-refused` when asked for `cost_distribution`.

Choose the pool size with `processes=`. The default engine thread budget
divides available CPUs among the pool slots, with at least one thread
per slot. The row's `workers` setting overrides it. `ngraph.Outputs` selects
readings such as `cost_distribution`, `min_cut` or `loads`. Use the
in-process API for `calls`, `cost`, `forwarding` or `delay_distribution`.
A maximum-scale question's grid and a drawn study's seed come from the
row's effective model.

The parent receives plain data. A `completed` row has one outcome per
selected question and prerequisite, including refusals and missing
inputs alongside any answers.
A model or selection refusal has row status `refused`, with its rule,
message and authored place when supplied. An unreadable input, invalid
input path or value that cannot be sent to a worker refuses just its own row. Process-input
field paths use text so they can be stored even when a key is invalid.
An early refusal retains the row coordinates and other settings. A rejected
setting in `rejected_settings` carries the requested value and a null
applied value. A rejected coordinate keeps its location and submitted key and
value in its issue. Rejected mappings use key/value entries so that a numeric
key and its text spelling stay distinct.
A timed-out job has no observations and retains its configured limit.
NetLab discards results that arrive after the deadline.

Live and published cases expose the same physical quantities. In stored
static evidence, fields such as `offered_units` and `delivered_units`
count quanta. NetLab applies `q` once when exposing their physical rates.
Loads that already have physical units keep their values. Placement
demands and directional links are identified by model address. Exact
case chances use integers or rational strings. A static case includes the
ordered maintenance operations in `state`.
`drained.hard` and `drained.soft` use the same target groups as case
effects. `down` and `drop` each contain `nodes`, `links` and `edges`,
identified by model address. `circuits` records partial circuit losses.
Each cause has `failure`, `effect` and a typed `element`, for example
`{"failure": "cut-bd", "effect": "down", "element": {"link": "bd"}}`.
Drawn studies retain their `seed` and `iterations`. Their cases carry
occurrence counts and, for cases drawn at least once, a `trace` with the first
`draw`, `mode` and `causes`. Replay cases retain their selected table name.

The row worker validates and seals the result. The parent writes it to a
temporary file in the destination directory. It closes the file
before the atomic commit. The [publication option](../docs/python.md#choose-how-to-publish)
selects replacement or creation at an unused name. A plan write treats
the already committed run files as protected inputs. On a failed commit
the writer cleans up its own temporary file. A valid refusal or timeout
can itself be committed as the row's outcome.
The operation propagates Ctrl-C after stopping its
pool, preserving published records and leaving unfinished rows unpublished.
There is no automatic retry or reuse of earlier results.

A recipe builds from a self-contained model in a separate task. Declared
recipe files join the inputs checked before execution. The solve receives
the written document of the final model. Unchanged fields retain authored
places, and a refused step retains its own locations. Before starting
the solve the parent fixes the effective model's digests, the ordered trace and
actual input facts for a declared study. Publication adds receipts. The
run record retains the prepared model on an ordinary solve failure. If a
worker dies during solve or sealing, the parent drops the unverified model
and publishes a failed row. See the [recipe example](../docs/python.md#compose-recipe-steps)
and [study plan](../docs/study_plan.md).

## Run records

The embedded model document and recipe trace model digests use compact JSON.

The published run document has a row name and optional
`ModelJob.coordinates`, such as design and generation seed. It stores the
effective model as written by NetLab-Model, the SHA-256 of that text and the
model's network view digest. Authored input paths carry digests of the bytes
the module parsed. Generated rows retain ordered file reads and TopoGen's
step parameters, input and output digests and the time spent in each step
function. A step file is tied to its step index and parameter. Workers identify
the installed distributions by package name, version and the SHA-256 of their
wheel `RECORD`, including the compiled core. A job can publish with
unverified installed code. The run then carries the reason and no reuse
key.
The [installation identity check](../docs/run_record_identity.md) explains
when the worker captures that identity and what a change before publication
means for reuse.

Each recorded forwarding table has a digest of its forwarding rows and
source offers. The record also keeps its producer and capture case when
supplied. The record carries the external source count, including empty
sources, and the zero-based slot of each external file and table. Tables
in the model have no external slot. A table captured by a timed result
retains each recorded instant with its time unit and run context. A replay
uses the captured table in its own case. Each answered question keeps
`failure_seeds`, one per study in the answer's order: the drawn study's seed,
or `null` for a study that draws nothing. The record check requires them to
be the answer's study seeds, each a whole number or `null`.

Attach a built failure law with `ModelJob.failure_laws`, keyed by the
policy name used in the model. The law carries the digest of the sourced
rate table and the exact mode weights on the row's shared scale. The worker
reads the pool sizes and take counts from the sampler's resolved inputs.
It refuses a law whose produced policy does not match the model.
Use `ModelJob.metrics` to name the metric versions a report requests.
For each answered question, `observation.document` is the
`netlab-answers/2` document that NetLab-Model projects for that one answer.
A time answer that holds link loads is `netlab-answers/4`. Records with
`netlab-answers/3` documents from earlier NetLab-Model releases still open.
Each includes the model view digest and the versions of NetLab-Model and
the engines that answered. A bounded placement includes the verdict and
violations. A maximum-scale case includes its scale, search bound, stop
reason and ordered probe history. A case where every multiple fits has
stop reason `unbounded`.

The decoder validates every answer with `build_answers` and compares its
digest with `expected.answer_sha256`. It checks question names, types,
solvers, model view, units and dependency order against the effective
model and selection. A placement must also agree with its resolved scale,
the scale of its forwarding producer when applicable, and its own scale
answer's quantum when inherited. A missing prerequisite must be one the
model requests and the run lacks.

The whole-row checksum covers the model, settings, inputs and all outcomes,
including on rows ineligible for reuse. It detects a swapped answer even
when the answer's own digest is intact. This is an integrity check.
It does not authenticate the producer or replay the solve.

With `ModelJob.price_equipment=True`, the worker also prices the installed
equipment in its loaded model. The exact CAPEX and operating power are
rational strings in `provenance.equipment_totals.capex` and
`provenance.equipment_totals.power`. The latter is in watts. A pricing
refusal refuses the row. When pricing is not requested, the record has no
pricing fields, and `equipment_totals` prices the recorded model when read.

A row submitted with `ModelJob.max_rows` keeps it in `settings.max_rows`.
Opening a record builds its effective model under that limit, or under
NetLab-Model's default when the record has none. A plan row keeps the
limit in the same way. An earlier client cannot open a record that has
this field. The limit takes part in the reuse key, as the other settings do.

With `Outputs(reference_cost=True)`, each computed placement keeps
NetGraph's `reference_cost` in `observation.reference_cost`: per placement
row, in row order, the least cost of a path the healthy network can forward
from its sources to its destinations, or `null` if none reaches. The
reference honours transit restrictions and exclusions. It ignores failures
and drains. The record stores one list for the question, shared across cases,
and its digest in `expected.reference_cost_sha256`.

The row worker checks every outcome against a model built from the embedded document and seals the record. The publishing process checks the seal, sources, installed packages and row identity before replacing the output. `read_run` fully verifies each external record. It accepts valid refusals, named missing inputs
and partial time windows. Malformed JSON or evidence raises `ValueError`
with the file, question and field where available. Opening uses the
embedded effective model and requires neither the original files nor a
solver frontend. CLI and metric readers consume the checked run.
`Outcome.evidence` returns a detached copy of one published observation,
including the checked Model answer and its optional diagnostics.

Job, build, step and question durations and timeouts use wall-clock seconds,
independent of the model's time unit. The record check first
requires the record's current form: the `netlab-run/5` or `netlab-run/6`
schema and a run status, then `duration` on the row, its build and each
question, and `settings.timeout` on the row and `timeout` on its build. Each
is a number of seconds or `null`. NetLab records `duration` for the steps it runs. The
decoder checks each supplied step duration for a finite nonnegative number
of seconds or `null`. The whole-record checksum covers step durations.
Plan matching and reuse identity exclude them.

Every record carries `content_sha256` over the rest of the record,
including the stored `reuse_key`, even when that key is null.
The decoder verifies any advertised reuse key against the row name,
coordinates, settings, ordered inputs and package identities, build steps,
failure laws, metric versions, question names and study seeds. Timed runs
also include capture metadata and the time metrics version. Elapsed
durations and the answer documents themselves are outside the reuse key.
Empty, unanswered or unfinished runs and unverified installations give
no key. Checked derived views can use `Run.reuse_key` together with the
content digest and view options. Jobs always execute when submitted.

### Link loads in a record

Sealing a record chooses its schema. A record with a load series in any
answer is `netlab-run/6` and keeps the selection in
`settings.time_outputs.loads`. Every other record is `netlab-run/5`, and
a row that asked for loads and captured no series keeps the selection in `provenance.loads.selection`. Reading requires the current schema.

`provenance.loads.questions` holds NetLab-Sim's size-limit diagnostic for
each question that exceeded the limit, tied to its answer by
`answer_sha256`. NetLab-Model binds the selection again when a record is
published and when it is opened, and each study's directions must equal the
result.

`timeline_view` counts the directions and lists them only on request, so a
long list cannot push the default view past its size limit. On a national
backbone model the list has 6,766 directions and takes about 1.1 MB, more
than a quarter of the limit. The default view has the five greatest losses,
and the same request lists the others.

### Repeat a recorded run

Repeat the calculation from the effective model and the experiment's
separately saved job inputs and settings. For matching execution, retain
the package versions and the original paths and bytes of any file inputs.
The record can check those identities. A new execution has its own wall
times and may have a different reuse key.

After running the [job example](../docs/python.md#run-model-jobs-in-python), save
this as a Python script and run it from the same directory. It uses the
checked effective model and the known settings of the `kept` job. This job
has no external input tables. The example prints `5 Gb/s`.

```python
from pathlib import Path

from netlab_model import model_document

from netlab import ModelJob, read_run, run_jobs

if __name__ == "__main__":
    saved = read_run(Path("build/kept.run.json"))
    assert saved.status == "completed" and saved.model is not None
    job = ModelJob(
        "kept",
        model_document(saved.model),
        Path("build/kept.repeated.run.json"),
        names="/stale",
        workers=1,
        timeout=10,
    )
    repeated = run_jobs([job])["kept"]
    delivery = repeated["stale"].cases[1].delivered["d"]
    assert delivery == saved["stale"].cases[1].delivered["d"]
    print(f"{delivery.amount} {delivery.unit}")
```

For other jobs retain the original sources of external forwarding tables in
order. Use the same typed output selections, time capture offsets and
pricing options. The effective model includes the draw seeds.

## Read published observations

The CLI and local workspace consume `Run`, `Case`, `Topology`, study
results and their shared projections in `netlab.views`. `summary_view` is
the one source of the short answer for every client. A static topology
overlay joins the effective model to the case that originated in it.
The workspace checks a newly published run from one bounded snapshot
before attaching its summary or row ID. It matches the checked row and
content digest to the producer's event and retains the digest of those
file bytes for later revision checks.
Shared projections keep exact quantities with their units and a finite
approximation when available. They preserve typed coordinates, including
integer and seed decimals carried as text, and rational capture offsets.
See the [study guide](../docs/studies.md) and [metric reference](../metrics.md)
for the library's reading and pairing rules.

The [DC–BB study](../experiments/dc_bb_interconnect/README.md)
reads the checked placement cases and draws the physical topology from
the effective model in the run.

| Area | Source |
| --- | --- |
| In-process model questions | [simulation.py](../netlab/simulation.py) |
| Spawned model jobs and generation | [jobs.py](../netlab/jobs.py), [pipeline.py](../netlab/pipeline.py) |
| Run records and observation checks | [run_record.py](../netlab/run_record.py) |
| Study persistence and public projections | [plan.py](../netlab/plan.py), [topology.py](../netlab/topology.py), [views.py](../netlab/views.py) |
| Model studies and metric readings | [study.py](../netlab/study.py), [metrics/](../netlab/metrics/) |
| Failure laws from model declarations | [failure_law.py](../netlab/failure_law.py) |
