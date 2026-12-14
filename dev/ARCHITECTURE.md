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
processes using [Pebble](https://pebble.readthedocs.io/en/stable/). A task's
timeout starts when the task begins executing. The pool replaces a worker
that times out or crashes. Other tasks can continue, without automatic
retries. `run` executes in the caller's process.

## Model jobs

`netlab.jobs.run_jobs` accepts uniquely named rows with separate publication
paths. It checks outputs against the inputs and other outputs using the
destination filesystem's rules, even for files that do not yet exist. A
destination cannot occupy a directory another destination needs. Parent
directories can be reached through symlinks. An existing output must be
a regular file and cannot itself be a symlink.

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

The parent validates and seals the worker's result before writing the row
to a temporary file in the destination directory. It then replaces the
destination atomically and returns the checked `Run`. Malformed worker
data or a write error propagates and preserves any prior record. A valid
refusal or timeout is published as the row's outcome.
The operation propagates Ctrl-C after stopping its
pool, preserving published records and leaving unfinished rows unpublished.
There is no automatic retry or reuse of earlier results.

`ModelJob.recipe` takes a TopoGen step sequence or the `Path` of a recipe
file. A file has a nonempty `recipe` list and an optional `model` start.
Its paths are relative to the recipe file. `run_jobs` uses the built-in
steps by default or accepts an explicit registry of definitions importable
by spawned processes. Declared recipe files
join the inputs checked before execution. An empty recipe uses the job's source
as supplied. A nonempty recipe builds from a self-contained model source in a
separate task with its own optional `build_timeout`. Ready rows can run while
other recipes build. The record distinguishes build and solve limits and
durations. Build timing starts in the worker, before the package checks
and model preparation. It excludes time waiting in the queue. NetLab
records this duration even when it stops the worker. A refused build records the failing step without
calling the engine. The build passes the authored start as a built model to
TopoGen and its steps pass models on; the solve receives the written document
of the final model, since it runs in another process. Unchanged fields in a
returned model keep the locations from the authored version the builder read.
When a step refuses without returning a model, its synthetic locations do not
acquire authored file places. Before starting the solve, the parent retains
the effective model, ordered trace and actual build input facts in the
independent job in `Batch.plan`.

## Run records

The published `netlab-run/3` document has a row name and optional
`ModelJob.coordinates`, such as design and generation seed. It stores the
effective model as written by NetLab-Model, the SHA-256 of that text and the
model's network view digest. Authored input paths carry digests of the bytes
the module parsed. Generated rows retain ordered file reads and TopoGen's
step parameters, input and output digests and the time spent in each step
function. A step file is tied to its step index and parameter. Workers identify
the installed distributions by package name, version and the SHA-256 of their
wheel `RECORD`, including the compiled core. They verify the bytes of each
importable source and extension module against its recorded hash at load.
For each verified source, the worker finds the cache the running
interpreter would use (`importlib.util.cache_from_source`, which follows
its optimization level and `sys.pycache_prefix`). If the loader would run
that cache under the interpreter's hash-check mode, it must hold the code
that compiling the source gives; the record need not hash it, as pip does
not. Bytecode the loader would not run is ignored, and a `.pyc` that the
path finder loads because its module has no source needs its own recorded
hash. Editable and local directory installs, missing required hashes and
mismatched files still allow publication, but the record gives a reason
and no reuse key.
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
It includes the model view digest and the versions of NetLab-Model and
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
pricing fields.

With `Outputs(reference_cost=True)`, each computed placement keeps
NetGraph's `reference_cost` in `observation.reference_cost`: per placement
row, in row order, the least cost of a path the healthy network can forward
from its sources to its destinations, or `null` if none reaches. The
reference honours transit restrictions and exclusions. It ignores failures
and drains. The record stores one list for the question, shared across cases,
and its digest in `expected.reference_cost_sha256`.

Publication and `read_run` use the same decoder. It checks every outcome
before returning a `Run`. It accepts valid refusals, named missing inputs
and partial time windows. Malformed JSON or evidence raises `ValueError`
with the file, question and field where available. Opening uses the
embedded effective model and requires neither the original files nor a
solver frontend. CLI and metric readers consume the checked run.
`Outcome.evidence` returns a detached copy of one published observation,
including the checked Model answer and its optional diagnostics.

Job, build, step and question durations and timeouts use wall-clock seconds,
independent of the model's time unit. The record check first
requires the record's current form: the `netlab-run/3` schema and a run
status, then `duration` on the row, its build and each question, and
`settings.timeout` on the row and `timeout` on its build. Each is a number of
seconds or `null`. NetLab records `duration` for the steps it runs. The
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
no key. Read the verified value from `Run.reuse_key`.
Jobs never skip execution merely because an output already exists.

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

`measure` checks a published run against the report's readings and metric
versions. `compare` also binds every row to its independently retained
plan, checks common build evidence where required, and pairs rows by their
typed coordinates. It passes the declared scalar claims to
`netlab.metrics.paired`. The elementary calculations also accept plain
observations. See the [study guide](../docs/studies.md) and
[metric reference](../metrics.md).

## Research runs

Autoresearch turns parameter values into a `Candidate` (`autoresearch/project.py`):
the base model with the values as its `vars` (`Model.with_vars`), written by
the model module, or the project generator's document or recipe. Project files
and proposals are read with the model module's document reader, so their
refusals carry the file place, and the files `init` and the mock backend write
quote every text (`autoresearch/_documents.py`). `run_candidates` submits every candidate as a
`ModelJob` through `run_jobs`. The objective (`autoresearch/objective.py`)
scores the published run through `metrics/model.py`: `scale_worst_case`, `placement_bandwidth`
and `equipment_totals`. The default candidate is built once at startup in a
worker process, within the build deadline (`pipeline.model_questions`: a model
file read, a recipe run with only the steps it names, as a row's build sends
them), and the objective's question selectors are resolved on that model.
The research loop (`autoresearch/runner.py`) runs the
loaded project it is given, with an absolute directory, and gives that project
to the seeded mock backend with each request (the mock holds none; the seed is
read only from the project's `config`, which the log identity includes). It rebuilds
its history, best entry (on exact scores), reflection schedule and memory from
the project directory when resuming. Only a deterministic backend such as
the seeded mock guarantees the same proposal for the same prompt and project.
A reflection records the memory it started from in
`memory/reflection.json` until it is applied, so one that was interrupted or
whose notes could not be saved is redone from the same notes before the next
proposal. A failed retry stops the run with the update still due.

Sweeps (`autoresearch/sweep.py`) use the same candidate, run and scoring
functions and log format. Each sweep has its own output directory.
Both runs and sweeps bind the log to a fingerprint of the project files,
settings and installed packages. The log entry's `inputs` holds the
digests collected independently at submission by `candidate_inputs`.
Before scoring, `score_entry` checks the ordered file reads in
`Run.build["input_files"]` when present, followed by `Run.input_files`.
It compares each digest with the submitted digest for its path, including
repeated reads of the same path. A mismatch prevents
scoring. When reusing a result, NetLab checks the saved input digests again.
Log rows and notes are JSON objects of
known fields, each written once and of its kind (`check_fields`, `read_json`);
one check per record kind (`check_row`, the log metadata check, `check_note`)
runs on read and before every write.

The [DC–BB study](../experiments/dc_bb_interconnect/README.md)
reads the checked placement cases and draws the physical topology from
the effective model in the run.

| Area | Source |
| --- | --- |
| In-process model questions | [simulation.py](../netlab/simulation.py) |
| Spawned model jobs and generation | [jobs.py](../netlab/jobs.py), [pipeline.py](../netlab/pipeline.py) |
| Run records and observation checks | [run_record.py](../netlab/run_record.py) |
| Model studies and metric readings | [study.py](../netlab/study.py), [metrics/](../netlab/metrics/) |
| Failure laws from model declarations | [failure_law.py](../netlab/failure_law.py) |
| Research projects, runs and sweeps | [project.py](../netlab/autoresearch/project.py), [runner.py](../netlab/autoresearch/runner.py), [sweep.py](../netlab/autoresearch/sweep.py) |
