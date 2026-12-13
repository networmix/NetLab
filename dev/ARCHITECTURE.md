# How NetLab runs model questions

`netlab.simulation.run_model` takes an already validated NetLab-Model model.
The module orders the selected questions and resolves each request. NetLab
hands the request to NetGraph's Python front end and asks the module to attach
the result. Only attached answers can supply inputs to later questions. A
refusal keeps its authored location, while an unavailable input is recorded
by name. Either can coexist with successful answers in the same record.

An in-process run writes no files and starts no subprocesses. NetLab keeps
the requested output flags, model, input tables, worker budget, ordered
outcomes and wall times in memory. It does not publish a file. NetGraph
answers in its ordinary mode: each answer keeps the readings asked,
`forwarding` and other engine diagnostics included, and computes nothing it
was not asked for.
See the [Python example](../README.md#run-a-netlab-model-model-in-python).

## Worker processes

`netlab.tasks.TaskQueue` runs Python callables in a bounded pool of spawned
processes using [Pebble](https://pebble.readthedocs.io/en/stable/). A task's
timeout starts when the task begins executing. The pool replaces a worker
that times out or crashes. Other tasks can continue, without automatic
retries. `run_model` does not use this queue.

## Model jobs

`netlab.jobs.run_jobs` accepts uniquely named rows with separate publication
paths. It checks outputs against the inputs and other outputs using the
destination filesystem's rules, even for files that do not yet exist. A
destination cannot occupy a directory another destination needs or pass
through a symlink or a file in place of a directory.
Model and library inputs are all authored paths or all document
mappings for a given row. Use `results=` for plain recorded-table documents
or paths. NetLab normalizes document inputs before submission. The worker loads the model
and answers its questions as `run_model` does, but asks NetGraph for the
evidence NetLab-Model projects the answers document from; a question that
cannot publish a requested reading is refused at that output, rule
`unpublishable-output`. Choose the pool size with `processes=`. The default engine thread budget divides available
CPUs among the pool slots, with at least one thread per slot. The row's
`workers` setting overrides it. `outputs` selects attached case readings such as
`cost_distribution`, `min_cut` or `loads`. Engine-native diagnostics
`calls`, `cost` and `forwarding` belong to the in-process API.
A row has no search or seed settings: a maximum-scale question's grid and a
drawn study's seed are written in the row's model.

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
NetLab discards any result
that arrives after its deadline. Placement and flow
counts are whole multiples of the reported quantum `q`. Demand accounting
and link loads are in the model's rate unit. Fractional readings are written
as rational strings. Exact case chances use integers or rational strings.
Demand positions index the selected
demand list, which names each demand and its model row. Link and node rows
in readings index the model tables. Static studies use NetLab-Model's
`project_study`. `state` lists the active maintenance tasks by address.
`drained.hard` and `drained.soft` use the same target groups as case
effects. `down` and `drop` each contain `nodes`, `links` and `edges`,
identified by model address. `circuits` records partial circuit losses.
Each cause has `failure`, `effect` and a typed `element`, for example
`{"failure": "cut-bd", "effect": "down", "element": {"link": "bd"}}`.
Drawn studies retain their `seed` and `iterations`. Their cases carry
occurrence counts and first-draw `trace` with its
`draw`, `mode` and `causes`. Replay cases retain their selected table name.

The worker does not write the destination. The parent replaces the
destination atomically after writing the complete row to a temporary file
in the same directory. The file is compact JSON with a trailing newline.
The operation propagates Ctrl-C after stopping its
pool, preserving published records and leaving unfinished rows unpublished.
There is no automatic retry or reuse of earlier results.

`netlab.pipeline.run_pipeline` takes pairs of a job and a TopoGen recipe,
or of a job and the `Path` of a recipe file (a mapping with a nonempty
`recipe` list and an optional `model` start; its paths are relative to the file),
with step definitions importable by a spawned process. Declared recipe files
join the inputs checked before execution. An empty recipe uses the job's source
as supplied. A nonempty recipe builds from a self-contained model source in a
separate task with its own optional `build_timeout`. Ready rows can run while
other recipes build. The record distinguishes build and solve limits and
durations. Build timing excludes time waiting for a worker and is recorded even
when the worker is stopped. A refused build records the failing step without
calling the engine. The build passes the authored start as a built model to
TopoGen and its steps pass models on; the solve receives the written document
of the final model, since it runs in another process. Unchanged fields in a
returned model keep the locations from the authored version the builder read.
When a step refuses without returning a model, its synthetic locations do not
acquire authored file places.

## Run records

The published `netlab-run/2` document has a row name and optional
`ModelJob.coordinates`, such as design and generation seed. It stores the
effective model as written by NetLab-Model, the SHA-256 of that text and the
model's network view digest. Authored input paths carry digests of the bytes
the module parsed. Generated rows retain TopoGen's step parameters, input
and output digests and the time spent in each step function. Workers identify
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
hash. Editable or
path installs, missing hashes, mismatched files and other bytecode still
publish measurements, but give a reason and no reuse key.
The [installation identity check](../docs/run_record_identity.md) explains
when the worker captures that identity and what a change before publication
means for reuse.

Each recorded forwarding table has a digest of its forwarding rows and
source offers. The record also keeps its producer and capture case when
supplied. A table captured by a timed result retains each recorded instant
with its time unit and run context. The case targeted by a replay is not
the case that produced its table. Each answered question keeps
`failure_seeds`, one per study in the answer's order: the drawn study's seed,
or `null` for a study that draws nothing. The record check requires them to
be the answer's study seeds, each a whole number or `null`.

Attach a built failure law with `ModelJob.failure_laws`, keyed by the
policy name used in the model. The law carries the digest of the sourced
rate table and the exact mode weights on the row's shared scale. The worker
reads the pool sizes and take counts from the sampler's resolved inputs.
It refuses a law whose produced policy does not match the model.
Use `ModelJob.metrics` to name the metric versions a report requests.
Each answered question's observation is the `netlab-answers/2` document
NetLab-Model projects for that one answer (`project_answers`), static and
timed questions alike, and the request seals it as `answer_sha256`. The
document names the model view digest and the versions of NetLab-Model and
the engines that answered. It carries each study's cases with their causes,
weights, per-demand units and readings, the module's verdict and violation
rows, and for a maximum-scale question each case's scale, stop reason and
ordered probe history with its totals, its solver's `bound` and its stop
reason (`unbounded` for a case in which every multiple fits). The record
check has NetLab-Model check the document (`build_answers`) and binds it to
the record: one answer, to this question, of the observation's kind, from the
solver that answered, on the record's model view, by the versions the record
installed, and equal to its digest.

Exception: the record check does not derive the answers document again from
the model. `build_answers` checks what the document's own fields show, and
the digest refuses a document changed after it was sealed. A document edited
by hand and sealed again with a recomputed `answer_sha256` is outside what
NetLab guards: for example, a delay `limit` changed from 10 to 11 together
with its digest passes the check. Treat a record as evidence only when you
trust whoever wrote it.

With `ModelJob.price_equipment=True`, the worker also prices the installed
equipment in its loaded model. The exact CAPEX and operating power are
rational strings in `provenance.equipment_totals.capex` and
`provenance.equipment_totals.power`. The latter is in watts. A pricing
refusal refuses the row. When pricing is not requested, the record has no
pricing fields.

With `reference_cost` in a row's `outputs`, each computed placement keeps
NetGraph's `reference_cost` in `observation.reference_cost`: per placement
row, in row order, the least cost of a path the healthy network can forward
from its sources to its destinations, or `null` if none reaches. The
reference honours transit; it ignores failures and drains. The request
seals it as `reference_cost_sha256`; it is present exactly when the row asks
for it and the answer is a computed placement, with one cost per placement
row of every answered case.

`run_model` asks NetGraph for each static answer with its publication
evidence. A question that cannot publish a reading the row asks for, such as
`loads` for a scale search (its best placement publishes `edge_flows`), is
refused at that output with rule `unpublishable-output`; the row's other
questions are answered.

Every reading in `metrics/model.py`, `placement_bandwidth` and
`equipment_totals` included, runs `check_observations(record,
complete=False)` on the whole record before it reads, so no reading returns a
value for a record the record check refuses. `complete=False` leaves out
completeness only: a question the runner refused or could not answer, in the
shape the runner writes (refusals with a rule, missing inputs as names),
reads as `None` and a time window that stopped early
is allowed, while every answered question is checked as for reuse. The check
returns each answered static question's checked answer; the readings, the
verdict line and the CLI read it instead of checking the document again. The CLI checks each completed record once before printing any of
its lines. An error raised while checking one question is prefixed with the
question's name unless it already names it. A missing or mistyped field
inside the answer envelope is reported with the question and field path,
such as `Question 'flow': observation.document is missing or invalid`. A
missing observation marks the question incomplete.

Job, build, step and question durations and timeouts are elapsed wall-clock
seconds, independent of the model's time unit. The record check first
requires the record's current form: the `netlab-run/2` schema and a run
status, then `duration` on the row, its build and each question, and
`timeout` on the row and its build, each in seconds or `null`. A record
without them is refused and has no key. Steps that NetLab runs record their
`duration`; prebuilt steps have none, and the check does not read step
timings.

A complete, intact record carries its reuse key, `run_key(record)`, and
`content_sha256` over the rest of the document. The key covers provenance,
settings and each question's answers document. Moving an unchanged
file or measuring a different duration does not change it. Refusals,
timeouts, incomplete results and unknown package identities have no key.
Before giving a result a key, NetLab runs the record check: every answer
document must pass NetLab-Model's check and match its sealed digest, model
view and installed versions.
Jobs never skip execution merely because an output already exists.

For model observations, `netlab.metrics.model.placement_bandwidth` reads a
named placement study and uses its recorded unit, quantum and case
probabilities or counts. A standalone healthy reading is not a failure
population. For a populated study the healthy reference normalizes the
curve and counts only at its recorded chance or occurrence count.
A missing requested delivery or missing case is an error that names the
case. A measured zero is a valid delivery.

### Repeat a recorded run

Repeat the calculation on the effective model, not the original TopoGen
build. A build's input hashes let you check original files you already hold.
Use the package identities in `provenance.packages` to choose the same
implementation, including the solver for each question. If you cannot
establish the implementation or a required input, do not claim a matching
run. Replaying a calculation does not reproduce wall times or establish
an identical reuse key.

After running the [job example](../README.md#run-model-jobs-in-python), save
this as a Python script and run it from the same directory. It checks the
effective YAML before passing it to a new job, without reading the original
model file. It prints `[5]`.

```python
import json
from hashlib import sha256
from pathlib import Path

from netlab.jobs import ModelJob, run_jobs
from netlab.run_record import check_observations

if __name__ == "__main__":
    record = json.loads(Path("build/kept.run.json").read_text())
    check_observations(record)
    model = record["provenance"]["model"]
    written = model["document"].encode("utf-8")
    if "sha256:" + sha256(written).hexdigest() != model["sha256"]:
        raise ValueError("The effective model digest does not match the record")
    options = record["settings"]
    if (
        set(options) != {"names", "workers", "outputs", "timeout"}
        or record["requested_questions"] != ["stale"]
        or any(table["input"] is not None for table in record["provenance"]["tables"])
    ):
        raise ValueError("This example requires the stale-placement job without external inputs")
    effective = Path("build/kept.effective.yaml")
    effective.write_bytes(written)
    job = ModelJob(
        record["row"],
        effective,
        Path("build/kept.repeated.run.json"),
        names=tuple(options["names"]),
        workers=options["workers"],
        outputs=options["outputs"],
        timeout=options["timeout"],
    )
    repeated = run_jobs([job])[job.row]
    (answer,) = check_observations(repeated).values()
    cases = answer["result"]["studies"][0]["cases"]
    print([demand["delivered_units"] for demand in cases[1]["demands"]])
```

For other records, use the same settings, without filling a missing required
field with a default:

- For recorded external forwarding, group `provenance.tables` by their
  non-null `input` in input order. For each group, pass a `results` document
  with each table under its `name`, including its `model.digest` from
  `view_digest`, `model.producer` when supplied, `case` when supplied, and
  the written `forwarding` and `offers` from `content`. Check the content
  digest before using it. Tables with a null `input` are already written in
  the effective model. Captures' original provenance is not a new input.
- For a timed run, pass `netlab_sim.frontend.Outputs` if
  `settings.time_outputs` is present; the seeds are in the model document.
  Decode rational capture offsets with `Fraction`. Keep the equipment
  pricing and shortest-path reading flags if requested.

## Read published observations

`netlab.study` measures a row from its record (`measure`) after checking
that the record was run with the report's readings and metric versions and,
for a completed row, that it passes the record check the readings of
`metrics/model.py` run; the error of a record it refuses names the row. A
comparison (`compare`) runs these checks once for every record before it
reads any row. It also checks each row's identity against the plan,
pairs rows by their coordinates, and passes the declared scalar claims to
`netlab.metrics.paired`. The elementary calculations accept observations
independently of the model runner. See the [metric reference](../metrics.md).

## Research runs

Autoresearch turns parameter values into a `Candidate` (`autoresearch/project.py`):
the base model with the values as its `vars` (`Model.with_vars`), written by
the model module, or the project generator's document or recipe. Project files
and proposals are read with the model module's document reader, so their
refusals carry the file place, and the files `init` and the mock backend write
quote every text (`autoresearch/_documents.py`). `run_candidates` submits every candidate as a
`ModelJob` through `run_pipeline`, so a recipe and a plain document share one
path, and the objective (`autoresearch/objective.py`) scores the returned
record through `metrics/model.py`: `scale_worst_case`, `placement_bandwidth`
and `equipment_totals`. The default candidate is built once at startup in a
worker process, within the build deadline (`pipeline.model_questions`: a model
file read, a recipe run with only the steps it names, as a row's build sends
them), and its questions are checked against the objective. The research loop (`autoresearch/runner.py`) runs the
loaded project it is given, with an absolute directory, and gives that project
to the seeded mock backend with each request (the mock holds none; the seed is
read only from the project's `config`, which the log identity includes). It rebuilds
its history, best entry (on exact scores), reflection schedule and memory from
the project directory before each proposal; nothing it decides depends on
process state. A reflection records the memory it started from in
`memory/reflection.json` until it is applied, so one that was interrupted or
whose notes could not be saved is redone from the same notes before the next
proposal; a second failed save stops the run with it still due. Sweeps (`autoresearch/sweep.py`) use the same candidate,
run and scoring functions and the same log. Both bind their log to a
fingerprint of the project files, settings and installed packages, and each
entry keeps digests of what its candidate read (keys `model document`,
`recipe` and `file <path>`), taken at submission (`candidate_inputs`) and
equal to every read the record says the worker made (`read_inputs`), or the
row is refused. A scored result is reused or replayed only while those inputs
are unchanged, checked at every call. Log rows and notes are JSON objects of
known fields, each written once and of its kind (`check_fields`, `read_json`);
one check per record kind (`check_row`, the log metadata check, `check_note`)
runs on read and before every write.

The [DC–BB study](../experiments/dc_bb_interconnect/README.md)
reads the recorded placement cases and reconstructs the physical topology
from the effective model in each run record.

| Area | Source |
| --- | --- |
| In-process model questions | [simulation.py](../netlab/simulation.py) |
| Spawned model jobs and generation | [jobs.py](../netlab/jobs.py), [pipeline.py](../netlab/pipeline.py) |
| Run records and observation checks | [run_record.py](../netlab/run_record.py) |
| Model studies and metric readings | [study.py](../netlab/study.py), [metrics/](../netlab/metrics/) |
| Failure laws from model declarations | [failure_law.py](../netlab/failure_law.py) |
| Research projects, runs and sweeps | [project.py](../netlab/autoresearch/project.py), [runner.py](../netlab/autoresearch/runner.py), [sweep.py](../netlab/autoresearch/sweep.py) |
