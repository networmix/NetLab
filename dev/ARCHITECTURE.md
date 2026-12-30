# How NetLab runs model questions

This page describes how NetLab gets from a model to answers, how it runs many
rows in separate processes, and what a published run record contains and
guarantees. It is for people who change NetLab or build on its records. The
[Python guide](../docs/python.md) shows how to use the same functions.

`netlab.run` takes a validated NetLab-Model model. NetLab-Model puts the
selected questions in order and resolves the request of each. NetGraph answers
the static questions and NetLab-Sim the [time questions](../docs/time_runs.md).
NetLab-Model then attaches each result to its question, so that later questions
can use it. A question can also end without an answer: a refusal keeps its
place in the source when there is one, and an unavailable input is recorded by
name. Neither prevents the other questions of the run from being answered.

An in-process run writes no files and starts no subprocesses. It keeps the
requested output flags, the model, the input tables, the worker budget, the
outcomes in order and their wall times in memory. Some engine diagnostics, such
as `forwarding`, can be read only this way, because a job record cannot hold
them. See [Run a NetLab-Model model in
Python](../docs/python.md#run-a-netlab-model-model-in-python).

## Worker processes

`netlab.tasks.TaskQueue` runs Python callables in a bounded pool of spawned
processes. Each dispatcher thread owns one worker, talks to it through a
private pipe and gives it one task at a time. The timeout of a task starts when
the worker acknowledges receipt, and an overdue worker is killed. For a solve
split into ranges, the job scheduler enforces one deadline from the start of
the first solve task, including the transfer and assembly of its results. If a
worker dies, even while it receives a task, its task fails with Pebble's
`ProcessExpired` and the next call starts a new worker. See [job events and
cancellation](../docs/python.md#follow-and-cancel-a-batch).

## Model jobs

`netlab.jobs.run_jobs` runs rows that have unique names and separate
publication paths. A row gets its model and libraries as paths or as document
mappings, and recorded tables in the same two forms through `results=`. NetLab
normalizes the documents before it submits the row.

### Paths

Before any work starts, NetLab checks the outputs against the inputs and
against each other by the rules of the destination filesystem, also for files
that do not exist yet. An output cannot take the place of a directory that
another output needs, and an existing output has to be a regular file. When the
caller restricts the inputs, NetLab reads them through anchored file
descriptors and checks that they still are the selected revision.
`input_max_bytes` bounds each such read.

`run_jobs` and `write_plan` accept `output_parent=(device, inode)`, which pins
the publication directory that the caller has chosen. The workspace passes it
together with `overwrite=False` for its new result directories.

### Readings

The worker loads the model and asks NetGraph for the evidence from which
NetLab-Model writes the answers document. `StaticSelection` adds readings such
as `cost_distribution`, `min_cut` or `loads`. A record cannot hold `calls`,
`cost`, `forwarding` or `delay_distribution`: a job that asks for one of them
is refused as a whole, and the in-process API gives them.

A reading that a record can hold may still be impossible for one question,
which is then refused alone. For example, `loads` for a maximum flow between
independent pairs gives `unpublishable-output` at `<outputs>`, and
`cost_distribution` for a replay of installed forwarding gives
`engine-refused`.

`netlab/machine.py` is the only module that reads what the machine has free. Its `Limits`
set the number of worker processes and the CPU budget they share. An integer
`processes=` gives a fixed process limit. The `shared_limits` used by the command line
and the workspace start at most four rows and add one place for each solved row as
long as processes the size of the largest seen fit in half of the free memory.
A process reports its peak with each result. Idle processes close to release memory.
The parent checks free memory twice a second. When only the reserve is left, it can
stop the latest row and all its helpers, put the row back in the queue and reduce
concurrency. Under automatic limits, the scheduler checks the reading again before
starting another row alongside an active one or starting helpers.

Ready rows get first use of the worker pool. A fresh solve from a model file with one
time question and no prerequisites can use spare process and CPU slots. The ordinary
solve handles jobs with external libraries or result tables, recipes, study model
preparation, a prior record, custom failure laws or a seed override. The first worker
times the first two runs of an eligible question with at least four runs to estimate
whether helpers would save enough time to pay for startup and transfer. Short questions,
single-process execution and an unavailable automatic memory reading keep the work in
one process. The workspace also disables helpers under an explicit row memory limit,
so one process accounts for all of the row's work. Under the automatic workspace
budget, each helper is subject to the same process cap as the first worker and the
run's total cap covers them all. The first worker assembles the parts in run order
into one checked answer, preserving the first refusal in that order. The
`workers` setting controls a row's solver threads and a plan keeps only that explicit
setting. Commands that read saved records estimate memory from the largest file and can
start at their full count. The grid of a maximum-scale question and the seed of a
drawn study come from the effective model of the row.

### Outcome of a row

The parent process receives plain data. A `completed` row has one outcome for
each selected question and prerequisite, including those that were refused or
lack an input.

A row whose model or selection is refused has the status `refused`, with the
rule, the message and the place in the source if there is one. An unreadable
input, an invalid input path or a value that cannot be sent to a worker also
refuses only its own row. Such an early refusal keeps the coordinates and the
other settings of the row. `rejected_settings` has the requested value of a
rejected setting and a null applied value, and the issue of a rejected
coordinate has its place, key and value. Field paths are stored as text, and
rejected mappings as key/value entries, so that an invalid key can be stored
and a number stays distinct from its spelling as text.

A row that timed out has no observations and keeps the limit it was given. A
result that arrives after the deadline is discarded.

### Quantities in the evidence

Live and published cases give the same physical quantities. In the stored
evidence of static questions, fields such as `offered_units` and
`delivered_units` count quanta, and NetLab multiplies them by `q` once when it
gives them as rates. Loads that already have physical units keep their values.
The chance of an exact case is an integer or a rational string.

Placement demands and link directions are identified by their address in the
model. `down` and `drop` of a case each contain `nodes`, `links` and `edges`,
and `drained.hard` and `drained.soft` have the same groups. `circuits` has
partial losses of circuits, and `state` lists the maintenance operations in
order. Each cause has a `failure`, an `effect` and a typed `element`, for
example `{"failure": "cut-bd", "effect": "down", "element": {"link": "bd"}}`.

A drawn study keeps its `seed` and `iterations`. Its cases have the number of
times that they were drawn and, if that is not zero, a `trace` with the first
`draw`, its `mode` and `causes`. A replayed case keeps the name of its table.

### Publication

The worker of the row checks and seals the result, and writes the bytes and their
digest. The time limit of the solve ends here. For a declared study the worker then
checks the row against the plan and takes the readings of the comparison from the
run that it sealed. The readings stay with the batch and count only while the
published file has that digest. If the worker dies while it takes them, the row is
published all the same and its file is read later. The parent writes the result to a
temporary file in the destination directory, closes the file and commits it
atomically. If the commit fails, the temporary file is removed. The caller
chooses whether a commit may [replace an existing
file](../docs/python.md#choose-how-to-publish). A plan is written after its
runs and treats their files as protected inputs. A refusal or a timeout is
published like any other outcome of a row.

After Ctrl-C the pool is stopped and the interruption passed on. Published
records stay, and unfinished rows are not published. NetLab starts a row again
only if it has stopped that row to free memory. A row that was refused, timed
out or lost its worker is not repeated.

`run_jobs(previous=...)` names earlier records whose answers a row may take
over, for example after a change of prices. The worker still prepares the model
from the current inputs, and it solves the row unless the record matches it.
[Reuse answers after changing
prices](../docs/run_record_identity.md#reuse-answers-after-changing-prices) has
the conditions. A row that took over its answers is a new record, with the
`content_sha256` of the earlier one in `provenance.answers_from`.

### Recipes

A recipe is built from a self-contained model in a task of its own, and the
solve receives the final model as a written document. Both tasks of a row run
in the same process, which then takes the waiting row that repeats the fewest
steps. A process keeps the model after shared steps until no waiting row has
them. Each process has its own copy, because a model is not sent between
processes. The files that the recipe
declares are among the inputs checked before execution. Fields that no step
changed keep their places in the source, and a refused step has places of its
own.

Before the solve starts, the parent fixes the digests of the effective model,
the trace of the steps and the facts of the files that were read, which a
declared study needs; publication adds the receipts. If the solve fails, the
record still has the prepared model. If the worker dies during the solve or the
sealing, the model is unverified, so the parent leaves it out and publishes a
failed row. See [Compose recipe steps](../docs/python.md#compose-recipe-steps)
and the [study plan](../docs/study_plan.md).

## Run records

A record is one JSON document with the schema `netlab-run/10`. It has the name
of the row, its status and settings, the outcomes of its questions, the model
that was answered, and enough about the inputs and the installed code to check
where the answers came from.

### Model, inputs and code

The record has the optional `ModelJob.coordinates`, such as the design and the
seed of a generator. It stores the effective model as NetLab-Model writes it,
in compact JSON, with the SHA-256 of that text and the digest of the model's
network view. Each input file has the digest of the bytes that were parsed. If
the text of the model file differs from the effective model,
`provenance.source_text` keeps it too, so that the file can be restored from
the record. The plan of a declared study has the text of the file that declares
it, in `source_texts`. For the other files that the study reads, such as its
libraries and results, the plan has only the kind, the path and the digest, in
the `files` of each row.

A row built by a recipe also has the files that its steps read, in order, and
for each step its parameters, the digests of its input and output, and the time
spent in its function. A file read by a step is recorded with the index and the
parameter of that step. The digests of models in this trace are of compact JSON
too.

Installed distributions, including the compiled core, are identified by name,
version and the SHA-256 of the `RECORD` of their wheel. If the installed code
cannot be verified, the row is still published, with the reason and without a
reuse key. [Installed code and run record
reuse](../docs/run_record_identity.md) explains when this identity is taken and
what a change before publication means.

A recorded forwarding table has a digest of its rows and source offers, and
keeps its producer and its capture case if they were given. The record counts
the external sources, including empty ones, and gives each external file and
table its zero-based slot; tables in the model have none. A table captured by a
time run keeps each recorded instant with its unit and its run, and a replay
uses the table in its own case.

A failure law given in `ModelJob.failure_laws`, under the name of the policy in
the model, is recorded with the digest of its sourced rate table and the exact
weights of the modes on the shared scale of the row. The worker reads the sizes
of the pools and the counts to take from the resolved inputs of the sampler,
and refuses a law whose policy does not match the model. `ModelJob.metrics`
names the versions of the metrics that a report asks for.

### Answers

`observation.document` of an answered question is the `netlab-answers/10`
document that NetLab-Model writes for this one answer. It has the digest of the
model view and the versions of NetLab-Model and of the engines that answered. A
placement with limits has its verdict and violations. A case of a maximum-scale
question has its scale, the bound and the history of the search, and the reason
why the search stopped, which is `unbounded` if every multiple fits.

`failure_seeds` has one entry for each study of the question, in the order of
the answer: the seed of a drawn study, or `null` for a study that draws
nothing.

With `StaticSelection(reference_cost=True)`, a computed placement also has
`observation.reference_cost`. It lists, for each placement row in order, the
least cost of a path on which the healthy network can forward from the sources
of the row to its destinations, or `null` if there is none. This reference
follows restrictions on transit and exclusions, and ignores failures and
drains. The question has one list for all its cases, with its digest in
`expected.reference_cost_sha256`.

With `ModelJob.price_equipment=True`, the worker prices the installed equipment
of its model. `provenance.equipment_totals` has the exact `capex` and the
operating `power` in watts as rational strings. If the equipment cannot be
priced, the row is refused. Without this option the record has no prices, and
the function `equipment_totals` prices the recorded model when it is read.

### Checks

The worker checks every outcome once, against the model that it solved, just
before it seals the record, and makes the digest of each answer from the
document that it has checked. The publishing process then checks the seal, the
sources, the installed packages and the identity of the row before it commits
the file. `read_run` makes the same check for every record that it opens,
against a model built from the recorded text, and compares the digests. A
recorded text that gives another model is therefore found when the record is
opened, or already by the worker with `NETLAB_CHECK_EVERY_BUILD=1`, which the
complete test suites set.

The check starts with the form of the record: its schema and status, then the
durations and timeouts. A duration is a finite nonnegative number of wall-clock
seconds, whatever the time unit of the model, and a timeout is a finite
positive one; either can also be `null`. NetLab validates every answer with
`build_answers` of NetLab-Model, which compares it with all that its question
fixes in the model: studies, cases, demands, ends, units, seeds, scales, limits
and the settings of time runs. Its digest is `expected.answer_sha256`. The
equipment totals have to be those of the model. The names, types, solvers, units and order of the
questions have to agree with the model and the selection, and `failure_seeds`
with the seeds of the studies in the answer. A placement has to agree with its
resolved scale, with the scale of the question that produced its forwarding,
and with the quantum of the scale answer it inherits. A prerequisite may be
missing only if the model asks for it and the run does not have it.

Refusals, named missing inputs and time runs that cover part of their window
are all valid. Malformed JSON or evidence raises `ValueError` with the file,
the question and the field where these are known. Opening a record needs
neither the original files nor an engine, since the recorded model is enough.
`Outcome.evidence` returns a detached copy of one published observation, with
the checked answer and its optional diagnostics.

`ModelJob.max_rows` is kept in `settings.max_rows`, and in the row of a plan as
well. A record is opened under this limit, or under NetLab-Model's default if
it has none.

### Digests and the reuse key

`content_sha256` covers the rest of the record: the model, the settings, the
inputs, all outcomes and the reuse key, even if that is null. It reveals an
answer that was swapped for another one with an intact digest of its own. It
shows that the record is unchanged; it does not prove who made the record, and
nothing is solved again.

`reuse_key` identifies what was asked, so that data derived from a checked
record can be stored under it, together with the content digest and the options
of the view. It covers the name and coordinates of the row, the settings with
their limits but without the number of solver threads, the effective model, the
inputs in order, the package identities, the steps of the build, the failure
laws, the metric versions, and the names and study seeds of the questions. For
time runs it also covers the captures and the version of the time metrics. The
answers are not part of it, nor are the measured durations, which the check of a
record against its plan ignores as well.

A run that is empty, unanswered or unfinished has no key, nor has one from an
unverified installation. NetLab checks a key that is present when it opens the
record. It never looks for a record with the same key: a submitted row runs
unless the caller names an earlier record in `previous`.

### Link loads in a record

A request for load series stays in `settings.time_outputs.loads` whatever
becomes of the job, also if it times out, is refused or exceeds a size limit.
If a question exceeds the limit, `provenance.loads.questions` has NetLab-Sim's
diagnostic for it, tied to the answer by `answer_sha256`. If all requested
series exceed it, the record has no reuse key. NetLab-Model resolves the
selection of links when a record is published and again when it is opened, and
the directions of each study have to equal the result.

`timeline_view` counts the directions of a run and gives the five greatest
losses. The list of directions and the other losses come only on request,
because a long list could exceed the size limit of the view: for a national
backbone model with 6,766 directions it takes about 1.1 MB, more than a quarter
of the limit.

### Repeat a recorded run

To repeat a calculation, take the effective model from the record and use the
inputs and settings of the job, which you have to keep separately. For the same
execution, also keep the package versions and the original paths and bytes of
all input files; the record can check that they match. A new run has its own
wall times and can have another reuse key.

The following script repeats the job `kept` of the [job
example](../docs/python.md#run-model-jobs-in-python), which has no external
input tables. Run the example first, then save the script and run it from the
same directory. It prints `5 Gb/s`.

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

For other jobs, pass the original sources of external forwarding tables in the
same order, and the same output selections, capture offsets and pricing
options. The seeds of the draws are part of the effective model.

## Read published observations

The command line and the local workspace read the same objects: `Run`, `Case`,
`Topology`, the results of studies, and the projections in `netlab.views`. The
short answer of a run comes from `summary_view` in every client. A static case
is shown over the topology of the effective model that it came from.

The projections keep exact quantities with their units and add a finite
approximation where there is one. They also keep the types of coordinates,
including integers and decimal seeds that are carried as text, and rational
capture offsets.

When the workspace runs a batch, it checks each new record from one bounded
snapshot of the file before it shows the summary. The row and the content
digest have to match the event of the producer, and the digest of the file is
kept to notice later changes.

The [study guide](../docs/studies.md) and the [metric reference](../metrics.md)
have the rules for reading and pairing results. The [DC–BB
study](../experiments/dc_bb_interconnect/README.md) is an example that reads
the placement cases of its records and draws the topology of the recorded
model.

| Area | Source |
| --- | --- |
| In-process model questions | [simulation.py](../netlab/simulation.py) |
| Spawned model jobs and generation | [jobs.py](../netlab/jobs.py), [pipeline.py](../netlab/pipeline.py) |
| Run records and observation checks | [run_record.py](../netlab/run_record.py) |
| Study persistence and public projections | [plan.py](../netlab/plan.py), [topology.py](../netlab/topology.py), [views.py](../netlab/views.py) |
| Model studies and metric readings | [study.py](../netlab/study.py), [metrics/](../netlab/metrics/) |
| Failure laws from model declarations | [failure_law.py](../netlab/failure_law.py) |

## Browser pages

The [local workspace](../ui/README.md) serves one HTML document at `/` and
the browser loads its modules and styles directly from `netlab_ui/static`. The
frame uses `transport.js` for authenticated loopback requests and `dom.js` to
build elements. NetLab computes the values shown by the pages. For each
distribution series it supplies the weight at each value and the exact
cumulative share in the direction of the curve.

### The frame and its pages

`frame/` has the header, the sections, files, themes, tooltips, Help and the status line.
`frame/focus.js` decides where the focus goes when its control is gone: the nearest thing of the same place, else the
heading of the page. A page that opens a card calls `enterCard`, and the card gives the focus back when it closes. All of
this is for the keyboard only.
`pages/index.js` lists the pages. Each page is a folder:

| File | Content |
| --- | --- |
| `page.js` | exports `mount(host, app)` |
| `page.css` | its style, with the sizes and colors of `style/base.css`. It counts only while the page is shown |
| `text.js` | its words: names, values and questions, one sentence at most |
| `help.txt` | its topics of Help, one with the id of the page |

A larger page has further modules in its folder. Pages that show the same thing share such
a module: the page of a run draws its time axis with `pages/case/timeline.js`, and the
frame names records with `pages/results/labels.js`.

`mount` runs once, when the page is opened for the first time, and the page then stays, so
that it keeps what a person has not saved. It returns an object with
`show(state, visit, { again })`, which draws the page for an address; `again` asks to read
the file again. The other members are optional:

| Member | What the frame takes from it |
| --- | --- |
| `actions()` | the actions in the header |
| `status()` | the parts of the status line |
| `numbers` | which numbers of the page depend on which names in the address |
| `menu()` | entries of the page in the file menu |
| `drawing()` | the map, to which the first control of the page leads |
| `up(state)` | the address one level up, for Escape |
| `beside(step)` | the address of the failure or event before or after, for the arrow keys |
| `chosenRows()` | the rows of the plan that the page shows |

An action has `id`, `label` and `run`, and `icon`, `disabled`, `primary` and `about` if it
needs them. The keys for save, undo and redo press the actions `save`, `undo` and `redo`.
The model page has more members. With them the frame offers **Run** for the open draft on
the pages of its results, and puts the text of an earlier run back into the draft.

Everything that a person can return to is in the address: `#/case?record=…&case=12&at=3.2`
has the page and its state as texts by name. A page therefore changes what it shows only
through `app.move(change)`, or `app.open(page, state)` for another page, and draws it in
`show`. With `{replace: true}` the Back button skips the state before, as for a moment
that is dragged along an axis. `app.href` writes the address for a link. Files are named
by their path in the project, because an id of the server lasts for one session.

After a choice, nothing that a page says of the choice before may stand under it while the server reads: numbers, totals,
counts, warnings and links. The frame compares the new address with the one before and hides what `numbers` names for the
changed names, in its place, until the page draws the new answer. What does not depend on the changed names stays. A page
that draws its old answer again before that must leave out what was said of the choice itself, and it writes every link
from the new address. A warning about a comparison stands with the comparison, and not with those of the record.
A page that needs two answers draws what the first one is enough for. The status line says when the inputs of a record
have changed, and nothing when they have not. It is as high with these words as without them, so the page does not move,
and the words stand at every address of that record until the inputs have been compared again.

One case or one event of a run is `#/case?record=…&question=…&study=0&run=3&at=1/3`: `run` or, for a question without time, `case` is its place in the study, and `at` is an exact time of the run, `before` or `after`. In a run with several events, `event` is the time of the one that `before` and `after` mean. `demand` is a demand by name or `name:number`, and `failure_group` the key of a group of failures.

A person can go on to another address before the server has answered. The answer then
belongs to a page that nobody asks for, and it must change neither the page nor the draft
nor the status line. So every `await` of a page goes through the visit that the frame
gives to `show`:

```js
async function show({ record, question, study, case: one }, visit) {
  const { id } = await visit(app.files.find(record, visit));
  const answer = await visit.request("/screens/record", {
    id, view: "failure", question, study, case: one,
  });
  host.replaceChildren(drawn(answer));
}
```

When the visit is over, `await visit(…)` stops the function there with an `AbortError`,
which the frame keeps to itself, and `visit.request` also tells the server to stop. The
`run(visit)` of an action gets the visit in which it is pressed. A test starts every page
with one file, goes on to another and only then lets the first answer come.

The name in the header, the page and its actions always belong to one file. `frame/stage.js`
changes them together, and only when the next file has been read, which `draft.open` and
`openRecord` tell with `visit.opened()`. Until then the page is closed. A page that cannot
open its file returns the reason from `show`. The frame then tells it and goes back to the
file before, with its address and the changes that are not saved.

An action acts on what the person sees. `frame/seen.js` keeps the last answer that a page has shown together with the
fields, the text and the file revision that it was asked about. `ready` compares them with what the page holds at that
moment, so a page asks it at the event that changed a field and switches its buttons off there. `take` refuses an answer
about earlier fields. `drop` ends an answer whose library or other file has changed on disk. A button calls
`act(run)`: a press while the action is off does nothing, also later, and one action runs at a time. An action that needs
no check gives `itself()`, and what the page holds at the press is then the answer. The model page has one of each: Run
waits for the check, and Save needs only the whole text and its file, so that a person can always keep their work.

The text is not whole while a field of the panel shows something that the model does not have. Every such field is made
with `entry(node, take)` of `pages/model/entry.js`. `take` puts the value into the text or says why that is not possible.
The value then stays in the field, marked as not valid and with the reason, and no save or run is possible until the
person corrects or restores it. It also stays when the panel is drawn again after a check. A person who opens another
panel gives it up, and only the person does. When the page itself gives the object of the panel another name or place,
the panel goes on under the new address: `desk.follow` for a record, and `renamed` of `desk.change` for a card, which is
drawn after the check. A card is about the records of the text that it was drawn from, so a further change of it waits
until it is drawn again and is then made.

Nothing unfinished stays in the panel over a change that the page has not made itself, because the same address can then
mean another record. Undo and Redo first take back everything unfinished in the panel, also a value that NetLab is being
asked about, and leave the text alone. Only the next press goes a step in the text. Typing in the text and reading the
file again take it back too, and the page names the fields.

`frame/send.js` is the only way of a page to save or run a model, as `app.save` and `app.run`. Both take what `act` gave
to the action. They send the text of that answer, with the versions of the files that it was read with when it was
checked, and nothing when the page holds something else by then. The server compares the versions once more before it
writes. A save asks with `check: false`: the server writes the text without building it, and the request does not queue
behind a check. A check that was under way then names the version before the save, and `check.js` asks again.

What an action may do is for one kind of request and one place. `app.run` takes only an answer with a `proof`: NetLab has
checked this very text (`byCheck`), or the file stays as it is at its revision and the run is the check (`byFile`).
Anything else is an error of the program. `place()` of `createSeen` is the signal of the dialog or, as `app.place`, of the
page with its file. When it ends, a request that was sent is finished and nothing follows it, also when the person comes
back to the same address. A busy server gets a save again, and the permission is asked before each sending. A run is sent once.

`app.draft` is the open model with its text, for every page. Only the model page changes
it, and `Simulate` of a case after it has shown the lines that it adds. `app.save` keeps
what was written or opened in the meantime and gives the file, id and revision that it wrote. The frame asks before another file takes the place of changes
that are not saved.
`draft.opening` changes with every opening of a file. What waits for an answer compares it
and stops when another file is open, because two files can have the same text. An answer
of NetLab in `pages/model/check.js` belongs to an opening too, and keeps the versions of the
libraries and other files that it was made with. A run takes these versions, so NetLab
refuses it when one of the files has changed since the check.

`Simulate` asks NetLab twice. `/preview/over-time` names the lines at once and the values that
only a person knows, and `/preview/over-time/check` lets NetLab-Sim refuse the question. The
check gives way to other reading, and the page ends it when a value changes or the dialog
closes. `pages/case/proposal.js` keeps the order of both, and the text of the check is the
very text that is written. Only a text that the file has already goes without a check. The
address of the failure belongs to what the answer depends on, so another case closes the dialog.

The frame follows a run on every page, and opens the record when it is ready if the person
is still where they pressed Run. The last argument of `app.run` names a page to open in place
of the results.

### Words

What a page shows has no explanations. They are tooltips, given with `tip`, and topics of
Help. Metrics have theirs in `metrics/text.js`, by the ids of NetLab's reports, and a
share such as that of `BW@` is an argument. Tests refuse a text that is not used, one with
several sentences, and a size or color without a name.

### Editing a model

`editing/` changes the text of a model without a page. A `Draft` holds the text, and a
change replaces only the characters that differ, so comments, the order of the file, its
line breaks and the way its numbers are written stay. An edit changes only the objects it
is made for. When a value or a record serves others too, the edit is made where the
object uses it, or its button says what else changes: `changeLabel` and `deleteLabel`
write such buttons. `names.js` finds the record that each name stands for, `rename.js` and `removal.js`
use it, `levels.js` groups nodes, links and cables for drawing, and `changes.js`,
`additions.js`, `copies.js` and `routes.js` have the single changes. The tests in
`ui/tests/pages` make each edit in every example and compare the models before and after it
with `netlab_model.changes`.

`pages/model/` puts these edits on the screen. The names, units and choices of the fields
come from `/netlab/fields.json`, the catalog of `netlab_model.fields`, so a new field of the
language appears without a change of the page. `editing/steps.js` has the fields of the
recipe steps, and a test compares them with the parameters of NetLab-TopoGen.

A file over 2 MiB comes from `/api/v1/source` with its size and without its text. The page
then shows `large.js` in place of the editor. It checks the saved file through
`/api/v1/preview/file` and runs it at that revision, and the draft refuses an edit.

After each change `check.js` sends the text to `/api/v1/preview/drawing`, which builds one
row, up to the step `upto` if it is given. The answer has the drawing, the rows of the study
and the `warnings`, each with its place in the text. The last accepted drawing stays while a
text is refused. `/api/v1/preview/row` then builds the other rows one at a time. The answer
for a row has its `warnings`, its optics as `fabric_optics` for the panel of the step
`equipment`, the `report_issues` of the study report and, if the request sets
`metric_choices`, the metrics that the row can have. The page sets it for the displayed row
when the drawing was built only up to a step. The page asks for the first 40 rows, or for
all while the step `equipment` is open, whose panel lists the optics of every variant. This
is a reading in the background: any other request stops it, and the page asks again.
`/api/v1/preview/changes` lists what the draft changes in its file. The libraries and
results that a model is read with are chosen by the person, and the address keeps them as
`libraries` and `results`.

A step `geography_from_census` takes longer than a check may, so no check begins it. The
checks get the folder of the steps that were built before as `reuse` of `netlab.preview`,
which then refuses a map that is not there with the rule `explicit-build`. The page shows
this as **Build the map** and not as an error, and `building.js` asks
`/api/v1/preview/build` for it. `_step_build.py` runs one such build at a time, with its own
limit of time and memory, and says at `/preview/build/state` which step it has reached.
The folder is kept until the workspace is closed. A check links its files into a folder of
its own, so that it adds nothing to them. A run does not use the folder: it builds the map
again, so that its record shows all of its steps.

### Map

`map/map.js` draws a network for every page, on a map in Web Mercator or as a diagram:

```js
const map = createMap(host, { view, layers, onSelect, onOpen, onLayer });
map.show({ down, loads, nodes, path });
map.select({ kind: "wire", address: ["up", "a", "b"] });
```

`view` is the answer of `netlab.views.topology_view`, and every object is named by its
address there: `{ kind: "node" | "wire" | "physical", address }`. The network is placed
once. `show` puts a state on top of it, such as a case or a moment of a run, and never
moves or zooms the drawing; `map/state.js` describes what a state has. A load that the
state leaves out is drawn as unknown. `select` marks an object, `open` goes into a place or
a family of nodes, `layer` chooses the coloring, and `diagram` leaves the map. What a
person does comes back through `onSelect`, `onOpen` and `onLayer`, and the page keeps it in
its address. `overlays` hides cables or links and lifts the links above the cables.
`replace` shows another version of the network, and with `edit` a line can be
pulled from one node to another.

`map/network.js` reads the view into places, cables, nodes and links, which
`editing/levels.js` groups into what is drawn at once. `map/layers.js` has the colorings:
a new one is an entry in its list. `map/geo.js` has the projection, the shortest line
between two places and the outline that `netlab.views.world_outline` gives.
`map/cities.json` has the cities and airports that the
search finds. `dev/build_cities.py` makes it, and `ui/cities/LICENSE.txt` names the
sources.
