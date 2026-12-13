# Time runs

NetLab sends `loss_over_time` questions to NetLab-Sim and static questions to
NetGraph. Install time support with `python -m pip install 'netlab[sim]'`.
Without NetLab-Sim, selecting a time question gives a refusal before any
question runs, with the source location and the install command.
You can still select static questions from the same model.

The [outage example](../tests/data/models/timed_outage.yaml) runs from the repository root.

```bash
netlab run tests/data/models/timed_outage.yaml --question timed --output-dir build/time
```

The command writes `build/time/timed_outage.run.json` through the same job path
as Python's `run_jobs`. Repeat `--question` to select more than one question.
Without a selection, the model supplies the question order. An unanswered
question or a time run that does not cover its requested window is published
with its reason and makes the command exit unsuccessfully.
To answer time questions across several files, pass a directory of models to
[`netlab run`](../README.md#run-and-build-models-from-the-command-line).

Use the Python API to work with the answer without writing a file.

```python
from fractions import Fraction
from importlib.metadata import version

from netlab_model import project_answers, read_model
from netlab_sim.frontend import Outputs

from netlab.metrics.time import time_metrics
from netlab.simulation import run_model

model = read_model("tests/data/models/timed_outage.yaml")
record = run_model(
    model, names=("timed",), time_outputs=Outputs(delivery=True, tables_at=(Fraction(1, 2), 3))
)
(question,) = record.questions
document = project_answers(
    model, (question.answer,), versions={"netlab-sim": version("netlab-sim")}
)
(metrics,) = time_metrics(document)["timed"]
assert (metrics.worst_loss, metrics.weighted_loss, metrics.largest_convergence) == (4, 4, 3)
```

The offer is 2 Gb/s and the outage covers `[1, 3)`, so the loss is 4 Gb.
Delivery is stable again at 3 s. `time_outputs` requests optional delivery
intervals and post-event forwarding captures. Offsets use the model's time
unit. Use `Fraction` for an exact fractional offset. Pass the same setting as
`ModelJob.time_outputs` to publish those readings from a worker.

`time_metrics` takes the whole answers document, has NetLab-Model check it,
and returns each `loss_over_time` question's metrics, one per study in study
order. A document that NetLab-Model refuses is an error at its place: a run
whose covered-period loss rows are missing is refused.
`worst_loss` is the maximum total loss for
a full window. `weighted_loss` uses exact case chances or the share of draws
represented by each run. A zero-weight control stays in the evidence
and contributes nothing. With no positive weight all three metrics are
`None`. If a participating run stops early, both loss metrics are
unestablished. `largest_convergence` is the largest start of a certified
stable interval, and is unestablished if any participating run lacks one.
A full window without certified convergence still establishes its loss.
`None` represents an unestablished metric. Loss uses the recorded rate unit
times the time unit, and convergence uses the time unit.

In the job record, a `loss_over_time` observation contains the attached
NetLab-Model answer document in `document` and a parallel `time_metrics` list
in study order. Each run's `case` comes from the model's plan. Its `causes`
list the study's picks and any fixed outages active at time zero, including
in a control run. `down`, `drop` and `circuits` record their joint effects.
Later outages appear only in the event journal. An outage start or end
event carries `cause: {cause: {failure, effect, element}, interval}`.
Exact fractions are stored as rational text. Successful
captures are indexed in `provenance.time_captures` with their run context,
time, producer, case and content digest. A record with a timed answer names
the version of its time metrics in `provenance.time_metrics_version`;
`provenance.metrics` keeps only the metric versions the row was run for, so a
study reads a record with static and timed answers like one with static
answers only. A row's `metrics` may name `time_metrics` only with the version
NetLab computes; another version is refused before the row runs, rule
`process-input`. An early stop keeps its coverage and
diagnostic in the answer, but cannot be reused as a complete record.

## Maintenance gates

A plan's `gate` names a group of static questions with bounds. For each
candidate, NetLab asks those questions on the current failures and drains,
including earlier admissions at that instant and the candidate's drain.
A violated bound makes the task wait and records the violating cases.
A refused question stops the run and records the reason and the window
covered up to that decision.

```bash
netlab run tests/data/models/gated_upgrade.yaml --question timed --output-dir build/time
```

In this example, three 10 Gb/s paths carry an 8 Gb/s offer. The gate checks
that the traffic can still be carried after one more link cut. It admits B
at 0 s, then C at 60 s and E at 120 s. Gold loses no traffic. Without the gate,
all three drains would start at 0 s and the 60 s outage would lose 480 Gb.

## Repeat a drawn time question with several seeds

```bash
netlab run tests/data/models/drawn_time.yaml --seeds 3 4 --output-dir build/time
```

The command writes `drawn_time__seed3.run.json` and `drawn_time__seed4.run.json`.
Each row's model is the authored model with the `seed` of the selected drawn
time questions rewritten by NetLab-Model's `model.with_seed(question, seed)`,
so the record's model document states the seed it drew with, and that document
alone repeats the row. Exact and static questions, and a gate question a plan
asks, keep the seed their model writes. Each row's coordinates are
`{seed: 3}` and `{seed: 4}`. The command refuses a selection without a drawn
time question. Each drawn answer records its seed and iteration count.
The `--seeds` option requires distinct nonnegative integers and a single
model file. With a directory or with
`netlab build` it is a usage error (exit 2), and no records are written.
To vary seeds across a batch, write each seed in its own model; with
`netlab build`, in each recipe's starting model.

In Python, make each row's model with `model.with_seed(question, seed)` and
give the job `netlab_model.model_document(seeded)` as its model, with a distinct
row name, output path and `coordinates={"seed": seed}`, as `netlab run --seeds`
does, then submit them together to `run_jobs`.
