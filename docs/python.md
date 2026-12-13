# Run NetLab models in Python

Use `run_model` to inspect answers in the current Python process.
Use `ModelJob` when you need separate worker processes and published run
records. The examples below use the [model fixtures](../tests/data/README.md)
and run from the NetLab source tree with the
[development environment](development.md) active. Save each example as a
Python script and run it with Python.

## Run a NetLab-Model model in Python

Given a validated NetLab-Model model, `run_model` answers selected
questions and their prerequisites without publishing files.

```python
from netlab_model import read_model

from netlab.simulation import run_model

model = read_model("tests/data/models/placement_diamond.yaml")
record = run_model(model, names=("stale",))
(stale,) = record.questions
print(stale.answer.studies[0].leaf_value("delivered", 1))  # [5]
```

In the example, case 1 cuts one of two equal-cost branches. The installed
forwarding still sends half of the 10-unit offer to that branch, so only 5
arrive. With no `names` selection, NetLab runs all questions in dependency order.
Pass external forwarding tables as `results=` and a NetGraph thread budget
as `workers=`. To retain optional readings, pass a NetGraph `Outputs`
selection, for example `Outputs(cost_distribution=True)` for delivered units
by path cost. A forwarding replay such as `stale` refuses that reading,
because installed forwarding does not expose the final paths.
Placement and recorded replay round available bandwidth down to whole units
of the solver quantum and round offers up. A direction with positive capacity
smaller than one quantum is refused. Choose a finer resolution for that
model. A demand's `exclude` and a `max_flow` question's `exclude` restrict
the paths the solver can use.
For a placement with a measured `max_delay` bound, read the counts with
`Study.delay_within(case)`. The command-line verdict reports whether the
bound held.
A maximum-scale question searches multiples of its `resolution` up to
the optional `up_to` limit. To change a drawn study's `seed`, pass the model returned by
`model.with_seed(question, seed)` to `run_model`. For a `ModelJob`, pass its
document as shown in [Time runs](time_runs.md#repeat-a-drawn-time-question-with-several-seeds).

The in-memory `RunRecord` retains the model, settings, selected outputs,
elapsed time and ordered question records. Each question record has its own
elapsed time and one of three statuses. `answered` carries the attached
answer. `refused` carries the rules, messages and locations supplied by the
module or engine. `not_answered` names missing inputs, such as a prior
answer that was refused. Neither issue interrupts an independent question,
and neither counts as a numeric answer. An invalid question selection keeps
its located refusal on the run record and starts no question.

To answer `loss_over_time`, install the `sim` extra. See [Time runs](time_runs.md)
for the Python and `netlab run` examples, exact time metrics, and published observations.

## Run model jobs in Python

Use `ModelJob` and `run_jobs` to run independent rows in spawned processes.
Each row has its own output path and optional wall-clock limit, measured
from the start of its worker task. A timed-out row records `timeout` and
its reason. Completed rows are published as soon as they are collected,
including while another row is still running. Retry by submitting only
the rows you want to replace.

```python
from pathlib import Path

from netlab.jobs import ModelJob, run_jobs

if __name__ == "__main__":
    job = ModelJob(
        "kept",
        Path("tests/data/models/placement_diamond.yaml"),
        Path("build/kept.run.json"),
        names=("stale",),
        workers=1,
        timeout=10,
    )
    run = run_jobs([job])["kept"]
    # The job embeds the published netlab-answers document.
    (answer,) = run["questions"][0]["observation"]["document"]["answers"]
    cases = answer["result"]["studies"][0]["cases"]
    print([demand["delivered_units"] for demand in cases[1]["demands"]])  # [5]
```

An input can be a model document mapping or a `Path`. To generate variants
before execution, use `netlab.pipeline.run_pipeline` with TopoGen recipes.
The [two-site study](../experiments/two_site/study.py) builds two WAN variants
from one source and publishes their placement and capacity results.
A job record includes the effective model and its inputs. To run that
model again, see
[Repeat a recorded run](../dev/ARCHITECTURE.md#repeat-a-recorded-run).
Set `price_equipment=True` on the `ModelJob` to publish the capital cost
(CAPEX) and power totals for the equipment in the model.
Set `outputs={"reference_cost": True}` on the job to publish NetGraph's
path cost reference for each computed placement. Each row gives the least
cost of a healthy path that obeys transit restrictions and exclusions.
The reference always uses healthy routes before any maintenance changes.

For a scale search, use `outputs={"edge_flows": True}` to read the best
placement's flows. Requesting `loads` for that search reports
`unpublishable-output` at `<outputs>`. Requesting `cost_distribution` for
installed forwarding replay reports `engine-refused` at the question.
NetLab continues answering independent questions.

Each observation embeds a `netlab-answers/2` document. See
[run records](../dev/ARCHITECTURE.md#run-records) for provenance and reuse.
`netlab.metrics.model` reads a record's placement bandwidth, worst scale and
equipment totals. See the [metric reference](../metrics.md).

For several variants or repeats, [write a study in Python](studies.md).
The report selects readings and pairs rows by their coordinates.
