# Run NetLab models in Python

Use `run` to answer questions in the current Python process, `run_jobs`
to publish independent rows, and `read_run` to open a published file.
All three let you read the same answer by question name. Run the examples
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
`ValueError`. A valid question absent from the run, or a lookup on a run
without an effective model, raises `KeyError`.

### Read outcomes and cases

Check `outcome.status` before reading measurements. An `answered`
outcome can have a `held` or `violated` `verdict`. A `refused`
outcome has `issues` with rules, messages and source locations when
available. A `not_answered` outcome names its `missing_inputs`, such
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

Use `case.study` and `case.state` before selecting `case.index`. The
same failure study may run under different maintenance states. For
example, a plan `upgrade` that drains only B has state
`(("upgrade", "nodes", "B"),)`. In a diamond with a 5 Gb/s branch through
C, a cut of `bd` leaves 5 Gb/s with B drained and zero with C drained. A report
that requires one study rejects a name shared by both states.
`case.causes` identifies the failures, effects and affected elements.
Read `case.weight` with `case.weight_kind`. The weight is a `Fraction`
probability for `"chance"` or an integer draw count for `"occurrences"`.

### Set execution options

Pass external forwarding tables as NetLab-Model `Results` in `results=`
and set the NetGraph thread budget with `workers=`. For static diagnostics
pass `ngraph.Outputs`, for example `Outputs(loads=True)` for link loads.
For a computed placement, `case.loads` gives physical rates keyed first by
`(kind, address)` of the scope and then by `(link, sender, receiver)`
of the wire. The receiver is `None` when the link and sender identify
the direction.
For time questions use `netlab_sim.frontend.Outputs` as `time_outputs`.
Omit either setting to use its defaults. The local outcome's `answer`
holds the attached model answer, including native diagnostics where supplied.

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
row's solver. A row's `timeout` and the batch's `build_timeout` set
separate wall-clock limits in seconds, starting when each task begins.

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
publishes each finalized row atomically while other jobs run. Retry by
submitting the rows you want to replace.

A job accepts a model document mapping or a `Path`. Supply external
forwarding sources in `results` as paths or result documents. Use `recipe`
to build with TopoGen first, as in the
[two-site study](../experiments/two_site/study.py). `run_jobs` uses the
built-in steps by default. Pass `steps` for a custom registry. Use the
independent effective jobs in `batch.plan` for
[strict comparisons](studies.md#pairing-and-results).

Job options use the same typed output selections. Set
`price_equipment=True` to publish CAPEX and operating watts. Use
`Outputs(reference_cost=True)` for the least cost of each computed
placement's healthy paths under the transit rules and exclusions.
A static flag unsupported in job records refuses the row. A supported
flag can still fail for one question. For example, `loads` on a
maximum-scale search produces `unpublishable-output` in a job. A
placement that needs the refused scale becomes `not_answered`, while
an independent placement can still answer. Use
`Outputs(edge_flows=True)` to publish the search's best-placement
flows. Kept forwarding refuses `cost_distribution` with `engine-refused`.

`read_run` checks the whole file and opens it without solving or reading
the original inputs. Use the outcome's `evidence` for published diagnostic
detail, such as the scale probe history. For ordinary rates and verdicts,
read the named outcome and its cases. See
[run records](../dev/ARCHITECTURE.md#run-records) for provenance and reuse.
