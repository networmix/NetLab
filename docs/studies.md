# Studies in Python

A study runs one model per row and compares variants to a baseline. Use a
[common failure law](failure_law.md) if the variants need to be compared on
the same failure-rate scale. Describe each row with a `ModelJob` and
coordinates such as `design` and `seed`. Call
`readings(report)` before building or running any rows. It checks the report
and returns the reading options to pass to every job.
Save each example as a Python script and run it so the spawned workers
can import it.

Name every metric and claim before running the rows. Records keep the metric
versions they ran for, and `measure` and `compare` refuse a report that asks
for others.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from netlab import compare, readings
from netlab.jobs import ModelJob, run_jobs


if __name__ == "__main__":
    report = {
        "metrics": ["delivered"],
        "placement": "placed",
        "axis": "capacity",
        "baseline": 5,
        "claims": {
            "more": {"variant": 10, "metric": "delivered", "normalization": "ratio"},
        },
        "family": ["more"],
        "significance": 0.05,
    }
    settings = readings(report)
    with TemporaryDirectory() as output:
        rows = [
            ModelJob(
                str(capacity),
                {
                    "units": {"resolution": 1},
                    "network": {
                        "nodes": {"A": {}, "B": {}},
                        "links": {"ab": {"ends": ["A", "B"], "capacity": capacity}},
                    },
                    "domains": {"net": {"nodes": "**", "forwarding": {
                        "routing": "centralized_te",
                        "admission": "controlled",
                        "source_allocation": "optimized",
                    }}},
                    "demands": {"d": {"source": "A", "destination": "B", "rate": 10}},
                    "questions": {"placed": {"type": "placement", "demands": "d"}},
                },
                Path(output) / f"{capacity}.json",
                names=("placed",),
                coordinates={"capacity": capacity},
                workers=1,
                **settings,
            )
            for capacity in (5, 10)
        ]
        result = compare(rows, run_jobs(rows), report=report)
        print(result["claims"]["more"]["estimate"])  # 2.0
```

The `axis` is the coordinate allowed to differ. Here it is `capacity`. In a
design study with `axis="design"`, `seed` and any other coordinates must all
match. Each variant needs a counterpart for every baseline row. A missing
or duplicate row is an error. Worker completion order does not affect pairing.

## Read one row

`measure(record, report=report)` reads the report's metrics from one published
record: the mapping `run_jobs` returns for a row, or the row's JSON file as
parsed by `json.loads`. It runs nothing. A report that only reads names its
metrics and what they require. `axis`, `baseline`, `claims`, `family`,
`significance` and `shared_through` belong to a comparison: name `axis` and
`baseline` together, and the other four only with them.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from netlab import measure, readings
from netlab.jobs import ModelJob, run_jobs


if __name__ == "__main__":
    report = {
        "metrics": ["delivered", "alpha_star"],
        "placement": "placed",
        "max_scale": "most",
    }
    with TemporaryDirectory() as output:
        job = ModelJob(
            "row",
            {
                "units": {"resolution": 1},
                "network": {
                    "nodes": {"A": {}, "B": {}},
                    "links": {"ab": {"ends": ["A", "B"], "capacity": 5}},
                },
                "domains": {"net": {"nodes": "**", "forwarding": {
                    "routing": "centralized_te",
                    "admission": "controlled",
                    "source_allocation": "optimized",
                }}},
                "demands": {"d": {"source": "A", "destination": "B", "rate": 10}},
                "questions": {
                    "placed": {"type": "placement", "demands": "d"},
                    "most": {"type": "max_scale", "resolution": 0.01, "demands": "d"},
                },
            },
            Path(output) / "row.json",
            workers=1,
            **readings(report),
        )
        record = run_jobs([job])["row"]
    values = measure(record, report=report)
    # The link carries 5 of the 10 Gb/s; the whole demand fits at scale 1/2.
    print(values["delivered"]["value"]["amount"], values["alpha_star"]["value"])  # 5 1/2
```

Each metric has status `established` with a `value`, or
`not established` with a `reason`. Metrics follow the report's order. What
the run did not yield is not established: a row that timed out, a question
the runner refused or could not answer, a search that did not converge. An
input that is not this report's run is an error that names it: an invalid
report, a record that is not a `netlab-run/2` record or has no run status, or
a completed record run with other readings or for other metric versions. A
completed record must
then pass the record check that every reading of `netlab.metrics.model` runs
first; a record it refuses, such as one whose readings changed without their
digest, is an error that names the record and the check's reason. A missing or
damaged field that the record check does not cover affects only the metrics
that read it. `measure` reads all of the report's metrics; pick the one you
need from the result.

## What a report can read

| Metric | What to name in the report | Reading |
|---|---|---|
| `delivered` | `placement` question | Healthy delivered quantity and its rate unit |
| `alpha_star` | `max_scale` question, and `max_scale_study` when the question has several studies | Scale of the healthy case where its search stopped at the question's `resolution`; not established when no scale fits, when every multiple fits (stop `unbounded`), or when the search stopped at `up_to` or at the offer range, where the scale is only a lower bound |
| `bac` | `placement` question, `failure_study`, and `bw_levels` | Event availability curve, its floating-point area and bandwidth shares, with the healthy delivery and unit. For the exact area, use [`placement_bandwidth`](../metrics.md#verdicts-in-a-model-study). |
| `cost_power` | `placement` question, `failure_study`, and `reliable_bw_level` | CAPEX and power per unit of healthy delivery and per unit of reliable delivery, in the row's rate unit; the value records that unit and the report's BW probability for reliable delivery |
| `latency_stretch` | `placement` question, and `failure_study` when the question has several studies | Stretch of delivered units against each placement row's least path cost in the healthy network, for the healthy case and as a weighted median over the study's cases; the value names this reference as `reference: least_healthy_path_cost` |

Use the model's question names in `ModelJob.names`, or leave it empty to run
all questions. Name the failure population as recorded under the placement
question. When the placement question has several studies, every reading of
it, the healthy ones too, needs `failure_study`: a record whose question has
studies `cut` and `drawn` and a report without `failure_study` is an error
that names both. A name that studies in several maintenance states share is
an error too. A maximum-scale question with several studies needs its own
`max_scale_study`; `failure_study` names only the placement's. Each name
reaches every check that reads its question. Every question named in the report must be present in a completed
record. The curve counts actual draws, including any healthy draws, but does
not add the healthy reference to the sample. With `bw_levels=[0.99, 0.999]`,
the claim names are `bac.bw_at_99` and `bac.bw_at_99_9`. The curve's area is
`bac.area`. Cost and power claim names are
`cost_power.cost_per_healthy_delivery`, `cost_power.power_per_healthy_delivery`,
`cost_power.cost_per_reliable_delivery`, and
`cost_power.power_per_reliable_delivery`. For example, set
`reliable_bw_level=0.99` to use BW@99 for the reliable rates. When no
delivery is reliable at that level, the reliable rates are infinite and the
reading's reason says so, for example "no reliable delivery at level 0.99";
a claim on them has no value for that row and names the reason. The equipment
totals must be the exact nonnegative numbers the worker writes; anything else,
a boolean for example, leaves `cost_power` not established with a reason that
names the field.

A latency claim names one phase and one statistic:
`latency_stretch.healthy_<s>` or `latency_stretch.failure_<s>`, where `<s>`
is `p50`, `p95`, `p99`, `WES`, `SLO_1_2`, `SLO_1_5` or `best_path_share`.
For example, `latency_stretch.failure_p99` is the weighted median of each
case's p99. `readings` turns on the `cost_distribution` and `reference_cost`
outputs for it; [metrics.md](../metrics.md#latency-in-a-model-study)
defines the statistics. The reference is the shortest path the healthy
network can forward. The reference honours transit restrictions and demand
exclusions. It ignores failures and drains. For example, in a diamond where A–B–D costs 2 and A–C–D
costs 3, a domain that bars transit through B makes the reference 3, and
traffic on A–C–D has p99 1. When no weighted case delivers traffic, the
`failure_<s>` values are `null`, with the reason "No weighted case of the
study delivers traffic", and their claims have no reading, while the
healthy values stay. A study under a soft drain is not established. Job
outputs apply to static questions. NetLab requests `reference_cost` only
for computed placements. Forwarding replay refuses `cost_distribution`,
so run replay questions in rows without latency.

The report may name additional engine readings in `outputs`. Use a list
of names, for example `report["outputs"] = ["edge_flows"]`, before calling
`readings(report)`. Read them in the job records. This
does not enable a metric whose required engine reading is unavailable.

## Pairing and results

For recipes with gravity or hose traffic, install
`netlab-topogen[geography]` as described in the [command-line
guide](cli.md#build-and-run-generated-models).

Reuse shared recipe results through ordinary Python variables. For example,
pass the sized model a TopoGen recipe returned to each design's recipe with
`start=sized`. Each design starts from that same immutable model.
Concatenate TopoGen's common, per-seed and per-row step records
in execution order and set `ModelJob.build_steps` on each row. The last step
must produce the exact model the job runs. If a separate step adds model
questions, include that step in the trace. Jobs built with `run_pipeline`
already have a trace and cannot also supply `build_steps`.

Set `shared_through="sizing"` to require matching step names and output
digests through sizing, inclusive. Later steps may differ. Comparison refuses
missing or different shared evidence for completed pairs. A row that did not
complete stays in its planned pair but contributes no metric. A completed
record with prebuilt steps must also match its planned row's trace.
Prebuilt traces can establish the
shared prefix, but cannot authorize answer reuse because they lack the
producer's installation record.

`compare` needs the report's `axis` and `baseline`. It checks every record
as `measure` does before reading any row. `check_row(row, record)` compares
the name and coordinates for every row. For completed rows it also checks
the model and any declared build steps. NetLab-Model writes the
row's model, and the record must have run that document; a record left from
an earlier version of the row's model is an error that names it. The check
reads only the plan's row, whatever else the record carries: a record built
by a recipe belongs to a row whose model is the recipe's output, and a
declared step's parameters compare in type and value at every level, so
`True`, `1` and `1.0` differ, and so do the keys `1` and `"1"`. Declared
parameters need text keys, as the record's JSON writes them; a row with any
other key is refused before it runs. Matching shared steps alone cannot
establish that a record belongs to a planned row.

`compare` returns each row's measurements as in `measure`, the baseline
and variant job names in each pair, and the named claims. A row reading that is not established
gives a reason instead of a number. An established reading can also carry a
`reason` for missing failure statistics or infinite reliable rates.

A claim selects one scalar and variant. Use
`ratio` to compare against one or `difference` to compare against zero.
`log_ratio` tests the logarithms of positive ratios. Name the Holm family by
listing all claims, or choose `per_metric`. Name the significance level of
the claims, a number between 0 and 1 such as `0.05`, as `significance`; each
claim's result records it. Leave `claims`, `family` and `significance` out of
a report with no claims. All answers used by a claim must
use the same rate unit, even for shares, scales or stretch. `compare`
checks units before reading values and names conflicting rows and units.
A row without an answer contributes no unit or metric value.
Without enough complete pairs there is no p-value.
Equivalence needs a positive `equivalence_margin`, not just a failure to
show a difference.
