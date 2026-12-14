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

from netlab import ModelJob, check_row, compare, read_run, readings, run_jobs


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
        batch = run_jobs(rows)
        reopened = read_run(rows[0].output)
        check_row(batch.plan[0], reopened)
        result = compare(batch.plan, batch, report=report)
        print(result["claims"]["more"]["estimate"])  # 2.0
```

The `axis` is the coordinate allowed to differ. Here it is `capacity`. In a
design study with `axis="design"`, `seed` and any other coordinates must all
match. Each variant needs a counterpart for every baseline row. A missing
or duplicate row is an error. Worker completion order does not affect pairing.

## Read one row

`measure(result, report=report)` reads the report's metrics from one
published `Run`. Get it from `batch[row]` or open a file with
`read_run(path)`. A report that only reads names its
metrics and what they require. `axis`, `baseline`, `claims`, `family`,
`significance` and `shared_through` belong to a comparison: name `axis` and
`baseline` together, and the other four only with them.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from netlab import ModelJob, measure, read_run, readings, run_jobs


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
        run_jobs([job])
        values = measure(read_run(job.output), report=report)
    # The link carries 5 of the 10 Gb/s; the whole demand fits at scale 1/2.
    print(values["delivered"]["value"]["amount"], values["alpha_star"]["value"])  # 5 1/2
```

Each metric has status `established` with a `value`, or
`not established` with a `reason`. Metrics follow the report's order. What
the run did not yield is not established, for example when a row timed out,
a prerequisite was missing or a search reached only a lower bound.
Independent metrics can still be established from a valid run. `measure`
rejects a completed run made with different readings or metric versions.
`read_run` validates the whole record, including answers the report does
not select. A structurally invalid record raises `ValueError` before any
metrics can be read.

## What a report can read

| Metric | What to name in the report | Reading |
|---|---|---|
| `delivered` | `placement` question | Healthy delivered quantity and its rate unit |
| `alpha_star` | `max_scale` question, and `max_scale_study` when the question has several studies | Scale of the healthy case where its search stopped at the question's `resolution`; not established when no scale fits, when every multiple fits (stop `unbounded`), or when the search stopped at `up_to` or at the offer range, where the scale is only a lower bound |
| `bac` | `placement` question, `failure_study`, and `bw_levels` | Event availability curve, its floating-point area and bandwidth shares, with the healthy delivery and unit. For the exact area, use [`placement_bandwidth`](../metrics.md#verdicts-in-a-model-study). |
| `cost_power` | `placement` question, `failure_study`, and `reliable_bw_level` | CAPEX and power per unit of healthy delivery and per unit of reliable delivery, in the row's rate unit; the value records that unit and the report's BW probability for reliable delivery |
| `latency_stretch` | `placement` question, and `failure_study` when the question has several studies | Stretch of delivered units against each placement row's least path cost in the healthy network, for the healthy case and as a weighted median over the study's cases; the value names this reference as `reference: least_healthy_path_cost` |

Use the model's [question selectors](python.md#select-questions) in
`ModelJob.names` and in the report. Leave the job's selection empty to run
all questions. For an answered question, the report checks that the choice
selects exactly one study from the answer. `bac` and `cost_power` always
require `failure_study`. For other readings, you can omit the study name
if the answer has only one study. With several placement studies, every
reading needs `failure_study`, including healthy readings. With several maximum-scale
studies, use `max_scale_study`. A name shared across maintenance states is
ambiguous. Inspect individual cases by `study`, `state` and `index` when
you need those states separately.

If a question was refused or has missing inputs, the report checks that any
named study is a failure set or policy in the model and that the question
specifies failures. Exact study membership requires an answer. If those
checks pass, the reading stays `not established` with the question's reason.

Every question named in the report must be present in a completed run.
The curve counts actual draws, including any healthy draws, but does
not add the healthy reference to the sample. With `bw_levels=[0.99, 0.999]`,
the claim names are `bac.bw_at_99` and `bac.bw_at_99_9`. The curve's area is
`bac.area`. Cost and power claim names are
`cost_power.cost_per_healthy_delivery`, `cost_power.power_per_healthy_delivery`,
`cost_power.cost_per_reliable_delivery`, and
`cost_power.power_per_reliable_delivery`. For example, set
`reliable_bw_level=0.99` to use BW@99 for the reliable rates. When no
delivery is reliable at that level, the reliable rates are infinite and the
reading's reason says so, for example "no reliable delivery at level 0.99";
a claim on them has no value for that row and names the reason. A completed
run must first match the report's readings, including `price_equipment=True`
for `cost_power`. If a matching run lacks priced equipment totals,
`cost_power` is `not established` with a reason, and other metrics can
still be established.
When equipment totals are present, `read_run` requires both values as strings
representing exact nonnegative numbers. For example, a JSON boolean
`true` at `provenance.equipment_totals.capex` raises `ValueError` that
names the field and rejects the whole record.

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

The report may request additional engine readings through `ngraph.Outputs`.
For example, set `report["outputs"] = Outputs(edge_flows=True)` before
calling `readings(report)`. Use the outcome's `evidence` to inspect the
published diagnostic detail.

## Pairing and results

For recipes with gravity or hose traffic, install
`netlab-topogen[geography]` as described in the [command-line
guide](cli.md#build-and-run-generated-models).

Use `compare(batch.plan, batch, report=report)` to check and compare the
rows from one batch. The report names the `axis` and `baseline`. The
plan records what each job was expected to run. For a recipe, NetLab
retains the effective model, ordered step trace and build inputs in
`batch.plan` before solving.

For generated or prebuilt pairs, set `shared_through=None` when the
variants share the starting model and may diverge at the first step.
Use a step name, such as `shared_through="sizing"`, to also require matching
step names and output digests through that step, inclusive. Each side
must contain the named step exactly once. Leave the field out of a
comparison of plain jobs. A completed generated row paired with a plain
row cannot establish shared build evidence.

The [two-site experiment](../experiments/two_site/study.py) starts with
two WAN links and gives each variant a different capacity in the first
recipe step. A single cut leaves 10 or 20 Gb/s of the 30 Gb/s offer.
The comparison uses their common start. Requiring a common `wan` step
would fail because its outputs differ. Run this example from the
repository root so Python can import the experiment.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.two_site.study import run_experiment
from netlab import compare, read_run

if __name__ == "__main__":
    report = {
        "metrics": ["delivered"],
        "placement": "fit",
        "failure_study": "one-wan",
        "axis": "wan",
        "baseline": 10,
        "shared_through": None,
    }
    with TemporaryDirectory() as output:
        batch = run_experiment(Path(output))
        plan = batch.plan
        reopened = {job.row: read_run(job.output) for job in plan}
        result = compare(plan, reopened, report=report)
        print(*(result["rows"][job.row]["delivered"]["value"]["amount"] for job in plan))
```

The example prints `10 20`. Both healthy routes prefer the direct WAN
link. When that link fails the other can carry the same amount.

For later comparisons, keep the effective jobs' documents, build traces,
build input facts, coordinates and settings separately from the result
files. Keep the original paths and bytes for file inputs. Reconstruct the
plan from those saved job inputs. Opening a result needs only the result
file. Checking that it belongs to a plan also checks the independently
supplied inputs.

`check_row(job, result)` binds the row name and typed coordinates.
For a completed row it also checks the effective model, selected
questions, readings, settings, metric versions, build trace and input
identity. A different same-name table, a changed source file at the
same path or a copy at a different path fails the check. It compares
external sources in order, even empty mappings and unused tables.
Trace parameters compare by type and value, so `True`, `1` and `1.0`
differ. Matching a shared prefix is an additional comparison check.

For jobs built before submission, pass the ordered trace in
`build_steps` and any verified file facts in `build_input_files`. The
last step must produce the exact model the job runs. These jobs can
establish shared build evidence. A prebuilt trace alone does not
establish an installation identity for reuse.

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
