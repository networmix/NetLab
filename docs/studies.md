# Studies in Python

A study runs one model per row and compares variants to a baseline. Use a
[common failure law](failure_law.md) if the variants need to be compared on
the same failure-rate scale. Describe each row with a `ModelJob` and
coordinates such as `design` and `seed`. To test claims, call
`readings(report)` before building or running any rows. It checks the report
and returns the reading options to pass to every job.
Save each example as a Python script and run it so the spawned workers
can import it.

Name every claim and its metrics before running the rows, by passing the
report to `run_jobs`. Its [study plan](study_plan.md) keeps what was declared,
and you can save it, reopen it and pass it to another client. Records keep the
metric versions they ran for. A metric chosen later can still be read from any
record that holds its data. Without a plan, `compare` describes the rows and
marks claims `post_hoc`.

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
                Path(output).resolve() / f"{capacity}.json",
                names=("placed",),
                coordinates={"capacity": capacity},
                workers=1,
                **settings,
            )
            for capacity in (5, 10)
        ]
        batch = run_jobs(rows, report=report)
        reopened = read_run(rows[0].output)
        check_row(rows[0], reopened)
        assert batch.study is not None
        result = compare(batch.study, batch)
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
metrics and what they require. `axis`, `baseline`, `claims`, `family` and
`shared_through` belong to a comparison: name `axis` and `baseline` together,
and the other three only with them. `significance` also sets the interval of
the shares of draws, so any report can name it.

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
            Path(output).resolve() / "row.json",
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
Independent metrics can still be established from a valid run.

`measure` reads any completed record, including one from `netlab run` that
named no metrics. A value whose metric version the run did not name carries
`post_hoc: True`. Only data that the solver drops unless asked has to be requested
before the run: the path costs of `latency_stretch`, and the outputs and time
outputs that the report itself lists. Without path costs `latency_stretch`
is not established and its reason names the missing outputs. A listed output
that the record does not hold raises `ValueError` with its name.
Pass `readings(report)` to the job to keep all of them.

On a live `run`, `measure` previews every metric except `latency_stretch`,
without claiming versions. Formal comparison and `check_row` require
checked publications.
`read_run` validates the whole record, including answers the report does
not select. A structurally invalid record raises `ValueError` before any
metrics can be read.

## What a report can read

| Metric | What to name in the report | Reading |
|---|---|---|
| `delivered` | `placement` question | Healthy delivered quantity and its rate unit |
| `alpha_star` | `max_scale` question, and `max_scale_study` when the question has several studies | Scale of the healthy case where its search stopped at the question's `resolution`; not established when no scale fits, when every multiple fits (stop `unbounded`), or when the search stopped at `up_to` or at the offer range, where the scale is only a lower bound |
| `bac` | `placement` question, `failure_study`, and `bw_levels` | Event availability curve, exact area and bandwidth shares, with the healthy delivery and unit. Not established for [drawn demand](uncertain_demand.md#what-the-lines-say). |
| `draw_losses` | `placement` question with `iterations`, `failure_study` when it has several studies, and `bw_levels` for the demand satisfied at these levels | [How often and how much the draws lose](uncertain_demand.md): `loss_probability`, `lost_volume_ratio`, `violation_rate` and `satisfied_at_…`, with all of them by `priority` and by limit in the value |
| `cost_power` | `placement` question, `failure_study`, and `reliable_bw_level` | CAPEX and power per unit of healthy delivery and per unit of reliable delivery, in the row's rate unit; the value records that unit and the report's BW probability for reliable delivery |
| `latency_stretch` | `placement` question, and `failure_study` when the question has several studies | Stretch of delivered units against each placement row's least path cost in the healthy network, for the healthy case and as a weighted median over the study's cases; the value names this reference as `reference: least_healthy_path_cost` |
| `time_metrics` | `loss_over_time` question, and `time_study` when the question has several studies | Worst and weighted loss and the largest certified stability start. See the [time readings](time_runs.md). |
| `campaigns` | `loss_over_time` question, `time_study` when the question has several studies, `campaign` when it has several campaigns, and `campaign_field` when they set several fields | How the runs of a study ended for one campaign, how many targets it affected, and how long its versions were mixed |
| `maintenance` | `loss_over_time` question, `time_study` when the question has several studies, and `maintenance_plan` when it has several plans | What the work of one plan came to and how long it waited |
| `health` | `loss_over_time` question, `time_study` when the question has several studies, and `health_policy` when it has several policies | How many groups broke one policy and for how long |
| `finish_by` | `loss_over_time` question with `finish_by`, and `time_study` when the question has several studies | In what share of the runs the work [ended in time](time_runs.md#ask-whether-the-work-ends-in-time), and how late it was |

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
a claim on them has no value for that row and names the reason. A row run with
`price_equipment=True` keeps its totals in the record. Any other row is priced
from its recorded model by the same rule. If an installed component has no
price, `cost_power` is `not established` and the reason names the missing fact.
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

The report may request additional engine readings through `StaticSelection`.
For example, set `report["outputs"] = StaticSelection(edge_flows=True)` before
calling `readings(report)`. Use the outcome's `evidence` to inspect the
published diagnostic detail.

For time metrics, use
`readings({"metrics": ["time_metrics"], "loss_over_time": "/timed"})`.
Add a `time_outputs` entry with a `TimeSelection` to request delivery
intervals, forwarding captures or link loads. When the report asks for
loads, `measure` and `compare` refuse a record whose loads exceeded the size
limit. Claims can select
`time_metrics.worst_loss`, `time_metrics.weighted_loss` or
`time_metrics.largest_convergence`.

A claim on a campaign, a plan or a policy names one of these readings, for
example `campaigns.mean_affected` or `maintenance.mean_left`. Each run of the study counts with its weight, and
every run must cover its whole window.

| Reading of `campaigns` | Meaning |
|---|---|
| `finished`, `closed` | Share of runs in which the campaign ended so by the end of the window. The other runs were still open |
| `time_to_finish` | Mean time from the start of the campaign to its first finish. It has a value only if every run finished: a mean over the runs that did would favour a campaign that fails often |
| `mean_affected`, `most_affected` | Mean and largest number of different targets that were unhealthy with the values of the campaign |
| `mean_sick` | Mean time in which the campaign was unhealthy |
| `most_values` | Most different values of the field at once in any run |
| `mean_mixed` | Mean time with more than one value of the field at once |

| Reading of `maintenance` | Meaning |
|---|---|
| `mean_done`, `mean_left` | Mean number of tasks that finished, and that did not start or finish by the end of the window. A campaign can give an element several tasks |
| `mean_interrupted` | Mean number of times that a failure ended the work |
| `mean_end` | Mean time at which the last task ended. It has a value only if every run had work of the plan and finished it |
| `mean_waited` | Mean of the waits of all tasks added up: two tasks that wait together for 60 s give 120 s |

| Reading of `finish_by` | Meaning |
|---|---|
| `in_time` | Share of runs whose work was over by the deadline |
| `left` | Share of runs that left work or closed a campaign |
| `mean_late`, `most_late` | Mean and largest time after the deadline, zero for a run in time. They have a value only if `left` is zero |

| Reading of `health` | Meaning |
|---|---|
| `mean_broken` | Mean number of groups that broke the policy at some time |
| `mean_unhealthy` | Mean time in which at least one group broke it |
| `mean_drained` | Mean time in which automation drained at least one group |

`netlab diff` gives the same readings for every campaign, field, plan and policy
without a report.

## Pairing and results

`compare` checks the draws of a pair, and not only their seed. In each draw it
compares the ends, the priority and the exact rate of every demand before
exclusions, and the failures of the equipment that fails in both rows. Where only
the failures are drawn, equal outcomes are one case, so their counts are compared
and not their order. The summary says in how many pairs and draws the demand
differs, and in how many only the longer sample has further draws. The medians stay, and the added mean delivery has no value for such a
pair. `netlab diff` matches the cases by the number of the draw and gives no
change between answers to different demand.

For recipes with gravity or hose traffic, install
`netlab-topogen[geography]` as described in the [command-line
guide](cli.md#build-and-run-generated-models).

Use `compare(batch.plan, batch, report=report)` when you supplied the
ordinary jobs independently and already trust the producer of the
records. Such a comparison is descriptive: it computes the claims of the
report, but nothing shows that they were declared before the run. Each claim
has `post_hoc: True`, and a tested claim has the conclusion `descriptive`. To
draw a conclusion, pass the report to `run_jobs` and compare its
[study plan](study_plan.md), as `compare(batch.study, batch)`.
The check binds the records to those jobs. A record with a
resealed answer can still pass job membership. For handed-off evidence
or a declared study, use the [study plan](study_plan.md) with its report
and publication receipts. Reopening it for comparison requires the
independently retained digest. Pass the whole plan, including refusals.

For generated or prebuilt pairs, set `shared_through=None` when the
variants share the starting model and may diverge at the first step.
Use a step name, such as `shared_through="sizing"`, to also require matching
step names and output digests through that step, inclusive. Each side
must contain the named step exactly once. Leave the field out of a
comparison of plain jobs. A completed generated row paired with a plain
row cannot establish shared build evidence.

When completed rows have identical model documents, `compare` includes
`same_model_rows`, a list of groups of row names in plan order. These
rows still contribute to the comparison.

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
        batch = run_experiment(Path(output).resolve())
        plan = batch.plan
        reopened = {job.row: read_run(job.output) for job in plan}
        result = compare(plan, reopened, report=report)
        print(*(result["rows"][job.row]["delivered"]["value"]["amount"] for job in plan))
```

The example prints `10 20`. Both healthy routes prefer the direct WAN
link. When that link fails the other can carry the same amount.

For later comparisons, [save the declared study](study_plan.md#save-the-study)
and keep its digest separately.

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
and variant job names in each planned pair, and the named claims. A
claim's `n` counts its planned pairs, including any with unusable readings.
A row reading that is not established gives a `reason`. An established
reading can also carry a `reason` for missing failure statistics or
infinite reliable rates. A partly established time metric keeps known
quantities in `value` and uses `None` for missing components. Its
`reasons` mapping explains each missing component.

`summary_view(result, rows=jobs, report=report)` in `netlab.views` reduces a
comparison to the median of each metric by variant and the claims.
With a `placement` in the report, `healthy_loads` of the result has what each
row offers and delivers with nothing failed, even if that case has no weight.
The summary gives them by variant in `healthy_load`, as a range where the rows
of a variant differ. `BAC` and `BW@` of two variants describe one question only
at one load, so `load_comparison` compares the offers pair by pair. When some
pair differs or has no reading, the table says so below:

```text
  median, 1 pair                       1.3     1.6     2.0
  healthy offered and delivered, Gb/s  441000  576000  702000
  BAC                                  0.9899  0.9845  0.9800
  BW@90                                0.9596  0.9448  0.9321
  BAC and BW@: at different offered loads in 2 of 2 pairs: 1.3 441000 Gb/s, 1.6 576000 Gb/s at seed=12
```

A `bac` claim names the loads of its own pairs. An equal total offer does not
show that the demands are equal.

`summary_text` prints it as `netlab compare` does. An unbounded cost or power
rate counts in the median as greater than every number, so the median of 10,
20 and unbounded is 20. When the median itself is unbounded, its `status`
says so. Numbers that you compare, such as the medians in one row or an effect
and its limits, get as many digits as it takes to keep their order. A tested
limit that a float cannot tell from no effect is written as `>1` or `<1`.

### What extra capacity buys

A report with `max_scale` or `placement` also compares each variant with the
baseline of its pair by what the variant adds. The fields are in each pair of
`comparison_view`, in `added_capacity` of the result and, by variant, in
`added_capacity` of the summary:

| Field | Meaning |
|---|---|
| `added_capex` | CAPEX of the variant less that of the baseline. It counts only the equipment that has a price in the model: not fiber, installation or the work of moving lines. |
| `added_limit` | Growth of the maximum scale of the healthy network times the planned demand, for the report's `max_scale` question. |
| `added_mean_delivery` | Growth of the delivery averaged over the weighted outcomes of the failure study, at the planned demand (`scale: 1`). `offered` gives that load. A `reason` beside the value says why it has no price. |
| `capex_per_added_limit`, `capex_per_added_mean_delivery` | `added_capex` over the gain. |
| `reconnected_lines` | Earlier lines that now join another pair of devices between the same two places. Lines count by their devices, not by their names. |

The mean delivery is not `BAC` times the healthy delivery. `BAC` caps each outcome
at the healthy delivery, and a detour can deliver more than the healthy path.

It reads the placement of the report if its scale is 1. Otherwise it reads the
only placement at `scale: 1` with the same failure study, so a study that places
its traffic at the limit needs a question of its own:

```yaml
questions:
  most: {type: max_scale, resolution: 0.01, demands: "**"}
  at_limit: {type: placement, demands: "**", failures: cuts, scale: most}
  at_plan: {type: placement, demands: "**", failures: cuts, scale: 1}
```

A field has the `status` `established` and a `value`, or another `status` and a
`reason`:

| Status | When |
|---|---|
| `not comparable` | The rows differ in some demand, even if the sums agree, in the unit, or in the settings of the question. For the limit also in the grid of the search, for the delivery in the failure law, the number of draws or the seed. |
| `one grid step` | The limit grew by one step of the search. The gain stands, but the true gain can be anywhere from nothing to two steps, so it has no price. |
| `no gain`, `worse` | The gain is zero or negative. It stands without a price. |
| `saves` | The variant costs less. The sum and the gain or loss stand without a price. |
| `no added cost` | The network gains and the priced equipment costs the same. |
| `no prices` | Neither model prices any equipment. The gains and the reconnected lines stand without a price. If the rows also have no gain, the printed table leaves the block out. |
| `no answer` | One of the rows was refused or failed. |
| `not established` | One of the values is missing. The reason names what: a price, a question or its answer. |

A price of the added mean delivery needs one failure law in both rows. The laws are
the same only if everything that the outcomes are drawn from is the same in the two
resolved models:

- the failure record: the modes in their order, with their weights, selections,
  counts, effects and `expand_groups`, and the sets that they name
- the addresses that each selection finds, for a link with its two devices
- the values of `weight_by` for these elements
- all that the domains contain that fail with each of these elements
- the physical elements of both models that fail with it: what it holds, the carriers
  that end in it, the chains that have it as a segment, and a conduit when all the
  carriers in it have failed. For a conduit that loses only some of them, all its
  carriers are compared, since the other failures can take the rest.

Only variables are replaced by their values first. A law with its modes in another
order, or with all weights doubled, draws the same outcomes and still counts as
another law. Use one failure record for all variants.

The law is what breaks and how often. What that takes down is the design: which
lines run over a conduit and where a device stands are not compared. For example, if
a variant moves a line out of a conduit that is cut, the line survives, and the
gain in delivery has a price. A second carrier in the road of a cut one is not such
a case: the road no longer fails with the first, so the failure itself is another one.
The same holds for a cable that ends in another place when a place can fail.

If different elements can fail, the gain in delivery stands without a price and
gives that reason. So a law such as "any one link" has a price only between designs
with the same links, and a design with more devices that can fail has none. A price
across them would mix the added capacity with other failures. The limit does not
depend on failures and keeps its price.

Over several seeds a price is the median of the prices of the pairs that have one.
The summary gives their `count`, the `planned` number and `excluded` by status.
The quotient of two medians would belong to no pair. To compare two variants with
each other, not with the baseline, choose the pair on the
[Study screen](../ui/README.md) or name another baseline.

A claim selects one scalar and variant. Use
`ratio` to compare against one or `difference` to compare against zero.
`log_ratio` tests the logarithms of positive ratios. Name the Holm family by
listing all claims, or choose `per_metric`. Name the significance level of
the claims, a number between 0 and 1 such as `0.05`, as `significance`; each
claim's result records it. Leave `claims` and `family` out of a report with no
claims. All answers used by a claim must
use the same rate unit, even for shares, counts, scales or stretch. `compare`
checks units before reading values and names conflicting rows and units.
Every time claim, including convergence, also requires matching time
units and equal exact horizons. For example, a 2 Gb/s outage on
`[1, 5)` loses 4 over `[0, 3)` and 8 over `[0, 5)` in rate × time
units. You can measure either run on its own. Comparing these windows
as a time claim raises an error naming the claim, rows and windows. Without a
claim, the pair keeps both values and gives no difference.
A row without an answer contributes no unit or metric value.
Comparison against a study plan requires exact declared settings and metric
versions, including the order and types of capture offsets and paired version
`"3"` for claims. A comparison of ordinary rows reads each row as `measure`
does and marks the values of metrics chosen after the run with `post_hoc`.
A record with paired version `"2"` retains that version.
Without enough complete pairs there is no p-value.
Equivalence needs a positive `equivalence_margin`, not just a failure to
show a difference.
