# Studies in Python

A study runs one model for each row and compares the variants of a design with a
baseline. Each row is a `ModelJob` with coordinates, such as `design` and `seed`, that
say which variant it is and what else varies. A report says what to read from the rows
and how to compare them. If the variants have different equipment, give them a [common
failure law](failure_law.md) first, so that their failures are on one scale.

To test a claim, declare it before you run the rows: pass the report to `run_jobs`,
which returns a [study plan](study_plan.md) with everything that was declared. You can
save the plan, reopen it and give it to someone else. Without a plan, `compare` only
describes the rows and marks the claims `post_hoc`. A metric that you think of later can
still be read from any record that holds its data.

The example below compares a link of 10 Gb/s with one of 5 Gb/s. `readings(report)`
checks the report and returns the options that every job needs for it, so call it before
you build the jobs. Save each example on this page as a Python script and run it that
way, because the worker processes import it.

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

## Read one row

`measure(result, report=report)` reads the metrics of a report from one `Run`, taken
from the batch or opened with `read_run(path)`. Such a report needs only the metrics and
the questions that they read. The fields `axis` and `baseline` belong to a comparison
and are named together, and `claims`, `family` and `shared_through` need both of them.
`significance` can be in any report, because it also sets the interval of the shares of
draws.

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

The result has an entry for each metric, in the order of the report. Its status is
`established`, with a `value`, or `not established`, with a `reason`: the row timed out,
the question was refused, or a search reached only a lower bound. One missing metric
does not affect the others.

`measure` reads any completed record, including one from `netlab run` that named no
metrics. A value whose metric the run did not name is marked `post_hoc: True`. Some data
is dropped by the solver unless you ask for it before the run: the path costs of
`latency_stretch`, and the outputs and time outputs that the report itself lists.
Without its path costs, `latency_stretch` is not established and the reason names the
missing outputs. If the record lacks an output that the report lists, `measure` raises
`ValueError`. You avoid both by passing `readings(report)` to the job.

You can also measure a live `run` before publishing it. It gives every metric except
`latency_stretch`. Comparisons and `check_row` need published records.

## What a report can read

| Metric | What to name in the report | Reading |
|---|---|---|
| `delivered` | `placement` question | Healthy delivered quantity and its rate unit |
| `alpha_star` | `max_scale` question, and `max_scale_study` when the question has several studies | Scale of the healthy case where its search stopped at the question's `resolution`; not established when no scale fits, when every multiple fits (stop `unbounded`), or when the search stopped at `up_to` or at the offer range, where the scale is only a lower bound |
| `bac` | `placement` question with failures, its `failure_study`, and `bw_levels` | Bandwidth availability curve over the [events of the study, not over time](../metrics.md#shares-of-events-and-shares-of-time), exact area and bandwidth shares, with the healthy delivery and unit. Traffic of a [failed site](../metrics.md#loss-of-a-failed-site) counts as missing. Not established for [drawn demand](uncertain_demand.md#what-the-lines-say). |
| `draw_losses` | `placement` question with failures or `iterations`, `failure_study` when it has several studies, and `bw_levels` for the demand satisfied at these levels | [How often and how much the draws lose](uncertain_demand.md), or the cases if the question lists its failures: `loss_probability`, `lost_volume_ratio`, `worst_lost_ratio`, `violation_rate` and `satisfied_at_…`, with all of them by `priority` and by limit in the value |
| `cost_power` | `placement` question with failures, its `failure_study`, and `reliable_bw_level` | CAPEX and power per unit of healthy delivery and per unit of reliable delivery, in the row's rate unit; the value records that unit and the report's BW probability for reliable delivery. With [drawn demand](uncertain_demand.md#what-the-lines-say) only the healthy delivery has a price. |
| `latency_stretch` | `placement` question, and `failure_study` when the question has several studies | Stretch of delivered units against each placement row's least path cost in the healthy network, for the healthy case and as a weighted median over the study's cases; the value names this reference as `reference: least_healthy_path_cost` |
| `time_metrics` | `loss_over_time` question, and `time_study` when the question has several studies | Worst and weighted loss and the longest time from an event until routes stop changing. That time needs `recovery: true` under `study.time_outputs` if several events in a run change the network, such as a failure and a later outage. See the [time readings](time_runs.md). |
| `campaigns` | `loss_over_time` question, `time_study` when the question has several studies, `campaign` when it has several campaigns, and `campaign_field` when they set several fields | How the runs of a study ended for one campaign, how many targets it affected, and how long its versions were mixed |
| `maintenance` | `loss_over_time` question, `time_study` when the question has several studies, and `maintenance_plan` when it has several plans | What the work of one plan came to and how long it waited |
| `health` | `loss_over_time` question, `time_study` when the question has several studies, and `health_policy` when it has several policies | How many groups broke one policy and for how long |
| `finish_by` | `loss_over_time` question with `finish_by`, and `time_study` when the question has several studies | In what share of the runs the work [ended in time](time_runs.md#ask-whether-the-work-ends-in-time), and how late it was |

Name questions with the [selectors](python.md#select-questions) of the model, both in
the report and in `ModelJob.names`. A job without a selection runs every question. A
question that the report names must be in the run.

If a question has several failure studies, name the one to read: `failure_study` for a
placement, `max_scale_study` for a maximum scale and `time_study` for a time question. In
Python `bac` and `cost_power` need `failure_study` even if there is only one. A [study
file](study_file.md#coordinates-and-readings) can leave out the names of the question and
of its failure study if only one of each fits the metrics. The names that NetLab then
finds must be the same in every variant. The Model page can check up to 40 rows in
advance, and a run compares the names as it builds the model of each row. To vary a
failure study, keep its name and use `vars` to change its contents.

A name must select exactly one study, so a name that several maintenance states share is
refused. To look at such states separately, read the cases by `study`, `state` and
`index`. If the question itself was refused, its metrics are not established and give the
reason of the refusal. The report then checks only that the named study is a failure set
or policy of the model.

[Read NetLab metrics](../metrics.md) defines the metrics of delivery, scale, latency and
cost. A claim names one number of a metric. `delivered` and `alpha_star` are single
numbers, and the others have these parts:

| Metric | Names for a claim |
|---|---|
| `bac` | `bac.area`, and one share for each of the `bw_levels`: with `[0.99, 0.999]` these are `bac.bw_at_99` and `bac.bw_at_99_9` |
| `draw_losses` | `draw_losses.loss_probability`, `.lost_volume_ratio`, `.worst_lost_ratio`, `.violation_rate`, and `.satisfied_at_99` for a level of 0.99 |
| `cost_power` | `cost_power.cost_per_healthy_delivery`, `.power_per_healthy_delivery`, `.cost_per_reliable_delivery`, `.power_per_reliable_delivery` |
| `latency_stretch` | `latency_stretch.healthy_<s>` and `latency_stretch.failure_<s>`, where `<s>` is `p50`, `p95`, `p99`, `WES`, `SLO_1_2`, `SLO_1_5` or `best_path_share` |
| `time_metrics` | `time_metrics.worst_loss`, `.weighted_loss`, `.largest_convergence` |
| `campaigns`, `maintenance`, `finish_by`, `health` | the readings in the tables below, such as `campaigns.mean_affected` |

**Worst loss share** is the largest fraction of its own offer that a case or draw
with positive demand loses. **Delivery in 90% of draws** is the fraction of its own
offer that at least 90% of draws with positive demand deliver. `bw_levels` sets the
percentages to report. **Cost per BW@99%** and **Power per BW@99%** divide
equipment cost or power by the rate of traffic still delivered in at least
99% of cases. Study takes the level from `reliable_bw_level`.

`cost_power` needs prices. A row that ran with `price_equipment=True` has the totals in
its record, and any other row is priced from its recorded model by the same rule. If an
installed component has no price, the metric is not established and the reason names it.
The reliable rates divide by the delivery at `reliable_bw_level`. If nothing is
delivered reliably at that level, they are infinite, and a claim on them has no value
for the row.

`latency_stretch` reads computed placements. A question that replays recorded forwarding
has no path costs, and the output that latency needs makes the solver refuse it, so put
such questions in rows without this metric.

The numbers of a campaign, a plan, a deadline or a health policy are taken over the runs
of a time study by their weights. Runs with zero weight do not count, and each of the
others must cover its whole window.

| Reading of `campaigns` | Meaning |
|---|---|
| `finished`, `closed` | Share of runs in which the campaign was finished, or closed, at the end of the window. In the others it had not started, was still running or was displaced by a later one |
| `time_to_finish` | Mean time from the start of the campaign to its first finish. It has a value only if the campaign is finished at the end of every run, because a mean over the runs that did finish would favour a campaign that fails often |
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
| `max_concurrent` | Largest number of tasks under way at the same time in any run |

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

`netlab diff` gives the same readings for every campaign, field, plan and policy without
a report.

A report can ask the solver for more than its metrics need. Set `outputs` to a
`StaticSelection`, for example `StaticSelection(edge_flows=True)`, or `time_outputs` to
a [`TimeSelection`](time_runs.md) with delivery intervals, forwarding tables or link
loads, before you call `readings(report)`. The outcome's `evidence` then has the
additional data. If a report asks for link loads and a record has none because they
exceeded the size limit, `measure` and `compare` refuse the record.

## Pairing and results

`compare` pairs each row of a variant with the baseline row that has the same
coordinates, apart from the `axis`. In the first example the axis is `capacity`. In a
study of designs with several seeds the axis is `design`, and rows pair by `seed`. Every
baseline row needs a counterpart in each variant, and a missing or repeated row is an
error. The order of the rows does not matter. All of this is about one study. To see what
changed between two of them, [set the second beside the
first](python.md#set-a-second-study-beside-the-first).

An equal seed does not guarantee equal draws, so `compare` also checks the draws of each
pair. It compares the ends, the priority and the exact rate of every demand, and the
failures of the equipment that can fail in both rows. If only the failures are drawn,
draws with the same outcome form one case, and their numbers are compared and not their
order. The summary says in how many pairs and draws the demand differs, and in how many
only the longer sample has further draws. The medians of such pairs remain, but the
[added mean delivery](#what-extra-capacity-buys) has no value for them.

### Declared and descriptive comparisons

If you passed the report to `run_jobs`, compare with `compare(batch.study, batch)`. The
records must then have been run for exactly the readings and metric versions that the
plan declares, and the result can draw a conclusion. The worker that solved a row has
already checked it against the plan and read its metrics, so this call reads each file
only to compare its digest. It opens and checks in full a record whose file has changed or
whose row did not finish.

If the jobs ran without a report, use `compare(batch.plan, batch, report=report)` with
all rows of the plan, including refused ones. This comparison is descriptive. It
computes the claims, but nothing shows that they were chosen before the run. Each has
`post_hoc: True`, and its estimate comes without an interval or a `p`. The conclusion is
`descriptive` if the pairs would allow a test. If they do not, it is `zero spread` when
all of them have the same effect, and otherwise `not established`, as with a single pair
or with a pair that has no value. The records are checked against the jobs, but not
against a receipt of their publication, so use this form only for records whose origin
you trust. For records from someone else use a [study plan](study_plan.md) and a digest
of it that you kept separately.

The rows of a study plan can also be compared in a way that it did not declare, for
example with another baseline:
`compare(plan, paths, report={**plan.report, "baseline": 40, "claims": {}, "family": ()})`.
The records are still checked against the plan, and every effect is `post_hoc`.

`check_row(job, result)` makes the check of one row on its own. It compares the row name
and coordinates, the model, the selected questions, the settings and metric versions,
the build steps, and the paths and content of all inputs. A source file that has changed
since the run, or a copy at another path, fails the check.

### Rows built by a recipe

For rows that a recipe builds, the report must say how much of the recipe the two rows
of a pair share. With `shared_through=None` they share only the starting model and may
differ from the first step on. With a step name, such as `shared_through="sizing"`, all
steps up to and including that one must have the same names and results in both rows.
The step must occur exactly once in each. Leave the field out if the rows are plain
models. A generated row cannot be paired with a plain one.

In the [two-site experiment](../experiments/two_site/study.py) the first step gives the
two WAN links a different capacity in each variant. The variants therefore share only
their start, and requiring a common `wan` step would fail. One cut leaves 10 or 20 Gb/s
of the 30 Gb/s offer. Run the example from the root of the repository, so that Python
can import the experiment.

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

It prints `10 20`, the healthy deliveries. Without a failure all traffic takes the
direct link `wan1`, and when that link fails `wan2` carries as much.

If you build the models yourself before you submit the jobs, pass the ordered trace of
steps in `build_steps` and the facts of the files that they read in `build_input_files`.
The last step must produce exactly the model that the job runs. Such rows can show a
shared build, but they get no key for reusing their results.

Some recipes do literally the same work for two rows. If completed rows have identical
model documents, the result lists their names in `same_model_rows`. They still count in
the comparison.

Recipes that use `gravity` or `random_hose` traffic need `'netlab[geography]'`. See the
[command-line guide](cli.md#build-and-run-generated-models).

### Read the result

`compare` returns the measurements of each row as `measure` gives them, the job names of
each pair, and the claims. A metric can be established in part. A time metric can then
have its loss and not its stable start, and `reasons` explains each part that is `None`.

`metrics` sets the variants side by side. It has an entry for each scalar reading, such
as `delivered` or `bac.bw_at_90`, with a list of `variants`, the baseline first:

- `median` is the median over the points that every variant measured. A point is one
  combination of the other coordinates, such as a seed. `points` lists all rows of the
  variant with their coordinates and values, whether each is `included` in the median,
  and the `reason` if one has no value.
- `effect` compares the variant with the baseline pair by pair. With the
  `normalization` `difference` its `estimate` is the mean difference, and with
  `log_ratio` the geometric mean of the ratios. This is not the difference of the
  medians. If one variant gives 1, 1 and 7 and the baseline 2, 2 and 2, the medians
  differ by -1 and the pairs by +1 on average.
- An effect has the limits `ci_low` and `ci_high` and a `p` only if a claim of the plan
  names it and every planned pair is usable. `pairs` counts the usable ones, and
  `unusable` says why the others are not. An effect without a claim is `post_hoc`: it was
  chosen among many after the run, and a test of it would not hold.

`catalog(metrics, bw_levels=...)` in `netlab.metrics.catalog` lists the scalar readings
with their labels, which direction is `better`, the `normalization` of an effect without
a claim, and the report fields that each reading `needs`.

`summary_view(result, rows=jobs, report=report)` in `netlab.views` reduces a comparison
to the median of each metric by variant and the claims, and `summary_text` prints it as
`netlab compare` does. An unbounded cost counts in a median as greater than every
number, so the median of 10, 20 and unbounded is 20. Numbers that you compare, such as
the medians in one line or an effect and its limits, get as many digits as it takes to
show their order.

If the report has a `placement`, the summary also shows what each variant offers and
delivers without failures. If a question is asked under planned work, this is the
network during that work, and a variant can have another work or none. The labels of the
table are the same for all variants, so they do not name the work. The Study screen names
it in the tooltip of the offered traffic of a variant.

`BAC` and `BW@` of two variants answer one question only at one load, so the offers are
compared pair by pair, and a line below the table names the pairs that differ or have no
reading. The line above it recalls that both are
[shares of events and not of time](../metrics.md#shares-of-events-and-shares-of-time):

```text
  median, 1 pair                                1.3     1.6     2.0
  offered and delivered without failures, Gb/s  441000  576000  702000
  BAC                                           0.9899  0.9845  0.9800
  BW@90                                         0.9596  0.9448  0.9321
  BAC and BW@: count the failures asked about, by weight, not time
  BAC and BW@: at different offered loads in 2 of 2 pairs: 1.3 441000 Gb/s, 1.6 576000 Gb/s at seed=12
```

The same data is in `healthy_load` and `load_comparison` of the summary, and in
`healthy_loads` of the comparison. Equal totals do not show that the demands are equal.

### Claims

A claim names a `variant`, one number of a metric and a `normalization`: `difference`
from the baseline, `ratio` to it, or `log_ratio`, which tests the logarithms of positive
ratios. Give the report a `significance` between 0 and 1, such as `0.05`, and name the
Holm `family`, either as a list of all claims or as `per_metric`. A claim that should
show that two variants are equivalent needs an `equivalence_margin`, since failing to
show a difference is not enough. [Equipment and
comparison](../metrics.md#equipment-and-comparison) describes the test and when it has
no p-value. The `n` of a claim is the number of its pairs. If one of them has no usable
value, the claim is not established, and the reason names the row.

All rows of a claim must use the same rate unit, even if the claim is about a share or a
count. A claim on a time question also needs the same time unit and the same horizon. A
2 Gb/s outage from 1 s to 5 s loses 4 Gb in a window of 3 s and 8 Gb in one of 5 s,
which says nothing about the designs. A claim on rows that differ in this way is
refused, and the error names the rows. Without a claim the pair shows both values and no
difference.

### What extra capacity buys

A report with `max_scale` or `placement` also says what each variant adds to the
baseline of its pair and what that costs. The numbers are in `added_capacity` of the
result, in each pair of `comparison_view`, and by variant in `added_capacity` of the
summary:

| Field | Meaning |
|---|---|
| `added_capex` | CAPEX of the variant less that of the baseline. It counts only equipment that has a price in the model, so fiber, installation and the work of moving lines are not in it. |
| `added_limit` | Growth of the maximum scale of the healthy network times the planned demand, for the report's `max_scale` question. |
| `added_mean_delivery` | Growth of the mean delivery at the planned demand (`scale: 1`), over the outcomes of the failure study by their weights. `offered` gives that demand. |
| `capex_per_added_limit`, `capex_per_added_mean_delivery` | `added_capex` divided by the gain. |
| `reconnected_lines` | Earlier lines that now join another pair of devices between the same two places. Lines count by their devices and not by their names. |

The mean delivery is not `BAC` times the healthy delivery. `BAC` caps each outcome at
the healthy delivery, while a detour can deliver more than the healthy path.

The mean delivery is read from the placement of the report if its scale is 1, and
otherwise from the only placement at `scale: 1` with the same failure study. A study
that places its traffic at the limit therefore needs a second question at the planned
demand:

```yaml
questions:
  most: {type: max_scale, resolution: 0.01, demands: "**"}
  at_limit: {type: placement, demands: "**", failures: cuts, scale: most}
  at_plan: {type: placement, demands: "**", failures: cuts, scale: 1}
```

Each field has the `status` `established` and a `value`, or another `status` and a
`reason`:

| Status | When |
|---|---|
| `not comparable` | The rows differ in some demand, even if the totals agree, in the unit, or in the settings of the question. The limit also needs the same search grid, and the delivery the same failure law, number of draws and seed. |
| `one grid step` | The limit grew by one step of the search. The gain is shown, but the true gain can be anywhere from nothing to two steps, so it has no price. |
| `no gain`, `worse` | The gain is zero or negative and is shown without a price. |
| `saves` | The variant costs less. The saving and the gain or loss are shown without a price. |
| `no added cost` | The network gains and the priced equipment costs the same. |
| `no prices` | Neither model prices any equipment. The gains and the reconnected lines are shown without a price. If the rows have no gain either, the printed table leaves this part out. |
| `no answer` | One of the rows was refused or failed. |
| `not established` | One of the values is missing. The reason names it: a price, a question or its answer. A gain has no price either if the rows used different quanta, even for equal offers, because the rounding alone can give a gain. State one `units.resolution` in both rows to get the price. |

Over several seeds, the price in the summary is the median of the prices of the pairs
that have one, because the quotient of two medians would belong to no pair. The summary
gives their `count`, the `planned` number and the pairs `excluded` by status. To compare
two variants with each other, choose the pair on the [Study screen](../ui/README.md) or
name another baseline.

#### When two rows have one failure law

A price of the added mean delivery needs the same failures in both rows. A failure law
is what can break and how often. What a failure takes down is part of the design, and
that is what the comparison is about: which lines run through a conduit and where a
device stands may differ. NetLab reads both models with their variables replaced and
requires that these agree:

- the failure record, that is its modes in order with their weights, selections, counts,
  effects, and the sets that they name;
- the addresses that each selection finds, for a link together with its two devices;
- the values that `weight_by` reads for these elements;
- the members of each selected domain, including the members of its inner domains;
- the physical elements of both models that fail with it: what it holds, the carriers
  that end in it, the chains that have it as a segment, and a conduit once all its
  carriers have failed. If a conduit loses only some of its carriers, all of them are
  compared, since other failures can take the rest.

The comparison does not recognize two ways of writing the same law. A record with its
modes in another order, or with all weights doubled, counts as another law. The safest
way is to use one failure record for all variants.

Suppose a variant moves a line out of a conduit that is cut. The conduit still fails as
before, the line survives, and the gain in delivery has a price. If the variant instead
puts a second carrier into the road of the first, the road no longer fails with that one
carrier, so the failure itself has changed. The same is true of a cable that ends at
another place when places can fail.

If the two designs can lose different elements, the gain in delivery is still shown, but
without a price, because the price would mix the added capacity with other failures. A
law such as "any one link" therefore gives a price only between designs with the same
links. The limit does not depend on failures and keeps its price.
