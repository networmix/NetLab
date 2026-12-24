# Read NetLab metrics

[Model studies](docs/studies.md) compare checked published runs.
Name claims and their metrics before running the rows. Other
metrics can be [read later](docs/studies.md#read-one-row) and are marked as such. The same record can provide measurements as well as a verdict, such
as whether an explicit placement bound held.

## Samples and the healthy reference

A placement study records its cases with an exact `chance` or a drawn
`occurrences` count. An event that fails nothing belongs to the healthy case
and contributes its actual weight. The separate healthy placement provides a
reference for bandwidth and latency. It does not add a draw or any probability
mass. A question with no failure policy has no failure population.

For a placement with one study, read physical rates from its cases, for example
`result["placed"].cases[0].delivered["d"]`. The amount is exact and
already includes the rate quantum. The answer's `q` describes solver
rounding. The [Python guide](docs/python.md#read-outcomes-and-cases)
explains how to select cases and read quantities.

## Capacity and delivered bandwidth

A maximum-scale question searches for a feasible multiplier of the model's
traffic. In a model study, `alpha_star` reports the healthy case's scale
where its search stopped at the question's `resolution`. A scale where the
search stopped at `up_to` or at the offer range is only a lower bound and is
not `alpha_star`; a healthy case where no scale fits, or where every
multiple fits (stop `unbounded`), has none. A question none of whose judged
cases is limited, and that writes no `up_to`, is refused. The multiplier describes the stated demand mix and
forwarding, not other traffic. See [worst case and scale](#worst-case-and-scale)
for separate readings of the scale under failure.

The **bandwidth availability curve (BAC)** divides each case's delivery by the healthy
reference delivery of that row and caps the result at 1. The curve A(x) is
the share of events meeting or exceeding x. Its event area is the weighted
mean of those capped fractions. For example, two equally weighted events
with delivery 10 and 5 Gb/s and healthy delivery 10 Gb/s give area 3/4.
An observed outage has value zero. With no weight, no positive healthy
reference, or a missing measurement for a weighted case, normalized
availability is not established.

A curve shows share of events, not uptime. A finite sample of failures alone
cannot establish multi-nine uptime. See [failure laws](docs/failure_law.md).

### Bandwidth at an availability level

`BW@p` is the greatest observed bandwidth that at least probability p of the
population meets or exceeds. For n equally weighted sorted observations, its
zero-based index is `n - ceil(n*p)`. For deliveries of 0 through 9 Gb/s with
healthy delivery of 9 Gb/s, BW@90% is 1 Gb/s. `bw_at(0.9)` returns the
corresponding share, 1/9. At 999 draws BW@99.9% is the smallest draw. At 1,000 it is the second
smallest. Exact probabilities use exact count boundaries.

Report a BW share beside its physical delivery and the row's load scale.
A share of 90% with healthy delivery 100 Gb/s means 90 Gb/s. A smaller share
of 60% with a 200 Gb/s reference means more traffic, 120 Gb/s.

## Latency stretch

Stretch divides each delivered path's physical path cost by a reference cost.
It does not measure elapsed time: the cost is the sum of the routing metrics
along the path. A delay bound (`max_delay`) reads propagation time instead,
the sum of the delays the model gives each direction. See
[Delay within a bound](#delay-within-a-bound). The two can disagree. In
[delay_bound.yaml](tests/data/models/delay_bound.yaml) the routes through
Pittsburgh and Atlanta both cost 30, but take 6.8 ms and 12.5 ms. The
reference has one definition, `least_healthy_path_cost`: each pair's least
path cost under the healthy network's transit rules and the demand's exclusions,
whatever path carried its traffic. If a pair's least healthy path costs 2,
its traffic used a path of cost 4, and half its failure traffic uses a path
of cost 8, the healthy p99 is 2 and the failure p99 is 4. The cheapest path
that carried traffic is not a reference.

Read delivered units by `physical_path_cost`. A marginal cost curve describes
the cost of further flow, not how much traffic used each path. It cannot
establish stretch. A case with no delivery does not enter the latency median.
A p99 is the smallest stretch that at least 99% of delivered volume does
not exceed.

### Latency in a model study

A model study reads the stretch from the job record, and its reading
records the reference by name (`reference: least_healthy_path_cost`). The reference
of each placement row of a demand is the least metric of a path the healthy network can
forward from any of its sources to any of its destinations. The reference
honours transit restrictions and exclusions. It ignores failures and drains.
A router is barred for a flow when it belongs to routing domains and none of them permits transit or
contains an endpoint of that flow. For example, in a diamond where A–B–D costs 2 and A–C–D
costs 3, barring transit through B makes A to D's reference 3; if all its
units then take A–C–D, p99 is 1. NetGraph computes the reference when the
row's outputs ask for `reference_cost`, and the record keeps it beside the
question's answer as `reference_cost`: one cost per placement row, in row
order, `null` for an unreachable row. The record seals the list with a
digest, and the record check refuses a changed list.
Each delivered unit's stretch is its bin's `physical_path_cost` divided by
its row's reference, as an exact ratio of integers, so only a path at the
reference cost counts toward the reference-cost share.

The cases are the population `bac` reads. Case 0 gives the healthy
statistics. For failures, each case's statistic enters the median with
its weight: its draw count, or its exact chance on a common integer scale.
Case 0 enters with its own weight. For example, with case 0 at chance 1/4,
two failure cases at 1/2 and 1/4, and per-case p50 values 1, 3/2 and 1, the
weights are 1, 2 and 1, and the failure p50 is the median of 1, 3/2, 3/2
and 1, which is 5/4. Within each case the weighted mean stretch is 1 + WES
when no path costs less than its reference. If no weighted
case delivers traffic, the healthy statistics are still reported and the
failure statistics are `null`.

A hard drain removes elements and keeps the undrained reference, so the
stretch shows the drain's detour. A study under a soft drain is not
established. A soft drain with a `metric` adds it to the cost of paths
through the drained elements; a `last_resort` drain keeps the costs. Bins
that do not add up to a row's delivery fail the record check; a row that
delivers with no positive reference makes the reading not established, with
the case and row named.

The summaries give the shares at stretch ≤1.2 and ≤1.5 (`SLO_1_2` and
`SLO_1_5`), the share at exactly 1 (`best_path_share`) and weighted excess
stretch (`WES`), the volume-weighted mean of `max(stretch − 1, 0)`. Read latency alongside availability. A failure
can reduce the stretch of traffic that survives while delivering much less.

## Verdicts in a model study

`netlab.metrics.model` reads published `Run` values:
`placement_bandwidth`, `scale_worst_case`, `max_scale_factor` and
`equipment_totals`. Pass a row from `run_jobs` or open a file with
`read_run`. Publication and opening both check the entire record. A
structurally invalid record raises `ValueError` in `read_run` before any
metric is read. An incomplete time window or a refused question can
coexist with an independent answer. See [run records](dev/ARCHITECTURE.md#run-records).

A question reading returns `None` if the row did not complete or the
question was refused or missing an input. An unknown question name on a
completed row or a question of the wrong type raises `ValueError`.
A case counts towards the verdict when it is the
healthy reference or has positive probability or a positive draw count.

`placement_bandwidth(record, question, *, study=None, probabilities)`
reads one failure study of a placement question: its healthy delivery and
rate unit, the event area, BW at each probability, and the draw count of a
drawn study. The caller states the probability levels, each in (0, 1]; there
is no default set. Pass a list or tuple. An empty one omits BW thresholds
but still returns the healthy delivery, area and draw count when available.
The function returns `None` for a standalone healthy case, for drawn demand or
when availability cannot be established. Its `area` and the study report's
`bac.area` are exact fractions. Claims on bandwidth at a selected
availability level use the exact share. The plotted curve uses
approximations. If the question has several studies, such as
`cut` and `partial`, name one with `study`. A name shared across
maintenance states is ambiguous and raises `ValueError`.

`placement_losses(record, question, *, study=None, significance=None)` in
`netlab.metrics.losses` counts the draws of one study, without the healthy
reference. For all demands and for each value of `priority` it gives
`loss_probability`, the share of draws that lose traffic;
`lost_volume_ratio`, the volume lost over all draws divided by the volume
offered; `satisfied_demand`, the delivered share of each draw's offer after
exclusions, or `None` where nothing is offered; and the area and BW above. For
each limit of the question it gives `violation_rate`, the share of draws that
break it. A `significance` adds the exact binomial (Clopper-Pearson) interval at
confidence 1 − `significance`. There is no default, and without it the result
holds the count and the number of draws. A draw without an answer leaves no
share and raises `ValueError`. The metric `draw_losses` of a study report reads
the same numbers, with `satisfied_at_…` for each of its `bw_levels`.

`equipment_totals(record)` reads the exact CAPEX and power of a completed row.
A row run with `price_equipment=True` keeps them in its record. Any other row
is priced from its recorded model. It raises `ValueError` when a component's
price is missing.

A placement question with `max_loss`, `max_utilization` or `max_delay` gets
the module's verdict and every violating case. `max_loss` counts offered minus delivered
traffic. Traffic is excused only when all the sources or all the destinations
of its flow are down. A site cut off by a link failure does not receive its
traffic. The bound counts this loss, recorded in `lost_path_units`.

### Delay within a bound

`max_delay` gives a time limit in the model's time unit: one number for all
the question's demands, or a list of `demands` and their `limit`. `delay_percentile` (100 when
omitted) is the share of a group's offered volume that must arrive within
the limit. NetGraph supplies the units delivered within each limit.
NetLab-Model reports that count alongside the group's delivered and offered
units, all in units of the answer's q. The module
judges a case broken when the offered volume that is late or lost exceeds
1 − percentile/100 of the offer, and reports it among the violating cases.

Read `case.delay_within` to get each group's `Delay`, with its limit,
within-limit, delivered and offered quantities, or its refusal.
Traffic arriving at the limit counts. At q = 1/2 Gb/s, 6 of 10 quanta reads
as 3 of 5 Gb/s. The outcome carries the verdict and violating cases.

For each study with several judged cases, `netlab run` and `netlab build`
name the case and group with the smallest `Delay.share`, the within-limit
rate divided by the offer. Zero offers and refusals are skipped. Ties go to the first case, then the
first group. A healthy reference with no weight, such as the case with
nothing failed under `any: 1`, is judged and can be the worst case.

In [delay_bound.yaml](tests/data/models/delay_bound.yaml), New York sends 80
to Chicago through Cleveland (6.5 ms, metric 20), Pittsburgh (6.8 ms, 30) or
Atlanta (12.5 ms, 30), and each first cable fails with chance 1/50. At 10 ms
and percentile 95, the eight cases deliver shares 1, 1, 1, 0, 1, 1/2, 0 and 1
within the limit. All three cut (case 3) delivers nothing. With Cleveland cut
(case 5), the traffic splits over the two routes of metric 30 and the 40
Gb/s through Atlanta are late. Cleveland and Pittsburgh cut (case 6) leaves
Atlanta alone. The worst case is 3, which ties with 6 and comes first.

### Worst case and scale

`scale_worst_case(record, question)` returns the judged case of a
maximum-scale question with the least scale over all its studies: its study,
maintenance state, case number, causes, scale and stop reason. A case where no scale fits
is the least, and the first study, then the first case, wins a tie. A case
where every multiple fits (stop `unbounded`, for example a failure that
excuses every demand) sets no limit. A question none of whose judged cases is
limited, and that writes no `up_to`, is refused, and its readings are `None`.
`max_scale_factor` returns the scale of the question's worst case.

`summary_view` adds the [bottleneck](docs/cli.md#what-holds-the-maximum-scale)
of the healthy network: the places whose links cannot carry the traffic that has
to cross them at the next step. It is a statement about the healthy case only,
also when a failure sets the least scale.

The [diamond fixture](tests/data/README.md) adds a `max_scale` question
named `bound` to the placement model. Two paths of 11 carry an offer of
10, and the worst case is the `bd` cut. With `bd` down, the
physical limit is 11/10, a multiple of the question's resolution 1/100, so
the search records that scale.

Inspect the named outcome's cases for `scale`, `bound`, `stop_reason`
and `best_probe`. The published outcome's `evidence` includes the ordered
probe history. With two independent 100 Gb/s paths and an 80 Gb/s offer,
the healthy maximum is 5/2 and the maximum after one cut is 5/4 on a
grid containing both. When a fit stops at `up_to` or `offer_range`,
`case.scale` gives the established lower bound. For example, with
`up_to: 1` the fitting case can have `case.scale == 1`,
`case.stop_reason == "up_to"` and `case.bound is None`.

The search excuses traffic whose own source or destination is down. It rounds
each probe's offer up to whole units of `q` and tests it against capacities
converted at `q`. A factor is therefore a result at that quantum, not a
physical guarantee: at `q = 1`, a capacity of 10.5 counts as 10. In
`failover.yaml`, `margin_m3` with M3 down leaves M1 and M2 a physical limit of
11/10. The search on the grid of 1/100 returns 11/10 for that case, as for
the healthy network, and the healthy case is the worst by the tie rule. The
factor is the largest fitting multiple of the question's `resolution`
within the offer range and any `up_to` limit.

`netlab run`, `netlab build` and `netlab inspect` print the verdict, the
worst case and the availability of each placement question, and each maximum
scale. See [model commands](README.md#run-and-build-models-from-the-command-line).

## Equipment and comparison

Published equipment totals give the model's CAPEX and operating watts. The
study divides them by the healthy delivery for the healthy rates
(`cost_per_healthy_delivery`, `power_per_healthy_delivery`), and by the
healthy delivery multiplied by the BW share at the report's
`reliable_bw_level` for the reliable rates (`cost_per_reliable_delivery`,
`power_per_reliable_delivery`). The rates are per unit of the row's rate
unit, which the reading records beside them with the level. For example,
CAPEX 1,000, healthy delivery 100 Gb/s and BW share 0.8 give 10 per Gb/s of
healthy delivery and 12.5 per Gb/s of reliable delivery. A reliable delivery
of zero makes the reliable rates infinite, distinct from a missing reading,
and the reading's reason says so; a claim on such a rate has no value for
that row and names the reason. Any other infinite value has no such reason.
Infinite values cannot support finite paired inference.

Compare the same planned coordinates on both sides. A difference targets
zero and a ratio targets one. A ratio needs a nonzero baseline. Log-ratios
need positive finite inputs and report a geometric mean of the per-pair
ratios. Exact differences and ratios are combined before binary rounding.
For example, effects of 1 and −1 + 2⁻⁵⁴ have mean and median 2⁻⁵⁵.
When available, `exact_estimate` keeps the exact aggregate alongside the
numeric `estimate`. A numerical limit may leave inference unavailable
with a reason even when the estimate is known. A missing or unusable pair
leaves a named claim not established. A paired Student test needs at least
two complete pairs and assumes normality of the paired differences or
log-ratios, as applicable. Zero spread preserves an estimate without a
p-value. The report names the significance level; there is no default, and
each claim's result records the level it was tested at.

Name the Holm family before testing. An unestablished claim still counts in
its family's size. An equivalence claim needs a positive margin and two
one-sided tests. For ratios, margin m gives bounds `[1/(1+m), 1+m]`. A margin
of 0.25 therefore gives 0.80 to 1.25. For differences the bounds are `[-m, +m]`.
A difference not shown is not evidence that two designs are on par.

## Calculate metrics on observations in Python

The report calculations also accept plain observations without a simulation
engine or a record schema. Use the same physical units within each row and pass `None` for
a missing reading. A draw's occurrence count represents repetitions of
that draw, never the healthy reference.

| Calculation | Python module and function |
| --- | --- |
| Availability and bandwidth at a probability | `netlab.metrics.bandwidth.bandwidth_availability` |
| Median cost and power per unit of healthy and reliable delivery | `netlab.metrics.cost_rates.cost_power_rates` |
| Path stretch against each pair's least healthy path cost | `netlab.metrics.path_stretch.latency_stretch` |
| Paired difference and equivalence claims | `netlab.metrics.paired.compare_claims` |
