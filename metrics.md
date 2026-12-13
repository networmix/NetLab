# Read NetLab metrics

[Model studies](docs/studies.md) compare published `netlab-run/2` records.
Name the questions, failure populations, readings and claims before running
the rows. The same record can provide measurements as well as a verdict, such
as whether an explicit placement bound held.

## Samples and the healthy reference

A placement study records its cases with an exact `chance` or a drawn
`occurrences` count. An event that fails nothing belongs to the healthy case
and contributes its actual weight. The separate healthy placement provides a
reference for bandwidth and latency. It does not add a draw or any probability
mass. A question with no failure policy has no failure population.

Recorded quantities are integer units of the answer's quantum `q`. Multiply by
`q` once to obtain a rate in the answer's `rate_unit`. For example, 600 units
at `q = 1/256` are 600/256 of that rate unit, not 600 Gb/s. Values declared in
the model have their own physical units and are not multiplied by `q`.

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

**Bandwidth availability (BAC)** divides each case's delivery by the healthy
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
zero-based index is `n - ceil(n*p)`. For `[0,1,2,3,4,5,6,7,8,9]`, BW@90% is
1. At 999 draws BW@99.9% is the smallest draw. At 1,000 it is the second
smallest. Exact probabilities use exact count boundaries.

Report a BW share beside its physical delivery and the row's load scale.
A share of 90% with healthy delivery 100 Gb/s means 90 Gb/s. A smaller share
of 60% with a 200 Gb/s reference means more traffic, 120 Gb/s.

## Latency stretch

Stretch divides each delivered path's physical path cost by a reference cost.
It does not measure elapsed time: the cost is the sum of the routing metrics
along the path. A delay bound (`max_delay`) reads propagation time instead,
the sum of the delays the model gives each link; see
[Delay within a bound](#delay-within-a-bound). The two can disagree. In
[delay_bound.yaml](tests/data/models/delay_bound.yaml) the routes through
Pittsburgh and Atlanta both cost 30, but take 6.8 ms and 12.5 ms. The
reference has one definition, `least_healthy_path_cost`: each pair's least
path cost in the healthy network under the placement's transit rules,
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
honours transit; it ignores failures and drains. A router is barred for a
flow when it belongs to routing domains and none of them permits transit or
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
and 1, which is 5/4. The weighted mean stretch is 1 + WES. If no weighted
case delivers traffic, the healthy statistics are still reported and the
failure statistics are `null`.

A hard drain removes elements and keeps the undrained reference, so the
stretch shows the drain's detour. A study under a soft drain is not
established. A soft drain with a `metric` adds it to the cost of paths
through the drained elements; a `last_resort` drain keeps the costs. Bins
that do not add up to a row's delivery fail the record check; a row that
delivers with no positive reference makes the reading not established, with
the case and row named.

The reported path summaries also include the share at stretch ≤1.2, the
reference-cost share, and weighted excess stretch (WES), the volume-weighted
mean of `max(stretch − 1, 0)`. Read latency alongside availability. A failure
can reduce the stretch of traffic that survives while delivering much less.

## Verdicts in a model study

`netlab.metrics.model` reads published model-job records:
`placement_bandwidth`, `scale_worst_case`, `max_scale_factor` and
`equipment_totals`. Each first runs the record check on the whole record and
raises `ValueError` for a record the check refuses. A record must be a
`netlab-run/2` record with a known status. The check leaves out completeness
only: a question without an answer, or a time window that stopped early, does
not stop the readings of the other questions. Each study of a placement,
max-scale or max-flow question must keep the maintenance state, drained
elements, draw settings and case causes and weights its request gives it; a
study whose drained group was rewritten, even as an empty list, fails the
check. A question reading returns `None` when the row or the question has no
answer. A question has no answer only when the runner refused it or could not
answer it and the record keeps the shape the runner writes; any other status,
or such a status beside an attached answer, fails the record check. A question
the record does not have is an error, not a question without an answer: a
misspelled `drwan` for `drawn` names the missing question. A reading raises
`ValueError` for a question of another type or an argument it cannot read. It
also raises `ValueError` when the record's observed studies are missing or do
not match the requested ones, or a study has no cases: a damaged record never
reads as no traffic or the healthy reading alone. A case is judged when it is
the healthy reference or carries a chance or draws, as the module judges
bounds.

`placement_bandwidth(record, question, *, study=None, probabilities)`
reads one failure study of a placement question: its healthy delivery and
rate unit, the event area, BW at each probability, and the draw count of a
drawn study. The caller states the probability levels, each in (0, 1]; there
is no default set, and an empty sequence reads the area alone. Without `study`
the question must have one study; a question
with studies `cut` and `partial` is an error that names both, whatever their
order. A name that studies in several maintenance states share is an error
too. `equipment_totals(record)` reads the exact CAPEX and power of a priced,
completed row; a total that is not the exact nonnegative number the worker
writes, a boolean for example, is an error that names the field.

A placement question with `max_loss`, `max_utilization` or `max_delay` gets
the module's verdict and every violating case. `max_loss` counts offered minus delivered
traffic. Traffic is excused only when all the sources or all the destinations
of its flow are down. A site cut off by a link failure does not receive its
traffic: that is loss (`lost_path`), and the bound counts it. The former model
judge excused it.

### Delay within a bound

`max_delay` gives a time limit in the model's time unit, one number for all
the question's demands or one per demand key. `delay_percentile` (100 when
omitted) is the share of a group's offered volume that must arrive within
the limit. NetGraph supplies the units delivered within each limit.
NetLab-Model reports that count alongside the group's delivered and offered
units, all in units of the answer's q. The module
judges a case broken when the offered volume that is late or lost exceeds
1 − percentile/100 of the offer, and reports it among the violating cases.

The run record keeps what the module states. The answer document contains
the delay bounds, case counts, verdict and violations. One digest,
`expected.answer_sha256`, covers the whole document. See
[Run records](dev/ARCHITECTURE.md#run-records) for the checks and their
limits.

The verdict line of `netlab run` names the worst group of a `max_delay`
bound: the judged case and group with the least share within the limit,
within/offered. Ties go to the first study, case and group. A healthy
reference with no weight, such as the case with nothing failed under
`any: 1`, is judged and can be the worst group.

In [delay_bound.yaml](tests/data/models/delay_bound.yaml), New York sends 80
to Chicago through Cleveland (6.5 ms, metric 20), Pittsburgh (6.8 ms, 30) or
Atlanta (12.5 ms, 30), and each first cable fails with chance 1/50. At 10 ms
and percentile 95, the eight cases deliver shares 1, 1, 1, 0, 1, 1/2, 0 and 1
within the limit. All three cut (case 3) delivers nothing. With Cleveland cut
(case 5), the traffic splits over the two routes of metric 30 and the 40
units through Atlanta are late. Cleveland and Pittsburgh cut (case 6) leaves
Atlanta alone. The worst case is 3, which ties with 6 and comes first.

### Worst case and scale

`scale_worst_case(record, question)` returns the judged case of a
maximum-scale question with the least scale over all its studies: its study,
maintenance state, case number, causes and scale. A case where no scale fits
is the least, and the first study, then the first case, wins a tie. A case
where every multiple fits (stop `unbounded`, for example a failure that
excuses every demand) sets no limit. A question none of whose judged cases is
limited, and that writes no `up_to`, is refused, and its readings are `None`.
`max_scale_factor` returns the scale of the question's worst case.

In the [diamond](tests/data/models/placement_diamond.yaml), two paths of 11
carry an offer of 10, and the worst case is the `bd` cut. With `bd` down, the
physical limit is 11/10, a multiple of the question's resolution 1/100, so
the search records that scale.

The search excuses traffic whose own source or destination is down. It rounds
each probe's offer up to whole units of `q` and tests it against capacities
converted at `q`. A factor is therefore a result at that quantum, not a
physical guarantee: at `q = 1`, a capacity of 10.5 counts as 10. In
`failover.yaml`, `margin_m3` with M3 down leaves M1 and M2 a physical limit of
11/10. The search on the grid of 1/100 returns 11/10 for that case, as for
the healthy network, and the healthy case is the worst by the tie rule. The
factor a search returns is the largest multiple of the question's
`resolution` that fits, or its `up_to`.

`netlab run` and `netlab build` print the verdict of each answered placement
bound and maximum scale, with the worst delay case of a `max_delay` bound; see
[model commands](README.md#run-and-build-models-from-the-command-line).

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
zero and a ratio targets one. Log-ratios require positive finite inputs and
report a geometric mean of the per-pair ratios. A missing or unusable pair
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
