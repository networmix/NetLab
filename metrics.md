# Read NetLab metrics

This page defines the numbers that NetLab prints and compares: what each one
measures, what it is divided by, and when it has no value.
[Model studies](docs/studies.md) compare these metrics between designs. A
comparison can support a conclusion only if you name its claims and their metrics
before you run the rows. You can also read a metric
[after the run](docs/studies.md#read-one-row), and the result is then marked as
chosen later.

## Samples and the healthy reference

A placement question places the demand on the network once for each case of its
failure study. In an exact study every case has a probability, its `chance`. In a
drawn study it has a number of `occurrences`, the draws that produced it. A failure
that affects no node or link, such as a cut of an empty duct, belongs to the healthy
case, which then has the weight of that failure.

The network without failures is always placed as well, because delivery and latency
are measured against it. This healthy reference is not a draw and adds nothing to the
probabilities. A question without a failure policy has only this reference, so there
is no set of events to take a share of.

If a placement has one study, `result["placed"].cases[0].delivered["d"]` is the
healthy delivery of demand `d`, an exact rate with its unit. The
[Python guide](docs/python.md#read-outcomes-and-cases) explains how to choose cases
and read quantities.

## Capacity and delivered bandwidth

A maximum-scale question looks for the largest multiplier of the model's traffic
that still fits. The study metric `alpha_star` is that multiplier for the healthy
network. It describes this mix of demands under this forwarding and says nothing
about other traffic. The search moves on a grid with the question's `resolution` as
its step, and `alpha_star` has a value only if the search showed that the next
multiple does not fit. If it ended earlier, at `up_to` or at the largest offer that the solver
can represent, the scale found is only a lower bound. There is no value either if no
scale fits or if every multiple does. [Worst case and scale](#worst-case-and-scale)
describes the scale under failures.

The **bandwidth availability curve (BAC)** shows how often a network keeps how much of
its delivery. It divides the delivery of each case by the healthy delivery of the
same row and caps the result at 1, so that a detour that carries more than the
healthy path does not count as a gain. A point A(x) of the curve is the share of
events that keep at least the fraction x. The area under the curve is the weighted
mean of these fractions, and this is the number printed as `BAC`. For two equally
likely events that deliver 10 and 5 Gb/s against a healthy delivery of 10 Gb/s the
area is 3/4.

An event in which nothing arrives counts as zero. The curve requires a named
failure study with fixed demand, positive healthy delivery and at least one
positive-weight case. Every such case needs an answer. For drawn demand, use
`satisfied_demand` to read delivery against each case's own offer.

#### Shares of events and shares of time

The shares count the events that the question asks about, by weight. With
`failures` that cut one cable in every case, BW@99 is what the
network keeps in 99% of the cuts, and how rarely a cable is cut has no influence on it.
Such a question cannot show that a network is up for several nines of the year.
[Failure laws](docs/failure_law.md) put the events of several designs on one scale, but
that scale is not the year either.

If the share of time is what you need, let the cases be states of the network at a
random moment. In NetLab-Model, a failure set with `probability: steady_state` takes
the chance of each element to be in repair from its [failure and repair
times](https://github.com/networmix/NetLab-Model/blob/v0.5.0/docs/language.md#failure-rates-and-availability).
If it has all the failures of the question, BW@99 is the share of the healthy delivery
that the network keeps during 99% of the time in the long run, as far as the times are
right and the elements fail independently. The traffic lost while routing reacts to a
failure is not in it. Drawn cases give an estimate.

#### Loss of a failed site

If all sources or all destinations of a flow are down, `max_loss` excuses its
traffic. The curve compares with healthy delivery and counts that traffic as
missing. Suppose a site delivers 50 Gb/s to each of two others and exactly one
of the two destinations fails in every draw. If the other site still receives
50 Gb/s, `max_loss: 0` holds, yet each draw keeps only half the healthy delivery.
Both BW@90 and BAC are 0.5. Check `excused` in the cases before attributing low
BW to a shortage of links or routes. Use `max_excused` to limit excused traffic.

### Bandwidth at an availability level

`BW@p` is the largest share of healthy delivery reached in at least a fraction
p of the events by weight, capped at 1. Sort n equally likely shares in ascending
order and take the one at zero-based position `n - ceil(n*p)`. For ten results
from 0 to 9 Gb/s and p = 90%, this selects position 1, or 1 Gb/s. With 9 Gb/s
healthy, `bw_at(0.9)` returns 1/9 as a float. The number of draws limits the levels
that mean something: with 999 draws BW@99.9 is the worst draw, and with 1,000 it is
the second worst.

Read a share together with the healthy delivery it refers to. 90% of 100 Gb/s is
90 Gb/s, which is less traffic than 60% of 200 Gb/s.

## Latency stretch

Stretch says how much longer a delivered path is than it had to be. It divides the
cost of the path, which is the sum of the routing metrics along it, by a reference
cost. The reference is the least cost of any path that the healthy network could use
for the same demand, under its transit rules and the demand's exclusions, no matter
which path the traffic took. It is recorded as `least_healthy_path_cost`. Suppose the
least path costs 2, the healthy traffic takes a path of cost 4, and after a failure
half of it takes a path of cost 8. The p99 is then 2 for the healthy network and 4
for the failure.

Stretch is not a time. The propagation delay of a path, which `max_delay` limits, is
the sum of the delays along it, and the two can disagree. In
[delay_bound.yaml](tests/data/models/delay_bound.yaml) the routes through Pittsburgh
and Atlanta both cost 30 but take 6.8 ms and 12.5 ms. See
[Delay within a bound](#delay-within-a-bound).

The statistics are weighted by delivered volume:

| Name | Meaning |
| --- | --- |
| `p50`, `p95`, `p99` | The smallest stretch that at least this share of the volume does not exceed. |
| `SLO_1_2`, `SLO_1_5` | The share of the volume with a stretch of at most 1.2 or 1.5. |
| `best_path_share` | The share of the volume on paths with the reference cost, a stretch of exactly 1. |
| `WES` | Weighted excess stretch, the mean of `max(stretch − 1, 0)`. |

Look at latency together with availability. A failure that stops the traffic of
the long paths can lower the stretch of what is left.

If you compute stretch yourself, take the delivered units of each path from
`physical_path_cost`. A marginal cost curve gives the cost of the next unit of flow
and not how much traffic each path carried.

### Latency in a model study

The study metric `latency_stretch` gives each statistic twice. The `healthy_` values
come from case 0. For the `failure_` values, NetLab computes the statistic in every
case that delivers traffic and takes the median over the cases, each with its weight.
Case 0 takes part with its own weight. For example, if three cases have chances of
1/4, 1/2 and 1/4 and a p50 of 1, 3/2 and 1, the median is taken over 1, 3/2, 3/2 and
1, and the failure p50 is 5/4. If no weighted case delivers anything, the failure
values are `null` and the healthy ones remain.

A demand that expands to several flows has a reference for each of them, the least
cost from any of its sources to any of its destinations. Failures and drains do not
change the reference, but transit restrictions do. A router is barred for a flow if it
is in routing domains, none of them permits transit and none contains an end of the
flow. In a diamond where A–B–D costs 2 and A–C–D costs 3, barring transit through B
makes the reference 3, and traffic on A–C–D then has a stretch of 1.

A hard drain keeps the reference of the undrained network, so the stretch shows the
detour. Under a soft drain the metric is not established. It is not established
either if some flow delivers traffic and has no positive reference cost, and the
reason names the case and the flow. The solver keeps path costs only on request, so
run the rows with the options from
[`readings(report)`](docs/studies.md#read-one-row).

## Verdicts in a model study

A placement question with a limit, such as `max_loss`, `max_utilization` or
`max_delay`, has the verdict `held` or `violated`, together with every case that
breaks the limit. The verdict judges the healthy network and every case with a
positive probability or number of draws. A limit on loss counts the traffic offered
and not delivered. Traffic is excused only if all sources or all destinations of its
flow are down. A site that a link failure cuts off is still up, so the traffic to it
counts as lost. BW and BAC excuse nothing and [count the traffic of a failed
site](#loss-of-a-failed-site) as missing.

Both placement functions below accept a published `Run` from `run_jobs` or
`read_run`. `placement_losses` also accepts a result from `run`. They return
`None` for an incomplete row or an unanswered question. A missing question or
one of another type raises `ValueError`. If the question has several failure
studies, select one with `study`. A name shared by several maintenance states
is ambiguous and raises `ValueError`.

`placement_bandwidth(record, question, *, study=None, probabilities)` in
`netlab.metrics.model` gives the healthy delivery with its unit, the area under the
availability curve as an exact fraction, BW at each level of `probabilities`, and the
number of draws. The levels are a list or tuple of numbers in (0, 1]. There is no
default set, and an empty list leaves the shares out. The function also returns `None`
if availability has no value, as for a question without failures or with drawn demand.

`placement_losses(record, question, *, study=None,
significance=None)` in `netlab.metrics.losses` counts draws (`basis="draws"`)
or sums exact case probabilities (`basis="cases"`). The healthy reference counts
only with its own weight. Without weighted cases or draws the result is `None`.
Otherwise `classes[0]` describes all demands together. If there are several
priorities, one entry per priority follows. Each entry gives these readings.

- `loss_probability` gives the probability of losing traffic.
- `lost_volume_ratio` divides weighted loss by weighted offer after exclusions.
- `satisfied_demand` maps each positive-weight case index to the delivered
  share of its own offer, or `None` if the class offers nothing in that case.
- `worst_lost_ratio` is the largest fraction of traffic lost in a case where
  the class offered traffic. If the class offered nothing in any weighted case,
  both `worst_lost_ratio` and `lost_volume_ratio` are `None`.
- `area` and `bandwidth` give the area and curve above, or `None` when unavailable.

Each entry in `limits` has a `violation_rate` for that limit. The study's
`violation_rate` counts each draw or case that breaks one or more limits once,
with its weight. It is `None` without limits. For these rates and
`loss_probability`, read `share` for the fraction.
Draws also give `count` and `draws`. Setting `significance` adds the exact
binomial (Clopper–Pearson) interval at confidence 1 − `significance` to each
sampled share. A positive-weight case without an answer raises `ValueError`.
The study metric `draw_losses` reads the same numbers.

`equipment_totals(record)` in `netlab.metrics.model` gives the exact
CAPEX and power of a completed row. They come from the record if the row was run with
`price_equipment=True` and are otherwise computed from the recorded model by the same
rule. A component without a price raises `ValueError`, and so does a row that did not
complete.

### Delay within a bound

`max_delay` limits the propagation delay in the time unit of the model, with one
number for all demands of the question or a list of `demands` with a `limit` each. A
group of demands keeps its limit if at least `delay_percentile` percent of its offered
volume, 100 by default, arrives in time. Traffic that arrives exactly at the limit is
in time, and lost traffic is not.

`case.delay_within` gives a `Delay` for each group with its limit, offered
and delivered rates, and the rate delivered in time (`within`), or the group's
refusal. `share` divides the timely rate by the offer. When the solver proves
a range, `within` and `share` each give a pair of lower and upper bounds.

`StaticStudy.least_delay_share` covers the healthy reference even at zero
weight and every positive-weight case. It skips failed cases and groups with
no measured share. It takes the smallest lower bound and the smallest upper
bound independently, returning a single value when they coincide. For example,
ranges of 70–95% and 80–90% give a minimum of 70–90%. The second group proves
the upper bound. `worst_delay_case` and `worst_delay` identify that case and
group. Ties favor an exact reading, then the first case and the first group.

In `ny-chi-10ms` of [delay_bound.yaml](tests/data/models/delay_bound.yaml), New York sends 80 Gb/s to
Chicago through Cleveland (6.5 ms, metric 20), Pittsburgh (6.8 ms, 30) or Atlanta
(12.5 ms, 30). The first cable of each route fails with a chance of 1/50, and 95% of
the traffic must arrive within 10 ms. The eight cases deliver shares of 1, 1, 1, 0, 1,
1/2, 0 and 1 in time. In case 3 all three cables are cut and nothing arrives. In case
5 only Cleveland is cut, the traffic splits over the two routes of metric 30, and the
40 Gb/s through Atlanta are late. In case 6 Cleveland and Pittsburgh are cut and all
traffic takes the slow route. Cases 3 and 6 are equally bad, and the first of them is
reported.

### Worst case and scale

A maximum-scale question with failures has a scale for each case. `scale_worst_case`
in `netlab.metrics.model` returns the judged case with the least scale over all
studies of the question, with its study, maintenance state, number, causes, scale and
stop reason, and `max_scale_factor` returns only the scale. A case in which no scale
fits is the least of all. A case in which every multiple fits, for example because the
failure excuses every demand, sets no limit. If that is true of all judged cases and
the question has no `up_to`, the question is refused. The first study and then the
first case wins a tie.

With two separate 100 Gb/s paths and an offer of 80 Gb/s, the healthy maximum is 5/2
and the maximum after one cut is 5/4. Each case has its `scale` and a `stop_reason`.
The reason is `resolution` if the next multiple of the grid was tried and does not fit. With
`up_to` or `offer_range` the scale is a lower bound and `case.bound` is `None`. The
published outcome's `evidence` has every multiplier that the search tried.

The search excuses a flow if all its sources or all its destinations are down.
It rounds offers up and capacities down to whole units of the rate quantum `q`,
so a capacity of 10.5 counts as 10 at `q = 1`. The scale depends on that quantum.
In [failover.yaml](tests/data/models/failover.yaml), `margin_m3` finds 11/10 for
the healthy network and also with M3 down. The healthy case comes first and
wins the tie.

For the healthy network NetLab also names the
[bottleneck](docs/cli.md#what-holds-the-maximum-scale), the places whose links cannot
carry the traffic that has to cross them at the next step. It does so even when a
failure sets the least scale.

## Simultaneous maintenance tasks

The [study metric](docs/studies.md#what-a-report-can-read) `maintenance.max_concurrent`
gives the largest number of tasks of one plan in progress at any instant across
runs with positive weight. Each of those runs must cover its whole window.
Waiting time does not count. A task that ends at 10 s and another that starts
at 10 s give a peak of one. If the second starts at 9 s while the first is
still under way, the peak is two, even if this happens in just one draw.

## Equipment and comparison

The study metric `cost_power` relates the CAPEX and the operating power in watts of a
design to what it delivers. `cost_per_healthy_delivery` and
`power_per_healthy_delivery` divide by the healthy delivery.
`cost_per_reliable_delivery` and `power_per_reliable_delivery` divide by the healthy
delivery times the BW share at the report's `reliable_bw_level`, a
[share of events](#shares-of-events-and-shares-of-time). A CAPEX of 1,000, a
healthy delivery of 100 Gb/s and a share of 0.8 give 10 per Gb/s of healthy delivery
and 12.5 per Gb/s of reliable delivery. The reading records the rate unit and the
level.

Zero healthy delivery leaves the rates undefined. With positive healthy delivery
and a BW share of zero, the reliable rates are infinite. A median orders them
after every finite number. A claim requires finite numbers, so it cannot use
such a row.

A claim compares each row of a variant with the baseline row at the same coordinates.
A `difference` is tested against zero and a `ratio` against one. A `log_ratio` needs
positive values and reports the geometric mean of the ratios. Exact values are
combined exactly, and `exact_estimate` keeps the exact result beside the rounded
`estimate` where there is one. A pair with a missing value, or a baseline of zero in a
ratio, leaves the claim not established.

The test is a paired Student test. It needs at least two complete pairs and assumes
that the paired effects (differences, ratios or log ratios, as selected) are
normally distributed. If all pairs have the same effect, the claim keeps its
estimate and has no p-value. The same can happen when a statistic is too large
or too small for a float, and the claim then gives the reason. Set the
significance level in the report. It has no default.

Name the Holm family of claims before you run the rows. A claim that cannot be
established still counts in the size of its family. To show that two designs are
equivalent, give the claim an `equivalence_margin`, which adds two one-sided tests. For
a difference the margin m stands for the range `[−m, m]`, and for ratios for
`[1/(1+m), 1+m]`, so that 0.25 means 0.8 to 1.25. A test that finds no difference does
not show that the designs are equal.

## Calculate metrics on observations in Python

The same calculations accept plain numbers, without a model or a record. Use one unit
within a row, pass `None` for a missing reading, and count the repetitions of a draw in
`occurrences`. The healthy reference is a separate argument and not a draw.

| Calculation | Python module and function |
| --- | --- |
| Availability and bandwidth at a probability | `netlab.metrics.bandwidth.bandwidth_availability` |
| Median cost and power per unit of healthy and reliable delivery | `netlab.metrics.cost_rates.cost_power_rates` |
| Path stretch against each pair's least healthy path cost | `netlab.metrics.path_stretch.latency_stretch` |
| Paired difference and equivalence claims | `netlab.metrics.paired.compare_claims` |
