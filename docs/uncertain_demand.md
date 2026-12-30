# Plan for a forecast that can be wrong

A network that carries the forecast demand may still lose traffic if the forecast is
wrong. To find out how often and how much, describe the error of the forecast in the
demand and ask a placement question with `iterations`. NetLab then draws the demand many
times and reports the share of draws that lose traffic.

[This model](../tests/data/models/uncertain_demand.yaml) has one link and one demand of
80 Gb/s, and its study compares links of 100, 120 and 140 Gb/s:

```yaml
demands:
  traffic:
    source: A
    destination: B
    rate: 80
    scale: {mean: 1, distribution: lognormal, sigma: $sigma}
questions:
  risk:
    type: placement
    demands: traffic
    iterations: 1000
    seed: 7
    max_loss_ratio: 0.01
study:
  vars: {capacity: [100, 120, 140]}
  baseline: {capacity: 100}
  metrics: [draw_losses]
  significance: 0.05
```

`sigma` is the standard deviation of ln(actual / forecast), which you can estimate from
the errors of earlier forecasts. `mean: 1` says that the forecast is right on average.

```bash
netlab run tests/data/models/uncertain_demand.yaml --output-dir build/uncertain
```

The output for the first row, with the link of 100 Gb/s, is:

```text
uncertain_demand-1 capacity=100
  risk  violated in 105 of 1000 draws: max_loss_ratio 1% · healthy 80 Gb/s
        traffic lost in 11.7% of draws (95% interval 9.8% to 13.9%), 1.4% of the offered volume · 90% of draws with positive demand deliver at least 98.7% of their demand
        max_loss_ratio 1% broken in 10.5% of draws (95% interval 8.7% to 12.6%)
        uncertain demand: traffic lognormal, sigma 0.2
```

## What the lines say

| Part | Meaning |
| --- | --- |
| `traffic lost in 11.7% of draws` | `loss_probability`, the share of draws that lose any traffic. The healthy network at the mean demand is not a draw and has its own part, `healthy 80 Gb/s`. |
| `95% interval 9.8% to 13.9%` | The exact binomial interval at confidence 1 − `significance`. There is no default for `significance`, and without it the line has no interval. |
| `1.4% of the offered volume` | `lost_volume_ratio`, the volume lost in all draws divided by the volume offered in them. |
| `90% of draws with positive demand deliver at least 98.7% of their demand` | `satisfied_demand`, the share of its own offer that a draw delivers, after exclusions. A draw that offers nothing does not count. Set `bw_levels` in the study for shares of draws other than 90%. |
| `max_loss_ratio 1% broken in 10.5% of draws` | `violation_rate` of this limit. A [list of limits](https://github.com/networmix/NetLab-Model/blob/v0.5.0/docs/language.md) gives a line for each, with the demands that it selects. |

If the demands have several values of `priority`, the shares are given for all demands
together and for each value.

The verdict answers another question than the shares. It is `violated` if any case
breaks a limit, and the healthy network at the mean demand is one of the cases.

With drawn demand there is no BW@X and no BAC. Both divide by the healthy delivery at
the mean demand, so a draw that asks for less would look like a loss. For the same
reason `cost_power` prices only the healthy delivery. If the draws change only the
failures and not the demand, the output has the same lines, and each value of `priority`
also has its own BW@90 and BAC.

## Choose the reserve

The comparison at the end of the output puts the rows side by side:

```text
  share of draws losing traffic, 100: in 11.7% of draws (95% interval 9.8% to 13.9%), 1000 draws
  share of draws losing traffic, 120: in 1.8% of draws (95% interval 1.1% to 2.8%), 1000 draws
  share of draws losing traffic, 140: in 0.20% of draws (95% interval 0.02% to 0.72%), 1000 draws
```

Judge a row by the upper end of its confidence interval. Suppose the acceptable loss
probability is 2%. For 120 Gb/s, the observed share is 1.8%, but the upper end of the
95% confidence interval is 2.8%. These draws do not establish that the risk meets the
limit at that confidence level. For 140 Gb/s, the entire interval lies below the limit,
with an upper end of 0.72%. More draws generally narrow the intervals.

The three rows have the same demand in each draw, so the difference between them comes
from the capacity alone. If the draws differed, the comparison would say [in how
many](studies.md#pairing-and-results). `sigma`, `mean`, `headroom`, `traffic_matrix` and
the limits can be axes of a study in the same way as `capacity`.

## Check it by hand

This example is simple enough to compute. The link loses traffic when the demand exceeds
100 Gb/s, which is 1.25 times the mean. The logarithm of a lognormal factor with mean 1
is normal with mean -sigma²/2 and standard deviation sigma. The factor therefore exceeds
1.25 when a standard normal number exceeds

(ln 1.25 + 0.2²/2) / 0.2 = (0.2231 + 0.02) / 0.2 = 1.216,

which has a probability of 11.2%. The 1000 draws gave 11.7%, and their interval, from
9.8% to 13.9%, contains the exact value.

The mean loss is the demand above 100 Gb/s. As a share of the mean demand it is
Φ(-1.016) - 1.25 Φ(-1.216) = 0.1549 - 1.25 × 0.1120 = 1.5%, and the draws gave 1.4%.
