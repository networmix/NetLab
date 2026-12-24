# Plan for a forecast that can be wrong

How often does the network fail if the demand forecast is wrong, and how much
traffic does it lose then? Write the error of the forecast into the demand, ask
a placement question with `iterations`, and read the share of draws that lose
traffic.

[This model](../tests/data/models/uncertain_demand.yaml) has one link and one
demand of 80 Gb/s. Its three rows give the link 100, 120 and 140 Gb/s.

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

`sigma` is the standard deviation of ln(actual / forecast). Take it from the
errors of earlier forecasts. `mean: 1` says that the forecast is right on
average.

```bash
netlab run tests/data/models/uncertain_demand.yaml --output-dir build/uncertain
```

The first row prints these lines.

```text
uncertain_demand-1 capacity=100
  risk  violated in 105 of 1000 draws · healthy 80 Gb/s
        traffic lost in 11.7% of draws (95% interval 9.8% to 13.9%), 1.4% of the offered volume · 90% of draws with positive demand deliver at least 98.7% of their demand
        max_loss_ratio 1% broken in 10.5% of draws (95% interval 8.7% to 12.6%)
        uncertain demand: traffic lognormal, sigma 0.2
```

## Check it by hand

The link loses traffic when the demand passes 100 Gb/s, 1.25 times the mean. The
logarithm of a lognormal factor with mean 1 is normal, with the mean -sigma²/2
and the deviation sigma. So the factor passes 1.25 when a standard normal number
passes

(ln 1.25 + 0.2²/2) / 0.2 = (0.2231 + 0.02) / 0.2 = 1.216,

which has the chance 11.2%. The 1000 draws gave 11.7%, and the interval from
9.8% to 13.9% holds the exact chance.

The mean loss is the demand above 100 Gb/s. As a share of the mean demand it is
Φ(-1.016) - 1.25 Φ(-1.216) = 0.1549 - 1.25 × 0.1120 = 1.5%. The draws gave 1.4%.

## Choose the reserve

The comparison counts the draws of each row.

```text
  share of draws losing traffic, 100: in 11.7% of draws (95% interval 9.8% to 13.9%), 1000 draws
  share of draws losing traffic, 120: in 1.8% of draws (95% interval 1.1% to 2.8%), 1000 draws
  share of draws losing traffic, 140: in 0.20% of draws (95% interval 0.02% to 0.72%), 1000 draws
```

Choose by the upper end of the interval. If traffic may be lost in 2% of cases,
120 Gb/s is not shown to be enough: the draws leave up to 2.8% open. 140 Gb/s is.
More draws narrow the interval.

All three rows meet the same demand in each draw. If they did not, the comparison
would say in how many draws the demand differs. It counts apart the draws that only
the longer of two samples has. `sigma`, `mean`, `headroom`,
`traffic_matrix` and the limits can be axes of a study too, in the same way as
`capacity` here.

## What the lines say

| Part | Meaning |
| --- | --- |
| `traffic lost in 11.7% of draws` | `loss_probability`: the draws that lose any traffic, out of all draws. The healthy network at the mean demand is not one of them. It has its own part, `healthy 80 Gb/s`. |
| `95% interval 9.8% to 13.9%` | The exact binomial interval at confidence 1 − `significance`. The setting has no default. Without it the line has no interval. |
| `1.4% of the offered volume` | `lost_volume_ratio`: the volume lost over all draws, divided by the volume offered. |
| `90% of draws with positive demand deliver at least 98.7% of their demand` | `satisfied_demand`: what a draw delivers of its own offer, after exclusions. A draw that offers nothing does not count. `bw_levels` in the study settings gives other shares than 90%. |
| `max_loss_ratio 1% broken in 10.5% of draws` | `violation_rate` of this limit. A [list of limits](https://github.com/networmix/NetLab-Model/blob/v0.5.0/docs/language.md) gives one line for each, with the demands that it selects. |

If the demands of the question have several values of `priority`, the shares are
given for all of them together and for each value.

With drawn demand there is no BW@X and no BAC. Both divide by the healthy delivery
at the mean demand, so a draw that asks for less would look like a loss. For the
same reason `cost_power` gives a price of the healthy delivery only. If the draws
change only the failures, each value of `priority` has its own BW@90 and BAC.

The verdict is a different answer: it is `violated` if any judged case breaks a
limit, also the healthy network at the mean demand. The same lines describe a
question whose draws change only the failures.
