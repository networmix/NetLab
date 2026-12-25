# Check metric calculations

`dev/verify_metrics.py` checks NetLab's metrics against values that are derived
without them. It runs model jobs on small networks whose answers can be worked
out by hand, opens the records with `read_run`, and compares placement,
capacity, availability, cost and paired readings with the independent
calculation. Where a record holds counts and evidence of its own, such as the
history of a scale search, these are checked separately from the public
quantities. The unit tests in `tests/metrics` cover the same calculations on
plain observations.

Set up the [development environment](../docs/development.md) with `.[dev,sim]`
and run the checks from the root of the repository:

```bash
venv/bin/python -m pytest tests/metrics tests/test_dcbb_experiment.py
venv/bin/python -m pytest tests/test_run_model.py tests/test_model_metric_verification.py
venv/bin/python -m dev.verify_metrics --output build/live-metrics
```

The last command writes its records and the summary `verification.json` to the
output directory. `make check-ci` runs formatting, lint, types and the full
suite. The sizing test in that suite needs TopoGen's geography extra, which
`dev` includes.

## What to check

A change to a metric should keep these results, or explain why they change.

- **Weighted cuts.** Two disjoint paths have capacities 5 and 3, and each
  contributes only if both of its links survive. Over the sixteen subsets of
  cut links, with weights 1 to 16, the delivered traffic multiplied by the
  weight adds up to 170, which is a normalized area of 5/32. The verifier
  checks placement and capacity for every subset.
- **Maximum scale.** With an offer of 8 on those paths the healthy maximum
  scale is 1, and 3/8 with the 5-unit route cut. The verifier checks the scale
  and the traffic delivered at its best probe in each case.
- **Demand variants and seeds.** The same network is run with priorities, with
  pairwise and combined demands, in both directions, without a failure study
  and with every link cut. Three designs then run with five matched seeds, and
  the paired statistic is compared with its closed form.
- **Different offers.** In the DC–BB study the loss of a plane leaves both
  designs with half of their offered demand, but with 300 and 400 Gb/s of
  delivery. The drawing of that study shows parallel wires as separate links.
- **Bandwidth availability.** The curve has one sample for each draw. The
  healthy case only normalizes it and is not a sample.
- **Cost and power.** They are divided by the delivered traffic, not by the
  declared offer.
- **Latency.** A missing reading has to stay missing. Bins of marginal cost do
  not establish the latency of delivered paths.
- **Paired comparisons.** They need matched seeds. Small effects have to stay
  exact, including opposite effects whose mean would be lost if each were
  rounded first. A time measurement of a single row is valid by itself, while a
  paired claim over different horizons is not.
- **Restart.** With an independently saved plan, a claim has to come out the
  same after the records are reopened. It has to be refused if the report or an
  original input has changed, or if a planned refusal is left out, although
  each run can still be read by itself. See the [study plan
  guide](../docs/study_plan.md).

The [fixture inventory](../tests/data/README.md) describes the models that the
tests use, and the [metric reference](../metrics.md) the readings and their
denominators.
