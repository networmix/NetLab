# Check metric calculations

The live verifier builds model jobs and opens their records with
`read_run`. It compares named placement, capacity, availability and
paired readings with independent calculations. Wire checks compare
emitted counts and proof fields separately from the public quantities.
The metric unit tests also use plain observations.

From the repository root in the project's development environment:

```bash
venv/bin/python -m pytest tests/metrics tests/test_dcbb_experiment.py
venv/bin/python -m pytest tests/test_run_model.py tests/test_model_metric_verification.py
venv/bin/python -m dev.verify_metrics --output build/live-metrics
```

Run `make check-ci` for formatting, lint, types and the full suite. Use
the [development environment](../docs/development.md) with `.[dev,sim]`.
The shared sizing test needs TopoGen's geography extra, included in `dev`.

## What to check

- Two disjoint paths have capacities 5 and 3. In the sixteen cut subsets,
  each path contributes only when both of its links survive. With subset
  weights 1 through 16, their total delivered weight is 170 and the normalized
  area is 5/32. The verifier also checks demand variants and matched draws
  across multiple seeds. It checks placement and capacity for each selected
  cut, then writes the verified summary and the paired metric version as JSON.
- For an offer of 8 on those paths, the healthy maximum scale is 1. Cutting
  the 5-unit route leaves a maximum scale of 3/8. The verifier checks the
  achieved scale and the delivered quantity at its best probe in each case.
- In the DC–BB study a plane outage leaves the two designs with the same
  fraction of offered demand (1/2), but different delivery (300 and 400 Gb/s).
  Its SVG counts the parallel wires as separate physical links.
- Compare bandwidth availability against the sampled occurrences. The
  separate healthy reference normalizes the curve and does not add a sample.
- Check cost and power against delivered bandwidth, not the declared offer.
  Missing latency readings must stay absent. Marginal cost bins do not
  establish delivered-path latency.
- Check paired comparisons with matched seeds, exact small effects and
  opposing effects whose mean is lost if each effect is rounded first.
  The study checks also distinguish single-row time measurements from
  paired claims with incompatible horizons.
- Use the independently saved plan for restart controls. Verify the same
  claim after reopening, then change only the report or an original input,
  or omit a planned refusal. Use standalone inspection to confirm the
  separate run remains readable. See the [study plan guide](../docs/study_plan.md).

The [fixture inventory](../tests/data/README.md) documents the model inputs.
The [metric reference](../metrics.md) describes the readings and denominators.
