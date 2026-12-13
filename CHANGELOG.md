# Changelog

## [0.8.0] - 2026-12-13

**BREAKING** NetLab runs NetLab-Model documents. Use `netlab run` for authored models and `netlab build` for NetLab-TopoGen recipes. Both answer questions and write one `netlab-run/2` record per row. Start with the [command-line examples](README.md#run-and-build-models-from-the-command-line).

### Changed

- **Installation**: **BREAKING** NetLab requires NetGraph (`ngraph>=0.28.0,<0.29`), `netlab-model>=0.3.0,<0.4`, `netlab-topogen>=0.9.0,<0.10` and `networkx>=3.4,<4`. Install `netlab[sim]` for time questions (`netlab-sim[model]>=0.2.0,<0.3`).
- **Command line**: **BREAKING** Give each command an input file or directory and `--output-dir`. Use `--jobs` for concurrency. `--deadline SECONDS` sets the same limit for each build and answer task, with a separate clock for each task. Repeat `--question` on `run` to select questions.
- **Results**: **BREAKING** Replace archived scenario results and timing files with [run records](dev/ARCHITECTURE.md#run-records). Each answered question contains a `netlab-answers/2` document in `observation.document`. Durations and timeouts are in seconds.
- **Bandwidth**: **BREAKING** NetGraph rounds available capacity down and offers up. It refuses positive capacity below one quantum, including after a failure. Placements that use a `max_scale` answer inherit its quantum.
- **Sampling**: **BREAKING** The same seed can produce different draws. Set the study seed in the model. `netlab run --seeds` varies the selected drawn time questions in a single model file.
- **Availability**: Normalize each case to the row's healthy delivery and cap the share at one. The healthy case contributes only its actual weight. Cost and power rates use each row's own healthy and reliable delivery.
- **Paired tests**: **BREAKING** Use `compare_claims` with an explicit `alpha` in place of `paired_t`. Zero spread gives no p-value. `holm_adjust` keeps unavailable tests in the family. Equivalence needs a positive margin and two one-sided tests.
- **Research projects**: **BREAKING** Use `netlab autoresearch init MODEL --output DIR`. Replace `base_scenario.yml` and placeholders with `base_model.yml` and model `vars`, or specify a `generator: module:function` returning a `Candidate` in `config.yml`. Set the mock seed there instead of using `run --seed`.
- **Research objectives**: **BREAKING** Specify a `reading` and, for question metrics, a `question` in place of a result path. Constraints and scores use exact values. The log stores the exact score as `exact_score`. Infeasible candidates retain their score but cannot win. See [Search model variants](README.md#search-model-variants).
- **Research inputs**: Project YAML and proposals follow NetLab-Model syntax. Quote ambiguous values such as `on` or `4e1` when they mean text. Put proposed values under `params`. NetLab checks the default candidate before starting and refuses damaged logs, invalid notes and changed inputs on resume.
- **Research runs**: The seeded mock resumes the same sequence of proposals across restarts. A resumed run finishes pending notes and rebuilds `best_hypothesis.yml`. The command prints newly logged entries.
- **Parameter sweeps**: **BREAKING** Specify the project directory and `--output`. Use `sweep --param NAME` or `cross-sweep --params A B` for template parameters. Set draw counts in the model instead of using `--iterations`.
- **Research API**: **BREAKING** Pass a loaded `Project` to `RunConfig` and call `SeededMockBackend()` without arguments. Its `generate` method takes the project before the prompt. Log and memory writes reject invalid entries.
- **Logging**: **BREAKING** Set `NETLAB_LOG_LEVEL` to a standard level name such as `INFO` or `DEBUG`. `set_global_log_level` also accepts numeric levels. Invalid names raise `ValueError`.

### Added

- **Python**: [Run selected questions](README.md#run-a-netlab-model-model-in-python) and their prerequisites in process with `netlab.simulation.run_model`. Read attached answers, located refusals and missing inputs separately.
- **Jobs**: Run `ModelJob` rows with `run_jobs` or build them with `run_pipeline`. Workers run independently. NetLab publishes each record atomically and rejects overlapping destinations and symlink output files.
- **Records**: Inspect the effective model, build steps, package versions, failure cases and metric versions. [Reuse checks](docs/run_record_identity.md) require complete answers and verifiable installations.
- **Verdicts**: Both commands print placement verdicts, including the worst delay group for multi-case studies with traffic, and the least maximum scale across judged cases. A violated bound is a valid answer.
- **Time runs**: [Answer `loss_over_time`](docs/time_runs.md) with NetLab-Sim, including maintenance gates, delivery intervals and forwarding captures. `time_metrics` reads worst and weighted loss and convergence from an answers document.
- **Failure policies**: `build_failure_policies` puts designs on one weight scale and checks shared modes. Length-based rates use the model's length unit. See [Failure policies](docs/failure_law.md).
- **Studies**: Use `netlab.readings`, `measure` and `compare` to [compare planned rows](docs/studies.md). A pair differs along the comparison axis and has the same other coordinates. Each claim uses answers in one rate unit. Records must match the requested metric versions. `netlab.check_row` checks the row's model and declared build steps. For rows that did not complete, only the row identity and coordinates are checked against the plan.
- **Metrics**: Read bandwidth availability, scale and priced equipment from records or calculate [metrics](metrics.md) on plain observations. `placement_bandwidth` returns the exact event area. Specify `probabilities` and name the study when several are available.
- **Path stretch**: Compare delivered path costs with each flow's least healthy path cost. `best_path_share` counts exact matches. The two threshold shares use inclusive limits of `6/5` and `3/2`.
- **Examples**: The [DC–BB study](experiments/dc_bb_interconnect/README.md) compares failures and draws the topology from the published records.

### Removed

- **Scenario tools**: **BREAKING** Replace `netlab.simulation.run_simulation` with `ModelJob` and `run_jobs`, and `simulate` with `netlab.simulation.run_model`. For the network summary formerly provided by `inspect_scenario`, use `ngraph inspect MODEL`. The scenario batch and experiment APIs, archived-result readers, `netlab metrics` and `netlab test` are gone. Use `measure` and `compare` with run records.
- **Research**: **BREAKING** Removed the DC–BB scenario generator, `autoresearch structural-analysis`, the generation and analysis loops, `HypothesisMerger` and `metrics_report`.
- **Visualization**: **BREAKING** Removed `GraphVisualizer.from_results`, `render_svg_split`, `split_disconnected_components`, `layout_column`, `layout_grid` and `merge_layouts`.
- **Utilities**: **BREAKING** Removed `get_logger`, `load_run_record`, `write_csv_atomic`, `package_provenance`, `ensure_run_identity`, `cache_path`, `cache_matches` and `record_cache`.
- **Dependencies**: NetLab no longer installs pandas, matplotlib, seaborn or rich.

## [0.7.0] - 2026-11-04

### Changed

- **Dependencies**: Require `ngraph>=0.27.0,<0.28` and `netlab-topogen>=0.7.0,<0.8`.

## [0.6.1] - 2026-11-02

### Changed

- **Installation**: NetLab is published on PyPI; install with `python -m pip install netlab` in its own virtual environment.
- **Packaging**: The source distribution no longer ships tests that need repository-only resources.

### Fixed

- **Development**: Make locates the project's virtual environment when invoked from another directory with `make -C`.

## [0.6.0] - 2026-10-29

### Changed

- **BREAKING**: **Dependencies**: Require `ngraph>=0.26.0,<0.27` and `netlab-topogen>=0.6.1,<0.7`, which replaces TopoGen.
- **BREAKING**: **Scenarios**: Workflows use NetGraph 0.26 keys: `alpha_tolerance`, `workers`, `outputs.cost_distribution`, `preset`.
- **BREAKING**: **TopoGen configs**: Drop `build.tm_sizing.flow_placement`; traffic uses `TE_MAXFLOW_UNLIM` instead of `TE_WCMP_UNLIM`.
- **BREAKING**: **Input formats**: Read NetGraph 0.26 results: named steps, sampled cases, units of `units_report.q`, MSD `alpha_feasible`.
- **BREAKING**: **Metrics**: `netlab metrics` requires each result's run record, `<name>.results.run.json`, with every step's wall time.
- **BREAKING**: **Research**: Objectives read `steps.msd_baseline.result.alpha_feasible.value`; `init` writes that path.
- **BREAKING**: **Python API**: `compute_iter_ops` and `analyze_one_seed` take the run record; `pair_totals` takes the results, step and case.
- **Runs**: A run whose MSD search finds no feasible multiplier fails with the reason `none_feasible`.
- **Metrics**: Bandwidth follows NetGraph 0.26's whole units of `q`, and `random` failure rules draw per matched entity.
- **Metrics**: TE latency percentiles and shares read NetGraph's marginal cost curve; WES uses each row's mean path cost.
- **Metrics**: Provenance records NetLab's `commit` (clean checkout or GitHub install) and `dirty`, not its install URL; null if unknown.
- **Docs**: Explain samples and the baseline reference, bandwidth units, run records and TE latency; examples say when they need network.
- **Internal**: Regenerate fixtures with run records on the published packages; dev and workspace scripts use `netlab_topogen`.

### Added

- **Runs**: Run records store each step's wall time, measured by NetLab, as `step_durations_sec`; `tm_duration_*` read it.

### Removed

- **Python API**: Remove `expand_flow_results` and `flow_occurrence_count` from `netlab.metrics.common`.

## [0.5.0] - 2026-10-25

### Fixed

- **Experiments**: DC-BB `summary.json` and `--compare` report `alpha_star` as the median over seeds, plus `alpha_star_by_seed`; zero shows as `0.00`.
- **Research**: Generated DC-BB workflow steps inherit the scenario seed, so `netlab autoresearch run --seed` changes failure sampling.
- **Research**: The DC-BB `program.md` example returns integer `g_abc1` and `g_xyz1`, which the parameter template accepts.

### Changed

- **Dependencies**: Use TopoGen 0.5.2 with `ngraph>=0.24.1,<0.25.0`.
- **BREAKING**: **Experiments**: The DC-BB workflow names its MSD step `msd_baseline`; read `steps.msd_baseline` in its results.
- **BREAKING**: **Experiments**: Rename the two-plane topology to `dc4x9_bb2x4_bb2x4_dc4x9_two_to_one`, matching its backbone grid.
- **Docs**: Explain setup, metric calculations and research workflows with self-contained examples and reproducible checks.
- **Internal**: Remove the unused DC-BB `blueprints/blocks.yml`.

## [0.4.1] - 2026-10-25

### Changed

- **Dependencies**: Require `ngraph>=0.24.1,<0.25.0` and use TopoGen 0.5.1 to stay on the supported NetGraph API.

## [0.4.0] - 2026-10-04

### Changed

- **BREAKING**: **Execution**: Use TopoGen `3bf0fa4a` and NetGraph `>=0.24.0` through their Python APIs, with a local process queue. TopoGen and NetGraph executable overrides are removed.
- **BREAKING**: **Scenarios**: `netlab build` now produces seeded scenarios. Supply existing corridor MultiGraphs with `--graphs-dir`. Placement workflows inherit the scenario seed unless a step sets its own.
- **BREAKING**: **Python API**: Import metrics from `netlab.metrics`; the top-level `metrics` package is removed.
- **BREAKING**: **Input formats**: Require list-form workflows and current NetGraph result fields: MSD `source`/`target`/`volume` under `msd_baseline`, timing in `metadata.duration_sec`, and graph `edges`. Failure patterns require a positive integer `occurrence_count`.
- **BREAKING**: **Metric files**: Preserve full endpoint names and bandwidth above baseline; write unavailable numbers as `null`. Research logs use `bw_p99_pct` for availability. See [metrics.md](metrics.md) for output fields and definitions.
- **BREAKING**: **Research**: Templates require `params`, and programmatic generators receive typed values. Resuming requires matching inputs, seed, and dependencies; use a new output directory when these change.

### Fixed

- **Bandwidth**: Correct availability thresholds and failure-pattern weighting. Sum priority classes without merging distinct endpoints, and keep complete outages in the samples.
- **Latency and comparisons**: Use each endpoint pair's baseline path cost and compare matching seeds. Fix errors caused by measurement scale and inconsistent baseline selection in tables and plots.
- **Runs and reports**: Enforce timeouts, reject stale cached results, and return a failing CLI status when a task fails. Publish complete metric reports only after successful analysis, preserving the previous report on failure.
- **Research**: Rank minimized objectives correctly and prevent infeasible candidates from winning. Allow failed hypotheses and sweep entries to be retried.

### Added

- **Workspaces**: Superset setup installs a development environment and copies missing `.env` files; Run executes `make check-ci`.

## [0.3.0] - 2026-03-26

### Fixed

- All metric modules now expand deduplicated flow_results by `occurrence_count` before statistical computation
- Removed dead `iteration_metrics` extraction from iterops (field never existed in ngraph)

### Added

- Per-direction BAC (`per_flow` field on `BacResult`) for directional asymmetry analysis
- Shared utilities in `metrics/common.py`: `expand_flow_results`, `canonical_dc`, `baseline_demand_map`
- Mini DC-BB verification scenario with hand-calculated metric assertions
- DC-BB autoresearch framework: scenario generator, structural analysis, parametric sweep, generation loop
- CLI subcommands: `netlab autoresearch structural-analysis`, `sweep`, `cross-sweep`

### Changed

- Scenario generator produces per-mode TMP workflow steps (`tm_lh_path`, `tm_combined`, etc.) instead of single `tm_placement`

## [0.2.2] - 2026-03-15

### Changed

- Relicensed from AGPL-3.0 to MIT

## [0.2.1] - 2026-02-02

### Added

- `experiments/dc-bb-interconnect/` - DC-backbone interconnect analysis experiment with multiple topology scenarios
- `netlab.__version__` - Runtime version access via `importlib.metadata`

### Fixed

- Replaced incomplete LICENSE file with full AGPL-3.0 text

## [0.2.0] - 2025-12-06

### Changed

- **BREAKING**: Minimum Python version raised to 3.11
- **Dependencies**: Updated ngraph to >=0.12.0

## [0.1.0] - Previous Release

Initial release of NetLab metrics and analysis tools.
