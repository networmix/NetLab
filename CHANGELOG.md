# Changelog

## [Unreleased]

### Breaking

- **Dependencies**: Require NetLab-Model 0.3 (`>=0.3.0.dev1,<0.4`), NetGraph 0.28 (`>=0.28.0.dev2,<0.29`), and NetLab-TopoGen 0.9 (`>=0.9.0.dev1,<0.10`). The `sim` extra requires `netlab-sim[model]>=0.2.0.dev2,<0.3`.
- **Execution**: NetLab now answers static model questions through the integrated NetGraph front end. Removed the old scenario batch and experiment executors, scenario-based build and run commands and branch model judge.
- **Bandwidth**: The engine rounds available capacity down and offers up. A direction with positive capacity below one quantum is refused, including after a case reduces it. Placement and recorded replay use these rules.
- **Scale dependencies**: A placement that reads a maximum-scale answer uses the search quantum. A different fixed resolution is refused.
- **Drawn studies**: The same seed can produce different draws when upgrading. Exact studies are unchanged.
- **Research**: `netlab autoresearch init`, `run`, `sweep` and `cross-sweep` work on NetLab-Model documents. A project has `base_model.yml` (was `base_scenario.yml`) or a `config.yml` `generator` returning a `Candidate`; `generation_mode`, `generator_module`, `generator_function` and `config_class` are removed. Objective metrics name a `reading` and a `question` instead of a result `path`, one question is read one way, constraints compare exact values written as decimals or fractions, the best entry is chosen on exact scores (logged as `exact_score`), and an infeasible entry is no longer penalized in its score. The default candidate is checked with its recipe, within the build deadline, before any run. A run or sweep refuses to continue, at every call, when a scored candidate would read other inputs (each entry logs their digests as `inputs`), and refuses a row whose worker read other bytes than were digested at submission, at any of its reads of a file; the log identity includes `netlab-model`, each package's commit or file source, the reflection interval and the project's `config.yml` as read, and a package change names the package and both versions or sources. The start check reads a model file and runs a recipe in a worker within the build deadline, sending only the steps the recipe names, and takes any mapping a job takes. Int ranges and steps stay exact integers, also in the prompt (`range [100, 1000]`). `sweep --param` and `cross-sweep --params` vary template parameters instead of DC-BB sides; `--iterations` is removed. The DC-BB scenario generator, its research project and the idea-to-scenario generation loop are removed.
- **Research projects**: A `base_model.yml` is a model whose top-level `vars` the parameters set, read as `$name`; `${{name}}` placeholders are removed. `init` makes each number or single-line text in the model's `vars` a parameter fixed at its written value, and writes `seed: 1` to `config.yml`. The `mock` backend's seed is `config.yml`'s `seed`: `run --seed` is removed, and the mock refuses a project without a seed. Every project file and proposal is read under the model language's reading rules, and a refusal names the file or the response, the line and the column: a duplicate key, a scalar YAML 1.1 and 1.2 read differently (`012`, `on`, `4e1`), `null`, a file that is not a map, `constraints` that is not a list, enum values that are not a list, a flag or a float as an int bound or step, a default the parameter does not take, a `reading` that is not text, and a `generator` or `steps` reference that is not written `module:attribute` with the module named in full, has no source file, or does not name a function or a mapping of steps are refused. `init` and the `mock` backend quote every text they write, so a question or value `'4e1'` stays text. A proposal holds only `params`, in at most one YAML block; values written at the top level are refused. A candidate's model document is identified as the model module writes it and its recipe in step order, so reordered steps or routes stop reuse; a run checks every success, infeasible and cached entry before it resumes. `inputs` keys a file's digest as `file <path>`, apart from `model document` and `recipe`. When checking a result for reuse, NetLab compares its recorded file keys with `file <path>` and refuses a mismatch. A damaged line of `experiment_log.jsonl` or of a `memory/` notes file is refused with its file and line, never skipped or cut off: a JSON member written twice at any depth, a log field of another type (NaN or infinity, a map key that is not text, a parameter value that is not a number, text or flag; metadata `packages` that are not a map of version, source and content) and a note field of another type (evidence that is not a list of experiment ids) are refused, naming the field, and a reflection's note of another shape is skipped. The same checks run before each write. An integer parameter is compared as an integer: `10**309` on a range of 0 to 4 is out of range. A log entry carries every field with its type, and a scored entry its exact score. `netlab autoresearch structural-analysis` and its DC-BB layout enumeration are removed.
- **Research Python API** — Removed `HypothesisMerger`, `RunConfig.seed`, and the `dcbb_config` and `structural_analysis` modules. `SeededMockBackend` takes no arguments and is no longer an `LLMBackend`: a run passes its project to `generate(project, prompt, system)` with each request. `Project` adds `config`, the read `config.yml`, whose `seed` is `Project.seed`, and takes a loaded model for `base_model`; `load_project` makes the directory absolute. `RunConfig` takes the loaded `Project` as `project` instead of `project_dir`. `ExperimentLog.append` and `write_config_hash`, and `ResearchMemory.add_insight`, `add_dead_end`, `update_insight` and `save`, raise `ValueError` for a record of another shape and write nothing.
- **Metrics** exclude the healthy reference from bandwidth draws and cap availability at the healthy delivery. Cost and power rates use healthy delivery and reliable delivery per seed.
- **Comparisons** report no p-value for zero spread, retain unavailable claims in declared Holm families, and require a margin and paired equivalence test for an “on par” claim.
- **Paired inference**: `paired_t` is removed; paired claims go through `compare_claims`, whose results report `status` (`tested`, `zero spread` or `not established`) and `None` for a value they cannot give. `holm_adjust` takes `None` for an unavailable test and refuses NaN. `paired_comparison` and `paired_normalized` require a keyword-only `alpha`, and `paired_comparison` and `unusable_seed_value` no longer take `metric`. A seed value is a real number (Python's, or a NumPy integer or float), `None` or `Unavailable`; a boolean, a NumPy duration or date (`timedelta64`, `datetime64`) or any other value is refused with its seed and side.
- **Time metrics**: `time_metrics` takes a NetLab-Model answers document, has NetLab-Model check it, and returns each `loss_over_time` question's metrics, one per study. A run whose loss evidence is missing is refused at its place instead of reading as no loss.
- **Failure cases**: Published static answers are NetLab-Model's projection. Study `state` names maintenance tasks by address and `drained` uses address-based `hard` and `soft` target groups. `down` and `drop` each list `nodes`, `links` and `edges` by model address instead of model row (`down.drop_nodes` and `down.drop_links` move to `drop`), and `circuits` lists `{link, carrier, down}`. `down_edges`, `drop_edges` and `down_circuits` are removed. `causes` holds `{failure, effect, element}` records and `trace` replaces `first_draw`. Whole case chances are integers. Drawn studies include `seed` and `iterations`. In time answers, a run's `case` comes from the module and an outage event's `cause` is `{cause, interval}`.
- **Run records**: The record schema is `netlab-run/2`. Each answered question keeps NetLab-Model's answers document (`netlab-answers/2`) as `observation.document`, in the module's case form: a placement's `demands`, `rows`, `totals` and `scopes`, with `loads` in rate units; a replay's and a maximum flow's `pairs`; a maximum scale's `scale`, `stop_reason`, `best_probe`, `bound` and `history`, each probe with its totals. The record check has NetLab-Model check each document and binds it to its question, type and solver, to the record's model view and installed package versions, and to `expected.answer_sha256`; each failed binding is named. The check does not derive a document again from the model, so a document edited and sealed again with a recomputed digest is outside what it guards. A placement `cost_distribution` reading is NetGraph's `delivered_by_path_cost`, with bins `cost`, `physical_path_cost` and `delivered_units`; a forwarding replay refuses it. The `reference_cost` output keeps NetGraph's least healthy path cost of each placement row of a computed placement, in row order, as `observation.reference_cost` under its own digest. A record with a timed answer names its time metrics version in `provenance.time_metrics_version`, and `provenance.metrics` keeps exactly the versions the row was run for, so `measure` and `compare` read a record with static and timed answers. A row's `metrics` that names another `time_metrics` version than NetLab computes is refused before the row runs. `netlab-run/1` records are refused; there is no compatibility path, so republish them.
- **Model studies**: `latency_stretch` is established from the record (metric version 2, so `compare` refuses records run for version 1). Its one reference is each placement row's least path cost in the healthy network under the placement's transit rules, and the reading records it as `reference: least_healthy_path_cost`; `netlab.metrics.path_stretch.latency_stretch` takes that cost per pair as a required `shortest` and no `reading`, `PathStretch` has no `reading`, and the `netlab.metrics.path_stretch.Reading` type alias is removed. Its claims name `latency_stretch.healthy_<s>` or `latency_stretch.failure_<s>` for `p50`, `p95`, `p99`, `WES`, `SLO_1_2`, `SLO_1_5` or `best_path_share`; the plain `latency_stretch` claim is refused. The report needs a `placement` question, and `readings` turns on the `cost_distribution` and `reference_cost` outputs. A study under a soft drain is not established. When no weighted case delivers traffic, the healthy values stay and the failure values are `null`; an established reading with a `null` value has a `reason` beside its `value`. A stored reference that does not match its digest fails the record check.
- **Metrics**: The archived-result readers, `netlab metrics` and `netlab test` are removed. Compare named metrics from `netlab-run/2` records in Python. The DC–BB study now reads run records for failure comparisons and topology SVGs.
- **API**: `GraphVisualizer.from_results`, `netlab.autoresearch.analysis_loop` and `metrics_report`, `load_run_record`, `write_csv_atomic` and `package_provenance` are removed.
- **Run records**: A placement question with a bound keeps the module's verdict and violation rows in its answer; with `max_delay` the answer also keeps `delay_bounds`, `delay_percentile` and `time_unit`, and each judged case keeps `delay_within`. NetLab-Model's check ties the counts to the bound groups and to the demands, the violation rows to measured cases and the verdict to the rows; NetLab does not judge the counts against the bound. The record check, the readings and the verdict line share this check, and an error names the question and, for the module's check, the place in the document.
- **Metrics**: Every reading in `netlab.metrics.model`, `placement_bandwidth` and `equipment_totals` included, runs the record check on the whole record first and raises `ValueError` for a record it refuses, so no reading returns a value for such a record. Only completeness is not required: a question the runner refused or could not answer, stored as the runner writes it (no request or answer, and refusals that name their rule or missing inputs that are names), reads as `None`, and a time window that stopped early does not stop the other questions' readings. Any other status, no status, or such a status beside an attached request or answer fails the check. `netlab run` and `netlab build` check each completed record once before printing its lines and exit 1 with the check's error for a record it refuses, also when none of its questions prints a line. An error of the record check names its question. The question lists must be lists, and each question the row's settings name must be published: a record that lost a named question is refused, while a model without questions still reads. `placement_bandwidth` no longer reads a case without an answer as missing delivery; such a record fails the check. `equipment_totals` raises for a row that did not complete.
- **Readings**: A record must carry the `netlab-run/2` schema, and a question the record does not list is an error instead of a question without an answer. A placement reading of a question with several studies needs the study's name, in `placement_bandwidth(..., study=)` and as a report's `failure_study`, also for the healthy readings; a name that studies in several maintenance states share is an error. A report names the study of a maximum-scale question with several studies as `max_scale_study`; `failure_study` names the placement's, and each name reaches every check that reads its question. `scale_worst_case` reads the least scale over all of a question's studies and takes no study. `bound_availability`, `delay_within`, `delay_worst_case`, `scale_at_probability` and `disconnected_pairs` are removed, with their result types `BoundAvailability` and `Disconnection`; the verdict lines of `netlab run` and `netlab build` are unchanged. `netlab.run_record.violations` is removed: the verdict lines read the answer's `violations` of each study and maintenance state.
- **Run records**: Field names carry no unit. `duration_s` is renamed `duration` on records, questions and builds, and `timeout_s` is renamed `timeout` in `settings` and builds. The record check requires these row, build and question timings, each in seconds or `null`: a record without them is not of the current form, is refused and has no reuse key. The record check also refuses a record of another schema or without one, as `run_key` does. Steps that NetLab runs record `duration`; prebuilt steps have none, and the record check does not read step timings. Records published before this change get no reuse key and fail the check. `lookup_run_record` is removed.
- **Model jobs**: A question whose requested output NetGraph cannot publish with its answer, such as `loads` of a maximum-scale search, is refused with rule `unpublishable-output` at `<outputs>`; a maximum-scale search publishes its best placement's `edge_flows`. `reference_cost` is kept for computed placements only.
- **Model studies**: A report with claims names their `significance` level, between 0 and 1; there is no default, and each claim's result records it. `compare_claims` takes `alpha` with no default. Cost and power rates are named by their denominator, `cost_per_healthy_delivery`, `power_per_healthy_delivery`, `cost_per_reliable_delivery` and `power_per_reliable_delivery`; they use the row's rate unit, any unit and not Gb/s only, and the reading records the unit and the `reliable_bw_level` it used. Every row of a claim must answer its question in the same rate unit, whatever the metric (shares, scales and stretches included) and whether or not the row's value is available; `compare` checks this before it reads any value and names the rows and units. A reliable delivery of zero gives infinite reliable rates with the reason "no reliable delivery at level …", which a claim reports for that row; no metric name decides a reason. Equipment totals must be the exact nonnegative numbers the worker writes; a boolean is refused. `cost_power_per_gigabit`, `bandwidth_share`, `area_gain_by_mode`, `Availability.basis`, `Availability.at` and `bandwidth_availability`'s `weight_total` are removed, with the result types `BandwidthShare` and `AreaGain`, the `DeliveryObservation.mode` field and the constants `NO_RELIABLE_BANDWIDTH` and `RELIABLE_RATE_FIELDS`. `CostPowerPerGigabit` and `COST_POWER_PER_GIGABIT_VERSION` are now `CostPowerRates` and `COST_POWER_RATES_VERSION`, and `CostPowerObservation.bw_at_999` is now `reliable_share`.
- **Model studies**: `compare` and the DC–BB study bind each record to its planned row with `netlab.check_row(row, record)`, which reads only the plan's row: the row's name and coordinates, its declared build steps, equal in type and value at every level (`True`, `1` and `1.0` differ, and so do the keys `1` and `"1"`), and the digest of the model NetLab-Model writes for the row, also for a record that carries a build. A record left from another version of the row's model is refused; a record built by a recipe belongs to a row whose model is the recipe's output. Declared build steps need text keys at every level of their parameters, as the record's JSON keeps them; a row with any other key is refused before it runs. The DC–BB study names its swept coordinate `path-b`, as its model variable.
- **Failure laws**: Length-weighted modes use the model's declared length unit, kilometres when unstated, and NetLab does not convert lengths: the rate is per unit of that length. A row whose designs state different length units is refused when a mode is length-weighted.
- **Model studies**: Readings take their probability levels from the caller: `placement_bandwidth(..., probabilities=)` has no default. `alpha_star` is the healthy case's scale where its search stopped at the question's resolution; a search that stopped at `up_to` or at the offer range gives only a lower bound and the reading is not established, as is a healthy case in which every multiple fits. A case in which every multiple fits (stop `unbounded`) sets no limit in `scale_worst_case`, `max_scale_factor` and the CLI line; a maximum-scale question none of whose judged cases is limited, without `up_to`, is refused.
- **Research objectives**: A `bandwidth_area` metric of a question with several studies names one as `study`; without it the metric is an error located at the metric. The area reads no probability level.
- **Failure laws and recipes**: `build_failure_policies` takes built NetLab-Model models. Python recipe steps take and return built models.
- **Builds**: Recipes take TopoGen's `dc_power` and `rate_per_power` traffic parameters. A recipe step that fails is named by its position in the recipe, as TopoGen reports it.
- **Time runs**: NetLab passes the row's time outputs to NetLab-Sim as given; NetLab-Sim checks them.
- **Logging**: `set_global_log_level` takes a level number or a standard level name (`CRITICAL`, `ERROR`, `WARNING`, `INFO`, `DEBUG` or `NOTSET`, in any case), and `NETLAB_LOG_LEVEL` takes a level name; another value is refused with the setting's name instead of using INFO. `get_logger` is removed.
- **API**: `GraphVisualizer.render_svg_split` and `split_disconnected_components`, `layout_column`, `layout_grid` and `merge_layouts` in `netlab.visualize`, and `ensure_run_identity`, `cache_path`, `cache_matches` and `record_cache` in `netlab.artifacts` are removed.

### Fixed

- **Model jobs**: Each `max_scale` case records its search on the question's grid: the ordered probes with their totals, the best probe, the scale and the stop reason.
- **Model jobs**: Allow output directories reached through symlinks, including macOS temporary paths, while rejecting symlink output files and overlapping destinations.
- **Model runs**: `run_model` accepts an integer worker count or `None` for NetGraph's default.
- **Research**: The installed-package identities a research run resumes against include NetLab-Sim.
- **Builds**: NetLab builds the starting model and records its input digest from the same file bytes.
- **Builds**: A recipe file or start model file that cannot be read refuses its own row with rule `read-error` at the file; the other rows of the batch run.
- **Run records**: The record check requires a static answer's `failure_seeds` to be its studies' seeds, in order, each a whole number or `null` for a study that draws nothing. A missing or mistyped field inside the answer envelope is reported with the question and field path instead of a `KeyError`. A missing observation marks the question incomplete.
- **Installation**: NetLab declares NetLab-Model for model runs and NetworkX for the base `netlab.visualize` module. A run that needs Sim on a static installation reports the missing `sim` extra before solving any questions.
- **Run records**: An ordinary `pip install` gets reuse keys. Cached bytecode needs no `RECORD` hash. The cache the running interpreter would load for a verified source, where it puts it (optimization level, `sys.pycache_prefix`) and under its hash-check mode, must hold that source's code, or the row names the file and gets no reuse key. Bytecode the loader would not run, including a `.pyc` beside its module's source, is ignored; a `.pyc` whose module has no source needs its own hash.
- **Metrics**: Path stretch is an exact ratio of path cost to reference. `best_path_share` counts only paths at the reference cost (was within a relative 1e-9), and the SLO shares compare with 6/5 and 3/2 exactly. Costs and references may be NumPy numbers, such as NetGraph's `PathQuery` distances.

### Added

- **Path exclusions**: NetGraph applies model demand and maximum-flow path exclusions through its Python frontend.
- **Delay bounds**: A placement question with `max_delay` keeps, for each case and bound group, the module's units within the time limit, delivered and offered. For a study with more than one judged case and positive offered traffic in at least one judged delay group, the verdict line names the first case and group with the smallest share of offered traffic within its time limit.
- **Model verdicts**: `netlab run` and `netlab build` print a line for each answered placement bound and maximum scale. `netlab.metrics.model` reads the worst case of a maximum scale.
- **Model runs**: `netlab.simulation.run_model` answers NetLab-Model questions in-process and returns attached answers, refusals with any locations supplied by the provider, and missing inputs, with elapsed times and output selections. NetGraph answers in its ordinary mode: each answer keeps the readings asked, `forwarding` included, and NetGraph computes no reading it was not asked for.
- **Time runs**: `netlab[sim]` answers `loss_over_time` questions through NetLab-Sim, including maintenance gates, optional delivery and forwarding captures. Model jobs publish exact worst and weighted loss, largest established convergence, and the simulator's coverage and provenance.
- **Draw seeds**: `netlab run --seeds` publishes a separate run record for each seed, its coordinate `seed`, with the model's drawn time questions reseeded in the row's model document. In Python, run the model `Model.with_seed` returns.
- **Model command**: `netlab run` takes an authored model document and publishes its job record through the Python job runner.
- **Model commands**: `netlab run` accepts directories of authored models, and `netlab build` builds and answers TopoGen recipe files or directories, publishing one atomic record per row.
- **Model jobs**: Run model documents in spawned workers with per-row deadlines, atomic publication and input path protection. `netlab.pipeline.run_pipeline` builds model inputs with TopoGen under a separate deadline and submits them to the same worker path.
- **Model pricing**: `ModelJob.price_equipment=True` includes exact equipment CAPEX and operating power totals in the published record.
- **Model latency**: The `reference_cost` output records each placement row's least metric over paths the healthy network can forward, as NetGraph computes it; it honours transit and ignores failures and drains.
- **Run records**: Published model jobs include input and package identities, build and question timings, forwarding captures, failure laws and metric versions. Each answered question keeps NetLab-Model's answers document with the requested readings.
- **Study failure laws**: `build_failure_policies` writes one NetLab-Model policy per design from model failure pools and sourced rates. It checks declared shared geography and preserves exact probabilities on the row's common weight scale and seed.
- **Model metrics**: `placement_bandwidth` computes bandwidth availability from a named placement study in a published run record; its `area` is an exact `Fraction` from the recorded delivery units and case weights. A question with several studies needs the study's name.
- **Model studies**: `netlab.readings` selects job readings from a report, `netlab.measure` reads the report's metrics from one published record, and `netlab.compare` pairs model-job records against a baseline, checks shared generation steps and reports paired claims. Both run the record check once on each completed record before reading it and raise `ValueError` naming the row for a record it refuses or a record without a run status; a row that did not complete, and a question the runner refused or could not answer, give metrics that are not established. `ModelJob.build_steps` attaches TopoGen step records to a row built outside `run_pipeline`.
- **Model metrics**: `max_scale_factor` reads a named maximum-scale answer and `equipment_totals` the priced CAPEX and power of a published run record.
- **Metrics** expose engine-free calculations for availability, cost, power, stretch and paired inference.

### Changed

- **Run records**: Model jobs publish compact JSON.
- **Research**: `run --backend mock` answers from the project's seed and the prompt, and keeps float values inside their range, so a resumed run proposes the same candidates as an uninterrupted one; resuming no longer forces a reflection, finishes a notes update that an interruption cut short or that could not be saved (stopping, with the update due, if it still cannot be saved), and rebuilds `best_hypothesis.yml`, and prompts leave out run times. `run` prints the entries it adds.
- **Pricing**: A negative price or power is the model's refusal (`range`), so the row is refused before it runs.

### Removed

- **Dependencies**: NetLab no longer installs pandas, matplotlib, seaborn or rich.
- **Installation**: The `study` extra is removed. `pip install netlab` now installs NetLab-Model; install `netlab[sim]` for time questions.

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
