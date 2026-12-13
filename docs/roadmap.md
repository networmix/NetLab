# Roadmap

This page is for maintainers. It is the product's rolling roadmap and the only place that records planned and
deferred work and its state. The user documentation describes what the product does today; nothing on this page is
available until its row says so.

## Status values

**Contract**

- `pending`: the item needs a reviewed design before work starts; the link names the current source.
- `ready`: the linked design holds a reviewed contract for the item.
- `not needed`: the Work cell states the change completely.
- `—`: delivered before this roadmap; the code and user documentation define the behaviour.

**Implementation**

- `planned`: none of the item is in the product.
- `partly implemented`: part of it is; the evidence names which part.
- `implemented`: the item is in the product.

## Maintaining the roadmap

- One row per planned item. IDs never change and are never reused; a split gets new IDs and the old one leaves the
  table. A need in another repository is written `<repository>:<ID>`.
- A row changes in the commit that changes its item: its scope, its needs, its contract or its implementation. Its
  evidence names in-repository witnesses (tests, documents, reports); a row never names the commit that changes it.
- An implemented row may leave the table once a release has shipped it and no row needs it; the repository's changelog
  or its dated history reports keep it.
- Status words live only on this page. Designs state requirements; the changelog or the dated history reports say what
  shipped.
  When this page and a design disagree on order or needs, this page wins; on behaviour, the design wins.
- The page records product facts, not how the work is run: an effort's plans, reviews and CI results stay in its own
  records.
- An item moves from Deferred to Planned on the maintainer's decision, and gets its ID then.

## Planned

| ID | Work | Needs | Contract | Implementation | Evidence |
|---|---|---|---|---|---|
| NL-METRICS-1 | Compute study reports from run records, with per-seed bandwidth/cost, named latency readings and paired inference at a named significance level. Model studies select job readings, read one row's metrics from its record and compare matched rows after binding each record to its planned row's model and checking shared build evidence. | — | not needed | implemented | [Metrics](../metrics.md), [Python studies](studies.md), [hand-derived checks](../tests/metrics/test_paper_report.py), [model study checks](../tests/test_study.py) |
| NL-FAILURE-LAW-1 | Write per-design failure policies from model pools and sourced rates on the common scale of a comparison row; length-weighted rates are per unit of the designs' one declared length unit | — | not needed | implemented | [Failure laws](failure_law.md), [hand-derived checks](../tests/test_failure_law.py) |
| NL-MODEL-RUN-1 | Run model questions in one process with typed results and located refusals. Read the scale grid and draw seed from the model. Keep the per-case scale proof and run time questions with maintenance gates. | — | not needed | implemented | [Python run API](../README.md#run-a-netlab-model-model-in-python), [scale and placement checks](../tests/test_model_run_record.py), [time runs](time_runs.md), [gate and seed checks](../tests/test_time_gate_seeds.py) |
| NL-MODEL-JOBS-1 | Run model-document jobs and TopoGen-built variants with per-row deadlines, cancellation and atomic publication. | Model-producing TopoGen and the [static question loop](../netlab/simulation.py) | not needed | implemented | [Batch Python API](../README.md#run-model-jobs-in-python), [two-site experiment](../experiments/two_site/study.py), [model job checks](../tests/test_jobs.py) |
| NL-MODEL-REPLAY-PLACE-1 | Preserve the authored YAML path, line and column of a refused combined demand in recorded-table replay. | NetLab-Model declaration places on replay refusals | not needed | implemented | [Model job checks](../tests/test_jobs.py) |
| NL-MODEL-RECORDS-1 | Publish reproducible run records, retain per-case maximum-scale search evidence, and verify metrics from fresh model observations. Regenerate fixtures from normal entry points and run the documentation examples. | NL-MODEL-JOBS-1, NL-MODEL-RUN-1 | not needed | implemented | [Run records](../dev/ARCHITECTURE.md#run-records), [reproduce an effective model run](../dev/ARCHITECTURE.md#repeat-a-recorded-run), [search checks](../tests/test_model_run_record.py), [model metric checks](../dev/METRICS_VERIFICATION.md), [fixture generation](../tests/data/README.md) |
| NL-MODEL-CLI-1 | Build and answer models from TopoGen recipes and answer authored models, from individual files or directories, with an atomic output record per row. | NL-MODEL-JOBS-1, NL-MODEL-RECORDS-1 | not needed | implemented | [Model commands](../README.md#run-and-build-models-from-the-command-line), [batch CLI checks](../tests/test_cli_model_batch.py), [gate and seed commands](../tests/test_time_gate_seeds.py) |
| NL-TIME-CI-1 | Install `.[dev,sim]` for type checking and time tests in CI and development environments. | — | not needed | implemented | [CI](../.github/workflows/python-test.yml), [workspace setup](../.superset/workspace.sh), [make dev](../Makefile), [time tests](../tests/test_time_run.py), [gate and seed tests](../tests/test_time_gate_seeds.py) |
| NL-MODEL-JUDGE-1 | Read placement bounds and maximum scale from model answers. The CLI reports violations and the least scale across judged cases. For delay bounds it identifies the worst group in each study with several judged cases and positive offer. A link cut that disconnects a live endpoint counts as loss. Failover of a failed endpoint's traffic to surviving members remains open. | NetLab-Model, NetGraph and NetLab-Sim: failover of a failed end's traffic to the members whose ends are up (a language decision first). | not needed | partly implemented | [Verdicts in a model study](../metrics.md#verdicts-in-a-model-study), [model commands](../README.md#run-and-build-models-from-the-command-line), [hand-derived verdict checks](../tests/test_model_verdicts.py), [delay within a bound](../metrics.md#delay-within-a-bound), [hand-derived delay checks](../tests/test_delay_bound.py) |
| NL-MODEL-RESEARCH-1 | Model-based autoresearch: template candidates (a model whose `vars` the parameters set) and programmatic candidates (model documents or TopoGen recipes) run as model jobs, scored by named record readings with exact constraints, with LLM or seeded-mock proposals (the seed in the project), reflection, resume, time limits, and one- and two-parameter sweeps. Project files and proposals are read under the model language's reading rules with located refusals, a damaged log or notes file is refused, never repaired, and the same checks run before every write. | NL-MODEL-JOBS-1, NL-MODEL-RECORDS-1 | not needed | implemented | [Search model variants](../README.md#search-model-variants), [research run checks](../tests/autoresearch/test_research_runs.py), [scoring checks](../tests/autoresearch/test_objective.py) |
| NL-MODEL-LATENCY-1 | Establish latency stretch in model studies from NetGraph's delivered units by physical path cost and each placement leaf's least metric on the network with nothing failed or drained, with failure cases weighted as for availability; a soft-drained study is not established. | NetGraph `delivered_by_path_cost` and `reference_cost` | not needed | implemented | [Latency in a model study](../metrics.md#latency-in-a-model-study), [hand-derived study checks](../tests/test_study.py) |

## Deferred

Not scheduled. One entry per item: what it is, and why it is not scheduled or what would make it worth doing.

- **Large models on real geography**. Exercise geography generation from Census and road data
  on large models. Retain the inputs for reproducible failure and path analyses on a real
  backbone. Small saved graphs do not exercise this path. The full run needs the data and
  a dedicated measurement window.
- **NetGraph-Core at NetLab's worker counts**. Measure controller placement on the same
  DC–BB model with 1,000 failure draws and seven workers across Core versions. Check
  ordered publication separately from route reuse, which requires eligible forwarding.
  Single-worker measurements cannot establish the effect at this concurrency.
- **Concurrent single-worker jobs**. Compare matched batches before applying results
  from isolated runs to concurrent jobs.
- **Python 3.14 and free-threaded NetLab**: add Python 3.14 and its free-threaded build to the supported dependency and
  CI matrix after checking the complete build, simulation and metrics path; the present CI covers 3.11–3.13, so upstream
  package support alone does not establish this support.
- **DC–BB model generator**. When a study needs to vary mesh groups or layouts,
  generate variants with NetLab-Model documents or NetLab-TopoGen steps. Express
  failures in the model and measure connection retention from the run records.
- **Long mock research runs**. Check when a long run stops early, including proposals,
  notes updates and the consecutive failure limit. A reproducible early stop is needed
  to distinguish the intended limit from an interrupted run.
- **One family of record readings**: the study's metrics and `netlab.metrics.model` read the same record with different
  conventions (a reason or `None`, the bandwidth area as a float or an exact fraction); worth doing when one caller
  needs both in one report.
- **Study specifications in the model language**: the choices that change a study's readings and verdicts (the failure
  study read, the probability levels, the baseline, the significance level, the equivalence margin and the
  normalisation of each claim) are today a Python report dictionary, required and recorded but outside the model
  language, so a study is not stated in the document it studies. A language section for them would let a document
  carry its study; it needs a NetLab-Model language decision first.
- **Publishing trigger and assets**: document the published-GitHub-release trigger and its required wheel, source
  distribution and `SHA256SUMS`, matching `.github/workflows/publish.yml`; the workflow already enforces the three
  assets, and maintainers need the preparation instructions before their next release.
