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
| NL-TIME-CI-1 | Install `.[dev,sim]` in CI and workspace setup after the package index supplies compatible NetLab-Sim and NetLab-Model builds. | — | not needed | planned | The [time witnesses](../tests/test_time_run.py) and [gate and seed witnesses](../tests/test_time_gate_seeds.py) skip Sim-dependent tests without the extra. |
| NL-MODEL-JUDGE-1 | Restore the former model judge's verdicts as readings of model answers. Implemented: verdict lines on `netlab run` and `netlab build` for each placement bound (the module's verdict, with exact chances or draws) and maximum scale (the worst case over the question's studies, and no factor when nothing is offered), also as `scale_worst_case`; a used-path delay bound, whose records keep per case and bound group the units within the time limit, delivered and offered as the module judged them, and whose verdict line names the case and group with the least share. Not kept as Python readings, because nothing called them: the share of a study within its bounds with a two-sided Wilson interval, the scale reached at a probability, pairs of distinct up ends without flow in a `max_flow` study, and per-case delay shares; a study that needs one adds it as a reading of the record. Loss counts a site cut off by a link failure, which the former judge excused. Open: the failover of a failed end's traffic (see Needs). Not restored, as exceptions: opex, lead time and resource counts (the language states none of them); site space and power limits (the language has no site limits); the rule of equal circuits on every plane two sites share (the language has no planes); provider resource limits such as fibres, spectrum and ports (the language has no physical inventory); element value, `conditional_on` and `one_of` (a document is one design, without candidates). The former judge and its verified fixtures are in NetLab-TopoGen before `bc91e74` (`netlab_topogen/model/judge.py`, `tests/fixtures/model/examples`). | NetLab-Model, NetGraph and NetLab-Sim: failover of a failed end's traffic to the members whose ends are up (a language decision first). | not needed | partly implemented | [Verdicts in a model study](../metrics.md#verdicts-in-a-model-study), [model commands](../README.md#run-and-build-models-from-the-command-line), [hand-derived verdict checks](../tests/test_model_verdicts.py), [delay within a bound](../metrics.md#delay-within-a-bound), [hand-derived delay checks](../tests/test_delay_bound.py) |
| NL-MODEL-RESEARCH-1 | Model-based autoresearch: template candidates (a model whose `vars` the parameters set) and programmatic candidates (model documents or TopoGen recipes) run as model jobs, scored by named record readings with exact constraints, with LLM or seeded-mock proposals (the seed in the project), reflection, resume, time limits, and one-side and cross-side parameter sweeps. Project files and proposals are read under the model language's reading rules with located refusals, a damaged log or notes file is refused, never repaired, and the same checks run before every write. | NL-MODEL-JOBS-1, NL-MODEL-RECORDS-1 | not needed | implemented | [Search model variants](../README.md#search-model-variants), [research run checks](../tests/autoresearch/test_research_runs.py), [scoring checks](../tests/autoresearch/test_objective.py) |
| NL-MODEL-LATENCY-1 | Establish latency stretch in model studies from NetGraph's delivered units by physical path cost and each placement leaf's least metric on the network with nothing failed or drained, with failure cases weighted as for availability; a soft-drained study is not established. | NetGraph `delivered_by_path_cost` (0.28) | not needed | implemented | [Latency in a model study](../metrics.md#latency-in-a-model-study), [hand-derived study checks](../tests/test_study.py) |

## Deferred

Not scheduled. One entry per item: what it is, and why it is not scheduled or what would make it worth doing.

- **Large configs on real geography**: qualify the four historical TopoGen configurations from NetLab `5163ef5` using the Census and road
  inputs and newly generated geography, retaining a reproducible maintainer report; saved small graphs do not exercise
  that path, and the full run needs an appropriate data and execution window. Such a run is also the missing workload
  for NetGraph-Core's performance work: no real geographic backbone has been run through it (a synthetic 1,025-node
  backbone stood in), so a backbone from this path, put through NetGraph's failure and path analyses, would re-screen
  the leads that only pay on backbones.
- **NetGraph-Core speedups at NetLab's worker counts**: if NetGraph-Core lands its ordered-publication edit, compare
  model jobs at the historical budget of 7 workers (controller-placed traffic, 1,000 failure draws) against the
  release without it. The edit was shown faster only at one worker on NetGraph's DC-BB workload (3.8 % of the whole
  run) and showed no difference at eight; its opt-in baseline reuse does not reach controller-placed demands and showed
  no difference on the historical DC–BB workload (28 workers, where placement is 0.565 of 3.39 s). So no
  NetGraph-Core change is yet shown faster on a NetLab path at the worker count NetLab sets.
- **One-worker gains under concurrent jobs**: measure whether a NetGraph-Core change that is faster only at one worker
  helps several concurrent runs; a matched concurrent-run comparison has never been made, so such a
  gain is not shown for NetLab's batch runs.
- **Python 3.14 and free-threaded NetLab**: add Python 3.14 and its free-threaded build to the supported dependency and
  CI matrix after checking the complete build, simulation and metrics path; the present CI covers 3.11–3.13, so upstream
  package support alone does not establish this support.
- **DC-BB model generator**: write programmatic DC-BB variants (mesh groups, layouts and the DC-BB failure modes)
  as NetLab-Model documents or TopoGen steps, so a research project or sweep can vary them. The former generator wrote
  the removed scenario language and was not ported. The former structural analysis (layout enumeration and connection
  retention under DC-BB failure modes) was removed with it: it judged layouts by a second feasibility model outside the
  model language. A study that needs either would start this item, with the failure modes written as model failures
  and retention read from model runs.
- **Long mock autoresearch run**: after the model port, check the archived mock experiment that stopped early,
  including backend response consumption by reflection and the circuit breaker, and make a requested run finish or
  explain its intended stopping condition; the exact historical stop at 42 experiments has not been re-established on
  the current release.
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
