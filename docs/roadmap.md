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
| NL-METRICS-1 | Measure published runs and preview available readings from live runs. Compare matched rows with checked versions, exact paired effects and compatible time windows. Check the shared starting model or named build prefix for generated variants. | — | not needed | implemented | [Metrics](../metrics.md), [Python studies](studies.md), [model study checks](../tests/test_study.py), [time claim checks](../tests/test_study_time.py), [draw comparisons](../tests/test_draw_losses.py) |
| NL-FAILURE-LAW-1 | Write per-design failure policies from model pools and sourced rates on the common scale of a comparison row; length-weighted rates are per unit of the designs' one declared length unit | — | not needed | implemented | [Failure laws](failure_law.md), [hand-derived checks](../tests/test_failure_law.py), [shared failures](../tests/test_failure_laws.py) |
| NL-MODEL-RUN-1 | Run model questions in one process and read named outcomes, exact physical quantities and located refusals. Use the model's scale grid and draw seed. Retain per-case scale proof and run time questions with maintenance gates. | — | not needed | implemented | [Python run API](python.md#run-a-netlab-model-model-in-python), [scale and placement checks](../tests/test_model_run_record.py), [time runs](time_runs.md), [gate and seed checks](../tests/test_time_gate_seeds.py), [link warnings](../tests/test_link_warnings.py) |
| NL-MODEL-JOBS-1 | Preview authored models and TopoGen recipes. Run independent rows with separate build and solve limits, progress events, cancellation and atomic publication. Return checked runs and retain each effective job. | NL-MODEL-RUN-1 | not needed | implemented | [Batch Python API](python.md#run-model-jobs-in-python), [job event checks](../tests/test_job_events.py), [preview checks](../tests/test_preview.py), [input paths](../tests/test_job_input_paths.py), [publication checks](../tests/test_job_publication.py) |
| NL-MODEL-REPLAY-PLACE-1 | Preserve the authored YAML path, line and column of a refused combined demand in recorded-table replay. | NetLab-Model declaration places on replay refusals | not needed | implemented | [Model job checks](../tests/test_jobs.py) |
| NL-MODEL-RECORDS-1 | Seal and validate each published run, including incomplete rows. Reopen named outcomes, exact readings and provenance without solving again or following source paths. Retain per-case maximum-scale search evidence. | NL-MODEL-JOBS-1, NL-MODEL-RUN-1 | not needed | implemented | [Run records](../dev/ARCHITECTURE.md#run-records), [search checks](../tests/test_model_run_record.py), [record reuse checks](../tests/test_record_reuse_contract.py), [replay evidence](../tests/test_healthy_state.py) |
| NL-STUDY-PLAN-1 | Save and reopen a declared study with the complete original input identities, paired intent and publication receipts. Require a separately retained digest to verify a reopened comparison. | NL-METRICS-1, NL-MODEL-RECORDS-1 | not needed | implemented | [Study plans](study_plan.md), [trusted plan checks](../tests/test_plan.py), [study file](study_file.md) |
| NL-TOPOLOGY-1 | Follow physical routes into logical wires, including parallel links, on a map of the sites or in rows. Preview a prepared model with full counts and a bounded neighborhood. Reuse the effective topology across cases, select exact objects, page through related objects and inspect directional readings on demand. | NL-MODEL-RECORDS-1 | not needed | implemented | [Prepared topology](python.md#inspect-a-prepared-topology), [checked run explorer](python.md#explore-a-checked-run), [topology checks](../tests/test_topology.py), [installed workspace smoke](../ui/tests/browser_smoke.py) |
| NL-MODEL-CLI-1 | Run and build models from files or directories. Check sources, inspect published evidence and compare a pinned study. Offer machine-readable results with distinct usage, execution and interrupt status. | NL-MODEL-JOBS-1, NL-MODEL-RECORDS-1, NL-STUDY-PLAN-1 | not needed | implemented | [Model commands](cli.md), [batch checks](../tests/test_cli_model_batch.py), [machine responses](../tests/test_cli_machine.py) |
| NL-LOCAL-WORKSPACE-1 | Edit authorized projects, check drafts automatically, compare observed topology changes and explicitly run saved models. Browse checked records and reopen studies against their original inputs. Compare a static case with recorded delivery and open the same case, demand and interval from a link. | NL-TOPOLOGY-1, NL-STUDY-PLAN-1, NL-MODEL-JOBS-1 | not needed | implemented | [Model editing](../ui/README.md#make-a-model-of-your-own), [saved-run viewer](../ui/README.md#start-with-the-shared-duct-example), [links to a screen](../ui/README.md#reopen-and-share-results), [installed workspace smoke](../ui/tests/browser_smoke.py), [screen summaries](../tests/test_screen_views.py) |
| NL-TIME-CI-1 | Exercise time tests with Sim and verify that the separately installed base packages can open saved evidence without it. | — | not needed | implemented | [CI](../.github/workflows/python-test.yml), [time tests](../tests/test_time_run.py), [gate and seed tests](../tests/test_time_gate_seeds.py), [installed packages](../dev/check_distributions.py) |
| NL-MODEL-JUDGE-1 | Read placement bounds and maximum scale from model answers. The CLI reports violations and the least scale across judged cases. For delay bounds it identifies the worst group in each study with several judged cases and positive offer. A link cut that disconnects a live endpoint counts as loss. Failover of a failed endpoint's traffic to surviving members remains open. | NetLab-Model, NetGraph and NetLab-Sim: failover of a failed end's traffic to the members whose ends are up (a language decision first). | not needed | partly implemented | [Verdicts in a model study](../metrics.md#verdicts-in-a-model-study), [model commands](../README.md#run-and-build-models-from-the-command-line), [hand-derived verdict checks](../tests/test_model_verdicts.py), [delay within a bound](../metrics.md#delay-within-a-bound), [hand-derived delay checks](../tests/test_delay_bound.py), [limits on selected demands](../tests/test_limits.py) |
| NL-MODEL-LATENCY-1 | Establish latency stretch in model studies from NetGraph's delivered units by physical path cost and each placement leaf's least metric on the network with nothing failed or drained, with failure cases weighted as for availability; a soft-drained study is not established. | NetGraph `delivered_by_path_cost` and `reference_cost` | not needed | implemented | [Latency in a model study](../metrics.md#latency-in-a-model-study), [hand-derived study checks](../tests/test_study.py) |
| NL-TIME-LOAD-1 | Pass the selection of link directions to a time run, keep the size-limit diagnostic, check the series in the run record and show a selected direction over time. On the same time model derived from the national backbone design (6,766 directions, explicit `units.resolution`), measure publication, reading and the size of the view. | NL-MODEL-RECORDS-1, NetLab-Model:M-18, NetLab-Sim:ST15 | ready ([Time load series](https://github.com/networmix/NetLab-Model/blob/v0.5.0/docs/design/time-load-series.md)) | implemented | Selection, record and `timeline_view`: [time runs](time_runs.md#read-the-traffic-on-a-link-over-time), [record form](../dev/ARCHITECTURE.md#link-loads-in-a-record), [load checks](../tests/test_time_loads.py). The national model is measured. The local workspace records the loads of all links and draws them for a chosen interval: [Run chart](../netlab_ui/static/pages/run/chart.js), [recording checks](../ui/tests/test_time_recording.py). |
| NL-TIME-TUNNEL-1 | Supply NetGraph's tunnel placement as the controller of a time question with meshes. Tell each demand's loss, the broken tunnels, the cycle that replaced them and the phase taken, on the command line and in `timeline_view`. | NetLab-Model:M-21, NetLab-Sim:S-6, NetGraph:NG-19 | not needed | implemented | [Time runs](time_runs.md#run-a-backbone-with-tunnels), [volumes by hand and settled delivery against NetGraph](../tests/test_tunnels.py) |
| NL-BOTTLENECK-1 | Name what holds the healthy network at its maximum scale: the places whose links cannot carry what has to cross them at the next step, or the closest boundary found. In Study, join the rows that one boundary holds and show the healthy load beside reliability. In a case without failures, mark the side on the map and label its corridors with capacity and load. | NL-MODEL-JUDGE-1 | not needed | implemented | Command line, comparison table, `summary_view` and the data of Study: [what holds the maximum scale](cli.md#what-holds-the-maximum-scale), [hand counts and enumeration](../tests/test_bottleneck.py). Study shows the tightest links in [Growth](../netlab_ui/static/pages/study/growth.js). [Study page checks](../ui/tests/pages/study.test.mjs). |
| NL-ADDED-CAPACITY-1 | Say what the extra capacity of a variant buys: added CAPEX, limit and mean delivery at the planned demand, a price for each gain or the reason it has none, and the earlier lines that join other devices. Over several seeds, the median of the pairs' prices with the others counted by reason. In Study, compare any two variants. | NL-BOTTLENECK-1, NetLab-TopoGen:RECIPE-AUGMENT | not needed | implemented | Command line, `comparison_view`, `summary_view` and the data of Study: [what extra capacity buys](studies.md#what-extra-capacity-buys), [hand counts](../tests/test_added_capacity.py), [planned demand](../tests/test_planned_demand.py), [one failure law in other words](../tests/test_failure_laws.py). The Study screen: [Growth](../netlab_ui/static/pages/study/growth.js), [page checks](../ui/tests/pages/study.test.mjs), [variant answers](../tests/test_screen_variants.py). |
| NL-ANSWER-LIMITS-1 | Open each answer with the recorded model. NetLab-Model checks the reported limits and the capacity of the busiest direction. | NetLab-Model answer validation | not needed | implemented | [Run reader](../netlab/run_record.py), [changed limit](../tests/test_delay_bound.py), [utilization and capacity](../tests/test_load_share.py) |
| NL-RECIPE-ENTRY-1 | Use TopoGen to check the recipe and the chain of step records. Keep the row and YAML location of the refusal in NetLab. | NetLab-TopoGen | not needed | implemented | [Recipe](../netlab/pipeline.py), [records](../netlab/run_record.py), [invalid steps](../tests/test_job_regressions.py) |

## Deferred

These items are not scheduled. Each entry says what the item is and why it waits, or what would make it worth doing.

- **Say how many rows a study solves at once.** While a study runs, the workspace shows only how many runs have
  finished. NetLab now chooses the number of rows itself, and it can change during the run, so a slow study
  does not tell whether memory holds it back. `netlab run` already prints the number at the start.

- **Carry the checked model from a recipe to its solver.** In a 20-row interconnect study, `_checked_model`
  took 39.4 of 548 command CPU seconds with one row at a time. At most 7.2% could be saved. Publication
  already reuses the model, but `_solve_and_seal` in `netlab/jobs.py` reads it back from the text produced
  by `netlab/pipeline.py`. Start with built-in steps in one worker. Bind the object to one attempt, canonical
  document, input digests and row limit. Check diagnostics and source locations against reading that document.
  Keep digest checks, `NETLAB_CHECK_EVERY_BUILD` and independent checks at the custom-step boundary.

- **Use the solver's request when checking a fresh static answer.** For placement on eight planes with three
  tunnel meshes per plane, two calls to `ask` took 1.22 of 6.54 command CPU seconds. Reusing the request
  could save at most about 9% there and under 1% in a single-plane ECMP study. Start with a placement question
  with no dependencies or subsequent edits. In `netlab/jobs.py`, try delaying `_projected` until sealing so
  `project_answers` can check the final document once with the attached request. Keep the record checks in
  `netlab/run_record.py`. Verify model, question, coordinates and prior state, including swapped requests,
  changed limits and altered answers. Keep full validation on reads and after any later edit.

- **Keep workers alive across short commands.** With one row at a time, imports took about 54% of CPU
  in a tunnel study with 40 single failures and 61% on one plane with one failed domain, but under 1%
  in a 20-row interconnect study. These are ceilings for eliminating all imports. Parent imports remain,
  and `netlab/cli.py` already overlaps worker startup with input reading. Start with repeated short jobs
  under one caller and compare cold and warm runs. Bound worker lifetime and memory, restart on package
  changes and isolate inputs, seeds, cancellation, failures and temporary files. Require identical records
  apart from timings and check that a failed job cannot affect the next one.

- **Give all rows of a study one automatic resolution.** With `resolution: auto` each row
  derives its own quantum from its capacities, so a wider link alone can round the same
  traffic in another way. The rows then show their differences with a note and no price
  of the added capacity. One quantum for the whole study would remove both. It has to be
  fine enough for every row and known before the first row runs, and a later row or a
  second study must not change the answers that exist. Until then a stated
  `units.resolution` does the same. The variants of one study have no such note beside
  their ratio or difference. Only the draws and the price of the added capacity say it.

- **Resume a recipe after an edit.** Build the whole recipe the first time. Between edits, let NetLab
  keep the model, step records and declaration origins through the last unchanged step in memory.
  Resume [preview](../netlab/pipeline.py) with `netlab_topogen.run` (`NetLab-TopoGen:RECIPE-RUN`).
  On one Interconnect row, two full recipe runs took 19.55 and 22.60 CPU seconds. Between them,
  repeating just the final `add` of domains, failures and questions from the model after `ports`
  took 7.43 CPU seconds. With an edit to the iteration count in that step, preview took 16.28 CPU
  seconds with disk checkpoints and 20.12 and 19.88 without them.
  Invalidate the first affected step and all later steps when the source, step parameters, input file
  contents, package versions, row limit or seed change. Before enabling reuse, bound retained memory,
  preserve cancellation and require resumed and full builds across the entire corpus to agree on
  document bytes, resolved models, step records and digests, source locations, warnings and refusals.

- **Trace the routes behind earlier participation in time loss.** Determine whether a
  previous failure or operation changed a later-lost demand's path. For example, a drain
  can move traffic to the only remaining path without causing any immediate loss.
  Apply the same rule to failures and operations, with evidence from the demand's
  forwarding history. This needs a way to follow that history through convergence
  and to report where the trace leaves causation unresolved.

- **Explain unknown loss when work overlaps an outage chain.** In six reviewed pairs the split outage has `unknown` loss while the uninterrupted outage has none, a difference present before the change to rebuilding attribution.

- **Two Case tabs while Study prepares another record.** With both slots in use by Case, preparation can evict the older reader. The next request in that tab then opens its record again.
- **Reuse a checked Study summary from publication through export.** [Project](../netlab/jobs.py)
  the Study summary and checked Model from the sealed Run into the private
  [summary cache](../netlab/_screen_cache.py) when the row is published. Key the
  summary by the published file digest, plan receipt, effective report and
  summarizer version. Keep checked reading for a missing or invalid entry.
  At first reading, one 49 MiB Interconnect Wire record spent 4.29 CPU seconds
  checking Model and 2.20 checking answers that publication already checked,
  out of 13.40 CPU seconds for reading and summary. The 20 records totalled
  869 MiB, and the final readings arrived after 80 seconds on an otherwise idle
  machine with three readers. A private entry needs no public record, plan, API
  or export change. A portable index needs a versioned manifest, digest
  commitments for records and summaries, and export and import support. Allow
  the fast path only for evidence from trusted publication or checked import.
  Measure the publication cost and cold opening before making summaries
  portable. The measured row's summary occupied 9.2 MiB.
- **On-disk Case cache (closed).** Materializing every case was too expensive in time and space, and sharing cached inputs with the live projection would duplicate the effective model and its failure and topology queries.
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
- **One family of metric results**: the study's metrics and `netlab.metrics.model` still use different
  conventions for unavailable readings (a reason or `None`). Revisit when one caller needs both in one report.
- **Study specifications in NetLab-Model**. A [NetLab study file](study_file.md)
  already carries the report settings and claims alongside a model or recipe.
  A standalone NetLab-Model document would need a language decision to take
  these settings itself.
- **Dense fabrics with every node shown**. For a complete bipartite graph without declared tiers, check straight links between neighbouring columns that keep the node order, so that opening all nodes of a dense fabric does not draw false connections.
- **Warning about a line without a route when cuts fail**. A link without `via` belongs to no conduit, so a failure law
  that cuts conduits never fails it. New capacity written this way looks more reliable than it is: in one backbone study
  `BAC` rose from 0.733 to 0.990 only because the added lines had no `via`. A warning would name the links that no mode of
  the failure study can reach while links between the same places can fail. Worth doing with the checks of a model
  before a run. It must stay silent for links inside a building.
- **Loss after an outage ends, by router**. A user wants the map of a time run to show which routers still forward by an
  old table after the link is back. The record holds only the last table update of the run and the tables at moments
  chosen in advance, so the map says `Forwarding updates by router were not recorded` (`netlab/_screen_case.py`).
  NetLab-Sim and NetLab-Model must first publish the update times of each router.
- **Physical routes without coordinates**. A user wants to see which links share a duct or building in a model that has
  no coordinates. The map then draws rows of nodes and names physical objects only as text in the cards.
  Worth doing if users keep such models and the text is not enough.
- **The tightest boundary of a maximum scale**. When a quick search finds a boundary that proves the maximum scale, the
  exact search does not run, and the quick one names the least share of capacity only among the sides that it saw
  (`_Search.find` in `netlab/_bottleneck.py`). In 4 of 2,000 random networks of 4 to 8 places with demands between
  groups, another side had a smaller share. The proof holds in all of them. Worth doing if users act on which boundary
  is named: the integer program would have to minimize a share, not a difference, for every answer.
- **Excused traffic beside a maximum scale**. A site or plane that fails takes its demands with it, so its case can hold
  a larger scale than the network with traffic moved elsewhere, and the line `scale 1.25 (worst: case 0, no failure)`
  does not say that a case excused half of the demand. The answer of a `max_scale` question has no excused rate. Worth
  doing with the next change of the answers format: NetLab-Model would record the excused rate at the scale of each
  case, and the line, the tables and their CSV would give the largest.
- **Exact fractions in the pages of a large time run**. For a record of 9,900 demands and 100 failures, with delivery
  and recovery, `read_run` takes 3.3 s of processor time and the first page of its run 1.7 s more. Most of the 1.7 s is
  about a million `Fraction` objects, and the same page costs 1 s again, since a run keeps its rows but not what
  follows from them. The work is in `traffic`, `routing_periods` and `convergence_periods` of `netlab/_run_course.py`,
  in `_delivery_changes` of `netlab/_time_losses.py` and in `loss_time` of `netlab/_view_summary.py`. Whole numbers of
  the time and rate quanta of the run could replace the fractions, if every sum stays exact. Worth doing if users open
  such records often, or if records become several times larger.
- **Processor limits of a container**. `available_processors` counts the processors a process may run on, so in a
  container limited by a quota (`docker run --cpus 4`) `netlab run` starts as many rows and workers as the machine has
  processors. The answers are the same, and the rows only wait for each other. On Linux the quota is in `cpu.max` of
  the control group, next to the memory limit that the guard of rows already reads. Worth doing when batches run in
  such containers.
- **An output link moved during a run**. Records and the plan go to the directory that the link named at the start, but
  a returned `Batch` opens them by the path as written, so `batch[name]` raises `FileNotFoundError` if the link then
  points elsewhere. A published row would have to keep both paths, one to read and one to show in messages.
