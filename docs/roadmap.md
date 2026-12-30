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
| NL-MODEL-RUN-1 | Run model questions in one process and read named outcomes, exact physical quantities and located refusals. Use the model's scale grid and draw seed. Retain per-case scale proof and run time questions with maintenance gates. | — | not needed | implemented | [Python run API](python.md#run-a-netlab-model-model-in-python), [scale and placement checks](../tests/test_model_run_record.py), [time runs](time_runs.md), [gate and seed checks](../tests/test_time_gate_seeds.py), [link warnings](../tests/test_link_warnings.py) |
| NL-MODEL-JOBS-1 | Preview authored models and TopoGen recipes. Run independent rows with separate build and solve limits, progress events, cancellation and atomic publication. Return checked runs and retain each effective job. | NL-MODEL-RUN-1 | not needed | implemented | [Batch Python API](python.md#run-model-jobs-in-python), [job event checks](../tests/test_job_events.py), [preview checks](../tests/test_preview.py), [input paths](../tests/test_job_input_paths.py), [publication checks](../tests/test_job_publication.py) |
| NL-MODEL-RECORDS-1 | Seal and validate each published run, including incomplete rows. Reopen named outcomes, exact readings and provenance without solving again or following source paths. Retain per-case maximum-scale search evidence. | NL-MODEL-JOBS-1, NL-MODEL-RUN-1 | not needed | implemented | [Run records](../dev/ARCHITECTURE.md#run-records), [search checks](../tests/test_model_run_record.py), [record reuse checks](../tests/test_record_reuse_contract.py), [replay evidence](../tests/test_healthy_state.py) |
| NL-STUDY-PLAN-1 | Save and reopen a declared study with the complete original input identities, paired intent and publication receipts. Require a separately retained digest to verify a reopened comparison. | NL-METRICS-1, NL-MODEL-RECORDS-1 | not needed | implemented | [Study plans](study_plan.md), [trusted plan checks](../tests/test_plan.py), [study file](study_file.md) |
| NL-TOPOLOGY-1 | Follow physical routes into logical wires, including parallel links, on a map of the sites or in rows. Preview a prepared model with full counts and a bounded neighborhood. Reuse the effective topology across cases, select exact objects, page through related objects and inspect directional readings on demand. | NL-MODEL-RECORDS-1 | not needed | implemented | [Prepared topology](python.md#inspect-a-prepared-topology), [checked run explorer](python.md#explore-a-checked-run), [topology checks](../tests/test_topology.py), [installed workspace smoke](../ui/tests/browser_smoke.py) |
| NL-LOCAL-WORKSPACE-1 | Edit authorized projects, check drafts automatically, compare observed topology changes and explicitly run saved models. Browse checked records and reopen studies against their original inputs. Compare static cases with recorded delivery, follow outages over time and reopen the same case, demand and interval from a link. | NL-TOPOLOGY-1, NL-STUDY-PLAN-1, NL-MODEL-JOBS-1 | not needed | implemented | [Model editing](../ui/README.md#make-a-model-of-your-own), [saved-run viewer](../ui/README.md#start-with-the-shared-duct-example), [links to a screen](../ui/README.md#reopen-and-share-results), [installed workspace smoke](../ui/tests/browser_smoke.py), [screen summaries](../tests/test_screen_views.py) |
| NL-TIME-CI-1 | Exercise time tests with Sim and verify the installed NetLab distribution with its required dependencies. Read recorded load series without invoking the simulator. | — | not needed | implemented | [CI](../.github/workflows/python-test.yml), [distribution checks](../dev/check_distributions.py), [time tests](../tests/test_time_run.py), [gate and seed checks](../tests/test_time_gate_seeds.py), [read saved loads](../tests/test_time_loads.py) |
| NL-MODEL-JUDGE-1 | Read placement bounds and maximum scale from model answers. The CLI reports violations and the least scale across judged cases. For delay bounds it identifies the worst group in each study with several judged cases and positive offer. A link cut that disconnects a live endpoint counts as loss. Failover of a failed endpoint's traffic to surviving members remains open. | NetLab-Model, NetGraph and NetLab-Sim: failover of a failed end's traffic to the members whose ends are up (a language decision first). | not needed | partly implemented | [Verdicts in a model study](../metrics.md#verdicts-in-a-model-study), [model commands](../README.md#run-and-build-models-from-the-command-line), [hand-derived verdict checks](../tests/test_model_verdicts.py), [delay within a bound](../metrics.md#delay-within-a-bound), [hand-derived delay checks](../tests/test_delay_bound.py), [limits on selected demands](../tests/test_limits.py) |
| NL-TIME-LOAD-1 | Pass the selection of link directions to a time run, retain the size-limit diagnostic, check the series in the run record and show a selected direction over time. The workspace requests all link directions and plots the recorded series for a selected direction or interval. | NL-MODEL-RECORDS-1, NetLab-Model:M-18, NetLab-Sim:ST15 | not needed | implemented | [Time loads](time_runs.md#read-the-traffic-on-a-link-over-time), [load checks](../tests/test_time_loads.py), [Run chart](../netlab_ui/static/pages/run/chart.js), [recording checks](../ui/tests/test_time_recording.py). NetLab 0.8.0 measured publication, reading and view size on a national backbone model with explicit `units.resolution`. Its 6,766-direction list was about 1.1 MB. [Record form](../dev/ARCHITECTURE.md#link-loads-in-a-record) |
| NL-TIME-TUNNEL-1 | Supply NetGraph's tunnel placement as the controller of a time question with meshes. Use the same planned head–tail LSPs and rates as static placement. Tell each demand's loss, the broken tunnels, the cycle that replaced them and the phase taken, on the command line and in `timeline_view`. | NetLab-Model:M-23, NetGraph:NG-8 | not needed | implemented | [Time runs](time_runs.md#run-a-backbone-with-tunnels), [volumes by hand and settled delivery against NetGraph](../tests/test_tunnels.py) |
| NL-BOTTLENECK-1 | Name what holds the healthy network at its maximum scale: the places whose links cannot carry what has to cross them at the next step, or the closest boundary found. In Study, join the rows that one boundary holds and show the healthy load beside reliability. In a case without failures, mark the side on the map and label its corridors with capacity and load. | NL-MODEL-JUDGE-1 | not needed | implemented | Command line, comparison table, `summary_view` and the data of Study: [what holds the maximum scale](cli.md#what-holds-the-maximum-scale), [hand counts and enumeration](../tests/test_bottleneck.py). Study shows the tightest links in [Growth](../netlab_ui/static/pages/study/growth.js). [Study page checks](../ui/tests/pages/study.test.mjs). |
| NL-ADDED-CAPACITY-1 | Say what the extra capacity of a variant buys: added CAPEX, limit and mean delivery at the planned demand, a price for each gain or the reason it has none, and the earlier lines that join other devices. Over several seeds, the median of the pairs' prices with the others counted by reason. In Study, compare any two variants. | NL-BOTTLENECK-1, NetLab-TopoGen:RECIPE-AUGMENT | not needed | implemented | Command line, `comparison_view`, `summary_view` and the data of Study: [what extra capacity buys](studies.md#what-extra-capacity-buys), [hand counts](../tests/test_added_capacity.py), [planned demand](../tests/test_planned_demand.py), [one failure law in other words](../tests/test_failure_laws.py). The Study screen: [Growth](../netlab_ui/static/pages/study/growth.js), [page checks](../ui/tests/pages/study.test.mjs), [variant answers](../tests/test_screen_variants.py). |
| NL-ANSWER-LIMITS-1 | Open each answer with the recorded model. NetLab-Model checks the reported limits and the capacity of the busiest direction. | NetLab-Model:M-11 | not needed | implemented | [Run reader](../netlab/run_record.py), [changed limit](../tests/test_delay_bound.py), [utilization and capacity](../tests/test_load_share.py) |
| NL-RECIPE-ENTRY-1 | Use TopoGen to check the recipe and the chain of step records. Keep the row and YAML location of the refusal in NetLab. | NetLab-TopoGen:RECIPE-RUN | not needed | implemented | [Recipe](../netlab/pipeline.py), [records](../netlab/run_record.py), [invalid steps](../tests/test_job_regressions.py) |

## Deferred

These items are not scheduled. Each entry says what the item is and why it waits, or what would make it worth doing.

- **Network planning.** A study evaluates designs it is given. Add a way to choose sites, links and capacity
  at the least cost and energy while carrying every traffic matrix within the sites' hose limits at the promised
  availability. First agree on the availability test and how to compare cost with energy. NetLab-Model owns
  any language additions. Workspace design can wait for a stable Python API.

- **Phone use.** The workspace adapts at 390 px in the Chromium tests. Revisit phone-specific layout, including
  the map's overlaid **No place** list, if people need to do their work from a phone.

- **Browser coverage.** The browser suite runs in Chromium. Add a Firefox or Safari check when users need
  support for that engine and can identify the paths they rely on.

- **Export large Demands tables faster.** In NetLab 0.12.0, a single-row ECMP risk study exported 964,516
  demand-by-case rows in 35.6 seconds once the study was open. A short profile of
  [the table exporter](../netlab/_screen_table.py) points to building all rows in `_demand_rows`, scanning
  column units in `_units_in` and formatting numbers in `_csv_number`. Revisit when large exports are
  frequent. Keep CSV values, units, missing-reading reasons and column order when reducing repeated work.

- **Make Simulate refusals actionable.** Start with Model's refusal to follow a placement with forwarding
  and Sim's refusals for unsupported features. Name the setting to change or the supported alternative
  when there is one. For a placement named `fit`, [`failure_over_time`](../netlab/_failure_over_time.py)
  says `fit has no failures`. Tell the user how to choose a case with a failure or what the placement must
  declare. For Model's `A time question has no scale`, keep the declaration location and explain what to remove.
  If a generated question selects different demands or failures, name the affected selection and what
  the user can check.

- **Show effective row concurrency.** With automatic scheduling and several rows, `netlab run` reports
  the starting limit and the processor and memory budget when known. The workspace counts finished rows.
  Show the starting limit in the workspace and report changes to the effective limit as the run proceeds
  in both the CLI and the workspace.

- **Carry the checked model from a recipe to its solver.** When preparing 0.12.0, `_checked_model`
  took 39.4 of 548 command CPU seconds on a 20-row interconnect study run one row at a time, so eliminating
  that work could save at most 7.2%. Publication reuses the model, and [`_solve_and_seal`](../netlab/jobs.py)
  reads it from the document produced by [the recipe pipeline](../netlab/pipeline.py). Start with built-in
  steps in one worker. Bind the model to the attempt, canonical document, input digests and row limit.
  Verify diagnostics and source locations against reading the document. Preserve digest checks,
  `NETLAB_CHECK_EVERY_BUILD` and independent checks at the custom-step boundary.

- **Use the solver's request when checking a fresh static answer.** When preparing 0.12.0, two calls to
  `ask` took 1.22 of 6.54 command CPU seconds on a placement with eight planes and three tunnel meshes
  per plane. Reusing the request could save at most about 9% there and under 1% in a single-plane ECMP
  study. Start with a placement without dependencies or later edits. Try delaying [`_projected`](../netlab/jobs.py)
  to sealing so `project_answers` can check the final document once with the attached request. Test
  model, question, coordinates and prior state, including swapped requests, changed limits and altered
  answers. Keep independent checks in [the record reader](../netlab/run_record.py) and after later edits.

- **Keep workers alive across short commands.** In one-row-at-a-time measurements while 0.12.0 was prepared,
  imports took about 54% of CPU for a tunnel study with 40 single failures, 61% for one plane with one failed
  domain and under 1% for a 20-row interconnect study. These are ceilings for removing all imports.
  Parent imports remain, and [the CLI](../netlab/cli.py) overlaps worker startup with input reading through
  `early_worker`. The workspace pools study reads and spawns a separate process for `model_source` before
  starting a run. First compare cold and warm runs of repeated short jobs under one caller. Bound lifetime
  and memory, restart on package changes and isolate inputs, seeds, cancellation, failures and temporary files.
  Require identical records apart from timing and check that a failed job cannot affect the next one.

- **Give all rows of a study one automatic resolution.** With `resolution: auto`, each row derives its quantum from its own
  capacities, so added capacity can change how the same offered traffic rounds. Added capacity has no
  price in a comparison between different quanta, even for equal offers, because rounding alone can
  produce a gain. A single quantum must suit every row before the first one runs and stay fixed when the
  study gains rows. A stated `units.resolution` lets authors choose that quantum today.

- **Resume a recipe after an edit.** [`preview`](../netlab/pipeline.py) can use disk checkpoints. On one
  interconnect row measured while 0.12.0 was prepared, full builds took 19.55 and 22.60 CPU seconds.
  Repeating only the final `add` of domains, failures and questions from the model after `ports`
  took 7.43 CPU seconds. After an edit to the iteration count in that step, preview took 16.28 CPU seconds
  with disk checkpoints and 20.12 and 19.88 without them. After the first full build, try retaining the
  model, records and declaration origins through the last unchanged step and resuming with
  `netlab_topogen.run`, covered by NetLab-TopoGen:RECIPE-RUN. Invalidate affected steps on source, parameter,
  input content, package version, row limit or seed changes. Bound memory, preserve cancellation and require
  agreement with a full build on document bytes, resolved models, step records, digests, source locations,
  warnings and refusals.

- **Trace the routes behind earlier participation in time loss.** A drain can move traffic onto a path it
  later loses, with no immediate loss at the drain. While 0.12.0 was prepared, six paired examples showed
  `unknown` loss with a split outage and no loss classified `unknown` with the uninterrupted outage.
  The difference was already present before rebuilding attribution changed. [The attribution code](../netlab/_time_losses.py) can leave
  earlier participation unresolved. Use the same rule for failures and operations by tracing each demand
  through convergence and saying where causation remains unresolved.

- **Keep Case readers warm while opening other records.** Bulk Study rows have their own reader pool,
  and the workspace retains two direct run readers in `_run_reader`.
  Opening a third checked record for direct inspection can evict the less recently used Case reader.
  Checking or saving a draft, starting a run and opening a plan can close both readers. A later request
  in either tab can reopen its record. Revisit if users frequently move among large
  records and the cost of reopening warrants more retained memory. [Reader eviction test](../ui/tests/test_screen_workspace.py)

- **Carry checked Study summaries across installations.** Publication with `keep_screens` and the
  workspace already share summaries through [the private cache](../netlab/_screen_cache.py). When preparing
  0.12.0, a cold read and summary of a 49 MiB interconnect Wire record took 13.40 CPU seconds, including
  4.29 checking Model and 2.20 checking answers that publication had already checked. Its summary occupied
  9.2 MiB. The final readings for 20 records totalling 869 MiB arrived after 80 seconds on an otherwise
  idle machine with three readers. A portable index needs a versioned manifest, digest commitments for
  records and summaries, and export and import support. Bind entries to the file digest, plan receipt,
  effective report and summarizer version. Use the fast path only for evidence from trusted publication
  or checked import, with checked reading as fallback. Measure cold opening, publication cost and added
  size before making summaries portable. Storing every Case on disk was ruled out because it would cost
  too much time and space and duplicate the effective model and its failure and topology queries.

- **Exercise large models generated from real geography.** TopoGen already exercises national Census
  corridor generation. Keep a reproducible large backbone input and a published NetLab workload that
  also exercises its failure and path analyses. Do the full run when the geography can be pinned and
  there is time to measure the end-to-end workload.

- **Measure Core with NetLab's row and worker limits.** The workload specified in 0.8.0 compares controller
  placement across Core versions on the same interconnect model with 1,000 failure draws and seven workers.
  Compare that with a matched batch of concurrent single-worker rows. Check ordered publication separately
  from route reuse, which requires eligible forwarding. Run the comparison before using isolated worker
  measurements to choose batch defaults.

- **Python 3.14 and free-threaded NetLab.** CI covers Python 3.11–3.13. Extend that matrix after the
  dependency set and the complete build, simulation and metrics path work on standard and free-threaded
  Python 3.14.

- **Generate interconnect variants by layout.** The interconnect study exercises an authored design and
  generates its variants with recipes. When a study also needs to vary the mesh groups or layout, express
  those choices in NetLab-Model documents or TopoGen steps and measure connection retention in the
  resulting run records.

- **Unify how metric APIs report unavailable readings.** Study readings can carry a reason, and functions
  in `netlab.metrics.model` can return `None` for an unavailable result. Revisit the return contract when a
  caller needs both kinds of metric in one report.

- **Study specifications in NetLab-Model.** A [NetLab study file](study_file.md) carries report settings and
  claims alongside a model or recipe. To carry the settings directly in a standalone Model document,
  first agree in NetLab-Model which settings are part of the language and what NetLab should consume.

- **Show the links of a dense fabric.** The schematic arranges nodes and switches large views to a grid.
  For a complete bipartite graph without declared tiers, try straight links between neighbouring columns
  in node order. Check that opening all nodes preserves the endpoints and the ability to select each link.
  [Schematic layout](../netlab_ui/static/map/layout.js)

- **Warn about links with no route in a conduit-cut study.** A link with no `via` has no conduit route
  and cannot be reached by that kind of failure. In a backbone study while 0.12.0 was prepared, `BAC` rose
  from 0.733 to 0.990 solely because the added lines had no `via`. In the checks before a run, flag links
  that no mode of the study can reach when comparable links between the same places can be cut. Keep the
  warning silent for links within a building and check it against studies with other failure selectors.

- **Show forwarding recovery after an outage by router.** For an interval with loss after an outage ends,
  [the Case map](../netlab/_screen_case.py) says `Forwarding updates by router were not recorded`.
  Recorded snapshots and aggregate recovery cannot establish when each router stopped using its old
  route. Extend the map once Sim and Model can supply bounded per-router update times for the selected
  interval.

- **Trace physical routes in coordinate-free layouts.** The schematic can draw cables between visible
  endpoints. Its large-network grid gives less route context. Revisit when users with coordinate-free
  networks need to follow shared ducts or buildings directly in the drawing.

- **Report the tightest boundary at maximum scale.** [`_Search.find`](../netlab/_bottleneck.py) can stop
  before the exact search when a quick boundary proves the limit. In a NetLab 0.11.0 test of 2,000 random
  networks of 4 to 8 places with demands between groups, another boundary had a lower ratio of capacity
  to the traffic that had to cross it in four networks. The proof held in all four. If users choose
  upgrades from this ranking, have the integer program minimize the ratio for every answer. Its current
  objective is the capacity difference.

- **Report excused traffic beside a maximum scale.** Failed endpoints can remove demand from a case
  and let that case fit a larger scale than moving its traffic elsewhere. In an example from the
  preparation of 0.12.0, `scale 1.25 (worst: case 0, no failure)` omitted that another case excused
  half the demand. The `max_scale` answer has no excused rate. When the answer format
  next changes, ask Model for that rate at each case's scale so the CLI, tables and CSV can report the largest.

- **Reduce exact arithmetic work on large time pages.** While preparing 0.12.0, `read_run` took 3.3 CPU
  seconds for a record with 9,900 demands, 100 failures, delivery and recovery. The first run page took
  another 1.7 CPU seconds, mostly creating about a million `Fraction` objects. Reopening the page took
  1 second. Start with `traffic`, `routing_periods` and `convergence_periods` in
  [the run course](../netlab/_run_course.py), [`_delivery_changes`](../netlab/_time_losses.py) and
  [`loss_time`](../netlab/_view_summary.py). If users frequently open records this large, test integer
  multiples of the recorded time and rate quanta and preserve exact totals and coverage.

- **Respect container CPU quotas in automatic scheduling.** [`available_processors`](../netlab/machine.py)
  can see more processors than the CPU time allowed by a quota such as `docker run --cpus 4`. Automatic
  scheduling can then admit more work than fits the quota even though it also checks memory and caps
  row counts. Rows compete for CPU time and their answers stay the same. When batches need this, read
  the Linux cgroup's `cpu.max` alongside the memory limit and check nested limits and manual overrides.

- **Keep published records readable when an output link moves.** A run writes through a directory
  symlink to the directory resolved at the start. If the link is retargeted, `batch[name]` tries the original
  spelling of the path and can raise `FileNotFoundError`. Keep the resolved location used for publication
  alongside the path shown to the caller. Extend the [retargeting test](../tests/test_job_paths.py) to
  read the returned row and check its identity.

- **Order numbers in the Files menu.** The file list still orders names as text, so `line10.yaml` comes
  before `line2.yaml`. Use the numeric name order already used for result rows when projects with
  numbered files need it. Preserve directory grouping and a stable order for leading zeros.

- **Pair Differences by row name when requested.** Folder comparisons pair saved answers by their
  coordinates. Two individual records can already be compared directly. If users need to compare
  whole studies whose row names stay stable while coordinates change, add an explicit pairing by name
  with duplicate and unmatched rows reported.

- **Break down case frequency by cause.** For cases from studies over time, the Case page can show the
  total draw count, the kinds of failure counted together and the current run's subtotal. When users
  need to distinguish causes that reach the same case, show the draw weight of each cause set for the
  selected runs, using one denominator.

- **Measure what path costs add to records.** Stretch metrics request delivered traffic by path cost
  and the healthy reference costs. Many distinct costs across demands and failure cases can increase
  record size. Measure the incremental size on a representative study before changing storage, and
  preserve exact costs and the distinction between absent and empty evidence.
