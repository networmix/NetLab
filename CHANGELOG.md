# Changelog

## [0.12.0] - YYYY-MM-DD

NetLab now answers three kinds of questions that 0.11.0 could not ask: how often a
network loses traffic when the demand forecast is wrong, what happens while work,
automation and staged releases change the network, and what differs between two
saved runs. Update with `python -m pip install -U 'netlab[sim]'`. Some models need
edits, each run is saved to a new directory, and time questions with
`random_failures` can draw other failures for the same `seed`.

### Changed

- **Case and Run maps**. The workspace reads the results before drawing the checked
  network. It keeps the layer controls and offers **Draw anyway** when a drawing exceeds
  its limit. Cities have their full names, as on the Model page, and the points on the
  roads between them are small. The heading and the tables of a case call a node by
  the city where it stands too, such as `Atlanta, GA: pop[1]`, with its address in the
  tooltip, and a search finds it by either. A node keeps its address where two cities
  share a name or the record does not say where it stands. `record_map()` has these
  names. `RunExplorer.record_map()` gives the compact map,
  `record_links()` gives pages of links, and `failure_moment(list_nodes=True)` includes
  the matching leaf names.
- **Model and Study**. Model previews give the straight length of a new cable,
  the rated capacity of wires carried in full, and the counts in an imported
  list. Study responses give cumulative case shares and run counts, with exact
  values for editable limits.
- **Study distribution compatibility**. Points in `distribution.series` from
  `netlab.views` and `netlab screens study` no longer have `at_or_above` and
  `above`. Use `curve_share` for the cumulative share in the direction named
  by `distribution.curve` and `weight` for the weight at the point's value.
- **Recorded run status**. `RunExplorer.record_status()` reads the run status and
  its diagnostics without loading the network view. `RunExplorer.failures()` and
  `screen_summary()` include the same `notice`. When the record has a notice and
  lacks a model or question outcomes, `failures()` returns the notice and an empty
  list of failures.
- **Recorded inputs**. Results, Study and Case show which input files have
  changed since the calculation. A comparison is available when the record
  preserves the exact source text.
- `netlab.metrics.model.mean_delivery` returns a `Quantity` with the study's
  rate unit and its exact weighted mean in `.amount`.

- **Run**. Read the loss chart and event volumes over whole convergence periods.
  The breakdown by failed elements, AS, nodes or demands follows the time selection.
  Select a participant to focus the chart and event volumes on its traffic.
  The map shows measured lost volume for the same selection.
  Returning from a case restores the interval and marks its instant on the
  chart and in the event list. Loss for an interval requires measured traffic.
- A time selection can keep the changes to forwarding tables and their recovery
  steps with `TimeSelection(recovery=True)`. The record checks this evidence
  when read.

- Python can read a node's forwarding table at an instant, the traffic and
  loss before and after each convergence, and the peak direction in the
  selected loads. `Run.loads_of(case)` can also recover omitted loads from a
  checked static case. Maintenance metrics give the peak of simultaneous work.
- Results opens timed runs on a loss chart with exact lost volumes for each
  period. The event links open Case at the recorded instant. Maintenance shows
  simultaneous work, rollout stages and what work waited for.
- **Tables**. The Results workspace opens paged study tables with sorting,
  grouping and pivots by every study axis. The CSV follows the same selection.
  A grouped value and the total in its source rows use the same runs. Links from
  Demands preserve the selected demand and failure group in Case.
  Opening a grouped value keeps a matching filter once.
  Totals state how their values are combined and which weights they use.
  Missing results identify the location searched for each record and explain why
  it could not be opened or is still being read.
  Link loads compares the recorded traffic and open capacity by case and
  direction. Group by Link to see the highest recorded load. Missing load
  readings appear as Not recorded in the table and CSV. Partial aggregates
  give their count of recorded values. Numeric filters require matching
  units, and a mixed-unit CSV gives the unit of each value. The maximum
  utilization names its case and direction.
- **Model preview** uses checked project paths for drawing sources, regardless
  of the order in which the user grants access to the libraries.
- **Maps**. Geographic views and their JSON use spherical Mercator. Routes
  follow great-circle arcs, split at the map seam, and the scale bar follows
  the latitude at the center of the visible map. Nearby nodes in a group
  have a spherical center independent of their names. Model uses the same
  place points on the map and for straight cable length.
- The map of a model lists nodes without coordinates beside it and says how many
  links it cannot draw. It never puts such a node at an estimated point.
- The cross of a failed link stands above its nodes and can be selected there, and
  the cross where the path of a demand is lost stands above them too. The count of
  failed links stands beside such a line. A diagram becomes higher, and scrolls,
  where its nodes would cover each other; where that does not part them, they stand
  in rows. What you select beside a drawing is brought into sight: a map moves, and
  comes closer to a link between near nodes.
- Under a low map its credit and its buttons have a row of their own. Before, on a
  phone, they covered marks and took their clicks. On a higher map the names of the
  nodes keep clear of them.
- A model file over 2 MiB opens at once with its size, is checked as it is and can
  be run. Before, one with an error did not open, and after a visit to another
  page an empty editor stood under its name. When another program changes the
  file, Model checks it again before it can be run.
- A change to one value of a comparison keeps the type of the others. Before, `'10'`
  became a number, `'007'` became 7, and `'a,b'` became two values.
- **Study workspace**: opening plans and reading study views reuses a bounded
  pool of local readers. A reader that fails or exceeds a limit is discarded.

- `losses` also accepts a recorded time run and a half-open window. It reports
  loss volumes and durations by traffic, failure or convergence period.

- A time selection can keep the changes to forwarding tables and their recovery
  steps with `TimeSelection(recovery=True)`. The record checks this evidence
  when read.

- Python can read a node's forwarding table at an instant, the traffic and
  loss before and after each convergence, and the peak direction in the
  selected loads. `Run.loads_of(case)` can also recover omitted loads from a
  checked static case. Maintenance metrics give the peak of simultaneous work.
- `RunExplorer.failures`, `failure` and `failure_moment` list the failures of a run
  with the loss during and after convergence, and give the loads, the paths and the FIB
  of a node at any time of one failure. What a run did not record is `None` and is
  never taken from another answer. See
  [List failures](docs/python.md#list-failures-and-follow-one-over-time).
- `RunExplorer.failure` and `failure_moment` also open the network without failures at the
  largest scale of a `max_scale` question, with its loads and the boundary that holds it.
  A scale has a `text` with as many digits as tell it from the next step of the search,
  which does not fit, and Case, Growth, Results and Tables show it.
  Results, Growth and Tables lead to this network, and its map marks the links of the
  boundary.
- Case says why a failure without a simulation over time loses traffic, how much the
  failure counts among all of its question, and which other failures lose as much.
- A question with drawn demand lists its draws on Results and Case, and not failures. A
  draw has its number, its traffic against the mean demand and, if the question also has
  failures, what failed in it. `RunExplorer.failures` gives them as `draw`, and `failure`
  as `demand_factors`. A replayed table and maintenance say what is out of service, and
  Run names each run by its place in the list.
- A run over time joins the failures of a placement only if both questions offer the same
  by their definitions, and it joins every placement that does. Equal totals of other
  demands, seeds or times joined them before, and Case then showed the loss of another
  question. The placement keeps its own loss, and
  the loss at the end of the simulation, `simulated`, stands beside it with its `interval`.
  **Simulate** is offered unless `failure_over_time` refuses the placement with the rule
  `no-time-question`. If the model lacks a time, it is offered and names the time. A case
  is also found by its title.
- Case finds any node, place, link, cable or demand of the network. A place lists its
  nodes, a link its cables, and a cable the links that it carries.
  `RunExplorer.failure_demands` finds the demands.
- A failed link that has others beside it is shown with its own name, on Results and Case
  and in `RunExplorer.failures`, where `parallel` marks it. A case opened from Study or
  Tables leads back to the place it was opened from.
- **Simulate** on the page of a case without a run over time shows the question that
  it adds to the model. If the model lacks a time of the simulation, the dialog has
  the form of times from the page of the model. Each value there says whether it is an
  example, from the model or entered. A value that nobody changes is not written, so an
  expression such as `$wait` stays. The dialog lists every line that the file on disk
  will lose or get. When
  NetLab-Sim has checked the question in the text that will be saved, it saves the
  model after consent, runs it and opens the failure before, during and after
  convergence with the forwarding tables. Undo restores the text.
  Before saving or starting, the dialog compares the recorded model and the whole study
  with the chosen inputs. The dialog shows the number and a few names of elements
  that share the same field change and lists distinct changes separately. The run
  reuses the recorded libraries and external results, and the dialog names any
  missing inputs.
- `netlab.study_changes` compares saved row definitions and settings such as
  `baseline` and `outputs` with a current `StudyFile`. The result names changed
  axes and default variables. Use `netlab_model.changes` on the effective models
  to compare the network and demands.
- **Traffic recipes**. **BREAKING** In the `traffic` step, change `model: hose`
  to `model: random_hose` and rename the optional `hose` settings block to
  `random_hose`. Each sample draws one symmetric matrix. The same seed and
  settings give the same matrices as before.
- **Installation**: **BREAKING** Require `ngraph>=0.30.0,<0.31`,
  `netlab-model>=0.5.0,<0.6` and `netlab-topogen>=0.11.0,<0.12`. The `sim` extra
  requires `netlab-sim[model]>=0.4.0,<0.5`. `pip install -U netlab` without the
  extra keeps an installed NetLab-Sim 0.3.0. Time questions are then refused with
  the command that updates it.
- **Model files**: **BREAKING** Maintenance plans with `drain`, `limits` or a single
  name in `gate`, `mitigation_time`, and a map in `max_loss` or `max_delay` are
  refused. The [changes of NetLab-Model](https://github.com/networmix/NetLab-Model/blob/v0.5.0/CHANGELOG.md)
  give the new form of each.
- **Saved records and plans**: **BREAKING** Records, plans and answers of 0.11.0 do not
  open. Only the new formats do: `netlab-run/8`, `netlab-plan/4` and
  `netlab-answers/8`. Run the models and studies again.
- **Meshes in time questions**: **BREAKING** Before and after a failure, a run now settles
  at the rates that a placement question gives. In 0.11.0 the two could differ, mostly
  by a unit of `resolution` for a demand and by more in two cases: demands of a mesh with
  the same ends all began with its first LSP, and the controller did not see traffic
  beside the meshes and placed LSPs on links that older traffic had filled. Records and
  answers name the LSPs of a tunnel in `lsps`, in place of `weight`.
- **`centralized_te` meshes**: **BREAKING** a controller now lays the LSPs of all meshes
  of a priority one at a time, on what the LSPs before them leave of each link. An LSP
  whose share fits on no path is planned with less. Before, all LSPs of a demand had one
  size, and meshes of one priority did not see each other. Loads, losses and verdicts of
  models with such meshes change. See [how a controller lays
  LSPs](https://github.com/networmix/NetLab-Model/blob/v0.5.0/docs/language.md#how-a-controller-lays-lsps).
- **Links that lose traffic for each other**: if demands cross full links in opposite
  orders, a time question now settles at the rates of a placement question or is refused
  as well. In 0.11.0 the two could differ. A refusal names the priority, the links and,
  in a time question, the moment. See [sharing within a
  priority](https://github.com/networmix/NetLab-Model/blob/v0.5.0/docs/language.md#sharing-within-a-priority).
- **Meshes in placements**: what a demand loses after a failure can change by a unit of
  `resolution` for each LSP, also with `admission: controlled`, and so can a verdict. See
  [how demands share the LSPs](https://github.com/networmix/NetLab-Model/blob/v0.5.0/docs/language.md#how-demands-share-the-lsps).
- **Tunnels in a temporary loop**: **BREAKING** Loss and downtime of time questions with a
  mesh could be too low, down to zero, or too high in 0.11.0 if traffic turned back while
  routers installed new tables. Run such questions again.
- **Random failures in time**: **BREAKING** A `loss_over_time` question with
  `random_failures` can give other numbers for the same `seed`. Run both sides of a
  comparison again. If a rule stated random failures and no question stated
  `random_failures` itself, those failures had no effect. They now run. A `gate`
  question with `iterations` has draws of its own.
- **Where results go**: **BREAKING** Without `--output-dir`, `netlab run` and
  `netlab build` save to a new directory such as `results/fabric-1` and print its
  name. Before, they wrote to the current directory and replaced earlier files. A
  given `--output-dir` must not hold a record or plan with the same name.
- **Study without metrics**: every file that declares a study leaves a plan, from the
  command line, Python and the workspace. Before, a study without metrics left only its
  records. Its folder now opens as a study, `compare` says that it needs a report with
  metrics, and `netlab diff` says if the plan of such a study is missing.
- **Interrupted studies**: the plan of a study is saved before its first record and kept up
  to date, so a cancelled, interrupted or killed study opens with the runs that it has.
  Before, only the records were left. In Python pass `plan_path` to `run_jobs`. See
  [finish an interrupted study](docs/study_plan.md#finish-an-interrupted-study).
- **One seed and one question of a study**: Study can show the runs of one seed on every
  tab, and Distribution draws the single seeds as thin lines. If a study or a single
  record answers several questions, Distribution and Loss show the chosen one. Before, a
  record with two placement questions showed neither. A question over drawn demand can
  be chosen beside one under failures, and Study of a single record no longer adds the
  records opened before it. In Python these are `seed_keys`,
  `question` and `failures` of `variants_view`.
- **The answer in words**: Results gives the answer of every question as `netlab run`
  prints it, by failure set and maintenance state, above the links to its cases. The
  verdict names each limit that some case breaks, also in `netlab run`, and a question
  with `max_delay` states the traffic in time for a single case too. Case starts with
  the limits of the question, what the case has beside each, and the demands that arrive
  too late. A limit is written in full, and a limit of the delay says which share of the
  traffic has to arrive within it. In Python these are `limits` and `late` of `RunExplorer.failure`,
  and `text` and `studies` of the questions in `failures`.
- **Results of a plan**: the page lists the rows of the plan with their states. Before, it
  listed the runs that were opened in the session, or none.
- **Limits on the Study screen**: a limit speaks of draws only where failures or demand were
  drawn, and of cases elsewhere. Before, it said `Draws delivering < 90%` everywhere.
- **`overwrite` in Python**: **BREAKING** `run_jobs` and `write_plan` no longer
  replace existing files. Pass `overwrite=True` to replace them.
- **Settings of a run in Python**: **BREAKING** `run` and `ModelJob` take
  `StaticSelection` and `TimeSelection`, no longer the `Outputs` of NetGraph and
  NetLab-Sim.
- **Removed from Python**: **BREAKING** `StudyPlan.source_paths` is gone. Keep the paths
  of your inputs and pass them as `inputs` to `preview` or `run_jobs`. In place of
  `netlab.metrics.paired.normalize_pair`, call `paired_effect` of the same module with
  the same arguments. It returns the effect and the reasons why there is none, and
  keeps exact fractions: the ratio of 3 to 2 is `Fraction(3, 2)`, not `1.5`.
- **Probabilities of failures**: **BREAKING** `build_failure_policies` could write a
  weight that the model reads as a slightly different number. It now keeps the exact
  one. Build such policies again. Their draws can differ for the same `seed`.
- **Browser**: the workspace needs a browser that can import JSON modules, which
  Chrome does from version 123, Firefox from 138 and Safari from 17.2.
- **Workspace editing**: Save keeps a draft with model errors and shows its
  check.
- **Workspace calculations**: startup options set solve and build deadlines
  and how many rows may run at once. Each row has a memory budget of 3 GiB.
  A calculation can run selected questions of one saved model and publish a
  record that opens with `netlab inspect`.
- **Limits by class in Python**: **BREAKING** `Outcome.violations`, `Delay` and
  `targets` of a case view give the place of a limit in its list as `key`, and what it
  selects as `demands`. Write `Delay(key=0, demands="gold", limit=limit)` for
  `Delay("gold", limit)`. Text and screens name the selection as the model writes it,
  such as `priority <= 1`.
- **Maintenance gates look ahead**: before work starts, a `gate` checks the whole time
  that it will affect the network, with the demand and the outages known by then.
  Before, it checked only the moment of the start. Work that would do harm later now
  waits. A gate no longer holds work that changes nothing because its element is already
  down, or that another start at the same instant makes safe. Other limits can still
  delay it.
- **Groups that fail through a member**: answers with `expand_groups: true` can change.
  See the [changes of NetLab-Model](https://github.com/networmix/NetLab-Model/blob/v0.5.0/CHANGELOG.md).
- **Load of a link after a partial failure**: **BREAKING** if a failure takes some
  circuits of a link, `utilization` in load rows divides by the capacity left, as
  `max_utilization` does, and its `basis` is `in_force` instead of `configured`. Before,
  a link that broke the limit at 100% could read 50%. Rows give both capacities.
- **Load of several domains and meshes**: the color and share of a link on the Case
  screen count all traffic on it. Before, only the largest part counted.
- **Path stretch on the Study screen**: the p99 of a variant is the median over the cases
  that deliver traffic, by weight, and then over the points, as `latency_stretch` and
  `netlab compare` have it. Before, the screen showed a mean, which could differ.
- **Runs with different horizons**: `compare` and the Study screen show both values
  and no difference, ratio or median. Before, they subtracted them.
- **Units and times in text**: a lost volume reads `24 Gb` everywhere, not
  `24 Gb/s·s`, and a time of ten minutes or more reads `3 d 1 h 30 min`. The text also
  says how long traffic was lost. `--json` and Python keep the units of the model.
- **Rounded numbers**: a value and its limit, or two values that are compared, get as
  many digits as it takes to tell them apart. Before, a confidence level of 99.999% read
  `100%`. The Case screen now rounds long numbers of a time run, which it used to show
  in full, as in `about 15.3691223788 Gb`.
- **Name of a time metric**: tables call `time_metrics.largest_convergence`
  `latest start of stable forwarding`. In a run with maintenance it is usually the
  end of the last task and says nothing about how fast routes converge.

### Added

- The link-list import API gives the detected format, nearby groups of nodes,
  their spherical centers and missing measurements. The preview facts API
  counts and lists wires carried over a cable or route, and
  `Topology.wires_partly_over` selects those with circuits elsewhere. The recipe catalog
  gives the top-level option names and file options declared by TopoGen.

- `failure_over_time` prepares a time question for one static failure at time
  zero, preserves the placement's written demand selection, and lists the timing
  facts and any required SPF delay. `check_failure_over_time` checks the
  proposal, new or existing, in NetLab-Sim before an edited model is saved.
  See [time runs](docs/time_runs.md#follow-a-static-failure-over-time).

- **Report of a running study**: the `published` event of `run_jobs` has the `report` of
  the study with the questions that its metrics read.
- Check offered traffic, maximum component power and platform capacity with
  `netlab.warnings`. The same warnings appear in the CLI, saved runs and preview.
- The local UI reads CSV, text or GML link lists into a draft. It identifies
  missing link capacities and node coordinates and reports invalid rows by line.

- `netlab.cable_routes` suggests ways over laid cables between two places and
  reports their shared cables and length evidence.
- **Refused records**: `RecordError.issue` says in a code whether a file is a record of
  another format, a damaged one or no record. See [saved
  records](docs/python.md#run-model-jobs-in-python).
- `Case.removed` has what a case takes from the network, to compare cases without the
  names of their failures. `Case.fullest` has the fullest direction with its exact load.
- `read_study` checks saved study publications and keeps missing, foreign and
  damaged rows with their reasons. `compare` can use the available pairs.
- **Model page** at `/next`: draw a network on a map or as a diagram, and edit every part
  of a model from its outline, the drawing, one page with all settings or the text. Each
  change keeps the comments and the order of the file. All variants of a study are built
  after a change, and the ones that NetLab refuses are marked. **Save** writes the text at
  once, also while the model is being checked or when NetLab refuses it.
  While a run goes on, **Save** is refused, because the run still reads its files.
- **Map from Census data** on the Model page: the step `geography_from_census` has all its
  settings there. **Build the map** starts its build, shows the step it has reached and can
  be stopped. Later checks use the map until its settings change. In `netlab ui` this build
  has up to 600 seconds and 12 GiB, also in a run.
- `netlab.views.short_elements` lists cables that are shorter than the distance between
  their ends.
- Draw a model, topology or case through `topology_view`, with domain membership,
  effective units and source places.

- **Assumption of `sizing`**: the run record keeps `assumptions` of the step, which says
  how the traffic of a city was divided over its PoPs. If a later step of the recipe
  adds a controller and the division is not stated, `check`, `preview` and `run` refuse
  the row and name the values to choose from.
- **Names that match nothing**: with `unused_names: allow`, the steps `equipment` and `ports`
  leave out names that a row does not have. The run record lists them in `unused_names`
  of the step, and `netlab check` warns about a name that was left out in every row. See
  [Check a source before running](docs/cli.md#check-a-source-before-running).
- **Recipe preview**: `preview` can build through a selected step, reuse
  verified completed steps, report progress and cancel a running build.
  An explicit bounded preview can prepare Census geography for later checks.
  See [Build a recipe prefix and resume it](docs/python.md#build-a-recipe-prefix-and-resume-it).
- **Plans below the demand**: if a run keeps the plans of meshes with
  `StaticSelection(plan=True)`, its summary names the case and the demand whose LSPs miss
  the most bandwidth, and `case.lsp_plans` has all of them. `pair_requested` and
  `pair_planned` give the totals for all demands on the pair. Without the plans, the
  summary of a question with meshes says that they were not recorded. See [the summary of a
  run](docs/python.md#read-the-summary-of-a-run).
- `run_jobs(previous=…)` reuses checked answers after component price and
  power changes when the prepared model and installed producers give the same
  inputs to the questions. Saved studies open using the records beside their plan.
- **Risk of a wrong forecast**: a placement with uncertain demand says in what share
  of the draws the network loses traffic, how much it loses, for each `priority` too if
  there are several, and how often each limit is broken. The same numbers are in
  `--json`, `placement_losses` in Python, the study metric `draw_losses` and on the
  Study screen.
  `significance` adds confidence intervals. Such questions have no `BAC` and `BW@`, and
  `cost_power` prices only the delivery of the healthy network. See
  [Plan for a forecast that can be wrong](docs/uncertain_demand.md).
- **Losses of listed failures**: `draw_losses` and `placement_losses` also read a
  question without `iterations`, such as one that fails each link in turn, and count its
  cases by their exact chances. In Python such a chance is a `CaseShare`, which has no
  number of draws, and `run` and `inspect` print it. `worst_lost_ratio` is the greatest share of the demand
  that is lost in one case or draw. See [Verdicts in a model
  study](metrics.md#verdicts-in-a-model-study).
- **`netlab diff`**: compares two result directories or two run records after an edit.
  It says which inputs changed, matches the rows and gives the change in each answer,
  or the reason why two answers cannot be subtracted. In Python it is `diff`. See
  [Compare two runs after an edit](docs/cli.md#compare-two-runs-after-an-edit).
- **Outline of the world**: `netlab.views.world_outline` gives the land and the states
  that NetLab draws under a network to a program that draws a map of its own. See
  [The network by site](docs/python.md#the-network-by-site).
- **Variants side by side**: `netlab.views.variants_view` gives the medians and effects of
  `compare`, the curve of the available bandwidth and the loss by failed elements for each
  variant of a study, and can set a second run beside it, also one with other units. See
  [Read Study, Tables and Case](docs/python.md#read-study-tables-and-case).
- **What extra capacity buys**: `run`, `compare` and the Study screen give the added
  CAPEX of a variant, the scale and mean delivery that it adds, and the price of each
  unit. A variant without a price says why. See
  [What extra capacity buys](docs/studies.md#what-extra-capacity-buys).
- **Maintenance, health and automation in time runs**: the answer has a schedule of
  the work, with what each task waited for. It says when groups were unhealthy and
  what automation drained. The Case screen draws lost traffic, failures, health,
  drains and work on one time axis. See
  [Follow work, health and automation](docs/time_runs.md#follow-work-health-and-automation).
- **Staged releases**: the answer gives the stages of each campaign, the targets it
  affected, how it ended and how many targets had each value over time. This covers
  software versions, link capacity and any other field that a campaign sets. See
  [Follow a release in stages](docs/time_runs.md#follow-a-release-in-stages).
- **Deadline of the work**: with `finish_by`, the answer says whether all work ended
  in time, how late it was and in what share of the runs. See
  [Ask whether the work ends in time](docs/time_runs.md#ask-whether-the-work-ends-in-time).
- **Study metrics for work**: `maintenance`, `health`, `campaigns` and `finish_by`
  compare variants. Name the plan, policy, campaign or field if the question has
  several.
- **Demand that changes with time**: time runs follow it, and a `gate` checks each
  moment with its own demand, so work that would lose traffic by day waits for the
  night. `netlab run` leaves out the questions that only a gate can ask, and says so.
- **Variants side by side in Python**: `compare` returns `metrics` with the median, all
  points and the paired effect of each variant, and says which points are left out and
  why. It also compares the rows of a study plan under another report, for example with
  another baseline, and marks the result `post_hoc`. `netlab.metrics.catalog` lists the
  readings with their labels and the direction that is better. See [Read the
  result](docs/studies.md#read-the-result).
- **Tests only for declared effects**: **BREAKING** an effect or a claim that no plan
  declared before the run has its estimate, without an interval or a `p`. A ratio in the
  table of **Study** has no interval either. The claims below the table keep theirs.
- **Where the traffic is lost**: `losses` in Python divides the loss of a placement
  study among the failed elements, the failure rules, the demands, the reasons, the ends
  of the traffic or their AS numbers. Everything that takes part has the whole loss, with
  the part that it has alone beside it. `Case.cause_weights` gives the exact weight of
  each combination of causes behind a case. See [Divide the loss among failures and
  traffic](docs/python.md#divide-the-loss-among-failures-and-traffic).
- **Capacity left in Python**: `case.open_capacities` gives it for each link direction,
  under the keys of `case.loads`.
- **Recipe step `augment`**: raises the capacity of chosen links. The run keeps their
  capacity before and after.
- **Modelling patterns**: a [page](docs/patterns.md) with complete models for a service
  at two sites, a service that needs a data centre, and the operators' access during
  an outage.

### Fixed

- Generated links use their resolved endpoints in display names. Links keep
  their full addresses in selections and filters. Parallel links use full
  addresses when their shortened names would collide.
- Results preserves the exact wording and case of answer lines and study headings.
- The Census build limit follows the parsed recipe. Run uses the measured loss to
  decide whether to request colors for its map.
- Running and reading studies with exact averages of thousands of digits works
  in the CLI and results screens. Exact JSON retains the full fraction.

- Tables preserves why a reading is missing in groups and pivots. Case counts
  exclude inapplicable readings and explain undefined values, including path
  stretch when no traffic arrives. CSV includes the same reasons.

- `netlab diff` names the damaged record or plan itself, not a temporary copy of it.

- The new UI opens the file supplied to `netlab ui`. Input lists open for reading.

- Pasting a link list detects CSV, text or GML when the form omits the format.

- **Limits of draws on the Study screen**: if the records of a variant state other
  limits, or for other demands, each limit now has a column of its own with the draws
  that it judges. Their breaks were added up under the first limit.
- **First opening of a large study**: the screens of a study showed no numbers until
  nearly all records were read. They now show those of the records read so far.
- **Variants with one label**: the number `20`, `20.0` and the text `"20"` in one axis
  shared a name, and links from Study to Tables opened the wrong rows or none. The
  screens now find a variant by its typed value and add the type where names coincide.
- **`netlab diff` after a smaller grid**: the refusal of old records beside a new plan
  names their files.
- **Medians on the Study screen**: if a variant had no reading for a seed or a load,
  each median used the points of its own variant, so the variants were compared on
  different points. They now use the points that all variants have, as the text of a
  study does, and the screen says how many it left out.
- **Loads of a scale search in Python**: `netlab.run` with `StaticSelection(loads=True)`
  left out the loads of a `max_scale` question. They are now those at the largest scale
  found.
- **LSP meshes over BGP**: a placement or maximum scale whose demands all belong to meshes
  was answered in a domain with `routing: bgp`, with LSPs across all AS numbers, and
  could show loss where there is none. It is now refused. Ask a `loss_over_time`
  question.
- **Many drawn failures**: 20,000 draws of `steady_state` failures over 4,811 cable
  segments are prepared in 2 s, before 69 s, and stay the same.
- **`BW@90` and `BAC`** are now described as shares of the failures that a question asks
  about and not of time, also in a line below the table of `netlab compare`. They also
  count the traffic of a failed site, which `max_loss` excuses. See [bandwidth at an
  availability level](metrics.md#bandwidth-at-an-availability-level).
- **Messages that name the option**: `run --loads` without a time question and `inspect`
  with `--case` or `--timeline` on a question of the other kind say which option to
  change. `--max-rows 0` is refused before the run.
- **Healthy network in a study**: if a failure set could cut something that no link
  uses, such as an empty duct, `alpha_star`, `delivered`, `bac` and `cost_power`
  were `not established`, and a comparison had no healthy load.
- **Replay of a table recorded under a failure or drain**: such a replay was taken for
  the healthy network and read `healthy 0 of 10 Gb/s`. The summary now reads
  `worst 0 (lost 100%)`, `inspect` names what is out of service, and reports no longer
  use the replay as the healthy reference. The Case and Tables screens said `No failure`
  and gave 0 both for the loss without a path and for the loss for lack of capacity,
  although a table does not tell them apart. They now say `Cause not recorded` and give
  only the total.
- **Random failures in the list of runs**: a run whose links failed only after its
  start was shown as `No failure`.
- **`netlab run --loads`**: the option failed for a study with metrics. For other runs it
  left out the delivery over time, so the Case screen had no loss on its time axis. As
  before, the option needs a time question.
- **Case screen**: the screen failed if a failed link is one of several that one entry
  declares and the record also has a static question. If you followed a link to the case
  that was already open, it could say that it cannot show the answer. Its link to the
  table of link loads could open the records from before the last run.
- **Median of a time**: the table of a study dropped the fraction, so 270000.2 s read
  `270000`.
- **Place of a refusal in a study**: a missing field was reported at `<records#1>` in
  place of the file, line and column.
- **Unit of site capacities**: the map left it out if the model states no unit of rate.
- **Warnings in Python**: `Run.warnings` of `netlab.run` was empty for link ends without a
  pair, which a saved run reported.
- **Several matching questions in a study**: the refusal now names the field that
  selects one, such as `study: {placement: ...}`.

## [0.11.0] - 2026-12-24

### Added

- **Bottleneck of the maximum scale**. `netlab run`, `netlab inspect`, `--json`
  and `summary_view` name the places whose links cannot carry what has to cross
  them at the next step, with the capacity, the traffic and the corridors. With
  the same rounding, no routing delivers that traffic. If no such boundary is
  found, the answer says so and gives the closest one. In networks of moderate
  size it also says when no boundary between places rules out the next step.
- **Offered load beside reliability**. The table of `netlab run` and
  `netlab compare` gives the healthy load of each variant beside `BAC` and `BW@`
  and says when they compare rows `at different offered loads`, also in the text
  of a claim. The numbers are in `--json` and `summary_view`. The answer of Study
  has them too, with the rows held by one boundary joined.
- **Bottleneck on the Study screen**. Under the variants stands what holds each
  of them at its maximum scale, seed by seed, with the capacity and the use of
  every corridor. If nothing is established, the screen says so and keeps the
  nearest boundary folded. A link opens the case with no failure. The offered
  load stands beside `Delivered under failures`, or under the table if it is the
  same for all variants.
- **Bottleneck on the Case screen**. The case with no failure of a maximum-scale
  question names what holds the network. The drawing marks the side, outlines the
  corridors and writes their use and capacity on them. A table gives the same
  numbers. Places with one name stay apart on it.

### Changed

- **Repeated questions with `netlab screens`**. The command keeps a summary of
  each record it has checked and shares it with the workspace. While the record
  and the code stay the same, the next question reads the summary. The recorded
  link loads are kept too.
- **`netlab screens --jobs N`** reads up to `N` records at once.
- **Opening cases in the workspace**. The workspace keeps the two run records
  used last, so a return to the previous one does not read it again. When a
  failure or a variant is chosen in Study, the workspace starts to read the
  record of its worst case before the click. This can take about 2 GB of memory
  on large records.
- **Study plans**. New plans use the schema `netlab-plan/3`, which also keeps the
  file paths as the study writes them. NetLab 0.10.0 cannot open them. Saved
  `netlab-plan/2` plans still open.
- **Screen summaries**. Summaries made by `netlab.views` 0.10.0 are refused with
  a request to read the run records again.

### Fixed

- **Comparisons with refused rows**. `netlab run` keeps the comparison
  table when a row or question is refused, with the reason and exit code 1.
  `run` and `compare` show how many planned pairs give a usable difference
  for each metric, including in `--json`. Medians use the points shared
  by variants with readings. Healthy loads and claims show their own
  counts when incomplete. A comparison error leaves the published rows,
  plan path and refusal diagnostics visible.
- **Scale over several seeds**. Study gives the median of the seeds, as for
  delivery, and says so. Before, it gave their mean without a word, which can
  be a scale that no row reaches. If a seed has no feasible scale, the variant
  says `3 of 4 seeds`. Path stretch and loss now say that their mean is over the
  draws of all seeds together.
- **Column `Scale α*` in Study**. It was `α*`, and says that it is the median of
  seeds also when the chosen question has no case to show. For the maximum-scale
  question itself with no failures, it replaces the equal column `Scale`.
- **Closing a workspace reader on macOS**. Starting a run or closing the
  workspace no longer fails with `Operation not permitted` when the process that
  read a record has just exited.
- **Records of different studies**. `netlab screens` and the workspace averaged
  records of two studies, or of one study run before and after a change of an input
  file, and showed one number that neither run had. They now refuse such a set and
  name the difference. Records from 0.10.0 that do not say enough need the plan
  of their run (`--plan`). The same record given twice counts once.
- **Row names**. A row named like a value of an axis keeps its own variant in the
  study, the tables and the case.
- **Several plans**. After a switch between plans in the workspace, each result and
  read error stays with the plan that it belongs to.
- **Case screen**. "More" loads the rest of the losses and objects of the open
  variant.
- **Cases in several browser tabs**. A case waits for its turn when another tab is
  opening one. If the study advances while the case waits or draws, its answer
  uses the current snapshot or reports a stale link. Links to the archived
  snapshot still open it.
- **Loss that was not recorded**. A time run whose load series says `"loss": null`
  opens with its places of loss unknown. Before, reading them raised a `TypeError`.

## [0.10.0] - 2026-12-23

### Added

- **Studies in the workspace**. The editor previews, saves and runs a file with
  `study` or `recipe` sections. Choose the previewed row, run every row with
  the file's own metrics, and keep the previous answer beside the source.
- **Case screen**. One failure at a time: how much traffic was lost and by which
  demands, then the network with what failed. It names each failed element,
  including a whole bundle of links or one direction of it. Open a city in place,
  search for a link, node or demand, and keep a demand selected from case to
  case. Each line has the color of its fullest link, recorded or recomputed on
  request. A run in time shows its loss by interval, the network in the chosen
  interval and the static case with the same failure, if the record has one. A
  network without coordinates is drawn in rows. A link to the screen restores
  what it shows.
- **Links through an object**. The case and the editor list the links that pass a
  chosen node, building, duct or route, with their number and capacity.
  `objects(..., through=ref)` gives the same page in Python, and `failed=True`
  lists the links of a case that failed fully or in part.
- **Map of a draft**. The editor draws the network of a draft as the case screen
  does, with layers and the inside of cities and sites. A draft with an error
  keeps the last valid network, marked. `netlab.views.preview_sites` opens
  places and follows a demand without a case.
- **Groups of failures**. Failures of one kind with the same effect on the
  network are one row of the study. It unfolds into the size of the group in the
  model and the elements that failed. Its numbers open the cases behind them, and
  a case shows the whole stretch of the group.
  Tables group and filter by it.
- **Shares of several seeds**. A share of the probability is taken over all the
  selected records. A variant that has both exact probabilities and draws shows
  them apart.
- **Claims of a study**. During a run a claim is judged once every row that its
  verdict depends on is ready. Claims with the same verdict for the same reason
  are one line that unfolds. A cell without a comparison says why.
- **`netlab screens`**. The command prints the data of the study, a table or a
  case from published records as JSON, and a table also as CSV. The format of
  requests and answers follows the screens and can change between versions. See
  [the guide](docs/cli.md#export-the-study-tables-and-cases).
- **Python screen API**. `netlab.views` can prepare record summaries, assemble
  a study and read the same queries and answers as the CLI and workspace. Their
  format can change between versions, as for `netlab screens`. See
  [Read Study, Tables and Case](docs/python.md#read-study-tables-and-case).
- **Answers during a run**. The study, its tables and an open case follow a run
  while its rows are computed, and keep filters, order and scroll. A link names
  the records it was made from once the run has ended.

### Changed

- **Installation**: Require `netlab-model>=0.4.1,<0.5` and `netlab-topogen>=0.10.1,<0.11`.
- **Recipe batches**. Matching prefixes on a worker share a checkpoint and
  every row retains its full trace. With three or more processes, NetLab
  can build separate groups in parallel. Shared custom steps keep a single
  builder. The run checks some of the model builds against a fresh one. A mismatch
  stops it, and `netlab run` reports the stage in text and JSON.
- **Load readings**: A `max_scale` question run with `loads` records them at the scale that it found. Before, that question was refused.
- **Loads without a request**: Records keep the link loads of the healthy case and of the worst cases of a placement or scale search, also without `loads`. Records grow accordingly.
- **Local workspace**: **BREAKING** The study, its tables and the [case](ui/README.md#inspect-a-saved-run) replace the **Case**, **Results**, **Timeline** and **Compare** views, **Copy focus** and **Restore focus**. The editor draws a draft as the case does, in place of the **Logical**, **Physical**, **Isometric** and **Network by site** drawings, pinned objects and the neighborhood view. A [link](ui/README.md#share-what-you-see) holds what a screen shows. Opening a record shows its study. Check a plan and its original inputs with `netlab compare`.

### Fixed

- A case opens when its failure takes a bundle of links down: by its own name, in one direction, or with a node, place or domain that holds it. Before, `RunExplorer` and `Topology.with_case` ended with `KeyError`.
- A worker that dies while receiving a task fails only its own row. Before, every
  row that was not finished failed with it.

## [0.9.0] - 2026-12-23

### Added

- [Study files](docs/study_file.md). `netlab.study_file.read_study_file` expands a model, optional recipe and study settings into Python jobs with typed coordinates.
- **Model warnings** from shared link ends appear in `run`, `build` and `check`. The run record stores structured warnings from the final model, validates them on read and formats them for `inspect` and JSON clients.
- **Run cases**: Each of `Case.leaves` gives what the flow [`offered`](docs/python.md) next to what was `delivered`.
- **Build**: `netlab build --save-model FILE` also writes the [built model](docs/cli.md#build-and-run-generated-models) as JSON or YAML. It never replaces a file.
- **Summary**: `summary_view` and `summary_text` in `netlab.views` give the [short answer](docs/python.md#read-the-summary-of-a-run) of a run or a comparison in Python.
- **Tunnels**: `loss_over_time` questions run on backbones with `centralized_te` meshes. NetGraph places the tunnels as their controller, every 30 s by default. The answer gives each demand's loss, the tunnels that broke, the cycle that replaced them and when the controller reads: `controller_phase` is `worst` by default, `mean` or a time, and the answer repeats which. See [Run a backbone with tunnels](docs/time_runs.md#run-a-backbone-with-tunnels).

### Changed

- **Installation**: Require `ngraph>=0.29.0,<0.30`, `netlab-model>=0.4.0,<0.5` and `netlab-topogen>=0.10.0,<0.11`. The `sim` extra requires `netlab-sim[model]>=0.3.0,<0.4`. If NetLab-Sim is already installed, update it with `python -m pip install -U 'netlab[sim]'`. An earlier NetLab-Sim cannot run time questions with this release.
- **Saved files**: **BREAKING** NetLab opens run records `netlab-run/5` and `netlab-run/6` and plans `netlab-plan/2`. Records and plans of NetLab 0.8 are refused. Run their models again.
- **Recipe files**: **BREAKING** `run`, `check` and `build` read the same model file with optional `recipe` and `study` sections. Move the content of a recipe's `model` section to the root of the file, and use `add` for later declarations. `check --recipe` has been removed. The record of `metro.recipe.yaml` is now `metro.recipe.run.json`. Runs and plans retain the study source and its typed coordinates. Opening a plan with source grants checks the study revision. Directory runs compare each study separately and check output paths across all files before starting.
- **Study files**. Each variable assigned on an axis must be read.
  Summaries identify rows with identical models in `same_model_rows`.
  Use `shared_through: start` when the first step can differ and
  `shared_through: {step: start}` for a custom step named `start`.
  NetLab checks each pair as soon as both builds finish. A mismatch
  stops the run and preserves published rows.
  Repeated numeric coordinates such as `[8, 8.0]` are refused. Conflicts
  with `add` identify earlier declarations and explain external file scope.
  Warnings and solve refusals for an added record name its file and line.
  Only studies measuring `bac` can set `bw_levels`.
- **Study comparisons**. `run` and `build` use the file's metrics, baseline and
  claims. With `--jobs`, comparison workers check each saved record once and
  return the readings and row summary together. `compare` reuses the pinned plan.
- **Recipe batches**: Matching prefixes share a build checkpoint and every row retains its full trace.
- **Batch results**: A batch opens its published runs on demand and binds each opened row to its publication receipt.
- **Study plans**: `netlab-plan/2` binds each row to model digests before solving. Run records retain the effective model after preparation.
- **Run publication**: Workers validate and seal records before atomic publication. Run schemas are now `netlab-run/5` and `netlab-run/6`.
- **Model documents**: Run records and recipe trace digests use compact JSON.
- **Local workspace**: When two open runs have the same name, the lists of runs add the file of each.
- **Local workspace**: [**Results**](ui/README.md#inspect-a-saved-run) shows the summary that `netlab inspect` prints and opens each case or time run it names.
- **Local workspace**: **Case explorer** lists [every case with its delivery](ui/README.md#inspect-a-saved-run), the greatest loss first, and orders the whole question before it splits the list into pages. A question opens on the first case of the list. **BREAKING** `RunExplorer.case_rows` gives the same pages in Python and replaces `RunExplorer.cases`.
- **Local workspace**: **Network by site** in **Case explorer** draws the [whole network](ui/README.md#inspect-a-saved-run) with what the case took down, which demands lost traffic and why, and how much was lost on the way to each city. If places have coordinates, the network stands on an outline of the world, links follow their physical routes, and junctions are placed from lengths. **Network** has the same map. `RunExplorer.sites` gives it in Python.
- **Local workspace**: **Refresh files** in **Project files** lists the open folder again, and opening a file shows at once what is being opened and for how long.
- **Metrics**: `measure` reads a metric from any completed record that holds its data, including records from `netlab run`. Cost and power come from the recorded model. A value whose metric the run did not name has `post_hoc: True`. A refusal names the missing data and how to keep it. `compare` on ordinary rows accepts the same records. Study plans keep their exact checks.
- **Claims**: **BREAKING** Only a `StudyPlan` declares a claim before the run. `compare(jobs, records, report=...)` still computes its claims, marks each with `post_hoc: True`, and gives a tested claim the conclusion `descriptive`. Use `run_jobs(jobs, report=report)` and `compare(batch.study, batch)` for a conclusion.
- **Command line**: **BREAKING** `run`, `build`, `inspect` and `compare` print a [summary](docs/cli.md#read-verdicts) in place of verdict lines and indented JSON. A placement line adds the healthy delivery, the worst case with its loss, BW@90 and BAC. `compare` prints medians by variant and the declared claims. `inspect` and `compare` print the full data only with `--json`, where `data` gains `summary`. Decimal scales replace fractions. The case number in a line is the one `inspect --case` takes.
- **Command line**: Progress goes to stderr with the row number, coordinates, stage and time. Errors on stderr always name the row and the file. A closed pipe, as in `netlab inspect RECORD | head`, ends the output without a traceback.

### Fixed

- **Time runs**: `inspect --timeline` no longer writes "with no maintenance" for a run whose question plans maintenance.
- **Local workspace**: A run, a case, a list of objects or a time run that is opening still opens when another action comes before its reply.
- **Study verification**: Comparison checks directly named model sources. Local plan reruns refuse previously refused rows and rows whose effective models cannot be recovered from their sources.
- **Batch publication**: Timeout records are sealed without waiting for an unrelated solve. Refusals during study model preparation record their duration.

## [0.8.0] - 2026-12-23

**BREAKING** NetLab answers questions in NetLab-Model documents. Run authored models with `netlab run` or generate models from TopoGen recipes with `netlab build`. Both write one checked run record per row, `netlab-run/3` or, with link loads, `netlab-run/4`. See the [command-line examples](README.md#run-and-build-models-from-the-command-line).

### Changed

- **Installation**: **BREAKING** Require `ngraph>=0.28.0,<0.29`, `netlab-model>=0.3.3,<0.4` and `netlab-topogen>=0.9.0,<0.10`. Install `netlab[sim]` for time questions and `netlab[visualization]` for the SVG/PNG renderer.
- **Geography**: New `netlab build` runs use resolved model length units for geography imports, Census generation, site-link metrics and generated gravity and hose distances. Census generation sums the measured pieces of each road segment before converting its length to the model's length unit. Geography imports require matching time units when the map declares physical delays or timers.
- **Command line**: **BREAKING** Give both commands an input file or directory and `--output-dir`. Use `--jobs` for concurrency and `--deadline` to limit each worker task. Use `run --question` to select questions and `run --seeds` to repeat drawn time questions with specified seeds.
- **Results**: **BREAKING** [Run records](dev/ARCHITECTURE.md#run-records) replace the scenario results and timing files. Answered questions carry `netlab-answers/2` documents, or `netlab-answers/4` for time answers with link loads. In Python, use `run` for in-process results, `ModelJob` and `run_jobs` for published batches, and `read_run` to reopen records. All three expose named outcomes and cases.
- **Time records**: NetLab rejects time answers at publication and refuses to open saved records when any time run's horizon, quiet time or precision differs from the effective model settings for its question. Valid partial runs can be read over their recorded coverage.
- **Bandwidth**: **BREAKING** NetGraph rounds available capacity down and offers up. It refuses positive capacity below one quantum, including after a failure. Placements that use a `max_scale` answer inherit its quantum.
- **Sampling**: **BREAKING** The same seed can produce different draws. Set each study's draw seed in the model.
- **Availability**: Normalize each case to the row's healthy delivery and cap the share at one. The healthy case contributes only its actual weight. Cost and power rates use each row's own healthy and reliable delivery.
- **Paired tests**: **BREAKING** Use `compare_claims` with an explicit `alpha` in place of `paired_t`. Declared claims use paired version `"3"`, which evaluates exact differences and ratios before rounding. Zero spread gives no p-value. `holm_adjust` keeps unavailable tests in the family.
- **Logging**: **BREAKING** Set `NETLAB_LOG_LEVEL` to a standard level name such as `INFO` or `DEBUG`. `set_global_log_level` also accepts numeric levels. Invalid names raise `ValueError`.

### Added

- **Model variants**: Run explicitly authored variants as independent rows. The [DC1 to DC2 example](README.md#run-and-build-models-from-the-command-line) compares a capacity increase with a physically separate route.
- **Records**: Inspect the effective model, build steps, package versions, failure cases and metric versions. [Reuse checks](docs/run_record_identity.md) require complete answers and verifiable installations.
- **Verdicts**: Both commands print placement verdicts, including the worst delay group for multi-case studies with traffic, and the least maximum scale across judged cases. A violated bound is a valid answer.
- **Loss line**: Both commands print the loss and the start of the final stable interval for each `loss_over_time` question. With several runs, the line names the worst case and its failures. An incomplete run is reported as [no answer](docs/time_runs.md#read-the-loss-line).
- **Loss places**: `netlab run --loads` prints the places, causes and priorities that lost the most traffic. `TimeLoads.loss` has [all of them](docs/time_runs.md#see-where-traffic-was-lost). The local workspace lists them under **Timeline**, **Link load**, and draws the loss of a selected link over time. **Timeline** opens on the run that the loss line describes.
- **Time runs**: [Answer `loss_over_time`](docs/time_runs.md) with NetLab-Sim, including maintenance gates, delivery intervals and forwarding captures. `time_metrics` reads worst and weighted loss and convergence from an answers document.
- **BGP**: `loss_over_time` questions run on domains with `routing: bgp`, between autonomous systems and [inside them](docs/time_runs.md#run-bgp). Other questions that need the routes of such a domain are refused.
- **Link loads over time**: Set `TimeSelection(loads=...)` to keep the [traffic and capacity of selected links](docs/time_runs.md#read-the-traffic-on-a-link-over-time) during a time run. Read them with `TimeRun.loads`, or one direction with `timeline_view`. `netlab[sim]` requires `netlab-sim>=0.2.5,<0.3`.
- **Row limit**: Set `ModelJob.max_rows`, or `--max-rows` for `netlab run`, `build` and `check`, to build a model above or below NetLab-Model's [default row limit](docs/cli.md#raise-the-row-limit). The run record keeps the limit and opens with it.
- **Failure policies**: `build_failure_policies` puts designs on one weight scale and checks shared modes. Length-based rates use the model's length unit. See [Failure policies](docs/failure_law.md).
- **Studies**: Use `readings`, `measure` and `compare` to [compare planned rows](docs/studies.md). A pair differs along the comparison axis and has the same other coordinates. Claims use answers in one rate unit. `check_row` checks the planned row name and coordinates for every record. For completed rows, it also checks the model, settings and declared build evidence.
- **Study plans**: Save declared intent and publication receipts with `write_plan`. Reopen with `read_plan`, explicit original input grants and the separately retained SHA-256 for comparison. Time claims also check equal horizons and matching time units.
- **Command line**: Validate sources with `netlab check`, browse checked evidence with `netlab inspect`, and verify a pinned study with `netlab compare`. Use `--json` for one structured response.
- **Directional loads**: For a computed placement, `Case.loads` gives the loads in each direction and routing scope when the row requests `loads` or `edge_flows`. `Case.has_loads` says whether they are available.
- **Jobs and topology**: Preview input, observe worker and publication events, cancel a batch, and link effective physical and logical topology to a selected case through the public SDK.
- **Publication**: Pass `overwrite=False` to `run_jobs` or `write_plan` to require unused output names. Published job events carry the producer's checked run digest.
- **Local workspace**: [Run `netlab ui`](ui/README.md#install-and-open) after installing NetLab to edit example or project models, see source diagnostics, and preview topology changes before saving and starting a run. Explore linked cases and timelines, control batches, and reopen study comparisons.
- **Saved-run viewer**: Browse long case lists by offset and search large topologies by link, endpoint or other object. The workspace and Python `RunExplorer` page through checked evidence and load focused topology and wire delay on demand. In the workspace, compare a static case with recorded delivery at a selected instant when the conditions match. Copy a checked case and object selection with its view and any selected demand and instant, then restore it in another session with the same run file.
- **External clients**: Work through the shared-duct example using the versioned [NetLab skill](skills/netlab/SKILL.md) and public CLI and Python APIs.
- **Metrics**: Read bandwidth availability, scale and priced equipment from records or calculate [metrics](metrics.md) on plain observations. `placement_bandwidth` returns the exact event area. Specify `probabilities` and name the study when several are available.
- **Path stretch**: Compare delivered path costs with each flow's least healthy path cost. `best_path_share` counts exact matches. The two threshold shares use inclusive limits of `6/5` and `3/2`.
- **Examples**: The [DC–BB study](experiments/dc_bb_interconnect/README.md) compares failures and draws the topology from the published records.

### Removed

- **Scenario tools**: **BREAKING** Removed the scenario batch and experiment APIs, archived-result readers, `netlab metrics` and `netlab test`. Use `ModelJob` with `run_jobs` for batches and `measure` and `compare` with run records.
- **Autoresearch**: **BREAKING** Removed `netlab autoresearch`, its Python modules and research project support, including sweeps and the DC–BB scenario generator.
- **Visualization**: **BREAKING** Removed `GraphVisualizer.from_results`, `render_svg_split`, `split_disconnected_components`, `layout_column`, `layout_grid` and `merge_layouts`.
- **Utilities**: **BREAKING** Removed `get_logger`, `load_run_record`, `write_csv_atomic`, `package_provenance`, `ensure_run_identity`, `cache_path`, `cache_matches`, `record_cache`, `netlab.artifacts.package_versions` and the executable lookup helpers `resolve_executable` and `require_executable` in `netlab.runtime`.
- **Dependencies**: NetLab no longer installs pandas, matplotlib, seaborn or rich as direct dependencies.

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
